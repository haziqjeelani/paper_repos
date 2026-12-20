#!/usr/bin/env python3
"""
Novelty-review addendum (2026-09-11): a 7th edge-removal objective -- a
learned, feature-based edge-criticality scorer -- added to the same
controlled-comparison harness as src/full_comparison.py.

Why this exists: the novelty review's highest-value follow-up experiment is
a GNN/learned edge-removal baseline (per the review brief). The `rapids`
conda env has bare `torch` (2.6.0+cu124) but NOT `torch_geometric`, and no
installs are permitted. Per the review brief's explicit fallback, we use a
simpler, fully defensible learned baseline that needs only numpy/scipy/
sklearn: a gradient-boosted regressor (sklearn.ensemble.GradientBoosting-
Regressor) trained on structural edge features to predict each edge's own
measured single-edge-removal effect on outbreak size, evaluated with
leave-one-network-out cross-validation (train on 8 networks' labels, score
every edge of the 9th, held-out network -- never trained on its own edges).

This is NOT circular with the existing heuristics: the training LABEL is a
directly simulated causal quantity (single-edge-removal outbreak-size
reduction, common-random-numbers paired against a shared baseline ensemble
to cut noise), not any of degree-product/betweenness/spectral/info-flow's
own scores -- those only enter as FEATURES the model may or may not learn to
weight. If the learned model just reinvents degree-product or betweenness,
that is itself an informative (negative) result about whether a fancier
learned scorer buys anything here.

Protocol, matched to full_comparison.py wherever possible:
  1. Load the same 9 networks.
  2. Per network, compute structural edge features for every edge (degree
     product, endpoint-degree difference, eigenvector-centrality product,
     edge betweenness centrality, common-neighbor count, Jaccard
     coefficient, is-bridge indicator, Louvain community-boundary
     indicator + inverse inter-community pair frequency [same score used by
     info_flow], and log(m), n as network-level context features).
  3. Per network, sample up to LABEL_CAP non-bridge edges (or all of them,
     if m <= LABEL_CAP) and measure each one's single-edge-removal effect
     on outbreak size at that network's own sim-calibrated beta (the same
     "sim_bisect" beta already computed in results/full_comparison_results.csv,
     re-loaded here rather than re-bisected, so the label regime matches the
     paper's co-primary sim-calibrated regime exactly), using LABEL_N
     realizations with common random numbers (same seed) against a shared
     baseline ensemble, for variance reduction.
  4. Leave-one-network-out: for each held-out network, train a
     GradientBoostingRegressor on the labeled edges of the other 8
     networks, then score (not just rank on labeled data -- score) every
     edge of the held-out network from its features alone.
  5. Turn the predicted scores into a removal sequence via the SAME
     sequential_accept() protocol (rank once, walk the ranking, skip edges
     that would disconnect the graph) used for betweenness/degree_product/
     spectral/info_flow, at the 20% budget, sliced for 5%/10% (same
     prefix-consistency trick as full_comparison.py).
  6. Evaluate with n=300 SIR realizations at the SAME three co-primary
     calibrations (Newman R0 in {1.5, 2.5}, plus sim-calibrated beta),
     reusing the exact beta and baseline_outbreak_mean values already in
     results/full_comparison_results.csv (so the new objective's reduction
     numbers are computed against the identical baseline used everywhere
     else in the paper, not a freshly-simulated one).

Outputs (results/):
  learned_baseline_labels.csv    per-edge training features + labels (for
                                  inspection/reproducibility)
  learned_baseline_results.csv   same row schema as full_comparison_results.csv,
                                  objective == "learned_gbm", 81 rows
                                  (9 networks x 3 budgets x 3 regimes)
  learned_baseline_feature_importance.csv
                                  mean feature importances across the 9
                                  leave-one-network-out folds

Run: python src/learned_edge_baseline.py --processes 8
"""
import sys
import time
import json
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import networkx as nx
from multiprocessing import Pool

SRC_DIR = Path(__file__).parent
sys.path.insert(0, str(SRC_DIR))

from full_comparison import (
    load_all_networks, sequential_accept, spectral_radius,
    takeoff_decompose, GAMMA, SEED, EVALUATION_SEED, LABEL_SEED, BUDGET_FRACTIONS, MAX_BUDGET_FRACTION,
)
from epidemic_sim import run_epidemic_ensemble
from se_maximizer import compute_se_fast

RESULTS_DIR = SRC_DIR.parent / "results"

LABEL_CAP = 250      # max edges labeled (simulated) per network
LABEL_N = 40         # realizations per single-edge-removal label measurement

FEATURE_COLS = [
    "deg_product", "deg_absdiff", "eig_product", "betweenness",
    "common_neighbors", "jaccard", "is_bridge", "inter_community",
    "inv_pair_freq", "log_m", "log_n",
]


# ---------------------------------------------------------------------------
# Feature extraction (per network, for ALL edges)
# ---------------------------------------------------------------------------

def compute_edge_features(G):
    n, m = G.number_of_nodes(), G.number_of_edges()
    deg = dict(G.degree())
    eig = nx.eigenvector_centrality_numpy(G)
    bc = nx.edge_betweenness_centrality(G)
    bridges = set(frozenset(e) for e in nx.bridges(G))
    comms = nx.community.louvain_communities(G, seed=SEED)
    node2comm = {}
    for ci, c in enumerate(comms):
        for node in c:
            node2comm[node] = ci
    pair_counts = Counter()
    for u, v in G.edges():
        cu, cv = node2comm[u], node2comm[v]
        if cu != cv:
            pair_counts[frozenset((cu, cv))] += 1

    feats = {}
    for u, v in G.edges():
        du, dv = deg[u], deg[v]
        nu, nv = set(G[u]) - {v}, set(G[v]) - {u}
        common = len(nu & nv)
        union = len(nu | nv)
        jacc = common / union if union > 0 else 0.0
        cu, cv = node2comm[u], node2comm[v]
        inter = 1.0 if cu != cv else 0.0
        inv_pf = (1.0 / pair_counts[frozenset((cu, cv))]) if inter else 0.0
        key = (u, v) if G.has_edge(u, v) else (v, u)
        feats[frozenset((u, v))] = {
            "edge": (u, v),
            "deg_product": du * dv,
            "deg_absdiff": abs(du - dv),
            "eig_product": eig[u] * eig[v],
            "betweenness": bc.get((u, v), bc.get((v, u), 0.0)),
            "common_neighbors": common,
            "jaccard": jacc,
            "is_bridge": 1.0 if frozenset((u, v)) in bridges else 0.0,
            "inter_community": inter,
            "inv_pair_freq": inv_pf,
            "log_m": np.log(m),
            "log_n": np.log(n),
        }
    return feats


# ---------------------------------------------------------------------------
# Per-network label generation (single-edge-removal causal effect)
# ---------------------------------------------------------------------------

def label_network(name, G, feats, beta, gamma=GAMMA, label_n=LABEL_N, cap=LABEL_CAP, seed=LABEL_SEED):
    rng = np.random.default_rng(seed)
    candidates = [fs for fs, f in feats.items() if f["is_bridge"] == 0.0]
    if len(candidates) > cap:
        idx = rng.choice(len(candidates), size=cap, replace=False)
        candidates = [candidates[i] for i in idx]

    base = run_epidemic_ensemble(G, beta, gamma, n_runs=label_n, model="sir",
                                  seed=seed, return_raw=True)
    base_mean = base["outbreak_size_mean"]

    rows = []
    t0 = time.time()
    for k, fs in enumerate(candidates):
        u, v = feats[fs]["edge"]
        Gm = G.copy()
        Gm.remove_edge(u, v)
        res = run_epidemic_ensemble(Gm, beta, gamma, n_runs=label_n, model="sir",
                                     seed=seed, return_raw=False)
        if base_mean > 0:
            label = (base_mean - res["outbreak_size_mean"]) / base_mean
        else:
            label = 0.0
        row = {"network": name, "u": u, "v": v, "label": label}
        row.update({c: feats[fs][c] for c in FEATURE_COLS})
        rows.append(row)
    print(f"  [{name}] labeled {len(candidates)} edges in {time.time()-t0:.1f}s "
          f"(beta={beta:.5f}, baseline={base_mean:.3f})")
    return rows


def _label_worker(args):
    name, G, feats, beta = args
    return label_network(name, G, feats, beta)


# ---------------------------------------------------------------------------
# Evaluation of the learned ranking under the full budget x regime grid
# ---------------------------------------------------------------------------

def evaluate_learned_objective(name, G, ranking, baselines):
    """baselines: dict regime_key -> (r0_label, calib_method, beta, baseline_outbreak_mean)"""
    n, m = G.number_of_nodes(), G.number_of_edges()
    lambda_orig = spectral_radius(G)
    max_budget = max(1, int(m * MAX_BUDGET_FRACTION))
    seq = sequential_accept(G, ranking, max_budget)

    rows = []
    for frac in BUDGET_FRACTIONS:
        budget = max(1, int(m * frac))
        removed = seq[:budget]
        Gmod = G.copy()
        Gmod.remove_edges_from(removed)
        lambda_after = spectral_radius(Gmod)
        se_after = compute_se_fast(Gmod)

        for regime_key, (r0_label, calib_method, beta, base_mean) in baselines.items():
            mod_res = run_epidemic_ensemble(Gmod, beta, GAMMA, n_runs=300, model="sir",
                                             seed=EVALUATION_SEED, return_raw=True)
            if base_mean > 0:
                reduction = (base_mean - mod_res["outbreak_size_mean"]) / base_mean
            else:
                reduction = 0.0
            se_mean = mod_res["outbreak_size_std"] / np.sqrt(300)
            tp, cms, ntk, ntot = takeoff_decompose(mod_res["outbreak_sizes"])
            rows.append({
                "network": name, "n": n, "m": m,
                "objective": "learned_gbm", "budget_frac": frac,
                "edges_removed": len(removed), "edges_requested": budget,
                "R0_target": r0_label, "calib_method": calib_method, "beta": beta, "gamma": GAMMA,
                "baseline_outbreak_mean": base_mean,
                "outbreak_mean": mod_res["outbreak_size_mean"],
                "outbreak_std": mod_res["outbreak_size_std"],
                "outbreak_ci95": 1.96 * se_mean,
                "outbreak_reduction_pct": 100 * reduction,
                "peak_infected_mean": mod_res["peak_infected_mean"],
                "lambda_max_before": lambda_orig,
                "lambda_max_after": lambda_after,
                "lambda_max_reduction_pct": 100 * (lambda_orig - lambda_after) / lambda_orig if lambda_orig > 0 else 0.0,
                "se_after": se_after,
                "takeoff_prob": tp,
                "cond_mean_size_given_takeoff": cms,
                "n_takeoff": ntk,
                "n_runs": 300,
                "sim_time_s": np.nan,
            })
    return rows


def _eval_worker(args):
    name, G, ranking, baselines = args
    return evaluate_learned_objective(name, G, ranking, baselines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    t_start = time.time()

    existing = pd.read_csv(RESULTS_DIR / "full_comparison_results.csv")
    baseline_rows = existing[existing["objective"] == "none"]

    print("Loading networks...")
    networks = load_all_networks()

    print("Computing structural edge features (all networks)...")
    t0 = time.time()
    feats_by_net = {}
    for name, G in networks.items():
        feats_by_net[name] = compute_edge_features(G)
    print(f"  done in {time.time()-t0:.1f}s")

    # per-network baselines dict: regime_key -> (r0_label, calib_method, beta, baseline_mean)
    baselines_by_net = {}
    sim_beta_by_net = {}
    for name in networks:
        sub = baseline_rows[baseline_rows["network"] == name]
        d = {}
        for _, r in sub.iterrows():
            key = f"{r['calib_method']}_{r['R0_target']}"
            d[key] = (r["R0_target"], r["calib_method"], r["beta"], r["baseline_outbreak_mean"])
            if r["calib_method"] == "sim_bisect":
                sim_beta_by_net[name] = r["beta"]
        baselines_by_net[name] = d

    print("Labeling edges via single-edge-removal simulation (sim-calibrated beta)...")
    t0 = time.time()
    label_tasks = [(name, networks[name], feats_by_net[name], sim_beta_by_net[name])
                   for name in networks]
    all_label_rows = []
    nproc = min(args.processes, len(label_tasks), 8)
    with Pool(processes=nproc) as pool:
        for rows in pool.imap_unordered(_label_worker, label_tasks):
            all_label_rows.extend(rows)
    print(f"  labeling done in {time.time()-t0:.1f}s, {len(all_label_rows)} labeled edges total")

    labels_df = pd.DataFrame(all_label_rows)
    labels_df.to_csv(RESULTS_DIR / "learned_baseline_labels.csv", index=False)

    print("Training leave-one-network-out GradientBoostingRegressor...")
    from sklearn.ensemble import GradientBoostingRegressor
    t0 = time.time()
    rankings = {}
    importances = []
    for held_out in networks:
        train = labels_df[labels_df["network"] != held_out]
        X_train = train[FEATURE_COLS].values
        y_train = train["label"].values
        model = GradientBoostingRegressor(n_estimators=150, max_depth=3,
                                           learning_rate=0.08, random_state=SEED)
        model.fit(X_train, y_train)
        importances.append(dict(zip(FEATURE_COLS, model.feature_importances_)))

        feats = feats_by_net[held_out]
        edges = [feats[fs]["edge"] for fs in feats]
        X_all = np.array([[feats[fs][c] for c in FEATURE_COLS] for fs in feats])
        scores = model.predict(X_all)
        order = np.argsort(-scores)
        ranking = [edges[i] for i in order]
        rankings[held_out] = ranking
    print(f"  LOO training+scoring done in {time.time()-t0:.1f}s")

    imp_df = pd.DataFrame(importances)
    imp_summary = imp_df.mean().sort_values(ascending=False)
    imp_summary.to_csv(RESULTS_DIR / "learned_baseline_feature_importance.csv", header=["mean_importance"])
    print("Mean feature importance across 9 LOO folds:")
    print(imp_summary)

    print("Evaluating learned_gbm objective under full budget x regime grid...")
    t0 = time.time()
    eval_tasks = [(name, networks[name], rankings[name], baselines_by_net[name])
                  for name in networks]
    all_eval_rows = []
    with Pool(processes=nproc) as pool:
        for rows in pool.imap_unordered(_eval_worker, eval_tasks):
            all_eval_rows.extend(rows)
    print(f"  evaluation done in {time.time()-t0:.1f}s")

    eval_df = pd.DataFrame(all_eval_rows)
    eval_df.to_csv(RESULTS_DIR / "learned_baseline_results.csv", index=False)

    total = time.time() - t_start
    print(f"\nTotal wall-clock: {total:.1f}s ({total/60:.2f} min)")
    with open(RESULTS_DIR / "learned_baseline_timing.json", "w") as f:
        json.dump({"total_wallclock_s": total}, f, indent=2)


if __name__ == "__main__":
    main()
