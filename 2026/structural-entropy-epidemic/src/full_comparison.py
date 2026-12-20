#!/usr/bin/env python3
"""
Controlled comparison of edge-removal objectives for epidemic control.

Compares six edge-removal strategies:
  - se_max        : structural-entropy maximization (adaptive greedy, analytic O(m) step)
  - betweenness   : edge betweenness centrality (static top-k ranking)
  - degree_product: product of endpoint degrees (static top-k ranking)
  - random        : uniform random removal (control)
  - info_flow     : community-boundary "information flow" score (DISCUSSION.md, bug-fixed)
  - spectral      : eigenvector-centrality-product ranking (NetShield-lite epidemic-threshold heuristic)

across budgets {5%, 10%, 20%} of edges, on 9 networks (6 SocioPatterns contact networks
aggregated to static graphs + karate, dolphins, email-Eu-core), evaluated with SIR
epidemics calibrated to R0 in {1.5, 2.5} via the network's degree distribution
(R0 = beta/gamma * (<k^2>/<k> - 1), Newman 2002), and the spectral radius (largest
eigenvalue of the adjacency matrix) before/after removal as the epidemic-threshold
proxy (beta_c ~ 1/lambda_max).

Design notes (see PUBLICATION.md / PI_REPORT.md for full justification):
  * All non-adaptive objectives rank edges ONCE on the original graph, then walk the
    ranked list, skipping any edge whose removal would disconnect the graph, until the
    requested budget is met (Holme et al. 2002 "initial ranking" attack protocol).
    This makes the comparison protocol identical across objectives and keeps runtime
    bounded on the largest network (email-Eu-core, m=16064).
  * se_max is inherently adaptive (its own score changes after every removal); we
    reproduce the ORIGINAL greedy definition (src/se_maximizer.py::greedy_se_maximization)
    but evaluate the per-edge structural-entropy delta analytically in closed form
    (only the two endpoint degrees and the total volume change on a single-edge
    removal), which turns an O(budget * m * n) loop into O(budget * m) vectorised
    numpy -- validated against the original slow implementation on Karate club
    (see validate_se_equivalence()).
  * Because greedy/ranked removal is prefix-consistent (the first k edges accepted at
    budget=20% are exactly the removal sequence for budget=k/m), each (network, objective)
    pair is computed ONCE at the maximum budget and sliced for the smaller budgets.
"""

import sys
import os
import json
import time
import math
import argparse
import hashlib
import platform
from pathlib import Path
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
import networkx as nx

SRC_DIR = Path(__file__).parent
sys.path.insert(0, str(SRC_DIR))

def _sota_src_dir():
    """Locate community_detection_sota/src from the repo root (works after folder moves)."""
    from pathlib import Path as _P
    here = _P(__file__).resolve()
    for parent in here.parents:
        cand = parent / "structural_entropy-main" / "community_detection" / "community_detection_sota" / "src"
        if cand.is_dir():
            return str(cand)
    return str(here.parent.parent.parent / "community_detection" / "community_detection_sota" / "src")

# Use the bundled simulator; a sibling project must not silently override it.

from epidemic_sim import simulate_sir, run_epidemic_ensemble  # noqa: E402
from se_maximizer import degree_product_edge_ranking, compute_se_fast  # noqa: E402
from intervention_baselines import random_edge_removal  # noqa: E402

def resolve_data_dir():
    override = os.environ.get("SE_EPIDEMIC_DATA")
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(path)
        return path
    for parent in Path(__file__).resolve().parents:
        path = parent / "structural_entropy-main" / "data" / "datasets"
        if path.is_dir():
            return path
    raise FileNotFoundError("Set SE_EPIDEMIC_DATA to the raw dataset directory")


DATA_DIR = resolve_data_dir()
RESULTS_DIR = SRC_DIR.parent / "results"

GAMMA = 0.1
R0_TARGETS = [1.5, 2.5]
BUDGET_FRACTIONS = [0.05, 0.10, 0.20]
MAX_BUDGET_FRACTION = max(BUDGET_FRACTIONS)
OBJECTIVES = ["se_max", "betweenness", "degree_product", "random", "info_flow", "spectral"]
SEED = 42
CALIBRATION_SEED = 42_000
EVALUATION_SEED = 1_042_000
LABEL_SEED = 2_042_000
RANDOM_ORDER_SEED = 3_042_000


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_tij(path):
    G = nx.Graph()
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3:
                i, j = int(parts[1]), int(parts[2])
                if G.has_edge(i, j):
                    G[i][j]["weight"] += 1
                else:
                    G.add_edge(i, j, weight=1)
    mapping = {n: k for k, n in enumerate(G.nodes())}
    return nx.relabel_nodes(G, mapping)


def load_snap_edgelist(path):
    G = nx.Graph()
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            u, v = int(parts[0]), int(parts[1])
            if u != v:
                G.add_edge(u, v)
    mapping = {n: k for k, n in enumerate(G.nodes())}
    return nx.relabel_nodes(G, mapping)


def load_mtx(path):
    G = nx.Graph()
    with open(path) as f:
        lines = [l for l in f if not l.startswith("%")]
    for line in lines[1:]:
        parts = line.split()
        if len(parts) >= 2:
            u, v = int(parts[0]), int(parts[1])
            if u != v:
                G.add_edge(u, v)
    mapping = {n: k for k, n in enumerate(G.nodes())}
    return nx.relabel_nodes(G, mapping)


def largest_cc(G):
    comps = list(nx.connected_components(G))
    if len(comps) == 1:
        return G
    return G.subgraph(max(comps, key=len)).copy()


def load_all_networks():
    networks = {}

    sociopatterns = ["InVS13", "InVS15", "LH10", "LyonSchool", "SFHH", "Thiers13"]
    for name in sociopatterns:
        G = load_tij(DATA_DIR / "sociopatterns" / f"tij_{name}.dat")
        networks[name] = largest_cc(G)

    networks["Karate"] = largest_cc(nx.karate_club_graph())
    networks["Dolphins"] = largest_cc(load_mtx(DATA_DIR / "network_repository" / "soc-dolphins.mtx"))
    networks["EmailEUCore"] = largest_cc(load_snap_edgelist(DATA_DIR / "snap" / "email-Eu-core.txt"))

    for G in networks.values():
        for _, _, attrs in G.edges(data=True):
            attrs["contact_count"] = attrs.pop("weight", 1)
    return networks


# ---------------------------------------------------------------------------
# R0 calibration
# ---------------------------------------------------------------------------

def calibrate_beta(G, r0_target, gamma=GAMMA):
    """Newman (2002) network SIR threshold: R0 = (beta/gamma) * (<k^2>/<k> - 1)."""
    d = np.array([deg for _, deg in G.degree()], dtype=float)
    k1 = d.mean()
    k2 = (d ** 2).mean()
    ratio = k2 / k1 - 1.0
    if ratio <= 1e-9:
        ratio = 1e-9
    beta = r0_target * gamma / ratio
    return float(min(beta, 0.95))


# ---------------------------------------------------------------------------
# Round 2 (referee response): empirical takeoff/outbreak-size decomposition
# and simulation-calibrated beta (bisection), addressing Major issues 2-4.
# ---------------------------------------------------------------------------

# "Major outbreak" / takeoff threshold: final size > 5% of nodes ever infected.
# Chosen once, fixed throughout (not tuned per network/objective) -- see
# PI_REPORT.md Round 2 for the sensitivity discussion.
TAKEOFF_THRESHOLD_FRAC = 0.05

BISECT_TARGET_TAKEOFF = 0.5   # target realised takeoff probability for the sim-calibrated beta
BISECT_N_RUNS = 200           # realisations per bisection iteration (cheap; not the final report n)
BISECT_ITERS = 14
BISECT_BETA_LO = 1e-4
BISECT_BETA_HI = 0.95


def takeoff_decompose(outbreak_sizes, threshold_frac=TAKEOFF_THRESHOLD_FRAC):
    """Given a raw array of per-realization outbreak sizes (fraction of n ever
    infected), split into P(takeoff) and the mean size conditional on takeoff.
    Returns (takeoff_prob, cond_mean_size, n_takeoff, n_total)."""
    arr = np.asarray(outbreak_sizes, dtype=float)
    n_total = len(arr)
    if n_total == 0:
        return 0.0, float("nan"), 0, 0
    took_off = arr > threshold_frac
    n_takeoff = int(took_off.sum())
    takeoff_prob = n_takeoff / n_total
    cond_mean = float(arr[took_off].mean()) if n_takeoff > 0 else float("nan")
    return takeoff_prob, cond_mean, n_takeoff, n_total


def bisect_calibrate_beta(G, target_takeoff=BISECT_TARGET_TAKEOFF, gamma=GAMMA,
                           n_runs=BISECT_N_RUNS, seed=CALIBRATION_SEED,
                           threshold_frac=TAKEOFF_THRESHOLD_FRAC,
                           beta_lo=BISECT_BETA_LO, beta_hi=BISECT_BETA_HI,
                           iters=BISECT_ITERS):
    """Simulation-calibrated beta: bisect on beta so the realised takeoff
    probability (from a fixed-seed SIR ensemble on the ORIGINAL graph) matches
    `target_takeoff` (default 0.5), rather than relying on Newman's
    configuration-model closed form. Addresses referee Major issue 2.

    Monotonicity check: takeoff probability is increasing in beta (verified
    empirically across all 9 networks in Round 2 -- see PI_REPORT.md); we
    still guard against a degenerate bracket by widening once if needed.
    """
    def takeoff_at(beta):
        res = run_epidemic_ensemble(G, beta, gamma, n_runs=n_runs, model="sir",
                                     seed=seed, return_raw=True)
        tp, _, _, _ = takeoff_decompose(res["outbreak_sizes"], threshold_frac)
        return tp

    lo, hi = beta_lo, beta_hi
    tp_lo, tp_hi = takeoff_at(lo), takeoff_at(hi)
    # widen once if the bracket doesn't actually bracket the target
    if tp_lo > target_takeoff:
        lo = beta_lo / 10
        tp_lo = takeoff_at(lo)
    if tp_hi < target_takeoff:
        hi = min(0.999, beta_hi * 1.5)
        tp_hi = takeoff_at(hi)

    beta_mid, tp_mid = hi, tp_hi
    for _ in range(iters):
        beta_mid = 0.5 * (lo + hi)
        tp_mid = takeoff_at(beta_mid)
        if tp_mid < target_takeoff:
            lo = beta_mid
        else:
            hi = beta_mid
    return float(beta_mid), float(tp_mid)


# ---------------------------------------------------------------------------
# Objective rankings / removal sequences
# ---------------------------------------------------------------------------

def sequential_accept(G, ranked_edges, max_budget):
    """Walk ranked_edges in order; accept an edge iff it doesn't disconnect the graph.
    Stops once max_budget edges are accepted or the list is exhausted."""
    Gw = G.copy()
    accepted = []
    for (u, v) in ranked_edges:
        if len(accepted) >= max_budget:
            break
        if not Gw.has_edge(u, v):
            continue
        Gw.remove_edge(u, v)
        if not nx.is_connected(Gw):
            Gw.add_edge(u, v)
            continue
        accepted.append((u, v))
    return accepted


def betweenness_ranking(G):
    bc = nx.edge_betweenness_centrality(G)
    return sorted(bc.keys(), key=lambda e: bc[e], reverse=True)


def spectral_ranking(G):
    ev = nx.eigenvector_centrality_numpy(G)
    scored = [((u, v), ev[u] * ev[v]) for u, v in G.edges()]
    scored.sort(key=lambda x: -x[1])
    return [e for e, _ in scored]


def information_flow_ranking(G, seed=SEED):
    """Community-boundary 'information flow' score, bug-fixed per DISCUSSION.md:
    inter-community edges scored by inverse frequency of edges between their two
    communities (rarer bridges first); intra-community edges scored 0 and are
    processed last, in a fixed random order for reproducibility."""
    comms = nx.community.louvain_communities(G, seed=seed)
    node2comm = {}
    for ci, c in enumerate(comms):
        for node in c:
            node2comm[node] = ci

    pair_counts = Counter()
    for u, v in G.edges():
        cu, cv = node2comm[u], node2comm[v]
        if cu != cv:
            pair_counts[frozenset((cu, cv))] += 1

    rng = np.random.default_rng(seed)
    edges = list(G.edges())
    perm = rng.permutation(len(edges))
    edges = [edges[i] for i in perm]

    scored = []
    for (u, v) in edges:
        cu, cv = node2comm[u], node2comm[v]
        if cu == cv:
            score = 0.0
        else:
            score = 1.0 / pair_counts[frozenset((cu, cv))]
        scored.append(((u, v), score))
    scored.sort(key=lambda x: -x[1])
    return [e for e, _ in scored]


def random_ranking(G, seed=SEED):
    rng = np.random.default_rng(seed)
    edges = list(G.edges())
    perm = rng.permutation(len(edges))
    return [edges[i] for i in perm]


def greedy_se_sequence(G, max_budget, bridge_recompute_every=25, verbose=False):
    """Adaptive greedy structural-entropy maximization, analytic O(m) per step.

    Reproduces se_maximizer.greedy_se_maximization's objective (compute_se_fast:
    degree-based singleton-partition entropy) exactly, but evaluates the SE delta
    of removing each candidate edge in closed form instead of recomputing full SE.
    """
    Gw = G.copy()
    nodes = list(Gw.nodes())
    idx = {u: i for i, u in enumerate(nodes)}
    n = len(nodes)
    accepted = []
    excluded = set()  # edges known to disconnect the graph if removed
    bridge_set = set()
    step = 0

    while len(accepted) < max_budget and Gw.number_of_edges() > 0:
        if step % bridge_recompute_every == 0:
            bridge_set = set(frozenset(e) for e in nx.bridges(Gw))
        step += 1

        d = np.zeros(n)
        for u in Gw.nodes():
            d[idx[u]] = Gw.degree(u)
        vol = d.sum()
        vol_new = vol - 2.0
        if vol_new <= 0:
            break

        candidates = [e for e in Gw.edges()
                      if frozenset(e) not in bridge_set and frozenset(e) not in excluded]
        if not candidates:
            # fall back to full edge set (bridge cache may be stale)
            candidates = [e for e in Gw.edges() if frozenset(e) not in excluded]
            if not candidates:
                break

        u_arr = np.array([idx[e[0]] for e in candidates])
        v_arr = np.array([idx[e[1]] for e in candidates])
        du = d[u_arr]
        dv = d[v_arr]

        with np.errstate(divide="ignore", invalid="ignore"):
            base_sum = np.sum(np.where(d > 0, d * np.log2(np.where(d > 0, d, 1)), 0.0))
            term_u_old = np.where(du > 0, du * np.log2(np.where(du > 0, du, 1)), 0.0)
            term_v_old = np.where(dv > 0, dv * np.log2(np.where(dv > 0, dv, 1)), 0.0)
            du_new = du - 1
            dv_new = dv - 1
            term_u_new = np.where(du_new > 0, du_new * np.log2(np.where(du_new > 0, du_new, 1)), 0.0)
            term_v_new = np.where(dv_new > 0, dv_new * np.log2(np.where(dv_new > 0, dv_new, 1)), 0.0)
            adjusted = base_sum - term_u_old - term_v_old + term_u_new + term_v_new
            h_prime = np.log2(vol_new) - adjusted / vol_new

        order = np.argsort(-h_prime)
        placed = False
        for oi in order[:50]:  # try a handful of top candidates before refreshing bridges
            edge = candidates[oi]
            u, v = edge
            Gw.remove_edge(u, v)
            if not nx.is_connected(Gw):
                Gw.add_edge(u, v)
                excluded.add(frozenset(edge))
                continue
            accepted.append(edge)
            placed = True
            break

        if not placed:
            # none of the top candidates were safe; force a bridge refresh next loop
            bridge_set = set(frozenset(e) for e in nx.bridges(Gw))
            step = 0

        if verbose and len(accepted) % max(1, max_budget // 10) == 0:
            print(f"    SE-max step {len(accepted)}/{max_budget}")

    return accepted


def validate_se_equivalence():
    """Sanity check: fast analytic greedy vs. the original slow implementation
    on Karate club should choose the same (or equal-SE) edges."""
    from se_maximizer import greedy_se_maximization, compute_se_fast as se_fast

    G = nx.karate_club_graph()
    budget = 8
    slow_removed, slow_G, slow_se = greedy_se_maximization(G, budget, verbose=False)
    fast_removed = greedy_se_sequence(G, budget)
    fast_G = G.copy()
    fast_G.remove_edges_from(fast_removed)
    fast_se = compute_se_fast(fast_G)
    return {
        "slow_se": slow_se,
        "fast_se": fast_se,
        "match": abs(slow_se - fast_se) < 1e-6,
        "slow_removed": slow_removed,
        "fast_removed": fast_removed,
    }


def compute_removal_sequence(G, objective, max_budget):
    if objective == "se_max":
        return greedy_se_sequence(G, max_budget)
    elif objective == "betweenness":
        return sequential_accept(G, betweenness_ranking(G), max_budget)
    elif objective == "degree_product":
        return sequential_accept(G, degree_product_edge_ranking(G), max_budget)
    elif objective == "random":
        return sequential_accept(G, random_ranking(G), max_budget)
    elif objective == "info_flow":
        return sequential_accept(G, information_flow_ranking(G), max_budget)
    elif objective == "spectral":
        return sequential_accept(G, spectral_ranking(G), max_budget)
    else:
        raise ValueError(objective)


# ---------------------------------------------------------------------------
# Spectral radius / epidemic threshold
# ---------------------------------------------------------------------------

def spectral_radius(G):
    if G.number_of_edges() == 0:
        return 0.0
    A = nx.adjacency_matrix(G, weight=None).astype(float)
    try:
        from scipy.sparse.linalg import eigsh
        val = eigsh(A, k=1, which="LA", return_eigenvectors=False)
        return float(val[0])
    except Exception:
        eigenvalues = np.linalg.eigvalsh(A.toarray())
        return float(eigenvalues.max())


# ---------------------------------------------------------------------------
# Per-network experiment
# ---------------------------------------------------------------------------

def run_network(args):
    name, G, n_runs = args
    t0 = time.time()
    n, m = G.number_of_nodes(), G.number_of_edges()
    rows = []
    timing = {}
    raw = {}

    lambda_orig = spectral_radius(G)

    # Round 2: three calibration regimes per network --
    #   two Newman (2002) mean-field targets (R0=1.5, 2.5, calib_method="newman",
    #   primary/main results, unchanged from Round 1) plus one simulation-calibrated
    #   beta (calib_method="sim_bisect") that bisects directly on the realised
    #   takeoff probability (target 0.5) rather than the mean-field closed form --
    #   reported as a robustness check alongside the R0=1.5 Newman regime (Major issue 2).
    regimes = []
    for r0 in R0_TARGETS:
        beta = calibrate_beta(G, r0)
        regimes.append((f"newman_{r0}", r0, "newman", beta))

    tb0 = time.time()
    beta_bisect, tp_bisect_calib = bisect_calibrate_beta(G)
    timing["bisect_calibration_s"] = time.time() - tb0
    timing["bisect_beta"] = beta_bisect
    timing["bisect_takeoff_at_calib"] = tp_bisect_calib
    regimes.append(("sim_bisect", 1.5, "sim_bisect", beta_bisect))

    # baselines (no intervention), once per regime
    baseline = {}
    for regime_key, r0_label, calib_method, beta in regimes:
        b0 = time.time()
        res = run_epidemic_ensemble(G, beta, GAMMA, n_runs=n_runs, model="sir",
                                     seed=EVALUATION_SEED, return_raw=True)
        raw[f"none__{regime_key}"] = res["outbreak_sizes"]
        baseline[regime_key] = res
        timing[f"baseline_{regime_key}"] = time.time() - b0

        se_mean0 = res["outbreak_size_std"] / math.sqrt(n_runs)
        tp0, cms0, ntk0, ntot0 = takeoff_decompose(res["outbreak_sizes"])
        rows.append({
            "network": name, "n": n, "m": m,
            "objective": "none", "budget_frac": 0.0,
            "edges_removed": 0, "edges_requested": 0,
            "R0_target": r0_label, "calib_method": calib_method, "beta": beta, "gamma": GAMMA,
            "baseline_outbreak_mean": res["outbreak_size_mean"],
            "outbreak_mean": res["outbreak_size_mean"],
            "outbreak_std": res["outbreak_size_std"],
            "outbreak_ci95": 1.96 * se_mean0,
            "outbreak_reduction_pct": 0.0,
            "peak_infected_mean": res["peak_infected_mean"],
            "lambda_max_before": lambda_orig,
            "lambda_max_after": lambda_orig,
            "lambda_max_reduction_pct": 0.0,
            "se_after": compute_se_fast(G),
            "takeoff_prob": tp0,
            "cond_mean_size_given_takeoff": cms0,
            "n_takeoff": ntk0,
            "n_runs": n_runs,
            "sim_time_s": timing[f"baseline_{regime_key}"],
        })

    max_budget = max(1, int(m * MAX_BUDGET_FRACTION))

    for objective in OBJECTIVES:
        t_obj = time.time()
        seq = compute_removal_sequence(G, objective, max_budget)
        if len(seq) != max_budget:
            raise RuntimeError(f"{name}/{objective}: incomplete intervention budget")
        timing[f"ranking_{objective}"] = time.time() - t_obj

        for frac in BUDGET_FRACTIONS:
            budget = max(1, int(m * frac))
            removed = seq[:budget]
            Gmod = G.copy()
            Gmod.remove_edges_from(removed)

            lambda_after = spectral_radius(Gmod)
            se_after = compute_se_fast(Gmod)

            for regime_key, r0_label, calib_method, beta in regimes:
                b_res = baseline[regime_key]
                t_sim = time.time()
                mod_res = run_epidemic_ensemble(Gmod, beta, GAMMA, n_runs=n_runs, model="sir",
                                                 seed=EVALUATION_SEED, return_raw=True)
                raw[f"{objective}__{frac}__{regime_key}"] = mod_res["outbreak_sizes"]
                sim_time = time.time() - t_sim

                if b_res["outbreak_size_mean"] > 0:
                    reduction = (b_res["outbreak_size_mean"] - mod_res["outbreak_size_mean"]) / b_res["outbreak_size_mean"]
                else:
                    reduction = 0.0

                # 95% CI via normal approx on the ensemble mean
                se_mean = mod_res["outbreak_size_std"] / math.sqrt(n_runs)
                ci95 = 1.96 * se_mean

                tp, cms, ntk, ntot = takeoff_decompose(mod_res["outbreak_sizes"])

                rows.append({
                    "network": name, "n": n, "m": m,
                    "objective": objective, "budget_frac": frac,
                    "edges_removed": len(removed), "edges_requested": budget,
                    "R0_target": r0_label, "calib_method": calib_method, "beta": beta, "gamma": GAMMA,
                    "baseline_outbreak_mean": b_res["outbreak_size_mean"],
                    "outbreak_mean": mod_res["outbreak_size_mean"],
                    "outbreak_std": mod_res["outbreak_size_std"],
                    "outbreak_ci95": ci95,
                    "outbreak_reduction_pct": 100 * reduction,
                    "peak_infected_mean": mod_res["peak_infected_mean"],
                    "lambda_max_before": lambda_orig,
                    "lambda_max_after": lambda_after,
                    "lambda_max_reduction_pct": 100 * (lambda_orig - lambda_after) / lambda_orig if lambda_orig > 0 else 0.0,
                    "se_after": se_after,
                    "takeoff_prob": tp,
                    "cond_mean_size_given_takeoff": cms,
                    "n_takeoff": ntk,
                    "n_runs": n_runs,
                    "sim_time_s": sim_time,
                })

    timing["total_s"] = time.time() - t0
    print(f"[{name}] done in {timing['total_s']:.1f}s (n={n}, m={m})")
    return rows, {name: timing}, {name: raw}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-runs", type=int, default=120)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--networks", type=str, default=None,
                         help="Comma-separated subset of network names (default: all)")
    parser.add_argument("--validate", action="store_true",
                         help="Run the SE-equivalence sanity check and exit")
    args = parser.parse_args()

    if args.validate:
        result = validate_se_equivalence()
        print(json.dumps({k: v for k, v in result.items() if k not in ("slow_removed", "fast_removed")}, indent=2))
        print("slow_removed:", result["slow_removed"])
        print("fast_removed:", result["fast_removed"])
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    networks = load_all_networks()
    if args.networks:
        keep = set(args.networks.split(","))
        networks = {k: v for k, v in networks.items() if k in keep}

    print("Loaded networks:")
    for name, G in networks.items():
        print(f"  {name}: n={G.number_of_nodes()} m={G.number_of_edges()}")

    tasks = [(name, G, args.n_runs) for name, G in networks.items()]

    all_rows = []
    all_timing = {}
    all_raw = {}
    nproc = min(args.processes, len(tasks), 8)
    with Pool(processes=nproc) as pool:
        for rows, timing, raw in pool.imap_unordered(run_network, tasks):
            all_rows.extend(rows)
            all_timing.update(timing)
            all_raw.update(raw)

    df = pd.DataFrame(all_rows)
    out_csv = RESULTS_DIR / "full_comparison_results.csv"
    df.to_csv(out_csv, index=False)
    raw_dir = RESULTS_DIR / "raw_outbreaks"
    raw_dir.mkdir(exist_ok=True)
    for name, arrays in all_raw.items():
        np.savez_compressed(raw_dir / f"{name}.npz", **arrays)
    metadata = {
        "date": "2026-10-15", "python": platform.python_version(),
        "networkx": nx.__version__, "numpy": np.__version__,
        "calibration_seed": CALIBRATION_SEED, "calibration_n": BISECT_N_RUNS,
        "evaluation_seed": EVALUATION_SEED, "evaluation_n": args.n_runs,
        "transmission": "unweighted, transmission before recovery",
        "spectral_diagnostic": "unweighted adjacency; proxy, not exact SIR threshold",
        "simulator": str(Path(sys.modules[simulate_sir.__module__].__file__).resolve()),
        "data_dir": str(DATA_DIR), "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256((SRC_DIR.parent / "revision_2026-10-15/PROTOCOL.md").read_bytes()).hexdigest(),
    }
    (RESULTS_DIR / "repair_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    total_time = time.time() - t_start
    all_timing["TOTAL_WALLCLOCK_s"] = total_time

    with open(RESULTS_DIR / "timing.json", "w") as f:
        json.dump(all_timing, f, indent=2)

    print(f"\nSaved {len(df)} rows to {out_csv}")
    print(f"Total wall-clock time: {total_time:.1f}s ({total_time/60:.1f} min)")


if __name__ == "__main__":
    main()
