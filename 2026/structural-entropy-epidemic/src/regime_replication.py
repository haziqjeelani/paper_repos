#!/usr/bin/env python3
"""
Regime-replication check.

The original RESULTS.md used a fixed high transmission probability (beta in
{0.10..0.30}, gamma=0.1) which, given the dense SocioPatterns contact
networks (mean degree ~16-70), corresponds to a naive R0 = (beta/gamma)*<k>
of roughly 15-100 -- deep in the supercritical / saturating regime where
almost every susceptible node is eventually infected regardless of mild
network perturbation.

full_comparison.py instead calibrates beta from the network's own degree
distribution to hit a TARGET R0 of 1.5 or 2.5 (Newman 2002 network SIR
threshold), which is close to the epidemic threshold and shows much larger,
more differentiated reductions for every objective (including random).

This script re-runs the six objectives at the ORIGINAL saturating beta on
the two networks used in the original RESULTS.md (InVS13, LH10) at a 10%
budget, to confirm the new (faster, exact) implementations reproduce the
original qualitative finding (SE-max ~ 0%, betweenness the only clear
winner) before trusting the new near-threshold results. This directly
addresses the DISCUSSION.md robustness checklist item "sweep epidemic
parameters" by showing both regimes explicitly.
"""

import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).parent
sys.path.insert(0, str(SRC_DIR))

import pandas as pd
from full_comparison import load_all_networks, compute_removal_sequence, OBJECTIVES, EVALUATION_SEED
from epidemic_sim import run_epidemic_ensemble
from intervention_baselines import betweenness_edge_removal

GAMMA = 0.1
ORIGINAL_BETAS = [0.10, 0.15, 0.20, 0.25, 0.30]
NETWORKS = ["InVS13", "LH10"]
BUDGET_FRAC = 0.10
N_RUNS = 150
SEED = EVALUATION_SEED + 500_000


def main():
    t0 = time.time()
    networks = load_all_networks()
    rows = []

    for name in NETWORKS:
        G = networks[name]
        m = G.number_of_edges()
        budget = max(1, int(m * BUDGET_FRAC))

        sequences = {obj: compute_removal_sequence(G, obj, budget) for obj in OBJECTIVES}

        # Round 2 fix (referee Major issue 9 / factual-error task): the "betweenness"
        # objective everywhere else in this script (and in full_comparison.py) is the
        # STATIC one-shot ranking (compute_removal_sequence -> sequential_accept over a
        # single betweenness_ranking(G) call), never the periodically-recomputed
        # "adaptive" implementation in intervention_baselines.betweenness_edge_removal.
        # PI_REPORT.md (Round 1) incorrectly claimed this script used the adaptive
        # version. We now actually run the adaptive variant here (10 cells: 2 networks
        # x 5 betas, cheap) and report both side by side instead of just asserting
        # equivalence in prose.
        t_bw = time.time()
        adaptive_removed, _ = betweenness_edge_removal(G, budget, maintain_connectivity=True,
                                                         recompute_interval=10)
        bw_adaptive_time = time.time() - t_bw

        for beta in ORIGINAL_BETAS:
            baseline = run_epidemic_ensemble(G, beta, GAMMA, n_runs=N_RUNS, model="sir", seed=SEED)
            rows.append({
                "network": name, "beta": beta, "objective": "none",
                "outbreak_mean": baseline["outbreak_size_mean"],
                "outbreak_reduction_pct": 0.0,
            })
            for obj in OBJECTIVES:
                seq = sequences[obj][:budget]
                Gmod = G.copy()
                Gmod.remove_edges_from(seq)
                res = run_epidemic_ensemble(Gmod, beta, GAMMA, n_runs=N_RUNS, model="sir", seed=SEED)
                red = 0.0
                if baseline["outbreak_size_mean"] > 0:
                    red = 100 * (baseline["outbreak_size_mean"] - res["outbreak_size_mean"]) / baseline["outbreak_size_mean"]
                rows.append({
                    "network": name, "beta": beta, "objective": obj,
                    "outbreak_mean": res["outbreak_size_mean"],
                    "outbreak_reduction_pct": red,
                })

            # adaptive (periodically-recomputed) betweenness, same beta/budget/N_RUNS
            Gmod_adapt = G.copy()
            Gmod_adapt.remove_edges_from(adaptive_removed)
            res_adapt = run_epidemic_ensemble(Gmod_adapt, beta, GAMMA, n_runs=N_RUNS, model="sir", seed=SEED)
            red_adapt = 0.0
            if baseline["outbreak_size_mean"] > 0:
                red_adapt = 100 * (baseline["outbreak_size_mean"] - res_adapt["outbreak_size_mean"]) / baseline["outbreak_size_mean"]
            rows.append({
                "network": name, "beta": beta, "objective": "betweenness_adaptive",
                "outbreak_mean": res_adapt["outbreak_size_mean"],
                "outbreak_reduction_pct": red_adapt,
            })

        print(f"[{name}] regime replication done ({time.time()-t0:.1f}s elapsed; "
              f"adaptive-betweenness ranking took {bw_adaptive_time:.1f}s)")

    df = pd.DataFrame(rows)
    out = SRC_DIR.parent / "results" / "regime_replication.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}")
    print(f"Total time: {time.time()-t0:.1f}s")

    pivot = df.pivot_table(index=["network", "beta"], columns="objective",
                            values="outbreak_reduction_pct").round(1)
    print(pivot)


if __name__ == "__main__":
    main()
