#!/usr/bin/env python3
"""
Round 2 (referee response), Major issue 1 / Ranked change 1:
Direct mechanistic evidence for "SE-max is a hub-removal heuristic in disguise",
beyond the aggregate-outcome similarity in Table 1/Table 4/Fig. 1.

Computes, for every network and every budget:
  - Jaccard overlap between the SE-max removed-edge set and each other
    objective's removed-edge set (same removal-sequence prefixes used
    throughout the study, from full_comparison.compute_removal_sequence).
  - Spearman rank correlation between SE-max's greedy edge score at the very
    first greedy step (computed once, on the untouched original graph, via
    the same closed-form delta used inside greedy_se_sequence) and the
    degree-product score d(u)*d(v) on the original graph.

No new simulation is needed -- this reuses the same edge-ranking/greedy-sequence
code already exercised by full_comparison.py, just persists the actual edge
sets and initial scores instead of only the downstream epidemic outcomes.
"""
import sys
import time
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import networkx as nx

SRC_DIR = Path(__file__).parent
sys.path.insert(0, str(SRC_DIR))

from full_comparison import (
    load_all_networks, compute_removal_sequence, OBJECTIVES,
    BUDGET_FRACTIONS, MAX_BUDGET_FRACTION,
)
from se_maximizer import degree_product_edge_ranking  # noqa: F401 (documented, not called directly)

RESULTS_DIR = SRC_DIR.parent / "results"

COMPARATORS = ["degree_product", "spectral", "betweenness", "info_flow", "random"]


def jaccard(a, b):
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def se_initial_scores(G):
    """SE-max's greedy per-edge score (closed-form H') at the very first
    step, computed for EVERY edge of the untouched graph (no bridge
    filtering, no removal) -- i.e. the score SE-max's greedy loop would rank
    candidates by before any adaptive updating has occurred. This is the
    natural analogue of a static 'SE-delta score' comparable to d(u)*d(v)."""
    nodes = list(G.nodes())
    idx = {u: i for i, u in enumerate(nodes)}
    n = len(nodes)
    d = np.zeros(n)
    for u in G.nodes():
        d[idx[u]] = G.degree(u)
    vol = d.sum()
    vol_new = vol - 2.0

    edges = list(G.edges())
    u_arr = np.array([idx[e[0]] for e in edges])
    v_arr = np.array([idx[e[1]] for e in edges])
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

    degree_product = du * dv
    return edges, h_prime, degree_product


def main():
    t0 = time.time()
    networks = load_all_networks()

    jaccard_rows = []
    corr_rows = []

    for name, G in networks.items():
        m = G.number_of_edges()
        max_budget = max(1, int(m * MAX_BUDGET_FRACTION))

        sequences = {}
        for obj in OBJECTIVES:
            if obj == "se_max":
                continue
            sequences[obj] = compute_removal_sequence(G, obj, max_budget)
        se_seq = compute_removal_sequence(G, "se_max", max_budget)

        for frac in BUDGET_FRACTIONS:
            budget = max(1, int(m * frac))
            se_set = [frozenset(e) for e in se_seq[:budget]]
            row = {"network": name, "budget_frac": frac, "n_edges_removed": len(se_set)}
            for obj in COMPARATORS:
                other_set = [frozenset(e) for e in sequences[obj][:budget]]
                row[f"jaccard_{obj}"] = jaccard(se_set, other_set)
            jaccard_rows.append(row)

        # rank correlation: SE-max initial-step score vs. degree-product score,
        # on the ORIGINAL (untouched) graph, all edges.
        edges, h_prime, deg_prod = se_initial_scores(G)
        rho, p = spearmanr(h_prime, deg_prod)
        corr_rows.append({
            "network": name, "n_edges": len(edges),
            "spearman_rho_se_vs_degprod": rho, "p_value": p,
        })
        print(f"[{name}] done ({time.time()-t0:.1f}s elapsed)")

    jdf = pd.DataFrame(jaccard_rows)
    cdf = pd.DataFrame(corr_rows)
    jdf.to_csv(RESULTS_DIR / "mechanism_jaccard.csv", index=False)
    cdf.to_csv(RESULTS_DIR / "mechanism_rank_correlation.csv", index=False)

    print("\n=== Jaccard overlap: SE-max removed-edge set vs. comparator (by budget) ===")
    print(jdf.to_string(index=False))
    print("\n=== Spearman rank correlation: SE-max initial score vs. degree-product ===")
    print(cdf.to_string(index=False))

    # ---- LaTeX table: Jaccard(SE-max, degree-product / spectral) at all 3 budgets ----
    piv_dp = jdf.pivot(index="network", columns="budget_frac", values="jaccard_degree_product")
    piv_sp = jdf.pivot(index="network", columns="budget_frac", values="jaccard_spectral")
    tab = pd.DataFrame(index=piv_dp.index)
    for b in BUDGET_FRACTIONS:
        tab[f"DP {int(b*100)}\\%"] = piv_dp[b].round(2)
    for b in BUDGET_FRACTIONS:
        tab[f"Spec {int(b*100)}\\%"] = piv_sp[b].round(2)

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Jaccard overlap between the SE-max removed-edge set and the "
                 r"degree-product (DP) and spectral (Spec) removed-edge sets, by network and "
                 r"budget. High, budget-scaling overlap is the direct mechanistic evidence "
                 r"that SE-max is a hub-removal heuristic in disguise, not merely correlated "
                 r"with hub-style objectives in aggregate outcome.}")
    lines.append(r"\label{tab:jaccard}")
    body = tab.to_latex(escape=False, float_format="%.2f")
    lines.append("\\resizebox{\\textwidth}{!}{%\n" + body.rstrip("\n") + "\n}")
    lines.append(r"\end{table}")
    (RESULTS_DIR / "table_jaccard.tex").write_text("\n".join(lines))

    # ---- summary numbers for the paper sentence on bridge-style objectives ----
    print("\n=== Mean Jaccard by comparator, averaged over networks x budgets ===")
    for obj in COMPARATORS:
        print(f"  {obj}: mean={jdf[f'jaccard_{obj}'].mean():.3f}, "
              f"range=[{jdf[f'jaccard_{obj}'].min():.3f}, {jdf[f'jaccard_{obj}'].max():.3f}]")

    print(f"\nSpearman rho (SE-max initial score vs degree-product), range over networks: "
          f"[{cdf['spearman_rho_se_vs_degprod'].min():.3f}, {cdf['spearman_rho_se_vs_degprod'].max():.3f}], "
          f"mean={cdf['spearman_rho_se_vs_degprod'].mean():.3f}")

    # ---- macros for the SE-max-vs-degree-product rank-correlation minimum
    # (referee round-3 report, issue 2: main.tex's Contributions paragraph
    # had a hand-typed, stale "rho>=0.997" that did not match the actual
    # minimum; generate it here so it can never drift again). ----
    rho_min = cdf["spearman_rho_se_vs_degprod"].min()
    rho_min_network = cdf.loc[cdf["spearman_rho_se_vs_degprod"].idxmin(), "network"]
    macro_lines = [
        "% Auto-generated by src/mechanism_overlap.py -- do not hand-edit.",
        f"\\newcommand{{\\rhoSeDegProdMin}}{{{rho_min:.4f}}}",
        f"\\newcommand{{\\rhoSeDegProdMinExact}}{{{rho_min:.6f}}}",
        f"\\newcommand{{\\rhoSeDegProdMinNetwork}}{{{rho_min_network}}}",
    ]
    (RESULTS_DIR / "mechanism_rank_correlation_macros.tex").write_text("\n".join(macro_lines) + "\n")
    print(f"\nWrote results/mechanism_rank_correlation_macros.tex (rho_min={rho_min:.6f} on {rho_min_network})")

    print(f"\nTotal time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
