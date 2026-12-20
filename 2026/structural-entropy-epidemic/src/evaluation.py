#!/usr/bin/env python3
"""
Evaluation Metrics for Epidemic Control Interventions

Measures effectiveness of interventions on epidemic spread.
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Tuple
from dataclasses import dataclass

from epidemic_sim import simulate_sir, simulate_sis, run_epidemic_ensemble, EpidemicResult


@dataclass
class InterventionEvaluation:
    """Evaluation results for an intervention strategy."""
    strategy: str
    edges_removed: int
    outbreak_reduction: float      # % reduction vs no intervention
    peak_reduction: float          # % reduction in peak
    duration_change: float         # Change in duration
    r0_reduction: float            # Change in R0 estimate
    structural_entropy: float      # Final SE of modified graph


def evaluate_intervention(
    G_original: nx.Graph,
    G_modified: nx.Graph,
    strategy_name: str,
    edges_removed: int,
    beta: float,
    gamma: float,
    n_runs: int = 50,
    model: str = 'sir',
    seed: int = None,
    compute_se: bool = True
) -> InterventionEvaluation:
    """
    Evaluate an intervention by comparing epidemic outcomes.

    Args:
        G_original: Original network
        G_modified: Network after intervention
        strategy_name: Name of intervention strategy
        edges_removed: Number of edges removed
        beta, gamma: Epidemic parameters
        n_runs: Number of simulation runs
        model: 'sir' or 'sis'
        seed: Random seed
        compute_se: Whether to compute structural entropy

    Returns:
        InterventionEvaluation with comparison metrics
    """
    # Run on original
    baseline = run_epidemic_ensemble(G_original, beta, gamma, n_runs, model, seed)

    # Run on modified
    modified = run_epidemic_ensemble(G_modified, beta, gamma, n_runs, model, seed)

    # Compute reductions
    if baseline['outbreak_size_mean'] > 0:
        outbreak_reduction = (baseline['outbreak_size_mean'] - modified['outbreak_size_mean']) / baseline['outbreak_size_mean']
    else:
        outbreak_reduction = 0.0

    if baseline['peak_infected_mean'] > 0:
        peak_reduction = (baseline['peak_infected_mean'] - modified['peak_infected_mean']) / baseline['peak_infected_mean']
    else:
        peak_reduction = 0.0

    if baseline['duration_mean'] > 0:
        duration_change = (modified['duration_mean'] - baseline['duration_mean']) / baseline['duration_mean']
    else:
        duration_change = 0.0

    if baseline['r0_mean'] > 0:
        r0_reduction = (baseline['r0_mean'] - modified['r0_mean']) / baseline['r0_mean']
    else:
        r0_reduction = 0.0

    # Compute SE
    if compute_se:
        from se_maximizer import compute_se_fast
        se = compute_se_fast(G_modified)
    else:
        se = 0.0

    return InterventionEvaluation(
        strategy=strategy_name,
        edges_removed=edges_removed,
        outbreak_reduction=outbreak_reduction,
        peak_reduction=peak_reduction,
        duration_change=duration_change,
        r0_reduction=r0_reduction,
        structural_entropy=se
    )


def compare_interventions(
    G: nx.Graph,
    interventions: Dict[str, nx.Graph],
    edges_removed: Dict[str, int],
    beta: float,
    gamma: float,
    n_runs: int = 50,
    model: str = 'sir',
    seed: int = None
) -> List[InterventionEvaluation]:
    """
    Compare multiple intervention strategies.

    Args:
        G: Original graph
        interventions: Dict mapping strategy name to modified graph
        edges_removed: Dict mapping strategy name to edge count
        beta, gamma: Epidemic parameters
        n_runs: Simulation runs per strategy
        model: 'sir' or 'sis'
        seed: Random seed

    Returns:
        List of InterventionEvaluation for each strategy
    """
    results = []

    for strategy, G_mod in interventions.items():
        n_removed = edges_removed.get(strategy, 0)
        eval_result = evaluate_intervention(
            G, G_mod, strategy, n_removed, beta, gamma, n_runs, model, seed
        )
        results.append(eval_result)

    return results


def print_comparison_table(evaluations: List[InterventionEvaluation]):
    """Print a formatted comparison table."""
    print("\n" + "=" * 80)
    print(f"{'Strategy':<15} {'Edges':<8} {'Outbreak↓':<12} {'Peak↓':<10} {'R0↓':<10} {'SE':<10}")
    print("=" * 80)

    for e in sorted(evaluations, key=lambda x: x.outbreak_reduction, reverse=True):
        print(f"{e.strategy:<15} {e.edges_removed:<8} "
              f"{e.outbreak_reduction*100:>+6.1f}%    "
              f"{e.peak_reduction*100:>+5.1f}%   "
              f"{e.r0_reduction*100:>+5.1f}%   "
              f"{e.structural_entropy:>8.4f}")

    print("=" * 80)


def compute_intervention_efficiency(
    evaluations: List[InterventionEvaluation]
) -> Dict[str, float]:
    """
    Compute intervention efficiency: outbreak reduction per edge removed.

    Higher is better - more bang for the buck.
    """
    efficiency = {}
    for e in evaluations:
        if e.edges_removed > 0:
            efficiency[e.strategy] = e.outbreak_reduction / e.edges_removed
        else:
            efficiency[e.strategy] = 0.0
    return efficiency


if __name__ == "__main__":
    from intervention_baselines import apply_intervention
    from se_maximizer import greedy_se_maximization

    print("=" * 60)
    print("Intervention Evaluation Demo")
    print("=" * 60)

    G = nx.karate_club_graph()
    print(f"\nKarate Club: n={G.number_of_nodes()}, m={G.number_of_edges()}")

    budget = G.number_of_edges() // 10
    beta = 0.3
    gamma = 0.1

    print(f"\nEpidemic parameters: β={beta}, γ={gamma}")
    print(f"Intervention budget: {budget} edges")

    # Apply interventions
    interventions = {}
    edges_removed = {}

    # SE maximization
    removed_se, G_se, _ = greedy_se_maximization(G, budget, verbose=False)
    interventions['SE-max'] = G_se
    edges_removed['SE-max'] = len(removed_se)

    # Baselines
    for strategy in ['hub', 'betweenness', 'random']:
        removed, G_mod = apply_intervention(G, strategy, budget, seed=42)
        interventions[strategy.capitalize()] = G_mod
        edges_removed[strategy.capitalize()] = len(removed)

    # Evaluate
    print("\nRunning epidemic simulations (50 runs per strategy)...")
    evaluations = compare_interventions(
        G, interventions, edges_removed,
        beta, gamma, n_runs=50, model='sir', seed=42
    )

    print_comparison_table(evaluations)

    # Efficiency
    print("\nIntervention Efficiency (outbreak reduction per edge):")
    efficiency = compute_intervention_efficiency(evaluations)
    for strategy, eff in sorted(efficiency.items(), key=lambda x: x[1], reverse=True):
        print(f"  {strategy}: {eff:.4f}")
