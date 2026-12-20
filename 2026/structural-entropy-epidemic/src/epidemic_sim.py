#!/usr/bin/env python3
"""
Epidemic Simulation (SIR and SIS models)

Simulates disease spread on networks to evaluate intervention strategies.
"""

import numpy as np
import networkx as nx
from typing import List, Tuple, Dict, Set, Optional
from dataclasses import dataclass
from enum import Enum
import random


class State(Enum):
    SUSCEPTIBLE = 0
    INFECTED = 1
    RECOVERED = 2


@dataclass
class EpidemicResult:
    """Results from an epidemic simulation."""
    outbreak_size: float          # Fraction of nodes ever infected
    peak_infected: float          # Max fraction infected at any time
    peak_time: int                # Time step of peak
    duration: int                 # Time steps until no more infected
    time_series: List[Tuple[int, int, int]]  # (S, I, R) at each step
    r0_estimate: float            # Estimated R0 from early growth


def simulate_sir(
    G: nx.Graph,
    beta: float,
    gamma: float,
    initial_infected: Optional[Set[int]] = None,
    n_initial: int = 1,
    max_steps: int = 1000,
    seed: int = None
) -> EpidemicResult:
    """
    Simulate SIR epidemic on network.

    Args:
        G: Network graph
        beta: Transmission probability per edge per time step
        gamma: Recovery probability per time step
        initial_infected: Set of initially infected nodes (or None to pick randomly)
        n_initial: Number of initial infected if not specified
        max_steps: Maximum simulation steps
        seed: Random seed

    Returns:
        EpidemicResult with outbreak statistics
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    n = G.number_of_nodes()
    nodes = list(G.nodes())

    # Initialize states
    states = {node: State.SUSCEPTIBLE for node in nodes}

    if initial_infected is None:
        initial_infected = set(np.random.choice(nodes, size=min(n_initial, n), replace=False))

    for node in initial_infected:
        states[node] = State.INFECTED

    # Track time series
    time_series = []

    def count_states():
        s = sum(1 for v in states.values() if v == State.SUSCEPTIBLE)
        i = sum(1 for v in states.values() if v == State.INFECTED)
        r = sum(1 for v in states.values() if v == State.RECOVERED)
        return (s, i, r)

    time_series.append(count_states())

    # Track for R0 estimation
    infections_by_gen = [len(initial_infected)]
    current_gen_infected = initial_infected.copy()

    step = 0
    peak_infected = len(initial_infected)
    peak_time = 0

    while step < max_steps:
        s, i, r = time_series[-1]
        if i == 0:
            break

        # Find currently infected
        infected = [node for node, state in states.items() if state == State.INFECTED]

        # Transmission phase
        newly_infected = set()
        for node in infected:
            for neighbor in G.neighbors(node):
                if states[neighbor] == State.SUSCEPTIBLE:
                    if random.random() < beta:
                        newly_infected.add(neighbor)

        # Recovery phase
        newly_recovered = set()
        for node in infected:
            if random.random() < gamma:
                newly_recovered.add(node)

        # Update states
        for node in newly_infected:
            states[node] = State.INFECTED
        for node in newly_recovered:
            states[node] = State.RECOVERED

        # Track for R0
        if step < 5:  # Only track early generations
            infections_by_gen.append(len(newly_infected))

        # Record
        time_series.append(count_states())
        current_infected = time_series[-1][1]

        if current_infected > peak_infected:
            peak_infected = current_infected
            peak_time = step + 1

        step += 1

    # Compute statistics
    total_infected = sum(1 for state in states.values() if state != State.SUSCEPTIBLE)
    outbreak_size = total_infected / n

    # Estimate R0 from early growth
    if len(infections_by_gen) > 2 and infections_by_gen[0] > 0:
        ratios = [infections_by_gen[i+1] / infections_by_gen[i]
                  for i in range(min(3, len(infections_by_gen)-1))
                  if infections_by_gen[i] > 0]
        r0_estimate = np.mean(ratios) if ratios else 0.0
    else:
        r0_estimate = 0.0

    return EpidemicResult(
        outbreak_size=outbreak_size,
        peak_infected=peak_infected / n,
        peak_time=peak_time,
        duration=step,
        time_series=time_series,
        r0_estimate=r0_estimate
    )


def simulate_sis(
    G: nx.Graph,
    beta: float,
    gamma: float,
    initial_infected: Optional[Set[int]] = None,
    n_initial: int = 1,
    max_steps: int = 1000,
    equilibrium_window: int = 100,
    seed: int = None
) -> EpidemicResult:
    """
    Simulate SIS epidemic (infected can become susceptible again).

    Args:
        G: Network graph
        beta: Transmission probability
        gamma: Recovery probability
        initial_infected: Initially infected nodes
        n_initial: Number of initial infected
        max_steps: Maximum steps
        equilibrium_window: Steps to average for equilibrium detection
        seed: Random seed

    Returns:
        EpidemicResult
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    n = G.number_of_nodes()
    nodes = list(G.nodes())

    # Initialize
    is_infected = {node: False for node in nodes}

    if initial_infected is None:
        initial_infected = set(np.random.choice(nodes, size=min(n_initial, n), replace=False))

    for node in initial_infected:
        is_infected[node] = True

    time_series = []

    def count_infected():
        return sum(1 for v in is_infected.values() if v)

    i = count_infected()
    time_series.append((n - i, i, 0))  # SIS has no R

    peak_infected = i
    peak_time = 0

    for step in range(max_steps):
        infected_nodes = [node for node, inf in is_infected.items() if inf]

        if not infected_nodes:
            break

        # Transmission
        newly_infected = set()
        for node in infected_nodes:
            for neighbor in G.neighbors(node):
                if not is_infected[neighbor]:
                    if random.random() < beta:
                        newly_infected.add(neighbor)

        # Recovery (back to susceptible)
        newly_recovered = set()
        for node in infected_nodes:
            if random.random() < gamma:
                newly_recovered.add(node)

        # Update
        for node in newly_infected:
            is_infected[node] = True
        for node in newly_recovered:
            is_infected[node] = False

        i = count_infected()
        time_series.append((n - i, i, 0))

        if i > peak_infected:
            peak_infected = i
            peak_time = step + 1

        # Check for equilibrium
        if step > equilibrium_window:
            recent = [ts[1] for ts in time_series[-equilibrium_window:]]
            if np.std(recent) < 0.01 * n:
                break

    # For SIS, outbreak size is equilibrium prevalence
    final_infected = time_series[-1][1] / n

    return EpidemicResult(
        outbreak_size=final_infected,
        peak_infected=peak_infected / n,
        peak_time=peak_time,
        duration=len(time_series),
        time_series=time_series,
        r0_estimate=beta * np.mean([d for _, d in G.degree()]) / gamma
    )


def run_epidemic_ensemble(
    G: nx.Graph,
    beta: float,
    gamma: float,
    n_runs: int = 100,
    model: str = 'sir',
    seed: int = None,
    return_raw: bool = False
) -> Dict[str, float]:
    """
    Run multiple epidemic simulations and return averaged results.

    Args:
        G: Network
        beta, gamma: Epidemic parameters
        n_runs: Number of simulations
        model: 'sir' or 'sis'
        seed: Base random seed
        return_raw: if True, also include the raw per-realization outbreak_size
            array under key 'outbreak_sizes' (Round-2 addition: needed to compute
            takeoff probability / conditional outbreak size and to validate R0
            calibration; does not alter the simulation dynamics or any existing
            aggregate statistic -- purely additive and opt-in, default off).

    Returns:
        Dictionary with mean and std of outbreak metrics
    """
    outbreak_sizes = []
    peak_infecteds = []
    durations = []
    r0s = []

    sim_func = simulate_sir if model == 'sir' else simulate_sis

    for i in range(n_runs):
        run_seed = seed + i if seed is not None else None
        result = sim_func(G, beta, gamma, seed=run_seed)
        outbreak_sizes.append(result.outbreak_size)
        peak_infecteds.append(result.peak_infected)
        durations.append(result.duration)
        r0s.append(result.r0_estimate)

    out = {
        'outbreak_size_mean': np.mean(outbreak_sizes),
        'outbreak_size_std': np.std(outbreak_sizes),
        'peak_infected_mean': np.mean(peak_infecteds),
        'peak_infected_std': np.std(peak_infecteds),
        'duration_mean': np.mean(durations),
        'duration_std': np.std(durations),
        'r0_mean': np.mean(r0s),
        'r0_std': np.std(r0s),
    }
    if return_raw:
        out['outbreak_sizes'] = np.array(outbreak_sizes)
    return out


def estimate_epidemic_threshold(G: nx.Graph) -> float:
    """
    Estimate epidemic threshold for SIS model.

    For SIS on networks: β_c ≈ 1 / λ_max(A)
    where λ_max is the largest eigenvalue of adjacency matrix.
    """
    A = nx.adjacency_matrix(G).astype(float)
    eigenvalues = np.linalg.eigvalsh(A.toarray())
    lambda_max = max(eigenvalues)
    return 1.0 / lambda_max if lambda_max > 0 else float('inf')


if __name__ == "__main__":
    print("=" * 60)
    print("Epidemic Simulation Demo")
    print("=" * 60)

    # Test on Karate Club
    G = nx.karate_club_graph()
    print(f"\nKarate Club: n={G.number_of_nodes()}, m={G.number_of_edges()}")

    # Estimate threshold
    threshold = estimate_epidemic_threshold(G)
    print(f"Epidemic threshold (β/γ): {threshold:.4f}")

    # Run SIR above threshold
    beta = 0.3
    gamma = 0.1
    print(f"\nSIR with β={beta}, γ={gamma} (R0_approx={(beta/gamma) * np.mean([d for _,d in G.degree()]):.2f})")

    results = run_epidemic_ensemble(G, beta, gamma, n_runs=50, model='sir', seed=42)
    print(f"  Outbreak size: {results['outbreak_size_mean']:.3f} ± {results['outbreak_size_std']:.3f}")
    print(f"  Peak infected: {results['peak_infected_mean']:.3f} ± {results['peak_infected_std']:.3f}")
    print(f"  Duration: {results['duration_mean']:.1f} ± {results['duration_std']:.1f}")

    # Run SIS
    print(f"\nSIS with β={beta}, γ={gamma}")
    results_sis = run_epidemic_ensemble(G, beta, gamma, n_runs=50, model='sis', seed=42)
    print(f"  Equilibrium prevalence: {results_sis['outbreak_size_mean']:.3f} ± {results_sis['outbreak_size_std']:.3f}")
