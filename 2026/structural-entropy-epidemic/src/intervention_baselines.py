#!/usr/bin/env python3
"""
Baseline Intervention Strategies for Epidemic Control

Implements standard network intervention methods:
1. Hub removal (target high-degree nodes/edges)
2. Betweenness removal (target bridges)
3. Random removal (control baseline)
"""

import numpy as np
import networkx as nx
from typing import List, Tuple, Set, Optional


def hub_edge_removal(
    G: nx.Graph,
    budget: int,
    maintain_connectivity: bool = True
) -> Tuple[List[Tuple[int, int]], nx.Graph]:
    """
    Remove edges connected to highest-degree nodes.

    Strategy: Remove edges where at least one endpoint has high degree.

    Args:
        G: Input graph
        budget: Number of edges to remove
        maintain_connectivity: Keep graph connected

    Returns:
        removed_edges, modified_graph
    """
    G = G.copy()
    removed = []

    for _ in range(budget):
        if G.number_of_edges() == 0:
            break

        # Score edges by max endpoint degree
        edge_scores = []
        for u, v in G.edges():
            score = max(G.degree(u), G.degree(v))
            edge_scores.append(((u, v), score))

        edge_scores.sort(key=lambda x: x[1], reverse=True)

        # Find best removable edge
        for (u, v), _ in edge_scores:
            G.remove_edge(u, v)
            if maintain_connectivity and not nx.is_connected(G):
                G.add_edge(u, v)
                continue
            removed.append((u, v))
            break
        else:
            break  # No valid edge found

    return removed, G


def betweenness_edge_removal(
    G: nx.Graph,
    budget: int,
    maintain_connectivity: bool = True,
    recompute_interval: int = 10
) -> Tuple[List[Tuple[int, int]], nx.Graph]:
    """
    Remove edges with highest betweenness centrality.

    These are "bridge" edges that lie on many shortest paths.

    Args:
        G: Input graph
        budget: Number of edges to remove
        maintain_connectivity: Keep graph connected
        recompute_interval: Recompute betweenness every N removals

    Returns:
        removed_edges, modified_graph
    """
    G = G.copy()
    removed = []

    edge_betweenness = None

    for i in range(budget):
        if G.number_of_edges() == 0:
            break

        # Recompute betweenness periodically
        if edge_betweenness is None or i % recompute_interval == 0:
            edge_betweenness = nx.edge_betweenness_centrality(G)

        # Sort by betweenness
        sorted_edges = sorted(edge_betweenness.keys(),
                             key=lambda e: edge_betweenness.get(e, 0),
                             reverse=True)

        # Find best removable edge
        for edge in sorted_edges:
            u, v = edge
            if not G.has_edge(u, v):
                continue

            G.remove_edge(u, v)
            if maintain_connectivity and not nx.is_connected(G):
                G.add_edge(u, v)
                continue

            removed.append((u, v))
            if edge in edge_betweenness:
                del edge_betweenness[edge]
            break
        else:
            break

    return removed, G


def random_edge_removal(
    G: nx.Graph,
    budget: int,
    maintain_connectivity: bool = True,
    seed: int = None
) -> Tuple[List[Tuple[int, int]], nx.Graph]:
    """
    Remove random edges (control baseline).

    Args:
        G: Input graph
        budget: Number of edges to remove
        maintain_connectivity: Keep graph connected
        seed: Random seed

    Returns:
        removed_edges, modified_graph
    """
    if seed is not None:
        np.random.seed(seed)

    G = G.copy()
    removed = []

    edges = list(G.edges())
    np.random.shuffle(edges)

    for u, v in edges:
        if len(removed) >= budget:
            break

        G.remove_edge(u, v)
        if maintain_connectivity and not nx.is_connected(G):
            G.add_edge(u, v)
            continue

        removed.append((u, v))

    return removed, G


def eigenvector_edge_removal(
    G: nx.Graph,
    budget: int,
    maintain_connectivity: bool = True
) -> Tuple[List[Tuple[int, int]], nx.Graph]:
    """
    Remove edges based on eigenvector centrality of endpoints.

    Targets edges connecting influential nodes.
    """
    G = G.copy()
    removed = []

    eigenvector = nx.eigenvector_centrality_numpy(G)

    # Score edges
    edge_scores = []
    for u, v in G.edges():
        score = eigenvector[u] * eigenvector[v]
        edge_scores.append(((u, v), score))

    edge_scores.sort(key=lambda x: x[1], reverse=True)

    for (u, v), _ in edge_scores:
        if len(removed) >= budget:
            break

        G.remove_edge(u, v)
        if maintain_connectivity and not nx.is_connected(G):
            G.add_edge(u, v)
            continue

        removed.append((u, v))

    return removed, G


def apply_intervention(
    G: nx.Graph,
    strategy: str,
    budget: int,
    maintain_connectivity: bool = True,
    seed: int = None
) -> Tuple[List[Tuple[int, int]], nx.Graph]:
    """
    Apply intervention strategy to graph.

    Args:
        G: Input graph
        strategy: One of 'hub', 'betweenness', 'random', 'eigenvector'
        budget: Number of edges to remove
        maintain_connectivity: Keep graph connected
        seed: Random seed (for random strategy)

    Returns:
        removed_edges, modified_graph
    """
    strategies = {
        'hub': lambda: hub_edge_removal(G, budget, maintain_connectivity),
        'betweenness': lambda: betweenness_edge_removal(G, budget, maintain_connectivity),
        'random': lambda: random_edge_removal(G, budget, maintain_connectivity, seed),
        'eigenvector': lambda: eigenvector_edge_removal(G, budget, maintain_connectivity),
    }

    if strategy not in strategies:
        raise ValueError(f"Unknown strategy: {strategy}. Choose from {list(strategies.keys())}")

    return strategies[strategy]()


if __name__ == "__main__":
    print("=" * 60)
    print("Intervention Baselines Demo")
    print("=" * 60)

    G = nx.karate_club_graph()
    print(f"\nKarate Club: n={G.number_of_nodes()}, m={G.number_of_edges()}")

    budget = G.number_of_edges() // 10
    print(f"\nRemoving {budget} edges with each strategy:")

    for strategy in ['hub', 'betweenness', 'random', 'eigenvector']:
        removed, G_mod = apply_intervention(G, strategy, budget, seed=42)
        print(f"\n{strategy.capitalize()}:")
        print(f"  Edges removed: {len(removed)}")
        print(f"  Remaining edges: {G_mod.number_of_edges()}")
        print(f"  Connected: {nx.is_connected(G_mod)}")

        # Show some removed edges
        if removed:
            print(f"  First 3 removed: {removed[:3]}")
