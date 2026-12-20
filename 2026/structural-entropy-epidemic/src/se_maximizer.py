#!/usr/bin/env python3
"""
Structural Entropy Maximization via Edge Removal

Goal: Find edges to remove that MAXIMIZE structural entropy,
making random walk dynamics unpredictable and disrupting disease spread.

This is the OPPOSITE of community detection (which minimizes SE).
"""

import sys
import os

def _sota_src_dir():
    """Locate community_detection_sota/src from the repo root (works after folder moves)."""
    from pathlib import Path as _P
    here = _P(__file__).resolve()
    for parent in here.parents:
        cand = parent / "structural_entropy-main" / "community_detection" / "community_detection_sota" / "src"
        if cand.is_dir():
            return str(cand)
    return str(here.parent.parent.parent / "community_detection" / "community_detection_sota" / "src")

sys.path.insert(0, _sota_src_dir())

import numpy as np
import networkx as nx
from typing import List, Tuple, Dict, Set, Optional
from collections import defaultdict
import math
import time

# Try GPU acceleration
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

from structural_entropy import structural_entropy


def compute_se_fast(G: nx.Graph, eps: float = 1e-10) -> float:
    """
    Compute structural entropy with singleton partition (each node = own community).
    This is the relevant SE for epidemic intervention.
    """
    vol_G = sum(d for _, d in G.degree())
    if vol_G == 0:
        return 0.0

    H = 0.0
    for node in G.nodes():
        d = G.degree(node)
        if d > 0:
            p = d / vol_G
            H -= p * math.log2(p)

    return H


def compute_se_with_partition(G: nx.Graph, partition: Dict[int, int] = None,
                               eps: float = 1e-10) -> float:
    """
    Compute 2D structural entropy with given partition.
    If partition is None, use singleton partition.
    """
    if partition is None:
        return compute_se_fast(G)
    return structural_entropy(G, partition, eps)


def greedy_se_maximization(
    G: nx.Graph,
    budget: int,
    maintain_connectivity: bool = True,
    verbose: bool = True
) -> Tuple[List[Tuple[int, int]], nx.Graph, float]:
    """
    Greedily remove edges to maximize structural entropy.

    Args:
        G: Input graph
        budget: Number of edges to remove
        maintain_connectivity: If True, only remove edges that keep graph connected
        verbose: Print progress

    Returns:
        removed_edges: List of removed edges
        G_modified: Modified graph
        final_se: Final structural entropy
    """
    G = G.copy()
    removed_edges = []

    initial_se = compute_se_fast(G)
    if verbose:
        print(f"Initial SE: {initial_se:.4f}, Edges: {G.number_of_edges()}")

    for i in range(budget):
        if G.number_of_edges() == 0:
            break

        best_edge = None
        best_se = compute_se_fast(G)

        # Try removing each edge
        edges = list(G.edges())
        for u, v in edges:
            # Temporarily remove edge
            G.remove_edge(u, v)

            # Check connectivity constraint
            if maintain_connectivity and not nx.is_connected(G):
                G.add_edge(u, v)
                continue

            # Compute new SE
            new_se = compute_se_fast(G)

            if new_se > best_se:
                best_se = new_se
                best_edge = (u, v)

            # Restore edge
            G.add_edge(u, v)

        if best_edge is None:
            if verbose:
                print(f"  No valid edge to remove at step {i+1}")
            break

        # Remove best edge permanently
        G.remove_edge(*best_edge)
        removed_edges.append(best_edge)

        if verbose and (i + 1) % max(1, budget // 10) == 0:
            print(f"  Step {i+1}/{budget}: Removed {best_edge}, SE: {best_se:.4f}")

    final_se = compute_se_fast(G)
    if verbose:
        print(f"Final SE: {final_se:.4f}, Edges removed: {len(removed_edges)}")
        print(f"SE increase: {final_se - initial_se:.4f} ({100*(final_se-initial_se)/initial_se:.1f}%)")

    return removed_edges, G, final_se


def fast_greedy_se_maximization(
    G: nx.Graph,
    budget: int,
    sample_frac: float = 0.3,
    maintain_connectivity: bool = True,
    verbose: bool = True
) -> Tuple[List[Tuple[int, int]], nx.Graph, float]:
    """
    Faster greedy SE maximization using edge sampling.

    Instead of trying all edges, sample a fraction each iteration.
    """
    G = G.copy()
    removed_edges = []

    initial_se = compute_se_fast(G)
    if verbose:
        print(f"Initial SE: {initial_se:.4f}, Edges: {G.number_of_edges()}")

    for i in range(budget):
        if G.number_of_edges() == 0:
            break

        edges = list(G.edges())
        n_sample = max(1, int(len(edges) * sample_frac))
        sample_edges = np.random.choice(len(edges), size=min(n_sample, len(edges)), replace=False)

        best_edge = None
        best_se = compute_se_fast(G)

        for idx in sample_edges:
            u, v = edges[idx]
            G.remove_edge(u, v)

            if maintain_connectivity and not nx.is_connected(G):
                G.add_edge(u, v)
                continue

            new_se = compute_se_fast(G)
            if new_se > best_se:
                best_se = new_se
                best_edge = (u, v)

            G.add_edge(u, v)

        if best_edge is None:
            # Fall back to full search if sampling finds nothing
            for u, v in edges:
                if (u, v) in [(edges[j][0], edges[j][1]) for j in sample_edges]:
                    continue
                G.remove_edge(u, v)
                if maintain_connectivity and not nx.is_connected(G):
                    G.add_edge(u, v)
                    continue
                new_se = compute_se_fast(G)
                if new_se > best_se:
                    best_se = new_se
                    best_edge = (u, v)
                G.add_edge(u, v)

        if best_edge is None:
            break

        G.remove_edge(*best_edge)
        removed_edges.append(best_edge)

        if verbose and (i + 1) % max(1, budget // 10) == 0:
            print(f"  Step {i+1}/{budget}: Removed {best_edge}, SE: {best_se:.4f}")

    final_se = compute_se_fast(G)
    if verbose:
        print(f"Final SE: {final_se:.4f}, Edges removed: {len(removed_edges)}")

    return removed_edges, G, final_se


def betweenness_edge_ranking(G: nx.Graph) -> List[Tuple[int, int]]:
    """Rank edges by betweenness centrality (descending)."""
    edge_betweenness = nx.edge_betweenness_centrality(G)
    return sorted(edge_betweenness.keys(), key=lambda e: edge_betweenness[e], reverse=True)


def degree_product_edge_ranking(G: nx.Graph) -> List[Tuple[int, int]]:
    """Rank edges by product of endpoint degrees (descending)."""
    edges_with_score = []
    for u, v in G.edges():
        score = G.degree(u) * G.degree(v)
        edges_with_score.append(((u, v), score))
    edges_with_score.sort(key=lambda x: x[1], reverse=True)
    return [e for e, _ in edges_with_score]


def se_delta_edge_ranking(G: nx.Graph, sample_size: int = None) -> List[Tuple[int, int]]:
    """
    Rank edges by SE increase when removed.

    This is expensive O(m^2) but gives the true greedy ranking.
    Use sample_size to limit computation.
    """
    current_se = compute_se_fast(G)
    edges = list(G.edges())

    if sample_size and sample_size < len(edges):
        edges = [edges[i] for i in np.random.choice(len(edges), sample_size, replace=False)]

    edge_deltas = []
    for u, v in edges:
        G.remove_edge(u, v)
        if nx.is_connected(G):
            new_se = compute_se_fast(G)
            delta = new_se - current_se
        else:
            delta = -float('inf')  # Penalize disconnecting edges
        G.add_edge(u, v)
        edge_deltas.append(((u, v), delta))

    edge_deltas.sort(key=lambda x: x[1], reverse=True)
    return [e for e, _ in edge_deltas]


if __name__ == "__main__":
    print("=" * 60)
    print("SE Maximization Demo")
    print("=" * 60)

    # Test on Karate Club
    G = nx.karate_club_graph()
    print(f"\nKarate Club: n={G.number_of_nodes()}, m={G.number_of_edges()}")

    # Remove 10% of edges
    budget = G.number_of_edges() // 10
    print(f"\nRemoving {budget} edges to maximize SE:")

    removed, G_mod, final_se = greedy_se_maximization(G, budget, verbose=True)

    print(f"\nRemoved edges: {removed}")

    # Compare with random removal
    print("\n--- Comparison with Random Removal ---")
    G_random = G.copy()
    edges = list(G_random.edges())
    random_removed = [edges[i] for i in np.random.choice(len(edges), budget, replace=False)]
    for e in random_removed:
        G_random.remove_edge(*e)
    random_se = compute_se_fast(G_random)
    print(f"Random removal SE: {random_se:.4f}")
    print(f"Greedy removal SE: {final_se:.4f}")
    print(f"Improvement over random: {final_se - random_se:.4f}")
