"""Run the locked sparse graph experiment using paired percolation masks."""

import ctypes
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import tempfile
from random import Random

import networkx as nx
import numpy as np


HERE = Path(__file__).resolve().parent
OPENING = (0.25, 0.55)
NUM_SELECTION = 8192
NUM_EVALUATION = 32768
PRACTICAL_PP = 0.25
FAMILY_SIZE = 24


def run_bridge_kernel(path):
    kernel = ctypes.CDLL(str(path)).bridge_effects
    kernel.argtypes = [
        ctypes.c_int, ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.intc, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.uint16, flags="C_CONTIGUOUS"),
    ]
    kernel.restype = None
    return kernel


def integer_effects(kernel, n, edges, masks):
    values = np.zeros(masks.shape, dtype=np.uint16)
    kernel(n, len(edges), np.asarray(edges, dtype=np.intc), len(masks), masks, values)
    return values


def bridge_contract(kernel):
    edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)]
    masks = np.array(list(itertools.product((0, 1), repeat=len(edges))), dtype=np.uint8)
    calculated = integer_effects(kernel, 5, edges, masks)
    expected = np.zeros_like(calculated)
    for i, mask in enumerate(masks):
        graph = nx.Graph()
        graph.add_nodes_from(range(5))
        graph.add_edges_from(edge for edge, open in zip(edges, mask) if open)
        base = sum(len(comp)**2 for comp in nx.connected_components(graph))
        for j, edge in enumerate(edges):
            if mask[j]:
                graph.remove_edge(*edge)
                expected[i, j] = base - sum(len(comp)**2 for comp in nx.connected_components(graph))
                graph.add_edge(*edge)
    if not np.array_equal(calculated, expected):
        raise ValueError("Bridge effects disagree with explicit edge deletion.")
    return int(expected.size)


def connected_regular(n, seed):
    rng = Random(seed)
    while True:
        graph = nx.random_regular_graph(4, n, seed=rng)
        if nx.is_connected(graph):
            return graph


def graph_panel():
    for seed in range(4601, 4605):
        yield "random regular", seed, connected_regular(40, seed), {}
    for seed in range(4701, 4705):
        graph = nx.watts_strogatz_graph(40, 4, 0)
        swaps = nx.connected_double_edge_swap(graph, nswap=8, seed=seed)
        yield "rewired ring", seed, graph, {"successful_swaps": swaps}
    for seed in range(4801, 4805):
        left = connected_regular(20, seed)
        right = nx.relabel_nodes(connected_regular(20, seed + 100), lambda v: v + 20)
        a, b = min(tuple(sorted(e)) for e in left.edges())
        c, d = min(tuple(sorted(e)) for e in right.edges())
        graph = nx.compose(left, right)
        graph.remove_edges_from([(a, b), (c, d)])
        graph.add_edges_from([(a, c), (b, d)])
        yield "two regular blocks", seed, graph, {"right_seed": seed + 100}


def sample(kernel, n, edges, seed, regime, phase, size):
    rng = np.random.default_rng(np.random.SeedSequence([20261202, seed, regime, phase]))
    masks = np.asarray(rng.random((size, len(edges))) < OPENING[regime], dtype=np.uint8)
    return integer_effects(kernel, n, edges, masks)


def summaries(difference):
    count = len(difference)
    mean = float(difference.mean())
    variance = float(difference.var(ddof=1))
    factor = math.log(2 * FAMILY_SIZE / 0.05)
    if np.min(difference) < -0.5 or np.max(difference) > 0.5:
        raise ValueError("The empirical-Bernstein support contract failed.")
    half_bound = math.sqrt(2 * variance * factor / count) + 7 * factor / (3 * (count - 1))
    return {
        "mean_pp": 100 * mean,
        "evaluation_mc_se_pp": 100 * math.sqrt(variance / count),
        "simultaneous_lower_pp": 100 * (mean - half_bound),
    }


def graph_analysis(kernel, family, seed, graph, metadata):
    n = len(graph)
    edges = sorted(tuple(sorted(e)) for e in graph.edges())
    if n != 40 or set(dict(graph.degree()).values()) != {4} or not nx.is_connected(graph):
        raise ValueError("A graph violates the fixed degree or connectedness contract.")
    if next(nx.bridges(graph), None) is not None:
        raise ValueError("A fixed graph has infeasible edges.")
    scores = np.stack([
        sample(kernel, n, edges, seed, regime, 0, NUM_SELECTION).sum(axis=0)
        for regime in range(len(OPENING))
    ])
    regrets = scores.max(axis=1)[:, None] - scores
    laplacian = nx.laplacian_matrix(graph, nodelist=list(range(n))).toarray()
    inverse = np.linalg.pinv(laplacian, hermitian=True)
    resistance = np.array([inverse[u, u] + inverse[v, v] - 2 * inverse[u, v] for u, v in edges])
    betweenness_map = {tuple(sorted(e)): v for e, v in nx.edge_betweenness_centrality(graph).items()}
    betweenness = np.array([betweenness_map[e] for e in edges])
    choices = {
        "low_regime": int(scores[0].argmax()),
        "high_regime": int(scores[1].argmax()),
        "minimax_fixed": int(regrets.max(axis=0).argmin()),
        "effective_resistance": int(np.round(resistance, 12).argmax()),
        "betweenness": int(np.round(betweenness, 12).argmax()),
    }
    regimes = []
    for regime, p in enumerate(OPENING):
        observed = sample(kernel, n, edges, seed, regime, 1, NUM_EVALUATION)
        columns = {name: observed[:, i].astype(float) / (n * n) for name, i in choices.items()}
        columns["uniform"] = observed.mean(axis=1) / (n * n)
        right = "low_regime" if regime == 0 else "high_regime"
        wrong = "high_regime" if regime == 0 else "low_regime"
        regimes.append({
            "p": p,
            "reduction_pp": {name: 100 * float(col.mean()) for name, col in columns.items()},
            "wrong_regime_regret": summaries(columns[right] - columns[wrong]),
            "reference_vs_fixed_pp": {
                name: 100 * float((columns[right] - col).mean())
                for name, col in columns.items() if name not in ("low_regime", "high_regime")
            },
        })
    gate = all(row["wrong_regime_regret"]["simultaneous_lower_pp"] > PRACTICAL_PP for row in regimes)
    print(f"{family:19s} {seed}: "
          + ", ".join(f"{row['wrong_regime_regret']['mean_pp']:+.4f} pp"
                      for row in regimes), flush=True)
    return {
        "family": family, "seed": seed, "graph_metadata": metadata, "edges": edges,
        "selected_edges": {name: edges[i] for name, i in choices.items()},
        "selection_totals": scores.tolist(),
        "regimes": regimes, "passes_practical_gate": gate,
    }


def main():
    with tempfile.TemporaryDirectory(prefix="structural_entropy_bridge_") as temporary:
        library = Path(temporary) / "bridge.so"
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC",
                        str(HERE / "bridge_effects.cpp"), "-o", str(library)], check=True)
        kernel = run_bridge_kernel(library)
        contract_count = bridge_contract(kernel)
        graphs = [graph_analysis(kernel, *inputs) for inputs in graph_panel()]
    passing = sum(row["passes_practical_gate"] for row in graphs)
    report = {
        "numpy": np.__version__, "networkx": nx.__version__, "graphs": graphs,
        "protocol_sha256": hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest(),
        "selection_draws_per_cell": NUM_SELECTION, "evaluation_draws_per_cell": NUM_EVALUATION,
        "brute_force_edge_mask_checks": contract_count, "passing_graphs": passing, "gate": passing >= 6,
    }
    (HERE / "sparse_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Gate: {passing}/{len(graphs)} graphs (six required)", flush=True)


if __name__ == "__main__":
    main()
