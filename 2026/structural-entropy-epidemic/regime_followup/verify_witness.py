"""Independent exact check by connected-subset recurrence, with rational weights."""

from fractions import Fraction
import json
from pathlib import Path

import networkx as nx


def graph_fixture():
    left = nx.complete_graph(7)
    left.remove_edges_from([(0, 1), (0, 2), (0, 3), (0, 4),
                            (1, 5), (2, 5), (3, 6), (4, 6)])
    right = nx.complete_bipartite_graph(range(7, 12), range(12, 17))
    right.remove_edges_from([(7, 13), (7, 14), (8, 12), (9, 12), (10, 15), (11, 16)])
    right.add_edges_from([(0, 7), (0, 12)])
    return left, right


def moments(graph, p):
    """Return E[sum of squared component sizes], E[size at vertex 0 minus 1]."""
    nodes = sorted(graph)
    index = {node: i for i, node in enumerate(nodes)}
    adjacency = [sum(1 << index[v] for v in graph[u]) for u in nodes]
    count = 1 << len(nodes)
    full = count - 1
    edges = [0] * count
    connected = [0] * count
    d = p.denominator
    q = d - p.numerator
    powers = [d ** i for i in range(graph.number_of_edges() + 1)]
    closed = [q ** i for i in range(graph.number_of_edges() + 1)]
    for mask in range(1, count):
        first = mask & -mask
        rest = mask ^ first
        edges[mask] = edges[rest] + (adjacency[first.bit_length() - 1] & rest).bit_count()
        disconnected = 0
        subset = (rest - 1) & rest if rest else 0
        while rest:
            root_part = subset | first
            other = mask ^ root_part
            cut = edges[mask] - edges[root_part] - edges[other]
            disconnected += connected[root_part] * closed[cut] * powers[edges[other]]
            if subset == 0:
                break
            subset = (subset - 1) & rest
        connected[mask] = powers[edges[mask]] - disconnected
    squares = 0
    root_size = 0
    for mask in range(1, count):
        other = full ^ mask
        cut = edges[full] - edges[mask] - edges[other]
        weight = connected[mask] * closed[cut] * powers[edges[other]]
        size = mask.bit_count()
        squares += weight * size**2
        if mask & 1:
            root_size += weight * (size - 1)
    return Fraction(squares, powers[edges[full]]), Fraction(root_size, powers[edges[full]])


def expected_fraction(left, right):
    return (left[0] + right[0] - 1 + 2 * left[1] * right[1]) / 289


def main():
    left, right = graph_fixture()
    whole = nx.compose(left, right)
    assert len(whole) == 17 and whole.number_of_edges() == 34
    assert set(dict(whole.degree()).values()) == {4}
    assert nx.is_connected(whole) and not list(nx.bridges(whole))
    report = {"edges": sorted(tuple(sorted(e)) for e in whole.edges()), "regimes": {}}
    winners = []
    for p in (Fraction(1, 10), Fraction(1, 2)):
        base = [moments(part, p) for part in (left, right)]
        overall = expected_fraction(*base)
        effects = {}
        for i, part in enumerate((left, right)):
            for raw_edge in part.edges():
                edge = tuple(sorted(raw_edge))
                deleted = part.copy()
                deleted.remove_edge(*edge)
                remaining = list(base)
                remaining[i] = moments(deleted, p)
                effects[edge] = overall - expected_fraction(*remaining)
        optimum = max(effects.values())
        best = sorted(edge for edge, value in effects.items() if value == optimum)
        winners.append(set(best))
        report["regimes"][str(p)] = {
            "best_edges": best,
            "effects": [
                {"edge": edge, "exact_fraction": str(effect), "absolute_pp": float(100 * effect)}
                for edge, effect in sorted(effects.items())
            ],
        }
        print(f"p={p}: best edges {best}; reduction {float(100 * optimum):.9f} pp")
    assert winners[0].isdisjoint(winners[1])
    output = Path(__file__).with_name("witness_results.json")
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
