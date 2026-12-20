"""Focused regression checks for weighting, seeds and entropy interventions."""
import json
from pathlib import Path
import networkx as nx
import numpy as np
import full_comparison as f
from epidemic_sim import run_epidemic_ensemble


def main():
    g = nx.karate_club_graph()
    original = f.spectral_radius(g)
    for _, _, a in g.edges(data=True):
        a['weight'] = 999
    assert np.isclose(f.spectral_radius(g), original)
    assert np.isclose(original, 6.72569772763173)
    assert len({f.SEED, f.CALIBRATION_SEED, f.EVALUATION_SEED, f.LABEL_SEED}) == 4
    assert f.CALIBRATION_SEED + f.BISECT_N_RUNS < f.EVALUATION_SEED
    assert f.EVALUATION_SEED + 300 < f.LABEL_SEED
    networks = f.load_all_networks()
    assert len(networks) == 9
    assert all('weight' not in a and 'contact_count' in a for g in networks.values() for _, _, a in g.edges(data=True))
    check = f.validate_se_equivalence()
    assert check['match'], check
    for objective in f.OBJECTIVES:
        g = networks['Karate']
        seq = f.compute_removal_sequence(g, objective, 8)
        assert len(seq) == 8 and len(set(map(frozenset, seq))) == 8
        altered = g.copy()
        altered.remove_edges_from(seq)
        assert nx.is_connected(altered)
    r0 = run_epidemic_ensemble(nx.path_graph(4), .2, .1, n_runs=8, seed=0, return_raw=True)
    r1 = run_epidemic_ensemble(nx.path_graph(4), .2, .1, n_runs=8, seed=0, return_raw=True)
    assert np.array_equal(r0['outbreak_sizes'], r1['outbreak_sizes'])
    receipt = {'contracts_pass': True, 'networks': len(networks), 'karate_unweighted_radius': original,
               'analytic_vs_slow_entropy': {k:v for k,v in check.items() if k in ['match','slow_se','fast_se']}}
    (Path(__file__).resolve().parents[1] / 'revision_2026-10-15/contracts.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
