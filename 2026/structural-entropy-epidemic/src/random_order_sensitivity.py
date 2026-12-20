"""Frozen ten-order sensitivity, sim-calibrated regime, all networks/budgets.

Disease seeds are shared across policies/orders, disjoint from calibration.
Between-order variation is reported separately; not 3,000 iid epidemics.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
from full_comparison import (load_all_networks, sequential_accept, random_ranking,
    EVALUATION_SEED, RANDOM_ORDER_SEED, BUDGET_FRACTIONS, GAMMA, RESULTS_DIR)
from epidemic_sim import run_epidemic_ensemble


def worker(args):
    name, g, beta, base = args
    rows, raw = [], {}
    for order in range(10):
        order_seed = RANDOM_ORDER_SEED + order
        seq = sequential_accept(g, random_ranking(g, seed=order_seed), int(.2*g.number_of_edges()))
        for frac in BUDGET_FRACTIONS:
            k = max(1, int(frac*g.number_of_edges()))
            mod = g.copy()
            mod.remove_edges_from(seq[:k])
            assert nx.is_connected(mod) and len(seq[:k]) == k
            res = run_epidemic_ensemble(mod, beta, GAMMA, n_runs=300,
                seed=EVALUATION_SEED, return_raw=True)
            raw[f'order{order}__{frac}'] = res['outbreak_sizes']
            rows.append(dict(network=name, budget_frac=frac, order=order,
                order_seed=order_seed, evaluation_seed=EVALUATION_SEED, n_runs=300,
                outbreak_mean=res['outbreak_size_mean'],
                outbreak_reduction_pct=100*(base-res['outbreak_size_mean'])/base))
    return name, rows, raw


def main():
    p=argparse.ArgumentParser();p.add_argument('--processes',type=int,default=4);a=p.parse_args()
    d=pd.read_csv(RESULTS_DIR/'full_comparison_results.csv')
    base=d[(d.objective=='none') & (d.calib_method=='sim_bisect')].set_index('network')
    jobs=[(name,g,base.loc[name,'beta'],base.loc[name,'outbreak_mean']) for name,g in load_all_networks().items()]
    rows=[]
    out=RESULTS_DIR/'random_order_raw';out.mkdir(exist_ok=True)
    with Pool(a.processes) as pool:
        for name, rr, arrays in pool.imap_unordered(worker,jobs):
            rows.extend(rr);np.savez_compressed(out/f'{name}.npz',**arrays);print(name,'random orders done',flush=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR/'random_order_sensitivity.csv',index=False)


if __name__=='__main__':
    main()
