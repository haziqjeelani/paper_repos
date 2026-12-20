#!/usr/bin/env python3
"""
Adaptive-protocol and 2D structural-resistance controls on all nine empirical networks.

Evaluates five adaptive connectivity-preserving edge-removal objectives on the exact
same nine unweighted benchmark networks, removal budgets (5%, 10%, 20%), and
transmissibility calibrations (Nominal r=1.5, Nominal r=2.5, Takeoff-calibrated):
  1. se_max                  : adaptive 1D singleton structural entropy H^1
  2. degree_product_adaptive : adaptive sequential d_u * d_v
  3. se2d_resistance         : greedy 2D structural resistance R = H^1 - H^2 (Li et al. 2016)
  4. community_bridge_adapt  : adaptive inverse inter-community cut count
  5. betweenness_adaptive    : periodically recomputed exact Brandes edge betweenness

Uses identical synchronous SIR dynamics (gamma=0.1, 300 paired evaluation runs per cell).
"""

import csv
import ctypes
import json
import math
import os
import random
import subprocess
import time
from collections import Counter, deque
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('SE_EPIDEMIC_DATA', os.path.join(BASE, 'data'))
SCRATCH = os.path.dirname(os.path.abspath(__file__))

KARATE_EDGES = [
    (0,1),(0,2),(0,3),(0,4),(0,5),(0,6),(0,7),(0,8),(0,10),(0,11),(0,12),(0,13),(0,17),(0,19),(0,21),(0,31),
    (1,2),(1,3),(1,7),(1,13),(1,17),(1,19),(1,21),(1,30),
    (2,3),(2,7),(2,8),(2,9),(2,13),(2,27),(2,28),(2,32),
    (3,7),(3,12),(3,13),
    (4,6),(4,10),
    (5,6),(5,10),(5,16),
    (6,16),
    (8,30),(8,32),(8,33),
    (9,33),
    (13,33),
    (14,32),(14,33),
    (15,32),(15,33),
    (18,32),(18,33),
    (19,33),
    (20,32),(20,33),
    (22,32),(22,33),
    (23,25),(23,27),(23,29),(23,32),(23,33),
    (24,25),(24,27),(24,31),
    (25,31),
    (26,29),(26,33),
    (27,33),
    (28,31),(28,33),
    (29,32),(29,33),
    (30,32),(30,33),
    (31,32),(31,33),
    (32,33),
]

# Compile C99 kernels
so_path = os.path.join(SCRATCH, 'libgraph_kernels.so')
subprocess.run(['gcc', '-O3', '-shared', '-fPIC', os.path.join(SCRATCH, 'graph_kernels.c'), '-o', so_path], check=True)
lib = ctypes.CDLL(so_path)
lib.brandes_edge_betweenness.argtypes = [
    ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.uint8, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS'),
]
lib.find_bridges.argtypes = [
    ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.uint8, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.uint8, flags='C_CONTIGUOUS'),
]
lib.find_bridges.restype = ctypes.c_int


def build_lcc(raw_edges):
    adj = {}
    for u, v in raw_edges:
        if u == v:
            continue
        adj.setdefault(u, [])
        adj.setdefault(v, [])
        if v not in adj[u]:
            adj[u].append(v)
            adj[v].append(u)
    mapping = {node: idx for idx, node in enumerate(adj.keys())}
    n0 = len(mapping)
    adj0 = [[] for _ in range(n0)]
    for u, nbrs in adj.items():
        ui = mapping[u]
        for v in nbrs:
            adj0[ui].append(mapping[v])
    seen = [False] * n0
    best = []
    for s in range(n0):
        if not seen[s]:
            comp = []
            q = deque([s])
            seen[s] = True
            while q:
                x = q.popleft()
                comp.append(x)
                for y in adj0[x]:
                    if not seen[y]:
                        seen[y] = True
                        q.append(y)
            if len(comp) > len(best):
                best = comp
    best_set = set(best)
    keep = [u for u in range(n0) if u in best_set]
    remap = {u: i for i, u in enumerate(keep)}
    n = len(keep)
    edges = []
    for u in keep:
        ui = remap[u]
        for v in adj0[u]:
            if v in best_set:
                vi = remap[v]
                if ui < vi:
                    edges.append((ui, vi))
    edges.sort()
    return n, edges


def make_csr(n, edges):
    m = len(edges)
    adj = [[] for _ in range(n)]
    for eid, (u, v) in enumerate(edges):
        adj[u].append((v, eid))
        adj[v].append((u, eid))
    offsets = np.zeros(n + 1, dtype=np.int32)
    nbrs = np.zeros(2 * m, dtype=np.int32)
    eids = np.zeros(2 * m, dtype=np.int32)
    pos = 0
    for u in range(n):
        offsets[u] = pos
        for v, eid in adj[u]:
            nbrs[pos] = v
            eids[pos] = eid
            pos += 1
    offsets[n] = pos
    return offsets, nbrs, eids


def load_all():
    def load_tij(p):
        raw = []
        with open(p) as f:
            for l in f:
                ps = l.split()
                if len(ps) >= 3:
                    raw.append((int(ps[1]), int(ps[2])))
        return build_lcc(raw)
    def load_mtx(p):
        raw = []
        with open(p) as f:
            ls = [l for l in f if not l.startswith('%')]
        for l in ls[1:]:
            ps = l.split()
            if len(ps) >= 2:
                raw.append((int(ps[0]), int(ps[1])))
        return build_lcc(raw)
    def load_snap(p):
        raw = []
        with open(p) as f:
            for l in f:
                if l.startswith('#') or not l.strip():
                    continue
                ps = l.split()
                raw.append((int(ps[0]), int(ps[1])))
        return build_lcc(raw)
    nets = {}
    for name in ['InVS13', 'InVS15', 'LH10', 'LyonSchool', 'SFHH', 'Thiers13']:
        nets[name] = load_tij(os.path.join(DATA, 'sociopatterns', f'tij_{name}.dat'))
    nets['Karate'] = build_lcc(KARATE_EDGES)
    nets['Dolphins'] = load_mtx(os.path.join(DATA, 'network_repository', 'soc-dolphins.mtx'))
    nets['EmailEUCore'] = load_snap(os.path.join(DATA, 'snap', 'email-Eu-core.txt'))
    return nets


def louvain_partition(n, edges, seed=42):
    """Standard deterministic Louvain modularity maximization (resolution=1.0)."""
    rng = np.random.default_rng(seed)
    # Build weighted supergraph representation
    m2 = 2.0 * len(edges)
    orig_map = list(range(n))
    cur_n = n
    cur_adj = [{} for _ in range(cur_n)]
    for u, v in edges:
        cur_adj[u][v] = cur_adj[u].get(v, 0.0) + 1.0
        cur_adj[v][u] = cur_adj[v].get(u, 0.0) + 1.0

    while True:
        comm = list(range(cur_n))
        deg = [sum(cur_adj[u].values()) for u in range(cur_n)]
        # Note self-loops count once in cur_adj[u][u] if stored as 2*w or w; store full weight sum
        tot = list(deg)
        improved_any = False
        while True:
            moved = False
            order = rng.permutation(cur_n)
            for u in order:
                cu = comm[u]
                ku = deg[u]
                self_w = cur_adj[u].get(u, 0.0)
                nbr_w = {}
                for v, w in cur_adj[u].items():
                    if v != u:
                        cv = comm[v]
                        nbr_w[cv] = nbr_w.get(cv, 0.0) + w
                tot[cu] -= ku
                best_c = cu
                best_gain = 0.0
                base_in = nbr_w.get(cu, 0.0)
                base_score = base_in - (tot[cu] * ku) / m2
                for c, w_in in nbr_w.items():
                    score = w_in - (tot[c] * ku) / m2
                    gain = score - base_score
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_c = c
                comm[u] = best_c
                tot[best_c] += ku
                if best_c != cu:
                    moved = True
                    improved_any = True
            if not moved:
                break
        if not improved_any:
            break
        # Compress communities
        uniq = sorted(set(comm))
        c_remap = {c: i for i, c in enumerate(uniq)}
        new_n = len(uniq)
        orig_map = [c_remap[comm[x]] for x in orig_map]
        new_adj = [{} for _ in range(new_n)]
        for u in range(cur_n):
            cu = c_remap[comm[u]]
            for v, w in cur_adj[u].items():
                cv = c_remap[comm[v]]
                new_adj[cu][cv] = new_adj[cu].get(cv, 0.0) + w
        cur_n = new_n
        cur_adj = new_adj
    return orig_map


def is_connected_without(n, offsets, nbrs, eids, active, skip_eid):
    seen = [False] * n
    q = deque([0])
    seen[0] = True
    cnt = 1
    while q:
        u = q.popleft()
        for k in range(offsets[u], offsets[u + 1]):
            eid = eids[k]
            if eid == skip_eid or not active[eid]:
                continue
            v = nbrs[k]
            if not seen[v]:
                seen[v] = True
                cnt += 1
                q.append(v)
    return cnt == n


def greedy_adaptive_sequence(n, edges, offsets, nbrs, eids, mode, max_budget, comm=None, seed=42):
    m = len(edges)
    u_arr = np.array([e[0] for e in edges], dtype=np.int32)
    v_arr = np.array([e[1] for e in edges], dtype=np.int32)
    active = np.ones(m, dtype=np.uint8)
    is_bridge = np.zeros(m, dtype=np.uint8)
    deg = np.zeros(n, dtype=np.float64)
    for u, v in edges:
        deg[u] += 1.0
        deg[v] += 1.0

    # For 2D resistance R = H^1 - H^2 = sum_a ((V_a - g_a)/V) * log2(V / V_a)
    if mode in ('se2d_resistance', 'community_bridge_adapt'):
        n_comm = max(comm) + 1
        c_u = np.array([comm[e[0]] for e in edges], dtype=np.int32)
        c_v = np.array([comm[e[1]] for e in edges], dtype=np.int32)
        V_c = np.zeros(n_comm, dtype=np.float64)
        g_c = np.zeros(n_comm, dtype=np.float64)
        pair_counts = Counter()
        for eid, (u, v) in enumerate(edges):
            cu, cv = comm[u], comm[v]
            V_c[cu] += 1.0
            V_c[cv] += 1.0
            if cu != cv:
                g_c[cu] += 1.0
                g_c[cv] += 1.0
                pair_counts[(min(cu, cv), max(cu, cv))] += 1
        # Fixed random tie-breaker matching information_flow_ranking(seed=42)
        rng = np.random.default_rng(seed)
        tie_noise = rng.random(m) * 1e-11

    accepted = []
    cb_buf = np.zeros(m, dtype=np.float64)
    # Recompute exact Brandes betweenness 20 times across the 20% budget (every 1% of |E|, min every 1 step)
    bw_interval = max(1, max_budget // 20)
    br_interval = 25

    for step in range(max_budget):
        if step % br_interval == 0:
            lib.find_bridges(n, m, offsets, nbrs, eids, active, is_bridge)

        cand = np.flatnonzero((active == 1) & (is_bridge == 0))
        if len(cand) == 0:
            lib.find_bridges(n, m, offsets, nbrs, eids, active, is_bridge)
            cand = np.flatnonzero((active == 1) & (is_bridge == 0))
            if len(cand) == 0:
                break

        if mode == 'se_max':
            du = deg[u_arr[cand]]
            dv = deg[v_arr[cand]]
            # Exact g(du) + g(dv)
            def gfunc(d):
                return d * np.log2(d) - np.where(d > 1, (d - 1.0) * np.log2(np.where(d > 1, d - 1.0, 1.0)), 0.0)
            scores = gfunc(du) + gfunc(dv)
            order = cand[np.argsort(-scores, kind='mergesort')]

        elif mode == 'degree_product_adaptive':
            scores = deg[u_arr[cand]] * deg[v_arr[cand]]
            order = cand[np.argsort(-scores, kind='mergesort')]

        elif mode == 'se2d_resistance':
            # R(G) = sum_a ((V_a - g_a)/V) * log2(V / V_a)
            # = log2(V)*(1 - sum g_a / V) - (1/V) * sum_a (V_a - g_a) log2(V_a)
            V_tot = float(V_c.sum())
            V_new = V_tot - 2.0
            sum_g = float(g_c.sum())
            term = np.where(V_c > 0, (V_c - g_c) * np.log2(np.where(V_c > 0, V_c, 1.0)), 0.0)
            base_S = float(term.sum())

            cu = c_u[cand]
            cv = c_v[cand]
            same = (cu == cv)

            # Case 1: intra-community edge (cu == cv): V_a -> V_a - 2, g_a unchanged, sum_g unchanged
            Va_same = V_c[cu]
            ga_same = g_c[cu]
            old_t_same = np.where(Va_same > 0, (Va_same - ga_same) * np.log2(np.where(Va_same > 0, Va_same, 1.0)), 0.0)
            Va_s_new = Va_same - 2.0
            new_t_same = np.where(Va_s_new > 0, (Va_s_new - ga_same) * np.log2(np.where(Va_s_new > 0, Va_s_new, 1.0)), 0.0)
            S_same = base_S - old_t_same + new_t_same
            R_same = math.log2(V_new) * (1.0 - sum_g / V_new) - S_same / V_new

            # Case 2: inter-community edge (cu != cv): V_cu -> V_cu-1, g_cu -> g_cu-1 (so V-g unchanged!), sum_g -> sum_g - 2
            Va = V_c[cu]; ga = g_c[cu]
            Vb = V_c[cv]; gb = g_c[cv]
            old_ta = np.where(Va > 0, (Va - ga) * np.log2(np.where(Va > 0, Va, 1.0)), 0.0)
            old_tb = np.where(Vb > 0, (Vb - gb) * np.log2(np.where(Vb > 0, Vb, 1.0)), 0.0)
            Va_n = Va - 1.0; Vb_n = Vb - 1.0
            new_ta = np.where(Va_n > 0, (Va - ga) * np.log2(np.where(Va_n > 0, Va_n, 1.0)), 0.0)
            new_tb = np.where(Vb_n > 0, (Vb - gb) * np.log2(np.where(Vb_n > 0, Vb_n, 1.0)), 0.0)
            S_diff = base_S - old_ta - old_tb + new_ta + new_tb
            R_diff = math.log2(V_new) * (1.0 - (sum_g - 2.0) / V_new) - S_diff / V_new

            scores = np.where(same, R_same, R_diff) + tie_noise[cand]
            order = cand[np.argsort(-scores, kind='mergesort')]

        elif mode == 'community_bridge_adapt':
            scores = np.zeros(len(cand), dtype=np.float64)
            for idx_c, eid in enumerate(cand):
                cu, cv = c_u[eid], c_v[eid]
                if cu != cv:
                    pk = (cu, cv) if cu < cv else (cv, cu)
                    cnt = pair_counts[pk]
                    scores[idx_c] = (1.0 / cnt if cnt > 0 else 0.0) + tie_noise[eid]
                else:
                    scores[idx_c] = tie_noise[eid]
            order = cand[np.argsort(-scores, kind='mergesort')]

        elif mode == 'betweenness_adaptive':
            if step % bw_interval == 0:
                lib.brandes_edge_betweenness(n, m, offsets, nbrs, eids, active, cb_buf)
            scores = cb_buf[cand]
            order = cand[np.argsort(-scores, kind='mergesort')]

        else:
            raise ValueError(mode)

        placed = False
        for eid in order[:40]:
            eid = int(eid)
            if is_connected_without(n, offsets, nbrs, eids, active, eid):
                active[eid] = 0
                u, v = edges[eid]
                deg[u] -= 1.0
                deg[v] -= 1.0
                if mode in ('se2d_resistance', 'community_bridge_adapt'):
                    cu, cv = comm[u], comm[v]
                    V_c[cu] -= 1.0
                    V_c[cv] -= 1.0
                    if cu != cv:
                        g_c[cu] -= 1.0
                        g_c[cv] -= 1.0
                        pair_counts[(min(cu, cv), max(cu, cv))] -= 1
                accepted.append(eid)
                placed = True
                break
            else:
                is_bridge[eid] = 1

        if not placed:
            lib.find_bridges(n, m, offsets, nbrs, eids, active, is_bridge)
            cand2 = np.flatnonzero((active == 1) & (is_bridge == 0))
            if len(cand2) == 0:
                break
            eid = int(cand2[0])
            active[eid] = 0
            u, v = edges[eid]
            deg[u] -= 1.0
            deg[v] -= 1.0
            if mode in ('se2d_resistance', 'community_bridge_adapt'):
                cu, cv = comm[u], comm[v]
                V_c[cu] -= 1.0
                V_c[cv] -= 1.0
                if cu != cv:
                    g_c[cu] -= 1.0
                    g_c[cv] -= 1.0
                    pair_counts[(min(cu, cv), max(cu, cv))] -= 1
            accepted.append(eid)

    return accepted


def simulate_sir_ensemble(n, edges, removed_set, beta, gamma=0.1, n_runs=300, base_seed=1_042_000):
    adj = [[] for _ in range(n)]
    for eid, (u, v) in enumerate(edges):
        if eid not in removed_set:
            adj[u].append(v)
            adj[v].append(u)
    out = np.empty(n_runs, dtype=np.float64)
    for r in range(n_runs):
        s = base_seed + r
        random.seed(s)
        np.random.seed(s)
        seed_node = int(np.random.choice(n, size=1, replace=False)[0])
        states = [0] * n
        states[seed_node] = 1
        infected = [seed_node]
        total_inf = 1
        for _ in range(1000):
            if not infected:
                break
            infected.sort()
            newly = []
            newly_set = set()
            for node in infected:
                for nbr in adj[node]:
                    if states[nbr] == 0 and random.random() < beta:
                        if nbr not in newly_set:
                            newly_set.add(nbr)
                            newly.append(nbr)
            next_inf = []
            for node in infected:
                if random.random() < gamma:
                    states[node] = 2
                else:
                    next_inf.append(node)
            for node in newly:
                states[node] = 1
                next_inf.append(node)
            total_inf += len(newly)
            infected = next_inf
        out[r] = total_inf / n
    return float(out.mean())


def main():
    t0 = time.time()
    nets = load_all()
    # Pull exact betas from existing full_comparison_results.csv
    betas = {}
    for r in csv.DictReader(open(os.path.join(BASE, 'results/full_comparison_results.csv'))):
        if r['objective'] == 'none':
            reg = 'nominal_1p5' if (r['calib_method'] == 'newman' and r['R0_target'] == '1.5') else (
                  'nominal_2p5' if (r['calib_method'] == 'newman' and r['R0_target'] == '2.5') else 'simulated')
            betas[(r['network'], reg)] = float(r['beta'])

    modes = ['se_max', 'degree_product_adaptive', 'se2d_resistance', 'community_bridge_adapt', 'betweenness_adaptive']
    regimes = ['nominal_1p5', 'nominal_2p5', 'simulated']
    budgets = [0.05, 0.10, 0.20]

    rows = []
    for net in sorted(nets):
        tn = time.time()
        n, edges = nets[net]
        m = len(edges)
        offsets, nbrs, eids = make_csr(n, edges)
        comm = louvain_partition(n, edges, seed=42)
        n_comms = len(set(comm))
        max_b = max(1, int(m * 0.20))

        # Intact baseline on the exact same engine & seed stream
        base_f = {reg: simulate_sir_ensemble(n, edges, set(), betas[(net, reg)]) for reg in regimes}

        for mode in modes:
            seq = greedy_adaptive_sequence(n, edges, offsets, nbrs, eids, mode, max_b, comm=comm, seed=42)
            assert len(seq) == max_b, (net, mode, len(seq), max_b)
            for bfrac in budgets:
                b = max(1, int(m * bfrac))
                rem = set(seq[:b])
                for reg in regimes:
                    f_mod = simulate_sir_ensemble(n, edges, rem, betas[(net, reg)])
                    rel_red = 100.0 * (base_f[reg] - f_mod) / base_f[reg]
                    abs_red = 100.0 * (base_f[reg] - f_mod)
                    rows.append({
                        'network': net, 'n': n, 'm': m, 'n_comms': n_comms,
                        'objective': mode, 'budget_frac': bfrac, 'regime': reg,
                        'baseline_mean': base_f[reg], 'outbreak_mean': f_mod,
                        'rel_reduction_pct': rel_red, 'abs_reduction_pp': abs_red,
                    })
        print(f'[{net:11s}] n={n:3d} m={m:5d} comms={n_comms:2d} done in {time.time()-tn:.1f}s', flush=True)

    out_csv = os.path.join(BASE, 'results/adaptive_resistance_controls.csv')
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Compute 9-network means + 10,000-resample network-level bootstrap CIs vs se_max
    rng = np.random.default_rng(42)
    net_list = sorted(nets.keys())
    summary = {'means': {}, 'contrasts_vs_se_max': {}}

    print('\n=== ADAPTIVE & 2D-RESISTANCE CONTROL SUMMARY (9-NETWORK MEANS) ===')
    for reg in regimes:
        print(f'\n--- {reg} ---')
        summary['means'][reg] = {}
        summary['contrasts_vs_se_max'][reg] = {}
        net_vals = {}
        for mode in modes:
            nv = np.array([
                np.mean([r['rel_reduction_pct'] for r in rows if r['network'] == net and r['regime'] == reg and r['objective'] == mode])
                for net in net_list
            ])
            nv_abs = np.array([
                np.mean([r['abs_reduction_pp'] for r in rows if r['network'] == net and r['regime'] == reg and r['objective'] == mode])
                for net in net_list
            ])
            net_vals[mode] = nv
            idx = rng.integers(0, len(net_list), size=(10000, len(net_list)))
            boot = nv[idx].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            summary['means'][reg][mode] = {
                'rel_mean': float(nv.mean()), 'rel_lo': float(lo), 'rel_hi': float(hi),
                'abs_mean': float(nv_abs.mean())
            }
            print(f'  {mode:24s}: rel={nv.mean():+6.2f} [{lo:+6.2f}, {hi:+6.2f}] | abs={nv_abs.mean():+5.2f} pp')

        for mode in modes[1:]:
            diff = net_vals['se_max'] - net_vals[mode]
            idx = rng.integers(0, len(net_list), size=(10000, len(net_list)))
            boot = diff[idx].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            summary['contrasts_vs_se_max'][reg][mode] = {
                'mean_pp': float(diff.mean()), 'lo': float(lo), 'hi': float(hi),
                'per_network': {net_list[i]: float(diff[i]) for i in range(len(net_list))}
            }
            print(f'    SE-max - {mode:23s}: {diff.mean():+6.2f} [{lo:+6.2f}, {hi:+6.2f}]')

    out_json = os.path.join(BASE, 'results/adaptive_resistance_summary.json')
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\nSaved {out_csv} and {out_json} in {time.time()-t0:.1f}s total!')


if __name__ == '__main__':
    main()
