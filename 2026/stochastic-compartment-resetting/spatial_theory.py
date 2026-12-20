"""Spatial Erlang closure and exact two-walker transmission, not full-epidemic truth.

Row generators act on node distributions from the right. New infections enter E1.
The infected walker moves in every stage; susceptible density is frozen at N*p.
"""
from __future__ import annotations

import numpy as np
import networkx as nx
from scipy.linalg import solve, eigvals
from scipy.sparse import csr_matrix, eye, kron, diags
from scipy.sparse.linalg import spsolve


def movement(G, rate=1.0, reset=0.0, target="stationary"):
    nodes = list(G.nodes())
    A = nx.to_numpy_array(G, nodelist=nodes, weight="weight")
    strength = A.sum(axis=1)
    if not nx.is_connected(G) or np.any(strength <= 0) or np.any(A < 0):
        raise ValueError("Require a connected undirected graph with positive strengths")
    if rate <= 0 or reset < 0:
        raise ValueError("Invalid movement/reset rate")
    P = A / strength[:, None]
    pi = strength / strength.sum()
    rho = pi if target == "stationary" else np.full(len(nodes), 1 / len(nodes))
    if target not in ("stationary", "uniform"):
        raise ValueError(target)
    Q = rate * (P - np.eye(len(nodes))) + reset * (np.ones((len(nodes), 1)) * rho - np.eye(len(nodes)))
    system = Q.T.copy()
    system[-1] = 1
    rhs = np.zeros(len(nodes)); rhs[-1] = 1
    p = solve(system, rhs)
    return Q, p, pi


def infectious_occupation(Q, k_e=3, mean_e=5., k_i=4, mean_i=7.):
    n = len(Q); identity = np.eye(n)
    a, b = k_e / mean_e, k_i / mean_i
    Re = solve(a * identity - Q.T, identity)
    latent = np.linalg.matrix_power(a * Re, k_e)
    Ri = solve(b * identity - Q.T, identity)
    H = sum(np.linalg.matrix_power(b * Ri, j) @ Ri for j in range(k_i))
    return H @ latent


def invasion_threshold(Q, p, population, **stages):
    W = infectious_occupation(Q, **stages)
    K = population * np.diag(p) @ W
    return float(1 / np.max(eigvals(K).real)), K


def stage_jacobian(Q, p, population, beta, k_e=3, mean_e=5., k_i=4, mean_i=7.):
    """Independent direct compartment construction for the eigenvalue check."""
    n = len(Q); a, b = k_e / mean_e, k_i / mean_i
    J = np.zeros(((k_e + k_i) * n, (k_e + k_i) * n))
    for stage in range(k_e + k_i):
        sl = slice(stage * n, (stage + 1) * n)
        J[sl, sl] = Q.T - (a if stage < k_e else b) * np.eye(n)
        if stage:
            prev = slice((stage - 1) * n, stage * n)
            J[sl, prev] = (a if stage <= k_e else b) * np.eye(n)
    for j in range(k_i):
        sl = slice((k_e + j) * n, (k_e + j + 1) * n)
        J[:n, sl] = beta * population * np.diag(p)
    return J


def pair_transmission(Q, p, beta, k_i=4, mean_i=7.):
    """Exact probability of infection before an Erlang infectious clock expires.

    Independent walkers start at p x p. Transmission occurs at rate beta only
    on the diagonal. There are no descendants or susceptible replenishment.
    """
    n = len(Q); I = eye(n, format="csr")
    L = kron(csr_matrix(Q), I) + kron(I, csr_matrix(Q))
    encounter = np.zeros(n * n); encounter[np.arange(n) * (n + 1)] = 1
    b = k_i / mean_i
    M = b * eye(n * n, format="csr") - L + diags(beta * encounter)
    u = np.zeros(n * n)
    for _ in range(k_i):
        u = spsolve(M, beta * encounter + b * u)
    prob = float(np.kron(p, p) @ u)
    contact_mean = float(mean_i * np.dot(p, p))
    return prob, contact_mean


def pair_gillespie(G, *, rate, reset, beta, target, seed, runs, k_i=4, mean_i=7.):
    """Event-driven Monte Carlo check; no matrix calculations used for outcomes."""
    Q, p, pi = movement(G, rate, reset, target)
    n = len(G); A = nx.to_numpy_array(G, weight="weight")
    nbr = [np.flatnonzero(row > 0) for row in A]
    pr = [A[j, ns] / A[j, ns].sum() for j, ns in enumerate(nbr)]
    rho = pi if target == "stationary" else np.full(n, 1 / n)
    rng = np.random.default_rng(seed)
    success = np.zeros(runs, dtype=np.int8)
    for rep in range(runs):
        x, y = rng.choice(n, size=2, p=p)
        recovery = rng.gamma(k_i, mean_i / k_i)
        t = 0.
        while t < recovery:
            hazard = 2 * rate + 2 * reset + (beta if x == y else 0.)
            t += rng.exponential(1 / hazard)
            if t >= recovery:
                break
            e = rng.random() * hazard
            if e < rate:
                x = rng.choice(nbr[x], p=pr[x])
            elif e < 2 * rate:
                y = rng.choice(nbr[y], p=pr[y])
            elif e < 2 * rate + reset:
                x = rng.choice(n, p=rho)
            elif e < 2 * rate + 2 * reset:
                y = rng.choice(n, p=rho)
            else:
                success[rep] = 1
                break
    return success
