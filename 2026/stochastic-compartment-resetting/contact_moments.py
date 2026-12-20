"""Stationary regular-network contact moments, with independent phase reward checks."""
from pathlib import Path
import sys
import numpy as np
import networkx as nx
from scipy.linalg import expm
from scipy.integrate import quad
from scipy.stats import gamma
from scipy.sparse import eye, kron, csr_matrix
from scipy.sparse.linalg import factorized

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatial_theory import movement


def regular_spectrum(G):
    A = nx.to_numpy_array(G, weight='weight')
    s = A.sum(axis=1)
    if len(G)<2 or not nx.is_connected(nx.from_numpy_array((A>0).astype(int))) or np.any(A < 0) or not np.allclose(A, A.T):
        raise ValueError('Connected nonnegative undirected graph required')
    if np.any(s <= 0) or not np.allclose(s, s[0], rtol=1e-12, atol=1e-12):
        raise ValueError('The spectral formula requires uniform stationary occupancy')
    vals = np.linalg.eigvalsh(A / s[:, None])
    if abs(vals[-1] - 1) > 1e-10:
        raise ValueError('Stationary eigenvalue not found')
    return vals[:-1]


def spectral_second(G, rate, reset, shape=4, mean=7):
    """E[A^2]; gamma infectious duration independent of both stationary walkers."""
    if rate<=0 or reset<0 or shape<=0 or mean<=0:raise ValueError('Invalid rates or clock')
    vals = regular_spectrum(G)
    d = 2 * (reset + rate * (1 - vals))
    if np.any(d <= 0):
        raise ValueError('Require positive movement and nonnegative reset')
    m2 = mean**2 * (1 + 1/shape)
    m3 = mean**3 * (1 + 1/shape) * (1 + 2/shape)
    m4 = m3 * mean * (1 + 3/shape)
    one_minus_laplace = -np.expm1(-shape * np.log1p(mean * d / shape))
    terms = mean/d - one_minus_laplace/d**2
    tiny = mean*d < 1e-5
    terms[tiny] = m2/2 - d[tiny]*m3/6 + d[tiny]**2*m4/24
    return float((m2 + 2*terms.sum()) / len(G)**2)


def reward_moments(Q, p, shape=4, mean=7, order=3):
    """E[A^m] from phase reward equations; no graph spectral formula used."""
    if shape<1 or int(shape)!=shape or mean<=0 or order<1 or int(order)!=order:
        raise ValueError('Reward embedding requires a positive integer Erlang shape/order and positive mean')
    n = len(Q); size = n*n; b = shape/mean
    L = kron(csr_matrix(Q), eye(n)) + kron(eye(n), csr_matrix(Q))
    solve = factorized((b*eye(size)-L).tocsc())
    c = np.zeros(size); c[np.arange(n)*(n+1)] = 1
    previous = [np.ones(size)] + [np.zeros(size) for _ in range(order)]
    for _ in range(int(shape)):
        current = [np.ones(size)]
        for m in range(1, order+1):
            current.append(solve(m*c*current[m-1] + b*previous[m]))
        previous = current
    stationary = np.kron(p, p)
    return [float(stationary @ previous[m]) for m in range(1, order+1)]


def integral_second(G, rate, reset, shape=4, mean=7):
    """Independent direct mobility-exponential and survival-function quadrature."""
    Q, p, _ = movement(G, rate, reset)
    def integrand(s):
        transition = expm(Q*s)
        correlation = float(np.dot(p*p, (transition*transition).sum(axis=1)))
        residual_lifetime = mean*gamma.sf(s, shape+1, scale=mean/shape) - s*gamma.sf(s, shape, scale=mean/shape)
        return 2*residual_lifetime*correlation
    return float(quad(integrand, 0, np.inf, epsabs=1e-9, epsrel=1e-9)[0])
