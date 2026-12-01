"""Classical selectors: ground truth and comparators. Each returns (x, energy) except random_subset."""
from itertools import combinations

import numpy as np

from .qubo import energy


def exact_search(Q, const, k):
    """Brute force over all k-subsets. With a safe lambda this equals the global QUBO minimum."""
    n = Q.shape[0]
    best, best_e = None, np.inf
    for cols in combinations(range(n), k):
        x = np.zeros(n, dtype=int)
        x[list(cols)] = 1
        e = energy(x, Q, const)
        if e < best_e:
            best, best_e = x, e
    return best, best_e


def greedy_search(Q, const, k):
    """Forward selection on the full QUBO energy. The penalty is identical for every
    candidate at a given step, so ranking depends only on relevance/redundancy."""
    n = Q.shape[0]
    x = np.zeros(n, dtype=int)
    for _ in range(k):
        cands = np.flatnonzero(x == 0)
        scores = []
        for j in cands:
            y = x.copy()
            y[j] = 1
            scores.append(energy(y, Q, const))
        x[cands[int(np.argmin(scores))]] = 1
    return x, energy(x, Q, const)


def simulated_annealing(Q, const, k, steps=5000, T0=1.0, seed=0):
    rng = np.random.default_rng(seed)
    n = Q.shape[0]
    x = np.zeros(n, dtype=int)
    x[rng.choice(n, k, replace=False)] = 1
    e = energy(x, Q, const)
    best, best_e = x.copy(), e
    for t in range(steps):
        T = T0 * (1 - t / steps) + 1e-3
        i = rng.choice(np.flatnonzero(x == 1))
        j = rng.choice(np.flatnonzero(x == 0))
        y = x.copy()
        y[i], y[j] = 0, 1
        ey = energy(y, Q, const)
        if ey < e or rng.random() < np.exp(-(ey - e) / T):
            x, e = y, ey
        if e < best_e:
            best, best_e = x.copy(), e
    return best, best_e


def random_subset(n, k, seed):
    rng = np.random.default_rng(seed)
    x = np.zeros(n, dtype=int)
    x[rng.choice(n, k, replace=False)] = 1
    return x
