import itertools

import numpy as np

from qplastic.selection import classical
from qplastic.selection.qubo import energy, qubo_matrix, repair_to_k, safe_lambda


def _problem(n=8, seed=0):
    rng = np.random.default_rng(seed)
    rel = rng.random(n)
    red = np.abs(np.corrcoef(rng.random((50, n)), rowvar=False))
    np.fill_diagonal(red, 0)
    return rel, red


def test_global_minimum_has_exactly_k_bits():
    n, k, alpha = 8, 3, 0.6
    rel, red = _problem(n)
    Q, const = qubo_matrix(rel, red, k, alpha, safe_lambda(k, alpha))
    best = min(itertools.product([0, 1], repeat=n), key=lambda x: energy(x, Q, const))
    assert sum(best) == k


def test_exact_search_matches_global_minimum():
    n, k, alpha = 8, 3, 0.6
    rel, red = _problem(n, seed=1)
    Q, const = qubo_matrix(rel, red, k, alpha, safe_lambda(k, alpha))
    global_min = min(energy(x, Q, const) for x in itertools.product([0, 1], repeat=n))
    _, e_exact = classical.exact_search(Q, const, k)
    assert abs(global_min - e_exact) < 1e-9


def test_repair_to_k():
    rel = np.array([0.1, 0.9, 0.5, 0.3])
    assert repair_to_k([1, 1, 1, 1], rel, 2).tolist() == [0, 1, 1, 0]
    assert repair_to_k([0, 0, 0, 0], rel, 2).tolist() == [0, 1, 1, 0]


def test_qaoa_never_beats_exact():
    from qplastic.selection.qaoa_solver import solve_qaoa

    n, k, alpha = 6, 2, 0.6
    rel, red = _problem(n, seed=2)
    Q, const = qubo_matrix(rel, red, k, alpha, safe_lambda(k, alpha))
    x = solve_qaoa(Q, const, reps=2, maxiter=100, seed=0)
    _, e_opt = classical.exact_search(Q, const, k)
    assert len(x) == n and energy(x, Q, const) >= e_opt - 1e-9
