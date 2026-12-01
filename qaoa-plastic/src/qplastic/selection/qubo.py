"""QUBO for k-of-n feature selection.

E(x) = x^T Q x + const, with Q upper-triangular and the diagonal holding linear terms:
  minimize  -alpha * sum(rel_i x_i) + (1-alpha) * sum_{i<j} red_ij x_i x_j + lam * (sum x - k)^2
"""
import numpy as np


def safe_lambda(k, alpha, margin=0.1):
    """Smallest penalty (plus margin) that guarantees the global minimum has exactly k bits.
    Adding a feature to a k-subset changes E by >= lam - alpha.
    Removing one changes E by >= lam - (1-alpha)*(k-1)."""
    return max(alpha, (1 - alpha) * (k - 1)) + margin


def qubo_matrix(rel, red, k, alpha, lam):
    n = len(rel)
    Q = np.zeros((n, n))
    for i in range(n):
        Q[i, i] = -alpha * rel[i] + lam * (1 - 2 * k)
        for j in range(i + 1, n):
            Q[i, j] = (1 - alpha) * red[i, j] + 2 * lam
    return Q, lam * k**2


def energy(x, Q, const):
    x = np.asarray(x, dtype=float)
    return float(x @ Q @ x + const)


def to_quadratic_program(Q, const):
    from qiskit_optimization import QuadraticProgram

    n = Q.shape[0]
    qp = QuadraticProgram()
    for i in range(n):
        qp.binary_var(f"x{i}")
    lin = {f"x{i}": float(Q[i, i]) for i in range(n)}
    quad = {(f"x{i}", f"x{j}"): float(Q[i, j]) for i in range(n) for j in range(i + 1, n)}
    qp.minimize(constant=float(const), linear=lin, quadratic=quad)
    return qp


def repair_to_k(x, rel, k):
    """If a sampled bitstring has the wrong cardinality, drop the least relevant
    selected features or add the most relevant unselected ones until it has k."""
    x = np.asarray(x).astype(int).copy()
    while x.sum() > k:
        on = np.flatnonzero(x == 1)
        x[on[np.argmin(rel[on])]] = 0
    while x.sum() < k:
        off = np.flatnonzero(x == 0)
        x[off[np.argmax(rel[off])]] = 1
    return x
