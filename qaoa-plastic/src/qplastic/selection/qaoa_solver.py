"""Exact-statevector QAOA for an upper-triangular binary objective."""
import numpy as np
from qiskit.circuit.library import RXGate
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize


def solve_qaoa(Q, const, reps=3, maxiter=300, seed=0):
    n = len(Q)
    bits = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
    costs = np.sum((bits @ Q) * bits, axis=1) + const
    rng = np.random.default_rng(seed)

    def probabilities(angles):
        state = Statevector(np.full(len(bits), 1 / np.sqrt(len(bits))))
        for gamma, beta in angles.reshape(reps, 2):
            state = Statevector(state.data * np.exp(-1j * gamma * costs))
            gate = RXGate(2 * beta)
            for qubit in range(n):
                state = state.evolve(gate, [qubit])
        return state.probabilities()

    result = minimize(lambda a: probabilities(a) @ costs,
                      rng.uniform(-np.pi, np.pi, 2 * reps),
                      method="COBYLA", options={"maxiter": maxiter})
    samples = rng.choice(len(bits), size=1024, p=probabilities(result.x))
    return bits[samples[np.argmin(costs[samples])]].copy()
