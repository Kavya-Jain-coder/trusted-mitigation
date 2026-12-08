"""Kicked transverse-field Ising chain: circuits and exact references.

One Trotter step on an open chain of n qubits, starting from |0...0>:
    RX(theta_h) on every qubit
    RZZ(theta_j) on bonds (0,1), (2,3), ...      (even bonds)
    RZZ(theta_j) on bonds (1,2), (3,4), ...      (odd bonds)
theta_j = -pi/2 makes every two-qubit gate Clifford (one CZ each on hardware), as in IBM's
utility experiment; non-Clifford behaviour comes from theta_h.

Exact references
  * light_cone_z: <Z_i> after t steps for any theta_h. Z commutes with RZZ, so the backward
    light cone of Z_i has radius t-1; simulating the sub-chain [i-t, i+t] (clipped to the chain)
    is exact. Sites further than t from both ends take one of two bulk values (bond parity).
  * Clifford point theta_h = pi/2: exact at any size and depth with a stabilizer simulator.
"""

from __future__ import annotations



import numpy as np
from qiskit import QuantumCircuit

THETA_J = -np.pi / 2


def kicked_ising(n: int, steps: int, theta_h, theta_j: float = THETA_J,
                 barriers: bool = True, native: bool = True) -> QuantumCircuit:
    """Kicked Ising circuit. theta_h may be a float or a qiskit Parameter.

    native=True (requires theta_j = -pi/2) writes each RZZ(-pi/2) as one CZ followed by Sdg on
    both qubits, which is equal up to global phase. The default transpiler would otherwise
    synthesize two CZs per RZZ, doubling the two-qubit noise.
    """
    if native and not np.isclose(theta_j, -np.pi / 2):
        raise ValueError("native form is only exact for theta_j = -pi/2")
    qc = QuantumCircuit(n)
    for _ in range(steps):
        qc.rx(theta_h, range(n))
        for start in (0, 1):
            for a in range(start, n - 1, 2):
                if native:
                    qc.cz(a, a + 1)
                    qc.sdg(a)
                    qc.sdg(a + 1)
                else:
                    qc.rzz(theta_j, a, a + 1)
        if barriers:
            qc.barrier()
    return qc


# --------------------------------------------------------------------------- exact statevector
def statevector_z(n: int, steps: int, theta_h: float, theta_j: float = THETA_J,
                  offset: int = 0) -> np.ndarray:
    """Exact <Z_q> for every site of an open n-chain (numpy statevector).

    offset: global index of local site 0; bond (a, a+1) belongs to the first two-qubit layer when
    (a + offset) is even, so a window cut from a longer chain keeps the brickwork pattern.
    Site q is tensor axis q (axis 0 = most significant bit).
    """
    dims = [2] * n
    psi = np.zeros(2 ** n, complex)
    psi[0] = 1
    c, s = np.cos(theta_h / 2), np.sin(theta_h / 2)
    rx = np.array([[c, -1j * s], [-1j * s, c]])
    zs = 1 - 2 * ((np.arange(2 ** n)[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1)  # (2^n, n)
    layers = []
    for parity in (0, 1):
        e = np.zeros(2 ** n)
        for a in range(n - 1):
            if (a + offset) % 2 == parity:
                e += zs[:, a] * zs[:, a + 1]
        layers.append(np.exp(-0.5j * theta_j * e))
    for _ in range(steps):
        t = psi.reshape(dims)
        for q in range(n):
            t = np.moveaxis(np.tensordot(rx, t, axes=([1], [q])), 0, q)
        psi = t.reshape(-1)
        for ph in layers:
            psi = psi * ph
    p = np.abs(psi) ** 2
    return p @ zs


def light_cone_z(n: int, steps: int, theta_h: float, theta_j: float = THETA_J) -> np.ndarray:
    """Exact <Z_i> for all sites of an open n-chain, using two windows of 2*steps+2 sites.

    <Z_i> after t steps depends only on sites within distance t (checked against full
    statevectors in the tests). The left window [0, 2t+1] is exact for sites 0..t+1, which include
    one bulk site of each sublattice; the right window is exact for the last t+2 sites; every other
    site equals the bulk value of its sublattice.
    """
    L = 2 * steps + 2
    if n <= L:
        return statevector_z(n, steps, theta_h, theta_j)
    left = statevector_z(L, steps, theta_h, theta_j, offset=0)
    right = statevector_z(L, steps, theta_h, theta_j, offset=n - L)
    out = np.empty(n)
    for i in range(n):
        if i <= steps + 1:
            out[i] = left[i]
        elif i >= n - steps - 2:
            out[i] = right[i - (n - L)]
        else:
            out[i] = left[steps + (i - steps) % 2]
    return out


# --------------------------------------------------------------------------- Clifford point
def clifford_z(n: int, steps: int) -> np.ndarray:
    """Exact <Z_i> at theta_h = pi/2, theta_j = -pi/2 for any n and depth (stabilizer simulation)."""
    import stim
    sim = stim.TableauSimulator()
    sim.set_num_qubits(n)
    for _ in range(steps):
        for q in range(n):
            sim.sqrt_x(q)                    # RX(pi/2) up to global phase
        for start in (0, 1):
            for a in range(start, n - 1, 2):
                # RZZ(-pi/2) = exp(+i pi/4 ZZ) = SQRT_ZZ_DAG up to global phase
                sim.do(stim.Circuit(f"SQRT_ZZ_DAG {a} {a + 1}"))
    return np.array([sim.peek_z(q) for q in range(n)], float)
