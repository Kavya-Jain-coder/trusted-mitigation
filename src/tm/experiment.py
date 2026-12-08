"""Hardware experiment: kicked Ising magnetization under a ladder of error-mitigation levels.

One Estimator job per mitigation level. Each job holds one PUB per depth; a PUB binds the field
angle theta_h to every value in THETAS and measures <Z_i> on every chain site, so a job returns an
array of shape (n_sites, n_thetas) per depth.

Levels (cumulative, as offered by Qiskit Runtime EstimatorV2):
  L0 raw        no twirling, no readout mitigation, no dynamical decoupling
  L1 +twirl     Pauli twirling of gates and measurements + TREX readout mitigation
  L2 +DD        L1 + XY4 dynamical decoupling
  L3 +ZNE       L2 + zero-noise extrapolation (digital gate folding, factors 1, 3, 5)
  L4 +ZNE(PEA)  L2 + ZNE with probabilistic error amplification (server-default layer noise learning; 1, 1.5, 3)
"""

from __future__ import annotations

import numpy as np
from qiskit import transpile
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

from .model import kicked_ising

THETAS = (0.0, 0.5, 0.8)
DEPTHS = (1, 2, 3, 4, 6, 8, 10)
LEVELS = ("L0", "L1", "L2", "L3", "L4")
LEVEL_NAMES = {"L0": "raw", "L1": "+ twirling + TREX", "L2": "+ dynamical decoupling",
               "L3": "+ ZNE (gate folding)", "L4": "+ ZNE (PEA)"}


def build_pubs(backend, chain: list[int], depths=DEPTHS, thetas=THETAS):
    """Transpiled PUBs (circuit, observables, parameter values) on a fixed physical chain."""
    n = len(chain)
    th = Parameter("theta_h")
    obs_logical = [SparsePauliOp.from_sparse_list([("Z", [i], 1.0)], n) for i in range(n)]
    pubs, stats = [], []
    for t in depths:
        tq = transpile(kicked_ising(n, t, th), backend, initial_layout=chain, optimization_level=1)
        ops = tq.count_ops()
        if ops.get("cz", 0) != t * (n - 1):
            raise RuntimeError(f"depth {t}: expected {t * (n - 1)} CZ, got {ops.get('cz', 0)}")
        obs = [[o.apply_layout(tq.layout)] for o in obs_logical]          # shape (n, 1)
        vals = np.array(thetas, float).reshape(-1, 1)                     # shape (n_theta, 1)
        pubs.append((tq, obs, vals))
        stats.append({"depth": t, "cz": int(ops["cz"]), "two_qubit_depth": int(tq.depth(lambda i: i.operation.num_qubits == 2))})
    return pubs, stats


def level_options(level: str, shots: int = 4096, randomizations: int = 32) -> dict:
    opts = {
        "default_shots": shots,
        "resilience_level": 0,
        "twirling": {"enable_gates": False, "enable_measure": False},
        "dynamical_decoupling": {"enable": False},
        "resilience": {"measure_mitigation": False, "zne_mitigation": False},
    }
    if level in ("L1", "L2", "L3", "L4"):
        opts["twirling"] = {"enable_gates": True, "enable_measure": True,
                            "num_randomizations": randomizations, "strategy": "active-accum"}
        opts["resilience"]["measure_mitigation"] = True
    if level in ("L2", "L3", "L4"):
        opts["dynamical_decoupling"] = {"enable": True, "sequence_type": "XY4"}
    if level == "L3":
        opts["resilience"]["zne_mitigation"] = True
        opts["resilience"]["zne"] = {"noise_factors": (1, 3, 5), "amplifier": "gate_folding",
                                     "extrapolator": ("exponential", "linear")}
    if level == "L4":
        opts["resilience"]["zne_mitigation"] = True
        opts["resilience"]["zne"] = {"noise_factors": (1, 1.5, 3), "amplifier": "pea",
                                     "extrapolator": ("exponential", "linear")}
    return opts
