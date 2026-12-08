"""Rehearsal without QPU time: transpile on the real backend target, then check end to end
(noiselessly, on the active qubits only) that each observable lands on the right physical qubit,
and that every mitigation level's options are accepted by EstimatorV2."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import json
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService

from tm.experiment import LEVELS, build_pubs, level_options
from tm.model import light_cone_z

backend = QiskitRuntimeService().backend(sys.argv[1] if len(sys.argv) > 1 else "ibm_kingston")
chain = json.loads((ROOT / "data" / f"chain_{backend.name}_100.json").read_text())["chain"]

# 1) full-size circuits on the real target: CZ count checked inside build_pubs
pubs, stats = build_pubs(backend, chain)
print("100-qubit circuits OK:", [(s["depth"], s["cz"], s["two_qubit_depth"]) for s in stats])

# 2) observable mapping, on a 12-qubit piece of the same chain (statevector-sized)
sub = chain[:12]
pubs12, _ = build_pubs(backend, sub, depths=(1, 3), thetas=(0.5, 0.8))
worst = 0.0
for (tq, obs, vals), t in zip(pubs12, (1, 3)):
    active = sorted({tq.find_bit(q).index for inst in tq.data for q in inst.qubits
                     if inst.operation.name != "barrier"})
    pos = {p: k for k, p in enumerate(active)}
    for (theta,) in vals:
        bound = tq.assign_parameters([theta])
        small = QuantumCircuit(len(active))
        for inst in bound.data:
            if inst.operation.name in ("barrier", "measure"):
                continue
            small.append(inst.operation, [pos[bound.find_bit(q).index] for q in inst.qubits])
        sv = Statevector(small)
        for i, row in enumerate(obs):
            o = row[0]
            label = o.paulis[0].to_label()[::-1]           # index = physical qubit
            phys = [k for k, ch in enumerate(label) if ch == "Z"]
            assert phys == [sub[i]], (i, phys, sub[i])
            z = sv.expectation_value(
                __import__("qiskit").quantum_info.SparsePauliOp.from_sparse_list([("Z", [pos[sub[i]]], 1)], len(active))).real
            worst = max(worst, abs(z - light_cone_z(12, t, theta)[i]))
print(f"observable mapping OK; transpiled-circuit <Z_i> vs exact: max |diff| = {worst:.1e}")

# 3) options accepted
for L in LEVELS:
    EstimatorV2(mode=backend, options=level_options(L))
print("options accepted for", LEVELS)
