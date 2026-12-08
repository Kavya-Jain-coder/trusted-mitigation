"""Submit one mitigation level to IBM hardware (rehearse first with scripts/rehearse.py).

    python scripts/run_hardware.py L0

Results go to results/raw/<backend>_<level>.npz plus a JSON with job id, QPU seconds and
the calibration of the chain at submission time.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService

from tm.experiment import DEPTHS, THETAS, build_pubs, level_options
from tm.layout import best_chain, device_graph

p = argparse.ArgumentParser()
p.add_argument("level", choices=["L0", "L1", "L2", "L3", "L4"])
p.add_argument("--backend", default="ibm_kingston")
p.add_argument("--n", type=int, default=100)
p.add_argument("--shots", type=int, default=4096)
p.add_argument("--depths", type=int, nargs="+", default=list(DEPTHS))
p.add_argument("--max-seconds", type=int, default=None, help="hard cap on QPU time for the job")
a = p.parse_args()

backend = QiskitRuntimeService().backend(a.backend)

# chain: fixed per backend once chosen, so every level runs on the same qubits
lay_file = ROOT / "data" / f"chain_{backend.name}_{a.n}.json"
if lay_file.exists():
    chain = json.loads(lay_file.read_text())["chain"]
else:
    adj, cz, ro = device_graph(backend.target)
    chain, cost = best_chain(adj, cz, ro, a.n, restarts=3000)
    lay_file.write_text(json.dumps({"chain": chain, "cost": cost, "chosen": time.ctime()}))
print(f"{backend.name}: chain of {len(chain)} qubits starting {chain[:6]}...")

adj, cz, ro = device_graph(backend.target, bad=1.01)
calib = {"readout": [ro[q] for q in chain],
         "cz": [cz.get(tuple(sorted(e)), None) for e in zip(chain, chain[1:])]}

pubs, stats = build_pubs(backend, chain, depths=tuple(a.depths))
print("circuits:", [(s["depth"], s["cz"]) for s in stats])

opts = level_options(a.level, shots=a.shots)
if a.max_seconds:
    opts["max_execution_time"] = a.max_seconds
est = EstimatorV2(mode=backend, options=opts)
t0 = time.time()
job = est.run(pubs)
print("job", job.job_id(), "submitted")
res = job.result()
wall = time.time() - t0

evs = np.array([r.data.evs for r in res])          # (n_depth, n_sites, n_theta)
stds = np.array([r.data.stds for r in res])
extra = {k: np.array([r.data[k] for r in res]) for k in res[0].data.keys() if k not in ("evs", "stds")}
try:
    usage = job.usage()
except Exception:
    usage = job.metrics().get("usage", {}).get("quantum_seconds")

tag = f"{backend.name}_{a.level}"
out = ROOT / "results" / "raw"
out.mkdir(parents=True, exist_ok=True)
np.savez(out / f"{tag}.npz", evs=evs, stds=stds, depths=a.depths, thetas=THETAS)
if extra:
    np.savez(out / f"{tag}_zne.npz", **extra)
(out / f"{tag}.json").write_text(json.dumps({
    "backend": backend.name, "level": a.level, "job_id": job.job_id(), "qpu_seconds": usage,
    "wall_seconds": wall, "shots": a.shots, "options": level_options(a.level, shots=a.shots),
    "chain": chain, "circuits": stats, "calibration": calib, "submitted": time.ctime(t0)},
    indent=1, default=str))
print(f"done: QPU seconds {usage}, wall {wall:.0f}s -> {out / tag}.npz")
