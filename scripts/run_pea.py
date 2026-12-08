"""L4: ZNE with probabilistic error amplification (PEA). Two jobs: learn layer noise, then run.

    python scripts/run_pea.py --count-only        # list unique layers, no QPU time
    python scripts/run_pea.py --depths 2 4 6 10   # learn + run
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from qiskit_ibm_runtime import EstimatorV2, NoiseLearnerV3, QiskitRuntimeService

from tm.experiment import THETAS, build_pubs, level_options

p = argparse.ArgumentParser()
p.add_argument("--backend", default="ibm_kingston")
p.add_argument("--depths", type=int, nargs="+", default=[2, 4, 6, 10])
p.add_argument("--count-only", action="store_true")
p.add_argument("--learn-max-seconds", type=int, default=150)
p.add_argument("--run-max-seconds", type=int, default=150)
a = p.parse_args()

backend = QiskitRuntimeService().backend(a.backend)
chain = json.loads((ROOT / "data" / f"chain_{backend.name}_100.json").read_text())["chain"]
pubs, stats = build_pubs(backend, chain, depths=tuple(a.depths))
opts = level_options("L4")
opts["max_execution_time"] = a.run_max_seconds
est = EstimatorV2(mode=backend, options=opts)
layers = est.find_unique_layers(pubs)
print(f"{len(layers)} unique layers:", [sum(1 for i in l.data if i.operation.num_qubits == 2) if hasattr(l, "data") else "?" for l in layers])
if a.count_only:
    sys.exit()

out = ROOT / "results" / "raw"
learner = NoiseLearnerV3(mode=backend, options={
    "num_randomizations": 16, "shots_per_randomization": 128,
    "layer_pair_depths": [0, 1, 2, 4, 8, 16], "max_execution_time": a.learn_max_seconds})
t0 = time.time()
ljob = learner.run(layers)
print("learning job", ljob.job_id())
lres = ljob.result()
maps = lres.to_pauli_lindblad_maps()
learn_usage = ljob.usage()
print(f"learning done: QPU seconds {learn_usage}, wall {time.time() - t0:.0f}s")
with open(out / f"{backend.name}_L4_noise_model.pkl", "wb") as fh:
    pickle.dump({"layers": layers, "maps": maps}, fh)

est.options.resilience.layer_noise_model = zip(layers, maps)
t1 = time.time()
job = est.run(pubs)
print("PEA job", job.job_id())
res = job.result()
usage = job.usage()
evs = np.array([r.data.evs for r in res]); stds = np.array([r.data.stds for r in res])
extra = {k: np.array([r.data[k] for r in res]) for k in res[0].data.keys() if k not in ("evs", "stds")}
tag = f"{backend.name}_L4"
np.savez(out / f"{tag}.npz", evs=evs, stds=stds, depths=a.depths, thetas=THETAS)
np.savez(out / f"{tag}_zne.npz", **extra)
(out / f"{tag}.json").write_text(json.dumps({
    "backend": backend.name, "level": "L4", "job_id": job.job_id(), "learning_job_id": ljob.job_id(),
    "qpu_seconds": usage, "learning_qpu_seconds": learn_usage, "n_layers": len(layers),
    "learning_options": {"num_randomizations": 16, "shots_per_randomization": 128,
                         "layer_pair_depths": [0, 1, 2, 4, 8, 16]},
    "options": {k: v for k, v in opts.items()}, "chain": chain, "circuits": stats,
    "submitted": time.ctime(t0)}, indent=1, default=str))
print(f"PEA done: QPU seconds {usage}, wall {time.time() - t1:.0f}s")
