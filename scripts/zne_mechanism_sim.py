"""Is ZNE's residual bias intrinsic? Exact density-matrix simulation of a 10-qubit kicked Ising chain
under Pauli (depolarizing) noise at the calibrated Kingston rates, with *perfect* noise amplification
(every error rate multiplied by lambda), then the same exponential / linear extrapolation as Runtime.
No shot noise, no drift, no imperfect amplification: whatever bias remains comes from the shape of
the decay curve itself."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from scipy.optimize import curve_fit

from tm.model import kicked_ising, statevector_z

N = 10
DEPTHS = (1, 2, 3, 4, 6, 8, 10)
THETAS = (0.0, 0.5, 0.8)
LAMBDAS = (1.0, 3.0, 5.0)
meta = json.loads((ROOT / "results" / "raw" / "ibm_kingston_L1.json").read_text())
R2 = float(np.median(meta["calibration"]["cz"]))      # CZ average infidelity
R1 = 2.5e-4                                            # typical Heron sqrt(X) error


def noisy_z(qc, lam):
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(min(1, 4 / 3 * R2 * lam), 2), ["cz"])
    nm.add_all_qubit_quantum_error(depolarizing_error(min(1, 2 * R1 * lam), 1), ["sx", "x"])
    sim = AerSimulator(method="density_matrix", noise_model=nm)
    tq = transpile(qc, basis_gates=["cz", "sx", "x", "rz"], optimization_level=0)
    tq.save_density_matrix()
    rho = np.asarray(sim.run(tq).result().data()["density_matrix"])
    p = np.real(np.diag(rho))
    idx = np.arange(2 ** N)
    return np.array([np.sum(p * (1 - 2 * ((idx >> q) & 1))) for q in range(N)])   # qiskit: qubit q = bit q


def extrapolate(lams, ys):
    lin = np.polyval(np.polyfit(lams, ys, 1), 0.0)
    try:
        (a, b), _ = curve_fit(lambda x, a, b: a * np.exp(-b * x), lams, ys, p0=(ys[0], 0.01), maxfev=10000)
        ex = a
    except Exception:
        ex = np.nan
    return ex, lin


rows = []
for th in THETAS:
    for t in DEPTHS:
        qc = kicked_ising(N, t, th, barriers=False)
        ideal = statevector_z(N, t, th)[::1].mean()
        vals = np.array([noisy_z(qc, lam).mean() for lam in LAMBDAS])
        ex, lin = extrapolate(np.array(LAMBDAS), vals)
        rows.append({"theta": th, "depth": t, "ideal": ideal, "noisy": vals[0], "zne_exp": ex, "zne_lin": lin})
        print(f"theta {th} depth {t:>2}: ideal {ideal:+.4f}  bias x1000: noisy {1000*(vals[0]-ideal):+7.2f}"
              f"  exp-ZNE {1000*(ex-ideal):+6.2f}  lin-ZNE {1000*(lin-ideal):+6.2f}", flush=True)
(ROOT / "results" / "zne_mechanism_sim.json").write_text(json.dumps({"R2": R2, "R1": R1, "rows": rows}, indent=1))
