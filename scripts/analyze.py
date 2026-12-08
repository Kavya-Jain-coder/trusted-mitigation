"""All quantitative results: bias ladder, calibration-predicted twirled decay, effective noise
amplification, run-to-run spread. Writes results/summary.json and prints the tables.

Conventions: "bias" is the chain-averaged <Z> minus the exact chain average (all 100 sites);
"sigma" is the shot-noise standard error reported by Runtime, propagated to the chain average.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from tm.model import light_cone_z

RAW = ROOT / "results" / "raw"
BACKENDS = ("ibm_kingston", "ibm_fez")
BULK = slice(12, 88)
FAILED_FIT_STD = 0.5          # sites at least 12 from either end, used for amplification fits


def _exact(depths, thetas):
    return np.array([[light_cone_z(100, t, th) for th in thetas] for t in depths]).transpose(0, 2, 1)


def chain_bias(evs, stds, exact):
    """Chain-averaged bias against the exact values, and its shot-noise standard error.

    Runtime's exponential ZNE fit fails on a few sites whose amplified-noise values are close to
    zero: it returns a non-finite value or an error bar far above 1. Such sites (value non-finite or
    error bar > FAILED_FIT_STD; all other error bars are below 0.25) are dropped and counted in
    `dropped`. A non-finite error bar on a usable value is replaced by the circuit's median.
    """
    evs, stds = np.asarray(evs, float), np.asarray(stds, float)
    ok = np.isfinite(evs) & ~(np.nan_to_num(stds, nan=0.0) > FAILED_FIT_STD)
    med = np.nanmedian(np.where(np.isfinite(stds) & ok, stds, np.nan), axis=1, keepdims=True)
    stds = np.where(np.isfinite(stds), stds, np.broadcast_to(med, stds.shape))
    cnt = ok.sum(1)
    bias = np.where(ok, evs - exact, 0).sum(1) / cnt
    sig = np.sqrt(np.where(ok, stds ** 2, 0).sum(1)) / cnt
    return bias, sig, int((~ok).sum())


def load(backend):
    runs = {}
    for L in ("L0", "L1", "L2", "L3", "L4"):
        f = RAW / f"{backend}_{L}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        r = {"evs": d["evs"], "stds": d["stds"], "depths": [int(x) for x in d["depths"]],
             "meta": json.loads((RAW / f"{backend}_{L}.json").read_text())}
        z = RAW / f"{backend}_{L}_zne.npz"
        if z.exists() and "evs_noise_factors" in np.load(z).files:
            zz = np.load(z)
            r["nf"] = zz["evs_noise_factors"]
            r["nf_stds"] = zz["stds_noise_factors"]
            r["exp"] = zz["evs_extrapolated"][..., 0, 0]
            r["lin"] = zz["evs_extrapolated"][..., 1, 0]
            r["exp_stds"] = zz["stds_extrapolated"][..., 0, 0]
            r["lin_stds"] = zz["stds_extrapolated"][..., 1, 0]
        runs[L] = r
    thetas = [float(x) for x in d["thetas"]]
    depths = runs["L0"]["depths"]
    return runs, depths, thetas, _exact(depths, thetas)


def estimators(runs):
    """name -> (evs, stds, depths) for every estimator we can form."""
    out = {}
    for L in ("L0", "L1", "L2"):
        if L in runs:
            out[L] = (runs[L]["evs"], runs[L]["stds"], runs[L]["depths"])
    for L, tag in (("L3", "fold"), ("L4", "pea")):
        if L in runs:
            r = runs[L]
            out[f"zne_{tag}_exp"] = (r["exp"], r["exp_stds"], r["depths"])
            out[f"zne_{tag}_lin"] = (r["lin"], r["lin_stds"], r["depths"])
            out[f"{L}_nf1"] = (r["nf"][..., 0], r["nf_stds"][..., 0], r["depths"])   # L2 repeat
    return out


def analyze(backend):
    runs, depths, thetas, exact = load(backend)
    ex_mean = exact.mean(1)                                             # (depth, theta)
    res = {"backend": backend, "depths": depths, "thetas": thetas,
           "qpu_seconds": {L: r["meta"]["qpu_seconds"] for L, r in runs.items()},
           "exact": ex_mean.tolist(), "bias": {}, "sigma": {}}
    if "L4" in runs:
        res["qpu_seconds"]["L4_learning"] = runs["L4"]["meta"]["learning_qpu_seconds"]
    res["dropped_sites"] = {}
    for name, (evs, stds, dl) in estimators(runs).items():
        ex = exact[[depths.index(t) for t in dl]]
        b, sg, dropped = chain_bias(evs, stds, ex)
        res["bias"][name] = {str(t): b[k].tolist() for k, t in enumerate(dl)}
        res["sigma"][name] = {str(t): sg[k].tolist() for k, t in enumerate(dl)}
        if dropped:
            res["dropped_sites"][name] = dropped

    # run-to-run spread of the L2 configuration (L2 job and the factor-1 data of each ZNE job)
    reps = [n for n in ("L2", "L3_nf1", "L4_nf1") if n in res["bias"]]
    spread = []
    for t in (2, 4, 6, 10):
        for j in range(len(thetas)):
            vals = [res["bias"][n][str(t)][j] for n in reps if str(t) in res["bias"][n]]
            if len(vals) >= 2:
                spread.append(np.std(vals, ddof=1))
    shot = np.median([res["sigma"]["L2"][str(t)][j] for t in (2, 4, 6, 10) for j in range(len(thetas))])
    res["run_to_run"] = {"repeats": reps, "rms_spread": float(np.sqrt(np.mean(np.square(spread)))),
                         "median_shot_sigma": float(shot)}

    # theta = 0: twirled decay predicted from the chain's calibrated CZ errors (Pauli model)
    cz = np.array(runs["L2"]["meta"]["calibration"]["cz"], float)
    pred = []
    for t in depths:
        f = np.ones(100)
        for a in range(99):
            f[a] *= (1 - 4 * cz[a] / 3) ** t
            f[a + 1] *= (1 - 4 * cz[a] / 3) ** t
        pred.append(f.mean() - 1)
    slopes = {n: float(np.polyfit(depths, [res["bias"][n][str(t)][0] for t in depths], 1)[0])
              for n in ("L0", "L1", "L2") if n in res["bias"]}
    slopes["calibration_prediction"] = float(np.polyfit(depths, pred, 1)[0])
    res["theta0_slope_per_step"] = slopes
    res["cz_error_median"] = float(np.median(cz))

    # effective noise amplification of each ZNE amplifier (bulk sites, ideal = exact)
    amp = {}
    for L, nominal in (("L3", (1, 3, 5)), ("L4", (1, 1.5, 3))):
        if L not in runs:
            continue
        r = runs[L]
        for j, th in enumerate(thetas):
            for k, t in enumerate(r["depths"]):
                if t < 2:
                    continue
                ideal = exact[depths.index(t), BULK, j].mean()
                v = r["nf"][k, BULK, j, :].mean(0)
                d = np.log(ideal / v)
                amp.setdefault(L, {}).setdefault(str(th), {})[str(t)] = (d[1:] / d[0]).tolist()
        amp[L]["nominal"] = list(nominal[1:])
    res["effective_amplification"] = amp
    return res


def unamplified_fraction(eff, nominal):
    """If noise = amplified part a + unamplified part u, eff = (nominal*a + u)/(a + u)."""
    return (nominal - eff) / (nominal - 1)


if __name__ == "__main__":
    summary = {}
    for be in BACKENDS:
        if not (RAW / f"{be}_L0.npz").exists():
            continue
        r = analyze(be)
        summary[be] = r
        print(f"\n=================== {be}   QPU seconds {r['qpu_seconds']}")
        names = [n for n in ("L0", "L1", "L2", "zne_fold_exp", "zne_fold_lin", "zne_pea_exp") if n in r["bias"]]
        for j, th in enumerate(r["thetas"]):
            print(f"theta {th}: bias x1000 [sigma x1000]")
            print("  depth  exact  " + "".join(f"{n:>20}" for n in names))
            for k, t in enumerate(r["depths"]):
                cells = "".join(
                    f"{1000 * r['bias'][n][str(t)][j]:+9.1f} [{1000 * r['sigma'][n][str(t)][j]:4.1f}]".rjust(20)
                    if str(t) in r["bias"][n] else " " * 20 for n in names)
                print(f"  {t:>5}  {r['exact'][k][j]:+.3f}" + cells)
        print("theta=0 slope per step x1000:", {k: round(1000 * v, 2) for k, v in r["theta0_slope_per_step"].items()})
        print("run-to-run:", r["run_to_run"], "| dropped non-finite site values:", r["dropped_sites"])
        for L, d in r["effective_amplification"].items():
            nom = d["nominal"]
            for th in r["thetas"]:
                vals = np.array(list(d[str(th)].values()))
                med = np.median(vals, 0)
                print(f"{L} theta {th}: effective {np.round(med, 2).tolist()} for nominal {nom}; "
                      f"unamplified fraction {np.round([unamplified_fraction(e, n) for e, n in zip(med, nom)], 2).tolist()}")
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=1))
