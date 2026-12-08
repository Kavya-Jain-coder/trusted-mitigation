"""Paper figures from results/summary.json and results/zne_mechanism_sim.json."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
S = json.loads((RES / "summary.json").read_text())
SIM = json.loads((RES / "zne_mechanism_sim.json").read_text())

# validated categorical palette (fixed order); marker + line style as secondary encoding
STYLE = {
    "L0":           dict(color="#257de0", marker="o", ls="-",  label="raw"),
    "L2":           dict(color="#f47230", marker="s", ls="-",  label="twirling + TREX + DD"),
    "zne_fold_exp": dict(color="#00b894", marker="^", ls="-",  label="+ ZNE, gate folding"),
    "zne_pea_exp":  dict(color="#f2a600", marker="D", ls="-",  label="+ ZNE, PEA"),
}
TEXT2 = "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 5})


def series(r, name, j):
    d = r["bias"][name]
    ts = sorted(int(t) for t in d)
    return ts, np.array([d[str(t)][j] for t in ts]), np.array([r["sigma"][name][str(t)][j] for t in ts])


# ------------------------------------------------------------------ Fig 1: bias ladder
fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True)
for row, be in enumerate(("ibm_kingston", "ibm_fez")):
    r = S[be]
    run = r["run_to_run"]["rms_spread"]
    for j, th in enumerate(r["thetas"]):
        ax = axes[row, j]
        ax.axhline(0, color="#191919", lw=0.8)
        for name, st in STYLE.items():
            if name not in r["bias"]:
                continue
            ts, b, s = series(r, name, j)
            tot = np.sqrt(s ** 2 + run ** 2)
            ax.errorbar(ts, b, yerr=2 * tot, capsize=2, elinewidth=1, **st)
        ax.grid(alpha=0.25, lw=0.6)
        title = {0.0: "θh = 0 (ideal ⟨Z⟩ = 1)", 0.5: "θh = 0.5", 0.8: "θh = 0.8"}[th]
        ax.set_title(f"{be.replace('ibm_', '')}: {title}", fontsize=9)
        if j == 0:
            ax.set_ylabel("bias of chain-averaged ⟨Z⟩")
        if row == 1:
            ax.set_xlabel("Trotter steps (99 CZ per step)")
axes[0, 0].legend(fontsize=7.5, loc="lower left", frameon=False)
fig.suptitle("100-qubit kicked Ising chain: bias against exact values (error bars: 2σ, shot noise ⊕ run-to-run)",
             fontsize=10)
fig.tight_layout()
fig.savefig(RES / "fig_ladder.png", dpi=170)

# ------------------------------------------------------------------ Fig 2: mechanisms
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
ax = axes[0]
for be, ls in (("ibm_kingston", "-"), ("ibm_fez", "--")):
    r = S[be]
    ts = r["depths"]
    for name, c, lab in (("L0", "#257de0", "raw"), ("L2", "#f47230", "twirled")):
        ax.plot(ts, [r["bias"][name][str(t)][0] for t in ts], ls=ls, color=c, marker="o",
                label=f"{lab}, {be[4:]}")
    sl = r["theta0_slope_per_step"]["calibration_prediction"]
    off = r["bias"]["L2"][str(ts[0])][0] - sl * ts[0]
    ax.plot(ts, [off + sl * t for t in ts], ls=ls, color="#191919", lw=1,
            label=f"calibrated-CZ Pauli slope, {be[4:]}")
ax.set_title("(a) θh = 0: twirling exposes the calibrated CZ error", fontsize=9)
ax.set_xlabel("Trotter steps"); ax.set_ylabel("bias of ⟨Z⟩"); ax.grid(alpha=0.25)
ax.legend(fontsize=6.5, frameon=False, loc="lower left")

ax = axes[1]
ax.plot([1, 5], [1, 5], color="#191919", lw=1, label="perfect amplification")
mk = {"0.0": "o", "0.5": "s", "0.8": "D"}
for be, fill in (("ibm_kingston", True), ("ibm_fez", False)):
    for L, c, lab in (("L3", "#00b894", "gate folding"), ("L4", "#f2a600", "PEA")):
        amp = S[be]["effective_amplification"].get(L)
        if not amp:
            continue
        nom = amp["nominal"]
        for th, m in mk.items():
            eff = np.median(np.array(list(amp[th].values())), 0)
            ax.plot(nom, eff, ls="none", marker=m, ms=6, color=c,
                    mfc=c if fill else "white", mew=1.5)
for th, m in mk.items():
    ax.plot([], [], ls="none", marker=m, color="#666666", label=f"θh = {th}")
ax.plot([], [], ls="none", marker="s", color="#00b894", label="gate folding")
ax.plot([], [], ls="none", marker="s", color="#f2a600", label="PEA")
ax.plot([], [], ls="none", marker="o", color="#666666", mfc="white", label="open: fez, filled: kingston")
ax.set_xlabel("nominal noise factor"); ax.set_ylabel("effective noise factor (from exact values)")
ax.set_title("(b) amplifiers under-amplify when θh > 0", fontsize=9)
ax.grid(alpha=0.25); ax.legend(fontsize=6.5, frameon=False, loc="upper left")

ax = axes[2]
rows = [x for x in SIM["rows"] if x["theta"] > 0]
ts = sorted({x["depth"] for x in rows})
for th, m in ((0.5, "s"), (0.8, "D")):
    sim = [abs(next(x for x in rows if x["theta"] == th and x["depth"] == t)["zne_exp"]
               - next(x for x in rows if x["theta"] == th and x["depth"] == t)["ideal"]) for t in ts]
    j = S["ibm_kingston"]["thetas"].index(th)
    hw = [abs(S["ibm_kingston"]["bias"]["zne_fold_exp"][str(t)][j]) for t in ts]
    ax.semilogy(ts, sim, color="#257de0", marker=m, ls="--", label=f"ideal ZNE, Pauli sim, θh = {th}")
    ax.semilogy(ts, hw, color="#00b894", marker=m, label=f"hardware ZNE, kingston, θh = {th}")
ax.set_xlabel("Trotter steps"); ax.set_ylabel("|residual bias| after exponential ZNE")
ax.set_title("(c) the residual is not intrinsic to ZNE", fontsize=9)
ax.set_ylim(1e-5, 2); ax.grid(alpha=0.25, which="both"); ax.legend(fontsize=6.5, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(RES / "fig_mechanism.png", dpi=170)
print("wrote fig_ladder.png, fig_mechanism.png")
