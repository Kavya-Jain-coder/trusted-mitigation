# Where error mitigation stops being trustworthy

**📄 [Paper (PDF, 6 pages)](paper/paper.pdf)**

Error-mitigated results on today's quantum processors are usually checked against *approximate*
classical simulations. This project runs a **100-qubit kicked Ising chain (up to 990 CZ gates) on
two IBM Heron processors** (`ibm_kingston`, `ibm_fez`) and checks every result against **exact**
values, at every rung of the standard Qiskit Runtime mitigation ladder:

| Rung | What it adds |
|---|---|
| L0 | raw |
| L1 | Pauli twirling + TREX readout mitigation |
| L2 | + XY4 dynamical decoupling |
| L3 | + zero-noise extrapolation, gate folding (λ = 1, 3, 5) |
| L4 | + zero-noise extrapolation, PEA with learned layer noise (λ = 1, 1.5, 3) |

![Bias of each rung against exact values](results/fig_ladder.png)

## Results

Relative bias of the chain-averaged ⟨Z⟩ at 10 Trotter steps (990 CZ):

| | kingston θh=0 | θh=0.5 | θh=0.8 | fez θh=0 | θh=0.5 | θh=0.8 |
|---|---|---|---|---|---|---|
| raw | −3.3% | −5.0% | +3.3% | −4.8% | −6.1% | +5.1% |
| twirling + TREX + DD | −6.3% | −20.6% | −28.3% | −11.1% | −31.7% | −43.5% |
| ZNE gate folding (exp.) | −0.9% | −8.9% | −18.2% | −1.4% | −18.2% | −24.9% |
| ZNE PEA (exp.) | −0.5% | −11.6% | −12.9% | – | – | – |

1. **Twirling makes the bias larger** (1.6–5.2× at θh = 0.5, depths 3–10). Raw qubits sit near
   |0⟩, where the CZ error barely acts. After twirling, the decay matches the one predicted from
   IBM's reported CZ error rates alone, with no free parameter: −5.6 vs −5.9 (Kingston) and
   −8.4 vs −10.1 (Fez), in units of 10⁻³ per step. The raw circuit's decay is 10× smaller.
2. **ZNE works on single-qubit observables but not on spreading ones.** It removes 79–89% of the
   twirled bias at θh = 0, but only 35–59% at θh > 0.
3. **The residual is not intrinsic to extrapolation.** An exact simulation with calibrated Pauli
   noise and ideal amplification leaves at most 0.0036. Measured against exact values, **both
   amplifiers under-amplify**: about half of the noise acting on the spreading observables is
   not amplified at all (0.49–0.61), against 0.19–0.27 at θh = 0.
4. **Error bars measure precision, not accuracy.** Repeated runs differ by 1.4–2.2× the reported
   shot noise, and at θh > 0 no mitigated estimate lies within 2σ of the truth beyond one
   Trotter step (99 CZ).

![Mechanisms](results/fig_mechanism.png)

## How the exact references work

The circuit uses θJ = −π/2, so each ZZ gate is Clifford: it maps X → ±YZ, and the new Z commutes
with every later ZZ gate. The Heisenberg-picture support of Z_i therefore grows by one site per
side per step. ⟨Z_i⟩ after t steps then depends only on sites within distance t, so two
statevector simulations of 2t+2 sites give **exact** values for all 100 sites at any field
angle. The tests verify this against full statevectors (up to 22 sites, agreement < 1e-13). This
limits the study to t ≤ 10.

## QPU cost (seconds)

| | L0 | L1 | L2 | L3 | L4 | total |
|---|---|---|---|---|---|---|
| ibm_kingston | 25 | 27 | 27 | 76 | 44 + 64 learning | 263 |
| ibm_fez | 25 | – | 27 | 75 | – | 127 |

## Limits

- One circuit family and one observable type.
- Two devices of the same generation, on one day.
- Depth ≤ 10, the price of exact references.
- PEA used reduced noise-learning settings and ran on 4 of 7 depths, on one device.
- Run-to-run spread is estimated from 2–3 repeats.
- The proposed explanation of the unamplified noise (dephasing, ZZ crosstalk or single-qubit
  layers) is a candidate, not an isolated cause.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install qiskit qiskit-aer qiskit-ibm-runtime stim numpy scipy matplotlib pytest
.venv/bin/pytest -q                                     # 21 tests
.venv/bin/python scripts/rehearse.py                    # checks circuits, mapping and options; no QPU time
.venv/bin/python scripts/run_hardware.py L0             # L0..L3 (needs an IBM Quantum account)
.venv/bin/python scripts/run_pea.py --depths 2 4 6 10   # L4: noise learning + PEA
.venv/bin/python scripts/analyze.py                     # tables + results/summary.json
.venv/bin/python scripts/zne_mechanism_sim.py           # ideal-ZNE Pauli simulation
.venv/bin/python scripts/figures.py
cd paper && tectonic paper.tex
```

The raw hardware results (with job IDs and the chain's calibration at submission) are in
`results/raw/`, so the analysis runs without an IBM account.

## Layout

```
src/tm/model.py        circuits (one CZ per bond), exact light-cone and Clifford references
src/tm/layout.py       best 100-qubit chain from the device calibration
src/tm/experiment.py   PUBs and the mitigation ladder
scripts/               rehearsal, hardware runs, analysis, simulation, figures
results/               raw data, summary.json, figures
paper/                 LaTeX source and PDF
tests/                 pytest suite
```

## License

MIT
