import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pytest

from analyze import chain_bias, unamplified_fraction
from tm.experiment import level_options
from tm.layout import best_chain, chain_cost


def test_ladder_is_cumulative():
    o = {L: level_options(L) for L in ("L0", "L1", "L2", "L3", "L4")}
    assert not o["L0"]["twirling"]["enable_gates"] and not o["L0"]["resilience"]["measure_mitigation"]
    for L in ("L1", "L2", "L3", "L4"):
        assert o[L]["twirling"]["enable_gates"] and o[L]["resilience"]["measure_mitigation"]
    assert not o["L1"]["dynamical_decoupling"]["enable"]
    assert all(o[L]["dynamical_decoupling"]["enable"] for L in ("L2", "L3", "L4"))
    assert o["L3"]["resilience"]["zne"]["amplifier"] == "gate_folding"
    assert o["L4"]["resilience"]["zne"]["amplifier"] == "pea"
    assert not o["L2"]["resilience"]["zne_mitigation"]


def test_chain_bias_drops_failed_fits():
    evs = np.array([[[0.5], [0.6], [np.nan], [3.3]]])          # (depth, site, theta)
    stds = np.array([[[0.01], [0.01], [np.nan], [1800.0]]])
    exact = np.full((1, 4, 1), 0.5)
    b, s, dropped = chain_bias(evs, stds, exact)
    assert dropped == 2
    assert b[0, 0] == pytest.approx(0.05)                       # mean of (0, 0.1) over the 2 kept sites
    assert s[0, 0] == pytest.approx(np.sqrt(2) * 0.01 / 2)


def test_unamplified_fraction():
    assert unamplified_fraction(3.0, 3) == 0                     # perfect amplification
    assert unamplified_fraction(1.0, 3) == 1                     # nothing amplified
    assert unamplified_fraction(2.0, 3) == pytest.approx(0.5)


def test_best_chain_is_a_simple_path_on_the_graph():
    # 4x6 grid
    adj = {}
    cz = {}
    W = 6
    for r in range(4):
        for c in range(W):
            q = r * W + c
            for dr, dc in ((0, 1), (1, 0)):
                rr, cc = r + dr, c + dc
                if rr < 4 and cc < W:
                    p = rr * W + cc
                    adj.setdefault(q, set()).add(p); adj.setdefault(p, set()).add(q)
                    cz[(q, p)] = 0.002 + 0.001 * ((q * 7 + p) % 5)
    ro = {q: 0.01 for q in adj}
    path, cost = best_chain(adj, cz, ro, 20, restarts=200)
    assert len(path) == 20 and len(set(path)) == 20
    assert all(b in adj[a] for a, b in zip(path, path[1:]))
    assert cost == pytest.approx(chain_cost(path, cz, ro))
