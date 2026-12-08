import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
from qiskit.quantum_info import Statevector, SparsePauliOp

from tm.model import clifford_z, kicked_ising, light_cone_z, statevector_z


def qiskit_z(n, steps, theta_h):
    sv = Statevector(kicked_ising(n, steps, theta_h, barriers=False))
    return np.array([sv.expectation_value(SparsePauliOp("I" * (n - 1 - q) + "Z" + "I" * q)).real for q in range(n)])


@pytest.mark.parametrize("n,steps,th", [(6, 2, 0.7), (7, 3, 1.1), (8, 4, 0.3)])
def test_numpy_statevector_matches_qiskit(n, steps, th):
    # qiskit orders qubit 0 as least significant; our simulator uses qubit 0 = site 0 as well
    assert np.allclose(statevector_z(n, steps, th), qiskit_z(n, steps, th), atol=1e-10)


@pytest.mark.parametrize("n,steps,th", [(12, 2, 0.8), (13, 3, 0.8), (14, 4, 0.45), (15, 5, 1.2)])
def test_light_cone_is_exact(n, steps, th):
    assert np.allclose(light_cone_z(n, steps, th), statevector_z(n, steps, th), atol=1e-10)


@pytest.mark.parametrize("n,steps", [(8, 1), (9, 3), (10, 6)])
def test_clifford_point_matches_statevector(n, steps):
    assert np.allclose(clifford_z(n, steps), statevector_z(n, steps, np.pi / 2), atol=1e-10)


def test_zero_field_stays_polarised():
    assert np.allclose(light_cone_z(20, 5, 0.0), 1.0)


@pytest.mark.parametrize("n,steps,th", [(20, 3, 0.8), (21, 4, 0.5), (22, 5, 1.1), (21, 6, 0.3)])
def test_light_cone_exact_long_chain(n, steps, th):
    # window (2t+2) much shorter than the chain: checks both edges and the bulk sublattices
    assert np.allclose(light_cone_z(n, steps, th), statevector_z(n, steps, th), atol=1e-10)


def test_native_circuit_equals_rzz_circuit():
    from qiskit.quantum_info import Operator
    a = kicked_ising(5, 2, 0.7, native=True, barriers=False)
    b = kicked_ising(5, 2, 0.7, native=False, barriers=False)
    assert Operator(a).equiv(Operator(b))


def test_transpiled_circuit_uses_one_cz_per_bond():
    from qiskit import transpile
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    n, steps = 10, 3
    tq = transpile(kicked_ising(n, steps, 0.5), FakeKingston(), initial_layout=list(range(n)),
                   optimization_level=1)
    assert tq.count_ops()["cz"] == steps * (n - 1)
