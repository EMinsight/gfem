"""The S entry's port mode term: a wave port's gamma error carried through its offset.

Silicon strip guide at 2 cells per mm, wave ports at both ends de-embedded
by 1 mm each. The term is |S_ij| (exp(x_ij) - 1), x_ij = sum_k m_k |o_k|
eta_gamma,k over the entry's ports (a diagonal entry counts its port twice),
and its weights sit on the tetrahedra behind the port faces.
"""

import numpy as np
import pytest
import refinement_cases as rc

import gfem
from gfem._engine import estimate as est
from gfem._engine.port_mode_estimate import port_mode_error
from gfem._engine.port_mode_sensitivity import owner_tetrahedra

OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
OFFSET = 1e-3


def _solved(directory, offsets):
    model = rc.silicon_strip_model(directory, 2, offsets)
    problem = gfem.Driven([rc.SILICON_STRIP_FREQUENCY], keep_fields=True)
    return model, gfem.solve(model, problem, options=OPTIONS)


@pytest.fixture(scope="module")
def shifted(tmp_path_factory):
    return _solved(tmp_path_factory.mktemp("shifted"), (OFFSET, OFFSET))


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    return _solved(tmp_path_factory.mktemp("plain"), (0.0, 0.0))


def _forbid_kernel(monkeypatch):
    def refuse(*_args, **_kwargs):
        msg = "the port mode kernel must not run"
        raise AssertionError(msg)

    monkeypatch.setattr(est, "port_mode_error", refuse)


def _pair(model, result, entry):
    return est._s_pair(
        model,
        result,
        float(result.s.frequency[0]),
        entry,
        adjoints={},
        cache=est.RecoveryCache(),
    )


def _eta(result, name):
    space, basis, coords = result.port_modes[name].e_field._data()
    return port_mode_error(
        est.RecoveryCache(),
        space,
        basis,
        coords,
        gamma=np.asarray(result.port_modes[name].gamma),
        frequency=(float(result.s.frequency[0]),),
    ).eta[0]


def test_zero_offsets_leave_the_estimate_as_it_was_without_a_kernel_call(
    plain, monkeypatch
):
    model, result = plain
    _forbid_kernel(monkeypatch)
    pair = _pair(model, result, ("p2", "p1"))
    # the identical operations run when the term is absent (the kernel is not
    # called), so the value is the old one bit for bit
    old = float(
        abs(pair.factor) * (abs(pair.curl.sum()) + abs(pair.lam) * abs(pair.mass.sum()))
    )
    assert pair.value == old
    assert pair.port_weights is None
    terms = est.s_entry(model, result, "p2", "p1", cache=est.RecoveryCache())[0]
    assert terms.port_weights is None
    assert terms.value == float(
        terms.scale * (abs(terms.curl_sum) + abs(terms.lam) * abs(terms.mass_sum))
    )


def test_a_lumped_port_model_is_unchanged(tmp_path, monkeypatch):
    model = rc.step_model(tmp_path, 2)
    result = gfem.solve(model, gfem.Driven([3e9], keep_fields=True), options=OPTIONS)
    _forbid_kernel(monkeypatch)
    pair = _pair(model, result, ("p2", "p1"))
    assert pair.port_weights is None
    assert pair.value > 0


@pytest.mark.parametrize(
    ("entry", "count"),
    [(("p2", "p1"), {"p1": 1, "p2": 1}), (("p1", "p1"), {"p1": 2})],
)
def test_an_entry_counts_each_of_its_ports_and_a_diagonal_entry_its_port_twice(
    shifted, entry, count
):
    model, result = shifted
    pair = _pair(model, result, entry)
    x = sum(m * OFFSET * _eta(result, name) for name, m in count.items())
    s_de = abs(complex(result.s[entry][0]))
    # same inputs, same operations, but the thread count may reorder a
    # reduction: agreement to far above round-off (1e-13 relative) and far
    # below the term's own size
    assert pair.port == pytest.approx(s_de * np.expm1(x), rel=1e-9)
    assert pair.port > 0


def test_the_indicators_differ_only_on_the_tetrahedra_behind_the_port_faces(shifted):
    model, result = shifted
    terms = est.s_entry(model, result, "p2", "p1", cache=est.RecoveryCache())[0]
    base = terms.scale * np.abs(terms.curl - terms.lam * terms.mass)
    extra = terms.weights - base
    owners = np.concatenate(
        [
            owner_tetrahedra(model, result.port_modes[name].e_field._data()[0].section)
            for name in ("p1", "p2")
        ]
    )
    off = np.setdiff1d(np.arange(len(base)), owners)
    # off the owners the sum is the old weight itself (nothing is added)
    assert np.all(extra[off] == 0)
    assert np.all(extra[np.unique(owners)] > 0)
    assert terms.value > float(
        terms.scale * (abs(terms.curl_sum) + abs(terms.lam) * abs(terms.mass_sum))
    )
