r"""The S entry's port mode term: a wave port's gamma error carried through its offset.

Silicon strip guide at 2 cells per mm, wave ports at both ends de-embedded
by 1 mm each. The term is :math:`|S_{ij}| (e^{x_{ij}} - 1)` with
:math:`x_{ij} = \sum_k m_k |o_k| \eta_{\gamma,k}` over the entry's ports (a
diagonal entry counts its port twice), and its weights sit on the
tetrahedra behind the port faces.
"""

import dataclasses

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
    # the added weight itself, not its sum with the 3D weight (which rounds
    # a small addend away)
    assert np.all(terms.port_weights[np.unique(owners)] > 0)
    assert np.all(terms.port_weights[off] == 0)
    assert terms.value > float(
        terms.scale * (abs(terms.curl_sum) + abs(terms.lam) * abs(terms.mass_sum))
    )


def test_the_entrys_marking_weights_follow_the_value_by_expm1_of_x_over_x(shifted):
    model, result = shifted
    pair = _pair(model, result, ("p2", "p1"))
    x = sum(sh.multiplicity * sh.offset * sh.eta for sh in pair.shares)
    first_order = sum(
        sh.multiplicity * sh.offset * sh.weights.sum() for sh in pair.shares
    )
    s_de = abs(complex(result.s["p2", "p1"][0]))
    # the first-order weights times expm1(x)/x: same floats, a different
    # summation order (1e-13 relative), far below 1e-9
    assert pair.port_weights.sum() == pytest.approx(
        s_de * np.expm1(x) / x * first_order, rel=1e-9
    )


def _stripped(pair):
    """``pair`` without its port term (the old pair)."""
    return dataclasses.replace(pair, port=0.0, port_weights=None, shares=())


def _combined_reads(model, result, reads):
    """The terms of ``reads`` (entry, cotangent), with, then without, the port term."""
    f = float(result.s.frequency[0])
    pairs = [(f, _pair(model, result, entry)) for entry, _ in reads]
    cts = np.array([ct for _, ct in reads], complex)
    n_tet = len(model.mesh.tetrahedra)
    curvature = np.zeros((len(reads), len(reads)))
    old = [(f, _stripped(pair)) for f, pair in pairs]
    return (
        est._combined(pairs, cts, curvature, n_tet),
        est._combined(old, cts, curvature, n_tet),
    )


def test_an_objective_combines_each_ports_term_before_its_magnitude(shifted):
    model, result = shifted
    # p1 is crossed once by S21 and twice by S11: these cotangents cancel the
    # p1 sum, so only p2's first-order term |o| eta |S21| is left, plus each
    # entry's own expm1(x) - x slack
    s21 = complex(result.s["p2", "p1"][0])
    s11 = complex(result.s["p1", "p1"][0])
    ct11 = -s21 / (2 * s11)
    reads = [(("p2", "p1"), 1.0 + 0j), (("p1", "p1"), ct11)]
    with_term, without = _combined_reads(model, result, reads)
    eta1, eta2 = _eta(result, "p1"), _eta(result, "p2")
    x21, x11 = OFFSET * (eta1 + eta2), 2 * OFFSET * eta1
    expected = (
        OFFSET * eta2 * abs(s21)
        + abs(s21) * (np.expm1(x21) - x21)
        + abs(ct11) * abs(s11) * (np.expm1(x11) - x11)
    )
    # the 3D linear parts are the same inputs and operations, so the
    # difference is the term to round-off (1e-13 relative on a sum of 1e3
    # tetrahedra) and thread reordering, far below 1e-9 of the term's size
    assert with_term.linear - without.linear == pytest.approx(expected, rel=1e-9)
    assert expected > 0


def test_an_objective_of_one_entry_carries_the_entrys_own_port_term(shifted):
    model, result = shifted
    s21 = abs(complex(result.s["p2", "p1"][0]))
    pair = _pair(model, result, ("p2", "p1"))
    with_term, without = _combined_reads(model, result, [(("p2", "p1"), 2.0 + 0j)])
    x = OFFSET * (_eta(result, "p1") + _eta(result, "p2"))
    # 2 |S21| (first order + expm1(x) - x) is the entry's expm1 term, twice
    assert with_term.linear - without.linear == pytest.approx(
        2 * s21 * np.expm1(x), rel=1e-9
    )
    # with ct = 1 the objective carries at least the entry's own term
    one, none = _combined_reads(model, result, [(("p2", "p1"), 1.0 + 0j)])
    assert one.linear - none.linear >= pair.port * (1 - 1e-9)


def test_an_objectives_weights_gain_the_term_only_behind_the_port_faces(shifted):
    model, result = shifted
    with_term, without = _combined_reads(model, result, [(("p2", "p1"), 1.0 + 0j)])
    extra = with_term.weights - without.weights
    owners = np.unique(
        np.concatenate(
            [
                owner_tetrahedra(
                    model, result.port_modes[name].e_field._data()[0].section
                )
                for name in ("p1", "p2")
            ]
        )
    )
    off = np.setdiff1d(np.arange(len(extra)), owners)
    assert np.all(extra[off] == 0)
    assert np.all(extra[owners] > 0)


def test_an_objective_remainder_uses_the_entry_value_with_the_term(shifted):
    model, result = shifted
    f = float(result.s.frequency[0])
    pair = _pair(model, result, ("p2", "p1"))
    curvature = np.array([[3.0]])
    terms = est._combined(
        [(f, pair)], np.array([1.0 + 0j]), curvature, len(model.mesh.tetrahedra)
    )
    # 1/2 H eta^2 with the very eta the entry reports, term included: the
    # same product of the same floats
    assert terms.remainder == pytest.approx(0.5 * 3.0 * pair.value**2, rel=1e-12)
