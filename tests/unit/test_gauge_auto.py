"""``gauge="auto"`` gauges a driven solve only below a cutoff in k0 h_min.

The cutoff is ``gauge._gauge_cutoff(gauge_tolerance)``: k0 h_min = 1e-5 at the
solve's lowest frequency by default, 1e-3 at ``gauge_tolerance=1e-10``. The
boundary frequency is derived from it, the model's shortest edge
(``LowFrequencyFloor``) and the exact speed of light.
"""

import dataclasses
import logging
import math
import warnings

import numpy as np
import pytest
import scipy.constants as const
import structured_meshes as sm

import gfem
from gfem._engine import driven, driven_system, gauge
from gfem._engine.driven import DrivenRule

L, W, H = 10.0, 2.0, 1.0  # mm
SIGMA, THICKNESS = 5.8e7, 1e-6  # copper sheet, 1 um
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """A strip line with a Conductor sheet below and a PEC above, order 1."""
    path = tmp_path_factory.mktemp("line") / "line.msh"
    sm.write_msh22(path, sm.strip_line(L, W, H, (10, 2, 2)))
    return gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={"dielectric": gfem.Material(eps_r=4.0)},
        boundaries=[gfem.Conductor("bottom", SIGMA, THICKNESS), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z", impedance=50.0),
            gfem.LumpedPort("p2", "port2", "+z", impedance=50.0),
        ],
    )


def _cutoff_frequency(model):
    """The frequency at which k0 h_min = the cutoff, Hz."""
    h_min = driven.LowFrequencyFloor.of(model).h_min
    return K * const.c / (2 * math.pi * h_min)


def _options(mode):
    return dataclasses.replace(OPTIONS, gauge=mode)


def _choice(model, problem, mode="auto"):
    return DrivenRule(model, problem, _options(mode)).gauge


def _s(model, frequency, mode):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gfem.LowFrequencyWarning)
        result = gfem.solve(model, gfem.Driven(frequency), options=_options(mode))
    return np.asarray(result.s.values)


# --- the resolver ---------------------------------------------------------------

K = gauge._gauge_cutoff(gfem.SolverOptions().gauge_tolerance)


def _resolve(mode="auto", **kwargs):
    return gauge.resolve_gauge(
        mode, linear_solver="direct", kind="direct", device="cpu", **kwargs
    )


def test_auto_gauges_just_below_the_cutoff_and_not_at_or_above_it():
    assert _resolve(k0h_low=float(np.nextafter(K, 0))).on
    for k0h in (K, np.nextafter(K, 1), 1.0):
        choice = _resolve(k0h_low=float(k0h))
        assert not choice.on


def test_auto_gauges_where_the_lowest_frequency_is_unknown():
    assert _resolve().on
    assert _resolve(k0h_low=None).on


def test_the_ungauged_choice_names_k0h_and_the_cutoff():
    choice = _resolve(k0h_low=2.1e-5)
    assert choice.reason == "k0*h_min = 2.1e-05 >= 1e-05 at the lowest frequency"
    assert choice.clause == (
        "The solve is ungauged (k0*h_min = 2.1e-05 at its lowest frequency, at or "
        "above gauge='auto''s cutoff of 1e-05): gauge='tree_cotree' keeps these "
        "digits."
    )
    loose = _resolve(k0h_low=2.1e-3, tolerance=1e-10)
    assert loose.reason == "k0*h_min = 0.0021 >= 0.001 at the lowest frequency"


def test_the_cutoff_follows_the_tolerance():
    # sqrt(1e-16 / tol): exact powers of ten up to one rounding of the sqrt
    assert gauge._gauge_cutoff(1e-6) == pytest.approx(1e-5, rel=1e-14)
    assert gauge._gauge_cutoff(1e-10) == pytest.approx(1e-3, rel=1e-14)
    assert pytest.approx(1e-5, rel=1e-14) == K


def test_a_tighter_tolerance_gauges_between_the_two_cutoffs():
    # k0 h_min = 1e-4 lies between 1e-5 (default) and 1e-3 (tolerance 1e-10)
    assert not _resolve(k0h_low=1e-4).on
    assert _resolve(k0h_low=1e-4, tolerance=1e-10).on
    assert not _resolve(k0h_low=1e-3 * 1.01, tolerance=1e-10).on


def test_a_thin_conductor_scale_stays_gauged_by_default():
    # a 50 nm feature at 1 GHz: k0 h = 2 pi 1e9 5e-8 / c ~ 1e-6 < 1e-5
    k0h = 2 * math.pi * 1e9 * 50e-9 / const.c
    assert 0.5e-6 < k0h < 2e-6
    assert _resolve(k0h_low=k0h).on


@pytest.mark.parametrize("bad", [0, -1e-6, 1, 2.0, math.nan, math.inf, -math.inf])
def test_an_invalid_gauge_tolerance_raises_naming_the_field(bad):
    with pytest.raises(ValueError, match="gauge_tolerance"):
        gfem.SolverOptions(gauge_tolerance=bad)


def test_tree_cotree_and_none_ignore_k0h_low():
    for k0h in (None, 1e-8, K, 1.0):
        assert _resolve("tree_cotree", k0h_low=k0h) == gauge.GaugeChoice(on=True)
        assert _resolve("none", k0h_low=k0h) == _resolve("none")
    assert _resolve("none").reason == "gauge='none'"


def test_an_out_of_scope_reason_wins_over_the_cutoff():
    choice = gauge.resolve_gauge(
        "auto",
        linear_solver="bddc_gmres",
        kind="bddc_gmres",
        device="cpu",
        k0h_low=1.0,
    )
    assert not choice.on
    assert choice.reason == "linear_solver='bddc_gmres'"
    periodic = _resolve(periodic=True, k0h_low=1.0)
    assert periodic.reason == "a periodic pair"
    assert periodic.clause.startswith("This solve cannot be gauged")


# --- the driven solve -----------------------------------------------------------


def test_the_choice_follows_the_lowest_frequency(model):
    f_c = _cutoff_frequency(model)
    assert _choice(model, gfem.Driven((0.5 * f_c,))).on
    off = _choice(model, gfem.Driven((2 * f_c,)))
    assert not off.on
    assert off.reason.startswith("k0*h_min = ")


def test_a_tighter_gauge_tolerance_gauges_a_solve_the_default_leaves_ungauged(model):
    # k0 h_min = 10 K = 1e-4, between the default cutoff and 1e-3
    problem = gfem.Driven((10 * _cutoff_frequency(model),))
    assert not _choice(model, problem).on
    tight = dataclasses.replace(OPTIONS, gauge_tolerance=1e-10)
    assert DrivenRule(model, problem, tight).gauge.on


def test_a_sweep_across_the_cutoff_keeps_one_choice(model, caplog):
    f_c = _cutoff_frequency(model)
    grid = (0.5 * f_c, 2 * f_c)
    assert _choice(model, gfem.Driven(grid)).on
    adaptive = gfem.Driven(np.linspace(0.5 * f_c, 4 * f_c, 8), sweep="adaptive")
    assert _choice(model, adaptive).on
    frozen = dataclasses.replace(
        adaptive, samples=(adaptive.frequency[3], adaptive.frequency[0])
    )
    assert _choice(model, frozen).on
    with caplog.at_level(logging.INFO, logger="gfem.solver"):
        gfem.solve(model, gfem.Driven(grid), options=OPTIONS)
    (record,) = [r for r in caplog.records if hasattr(r, "gauge")]
    assert record.gauge == "tree_cotree"


def test_frequency_workers_keep_the_parents_choice(model, caplog):
    f_c = _cutoff_frequency(model)
    options = dataclasses.replace(OPTIONS, frequency_workers=2)
    with caplog.at_level(logging.INFO, logger="gfem.solver"):
        gfem.solve(model, gfem.Driven((0.5 * f_c, 2 * f_c)), options=options)
    (record,) = [r for r in caplog.records if hasattr(r, "gauge")]
    assert record.gauge == "tree_cotree"


def test_a_sweep_above_the_cutoff_is_ungauged(model):
    f_c = _cutoff_frequency(model)
    assert not _choice(model, gfem.Driven((2 * f_c, 4 * f_c))).on


#: One thread and a direct solve, as in test_traced_frequency.py: the jitted and
#: eager forwards run the same host operations on the same frequencies.
TRACED_OPTIONS = dataclasses.replace(OPTIONS, threads=1)
#: test_traced_frequency.py's gate between a traced and an eager solve of one
#: grid (|S| <= 1): ten times the largest round-off measured between two
#: solves, floored at 1e-13.
VMAP_ATOL = 1e-13


def _traced_s(model):
    def s(frequency):
        problem = gfem.Driven(frequency)
        return gfem.solve(model, problem, options=TRACED_OPTIONS).s.values

    return s


def _gauge_bases(monkeypatch):
    """The number of gauge bases built, counted from now."""
    built = []

    def counted(*args, **kwargs):
        built.append(None)
        return gauge.gauge_basis(*args, **kwargs)

    monkeypatch.setattr(driven_system, "gauge_basis", counted)
    return built


@pytest.mark.parametrize(("factor", "gauged"), [(0.5, True), (2.0, False)])
def test_a_jitted_solve_resolves_auto_from_its_concrete_frequency(
    model, monkeypatch, caplog, factor, gauged
):
    import jax
    import jax.numpy as jnp

    grid = (factor * _cutoff_frequency(model),)
    s = _traced_s(model)
    eager = np.asarray(s(grid))
    built = _gauge_bases(monkeypatch)
    with caplog.at_level(logging.INFO, logger="gfem.solver"):
        traced = np.asarray(jax.jit(s)(jnp.asarray(grid)))
    # the host resolves "auto" from the concrete grid: the eager solve's path
    assert bool(built) is gauged
    (record,) = [r for r in caplog.records if hasattr(r, "gauge")]
    assert (record.gauge == "tree_cotree") is gauged
    np.testing.assert_allclose(traced, eager, rtol=0, atol=VMAP_ATOL)


def test_a_vmapped_solve_resolves_auto_per_grid(model, caplog):
    import jax
    import jax.numpy as jnp

    f_c = _cutoff_frequency(model)
    grids = ((0.5 * f_c,), (2 * f_c,))
    s = _traced_s(model)
    with caplog.at_level(logging.INFO, logger="gfem.solver"):
        batched = np.asarray(jax.vmap(s)(jnp.asarray(grids)))
    # one host call per grid, each with its own choice, logged once
    records = [r.gauge for r in caplog.records if hasattr(r, "gauge")]
    assert records == ["tree_cotree", None]
    for row, grid in zip(batched, grids, strict=True):
        np.testing.assert_allclose(row, np.asarray(s(grid)), rtol=0, atol=VMAP_ATOL)


@pytest.mark.parametrize("factor", [2.0, 10.0])
def test_above_the_cutoff_auto_is_ungauged_and_within_the_bound_of_the_gauge(
    model, factor, monkeypatch
):
    f = factor * _cutoff_frequency(model)

    def refused(*_args, **_kwargs):
        raise AssertionError("gauge='auto' above the cutoff built a gauge basis")

    monkeypatch.setattr(driven_system, "gauge_basis", refused)
    auto = _s(model, f, "auto")
    none = _s(model, f, "none")
    monkeypatch.undo()
    k0h = factor * K
    # "auto" and "none" run the same ungauged operations (no gauge basis is
    # built above), but two runs of the same direct solve are not bit-equal
    # (measured 4e-16 between two identical runs). Each S is within
    # 1e-16/(k0 h)^2 of the exact one, so the two are within twice that.
    bound = 1e-16 / k0h**2
    assert np.abs(auto - none).max() <= 2 * bound
    # Against the gauged S: the ungauged error bound plus the gauged solve's
    # own difference from an ungauged one after its refinement step, 1e-13 on
    # this Conductor line (the bound pinned in test_gauge_refinement.py, 6.7x
    # over the 1.5e-14 measured there). Measured |auto - tree_cotree| here:
    # 2.5e-13 (factor 2, allowance 2.5e-11) and 1.2e-13 (factor 10, allowance
    # 1.1e-12).
    allowance = bound + 1e-13
    assert np.abs(auto - _s(model, f, "tree_cotree")).max() <= allowance


def test_none_and_tree_cotree_do_not_read_the_cutoff(model):
    f_c = _cutoff_frequency(model)
    assert _choice(model, gfem.Driven((2 * f_c,)), "tree_cotree").on
    assert not _choice(model, gfem.Driven((0.5 * f_c,)), "none").on
