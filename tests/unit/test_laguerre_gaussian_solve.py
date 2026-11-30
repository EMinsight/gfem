"""A `gfem.LaguerreGaussianBeam` as a driven source: solve, readers and refusals.

A unit cube of air ("air", um) in a thin perfectly matched layer holding a
one-cell lossy cube scatterer ("scat") off its centre, on a coarse structured
mesh at order 2 (the cube of the cross-section tests). The beam's field is
checked in tests/unit/test_vortex_beam_field.py; here the checks are that the
source reaches every reader the same way a Gaussian beam does.
"""

import types

import jax
import numpy as np
import pml_cases as pc
import pytest

import gfem
from gfem import _incident
from gfem._background import Background
from gfem._solve_cache import solve_key

ALL = ("-x", "+x", "-y", "+y", "-z", "+z")
AIR = gfem.Material()
LOSSY = gfem.Material(eps_r=4.0, tan_delta=0.25)
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
F = pc.F0
FOCUS = (0.4e-6, 0.4e-6, 0.4e-6)


def _inside(c, lo, hi):
    return bool(((c > lo) & (c < hi)).all())


def _scatterer(c):
    if _inside(c, 0.25, 0.5):
        return "scat"
    if _inside(c, 0.25, 0.75):
        return "box"
    return "air" if _inside(c, 0, 1) else "pml"


def _beam(name="beam", charge=1, polarization="RCP", waist=0.4e-6):
    return gfem.LaguerreGaussianBeam(
        name,
        waist=waist,
        focus=FOCUS,
        theta=0.4,
        charge=charge,
        polarization=polarization,
    )


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("lg") / "s.msh"
    mesh = gfem.Mesh.from_gmsh(
        pc.box(path, ALL, thickness=0.25, cells=4, volume=_scatterer)
    )
    return gfem.Model(
        mesh,
        materials={"air": AIR, "box": AIR, "pml": AIR, "scat": LOSSY},
        pml=gfem.PML("pml"),
        background=AIR,
    )


def _solve(model, *sources):
    problem = gfem.Driven(F, sources=sources, keep_fields=True)
    return gfem.solve(model, problem, options=OPTIONS)


@pytest.fixture(scope="module")
def lit(model):
    return _solve(model, _beam("vortex"), _beam("radial", 0, "radial"))


def _value(x):
    return float(np.asarray(x).reshape(()))


def test_the_cross_sections_of_a_vortex_beam_are_finite_and_add_up(model, lit):
    for name in ("vortex", "radial"):
        xs = gfem.cross_sections(lit, name, model=model)
        assert np.isfinite([xs.absorption, xs.scattering, xs.extinction]).all()
        assert (xs.absorption > 0).all()
        assert (xs.scattering > 0).all()
        np.testing.assert_array_equal(xs.extinction, xs.absorption + xs.scattering)


def test_the_intensity_is_the_reference_intensity_for_every_charge(model, lit):
    reference = _beam().reference_intensity(F, model=model)
    # one closed form for the focal field behind both: equal to round-off
    gaussian = gfem.GaussianBeam(
        "g", waist=0.4e-6, focus=FOCUS, theta=0.4, polarization="TE"
    ).focal_intensity(F, model=model)
    assert reference == pytest.approx(gaussian, rel=1e-12)
    for name in ("vortex", "radial"):
        xs = gfem.cross_sections(lit, name, model=model)
        assert xs.intensity[0] == reference


def test_the_absorbed_power_is_the_corrected_flux_of_the_scatterer(model, lit):
    xs = gfem.cross_sections(lit, "vortex", model=model)
    absorbed = -_value(gfem.power_flow(lit.e_field(F, "vortex"), "scat", model=model))
    # the balance is an identity of the discrete system (as for a Gaussian beam):
    # its two sides differ by the solve's round-off only, measured 3e-13 relative
    # on this mesh with one thread; 1e-10 is the gate of the cross-section
    # tests, far over the threaded factorization spread of about 1e-12
    assert xs.absorption[0] * xs.intensity[0] == pytest.approx(absorbed, rel=1e-10)


def test_a_charge_zero_beam_lights_the_scatterer_as_a_gaussian_beam_does(model):
    lg = _beam("a", charge=0, polarization="TE")
    gaussian = gfem.GaussianBeam(
        "b", waist=0.4e-6, focus=FOCUS, theta=0.4, polarization="TE"
    )
    result = _solve(model, lg, gaussian)
    a = gfem.cross_sections(result, "a", model=model)
    b = gfem.cross_sections(result, "b", model=model)
    # the two sources differ by their two normalizing quadratures (at most 3.4e-15
    # relative) and by round-off in evaluating one closed form two ways; both
    # columns go through one factorization. Measured 8.4e-14 (absorption) and
    # 1.2e-14 (scattering), single thread; the threaded factorization spread is
    # about 1e-12, so 1e-11 holds with one decade over it
    for x, y in ((a.absorption, b.absorption), (a.scattering, b.scattering)):
        np.testing.assert_allclose(x, y, rtol=1e-11)
    np.testing.assert_allclose(a.intensity, b.intensity, rtol=1e-12)


def test_the_charge_changes_the_solution(model, lit):
    result = _solve(model, _beam("plus", 1), _beam("minus", -1))
    plus = gfem.cross_sections(result, "plus", model=model)
    zero = gfem.cross_sections(lit, "radial", model=model)
    assert abs(plus.absorption[0] / zero.absorption[0] - 1) > 1e-2


# --- readers -----------------------------------------------------------------------


def test_the_job_round_trip_keeps_the_beam_exactly(model, tmp_path):
    beam = _beam("v", charge=-3, polarization=(1.0, 0.5j))
    radial = _beam("r", charge=0, polarization="radial")
    job = gfem.Job(model, gfem.Driven(F, sources=[beam, radial]))
    back = gfem.Job.from_json(job.to_json(tmp_path / "job.json"))
    assert back.problem.sources == (beam, radial)
    assert isinstance(back.problem.sources[0].charge, int)


def test_the_solve_key_differs_by_charge_and_not_between_equal_calls(model):
    def key(**kwargs):
        problem = gfem.Driven(F, sources=_beam(**kwargs))
        return solve_key(model, problem, OPTIONS)[0]

    assert key(charge=1) == key(charge=1)
    assert key(charge=1) != key(charge=2)
    assert key(charge=1) != key(charge=-1)
    assert key(charge=0, polarization="radial") != key(charge=0, polarization="TE")
    assert key(waist=0.4e-6) != key(waist=0.5e-6)


def test_the_multipole_amplitude_is_the_square_root_of_two_eta_i():
    kind = _incident.kind_of(_beam())
    i0 = np.array([1.5e9, 2.5e9])
    out = kind.incident_amplitude(_beam(), i0, 376.73)
    np.testing.assert_allclose(out, np.sqrt(2 * 376.73 * i0), rtol=1e-15)
    assert np.iscomplexobj(out)
    wave = gfem.PlaneWave("w", theta=0.0, polarization="TE", amplitude=2j)
    np.testing.assert_array_equal(
        _incident.kind_of(wave).incident_amplitude(wave, i0, 376.73), [2j, 2j]
    )


def test_multipoles_read_a_vortex_beam(model, lit):
    mp = gfem.multipoles(lit, "vortex", model=model, lmax=2)
    assert np.isfinite(np.asarray(mp.alpha)).all()
    assert np.abs(np.asarray(mp.alpha)).max() > 0


def test_a_pump_takes_incident_power_for_a_vortex_beam(lit):
    from gfem import second_order

    powers, _ = second_order._drives(lit, ("vortex",), {"vortex": 0.5}, 0.0)
    assert powers == (0.5,)
    with pytest.raises(ValueError, match="needs incident_power for 'vortex'"):
        second_order._drives(lit, ("vortex",), None, 0.0)


# --- refusals ----------------------------------------------------------------------


def test_a_layered_background_is_refused_naming_the_remedy(model):
    stack = Background([AIR, gfem.Material(eps_r=2.0)], interfaces=[0.0])
    beam = _beam()
    with pytest.raises(NotImplementedError, match=r"layered.*BesselBeam"):
        _incident.check_solvable(beam, stack)
    ground = Background(AIR, ground=-1e-6)
    with pytest.raises(NotImplementedError, match="layered"):
        _incident.check_solvable(beam, ground)


def test_a_lossy_background_is_refused():
    with pytest.raises(NotImplementedError, match="lossy"):
        _incident.check_solvable(_beam(), Background(LOSSY))


def test_a_waist_below_the_floor_is_refused_at_the_frequency(model):
    tight = _beam(waist=0.01e-6)
    with pytest.raises(ValueError, match=r"k w0 = .* below 0\.2"):
        _incident.check_frequency(tight, Background(AIR), F)
    with pytest.raises(ValueError, match=r"k w0 = .* below 0\.2"):
        _solve(model, tight)


def test_a_traced_background_plane_or_frequency_is_refused_by_name():
    beam = _beam()
    kind = _incident.kind_of(beam)
    homogeneous = Background(AIR)

    def plane(z):
        # a stand-in for a stack whose plane is a tracer (a Background refuses
        # one today): the kind must name itself rather than fail in float()
        stack = types.SimpleNamespace(
            layers=homogeneous.layers, interfaces=(z,), ground=None
        )
        kind.check(beam, stack)
        return z

    def frequency(f):
        kind.check_frequency(beam, homogeneous, f)
        return f

    with pytest.raises(
        gfem.NonDifferentiableError, match=r"LaguerreGaussianBeam.*planes"
    ):
        jax.grad(plane)(0.0)
    with pytest.raises(
        gfem.NonDifferentiableError, match=r"LaguerreGaussianBeam.*frequency"
    ):
        jax.grad(frequency)(F)
