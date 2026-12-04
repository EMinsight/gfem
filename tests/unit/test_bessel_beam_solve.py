r"""A `gfem.BesselBeam` as a driven source: solve, readers and refusals.

A unit cube (um) on a coarse structured mesh at order 2, cut by the planes
z = 0.25 and z = 0.5 into a substrate, a film and air, wrapped in a perfectly
matched layer whose regions carry the stack's materials, with a one-cell
particle on the film (the cube of the layered-solve tests). The beam's field
is checked in tests/unit/test_bessel_beam_field.py; here the checks are that
the source reaches every reader the way a plane wave does, and that its
closing cone is the plane wave of the same axis.
"""

import math
import types

import jax
import numpy as np
import pml_cases as pc
import pytest

import gfem
from gfem import _incident, second_order
from gfem._background import Background
from gfem._solve_cache import solve_key

ALL = ("-x", "+x", "-y", "+y", "-z", "+z")
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
F = pc.F0
UM = 1e-6
SUB = gfem.Material(eps_r=2.25)
FILM = gfem.Material(eps_r=4.0)
AIR = gfem.Material()
LOSSY = gfem.Material(eps_r=4.0, tan_delta=0.25)
PARTICLE = gfem.Material(eps_r=6.0, tan_delta=0.05)
STACK = Background([SUB, FILM, AIR], interfaces=[0.25 * UM, 0.5 * UM])
CENTER = (0.5 * UM, 0.5 * UM, 0.5 * UM)


def _layer(z):
    return "sub" if z < 0.25 else "film" if z < 0.5 else "air"


def _particle(c):
    name = _layer(c[2])
    if ((c > 0) & (c < 1)).all():
        inside = 0.25 < c[0] < 0.75 and 0.25 < c[1] < 0.75 and 0.5 < c[2] < 0.75
        return "particle" if inside else name
    return f"pml_{name}"


def _scatterer(c):
    inside = ((c > 0) & (c < 1)).all()
    if ((c > 0.25) & (c < 0.5)).all():
        return "scat"
    return "air" if inside else "pml"


def _beam(name="cone", *, cone=0.3, charge=1, polarization="RCP", **kwargs):
    args = {"center": CENTER, "theta": math.pi} | kwargs
    return gfem.BesselBeam(
        name, cone_angle=cone, charge=charge, polarization=polarization, **args
    )


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = pc.box(
        tmp_path_factory.mktemp("bessel") / "s.msh",
        ALL,
        thickness=0.25,
        cells=4,
        volume=_particle,
    )
    materials = {
        "sub": SUB,
        "film": FILM,
        "air": AIR,
        "pml_sub": SUB,
        "pml_film": FILM,
        "pml_air": AIR,
        "particle": PARTICLE,
    }
    return gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials=materials,
        pml=gfem.PML(["pml_sub", "pml_film", "pml_air"]),
        background=STACK,
    )


@pytest.fixture(scope="module")
def cube(tmp_path_factory):
    """A lossy cube in homogeneous air (the cube of the cross-section tests)."""
    path = pc.box(
        tmp_path_factory.mktemp("bessel_cube") / "c.msh",
        ALL,
        thickness=0.25,
        cells=4,
        volume=_scatterer,
    )
    return gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"air": AIR, "pml": AIR, "scat": LOSSY},
        pml=gfem.PML("pml"),
        background=AIR,
    )


def _solve(model, *sources):
    problem = gfem.Driven(F, sources=sources, keep_fields=True)
    return gfem.solve(model, problem, options=OPTIONS)


#: The small-cone angles of the plane-wave limit, rad.
CONES = (0.04, 0.02)


@pytest.fixture(scope="module")
def lit(model):
    return _solve(
        model,
        _beam("vortex", charge=2, polarization="LCP", amplitude=2j),
        _beam("radial", charge=0, polarization="radial"),
        gfem.PlaneWave("wave", theta=math.pi, polarization="TM", amplitude=1.0),
        *(
            _beam(f"cone{i}", cone=c, charge=0, polarization="TM")
            for i, c in enumerate(CONES)
        ),
    )


@pytest.fixture(scope="module")
def tilted(cube):
    """A charged beam with its axis tilted, in a homogeneous background."""
    beam = _beam("tilted", theta=2.6, phi=0.3, center=(0.4 * UM,) * 3)
    return _solve(cube, beam)


def _value(x):
    return float(np.asarray(x).reshape(()))


def test_the_cross_sections_of_a_bessel_beam_are_finite_and_add_up(model, lit):
    for name in ("vortex", "radial"):
        xs = gfem.cross_sections(lit, name, model=model)
        assert np.isfinite([xs.absorption, xs.scattering, xs.extinction]).all()
        assert (xs.absorption > 0).all()
        assert (xs.scattering > 0).all()
        np.testing.assert_array_equal(xs.extinction, xs.absorption + xs.scattering)


def test_the_intensity_is_one_cone_waves_in_the_incidence_layer(model, lit):
    eta = _incident.impedance_of(AIR)
    xs = gfem.cross_sections(lit, "vortex", model=model)
    # |E_0|^2 / (2 eta) with E_0 = 2i, one division and one product
    assert xs.intensity[0] == pytest.approx(4 / (2 * eta), rel=1e-14, abs=0)
    plane = gfem.cross_sections(lit, "wave", model=model)
    assert plane.intensity[0] == pytest.approx(1 / (2 * eta), rel=1e-14, abs=0)


def test_the_absorbed_power_is_the_corrected_flux_of_the_particle(model, lit):
    xs = gfem.cross_sections(lit, "vortex", model=model)
    absorbed = -_value(
        gfem.power_flow(lit.e_field(F, "vortex"), "particle", model=model)
    )
    # the balance is an identity of the discrete system, as for a plane wave
    # (the cross-section tests' gate): its two sides differ by the solve's
    # round-off, far under 1e-10, the gate that stays over the threaded
    # factorization spread of about 1e-12 by two decades
    assert xs.absorption[0] * xs.intensity[0] == pytest.approx(
        absorbed, rel=1e-10, abs=0
    )


def _relative(a, b):
    return float(abs(a - b) / abs(b))


def test_a_closing_cone_lights_the_particle_as_the_plane_wave_does(model, lit):
    plane = gfem.cross_sections(lit, "wave", model=model)
    wide, narrow = (
        gfem.cross_sections(lit, f"cone{i}", model=model) for i in range(len(CONES))
    )
    # Same intensity: both |E_0|^2 / (2 eta) with E_0 = 1.
    np.testing.assert_allclose(wide.intensity, plane.intensity, rtol=1e-14)
    # The Bessel field is the azimuthal mean of the cone's waves. Each wave
    # depends on theta_0 through sin and cos of it and on the azimuth through
    # cos and sin (its direction and its Jones pair), so the terms of first
    # order in theta_0 average to zero: E_B = E_PW + theta_0^2 E_2 + O(theta_0^4).
    # A cross section is quadratic in the field, so it differs from the plane
    # wave's by theta_0^2 times a constant B' of the geometry. B' is bounded by
    # twice (the cross section is quadratic) the relative second-order change of
    # one wave: the transverse phase (k rho)^2 / 4, the axial phase k n z / 2
    # (both from expanding k theta_0 sin and k cos theta_0 in theta_0, over the
    # domain, rho <= 1.1 um from the axis and |z - z_c| <= 0.9 um, k = 2 pi /
    # lambda, n <= 2 the largest index) and the stack's coefficients, whose angle
    # derivatives stay O(1) because the wave goes from low to high index (the
    # critical angle of the film to air, 30 degrees, is far from 0.04 rad); the
    # last is allowed 2. So B' <= 2 ((2 pi 1.1)^2 / 4 + 2 pi 0.9 + 2) = 39 (this
    # bound is loose: measured B' is 1.6 for the absorption and 0.95 for the
    # scattering, constant to 1% from theta_0 = 0.16 to 0.01).
    bound = 2 * ((2 * math.pi * 1.1) ** 2 / 4 + 2 * math.pi * 0.9 * 2 / 2 + 2)
    for xs, c in ((wide, CONES[0]), (narrow, CONES[1])):
        for got, ref in (
            (xs.absorption, plane.absorption),
            (xs.scattering, plane.scattering),
        ):
            assert _relative(_value(got), _value(ref)) <= bound * c**2
    # the error falls as theta_0^2: halving the angle divides it by 4, up to the
    # theta_0^4 term (a relative theta_0^2 B' = 0.063 at most at 0.04, so the
    # ratio lies within a factor 1 +- 0.063 of 4 for both cones: [3.5, 4.5];
    # measured 3.99)
    for name in ("absorption", "scattering"):
        ref = _value(getattr(plane, name))
        e_wide = abs(_value(getattr(wide, name)) - ref)
        e_narrow = abs(_value(getattr(narrow, name)) - ref)
        assert 3.5 < e_wide / e_narrow < 4.5


def test_the_charge_changes_the_solution(model, lit):
    result = _solve(model, _beam("plus", charge=1), _beam("minus", charge=-1))
    plus = gfem.cross_sections(result, "plus", model=model)
    zero = gfem.cross_sections(lit, "radial", model=model)
    assert abs(plus.absorption[0] / zero.absorption[0] - 1) > 1e-2


# --- readers -----------------------------------------------------------------------


def test_the_job_round_trip_keeps_the_beam_exactly(model, tmp_path):
    beam = _beam("v", charge=-3, polarization=(1.0, 0.5j), amplitude=0.5 - 2j)
    radial = _beam("r", charge=0, polarization="radial")
    job = gfem.Job(model, gfem.Driven(F, sources=[beam, radial]))
    back = gfem.Job.from_json(job.to_json(tmp_path / "job.json"))
    assert back.problem.sources == (beam, radial)
    assert isinstance(back.problem.sources[0].charge, int)


def test_the_solve_key_differs_by_cone_angle_and_charge(model):
    def key(**kwargs):
        problem = gfem.Driven(F, sources=_beam(**kwargs))
        return solve_key(model, problem, OPTIONS)[0]

    assert key(charge=1) == key(charge=1)
    assert key(charge=1) != key(charge=2)
    assert key(charge=1) != key(charge=-1)
    assert key(cone=0.3) != key(cone=0.31)
    assert key(amplitude=1.0) != key(amplitude=1j)
    assert key(charge=0, polarization="radial") != key(charge=0, polarization="TE")


def test_the_multipole_amplitude_is_the_complex_peak_field():
    beam = _beam(amplitude=2j)
    kind = _incident.kind_of(beam)
    i0 = np.array([1.5e9, 2.5e9])
    out = kind.incident_amplitude(beam, i0, 376.73)
    np.testing.assert_array_equal(out, [2j, 2j])


def test_multipoles_read_a_bessel_beam(cube, tilted):
    mp = gfem.multipoles(tilted, "tilted", model=cube, lmax=2)
    assert np.isfinite(np.asarray(mp.alpha)).all()
    assert np.abs(np.asarray(mp.alpha)).max() > 0


def test_the_scattered_far_field_is_read_and_the_rcs_is_a_plane_waves(cube, tilted):
    ff = gfem.far_field(
        tilted, "tilted", theta=np.array([0.3]), phi=np.array([0.2]), model=cube
    )
    assert np.isfinite(np.asarray(ff.e_theta)).all()
    assert np.abs(np.asarray(ff.e_theta)).max() > 0
    with pytest.raises(ValueError, match="plane wave's"):
        ff.rcs  # noqa: B018 - the property raises


def test_beam_coupling_refuses_a_bessel_beam_for_its_infinite_power(model, lit):
    with pytest.raises(TypeError, match=r"BesselBeam.*infinite power"):
        gfem.beam_coupling(lit, "vortex", _beam(), model=model)


def test_a_pump_takes_the_amplitude_of_a_bessel_beam_and_no_power(lit):
    powers, phases = second_order._drives(lit, ("vortex",), None, 0.5)
    assert powers == (None,)
    assert phases == (0.5,)
    with pytest.raises(TypeError, match=r"BesselBeam.*infinite power"):
        second_order._drives(lit, ("vortex",), {"vortex": 1.0}, 0.0)


# --- refusals ----------------------------------------------------------------------


def test_a_tilted_axis_on_a_stack_is_refused_and_accepted_in_a_homogeneous_medium():
    beam = _beam(theta=math.pi - 0.2)
    with pytest.raises(NotImplementedError, match=r"axis tilted.*layered"):
        _incident.check_solvable(beam, STACK)
    _incident.check_solvable(beam, Background(AIR))


def test_a_lossy_incidence_layer_or_background_is_refused():
    lossy = gfem.Material(eps_r=2.25, conductivity=1e3)
    stack = Background([lossy, FILM, AIR], interfaces=STACK.interfaces)
    with pytest.raises(NotImplementedError, match=r"layer 0 .* lossy"):
        _incident.check_solvable(_beam(theta=0.0), stack)
    # from above, the lossy layer is not the incidence layer
    _incident.check_solvable(_beam(), stack)
    with pytest.raises(NotImplementedError, match="lossy background"):
        _incident.check_solvable(_beam(), Background(LOSSY))


def test_an_up_going_beam_over_a_ground_plane_is_refused():
    ground = Background([SUB, AIR], interfaces=[0.25 * UM], ground=0.0)
    with pytest.raises(ValueError, match="ground plane"):
        _incident.check_solvable(_beam(theta=0.0), ground)
    _incident.check_solvable(_beam(), ground)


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
        kind.electric(beam, homogeneous, np.zeros((1, 3)), f)
        return f

    with pytest.raises(gfem.NonDifferentiableError, match=r"BesselBeam.*planes"):
        jax.grad(plane)(0.0)
    with pytest.raises(gfem.NonDifferentiableError, match=r"BesselBeam.*frequency"):
        jax.grad(frequency)(F)
