r"""Incident fields on a 2D model: the H1 interpolant, exactness and refusals."""

import dataclasses
import math
from types import SimpleNamespace

import jax.numpy as jnp
import ngsolve as ngs
import numpy as np
import pytest
import source2d_cases
from scipy.constants import c, mu_0

import gfem
from gfem._engine.fields import fe_space
from gfem._engine.incident2d import (
    check_contact_2d,
    check_incident_model_2d,
    h1_interpolant,
    incident_coefficients_2d,
)

UM = 1e-6


@pytest.fixture(scope="module")
def mesh():
    return gfem.Mesh.from_gmsh(source2d_cases.disk_in_square(), length_unit="um")


def _support(mesh):
    return tuple(mesh.volumes), ()


def _polynomial(points, degree):
    """A degree-``degree`` polynomial of the points in metres, complex."""
    x, y = points[:, 0] / UM, points[:, 1] / UM
    out = np.zeros(len(points), complex)
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            out += (0.3 + 0.1 * i - 0.2j * j) * x**i * y**j
    return out


@pytest.mark.parametrize("order", [1, 2, 3])
def test_h1_interpolant_reproduces_polynomials(mesh, order):
    support, excluded = _support(mesh)
    interpolant = h1_interpolant(mesh, support, excluded, order)
    coefficients = interpolant(_polynomial(interpolant.points, order))
    field = gfem.Field(
        coefficients=jnp.asarray(coefficients),
        mesh=mesh,
        quantity="Ez",
        unit="V/m",
        space="h1",
        order=order,
        support=support,
    )
    rng = np.random.default_rng(1)
    probe = rng.uniform(-1.9, 1.9, (200, 2)) * UM
    got = np.asarray(field.at(probe))
    want = _polynomial(probe, order)
    # the local solves have condition ~1e2-1e3 and sum at most ~20 terms per
    # coefficient, so the error is about 1e3 * 20 * 2.2e-16 ~ 4e-12 of the
    # polynomial's size at worst; measured 2e-16, 2e-16 and 7e-16 at p = 1, 2, 3
    scale = np.abs(want).max()
    assert np.abs(got - want).max() <= 1e-12 * scale


def _smooth(points):
    """A non-polynomial complex function of the points in metres."""
    x, y = points[:, 0] / UM, points[:, 1] / UM
    return np.exp(-0.7j * x + 0.3 * y) * (1.2 + np.sin(0.9 * x - 0.4 * y))


@pytest.mark.parametrize("order", [1, 2, 3])
def test_h1_interpolant_equals_ngsolve_dual_set(mesh, order):
    support, excluded = _support(mesh)
    interpolant = h1_interpolant(mesh, support, excluded, order)
    ours = interpolant(_smooth(interpolant.points))
    built, space, _ = fe_space(mesh, support, excluded, "h1", order)
    # NGSolve works in the mesh unit (um here), the points in metres
    lengths = built.scale
    x, y = ngs.x * lengths / UM, ngs.y * lengths / UM
    function = ngs.exp(-0.7j * x + 0.3 * y) * (1.2 + ngs.sin(0.9 * x - 0.4 * y))
    # every area is in the support, so the compressed space is the full one
    complex_space = ngs.H1(built.mesh, order=order, complex=True)
    assert complex_space.ndof == space.ndof
    grid = ngs.GridFunction(complex_space)
    grid.Set(function, dual=True)
    theirs = np.array(grid.vec.FV().NumPy())
    # both take the same moments (Gauss rules of order 2p against the same
    # polynomial spaces): they differ by round-off of the local solves, about
    # (condition 1e2-1e3) * 20 terms * 2.2e-16 relative to the largest value;
    # measured 4e-16, 5e-15 and 3e-14 at p = 1, 2, 3 (it grows with the order)
    assert ours.shape == theirs.shape
    assert np.abs(ours - theirs).max() <= 1e-10 * np.abs(theirs).max()


# --- a plane wave on a model of nothing --------------------------------------------

F = 2e14  # Hz: a 1.5 um wavelength in a 4 um square
E0 = 2.0  # V/m
PHI = 0.3  # rad: an in-plane direction off both axes
AIR = gfem.Material()
OPTIONS = gfem.SolverOptions(order=2)


def _model(mesh, *, disk=AIR, boundaries=None, **kw):
    return gfem.Model(
        mesh,
        materials={"disk": disk, "air": AIR},
        boundaries=[gfem.Absorbing("outer")] if boundaries is None else boundaries,
        background=kw.pop("background", AIR),
        **kw,
    )


def _wave(polarization, **kw):
    return gfem.PlaneWave(
        "w", theta=math.pi / 2, phi=PHI, polarization=polarization, amplitude=E0, **kw
    )


def _solve(model, solved, source, **kw):
    problem = gfem.Driven(
        F, sources=source, polarization=solved, keep_fields=True, **kw
    )
    return gfem.solve(model, problem, options=OPTIONS)


# the TM wave's E_z is -E0 (theta-hat is -z at theta = pi/2) and the TE wave's H_z
# is +E0/eta, phased from the model origin
SOLVED = {"Ez": ("TM", -E0), "Hz": ("TE", E0 / (mu_0 * c))}


@pytest.mark.parametrize("solved", ["Ez", "Hz"])
def test_no_scatterer_is_exact(mesh, solved):
    wave, amplitude = SOLVED[solved]
    result = _solve(_model(mesh), solved, _wave(wave))
    vertices = np.asarray(mesh.nodes)
    k = 2 * math.pi * F / c
    want = amplitude * np.exp(
        -1j * k * (math.cos(PHI) * vertices[:, 0] + math.sin(PHI) * vertices[:, 1])
    )
    if solved == "Ez":
        total = result.e_field(F, "w")
        got = np.asarray(total.at(vertices))
        # no scatterer: the scattered part is the direct solve's residual, a
        # backward error of order eps times a growth factor times a condition
        # number, below 1e6 on this box: at most eps * 1e6 = 2.2e-10, so the
        # gate 1e-9 keeps a factor of 4; measured 6e-16
        scattered = np.asarray(result.e_field(F, "w", part="scattered").at(vertices))
        assert np.abs(scattered).max() <= 1e-9 * np.abs(want).max()
        # vertex values of the interpolant are the nodal values: exact
        assert np.abs(got - want).max() <= 1e-9 * np.abs(want).max()
    else:
        got = np.asarray(result.h_field(F, "w").at(vertices))
        # H_z is read from a central difference of E with step 1e-4/k, whose
        # truncation (k delta)^2 / 6 = 1.7e-9 of the field bounds the error of
        # the reader (measured 1.4e-9, the weights cos^4 + sin^4 of phi); the
        # difference's round-off is 2e-16 / 1e-4 = 2e-12. So the gate is 2e-9,
        # not 1e-9.
        assert np.abs(got - want).max() <= 2e-9 * np.abs(want).max()


def test_hz_scattered_part_is_the_interpolant_residual(mesh):
    result = _solve(_model(mesh), "Hz", _wave("TE"))
    field = result.h_field(F, "w")
    incident = incident_coefficients_2d(field, field._incident)
    # the same reader and interpolant, so only the solve's residual remains
    scale = np.abs(incident).max()
    assert np.abs(np.asarray(field.coefficients) - incident).max() <= 1e-9 * scale


@pytest.mark.parametrize("solved", ["Ez", "Hz"])
def test_a_beam_on_an_empty_domain_is_exact_and_carries_1_w_per_m(mesh, solved):
    polarization = "TM" if solved == "Ez" else "TE"
    # waist 0.5 um (k w0 = 2.1), along +x
    beam = gfem.GaussianBeam(
        "w", waist=0.5 * UM, theta=math.pi / 2, polarization=polarization
    )
    result = _solve(_model(mesh), solved, beam)
    field = result.e_field(F, "w") if solved == "Ez" else result.h_field(F, "w")
    incident = incident_coefficients_2d(field, field._incident)
    # no scatterer: what is left of the scattered part is the direct solve's
    # residual, a backward error of order eps times a growth factor times a
    # condition number below 1e6 on this box (gate 1e-9); measured 3e-15 for Ez
    # and 4e-15 for Hz
    scattered = np.abs(np.asarray(field.coefficients) - incident).max()
    assert scattered <= 1e-9 * np.abs(incident).max()
    # the total field's flux through the line x = 0 across the beam, for order 2 at
    # a mesh size of 0.2 um (lambda / 7.5): the interpolation error of the field's
    # flux, measured 5.4e-4 on both polarizations; the gate 1e-2 keeps a
    # factor of 18. The line is 8 w0 wide, so the beam outside it is e^-32 of its power
    plain = dataclasses.replace(field, _incident=None)
    power = float(gfem.power_flow(plain, lambda c: c[:, 0] < 0, model=_model(mesh)))
    assert abs(power - 1.0) <= 1e-2


@pytest.mark.parametrize(
    ("polarization", "wall", "gist"),
    [
        ("TM", gfem.PMC, r"eta \|n x H_inc\|"),
        ("TE", gfem.PMC, r"eta \|n x H_inc\|"),
        ("TM", gfem.PEC, r"\|n x E_inc\|"),
        ("TE", gfem.PEC, r"\|n x E_inc\|"),
    ],
)
def test_a_beam_across_a_wall_is_refused_by_its_in_plane_field(
    mesh, polarization, wall, gist
):
    # the beam crosses the walls x = +-2 um at about half its peak: the contact
    # check reads its in-plane field from the gradient, and the ratio is far
    # above the 1e-6 gate whichever polarization the wall reads
    beam = gfem.GaussianBeam(
        "w", waist=1.0 * UM, theta=math.pi / 2, polarization=polarization
    )
    model = _model(mesh, boundaries=[wall("outer")])
    with pytest.raises(ValueError, match=gist):
        check_contact_2d(model, [beam], [F])


# --- refusals ----------------------------------------------------------------------


def test_a_model_with_no_absorbing_line_is_refused(mesh):
    model = _model(mesh, boundaries=[gfem.PEC("outer")])
    with pytest.raises(
        ValueError, match=r"PlaneWave 'w' needs a radiating.*no Absorbing line"
    ):
        _solve(model, "Ez", _wave("TM"))


def test_a_layered_background_is_refused(mesh):
    stack = gfem.Background([AIR, gfem.Material(eps_r=2.0)], interfaces=[0.5e-6])
    with pytest.raises(
        NotImplementedError, match=r"layered background on a 2D model.*normal to z"
    ):
        _solve(_model(mesh, background=stack), "Ez", _wave("TM"))


def test_conical_incidence_is_refused():
    wave = gfem.PlaneWave("w", theta=0.3, polarization="TM")
    with pytest.raises(NotImplementedError, match=r"theta=0.3.*theta must be pi/2"):
        gfem.Driven(F, sources=wave, polarization="Ez")


@pytest.mark.parametrize(
    ("solved", "polarization", "gist"),
    [
        ("Ez", "TE", r"is TE \(E in the plane\), but the problem solves Ez.*'TM'"),
        ("Hz", "TM", r"is TM \(E along -z\), but the problem solves Hz.*'TE'"),
        ("Ez", "RCP", r"RCP.*mixes TM"),
        ("Hz", "LCP", r"LCP.*mixes TM"),
        ("Ez", (1.0, 1e-3), r"Jones pair.*mixes TM"),
    ],
)
def test_a_polarization_the_problem_does_not_solve_is_refused(
    solved, polarization, gist
):
    wave = _wave(polarization)
    with pytest.raises(NotImplementedError, match=gist):
        gfem.Driven(F, sources=wave, polarization=solved)


@pytest.mark.parametrize(("solved", "pair"), [("Ez", (1j, 0)), ("Hz", (0, -1))])
def test_a_jones_pair_of_the_solved_polarization_is_accepted(solved, pair):
    assert gfem.Driven(F, sources=_wave(pair), polarization=solved).sources


def test_an_incident_field_with_the_wrong_component_is_refused(mesh):
    def in_plane(points, _frequency):
        return np.stack([np.ones(len(points)), 0 * points[:, 0], 0 * points[:, 0]], 1)

    field = gfem.IncidentField("f", in_plane)
    with pytest.raises(
        ValueError, match=r"IncidentField 'f' has an in-plane electric field"
    ):
        _solve(_model(mesh), "Ez", field)


def test_an_incident_field_along_z_is_refused_in_hz(mesh):
    def along_z(points, _frequency):
        return np.stack([0 * points[:, 0], 0 * points[:, 0], np.ones(len(points))], 1)

    field = gfem.IncidentField("f", along_z)
    with pytest.raises(
        ValueError, match=r"IncidentField 'f' has an electric field along z"
    ):
        _solve(_model(mesh), "Hz", field)


def _bare(cls, name="t"):
    """An instance of ``cls`` with a name only: the refusal reads no more."""
    source = object.__new__(cls)
    object.__setattr__(source, "name", name)
    return source


@pytest.mark.parametrize(
    ("source", "gist"),
    [
        (
            gfem.LaguerreGaussianBeam(
                "l", waist=1e-6, theta=math.pi / 2, charge=1, polarization="RCP"
            ),
            r"LaguerreGaussianBeam is a 3D beam.*GaussianBeam or a PlaneWave",
        ),
        (
            gfem.BesselBeam(
                "b", cone_angle=0.3, theta=math.pi / 2, charge=1, polarization="RCP"
            ),
            r"BesselBeam is a 3D beam",
        ),
        (
            _bare(gfem.TabulatedIncidentField),
            r"solve the IncidentField it was tabulated from",
        ),
        (
            gfem.LineCurrent("i", start=(0, 0, 0), end=(1e-6, 0, 0), current=1.0),
            r"ElectricDipole\(position=\(x, y\)\).*p'_z = I/\(i omega\)",
        ),
        (
            gfem.SurfaceCurrent(
                "s",
                corner=(0, 0, 0),
                sides=((1e-6, 0, 0), (0, 1e-6, 0)),
                density=(1, 0, 0),
            ),
            r"I/\(i omega\)",
        ),
        (
            _bare(gfem.PolarizationSource),
            (
                r"2D model.*drives a 3D nonlinear solve; on a 2D model solve a "
                r"slab model one element thick"
            ),
        ),
    ],
)
def test_the_sources_a_2d_model_does_not_take_are_refused(source, gist):
    with pytest.raises(NotImplementedError, match=gist):
        gfem.Driven(F, sources=source, polarization="Ez")


def test_tabulate_is_refused_on_a_2d_model(mesh):
    field = gfem.IncidentField("f", lambda points, _frequency: points)
    with pytest.raises(
        NotImplementedError,
        match=r"IncidentField.tabulate.*not available on a 2D mesh.*"
        r"solve the IncidentField it was tabulated from",
    ):
        field.tabulate(_model(mesh), F)


def test_symmetry_planes_are_refused(mesh):
    # a symmetry plane needs a mesh on one side and no absorbing line on it, so
    # the disk's square cannot carry one; the rule reads the model's planes only
    model = SimpleNamespace(
        background=_model(mesh).background,
        symmetry_planes=(object(),),
        boundaries=[gfem.Absorbing("outer")],
    )
    with pytest.raises(
        NotImplementedError, match=r"symmetry planes.*Solve the whole model"
    ):
        check_incident_model_2d(model, [_wave("TM")])


def test_source_fields_false_is_refused():
    with pytest.raises(
        NotImplementedError,
        match=r"source_fields=False\) is not available on a 2D model.*"
        r"Leave source_fields=True",
    ):
        gfem.Driven(F, sources=_wave("TM"), polarization="Ez", source_fields=False)


def test_the_adaptive_sweep_takes_no_source():
    with pytest.raises(
        NotImplementedError,
        match=r"adaptive sweep takes no source on a 2D model.*sweep='uniform'",
    ):
        gfem.Driven(
            [F, 1.1 * F], sweep="adaptive", sources=_wave("TM"), polarization="Ez"
        )


def test_a_scatterer_on_an_absorbing_line_is_refused(mesh):
    # the air region touches the outer lines: made a scatterer by a background
    # of another medium
    model = _model(mesh, background=gfem.Material(eps_r=2.0))
    with pytest.raises(
        ValueError, match=r"absorbing line 'outer'.*of its peak in the physical region"
    ):
        _solve(model, "Ez", _wave("TM"))


def test_a_model_with_no_ports_and_no_sources_is_refused(mesh):
    with pytest.raises(
        ValueError, match=r"no ports and the problem no sources.*Driven\(sources=...\)"
    ):
        gfem.solve(_model(mesh), gfem.Driven(F, polarization="Ez"), options=OPTIONS)
