r"""Gradients of free-space outputs against finite differences.

The cases are the layer's TEM line of `pml_cases` (PEC y walls, PMC x
walls, a wave port at :math:`z = 0`, a PEC-backed layer at the far end) with
a lossy design slab in its air and a point dipole between the port and the
slab, at order 2. Each gradient matches a fourth-order central difference to
:math:`10^{-6}` relative (`finite_differences`):

- the Purcell factor by the slab's permittivity, for a real moment (the
  dipole's own solution is its adjoint: no adjoint solve) and for a circular
  one (one adjoint column);
- the beta factor :math:`|b|^2 / P` of the wave port, through the dipole's
  port wave;
- the emitted power by a `boundary_morph` of the slab's face, whose
  extension moves the dipole's element (the point load's transport term);
- the emitted power on an adaptive sweep, by the slab's permittivity, at a
  sample (the frozen basis's gradient is the full solve's there), for a
  real and a circular moment;
- the cross sections of a lossy cube under plane waves and under a
  Gaussian beam, and the corrected power flow of its total field, by the
  cube's permittivity. Both read background elements, the load and the
  incident interpolant only, so the design reaches them through the solved
  field alone, which a frozen-field check asserts;
- the kept field of a Gaussian beam by the node coordinates of a cube's
  faces, and the same of an `IncidentField` copy of a plane wave, equal to
  the plane wave's (the incident function's gradient is differenced);
- the scattered field of an incident column by a design that touches the
  truncation (a slab reaching the PML or an `Absorbing` face; the background
  operator reads no design, so the load is the same at every design), by
  its permittivity and by a Lorentz law's parameters, and by the nodes of
  the design on the `Absorbing` face (whose admittance reads the design's
  material, so the load's node term moves on those faces);
- the scattered field and the port wave of an incident column by a design
  that holds a wave port's face (the port's modes follow it, so the load
  does, and the port's condition and wave read the scattered field).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pml_cases as pc
import pytest
from finite_differences import assert_gradient_matches, unit_directions

import gfem
from gfem._engine.probe import locate
from gfem._engine.system_operator import SystemOperator
from gfem._probe import layout
from gfem.shape import boundary_morph

pytestmark = pytest.mark.verification

OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
#: The slab's permittivity and loss: its loss makes the emitted power depend
#: on it through the absorbed share as well.
EPS_SLAB = 2.25 * (1 - 0.05j)
#: Steps: the slab's permittivity, and node displacements in m.
EPS_STEP = 1e-2
NODE_STEP = 1e-9
#: Along the line's E (y), between the port and the slab, off the grid's faces.
POSITION = np.array([0.07, 0.13, 0.44]) * 1e-6
REAL = gfem.ElectricDipole("d", position=POSITION, moment=(0.0, 1e-28, 0.3e-28))
CIRCULAR = gfem.ElectricDipole(
    "d", position=POSITION, moment=np.array([0.0, 1.0, 1j]) * 1e-28 / np.sqrt(2)
)
#: Magnetic moments (A m^2): real with a z part, and circular.
M = 1e-20
MAGNETIC_REAL = gfem.MagneticDipole("d", position=POSITION, moment=(M, 0.0, 0.3 * M))
MAGNETIC_CIRCULAR = gfem.MagneticDipole(
    "d", position=POSITION, moment=np.array([1.0, 0.0, 1j]) * M / np.sqrt(2)
)


@pytest.fixture(scope="module")
def line(tmp_path_factory):
    mesh = gfem.Mesh.from_gmsh(
        pc.slab_line(tmp_path_factory.mktemp("dipole") / "line.msh")
    )
    air = gfem.Material()
    n = len(mesh.elements("slab"))
    return gfem.Model(
        mesh,
        materials={
            "air": air,
            "pml": air,
            "slab": gfem.MaterialField(eps_r=np.full(n, EPS_SLAB)),
        },
        boundaries=[gfem.PEC("pec")],
        ports=[gfem.WavePort("p1", "port")],
        pml=gfem.PML("pml"),
    )


def _with_slab(model, eps):
    return model.with_material("slab", gfem.MaterialField(eps_r=eps))


def _power(model, dipole, frequency=pc.F0, **kwargs):
    problem = gfem.Driven(frequency, excite=(), sources=dipole, **kwargs)
    return gfem.solve(model, problem, options=OPTIONS).emitted_power["d"]


@pytest.fixture
def adjoint_columns(monkeypatch):
    """The columns of every adjoint solve, as they run."""
    seen = []
    solve = SystemOperator.solve_adjoint

    def counted(self, n, omega, load):
        seen.append(load.shape[1] if np.ndim(load) == 2 else 1)
        return solve(self, n, omega, load)

    monkeypatch.setattr(SystemOperator, "solve_adjoint", counted)
    return seen


def _purcell(model, dipole):
    problem = gfem.Driven(pc.F0, excite=(), sources=dipole)
    result = gfem.solve(model, problem, options=OPTIONS)
    return gfem.purcell_factor(result, "d", model=model)[0]


@pytest.mark.parametrize(
    ("dipole", "solves"), [(REAL, 0), (CIRCULAR, 1)], ids=["real", "circular"]
)
def test_the_purcell_factor_by_the_slab_permittivity(
    line, adjoint_columns, dipole, solves
):
    eps = jnp.asarray(line.materials["slab"].eps_r)
    grad = jax.grad(lambda e: _purcell(_with_slab(line, e), dipole))(eps)
    # the real moment's adjoint is its own solution: no adjoint solve
    assert len(adjoint_columns) == solves
    directions = unit_directions(np.random.default_rng(0), eps.shape, 2)
    assert_gradient_matches(
        lambda e: _purcell(_with_slab(line, e), dipole),
        eps,
        directions,
        step=EPS_STEP,
        grad=grad,
    )


def test_the_beta_factor_by_the_slab_permittivity(line):
    def beta(eps):
        problem = gfem.Driven(pc.F0, excite=(), sources=REAL)
        result = gfem.solve(_with_slab(line, eps), problem, options=OPTIONS)
        wave = result.port_wave("p1", "d")[0]
        return jnp.abs(wave) ** 2 / result.emitted_power["d"][0]

    eps = jnp.asarray(line.materials["slab"].eps_r)
    directions = unit_directions(np.random.default_rng(1), eps.shape, 2)
    assert_gradient_matches(beta, eps, directions, step=EPS_STEP)


def test_emitted_power_by_a_morph_that_moves_the_dipole_element(line):
    morph = boundary_morph(line, "front", grows="slab")
    t = jnp.zeros(morph.n_params)
    moved = np.asarray(morph(t + 1e-8).nodes) - np.asarray(line.mesh.nodes)
    # the dipole's element moves
    located = locate(line.mesh, layout(_power_field(line)), POSITION[None, :])
    tet = line.mesh.tetrahedra[located.tetrahedra[0]]
    assert np.abs(moved[tet]).max() > 0
    directions = unit_directions(np.random.default_rng(2), t.shape, 2)
    assert_gradient_matches(
        lambda t: _power(line.replace(mesh=morph(t)), REAL)[0],
        t,
        directions,
        step=NODE_STEP,
    )


@pytest.mark.parametrize(
    "dipole", [MAGNETIC_REAL, MAGNETIC_CIRCULAR], ids=["real", "circular"]
)
def test_magnetic_emitted_power_by_a_morph_that_moves_the_dipole_element(line, dipole):
    # NODE_STEP: the fourth-order difference's truncation error scales as
    # (h/L)^4 with L ~ 0.13 um the element size, so 1e-9 m gives ~1e-9
    # relative (4e-9 m would be ~3e-7, near the gate), and the round-off of
    # the factorizations stays near 1e-11 relative, both under the 1e-6 gate
    morph = boundary_morph(line, "front", grows="slab")
    t = jnp.zeros(morph.n_params)
    directions = unit_directions(np.random.default_rng(2), t.shape, 2)
    assert_gradient_matches(
        lambda t: _power(line.replace(mesh=morph(t)), dipole)[0],
        t,
        directions,
        step=NODE_STEP,
    )


def _power_field(model):
    problem = gfem.Driven(pc.F0, excite=(), sources=REAL, keep_fields=True)
    return gfem.solve(model, problem, options=OPTIONS).e_field(pc.F0)


#: An adaptive band around F0 and its frozen samples.
BAND = tuple(np.linspace(0.9, 1.1, 5) * pc.F0)
SAMPLES = (BAND[0], BAND[2], BAND[4])


@pytest.mark.parametrize("dipole", [REAL, CIRCULAR], ids=["real", "circular"])
def test_emitted_power_on_an_adaptive_sweep(line, dipole):
    # at a sample the full solution and its adjoint lie in the frozen basis
    # (a circular moment's adjoint load is solved at every sample), so the
    # gradient is the full solve's; between samples it follows the reduced
    # model's error, as S's does
    def power(eps):
        problem = gfem.Driven(
            BAND, excite=(), sources=dipole, sweep="adaptive", samples=SAMPLES
        )
        result = gfem.solve(_with_slab(line, eps), problem, options=OPTIONS)
        return result.emitted_power["d"][2]

    eps = jnp.asarray(line.materials["slab"].eps_r)
    directions = unit_directions(np.random.default_rng(3), eps.shape, 2)
    assert_gradient_matches(power, eps, directions, step=EPS_STEP)


def test_emitted_power_on_an_adaptive_sweep_by_a_morph(line):
    morph = boundary_morph(line, "front", grows="slab")

    def power(t):
        problem = gfem.Driven(
            BAND, excite=(), sources=REAL, sweep="adaptive", samples=SAMPLES
        )
        result = gfem.solve(line.replace(mesh=morph(t)), problem, options=OPTIONS)
        return result.emitted_power["d"][2]

    t = jnp.zeros(morph.n_params)
    directions = unit_directions(np.random.default_rng(4), t.shape, 2)
    assert_gradient_matches(power, t, directions, step=NODE_STEP)


@pytest.mark.parametrize(
    "dipole", [MAGNETIC_REAL, MAGNETIC_CIRCULAR], ids=["real", "circular"]
)
def test_magnetic_emitted_power_on_an_adaptive_sweep_by_a_morph(line, dipole):
    morph = boundary_morph(line, "front", grows="slab")

    def power(t):
        problem = gfem.Driven(
            BAND, excite=(), sources=dipole, sweep="adaptive", samples=SAMPLES
        )
        result = gfem.solve(line.replace(mesh=morph(t)), problem, options=OPTIONS)
        return result.emitted_power["d"][2]

    t = jnp.zeros(morph.n_params)
    directions = unit_directions(np.random.default_rng(4), t.shape, 2)
    assert_gradient_matches(power, t, directions, step=NODE_STEP)


# --- cross sections and the corrected power flow -------------------------------

AIR = gfem.Material()
F = pc.F0 / 2
TE = gfem.PlaneWave("te", theta=0.4, phi=0.3, polarization="TE")
TM = gfem.PlaneWave("tm", theta=0.4, phi=0.3, polarization="TM")
#: The cube's permittivity: the design is its real part.
EPS, LOSS = 3.0, 0.6j


def _volume(c):
    if ((c > 0.25) & (c < 0.75)).all():
        return "scat"
    return "air" if ((c > 0) & (c < 1)).all() else "pml"


@pytest.fixture(scope="module")
def cube(tmp_path_factory):
    path = pc.box(
        tmp_path_factory.mktemp("xsec") / "box.msh",
        ("-x", "+x", "-y", "+y", "-z", "+z"),
        cells=4,
        volume=_volume,
    )
    mesh = gfem.Mesh.from_gmsh(path)
    n = len(mesh.elements("scat"))
    return gfem.Model(
        mesh,
        materials={
            "air": AIR,
            "pml": AIR,
            "scat": gfem.MaterialField(eps_r=np.full(n, EPS - LOSS)),
        },
        pml=gfem.PML("pml"),
        background=AIR,
    )


def _design(model, eps):
    return model.with_material("scat", gfem.MaterialField(eps_r=eps - LOSS))


def _solve(model, eps):
    moved = _design(model, eps)
    problem = gfem.Driven(F, sources=(TE, TM), keep_fields=True)
    return moved, gfem.solve(moved, problem, options=OPTIONS)


def _cross_sections(model, result):
    te = gfem.cross_sections(result, "te", model=model)
    tm = gfem.cross_sections(result, "tm", model=model)
    scale = 1e12  # m² to um²
    return scale * (te.scattering[0] + 0.7 * te.absorption[0] + 0.4 * tm.extinction[0])


def _start(model):
    return jnp.full(len(model.mesh.elements("scat")), EPS)


def test_cross_sections_by_the_scatterer_permittivity(cube):
    model = cube

    def objective(eps):
        return _cross_sections(*_solve(model, eps))

    eps = _start(model)
    directions = unit_directions(np.random.default_rng(5), eps.shape, 2)
    assert_gradient_matches(objective, eps, directions, step=1e-2)


def test_cross_sections_read_no_scatterer_material(cube):
    model = cube
    _, result = _solve(model, _start(model))
    frozen = jax.lax.stop_gradient(result)

    def objective(eps):
        return _cross_sections(_design(model, eps), frozen)

    gradient = jax.grad(objective)(_start(model))
    assert np.all(np.asarray(gradient) == 0)


#: A beam focused on the cube, tighter than the box.
BEAM = gfem.GaussianBeam(
    "beam",
    waist=0.8e-6,
    focus=(0.5e-6, 0.5e-6, 0.5e-6),
    theta=0.4,
    phi=0.3,
    polarization="RCP",
)


def test_a_cross_section_under_a_gaussian_beam_by_the_scatterer_permittivity(cube):
    model = cube

    def objective(eps):
        moved = _design(model, eps)
        problem = gfem.Driven(F, sources=BEAM, keep_fields=True)
        result = gfem.solve(moved, problem, options=OPTIONS)
        xs = gfem.cross_sections(result, "beam", model=moved)
        return 1e12 * (xs.extinction[0] + 0.5 * xs.absorption[0])

    eps = _start(model)
    directions = unit_directions(np.random.default_rng(8), eps.shape, 2)
    assert_gradient_matches(objective, eps, directions, step=1e-2)


def test_corrected_power_flow_by_the_absorber_permittivity(cube):
    model = cube

    def objective(eps):
        moved, result = _solve(model, eps)
        total = result.e_field(F, "tm")
        return -1e15 * gfem.power_flow(total, "scat", model=moved)

    eps = _start(model)
    directions = unit_directions(np.random.default_rng(7), eps.shape, 2)
    assert_gradient_matches(objective, eps, directions, step=1e-2)


# --- incident columns: node coordinates of a scatterer's face ----------------------


def _cube_face(c):
    """The cube's faces, interface to the air around it."""
    on = np.isclose(np.abs(c - 0.5), 0.25, atol=1e-9)
    inside = (np.abs(c - 0.5) < 0.25 + 1e-9).all()
    return "face" if on.sum() == 1 and inside else ""


@pytest.fixture(scope="module")
def fine_cube(tmp_path_factory):
    """`cube` on a finer grid: two cells between its faces and the layer.

    One cell there would put every element at a face on the truncation, and
    `boundary_morph` holds those, so no node of the face would move.
    """
    path = pc.box(
        tmp_path_factory.mktemp("fine") / "box.msh",
        ALL_SIDES,
        thickness=0.25,
        cells=8,
        volume=_volume,
        surface=_cube_face,
    )
    mesh = gfem.Mesh.from_gmsh(path)
    n = len(mesh.elements("scat"))
    return gfem.Model(
        mesh,
        materials={
            "air": AIR,
            "pml": AIR,
            "scat": gfem.MaterialField(eps_r=np.full(n, EPS - LOSS)),
        },
        pml=gfem.PML("pml"),
        background=AIR,
    )


def _wave_like_te(points, frequency):
    """``TE`` as an incident-field function (the polarization of theta, phi)."""
    k = 2 * np.pi * frequency / pc.C0
    k_hat = np.array(
        [np.sin(0.4) * np.cos(0.3), np.sin(0.4) * np.sin(0.3), np.cos(0.4)]
    )
    e = np.array([-np.sin(0.3), np.cos(0.3), 0.0])
    return np.exp(-1j * k * points @ k_hat)[:, None] * e


def _kept_power(model, source, t, morph):
    """The mean squared coefficient of the total field on the moved mesh."""
    problem = gfem.Driven(F, sources=source, keep_fields=True)
    result = gfem.solve(model.replace(mesh=morph(t)), problem, options=OPTIONS)
    coefficients = result.e_field(F, source.name).coefficients
    return jnp.sum(jnp.abs(coefficients) ** 2) / coefficients.shape[0]


def _node_gradient(model, source, seed):
    morph = boundary_morph(model, "face", grows="scat")
    t = jnp.zeros(morph.n_params)
    directions = unit_directions(np.random.default_rng(seed), t.shape, 2)

    def objective(t):
        return _kept_power(model, source, t, morph)

    return objective, t, directions


# Gates as for the dipole's morph above: fourth-order differences at
# NODE_STEP (1e-9 m, 1e-3 of a cell): truncation (h/cell)^4 ~ 1e-12 and
# round-off 1e-15 relative over h/cell ~ 1e-13 for a mean of squares O(1).
def test_node_gradient_of_a_gaussian_beam_field(fine_cube):
    beam = gfem.GaussianBeam(
        "beam",
        waist=0.8e-6,
        focus=(0.5e-6, 0.5e-6, 0.5e-6),
        theta=0.4,
        phi=0.3,
        polarization="TE",
    )
    objective, t, directions = _node_gradient(fine_cube, beam, 11)
    assert_gradient_matches(objective, t, directions, step=NODE_STEP)


def test_node_gradient_of_an_incident_field_is_the_plane_wave_s(fine_cube):
    te = gfem.PlaneWave("w", theta=0.4, phi=0.3, polarization="TE")
    field = gfem.IncidentField("w", _wave_like_te)
    objective, t, _ = _node_gradient(fine_cube, te, 12)
    other, _, _ = _node_gradient(fine_cube, field, 12)
    plane = np.asarray(jax.grad(objective)(t))
    differenced = np.asarray(jax.grad(other)(t))
    assert np.abs(plane).max() > 0
    # the two solves factor the same matrix with the same right-hand side up
    # to the difference quotient's error: FD4 at 1e-3/k_max has truncation
    # (1e-3)^4/30 ~ 3e-14 and round-off 1e-16/1e-3 ~ 1e-13 relative to the
    # field; both solves add ~1e-12 of factorization noise. 1e-8 sits four
    # orders above.
    assert np.abs(plane - differenced).max() <= 1e-8 * np.abs(plane).max()


# --- incident columns: designs at the truncation and at a port face ---------------

ALL_SIDES = ("-x", "+x", "-y", "+y", "-z", "+z")
#: Scattered-field probe points (um to m), off the grid's faces and nodes.
POINTS_TRUNCATION = np.array([[0.8, 0.45, 0.5], [0.9, 0.55, 0.45], [0.6, 0.5, 0.55]])
POINTS_LEAD = np.array([[0.07, 0.13, 0.35], [0.12, 0.08, 0.7], [0.05, 0.11, 1.2]])


def _gaussian_wave(width, centre, axis, polar):
    """A wave along ``axis`` polarized along ``polar`` under a Gaussian envelope.

    ``centre`` is in um, ``None`` along an axis the envelope does not depend
    on (so the wave is exact on the PEC and PMC walls of the line, where E
    is along y, normal to the PEC y walls).
    """

    def field(points, frequency):
        k = 2 * np.pi * frequency / 299792458.0
        r2 = sum(
            (points[:, i] / 1e-6 - c) ** 2
            for i, c in enumerate(centre)
            if c is not None
        )
        e = np.exp(-1j * k * points[:, axis] - r2 / width**2)
        return np.stack([e if i == polar else 0 * e for i in range(3)], axis=1)

    return field


def _slab_to_truncation(c):
    inside = ((c > 0) & (c < 1)).all()
    if not inside:
        return "pml"
    return "slab" if c[0] > 0.75 else "air"


def _absorbing_face(c):
    on = abs(c[0] - 1) < 1e-9 and ((c[1:] > 0) & (c[1:] < 1)).all()
    return "abs" if on else ""


@pytest.fixture(scope="module", params=["pml", "absorbing"])
def truncated(request, tmp_path_factory):
    """A unit cube whose slab at x > 0.75 touches the PML or an Absorbing face."""
    tmp = tmp_path_factory.mktemp(request.param)
    if request.param == "pml":
        path = pc.box(tmp / "t.msh", ALL_SIDES, cells=4, volume=_slab_to_truncation)
        boundaries = []
    else:
        path = pc.box(
            tmp / "t.msh",
            ALL_SIDES[:1] + ALL_SIDES[2:],
            cells=4,
            volume=_slab_to_truncation,
            surface=_absorbing_face,
        )
        boundaries = [gfem.Absorbing("abs")]
    mesh = gfem.Mesh.from_gmsh(path)
    n = len(mesh.elements("slab"))
    return gfem.Model(
        mesh,
        materials={
            "air": AIR,
            "pml": AIR,
            "slab": gfem.MaterialField(eps_r=np.full(n, 2.0 - 0.2j)),
        },
        boundaries=boundaries,
        pml=gfem.PML("pml"),
        background=AIR,
    )


def _scattered_at(model, problem, points):
    result = gfem.solve(model, problem, options=OPTIONS)
    field = result.e_field(pc.F0, part="scattered")
    return jnp.sum(jnp.abs(field.at(points * 1e-6)) ** 2)


# The load reads no design, so the gradient is the plain kernel on the total
# field. The error is flat in the step at 1.5e-9 or below up to h = 0.1, so
# the fourth-order truncation at h = 3e-2 is at most 1.5e-9 (0.3)^4 = 1e-11;
# round-off 1.5 delta/h with delta = 1e-15 relative of the objective, over
# a directional derivative that can sit a few times below |grad|, is
# below 1e-9. The sum is far under the 1e-6 gate. A load that read the
# design would show at the gate, since the contact bound it follows is 1e-3.
TRUNCATION_STEP = 3e-2


def test_a_scattered_field_by_a_design_touching_the_truncation(truncated):
    model = truncated
    problem = gfem.Driven(
        pc.F0,
        sources=gfem.IncidentField("g", _gaussian_wave(0.3, (0.1, 0.5, 0.5), 0, 2)),
        keep_fields=True,
    )

    def objective(eps):
        moved = model.with_material("slab", gfem.MaterialField(eps_r=eps - 0.2j))
        return _scattered_at(moved, problem, POINTS_TRUNCATION)

    eps = jnp.full(len(model.mesh.elements("slab")), 2.0)
    directions = unit_directions(np.random.default_rng(11), eps.shape, 2)
    assert_gradient_matches(objective, eps, directions, step=TRUNCATION_STEP)


def test_a_scattered_field_by_a_law_touching_the_truncation(truncated):
    model = truncated
    problem = gfem.Driven(
        pc.F0,
        sources=gfem.IncidentField("g", _gaussian_wave(0.3, (0.1, 0.5, 0.5), 0, 2)),
        keep_fields=True,
    )

    def objective(p):
        law = gfem.PermittivityLaw(
            eps_inf=p[0],
            terms=[
                gfem.Lorentz(
                    delta_eps=p[1], resonance_frequency=2.0 * pc.F0, damping=0.2 * pc.F0
                )
            ],
        )
        moved = model.with_material("slab", gfem.Material(eps_r=law))
        return _scattered_at(moved, problem, POINTS_TRUNCATION)

    # the law's two leaves; the load reads neither, the step is a tenth of the
    # parameters' scale: truncation h^4 J^(5)/30 and round-off as above, both
    # under 1e-9 (the law's smooth parameter dependence has no short scale)
    p = jnp.array([2.0, 1.0])
    directions = [np.array([1.0, 0.0]), np.array([0.6, 0.8])]
    assert_gradient_matches(objective, p, directions, step=1e-2)


# The slab's nodes on the Absorbing face away from the layer: moving them
# reshapes faces whose admittance reads the slab's material, which differs
# from the background's there, so the load's operator difference moves on
# those faces too; without that face term the gradient is 3.4 and 6.0 % off
# on these directions. Measured with it, the error of the fourth-order
# difference is 2.0e-8 / 3.5e-9 / 6.2e-9 (normal and tangential motion) and
# 9.0e-9 / 1.7e-8 / 1.9e-8 (tangential only) at h = 4 / 1 / 0.25 nm: flat in
# the step, so the h^4 truncation (cells of 0.25 um, (h/L)^4 ~ 3e-13 at 1 nm)
# is not seen, and a round-off of 1.5 delta / (h f'/f) stays below 2e-8 at
# 1 nm for the solve's relative noise delta ~ 1e-12. Factor noise ten times
# larger on another platform still leaves 2e-7, five times under the gate.
@pytest.mark.parametrize("truncated", ["absorbing"], indirect=True)
def test_a_scattered_field_by_the_nodes_of_a_design_on_an_absorbing_face(truncated):
    model = truncated
    problem = gfem.Driven(
        pc.F0,
        sources=gfem.IncidentField("g", _gaussian_wave(0.3, (0.1, 0.5, 0.5), 0, 2)),
        keep_fields=True,
    )
    mesh = model.mesh
    nodes = np.asarray(mesh.nodes)
    unit = nodes / 1e-6
    inner = ((unit[:, 1:] > 0.1) & (unit[:, 1:] < 0.9)).all(axis=1)
    face = (np.abs(unit[:, 0] - 1) < 1e-9) & inner
    assert face.sum() == 9

    def objective(x):
        moved = model.replace(mesh=mesh.with_nodes(x))
        result = gfem.solve(moved, problem, options=OPTIONS)
        u = result.e_field(pc.F0, "g", part="scattered").coefficients
        return jnp.sum(jnp.abs(u) ** 2) / u.shape[0]

    rng = np.random.default_rng(13)
    directions = []
    for tangential in (False, True):
        d = np.zeros(nodes.shape)
        d[face] = rng.standard_normal((int(face.sum()), 3))
        if tangential:
            d[:, 0] = 0
        directions.append(d / np.linalg.norm(d))
    assert_gradient_matches(objective, jnp.asarray(nodes), directions, step=NODE_STEP)


# --- a design at a wave port's face -----------------------------------------------

LEAD = 0.2


@pytest.fixture(scope="module")
def lead_line(tmp_path_factory):
    """The TEM line whose region "lead" (z < 0.2 um) holds the port's face."""
    mesh = gfem.Mesh.from_gmsh(
        pc.slab_line(tmp_path_factory.mktemp("lead") / "lead.msh", lead=LEAD)
    )
    nl = len(mesh.elements("lead"))
    ns = len(mesh.elements("slab"))
    return gfem.Model(
        mesh,
        materials={
            "air": AIR,
            "pml": AIR,
            "lead": gfem.MaterialField(eps_r=np.full(nl, 1.5 - 0.05j)),
            "slab": gfem.MaterialField(eps_r=np.full(ns, EPS_SLAB)),
        },
        boundaries=[gfem.PEC("pec")],
        ports=[gfem.WavePort("p1", "port")],
        pml=gfem.PML("pml"),
        background=AIR,
    )


def _port_objective(model, kind):
    # E along y: exact on the PEC y walls and the PMC x walls. Waist 0.34 um at
    # z = 0.9 um leaves a contact of 9.1e-4 on the port's face, inside the
    # accepted 1e-3.
    source = gfem.IncidentField("g", _gaussian_wave(0.34, (None, None, 0.9), 2, 1))
    problem = gfem.Driven(pc.F0, excite=(), sources=source, keep_fields=True)

    def objective(eps):
        moved = model.with_material("lead", gfem.MaterialField(eps_r=eps - 0.05j))
        result = gfem.solve(moved, problem, options=OPTIONS)
        if kind == "port_wave":
            return jnp.abs(result.port_wave("p1", "g")[0]) ** 2
        field = result.e_field(pc.F0, "g", part="scattered")
        return jnp.sum(jnp.abs(field.at(POINTS_LEAD * 1e-6)) ** 2)

    return objective


# The gradient matches the difference to at most 4.3e-9 flat in the step
# (round-off 1.5 delta/h = 1.5e-13 at h = 1e-2 over a derivative a few times
# below |grad|, and truncation h^4 J^(5)/30 under 1e-10 on this smooth
# objective), while the gradient of a port that read the total field is off
# by 10 c to 40 c = 6e-3 and more at the contact c = 9.1e-4, over 1e3 times
# the gate.
@pytest.mark.parametrize("kind", ["scattered_field", "port_wave"])
def test_an_incident_column_by_a_design_at_a_wave_port_face(lead_line, kind):
    model = lead_line
    eps = jnp.full(len(model.mesh.elements("lead")), 1.5)
    directions = unit_directions(np.random.default_rng(7), eps.shape, 2)
    assert_gradient_matches(
        _port_objective(model, kind), eps, directions, step=EPS_STEP
    )


# --- a layered background: stack-plane nodes slide ---------------------------------

_UM = 1e-6
_SUBSTRATE = gfem.Material(eps_r=2.25)
_FILM = gfem.Material(eps_r=4.0)
_PLANES = (0.25 * _UM, 0.5 * _UM)


def _film_layer(z):
    return "sub" if z < 0.25 else "film" if z < 0.5 else "air"


def _film_volume(c):
    """A particle on the film, the film on a substrate, a layer around."""
    if 0.25 < c[0] < 0.75 and 0.25 < c[1] < 0.75 and 0.5 < c[2] < 0.75:
        return "particle"
    inside = bool(((c > 0) & (c < 1)).all())
    return _film_layer(c[2]) if inside else f"pml_{_film_layer(c[2])}"


def _film_walls(c):
    on_particle = 0.25 < c[1] < 0.75 and 0.5 < c[2] < 0.75
    if on_particle and (abs(c[0] - 0.25) < 1e-9 or abs(c[0] - 0.75) < 1e-9):
        return "walls"
    return ""


@pytest.fixture(scope="module")
def particle_on_film(tmp_path_factory):
    path = pc.box(
        tmp_path_factory.mktemp("film") / "film.msh",
        ("-x", "+x", "-y", "+y", "-z", "+z"),
        thickness=0.25,
        cells=8,
        volume=_film_volume,
        surface=_film_walls,
    )
    air = gfem.Material()
    materials = {
        "sub": _SUBSTRATE,
        "film": _FILM,
        "air": air,
        "pml_sub": _SUBSTRATE,
        "pml_film": _FILM,
        "pml_air": air,
        "particle": gfem.Material(eps_r=6.0, tan_delta=0.05),
    }
    return gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials=materials,
        pml=gfem.PML(["pml_sub", "pml_film", "pml_air"]),
        background=gfem.Background([_SUBSTRATE, _FILM, air], interfaces=_PLANES),
    )


# Measured against this step: the gradient matches the fourth-order difference
# to 9e-11 and 1e-11 along the two directions (2e-8 and 5e-9 at 4 nm, where the
# h^4 truncation shows), under the 1e-6 gate by 1e4. Without the stack-plane
# slide the forward refuses the first moved mesh.
def test_the_extinction_of_a_particle_on_a_film_by_the_node_coordinates(
    particle_on_film,
):
    model = particle_on_film
    morph = boundary_morph(model, "walls", grows="particle")
    wave = gfem.PlaneWave("w", theta=np.pi - 0.5, phi=0.0, polarization="TE")

    def objective(t):
        moved = model.replace(mesh=morph(t))
        result = gfem.solve(
            moved, gfem.Driven(pc.F0, sources=wave, keep_fields=True), options=OPTIONS
        )
        return 1e12 * gfem.cross_sections(result, "w", model=moved).extinction[0]

    t = jnp.zeros(morph.n_params)
    directions = unit_directions(np.random.default_rng(11), t.shape, 2)
    assert_gradient_matches(objective, t, directions, step=NODE_STEP)
