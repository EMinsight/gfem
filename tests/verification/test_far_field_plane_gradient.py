r"""The far field's gradient by the heights of a background stack's planes, solved.

The setups of `test_stack_plane_gradient`: the mesh nodes move with a 1D hat
equal to 1 on the moving plane and the stack is rebuilt from the same parameter
:math:`t`; both are moved together in the fourth-order differences
(`finite_differences`), solved direct, each evaluation as if alone. The
objective is :math:`\mathrm{Re}\,F`, :math:`\mathrm{Im}\,F` and :math:`|F|^2`
of `gfem.far_field`:

- a dipole over the film on glass by the film-top plane, in both half-spaces;
- the same stack on a PEC ground plane, by the ground's height;
- a plane wave over the film, the scattered field of a particle on it: the
  field's incident part carries the plane too.

Error budget (``STEP``, ``DELTA``): the step is :math:`10^{-3}` of the film's
thickness, so the fourth-order truncation is about :math:`(k h)^4/30 \approx
10^{-13}` relative (:math:`k h = 2.4\times10^{-3}`); the round-off of a
difference is :math:`1.5\,\delta\,|J|/h` with the solves' relative spread
:math:`\delta = 8.4\times10^{-13}` of `test_stack_plane_gradient`. Both sit far
below the :math:`10^{-6}` gate; the measured errors are in each test.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pml_cases as pc
import pytest
from finite_differences import RTOL, _alone

import gfem

UM = 1e-6
SUB, FILM, AIR = gfem.Material(eps_r=2.25), gfem.Material(eps_r=4.0), gfem.Material()
PARTICLE = gfem.Material(eps_r=6.0)
#: The substrate/film and film/air planes, m.
Z0, Z1 = 0.25 * UM, 0.5 * UM
#: :math:`10^{-3}` of the film's thickness.
STEP = 1e-3 * (Z1 - Z0)
F = pc.F0
#: From the top, off every axis.
THETA, PHI = np.pi - 0.5, 0.3
#: In the air above the particle, one element clear of the layer, off the grid.
ABOVE = np.array([0.41, 0.57, 0.86]) * UM
ALL = ("-x", "+x", "-y", "+y", "-z", "+z")
MATERIALS = {
    "sub": SUB,
    "film": FILM,
    "air": AIR,
    "pml_sub": SUB,
    "pml_film": FILM,
    "pml_air": AIR,
    "particle": PARTICLE,
}


def _layer(z):
    return "sub" if z < 0.25 else "film" if z < 0.5 else "air"


def _volume(c):
    if 0.25 < c[0] < 0.75 and 0.25 < c[1] < 0.75 and 0.5 < c[2] < 0.75:
        return "particle"
    return _layer(c[2]) if ((c > 0) & (c < 1)).all() else f"pml_{_layer(c[2])}"


def _grounded_volume(c):
    if 0.25 < c[0] < 0.75 and 0.25 < c[1] < 0.75 and 0.5 < c[2] < 0.75:
        return "particle"
    inside = ((c[:2] > 0) & (c[:2] < 1)).all() and c[2] < 1
    return _layer(c[2]) if inside else f"pml_{_layer(c[2])}"


def _bottom(c):
    return "ground" if abs(c[2]) < 1e-9 else ""


def _stack(t, *, ground=None):
    """The stack with its film-top plane, or its ground, moved by ``t``."""
    if ground is None:
        return gfem.Background([SUB, FILM, AIR], interfaces=[Z0, Z1 + t])
    return gfem.Background([SUB, FILM, AIR], interfaces=[Z0, Z1], ground=ground + t)


def _hat(z):
    """1 on the film-top plane and the particle, 0 at the film bottom and z = 1 um."""
    up = np.clip((z - 0.25) / 0.25, 0, 1) * np.clip((1.0 - z) / 0.25, 0, 1)
    return np.where((z >= 0.5) & (z <= 0.75), 1.0, up)


def _ground_hat(z):
    """1 on the ground plane, 0 at the substrate's top."""
    return np.clip(1.0 - z / 0.25, 0, 1)


class Case:
    """A model, its node map's velocity, and the stack moved with it."""

    def __init__(self, mesh, model, hat, stack):
        self.mesh, self.model, self.stack = mesh, model, stack
        self.x0 = jnp.asarray(mesh.imported_nodes)
        velocity = np.zeros(self.x0.shape)
        velocity[:, 2] = hat(np.asarray(mesh.imported_nodes)[:, 2] / UM)
        self.velocity = jnp.asarray(velocity)

    def moved(self, t):
        """The model with the nodes and the stack moved by ``t``."""
        return self.model.replace(
            mesh=self.mesh.with_nodes(self.x0 + t * self.velocity),
            background=self.stack(t),
        )


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    path = pc.box(
        tmp_path_factory.mktemp("film") / "film.msh",
        ALL,
        thickness=0.25,
        cells=8,
        volume=_volume,
    )
    mesh = gfem.Mesh.from_gmsh(path)
    model = gfem.Model(
        mesh,
        materials=MATERIALS,
        pml=gfem.PML(("pml_sub", "pml_film", "pml_air")),
        background=_stack(0.0),
    )
    return Case(mesh, model, _hat, _stack)


@pytest.fixture(scope="module")
def grounded(tmp_path_factory):
    path = pc.box(
        tmp_path_factory.mktemp("ground") / "ground.msh",
        (*ALL[:-2], "+z"),
        thickness=0.25,
        cells=8,
        volume=_grounded_volume,
        surface=_bottom,
    )
    mesh = gfem.Mesh.from_gmsh(path)
    materials = {k: v for k, v in MATERIALS.items() if k in mesh.volumes}
    model = gfem.Model(
        mesh,
        materials=materials,
        boundaries=[gfem.PEC("ground")],
        pml=gfem.PML(tuple(k for k in materials if k.startswith("pml_"))),
        background=_stack(0.0, ground=0.0),
    )
    return Case(mesh, model, _ground_hat, lambda t: _stack(t, ground=0.0))


def _options(order):
    return gfem.SolverOptions(order=order, linear_solver="direct")


pytestmark = pytest.mark.verification

#: The solves' relative spread (the sibling module's measure).
DELTA = 8.4e-13
#: Directions above and below the stack, off the axis and the horizon.
UP, DOWN = (1.1, 0.4), (np.pi - 0.9, 0.4)


def _outputs(amplitudes):
    """Re, Im of the amplitudes ``(2 n,)`` and :math:`|F|^2` of each pair."""
    power = jnp.sum(jnp.abs(amplitudes.reshape(-1, 2)) ** 2, axis=1)
    return jnp.concatenate([jnp.real(amplitudes), jnp.imag(amplitudes), power])


def _amplitudes(result, model, name, directions):
    out = []
    for theta, phi in directions:
        ff = gfem.far_field(result, name, theta, phi, model=model)
        out += [ff.e_theta[0], ff.e_phi[0]]
    return jnp.stack(out)


def _samples(objective, h):
    return [np.asarray(_alone(objective, jnp.asarray(k * h))) for k in (-2, -1, 1, 2)]


def _assert_matches(objective, record_property):
    gradient = np.asarray(_alone(jax.jacrev(objective), jnp.asarray(0.0)))
    for h in (STEP, STEP / 2):
        samples = _samples(objective, h)
        difference = (8 * (samples[2] - samples[1]) - (samples[3] - samples[0])) / (
            12 * h
        )
        # each sample off by up to DELTA |J| of its own output, and the
        # stencil's coefficients (8, -8, -1, 1)/12 have magnitudes summing to
        # 18/12: the round-off of an output's difference is at most
        # 1.5 DELTA |J| / h, with |J| the largest sample of that output
        allowed = (
            RTOL * np.abs(difference)
            + 1.5 * DELTA * np.max(np.abs(samples), axis=0) / h
        )
        error = np.abs(gradient - difference)
        record_property(
            f"worst error over the gate at h={h:.3g}",
            str(float(np.max(error / allowed))),
        )
        assert (error < allowed).all(), (gradient, difference, error / allowed)


def _dipole_case(case, directions, position, record_property):
    dipole = gfem.ElectricDipole("d", position=position, moment=(0, 1e-30, 1e-30))
    problem = gfem.Driven(F, sources=dipole, keep_fields=True)

    def objective(t):
        model = case.moved(t)
        result = gfem.solve(model, problem, options=_options(2))
        return _outputs(_amplitudes(result, model, "d", directions))

    _assert_matches(objective, record_property)


def test_a_dipole_over_a_film_on_glass_by_the_film_top_plane(request, record_property):
    case = request.getfixturevalue("film")
    # above the particle, off the grid's faces
    position = np.array([0.37, 0.43, 0.81]) * UM
    _dipole_case(case, (UP, DOWN), position, record_property)


def test_a_dipole_over_a_grounded_slab_by_the_ground_height(request, record_property):
    case = request.getfixturevalue("grounded")
    _dipole_case(case, (UP, (0.5, 2.0)), ABOVE, record_property)


@pytest.mark.parametrize("polarization", ["TE", "TM"])
def test_the_scattered_field_of_a_plane_wave_by_the_film_top_plane(
    request, polarization, record_property
):
    case = request.getfixturevalue("film")
    wave = gfem.PlaneWave("w", theta=THETA, phi=PHI, polarization=polarization)
    problem = gfem.Driven(F, sources=wave, keep_fields=True)

    def objective(t):
        model = case.moved(t)
        result = gfem.solve(model, problem, options=_options(1))
        return _outputs(_amplitudes(result, model, "w", (UP, DOWN)))

    _assert_matches(objective, record_property)
