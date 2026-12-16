r"""The far field's gradient by the heights of a background stack's planes.

A dipole over a film on glass and over a grounded slab, in a coarse box in a
perfectly matched layer, at the solved coefficients (no solve in a
difference). The mesh nodes move with a hat in :math:`z` that equals 1 on the
moving plane and the stack is rebuilt from the same parameter :math:`t`, so the
derivative is the node term plus the stack term of the test field
(recipe: the frequency-thickness gradient). Against:

- fourth-order central differences (`finite_differences`) of
  :math:`\mathrm{Re}\,F`, :math:`\mathrm{Im}\,F` and :math:`|F|^2` in both
  half-spaces;
- a rigid translation of the nodes and of every plane by :math:`t\hat z`,
  whose exact derivative is :math:`i k_s\cos\theta\,F` (the source moved,
  :math:`k_s` of the half-space the direction points into).
"""

import math

import free_space_cases as fsc
import jax
import jax.numpy as jnp
import numpy as np
import pml_cases
import pytest
import scipy.constants as const
from finite_differences import _alone

import gfem

ORDER2 = gfem.SolverOptions(order=2, linear_solver="direct")
UM = fsc.UM
SUB, FILM, AIR = gfem.Material(eps_r=2.25), gfem.Material(eps_r=4.0), gfem.Material()
#: The substrate/film and film/air planes, m (planes of the 4 cells per um grid).
Z0, Z1 = 0.25 * UM, 0.5 * UM
P = 1e-30
#: Above the film, off every grid plane, um.
AT = np.array([0.47, 0.53, 0.71]) * UM
#: The film's thickness: the difference step is :math:`10^{-3}` of it.
STEP = 1e-3 * (Z1 - Z0)
#: The fastest phase the film-top plane enters with, rad/m: the round trip in
#: the film (index 2), :math:`2 \cdot 2\pi \cdot 2/\lambda`.
K_MAX = 4 * 2 * math.pi / (const.c / fsc.F0)
#: The relative truncation of the fourth-order difference at ``STEP``,
#: :math:`(K h)^4/30` = 5e-11 (:math:`K h` = 6.3e-3).
TRUNCATION = (K_MAX * STEP) ** 4 / 30
#: The relative round-off bound of the gradient and of a sample: the amplitude
#: is a sum over the far-field layer's quadrature points, about 1e3 elements
#: (a one-cell shell of the 4-cell-per-um box) times at most 50 points (the
#: degree-8 rule has 46 at order 2, 24 at order 1), so N = 5e4 terms each
#: with relative error 1.1e-16; the bound N u with no cancellation of the
#: rounding errors is 5.5e-12 (they add as the square root of N in practice).
SUM_ROUNDOFF = 5e4 * 1.1e-16
#: The gate's relative part: both errors with a margin of 10 (5.8e-10).
RTOL = 10 * (TRUNCATION + SUM_ROUNDOFF)
#: Directions above and below the stack, off the axis and the horizon.
UP, DOWN = (1.1, 0.4), (math.pi - 0.9, 0.4)


def _layer(z):
    return "sub" if z < 0.25 else "film" if z < 0.5 else "air"


def _volume(c):
    layer = _layer(c[2])
    return layer if ((c > 0) & (c < 1)).all() else f"pml_{layer}"


def _grounded_volume(c):
    layer = _layer(c[2])
    inside = ((c[:2] > 0) & (c[:2] < 1)).all() and c[2] < 1
    return layer if inside else f"pml_{layer}"


def _bottom(c):
    return "ground" if abs(c[2]) < 1e-9 else ""


def _hat(z):
    """1 on the film-top plane, 0 at the film's bottom and at the box's top."""
    up = np.clip((z - 0.25) / 0.25, 0, 1)
    return np.minimum(up, np.clip((1.0 - z) / 0.5, 0, 1))


def _ground_hat(z):
    """1 on the ground plane, 0 at the substrate's top."""
    return np.clip(1.0 - z / 0.25, 0, 1)


class Case:
    """A solved dipole, its node map and the stack rebuilt from the parameter."""

    def __init__(self, model, hat, stack, directions):
        self.model, self.stack, self.directions = model, stack, directions
        dipole = gfem.ElectricDipole("d", position=AT, moment=(P, 0, P))
        problem = gfem.Driven(fsc.F0, sources=dipole, keep_fields=True)
        self.result = gfem.solve(model, problem, options=ORDER2)
        self.x0 = jnp.asarray(model.mesh.nodes)
        velocity = np.zeros(self.x0.shape)
        velocity[:, 2] = hat(np.asarray(self.x0)[:, 2] / UM)
        self.velocity = jnp.asarray(velocity)

    def amplitudes(self, t, *, planes=True):
        """:math:`F_\\theta, F_\\phi` per direction at the solved coefficients."""
        moved, model = _at(self.result, self.model, self.x0 + t * self.velocity)
        if planes:
            model = model.replace(background=self.stack(t))
        out = []
        for theta, phi in self.directions:
            ff = gfem.far_field(moved, "d", theta, phi, model=model)
            out += [ff.e_theta[0], ff.e_phi[0]]
        return jnp.stack(out)

    def outputs(self, t, *, planes=True):
        """Re, Im of each amplitude and :math:`|F|^2` per direction."""
        a = self.amplitudes(t, planes=planes)
        n = len(self.directions)
        power = jnp.sum(jnp.abs(a.reshape(n, 2)) ** 2, axis=1)
        return jnp.concatenate([jnp.real(a), jnp.imag(a), power])


def _at(result, model, x):
    """``result`` and ``model`` with node coordinates ``x``, coefficients kept."""
    leaves, treedef = jax.tree_util.tree_flatten_with_path(result)
    moved = [
        x if jax.tree_util.keystr(p).endswith("mesh.nodes") else v for p, v in leaves
    ]
    mesh = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(model.mesh), [x])
    return jax.tree_util.tree_unflatten(treedef, moved), model.replace(mesh=mesh)


def _film_stack(t):
    return gfem.Background([SUB, FILM, AIR], interfaces=[Z0, Z1 + t])


def _ground_stack(t):
    return gfem.Background([SUB, FILM, AIR], interfaces=[Z0, Z1], ground=t)


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    path = pml_cases.box(
        tmp_path_factory.mktemp("film") / "film.msh",
        pml_cases.SIDES,
        thickness=0.25,
        cells=4,
        volume=_volume,
    )
    materials = {
        "sub": SUB,
        "film": FILM,
        "air": AIR,
        "pml_sub": SUB,
        "pml_film": FILM,
        "pml_air": AIR,
    }
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials=materials,
        pml=gfem.PML(("pml_sub", "pml_film", "pml_air")),
        background=_film_stack(0.0),
    )
    return Case(model, _hat, _film_stack, (UP, DOWN))


@pytest.fixture(scope="module")
def grounded(tmp_path_factory):
    path = pml_cases.box(
        tmp_path_factory.mktemp("ground") / "ground.msh",
        (*pml_cases.SIDES[:-2], "+z"),
        thickness=0.25,
        cells=4,
        volume=_grounded_volume,
        surface=_bottom,
    )
    mesh = gfem.Mesh.from_gmsh(path)
    materials = {
        "sub": SUB,
        "film": FILM,
        "air": AIR,
        "pml_sub": SUB,
        "pml_film": FILM,
        "pml_air": AIR,
    }
    materials = {k: v for k, v in materials.items() if k in mesh.volumes}
    model = gfem.Model(
        mesh,
        materials=materials,
        boundaries=[gfem.PEC("ground")],
        pml=gfem.PML(tuple(k for k in materials if k.startswith("pml_"))),
        background=_ground_stack(0.0),
    )
    return Case(model, _ground_hat, _ground_stack, (UP, (0.5, 2.0)))


def _fourth_order(f, h):
    return (8 * (f[2] - f[1]) - (f[3] - f[0])) / (12 * h)


def _assert_matches(case, record_property):
    """The gradient against the fourth-order difference at ``STEP``, over the gate.

    One random combination of the outputs, each at its natural scale: a
    single backward pass reads every direction and output with probability
    one, and a wrong plane term in any of them shifts the combination.
    """
    j0 = np.asarray(case.outputs(jnp.asarray(0.0)))
    n = len(case.directions)
    scale = np.r_[
        np.full(4 * n, np.abs(j0[: 4 * n]).max()), np.full(n, j0[4 * n :].max())
    ]
    weights = jnp.asarray(np.random.default_rng(3).standard_normal(len(j0)) / scale)

    def objective(t):
        return jnp.sum(weights * case.outputs(t))

    gradient = float(_alone(jax.grad(objective), jnp.asarray(0.0)))
    samples = [float(_alone(objective, jnp.asarray(k * STEP))) for k in (-2, -1, 1, 2)]
    difference = _fourth_order(samples, STEP)
    # truncation and the gradient's round-off are in RTOL (K_MAX, TRUNCATION,
    # SUM_ROUNDOFF above). Round-off of the difference: the amplitudes are sums
    # of about 1e3 quadrature terms at fixed coefficients with little
    # cancellation, so output i of a sample is off by at most 2 SUM_ROUNDOFF
    # |J_i| (the factor 2 is |F|^2's doubled relative error) and the
    # combination by 2 SUM_ROUNDOFF sum_i |w_i J_i|; the stencil's
    # coefficients (8, -8, -1, 1)/12 have magnitudes summing to 18/12
    natural = float(np.sum(np.abs(np.asarray(weights) * j0)))
    allowed = RTOL * abs(difference) + 1.5 * 2 * SUM_ROUNDOFF * natural / STEP
    record_property("relative error", str(abs(gradient - difference) / abs(difference)))
    assert abs(gradient - difference) < allowed, (gradient, difference)


def test_far_field_by_the_film_top_plane_over_a_film_on_glass(film, record_property):
    _assert_matches(film, record_property)


def test_far_field_by_the_ground_plane_over_a_grounded_slab(grounded, record_property):
    _assert_matches(grounded, record_property)


def test_a_rigid_translation_of_the_stack_and_the_mesh_is_a_phase(film):
    # every plane and every node moved by t: the source moved by t z, so
    # F(t) = F(0) e^{i k_s cos(theta) t}; the derivative is i k_s cos(theta) F
    ones = jnp.zeros(film.x0.shape).at[:, 2].set(1.0)

    def amplitudes(t):
        moved, model = _at(film.result, film.model, film.x0 + t * ones)
        stack = gfem.Background([SUB, FILM, AIR], interfaces=[Z0 + t, Z1 + t])
        model = model.replace(background=stack)
        out = []
        for theta, phi in film.directions:
            ff = gfem.far_field(moved, "d", theta, phi, model=model)
            out += [ff.e_theta[0], ff.e_phi[0]]
        return jnp.stack(out)

    t0 = jnp.asarray(0.0)
    f0 = np.asarray(amplitudes(t0))
    n_eff = np.repeat([1.0, 1.5], 2)  # air above, glass below
    k = 2 * math.pi * fsc.F0 / const.c * n_eff
    cos = np.repeat([math.cos(d[0]) for d in film.directions], 2)
    expected = 1j * k * cos * f0
    gradient = np.asarray(
        _alone(jax.jacrev(lambda t: jnp.real(amplitudes(t))), t0)
        + 1j * _alone(jax.jacrev(lambda t: jnp.imag(amplitudes(t))), t0)
    )
    # exact up to round-off of sums of about 1e3 terms each with relative
    # error 1.1e-16: 1e-12 of the amplitude's norm, with a factor 1e2 margin
    assert np.abs(gradient - expected).max() < 1e-10 * np.abs(expected).max()
