r"""`far_field` by the planes of a background stack: alone, and the refusals.

- The gradient by the planes alone (the mesh nodes and the coefficients fixed,
  so that no other input is differentiated) against fourth-order differences.
  The interface lies below the mesh, so that moving it cuts no element and the
  test field is the only thing that changes: the amplitude is a function of
  the plane through the stack's partial waves.
- A result of a distributed solve refuses the planes' gradient (ranks faked).
- The checks that read the planes' values run on the host while the planes are
  traced: their error reaches the user as the gfem error it is.
"""

import math

import free_space_cases as fsc
import jax
import jax.numpy as jnp
import numpy as np
import pml_cases
import pytest

import gfem
from gfem._field import Field

ORDER1 = gfem.SolverOptions(order=1, linear_solver="direct")
UM = fsc.UM
P = 1e-30
AIR, GLASS = gfem.Material(), gfem.Material(eps_r=2.25)
AT = np.array([0.47, 0.53, 0.43]) * UM
#: Above and below the interface, off the axis and the horizon.
UP, DOWN = (1.1, 0.4), (math.pi - 0.9, 0.4)
#: The interface, below the mesh (its lowest node is at -0.5 um), m.
BELOW = -3.0 * UM
#: The difference step, m.
STEP = 2.5e-10
#: The fastest phase the plane enters with, rad/m: a wave between the
#: half-spaces of indices 1 and 1.5 picks up :math:`(k_{z,1} - k_{z,2}) z_i`,
#: at most :math:`(1 + 1.5) k_0` (normal incidence).
K_MAX = 2.5 * fsc.K0
#: The fourth-order truncation of the difference, relative to the derivative:
#: :math:`(K h)^4 / 30` = 8e-12 (K h = 3.9e-3).
TRUNCATION = (K_MAX * STEP) ** 4 / 30
#: The relative round-off bound of the gradient and of a sample: the amplitude
#: is a sum over the far-field layer's quadrature points, about 1e3 elements
#: (a one-cell shell of the 4-cell-per-um box) times at most 50 points (the
#: degree-8 rule has 46 at order 2, 24 at order 1), so N = 5e4 terms each
#: with relative error 1.1e-16; the bound N u with no cancellation of the
#: rounding errors is 5.5e-12 (they add as the square root of N in practice).
SUM_ROUNDOFF = 5e4 * 1.1e-16
#: A margin of 10 over the two errors that add in the relative part of the gate.
RTOL = 10 * (TRUNCATION + SUM_ROUNDOFF)


@pytest.fixture(scope="module")
def free(tmp_path_factory):
    """A dipole in a vacuum box in a PML, solved at order 1."""
    path = fsc.dipole_box(tmp_path_factory.mktemp("free") / "free.msh", cells=4)
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"air": AIR, "pml": AIR},
        pml=gfem.PML("pml"),
        background=AIR,
    )
    dipole = gfem.ElectricDipole("d", position=AT, moment=(P, 0, P))
    problem = gfem.Driven(fsc.F0, sources=dipole, keep_fields=True)
    return model, gfem.solve(model, problem, options=ORDER1)


@pytest.fixture(scope="module")
def grounded(tmp_path_factory):
    """A dipole over a PEC ground plane (the box's bottom) in a PML."""
    path = pml_cases.box(
        tmp_path_factory.mktemp("ground") / "ground.msh",
        sides=("-x", "+x", "-y", "+y", "+z"),
        thickness=0.5,
        cells=4,
        surface=lambda c: "ground" if abs(c[2]) < 1e-9 else "",
    )
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"air": AIR, "pml": AIR},
        pml=gfem.PML("pml"),
        boundaries=[gfem.PEC("ground")],
        background=AIR,
    )
    dipole = gfem.ElectricDipole("d", position=AT * [1, 1, 0.5], moment=(P, 0, P))
    problem = gfem.Driven(fsc.F0, sources=dipole, keep_fields=True)
    return model, gfem.solve(model, problem, options=ORDER1)


def _amplitudes(result, model, background, directions=(UP, DOWN)):
    model = model.replace(background=background)
    out = []
    for theta, phi in directions:
        ff = gfem.far_field(result, "d", theta, phi, model=model)
        out += [ff.e_theta[0], ff.e_phi[0]]
    return jnp.stack(out)


def test_the_planes_alone_carry_the_gradient_at_fixed_nodes_and_coefficients(
    free, record_property
):
    model, result = free

    def outputs(t):
        a = _amplitudes(
            result, model, gfem.Background([GLASS, AIR], interfaces=[BELOW + t])
        )
        return jnp.concatenate(
            [jnp.real(a), jnp.imag(a), jnp.sum(jnp.abs(a.reshape(-1, 2)) ** 2, 1)]
        )

    j0 = np.asarray(outputs(jnp.asarray(0.0)))
    # each output at its own scale, one random combination: a wrong plane term
    # in any of them shifts the combination
    scale = np.r_[np.full(8, np.abs(j0[:8]).max()), np.full(2, j0[8:].max())]
    weights = jnp.asarray(np.random.default_rng(5).standard_normal(len(j0)) / scale)

    def objective(t):
        return jnp.sum(weights * outputs(t))

    gradient = float(jax.grad(objective)(jnp.asarray(0.0)))
    f = [float(objective(jnp.asarray(k * STEP))) for k in (-2, -1, 1, 2)]
    difference = (8 * (f[2] - f[1]) - (f[3] - f[0])) / (12 * STEP)
    # a sample's output i is off by at most 2 SUM_ROUNDOFF |J_i| (the factor 2
    # is |F|^2's doubled relative error), so the combination is off by
    # 2 SUM_ROUNDOFF sum_i |w_i J_i| (about 10, each term of order 1); the
    # stencil's coefficients (8, -8, -1, 1)/12 have magnitudes summing to 18/12
    natural = float(np.sum(np.abs(np.asarray(weights) * j0)))
    roundoff = 1.5 * 2 * SUM_ROUNDOFF * natural / STEP
    allowed = RTOL * abs(difference) + roundoff
    # the plane's own term is well above the noise: the bug this guards
    # returned a zero gradient
    assert abs(difference) > 1e3 * roundoff, (difference, roundoff)
    record_property("relative error", str(abs(gradient - difference) / abs(difference)))
    assert abs(gradient - difference) < allowed, (gradient, difference, allowed)


@pytest.mark.usefixtures("ngsolve_with_mpi")
def test_a_result_of_a_distributed_solve_refuses_the_planes_gradient(free, monkeypatch):
    model, result = free
    monkeypatch.setattr(Field, "_communicator", property(lambda _self: object()))

    def objective(t):
        stack = gfem.Background([GLASS, AIR], interfaces=[BELOW + t])
        return jnp.abs(_amplitudes(result, model, stack, (UP,))[0])

    with pytest.raises(
        gfem.NonDifferentiableError, match=r"background stack's planes.*MPI ranks"
    ):
        jax.grad(objective)(jnp.asarray(0.0))


def test_a_traced_ground_of_a_single_medium_background_is_refused(grounded):
    model, result = grounded

    def objective(z):
        stack = gfem.Background(AIR, ground=z)
        return jnp.abs(_amplitudes(result, model, stack, (UP,))[0])

    with pytest.raises(gfem.NonDifferentiableError, match=r"single-medium"):
        jax.grad(objective)(jnp.asarray(0.0))


def test_a_stack_off_the_mesh_under_traced_planes_raises_the_gfem_error(free):
    model, result = free
    # the mesh's air lies under the plane at 0.75 um, where the stack says glass

    def objective(t):
        stack = gfem.Background([GLASS, AIR], interfaces=[0.75 * UM + t])
        return jnp.abs(_amplitudes(result, model, stack, (UP,))[0])

    with pytest.raises(ValueError, match=r"region 'air'.*layer 0"):
        jax.grad(objective)(jnp.asarray(0.0))


def test_a_traced_ground_off_the_wall_raises_the_gfem_error(grounded):
    model, result = grounded

    def objective(z):
        stack = gfem.Background([AIR, AIR], interfaces=[0.5 * UM], ground=-0.1 * UM + z)
        return jnp.abs(_amplitudes(result, model, stack, (UP,))[0])

    # the PEC wall is at z = 0, 0.1 um above the stack's ground plane
    with pytest.raises(ValueError, match=r"ground plane.*needs an exterior"):
        jax.grad(objective)(jnp.asarray(0.0))


@pytest.fixture(scope="module")
def walled(tmp_path_factory):
    """A dipole beside a vertical PEC wall (the box's -x face) in a PML."""
    path = pml_cases.box(
        tmp_path_factory.mktemp("wall") / "wall.msh",
        sides=("+x", "-y", "+y", "-z", "+z"),
        thickness=0.5,
        cells=4,
        surface=lambda c: "wall" if abs(c[0]) < 1e-9 else "",
    )
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"air": AIR, "pml": AIR},
        pml=gfem.PML("pml"),
        boundaries=[gfem.PEC("wall")],
        background=AIR,
    )
    dipole = gfem.ElectricDipole("d", position=AT * [0.5, 1, 1], moment=(P, 0, P))
    problem = gfem.Driven(fsc.F0, sources=dipole, keep_fields=True)
    return model, gfem.solve(model, problem, options=ORDER1)


def test_a_vertical_wall_under_a_traced_ground_is_not_read_as_a_half_space(walled):
    model, result = walled

    def objective(z):
        stack = gfem.Background([AIR, AIR], interfaces=[0.5 * UM], ground=-5 * UM + z)
        # a direction below the wall (into -x): the trace-time half-space
        # check is for the ground plane only, so it must not preempt the
        # host's refusal (no PEC wall on the stack's ground plane)
        return jnp.abs(_amplitudes(result, model, stack, ((1.5, math.pi),))[0])

    with pytest.raises(ValueError, match=r"ground plane.*needs an exterior"):
        jax.grad(objective)(jnp.asarray(0.0))
