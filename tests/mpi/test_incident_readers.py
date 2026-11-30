"""Node gradients of the readers of an incident column on ranks: one process's.

The lossy dielectric cube of `free_space_cases.scatterer_box` at 8 cells per
um as the portless model of `multipole_cases.portless_scatterer_model`, under
a plane wave on `RANKS` ranks against pytest's one process. The gradient by
every node coordinate of

- the absorbed and the scattered cross sections (the load pairing's background
  node pass, the flux's, and the transport of the incident field's
  interpolant, each a rank's part reduced and shared);

is the one process's to `GATE`. The scattered part of a field is itself a
rank's piece of the coefficients, so reading it under traced node coordinates
(as `gfem.multipoles` and `gfem.far_field` do) raises a clear error rather
than a wrong cotangent.
"""

import free_space_cases as fs
import jax
import jax.numpy as jnp
import multipole_cases as mc
import numpy as np
import pytest
from ranks import on_ranks

import gfem
from gfem import _petsc

#: NGSolve's rank 0 holds no element: two more ranks share a partition face.
RANKS = 3
#: Relative to the largest one-process entry of the gradient. Direct solves of
#: one system split over ranks agree to 3e-13 (the multipole gradient test), and
#: the node passes add sums over the same elements in another order.
GATE = 1e-9
F = fs.F0 / 2
#: The cube's permittivity, complex through a material field. A lossless cube
#: absorbs nothing at every node position: its absorption's gradient is then
#: the round-off of terms that cancel, which two splits of one sum do not
#: share.
EPS = 3.0 - 0.5j
WAVE = gfem.PlaneWave("w", theta=0.4, phi=0.3, polarization="TM")
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct", threads=1)

needs_stack = pytest.mark.skipif(not _petsc.has_mpi(), reason="needs the MPI stack")


def _gradient(path):
    model = mc.portless_scatterer_model(path, eps=EPS, field=True)
    x0 = jnp.asarray(model.mesh.nodes)
    problem = gfem.Driven(F, sources=WAVE, keep_fields=True)

    def objective(x):
        moved = model.replace(mesh=model.mesh.with_nodes(x))
        result = gfem.solve(moved, problem, options=OPTIONS)
        xs = gfem.cross_sections(result, "w", model=moved)
        return jnp.stack(
            [
                1e12 * xs.absorption[0],
                1e12 * xs.scattering[0],
            ]
        )

    jacobian = jax.jacrev(objective)(x0)
    return np.asarray(jacobian)


def _scattered_part(path):
    model = mc.portless_scatterer_model(path)
    problem = gfem.Driven(F, sources=WAVE, keep_fields=True)

    def objective(x):
        moved = model.replace(mesh=model.mesh.with_nodes(x))
        result = gfem.solve(moved, problem, options=OPTIONS)
        part = result.e_field(F, "w", part="scattered")
        return jnp.sum(jnp.abs(part.coefficients) ** 2)

    try:
        jax.grad(objective)(jnp.asarray(model.mesh.nodes))
    except gfem.NonDifferentiableError as error:
        return str(error)
    return ""


@pytest.fixture
def fine_box(tmp_path):
    """The scatterer box at 8 cells per um, a two-cell layer."""
    return str(fs.scatterer_box(tmp_path / "fine.msh", cells=8, thickness=0.25))


@needs_stack
def test_the_reader_node_gradients_across_ranks_are_one_process_s(fine_box):
    got, *_ = on_ranks(_gradient, fine_box, ranks=RANKS, limit=2400)
    one = _gradient(fine_box)
    # the absorbed term is a gradient of its own, not the round-off of a zero
    assert np.abs(one[0]).max() > 1e-3 * np.abs(one[1]).max()
    for i, name in enumerate(("absorption", "scattering")):
        assert np.abs(one[i]).max() > 0, name
        error = np.abs(got[i] - one[i]).max() / np.abs(one[i]).max()
        print(f"ranks={RANKS} {name} node gradient error={error:.3g}")  # noqa: T201
        assert error < GATE, f"{name} off by {error:.3g} relative"


@needs_stack
def test_the_scattered_part_by_the_node_coordinates_refuses_on_ranks(fine_box):
    messages, *_ = on_ranks(_scattered_part, fine_box, ranks=RANKS, limit=900)
    assert "distributed solve" in messages
