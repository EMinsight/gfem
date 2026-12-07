r"""`gfem.shape.cad_morph` across ranks: rank 0 builds, every rank holds the result.

One launch of two ranks runs the whole case (the strip of `cad_cases`, meshed at
$\ell = 0.15$ um) and every row reads its part of the values. Replicated values are
compared bit by bit across ranks by `on_ranks`; broadcast values are the same bits by
construction. Nothing here is compared bit by bit with a one-process build: the
extension factorizes with threaded PARDISO there, and the thread counts differ.

gmsh is probed in a child process, so that pytest's own process never imports it.
"""

import subprocess
import sys

import cad_cases as cc
import numpy as np
import pytest
from ranks import on_ranks

import gfem
from gfem import _cad, _mpi
from gfem.mesh import LENGTH_UNITS, _topology_arrays

UM = LENGTH_UNITS["um"]
P0 = {"width": cc.W0, "height": cc.T0}
#: The strip's mesh size, um: a few elements across the 0.5 um core.
LC = 0.15
#: Half-step of the width for the re-meshes, um (width 0.375 to 0.625, no topology
#: change).
H_REMESH = 2.0**-3
#: Half-step of the fourth-order difference on the one mesh, um.
H_FD = 2.0**-6
#: The gates of the gradient row; their derivation is at `test_a_cad_gradient...`.
RTOL_SAME_MESH = 1e-6
RTOL_REMESH = 2e-2
#: Velocities at nodes match the analytic ones within this, um per um; see the
#: one-process velocity test for its derivation: round-off of the two coordinates
#: over the step difference 1.4e-11, the kernel's projection below 1e-11.
VELOCITY_ATOL = 1e-9

_PROBE = """
import sys
try:
    import gmsh  # noqa: F401
except ImportError:
    sys.exit(3)
except OSError as error:
    print(error, file=sys.stderr)
    sys.exit(4)
"""


@pytest.fixture(scope="module", autouse=True)
def _gmsh_is_there():
    """Skip without the gmsh package, fail if its system libraries are missing."""
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE], capture_output=True, text=True, check=False
    )
    if proc.returncode == 3:
        pytest.skip("gmsh is not installed")
    if proc.returncode != 0:
        pytest.fail(f"gmsh is installed but cannot load: {proc.stderr.strip()}")


def _mesh_arrays(mesh):
    """Every array of a mesh's topology, by stored name."""
    return {
        name: np.asarray(array)
        for name, array in _topology_arrays(mesh._topology).items()
    }


def _options():
    return gfem.SolverOptions(
        order=2, linear_solver="bddc_gmres", tolerance=1e-12, threads=1
    )


def _capacitance(model):
    result = gfem.solve(model, cc.PROBLEM, options=_options())
    return result.capacitance[0, 0] * 1e18


def _dead_parameter():
    """``(type, message)`` of what a parameter that moves nothing raises, or None."""
    inner = cc.strip_build(LC)

    def build(width, height, grain):
        inner(width, height)
        _cad.import_gmsh().option.setNumber("Mesh.MeshSizeMax", LC + 0.01 * grain)

    try:
        gfem.shape.cad_morph(build, {**P0, "grain": 1.0}, cc.make_model)
    except ValueError as error:
        return type(error).__name__, str(error)
    return None


def _the_case():
    import jax
    import jax.numpy as jnp
    from finite_differences import derivative

    comm = _mpi.resolve_comm(None)
    cad = _cad.build_cad_on_rank_0(comm, cc.strip_build(LC), P0, "um")
    morph = gfem.shape.cad_morph(cc.strip_build(LC), P0, cc.make_model)
    plus = morph.remesh({"width": cc.W0 + H_REMESH})
    minus = morph.remesh({"width": cc.W0 - H_REMESH})

    def objective(p):
        moved = morph({"width": p[0], "height": p[1]})
        return _capacitance(morph.model.replace(mesh=moved))

    p0 = jnp.asarray([cc.W0, cc.T0])
    direction = np.array([1.0, 0.0])  # the width
    grad = jax.grad(objective)(p0)
    remeshed = (_capacitance(plus.model) - _capacitance(minus.model)) / (2 * H_REMESH)
    return {
        "mesh": _mesh_arrays(morph.model.mesh),
        "w": np.asarray(morph._w),
        "velocity": cad.velocity,
        "nodes": np.asarray(cad.mesh.imported_nodes),
        "remesh": _mesh_arrays(plus.model.mesh),
        "remesh_w": np.asarray(plus._w),
        "dead": _dead_parameter(),
        "gradient": float(np.dot(np.asarray(grad), direction)),
        "difference": float(derivative(objective, p0, direction, H_FD)),
        "remeshed": float(remeshed),
    }


@pytest.fixture(scope="module")
def case():
    """Every rank's values of the case, from one launch of two ranks."""
    return on_ranks(_the_case, ranks=2, threads=1, limit=300)


def test_the_mesh_and_w_have_the_same_bits_on_every_rank_and_velocities_match(case):
    # `on_ranks` has compared every value bit by bit across ranks; the arrays
    # are not empty.
    first = case[0]
    assert first["w"].shape[0] == 3 * len(first["nodes"])
    assert np.count_nonzero(first["w"]) > 100
    x = first["nodes"] / UM
    v = first["velocity"].reshape(-1, 3, 2)
    # The width's velocity is the side walls moving by half a unit; the end edges
    # of the core slide with their vertices, (y - 1) / w, as in the one-process
    # velocity test, whose tolerance `VELOCITY_ATOL` is.
    expected = cc.strip_velocity(x, cc.W0, cc.T0)
    end_edge = (
        ((np.abs(x[:, 0]) < cc.MATCH) | (np.abs(x[:, 0] - cc.BOX[0]) < cc.MATCH))
        & (
            (np.abs(x[:, 2] - cc.Z0) < cc.MATCH)
            | (np.abs(x[:, 2] - cc.Z0 - cc.T0) < cc.MATCH)
        )
        & (np.abs(x[:, 1] - 1) < cc.W0 / 2 - cc.MATCH)
    )
    assert np.count_nonzero(end_edge) > 4
    expected[end_edge, 1] = (x[end_edge, 1] - 1) / cc.W0
    error = np.abs(v[:, :, 0] - expected).max()
    print(f"velocity error={error:.3g} (atol {VELOCITY_ATOL:g})")  # noqa: T201
    np.testing.assert_allclose(v[:, :, 0], expected, rtol=0, atol=VELOCITY_ATOL)


def test_a_dead_parameter_raises_on_every_rank(case):
    assert len(case) == 2
    for rank, values in enumerate(case):
        assert values["dead"] is not None, f"rank {rank} raised nothing"
        kind, message = values["dead"]
        assert kind == "ValueError"
        assert "Parameter 'grain' moves nothing" in message
    # the same message on every rank is checked bit by bit by `on_ranks`


def test_remesh_gives_the_same_bits_on_every_rank(case):
    # compared by `on_ranks`; the re-mesh is a new mesh of the model, not the first
    first, again = case[0]["mesh"], case[0]["remesh"]
    assert first.keys() == again.keys()
    assert not np.array_equal(first["imported_nodes"], again["imported_nodes"])
    assert case[0]["remesh_w"].shape == (3 * len(again["imported_nodes"]), 2)


def test_a_cad_gradient_through_a_distributed_solve_matches_a_central_difference(case):
    # Two checks of the width's derivative of the capacitance, both through a
    # distributed solve (bddc_gmres, order 2, residual tolerance 1e-12), against
    # `jax.grad` on the morph.
    #
    # One mesh: the fourth-order difference at $h = 2^{-6}$ um. Its truncation is
    # $C_4 h^4$ with $C_4 \approx 1.2\ \mu\mathrm{m}^{-4}$ (measured on this strip
    # in the one-process gradient test): $7.2\times10^{-8}$. Its round-off is
    # $1.5\,\delta\,\kappa/h$ with $\kappa = |J/J'| = 7.5$ um and $\delta$ the
    # relative error of one solve. Measured on two ranks (MN5): the error is
    # $8.55\times10^{-8}$, so the round-off is at most $1.3\times10^{-8}$ and
    # $\delta \le 1.2\times10^{-10}$, from the truncation estimate. The step that
    # minimizes the sum solves $4 C_4 h^5 = 1.5\,\delta\kappa$, that is
    # $h = 0.018$ um for that $\delta$: $2^{-6} = 0.0156$ um is at the optimum. The
    # gate $10^{-6}$ is 12 times the observed error and holds for
    # $\delta \le 1.3\times10^{-9}$; it is not loosened.
    #
    # Two re-meshes at $w_0 \pm 2^{-3}$ um: budget
    # $2[5\sigma\kappa/(\sqrt2 h) + c_2 h^2 + \beta]$ with the re-meshing noise
    # $\sigma = 1.3\times10^{-5}$ relative measured on this strip at 7.1k
    # tetrahedra (quartic-fit residual over 42 re-meshes), $c_2 = 0.10\
    # \mu\mathrm{m}^{-2}$ and the bias $\beta \le 3.5\times10^{-3}$: noise
    # $2.8\times10^{-3}$, truncation $1.6\times10^{-3}$ and bias
    # $3.5\times10^{-3}$ sum to $7.9\times10^{-3}$, budget $1.58\times10^{-2}$,
    # under the gate $2\times10^{-2}$. The solve's own error ($10^{-9}$) is far
    # below that noise.
    values = case[0]
    got, fd, remeshed = values["gradient"], values["difference"], values["remeshed"]
    same = abs(got - fd) / abs(fd)
    gap = abs(got - remeshed) / abs(remeshed)
    print(  # noqa: T201
        f"same mesh error={same:.3g} (gate {RTOL_SAME_MESH:g}), "
        f"re-mesh gap={gap:.3g} (gate {RTOL_REMESH:g})"
    )
    assert same < RTOL_SAME_MESH, f"same-mesh error {same:.3g}"
    assert gap < RTOL_REMESH, f"re-mesh gap {gap:.3g}"
