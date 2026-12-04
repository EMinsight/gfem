r"""Node-coordinate gradients of line and surface currents against differences.

The guide of `test_current_sources` (a PEC/PMC parallel-plate guide of
section :math:`0.3 \times 0.3` um and length 2 um, a wave port at each end,
order 3, :math:`h = 0.1` um): the current sits fixed in space and the mesh
nodes move under it. For each source the gradient by the mesh's node
coordinates of

- the emitted power (solved fields), and
- the port waves, solved (``source_fields=True``) and by reciprocity
  (``source_fields=False``),

matches the fourth-order central difference along two random displacements of
the nodes within 0.15 um of the source and along a uniform translation of all
nodes. The sources: a line along mesh edges, a line across elements at a
generic angle that ends on the PEC plates, a sheet on a mesh face plane and a
sheet off every face plane.
"""

import free_space_cases as fsc
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm
from finite_differences import assert_gradient_matches

import gfem

pytestmark = pytest.mark.verification

OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct")
UM = fsc.UM
A, B, LENGTH, H = 0.3, 0.3, 2.0, 0.1
#: The step of every node difference, m. The fourth-order difference's
#: truncation is about :math:`(h/\ell)^4/30` with :math:`\ell \approx 0.1` um
#: the element size (the field varies over it): 3e-10 at 1e-9 m, 1e-8 at 4 nm.
#: Its round-off is :math:`1.5\delta/(h f'/f)` with the solve's relative noise
#: :math:`\delta \lesssim 10^{-12}` and :math:`h f'/f \approx h/\ell = 10^{-2}`
#: (a displaced vertex) or :math:`h/\lambda = 10^{-3}` (a translation): 1.5e-10
#: and 1.5e-9. Both sit three orders under the gate.
NODE_STEP = 1e-9
#: Distance (m) under which a node counts as near the source.
NEAR = 0.15 * UM


def _guide(path):
    edges = (
        np.linspace(0.0, A, round(A / H) + 1),
        np.linspace(0.0, B, round(B / H) + 1),
        np.linspace(0.0, LENGTH, round(LENGTH / H) + 1),
    )
    eps = 1e-9

    def surface(c):
        if abs(c[2]) < eps:
            return "end1"
        if abs(c[2] - LENGTH) < eps:
            return "end2"
        return "plate" if min(abs(c[1]), abs(c[1] - B)) < eps else ""

    mesh = sm.structured(edges, lambda _: "air", surface)
    return sm.write_msh22(path, mesh)


@pytest.fixture(scope="module")
def guide(tmp_path_factory):
    mesh = gfem.Mesh.from_gmsh(_guide(tmp_path_factory.mktemp("guide") / "guide.msh"))
    return gfem.Model(
        mesh,
        materials={"air": gfem.Material()},
        boundaries=[gfem.PEC("plate")],
        ports=[gfem.WavePort("end1", "end1"), gfem.WavePort("end2", "end2")],
    )


def _sources():
    sheet = ((A * UM, 0.0, 0.0), (0.0, B * UM, 0.0))
    return {
        # along the grid's y edges, from plate to plate
        "edges": gfem.LineCurrent(
            "edges",
            start=(0.1 * UM, 0.0, 0.4 * UM),
            end=(0.1 * UM, B * UM, 0.4 * UM),
            current=0.8 - 0.3j,
        ),
        # across faces and through elements, ending on the plates
        "oblique": gfem.LineCurrent(
            "oblique",
            start=(0.11 * UM, 0.0, 0.43 * UM),
            end=(0.17 * UM, B * UM, 0.59 * UM),
            current=0.8 - 0.3j,
        ),
        # on the grid's plane z = 1.0 um
        "on": gfem.SurfaceCurrent(
            "on", corner=(0.0, 0.0, 1.0 * UM), sides=sheet, density=(0.0, 1.0, 0.0)
        ),
        # off every face plane of the grid
        "off": gfem.SurfaceCurrent(
            "off",
            corner=(0.0, 0.0, 1.037 * UM),
            sides=sheet,
            density=(0.0, 0.6 - 0.8j, 0.0),
        ),
    }


def _samples(source):
    """A dense sample of the source's points, ``(n, 3)`` m."""
    s = np.linspace(0.0, 1.0, 41)
    if isinstance(source, gfem.LineCurrent):
        r0, r1 = np.asarray(source.start), np.asarray(source.end)
        return r0 + s[:, None] * (r1 - r0)
    c = np.asarray(source.corner)
    a, b = (np.asarray(v) for v in source.sides)
    return np.array([c + u * a + v * b for u in s for v in s])


def _near_nodes(mesh, source):
    nodes = np.asarray(mesh.nodes)
    d = np.linalg.norm(nodes[:, None, :] - _samples(source)[None], axis=2).min(axis=1)
    return d < NEAR


def _directions(mesh, source):
    """Two random displacements of the nodes near the source, one translation.

    A node on a wall of the guide slides along it (a source that ends on a
    plate or spans the section would otherwise leave the mesh by the
    displacement), and a translation keeps the walls the source touches in
    their planes: along the line's x and z, along a sheet's z.
    """
    nodes = np.asarray(mesh.nodes)
    near = _near_nodes(mesh, source)
    assert 8 <= near.sum() < len(nodes) // 2
    walls = np.stack(
        [
            (np.abs(nodes[:, 0]) < 1e-9) | (np.abs(nodes[:, 0] - A * UM) < 1e-9),
            (np.abs(nodes[:, 1]) < 1e-9) | (np.abs(nodes[:, 1] - B * UM) < 1e-9),
            np.zeros(len(nodes), bool),
        ],
        axis=1,
    )
    rng = np.random.default_rng(5)
    moves = []
    for _ in range(2):
        d = np.zeros(nodes.shape)
        d[near] = rng.standard_normal((int(near.sum()), 3))
        d[walls] = 0.0
        moves.append(d / np.linalg.norm(d))
    along = (0.6, 0.0, 0.8) if isinstance(source, gfem.LineCurrent) else (0, 0, 1.0)
    return moves, [np.tile(along, (len(nodes), 1))]


def _objective(model, source, kind, *, source_fields):
    mesh = model.mesh
    problem = gfem.Driven(
        fsc.F0, excite=(), sources=source, source_fields=source_fields
    )

    def objective(x):
        moved = model.replace(mesh=mesh.with_nodes(x))
        result = gfem.solve(moved, problem, options=OPTIONS)
        if kind == "power":
            return result.emitted_power[source.name][0] / scale[0]
        return jnp.sum(jnp.abs(result.port_waves) ** 2) / scale[1]

    scale = _scales(model, source)
    return objective


def _scales(model, source):
    """The power and the summed squared port waves at the design, W."""
    problem = gfem.Driven(fsc.F0, excite=(), sources=source)
    result = gfem.solve(model, problem, options=OPTIONS)
    power = float(result.emitted_power[source.name][0])
    waves = float(np.sum(np.abs(np.asarray(result.port_waves)) ** 2))
    assert power > 0
    assert waves > 0
    return power, waves


@pytest.mark.parametrize("name", ["edges", "oblique", "on", "off"])
@pytest.mark.parametrize(
    ("kind", "source_fields"),
    [("power", True), ("waves", True), ("waves", False)],
    ids=["power", "waves", "waves-reciprocal"],
)
def test_node_gradients_of_a_current_meet_central_differences(
    guide, name, kind, source_fields
):
    source = _sources()[name]
    objective = _objective(guide, source, kind, source_fields=source_fields)
    x0 = jnp.asarray(guide.mesh.nodes)
    moves, shifts = _directions(guide.mesh, source)
    grad = jax.grad(objective)(x0)
    assert float(jnp.linalg.norm(grad)) > 0
    assert_gradient_matches(objective, x0, moves + shifts, step=NODE_STEP, grad=grad)
