r"""Node-coordinate gradients of line and surface currents against differences.

The guide of `test_current_sources` (a PEC/PMC parallel-plate guide of
section :math:`0.3 \times 0.3` um and length 2 um, a wave port at each end,
order 3, :math:`h = 0.1` um): the current sits fixed in space and the mesh
nodes move under it. For each source the gradient by the mesh's node
coordinates of

- the emitted power (solved fields), and
- the port waves, solved (``source_fields=True``) and by reciprocity
  (``source_fields=False``),

matches the fourth-order differences along a random displacement of the nodes
within 0.15 um of the source, the gradient's own direction there (the displacement
of largest effect) and a uniform translation of all nodes. The sources: a
line along mesh edges, a line across elements at a generic angle that ends on
the PEC plates, a sheet in a face plane of the mesh and a sheet off every face
plane.

A source on a face plane or along an edge of the mesh is where the load is not
smooth in the nodes: moving the nodes leaves it inside one element or another
(a sheet in a face plane enters the element on the side the nodes move away
from), so its derivative differs on the two sides. The node gradient is then
the mean of the two one-sided derivatives. The checks keep to what that mean
describes: a sheet that does not touch the boundary of the guide and is
differenced on each side separately, and a line along edges whose nodes slide
along it, so that it stays on its edges.
"""

import free_space_cases as fsc
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm
from finite_differences import _alone

import gfem

pytestmark = pytest.mark.verification

OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct")
UM = fsc.UM
A, B, LENGTH, H = 0.3, 0.3, 2.0, 0.1
#: The step of every node difference, m. The objectives are normalised to 1 at
#: the design, their solves carry a relative error delta ~ 1e-13 (a direct
#: solve of conditioning ~1e3 at order 3), so the five-point formula's
#: round-off is about 1.5 delta / h = 1.5e-4 per unit objective at h = 1e-9 m,
#: and its truncation h^4 f^(5) / 30 is below 1e-9 of the derivative for a
#: scale of variation of the load of one element (1e-7 m). A smaller step
#: raises the first, a larger one the second; this one balances them below the
#: gate.
NODE_STEP = 1e-9
#: Relative gate on a directional derivative against its difference, taken
#: against the largest derivative of the three directions. The round-off above
#: over the smallest of those (about 1e3 per unit objective) is 1.5e-7; the
#: worst measured error of the twelve checks is 1.5e-7 (oblique line, waves by
#: reciprocity) and the gate is three times that.
RTOL = 5e-7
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
        # along the grid's z edges at (0.1, 0.1), from the middle of one edge
        # to the middle of another
        "edges": gfem.LineCurrent(
            "edges",
            start=(0.1 * UM, 0.1 * UM, 0.45 * UM),
            end=(0.1 * UM, 0.1 * UM, 0.85 * UM),
            current=0.8 - 0.3j,
        ),
        # across faces and through elements, ending on the plates
        "oblique": gfem.LineCurrent(
            "oblique",
            start=(0.11 * UM, 0.0, 0.43 * UM),
            end=(0.17 * UM, B * UM, 0.59 * UM),
            current=0.8 - 0.3j,
        ),
        # in the grid's plane z = 1.0 um, inside the guide's section
        "on": gfem.SurfaceCurrent(
            "on",
            corner=(0.05 * UM, 0.05 * UM, 1.0 * UM),
            sides=((0.2 * UM, 0.0, 0.0), (0.0, 0.2 * UM, 0.0)),
            density=(0.0, 1.0, 0.0),
        ),
        # off every face plane of the grid, across the section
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


def _allowed(mesh, source):
    """``(near, allowed)``: the nodes near the source and the displaced components.

    A node on a wall of the guide slides along it (a source that ends on a
    plate would otherwise leave the mesh by the displacement), and the nodes
    of a port keep its plane. For the line
    along edges, a node on its axis slides along it.
    """
    nodes = np.asarray(mesh.nodes)
    distance = np.linalg.norm(nodes[:, None, :] - _samples(source)[None], axis=2)
    allowed = np.ones(nodes.shape, bool)
    for axis, length in ((0, A), (1, B)):
        wall = (np.abs(nodes[:, axis]) < 1e-9) | (
            np.abs(nodes[:, axis] - length * UM) < 1e-9
        )
        allowed[wall, axis] = False
    if source.name == "edges":
        axis = np.hypot(nodes[:, 0] - 0.1 * UM, nodes[:, 1] - 0.1 * UM) < 1e-9
        allowed[axis] = [False, False, True]
    # a wave port must stay one flat cross-section: its nodes do not slide out
    ends = (np.abs(nodes[:, 2]) < 1e-9) | (np.abs(nodes[:, 2] - LENGTH * UM) < 1e-9)
    allowed[ends, 2] = False
    return distance.min(axis=1) < NEAR, allowed


#: A uniform translation that keeps each source where its check holds: along
#: the line's own axis, along the sheet's normal, else with every component
#: its source and the walls it touches allow.
TRANSLATIONS = {
    "edges": (0.0, 0.0, 1.0),
    "oblique": (0.6, 0.0, 0.8),
    "on": (0.3, -0.5, 0.812404),
    "off": (0.0, 0.0, 1.0),
}


def _objective(model, source, kind, *, source_fields):
    mesh = model.mesh
    problem = gfem.Driven(
        fsc.F0, excite=(), sources=source, source_fields=source_fields
    )
    scale = _scales(model, source)

    def objective(x):
        moved = model.replace(mesh=mesh.with_nodes(x))
        result = gfem.solve(moved, problem, options=OPTIONS)
        if kind == "power":
            return result.emitted_power[source.name][0] / scale[0]
        return jnp.sum(jnp.abs(result.port_waves) ** 2) / scale[1]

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


def _value(objective, x):
    return float(jnp.real(_alone(objective, x)))


def _central(objective, x, d, h):
    f = [_value(objective, x + k * h * d) for k in (-2, -1, 1, 2)]
    return (8 * (f[2] - f[1]) - (f[3] - f[0])) / (12 * h)


def _one_sided(objective, x, d, h):
    """The mean of the two one-sided five-point derivatives along ``d``."""
    w = np.array([-25.0, 48.0, -36.0, 16.0, -3.0]) / (12 * h)
    f0 = _value(objective, x)
    right = w @ np.array([f0] + [_value(objective, x + k * h * d) for k in range(1, 5)])
    left = -w @ np.array([f0] + [_value(objective, x - k * h * d) for k in range(1, 5)])
    return (right + left) / 2


@pytest.mark.parametrize("name", ["edges", "oblique", "on", "off"])
@pytest.mark.parametrize(
    ("kind", "source_fields"),
    [("power", True), ("waves", True), ("waves", False)],
    ids=["power", "waves", "waves-reciprocal"],
)
def test_node_gradients_of_a_current_meet_differences(guide, name, kind, source_fields):
    source = _sources()[name]
    objective = _objective(guide, source, kind, source_fields=source_fields)
    x0 = jnp.asarray(guide.mesh.nodes)
    near, allowed = _allowed(guide.mesh, source)
    assert 8 <= near.sum() < len(x0) // 2
    grad = np.asarray(jax.grad(objective)(x0))
    rng = np.random.default_rng(5)
    d = rng.standard_normal(grad.shape) * allowed * near[:, None]
    along = grad * allowed * near[:, None]
    shift = np.tile(TRANSLATIONS[name], (len(x0), 1))
    directions = [d / np.linalg.norm(d), along / np.linalg.norm(along), shift]
    difference = _one_sided if name == "on" else _central
    got = np.array([float(np.sum(grad * v)) for v in directions])
    want = np.array([difference(objective, x0, v, NODE_STEP) for v in directions])
    # each against the largest derivative: a direction nearly orthogonal to
    # the gradient has a derivative the round-off of the objective swamps
    error = np.abs(got - want) / np.abs(want).max()
    assert error.max() <= RTOL
