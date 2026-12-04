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
#: The rounding error of an objective (normalised to 1 at the design) solved
#: at displaced nodes, rms, by source. It is the rounding of the assembly and
#: of the direct solve, the same in size on every IEEE double platform but not
#: in realisation: each displaced mesh rounds differently, and so does each
#: CPU and solver. Measured on MN5 (MKL PARDISO, and NGSolve's sparse Cholesky
#: on the same nodes, which agree) as the scatter of the objective about a
#: polynomial fit along each direction: 1.1e-13 (on), 1.3e-13 (off), 6e-14
#: (oblique), about a direct solve's conditioning (~1e3 at order 3) times the
#: double epsilon. The line along edges, z-directed, barely couples to the
#: guide's TEM wave: its port waves are a small remainder and carry 3.7e-10
#: (2.6e-12 for its power).
DELTA = {"edges": 5e-10, "oblique": 1e-13, "on": 1.5e-13, "off": 1.5e-13}
#: The step of every node difference, m. A difference sum_k c_k f(x + k h d)
#: carries a round-off of at most L1 delta / h, with L1 the sum of |c_k| h:
#: 1.5 for the central five-point formula, 103 / 12 for the mean of the two
#: one-sided five-point formulas (the value at x cancels between the two
#: sides). Its truncation, w h^4 f^(5) with w = 1/30 (central) and 1/5 (one
#: side), falls as h^4 while the round-off grows as 1/h. At this step the
#: round-off bound is 2e-4 (central) and 1.3e-3 (one-sided) per unit objective
#: for delta = 1.5e-13, against derivatives of 1.3e3 to 3e7 per unit objective
#: along the gradient, and the truncation is up to 1e-7 of the derivative (see
#: `TRUNCATION`): the two balance near this step.
NODE_STEP = 1e-9
#: The sum of the formulas' absolute weights, times the step.
L1 = {"central": 1.5, "one-sided": 103 / 12}
#: The truncation of each formula at `NODE_STEP`, relative to the largest
#: derivative of the three directions: ten times the largest measured over the
#: twelve checks. It is a property of the objective, not of its rounding, so
#: the same on every platform. Measured on MN5 from the differences at four
#: times the step, where it dominates, times 4^-4 (the differences at h and
#: 4h follow h^4): 1e-7 for the central formula (the oblique line along the
#: gradient; 3.5e-8 for the sheet off the face planes, translated, which lies
#: 3.7e-8 m from the face plane z = 1 um, where its load stops being smooth)
#: and 6e-9 for the one-sided one (the sheet in a face plane, along the
#: gradient).
TRUNCATION = {"central": 1e-6, "one-sided": 6e-8}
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
#: its source and the walls it touches allow. The oblique line's is the
#: direction along the plates that keeps it farthest from passing through a
#: mesh edge, where its load is not smooth: it meets one after 8.9e-9 m of
#: motion. Along (0.6, 0, 0.8) it met one after 2.8e-9 m, so near the samples
#: (2e-9 m out) that the central difference was off by 1.4e-7 of the
#: derivative.
TRANSLATIONS = {
    "edges": (0.0, 0.0, 1.0),
    "oblique": (-0.96, 0.0, 0.28),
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
    """The mean of the two one-sided five-point derivatives along ``d``.

    The two formulas weigh the value at ``x`` by -25 and +25: it cancels.
    """
    f = {k: _value(objective, x + k * h * d) for k in (-4, -3, -2, -1, 1, 2, 3, 4)}
    w = {1: 48.0, 2: -36.0, 3: 16.0, 4: -3.0}
    return sum(c * (f[k] - f[-k]) for k, c in w.items()) / (24 * h)


@pytest.mark.parametrize("name", ["edges", "oblique", "on", "off"])
@pytest.mark.parametrize(
    ("kind", "source_fields"),
    [("power", True), ("waves", True), ("waves", False)],
    ids=["power", "waves", "waves-reciprocal"],
)
def test_node_gradients_of_a_current_meet_differences(
    guide, name, kind, source_fields, record_property
):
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
    formula = "one-sided" if name == "on" else "central"
    difference = _one_sided if name == "on" else _central
    got = np.array([float(np.sum(grad * v)) for v in directions])
    want = np.array([difference(objective, x0, v, NODE_STEP) for v in directions])
    # The same absolute gate on each direction: the round-off of a difference
    # does not shrink with its derivative, so a direction nearly orthogonal to
    # the gradient is held to the largest derivative's truncation. Three times
    # the round-off bound L1 delta / h: independent roundings of rms delta
    # give the formula an rms error of ||c||_2 delta / h (0.95 and 3.66
    # delta / h), so the gate is 4.7 (central) and 7 (one-sided) of it.
    scale = np.abs(want).max()
    gate = 3 * L1[formula] * DELTA[name] / NODE_STEP + TRUNCATION[formula] * scale
    error = np.abs(got - want)
    record_property("relative_errors", (error / scale).tolist())
    record_property("relative_gate", gate / scale)
    assert error.max() <= gate, (error / scale, gate / scale)
