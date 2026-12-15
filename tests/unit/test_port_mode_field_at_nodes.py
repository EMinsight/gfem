r"""Point reads of a port mode field under traced node coordinates.

At a fixed point :math:`p` the field is :math:`W(x)\,v`: `PortModeField.at`
adds to the value the Lie derivative of the basis along the P1 motion of the
section's nodes, so that the derivative at fixed DOFs is exact. Two checks:

* the term alone, with the DOF vector held (``stop_gradient``), against central
  differences of the point value on a rebuilt host space, for the real and the
  imaginary part and for :math:`|E|^2` (this is where the phase dependent
  parts of a point value can be checked: the solved vector's own phase is
  refused under node gradients);
* the whole read, a phase invariant of the solved field, against central
  differences over moved nodes with a fresh solve each.

Planar port (3D) and line port (2D); a point at the centre of an element and
one near its edge.
"""

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gfem
from gfem._engine.line_mode import LineModeSpace
from gfem._engine.port_mode import PortModeSpace
from gfem._mode_overlap import _vector
from gfem.results import PortModeField

DATA = Path(__file__).parent / "data"
LINE_DATA = Path(__file__).parents[2] / "docs" / "tutorials" / "data"

# --- planar port -------------------------------------------------------------------

F = 16e9
OPTIONS = gfem.SolverOptions(order=2)
SLAB = gfem.Mesh.from_gmsh(DATA / "slab_waveguide.msh", length_unit="mm")


def slab_solve(nodes):
    model = gfem.Model(
        SLAB,
        materials={"slab": gfem.Material(eps_r=4.0), "air": gfem.Material()},
        boundaries=[gfem.PEC("walls")],
        ports=[gfem.WavePort("p1", "port1")],
    )
    model = model.replace(mesh=model.mesh.with_nodes(nodes))
    return gfem.solve(model, gfem.PortMode("p1", [F]), options=OPTIONS)


SLAB_NODES = np.asarray(SLAB.nodes, float)


@pytest.fixture(scope="module")
def slab_section():
    """The planar port's section, solved once for the module."""
    return slab_solve(jnp.asarray(SLAB_NODES)).e_field._space.section


def triangle_points(section, spots):
    """Global points (m) at barycentric ``spots`` ``(triangle, weights)``."""
    local = np.array(
        [
            np.asarray(w) @ section.points[np.asarray(section.triangles)[k]]
            for k, w in spots
        ]
    )
    return (section.origin + local @ section.frame[:2]) * section.scale


# a centroid, a point 5 % of the height from an edge, and one close to a vertex
@pytest.fixture(scope="module")
def slab_points(slab_section):
    return triangle_points(
        slab_section,
        [(5, [1 / 3] * 3), (9, [0.5, 0.45, 0.05]), (12, [0.9, 0.05, 0.05])],
    )


# one weight row per point of `slab_points`
WEIGHT = np.random.default_rng(11).uniform(0.5, 1.5, (3, 3))


def slab_motion(section):
    """A random in-plane motion (m) of the port face's nodes, and its edge (m)."""
    used = np.unique(np.asarray(SLAB.triangles)[section.faces])
    local = np.random.default_rng(3).standard_normal((len(used), 2))
    v = np.zeros_like(SLAB_NODES)
    v[used] = local @ section.frame[:2] * section.scale
    tri = section.points[np.asarray(section.triangles)]
    edge = np.min(np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)) * section.scale
    return v, edge


def slab_point_value(section, vector, nodes, points):
    """``(n_points, 3)`` the host value at ``points`` of ``vector`` on moved nodes.

    The space is rebuilt on the section's points at ``nodes`` in the base
    frame (the frame and origin are those of the base section), at the same
    DOFs: the quantity whose node derivative the point read claims.
    """
    used = np.unique(np.asarray(SLAB.triangles)[section.faces])
    moved = (nodes[used] - SLAB_NODES[used]) / section.scale @ section.frame[:2].T
    space = PortModeSpace(
        dataclasses.replace(section, points=section.points + moved),
        OPTIONS.order,
        geometry=True,
    )
    local, _ = section.to_local(points)
    return space.evaluate(vector, local)[0] @ section.frame


def test_the_planar_lie_term_matches_a_central_difference_of_the_point_value(
    slab_section, slab_points
):
    v, edge = slab_motion(slab_section)
    held = _vector(slab_solve(jnp.asarray(SLAB_NODES)).e_field)[0]
    vector = np.asarray(held)

    def read(nodes):
        field = slab_solve(nodes).e_field
        fixed = PortModeField._on_vector(
            field._port,
            field._locate,
            jax.lax.stop_gradient(field._vector),
            traced_nodes=True,
            motion=field._motion,
        )
        return fixed.at(slab_points)[0]

    # central difference: the point value is a smooth (rational) function of
    # the motion with a scale of one element edge, so the truncation is
    # $(h/\ell)^2/6 \approx 2 \cdot 10^{-9}$ at $h = 10^{-4}\ell$; the
    # round-off is $10^{-16}/(h/\ell) = 10^{-12}$. The gate leaves two decades.
    h = 1e-4 * edge
    plus = slab_point_value(slab_section, vector, SLAB_NODES + h * v, slab_points)
    minus = slab_point_value(slab_section, vector, SLAB_NODES - h * v, slab_points)
    fd = (plus - minus) / (2 * h)
    scale = np.abs(fd).max()

    base = slab_point_value(slab_section, vector, SLAB_NODES, slab_points)
    for f, ref, value in (
        (jnp.real, fd.real, base.real),
        (jnp.imag, fd.imag, base.imag),
    ):
        # the value is exact: the term is zero where the nodes are (same
        # basis evaluation on the same space, to round-off of the sum)
        got_value, got = jax.value_and_grad(
            lambda nodes, f=f: jnp.sum(f(read(nodes)) * WEIGHT)
        )(jnp.asarray(SLAB_NODES))
        assert float(got_value) == pytest.approx(
            float(np.sum(value * WEIGHT)),
            abs=1e-12 * np.abs(vector).max() * WEIGHT.sum(),
        )
        assert float(jnp.sum(got * v)) == pytest.approx(
            float(np.sum(ref * WEIGHT)), abs=1e-6 * scale * np.abs(WEIGHT).sum()
        )
    got = jax.grad(lambda nodes: jnp.sum(jnp.abs(read(nodes)) ** 2 * WEIGHT))(
        jnp.asarray(SLAB_NODES)
    )
    ref = np.sum(WEIGHT * (np.abs(plus) ** 2 - np.abs(minus) ** 2)) / (2 * h)
    assert float(jnp.sum(got * v)) == pytest.approx(ref, rel=1e-6)


def test_a_planar_point_read_matches_a_central_difference_over_fresh_solves(
    slab_section, slab_points
):
    v, edge = slab_motion(slab_section)

    def objective(nodes):
        field = slab_solve(nodes).e_field
        return jnp.sum(jnp.abs(field.at(slab_points)) ** 2 * WEIGHT)

    got = float(jnp.sum(jax.grad(objective)(jnp.asarray(SLAB_NODES)) * v))
    # fourth-order central difference: the truncation is $(h/\ell)^4 \sim
    # 10^{-12}$ at $h = 10^{-3}\ell$ and the noise of the solve over $h/\ell$
    # is $10^{-10}$ to $10^{-8}$; the gate leaves two decades. The points stay
    # in their elements: the nearest is 0.05 of an element's height from an
    # edge, and the motion is at most $4 \cdot 10^{-3}$ edges.
    h = 1e-3 * edge
    f = [float(objective(jnp.asarray(SLAB_NODES + t * h * v))) for t in (2, 1, -1, -2)]
    fd = (-f[0] + 8 * f[1] - 8 * f[2] + f[3]) / (12 * h)
    assert got == pytest.approx(fd, rel=1e-6)


# --- line port ---------------------------------------------------------------------

LINE_F = 50e9
LINE_OPTIONS = gfem.SolverOptions(order=3)
LINE = gfem.Mesh.from_gmsh(LINE_DATA / "line2d.msh", length_unit="mm")
LINE_NODES = np.asarray(LINE.nodes, float)


LINE_MODEL = gfem.Model(
    LINE,
    materials={"feed": gfem.Material(eps_r=4.0), "design": gfem.Material(eps_r=4.0)},
    ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
)
LINE_PROBLEM = gfem.PortMode("p1", [LINE_F], polarization="Ez")


def line_solve():
    """The concrete solve of the line port, on the imported nodes."""
    return gfem.solve(LINE_MODEL, LINE_PROBLEM, options=LINE_OPTIONS)


def line_field(nodes, vector):
    """The field of the fixed ``vector`` on a rule whose node coordinates are ``nodes``.

    The fixed vector isolates the read's own node term (the Lie term of the
    basis), which a full solve's gradient adds to the derivative of the DOFs:
    the traced field is assembled from the rule that locates and moves it.
    """
    from gfem._sweep.port_mode import PortModeRule

    model = LINE_MODEL.replace(mesh=LINE.with_nodes(nodes))
    rule = PortModeRule(model, LINE_PROBLEM, LINE_OPTIONS)
    return PortModeField._on_vector(
        "p1",
        rule._locate,
        jnp.asarray(vector)[None],
        quantity="Ez",
        traced_nodes=True,
        motion=rule._node_motion,
    )


@pytest.fixture(scope="module")
def line_section():
    """The line port's section, solved once for the module."""
    return line_solve().e_field._space.section


@pytest.fixture(scope="module")
def line_points(line_section):
    """Global points (m): a segment centre and one 5 % from a segment end."""
    section = line_section
    seg = np.asarray(section.segments)
    t = [
        section.points[seg[2]] @ [0.5, 0.5],
        section.points[seg[4]] @ [0.95, 0.05],
    ]
    return section.to_global(np.array(t))


def line_motion(section):
    """A random motion (m) of the line's nodes along the line, and its segment (m)."""
    used = np.unique(np.asarray(LINE._topology.surface_elements)[section.faces])
    along = np.random.default_rng(4).standard_normal(len(used))
    v = np.zeros_like(LINE_NODES)
    v[used] = along[:, None] * section.frame[0] * section.scale
    edge = np.min(np.diff(np.sort(section.points))) * section.scale
    return v, edge


def line_point_value(section, vector, nodes, points):
    used = np.unique(np.asarray(LINE._topology.surface_elements)[section.faces])
    moved = (nodes[used] - LINE_NODES[used]) / section.scale @ section.frame[0]
    space = LineModeSpace(
        dataclasses.replace(section, points=section.points + moved),
        LINE_OPTIONS.order,
        "Ez",
    )
    local, _ = section.to_local(points)
    return space.evaluate(vector, local)[0]


def test_the_line_lie_term_matches_a_central_difference_of_the_point_value(
    line_section, line_points
):
    v, edge = line_motion(line_section)
    space = line_solve().e_field._space
    ndof = space.space.ndof
    rng = np.random.default_rng(6)
    vector = rng.standard_normal(ndof) + 1j * rng.standard_normal(ndof)
    weight = np.array([1.3, 0.7])

    def read(nodes):
        return line_field(nodes, vector).at(line_points)[0]

    # central difference of the point value at fixed DOFs: the value is a
    # smooth function of the motion with a scale of one segment, so the
    # truncation is $(h/\ell)^2/6 \approx 2 \cdot 10^{-9}$ at $h = 10^{-4}\ell$
    # and the round-off $10^{-16}/(h/\ell) = 10^{-12}$: two decades of margin
    h = 1e-4 * edge
    plus = line_point_value(line_section, vector, LINE_NODES + h * v, line_points)
    minus = line_point_value(line_section, vector, LINE_NODES - h * v, line_points)
    fd = (plus - minus) / (2 * h)
    scale = np.abs(fd).max()
    base = line_point_value(line_section, vector, LINE_NODES, line_points)
    for f, ref, value in (
        (jnp.real, fd.real, base.real),
        (jnp.imag, fd.imag, base.imag),
    ):
        got_value, got = jax.value_and_grad(
            lambda nodes, f=f: jnp.sum(f(read(nodes)) * weight)
        )(jnp.asarray(LINE_NODES))
        assert float(got_value) == pytest.approx(
            float(np.sum(value * weight)),
            abs=1e-12 * np.abs(vector).max() * weight.sum(),
        )
        assert float(jnp.sum(got * v)) == pytest.approx(
            float(np.sum(ref * weight)), abs=1e-6 * scale * weight.sum()
        )
    got = jax.grad(lambda nodes: jnp.sum(jnp.abs(read(nodes)) ** 2 * weight))(
        jnp.asarray(LINE_NODES)
    )
    ref = np.sum(weight * (np.abs(plus) ** 2 - np.abs(minus) ** 2)) / (2 * h)
    assert float(jnp.sum(got * v)) == pytest.approx(ref, rel=1e-6)


def test_a_traced_line_solve_reads_the_field_at_a_point_with_its_node_derivative():
    r"""The whole solve, end to end: gradient against a central difference.

    A point reading :math:`|E_z|^2` of the line mode over a motion of the
    line's nodes along it, with a fresh solve at each sample. The motion is
    the smooth profile :math:`s + 0.3\sin(\pi s)` of the line's coordinate
    :math:`s` scaled to :math:`[0, 1]`, at most
    :math:`10^{-3}` of the shortest segment (truncation :math:`(h/\ell)^4
    \sim10^{-12}`, solve noise over :math:`h/\ell` about :math:`10^{-9}`; the
    gate is :math:`10^{-6}`).
    """
    section = line_solve().e_field._space.section
    seg = np.asarray(section.segments)
    point = section.to_global(np.array([section.points[seg[3]] @ [0.4, 0.6]]))
    used = np.unique(np.asarray(LINE._topology.surface_elements)[section.faces])
    t = section.points
    s = (t - t.min()) / np.ptp(t)
    profile = s + 0.3 * np.sin(np.pi * s)
    v = np.zeros_like(LINE_NODES)
    v[used] = profile[:, None] * section.frame[0] * section.scale
    h = 1e-3 * np.min(np.diff(np.sort(t))) * section.scale

    def objective(nodes):
        model = LINE_MODEL.replace(mesh=LINE.with_nodes(nodes))
        mode = gfem.solve(
            model,
            gfem.PortMode("p1", [LINE_F], polarization="Ez"),
            options=gfem.SolverOptions(order=3, port_mode_tolerance=1e-12),
        )
        return jnp.sum(jnp.abs(mode.e_field.at(point)) ** 2)

    got = float(jnp.sum(jax.grad(objective)(jnp.asarray(LINE_NODES)) * v))
    f = [float(objective(jnp.asarray(LINE_NODES + k * h * v))) for k in (2, 1, -1, -2)]
    fd = (-f[0] + 8 * f[1] - 8 * f[2] + f[3]) / (12 * h)
    assert got == pytest.approx(fd, rel=1e-6)
