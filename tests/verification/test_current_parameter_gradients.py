r"""Gradients of a current's own parameters against differences.

The guide of `test_current_gradients` (a PEC/PMC parallel-plate guide of
section :math:`0.3 \times 0.3` um and length 2 um, a wave port at each end,
order 3, :math:`h = 0.1` um) with the mesh fixed. For each source the
gradient by

- the amplitude (``current``: the real and imaginary directions, ``density``:
  the tangent components, both parts),
- the position (``start``, ``end``, ``corner``: the components that keep the
  source in the guide)

of the emitted power (solved fields) and of the port waves, solved
(``source_fields=True``) and by reciprocity (``source_fields=False``), is
compared with the fourth-order central difference along each leaf; a sheet in
a face plane of the mesh takes the mean of the two one-sided differences, as
its derivative is the mean of the one-sided ones (a sheet entering the element
on the side the sheet moves away from).

The translation identity ties the position leaves to the node gradients: moving
every node by :math:`d` is moving the source by :math:`-d` relative to the
mesh, so the node gradient summed over a uniform translation equals minus the
sum of the position gradients (start and end, or the corner).

The adaptive sweep refuses these gradients (a unit test).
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


#: The step of a position difference, m. The objectives are normalised to 1 at
#: the design and their solves carry a relative error delta, measured at 3e-14
#: (the largest error of a central difference below, 2.7e-4 at this step, is
#: 1.5 delta / h) and taken as 1e-13 here (a direct solve of conditioning ~1e3
#: at order 3 times the double-precision epsilon is 2e-13 at worst). The
#: five-point formula's round-off is then 1.5 delta / h = 5e-4 per unit
#: objective at h = 3e-10 m. Its truncation h^4 f^(5) / 30 is, for a scale of
#: variation of the load of about 5e-8 m (a step of 1e-9 left a relative error
#: of 6e-9 on the derivative along a line's axis, which (h/l)^4 / 30 gives for
#: l = 5e-8), 4e-11 of the derivative here.
POSITION_STEP = 3e-10
#: The step of an amplitude difference (A or A/m): the objective is a
#: polynomial of degree 2 in the amplitude (the power) or of degree 1 (the
#: waves' projection), which the five-point formula differentiates without
#: truncation, so the step only has to lift the difference above round-off:
#: 1.5 delta / h = 1.5e-12 at h = 0.1.
AMPLITUDE_STEP = 0.1
#: The relative error of a solved objective, see `POSITION_STEP`.
DELTA = 1e-13
#: Absolute gate on a derivative of an objective normalised to 1: three times
#: the round-off of the difference, ``L1 delta / h`` with ``L1`` the sum of the
#: absolute weights of its formula times h: 1.5 for the five-point central
#: formula and 128 / 12 for the one-sided one (a sheet in a face plane, the
#: mean of two sides). The truncation (4e-11 of the derivative for a position,
#: none for an amplitude) is in the relative term.
ROUNDOFF = {
    "central": 3 * 1.5 * DELTA / POSITION_STEP,
    "one-sided": 3 * (128 / 12) * DELTA / POSITION_STEP,
    "amplitude": 3 * 1.5 * DELTA / AMPLITUDE_STEP,
}
#: Relative gate on a derivative: 250 times the truncation of the step above,
#: for the unknown scale of variation across element faces.
RTOL = 1e-8
#: Relative gate of the translation identity, against the largest of the three
#: components: both sides are the same derivative from two code paths. The
#: node gradient's operator terms cancel over a uniform translation, so the
#: two agree to the solver's error delta times the ratio of the node terms'
#: size to the result: the node terms of this guide are up to ~1e4 per unit
#: objective, the result of a sheet in a face plane is ~1 (and the largest
#: measured difference is 2e-9 of it, 1e-12 to 1e-9 for the other sources),
#: so delta * 1e4 = 1e-9; the gate is 10 times that.
TRANSLATION_RTOL = 1e-8

SIDES = {
    "on": ((0.2 * UM, 0.0, 0.0), (0.0, 0.2 * UM, 0.0)),
    "off": ((A * UM, 0.0, 0.0), (0.0, B * UM, 0.0)),
}
#: Each source's parameters: ``(kind, p0)``, ``p`` = ``start, end, re, im`` of
#: a line or ``corner, re(K), im(K)`` of a sheet.
DESIGN = {
    # along the grid's y edges at (x, z) = (0.1, 0.5) um, edge middle to edge
    # middle: a z-directed line would not couple to the guide's TEM wave, and
    # its port waves would be round-off
    "edges": (
        "line",
        [0.1 * UM, 0.05 * UM, 0.5 * UM, 0.1 * UM, 0.25 * UM, 0.5 * UM, 0.8, -0.3],
    ),
    "oblique": (
        "line",
        [0.11 * UM, 0.0, 0.43 * UM, 0.17 * UM, B * UM, 0.59 * UM, 0.8, -0.3],
    ),
    # in the grid's plane z = 0.7 um (off the guide's centre, where the waves
    # of the two ports would cancel), inside the guide's section
    "on": ("sheet", [0.05 * UM, 0.05 * UM, 0.7 * UM, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
    # off every face plane of the grid, across the section
    "off": ("sheet", [0.0, 0.0, 1.037 * UM, 0.0, 0.6, 0.0, 0.0, -0.8, 0.0]),
}
#: The components of ``p`` the checks move, by source: those that keep the
#: source in the guide (an end on a plate slides along it, a sheet across
#: the section stays across it), and the line along edges slides along them;
#: the normal component of a density is not a tangent current.
MOVED = {
    "edges": {"start.y": 1, "end.y": 4, "current.re": 6, "current.im": 7},
    "oblique": {
        "start.x": 0,
        "start.z": 2,
        "end.x": 3,
        "end.z": 5,
        "current.re": 6,
        "current.im": 7,
    },
    "on": {
        "corner.x": 0,
        "corner.y": 1,
        "corner.z": 2,
        "density.re.x": 3,
        "density.re.y": 4,
        "density.im.x": 6,
        "density.im.y": 7,
    },
    "off": {
        "corner.z": 2,
        "density.re.x": 3,
        "density.re.y": 4,
        "density.im.x": 6,
        "density.im.y": 7,
    },
}


@pytest.fixture(scope="module")
def guide(tmp_path_factory):
    mesh = gfem.Mesh.from_gmsh(_guide(tmp_path_factory.mktemp("guide") / "guide.msh"))
    return gfem.Model(
        mesh,
        materials={"air": gfem.Material()},
        boundaries=[gfem.PEC("plate")],
        ports=[gfem.WavePort("end1", "end1"), gfem.WavePort("end2", "end2")],
    )


def _source(name, p):
    kind, _ = DESIGN[name]
    if kind == "line":
        return gfem.LineCurrent(
            name, start=p[0:3], end=p[3:6], current=p[6] + 1j * p[7]
        )
    return gfem.SurfaceCurrent(
        name, corner=p[0:3], sides=SIDES[name], density=p[3:6] + 1j * p[6:9]
    )


def _result(model, name, p, *, source_fields):
    problem = gfem.Driven(
        fsc.F0, excite=(), sources=_source(name, p), source_fields=source_fields
    )
    return gfem.solve(model, problem, options=OPTIONS)


def _scales(model, name):
    """The power (W) and the port waves of the design: the objectives' references."""
    p0 = np.array(DESIGN[name][1])
    result = _result(model, name, p0, source_fields=True)
    return (
        float(result.emitted_power[name][0]),
        np.asarray(result.port_waves),
    )


def _waves(result, reference):
    """The waves' projection on the design's, 1 at the design.

    It follows the phase of the waves, which a sheet's magnitude does not (a
    sheet across the guide emits the same power wherever it sits along it).
    """
    ref = jnp.asarray(reference)
    return jnp.real(jnp.sum(jnp.conj(ref) * result.port_waves)) / jnp.sum(
        jnp.abs(ref) ** 2
    )


def _objective(model, name, kind, *, source_fields):
    scale = _scales(model, name)

    def objective(p):
        result = _result(model, name, p, source_fields=source_fields)
        if kind == "power":
            return result.emitted_power[name][0] / scale[0]
        return _waves(result, scale[1])

    return objective


def _value(objective, p):
    return float(jnp.real(_alone(objective, jnp.asarray(p))))


def _central(objective, p, i, h):
    f = []
    for k in (-2, -1, 1, 2):
        q = np.array(p, float)
        q[i] += k * h
        f.append(_value(objective, q))
    return (8 * (f[2] - f[1]) - (f[3] - f[0])) / (12 * h)


def _one_sided(objective, p, i, h):
    """The mean of the two one-sided five-point derivatives along component ``i``."""
    w = np.array([-25.0, 48.0, -36.0, 16.0, -3.0]) / (12 * h)

    def side(sign):
        f = []
        for k in range(5):
            q = np.array(p, float)
            q[i] += sign * k * h
            f.append(_value(objective, q))
        return sign * (w @ np.array(f))

    return (side(1) + side(-1)) / 2


CASES = [
    ("power", True),
    ("waves", True),
    ("waves", False),
]
IDS = ["power", "waves", "waves-reciprocal"]


@pytest.mark.parametrize("name", list(DESIGN))
@pytest.mark.parametrize(("kind", "source_fields"), CASES, ids=IDS)
def test_current_parameter_gradients_meet_differences(guide, name, kind, source_fields):
    objective = _objective(guide, name, kind, source_fields=source_fields)
    p0 = np.array(DESIGN[name][1], float)
    grad = np.asarray(_alone(jax.grad(objective), jnp.asarray(p0)))
    worst = {}
    for label, i in MOVED[name].items():
        amplitude = label.startswith(("current", "density"))
        h = AMPLITUDE_STEP if amplitude else POSITION_STEP
        sheet_on_face = name == "on" and not amplitude
        difference = _one_sided if sheet_on_face else _central
        want = difference(objective, p0, i, h)
        error = abs(grad[i] - want)
        formula = (
            "amplitude" if amplitude else ("one-sided" if sheet_on_face else "central")
        )
        gate = ROUNDOFF[formula] + RTOL * abs(want)
        worst[label] = (error, gate, grad[i], want)
        assert error <= gate, (label, worst[label])
    # the derivatives are not all trivially zero
    assert max(abs(v[3]) for v in worst.values()) > 0


@pytest.mark.parametrize("name", ["edges", "oblique", "on", "off"])
@pytest.mark.parametrize(
    ("kind", "source_fields"),
    [("power", True), ("waves", False)],
    ids=["power", "waves-reciprocal"],
)
def test_translating_every_node_is_minus_moving_the_source(
    guide, name, kind, source_fields
):
    scale = _scales(guide, name)
    mesh = guide.mesh
    x0 = jnp.asarray(mesh.nodes)
    p0 = jnp.asarray(DESIGN[name][1], float)

    def objective(x, p):
        moved = guide.replace(mesh=mesh.with_nodes(x))
        result = _result(moved, name, p, source_fields=source_fields)
        if kind == "power":
            return result.emitted_power[name][0] / scale[0]
        return _waves(result, scale[1])

    gx, gp = _alone(lambda xp: jax.grad(objective, argnums=(0, 1))(*xp), (x0, p0))
    by_nodes = np.asarray(gx).sum(axis=0)
    gp = np.asarray(gp)
    by_source = -(gp[0:3] + gp[3:6]) if DESIGN[name][0] == "line" else -gp[0:3]
    scale_of = np.abs(by_source).max()
    assert scale_of > 0
    assert np.abs(by_nodes - by_source).max() <= TRANSLATION_RTOL * scale_of


def test_a_complex_current_has_both_directions(guide):
    # jax.grad of a real objective by a complex input is d/dRe - i d/dIm
    name = "oblique"
    objective = _objective(guide, name, "power", source_fields=True)
    p0 = np.array(DESIGN[name][1], float)

    def of_current(z):
        q = jnp.asarray(p0).at[6].set(jnp.real(z)).at[7].set(jnp.imag(z))
        return objective(q)

    z0 = complex(p0[6], p0[7])
    got = complex(_alone(jax.grad(of_current), jnp.asarray(z0)))
    re = _central(objective, p0, 6, AMPLITUDE_STEP)
    im = _central(objective, p0, 7, AMPLITUDE_STEP)
    gate = ROUNDOFF["amplitude"] + RTOL * max(abs(re), abs(im))
    assert abs(got.real - re) <= gate
    assert abs(-got.imag - im) <= gate
