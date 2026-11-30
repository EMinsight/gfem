r"""The electro-optic shift's derivative with respect to the electrostatic nodes.

An x-cut lithium niobate ridge on a film of the crystal, in oxide below and
air above, between a signal and a ground electrode on the film (both
excluded from the solves). The electrostatic model names the crystal's
interfaces: the ridge outline is held and the film's faces slide, so a
move of the signal electrode's inner wall (the gap) deforms the static
mesh around the crystal without changing its shape.

The static field is read at fixed points of the optical model's
tetrahedra. Its derivative with respect to the static nodes at those
points is the Eulerian one: the change of the coefficients through the
electrostatic solve, plus the change of :math:`-\nabla V` at a fixed point
while the element moves under it.

- With the coefficients held, the sampler alone (a fixed random linear
  functional of the field it reads, so no mode solve's round-off enters
  the difference) against a difference at a :math:`10^{-12}` m step on
  every node, at orders 1 to 3.
- The whole gap chain (morph, solve, sample) with the optical model on the
  static model's mesh, against a fourth-order difference at 2 nm. The
  points then stay in their tetrahedra, so the objective is smooth.
- Across meshes, an optical window whose crystal is the ridge alone: the
  held ridge's points cross no static face.
"""

import dataclasses

import electro_optic_cases as eo
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import thermal_cases as tc
from finite_differences import assert_gradient_matches, assert_keeps_cells

import gfem
from gfem import _probe
from gfem.shape import boundary_morph

FREQUENCY = eo.FREQUENCY
N_OX, LN_OPTICAL, LN_STATIC = eo.N_OX, eo.LN_OPTICAL, eo.LN_STATIC
R_LN, X_CUT = eo.R_LN, eo.X_CUT
#: One slab thickness for both meshes: the window's elements lie in the section's.
THICKNESS = 0.2e-6
HALF_GAP, WIDTH = 1.5, 0.9  # um
RIDGE = (-WIDTH / 2, 0.3, WIDTH / 2, 0.6, "ridge", 0.1)
SECTION = [
    (-4.0, 0.3, 4.0, 2.0, "air", None),
    (-4.0, -1.5, 4.0, 0.0, "box", None),
    (-4.0, 0.0, 4.0, 0.3, "film", 0.15),
    RIDGE,
    (HALF_GAP, 0.3, HALF_GAP + 1.5, 0.5, "signal", 0.15),
    (-HALF_GAP - 1.5, 0.3, -HALF_GAP, 0.5, "ground", 0.15),
]
WINDOW = [
    (-1.4, 0.3, 1.4, 1.4, "air", None),
    (-1.4, -1.0, 1.4, 0.0, "box", None),
    (-1.4, 0.0, 1.4, 0.3, "film", 0.15),
    RIDGE,
]
STEP = 2e-9  # m of wall motion
PROBLEM = gfem.Electrostatic(
    terminals={"s": ["signal_b", "signal_s"]}, ground=["ground_b", "ground_s"]
)


def _outline(x0, y0, x1, y1):
    def on(p):
        x, y = p[0], p[1]
        along_x = abs(x - x0) < 1e-9 or abs(x - x1) < 1e-9
        along_y = abs(y - y0) < 1e-9 or abs(y - y1) < 1e-9
        inside_x = x0 - 1e-9 <= x <= x1 + 1e-9
        inside_y = y0 - 1e-9 <= y <= y1 + 1e-9
        return (along_x and inside_y) or (along_y and inside_x)

    return on


def _electrode(name, x0, x1):
    return [
        (lambda p: abs(p[1] - 0.3) < 1e-9 and x0 < p[0] < x1, f"{name}_b"),
        (_outline(x0, 0.3, x1, 0.5), f"{name}_s"),
    ]


#: First match names an edge: the electrodes' feet, then the ridge outline,
#: then the film's other faces.
EDGES = [
    *_electrode("signal", HALF_GAP, HALF_GAP + 1.5),
    *_electrode("ground", -HALF_GAP - 1.5, -HALF_GAP),
    (_outline(*RIDGE[:4]), "ridge_s"),
    (lambda p: abs(p[1] - 0.3) < 1e-9 or abs(p[1]) < 1e-9, "film_s"),
]
#: The window's named edges: the ridge outline and the film's faces.
WINDOW_EDGES = EDGES[-2:]


def _ln(eps, tensor=R_LN):
    return gfem.Material(eps_r=eps, axes=X_CUT, electro_optic_tensor=tensor)


def _options(order):
    return gfem.SolverOptions(order=order, linear_solver="direct")


@pytest.fixture(scope="module")
def section(tmp_path_factory):
    path = tmp_path_factory.mktemp("electro_optic_gradient") / "section.msh"
    return tc.section(path, SECTION, 0.5, EDGES, thickness=THICKNESS)


@pytest.fixture(scope="module")
def static(section):
    crystal = gfem.Material(eps_r=LN_STATIC, axes=X_CUT)
    return gfem.Model(
        section,
        materials={
            "air": gfem.Material(),
            "box": gfem.Material(eps_r=3.9),
            "film": crystal,
            "ridge": crystal,
            "signal": gfem.Material(),
            "ground": gfem.Material(),
        },
        excluded={"em": ["signal", "ground"]},
    )


@pytest.fixture(scope="module")
def optical(section):
    """The optical model on the static model's mesh; the crystal: film and ridge."""
    crystal = _ln(LN_OPTICAL)
    return gfem.Model(
        section,
        materials={
            "air": gfem.Material(),
            "box": gfem.Material(eps_r=N_OX**2),
            "film": crystal,
            "ridge": crystal,
            "signal": gfem.Material(),
            "ground": gfem.Material(),
        },
        ports=[gfem.WavePort("p", "front")],
        excluded={"em": ["signal", "ground"]},
    )


@pytest.fixture(scope="module")
def window(tmp_path_factory):
    """An optical window on its own mesh: the crystal is the ridge alone.

    Its ridge outline and film faces are named, so the ridge walls can morph.
    """
    path = tmp_path_factory.mktemp("electro_optic_window") / "window.msh"
    mesh = tc.section(path, WINDOW, 0.4, WINDOW_EDGES, thickness=THICKNESS)
    return gfem.Model(
        mesh,
        materials={
            "air": gfem.Material(),
            "box": gfem.Material(eps_r=N_OX**2),
            "film": gfem.Material(eps_r=LN_OPTICAL, axes=X_CUT),
            "ridge": _ln(LN_OPTICAL),
        },
        ports=[gfem.WavePort("p", "front")],
    )


@pytest.fixture(scope="module")
def morph(static):
    """The signal electrode's inner wall along its normal, the ridge held."""

    def wall(x):
        return np.abs(x[:, 0] - HALF_GAP * 1e-6) < 1e-12

    return boundary_morph(static, "signal_s", where=wall, fixed=["ridge_s"])


def _shift(model, potential):
    shift = gfem.electro_optic_shift(model, potential, port="p", frequency=FREQUENCY)
    return shift.delta_n_eff_per_volt


def _gap_objective(static, morph, model, order=2, *, frozen=False):
    """The shift per volt with the signal wall moved by ``s`` m."""

    def objective(s):
        moved = static.replace(mesh=morph(s * jnp.ones(morph.n_params)))
        potential = gfem.solve(moved, PROBLEM, options=_options(order)).potential["s"]
        if frozen:
            # read the field at the moved coefficients, with the rows of the
            # mesh it was solved on held: the coefficients' path alone
            mesh = jax.lax.stop_gradient(potential.mesh)
            potential = dataclasses.replace(potential, mesh=mesh)
        return _shift(model, potential)

    return objective


@pytest.mark.parametrize("order", [1, 2, 3])
def test_the_sampler_alone_matches_a_difference_on_every_node(static, optical, order):
    from gfem.electro_optic import _static_field

    potential = gfem.solve(static, PROBLEM, options=_options(order)).potential["s"]
    structure = jax.tree_util.tree_structure(potential.mesh)
    mesh = optical.mesh
    crystal = np.concatenate([mesh.elements("film"), mesh.elements("ridge")])
    rng = np.random.default_rng(order)
    weights = jnp.asarray(rng.standard_normal((len(crystal), 3)))

    def objective(nodes):
        moved = jax.tree_util.tree_unflatten(structure, [nodes])
        field = dataclasses.replace(potential, mesh=moved)
        return jnp.sum(weights * _static_field(field, mesh, crystal, "test"))

    nodes = jnp.asarray(potential.mesh.nodes)
    # every node moves by about the step (a unit RMS per coordinate)
    directions = [rng.standard_normal(nodes.shape) for _ in range(2)]
    assert_gradient_matches(objective, nodes, directions, step=1e-12)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_the_samplers_points_match_a_difference_on_every_point(static, optical, order):
    """The kernel's ``points`` input, at fixed coefficients and nodes.

    Random coefficients, so the Hessian does not vanish by symmetry. Inside a
    tetrahedron :math:`E=-\\nabla V` is a polynomial of degree ``order - 1`` in
    the position, so for orders up to 5 the fourth-order difference has no
    truncation error, and only round-off ``eps |E| / h`` remains: with
    ``|E| ~ 1e6`` V/m (unit coefficients on a micrometre mesh), ``h = 1e-12`` m
    and ``|H| ~ 1e12`` V/m^2 that is ``1e-10 / 1e-12 = 1e2`` against ``1e12``, about
    ``1e-10`` relative before the evaluation's own tens of ulps (measured
    up to ``6e-8``), under the ``1e-6`` gate. At order 1 the field is constant in
    each tetrahedron: the cotangent is exactly zero, and the difference is round-off
    alone (bounded in the test).
    """
    from gfem import _probe
    from gfem._adjoint.measure import measure
    from gfem._engine.electro_optic import StaticFieldKernel

    potential = gfem.solve(static, PROBLEM, options=_options(order)).potential["s"]
    rng = np.random.default_rng(10 + order)
    potential = dataclasses.replace(
        potential,
        coefficients=jnp.asarray(rng.standard_normal(potential.coefficients.shape)),
    )
    mesh = optical.mesh
    crystal = np.concatenate([mesh.elements("film"), mesh.elements("ridge")])
    bary, w = _probe.engine().tetrahedron_rule(max(order - 1, 0))
    corners = np.asarray(mesh.nodes)[np.asarray(mesh.tetrahedra)[crystal]]
    points = np.einsum("qk,nkd->nqd", bary, corners).reshape(-1, 3)
    kernel = StaticFieldKernel(
        potential.mesh._topology,
        _probe.layout(potential),
        points,
        w,
    )
    weights = jnp.asarray(rng.standard_normal((len(crystal), 3)))

    def field(q):
        inputs = {
            "coefficients": potential.coefficients,
            "nodes": potential.mesh.nodes,
            "points": q.reshape(-1, 3),
        }
        return measure(kernel, inputs)["field"]

    def objective(q):
        return jnp.sum(weights * field(q))

    p = jnp.asarray(points.ravel())
    step = 1e-12
    directions = [rng.standard_normal(p.shape) for _ in range(2)]
    directions = [d / np.linalg.norm(d) for d in directions]
    for d in directions:
        assert_keeps_cells(
            potential, lambda q: q.reshape(-1, 3), np.asarray(p), d, step
        )
    grad = jax.grad(objective)(p)
    if order == 1:
        assert not np.asarray(grad).any()
        # Round-off only. Each field component is a few ulps off (k <= 32: the
        # inverse Jacobian, a dot with the coefficients, the weighted mean), a
        # difference of two evaluations over 2 h, summed over the terms:
        # |fd| <= k eps sum|weights * E| / h.
        total = float(jnp.sum(jnp.abs(weights * field(p))))
        for d in directions:
            fd = (objective(p + step * d) - objective(p - step * d)) / (2 * step)
            assert abs(float(fd)) <= 32 * np.finfo(float).eps * total / step
        return
    assert_gradient_matches(objective, p, directions, step=step, grad=grad)


def test_the_gap_chain_on_one_mesh_matches_a_difference(static, optical, morph):
    objective = _gap_objective(static, morph, optical)
    grad = jax.grad(objective)(0.0)
    assert_gradient_matches(objective, 0.0, [1.0], step=STEP, grad=grad)
    # the element's motion under the fixed points carries a large share: the
    # coefficients' path alone misses it
    rows_held = jax.grad(_gap_objective(static, morph, optical, frozen=True))(0.0)
    assert abs(float(rows_held) - float(grad)) > 0.1 * abs(float(grad))


def test_the_held_ridge_through_a_window_matches_a_difference(static, window, morph):
    objective = _gap_objective(static, morph, window)
    assert_gradient_matches(objective, 0.0, [1.0], step=STEP)


def test_jit_and_vmap_of_the_gap_gradient_match_a_loop(static, optical, morph):
    grad = jax.grad(_gap_objective(static, morph, optical))
    walls = jnp.array([0.0, 1e-9])
    looped = np.array([float(grad(s)) for s in walls])
    np.testing.assert_allclose(np.asarray(jax.vmap(grad)(walls)), looped, rtol=1e-9)
    np.testing.assert_allclose(float(jax.jit(grad)(walls[0])), looped[0], rtol=1e-9)


def _walls(half):
    """The ridge's two side walls (|x| = ``half`` um), for a width morph."""
    return lambda x: np.abs(np.abs(x[:, 0]) - half * 1e-6) < 1e-12


@pytest.fixture(scope="module")
def width_morph(static):
    """The static mesh's ridge walls outward, the electrodes held."""
    return boundary_morph(
        static,
        "ridge_s",
        where=_walls(WIDTH / 2),
        grows="ridge",
        fixed=["signal_s", "ground_s"],
    )


def _widened(morph, s):
    """The mesh with the ridge ``s`` m wider (each wall moves by ``s / 2``)."""
    return morph(0.5 * s * jnp.ones(morph.n_params))


def _width_objective(static, width_morph, optical, window_morph=None, order=2):
    """The shift per volt, the ridge ``s`` m wider in the meshes ``morph`` moves.

    The optical model is on the static mesh itself, or on the window moved by
    ``window_morph``.
    """

    def objective(s):
        moved = static.replace(mesh=_widened(width_morph, s))
        potential = gfem.solve(moved, PROBLEM, options=_options(order)).potential["s"]
        if window_morph is None:
            model = optical.replace(mesh=moved.mesh)
        else:
            model = optical.replace(mesh=_widened(window_morph, s))
        return _shift(model, potential)

    return objective


def test_the_width_on_one_mesh_matches_a_difference(static, optical, width_morph):
    # One array moves the static mesh and the optical model's (the same mesh).
    # The points stay in their tetrahedra, so the objective is smooth: the
    # fourth-order difference at the wall step of 2 nm is off by 2e-9 (4e-9 at
    # 4 nm, 2e-8 at 1 nm: truncation and the threaded factorization's 1e-12
    # round-off over h), under the 1e-6 gate.
    objective = _width_objective(static, width_morph, optical)
    assert_gradient_matches(objective, 0.0, [1.0], step=STEP)


def test_the_width_through_a_window_and_the_static_mesh_matches_a_difference(
    static, window, width_morph
):
    # Both meshes widen the ridge together; the window's sampling points,
    # located in the moved static mesh, cross a face of it at larger steps
    # (the objective then jumps: ~1e-3 to 1e-2 scatter), so the step is the
    # largest at which assert_keeps_cells finds no point leaving its static
    # tetrahedron at +-2h, 0.25 nm. There the difference is smooth. Truncation
    # h^4 J^(5)/30 is below 1e-12 at that scale (the measured errors are
    # 3e-12 at 0.25 nm, 1e-11 at 0.5 nm and 4e-11 at 0.1 nm: round-off
    # grows as 1/h, 1.5 delta / (h L) with delta = 1e-12 of the threaded static
    # factorization and L = 6e-7 m the scale of the objective, ~5e-10 at worst).
    # The project's 1e-6 gate holds with margin, where the plan allowed 1e-5.
    morph = boundary_morph(
        window,
        "ridge_s",
        where=_walls(WIDTH / 2),
        grows="ridge",
        sliding_ports=["p"],
    )
    objective = _width_objective(static, width_morph, window, morph)
    step = 2.5e-10
    crystal = window.mesh.elements("ridge")
    potential = gfem.solve(static, PROBLEM, options=_options(2)).potential["s"]
    bary, _ = _probe.engine().tetrahedron_rule(max(potential.order - 1, 0))

    def points(s):
        nodes = np.asarray(_widened(morph, s).nodes)
        corners = nodes[np.asarray(window.mesh.tetrahedra)[crystal]]
        return np.einsum("qk,nkd->nqd", bary, corners).reshape(-1, 3)

    assert_keeps_cells(
        potential,
        points,
        0.0,
        1.0,
        step,
        mesh_of=lambda s: _widened(width_morph, s),
    )
    assert_gradient_matches(objective, 0.0, [1.0], step=step)
