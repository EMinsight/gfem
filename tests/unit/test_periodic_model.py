"""`gfem.Periodic` on a model: node pairing, build checks, wave vectors, job files.

The meshes are the periodic cells of tests/periodic_cases.py (mm), or
`structured_meshes.periodic_cell` variants that break one condition of a
periodic pair each.
"""

import json
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest
import scipy.constants as const
import structured_meshes as sm

import gfem

MM = 1e-3


@pytest.fixture(scope="module")
def c2_mesh(tmp_path_factory):
    return pc.c2_mesh(tmp_path_factory.mktemp("c2"))


@pytest.fixture(scope="module")
def c4_mesh(tmp_path_factory):
    return pc.c4_mesh(tmp_path_factory.mktemp("c4"))


def _cell(tmp_path, cell, name="cell"):
    path = sm.write_msh22(tmp_path / f"{name}.msh", cell)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _box(size=(10.0, 7.0, 1.0), cells=(4, 3, 1), **kwargs):
    edges = tuple(np.linspace(0, s, n + 1) for s, n in zip(size, cells, strict=True))
    return sm.periodic_cell(edges, **kwargs)


def _model(mesh, boundaries, **kwargs):
    materials = kwargs.pop("materials", {"cell": gfem.Material()})
    return gfem.Model(mesh, materials=materials, boundaries=boundaries, **kwargs)


def _x_pair():
    return gfem.Periodic(("x_min", "x_max"))


# --- pairing on the C2 and C4 cells ------------------------------------------------


def test_a_gmsh_set_periodic_mesh_pairs_node_for_node():
    # an unstructured mesh: gmsh copied x_min onto x_max and y_min onto y_max
    mesh = pc.c2_gmsh_mesh()
    assert len(mesh.imported_nodes) == 194
    model = pc.c2(mesh)
    x, y = model._periodic
    assert (len(x.first_nodes), len(y.first_nodes)) == (20, 29)
    np.testing.assert_allclose(
        model.periodic_translations,
        [(pc.C2_AX * MM, 0, 0), (0, pc.C2_AY * MM, 0)],
        rtol=0,
        atol=1e-12 * pc.C2_AX * MM,
    )
    for pair in (x, y):
        twins = mesh.imported_nodes[pair.second_nodes]
        moved = mesh.imported_nodes[pair.first_nodes] + pair.translation
        np.testing.assert_allclose(twins, moved, rtol=0, atol=1e-12 * pc.C2_AX * MM)


def test_two_pairs_measure_their_translations_in_metres(c2_mesh):
    model = pc.c2(c2_mesh)
    np.testing.assert_allclose(
        model.periodic_translations,
        [(pc.C2_AX * MM, 0, 0), (0, pc.C2_AY * MM, 0)],
        rtol=0,
        atol=1e-15,
    )
    assert all(isinstance(v, float) for a in model.periodic_translations for v in a)


def test_three_pairs_follow_boundary_order(c4_mesh):
    model = gfem.Model(
        c4_mesh,
        materials={"cell": gfem.Material()},
        boundaries=[
            gfem.Periodic(("z_max", "z_min")),
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
    )
    L = pc.C4_L * MM
    np.testing.assert_allclose(
        model.periodic_translations,
        [(0, 0, -L), (L, 0, 0), (0, L, 0)],
        rtol=0,
        atol=1e-15,
    )


def test_a_model_without_pairs_has_no_translations(c4_mesh):
    model = gfem.Model(c4_mesh, materials={"cell": gfem.Material()})
    assert model.periodic_translations == ()


def test_paired_surfaces_are_not_default_pmc(c2_mesh):
    model = pc.c2(c2_mesh)
    assert model.default_pmc == ()
    one = _model(c2_mesh, [_x_pair()], materials={"cell": gfem.Material(eps_r=2)})
    assert set(one.default_pmc) == {"y_min", "y_max", "z_min", "z_max"}


def test_a_surface_list_is_read_as_a_tuple():
    assert gfem.Periodic(surfaces=["x_min", "x_max"]).surfaces == ("x_min", "x_max")


# --- Periodic values ----------------------------------------------------------------


@pytest.mark.parametrize("surfaces", ["x_min", ("x_min",), ("x_min", 1), None])
def test_periodic_takes_two_surface_names(surfaces):
    with pytest.raises(TypeError, match="two surface names"):
        gfem.Periodic(surfaces)


def test_periodic_surfaces_must_differ():
    with pytest.raises(ValueError, match="'x_min' twice"):
        gfem.Periodic(("x_min", "x_min"))


# --- model checks ----------------------------------------------------------------


def _split_x(c):
    """Cut the x faces at y = 3.5 into "<face>_a" (below) and "<face>_b"."""
    if abs(c[0]) < 1e-9 or abs(c[0] - 10) < 1e-9:
        side = "x_min" if abs(c[0]) < 1e-9 else "x_max"
        return f"{side}_{'a' if c[1] < 3.5 else 'b'}"
    return ""


def test_a_paired_surface_must_be_exterior(tmp_path):
    mesh = pc.c1_mesh(tmp_path)
    with pytest.raises(ValueError, match="Periodic on 'sheet1': this surface is int"):
        _model(mesh, [gfem.Periodic(("sheet1", "sheet2"))])


def test_a_cell_has_at_most_three_pairs(tmp_path):
    mesh = _cell(tmp_path, _box(cells=(4, 2, 1), surface=_split_x))
    pairs = [
        gfem.Periodic(("x_min_a", "x_max_a")),
        gfem.Periodic(("x_min_b", "x_max_b")),
        gfem.Periodic(("y_min", "y_max")),
        gfem.Periodic(("z_min", "z_max")),
    ]
    with pytest.raises(ValueError, match="at most three periodic pairs, got 4"):
        _model(mesh, pairs)


def test_parallel_translations_are_refused(tmp_path):
    mesh = _cell(tmp_path, _box(cells=(4, 2, 1), surface=_split_x))
    pairs = [
        gfem.Periodic(("x_min_a", "x_max_a")),
        gfem.Periodic(("x_min_b", "x_max_b")),
    ]
    with pytest.raises(ValueError, match="parallel directions; a cell has one pair"):
        _model(mesh, pairs)


@pytest.mark.parametrize(
    "other",
    [gfem.PEC("x_max"), gfem.Absorbing("x_min"), gfem.Periodic(("x_max", "y_min"))],
)
def test_a_paired_surface_takes_no_other_condition(c4_mesh, other):
    with pytest.raises(ValueError, match="more than one electromagnetic boundary"):
        _model(c4_mesh, [_x_pair(), other])


def test_a_paired_surface_cannot_be_a_port(tmp_path):
    mesh = pc.c1_mesh(tmp_path)
    port = gfem.LumpedPort("p1", "x_max", "+z")
    with pytest.raises(ValueError, match="more than one electromagnetic boundary"):
        _model(mesh, [_x_pair()], ports=[port])


def _patch(x0, x1):
    """Rename the z_min faces with x0 < x < x1 (centroid) "port"."""

    def surface(c):
        return "port" if abs(c[2]) < 1e-9 and x0 < c[0] < x1 else ""

    return surface


def test_a_wave_port_may_not_share_a_node_with_a_pair(tmp_path):
    # x grid 0, 2.5, ..., 10 mm: the port's nodes reach x = 0 on four nodes
    mesh = _cell(tmp_path, _box(cells=(4, 3, 1), surface=_patch(0, 2.5)), "edge")
    with pytest.raises(
        NotImplementedError,
        match=r"WavePort 'w' touches Periodic\(\('x_min', 'x_max'\)\) at 4 nodes: "
        r"a wave port's mode solve cannot be periodic\. Move the port off the "
        r"pair's surfaces; for plane-wave incidence on the open face of a periodic "
        r"cell, use gfem\.FloquetPort\.",
    ):
        _model(mesh, [_x_pair()], ports=[gfem.WavePort("w", "port")])


def test_a_wave_port_off_the_pairs_is_allowed(tmp_path):
    # nodes from x = 2.5 to 7.5 mm: none on x_min or x_max
    mesh = _cell(tmp_path, _box(cells=(4, 3, 1), surface=_patch(2.5, 7.5)), "off")
    _model(mesh, [_x_pair()], ports=[gfem.WavePort("w", "port")])


# --- mesh checks -----------------------------------------------------------------


def test_node_counts_must_match(tmp_path):
    def cap(c):
        return "cap" if abs(c[0] - 10) < 1e-9 and c[1] > 5 else ""

    mesh = _cell(tmp_path, _box(surface=cap))
    with pytest.raises(
        ValueError,
        match=r"Periodic\(\('x_min', 'x_max'\)\): 'x_min' has 8 nodes and 'x_max' "
        r"has 6, so their meshes cannot match under a translation\. .*setPeriodic",
    ):
        _model(mesh, [_x_pair()])


def test_a_rotated_pair_is_not_a_translation(c4_mesh):
    with pytest.raises(
        ValueError,
        match=r"the surfaces are not parallel \(angle 90\.0°\); gfem pairs "
        "surfaces by a translation only",
    ):
        _model(c4_mesh, [gfem.Periodic(("x_min", "y_min"))])


def test_nodes_must_match_under_the_translation(tmp_path):
    nodes, *rest = _box()
    nodes = nodes.copy()
    on = np.abs(nodes[:, 0] - 10) < 1e-9
    nodes[on, 1] += 0.5 * np.sin(np.pi * nodes[on, 1] / 7)
    mesh = _cell(tmp_path, (nodes, *rest))
    with pytest.raises(
        ValueError,
        match=r"no translation maps 'x_min' onto 'x_max': with a = \(.*\) m, 8 "
        r"nodes of 'x_max' are farther than .* m from any node of 'x_min' "
        r"\(worst .* m at \(.*\) m\)\. .*setPeriodic",
    ):
        _model(mesh, [_x_pair()])


def _five_tet_row(n):
    """``n`` unit hexahedra along x, each cut into five tetrahedra.

    The cuts alternate from one hexahedron to the next (conforming), so with
    an odd ``n`` the x faces are triangulated along different diagonals.
    """
    grid = np.array([(x, y, z) for x in range(n + 1) for y in (0, 1) for z in (0, 1)])
    node = {tuple(p): i for i, p in enumerate(grid.tolist())}
    tets = []
    for i in range(n):
        even = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
        centre = even if i % 2 == 0 else [(1 - a, b, c) for a, b, c in even]
        corners = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
        tips = [c for c in corners if c not in centre]
        cells = [centre] + [
            [t]
            + [
                c
                for c in centre
                if sum(abs(u - v) for u, v in zip(t, c, strict=True)) == 1
            ]
            for t in tips
        ]
        tets += [[node[(i + a, b, c)] for a, b, c in tet] for tet in cells]
    tets = np.array(tets)
    p = grid[tets].astype(float)
    det = np.einsum(
        "ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]
    )
    tets[det < 0] = tets[det < 0][:, [0, 2, 1, 3]]
    faces = tets[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]].reshape(-1, 3)
    uniq, first, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    tris, names = [], []
    for f in np.flatnonzero(counts == 1):
        c = grid[uniq[f]].mean(axis=0)
        names.append("x_min" if c[0] == 0 else "x_max" if c[0] == n else "wall")
        tris.append(faces[first[f]])
    return grid.astype(float), tets, ["cell"] * len(tets), np.array(tris), names


def test_triangulations_must_match(tmp_path):
    mesh = _cell(tmp_path, _five_tet_row(3))
    with pytest.raises(
        ValueError,
        match=r"the nodes match under a = \(0\.003, 0, 0\) m but 2 triangles of "
        "'x_max' have no translated twin on 'x_min'",
    ):
        _model(mesh, [_x_pair()])


# A lamellar grating (um): substrate, a ridge in a groove layer, air on top. The cell
# is periodic in x and y; its y period is `ay`, `ny` Kuhn layers thick.
_GRATING_AX, _GRATING_AY = pc.F2_A
_RIDGE = pc.F2_RIDGE


def _grating(tmp_path, ny, ay):
    ax, d, h = _GRATING_AX, pc.F2_D, pc.F2_H
    x = np.unique(
        np.round(np.concatenate([np.linspace(0, ax, 5), np.linspace(*_RIDGE, 3)]), 9)
    )
    z = np.linspace(0, 2 * d + h, 7)

    def volume(c):
        if c[2] < d:
            return "sub"
        if c[2] < d + h:
            return "ridge" if _RIDGE[0] < c[0] < _RIDGE[1] else "groove"
        return "air"

    cell = sm.periodic_cell((x, np.linspace(0, ay, ny + 1), z), volume, paired="xy")
    path = sm.write_msh22(tmp_path / f"grating{ny}.msh", cell)
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def _grating_s(mesh):
    """S of the grating at 20 degrees, 30 degrees azimuth: a wave vector along y too."""
    ports = [
        gfem.FloquetPort(f"{side}{o}_{pol}", surface, order=(o, 0), polarization=pol)
        for side, surface in (("R", "z_max"), ("T", "z_min"))
        for o in (-1, 0, 1)
        for pol in ("TE", "TM")
    ]
    model = gfem.Model(
        mesh,
        materials={
            "sub": gfem.Material(eps_r=2.25),
            "ridge": gfem.Material(eps_r=4.0),
            "groove": gfem.Material(),
            "air": gfem.Material(),
        },
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
        ports=ports,
    )
    frequency = const.c / 1e-6
    k = model.bloch_wave_vector(
        "z_max", frequency, theta=np.radians(20), phi=np.radians(30)
    )
    problem = gfem.Driven([frequency], excite=["R0_TE", "R0_TM"], wave_vector=k)
    options = gfem.SolverOptions(order=1, linear_solver="direct")
    with warnings.catch_warnings():
        # the coarse first-order face mesh cannot resolve the orders past the cap
        warnings.simplefilter("ignore", gfem.errors.FloquetOrderCapWarning)
        result = gfem.solve(model, problem, options=options)
    return np.asarray(result.s.values)[0]


def test_one_element_across_a_pair_equals_the_two_layer_cell(tmp_path):
    # One Kuhn layer at period a/2 against two at period a, with a wave vector
    # along the pair. The two-layer problem is invariant under the half-period
    # shift, so its unique solution is the periodic extension of the one-layer
    # solution, and S agrees up to the solver's round-off. The two assemblies
    # differ only in summation order: per-entry round-off of a few u
    # (u = 2.2e-16), grown by the direct solve's conditioning (about 10 u
    # measured on the entries of S); 1e-12 is about 4500 u. A wrong identified
    # space would move S at the discretization error, 1e-3 and above.
    one = _grating_s(_grating(tmp_path, 1, _GRATING_AY / 2))
    two = _grating_s(_grating(tmp_path, 2, _GRATING_AY))
    assert np.abs(two).max() > 0.1
    np.testing.assert_allclose(one, two, rtol=0, atol=1e-12)


def test_both_sides_border_the_same_solve_domain(tmp_path):
    def volume(c):
        return "metal" if c[0] > 7.5 and c[1] > 14 / 3 else "cell"

    mesh = _cell(tmp_path, _box(volume=volume))
    with pytest.raises(
        ValueError,
        match=r"2 faces of 'x_min' border the solve domain where their twins on "
        r"'x_max' border excluded volume 'metal' \(or the reverse\)",
    ):
        _model(mesh, [_x_pair()], excluded=["metal"])
    # excluding the metal on both sides is a periodic cell
    both = _cell(
        tmp_path,
        _box(
            volume=lambda c: (
                "metal" if (c[0] > 7.5 or c[0] < 2.5) and c[1] > 14 / 3 else "cell"
            )
        ),
        name="both",
    )
    _model(both, [_x_pair()], excluded=["metal"])


def _strip(c):
    return "strip" if abs(c[2]) < 1e-9 and c[0] > 5 else ""


def test_pec_edges_on_a_pair_must_be_periodic(tmp_path):
    mesh = _cell(tmp_path, _box(surface=_strip))
    with pytest.raises(
        ValueError,
        match=r"PEC 'strip' meets 'x_max' along 3 edges that have no PEC twin on "
        "'x_min'; NGSolve would impose PEC on both sides",
    ):
        _model(mesh, [_x_pair(), gfem.PEC("strip")])
    _model(mesh, [_x_pair(), gfem.PEC("strip"), gfem.PEC("z_min")])
    _model(mesh, [_x_pair(), gfem.Conductor("strip", 5.8e7)])


def _moved(mesh, displacement):
    return jax.tree_util.tree_map(lambda x: x + displacement, mesh)


def test_moved_nodes_must_keep_every_pair(c2_mesh):
    model = pc.c2(c2_mesh)
    shift = np.zeros_like(c2_mesh.imported_nodes)
    on = np.abs(c2_mesh.imported_nodes[:, 0] - pc.C2_AX * MM) < 1e-12
    shift[on, 1] = 1e-6
    with pytest.raises(
        ValueError,
        match=r"The moved mesh breaks Periodic\(\('x_min', 'x_max'\)\): 18 node pairs "
        r"are no longer related by the translation a = \(0\.01, 0, 0\) m "
        r"\(worst 1e-06 m at .*\)\. Move paired nodes by the same displacement: "
        "build the shape with gfem.boundary_morph",
    ):
        model.replace(mesh=_moved(c2_mesh, shift))


def test_tied_and_rigid_moves_keep_the_pairs(c2_mesh):
    model = pc.c2(c2_mesh)
    x = c2_mesh.imported_nodes
    # a periodic displacement: the same at x and x + a
    tied = np.zeros_like(x)
    tied[:, 2] = 1e-5 * np.sin(2 * np.pi * x[:, 0] / (pc.C2_AX * MM)) * x[:, 2]
    moved = model.replace(mesh=_moved(c2_mesh, tied))
    assert moved.periodic_translations == model.periodic_translations
    rigid = model.replace(mesh=_moved(c2_mesh, np.array([1e-3, -2e-3, 5e-4])))
    assert rigid.periodic_translations == model.periodic_translations


def test_traced_nodes_are_not_checked(c2_mesh):
    model = pc.c2(c2_mesh)

    def objective(nodes):
        mesh = jax.tree_util.tree_map(lambda _: nodes, c2_mesh)
        return jnp.sum(model.replace(mesh=mesh).mesh.nodes)

    grad = jax.grad(objective)(jnp.asarray(c2_mesh.nodes))
    np.testing.assert_array_equal(grad, 1.0)


def test_the_pairs_survive_flattening(c2_mesh):
    model = pc.c2(c2_mesh)
    leaves, tree = jax.tree_util.tree_flatten(model)
    back = jax.tree_util.tree_unflatten(tree, leaves)
    assert back.periodic_translations == model.periodic_translations


# --- the Bloch wave vector on problems --------------------------------------------

PROBLEMS = {
    "Driven": lambda **kw: gfem.Driven(5e9, **kw),
    "Eigenmode": lambda **kw: gfem.Eigenmode(5e9, **kw),
}


@pytest.mark.parametrize("problem", list(PROBLEMS))
def test_wave_vector_is_three_floats_in_rad_per_metre(problem):
    build = PROBLEMS[problem]
    assert build().wave_vector is None
    k = build(wave_vector=[1, -2.5, np.float32(3)]).wave_vector
    assert k == (1.0, -2.5, 3.0)
    assert all(type(v) is float for v in k)
    assert build(wave_vector=jnp.zeros(3)).wave_vector == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("problem", list(PROBLEMS))
@pytest.mark.parametrize("value", [(1.0, 2.0), (1.0, np.nan, 0.0), "x", 5.0])
def test_wave_vector_must_be_a_finite_three_vector(problem, value):
    with pytest.raises(ValueError, match=r"wave_vector must be a 3-vector in rad/m"):
        PROBLEMS[problem](wave_vector=value)


@pytest.mark.parametrize("transform", [jax.jit, jax.grad])
def test_a_traced_eigenmode_wave_vector_is_not_differentiable(transform):
    def objective(k):
        gfem.Eigenmode(5e9, wave_vector=(k, 0.0, 0.0))
        return k

    with pytest.raises(
        gfem.NonDifferentiableError, match=r"Eigenmode\.wave_vector must be fixed"
    ):
        transform(objective)(1.0)


@pytest.mark.parametrize("transform", [jax.jit, jax.grad])
def test_a_traced_driven_wave_vector_is_a_leaf_of_the_problem(transform):
    def objective(k):
        problem = gfem.Driven(5e9, wave_vector=(k, 0.0, 0.0))
        assert jax.tree.leaves(problem)[0].shape == (3,)
        return k

    transform(objective)(1.0)


def test_the_bloch_phase_convention_is_stated():
    assert gfem.conventions.BLOCH_PHASE == "E(r + a) = exp(-i k·a) E(r)"
    assert "BLOCH_PHASE" in gfem.conventions.__all__


def test_bloch_phases_follow_the_convention(c2_mesh):
    from gfem._periodic import bloch_phases

    model = pc.c2(c2_mesh)
    assert bloch_phases(model, None) is None
    phases = bloch_phases(model, pc.C2_K)
    # E(r + a) = exp(-i k·a) E(r): k_x a_x = 0.4 pi, k_y a_y = -0.25 pi
    np.testing.assert_allclose(
        phases, [np.exp(-0.4j * np.pi), np.exp(0.25j * np.pi)], rtol=0, atol=1e-15
    )
    assert all(type(p) is complex for p in phases)


def test_a_swapped_pair_takes_the_inverse_phase(c2_mesh):
    from gfem._engine.mesh import _swap
    from gfem._periodic import bloch_phases

    model = pc.c2(c2_mesh)
    first, second = model._periodic
    phases = bloch_phases(model, pc.C2_K, pairs=(_swap(first), second))
    # the pairs as a distributed mesh carries them: x swapped, translation -a_x
    np.testing.assert_allclose(
        phases, [np.exp(0.4j * np.pi), np.exp(0.25j * np.pi)], rtol=0, atol=1e-15
    )


# --- job files ----------------------------------------------------------------------


def _round_trip(job, tmp_path):
    return gfem.Job.from_json(job.to_json(tmp_path / "job.json"))


@pytest.mark.parametrize(
    "problem",
    [
        gfem.Driven(pc.C1_FREQUENCY),
        gfem.Driven(pc.C1_FREQUENCY, wave_vector=pc.C1_K),
        gfem.Eigenmode(5e9, n_modes=2),
        gfem.Eigenmode(5e9, n_modes=2, wave_vector=pc.C1_K),
    ],
)
def test_one_pair_and_a_wave_vector_round_trip(tmp_path, problem):
    model = pc.c1(pc.c1_mesh(tmp_path))
    back = _round_trip(gfem.Job(model, problem), tmp_path)
    assert back.model.boundaries == model.boundaries
    assert back.model.periodic_translations == model.periodic_translations
    assert back.problem == problem


def test_three_pairs_round_trip(tmp_path, c4_mesh):
    model = pc.c4(c4_mesh)
    problem = gfem.Eigenmode(5e9, wave_vector=pc.C4_K)
    back = _round_trip(gfem.Job(model, problem), tmp_path)
    assert back.model.boundaries == model.boundaries
    assert back.model.periodic_translations == model.periodic_translations
    assert back.problem.wave_vector == pc.C4_K


def test_the_job_file_lists_the_pair_surfaces(tmp_path, c4_mesh):
    job = gfem.Job(pc.c4(c4_mesh), gfem.Eigenmode(5e9))
    doc = json.loads(job.to_json(tmp_path / "job.json").read_text())
    boundaries = doc["job"]["model"]["boundaries"]
    assert boundaries[0] == {"$type": "Periodic", "surfaces": ["x_min", "x_max"]}
    assert doc["job"]["problem"]["wave_vector"] is None


@pytest.mark.parametrize(
    "problem", [gfem.Driven(pc.C1_FREQUENCY), gfem.Eigenmode(5e9, n_modes=2)]
)
def test_a_job_written_before_wave_vectors_reads_plain(tmp_path, problem):
    model = pc.c1(pc.c1_mesh(tmp_path))
    path = gfem.Job(model, problem).to_json(tmp_path / "job.json")
    doc = json.loads(path.read_text())
    del doc["job"]["problem"]["wave_vector"]
    path.write_text(json.dumps(doc))
    assert gfem.Job.from_json(path).problem.wave_vector is None


# --- the test mesh tool -------------------------------------------------------------


def test_periodic_cell_refuses_mirror_on_a_paired_axis():
    with pytest.raises(ValueError, match="mirror on the paired axis 'y'"):
        _box(cells=(4, 4, 1), mirror=(False, True, False))
    nodes, *_ = _box(cells=(4, 4, 1), paired="xz", mirror=(False, True, False))
    assert len(nodes) == 5 * 5 * 2


# --- the documented 1D-grating path: a section read as a slab ----------------------


def _grating_section(path):
    """A gmsh 2.2 section of the lamellar grating in um, triangles only, no gmsh.

    Every cell splits along the same diagonal, so the left and right lines match
    node for node. Areas sub, ridge, groove and air; lines left, right, bottom, top.
    """
    xs = np.round(np.linspace(0, _GRATING_AX, 5), 9)
    ys = np.linspace(0, 0.9, 7)
    ny = len(ys)
    names = {1: "sub", 2: "ridge", 3: "groove", 4: "air"}
    lines = {5: "left", 6: "right", 7: "bottom", 8: "top"}

    def node(i, j):
        return 1 + i * ny + j

    elements = []
    for i in range(len(xs) - 1):
        for j in range(ny - 1):
            xm, ym = 0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1])
            if ym < 0.3:
                tag = 1
            elif ym < 0.6:
                tag = 2 if _RIDGE[0] < xm < _RIDGE[1] else 3
            else:
                tag = 4
            a, b, c, d = node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)
            elements += [(2, tag, (a, b, c)), (2, tag, (a, c, d))]
    for j in range(ny - 1):
        elements.append((1, 5, (node(0, j), node(0, j + 1))))
        elements.append((1, 6, (node(len(xs) - 1, j), node(len(xs) - 1, j + 1))))
    for i in range(len(xs) - 1):
        elements.append((1, 7, (node(i, 0), node(i + 1, 0))))
        elements.append((1, 8, (node(i, ny - 1), node(i + 1, ny - 1))))
    text = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames"]
    text += [str(len(names) + len(lines))]
    text += [f'2 {t} "{n}"' for t, n in names.items()]
    text += [f'1 {t} "{n}"' for t, n in lines.items()]
    text += ["$EndPhysicalNames", "$Nodes", str(len(xs) * ny)]
    text += [
        f"{node(i, j)} {float(x)!r} {float(y)!r} 0"
        for i, x in enumerate(xs)
        for j, y in enumerate(ys)
    ]
    text += ["$EndNodes", "$Elements", str(len(elements))]
    for e, (dim, tag, conn) in enumerate(elements, start=1):
        text.append(
            f"{e} {2 if dim == 2 else 1} 2 {tag} {tag} " + " ".join(map(str, conn))
        )
    text += ["$EndElements", ""]
    path.write_text("\n".join(text))
    return path


def test_a_section_slab_with_floquet_ports_conserves_power(tmp_path):
    # A pipeline smoke test of the documented path: a section read as a slab (one
    # element thick), its walls and its front and back faces paired, Floquet ports
    # on top and bottom, on the F2 grating. Lossless, so the propagating orders
    # carry all the power: the sum of |S|^2 over the ports (evanescent ones carry
    # none) is 1 up to the discretization defect of this coarse mesh (elements of
    # 0.15 to 0.3 um, order 2), a deterministic 5.4e-3 measured, so atol is 1e-2.
    # Power balance cannot see a self-consistent wrong constraint (a wrong
    # identified space can still conserve power); the one-element against
    # two-layer test at 1e-12 guards the space.
    mesh = gfem.Mesh.from_gmsh_cross_section(
        _grating_section(tmp_path / "grating.msh"), length_unit="um"
    )
    ports = [
        gfem.FloquetPort(f"{side}{o}_{pol}", surface, order=(o, 0), polarization=pol)
        for side, surface in (("R", "top"), ("T", "bottom"))
        for o in (-1, 0, 1)
        for pol in ("TE", "TM")
    ]
    model = gfem.Model(
        mesh,
        materials={
            "sub": gfem.Material(eps_r=2.25),
            "ridge": gfem.Material(eps_r=pc.F2_EPS_RIDGE),
            "groove": gfem.Material(),
            "air": gfem.Material(),
        },
        boundaries=[
            gfem.Periodic(("left", "right")),
            gfem.Periodic(("front", "back")),
        ],
        ports=ports,
    )
    frequency = const.c / 1e-6
    # conical incidence: the wave vector component along the slab (z)
    k = model.bloch_wave_vector(
        "top", frequency, theta=np.radians(20), phi=np.radians(90)
    )
    problem = gfem.Driven([frequency], excite=["R0_TE", "R0_TM"], wave_vector=k)
    options = gfem.SolverOptions(order=2, linear_solver="direct")
    s = np.asarray(gfem.solve(model, problem, options=options).s.values)[0]
    assert abs(k[2]) > 0.1 * max(map(abs, k))
    power = (np.abs(s) ** 2).sum(axis=0)
    np.testing.assert_allclose(power, 1.0, rtol=0, atol=1e-2)
