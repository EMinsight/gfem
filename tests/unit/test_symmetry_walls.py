"""The wall of a symmetry plane: its faces become a region and a real wall item."""

import dataclasses

import jax
import numpy as np
import pytest
from symmetry_cases import box_mesh, line_mesh

import gfem
from gfem.mesh import _TET_EDGES, _mesh_sha256

PMC_X = gfem.SymmetryPlane("x", "PMC")
PEC_X = gfem.SymmetryPlane("x", "PEC")
PMC_Y = gfem.SymmetryPlane("y", "PMC")
MATERIALS = {"box": gfem.Material(eps_r=2.0)}


def _at(axis, value, *, atol=1e-9):
    """A surface rule naming the faces whose centroid lies on a plane."""
    k = "xyz".index(axis)
    return lambda c: "mid" if abs(c[k] - value) < atol else ""


def _model(mesh, planes=(), **kwargs):
    return gfem.Model(mesh, materials=MATERIALS, symmetry_planes=planes, **kwargs)


def _plane_faces(mesh, axis, value):
    """Hull faces (one tetrahedron) of the base mesh lying on a plane."""
    k = "xyz".index(axis)
    t = mesh._topology
    faces = t.volume_elements[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]]
    keys, counts = np.unique(
        np.sort(faces.reshape(-1, 3), axis=1), axis=0, return_counts=True
    )
    on = np.abs(t.imported_nodes[keys][:, :, k] - value).max(axis=1) < 1e-9
    return int((on & (counts == 1)).sum())


@pytest.fixture
def bare(tmp_path):
    """x in [0, 2], one cell in y and z; no face named."""
    return box_mesh(tmp_path / "bare.msh")


# --- the region ------------------------------------------------------------------


def test_plain_model_keeps_its_mesh_and_items(bare):
    model = _model(bare)
    assert model.mesh is bare
    assert model.boundaries == ()
    assert model._derived_walls == ()


def test_unnamed_faces_become_region_symmetry_x(bare):
    model = _model(bare, PMC_X)
    mesh = model.mesh
    assert mesh is not bare
    assert "symmetry_x" not in bare.surfaces
    assert mesh.surfaces == (*bare.surfaces, "symmetry_x")
    # same nodes, bit for bit; only triangles are added
    assert mesh.nodes is bare.nodes
    assert mesh.imported_nodes is bare.imported_nodes
    count = _plane_faces(bare, "x", 0.0)
    assert count == 2  # the square face is two triangles
    assert len(mesh.elements("symmetry_x")) == count
    assert (
        len(mesh._topology.surface_elements)
        == len(bare._topology.surface_elements) + count
    )
    region = {r.name: r for r in mesh.regions}["symmetry_x"]
    base_tags = [r.tag for r in bare.regions if r.dim == 2]
    assert region.tag == max(base_tags, default=0) + 1
    assert region.dim == 2
    # the faces lie on x = 0 and are hull faces of one tetrahedron
    tri = mesh._topology.surface_elements[mesh.elements("symmetry_x")]
    assert (mesh.nodes[tri][:, :, 0] == 0.0).all()
    behind = mesh._topology.surface_neighbours[mesh.elements("symmetry_x")]
    assert ((behind >= 0).sum(axis=1) == 1).all()


def test_the_digest_is_stable_across_builds(tmp_path):
    digests = []
    for name in ("a", "b"):
        mesh = box_mesh(tmp_path / f"{name}.msh", x=(0.0, 1.0, 2.0))
        digests.append(_mesh_sha256(_model(mesh, PMC_X).mesh))
    assert digests[0] == digests[1]
    plain = _mesh_sha256(mesh)
    assert digests[0] != plain


def test_planes_on_two_axes_add_two_regions_with_distinct_tags(bare):
    model = _model(bare, [PMC_X, PMC_Y])
    assert model.mesh.surfaces == ("symmetry_x", "symmetry_y")
    tags = [r.tag for r in model.mesh.regions if r.dim == 2]
    assert tags == [1, 2]
    assert model._derived_walls == ("symmetry_x", "symmetry_y")


def test_the_augmented_topology_is_memoized_per_planes(bare):
    first = _model(bare, PMC_X).mesh._topology
    assert _model(bare, PMC_X).mesh._topology is first
    # the wall is not part of the faces: PEC finds the same topology
    assert _model(bare, PEC_X).mesh._topology is first
    assert _model(bare, [PMC_X, PMC_Y]).mesh._topology is not first


def test_the_memo_pins_no_topology(tmp_path):
    import gc
    import weakref

    bare = box_mesh(tmp_path / "pin.msh")
    model = _model(bare, PMC_X)
    topology = weakref.ref(model.mesh._topology)
    base = weakref.ref(bare._topology)
    del model, bare
    gc.collect()
    assert topology() is None
    assert base() is None


def test_the_augmented_mesh_is_a_fixed_point(bare):
    model = _model(bare, PMC_X)
    again = _model(model.mesh, PMC_X)
    assert again.mesh is model.mesh
    assert again._derived_walls == ("symmetry_x",)


# --- the derived walls -------------------------------------------------------------


@pytest.mark.parametrize(("plane", "wall"), [(PMC_X, gfem.PMC), (PEC_X, gfem.PEC)])
def test_derived_walls_follow_the_users_items(bare, plane, wall):
    model = _model(bare, plane)
    assert model.boundaries == (wall("symmetry_x"),)
    assert model._derived_walls == ("symmetry_x",)
    assert model.default_pmc == ()
    assert "symmetry_x" not in model.default_pmc


def test_derived_items_come_after_the_users(tmp_path):
    mesh = box_mesh(tmp_path / "m.msh", surface=lambda c: "top" if c[2] == 1 else "")
    model = _model(mesh, PEC_X, boundaries=[gfem.PEC("top")])
    assert model.boundaries == (gfem.PEC("top"), gfem.PEC("symmetry_x"))
    assert "    PEC(surface='symmetry_x')  (symmetry plane)" in repr(model)
    assert (
        "(symmetry plane)"
        not in repr(model).split("PEC(surface='top')")[1].split("\n")[0]
    )


def test_replace_drops_and_derives_the_walls_again(bare):
    model = _model(bare, PMC_X)
    plain = model.replace(symmetry_planes=())
    assert plain.boundaries == ()
    assert plain._derived_walls == ()
    assert plain.symmetry_planes == ()
    flipped = model.replace(symmetry_planes=PEC_X)
    assert flipped.boundaries == (gfem.PEC("symmetry_x"),)
    assert flipped.mesh._topology is model.mesh._topology


def test_replace_of_a_material_keeps_the_mesh_and_the_domain(bare):
    model = _model(bare, PMC_X)
    other = model.replace(materials={"box": gfem.Material(eps_r=3.0)})
    assert other.mesh._topology is model.mesh._topology
    assert other._domain is model._domain
    # a moved mesh of the user's topology, as a shape step builds it
    moved = model.replace(mesh=bare.with_nodes(np.asarray(bare.nodes) * 1.0))
    assert moved.mesh._topology is model.mesh._topology
    assert moved._domain is model._domain


def test_the_pytree_keeps_the_record(bare):
    model = _model(bare, PMC_X)
    leaves, treedef = jax.tree_util.tree_flatten(model)
    back = jax.tree_util.tree_unflatten(treedef, leaves)
    assert back._derived_walls == ("symmetry_x",)
    assert back.boundaries == model.boundaries
    assert back._user_boundaries == ()


# --- user-named surfaces on the plane -------------------------------------------------


def _named(tmp_path, rule=None, **kwargs):
    return box_mesh(tmp_path / "named.msh", surface=rule or _at("x", 0.0), **kwargs)


@pytest.mark.parametrize(("plane", "wall"), [(PMC_X, gfem.PMC), (PEC_X, gfem.PEC)])
def test_the_same_wall_is_accepted_and_nothing_is_derived(tmp_path, plane, wall):
    mesh = _named(tmp_path)
    model = _model(mesh, plane, boundaries=[wall("mid")])
    assert model.mesh is mesh  # nothing to add
    assert model.boundaries == (wall("mid"),)
    assert model._derived_walls == ()


@pytest.mark.parametrize(("plane", "wall"), [(PMC_X, gfem.PMC), (PEC_X, gfem.PEC)])
def test_a_surface_wholly_on_the_plane_without_an_item_gets_the_wall(
    tmp_path, plane, wall
):
    mesh = _named(tmp_path)
    model = _model(mesh, plane)
    assert model.mesh is mesh
    assert model.boundaries == (wall("mid"),)
    assert model._derived_walls == ("mid",)


@pytest.mark.parametrize(
    "item",
    [
        gfem.PEC("mid"),
        gfem.Absorbing("mid"),
        gfem.Absorbing("mid", order=2),
    ],
)
def test_another_item_on_the_plane_is_refused(tmp_path, item):
    mesh = _named(tmp_path)
    with pytest.raises(ValueError, match=r"'mid'.*PMC symmetry plane x = 0 m"):
        _model(mesh, PMC_X, boundaries=[item])


def test_the_other_wall_is_refused_on_a_pec_plane(tmp_path):
    with pytest.raises(ValueError, match=r"'mid'.*PEC symmetry plane x = 0 m"):
        _model(_named(tmp_path), PEC_X, boundaries=[gfem.PMC("mid")])


def test_a_port_face_on_the_plane_is_refused(tmp_path):
    with pytest.raises(ValueError, match=r"'mid'.*PMC symmetry plane"):
        _model(_named(tmp_path), PMC_X, ports=[gfem.WavePort("p", "mid")])


def test_a_conductor_or_impedance_sheet_in_a_pec_plane_is_refused(tmp_path):
    mesh = _named(tmp_path)
    for sheet in (
        gfem.Impedance("mid", resistance=10.0),
        gfem.Conductor("mid", 1e6, 1e-6),
    ):
        with pytest.raises(ValueError, match="shorts the sheet"):
            _model(mesh, PEC_X, boundaries=[sheet])


def test_a_sheet_in_a_pmc_plane_is_a_follow_up(tmp_path):
    mesh = _named(tmp_path)
    for sheet in (
        gfem.Impedance("mid", resistance=10.0),
        gfem.Conductor("mid", 1e6, 1e-6),
    ):
        with pytest.raises(NotImplementedError, match="sheet in a PMC symmetry plane"):
            _model(mesh, PMC_X, boundaries=[sheet])


def _both_ends(c):
    return "wall" if abs(c[0]) < 1e-9 or abs(c[0] - 2.0) < 1e-9 else ""


def test_a_surface_partly_on_a_pec_plane_without_an_item_is_refused(tmp_path):
    mesh = _named(tmp_path, _both_ends)
    with pytest.raises(ValueError, match=r"partly on the PEC symmetry plane.*Split"):
        _model(mesh, PEC_X)
    # an item of the same wall makes it the user's choice
    assert _model(mesh, PEC_X, boundaries=[gfem.PEC("wall")]).mesh is mesh


def test_a_surface_partly_on_a_pmc_plane_is_accepted(tmp_path):
    mesh = _named(tmp_path, _both_ends)
    model = _model(mesh, PMC_X)
    assert model.boundaries == ()
    assert model._derived_walls == ()


def test_named_faces_and_unnamed_faces_on_one_plane(tmp_path):
    def rule(c):
        return "half" if abs(c[0]) < 1e-9 and c[2] < 0.5 else ""

    mesh = box_mesh(tmp_path / "h.msh", z=(0.0, 0.5, 1.0), surface=rule)
    model = _model(mesh, PEC_X)
    assert model.mesh.surfaces == ("half", "symmetry_x")
    assert model.boundaries == (gfem.PEC("half"), gfem.PEC("symmetry_x"))
    assert (
        len(model.mesh.elements("symmetry_x")) + len(mesh.elements("half")) == 4
    )  # 2 + 2


# --- the region name clash ---------------------------------------------------------


def test_an_existing_region_wholly_on_the_plane_is_used_as_is(tmp_path):
    mesh = box_mesh(
        tmp_path / "s.msh", surface=lambda c: "symmetry_x" if c[0] == 0 else ""
    )
    model = _model(mesh, PMC_X)
    assert model.mesh is mesh
    assert model.boundaries == (gfem.PMC("symmetry_x"),)
    assert model._derived_walls == ("symmetry_x",)


def test_an_existing_region_with_unnamed_faces_left_is_refused(tmp_path):
    def rule(c):
        return "symmetry_x" if c[0] == 0 and c[2] < 0.5 else ""

    mesh = box_mesh(tmp_path / "s.msh", z=(0.0, 0.5, 1.0), surface=rule)
    with pytest.raises(ValueError, match=r"'symmetry_x'.*Rename the gmsh group"):
        _model(mesh, PMC_X)


def test_an_existing_region_off_the_plane_is_refused(tmp_path):
    mesh = box_mesh(
        tmp_path / "s.msh", surface=lambda c: "symmetry_x" if c[2] == 1 else ""
    )
    with pytest.raises(ValueError, match=r"'symmetry_x'.*Rename the gmsh group"):
        _model(mesh, PMC_X)


# --- the side and the touch --------------------------------------------------------


def test_the_side_check_names_the_regions_on_the_far_side(tmp_path):
    def volume(c):
        return "left" if c[0] < 0 else "right"

    mesh = box_mesh(tmp_path / "b.msh", x=(-1.0, 0.0, 2.0), volume=volume)
    with pytest.raises(
        ValueError, match=r"both sides of the PMC symmetry plane x = 0 m"
    ) as e:
        gfem.Model(
            mesh,
            materials={"left": gfem.Material(), "right": gfem.Material()},
            symmetry_planes=PMC_X,
        )
    assert "'left'" in str(e.value)
    assert "'right'" not in str(e.value)


def test_a_plane_missing_the_mesh_names_the_nearest_node(bare):
    plane = gfem.SymmetryPlane("x", "PMC", position=-0.25)
    with pytest.raises(
        ValueError, match=r"does not meet the mesh.*nearest node at 0.25 m"
    ):
        _model(bare, plane)


def test_a_plane_meeting_only_excluded_volumes(tmp_path):
    def volume(c):
        return "metal" if c[0] < 1 else "air"

    mesh = box_mesh(tmp_path / "e.msh", volume=volume)
    materials = {"air": gfem.Material()}
    with pytest.raises(ValueError, match="meets only excluded volumes"):
        gfem.Model(mesh, materials=materials, excluded=["metal"], symmetry_planes=PMC_X)
    # the other end of the box meets the air
    far = gfem.SymmetryPlane("x", "PMC", position=2.0)
    assert gfem.Model(
        mesh, materials=materials, excluded=["metal"], symmetry_planes=far
    )


# --- unit size (the position is in m) -------------------------------------------------


@pytest.fixture
def mm(tmp_path):
    """A mm-unit mesh with its first face on x = 1 mm."""
    return box_mesh(
        tmp_path / "mm.msh", x=(1.0, 2.0), y=(0.0, 1.0), z=(0.0, 1.0), unit="mm"
    )


def test_position_in_m_is_found_within_tol_and_refused_beyond(mm):
    # tol = 1e-6 x the shortest edge (1 mm) = 1e-9 m; half of it, either way
    for offset in (0.0, 0.5e-9, -0.5e-9):
        plane = gfem.SymmetryPlane("x", "PMC", position=1e-3 + offset)
        model = _model(mm, plane)
        assert len(model.mesh.elements("symmetry_x")) == 2
    # 1e-6 m is a thousand tol: the nodes are on the far side, or the plane misses
    for offset in (1e-6, -1e-6):
        plane = gfem.SymmetryPlane("x", "PMC", position=1e-3 + offset)
        with pytest.raises(ValueError, match=r"both sides|does not meet"):
            _model(mm, plane)
    # a position taken as mm is nowhere near
    with pytest.raises(ValueError, match=r"both sides|does not meet"):
        _model(mm, gfem.SymmetryPlane("x", "PMC", position=1.0))


# --- 2D and curved meshes ------------------------------------------------------------


def test_a_2d_mesh_gets_a_line_region(tmp_path):
    mesh = line_mesh(tmp_path / "l.msh", drop=lambda c: abs(c[0]) < 1e-9)
    model = gfem.Model(mesh, materials={"area": gfem.Material()}, symmetry_planes=PMC_X)
    assert model.mesh.dim == 2
    lines = model.mesh.elements("symmetry_x")
    assert len(lines) == 1
    assert {r.name: r.dim for r in model.mesh.regions}["symmetry_x"] == 1
    t = model.mesh._topology
    np.testing.assert_array_equal(
        model.mesh.nodes[t.surface_elements[lines]][:, :, 0], 0.0
    )
    # one triangle behind the segment, none in front
    assert ((t.surface_neighbours[lines] >= 0).sum(axis=1) == 1).all()
    assert model.boundaries == (gfem.PMC("symmetry_x"),)


def _model_2d(mesh, plane):
    return gfem.Model(mesh, materials={"area": gfem.Material()}, symmetry_planes=plane)


def test_a_2d_surface_partly_on_the_plane(tmp_path):
    mesh = line_mesh(tmp_path / "n.msh")
    with pytest.raises(
        ValueError, match=r"'edge' lies partly on the PEC symmetry plane"
    ):
        _model_2d(mesh, PEC_X)
    assert _model_2d(mesh, PMC_X).boundaries == ()


def _curved(mesh):
    """``mesh`` with a mid-edge node on every chord midpoint."""
    t = mesh._topology
    points = list(map(tuple, t.imported_nodes))
    index = {}

    def mid(a, b):
        key = tuple(sorted((int(a), int(b))))
        if key not in index:
            index[key] = len(points)
            points.append(
                tuple((np.array(points[key[0]]) + np.array(points[key[1]])) / 2)
            )
        return index[key]

    vol = np.array(
        [[mid(q[i], q[j]) for i, j in _TET_EDGES] for q in t.volume_elements]
    )
    tri = (
        np.array(
            [
                [mid(q[1], q[2]), mid(q[0], q[2]), mid(q[0], q[1])]
                for q in t.surface_elements
            ]
        )
        .reshape(-1, 3)
        .astype(int)
    )
    nodes = np.array(points)
    curved = dataclasses.replace(
        t, imported_nodes=nodes, volume_midnodes=vol, surface_midnodes=tri
    )
    return gfem.Mesh(nodes, curved)


def test_a_curved_mesh_gets_mid_nodes_on_the_new_faces(bare):
    curved = _curved(bare)
    model = _model(curved, PMC_X)
    t = model.mesh._topology
    faces = model.mesh.elements("symmetry_x")
    assert len(faces) == 2
    nodes = t.imported_nodes
    tri = t.surface_elements[faces]
    mid = t.surface_midnodes[faces]
    # column k holds the node of the edge opposite vertex k
    for k in range(3):
        a, b = [(k + 1) % 3, (k + 2) % 3]
        np.testing.assert_allclose(
            nodes[mid[:, k]], (nodes[tri[:, a]] + nodes[tri[:, b]]) / 2, atol=1e-15
        )
    assert model.mesh.curved
    assert (nodes[mid][:, :, 0] == 0.0).all()


def test_a_curved_mid_node_across_the_plane_is_on_the_far_side(bare):
    curved = _curved(bare)
    t = curved._topology
    nodes = t.imported_nodes.copy()
    nodes[t.volume_midnodes[0, 0], 0] = -0.5  # a mid node of the first tetrahedron
    bent = gfem.Mesh(nodes, dataclasses.replace(t, imported_nodes=nodes))
    with pytest.raises(
        ValueError, match="both sides of the PMC symmetry plane x = 0 m"
    ):
        _model(bent, PMC_X)


# --- replace(boundaries=...) keeps the walls of the planes derived -------------


@pytest.fixture(scope="module")
def half_box(tmp_path_factory):
    from symmetry_cases import source_box_mesh, source_box_model, source_box_planes

    mesh = source_box_mesh(tmp_path_factory.mktemp("walls") / "m.msh", half_x=True)
    return source_box_model(mesh, source_box_planes(half_x=True))


def test_passing_the_boundaries_back_keeps_the_derived_walls(half_box):
    m = half_box
    assert m._derived_walls
    again = m.replace(boundaries=m.boundaries)
    assert again._derived_walls == m._derived_walls
    assert again._user_boundaries == m._user_boundaries
    assert again.boundaries == m.boundaries


def test_passing_more_boundaries_keeps_the_derived_walls(half_box):
    m = half_box
    extra = gfem.FixedTemperature("outer", temperature=300.0)
    more = m.replace(boundaries=(*m.boundaries, extra))
    assert more._derived_walls == m._derived_walls
    assert more._user_boundaries == (*m._user_boundaries, extra)


def test_dropping_the_planes_after_passing_the_boundaries_drops_the_wall(half_box):
    m = half_box
    plain = m.replace(boundaries=m.boundaries).replace(symmetry_planes=())
    assert plain._derived_walls == ()
    assert plain.boundaries == m._user_boundaries
    assert not any(b.surface.startswith("symmetry_") for b in plain.boundaries)
