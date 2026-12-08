"""Symmetry planes on moved meshes: the solve's check, `boundary_morph`, `cad_morph`."""

import importlib

import cad_cases as cc
import jax
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._periodic import REL_TOL

# gfem.solve is the function; the module holds the check
solve = importlib.import_module("gfem.solve")

PMC_X = gfem.SymmetryPlane("x", "PMC")
PMC_Y = gfem.SymmetryPlane("y", "PMC")
MATERIALS = {"lo": gfem.Material(eps_r=2.0), "hi": gfem.Material()}
#: Slopes of the tilted top face: z = 1 + SLOPE_X x + SLOPE_Y y.
SLOPE_X, SLOPE_Y = 0.3, 0.2


def _mesh(path, *, tilt=False):
    """x, y in [0, 2], z in [0, 1] (m), the volume split at x = 1.

    ``top`` is the face z = 1 (tilted by the slopes when ``tilt``); ``mid`` is
    the interface x = 1. The faces on x = 0 and y = 0 stay unnamed.
    """
    edges = (np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0]))

    def surface(c):
        if abs(c[2] - 1) < 1e-9:
            return "top"
        return "mid" if abs(c[0] - 1) < 1e-9 else ""

    def mapping(p):
        q = np.array(p, dtype=float)
        if tilt:
            q[:, 2] += q[:, 2] * (SLOPE_X * q[:, 0] + SLOPE_Y * q[:, 1])
        return q

    mesh = sm.structured(edges, lambda c: "lo" if c[0] < 1 else "hi", surface, mapping)
    sm.write_msh22(path, mesh)
    return gfem.Mesh.from_gmsh(path, length_unit="m")


def _model(mesh, *planes):
    return gfem.Model(mesh, materials=MATERIALS, symmetry_planes=planes)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return _mesh(tmp_path_factory.mktemp("morph") / "box.msh")


@pytest.fixture(scope="module")
def tilted(tmp_path_factory):
    return _mesh(tmp_path_factory.mktemp("morph") / "tilted.msh", tilt=True)


def _moved(model, edit):
    x = np.array(model.mesh.imported_nodes)
    edit(x)
    return model.replace(mesh=model.mesh.with_nodes(x))


# --- the solve refuses a moved plane node ---------------------------------------


def test_a_plane_node_moved_off_the_plane_is_refused(mesh):
    model = _model(mesh, PMC_X)

    def edit(x):
        x[np.flatnonzero(x[:, 0] == 0)[0], 0] = 0.01

    with pytest.raises(ValueError, match=r"PMC symmetry plane x = 0 m.*symmetry_x"):
        solve._check_moved_mesh(_moved(model, edit), None)


def test_a_node_moved_across_the_plane_is_refused(mesh):
    model = _model(mesh, PMC_X)

    def edit(x):
        x[np.flatnonzero(np.isclose(x[:, 0], 1.0))[0], 0] = -0.1

    # the node map of `with_nodes` refuses the inverted elements this makes, so
    # the moved mesh is rebuilt from its leaves, as a traced map would
    x = np.array(model.mesh.imported_nodes)
    edit(x)
    _leaves, treedef = jax.tree_util.tree_flatten(model.mesh)
    moved = model.replace(mesh=jax.tree_util.tree_unflatten(treedef, [x]))
    with pytest.raises(ValueError, match=r"far side of the PMC symmetry plane x = 0 m"):
        solve._check_moved_mesh(moved, None)


def test_a_user_surface_on_the_plane_is_named(tmp_path):
    edges = (np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0]))
    sm.write_msh22(
        tmp_path / "wall.msh",
        sm.structured(
            edges,
            lambda c: "lo" if c[0] < 1 else "hi",
            lambda c: "wall" if abs(c[0]) < 1e-9 else "",
        ),
    )
    model = _model(gfem.Mesh.from_gmsh(tmp_path / "wall.msh", length_unit="m"), PMC_X)

    def edit(x):
        x[np.flatnonzero(x[:, 0] == 0)[0], 0] = 0.01

    with pytest.raises(ValueError, match=r"'wall'"):
        solve._check_moved_mesh(_moved(model, edit), None)


def test_a_move_inside_the_tolerance_passes(mesh):
    model = _model(mesh, PMC_X)

    def edit(x):
        # tol = REL_TOL * shortest edge (1 m); a tenth of it is on the plane
        x[x[:, 0] == 0, 0] = 0.1 * REL_TOL

    solve._check_moved_mesh(_moved(model, edit), None)


def test_a_moved_mesh_in_the_plane_passes(mesh):
    model = _model(mesh, PMC_X)

    def edit(x):
        x[np.isclose(x[:, 0], 1.0), 0] = 1.1

    solve._check_moved_mesh(_moved(model, edit), None)


# --- boundary_morph slides plane nodes ------------------------------------------


def _off_plane(morph, model, t, axis):
    k = "xyz".index(axis)
    x0 = model.mesh.imported_nodes
    on = np.abs(x0[:, k]) <= 1e-9
    return np.abs(np.asarray(morph(t).nodes)[on, k]), on


def test_plane_nodes_of_the_moving_surface_stay_on_the_plane(tilted):
    model = _model(tilted, PMC_X)
    morph = gfem.shape.boundary_morph(model, "top")
    t = np.full(morph.n_params, 0.05)
    off, on = _off_plane(morph, model, t, "x")
    assert on.any()
    # a node that stays on the plane moves by round-off of the projection and the
    # elastic solve, a few eps of the 1 m extent times the condition of the solve
    assert off.max() <= REL_TOL
    # the plane nodes of the top really moved
    z0 = model.mesh.imported_nodes[on, 2]
    z1 = np.asarray(morph(t).nodes)[on, 2]
    assert np.abs(z1 - z0).max() > 0.04


def test_a_node_on_two_planes_slides_along_their_line(tilted):
    model = _model(tilted, PMC_X, PMC_Y)
    morph = gfem.shape.boundary_morph(model, "top")
    t = np.full(morph.n_params, 0.05)
    moved = np.asarray(morph(t).nodes)
    x0 = model.mesh.imported_nodes
    line = (np.abs(x0[:, 0]) <= 1e-9) & (np.abs(x0[:, 1]) <= 1e-9)
    assert line.sum() >= 2
    assert np.abs(moved[line, :2]).max() <= REL_TOL
    for axis in "xy":
        off, _ = _off_plane(morph, model, t, axis)
        assert off.max() <= REL_TOL


def test_the_normal_of_a_plane_node_is_projected_into_the_plane(tilted):
    model = _model(tilted, PMC_X)
    morph = gfem.shape.boundary_morph(model, "top")
    on = np.abs(morph.points[:, 0]) <= 1e-9
    assert on.any()
    n = np.asarray(morph.normals)[on]
    np.testing.assert_allclose(n[:, 0], 0.0, atol=1e-14)
    # the tilted normal has a component along x, so the in-plane vector
    # n_t / |n_t|^2 is longer than one: |n_z| = 1 / |n_t| > 1
    assert (np.abs(n[:, 2]) > 1.0).all()


def test_the_morphed_plane_model_keeps_its_plane_and_passes_the_solve_check(tilted):
    model = _model(tilted, PMC_X, PMC_Y)
    morph = gfem.shape.boundary_morph(model, "top")
    moved = model.replace(mesh=morph(np.full(morph.n_params, 0.05)))
    solve._check_moved_mesh(moved, None)


# --- cad_morph refuses planes ---------------------------------------------------


def test_cad_morph_refuses_a_model_with_planes():
    def make_model(mesh):
        return gfem.Model(
            mesh,
            materials={"core": gfem.Material(eps_r=3.9), "clad": gfem.Material()},
            symmetry_planes=PMC_X,
        )

    with pytest.raises(
        NotImplementedError, match=r"CAD morphing with symmetry planes"
    ) as info:
        gfem.shape.cad_morph(
            cc.strip_build(0.5), {"width": cc.W0, "height": cc.T0}, make_model
        )
    assert "the PMC symmetry plane x = 0 um" in str(info.value)
    assert "model.replace(symmetry_planes=())" in str(info.value)
