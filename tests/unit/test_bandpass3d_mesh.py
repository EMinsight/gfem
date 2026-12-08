"""The 3D band-pass mesh builder (tools/bandpass3d_mesh.py): geometry only, no solve."""

import bandpass3d_mesh as bpm
import numpy as np
import pytest

H = 0.4  # um: the coarsest in-plane cell, a few thousand tetrahedra


@pytest.fixture(scope="module")
def quarter():
    return bpm.bandpass3d(H, quarter=True)


@pytest.fixture(scope="module")
def full():
    return bpm.bandpass3d(H, quarter=False)


def test_region_and_surface_names(quarter, full):
    for mesh, surfaces in (
        (quarter, {"port1", "port2", "outer", "ywall", "mirror"}),
        (full, {"port1", "port2", "outer"}),
    ):
        _, _, tet_names, _, tri_names = mesh
        assert set(tet_names) == {"cladding", "core", "design"}
        assert set(tri_names) == surfaces


def test_the_quarter_model_is_a_quarter_of_the_whole_box(quarter, full):
    # The quarter model y >= 0, z >= 0 is one of four mirror images, so it
    # holds exactly a quarter of the whole box's tetrahedra.
    assert 4 * len(quarter[1]) == len(full[1])
    nodes = quarter[0]
    assert nodes[:, 1].min() == pytest.approx(0.0)
    assert nodes[:, 2].min() == pytest.approx(0.0)
    assert np.ptp(full[0][:, 1]) == pytest.approx(2 * bpm.BOX_Y)
    assert np.ptp(full[0][:, 2]) == pytest.approx(2 * bpm.Z_TOP)


def test_the_box_and_the_design_volume_bounds(full):
    nodes, tets, tet_names, _, _ = full
    assert np.ptp(nodes[:, 0]) == pytest.approx(2 * bpm.BOX_X)
    centres = nodes[tets].mean(axis=1)
    design = centres[np.array(tet_names) == "design"]
    # the design volume is |x| < 2.5, |y| < 1.25 um through the core, |z| < 0.11 um
    assert np.abs(design[:, 0]).max() < bpm.DESIGN_X
    assert np.abs(design[:, 1]).max() < bpm.DESIGN_Y
    assert np.abs(design[:, 2]).max() < bpm.CORE_T / 2
    lines = set(np.round(nodes[:, 0], 9))
    assert {-bpm.DESIGN_X, bpm.DESIGN_X} <= lines
    assert {-bpm.DESIGN_Y, bpm.DESIGN_Y} <= set(np.round(nodes[:, 1], 9))
    assert (bpm.DESIGN_X, bpm.DESIGN_Y) == (2.5, 1.25)


def test_the_ports_sit_at_the_box_ends(quarter):
    nodes, _, _, tris, tri_names = quarter
    names = np.array(tri_names)
    for name, x in (("port1", -bpm.BOX_X), ("port2", bpm.BOX_X)):
        face = nodes[tris[names == name]]
        assert np.allclose(face[..., 0], x)
        assert np.abs(face[..., 1]).max() <= bpm.PORT + 1e-12
    assert np.allclose(nodes[tris[names == "ywall"]][..., 1], 0.0)
    assert np.allclose(nodes[tris[names == "mirror"]][..., 2], 0.0)


def test_every_exterior_face_is_named(quarter, full):
    for _, tets, _, tris, _ in (quarter, full):
        faces = np.sort(tets[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]], axis=2)
        uniq, counts = np.unique(faces.reshape(-1, 3), axis=0, return_counts=True)
        exterior = {tuple(f) for f in uniq[counts == 1].tolist()}
        named = {tuple(f) for f in np.sort(tris, axis=1).tolist()}
        assert exterior <= named


def test_mesh_name():
    assert bpm.mesh_name(0.1) == "bandpass3d_h0.1_quarter.msh"
    assert bpm.mesh_name(0.07, quarter=False) == "bandpass3d_h0.07_full.msh"
    assert (
        bpm.mesh_name(0.1, box_x=4.0, box_y=3.0) == "bandpass3d_h0.1_quarter_box4x3.msh"
    )
