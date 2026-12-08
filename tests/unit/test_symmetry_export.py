"""Export of a cut model's fields appends the mirrored sub-elements.

Cell counts, cell volumes, the point data of the images against the full
plate's field at the same points, the ``image`` bitmask, ``unfold=False``,
the VTU round trip and an off-screen ``field3d``.
"""

import meshio
import numpy as np
import pytest
from symmetry_cases import F, plate_mesh, plate_model, plate_planes

import gfem
import gfem.plot
from gfem import _symmetry

OPTIONS = gfem.SolverOptions(order=2)


@pytest.fixture(scope="module")
def plates(tmp_path_factory):
    """Full, half and quarter plate: the driven field E at the first frequency."""
    folder = tmp_path_factory.mktemp("export")
    out = {}
    for name, half_x, half_y in (
        ("full", False, False),
        ("half", True, False),
        ("quarter", True, True),
    ):
        mesh = plate_mesh(folder / f"{name}.msh", half_x=half_x, half_y=half_y)
        model = plate_model(mesh, plate_planes(half_x=half_x, half_y=half_y))
        result = gfem.solve(
            model, gfem.Driven(F[:1], excite="p1", keep_fields=True), options=OPTIONS
        )
        out[name] = result.e_field(F[0], "p1")
    return out


def _volumes(mesh):
    p = mesh.points[mesh.cells[0].data]
    return np.einsum(
        "ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]
    )


@pytest.mark.parametrize(("cut", "n"), [("half", 2), ("quarter", 4)])
def test_the_export_appends_the_images(plates, cut, n):
    field = plates[cut]
    folded = field.to_meshio(unfold=False)
    full = field.to_meshio()
    assert len(full.cells[0].data) == n * len(folded.cells[0].data)
    assert len(full.points) == n * len(folded.points)
    # the solved part comes first, unchanged
    m = len(folded.cells[0].data)
    np.testing.assert_array_equal(full.cells[0].data[:m], folded.cells[0].data)
    np.testing.assert_array_equal(full.points[: len(folded.points)], folded.points)
    # every cell keeps a positive volume
    assert (_volumes(full) > 0).all()
    image = np.asarray(full.cell_data["image"][0])
    assert set(np.unique(image)) == set(range(n))
    assert (image[:m] == 0).all()
    # region and entity are copied image by image
    for key in ("region", "entity"):
        data = np.asarray(full.cell_data[key][0]).reshape(n, m)
        assert (data == data[0]).all()
        np.testing.assert_array_equal(data[0], folded.cell_data[key][0])


def test_unfold_false_is_the_solved_part(plates):
    field = plates["quarter"]
    off = field.to_meshio(unfold=False)
    assert "image" not in off.cell_data
    # the same operations on the same field: bit-identical to the engine's sample
    from gfem._engine.fields import sample

    points, cells, point_data, cell_data = sample(field)
    np.testing.assert_array_equal(off.points, points)
    np.testing.assert_array_equal(off.cells[0].data, cells)
    for key, values in point_data.items():
        np.testing.assert_array_equal(off.point_data[key], values)
    assert set(off.cell_data) == set(cell_data)


def test_a_plain_model_exports_as_before(plates):
    field = plates["full"]
    assert "image" not in field.to_meshio().cell_data
    np.testing.assert_array_equal(
        field.to_meshio().points, field.to_meshio(unfold=False).points
    )


def _per_element(mesh, sub):
    """The points of ``mesh`` as ``(elements, per element, 3)``.

    The sample gives every element its own points, the same number each, in
    element order; a tetrahedron is cut into ``sub`` sub-tetrahedra.
    """
    return mesh.points.reshape(len(mesh.cells[0].data) // sub, -1, 3)


def _matched(cut, full, name):
    """The export of ``cut`` against ``full``'s, element by element, as arrays.

    The values at a vertex of an element depend on the element (the normal
    component jumps across faces by the discretization error), so each image
    element is paired with the full plate's element of the same place, and each
    vertex with the full element's vertex at the same point: no point is read
    through the mesh's point location.
    """
    from scipy.spatial import cKDTree

    mc, mf = cut.to_meshio(), full.to_meshio()
    # order 2 (E) cuts an element in 8, the curl of it (order 1) in 1
    sub = 8 if name == "E" else 1
    pc, pf = _per_element(mc, sub), _per_element(mf, sub)
    assert pc.shape == pf.shape
    # mean of the lattice points: a reflection maps it to the reflected one
    dist, which = cKDTree(pf.mean(axis=1)).query(pc.mean(axis=1))
    size = np.ptp(pf.reshape(-1, 3), axis=0).max()
    # a mesh with the same elements: the centres agree to round-off of the
    # coordinates (1e-16 of the size), allowed 1e-9 of it
    assert dist.max() < 1e-9 * size
    assert len(set(which)) == len(which)
    gap = np.linalg.norm(pc[:, :, None] - pf[which][:, None], axis=-1)
    column = gap.argmin(axis=2)
    assert gap.min(axis=2).max() < 1e-9 * size
    got = mc.point_data[f"{name}_real"] + 1j * mc.point_data[f"{name}_imag"]
    want = mf.point_data[f"{name}_real"] + 1j * mf.point_data[f"{name}_imag"]
    got = got.reshape(len(pc), -1, 3)
    want = want.reshape(len(pc), -1, 3)[which[:, None], column]
    return got, want, mc


def _agree(got, want, name):
    # the cut port column is normalized on the cut port: one complex factor,
    # fixed at the largest value
    k = int(np.argmax(np.abs(want)))
    factor = want.reshape(-1)[k] / got.reshape(-1)[k]
    # the cut and the full solves are one discrete problem up to kappa eps =
    # 1e6 * 2.2e-16 = 2e-10 of the largest value; 1e-8 of it is 50 times that
    np.testing.assert_allclose(
        factor * got, want, rtol=0, atol=1e-8 * np.abs(want).max(), err_msg=name
    )


@pytest.mark.parametrize("cut", ["half", "quarter"])
def test_images_carry_the_full_plates_field(plates, cut):
    got, want, mesh = _matched(plates[cut], plates["full"], "E")
    # every image is compared: the bitmask of an element, all its points
    image = np.asarray(mesh.cell_data["image"][0])[::8]
    assert len(set(image)) == (2 if cut == "half" else 4)
    _agree(got, want, "E")
    for k in set(image):
        _agree(got[image == k], want[image == k], f"E image {k}")


def test_images_carry_the_full_plates_b_field(plates):
    # B has the opposite parity: a wrong sign shows on the images only
    got, want, _ = _matched(plates["quarter"].b(), plates["full"].b(), "B")
    _agree(got, want, "B")


def test_unfold_sample_signs_and_orientation():
    """A single tetrahedron across a PMC x plane and a PEC y plane."""
    planes = (
        gfem.SymmetryPlane("x", "PMC"),
        gfem.SymmetryPlane("y", "PEC", position=1.0),
    )
    points = np.array([[0.2, 0.3, 0], [1.0, 0.3, 0], [0.2, 0.9, 0], [0.2, 0.3, 1.0]])
    cells = np.array([[0, 1, 2, 3]])
    field = np.array([[1.0, 2.0, 3.0]] * 4)
    sample = (points, cells, {"E": field}, {"region": np.array([7])})
    p, c, data, cell = _symmetry.unfold_sample(sample, planes, "E")
    assert len(p) == 16
    np.testing.assert_array_equal(cell["image"], [0, 1, 2, 3])
    np.testing.assert_array_equal(cell["region"], [7] * 4)
    # image 1: x reflected; PMC E has parity +1, the normal component flips
    np.testing.assert_allclose(p[4], [-0.2, 0.3, 0])
    np.testing.assert_allclose(data["E"][4], [-1.0, 2.0, 3.0])
    # image 2: PEC y plane at 1: E parity -1, the normal component keeps its sign
    np.testing.assert_allclose(p[8], [0.2, 1.7, 0])
    np.testing.assert_allclose(data["E"][8], [-1.0, 2.0, -3.0])
    # image 3: both
    np.testing.assert_allclose(data["E"][12], [1.0, 2.0, -3.0])
    q = p[c]
    vol = np.einsum(
        "ij,ij->i", np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), q[:, 3] - q[:, 0]
    )
    assert (vol > 0).all()


def test_vtu_round_trip(plates, tmp_path):
    field = plates["quarter"]
    path = tmp_path / "e.vtu"
    field.to_vtu(path)
    back = meshio.read(path)
    want = field.to_meshio()
    assert len(back.cells[0].data) == len(want.cells[0].data)
    # float64 written and read back
    np.testing.assert_allclose(back.points, want.points, rtol=0, atol=0)
    np.testing.assert_array_equal(
        back.cell_data["image"][0], want.cell_data["image"][0]
    )
    short = tmp_path / "folded.vtu"
    field.to_vtu(short, unfold=False)
    assert 4 * len(meshio.read(short).cells[0].data) == len(back.cells[0].data)


def test_field3d_draws_the_full_device(plates, pv):
    field = plates["quarter"]
    grid = field.to_pyvista()
    assert grid.n_cells == len(field.to_meshio().cells[0].data)
    assert grid.n_cells == 4 * field.to_pyvista(unfold=False).n_cells
    # the scene reaches the mirrored side: x and y of the surface span the device
    plotter = pv.Plotter(off_screen=True, window_size=(64, 64))
    try:
        actor = gfem.plot.field3d(field, plotter=plotter, component="magnitude")
        lo, hi = np.array(actor.mapper.dataset.bounds).reshape(3, 2).T
    finally:
        plotter.close()
    full = np.array(grid.bounds).reshape(3, 2).T
    np.testing.assert_allclose([lo, hi], full, rtol=0, atol=1e-12 * full.max())
    half = np.array(field.to_pyvista(unfold=False).bounds).reshape(3, 2).T
    assert ((hi - lo) > 1.5 * (half[1] - half[0]))[:2].all()
