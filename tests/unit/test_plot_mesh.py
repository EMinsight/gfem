"""`gfem.plot.field` of a `Field` or `RecoveredField` of a 2D mesh, drawn on its mesh.

The fields are set directly on the engine's spaces of a two-area rectangle, so no
solve runs. Drawn values are read from the artist (`get_array`) and compared with
`Field.at`, the analytic polynomial and an independent NGSolve point evaluation.
"""

import meshio
import ngsolve as ngs
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._engine import fields as engine
from gfem._engine.fields import LENGTH_POWER, _triangle_lattice, fe_space

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")  # no display; before any pyplot import
import matplotlib.pyplot as plt  # noqa: E402

import gfem.plot  # noqa: E402

UM = 1e-6
OMEGA = 2 * np.pi * 1e9
EPS = np.finfo(float).eps
N_ELEMENTS = 24  # 4 x 3 squares of the fixture, two triangles each

pytestmark = pytest.mark.filterwarnings("ignore:Animation was deleted")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _area(c):
    return "left" if c[0] < 2 else "right"


def _outer(c):
    eps = 1e-9
    on = c[0] < eps or c[0] > 4 - eps or c[1] < eps or c[1] > 3 - eps
    return "outer" if on else ""


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    """A 4 um x 3 um rectangle of two areas, "left" (x < 2 um) and "right"."""
    edges = (np.linspace(0, 4, 5), np.linspace(0, 3, 4), np.linspace(0, 1, 2))
    face = sm.z0_face(sm.structured(edges, _area, _outer))
    path = tmp_path_factory.mktemp("face") / "face.msh"
    return gfem.Mesh.from_gmsh(sm.write_msh22(path, face), length_unit="um")


def _quadratic(x, y):
    """A quadratic in the plane, x and y in m."""
    return (x / UM) ** 2 - 2 * (x / UM) * (y / UM) + 0.5 * (y / UM) ** 2 + x / UM - 3


def _field(mesh, support=("left", "right"), order=2, complex_=True, **extra):
    """The quadratic interpolated in P2 (exactly)."""
    built, fes, _ = fe_space(mesh, support, (), "h1", order)
    gf = ngs.GridFunction(fes)
    gf.Set(_quadratic(ngs.x * built.scale, ngs.y * built.scale))
    real = gf.vec.FV().NumPy().copy()
    return gfem.Field(
        coefficients=(1 - 2j) * real if complex_ else real,
        mesh=mesh,
        quantity="Ez",
        unit="V/m",
        space="h1",
        order=order,
        support=support,
        omega=OMEGA if complex_ else None,
        **extra,
    )


def _step_field(mesh):
    """An L2 field equal to 1 in "left" and 3 in "right" (a jump at x = 2 um)."""
    built, fes, _ = fe_space(mesh, ("left", "right"), (), "l2", 1)
    gf = ngs.GridFunction(fes)
    gf.Set(ngs.IfPos(ngs.x * built.scale - 2 * UM, 3.0, 1.0))
    return gfem.Field(
        coefficients=gf.vec.FV().NumPy().copy(),
        mesh=mesh,
        quantity="Ez",
        unit="V/m",
        space="l2",
        order=1,
        support=("left", "right"),
    )


def _hcurl(mesh, seed=0):
    built, fes, _ = fe_space(mesh, ("left", "right"), (), "hcurl", 1)
    coefficients = np.random.default_rng(seed).normal(size=fes.ndof)
    field = gfem.Field(
        coefficients=coefficients,
        mesh=mesh,
        quantity="E",
        unit="V/m",
        space="hcurl",
        order=1,
        support=("left", "right"),
    )
    return field, built, fes


def _interior(n):
    """Mask of the lattice points strictly inside the reference triangle."""
    ref, _ = _triangle_lattice(n)
    # lattice coordinates are exact multiples of 1/n: the tolerance only
    # separates 0 and 1/n
    tol = 0.5 / n
    return (ref[:, 0] > tol) & (ref[:, 1] > tol) & (ref.sum(axis=1) < 1 - tol)


def _interior_points(field, n):
    """The (x, y) of the lattice points strictly inside each element, in m."""
    points = field._sampled(True, n)[0]
    ref, _ = _triangle_lattice(n)
    inside = np.tile(_interior(n), len(points) // len(ref))
    return points[inside, :2], inside


def _atol(values):
    """Round-off of a degree-p basis evaluated at O(1) reference points.

    A few terms of size at most max|F| are summed after a micrometre scaling:
    the relative error is a few hundred machine epsilons.
    """
    return 500 * EPS * float(np.max(np.abs(values)))


# 1. exactness


def test_drawn_values_at_interior_points_are_the_field_and_the_polynomial(mesh):
    field = _field(mesh)
    ax = plt.figure().subplots()
    artist = gfem.plot.field(field, ax=ax)
    points, inside = _interior_points(field, 4)
    drawn = np.asarray(artist.get_array())[inside]
    expected = _quadratic(points[:, 0], points[:, 1])
    np.testing.assert_allclose(drawn, expected, rtol=0, atol=_atol(expected))
    at = np.real(np.asarray(field.at(points)))
    np.testing.assert_allclose(drawn, at, rtol=0, atol=_atol(expected))


# 2. structure


@pytest.mark.parametrize(
    ("order", "subdivisions", "n"), [(2, None, 4), (1, None, 2), (2, 3, 3)]
)
def test_point_and_triangle_counts(mesh, order, subdivisions, n):
    field = _field(mesh, order=order)
    ax = plt.figure().subplots()
    artist = gfem.plot.field(field, ax=ax, subdivisions=subdivisions)
    assert len(artist.get_array()) == N_ELEMENTS * (n + 1) * (n + 2) // 2
    assert len(artist.get_paths()) == N_ELEMENTS * n**2
    assert isinstance(artist, mpl.collections.TriMesh)


# 3. sharp interfaces


def test_interface_jump_is_drawn_sharp(mesh):
    field = _step_field(mesh)
    ax = plt.figure().subplots()
    artist = gfem.plot.field(field, ax=ax, kind="signed", subdivisions=2)
    points = field._sampled(True, 2)[0]
    drawn = np.asarray(artist.get_array())
    on_interface = np.abs(points[:, 0] - 2 * UM) < 1e-9 * UM
    # the step is piecewise constant on elements: exact up to the L2 projection
    # round-off, a few hundred eps of the largest value (a 2-point Gauss-like
    # mass solve on O(1) numbers), so 1000 eps max|F| bounds it
    tol = 1000 * EPS * float(np.max(np.abs(drawn)))
    low = np.abs(drawn - 1.0) < tol
    high = np.abs(drawn - 3.0) < tol
    assert np.all((low | high)[on_interface])
    # both values at one and the same y on the interface (no averaging); the
    # position tolerance is that of the mesh nodes (1e-9 of a micrometre)
    y0 = points[on_interface][0, 1]
    here = on_interface & (np.abs(points[:, 1] - y0) < 1e-9 * UM)
    assert np.any(low[here])
    assert np.any(high[here])


# 4. recovered field


def test_recovered_values_at_interior_points_are_recovered_at(mesh):
    recovered = _field(mesh).recovered()
    ax = plt.figure().subplots()
    artist = gfem.plot.field(recovered, ax=ax)
    n = 2 * recovered.order
    points = recovered.field._sampled(True, n)[0]  # same lattice as the plot
    ref, _ = _triangle_lattice(n)
    inside = np.tile(_interior(n), len(points) // len(ref))
    drawn = np.asarray(artist.get_array())[inside]
    at = np.real(np.asarray(recovered.at(points[inside, :2])))
    # the same recovered polynomial evaluated at a lattice point and at a located
    # physical point: round-off of the basis, with the point location adding a
    # few eps of the micrometre mapping; 4 times the single-evaluation bound
    np.testing.assert_allclose(drawn, at, rtol=0, atol=4 * _atol(at))


# 5. complex signed, loop, kinds, log


def test_complex_signed_frame_zero_and_loop(mesh, tmp_path):
    field = _field(mesh)
    ax = plt.figure().subplots()
    phase = 0.7
    artist = gfem.plot.field(field, ax=ax, phase=phase)
    values = np.asarray(artist.get_array())
    points = field._sampled(True, 4)[0]
    full = np.asarray(field.at(points[:, :2]))
    # same polynomial, evaluated two ways: round-off only; the rotation adds a
    # product and a sum, so 4 times the single-evaluation bound
    atol = 4 * _atol(full)
    np.testing.assert_allclose(
        values, np.real(full * np.exp(1j * phase)), rtol=0, atol=atol
    )
    frames = 4
    animation = gfem.plot.loop(artist, frames=frames)
    # saving runs every frame through the public API: the artist ends on the last
    animation.save(tmp_path / "loop.gif", writer="pillow")
    last = phase + 2 * np.pi * (frames - 1) / frames
    np.testing.assert_allclose(
        np.asarray(artist.get_array()),
        np.real(full * np.exp(1j * last)),
        rtol=0,
        atol=atol,
    )


def test_magnitude_phase_and_log_kinds(mesh):
    field = _field(mesh)
    ax = plt.figure().subplots()
    mag = gfem.plot.field(field, ax=ax, kind="magnitude")
    assert np.all(np.asarray(mag.get_array()) >= 0)
    ph = gfem.plot.field(field, ax=plt.figure().subplots(), kind="phase")
    # arg((1-2j) q) is arg(1-2j) or arg(1-2j) + pi: inside [-pi, pi]
    # (weak points are NaN, which the mask draws as the bad colour)
    assert np.nanmax(np.abs(np.asarray(ph.get_array()))) <= np.pi
    # a quadratic spanning under 3 decades: the log scale is refused, as for samples
    with pytest.raises(ValueError, match="3 decades"):
        gfem.plot.field(field, ax=plt.figure().subplots(), kind="magnitude", log=True)


def test_log_scale_on_a_field_spanning_five_decades(mesh):
    built, fes, _ = fe_space(mesh, ("left", "right"), (), "h1", 1)
    del built
    # nodal values from 1e-5 to 1: the 1st percentile of the drawn values is far
    # below a thousandth of the maximum
    wide = gfem.Field(
        coefficients=10.0 ** np.linspace(-5, 0, fes.ndof),
        mesh=mesh,
        quantity="|Ez|",
        unit="V/m",
        space="h1",
        order=1,
        support=("left", "right"),
    )
    artist = gfem.plot.field(wide, ax=plt.figure().subplots(), log=True)
    assert artist.norm.__class__.__name__ == "LogNorm"
    assert artist.norm.vmax / artist.norm.vmin == pytest.approx(1e3, rel=1e-9)


# 6. regions


def test_regions_keep_only_the_chosen_triangles(mesh):
    field = _field(mesh)
    artist = gfem.plot.field(field, ax=plt.figure().subplots(), regions="left")
    # the left area holds half the elements
    assert len(artist.get_paths()) == N_ELEMENTS // 2 * 16


def test_unknown_region_and_region_outside_support(mesh):
    with pytest.raises(gfem.RegionNotFoundError):
        gfem.plot.field(_field(mesh), ax=plt.figure().subplots(), regions="nope")
    with pytest.raises(ValueError, match="not defined on 'right'"):
        gfem.plot.field(
            _field(mesh, support=("left",)),
            ax=plt.figure().subplots(),
            regions="right",
        )


# 7. refusals


def _sample(field):
    return gfem.sample(
        field, x=np.linspace(0.5, 3.5, 7) * UM, y=np.linspace(0.5, 2.5, 5) * UM
    )


def test_a_field_sample_refuses_the_mesh_keywords(mesh):
    sample = _sample(_field(mesh))
    ax = plt.figure().subplots()
    for keyword, value in (
        ("component", "x"),
        ("regions", "left"),
        ("subdivisions", 2),
    ):
        with pytest.raises(ValueError, match="already chose its component and points"):
            gfem.plot.field(sample, ax=ax, **{keyword: value})


def test_3d_field_is_refused_naming_sample_and_field3d():
    fake = gfem.Field.__new__(gfem.Field)
    object.__setattr__(fake, "mesh", type("M", (), {"dim": 3})())
    with pytest.raises(TypeError, match=r"gfem\.sample.*field3d"):
        gfem.plot.field(fake, ax=plt.figure().subplots())


def test_component_rules(mesh):
    ax = plt.figure().subplots()
    vector, _, _ = _hcurl(mesh)
    with pytest.raises(ValueError, match="component"):
        gfem.plot.field(vector, ax=ax)
    with pytest.raises(ValueError, match="z"):
        gfem.plot.field(vector, ax=ax, component="z")
    with pytest.raises(ValueError, match="scalar"):
        gfem.plot.field(_field(mesh), ax=ax, component="x")


@pytest.mark.parametrize("bad", [0, True, 1.5])
def test_subdivisions_must_be_an_int_of_at_least_one(mesh, bad):
    with pytest.raises(ValueError, match="subdivisions"):
        gfem.plot.field(_field(mesh), ax=plt.figure().subplots(), subdivisions=bad)


def test_shading_is_refused(mesh):
    with pytest.raises(ValueError, match="shading"):
        gfem.plot.field(_field(mesh), ax=plt.figure().subplots(), shading="flat")


def test_vector_component_draws_magnitude_and_x(mesh):
    vector, _, _ = _hcurl(mesh)
    ax = plt.figure().subplots()
    mag = gfem.plot.field(vector, ax=ax, component="magnitude")
    assert np.all(np.asarray(mag.get_array()) >= 0)
    gfem.plot.field(vector, ax=plt.figure().subplots(), component="x")


# 8. 2D vector fields in the engine sampler


def test_2d_vector_sample_is_in_plane_with_zero_z(mesh):
    field, built, fes = _hcurl(mesh)
    n = 3
    points, _cells, point_data, _ = engine.sample(field, subdivisions=n)
    values = point_data["E"]
    assert values.shape == (len(points), 3)
    assert np.all(values[:, 2] == 0.0)  # padded, not computed
    ref, _ = _triangle_lattice(n)
    inside = np.tile(_interior(n), len(points) // len(ref))
    gf = ngs.GridFunction(fes)
    gf.vec.FV().NumPy()[:] = field.coefficients
    factor = built.scale ** LENGTH_POWER["hcurl"]
    for k in np.flatnonzero(inside)[:20]:
        x, y = points[k, :2] / built.scale
        expected = np.asarray(gf(built.mesh(x, y))) * factor
        # the same basis evaluated at a mapped point: round-off of a few
        # hundred eps of the field's size
        np.testing.assert_allclose(
            values[k, :2], expected, rtol=0, atol=500 * EPS * np.max(np.abs(values))
        )


def test_2d_vector_to_meshio_has_three_columns_and_default_lattice(mesh):
    field, _, _ = _hcurl(mesh)
    out = field.to_meshio()
    assert out.point_data["E"].shape == (len(out.points), 3)
    assert len(out.cells[0].data) == N_ELEMENTS  # order 1, flat: not subdivided
    assert isinstance(out, meshio.Mesh)


# 9. symmetry


def test_a_symmetry_plane_doubles_the_triangles(mesh):
    plane = gfem.SymmetryPlane("x", "PMC", position=0.0)
    field = _field(mesh, _symmetry_planes=((plane, 1),))
    artist = gfem.plot.field(field, ax=plt.figure().subplots())
    assert len(artist.get_paths()) == 2 * N_ELEMENTS * 16
    values = np.asarray(artist.get_array())
    half = len(values) // 2
    # a scalar under a PMC plane is copied times exactly 1.0
    np.testing.assert_array_equal(values[:half], values[half:])


# 10. review fixes


def test_phase_map_draws_weak_points_as_nan(mesh):
    _, fes, _ = fe_space(mesh, ("left", "right"), (), "h1", 1)
    nodal = np.ones(fes.ndof)
    nodal[0] = 0.0  # one node where the field vanishes: a weak, masked phase
    field = gfem.Field(
        coefficients=(1 - 2j) * nodal,
        mesh=mesh,
        quantity="Ez",
        unit="V/m",
        space="h1",
        order=1,
        support=("left", "right"),
        omega=OMEGA,
    )
    artist = gfem.plot.field(field, ax=plt.figure().subplots(), kind="phase")
    drawn = np.asarray(artist.get_array(), dtype=float)
    points = field._sampled(True, 2)[0]
    full = np.abs(np.asarray(field.at(points[:, :2])))
    peak = np.max(full)
    # the masking floor is 1e-2 of the peak; the node's value is 0 up to round-off
    # (1e-16 of the peak), far under it, and points over 2e-2 of the peak are far over
    weak = full < 1e-3 * peak
    assert np.any(weak)
    assert np.all(np.isnan(drawn[weak]))
    assert np.all(np.isfinite(drawn[full > 2e-2 * peak]))


def test_loop_accepts_a_field_on_its_mesh(mesh, tmp_path):
    artist = gfem.plot.field(_field(mesh), ax=plt.figure().subplots())
    animation = gfem.plot.loop(artist, frames=2)
    animation.save(tmp_path / "a.gif", writer="pillow")


def test_sample_keyword_guard_accepts_array_regions(mesh):
    sample = _sample(_field(mesh))
    with pytest.raises(ValueError, match="already chose its component and points"):
        gfem.plot.field(
            sample, ax=plt.figure().subplots(), regions=np.array(["left", "right"])
        )


def test_scalar_with_component_z_says_drop_component(mesh):
    with pytest.raises(ValueError, match="drop component"):
        gfem.plot.field(_field(mesh), ax=plt.figure().subplots(), component="z")


def test_3d_recovered_field_is_not_pointed_to_field3d():
    fake = gfem.RecoveredField.__new__(gfem.RecoveredField)
    inner = gfem.Field.__new__(gfem.Field)
    object.__setattr__(inner, "mesh", type("M", (), {"dim": 3})())
    object.__setattr__(fake, "field", inner)
    with pytest.raises(TypeError, match=r"gfem\.sample") as caught:
        gfem.plot.field(fake, ax=plt.figure().subplots())
    assert "field3d" not in str(caught.value)
