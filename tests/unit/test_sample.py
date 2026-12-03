r"""`gfem.sample`: a field on an axis-aligned line or plane, NaN where undefined.

Fields come from small solved cases: the potential of a parallel-plate stack
(a 3D scalar, piecewise linear in z), the lowest eigenmode of a short strip line
(a 3D complex vector), a quadratic set on a 2D mesh (a 2D complex scalar), and
the mode profiles of a line port (2D) and a rectangular port (3D).
"""

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import ngsolve as ngs
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._engine.fields import fe_space
from gfem._field import ReducedFields
from gfem._probe import engine, layout

UM = 1e-6
DATA = Path(__file__).parent / "data"
LINE_DATA = Path(__file__).parents[2] / "docs" / "tutorials" / "data"

#: Round-off of a few operations on values of order one: a field read twice by
#: the same interpolation, or an interpolant of a function it holds exactly.
ATOL = 1e-12

# --- 3D scalar: the potential of a plate stack --------------------------------------

LAYERS = (("oxide", 0.5), ("nitride", 0.25))


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    path = tmp_path_factory.mktemp("mesh") / "stack.msh"
    sm.write_msh22(path, sm.plate(4.0, 3.0, LAYERS, (2, 2, 1)))
    return gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"oxide": gfem.Material(eps_r=3.9), "nitride": gfem.Material()},
    )


@pytest.fixture(scope="module")
def potential(stack):
    problem = gfem.Electrostatic(
        terminals={"top": "top", "mid": "oxide__nitride"}, ground="bottom"
    )
    result = gfem.solve(stack, problem, options=gfem.SolverOptions(order=2))
    return result.potential


def _mid(z):
    """The "mid" potential: 1 on the oxide-nitride face, linear to 0 on both plates."""
    return np.where(z <= 0.5, z / 0.5, (0.75 - z) / 0.25)


def test_a_plane_of_a_potential_is_values_by_rows_of_the_second_axis(potential):
    # V depends on z alone and the interpolant is exact: a (z, x) plane must vary
    # down its rows (axis 0) and be constant along its columns
    x = np.linspace(0.5, 3.5, 4) * UM
    z = np.array([0.1, 0.3, 0.6, 0.7]) * UM
    s = gfem.sample(potential["mid"], x=x, y=1.5 * UM, z=z)
    assert s.dims == ("z", "x")
    assert s.values.shape == (4, 4)
    np.testing.assert_allclose(
        s.values, _mid(z / UM)[:, None] * np.ones((1, 4)), rtol=0, atol=ATOL
    )
    assert (s.quantity, s.unit) == ("V", "V")
    assert not np.iscomplexobj(s.values)
    np.testing.assert_array_equal(s.x, x)
    np.testing.assert_array_equal(s.z, z)
    assert s.y.shape == ()
    assert float(s.y) == 1.5 * UM


def test_the_axes_of_a_plane_are_the_varying_ones_in_xyz_order(potential):
    x = np.linspace(0.5, 3.5, 3) * UM
    y = np.linspace(0.5, 2.5, 5) * UM
    z = np.linspace(0.1, 0.7, 7) * UM
    field = potential["mid"]
    xy = gfem.sample(field, x=x, y=y, z=0.3 * UM)
    assert (xy.dims, xy.values.shape) == (("y", "x"), (5, 3))
    yz = gfem.sample(field, x=1.0 * UM, y=y, z=z)
    assert (yz.dims, yz.values.shape) == (("z", "y"), (7, 5))
    xz = gfem.sample(field, x=x, y=1.0 * UM, z=z)
    assert (xz.dims, xz.values.shape) == (("z", "x"), (7, 3))


def test_a_line_along_z_reads_the_exact_piecewise_linear_potential(potential):
    z = np.linspace(0.0, 0.75, 7) * UM
    s = gfem.sample(potential["mid"], x=2 * UM, y=1 * UM, z=z)
    assert s.dims == ("z",)
    assert s.values.shape == (7,)
    np.testing.assert_allclose(s.values, _mid(z / UM), rtol=0, atol=ATOL)
    with pytest.raises(ValueError, match="a line has no extent"):
        _ = s.extent


def test_values_are_those_of_field_at_on_the_points(potential):
    field = potential["top"]
    x = np.linspace(0.5, 3.5, 4) * UM
    y = np.linspace(0.5, 2.5, 3) * UM
    s = gfem.sample(field, x=x, y=y, z=0.4 * UM)
    points = np.array([[xj, yi, 0.4 * UM] for yi in y for xj in x])
    # the same interpolation at the same points: round-off only
    np.testing.assert_allclose(
        s.values.reshape(-1), np.asarray(field.at(points)), rtol=0, atol=ATOL
    )


def test_points_outside_the_mesh_are_nan_and_the_others_are_read(potential):
    x = np.array([1.0, 3.0, 5.0, 6.0]) * UM  # the mesh ends at x = 4 um
    s = gfem.sample(potential["mid"], x=x, y=1.5 * UM, z=0.3 * UM)
    np.testing.assert_array_equal(np.isnan(s.values), [False, False, True, True])
    np.testing.assert_allclose(s.values[:2], 0.6, rtol=0, atol=ATOL)


def test_nan_is_exactly_where_the_locator_says_the_field_is_undefined(potential):
    field = potential["mid"]
    x = np.linspace(-1.0, 5.0, 13) * UM
    y = np.linspace(-0.5, 3.5, 9) * UM
    s = gfem.sample(field, x=x, y=y, z=0.3 * UM)
    xx, yy = np.meshgrid(x, y)
    points = np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, 0.3 * UM)], axis=1)
    covered = engine().covered(field.mesh, layout(field), points)
    np.testing.assert_array_equal(np.isnan(s.values).ravel(), ~covered)
    # and `at` accepts every covered point and refuses an uncovered one
    field.at(points[covered])
    with pytest.raises(ValueError, match="outside the mesh"):
        field.at(points[~covered][:1])


def test_a_zero_value_is_not_nan(potential):
    # the "top" potential is 0 on the bottom plate: defined, and exactly a number
    s = gfem.sample(potential["mid"], x=2 * UM, y=1 * UM, z=np.array([0.0, 0.25]) * UM)
    assert not np.isnan(s.values).any()
    assert abs(s.values[0]) <= ATOL


def test_inside_an_excluded_volume_is_nan(tmp_path):
    path = tmp_path / "plate.msh"
    sm.write_msh22(
        path, sm.plate(4.0, 3.0, (("metal", 0.5), ("oxide", 0.5)), (1, 1, 1))
    )
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"oxide": gfem.Material(eps_r=3.9)},
        excluded=("metal",),
    )
    problem = gfem.Electrostatic(terminals={"t": "top"}, ground="metal__oxide")
    field = gfem.solve(model, problem).potential["t"]
    s = gfem.sample(field, x=2 * UM, y=1 * UM, z=np.array([0.25, 0.75]) * UM)
    assert np.isnan(s.values[0])
    assert abs(s.values[1] - 0.5) <= ATOL


def test_a_real_field_with_a_negative_peak_is_flipped_and_stays_real(potential):
    field = potential["mid"]
    negative = dataclasses.replace(field, coefficients=-field.coefficients)
    z = np.linspace(0.0, 0.75, 7) * UM
    s = gfem.sample(negative, x=2 * UM, y=1 * UM, z=z, phase="peak")
    assert not np.iscomplexobj(s.values)
    np.testing.assert_allclose(s.values, _mid(z / UM), rtol=0, atol=ATOL)


# --- extent -------------------------------------------------------------------------


def test_extent_is_the_pixel_edges_of_the_horizontal_then_vertical_axis(potential):
    x = np.array([1.0, 2.0, 3.0]) * UM
    z = np.array([0.1, 0.3]) * UM
    s = gfem.sample(potential["mid"], x=x, y=1.5 * UM, z=z)
    # edges half a step beyond the end points; each coordinate is a float product,
    # so the edges match to a few ulp of the 1e-6 scale
    np.testing.assert_allclose(
        s.extent, np.array([0.5, 3.5, 0.0, 0.4]) * UM, rtol=1e-12, atol=1e-12 * UM
    )


def test_extent_of_uneven_coordinates_uses_the_end_steps(potential):
    x = np.array([0.5, 1.5, 3.5]) * UM  # steps 1 and 2
    z = np.array([0.1, 0.2, 0.7]) * UM  # steps 0.1 and 0.5
    s = gfem.sample(potential["mid"], x=x, y=1.5 * UM, z=z)
    np.testing.assert_allclose(
        s.extent, np.array([0.0, 4.5, 0.05, 0.95]) * UM, rtol=1e-12, atol=1e-12 * UM
    )


# --- 3D vector: an eigenmode --------------------------------------------------------

L, W, H = 10.0, 2.0, 1.0  # mm
EPS = 4.0


@pytest.fixture(scope="module")
def mode(tmp_path_factory):
    path = tmp_path_factory.mktemp("line") / "line.msh"
    sm.write_msh22(path, sm.strip_line(L, W, H, (20, 1, 1)))
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={"dielectric": gfem.Material(eps_r=EPS)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
    )
    return gfem.solve(model, gfem.Eigenmode(target=8e9)).e_field(0)


MM = 1e-3
MX = np.linspace(0.5, 9.5, 5) * MM
MY = np.linspace(0.3, 1.7, 3) * MM
MZ = 0.4 * MM


def test_a_vector_plane_keeps_a_last_axis_of_three_components(mode):
    s = gfem.sample(mode, x=MX, y=MY, z=MZ)
    assert s.values.shape == (3, 5, 3)
    assert s.dims == ("y", "x")
    assert (s.quantity, s.unit) == ("E", "V/m")
    for i, yi in enumerate(MY):
        for j, xj in enumerate(MX):
            read = np.asarray(mode.at([xj, yi, MZ]))
            # one point through `at` alone against the same point inside a batch
            np.testing.assert_allclose(
                s.values[i, j], read, rtol=0, atol=1e-9 * np.abs(read).max()
            )


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_a_component_keeps_that_column_and_is_a_scalar(mode, axis):
    full = gfem.sample(mode, x=MX, y=MY, z=MZ)
    one = gfem.sample(mode, x=MX, y=MY, z=MZ, component=axis)
    assert one.values.shape == (3, 5)
    assert one.quantity == "E" + axis
    np.testing.assert_array_equal(one.values, full.values[..., "xyz".index(axis)])


def test_the_magnitude_is_the_real_norm_of_the_components(mode):
    full = gfem.sample(mode, x=MX, y=MY, z=MZ)
    mag = gfem.sample(mode, x=MX, y=MY, z=MZ, component="magnitude")
    assert mag.quantity == "|E|"
    assert not np.iscomplexobj(mag.values)
    # two different sums of squares, one rounding each: a few ulp
    np.testing.assert_allclose(
        mag.values, np.linalg.norm(full.values, axis=-1), rtol=1e-13, atol=0
    )


def test_a_peak_phase_makes_the_largest_entry_real_and_positive(mode):
    full = gfem.sample(mode, x=MX, y=MY, z=MZ)
    # an eigenmode's gauge is arbitrary: make sure the test turns something
    turned = gfem.sample(mode, x=MX, y=MY, z=MZ, phase="peak")
    k = np.unravel_index(np.argmax(np.abs(full.values)), full.values.shape)
    top = np.abs(full.values[k])
    # arg and exp are good to an ulp, the product to one more: 1e-14 relative
    # leaves a margin of ~45 ulp
    assert abs(turned.values[k].imag) <= 1e-14 * top
    assert turned.values[k].real > 0
    # one unit-modulus factor turns every entry
    factor = turned.values[k] / full.values[k]
    np.testing.assert_allclose(
        turned.values, factor * full.values, rtol=0, atol=1e-14 * top
    )
    assert abs(abs(factor) - 1) <= 1e-14


def test_peak_phase_ignores_nan(mode):
    x = np.array([2.0, 5.0, 12.0]) * MM  # the last is outside the line
    s = gfem.sample(mode, x=x, y=1 * MM, z=MZ, phase="peak")
    assert np.isnan(s.values[2]).all()
    assert np.isfinite(s.values[:2]).all()
    flat = s.values[:2].reshape(-1)
    peak = flat[np.abs(flat).argmax()]
    assert peak.real > 0
    # arg, exp and the product: a few ulp of the peak
    assert abs(peak.imag) <= 1e-14 * abs(peak)


def test_the_repr_states_what_was_sampled(mode):
    text = repr(gfem.sample(mode, x=np.array([2.0, 12.0]) * MM, y=MY, z=MZ))
    assert text.startswith("FieldSample(E, V/m, complex, plane (y: 3, x: 2)")
    assert "z=0.0004 m" in text
    assert text.endswith("3 NaN)")


# --- 2D mesh: a quadratic set on the plane ------------------------------------------


def _area(c):
    return "left" if c[0] < 2 else "right"


def _outer(c):
    eps = 1e-9
    on = c[0] < eps or c[0] > 4 - eps or c[1] < eps or c[1] > 3 - eps
    return "outer" if on else ""


@pytest.fixture(scope="module")
def mesh2d(tmp_path_factory):
    """A 4 um x 3 um rectangle of two areas, "left" (x < 2 um) and "right"."""
    edges = (np.linspace(0, 4, 5), np.linspace(0, 3, 4), np.linspace(0, 1, 2))
    face = sm.z0_face(sm.structured(edges, _area, _outer))
    path = tmp_path_factory.mktemp("face") / "face.msh"
    return gfem.Mesh.from_gmsh(sm.write_msh22(path, face), length_unit="um")


def _quadratic(x, y):
    return (x / UM) ** 2 - 2 * (x / UM) * (y / UM) + 0.5 * (y / UM) ** 2 + x / UM - 3


def _field2d(mesh, support=("left", "right")):
    """The quadratic, times 1 - 2i, interpolated in P2 (exactly)."""
    built, fes, _ = fe_space(mesh, support, (), "h1", 2)
    gf = ngs.GridFunction(fes)
    gf.Set(_quadratic(ngs.x * built.scale, ngs.y * built.scale))
    return gfem.Field(
        coefficients=(1 - 2j) * gf.vec.FV().NumPy().copy(),
        mesh=mesh,
        quantity="Ez",
        unit="V/m",
        space="h1",
        order=2,
        support=support,
        omega=2 * np.pi * 1e9,
    )


def test_a_2d_plane_has_rows_along_y_and_is_the_exact_quadratic(mesh2d):
    x = np.array([0.5, 1.5, 2.5, 3.5]) * UM
    y = np.array([0.5, 1.0, 2.5]) * UM
    s = gfem.sample(_field2d(mesh2d), x=x, y=y)
    assert s.dims == ("y", "x")
    assert s.values.shape == (3, 4)
    assert s.z is None
    xx, yy = np.meshgrid(x, y)
    # the quadratic is in the P2 space: round-off of values up to ~20
    np.testing.assert_allclose(
        s.values, (1 - 2j) * _quadratic(xx, yy), rtol=0, atol=ATOL
    )
    np.testing.assert_allclose(
        s.extent, np.array([0.0, 4.0, 0.25, 3.25]) * UM, rtol=1e-12, atol=1e-12 * UM
    )


def test_a_2d_line_with_a_fixed_x_is_a_function_of_y(mesh2d):
    y = np.linspace(0.2, 2.8, 6) * UM
    s = gfem.sample(_field2d(mesh2d), x=1.5 * UM, y=y)
    assert s.dims == ("y",)
    np.testing.assert_allclose(
        s.values, (1 - 2j) * _quadratic(1.5 * UM, y), rtol=0, atol=ATOL
    )


def test_a_2d_support_left_of_the_interface_is_nan_to_its_right(mesh2d):
    field = _field2d(mesh2d, support=("left",))
    x = np.array([0.5, 1.5, 2.5, 3.5]) * UM
    s = gfem.sample(field, x=x, y=np.array([0.5, 2.5]) * UM)
    np.testing.assert_array_equal(np.isnan(s.values), [[False, False, True, True]] * 2)
    assert np.isfinite(s.values[:, :2]).all()


def test_the_magnitude_of_a_complex_scalar_is_its_modulus(mesh2d):
    x = np.array([0.5, 1.5]) * UM
    s = gfem.sample(_field2d(mesh2d), x=x, y=1.0 * UM, component="magnitude")
    assert s.quantity == "|Ez|"
    expected = np.sqrt(5) * np.abs(_quadratic(x, 1.0 * UM))
    np.testing.assert_allclose(s.values, expected, rtol=1e-12, atol=0)


# --- mode profiles ------------------------------------------------------------------

F = 50e9
LINE_OPTIONS = gfem.SolverOptions(order=3)


@pytest.fixture(scope="module")
def line_modes():
    mesh = gfem.Mesh.from_gmsh(LINE_DATA / "line2d.msh", length_unit="mm")
    model = gfem.Model(
        mesh,
        materials={
            "feed": gfem.Material(eps_r=4.0),
            "design": gfem.Material(eps_r=4.0),
        },
        boundaries=(),
        ports=(
            gfem.WavePort("p1", "port1", pec_edges=("side",)),
            gfem.WavePort("p2", "port2"),
        ),
    )
    out = {}
    for pol in ("Ez", "Hz"):
        problem = gfem.PortMode("p1", [F, 1.1 * F], polarization=pol)
        out[pol] = gfem.solve(model, problem, options=LINE_OPTIONS)
    return out


def test_a_line_port_profile_picks_its_frequency_row_and_nans_off_the_guide(line_modes):
    result = line_modes["Ez"]
    y = np.array([1.0, 3.0, 7.0]) * MM  # the port line spans y in [0, 6] mm
    s = gfem.sample(result, x=0.0, y=y, frequency=1.1 * F)
    assert (s.quantity, s.unit, s.dims) == ("Ez", "V/m", ("y",))
    assert s.z is None
    assert np.isnan(s.values[2])
    # the unsampled read gives an exact 0 there: NaN is not that zero
    read = np.asarray(result.e_field.at(np.stack([np.zeros(3), y], axis=1)))
    assert read[1, 2] == 0
    np.testing.assert_allclose(s.values[:2], read[1, :2], rtol=1e-12, atol=0)
    first = gfem.sample(result, x=0.0, y=y[:2], frequency=F)
    np.testing.assert_allclose(first.values, read[0, :2], rtol=1e-12, atol=0)
    assert not np.allclose(first.values, s.values[:2])


def test_an_hz_line_port_reads_its_h_field(line_modes):
    result = line_modes["Hz"]
    assert result.e_field is None
    s = gfem.sample(result, x=0.0, y=np.array([1.0, 3.0]) * MM, frequency=F)
    assert (s.quantity, s.unit) == ("Hz", "A/m")
    read = np.asarray(result.h_field.at(np.array([[0.0, 1e-3], [0.0, 3e-3]])))
    np.testing.assert_allclose(s.values, read[0], rtol=1e-12, atol=0)


def test_the_frequency_is_matched_to_one_in_a_billion(line_modes):
    result = line_modes["Ez"]
    y = np.array([1.0, 3.0]) * MM
    near = gfem.sample(result, x=0.0, y=y, frequency=F * (1 + 1e-10))
    exact = gfem.sample(result, x=0.0, y=y, frequency=F)
    np.testing.assert_array_equal(near.values, exact.values)
    with pytest.raises(
        ValueError, match=r"No mode at .* Hz; the frequencies are 5e\+10"
    ):
        gfem.sample(result, x=0.0, y=y, frequency=F * (1 + 1e-6))


def test_two_frequencies_need_a_choice(line_modes):
    with pytest.raises(
        ValueError, match=r"solved at 5e\+10, 5\.5e\+10 Hz; pass frequency="
    ):
        gfem.sample(line_modes["Ez"], x=0.0, y=np.array([1.0, 3.0]) * MM)


def test_one_frequency_needs_no_choice():
    mesh = gfem.Mesh.from_gmsh(LINE_DATA / "line2d.msh", length_unit="mm")
    model = gfem.Model(
        mesh,
        materials={"feed": gfem.Material(), "design": gfem.Material()},
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )
    result = gfem.solve(model, gfem.PortMode("p1", F, polarization="Ez"))
    s = gfem.sample(result, x=0.0, y=np.array([1.0, 3.0]) * MM)
    assert s.values.shape == (2,)
    assert np.isfinite(s.values).all()


def test_points_off_the_port_line_still_raise(line_modes):
    with pytest.raises(ValueError, match="not on the line"):
        gfem.sample(line_modes["Ez"], x=1e-3, y=np.array([1.0, 3.0]) * MM, frequency=F)


def test_a_line_port_lies_in_the_xy_plane(line_modes):
    with pytest.raises(ValueError, match=r"a 2D mesh lies in the \(x, y\) plane"):
        gfem.sample(
            line_modes["Ez"], x=0.0, y=np.array([1.0, 3.0]) * MM, z=0.0, frequency=F
        )


@pytest.fixture(scope="module")
def slab_mode():
    mesh = gfem.Mesh.from_gmsh(DATA / "slab_waveguide.msh", length_unit="mm")
    model = gfem.Model(
        mesh,
        materials={"slab": gfem.Material(eps_r=4.0), "air": gfem.Material()},
        boundaries=[gfem.PEC("walls")],
        ports=[gfem.WavePort("p1", "port1")],
    )
    return gfem.solve(
        model, gfem.PortMode("p1", [16e9]), options=gfem.SolverOptions(order=2)
    )


SX = np.array([5.0, 15.0, 30.0]) * MM  # the guide is 22.86 mm wide
SY = np.array([2.0, 8.0]) * MM


def test_a_planar_port_profile_is_a_vector_plane_with_nan_outside_the_section(
    slab_mode,
):
    s = gfem.sample(slab_mode, x=SX, y=SY, z=0.0)
    assert (s.quantity, s.unit, s.dims) == ("E", "V/m", ("y", "x"))
    assert s.values.shape == (2, 3, 3)
    assert np.isnan(s.values[:, 2]).all()
    assert np.isfinite(s.values[:, :2]).all()
    points = np.array([[SX[j], SY[i], 0.0] for i in range(2) for j in range(2)])
    read = np.asarray(slab_mode.e_field.at(points))[0]
    np.testing.assert_allclose(
        s.values[:, :2].reshape(-1, 3),
        read,
        rtol=1e-12,
        atol=1e-12 * np.abs(read).max(),
    )
    z = gfem.sample(slab_mode, x=SX, y=SY, z=0.0, component="z")
    assert z.values.shape == (2, 3)


def test_a_planar_port_refuses_points_off_its_plane(slab_mode):
    with pytest.raises(ValueError, match="is not on the plane of wave port 'p1'"):
        gfem.sample(slab_mode, x=SX, y=SY, z=1e-3)


# --- refusals -----------------------------------------------------------------------


def test_zero_arrays_name_field_at(potential):
    with pytest.raises(ValueError, match=r"one point, read it with Field\.at"):
        gfem.sample(potential["mid"], x=1 * UM, y=1 * UM, z=0.3 * UM)


def test_three_arrays_are_a_volume(potential):
    a = np.array([1.0, 2.0]) * UM
    with pytest.raises(ValueError, match="three varying coordinates make a volume"):
        gfem.sample(potential["mid"], x=a, y=a, z=a)


def test_a_3d_mesh_needs_z(potential):
    with pytest.raises(ValueError, match="a 3D mesh needs x, y and z"):
        gfem.sample(potential["mid"], x=np.array([1.0, 2.0]) * UM, y=1 * UM)


def test_a_2d_mesh_lies_in_the_xy_plane(mesh2d):
    with pytest.raises(ValueError, match=r"a 2D mesh lies in the \(x, y\) plane"):
        gfem.sample(_field2d(mesh2d), x=np.array([1.0, 2.0]) * UM, y=1 * UM, z=0.0)


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (np.array([1.0]), "x varies: give at least 2 values, got 1"),
        (np.array([1.0, np.nan]), "x must be finite"),
        (np.array([1.0, np.inf]), "x must be finite"),
        (np.ones((2, 2)), r"x must be a number or a 1D array, got shape \(2, 2\)"),
        (np.nan, "x must be finite"),
        (np.array([1.0, 3.0, 2.0]), "x must be strictly increasing or strictly"),
        (np.array([1.0, 1.0, 2.0]), "x must be strictly increasing or strictly"),
    ],
)
def test_a_coordinate_is_a_finite_number_or_a_1d_array_of_two_or_more(
    potential, bad, message
):
    with pytest.raises(ValueError, match=message):
        gfem.sample(potential["mid"], x=bad, y=np.array([1.0, 2.0]) * UM, z=0.3 * UM)


def test_a_component_of_a_scalar_field_is_refused(potential):
    with pytest.raises(ValueError, match=r"component='x' needs a vector field.*'V'"):
        gfem.sample(
            potential["mid"],
            x=np.array([1.0, 2.0]) * UM,
            y=1 * UM,
            z=0.3 * UM,
            component="x",
        )


def test_an_unknown_component_is_refused(potential):
    with pytest.raises(
        ValueError, match="component must be 'x', 'y', 'z', 'magnitude'"
    ):
        gfem.sample(
            potential["mid"],
            x=np.array([1.0, 2.0]) * UM,
            y=1 * UM,
            z=0.3 * UM,
            component="w",
        )


def test_an_unknown_phase_is_refused(potential):
    with pytest.raises(ValueError, match="phase must be 'peak' or None, got 'zero'"):
        gfem.sample(
            potential["mid"],
            x=np.array([1.0, 2.0]) * UM,
            y=1 * UM,
            z=0.3 * UM,
            phase="zero",
        )


def test_a_peak_phase_of_a_magnitude_is_refused(potential):
    with pytest.raises(ValueError, match="a magnitude has no phase"):
        gfem.sample(
            potential["mid"],
            x=np.array([1.0, 2.0]) * UM,
            y=1 * UM,
            z=0.3 * UM,
            component="magnitude",
            phase="peak",
        )


def test_frequency_with_a_field_is_refused(potential):
    with pytest.raises(
        ValueError, match="a field is at one frequency, pick it from the result"
    ):
        gfem.sample(
            potential["mid"],
            x=np.array([1.0, 2.0]) * UM,
            y=1 * UM,
            z=0.3 * UM,
            frequency=1e9,
        )


def test_a_bare_port_mode_field_is_refused_with_the_remedy(line_modes):
    with pytest.raises(TypeError, match="pass the result, not its e_field"):
        gfem.sample(line_modes["Ez"].e_field, x=0.0, y=np.array([1.0, 3.0]) * MM)


def test_a_field_map_is_refused_with_the_remedy(potential):
    with pytest.raises(TypeError, match="not a FieldMap: pick a label"):
        gfem.sample(potential, x=np.array([1.0, 2.0]) * UM, y=1 * UM, z=0.3 * UM)


def test_reduced_fields_are_refused_with_the_remedy(potential):
    field = potential["mid"]
    reduced = ReducedFields(
        basis=jnp.real(field.coefficients)[:, None],
        coordinates=jnp.ones((1, 1), complex),
        omega=jnp.ones(1),
        mesh=field.mesh,
        quantity=field.quantity,
        unit=field.unit,
        space=field.space,
        order=field.order,
        support=field.support,
    )
    with pytest.raises(TypeError, match="not a sequence of fields: index one"):
        gfem.sample(reduced, x=np.array([1.0, 2.0]) * UM, y=1 * UM, z=0.3 * UM)


def test_something_else_is_refused():
    with pytest.raises(
        TypeError, match=r"reads a gfem\.Field or a gfem\.PortModeResult, got str"
    ):
        gfem.sample("field", x=np.array([1.0, 2.0]) * UM, y=1 * UM, z=0.3 * UM)


def test_a_mode_result_without_a_field_is_refused():
    result = gfem.PortModeResult(
        port="p",
        mode=1,
        frequency=jnp.array([F]),
        gamma=jnp.array([1j]),
        Z_PV=jnp.array([np.nan]),
        residual=jnp.zeros(1),
        solved=jnp.array([True]),
    )
    with pytest.raises(ValueError, match="this mode result holds no field"):
        gfem.sample(result, x=0.0, y=np.array([1.0, 2.0]) * MM)


def test_traced_coefficients_are_refused(potential):
    field = potential["mid"]

    def run(c):
        traced = dataclasses.replace(field, coefficients=c)
        return gfem.sample(
            traced, x=np.array([1.0, 2.0]) * UM, y=1 * UM, z=0.3 * UM
        ).values

    with pytest.raises(
        TypeError, match=r"needs concrete values and cannot run under jax.jit"
    ):
        jax.jit(run)(field.coefficients)


def test_traced_coordinates_are_refused(potential):
    field = potential["mid"]

    def run(x):
        return gfem.sample(field, x=x, y=1 * UM, z=0.3 * UM).values

    with pytest.raises(
        TypeError, match=r"needs concrete values and cannot run under jax.jit"
    ):
        jax.jit(run)(jnp.array([1.0, 2.0]) * UM)


def test_a_traced_mode_frequency_is_refused(line_modes):
    result = line_modes["Ez"]

    def run(f):
        traced = dataclasses.replace(result, frequency=f)
        return gfem.sample(
            traced, x=0.0, y=np.array([1.0, 3.0]) * MM, frequency=F
        ).values

    with pytest.raises(
        TypeError, match=r"needs concrete values and cannot run under jax.jit"
    ):
        jax.jit(run)(result.frequency)


def test_sample_and_field_sample_are_public():
    assert {"sample", "FieldSample"} <= set(gfem.__all__)
    assert gfem.sample.__module__ == "gfem._sample"


# --- building a FieldSample by hand -------------------------------------------------


def _hand(**changes):
    parts = {
        "values": np.zeros((2, 3)),
        "x": np.array([0.0, 1.0, 2.0]),
        "y": np.array([0.0, 1.0]),
        "z": 0.5,
        "dims": ("y", "x"),
        "quantity": "V",
        "unit": "V",
    }
    return gfem.FieldSample(**{**parts, **changes})


def test_a_sample_built_by_hand_holds_numpy_arrays():
    s = _hand(values=[[0, 1, 2], [3, 4, 5]], x=[0, 1, 2], y=[0, 1], z=0.5)
    assert isinstance(s.values, np.ndarray)
    assert s.z.shape == ()
    assert s.x.shape == (3,)
    assert _hand(z=None, dims=("y", "x")).z is None
    assert _hand(values=np.zeros((2, 3, 3))).values.shape == (2, 3, 3)
    line = _hand(values=np.zeros(3), y=0.0, dims=("x",))
    assert line.dims == ("x",)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"dims": ()}, "dims must name one or two different axes"),
        ({"dims": ("x", "x")}, "dims must name one or two different axes"),
        ({"dims": ("x", "y", "z")}, "dims must name one or two different axes"),
        ({"dims": ("y", "w")}, "dims must be taken from 'x', 'y', 'z'"),
        ({"x": np.array([0.0, 1.0])}, r"x varies .*length of values' axis 1 \(3\)"),
        ({"x": np.zeros((3, 1))}, r"x varies .*got shape \(3, 1\)"),
        ({"y": 0.0}, r"y varies .*got shape \(\)"),
        ({"x": None}, "x is missing: only a fixed z may be None"),
        ({"z": np.array([0.0, 1.0])}, r"z is fixed .*must be a number \(0-d\)"),
        (
            {"dims": ("y", "z"), "z": None, "x": 0.0},
            "z is missing: only a fixed z may be None",
        ),
        ({"values": np.zeros((2, 3, 2))}, "at most one trailing axis of 3"),
        ({"values": np.zeros((2, 3, 3, 3))}, "at most one trailing axis of 3"),
        ({"values": np.zeros(2), "dims": ("y", "x")}, "one axis per dim"),
    ],
)
def test_a_sample_built_by_hand_that_does_not_fit_together_is_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        _hand(**changes)


def test_a_decreasing_coordinate_is_sampled_and_has_its_extent(potential):
    z = np.array([0.3, 0.1]) * UM
    s = gfem.sample(potential["mid"], x=np.array([1.0, 2.0]) * UM, y=1.5 * UM, z=z)
    # edges half a (negative) step beyond the end points
    np.testing.assert_allclose(
        s.extent, np.array([0.5, 2.5, 0.4, 0.0]) * UM, rtol=1e-12, atol=1e-12 * UM
    )
    assert all(isinstance(e, float) for e in s.extent)


@pytest.mark.parametrize(
    ("x", "message"),
    [
        (np.array([1.0]), "x varies: give at least 2 values, got 1"),
        (np.array([0.0, 2.0, 1.0]), "x must be strictly increasing or strictly"),
        (np.array([0.0, 0.0]), "x must be strictly increasing or strictly"),
    ],
)
def test_a_sample_built_by_hand_needs_two_strictly_monotonic_values(x, message):
    with pytest.raises(ValueError, match=message):
        gfem.FieldSample(
            values=np.zeros(len(x)),
            x=x,
            y=np.asarray(0.0),
            z=np.asarray(0.0),
            dims=("x",),
            quantity="V",
            unit="V",
        )
