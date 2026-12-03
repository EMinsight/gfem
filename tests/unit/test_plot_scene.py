"""``gfem.plot`` 3D scenes: ``field3d``, ``arrows3d`` and ``theme`` on tiny analytic fields.

Three tiers. A: no pyvista needed (errors, ramp rule, literals). B: pyvista but no
render (actors, ranges, names, point sets). C: an off-screen render. No solve:
every field is an analytic function interpolated into its space.
"""

# Verbatim error messages are long.
# ruff: noqa: E501, ARG001, ARG005, PLR0917

import dataclasses
import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib as mpl
import ngsolve as ngs
import numpy as np
import pytest
import structured_meshes as sm

import gfem
import gfem.plot
from gfem._engine.fields import fe_space
from gfem._field import FieldMap
from gfem.plot._colormaps import ramp_name

UM = 1e-6
PHASOR = 1 + 0.5j
LAYERS = (("oxide", 0.5), ("nitride", 0.25))
# The plate is 4 x 3 um wide and 0.75 um thick; "oxide" is z < 0.5 um.
WIDTH, DEPTH, OXIDE_TOP, TOP = 4 * UM, 3 * UM, 0.5 * UM, 0.75 * UM
IMPORT_ERROR = 'gfem.plot 3D scenes need pyvista: pip install "gfem[plot]".'


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("mesh") / "plate.msh"
    sm.write_msh22(path, sm.plate(4.0, 3.0, LAYERS, (2, 2, 1)))
    return gfem.Mesh.from_gmsh(path)


def _field(mesh, cf, *, space, quantity, unit, factor=1.0, order=1):
    support = ("oxide", "nitride")
    _, fes, _ = fe_space(mesh, support, (), space, order)
    gf = ngs.GridFunction(fes)
    gf.Set(cf)
    return gfem.Field(
        coefficients=factor * gf.vec.FV().NumPy().copy(),
        mesh=mesh,
        quantity=quantity,
        unit=unit,
        space=space,
        order=order,
        support=support,
        omega=2 * np.pi * 1e9 if np.iscomplexobj(factor) else None,
    )


@pytest.fixture(scope="module")
def e_complex(mesh):
    """E = (-y, x, 0) times 1 + 0.5i, exact in the lowest-order edge space.

    In V/m the exported E_y is x / 1e-12 (see the field tests), so the largest
    |E_y| over any set of points that reaches x = 4 um is 4e6 |1 + 0.5i|.
    """
    cf = ngs.CF((-ngs.y, ngs.x, 0))
    return _field(mesh, cf, space="hcurl", quantity="E", unit="V/m", factor=PHASOR)


@pytest.fixture(scope="module")
def e_real(mesh):
    """The uniform real field E = (1, 0, 0) (1e6 V/m on the mesh's micrometres)."""
    return _field(mesh, ngs.CF((1, 0, 0)), space="hcurl", quantity="E", unit="V/m")


@pytest.fixture(scope="module")
def temperature(mesh):
    """T = 300 + x + y + z (micrometres), a real scalar in kelvin."""
    return _field(mesh, 300 + ngs.x + ngs.y + ngs.z, space="h1", quantity="T", unit="K")


@pytest.fixture(scope="module")
def steep(mesh):
    """(x / 4 um)**16, a real scalar over many decades."""
    return _field(mesh, (ngs.x / 4) ** 16, space="h1", quantity="S", unit="V")


@pytest.fixture(scope="module")
def mesh2d(tmp_path_factory):
    """A 4 um x 3 um rectangle of one area, "sheet"."""
    edges = (np.linspace(0, 4, 5), np.linspace(0, 3, 4), np.linspace(0, 1, 2))
    face = sm.z0_face(sm.structured(edges, lambda c: "sheet", lambda c: "outer"))
    path = tmp_path_factory.mktemp("face") / "face.msh"
    return gfem.Mesh.from_gmsh(sm.write_msh22(path, face), length_unit="um")


@pytest.fixture(scope="module")
def sheet(mesh2d):
    _, fes, _ = fe_space(mesh2d, ("sheet",), (), "h1", 1)
    gf = ngs.GridFunction(fes)
    gf.Set(1 + ngs.x)
    return gfem.Field(
        coefficients=gf.vec.FV().NumPy().copy(),
        mesh=mesh2d,
        quantity="V",
        unit="V",
        space="h1",
        order=1,
        support=("sheet",),
    )


@pytest.fixture
def make_plotter(pv):
    """Off-screen 64 x 64 plotters (no render happens in a tier B test), closed after."""
    made = []

    def make(theme=None):
        plotter = pv.Plotter(off_screen=True, window_size=(64, 64), theme=theme)
        made.append(plotter)
        return plotter

    yield make
    for plotter in made:
        plotter.close()


@pytest.fixture
def plotter(make_plotter):
    return make_plotter()


# --- tier A: nothing here needs pyvista ---------------------------------------


@pytest.mark.parametrize("function", ["field3d", "arrows3d"])
@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (
            "sample",
            "gfem.plot.{f} draws a gfem.Field on its mesh; draw a FieldSample with gfem.plot.field",
        ),
        (
            "map",
            "gfem.plot.{f} draws one gfem.Field; pick one from the FieldMap: fields[label]",
        ),
        (
            "port",
            "gfem.plot.{f} draws a field on the model's mesh; sample a port mode with gfem.sample and draw it with gfem.plot.field",
        ),
        ("other", "gfem.plot.{f} draws a gfem.Field, not str"),
    ],
)
def test_a_non_field_is_refused_with_the_right_call(function, bad, message):
    sample = gfem.FieldSample(
        values=np.ones((2, 2)),
        x=np.array([0.0, 1.0]),
        y=np.array([0.0, 1.0]),
        z=np.asarray(0.0),
        dims=("y", "x"),
        quantity="Ey",
        unit="V/m",
    )
    given = {
        "sample": sample,
        "map": FieldMap({}),
        "port": object.__new__(gfem.PortModeResult),
        "other": "field",
    }[bad]
    with pytest.raises(TypeError) as err:
        getattr(gfem.plot, function)(given, plotter=None)
    assert str(err.value) == message.format(f=function)


@pytest.mark.parametrize("function", ["field3d", "arrows3d"])
def test_a_distributed_piece_is_refused_before_anything_else(e_complex, function):
    piece = dataclasses.replace(e_complex, _comm=object())
    with pytest.raises(gfem.DistributedUnsupportedError):
        getattr(gfem.plot, function)(piece, plotter=None, z=0.0)


@pytest.mark.parametrize(
    ("function", "kwargs", "error", "message"),
    [
        (
            "field3d",
            {},
            ValueError,
            "gfem.plot.field3d draws a scalar; pick component='x', 'y', 'z' or 'magnitude', or draw the vectors with gfem.plot.arrows3d",
        ),
        (
            "field3d",
            {"x": 1.0, "z": 1.0, "component": "y"},
            ValueError,
            "give at most one of x=, y=, z=: a cut is one axis-aligned plane",
        ),
        (
            "field3d",
            {"z": np.array([0.0, 1.0]), "component": "y"},
            ValueError,
            "a cut plane is one coordinate in m; to read a grid of points use gfem.sample",
        ),
        (
            "arrows3d",
            {},
            ValueError,
            "gfem.plot.arrows3d draws on a plane; give one of x=, y=, z=",
        ),
        (
            "arrows3d",
            {"z": 0.1 * UM, "phase": 0.5, "regions": []},
            ValueError,
            "regions is empty; None draws the whole support",
        ),
        (
            "field3d",
            {"component": "y", "regions": []},
            ValueError,
            "regions is empty; None draws the whole support",
        ),
        (
            "field3d",
            {"component": "y", "kind": "nonsense"},
            ValueError,
            "unknown kind 'nonsense'",
        ),
        (
            "field3d",
            {"component": "y", "kind": "temperature", "phase": 1.0},
            ValueError,
            "phase= sets the instant of a signed field",
        ),
    ],
)
def test_argument_errors_come_before_the_pyvista_import(
    e_complex, monkeypatch, function, kwargs, error, message
):
    # a None entry makes `import pyvista` fail, so an ImportError would mean
    # the check ran after the import
    monkeypatch.setitem(sys.modules, "pyvista", None)
    with pytest.raises(error) as err:
        getattr(gfem.plot, function)(e_complex, plotter=None, **kwargs)
    assert message in str(err.value)


def test_component_and_scalar_errors(temperature, e_real):
    with pytest.raises(ValueError) as err:
        gfem.plot.field3d(temperature, plotter=None, component="x")
    assert str(err.value) == "T is a scalar field; drop component="
    with pytest.raises(ValueError) as err:
        gfem.plot.arrows3d(temperature, plotter=None, z=0.0)
    assert str(err.value) == "gfem.plot.arrows3d draws a vector field"
    with pytest.raises(ValueError, match="a real sample has no phase"):
        gfem.plot.field3d(e_real, plotter=None, component="x", phase=1.0)
    with pytest.raises(ValueError, match="a phase needs a complex sample"):
        gfem.plot.field3d(e_real, plotter=None, component="x", kind="phase")
    with pytest.raises(ValueError, match="a real sample has no phase"):
        gfem.plot.arrows3d(e_real, plotter=None, z=0.0, phase=1.0)


def test_region_errors(e_complex):
    with pytest.raises(gfem.RegionNotFoundError):
        gfem.plot.field3d(e_complex, plotter=None, component="y", regions="air")
    narrow = dataclasses.replace(e_complex, support=("oxide",))
    with pytest.raises(ValueError) as err:
        gfem.plot.field3d(narrow, plotter=None, component="y", regions=["nitride"])
    assert (
        str(err.value)
        == "the field is not defined on 'nitride'; its support is ('oxide',)"
    )


def test_a_cut_on_a_2d_mesh_is_refused(sheet):
    for name in ("field3d", "arrows3d"):
        with pytest.raises(ValueError) as err:
            getattr(gfem.plot, name)(sheet, plotter=None, z=0.0)
        assert (
            str(err.value) == "a 2D mesh is drawn whole in its plane; drop x=, y=, z="
        )


@pytest.mark.parametrize("name", ["field3d", "arrows3d", "theme"])
def test_missing_pyvista_names_the_extra(e_complex, monkeypatch, name):
    monkeypatch.setitem(sys.modules, "pyvista", None)
    call = (
        (lambda: gfem.plot.theme("dark"))
        if name == "theme"
        else (
            lambda: getattr(gfem.plot, name)(
                e_complex, plotter=None, z=0.1 * UM, component="y"
            )
        )
    )
    with pytest.raises(ImportError) as err:
        call()
    assert str(err.value) == IMPORT_ERROR


def test_the_2d_functions_draw_without_pyvista(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyvista", None)
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    sample = gfem.FieldSample(
        values=np.arange(4.0).reshape(2, 2) + 1,
        x=np.array([0.0, 1e-6]),
        y=np.array([0.0, 1e-6]),
        z=np.asarray(0.0),
        dims=("y", "x"),
        quantity="Ey",
        unit="V/m",
    )
    try:
        assert gfem.plot.field(sample, ax=plt.figure().gca()) is not None
    finally:
        plt.close("all")


def test_the_ramp_follows_the_ink():
    # sRGB 0.667 (#aaaaaa) has relative luminance 0.40 and 0.8 (#cccccc) 0.60,
    # each 0.1 from the 0.5 threshold: no round-off decides them.
    assert ramp_name("signed", ink="#aaaaaa") == "gfem_signed"
    assert ramp_name("signed", ink="#cccccc") == "gfem_signed_dark"
    assert ramp_name("phase", ink=(0.9, 0.9, 0.9)) == "gfem_phase_dark"
    assert ramp_name("magnitude", ink="#262626") == "gfem_magnitude"
    assert ramp_name("temperature", ink="#ececea") == "gfem_temperature_dark"


def test_without_an_ink_the_ramp_reads_the_active_style():
    with mpl.rc_context({"text.color": "#ececea"}):
        assert ramp_name("signed") == "gfem_signed_dark"
        assert ramp_name("signed", ink=None) == "gfem_signed_dark"
    with mpl.rc_context({"text.color": "#262626"}):
        assert ramp_name("signed") == "gfem_signed"


def test_the_scene_literals_are_the_site_ground_and_ink():
    from gfem.plot import _rules

    assert _rules.SCENE_THEMES == {
        "light": {"background": "#f2f2f2", "ink": "#262626"},
        "dark": {"background": "#1b1b1b", "ink": "#ececea"},
    }


# --- tier B: pyvista, no render -----------------------------------------------


def _drawn(actor):
    return actor.mapper.dataset


def _cmap_name(actor):
    return actor.mapper.lookup_table.cmap.name


def test_theme_is_fresh_and_never_global(pv):
    before = pv.global_theme.to_dict()
    rc = dict(mpl.rcParams)
    dark = gfem.plot.theme("dark")
    assert dark is not gfem.plot.theme("dark")
    assert dark.background.hex_rgb == "#1b1b1b"
    assert dark.font.color.hex_rgb == "#ececea"
    light = gfem.plot.theme("light")
    assert (light.background.hex_rgb, light.font.color.hex_rgb) == (
        "#f2f2f2",
        "#262626",
    )
    assert isinstance(dark, pv.plotting.themes.DocumentTheme)
    with pytest.raises(ValueError, match="light"):
        gfem.plot.theme("sepia")
    assert pv.global_theme.to_dict() == before
    assert dict(mpl.rcParams) == rc


def test_a_surface_has_the_documented_range_title_and_ramp(e_complex, plotter, pv):
    before = pv.global_theme.to_dict()
    actor = gfem.plot.field3d(e_complex, plotter=plotter, component="y")
    assert isinstance(actor, pv.Actor)
    assert actor in plotter.renderer.actors.values()
    assert "Re Ey (V/m)" in plotter.scalar_bars
    low, high = actor.mapper.scalar_range
    # The expected peak is analytic: x reaches 4 um on the surface and E_y is
    # x / 1e-12 V/m times |1 + 0.5i|. The edge-space interpolation of this exact
    # field is a few small local solves (condition number below 10), so it is
    # exact to ~1e-14 relative; 1e-10 leaves margin without hiding a wrong unit.
    peak = WIDTH / 1e-12 * abs(PHASOR)
    np.testing.assert_allclose([low, high], [-peak, peak], rtol=1e-10)
    ds = _drawn(actor)
    drawn = ds.point_data["values_real"] + 1j * ds.point_data["values_imag"]
    # |.| of one array against another route to the same modulus: both are within
    # 2 ulp (4.4e-16 relative), far under 1e-12.
    np.testing.assert_allclose(high, np.hypot(drawn.real, drawn.imag).max(), rtol=1e-12)
    assert _cmap_name(actor) == "gfem_signed"
    assert pv.global_theme.to_dict() == before


def test_the_ramp_follows_the_plotters_ink_and_cmap_wins(e_complex, make_plotter):
    dark = make_plotter(gfem.plot.theme("dark"))
    assert (
        _cmap_name(gfem.plot.field3d(e_complex, plotter=dark, component="y"))
        == "gfem_signed_dark"
    )
    light = make_plotter(gfem.plot.theme("light"))
    assert (
        _cmap_name(gfem.plot.field3d(e_complex, plotter=light, component="y"))
        == "gfem_signed"
    )
    other = make_plotter()
    actor = gfem.plot.field3d(
        e_complex, plotter=other, component="y", cmap="viridis", opacity=0.5
    )
    assert _cmap_name(actor) == "viridis"
    assert actor.prop.opacity == 0.5
    # the plotter's own background and theme were left alone
    assert dark.background_color.hex_rgb == "#1b1b1b"
    assert other.background_color.hex_rgb == other.theme.background.hex_rgb


def test_the_signed_values_are_the_real_part_at_the_phase(e_complex, plotter):
    phase = 0.7
    actor = gfem.plot.field3d(e_complex, plotter=plotter, component="y", phase=phase)
    ds = _drawn(actor)
    x = ds.points[:, 0]
    expected = np.real(x / 1e-12 * PHASOR * np.exp(1j * phase))
    shown = ds.point_data["shown"]
    # VTK stores the points in float32 (relative error 6e-8 on x) and the field
    # fit is exact to ~1e-14, so the data compare to 1e-6 of the peak.
    np.testing.assert_allclose(shown, expected, rtol=0, atol=1e-6 * WIDTH / 1e-12)
    # the scale stays +-max|F| whatever the phase
    np.testing.assert_allclose(
        actor.mapper.scalar_range[1], WIDTH / 1e-12 * abs(PHASOR), rtol=1e-10
    )


def test_a_cut_plane_holds_only_points_on_the_plane(e_complex, plotter):
    z = 0.3 * UM
    actor = gfem.plot.field3d(e_complex, plotter=plotter, z=z, component="y")
    points = _drawn(actor).points
    assert len(points) > 0
    # float32 points: rounding of at most 6e-8 relative to the coordinate range
    np.testing.assert_allclose(points[:, 2], z, rtol=0, atol=1e-7 * WIDTH)
    # the cut reads the field inside, so x reaches 4 um on it too
    np.testing.assert_allclose(
        actor.mapper.scalar_range[1], WIDTH / 1e-12 * abs(PHASOR), rtol=1e-10
    )
    for axis, value in (("x", 2 * UM), ("y", 1 * UM)):
        other = gfem.plot.field3d(
            e_complex, plotter=plotter, component="y", **{axis: value}
        )
        pts = _drawn(other).points
        np.testing.assert_allclose(
            pts[:, "xyz".index(axis)], value, rtol=0, atol=1e-7 * WIDTH
        )


def test_the_surface_is_the_outer_skin_of_the_chosen_regions(e_complex, plotter):
    both = _drawn(gfem.plot.field3d(e_complex, plotter=plotter, component="y"))
    oxide = _drawn(
        gfem.plot.field3d(e_complex, plotter=plotter, component="y", regions="oxide")
    )
    tol = 1e-7 * WIDTH  # float32 points
    # the plate's skin: every point lies on one of the six faces
    skin = (
        (np.abs(both.points[:, 0]) < tol)
        | (np.abs(both.points[:, 0] - WIDTH) < tol)
        | (np.abs(both.points[:, 1]) < tol)
        | (np.abs(both.points[:, 1] - DEPTH) < tol)
        | (np.abs(both.points[:, 2]) < tol)
        | (np.abs(both.points[:, 2] - TOP) < tol)
    )
    assert skin.all()
    # no interior interface: nothing at the oxide-nitride plane inside the plate
    inner = np.abs(both.points[:, 2] - OXIDE_TOP) < tol
    interior = (
        inner
        & (both.points[:, 0] > tol)
        & (both.points[:, 0] < WIDTH - tol)
        & (both.points[:, 1] > tol)
        & (both.points[:, 1] < DEPTH - tol)
    )
    assert not interior.any()
    # the oxide alone has its own top, which is the interface
    assert oxide.bounds[5] == pytest.approx(OXIDE_TOP, abs=tol)
    assert both.bounds[5] == pytest.approx(TOP, abs=tol)
    tags = {r.name: r.tag for r in e_complex.mesh.regions}
    assert set(np.unique(oxide.cell_data["region"])) == {tags["oxide"]}
    assert set(np.unique(both.cell_data["region"])) == {tags["oxide"], tags["nitride"]}


def test_regions_pick_the_cut_cells_and_a_missed_plane_is_an_error(e_complex, plotter):
    tags = {r.name: r.tag for r in e_complex.mesh.regions}
    actor = gfem.plot.field3d(
        e_complex, plotter=plotter, z=0.6 * UM, component="y", regions=["nitride"]
    )
    assert set(np.unique(_drawn(actor).cell_data["region"])) == {tags["nitride"]}
    with pytest.raises(ValueError) as err:
        gfem.plot.field3d(
            e_complex, plotter=plotter, z=0.6 * UM, component="y", regions="oxide"
        )
    assert str(err.value).startswith(
        "nothing to draw: the plane z=6e-07 m does not cross"
    )
    assert "oxide" in str(err.value)


def test_a_magnitude_phase_and_temperature_have_their_rules(
    e_complex, temperature, plotter, make_plotter
):
    mag = gfem.plot.field3d(e_complex, plotter=plotter, component="magnitude")
    assert "|E| (V/m)" in plotter.scalar_bars
    low, high = mag.mapper.scalar_range
    assert low == 0.0
    # |E| = |1 + 0.5i| sqrt(x^2 + y^2) / 1e-12, largest at the corner (4, 3) um;
    # the fit is exact to ~1e-14 (see the surface test), so 1e-10 as there
    np.testing.assert_allclose(
        high, np.hypot(WIDTH, DEPTH) / 1e-12 * abs(PHASOR), rtol=1e-10
    )
    assert _cmap_name(mag) == "gfem_magnitude"

    other = make_plotter()
    phase = gfem.plot.field3d(e_complex, plotter=other, component="y", kind="phase")
    assert "arg Ey (rad)" in other.scalar_bars
    assert phase.mapper.scalar_range == pytest.approx((-np.pi, np.pi), abs=0)
    assert _cmap_name(phase) == "gfem_phase"
    # E_y vanishes on x = 0, so the argument is masked there (NaN)
    assert np.isnan(_drawn(phase).point_data["shown"]).any()

    third = make_plotter()
    temp = gfem.plot.field3d(temperature, plotter=third)
    assert "T (K)" in third.scalar_bars
    assert _cmap_name(temp) == "gfem_temperature"
    low, high = temp.mapper.scalar_range
    # T = 300 + x + y + z in um: from 300 to 307.75 on the plate's corners; the
    # fit is exact up to round-off of a few ulp of 300 (6e-14), so 1e-9
    np.testing.assert_allclose([low, high], [300.0, 307.75], rtol=0, atol=1e-9)


def test_a_log_scale_spans_three_decades_and_a_flat_field_is_refused(
    steep, temperature, plotter, make_plotter
):
    actor = gfem.plot.field3d(steep, plotter=plotter, kind="magnitude", log=True)
    assert "|S| (V, log scale)" in plotter.scalar_bars
    low, high = actor.mapper.scalar_range
    # peak / 10**3, both from the same peak: division by a power of ten is
    # within one ulp
    np.testing.assert_allclose(low, high / 1e3, rtol=1e-15)
    assert actor.mapper.lookup_table.log_scale
    assert _drawn(actor).point_data["shown"].min() >= low
    # T spans 300 to 307.75 K: a flat field for a log scale
    with pytest.raises(ValueError, match="log scale needs data over 3 decades"):
        gfem.plot.field3d(
            temperature, plotter=make_plotter(), kind="magnitude", log=True
        )


def test_a_scalar_bar_is_optional_and_kwargs_win(e_complex, plotter):
    gfem.plot.field3d(
        e_complex,
        plotter=plotter,
        component="y",
        colorbar=False,
        show_edges=True,
        clim=(-1.0, 1.0),
    )
    assert not plotter.scalar_bars


def test_a_2d_mesh_is_drawn_whole_in_its_plane(sheet, plotter):
    actor = gfem.plot.field3d(sheet, plotter=plotter)
    ds = _drawn(actor)
    np.testing.assert_allclose(ds.points[:, 2], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        [ds.bounds[1], ds.bounds[3]], [4 * UM, 3 * UM], rtol=1e-6
    )
    assert "V (V)" in plotter.scalar_bars


def test_arrows_are_a_grid_of_24_along_the_longer_side(e_real, plotter, pv):
    z = 0.3 * UM
    actor = gfem.plot.arrows3d(e_real, plotter=plotter, z=z)
    ds = _drawn(actor)
    n_arrow = ds.n_points // pv.Arrow().n_points
    # 24 bins along the 4 um side, a pitch of 4/24 um, and ceil(3 / pitch) = 18
    # along the 3 um side (3 / (4 / 24) = 18 up to round-off, hence the guard
    # in the rule), all inside the plate
    assert n_arrow == 24 * 18
    pitch = WIDTH / 24
    # the field is uniform and along x, so every arrow is the longest one, 1.6
    # pitches, centred on its point: the glyphs span 23 pitches between the
    # outer centres plus 1.6 pitches. The points are float32 (6e-8 relative);
    # 1e-6 covers that and the arrow tip geometry.
    span = ds.bounds[1] - ds.bounds[0]
    np.testing.assert_allclose(span, 23 * pitch + 1.6 * pitch, rtol=1e-6)
    # centred on the grid: the glyph box is symmetric about the plate's x range
    np.testing.assert_allclose(ds.bounds[0] + ds.bounds[1], WIDTH, rtol=1e-6)
    # the arrows lie along x, so their box is centred on the plane
    np.testing.assert_allclose(
        ds.bounds[4] + ds.bounds[5], 2 * z, rtol=0, atol=1e-6 * pitch
    )


def test_arrows_take_the_plotters_ink_and_kwargs_win(e_real, make_plotter, pv):
    dark = make_plotter(gfem.plot.theme("dark"))
    actor = gfem.plot.arrows3d(e_real, plotter=dark, z=0.3 * UM)
    assert pv.Color(actor.prop.color).hex_rgb == "#ececea"
    red = gfem.plot.arrows3d(e_real, plotter=dark, z=0.3 * UM, color="red")
    assert pv.Color(red.prop.color).name == "red"


def test_arrows_turn_with_the_phase_and_keep_their_scale(e_complex, make_plotter, pv):
    still = gfem.plot.arrows3d(e_complex, plotter=make_plotter(), z=0.3 * UM)
    turned = gfem.plot.arrows3d(
        e_complex, plotter=make_plotter(), z=0.3 * UM, phase=np.pi / 2
    )
    # the longest arrow is |F| over the plane at any phase, so no arrow of a
    # turned frame is longer than the 1.6 pitches of the still's reference
    pitch = WIDTH / 24
    reach = 1.6 * pitch
    for actor in (still, turned):
        ds = _drawn(actor)
        n = pv.Arrow().n_points
        boxes = ds.points.reshape(-1, n, 3)
        extent = np.linalg.norm(boxes.max(axis=1) - boxes.min(axis=1), axis=1)
        # an arrow's box is its length along its direction and the head width
        # across; no box is longer than the arrow plus its small head (< 0.5 x
        # length), a 1.5 allowance on the length
        assert extent.max() <= 1.5 * reach


def test_arrows_stay_in_the_chosen_regions(e_real, plotter):
    actor = gfem.plot.arrows3d(e_real, plotter=plotter, x=2 * UM, regions="oxide")
    ds = _drawn(actor)
    # the plane x = 2 um crosses the oxide over y in [0, 3] um, z in [0, 0.5] um:
    # the longer side is y (pitch 3 um / 24), and an arrow along x has no extent
    # in z beyond its head, so every glyph lies under the oxide's top plus the head
    pitch = DEPTH / 24
    assert ds.bounds[5] < OXIDE_TOP + pitch
    with pytest.raises(ValueError, match="does not cross"):
        gfem.plot.arrows3d(e_real, plotter=plotter, z=0.6 * UM, regions="oxide")


def test_nothing_global_changes(e_complex, plotter, pv):
    before = pv.global_theme.to_dict()
    rc = dict(mpl.rcParams)
    camera = plotter.camera_position
    background = plotter.background_color.hex_rgb
    gfem.plot.field3d(e_complex, plotter=plotter, z=0.3 * UM, component="y")
    gfem.plot.arrows3d(e_complex, plotter=plotter, z=0.3 * UM)
    assert pv.global_theme.to_dict() == before
    assert dict(mpl.rcParams) == rc
    assert plotter.background_color.hex_rgb == background
    assert plotter.camera_position == camera


def test_the_package_exports_the_scene_names():
    for name in ("field3d", "arrows3d", "theme"):
        assert name in gfem.plot.__all__


# --- tier C: an off-screen render ----------------------------------------------


def test_a_dark_scene_renders_on_the_dark_ground(e_complex, offscreen):
    plotter = offscreen.Plotter(
        off_screen=True, window_size=(64, 64), theme=gfem.plot.theme("dark")
    )
    try:
        gfem.plot.field3d(e_complex, plotter=plotter, z=0.3 * UM, component="y")
        image = plotter.screenshot(return_img=True)
    finally:
        plotter.close()
    corner = image[0, 0, :3].astype(int)
    # #1b1b1b is 27 per channel; an 8-bit render of a flat background is within
    # one level
    assert np.abs(corner - 27).max() <= 1


def test_the_scene_exports_to_offline_html_in_a_fresh_process(offscreen, tmp_path):
    # nest_asyncio2.apply() patches asyncio for the whole process and starts a
    # server thread, so the export runs in a child
    out = tmp_path / "scene.html"
    code = textwrap.dedent(
        """
        import sys
        import pyvista as pv
        import gfem.plot

        p = pv.Plotter(off_screen=True, window_size=(64, 64), theme=gfem.plot.theme("dark"))
        p.add_mesh(pv.Sphere(theta_resolution=8, phi_resolution=8))
        p.trame.export_html(sys.argv[1])
        p.close()
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(out)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-500:]
    data = Path(out).read_bytes()
    assert len(data) > 100_000
    assert b"vtk.js" in data
