"""``gfem.plot`` 3D scenes: ``field3d``, ``arrows3d`` and ``theme`` on tiny analytic fields.

Three tiers. A: no pyvista needed (errors, ramp rule, literals). B: pyvista but no
render (actors, ranges, names, point sets). C: an off-screen render. No solve:
every field is an analytic function interpolated into its space.
"""

# Verbatim error messages are long.
# ruff: noqa: E501, ARG001, ARG005, PLR0917

import dataclasses
import re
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
    # The skin's points are float64 copies of the samples, and the field is the
    # linear function x / 1e-12 * PHASOR: shown and expected differ by the round-off
    # of the nodal fit and of the phasor product, a few 1e-16 of the peak
    # (WIDTH / 1e-12 * |PHASOR| = 4.5e6) times the small constants of a P1
    # evaluation. 1e-12 of the peak leaves three orders of margin and still fails
    # on a phase error of 1e-9 rad.
    np.testing.assert_allclose(shown, expected, rtol=0, atol=1e-12 * WIDTH / 1e-12)
    # the scale stays +-max|F| whatever the phase
    np.testing.assert_allclose(
        actor.mapper.scalar_range[1], WIDTH / 1e-12 * abs(PHASOR), rtol=1e-10
    )


def test_a_cut_plane_holds_only_points_on_the_plane(e_complex, plotter):
    z = 0.3 * UM
    actor = gfem.plot.field3d(e_complex, plotter=plotter, z=z, component="y")
    points = _drawn(actor).points
    assert len(points) > 0
    # The slice's points are float64: a point on the plane is an edge interpolation
    # whose error is a few ulp of the coordinate range (1e-16 * 4e-6 m), so 1e-12 of
    # the plate width leaves four orders of margin.
    np.testing.assert_allclose(points[:, 2], z, rtol=0, atol=1e-12 * WIDTH)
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
            pts[:, "xyz".index(axis)], value, rtol=0, atol=1e-12 * WIDTH
        )


def test_the_surface_is_the_outer_skin_of_the_chosen_regions(e_complex, plotter):
    both = _drawn(gfem.plot.field3d(e_complex, plotter=plotter, component="y"))
    oxide = _drawn(
        gfem.plot.field3d(e_complex, plotter=plotter, component="y", regions="oxide")
    )
    # float64 points on mesh vertices that sit on the plate's faces: round-off of
    # the mesh coordinates only (1e-16 * 4e-6 m), 1e-12 of the width is a wide margin
    tol = 1e-12 * WIDTH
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
    # outer centres plus 1.6 pitches. The glyph points are float32, from pyvista's
    # arrow geometry (relative error 6e-8 per coordinate, a few of them add up to
    # 2e-7 at most); 1e-6 leaves a factor of 5.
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


# --- the skin merge ------------------------------------------------------------


def _reference_outer_faces(points, tets, diagonal):
    """The faces on the outside by an all-pairs KDTree merge of every sample point."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import KDTree

    scene = gfem.plot._scene
    pairs = KDTree(points).query_pairs(scene.MERGE * diagonal, output_type="ndarray")
    n = len(points)
    graph = coo_matrix(
        (np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])), shape=(n, n)
    )
    labels = connected_components(graph, directed=False)[1]
    every = tets[:, scene.TET_FACES].reshape(-1, 3)
    key = np.sort(labels[every], axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    outer = counts[inverse.reshape(-1)] == 1
    return every[outer], np.repeat(np.arange(len(tets)), 4)[outer]


def _canonical(points, faces, owner):
    """Each face as its sorted vertex coordinates plus its cell, in a fixed order."""
    rows = [
        (*sorted(map(tuple, points[f])), int(o))
        for f, o in zip(faces, owner, strict=True)
    ]
    return sorted(rows)


@pytest.mark.parametrize("which", ["plate", "oxide"])
def test_the_skin_merge_gives_the_faces_of_an_all_pairs_merge(e_complex, pv, which):
    # The same faces as the quadratic reference on the real samples (every face
    # compared by its vertex coordinates, exactly: both pick the same input points).
    grid = e_complex.to_pyvista()
    if which == "oxide":
        tag = e_complex.mesh.region("oxide").tag
        grid = grid.extract_cells(
            np.flatnonzero(np.asarray(grid.cell_data["region"]) == tag)
        )
    points = np.asarray(grid.points)
    tets = np.asarray(grid.cells_dict[pv.CellType.TETRA])
    diagonal = float(np.linalg.norm(np.ptp(points, axis=0)))
    got = gfem.plot._scene._outer_faces(points, tets, diagonal)
    want = _reference_outer_faces(points, tets, diagonal)
    assert len(got[0]) == len(want[0]) > 0
    assert _canonical(points, *got) == _canonical(points, *want)


def test_vertices_that_differ_by_round_off_merge_across_a_grid_boundary():
    scene = gfem.plot._scene
    tol = 1e-3
    boundary = 5 * tol  # a grid line of the merge
    # Two copies of one vertex, one each side of the line, 1e-3 of a cell apart: far
    # more than round-off, far less than the merge distance. A third vertex, 4 cells
    # away, stays itself.
    near = 1e-3 * tol
    points = np.array(
        [
            [boundary - near, 0.0, 0.0],
            [boundary + near, 0.0, 0.0],
            [boundary + 4 * tol, 0.0, 0.0],
        ]
    )
    cells = np.floor(points / tol)
    assert cells[0, 0] != cells[1, 0]  # the pair really straddles the line
    labels = scene._merge_labels(points, tol)
    assert labels[0] == labels[1]
    assert labels[2] != labels[0]
    # also along the other axes, and for a pair on a corner of the grid
    corner = np.array([2 * tol, 3 * tol, 4 * tol])
    points = np.array([corner - near, corner + near, corner + 3 * tol])
    assert len({tuple(c) for c in np.floor(points[:2] / tol)}) == 2
    labels = scene._merge_labels(points, tol)
    assert labels[0] == labels[1] != labels[2]


def test_a_shared_face_shifted_across_a_grid_line_is_still_interior(pv):
    scene = gfem.plot._scene
    # Two tetrahedra on one face, whose sample points for the shared face differ
    # by round-off, one copy each side of a merge grid line.
    top = np.array([[0.0, 0.0, 1.0]])
    face = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]])
    bottom = np.array([[0.0, 0.0, -1.0]])
    tol = scene.MERGE * float(np.linalg.norm([1.0, 1.0, 2.0]))
    # move the vertex (1, 0, 0) of the two copies to either side of a grid line,
    # 2e-2 tol apart (far below the merge distance). The moved vertex (0.5, 1, 0)
    # is inside the bounding box, so the box, hence tol, is unchanged; the assert
    # below checks the straddle anyway, with the tol the merge uses.
    line = np.round(0.5 / tol) * tol
    copy_a, copy_b = face.copy(), face.copy()
    copy_a[2, 0], copy_b[2, 0] = line - 1e-2 * tol, line + 1e-2 * tol
    points = np.vstack([copy_a, top, copy_b, bottom])
    tets = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    diagonal = float(np.linalg.norm(np.ptp(points, axis=0)))
    used = scene.MERGE * diagonal
    assert np.floor(copy_a[2, 0] / used) != np.floor(copy_b[2, 0] / used)
    faces, owner = scene._outer_faces(points, tets, diagonal)
    # each tetrahedron keeps its three outer faces; the shared one is dropped
    assert len(faces) == 6
    assert sorted(np.bincount(owner)) == [3, 3]


def test_the_skin_merge_scales_to_many_samples(pv):
    # 40 x 40 x 40 grid of tetrahedra with duplicated (jumping) samples: a merge by
    # a quadratic or all-pairs step would not finish in the budget; the unique
    # step leaves one representative per vertex.
    import time

    scene = gfem.plot._scene
    n = 40
    grid = pv.ImageData(dimensions=(n + 1,) * 3).cast_to_unstructured_grid()
    grid = grid.triangulate()
    vertices = np.asarray(grid.points)
    tets = np.asarray(grid.cells_dict[pv.CellType.TETRA])
    points = vertices[tets].reshape(-1, 3)  # every tetrahedron has its own points
    start = time.perf_counter()
    labels = scene._merge_labels(points, 1e-9 * n * np.sqrt(3))
    elapsed = time.perf_counter() - start
    assert len(np.unique(labels)) == len(vertices)
    # the samples number 4 per tetrahedron; the unique-and-merge step takes a few
    # seconds at most, the budget is generous for a slow runner
    assert elapsed < 60


# --- the 3D loop ---------------------------------------------------------------

SCENES = gfem.plot._scene.SCENES


class _Writer:
    """A stand-in for an imageio writer: it counts what it is given."""

    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


@pytest.fixture
def counting(monkeypatch):
    """Patch a plotter's writers and `write_frame`; return the log of the frames.

    Each log entry holds a copy of every actor's scalars (or glyph points) when
    `write_frame` is called, no render happens.
    """

    def install(plotter, actors):
        log = {"opened": [], "frames": [], "writer": None}

        def open_gif(path, fps=10, **kw):
            # pyvista's open_gif accepts the lowercase suffix only
            if Path(path).suffix != ".gif":
                raise ValueError("Unsupported extension. Use .gif")
            log["opened"].append(("gif", str(path), fps))
            log["writer"] = plotter.mwriter = _Writer()

        def open_movie(path, framerate=24, **kw):
            log["opened"].append(("movie", str(path), framerate))
            log["writer"] = plotter.mwriter = _Writer()

        def write_frame():
            log["frames"].append(
                [
                    np.array(SCENES[a].dataset.point_data["shown"])
                    if "shown" in SCENES[a].dataset.point_data
                    else np.array(SCENES[a].dataset.points)
                    for a in actors
                ]
            )

        monkeypatch.setattr(plotter, "open_gif", open_gif)
        monkeypatch.setattr(plotter, "open_movie", open_movie)
        monkeypatch.setattr(plotter, "write_frame", write_frame)
        return log

    return install


def test_loop_returns_a_scene_loop_and_exports_it(e_complex, plotter):
    actor = gfem.plot.field3d(e_complex, plotter=plotter, z=0.3 * UM, component="y")
    animation = gfem.plot.loop(actor, frames=np.int64(8), interval=50.0)
    assert isinstance(animation, gfem.plot.SceneLoop)
    assert (animation.frames, animation.interval) == (8, 50.0)
    assert "SceneLoop" in gfem.plot.__all__
    assert gfem.plot.loop(actor).frames == 32


@pytest.mark.parametrize("phase", [0.0, 0.7])
def test_each_frame_is_the_real_part_at_its_phase(e_complex, plotter, counting, phase):
    actor = gfem.plot.field3d(
        e_complex, plotter=plotter, z=0.3 * UM, component="y", phase=phase
    )
    ds = SCENES[actor].dataset
    values = np.asarray(ds.point_data["values_real"]) + 1j * np.asarray(
        ds.point_data["values_imag"]
    )
    clim = actor.mapper.scalar_range
    still = np.array(ds.point_data["shown"])
    log = counting(plotter, [actor])
    n = 6
    gfem.plot.loop(actor, frames=n).save("x.gif")
    assert len(log["frames"]) == n
    # A frame is Re(F e^{i(phi0 + 2 pi k / n)}) computed by the same formula in
    # another order of operations: the two differ by a few ulp of |F| <= 4.5e6 V/m
    # (4 products and sums of doubles, 2.2e-16 each), so 1e-12 of that is a wide
    # margin that still fails on any wrong phase (a step of 1 rad moves it by ~1e6).
    tol = 1e-12 * np.abs(values).max()
    for k, (frame,) in enumerate(log["frames"]):
        expected = np.real(values * np.exp(1j * (phase + 2 * np.pi * k / n)))
        assert np.abs(frame - expected).max() <= tol
    assert actor.mapper.scalar_range == clim
    assert log["writer"].closed
    assert plotter.mwriter is None
    # frame 0 is put back by copy, not recomputed: exactly the still's scalars
    assert np.array_equal(ds.point_data["shown"], still)
    assert log["opened"] == [("gif", "x.gif", 16.0)]


def test_a_movie_suffix_opens_a_movie_at_the_frame_rate(e_complex, plotter, counting):
    actor = gfem.plot.field3d(e_complex, plotter=plotter, z=0.3 * UM, component="y")
    log = counting(plotter, [actor])
    gfem.plot.loop(actor, frames=3, interval=40.0).save("x.webm")
    # 1000 / 40 = 25 frames per second exactly in binary floating point
    assert log["opened"] == [("movie", "x.webm", 25.0)]
    assert len(log["frames"]) == 3
    assert log["writer"].closed


def test_arrow_glyphs_turn_at_a_fixed_scale_and_come_back(e_complex, plotter, counting):
    arrows = gfem.plot.arrows3d(e_complex, plotter=plotter, z=0.3 * UM)
    ds = SCENES[arrows].dataset
    first = np.array(ds.points)
    log = counting(plotter, [arrows])
    n = 4
    gfem.plot.loop(arrows, frames=n).save("x.gif")
    assert len(log["frames"]) == n
    # frame 0 rebuilds the still's glyphs with the same operations on the same
    # data: same points to round-off only (tol 1e-12 of the plate width)
    assert np.abs(log["frames"][0][0] - first).max() <= 1e-12 * WIDTH
    # a quarter turn really moves them
    assert np.abs(log["frames"][1][0] - first).max() > 1e-3 * WIDTH
    # no frame overshoots the 1.6 pitch the scale was fixed for (1.5 allowance as
    # for a still)
    pitch = WIDTH / 24
    for (points,) in log["frames"]:
        boxes = points.reshape(-1, gfem.plot._scene._pyvista().Arrow().n_points, 3)
        extent = np.linalg.norm(boxes.max(axis=1) - boxes.min(axis=1), axis=1)
        assert extent.max() <= 1.5 * 1.6 * pitch
    assert np.array_equal(ds.points, first)
    assert log["writer"].closed


def test_a_field_and_its_arrows_loop_together(e_complex, plotter, counting):
    ey = gfem.plot.field3d(e_complex, plotter=plotter, z=0.3 * UM, component="y")
    arrows = gfem.plot.arrows3d(e_complex, plotter=plotter, z=0.3 * UM)
    log = counting(plotter, [ey, arrows])
    gfem.plot.loop(ey, arrows, frames=2).save("x.gif")
    assert [len(f) for f in log["frames"]] == [2, 2]


def test_the_writer_is_closed_and_the_scene_restored_when_a_frame_fails(
    e_complex, plotter, counting, monkeypatch
):
    actor = gfem.plot.field3d(e_complex, plotter=plotter, z=0.3 * UM, component="y")
    still = np.array(SCENES[actor].dataset.point_data["shown"])
    log = counting(plotter, [actor])

    def broken():
        raise OSError("disk full")

    monkeypatch.setattr(plotter, "write_frame", broken)
    with pytest.raises(OSError, match="disk full"):
        gfem.plot.loop(actor, frames=3).save("x.gif")
    assert log["writer"].closed
    assert np.array_equal(SCENES[actor].dataset.point_data["shown"], still)


def test_loop_input_errors(e_complex, e_real, make_plotter, pv):
    one, two = make_plotter(), make_plotter()
    ey = gfem.plot.field3d(e_complex, plotter=one, z=0.3 * UM, component="y")
    other = gfem.plot.field3d(e_complex, plotter=two, z=0.3 * UM, component="y")
    with pytest.raises(ValueError, match="one plotter"):
        gfem.plot.loop(ey, other)
    with pytest.raises(ValueError, match="frames must be an integer of at least 2"):
        gfem.plot.loop(ey, frames=1)
    # a real field and a non-signed kind do not oscillate
    real = gfem.plot.field3d(e_real, plotter=one, z=0.3 * UM, component="y")
    with pytest.raises(ValueError, match="does not oscillate"):
        gfem.plot.loop(real)
    magnitude = gfem.plot.field3d(
        e_complex, plotter=one, z=0.3 * UM, component="y", kind="magnitude"
    )
    with pytest.raises(ValueError, match="does not oscillate"):
        gfem.plot.loop(magnitude)
    arrows = gfem.plot.arrows3d(e_real, plotter=one, z=0.3 * UM)
    with pytest.raises(ValueError, match="does not oscillate"):
        gfem.plot.loop(arrows)
    # the refusal says what the scene is: a complex field drawn as a magnitude is
    # not "a real field"
    with pytest.raises(ValueError, match="real field"):
        gfem.plot.loop(real)
    with pytest.raises(ValueError, match="magnitude") as caught:
        gfem.plot.loop(magnitude)
    assert "real field" not in str(caught.value)
    assert "kind='signed'" in str(caught.value)
    modulus = gfem.plot.field3d(
        e_complex, plotter=one, z=0.3 * UM, component="magnitude"
    )
    with pytest.raises(ValueError, match="magnitude") as caught:
        gfem.plot.loop(modulus)
    assert "real field" not in str(caught.value)
    # 2D artists and 3D actors do not mix
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    try:
        image = ax.imshow(np.zeros((2, 2)))
        mixed = (
            "one loop animates either matplotlib artists or pyvista actors, not both"
        )
        with pytest.raises(TypeError, match=mixed):
            gfem.plot.loop(image, ey)
        with pytest.raises(TypeError, match=mixed):
            gfem.plot.loop(ey, image)
        with pytest.raises(TypeError, match="animates artists drawn by"):
            gfem.plot.loop(image)
    finally:
        plt.close(fig)
    with pytest.raises(TypeError, match="animates artists drawn by"):
        gfem.plot.loop(pv.Actor())
    # a plain pyvista actor is told about the 3D drawing functions too
    with pytest.raises(TypeError, match=r"field3d or gfem\.plot\.arrows3d, not Actor"):
        gfem.plot.loop(pv.Actor())


def test_a_closed_plotter_cannot_be_saved(e_complex, make_plotter, counting):
    plotter = make_plotter()
    actor = gfem.plot.field3d(e_complex, plotter=plotter, z=0.3 * UM, component="y")
    animation = gfem.plot.loop(actor, frames=2)
    plotter.close()
    closed = (
        "the scene's plotter is closed (show() closes it by default); save the loop "
        "before show(), or show(auto_close=False)"
    )
    with pytest.raises(RuntimeError, match=re.escape(closed)):
        animation.save("x.gif")


GIF_NEEDS = 'saving a scene loop needs imageio: pip install "gfem[plot]"'
MOVIE_NEEDS = (
    "saving a scene loop as a movie needs imageio and imageio-ffmpeg: "
    'pip install "gfem[plot]"; or save a .gif'
)


@pytest.mark.parametrize(
    ("missing", "suffix", "message"),
    [
        ("imageio", ".gif", GIF_NEEDS),
        ("imageio", ".mp4", MOVIE_NEEDS),
        ("imageio_ffmpeg", ".mp4", MOVIE_NEEDS),
    ],
)
def test_a_missing_writer_names_the_remedy(
    e_complex, plotter, counting, monkeypatch, missing, suffix, message
):
    actor = gfem.plot.field3d(e_complex, plotter=plotter, z=0.3 * UM, component="y")
    log = counting(plotter, [actor])
    # a None entry makes `find_spec(name)` return None, as if not installed
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(RuntimeError, match=re.escape(message)):
        gfem.plot.loop(actor, frames=2).save("x" + suffix)
    assert log["opened"] == []
    assert log["frames"] == []


def test_the_writers_are_looked_for_not_imported(
    e_complex, plotter, counting, monkeypatch
):
    # The check must not pay for (or be broken by) importing the writers: with
    # them absent from sys.modules a save still finds them and imports neither.
    actor = gfem.plot.field3d(e_complex, plotter=plotter, z=0.3 * UM, component="y")
    log = counting(plotter, [actor])
    for name in ("imageio", "imageio_ffmpeg"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    gfem.plot.loop(actor, frames=2).save("x.mp4")
    assert len(log["frames"]) == 2
    assert "imageio" not in sys.modules
    assert "imageio_ffmpeg" not in sys.modules


def test_a_gif_needs_no_ffmpeg(e_complex, plotter, counting, monkeypatch):
    actor = gfem.plot.field3d(e_complex, plotter=plotter, z=0.3 * UM, component="y")
    log = counting(plotter, [actor])
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    gfem.plot.loop(actor, frames=2).save("x.gif")
    assert len(log["frames"]) == 2


def test_any_suffix_but_gif_goes_to_the_movie_writer(e_complex, plotter, counting):
    # the container is imageio-ffmpeg's to choose or refuse: gfem does not list them
    actor = gfem.plot.field3d(e_complex, plotter=plotter, z=0.3 * UM, component="y")
    log = counting(plotter, [actor])
    gfem.plot.loop(actor, frames=2).save("x.gif")
    gfem.plot.loop(actor, frames=2).save("x.unknown")
    assert [o[0] for o in log["opened"]] == ["gif", "movie"]


@pytest.mark.parametrize("name", ["x.GIF", "x.Gif", "dir.gif/x.gIf"])
def test_a_gif_suffix_in_another_case_is_refused(e_complex, plotter, counting, name):
    # pyvista's open_gif takes ".gif" only, and a movie writer would not make a GIF
    actor = gfem.plot.field3d(e_complex, plotter=plotter, z=0.3 * UM, component="y")
    log = counting(plotter, [actor])
    with pytest.raises(ValueError, match=r"\.gif"):
        gfem.plot.loop(actor, frames=2).save(name)
    assert log["opened"] == []
    assert log["frames"] == []


@pytest.mark.parametrize("name", ["noext", "dir.d/noext"])
def test_a_file_without_a_suffix_is_refused_before_a_writer_opens(
    e_complex, plotter, counting, name
):
    actor = gfem.plot.field3d(e_complex, plotter=plotter, z=0.3 * UM, component="y")
    log = counting(plotter, [actor])
    with pytest.raises(ValueError, match=r"give the loop file a suffix: \.gif, \.mp4"):
        gfem.plot.loop(actor, frames=2).save(name)
    assert log["opened"] == []


def test_a_writer_the_user_opened_is_not_replaced(e_complex, plotter, counting):
    actor = gfem.plot.field3d(e_complex, plotter=plotter, z=0.3 * UM, component="y")
    log = counting(plotter, [actor])
    mine = plotter.mwriter = _Writer()
    with pytest.raises(RuntimeError, match="writer is already open"):
        gfem.plot.loop(actor, frames=2).save("x.gif")
    assert log["opened"] == []
    assert log["frames"] == []
    assert plotter.mwriter is mine
    assert not mine.closed


def test_the_loop_writes_into_the_dataset_the_mapper_reads(e_complex, plotter):
    # pyvista's mapper holds its input weakly, so the dataset the loop turns must
    # be the one the mapper reads: also after later actors replace plotter.mesh,
    # and when add_mesh copied the mesh (copy_mesh=True).
    for copy in (False, True):
        ey = gfem.plot.field3d(
            e_complex,
            plotter=plotter,
            z=0.3 * UM,
            component="y",
            copy_mesh=copy,
        )
        gfem.plot.arrows3d(e_complex, plotter=plotter, z=0.3 * UM, copy_mesh=copy)
        assert SCENES[ey].dataset is ey.mapper.dataset
        assert "shown" in ey.mapper.dataset.point_data


@pytest.mark.parametrize("copy", [False, True])
def test_every_frame_reaches_the_mapper_even_after_a_copy_or_a_later_actor(
    e_complex, plotter, monkeypatch, copy
):
    ey = gfem.plot.field3d(
        e_complex, plotter=plotter, z=0.3 * UM, component="y", copy_mesh=copy
    )
    arrows = gfem.plot.arrows3d(e_complex, plotter=plotter, z=0.3 * UM, copy_mesh=copy)
    seen = []
    monkeypatch.setattr(plotter, "open_gif", lambda *a, **k: None)
    monkeypatch.setattr(
        plotter,
        "write_frame",
        lambda: seen.append(
            (
                np.array(ey.mapper.dataset.point_data["shown"]),
                np.array(arrows.mapper.dataset.points),
            )
        ),
    )
    gfem.plot.loop(ey, arrows, frames=4).save("x.gif")
    # the mapper's data move between frames: a quarter turn changes both
    assert not np.array_equal(seen[0][0], seen[1][0])
    assert not np.array_equal(seen[0][1], seen[1][1])


# --- tier C: the loop rendered -----------------------------------------------


def _loop_scene(e_complex, offscreen):
    plotter = offscreen.Plotter(off_screen=True, window_size=(64, 64))
    actor = gfem.plot.field3d(e_complex, plotter=plotter, z=0.3 * UM, component="y")
    return plotter, actor


def test_a_gif_of_four_frames_is_written(e_complex, offscreen, tmp_path):
    iio = pytest.importorskip("imageio.v3")
    plotter, actor = _loop_scene(e_complex, offscreen)
    path = tmp_path / "e.gif"
    try:
        gfem.plot.loop(actor, frames=4).save(path)
    finally:
        plotter.close()
    assert path.read_bytes()[:4] == b"GIF8"
    frames = iio.imread(path, index=None)
    assert frames.shape[0] == 4
    assert frames.shape[1:3] == (64, 64)
    # the frames differ: the scene really turned
    assert not np.array_equal(frames[0], frames[1])


def test_an_mp4_is_written(e_complex, offscreen, tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    plotter, actor = _loop_scene(e_complex, offscreen)
    gfem.plot.arrows3d(e_complex, plotter=plotter, z=0.3 * UM)
    path = tmp_path / "e.mp4"
    try:
        gfem.plot.loop(actor, frames=4).save(path)
    finally:
        plotter.close()
    data = path.read_bytes()
    assert len(data) > 0
    assert data[4:8] == b"ftyp"
