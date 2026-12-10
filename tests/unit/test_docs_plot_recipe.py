"""The "Plot fields and spectra" recipe runs and draws what the page says.

docs/recipes/plot-results.md runs nothing at docs build time. This runs its
blocks in order, as a reader does, on the repository's own
docs/tutorials/data/line.msh with the Agg backend, in a temporary directory,
and checks what they make: the samples (shapes, coordinates, NaN where the
field is not defined, the peak phase), the artists (image, curve, arrows,
spectrum lines and their legend), the files, and the GIF's 32 frames. The MP4
block is run last: with ffmpeg it writes the file, without it it raises the
``RuntimeError`` the page announces. The 3D scene blocks render, so they run
only where an off-screen render works (the ``offscreen`` fixture); the HTML
export block runs on a stand-in plotter, because the real export starts a
server thread in the process (its own test exports in a child process).
"""

import contextlib
import importlib.util
import shutil

import docs_pages as dp
import matplotlib as mpl
import numpy as np
import pytest

mpl.use("Agg")

import gfem

PAGE = dp.DOCS / "recipes" / "plot-results.md"
MP4 = "Save an MP4"
SCENES = "3D scenes"
EXPORT = "Export a scene"
MM = 1e-3
PHASE_TOL = 1e-12  # the peak entry is |F| times a unit factor: round-off of a few flops


def _ffmpeg() -> bool:
    """Whether ``animation.save`` of an MP4 can find an encoder, as gfem looks."""
    if shutil.which(mpl.rcParams["animation.ffmpeg_path"]):
        return True
    return importlib.util.find_spec("imageio_ffmpeg") is not None


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("plot_results")
    namespace = {"__name__": "plot_results"}
    saved = mpl.rcParams.copy()
    try:
        ran = dp.run_page(
            PAGE, workdir, skip=(MP4, SCENES, EXPORT), namespace=namespace
        )
        yield workdir, ran, namespace
    finally:
        # the page applies a style to the reader's session, not the tests'
        import matplotlib.pyplot as plt

        plt.close("all")
        mpl.rcParams.update(saved)


@pytest.fixture(scope="module")
def ns(page):
    return page[2]


@pytest.fixture(scope="module")
def workdir(page):
    return page[0]


def test_the_page_fetches_the_tutorial_mesh():
    first = dp.examples(PAGE.read_text(encoding="utf-8"))[0]
    assert 'gfem.data.fetch("line.msh")' in first.code
    assert dp.repo_file("line.msh").is_file()


def test_the_page_names_the_extra_and_shows_no_output_block():
    text = PAGE.read_text(encoding="utf-8")
    assert 'pip install "gfem[plot]"' in text
    assert all(e.shown is None for e in dp.examples(text))


def test_a_plane_is_one_row_per_y_and_one_column_per_x(ns):
    plane = ns["plane"]
    assert isinstance(plane, gfem.FieldSample)
    assert plane.dims == ("y", "x")
    assert plane.values.shape == (25, 161)
    assert plane.quantity == "Ez"
    assert plane.unit == "V/m"
    assert plane.x == pytest.approx(np.linspace(0, 0.04, 161), abs=1e-15)
    assert not np.isnan(plane.values).any()  # the plane lies inside the line


def test_the_peak_phase_makes_the_largest_entry_real_and_positive(ns):
    values = ns["plane"].values
    k = int(np.argmax(np.abs(values)))
    peak = values.reshape(-1)[k]
    assert abs(peak.imag) <= PHASE_TOL * abs(peak)
    assert peak.real > 0


def test_a_cut_past_the_ends_is_nan_exactly_outside_the_mesh(ns):
    cut = ns["cut"]
    x = ns["beyond"]
    assert cut.dims == ("x",)
    assert cut.values.shape == (201,)
    outside = (x < 0.0) | (x > 0.04)
    # The page's -5 mm to 45 mm run has points at 0 and 40 mm on the boundary,
    # which count as inside; its steps are 0.25 mm, so no other point is on it.
    assert np.array_equal(np.isnan(cut.values), outside)
    assert int(np.isnan(cut.values).sum()) == 40


def test_the_port_profile_lies_in_the_port_plane_at_the_chosen_frequency(ns):
    profile = ns["profile"]
    assert profile.dims == ("z", "y")
    assert profile.values.shape == (11, 25)
    assert float(profile.x) == 0.0
    assert not np.isnan(profile.values).any()
    other = gfem.sample(
        ns["modes"], x=0.0, y=ns["y"], z=ns["z"], component="z", frequency=4e9
    )
    assert other.values.shape == profile.values.shape
    with pytest.raises(ValueError, match="plane of wave port"):
        gfem.sample(ns["modes"], x=1e-3, y=ns["y"], z=ns["z"], frequency=5e9)


def test_field_draws_an_image_on_a_plane_and_a_curve_on_a_line(ns):
    image, curve = ns["image"], ns["curve"]
    assert image.get_array().shape == ns["plane"].values.shape
    assert tuple(image.get_extent()) == pytest.approx(ns["plane"].extent)
    # signed complex: limits plus and minus the largest modulus
    top = float(np.abs(ns["plane"].values).max())
    assert image.get_clim() == pytest.approx((-top, top), rel=1e-12)
    assert len(curve.get_xdata()) == 201
    assert np.isnan(curve.get_ydata()).sum() == 40


def test_arrows_are_the_in_plane_vectors_every_stride(ns):
    quiver = ns["quiver"]
    # one stride for both axes, ceil(161 / 24) = 7: columns 0, 7, ..., 160 (23)
    # and rows 0, 7, 14, 21 (4)
    assert quiver.get_offsets().shape == (4 * 23, 2)
    assert quiver.U.shape == (4 * 23,)


def test_the_recovered_cut_follows_the_solved_one_and_the_indicator_is_small(ns):
    smooth, solved = ns["smooth_cut"], ns["solved_cut"]
    assert isinstance(ns["smooth"], gfem.RecoveredField)
    assert smooth.values.shape == solved.values.shape == (321,)
    assert smooth.quantity == "|E|"
    assert not np.isnan(smooth.values).any()
    # the indicator is the relative L2 distance of the two fields, all components
    # together; the page's field is a smooth wave, so it is far below one
    # (observed 5e-4; the bound 1e-2 is a margin, not a derived limit)
    assert 0.0 <= ns["smooth"].error_indicator < 1e-2
    # the cut is dominated by Ez, which both fields carry to the discretization
    # error: the relative distance of the cuts is of the indicator's size, not
    # of order one (observed 1.4e-4; the bound 1e-3 leaves a factor 7)
    gap = np.linalg.norm(smooth.values - solved.values) / np.linalg.norm(solved.values)
    assert gap < 1e-3
    assert ns["smooth_image"].get_array().shape == ns["smooth_plane"].values.shape
    assert ns["smooth_line"].get_label() == "recovered"


def test_the_spectrum_has_a_line_per_pair_and_a_legend(ns, workdir):
    left, right = ns["left"], ns["right"]
    assert len(left.lines) == 4
    assert [t.get_text() for t in left.get_legend().get_texts()] == [
        "p1 → p1",
        "p1 → p2",
        "p2 → p1",
        "p2 → p2",
    ]
    (line,) = right.lines
    assert line.get_xdata() == pytest.approx(
        299792458.0 / np.linspace(2e9, 8e9, 7), rel=1e-15
    )
    assert line.get_ydata() == pytest.approx(
        np.abs(np.asarray(ns["result"].s["p2", "p1"])) ** 2, rel=1e-12
    )
    assert left.get_ylabel() == "|S| (dB)"
    assert (workdir / "spectrum.png").stat().st_size > 0


def test_the_figures_are_written_and_the_styles_load_by_name(workdir):
    for name in ("ez.png", "ez_dark.png", "spectrum.png"):
        assert (workdir / name).stat().st_size > 0
    import matplotlib.pyplot as plt

    for style in ("gfem.plot.light", "gfem.plot.dark"):
        with plt.style.context(style):
            assert mpl.rcParams["axes.prop_cycle"]


def test_the_gif_holds_one_period_of_32_frames(workdir):
    from PIL import Image

    with Image.open(workdir / "ez.gif") as gif:
        assert gif.n_frames == 32


def test_the_mp4_is_written_or_the_error_names_ffmpeg(ns, workdir):
    (last,) = _section(MP4)
    if _ffmpeg():
        with contextlib.chdir(workdir):
            exec(compile(last.code, str(PAGE), "exec"), ns)  # noqa: S102
        assert (workdir / "ez.mp4").stat().st_size > 0
    else:
        with (
            contextlib.chdir(workdir),
            pytest.raises(RuntimeError, match="ffmpeg"),
        ):
            exec(compile(last.code, str(PAGE), "exec"), ns)  # noqa: S102
        assert not (workdir / "ez.mp4").exists()


def _section(name):
    return [
        e for e in dp.examples(PAGE.read_text(encoding="utf-8")) if e.section == name
    ]


def _run(example, workdir, ns):
    with contextlib.chdir(workdir):
        exec(compile(example.code, str(PAGE), "exec"), ns)  # noqa: S102


@pytest.mark.usefixtures("offscreen")
def test_the_scene_blocks_draw_the_field_and_save_a_period(ns, workdir):
    (block,) = _section(SCENES)
    _run(block, workdir, ns)
    plotter = ns["plotter"]
    try:
        assert ns["ez"] in plotter.renderer.actors.values()
        assert ns["arrows3d"] in plotter.renderer.actors.values()
        assert isinstance(ns["scene"], gfem.plot.SceneLoop)
        assert ns["scene"].frames == 8
        # the dark theme of the page is the plotter's: its ground is the site's
        assert plotter.background_color.hex_rgb.lower() == "#1b1b1b"
        from PIL import Image

        with Image.open(workdir / "scene.gif") as gif:
            assert gif.n_frames == 8
    finally:
        plotter.close()


def test_the_export_block_calls_the_trame_export_with_its_path(pv, ns, workdir):
    (block,) = _section(EXPORT)
    calls = []

    class Trame:
        def export_html(self, path):
            calls.append(path)

    stand_in = type("Plotter", (), {"trame": Trame()})()
    probe = pv.Plotter(off_screen=True, window_size=(8, 8))
    try:
        assert hasattr(probe, "trame")  # the accessor the page uses
    finally:
        probe.close()
    _run(block, workdir, {**ns, "plotter": stand_in})
    assert calls == ["scene.html"]
