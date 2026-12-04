"""``gfem.plot``: field, arrows, spectrum and loop on hand-built samples (no solve)."""

# Verbatim error messages are long; stub signatures must match matplotlib's.
# ruff: noqa: E501, ARG001, ARG005

import gc
import math
import sys
import weakref

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import c as speed_of_light

import gfem

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")  # no display; before any pyplot import
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import gfem.plot  # noqa: E402

# Animations built only to test their frames are never rendered.
pytestmark = pytest.mark.filterwarnings("ignore:Animation was deleted")

X = np.linspace(-3e-6, 3e-6, 13)
Y = np.linspace(-1e-6, 1e-6, 5)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _plane(values, quantity="Ey", unit="V/m"):
    return gfem.FieldSample(
        values=np.asarray(values),
        x=X,
        y=Y,
        z=np.asarray(0.0),
        dims=("y", "x"),
        quantity=quantity,
        unit=unit,
    )


def _line(values, quantity="Ey", unit="V/m"):
    return gfem.FieldSample(
        values=np.asarray(values),
        x=X,
        y=np.asarray(0.0),
        z=np.asarray(0.0),
        dims=("x",),
        quantity=quantity,
        unit=unit,
    )


def _complex_plane():
    rng = np.random.default_rng(1)
    return _plane(rng.normal(size=(5, 13)) + 1j * rng.normal(size=(5, 13)))


def _vector_plane(*, complex_=True):
    rng = np.random.default_rng(2)
    values = rng.normal(size=(5, 13, 3))
    if complex_:
        values = values + 1j * rng.normal(size=(5, 13, 3))
    return _plane(values, quantity="E")


def _network(n_freq=4):
    freq = tuple(np.linspace(190e12, 196e12, n_freq))
    rng = np.random.default_rng(3)
    values = 0.5 * (
        rng.normal(size=(n_freq, 2, 2)) + 1j * rng.normal(size=(n_freq, 2, 2))
    )
    return gfem.NetworkParameters(
        values=jnp.asarray(values),
        z_ref=jnp.ones((n_freq, 2)),
        frequency=freq,
        ports=("o1", "o2"),
        excited=("o1", "o2"),
    )


# --- kind inference and colormaps ---------------------------------------------------


@pytest.mark.parametrize(
    ("sample", "kind", "vmin", "vmax"),
    [
        # complex: signed, +-max|F| (the modulus, not max|Re F|)
        (_plane(np.full((5, 13), 3 + 4j)), "signed", -5.0, 5.0),
        # real with a "|" quantity: from 0 to the maximum
        (
            _plane(np.linspace(1.0, 2.0, 65).reshape(5, 13), "|E|"),
            "magnitude",
            0.0,
            2.0,
        ),
        # real in kelvin: the data range
        (
            _plane(np.linspace(1.0, 2.0, 65).reshape(5, 13), "dT", "K"),
            "temperature",
            1.0,
            2.0,
        ),
        # any other real: signed about zero
        (
            _plane(np.linspace(-1.0, 3.0, 65).reshape(5, 13), "V", "V"),
            "signed",
            -3.0,
            3.0,
        ),
    ],
)
def test_kind_inference(sample, kind, vmin, vmax):
    image = gfem.plot.field(sample, ax=plt.figure().subplots())
    assert gfem.plot._draw.REGISTRY[image].kind == kind
    assert image.get_cmap().name == f"gfem_{kind}"
    # |3+4j| = 5 and the other limits are the exact data extrema: the same
    # values go through the same float operations, so equality up to one ulp-scale.
    np.testing.assert_allclose(image.get_clim(), (vmin, vmax), rtol=1e-12)


def test_a_drawn_field_keeps_its_limit_rule_and_arrows_have_none():
    sample = _plane(np.full((5, 13), 3 + 4j))
    ax = plt.figure().subplots()
    image = gfem.plot.field(sample, ax=ax)
    rule = gfem.plot._draw.REGISTRY[image].limits
    # the rule is the one of gfem.plot._rules, and the image is drawn with its limits
    assert rule == gfem.plot._rules.limits(sample.values, "signed")
    assert image.get_clim() == (rule["vmin"], rule["vmax"])
    quiver = gfem.plot.arrows(_vector_plane(), ax=ax)
    assert gfem.plot._draw.REGISTRY[quiver].limits is None


def test_explicit_kind_overrides_and_phase_and_sensitivity():
    ax = plt.figure().subplots()
    image = gfem.plot.field(_complex_plane(), ax=ax, kind="magnitude")
    assert image.get_cmap().name == "gfem_magnitude"
    assert image.get_array().min() >= 0.0
    image = gfem.plot.field(_complex_plane(), ax=ax, kind="phase")
    assert image.get_cmap().name == "gfem_phase"
    assert image.get_clim() == (-math.pi, math.pi)
    image = gfem.plot.field(_complex_plane(), ax=ax, kind="sensitivity", colorbar=False)
    assert image.get_cmap().name == "gfem_sensitivity"


def test_dark_style_picks_dark_ramps_and_light_default_the_light_ones():
    sample = _complex_plane()
    with plt.style.context("gfem.plot.dark"):
        dark = gfem.plot.field(sample, ax=plt.figure().subplots())
    with plt.style.context("gfem.plot.light"):
        light = gfem.plot.field(sample, ax=plt.figure().subplots())
    plain = gfem.plot.field(sample, ax=plt.figure().subplots())
    assert dark.get_cmap().name == "gfem_signed_dark"
    assert light.get_cmap().name == "gfem_signed"
    assert plain.get_cmap().name == "gfem_signed"
    with plt.style.context("dark_background"):
        assert gfem.plot._colormaps.ramp_name("phase") == "gfem_phase_dark"


def test_user_cmap_overrides_the_default():
    image = gfem.plot.field(
        _complex_plane(), ax=plt.figure().subplots(), cmap="viridis"
    )
    assert image.get_cmap().name == "viridis"


def test_registration_is_idempotent_and_keeps_a_users_map():
    names = list(gfem.plot._rules.RAMPS)
    assert all(name in mpl.colormaps for name in names)
    before = {name: mpl.colormaps[name] for name in names}
    gfem.plot._colormaps.register()
    gfem.plot._colormaps.register()
    assert all(mpl.colormaps[name].name == name for name in names)
    assert all(mpl.colormaps[name] == before[name] for name in names)
    # a map the user registered under a gfem name is skipped, not overridden
    mine = mpl.colormaps["viridis"].copy()
    mine.name = "gfem_user_probe"
    ramps = gfem.plot._rules.RAMPS
    ramps["gfem_user_probe"] = ("#000000", "#ffffff")
    try:
        mpl.colormaps.register(mine)
        gfem.plot._colormaps.register()
        assert mpl.colormaps["gfem_user_probe"] == mine
    finally:
        del ramps["gfem_user_probe"]
        mpl.colormaps.unregister("gfem_user_probe")


def test_import_registers_without_pyplot():
    import subprocess

    code = (
        "import sys, gfem.plot, matplotlib\n"
        "print('matplotlib.pyplot' in sys.modules, 'gfem_signed' in matplotlib.colormaps)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split()
    assert out == ["False", "True"]


# --- field drawing ------------------------------------------------------------------


def test_signed_map_draws_the_real_part_with_labels_and_colorbar():
    sample = _complex_plane()
    ax = plt.figure().subplots()
    image = gfem.plot.field(sample, ax=ax)
    np.testing.assert_array_equal(np.asarray(image.get_array()), sample.values.real)
    assert image.get_extent() == pytest.approx(sample.extent)
    assert image.origin == "lower"
    assert image.colorbar.ax.get_ylabel() == "Re Ey (V/m)"
    assert ax.get_xlabel() == "x (µm)"
    assert ax.get_ylabel() == "y (µm)"
    assert not any(
        line.get_visible() for line in ax.get_xgridlines() + ax.get_ygridlines()
    )


def test_phase_argument_turns_the_map():
    sample = _complex_plane()
    image = gfem.plot.field(sample, ax=plt.figure().subplots(), phase=math.pi / 2)
    # Re(F e^{i pi/2}) = -Im F; e^{i pi/2} has a 6e-17 real part, so the sum
    # Re F cos - Im F sin is -Im F to 1e-16 relative to |F| <= ~5.
    np.testing.assert_allclose(
        np.asarray(image.get_array()), -sample.values.imag, atol=1e-15
    )


def test_labels_per_kind_and_empty_unit():
    ax = plt.figure().subplots()
    assert (
        gfem.plot.field(
            _plane(np.ones((5, 13)) * 2.0, "V", "V"), ax=ax
        ).colorbar.ax.get_ylabel()
        == "V (V)"
    )
    mag = gfem.plot.field(_plane(np.ones((5, 13)), "|E|", "V/m"), ax=ax)
    assert mag.colorbar.ax.get_ylabel() == "|E| (V/m)"
    ph = gfem.plot.field(_complex_plane(), ax=ax, kind="phase")
    assert ph.colorbar.ax.get_ylabel() == "arg Ey (rad)"
    assert [t.get_text() for t in ph.colorbar.ax.get_yticklabels()] == [
        "$-\\pi$",
        "$-\\pi/2$",
        "0",
        "$\\pi/2$",
        "$\\pi$",
    ]
    dimless = gfem.plot.field(_plane(np.ones((5, 13)) * 2.0, "n", ""), ax=ax)
    assert dimless.colorbar.ax.get_ylabel() == "n (dimensionless)"
    temp = gfem.plot.field(
        _plane(np.linspace(0, 1, 65).reshape(5, 13), "dT", "K"), ax=ax
    )
    assert temp.colorbar.ax.get_ylabel() == "dT (K)"


def test_log_scale_labels_and_floors_values():
    values = np.logspace(-4, 0, 65).reshape(5, 13)
    image = gfem.plot.field(_plane(values, "|E|"), ax=plt.figure().subplots(), log=True)
    assert image.colorbar.ax.get_ylabel() == "|E| (V/m, log scale)"
    assert isinstance(image.norm, mpl.colors.LogNorm)
    assert image.norm.vmin == pytest.approx(1e-3)
    assert image.norm.vmax == pytest.approx(1.0)
    assert np.asarray(image.get_array()).min() == pytest.approx(1e-3)


def test_log_scale_keeps_the_callers_limits():
    values = np.logspace(-4, 0, 65).reshape(5, 13)
    image = gfem.plot.field(
        _plane(values, "|E|"),
        ax=plt.figure().subplots(),
        log=True,
        vmin=1e-2,
        vmax=10.0,
    )
    assert isinstance(image.norm, mpl.colors.LogNorm)
    assert (image.norm.vmin, image.norm.vmax) == (1e-2, 10.0)
    only = gfem.plot.field(
        _plane(values, "|E|"), ax=plt.figure().subplots(), log=True, vmax=10.0
    )
    assert (only.norm.vmin, only.norm.vmax) == (pytest.approx(1e-3), 10.0)


def test_nan_points_stay_nan_and_do_not_set_limits():
    values = _complex_plane().values.copy()
    values[0, 0] = np.nan
    image = gfem.plot.field(_plane(values), ax=plt.figure().subplots())
    assert np.isnan(np.asarray(image.get_array())[0, 0])
    assert np.isfinite(image.get_clim()).all()


def test_line_draws_a_curve_with_fixed_signed_limits():
    rng = np.random.default_rng(4)
    values = rng.normal(size=13) + 1j * rng.normal(size=13)
    ax = plt.figure().subplots()
    line = gfem.plot.field(_line(values), ax=ax)
    np.testing.assert_array_equal(line.get_xdata(), X)
    np.testing.assert_array_equal(line.get_ydata(), values.real)
    peak = np.abs(values).max()
    np.testing.assert_allclose(ax.get_ylim(), (-1.05 * peak, 1.05 * peak), rtol=1e-12)
    assert ax.get_ylabel() == "Re Ey (V/m)"
    assert ax.get_xlabel() == "x (µm)"


def test_existing_label_is_kept_and_formatter_text():
    ax = plt.figure().subplots()
    ax.set_xlabel("mine")
    gfem.plot.field(_complex_plane(), ax=ax)
    assert ax.get_xlabel() == "mine"
    # extent in metres, ticks in µm: 2e-6 m -> "2", and a negative zero is "0"
    fmt = ax.xaxis.get_major_formatter()
    assert fmt(2e-6, 0) == "2"
    assert fmt(-0.0, 0) == "0"
    assert fmt(-1.5e-6, 0) == "-1.5"


def test_both_axes_of_a_plane_show_one_length_unit():
    # 5 um across, 80 nm up: the larger extent sets the prefix for both axes
    rng = np.random.default_rng(5)
    wide = (np.linspace(-2.5e-6, 2.5e-6, 7), np.linspace(0.0, 80e-9, 5))

    def sample(x, y, quantity, shape=()):
        return gfem.FieldSample(
            values=rng.normal(size=(y.size, x.size, *shape)),
            x=x,
            y=y,
            z=np.asarray(0.0),
            dims=("y", "x"),
            quantity=quantity,
            unit="V/m",
        )

    ax = plt.figure().subplots()
    gfem.plot.field(sample(*wide, "Ey"), ax=ax)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("x (µm)", "y (µm)")
    # 80 nm is 0.08 um on the shared scale: the tick text is the metre value over
    # 1e-6 printed to 6 digits, so a float quotient agrees to well under 1e-6
    assert float(ax.yaxis.get_major_formatter()(80e-9, 0)) == pytest.approx(0.08)
    # the larger extent may be the vertical one; the arrows of a plane agree
    ax = plt.figure().subplots()
    gfem.plot.arrows(sample(*wide[::-1], "E", (3,)), ax=ax)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("x (µm)", "y (µm)")


def test_ax_none_uses_gca_and_given_ax_is_respected():
    _, (first, second) = plt.subplots(2)
    plt.sca(first)
    image = gfem.plot.field(_complex_plane())
    assert image.axes is first
    image = gfem.plot.field(_complex_plane(), ax=second)
    assert image.axes is second
    assert len(first.images) == 1
    assert len(second.images) == 1


def test_no_rcparams_change():
    before = dict(mpl.rcParams)
    ax = plt.figure().subplots()
    gfem.plot.field(_complex_plane(), ax=ax)
    gfem.plot.arrows(_vector_plane(), ax=ax)
    gfem.plot.spectrum(_network(), ax=plt.figure().subplots())
    gfem.plot.loop(gfem.plot.field(_complex_plane(), ax=plt.figure().subplots()))
    assert dict(mpl.rcParams) == before


# --- arrows -------------------------------------------------------------------------


def test_arrows_draw_the_in_plane_components_at_a_phase():
    sample = _vector_plane()
    quiver = gfem.plot.arrows(sample, ax=plt.figure().subplots(), phase=0.3)
    stride = math.ceil(13 / 24)
    assert stride == 1
    turn = np.exp(0.3j)
    u, v = quiver.U, quiver.V
    # dims == ("y", "x"): arrows along the axes' x are the x component (0)
    np.testing.assert_allclose(
        u.reshape(5, 13), (sample.values[..., 0] * turn).real, atol=1e-15
    )
    np.testing.assert_allclose(
        v.reshape(5, 13), (sample.values[..., 1] * turn).real, atol=1e-15
    )


def test_arrows_stride_caps_arrows_at_24_along_the_long_side():
    x = np.linspace(0, 1e-6, 100)
    y = np.linspace(0, 1e-6, 30)
    values = np.ones((30, 100, 3)) + 0j
    sample = gfem.FieldSample(
        values=values,
        x=x,
        y=y,
        z=np.asarray(0.0),
        dims=("y", "x"),
        quantity="E",
        unit="V/m",
    )
    quiver = gfem.plot.arrows(sample, ax=plt.figure().subplots())
    stride = math.ceil(100 / 24)
    assert len(quiver.X) == len(range(0, 100, stride)) * len(range(0, 30, stride))
    assert len(range(0, 100, stride)) <= 24


def test_arrow_scale_bounds_every_frame():
    sample = _vector_plane()
    ax = plt.figure().subplots()
    quiver = gfem.plot.arrows(sample, ax=ax)
    animation = gfem.plot.loop(quiver, frames=8)
    pitch = min(np.diff(X).mean(), np.diff(Y).mean())
    # scale_units="xy": an arrow of vector length L is L / scale long in data units.
    longest = 1.6 * pitch
    for k in range(8):
        animation._func(k)
        lengths = np.hypot(quiver.U, quiver.V) / quiver.scale
        # the bound is exact in real arithmetic; round-off of the phasor products is ~1e-16 relative.
        assert lengths.max() <= longest * (1 + 1e-12)
    # the scale is the longest possible arrow over a period, not looser: the
    # modulus bound max sqrt(|Fu|^2 + |Fv|^2) maps to exactly 1.6 strides (stride 1 here)
    modulus = np.hypot(np.abs(sample.values[..., 0]), np.abs(sample.values[..., 1]))
    assert modulus.max() / quiver.scale == pytest.approx(longest, rel=1e-12)


def test_arrows_default_colour_is_the_ink_and_nan_draws_nothing():
    values = _vector_plane().values.copy()
    values[0, 0, :] = np.nan
    with plt.style.context("gfem.plot.dark"):
        quiver = gfem.plot.arrows(_plane(values, "E"), ax=plt.figure().subplots())
    assert mpl.colors.to_hex(quiver.get_facecolor()[0]) == "#ececea"
    # matplotlib masks a NaN arrow (and stores 1 under the mask): it is not drawn
    assert quiver.Umask[0]


# --- spectrum -----------------------------------------------------------------------


def test_spectrum_default_pairs_labels_and_legend():
    net = _network()
    ax = plt.figure().subplots()
    lines = gfem.plot.spectrum(net, ax=ax)
    assert [line.get_label() for line in lines] == [
        "o1 → o1",
        "o1 → o2",
        "o2 → o1",
        "o2 → o2",
    ]
    assert ax.get_legend() is not None
    assert ax.get_ylabel() == "|S| (dB)"
    assert ax.get_xlabel() == "frequency (THz)"
    # the dB curve is the network's own db(), the same call on the same data:
    # the same operations, so equal bit for bit
    np.testing.assert_array_equal(
        lines[1].get_ydata(), np.asarray(net.db("o2", "o1"), float)
    )
    assert ax.xaxis.get_major_formatter()(193e12, 0) == "193"


def test_spectrum_pairs_linear_and_wavelength():
    net = _network()
    ax = plt.figure().subplots()
    (line,) = gfem.plot.spectrum(net, ("o2", "o1"), ax=ax, db=False, wavelength=True)
    assert ax.get_legend() is None
    assert ax.get_ylabel() == "|S|² (dimensionless)"
    assert ax.get_xlabel() == "wavelength (µm)"
    freq = np.asarray(net.frequency)
    np.testing.assert_allclose(line.get_xdata(), speed_of_light / freq, rtol=1e-14)
    # the same |S|^2 operations as the plot, so equal bit for bit
    np.testing.assert_array_equal(
        line.get_ydata(), np.abs(np.asarray(net["o2", "o1"])) ** 2
    )
    # lambda = c / 193.4 THz = 1.5502 um
    assert ax.xaxis.get_major_formatter()(1.55e-6, 0) == "1.55"


def test_spectrum_errors_draw_nothing():
    net = _network()
    ax = plt.figure().subplots()
    with pytest.raises(KeyError, match="No port 'o3'"):
        gfem.plot.spectrum(net, ("o1", "o2"), ("o3", "o1"), ax=ax)
    assert len(ax.lines) == 0
    with pytest.raises(TypeError) as err:
        gfem.plot.spectrum(net, ("o1",), ax=ax)
    assert str(err.value) == "each pair is (to, source), e.g. ('o2', 'o1')"
    with pytest.raises(TypeError, match="each pair is"):
        gfem.plot.spectrum(net, "o1", ax=ax)
    with pytest.raises(ValueError) as err:
        gfem.plot.spectrum(_network(1), ax=ax)
    assert (
        str(err.value)
        == "a spectrum needs at least two frequencies; this network has 1"
    )
    assert len(ax.lines) == 0


# --- loop ---------------------------------------------------------------------------


def test_loop_frame_zero_is_the_static_data_and_a_period_closes():
    sample = _complex_plane()
    ax = plt.figure().subplots()
    image = gfem.plot.field(sample, ax=ax, phase=0.4)
    static = np.asarray(image.get_array()).copy()
    animation = gfem.plot.loop(image, frames=8)
    animation._func(3)
    assert not np.allclose(np.asarray(image.get_array()), static)
    animation._func(0)
    # frame 0 runs the same expression as the static draw: equal up to round-off 1e-15
    np.testing.assert_allclose(np.asarray(image.get_array()), static, atol=1e-15)
    # frame k is Re(F e^{i(0.4 + 2 pi k/8)}); k = 4 is a half turn: the map flips sign
    animation._func(4)
    np.testing.assert_allclose(np.asarray(image.get_array()), -static, atol=1e-14)
    assert image.get_clim() == (
        -np.abs(sample.values).max(),
        np.abs(sample.values).max(),
    )


def test_loop_defaults_animate_line_and_arrows_together():
    ax = plt.figure().subplots()
    rng = np.random.default_rng(5)
    line = gfem.plot.field(_line(rng.normal(size=13) + 1j * rng.normal(size=13)), ax=ax)
    quiver = gfem.plot.arrows(_vector_plane(), ax=ax)
    animation = gfem.plot.loop(line, quiver)
    assert isinstance(animation, mpl.animation.FuncAnimation)
    assert animation._interval == 62.5
    assert len(list(animation.new_frame_seq())) == 32
    before = line.get_ydata().copy()
    animation._func(8)  # quarter period
    assert not np.allclose(line.get_ydata(), before)


def test_loop_gif_writes_32_frames(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    image = gfem.plot.field(
        _complex_plane(), ax=plt.figure(figsize=(2, 1.5)).subplots()
    )
    path = tmp_path / "loop.gif"
    gfem.plot.loop(image).save(path, writer="pillow", dpi=30)
    with Image.open(path) as gif:
        assert gif.n_frames == 32


def test_loop_gif_by_extension_goes_to_matplotlib(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    image = gfem.plot.field(
        _complex_plane(), ax=plt.figure(figsize=(2, 1.5)).subplots()
    )
    path = tmp_path / "loop.gif"
    gfem.plot.loop(image, frames=4).save(path, dpi=30)
    with Image.open(path) as gif:
        assert gif.n_frames == 4


def test_mp4_without_ffmpeg_raises_the_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(mpl.animation.writers, "is_available", lambda name: False)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    image = gfem.plot.field(_complex_plane(), ax=plt.figure().subplots())
    animation = gfem.plot.loop(image)
    with pytest.raises(RuntimeError) as err:
        animation.save(tmp_path / "x.mp4")
    assert str(err.value) == (
        "saving an MP4 needs ffmpeg, which was not found: put ffmpeg on the PATH or "
        "pip install imageio-ffmpeg; or save a .gif, or show the loop in a notebook "
        "with IPython.display.HTML(animation.to_jshtml())"
    )
    assert not (tmp_path / "x.mp4").exists()


def test_mp4_uses_imageio_ffmpeg_inside_an_rc_context(monkeypatch, tmp_path):
    class Fake:
        @staticmethod
        def get_ffmpeg_exe():
            return "/fake/ffmpeg"

    seen = {}

    def fake_save(self, filename, writer=None, *args, **kwargs):
        seen["path"] = mpl.rcParams["animation.ffmpeg_path"]

    monkeypatch.setattr(mpl.animation.writers, "is_available", lambda name: False)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", Fake)
    monkeypatch.setattr(mpl.animation.FuncAnimation, "save", fake_save)
    image = gfem.plot.field(_complex_plane(), ax=plt.figure().subplots())
    default = mpl.rcParams["animation.ffmpeg_path"]
    gfem.plot.loop(image).save(tmp_path / "x.mp4")
    assert seen["path"] == "/fake/ffmpeg"
    assert mpl.rcParams["animation.ffmpeg_path"] == default


# --- error messages -----------------------------------------------------------------


def _message(call, error):
    with pytest.raises(error) as err:
        call()
    return str(err.value)


def test_field_and_arrows_reject_non_samples():
    class FakeField(gfem.Field):  # only the isinstance matters
        def __init__(self):
            pass

    assert _message(lambda: gfem.plot.field(FakeField()), TypeError) == (
        "gfem.plot.field draws a FieldSample; sample the field first: "
        "gfem.sample(field, x=..., y=..., z=...)"
    )
    assert _message(lambda: gfem.plot.arrows(FakeField()), TypeError) == (
        "gfem.plot.arrows draws a FieldSample; sample the field first: "
        "gfem.sample(field, x=..., y=..., z=...)"
    )
    assert _message(lambda: gfem.plot.field(np.ones(3)), TypeError) == (
        "gfem.plot.field draws a FieldSample, not ndarray"
    )


def test_field_value_errors_and_nothing_is_drawn():
    ax = plt.figure().subplots()
    real = _plane(np.linspace(1, 2, 65).reshape(5, 13), "n", "")
    cases = [
        (
            lambda: gfem.plot.field(_vector_plane(), ax=ax),
            (
                "gfem.plot.field draws a scalar; sample one component (component='x', "
                "'y', 'z' or 'magnitude'), or draw the in-plane vectors with gfem.plot.arrows"
            ),
        ),
        (
            lambda: gfem.plot.field(real, ax=ax, kind="x"),
            (
                "unknown kind 'x'; choose one of ('magnitude', 'signed', 'temperature', "
                "'sensitivity', 'phase')"
            ),
        ),
        (
            lambda: gfem.plot.field(real, ax=ax, kind="phase"),
            "a phase needs a complex sample",
        ),
        (
            lambda: gfem.plot.field(real, ax=ax, phase=1.0),
            "a real sample has no phase: it is static or time-averaged",
        ),
        (
            lambda: gfem.plot.field(
                _complex_plane(), ax=ax, kind="magnitude", phase=1.0
            ),
            "phase= sets the instant of a signed field; a magnitude map does not depend on it",
        ),
        (
            lambda: gfem.plot.field(_plane(np.full((5, 13), np.nan + 0j)), ax=ax),
            "nothing to draw: no sample point lies where the field is defined (all NaN)",
        ),
        (
            lambda: gfem.plot.field(_plane(np.zeros((5, 13))), ax=ax),
            "nothing to draw: every signed value is zero",
        ),
        (
            lambda: gfem.plot.field(real, ax=ax, log=True),
            "log scale is for magnitudes and sensitivities, not signed",
        ),
        (
            lambda: gfem.plot.field(
                _plane(np.full((5, 13), 2.0), "|E|"), ax=ax, log=True
            ),
            (
                "log scale needs data over 3 decades: the 1st percentile of the positive "
                "values is above a thousandth of the maximum; draw it linearly"
            ),
        ),
    ]
    for call, message in cases:
        assert _message(call, ValueError) == message
    assert len(ax.images) == 0
    assert len(ax.lines) == 0


def test_arrows_value_errors():
    ax = plt.figure().subplots()
    needs_plane = (
        "gfem.plot.arrows draws a vector field on a plane; sample it with two "
        "coordinate arrays and no component="
    )
    assert (
        _message(lambda: gfem.plot.arrows(_complex_plane(), ax=ax), ValueError)
        == needs_plane
    )
    zero = _plane(np.zeros((5, 13, 3)), "E")
    assert _message(lambda: gfem.plot.arrows(zero, ax=ax), ValueError) == (
        "nothing to draw: every arrow is zero"
    )
    assert _message(
        lambda: gfem.plot.arrows(_vector_plane(complex_=False), ax=ax, phase=1.0),
        ValueError,
    ) == ("a real sample has no phase: it is static or time-averaged")
    assert len(ax.collections) == 0


def test_loop_accepts_any_integer_type_of_frames():
    image = gfem.plot.field(_complex_plane(), ax=plt.figure().subplots())
    animation = gfem.plot.loop(image, frames=np.int64(16))
    assert animation._save_count == 16


def test_drawn_artists_and_their_figure_are_freed():
    from gfem.plot._draw import REGISTRY

    gc.collect()
    before = len(REGISTRY)  # artists of other tests that are still alive
    figure = Figure()
    ax = figure.subplots()
    image = gfem.plot.field(_complex_plane(), ax=ax)
    sample = gfem.FieldSample(
        values=np.ones((5, 13, 3), complex),
        x=X,
        y=Y,
        z=np.asarray(0.0),
        dims=("y", "x"),
        quantity="E",
        unit="V/m",
    )
    quiver = gfem.plot.arrows(sample, ax=ax)
    line = gfem.plot.field(_line(np.ones(13) * (1 + 1j)), ax=figure.subplots())
    assert all(a in REGISTRY for a in (image, quiver, line))
    ref = weakref.ref(figure)
    del figure, ax, image, quiver, line, sample
    gc.collect()
    assert ref() is None
    assert len(REGISTRY) == before


def test_loop_errors():
    ax = plt.figure().subplots()
    image = gfem.plot.field(_complex_plane(), ax=ax)
    assert _message(gfem.plot.loop, TypeError) == (
        "gfem.plot.loop needs at least one artist drawn by gfem.plot.field or "
        "gfem.plot.arrows"
    )
    (foreign,) = ax.plot([0, 1], [0, 1])
    assert _message(lambda: gfem.plot.loop(foreign), TypeError) == (
        "gfem.plot.loop animates artists drawn by gfem.plot.field or "
        "gfem.plot.arrows, not Line2D"
    )
    real = gfem.plot.field(_plane(np.linspace(1, 2, 65).reshape(5, 13), "n", ""), ax=ax)
    assert (
        _message(lambda: gfem.plot.loop(real), ValueError)
        == "a real sample does not oscillate"
    )
    magnitude = gfem.plot.field(_complex_plane(), ax=ax, kind="magnitude")
    assert _message(lambda: gfem.plot.loop(magnitude), ValueError) == (
        "a magnitude map does not change over a period; loop a complex field drawn as signed"
    )
    other = gfem.plot.field(_complex_plane(), ax=plt.figure().subplots())
    assert _message(lambda: gfem.plot.loop(image, other), ValueError) == (
        "the artists of one loop must be on one figure"
    )
    for frames in (1, 0, 2.5, True, "8", np.int64(1)):
        assert _message(
            lambda f=frames: gfem.plot.loop(image, frames=f), ValueError
        ) == ("frames must be an integer of at least 2")
