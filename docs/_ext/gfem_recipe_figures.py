r"""Recipe figures: the directive that places them and the `Saver` that writes them.

A recipe figure is the light and dark pair of one plot or 3D view on a recipe
page. ``just recipe-figures`` (tools/recipe_figures.py) runs the page's own
code blocks, caches what each figure's draw block reads and runs the draw block
from that cache. The tool hands each figure to `Saver`, which writes into
``docs/_static/figures/``:

- ``<name>-light.<ext>``, ``<name>-dark.<ext>`` and ``<name>.json``, the sidecar
  that records what was drawn (axis labels, colours, colormaps) for the guard
  test, which reads files only;
- a figure with no colour-mapped artist is an SVG whose text is glyph paths
  (an ``<img>``-embedded SVG cannot load the site's webfont) and whose bytes
  do not change when it is drawn again; one with a colour-mapped artist is a
  palette PNG on the theme's ground; a PyVista plotter is a render of
  ``gfem_stills``.

The dark file is the same figure recoloured through ``gfem_figures``: a colour
or colormap its table does not know raises here, where the notebook path only
warns.

What a figure drew is read from the figure itself: the colormap, norm and limits of
each colour-mapped artist are checked against the rule of its quantity kind
(``gfem_stills.KINDS``) and recorded in the sidecar, so that the guard test can say
whether a field is drawn in the colormap and norm of its kind. A figure with a
``gfem.plot.loop`` animation is a loop: 32 frames over one period, H.264, the static
figure as its poster. A render without a loop also ships a vtk.js scene pair,
opened by the "Rotate in 3D" button.

On a page, a colon fence right after the code or output block it illustrates, holding
the code that draws the figure, at most two python fences (a sample block, then the
draw block)::

    :::{recipe-figure} waveguide-dispersion
    ```python
    ...sample block: sweeps, gfem.sample (no plotting)...
    ```

    ```python
    ...draw block: matplotlib or pyvista and gfem.plot, ending in plt.show()...
    ```
    :::

emits one ``<figure class="gfem-figure">`` with a light and a dark ``<img>``, swapped
by Shibuya's ``light-only`` / ``dark-only`` classes; a figure with a scene or a loop
adds the iframes and button, or is a pair of ``<video>`` with the image as poster.
The fence's code follows in a closed "Plot it" ``<details>``. A fence with no content
is the figure that the page's own preceding block draws. The directive emits raw
HTML, not image nodes, because Sphinx copies the file of every image node into
``_images/`` while ``_static/`` is copied already.

The top of the module imports the standard library, numpy and gfem.plot's colour
rules; importing those runs the ``gfem.plot`` package, which imports matplotlib,
so matplotlib is needed to import this module. Pillow and PyVista are imported
inside the functions that need them.
"""

import contextlib
import html
import importlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import weakref
from pathlib import Path

import numpy as np

# KIND_RULES, LOG_DECADES and PHASE_FLOOR are re-exported: the tests and the
# tools read them as attributes of this module.
from gfem.plot._rules import (  # noqa: F401
    KIND_RULES,
    LOG_DECADES,
    PHASE_FLOOR,
    SCENE_THEMES,
    limits,
    phase_map,
)

DOCS = Path(__file__).resolve().parents[1]
FIGURES = DOCS / "_static" / "figures"
THEMES = ("light", "dark")

WIDTH_IN = 6.25  # in: 600 CSS px, inside the 720 px measure of gfem.css
CSS_DPI = 96
GROUND_COLOURS = {theme: c["background"] for theme, c in SCENE_THEMES.items()}
MAX_PER_PAGE = 2
# Matplotlib's SVG ids hash the content with this salt: fixed, a redraw is
# byte-identical and leaves no git diff.
SVG_RC = {"svg.fonttype": "path", "svg.hashsalt": "gfem-recipe-figures"}
# "Creator" would carry the matplotlib version, which churns every SVG on an upgrade.
SVG_METADATA = {"Date": None, "Creator": "gfem"}

FRAMES = 32  # a loop's frames over one period (the guard test accepts 24 to 32)
FPS = 16  # so a period lasts two seconds
CRF = 23  # H.264 constant rate factor
SCENE_MAX = 1_500_000  # B per .vtksz
SCENE_DROP_BITS = 5  # mantissa bits a scene's floats do not keep, of 23
# The folded code under a figure: Shibuya styles ``details.toggle-details``, closed.
PLOT_IT_OPEN = (
    '<details class="toggle-details gfem-plot-it">'
    '<summary class="toggle-details__summary">Plot it</summary>'
    '<div class="toggle-details__container">'
)
PLOT_IT_CLOSE = "</div></details>"
VIEWER = "static_viewer.html"  # copied to _static/ by conf.py, as for the tutorials


def _figures():
    """The ``gfem_figures`` module (it imports matplotlib)."""
    return importlib.import_module("gfem_figures")


def phases(n=FRAMES):
    r"""The phases $2\pi k/n$, $k < n$, of a loop: it stops short of a full turn."""
    return 2.0 * np.pi * np.arange(n) / n


# --- what a plotter drew, for the sidecar --------------------------------------------

_DRAWN = (
    weakref.WeakKeyDictionary()
)  # figure or plotter -> {"fields": [], "vectors": []}
_MAPPED = weakref.WeakKeyDictionary()  # figure or plotter -> ids of the artists drawn


def _owner(target):
    """The key of a target: an axes belongs to its figure."""
    return getattr(target, "figure", None) or target


def _identity(artist):
    """What names an artist across lookups.

    A PyVista actor is named by its key in the renderer (the wrapper object is not
    always the same one), anything else by its ``id``.
    """
    if type(artist).__module__.startswith("pyvista"):
        return artist.name
    return id(artist)


def _note(target, section, entry, artist=None):
    key = _owner(target)
    _DRAWN.setdefault(key, {"fields": [], "vectors": []})[section].append(entry)
    if artist is not None:
        _MAPPED.setdefault(key, set()).add(_identity(artist))


# --- reading a figure -------------------------------------------------------------


def _hex(colour):
    from matplotlib import colors as mcolors

    if not mcolors.is_color_like(colour):
        return None
    rgba = mcolors.to_rgba(colour)
    return None if rgba[3] == 0 else mcolors.to_hex(rgba)


def _mapped(artist):
    """Whether ``artist`` is coloured by a colormap applied to an array.

    A contour set drawn with fixed ``colors=`` carries a one-colour-per-level
    "monochrome" map and an array of levels, yet the colours it draws are the ones
    it was given: it maps no field.
    """
    array = getattr(artist, "get_array", lambda: None)()
    get_cmap = getattr(artist, "get_cmap", None)
    return bool(
        get_cmap is not None
        and array is not None
        and array.ndim != 3
        and not getattr(get_cmap(), "monochrome", False)
    )


def _drawn(fig):
    """The solid colors and the colormap names a figure draws, sorted."""
    from matplotlib.collections import Collection

    figures = _figures()
    colours, cmaps = set(), set()
    for artist in fig.findobj(lambda a: a.get_visible()):
        for kind, props in figures.COLOUR_PROPS.items():
            if not isinstance(artist, kind):
                continue
            for prop in props:
                if (
                    prop == "facecolor"
                    and isinstance(artist, Collection)
                    and _mapped(artist)
                ):
                    continue  # colormapped: its colours are the map's
                value = getattr(artist, f"get_{prop}")()
                values = value if isinstance(artist, Collection) else [value]
                colours |= {c for c in map(_hex, values) if c}
        if _mapped(artist):
            cmaps.add(artist.get_cmap().name)
    return sorted(colours), sorted(cmaps)


def _axes(fig):
    """One ``{"x", "y"}`` of labels per axes: ``None`` where no tick label shows."""
    fig.canvas.draw()
    found = []
    for ax in fig.axes:
        entry = {}
        for key, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            shown = axis.get_visible() and any(
                t.get_visible() and t.get_text() for t in axis.get_majorticklabels()
            )
            entry[key] = axis.get_label().get_text() if shown else None
        found.append(entry)
    return found


def _plain(text):
    """``text`` without mathtext markup, for an alt text."""
    return re.sub(r"[$\\{}^]", "", text)


def _mapped_artists(fig):
    """The colour-mapped artists of a figure, its colour bars aside."""
    return [
        artist
        for artist in fig.findobj(lambda a: a.get_visible())
        if _mapped(artist) and getattr(artist.axes, "_colorbar", None) is None
    ]


def _is_colormapped(fig):
    return bool(_drawn(fig)[1])


def _registered(fig):
    """The ``fields`` and ``vectors`` of the `gfem.plot` artists drawn on ``fig``.

    `gfem.plot` keeps, per artist, the quantity kind, whether it is complex, its phase
    and (for a field) the colour-limit rule it applied. A field entry is that rule
    plus the colour bar's label and the limits the artist actually draws, so that a
    ``vmin=`` override is seen; arrows are vectors of the style's ink.
    Returns ``(fields, vectors, ids)``, the ids being those of the artists read.
    """
    from matplotlib.quiver import Quiver

    from gfem.plot._draw import REGISTRY

    fields, vectors, ids = [], [], set()
    for artist in fig.findobj(lambda a: a.get_visible()):
        try:
            drawn = REGISTRY[artist]
        except (KeyError, TypeError):
            continue
        ids.add(_identity(artist))
        if isinstance(artist, Quiver):
            vectors.append(
                {
                    "style": "quiver",
                    "complex": drawn.complex,
                    "phase": float(drawn.phase) if drawn.complex else None,
                    "colour": "ink" if artist.get_array() is None else "magnitude",
                }
            )
        elif drawn.limits is not None and hasattr(artist, "norm"):
            bar = getattr(artist, "colorbar", None)
            fields.append(
                {
                    **drawn.limits,
                    "label": bar.ax.get_ylabel() if bar else None,
                    "drawn_vmin": float(artist.norm.vmin),
                    "drawn_vmax": float(artist.norm.vmax),
                }
            )
    return fields, vectors, ids


def _recorded(owner, artists):
    """The ``fields`` and ``vectors`` of what a figure or plotter drew.

    A colour-mapped artist that neither drew is a field of ``kind: null``, which
    the guard test fails: the map is then drawn with no kind's norm.
    """
    drawn = _DRAWN.get(owner, {"fields": [], "vectors": []})
    known = set(_MAPPED.get(owner, set()))
    fields = [dict(f) for f in drawn["fields"]]
    vectors = [dict(v) for v in drawn["vectors"]]
    if hasattr(
        owner, "findobj"
    ):  # a figure; a plotter's actors are not in the registry
        more_fields, more_vectors, ids = _registered(owner)
        fields += more_fields
        vectors += more_vectors
        known |= ids
    fields += [{"kind": None} for artist in artists if _identity(artist) not in known]
    return fields, vectors


# --- writing ------------------------------------------------------------------------


def _png(fig, theme):
    """The figure as an opaque palette PNG on the theme's ground, median-cut to 256."""
    from PIL import Image

    figures = _figures()
    ground = GROUND_COLOURS[theme]
    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="png",
        dpi=figures.DPI,
        facecolor=ground,
        transparent=False,
    )
    image = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    quantized = image.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    # The ground is exact: the corner pixel is what the guard test reads.
    palette = quantized.getpalette()
    index = quantized.getpixel((0, 0))
    palette[3 * index : 3 * index + 3] = [int(ground[i : i + 2], 16) for i in (1, 3, 5)]
    quantized.putpalette(palette)
    out = io.BytesIO()
    quantized.save(out, format="PNG", optimize=True)
    return out.getvalue()


def _svg(fig):
    import matplotlib as mpl

    buf = io.BytesIO()
    with mpl.rc_context(SVG_RC):
        fig.savefig(buf, format="svg", metadata=SVG_METADATA)
    return buf.getvalue()


@contextlib.contextmanager
def _theme(fig, theme, name):
    """The figure in ``theme``: recoloured for dark, an unknown colour raises."""
    figures = _figures()
    dark = figures.recoloured(fig) if theme == "dark" else contextlib.nullcontext(())
    with dark as unknown:
        if unknown:
            msg = (
                f"{name}: no dark counterpart for {sorted(unknown)}; add it to "
                "the recolour table in docs/_ext/gfem_figures.py"
            )
            raise ValueError(msg)
        yield


def _theme_files(fig, name, directory, ext):
    """Write both themes of ``fig``; return the colours and colormaps by theme."""
    write = _svg if ext == "svg" else None
    drawn = {}
    for theme in THEMES:
        with _theme(fig, theme, name):
            data = write(fig) if write else _png(fig, theme)
            drawn[theme] = _drawn(fig)
        (directory / f"{name}-{theme}.{ext}").write_bytes(data)
    return {
        "colours": {t: drawn[t][0] for t in THEMES},
        "colormaps": {t: drawn[t][1] for t in THEMES},
    }


def encode(frames, destination, ground):
    """Encode ``frames/0000.png ...`` as a looping-ready H.264 MP4.

    The encoder is the ffmpeg of ``imageio_ffmpeg`` (``uv run --with
    imageio-ffmpeg``), a tool of this script only. The frames are padded to even
    sides with the ground (yuv420p needs them) and converted with the bt709
    matrix, limited range; ``+faststart`` puts ``moov`` before ``mdat`` so that
    the clip plays while it downloads. The flags that stamp the encoder and the
    date are off, so that a redraw is byte-identical.
    """
    import imageio_ffmpeg

    even = f"pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:color=0x{ground[1:]}"
    convert = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(FPS),
        "-i",
        str(Path(frames) / "%04d.png"),
        "-vf",
        f"{even},{convert}",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        str(CRF),
        "-movflags",
        "+faststart",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-map_metadata",
        "-1",
        "-an",
        str(destination),
    ]
    subprocess.run(command, check=True)  # noqa: S603


def _png_frames():
    """A matplotlib movie writer that leaves ``0000.png ...`` where it is pointed.

    ``setup`` takes the directory as its ``outfile``; `encode` then makes the clip.
    """
    from matplotlib.animation import AbstractMovieWriter

    class PngFrames(AbstractMovieWriter):
        """One PNG per frame of ``Animation.save``, numbered as `encode` reads."""

        def __init__(self, fps=FPS):
            super().__init__(fps=fps)
            self.count = 0

        def setup(self, fig, outfile, dpi=None):
            super().setup(fig, outfile, dpi=dpi)
            Path(outfile).mkdir(parents=True, exist_ok=True)
            self.count = 0

        def grab_frame(self, **savefig_kwargs):
            savefig_kwargs.pop("bbox_inches", None)  # one size for every frame
            self.fig.savefig(
                Path(self.outfile) / f"{self.count:04d}.png",
                dpi=self.dpi,
                **savefig_kwargs,
            )
            self.count += 1

        def finish(self):
            """Nothing to flush: each frame is a file already."""

    return PngFrames()


def _loop(fig, name, directory, update):
    """The loop of a plot: both themes, one clip each; returns the sidecar's video.

    ``update`` is an ``update(phase)`` callback, stepped through `FRAMES` phases, or
    a matplotlib animation (`gfem.plot.loop`), saved with its own frames.
    """
    from PIL import Image

    figures = _figures()
    fig.set_layout_engine("none")  # the layout of frame 0 holds for every frame
    size = None
    count = FRAMES
    for theme in THEMES:
        ground = GROUND_COLOURS[theme]
        with _theme(fig, theme, name), tempfile.TemporaryDirectory() as tmp:
            if callable(update):
                for k, phase in enumerate(phases()):
                    update(float(phase))
                    fig.savefig(
                        Path(tmp) / f"{k:04d}.png",
                        dpi=figures.DPI,
                        facecolor=ground,
                        transparent=False,
                    )
                update(0.0)
            else:
                writer = _png_frames()
                update.save(
                    tmp,
                    writer=writer,
                    dpi=figures.DPI,
                    savefig_kwargs={"facecolor": ground, "transparent": False},
                )
                count = writer.count
            with Image.open(Path(tmp) / "0000.png") as first:
                size = [first.width, first.height + first.height % 2]
            encode(tmp, directory / f"{name}-{theme}.mp4", ground)
    return {"frames": count, "fps": FPS, "size_px": size}


def _plot(fig, name, directory, *, dimensionless, alt, update):
    figures = _figures()
    if abs(fig.get_figwidth() - WIDTH_IN) > 1e-9:
        msg = f"{name}: {fig.get_figwidth()} in wide; use new_figure"
        raise ValueError(msg)
    for ax in fig.axes:
        if ax.images:
            ax.grid(False)  # the style's grid hides an image
    if callable(update):
        update(0.0)  # the poster is frame 0 (an animation has not stepped yet)
    fig.canvas.draw()
    colormapped = _is_colormapped(fig)
    if update is not None and not colormapped:
        msg = f"{name}: a loop needs a colour-mapped figure, its poster is a PNG"
        raise ValueError(msg)
    ext = "png" if colormapped else "svg"
    axes = _axes(fig)
    text = alt or _plain(figures.alt_text(fig))
    drawn = _theme_files(fig, name, directory, ext)
    fields, vectors = _recorded(fig, _mapped_artists(fig))
    record = {
        "figure": name,
        "format": ext,
        "size_px": [
            round(WIDTH_IN * CSS_DPI),
            round(fig.get_figheight() * CSS_DPI),
        ],
        "alt": text,
        "axes": axes,
        "dimensionless": list(dimensionless),
        **drawn,
        "fields": fields,
        "vectors": vectors,
        "media": [],
    }
    if update is not None:
        record["media"] = ["video"]
        record["video"] = _loop(fig, name, directory, update)
    return record


def _coloured(actor):
    """Whether ``actor`` is coloured by a scalar array (a grey body has none)."""
    mapper = getattr(actor, "mapper", None)
    dataset = getattr(mapper, "dataset", None)
    return bool(
        getattr(mapper, "scalar_visibility", False)
        and getattr(dataset, "active_scalars", None) is not None
    )


def _coarse(values, drop=SCENE_DROP_BITS):
    r"""``values`` in float32 with the last ``drop`` of the 23 mantissa bits cleared.

    Clearing truncates by less than $2^{\mathrm{drop}-23}$ of the value (for
    ``drop = 5``, $3.8\times10^{-6}$): far under a pixel of a render and under the
    $1/256$ step of a colour ramp, and the runs of equal low bits that it leaves
    compress. Non-finite values are kept as they are.
    """
    single = np.asarray(values, np.float32)
    cleared = (single.view(np.uint32) & ~np.uint32((1 << drop) - 1)).view(np.float32)
    return np.where(np.isfinite(single), cleared, single)


@contextlib.contextmanager
def _single_precision(plotter):
    """Hold the mapped data in float32 while the scene is written.

    A page draws from raw gfem.plot or pyvista data, which are float64; the viewer
    renders float32 anyway, so the scene keeps half the bytes. Each mapper reads a
    float32 copy of the dataset it was given (held here: a mapper holds its dataset
    weakly) and is given the original back afterwards. The connectivity and the
    integer arrays are not touched.
    """
    import pyvista as pv

    swapped = []  # (mapper, the dataset it was given, float32 copy, what it held)
    for actor in plotter.renderer.actors.values():
        mapper = getattr(actor, "mapper", None)
        # A mapper of scalars reads its dataset through pyvista's selection filter.
        selection = getattr(mapper, "_active_scalars_algo", None)
        if selection is not None:
            given = selection.GetInputDataObject(0, 0)
        else:
            given = mapper.GetInput() if mapper is not None else None
        if given is None:
            continue
        single = pv.wrap(given).copy(deep=True)
        single.points = _coarse(single.points)
        for arrays in (single.point_data, single.cell_data):
            active = arrays.active_scalars_name
            for key in [k for k in arrays.keys() if arrays[k].dtype == np.float64]:  # noqa: SIM118
                values = _coarse(arrays[key])
                del arrays[key]  # pyvista keeps the dtype of an array it overwrites
                arrays[key] = values
            if active is not None:
                arrays.active_scalars_name = active
        swapped.append((mapper, given, single, mapper._input_dataset))  # noqa: SLF001
        table, span = mapper.lookup_table, mapper.scalar_range
        mapper.dataset = single  # which resets the range to the data's
        mapper.lookup_table, mapper.scalar_range = table, span
    try:
        yield
    finally:
        for mapper, given, _single, held in swapped:
            table, span = mapper.lookup_table, mapper.scalar_range
            mapper.dataset = given
            given.Modified()  # newer than the buffers built from the float32 copy
            mapper._input_dataset = held  # noqa: SLF001
            mapper.lookup_table, mapper.scalar_range = table, span
            mapper.update()


def _export_scenes(plotter, name, directory, kind):
    """Write ``<name>-{light,dark}.vtksz``: the plotter as the draw block built it.

    Each theme sets the ground and ink (`gfem_scenes._paint`), the bodies' grey
    and the field's ramp with its range kept; what the still would drop (solids
    under `gfem_stills.DROP_OPACITY`: cladding, air boxes) is removed first. The
    scalar bars stay: the live view keeps its labelled legend. Returns the sizes.
    """
    import pyvista as pv

    try:  # trame-pyvista refuses to start its server inside a running loop
        import nest_asyncio2

        nest_asyncio2.apply()
    except ImportError:
        pass
    figures, scenes, stills = _figures(), _ext("gfem_scenes"), _ext("gfem_stills")
    for key, actor in list(plotter.renderer.actors.items()):
        if isinstance(actor, pv.Actor) and actor.prop.opacity < stills.DROP_OPACITY:
            plotter.remove_actor(key)
    mapped = [
        (actor, actor.mapper.scalar_range)
        for actor in plotter.renderer.actors.values()
        if isinstance(actor, pv.Actor) and _coloured(actor)
    ]
    sizes = {}
    with _single_precision(plotter):
        for theme in THEMES:
            for actor, span in mapped:
                actor.mapper.lookup_table = pv.LookupTable(
                    cmap=figures.ramp(stills.ramp_name(kind, theme)),
                    scalar_range=span,  # the bar and the viewer read the table's range
                )
                actor.mapper.scalar_range = span
            for actor in plotter.renderer.actors.values():
                prop = getattr(actor, "prop", None)
                if (
                    isinstance(actor, pv.Actor)
                    and isinstance(prop, pv.Property)
                    and not _coloured(actor)
                    and prop.color.hex_rgb not in scenes.INKS
                ):
                    prop.color = stills.BODIES[theme]
            for bar in plotter.scalar_bars.values() if mapped else ():
                bar.SetLookupTable(
                    mapped[0][0].mapper.lookup_table
                )  # the bar's own table
            scenes._paint(plotter, theme)  # noqa: SLF001
            path = directory / f"{name}-{theme}.vtksz"
            plotter.trame.export_vtksz(path)
            sizes[theme] = path.stat().st_size
            if sizes[theme] > SCENE_MAX:
                msg = (
                    f"{path.name} is {sizes[theme]:,d} B, over {SCENE_MAX:,d}: "
                    "clip to the region of interest, decimate, or pass scene=False"
                )
                raise ValueError(msg)
    return sizes


def _render(plotter, name, directory, *, kind, alt, update, scene):
    stills = _ext("gfem_stills")
    for actor in plotter.renderer.actors.values():
        dataset = getattr(getattr(actor, "mapper", None), "dataset", None)
        if getattr(dataset, "_gfem_warp", None):
            _note(plotter, "vectors", dataset._gfem_warp)  # noqa: SLF001
    mapped = [actor for actor in plotter.renderer.actors.values() if _coloured(actor)]
    fields, vectors = _recorded(plotter, mapped)
    media = []
    if update is None and scene:
        _export_scenes(plotter, name, directory, kind)
        media = ["scene"]
    video = None
    if update is not None:
        with tempfile.TemporaryDirectory() as tmp:
            record = stills.save_still(
                plotter,
                name,
                kind,
                directory=directory,
                update=update,
                frames=FRAMES,
                frames_dir=Path(tmp),
            )
            for theme in THEMES:
                encode(
                    Path(tmp) / theme,
                    directory / f"{name}-{theme}.mp4",
                    GROUND_COLOURS[theme],
                )
        video = {"frames": FRAMES, "fps": FPS, "size_px": list(stills.SIZE)}
        media = ["video"]
    else:
        record = stills.save_still(plotter, name, kind, directory=directory)
    out = {
        "figure": name,
        "format": "render",
        "alt": alt,
        **record,
        "fields": fields,
        "vectors": vectors,
        "media": media,
    }
    if video:
        out["video"] = video
    return out


def _ext(name):
    """A sibling module of ``docs/_ext``."""
    return importlib.import_module(name)


# --- the preview ----------------------------------------------------------------------


def _launch(playwright):
    """Chromium from Playwright, else the newest browser already in its cache.

    A Playwright a little newer than the installed browser asks for a build that
    is not there; the installed one renders the same pages for this purpose.
    """
    try:
        return playwright.chromium.launch()
    except Exception:
        cache = Path(
            os.environ.get(
                "PLAYWRIGHT_BROWSERS_PATH", Path.home() / ".cache/ms-playwright"
            )
        )
        shells = sorted(cache.glob("chromium_headless_shell-*/*/chrome-headless-shell"))
        if not shells:
            raise
        return playwright.chromium.launch(executable_path=str(shells[-1]))


def rasterise(svg_files, destinations, grounds):
    """Render SVG files to PNG in the preinstalled Chromium, as a browser shows them.

    The review then sees the committed glyph-path SVG itself. Returns ``False``
    when Playwright or its Chromium is missing, so that the caller falls back to
    drawing the figure again.
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    try:
        with sync_playwright() as playwright, tempfile.TemporaryDirectory() as tmp:
            browser = _launch(playwright)
            page = browser.new_page(device_scale_factor=1)
            for svg, png, ground in zip(svg_files, destinations, grounds, strict=True):
                shown = Path(tmp) / "view.html"
                shown.write_text(
                    f'<body style="margin:0;background:{ground}">'
                    f'<img src="{Path(svg).resolve().as_uri()}"></body>',
                    encoding="utf-8",
                )
                page.goto(shown.as_uri())
                page.locator("img").screenshot(path=str(png))
            browser.close()
    except Exception:  # noqa: BLE001  (a missing browser is a fallback, not an error)
        return False
    return True


def extract_frames(video, destination, frames=(0, 8)):
    """Decode ``frames`` of an MP4 into ``destination`` (``<stem>-frameNN.png``)."""
    import imageio_ffmpeg

    for k in frames:
        subprocess.run(  # noqa: S603
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(video),
                "-vf",
                f"select=eq(n\\,{k}),scale=in_color_matrix=bt709:in_range=tv,format=rgb24",
                "-frames:v",
                "1",
                str(Path(destination) / f"{Path(video).stem}-frame{k:02d}.png"),
            ],
            check=True,
        )


class Saver:
    """The ``save`` callable of the figures of one recipe.

    ``save(fig, suffix="", dimensionless=(), alt=None, frames=None)`` writes a
    matplotlib figure, ``save(plotter, suffix, kind=..., alt=..., frames=None,
    scene=True)`` a PyVista render. The figure is named after the recipe, with
    ``-suffix`` when there is one. ``frames`` is an ``update(phase)`` callback or,
    for a plot, the ``FuncAnimation`` of ``gfem.plot.loop`` (saved through a
    matplotlib writer, its own frame count): the figure is then a loop,
    its image the poster. A render with
    no loop also gets a scene unless ``scene=False``. The sidecar of each figure is
    kept in ``records``. ``stand_in``, the ``STAND_IN`` text of the recipe's script, is
    recorded in every sidecar and captions the figure on the page; so are
    ``sources``, the hashes of what drew the figures (tools/recipe_figures.py), the
    same in each sidecar of a recipe.
    """

    def __init__(
        self, stem, directory=FIGURES, preview=None, stand_in=None, sources=None
    ):
        """Write ``stem``'s figures into ``directory``; PNG reviews into ``preview``."""
        self.stem = stem
        self.stand_in = stand_in
        self.sources = sources
        self.directory = Path(directory)
        self.preview = None if preview is None else Path(preview)
        self.records = {}

    def name(self, suffix):
        """The figure's name for ``suffix``: the stem, or ``stem-suffix``."""
        if suffix and not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", suffix):
            msg = f"suffix {suffix!r} is not lowercase words joined by hyphens"
            raise ValueError(msg)
        return f"{self.stem}-{suffix}" if suffix else self.stem

    def __call__(
        self,
        figure,
        suffix="",
        *,
        dimensionless=(),
        kind=None,
        alt=None,
        frames=None,
        scene=True,
    ):
        """Write one figure (a plot or a render) in both themes; return its sidecar."""
        name = self.name(suffix)
        if name in self.records:
            msg = f"{name} saved twice"
            raise ValueError(msg)
        if len(self.records) >= MAX_PER_PAGE:
            msg = f"{self.stem}: at most {MAX_PER_PAGE} figures a recipe"
            raise ValueError(msg)
        self.directory.mkdir(parents=True, exist_ok=True)
        if hasattr(figure, "savefig"):
            record = _plot(
                figure,
                name,
                self.directory,
                dimensionless=dimensionless,
                alt=alt,
                update=frames,
            )
            fallback = figure
        else:
            if kind is None or not alt:
                msg = f"{name}: a render needs kind= and alt="
                raise ValueError(msg)
            record = _render(
                figure,
                name,
                self.directory,
                kind=kind,
                alt=alt,
                update=frames,
                scene=scene,
            )
            fallback = None
        if self.stand_in:
            record["stand_in"] = self.stand_in
        if self.sources:
            record["sources"] = self.sources
        (self.directory / f"{name}.json").write_text(
            json.dumps(record, indent=1) + "\n", encoding="utf-8"
        )
        self.records[name] = record
        if self.preview is not None:
            self._preview(name, record, fallback)
        return record

    def _preview(self, name, record, fig):
        """PNGs of both themes on their ground, for review by eye.

        The committed files are what is shown: SVGs rasterised in Chromium, PNGs
        and renders copied, a loop's frames 0 and 8 decoded from its MP4. Without
        Playwright a plot is drawn again instead.
        """
        self.preview.mkdir(parents=True, exist_ok=True)
        ext = "svg" if record["format"] == "svg" else "png"
        files = [self.directory / f"{name}-{t}.{ext}" for t in THEMES]
        targets = [self.preview / f"{name}-{t}.png" for t in THEMES]
        if ext == "png":
            for src, dst in zip(files, targets, strict=True):
                shutil.copyfile(src, dst)
        elif not rasterise(files, targets, [GROUND_COLOURS[t] for t in THEMES]):
            self._redraw(fig, name)
        if "video" in record["media"]:
            for theme in THEMES:
                extract_frames(self.directory / f"{name}-{theme}.mp4", self.preview)

    def _redraw(self, fig, name):
        figures = _figures()
        for theme in THEMES:
            with _theme(fig, theme, name):
                fig.savefig(
                    self.preview / f"{name}-{theme}.png",
                    dpi=figures.DPI,
                    facecolor=GROUND_COLOURS[theme],
                    transparent=False,
                )


# --- the directive --------------------------------------------------------------------


def _img(theme, src, size, alt):
    width, height = size
    return (
        f'<img class="{theme}-only" src="{html.escape(src)}" width="{width}" '
        f'height="{height}" alt="{html.escape(alt)}" loading="lazy" '
        'decoding="async">'
    )


def figure_html(record, src, viewer=None):
    """The ``<figure>`` of a sidecar, in its plain, scene or video form.

    ``src(theme, ext)`` maps a theme and a file extension to the URL of
    ``<name>-<theme>.<ext>`` from the page; ``viewer`` is the URL of the offline
    scene viewer from the page. The scene itself is named from ``_static``, where
    the viewer looks for it.
    The plain form is a light and a dark ``<img>``. A scene adds two ``hidden``
    iframes (their ``data-src`` is loaded by ``gfem.js`` on a click of the
    "Rotate in 3D" button, so a page weighs what its stills weigh) and a hidden
    button. A loop is two ``<video>`` with the image as poster and no
    ``autoplay``: without JavaScript it is the poster with a play button.
    """
    ext = "png" if record["format"] == "render" else record["format"]
    size = (
        record.get("size", [1280, 800])
        if record["format"] == "render"
        else record["size_px"]
    )
    media = record.get("media", [])
    alt = record["alt"]
    stand_in = record.get("stand_in")
    caption = (
        f"\n<figcaption>Drawn on a stand-in mesh: {html.escape(stand_in)}.</figcaption>"
        if stand_in
        else ""
    )
    if "video" in media:
        width, height = record["video"]["size_px"]
        videos = "\n".join(
            f'<video class="{t}-only" width="{width}" height="{height}" '
            f'poster="{html.escape(src(t, ext))}" muted loop playsinline controls '
            f'preload="none" aria-label="{html.escape(alt)}">'
            f'<source src="{html.escape(src(t, "mp4"))}" type="video/mp4"></video>'
            for t in THEMES
        )
        return f'<figure class="gfem-figure gfem-loop">\n{videos}{caption}\n</figure>'
    imgs = "\n".join(_img(t, src(t, ext), size, alt) for t in THEMES)
    if "scene" not in media:
        return f'<figure class="gfem-figure">\n{imgs}{caption}\n</figure>'
    # The viewer resolves the scene from ``_static`` (as the tutorials' scenes
    # are), not from the page, so the URL is the same from any page depth.
    frames = "\n".join(
        f'<iframe class="gfem-scene {t}-only" '
        f'data-src="{html.escape(viewer)}?fileURL='
        f'figures/{html.escape(record["figure"])}-{t}.vtksz" '
        f'title="{html.escape(alt)}" hidden></iframe>'
        for t in THEMES
    )
    button = (
        '<button type="button" class="gfem-scene-open" hidden>Rotate in 3D</button>'
    )
    return (
        f'<figure class="gfem-figure gfem-scene-figure">\n{imgs}\n{frames}\n'
        f"{button}{caption}\n</figure>"
    )


def setup(app):
    """Register the ``recipe-figure`` directive."""
    from docutils import nodes
    from docutils.parsers.rst import Directive
    from sphinx.util import logging

    logger = logging.getLogger(__name__)
    static = DOCS / "_static"

    class RecipeFigure(Directive):
        required_arguments = 1
        optional_arguments = 0
        has_content = True

        def run(self):
            found = self.figure()
            if not self.content:
                return found
            # The code that draws the figure, folded under the figure (or in its
            # place, with the warning, when the figure files are missing).
            body = nodes.container()
            self.state.nested_parse(self.content, self.content_offset, body)
            return [
                *found,
                nodes.raw("", PLOT_IT_OPEN, format="html"),
                *body.children,
                nodes.raw("", PLOT_IT_CLOSE, format="html"),
            ]

        def figure(self):
            """The figure's markup, or ``[]`` with a warning for a missing file."""
            name = self.arguments[0]
            env = self.state.document.settings.env
            sidecar = FIGURES / f"{name}.json"
            location = self.state_machine.get_source_and_line(self.lineno)
            if not sidecar.is_file():
                logger.warning(
                    "recipe figure %s: %s is missing; run `just recipe-figures %s`",
                    name,
                    sidecar.name,
                    name,
                    location=location,
                )
                return []
            env.note_dependency(str(sidecar))
            record = json.loads(sidecar.read_text(encoding="utf-8"))
            ext = "png" if record["format"] == "render" else record["format"]
            media = record.get("media", [])
            wanted = {"video": ("mp4",), "scene": ("vtksz",)}
            here = (DOCS / env.docname).parent
            files = {
                (t, e): FIGURES / f"{name}-{t}.{e}"
                for t in THEMES
                for e in (ext, *(x for m in media for x in wanted[m]))
            }
            for path in files.values():
                if not path.is_file():
                    logger.warning(
                        "recipe figure %s: %s is missing",
                        name,
                        path.name,
                        location=location,
                    )
                    return []
            markup = figure_html(
                record,
                lambda t, e: Path(os.path.relpath(files[t, e], here)).as_posix(),
                viewer=Path(os.path.relpath(static / VIEWER, here)).as_posix(),
            )
            return [nodes.raw("", markup, format="html")]

    app.add_directive("recipe-figure", RecipeFigure)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
