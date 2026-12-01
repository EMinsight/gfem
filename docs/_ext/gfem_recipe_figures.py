"""Recipe figures: the directive that places them and the helpers that write them.

A recipe figure is the light and dark pair of one plot or 3D view on a recipe
page. ``just recipe-figures`` (tools/recipe_figures.py) runs the page's own
code blocks, caches the arrays its script ``docs/_figures/<stem>.py`` asks
for and draws from that cache. The script's ``draw(data, save)`` builds a
figure and hands it to `save`, which writes into ``docs/_static/figures/``:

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

On a page, a two-line fence right after the output block it illustrates::

    ```{recipe-figure} waveguide-dispersion
    ```

emits one ``<figure class="gfem-figure">`` with a light and a dark ``<img>``,
swapped by Shibuya's ``light-only`` / ``dark-only`` classes. The directive
takes no content: a caption inside the fence would be prose the page's word
budget never counts. It emits raw HTML, not image nodes, because Sphinx
copies the file of every image node into ``_images/`` while ``_static/`` is
copied already.

The module imports only the standard library and numpy at the top; matplotlib,
Pillow and PyVista are imported inside the functions that need them.
"""

import contextlib
import html
import importlib
import io
import json
import os
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
FIGURES = DOCS / "_static" / "figures"
THEMES = ("light", "dark")

WIDTH_IN = 6.25  # in: 600 CSS px, inside the 720 px measure of gfem.css
CSS_DPI = 96
GROUND_COLOURS = {"light": "#f2f2f2", "dark": "#1b1b1b"}  # as gfem_scenes.THEMES
MAX_PER_PAGE = 2
# Matplotlib's SVG ids hash the content with this salt: fixed, a redraw is
# byte-identical and leaves no git diff.
SVG_RC = {"svg.fonttype": "path", "svg.hashsalt": "gfem-recipe-figures"}
# "Creator" would carry the matplotlib version, which churns every SVG on an upgrade.
SVG_METADATA = {"Date": None, "Creator": "gfem"}


def _figures():
    """The ``gfem_figures`` module (it imports matplotlib)."""
    return importlib.import_module("gfem_figures")


def new_figure(height):
    """An empty figure ``height`` inches tall at the width of the figure column.

    Constrained layout without a tight bounding box keeps the width exact, so
    the text has one scale on every page.
    """
    from matplotlib.figure import Figure

    return Figure(figsize=(WIDTH_IN, height), layout="constrained")


# --- reading a figure -------------------------------------------------------------


def _hex(colour):
    from matplotlib import colors as mcolors

    if not mcolors.is_color_like(colour):
        return None
    rgba = mcolors.to_rgba(colour)
    return None if rgba[3] == 0 else mcolors.to_hex(rgba)


def _drawn(fig):
    """The solid colours and the colormap names a figure draws, sorted."""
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
                    and artist.get_array() is not None
                ):
                    continue  # colormapped: its colours are the map's
                value = getattr(artist, f"get_{prop}")()
                values = value if isinstance(artist, Collection) else [value]
                colours |= {c for c in map(_hex, values) if c}
        get_cmap = getattr(artist, "get_cmap", None)
        array = getattr(artist, "get_array", lambda: None)()
        if get_cmap is not None and array is not None and array.ndim != 3:
            cmaps.add(get_cmap().name)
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


def _is_colormapped(fig):
    return bool(_drawn(fig)[1])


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


def _theme_files(fig, name, directory, ext):
    """Write both themes of ``fig``; return the colours and colormaps by theme."""
    figures = _figures()
    write = _svg if ext == "svg" else None
    drawn = {}
    for theme in THEMES:
        dark = (
            figures.recoloured(fig) if theme == "dark" else contextlib.nullcontext(())
        )
        with dark as unknown:
            if unknown:
                msg = (
                    f"{name}: no dark counterpart for {sorted(unknown)}; add it to "
                    "the recolour table in docs/_ext/gfem_figures.py"
                )
                raise ValueError(msg)
            data = write(fig) if write else _png(fig, theme)
            drawn[theme] = _drawn(fig)
        (directory / f"{name}-{theme}.{ext}").write_bytes(data)
    return {
        "colours": {t: drawn[t][0] for t in THEMES},
        "colormaps": {t: drawn[t][1] for t in THEMES},
    }


def _plot(fig, name, directory, dimensionless, alt):
    figures = _figures()
    if abs(fig.get_figwidth() - WIDTH_IN) > 1e-9:
        msg = f"{name}: {fig.get_figwidth()} in wide; use new_figure"
        raise ValueError(msg)
    for ax in fig.axes:
        if ax.images:
            ax.grid(False)  # the style's grid hides an image
    fig.canvas.draw()
    colormapped = _is_colormapped(fig)
    ext = "png" if colormapped else "svg"
    axes = _axes(fig)
    text = alt or _plain(figures.alt_text(fig))
    drawn = _theme_files(fig, name, directory, ext)
    return {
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
    }


def _render(plotter, name, directory, kind, alt):
    stills = _ext("gfem_stills")
    record = stills.save_still(plotter, name, kind, directory=directory)
    return {"figure": name, "format": "render", "alt": alt, **record}


def _ext(name):
    """A sibling module of ``docs/_ext``."""
    return importlib.import_module(name)


class Saver:
    """The ``save`` callable of a figure script, for one recipe.

    ``save(fig, suffix="", dimensionless=(), alt=None)`` writes a matplotlib
    figure, ``save(plotter, suffix, kind=..., alt=...)`` a PyVista render. The
    figure is named after the recipe, with ``-suffix`` when there is one. The
    sidecar of each figure is kept in ``records``.
    """

    def __init__(self, stem, directory=FIGURES, preview=None):
        """Write ``stem``'s figures into ``directory``; PNG reviews into ``preview``."""
        self.stem = stem
        self.directory = Path(directory)
        self.preview = None if preview is None else Path(preview)
        self.records = {}

    def name(self, suffix):
        """The figure's name for ``suffix``: the stem, or ``stem-suffix``."""
        if suffix and not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", suffix):
            msg = f"suffix {suffix!r} is not lowercase words joined by hyphens"
            raise ValueError(msg)
        return f"{self.stem}-{suffix}" if suffix else self.stem

    def __call__(self, figure, suffix="", *, dimensionless=(), kind=None, alt=None):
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
            record = _plot(figure, name, self.directory, dimensionless, alt)
            if self.preview is not None:
                self._preview(figure, name)
        else:
            if kind is None or not alt:
                msg = f"{name}: a render needs kind= and alt="
                raise ValueError(msg)
            record = _render(figure, name, self.directory, kind, alt)
        (self.directory / f"{name}.json").write_text(
            json.dumps(record, indent=1) + "\n", encoding="utf-8"
        )
        self.records[name] = record
        return record

    def _preview(self, fig, name):
        """PNG renders of both themes on their ground, for review by eye."""
        figures = _figures()
        self.preview.mkdir(parents=True, exist_ok=True)
        for theme in THEMES:
            dark = (
                figures.recoloured(fig)
                if theme == "dark"
                else contextlib.nullcontext(())
            )
            with dark:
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


def figure_html(record, src):
    """The ``<figure>`` of a sidecar; ``src`` maps a theme to the image's URL."""
    size = record.get("size_px", [600, 375])
    if record["format"] == "render":
        size = [1280, 800]
    imgs = "\n".join(_img(t, src(t), size, record["alt"]) for t in THEMES)
    return f'<figure class="gfem-figure">\n{imgs}\n</figure>'


def setup(app):
    """Register the ``recipe-figure`` directive."""
    from docutils import nodes
    from docutils.parsers.rst import Directive
    from sphinx.util import logging

    logger = logging.getLogger(__name__)

    class RecipeFigure(Directive):
        required_arguments = 1
        optional_arguments = 0
        has_content = False

        def run(self):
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
            here = (DOCS / env.docname).parent
            files = {t: FIGURES / f"{name}-{t}.{ext}" for t in THEMES}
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
                lambda t: Path(os.path.relpath(files[t], here)).as_posix(),
            )
            return [nodes.raw("", markup, format="html")]

    app.add_directive("recipe-figure", RecipeFigure)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
