"""Theme-paired matplotlib figures for the docs build.

When ``just notebooks`` executes the tutorials for the docs, every kernel
runs ``docs/_ipython/profile_default/startup/00-gfem-figures.py`` (the recipe
points ``IPYTHONDIR`` at ``docs/_ipython``), which calls `install`. From then
on a displayed figure is drawn in the gfem style and its output holds, next
to the plain (light) ``image/png``, a ``text/html`` light and dark PNG pair,
swapped by Shibuya's ``light-only`` / ``dark-only`` classes. The notebooks
are committed with those outputs and the docs build renders the pair. The
dark render is the same figure recoloured by role: every colour is looked up
in a light-to-dark table and replaced, the PNG is drawn, and the figure is
restored. The notebooks themselves stay plain matplotlib.

The recolour table pairs each colour of ``docs/_mpl/gfem.mplstyle`` with the
same key of ``docs/_mpl/gfem-dark.mplstyle`` (the plot cycle pairs entry by
entry), plus the site's colour tokens (``gfem.css``) and plain colours the
styles do not name.
A colour or colormap outside the table is written to stderr, which lands in
the committed output; the docs build turns it into a warning
(``nb_output_stderr = "warn"``) and ``-W`` into a failure: an off-palette
figure cannot reach the site silently.
"""

import base64
import contextlib
import html
import io
import logging
import struct
import sys
from pathlib import Path

import matplotlib as mpl
from matplotlib import colors as mcolors
from matplotlib import font_manager
from matplotlib import style as mstyle
from matplotlib.artist import Artist
from matplotlib.collections import Collection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

MPL_DIR = Path(__file__).resolve().parents[1] / "_mpl"
LIGHT_STYLE = MPL_DIR / "gfem.mplstyle"
DARK_STYLE = MPL_DIR / "gfem-dark.mplstyle"
FONTS = MPL_DIR / "fonts"

DPI = 192  # twice the CSS pixel density, so the PNGs stay sharp on HiDPI screens
CSS_DPI = 96

# The site's colour tokens (docs/_static/gfem.css, light -> dark) that the
# styles do not name.
TOKENS = {
    "#ffffff": "#1b1b1b",  # white, as tutorials hard-code it
    "#f2f2f2": "#1b1b1b",  # ground
    "#c4c4c4": "#474747",  # mesh
    "#b5262f": "#f0555a",  # accent (the signal red)
    "#ecd5d6": "#4a2426",  # accent-soft
}
# Achromatic colours the tutorials hard-code: color="k" and color="gray".
PLAIN = {
    "#000000": "#ececea",  # "k" -> ink-dark
    "#808080": "#9a9a96",  # "gray" -> muted-dark
}

# The ramps, stops from low to high, per theme. The sensitivity ramp is one hue
# from the ground to the signal red; the three kind ramps are the ones the card
# stills use (docs/_ext/gfem_stills.py): magnitude (grey to red), signed (cycle
# blue, grey at zero, red) and temperature (grey, cycle orange, deep orange).
# The dark grey ends are the dark mesh token, the zero of a field on a dark body.
# The cyclic phase ramp is a list of (position, colour) pairs: the palette's six
# hues, each moved to one lightness (L* 55 light, 65 dark) by mixing with black
# or white, spaced by their CIELAB distance, red at phase 0 and the seam at the
# teal between green and blue, where position 0 and 1 meet.
RAMPS = {
    "gfem_sensitivity": ("#f2f2f2", "#b5262f"),
    "gfem_sensitivity_dark": ("#1b1b1b", "#d63038"),
    "gfem_magnitude": ("#dcdcdc", "#b5262f"),
    "gfem_magnitude_dark": ("#474747", "#f0555a"),
    "gfem_signed": ("#2a78d6", "#dcdcdc", "#b5262f"),
    "gfem_signed_dark": ("#3987e5", "#474747", "#f0555a"),
    "gfem_temperature": ("#dcdcdc", "#eb6834", "#a64600"),
    "gfem_temperature_dark": ("#474747", "#d95926", "#f0904a"),
    "gfem_phase": (
        (0.0, "#229188"),
        (0.19, "#3f85da"),
        (0.28, "#8375df"),
        (0.44, "#c26789"),
        (0.5, "#ca656b"),
        (0.67, "#b17800"),
        (0.93, "#179668"),
        (1.0, "#229188"),
    ),
    "gfem_phase_dark": (
        (0.0, "#49ad9c"),
        (0.19, "#63a1eb"),
        (0.27, "#9d93ec"),
        (0.42, "#e080a3"),
        (0.5, "#f3787c"),
        (0.69, "#cf921c"),
        (0.96, "#43b08a"),
        (1.0, "#49ad9c"),
    ),
}
# Where a cyclic ramp has no value: the masked pixels of a phase map, the signed
# zero of each theme (as the ramps' own grey ends).
BAD = {"gfem_phase": "#dcdcdc", "gfem_phase_dark": "#474747"}
CMAP_SWAP = {
    name: f"{name}_dark"
    for name in (
        "gfem_sensitivity",
        "gfem_magnitude",
        "gfem_signed",
        "gfem_temperature",
        "gfem_phase",
    )
}
# Greyscale density maps are data: the same in both themes.
DATA_CMAPS = {"gray", "gray_r", "Greys", "Greys_r"}

COLOUR_PROPS = {
    Line2D: ("color", "markerfacecolor", "markeredgecolor", "markerfacecoloralt"),
    Text: ("color",),
    Patch: ("facecolor", "edgecolor"),
    Collection: ("facecolor", "edgecolor"),
}


def _style_colours(path):
    """The colours of a style file: {key: hex} with the cycle as ``cycle[i]``."""
    rc = mpl.rc_params_from_file(path, use_default_template=False)
    out = {}
    for key, value in rc.items():
        if key == "axes.prop_cycle":
            for i, colour in enumerate(value.by_key()["color"]):
                out[f"cycle[{i}]"] = mcolors.to_hex(colour)
        elif (
            isinstance(value, str) and value != "none" and mcolors.is_color_like(value)
        ):
            out[key] = mcolors.to_hex(value)
    return out


def _recolour_table():
    light, dark = _style_colours(LIGHT_STYLE), _style_colours(DARK_STYLE)
    if light.keys() != dark.keys():
        raise ValueError(
            f"{LIGHT_STYLE.name} and {DARK_STYLE.name} name different colours: "
            f"{sorted(light.keys() ^ dark.keys())}"
        )
    table = {**TOKENS, **PLAIN}
    for key, colour in light.items():
        if table.setdefault(colour, dark[key]) != dark[key]:
            raise ValueError(
                f"{colour} ({key}) has two dark counterparts: "
                f"{table[colour]} and {dark[key]}"
            )
    return table


RECOLOUR = _recolour_table()


def _ramp(name, stops):
    pairs = [stop if isinstance(stop, tuple) else (None, stop) for stop in stops]
    rgb = [mcolors.to_rgb(colour) for _, colour in pairs]
    if name.startswith("gfem_sensitivity"):
        # The sensitivity ramp stops short of the full red: 0.92 * red + 0.08 * ground.
        rgb[-1] = [0.92 * a + 0.08 * g for a, g in zip(rgb[-1], rgb[0], strict=True)]
    if pairs[0][0] is not None:
        rgb = list(zip((at for at, _ in pairs), rgb, strict=True))
    cmap = LinearSegmentedColormap.from_list(name, rgb)
    return cmap.with_extremes(bad=BAD[name]) if name in BAD else cmap


def ramp(name):
    """The colormap of one `RAMPS` entry, built the same way everywhere."""
    return _ramp(name, RAMPS[name])


def _not_a_weight_fallback(record):
    # Matplotlib looks up every font.family entry for glyph fallback and logs
    # each weight it lacks (DejaVu Sans has no 600). In a kernel that log line
    # is stderr, which the docs build treats as a warning.
    return not record.getMessage().startswith("findfont: Failed to find font weight")


def apply_style():
    """Register Barlow and the sensitivity colormaps, then apply the light style."""
    logging.getLogger("matplotlib.font_manager").addFilter(_not_a_weight_fallback)
    for font in sorted(FONTS.glob("*.ttf")):
        font_manager.fontManager.addfont(font)
    for name in RAMPS:
        if name not in mpl.colormaps:
            mpl.colormaps.register(ramp(name))
    mstyle.use(LIGHT_STYLE)


def _dark(colour, unknown, where):
    """The dark counterpart of one colour, alpha kept; None leaves it as is."""
    rgba = mcolors.to_rgba(colour)
    if rgba[3] == 0:
        return None
    dark = RECOLOUR.get(mcolors.to_hex(rgba))
    if dark is None:
        unknown.add(f"{mcolors.to_hex(rgba)} ({where})")
        return None
    return (*mcolors.to_rgb(dark), rgba[3])


def _recolour(artist, undo, unknown):
    # Read every colour before setting any: a marker colour left on "auto"
    # follows the line colour, so it must be read while still light.
    current = [
        (prop, getattr(artist, f"get_{prop}")())
        for kind, props in COLOUR_PROPS.items()
        if isinstance(artist, kind)
        for prop in props
        if not (
            prop == "facecolor"
            and isinstance(artist, Collection)
            and artist.get_array() is not None  # colormapped: swapped below
        )
    ]
    for prop, value in current:
        where = f"{type(artist).__name__} {prop}"
        if isinstance(artist, Collection):
            rows = [_dark(c, unknown, where) for c in value]
            if all(r is None for r in rows):
                continue
            new = [
                tuple(c) if r is None else r for r, c in zip(rows, value, strict=True)
            ]
        else:
            new = _dark(value, unknown, where)
            if new is None:
                continue
        setter = getattr(artist, f"set_{prop}")
        undo.append((setter, value))
        setter(new)
    get_cmap = getattr(artist, "get_cmap", None)
    if get_cmap is None or artist.get_array() is None:
        return
    if artist.get_array().ndim == 3:  # an RGB(A) image: its own colours, no map
        return
    name = get_cmap().name
    if name in CMAP_SWAP:
        undo.append((artist.set_cmap, get_cmap()))
        artist.set_cmap(CMAP_SWAP[name])
    elif name not in DATA_CMAPS:
        unknown.add(f"colormap {name!r} ({type(artist).__name__})")


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight", transparent=True)
    return buf.getvalue()


@contextlib.contextmanager
def recoloured(fig):
    """Recolour ``fig`` to its dark counterpart; yield the unknown colours.

    Inside the block every colour and colormap of the figure is the dark one of
    the recolour table, so the caller draws it (``savefig``) or reads it. The
    yielded set holds a description of each colour or colormap the table does
    not know (left as it is); it is complete once the block has been entered.
    The figure is restored on exit, whatever happens inside.
    """
    undo, unknown = [], set()
    artists = fig.findobj(lambda a: isinstance(a, Artist) and a.get_visible())
    try:
        for artist in artists:
            _recolour(artist, undo, unknown)
        yield unknown
    finally:
        for setter, value in reversed(undo):
            setter(value)


def _dark_png(fig):
    with recoloured(fig) as unknown:
        png = _png(fig)
    for item in sorted(unknown):
        sys.stderr.write(
            f"gfem_figures: no dark counterpart for {item}; add it to the "
            "recolour table in docs/_ext/gfem_figures.py\n"
        )
    return png


def alt_text(fig):
    """The default alt text of a figure: its axes, "Y against X"."""
    parts = []
    for ax in fig.axes:
        # The gfem style puts titles on the left; read whichever slot is set.
        title = next(
            (t for loc in ("left", "center", "right") if (t := ax.get_title(loc))), ""
        )
        x, y = ax.get_xlabel(), ax.get_ylabel()
        if y and x:
            parts.append(f"{title + ': ' if title else ''}{y} against {x}")
        elif title or y:
            parts.append(title or y)
    return "Plot of " + "; ".join(parts) if parts else "Plot"


def _img(theme, png, alt):
    width = struct.unpack(">I", png[16:20])[0] * CSS_DPI // DPI  # PNG IHDR width
    data = base64.b64encode(png).decode("ascii")
    return (
        f'<img class="{theme}-only" src="data:image/png;base64,{data}" '
        f'width="{width}" alt="{html.escape(alt)}">'
    )


def _no_grid_on_images(fig):
    # The style's grid is for plots; drawn over an image it hides the data.
    for ax in fig.axes:
        if ax.images:
            ax.grid(False)


def figure_html(fig: Figure) -> str:
    """The light and dark renders of ``fig`` as two theme-switched ``<img>``."""
    _no_grid_on_images(fig)
    alt = alt_text(fig)
    light = _png(fig)
    dark = _dark_png(fig)
    return _img("light", light, alt) + "\n" + _img("dark", dark, alt)


def install(shell):
    """Apply the gfem style and display figures as light/dark pairs in ``shell``."""
    apply_style()
    html_formatter = shell.display_formatter.formatters["text/html"]

    def register(*_):
        html_formatter.for_type(Figure, figure_html)

    # Importing pyplot selects the inline backend's formats, which drops every
    # Figure formatter (IPython's select_figure_formats). Registering again
    # after each cell, before the inline backend's own post_execute hook
    # displays the cell's figures, keeps the pair.
    register()
    shell.events.register("pre_run_cell", register)
    shell.events.register("post_execute", register)
