"""The gfem colormaps, built from the rules of ``_rules``."""

import matplotlib as mpl
from matplotlib import colors as mcolors
from matplotlib.colors import LinearSegmentedColormap

from gfem.plot._rules import BAD, RAMPS


def _ramp(name, stops):
    pairs = [stop if isinstance(stop, tuple) else (None, stop) for stop in stops]
    rgb = [mcolors.to_rgb(colour) for _, colour in pairs]
    if name.startswith("gfem_sensitivity"):
        # The sensitivity ramp stops short of the full red: 0.92 * red + 0.08 * ground.
        rgb[-1] = [0.92 * a + 0.08 * g for a, g in zip(rgb[-1], rgb[0], strict=True)]  # ty: ignore[invalid-assignment]
    if pairs[0][0] is not None:
        rgb = list(zip((at for at, _ in pairs), rgb, strict=True))
    cmap = LinearSegmentedColormap.from_list(name, rgb)  # ty: ignore[invalid-argument-type]
    return cmap.with_extremes(bad=BAD[name]) if name in BAD else cmap


def ramp(name):
    """The colormap of one `RAMPS` entry, built the same way everywhere."""
    return _ramp(name, RAMPS[name])


def register():
    """Register every ramp in `matplotlib.colormaps` under its ``gfem_*`` name.

    Idempotent: a name already present is skipped, not forced, so a map the user
    registered under that name is never overridden. Adds names only; no default
    colormap or style changes.
    """
    for name in RAMPS:
        if name not in mpl.colormaps:
            mpl.colormaps.register(ramp(name))


def _luminance(colour):
    r"""The WCAG relative luminance of a colour, in $[0, 1]$.

    $0.2126\,R + 0.7152\,G + 0.0722\,B$ on the linearised sRGB channels.
    """
    channels = [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        for c in mcolors.to_rgb(colour)
    ]
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def ramp_name(kind, *, ink=None):
    """The registered colormap name of a quantity ``kind`` under an ink.

    The ``_dark`` ramp when the ink is light (relative luminance above 0.5), else
    the light one. ``ink`` is any matplotlib colour; ``None`` reads the text
    colour of the active style when called, so call it inside the style context
    that made the figure.
    """
    colour = mpl.rcParams["text.color"] if ink is None else ink
    dark = _luminance(colour) > 0.5
    return f"gfem_{kind}_dark" if dark else f"gfem_{kind}"
