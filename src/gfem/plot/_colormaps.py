"""The gfem colormaps, built from the rules of ``_rules``."""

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
