"""Plots of gfem results: the light and dark styles and the colour rules.

Needs the ``plot`` extra (``pip install "gfem[plot]"``). The styles are
``plt.style.use("gfem.plot.light")`` and ``plt.style.use("gfem.plot.dark")``,
the stylesheets ``light.mplstyle`` and ``dark.mplstyle`` of this package.
"""

try:
    import matplotlib as mpl  # noqa: F401
except ImportError as err:
    raise ImportError('gfem.plot needs matplotlib: pip install "gfem[plot]".') from err

# The plotting functions are added below this line.
