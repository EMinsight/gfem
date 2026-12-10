"""Plots of gfem results: fields, arrows, spectra and the harmonic loop.

Needs the ``plot`` extra (``pip install "gfem[plot]"``). The styles are
``plt.style.use("gfem.plot.light")`` and ``plt.style.use("gfem.plot.dark")``,
the stylesheets ``light.mplstyle`` and ``dark.mplstyle`` of this package;
inside the dark one the dark colormaps are used. Importing this package
registers the ``gfem_*`` colormaps by name and picks no backend.

Example::

    import numpy as np
    import matplotlib.pyplot as plt
    import gfem
    import gfem.plot

    e = result.e_field(193.4e12, excite="o1")
    s = gfem.sample(
        e,
        x=np.linspace(-3e-6, 3e-6, 241),
        y=np.linspace(-1e-6, 1e-6, 81),
        z=0.0,
        component="y",
        phase="peak",
    )
    with plt.style.context("gfem.plot.dark"):
        fig, (top, bottom) = plt.subplots(2, layout="constrained")
        image = gfem.plot.field(s, ax=top)
        gfem.plot.spectrum(result.s, ax=bottom, wavelength=True)
    gfem.plot.loop(image).save("ey.mp4")

A `gfem.Field` or `gfem.RecoveredField` of a 2D mesh is drawn on its mesh by
``field`` itself, with ``component=``, ``regions=`` and ``subdivisions=``.

A field is also drawn in 3D on a pyvista plotter, its outer surface or a cut plane
with `field3d`, arrows on a plane with `arrows3d`, in the light or dark scene
theme of `theme`; `loop` saves a scene over one period as a GIF or movie::

    import pyvista as pv

    plotter = pv.Plotter(theme=gfem.plot.theme("dark"))
    ey = gfem.plot.field3d(e, plotter=plotter, z=0.11e-6, component="y")
    gfem.plot.arrows3d(e, plotter=plotter, z=0.11e-6)
    gfem.plot.loop(ey).save("scene.gif")
"""

try:
    import matplotlib as mpl  # noqa: F401
except ImportError as err:
    raise ImportError('gfem.plot needs matplotlib: pip install "gfem[plot]".') from err

from gfem.plot._colormaps import register
from gfem.plot._draw import arrows, field, spectrum
from gfem.plot._loop import SceneLoop, loop
from gfem.plot._scene import arrows3d, field3d, theme

register()

__all__ = [
    "SceneLoop",
    "arrows",
    "arrows3d",
    "field",
    "field3d",
    "loop",
    "spectrum",
    "theme",
]
