"""The harmonic loop: drawn artists over one period, and saving it as MP4."""

from __future__ import annotations

import importlib
import math
import operator
from typing import TYPE_CHECKING, Any

import matplotlib as mpl
from matplotlib.animation import FuncAnimation, writers

from gfem.plot._draw import REGISTRY

if TYPE_CHECKING:
    from matplotlib.image import AxesImage
    from matplotlib.lines import Line2D
    from matplotlib.quiver import Quiver

__all__ = ["loop"]

NO_FFMPEG = (
    "saving an MP4 needs ffmpeg, which was not found: put ffmpeg on the PATH or "
    "pip install imageio-ffmpeg; or save a .gif, or show the loop in a notebook "
    "with IPython.display.HTML(animation.to_jshtml())"
)


class _Loop(FuncAnimation):
    """A `FuncAnimation` that can save an MP4 where matplotlib alone cannot.

    Without ffmpeg matplotlib falls back to Pillow and fails on ``.mp4`` with
    an error that names neither cause nor remedy.
    """

    def save(
        self, filename: Any, writer: Any = None, *args: Any, **kwargs: Any
    ) -> None:
        """Save as `FuncAnimation.save` does; an MP4 also finds ``imageio_ffmpeg``.

        For a ``.mp4`` filename with no ``writer``, ffmpeg is looked up on
        matplotlib's path (``animation.ffmpeg_path``), then in the
        ``imageio-ffmpeg`` package (used for this call only, no global
        setting changes). Raises `RuntimeError` when neither is found.
        """
        if writer is not None or not str(filename).lower().endswith(".mp4"):
            super().save(filename, writer, *args, **kwargs)
            return
        if writers.is_available("ffmpeg"):
            super().save(filename, writer, *args, **kwargs)
            return
        try:
            exe = importlib.import_module("imageio_ffmpeg").get_ffmpeg_exe()
        except (ImportError, RuntimeError, OSError):
            raise RuntimeError(NO_FFMPEG) from None
        with mpl.rc_context({"animation.ffmpeg_path": exe}):
            super().save(filename, writer, *args, **kwargs)


def loop(
    *artists: AxesImage | Line2D | Quiver, frames: int = 32, interval: float = 62.5
) -> FuncAnimation:
    r"""Animate drawn fields over one period of the time-harmonic oscillation.

    Frame :math:`k` sets each artist to
    :math:`\mathrm{Re}(F e^{i(\phi_0 + 2\pi k/n)})`, :math:`k < n` frames,
    with :math:`\phi_0` the ``phase`` the artist was drawn at: frame 0 is the
    static figure and the loop stops short of a full turn. The convention is
    :math:`e^{+i\omega t}`, :math:`\phi = \omega t`. Colour limits, y limits
    and arrow scale stay fixed. The artists share one figure and are animated
    together.

    ``save`` of the result writes a GIF with Pillow, or an MP4 with ffmpeg
    (on the PATH, or from the ``imageio-ffmpeg`` package when installed);
    without ffmpeg it raises a `RuntimeError` that says so. Keep a reference to
    the animation while it is shown or saved.

    Args:
        *artists: Artists returned by `gfem.plot.field` (a signed complex map or
            curve) or `gfem.plot.arrows` (a complex sample).
        frames: Frames per period, at least 2.
        interval: Milliseconds between frames; the default 62.5 is 16 frames
            per second, a 2 s period with 32 frames.

    Returns:
        The `matplotlib.animation.FuncAnimation`.

    Raises:
        TypeError: No artist, or an artist not drawn by gfem.
        ValueError: A real sample or a map that does not depend on the phase,
            artists on two figures, ``frames`` below 2.
    """
    if not artists:
        msg = (
            "gfem.plot.loop needs at least one artist drawn by "
            "gfem.plot.field or gfem.plot.arrows"
        )
        raise TypeError(msg)
    entries = []
    for artist in artists:
        try:
            entries.append(REGISTRY[artist])
        except (KeyError, TypeError):
            msg = (
                "gfem.plot.loop animates artists drawn by gfem.plot.field or "
                f"gfem.plot.arrows, not {type(artist).__name__}"
            )
            raise TypeError(msg) from None
    updates = []
    for artist, entry in zip(artists, entries, strict=True):
        if not entry.complex:
            msg = "a real sample does not oscillate"
            raise ValueError(msg)
        if entry.update is None:
            msg = (
                f"a {entry.kind} map does not change over a period; "
                "loop a complex field drawn as signed"
            )
            raise ValueError(msg)
        updates.append((artist, entry.update, entry.phase))
    figures = {id(_root(artist)): _root(artist) for artist in artists}
    if len(figures) != 1:
        msg = "the artists of one loop must be on one figure"
        raise ValueError(msg)
    try:
        count = -1 if isinstance(frames, bool) else operator.index(frames)
    except TypeError:
        count = -1  # not an integer
    if count < 2:
        msg = "frames must be an integer of at least 2"
        raise ValueError(msg)

    frames = count  # any integer type, numpy included, as a Python int

    def draw(k: int) -> list[Any]:
        for artist, update, start in updates:
            update(artist, start + 2.0 * math.pi * k / frames)
        return list(artists)

    (figure,) = figures.values()
    return _Loop(
        figure, draw, frames=frames, interval=interval, blit=False, repeat=True
    )


def _root(artist: Any) -> Any:
    """The figure that owns ``artist``, a subfigure resolved to its parent figure."""
    figure = artist.figure
    while (parent := getattr(figure, "figure", figure)) is not figure:
        figure = parent
    return figure
