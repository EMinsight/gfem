"""The harmonic loop: drawn artists over one period, and saving it as MP4."""

from __future__ import annotations

import importlib
import importlib.util
import math
import operator
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

import matplotlib as mpl
import numpy as np
from matplotlib.animation import FuncAnimation, writers
from matplotlib.artist import Artist

from gfem.plot._draw import REGISTRY, _turn
from gfem.plot._scene import SCENES, glyphs_at

if TYPE_CHECKING:
    import pyvista
    from matplotlib.collections import TriMesh
    from matplotlib.image import AxesImage
    from matplotlib.lines import Line2D
    from matplotlib.quiver import Quiver

__all__ = ["SceneLoop", "loop"]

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


@overload
def loop(
    *artists: AxesImage | Line2D | Quiver | TriMesh,
    frames: int = 32,
    interval: float = 62.5,
) -> FuncAnimation: ...
@overload
def loop(
    *artists: pyvista.Actor, frames: int = 32, interval: float = 62.5
) -> SceneLoop: ...
def loop(
    *artists: Any,
    frames: int = 32,
    interval: float = 62.5,
) -> FuncAnimation | SceneLoop:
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

    The actors of `gfem.plot.field3d` and `gfem.plot.arrows3d` on one pyvista
    plotter are animated the same way and give a `SceneLoop`, which writes a GIF
    or a movie with ``save``. Colour limits and arrow scale stay fixed.

    Args:
        *artists: Artists returned by `gfem.plot.field` (a signed complex map, a
            map of a field on its mesh, or a curve) or `gfem.plot.arrows` (a
            complex sample); or actors returned by `gfem.plot.field3d` (a complex
            signed field) or `gfem.plot.arrows3d` (a complex field), never both
            kinds.
        frames: Frames per period, at least 2.
        interval: Milliseconds between frames; the default 62.5 is 16 frames
            per second, a 2 s period with 32 frames.

    Returns:
        The `matplotlib.animation.FuncAnimation`, or a `SceneLoop` for 3D actors.

    Raises:
        TypeError: No artist, an artist not drawn by gfem, or 2D artists mixed
            with 3D actors.
        ValueError: A real sample or a map that does not depend on the phase,
            artists on two figures or two plotters, ``frames`` below 2.
    """
    if not artists:
        msg = (
            "gfem.plot.loop needs at least one artist drawn by "
            "gfem.plot.field or gfem.plot.arrows"
        )
        raise TypeError(msg)
    scenes = [_is_scene(artist) for artist in artists]
    if any(scenes):
        if not all(scenes):
            msg = (
                "one loop animates either matplotlib artists or pyvista actors, "
                "not both"
            )
            raise TypeError(msg)
        return _scene_loop(artists, frames, interval)
    entries = []
    for artist in artists:
        try:
            entries.append(REGISTRY[artist])
        except (KeyError, TypeError):
            msg = (
                "gfem.plot.loop animates artists drawn by gfem.plot.field or "
                f"gfem.plot.arrows, not {type(artist).__name__}"
            )
            if not isinstance(artist, Artist):
                msg = (
                    "gfem.plot.loop animates artists drawn by gfem.plot.field or "
                    "gfem.plot.arrows, or actors drawn by gfem.plot.field3d or "
                    f"gfem.plot.arrows3d, not {type(artist).__name__}"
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
    frames = _count(frames)

    def draw(k: int) -> list[Any]:
        for artist, update, start in updates:
            update(artist, start + 2.0 * math.pi * k / frames)
        return list(artists)

    (figure,) = figures.values()
    return _Loop(
        figure, draw, frames=frames, interval=interval, blit=False, repeat=True
    )


def _count(frames: Any) -> int:
    """``frames`` as a Python int of at least 2, any integer type accepted."""
    try:
        count = -1 if isinstance(frames, bool) else operator.index(frames)
    except TypeError:
        count = -1  # not an integer
    if count < 2:
        msg = "frames must be an integer of at least 2"
        raise ValueError(msg)
    return count


def _is_scene(artist: Any) -> bool:
    try:
        return artist in SCENES
    except TypeError:  # not hashable, so not an actor
        return False


NO_IMAGEIO = 'saving a scene loop needs imageio: pip install "gfem[plot]"'
NO_MOVIE_WRITER = (
    "saving a scene loop as a movie needs imageio and imageio-ffmpeg: "
    'pip install "gfem[plot]"; or save a .gif'
)
CLOSED = (
    "the scene's plotter is closed (show() closes it by default); save the loop "
    "before show(), or show(auto_close=False)"
)
NO_SUFFIX = "give the loop file a suffix: .gif, .mp4, ..."
GIF_SUFFIX = "pyvista writes a GIF only to a file whose suffix is exactly .gif"
WRITER_OPEN = (
    "a movie or GIF writer is already open on the plotter; close it "
    "(plotter.close()) or finish it before saving the loop"
)


def _scene_loop(actors: tuple[Any, ...], frames: Any, interval: float) -> SceneLoop:
    for actor in actors:
        if not SCENES[actor].animates:
            raise ValueError(SCENES[actor].refusal)
    plotters = {id(p): p for p in (SCENES[a].plotter() for a in actors)}
    if len(plotters) != 1:
        msg = "the actors of one loop must be on one plotter"
        raise ValueError(msg)
    return SceneLoop(actors, _count(frames), interval)


def _closed(plotter: Any) -> bool:
    return plotter.render_window is None or bool(getattr(plotter, "_closed", False))


class SceneLoop:
    r"""A 3D scene over one period of the time-harmonic oscillation.

    Frame :math:`k` of :math:`n` shows each actor at
    :math:`\mathrm{Re}(F e^{i(\phi_0 + 2\pi k/n)})`,
    :math:`\phi_0` being the ``phase`` it was drawn at, so frame 0 is the still scene.
    The convention is :math:`e^{+i\omega t}`. Colour limits and arrow scale are fixed.
    Build one with `gfem.plot.loop`.

    Attributes:
        frames: Frames per period.
        interval: Milliseconds between frames.
    """

    def __init__(self, actors: tuple[Any, ...], frames: int, interval: float) -> None:
        self.actors = actors
        self.frames = frames
        self.interval = interval

    def save(self, path: str | Path) -> None:
        """Render the frames of one period to a file.

        A ``.gif`` goes through ``plotter.open_gif``, any other suffix (``.mp4``,
        ``.webm``...) through ``plotter.open_movie`` at ``1000 / interval``
        frames per second, the suffix choosing the container. The plotter's
        window and camera are what is rendered. Afterwards the writer is closed
        and the actors are back on frame 0, so ``plotter.show()`` still shows the
        still scene.

        Args:
            path: The output file.

        Raises:
            ValueError: ``path`` has no suffix, or a ``.gif`` in capitals (pyvista
                writes a GIF to ``.gif`` only).
            RuntimeError: imageio (or imageio-ffmpeg, for a movie) is not
                installed, the plotter is closed, or a writer is already open
                on it.
        """
        path = Path(path)
        plotter, gif = _check_save(path, self.actors)
        stills = [_Still.of(actor) for actor in self.actors]
        fps = 1000.0 / self.interval
        if gif:
            plotter.open_gif(str(path), fps=fps)
        else:
            plotter.open_movie(str(path), framerate=fps)
        try:
            for k in range(self.frames):
                for actor in self.actors:
                    _set_frame(actor, 2.0 * math.pi * k / self.frames)
                plotter.write_frame()
        finally:
            if plotter.mwriter is not None:
                plotter.mwriter.close()
                plotter.mwriter = None
            for still in stills:
                still.restore()


def _check_save(path: Path, actors: tuple[Any, ...]) -> tuple[Any, bool]:
    """The plotter and whether a GIF, after refusing a save that cannot work."""
    plotter = SCENES[actors[0]].plotter()
    suffix = path.suffix
    if not suffix:
        raise ValueError(NO_SUFFIX)
    if suffix.lower() == ".gif" and suffix != ".gif":
        raise ValueError(GIF_SUFFIX)
    if plotter is None or _closed(plotter):
        raise RuntimeError(CLOSED)
    if plotter.mwriter is not None:
        raise RuntimeError(WRITER_OPEN)
    gif = suffix == ".gif"
    # Looked for, not imported: the writers load when pyvista opens them.
    if importlib.util.find_spec("imageio") is None:
        raise RuntimeError(NO_IMAGEIO if gif else NO_MOVIE_WRITER)
    if not gif and importlib.util.find_spec("imageio_ffmpeg") is None:
        raise RuntimeError(NO_MOVIE_WRITER)
    return plotter, gif


class _Still:
    """An actor's frame 0, kept to put it back exactly."""

    def __init__(self, dataset: Any, saved: Any) -> None:
        self.dataset = dataset
        self.saved = saved

    @classmethod
    def of(cls, actor: Any) -> _Still:
        dataset = SCENES[actor].dataset
        if SCENES[actor].cloud is None:
            return cls(dataset, np.array(dataset.point_data["shown"]))
        return cls(dataset, dataset.copy())

    def restore(self) -> None:
        if isinstance(self.saved, np.ndarray):
            self.dataset.point_data["shown"] = self.saved
        else:
            self.dataset.copy_from(self.saved)


def _set_frame(actor: Any, shift: float) -> None:
    """Put ``actor`` at the phase it was drawn at plus ``shift``."""
    scene = SCENES[actor]
    dataset = scene.dataset
    angle = scene.phase + shift
    if scene.cloud is not None:
        dataset.copy_from(
            glyphs_at(scene.cloud, scene.vectors, angle, scene.factor, scene.geom)
        )
        return
    values = np.asarray(dataset.point_data["values_real"]) + 1j * np.asarray(
        dataset.point_data["values_imag"]
    )
    dataset.point_data["shown"] = _turn(values, angle)


def _root(artist: Any) -> Any:
    """The figure that owns ``artist``, a subfigure resolved to its parent figure."""
    figure = artist.figure
    while (parent := getattr(figure, "figure", figure)) is not figure:
        figure = parent
    return figure
