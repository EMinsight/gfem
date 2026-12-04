r"""Recipe figures: the directive that places them and the helpers that write them.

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

Helpers draw a quantity in the colormap and norm of its kind (``gfem_stills.KINDS``)
and record what they drew, so that the sidecar can say it and the guard test can
check it:

- ``field_map`` (2D), ``plane``, ``surface`` (3D): a field; signed fields are
  $\pm\max|F|$ about zero, magnitudes run from 0, a log norm spans three decades
  and says so in its label, a phase is cyclic with the weak field masked;
- ``quiver``, ``cones``: $\mathrm{Re}(F e^{i\phi})$ at a stated phase;
  ``streamlines``, ``tubes``: only the real, time-averaged power flow
  $\tfrac12\mathrm{Re}(E\times H^*)$ or the heat flux $-k\nabla T$;
- ``harmonic``: the update that sets $\mathrm{Re}(F e^{i\phi})$ on what was
  drawn. Handed to ``save`` as ``frames=``, it makes the figure a loop: 32 frames
  over one period, H.264, the static figure as its poster. A render without a
  loop also ships a vtk.js scene pair, opened by the "Rotate in 3D" button.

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
is the figure that the page's own preceding block draws; the older two-line form, a
backtick fence of the same name with no content, stays valid for a figure that still
has a script of its own. The directive emits raw HTML, not image nodes, because
Sphinx copies the file of every image node into ``_images/`` while ``_static/`` is
copied already.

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
import math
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
ARROWS = 24  # arrows along the longer side of a quiver
PLANE_MAX = 250  # samples per side of a scene's cut plane
SCENE_MAX = 1_500_000  # B per .vtksz
SCENE_DROP_BITS = 5  # mantissa bits a scene's floats do not keep, of 23
VIDEO_MAX = 500_000  # B per .mp4
WARP_SPAN = 0.04  # the largest displacement of a warped mesh, of the span
FLUXES = ("power flow", "heat flux")  # real, time-averaged or steady
GLYPHED = ("field", "displacement")  # real parts at a stated phase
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


def new_figure(height):
    """An empty figure ``height`` inches tall at the width of the figure column.

    Constrained layout without a tight bounding box keeps the width exact, so
    the text has one scale on every page.
    """
    from matplotlib.figure import Figure

    return Figure(figsize=(WIDTH_IN, height), layout="constrained")


# --- numbers: the norm of each kind, points and surfaces (NumPy only) ---------------


def phases(n=FRAMES):
    r"""The phases $2\pi k/n$, $k < n$, of a loop: it stops short of a full turn."""
    return 2.0 * np.pi * np.arange(n) / n


def rotate_phase(field, component=None):
    r"""``field`` turned so that its largest $|F|$ is real and positive.

    A mode's phase is arbitrary: with the turn, phase 0 is the instant of the
    field's peak. ``component`` picks the last-axis component that sets the turn of
    a vector field, whose rows are the points; the turn applies to all of them.
    """
    array = np.asarray(field)
    ref = (array if component is None else array[..., component]).reshape(-1)
    return array * np.exp(-1j * np.angle(ref[np.argmax(np.abs(ref))]))


def rectangle(x0, x1, y0, y1):
    """The outline (no fill) of a core or a heater, a patch in the figure's ink."""
    from matplotlib.patches import Rectangle

    return Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=0.8, ec="#262626")


def grid(**axes):
    """Points of a plane for `gfem.Field.at`, and the shape of the values read there.

    Pass ``x``, ``y`` and ``z``, two of them as 1D coordinate arrays and one as a
    number. Returns ``(points, shape)``: ``points`` is ``(n, 3)`` in metres with the
    first varying axis (in the order x, y, z) along the columns and the second
    along the rows, so ``values.reshape(shape)`` is ready for `field_map` with
    ``extent=(u[0], u[-1], v[0], v[-1])``.
    """
    if set(axes) != {"x", "y", "z"}:
        msg = "grid takes x, y and z"
        raise ValueError(msg)
    varying = [k for k in "xyz" if np.ndim(axes[k]) == 1]
    if len(varying) != 2:
        msg = "grid needs two coordinate arrays and one number: a plane"
        raise ValueError(msg)
    u, v = (np.asarray(axes[k], float) for k in varying)
    columns, rows = np.meshgrid(u, v)
    points = np.empty((rows.size, 3))
    points[:, "xyz".index(varying[0])] = columns.ravel()
    points[:, "xyz".index(varying[1])] = rows.ravel()
    fixed = next(k for k in "xyz" if k not in varying)
    points[:, "xyz".index(fixed)] = float(axes[fixed])
    return points, rows.shape


def smoothed_plane(field, side, y, *, offsets, smooth):
    r"""$|\mathbf{E}|$ of a field on the plane at height ``y``, without the mesh grain.

    The normal component of $\mathbf{E}$ jumps across element faces, which draws the
    elements on a fine grid. This averages the field over the planes ``y + offsets``
    (the first axis of a `grid` is ``x``, the second ``z``, both from ``side``), then
    smooths each component with a Gaussian of width ``smooth`` (all in metres).
    Returns the ``(len(side), len(side))`` modulus, rows along $z$.
    """
    from scipy.ndimage import gaussian_filter

    mean = 0.0
    for offset in offsets:
        points, shape = grid(x=side, y=y + offset, z=side)
        mean = mean + np.nan_to_num(np.asarray(field.at(points))) / len(offsets)
    sigma = smooth / (side[1] - side[0])
    parts = [mean[:, i].reshape(shape) for i in range(3)]
    return np.sqrt(
        sum(
            gaussian_filter(q.real, sigma) ** 2 + gaussian_filter(q.imag, sigma) ** 2
            for q in parts
        )
    )


def power_flow(field, s):
    r"""The power flow $\tfrac12\mathrm{Re}(\mathbf{E}\times\mathbf{H}^*)$ on a cube.

    ``field`` is a gfem electric field; the points are the cube ``s`` x ``s`` x ``s``
    (1D coordinates in metres). $\mathbf{H} = \mathbf{B}/\mu_0$ is the solver's own
    curl of $\mathbf{E}$, `gfem.Field.b`, exact on each element, so nothing is
    differenced across a material interface. Returns ``(n, n, n, 3)`` in W/m$^2$
    (zero where the point is outside the mesh), the first three axes along $x, y, z$.
    """
    from scipy.constants import mu_0

    x, y, z = np.meshgrid(s, s, s, indexing="ij")
    cube = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    e = np.nan_to_num(np.asarray(field.at(cube)))
    h = np.nan_to_num(np.asarray(field.b().at(cube))) / mu_0
    return (0.5 * np.real(np.cross(e, np.conj(h)))).reshape(len(s), len(s), len(s), 3)


def flow_cloud(s, flow, name="S"):
    """A PyVista image of a cube's vectors (``power_flow`` of the cube ``s``)."""
    import pyvista as pv

    cloud = pv.ImageData(
        dimensions=(len(s),) * 3, spacing=(s[1] - s[0],) * 3, origin=(s[0],) * 3
    )
    # ImageData orders its points with x fastest
    cloud[name] = np.transpose(flow, (2, 1, 0, 3)).reshape(-1, 3)
    return cloud


_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])  # opposite vertex 0..3


def boundary(points, tets, keep):
    """The outer triangles of kept tetrahedra: ``(float32 points, int32 triangles)``.

    ``keep`` is a boolean mask or the indices of the cells to keep: a device's
    regions, never its PML, air or background. A face is outer when one kept cell
    owns it; the points are compacted to the ones used and the triangles face
    outward.
    """
    points = np.asarray(points, float)
    cells = np.asarray(tets)[np.asarray(keep)]
    faces = cells[:, _FACES].reshape(-1, 3)  # face i of a cell lacks its vertex i
    opposite = cells.reshape(-1)
    _, inverse, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    outer = counts[inverse.reshape(-1)] == 1
    faces, opposite = faces[outer], opposite[outer]
    a, b, c = (points[faces[:, i]] for i in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), points[opposite] - a) > 0
    faces[inward] = faces[inward][:, ::-1]
    used, flat = np.unique(faces, return_inverse=True)
    return points[used].astype(np.float32), flat.reshape(-1, 3).astype(np.int32)


def _log_label(label):
    """``label`` with ", log scale" inside its unit parentheses (or after it)."""
    if label.rstrip().endswith(")"):
        return label.rstrip()[:-1] + ", log scale)"
    return f"{label} (log scale)"


# --- what a helper drew, for the sidecar --------------------------------------------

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


def _ink():
    """The text colour of the active style: the figure's ink."""
    import matplotlib as mpl
    from matplotlib import colors as mcolors

    return mcolors.to_hex(mpl.rcParams["text.color"])


def _glyph_vectors(quantity, phase, *arrays):
    """The real arrows of a quiver or cone field, from its quantity and phase."""
    if quantity in GLYPHED:
        if phase is None:
            msg = f"a {quantity} is drawn at a stated phase: pass phase="
            raise ValueError(msg)
        turn = np.exp(1j * phase)
        return [np.real(np.asarray(a) * turn) for a in arrays]
    if quantity in FLUXES:
        if phase is not None or any(np.iscomplexobj(a) for a in arrays):
            msg = f"a {quantity} is real and time-averaged: no phase, no complex array"
            raise ValueError(msg)
        return [np.asarray(a, float) for a in arrays]
    msg = f"unknown quantity {quantity!r}; choose one of {(*FLUXES, *GLYPHED)}"
    raise ValueError(msg)


def _step(*shape):
    """The subsampling stride that leaves `ARROWS` samples on the longest side."""
    return max(1, math.ceil(max(shape) / ARROWS))


# --- 2D helpers ---------------------------------------------------------------------


def field_map(ax, extent, values, kind, *, label, log=False):
    r"""Draw ``values`` on ``ax`` as an image in the colormap and norm of ``kind``.

    ``values[row, column]`` with rows along $y$ (`grid`), ``extent`` as for
    ``imshow``. A complex signed field is drawn as $\mathrm{Re}\,F$ with the
    limits $\pm\max|F|$; a phase is $\arg F$ on the cyclic ramp, nearest
    neighbour so that the wrap is not averaged into a false colour, masked where
    the field is weak. ``log=True`` (magnitudes, over three decades only) says
    so in the colour bar's label. Returns the image.
    """
    from matplotlib.colors import LogNorm

    found = limits(values, kind, log=log)
    array = np.asarray(values)
    if kind == "signed":
        shown = np.real(array)
    elif kind == "phase":
        shown = phase_map(array)
    elif kind in ("magnitude", "sensitivity"):
        shown = np.abs(array)
    else:
        shown = array
    if found["norm"] == "log":
        shown = np.maximum(shown, found["vmin"])  # below the span: the floor colour
        scale = {"norm": LogNorm(found["vmin"], found["vmax"])}
        label = _log_label(label)
    else:
        scale = {"vmin": found["vmin"], "vmax": found["vmax"]}
    image = ax.imshow(
        shown,
        extent=extent,
        origin="lower",
        cmap=f"gfem_{kind}",
        interpolation="nearest",
        **scale,
    )
    ax.grid(visible=False)
    bar = ax.figure.colorbar(image, ax=ax, label=label)
    if kind == "phase":
        bar.set_ticks([-math.pi, -math.pi / 2, 0.0, math.pi / 2, math.pi])
        bar.set_ticklabels(["$-\\pi$", "$-\\pi/2$", "0", "$\\pi/2$", "$\\pi$"])
    _note(ax, "fields", {**found, "label": label}, image)
    return image


def quiver(ax, x, y, u, v, *, quantity, phase=None, colour="ink"):
    r"""Arrows of $\mathrm{Re}(F e^{i\phi})$ at a stated phase, on a regular grid.

    ``x`` and ``y`` are the grid's coordinates, ``u`` and ``v`` the two components
    ``[row, column]`` (rows along $y$), complex for a ``field`` or a
    ``displacement`` (``phase`` required), real for a ``power flow`` or a
    ``heat flux`` (no phase). The grid is subsampled to `ARROWS` along its longer
    side. ``colour`` is ``"ink"`` (over a map) or ``"magnitude"``. Returns the
    `matplotlib.quiver.Quiver`.
    """
    re_u, re_v = _glyph_vectors(quantity, phase, u, v)
    step = _step(len(x), len(y))
    sub = (slice(None, None, step), slice(None, None, step))
    xs, ys = np.meshgrid(np.asarray(x)[::step], np.asarray(y)[::step])
    us, vs = re_u[sub], re_v[sub]
    length = np.hypot(us, vs).max()
    if length == 0.0:
        msg = "nothing to draw: every arrow is zero"
        raise ValueError(msg)
    pitch = step * float(np.abs(np.diff(x)).mean())
    options = {
        "angles": "xy",
        "scale_units": "xy",
        "scale": length / (1.6 * pitch),
        "pivot": "mid",
        "width": 0.004,
    }
    if colour == "ink":
        arrows = ax.quiver(xs, ys, us, vs, color=_ink(), **options)
    elif colour == "magnitude":
        found = limits(np.hypot(us, vs), "magnitude")
        arrows = ax.quiver(
            xs,
            ys,
            us,
            vs,
            np.hypot(us, vs),
            cmap="gfem_magnitude",
            clim=(found["vmin"], found["vmax"]),
            **options,
        )
        _note(ax, "fields", {**found, "label": "|F|"}, arrows)
    else:
        msg = f"colour is 'ink' or 'magnitude', not {colour!r}"
        raise ValueError(msg)
    arrows._gfem_step = step  # noqa: SLF001  (harmonic reads it)
    _note(
        ax,
        "vectors",
        {
            "style": "quiver",
            "quantity": quantity,
            "phase": None if phase is None else float(phase),
            "colour": colour,
            "grid": [xs.shape[1], xs.shape[0]],
        },
    )
    return arrows


def streamlines(ax, x, y, u, v, *, quantity, colour="magnitude"):
    r"""Streamlines of a real flux: $\tfrac12\mathrm{Re}(E\times H^*)$ or heat flux.

    Only a time-averaged or steady flux has streamlines; a complex array raises.
    ``u`` and ``v`` are ``[row, column]``. ``colour="magnitude"`` colours them by
    $|S|$ on the magnitude ramp (a field of its own in the sidecar); ``"ink"``
    draws them in ink. Returns the `matplotlib.streamplot.StreamplotSet`.
    """
    if quantity not in FLUXES:
        msg = f"streamlines are for {FLUXES}, not {quantity!r}: use quiver"
        raise ValueError(msg)
    re_u, re_v = _glyph_vectors(quantity, None, u, v)
    options = {"density": 1.0, "linewidth": 1.1, "arrowsize": 0.9}
    mapped = None
    if colour == "ink":
        stream = ax.streamplot(x, y, re_u, re_v, color=_ink(), **options)
    elif colour == "magnitude":
        magnitude = np.hypot(re_u, re_v)
        found = limits(magnitude, "magnitude")
        stream = ax.streamplot(
            x,
            y,
            re_u,
            re_v,
            color=magnitude,
            cmap="gfem_magnitude",
            norm=_norm(found),
            **options,
        )
        mapped = (found, stream.lines)
    else:
        msg = f"colour is 'ink' or 'magnitude', not {colour!r}"
        raise ValueError(msg)
    # The arrow heads take the line's colour at their place, which is a colour
    # of no table: ink them.
    stream.arrows.set_color(_ink())
    if mapped is not None:
        _note(ax, "fields", {**mapped[0], "label": "|S|"}, mapped[1])
    _note(
        ax,
        "vectors",
        {
            "style": "streamlines",
            "quantity": quantity,
            "phase": None,
            "colour": colour,
            "grid": [len(x), len(y)],
        },
    )
    return stream


def _norm(found):
    from matplotlib.colors import Normalize

    return Normalize(found["vmin"], found["vmax"])


def harmonic(target, values=None, *, warp=None):
    r"""The ``update(phase)`` that sets $\mathrm{Re}(F e^{i\phi})$ on ``target``.

    ``target`` is an ``AxesImage`` (``values`` the complex map), a ``Quiver``
    (``values`` the complex ``(u, v)`` on the grid it was drawn from) or a PyVista
    mesh (``values`` the complex scalars of its active array, one per point).
    ``warp=(points, u, scale)`` instead moves a mesh's points to
    ``points + scale * Re(u e^{i phi})``. The convention is $e^{+i\omega t}$:
    phase $\phi = \omega t$.
    """
    if warp is not None:
        points, displacement, scale = warp
        points = np.asarray(points, float)

        def update_warp(phase):
            moved = points + scale * np.real(displacement * np.exp(1j * phase))
            target.points = moved.astype(np.float32)

        return update_warp
    if hasattr(target, "set_UVC"):
        step = target._gfem_step  # noqa: SLF001
        u, v = (np.asarray(a)[::step, ::step] for a in values)

        def update_quiver(phase):
            turn = np.exp(1j * phase)
            re_u, re_v = np.real(u * turn), np.real(v * turn)
            if target.get_array() is None:
                target.set_UVC(re_u, re_v)
            else:
                target.set_UVC(re_u, re_v, np.hypot(re_u, re_v))

        return update_quiver
    if hasattr(target, "set_data"):
        array = np.asarray(values)

        def update_image(phase):
            target.set_data(np.real(array * np.exp(1j * phase)))

        return update_image
    array = np.asarray(values)
    name = target.active_scalars_name

    def update_mesh(phase):
        target[name] = np.real(array * np.exp(1j * phase)).astype(np.float32)

    return update_mesh


# --- 3D helpers (PyVista) -------------------------------------------------------------


def _scalars(values, kind):
    """The real, float32 scalars of a 3D field, from its kind."""
    if kind == "phase":
        msg = "a phase map is drawn in 2D with field_map"
        raise ValueError(msg)
    array = np.asarray(values)
    real = np.real(array) if kind in ("signed", "temperature") else np.abs(array)
    return real.astype(np.float32)


def plane(plotter, origin, axes, values, kind, *, label=None):
    r"""A flat cut coloured by ``values``, a sampled grid with rows along ``axes[1]``.

    The plane is ``origin + s axes[0] + t axes[1]`` for $s, t \in [0, 1]$, sampled
    where `grid` puts them: ``values[row, column]`` has ``len(t)`` rows. At most
    `PLANE_MAX` samples a side, so that its scene stays small. ``label`` adds a
    scalar bar, kept in the scene (the still drops it). Returns the mesh.
    """
    import pyvista as pv

    values = np.asarray(values)
    rows, columns = values.shape
    if max(rows, columns) > PLANE_MAX:
        msg = f"a plane of {columns} x {rows} samples; at most {PLANE_MAX} a side"
        raise ValueError(msg)
    found = limits(values, kind)
    s = np.linspace(0.0, 1.0, columns)[None, :, None]
    t = np.linspace(0.0, 1.0, rows)[:, None, None]
    points = (
        np.asarray(origin, float)
        + s * np.asarray(axes[0], float)
        + t * np.asarray(axes[1], float)
    )
    mesh = pv.StructuredGrid()
    mesh.points = points.reshape(-1, 3).astype(np.float32)
    mesh.dimensions = (columns, rows, 1)
    name = label or kind
    # The scalars ride on the structured grid: the surface filter may renumber
    # its points, so a per-point array set afterwards would land on the wrong ones.
    mesh[name] = _scalars(values, kind).ravel()
    surface = mesh.extract_surface(algorithm="dataset_surface")
    surface.points = surface.points.astype(np.float32)
    actor = plotter.add_mesh(
        surface,
        scalars=name,
        cmap=_figures().ramp(f"gfem_{kind}"),
        clim=(found["vmin"], found["vmax"]),
        show_scalar_bar=label is not None,
        scalar_bar_args={"title": label} if label else None,
    )
    _note(plotter, "fields", {**found, "label": label}, actor)
    return surface


def surface(plotter, points, cells, values=None, kind=None, *, opacity=1.0):
    """A triangulated surface: a grey body, or coloured by per-point ``values``.

    ``points`` is ``(n, 3)``, ``cells`` ``(m, 3)`` (`boundary` gives both). Points
    go to float32 and the connectivity to int32. Returns the mesh.
    """
    import pyvista as pv

    cells = np.asarray(cells, np.int32)
    mesh = pv.PolyData(
        np.asarray(points, np.float32),
        np.column_stack([np.full(len(cells), 3, np.int32), cells]).ravel(),
    )
    if values is None:
        plotter.add_mesh(mesh, color="#c4c4c4", opacity=opacity)
        return mesh
    found = limits(values, kind)
    mesh[kind] = _scalars(values, kind)
    actor = plotter.add_mesh(
        mesh,
        scalars=kind,
        cmap=_figures().ramp(f"gfem_{kind}"),
        clim=(found["vmin"], found["vmax"]),
        show_scalar_bar=False,
        opacity=opacity,
    )
    _note(plotter, "fields", {**found, "label": None}, actor)
    return mesh


def cones(plotter, points, vectors, *, quantity, phase=None, size=None):
    r"""Cone glyphs of $\mathrm{Re}(F e^{i\phi})$ at the ``points`` of a coarse grid.

    ``vectors`` is ``(n, 3)``, complex for a ``field`` or ``displacement`` (``phase``
    required), real for a flux. Ink, so that the field's colour stays the only
    colour of the render. ``size`` is the cone length (default a fifth of the
    points' extent over the cube root of their number).
    """
    import pyvista as pv

    (arrows,) = _glyph_vectors(quantity, phase, vectors)
    points = np.asarray(points, np.float32)
    cloud = pv.PolyData(points)
    cloud["F"] = arrows.astype(np.float32)
    span = float(np.ptp(points, axis=0).max())
    size = size or 0.8 * span / max(len(points) ** (1 / 3), 1.0)
    glyphs = cloud.glyph(
        orient="F", scale=False, factor=size, geom=pv.Cone(resolution=8)
    )
    glyphs.points = glyphs.points.astype(np.float32)
    plotter.add_mesh(glyphs, color=_ink())
    _note(
        plotter,
        "vectors",
        {
            "style": "cones",
            "quantity": quantity,
            "phase": None if phase is None else float(phase),
            "colour": "ink",
            "grid": [len(points)],
        },
    )
    return glyphs


def tubes(plotter, grid, vectors, seeds, *, quantity, radius=None, max_length=None):
    """Streamlines of a real flux as thin tubes, in ink.

    ``grid`` is a PyVista dataset holding the flux as the point array ``vectors``
    (its name). Only a time-averaged or steady flux (power flow, heat flux) has
    streamlines: a lit tube of a complex field would draw a path no particle
    follows. Six sides: vtk.js draws a line one pixel wide. Returns the tubes.
    """
    import pyvista as pv

    if quantity not in FLUXES:
        msg = f"tubes are for {FLUXES}, not {quantity!r}: use cones"
        raise ValueError(msg)
    if np.iscomplexobj(grid[vectors]):
        msg = "tubes follow a real flux, not a complex array"
        raise ValueError(msg)
    span = float(np.ptp(np.reshape(grid.bounds, (3, 2)), axis=1).max())
    lines = grid.streamlines_from_source(
        pv.PolyData(np.asarray(seeds, float)),
        vectors=vectors,
        max_length=max_length or 4.0 * span,
    )
    solid = lines.tube(radius=radius or 0.004 * span, n_sides=6)
    solid.points = solid.points.astype(np.float32)
    plotter.add_mesh(solid, color=_ink())
    _note(
        plotter,
        "vectors",
        {
            "style": "tubes",
            "quantity": quantity,
            "phase": None,
            "colour": "ink",
            "grid": [len(np.atleast_2d(seeds))],
        },
    )
    return solid


def warp(mesh, u, scale=None, *, phase=0.0):
    r"""A copy of ``mesh`` displaced by $\mathrm{Re}(u e^{i\phi})$, times ``scale``.

    ``u`` is the displacement, ``(n, 3)``, per point. By default the largest
    displacement is `WARP_SPAN` of the mesh's span, so that every warped view
    shows the shape and not a distorted body. Returns the new mesh.
    """
    u = np.asarray(u)
    moved = np.real(u * np.exp(1j * phase))
    span = float(np.ptp(np.asarray(mesh.points, float), axis=0).max())
    if scale is None:
        scale = WARP_SPAN * span / np.abs(u).max()
    out = mesh.copy()
    out.points = (np.asarray(mesh.points, float) + scale * moved).astype(np.float32)
    out._gfem_warp = {  # noqa: SLF001  (save reads it off the plotter's actors)
        "style": "warp",
        "quantity": "displacement",
        "phase": float(phase),
        "colour": "ink",
        "grid": [len(out.points)],
    }
    return out


# --- reading a figure -------------------------------------------------------------


def _hex(colour):
    from matplotlib import colors as mcolors

    if not mcolors.is_color_like(colour):
        return None
    rgba = mcolors.to_rgba(colour)
    return None if rgba[3] == 0 else mcolors.to_hex(rgba)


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


def _mapped_artists(fig):
    """The colour-mapped artists of a figure, its colour bars aside."""
    found = []
    for artist in fig.findobj(lambda a: a.get_visible()):
        array = getattr(artist, "get_array", lambda: None)()
        if (
            hasattr(artist, "get_cmap")
            and array is not None
            and array.ndim != 3
            and getattr(artist.axes, "_colorbar", None) is None
        ):
            found.append(artist)
    return found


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
    """The ``fields`` and ``vectors`` of what the helpers and `gfem.plot` drew.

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
            if getattr(mapper, "_active_scalars_algo", None) is not None:
                # A new object: the render keeps the buffers it built from the float32
                # copy unless its input is newer, and Modified() does not say so.
                mapper.dataset = pv.wrap(given).copy(deep=True)
            mapper._input_dataset = held  # noqa: SLF001
            mapper.lookup_table, mapper.scalar_range = table, span
            mapper.update()


def _export_scenes(plotter, name, directory, kind):
    """Write ``<name>-{light,dark}.vtksz``: the plotter as the script built it.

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
    """The ``save`` callable of a figure script, for one recipe.

    ``save(fig, suffix="", dimensionless=(), alt=None, frames=None)`` writes a
    matplotlib figure, ``save(plotter, suffix, kind=..., alt=..., frames=None,
    scene=True)`` a PyVista render. The figure is named after the recipe, with
    ``-suffix`` when there is one. ``frames`` is an ``update(phase)`` callback
    (`harmonic`) or, for a plot, the ``FuncAnimation`` of ``gfem.plot.loop`` (saved
    through a matplotlib writer, its own frame count): the figure is then a loop,
    its image the poster. A render with
    no loop also gets a scene unless ``scene=False``. The sidecar of each figure is
    kept in ``records``. ``stand_in``, the script's ``STAND_IN`` text, is recorded in
    every sidecar and captions the figure on the page; so are ``sources``, the hashes
    of what drew the figures (tools/recipe_figures.py), the same in each sidecar of a
    recipe.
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
            found = [nodes.raw("", markup, format="html")]
            if not self.content:
                return found
            # The code that draws the figure, folded under the figure.
            body = nodes.container()
            self.state.nested_parse(self.content, self.content_offset, body)
            return [
                *found,
                nodes.raw("", PLOT_IT_OPEN, format="html"),
                *body.children,
                nodes.raw("", PLOT_IT_CLOSE, format="html"),
            ]

    app.add_directive("recipe-figure", RecipeFigure)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
