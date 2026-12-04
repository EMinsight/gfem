"""3D scenes of a `gfem.Field` on a pyvista plotter: surfaces, cut planes, arrows."""

from __future__ import annotations

import dataclasses
import importlib
import math
import weakref
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

import gfem
from gfem import _probe
from gfem._field import Field, FieldMap
from gfem.plot._colormaps import ramp_name
from gfem.plot._draw import (
    ARROW_LENGTH,
    ARROWS,
    _check_kind,
    _infer_kind,
    _label_of,
    _log_label,
    _shown,
    _turn,
)
from gfem.plot._rules import BAD, SCENE_THEMES, limits

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pyvista

__all__ = ["arrows3d", "field3d", "theme"]


@dataclasses.dataclass
class Scene:
    """What `gfem.plot.loop` needs of an actor of `field3d` or `arrows3d`."""

    plotter: weakref.ref[Any]
    # The dataset the actor's mapper reads (``actor.mapper.dataset``, which is not
    # the mesh given to ``add_mesh`` when ``copy_mesh=True``). The mapper holds its
    # input weakly, and the plotter only keeps the last mesh it was given, so this
    # reference keeps it alive, and the loop writes the frames into it.
    dataset: Any
    phase: float
    # False for a scene that does not oscillate (a real field, a magnitude...).
    animates: bool
    refusal: str  # the loop's message when it does not animate
    # Only an arrows3d actor: the glyphs are rebuilt at each phase from these.
    cloud: Any = None
    vectors: Any = None
    factor: float = 0.0
    geom: Any = None


# Actor -> Scene. Kept here, not as an attribute of the pyvista objects.
SCENES: weakref.WeakKeyDictionary[Any, Scene] = weakref.WeakKeyDictionary()

AXES = "xyz"
COMPONENTS = ("x", "y", "z", "magnitude")
# Faces of a tetrahedron, as indices of its four vertices.
TET_FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
# Points of the sub-element samples closer than this fraction of the mesh's
# bounding-box diagonal are one vertex. Sample points of a shared vertex differ by
# round-off only (a few 1e-16 of the coordinate), while two distinct vertices of a
# usable mesh are further apart than 1e-9 of the diagonal.
MERGE = 1e-9


def _pyvista() -> Any:
    """The ``pyvista`` module, or the ImportError that names the extra."""
    try:
        return importlib.import_module("pyvista")
    except ImportError:
        msg = 'gfem.plot 3D scenes need pyvista: pip install "gfem[plot]".'
        raise ImportError(msg) from None


def theme(name: Literal["light", "dark"]) -> pyvista.plotting.themes.DocumentTheme:
    """A new pyvista theme with gfem's ground and ink, light or dark.

    The background is the site's ground and the font colour its ink. Pass it to
    a plotter, ``pyvista.Plotter(theme=gfem.plot.theme("dark"))``: the scene
    functions follow the plotter's ink and pick the light or dark colormaps from
    it. Nothing global is set (not ``pyvista.global_theme``).

    Args:
        name: ``"light"`` (background ``#f2f2f2``, ink ``#262626``) or ``"dark"``
            (background ``#1b1b1b``, ink ``#ececea``).

    Returns:
        A new `pyvista.plotting.themes.DocumentTheme` on each call.

    Raises:
        ValueError: ``name`` is neither ``"light"`` nor ``"dark"``.
        ImportError: pyvista is not installed (``pip install "gfem[plot]"``).
    """
    if name not in SCENE_THEMES:
        msg = f"theme is 'light' or 'dark', got {name!r}"
        raise ValueError(msg)
    pv = _pyvista()
    scene = pv.plotting.themes.DocumentTheme()
    scene.background = SCENE_THEMES[name]["background"]
    scene.font.color = SCENE_THEMES[name]["ink"]
    return scene


@dataclasses.dataclass
class _Plan:
    """What the argument checks decided, before any pyvista object exists."""

    axis: str | None  # the cut plane's axis, None for the whole surface
    value: float
    regions: list[str]
    vector: bool
    component: str | None
    quantity: str  # of the drawn scalar ("Ey", "|E|", ...)
    is_complex: bool  # of the drawn scalar
    kind: str


def _need_field(field: Any, name: str) -> Field:
    if isinstance(field, Field):
        return field
    head = f"gfem.plot.{name} draws"
    if isinstance(field, gfem.FieldSample):
        msg = (
            f"{head} a gfem.Field on its mesh; draw a FieldSample with gfem.plot.field"
        )
    elif isinstance(field, FieldMap):
        msg = f"{head} one gfem.Field; pick one from the FieldMap: fields[label]"
    elif isinstance(field, (gfem.PortModeResult, gfem.PortModeField)):
        msg = (
            f"{head} a field on the model's mesh; sample a port mode with "
            "gfem.sample and draw it with gfem.plot.field"
        )
    else:
        msg = f"{head} a gfem.Field, not {type(field).__name__}"
    raise TypeError(msg)


def _plane(field: Field, name: str, x: Any, y: Any, z: Any) -> tuple[str | None, float]:
    given = {a: v for a, v in zip(AXES, (x, y, z), strict=True) if v is not None}
    if len(given) > 1:
        msg = "give at most one of x=, y=, z=: a cut is one axis-aligned plane"
        raise ValueError(msg)
    if any(np.ndim(v) != 0 for v in given.values()):
        msg = (
            "a cut plane is one coordinate in m; to read a grid of points use "
            "gfem.sample"
        )
        raise ValueError(msg)
    if field.mesh.dim == 2:
        if given:
            msg = "a 2D mesh is drawn whole in its plane; drop x=, y=, z="
            raise ValueError(msg)
        return ("z", 0.0) if name == "arrows3d" else (None, 0.0)
    if not given:
        if name == "arrows3d":
            msg = "gfem.plot.arrows3d draws on a plane; give one of x=, y=, z="
            raise ValueError(msg)
        return None, 0.0
    ((axis, value),) = given.items()
    return axis, float(value)


def _regions(field: Field, regions: str | Sequence[str] | None) -> list[str]:
    if regions is None:
        return list(field.support)
    names = [regions] if isinstance(regions, str) else list(regions)
    if not names:
        msg = "regions is empty; None draws the whole support"
        raise ValueError(msg)
    for name in names:
        field.mesh.region(name)  # RegionNotFoundError for an unknown name
        if name not in field.support:
            msg = (
                f"the field is not defined on {name!r}; its support is {field.support}"
            )
            raise ValueError(msg)
    return names


def _check(
    field: Any,
    name: str,
    *,
    x: Any,
    y: Any,
    z: Any,
    regions: Any,
    component: str | None = None,
    kind: str | None = None,
    phase: float = 0.0,
) -> tuple[Field, _Plan]:
    """Every check that needs no pyvista and no data, in the documented order."""
    field = _need_field(field, name)
    field._refuse_export()  # noqa: SLF001
    axis, value = _plane(field, name, x, y, z)
    vector = _probe.COMPONENTS[field.space] == 3
    if name == "arrows3d":
        if not vector:
            msg = "gfem.plot.arrows3d draws a vector field"
            raise ValueError(msg)
    elif component is not None and component not in COMPONENTS:
        msg = f"component must be 'x', 'y', 'z', 'magnitude' or None, got {component!r}"
        raise ValueError(msg)
    elif component is not None and not vector:
        msg = f"{field.quantity} is a scalar field; drop component="
        raise ValueError(msg)
    elif component is None and vector:
        msg = (
            "gfem.plot.field3d draws a scalar; pick component='x', 'y', 'z' or "
            "'magnitude', or draw the vectors with gfem.plot.arrows3d"
        )
        raise ValueError(msg)
    names = _regions(field, regions)
    quantity = field.quantity
    is_complex = bool(field.is_complex)
    if component == "magnitude":
        quantity, is_complex = f"|{quantity}|", False
    elif component is not None:
        quantity += component
    if name == "arrows3d":
        drawn = "signed"
        _check_kind(drawn, drawn, is_complex, phase)
    else:
        drawn = _check_kind(
            kind, _infer_kind(is_complex, quantity, field.unit), is_complex, phase
        )
    return field, _Plan(
        axis, value, names, vector, component, quantity, is_complex, drawn
    )


def _scalar(field: Field, grid: Any, component: str | None) -> np.ndarray:
    """The drawn scalar at the sample points: one component or the magnitude."""
    point = grid.point_data
    if field.is_complex:
        values = np.asarray(point[f"{field.quantity}_real"]) + 1j * np.asarray(
            point[f"{field.quantity}_imag"]
        )
    else:
        values = np.asarray(point[field.quantity])
    if component == "magnitude":
        return (
            np.sqrt(np.sum(np.abs(values) ** 2, axis=-1))
            if values.ndim == 2
            else np.abs(values)
        )
    if component is not None:
        return values[:, AXES.index(component)]
    return values


def _selection(grid: Any, field: Field, plan: _Plan, values: np.ndarray) -> Any:
    """The cells of the chosen regions, with the scalar as real and imaginary arrays."""
    tags = [field.mesh.region(name).tag for name in plan.regions]
    region = np.asarray(grid.cell_data["region"])
    keep = np.isin(region, tags)
    grid.clear_data()
    grid.point_data["values_real"] = np.ascontiguousarray(values.real, float)
    if np.iscomplexobj(values):
        grid.point_data["values_imag"] = np.ascontiguousarray(values.imag, float)
    grid.cell_data["region"] = region
    return grid if keep.all() else grid.extract_cells(np.flatnonzero(keep))


def _merge_labels(points: np.ndarray, tol: float) -> np.ndarray:
    """One label per point: points closer than ``tol`` share a label.

    The points are snapped to a grid of cell ``tol``, and the points of one cell
    are one vertex (`numpy.unique`). Two copies of a vertex that differ by
    round-off can fall in neighbouring cells; the cells' first points are then
    within ``tol`` of one another, and a KD-tree over those few representatives
    joins them (connected components). The cost grows as the samples times a
    logarithm, the pair search running over the distinct vertices only.
    """
    cells = np.floor(points / tol).astype(np.int64)
    _, first, inverse = np.unique(cells, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    reps = points[first]
    pairs = KDTree(reps).query_pairs(tol, output_type="ndarray")
    n = len(reps)
    graph = coo_matrix(
        (np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])), shape=(n, n)
    )
    return connected_components(graph, directed=False)[1][inverse]


def _outer_faces(
    points: np.ndarray, tets: np.ndarray, diagonal: float
) -> tuple[np.ndarray, np.ndarray]:
    """The faces of ``tets`` that no other tetrahedron has, and their tetrahedra.

    Faces are compared through the merged vertices of `_merge_labels` at the
    distance ``MERGE * diagonal``.
    """
    labels = _merge_labels(points, MERGE * diagonal)
    every = tets[:, TET_FACES].reshape(-1, 3)
    key = np.sort(labels[every], axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    outer = counts[inverse.reshape(-1)] == 1
    return every[outer], np.repeat(np.arange(len(tets)), 4)[outer]


def _skin(pv: Any, sub: Any) -> Any:
    """The outer surface of the sample cells, each face keeping its own cell's values.

    The samples of neighbouring tetrahedra do not share points (a field may jump),
    so a face is on the surface when no other tetrahedron has the same vertices up
    to the merge tolerance. Triangle cells of a 2D mesh are their own surface.
    """
    points = np.asarray(sub.points)
    if sub.n_cells and pv.CellType.TRIANGLE in sub.cells_dict:
        faces = np.asarray(sub.cells_dict[pv.CellType.TRIANGLE])
        owner = np.arange(len(faces))
    else:
        tets = np.asarray(sub.cells_dict[pv.CellType.TETRA])
        diagonal = float(np.linalg.norm(np.ptp(points, axis=0)))
        faces, owner = _outer_faces(points, tets, diagonal)
    used = np.unique(faces)
    skin = pv.PolyData.from_regular_faces(points[used], np.searchsorted(used, faces))
    for name in sub.point_data:
        skin.point_data[name] = np.asarray(sub.point_data[name])[used]
    skin.cell_data["region"] = np.asarray(sub.cell_data["region"])[owner]
    return skin


def _cut(sub: Any, plan: _Plan) -> Any:
    origin = [0.0, 0.0, 0.0]
    assert plan.axis is not None  # noqa: S101
    origin[AXES.index(plan.axis)] = plan.value
    plane = sub.slice(normal=plan.axis, origin=origin)
    if plane.n_points == 0:
        msg = (
            f"nothing to draw: the plane {plan.axis}={plan.value:g} m does not "
            f"cross {plan.regions}"
        )
        raise ValueError(msg)
    return plane


def field3d(
    field: gfem.Field,
    *,
    plotter: pyvista.Plotter,
    regions: str | Sequence[str] | None = None,
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    component: Literal["x", "y", "z", "magnitude"] | None = None,
    kind: Literal["signed", "magnitude", "phase", "temperature", "sensitivity"]
    | None = None,
    log: bool = False,
    phase: float = 0.0,
    colorbar: bool = True,
    **kwargs: Any,
) -> pyvista.Actor:
    r"""Draw a `gfem.Field` on a pyvista plotter: its outer surface or a cut plane.

    With none of ``x``, ``y``, ``z`` the actor is the outer boundary surface of
    the union of ``regions``, opaque (give ``opacity=`` for translucency). With
    exactly one, it is the cut plane through those regions, sliced from the
    field's sub-element samples so that jumps across elements stay visible. A 2D
    mesh is drawn whole in its plane at :math:`z = 0` and takes no cut.

    The quantity kind is inferred as for `gfem.plot.field`: complex values are
    ``"signed"``, drawn as :math:`\mathrm{Re}(F e^{i\phi})` with limits
    :math:`\pm\max|F|`
    (the modulus, so that a still and a loop share one scale); a quantity
    starting with ``"|"`` is a ``"magnitude"``, from 0 to :math:`\max|F|`; a real
    quantity in kelvin is a ``"temperature"``, over its range; any other real
    value is ``"signed"``. The limits are taken over the drawn points only (of
    this actor: actors that share a scalar-bar title share one bar, and pyvista
    widens the colour range of that bar to cover them all). Colours
    come from the ``gfem_<kind>`` ramps, their ``_dark`` siblings when the ink of
    the plotter's theme is light (see `gfem.plot.theme`). Where a phase is
    masked, the points take the ramp's bad colour.

    A perfectly matched layer (`gfem.PML`) is drawn like any region, with its
    stretched field, which is not physical: leave its regions out of ``regions``.

    Nothing global is touched: not ``pyvista.global_theme``, ``rcParams`` nor the
    plotter's camera, background or theme. The actor and its scalar bar are the
    only additions to ``plotter``.

    Args:
        field: A `gfem.Field` of a 3D or 2D mesh.
        plotter: The `pyvista.Plotter` to draw on (required: pyvista has no
            current plotter).
        regions: A volume region name or a sequence of them; ``None`` is the
            field's support.
        x: The cut plane :math:`x =` const, in m.
        y: The cut plane :math:`y =` const, in m.
        z: The cut plane :math:`z =` const, in m.
        component: ``"x"``, ``"y"``, ``"z"`` or ``"magnitude"`` of a vector
            field; required for one, refused for a scalar field.
        kind: The quantity kind, ``None`` to infer it.
        log: A logarithmic scale for a magnitude or sensitivity, from three
            decades below the maximum; refused when the data do not span them.
        phase: The instant :math:`\phi = \omega t` (rad, under
            :math:`e^{+i\omega t}`) of a
            signed complex field.
        colorbar: Add a scalar bar titled with the quantity and unit.
        **kwargs: Passed to the one ``plotter.add_mesh`` call, overriding gfem's
            defaults (``cmap``, ``clim``, ``opacity``, ``show_edges``,
            ``scalar_bar_args``...); a ``scalar_bar_args`` is merged into the
            title.

    Returns:
        The `pyvista.Actor`.

    Raises:
        TypeError: ``field`` is not a `gfem.Field`, or holds JAX tracers.
        gfem.DistributedUnsupportedError: ``field`` is a piece across ranks.
        gfem.RegionNotFoundError: A name of ``regions`` is not in the mesh.
        ValueError: A vector with no ``component`` (or a scalar with one), more
            than one cut coordinate or an array, a cut of a 2D mesh, a region
            outside the support, an unknown or unsuitable ``kind``, a ``phase``
            the field or kind cannot take, a plane that misses the regions,
            nothing to draw, or a ``log`` scale the data do not span.
        ImportError: pyvista is not installed (``pip install "gfem[plot]"``).
    """
    field, plan = _check(
        field,
        "field3d",
        x=x,
        y=y,
        z=z,
        regions=regions,
        component=component,
        kind=kind,
        phase=phase,
    )
    pv = _pyvista()
    grid = field.to_pyvista()
    sub = _selection(grid, field, plan, _scalar(field, grid, component))
    drawn = _skin(pv, sub) if plan.axis is None else _cut(sub, plan)
    values = np.asarray(drawn.point_data["values_real"])
    if "values_imag" in drawn.point_data:
        values = values + 1j * np.asarray(drawn.point_data["values_imag"])
    found = limits(values, plan.kind, log=log)
    shown = _shown(values, plan.kind, phase)
    if found["norm"] == "log":
        shown = np.maximum(shown, found["vmin"])  # below the span: the floor colour
    drawn.point_data["shown"] = np.ma.filled(np.ma.asarray(shown, float), np.nan)
    label = _label_of(plan.quantity, field.unit, plan.is_complex, plan.kind)
    if found["norm"] == "log":
        label = _log_label(label)
    ink = plotter.theme.font.color
    ramp = ramp_name(plan.kind, ink=ink.float_rgb)
    options: dict[str, Any] = {
        "scalars": "shown",
        "cmap": ramp,
        "clim": (found["vmin"], found["vmax"]),
        "log_scale": found["norm"] == "log",
        "show_scalar_bar": colorbar,
    }
    if ramp in BAD:
        options["nan_color"] = BAD[ramp]
    bar = {"title": label, **kwargs.pop("scalar_bar_args", {})}
    merged: dict[str, Any] = {**options, "scalar_bar_args": bar, **kwargs}
    actor = plotter.add_mesh(drawn, **merged)
    animates = bool(field.is_complex) and plan.kind == "signed"
    if not field.is_complex:
        refusal = "a real field does not oscillate; loop a complex field"
    else:
        refusal = (
            f"a {plan.kind} scene does not oscillate; draw a component of the "
            "complex field with kind='signed' to loop it"
        )
    SCENES[actor] = Scene(
        weakref.ref(plotter), actor.mapper.dataset, phase, animates, refusal
    )
    return actor


def arrows3d(
    field: gfem.Field,
    *,
    plotter: pyvista.Plotter,
    regions: str | Sequence[str] | None = None,
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    phase: float = 0.0,
    **kwargs: Any,
) -> pyvista.Actor:
    r"""Draw the vectors of a `gfem.Field` as arrows on a cut plane.

    The plane is one of ``x``, ``y``, ``z`` on a 3D mesh, and the mesh's own
    plane on a 2D one (give none). The arrows sit on a regular grid of the
    chosen regions' extent on the plane, 24 along its longer side and the same
    pitch along the other, at the exact values `gfem.sample` reads; points
    outside the regions or where the field is undefined are dropped. Each arrow
    is the full vector :math:`\mathrm{Re}(\mathbf{F} e^{i\phi})` (all three
    components, the real vector for a real field), centred on its point. The
    scale is fixed over a period: the longest possible arrow,
    :math:`\max\sqrt{|F_x|^2 + |F_y|^2 + |F_z|^2}` over the grid, spans 1.6 pitches, so
    no frame of a loop overshoots. Arrows are drawn in the plotter's ink.

    Args:
        field: A vector `gfem.Field`.
        plotter: The `pyvista.Plotter` to draw on.
        regions: A volume region name or a sequence of them; ``None`` is the
            field's support.
        x: The plane :math:`x =` const, in m.
        y: The plane :math:`y =` const, in m.
        z: The plane :math:`z =` const, in m.
        phase: The instant :math:`\phi = \omega t` (rad) of a complex field.
        **kwargs: Passed to ``plotter.add_mesh`` of the glyphs, overriding
            gfem's defaults (``color``...).

    Returns:
        The `pyvista.Actor` of the arrows.

    Raises:
        TypeError: ``field`` is not a `gfem.Field`, or holds JAX tracers.
        gfem.DistributedUnsupportedError: ``field`` is a piece across ranks.
        gfem.RegionNotFoundError: A name of ``regions`` is not in the mesh.
        ValueError: A scalar field, no plane on a 3D mesh, more than one
            coordinate or an array, a plane on a 2D mesh, a region outside the
            support, ``phase`` on a real field, a plane that misses the regions,
            nothing to draw.
        ImportError: pyvista is not installed (``pip install "gfem[plot]"``).
    """
    field, plan = _check(field, "arrows3d", x=x, y=y, z=z, regions=regions, phase=phase)
    pv = _pyvista()
    grid = field.to_pyvista()
    sub = _selection(grid, field, plan, np.zeros(grid.n_points))
    region = _cut(sub, plan) if field.mesh.dim == 3 else sub
    in_plane = [a for a in AXES if a != plan.axis]
    lows = [region.bounds[2 * AXES.index(a)] for a in in_plane]
    highs = [region.bounds[2 * AXES.index(a) + 1] for a in in_plane]
    longest_side = max(h - lo for lo, h in zip(lows, highs, strict=True))
    if longest_side <= 0.0:
        msg = f"nothing to draw: the regions have no extent on the plane {plan.axis}"
        raise ValueError(msg)
    pitch = longest_side / ARROWS
    # Cell-centred bins of one pitch; the guard keeps a side that is a whole number
    # of pitches up to round-off from gaining a bin.
    counts = [
        max(2, math.ceil((h - lo) / pitch - 1e-9))
        for lo, h in zip(lows, highs, strict=True)
    ]
    centres = [
        lo + (np.arange(n) + 0.5) * pitch for lo, n in zip(lows, counts, strict=True)
    ]
    coords: dict[str, Any] = dict(zip(in_plane, centres, strict=True))
    if field.mesh.dim == 3:
        coords[plan.axis or "z"] = plan.value
    sampled = gfem.sample(field, x=coords["x"], y=coords["y"], z=coords.get("z"))
    u_axis, v_axis = sampled.dims[1], sampled.dims[0]
    uu, vv = np.meshgrid(coords[u_axis], coords[v_axis])
    points = np.zeros((uu.size, 3))
    points[:, AXES.index(u_axis)] = uu.reshape(-1)
    points[:, AXES.index(v_axis)] = vv.reshape(-1)
    if field.mesh.dim == 3:
        points[:, AXES.index(plan.axis or "z")] = plan.value
    vectors = np.asarray(sampled.values).reshape(-1, 3)
    keep = np.isfinite(vectors).all(axis=1)
    if set(plan.regions) != set(field.support):
        keep &= np.asarray(sub.find_containing_cell(points)) >= 0
    if not keep.any():
        msg = "nothing to draw: no point of the plane lies where the field is defined"
        raise ValueError(msg)
    points, vectors = points[keep], vectors[keep]
    reach = float(np.max(np.sqrt(np.sum(np.abs(vectors) ** 2, axis=1))))
    if reach == 0.0:
        msg = "nothing to draw: every arrow is zero"
        raise ValueError(msg)
    cloud = pv.PolyData(points)
    factor = ARROW_LENGTH * pitch / reach
    geom = pv.Arrow(start=(-0.5, 0.0, 0.0), direction=(1.0, 0.0, 0.0), scale=1.0)
    glyphs = glyphs_at(cloud, vectors, phase, factor, geom)
    options: dict[str, Any] = {"color": plotter.theme.font.color.hex_rgb}
    merged: dict[str, Any] = {**options, **kwargs}
    actor = plotter.add_mesh(glyphs, **merged)
    SCENES[actor] = Scene(
        weakref.ref(plotter),
        actor.mapper.dataset,
        phase,
        field.is_complex,
        "a real field does not oscillate; loop a complex field",
        cloud,
        vectors,
        factor,
        geom,
    )
    return actor


def glyphs_at(
    cloud: pyvista.PolyData,
    vectors: np.ndarray,
    phase: float,
    factor: float,
    geom: pyvista.PolyData,
) -> pyvista.PolyData:
    r"""The arrows of $\mathrm{Re}(\mathbf{F} e^{i\phi})$ at the points of ``cloud``.

    ``factor`` is the fixed length scale, so that every phase of a loop shares
    one scale.
    """
    cloud.point_data["vectors"] = _turn(vectors, phase)
    return cloud.glyph(orient="vectors", scale="vectors", factor=factor, geom=geom)
