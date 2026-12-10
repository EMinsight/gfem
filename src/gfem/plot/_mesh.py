"""A `gfem.Field` or `gfem.RecoveredField` of a 2D mesh drawn on its mesh."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

import gfem
from gfem import _probe
from gfem._checks import is_traced
from gfem._field import Field
from gfem.plot._colormaps import ramp_name
from gfem.plot._draw import (
    LENGTH_SCALES,
    PI_LABELS,
    PI_TICKS,
    REGISTRY,
    Drawn,
    _axes,
    _check_kind,
    _infer_kind,
    _label_of,
    _log_label,
    _scale_options,
    _scaled_axis,
    _shown,
    _turn,
)
from gfem.plot._rules import limits
from gfem.plot._scene import _regions

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.collections import TriMesh

AXES = ("x", "y", "z")


def _subdivisions(subdivisions: Any, order: int) -> int:
    if subdivisions is None:
        # two segments per polynomial degree (a curved element is already at
        # least two: order 1 gives 2)
        return 2 * max(order, 1)
    if (
        isinstance(subdivisions, (bool, np.bool_))
        or not isinstance(subdivisions, (int, np.integer))
        or subdivisions < 1
    ):
        msg = f"subdivisions must be an int >= 1, got {subdivisions!r}"
        raise ValueError(msg)
    return int(subdivisions)


def _values(source: Field, data: dict[str, np.ndarray]) -> np.ndarray:
    q = source.quantity
    if source.is_complex:
        return np.asarray(data[f"{q}_real"]) + 1j * np.asarray(data[f"{q}_imag"])
    return np.asarray(data[q])


def _pick(values: np.ndarray, component: str | None) -> np.ndarray:
    """The drawn scalar of vector values: one in-plane component or the magnitude."""
    if component is None:
        return values
    if component == "magnitude":
        return np.sqrt(np.sum(np.abs(values) ** 2, axis=-1))
    return values[:, AXES.index(component)]


def _check_component(source: Field, component: str | None) -> None:
    vector = _probe.COMPONENTS[source.space] == 3
    if component is not None and component not in (*AXES, "magnitude"):
        msg = f"component must be 'x', 'y', 'z', 'magnitude' or None, got {component!r}"
        raise ValueError(msg)
    if component is not None and not vector:
        msg = f"{source.quantity} is a scalar field; drop component="
        raise ValueError(msg)
    if component == "z":
        msg = (
            "a 2D mesh's vector field has no z component (it is zero); "
            "pick 'x', 'y' or 'magnitude'"
        )
        raise ValueError(msg)
    if component is None and vector:
        msg = (
            "gfem.plot.field draws a scalar; pick component='x', 'y' or "
            "'magnitude' of a vector field"
        )
        raise ValueError(msg)


def _check(
    obj: Any,
    source: Field,
    *,
    kind: str | None,
    phase: float,
    component: str | None,
    regions: Any,
    subdivisions: Any,
    kwargs: dict[str, Any],
) -> tuple[list[str], int, str, str, bool]:
    """Every check that needs no data, in the documented order.

    Returns the region names, the cuts, the drawn quantity, the kind and whether
    the drawn scalar is complex.
    """
    if source.mesh.dim != 2:
        if source is obj:
            msg = (
                "gfem.plot.field draws a field of a 2D mesh on its mesh; for a 3D "
                "mesh sample a plane with gfem.sample and draw that, or use "
                "gfem.plot.field3d"
            )
        else:
            msg = (
                "gfem.plot.field draws a recovered field of a 2D mesh on its "
                "mesh; for a 3D mesh sample a plane with gfem.sample and draw that"
            )
        raise TypeError(msg)
    source._refuse_export()  # noqa: SLF001
    if is_traced(source):
        msg = (
            "gfem.plot.field needs concrete values and cannot run under "
            "jax.jit, jax.grad or jax.vmap; draw the field outside the "
            "transformed function."
        )
        raise TypeError(msg)
    _check_component(source, component)
    names = _regions(source, regions)
    n = _subdivisions(subdivisions, obj.order)
    if "shading" in kwargs:
        msg = (
            "shading= is not a keyword of a field on its mesh (it is Gouraud-shaded "
            "on sub-triangles); use subdivisions= for finer detail"
        )
        raise ValueError(msg)
    quantity = source.quantity
    is_complex = bool(source.is_complex)
    if component == "magnitude":
        quantity, is_complex = f"|{quantity}|", False
    elif component is not None:
        quantity += component
    drawn = _check_kind(
        kind, _infer_kind(is_complex, quantity, source.unit), is_complex, phase
    )
    return names, n, quantity, drawn, is_complex


def mesh_field(
    obj: Any,
    *,
    ax: Axes | None,
    kind: str | None,
    log: bool,
    phase: float,
    colorbar: bool,
    component: str | None,
    regions: Any,
    subdivisions: Any,
    kwargs: dict[str, Any],
) -> TriMesh:
    """Draw ``obj`` (see `gfem.plot.field`)."""
    source = obj.field if isinstance(obj, gfem.RecoveredField) else obj
    names, n, quantity, drawn_kind, is_complex = _check(
        obj,
        source,
        kind=kind,
        phase=phase,
        component=component,
        regions=regions,
        subdivisions=subdivisions,
        kwargs=kwargs,
    )
    points, cells, data, cell_data = obj._sampled(True, n)  # noqa: SLF001
    values = _pick(_values(source, data), component)
    tags = [source.mesh.region(name).tag for name in names]
    cells = cells[np.isin(cell_data["region"], tags)]
    used, inverse = np.unique(cells, return_inverse=True)
    cells = inverse.reshape(cells.shape)
    points, values = points[used], values[used]
    if not np.isfinite(values).any():
        msg = (
            "nothing to draw: no sample point lies where the field is defined (all NaN)"
        )
        raise ValueError(msg)
    found = limits(values, drawn_kind, log=log)

    from matplotlib.tri import Triangulation

    ax = _axes(ax)
    label = _label_of(quantity, source.unit, is_complex, drawn_kind)
    if found["norm"] == "log":
        label = _log_label(label)
    shown = _shown(values, drawn_kind, phase)
    if np.ma.isMaskedArray(shown):
        # tripcolor drops a mask: weak phases are drawn NaN (the bad colour)
        shown = np.ma.filled(shown.astype(float), np.nan)
    if found["norm"] == "log":
        shown = np.maximum(shown, found["vmin"])  # below the span: the floor colour
    triangulation = Triangulation(points[:, 0], points[:, 1], cells)
    options: dict[str, Any] = {
        "cmap": ramp_name(drawn_kind),
        **_scale_options(found, kwargs),
        **kwargs,
    }
    artist = ax.tripcolor(triangulation, shown, shading="gouraud", **options)
    ax.set_aspect("equal")
    ax.grid(visible=False)  # a grid over a map hides the data
    peak = float(np.max(np.abs(points[:, :2])))
    _scaled_axis(ax.xaxis, "x", peak, LENGTH_SCALES)
    _scaled_axis(ax.yaxis, "y", peak, LENGTH_SCALES)
    if colorbar:
        bar = ax.figure.colorbar(artist, ax=ax, label=label)
        if drawn_kind == "phase":
            bar.set_ticks(PI_TICKS)
            bar.set_ticklabels(PI_LABELS)
    registered = Drawn(drawn_kind, bool(np.iscomplexobj(values)), phase, None, found)
    if drawn_kind == "signed" and registered.complex:

        def update(artist: Any, angle: float) -> None:
            artist.set_array(_turn(values, angle))

        registered.update = update
    REGISTRY[artist] = registered
    return artist
