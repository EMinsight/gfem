"""A solved field read on an axis-aligned line or plane, as numpy arrays.

`sample` turns a `gfem.Field`, a `gfem.RecoveredField` (or the mode profile of a
`gfem.PortModeResult`) into a `FieldSample`: values with their coordinates, NaN
where the field is not defined, ready for ``imshow`` or ``plot`` without
reshaping or transposing.
Numpy and gfem internals only: nothing here imports matplotlib.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from gfem import _symmetry
from gfem._checks import is_traced
from gfem._field import Field, FieldMap, ReducedFields
from gfem._recovery import RecoveredField
from gfem.results import PortModeField, PortModeResult

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = ["FieldSample", "sample"]

AXES = ("x", "y", "z")
COMPONENTS = ("x", "y", "z", "magnitude")


@dataclasses.dataclass(frozen=True, eq=False)
class FieldSample:
    r"""A field read on an axis-aligned line or plane, with its coordinates.

    Built by `gfem.sample`. With :math:`u` and :math:`v` the first and second
    varying axes in :math:`x, y, z` order, a plane is ``values[i, j]`` at
    :math:`(u_j, v_i)`: shape ``(len(v), len(u))`` for a scalar,
    ``(len(v), len(u), 3)`` for a vector field, and ``dims == (v, u)``. So
    ``imshow(s.values, origin="lower", extent=s.extent)`` needs no transpose.
    A line is ``(n,)`` or ``(n, 3)``.

    Attributes:
        values: The field, NaN where it is not defined (outside the mesh, its
            support, an excluded volume, or a port's section). Complex for a
            phasor, unless a magnitude was asked for.
        x: The :math:`x` coordinates, m: 1D when varying (at least two
            values, strictly increasing or decreasing), 0-d when fixed.
        y: The :math:`y` coordinates, m, as ``x``.
        z: The :math:`z` coordinates, m, as ``x``; ``None`` on a 2D mesh and
            for a line port.
        dims: The varying axes, in the order of ``values``' leading axes:
            ``("y", "x")`` or ``("x",)``.
        quantity: ``"E"``, ``"V"``, ``"Hz"``, ...; ``"Ex"``, ``"Ey"``, ``"Ez"``
            for one component, ``"|E|"`` for the magnitude.
        unit: The field's SI unit.
    """

    values: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray | None
    dims: tuple[str, ...]
    quantity: str
    unit: str

    def __post_init__(self) -> None:
        """Hold the arrays as numpy arrays and check that they fit together."""
        values = np.asarray(self.values)
        dims = tuple(self.dims)
        set_ = object.__setattr__
        set_(self, "values", values)
        set_(self, "dims", dims)
        if not 1 <= len(dims) <= 2 or len(set(dims)) != len(dims):
            raise ValueError(f"dims must name one or two different axes, got {dims!r}.")
        if any(a not in AXES for a in dims):
            raise ValueError(f"dims must be taken from 'x', 'y', 'z', got {dims!r}.")
        extra = values.shape[len(dims) :]
        if values.ndim < len(dims) or extra not in ((), (3,)):
            raise ValueError(
                f"values must have one axis per dim {dims} and at most one "
                f"trailing axis of 3 components, got shape {values.shape}."
            )
        for axis in AXES:
            raw = getattr(self, axis)
            if raw is None:
                if axis != "z" or axis in dims:
                    raise ValueError(f"{axis} is missing: only a fixed z may be None.")
                continue
            c = np.asarray(raw, float)
            set_(self, axis, c)
            if axis in dims:
                n = (
                    values.shape[dims.index(axis)]
                    if values.ndim > dims.index(axis)
                    else -1
                )
                if c.ndim != 1 or len(c) != n:
                    raise ValueError(
                        f"{axis} varies (dims {dims}): it must be 1D with the "
                        f"length of values' axis {dims.index(axis)} "
                        f"({n}), got shape {c.shape}."
                    )
                if len(c) < 2:
                    raise ValueError(
                        f"{axis} varies: give at least 2 values, got {len(c)}."
                    )
                _check_monotonic(axis, c)
            elif c.ndim != 0:
                raise ValueError(
                    f"{axis} is fixed (not in dims {dims}): it must be a number "
                    f"(0-d), got shape {c.shape}."
                )

    def _coordinate(self, axis: str) -> np.ndarray | None:
        return {"x": self.x, "y": self.y, "z": self.z}[axis]

    @property
    def extent(self) -> tuple[float, float, float, float]:
        r"""Pixel edges ``(left, right, bottom, top)`` of a plane, m.

        With :math:`u_0, \dots, u_{n-1}` the horizontal coordinates,
        :math:`(u_0 - \Delta_0/2,\ u_{n-1} + \Delta_1/2)` where :math:`\Delta_0`
        and :math:`\Delta_1` are the first and last steps, and the same for the
        vertical ones: pixel centres sit on the sample points. Exact for evenly
        spaced coordinates.

        Raises:
            ValueError: The sample is a line.
        """
        if len(self.dims) != 2:
            raise ValueError(
                f"a line has no extent: this sample varies along {self.dims} only."
            )
        v_axis, u_axis = self.dims
        edges: list[float] = []
        for axis in (u_axis, v_axis):
            c = np.asarray(self._coordinate(axis), float)
            edges += [c[0] - (c[1] - c[0]) / 2, c[-1] + (c[-1] - c[-2]) / 2]
        return (float(edges[0]), float(edges[1]), float(edges[2]), float(edges[3]))

    def __repr__(self) -> str:
        sizes = ", ".join(
            f"{axis}: {self.values.shape[i]}" for i, axis in enumerate(self.dims)
        )
        kind = "plane" if len(self.dims) == 2 else "line"
        fixed = ", ".join(
            f"{axis}={float(np.asarray(self._coordinate(axis))):g} m"
            for axis in AXES
            if axis not in self.dims and self._coordinate(axis) is not None
        )
        lost = np.isnan(self.values).reshape((*self.values.shape[: len(self.dims)], -1))
        number = "complex" if np.iscomplexobj(self.values) else "real"
        return (
            f"FieldSample({self.quantity}, {self.unit}, {number}, {kind} ({sizes})"
            f"{', ' + fixed if fixed else ''}, {int(lost.any(axis=-1).sum())} NaN)"
        )


def sample(
    field: Field | RecoveredField | PortModeResult,
    *,
    x: ArrayLike | float,
    y: ArrayLike | float,
    z: ArrayLike | float | None = None,
    component: Literal["x", "y", "z", "magnitude"] | None = None,
    phase: Literal["peak"] | None = None,
    frequency: float | None = None,
) -> FieldSample:
    r"""Read a field on an axis-aligned line or plane, NaN where it is undefined.

    Each of ``x``, ``y``, ``z`` is a number (that coordinate is fixed) or a 1D
    array of at least two finite, strictly monotonic values (it varies). One array
    gives a line, two a plane. The field is read as `Field.at` reads it (a
    `gfem.RecoveredField` as `RecoveredField.at` does), on the points the field
    is defined at; the others are NaN, so that plots mask them.
    Oblique lines and planes are not sampled: build the points and call `Field.at`.

    A point of the mesh's boundary counts as in the mesh, as for `Field.at`.
    The field of a perfectly matched layer (`gfem.PML`) is the stretched one,
    as `Field.at` documents. Collective under ranks, as `Field.at` is.

    Args:
        field: A `gfem.Field` of a 3D or 2D mesh, a `gfem.RecoveredField` (the
            smoothed field of `Field.recovered`; its jumps between regions are
            kept, and so is NaN off the support), or a `gfem.PortModeResult`
            whose mode profile is read (``e_field``, or ``h_field`` for an Hz
            line port).
        x: :math:`x` coordinate(s), m.
        y: :math:`y` coordinate(s), m.
        z: :math:`z` coordinate(s), m; required on a 3D mesh, refused on a 2D
            mesh and for a line port, which lie in the :math:`(x, y)` plane.
        component: ``"x"``, ``"y"`` or ``"z"`` keeps that component of a vector
            field (quantity ``"Ex"``, ...). ``"magnitude"`` gives the real
            :math:`|\mathbf{F}| = \sqrt{\sum_i |F_i|^2}` (``abs`` of a scalar),
            quantity ``"|E|"``. ``None`` keeps the field as solved: a phasor
            stays complex.
        phase: ``"peak"`` multiplies the whole sample by
            :math:`e^{-i \arg F_k}`, with :math:`k` the largest :math:`|F|`
            entry over the sampled values (all components, NaN ignored), so that
            entry is real and positive (a sign flip for a real field). The turn
            depends on the sampled points: two samples of one mode can turn
            differently. ``None`` keeps the solved gauge (a port mode's
            polarity gauge, a driven field's phase relative to the incident
            wave). Not available with ``component="magnitude"``.
        frequency: For a `gfem.PortModeResult`, the frequency (Hz) of the row
            to read, matched to ``1e-9`` relative; optional when the result has
            one frequency. Not for a `Field`, which is at one frequency.

    Returns:
        A `FieldSample`.

    Raises:
        ValueError: Not exactly one or two varying coordinates, a coordinate
            that is not a number or a 1D array of at least two finite, strictly
            monotonic values,
            ``z`` missing on a 3D mesh or given on a 2D one, an unknown
            ``component`` or ``phase``, a component of a scalar field, ``phase``
            with the magnitude, ``frequency`` with a `Field` or a
            `gfem.RecoveredField`, or not among the result's, a point off a
            port's plane, a mode result without a field.
        TypeError: ``field`` is a `gfem.PortModeField` (pass the
            `gfem.PortModeResult` that holds it), a ``FieldMap`` (pick a
            label) or ``ReducedFields`` (index a field), or anything holds
            JAX tracers: a figure needs numbers.

    Examples:
        A plane through a driven field, shown with matplotlib::

            e = result.e_field(10e9, excite="p1")
            s = gfem.sample(e, x=x, y=0.0, z=z, component="magnitude")
            plt.imshow(s.values, origin="lower", extent=s.extent)
    """
    _check_options(component, phase)
    mode_field, row = _mode_target(field, frequency)
    target: Any = field if mode_field is None else mode_field
    if mode_field is not None:
        flat_dim = len(mode_field.normal)
    else:
        flat_dim = (
            target.field if isinstance(target, RecoveredField) else target
        ).mesh.dim
    coords, dims = _grid_axes(x, y, z, flat_dim)
    grid = _grid(coords, dims, flat_dim)
    if mode_field is None:
        values, vector = _read_field(target, grid)
    else:
        values, vector = _read_mode(mode_field, row, grid)
    values = values.reshape(_shape(coords, dims) + values.shape[1:])
    quantity = target.quantity
    if component is not None:
        values, quantity = _component(values, vector, component, quantity)
    if phase == "peak":
        values = _peak_phase(values)
    return FieldSample(
        values=values,
        x=coords["x"],
        y=coords["y"],
        z=coords["z"],
        dims=tuple(reversed(dims)),
        quantity=quantity,
        unit=target.unit,
    )


def _check_options(component: Any, phase: Any) -> None:
    if component is not None and component not in COMPONENTS:
        raise ValueError(
            f"component must be 'x', 'y', 'z', 'magnitude' or None, got {component!r}."
        )
    if phase is not None and phase != "peak":
        raise ValueError(f"phase must be 'peak' or None, got {phase!r}.")
    if phase == "peak" and component == "magnitude":
        raise ValueError(
            "phase='peak' turns a complex sample, and a magnitude has no phase: "
            "drop phase or pick a component."
        )


def _mode_target(
    field: Any, frequency: float | None
) -> tuple[PortModeField | None, int]:
    """The `PortModeField` and row of a mode result; ``(None, 0)`` for a field."""
    if isinstance(field, PortModeField):
        raise TypeError(
            "sample() reads a mode profile from the PortModeResult that holds it "
            "(it carries the frequencies): pass the result, not its e_field."
        )
    if isinstance(field, FieldMap):
        raise TypeError(
            "sample() reads one field, not a FieldMap: pick a label, "
            "for example result.potential['signal']."
        )
    if isinstance(field, ReducedFields):
        raise TypeError(
            "sample() reads one field, not a sequence of fields: index one, "
            "for example fields[0]."
        )
    if isinstance(field, Field | RecoveredField):
        if frequency is not None:
            raise ValueError(
                "frequency= picks a row of a PortModeResult; a field is at one "
                "frequency, pick it from the result (for example "
                "DrivenResult.e_field(frequency))."
            )
        if is_traced(field.field if isinstance(field, RecoveredField) else field):
            raise TypeError(_TRACED)
        return None, 0
    if not isinstance(field, PortModeResult):
        raise TypeError(
            "sample() reads a gfem.Field or a gfem.PortModeResult, "
            f"got {type(field).__name__}."
        )
    mode = field.e_field if field.e_field is not None else field.h_field
    if mode is None:
        raise ValueError(
            "this mode result holds no field (a driven result's port modes keep "
            "none): solve gfem.PortMode for the profile."
        )
    if is_traced(field.frequency) or mode._vector is not None:  # noqa: SLF001
        raise TypeError(_TRACED)
    freqs = np.asarray(field.frequency, float).reshape(-1)
    listed = ", ".join(f"{f:g}" for f in freqs)
    if frequency is None:
        if len(freqs) != 1:
            raise ValueError(
                f"the mode is solved at {listed} Hz; pass frequency= to choose one."
            )
        return mode, 0
    close = np.flatnonzero(np.abs(freqs - frequency) <= 1e-9 * abs(frequency))
    if len(close) == 0:
        raise ValueError(
            f"No mode at {frequency:g} Hz; the frequencies are {listed} Hz."
        )
    return mode, int(close[0])


_TRACED = (
    "sample() needs concrete values and cannot run under jax.jit, jax.grad or "
    "jax.vmap: a figure needs numbers, sample outside the transformed function."
)


def _check_monotonic(axis: str, c: np.ndarray) -> None:
    """Refuse coordinates that do not strictly increase or strictly decrease."""
    steps = np.diff(c)
    if not (np.all(steps > 0) or np.all(steps < 0)):
        raise ValueError(
            f"{axis} must be strictly increasing or strictly decreasing "
            f"(a plot draws it as an axis), got {c!r}."
        )


def _grid_axes(
    x: Any, y: Any, z: Any, dim: int
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """The coordinates by axis and the varying axes in x, y, z order."""
    if dim == 2 and z is not None:
        raise ValueError(
            "a 2D mesh lies in the (x, y) plane: drop z (a line port likewise)."
        )
    if dim == 3 and z is None:
        raise ValueError("a 3D mesh needs x, y and z: give the fixed one as a number.")
    given = {"x": x, "y": y, "z": z if dim == 3 else None}
    coords: dict[str, Any] = {}
    for axis, value in given.items():
        if value is None:
            coords[axis] = None
            continue
        if is_traced(value):
            raise TypeError(_TRACED)
        c = np.asarray(value, float)
        if c.ndim > 1:
            raise ValueError(
                f"{axis} must be a number or a 1D array, got shape {c.shape}."
            )
        if c.ndim == 1 and len(c) < 2:
            raise ValueError(
                f"{axis} varies: give at least 2 values, got {len(c)} (a number "
                "fixes the coordinate)."
            )
        if not np.isfinite(c).all():
            raise ValueError(f"{axis} must be finite, got {c!r}.")
        if c.ndim == 1:
            _check_monotonic(axis, c)
        coords[axis] = c
    dims = tuple(a for a in AXES if coords[a] is not None and coords[a].ndim == 1)
    if len(dims) == 0:
        raise ValueError(
            "all coordinates are numbers: that is one point, read it with "
            "Field.at(point); give one array for a line or two for a plane."
        )
    if len(dims) == 3:
        raise ValueError(
            "three varying coordinates make a volume; fix one coordinate to a "
            "number to sample a plane."
        )
    return coords, dims


def _shape(coords: dict[str, Any], dims: tuple[str, ...]) -> tuple[int, ...]:
    """The shape of the sample: the varying axes' lengths, last-listed first."""
    return tuple(len(coords[a]) for a in reversed(dims))


def _grid(coords: dict[str, Any], dims: tuple[str, ...], dim: int) -> np.ndarray:
    """The ``(n, dim)`` points, row-major over ``(v, u)`` for a plane."""
    axes = AXES[:dim]
    # meshgrid(u, v)[i, j] = (u[j], v[i]); a line is its own grid
    mesh = np.meshgrid(*[coords[a] for a in dims], indexing="xy")
    full = dict(zip(dims, mesh, strict=True))
    for a in axes:
        if a not in full:
            full[a] = np.broadcast_to(coords[a], mesh[0].shape)
    return np.stack([full[a].reshape(-1) for a in axes], axis=1)


def _read_field(
    field: Field | RecoveredField, points: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Values at ``points`` of a field, NaN where it is not defined.

    A recovered field is defined where the field it smooths is: the mask and the
    symmetry planes are the source's, and the values are the recovered ones.
    """
    from gfem import _probe

    source = field.field if isinstance(field, RecoveredField) else field
    vector = _probe.COMPONENTS[source.space] == 3
    # a point of the far side of a symmetry plane is read at its mirror image
    carried = source._symmetry_planes  # noqa: SLF001
    where = points
    if carried:
        planes = tuple(plane for plane, _ in carried)
        where, _ = _symmetry.fold(planes, tuple(side for _, side in carried), points)
    mask = np.asarray(
        _probe.engine().covered(source.mesh, _probe.layout(source), where)
    )
    tail = (3,) if vector else ()
    out = np.full((len(points), *tail), np.nan, complex if source.is_complex else float)
    if mask.any():
        out[mask] = np.asarray(field.at(points[mask]))
    return out, vector


def _read_mode(
    field: PortModeField, row: int, points: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Values of frequency ``row`` of a mode profile, NaN off its section."""
    space = field._space  # noqa: SLF001
    local = field._local(field._folded(points)[0])  # noqa: SLF001
    line = points.shape[1] == 2
    if line:
        found = np.array([space.mesh(float(t)).nr >= 0 for t in local], bool)
    else:
        found = np.array(
            [space.mesh(float(u), float(v)).nr >= 0 for u, v in local], bool
        )
    vector = not line
    tail = (3,) if vector else ()
    out = np.full((len(points), *tail), np.nan, complex)
    if found.any():
        out[found] = np.asarray(field.at(points[found]))[row]
    return out, vector


def _component(
    values: np.ndarray, vector: bool, component: str, quantity: str
) -> tuple[np.ndarray, str]:
    if component == "magnitude":
        if vector:
            return np.sqrt(np.sum(np.abs(values) ** 2, axis=-1)), f"|{quantity}|"
        return np.abs(values), f"|{quantity}|"
    if not vector:
        raise ValueError(
            f"component={component!r} needs a vector field; this one is a "
            f"scalar ({quantity!r}): use component='magnitude' or None."
        )
    return values[..., AXES.index(component)], quantity + component


def _peak_phase(values: np.ndarray) -> np.ndarray:
    """``values`` turned so that its largest entry is real and positive."""
    size = np.abs(values)
    if np.isnan(size).all():
        return values
    k = int(np.nanargmax(size))
    peak = values.reshape(-1)[k]
    if not math.isfinite(abs(peak)) or abs(peak) == 0.0:
        return values
    return values * (np.conj(peak) / abs(peak))
