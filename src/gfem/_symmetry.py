"""Mirror-symmetry planes declared on a `Model`."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from gfem._checks import is_traced, static_float

_AXES = ("x", "y", "z")
_WALLS = ("PEC", "PMC")


@dataclasses.dataclass(frozen=True)
class SymmetryPlane:
    r"""A mirror-symmetry plane of the device, declared on a `Model`.

    The mesh holds one side of the plane; the full device is the meshed part
    and its mirror image through the plane, with the reflection
    :math:`R = I - 2\hat n\hat n^\mathsf{T}` and :math:`\hat n` the unit
    vector of ``axis``. The ``wall`` is the condition the fields obey on the
    plane. A ``"PEC"`` plane makes the electric field odd under :math:`R`
    (parity :math:`-1`: :math:`\hat n\times E = 0` on the plane) and the
    magnetic field even. A ``"PMC"`` plane is the opposite, with :math:`E`
    even (parity :math:`+1`: :math:`\hat n\times H = 0`).

    Attributes:
        axis: ``"x"``, ``"y"`` or ``"z"``, the axis of the plane's normal.
        wall: ``"PEC"`` or ``"PMC"``, required.
        position: Where the plane cuts its axis, in m (a fixed finite
            number, not differentiated).

    Raises:
        TypeError: ``axis`` or ``wall`` is not a string, or ``position`` is
            not a number or is traced by JAX.
        ValueError: ``axis`` is not ``"x"``, ``"y"`` or ``"z"``, ``wall`` is
            not ``"PEC"`` or ``"PMC"``, or ``position`` is not finite.

    Example:
        A half model, the mesh covering :math:`y \ge 0` of a device that is
        symmetric about :math:`y = 0` (the field is even there)::

            model = gfem.Model(
                mesh,
                materials=materials,
                symmetry_planes=gfem.SymmetryPlane("y", "PMC"),
            )
    """

    axis: str
    wall: str
    position: float = dataclasses.field(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        for name, choices in (("axis", _AXES), ("wall", _WALLS)):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(
                    f"SymmetryPlane {name} must be a string, one of "
                    f"{', '.join(map(repr, choices))}; got {value!r}."
                )
            if value not in choices:
                raise ValueError(
                    f"SymmetryPlane {name} {value!r} is unknown; the choices "
                    f"are {', '.join(map(repr, choices))}."
                )
        if is_traced(self.position):
            raise TypeError(
                "SymmetryPlane position is a fixed value and gfem does not "
                "differentiate with respect to it. Pass a concrete number "
                "in m."
            )
        if isinstance(self.position, (str, bytes, bool)) or not hasattr(
            self.position, "__float__"
        ):
            raise TypeError(
                f"SymmetryPlane position must be a real number in m, got "
                f"{self.position!r}."
            )
        position = static_float(self.position, "SymmetryPlane position", "")
        if not math.isfinite(position):  # pragma: no cover - static_float raises
            raise ValueError("SymmetryPlane position must be finite.")
        object.__setattr__(self, "position", position)


def as_tuple(value: Any) -> tuple:
    """One plane or an iterable of items, as a tuple (items not checked)."""
    if isinstance(value, SymmetryPlane):
        return (value,)
    if isinstance(value, (str, bytes)):
        raise TypeError(f"symmetry_planes takes SymmetryPlane values; got {value!r}.")
    try:
        return tuple(value)
    except TypeError:
        raise TypeError(
            "symmetry_planes takes a SymmetryPlane or an iterable of them, "
            f"got {type(value).__name__}."
        ) from None


def sorted_planes(planes: tuple[SymmetryPlane, ...]) -> tuple[SymmetryPlane, ...]:
    """``planes`` sorted by axis.

    Raises:
        ValueError: Two planes share an axis.
    """
    axes = [p.axis for p in planes]
    for axis in _AXES:
        if axes.count(axis) > 1:
            raise ValueError(
                f"symmetry_planes has two planes on axis {axis!r}; a device "
                "has at most one symmetry plane per axis."
            )
    return tuple(sorted(planes, key=lambda p: _AXES.index(p.axis)))
