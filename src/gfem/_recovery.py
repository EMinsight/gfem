"""`RecoveredField`: a solved field smoothed region by region, read at points."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gfem import _symmetry
from gfem._checks import is_traced
from gfem._field import Field
from gfem._probe import COMPONENTS

__all__ = ["RecoveredField"]

_AXES = ("x", "y", "z")


@dataclasses.dataclass(frozen=True, eq=False)
class RecoveredField:
    r"""A solved field smoothed inside each volume region, from `Field.recovered`.

    Read it with `at`, as the field it comes from. Inside a region the values
    are continuous across element faces; between regions the jumps stay. See
    `Field.recovered` for what that keeps and what it averages out.

    Attributes:
        field: The solved field this one smooths.
        error_indicator: The relative :math:`L^2` distance
            :math:`\|F^\ast - F_h\|/\|F_h\|` between the recovered field
            :math:`F^\ast` and the solved one :math:`F_h`, over the field's
            support (all components, real and imaginary parts); 0 for a zero
            field. A Zienkiewicz-Zhu style indicator, not a bound on the error.
        quantity: The quantity of the field, e.g. ``"E"``.
        unit: Its SI unit.
        order: The polynomial order :math:`q = \max(p, 1)` of the recovered
            field, :math:`p` the order of the solved one.
    """

    field: Field
    error_indicator: float
    quantity: str
    unit: str
    order: int
    #: The scalar $L^2$ fields of the Cartesian components, in x, y, z order.
    _components: tuple[Field, ...] = dataclasses.field(default=(), repr=False)

    @property
    def _vector(self) -> bool:
        return COMPONENTS[self.field.space] == 3

    def _sampled(self, unfold: bool, subdivisions: int) -> Any:
        """The engine's sample of the recovered field (see `Field._sampled`)."""
        return _sampled(self, unfold, subdivisions)

    def at(self, points: Any) -> jax.Array:
        r"""The recovered field's values at points, in SI units.

        The rules of `Field.at` hold: the same points and shapes, and a point
        outside the field's support raises ``ValueError``. A point on a face
        between two elements of one region gets the one continuous value. A point
        on an interface between two regions sits where the recovered field
        jumps: offset it into the side to read. On a model with symmetry planes
        a point on the far side is read as the signed mirror image of the
        meshed side, as the solved field's.

        Args:
            points: One point ``(3,)`` or ``(n, 3)`` points, in metres; on a
                2D mesh ``(2,)`` or ``(n, 2)``.

        Returns:
            ``(n, 3)`` for a vector field, ``(n,)`` for a scalar one; without
            the leading axis for one point. Complex for a phasor. On a 2D
            mesh a vector field's third component is zero.

        Raises:
            ValueError: A point is outside the mesh, or inside a volume where
                the field is not defined.
        """
        source = self.field
        mesh = source.mesh
        dim = mesh.dim
        single = np.ndim(points) == 1
        p = points if is_traced(points) else np.asarray(points, float)
        if p.shape[-1:] != (dim,) or p.ndim not in (1, 2):
            raise ValueError(
                f"points must be one {dim}-vector or an (n, {dim}) array in m, got "
                f"shape {np.shape(points)}."
            )
        p = p.reshape(-1, dim)
        signs = None
        carried = source._symmetry_planes  # noqa: SLF001
        if carried:
            planes = tuple(plane for plane, _ in carried)
            p, image = _symmetry.fold(planes, tuple(side for _, side in carried), p)
            signs = _symmetry.image_signs(
                planes, image, source.quantity, vector=self._vector
            )
        columns = [component.at(p) for component in self._components]
        if not self._vector:
            values = columns[0]
        else:
            columns += [jnp.zeros_like(columns[0])] * (3 - len(columns))
            values = jnp.stack(columns, axis=-1)
        if signs is not None:
            values = values * signs
        return values[0] if single else values


def _sampled(recovered: RecoveredField, unfold: bool, subdivisions: int) -> Any:
    """What `Field._sampled` gives for the solved field, for a recovered one.

    Each component field is sampled with the same cuts (same support, so the same
    points); their values are stacked into the quantity's components, a vector
    zero-padded to three columns, and unfolded with the source quantity.
    """
    from gfem._engine import fields as engine

    source = recovered.field
    parts = [engine.sample(c, subdivisions) for c in recovered._components]  # noqa: SLF001
    # None only on a rank that holds nothing; recovery refuses under ranks
    parts = [part for part in parts if part is not None]
    points, cells, _, cell_data = parts[0]
    for other in parts[1:]:
        if other[0].shape != points.shape or not np.array_equal(other[0], points):
            msg = (
                "the components of a recovered field were sampled at different "
                "points; this is a bug in gfem, please report it"
            )
            raise RuntimeError(msg)
    suffixes = ("_real", "_imag") if source.is_complex else ("",)
    point_data = {}
    for suffix in suffixes:
        columns = [
            data[f"{c.quantity}{suffix}"]
            for c, (_, _, data, _) in zip(recovered._components, parts, strict=True)  # noqa: SLF001
        ]
        if recovered._vector:  # noqa: SLF001
            columns += [np.zeros_like(columns[0])] * (3 - len(columns))
            point_data[f"{source.quantity}{suffix}"] = np.stack(columns, axis=-1)
        else:
            point_data[f"{source.quantity}{suffix}"] = columns[0]
    sampled = (points, cells, point_data, cell_data)
    if not unfold:
        return sampled
    planes = _symmetry.sorted_planes(tuple(p for p, _ in source._symmetry_planes))  # noqa: SLF001
    return _symmetry.unfold_sample(sampled, planes, source.quantity)


def recovered(field: Field) -> RecoveredField:
    """The `RecoveredField` of a concrete field on one process."""
    from gfem._engine import recovery

    coefficients, order, indicator = recovery.recover(field)
    vector = COMPONENTS[field.space] == 3
    names = (
        [f"{field.quantity}{_AXES[k]}" for k in range(len(coefficients))]
        if vector
        else [field.quantity]
    )
    parts = tuple(
        Field(
            coefficients=jnp.asarray(c),
            mesh=field.mesh,
            quantity=name,
            unit=field.unit,
            space="l2",
            order=order,
            support=field.support,
            omega=field.omega,
            _excluded=field._excluded,  # noqa: SLF001
        )
        for c, name in zip(coefficients, names, strict=True)
    )
    return RecoveredField(
        field=field,
        error_indicator=indicator,
        quantity=field.quantity,
        unit=field.unit,
        order=order,
        _components=parts,
    )
