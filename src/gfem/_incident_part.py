r"""The incident part of an incident-field column as a function of the node coordinates.

:math:`\chi\Pi w` is the source's moment interpolant on the field's space
(`gfem._engine.incident.incident_coefficients`), computed on the host from the
mesh. Under `jax.grad` of the node coordinates it is a host kernel behind
gfem's gradient wrapper (`gfem._adjoint.measure`): its only input is the
nodes, and its pullback is the transport adjoint of the interpolant
(`gfem._engine.incident.incident_node_pullback`). The scattered part is the
kept field minus it, so it carries the kept field's own dependence on the
nodes (the solve's) besides.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from gfem._adjoint.measure import measure
from gfem._field_kernels import Role, RoleKernel, engine
from gfem.errors import NonDifferentiableError
from gfem.mesh import _at_imported_nodes

if TYPE_CHECKING:
    from gfem._field import Field

__all__ = ["traced_incident"]


class _IncidentKernel(RoleKernel):
    r""":math:`\chi\Pi w` of a fixed field, as a function of its node coordinates."""

    name = "DrivenResult.e_field(part=...)"

    def __init__(self, field: Field) -> None:
        self.field = field
        self.roles = {
            "nodes": Role("read", None, "the mesh node coordinates (field.mesh.nodes)")
        }
        self.output_specs = {
            "coefficients": jax.ShapeDtypeStruct(
                np.shape(field.coefficients), jnp.complex128
            )
        }

    def _at(self, nodes: np.ndarray) -> Field:
        mesh = self.field.mesh.with_nodes(np.asarray(nodes))
        return dataclasses.replace(self.field, mesh=mesh)

    def forward(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        field = self._at(values["nodes"])
        part = field._incident  # noqa: SLF001
        incident = engine("incident").incident_coefficients(field, part)
        return {"coefficients": incident}

    def backward(
        self,
        values: dict[str, np.ndarray],
        cotangents: dict[str, np.ndarray],
        _wanted: tuple[str, ...],
    ) -> dict[str, np.ndarray]:
        field = self._at(values["nodes"])
        part = field._incident  # noqa: SLF001
        grad = engine("incident").incident_node_pullback(
            field, part, cotangents["coefficients"]
        )
        return {"nodes": grad}


def traced_incident(field: Field) -> jax.Array:
    r""":math:`\chi\Pi w` on ``field``'s space, differentiable by its node coordinates.

    Args:
        field: A field with traced node coordinates and a concrete ``omega``,
            carrying its incident part.

    Raises:
        NonDifferentiableError: The field is distributed over ranks: its
            incident part is a rank's piece, whose cotangent differs from rank
            to rank.
    """
    if field._communicator is not None:  # noqa: SLF001
        raise NonDifferentiableError(
            "The scattered and incident parts of a field of a distributed solve "
            "have no gradient by the node coordinates: the part is a rank's "
            "piece of the coefficients, and its cotangent is not the same on "
            "every rank. Differentiate gfem.power_flow or gfem.cross_sections "
            "of the total field instead, which reduce it to a number, or run "
            "the shape design on one process (gfem.far_field and "
            "gfem.multipoles of an incident column read this part)."
        )
    concrete = dataclasses.replace(
        field,
        mesh=_at_imported_nodes(field.mesh),
        coefficients=np.zeros(np.shape(field.coefficients), complex),
        omega=float(np.real(np.asarray(field.omega))),
    )
    return measure(_IncidentKernel(concrete), {"nodes": field.mesh.nodes})[
        "coefficients"
    ]
