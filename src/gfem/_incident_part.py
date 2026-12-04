r"""The incident part of an incident-field column as a function of the node coordinates.

:math:`\chi\Pi w` is the source's moment interpolant on the field's space
(`gfem._engine.incident.incident_coefficients`), computed on the host from the
mesh. Under `jax.grad` of the node coordinates it is a host kernel behind
gfem's gradient wrapper (`gfem._adjoint.measure`): its only input is the
nodes, and its pullback is the transport adjoint of the interpolant
(`gfem._engine.incident.incident_node_pullback`). The scattered part is the
kept field minus it, so it carries the kept field's own dependence on the
nodes (the solve's) besides. An `gfem.IncidentField`'s traced parameters are
inputs too, read through the vector-Jacobian product of its function
(`gfem._engine.incident.incident_parameter_pullback`).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from gfem._adjoint.measure import measure
from gfem._background import GROUND_INPUT, INTERFACES_INPUT, plane_inputs, planes_from
from gfem._field_kernels import Role, RoleKernel, engine
from gfem._sources import TabulatedIncidentField
from gfem.errors import NonDifferentiableError
from gfem.mesh import _at_imported_nodes

if TYPE_CHECKING:
    from gfem._field import Field
    from gfem._incident import IncidentPart

__all__ = ["traced_incident"]


#: The input name of the ``i``-th leaf of an incident field's parameters.
def _leaf_name(i: int) -> str:
    return f"incident.parameters[{i}]"


def _parameter_leaves(part: IncidentPart) -> dict[str, Any]:
    """The leaves of ``part``'s source parameters by input name; empty without."""
    parameters = _parameters_of(part)
    return {_leaf_name(i): v for i, v in enumerate(jax.tree.leaves(parameters))}


def _parameters_of(part: IncidentPart) -> Any:
    """The parameters pytree of ``part``'s source (``None`` for a plane wave, ...)."""
    return getattr(part.source, "parameters", None)


def _part_of(field: Field) -> IncidentPart:
    """The incident part a field of this module's readers carries."""
    part = field._incident  # noqa: SLF001
    assert part is not None  # noqa: S101 - the reader checked
    return part


class _IncidentKernel(RoleKernel):
    r""":math:`\chi\Pi w` of a fixed field, as a function of its node coordinates."""

    name = "DrivenResult.e_field(part=...)"

    def __init__(self, field: Field) -> None:
        self.field = field
        self.roles = {
            "nodes": Role("read", None, "the mesh node coordinates (field.mesh.nodes)")
        }
        for name in plane_inputs(_part_of(field).background):
            self.roles[name] = Role(
                "read", None, "the heights of the background stack's planes"
            )
        for name in _parameter_leaves(_part_of(field)):
            self.roles[name] = Role(
                "read", None, "the parameters of the incident field"
            )
        self.output_specs = {
            "coefficients": jax.ShapeDtypeStruct(
                np.shape(field.coefficients), jnp.complex128
            )
        }

    def _at(self, values: dict[str, np.ndarray]) -> Field:
        mesh = self.field.mesh.with_nodes(np.asarray(values["nodes"]))
        part = _part_of(self.field)
        part = dataclasses.replace(
            part, background=planes_from(part.background, values)
        )
        if leaves := _parameter_leaves(part):
            parameters = jax.tree.unflatten(
                jax.tree.structure(_parameters_of(part)),
                [np.asarray(values[name]) for name in leaves],
            )
            part = dataclasses.replace(
                part, source=dataclasses.replace(part.source, parameters=parameters)
            )
        return dataclasses.replace(self.field, mesh=mesh, _incident=part)

    def forward(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        field = self._at(values)
        part = field._incident  # noqa: SLF001
        incident = engine("incident").incident_coefficients(field, part)
        return {"coefficients": incident}

    def backward(
        self,
        values: dict[str, np.ndarray],
        cotangents: dict[str, np.ndarray],
        wanted: tuple[str, ...],
    ) -> dict[str, np.ndarray]:
        field = self._at(values)
        part = _part_of(field)
        out = {}
        if "nodes" in wanted:
            out["nodes"] = engine("incident").incident_node_pullback(
                field, part, cotangents["coefficients"]
            )
        if any(n in wanted for n in (INTERFACES_INPUT, GROUND_INPUT)):
            planes = engine("incident").incident_plane_pullback(
                field, part, cotangents["coefficients"]
            )
            count = len(part.background.interfaces)
            out[INTERFACES_INPUT] = planes[:count]
            if part.background.ground is not None:
                out[GROUND_INPUT] = planes[count]
        names = [n for n in values if n in _parameter_leaves(part)]
        if any(n in wanted for n in names):
            grad = engine("incident").incident_parameter_pullback(
                field, part, cotangents["coefficients"]
            )
            out.update(zip(names, jax.tree.leaves(grad), strict=True))
        return out


def traced_incident(field: Field) -> jax.Array:
    r""":math:`\chi\Pi w` on ``field``'s space, differentiable by its node coordinates.

    Args:
        field: A field with traced node coordinates, traced stack planes or
            traced incident-field parameters and a concrete ``omega``, carrying
            its incident part.

    Raises:
        NonDifferentiableError: The field is distributed over ranks: its
            incident part is a rank's piece, whose cotangent differs from rank
            to rank.
    """
    if isinstance(_part_of(field).source, TabulatedIncidentField):
        raise NonDifferentiableError(
            "The incident part of a TabulatedIncidentField has no gradient by "
            "the node coordinates: the table holds the field's values at fixed "
            "points and not its gradient. Differentiate with the "
            "gfem.IncidentField function it was tabulated from."
        )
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
    part = _part_of(field)
    inputs = (
        {"nodes": field.mesh.nodes}
        | plane_inputs(part.background)
        | _parameter_leaves(part)
    )
    return measure(_IncidentKernel(concrete), inputs)["coefficients"]
