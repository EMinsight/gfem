"""`gfem.power_flow` under JAX transformations: its host kernel and gradient.

The power through a side's surface is ``P = Im[conj(D e) . M e] / c0``
(`gfem._engine.power_flow`), a real quadratic form of the field
coefficients ``e`` on the element layer just outside the side. Its
gradient in ``e`` is two matrix-free applies of the layer's pieces, and
`gfem._adjoint.measure` gives it the solve's JAX semantics, as for
`gfem.Field.at`.

The inputs are the field's coefficients, node coordinates and ``omega``,
and the model's leaves. The surface is fixed at trace time from the mesh
topology, so the inputs the measurement reads are known then:

- the coefficients: differentiable (through the cotangent carrier for a
  field of an adaptive sweep);
- the node coordinates: differentiable, through the sensitivity kernel's
  node pass on the layer's pieces (`gfem._engine.power_flow.node_pullback`);
  for the corrected power and the cross sections of an incident column also
  the load pairing's: one node pass of the background operator and the
  transport of the incident field's interpolant
  (`gfem._engine.cross_sections.IncidentReading.load_nodes`);
- ``omega``: read, not differentiable;
- a material field whose region has an element in the layer (or beside a
  face the layer's terms read), and the fill of a sheet with a face there:
  read, not differentiable (the restricted operator has no sensitivity
  kernel);
- every other model leaf: unread, an exact zero.
"""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, overload

import jax
import jax.numpy as jnp
import numpy as np

from gfem import _pml
from gfem._adjoint.measure import measure
from gfem._background import (
    GROUND_INPUT,
    INTERFACES_INPUT,
    plane_inputs,
    planes_from,
)
from gfem._boundaries import THERMAL_KINDS, surfaces_of
from gfem._checks import is_traced
from gfem._field_kernels import (
    Role,
    RoleKernel,
    design_key,
    engine,
    field_inputs,
    field_role,
    model_inputs,
    padded_piece,
    rebuild,
)
from gfem.mesh import _at_imported_nodes

if TYPE_CHECKING:
    from gfem._engine.power_flow import Surface
    from gfem._engine.sides import SideSpec
    from gfem._field import Field
    from gfem.model import Model

__all__ = ["LAYER_REMEDY", "balance", "concrete_field", "power_flow"]

#: Why the node coordinates of the power of a 2D incident column have no gradient.
INCIDENT_2D_REASON = (
    "the load pairing of an incident column on a 2D model has no node derivative "
    "in this version: read the plain power flow of the scattered part, or wrap "
    "the node coordinates in jax.lax.stop_gradient"
)

#: How to keep a design out of the surface's element layer (the measure
#: wrapper adds jax.lax.stop_gradient as the other way out).
LAYER_REMEDY = "move the surface one element away from the design region"


@overload
def side_names(side: Any, who: str) -> SideSpec: ...
@overload
def side_names(side: Any, who: str, *, default: str) -> SideSpec | None: ...
def side_names(side: Any, who: str, *, default: str | None = None) -> SideSpec | None:
    """A measurement's ``side`` as a tuple of region names or a predicate.

    Args:
        side: The argument as given.
        who: The measurement, for the message.
        default: What ``side=None`` means, for a measurement that takes it
            (it is then returned as is); ``None`` refuses it.

    Raises:
        TypeError: ``side`` is neither a volume region name, a non-empty
            sequence of names, a predicate on element centroids, nor an
            accepted ``None``.
    """
    if side is None and default is not None:
        return None
    if isinstance(side, str):
        return (side,)
    if callable(side):
        return side
    if isinstance(side, Sequence) and side and all(isinstance(s, str) for s in side):
        return tuple(side)
    none = "" if default is None else f"None ({default}), "
    raise TypeError(
        f"{who}'s side must be {none}a volume region name, a sequence of names "
        f"or a predicate on element centroids, got {side!r}."
    )


def power_flow(
    field: Field,
    side: SideSpec,
    model: Model,
) -> jax.Array:
    """`gfem.power_flow` on a field or model that may hold JAX tracers.

    The total field of an incident-field column (one carrying its load
    reference) has its load pairing subtracted (`corrected_where`).
    """
    pf = engine("power_flow")
    where = pf.surface(concrete_field(field), side, model)
    part = field._incident  # noqa: SLF001
    if part is not None:
        _check_corrected(field, where, model)
        return balance(field, where, model, mode="corrected")["power"]
    return balance(field, where, model)["power"]


def concrete_field(field: Field) -> Field:
    """``field`` at the imported node positions if its nodes are traced.

    For what a measurement fixes at trace time from the topology (its
    surface, its layer, the element of a source), with zero coefficients.
    """
    if not is_traced(field.mesh.nodes):
        return field
    return dataclasses.replace(
        field,
        mesh=_at_imported_nodes(field.mesh),
        coefficients=np.zeros(field.coefficients.shape, field.coefficients.dtype),
        omega=None if field.omega is None else 0.0,
    )


def _check_corrected(field: Field, where: Surface, model: Model) -> None:
    """Raise where the corrected power flow of an incident column has no meaning.

    Raises:
        ValueError: The field is an incident part, or the side holds
            perfectly-matched-layer elements or reaches a wave port.
    """
    part = field._incident  # noqa: SLF001
    assert part is not None  # noqa: S101 - the caller checked
    if part.is_incident:
        raise ValueError(
            "power_flow of the incident part of an incident-field column "
            "balances no load: read the total field (the default part) for the "
            "net power out of a side, part='scattered' for the scattered power, "
            "or gfem.cross_sections."
        )
    mesh = model.mesh
    for region in part.layers:
        if where.inside[mesh.elements(region)].any():
            raise ValueError(
                f"power_flow: the side holds elements of the PML layer region "
                f"{region!r}, where an incident-field column's kept field is the "
                "scattered field, not the total: keep the side outside the "
                "layer, or use gfem.cross_sections or part='scattered'."
            )
    importlib.import_module("gfem._engine.cross_sections").check_side(
        model, where, "power_flow"
    )


def balance(
    field: Field,
    where: Surface,
    model: Model,
    *,
    mode: str = "power",
    truncation_on_host: bool = False,
) -> dict[str, jax.Array]:
    """The kernel's outputs on a surface (see `_PowerFlowKernel`).

    With ``truncation_on_host`` the kernel checks that no scatterer reaches
    the truncation layer (`gfem._engine.cross_sections.check_truncation_layer`)
    where the stack's planes are concrete: a traced plane has no value to
    read it with at trace time.
    """
    pf = engine("power_flow")
    pf.check_nodes_at_values(field, model)
    inputs: dict[str, Any] = {}
    roles: dict[str, Role] = {}
    field_def = field_inputs(
        field,
        inputs,
        roles,
        lambda name: (
            _nodes_role("field", model, mode)
            if name == "nodes"
            else field_role(name, field)
        ),
    )
    model_def, _ = model_inputs(
        model,
        inputs,
        roles,
        lambda kind: (
            _nodes_role("model", model, mode)
            if kind[0] == "nodes"
            else _model_role(kind, model, where)
        ),
    )
    part = field._incident  # noqa: SLF001
    if part is not None:
        for name, value in plane_inputs(part.background).items():
            inputs[name] = value
            roles[name] = Role(
                "read", None, "the heights of the incident field's stack planes"
            )
    kernel = _PowerFlowKernel(
        comm=field._communicator,  # noqa: SLF001
        roles=roles,
        field_def=field_def,
        model_def=model_def,
        where=where,
        order=field.order,
        mode=mode,
        truncation_on_host=truncation_on_host,
    )
    return measure(kernel, inputs)


def _nodes_role(owner: str, model: Model, mode: str) -> Role:
    """The role of the node coordinates of the field or of the model.

    On a 2D model the plain power is differentiated (unless the model's own
    node refusals apply); an incident column's load pairing is not.
    """
    described = f"the mesh node coordinates ({owner}.mesh.nodes)"
    if model.mesh.dim == 2:
        if mode != "power":
            return Role("read", INCIDENT_2D_REASON, described)
        return Role(
            "read",
            importlib.import_module("gfem._engine.driven2d").nodes_unsupported_2d(
                model
            ),
            described,
        )
    terms = importlib.import_module("gfem._engine.terms")
    return Role("read", terms.absorbing_shape_unsupported(model), described)


def _model_role(kind: tuple[Any, ...], model: Model, where: Surface) -> Role:
    """The role of a model leaf, by its `input_kind`."""
    mesh = model.mesh
    if kind[0] == "material":
        region = kind[1]
        described = f"model.materials[{region!r}].{kind[2]}"
        if where.read_elements(mesh)[mesh.elements(region)].any():
            return Role(
                "read",
                f"region {region!r} has elements in the element layer just "
                "outside the side, whose materials the power reads; " + LAYER_REMEDY,
                described,
            )
        return Role("unread", None, described)
    if kind[0] == "boundary" and kind[2] not in THERMAL_KINDS:
        boundary = model.boundaries[kind[1]]
        described = f"model.boundaries[{kind[1]}]" + "".join(f".{k}" for k in kind[2:])
        for name in surfaces_of(boundary):
            if where.faces[mesh.elements(name)].any():
                return Role(
                    "read",
                    f"surface {name!r} has faces in the element layer just "
                    "outside the side, whose terms the power reads; " + LAYER_REMEDY,
                    described,
                )
        return Role("unread", None, described)
    return Role("unread", None, "model." + ".".join(str(k) for k in kind))


#: The inputs that carry the incident field's stack planes.
PLANE_NAMES = (INTERFACES_INPUT, GROUND_INPUT)

_SCALAR = jax.ShapeDtypeStruct((), jnp.float64)
#: The kernel's outputs by mode: ``"power"`` the flux of the field,
#: ``"corrected"`` the flux of an incident column's total field minus its
#: load pairing, ``"cross_sections"`` the absorbed and scattered powers of
#: such a field (`gfem._engine.cross_sections`).
_OUTPUTS = {
    "power": ("power",),
    "corrected": ("power",),
    "cross_sections": ("absorption", "scattering"),
}


class _PowerFlowKernel(RoleKernel):
    """The power through a fixed surface, and its pullback on the field.

    Under ranks (``comm``) a collective host call: the coefficients are a
    rank's piece, the outputs agreed, and the pullback a rank's part of a load.
    """

    pieces = frozenset({"coefficients"})

    def __init__(
        self,
        *,
        comm: Any,
        roles: dict[str, Role],
        field_def: tuple[Any, tuple[str, ...]],
        model_def: tuple[Any, tuple[str, ...]],
        where: Surface,
        order: int,
        mode: str = "power",
        truncation_on_host: bool = False,
    ) -> None:
        self.comm = comm
        self.truncation_on_host = truncation_on_host
        self.mode = mode
        self.name = (
            "gfem.cross_sections" if mode == "cross_sections" else "gfem.power_flow"
        )
        self.output_specs = dict.fromkeys(_OUTPUTS[mode], _SCALAR)
        self.roles = roles
        self.field_def = field_def
        self.model_def = model_def
        self.where = where
        self.order = order
        # the operator of the last design state (forward and backward share it)
        self._cached: tuple[bytes, Any] | None = None

    def _host(self, values: dict[str, np.ndarray]) -> tuple[Any, Any, np.ndarray]:
        """The flux, the incident reading (or ``None``) and the coefficients."""
        pf = engine("power_flow")
        field = self._field(values)
        model = rebuild(self.model_def, values)
        pf.check_nodes(field, model)
        key = design_key(
            values, (*self.model_def[1], *(n for n in PLANE_NAMES if n in values))
        )
        key += np.ascontiguousarray(values["omega"]).tobytes()
        if self._cached is None or self._cached[0] != key:
            stretch = _pml.field_stretch(model, field)
            flux = pf.build(
                self.order, model, self.where, stretch=stretch, comm=self.comm
            )
            reading = None
            part = field._incident  # noqa: SLF001
            if self.truncation_on_host and part is not None:
                importlib.import_module(
                    "gfem._engine.cross_sections"
                ).check_truncation_layer(model, part.background, self.where)
            if self.mode != "power" and part is not None:
                xs = importlib.import_module("gfem._engine.cross_sections")
                reading = xs.reading(
                    field, part, model, self.where, flux, stretch=stretch
                )
            self._cached = (key, (flux, reading))
        flux, reading = self._cached[1]
        e = pf.local_coefficients(
            np.asarray(values["coefficients"]), flux.op, self.comm
        )
        pf.check_size(e, flux.op, self.order)
        return flux, reading, e

    def _field(self, values: dict[str, np.ndarray]) -> Field:
        """The field at ``values``, its incident part on the host's stack planes."""
        field = rebuild(self.field_def, values)
        part = field._incident  # noqa: SLF001
        if part is None:
            return field
        background = planes_from(part.background, values)
        return dataclasses.replace(
            field, _incident=dataclasses.replace(part, background=background)
        )

    def _flux_nodes(
        self, values: dict[str, np.ndarray], flux: Any, e: np.ndarray, omega: float
    ) -> np.ndarray:
        """The flux's node cotangent at fixed coefficients, the same on every rank."""
        model = rebuild(self.model_def, values)
        return engine("power_flow").node_pullback(
            flux,
            model,
            e,
            omega,
            elements=self.where.layer,
            faces=self.where.faces,
            comm=self.comm,
        )

    def _incident_nodes(
        self,
        values: dict[str, np.ndarray],
        flux: Any,
        reading: Any,
        e: np.ndarray,
        omega: float,
        *,
        ct: dict[str, float],
    ) -> np.ndarray:
        r"""The node cotangent of the corrected power and the cross sections.

        With :math:`\Phi(x)` the flux, :math:`L(x)` the load pairing and
        :math:`c = \chi\Pi w`, the outputs are :math:`\Phi(u) - L(u)`,
        :math:`L(u) - \Phi(u)` and :math:`\Phi(u - c)`, so at fixed
        coefficients ``ct`` weights three terms: the flux's node pass at
        :math:`u` (``"flux"``) or at :math:`u_s = u - c` (``"scattering"``, and
        there :math:`c`'s transport with the cotangent
        :math:`-\partial_x\Phi(u_s)`), and the load's (``"load"``,
        `gfem._engine.cross_sections.IncidentReading.load_nodes`). Every
        cotangent on :math:`c` joins one transport adjoint
        (`gfem._engine.incident.incident_node_pullback`).
        """
        field = self._field(values)
        part = field._incident  # noqa: SLF001
        local = np.zeros(np.shape(values["nodes"]))
        y = np.zeros(e.shape, complex)
        if ct["load"]:
            direct, cotangent = reading.load_nodes(e, omega, self.comm)
            local += ct["load"] * direct
            y += ct["load"] * cotangent
        shared = np.zeros_like(local)
        if ct["flux"]:
            shared += ct["flux"] * self._flux_nodes(values, flux, e, omega)
        if ct["scattering"]:
            scattered = e - reading.incident
            shared += ct["scattering"] * self._flux_nodes(
                values, flux, scattered, omega
            )
            y -= ct["scattering"] * flux.pullback(scattered, omega)
        local += engine("incident").incident_node_pullback(field, part, y)
        if self.comm is not None:
            from gfem import _mpi

            local = np.asarray(_mpi.reduce_bcast(self.comm, local))
        return shared + local

    def _nodes(
        self, values: dict[str, np.ndarray], grad: np.ndarray, names: list[str]
    ) -> dict[str, np.ndarray]:
        """The node coordinates' cotangents: on the first wanted, zero on the rest.

        The field's and the model's node coordinates are one position (the
        host refuses others), so the gradient is given once.
        """
        out = {n: np.zeros(np.shape(values[n])) for n in names}
        out[names[0]] = grad.reshape(np.shape(values[names[0]]))
        return out

    def forward(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        flux, reading, e = self._host(values)
        omega = float(np.asarray(values["omega"]).real)
        if self.mode == "power":
            return {"power": np.asarray(flux.power(e, omega))}
        if self.mode == "corrected":
            return {"power": np.asarray(flux.power(e, omega) - reading.load(e))}
        scattered = e - reading.incident
        return {
            "absorption": np.asarray(reading.load(e) - flux.power(e, omega)),
            "scattering": np.asarray(flux.power(scattered, omega)),
        }

    def backward(
        self,
        values: dict[str, np.ndarray],
        cotangents: dict[str, np.ndarray],
        wanted: tuple[str, ...],
    ) -> dict[str, np.ndarray]:
        nodes = [n for n in wanted if n == "nodes" or n.startswith("model.mesh")]
        planes = [n for n in wanted if n in PLANE_NAMES]
        others = [n for n in wanted if n != "coefficients" and n not in nodes + planes]
        if others:
            # the measure wrapper raised for these
            raise NotImplementedError(f"no power flow gradient for {wanted}")
        flux, reading, e = self._host(values)
        omega = float(np.asarray(values["omega"]).real)

        def ct(name: str) -> float:
            return float(np.asarray(cotangents.get(name, 0.0)))

        out: dict[str, np.ndarray] = {}
        if self.mode == "power":
            if "coefficients" in wanted:
                grad = ct("power") * flux.pullback(e, omega)
                out = {
                    "coefficients": padded_piece(grad, np.shape(values["coefficients"]))
                }
            if nodes:
                grad = ct("power") * self._flux_nodes(values, flux, e, omega)
                out |= self._nodes(values, grad, nodes)
            return out
        if self.mode == "corrected":
            weights = {"flux": ct("power"), "load": -ct("power"), "scattering": 0.0}
        else:
            weights = {
                "flux": -ct("absorption"),
                "load": ct("absorption"),
                "scattering": ct("scattering"),
            }
        if "coefficients" in wanted:
            grad = weights["flux"] * flux.pullback(e, omega)
            grad = grad + weights["load"] * reading.load_pullback()
            if weights["scattering"]:
                grad = grad + weights["scattering"] * flux.pullback(
                    e - reading.incident, omega
                )
            out = {"coefficients": padded_piece(grad, np.shape(values["coefficients"]))}
        if nodes:
            grad = self._incident_nodes(values, flux, reading, e, omega, ct=weights)
            out |= self._nodes(values, grad, nodes)
        if planes:
            out |= self._incident_planes(values, flux, reading, e, omega, ct=weights)
        return out

    def _incident_planes(
        self,
        values: dict[str, np.ndarray],
        flux: Any,
        reading: Any,
        e: np.ndarray,
        omega: float,
        *,
        ct: dict[str, float],
    ) -> dict[str, np.ndarray]:
        r"""The stack planes' cotangent of the corrected power and cross sections.

        At fixed nodes and coefficients the planes enter only through
        :math:`c = \chi\Pi w`, with the cotangent :math:`y` the node term
        joins (`_incident_nodes`): the load's
        (`gfem._engine.cross_sections.IncidentReading.load_cotangent`) and the
        scattered flux's :math:`-\partial\Phi(u - c)`.
        """
        field = self._field(values)
        part = field._incident  # noqa: SLF001
        assert part is not None  # noqa: S101 - the corrected modes read it
        y = np.zeros(e.shape, complex)
        if ct["load"]:
            y += ct["load"] * reading.load_cotangent(e, omega)
        if ct["scattering"]:
            y -= ct["scattering"] * flux.pullback(e - reading.incident, omega)
        grad = engine("incident").incident_plane_pullback(field, part, y)
        count = len(part.background.interfaces)
        out = {}
        if INTERFACES_INPUT in values:
            out[INTERFACES_INPUT] = grad[:count]
        if GROUND_INPUT in values:
            out[GROUND_INPUT] = grad[count]
        return out
