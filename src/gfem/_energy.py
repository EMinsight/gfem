r"""The electric energy of fields under JAX transformations.

`electric_energy` gives, per volume region, the time-averaged energy
:math:`W_e[r] = \frac{1}{4} \varepsilon_0 \int_r w\, |E|^2\, dV` of a field.
`gfem._adjoint.measure` gives the host kernel the solve's JAX semantics, as
for `gfem.power_flow`. The kernel outputs, per region, the integral with the
weight :math:`w = \mathrm{Re}(\varepsilon_r)` (the real tensor) off a
permittivity law region and :math:`w = 1` on one, so that it reads no law
parameter; JAX multiplies a law region by its Brillouin weight
:math:`b = \mathrm{Re}\,[\varepsilon(f) + f \varepsilon'(f)]` at the field's
real frequency :math:`f = \mathrm{Re}(\omega) / 2\pi`, computed from the law
itself. The law's parameters and a mode field's complex :math:`\omega` then
differentiate exactly. A region with a permittivity law per principal axis
:math:`a_k` has no one weight: the kernel gives its three integrals
:math:`\frac{1}{4} \varepsilon_0 \int_r |a_k \cdot E|^2\, dV` apart, and JAX
weighs each with its entry's Brillouin weight, or with the real part of a
number entry, and sums them.

The inputs are the field's coefficients, node coordinates and ``omega`` and
the model's leaves:

- the coefficients: differentiable (the field term; through the cotangent
  carrier for a field of an adaptive sweep);
- the permittivity of a region off a law (scalar, per element, per axis),
  and the node coordinates: read and differentiable (the explicit term of
  the energy, and the sensitivity kernel's node pass);
- the field's ``omega``: read by JAX only, through the Brillouin weight;
- every other leaf (loss tangent, conductivity, ``mu_r``, boundaries, ports,
  a law's parameters): unread by the kernel, an exact zero here; their
  influence arrives through the field, or for a law through JAX.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants as const

from gfem import _mpi
from gfem._adjoint.measure import measure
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
from gfem._materials import PermittivityLaw, _is_law_tuple

if TYPE_CHECKING:
    from gfem._field import Field
    from gfem.model import Model

__all__ = ["brillouin_weight", "electric_energy"]


def brillouin_weight(law: PermittivityLaw, omega: jax.Array) -> jax.Array:
    r"""The Brillouin weight :math:`\mathrm{Re}\,[\varepsilon + f \varepsilon']`.

    Taken at :math:`f = \mathrm{Re}(\omega) / 2\pi`, in JAX.
    """
    f = jnp.real(omega) / (2 * math.pi)
    eps, slope = jax.jvp(law, (f,), (jnp.ones_like(f),))
    return jnp.real(eps + f * slope)


def electric_energy(field: Field, model: Model) -> dict[str, jax.Array]:
    """The time-averaged electric energy per region, J (see `gfem.electric_energy`).

    The caller has checked the field and the model (a time-harmonic E field,
    solved on ``model``) and the refusals by name.

    Raises:
        ValueError: A law region's Brillouin weight is not positive at the
            field's frequency.
    """
    if field.mesh.dim == 2:
        return _electric_energy_2d(field, model)
    energy = engine("energy")
    power_flow = engine("power_flow")
    concrete = not is_traced((field.mesh.nodes, model.mesh.nodes))
    support = (
        power_flow.check_field(field, model)
        if concrete
        else power_flow.check_support(field, model)
    )
    names = energy.regions(model, support)
    laws: dict[str, PermittivityLaw] = {}
    for region, material in model.materials.items():
        law = getattr(material, "eps_r", None)
        if isinstance(law, PermittivityLaw):
            laws[region] = law
    tensors: dict[str, tuple[Any, Any, Any]] = {}
    for region, material in model.materials.items():
        entries = getattr(material, "eps_r", None)
        if region in names and _is_law_tuple(entries):
            tensors[region] = entries
    if (laws or tensors) and not is_traced((model, field.omega)):
        # a concrete frequency and model: raise here, not from the callback
        engine("dispersion").check_energy(
            model,
            float(np.real(np.asarray(field.omega))) / (2 * math.pi),
            "field at",
            brillouin=True,
        )
    inputs: dict[str, Any] = {}
    roles: dict[str, Role] = {}
    field_def = field_inputs(
        field,
        inputs,
        roles,
        lambda name: _field_role(name, field),
    )
    model_def, _ = model_inputs(
        model, inputs, roles, lambda kind: _model_role(kind, {*laws, *tensors})
    )
    kernel = _EnergyKernel(
        comm=field._communicator,  # noqa: SLF001
        roles=roles,
        field_def=field_def,
        model_def=model_def,
        support=support,
        regions=names,
        tensors=tuple(r for r in names if r in tensors),
        order=field.order,
    )
    omega = jnp.asarray(field.omega)
    measured = measure(kernel, inputs)
    unit_weighted = measured["energy"]
    out = {}
    for i, region in enumerate(names):
        value = unit_weighted[i]
        if region in laws:
            value = value * brillouin_weight(laws[region], omega)
        out[region] = value
    for j, region in enumerate(kernel.tensors):
        # each principal axis with its own weight: the eps_inf tensor's
        # form times one factor would be wrong for distinct entries
        weights = jnp.stack([_entry_weight(x, omega) for x in tensors[region]])
        out[region] = weights @ measured["axes"][j]
    return out


def _entry_weight(entry: Any, omega: jax.Array) -> jax.Array:
    """An entry's energy weight: its Brillouin weight, or a number's real part."""
    if isinstance(entry, PermittivityLaw):
        return brillouin_weight(entry, omega)
    return jnp.real(jnp.asarray(entry))


def _electric_energy_2d(field: Field, model: Model) -> dict[str, jax.Array]:
    """`electric_energy` of an Ez or Hz field of a 2D model, J per metre along z.

    Raises:
        NotImplementedError: Hz with a permittivity law region.
        NonDifferentiableError: A permittivity of the model, or the
            frequency of a conductive Hz region, is traced.
    """
    from gfem._dim2 import refuse_anisotropic
    from gfem._materials import Blend
    from gfem.errors import NonDifferentiableError

    energy, power_flow, e2d = engine("energy"), engine("power_flow"), engine("energy2d")
    concrete = not is_traced((field.mesh.nodes, model.mesh.nodes))
    support = (
        power_flow.check_field(field, model)
        if concrete
        else power_flow.check_support(field, model)
    )
    refuse_anisotropic(model)
    hz = field.quantity == "Hz"
    names = energy.regions(model, support)
    laws: dict[str, PermittivityLaw] = {}
    for region, material in model.materials.items():
        law = getattr(material, "eps_r", None)
        if isinstance(law, PermittivityLaw):
            laws[region] = law
    if hz and laws:
        raise NotImplementedError(
            f"electric_energy of an Hz field on a 2D model cannot weigh the "
            f"permittivity law of region(s) {sorted(laws)} (the dispersive "
            "energy of the magnetic field is not implemented): read the energy "
            "in the Ez polarization or on the slab (gfem.Mesh."
            "from_gmsh_cross_section)."
        )
    read = ("eps_r", "tan_delta", "conductivity") if hz else ("eps_r",)
    for region, material in model.materials.items():
        for attribute in read:
            value = getattr(material, attribute, None)
            if value is None or isinstance(value, PermittivityLaw | Blend):
                continue
            if is_traced(value):
                raise NonDifferentiableError(
                    f"gfem cannot differentiate gfem.electric_energy with respect "
                    f"to {attribute} of region {region!r} on a 2D model: the "
                    "material share of the 2D energy is not in this version. "
                    "Differentiate with respect to the field's coefficients, or "
                    "wrap the value in jax.lax.stop_gradient."
                )
    omega = jnp.asarray(field.omega)
    concrete_omega = None if is_traced(omega) else float(np.real(np.asarray(omega)))
    weight = e2d.weights(model, field.quantity, concrete_omega)
    if laws and concrete_omega is not None:
        engine("dispersion").check_energy(
            model, concrete_omega / (2 * math.pi), "field at", brillouin=True
        )
    kernel = e2d.EnergyKernel2D(field, names, support, weight)
    inputs = {"coefficients": field.coefficients, "nodes": field.mesh.nodes}
    integral = measure(kernel, inputs)["energy"]
    out = {}
    for i, region in enumerate(names):
        value = integral[i]
        if hz:
            value = value / (4 * jnp.real(omega) ** 2 * const.epsilon_0)
        elif region in laws:
            value = value * brillouin_weight(laws[region], omega)
        out[region] = value
    return out


def _field_role(name: str, field: Field) -> Role:
    """The role of a field input: ``omega`` is JAX's, not the kernel's."""
    if name == "omega":
        return Role("unread", None, "the field's omega")
    return field_role(name, field, omega="", nodes=None)


def _model_role(kind: tuple, laws: set[str]) -> Role:
    """The role of a model leaf, by its `input_kind`.

    ``laws``: the regions whose ``eps_r`` JAX weighs (a law, or a tuple of
    laws and numbers); the kernel reads no permittivity there.
    """
    if kind[0] == "nodes":
        return Role("read", None, "the mesh node coordinates (model.mesh.nodes)", kind)
    if kind[0] == "material" and kind[2] == "eps_r" and kind[1] not in laws:
        return Role("read", None, f"model.materials[{kind[1]!r}].eps_r", kind)
    return Role("unread", None, "model." + ".".join(str(k) for k in kind))


class _EnergyKernel(RoleKernel):
    r"""The regions' unit-weight energies and their pullback.

    The forward gives the energy of each region (J, :math:`w = 1` on a law
    region, 0 on a region of ``tensors``) and, for each region of
    ``tensors`` (a law per principal axis), its three axis energies at weight
    1; the backward the field's coefficient cotangent (field term) and the
    read model leaves' (explicit term).

    Under ranks (``comm``) a collective host call: the coefficients are a
    rank's piece, each rank integrates its own elements, the energies and the
    explicit cotangents are agreed, and the coefficient cotangent is a rank's
    part of a load.
    """

    name = "gfem.electric_energy"
    pieces = frozenset({"coefficients"})

    def __init__(
        self,
        *,
        comm: Any,
        roles: dict[str, Role],
        field_def: tuple[Any, tuple[str, ...]],
        model_def: tuple[Any, tuple[str, ...]],
        support: np.ndarray,
        regions: tuple[str, ...],
        tensors: tuple[str, ...],
        order: int,
    ) -> None:
        self.comm = comm
        self.roles = roles
        self.field_def = field_def
        self.model_def = model_def
        self.support = support
        self.regions = regions
        self.order = order
        self.tensors = tensors
        self.output_specs = {
            "energy": jax.ShapeDtypeStruct((len(regions),), jnp.float64)
        }
        if tensors:
            self.output_specs["axes"] = jax.ShapeDtypeStruct(
                (len(tensors), 3), jnp.float64
            )
        # the parts of the last design state
        self._cached: tuple[bytes, Any] | None = None

    def _host(self, values: dict[str, np.ndarray]) -> tuple[Any, np.ndarray, Any]:
        """The energy parts, the coefficients and the model."""
        model = rebuild(self.model_def, values)
        field = rebuild(self.field_def, values)
        engine("power_flow").check_nodes(field, model)
        key = design_key(values, self.model_def[1])
        if self._cached is None or self._cached[0] != key:
            self._cached = (
                key,
                engine("energy").build(
                    model, self.order, self.support, self.regions, self.comm
                ),
            )
        parts = self._cached[1]
        e = engine("power_flow").checked_coefficients(
            np.asarray(field.coefficients), parts.op, self.comm
        )
        engine("power_flow").check_size(e, parts.op, self.order)
        return parts, e, (model, field)

    def forward(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        parts, e, (model, field) = self._host(values)
        if parts.laws:
            # a law region's weight must be positive at the field's frequency
            omega = float(np.real(np.asarray(field.omega)))
            engine("dispersion").check_energy(
                model, omega / (2 * math.pi), "field at", brillouin=True
            )
        out = {"energy": parts.energies(e)}
        if self.tensors:
            out["axes"] = parts.axis_energies(e)
        return out

    def backward(
        self,
        values: dict[str, np.ndarray],
        cotangents: dict[str, np.ndarray],
        wanted: tuple[str, ...],
    ) -> dict[str, np.ndarray]:
        parts, e, (model, _) = self._host(values)
        sens = engine("sensitivity")
        # an output without a cotangent (a symbolic zero) is not passed
        ct = np.real(
            np.asarray(cotangents.get("energy", np.zeros(len(self.regions))), float)
        )
        ct_axes = np.real(
            np.asarray(cotangents.get("axes", np.zeros((len(self.tensors), 3))), float)
        )
        # every part with its cotangent: the regions', then each axis's
        weighted = list(zip(ct, parts.parts, strict=True)) + [
            (c, part)
            for row, axes in zip(ct_axes, parts.axis_parts, strict=True)
            for c, part in zip(row, axes, strict=True)
        ]
        out: dict[str, np.ndarray] = {}
        if "coefficients" in wanted:
            g = np.zeros(e.shape, complex)
            for c, part in weighted:
                if c:
                    g += 2 * c * parts.unit * part.apply(np.conj(e))
            out["coefficients"] = padded_piece(g, np.shape(values["coefficients"]))
        # the field's and the model's nodes are one position (the host
        # refuses others): the gradient goes to the first wanted
        nodes = [n for n in wanted if n == "nodes" or n.startswith("model.mesh")]
        kinds = {
            self.roles[n].kind: n
            for n in wanted
            if n.startswith("model") and self.roles[n].kind and n not in nodes
        }
        if nodes:
            kinds[("nodes",)] = nodes[0]
        if kinds:
            names = [f"energy {r}" for r in self.regions] + [
                f"energy {r} axis {k}" for r in self.tensors for k in range(3)
            ]
            # a law region's weight 1, and an axis's, has no material
            # derivative: its term moves with the nodes only
            terms = [
                sens.energy_term(n, p.coefficient, p.elements)
                for n, (_, p) in zip(names, weighted, strict=True)
            ]
            pair = sens.FieldPair(
                space=parts.op.space,
                left=np.conj(e)[:, None],
                right=e[:, None],
                weights={
                    n: parts.unit * c for n, (c, _) in zip(names, weighted, strict=True)
                },
                order=parts.op.order,
                domain=engine("domain").em_region(model, parts.op.built),
            )
            got = sens.sensitivity(
                model,
                [pair],
                set(kinds),
                form="driven",
                terms=lambda _: terms,
                comm=self.comm,
            )
            for kind, name in kinds.items():
                # each rank's pass holds its own elements in global zeros
                g = np.real(np.asarray(_mpi.reduce_bcast(self.comm, got[kind])))
                leaf = np.asarray(values[name])
                if not leaf.ndim:
                    g = g.sum()
                elif g.ndim > leaf.ndim:  # a uniform leaf of principal values
                    g = g.sum(axis=0)
                out[name] = g.reshape(leaf.shape)
        for name in wanted:
            out.setdefault(name, np.zeros(np.shape(values[name])))
        return out
