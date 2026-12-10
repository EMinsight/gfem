r"""The power a 2D driven field dissipates in each area region, and its gradient.

On a 2D model a region's absorbed power is
:math:`P_r = \operatorname{Im}(e^\mathsf{H} M_r e) / c_0`, with :math:`M_r`
the 2D driven operator's non-port pieces restricted to the region's triangles
(no segment pieces) at the field's frequency, and the test field the whole of
:math:`e`: the same residual identity as `gfem.power_flow`
(`gfem._engine.power_flow`), without a surface. Its gradient in the field is
the flux's pullback (`gfem._engine.power_flow.Flux.pullback`) with every DOF
masked in, which `gfem._adjoint.measure` gives the solve's JAX semantics.

The inputs are the field's coefficients, node coordinates and ``omega``, and the
model's leaves:

- the coefficients: differentiable (through the cotangent carrier for a field
  of an adaptive sweep);
- ``omega``, the node coordinates, and every material leaf of a lossy region:
  read, not differentiable (the region's own coefficients enter the operator
  that is contracted, and that direct share has no kernel on 2D);
- every other leaf: unread, an exact zero.

A lossless region is read from the model's values: no loss tangent, no
conductivity, a real permittivity and permeability, no permittivity law or
blend. Its value is exactly zero and it enters no kernel.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from gfem._adjoint.measure import measure
from gfem._checks import is_traced
from gfem._field_kernels import (
    FREQUENCY_REASON,
    Role,
    RoleKernel,
    design_key,
    engine,
    field_inputs,
    field_role,
    model_inputs,
    rebuild,
)
from gfem._materials import Blend, PermittivityLaw
from gfem._power_flow import NODES_2D_REASON

if TYPE_CHECKING:
    from gfem._field import Field
    from gfem.model import Model

__all__ = ["absorbed", "lossless"]

#: Why a lossy region's material has no gradient here.
MATERIAL_REASON = (
    "the power a lossy region absorbs reads its material directly as well as "
    "through the field, and the direct share is not in this version on a 2D "
    "model; the field's own dependence on the material is differentiated "
    "through the field (apply jax.lax.stop_gradient to this leaf in the model "
    "passed here)"
)


def _value(x: Any) -> np.ndarray | None:
    """``x`` as numbers at its value, or ``None`` where staged (no value)."""
    try:
        return np.asarray(jax.lax.stop_gradient(x))
    except (jax.errors.TracerArrayConversionError, TypeError):
        return None


def _real(value: Any) -> bool:
    """Whether a permittivity or permeability is readable and real."""
    if isinstance(value, Blend | PermittivityLaw):
        return False
    read = _value(value)
    if read is None:
        return False
    if is_traced(value) and np.iscomplexobj(read):
        # A traced complex leaf has a derivative through its imaginary part
        # even where that part's value is zero, so it counts as lossy.
        return False
    return not (np.iscomplexobj(read) and np.any(read.imag != 0))


def lossless(material: Any) -> bool:
    """Whether a region's ``material`` dissipates nothing, from its values.

    No loss tangent or conductivity (a traced one counts as lossy: its
    derivative is not zero where its value is), a real permittivity and
    permeability, and no permittivity law or blend. A region without a
    material is vacuum.
    """
    if material is None:
        return True
    if getattr(material, "blend_ends", None) is not None:
        return False
    for name in ("tan_delta", "conductivity"):
        value = getattr(material, name, None)
        if value is not None and (is_traced(value) or np.any(np.asarray(value) != 0)):
            return False
    return all(
        _real(getattr(material, name))
        for name in ("eps_r", "mu_r")
        if getattr(material, name, None) is not None
    )


def check_magnetic_loss(model: Model, regions: dict[str, np.ndarray]) -> None:
    """Raise if a region has a complex ``mu_r``: magnetic loss is not heat here.

    Raises:
        NotImplementedError: Naming the region (also for a permeability law).
    """
    from gfem._engine.coefficients import refuse_mu_law

    for region in regions:
        # a law has a value at a frequency only, and a heat source has none
        refuse_mu_law(model.materials.get(region), "The heat source", region)
        mu = getattr(model.materials.get(region), "mu_r", None)
        read = None if mu is None else _value(mu)
        if read is not None and np.iscomplexobj(read) and np.any(read.imag != 0):
            raise NotImplementedError(
                f"Region {region!r} has a complex mu_r: magnetic loss is not "
                "turned into heat in this version, so its dissipated power would "
                "be missing. Model the loss as an electric one (a loss tangent "
                "or a conductivity), or give the region a real mu_r."
            )


def absorbed(
    field: Field, model: Model, regions: dict[str, np.ndarray]
) -> dict[str, jax.Array]:
    """The power each region of ``regions`` (name to its triangles) dissipates, W/m.

    Lossless regions are exactly 0.0.
    """
    lossy = {
        name: elements
        for name, elements in regions.items()
        if not lossless(model.materials.get(name))
    }
    out = {name: jnp.asarray(0.0, dtype=float) for name in regions}
    if not lossy:
        return out
    n = len(model.mesh.volume_elements)
    masks = {}
    for name, elements in lossy.items():
        mask = np.zeros(n, bool)
        mask[elements] = True
        masks[name] = mask
    inputs: dict[str, Any] = {}
    roles: dict[str, Role] = {}
    field_def = field_inputs(
        field,
        inputs,
        roles,
        lambda name: (
            Role(
                "read", NODES_2D_REASON, "the mesh node coordinates (field.mesh.nodes)"
            )
            if name == "nodes"
            else field_role(
                name,
                field,
                omega=FREQUENCY_REASON,
            )
        ),
    )
    model_def, _ = model_inputs(
        model, inputs, roles, lambda kind: _model_role(kind, tuple(masks))
    )
    kernel = _Absorbed2DKernel(
        roles=roles,
        field_def=field_def,
        model_def=model_def,
        masks=tuple(masks.values()),
        polarization=field.quantity,
        order=field.order,
    )
    values = measure(kernel, inputs)["power"]
    for i, name in enumerate(masks):
        out[name] = values[i]
    return out


def _model_role(kind: tuple[Any, ...], lossy: tuple[str, ...]) -> Role:
    """The role of a model leaf, by its `input_kind`."""
    if kind[0] == "nodes":
        return Role(
            "read", NODES_2D_REASON, "the mesh node coordinates (model.mesh.nodes)"
        )
    if kind[0] in ("material", "law"):
        rest = "".join(f".{k}" for k in kind[2:])
        described = f"model.materials[{kind[1]!r}]{rest}"
        if kind[1] in lossy:
            return Role("read", MATERIAL_REASON, described)
        return Role("unread", None, described)
    return Role("unread", None, "model." + ".".join(str(k) for k in kind))


class _Absorbed2DKernel(RoleKernel):
    """The power of each lossy region, ``(n,)``, and its pullback on the field."""

    name = "gfem.dissipated_power"

    def __init__(
        self,
        *,
        roles: dict[str, Role],
        field_def: tuple[Any, tuple[str, ...]],
        model_def: tuple[Any, tuple[str, ...]],
        masks: tuple[np.ndarray, ...],
        polarization: str,
        order: int,
    ) -> None:
        self.roles = roles
        self.field_def = field_def
        self.model_def = model_def
        self.masks = masks
        self.polarization = polarization
        self.order = order
        self.output_specs = {"power": jax.ShapeDtypeStruct((len(masks),), jnp.float64)}
        # the fluxes of the last design state and frequency
        self._cached: tuple[bytes, list[Any]] | None = None

    def _host(
        self, values: dict[str, np.ndarray]
    ) -> tuple[list[Any], np.ndarray, float]:
        """The regions' fluxes, the coefficients and the frequency."""
        pf = engine("power_flow")
        field = rebuild(self.field_def, values)
        model = rebuild(self.model_def, values)
        pf.check_nodes(field, model)
        omega = float(np.asarray(values["omega"]).real)
        key = design_key(values, self.model_def[1]) + np.float64(omega).tobytes()
        if self._cached is None or self._cached[0] != key:
            fluxes = [self._flux(model, mask) for mask in self.masks]
            self._cached = (key, fluxes)
        fluxes = self._cached[1]
        e = np.asarray(values["coefficients"])
        pf.check_size(e, fluxes[0].op, self.order)
        return fluxes, e, omega

    def _flux(self, model: Model, elements: np.ndarray) -> Any:
        """The flux of the region's pieces, every DOF in the test field."""
        pf = engine("power_flow")
        op = engine("driven2d").driven2d_operator(
            model,
            self.order,
            self.polarization,
            elements=elements,
            faces=np.zeros(len(model.mesh.surface_elements), bool),
        )
        return dataclasses.replace(
            pf.Flux(op=op, mask=np.ones(op.space.ndof, bool)),
            polarization=self.polarization,
        )

    def forward(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        fluxes, e, omega = self._host(values)
        return {"power": np.array([f.power(e, omega) for f in fluxes])}

    def backward(
        self,
        values: dict[str, np.ndarray],
        cotangents: dict[str, np.ndarray],
        wanted: tuple[str, ...],
    ) -> dict[str, np.ndarray]:
        if wanted != ("coefficients",):
            # the measure wrapper raised for the others
            raise NotImplementedError(f"no dissipated power gradient for {wanted}")
        fluxes, e, omega = self._host(values)
        ct = np.asarray(cotangents["power"], dtype=float)
        grad = np.zeros(e.shape, complex)
        for c, flux in zip(ct, fluxes, strict=True):
            if c:
                grad += c * flux.pullback(e, omega)
        return {"coefficients": grad}
