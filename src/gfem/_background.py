r"""The background stack: the planar layers an incident field solves.

Declared on the model (``Model(background=...)``): every source of a problem
and every measurement that needs the exterior medium read the same stack.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np

from gfem._adjoint.solve_vjp import MODEL_VALUE_CHECKS
from gfem._checks import is_traced, static_float
from gfem._materials import (
    Material,
    MaterialField,
    PermeabilityLaw,
    PermittivityLaw,
)
from gfem._pytree import readonly, register_fields

__all__ = [
    "Background",
    "lossless",
    "plane_inputs",
    "planes_from",
    "traced_planes",
]


def _layer(value: Any, k: int) -> Material:
    head = f"Background layer {k}"
    if isinstance(value, MaterialField):
        raise NotImplementedError(
            f"{head} is a MaterialField; the background stack's layers are "
            "constant. Give it a Material; a varying material belongs to the "
            "scatterer, in the model's materials."
        )
    if not isinstance(value, Material):
        raise TypeError(
            f"Background layers are gfem.Material values, from bottom to top; "
            f"{head.lower()} is a {type(value).__name__}."
        )
    if isinstance(value.eps_r, PermittivityLaw):
        raise NotImplementedError(
            f"{head} has a permittivity law; the background stack's layers are "
            "constant. Give it the constant permittivity of the band."
        )
    if isinstance(value.mu_r, PermeabilityLaw):
        raise NotImplementedError(
            f"{head} has a permeability law (mu_r); the background stack's layers "
            "are constant. Give it the constant permeability of the band."
        )
    if not value.isotropic:
        raise NotImplementedError(
            f"{head} is anisotropic; the background stack's layers are "
            "isotropic. An anisotropic material belongs to the scatterer, in "
            "the model's materials."
        )
    return value


@dataclasses.dataclass(frozen=True, init=False, eq=False)
class Background:
    r"""The planar layers, constant and isotropic, whose solution is the incident field.

    The layers are normal to :math:`z`, from bottom (:math:`-z`) to top
    (:math:`+z`), separated by the planes ``interfaces``; the bottom and top
    layers extend to infinity, unless a PEC ground plane at
    :math:`z = z_g` ends the stack below. One `Material` and no interfaces
    is a homogeneous background. ``Model(background=material)`` is
    shorthand for ``Model(background=gfem.Background(material))``.

    An incident field (`PlaneWave`, `GaussianBeam`, `IncidentField`) is the
    field of its source in this stack alone; where the model's material
    differs from the stack at the same height is the scatterer. gfem
    computes a plane wave's field in the stack itself, per frequency, angle
    and polarization, reflected and transmitted waves included.

    The mesh is matched to the stack at `gfem.solve`, element by element:
    no tetrahedron may cross a stack plane, each takes the layer at its
    centroid, and it belongs to the background when its region's material
    equals that layer's (pass the same `Material` to both), to the
    scatterer otherwise. The perfectly matched layer's regions follow the
    same rule, so they are split at the planes and carry the stack's
    materials; one that does not is a scatterer in the layer, refused under
    a plane wave. A ground plane needs an exterior `gfem.PEC` face on that
    plane under the physical region, and a plane wave from above.

    The planes' heights are differentiable inputs of a `gfem.Driven` solve
    with `PlaneWave` sources: :math:`dJ/dz_i` is the derivative of the
    incident field in the stack plus that of the mesh nodes, so the mesh
    must move with the planes it lies on. Build the moved mesh and the moved
    stack from the same parameter, the nodes of each moving plane (and
    anything riding on it) carried by :math:`\delta z_i\,\hat z` and the
    other planes' nodes held (a node map such as
    ``mesh.with_nodes(x0 + t * v)``); a mesh that does not follow a moved
    plane crosses it, and the solve refuses it once the planes are concrete.
    A gradient by a plane on the mesh's faces with the nodes held raises
    `gfem.NonDifferentiableError` in the backward pass; a plane off the mesh
    moves no node and needs no map.

    Example:
        Silicon on a 2 µm buried oxide over a silicon substrate, under air::

            stack = gfem.Background(
                [si, oxide, si, air], interfaces=[-2e-6, 0.0, 220e-9]
            )
            model = gfem.Model(mesh, materials=..., pml=..., background=stack)

    Args:
        layers: One `Material`, or a sequence of them from bottom to top:
            constant, isotropic, possibly lossy.
        interfaces: The :math:`z` of the planes between the layers, m,
            ascending, one fewer than the layers. Kept as a read-only array
            of floats, or ``()`` for one layer.
        ground: The :math:`z` of a PEC ground plane ending the bottom layer,
            m, below the lowest interface; ``None``: the bottom layer extends
            to :math:`z = -\infty`.

    Raises:
        TypeError: A layer is not a `Material`.
        ValueError: No layer, a count of interfaces that is not one fewer
            than the layers, interfaces that are not finite or do not
            ascend, or a ground plane that is not finite or not below them.
            Inside `jax.grad`, `jax.jit` or `jax.vmap` only the count is
            checked here; the values are checked by the solve that reads
            them.
        NotImplementedError: A layer is a `MaterialField`, has a
            `PermittivityLaw`, or is anisotropic.
    """

    layers: tuple[Material, ...]
    interfaces: Any
    ground: Any

    def __init__(
        self,
        layers: Material | Sequence[Material],
        *,
        interfaces: Any = (),
        ground: Any = None,
    ) -> None:
        """Validate and normalize (see the class docstring)."""
        items = (
            tuple(layers)
            if isinstance(layers, Sequence) and not isinstance(layers, str)
            else (layers,)
        )
        if not items:
            raise ValueError("A Background needs at least one layer.")
        items = tuple(_layer(m, k) for k, m in enumerate(items))
        planes = _planes(interfaces)
        n = len(items)
        if len(planes) != n - 1:
            layer = "layer needs" if n == 1 else "layers need"
            plural = "interface" if n == 2 else "interfaces"
            shown = planes if is_traced(planes) else tuple(planes.tolist())
            raise ValueError(
                f"{n} {layer} {n - 1} {plural} between them, got "
                f"{len(planes)}: {shown}."
            )
        z_g = _ground(ground)
        check_values(planes, z_g)
        if not is_traced(planes):
            planes = readonly(planes) if len(planes) else ()
        object.__setattr__(self, "layers", items)
        object.__setattr__(self, "interfaces", planes)
        object.__setattr__(self, "ground", z_g)

    def _key(self) -> tuple | None:
        """The value compared and hashed, ``None`` while a plane is traced."""
        if is_traced((self.interfaces, self.ground)):
            return None
        planes = tuple(float(z) for z in np.asarray(self.interfaces, float).ravel())
        ground = None if self.ground is None else float(self.ground)
        return (self.layers, planes, ground)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Background):
            return NotImplemented
        if self is other:
            return True
        mine, theirs = self._key(), other._key()
        return mine is not None and mine == theirs

    def __hash__(self) -> int:
        key = self._key()
        return id(self) if key is None else hash(key)

    def __repr__(self) -> str:
        layers = (
            repr(self.layers[0]) if len(self.layers) == 1 else repr(list(self.layers))
        )
        key = self._key()
        planes = self.interfaces if key is None else key[1]
        ground = self.ground if key is None else key[2]
        interfaces = f", interfaces={planes!r}" if len(self.interfaces) else ""
        ground_text = "" if ground is None else f", ground={ground!r}"
        return f"Background({layers}{interfaces}{ground_text})"


register_fields(Background, ("interfaces", "ground"))


def _planes(interfaces: Any) -> Any:
    """``interfaces`` as a 1-D float array: NumPy, or JAX while traced."""
    try:
        if is_traced(interfaces):
            return jnp.reshape(jnp.asarray(interfaces, float), (-1,))
        return np.asarray(interfaces, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        raise ValueError(
            f"Background.interfaces must be z values in m, got {interfaces!r}."
        ) from None


def _ground(ground: Any) -> Any:
    """``ground`` as a float, a traced scalar or ``None``."""
    if ground is None:
        return None
    if is_traced(ground):
        z_g = jnp.asarray(ground, float)
        if z_g.shape != ():
            raise ValueError(
                f"Background.ground must be one z value in m, got shape {z_g.shape}."
            )
        return z_g
    return static_float(ground, "Background.ground", "")


def check_values(planes: Any, ground: Any) -> None:
    """The planes' value checks, on the concrete ones (traced ones pass).

    Raises:
        ValueError: Interfaces that are not finite or do not ascend, or a
            ground plane that is not finite or not below them.
    """
    if not is_traced(planes):
        planes = np.asarray(planes, float).reshape(-1)
        if not np.isfinite(planes).all():
            raise ValueError(
                f"Background.interfaces must be finite, got {tuple(planes.tolist())}."
            )
        if (np.diff(planes) <= 0).any():
            raise ValueError(
                "Background.interfaces must ascend, from the bottom layer up, got "
                f"{tuple(planes.tolist())}."
            )
    if ground is None or is_traced(ground):
        return
    z_g = float(ground)
    if not math.isfinite(z_g):
        raise ValueError(f"Background.ground must be finite, got {z_g}.")
    if not is_traced(planes) and len(planes) and z_g >= planes[0]:
        raise ValueError(
            f"Background.ground at z = {z_g} m must lie below the lowest "
            f"interface, z = {planes[0]} m: it ends the bottom layer."
        )


def _check_model(model: Any) -> None:
    """`check_values` on a model's background, on the host's concrete planes."""
    background = getattr(model, "background", None)
    if background is not None:
        check_values(background.interfaces, background.ground)


MODEL_VALUE_CHECKS.append(_check_model)


def traced_planes(background: Background | None) -> bool:
    """Whether a stack plane (an interface or the ground) is a JAX tracer."""
    return background is not None and is_traced(
        (background.interfaces, background.ground)
    )


#: The names of a stack's planes among a host kernel's inputs.
INTERFACES_INPUT = "incident.interfaces"
GROUND_INPUT = "incident.ground"


def plane_inputs(background: Background | None) -> dict[str, Any]:
    """The planes of a layered stack, named as a host kernel's inputs.

    The interfaces (when there are any) and the ground plane (when there is
    one), as they are: JAX tracers while traced. Empty for a homogeneous
    background or none, whose field reads no plane.
    """
    if background is None or not (
        len(background.layers) > 1 or background.ground is not None
    ):
        return {}
    inputs: dict[str, Any] = {}
    if len(background.interfaces):
        inputs[INTERFACES_INPUT] = background.interfaces
    if background.ground is not None:
        inputs[GROUND_INPUT] = background.ground
    return inputs


def planes_from(background: Background | None, values: dict[str, Any]) -> Any:
    """``background`` with the planes ``values`` name (`plane_inputs`) on the host."""
    if background is None or not plane_inputs(background):
        return background
    interfaces = (
        np.asarray(values[INTERFACES_INPUT], float)
        if INTERFACES_INPUT in values
        else ()
    )
    ground = values.get(GROUND_INPUT)
    return Background(
        background.layers,
        interfaces=interfaces,
        ground=None if ground is None else float(np.asarray(ground)),
    )


def lossless(material: Material) -> bool:
    """Whether ``material`` has neither ``tan_delta`` nor ``conductivity``."""
    return not np.any(material.tan_delta) and not np.any(material.conductivity)


def background_of(value: Any) -> Background | None:
    """``Model(background=...)`` as a `Background`, or ``None``."""
    if value is None or isinstance(value, Background):
        return value
    return Background(value)
