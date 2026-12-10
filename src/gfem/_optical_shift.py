"""Section, mode and sampling helpers shared by the optical shifts of a wave port.

A first-order shift of a port mode's effective index reads the mode once on
the port's section (the triangles of the port's surface and the
tetrahedra of the optical model behind them), weighs each triangle by the
mode at 1 W, and samples a perturbing field on the tetrahedra behind it.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants

from gfem._checks import is_traced
from gfem._materials import (
    Material,
    MaterialField,
    PermeabilityLaw,
    PermittivityLaw,
    _is_law_tuple,
)
from gfem.errors import NonDifferentiableError

if TYPE_CHECKING:
    from gfem.mesh import Mesh
    from gfem.model import Model


def _section(model: Model, port: Any) -> tuple[np.ndarray, np.ndarray]:
    """The gfem triangles of a wave port's section and the tetrahedra behind them.

    The triangles of the port's surface with the electromagnetic solve
    domain on exactly one side, as the port mode problem takes them.
    """
    mesh = model.mesh
    active = model._domain.active  # noqa: SLF001
    tag = mesh.region(port.surface).tag
    nb = np.asarray(mesh.triangle_neighbours)
    faces = np.flatnonzero(np.asarray(mesh.triangle_tags) == tag)
    side = (nb[faces] >= 0) & active[np.maximum(nb[faces], 0)]
    one = side.sum(axis=1) == 1
    faces, side = faces[one], side[one]
    tets = np.where(side[:, 0], nb[faces, 0], nb[faces, 1])
    return faces, tets


def _region_rows(mesh: Mesh, tets: np.ndarray) -> dict[str, np.ndarray]:
    """The positions in ``tets`` of each volume region's tetrahedra."""
    names = mesh._region_names()  # noqa: SLF001
    tags = np.asarray(mesh.tetrahedron_tags)[tets]
    return {names[int(t)]: np.flatnonzero(tags == t) for t in np.unique(tags)}


def _values(value: Any, pos: np.ndarray) -> Any:
    """A material value at element positions ``pos`` of its region."""
    if is_traced(value):
        arr = jnp.asarray(value)
        return jnp.broadcast_to(arr, pos.shape) if arr.ndim == 0 else arr[pos]
    arr = np.asarray(value)
    return np.broadcast_to(arr, pos.shape) if arr.ndim == 0 else arr[pos]


def _field_values(material: MaterialField, name: str, pos: np.ndarray) -> Any:
    """A material field's property on elements ``pos`` (``None``: unset or traced).

    A region-wide value (one value, or three principal values) stays whole.
    """
    value = getattr(material, name)
    if value is None or is_traced(value):
        return None
    arr = np.asarray(value)
    return arr if arr.ndim == material.has_principal_values(name) else arr[pos]


def _lossy(material: Material | MaterialField, pos: np.ndarray) -> str | None:
    """Which loss a region's material has on elements ``pos``, or ``None``."""
    if isinstance(material, Material):
        law = (
            "a permittivity law"
            if isinstance(material.eps_r, PermittivityLaw)
            or _is_law_tuple(material.eps_r)
            else "a permeability law (mu_r)"
            if isinstance(material.mu_r, PermeabilityLaw)
            else None
        )
        if law is not None:
            return law
        eps = None if is_traced(material.eps_r) else np.asarray(material.eps_r, complex)
        tan, sigma = (
            None if is_traced(v) else v
            for v in (material.tan_delta, material.conductivity)
        )
    else:
        if material.blend_ends is not None:
            return "a permittivity law (a density blend's end)"
        eps, tan, sigma = (
            _field_values(material, name, pos)
            for name in ("eps_r", "tan_delta", "conductivity")
        )
    if eps is not None and np.any(np.asarray(eps).imag != 0):
        return "a complex eps_r"
    if tan is not None and np.any(np.asarray(tan) != 0):
        return "a nonzero tan_delta"
    if sigma is not None and np.any(np.asarray(sigma) != 0):
        return "a nonzero conductivity"
    return None


def _traced_loss(material: Material | MaterialField) -> str | None:
    """Which traced loss a region's material has, or ``None``."""
    for name in ("tan_delta", "conductivity"):
        if is_traced(getattr(material, name, None)):
            return f"a traced {name}"
    if is_traced(material.eps_r) and jnp.iscomplexobj(material.eps_r):
        return "a traced complex eps_r"
    return None


def _section_lossy(model: Model, tets: np.ndarray) -> bool:
    """Whether a region behind the section's triangles has a loss.

    A complex ``eps_r``, a ``tan_delta`` or ``conductivity`` other than 0, a
    permittivity law, or one of these traced.
    """
    from gfem._engine.coefficients import refuse_mu_law

    mesh = model.mesh
    for region, at in _region_rows(mesh, tets).items():
        material = model.materials[region]
        # the shift reads one permeability per element, with no frequency
        refuse_mu_law(material, "A first-order shift of a section", region)
        pos = np.searchsorted(mesh.elements(region), tets[at])
        if _lossy(material, pos) is not None or _traced_loss(material) is not None:
            return True
    return False


@dataclasses.dataclass(frozen=True, eq=False)
class _Sampling:
    """Where a shift trace samples a field: tetrahedra of the optical mesh."""

    mesh: Any
    tetrahedra: np.ndarray
    port: str


def _frequency(frequency: Any, owner: str) -> float:
    if np.ndim(frequency) != 0:
        raise ValueError(
            f"{owner} takes one frequency, got "
            f"{np.size(frequency)} values: call it once per frequency in a loop."
        )
    if is_traced(frequency):
        raise TypeError(
            f"{owner}: the frequency is a fixed number, not a differentiable input."
        )
    f = float(frequency)
    if not (math.isfinite(f) and f > 0):
        raise ValueError(f"{owner}: frequency must be > 0 Hz, got {f}.")
    return f


def _wave_port(model: Model, port: str) -> Any:
    from gfem._sweep.port_mode import _wave_port as find

    return find(model, port)


def _check_model(model: Any, owner: str) -> None:
    from gfem.model import Model

    if not isinstance(model, Model):
        raise TypeError(f"{owner} needs a gfem.Model, got {type(model).__name__}.")


@dataclasses.dataclass(frozen=True, eq=False)
class _Request:
    """What a shift asks of its port mode: the port, the frequency, the mode.

    ``mode`` is the mode number (``None``: the port's own), or the
    `gfem.PortModeResult` the caller solved.
    """

    port: str
    frequency: float
    mode: Any


def _request(owner: str, port: Any, frequency: Any, mode: Any) -> _Request:
    """The port, frequency and mode of a shift, from its arguments.

    With a `gfem.PortModeResult` as ``mode``, ``port`` and ``frequency`` may be
    left out (the result's are taken) and must equal the result's when given.

    Raises:
        TypeError: ``port`` or ``frequency`` is missing beside an int or
            ``None`` ``mode``.
        ValueError: A ``port`` or ``frequency`` differs from the result's, the
            result has not one frequency row, or a frequency is malformed.
        NotImplementedError: The result is a bent mode.
    """
    from gfem._mode_overlap import refuse_bend
    from gfem.results import PortModeResult

    if not isinstance(mode, PortModeResult):
        for name, value in (("port", port), ("frequency", frequency)):
            if value is None:
                raise TypeError(
                    f"{owner}: {name} is needed unless mode is a "
                    "gfem.PortModeResult (which carries its own)."
                )
        return _Request(port, _frequency(frequency, owner), mode)
    rows = np.atleast_1d(np.asarray(mode.frequency, float))
    if rows.size != 1:
        raise ValueError(
            f"{owner}: the mode result has {rows.size} frequency rows; a shift "
            "weighs one: solve gfem.PortMode at one frequency."
        )
    refuse_bend(owner, mode)
    if port is not None and port != mode.port:
        raise ValueError(
            f"{owner}: port {port!r} is not the mode result's port {mode.port!r}."
        )
    own = float(rows[0])
    if frequency is not None and _frequency(frequency, owner) != own:
        raise ValueError(
            f"{owner}: frequency {frequency!r} Hz is not the mode result's "
            f"frequency {own!r} Hz."
        )
    return _Request(mode.port, own, mode)


_LOSSLESS = (
    "{owner}: the first-order shift weighs the mode of a lossless section, which "
    "has no derivative with respect to region {region!r}'s {name}. Wrap it in "
    "jax.lax.stop_gradient to use its value without its derivative."
)
_SOLVED_OUTSIDE = (
    "{owner}: region {region!r}'s {name} is computed inside jax.grad, but the "
    "mode result was solved with constants: its field carries no derivative "
    "with respect to it and the gradient would miss the mode's. Solve the mode "
    "with gfem.solve on the model passed here, inside the function."
)


def _check_traced_materials(
    model: Model,
    tets: np.ndarray,
    owner: str,
    *,
    solved_inside: bool,
    allow_loss: bool = False,
) -> None:
    """Refuse the traced inputs of a section the first-order weights cannot follow.

    A traced ``tan_delta``, ``conductivity`` or complex ``eps_r`` of a region of
    the section raises: the weights are those of a lossless mode. With
    ``solved_inside`` False (a mode result with a concrete field), a traced
    ``eps_r`` or ``mu_r`` raises too: the field carries no derivative with
    respect to it.

    Raises:
        NonDifferentiableError: As above.
    """
    for region in _region_rows(model.mesh, tets):
        material = model.materials[region]
        for name in ("tan_delta", "conductivity", "eps_r", "mu_r"):
            value = getattr(material, name, None)
            if value is None or not is_traced(value):
                continue
            lossy = name in ("tan_delta", "conductivity") or (
                name == "eps_r" and jnp.iscomplexobj(value)
            )
            if lossy and not allow_loss:
                raise NonDifferentiableError(
                    _LOSSLESS.format(owner=owner, region=region, name=name)
                )
            if not solved_inside:
                raise NonDifferentiableError(
                    _SOLVED_OUTSIDE.format(owner=owner, region=region, name=name)
                )


_BOUNDARY_OUTSIDE = (
    "{owner}: the {kind} {name!r} has a value computed inside jax.grad, but "
    "the mode result was solved with constants: its field carries no "
    "derivative with respect to it and the gradient would miss the mode's. "
    "Solve the mode with gfem.solve on the model passed here, inside the "
    "function."
)


def _check_traced_boundaries(model: Model, owner: str) -> None:
    """Refuse a traced boundary or port input beside a mode result of concrete field.

    The port mode reads the sheet fills and values of the model's boundaries
    and ports; a field solved with constants carries no derivative with
    respect to them.

    Raises:
        NonDifferentiableError: A boundary or port of the model has a traced
            leaf.
    """
    for kind, items in (("boundary", model.boundaries), ("port", model.ports)):
        for item in items:
            if is_traced(item):
                name = getattr(item, "name", None) or getattr(item, "surface", None)
                raise NonDifferentiableError(
                    _BOUNDARY_OUTSIDE.format(
                        owner=owner,
                        kind=f"{kind} {type(item).__name__}",
                        name=name,
                    )
                )


def _refuse_blend_end(
    material: Material | MaterialField, owner: str, port: str, region: str
) -> None:
    """Refuse a coupling region that is a density blend with a law end.

    The port mode reads the blend's own permittivity, which has no complex
    value to perturb here.

    Raises:
        NotImplementedError: As above.
    """
    if isinstance(material, MaterialField) and material.blend_ends is not None:
        raise NotImplementedError(
            f"{owner}: region {region!r} of wave port {port!r}'s section carries "
            "the coupling and is a density blend with a permittivity-law end "
            "(MaterialField.interpolate), which has no permittivity of its own "
            "to perturb. Give the coupling elements a region of their own with a "
            "constant gfem.Material."
        )


def _coupling_lossy(material: Material | MaterialField, pos: np.ndarray) -> bool:
    """Whether a coupling region has a loss on elements ``pos``.

    A blend's end is refused earlier by `_refuse_blend_end`; the blend
    has no region value to read here, so it counts as lossy.
    """
    if isinstance(material, MaterialField) and material.blend_ends is not None:
        return True
    return (_lossy(material, pos) or _traced_loss(material)) is not None


def _complex_principal(
    material: Material | MaterialField, pos: np.ndarray, frequency: float
) -> Any:
    r"""A region's complex permittivity on elements ``pos``, the port mode's own.

    :math:`\tilde\varepsilon = \varepsilon_r(1 - i\tan\delta) -
    i\sigma/(\omega\varepsilon_0)` per principal value (:math:`e^{+i\omega t}`):
    the loss-tangent form the port mode reads, plus its conductivity term; a
    permittivity law is evaluated at ``frequency``. Built in JAX from the
    leaves, so a traced loss differentiates. ``(n,)`` for a scalar, ``(n, 3)``
    for principal values.
    """
    n = len(pos)
    omega = 2 * math.pi * frequency
    if isinstance(material, Material):
        eps = material.eps_r
        if isinstance(eps, PermittivityLaw):
            eps = eps(frequency)
        elif _is_law_tuple(eps):
            # a law per principal axis: each at ``frequency``, as the port mode
            eps = jnp.stack(
                [
                    jnp.asarray(e(frequency) if isinstance(e, PermittivityLaw) else e)
                    for e in eps
                ]
            )
        eps = jnp.asarray(1.0 if eps is None else eps)
        tan = jnp.real(
            jnp.asarray(0.0 if material.tan_delta is None else material.tan_delta)
        )
        sigma = jnp.real(
            jnp.asarray(0.0 if material.conductivity is None else material.conductivity)
        )
        out = eps * (1 - 1j * tan) - 1j * sigma / (omega * scipy.constants.epsilon_0)
        return jnp.broadcast_to(out, (n, *out.shape))
    if material.axes is not None:
        from gfem._materials import field_principal_values

        eps, tan, sigma = (
            jnp.asarray(field_principal_values(material, name, pos))
            for name in ("eps_r", "tan_delta", "conductivity")
        )
    else:
        eps, tan, sigma = (
            jnp.asarray(_values(value, pos)) if value is not None else 0.0
            for value in (
                1.0 if material.eps_r is None else material.eps_r,
                material.tan_delta,
                material.conductivity,
            )
        )
    return eps * (1 - 1j * jnp.real(tan)) - 1j * jnp.real(sigma) / (
        omega * scipy.constants.epsilon_0
    )


def _index(
    material: Material | MaterialField, pos: np.ndarray, frequency: float
) -> Any:
    r""":math:`n_0 = \sqrt{\mathrm{Re}\,\varepsilon_r}` of elements ``pos`` of a region.

    The material of an isotropic carrying region: a traced `gfem.MaterialField`
    value differentiates. A lossy region gives the complex
    :math:`\tilde n_0 = \sqrt{\tilde\varepsilon}` (principal root,
    :math:`\mathrm{Im} \le 0`) of its permittivity at that frequency; a lossless
    one keeps the real index.
    """
    if _coupling_lossy(material, pos):
        return jnp.sqrt(_complex_principal(material, pos, frequency))
    eps = 1.0 if material.eps_r is None else material.eps_r
    return jnp.sqrt(jnp.real(jnp.asarray(_values(eps, pos))))


@dataclasses.dataclass(frozen=True, eq=False)
class _Read:
    """What `_waves` needs of a reader: the section's elements, no layer ones."""

    cells: np.ndarray
    keep: np.ndarray


def _read(
    model: Model,
    section: Any,
    frequency: Any,
    port: str,
    owner: str,
    *,
    pml: bool = False,
) -> _Read:
    """The section's owner elements and the mask of those outside a layer.

    With ``pml`` the mask keeps the elements of a layer too.
    """
    del frequency, port, owner
    from gfem._mode_overlap import _elements
    from gfem._pml import layer_tetrahedra

    cells, _ = _elements(model, section)
    layer = (
        layer_tetrahedra(model.mesh, model.pml)
        if len(section.normal) == 3 and not pml
        else None
    )
    return _Read(cells, np.ones(len(cells), bool) if layer is None else ~layer[cells])


def _mode_weights(
    model: Model,
    port: str,
    frequency: float,
    mode: Any,
    faces: np.ndarray,
    *,
    tensor: bool = False,
    owner: str = "the optical shift",
    pml: bool = False,
    lossy: bool = False,
    _unconjugated: bool = False,
    comm: Any = None,
) -> tuple[int, jax.Array, jax.Array, float]:
    r"""The port's mode on ``model`` and its first-order weight per section triangle.

    The mode is solved by `gfem.solve` (``gfem.PortMode``) or taken from a
    result, and the weights are formed in JAX from its degree-:math:`4p`
    quadrature columns, so they differentiate with the mode's field, the
    materials it reads and the section's nodes. A triangle on a perfectly
    matched layer weighs zero, unless ``pml``.

    Args:
        model: The optical model.
        port: The wave port's name.
        frequency: The frequency, Hz.
        mode: The mode number, ``None`` for the port's, or a solved
            `gfem.PortModeResult` (of this model, one frequency).
        faces: The gfem triangles of the port's section, the order of the
            weights.
        tensor: The real symmetric 3x3 weight
            :math:`W_t = \tfrac{c\varepsilon_0}{4}\mathrm{Re}\int_t E_0E_0^H\,dA`
            (global frame) instead of its trace
            :math:`u_t = \tfrac{c\varepsilon_0}{4}\int_t |E_0|^2\,dA`, the
            energy weight: the shift's scalar weight is :math:`2 n_{0,t} u_t`.
        owner: The caller's name, for the messages.
        pml: Whether the triangles on a perfectly matched layer weigh as the
            others (the optomechanical overlap's convention) instead of zero.
        lossy: The section is lossy (`_section_lossy`): the weights are the
            unconjugated reciprocity ones
            :math:`W_t = \tfrac{c\varepsilon_0}{4}\,\mathrm{sym}\int_t
            \tilde E_0 E_0^{\mathsf T}\,dA\,/N` with
            :math:`\tilde E = E - 2(E\cdot n)\,n` and
            :math:`N = \tfrac12\int (E\times H)\cdot n\,dA` (unconjugated, the
            whole section), complex, and ``n_eff`` is complex. A traced loss
            of a section region is allowed; traced node coordinates, ``mu_r``
            or ``axes`` raise.
        comm: The communicator the mode is solved on, ``None`` for the
            launcher's; a ``mode`` result is not solved again.

    Returns:
        The mode number, ``n_eff``, the weights (``(n_tri,)`` :math:`u_t` or
        ``(n_tri, 3, 3)`` :math:`W_t`, in the order of ``faces``) and ``k0``
        (1/m).

    Raises:
        NonDifferentiableError: A traced loss of a section region (without
            ``lossy``), or a traced ``eps_r`` or ``mu_r``, boundary or port
            input with a mode result of concrete field; with ``lossy``, traced
            node coordinates, ``mu_r`` or ``axes``.
        RuntimeError: The port's section is not the one of ``faces``.
    """
    from gfem._mode_overlap import _waves
    from gfem.problems import PortMode
    from gfem.results import PortModeResult
    from gfem.solve import solve

    _, tets = _section(model, _wave_port(model, port))
    given = isinstance(mode, PortModeResult)
    # the field's own data: the staged `_vector` of a constant field is traced
    # under jax.jit too
    solved_inside = False
    if isinstance(mode, PortModeResult):
        field = mode.e_field
        solved_inside = is_traced(
            field._vector if field._vector is not None else field._data()  # noqa: SLF001
        )
    _check_traced_materials(
        model, tets, owner, solved_inside=solved_inside or not given, allow_loss=lossy
    )
    if given and not solved_inside:
        _check_traced_boundaries(model, owner)
    result = (
        mode if given else solve(model, PortMode(port, frequency, mode=mode), comm=comm)
    )
    if is_traced(result.frequency):
        # a solve under a traced input returns its frequency traced as well;
        # the section's frequency is the request's, a constant of the shift
        result = dataclasses.replace(result, frequency=np.array([float(frequency)]))
    waves = _waves(model, result, owner, functools.partial(_read, pml=pml), shape=True)
    e = waves.row(waves.vectors[0])
    c_eps0 = scipy.constants.c * scipy.constants.epsilon_0
    if lossy or _unconjugated:
        from gfem._engine.junction import reciprocity_norm

        # the backward mode of a section mirror-symmetric in z: the normal
        # component changes sign
        normal = jnp.asarray(waves.section.frame[2])
        backward = e - 2 * (e @ normal)[..., None] * normal
        weights = c_eps0 / 4 * jnp.einsum("eq,eqi,eqj->eij", waves.weights, backward, e)
        weights = (weights + jnp.swapaxes(weights, 1, 2)) / 2
        weights = weights / reciprocity_norm(model, result, waves.vectors[0], owner)
    else:
        weights = (
            c_eps0 / 4 * jnp.einsum("eq,eqi,eqj->eij", waves.weights, e, jnp.conj(e))
        )
        weights = jnp.real(weights)
        weights = (weights + jnp.swapaxes(weights, 1, 2)) / 2
    # the section's triangles in the order of `faces`
    own = np.asarray(waves.section.faces)
    order = np.argsort(own)
    where = order[np.minimum(np.searchsorted(own, faces, sorter=order), len(own) - 1)]
    if not np.array_equal(own[where], faces):  # pragma: no cover
        raise RuntimeError("the port section's triangles changed")
    if not np.array_equal(np.asarray(waves.materials.cells)[where], tets):
        raise RuntimeError("the port section's tetrahedra changed")  # pragma: no cover
    weights = weights[where]
    if not tensor:
        weights = jnp.trace(weights, axis1=1, axis2=2)
    k0 = 2 * math.pi * frequency / scipy.constants.c
    n_eff = jnp.asarray(result.gamma)[0] / (1j * k0)
    if not lossy:
        n_eff = jnp.real(n_eff)
    return int(result.mode), n_eff, weights, k0
