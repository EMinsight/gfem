r"""The far field of a solved field: a reciprocity integral over an element layer.

The host kernel of `gfem.far_field`. With :math:`\chi` the P1 nodal
indicator of a side (1 on the nodes of its elements, 0 elsewhere) and
:math:`w = \hat q\,e^{ik\hat r\cdot r}` the plane wave arriving from
:math:`\hat r` (:math:`\hat q \perp \hat r`), every field that solves the
source-free equations of a homogeneous medium where :math:`\nabla\chi \ne 0`
has the far-field amplitude

.. math::

    \hat q\cdot F(\hat r) = \frac{1}{4\pi}\int_L \Big[
        E\cdot(\nabla\chi\times\nabla\times w)
        + (\nabla\times E)\cdot(\nabla\chi\times w)\Big]\,dV,

the Stratton-Chu surface integral averaged over the level sets of
:math:`\chi`. :math:`L` is the element layer where :math:`\chi` varies:
the elements just outside the side. It needs no surface, normals or face
traces, and it reads the field where it is smooth, inside elements.

By default the side is every physical element (outside the perfectly
matched layer) with no vertex on the layer or on an `gfem.Absorbing` face,
so that :math:`L` is the truncation layer, the physical elements touching
the truncation.

A ground plane, a flat exterior face that is PEC or PMC wherever :math:`L`
meets it, adds the mirrored plane wave to :math:`w`, so that :math:`w` meets
the wall's condition (image theory) and the wall adds no surface term.

The declared symmetry planes of a model (`gfem.SymmetryPlane`) are such walls
for the meshed part only: the device continues on their far side. The test
field is then summed over the :math:`2^n` reflections :math:`g` of the planes
(and the ground plane, which joins them) with the sign :math:`\sigma_g` of
the product of their walls (:math:`-1` PEC, :math:`+1` PMC), and the integral
over the meshed layer is the full device's amplitude in every direction.

On straight-sided elements a field of fixed coefficients moves with the
nodes covariantly (:math:`E = J^{-T}\hat E`, :math:`\nabla\times E =
J\hat\nabla\times\hat E/\det J`), so the amplitude is a closed-form
function of the layer's node coordinates at fixed reference values:
`amplitudes` is written in `jax.numpy` and differentiated by `jax.vjp`
for both the field and the node coordinates.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
import scipy.constants as const

from gfem._background import lossless, traced_planes
from gfem._boundaries import (
    PEC,
    PMC,
    Absorbing,
    Conductor,
    FloquetPort,
    Impedance,
    LumpedPort,
    WavePort,
    surfaces_of,
)
from gfem._checks import is_traced
from gfem._engine import power_flow as pf
from gfem._engine import probe
from gfem._engine.incident import (
    Faces,
    check_stack,
    layer_regions,
    one_medium,
    region_of,
    scatterer_elements,
    stack_layers,
)
from gfem._engine.sides import selection
from gfem._materials import MaterialField
from gfem._symmetry import is_pec
from gfem._transfer_matrix import PartialWaves, number
from gfem._truncation import truncation
from gfem.mesh import Mesh

if TYPE_CHECKING:
    from gfem._background import Background
    from gfem._engine.sides import SideSpec
    from gfem._field import Field
    from gfem.model import Model

__all__ = [
    "Ground",
    "Layer",
    "LayerWalls",
    "amplitudes",
    "check_enclosed",
    "declared_planes",
    "directions",
    "exterior_layer",
    "jacobians",
    "layer_walls",
    "rule",
    "stack_amplitudes",
]

#: The boundaries and ports the side must hold, clear of the far-field layer
#: (an `Absorbing` face is the truncation itself).
_ENCLOSED = (Conductor, Impedance, PEC, PMC, LumpedPort, WavePort, FloquetPort)
#: Directions per chunk of the dense phase product (bounds its memory).
_CHUNK = 64
#: A ground plane's vertices lie on one plane to this share of the mesh extent.
_FLAT = 1e-9


@dataclasses.dataclass(frozen=True, eq=False)
class Ground:
    """A flat PEC or PMC exterior face the far-field layer meets.

    Attributes:
        point: A point of the plane, m.
        normal: Its unit normal, pointing into the solve domain.
        sign: -1 for a perfect conductor (the image of a tangential test
            field is opposite), +1 for a perfect magnetic wall.
        kind: ``"PEC"`` or ``"PMC"``.
    """

    point: np.ndarray
    normal: np.ndarray
    sign: int
    kind: str


@dataclasses.dataclass(frozen=True, eq=False)
class Layer:
    """The far-field layer of a side: topology, medium and ground plane.

    Attributes:
        chi: The side's P1 indicator, one value per node.
        tetrahedra: The layer's tetrahedra (where ``chi`` varies).
        inside: The tetrahedra with ``chi = 1`` on every vertex, one
            boolean per tetrahedron: the side whose power flow is the
            radiated power.
        eps_r: The exterior medium's relative permittivity.
        mu_r: The exterior medium's relative permeability.
        ground: The ground plane, or ``None``. Over a stack it only
            serves to refuse directions below it: the stack's own field
            already meets the wall.
        planes: The model's declared symmetry planes (`declared_planes`),
            each a `Ground` whose images complete the test field; empty for
            a model without planes.
        stack: The layered background, or ``None`` on a homogeneous one
            (one layer, with or without a ground plane): then the plane
            wave test field is the one of that medium.
        layer_of: The stack layer of each tetrahedron of ``tetrahedra``;
            ``None`` without a stack.
    """

    chi: np.ndarray
    tetrahedra: np.ndarray
    inside: np.ndarray
    eps_r: float
    mu_r: float
    ground: Ground | None
    stack: Background | None = None
    layer_of: np.ndarray | None = None
    planes: tuple[Ground, ...] = ()

    @property
    def index(self) -> float:
        """The exterior medium's refractive index (the top layer's over a stack)."""
        return math.sqrt(self.eps_r * self.mu_r)

    def impedance(self, rhat: np.ndarray) -> np.ndarray:
        r"""The wave impedance of the half-space each direction points into, ohm.

        ``rhat`` is ``(n, 3)``. A direction with :math:`\hat r_z \ge 0` reads
        the top layer, the others the bottom one; a homogeneous background has
        one medium in both.
        """
        eta0 = const.mu_0 * const.c
        top = eta0 * math.sqrt(self.mu_r / self.eps_r)
        if self.stack is None:
            return np.full(len(rhat), top)
        bottom = self.stack.layers[0]
        low = eta0 * math.sqrt(number(bottom.mu_r) / number(bottom.eps_r))
        return np.where(rhat[:, 2] >= 0, top, low)


def rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    """The layer's quadrature: barycentric points and weights summing to 1.

    Degree :math:`2p + 4`: the field times a plane wave is no polynomial, and
    this degree put the transform's error under the field's at orders 1-3.
    """
    return probe.tetrahedron_rule(2 * order + 4)


def located(layer: Layer, bary: np.ndarray) -> probe.Located:
    """The quadrature points of the layer, tetrahedron-major."""
    n = len(layer.tetrahedra)
    return probe.Located(
        tetrahedra=np.repeat(layer.tetrahedra, len(bary)),
        barycentric=np.tile(bary, (n, 1)),
    )


def directions(theta: np.ndarray, phi: np.ndarray) -> tuple[np.ndarray, ...]:
    r""":math:`\hat r`, :math:`\hat\theta`, :math:`\hat\phi`, each ``(n, 3)``."""
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    rhat = np.stack([st * cp, st * sp, ct], axis=-1)
    that = np.stack([ct * cp, ct * sp, -st], axis=-1)
    phat = np.stack([-sp, cp, np.zeros_like(phi)], axis=-1)
    return rhat, that, phat


# --- the amplitude ----------------------------------------------------------------


def jacobians(corners: Any) -> Any:
    """``J[t][:, i] = X_i - X_3``: the map from the first three barycentrics."""
    return jnp.stack([corners[:, i] - corners[:, 3] for i in range(3)], axis=-1)


def reference_values(corners: Any, e: Any, curl: Any) -> tuple[Any, Any]:
    r"""The covariant reference values of ``e`` and ``curl`` at each point.

    :math:`\hat E = J^T E` and :math:`\hat\nabla\times\hat E = \det J\,J^{-1}
    \nabla\times E`, ``(n_tets, n_points, 3)`` from ``(n_tets * n_points,
    3)``: what stays fixed when the nodes move at fixed coefficients.
    """
    jac = jacobians(corners)
    det = jnp.linalg.det(jac)
    e = e.reshape(len(corners), -1, 3)
    curl = curl.reshape(len(corners), -1, 3)
    e_ref = jnp.einsum("tji,tpj->tpi", jac, e)
    c_ref = det[:, None, None] * jnp.einsum("tij,tpj->tpi", jnp.linalg.inv(jac), curl)
    return e_ref, c_ref


def _moments(
    corners: Any,
    e_ref: Any,
    c_ref: Any,
    *,
    chi: np.ndarray,
    bary: np.ndarray,
    weights: np.ndarray,
    mu: np.ndarray | None = None,
) -> tuple[Any, Any, Any]:
    r"""The quadrature points :math:`x_p` and the weighted :math:`a_p`, :math:`b_p`.

    :math:`a_p = (\nabla\times E\times\nabla\chi)\,w_p` and :math:`b_p =
    (E\times\nabla\chi)\,w_p`, ``(n_tets * n_points, 3)``, tetrahedron-major;
    with ``mu`` (one relative permeability per tetrahedron) the weights carry
    :math:`1/\mu_r`.
    """
    jac = jacobians(corners)
    det = jnp.linalg.det(jac)
    inv_t = jnp.linalg.inv(jac).transpose(0, 2, 1)  # J^{-T}
    e = jnp.einsum("tij,tpj->tpi", inv_t, e_ref)
    curl = jnp.einsum("tij,tpj->tpi", jac, c_ref) / det[:, None, None]
    d_chi = jnp.asarray(chi[:, :3] - chi[:, 3:])  # d chi / d barycentric
    grad = jnp.einsum("tij,tj->ti", inv_t, d_chi)
    points = corners[:, 3][:, None] + jnp.einsum("tij,pj->tpi", jac, bary[:, :3])
    w = jnp.abs(det)[:, None] / 6 * weights[None]
    if mu is not None:
        w = w / mu[:, None]
    g = grad[:, None, :]
    a = (jnp.cross(curl, g) * w[..., None]).reshape(-1, 3)
    b = (jnp.cross(e, g) * w[..., None]).reshape(-1, 3)
    return points.reshape(-1, 3), a, b


def amplitudes(
    corners: Any,
    e_ref: Any,
    c_ref: Any,
    *,
    chi: np.ndarray,
    bary: np.ndarray,
    weights: np.ndarray,
    rhat: np.ndarray,
    k: float,
    ground: Ground | None,
    planes: tuple[Ground, ...] = (),
) -> Any:
    r"""The vector :math:`4\pi` times the far-field amplitude, ``(n_dir, 3)``.

    Its components along :math:`\hat\theta` and :math:`\hat\phi` are
    :math:`4\pi F_\theta` and :math:`4\pi F_\phi`. A `jax.numpy` function of
    the layer's corner coordinates ``(n_tets, 4, 3)`` (m) and the field's
    reference values (`reference_values`). ``planes`` are the declared
    symmetry planes: with them the test field is summed over the reflections
    of the planes and the ground plane (`reflections`).
    """
    x, a, b = _moments(corners, e_ref, c_ref, chi=chi, bary=bary, weights=weights)
    group = (
        reflections((*planes, *(() if ground is None else (ground,)))) if planes else []
    )
    out = []
    for start in range(0, len(rhat), _CHUNK):
        r = rhat[start : start + _CHUNK]
        v = _sum(x, a, b, r, k=k, shift=None)
        if ground is not None and not planes:
            mirror = np.eye(3) - 2 * np.outer(ground.normal, ground.normal)
            image = _sum(x, a, b, r @ mirror, k=k, shift=(ground.point, r))
            v = v + ground.sign * image @ mirror
        for mirror, offset, sign in group:
            # the image of the test field is sign * R w(R (x - t)): the plane
            # wave arriving from R r, its phase referred through t
            r_image = r @ mirror
            image = _sum(x, a, b, r_image, k=k, shift=None)
            image = image * jnp.exp(-1j * k * (r_image @ offset))[:, None]
            v = v + sign * image @ mirror
        out.append(v)
    return jnp.concatenate(out)


def declared_planes(model: Model) -> tuple[Ground, ...]:
    """The model's declared symmetry planes as walls: ``sign`` -1 PEC, +1 PMC."""
    axes = "xyz"
    out = []
    for plane in model.symmetry_planes:
        normal = np.zeros(3)
        normal[axes.index(plane.axis)] = 1.0
        point = normal * float(plane.position)
        out.append(
            Ground(
                point=point,
                normal=normal,
                sign=-1 if is_pec(plane) else 1,
                kind=plane.wall,
            )
        )
    return tuple(out)


def reflections(walls: tuple[Ground, ...]) -> list[tuple[np.ndarray, np.ndarray, int]]:
    r"""The non-identity reflections of the group of ``walls``, as ``(R, t, sigma)``.

    The :math:`2^m - 1` products of the walls' reflections :math:`x \mapsto Rx
    + t` (the walls' normals are orthogonal, so they commute and :math:`R` is
    symmetric), each with the sign :math:`\sigma` of the product of its
    walls' signs. ``[]`` for no wall.
    """
    group: list[tuple[np.ndarray, np.ndarray, int]] = [(np.eye(3), np.zeros(3), 1)]
    for wall in walls:
        n = wall.normal
        mirror = np.eye(3) - 2 * np.outer(n, n)
        shift = 2 * (n @ wall.point) * n
        group += [
            (mirror @ rot, mirror @ off + shift, wall.sign * sign)
            for rot, off, sign in group
        ]
    return group[1:]


def stack_amplitudes(
    corners: Any,
    e_ref: Any,
    c_ref: Any,
    *,
    chi: np.ndarray,
    bary: np.ndarray,
    weights: np.ndarray,
    waves: PartialWaves,
    layer_of: np.ndarray,
    mu: np.ndarray,
) -> Any:
    r"""The :math:`4\pi[F_\theta, F_\phi]` over a layered background, ``(n_dir, 2)``.

    With :math:`a_p, b_p` weighted by :math:`1/\mu_{r,j(p)}`, the test
    field's partial waves :math:`A_w e^{-i\mathbf K_w\cdot x + s_w}`
    (`gfem._transfer_matrix.PartialWaves`) and :math:`\mu_s` of the half-space
    each direction points into,

    .. math::

        4\pi F_{\theta,\phi} = \mu_s\sum_w A_w^T\sum_{p\in j(w)}
        e^{-i\mathbf K_w\cdot x_p + s_w}\,(a_p - i\,b_p\times\mathbf K_w).

    ``layer_of`` is the stack layer of each tetrahedron and ``mu`` the
    relative permeability of each layer: static, only :math:`x_p`, :math:`a_p`
    and :math:`b_p` are traced. Directions are given by ``waves``.
    """
    x, a, b = _moments(
        corners,
        e_ref,
        c_ref,
        chi=chi,
        bary=bary,
        weights=weights,
        mu=mu[layer_of],
    )
    per_tet = len(bary)
    point_layer = np.repeat(layer_of, per_tet)
    n_dir = len(waves.mu)
    out = []
    for start in range(0, n_dir, _CHUNK):
        rows = slice(start, start + _CHUNK)
        total = 0.0
        for w, j in enumerate(waves.layer):
            on = np.flatnonzero(point_layer == j)
            if not len(on):
                continue
            kv = waves.k_vector[rows, w]  # (m, 3)
            phase = -1j * (x[on] @ kv.T) + waves.phase_shift[rows, w][None, :]
            ph = jnp.exp(phase)
            v = ph.T @ a[on] - 1j * jnp.cross(ph.T @ b[on], kv)
            total = total + jnp.einsum("mic,mi->mc", waves.amplitude[rows, w], v)
        out.append(total * waves.mu[rows, None])
    return jnp.concatenate(out)


def _sum(
    x: Any,
    a: Any,
    b: Any,
    r: np.ndarray,
    *,
    k: float,
    shift: tuple[np.ndarray, np.ndarray] | None,
) -> Any:
    r""":math:`\sum_p e^{ik r\cdot x_p}(a_p + ik\, b_p\times r)`, ``(n_dir, 3)``.

    ``shift = (c, r0)`` refers an image's phase to the plane point ``c``:
    :math:`e^{ik r\cdot(x - c) + ik r_0\cdot c}`.
    """
    phase = 1j * k * (x @ r.T)  # (n_points, n_dir)
    if shift is not None:
        c, r0 = shift
        phase = phase + 1j * k * (r0 @ c - r @ c)[None, :]
    ph = jnp.exp(phase)
    sa = ph.T @ a
    sb = ph.T @ b
    return sa + 1j * k * jnp.cross(sb, r)


# --- the layer --------------------------------------------------------------------


def exterior_layer(
    field: Field,
    model: Model,
    side: SideSpec | None,
    background: Background,
    *,
    nodes: np.ndarray,
    incident: bool = False,
) -> Layer:
    """The far-field layer of ``side`` (``None``: the truncation layer), checked.

    Reads the node coordinates only for a predicate side, a dipole's
    element and a ground plane's geometry; the caller passes concrete ones.
    ``incident``: the field is an incident-field column's scattered field,
    radiated by the scatterer, which the side must then hold.

    Raises:
        RegionNotFoundError: A named region does not exist.
        ValueError: A closed model; a side that selects nothing or every
            element; a layer that is not the background medium, or holds a
            perfectly matched layer, a design, a source, a port, a sheet or
            a lumped element; a source or a scatterer outside the side; a
            boundary of the solve domain that the layer meets and that is not
            one flat PEC or PMC ground plane.
    """
    mesh = model.mesh
    tets = np.asarray(mesh.tetrahedra)
    n_nodes = len(mesh.imported_nodes)
    absorbing = [b for b in model.boundaries if isinstance(b, Absorbing)]
    if model.pml is None and not absorbing:
        raise ValueError(
            "far_field needs a radiating truncation: the model has no PML layer "
            "and no Absorbing face, so its field is a closed cavity's and "
            "radiates nothing to infinity."
        )
    if model._periodic:  # noqa: SLF001
        raise ValueError(
            "far_field reads a field radiating into free space, but the model "
            "has Periodic pairs: a periodic structure radiates diffraction "
            "orders, read them at a FloquetPort."
        )
    support = pf.check_support(field, model)
    pml = np.zeros(len(tets), bool)
    for region in layer_regions(model):
        pml[mesh.elements(region)] = True
    if side is None:
        chi = (~truncation(model).marked).astype(float)
        used = np.zeros(n_nodes, bool)
        used[np.unique(tets[support])] = True
        chi[~used] = 0.0
    else:
        selected = (
            selection(mesh, side, measurement="far_field", refuse_surfaces="power_flow")
            & support
        )
        if not selected.any():
            raise ValueError(
                "far_field's side selects no element of the field's support: "
                "select elements of the solve domain."
            )
        if selected.all() or (support & ~selected).sum() == 0:
            raise ValueError(
                "far_field's side selects every element of the field's support, "
                "so it has no element layer outside it."
            )
        chi = np.zeros(n_nodes)
        chi[np.unique(tets[selected])] = 1.0
    at = chi[tets]
    varies = support & (at.min(axis=1) < 1) & (at.max(axis=1) > 0)
    inside = support & (at.min(axis=1) == 1)
    if not varies.any() or not inside.any():
        raise ValueError(
            "far_field's side has no element layer just outside it: every "
            "element of the solve domain is inside it, or none is."
        )
    regions = region_of(mesh)
    if (varies & pml).any():
        region = regions[np.flatnonzero(varies & pml)[0]]
        raise ValueError(
            f"The far-field layer just outside this side holds the PML region "
            f"{region!r}, where the field is the stretched one: put the side's "
            "surface at least one element inside the PML's inner face, or leave "
            "side=None for the layer touching the truncation."
        )
    stacked = len(background.layers) > 1
    _check_stack_planes(model, stacked=stacked)
    if stacked:
        eps_r, mu_r, layer_of = _stack_medium(model, background, regions, varies)
    else:
        eps_r, mu_r = _medium(model, background, regions, varies)
        layer_of = None
    check_enclosed(field, model, background, chi, varies, incident=incident)
    ground = _ground(model, chi, varies, pml, nodes)
    if stacked:
        ground = _stack_ground(ground, background, nodes)
    planes = declared_planes(model)
    _check_ground_group(ground, planes)
    return Layer(
        chi=chi,
        tetrahedra=np.flatnonzero(varies),
        inside=inside,
        eps_r=eps_r,
        mu_r=mu_r,
        ground=ground,
        stack=background if stacked else None,
        layer_of=layer_of,
        planes=planes,
    )


def _check_stack_planes(model: Model, *, stacked: bool) -> None:
    """Raise for symmetry planes over a layered background (no image sum there)."""
    if stacked and model.symmetry_planes:
        raise NotImplementedError(
            "far_field over a layered background does not support symmetry "
            "planes in this gfem version (the stack's test field has no image "
            "sum): mesh the whole device and solve without planes "
            "(model.replace(symmetry_planes=()))."
        )


def _check_ground_group(ground: Ground | None, planes: tuple[Ground, ...]) -> None:
    """Raise unless the ground and the planes' reflections close into a finite group."""
    if ground is None:
        return
    for plane in planes:
        if abs(plane.normal @ ground.normal) > _FLAT:
            raise NotImplementedError(
                f"far_field with the {ground.kind} ground plane (normal "
                f"{tuple(np.round(ground.normal, 12))}) and a {plane.kind} "
                "symmetry plane that is not perpendicular to it: their "
                "reflections do not close into a finite group of images."
            )


def _medium(
    model: Model,
    background: Background,
    regions: np.ndarray,
    varies: np.ndarray,
) -> tuple[float, float]:
    """The exterior medium's ``(eps_r, mu_r)``, after checking the layer is it."""
    medium = background.layers[0]
    if not lossless(medium):
        raise NotImplementedError(
            f"far_field in a lossy exterior medium ({medium!r}) is not computed "
            "in this gfem version: a lossy medium has no far field. Give a "
            "lossless background."
        )
    _, region = one_medium(model, regions[varies], medium)
    if region is not None:
        material = model.materials.get(region)
        if isinstance(material, MaterialField):
            # a value error: the region's material is valid, the side is not
            raise ValueError(
                f"The far-field layer just outside this side holds the design "
                f"region {region!r} (a MaterialField): the layer must be the "
                "exterior medium. Move the side's surface one element away from "
                "the design region."
            )
        raise ValueError(
            f"The far-field layer just outside this side holds region "
            f"{region!r}, whose material {material!r} is not the exterior "
            f"medium (the background, {medium!r}): the layer must be one "
            "constant, isotropic, lossless medium. Put the side's surface in "
            "the background medium, around every scatterer."
        )
    eps_r = complex(np.asarray(medium.eps_r)).real
    return eps_r, complex(np.asarray(medium.mu_r)).real


def _stack_medium(
    model: Model,
    background: Background,
    regions: np.ndarray,
    varies: np.ndarray,
) -> tuple[float, float, np.ndarray | None]:
    """The top layer's ``(eps_r, mu_r)`` and the layer of each layer element.

    Checks that the background's half-spaces are lossless. With fixed planes
    it matches the mesh (`check_stack`) and checks that every element of the
    far-field layer is the stack's layer at its height; with traced planes it
    returns no layer map and leaves both checks to the host kernel, which
    runs them on the planes' values. Finite layers may be lossy.
    """
    last = len(background.layers) - 1
    for index, medium in enumerate(background.layers):
        # a finite layer may absorb; a half-space the far field is read in
        # (the top one, the bottom one unless a ground plane ends it) may not
        if index == last:
            where = "the top half-space"
        elif index == 0 and background.ground is None:
            where = "the bottom half-space"
        else:
            continue
        if not lossless(medium):
            raise NotImplementedError(
                f"far_field in a lossy exterior medium (layer {index}, {where} "
                f"of the background stack, {medium!r}) is not computed in this "
                "gfem version: a lossy half-space has no far field. Give a "
                "lossless half-space (the finite layers between may be lossy)."
            )
    if traced_planes(background):
        # the planes are values only on the host kernel, which resolves them
        # (the layer of each element) there
        top = background.layers[-1]
        return (
            complex(np.asarray(top.eps_r)).real,
            complex(np.asarray(top.mu_r)).real,
            None,
        )
    check_stack(model, background)
    layers = stack_layers(model, background)
    bad = varies & scatterer_elements(model, background)
    if bad.any():
        row = int(np.flatnonzero(bad)[0])
        region = regions[row]
        material = model.materials.get(region)
        if isinstance(material, MaterialField):
            raise ValueError(
                f"The far-field layer just outside this side holds the design "
                f"region {region!r} (a MaterialField): the layer must be the "
                "exterior medium. Move the side's surface one element away from "
                "the design region."
            )
        j = int(layers[row])
        planes = np.asarray(background.interfaces, float).reshape(-1)
        low = "-inf" if j == 0 else f"{planes[j - 1]:g}"
        high = "inf" if j == len(planes) else f"{planes[j]:g}"
        raise ValueError(
            f"The far-field layer just outside this side holds region "
            f"{region!r}, whose material {material!r} is not the background "
            f"stack's layer {j} (z from {low} to {high} m) where it lies: the "
            "layer must be the exterior stack, constant and isotropic. Put "
            "the side's surface in the background, around every scatterer."
        )
    top = background.layers[-1]
    eps_r = complex(np.asarray(top.eps_r)).real
    mu_r = complex(np.asarray(top.mu_r)).real
    return eps_r, mu_r, layers[varies]


def _unsupported_wall(found: Ground, z_g: float | None) -> NotImplementedError:
    """The refusal of a wall over a stack that is not its declared PEC ground."""
    allowed = (
        "only the PEC ground plane of the stack, Background(ground=z), is supported"
        if z_g is None
        else f"the stack's ground plane is a PEC wall at z = {z_g:g} m with normal +z"
    )
    return NotImplementedError(
        f"far_field over a layered background does not support the "
        f"{found.kind} wall the layer meets (normal "
        f"{tuple(np.round(found.normal, 12))} at z = {found.point[2]:g} m): "
        f"{allowed}."
    )


def is_horizontal(ground: Ground) -> bool:
    """Whether the wall's normal is along :math:`z`, to the flatness tolerance."""
    return abs(abs(ground.normal[2]) - 1.0) <= _FLAT


def _stack_ground(
    found: Ground | None, background: Background, nodes: np.ndarray
) -> Ground | None:
    """The wall of a layer over a stack: the declared PEC ground, no other.

    The stack's own field meets the ground plane's condition, so the wall
    adds no image: the returned `Ground` only refuses directions below it.

    Raises:
        ValueError: A horizontal PEC face under the stack that the
            background does not declare as its ground plane.
        NotImplementedError: Any other wall the layer meets over a stack.
    """
    z_g = background.ground
    if found is None:
        if z_g is None:
            return None
        return Ground(
            point=np.array([0.0, 0.0, 0.0 if is_traced(z_g) else float(z_g)]),
            normal=np.array([0.0, 0.0, 1.0]),
            sign=-1,
            kind="PEC",
        )
    up = np.array([0.0, 0.0, 1.0])
    horizontal = is_horizontal(found)
    if z_g is None:
        if found.kind == "PEC" and horizontal and found.normal @ up > 0:
            raise ValueError(
                f"The far-field layer meets a horizontal PEC face (z = "
                f"{found.point[2]:g} m) under the background stack, which does "
                "not declare it: give the stack its ground plane, "
                "Background(ground=z), so that its field meets the wall."
            )
        raise _unsupported_wall(found, None)
    if is_traced(z_g):  # the host kernel matches it with the wall
        return found
    extent = float(np.ptp(np.asarray(nodes, float), axis=0).max())
    on_ground = abs(found.point[2] - z_g) <= _FLAT * extent
    if found.kind != "PEC" or not horizontal or found.normal @ up < 0 or not on_ground:
        raise _unsupported_wall(found, z_g)
    return found


def check_enclosed(
    field: Field,
    model: Model,
    background: Background,
    chi: np.ndarray,
    varies: np.ndarray,
    *,
    incident: bool,
) -> None:
    """Raise for a source, port, sheet or scatterer not strictly inside the side."""
    from gfem._engine.incident import scatterer_regions
    from gfem._probe import layout as probe_layout

    mesh = model.mesh
    tets = np.asarray(mesh.tetrahedra)
    full = chi[tets].min(axis=1) == 1
    sources = getattr(field, "_point_sources", ())
    if sources:
        points = np.array([position for _, position in sources], float)
        found = probe.locate(field.mesh, probe_layout(field), points)
        for (name, _), tet in zip(sources, found.tetrahedra, strict=True):
            if not full[tet]:
                where = "in" if varies[tet] else "outside"
                raise ValueError(
                    f"The dipole {name!r} that radiates this field is {where} the "
                    "far-field layer just outside the side: the side must hold "
                    "every source, one element clear of the layer. Choose a side "
                    "holding the dipole."
                )
    if incident and not traced_planes(background):
        active = model._domain.active  # noqa: SLF001
        for region in scatterer_regions(model, background):
            elements = np.zeros(len(tets), bool)
            elements[mesh.elements(region)] = True
            if (elements & active & ~full).any():
                raise ValueError(
                    f"The scatterer {region!r} reaches the far-field layer just "
                    "outside this side, or beyond it: the side must hold every "
                    "scatterer, one element clear of the layer."
                )
    active = model._domain.active  # noqa: SLF001
    layer_nodes = np.zeros(len(chi), bool)
    layer_nodes[np.unique(tets[varies])] = True
    for item in (*model.boundaries, *model.ports):
        wall = isinstance(item, (PEC, PMC))
        if not isinstance(item, _ENCLOSED):
            continue
        port = isinstance(item, (LumpedPort, WavePort, FloquetPort))
        what = (
            f"{type(item).__name__} {item.name!r}"
            if port
            else f"{type(item).__name__} surface"
        )
        for name in surfaces_of(item):
            rows = mesh.elements(name)
            if wall:
                # an exterior wall is a ground plane or beyond the truncation
                # (`_ground`); an interior one is a conductor sheet
                nb = np.asarray(mesh.triangle_neighbours)[rows]
                both = (nb >= 0).all(axis=1)
                both[both] = active[nb[both]].all(axis=1)
                rows = rows[both]
            triangles = np.asarray(mesh.triangles)[rows]
            if not len(triangles):
                continue
            if (chi[triangles].min(axis=1) < 1).any() or (
                layer_nodes[triangles].all(axis=1)
            ).any():
                raise ValueError(
                    f"The {what} ({name!r}) is in the far-field layer just "
                    "outside this side, or beyond it: the side must hold every "
                    "port, sheet and lumped element, one element clear of the "
                    "layer."
                )


@dataclasses.dataclass(frozen=True, eq=False)
class LayerWalls:
    """The solve domain's boundary faces a layer meets.

    The faces of the domain's boundary owned by a layer element outside
    the perfectly matched layer, with a vertex where ``chi > 0``: there a
    reciprocity identity over the layer gets a surface term, unless the
    test field meets the face's condition.

    Attributes:
        faces: The solve domain's faces.
        rows: The faces' rows in ``faces``, in order.
        kinds: Per row, the type name of the boundary or port on it
            (``"PEC"``, ``"Absorbing"``, ...); ``"PMC"`` for a face no
            boundary names, the natural condition.
    """

    faces: Faces
    rows: np.ndarray
    kinds: tuple[str, ...]


def layer_walls(
    model: Model, chi: np.ndarray, varies: np.ndarray, pml: np.ndarray
) -> LayerWalls:
    """The boundary faces of the layer ``varies`` (see `LayerWalls`)."""
    faces = Faces.of(model)
    a, b = faces.tets[:, 0], faces.tets[:, 1]
    owner = np.maximum(a, 0)
    rows = (b < 0) & (a >= 0) & varies[owner] & ~pml[owner]
    rows &= chi[faces.nodes].max(axis=1) > 0
    named: dict[str, str] = {}
    for item in (*model.boundaries, *model.ports):
        for name in surfaces_of(item):
            named.setdefault(name, type(item).__name__)
    # a declared symmetry plane is no physical wall: its faces are the cut
    derived = set(model._derived_walls)  # noqa: SLF001
    if derived:
        for row in np.flatnonzero(rows):
            if derived.intersection(faces.surfaces[row]):
                rows[row] = False
    picked = np.flatnonzero(rows)
    kinds = []
    for row in picked:
        on = [named[s] for s in faces.surfaces[row] if s in named]
        kinds.append(on[0] if on else "PMC")
    return LayerWalls(faces=faces, rows=picked, kinds=tuple(kinds))


def _ground(
    model: Model,
    chi: np.ndarray,
    varies: np.ndarray,
    pml: np.ndarray,
    nodes: np.ndarray,
) -> Ground | None:
    """The PEC or PMC ground plane the layer meets (`layer_walls`), or ``None``."""
    mesh = model.mesh
    walls = layer_walls(model, chi, varies, pml)
    faces, rows = walls.faces, walls.rows
    if not len(rows):
        return None
    found: set[str] = set()
    for row, kind in zip(rows, walls.kinds, strict=True):
        if kind not in ("PEC", "PMC"):
            raise ValueError(
                f"The far-field layer meets the {kind} face {faces.surfaces[row]!r} "
                "on the boundary of the solve domain: the layer may end only on a "
                "flat PEC or PMC ground plane. Truncate with a PML layer or an "
                "Absorbing face there."
            )
        found.add(kind)
    if len(found) > 1:
        raise ValueError(
            "The far-field layer meets both PEC and PMC faces of the solve "
            "domain's boundary: a ground plane is one flat PEC or PMC wall."
        )
    nodes = np.asarray(nodes, float)
    tri = faces.nodes[rows]
    x = nodes[tri]
    normal = np.cross(x[0, 1] - x[0, 0], x[0, 2] - x[0, 0])
    normal /= np.linalg.norm(normal)
    point = x[0, 0]
    extent = float(np.ptp(nodes, axis=0).max())
    if np.abs((x - point) @ normal).max() > _FLAT * extent:
        raise ValueError(
            "The far-field layer meets PEC or PMC faces of the solve domain's "
            "boundary that are not on one plane: a ground plane is one flat wall."
        )
    tets = np.asarray(mesh.tetrahedra)
    inward = nodes[tets[faces.tets[rows[0], 0]]].mean(axis=0) - point
    if inward @ normal < 0:
        normal = -normal
    (kind,) = found
    return Ground(
        point=point, normal=normal, sign=-1 if kind == "PEC" else 1, kind=kind
    )


def corners(mesh: Mesh, layer: Layer, nodes: np.ndarray) -> np.ndarray:
    """The layer's tetrahedra's vertex coordinates, ``(n, 4, 3)``, m."""
    return np.asarray(nodes, float)[np.asarray(mesh.tetrahedra)[layer.tetrahedra]]


def chi_corners(mesh: Mesh, layer: Layer) -> np.ndarray:
    """``chi`` at the layer's tetrahedra's vertices, ``(n, 4)``."""
    return layer.chi[np.asarray(mesh.tetrahedra)[layer.tetrahedra]]
