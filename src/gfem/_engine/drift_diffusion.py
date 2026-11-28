r"""Drift-diffusion: the EAFE Newton solve on a cross-section's front triangles.

The unknowns are the potential and the two quasi-Fermi potentials,
:math:`(\psi, \phi_n, \phi_p)` in units of the thermal voltage
:math:`V_T`, at the P1 vertices of the slab's front triangles of the Poisson
domain (section triangle :math:`k` carries tetrahedra :math:`3k, 3k+1, 3k+2`,
so every vertex value is also the slab's, equal on both faces). The carriers
live on the triangles of the carrier domain; the other Poisson triangles carry
the Poisson equation alone. The residual is the edge-averaged finite element
form of the Scharfetter-Gummel scheme, with the charge and the recombination
lumped at the vertices.

The residual comes from one element function, and the Jacobian is its
forward derivative (`jax.jacfwd`), assembled into a sparse nonsymmetric
matrix. The element function reads per-element coefficient arrays only
(`resolve` builds them from the model and the problem), so a later
differentiation of the solve has one place to differentiate.

Scaling is fixed and never depends on the parameters: lengths in
:math:`L_0 = 1\,\mu\mathrm{m}`, densities in :math:`C_0 = \max|N_D - N_A|`,
mobilities in :math:`\mu_0 = 0.1\,\mathrm{m^2/(V\,s)}`.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any, ClassVar, cast

import jax
import jax.numpy as jnp
import ngsolve as ngs
import numpy as np
import scipy.constants
import scipy.sparse as sp
import scipy.sparse.csgraph

from gfem._boundaries import Gate, Ohmic, Schottky
from gfem._checks import is_traced
from gfem._engine.cache import Entry
from gfem._engine.coefficients import element_values, p0
from gfem._engine.fields import fe_space, vertex_dofs
from gfem._engine.solve_request import SolveRequest
from gfem._linalg import factorize
from gfem._materials import PROPERTIES, Blend, PermittivityLaw
from gfem.errors import (
    DriftDiffusionConvergenceError,
    MissingMaterialPropertyError,
    UnresolvedDebyeLengthWarning,
)
from gfem.mesh import Mesh
from gfem.model import Model
from gfem.options import SolverOptions
from gfem.problems import DriftDiffusion
from gfem.results import DriftDiffusionResult, Field
from gfem.semiconductor import Mobility

Q = scipy.constants.e
KB = scipy.constants.k
EPS0 = scipy.constants.epsilon_0
VT = KB * 300.0 / Q
#: The length scale of the unknowns, m.
L0 = 1e-6
#: The mobility scale of the continuity rows, :math:`m^2/(V s)`.
MU0 = 0.1
#: The recombination's scale in the continuity rows.
KAPPA = L0**2 / (MU0 * VT)

#: The update norm (in $V_T$) below which a Newton solve has converged.
NEWTON_TOLERANCE = 1e-10
#: Newton iterations per solve before it counts as not converged.
NEWTON_ITERATIONS = 60
#: The largest bias step (V) of the continuation, forward and reverse.
FORWARD_STEP = 0.2
REVERSE_STEP = 1.0
#: The step (V) below which a failing continuation gives up.
STEP_FLOOR = 1e-3
#: Newton iterations at or below which the continuation grows its step.
GROW_ITERATIONS = 5
#: The space charge, as a fraction of the net doping, above which an element
#: holds a depletion region (see `unresolved_debye_length`).
SPACE_CHARGE_FRACTION = 0.1
#: The longest edge, in Debye lengths, that resolves a depletion region.
DEBYE_RATIO = 1.5

def _degree_four_rule() -> tuple[np.ndarray, np.ndarray]:
    """The degree-4 six-point rule of the triangle: barycentric points, weights.

    Two orbits of three points (the closed forms of the symmetric rule), the
    weights summing to one. A Gaussian implant varies on the element scale
    near its peak, which the degree-2 rule misses.
    """
    root = np.sqrt(38 - 44 * np.sqrt(2 / 5))
    a = (8 - np.sqrt(10) + root) / 18
    b = (8 - np.sqrt(10) - root) / 18
    spread = np.sqrt(213125 - 53320 * np.sqrt(10))
    wa, wb = (620 + spread) / 3720, (620 - spread) / 3720
    points, weights = [], []
    for corner, weight in ((a, wa), (b, wb)):
        rest = 1 - 2 * corner
        for k in range(3):
            row = np.full(3, corner)
            row[k] = rest
            points.append(row)
            weights.append(weight)
    return np.array(points), np.array(weights)


#: The degree-4 rule the doping profiles are averaged by, barycentric.
_RULE, _RULE_WEIGHTS = _degree_four_rule()
#: The default of each material property (NaN: none).
_PROPERTY_DEFAULTS = {p.name: p.default for p in PROPERTIES}
#: The edges of a triangle by local vertex pair.
_EDGE_I = np.array([0, 0, 1])
_EDGE_J = np.array([1, 2, 2])


# --- the element function ---------------------------------------------------------


def bernoulli(x: jax.Array) -> jax.Array:
    r""":math:`B(x) = x / (e^x - 1)`, with a series below :math:`|x| < 10^{-4}`."""
    small = jnp.abs(x) < 1e-4
    safe = jnp.where(small, 1.0, x)
    return jnp.where(small, 1.0 - x / 2 + x * x / 12, safe / jnp.expm1(safe))


def _stiffness(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    r"""The area and the P1 stiffness :math:`|e|\nabla\lambda_i\cdot\nabla\lambda_j`."""
    a, b = x[1] - x[0], x[2] - x[0]
    det = a[0] * b[1] - a[1] * b[0]
    area = jnp.abs(det) / 2
    g1 = jnp.stack([b[1], -b[0]]) / det
    g2 = jnp.stack([-a[1], a[0]]) / det
    grad = jnp.stack([-g1 - g2, g1, g2])
    return area, area * grad @ grad.T


def _densities(u: jax.Array, p: dict) -> tuple[jax.Array, jax.Array]:
    """The scaled electron and hole densities at the vertices."""
    return (
        p["delta"] * jnp.exp(u[:, 0] - u[:, 1]),
        p["delta"] * jnp.exp(u[:, 2] - u[:, 0]),
    )


def _recombination(n: jax.Array, h: jax.Array, p: dict) -> jax.Array:
    r"""The scaled net recombination: Shockley-Read-Hall plus Auger.

    :math:`\hat R = (\hat n\hat p - \delta^2)\,[\,s / (\tau_p(\hat n + \hat n_1)
    + \tau_n(\hat p + \hat p_1)) + a_n \hat n + a_p \hat p\,]`.
    """
    delta, trap = p["delta"], p["trap"]
    srh = p["srh"] / (
        p["taup"] * (n + delta * jnp.exp(trap))
        + p["taun"] * (h + delta * jnp.exp(-trap))
    )
    return (n * h - delta**2) * (srh + p["auger_n"] * n + p["auger_p"] * h)


def element_residual(u: jax.Array, x: jax.Array, p: dict) -> jax.Array:
    r"""The EAFE residual of a carrier triangle, ``(3, 3)``: vertex by (psi, n, p).

    Args:
        u: The unknowns at the three vertices, in $V_T$.
        x: The vertex coordinates in units of $L_0$.
        p: The element's scalar coefficients (`resolve`).
    """
    area, K = _stiffness(x)
    psi = u[:, 0]
    n, h = _densities(u, p)
    delta_psi = psi[None, :] - psi[:, None]
    weight = -K * (1 - jnp.eye(3))
    plus, minus = bernoulli(delta_psi), bernoulli(-delta_psi)
    flux_n = (p["mun"] / MU0) * jnp.sum(
        weight * (n[None, :] * plus - n[:, None] * minus), 1
    )
    flux_p = (p["mup"] / MU0) * jnp.sum(
        weight * (h[:, None] * plus - h[None, :] * minus), 1
    )
    lumped = area / 3
    rate = _recombination(n, h, p)
    return jnp.stack(
        [
            p["lam2"] * K @ psi - lumped * (h - n + p["net"]),
            flux_n - KAPPA * lumped * rate,
            flux_p + KAPPA * lumped * rate,
        ],
        1,
    )


def poisson_residual(u: jax.Array, x: jax.Array, p: dict) -> jax.Array:
    """The residual of a Poisson-only triangle, ``(3, 3)``: its psi column alone."""
    _, K = _stiffness(x)
    zero = jnp.zeros(3)
    return jnp.stack([p["lam2"] * K @ u[:, 0], zero, zero], 1)


def element_edge_fluxes(u: jax.Array, x: jax.Array, p: dict) -> jax.Array:
    """The scaled electron and hole flux of each edge ``(i, j)``, ``(3, 2)``.

    Row ``i`` of the continuity residual gains the flux and row ``j`` loses it,
    exactly: a sum weighted by :math:`w_i - w_j` cancels where the weights are
    equal, which a sum of the vertex residuals does not to the last bit.
    """
    _, K = _stiffness(x)
    n, h = _densities(u, p)
    weight = -K[_EDGE_I, _EDGE_J]
    delta = u[_EDGE_J, 0] - u[_EDGE_I, 0]
    plus, minus = bernoulli(delta), bernoulli(-delta)
    f_n = (p["mun"] / MU0) * weight * (n[_EDGE_J] * plus - n[_EDGE_I] * minus)
    f_p = (p["mup"] / MU0) * weight * (h[_EDGE_I] * plus - h[_EDGE_J] * minus)
    return jnp.stack([f_n, f_p], 1)


def element_current(u: jax.Array, x: jax.Array, p: dict) -> jax.Array:
    """The in-plane current density of a triangle, A/m^2, ``(2,)``.

    The Scharfetter-Gummel current density along each edge, reduced to one
    vector by least squares over the three edge tangents.
    """
    n, h = _densities(u, p)
    c0 = p["scale"]
    tangent = x[_EDGE_J] - x[_EDGE_I]
    length = jnp.sqrt(jnp.sum(tangent**2, 1))
    delta = u[_EDGE_J, 0] - u[_EDGE_I, 0]
    plus, minus = bernoulli(delta), bernoulli(-delta)
    along = (Q * VT * c0 / (L0 * length)) * (
        p["mun"] * (n[_EDGE_J] * plus - n[_EDGE_I] * minus)
        + p["mup"] * (h[_EDGE_I] * plus - h[_EDGE_J] * minus)
    )
    unit = tangent / length[:, None]
    return jnp.linalg.solve(unit.T @ unit, unit.T @ along)


_VMAP_RESIDUAL = jax.jit(jax.vmap(element_residual))
_VMAP_JACOBIAN = jax.jit(jax.vmap(jax.jacfwd(element_residual)))
_VMAP_POISSON = jax.jit(jax.vmap(poisson_residual))
_VMAP_POISSON_JACOBIAN = jax.jit(jax.vmap(jax.jacfwd(poisson_residual)))
_VMAP_EDGES = jax.jit(jax.vmap(element_edge_fluxes))
_VMAP_CURRENT = jax.jit(jax.vmap(element_current))


# --- the section: front triangles, nodes, contacts ----------------------------------


@dataclasses.dataclass(frozen=True)
class Section:
    """The static layout of the solve: the front triangles of the Poisson domain.

    Attributes:
        node_ids: The gfem node (of the front face) of each solve vertex.
        carrier_tris, poisson_tris: Vertices (solve numbering) of the carrier
            triangles and of the Poisson-only triangles.
        carrier_index, poisson_index: The section triangle of each.
        carrier_nodes: Whether each vertex touches a carrier triangle.
        contacts: The contact names, in the model's boundary order.
        contact_nodes: The carrier vertices of each contact.
    """

    node_ids: np.ndarray
    carrier_tris: np.ndarray
    poisson_tris: np.ndarray
    carrier_index: np.ndarray
    poisson_index: np.ndarray
    carrier_nodes: np.ndarray
    contacts: tuple[str, ...]
    contact_nodes: tuple[np.ndarray, ...]
    n_section_nodes: int

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)


def _contacts(model: Model) -> tuple[Ohmic | Schottky | Gate, ...]:
    return tuple(b for b in model.boundaries if isinstance(b, Ohmic | Schottky | Gate))


def section_of(model: Model) -> Section:
    """The front triangles of the Poisson domain, and the contact vertices."""
    mesh = model.mesh
    n = len(mesh.imported_nodes) // 2
    front = mesh.elements("front")
    tris = np.asarray(mesh.triangles)[front]
    poisson = np.asarray(model._domain_of("em").active)[3 * np.arange(len(front))]  # noqa: SLF001
    carrier = np.asarray(model._domain_of("semiconductor").active)[  # noqa: SLF001
        3 * np.arange(len(front))
    ]
    ids = np.unique(tris[poisson])
    local = np.full(n, -1, dtype=np.int64)
    local[ids] = np.arange(len(ids))
    carrier_only = carrier & poisson
    flat = np.flatnonzero(carrier_only)
    other = np.flatnonzero(poisson & ~carrier)
    carrier_nodes = np.zeros(len(ids), dtype=bool)
    carrier_nodes[local[tris[carrier_only]].ravel()] = True
    contacts = _contacts(model)
    contact_nodes = []
    for contact in contacts:
        nodes = np.unique(
            np.asarray(mesh.triangles)[mesh.elements(contact.surface)] % n
        )
        nodes = local[nodes]
        contact_nodes.append(nodes[(nodes >= 0) & carrier_nodes[np.maximum(nodes, 0)]])
    return Section(
        node_ids=ids,
        carrier_tris=local[tris[flat]],
        poisson_tris=local[tris[other]],
        carrier_index=flat,
        poisson_index=other,
        carrier_nodes=carrier_nodes,
        contacts=tuple(c.surface for c in contacts),
        contact_nodes=tuple(contact_nodes),
        n_section_nodes=n,
    )


# --- resolving the coefficients -------------------------------------------------------

_SRH = ("electron_lifetime", "hole_lifetime")


@dataclasses.dataclass(frozen=True)
class Resolved:
    """The solve's inputs as JAX arrays: what the element function reads.

    A JAX pytree: under `jax.grad` its leaves are the traced coefficients,
    the solve's differentiable inputs.

    Attributes:
        coordinates_carrier, coordinates_poisson: Vertex coordinates in units
            of $L_0$, ``(n, 3, 2)``.
        carrier: The carrier triangles' coefficient arrays, one entry per
            element (see `element_residual`).
        poisson: The Poisson-only triangles' ``lam2``.
        donor, acceptor: The element means of the donor and acceptor densities,
            1/m^3, per carrier triangle.
        scale: $C_0$, 1/m^3, a scalar (fixed, so never differentiated).
        voltages: The bias, ``(n_points, n_contacts)`` over every contact of
            the model, in V.
    """

    coordinates_carrier: jax.Array
    coordinates_poisson: jax.Array
    carrier: dict
    poisson: dict
    donor: jax.Array
    acceptor: jax.Array
    scale: jax.Array
    voltages: jax.Array


jax.tree_util.register_dataclass(
    Resolved,
    data_fields=[f.name for f in dataclasses.fields(Resolved)],
    meta_fields=[],
)


def _material_values(
    model: Model, name: str, tets: np.ndarray
) -> tuple[jax.Array, np.ndarray]:
    """Property ``name`` on the tetrahedra ``tets``, and where the model gives it.

    A model without traced leaves reads `element_values`; a traced one reads
    each region's `Material` or `MaterialField` value in JAX, so the property
    keeps its dependence on the leaf. A property a region leaves out is NaN
    (or its default) and not given.
    """
    if not is_traced(model.materials):
        values = element_values(model, name)[tets]
        return jnp.asarray(values), ~np.isnan(values)
    mesh = model.mesh
    default = _PROPERTY_DEFAULTS[name]
    out = jnp.full(len(tets), np.nan if default is None else default)
    given = np.zeros(len(tets), dtype=bool)
    region_of = _region_of(mesh, tets // 3)
    for region in np.unique(region_of):
        value = getattr(model.materials[str(region)], name)
        if value is None:
            continue
        if isinstance(value, PermittivityLaw | Blend | tuple):
            raise NotImplementedError(
                f"Region {region!r} holds {name} as a law or as principal values, "
                "which a drift-diffusion solve does not read: give one number."
            )
        inside = region_of == region
        value = jnp.asarray(value)
        if value.ndim:
            # a MaterialField's values, one per element of the region in mesh order
            at = np.searchsorted(mesh.elements(str(region)), tets[inside])
            out = out.at[np.flatnonzero(inside)].set(value[at])
        else:
            out = jnp.where(inside, value, out)
        given |= inside
    return out, given


def resolve(
    model: Model, problem: DriftDiffusion, section: Section, contacts: tuple[str, ...]
) -> Resolved:
    """Build the element coefficients from the model's materials and the doping.

    The doping profiles are averaged over each carrier triangle by the degree-4
    rule; the mobility law is evaluated at the element's net impurity density
    $N_D + N_A$. Every step is JAX, so the coefficients of a traced model and
    problem carry their dependence on the leaves.
    """
    mesh = model.mesh
    nodes = jnp.asarray(mesh.nodes)[: section.n_section_nodes, :2]
    tris_c = section.carrier_tris
    tris_p = section.poisson_tris
    ids = section.node_ids
    x_c = nodes[ids][tris_c] / L0
    x_p = nodes[ids][tris_p] / L0
    tets = 3 * section.carrier_index
    region_of = _region_of(mesh, section.carrier_index)
    points = jnp.einsum("qv,evd->eqd", _RULE, nodes[ids][tris_c])
    donor = jnp.zeros(len(tets))
    acceptor = jnp.zeros(len(tets))
    flat = points.reshape(-1, 2)
    for doping in problem.doping:
        mean = doping.density(flat).reshape(-1, len(_RULE)) @ _RULE_WEIGHTS
        inside = jnp.asarray(np.isin(region_of, doping.regions))
        mean = jnp.where(inside, mean, 0.0)
        if doping.dopant == "donor":
            donor = donor + mean
        else:
            acceptor = acceptor + mean
    net = donor - acceptor
    both = donor + acceptor
    ni, _ = _material_values(model, "intrinsic_carrier_density", tets)
    # the scaling is fixed, so no derivative flows through it
    scale = jax.lax.stop_gradient(jnp.max(jnp.abs(net)))
    scale = jnp.where(scale > 0, scale, jax.lax.stop_gradient(jnp.max(ni)))
    mun = jnp.zeros(len(tets))
    mup = jnp.zeros(len(tets))
    for region in np.unique(region_of):
        # the rule's checks refuse a region without a mobility
        law = cast("Mobility", model.materials[str(region)].mobility)
        inside = jnp.asarray(region_of == region)
        mun = jnp.where(inside, law.electrons(both), mun)
        mup = jnp.where(inside, law.holes(both), mup)
    taun, srh = _material_values(model, "electron_lifetime", tets)
    taup, _ = _material_values(model, "hole_lifetime", tets)
    trap, _ = _material_values(model, "trap_level", tets)
    auger_n, _ = _material_values(model, "electron_auger_coefficient", tets)
    auger_p, _ = _material_values(model, "hole_auger_coefficient", tets)
    eps, _ = _material_values(model, "eps_r", 3 * section.poisson_index)
    eps_c, _ = _material_values(model, "eps_r", tets)
    lam = EPS0 * VT / (Q * scale * L0**2)
    carrier = {
        "net": net / scale,
        "lam2": eps_c * lam,
        "delta": ni / scale,
        "mun": mun,
        "mup": mup,
        "srh": jnp.asarray(srh.astype(float)),
        "taun": jnp.where(srh, taun, 1.0),
        "taup": jnp.where(srh, taup, 1.0),
        "trap": jnp.nan_to_num(trap) / VT,
        "auger_n": jnp.nan_to_num(auger_n) * scale**2,
        "auger_p": jnp.nan_to_num(auger_p) * scale**2,
        "scale": jnp.full(len(tets), scale),
    }
    poisson = {"lam2": eps * lam}
    return Resolved(
        coordinates_carrier=x_c,
        coordinates_poisson=x_p,
        carrier=carrier,
        poisson=poisson,
        donor=donor,
        acceptor=acceptor,
        scale=scale,
        voltages=_voltages(problem, contacts),
    )


def _region_of(mesh: Any, triangles: np.ndarray) -> np.ndarray:
    """The volume region name of each section triangle in ``triangles``.

    Section triangle $k$ stands for tetrahedra $3k, 3k+1, 3k+2$, of one region.
    """
    names = np.empty(len(mesh.tetrahedra), dtype=object)
    for region in mesh.volumes:
        names[mesh.elements(region)] = region
    return names[3 * triangles].astype(str)


def _voltages(problem: DriftDiffusion, contacts: tuple[str, ...]) -> jax.Array:
    """The bias of every contact of the model, ``(n_points, n_contacts)``, in V."""
    out = jnp.zeros((problem.n_points, len(contacts)))
    for name, row in zip(problem._contacts, problem._voltages, strict=True):  # noqa: SLF001
        out = out.at[:, contacts.index(name)].set(jnp.asarray(row))
    return out


# --- the discrete system ------------------------------------------------------------

#: The smallest padded batch of triangles (see `_Batch`).
_MIN_BATCH = 64


def pad_take(n: int) -> np.ndarray:
    """The triangles of a padded batch of ``n``: each once, then copies of the first."""
    size = max(_MIN_BATCH, 1 << max(n - 1, 0).bit_length())
    if not n:
        return np.zeros(0, dtype=int)
    return np.concatenate([np.arange(n), np.zeros(size - n, int)])


class _Batch:
    """The triangles of one element function, padded to a power of two.

    The vectorized element functions are compiled once per array shape, which
    costs seconds; padding the batch (with copies of its first triangle,
    whose results are dropped) lets meshes of similar size share one
    compilation. Each triangle's result depends on its own inputs only, so
    the padding does not change the others'.
    """

    def __init__(self, tris: np.ndarray, x: np.ndarray, coefficients: dict) -> None:
        self.n = len(tris)
        take = pad_take(self.n)
        self.tris = tris[take]
        self.x = x[take]
        self.coefficients = {k: v[take] for k, v in coefficients.items()}

    def __call__(self, function: Any, u: np.ndarray) -> np.ndarray:
        """``function`` of every triangle at the state ``u``, ``(n, ...)``."""
        states = u.reshape(-1, 3)[self.tris]
        return np.asarray(function(states, self.x, self.coefficients))[: self.n]


class System:
    """The residual and Jacobian of the discretization on one `Section`."""

    def __init__(self, section: Section, resolved: Resolved) -> None:
        self.section = section
        self.resolved = resolved
        self.n_nodes = section.n_nodes
        self.n_dof = 3 * self.n_nodes
        self.tris_c = section.carrier_tris
        self.tris_p = section.poisson_tris
        self.x_c = np.asarray(resolved.coordinates_carrier)
        self.x_p = np.asarray(resolved.coordinates_poisson)
        self.carrier = jax.tree.map(np.asarray, resolved.carrier)
        self.poisson = jax.tree.map(np.asarray, resolved.poisson)
        self.batch_c = _Batch(self.tris_c, self.x_c, self.carrier)
        self.batch_p = _Batch(self.tris_p, self.x_p, self.poisson)
        self.index_c = self._dofs(self.tris_c)
        self.index_p = self._dofs(self.tris_p)
        every = np.concatenate([self.index_c, self.index_p])
        self.rows = np.repeat(every, 9, axis=1).ravel()
        self.cols = np.tile(every, (1, 9)).ravel()
        a = self.x_c[:, 1] - self.x_c[:, 0]
        b = self.x_c[:, 2] - self.x_c[:, 0]
        self.areas = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2

    def _dofs(self, tris: np.ndarray) -> np.ndarray:
        return (tris[:, :, None] * 3 + np.arange(3)).reshape(len(tris), 9)

    def residual(self, u: np.ndarray) -> np.ndarray:
        """The residual summed over the vertices, no Dirichlet rows."""
        out = np.zeros(self.n_dof)
        if len(self.tris_c):
            r = self.batch_c(_VMAP_RESIDUAL, u)
            out += np.bincount(
                self.index_c.ravel(),
                weights=r.ravel(),
                minlength=self.n_dof,
            )
        if len(self.tris_p):
            r = self.batch_p(_VMAP_POISSON, u)
            out += np.bincount(
                self.index_p.ravel(),
                weights=r.ravel(),
                minlength=self.n_dof,
            )
        return out

    def jacobian(self, u: np.ndarray) -> sp.csr_matrix:
        """The assembled Jacobian of `residual`."""
        parts = []
        if len(self.tris_c):
            j = self.batch_c(_VMAP_JACOBIAN, u)
            parts.append(j.reshape(len(self.tris_c), -1))
        if len(self.tris_p):
            j = self.batch_p(_VMAP_POISSON_JACOBIAN, u)
            parts.append(j.reshape(len(self.tris_p), -1))
        values = np.concatenate(parts).ravel()
        return sp.csr_matrix((values, (self.rows, self.cols)), shape=(self.n_dof,) * 2)

    def edge_fluxes(self, u: np.ndarray) -> np.ndarray:
        """The scaled edge fluxes of the carrier triangles, ``(n, 3, 2)``."""
        if not len(self.tris_c):
            return np.zeros((0, 3, 2))
        return self.batch_c(_VMAP_EDGES, u)

    def current_density(self, u: np.ndarray) -> np.ndarray:
        """The in-plane current density of each carrier triangle, ``(n, 2)``."""
        if not len(self.tris_c):
            return np.zeros((0, 2))
        return self.batch_c(_VMAP_CURRENT, u)

    def node_means(self, values: np.ndarray) -> np.ndarray:
        """The area-weighted mean over the adjacent carrier triangles, per vertex."""
        total = np.zeros(self.n_nodes)
        area = np.zeros(self.n_nodes)
        for k in range(3):
            np.add.at(total, self.tris_c[:, k], values * self.areas)
            np.add.at(area, self.tris_c[:, k], self.areas)
        return np.where(area > 0, total / np.where(area > 0, area, 1.0), 0.0)


# --- Newton and the bias continuation ----------------------------------------------


def _damped(update: np.ndarray) -> np.ndarray:
    r"""Log damping: :math:`\operatorname{sign}(\delta)(1+\ln|\delta|)` beyond $V_T$."""
    size = np.abs(update)
    big = size > 1
    out = update.copy()
    out[big] = np.sign(update[big]) * (1 + np.log(size[big]))
    return out


class Solver:
    """Newton, equilibrium and bias continuation of one `System`."""

    def __init__(self, system: System) -> None:
        self.system = system
        section = system.section
        r = system.resolved
        self.net_nodes = system.node_means(np.asarray(r.carrier["net"]))
        self.delta_nodes = system.node_means(np.asarray(r.carrier["delta"]))
        self.contact_nodes = section.contact_nodes
        nodes = (
            np.concatenate(self.contact_nodes)
            if self.contact_nodes
            else np.zeros(0, int)
        )
        which = np.concatenate(
            [np.full(len(c), i) for i, c in enumerate(self.contact_nodes)]
        ).astype(int)
        self.cnodes, self.cwhich = nodes, which
        fixed = np.zeros(system.n_dof, dtype=bool)
        fixed[(nodes[:, None] * 3 + np.arange(3)).ravel()] = True
        passive = ~section.carrier_nodes
        fixed[(np.flatnonzero(passive)[:, None] * 3 + np.array([1, 2])).ravel()] = True
        self.fixed = fixed
        self.potential_only = np.ones(system.n_dof, dtype=bool)
        self.potential_only[0::3] = False
        self.last_voltages = None
        self.last_iterations = 0

    def neutral_guess(self) -> np.ndarray:
        r"""The charge-neutral potential, :math:`\operatorname{asinh}(C/2\delta)`."""
        u = np.zeros((self.system.n_nodes, 3))
        carrier = self.system.section.carrier_nodes
        u[carrier, 0] = np.arcsinh(
            self.net_nodes[carrier] / (2 * self.delta_nodes[carrier])
        )
        return u.ravel()

    def contact_values(self, voltages: np.ndarray) -> np.ndarray:
        """The Dirichlet values at the contact vertices, ``(n, 3)``."""
        v = voltages[self.cwhich] / VT
        psi = np.arcsinh(
            self.net_nodes[self.cnodes] / (2 * self.delta_nodes[self.cnodes])
        )
        return np.stack([psi + v, v, v], 1)

    def newton(
        self, u: np.ndarray, voltages: np.ndarray, *, frozen: bool = False
    ) -> tuple[np.ndarray, int, bool]:
        """Newton from ``u`` at ``voltages``: the state, iterations, converged."""
        system = self.system
        u = u.copy().reshape(-1, 3)
        u[self.cnodes] = self.contact_values(voltages)
        u = u.ravel()
        fixed = self.fixed | self.potential_only if frozen else self.fixed
        keep = sp.diags((~fixed).astype(float))
        pin = sp.diags(fixed.astype(float))
        for iteration in range(1, NEWTON_ITERATIONS + 1):
            residual = system.residual(u)
            residual[fixed] = 0.0
            jacobian = system.jacobian(u)
            if not frozen:
                _check_columns(jacobian, fixed)
            matrix = (keep @ jacobian + pin).tocsc()
            handle = factorize(matrix, general=True)
            try:
                update = -handle.solve(residual)
            finally:
                handle.free()
            if not np.all(np.isfinite(update)):
                return u, iteration, False
            done = np.max(np.abs(update)) < NEWTON_TOLERANCE
            u = u + _damped(update)
            if done:
                return u, iteration, True
        return u, NEWTON_ITERATIONS, False

    def equilibrium(self) -> np.ndarray:
        """The state at 0 V: Poisson at frozen quasi-Fermi potentials, then coupled."""
        zero = np.zeros(len(self.system.section.contacts))
        u, _, ok = self.newton(self.neutral_guess(), zero, frozen=True)
        if ok:
            u, _, ok = self.newton(u, zero)
        if not ok:
            at = _volts(zero, self.system.section.contacts)
            raise DriftDiffusionConvergenceError(
                f"The equilibrium solve ({at}) did not converge in "
                f"{NEWTON_ITERATIONS} Newton iterations, so no bias point converged. "
                "Refine the mesh where the doping changes, or check the doping for "
                "a unit slip (it is in m^-3)."
            )
        return u

    def sweep(self, targets: np.ndarray, report: Any) -> list[np.ndarray]:
        """The converged state at each row of ``targets`` (``(n_points, n_contacts)``).

        Steps of at most 0.2 V forward and 1 V reverse, secant predictor,
        halved on failure and grown by 1.5 after at most 5 iterations.
        """
        u = self.equilibrium()
        current = np.zeros(targets.shape[1])
        previous: tuple[np.ndarray, np.ndarray] | None = None
        out = []
        for target in targets:
            step = None
            while np.max(np.abs(target - current)) > 1e-12:
                remaining = target - current
                cap = FORWARD_STEP if remaining.max() > 0 else REVERSE_STEP
                step = cap if step is None else min(step, cap)
                size = np.max(np.abs(remaining))
                fraction = min(1.0, step / size)
                nxt = (
                    target.copy() if fraction == 1.0 else current + fraction * remaining
                )
                guess = u
                if previous is not None:
                    last = current - previous[1]
                    denom = float(last @ last)
                    if denom > 0:
                        guess = u + (u - previous[0]) * (
                            float((nxt - current) @ last) / denom
                        )
                new, iterations, ok = self.newton(guess, nxt)
                if not ok and guess is not u:
                    new, iterations, ok = self.newton(u, nxt)
                if not ok:
                    step = np.max(np.abs(nxt - current)) / 2
                    if step < STEP_FLOOR:
                        raise DriftDiffusionConvergenceError(
                            "The drift-diffusion solve did not converge between "
                            f"{_volts(current, self.system.section.contacts)} and "
                            f"{_volts(nxt, self.system.section.contacts)}: the last "
                            "converged bias is the first. Take a smaller step between "
                            "bias points, or refine the mesh where the potential "
                            "changes fastest."
                        )
                    continue
                previous, u, current = (u, current), new, nxt
                if iterations <= GROW_ITERATIONS:
                    step = step * 1.5
            out.append(u.copy())
            report(u, target)
        return out


def _volts(values: np.ndarray, names: tuple[str, ...]) -> str:
    return ", ".join(f"{n} = {v:.6g} V" for n, v in zip(names, values, strict=True))


def _check_columns(jacobian: sp.csr_matrix, fixed: np.ndarray) -> None:
    """Raise when a free column of the Jacobian is exactly zero or subnormal."""
    peak = np.asarray(abs(jacobian).max(axis=0).todense()).ravel()
    bad = np.flatnonzero(~fixed & (peak < np.finfo(float).tiny))
    if bad.size:
        node, comp = divmod(int(bad[0]), 3)
        raise DriftDiffusionConvergenceError(
            f"The Jacobian has a zero column (unknown {('psi', 'n', 'p')[comp]!r} of "
            f"vertex {node}, {bad.size} in all): the density there underflows or "
            "the vertex touches no element of its equation. Check the bias range "
            "against the doping and the mesh around that vertex."
        )


# --- the kept factors ---------------------------------------------------------------


def _converged_factor(solver: Solver, u: np.ndarray) -> Any:
    """The factorization of the Newton matrix at the converged state ``u``.

    Built as `Solver.newton` builds it (the fixed unknowns pinned), so the
    transposed solve on it is the adjoint of the converged state.
    """
    jacobian = solver.system.jacobian(u.ravel())
    _check_columns(jacobian, solver.fixed)
    keep = sp.diags((~solver.fixed).astype(float))
    pin = sp.diags(solver.fixed.astype(float))
    return factorize((keep @ jacobian + pin).tocsc(), general=True)


class _Factors:
    """The factorization of each bias point, an `Entry`'s handle.

    Attributes:
        handles: The factors in bias-point order (empty once freed).
    """

    def __init__(self, handles: list[Any]) -> None:
        self.handles = handles

    @property
    def nbytes(self) -> int:
        """The factors' bytes."""
        return sum(int(h.nbytes) for h in self.handles)

    def shared(self) -> dict[int, int]:
        """The factors share nothing with other entries."""
        return {}

    def free(self, *, return_plans: bool = False) -> None:
        """Free every factor."""
        del return_plans
        for handle in self.handles:
            handle.free()
        self.handles = []


# --- readouts -----------------------------------------------------------------------


def doping_components(
    system: System, contacts: tuple[np.ndarray, ...]
) -> list[np.ndarray]:
    """The vertices of each contact's doping-connected component.

    Carrier vertices of one sign of the net doping, connected through the
    carrier triangles' edges, that touch the contact.
    """
    n = system.n_nodes
    sign = np.sign(system.node_means(np.asarray(system.resolved.carrier["net"])))
    tris = system.tris_c
    pairs = np.concatenate([tris[:, [0, 1]], tris[:, [0, 2]], tris[:, [1, 2]]])
    same = sign[pairs[:, 0]] == sign[pairs[:, 1]]
    pairs = pairs[same]
    graph = sp.coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)
    )
    _, label = scipy.sparse.csgraph.connected_components(graph, directed=False)
    out = []
    for nodes in contacts:
        labels = np.unique(label[nodes])
        member = np.isin(label, labels) & system.section.carrier_nodes
        out.append(member)
    return out


def unresolved_debye_length(
    system: System, states: list[np.ndarray], bias: np.ndarray, contacts: tuple
) -> str | None:
    r"""The message of an element that does not resolve its Debye length, or None.

    An element holds space charge at a bias point when its mean
    :math:`|\hat p - \hat n + \hat C_e|` reaches a tenth of its net doping
    :math:`|\hat C_e|`; it is unresolved when its longest edge exceeds
    :math:`1.5\,L_D`, with :math:`L_D = \sqrt{\varepsilon V_T / (q|C_e|)}`.
    Quasi-neutral elements never count, however coarse: the Debye length
    matters only where the potential bends.
    """
    carrier = system.carrier
    net = carrier["net"]
    x = system.x_c
    edges = x[:, _EDGE_J] - x[:, _EDGE_I]
    longest = np.sqrt(np.max(np.sum(edges**2, axis=2), axis=1))
    # (L_D / L_0)^2 = lam2 / |C_e| in the scaled units of the residual
    debye = np.sqrt(carrier["lam2"] / np.where(net != 0, np.abs(net), np.inf))
    ratio = longest / np.where(debye > 0, debye, np.inf)
    coarse = ratio > DEBYE_RATIO
    if not coarse.any():
        return None
    first = np.full(len(net), -1)
    for k, u in enumerate(states):
        local = u[system.tris_c]
        n = carrier["delta"][:, None] * np.exp(local[:, :, 0] - local[:, :, 1])
        h = carrier["delta"][:, None] * np.exp(local[:, :, 2] - local[:, :, 0])
        rho = np.mean(h - n, axis=1) + net
        charged = coarse & (np.abs(rho) >= SPACE_CHARGE_FRACTION * np.abs(net))
        first[charged & (first < 0)] = k
    flagged = np.flatnonzero(first >= 0)
    if not flagged.size:
        return None
    worst = flagged[np.argmax(ratio[flagged])]
    where = x[worst].mean(axis=0) * L0 * 1e6
    k = int(first[worst])
    length = debye[worst] * L0 * 1e9
    density = abs(net[worst]) * float(system.resolved.scale)
    return (
        f"{flagged.size} elements with space charge are coarser than "
        f"{DEBYE_RATIO} Debye lengths. The worst, at (x, y) = ({where[0]:.4g}, "
        f"{where[1]:.4g}) um, has its longest edge {ratio[worst]:.3g} times "
        f"L_D = {length:.3g} nm (net doping {density:.3g} m^-3) at bias point {k} "
        f"({_volts(bias[k], contacts)}). Refine the mesh to at most "
        f"{DEBYE_RATIO} L_D over the depletion region at the most reverse bias."
    )


@dataclasses.dataclass
class _Readout:
    states: list[np.ndarray] = dataclasses.field(default_factory=list)
    current: list[np.ndarray] = dataclasses.field(default_factory=list)
    charge: list[np.ndarray] = dataclasses.field(default_factory=list)
    density: list[np.ndarray] = dataclasses.field(default_factory=list)


class DriftDiffusionRule:
    """Host-side forward of a `DriftDiffusion` problem on a `Model`.

    Only ohmic contacts and DC bias are solved. A traced solve differentiates
    through the converged states: `vjp_problem` resolves the coefficients in
    JAX, the host solves them, and the backward is one adjoint solve per bias
    point on the factorization the forward kept, contracted with the JAX
    derivative of the residual against the coefficients.
    """

    #: The operator family (a key of `sensitivity.PROPERTIES`).
    form = "drift_diffusion"
    physics = "semiconductor"
    problem_name = "drift-diffusion"
    differentiable_outputs: ClassVar[frozenset[str]] = frozenset({"states"})

    def __init__(
        self,
        model: Model,
        problem: DriftDiffusion,
        options: SolverOptions,
        *,
        comm: Any = None,
    ) -> None:
        """Check the model and problem (see `gfem.DriftDiffusion`).

        Raises:
            TypeError: ``problem`` is not a `gfem.DriftDiffusion`.
            ValueError: ``linear_solver`` is not ``"auto"`` or ``"direct"``; the
                model has no contact; a bias key is not a contact; a doping
                region is not a carrier region; a region gives one lifetime.
            NotImplementedError: A mesh that is not a cross-section, a periodic
                pair, a GPU, a `Schottky` or `Gate` contact.
            MissingMaterialPropertyError: A carrier region lacks a row.
        """
        del comm
        if not isinstance(problem, DriftDiffusion):
            raise TypeError(f"Expected gfem.DriftDiffusion, got {problem!r}.")
        if options.linear_solver not in ("auto", "direct"):
            raise ValueError(
                "A DriftDiffusion solve factorizes its Jacobian directly: "
                "linear_solver must be 'auto' or 'direct', got "
                f"{options.linear_solver!r}."
            )
        if problem.frequencies:
            raise NotImplementedError(
                "DriftDiffusion small-signal frequencies are not solved yet in this "
                "version of gfem: leave frequencies empty."
            )
        if options.device != "cpu":
            raise NotImplementedError(
                f"DriftDiffusion has no GPU path in this version of gfem "
                f"(device={options.device!r}): solve with device='cpu'."
            )
        mesh = model.mesh
        if model._periodic:  # noqa: SLF001
            raise NotImplementedError(
                "DriftDiffusion does not support periodic pairs in this version of "
                f"gfem, but the model has {model._periodic[0].label}."  # noqa: SLF001
            )
        if mesh.section_thickness is None:
            raise NotImplementedError(
                "DriftDiffusion solves the cross-section of a waveguide: read the "
                "mesh with gfem.Mesh.from_gmsh_cross_section."
            )
        #: The problem, or its coefficients (`Resolved`) on a traced solve's host.
        self.problem: Any = problem
        #: The problem as built.
        self.spec = problem
        self.options = options
        self._mesh = mesh
        # the model of a traced solve, for `vjp_problem` to resolve its leaves
        self._model: Model | None = model
        self._traced = is_traced((model, problem))
        self._resolved: Resolved | None = None
        contacts = _contacts(model)
        if not contacts:
            raise ValueError(
                "DriftDiffusion needs a contact: give the model gfem.Ohmic "
                "boundaries on the surfaces that carry the bias."
            )
        for contact in contacts:
            if not isinstance(contact, Ohmic):
                raise NotImplementedError(
                    f"{type(contact).__name__} contacts (on {contact.surface!r}) are "
                    "not solved yet: this version solves Ohmic contacts."
                )
        self.contacts = tuple(c.surface for c in contacts)
        unknown = [n for n in problem._contacts if n not in self.contacts]  # noqa: SLF001
        if unknown:
            raise ValueError(
                f"DriftDiffusion bias names {unknown[0]!r}, which is not a contact "
                f"of the model (its contacts: {list(self.contacts)})."
            )
        domain = model._domain_of("semiconductor")  # noqa: SLF001
        self.active = np.asarray(domain.active)
        self._carrier_excluded = domain.excluded
        self.regions = tuple(
            r for r in mesh.volumes if self.active[mesh.elements(r)].any()
        )
        poisson = model._domain_of("em")  # noqa: SLF001
        self._poisson_excluded = poisson.excluded
        self._poisson_regions = tuple(
            r
            for r in mesh.volumes
            if np.asarray(poisson.active)[mesh.elements(r)].any()
        )
        for doping in problem.doping:
            outside = [r for r in doping.regions if r not in self.regions]
            if outside:
                raise ValueError(
                    f"Doping names {outside[0]!r}, which is not a carrier region "
                    f"(the carrier regions: {list(self.regions)}). A region excluded "
                    "with excluded={'semiconductor': ...} carries no carriers."
                )
        _check_materials(model, self.regions, self.active)
        self._section = section_of(model)

    def vjp_problem(self, problem: Any) -> Resolved:
        """The solve's coefficients, resolved in JAX from the traced model and problem.

        The doping means, mobilities, lifetimes, trap, Auger and permittivity
        rows and the bias table are the leaves of the host solve; the model's
        own leaves reach them through ordinary JAX differentiation of this
        resolution, so the solve's custom derivative sees coefficients only.
        """
        model, self._model = self._model, None
        if model is None:  # pragma: no cover - a rule resolves once
            raise RuntimeError("The drift-diffusion rule has resolved its leaves.")
        self._resolved = resolve(model, problem, self._section, self.contacts)
        return self._resolved

    # --- the differentiation interface ----------------------------------------------

    #: The coefficients that only the readouts read, outside the host solve.
    _READOUT_LEAVES: ClassVar[frozenset[str]] = frozenset(
        {
            ".donor",
            ".acceptor",
            ".scale",
            ".carrier['scale']",
            ".coordinates_carrier",
            ".coordinates_poisson",
        }
    )

    def role(self, kind: tuple) -> str:
        """``"read"`` if the host solve depends on input ``kind``.

        The coefficients are the solve's leaves (`Resolved`), except those the
        readouts alone read (`_READOUT_LEAVES`, differentiated by JAX outside
        the solve); every model leaf reaches the solve through them, so the
        model's own leaves are unread, and the node coordinates are read and
        refused (`unsupported_input`).
        """
        if kind[0] == "nodes":
            return "read"
        if kind[0] == "problem":
            return "unread" if kind[1] in self._READOUT_LEAVES else "read"
        return "unread"

    def unsupported_input(self, kind: tuple) -> str | None:
        """Why a read input cannot be differentiated: the node coordinates."""
        if kind[0] == "nodes":
            return (
                "gradients of drift-diffusion results with respect to mesh node "
                "coordinates (shape gradients) are not available in this version "
                "of gfem; they are a follow-up"
            )
        return None

    def nondifferentiable_output(self, name: str) -> str:
        """The error message for a cotangent on output ``name``."""
        return (
            f"gfem cannot differentiate the {self.problem_name} output {name!r} in "
            "this version. Wrap it in jax.lax.stop_gradient to use its value "
            "without its derivative."
        )

    def output_specs(self, model: Model) -> dict[str, jax.ShapeDtypeStruct]:
        """Shape and dtype of each forward output (from the mesh topology)."""
        del model
        n_nodes = self._section.n_nodes
        n_contacts = len(self.contacts)
        return {
            "states": jax.ShapeDtypeStruct(
                (self.spec.n_points, n_nodes, 3), jnp.float64
            ),
            "weights": jax.ShapeDtypeStruct((n_contacts, n_nodes), jnp.float64),
            "fallback": jax.ShapeDtypeStruct((n_contacts,), jnp.float64),
        }

    # --- the forward ---------------------------------------------------------------

    def forward(
        self, model: Model, *, keep: bool, request: SolveRequest | None = None
    ) -> tuple[dict[str, Any], Entry | None]:
        """Solve every bias point.

        With ``keep`` (a traced solve) the Jacobian at each converged state is
        factorized and kept for the backward pass; an untraced solve keeps
        nothing.

        Returns:
            ``{"states": (n_points, n_nodes, 3)}`` in units of $V_T$, the
            doping-component weights of each contact (the terminal currents
            and charges' weights, ``(n_contacts, n_nodes)``) and which
            contacts fall back to their own reaction, and, if ``keep``, the
            cache entry holding the factors, and the coefficients, for
            `result`.
        """
        del request
        if self._traced:
            # the host model holds the concrete rows the traced one could not check
            _check_materials(model, self.regions, self.active)
        section = section_of(model)
        resolved = (
            self.problem
            if isinstance(self.problem, Resolved)
            else resolve(model, self.spec, section, self.contacts)
        )
        system = System(section, resolved)
        solver = Solver(system)
        components = doping_components(system, section.contact_nodes)
        weights, fallback = self._weights(components)
        if fallback.any():
            names = [c for c, f in zip(self.contacts, fallback, strict=True) if f]
            warnings.warn(
                f"Contacts {names} share a doping-connected region, so their "
                "terminal current is each contact's own reaction, which loses "
                "the reverse-bias leakage to round-off. Doping the region "
                "between the contacts of different type separates them.",
                UserWarning,
                stacklevel=5,
            )
        states: list[np.ndarray] = []
        factors: list[Any] = []

        def record(u: np.ndarray, voltages: np.ndarray) -> None:
            del voltages
            states.append(u.reshape(-1, 3).copy())
            if keep:
                factors.append(_converged_factor(solver, u))

        targets = np.asarray(resolved.voltages)
        try:
            solver.sweep(targets, record)
            message = unresolved_debye_length(system, states, targets, self.contacts)
            if message is not None:
                warnings.warn(message, UnresolvedDebyeLengthWarning, stacklevel=5)
        except BaseException:
            for handle in factors:
                handle.free()
            raise
        stack = np.stack(states)
        outputs = {
            "states": stack,
            "weights": np.stack(weights),
            "fallback": fallback.astype(float),
            "resolved": resolved,
        }
        if not keep:
            return outputs, None
        entry = Entry(
            physics=self.physics,
            handle=_Factors(factors),
            fields={"states": stack},
        )
        return outputs, entry

    def _weights(
        self, components: list[np.ndarray]
    ) -> tuple[list[np.ndarray], np.ndarray]:
        """The terminal-current weight of each contact, and which fall back.

        A contact falls back to its own reaction when its component holds a
        vertex of another contact's.
        """
        fallback = np.zeros(len(components), dtype=bool)
        for i, a in enumerate(components):
            for j, b in enumerate(components):
                if i != j and (a & b).any():
                    fallback[i] = True
        return [c.astype(float) for c in components], fallback

    # --- the backward ----------------------------------------------------------------

    def backward(
        self,
        model: Model,
        entry: Entry,
        cotangents: dict[str, np.ndarray],
        *,
        wanted: frozenset | None = None,
    ) -> list:
        r"""The coefficients' cotangents from the states' cotangent.

        At each bias point the converged state solves :math:`F(U, P) = 0`, so
        with :math:`J^T\lambda = \bar U` on the factorization the forward kept,
        :math:`\bar P = -(\partial F/\partial P)^T\lambda`, the JAX pull-back
        of :math:`\lambda` through the residual (`explicit_problem`). The form
        passes have nothing to contract: no pairs.
        """
        from gfem._engine import drift_diffusion_jax as dj  # noqa: PLC0415

        wanted = wanted or frozenset()
        resolved = self.problem
        states = entry.fields["states"]
        ubar = np.asarray(cotangents["states"], dtype=float)
        total = jax.tree.map(jnp.zeros_like, jax.tree.map(jnp.asarray, resolved))
        for k, handle in enumerate(entry.handle.handles):
            if not ubar[k].any():
                continue
            adjoint = handle.solve(ubar[k].ravel(), transpose=True)
            grad = dj.pullback(
                states[k], adjoint.reshape(-1, 3), resolved, k, self._section
            )
            total = jax.tree.map(jnp.add, total, grad)
        leaves, _ = jax.tree_util.tree_flatten_with_path(total)
        self._explicit = {
            ("problem", jax.tree_util.keystr(path)): np.asarray(leaf)
            for path, leaf in leaves
            if ("problem", jax.tree_util.keystr(path)) in wanted
        }
        return []

    def explicit_problem(self) -> dict[tuple, np.ndarray]:
        """The coefficients' cotangents of the last backward, by input kind."""
        return getattr(self, "_explicit", {})

    # --- the result -----------------------------------------------------------------

    def result(self, outputs: dict[str, Any]) -> DriftDiffusionResult:
        """The public result from the forward outputs.

        The readouts are JAX functions of the states and of the coefficients,
        so a traced solve differentiates them (`gfem._engine.drift_diffusion_jax`).
        """
        from gfem._engine import drift_diffusion_jax as dj  # noqa: PLC0415

        mesh = self._mesh
        section = self._section
        resolved: Resolved = outputs.get("resolved", self._resolved)
        thickness = float(mesh.section_thickness or 1.0)
        states = jnp.asarray(outputs["states"])
        read = dj.readouts(
            states,
            jnp.asarray(outputs["weights"]),
            jnp.asarray(outputs["fallback"]),
            resolved,
            section,
            thickness,
        )
        still = Mesh(mesh.imported_nodes, mesh._topology)  # noqa: SLF001
        n = section.n_section_nodes
        ids = section.node_ids

        def space(regions, excluded, kind, order):
            built, fes, _ = fe_space(still, regions, excluded, kind, order)
            return built, fes

        def template(regions, excluded, quantity, unit, kind, order):  # noqa: PLR0917
            _, fes = space(regions, excluded, kind, order)
            return Field(
                coefficients=jnp.zeros(fes.ndof),
                mesh=mesh,
                quantity=quantity,
                unit=unit,
                space=kind,
                order=order,
                support=regions,
                _excluded=excluded,
            )

        def vertex_fields(regions, excluded, values):
            """``values`` ``(points, len(ids))`` onto the h1 dofs, both faces."""
            built, fes = space(regions, excluded, "h1", 1)
            dofs = vertex_dofs(fes, built)
            out = jnp.zeros((values.shape[0], fes.ndof))
            for face in (ids, ids + n):
                d = dofs[face]
                keep = d >= 0
                out = out.at[:, d[keep]].set(values[:, keep])
            return out

        def tet_fields(regions, excluded, values):
            """``values`` ``(points, n_carrier_triangles)`` onto the l2 order-0 dofs."""
            built, fes = space(regions, excluded, "l2", 0)
            gf = ngs.GridFunction(fes)
            gf.Set(p0(built, np.arange(len(still.tetrahedra), dtype=float)))
            tet = np.rint(gf.vec.FV().NumPy()).astype(np.int64)
            # the carrier triangle each tetrahedron stands for (-1: none)
            source = np.full(len(still.tetrahedra), -1)
            for k in range(3):
                source[3 * section.carrier_index + k] = np.arange(
                    len(section.carrier_index)
                )
            pick = source[tet]
            return jnp.where(pick >= 0, values[:, np.maximum(pick, 0)], 0.0)

        psi = vertex_fields(
            self._poisson_regions, self._poisson_excluded, states[:, :, 0] * VT
        )
        carriers = (self.regions, self._carrier_excluded)
        mask = jnp.asarray(section.carrier_nodes)
        e_coef = vertex_fields(*carriers, read.electrons)
        h_coef = vertex_fields(*carriers, read.holes)
        fn_coef = vertex_fields(*carriers, jnp.where(mask, states[:, :, 1] * VT, 0.0))
        fp_coef = vertex_fields(*carriers, jnp.where(mask, states[:, :, 2] * VT, 0.0))
        jx = tet_fields(*carriers, read.density[:, :, 0])
        jy = tet_fields(*carriers, read.density[:, :, 1])
        net = resolved.donor - resolved.acceptor
        doping = tet_fields(*carriers, net[None, :])[0]
        bias = resolved.voltages
        return DriftDiffusionResult(
            contacts=self.contacts,
            bias=bias,
            current=read.current,
            charge=read.charge,
            doping=dataclasses.replace(
                template(*carriers, "N", "1/m^3", "l2", 0), coefficients=doping
            ),
            _potential=template(
                self._poisson_regions, self._poisson_excluded, "V", "V", "h1", 1
            ),
            _carrier=template(*carriers, "n", "1/m^3", "h1", 1),
            _carrier_l2=template(*carriers, "J", "A/m^2", "l2", 0),
            _psi=psi,
            _electrons=e_coef,
            _holes=h_coef,
            _phi_n=fn_coef,
            _phi_p=fp_coef,
            _jx=jx,
            _jy=jy,
            _thickness=thickness,
        )


def _check_materials(
    model: Model, regions: tuple[str, ...], active: np.ndarray
) -> None:
    """Raise when a carrier region lacks a row, or gives one lifetime of two.

    A traced model's values are not read: whether a row is given is what the
    structure says, and the host solve checks the values.
    """
    mesh = model.mesh
    traced = is_traced(model.materials)
    needed = ("intrinsic_carrier_density", "mobility")
    missing = []
    for region in regions:
        material = model.materials.get(region)
        missing += [
            (region, name)
            for name in needed
            if material is None or getattr(material, name, None) is None
        ]
    if not traced:
        ni = element_values(model, "intrinsic_carrier_density")
        for region in regions:
            tets = mesh.elements(region)
            tets = tets[active[tets]]
            if (
                np.isnan(ni[tets]).any()
                and (region, "intrinsic_carrier_density") not in missing
            ):
                missing.append((region, "intrinsic_carrier_density"))
    if missing:
        raise MissingMaterialPropertyError(missing, "semiconductor")
    taus = [] if traced else [element_values(model, name) for name in _SRH]
    for region in regions:
        tets = mesh.elements(region)
        tets = tets[active[tets]]
        if traced:
            material = model.materials[region]
            given = [getattr(material, name) is not None for name in _SRH]
        else:
            given = [bool(~np.isnan(t[tets]).all()) for t in taus]
        if given[0] != given[1]:
            raise ValueError(
                f"Region {region!r} gives one carrier lifetime only: give both "
                "electron_lifetime and hole_lifetime, or neither (no SRH)."
            )
    for region in regions:
        law = model.materials[region].mobility
        if getattr(law, "saturation_velocity", None) is not None:
            raise NotImplementedError(
                f"Region {region!r}: field saturation of the mobility is not "
                "solved yet in this version of gfem: use saturation=False."
            )
