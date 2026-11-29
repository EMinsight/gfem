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
#: The residual, relative to its round-off scale, at or below which a Newton
#: solve has converged whatever its update. The scale of a row is
#: :math:`\sum_j |J_{ij}|\,(1 + |u_j|)`, the change of the row when every unknown
#: moves by one unit of its magnitude (or of $V_T$), so the residual of the
#: representable state nearest the solution is half an ulp of it, and the
#: evaluation's round-off a few ulp per term. A state there satisfies its
#: equations as well as double precision can tell; its update is round-off
#: amplified, not a correction, wherever the Jacobian is nearly singular: the
#: quasi-Fermi potential of an inversion layer is tied to its contact only
#: through the nearly empty band of the depletion region below it, a
#: conductance $10^{16}$ times smaller than the layer's own. 64 ulp leaves room
#: for the dozens of terms a vertex row sums (six triangles, two edges each, the
#: charge and the recombination).
FLOOR_RESIDUAL = 64 * float(np.finfo(float).eps)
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

#: The field (V/m) added in quadrature to $|\nabla\phi|$ before the saturation law
#: reads it: far below any physical field (the law's knee sits near
#: $v_\mathrm{sat}/\mu \approx 10^{5}$ V/m or more), where it changes the
#: mobility by $(\mu\epsilon/v_\mathrm{sat})^\beta \lesssim 10^{-9}$, and it
#: keeps the norm differentiable where the field vanishes (equilibrium).
FIELD_FLOOR = 1e-3
#: The thermionic velocities (m/s) of silicon's Schottky contacts, electrons
#: and holes: $A^{**}T^2/(qN_{c,v})$ with $A^{**}$ 110 and 32 A/(cm^2 K^2) and
#: $N_c$, $N_v$ 2.86e19 and 1.83e19 cm^-3.
THERMIONIC_VELOCITY = (2.2e4, 9.8e3)
#: The scale of a Robin (thermionic) row against the continuity rows:
#: $L_0 / (\mu_0 V_T)$.
ROBIN_SCALE = L0 / (MU0 * VT)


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
# every ordered vertex pair of a triangle, row by column (the diagonal's flux is zero)
_ROW, _COL = np.meshgrid(np.arange(3), np.arange(3), indexing="ij")


# --- the element function ---------------------------------------------------------


def bernoulli(x: jax.Array) -> jax.Array:
    r""":math:`B(x) = x / (e^x - 1)`, with a series below :math:`|x| < 10^{-4}`."""
    small = jnp.abs(x) < 1e-4
    safe = jnp.where(small, 1.0, x)
    return jnp.where(small, 1.0 - x / 2 + x * x / 12, safe / jnp.expm1(safe))


def _geometry(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    r"""The area and the gradients :math:`\nabla\lambda_i` of the P1 hat functions.

    The gradients are ``(3, 2)``.
    """
    a, b = x[1] - x[0], x[2] - x[0]
    det = a[0] * b[1] - a[1] * b[0]
    area = jnp.abs(det) / 2
    g1 = jnp.stack([b[1], -b[0]]) / det
    g2 = jnp.stack([-a[1], a[0]]) / det
    return area, jnp.stack([-g1 - g2, g1, g2])


def _stiffness(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    r"""The area and the P1 stiffness :math:`|e|\nabla\lambda_i\cdot\nabla\lambda_j`."""
    area, grad = _geometry(x)
    return area, area * grad @ grad.T


def _stiffness_sum(K: jax.Array, psi: jax.Array) -> jax.Array:
    r"""The row sums of :math:`K_{ij}(\psi_j - \psi_i)` over :math:`j \ne i`.

    Equal to :math:`(K\psi)_i` because the rows of $K$ sum to zero, but formed
    from potential differences: a potential near $-16\,V_T$ over a neutral
    region would otherwise leave a round-off of $10^{-16}\cdot16$ per row, which
    the continuity rows' near-singular operators amplify to updates far above
    the Newton tolerance.
    """
    return jnp.sum(K * (1 - jnp.eye(3)) * (psi[None, :] - psi[:, None]), 1)


def _mobilities(u: jax.Array, x: jax.Array, p: dict) -> tuple[jax.Array, jax.Array]:
    r"""The element's electron and hole mobilities, m^2/(V s), with field saturation.

    :math:`\mu = \mu_0 / (1 + (\mu_0 F / v_\mathrm{sat})^\beta)^{1/\beta}` with
    :math:`F = \sqrt{|\nabla\phi|^2 + \epsilon^2}` the field of the carrier's
    quasi-Fermi potential, which is parallel to its current; an element
    without a saturation velocity keeps :math:`\mu_0` exactly (the factor is
    1.0, never a rounded value close to it).
    """
    _, grad = _geometry(x)
    out = []
    for k, name in ((1, "n"), (2, "p")):
        mu = p["mu" + name]
        slope = grad.T @ u[:, k] * (VT / L0)
        field = jnp.sqrt(jnp.sum(slope**2) + FIELD_FLOOR**2)
        on = p["sat_" + name] > 0.5
        # the unselected branch reads a harmless 1, so no nan reaches its derivative
        ratio = jnp.where(on, mu * field * p["inv_vsat_" + name], 1.0)
        beta = p["beta_" + name]
        out.append(mu * jnp.where(on, (1.0 + ratio**beta) ** (-1.0 / beta), 1.0))
    return out[0], out[1]


def _densities(u: jax.Array, p: dict) -> tuple[jax.Array, jax.Array]:
    """The scaled electron and hole densities at the vertices."""
    return (
        p["delta"] * jnp.exp(u[:, 0] - u[:, 1]),
        p["delta"] * jnp.exp(u[:, 2] - u[:, 0]),
    )


def _recombination(u: jax.Array, n: jax.Array, h: jax.Array, p: dict) -> jax.Array:
    r"""The scaled net recombination: Shockley-Read-Hall plus Auger.

    :math:`\hat R = (\hat n\hat p - \delta^2)\,[\,s / (\tau_p(\hat n + \hat n_1)
    + \tau_n(\hat p + \hat p_1)) + a_n \hat n + a_p \hat p\,]`, with
    :math:`\hat n\hat p - \delta^2 = \delta^2\,(e^{\phi_p - \phi_n} - 1)` formed
    from the quasi-Fermi splitting, so it vanishes exactly in equilibrium.
    """
    delta, trap = p["delta"], p["trap"]
    srh = p["srh"] / (
        p["taup"] * (n + delta * jnp.exp(trap))
        + p["taun"] * (h + delta * jnp.exp(-trap))
    )
    excess = delta**2 * jnp.expm1(u[:, 2] - u[:, 1])
    return excess * (srh + p["auger_n"] * n + p["auger_p"] * h)


def _sg_fluxes(
    u: jax.Array, n: jax.Array, h: jax.Array, i: Any, j: Any
) -> tuple[jax.Array, jax.Array]:
    r"""The Scharfetter-Gummel electron and hole fluxes from vertex ``i`` to ``j``.

    :math:`\hat n_j B(\Delta\psi) - \hat n_i B(-\Delta\psi)
    = -\hat n_j B(\Delta\psi)\,(e^{\phi_{n,j} - \phi_{n,i}} - 1)` and
    :math:`\hat p_i B(\Delta\psi) - \hat p_j B(-\Delta\psi)
    = -\hat p_i B(\Delta\psi)\,(e^{\phi_{p,j} - \phi_{p,i}} - 1)`, with
    :math:`\Delta\psi = \psi_j - \psi_i`, unweighted. The drift and diffusion
    terms of a full band cancel to the net flux, which the difference form would
    leave at their round-off: through the nearly empty band of a depletion region
    that round-off drives quasi-Fermi updates of order one. The product form
    errs by the round-off of the net flux, and is exactly zero in equilibrium.
    """
    delta = u[j, 0] - u[i, 0]
    plus = bernoulli(delta)
    f_n = -n[j] * plus * jnp.expm1(u[j, 1] - u[i, 1])
    f_p = -h[i] * plus * jnp.expm1(u[j, 2] - u[i, 2])
    return f_n, f_p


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
    mun, mup = _mobilities(u, x, p)
    weight = -K * (1 - jnp.eye(3))
    edge_n, edge_p = _sg_fluxes(u, n, h, _ROW, _COL)
    flux_n = (mun / MU0) * jnp.sum(weight * edge_n, 1)
    flux_p = (mup / MU0) * jnp.sum(weight * edge_p, 1)
    lumped = area / 3
    rate = _recombination(u, n, h, p)
    return jnp.stack(
        [
            p["lam2"] * _stiffness_sum(K, psi) - lumped * (h - n + p["net"]),
            flux_n - KAPPA * lumped * rate,
            flux_p + KAPPA * lumped * rate,
        ],
        1,
    )


def poisson_residual(u: jax.Array, x: jax.Array, p: dict) -> jax.Array:
    """The residual of a Poisson-only triangle, ``(3, 3)``: its psi column alone."""
    _, K = _stiffness(x)
    psi = u[:, 0]
    zero = jnp.zeros(3)
    return jnp.stack([p["lam2"] * _stiffness_sum(K, psi), zero, zero], 1)


def element_storage(u: jax.Array, x: jax.Array, p: dict) -> jax.Array:
    r"""The carrier content of a carrier triangle, ``(3, 3)``: vertex by (psi, n, p).

    The time derivative of the residual: the electron row of the vertex holds
    :math:`-\kappa\,|b_i|\,\hat n_i` and the hole row :math:`+\kappa\,|b_i|\,\hat p_i`,
    lumped at the vertex like the recombination, and the Poisson row nothing
    (the potential is quasi-static). Its Jacobian is the storage matrix $M$ of the
    small-signal system :math:`(J + i\omega M)\,\delta u`.
    """
    area, _ = _stiffness(x)
    n, h = _densities(u, p)
    lumped = KAPPA * area / 3
    return jnp.stack([jnp.zeros(3), -lumped * n, lumped * h], 1)


def element_edge_fluxes(u: jax.Array, x: jax.Array, p: dict) -> jax.Array:
    """The scaled electron and hole flux of each edge ``(i, j)``, ``(3, 2)``.

    Row ``i`` of the continuity residual gains the flux and row ``j`` loses it,
    exactly: a sum weighted by :math:`w_i - w_j` cancels where the weights are
    equal, which a sum of the vertex residuals does not to the last bit.
    """
    _, K = _stiffness(x)
    n, h = _densities(u, p)
    mun, mup = _mobilities(u, x, p)
    weight = -K[_EDGE_I, _EDGE_J]
    f_n, f_p = _sg_fluxes(u, n, h, _EDGE_I, _EDGE_J)
    return jnp.stack([(mun / MU0) * weight * f_n, (mup / MU0) * weight * f_p], 1)


def element_current(u: jax.Array, x: jax.Array, p: dict) -> jax.Array:
    """The in-plane current density of a triangle, A/m^2, ``(2,)``.

    The Scharfetter-Gummel current density along each edge, reduced to one
    vector by least squares over the three edge tangents.
    """
    n, h = _densities(u, p)
    mun, mup = _mobilities(u, x, p)
    c0 = p["scale"]
    tangent = x[_EDGE_J] - x[_EDGE_I]
    length = jnp.sqrt(jnp.sum(tangent**2, 1))
    f_n, f_p = _sg_fluxes(u, n, h, _EDGE_I, _EDGE_J)
    along = (Q * VT * c0 / (L0 * length)) * (mun * f_n + mup * f_p)
    unit = tangent / length[:, None]
    return jnp.linalg.solve(unit.T @ unit, unit.T @ along)


def thermionic_terms(u: jax.Array, p: dict) -> jax.Array:
    r"""The thermionic rates of a Schottky vertex, ``(2,)``: electron, hole.

    :math:`\hat b_n = s_n w (\hat n - \hat n_{0B})` and
    :math:`\hat b_p = s_p w (\hat p - \hat p_{0B})`, the particle flux into
    the metal through the vertex's share of the contact edges (``w``, in
    units of $L_0$), scaled like the continuity rows. The electron current
    into the device is :math:`q(b_n - b_p)`.

    Args:
        u: The vertex's unknowns, in $V_T$.
        p: Its coefficients: ``delta``, the surface densities ``n0``, ``p0``,
            the weight ``w`` and the scaled velocities ``sn``, ``sp``.
    """
    n = p["delta"] * jnp.exp(u[0] - u[1])
    h = p["delta"] * jnp.exp(u[2] - u[0])
    return jnp.stack(
        [p["sn"] * p["w"] * (n - p["n0"]), p["sp"] * p["w"] * (h - p["p0"])]
    )


def thermionic_residual(u: jax.Array, p: dict) -> jax.Array:
    """The Robin rows of a Schottky vertex, ``(3,)``.

    Nothing in psi, minus the electron rate in the electron row, plus the hole
    rate in the hole row.
    """
    rate = thermionic_terms(u, p)
    return jnp.stack([jnp.zeros(()), -rate[0], rate[1]])


_VMAP_RESIDUAL = jax.jit(jax.vmap(element_residual))
_VMAP_JACOBIAN = jax.jit(jax.vmap(jax.jacfwd(element_residual)))
_VMAP_POISSON = jax.jit(jax.vmap(poisson_residual))
_VMAP_POISSON_JACOBIAN = jax.jit(jax.vmap(jax.jacfwd(poisson_residual)))
_VMAP_STORAGE_JACOBIAN = jax.jit(jax.vmap(jax.jacfwd(element_storage)))
_VMAP_EDGES = jax.jit(jax.vmap(element_edge_fluxes))
_VMAP_CURRENT = jax.jit(jax.vmap(element_current))
_VMAP_ROBIN = jax.jit(jax.vmap(thermionic_residual))
_VMAP_ROBIN_JACOBIAN = jax.jit(jax.vmap(jax.jacfwd(thermionic_residual)))
_VMAP_ROBIN_TERMS = jax.jit(jax.vmap(thermionic_terms))
_VMAP_ROBIN_TERMS_JACOBIAN = jax.jit(jax.vmap(jax.jacfwd(thermionic_terms)))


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
        kinds: ``"ohmic"``, ``"schottky"`` or ``"gate"`` of each contact.
        contact_nodes: The carrier vertices of each contact (none for a gate).
        contact_poisson: Every vertex of each contact's surface in the solve.
        contact_edges: The surface's in-plane edges (pairs of carrier
            vertices) of each contact, ``(m, 2)``.
    """

    node_ids: np.ndarray
    carrier_tris: np.ndarray
    poisson_tris: np.ndarray
    carrier_index: np.ndarray
    poisson_index: np.ndarray
    carrier_nodes: np.ndarray
    contacts: tuple[str, ...]
    kinds: tuple[str, ...]
    contact_nodes: tuple[np.ndarray, ...]
    contact_poisson: tuple[np.ndarray, ...]
    contact_edges: tuple[np.ndarray, ...]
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
    contact_nodes, contact_poisson, contact_edges = [], [], []
    for contact in contacts:
        corners = np.asarray(mesh.triangles)[mesh.elements(contact.surface)] % n
        nodes = local[np.unique(corners)]
        nodes = nodes[nodes >= 0]
        contact_poisson.append(nodes)
        contact_nodes.append(nodes[carrier_nodes[nodes]])
        # the quadrilaterals of the slab's side face split into two triangles:
        # their edges between distinct section vertices are the in-plane edges
        pairs = local[corners[:, [[0, 1], [0, 2], [1, 2]]].reshape(-1, 2)]
        pairs = np.sort(pairs, axis=1)
        pairs = pairs[(pairs[:, 0] >= 0) & (pairs[:, 0] != pairs[:, 1])]
        pairs = np.unique(pairs, axis=0)
        contact_edges.append(pairs[carrier_nodes[pairs].all(axis=1)])
    return Section(
        node_ids=ids,
        carrier_tris=local[tris[flat]],
        poisson_tris=local[tris[other]],
        carrier_index=flat,
        poisson_index=other,
        carrier_nodes=carrier_nodes,
        contacts=tuple(c.surface for c in contacts),
        kinds=tuple(type(c).__name__.lower() for c in contacts),
        contact_nodes=tuple(contact_nodes),
        contact_poisson=tuple(contact_poisson),
        contact_edges=tuple(contact_edges),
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
        offset: The potential, in $V_T$, of each contact's Dirichlet value
            at 0 V beyond the contact's own: the band offset of a Schottky
            barrier, the work-function difference of a gate (0 for an ohmic
            contact, whose value follows the doping).
        thermionic: The coefficient arrays of the Schottky vertices (see
            `thermionic_terms`): floats only, in `thermionic_index` order.
    """

    coordinates_carrier: jax.Array
    coordinates_poisson: jax.Array
    carrier: dict
    poisson: dict
    donor: jax.Array
    acceptor: jax.Array
    scale: jax.Array
    voltages: jax.Array
    offset: jax.Array
    thermionic: dict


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
    if not is_traced(list(model.materials.values())):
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
    # the scaled coordinates are host values when the mesh is (a traced division
    # by L0 may become a product by its reciprocal, one ulp away, and the strong
    # inversion solves are sensitive to the last bit of the geometry)
    xs = (
        nodes
        if is_traced(mesh.nodes)
        else np.asarray(mesh.nodes)[: section.n_section_nodes, :2]
    )
    x_c = xs[ids][tris_c] / L0
    x_p = xs[ids][tris_p] / L0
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
    sat = _saturation(model, region_of)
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
        **sat,
    }
    poisson = {"lam2": eps * lam}
    offset, thermionic = _contact_terms(
        model, section, nodes[ids] / L0, carrier["delta"]
    )
    return Resolved(
        coordinates_carrier=x_c,
        coordinates_poisson=x_p,
        carrier=carrier,
        poisson=poisson,
        donor=donor,
        acceptor=acceptor,
        scale=scale,
        voltages=_voltages(problem, contacts),
        offset=offset,
        thermionic=thermionic,
    )


def _saturation(model: Model, region_of: np.ndarray) -> dict:
    """The per-element saturation arrays of the mobility laws (``sat_n``, ...).

    An element of a region without a saturation velocity is off (``sat`` 0):
    its mobility is the law's, untouched. The velocity and exponent are JAX
    values, so a traced law keeps its dependence.
    """
    n = len(region_of)
    sat = {k: np.zeros(n) for k in "np"}
    inv = {k: jnp.zeros(n) for k in "np"}
    beta = {k: jnp.ones(n) for k in "np"}
    for region in np.unique(region_of):
        law = cast("Mobility", model.materials[str(region)].mobility)
        if law.saturation_velocity is None:
            continue
        inside = region_of == region
        for k, name in enumerate("np"):
            sat[name][inside] = 1.0
            inv[name] = jnp.where(
                inside, 1.0 / jnp.asarray(law.saturation_velocity[k]), inv[name]
            )
            beta[name] = jnp.where(
                inside, jnp.asarray(law.saturation_exponent[k]), beta[name]
            )
    out: dict = {}
    for name in "np":
        out[f"sat_{name}"] = jnp.asarray(sat[name])
        out[f"inv_vsat_{name}"] = inv[name]
        out[f"beta_{name}"] = beta[name]
    return out


def _band_value(
    model: Model, name: str, tris: np.ndarray, section: Section, contact: Any
) -> jax.Array:
    """The material row ``name`` of the carrier regions at ``tris``: one value.

    Raises:
        ValueError: The regions disagree on the value, which a contact reads as
            one number (checked on concrete values only).
        MissingMaterialPropertyError: A region lacks the row.
    """
    tets = 3 * section.carrier_index[tris]
    values, given = _material_values(model, name, tets)
    regions = _region_of(model.mesh, section.carrier_index[tris])
    missing = sorted({str(r) for r in regions[~given]})
    if missing:
        raise MissingMaterialPropertyError(
            [(r, name) for r in missing], "semiconductor"
        )
    if not is_traced(values) and not np.all(
        np.asarray(values) == np.asarray(values)[0]
    ):
        host = np.asarray(values)
        by_region = {str(r): float(host[regions == r][0]) for r in np.unique(regions)}
        raise ValueError(
            f"{type(contact).__name__} on {contact.surface!r} reads {name} from the "
            f"carrier regions, which disagree: {by_region}. Give the regions "
            "the same value."
        )
    return values[0]


def thermionic_index(section: Section) -> dict:
    """The solve vertex and the contact of each Schottky vertex, in `Resolved` order."""
    nodes = [
        section.contact_nodes[c] for c, k in enumerate(section.kinds) if k == "schottky"
    ]
    which = [c for c, k in enumerate(section.kinds) if k == "schottky"]
    return {
        "node": np.concatenate(nodes) if nodes else np.zeros(0, int),
        "contact": np.concatenate(
            [np.full(len(n), c) for n, c in zip(nodes, which, strict=True)]
        ).astype(int)
        if nodes
        else np.zeros(0, int),
    }


def _contact_terms(
    model: Model, section: Section, coords: jax.Array, delta: jax.Array
) -> tuple[jax.Array, dict]:
    r"""The Dirichlet offsets of the non-ohmic contacts and the Schottky vertices.

    In the potential referenced to the intrinsic level (:math:`n =
    n_i e^{\psi - \phi_n}`, :math:`E_i = -q\psi`), a metal of Fermi
    level :math:`-qV` sets the following. A Schottky barrier
    :math:`\phi_{Bn}` puts the band edge at :math:`E_c = -q\psi + q(E_c - E_i)`
    a barrier above the metal's level, so :math:`\psi = V + (E_c - E_i) -
    \phi_{Bn}`, with :math:`n_{0B} = n_i e^{((E_c-E_i) - \phi_{Bn})/V_T}`
    the electron density there at equilibrium and :math:`p_{0B} =
    n_i^2/n_{0B}`. A gate of work function :math:`\Phi_m/q` puts the vacuum
    level at :math:`-V + \Phi_m/q` in both the metal and the semiconductor
    (:math:`E_\mathrm{vac}/q = -\psi + \chi + (E_c - E_i)`), so
    :math:`\psi = V - (\Phi_m/q - \chi - (E_c - E_i))`.

    The arrays are JAX values (the thermionic dict holds floats only: the
    vertices and contacts they belong to are `thermionic_index`).
    """
    contacts = _contacts(model)
    offset = [jnp.zeros(())] * len(contacts)
    tris = section.carrier_tris
    keys = ("delta", "n0", "p0", "w", "sn", "sp")
    rows: dict[str, list] = {k: [] for k in keys}
    for c, contact in enumerate(contacts):
        if isinstance(contact, Ohmic):
            continue
        if isinstance(contact, Gate):
            every = np.arange(len(tris))
            eci = _band_value(model, "intrinsic_level", every, section, contact)
            chi = _band_value(model, "electron_affinity", every, section, contact)
            offset[c] = -(contact.work_function - chi - eci) / VT
            continue
        touching = np.flatnonzero(np.isin(tris, section.contact_nodes[c]).any(axis=1))
        eci = _band_value(model, "intrinsic_level", touching, section, contact)
        offset[c] = (eci - contact.barrier) / VT
        velocity = contact.velocity or THERMIONIC_VELOCITY
        nodes = section.contact_nodes[c]
        # each edge's length, half to each end: the vertex's share of the surface
        weight = jnp.zeros(section.n_nodes)
        pairs = section.contact_edges[c]
        length = jnp.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
        weight = weight.at[pairs[:, 0]].add(length / 2).at[pairs[:, 1]].add(length / 2)
        total = jnp.zeros(section.n_nodes)
        count = np.zeros(section.n_nodes)
        for k in range(3):
            total = total.at[tris[:, k]].add(delta)
            np.add.at(count, tris[:, k], 1.0)
        node_delta = (total / np.maximum(count, 1.0))[nodes]
        surface = jnp.exp(offset[c])
        rows["delta"].append(node_delta)
        rows["n0"].append(node_delta * surface)
        rows["p0"].append(node_delta / surface)
        rows["w"].append(weight[nodes])
        rows["sn"].append(jnp.full(len(nodes), ROBIN_SCALE * velocity[0]))
        rows["sp"].append(jnp.full(len(nodes), ROBIN_SCALE * velocity[1]))
    out = {k: jnp.concatenate(v) if v else jnp.zeros(0) for k, v in rows.items()}
    return jnp.stack(offset) if offset else jnp.zeros(0), out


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


class _Robin:
    """The Schottky vertices' coefficients, padded like a `_Batch`."""

    def __init__(self, terms: dict) -> None:
        self.n = len(terms["node"])
        size = max(8, 1 << max(self.n - 1, 0).bit_length())
        take = np.concatenate([np.arange(self.n), np.zeros(size - self.n, int)])
        if not self.n:
            take = take[:0]
        self.nodes = np.asarray(terms["node"])[take]
        self.contact = np.asarray(terms["contact"])[: self.n]
        self.coefficients = {
            k: np.asarray(terms[k])[take]
            for k in ("delta", "n0", "p0", "w", "sn", "sp")
        }
        # the padding repeats a vertex with no surface: it adds nothing
        self.coefficients["w"] = np.where(
            np.arange(len(take)) < self.n, self.coefficients["w"], 0.0
        )

    def __call__(self, function: Any, u: np.ndarray) -> np.ndarray:
        """``function`` of every Schottky vertex, padding included (its rows are 0)."""
        states = u.reshape(-1, 3)[self.nodes]
        return np.asarray(function(states, self.coefficients))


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
        self.robin = _Robin({**resolved.thermionic, **thermionic_index(section)})
        self.robin_index = (self.robin.nodes[:, None] * 3 + np.arange(3)).reshape(-1, 3)
        self.robin_rows = np.repeat(self.robin_index, 3, axis=1).ravel()
        self.robin_cols = np.tile(self.robin_index, (1, 3)).ravel()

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
        if self.robin.n:
            r = self.robin(_VMAP_ROBIN, u)
            out += np.bincount(
                self.robin_index.ravel(), weights=r.ravel(), minlength=self.n_dof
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
        rows, cols = self.rows, self.cols
        if self.robin.n:
            values = np.concatenate(
                [values, self.robin(_VMAP_ROBIN_JACOBIAN, u).ravel()]
            )
            rows = np.concatenate([rows, self.robin_rows])
            cols = np.concatenate([cols, self.robin_cols])
        return sp.csr_matrix((values, (rows, cols)), shape=(self.n_dof,) * 2)

    def thermionic_currents(self, u: np.ndarray) -> np.ndarray:
        """The scaled current into the device at each Schottky vertex: $b_n - b_p$."""
        if not self.robin.n:
            return np.zeros(0)
        rate = self.robin(_VMAP_ROBIN_TERMS, u)[: self.robin.n]
        return rate[:, 0] - rate[:, 1]

    def storage(self, u: np.ndarray) -> sp.csr_matrix:
        """The carrier storage matrix $M$, the Jacobian of the carrier content."""
        if not len(self.tris_c):
            return sp.csr_matrix((self.n_dof,) * 2)
        m = self.batch_c(_VMAP_STORAGE_JACOBIAN, u).reshape(len(self.tris_c), -1)
        # the carrier triangles' entries lead the Jacobian's pattern
        size = m.size
        return sp.csr_matrix(
            (m.ravel(), (self.rows[:size], self.cols[:size])), shape=(self.n_dof,) * 2
        )

    def thermionic_derivative(self, u: np.ndarray) -> np.ndarray:
        """The derivative of each Schottky vertex's rates, ``(n, 2, 3)``."""
        if not self.robin.n:
            return np.zeros((0, 2, 3))
        return self.robin(_VMAP_ROBIN_TERMS_JACOBIAN, u)[: self.robin.n]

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
        # an ohmic vertex pins all three unknowns; a Schottky vertex only psi
        # (its quasi-Fermi potentials follow the thermionic rows); a gate
        # vertex, in the oxide, pins psi alone
        self.hard = np.flatnonzero([section.kinds[w] == "ohmic" for w in which])
        gates = [i for i, k in enumerate(section.kinds) if k == "gate"]
        self.gates = gates
        self.gnodes = (
            np.concatenate([section.contact_poisson[i] for i in gates])
            if gates
            else np.zeros(0, int)
        )
        self.gwhich = (
            np.concatenate(
                [np.full(len(section.contact_poisson[i]), i) for i in gates]
            ).astype(int)
            if gates
            else np.zeros(0, int)
        )
        fixed = np.zeros(system.n_dof, dtype=bool)
        fixed[nodes * 3] = True
        fixed[(nodes[self.hard][:, None] * 3 + np.array([1, 2])).ravel()] = True
        fixed[self.gnodes * 3] = True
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
        """The Dirichlet values at the carrier contact vertices, ``(n, 3)``.

        Only the ohmic rows' quasi-Fermi columns are Dirichlet values; the
        potential column holds every carrier contact's.
        """
        v = voltages[self.cwhich] / VT
        offset = self.system.resolved.offset[self.cwhich]
        psi = np.arcsinh(
            self.net_nodes[self.cnodes] / (2 * self.delta_nodes[self.cnodes])
        )
        ohmic = np.array([k == "ohmic" for k in self.system.section.kinds])
        return np.stack([np.where(ohmic[self.cwhich], psi, offset) + v, v, v], 1)

    def gate_values(self, voltages: np.ndarray) -> np.ndarray:
        """The Dirichlet potential at the gate vertices, in $V_T$."""
        offset = self.system.resolved.offset[self.gwhich]
        return offset + voltages[self.gwhich] / VT

    def newton(
        self, u: np.ndarray, voltages: np.ndarray, *, frozen: bool = False
    ) -> tuple[np.ndarray, int, bool]:
        """Newton from ``u`` at ``voltages``: the state, iterations, converged."""
        system = self.system
        u = u.copy().reshape(-1, 3)
        values = self.contact_values(voltages)
        u[self.cnodes, 0] = values[:, 0]
        u[self.cnodes[self.hard], 1:] = values[self.hard, 1:]
        u[self.gnodes, 0] = self.gate_values(voltages)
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
            if _at_floor(jacobian, residual, u, fixed):
                return u, iteration, True
            matrix = (keep @ jacobian + pin).tocsc()
            update = -_solve(matrix, residual)
            # The pinned rows are identities with a zero right-hand side, but a
            # perturbed-pivot LU (PARDISO) returns them at the badly scaled
            # system's backward error, which would move the exact Dirichlet
            # values by about 1e-8.
            update[fixed] = 0.0
            if not np.all(np.isfinite(update)):
                return u, iteration, False
            size = np.max(np.abs(update))
            done = size < NEWTON_TOLERANCE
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

    def _step(
        self, u: np.ndarray, voltages: np.ndarray
    ) -> tuple[np.ndarray, int, bool]:
        """Newton at ``voltages``, after a gate's frozen-potential Poisson solve.

        The Poisson solve at frozen quasi-Fermi potentials runs when a gate is
        biased.

        A coupled Newton from the previous bias stalls in strong inversion,
        where the inversion layer's density is a steep function of the surface
        potential; the Poisson solve moves the potential there first, and the
        coupled iteration then starts at the answer's potential.
        """
        if self.gates:
            pre, _, ok = self.newton(u, voltages, frozen=True)
            if ok:
                u = pre
        return self.newton(u, voltages)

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
                new, iterations, ok = self._step(guess, nxt)
                if not ok and guess is not u:
                    new, iterations, ok = self._step(u, nxt)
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


class _Factorization:
    """A direct factorization of the matrix equilibrated to unit largest entries.

    The rows, then the columns, are scaled so that each one's largest entry is
    1 before the factorization. The rows of one Jacobian span many decades (the
    electron row of a depleted layer sits 13 decades under that of an inversion
    layer a few cells away), and a pivot test relative to the matrix's norm
    reads the small rows as singular; the equilibrated matrix carries the same
    solution with every row on one scale.
    """

    def __init__(self, matrix: sp.csc_matrix) -> None:
        rows = 1.0 / np.maximum(abs(matrix).max(axis=1).toarray().ravel(), 1e-300)
        scaled = sp.diags(rows) @ matrix
        cols = 1.0 / np.maximum(abs(scaled).max(axis=0).toarray().ravel(), 1e-300)
        scaled = (scaled @ sp.diags(cols)).tocsc()
        self._handle = factorize(scaled, general=True)
        self._rows, self._cols = rows, cols

    @property
    def nbytes(self) -> int:
        """The factor's bytes."""
        return int(self._handle.nbytes)

    def solve(self, rhs: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        """``matrix @ x = rhs`` (or with the transpose); ``rhs`` is a vector or columns.

        The scaled matrix is :math:`S = D_r M D_c`, so :math:`M^{-1} b =
        D_c S^{-1} D_r b` and :math:`M^{-T} b = D_r S^{-T} D_c b`.
        """
        scale = (slice(None),) + (None,) * (rhs.ndim - 1)
        if transpose:
            return self._rows[scale] * self._handle.solve(
                self._cols[scale] * rhs, transpose=True
            )
        return self._cols[scale] * self._handle.solve(self._rows[scale] * rhs)

    def free(self) -> None:
        self._handle.free()


def _solve(matrix: sp.csc_matrix, rhs: np.ndarray) -> np.ndarray:
    """Solve ``matrix @ x = rhs`` directly (see `_Factorization`).

    A matrix the factorization refuses as singular gives a non-finite answer,
    which a Newton iteration reads as a failed step (the continuation then
    halves its bias step) rather than an error.
    """
    try:
        factors = _Factorization(matrix)
    except Exception:  # noqa: BLE001 - the backend raises its own exception type
        return np.full(rhs.shape, np.nan)
    try:
        return factors.solve(rhs)
    finally:
        factors.free()


def _at_floor(
    jacobian: sp.csr_matrix, residual: np.ndarray, u: np.ndarray, fixed: np.ndarray
) -> bool:
    """Whether every free row's residual is within `FLOOR_RESIDUAL` of its scale."""
    scale = abs(jacobian) @ (1.0 + np.abs(u))
    free = ~fixed
    return bool(np.all(np.abs(residual[free]) <= FLOOR_RESIDUAL * scale[free]))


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
    return _Factorization((keep @ jacobian + pin).tocsc())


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


class SmallSignal:
    r"""The linearized system at converged states: capacitance, conductance, admittance.

    At a state $u$ the response $\delta u$ of the unknowns to a voltage
    $\delta V$ on contact $j$ solves
    $(J + i\omega M)\,\delta u = 0$ on the free rows, with
    $\delta u = \delta V / V_T$ on the unknowns the contact pins (all three
    at an ohmic contact, the potential at a Schottky contact and at a gate)
    and 0 on the other contacts'. The admittance $Y_{ij}$ is the current
    into the device through contact $i$: the linearized particle current
    plus $i\omega$ times the linearized contact charge (the Poisson
    reaction), the displacement current.

    The expansion $\delta u = \delta u_0 + i\omega\,\delta u_1$ with
    $J\delta u_0 = -J_D\,\delta u_D$ and $J\delta u_1 = -M\delta u_0$ on
    the factors of the Newton matrix gives the conductance
    $\mathrm{Re}\,Y(0)$ and the quasi-static capacitance
    $C_\mathrm{qs} = \partial_{i\omega} Y|_0$ without a frequency; each
    frequency costs one complex factorization.
    """

    def __init__(
        self,
        system: System,
        solver: Solver,
        *,
        charged: list[np.ndarray],
        frequencies: tuple[float, ...],
        thickness: float,
        scale: float,
    ) -> None:
        section = system.section
        self.system = system
        self.charged = charged
        self.frequencies = frequencies
        self.thickness = thickness
        self.fixed = solver.fixed
        self.n_contacts = len(section.contacts)
        # the unknowns each contact pins
        self.driven = []
        for c, kind in enumerate(section.kinds):
            if kind == "gate":
                dofs = section.contact_poisson[c] * 3
            else:
                nodes = section.contact_nodes[c]
                width = 3 if kind == "ohmic" else 1
                dofs = (nodes[:, None] * 3 + np.arange(width)).ravel()
            self.driven.append(dofs)
        self.current_scale = Q * VT * scale * MU0
        self.charge_scale = Q * scale * L0**2

    def _terminal(
        self, u: np.ndarray, rows: np.ndarray, du: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""The currents and charges on the contacts of the response ``du``.

        ``rows`` is $J\delta u$ plus the storage term, ``(n_dof, n_drive)``;
        the results are ``(n_contacts, n_drive)``, per volt of the drive.
        """
        section = self.system.section
        robin = self.system.robin
        current = np.zeros((self.n_contacts, rows.shape[1]), dtype=rows.dtype)
        charge = np.zeros_like(current)
        rate = np.zeros((0, 2, rows.shape[1]))
        if robin.n:
            drive = du.reshape(-1, 3, du.shape[1])[robin.nodes[: robin.n]]
            rate = np.einsum(
                "nab,nbk->nak", self.system.thermionic_derivative(u), drive
            )
        for c, kind in enumerate(section.kinds):
            if kind == "ohmic":
                nodes = section.contact_nodes[c]
                current[c] = (rows[3 * nodes + 1] + rows[3 * nodes + 2]).sum(0)
            elif kind == "schottky":
                mine = robin.contact == c
                current[c] = (rate[mine, 0] - rate[mine, 1]).sum(0)
            charge[c] = rows[3 * self.charged[c]].sum(0)
        # the drive is 1 V on the contact, as $\delta u = 1 / V_T$
        return (
            self.current_scale * self.thickness * current,
            self.charge_scale * self.thickness * charge,
        )

    def __call__(
        self, u: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """The capacitance (F), conductance (S) and admittance (S) per frequency.

        Shapes ``(n_contacts, n_contacts)`` and, with frequencies,
        ``(n_frequencies, n_contacts, n_contacts)`` (entry ``[i, j]``:
        current into the device through ``i`` per volt on ``j``); the slab's.
        """
        system = self.system
        jacobian = system.jacobian(u)
        storage = system.storage(u)
        keep = sp.diags((~self.fixed).astype(float))
        pin = sp.diags(self.fixed.astype(float))
        drive = np.zeros((system.n_dof, self.n_contacts))
        for c, dofs in enumerate(self.driven):
            drive[dofs, c] = 1.0 / VT
        free_j = keep @ jacobian
        factors = self._factor((free_j + pin).tocsc(), "at zero frequency")
        try:
            du0 = drive + factors.solve(-(free_j @ drive))
            du1 = factors.solve(-(keep @ (storage @ du0)))
        finally:
            factors.free()
        current0, charge0 = self._terminal(u, jacobian @ du0, du0)
        current1, _ = self._terminal(u, jacobian @ du1 + storage @ du0, du1)
        admittance = None
        if self.frequencies:
            admittance = []
            for f in self.frequencies:
                omega = 2 * np.pi * f
                matrix = jacobian + 1j * omega * storage
                free = keep @ matrix
                factors = self._factor((free + pin).tocsc(), f"at {f:g} Hz")
                try:
                    du = drive + factors.solve(-(free @ drive))
                finally:
                    factors.free()
                current, charge = self._terminal(u, matrix @ du, du)
                admittance.append(current + 1j * omega * charge)
            admittance = np.stack(admittance)
        return (
            self._consistent(current1 + charge0),
            self._consistent(current0),
            None if admittance is None else self._consistent(admittance),
        )

    @staticmethod
    def _factor(matrix: sp.csc_matrix, where: str) -> _Factorization:
        """The factorization of the small-signal matrix, or a named failure."""
        try:
            return _Factorization(matrix)
        except Exception as error:
            raise DriftDiffusionConvergenceError(
                f"The small-signal matrix {where} could not be factorized "
                f"({error}): the linearization at the converged state is singular. "
                "Check the bias point for a floating contact or an underflowed "
                "carrier density."
            ) from error

    def _consistent(self, matrix: np.ndarray) -> np.ndarray:
        r"""``matrix`` with the entries that cancel large terms set by the gauge rules.

        Raising every contact by the same voltage shifts all three unknowns
        by that voltage and changes no residual, so a row of $Y$ sums to zero;
        the current into the device sums to zero, so a column does.

        - The diagonal entry of a contact that conducts is the sum of
          cancelling edge currents, each as large as the contact's
          conduction: round-off of $10^{-16}$ of it, a relative $10^{-4}$ of a
          forward bias conductance and far above a reverse one. It is set to
          minus the row's other entries, read at contacts that are not driven.
        - A gate and one other contact, the MOS capacitor, have the matrix
          $Y_{gg}\begin{pmatrix}1 & -1\\-1 & 1\end{pmatrix}$ by the two
          rules, and $Y_{gg}$, the gate's displacement current, is read
          without cancellation. In inversion the layer of minority carriers
          floats, tied to the body only through generation: the equation of
          its quasi-Fermi potential is singular to $10^{-19}$ of its
          neighbours' and the response to the body's voltage and the
          current of the body contact in the expansion in $\omega$ are
          round-off.
        """
        out = matrix.copy()
        kinds = self.system.section.kinds
        conducting = [j for j, kind in enumerate(kinds) if kind != "gate"]
        if len(kinds) == 2 and len(conducting) == 1:
            g, c = 1 - conducting[0], conducting[0]
            out[..., c, c] = out[..., g, g]
            out[..., g, c] = out[..., c, g] = -out[..., g, g]
            return out
        for j in conducting:
            out[..., j, j] = -(matrix[..., j, :].sum(-1) - matrix[..., j, j])
        return out


@dataclasses.dataclass
class _Readout:
    states: list[np.ndarray] = dataclasses.field(default_factory=list)
    current: list[np.ndarray] = dataclasses.field(default_factory=list)
    charge: list[np.ndarray] = dataclasses.field(default_factory=list)
    small: list[tuple] = dataclasses.field(default_factory=list)
    density: list[np.ndarray] = dataclasses.field(default_factory=list)


class DriftDiffusionRule:
    """Host-side forward of a `DriftDiffusion` problem on a `Model`.

    Ohmic, Schottky and gate contacts at DC bias are solved. A traced solve
    differentiates through the converged states: `vjp_problem` resolves the
    coefficients in JAX, the host solves them, and the backward is one adjoint
    solve per bias point on the factorization the forward kept, contracted with
    the JAX derivative of the residual against the coefficients.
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
            ValueError: ``linear_solver`` is not ``"auto"`` or ``"direct"``;
                ``order`` differs from its `gfem.SolverOptions` default (the
                discretization is first order and ``order`` is not read); the
                model has no contact; a bias key is not a contact; a doping
                region is not a carrier region; a region gives one lifetime.
            NotImplementedError: A mesh that is not a cross-section, a periodic
                pair, a GPU.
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
        default_order = next(
            f.default for f in dataclasses.fields(SolverOptions) if f.name == "order"
        )
        if options.order != default_order:
            raise ValueError(
                "A DriftDiffusion solve is first order and does not read "
                f"SolverOptions.order: leave order at its default ({default_order}), "
                f"got order={options.order!r}."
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
            # the small-signal matrices: outputs the backward does not
            # differentiate yet, so a cotangent on one raises
            "capacitance": jax.ShapeDtypeStruct(
                (self.spec.n_points, n_contacts, n_contacts), jnp.float64
            ),
            "conductance": jax.ShapeDtypeStruct(
                (self.spec.n_points, n_contacts, n_contacts), jnp.float64
            ),
            **(
                {
                    "admittance": jax.ShapeDtypeStruct(
                        (
                            self.spec.n_points,
                            len(self.spec.frequencies),
                            n_contacts,
                            n_contacts,
                        ),
                        jnp.complex128,
                    )
                }
                if self.spec.frequencies
                else {}
            ),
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
            `result`. The small-signal matrices ride along
            (not differentiated).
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
        weights, fallback, shared = self._weights(components, section.kinds)
        if shared.any():
            names = [c for c, f in zip(self.contacts, shared, strict=True) if f]
            warnings.warn(
                f"Contacts {names} share a doping-connected region, so their "
                "terminal current is each contact's own reaction, which loses "
                "the reverse-bias leakage to round-off. Doping the region "
                "between the contacts of different type separates them.",
                UserWarning,
                stacklevel=5,
            )
        states: list[np.ndarray] = []
        smalls: list[Any] = []
        factors: list[Any] = []
        thickness = float(model.mesh.section_thickness or 1.0)
        scale = float(resolved.scale)
        charged = [
            section.contact_poisson[c] if k == "gate" else section.contact_nodes[c]
            for c, k in enumerate(section.kinds)
        ]

        small = SmallSignal(
            system,
            solver,
            charged=charged,
            frequencies=self.spec.frequencies,
            thickness=thickness,
            scale=scale,
        )

        def record(u: np.ndarray, voltages: np.ndarray) -> None:
            del voltages
            states.append(u.reshape(-1, 3).copy())
            smalls.append(small(u))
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
            "capacitance": np.stack([c for c, _, _ in smalls]),
            "conductance": np.stack([g for _, g, _ in smalls]),
            "admittance": (
                np.stack([y for _, _, y in smalls]) if self.spec.frequencies else None
            ),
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
        self, components: list[np.ndarray], kinds: tuple[str, ...]
    ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        """The terminal-current weight of each contact, which fall back, which warn.

        An ohmic contact falls back to its own reaction when its component
        holds a vertex of another carrier contact's; only a clash between two
        ohmic contacts is worth a warning (a Schottky contact reads its
        thermionic flux, so the ohmic contact's reaction there is the
        majority current).
        """
        fallback = np.zeros(len(components), dtype=bool)
        shared = np.zeros(len(components), dtype=bool)
        for i, a in enumerate(components):
            for j, b in enumerate(components):
                if i != j and kinds[i] == "ohmic" and (a & b).any():
                    fallback[i] = True
                    shared[i] |= kinds[j] == "ohmic"
        return [c.astype(float) for c in components], fallback, shared

    # --- the backward ----------------------------------------------------------------

    def backward(
        self,
        model: Model,  # noqa: ARG002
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
        from gfem._engine import drift_diffusion_jax as dj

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
        from gfem._engine import drift_diffusion_jax as dj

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
            thickness=thickness,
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
            capacitance=jnp.asarray(outputs["capacitance"]),
            conductance=jnp.asarray(outputs["conductance"]),
            admittance=(
                None
                if outputs.get("admittance") is None
                else jnp.asarray(outputs["admittance"])
            ),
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
            _frequencies=tuple(self.spec.frequencies),
        )


def _check_materials(
    model: Model, regions: tuple[str, ...], active: np.ndarray
) -> None:
    """Raise when a carrier region lacks a row, or gives one lifetime of two.

    A traced model's values are not read: whether a row is given is what the
    structure says, and the host solve checks the values.
    """
    mesh = model.mesh
    traced = is_traced(list(model.materials.values()))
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
