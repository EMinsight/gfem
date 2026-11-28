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
from gfem._engine.coefficients import element_values, p0
from gfem._engine.fields import fe_space, vertex_dofs
from gfem._engine.solve_request import SolveRequest
from gfem._linalg import factorize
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
#: The row-scaled residual (in $V_T$: a row's residual over the sum of its
#: Jacobian entries, the update that row alone would ask for) below which a
#: Newton solve sits at its round-off floor. A quasi-Fermi potential of a
#: nearly empty band is tied to its contact by a diffusion operator whose
#: inverse gains the
#: square of the cell count over a long layer, so round-off of $10^{-15}$ per
#: row leaves updates of $10^{-7}$ that no further iteration reduces; they
#: change no density that matters (each is weighted by a density of 1e-14);
#: the solve then keeps the state it is at.
FLOOR_RESIDUAL = 1e-11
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
#: and holes: $A^{**}T^2/(qN_{c,v})$ with $A^{**}$ 110 and 30 A/(cm^2 K^2).
THERMIONIC_VELOCITY = (2.2e4, 5.8e3)
#: The scale of a Robin (thermionic) row against the continuity rows:
#: $L_0 / (\mu_0 V_T)$.
ROBIN_SCALE = L0 / (MU0 * VT)

#: The degree-2 three-point rule of the triangle, barycentric.
_RULE = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
#: The edges of a triangle by local vertex pair.
_EDGE_I = np.array([0, 0, 1])
_EDGE_J = np.array([1, 2, 2])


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
        on = p["sat_" + name]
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
    mun, mup = _mobilities(u, x, p)
    delta_psi = psi[None, :] - psi[:, None]
    weight = -K * (1 - jnp.eye(3))
    plus, minus = bernoulli(delta_psi), bernoulli(-delta_psi)
    flux_n = (mun / MU0) * jnp.sum(weight * (n[None, :] * plus - n[:, None] * minus), 1)
    flux_p = (mup / MU0) * jnp.sum(weight * (h[:, None] * plus - h[None, :] * minus), 1)
    lumped = area / 3
    rate = _recombination(n, h, p)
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
    delta = u[_EDGE_J, 0] - u[_EDGE_I, 0]
    plus, minus = bernoulli(delta), bernoulli(-delta)
    f_n = (mun / MU0) * weight * (n[_EDGE_J] * plus - n[_EDGE_I] * minus)
    f_p = (mup / MU0) * weight * (h[_EDGE_I] * plus - h[_EDGE_J] * minus)
    return jnp.stack([f_n, f_p], 1)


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
    delta = u[_EDGE_J, 0] - u[_EDGE_I, 0]
    plus, minus = bernoulli(delta), bernoulli(-delta)
    along = (Q * VT * c0 / (L0 * length)) * (
        mun * (n[_EDGE_J] * plus - n[_EDGE_I] * minus)
        + mup * (h[_EDGE_I] * plus - h[_EDGE_J] * minus)
    )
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

    Attributes:
        coordinates_carrier, coordinates_poisson: Vertex coordinates in units
            of $L_0$, ``(n, 3, 2)``.
        carrier: The carrier triangles' coefficient arrays, one entry per
            element (see `element_residual`).
        poisson: The Poisson-only triangles' ``lam2``.
        donor, acceptor: The element means of the donor and acceptor densities,
            1/m^3, per carrier triangle.
        scale: $C_0$, 1/m^3.
        voltages: The bias, ``(n_points, n_contacts)`` over every contact of
            the model, in V.
        offset: The potential, in $V_T$, of each contact's Dirichlet value
            at 0 V beyond the contact's own: the band offset of a Schottky
            barrier, the work-function difference of a gate (0 for an ohmic
            contact, whose value follows the doping).
        thermionic: The coefficient arrays of the Schottky vertices (see
            `thermionic_terms`), plus ``node`` (solve vertex) and ``contact``.
    """

    coordinates_carrier: jax.Array
    coordinates_poisson: jax.Array
    carrier: dict
    poisson: dict
    donor: jax.Array
    acceptor: jax.Array
    scale: float
    voltages: jax.Array
    offset: np.ndarray
    thermionic: dict


def resolve(
    model: Model, problem: DriftDiffusion, section: Section, contacts: tuple[str, ...]
) -> Resolved:
    """Build the element coefficients from the model's materials and the doping.

    The doping profiles are averaged over each carrier triangle by the degree-2
    rule; the mobility law is evaluated at the element's net impurity density
    $N_D + N_A$.
    """
    mesh = model.mesh
    nodes = np.asarray(mesh.nodes)[: section.n_section_nodes, :2]
    tris_c = section.carrier_tris
    tris_p = section.poisson_tris
    ids = section.node_ids
    x_c = jnp.asarray(nodes[ids][tris_c] / L0)
    x_p = jnp.asarray(nodes[ids][tris_p] / L0)
    tets = 3 * section.carrier_index
    region_of = _region_of(mesh, section.carrier_index)
    points = np.einsum("qv,evd->eqd", _RULE, nodes[ids][tris_c])
    donor = jnp.zeros(len(tets))
    acceptor = jnp.zeros(len(tets))
    flat = jnp.asarray(points.reshape(-1, 2))
    for doping in problem.doping:
        mean = jnp.mean(doping.density(flat).reshape(-1, 3), axis=1)
        inside = jnp.asarray(np.isin(region_of, doping.regions))
        mean = jnp.where(inside, mean, 0.0)
        if doping.dopant == "donor":
            donor = donor + mean
        else:
            acceptor = acceptor + mean
    net = donor - acceptor
    both = donor + acceptor
    ni = element_values(model, "intrinsic_carrier_density")[tets]
    scale = float(jnp.max(jnp.abs(net)))
    if not scale > 0:
        scale = float(np.max(ni))
    mun = jnp.zeros(len(tets))
    mup = jnp.zeros(len(tets))
    for region in np.unique(region_of):
        # the rule's checks refuse a region without a mobility
        law = cast("Mobility", model.materials[str(region)].mobility)
        inside = jnp.asarray(region_of == region)
        mun = jnp.where(inside, law.electrons(both), mun)
        mup = jnp.where(inside, law.holes(both), mup)
    sat = _saturation(model, region_of)
    taun, taup = (element_values(model, name)[tets] for name in _SRH)
    srh = ~np.isnan(taun)
    trap = np.nan_to_num(element_values(model, "trap_level")[tets]) / VT
    auger_n = np.nan_to_num(element_values(model, "electron_auger_coefficient")[tets])
    auger_p = np.nan_to_num(element_values(model, "hole_auger_coefficient")[tets])
    eps = element_values(model, "eps_r")
    lam = EPS0 * VT / (Q * scale * L0**2)
    carrier = {
        "net": net / scale,
        "lam2": jnp.asarray(eps[tets] * lam),
        "delta": jnp.asarray(ni / scale),
        "mun": mun,
        "mup": mup,
        "srh": jnp.asarray(srh.astype(float)),
        "taun": jnp.asarray(np.where(srh, taun, 1.0)),
        "taup": jnp.asarray(np.where(srh, taup, 1.0)),
        "trap": jnp.asarray(trap),
        "auger_n": jnp.asarray(auger_n * scale**2),
        "auger_p": jnp.asarray(auger_p * scale**2),
        "scale": jnp.full(len(tets), scale),
        **sat,
    }
    poisson = {"lam2": jnp.asarray(eps[3 * section.poisson_index] * lam)}
    offset, thermionic = _contact_terms(
        model, section, nodes[ids] / L0, np.asarray(carrier["delta"])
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

    An element of a region without a saturation velocity is off: its
    mobility is the law's, untouched.
    """
    out = {
        f"{key}_{k}": np.zeros(len(region_of), dtype=dtype)
        for key, dtype in (("sat", bool), ("inv_vsat", float))
        for k in "np"
    }
    out |= {f"beta_{k}": np.ones(len(region_of)) for k in "np"}
    for region in np.unique(region_of):
        law = cast("Mobility", model.materials[str(region)].mobility)
        if law.saturation_velocity is None:
            continue
        inside = region_of == region
        for k, name in enumerate("np"):
            out[f"sat_{name}"][inside] = True
            out[f"inv_vsat_{name}"][inside] = 1.0 / float(law.saturation_velocity[k])
            out[f"beta_{name}"][inside] = float(law.saturation_exponent[k])
    return {k: jnp.asarray(v) for k, v in out.items()}


def _band_value(
    model: Model, name: str, tris: np.ndarray, section: Section, contact: Any
) -> float:
    """The material row ``name`` of the carrier regions at ``tris``: one value.

    Raises:
        ValueError: The regions disagree on the value, which a contact reads as
            one number.
        MissingMaterialPropertyError: A region lacks the row.
    """
    tets = 3 * section.carrier_index[tris]
    values = element_values(model, name)[tets]
    regions = _region_of(model.mesh, section.carrier_index[tris])
    missing = sorted({str(r) for r in regions[np.isnan(values)]})
    if missing:
        raise MissingMaterialPropertyError(
            [(r, name) for r in missing], "semiconductor"
        )
    if not np.all(values == values[0]):
        by_region = {str(r): float(values[regions == r][0]) for r in np.unique(regions)}
        raise ValueError(
            f"{type(contact).__name__} on {contact.surface!r} reads {name} from the "
            f"carrier regions, which disagree: {by_region}. Give the regions "
            "the same value."
        )
    return float(values[0])


def _contact_terms(
    model: Model, section: Section, coords: np.ndarray, delta: np.ndarray
) -> tuple[np.ndarray, dict]:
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
    """
    contacts = _contacts(model)
    offset = np.zeros(len(contacts))
    tris = section.carrier_tris
    keys = ("node", "contact", "delta", "n0", "p0", "w", "sn", "sp")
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
        weight = np.zeros(section.n_nodes)
        pairs = section.contact_edges[c]
        length = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
        np.add.at(weight, pairs[:, 0], length / 2)
        np.add.at(weight, pairs[:, 1], length / 2)
        total = np.zeros(section.n_nodes)
        count = np.zeros(section.n_nodes)
        for k in range(3):
            np.add.at(total, tris[:, k], delta)
            np.add.at(count, tris[:, k], 1.0)
        node_delta = (total / np.maximum(count, 1.0))[nodes]
        surface = np.exp(offset[c])
        rows["node"].append(nodes)
        rows["contact"].append(np.full(len(nodes), c))
        rows["delta"].append(node_delta)
        rows["n0"].append(node_delta * surface)
        rows["p0"].append(node_delta / surface)
        rows["w"].append(weight[nodes])
        rows["sn"].append(np.full(len(nodes), ROBIN_SCALE * velocity[0]))
        rows["sp"].append(np.full(len(nodes), ROBIN_SCALE * velocity[1]))
    out = {
        k: (
            np.concatenate(v)
            if v
            else np.zeros(0, dtype=int if k in keys[:2] else float)
        )
        for k, v in rows.items()
    }
    return offset, out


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
        size = max(_MIN_BATCH, 1 << max(self.n - 1, 0).bit_length())
        take = np.concatenate([np.arange(self.n), np.zeros(size - self.n, int)])
        if not self.n:
            take = take[:0]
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
        self.robin = _Robin(resolved.thermionic)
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
            if size >= NEWTON_TOLERANCE and _at_floor(jacobian, residual, fixed):
                # the update is round-off amplified, not a correction: keep the
                # state it would only blur
                return u, iteration, True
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
    """A direct factorization, rescaled when the matrix is called singular.

    When the factorization calls the matrix singular, it is repeated after
    scaling the rows and columns to unit largest entry.

    The electron row of a depleted layer sits 13 decades under the row of an
    inversion layer a few cells away, which the factorization's own pivot test
    reads as singular; the scaled matrix carries the same solution.
    """

    def __init__(self, matrix: sp.csc_matrix) -> None:
        self._rows: np.ndarray | None = None
        self._cols: np.ndarray | None = None
        try:
            handle = factorize(matrix, general=True)
        except Exception:  # noqa: BLE001 - the backend raises its own exception type
            handle = None
        if handle is not None:
            self._handle = handle
            return
        rows = 1.0 / np.maximum(abs(matrix).max(axis=1).toarray().ravel(), 1e-300)
        scaled = sp.diags(rows) @ matrix
        cols = 1.0 / np.maximum(abs(scaled).max(axis=0).toarray().ravel(), 1e-300)
        scaled = (scaled @ sp.diags(cols)).tocsc()
        self._handle = factorize(scaled, general=True)
        self._rows, self._cols = rows, cols

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """``matrix @ x = rhs``; ``rhs`` is a vector or the columns of a matrix."""
        if self._rows is None or self._cols is None:
            return self._handle.solve(rhs)
        scale = (slice(None),) + (None,) * (rhs.ndim - 1)
        return self._cols[scale] * self._handle.solve(self._rows[scale] * rhs)

    def free(self) -> None:
        self._handle.free()


def _solve(matrix: sp.csc_matrix, rhs: np.ndarray) -> np.ndarray:
    """Solve ``matrix @ x = rhs`` directly (see `_Factorization`)."""
    factors = _Factorization(matrix)
    try:
        return factors.solve(rhs)
    finally:
        factors.free()


def _at_floor(jacobian: sp.csr_matrix, residual: np.ndarray, fixed: np.ndarray) -> bool:
    """Whether every free row's scaled residual is below `FLOOR_RESIDUAL`."""
    scale = np.asarray(abs(jacobian).sum(axis=1)).ravel()
    free = ~fixed & (scale > 0)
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
    density = abs(net[worst]) * system.resolved.scale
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
        factors = _Factorization((free_j + pin).tocsc())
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
                factors = _Factorization((free + pin).tocsc())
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

    Ohmic, Schottky and gate contacts at DC bias are solved, not
    differentiated yet.
    """

    #: The operator family (a key of `sensitivity.PROPERTIES`).
    form = "drift_diffusion"
    physics = "semiconductor"
    problem_name = "drift-diffusion"
    differentiable_outputs: ClassVar[frozenset[str]] = frozenset()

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
        self.problem = problem
        self.spec = problem
        self.options = options
        self._mesh = mesh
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

    def vjp_problem(self, problem: Any) -> Any:
        """Gradients through a drift-diffusion solve are not available yet."""
        del problem
        raise NotImplementedError(
            "jax.grad through gfem.solve(model, gfem.DriftDiffusion(...)) is not "
            "available in this version of gfem."
        )

    # --- the forward ---------------------------------------------------------------

    def forward(
        self, model: Model, *, keep: bool, request: SolveRequest | None = None
    ) -> tuple[dict[str, Any], None]:
        """Solve every bias point and read the terminal currents and charges.

        Returns:
            The state per point, the terminal currents (A) and contact charges
            (C) of the slab, the small-signal matrices, and the current density
            per point, and ``None`` (no cache entry).
        """
        del request, keep
        section = section_of(model)
        resolved = resolve(model, self.problem, section, self.contacts)
        system = System(section, resolved)
        solver = Solver(system)
        thickness = float(model.mesh.section_thickness or 1.0)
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
        read = _Readout()
        scale = resolved.scale

        charged = [
            section.contact_poisson[c] if k == "gate" else section.contact_nodes[c]
            for c, k in enumerate(section.kinds)
        ]

        small = SmallSignal(
            system,
            solver,
            charged=charged,
            frequencies=self.problem.frequencies,
            thickness=thickness,
            scale=scale,
        )

        def record(u: np.ndarray, voltages: np.ndarray) -> None:
            del voltages
            raw = system.residual(u)
            flux = system.edge_fluxes(u)
            cur = np.zeros(len(self.contacts))
            q = Q * VT * scale * MU0
            for c, nodes in enumerate(section.contact_nodes):
                if section.kinds[c] != "ohmic":
                    continue
                if fallback[c]:
                    reaction = raw[3 * nodes + 1] + raw[3 * nodes + 2]
                    cur[c] = q * float(np.sum(reaction))
                else:
                    w = weights[c][system.tris_c]
                    cut = w[:, _EDGE_I] - w[:, _EDGE_J]
                    cur[c] = q * float(np.sum(cut[..., None] * flux))
            # a Schottky contact's current is its thermionic flux, exactly the
            # balance of the rows it closes
            robin = system.thermionic_currents(u)
            for c in range(len(self.contacts)):
                if section.kinds[c] == "schottky":
                    mine = system.robin.contact == c
                    cur[c] = q * float(np.sum(robin[mine]))
            # the charge of a contact is the Poisson reaction at its vertices;
            # the reaction of a gate's vertices is the charge on the metal
            # (positive for a positive gate over a depleted p body)
            chg = np.array(
                [Q * scale * L0**2 * float(np.sum(raw[3 * rows])) for rows in charged]
            )
            read.states.append(u.reshape(-1, 3).copy())
            read.current.append(cur * thickness)
            read.charge.append(chg * thickness)
            read.density.append(system.current_density(u))
            read.small.append(small(u))

        targets = np.asarray(resolved.voltages)
        solver.sweep(targets, record)
        message = unresolved_debye_length(system, read.states, targets, self.contacts)
        if message is not None:
            warnings.warn(message, UnresolvedDebyeLengthWarning, stacklevel=5)
        return {
            "states": np.stack(read.states),
            "current": np.stack(read.current),
            "charge": np.stack(read.charge),
            "j": np.stack(read.density),
            "capacitance": np.stack([c for c, _, _ in read.small]),
            "conductance": np.stack([g for _, g, _ in read.small]),
            "admittance": (
                np.stack([y for _, _, y in read.small])
                if self.problem.frequencies
                else None
            ),
            "bias": targets,
            "section": section,
            "resolved": resolved,
            "delta_nodes": solver.delta_nodes,
        }, None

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

    # --- the result -----------------------------------------------------------------

    def result(self, outputs: dict[str, Any]) -> DriftDiffusionResult:
        """The public result from the forward outputs."""
        mesh = self._mesh
        section: Section = outputs["section"]
        resolved: Resolved = outputs["resolved"]
        still = Mesh(mesh.imported_nodes, mesh._topology)  # noqa: SLF001
        n = section.n_section_nodes
        ids = section.node_ids
        states = outputs["states"]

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
            out = np.zeros((values.shape[0], fes.ndof))
            for face in (ids, ids + n):
                d = dofs[face]
                keep = d >= 0
                out[:, d[keep]] = values[:, keep]
            return jnp.asarray(out)

        def tet_fields(regions, excluded, values):
            """``values`` ``(points, n_carrier_triangles)`` onto the l2 order-0 dofs."""
            built, fes = space(regions, excluded, "l2", 0)
            gf = ngs.GridFunction(fes)
            gf.Set(p0(built, np.arange(len(still.tetrahedra), dtype=float)))
            tet = np.rint(gf.vec.FV().NumPy()).astype(np.int64)
            per_tet = np.zeros((values.shape[0], len(still.tetrahedra)))
            for k in range(3):
                per_tet[:, 3 * section.carrier_index + k] = values
            return jnp.asarray(per_tet[:, tet])

        scale = resolved.scale
        u = states
        # node delta: the vertex's own carrier density scale is its mean over triangles
        system_delta = outputs["delta_nodes"]
        psi = vertex_fields(
            self._poisson_regions, self._poisson_excluded, u[:, :, 0] * VT
        )
        mask = section.carrier_nodes
        electrons = scale * system_delta * np.exp(u[:, :, 0] - u[:, :, 1])
        holes = scale * system_delta * np.exp(u[:, :, 2] - u[:, :, 0])
        carriers = (self.regions, self._carrier_excluded)
        zero = np.where(mask, 1.0, 0.0)
        e_coef = vertex_fields(*carriers, np.where(mask, electrons, 0.0) * zero)
        h_coef = vertex_fields(*carriers, np.where(mask, holes, 0.0) * zero)
        fn_coef = vertex_fields(*carriers, np.where(mask, u[:, :, 1] * VT, 0.0))
        fp_coef = vertex_fields(*carriers, np.where(mask, u[:, :, 2] * VT, 0.0))
        j = outputs["j"]
        jx = tet_fields(*carriers, j[:, :, 0])
        jy = tet_fields(*carriers, j[:, :, 1])
        net = np.asarray(resolved.donor - resolved.acceptor)
        doping = tet_fields(*carriers, net[None, :])[0]
        return DriftDiffusionResult(
            contacts=self.contacts,
            bias=jnp.asarray(outputs["bias"]),
            current=jnp.asarray(outputs["current"]),
            charge=jnp.asarray(outputs["charge"]),
            capacitance=jnp.asarray(outputs["capacitance"]),
            conductance=jnp.asarray(outputs["conductance"]),
            admittance=(
                None
                if outputs["admittance"] is None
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
            _thickness=float(mesh.section_thickness or 1.0),
            _frequencies=tuple(self.problem.frequencies),
        )


def _check_materials(
    model: Model, regions: tuple[str, ...], active: np.ndarray
) -> None:
    """Raise when a carrier region lacks a row, or gives one lifetime of two."""
    mesh = model.mesh
    needed = ("intrinsic_carrier_density", "mobility")
    missing = []
    for region in regions:
        material = model.materials.get(region)
        missing += [
            (region, name)
            for name in needed
            if material is None or getattr(material, name, None) is None
        ]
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
    taus = [element_values(model, name) for name in _SRH]
    for region in regions:
        tets = mesh.elements(region)
        tets = tets[active[tets]]
        given = [bool(~np.isnan(t[tets]).all()) for t in taus]
        if given[0] != given[1]:
            raise ValueError(
                f"Region {region!r} gives one carrier lifetime only: give both "
                "electron_lifetime and hole_lifetime, or neither (no SRH)."
            )
