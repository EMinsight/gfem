r"""The JAX side of the drift-diffusion solve: states and coefficients to readouts.

The host Newton solve (`gfem._engine.drift_diffusion`) gives the converged
states. Everything computed from them is JAX, a function of the states and of
the resolved coefficients (`Resolved`): the terminal currents and charges, the
current density and the carrier densities. Under `jax.grad` the states carry
the solve's implicit derivative, and the coefficients their own, so one
differentiation covers both.

The residual is also assembled here, as a JAX function of the coefficients, for
the backward pass: at a converged state :math:`F(U, P) = 0`, an adjoint
:math:`\lambda = J^{-T}\bar U` solved on the kept factorization gives
:math:`\bar P = -\,(\partial F / \partial P)^T \lambda`, the pull-back of
:math:`\lambda` through this function.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gfem._engine import drift_diffusion as dd


def _element_space_charge(u: jax.Array, x: jax.Array, p: dict) -> jax.Array:
    r"""The lumped space charge of a triangle's vertices, ``(3,)``, scaled.

    :math:`(|e|/3)\,(\hat p - \hat n + \hat C_e)`, the Poisson row's source
    term.
    """
    a, b = x[1] - x[0], x[2] - x[0]
    area = jnp.abs(a[0] * b[1] - a[1] * b[0]) / 2
    n, h = dd._densities(u, p)  # noqa: SLF001
    return area / 3 * (h - n + p["net"])


_VMAP_SPACE_CHARGE = jax.jit(jax.vmap(_element_space_charge))
_VMAP_ROBIN = jax.jit(jax.vmap(dd.thermionic_residual))
_VMAP_ROBIN_TERMS = jax.jit(jax.vmap(dd.thermionic_terms))


def _apply(
    function: Any, u: jax.Array, tris: np.ndarray, x: jax.Array, coefficients: dict
) -> jax.Array:
    """``function`` (a vmapped element function) of every triangle at ``u``.

    The batch is padded as the host's (`gfem._engine.drift_diffusion.pad_take`),
    so the readouts reuse the host's compilations; the padding's results are
    dropped.
    """
    n = len(tris)
    take = dd.pad_take(n)
    padded = jax.tree.map(lambda a: a[take], coefficients)
    return function(u[tris[take]], x[take], padded)[:n]


def _dofs(tris: np.ndarray) -> np.ndarray:
    return (tris[:, :, None] * 3 + np.arange(3)).reshape(len(tris), 9)


def raw_residual(u: jax.Array, resolved: dd.Resolved, section: dd.Section) -> jax.Array:
    """The residual summed over the vertices, ``(n_nodes, 3)``, no Dirichlet rows.

    The JAX counterpart of `System.residual`.
    """
    out = jnp.zeros(3 * section.n_nodes)
    if len(section.carrier_tris):
        r = _apply(
            dd._VMAP_RESIDUAL,  # noqa: SLF001
            u,
            section.carrier_tris,
            resolved.coordinates_carrier,
            resolved.carrier,
        )
        out = out.at[_dofs(section.carrier_tris).ravel()].add(r.reshape(-1))
    if len(section.poisson_tris):
        r = _apply(
            dd._VMAP_POISSON,  # noqa: SLF001
            u,
            section.poisson_tris,
            resolved.coordinates_poisson,
            resolved.poisson,
        )
        out = out.at[_dofs(section.poisson_tris).ravel()].add(r.reshape(-1))
    index = dd.thermionic_index(section)
    if len(index["node"]):
        r = _VMAP_ROBIN(u[index["node"]], resolved.thermionic)
        out = out.at[(index["node"][:, None] * 3 + np.arange(3)).ravel()].add(
            r.reshape(-1)
        )
    return out.reshape(-1, 3)


def node_means(
    values: jax.Array, resolved: dd.Resolved, section: dd.Section
) -> jax.Array:
    """The area-weighted mean over the adjacent carrier triangles, per vertex.

    The JAX counterpart of `System.node_means`.
    """
    x = resolved.coordinates_carrier
    a, b = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
    area = jnp.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    nodes = section.carrier_tris.ravel()
    total = jnp.zeros(section.n_nodes).at[nodes].add(jnp.repeat(values * area, 3))
    weight = jnp.zeros(section.n_nodes).at[nodes].add(jnp.repeat(area, 3))
    return jnp.where(weight > 0, total / jnp.where(weight > 0, weight, 1.0), 0.0)


def contact_nodes(section: dd.Section) -> tuple[np.ndarray, np.ndarray]:
    """The contact vertices and the contact of each, as `Solver` orders them."""
    nodes = (
        np.concatenate(section.contact_nodes)
        if section.contact_nodes
        else np.zeros(0, int)
    )
    which = np.concatenate(
        [np.full(len(c), i) for i, c in enumerate(section.contact_nodes)]
    ).astype(int)
    return nodes, which


def global_residual(
    u: jax.Array, resolved: dd.Resolved, point: int, section: dd.Section
) -> jax.Array:
    r"""The residual :math:`F(U, P)` the Newton solve zeroes at bias point ``point``.

    The element residual summed over the vertices, with every unknown of a
    contact vertex replaced by its Dirichlet row :math:`U - g(P)`:
    :math:`(\psi, \phi_n, \phi_p) = (\operatorname{asinh}(\hat C / 2\delta) + V,
    V, V)` in units of $V_T$, from the mean net doping and intrinsic density
    around the vertex. The other fixed unknowns (vertices off the carrier
    triangles) are independent of the coefficients.

    Args:
        u: The state, ``(n_nodes, 3)``.
        resolved: The coefficients.
        point: The bias point (the row of ``resolved.voltages``).
        section: The solve's section.
    """
    raw = raw_residual(u, resolved, section)
    nodes, which = contact_nodes(section)
    kinds = np.array(section.kinds)
    ohmic = kinds[which] == "ohmic"
    net = node_means(resolved.carrier["net"], resolved, section)[nodes]
    delta = node_means(resolved.carrier["delta"], resolved, section)[nodes]
    v = resolved.voltages[point][which] / dd.VT
    psi = jnp.where(ohmic, jnp.arcsinh(net / (2 * delta)), resolved.offset[which])
    # a Schottky vertex pins its potential only; its quasi-Fermi rows are the
    # thermionic rows
    out = raw.at[nodes, 0].set(u[nodes, 0] - (psi + v))
    hard = nodes[ohmic]
    out = out.at[hard, 1].set(u[hard, 1] - v[ohmic])
    out = out.at[hard, 2].set(u[hard, 2] - v[ohmic])
    for c, kind in enumerate(section.kinds):
        if kind == "gate":
            gate = section.contact_poisson[c]
            value = resolved.offset[c] + resolved.voltages[point][c] / dd.VT
            out = out.at[gate, 0].set(u[gate, 0] - value)
    return out


def pullback(
    u: np.ndarray,
    adjoint: np.ndarray,
    resolved: dd.Resolved,
    point: int,
    section: dd.Section,
) -> dd.Resolved:
    r""":math:`-(\partial F / \partial P)^T \lambda` at bias point ``point``.

    Args:
        u: The converged state, ``(n_nodes, 3)``.
        adjoint: :math:`\lambda`, ``(n_nodes, 3)``.
        resolved: The coefficients (the design the state solves).
        point: The bias point.
        section: The solve's section.

    Returns:
        The cotangent of every coefficient, as a `Resolved`.
    """
    state = jnp.asarray(u)
    _, pull = jax.vjp(
        lambda r: global_residual(state, r, point, section),
        jax.tree.map(jnp.asarray, resolved),
    )
    (out,) = pull(-jnp.asarray(adjoint))
    return out


@dataclasses.dataclass(frozen=True)
class Readouts:
    """The terminal and field readouts of the states.

    Attributes:
        current, charge: ``(n_points, n_contacts)``, A and C of the slab.
        density: The in-plane current density per carrier triangle,
            ``(n_points, n_triangles, 2)``, A/m^2.
        electrons, holes: The densities at the vertices, ``(n_points,
            n_nodes)``, 1/m^3 (zero off the carrier triangles).
    """

    current: jax.Array
    charge: jax.Array
    density: jax.Array
    electrons: jax.Array
    holes: jax.Array


def readouts(
    states: jax.Array,
    weights: jax.Array,
    fallback: jax.Array,
    resolved: dd.Resolved,
    section: dd.Section,
    *,
    thickness: float,
) -> Readouts:
    r"""The currents, charges, current density and carrier densities of ``states``.

    The terminal current of a contact is the cut flux :math:`q\mu_0 V_T C_0
    \sum_{\text{edges}} (w_i - w_j) f_{ij}` of its doping component's weights
    :math:`w`, each edge flux computed once: a sum of weighted vertex residuals
    would add the round-off of the majority flux at every vertex. The charge is
    :math:`q C_0 L_0^2 \sum_i w_i \hat\rho_i` over the same component, with
    :math:`\hat\rho_i` the vertex's lumped space charge, for an ohmic contact.
    A Schottky or gate contact is a metal plate: its charge is the Poisson
    reaction at its vertices. A contact that shares its component
    (``fallback``) reads its own reaction: the continuity rows' sum for the
    current, the Poisson row's for the charge. The weights and
    ``fallback`` are structure (a stop-gradient).

    Args:
        states: ``(n_points, n_nodes, 3)``, in units of $V_T$.
        weights: ``(n_contacts, n_nodes)``.
        fallback: ``(n_contacts,)``, 1 for a contact on its own reaction.
        resolved: The coefficients.
        section: The solve's section.
        thickness: The slab thickness, m.
    """
    weights = jax.lax.stop_gradient(weights)
    fallback = jax.lax.stop_gradient(fallback) > 0.5
    scale = resolved.scale
    tris = section.carrier_tris
    x = resolved.coordinates_carrier
    carrier = resolved.carrier
    q_current = dd.Q * dd.VT * scale * dd.MU0
    q_charge = dd.Q * scale * dd.L0**2
    current, charge, density = [], [], []
    index = dd.thermionic_index(section)
    for k in range(states.shape[0]):
        u = states[k]
        raw = raw_residual(u, resolved, section)
        flux = _apply(dd._VMAP_EDGES, u, tris, x, carrier)  # noqa: SLF001
        rho = _apply(_VMAP_SPACE_CHARGE, u, tris, x, carrier)
        nodal = jnp.zeros(section.n_nodes).at[tris.ravel()].add(rho.reshape(-1))
        if len(index["node"]):
            rate = _VMAP_ROBIN_TERMS(u[index["node"]], resolved.thermionic)
            thermionic = rate[:, 0] - rate[:, 1]
        i_row, q_row = [], []
        for c, nodes in enumerate(section.contact_nodes):
            kind = section.kinds[c]
            if kind == "gate":
                # the charge on the metal is the Poisson reaction of its surface
                i_row.append(jnp.zeros(()))
                q_row.append(q_charge * jnp.sum(raw[section.contact_poisson[c], 0]))
                continue
            if kind == "schottky":
                mine = index["contact"] == c
                i_row.append(q_current * jnp.sum(thermionic[mine]))
                # a metal plate: the Poisson reaction of its vertices, not the
                # space charge of the semiconductor behind it (the opposite plate)
                q_row.append(q_charge * jnp.sum(raw[nodes, 0]))
                continue
            w = weights[c][tris]
            cut = w[:, dd._EDGE_I] - w[:, dd._EDGE_J]  # noqa: SLF001
            cut_flux = jnp.sum(cut[..., None] * flux)
            reaction = jnp.sum(raw[nodes, 1] + raw[nodes, 2])
            i_row.append(q_current * jnp.where(fallback[c], reaction, cut_flux))
            weighted = jnp.sum(weights[c] * nodal)
            q_row.append(
                q_charge * jnp.where(fallback[c], jnp.sum(raw[nodes, 0]), weighted)
            )
        current.append(jnp.stack(i_row))
        charge.append(jnp.stack(q_row))
        density.append(_apply(dd._VMAP_CURRENT, u, tris, x, carrier))  # noqa: SLF001
    delta = node_means(carrier["delta"], resolved, section)
    on = jnp.asarray(section.carrier_nodes)
    electrons = jnp.where(
        on, scale * delta * jnp.exp(states[:, :, 0] - states[:, :, 1]), 0.0
    )
    holes = jnp.where(
        on, scale * delta * jnp.exp(states[:, :, 2] - states[:, :, 0]), 0.0
    )
    return Readouts(
        current=jnp.stack(current) * thickness,
        charge=jnp.stack(charge) * thickness,
        density=jnp.stack(density),
        electrons=electrons,
        holes=holes,
    )
