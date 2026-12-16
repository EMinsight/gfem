r"""Thermal contact resistance on a cracked mesh.

A `gfem.ThermalContact` is a jump of the temperature across an interior
surface: the flux $(T^+ - T^-)/R_c$ is the surface's own coupling, where the
temperature of one H1 space is single valued. The solve therefore runs on a
*cracked* copy of the mesh: the same tetrahedra in the same order, with the
nodes of the contact surfaces duplicated, so that plain H1 on it has two
independent traces on a contact. This module holds the topology of that
copy (`crack`), the coupling matrix of a contact (`couplings`) and the
exact copy of a cracked H1 temperature to the L2 space of the model's own
mesh (`transfer`), which is how a result is read back.

The copies of a node :math:`i` are one per group of elements around it that
are connected through faces that are not contact faces (and join two elements
of the thermal domain, or two of the excluded volumes: a group never bridges
the contact through an excluded volume). The copies are numbered right after
:math:`i`, so no element changes the relative order of its vertices. NGSolve
orients the edge, face and L2 bases of an element by the global numbers of its
vertices, so every element keeps its basis, and the DOFs of the two facets of
a contact pair up one by one (by position in each facet's DOF list).

A contact whose free edge lies inside the domain (a crack front) leaves the
nodes of that edge with one copy: the temperature stays continuous along it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import weakref
from typing import Any

import jax.numpy as jnp
import ngsolve as ngs
import numpy as np
import scipy.sparse
import scipy.sparse.csgraph

from gfem._engine import quadrature
from gfem._engine.domain import boundary_region
from gfem._engine.fields import fe_space
from gfem._engine.mesh import EngineMesh, inverse_order
from gfem.mesh import _TET_FACES, _TRI_EDGES, Mesh, Region

__all__ = ["Crack", "check_two_sided", "couplings", "crack", "transfer"]


@dataclasses.dataclass(eq=False)
class Crack:
    """The topology of a cracked copy of a mesh, and how it maps back.

    Attributes:
        topology: The cracked mesh's topology (no source file).
        parent: Node ``j`` of the cracked mesh is node ``parent[j]`` of the
            model's mesh.
        plus: The rows of the cracked mesh's surface elements that are the
            contact faces, on their ``+`` side (the first neighbour of the
            original face).
        minus: The rows of the same faces on their ``-`` side: appended after
            the original rows, each in a private region of its own.
        surface_of: The index of the contact surface of each pair.
        surfaces: The contact surfaces, as they were asked.
        pairs: The DOF pairs of each space layout (`couplings`), by space key.
    """

    topology: Any
    parent: np.ndarray
    plus: np.ndarray
    minus: np.ndarray
    surface_of: np.ndarray
    surfaces: tuple[str, ...]
    pairs: dict = dataclasses.field(default_factory=dict)

    def mesh(self, nodes: Any) -> Mesh:
        """The cracked mesh with the model mesh's ``nodes`` copied to every copy."""
        return Mesh(jnp.asarray(np.asarray(nodes)[self.parent]), self.topology)


_CRACKS: weakref.WeakKeyDictionary[Any, dict[tuple, Crack]] = (
    weakref.WeakKeyDictionary()
)


def _keys(faces: np.ndarray, n: int) -> np.ndarray:
    """One integer per facet (rows of node numbers), whatever the node order."""
    f = np.sort(faces, axis=1).astype(np.int64)
    out = f[:, 0]
    for c in range(1, f.shape[1]):
        out = out * n + f[:, c]
    return out


def _rows_of(topology: Any, surfaces: tuple[str, ...]) -> np.ndarray:
    """The surface rows of the contact surfaces, in row order."""
    names = {r.name: r.tag for r in topology.regions if r.dim == topology.dim - 1}
    return np.flatnonzero(np.isin(topology.surface_tags, [names[s] for s in surfaces]))


def check_two_sided(mesh: Mesh, active: np.ndarray, surfaces: tuple[str, ...]) -> None:
    """Every face of each contact surface has a thermal element on both sides.

    Raises:
        ValueError: A contact surface has a face with no element of the thermal
            domain on one side (an exterior face, or one against an excluded
            volume); the message counts them.
    """
    topology = mesh._topology  # noqa: SLF001
    names = {r.name: r.tag for r in topology.regions if r.dim == topology.dim - 1}
    nb = np.asarray(topology.surface_neighbours)
    for surface in surfaces:
        rows = np.flatnonzero(topology.surface_tags == names[surface])
        sides = np.where(nb[rows] >= 0, active[np.maximum(nb[rows], 0)], False)
        bad = int((~sides.all(axis=1)).sum())
        if bad:
            raise ValueError(
                f"gfem.ThermalContact surface {surface!r} has the thermal domain "
                f"on one side only ({bad} of its faces), so it joins nothing. Use "
                "gfem.Convection or gfem.HeatFlux on an exterior surface, or keep "
                "the region on its other side in the thermal domain."
            )


def crack(mesh: Mesh, surfaces: tuple[str, ...], active: np.ndarray) -> Crack:
    """The cracked copy of ``mesh`` along ``surfaces`` (memoized on the topology).

    Args:
        mesh: The model's mesh; only its topology is read.
        surfaces: The contact surface names, each with an element of ``active``
            on both sides of every face (`check_two_sided`).
        active: Per element, whether it is in the thermal domain: a group of
            copies is never joined through a face between an active element and
            an inactive one.

    Returns:
        The crack, with the new nodes numbered right after their parents.
    """
    topology = mesh._topology  # noqa: SLF001
    memo = _CRACKS.setdefault(topology, {})
    key = (tuple(surfaces), hashlib.sha256(np.packbits(active).tobytes()).hexdigest())
    if key not in memo:
        memo[key] = _crack(topology, tuple(surfaces), np.asarray(active, bool))
    return memo[key]


def _crack(  # noqa: PLR0915
    topology: Any, surfaces: tuple[str, ...], active: np.ndarray
) -> Crack:
    t = topology
    dim = t.dim
    nv = dim + 1
    tets = np.asarray(t.volume_elements)
    tris = np.asarray(t.surface_elements)
    nb = np.asarray(t.surface_neighbours)
    n = len(t.imported_nodes)
    names = {r.name: r.tag for r in t.regions if r.dim == dim - 1}
    rows = _rows_of(t, surfaces)
    if (nb[rows] < 0).any():
        raise ValueError("a contact surface lies on the exterior of the mesh")
    on = np.zeros(n, bool)
    on[tris[rows].ravel()] = True
    local = _TET_FACES if dim == 3 else _TRI_EDGES
    # the corner incidences (element, local vertex) at contact nodes
    incident = on[tets]
    index = -np.ones(tets.shape, np.int64)
    index[incident] = np.arange(incident.sum())
    contact_keys = _keys(tris[rows], n)
    # faces shared by two elements, which are not contact faces
    faces = tets[:, local].reshape(-1, dim)
    face_keys = _keys(faces, n)
    order = np.argsort(face_keys, kind="stable")
    sorted_keys = face_keys[order]
    same = np.flatnonzero(sorted_keys[1:] == sorted_keys[:-1])
    a, b = order[same], order[same + 1]
    ta, tb = a // nv, b // nv
    # a contact face joins nothing; a face between an active and an inactive
    # element would bridge a contact through an excluded volume
    keep = ~np.isin(sorted_keys[same], contact_keys) & (active[ta] == active[tb])
    a, ta, tb = a[keep], ta[keep], tb[keep]
    left, right = [], []
    for col in range(nv):
        node = tets[ta, col]
        on_face = on[node] & (col != a % nv)
        match = tets[tb] == node[:, None]
        where = np.argmax(match, axis=1)
        on_face &= match.any(axis=1)
        left.append(index[ta[on_face], col])
        right.append(index[tb[on_face], where[on_face]])
    left, right = np.concatenate(left), np.concatenate(right)
    count = int(incident.sum())
    if count == 0:
        raise ValueError("a contact surface has no faces")
    graph = scipy.sparse.coo_matrix(
        (np.ones(len(left)), (left, right)), shape=(count, count)
    )
    _, group = scipy.sparse.csgraph.connected_components(graph, directed=False)
    # the copy of each incidence: the rank of its group among its node's groups
    node_of = tets[incident]
    pairs = np.unique(np.stack([node_of, group], axis=1), axis=0)
    first = np.searchsorted(pairs[:, 0], pairs[:, 0], side="left")
    rank_of_pair = np.arange(len(pairs)) - first
    per_node = np.bincount(pairs[:, 0], minlength=n)
    copies = np.where(per_node > 0, per_node, 1)
    offset = np.concatenate([[0], np.cumsum(copies)[:-1]])
    parent = np.repeat(np.arange(n), copies)
    at = np.searchsorted(
        pairs[:, 0] * (count + 1) + pairs[:, 1], node_of * (count + 1) + group
    )
    rank = np.zeros(tets.shape, np.int64)
    rank[incident] = rank_of_pair[at]
    new_tets = offset[tets] + rank

    def through(element: np.ndarray, nodes: np.ndarray) -> np.ndarray:
        """The copies of ``nodes`` (rows) seen from ``element`` (one per row)."""
        out = offset[nodes].copy()
        for c in range(nodes.shape[1]):
            loc = np.argmax(tets[element] == nodes[:, c][:, None], axis=1)
            out[:, c] += rank[element, loc]
        return out

    # A surface row takes the node copies of a neighbour in the thermal domain:
    # at a contact's rim the crack also gives the excluded side its own copy, and
    # a condition on the interface with the excluded region must not land there.
    first = (nb[:, 0] >= 0) & active[np.maximum(nb[:, 0], 0)]
    owner = np.where(first, nb[:, 0], np.where(nb[:, 1] >= 0, nb[:, 1], nb[:, 0]))
    new_tris = offset[tris].copy()
    has = owner >= 0
    new_tris[has] = through(owner[has], tris[has])
    far_tris = through(nb[rows, 1], tris[rows])
    new_tris[rows] = through(nb[rows, 0], tris[rows])
    plus_nb = nb.copy()
    plus_nb[rows, 1] = -1
    far_nb = np.stack([nb[rows, 1], -np.ones(len(rows), np.int64)], axis=1)
    # the far side of each contact is a private region of its own
    taken = {r.name for r in t.regions}
    top = max(r.tag for r in t.regions)
    far_names, far_tags = [], {}
    for i, s in enumerate(surfaces):
        name = f"{s}~far"
        while name in taken:
            name += "~"
        taken.add(name)
        far_names.append(name)
        far_tags[names[s]] = top + 1 + i
    far_tag = np.array([far_tags[x] for x in t.surface_tags[rows]], np.int64)
    regions = t.regions + tuple(
        Region(name, top + 1 + i, dim - 1) for i, name in enumerate(far_names)
    )
    cracked = dataclasses.replace(
        t,
        imported_nodes=np.asarray(t.imported_nodes)[parent],
        regions=regions,
        volume_elements=new_tets,
        surface_elements=np.concatenate([new_tris, far_tris]),
        surface_tags=np.concatenate([t.surface_tags, far_tag]),
        surface_entities=np.concatenate([t.surface_entities, far_tag]),
        surface_neighbours=np.concatenate([plus_nb, far_nb]),
        source=None,
    )
    by_tag = {names[s]: i for i, s in enumerate(surfaces)}
    return Crack(
        topology=cracked,
        parent=parent,
        plus=rows,
        minus=len(tris) + np.arange(len(rows)),
        surface_of=np.array([by_tag[x] for x in t.surface_tags[rows]], np.int64),
        surfaces=surfaces,
    )


def _sparse(matrix: Any) -> scipy.sparse.csr_matrix:
    rows, cols, values = matrix.COO()
    return scipy.sparse.csr_matrix(
        (np.asarray(values), (np.asarray(rows), np.asarray(cols))),
        shape=(matrix.height, matrix.width),
    )


def _dof_pairs(
    space: ngs.FESpace, built: EngineMesh, found: Crack
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per contact surface, its ``+`` DOFs and the DOF each is paired with."""
    n_rows = len(found.topology.surface_elements)
    inverse = inverse_order(built.facet_order, n_rows)
    out = []
    for s in range(len(found.surfaces)):
        mine = found.surface_of == s
        plus, minus = [], []
        for p, m in zip(found.plus[mine], found.minus[mine], strict=True):
            dp = space.GetDofNrs(ngs.ElementId(ngs.BND, int(inverse[p])))
            dm = space.GetDofNrs(ngs.ElementId(ngs.BND, int(inverse[m])))
            if len(dp) != len(dm) or min(dp) < 0 or min(dm) < 0:
                raise RuntimeError("the two sides of a contact face disagree in DOFs")
            plus.extend(dp)
            minus.extend(dm)
        both = np.unique(np.stack([plus, minus], axis=1), axis=0)
        if len(np.unique(both[:, 0])) != len(both):
            raise RuntimeError("a contact DOF has two partners on the other side")
        out.append((both[:, 0], both[:, 1]))
    return out


def couplings(
    space: ngs.FESpace,
    built: EngineMesh,
    found: Crack,
    order: int,
    key: tuple,
) -> list[scipy.sparse.csr_matrix]:
    r"""The coupling per unit conductance of each contact surface (file units).

    :math:`C_S = \Pi_S^T M_S \Pi_S` with :math:`M_S` the mass of the ``+``
    faces of surface :math:`S` times the mesh's length unit (as the
    convection mass) and :math:`\Pi_S` the jump matrix (``+1`` on a DOF of the
    ``+`` side, ``-1`` on its partner): :math:`x^T C_S x = \int_S [x]^2` for the
    jump :math:`[x]`. A contact of resistance :math:`R_S` adds
    :math:`C_S / R_S` to the operator.

    Args:
        space: The cracked mesh's H1 space.
        built: Its engine mesh.
        found: The crack.
        order: The solve order (it fixes the boundary rule).
        key: What fixes the numbering of ``space`` (its layout): the DOF
            pairs are kept by it.
    """
    if key not in found.pairs:
        found.pairs[key] = _dof_pairs(space, built, found)
    u, v = space.TnT()
    out = []
    for surface, (plus, minus) in zip(found.surfaces, found.pairs[key], strict=True):
        region = boundary_region(built, (surface,))
        form = ngs.BilinearForm(space)
        form += built.scale * u * v * quadrature.ds(order, definedon=region)
        form.Assemble()
        mass = _sparse(form.mat)[plus][:, plus]
        k = len(plus)
        jump = scipy.sparse.csr_matrix(
            (
                np.r_[np.ones(k), -np.ones(k)],
                (np.r_[np.arange(k), np.arange(k)], np.r_[plus, minus]),
            ),
            shape=(k, space.ndof),
        )
        out.append(scipy.sparse.csr_matrix(jump.T @ mass @ jump))
    return out


def transfer(  # noqa: PLR0917
    space: ngs.FESpace,
    cracked: Mesh,
    model_mesh: Mesh,
    regions: tuple[str, ...],
    excluded: tuple[tuple[int, int], ...],
    order: int,
) -> scipy.sparse.csr_matrix:
    r"""The exact copy :math:`E` of a cracked H1 vector to L2 of the model's mesh.

    The H1 solution is a polynomial of degree ``order`` on each element, so
    its L2 coefficients on the cracked mesh are exact, and they number the L2
    space of the model's own mesh the same way (the cells and their order are
    the same, and the L2 bases are oriented by the vertex numbers, which the
    copies keep in relative order). The rows of :math:`E` are that numbering.

    Raises:
        AssertionError: The two L2 layouts differ.
    """
    built, l2, _ = fe_space(cracked, regions, excluded, "l2", order)
    model_built, model_l2, _ = fe_space(model_mesh, regions, excluded, "l2", order)
    if not (
        model_l2.ndof == l2.ndof
        and np.array_equal(built.cell_order, model_built.cell_order)
    ):
        raise AssertionError("the cracked mesh's L2 layout is not the model mesh's")
    return _sparse(ngs.ConvertOperator(space, l2))
