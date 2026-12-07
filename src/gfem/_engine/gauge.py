r"""The tree-cotree gauge basis of a driven operator, and its gauge template.

The driven field :math:`x` on the free DOFs of the H(curl) space :math:`V`
is written :math:`x = T y` with the gauge basis

.. math::

    T = \begin{bmatrix} E_c & G_f & X \end{bmatrix},

square and nonsingular from the free DOFs of the gauge space
:math:`Y = V \times H^1 \times \mathbb{C}^k` to those of :math:`V`:

- :math:`E_c`: a unit column per free cotree H(curl) DOF;
- :math:`G_f`: the discrete gradient of each free H1 DOF, read off NGSolve's
  ``CreateGradient``; a vertex potential is pivoted on the tree edge to its
  parent in a breadth-first spanning forest, a high-order gradient on its
  single H(curl) entry;
- :math:`X`: one floating-potential column :math:`G\,\mathbf{1}_s` per PEC
  conductor :math:`s` other than its region's reference conductor.

Conductors are the connected components of the fixed (PEC) vertices through
fixed edges, each contracted to one node of the forest. Per connected
electromagnetic region one potential is dropped: its reference conductor
(the one with the most vertices, ties to the lowest index), or one vertex
constant in a region without PEC. T depends on the mesh topology and the
PEC set only, so it is cached per topology and survives node moves.

A piece :math:`A_k` becomes :math:`\hat A_k = T^\mathsf{T} A_k T`; a curl
piece is formed on the cotree block alone, :math:`E_c^\mathsf{T} A_k E_c`,
so its gradient rows and columns hold exact zeros, which the low-frequency
accuracy rests on. Every :math:`\hat A_k` lies in the symbolic
gauged pattern :math:`|T|^\mathsf{T} |P| \, |T|`, :math:`P` the element graph
of :math:`V`; the gauge template is a complex NGSolve matrix on :math:`Y`
whose free CSR is that pattern, in its order.

Not for periodic pairs, Bloch wave vectors or ranks: `resolve_gauge` decides
whether a driven solve runs through the gauge (``SolverOptions.gauge``).
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import itertools
import math
import threading
import time
import weakref
from typing import TYPE_CHECKING, Any, Literal

import ngsolve as ngs
import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph

from gfem._engine.runtime import serial_spaces
from gfem._linalg import KRYLOV_KINDS, report
from gfem._linalg.base import free_mask
from gfem._linalg.pieces import _positions
from gfem._pytree import readonly
from gfem.errors import DistributedUnsupportedError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gfem._engine.driven import DrivenOperator

#: Piece kinds whose form reads the field's curl only: zero on gradients.
CURL_KINDS = frozenset({"curl", "curl trace"})

Reference = Literal["largest", "smallest"]

#: Entries of the gauge space's superset graph masked per chunk (`_template`).
_MASK_CHUNK = 1 << 22

#: Entries of a row block a threaded product keeps at least (`_product`).
_PRODUCT_BLOCK = 1 << 20

#: A hat with at least 1/`_MERGE_RATIO` of the pattern's entries has its positions
#: merged against the whole pattern; a smaller one reads the rows it touches.
_MERGE_RATIO = 8


@dataclasses.dataclass(frozen=True, eq=False)
class GaugeBasis:
    r"""The gauge basis T of a driven space and its gauge template.

    Rows of :math:`T` are the free DOFs of the driven space :math:`V`
    (`v_dofs`), columns the free DOFs of the gauge space :math:`Y` (`y_dofs`,
    increasing), so the cotree columns come first. "Y-free numbering" below
    is the column numbering of :math:`T`.

    Attributes:
        T: The gauge basis, real, ``(n, n)`` CSR.
        TT: :math:`T^\mathsf{T}`, CSR.
        v_dofs: The free DOFs of :math:`V`, row ``i`` of :math:`T` is DOF
            ``v_dofs[i]``.
        y_dofs: The free DOFs of :math:`Y`, column ``j`` of :math:`T` is DOF
            ``y_dofs[j]``; increasing.
        cotree: The number of cotree columns, the first ones of :math:`T`.
        cotree_rows: The row of :math:`T` of each cotree column's unit entry.
        ndof_y: The DOFs of :math:`Y`: the driven space's base space, the H1
            space of its gradients, one per floating potential.
        free: The free DOFs of :math:`Y` (`y_dofs`) as a BitArray.
        pattern: The symbolic gauged pattern :math:`|T|^\mathsf{T} |P| \, |T|`
            in Y-free numbering, CSR with sorted indices and unit values.
        ungauged_nnz: The entries of :math:`P` on the free DOFs of
            :math:`V`, the ungauged pattern `pattern` is compared with.
        template: The gauge template: a complex NGSolve sparse matrix on
            :math:`Y`, empty off the free rows, whose free CSR is `pattern`
            in its order. Pattern only (its values are not the operator's);
            never pickled.
        key: A digest of :math:`T` and `y_dofs`: two bases with one key
            gauge alike (the free set of :math:`Y`, the conductors and their
            references).
        conductors: The PEC conductors.
        floating: The floating potentials (conductors that are not a
            reference conductor).
        regions: The connected electromagnetic regions, one dropped
            potential each.
        timings: Build time in seconds: ``"basis"`` (gradient and forest)
            and ``"template"`` (pattern and template).
    """

    T: sp.csr_matrix
    TT: sp.csr_matrix
    v_dofs: np.ndarray
    y_dofs: np.ndarray
    cotree: int
    cotree_rows: np.ndarray
    ndof_y: int
    free: ngs.BitArray
    pattern: sp.csr_matrix
    ungauged_nnz: int
    template: Any
    key: tuple
    conductors: int
    floating: int
    regions: int
    timings: Mapping[str, float]
    # T on the whole driven space's rows, by its DOF count
    _spread: dict[int, sp.csr_matrix] = dataclasses.field(
        default_factory=dict, init=False, repr=False
    )

    def _on_space(self, ndof: int) -> sp.csr_matrix:
        r"""``T_full``, row :math:`i` of :math:`T` at ``v_dofs[i]``.

        Shape ``(ndof, n)``, built once per ``ndof``; the other rows are empty.
        The free DOFs ``v_dofs`` increase, so a product of the free rows of
        :math:`A` with it meets the same entries in the same order as with the
        free block of :math:`A`.
        """
        held = self._spread.get(ndof)
        if held is None:
            # `_spread_rows` checks that `v_dofs` increases, which the equal
            # order of the products rests on
            held = self._spread.setdefault(
                ndof, _spread_rows(self.T, self.v_dofs, ndof)
            )
        return held

    def transform(self, piece: Any, kind: str) -> sp.csr_matrix:
        r"""The gauged piece :math:`\hat A_k = T^\mathsf{T} A_k T`, Y-free numbering.

        A piece of a `CURL_KINDS` kind is formed on the cotree block only,
        :math:`E_c^\mathsf{T} A_k E_c`: its gradient rows and columns are
        exact zeros, not round-off.

        Args:
            piece: The assembled piece on the whole driven space, an NGSolve
                sparse matrix or a SciPy sparse matrix.
            kind: The piece's kind (`gfem._engine.terms.Piece.kind`).

        Returns:
            CSR with sorted indices, inside `pattern`.
        """
        a = _to_scipy(piece)
        if kind in CURL_KINDS:
            dofs = self.v_dofs[self.cotree_rows]
            # the rows, then the columns by one pass: new index of each cotree DOF
            rows = a[dofs]
            new = np.full(a.shape[1], -1, np.int64)
            new[dofs] = np.arange(len(dofs))
            cols = new[rows.indices]
            keep = cols >= 0
            kept = np.zeros(len(keep) + 1, np.int64)
            np.cumsum(keep, out=kept[1:])
            n = self.T.shape[1]
            m = len(dofs)
            indptr = np.concatenate([kept[rows.indptr], np.full(n - m, kept[-1])])
            hat = sp.csr_matrix((rows.data[keep], cols[keep], indptr), shape=(n, n))
        else:
            # only the free rows of A are read: the fixed DOFs' rows meet empty
            # rows of T^T, so they are never gathered
            free_rows = a[self.v_dofs]
            hat = sp.csr_matrix(
                _product(self.TT, _product(free_rows, self._on_space(a.shape[0])))
            )
        hat.sum_duplicates()
        hat.sort_indices()
        return hat

    def positions(self, hat: sp.csr_matrix) -> np.ndarray:
        r"""The positions of ``hat``'s entries in `pattern`'s (and `template`'s) values.

        A ``hat`` with a good share of `pattern`'s entries is merged with it
        row by row: the elementwise product of `pattern`'s position ids with
        ``hat``'s structure, linear in both. A small one (a surface piece)
        searches only the pattern rows it touches. Both give the positions
        in ``hat``'s entry order.

        Args:
            hat: A gauged piece, CSR with sorted indices and no duplicates
                (what `transform` returns).

        Returns:
            The positions, int64, one per entry of ``hat``.

        Raises:
            ValueError: ``hat`` has an entry outside `pattern`.
        """
        if hat.nnz * _MERGE_RATIO >= self.pattern.nnz and hat.has_canonical_format:
            p = self.pattern
            # `pattern`'s structure with the value position plus one as data,
            # built here so that nothing of pattern size stays on the basis
            ids = sp.csr_matrix(
                (np.arange(1, p.nnz + 1, dtype=np.int64), p.indices, p.indptr),
                shape=p.shape,
            )
            unit = sp.csr_matrix(
                (np.ones(hat.nnz, np.int64), hat.indices, hat.indptr), shape=hat.shape
            )
            merged = ids.multiply(unit)
            del ids
            # an entry outside the pattern has no counterpart in the product
            if merged.nnz == hat.nnz:
                return np.asarray(merged.data - 1, dtype=np.int64)
            at = None
        else:
            at = _positions(
                self.pattern.indptr, self.pattern.indices, hat.indptr, hat.indices
            )
        if at is None:
            raise ValueError(
                "The gauged piece has an entry outside the gauged pattern."
            )
        return at


# Per mesh topology, its bases by space key and reference rule (`gauge_basis`).
_BASES: weakref.WeakKeyDictionary[Any, dict[tuple, GaugeBasis]] = (
    weakref.WeakKeyDictionary()
)
_LOCK = threading.Lock()


def gauge_basis(
    operator: DrivenOperator, *, reference: Reference = "largest"
) -> GaugeBasis:
    """The gauge basis of ``operator``'s space, cached per mesh topology.

    The cache is keyed by the operator's topology and space key (solve
    domain, order, PEC surfaces): a node move keeps the basis.

    Args:
        operator: A driven operator on one process, without periodic pairs
            or a Bloch wave vector.
        reference: Which conductor of each region is its reference: the one
            with the most vertices (``"largest"``, the rule), or the fewest
            (``"smallest"``, to check that the field does not depend on it).
            Ties go to the lowest conductor index.

    Raises:
        ValueError: ``operator`` is periodic, Bloch-phased or distributed.
    """
    if operator.expansion is not None or operator.symmetry != "complex_symmetric":
        raise ValueError("The tree-cotree gauge does not take periodic pairs.")
    if operator.layout is not None:
        raise ValueError("The tree-cotree gauge runs on one process.")
    key = (operator.space_key, reference)
    topology = operator.topology
    with _LOCK:
        held = None if topology is None else _BASES.setdefault(topology, {})
        basis = None if held is None else held.get(key)
        built = basis is None
        if basis is None:
            basis = _build(operator.space, reference)
            if held is not None:
                held[key] = basis
    if built:
        report.gauge_basis(
            v_unknowns=len(basis.v_dofs),
            y_unknowns=len(basis.y_dofs),
            conductors=basis.conductors,
            floating=basis.floating,
            nnz=basis.pattern.nnz,
            ungauged_nnz=basis.ungauged_nnz,
            basis_seconds=basis.timings["basis"],
            template_seconds=basis.timings["template"],
        )
    return basis


def _build(space: Any, reference: Reference) -> GaugeBasis:
    """The gauge basis and template of the compressed H(curl) ``space``."""
    start = time.perf_counter()
    base = space.GetBaseSpace()
    active = _active_dofs(space, base)
    gradient, h1 = base.CreateGradient()
    g = sp.csc_matrix(_to_scipy(gradient)[active])
    g.eliminate_zeros()
    free = free_mask(space.FreeDofs(), space.ndof)
    vertex = np.arange(h1.ndof) < base.mesh.nv
    forest = _forest(g, vertex, free, reference)
    # Y index of each column: cotree DOFs in the base space, then H1, then
    # one number per floating potential
    n_base, n_h1 = base.ndof, h1.ndof
    y = np.concatenate(
        [
            active[forest.cotree],
            n_base + forest.h1_columns,
            n_base + n_h1 + np.arange(forest.floating),
        ]
    )
    order = np.argsort(y, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    t = sp.csr_matrix(
        (forest.values, (forest.rows, rank[forest.columns])),
        shape=(len(y), len(y)),
    )
    t.sum_duplicates()
    t.sort_indices()
    y_dofs = y[order]
    n_cotree = len(forest.cotree)
    # the cotree columns keep their order and come first (base DOFs < n_base)
    cotree_rows = forest.rows[:n_cotree]
    basis_time = time.perf_counter() - start
    start = time.perf_counter()
    n_y = n_base + n_h1 + forest.floating
    pattern, ungauged_nnz, template = _template(
        base,
        h1=h1,
        floating=forest.floating,
        t=t,
        y_dofs=y_dofs,
        v_base=active[forest.free_rows],
    )
    template_time = time.perf_counter() - start
    free_y = np.zeros(n_y, bool)
    free_y[y_dofs] = True
    digest = hashlib.blake2b(digest_size=16)
    for array in (y_dofs, t.indptr, t.indices, t.data):
        digest.update(np.ascontiguousarray(array).tobytes())
    return GaugeBasis(
        T=t,
        TT=sp.csr_matrix(t.T),
        v_dofs=readonly(forest.free_rows),
        y_dofs=readonly(y_dofs),
        cotree=n_cotree,
        cotree_rows=readonly(cotree_rows),
        ndof_y=n_y,
        free=ngs.BitArray(free_y.tolist()),
        pattern=pattern,
        ungauged_nnz=ungauged_nnz,
        template=template,
        key=("tree_cotree", digest.hexdigest()),
        conductors=forest.conductors,
        floating=forest.floating,
        regions=forest.regions,
        timings={"basis": basis_time, "template": template_time},
    )


@dataclasses.dataclass(frozen=True)
class _Forest:
    """The columns of T as COO triplets over the free rows, before ordering.

    Columns: ``cotree`` unit columns first, then the gradients of
    ``h1_columns``, then ``floating`` floating potentials.
    """

    rows: np.ndarray  # row of T: position among the free DOFs
    columns: np.ndarray
    values: np.ndarray
    free_rows: np.ndarray  # the free DOFs, row i of T is free_rows[i]
    cotree: np.ndarray  # the cotree DOFs
    h1_columns: np.ndarray
    floating: int
    conductors: int
    regions: int


@dataclasses.dataclass(frozen=True)
class _Graph:
    """The vertex graph read off a discrete gradient, conductors contracted.

    Nodes ``0 .. nv - 1`` are the vertex columns (free ones only carry
    edges), ``nv + c`` conductor ``c``. ``edges`` holds, per node pair, the
    row of the gradient joining them plus one (symmetric CSR).
    """

    edges: sp.csr_matrix
    nv: int
    vcols: np.ndarray  # the gradient's column of each vertex
    vfree: np.ndarray  # free vertices
    pec: np.ndarray  # fixed vertices with a gradient entry
    conductor: np.ndarray  # the conductor of each of ``pec``
    sizes: np.ndarray  # the vertices of each conductor
    column_free: np.ndarray  # gradient columns that touch free DOFs only


def _graph(g: sp.csc_matrix, vertex: np.ndarray, free: np.ndarray) -> _Graph:
    """The vertex graph of the discrete gradient ``g``, conductors contracted.

    A row of ``g`` with two vertex entries is an edge. Conductors are the
    connected components of the fixed vertices through fixed edges.
    """
    counts = np.diff(g.indptr)
    unit = sp.csc_matrix((np.ones(g.nnz), g.indices, g.indptr), shape=g.shape)
    column_free = (counts > 0) & ~((unit.T @ (~free).astype(float)) > 0)
    vcols = np.flatnonzero(vertex)
    nv = len(vcols)
    gv = sp.csr_matrix(g[:, vcols])
    vfree = column_free[vcols]
    edge = np.flatnonzero(np.diff(gv.indptr) == 2)
    ea = gv.indices[gv.indptr[edge]]
    eb = gv.indices[gv.indptr[edge] + 1]
    fixed = ~free[edge] & ~vfree[ea] & ~vfree[eb]
    pec = np.flatnonzero(~vfree & (counts[vcols] > 0))
    joined = sp.coo_matrix(
        (np.ones(int(fixed.sum())), (ea[fixed], eb[fixed])), shape=(nv, nv)
    )
    _, label = csgraph.connected_components(joined, directed=False)
    _, conductor = np.unique(label[pec], return_inverse=True)
    n_cond = int(conductor.max()) + 1 if len(pec) else 0
    node = np.where(vfree, np.arange(nv), -1)
    node[pec] = nv + conductor
    nn = nv + n_cond
    # free edges between two distinct nodes, one row per node pair
    ok = free[edge] & (node[ea] >= 0) & (node[eb] >= 0) & (node[ea] != node[eb])
    na, nb, rows = node[ea[ok]], node[eb[ok]], edge[ok]
    lo, hi = np.minimum(na, nb), np.maximum(na, nb)
    _, first = np.unique(lo.astype(np.int64) * nn + hi, return_index=True)
    edges = sp.coo_matrix((rows[first] + 1, (lo[first], hi[first])), shape=(nn, nn))
    return _Graph(
        edges=sp.csr_matrix(edges + edges.T),
        nv=nv,
        vcols=vcols,
        vfree=vfree,
        pec=pec,
        conductor=conductor,
        sizes=np.bincount(conductor, minlength=n_cond),
        column_free=column_free,
    )


def _spanning_forest(
    graph: _Graph, reference: Reference
) -> tuple[np.ndarray, np.ndarray, int]:
    """The breadth-first spanning forest of ``graph``, one tree per region.

    Each connected region is rooted at its reference conductor (most
    vertices for ``"largest"``, fewest for ``"smallest"``, ties to the lowest
    index) or, without one, at its first free vertex; the root's potential
    is dropped.

    Returns:
        The non-root nodes, the gradient row of the tree edge to each one's
        parent (its pivot), and the number of regions.
    """
    edges, nv = graph.edges, graph.nv
    nn = edges.shape[0]
    _, region = csgraph.connected_components(edges, directed=False)
    nodes = np.concatenate([np.flatnonzero(graph.vfree), np.arange(nv, nn)])
    is_vertex = nodes < nv
    weight = np.zeros(len(nodes), np.int64)
    sizes = graph.sizes[nodes[~is_vertex] - nv]
    weight[~is_vertex] = -sizes if reference == "largest" else sizes
    ranked = np.lexsort((nodes, weight, is_vertex, region[nodes]))
    _, first = np.unique(region[nodes][ranked], return_index=True)
    roots = nodes[ranked][first]
    # one search from a virtual node joined to every root
    virtual = sp.coo_matrix(
        (np.ones(len(roots), np.int64), (np.full(len(roots), nn), roots)),
        shape=(nn + 1, nn + 1),
    )
    padded = edges.copy()
    padded.resize((nn + 1, nn + 1))
    reached, parent = csgraph.breadth_first_order(
        sp.csr_matrix(padded + virtual + virtual.T),
        nn,
        directed=False,
        return_predecessors=True,
    )
    child = reached[1:][parent[reached[1:]] != nn]
    if not len(child):  # every node a root (SciPy gives a sparse empty pick)
        return child, np.zeros(0, np.int64), len(roots)
    pivot = np.asarray(edges[child, parent[child]]).ravel().astype(np.int64) - 1
    return child, pivot, len(roots)


def _forest(
    g: sp.csc_matrix, vertex: np.ndarray, free: np.ndarray, reference: Reference
) -> _Forest:
    """T's columns from the discrete gradient ``g`` (DOFs by H1 DOFs).

    ``vertex`` marks the vertex columns of ``g``, ``free`` the free DOFs.
    """
    n, m = g.shape
    graph = _graph(g, vertex, free)
    child, pivot, regions = _spanning_forest(graph, reference)
    is_v = child < graph.nv
    floating = child[~is_v] - graph.nv
    # columns: free vertex potentials, high-order gradients, floating potentials
    hcols = np.flatnonzero(~vertex & graph.column_free)
    if np.any(np.diff(g.indptr)[hcols] != 1):
        raise RuntimeError("A high-order gradient column has more than one entry.")
    h1_columns = np.concatenate([graph.vcols[child[is_v]], hcols])
    pivots = np.concatenate([pivot[is_v], g.indices[g.indptr[hcols]], pivot[~is_v]])
    taken = np.bincount(pivots, minlength=n)
    if np.any(taken > 1) or not free[pivots].all():
        raise RuntimeError("The gauge pivots clash or hit a fixed DOF.")
    free_rows = np.flatnonzero(free)
    position = np.full(n, -1, np.int64)
    position[free_rows] = np.arange(len(free_rows))
    cotree = free_rows[taken[free_rows] == 0]
    gf = sp.coo_matrix(g[:, h1_columns])
    # floating potentials: the gradient of each conductor's vertex indicator
    column_of = np.full(len(graph.sizes), -1, np.int64)
    column_of[floating] = np.arange(len(floating))
    on = column_of[graph.conductor] >= 0
    indicator = sp.csc_matrix(
        (
            np.ones(int(on.sum())),
            (graph.vcols[graph.pec[on]], column_of[graph.conductor[on]]),
        ),
        shape=(m, len(floating)),
    )
    x = sp.coo_matrix(g @ indicator)
    x.eliminate_zeros()  # the conductor's own edges cancel exactly
    if np.any(position[gf.row] < 0) or np.any(position[x.row] < 0):
        raise RuntimeError("A gradient column of the gauge reaches a fixed DOF.")
    n_cotree = len(cotree)
    return _Forest(
        rows=np.concatenate([position[cotree], position[gf.row], position[x.row]]),
        columns=np.concatenate(
            [
                np.arange(n_cotree),
                n_cotree + gf.col,
                n_cotree + len(h1_columns) + x.col,
            ]
        ),
        values=np.concatenate([np.ones(n_cotree), gf.data, x.data]),
        free_rows=free_rows,
        cotree=cotree,
        h1_columns=h1_columns,
        floating=len(floating),
        conductors=len(graph.sizes),
        regions=regions,
    )


def _template(
    base: Any,
    *,
    h1: Any,
    floating: int,
    t: sp.csr_matrix,
    y_dofs: np.ndarray,
    v_base: np.ndarray,
) -> tuple[sp.csr_matrix, int, Any]:
    r"""The symbolic gauged pattern, :math:`P`'s entries and the gauge template.

    A complex form on :math:`Y` has the full element blocks for its graph
    (each number DOF's row dense), a superset of the gauged pattern, whose
    :math:`V` block is the element graph :math:`P`. The pattern's entries
    are set to 1, every other to 0, and ``DeleteZeroElements`` keeps the
    pattern. ``v_base`` holds the base-space DOF of each row of ``t``.
    Returns the pattern, the entries of :math:`P` on those rows, and the
    template.
    """
    mesh = base.mesh
    with serial_spaces():
        spaces = [
            base,
            h1,
            *(ngs.NumberSpace(mesh, complex=True) for _ in range(floating)),
        ]
        gauge_space = ngs.FESpace(spaces)
    trial, test = gauge_space.TnT()
    form = ngs.BilinearForm(gauge_space, symmetric=False)
    form += trial[0] * test[0] * ngs.dx
    form.Assemble()
    superset = form.mat
    _, cols, rowptr = superset.CSR()
    cols = np.asarray(cols)
    rowptr = np.asarray(rowptr)
    n_y = gauge_space.ndof
    graph = sp.csr_matrix(
        (np.ones(len(cols), np.float32), cols, rowptr), shape=(n_y, n_y)
    )
    # P's entries on the free rows of V: both ends of the entry in v_base
    free_v = np.zeros(n_y, bool)
    free_v[v_base] = True
    ungauged_nnz = int(
        np.count_nonzero(
            np.repeat(free_v, np.diff(rowptr.astype(np.int64))) & free_v[cols]
        )
    )
    # Only the rows of the graph at v_base are read (the H1 and number rows are
    # dropped), against |T| on the whole space (its rows at v_base): the entries
    # of those rows off v_base meet empty rows.
    t_abs = abs(t).astype(np.float32)
    a = _spread_rows(t_abs, v_base, n_y)
    pattern = sp.csr_matrix(
        _product(sp.csr_matrix(t_abs.T), _product(graph[v_base], a))
    )
    del graph
    pattern.sum_duplicates()
    pattern.sort_indices()
    pattern.data = np.ones(pattern.nnz, np.int8)
    _mask(superset, rowptr, cols, pattern, y_dofs)
    template = superset.DeleteZeroElements(0.5)
    if template.nze != pattern.nnz:  # pragma: no cover - NGSolve keeps the mask
        raise RuntimeError("The gauge template lost the gauged pattern.")
    return pattern, ungauged_nnz, template


def _mask(
    matrix: Any,
    rowptr: np.ndarray,
    cols: np.ndarray,
    pattern: sp.csr_matrix,
    y_dofs: np.ndarray,
) -> None:
    r"""Set ``matrix``'s values to 1 on ``pattern`` (rows/cols ``y_dofs``), 0 elsewhere.

    Per chunk of rows, the elementwise product of the graph's rows (data the
    value position plus one) with ``pattern`` mapped to the gauge space's
    numbering gives the positions to set: a sorted merge, linear in both.

    Raises:
        RuntimeError: an entry of ``pattern`` is not in ``matrix``'s graph.
    """
    values = matrix.AsVector().FV().NumPy()
    values[:] = 0
    rowptr = rowptr.astype(np.int64)
    n_y = int(matrix.width)
    per_row = max(1, len(cols) // max(1, len(y_dofs)))
    step = max(1, _MASK_CHUNK // per_row)
    for lo in range(0, len(y_dofs), step):
        hi = min(lo + step, len(y_dofs))
        rows = y_dofs[lo:hi]
        starts, ends = rowptr[rows], rowptr[rows + 1]
        span = ends - starts
        offset = np.cumsum(span) - span
        at = np.repeat(starts - offset, span) + np.arange(span.sum())
        indptr = np.concatenate([[0], np.cumsum(span)])
        # the value position plus one, exact in float64 below 2^53
        graph = sp.csr_matrix(
            ((at + 1).astype(np.float64), cols[at], indptr), shape=(hi - lo, n_y)
        )
        a, b = pattern.indptr[lo], pattern.indptr[hi]
        # y_dofs increases: the columns keep their sorted order
        wanted = sp.csr_matrix(
            (
                np.ones(b - a),
                y_dofs[pattern.indices[a:b]],
                pattern.indptr[lo : hi + 1] - a,
            ),
            shape=(hi - lo, n_y),
        )
        found = graph.multiply(wanted)
        if found.nnz != wanted.nnz:
            raise RuntimeError("The gauged pattern leaves the gauge space's graph.")
        values[found.data.astype(np.int64) - 1] = 1


def _spread_rows(matrix: sp.csr_matrix, rows: np.ndarray, n: int) -> sp.csr_matrix:
    """``matrix`` with row ``i`` moved to ``rows[i]`` of ``n`` (``rows`` increasing)."""
    assert np.all(rows[1:] > rows[:-1])  # noqa: S101
    counts = np.zeros(n + 1, matrix.indptr.dtype)
    counts[rows + 1] = np.diff(matrix.indptr)
    return sp.csr_matrix(
        (matrix.data, matrix.indices, np.cumsum(counts, dtype=matrix.indptr.dtype)),
        shape=(n, matrix.shape[1]),
    )


def _product(a: sp.csr_matrix, b: sp.csr_matrix) -> sp.csr_matrix:
    """``a @ b`` on the threads NGSolve runs, one block of ``a``'s rows each.

    Serial where ``a`` has fewer than `_PRODUCT_BLOCK` entries per thread.
    """
    return _parallel_product(
        a, b, min(max(1, ngs.GetNumThreads()), a.nnz // _PRODUCT_BLOCK)
    )


def _parallel_product(
    a: sp.csr_matrix, b: sp.csr_matrix, workers: int
) -> sp.csr_matrix:
    r"""``a @ b`` with ``a``'s rows in ``workers`` contiguous blocks of equal entries.

    Each block is one SciPy product, which releases the GIL, on a thread.
    Every output row is computed by the same operations as in the whole
    product (rows are independent), so the stacked result has the same
    ``indptr``, ``indices`` and ``data``, in the same order, as ``a @ b``.
    """
    a, b = sp.csr_matrix(a), sp.csr_matrix(b)
    if workers <= 1 or a.shape[0] < 2:
        return sp.csr_matrix(a @ b)
    targets = (a.nnz * np.arange(1, workers)) // workers
    cuts = np.searchsorted(a.indptr, targets)
    bounds = np.unique(np.concatenate([[0], cuts, [a.shape[0]]]))

    def block(lo: int, hi: int) -> sp.csr_matrix:
        # a view of rows lo:hi: the data and indices are slices, not copies
        s, e = int(a.indptr[lo]), int(a.indptr[hi])
        view = sp.csr_matrix(
            (a.data[s:e], a.indices[s:e], a.indptr[lo : hi + 1] - s),
            shape=(hi - lo, a.shape[1]),
        )
        return sp.csr_matrix(view @ b)

    with concurrent.futures.ThreadPoolExecutor(len(bounds) - 1) as pool:
        parts: list[Any] = list(
            pool.map(lambda r: block(*r), itertools.pairwise(bounds))
        )
    nnz = sum(p.nnz for p in parts)
    indptr = np.zeros(a.shape[0] + 1, np.int64)
    data = np.empty(nnz, np.result_type(*(p.data.dtype for p in parts)))
    indices = np.empty(nnz, np.result_type(*(p.indices.dtype for p in parts)))
    row = at = 0
    # each part is dropped once copied, so the output is not held twice
    for k in range(len(parts)):
        part, parts[k] = parts[k], None
        rows = part.shape[0]
        indptr[row + 1 : row + rows + 1] = part.indptr[1:].astype(np.int64) + at
        data[at : at + part.nnz] = part.data
        indices[at : at + part.nnz] = part.indices
        row += rows
        at += part.nnz
    return sp.csr_matrix((data, indices, indptr), shape=(a.shape[0], b.shape[1]))


def _active_dofs(space: Any, base: Any) -> np.ndarray:
    """The base-space DOF of each DOF of the compressed ``space`` (increasing)."""
    if space.ndof == base.ndof:
        return np.arange(space.ndof)
    tags = ngs.BaseVector(space.ndof, False)
    tags.FV().NumPy()[:] = np.arange(1, space.ndof + 1)
    out = ngs.BaseVector(base.ndof, False)
    out.data = space.Embedding() * tags
    tag = np.rint(out.FV().NumPy()).astype(np.int64)
    active = np.empty(space.ndof, np.int64)
    active[tag[tag > 0] - 1] = np.flatnonzero(tag > 0)
    return active


def _to_scipy(matrix: Any) -> sp.csr_matrix:
    """``matrix`` (an NGSolve or SciPy sparse matrix) as SciPy CSR."""
    if sp.issparse(matrix):
        return sp.csr_matrix(matrix)
    data, cols, rowptr = matrix.CSR()
    return sp.csr_matrix(
        (np.array(data), np.array(cols), np.array(rowptr)),
        shape=(matrix.height, matrix.width),
    )


@dataclasses.dataclass(frozen=True)
class GaugeChoice:
    """Whether a driven solve runs through the tree-cotree gauge (`resolve_gauge`).

    Resolved once by the driven rule, which hands it to the low-frequency
    check, the system operator, its frequency workers and mesh refinement's
    deferred check. Plain data, so it pickles to a worker.

    Attributes:
        on: Whether the solve is gauged.
        reason: Why it is not, in a few words (``None`` when gauged), for
            the ``gfem.solver`` log.
        clause: The sentence `gfem.LowFrequencyWarning` adds on why the
            solve is ungauged and, where one exists, what would gauge it;
            ``None`` when it adds none.
    """

    on: bool
    reason: str | None = None
    clause: str | None = None


#: Unit round-off scale :math:`u` of a curl-curl matrix against the
#: :math:`(k_0 h)^2` mass term: the ungauged S has an error of at most
#: :math:`u/(k_0 h_{\min})^2` (the low-frequency warning's formula).
_ROUND_OFF = 1e-16


def _gauge_cutoff(tolerance: float) -> float:
    r"""The :math:`k_0 h_{\min}` below which ``gauge="auto"`` gauges a solve in scope.

    The ungauged S error :math:`u/(k_0 h_{\min})^2` (:math:`u` =
    ``_ROUND_OFF``) stays within :math:`\tau` = ``tolerance`` from
    :math:`k_0 h_{\min} = \sqrt{u/\tau}` up: :math:`10^{-5}` at
    :math:`\tau = 10^{-6}` and :math:`10^{-3}` at :math:`\tau = 10^{-10}`.
    Above it the solve's digits pass the tolerance without the gauge's extra
    assembly and solve.
    """
    return math.sqrt(_ROUND_OFF / tolerance)


#: What a ``"tree_cotree"`` refusal suggests besides the fix.
_OR_AUTO = "or gauge='auto' to solve ungauged"


def resolve_gauge(
    gauge: str,
    *,
    linear_solver: str,
    kind: str,
    device: str,
    auto_reason: str | None = None,
    distributed: bool = False,
    periodic: bool = False,
    bloch: bool = False,
    floquet: bool = False,
    k0h_low: float | None = None,
    tolerance: float = 1e-6,
) -> GaugeChoice:
    r"""Resolve ``SolverOptions.gauge`` for one driven solve.

    The gauge applies to a solve whose linear solver resolved to
    ``"direct"`` on the CPU in one process, for a model with no periodic
    pair, Bloch wave vector or Floquet port. ``"auto"`` gauges such a solve
    where :math:`k_0 h_{\min}` at its lowest frequency is below
    the cutoff of ``tolerance`` (or unknown; `_gauge_cutoff`) and runs every
    other one ungauged;
    ``"tree_cotree"`` gauges at every frequency and raises for every solve out
    of scope; ``"none"`` runs ungauged.

    Args:
        gauge: ``SolverOptions.gauge``.
        linear_solver: ``SolverOptions.linear_solver``, as written.
        kind: The linear solver it resolved to (never ``"auto"``).
        device: ``SolverOptions.device``.
        auto_reason: Why ``linear_solver="auto"`` chose ``kind``, with its
            numbers (`gfem._linalg.auto_linear_solver`), or ``None``.
        distributed: Whether the solve runs across MPI ranks.
        periodic: Whether the model has a `gfem.Periodic` pair.
        bloch: Whether the problem has a Bloch wave vector.
        floquet: Whether the model has a `gfem.FloquetPort`.
        k0h_low: :math:`k_0 h_{\min}` at the solve's lowest frequency, or
            ``None`` where it is unknown (a frequency traced by JAX, whose
            in-scope ``"auto"`` the driven rule resolves again from the
            concrete frequencies); only ``"auto"`` reads it.
        tolerance: ``SolverOptions.gauge_tolerance``, the S error ``"auto"``
            accepts from the ungauged solve; only ``"auto"`` reads it.

    Raises:
        gfem.DistributedUnsupportedError: ``"tree_cotree"`` across ranks.
        ValueError: ``"tree_cotree"`` for any other solve out of scope.

        A refusal's message gives every reason the solve is out of scope.
    """
    reasons = _out_of_scope(
        linear_solver,
        kind,
        device,
        distributed=distributed,
        periodic=periodic,
        bloch=bloch,
        floquet=floquet,
    )
    if gauge == "tree_cotree" and reasons:
        _refuse([why for why, _ in reasons], linear_solver, kind, auto_reason)
    out = reasons[0] if reasons else None
    if gauge == "none":
        if out is None:
            return GaugeChoice(
                on=False,
                reason="gauge='none'",
                clause="The solve is ungauged (gauge='none'): gauge='auto' keeps "
                "these digits.",
            )
        return GaugeChoice(on=False, reason="gauge='none'")
    if out is None:
        cutoff = _gauge_cutoff(tolerance)
        if gauge == "auto" and k0h_low is not None and k0h_low >= cutoff:
            text = f"{cutoff:.2g}"
            return GaugeChoice(
                on=False,
                reason=f"k0*h_min = {k0h_low:.2g} >= {text} at the lowest frequency",
                clause=f"The solve is ungauged (k0*h_min = {k0h_low:.2g} at its "
                f"lowest frequency, at or above gauge='auto''s cutoff of "
                f"{text}): gauge='tree_cotree' keeps these digits.",
            )
        return GaugeChoice(on=True)
    reason, remedy = out
    if remedy is None:
        clause = f"This solve cannot be gauged ({reason})."
    else:
        clause = f"The solve is ungauged ({reason}): {remedy} keeps these digits."
    return GaugeChoice(on=False, reason=reason, clause=clause)


def _out_of_scope(
    linear_solver: str,
    kind: str,
    device: str,
    *,
    distributed: bool,
    periodic: bool,
    bloch: bool,
    floquet: bool,
) -> list[tuple[str, str | None]]:
    """Why the gauge does not apply, each with what would apply it, or ``[]``.

    Every reason that holds, in order: ranks, device, linear solver, then
    the model's most specific one only (Floquet ports and wave vectors come
    with a periodic pair).
    """
    solver: tuple[str, str | None] | None = None
    if kind in KRYLOV_KINDS:
        chose = f"'auto' chose {kind!r}" if linear_solver == "auto" else repr(kind)
        solver = f"linear_solver={chose}", "linear_solver='direct'"
    elif kind != "direct":
        solver = f"linear_solver={kind!r}", None
    model = next(
        (
            why
            for holds, why in (
                (floquet, "Floquet ports"),
                (bloch, "a Bloch wave vector"),
                (periodic, "a periodic pair"),
            )
            if holds
        ),
        None,
    )
    reasons: list[tuple[str, str | None]] = []
    if distributed:
        reasons.append(("MPI ranks", None))
    if device != "cpu":
        reasons.append((f"device={device!r}", None))
    if solver is not None:
        reasons.append(solver)
    if model is not None:
        reasons.append((model, None))
    return reasons


def _refuse(
    reasons: list[str], linear_solver: str, kind: str, auto_reason: str | None
) -> None:
    """Raise for ``gauge="tree_cotree"`` on a solve out of the gauge's scope.

    The message gives every reason, each with its remedy; ranks among them
    raise `gfem.DistributedUnsupportedError`, else `ValueError`.
    """
    texts = [_refusal(why, linear_solver, kind, auto_reason) for why in reasons]
    if len(texts) == 1:
        message = texts[0]
    else:
        listed = "\n".join(f"- {text}" for text in texts)
        message = (
            f"gauge='tree_cotree' cannot gauge this solve, for {len(texts)} "
            f"reasons:\n{listed}"
        )
    if "MPI ranks" in reasons:
        raise DistributedUnsupportedError("tree-cotree gauge", message)
    raise ValueError(message)


def _refusal(
    reason: str, linear_solver: str, kind: str, auto_reason: str | None
) -> str:
    """One reason's refusal text, with its remedy."""
    if reason == "MPI ranks":
        return (
            "gauge='tree_cotree' runs on one process, and this solve runs across "
            f"MPI ranks. Solve on one process, {_OR_AUTO} across ranks."
        )
    if reason.startswith("device="):
        return (
            f"gauge='tree_cotree' runs on the CPU, not {reason} (cuDSS solves "
            f"ungauged). Use device='cpu', {_OR_AUTO} on the GPU."
        )
    if reason.startswith("linear_solver="):
        if linear_solver == "auto" and kind in KRYLOV_KINDS:
            numbers = "" if auto_reason is None else f" ({auto_reason})"
            return (
                "gauge='tree_cotree' needs the direct solver, but "
                f"linear_solver='auto' chose {kind!r}{numbers}. Set "
                "linear_solver='direct' to lift that memory guard, "
                f"{_OR_AUTO}."
            )
        return (
            f"gauge='tree_cotree' needs linear_solver='direct', not {kind!r}. Use "
            f"linear_solver='direct', {_OR_AUTO}."
        )
    return (
        f"gauge='tree_cotree' does not take {reason} in this version of gfem. "
        "Use gauge='auto' to solve ungauged."
    )
