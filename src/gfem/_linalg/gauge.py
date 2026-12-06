r"""The gauged piece sum and the handle that solves through it.

Two adapters on existing protocols carry a driven solve through the
tree-cotree gauge :math:`x = T y` (`gfem._engine.gauge.GaugeBasis`):

- `GaugedPieces` is a `gfem._linalg.pieces.Pieces` whose matrices are the
  gauged piece sum on the gauge space :math:`Y`. It forms each gauged piece
  :math:`\hat A_k = T^\mathsf{T} A_k T` once from the assembled pieces (it
  keeps those for the refinement step), and at each set of weights writes

  .. math::

      D \Big( \sum_k \theta_k \hat A_k \Big) D, \qquad
      D = \operatorname{diag}(d), \quad
      d_i = \Big| \sum_k \theta_k (\hat A_k)_{ii} \Big|^{-1/2}

  (:math:`d_i = 1` where that diagonal is zero) into a matrix of the gauge
  template. A direct handle prepared on it refactorizes in place, pooled and
  reused as any other.
- `GaugedHandle` is a `gfem._linalg.Handle` in the driven space's
  coordinates over a base handle of that matrix:
  :math:`\hat B = d \circ T^\mathsf{T} B`, :math:`X = T (d \circ \hat Y)`.
  Since :math:`T` is square and nonsingular from the free DOFs of :math:`Y`
  to those of :math:`V`, :math:`T \hat A^{-1} T^\mathsf{T} = A^{-1}` on the
  free DOFs: callers (Woodbury updates, adjoint solves) see the ungauged
  operator's inverse.

Only one process, and only complex symmetric operators (the gauge's scope):
`gfem._engine.system_operator.SystemOperator` is the only place that builds
them.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import ngsolve as ngs
import numpy as np

from gfem._engine.gauge import CURL_KINDS
from gfem._linalg.base import csr_bytes, host_bytes
from gfem._linalg.pieces import (
    AssembledPieces,
    Pieces,
    _scatter_compiled,
    _scatter_numpy,
)

if TYPE_CHECKING:
    import scipy.sparse as sp

    from gfem._engine.gauge import GaugeBasis
    from gfem._linalg import Handle, Symmetry
    from gfem._linalg.layout import DofLayout

__all__ = ["GaugedHandle", "GaugedPieces"]


class GaugedPieces:
    r"""The gauged piece sum: `Pieces` on the gauge space :math:`Y`.

    Wraps the driven space's pieces :math:`A_k` (an `AssembledPieces`). At
    first use it forms each gauged piece
    :math:`\hat A_k = T^\mathsf{T} A_k T` (`GaugeBasis.transform`), keeps
    its values, their positions in the gauge template and its diagonal. It
    keeps the wrapped pieces: `residual` forms the driven residual of a
    gauged solve from them. `free` drops both; the next use assembles and
    transforms again (kept fixed parts stay in their store).

    The pattern is the gauge template itself, for every build: a handle
    prepared on one design sums the next one's values in place.
    """

    def __init__(self, pieces: Pieces, basis: GaugeBasis, kinds: Sequence[str]) -> None:
        """Wrap ``pieces`` (on the driven space) under the gauge ``basis``.

        ``kinds`` holds each piece's kind (`gfem._engine.terms.Piece.kind`):
        a curl piece is formed on the cotree block only.
        """
        self._inner = pieces
        self._basis = basis
        self._kinds = tuple(kinds)
        # (values, positions in the template) per piece, and the diagonals
        self._parts: list[tuple[np.ndarray, np.ndarray]] = []
        self._diagonals: np.ndarray | None = None
        self._generation: object | None = None
        # the gauged pattern's row of each template value (Y-free numbering)
        self._rows: np.ndarray | None = None
        #: Serializes the first use (formed once) and `free`.
        self._lock = threading.Lock()

    @property
    def basis(self) -> GaugeBasis:
        """The gauge basis :math:`T`."""
        return self._basis

    @property
    def pattern(self) -> ngs.BaseMatrix:
        """The gauge template: every sum is a matrix of its pattern.

        Never written into: `matrix` gives a new one.
        """
        return self._basis.template

    @property
    def generation(self) -> object:
        """Who holds these values: a new object at each build (after `free`)."""
        with self._lock:
            self._build()
            return self._generation

    def scaling(self, weights: Sequence[complex]) -> np.ndarray:
        r"""The symmetric diagonal scaling :math:`d` at ``weights``, Y-free numbering.

        .. math::

            d_i = \Big| \sum_k \theta_k (\hat A_k)_{ii} \Big|^{-1/2},

        and 1 where that diagonal is zero. A pure function of the weights:
        `sum_into` and `GaugedHandle` read the same one.
        """
        with self._lock:
            self._build()
            diagonals = self._diagonals
        assert diagonals is not None  # noqa: S101 - built above
        theta = np.asarray([complex(w) for w in weights])
        if len(theta) != len(self._kinds):
            raise ValueError(f"{len(self._kinds)} weights, got {len(theta)}.")
        size = np.abs(theta @ diagonals)
        return np.where(size > 0, 1.0 / np.sqrt(np.where(size > 0, size, 1.0)), 1.0)

    def stop_norm(self, weights: Sequence[complex]) -> tuple[sp.csr_matrix, np.ndarray]:
        r"""The gauge basis :math:`T` and the scaling :math:`d` at ``weights``.

        A solution :math:`\hat y` of the scaled sum stands for the field
        :math:`T (d \circ \hat y)` (Y-free numbering): a direct handle's
        reused-factor GMRES stops on that field's norm.
        """
        return self._basis.T, self.scaling(weights)

    def matrix(self, weights: Sequence[complex]) -> ngs.BaseMatrix:
        r"""A new matrix of `pattern` holding :math:`D (\sum_k \theta_k \hat A_k) D`."""
        matrix = self._basis.template.CreateMatrix()
        self.sum_into(weights, matrix)
        return matrix

    def sum_into(self, weights: Sequence[complex], matrix: ngs.BaseMatrix) -> None:
        r"""Overwrite ``matrix`` (of `pattern`) with the scaled gauged sum.

        That is :math:`D (\sum_k \theta_k \hat A_k) D`, with :math:`D` from
        `scaling`.
        """
        d = self.scaling(weights)
        with self._lock:
            self._build()
            parts, rows = self._parts, self._rows
        assert rows is not None  # noqa: S101 - built above
        out = matrix.AsVector().FV().NumPy()
        if out.shape[0] != self._basis.pattern.nnz:
            # The compiled scatter writes without bounds checks.
            msg = (
                f"sum_into needs a matrix of the gauge pattern "
                f"({self._basis.pattern.nnz} values), got {out.shape[0]}"
            )
            raise ValueError(msg)
        out[:] = 0
        scattered = [
            (complex(w), values, at)
            for w, (values, at) in zip(weights, parts, strict=True)
        ]
        if not _scatter_compiled(out, scattered):
            _scatter_numpy(out, scattered)
        out *= d[rows]
        out *= d[self._basis.pattern.indices]

    @property
    def nbytes(self) -> int:
        """Host memory of the gauged values, positions and diagonals, in bytes.

        The template is in `shared`.
        """
        with self._lock:
            parts, diagonals, rows = self._parts, self._diagonals, self._rows
        held = sum(int(values.nbytes) for values, _ in parts)
        held += sum(int(at.nbytes) for at in {id(at): at for _, at in parts}.values())
        held += 0 if diagonals is None else int(diagonals.nbytes)
        held += 0 if rows is None else int(rows.nbytes)
        return held + int(self._inner.nbytes)

    def shared(self) -> dict[int, int]:
        """The gauge template's bytes and the kept pieces' shared ones, by identity.

        Handles and the pool hold the template too.
        """
        template = self._basis.template
        return {**self._inner.shared(), id(template): host_bytes(template)}

    def residual(
        self,
        weights: Sequence[complex],
        B: np.ndarray,
        X: np.ndarray,
        y: np.ndarray,
    ) -> np.ndarray:
        r"""The residual of a gauged solve, its non-curl pieces formed in :math:`V`.

        .. math::

            r = T^\mathsf{T} \Big( B - \sum_{k \notin \mathrm{curl}}
                \theta_k A_k X \Big)
                - E_c^\mathsf{T} \sum_{k \in \mathrm{curl}} \theta_k A_k E_c y_c

        with :math:`A_k` the driven pieces, ``X`` the field :math:`T y` the
        solve returned and :math:`E_c y_c` the field of the cotree part of
        ``y`` alone. The curl term is :math:`\hat A_k y` itself (a curl
        piece's gauged form is its cotree block, copied), so its gradient
        rows are exact zeros: the residual is the gauged operator's, which
        keeps its symmetry and its accuracy below the low-frequency floor.
        Only the other products, those that meet a good conductor's sheet
        where the gauged unknowns cancel, are formed in :math:`V`. Row
        :math:`i` is Y-free DOF :math:`i`.

        Args:
            weights: The pieces' weights :math:`\theta_k`.
            B: The loads, ``(ndof, k)`` on the driven space (fixed rows unread).
            X: The solved field, ``(ndof, k)``.
            y: The gauge coordinates of ``X``, ``(n_y_free, k)``, unscaled,
                Y-free numbering.

        Returns:
            ``(n_y_free, k)``, Y-free numbering.
        """
        basis = self._basis
        weights = [complex(w) for w in weights]
        if len(weights) != len(self._kinds):
            raise ValueError(f"{len(self._kinds)} weights, got {len(weights)}.")
        inner = self._inner
        if not isinstance(inner, AssembledPieces):
            raise TypeError("The residual needs assembled pieces.")
        is_curl = [kind in CURL_KINDS for kind in self._kinds]
        curl_weights = [w if c else 0 for w, c in zip(weights, is_curl, strict=True)]
        other_weights = [0 if c else w for w, c in zip(weights, is_curl, strict=True)]
        # the curl pieces on the cotree field alone, read on the cotree rows
        # only: a curl term on the gradient rows would be the curl piece's
        # kernel defect, one-sided, which breaks the symmetry (and below the
        # floor the gradient block it lands on is k0^2 small); the others on X
        Z = np.zeros(X.shape, complex)
        Z[basis.v_dofs[basis.cotree_rows]] = y[: basis.cotree]
        r = basis.TT @ (B[basis.v_dofs] - inner.apply(other_weights, X)[basis.v_dofs])
        curl = inner.apply(curl_weights, Z)[basis.v_dofs[basis.cotree_rows]]
        r[: basis.cotree] -= curl
        return r

    def free(self) -> None:
        """Drop the gauged values and the wrapped pieces."""
        with self._lock:
            self._parts = []
            self._diagonals = None
            self._rows = None
            self._generation = None
            self._inner.free()

    def _build(self) -> None:
        """Form each gauged piece once; under the lock."""
        if self._generation is not None:
            return
        basis, n = self._basis, len(self._kinds)
        parts: list[tuple[np.ndarray, np.ndarray]] = []
        diagonals = np.zeros((n, basis.T.shape[1]), complex)
        # Each piece on its own entries: the product below drops exact zeros and
        # adds the terms of an output entry in the order of A's stored row
        # entries, and an explicit zero adds a signed zero to a partial sum,
        # which changes no nonzero one. A product kind's gauged piece therefore
        # keeps the same values and pattern. A curl kind has no product: its hat
        # loses only explicit zeros, which add nothing to the sum, so the final
        # summed values are unchanged.
        own = getattr(self._inner, "piece", None)
        seen: list[tuple[sp.csr_matrix, np.ndarray]] = []
        for k, kind in enumerate(self._kinds):
            if own is not None:
                piece = own(k)
            else:
                unit = np.zeros(n, complex)
                unit[k] = 1.0
                piece = self._inner.matrix(tuple(unit))
            if piece is None:  # pragma: no cover - one space, one full pattern
                raise RuntimeError("The driven pieces have no common pattern.")
            hat = basis.transform(piece, kind)
            del piece
            # the pieces on one pattern (the volume pieces) share one positions array
            at = None
            for earlier, other in seen:
                if (
                    earlier.nnz == hat.nnz
                    and np.array_equal(earlier.indptr, hat.indptr)
                    and np.array_equal(earlier.indices, hat.indices)
                ):
                    at = other
                    break
            if at is None:
                at = basis.positions(hat)
                seen.append((hat, at))
            parts.append((np.asarray(hat.data, complex), at))
            diagonals[k] = hat.diagonal()
        indptr = basis.pattern.indptr
        self._rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
        self._parts, self._diagonals = parts, diagonals
        self._generation = object()


class GaugedHandle:
    r"""A handle in the driven space's coordinates over a gauged base handle.

    ``base`` solves :math:`D \hat A D \hat Z = \hat B` on the gauge space
    :math:`Y`; this handle solves :math:`A X = B` on the free DOFs of
    :math:`V`: :math:`\hat B = d \circ T^\mathsf{T} B` (fixed rows of
    :math:`B` unread), :math:`X = T (d \circ \hat Z)` (zero on the fixed
    DOFs). It never refactorizes: its owner refactorizes ``base`` and wraps
    it again with the new scaling.

    Attributes:
        kind: The base handle's backend.
        symmetry: The base handle's symmetry.
        ndof: The driven space's DOFs.
        layout: The base handle's layout (one process).
    """

    def __init__(
        self,
        base: Handle,
        basis: GaugeBasis,
        scaling: np.ndarray,
        *,
        ndof: int,
        residual: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None,
        borrow: bool = False,
    ) -> None:
        """Wrap ``base`` (of the gauged piece sum scaled by ``scaling``).

        ``ndof``: the driven space's DOFs. ``residual`` is
        ``(B, X, y) -> r_Y`` (`GaugedPieces.residual` at the weights) for the
        refinement step of a direct solve, ``None`` for no step. ``borrow``
        leaves ``base`` to its owner: `free` does not free it.
        """
        self.kind: str = base.kind
        self.symmetry: Symmetry = base.symmetry
        self.ndof = int(ndof)
        self.layout: DofLayout = base.layout
        self._base: Handle | None = base
        self._basis = basis
        self._scaling = np.asarray(scaling)
        self._residual = residual
        self._owner = not borrow

    @property
    def base(self) -> Handle | None:
        """The gauged base handle this wraps, ``None`` once freed."""
        return self._base

    @property
    def last_action(self) -> str | None:
        """The base handle's last action (`gfem._linalg.report.solve_step`)."""
        return getattr(self._base, "last_action", None)

    @property
    def last_reason(self) -> str | None:
        """The base handle's last reason."""
        return getattr(self._base, "last_reason", None)

    @property
    def last_details(self) -> dict[str, float] | None:
        """The base handle's last reason's numbers."""
        return getattr(self._base, "last_details", None)

    @property
    def nbytes(self) -> int:
        """The base handle's host memory (the basis is in `shared`)."""
        return 0 if self._base is None else int(self._base.nbytes)

    def shared(self) -> dict[int, int]:
        """The base handle's shared objects and the gauge basis, by identity."""
        shared = getattr(self._base, "shared", None)
        held = {} if shared is None else dict(shared())
        for matrix in (self._basis.T, self._basis.TT):
            held[id(matrix)] = csr_bytes(matrix)
        return held

    def solve(
        self,
        B: np.ndarray,
        *,
        transpose: bool = False,
        tolerance: float | None = None,
        x0: np.ndarray | None = None,
    ) -> np.ndarray:
        """``X`` alone: ``solve_counted(B, ...)[0]``."""
        return self.solve_counted(B, transpose=transpose, tolerance=tolerance, x0=x0)[0]

    def solve_counted(
        self,
        B: np.ndarray,
        *,
        transpose: bool = False,
        tolerance: float | None = None,
        x0: np.ndarray | None = None,  # noqa: ARG002
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        r"""Solve :math:`A X = B` through the gauged base.

        As `gfem._linalg.Handle.solve_counted`. ``transpose`` and
        ``tolerance`` go to the base solves; ``x0`` is dropped (a direct base
        ignores it).

        After a direct base solve (no iteration counts), and for the columns
        a reused-factor step solved direct after its cap (count 0), one
        refinement step follows with the same factorization:

        .. math::

            \Delta y = d \circ M (d \circ r), \quad
            X \leftarrow X + T \Delta y,

        :math:`r` the gauged residual whose non-curl products are formed in
        the driven space (`GaugedPieces.residual`). On a good conductor's
        sheet the tangential field is a small difference of large gauge
        potentials, so the gauged solve's rounding reaches S amplified; the
        residual formed in :math:`V` sees that error and the step removes it.
        A column solved by reused-factor GMRES stops at a fraction of the
        tolerance, orders above that error: it is not refined, a second GMRES
        would double its cost. The counts returned are the first solve's.
        """
        base = self._base
        if base is None:
            raise RuntimeError("This solver handle was freed.")
        B = np.asarray(B)
        if B.shape[0] != self.ndof or B.ndim not in (1, 2):
            raise ValueError(
                f"Expected an array of shape ({self.ndof},) or ({self.ndof}, k), "
                f"got {B.shape}."
            )
        flat = B.ndim == 1
        columns = B[:, None] if flat else B
        basis, d = self._basis, self._scaling[:, None]
        loads = np.zeros((basis.ndof_y, columns.shape[1]), complex)
        loads[basis.y_dofs] = d * (basis.TT @ columns[basis.v_dofs])
        out, its = base.solve_counted(loads, transpose=transpose, tolerance=tolerance)
        y = d * out[basis.y_dofs]
        X = np.zeros((self.ndof, columns.shape[1]), complex)
        X[basis.v_dofs] = basis.T @ y
        if self._residual is not None:
            # a direct solve (no counts) steps every column; a reused-factor
            # one steps the columns it solved direct after the cap (count 0)
            if its == ():
                stepped = np.arange(columns.shape[1])
            else:
                stepped = np.flatnonzero(np.asarray(its) == 0)
            if stepped.size:
                Xs, ys = X[:, stepped], y[:, stepped]
                r = self._residual(columns[:, stepped], Xs, ys)
                loads = np.zeros((basis.ndof_y, stepped.size), complex)
                loads[basis.y_dofs] = d * r
                out, _ = base.solve_counted(
                    loads, transpose=transpose, tolerance=tolerance
                )
                X[np.ix_(basis.v_dofs, stepped)] += basis.T @ (d * out[basis.y_dofs])
        return (X[:, 0] if flat else X), its

    def apply(self, X: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        """Not available: no driven caller applies a gauged system handle.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("A gauged handle has no product.")

    def free(self) -> None:
        """Release the base handle unless borrowed."""
        if self._base is not None and self._owner:
            self._base.free()
        self._base = None
