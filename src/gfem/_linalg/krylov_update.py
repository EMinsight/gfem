r"""A Krylov handle of ``A + U C Vᵀ``, the update inside the operator.

`KrylovUpdate` wraps a `gfem._linalg.krylov_handle.KrylovHandle`
of ``A`` (``bddc_gmres``, ``pmg_gmres``) into a handle of ``A + U C Vᵀ`` like
`gfem._linalg.lowrank.LowRankUpdate`, but solves by GMRES on the sum
``A + U C Vᵀ`` with the preconditioner of ``A``: the matvec adds
``U (C (Vᵀ x))``, never assembled. Woodbury needs ``Z = A⁻¹ U``, ``p`` extra
Krylov columns per handle, which for a wave port's rank two per port is most of
a sweep's columns; here only the columns of ``B`` are solved.

With :math:`P` the preconditioner,
:math:`P (A + U C V^\mathsf{T}) = P A + P U C V^\mathsf{T}` and the second term
has rank at most :math:`p`: in exact arithmetic the minimal polynomial of the
preconditioned operator has a degree at most :math:`p` above that of
:math:`P A`, so the update costs at most :math:`p` more iterations per column.

The update acts on the free DOFs (``U`` and ``V`` vanish on the fixed ones), where
the preconditioner is projected, so the preconditioner is that of ``A`` unchanged.
The base keeps all its reuse rules (preconditioner reuse across a sweep, the
iteration caps, the rebuilds): a solve runs them on the summed matrix.

Under ranks ``U`` and ``V`` are load columns (`gfem._linalg.layout`): the
matvec cumulates ``x``, pairs it with ``V`` by one rank sum, and adds ``U``'s
local rows to the distributed product, so ranks run the iteration of one
process. `KrylovHandle.takes_update` says which bases qualify.
"""

from __future__ import annotations

import ngsolve as ngs
import numpy as np

from gfem._linalg.krylov_handle import KrylovHandle

__all__ = ["KrylovUpdate", "LowRank"]


class LowRank(ngs.BaseMatrix):
    r"""The matrix :math:`U C V^\mathsf{T}` as an NGSolve operator, never assembled.

    The product pairs ``V`` with the vector unconjugated, as a matrix product
    of the transpose does.
    """

    def __init__(
        self, left: np.ndarray, coefficients: np.ndarray, right: np.ndarray, *, layout
    ) -> None:
        super().__init__()
        self._left = np.asarray(left)
        self._coefficients = np.asarray(coefficients)
        self._right = np.asarray(right)
        self._layout = layout
        self._complex = any(np.iscomplexobj(a) for a in (left, coefficients, right))
        # the template vectors come from the operator this is summed with
        self._like: ngs.BaseMatrix | None = None

    def bind(self, matrix: ngs.BaseMatrix) -> LowRank:
        """Take ``matrix``'s vectors as this one's (its row and column spaces)."""
        self._like = matrix
        return self

    def IsComplex(self) -> bool:  # noqa: N802 - NGSolve's name
        return self._complex

    def Height(self) -> int:  # noqa: N802
        return int(self._left.shape[0])

    def Width(self) -> int:  # noqa: N802
        return int(self._right.shape[0])

    def _bound(self) -> ngs.BaseMatrix:
        if self._like is None:
            raise RuntimeError("A low-rank matrix makes vectors once bound to one.")
        return self._like

    def CreateRowVector(self) -> ngs.BaseVector:  # noqa: N802  # ty: ignore[invalid-method-override]
        return self._bound().CreateRowVector()

    def CreateColVector(self) -> ngs.BaseVector:  # noqa: N802  # ty: ignore[invalid-method-override]
        return self._bound().CreateColVector()

    def _product(self, x: ngs.BaseVector) -> np.ndarray:
        """``U (C (Vᵀ x))``, this rank's rows of a load.

        Under ranks ``x`` is made a state first: ``Vᵀ x`` pairs a load with a
        state, one rank sum (`gfem._linalg.layout.DofLayout.pair`).
        """
        if self._layout.comm is not None:
            x.Cumulate()
        small = self._layout.pair(self._right, x.FV().NumPy())
        return self._left @ (self._coefficients @ small)

    def Mult(self, x: ngs.BaseVector, y: ngs.BaseVector) -> None:  # noqa: N802
        """``y = U C Vᵀ x``, a load."""
        y.FV().NumPy()[:] = self._product(x)
        self._layout.mark_load(y)

    def MultAdd(self, value, x: ngs.BaseVector, y: ngs.BaseVector) -> None:  # noqa: N802
        """``y += value U C Vᵀ x``, ``y`` made a load first."""
        if self._layout.comm is not None:
            # a no-op on the matrix product's load; a state keeps its owned values
            y.Distribute()
        y.FV().NumPy()[:] += value * self._product(x)


class KrylovUpdate:
    """A `gfem._linalg.Handle` of ``A + U C Vᵀ`` solved inside the Krylov operator.

    Attributes:
        kind: The base handle's backend.
        symmetry: The base handle's symmetry (the update is the caller's).
        ndof: The number of DOFs.
        layout: The base handle's.
        vectors: ``U``.
        coefficients: ``C``.
        right: ``V``; ``None`` for ``U``.
    """

    def __init__(
        self,
        handle: KrylovHandle,
        vectors: np.ndarray,
        coefficients,
        *,
        right: np.ndarray | None = None,
        borrow: bool = False,
    ) -> None:
        """Wrap ``handle`` (of ``A``) with the update ``U C Vᵀ``.

        ``right`` is ``V`` (``None``: ``U``). ``borrow`` leaves ``handle`` to
        its owner: `free` does not free it.

        Raises:
            ValueError: The shapes disagree, or the handle is not
                `KrylovHandle.takes_update`.
        """
        vectors = np.asarray(vectors)
        coefficients = np.asarray(coefficients)
        p = vectors.shape[1]
        if vectors.shape[0] != handle.ndof or coefficients.shape != (p, p):
            raise ValueError(
                f"Expected U of shape ({handle.ndof}, p) and C of shape (p, p), "
                f"got {vectors.shape} and {coefficients.shape}."
            )
        if right is not None:
            right = np.asarray(right)
            if right.shape != vectors.shape:
                raise ValueError(
                    f"Expected V of the shape of U {vectors.shape}, got {right.shape}."
                )
        if not handle.takes_update:
            raise ValueError(
                "Only a complex GMRES handle takes an update inside its operator."
            )
        self.kind = handle.kind
        self.symmetry = handle.symmetry
        self.ndof = handle.ndof
        self.layout = handle.layout
        self.vectors = vectors
        self.coefficients = coefficients
        self.right = right
        self._base: KrylovHandle | None = handle
        self._owner = not borrow

    @property
    def base(self) -> KrylovHandle | None:
        """The handle of ``A`` this wraps, ``None`` once freed."""
        return self._base

    @property
    def nbytes(self) -> int:
        """Host memory of the base handle, ``U`` and ``V``."""
        if self._base is None:
            return 0
        right = 0 if self.right is None else self.right.nbytes
        return int(self._base.nbytes) + self.vectors.nbytes + right

    def shared(self) -> dict[int, int]:
        """The base handle's shared objects' bytes, by identity (not in ``nbytes``)."""
        shared = getattr(self._base, "shared", None)
        return {} if shared is None else shared()

    def _factors(self, transpose: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(U, V, C)`` of the solve's direction, transposed ``(V, U, Cᵀ)``."""
        U = self.vectors
        V = U if self.right is None else self.right
        if transpose:
            return V, U, self.coefficients.T
        return U, V, self.coefficients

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
        x0: np.ndarray | None = None,
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        """Solve ``(A + U C Vᵀ) X = B`` (``transpose``: ``(Aᵀ + V Cᵀ Uᵀ) X = B``).

        As `gfem._linalg.Handle.solve_counted`: the base's Krylov solve (its
        initial guess, tolerance, reuse and caps) on the summed matrix; the
        counts are those of the columns of ``B``.
        """
        base = self._base
        if base is None:
            raise RuntimeError("This solver handle was freed.")
        U, V, C = self._factors(transpose)
        with base.updated(LowRank(U, C, V, layout=self.layout)):
            return base.solve_counted(
                B, transpose=transpose, tolerance=tolerance, x0=x0
            )

    def apply(self, X: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        """``(A + U C Vᵀ) X`` with the base handle's full matrix.

        ``transpose``: ``(Aᵀ + V Cᵀ Uᵀ) X``.
        """
        if self._base is None:
            raise RuntimeError("This solver handle was freed.")
        X = np.asarray(X)
        U, V, C = self._factors(transpose)
        return self._base.apply(X, transpose=transpose) + U @ (
            C @ self.layout.pair(V, X)
        )

    def free(self) -> None:
        """Release the base handle unless borrowed."""
        if self._base is not None and self._owner:
            self._base.free()
        self._base = None
