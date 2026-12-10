r"""Sparse direct factors and ARPACK shift-invert for small indefinite eigenproblems.

The internal backend of the 2D port mode problem. Its shifted operator
``A - sigma B`` is indefinite (and complex symmetric with losses), which
NGSolve's ``sparsecholesky`` cannot factor (it has no pivoting and returns
NaN), so a pivoting factorization on the host does it. Port cross-sections
are 1e4-1e5 unknowns, so this needs neither the solver-handle registry nor
a GPU.

`factor_sparse` picks the backend. With the ``rslab`` extra installed
(`gfem._linalg.rslab.rslab_available`), rslab factors:
:math:`\mathrm{LDL}^T` when the matrix is symmetric to round-off
(`symmetrized`), LU otherwise. Without it, SciPy SuperLU with partial
pivoting factors. rslab runs on NGSolve's thread count, as gfem's ``direct``
backend does, so a solve is reproducible at a fixed count; the two backends
agree to round-off times the conditioning, not bitwise.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

#: ARPACK's default relative tolerance on the shifted eigenvalues: two port
#: mode solves agree to about this, not to rounding.
EIGS_TOLERANCE = 1e-10


#: The relative asymmetry :math:`c\,u` that `symmetrized` still calls round-off,
#: with :math:`u = 2^{-53}` the unit round-off and :math:`c = 8`. Assembling a
#: symmetric form rounds each mirrored pair of entries independently: the
#: element contributions of :math:`a_{ij}` and :math:`a_{ji}` are summed in
#: different orders, and the pencil's :math:`a - \sigma b` rounds the two sums,
#: the product :math:`\sigma b` and the difference once more, each within
#: :math:`u` of the entry. A mirrored pair then differs by a few :math:`u`
#: of the entry, at most 4 roundings on each side, hence :math:`c = 8`; a
#: real asymmetry (a nonreciprocal operator) is orders of magnitude
#: larger.
SYMMETRY_ROUNDOFF = 8 * 2.0**-53


def symmetrized(matrix: sp.spmatrix | sp.sparray) -> sp.csr_array | None:
    r"""The symmetric part of ``matrix`` if it is symmetric to round-off, else ``None``.

    :math:`K` counts as symmetric when
    :math:`\max|K - K^T| \le c\,u\max|K|` (`SYMMETRY_ROUNDOFF`): a pencil
    :math:`A - \sigma B` of symmetric forms is never bit-exactly symmetric, as
    its mirrored entries are rounded independently. The result is
    :math:`(K + K^T)/2`, which :math:`\mathrm{LDL}^T` (reading the lower
    triangle) factors; its solve's backward error against :math:`K` is that
    same few :math:`u`. A matrix that is exactly symmetric is returned as is.
    """
    csr = sp.csr_array(matrix)
    diff = csr - csr.T
    if diff.nnz == 0 or not np.any(diff.data):
        return csr
    scale = float(abs(csr).max())
    if float(abs(diff).max()) > SYMMETRY_ROUNDOFF * scale:
        return None
    return sp.csr_array((csr + csr.T) * 0.5)


def symmetric_assembly(matrix: sp.spmatrix | sp.sparray) -> bool:
    r"""Whether ``matrix`` is symmetric to round-off (`symmetrized`)."""
    return symmetrized(matrix) is not None


class SparseFactor:
    r"""A sparse direct factor of a square matrix :math:`M`, applied as :math:`M^{-1}r`.

    `solve` takes a 1D or a 2D (one column per right-hand side) ``r`` of
    either dtype; a complex ``r`` on a real factor is solved by parts.
    """

    def __init__(self, matrix: sp.spmatrix | sp.sparray) -> None:
        """Factor ``matrix`` (rslab when installed, else SuperLU).

        Raises:
            RuntimeError: rslab finds the matrix numerically rank-deficient, or
                SuperLU finds it exactly singular.
        """
        from gfem._linalg.rslab import rslab_available

        csr = sp.csr_array(matrix)
        self._is_complex = csr.dtype.kind == "c"
        self._rslab: Any = None
        self._superlu: spla.SuperLU | None = None
        if rslab_available():
            import ngsolve as ngs
            import rslab

            from gfem._linalg.rslab import route_logs, set_threads

            route_logs()
            self._set_threads = set_threads
            self._threads = max(1, ngs.GetNumThreads())
            set_threads(self._threads)
            # symmetric to round-off: LDL^T on the symmetric part; else LU
            sym = symmetrized(csr)
            self._rslab = rslab.lu(csr) if sym is None else rslab.ldlt(sym)
        else:
            self._superlu = spla.splu(sp.csc_matrix(csr))

    @property
    def backend(self) -> str:
        """``"rslab"`` or ``"superlu"``."""
        return "superlu" if self._superlu is not None else "rslab"

    def _solve_native(self, r: np.ndarray) -> np.ndarray:
        # r in the factor's dtype
        if self._superlu is not None:
            return self._superlu.solve(r)
        self._set_threads(self._threads)
        if r.ndim == 1:
            return self._rslab.solve(r)
        return self._rslab.solve_many(np.ascontiguousarray(r))

    def solve(self, r: np.ndarray) -> np.ndarray:
        r""":math:`M^{-1}r`; ``r`` of shape ``(n,)`` or ``(n, k)``."""
        r = np.asarray(r)
        if self._is_complex:
            return self._solve_native(np.ascontiguousarray(r, dtype=complex))
        if np.iscomplexobj(r):
            return self._solve_native(
                np.ascontiguousarray(r.real)
            ) + 1j * self._solve_native(np.ascontiguousarray(r.imag))
        return self._solve_native(np.ascontiguousarray(r, dtype=float))


class ShiftInvert(spla.LinearOperator):
    r"""The operator :math:`(A - \sigma B)^{-1}B`, factored by `SparseFactor`.

    One factor serves ARPACK (`eigs`) and, through `solve`, any further
    solve near the shift, such as a preconditioner.
    """

    def __init__(self, lu: SparseFactor, b: sp.csr_matrix, sigma: complex) -> None:
        super().__init__(dtype=np.dtype(b.dtype), shape=b.shape)
        self._lu = lu
        self._b = b
        self.sigma = sigma

    @classmethod
    def factor(cls, a: sp.csr_matrix, b: sp.csr_matrix, sigma: complex) -> ShiftInvert:
        r"""Factor :math:`A - \sigma B`; a real shift keeps a real pencil real."""
        shift = complex(sigma)
        sigma = shift.real if shift.imag == 0 else shift
        dtype = np.result_type(a.dtype, b.dtype, type(sigma))
        bb = sp.csr_matrix(b, dtype=dtype)
        lu = SparseFactor(sp.csr_matrix(a, dtype=dtype) - sigma * bb)
        return cls(lu, bb, sigma)

    def _matvec(self, x: np.ndarray) -> np.ndarray:
        return self._lu.solve(self._b @ x)

    def eigs(
        self, k: int, *, tol: float = EIGS_TOLERANCE
    ) -> tuple[np.ndarray, np.ndarray]:
        """The ``k`` eigenpairs nearest the shift; see `shift_invert_eigs`."""
        n = self.shape[0]
        k = max(1, min(k, n - 2))
        ncv = min(n, max(2 * k + 1, 20))
        v0 = np.ones(n, dtype=self._b.dtype)
        try:
            theta, vecs = spla.eigs(self, k=k, which="LM", tol=tol, ncv=ncv, v0=v0)
        except spla.ArpackNoConvergence as err:
            theta, vecs = err.eigenvalues, err.eigenvectors
        keep = np.abs(theta) > 0
        return self.sigma + 1 / theta[keep], vecs[:, keep]

    def solve(self, r: np.ndarray) -> np.ndarray:
        r""":math:`(A - \sigma B)^{-1}r`; a complex ``r`` on a real factor by parts."""
        return self._lu.solve(r)


def shift_invert_eigs(
    a: sp.csr_matrix,
    b: sp.csr_matrix,
    sigma: complex,
    k: int,
    *,
    tol: float = EIGS_TOLERANCE,
) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` eigenpairs of ``A x = lam B x`` with ``lam`` nearest ``sigma``.

    `SparseFactor` factors ``A - sigma B`` once; ARPACK runs on
    ``(A - sigma B)^-1 B``, whose largest eigenvalues ``1 / (lam - sigma)``
    are the wanted ones. The start vector is fixed, so the result is
    deterministic. If ARPACK stops early, the pairs it converged are returned.

    Args:
        a: Sparse ``A`` (n x n).
        b: Sparse ``B`` (n x n).
        sigma: The shift.
        k: How many pairs; capped at ``n - 2``.
        tol: ARPACK's relative tolerance on the shifted eigenvalues.

    Returns:
        Eigenvalues ``(m,)`` and eigenvectors ``(n, m)``, ``m <= k``.
    """
    return ShiftInvert.factor(a, b, sigma).eigs(k, tol=tol)


def backward_error(
    a: sp.csr_matrix,
    b: sp.csr_matrix,
    lam: complex,
    x: np.ndarray,
) -> float:
    """``|A x - lam B x| / (|A x| + |lam| |B x|)`` of one eigenpair."""
    ax, bx = a @ x, b @ x
    den = np.linalg.norm(ax) + abs(lam) * np.linalg.norm(bx)
    return float(np.linalg.norm(ax - lam * bx) / den) if den > 0 else 0.0
