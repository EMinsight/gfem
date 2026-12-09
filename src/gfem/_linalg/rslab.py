r"""rslab's direct factorization as an NGSolve inverse type (the ``rslab`` extra).

rslab is a supernodal multifrontal LDL^T / LU factorization with a nested
dissection ordering, in a pure wheel set (macOS arm64, Linux aarch64 and
Windows included). Without MKL it is gfem's ``direct`` backend: it factors
the 3D curl-curl matrices several times faster than NGSolve's sparse Cholesky
in a fraction of its memory, and a general operator orders of magnitude faster
than UMFPACK. MKL PARDISO stays first where it is installed
(`gfem._linalg.pardiso`).

gfem registers two NGSolve inverse types (`SYMMETRIC`, for :math:`A^T = A`,
LDL^T; `GENERAL`, LU), so a direct handle keeps one path:
``matrix.Inverse(freedofs, inverse=name)``, ``Update()`` refactorizes, and
``.T`` is the transposed solve. NGSolve does not tell a Python inverse
whether its matrix is symmetric, so the operator's symmetry is the name that
was asked for. ``Analyze`` runs rslab's symbolic analysis of the free-DOF
matrix once; every ``Factor`` runs the numeric factorization on that plan (the
values change, the pattern does not).

The LDL^T analysis reads the values too: a row whose diagonal fails
Bunch-Kaufman's 1x1 test against its largest off-diagonal entry,
:math:`|a_{zz}| < \alpha \max_j |a_{zj}|`, is paired with that entry's
column, and the pair is ordered as one vertex and pivoted in one supernode.
A refactorization keeps its analysis's pairs: where the new values move a
row's largest entry to another column, it eliminates in another grouping
than an analysis of those values would, and the two agree to round-off, not
to the last bit. Equal values factored on one analysis at one thread count
give equal bits.

rslab's default is a cap of 4 threads. A handle runs on the thread count of
the TaskManager it was analysed in (at least 1), set with
``rslab.set_threads`` before every rslab call: the setting is process-wide,
and another handle or library may have changed it since.

`RslabFactors` is the handle's `Factors` adapter: the model ratio and floor
come from the factor's nonzeros (as sparse Cholesky's from ``nze``, which a
Python inverse lacks), the bytes from the factor's heap, and `release` drops
the numeric factor and keeps the analysis.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import ngsolve as ngs
import numpy as np
import scipy.sparse as sp

from gfem._linalg import Symmetry
from gfem._linalg.base import equals_its_transpose
from gfem._linalg.factor_reuse import CHOLESKY_FLOOR_NONZEROS, cholesky_ratio

#: The inverse name of gfem's rslab LDL^T (:math:`A^T = A`).
SYMMETRIC = "gfem_rslab"
#: The inverse name of gfem's rslab LU, for a general operator.
GENERAL = "gfem_rslab_general"


@functools.cache
def rslab_available() -> bool:
    """Whether the ``rslab`` extra is importable."""
    try:
        import rslab  # noqa: F401
    except ImportError:
        return False
    return True


def rslab_inverse(symmetry: Symmetry, *, is_complex: bool) -> str | None:
    r"""The rslab inverse name for an operator of ``symmetry``, or ``None``.

    `SYMMETRIC` when the operator has :math:`A^T = A` (`equals_its_transpose`),
    `GENERAL` otherwise (a complex Hermitian or a general operator); ``None``
    without rslab (`rslab_available`). The types are registered on first use.
    """
    if not rslab_available():
        return None
    _register()
    return (
        SYMMETRIC if equals_its_transpose(symmetry, is_complex=is_complex) else GENERAL
    )


@functools.cache
def _register() -> None:
    """Register gfem's rslab inverse types with NGSolve, once."""
    import rslab

    class GfemRslab(ngs.la.SparseFactorizationInterface):
        """rslab's analysis and factorization of the free-DOF matrix."""

        #: rslab's factorization path: ``"ldlt"`` or ``"lu"``.
        path: str = "lu"
        #: The numeric factor (``None`` before the first ``Factor`` and once
        #: released), on the analysis `_gfem_symbolic`.
        _gfem_numeric: Any = None

        def _csr(self) -> sp.csr_array:
            # the free-DOF block in full storage (both triangles), as CSR
            matrix: Any = self.GetInnerMatrix()
            data, indices, indptr = (np.array(v.NumPy()) for v in matrix.CSR())
            n = matrix.height
            return sp.csr_array((data, indices, indptr), shape=(n, n))

        def Analyze(self) -> None:  # noqa: N802 - NGSolve's name
            self._gfem_threads = max(1, ngs.GetNumThreads())
            rslab.set_threads(self._gfem_threads)
            self._gfem_symbolic = rslab.analyze(self._csr(), path=self.path)
            self._gfem_numeric = None

        def Factor(self) -> None:  # noqa: N802 - NGSolve's name
            rslab.set_threads(self._gfem_threads)
            self._gfem_numeric = self._gfem_symbolic.factor(self._csr())

        def Solve(self, b: Any, sol: Any) -> None:  # noqa: N802 - NGSolve's name
            rslab.set_threads(self._gfem_threads)
            sol.FV().NumPy()[:] = self._gfem_numeric.solve(b.FV().NumPy())

        def SolveTrans(self, b: Any, sol: Any) -> None:  # noqa: N802 - NGSolve's name
            if self.path == "ldlt":
                # A^T = A
                self.Solve(b, sol)
                return
            rslab.set_threads(self._gfem_threads)
            sol.FV().NumPy()[:] = self._gfem_numeric.solve_transpose(b.FV().NumPy())

    class GfemRslabLdlt(GfemRslab):
        """LDL^T, for :math:`A^T = A`: reads the lower triangle."""

        path = "ldlt"

    class GfemRslabLu(GfemRslab):
        """LU, for a general operator."""

        path = "lu"

    ngs.la.RegisterInverseType(SYMMETRIC, GfemRslabLdlt)
    ngs.la.RegisterInverseType(GENERAL, GfemRslabLu)


class RslabFactors:
    """An rslab inverse of a direct handle, refactorized on its analysis.

    ``Update()`` makes NGSolve call ``Factor`` on the analysed pattern, so
    refactorizing is writing the new values and updating. `release` drops the
    numeric factor and keeps the analysis; `new_values` factorizes on it
    again.

    Holds no lock: its handle calls it under its own.
    """

    def __init__(self, inverse: Any, free: int, *, refine: bool = False) -> None:
        """Hold ``inverse``, factored on ``free`` DOFs.

        ``refine`` marks factors whose solves a direct handle refines
        (`gfem._linalg.direct.refine_column`): the LDL^T ones.
        """
        #: The inverse a solve applies.
        self.inverse = inverse
        self.refine = refine
        #: The factors were released (`release`): nothing may solve on them
        #: until `new_values` factorizes again.
        self.released = False
        self._free = free
        self._nonzeros = float(inverse._gfem_symbolic.factor_nnz)  # noqa: SLF001

    def model_ratio(self) -> float:
        """Sparse Cholesky's model ratio (`cholesky_ratio`) on rslab's nonzeros."""
        return cholesky_ratio(self._nonzeros, self._free)

    def above_floor(self) -> bool:
        """Whether the factors hold at least `CHOLESKY_FLOOR_NONZEROS` nonzeros."""
        return self._nonzeros >= CHOLESKY_FLOOR_NONZEROS

    def release(self) -> None:
        """Drop the numeric factor and keep the analysis; twice does nothing."""
        self.inverse._gfem_numeric = None  # noqa: SLF001
        self.released = True

    def new_values(self, matrix: Any, write: Callable[[Any], None]) -> None:
        """``write(matrix)``, then factorize its new values on the analysis."""
        write(matrix)
        self.inverse.Update()
        self.released = False

    @property
    def nbytes(self) -> int:
        """Host memory of the numeric factor (its heap), in bytes; 0 released."""
        numeric = self.inverse._gfem_numeric  # noqa: SLF001
        return 0 if numeric is None else int(numeric.heap_bytes)

    @property
    def factor_bytes(self) -> int:
        """The bytes of `nbytes` that `release` frees: all of them."""
        return self.nbytes
