r"""The ``direct`` backend: an LDL^T factorization on the CPU, LU when A^T != A.

With the ``gfem[mkl]`` extra installed, NGSolve's MKL PARDISO factors with a
METIS nested-dissection ordering and the symmetric matrix type; it fills
about a third less than NGSolve's sparse Cholesky (minimum degree) and
factors several times faster. Without it, rslab's :math:`\mathrm{LDL}^T` when
the ``rslab`` extra is installed (`gfem._linalg.rslab`), NGSolve's sparse Cholesky
otherwise. All give the same answers to the direct solve's accuracy. A handle
asked for sparse Cholesky (``cholesky=True``) always gets it. Falling back to
NGSolve's factorization on a large model logs one hint, once per process, on
``gfem.solver`` (`gfem._linalg.report.direct_fallback`).

A general operator (a Bloch phase, A^T != A) or a complex Hermitian one is
factored by LU: PARDISO's unsymmetric matrix type with the ``mkl`` extra,
rslab's LU with the ``rslab`` extra, NGSolve's UMFPACK (built into the NGSolve
wheels) without either. Sparse
Cholesky is never given one: it factors A = L D L^T whatever the matrix,
silently wrong when A^T != A. The same LU factors solve the transposed
system A^T X = B (``solve(..., transpose=True)``).

NGSolve's sparse Cholesky does not pivot, so on an indefinite matrix (a
shift-invert operator, a lossless Helmholtz one) its growth factor can cost
digits that PARDISO's Bunch-Kaufman pivoting keeps. Its solves are therefore
refined to round-off, in working precision. With :math:`r = b - A x` on the
free rows and the normwise backward error
:math:`\omega = \|r\|_\infty / (\|A\|_\infty \|x\|_\infty + \|b\|_\infty)`,
a column takes :math:`x \leftarrow x + A^{-1} r` while
:math:`\hat\omega > u` (:math:`u = 2^{-53}`), at most `REFINEMENT_STEPS`
times and only while a step at least halves :math:`\omega`
(`refine_column`).

The decision is made per solve block, the columns one call solves on the
same factors. The exact solution rounded to working precision has
:math:`\omega \le u`, so a column at :math:`\hat\omega \le 2u` is at
round-off and a step from there cannot be counted on to halve
:math:`\omega`: whether it does follows the rounding, not the column. A
block whose every column is at most `REFINEMENT_FLOOR` (:math:`2u`) is left
as solved. Refining some of its columns and not the others would follow that
rounding too, and on an ill-conditioned operator (an ungauged one below the
low-frequency floor, :math:`\hat\omega` of :math:`0.7u` to :math:`1.2u`) a
step moves a column by up to its forward error, so one excitation's column
stepping and another's not breaks the reciprocity :math:`S_{ij} = S_{ji}`
the factors keep to round-off. A block with a column above :math:`2u` is not
backward stable on its loads (the residual's own rounding is below
:math:`u/2`, measured against an extended-precision residual), so every
column of it is refined to :math:`u`, alike: the relations between columns
(reciprocity, a lossless model's zero absorption, which reads the residual)
then hold to round-off, as they do when no column steps.

A backward-stable solve's block is usually at round-off: it then costs one
matvec per column and no back-solve; otherwise one step per column is
typical, a second rare, each one back-solve and one matvec (and one more
matvec per column to read the block). PARDISO's symmetric matrix type
pivots (Bunch-Kaufman) only inside a supernode, so its solves are refined
the same way: on a tree-cotree gauged operator a column's backward error is
about :math:`10^{-11}` with no perturbed pivot, and one step brings it to
round-off. So are rslab's :math:`\mathrm{LDL}^T` solves. PARDISO's LU, rslab's
LU and UMFPACK solves are not refined.

Installing ``mkl`` switches NGSolve's process-wide default inverse to PARDISO
(an LU with minimum degree), so every inverse gfem creates names its type.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, Protocol, cast

import ngsolve as ngs
import numpy as np
import pyngcore
import scipy.sparse as sp

from gfem._linalg import Symmetry, report
from gfem._linalg.base import (
    PlannedHandle,
    equals_its_transpose,
    host_bytes,
)
from gfem._linalg.factor_reuse import (
    CHOLESKY_FLOOR_NONZEROS,
    FIRST,
    GATE,
    RELEASED,
    REUSED_TOLERANCE,
    SAME_DESIGN,
    AmortizedRule,
    cholesky_ratio,
)
from gfem._linalg.gmres import Gmres, StopNorm
from gfem._linalg.pardiso import (  # noqa: F401 (PARDISO_FLAGS, pardiso_available)
    PARDISO_FLAGS,
    SYMMETRIC,
    PardisoFactors,
    pardiso_available,
    pardiso_inverse,
)
from gfem._linalg.rslab import SYMMETRIC as RSLAB_SYMMETRIC
from gfem._linalg.rslab import RslabFactors, rslab_inverse

#: NGSolve's sparse Cholesky: the factorization without MKL, also the BDDC
#: coarse factorization's.
INVERSE = "sparsecholesky"
#: NGSolve's UMFPACK (LU): the factorization of a general operator without
#: MKL, also the BDDC coarse factorization's then.
GENERAL_INVERSE = "umfpack"
#: The unit round-off of float64 and complex128, :math:`u = 2^{-53}`.
UNIT_ROUNDOFF = float(np.finfo(float).eps) / 2
#: The most refinement steps per column. LAPACK's xGERFS allows 5; one step
#: reaches round-off on the matrices this refines, so three is generous.
REFINEMENT_STEPS = 3
#: A solve block whose every column's computed backward error is at most
#: :math:`2u` is at round-off and left as solved; one with a column above it
#: is refined column by column to :math:`u` (the module docstring).
REFINEMENT_FLOOR = 2 * UNIT_ROUNDOFF


#: Entries per chunk of the symmetric half-storage's mirrored column sums.
_NORM_CHUNK = 1 << 20


def _infinity_norm(matrix: Any, free: np.ndarray) -> float:
    r"""The maximum absolute row sum of ``matrix`` over the free rows and columns.

    :math:`\|A\|_\infty = \max_{i \in F} \sum_{j \in F} |A_{ij}|` read from the
    CSR views (no copy of the matrix); a symmetric half-storage is mirrored.
    One float temporary per stored entry at most: the column indices are
    used as given, and no per-entry row index is built (the row sums are
    segment sums over the row pointer, the mirrored column sums run in
    chunks).
    """
    values, cols, rowptr = matrix.CSR()
    sums = _row_sums(matrix, np.abs(np.asarray(values)), cols, rowptr, free)
    return float(sums.max(initial=0.0))


def _row_sums(
    matrix: Any, weight: np.ndarray, cols: Any, rowptr: Any, free: np.ndarray
) -> np.ndarray:
    """Each row's sum of ``weight`` (one per stored entry) over the free columns.

    Zero on the fixed rows; a symmetric half-storage is mirrored. ``weight``
    is overwritten.
    """
    cols, rowptr = np.asarray(cols), np.asarray(rowptr, dtype=np.int64)
    n = len(rowptr) - 1
    weight *= free[cols]
    # np.add.reduceat of an empty row returns the next row's first entry, so
    # only the rows with entries are summed
    sums = np.zeros(n)
    filled = rowptr[1:] > rowptr[:-1]
    if weight.size:
        sums[filled] = np.add.reduceat(weight, rowptr[:-1][filled])
    sums[~free] = 0.0
    if "Symmetric" in type(matrix).__name__:
        # the stored (i, j) stands for (j, i) too: column sums of the free rows
        for start in range(0, weight.size, _NORM_CHUNK):
            stop = min(start + _NORM_CHUNK, weight.size)
            row = np.searchsorted(rowptr, np.arange(start, stop), side="right") - 1
            col = cols[start:stop]
            mirrored = weight[start:stop] * free[row]
            off = row != col
            sums += np.bincount(col[off], weights=mirrored[off], minlength=n)
    return sums


def backward_error(
    matrix: Any, b: Any, x: Any, *, free: np.ndarray, norm_a: float, r: Any = None
) -> float:
    r"""The normwise backward error of the column :math:`x \approx A^{-1} b`.

    :math:`\omega = \|r\|_\infty / (\|A\|_\infty \|x\|_\infty + \|b\|_\infty)`
    with :math:`r = b - A x` zeroed off the free rows (``free``, the free-DOF
    mask; ``norm_a``, :math:`\|A\|_\infty` over the free DOFs). ``r``, an
    NGSolve column vector, receives the residual when given. One matvec.
    """
    if r is None:
        r = matrix.CreateColVector()
    r.data = b - matrix * x
    r.FV().NumPy()[~free] = 0
    b_norm = float(np.abs(b.FV().NumPy()[free]).max(initial=0.0))
    scale = norm_a * float(np.abs(x.FV().NumPy()[free]).max(initial=0.0)) + b_norm
    return float(np.abs(r.FV().NumPy()).max(initial=0.0)) / scale if scale else 0.0


def refine_column(
    inverse: Any,
    matrix: Any,
    b: Any,
    x: Any,
    *,
    free: np.ndarray,
    norm_a: float,
    floor: float = UNIT_ROUNDOFF,
) -> int:
    r"""Refine one column :math:`x \approx A^{-1} b` in place to round-off.

    ``inverse`` and ``matrix`` are NGSolve operators (the factors and the
    matrix they factor), ``b`` and ``x`` NGSolve vectors, ``free`` the free-DOF
    mask and ``norm_a`` :math:`\|A\|_\infty` over the free DOFs. With
    :math:`\omega` the column's `backward_error`, it stops when
    :math:`\omega \le` ``floor`` (:math:`u` by default); otherwise it takes
    :math:`x \leftarrow x + A^{-1} r`, and stops when a step fails to halve
    :math:`\omega` (keeping the better iterate) or after `REFINEMENT_STEPS`
    steps. Returns the steps taken, 0 when ``x`` was already at round-off (one
    matvec, no back-solve).
    """
    r, d = matrix.CreateColVector(), matrix.CreateRowVector()

    def omega_now() -> float:
        return backward_error(matrix, b, x, free=free, norm_a=norm_a, r=r)

    omega, steps = omega_now(), 0
    while omega > floor and steps < REFINEMENT_STEPS:
        kept = x.FV().NumPy().copy()
        d.data = inverse * r
        x.data += d
        steps += 1
        stepped = omega_now()
        if stepped > omega / 2:
            if stepped >= omega:
                x.FV().NumPy()[:] = kept
            break
        omega = stepped
    return steps


@functools.cache
def _real_sparse_matrix() -> Any:
    """NGSolve's ``SparseMatrix<double>`` class.

    NGSolve names it after the C++ ``typeid``: ``SparseMatrixd`` with GCC and
    Clang, another name with MSVC (Windows), so it is found by what its
    ``CreateFromCOO`` returns.
    """
    for cls in vars(ngs.la).values():
        if not (isinstance(cls, type) and "CreateFromCOO" in vars(cls)):
            continue
        signature = cls.CreateFromCOO.__doc__ or ""
        if signature.rstrip().endswith("SparseMatrixTM<double>"):
            return cls
    raise RuntimeError("ngsolve.la has no real SparseMatrix with CreateFromCOO")


def _ngs_array(cls: Any, values: np.ndarray) -> Any:
    """A pyngcore array (``Array_I_S`` or ``Array_D_S``) holding ``values``.

    Handed a NumPy array, pybind11 converts it to the pyngcore array element
    by element, as a Python sequence: about half a second for the million
    entries of a 20 000-unknown LU's pattern, more than its factorization.
    Filling the new array through its NumPy view is a copy.

    Raises:
        ValueError: An integer value does not fit the array's integer type.
    """
    out = cls(len(values))
    view = np.asarray(out)
    if view.dtype.kind == "i" and len(values):
        bounds = np.iinfo(view.dtype)
        if values.min() < bounds.min or values.max() > bounds.max:
            raise ValueError(f"Index out of the range of {view.dtype}: {cls!r}.")
    view[:] = values
    return out


class Factors(Protocol):
    """A direct handle's inverse, and how it factorizes new values on its plan."""

    #: The inverse a solve applies.
    inverse: Any
    #: The factors were released (`release`): no solve until `new_values`.
    released: bool

    def release(self) -> None:
        """Drop the factors and keep the plan, where the backend can."""
        ...

    def new_values(
        self, matrix: ngs.BaseMatrix, write: Callable[[ngs.BaseMatrix], None]
    ) -> None:
        """``write(matrix)``, then factorize its new values on the plan."""
        ...

    @property
    def nbytes(self) -> int:
        """Host memory of the factors and whatever else this holds, in bytes."""
        ...

    @property
    def factor_bytes(self) -> int:
        """The bytes of `nbytes` that `release` frees."""
        ...

    def model_ratio(self) -> float:
        """One refactorization over one direct column, from the plan's counts."""
        ...

    def above_floor(self) -> bool:
        """Whether the plan is large enough for the factor-reuse rule."""
        ...


class UpdateFactors:
    """An inverse NGSolve refactorizes itself (``Update()``): Cholesky, UMFPACK."""

    def __init__(
        self, inverse: ngs.BaseMatrix, free: int, *, refine: bool = False
    ) -> None:
        """Hold ``inverse``, factored on ``free`` DOFs.

        ``refine`` marks factors whose solves a `DirectHandle` refines
        (`refine_column`): unpivoted sparse Cholesky of a matrix that may be
        indefinite. A preconditioner's or an SPD matrix's keep it off.
        """
        self.inverse = inverse
        self.refine = refine
        #: Never set: these factors cannot be released without their ordering.
        self.released = False
        self._free = free

    @functools.cached_property
    def _nonzeros(self) -> float:
        """Sparse Cholesky's factor nonzeros (``nze``; UMFPACK raises on it)."""
        return float(self.inverse.nze)

    def model_ratio(self) -> float:
        """Sparse Cholesky's model ratio (`cholesky_ratio`), no thread term."""
        return cholesky_ratio(self._nonzeros, self._free)

    def above_floor(self) -> bool:
        """Whether the factors hold at least `CHOLESKY_FLOOR_NONZEROS` nonzeros."""
        return self._nonzeros >= CHOLESKY_FLOOR_NONZEROS

    def release(self) -> None:
        """Keep everything: NGSolve frees no factors and keeps the ordering."""

    def new_values(
        self, matrix: ngs.BaseMatrix, write: Callable[[ngs.BaseMatrix], None]
    ) -> None:
        """``write(matrix)``, then ``Update()`` the inverse."""
        write(matrix)
        self.inverse.Update()

    @property
    def nbytes(self) -> int:
        """Host memory NGSolve reports for the factors, in bytes."""
        return host_bytes(self.inverse)

    @property
    def factor_bytes(self) -> int:
        """0: `release` frees nothing."""
        return 0


class DirectHandle(PlannedHandle):
    r"""One factorization, reused for every right-hand side: LDL^T, or LU.

    MKL PARDISO when the ``mkl`` extra is installed, else rslab with the
    ``rslab`` extra, else NGSolve's sparse Cholesky (see the module
    docstring), factor ``A = L D L^T``
    when ``A^T = A``: a real symmetric operator (``"hermitian"`` on a real
    space) or a complex symmetric one. A general or a complex Hermitian
    operator is factored by LU: PARDISO's unsymmetric type, rslab's LU, or
    UMFPACK without either (`GENERAL_INVERSE`); a transposed solve of a general operator
    runs on the same factors.

    An operator with a piece sum (``Operator.piece_sum``) is summed, never
    assembled: into a new matrix at creation, into the handle's own matrix at
    `refactorize`.

    `refactorize` factorizes another operator's values in place: a
    `gfem._linalg.Refactorable` handle. PARDISO gathers them straight into
    its wrapper's buffer and runs its numeric factorization (phase 22);
    sparse Cholesky, or a wrapper without the private attributes PARDISO's
    `Factors` adapter (`gfem._linalg.pardiso.PardisoFactors`) reads, runs
    NGSolve's ``Update()``. The gather index is built at the first
    refactorization, so a handle factored once never builds it.

    A PARDISO handle refactorizes and solves on the thread count it was
    factored with, whatever TaskManager the caller is in: a solve outside the
    TaskManager it was factored in stays parallel, and one factored outside
    any TaskManager stays on one thread (`gfem._linalg.pardiso`).

    `release_factors` drops PARDISO's or rslab's factors and keeps their plan, for a
    handle held between solves (a plan pool); it refuses to solve or apply
    until `refactorize` factorizes new values. Sparse Cholesky and UMFPACK
    keep their factors.

    A handle (PARDISO or sparse Cholesky) of an operator equal to its
    transpose may solve a refactorization on the factors it holds instead
    (preconditioner reuse across designs): `refactorize` at the
    ``frequency`` its factors were made at writes the new values into the
    held matrix and leaves the factors, and its solves run `Gmres` on the
    held matrix, left-preconditioned by them, to `REUSED_TOLERANCE` times the
    tolerance. The handle's `AmortizedRule` decides each refactorization from
    counts, never a clock: the plan's model ratio and floor (`Factors`, read
    once per plan) and the iterations of reused columns; its gate is
    `_reuse_pays`. Sparse Cholesky frees nothing at `release_factors`, which
    still ends the rule's chain. A column past the rule's cap, or one that
    breaks down above its tolerance, refactorizes at the held matrix and
    finishes that solve direct: a reused solve never raises. Reused columns
    report their iterations (`solve_counted`); direct ones none.

    A solve on sparse Cholesky factors is refined to round-off, block by
    block (the module docstring): one extra matvec per column, and when a
    column of the block is above `REFINEMENT_FLOOR` (rare on a
    well-conditioned matrix) every column is refined (`refine_column`), one
    step typical, a second rare. So is a solve on PARDISO's
    symmetric factors, and on rslab's :math:`\mathrm{LDL}^T` ones; PARDISO's LU,
    rslab's LU and UMFPACK solves are not refined.

    `last_action` and `last_reason` say what the last step did and why
    (`gfem._linalg.report`): ``factorized`` (a new plan, ``first``),
    ``refactorized`` (the rule's `AmortizedRule.reason`; ``None`` on a handle
    without the rule), ``reused``, ``reused, capped, refactorized``
    (``capped``), or ``held`` (``same design``: the values it holds, nothing
    refactorized); `last_details` the reason's numbers. Under the rule a
    refactorization on the held values is no step and changes none of them.
    """

    kind = "direct"
    sums_pieces = True
    transposes_general = True

    def __init__(
        self,
        matrix: ngs.BaseMatrix,
        freedofs: ngs.BitArray | None,
        symmetry: Symmetry,
        *,
        is_complex: bool,
        tolerance: float = 1e-6,
        cholesky: bool = False,
    ) -> None:
        """Factorize an assembled matrix (see `prepare` and `factorize`).

        ``symmetry`` is refused before (`from_operator`; `from_scipy`'s real
        symmetric matrix always passes). ``tolerance`` is the prepared
        tolerance, read only by solves on reused factors. ``cholesky`` asks
        for NGSolve's sparse Cholesky of an operator equal to its transpose
        even with the ``mkl`` or ``rslab`` extra installed: on a long strip section its
        minimum degree ordering loses nothing to nested dissection and the
        factors take half the memory.
        """
        super().__init__(matrix, freedofs, symmetry, is_complex=is_complex)
        self.tolerance = tolerance
        self._cholesky = cholesky
        factors = self._factor(matrix, freedofs)
        self._factors: Factors | None = factors
        self._solver = factors.inverse
        # whether the factors were made from the held matrix's values: a
        # reused step writes new values and leaves the factors, so it clears it
        self._factors_hold_values = True
        #: The reuse rule: a handle with ``A^T = A`` only.
        self._rule: AmortizedRule | None = None
        if equals_its_transpose(symmetry, is_complex=is_complex):
            self._rule = AmortizedRule(
                factors.model_ratio(), above_floor=factors.above_floor()
            )
        # the frequency of the refactorization under way, if told
        self._frequency: float | None = None
        # the held matrix's infinity norm over the free DOFs, for refinement;
        # None until a refined solve reads it, and whenever the values or the
        # factors change
        self._norm_a: float | None = None
        # the held values' stop norm, for reused-factor GMRES (`_hold_stop_norm`)
        self._stop: StopNorm | None = None
        #: What the last step did, and why (see the class docstring).
        self.last_action: str | None = "factorized"
        self.last_reason: str | None = FIRST
        #: The numbers of `last_reason`, by name.
        self.last_details: dict[str, float] = {}
        # bytes and budget of a release for retain_memory (`note_release`)
        self._release_note: dict[str, float] = {}

    def _factor(self, matrix: ngs.BaseMatrix, freedofs: ngs.BitArray | None) -> Factors:
        free = matrix.height if freedofs is None else freedofs.NumSet()
        # a fast backend (PARDISO, then rslab) is allowed on a non-empty matrix
        # (PARDISO refuses an empty one) unless sparse Cholesky was asked for
        fast_allowed = free > 0 and not self._prefers_cholesky()
        # gfem's registered PARDISO type, which applies `PARDISO_FLAGS` and
        # runs its calls (phases 12, 22 and 33) at OpenMP block time 0
        pardiso = (
            pardiso_inverse(self.symmetry, is_complex=self._complex)
            if fast_allowed
            else None
        )
        # then rslab's (the ``rslab`` extra), registered the same way
        rslab = (
            rslab_inverse(self.symmetry, is_complex=self._complex)
            if pardiso is None and fast_allowed
            else None
        )
        if pardiso is not None:
            inverse = pardiso
        elif rslab is not None:
            inverse = rslab
        elif equals_its_transpose(self.symmetry, is_complex=self._complex):
            inverse = INVERSE
        else:
            inverse = GENERAL_INVERSE
        if (
            pardiso is None
            and rslab is None
            and not self._prefers_cholesky()
            and free > report.FAST_DIRECT_HINT_UNKNOWNS
        ):
            report.direct_fallback(unknowns=free, inverse=inverse)
        if freedofs is None or free == matrix.height:
            # every DOF free: NGSolve factors the matrix itself instead of
            # projecting it on the free DOFs first
            solver = matrix.Inverse(inverse=inverse)
        else:
            solver = matrix.Inverse(freedofs, inverse=inverse)
        if rslab is not None:
            # LDL^T solves are refined as PARDISO's symmetric ones are
            # (unrefined, a gauged solve's port waves are off at 1e-9); LU
            # solves are not, as UMFPACK's
            return RslabFactors(
                solver,
                free,
                refine=inverse == RSLAB_SYMMETRIC,
                # with constrained DOFs the inverse holds a copy of the free block
                owns_inner=freedofs is not None and free != matrix.height,
            )
        if pardiso is None:
            # only sparse Cholesky does not pivot; UMFPACK does
            return UpdateFactors(solver, free, refine=inverse == INVERSE)
        # symmetric PARDISO factors are refined as sparse Cholesky's are (see
        # the module docstring): unrefined, a gauged solve's port waves are
        # off by a relative 1e-9
        return PardisoFactors(
            solver,
            self._free,
            is_complex=self._complex,
            refine=inverse == SYMMETRIC,
        )

    def _prefers_cholesky(self) -> bool:
        """Whether the handle asked for sparse Cholesky (`__init__`), if it can."""
        return self._cholesky and equals_its_transpose(
            self.symmetry, is_complex=self._complex
        )

    @classmethod
    def from_scipy(
        cls, matrix: sp.sparray | sp.spmatrix, *, general: bool = False
    ) -> DirectHandle:
        """Factorize a SciPy matrix (see `gfem._linalg.factorize`).

        Real symmetric by default; ``general`` factors any square matrix by
        LU, real or complex, with a transposed solve on the same factors.
        """
        coo = sp.coo_array(matrix)
        n, m = coo.shape
        if n != m:
            raise ValueError(f"factorize needs a square matrix, got shape {coo.shape}.")
        if general:
            # The PARDISO LU reads the entry at (j, i) for every stored (i, j):
            # a structurally nonsymmetric pattern fails there, so explicit zeros
            # complete it. Summing duplicates leaves the values unchanged.
            coo = sp.coo_array(
                (
                    np.concatenate([coo.data, np.zeros_like(coo.data)]),
                    (
                        np.concatenate([coo.row, coo.col]),
                        np.concatenate([coo.col, coo.row]),
                    ),
                ),
                shape=coo.shape,
            )
        if np.iscomplexobj(coo.data):
            if not general:
                raise ValueError(
                    "factorize takes a complex matrix only with general=True: it "
                    "is factored by LU."
                )
            return ComplexGeneralHandle(coo)  # ty: ignore[invalid-return-type]
        assembled = _real_sparse_matrix().CreateFromCOO(
            _ngs_array(pyngcore.Array_I_S, coo.row),
            _ngs_array(pyngcore.Array_I_S, coo.col),
            _ngs_array(pyngcore.Array_D_S, np.asarray(coo.data, dtype=float)),
            n,
            n,
        )
        return cls(
            assembled, None, "general" if general else "hermitian", is_complex=False
        )

    def release_factors(self) -> None:
        """Drop the factors and keep the plan until the next `refactorize`.

        PARDISO releases L and U and keeps its ordering and symbolic
        analysis, and rslab its numeric factor and keeps its symbolic analysis;
        `solve`, `solve_counted` and `apply` then raise until
        `refactorize` factorizes new values. Sparse Cholesky and UMFPACK keep
        their factors. The pieces' pattern goes too, so a held handle does not
        keep its last operator's pieces alive: the next `refactorize` assembles
        (sums) into a new matrix and copies its values in. Waits for a running
        solve or refactorization.

        Raises:
            RuntimeError: The handle was freed.
        """
        with self._lock:
            self._live()
            cast("Factors", self._factors).release()
            self._pattern = None
            if self._rule is not None:
                self._rule.end_chain(released=True)

    @property
    def released(self) -> bool:
        """Whether its factors were released and not factorized since."""
        factors = self._factors
        return factors is not None and factors.released

    def note_release(self, *, base_bytes: int, budget_bytes: int) -> None:
        """A cache walk releases this handle's factors for ``retain_memory``.

        The next refactorized step's record carries the two numbers.
        """
        self._release_note = {"base_bytes": base_bytes, "budget_bytes": budget_bytes}

    def _check_solvable(self) -> None:
        """Refuse a handle whose factors were released; under the lock."""
        if self._factors is not None and self._factors.released:
            raise RuntimeError(
                "This direct handle's factors were released: refactorize it "
                "before solving."
            )

    def _refactorizing_at(self, frequency: float | None) -> None:
        """Hold the frequency of the refactorization under way; under the lock."""
        self._frequency = frequency

    def _hold_stop_norm(self, stop: tuple[Any, np.ndarray] | None) -> None:
        r"""Hold the held values' stop norm ``(T, d)``, if any; under the lock.

        Reused-factor GMRES then stops on :math:`\|T (d \circ r)\|` of its
        preconditioned residual :math:`r` on the free DOFs;
        without one, on :math:`\|r\|`.
        """
        if stop is None:
            self._stop = None
            return
        T, d = stop
        rows = np.flatnonzero(self._free)
        if T.shape[1] != len(rows) or len(d) != len(rows):
            raise ValueError(
                f"A stop norm of {T.shape[1]} columns for {len(rows)} free DOFs."
            )
        self._stop = StopNorm(T, np.asarray(d), rows)

    def _reuse_pays(self) -> bool:
        """The rule's gate (`AmortizedRule.pays`); tests force it."""
        return self._rule is not None and self._rule.pays()

    def _new_values(
        self, write: Callable[[ngs.BaseMatrix], None], same: Callable[[], bool]
    ) -> None:
        """Write the held matrix and factorize it on the plan; under the lock.

        Or only write it, when the rule reuses the held factors: PARDISO's
        own copy of the values stays the factored matrix's. Values equal to
        the held ones (``same()``: the same design again, a backward taking
        its plan back) are no new step and are not written: the step in
        progress goes on, on the factors it solves with, and the step reads
        ``held`` (``same design``): it refactorized nothing.
        """
        matrix = self._live()
        self._norm_a = None
        # a live handle holds its factors (`_release` drops them)
        factors = cast("Factors", self._factors)
        rule = self._rule
        # the same design is no new step when the held values can be solved
        # with: factors made from them, or reused ones (GMRES on the held
        # matrix). After a reused write and `release_factors` the factors are
        # an older design's: the values are written again and refactorized.
        solvable = self._factors_hold_values or (rule is not None and rule.reusing)
        if rule is not None and not factors.released and solvable and same():
            self._stepped("held", SAME_DESIGN)
            return
        if rule is not None and rule.next_step(
            frequency=self._frequency,
            held=not factors.released,
            pays=self._reuse_pays,
        ):
            write(matrix)
            self._factors_hold_values = False
            self._stepped("reused", None)
            return
        factors.new_values(matrix, write)
        self._factors_hold_values = True
        if rule is not None:
            rule.refactorized(self._frequency)
        self._stepped("refactorized", None if rule is None else rule.reason)

    def _stepped(self, action: str, reason: str | None) -> None:
        """Hold the step's action, reason and its numbers; under the lock."""
        details: dict[str, float] = {}
        rule = self._rule
        if reason == GATE and rule is not None and rule.ratio is not None:
            details = {"ratio": rule.ratio, "first_iterations": rule.first_iterations}
        elif reason == RELEASED:
            details = self._release_note
        self._release_note = {}
        self.last_action, self.last_reason, self.last_details = action, reason, details

    def _new_plan(self, matrix: ngs.BaseMatrix, freedofs: ngs.BitArray | None) -> None:
        """Factorize ``matrix`` anew and hold it; under the lock.

        Factors before it holds anything: a failure leaves the handle as it was.
        """
        factors = self._factor(matrix, freedofs)
        self._matrix, self._solver, self._factors = matrix, factors.inverse, factors
        self._norm_a = None
        self._factors_hold_values = True
        if self._rule is not None:
            self._rule.end_chain()
            self._rule.model_ratio = factors.model_ratio()
            self._rule.above_floor = factors.above_floor()
        self._stepped("factorized", FIRST)

    @classmethod
    def _admit(cls, symmetry: Symmetry, *, is_complex: bool) -> None:
        """Every symmetry: L D L^T when A^T = A, LU otherwise (`_factor`)."""

    @property
    def _inverse(self):
        return self._solver

    def _refines(self) -> bool:
        """Whether the factors' solves are refined (`Factors.refine`)."""
        return bool(getattr(self._factors, "refine", False))

    def _backward_error(self, matrix: Any, b: Any, x: Any) -> float:
        r"""`backward_error` of :math:`x = A^{-1} b` on ``matrix``; under the lock."""
        return backward_error(matrix, b, x, free=self._free, norm_a=self._norm())

    def _norm(self) -> float:
        r""":math:`\|A\|_\infty` of the live matrix, over the free DOFs (cached)."""
        if self._norm_a is None:
            self._norm_a = _infinity_norm(self._live(), self._free)
        return self._norm_a

    def _refine(self, b: Any, x: Any) -> int:
        r"""Refine a block of one column :math:`x = A^{-1} b`; under the lock.

        Returns the steps taken: 0 on factors that are not refined, or a
        column at most `REFINEMENT_FLOOR`.
        """
        if not self._refines():
            return 0
        matrix = self._live()
        if self._backward_error(matrix, b, x) <= REFINEMENT_FLOOR:
            return 0
        return refine_column(
            self._solver, matrix, b, x, free=self._free, norm_a=self._norm()
        )

    def _refine_block(self, B: np.ndarray, X: np.ndarray) -> np.ndarray:
        r"""Refine the solve block :math:`X = A^{-1} B` (the module docstring).

        Under the lock, ``X`` as ``_map`` returned it. Left as is when every
        column's backward error is at most `REFINEMENT_FLOOR`; otherwise every
        column is refined to :math:`u` (`refine_column`).
        """
        cols, flat = self._columns(B)
        out = X[:, None] if flat else X
        matrix = self._live()
        b, x = matrix.CreateColVector(), matrix.CreateRowVector()
        layout = self.layout

        def load(j: int) -> None:
            b.FV().NumPy()[:] = cols[:, j]
            x.FV().NumPy()[:] = out[:, j]
            layout.mark_load(b)
            layout.mark_state(x)

        worst = 0.0
        for j in range(cols.shape[1]):
            load(j)
            worst = max(worst, self._backward_error(matrix, b, x))
        if worst <= REFINEMENT_FLOOR:
            return X
        for j in range(cols.shape[1]):
            load(j)
            refine_column(
                self._solver, matrix, b, x, free=self._free, norm_a=self._norm()
            )
            out[:, j] = x.FV().NumPy()
        return X

    def _inverse_map(
        self,
        B: np.ndarray,
        tolerance: float | None,
        x0: np.ndarray | None = None,  # noqa: ARG002
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        """The direct solve, or GMRES on reused factors (see the class docstring).

        ``x0`` is ignored. Returns each column's iterations on a reused
        step, ``()`` on a direct one.
        """
        rule = self._rule
        # the rule's counters are read and written with the solve they count
        with self._lock:
            if rule is not None and rule.reusing:
                return self._reused_map(rule, B, tolerance)
            X = self._map(lambda _: self._solver, B)
            if self._refines():
                X = self._refine_block(B, X)
            if rule is not None:
                rule.solved_direct(1 if B.ndim == 1 else B.shape[1])
            return X, ()

    def _reused_map(
        self, rule: AmortizedRule, B: np.ndarray, tolerance: float | None
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        """Each column by `Gmres` on the held matrix, preconditioned by the factors.

        Each stops at `REUSED_TOLERANCE` times ``tolerance`` (``None``: the
        prepared one) relative to its preconditioned load, within the rule's
        cap, both measured in the held values' stop norm when they have one
        (`_hold_stop_norm`). A column that does not refactorizes at the held
        matrix, and it and the later ones are solved direct (counted 0
        iterations after it).
        """
        tight = REUSED_TOLERANCE * (self.tolerance if tolerance is None else tolerance)
        cols, flat = self._columns(B)
        out = np.zeros(cols.shape, dtype=np.complex128 if self._complex else float)
        counts: list[int] = []
        with self._lock:
            matrix = self._live()
            b, x = matrix.CreateColVector(), matrix.CreateRowVector()
            for j in range(cols.shape[1]):
                b.FV().NumPy()[:] = cols[:, j]
                if not rule.reusing:
                    x.data = self._solver * b
                    self._refine(b, x)
                    rule.solved_direct(1)
                    counts.append(0)
                    out[:, j] = x.FV().NumPy()
                    continue
                solver = Gmres(
                    matrix,
                    self._solver,
                    tol=tight,
                    maxiter=rule.cap,
                    stop_norm=self._stop,
                )
                solver.Solve(rhs=b, sol=x, initialize=True)
                its = int(solver.iterations)  # ty: ignore[unresolved-attribute]
                counts.append(its)
                # in the stop norm's coordinates, when the values have one
                residuals = solver.residuals  # ty: ignore[unresolved-attribute]
                if not residuals or residuals[-1] <= tight * residuals[0]:
                    rule.solved_reused(1, its)
                else:
                    # capped: the column counts once, as the direct one below
                    self._refactorize_held(rule)
                    x.data = self._solver * b
                    self._refine(b, x)
                    rule.solved_direct(1)
                out[:, j] = x.FV().NumPy()
        return (out[:, 0] if flat else out), tuple(counts)

    def _refactorize_held(self, rule: AmortizedRule) -> None:
        """Factorize the held matrix's values (the new design); under the lock."""
        self._norm_a = None
        cast("Factors", self._factors).new_values(self._live(), lambda _: None)
        self._factors_hold_values = True
        rule.refactorized(self._frequency)
        self._stepped("reused, capped, refactorized", rule.reason)

    @property
    def nbytes(self) -> int:
        """Host memory of the matrix and the factors, in bytes.

        PARDISO's factors count the gather index once built (at the first
        `refactorize`). The pieces' pattern, which kept fixed parts and pieces
        may hold too, is in `shared`.
        """
        # read once, without the lock: a cache walk must not wait for a
        # factorization, and a concurrent free gives 0 or the old count
        matrix, factors = self._matrix, self._factors
        if factors is None or matrix is None:
            return 0
        return host_bytes(matrix) + factors.nbytes

    @property
    def factor_bytes(self) -> int:
        """The bytes of `nbytes` that `release_factors` frees."""
        factors = self._factors
        return 0 if factors is None else factors.factor_bytes

    def _release(self) -> None:
        """Drop the factors; under the lock."""
        self._factors = None


class ComplexGeneralHandle:
    r"""LU of a general complex SciPy matrix, solved through its real embedding.

    NGSolve builds a complex sparse matrix from COO data in no Python
    signature, so :math:`A = R + iI` is factored as the real matrix
    :math:`\begin{pmatrix} R & -I \\ I & R \end{pmatrix}` by a `DirectHandle`
    (PARDISO unsymmetric or UMFPACK). Its transpose is the embedding of
    :math:`A^H`, so :math:`A^T y = b` is :math:`A^H \bar y = \bar b`: a
    transposed solve on the same factors.
    """

    kind = "direct"
    symmetry: Symmetry = "general"

    def __init__(self, coo: sp.coo_array) -> None:
        real, imag = coo.real, coo.imag
        embedded = sp.bmat([[real, -imag], [imag, real]], format="coo")
        self.ndof = coo.shape[0]
        self._handle = DirectHandle.from_scipy(embedded, general=True)

    def solve(self, B: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        """``A X = B`` (``transpose``: ``A^T X = B``), complex or real ``B``."""
        B = np.asarray(B)
        if transpose:
            B = np.conj(B)
        stacked = np.concatenate([B.real, B.imag], axis=0)
        X = self._handle.solve(stacked, transpose=transpose)
        X = X[: self.ndof] + 1j * X[self.ndof :]
        return np.conj(X) if transpose else X

    def free(self) -> None:
        """Free the factors."""
        self._handle.free()
