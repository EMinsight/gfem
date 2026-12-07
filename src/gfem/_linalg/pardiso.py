"""gfem's MKL PARDISO inverse type, with gfem's flags (the ``mkl`` extra).

NGSolve's MKL PARDISO wrapper reads its flags from the matrix it factors
(``inverse_flags``). A matrix NGSolve builds itself, such as BDDC's coarse
(wirebasket) matrix, carries none, so the wrapper's defaults would factor it
as unsymmetric LU with minimum degree and up to 16 refinement steps. gfem
registers a subclass that applies `PARDISO_FLAGS` itself, under two inverse
names: one symmetric, one for general operators (without ``symmetric``).
`pardiso_inverse` gives the name to pass as ``inverse=``. NGSolve's own
``"pardiso"`` name is never used for them.

Every call of the subclass runs with the calling thread's Intel OpenMP block
time at 0 and sets the previous value back after it. NGSolve's wrapper
suspends the TaskManager only during the call; at the default block time
(200 ms) MKL's OpenMP threads then busy-wait on the cores the TaskManager
resumes on. libiomp5 is only ever the copy MKL already loaded: without it
(another MKL threading layer, or no MKL), the call is left as it is.

A handle runs on the thread count of its analysis (phases 11-13). NGSolve's
wrapper sets MKL's thread count to the caller's TaskManager's at every call
(1 outside one), and once a solve runs on fewer threads than the analysis,
MKL solves that handle sequentially for good. The subclass records
``GetNumThreads()`` at each analysis and runs the handle's other phases
(refactorizations, solves) on it: it makes the wrapper's ``pardiso`` call
itself, with ``MKL_Set_Num_Threads_Local`` set to that count and the
TaskManager suspended. Without the wrapper's private symbols or fields, the
call is NGSolve's, on the caller's count.

`PardisoFactors` refactorizes a direct handle's wrapper on its analysis: it
gathers the new values straight into the wrapper's buffer and runs phase 22,
or calls ``Update()`` when it cannot read the wrapper's private fields.
It can also release the factors (L and U) and keep the analysis: the next
refactorization runs phase 22 on the kept ordering and symbolic
factorization. MKL does not refuse a solve on released factors (it returns
NaN, or the old factors' solution, with error 0), so the release is gfem's
flag (`PardisoFactors.released`), which the handle reads before any solve.

A BDDC handle that sets its preconditioner up again at every refactorization
(`gfem._linalg.bddc.BddcHandle`) factors a coarse (wirebasket) matrix whose
sparsity pattern never changes. Under `keeping_analyses`, a coarse wrapper
that is dropped releases its factors (phase 0) and hands its analysis, with
its buffers and the index that gathers the matrix's values into them, to the
handle's `CoarseAnalyses`; the next wrapper whose matrix has the same pattern
and thread count adopts it, gathers the new values and runs the numeric
factorization (phase 22) alone, skipping NGSolve's CSR extraction, the
reordering and the symbolic factorization. A wrapper whose gather index
cannot be built and checked is never pooled and runs as NGSolve's does.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import os
import sys
import threading
from collections.abc import Callable, Generator
from typing import Any, ClassVar

import ngsolve as ngs
import numpy as np

# ngsolve does not re-export SuspendTaskManager: NGSolve's own MKL PARDISO
# wrapper (ngsolve.solvers.mkl_pardiso) imports it from pyngcore too
from pyngcore import SuspendTaskManager

from gfem._linalg import Symmetry
from gfem._linalg.base import equals_its_transpose, host_bytes
from gfem._linalg.factor_reuse import PARDISO_FLOOR_MFLOP, pardiso_ratio

#: gfem's flags for NGSolve's MKL PARDISO wrapper: MKL's OpenMP parallel METIS
#: ordering (the same nested dissection and fill as serial METIS, with a
#: faster analysis, phase 11, at 2-4 threads), the symmetric matrix type
#: (gfem stores the full matrix, so NGSolve would otherwise factor it as
#: unsymmetric LU, with twice the fill), and refinement 0: none unless a
#: pivot was perturbed (``iparm[13] > 0``), then two steps per solve.
#: NGSolve's wrapper asks for up to 16 refinement steps with no
#: backward-error stop: they stagnate without lowering the residual and make
#: a solve cost about 4.5 substitutions instead of one. 0 is MKL's default.
#: iparm(10) = 16: perturb a pivot only below 1e-16 ‖A‖, not NGSolve's
#: 1e-13; a perturbed pivot triggers MKL's two refinement steps, which break
#: A^T = A in the solution near the low-frequency floor.
#: iparm(19) = -1: MKL reports the factorization's Mflop in iparm[18], a
#: count the factor-reuse rule reads (`PardisoFactors.model_ratio`).
PARDISO_FLAGS = {
    "ordering": "parallel_metis",
    "symmetric": True,
    "refinement": 0,
    "iparm9": 16,
    "iparm18": -1,
}
#: The inverse name of gfem's PARDISO with `PARDISO_FLAGS` (``A^T = A``).
SYMMETRIC = "gfem_pardiso"
#: The inverse name of gfem's PARDISO for a general operator: `PARDISO_FLAGS`
#: without ``symmetric`` (LU).
GENERAL = "gfem_pardiso_general"


@functools.cache
def pardiso_available() -> bool:
    """Whether NGSolve found MKL PARDISO in a pip ``mkl`` (the ``mkl`` extra).

    Reads private attributes of NGSolve's wrapper: if they are missing (another
    NGSolve version), gfem's solvers stay sparse Cholesky.
    """
    try:
        from ngsolve.solvers import mkl_pardiso
    except ImportError:
        return False
    return (
        getattr(mkl_pardiso, "_pardiso", None) is not None
        and getattr(mkl_pardiso, "_mkl_free_buffers", None) is not None
    )


def pardiso_inverse(symmetry: Symmetry, *, is_complex: bool) -> str | None:
    """The PARDISO inverse name for an operator of ``symmetry``, or ``None``.

    `SYMMETRIC` when the operator has ``A^T = A`` (`equals_its_transpose`),
    `GENERAL` otherwise (a complex Hermitian or a general operator); ``None``
    without MKL PARDISO (`pardiso_available`). The type is registered on
    first use.
    """
    if not pardiso_available():
        return None
    _register()
    return (
        SYMMETRIC if equals_its_transpose(symmetry, is_complex=is_complex) else GENERAL
    )


@functools.cache
def _register() -> None:
    """Register gfem's PARDISO inverse types with NGSolve, once."""
    from ngsolve.solvers.mkl_pardiso import MKLPardiso

    class GfemPardiso(MKLPardiso):
        """NGSolve's MKL PARDISO wrapper with `PARDISO_FLAGS`.

        Its calls run at OpenMP block time 0, and every phase after an
        analysis on the analysis's thread count (see the module docstring).
        """

        flags: ClassVar[dict[str, Any]] = PARDISO_FLAGS

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._apply_flags(self.flags)
            #: The pool of the `keeping_analyses` context this wrapper was
            #: made in, or ``None``.
            self._gfem_pool = _current_pool()
            self._gfem_key: _PatternKey | None = None
            self._gfem_gather: np.ndarray | None = None
            #: Phase 22 is owed after an adopted analysis, in place of the
            #: factorization an analysis of this wrapper's own would have run.
            self._gfem_owes_factor = False

        def Analyze(self) -> None:  # noqa: N802 - NGSolve's name
            pool = self._gfem_pool
            if pool is None:
                super().Analyze()
                return
            self._gfem_key = self._gfem_gather = None
            if not self._gfem_adopt(pool):
                super().Analyze()
                self._gfem_index()

        def Factor(self) -> None:  # noqa: N802 - NGSolve's name
            if not self._gfem_owes_factor:
                super().Factor()
                return
            self._gfem_owes_factor = False
            self._call_pardiso(22)

        def __del__(self) -> None:
            if not self._gfem_hand_over():
                super().__del__()

        def _gfem_adopt(self, pool: CoarseAnalyses) -> bool:
            """Take the pool's analysis of this matrix's pattern; whether it had one.

            Gathers the matrix's values into the adopted buffer and owes the
            numeric factorization (`Factor`). Never raises.
            """
            kept = None
            try:
                matrix = self.GetInnerMatrix()
                key = _PatternKey.of(self, matrix)
                kept = pool.take(key, max(1, ngs.GetNumThreads()))
                if kept is None:
                    return False
                values = np.asarray(matrix.CSR()[0])  # ty: ignore[unresolved-attribute]
                np.take(values, kept.gather, out=kept.state["_data_np"], mode="clip")
                if hasattr(self, "_data_np"):
                    self._release()  # an analysis of this wrapper's own
                for name, value in kept.state.items():
                    setattr(self, name, value)
                self._error[0] = 0  # ty: ignore[unresolved-attribute]
            except Exception:  # noqa: BLE001 - analyse afresh instead
                if kept is not None:
                    _release_state(kept.state)
                return False
            self._gfem_key, self._gfem_gather = key, kept.gather
            self._gfem_owes_factor = True
            self._is_first_factor_call = False
            return True

        def _gfem_index(self) -> None:
            """Build and check the gather index of this analysis, for the pool.

            Leaves the wrapper unpooled (no index) on any mismatch. Never raises.
            """
            try:
                matrix = self.GetInnerMatrix()
                if self._n[0] <= 0 or self._error[0] != 0:  # ty: ignore[unresolved-attribute]
                    return
                key = _PatternKey.of(self, matrix)
                gather = _gather_index(self, matrix)
            except Exception:  # noqa: BLE001 - no index: never pooled
                return
            if gather is not None:
                self._gfem_key, self._gfem_gather = key, gather

        def _gfem_hand_over(self) -> bool:
            """Give the analysis to the pool, factors released; whether it did.

            Only a wrapper with a checked gather index whose last PARDISO call
            succeeded and whose pool is open hands over. Never raises.
            """
            pool = getattr(self, "_gfem_pool", None)
            key = getattr(self, "_gfem_key", None)
            gather = getattr(self, "_gfem_gather", None)
            if pool is None or key is None or gather is None or pool.closed:
                return False
            try:
                if self._error[0] != 0:  # ty: ignore[unresolved-attribute]
                    return False
                self._call_pardiso(0)
                free = getattr(_mkl_pardiso(), "_mkl_free_buffers", None)
                if free is not None:
                    free()
                state = {name: getattr(self, name) for name in _KEPT}
            except Exception:  # noqa: BLE001 - release the ordinary way
                return False
            self._gfem_key = self._gfem_gather = None
            if pool.give(_Kept(key, gather, state)):
                return True
            _release_state(state)
            return True

        def _call_pardiso(self, phase: int) -> None:
            # PARDISO refuses an empty matrix: a coarse problem whose DOFs
            # are all fixed has nothing to factor or solve
            if self._n[0] <= 0:  # ty: ignore[unresolved-attribute]
                return
            if phase in _ANALYSIS_PHASES:
                self._gfem_threads = max(1, ngs.GetNumThreads())
            threads = getattr(self, "_gfem_threads", None)
            with _block_time_zero():
                if (
                    phase in _ANALYSIS_PHASES
                    or threads is None
                    or not _call_on_threads(self, phase, threads)
                ):
                    super()._call_pardiso(phase)

    class GfemPardisoGeneral(GfemPardiso):
        """gfem's PARDISO for a general operator: unsymmetric LU."""

        flags: ClassVar[dict[str, Any]] = {
            k: v for k, v in PARDISO_FLAGS.items() if k != "symmetric"
        }

    ngs.la.RegisterInverseType(SYMMETRIC, GfemPardiso)
    ngs.la.RegisterInverseType(GENERAL, GfemPardisoGeneral)


# --- A handle's thread count ---------------------------------------------------------

#: The PARDISO phases that start with the analysis (reordering and symbolic
#: factorization): the thread count they run on is the handle's.
_ANALYSIS_PHASES = frozenset({11, 12, 13})
#: The fields of NGSolve's wrapper it passes to ``pardiso``, in argument
#: order (``pt`` to ``error``); ``None`` is ``perm``, passed as null.
_ARGUMENTS = (
    "_pt",
    "_maxfct",
    "_mnum",
    "_matrixtype",
    "_phase",
    "_n",
    "_data",
    "_indptr",
    "_indices",
    None,
    "_nrhs",
    "_params",
    "_msglevel",
    "_b",
    "_x",
    "_error",
)


def _call_on_threads(solver: Any, phase: int, threads: int) -> bool:
    """Run PARDISO ``phase`` of ``solver`` with MKL on ``threads`` threads.

    The same call as NGSolve's ``MKLPardiso._call_pardiso``, with MKL's
    thread count set to ``threads`` instead of the caller's TaskManager's
    (``GetNumThreads()``), and the TaskManager suspended. Both are set back
    after the call, also when it raises.

    Returns:
        ``False``, having called nothing, when NGSolve's wrapper lacks
        ``_pardiso``, ``_mkl_set_num_threads_local`` or one of the fields
        it passes; ``True`` once the call ran.

    Raises:
        RuntimeError: PARDISO reported an error, as NGSolve's call raises.
    """
    from ngsolve.solvers import mkl_pardiso

    call = getattr(mkl_pardiso, "_pardiso", None)
    set_threads = getattr(mkl_pardiso, "_mkl_set_num_threads_local", None)
    if call is None or set_threads is None:
        return False
    null = ctypes.c_void_p(0)
    try:
        solver._phase[0] = phase  # noqa: SLF001
        arguments = [
            null if name is None else getattr(solver, name) for name in _ARGUMENTS
        ]
        error = solver._error  # noqa: SLF001
    except (AttributeError, TypeError):
        return False
    previous = set_threads(threads)
    suspend = SuspendTaskManager()
    try:
        call(*arguments)
    finally:
        del suspend
        set_threads(previous)
    if error[0] != 0:
        raise RuntimeError(f"MKL Pardiso error in phase {phase}: {error[0]}")
    return True


# --- Refactorizing a handle's wrapper ------------------------------------------------


def factor_nonzeros(reported: int, factor_kib: int, *, entry_bytes: int = 16) -> int:
    """The factors' nonzeros from PARDISO's int32 ``iparm[17]``.

    Read unsigned (it passes 2^31 near 2.5M DOF), then raised by the
    multiple of 2^32 that the factor memory ``factor_kib`` (``iparm[16]``)
    allows at ``entry_bytes`` or more per entry (16 complex, 8 real).
    """
    count = reported % 2**32
    most = 1024 * factor_kib // entry_bytes
    return count + max(0, (most - count) // 2**32) * 2**32


class PardisoFactors:
    """A PARDISO inverse of a direct handle, refactorized on its own plan.

    New values are gathered straight into the wrapper's buffer, and PARDISO
    runs its numeric factorization (phase 22) on the analysis it has. The
    gather index is built at the first refactorization, so an inverse
    factored once never builds it; a wrapper gfem cannot gather into (one
    without the private attributes this reads, or another buffer order)
    refactorizes by NGSolve's ``Update()``. Works on any NGSolve
    ``MKLPardiso``, not only gfem's registered types.

    `release` drops L and U (phase 0) and keeps the analysis, the held
    matrix's wrapper buffers and the gather index; `new_values` factorizes
    on them again.

    Holds no lock: its handle calls it under its own.
    """

    def __init__(
        self,
        inverse: Any,
        free: np.ndarray,
        *,
        is_complex: bool = True,
        refine: bool = False,
    ) -> None:
        """Hold ``inverse``, factored on the matrix's ``free`` rows and columns.

        ``is_complex``: whether its entries are complex (16 B) or real (8 B).
        ``refine`` marks factors whose solves a direct handle refines
        (`gfem._linalg.direct.refine_column`).
        """
        #: The inverse a solve applies.
        self.inverse = inverse
        self.refine = refine
        self._free = free
        #: Built at the first `new_values` (`_built`); ``None`` once built
        #: refactorizes by ``Update()``.
        self._gather: np.ndarray | None = None
        self._built = False
        #: The factors were released (`release`): nothing may solve on them
        #: until `new_values` factorizes again.
        self.released = False
        # the plan's counts, read once after its analysis and factorization:
        # Mflop (iparm[18], unsigned; it would wrap only past about 2e15
        # flop, 46x the 2.49M-DOF bend, which is not handled), the factors'
        # nonzeros and the analysis's thread count
        params = getattr(inverse, "_params", None)
        entry = 16 if is_complex else 8
        self._mflop = 0 if params is None else int(params[18]) % 2**32
        self._nonzeros = (
            0
            if params is None
            else factor_nonzeros(int(params[17]), int(params[16]), entry_bytes=entry)
        )
        self._threads = int(
            getattr(inverse, "_gfem_threads", None) or max(1, ngs.GetNumThreads())
        )

    def model_ratio(self) -> float:
        """One refactorization over one direct column, from the plan's counts."""
        return pardiso_ratio(self._mflop, self._nonzeros, self._threads)

    def above_floor(self) -> bool:
        """Whether the plan factorizes at least `PARDISO_FLOOR_MFLOP` Mflop."""
        return self._mflop >= PARDISO_FLOOR_MFLOP

    def release(self) -> None:
        """Drop L and U and keep the analysis (PARDISO phase 0, ``mnum`` 1).

        Then frees MKL's buffers. A wrapper without the phase call keeps its
        factors (and `released` stays ``False``); releasing twice does
        nothing.
        """
        if self.released or not hasattr(self.inverse, "_call_pardiso"):
            return
        self.inverse._call_pardiso(0)  # noqa: SLF001
        self.released = True
        from ngsolve.solvers import mkl_pardiso

        free_buffers = getattr(mkl_pardiso, "_mkl_free_buffers", None)
        if free_buffers is not None:
            free_buffers()

    def new_values(self, matrix: Any, write: Callable[[Any], None]) -> None:
        """``write(matrix)``, then factorize its new values on the plan.

        The first call builds the gather index, before the values change:
        the wrapper's buffer then holds the factored matrix's free upper
        triangle, which the index is checked against.
        """
        if not self._built:
            self._gather = self._gather_index(matrix)
            self._built = True
        write(matrix)
        if self._gather is None:
            # NGSolve's Factor runs phase 22 too: released factors are refilled
            self.inverse.Update()
        else:
            # the index is in range (checked when built); "clip" writes
            # straight into the buffer, "raise" through a temporary copy
            buffer = self.inverse._data_np  # noqa: SLF001
            values = np.asarray(matrix.CSR()[0])
            np.take(values, self._gather, out=buffer, mode="clip")
            self.inverse._call_pardiso(22)  # noqa: SLF001
        self.released = False

    @property
    def nbytes(self) -> int:
        """Host memory of the factors and the gather index, in bytes.

        The gather index counts once built (at the first `new_values`).
        Released factors (`released`) count PARDISO's permanent memory
        alone: MKL keeps reporting the old factor size after the release.
        """
        factors = host_bytes(self.inverse)
        params = getattr(self.inverse, "_params", None)
        if not factors and params is not None:
            # NGSolve's PARDISO wrapper reports no memory: take PARDISO's own
            # permanent (iparm[15]) and factor (iparm[16]) memory, in KiB
            factors = 1024 * (
                int(params[15]) + (0 if self.released else int(params[16]))
            )
        return factors + (0 if self._gather is None else self._gather.nbytes)

    @property
    def factor_bytes(self) -> int:
        """The bytes of `nbytes` that `release` frees: L and U.

        0 once released, and for a wrapper that reports its own memory, which
        a release leaves as it was.
        """
        params = getattr(self.inverse, "_params", None)
        if self.released or params is None or host_bytes(self.inverse):
            return 0
        return 1024 * int(params[16])

    def _gather_index(self, matrix: Any) -> np.ndarray | None:
        """Where PARDISO's buffer reads ``matrix``'s values, or ``None``.

        NGSolve's wrapper factors the free-row, free-column upper triangle in
        CSR order (its ``get_csr``): these are that triangle's positions in
        the matrix's value vector. Checked once against the wrapper's buffer
        of the factored values; ``None`` (refactorize by ``Update()``) on a
        mismatch, for a wrapper without ``_data_np`` and ``_call_pardiso``,
        or when reading the matrix or the wrapper fails: it never raises.
        """
        try:
            return self._checked_gather_index(matrix)
        except Exception:  # noqa: BLE001 - any failure falls back to Update()
            return None

    def _checked_gather_index(self, matrix: Any) -> np.ndarray | None:
        buffer = getattr(self.inverse, "_data_np", None)
        if not isinstance(buffer, np.ndarray) or not hasattr(
            self.inverse, "_call_pardiso"
        ):
            return None
        data, cols, rowptr = matrix.CSR()
        cols = np.asarray(cols).astype(np.int64)
        rowptr = np.asarray(rowptr).astype(np.int64)
        rows = np.repeat(np.arange(matrix.height), np.diff(rowptr))
        free = self._free
        index = np.flatnonzero(free[rows] & free[cols] & (cols >= rows))
        index = index.astype(np.int32 if len(cols) < 2**31 else np.int64)
        if index.size != buffer.size or not np.array_equal(
            np.asarray(data)[index], buffer
        ):
            return None
        return index


# --- Keeping a coarse analysis across set-ups ----------------------------------------

#: The fields of a wrapper's analysis a successor needs for phases 22, 33 and -1
#: (``_data`` to ``_x`` are the ctypes views of the ``*_np`` buffers; ``_csr_mat``
#: keeps the index view alive).
_KEPT = (
    "_pt",
    "_maxfct",
    "_mnum",
    "_matrixtype",
    "_n",
    "_params",
    "_msglevel",
    "_error",
    "_nrhs",
    "_data_np",
    "_indices_np",
    "_indptr_np",
    "_b_np",
    "_x_np",
    "_data",
    "_indices",
    "_indptr",
    "_b",
    "_x",
    "_csr_mat",
    "_gfem_threads",
)


def _mkl_pardiso() -> Any:
    from ngsolve.solvers import mkl_pardiso

    return mkl_pardiso


class _PatternKey:
    """What fixes a wrapper's analysis: the matrix's pattern and PARDISO's type.

    Holds copies of the CSR index arrays, compared exactly.
    """

    def __init__(self, meta: tuple, indptr: np.ndarray, indices: np.ndarray) -> None:
        self._meta = meta
        self._indptr = indptr
        self._indices = indices

    @classmethod
    def of(cls, solver: Any, matrix: Any) -> _PatternKey:
        """The key of ``solver``'s inner ``matrix``."""
        _, cols, rowptr = matrix.CSR()
        cols = np.array(cols)
        meta = (
            matrix.height,
            matrix.width,
            len(cols),
            bool(solver.is_complex),
            bool(solver._force_symmetric),  # noqa: SLF001
            bool(solver.is_symmetric.is_true),
            bool(solver.is_symmetric_storage),
        )
        return cls(meta, np.array(rowptr), cols)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _PatternKey)
            and self._meta == other._meta
            and np.array_equal(self._indptr, other._indptr)
            and np.array_equal(self._indices, other._indices)
        )

    __hash__ = None  # type: ignore[assignment]


def _gather_index(solver: Any, matrix: Any) -> np.ndarray | None:
    """Where the wrapper's buffer reads ``matrix``'s values, or ``None``.

    Follows NGSolve's ``get_csr``: the whole matrix when it is factored
    unsymmetric; its upper triangle in CSR order when it is symmetric and
    stored in full; the transpose of the stored triangle when the storage is
    symmetric. The index is checked against the wrapper's buffer, exactly:
    both hold the same values, copied.
    """
    buffer = solver._data_np  # noqa: SLF001
    values, cols, rowptr = matrix.CSR()
    values = np.asarray(values)
    cols = np.asarray(cols).astype(np.int64)
    rows = np.repeat(
        np.arange(matrix.height), np.diff(np.asarray(rowptr).astype(np.int64))
    )
    if not (solver.is_symmetric.is_true or solver._force_symmetric):  # noqa: SLF001
        index = np.arange(len(cols))
    elif solver.is_symmetric_storage:
        index = np.lexsort((rows, cols))
    else:
        index = np.flatnonzero(cols >= rows)
    index = index.astype(np.int32 if len(cols) < 2**31 else np.int64)
    if index.size != buffer.size or not np.array_equal(values[index], buffer):
        return None
    return index


class _Kept:
    """One kept analysis: its key, gather index and wrapper state."""

    def __init__(self, key: _PatternKey, gather: np.ndarray, state: dict) -> None:
        self.key = key
        self.gather = gather
        self.state = state


def _release_state(state: dict) -> None:
    """Free a kept analysis (PARDISO phase -1), as NGSolve's wrapper does."""
    module = _mkl_pardiso()
    call = getattr(module, "_pardiso", None)
    if call is None:
        return
    try:
        phase = (ctypes.c_int * 1)(-1)
        null = ctypes.c_void_p(0)
        with module._mkl_threads():  # noqa: SLF001
            call(
                state["_pt"],
                state["_maxfct"],
                state["_mnum"],
                state["_matrixtype"],
                phase,
                state["_n"],
                null,
                state["_indptr"],
                state["_indices"],
                null,
                state["_nrhs"],
                state["_params"],
                state["_msglevel"],
                null,
                null,
                state["_error"],
            )
    except Exception:  # noqa: BLE001, S110 - a failed release leaves nothing to do
        pass


class CoarseAnalyses:
    """The PARDISO analyses a BDDC handle keeps between its set-ups.

    Holds at most one analysis per pattern key (`_PatternKey`), with the
    factors released. A handle fills it through the wrappers dropped under
    `keeping_analyses` and empties it with `clear`. Take and give run under
    the handle's lock; the pool's own lock only guards a wrapper dropped by
    a collector on another thread, and `give` never waits on it.
    """

    def __init__(self) -> None:
        self._kept: list[_Kept] = []
        self._lock = threading.Lock()
        #: Set by `clear`: later wrappers release their analysis themselves.
        self.closed = False

    def __len__(self) -> int:
        return len(self._kept)

    def take(self, key: _PatternKey, threads: int) -> _Kept | None:
        """Remove and return the analysis of ``key`` made on ``threads``, if kept."""
        with self._lock:
            for kept in self._kept:
                if kept.key == key and kept.state["_gfem_threads"] == threads:
                    self._kept.remove(kept)
                    return kept
        return None

    def give(self, kept: _Kept) -> bool:
        """Keep ``kept``, freeing an older analysis of its key.

        ``False``, keeping nothing, if closed or if the lock is held: a
        wrapper collected while this thread holds it (a collection started
        inside `take` or `give`) must not wait on it.
        """
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self.closed:
                return False
            older = [k for k in self._kept if k.key == kept.key]
            self._kept = [k for k in self._kept if k not in older]
            self._kept.append(kept)
        finally:
            self._lock.release()
        for k in older:
            _release_state(k.state)
        return True

    def clear(self) -> None:
        """Free every kept analysis (phase -1) and MKL's buffers; no more are kept."""
        with self._lock:
            self.closed = True
            kept, self._kept = self._kept, []
        for k in kept:
            _release_state(k.state)
        if kept:
            free = getattr(_mkl_pardiso(), "_mkl_free_buffers", None)
            if free is not None:
                free()


_ACTIVE = threading.local()


def _current_pool() -> CoarseAnalyses | None:
    return getattr(_ACTIVE, "pool", None)


@contextlib.contextmanager
def keeping_analyses(pool: CoarseAnalyses) -> Generator[None]:
    """Make the gfem PARDISO wrappers made in the block keep their analyses in ``pool``.

    The setting is the calling thread's, and the previous one is set back.
    """
    previous = _current_pool()
    _ACTIVE.pool = pool
    try:
        yield
    finally:
        _ACTIVE.pool = previous


# --- MKL's OpenMP threads ------------------------------------------------------------


@contextlib.contextmanager
def _block_time_zero():
    """Run the block with the calling thread's OpenMP block time at 0.

    The block time in force when a PARDISO call starts its parallel regions
    is how long MKL's threads busy-wait after it; it is a per-thread setting.
    The previous value is set back after the block, also when it raises.
    Without libiomp5, a block that completes settles the lookup (`_OpenMP`);
    one that raises does not.
    """
    openmp = _openmp()
    if openmp is None:
        yield
        _OPENMP.record_completed_call()
        return
    previous = openmp.kmp_get_blocktime()
    openmp.kmp_set_blocktime(0)
    try:
        yield
    finally:
        openmp.kmp_set_blocktime(previous)


class _OpenMP:
    """Intel OpenMP (libiomp5) as MKL loaded it, looked up until settled.

    MKL loads libiomp5 during its first call, so a miss before any PARDISO
    call has completed is looked up again (a call that raised may have
    stopped before MKL loaded it); a hit, or a miss once a call has
    completed (MKL uses another threading layer), is final.
    """

    def __init__(self) -> None:
        self._library: Any = None
        self._settled = False
        self._completed = False

    def find(self) -> Any:
        """The bound library, or ``None``."""
        if not self._settled:
            self._library = _load_libiomp5()
            self._settled = self._library is not None or self._completed
        return self._library

    def record_completed_call(self) -> None:
        """Record that a PARDISO call completed without libiomp5 found."""
        self._completed = True


_OPENMP = _OpenMP()


def _openmp() -> Any:
    """libiomp5's ``kmp_get_blocktime``/``kmp_set_blocktime``, or ``None``."""
    return _OPENMP.find()


def _load_libiomp5() -> Any:
    """libiomp5 if it is already loaded, bound; never loads it, never raises.

    A copy loaded by path could be one MKL is not using. ``None`` when it is
    not loaded or lacks the block-time functions.
    """
    try:
        if sys.platform == "win32":
            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
            kernel32.GetModuleHandleW.restype = ctypes.c_void_p
            if not kernel32.GetModuleHandleW("libiomp5md.dll"):
                return None
            library = ctypes.CDLL("libiomp5md.dll")
        else:
            name = "libiomp5.dylib" if sys.platform == "darwin" else "libiomp5.so"
            library = ctypes.CDLL(name, mode=os.RTLD_NOLOAD)
        library.kmp_get_blocktime.argtypes = []
        library.kmp_get_blocktime.restype = ctypes.c_int
        library.kmp_set_blocktime.argtypes = [ctypes.c_int]
        library.kmp_set_blocktime.restype = None
    except (OSError, AttributeError):
        return None
    return library
