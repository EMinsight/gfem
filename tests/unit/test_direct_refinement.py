r"""Refinement of the direct backend's sparse Cholesky solves to round-off.

Every handle is built with ``cholesky=True``, so NGSolve's unpivoted sparse
Cholesky factors it with and without the ``mkl`` extra, on every platform.

The matrices are block diagonal in :math:`2 \times 2` blocks
:math:`\begin{pmatrix}\delta & 1\\ 1 & \delta\end{pmatrix}` with
:math:`\delta = 10^{-6}`, coupled weakly from block to block (a tridiagonal
matrix, three entries per row). The unpivoted elimination of the first row of a
block divides by :math:`\delta`: growth :math:`\approx 1/\delta`, so the bare
factors lose about six digits (:math:`\omega \gg u`) while the matrix is well
conditioned (:math:`\kappa \approx 1`), so refinement converges in one step.

Tolerances, with :math:`u = 2^{-53}`. The solver's stop rule works on
:math:`\hat\omega`, computed from :math:`\hat r = fl(b - A x)`, and may exit
above :math:`u` when a step fails to halve it. On these matrices that cannot
leave :math:`x` far from round-off: the first step corrects the error of the
bare factors (:math:`\approx 10^{-10}` relative) to far below :math:`u`, so
the refined :math:`x` is the exact solution rounded to working precision, and
the exact :math:`\omega` of a rounded solution is at most :math:`u` (rounding
:math:`x` moves :math:`r` by at most :math:`u |A||x|`). A later step then fails
to halve :math:`\hat\omega` only because :math:`\hat r` is noise of that
size, and the kept iterate is the same rounded solution. The test recomputes
:math:`r` with another matvec (SciPy's); a row of :math:`b - A x` with at most
:math:`k` stored entries is evaluated with an error below
:math:`\gamma_{k+1} (|A||x| + |b|)_i` (:math:`\gamma_n = n u / (1 - n u)`), so
the test's :math:`\omega \le u + \gamma_{k+1}`, and :math:`u + 2 \gamma_{k+1}`
is kept as a looser bound. Here :math:`k = 3`:
:math:`u + 2\gamma_4 \le 9 u` (the factor :math:`1/(1 - 4u)` is below
:math:`1 + 10^{-15}`). A complex product costs :math:`\gamma_2`-sized
relative error in each of its two parts (Higham 3.5, :math:`\sqrt 2 \gamma_2`
normwise) and a complex sum :math:`u`; per row, three products and three sums
and the load give :math:`\le 3 \sqrt 2 \gamma_2 + 4 u \le 13 u`, so
:math:`\omega \le u + 2 \cdot 13 u = 27 u`.
"""

import numpy as np
import pytest
import scipy.sparse as sp
from ngsolve import H1, BilinearForm, BitArray, dx, grad
from ngsolve.meshes import Make1DMesh

from gfem._linalg import Operator, direct
from gfem._linalg.direct import REFINEMENT_STEPS, UNIT_ROUNDOFF, DirectHandle
from gfem._linalg.factor_reuse import AmortizedRule

U = UNIT_ROUNDOFF
# u + gamma_4 <= 5.01 u (kept as u + 2 gamma_4 <= 9 u) and u + 2 * 13 u = 27 u
# (module docstring)
OMEGA_BOUND = {False: 9 * U, True: 27 * U}
DELTA = 1e-6
BLOCKS = 40


def test_the_unit_roundoff_is_two_to_the_minus_53():
    assert U == 2.0**-53


def _form(*, complex_valued: bool):
    """A tridiagonal NGSolve matrix pattern on ``2 * BLOCKS`` DOFs (no Dirichlet)."""
    mesh = Make1DMesh(2 * BLOCKS - 1)
    space = H1(mesh, order=1, complex=complex_valued)
    assert space.ndof == 2 * BLOCKS
    u, v = space.TnT()
    form = BilinearForm(space)
    form += grad(u) * grad(v) * dx
    form.Assemble()
    return form


def _set_values(matrix, diagonal, inner, coupling) -> None:
    """Write a symmetric tridiagonal matrix into ``matrix``'s own pattern."""
    values, cols, rowptr = matrix.CSR()
    cols, rowptr = np.asarray(cols, dtype=np.int64), np.asarray(rowptr, dtype=np.int64)
    rows = np.repeat(np.arange(len(rowptr) - 1), np.diff(rowptr))
    vals = np.where(rows == cols, diagonal, 0).astype(np.asarray(values).dtype)
    low, high = np.minimum(rows, cols), np.maximum(rows, cols)
    adjacent = (high - low == 1) & (low % 2 == 0)
    vals[adjacent] = inner
    vals[(high - low == 1) & ~adjacent] = coupling
    matrix.AsVector().FV().NumPy()[:] = vals


def _indefinite(*, complex_valued: bool, scale: float = 1.0):
    """The block matrix's form (its ``mat`` holds the values)."""
    form = _form(complex_valued=complex_valued)
    if complex_valued:
        _set_values(
            form.mat,
            scale * DELTA * (1 + 0.5j),
            scale * (1 + 0.2j),
            scale * (0.3 - 0.1j),
        )
    else:
        _set_values(form.mat, scale * DELTA, scale * 1.0, scale * 0.3)
    return form


def _scipy(matrix) -> sp.csr_array:
    values, cols, rowptr = matrix.CSR()
    return sp.csr_array(
        (np.array(values), np.array(cols), np.array(rowptr)),
        shape=(matrix.height, matrix.width),
    )


def _omega(matrix, b: np.ndarray, x: np.ndarray, *, free=None, transpose=False):
    """The normwise backward error, from SciPy's matvec and CSR norm.

    On the ``free`` rows and columns when given; of ``A^T`` when ``transpose``.
    """
    A = _scipy(matrix)
    if transpose:
        A = A.T.tocsr()
    if free is not None:
        A = A[free][:, free]
        b, x = b[free], x[free]
    norm = abs(A).sum(axis=1).max()
    r = b - A @ x
    return float(np.abs(r).max() / (norm * np.abs(x).max() + np.abs(b).max()))


def _handle(form, *, complex_valued: bool) -> DirectHandle:
    return DirectHandle(
        form.mat,
        None,
        "complex_symmetric" if complex_valued else "hermitian",
        is_complex=complex_valued,
        cholesky=True,
    )


def _load(complex_valued: bool, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    b = rng.standard_normal(2 * BLOCKS)
    return b + 1j * rng.standard_normal(2 * BLOCKS) if complex_valued else b


def _bare(handle: DirectHandle, matrix, b: np.ndarray) -> np.ndarray:
    """The solve on the factors alone, no refinement."""
    bv, xv = matrix.CreateColVector(), matrix.CreateRowVector()
    bv.FV().NumPy()[:] = b
    xv.data = handle._solver * bv
    return xv.FV().NumPy().copy()


@pytest.mark.parametrize("complex_valued", [False, True])
def test_a_refined_solve_reaches_roundoff_where_the_bare_factors_do_not(
    complex_valued, record_property
):
    form = _indefinite(complex_valued=complex_valued)
    handle = _handle(form, complex_valued=complex_valued)
    assert isinstance(handle._factors, direct.UpdateFactors)
    assert handle._factors.refine
    b = _load(complex_valued)
    bare = _omega(form.mat, b, _bare(handle, form.mat, b))
    refined = _omega(form.mat, b, handle.solve(b))
    record_property("omega_bare_over_u", bare / U)
    record_property("omega_refined_over_u", refined / U)
    # growth ~ 1/delta = 1e6 puts the bare factors far above round-off; 1e3 u
    # is a factor of 1e3 below the growth, so the test exercises refinement
    assert bare > 1e3 * U
    assert refined <= OMEGA_BOUND[complex_valued]


@pytest.mark.parametrize("complex_valued", [False, True])
def test_a_block_of_columns_is_refined_column_by_column(complex_valued):
    form = _indefinite(complex_valued=complex_valued)
    handle = _handle(form, complex_valued=complex_valued)
    B = np.stack([_load(complex_valued, seed) for seed in range(3)], axis=1)
    X = handle.solve(B)
    for j in range(3):
        assert _omega(form.mat, B[:, j], X[:, j]) <= OMEGA_BOUND[complex_valued]


def test_a_well_conditioned_matrix_takes_at_most_one_refinement_step(monkeypatch):
    form = _form(complex_valued=False)
    # tridiagonal 4, -1: SPD (diagonally dominant), kappa <= 3
    _set_values(form.mat, 4.0, -1.0, -1.0)
    handle = _handle(form, complex_valued=False)
    steps: list[int] = []
    original = direct.refine_column

    def spy(*args, **kwargs):
        steps.append(original(*args, **kwargs))
        return steps[-1]

    monkeypatch.setattr(direct, "refine_column", spy)
    b = _load(False)
    x = handle.solve(b)
    # the factors of a kappa <= 3 matrix are at a few u; a step is taken only
    # above u and one reaches round-off, so a column takes at most one
    assert len(steps) == 1
    assert steps[0] <= 1
    assert _omega(form.mat, b, x) <= OMEGA_BOUND[False]


def test_a_solve_already_at_roundoff_does_not_back_solve():
    form = _form(complex_valued=False)
    # a diagonal matrix: each entry of x is one division, correct to u, so
    # the first residual passes the stop test
    _set_values(form.mat, 2.0, 0.0, 0.0)
    handle = _handle(form, complex_valued=False)
    matrix = form.mat
    b, x = matrix.CreateColVector(), matrix.CreateRowVector()
    b.FV().NumPy()[:] = _load(False)
    x.data = handle._solver * b

    class Counting:
        calls = 0

        def __mul__(self, other):
            Counting.calls += 1
            return handle._solver * other

    steps = direct.refine_column(
        Counting(),
        matrix,
        b,
        x,
        free=handle._free,
        norm_a=direct._infinity_norm(matrix, handle._free),
    )
    assert steps == 0
    assert Counting.calls == 0


@pytest.mark.parametrize("complex_valued", [False, True])
def test_a_refactorized_handle_refines_against_the_new_values(complex_valued):
    first = _indefinite(complex_valued=complex_valued)
    second = _form(complex_valued=complex_valued)
    # another scale and another coupling: its norm differs from the first's
    if complex_valued:
        _set_values(second.mat, 3 * DELTA * (2 + 0.5j), 3 * (1 + 0.2j), 0.9 + 0j)
    else:
        _set_values(second.mat, 6 * DELTA, 3.0, 0.9)
    handle = _handle(first, complex_valued=complex_valued)
    b = _load(complex_valued)
    handle.solve(b)
    old_norm = handle._norm_a
    assert old_norm is not None

    class Stub:
        """A form whose matrix is already assembled."""

        mat = second.mat

        def Assemble(self) -> None:  # noqa: N802
            """The values are already there."""

    operator = Operator(Stub(), None)  # ty: ignore[invalid-argument-type]
    handle.refactorize(operator)
    assert handle._norm_a is None
    x = handle.solve(b)
    new_norm = abs(_scipy(first.mat)).sum(axis=1).max()
    # the same entries summed in another order, never bitwise. A row has at
    # most 3 nonnegative terms: relative error gamma_2 <= 2.01 u per sum, plus
    # at most 2 u per complex modulus (hypot, one ulp). Two computations differ
    # by at most 2 (2 u + 2.01 u) = 8.02 u <= 10 u. abs=0: pytest's default
    # absolute floor of 1e-12 would be 1e3 times looser than this.
    assert handle._norm_a == pytest.approx(new_norm, rel=10 * U, abs=0)
    assert handle._norm_a != pytest.approx(old_norm, rel=1e-3)
    assert _omega(second.mat, b, x) <= OMEGA_BOUND[complex_valued]


class _Scaled:
    """A stub inverse ``(1 + e)`` times the true one: steps contract by ``|e|``."""

    def __init__(self, inverse, e: float):
        self.inverse, self.e = inverse, e
        self.calls = 0

    def __mul__(self, other):
        self.calls += 1
        return (1 + self.e) * (self.inverse * other)


def _stub_run(e: float):
    form = _indefinite(complex_valued=False)
    handle = _handle(form, complex_valued=False)
    matrix = form.mat
    stub = _Scaled(handle._solver, e)
    b, x = matrix.CreateColVector(), matrix.CreateRowVector()
    b.FV().NumPy()[:] = _load(False)
    x.data = stub * b
    stub.calls = 0
    start = x.FV().NumPy().copy()
    norm = direct._infinity_norm(matrix, handle._free)
    steps = direct.refine_column(stub, matrix, b, x, free=handle._free, norm_a=norm)
    return form, b.FV().NumPy().copy(), start, x.FV().NumPy().copy(), steps, stub


def test_the_steps_stop_at_the_cap_when_each_one_halves_omega():
    # the true solve scaled by (1 + e): the error after k steps is e^(k+1)
    # relative, so omega falls by |e| = 0.4 per step (< 1/2: halving holds)
    # from about 0.4 to 0.4^4 = 0.026 after the cap, far above u
    _, _, _, _, steps, stub = _stub_run(-0.4)
    assert steps == REFINEMENT_STEPS
    assert stub.calls == REFINEMENT_STEPS


def test_a_step_that_fails_to_halve_stops_and_keeps_the_better_iterate():
    # contraction 0.7 > 1/2: one step is taken and omega improves (by 0.7)
    # but does not halve: stop there, keeping that step's iterate
    form, b, start, x, steps, _ = _stub_run(-0.7)
    assert steps == 1
    assert _omega(form.mat, b, x) < _omega(form.mat, b, start)


def test_a_step_that_makes_omega_worse_is_undone():
    # contraction 1.5 > 1: the step makes the error larger, so the iterate
    # before it is kept (copied back, so the very same values)
    _, _, start, x, steps, _ = _stub_run(1.5)
    assert steps == 1
    np.testing.assert_array_equal(x, start)


def _operator(form) -> Operator:
    """An operator over a form whose matrix is already assembled."""

    class Stub:
        mat = form.mat

        def Assemble(self) -> None:  # noqa: N802
            """The values are already there."""

    return Operator(Stub(), None)  # ty: ignore[invalid-argument-type]


FREQUENCY = 1.0


def _well_conditioned(diagonal: float, coupling: float):
    form = _form(complex_valued=False)
    _set_values(form.mat, diagonal, coupling, coupling)
    return form


def _chained(monkeypatch, first, second, *, cap: int = 100):
    """A handle on ``first``, refactorized at ``second`` (a chain starts), loaded.

    The reuse gate is forced open, and the cap on a reused column set.
    """
    monkeypatch.setattr(DirectHandle, "_reuse_pays", lambda _: True)
    monkeypatch.setattr(AmortizedRule, "cap", property(lambda _: cap))
    handle = _handle(first, complex_valued=False)
    handle.refactorize(_operator(second), frequency=FREQUENCY)
    assert handle.last_action == "refactorized"
    handle.solve(_load(False))
    return handle


def test_released_reused_factors_are_not_taken_for_the_held_values(monkeypatch):
    # a reused step writes design C into the held matrix and leaves B's
    # factors; after release_factors the same C again must refactorize, not
    # be solved direct on B's factors
    design_b = _well_conditioned(4.0, -1.0)
    design_c = _well_conditioned(10.0, -2.0)
    handle = _chained(monkeypatch, _well_conditioned(5.0, -1.0), design_b)
    handle.refactorize(_operator(design_c), frequency=FREQUENCY)
    assert handle.last_action == "reused"
    b = _load(False)
    _, counts = handle.solve_counted(b)
    assert counts[0] > 0
    handle.release_factors()
    handle.refactorize(_operator(design_c), frequency=FREQUENCY)
    assert handle.last_action == "refactorized"
    x = handle.solve(b)
    # direct solve refined on C's own factors: round-off against C's values
    assert _omega(design_c.mat, b, x) <= OMEGA_BOUND[False]
    handle.free()


def test_the_same_values_again_during_a_reused_step_stay_held(monkeypatch):
    design_c = _well_conditioned(10.0, -2.0)
    handle = _chained(
        monkeypatch, _well_conditioned(5.0, -1.0), _well_conditioned(4.0, -1.0)
    )
    handle.refactorize(_operator(design_c), frequency=FREQUENCY)
    assert handle.last_action == "reused"
    handle.refactorize(_operator(design_c), frequency=FREQUENCY)
    # GMRES on the held matrix is right while the rule reuses
    assert handle.last_action == "held"
    handle.free()


def test_fixed_dofs_are_refined_on_the_free_rows_and_left_zero():
    form = _indefinite(complex_valued=False)
    free = BitArray(2 * BLOCKS)
    free.Set()
    # whole blocks, so the free matrix keeps its 2 x 2 structure
    for dof in (4, 5, 20, 21):
        free.Clear(dof)
    handle = DirectHandle(form.mat, free, "hermitian", is_complex=False, cholesky=True)
    assert getattr(handle._factors, "refine", False)
    mask = np.array([free[i] for i in range(2 * BLOCKS)])
    B = np.stack([_load(False, seed) for seed in range(2)], axis=1)
    X = handle.solve(B)
    assert np.all(X[~mask] == 0)
    for j in range(2):
        assert _omega(form.mat, B[:, j], X[:, j], free=mask) <= OMEGA_BOUND[False]
    # fixed rows of the load do not enter: solving them zeroed gives the same
    Z = handle.solve(np.where(mask[:, None], B, 0))
    np.testing.assert_allclose(Z, X, rtol=0, atol=1e-8 * np.abs(X).max())


def test_a_transposed_solve_of_a_complex_symmetric_handle_is_refined():
    form = _indefinite(complex_valued=True)
    handle = _handle(form, complex_valued=True)
    b = _load(True)
    x = handle.solve(b, transpose=True)
    assert _omega(form.mat, b, x, transpose=True) <= OMEGA_BOUND[True]


def test_a_real_handle_solving_a_complex_load_refines_both_parts():
    form = _indefinite(complex_valued=False)
    handle = _handle(form, complex_valued=False)
    b = _load(True)
    x = handle.solve(b)
    assert np.iscomplexobj(x)
    # two real solves: each part against the real matrix, k = 3 bound
    assert _omega(form.mat, b.real, x.real) <= OMEGA_BOUND[False]
    assert _omega(form.mat, b.imag, x.imag) <= OMEGA_BOUND[False]


def test_the_direct_fallback_of_a_capped_reused_step_is_refined(monkeypatch):
    first = _indefinite(complex_valued=False, scale=2.0)
    second = _indefinite(complex_valued=False)
    # another coupling: one Krylov iteration does not solve it to the tolerance
    far = _form(complex_valued=False)
    _set_values(far.mat, DELTA, 1.0, 0.9)
    handle = _chained(monkeypatch, first, second, cap=1)
    handle.refactorize(_operator(far), frequency=FREQUENCY)
    assert handle.last_action == "reused"
    B = np.stack([_load(False, seed) for seed in range(3)], axis=1)
    X, counts = handle.solve_counted(B)
    # the first column hit the cap and refactorized the held matrix; the
    # others were solved direct, all on factors of the held values
    assert handle.last_action == "reused, capped, refactorized"
    assert counts[0] > 0
    assert counts[1:] == (0, 0)
    for j in range(3):
        assert _omega(far.mat, B[:, j], X[:, j]) <= OMEGA_BOUND[False]
    handle.free()


@pytest.mark.parametrize("chunk", [1 << 20, 7])
def test_the_infinity_norm_mirrors_a_half_storage_over_the_free_dofs(
    monkeypatch, chunk
):
    monkeypatch.setattr(direct, "_NORM_CHUNK", chunk)
    form = _indefinite(complex_valued=False)
    mask = np.ones(2 * BLOCKS, dtype=bool)
    mask[[4, 5, 21]] = False
    full = _scipy(form.mat)
    upper = sp.triu(full, format="csr")

    class SparseMatrixSymmetricStub:
        """The upper triangle in CSR, as a symmetric half-storage."""

        @staticmethod
        def CSR():  # noqa: N802
            return upper.data, upper.indices, upper.indptr

    expected = abs(full)[mask][:, mask].sum(axis=1).max()
    # at most 3 nonnegative terms summed in two orders: each within
    # gamma_2 <= 2.01 u, so they differ by at most 4.02 u <= 10 u; abs=0
    # because pytest's default absolute floor is far looser
    got = direct._infinity_norm(SparseMatrixSymmetricStub(), mask)
    assert got == pytest.approx(expected, rel=10 * U, abs=0)
    assert direct._infinity_norm(form.mat, mask) == pytest.approx(
        expected, rel=10 * U, abs=0
    )


def test_the_residual_floor_mirrors_a_half_storage_over_the_free_dofs():
    form = _indefinite(complex_valued=True)
    mask = np.ones(2 * BLOCKS, dtype=bool)
    mask[[4, 5, 21]] = False
    full = _scipy(form.mat)
    upper = sp.triu(full, format="csr")

    class SparseMatrixSymmetricStub:
        """The upper triangle in CSR, as a symmetric half-storage."""

        @staticmethod
        def CSR():  # noqa: N802
            return upper.data, upper.indices, upper.indptr

    x = np.random.default_rng(3).standard_normal(2 * BLOCKS) + 1j
    expected = abs(full)[mask][:, mask] @ np.abs(x[mask])
    # three nonnegative terms per row: the stored row, its mirror and the
    # diagonal taken back once, each sum within gamma_3 of the exact one
    # relative to at most twice the row's |A||x|: 2 (3.01 u) * 2 <= 13 u
    for matrix in (SparseMatrixSymmetricStub(), form.mat):
        rounding = direct.ResidualRounding(matrix, mask, is_complex=True)
        got = rounding._abs_product(x)
        np.testing.assert_allclose(got, expected, rtol=13 * U, atol=0)


def test_the_residual_floor_grows_like_the_root_of_a_row_s_terms():
    r"""A rounded solution's :math:`\hat\omega` sits below the floor, and
    the floor is at most :math:`u + \sqrt{\max_i n_i} u` (each row's
    :math:`(|b| + |A||x|)_i` is at most :math:`\|A\|_\infty \|x\|_\infty +
    \|b\|_\infty`): a few :math:`u`, where the worst case
    :math:`\gamma_{n_i}` on :math:`\|A\|_\infty \|x\|_\infty` put it at
    hundreds, above backward errors that a step reduces."""
    from ngsolve.meshes import MakeStructured2DMesh

    space = H1(MakeStructured2DMesh(nx=3, ny=3), order=4, complex=True)
    u, v = space.TnT()
    form = BilinearForm(space)
    form += (grad(u) * grad(v) - (20 + 1j) * u * v) * dx
    form.Assemble()
    A = _scipy(form.mat)
    free = np.ones(space.ndof, dtype=bool)
    rounding = direct.ResidualRounding(form.mat, free, is_complex=True)
    rng = np.random.default_rng(5)
    x = rng.standard_normal(space.ndof) + 1j * rng.standard_normal(space.ndof)
    # b = A x rounded once: x solves A x = b up to u |b|, so omega <= u
    exact = A.astype(np.clongdouble) @ x.astype(np.clongdouble)
    b = exact.astype(complex)
    terms = 4 * (np.diff(A.indptr).max() + 1)
    floor = rounding.floor(b, x)
    assert _omega(form.mat, b, x) <= floor <= U + np.sqrt(terms) * U
    assert terms * U > 10 * floor
