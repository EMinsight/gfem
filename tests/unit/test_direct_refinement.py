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

Tolerances, with :math:`u = 2^{-53}`. The solver's stop rule bounds
:math:`\omega` as it computes it, :math:`\hat r = fl(b - A x)`. The test
recomputes :math:`r` with another matvec (SciPy's), and each evaluation of a
row of :math:`b - A x` with at most :math:`k` stored entries has an error
below :math:`\gamma_{k+1} (|A||x| + |b|)_i` (:math:`\gamma_n = n u / (1 - n u)`),
so the two values of :math:`\omega` differ by at most :math:`2 \gamma_{k+1}`
and the test's :math:`\omega \le u + 2 \gamma_{k+1}`. Here :math:`k = 3`:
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
from ngsolve import H1, BilinearForm, dx, grad
from ngsolve.meshes import Make1DMesh

from gfem._linalg import Operator, direct
from gfem._linalg.direct import REFINEMENT_STEPS, UNIT_ROUNDOFF, DirectHandle

U = UNIT_ROUNDOFF
# u + 2 gamma_4 <= 9 u and u + 2 * 13 u = 27 u (module docstring)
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


def _omega(matrix, b: np.ndarray, x: np.ndarray) -> float:
    """The normwise backward error, from SciPy's matvec and CSR norm."""
    A = _scipy(matrix)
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
    # the same entries summed in another order: equal to 3 u relative, never
    # bitwise; and far from the first values' norm
    assert handle._norm_a == pytest.approx(new_norm, rel=8 * U)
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
