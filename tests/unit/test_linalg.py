"""The solver-handle seam: prepare once, solve many right-hand sides, free."""

import dataclasses
import re
import threading

import ngsolve as ngs
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import structured_meshes as sm
from locks import Gate
from preconditioners import coarse_columns, count_preconditioners

import gfem
from gfem._engine import quadrature
from gfem._engine.mesh import to_ngsolve
from gfem._linalg import (
    Operator,
    bddc,
    factorize,
    krylov_handle,
    low_rank_update,
    pardiso,
    prepare,
    rslab,
)
from gfem._linalg.gmres import Gmres
from gfem._linalg.krylov_update import KrylovUpdate, LowRank
from gfem._linalg.pieces import AssembledPieces, Pieces, PieceSum


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    path = tmp_path_factory.mktemp("mesh") / "box.msh"
    sm.write_msh22(path, sm.plate(1.0, 1.0, (("box", 1.0),), (2, 2, 2)))
    return to_ngsolve(gfem.Mesh.from_gmsh(path))


def _laplace(built, complex_valued=False, shift=0.0, order=2):
    space = ngs.H1(
        built.mesh, order=order, dirichlet="bottom|top", complex=complex_valued
    )
    u, v = space.TnT()
    form = ngs.BilinearForm(space, symmetric=True)
    form += (ngs.grad(u) * ngs.grad(v) + shift * u * v) * quadrature.dx(order)
    return Operator(form, space.FreeDofs()), space


def _dense(handle, n):
    return handle.apply(np.eye(n))


def test_direct_solves_many_right_hand_sides_on_the_free_dofs(built):
    op, space = _laplace(built)
    handle = prepare(op, symmetry="hermitian", kind="direct")
    free = np.array(list(space.FreeDofs()))
    rng = np.random.default_rng(0)
    B = rng.standard_normal((space.ndof, 3))
    X = handle.solve(B)
    assert X.shape == (space.ndof, 3)
    np.testing.assert_array_equal(X[~free], 0)
    A = _dense(handle, space.ndof)
    np.testing.assert_allclose((A @ X)[free], B[free], atol=1e-10 * np.abs(B).max())
    # one column at a time, and again after many solves: the same factors
    np.testing.assert_allclose(handle.solve(B[:, 1]), X[:, 1], rtol=1e-14)
    np.testing.assert_allclose(handle.solve(B, transpose=True), X, rtol=1e-14)
    assert handle.nbytes > 0


def test_complex_symmetric_operator_and_complex_rhs(built):
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j)
    handle = prepare(op, symmetry="complex_symmetric", kind="direct")
    free = np.array(list(space.FreeDofs()))
    rng = np.random.default_rng(1)
    B = rng.standard_normal(space.ndof) + 1j * rng.standard_normal(space.ndof)
    X = handle.solve(B)
    A = _dense(handle, space.ndof)
    np.testing.assert_allclose(A, A.T, atol=1e-12)
    np.testing.assert_allclose((A @ X)[free], B[free], atol=1e-10)


def test_real_operator_solves_complex_rhs_by_parts(built):
    op, space = _laplace(built)
    handle = prepare(op, symmetry="hermitian", kind="direct")
    rng = np.random.default_rng(2)
    re, im = rng.standard_normal((2, space.ndof))
    X = handle.solve(re + 1j * im)
    np.testing.assert_allclose(X, handle.solve(re) + 1j * handle.solve(im))


def test_freed_handle_refuses_to_solve(built):
    handle = prepare(_laplace(built)[0], symmetry="hermitian", kind="direct")
    n = handle.ndof
    handle.free()
    assert handle.nbytes == 0
    with pytest.raises(RuntimeError, match="freed"):
        handle.solve(np.ones(n))
    with pytest.raises(RuntimeError, match="freed"):
        handle.apply(np.ones(n))


def test_direct_refactorization_solves_like_a_fresh_handle(built):
    # one sweep, two frequencies: the second refactorizes the first's plan
    handle = prepare(
        _laplace(built, complex_valued=True, shift=1 - 2j)[0],
        symmetry="complex_symmetric",
        kind="direct",
    )
    op, space = _laplace(built, complex_valued=True, shift=3 + 1j)
    handle.refactorize(op)
    fresh = prepare(
        _laplace(built, complex_valued=True, shift=3 + 1j)[0],
        symmetry="complex_symmetric",
        kind="direct",
    )
    rng = np.random.default_rng(12)
    B = rng.standard_normal((space.ndof, 2)) + 1j * rng.standard_normal((space.ndof, 2))
    X, ref = handle.solve(B), fresh.solve(B)
    assert np.linalg.norm(X - ref) / np.linalg.norm(ref) < 1e-12
    np.testing.assert_allclose(handle.apply(X), fresh.apply(X), rtol=1e-14)


def _pieces(built, integrands, weights):
    """Complex H1 pieces as a form and as a piece sum (`Operator.piece_sum`)."""
    space = ngs.H1(built.mesh, order=2, dirichlet="bottom|top", complex=True)
    u, v = space.TnT()
    form = ngs.BilinearForm(space, symmetric=True)
    for w, integrand in zip(weights, integrands, strict=True):
        form += w * integrand(u, v)
    pieces = AssembledPieces(space, integrands)
    return Operator(form, space.FreeDofs(), PieceSum(pieces, weights)), pieces


VOLUME = (
    lambda u, v: ngs.grad(u) * ngs.grad(v) * quadrature.dx(2),
    lambda u, v: u * v * quadrature.dx(2),
)


def _on(surface):
    return lambda u, v: u * v * ngs.ds(surface)


def test_a_direct_handle_sums_a_piece_sum_instead_of_assembling(built):
    integrands = (*VOLUME, _on("side"))
    op, pieces = _pieces(built, integrands, (1.0, 2 - 1j, 3j))
    handle = prepare(op, symmetry="complex_symmetric", kind="direct")
    with pytest.raises(Exception, match="assemble"):  # the form is not assembled
        _ = op.form.mat
    weights = (1.0, -1 + 1j, 0.5)
    op, _ = _pieces(built, integrands, weights)
    handle.refactorize(dataclasses.replace(op, piece_sum=PieceSum(pieces, weights)))
    fresh = prepare(
        dataclasses.replace(op, piece_sum=None),
        symmetry="complex_symmetric",
        kind="direct",
    )
    n = handle.ndof
    A = fresh.apply(np.eye(n))
    assert np.abs(handle.apply(np.eye(n)) - A).max() <= 1e-14 * np.abs(A).max()
    B = np.random.default_rng(3).standard_normal(n) + 0j
    np.testing.assert_allclose(handle.solve(B), fresh.solve(B), rtol=1e-12)


class Doubled:
    """A second piece adapter: the wrapped pieces at twice the weights."""

    def __init__(self, pieces: Pieces) -> None:
        self._pieces = pieces
        self.pattern = pieces.pattern
        self.generation = pieces.generation

    def matrix(self, weights):
        return self._pieces.matrix([2 * w for w in weights])

    def sum_into(self, weights, matrix):
        self._pieces.sum_into([2 * w for w in weights], matrix)

    nbytes = 0

    def shared(self):
        return {}

    def free(self):
        pass


def test_a_direct_handle_factors_the_piece_sum_of_any_pieces_adapter(built):
    integrands = (*VOLUME, _on("side"))
    weights = (1.0, 2 - 1j, 3j)
    op, pieces = _pieces(built, integrands, weights)
    doubled = dataclasses.replace(op, piece_sum=PieceSum(Doubled(pieces), weights))
    handle = prepare(doubled, symmetry="complex_symmetric", kind="direct")
    twice = tuple(2 * w for w in weights)
    fresh = prepare(
        dataclasses.replace(_pieces(built, integrands, twice)[0], piece_sum=None),
        symmetry="complex_symmetric",
        kind="direct",
    )
    n = handle.ndof
    A = fresh.apply(np.eye(n))
    assert np.abs(handle.apply(np.eye(n)) - A).max() <= 1e-14 * np.abs(A).max()


PLANNED = ["direct", pytest.param("petsc", marks=pytest.mark.petsc)]


@pytest.mark.parametrize("kind", PLANNED)
@pytest.mark.parametrize("summed", [True, False])
def test_a_handle_freed_during_refactorization_raises_freed(built, kind, summed):
    # another thread frees the handle while refactorize reads the piece sum
    integrands = (*VOLUME, _on("side"))
    op, _ = _pieces(built, integrands, (1.0, 2 - 1j, 3j))
    handle = prepare(op, symmetry="complex_symmetric", kind=kind)

    class FreedOnRead:
        def __init__(self, piece_sum):
            self._piece_sum = piece_sum

        def __getattr__(self, name):
            handle.free()
            return getattr(self._piece_sum, name)

    # the handle's pieces are summed into its matrix; others are summed anew
    other = op if summed else _pieces(built, integrands, (1.0, 2 - 1j, 3j))[0]
    piece_sum = FreedOnRead(other.piece_sum)
    with pytest.raises(RuntimeError, match="This solver handle was freed"):
        handle.refactorize(dataclasses.replace(op, piece_sum=piece_sum))


@pytest.mark.parametrize("kind", PLANNED)
@pytest.mark.parametrize("summed", [True, False])
def test_a_refactorization_with_other_free_dofs_is_refused(built, kind, summed):
    # same pattern, another free-DOF set: the handle would keep solving on
    # its own free DOFs, silently
    integrands = (*VOLUME, _on("side"))
    op, _ = _pieces(built, integrands, (1.0, 2 - 1j, 3j))
    if not summed:
        op = dataclasses.replace(op, piece_sum=None)
    handle = prepare(op, symmetry="complex_symmetric", kind=kind)
    n = handle.ndof
    B = np.random.default_rng(15).standard_normal((n, 2)) + 0j
    before, A = handle.solve(B), handle.apply(np.eye(n))
    every = ngs.BitArray(n)
    every.Set()
    free = op.freedofs.NumSet()
    with pytest.raises(
        ValueError,
        match=rf"prepared with {free} free DOFs .* another free-DOF set "
        rf"\({n} free\): refactorize keeps the free DOFs; prepare a new handle",
    ):
        handle.refactorize(dataclasses.replace(op, freedofs=every))
    # nothing was written: the handle is the first operator's still
    np.testing.assert_array_equal(handle.apply(np.eye(n)), A)
    np.testing.assert_array_equal(handle.solve(B), before)


@pytest.mark.parametrize("kind", PLANNED)
def test_a_refactorization_takes_an_equal_free_dof_set_in_another_object(built, kind):
    op, _ = _laplace(built, complex_valued=True, shift=1 - 2j)
    handle = prepare(op, symmetry="complex_symmetric", kind=kind)
    other, _ = _laplace(built, complex_valued=True, shift=3 + 1j)
    same = ngs.BitArray(other.freedofs)
    assert same is not op.freedofs
    handle.refactorize(dataclasses.replace(other, freedofs=same))
    fresh = prepare(other, symmetry="complex_symmetric", kind=kind)
    B = np.random.default_rng(16).standard_normal(handle.ndof) + 0j
    np.testing.assert_allclose(handle.solve(B), fresh.solve(B), rtol=1e-12)


def test_pieces_without_a_common_pattern_leave_the_form_to_assemble(built):
    # neither surface's graph holds the other's DOFs
    op, pieces = _pieces(built, (_on("bottom"), _on("side")), (1.0, 1.0))
    assert pieces.pattern is None
    laplace = _laplace(built, complex_valued=True, shift=1j)[0]
    handle = prepare(
        dataclasses.replace(op, form=laplace.form),
        symmetry="complex_symmetric",
        kind="direct",
    )
    fresh = prepare(laplace, symmetry="complex_symmetric", kind="direct")
    n = handle.ndof
    np.testing.assert_array_equal(handle.apply(np.eye(n)), fresh.apply(np.eye(n)))


def test_wrong_shape_raises(built):
    handle = prepare(_laplace(built)[0], symmetry="hermitian", kind="direct")
    with pytest.raises(ValueError, match="shape"):
        handle.solve(np.ones(handle.ndof + 1))


def _advection(built, shift=1 - 2j):
    """A complex operator with A^T != A: a Laplacian with a drift term."""
    space = ngs.H1(built.mesh, order=2, dirichlet="bottom|top", complex=True)
    u, v = space.TnT()
    drift = ngs.InnerProduct(ngs.CF((3.0, 1.0, 0.0)), ngs.grad(u)) * v
    form = ngs.BilinearForm(space, symmetric=False)
    form += (ngs.grad(u) * ngs.grad(v) + shift * u * v + drift) * quadrature.dx(2)
    return Operator(form, space.FreeDofs()), space


@pytest.mark.parametrize("mkl", [True, False], ids=["pardiso", "umfpack"])
def test_direct_factors_a_general_operator_by_lu(built, monkeypatch, mkl):
    if mkl and not pardiso.pardiso_available():
        pytest.skip("needs the mkl extra")
    if not mkl:
        monkeypatch.setattr(pardiso, "pardiso_available", lambda: False)
        monkeypatch.setattr(rslab, "rslab_available", lambda: False)
    op, space = _advection(built)
    handle = prepare(op, symmetry="general", kind="direct")
    free = np.array(list(space.FreeDofs()))
    A = _dense(handle, space.ndof)
    assert np.abs(A - A.T).max() > 0.1 * np.abs(A).max()
    rng = np.random.default_rng(3)
    B = rng.standard_normal((space.ndof, 2)) + 1j * rng.standard_normal((space.ndof, 2))
    X = handle.solve(B)
    np.testing.assert_allclose((A @ X)[free], B[free], atol=1e-10 * np.abs(B).max())
    # a sweep's next frequency: refactorized on the same plan
    other, _ = _advection(built, shift=2 - 1j)
    handle.refactorize(other)
    A = _dense(handle, space.ndof)
    X = handle.solve(B)
    np.testing.assert_allclose((A @ X)[free], B[free], atol=1e-10 * np.abs(B).max())


@pytest.mark.parametrize("mkl", [True, False], ids=["pardiso", "umfpack"])
def test_direct_solves_the_transpose_of_a_general_operator(built, monkeypatch, mkl):
    # on the same LU factors (a Bloch eigenmode's left eigenvector)
    if mkl and not pardiso.pardiso_available():
        pytest.skip("needs the mkl extra")
    if not mkl:
        monkeypatch.setattr(pardiso, "pardiso_available", lambda: False)
        monkeypatch.setattr(rslab, "rslab_available", lambda: False)
    op, space = _advection(built)
    handle = prepare(op, symmetry="general", kind="direct")
    free = np.array(list(space.FreeDofs()))
    A = _dense(handle, space.ndof)
    rng = np.random.default_rng(4)
    B = rng.standard_normal((space.ndof, 2)) + 1j * rng.standard_normal((space.ndof, 2))
    X = handle.solve(B, transpose=True)
    np.testing.assert_allclose((A.T @ X)[free], B[free], atol=1e-10 * np.abs(B).max())
    np.testing.assert_array_equal(X[~free], 0)
    np.testing.assert_allclose(handle.solve(B[:, 0], transpose=True), X[:, 0])
    np.testing.assert_allclose(
        handle.apply(X, transpose=True), A.T @ X, atol=1e-12 * np.abs(A.T @ X).max()
    )


def _hermitian(built):
    """A complex Hermitian operator (A^T != A): a Laplacian with i times a
    skew-symmetric drift."""
    space = ngs.H1(built.mesh, order=2, dirichlet="bottom|top", complex=True)
    u, v = space.TnT()
    b = ngs.CF((3.0, 1.0, 0.0))
    skew = ngs.InnerProduct(b, ngs.grad(u)) * v - u * ngs.InnerProduct(b, ngs.grad(v))
    # a Hermitian form is not symmetric: PARDISO reads the flag
    form = ngs.BilinearForm(space, symmetric=False)
    form += (ngs.grad(u) * ngs.grad(v) + u * v + 0.5j * skew) * quadrature.dx(2)
    return Operator(form, space.FreeDofs()), space


@pytest.mark.parametrize("mkl", [True, False], ids=["pardiso", "umfpack"])
def test_direct_factors_a_complex_hermitian_operator_by_lu(built, monkeypatch, mkl):
    # the projection of a Bloch eigenmode solve (sparse Cholesky would be
    # silently wrong)
    if mkl and not pardiso.pardiso_available():
        pytest.skip("needs the mkl extra")
    if not mkl:
        monkeypatch.setattr(pardiso, "pardiso_available", lambda: False)
        monkeypatch.setattr(rslab, "rslab_available", lambda: False)
    op, space = _hermitian(built)
    handle = prepare(op, symmetry="hermitian", kind="direct")
    free = np.array(list(space.FreeDofs()))
    A = _dense(handle, space.ndof)
    assert np.abs(A - A.conj().T).max() <= 1e-14 * np.abs(A).max()
    assert np.abs(A - A.T).max() > 0.1 * np.abs(A).max()
    rng = np.random.default_rng(5)
    B = rng.standard_normal((space.ndof, 2)) + 1j * rng.standard_normal((space.ndof, 2))
    X = handle.solve(B)
    np.testing.assert_allclose((A @ X)[free], B[free], atol=1e-10 * np.abs(B).max())
    X = handle.solve(B, transpose=True)
    np.testing.assert_allclose((A.T @ X)[free], B[free], atol=1e-10 * np.abs(B).max())


def test_bddc_has_no_transposed_solve_of_a_general_operator(built):
    op, space = _advection(built)
    handle = prepare(op, symmetry="general", kind="bddc_gmres", tolerance=1e-10)
    with pytest.raises(NotImplementedError, match="no transposed solve"):
        handle.solve(np.ones(space.ndof, complex), transpose=True)


def test_unknown_backends_raise(built):
    # the GPU solver is kind="direct" with device="cuda" (tests/unit/test_cuda.py)
    op, _ = _laplace(built)
    with pytest.raises(NotImplementedError, match="cudss"):
        prepare(op, symmetry="hermitian", kind="cudss")


# --- BDDC -------------------------------------------------------------------------


def _residual(handle, B, X, free):
    return np.abs((handle.apply(X) - B)[free]).max() / np.abs(B[free]).max()


@pytest.mark.parametrize("mkl", [True, False], ids=["pardiso", "umfpack"])
def test_bddc_factors_a_general_coarse_problem_by_lu(built, monkeypatch, mkl):
    # never sparse Cholesky, whatever the columns and threads
    if mkl and not pardiso.pardiso_available():
        pytest.skip("needs the mkl extra")
    if not mkl:
        monkeypatch.setattr(pardiso, "pardiso_available", lambda: False)
        monkeypatch.setattr(rslab, "rslab_available", lambda: False)
    expected = "gfem_pardiso_general" if mkl else "umfpack"
    for threads, columns in [(1, 1), (16, 16), (112, 6)]:
        chosen = bddc._coarse_inverse(
            "general", is_complex=True, threads=threads, columns=columns
        )
        assert chosen == expected
    op, space = _advection(built)
    handle = prepare(op, symmetry="general", kind="bddc_gmres", tolerance=1e-10)
    assert handle._preconditioner.flags.ToDict()["inverse"] == expected
    free = np.array(list(space.FreeDofs()))
    B = np.random.default_rng(4).standard_normal(space.ndof) + 0j
    X = handle.solve(B)
    assert _residual(handle, B, X, free) < 1e-8


def test_bddc_solves_many_right_hand_sides_to_the_tolerance(built):
    op, space = _laplace(built)
    handle = prepare(op, symmetry="hermitian", kind="bddc_gmres", tolerance=1e-10)
    free = np.array(list(space.FreeDofs()))
    rng = np.random.default_rng(3)
    B = rng.standard_normal((space.ndof, 3))
    X = handle.solve(B)
    assert X.shape == (space.ndof, 3)
    np.testing.assert_array_equal(X[~free], 0)
    exact = prepare(_laplace(built)[0], symmetry="hermitian", kind="direct").solve(B)
    np.testing.assert_allclose(X, exact, atol=1e-8 * np.abs(exact).max())
    assert _residual(handle, B, X, free) < 1e-8
    transposed, its = handle.solve_counted(B, transpose=True)
    np.testing.assert_allclose(transposed, X, rtol=1e-12)
    assert handle.nbytes > 0
    assert its[-1] < 30


def test_bddc_tolerance_sets_the_residual(built):
    # at order 2 every H1 DOF is on the wirebasket and BDDC is exact
    rng = np.random.default_rng(4)
    loose, tight = (
        prepare(
            _laplace(built, order=4)[0],
            symmetry="hermitian",
            kind="bddc_gmres",
            tolerance=tol,
        )
        for tol in (1e-2, 1e-12)
    )
    B = rng.standard_normal(loose.ndof)
    (loose_its,) = loose.solve_counted(B)[1]
    (tight_its,) = tight.solve_counted(B)[1]
    assert loose_its < tight_its


def test_one_bddc_handle_solves_an_adjoint_at_its_own_tolerance(built):
    # the forward's preconditioner serves an adjoint solve to another tolerance
    rng = np.random.default_rng(5)
    op, space = _laplace(built, order=4)
    handle = prepare(op, symmetry="hermitian", kind="bddc_gmres", tolerance=1e-2)
    free = np.array(list(space.FreeDofs()))
    B = rng.standard_normal(handle.ndof)
    (forward,) = handle.solve_counted(B)[1]
    X, (adjoint,) = handle.solve_counted(B, tolerance=1e-12)
    assert adjoint > forward
    assert _residual(handle, B, X, free) < 1e-8
    # back to the prepared tolerance
    assert handle.solve_counted(B)[1] == (forward,)
    direct = prepare(_laplace(built, order=4)[0], symmetry="hermitian", kind="direct")
    np.testing.assert_array_equal(direct.solve(B, tolerance=1e-3), direct.solve(B))


def test_bddc_complex_symmetric_operator_uses_gmres(built):
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j)
    handle = prepare(op, symmetry="complex_symmetric", kind="bddc_gmres")
    free = np.array(list(space.FreeDofs()))
    rng = np.random.default_rng(5)
    B = rng.standard_normal(space.ndof) + 1j * rng.standard_normal(space.ndof)
    X = handle.solve(B)
    assert _residual(handle, B, X, free) < 1e-5
    np.testing.assert_allclose(handle.solve(B, transpose=True), X, rtol=1e-12)


def test_gmres_initial_guess_saves_iterations_at_the_same_tolerance(built):
    # GMRES stops at tolerance * |P b| whatever the start, so a good initial
    # guess (the previous frequency's solution) saves iterations.
    def handle_at(shift):
        op, _ = _laplace(built, complex_valued=True, shift=shift, order=4)
        return prepare(
            op, symmetry="complex_symmetric", kind="bddc_gmres", tolerance=1e-8
        )

    first, second = handle_at(1 - 2j), handle_at(1.1 - 2j)
    free = second._free
    rng = np.random.default_rng(8)
    B = rng.standard_normal((first.ndof, 2)) + 0j
    previous = first.solve(B)
    cold, cold_its = second.solve_counted(B)
    warm, warm_its = second.solve_counted(B, x0=previous)
    assert all(w < c for w, c in zip(warm_its, cold_its, strict=True))
    np.testing.assert_allclose(warm, cold, atol=1e-6 * np.abs(cold).max())
    cold_residual = _residual(second, B[:, 0], cold[:, 0], free)
    assert _residual(second, B[:, 0], warm[:, 0], free) < 10 * cold_residual
    np.testing.assert_array_equal(warm[~free], 0)
    # a guess worse than zero is dropped; the exact solution needs no iteration
    _, (dropped,) = second.solve_counted(B[:, 0], x0=1e6 * np.ones(second.ndof))
    assert dropped <= cold_its[0]
    _, (exact,) = second.solve_counted(B[:, 0], x0=warm[:, 0])
    assert exact <= 1


def test_bddc_refactorization_without_a_guess_solves_on_the_kept_preconditioner(
    built, monkeypatch
):
    # a cold solve after a refactorization at a sweep's frequency runs the
    # reused warm path from a zero guess: no setup before it, the answer of a
    # fresh handle within the tolerance; far away it caps, sets BDDC up inside
    # the solve and converges
    def operator(shift):
        return _laplace(built, complex_valued=True, shift=shift, order=4)[0]

    shifts = (1.05 - 2j, -40 + 1j)
    rng = np.random.default_rng(14)
    fresh = [
        prepare(operator(s), symmetry="complex_symmetric", kind="bddc_gmres")
        for s in shifts
    ]
    B = rng.standard_normal((fresh[0].ndof, 2)) + 0j
    refs = [f.solve(B) for f in fresh]
    builds = count_preconditioners(monkeypatch)
    handle = prepare(operator(1 - 2j), symmetry="complex_symmetric", kind="bddc_gmres")
    handle.solve(B)
    free = handle._free
    actions = [("reused", None), ("reused, capped, refactorized", "capped")]
    for shift, ref, setups, action in zip(shifts, refs, (1, 2), actions, strict=True):
        if setups == 2:
            # far away, a column caps (at n_ref, no slack)
            monkeypatch.setattr(krylov_handle, "_slack", lambda _: 0)
        handle.refactorize(operator(shift), frequency=1.0, sweep=True)
        X = handle.solve(B)
        assert len(builds) == setups
        assert (handle.last_action, handle.last_reason) == action
        for j in range(2):
            fresh_residual = _residual(handle, B[:, j], ref[:, j], free)
            assert _residual(handle, B[:, j], X[:, j], free) < 10 * fresh_residual
        np.testing.assert_allclose(X, ref, rtol=0, atol=1e-5 * np.abs(ref).max())


def test_bddc_handle_without_reuse_sets_up_at_every_refactorization(built, monkeypatch):
    # reuse off: refactorize sets BDDC up at the new operator, so a warm solve
    # there is a fresh handle's warm solve
    def operator(shift):
        return _laplace(built, complex_valued=True, shift=shift, order=4)[0]

    builds = count_preconditioners(monkeypatch)
    handle = prepare(
        operator(1 - 2j),
        symmetry="complex_symmetric",
        kind="bddc_gmres",
        reuse_preconditioner=False,
    )
    rng = np.random.default_rng(21)
    B = rng.standard_normal((handle.ndof, 2)) + 0j
    previous = handle.solve(B)
    handle.refactorize(operator(1.1 - 2j))
    _, its = handle.solve_counted(B, x0=previous)
    assert len(builds) == 2
    monkeypatch.undo()
    fresh = prepare(operator(1.1 - 2j), symmetry="complex_symmetric", kind="bddc_gmres")
    assert its == fresh.solve_counted(B, x0=previous)[1]


def test_a_bddc_refactorization_may_state_the_solves_its_setup_serves(
    built, monkeypatch
):
    # an eigen reshift serves fewer solves than its seed shift: the next setup
    # counts the stated solves, and a refactorization stating none keeps them
    def operator(shift):
        return _laplace(built, complex_valued=True, shift=shift)[0]

    columns = coarse_columns(monkeypatch)
    handle = prepare(
        operator(1 - 2j),
        symmetry="complex_symmetric",
        kind="bddc_gmres",
        width=2,
        solves=20,
    )
    handle.refactorize(operator(1.1 - 2j), solves=3)
    handle.refactorize(operator(1.2 - 2j))
    assert columns == [40, 6, 6]


@pytest.mark.parametrize(
    ("threads", "columns", "sparse"),
    [
        (8, 1, False),
        (8, 6, False),
        (8, 16, False),
        (8, 24, False),
        (15, 16, False),
        (15, 24, False),
        (16, 1, False),
        (16, 15, False),
        (16, 16, True),
        (16, 24, True),
        (32, 6, False),
        (32, 15, False),
        (32, 16, True),
        (55, 6, False),
        (55, 15, False),
        (56, 2, False),
        (56, 5, False),
        (56, 6, True),
        (56, 15, True),
        (112, 5, False),
        (112, 6, True),
    ],
)
def test_bddc_coarse_inverse_is_sparse_cholesky_only_for_enough_columns_for_its_threads(
    threads, columns, sparse
):
    # otherwise gfem's PARDISO, or sparse Cholesky without MKL
    shipped = pardiso.pardiso_inverse("complex_symmetric", is_complex=True)
    expected = "sparsecholesky" if sparse else (shipped or "sparsecholesky")
    chosen = bddc._coarse_inverse(
        "complex_symmetric", is_complex=True, threads=threads, columns=columns
    )
    assert chosen == expected


def test_a_bddc_solve_at_another_tolerance_never_sets_the_preconditioner_up_again(
    built, monkeypatch
):
    # an adjoint at a much tighter tolerance takes more iterations than the
    # rebuild rule allows at the prepared one: the next refactorization keeps
    # the preconditioner all the same
    def operator(shift):
        return _laplace(built, complex_valued=True, shift=shift, order=4)[0]

    builds = count_preconditioners(monkeypatch)
    handle = prepare(
        operator(1 - 2j),
        symmetry="complex_symmetric",
        kind="bddc_gmres",
        tolerance=1e-1,
    )
    rng = np.random.default_rng(22)
    B = rng.standard_normal((handle.ndof, 2)) + 0j
    previous, cold = handle.solve_counted(B)
    handle.refactorize(operator(1.1 - 2j))
    _, adjoint = handle.solve_counted(B, x0=previous, tolerance=1e-12)
    # past n_ref + Δ on the reused preconditioner, under its cap n_ref + 2Δ
    assert min(adjoint) > max(cold) + bddc._slack(2)
    handle.refactorize(operator(1.2 - 2j))
    handle.solve(B, x0=previous)
    assert len(builds) == 1


def test_a_bddc_handle_names_each_steps_action_and_reason(built, monkeypatch):
    def operator(shift):
        return _laplace(built, complex_valued=True, shift=shift, order=4)[0]

    def step(handle):
        return handle.last_action, handle.last_reason

    handle = prepare(operator(1 - 2j), symmetry="complex_symmetric", kind="bddc_gmres")
    assert step(handle) == ("factorized", "first")
    rng = np.random.default_rng(23)
    B = rng.standard_normal((handle.ndof, 2)) + 0j
    previous = handle.solve(B)
    handle.refactorize(operator(1.05 - 2j))
    assert step(handle) == ("reused", None)
    handle.solve(B, x0=previous)
    assert step(handle) == ("reused", None)
    # a solve without a guess runs on the reused preconditioner from zero in
    # a frequency sweep; elsewhere (an eigen reshift, a frequency alone) it
    # sets BDDC up at the new operator first
    handle.refactorize(operator(1.1 - 2j), frequency=1.0, sweep=True)
    previous = handle.solve(B)
    assert step(handle) == ("reused", None)
    handle.refactorize(operator(1.1 - 2j), frequency=1.0)
    previous = handle.solve(B)
    assert step(handle) == ("factorized", "cold solve")
    handle.refactorize(operator(1.1 - 2j))
    previous = handle.solve(B)
    assert step(handle) == ("factorized", "cold solve")
    # far away, a warm column caps (at n_ref, no slack) and sets BDDC up
    # inside the solve
    monkeypatch.setattr(krylov_handle, "_slack", lambda _: 0)
    handle.refactorize(operator(-40 + 1j))
    handle.solve(B, x0=previous)
    assert step(handle) == ("reused, capped, refactorized", "capped")
    handle._rebuild = True  # what a reused solve past n_ref + Δ leaves
    handle.refactorize(operator(-40.1 + 1j))
    assert step(handle) == ("factorized", "rebuild rule")
    handle.free()


def test_a_chain_of_reused_steps_ends_when_the_last_reaches_the_mean_cost():
    # the setup counts SETUP_ITERATIONS plus its own iterations; each reused
    # step adds its iterations; the chain ends at the first reused step whose
    # iterations reach the mean cost per step (a creeping fine sweep)
    steps = [48, 18, 20, 22, 22, 24, 26]
    ended = [krylov_handle._chain_ended(steps[:n]) for n in range(1, len(steps) + 1)]
    assert ended == [False] * 6 + [True]
    # a step on the fresh preconditioner alone never ends a chain, and a
    # three-point sweep at 1 % (setup, then two steps of about the same cost)
    assert not krylov_handle._chain_ended([46, 20])
    assert not krylov_handle._chain_ended([46, 20, 21])


def test_a_bddc_handle_ends_a_chain_of_reused_steps_and_a_capped_step_opens_one(
    built, monkeypatch
):
    def operator(shift):
        return _laplace(built, complex_valued=True, shift=shift, order=4)[0]

    def refactorize(handle, shift):
        handle.refactorize(operator(shift), frequency=1.0, sweep=True)
        return handle.last_action, handle.last_reason

    handle = prepare(operator(1 - 2j), symmetry="complex_symmetric", kind="bddc_gmres")
    rng = np.random.default_rng(41)
    B = rng.standard_normal((handle.ndof, 2)) + 0j
    previous = handle.solve(B)
    n_ref = handle._reference_iterations
    # the first step counts the setup and (floored at n_ref) its iterations
    assert refactorize(handle, 1.01 - 2j) == ("reused", None)
    assert handle._chain == [(krylov_handle.SETUP_ITERATIONS + 2 * n_ref) / 2]
    # a cheap reused step (per column, whatever its width) leaves the chain open
    handle._count_step([1, 1, 1])
    assert refactorize(handle, 1.02 - 2j) == ("reused", None)
    assert len(handle._chain) == 2
    # a step as costly as the mean per step ends it, before the next solve
    handle._count_step([100, 100])
    assert refactorize(handle, 1.03 - 2j) == ("factorized", "chain")
    assert handle._chain == []
    previous = handle.solve(B)
    # a capped column sets up inside the solve: the open chain is dropped
    assert refactorize(handle, 1.05 - 2j) == ("reused", None)
    handle._count_step([1, 1])
    assert refactorize(handle, 1.06 - 2j) == ("reused", None)
    assert len(handle._chain) == 2
    monkeypatch.setattr(krylov_handle, "_slack", lambda _: 0)
    handle.refactorize(operator(-40 + 1j), frequency=1.0, sweep=True)
    handle.solve(B, x0=previous)
    assert handle.last_action == "reused, capped, refactorized"
    assert refactorize(handle, -40.1 + 1j) == ("reused", None)
    assert len(handle._chain) == 1
    handle.free()


def test_a_bddc_handle_sets_up_before_a_step_an_octave_from_its_setup(
    built, monkeypatch
):
    def operator(shift, frequency):
        op, _ = _laplace(built, complex_valued=True, shift=shift, order=4)
        return dataclasses.replace(op, frequency=frequency)

    def step(handle):
        return handle.last_action, handle.last_reason

    builds = count_preconditioners(monkeypatch)
    handle = prepare(
        operator(1 - 2j, 10e9), symmetry="complex_symmetric", kind="bddc_gmres"
    )
    rng = np.random.default_rng(31)
    B = rng.standard_normal((handle.ndof, 2)) + 0j
    previous = handle.solve(B)
    # under an octave in either direction: reused
    for frequency in (15e9, 6e9):
        handle.refactorize(operator(1.05 - 2j, frequency), sweep=True)
        assert step(handle) == ("reused", None)
        previous = handle.solve(B, x0=previous)
    assert len(builds) == 1
    # an octave up (and not a step toward it): set up before the solve
    handle.refactorize(operator(1.1 - 2j, 20e9), sweep=True)
    assert step(handle) == ("factorized", "octave")
    assert len(builds) == 2
    previous = handle.solve(B, x0=previous)
    # and an octave down from that setup
    handle.refactorize(operator(1.1 - 2j, 10e9), sweep=True)
    assert step(handle) == ("factorized", "octave")
    # a step outside a sweep (an eigen reshift) never reads frequencies
    handle.solve(B, x0=previous)
    handle.refactorize(operator(1.1 - 2j, 100e9))
    assert step(handle)[1] != "octave"
    handle.free()


@pytest.mark.parametrize("kind", [*PLANNED, "bddc_gmres"])
def test_a_refactorization_checks_the_handle_under_its_lock(built, kind):
    # a handle freed while a refactorization waits for the lock is not
    # brought back: the refactorization reads the held state under the lock
    op, _ = _laplace(built, complex_valued=True, shift=1 - 2j)
    handle = prepare(op, symmetry="complex_symmetric", kind=kind)
    # PETSc's handle holds the process-wide lock: the gate replaces it here only
    gate = handle._lock = Gate()
    raised = []

    def refactorize():
        try:
            handle.refactorize(_laplace(built, complex_valued=True, shift=2j)[0])
        except RuntimeError as err:
            raised.append(err)

    with gate:
        worker = threading.Thread(target=refactorize)
        worker.start()
        assert gate.waiting.wait(timeout=30)
        handle.free()
    worker.join(timeout=30)
    assert [str(err) for err in raised] == ["This solver handle was freed."]
    assert handle.nbytes == 0


def _direct(built, symmetry):
    make = _advection if symmetry == "general" else _laplace_shifted
    return prepare(make(built)[0], symmetry=symmetry, kind="direct")


def _laplace_shifted(built):
    return _laplace(built, complex_valued=True, shift=1 - 2j)


CALLS = {
    "solve": lambda handle, b: handle.solve(b),
    "transposed solve": lambda handle, b: handle.solve(b, transpose=True),
    "apply": lambda handle, b: handle.apply(b),
    "transposed apply": lambda handle, b: handle.apply(b, transpose=True),
}


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("symmetry", ["complex_symmetric", "general"])
def test_a_direct_handle_freed_before_a_waiting_call_raises_freed(
    built, symmetry, call
):
    # the call passed its early check on a live handle and waits for the
    # lock: it reads the matrix and the inverse under the lock, after the free
    handle = _direct(built, symmetry)
    b = np.ones(handle.ndof, complex)
    gate = handle._lock = Gate()
    outcome = []

    def run():
        try:
            outcome.append(CALLS[call](handle, b))
        except Exception as err:  # noqa: BLE001 (the test reads what was raised)
            outcome.append(err)

    with gate:
        worker = threading.Thread(target=run)
        worker.start()
        assert gate.waiting.wait(timeout=30)
        handle.free()
    worker.join(timeout=30)
    (raised,) = outcome
    assert isinstance(raised, RuntimeError)
    assert str(raised) == "This solver handle was freed."


@pytest.mark.parametrize("symmetry", ["complex_symmetric", "general"])
def test_a_free_waits_for_a_running_direct_solve(built, symmetry, monkeypatch):
    handle = _direct(built, symmetry)
    b = np.ones(handle.ndof, complex)
    expected = handle.solve(b)
    gate = handle._lock = Gate()
    events = []
    freeing = threading.Thread(target=lambda: (handle.free(), events.append("freed")))
    check = handle._check_solvable

    def free_from_another_thread():
        # under the solve's lock: the free starts now and has to wait
        check()
        freeing.start()
        assert gate.waiting.wait(timeout=30)

    monkeypatch.setattr(handle, "_check_solvable", free_from_another_thread)
    X = handle.solve(b)
    events.append("solved")
    freeing.join(timeout=30)
    np.testing.assert_array_equal(X, expected)
    assert events[-1] == "freed"
    assert handle.nbytes == 0


def test_direct_ignores_the_initial_guess(built):
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j)
    handle = prepare(op, symmetry="complex_symmetric", kind="direct")
    b = np.ones(space.ndof, complex)
    np.testing.assert_array_equal(
        handle.solve(b, x0=np.ones(space.ndof)), handle.solve(b)
    )


def test_bddc_needs_the_fixed_dofs_marked_in_the_space(built):
    space = ngs.H1(built.mesh, order=2)
    u, v = space.TnT()
    form = ngs.BilinearForm(space, symmetric=True)
    form += ngs.grad(u) * ngs.grad(v) * quadrature.dx(2)
    free = space.FreeDofs() & ~space.GetDofs(built.mesh.Boundaries("top"))
    with pytest.raises(ValueError, match="Dirichlet"):
        prepare(Operator(form, free), symmetry="hermitian", kind="bddc_gmres")


def test_bddc_raises_when_it_does_not_converge(built, monkeypatch):
    tol = 1e-14
    cg = prepare(
        _laplace(built, order=4)[0],
        symmetry="hermitian",
        kind="bddc_gmres",
        tolerance=tol,
        maxiter=2,
    )
    rng = np.random.default_rng(6)
    with pytest.raises(
        gfem.LinearSolverConvergenceError, match=r"BDDC \+ CG did not converge"
    ) as raised:
        cg.solve(rng.standard_normal(cg.ndof))
    assert isinstance(raised.value, RuntimeError)
    # outside a sweep the error carries no frequency and no partial result
    assert raised.value.frequency is None
    assert raised.value.unsolved is None
    assert raised.value.result is None

    # an estimate stalled just above the tolerance reads as above it
    def stall(self, **_):
        self.CheckResidual(1.0)
        while not self.CheckResidual(1.04 * tol):
            pass

    gmres = prepare(
        _laplace(built, complex_valued=True, shift=1 - 2j, order=4)[0],
        symmetry="complex_symmetric",
        kind="bddc_gmres",
        tolerance=tol,
        maxiter=2,
    )
    monkeypatch.setattr(Gmres, "_SolveImpl", stall)
    with pytest.raises(
        gfem.LinearSolverConvergenceError, match=r"BDDC \+ GMRES did not converge"
    ) as raised:
        gmres.solve(rng.standard_normal(gmres.ndof) + 0j)
    reached = re.search(r"reached (\S+)\)", str(raised.value))
    assert reached is not None
    assert float(reached.group(1)) > tol


def _break_down(monkeypatch, solver, *, times):
    """Stop the first ``times`` solves of ``solver`` after two residual checks.

    As NGSolve 6.2.2608's GMRES leaves on an Arnoldi breakdown: before its
    stopping test, with the residual estimate above the tolerance (the
    iterate here is right). Returns each solve's iterations.
    """
    original = solver._SolveImpl
    iterations = []

    def solve(self, rhs, sol):
        maxiter = self.maxiter
        if len(iterations) < times:
            self.maxiter = min(2, maxiter)
        try:
            original(self, rhs=rhs, sol=sol)
        finally:
            self.maxiter = maxiter
        iterations.append(self.iterations)

    monkeypatch.setattr(solver, "_SolveImpl", solve)
    return iterations


@pytest.mark.parametrize(
    ("symmetry", "warm"),
    [("complex_symmetric", False), ("complex_symmetric", True), ("hermitian", False)],
)
def test_bddc_gmres_does_not_accept_a_breakdown_above_the_tolerance(
    built, monkeypatch, symmetry, warm
):
    # an early stop restarts once from its iterate, then meets the usual test
    shift = 1 - 2j if symmetry == "complex_symmetric" else 0.0
    krylov = Gmres if shift else ngs.solvers.CGSolver

    def operator():
        return _laplace(built, complex_valued=bool(shift), shift=shift, order=4)[0]

    handle = prepare(operator(), symmetry=symmetry, kind="bddc_gmres", tolerance=1e-10)
    rng = np.random.default_rng(15)
    B = rng.standard_normal(handle.ndof) * (1 + 1j if shift else 1)
    x0 = np.zeros_like(B) if warm else None
    exact = prepare(operator(), symmetry=symmetry, kind="direct").solve(B)
    with monkeypatch.context() as patch:
        iterations = _break_down(patch, krylov, times=1)
        X, (spent,) = handle.solve_counted(B, x0=x0)
    np.testing.assert_allclose(X, exact, atol=1e-8 * np.abs(exact).max())
    assert len(iterations) == 2  # the short stop and its restart
    assert iterations[0] == 2
    assert spent == sum(iterations)
    # a restart that stops short too raises
    _break_down(monkeypatch, krylov, times=2)
    with pytest.raises(gfem.LinearSolverConvergenceError, match="converge") as raised:
        handle.solve(B, x0=x0)
    assert "stopped short of the tolerance after 4 iterations" in str(raised.value)


def test_freed_bddc_handle_refuses_to_solve(built):
    handle = prepare(_laplace(built)[0], symmetry="hermitian", kind="bddc_gmres")
    handle.free()
    assert handle.nbytes == 0
    with pytest.raises(RuntimeError, match="freed"):
        handle.solve(np.ones(handle.ndof))


# --- SciPy matrices ---------------------------------------------------------------


def test_direct_factorizes_a_scipy_spd_matrix():
    import scipy.sparse as sp

    n = 50
    A = sp.diags([-np.ones(n - 1), 2.5 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])
    handle = factorize(A)
    rng = np.random.default_rng(7)
    b = rng.standard_normal(n)
    np.testing.assert_allclose(A @ handle.solve(b), b, atol=1e-12)
    B = rng.standard_normal((n, 2))
    np.testing.assert_allclose(A @ handle.solve(B), B, atol=1e-12)
    # the direct backend's factorization (tests/unit/test_linalg_mkl.py)
    assert type(handle._inverse).__name__.startswith(
        ("SparseCholesky", "GfemPardiso", "GfemRslab")
    )
    with pytest.raises(ValueError, match="square"):
        factorize(sp.eye(3, 4))


# --- low-rank updates -------------------------------------------------------------


def _update(space, rng, p=2):
    free = np.array(list(space.FreeDofs()))
    U = rng.standard_normal((space.ndof, p)) + 1j * rng.standard_normal((space.ndof, p))
    U[~free] = 0  # an update lives on the free DOFs
    C = rng.standard_normal((p, p)) + 1j * rng.standard_normal((p, p))
    return U, C, free


@pytest.mark.parametrize(
    ("kind", "petsc_options"),
    [
        ("direct", ()),
        ("bddc_gmres", ()),
        pytest.param(
            "petsc",
            (("ksp_type", "gmres"), ("pc_type", "jacobi")),
            marks=pytest.mark.petsc,
        ),
    ],
)
def test_a_solve_counts_the_krylov_iterations_of_each_column(
    built, kind, petsc_options
):
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j, order=4)
    base = prepare(
        op,
        symmetry="complex_symmetric",
        kind=kind,
        tolerance=1e-10,
        petsc_options=petsc_options,
    )
    rng = np.random.default_rng(23)
    B = rng.standard_normal((space.ndof, 3)) + 0j
    X, its = base.solve_counted(B)
    np.testing.assert_allclose(X, base.solve(B), rtol=1e-12)
    if kind == "direct":
        assert its == ()
    else:
        assert len(its) == 3
        assert all(isinstance(n, int) and n > 0 for n in its)
    # the update's own columns are never counted: the first solve puts B
    # and U in one base solve, the next ones B alone
    U, C, _ = _update(space, rng)
    handle = low_rank_update(base, U, C + C.T)
    for _ in range(2):
        assert len(handle.solve_counted(B)[1]) == (0 if kind == "direct" else 3)


@pytest.mark.parametrize(
    "kind", ["direct", "bddc_gmres", pytest.param("petsc", marks=pytest.mark.petsc)]
)
def test_a_low_rank_update_solves_the_updated_operator(built, kind):
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j)
    rng = np.random.default_rng(9)
    U, C, free = _update(space, rng)
    C = C + C.T  # complex symmetric, as a wave port's correction
    base = prepare(op, symmetry="complex_symmetric", kind=kind, tolerance=1e-10)
    handle = low_rank_update(base, U, C)
    B = rng.standard_normal((space.ndof, 3)) + 0j
    X = handle.solve(B)
    A = _dense(base, space.ndof) + U @ C @ U.T
    np.testing.assert_allclose(handle.apply(X), A @ X, atol=1e-10 * np.abs(A @ X).max())
    np.testing.assert_allclose((A @ X)[free], B[free], atol=1e-8 * np.abs(B).max())
    np.testing.assert_array_equal(X[~free], 0)
    np.testing.assert_allclose(
        handle.solve(B, transpose=True), X, atol=1e-8 * np.abs(X).max()
    )
    np.testing.assert_allclose(handle.solve(B[:, 0]), X[:, 0], rtol=1e-8)
    assert handle.kind == kind
    assert handle.ndof == base.ndof
    assert handle.nbytes >= base.nbytes
    if kind == "bddc_gmres":
        x0 = handle.solve(B[:, :2], x0=X[:, :2])
        np.testing.assert_allclose(x0, X[:, :2], atol=1e-8 * np.abs(X).max())
    handle.free()
    with pytest.raises(RuntimeError, match="freed"):
        handle.solve(B)


def test_a_low_rank_update_transposes_its_coefficients(built):
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j)
    rng = np.random.default_rng(10)
    U, C, free = _update(space, rng, p=3)  # C not symmetric
    handle = low_rank_update(
        prepare(op, symmetry="complex_symmetric", kind="direct"), U, C
    )
    A = _dense(handle, space.ndof)  # apply includes the update
    b = rng.standard_normal(space.ndof) + 1j * rng.standard_normal(space.ndof)
    x = handle.solve(b, transpose=True)
    np.testing.assert_allclose((A.T @ x)[free], b[free], atol=1e-9 * np.abs(b).max())
    x = handle.solve(b)
    np.testing.assert_allclose((A @ x)[free], b[free], atol=1e-9 * np.abs(b).max())


def test_a_zero_update_is_the_operator_itself(built):
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j)
    base = prepare(op, symmetry="complex_symmetric", kind="direct")
    rng = np.random.default_rng(11)
    U, _, _ = _update(space, rng)
    b = rng.standard_normal(space.ndof) + 0j
    x = low_rank_update(base, U, np.zeros((2, 2))).solve(b)
    np.testing.assert_allclose(x, base.solve(b), atol=1e-12 * np.abs(x).max())


def test_a_borrowing_low_rank_update_frees_only_its_own_columns(built):
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j)
    rng = np.random.default_rng(13)
    U, C, _ = _update(space, rng)
    base = prepare(op, symmetry="complex_symmetric", kind="direct")
    b = rng.standard_normal(space.ndof) + 0j
    x = base.solve(b)
    handle = low_rank_update(base, U, C, borrow=True)
    handle.solve(b)
    handle.free()
    assert handle.nbytes == 0
    with pytest.raises(RuntimeError, match="freed"):
        handle.solve(b)
    np.testing.assert_array_equal(base.solve(b), x)  # the base is still usable


def _free_block(handle, free):
    """The dense operator of ``handle`` on the free DOFs (the update included)."""
    n = handle.ndof
    return handle.apply(np.eye(n))[np.ix_(free, free)]


@pytest.mark.parametrize("transpose", [False, True])
def test_a_low_rank_update_with_a_right_factor_solves_a_plus_u_c_vt(built, transpose):
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j)
    rng = np.random.default_rng(31)
    U, C, free = _update(space, rng, p=3)
    V, _, _ = _update(space, rng, p=3)
    # unit-sized columns: an update of A's size, A + W well conditioned
    U, V = U / np.sqrt(space.ndof), V / np.sqrt(space.ndof)
    base = prepare(op, symmetry="complex_symmetric", kind="direct")
    A = _free_block(base, free)
    handle = low_rank_update(base, U, C, right=V)
    W = U[free] @ C @ V[free].T
    dense = (A + W).T if transpose else A + W
    applied = handle.apply(np.eye(space.ndof), transpose=transpose)
    np.testing.assert_allclose(
        applied[np.ix_(free, free)], dense, rtol=0, atol=1e-12 * np.abs(dense).max()
    )
    B = rng.standard_normal((space.ndof, 2)) + 1j * rng.standard_normal((space.ndof, 2))
    X = handle.solve(B, transpose=transpose)
    want = np.linalg.solve(dense, B[free])
    np.testing.assert_allclose(X[free], want, rtol=0, atol=1e-12 * np.abs(want).max())
    np.testing.assert_array_equal(X[~free], 0)


def test_a_low_rank_update_without_a_right_factor_uses_u_on_both_sides(built):
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j)
    rng = np.random.default_rng(32)
    U, C, _ = _update(space, rng, p=3)
    B = rng.standard_normal((space.ndof, 2)) + 0j
    base = prepare(op, symmetry="complex_symmetric", kind="direct")
    for transpose in (False, True):
        plain = low_rank_update(base, U, C, borrow=True)
        right = low_rank_update(base, U, C, right=U, borrow=True)
        # the same arithmetic, bit for bit
        np.testing.assert_array_equal(
            plain.solve(B, transpose=transpose), right.solve(B, transpose=transpose)
        )
        np.testing.assert_array_equal(
            plain.apply(B, transpose=transpose), right.apply(B, transpose=transpose)
        )


def _shifted(space, rng, shifts):
    """``U``, ``V`` and the diagonal ``C`` of ``shifts`` (the Floquet form)."""
    U, _, free = _update(space, rng, p=len(shifts))
    return U, np.conj(U), np.diag(np.asarray(shifts, complex)), free


@pytest.mark.parametrize("transpose", [False, True])
def test_a_row_scaled_capacitance_solves_like_the_plain_one(built, transpose):
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j)
    rng = np.random.default_rng(33)
    # small, order-one and very large shifts: some rows are scaled, some not
    U, V, C, free = _shifted(space, rng, [1e-3 + 2e-3j, 0.7 - 0.2j, 3e7j, -5e9])
    base = prepare(op, symmetry="complex_symmetric", kind="direct")
    B = rng.standard_normal((space.ndof, 2)) + 1j * rng.standard_normal((space.ndof, 2))
    plain = low_rank_update(base, U, C, right=V, borrow=True)
    scaled = low_rank_update(base, U, C, right=V, row_scaled=True, borrow=True)
    want = plain.solve(B, transpose=transpose)
    got = scaled.solve(B, transpose=transpose)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * np.abs(want).max())
    # and both solve the updated operator
    A = _free_block(base, free) + U[free] @ C @ V[free].T
    dense = A.T if transpose else A
    np.testing.assert_allclose(
        dense @ got[free],
        B[free],
        rtol=0,
        atol=1e-9 * np.abs(B).max() * np.abs(C).max(),
    )


@pytest.mark.parametrize("transpose", [False, True])
def test_an_infinite_shift_is_an_exact_constraint_row(built, transpose):
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j)
    rng = np.random.default_rng(34)
    U, V, C, _ = _shifted(space, rng, [0.3 + 0.1j, 0.0, 2.0 - 1j])
    infinite = np.array([False, True, False])
    base = prepare(op, symmetry="complex_symmetric", kind="direct")
    B = rng.standard_normal((space.ndof, 2)) + 1j * rng.standard_normal((space.ndof, 2))
    handle = low_rank_update(
        base, U, C, right=V, infinite=infinite, row_scaled=True, borrow=True
    )
    X = handle.solve(B, transpose=transpose)
    assert np.all(np.isfinite(X))
    # the constrained row's projection (V^T x forward, U^T x transposed) is
    # zero, to the round-off of its products
    row = (U if transpose else V)[:, 1]
    scale = np.linalg.norm(row) * np.linalg.norm(X, axis=0)
    assert np.all(np.abs(row @ X) <= 1e-14 * scale)
    # the limit of a growing finite shift
    big = C.copy()
    big[1, 1] = 1e13
    near = low_rank_update(base, U, big, right=V, row_scaled=True, borrow=True)
    want = near.solve(B, transpose=transpose)
    np.testing.assert_allclose(X, want, rtol=0, atol=1e-10 * np.abs(want).max())


def test_an_infinite_shift_has_no_product(built):
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j)
    rng = np.random.default_rng(35)
    U, V, C, _ = _shifted(space, rng, [1.0, 0.0])
    handle = low_rank_update(
        prepare(op, symmetry="complex_symmetric", kind="direct"),
        U,
        C,
        right=V,
        infinite=np.array([False, True]),
    )
    with pytest.raises(ValueError, match="infinite"):
        handle.apply(np.ones(space.ndof, complex))


def _nonsymmetric(complex_valued):
    """A 40x40 sparse nonsymmetric matrix, diagonally dominant (condition ~ 5)."""
    rng = np.random.default_rng(3)
    n = 40
    a = sp.random(n, n, density=0.15, random_state=3, format="csc")
    if complex_valued:
        a = a + 1j * sp.random(n, n, density=0.15, random_state=4, format="csc")
    a = a + sp.diags(np.full(n, 6.0) + (1j if complex_valued else 0.0))
    b = rng.standard_normal((n, 3))
    if complex_valued:
        b = b + 1j * rng.standard_normal((n, 3))
    return a.tocsc(), b


@pytest.mark.parametrize("complex_valued", [False, True], ids=["real", "complex"])
def test_a_general_matrix_factorizes_with_its_transposed_solve(complex_valued):
    # Diagonally dominant (diagonal 6, off-diagonal row sums about 3), so the
    # condition number is below 10 and the LU's backward error about 1e-15: the
    # normwise forward error is backward error times condition number, below
    # 1e-14 (measured 2e-14 relative on the transposed solve at worst). The
    # comparison is normwise, since entries as small as 6e-5 of the largest
    # carry an absolute error of the largest's round-off; 1e-12 leaves a
    # decade and a half over the measured one.
    a, b = _nonsymmetric(complex_valued)
    handle = factorize(a, general=True)
    try:
        for x, ref in (
            (handle.solve(b), spla.spsolve(a, b)),
            (handle.solve(b, transpose=True), spla.spsolve(a.T.tocsc(), b)),
        ):
            assert np.max(np.abs(x - ref)) <= 1e-12 * np.max(np.abs(ref))
    finally:
        handle.free()


def test_a_complex_matrix_needs_general():
    a, _ = _nonsymmetric(True)
    with pytest.raises(ValueError, match="general=True"):
        factorize(a)


# --- low-rank updates inside the Krylov operator ----------------------------------


def _preconditioned(handle, free, update):
    """``P (A + U C Vᵀ)`` on the free DOFs, dense, and ``A + U C Vᵀ`` there.

    ``P`` is the held preconditioner applied to the unit vectors; ``update`` is
    the dense update (zero for none).
    """
    n = handle.ndof
    M = (handle.apply(np.eye(n)) + update)[np.ix_(free, free)]
    pre = handle._preconditioner.mat
    vec, img = (
        ngs.la.CreateVVector(n, complex=True),
        ngs.la.CreateVVector(n, complex=True),
    )
    P = np.zeros((n, n), complex)
    for j in range(n):
        vec[:] = 0
        vec.FV().NumPy()[j] = 1
        img.data = pre * vec
        P[:, j] = img.FV().NumPy()
    return P[np.ix_(free, free)] @ M, M


def _krylov_base(built, tolerance=1e-10, shift=1 - 2j, order=2):
    op, space = _laplace(built, complex_valued=True, shift=shift, order=order)
    base = prepare(
        op, symmetry="complex_symmetric", kind="bddc_gmres", tolerance=tolerance
    )
    return base, space


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("general", [False, True])
def test_a_krylov_update_solves_a_plus_u_c_vt(built, general, transpose):
    tolerance = 1e-10
    base, space = _krylov_base(built, tolerance)
    rng = np.random.default_rng(41)
    U, C, free = _update(space, rng, p=3)
    if general:
        V, _, _ = _update(space, rng, p=3)
    else:
        V, C = U, C + C.T  # a wave port's complex symmetric U C Uᵀ
    # an update of the size of A, so A + W is well conditioned and still felt
    dense = U @ C @ V.T
    C = (
        C
        * np.linalg.norm(base.apply(np.eye(space.ndof))[np.ix_(free, free)], 2)
        / (np.linalg.norm(dense, 2))
    )
    handle = KrylovUpdate(base, U, C, right=V if general else None, borrow=True)
    dense = U @ C @ V.T
    PM, M = _preconditioned(base, free, dense)
    if transpose:
        M = M.T
    B = rng.standard_normal((space.ndof, 3)) + 1j * rng.standard_normal((space.ndof, 3))
    X, its = handle.solve_counted(B, transpose=transpose)
    assert len(its) == 3
    want = np.linalg.solve(M, B[free])
    # GMRES stops each column at |P r| <= tau |P b| (cold, from x = 0), so the
    # error is at most |(P M)^-1| tau |P b| <= cond(P M) tau |x| (2-norm; the
    # reference's own round-off, eps cond(M), is 1e-14 and below). The
    # transposed system has the same P M up to the symmetric base's own
    # transpose, and its condition is read off the forward one.
    kappa = np.linalg.cond(PM)
    assert kappa * tolerance < 1e-4  # the bound below is a real check
    err = np.linalg.norm(X[free] - want, axis=0)
    assert np.all(err <= kappa * tolerance * np.linalg.norm(want, axis=0))
    np.testing.assert_array_equal(X[~free], 0)
    # the product is the sum's
    applied = handle.apply(X, transpose=transpose)
    reference = (
        base.apply(X, transpose=transpose)
        + ((V @ C.T @ U.T) if transpose else dense) @ X
    )
    # the same sums of products in one order: round-off only
    np.testing.assert_allclose(
        applied, reference, rtol=0, atol=1e-13 * np.abs(reference).max()
    )


def test_a_krylov_update_borrows_or_owns_its_base(built):
    base, space = _krylov_base(built)
    rng = np.random.default_rng(42)
    U, C, _ = _update(space, rng)
    b = rng.standard_normal(space.ndof) + 0j
    x = base.solve(b)
    borrowing = KrylovUpdate(base, U / space.ndof, C, borrow=True)
    borrowing.solve(b)
    assert borrowing.nbytes > base.nbytes
    borrowing.free()
    assert borrowing.nbytes == 0
    with pytest.raises(RuntimeError, match="freed"):
        borrowing.solve(b)
    # the base is usable, and its solve is untouched by the update that ended
    np.testing.assert_array_equal(base.solve(b), x)
    owning = KrylovUpdate(base, U / space.ndof, C)
    owning.free()
    with pytest.raises(RuntimeError, match="freed"):
        base.solve(b)


def test_a_krylov_update_leaves_the_bare_handles_solve_unchanged(built):
    base, space = _krylov_base(built)
    rng = np.random.default_rng(43)
    U, C, _ = _update(space, rng)
    B = rng.standard_normal((space.ndof, 2)) + 0j
    before = base.solve_counted(B)
    KrylovUpdate(base, U / space.ndof, C, borrow=True).solve(B)
    # same calls on the same preconditioner: bit for bit
    after = base.solve_counted(B)
    np.testing.assert_array_equal(after[0], before[0])
    assert after[1] == before[1]
    assert base._update is None


def test_the_held_matrix_reads_the_update_once(built, monkeypatch):
    # a solve looks its form up before it takes the lock, so the update of a
    # solve running on another thread can end between a check and its use
    base, space = _krylov_base(built)
    U, C, _ = _update(space, np.random.default_rng(46))
    update = LowRank(U, C, U, layout=base.layout)
    reads = iter([update, None, None])
    monkeypatch.setattr(
        krylov_handle.KrylovHandle,
        "_update",
        property(lambda _: next(reads)),
        raising=True,
    )
    matrix, _, _ = base._held()
    # the read that saw the update is the one used
    x = np.ones(space.ndof, complex)
    vec = matrix.CreateColVector()
    vec.FV().NumPy()[:] = x
    out = (matrix * vec).Evaluate().FV().NumPy()
    np.testing.assert_allclose(
        out, base.apply(x) + U @ (C @ (U.T @ x)), rtol=1e-13, atol=0
    )


def test_a_krylov_update_refuses_a_hermitian_or_real_base(built):
    op, space = _laplace(built, complex_valued=True, shift=1.0)
    U, C, _ = _update(space, np.random.default_rng(44))
    hermitian = prepare(op, symmetry="hermitian", kind="bddc_gmres")
    with pytest.raises(ValueError, match="complex GMRES"):
        KrylovUpdate(hermitian, U, C)
    op, space = _laplace(built, complex_valued=False, shift=1.0)
    real = prepare(op, symmetry="symmetric", kind="bddc_gmres")
    with pytest.raises(ValueError, match="complex GMRES"):
        KrylovUpdate(real, U.real, C.real)


def test_a_krylov_update_warm_start_and_caps_follow_the_base(built):
    tolerance = 1e-8
    base, space = _krylov_base(built, tolerance)
    rng = np.random.default_rng(45)
    U, C, free = _update(space, rng, p=2)
    U, C = U / np.sqrt(space.ndof), C + C.T
    handle = KrylovUpdate(base, U, C, borrow=True)
    B = rng.standard_normal((space.ndof, 2)) + 0j
    X, cold = handle.solve_counted(B)
    # a warm start from the solution: the stopping test is |P b|-relative, so
    # a good guess stops at once; and the bad-guess test reads A + W
    again, warm = handle.solve_counted(B, x0=X)
    assert max(warm) < min(cold)
    PM, _ = _preconditioned(base, free, U @ C @ U.T)
    kappa = np.linalg.cond(PM)
    # both solves are within kappa tau |x| of the truth, so of each other
    scale = np.linalg.norm(X, axis=0)
    assert np.all(np.linalg.norm(again - X, axis=0) <= 2 * kappa * tolerance * scale)
    # a refactorization keeps the preconditioner; the update is the next solve's
    op, _ = _laplace(built, complex_valued=True, shift=1.1 - 2j)
    base.refactorize(op, sweep=True)
    reused, W = base._preconditioner, U @ C @ U.T
    PM2, M2 = _preconditioned(base, free, W)
    Y, _ = handle.solve_counted(B, x0=X)
    want = np.linalg.solve(M2, B[free])
    kappa2 = np.linalg.cond(PM2)
    if base._preconditioner is not reused:
        # a column that capped rebuilt the preconditioner and ended on it
        kappa2 = max(kappa2, np.linalg.cond(_preconditioned(base, free, W)[0]))
    # a reused preconditioner solves to REUSED_TOLERANCE tau, a column that
    # caps ends at tau on the rebuilt one: each within its P's cond(P M) tau
    # |x|, so within the larger
    assert np.all(
        np.linalg.norm(Y[free] - want, axis=0)
        <= kappa2 * tolerance * np.linalg.norm(want, axis=0)
    )
