"""rslab as the direct backend (the ``rslab`` extra), against NGSolve's own."""

import ngsolve as ngs
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._engine import quadrature
from gfem._engine.mesh import to_ngsolve
from gfem._linalg import Operator, direct, pardiso, prepare, rslab

rs = pytest.importorskip("rslab")

#: float64 unit round-off, :math:`u = 2^{-53}`.
U = float(np.finfo(float).eps) / 2


@pytest.fixture(autouse=True)
def forced_rslab(monkeypatch):
    """rslab, even where MKL is installed (PARDISO would come first)."""
    monkeypatch.setattr(pardiso, "pardiso_available", lambda: False)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    path = tmp_path_factory.mktemp("mesh") / "box.msh"
    sm.write_msh22(path, sm.plate(1.0, 1.0, (("box", 1.0),), (2, 2, 2)))
    return to_ngsolve(gfem.Mesh.from_gmsh(path))


def _operator(built, kind, shift=1 - 2j):
    """A real symmetric, complex symmetric or general (drift) operator."""
    complex_valued = kind != "real"
    space = ngs.H1(built.mesh, order=2, dirichlet="bottom|top", complex=complex_valued)
    u, v = space.TnT()
    form = ngs.BilinearForm(space, symmetric=kind != "general")
    shift = 1.0 + shift.real if kind == "real" else shift
    form += (ngs.grad(u) * ngs.grad(v) + shift * u * v) * quadrature.dx(2)
    if kind == "general":
        form += (
            ngs.InnerProduct(ngs.CF((3.0, 1.0, 0.0)), ngs.grad(u))
            * v
            * quadrature.dx(2)
        )
    return Operator(form, space.FreeDofs()), space


SYMMETRY = {
    "real": "hermitian",
    "complex_symmetric": "complex_symmetric",
    "general": "general",
}
KINDS = list(SYMMETRY)


def _handle(op, kind):
    return prepare(op, symmetry=SYMMETRY[kind], kind="direct")


def _reference(op, kind, monkeypatch):
    """The same handle on NGSolve's sparse Cholesky / UMFPACK."""
    with monkeypatch.context() as patch:
        patch.setattr(rslab, "rslab_available", lambda: False)
        return _handle(op, kind)


def _loads(n, complex_valued, columns=3):
    rng = np.random.default_rng(7)
    B = rng.standard_normal((n, columns))
    return B + 1j * rng.standard_normal((n, columns)) if complex_valued else B


def _tolerance(handle, n):
    r"""Relative solution difference two backward-stable solvers can differ by.

    Each solution is within :math:`c\,\kappa u` of the exact one (backward
    error :math:`c u` with :math:`c` a modest growth factor, times the
    condition number :math:`\kappa` of the operator); two of them differ by
    twice that. The matrices here are a few hundred DOFs, so :math:`c` is
    taken as 100 (a 50-fold margin over the measured backward errors, which
    are a few :math:`u`).
    """
    A = handle.apply(np.eye(n))
    free = np.abs(A).sum(axis=0) > 0
    kappa = np.linalg.cond(A[np.ix_(free, free)])
    return 2 * 100 * kappa * U


@pytest.mark.parametrize("kind", KINDS)
def test_rslab_is_the_backend_and_matches_the_ngsolve_one(built, monkeypatch, kind):
    op, space = _operator(built, kind)
    handle = _handle(op, kind)
    assert isinstance(handle._factors, rslab.RslabFactors)
    name = rslab.SYMMETRIC if kind != "general" else rslab.GENERAL
    assert type(handle._solver).__name__.startswith("GfemRslab")
    assert rslab.rslab_inverse(SYMMETRY[kind], is_complex=kind != "real") == name
    assert handle._factors.refine == (kind != "general")
    reference = _reference(op, kind, monkeypatch)
    assert isinstance(reference._factors, direct.UpdateFactors)
    n = space.ndof
    B = _loads(n, kind != "real")
    tol = _tolerance(reference, n)
    X, Y = handle.solve(B), reference.solve(B)
    assert np.linalg.norm(X - Y) <= tol * np.linalg.norm(Y)
    # the transposed solve (on the same factors) and the one-column solve
    Xt, Yt = handle.solve(B, transpose=True), reference.solve(B, transpose=True)
    assert np.linalg.norm(Xt - Yt) <= tol * np.linalg.norm(Yt)
    x = handle.solve(B[:, 0])
    assert np.linalg.norm(x - Y[:, 0]) <= tol * np.linalg.norm(Y[:, 0])
    if kind == "general":
        # the drift makes A^T != A: the transposed solve is not the solve
        assert np.linalg.norm(Xt - X) > 1e-3 * np.linalg.norm(X)
    else:
        # A^T = A: both are one solve, to round-off, not bitwise (a refined
        # block is not guaranteed to stop at the same step)
        assert np.linalg.norm(Xt - X) <= tol * np.linalg.norm(X)


@pytest.mark.parametrize("kind", KINDS)
def test_refactorize_at_a_second_frequency(built, monkeypatch, kind):
    op, space = _operator(built, kind)
    handle = _handle(op, kind)
    other, _ = _operator(built, kind, shift=3 + 1j)
    handle.refactorize(other)
    reference = _reference(other, kind, monkeypatch)
    B = _loads(space.ndof, kind != "real")
    Y = reference.solve(B)
    X = handle.solve(B)
    assert np.linalg.norm(X - Y) <= _tolerance(reference, space.ndof) * np.linalg.norm(
        Y
    )
    # the analysis was kept: the same inverse object factors the new values
    assert isinstance(handle._factors, rslab.RslabFactors)


@pytest.mark.parametrize("kind", KINDS)
def test_release_drops_the_factor_and_refactorize_restores_it(built, monkeypatch, kind):
    op, space = _operator(built, kind)
    handle = _handle(op, kind)
    held = handle.nbytes
    factor = handle.factor_bytes
    assert factor > 0
    assert held > factor
    handle.release_factors()
    assert handle.released
    assert handle.factor_bytes == 0
    assert handle.nbytes == held - factor
    B = _loads(space.ndof, kind != "real")
    with pytest.raises(RuntimeError):
        handle.solve(B)
    other, _ = _operator(built, kind, shift=2 - 1j)
    handle.refactorize(other)
    assert not handle.released
    assert handle.factor_bytes > 0
    reference = _reference(other, kind, monkeypatch)
    Y = reference.solve(B)
    X = handle.solve(B)
    assert np.linalg.norm(X - Y) <= _tolerance(reference, space.ndof) * np.linalg.norm(
        Y
    )


def test_the_model_ratio_follows_the_factor_nonzeros(built):
    op, _space = _operator(built, "complex_symmetric")
    handle = _handle(op, "complex_symmetric")
    factors = handle._factors
    free = op.freedofs.NumSet()
    nonzeros = float(factors.inverse._gfem_symbolic.factor_nnz)
    assert nonzeros >= free  # at least the diagonal
    assert factors.model_ratio() == pytest.approx(
        direct.cholesky_ratio(nonzeros, free), rel=1e-15
    )
    assert factors.model_ratio() > 0
    # a few hundred DOFs: far below the floor under which reuse is not tried
    assert not factors.above_floor()
    assert handle._rule is not None


def test_cholesky_preference_still_picks_sparse_cholesky(built):
    op, _space = _operator(built, "complex_symmetric")
    op.form.Assemble()
    handle = direct.DirectHandle(
        op.form.mat, op.freedofs, "complex_symmetric", is_complex=True, cholesky=True
    )
    assert isinstance(handle._factors, direct.UpdateFactors)
    # a general operator has no sparse Cholesky: the preference is ignored
    gen, _ = _operator(built, "general")
    gen.form.Assemble()
    handle = direct.DirectHandle(
        gen.form.mat, gen.freedofs, "general", is_complex=True, cholesky=True
    )
    assert isinstance(handle._factors, rslab.RslabFactors)


def test_pardiso_comes_before_rslab(built, monkeypatch):
    # the order is a choice of `_factor`: PARDISO's name wins when it has one
    monkeypatch.setattr(direct, "pardiso_inverse", lambda *_, **__: "sparsecholesky")
    op, _ = _operator(built, "complex_symmetric")
    handle = _handle(op, "complex_symmetric")
    assert isinstance(handle._factors, direct.PardisoFactors)


@pytest.mark.usefixtures("ngsolve_threads")
def test_the_solver_follows_the_task_managers_thread_count(built):
    op, space = _operator(built, "complex_symmetric")
    B = _loads(space.ndof, True)
    saved_rslab = rs.threads()
    try:
        ngs.SetNumThreads(3)
        with ngs.TaskManager():
            inside = _handle(op, "complex_symmetric")
        outside = _handle(op, "complex_symmetric")
        assert inside._solver._gfem_threads == 3
        # no TaskManager: one thread, never rslab's own default of 4
        assert outside._solver._gfem_threads == 1
        # every call sets its handle's count, whatever ran in between
        rs.set_threads(2)
        inside.solve(B)
        assert rs.threads() == 3
        outside.solve(B)
        assert rs.threads() == 1
        inside.refactorize(_operator(built, "complex_symmetric", shift=2j)[0])
        assert rs.threads() == 3
    finally:
        rs.set_threads(saved_rslab)


@pytest.mark.usefixtures("ngsolve_threads")
def test_threaded_and_serial_solves_agree_to_round_off(built):
    # threaded solves sum in a run-dependent order: round-off, not bitwise
    op, space = _operator(built, "complex_symmetric")
    B = _loads(space.ndof, True)
    ngs.SetNumThreads(3)
    with ngs.TaskManager():
        threaded = _handle(op, "complex_symmetric")
    serial = _handle(op, "complex_symmetric")
    X, Y = threaded.solve(B), serial.solve(B)
    tol = _tolerance(serial, space.ndof)
    assert np.linalg.norm(X - Y) <= tol * np.linalg.norm(Y)


def test_without_rslab_the_inverse_name_is_none(monkeypatch):
    monkeypatch.setattr(rslab, "rslab_available", lambda: False)
    assert rslab.rslab_inverse("general", is_complex=True) is None


def test_an_all_free_operator_is_factored_without_projecting_it():
    # every DOF free: NGSolve factors the matrix itself (no free-DOF mask)
    mesh = ngs.Mesh(ngs.unit_cube.GenerateMesh(maxh=0.6))
    space = ngs.H1(mesh, order=2, complex=True)
    u, v = space.TnT()
    form = ngs.BilinearForm(space, symmetric=True)
    form += (ngs.grad(u) * ngs.grad(v) + (1 - 2j) * u * v) * quadrature.dx(2)
    form.Assemble()
    free = space.FreeDofs()
    assert free.NumSet() == space.ndof
    handle = direct.DirectHandle(form.mat, free, "complex_symmetric", is_complex=True)
    assert isinstance(handle._factors, rslab.RslabFactors)
    B = _loads(space.ndof, True)
    X = handle.solve(B)
    A = form.mat.ToDense().NumPy()
    # backward error of a refined solve: a few u per entry-sum, with a growth
    # margin of 100 (the matrix is well conditioned: shift of modulus 2.2)
    residual = np.abs(A @ X - B).max()
    assert residual <= 100 * U * np.abs(A).sum(axis=1).max() * np.abs(X).max()


@pytest.mark.parametrize("kind", ["real", "general"])
def test_the_bytes_count_what_stays_resident_after_a_release(built, kind):
    op, _space = _operator(built, kind)
    handle = _handle(op, kind)
    solver = handle._solver
    symbolic = int(solver._gfem_symbolic.heap_bytes)
    # the free-DOF block the inverse copies (the operator has fixed DOFs)
    inner = direct.host_bytes(solver.GetInnerMatrix())
    assert symbolic > 0
    assert inner > 0
    assert handle.factor_bytes == int(solver._gfem_numeric.heap_bytes)
    factors = handle._factors
    assert factors.nbytes == handle.factor_bytes + symbolic + inner
    handle.release_factors()
    assert handle.factor_bytes == 0
    assert factors.nbytes == symbolic + inner


def test_a_failing_factorization_leaves_no_stale_factor(built):
    op, _space = _operator(built, "real")
    handle = _handle(op, "real")
    solver = handle._solver
    assert solver._gfem_numeric is not None

    class Failing:
        def factor(self, _matrix, **_settings):
            raise RuntimeError("factor allocation failed")

    solver._gfem_symbolic = Failing()
    with pytest.raises(RuntimeError, match="allocation"):
        solver.Factor()
    assert solver._gfem_numeric is None


def test_only_a_rank_deficient_factorization_keeps_its_round_off_pivots(built):
    # a regular operator factors with rslab's pivoting; only one rslab finds
    # rank-deficient is factored again with its round-off pivots accepted
    op, _space = _operator(built, "real")
    solver = _handle(op, "real")._solver
    calls = []

    class Singular:
        def factor(self, _matrix, **settings):
            calls.append(settings)
            if not settings.get("force_accept"):
                raise RuntimeError("matrix is numerically rank-deficient")
            return "accepted"

    solver._gfem_symbolic = Singular()
    solver.Factor()
    assert calls == [{}, {"force_accept": True}]
    assert solver._gfem_numeric == "accepted"


def test_rslab_logs_go_to_the_gfem_logger_not_stderr(caplog, capfd):
    import scipy.sparse as sp

    from gfem._linalg.superlu import SparseFactor

    # rslab's default level (warning) is silent on a healthy factorization, so
    # ask it for debug messages to see where they go
    rs.set_log_level("debug")
    try:
        with caplog.at_level("DEBUG", logger="gfem.rslab"):
            SparseFactor(sp.csr_array(np.diag([1.0, 2.0, 3.0])))
    finally:
        rs.set_log_level("warning")
    assert any(r.name == "gfem.rslab" for r in caplog.records)
    assert capfd.readouterr().err == ""


def test_the_thread_count_is_written_only_when_it_differs(monkeypatch):
    calls = []
    monkeypatch.setattr(rs, "set_threads", calls.append)
    monkeypatch.setattr(rs, "threads", lambda: 3)
    rslab.set_threads(3)
    assert calls == []
    rslab.set_threads(2)
    assert calls == [2]
