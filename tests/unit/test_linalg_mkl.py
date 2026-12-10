"""The ``direct`` backend's inverse: MKL PARDISO with METIS when ``gfem[mkl]`` is in.

These tests run with and without the ``mkl`` extra (``uv run --extra mkl
pytest``): without it the handle is NGSolve's sparse Cholesky, with it
MKL PARDISO, and the answers agree to the direct solve's accuracy.
"""

import ast
import importlib.metadata
import os
import platform
import sys
import types
from pathlib import Path

import ngsolve as ngs
import numpy as np
import pyngcore
import pytest
import structured_meshes as sm

import gfem
from gfem._engine import quadrature
from gfem._engine.mesh import to_ngsolve
from gfem._engine.runtime import task_manager
from gfem._linalg import Operator, direct, pardiso, prepare, rslab
from gfem._linalg.base import host_bytes


def _mkl_installed() -> bool:
    # the oracle is the installed distribution, not gfem's own detection
    try:
        importlib.metadata.distribution("mkl")
    except importlib.metadata.PackageNotFoundError:
        return False
    return sys.platform in {"linux", "win32"} and platform.machine() in {
        "x86_64",
        "AMD64",
    }


MKL = _mkl_installed()
needs_mkl = pytest.mark.skipif(not MKL, reason="needs the mkl extra")

SRC = Path(gfem.__file__).parent


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    path = tmp_path_factory.mktemp("mesh") / "box.msh"
    sm.write_msh22(path, sm.plate(1.0, 1.0, (("box", 1.0),), (2, 2, 2)))
    return to_ngsolve(gfem.Mesh.from_gmsh(path))


def _laplace(built, complex_valued=False, shift=0.0, dirichlet="bottom|top", order=2):
    space = ngs.H1(built.mesh, order=order, dirichlet=dirichlet, complex=complex_valued)
    u, v = space.TnT()
    form = ngs.BilinearForm(space, symmetric=True)
    form += (ngs.grad(u) * ngs.grad(v) + shift * u * v) * quadrature.dx(order)
    return Operator(form, space.FreeDofs()), space


@pytest.mark.parametrize(
    ("complex_valued", "symmetry", "matrix_type"),
    [(False, "hermitian", -2), (True, "complex_symmetric", 6)],
)
def test_direct_is_pardiso_with_parallel_metis_exactly_when_mkl_is_installed(
    built, complex_valued, symmetry, matrix_type
):
    op, space = _laplace(built, complex_valued, shift=1 - 2j if complex_valued else 0)
    handle = prepare(op, symmetry=symmetry, kind="direct")
    inverse = handle._inverse
    if not MKL:
        # sparse Cholesky, or rslab's LDL^T when the rslab extra is installed
        assert type(inverse).__name__.startswith(("SparseCholesky", "GfemRslab"))
        return
    from ngsolve.solvers import mkl_pardiso

    # gfem's registered PARDISO type (its calls run at OpenMP block time 0),
    # never NGSolve's own "pardiso"
    assert isinstance(inverse, mkl_pardiso.MKLPardiso)
    assert type(inverse).__module__ == "gfem._linalg.pardiso"
    assert inverse._params[1] == 3  # iparm[1] = 3: OpenMP parallel METIS
    # iparm[7] = 0: no iterative refinement (MKL's default), not the up to 16
    # steps of NGSolve's defaults
    assert inverse._params[7] == 0
    # iparm[9] = 16: perturb a pivot only below 1e-16 |A|, not NGSolve's
    # 1e-13, which keeps A^T = A in the solution near the low-frequency floor
    assert inverse._params[9] == 16
    # the symmetric (LDL^T) matrix type, not the unsymmetric LU of NGSolve's
    # defaults for a fully stored matrix
    assert inverse._matrixtype[0] == matrix_type
    free = np.array(list(space.FreeDofs()))
    rng = np.random.default_rng(3)
    B = rng.standard_normal(space.ndof)
    if complex_valued:
        B = B + 1j * rng.standard_normal(space.ndof)
    X = handle.solve(B)
    residual = (handle.apply(X) - B)[free]
    assert np.abs(residual).max() < 1e-10 * np.abs(B).max()
    np.testing.assert_allclose(handle.solve(B, transpose=True), X, rtol=1e-14)


def test_direct_handles_an_operator_without_free_dofs(built):
    # every DOF fixed (an electrostatic terminal and ground on a one-cell
    # plate): PARDISO refuses an empty matrix, so this cannot reach it
    op, space = _laplace(built)
    none_free = ngs.BitArray(space.ndof)
    none_free.Clear()
    handle = prepare(Operator(op.form, none_free), symmetry="hermitian", kind="direct")
    np.testing.assert_array_equal(handle.solve(np.ones(space.ndof)), 0)


@pytest.fixture
def no_detection_cache():
    """Detect PARDISO afresh in the test, and again after it."""
    direct.pardiso_available.cache_clear()
    yield
    direct.pardiso_available.cache_clear()


@pytest.mark.usefixtures("no_detection_cache")
def test_an_unknown_ngsolve_pardiso_wrapper_falls_back_to_sparse_cholesky(
    built, monkeypatch
):
    # the wrapper's private attributes may move in another NGSolve version:
    # direct solves keep working on sparse Cholesky, never raise
    wrapper = types.ModuleType("ngsolve.solvers.mkl_pardiso")
    monkeypatch.setitem(sys.modules, "ngsolve.solvers.mkl_pardiso", wrapper)
    monkeypatch.setattr(ngs.solvers, "mkl_pardiso", wrapper, raising=False)
    assert not direct.pardiso_available()
    monkeypatch.setattr(direct, "rslab_inverse", lambda *_, **__: None)
    op, _ = _laplace(built)
    handle = prepare(op, symmetry="hermitian", kind="direct")
    assert type(handle._inverse).__name__.startswith("SparseCholesky")


def test_direct_memory_counts_the_factors(built):
    op, _ = _laplace(built, complex_valued=True, shift=1 - 2j)
    handle = prepare(op, symmetry="complex_symmetric", kind="direct")
    assert handle.nbytes > host_bytes(handle._matrix)


@needs_mkl
def test_pardiso_refactorization_keeps_its_plan_and_solves_like_a_fresh_handle(
    built,
):
    handle = prepare(
        _laplace(built, complex_valued=True, shift=1 - 2j)[0],
        symmetry="complex_symmetric",
        kind="direct",
    )
    inverse = handle._inverse
    op, space = _laplace(built, complex_valued=True, shift=3 + 1j)
    handle.refactorize(op)
    assert handle._inverse is inverse  # Update(): numeric factorization only
    fresh = prepare(
        _laplace(built, complex_valued=True, shift=3 + 1j)[0],
        symmetry="complex_symmetric",
        kind="direct",
    )
    rng = np.random.default_rng(4)
    B = rng.standard_normal(space.ndof) + 1j * rng.standard_normal(space.ndof)
    X, ref = handle.solve(B), fresh.solve(B)
    assert np.linalg.norm(X - ref) / np.linalg.norm(ref) < 1e-12


def _spd_laplacian(n=12):
    """A real SPD 3D 7-point Laplacian with ``n**3`` unknowns, as SciPy CSR."""
    import scipy.sparse as sp

    e = np.ones(n)
    t = sp.diags_array([-e[:-1], 2 * e, -e[:-1]], offsets=[-1, 0, 1])
    i = sp.eye_array(n)
    return sp.csr_array(
        sp.kron(sp.kron(t, i), i)
        + sp.kron(sp.kron(i, t), i)
        + sp.kron(sp.kron(i, i), t)
    )


needs_two_cores = pytest.mark.skipif(
    (os.cpu_count() or 1) < 2, reason="needs 2 CPU cores"
)


@needs_mkl
@needs_two_cores
@pytest.mark.usefixtures("ngsolve_threads")
def test_a_pardiso_handle_solves_on_its_factorization_threads_outside_a_task_manager():
    # NGSolve's wrapper sets MKL's threads to the caller's count (1 outside a
    # TaskManager) at every call; a solve on fewer threads than the analysis
    # leaves the handle sequential for good. MKL writes the count it was
    # given into iparm[2].
    matrix = _spd_laplacian()
    rhs = np.random.default_rng(7).standard_normal(matrix.shape[0])
    with task_manager(2):
        handle = gfem._linalg.factorize(matrix)
        ref = handle.solve(rhs)
    solver = handle._solver
    outside = handle.solve(rhs)
    assert solver._params[2] == 2
    with task_manager(2):
        inside = handle.solve(rhs)
    assert solver._params[2] == 2
    for X in (outside, inside):
        assert np.linalg.norm(X - ref) / np.linalg.norm(ref) < 1e-12


@needs_mkl
@needs_two_cores
@pytest.mark.usefixtures("ngsolve_threads")
def test_a_pardiso_handle_factored_outside_a_task_manager_keeps_its_factorization_threads():  # noqa: E501
    # the factorization's count, not the larger one
    matrix = _spd_laplacian()
    rhs = np.random.default_rng(8).standard_normal(matrix.shape[0])
    handle = gfem._linalg.factorize(matrix)
    ref = handle.solve(rhs)
    with task_manager(2):
        X = handle.solve(rhs)
    assert handle._solver._params[2] == 1
    assert np.linalg.norm(X - ref) / np.linalg.norm(ref) < 1e-12


@needs_mkl
@pytest.mark.usefixtures("ngsolve_threads")
def test_without_mkl_s_local_thread_setting_a_pardiso_handle_drops_its_factorization_threads(  # noqa: E501
    monkeypatch,
):
    # another MKL or NGSolve may lack the symbol: the wrapper's own call
    # runs, and the solve still succeeds
    from ngsolve.solvers import mkl_pardiso

    matrix = _spd_laplacian()
    rhs = np.random.default_rng(9).standard_normal(matrix.shape[0])
    with task_manager(2):
        ref = gfem._linalg.factorize(matrix).solve(rhs)
    monkeypatch.setattr(mkl_pardiso, "_mkl_set_num_threads_local", None)
    parent = mkl_pardiso.MKLPardiso._call_pardiso
    phases = []

    def recorded(self, phase):
        phases.append(phase)
        parent(self, phase)

    monkeypatch.setattr(mkl_pardiso.MKLPardiso, "_call_pardiso", recorded)
    with task_manager(2):
        handle = gfem._linalg.factorize(matrix)
    X = handle.solve(rhs)
    # the analysis, then a back-solve, and one more per refinement step
    assert phases[0] == 12
    assert set(phases[1:]) == {33}
    assert np.linalg.norm(X - ref) / np.linalg.norm(ref) < 1e-12


@needs_mkl
def test_pardiso_refactorization_gathers_the_new_values_into_the_wrapper_buffer(
    built, monkeypatch
):
    handle = prepare(
        _laplace(built, complex_valued=True, shift=1 - 2j)[0],
        symmetry="complex_symmetric",
        kind="direct",
    )
    inverse = handle._inverse

    def no_extraction(self):  # noqa: ARG001
        raise AssertionError("the wrapper extracted the upper triangle again")

    monkeypatch.setattr(type(inverse), "get_csr", no_extraction)
    op, _ = _laplace(built, complex_valued=True, shift=3 + 1j)
    handle.refactorize(op)
    monkeypatch.undo()
    fresh = prepare(
        _laplace(built, complex_valued=True, shift=3 + 1j)[0],
        symmetry="complex_symmetric",
        kind="direct",
    )
    # the fresh wrapper's buffer is its own extraction of the new values
    np.testing.assert_array_equal(inverse._data_np, fresh._inverse._data_np)
    # the full matrix stays current: `apply` reads it
    X = np.ones(handle.ndof, complex)
    np.testing.assert_array_equal(handle.apply(X), fresh.apply(X))


@needs_mkl
@pytest.mark.parametrize("change", ["no phase call", "another buffer order"])
def test_a_pardiso_wrapper_gfem_cannot_gather_into_refactorizes_by_update(
    built, monkeypatch, change
):
    # another NGSolve version may name its PARDISO call otherwise, or order
    # its buffer otherwise: PARDISO stays, and refactorizes through Update()
    from ngsolve.solvers import mkl_pardiso

    factors = []

    class Older(mkl_pardiso.MKLPardiso):
        def __getattribute__(self, name):
            caller = sys._getframe(1).f_globals.get("__name__")
            value = super().__getattribute__(name)
            if caller == mkl_pardiso.__name__:
                return value
            if change == "no phase call" and name == "_call_pardiso":
                raise AttributeError(name)
            if change == "another buffer order" and name == "_data_np":
                return value[::-1]
            return value

        def Factor(self):  # noqa: N802 (NGSolve's name)
            factors.append(self)
            super().Factor()

    ngs.la.RegisterInverseType("gfem_older_pardiso", Older)
    monkeypatch.setattr(
        direct, "pardiso_inverse", lambda *_, **__: "gfem_older_pardiso"
    )
    handle = prepare(
        _laplace(built, complex_valued=True, shift=1 - 2j)[0],
        symmetry="complex_symmetric",
        kind="direct",
    )
    inverse = handle._inverse
    assert type(inverse) is Older
    factors.clear()
    op, space = _laplace(built, complex_valued=True, shift=3 + 1j)
    handle.refactorize(op)
    assert handle._inverse is inverse
    assert factors == [inverse]  # Update(): the wrapper's own Factor
    monkeypatch.undo()
    fresh = prepare(
        _laplace(built, complex_valued=True, shift=3 + 1j)[0],
        symmetry="complex_symmetric",
        kind="direct",
    )
    rng = np.random.default_rng(5)
    B = rng.standard_normal(space.ndof) + 1j * rng.standard_normal(space.ndof)
    X, ref = handle.solve(B), fresh.solve(B)
    assert np.linalg.norm(X - ref) / np.linalg.norm(ref) < 1e-12


@needs_mkl
@pytest.mark.parametrize(
    "failure", ["a matrix without CSR", "a failing CSR", "a failing wrapper buffer"]
)
def test_a_gather_index_gfem_cannot_build_leaves_refactorization_to_update(
    built, monkeypatch, failure
):
    # building the gather index (at the first refactorization) never raises:
    # without one, PARDISO stays and refactorizes through Update()
    from ngsolve.solvers import mkl_pardiso

    def from_gfem():
        return sys._getframe(2).f_globals.get("__name__", "").startswith("gfem.")

    form = _laplace(built, complex_valued=True)[0].form
    form.Assemble()
    matrix_type = type(form.mat)
    csr = matrix_type.CSR

    def failing_csr(self):
        # only the gather index's read fails: the pattern check reads the CSR too
        if sys._getframe(1).f_globals.get("__name__") != pardiso.__name__:
            return csr(self)
        if failure == "a matrix without CSR":
            raise AttributeError("CSR")
        raise RuntimeError("no CSR of this matrix")

    class FailingBuffer(mkl_pardiso.MKLPardiso):
        def __getattribute__(self, name):
            if name == "_data_np" and from_gfem():
                raise RuntimeError("no buffer")
            return super().__getattribute__(name)

    factors = []

    def counted_factor(self):
        factors.append(self)
        factor(self)

    ngs.la.RegisterInverseType("gfem_failing_buffer_pardiso", FailingBuffer)
    factor = mkl_pardiso.MKLPardiso.Factor
    monkeypatch.setattr(mkl_pardiso.MKLPardiso, "Factor", counted_factor)
    if failure == "a failing wrapper buffer":
        monkeypatch.setattr(
            direct, "pardiso_inverse", lambda *_, **__: "gfem_failing_buffer_pardiso"
        )
    else:
        monkeypatch.setattr(matrix_type, "CSR", failing_csr)
    handle = prepare(
        _laplace(built, complex_valued=True, shift=1 - 2j)[0],
        symmetry="complex_symmetric",
        kind="direct",
    )
    inverse = handle._inverse
    assert isinstance(inverse, mkl_pardiso.MKLPardiso)
    factors.clear()
    op, space = _laplace(built, complex_valued=True, shift=3 + 1j)
    handle.refactorize(op)
    assert factors == [inverse]  # Update(): the wrapper's own Factor
    monkeypatch.undo()
    fresh = prepare(
        _laplace(built, complex_valued=True, shift=3 + 1j)[0],
        symmetry="complex_symmetric",
        kind="direct",
    )
    rng = np.random.default_rng(6)
    B = rng.standard_normal(space.ndof) + 1j * rng.standard_normal(space.ndof)
    X, ref = handle.solve(B), fresh.solve(B)
    assert np.linalg.norm(X - ref) / np.linalg.norm(ref) < 1e-12


@needs_mkl
def test_pardiso_memory_counts_the_gather_index(built):
    op, _ = _laplace(built, complex_valued=True, shift=1 - 2j)
    handle = prepare(op, symmetry="complex_symmetric", kind="direct")
    held = handle.nbytes  # one frequency: no index
    handle.refactorize(_laplace(built, complex_valued=True, shift=3 + 1j)[0])
    index = handle._inverse._data_np.size * np.dtype(np.int32).itemsize
    assert handle.nbytes - held == index > 0


def _complex_symmetric(built, shift):
    op, space = _laplace(built, complex_valued=True, shift=shift)
    return prepare(op, symmetry="complex_symmetric", kind="direct"), space


@needs_mkl
def test_a_pardiso_handle_with_released_factors_refuses_to_solve(built, monkeypatch):
    # MKL does not refuse a solve on released factors: it returns NaN, or
    # the old factors' solution (error 0), so gfem must never call it
    from ngsolve.solvers import mkl_pardiso

    handle, space = _complex_symmetric(built, 1 - 2j)
    handle.release_factors()
    phases = []
    parent = mkl_pardiso.MKLPardiso._call_pardiso

    def recorded(self, phase):
        phases.append(phase)
        parent(self, phase)

    monkeypatch.setattr(mkl_pardiso.MKLPardiso, "_call_pardiso", recorded)
    B = np.ones(space.ndof, complex)
    for call in (
        handle.solve,
        handle.solve_counted,
        lambda B: handle.solve(B, transpose=True),
        handle.apply,
    ):
        with pytest.raises(RuntimeError, match="released"):
            call(B)
    assert phases == []


@needs_mkl
def test_a_pardiso_handle_refactorized_after_its_release_solves_like_a_fresh_handle(
    built,
):
    # outside a TaskManager: one thread, so bitwise
    handle, space = _complex_symmetric(built, 1 - 2j)
    inverse = handle._inverse
    handle.release_factors()
    handle.refactorize(_laplace(built, complex_valued=True, shift=3 + 1j)[0])
    assert handle._inverse is inverse  # the analysis kept: phase 22 only
    fresh, _ = _complex_symmetric(built, 3 + 1j)
    rng = np.random.default_rng(11)
    B = rng.standard_normal(space.ndof) + 1j * rng.standard_normal(space.ndof)
    np.testing.assert_array_equal(handle.solve(B), fresh.solve(B))


@needs_mkl
@needs_two_cores
@pytest.mark.usefixtures("ngsolve_threads")
def test_a_threaded_pardiso_handle_refactorized_after_its_release_solves_like_a_fresh_handle(  # noqa: E501
    built,
):
    # MKL's threaded factorization is not run-to-run bitwise, kept or released
    with task_manager(2):
        handle, space = _complex_symmetric(built, 1 - 2j)
        handle.release_factors()
        handle.refactorize(_laplace(built, complex_valued=True, shift=3 + 1j)[0])
        fresh, _ = _complex_symmetric(built, 3 + 1j)
        rng = np.random.default_rng(12)
        B = rng.standard_normal(space.ndof) + 1j * rng.standard_normal(space.ndof)
        X, ref = handle.solve(B), fresh.solve(B)
    assert np.linalg.norm(X - ref) / np.linalg.norm(ref) < 1e-13


@needs_mkl
def test_pardiso_memory_drops_by_the_factors_while_released(built):
    # MKL keeps reporting the old factor size (iparm[16]) after phase 0:
    # the count follows gfem's released flag
    handle, _ = _complex_symmetric(built, 1 - 2j)
    params = handle._inverse._params
    factored = handle.nbytes
    factor_size = 1024 * int(params[16])
    assert factor_size > 0
    handle.release_factors()
    assert handle.nbytes == factored - factor_size
    handle.release_factors()  # a second release changes nothing
    assert handle.nbytes == factored - factor_size


@needs_mkl
def test_release_refactorize_cycles_leave_memory_flat(built):
    handle, space = _complex_symmetric(built, 1 - 2j)
    rng = np.random.default_rng(13)
    B = rng.standard_normal(space.ndof) + 1j * rng.standard_normal(space.ndof)
    shifts = (3 + 1j, 2 - 1j)
    # the first refactorization builds the gather index, which stays
    handle.refactorize(_laplace(built, complex_valued=True, shift=shifts[1])[0])
    held, solutions = [], {}
    for cycle in range(4):
        shift = shifts[cycle % 2]
        handle.release_factors()
        released = handle.nbytes
        handle.refactorize(_laplace(built, complex_valued=True, shift=shift)[0])
        held.append((released, handle.nbytes))
        X = handle.solve(B)
        if shift in solutions:
            np.testing.assert_array_equal(X, solutions[shift])
        solutions[shift] = X
    assert len(set(held)) == 1
    assert held[0][0] < held[0][1]


def test_sparse_cholesky_factors_keep_everything_on_release(built, monkeypatch):
    # NGSolve's sparse Cholesky has no call that frees its factors and keeps
    # its ordering: release keeps them, and the handle still solves
    monkeypatch.setattr(direct, "pardiso_inverse", lambda *_, **__: None)
    monkeypatch.setattr(direct, "rslab_inverse", lambda *_, **__: None)
    handle, space = _complex_symmetric(built, 1 - 2j)
    B = np.ones(space.ndof, complex)
    before, held = handle.solve(B), handle.nbytes
    handle.release_factors()
    assert handle.nbytes == held
    np.testing.assert_array_equal(handle.solve(B), before)


@needs_mkl
def test_pardiso_factors_an_all_free_operator_without_projecting_it(built, monkeypatch):
    # every DOF free: PARDISO factors the handle's own matrix, and a sweep
    # refactorizes through the gather index, built once
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j, dirichlet="")
    assert op.freedofs.NumSet() == space.ndof
    handle = prepare(op, symmetry="complex_symmetric", kind="direct")
    inverse = handle._inverse
    inner = np.asarray(inverse.GetInnerMatrix().AsVector().FV())
    assert np.shares_memory(inner, np.asarray(handle._matrix.AsVector().FV()))

    # the constrained path's answer: the matrix projected on the (all-set) free
    # DOFs before the handoff
    matrix = op.form.mat
    matrix.inverse_flags = pyngcore.Flags(direct.PARDISO_FLAGS)
    projected = matrix.Inverse(
        op.freedofs,
        inverse=pardiso.pardiso_inverse("complex_symmetric", is_complex=True),
    )
    rng = np.random.default_rng(7)
    B = rng.standard_normal(space.ndof) + 1j * rng.standard_normal(space.ndof)
    b, x = matrix.CreateColVector(), matrix.CreateColVector()
    b.FV().NumPy()[:] = B
    x.data = projected * b
    ref = x.FV().NumPy().copy()
    X = handle.solve(B)
    assert np.linalg.norm(X - ref) / np.linalg.norm(ref) < 1e-12

    builds = []
    gather_index = pardiso.PardisoFactors._gather_index

    def counted(self, *args):
        builds.append(self)
        return gather_index(self, *args)

    def no_extraction(self):  # noqa: ARG001
        raise AssertionError("the wrapper extracted the upper triangle again")

    monkeypatch.setattr(pardiso.PardisoFactors, "_gather_index", counted)
    monkeypatch.setattr(type(inverse), "get_csr", no_extraction)
    for shift in (3 + 1j, 2 - 1j):
        handle.refactorize(
            _laplace(built, complex_valued=True, shift=shift, dirichlet="")[0]
        )
    monkeypatch.undo()
    assert len(builds) == 1
    assert handle._inverse is inverse
    fresh = prepare(
        _laplace(built, complex_valued=True, shift=2 - 1j, dirichlet="")[0],
        symmetry="complex_symmetric",
        kind="direct",
    )
    X, ref = handle.solve(B), fresh.solve(B)
    assert np.linalg.norm(X - ref) / np.linalg.norm(ref) < 1e-12


# --- BDDC's coarse factorization ---------------------------------------------------


@pytest.fixture
def coarse_wrappers(monkeypatch):
    """Record each PARDISO wrapper NGSolve plans: its type, flags and matrix type."""
    from ngsolve.solvers import mkl_pardiso

    seen = []
    analyze = mkl_pardiso.MKLPardiso.Analyze

    def recording(self):
        analyze(self)
        seen.append(
            {
                "type": type(self),
                "symmetric": self._force_symmetric,
                "ordering": self._params[1],
                "refinement": self._params[7],
                "pivot_perturbation": self._params[9],
                "matrix_type": self._matrixtype[0],
            }
        )

    monkeypatch.setattr(mkl_pardiso.MKLPardiso, "Analyze", recording)
    return seen


def _bddc_solve(built, complex_valued, symmetry):
    shift = 1 - 2j if symmetry == "complex_symmetric" else 1.0
    op, space = _laplace(built, complex_valued, shift=shift, order=4)
    handle = prepare(op, symmetry=symmetry, kind="bddc_gmres", tolerance=1e-10)
    rng = np.random.default_rng(7)
    B = rng.standard_normal(space.ndof)
    if complex_valued:
        B = B + 1j * rng.standard_normal(space.ndof)
    return (handle, *handle.solve_counted(B))


@needs_mkl
@pytest.mark.parametrize(
    ("complex_valued", "symmetry", "symmetric", "matrix_type"),
    [
        (True, "complex_symmetric", True, 6),
        (True, "general", False, 13),
        (False, "hermitian", True, -2),  # electrostatics: real SPD, CG
        # a complex Hermitian coarse matrix is not A^T = A: unsymmetric LU
        (True, "hermitian", False, 13),
    ],
)
def test_bddc_coarse_problem_is_factored_by_gfem_flagged_pardiso(  # noqa: PLR0917
    built,
    monkeypatch,
    coarse_wrappers,
    complex_valued,
    symmetry,
    symmetric,
    matrix_type,
):
    handle, X, its = _bddc_solve(built, complex_valued, symmetry)
    inverse = handle._preconditioner.flags.ToDict()["inverse"]
    assert inverse.startswith("gfem_")  # never NGSolve's own "pardiso"
    assert len(coarse_wrappers) == 1
    (wrapper,) = coarse_wrappers
    assert wrapper["type"].__module__ == "gfem._linalg.pardiso"
    assert wrapper["symmetric"] is symmetric
    assert wrapper["ordering"] == 3  # OpenMP parallel METIS
    assert wrapper["refinement"] == 0
    assert wrapper["pivot_perturbation"] == 16  # 1e-16, not NGSolve's 1e-13
    assert wrapper["matrix_type"] == matrix_type
    # the same iterations and solution as a sparse Cholesky coarse problem
    # (UMFPACK's LU when A^T != A)
    monkeypatch.setattr(pardiso, "pardiso_available", lambda: False)
    monkeypatch.setattr(rslab, "rslab_available", lambda: False)
    ref_handle, ref, ref_its = _bddc_solve(built, complex_valued, symmetry)
    reference = "sparsecholesky" if symmetric else "umfpack"
    assert ref_handle._preconditioner.flags.ToDict()["inverse"] == reference
    assert len(coarse_wrappers) == 1
    assert its == ref_its
    assert its[-1] > 1  # order 4: the coarse problem is not all of A
    assert np.linalg.norm(X - ref) <= 1e-10 * np.linalg.norm(ref)


@needs_mkl
@pytest.mark.usefixtures("ngsolve_threads")
def test_a_bddc_setup_serving_many_columns_on_16_threads_factors_its_coarse_problem_with_sparse_cholesky(  # noqa: E501
    built, coarse_wrappers
):
    # 4 columns x 4 solves on one reused preconditioner: 16 columns per setup
    def operator(shift):
        return _laplace(built, complex_valued=True, shift=shift)[0]

    def setup(threads, **options):
        with task_manager(threads):
            return prepare(
                operator(1 - 2j),
                symmetry="complex_symmetric",
                kind="bddc_gmres",
                width=4,
                solves=4,
                **options,
            )

    def inverse(handle):
        return handle._preconditioner.flags.ToDict()["inverse"]

    many = setup(16)
    assert inverse(many) == "sparsecholesky"
    assert coarse_wrappers == []
    # without reuse one setup serves only its 4 columns; 8 threads keep PARDISO
    few = setup(16, reuse_preconditioner=False)
    assert inverse(few) == "gfem_pardiso"
    assert inverse(setup(8)) == "gfem_pardiso"
    assert len(coarse_wrappers) == 2
    # a rebuild (n_ref unset, or reuse off) chooses as the first setup did
    with task_manager(16):
        many.refactorize(operator(1.1 - 2j))
        few.refactorize(operator(1.1 - 2j))
    assert inverse(many) == "sparsecholesky"
    assert inverse(few) == "gfem_pardiso"
    # the rebuild of ``few`` adopts the kept analysis of its first set-up: it
    # plans no wrapper of NGSolve's (``coarse_wrappers`` records those)
    assert len(coarse_wrappers) == 2


@pytest.mark.parametrize(
    ("symmetry", "inverse"),
    [("complex_symmetric", "sparsecholesky"), ("general", "umfpack")],
)
def test_bddc_coarse_problem_without_mkl_is_sparse_cholesky_or_umfpack(
    built, monkeypatch, symmetry, inverse
):
    monkeypatch.setattr(pardiso, "pardiso_available", lambda: False)
    monkeypatch.setattr(rslab, "rslab_available", lambda: False)
    assert pardiso.pardiso_inverse(symmetry, is_complex=True) is None
    op, _ = _laplace(built, complex_valued=True, shift=1 - 2j)
    handle = prepare(op, symmetry=symmetry, kind="bddc_gmres")
    assert handle._preconditioner.flags.ToDict()["inverse"] == inverse


# --- BDDC keeps its coarse analysis across set-ups ---------------------------------


@pytest.fixture
def phases(monkeypatch):
    """The PARDISO phase of every call, in order (``-1`` frees an analysis)."""
    from ngsolve.solvers import mkl_pardiso

    seen = []
    call = mkl_pardiso._pardiso

    def recording(*arguments):
        seen.append(int(arguments[4][0]))
        return call(*arguments)

    monkeypatch.setattr(mkl_pardiso, "_pardiso", recording)
    return seen


ANALYSES = {11, 12, 13}
#: BDDC's own GMRES tolerance in these tests
BDDC_TOLERANCE = 1e-10


def _bddc_handle(built, shift, order=4, mesh=None):
    # no operator is kept: a caller holding the previous one keeps its
    # preconditioner, and the coarse wrapper, alive
    op, space = _laplace(mesh or built, True, shift=shift, order=order)
    handle = prepare(
        op,
        symmetry="complex_symmetric",
        kind="bddc_gmres",
        tolerance=BDDC_TOLERANCE,
        reuse_preconditioner=False,
    )
    return handle, space.ndof


def _rhs(ndof):
    rng = np.random.default_rng(3)
    return rng.standard_normal(ndof) + 1j * rng.standard_normal(ndof)


def _assert_same_solution(x, reference):
    # both GMRES solves stop at relative residual 1e-10 on the same matrix,
    # preconditioned by BDDC with coarse factors of the same pattern and
    # values (kept or analysed afresh), so each is within kappa_P * 1e-10 of
    # the exact solution, kappa_P the condition number of the preconditioned
    # operator, which BDDC keeps of order (1 + log(H/h))^2: below 10 on this
    # one-subdomain-per-element mesh; the two differ by at most twice that:
    # 20 x 1e-10 relative, with GMRES's own round-off far below it
    assert np.linalg.norm(x - reference) <= 20 * BDDC_TOLERANCE * np.linalg.norm(
        reference
    )


@needs_mkl
@pytest.mark.usefixtures("ngsolve_threads")
def test_a_bddc_handle_analyses_its_coarse_problem_once_across_set_ups(built, phases):
    handle, ndof = _bddc_handle(built, 1 - 2j)
    assert [p for p in phases if p in ANALYSES] == [12]
    phases.clear()
    B = _rhs(ndof)
    for shift in (1.1 - 2j, 1.2 - 2j):
        handle.refactorize(_laplace(built, True, shift=shift, order=4)[0])
        assert handle.last_action == "factorized"
        assert len(handle._analyses) <= 1
    # the second and third set-ups factorize numerically (phase 22) only
    assert not ANALYSES & set(phases)
    assert phases.count(22) == 2
    x = handle.solve(B)
    fresh, _ = _bddc_handle(built, 1.2 - 2j)
    _assert_same_solution(x, fresh.solve(B))
    assert pardiso._current_pool() is None  # the context ended with the set-up


@needs_mkl
@pytest.mark.usefixtures("ngsolve_threads")
def test_a_bddc_handle_pooling_its_analysis_gives_the_unpooled_solution(
    built, monkeypatch
):
    B = None
    solutions = []
    for pooled in (True, False):
        if not pooled:
            monkeypatch.setattr(pardiso, "_current_pool", lambda: None)
        handle, ndof = _bddc_handle(built, 1 - 2j)
        B = _rhs(ndof) if B is None else B
        for shift in (1.1 - 2j, 1.2 - 2j):
            handle.refactorize(_laplace(built, True, shift=shift, order=4)[0])
        solutions.append(handle.solve(B))
    _assert_same_solution(*solutions)


def _coarse_set_up(pool, built, order=2):
    """BDDC set up on a Laplacian under ``pool``; the preconditioner is dropped."""
    from gfem._linalg import bddc

    op, _ = _laplace(built, True, shift=1 - 2j, order=order)
    with pardiso.keeping_analyses(pool):
        bddc._set_up(op.form, "complex_symmetric", columns=1)


@pytest.fixture(scope="module")
def other_mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("mesh") / "other.msh"
    sm.write_msh22(path, sm.plate(1.0, 1.0, (("box", 1.0),), (3, 2, 2)))
    return to_ngsolve(gfem.Mesh.from_gmsh(path))


@needs_mkl
@pytest.mark.usefixtures("ngsolve_threads")
def test_a_pool_analyses_afresh_for_another_coarse_pattern_and_keeps_both(
    built, other_mesh, phases
):
    pool = pardiso.CoarseAnalyses()
    _coarse_set_up(pool, built)
    _coarse_set_up(pool, other_mesh)
    # two patterns: each analysed (phase 12) once, each kept (phase 0)
    assert [p for p in phases if p in ANALYSES] == [12, 12]
    assert len(pool) == 2
    phases.clear()
    for mesh in (built, other_mesh, built):
        _coarse_set_up(pool, mesh)
    # every pattern is in the pool: numeric factorizations only
    assert not ANALYSES & set(phases)
    assert phases.count(22) == 3
    assert len(pool) == 2
    phases.clear()
    pool.clear()
    assert len(pool) == 0
    assert phases.count(-1) == 2


@needs_mkl
@pytest.mark.usefixtures("ngsolve_threads")
def test_a_pool_adopts_an_analysis_only_on_the_threads_it_was_made_on(built, phases):
    pool = pardiso.CoarseAnalyses()
    with task_manager(2):
        _coarse_set_up(pool, built)
    phases.clear()
    with task_manager(1):
        _coarse_set_up(pool, built)
    # MKL solves a handle sequentially once called on fewer threads than its
    # analysis: the 1-thread set-up analyses again, and replaces the entry
    assert [p for p in phases if p in ANALYSES] == [12]
    assert len(pool) == 1
    pool.clear()


@needs_mkl
@pytest.mark.usefixtures("ngsolve_threads")
def test_freeing_a_bddc_handle_empties_its_pool_and_frees_the_analysis(built, phases):
    handle, _ = _bddc_handle(built, 1 - 2j)
    handle.refactorize(_laplace(built, True, shift=1.1 - 2j, order=4)[0])
    pool = handle._analyses
    phases.clear()
    handle.free()
    assert len(pool) == 0
    assert pool.closed
    # the last set-up's analysis, handed over by its dropped wrapper and then
    # freed: one phase -1
    assert phases.count(-1) == 1
    # a wrapper dropped after the pool closed frees itself
    from gfem._linalg.pardiso import _Kept

    assert pool.give(_Kept(None, None, {})) is False


def test_a_pool_whose_lock_is_held_keeps_nothing_and_never_waits():
    # a wrapper collected while this thread holds the lock (inside take or
    # give) frees its analysis itself instead of waiting on the lock
    from gfem._linalg.pardiso import _Kept

    pool = pardiso.CoarseAnalyses()
    with pool._lock:
        assert pool.give(_Kept(None, None, {})) is False
    assert len(pool) == 0


@needs_mkl
def test_the_current_pool_is_the_calling_threads_and_restored():
    outer, inner = pardiso.CoarseAnalyses(), pardiso.CoarseAnalyses()
    assert pardiso._current_pool() is None
    with pardiso.keeping_analyses(outer):
        with pardiso.keeping_analyses(inner):
            assert pardiso._current_pool() is inner
        assert pardiso._current_pool() is outer
    assert pardiso._current_pool() is None


@needs_mkl
def test_a_wrapper_outside_any_pool_is_not_kept(built, phases):
    op, _ = _laplace(built, True, shift=1 - 2j, order=2)
    handle = prepare(op, symmetry="complex_symmetric", kind="direct")
    del handle
    assert 0 not in phases  # no analysis was handed over
    assert -1 in phases


@pytest.mark.parametrize("symmetry", ["hermitian", "general"])
def test_bddc_handles_a_coarse_problem_without_free_dofs(tmp_path, symmetry):
    # every wirebasket DOF fixed (an electrostatic terminal and ground on a
    # one-cell plate): PARDISO refuses an empty matrix, so it is never called
    path = tmp_path / "cell.msh"
    sm.write_msh22(path, sm.plate(1.0, 1.0, (("box", 1.0),), (1, 1, 1)))
    op, space = _laplace(to_ngsolve(gfem.Mesh.from_gmsh(path)), order=1)
    assert space.FreeDofs().NumSet() == 0
    handle = prepare(op, symmetry=symmetry, kind="bddc_gmres")
    np.testing.assert_array_equal(handle.solve(np.ones(space.ndof)), 0)


# --- OpenMP block time 0 around every PARDISO call --------------------------------


class _FakeOpenMP:
    """A libiomp5 binding: the calling thread's block time, as ``kmp_*`` does."""

    def __init__(self, block_time=200):
        self.block_time = block_time

    def kmp_get_blocktime(self):
        return self.block_time

    def kmp_set_blocktime(self, value):
        self.block_time = value


@pytest.fixture
def pardiso_handle(built):
    op, _ = _laplace(built, complex_valued=True, shift=1 - 2j)
    return prepare(op, symmetry="complex_symmetric", kind="direct")


def _record_pardiso_calls(monkeypatch, openmp, failure=None):
    """Replace MKL's ``pardiso`` in NGSolve's wrapper: record each phase and its
    block time.

    Every PARDISO call runs through it: NGSolve's ``_call_pardiso`` and gfem's
    own call on a handle's thread count.
    """
    from ngsolve.solvers import mkl_pardiso

    calls = []

    def fake(*args):
        calls.append((args[4][0], None if openmp is None else openmp.block_time))
        if failure is not None:
            # a new exception per call: raising ``failure`` itself would tie
            # its traceback (and the handle in it) to this frame in a cycle,
            # which the garbage collector frees during a later test
            raise type(failure)(*failure.args)

    monkeypatch.setattr(mkl_pardiso, "_pardiso", fake)
    return calls


@needs_mkl
def test_a_pardiso_call_runs_at_block_time_0_and_restores_the_previous_value(
    pardiso_handle, monkeypatch
):
    openmp = _FakeOpenMP(block_time=123)
    monkeypatch.setattr(pardiso, "_openmp", lambda: openmp)
    calls = _record_pardiso_calls(monkeypatch, openmp)
    pardiso_handle._inverse._call_pardiso(33)
    assert calls == [(33, 0)]
    assert openmp.block_time == 123


@needs_mkl
def test_a_failing_pardiso_call_still_restores_the_block_time(
    pardiso_handle, monkeypatch
):
    openmp = _FakeOpenMP(block_time=123)
    monkeypatch.setattr(pardiso, "_openmp", lambda: openmp)
    calls = _record_pardiso_calls(monkeypatch, openmp, RuntimeError("phase 33"))
    with pytest.raises(RuntimeError, match="phase 33"):
        pardiso_handle._inverse._call_pardiso(33)
    assert calls == [(33, 0)]
    assert openmp.block_time == 123


@needs_mkl
def test_without_libiomp5_a_pardiso_call_only_calls_the_wrapper(
    pardiso_handle, monkeypatch
):
    monkeypatch.setattr(pardiso, "_openmp", lambda: None)
    calls = _record_pardiso_calls(monkeypatch, None)
    pardiso_handle._inverse._call_pardiso(33)
    assert calls == [(33, None)]


def _wrap_pardiso_calls(monkeypatch, block_time):
    """Record each phase MKL's ``pardiso`` runs in NGSolve's wrapper, and its
    block time."""
    from ngsolve.solvers import mkl_pardiso

    calls = []
    call = mkl_pardiso._pardiso

    def wrapped(*args):
        calls.append((args[4][0], block_time()))
        call(*args)

    monkeypatch.setattr(mkl_pardiso, "_pardiso", wrapped)
    return calls


@needs_mkl
def test_a_two_frequency_refactorization_gathers_and_runs_at_block_time_0(
    pardiso_handle, built, monkeypatch
):
    openmp = _FakeOpenMP(block_time=123)
    monkeypatch.setattr(pardiso, "_openmp", lambda: openmp)
    calls = _wrap_pardiso_calls(monkeypatch, openmp.kmp_get_blocktime)
    op, space = _laplace(built, complex_valued=True, shift=3 + 1j)
    pardiso_handle.refactorize(op)
    X = pardiso_handle.solve(np.ones(space.ndof, complex))
    assert calls == [(22, 0), (33, 0)]
    assert openmp.block_time == 123
    monkeypatch.undo()
    fresh = prepare(op, symmetry="complex_symmetric", kind="direct")
    ref = fresh.solve(np.ones(space.ndof, complex))
    assert np.linalg.norm(X - ref) / np.linalg.norm(ref) < 1e-12


@needs_mkl
def test_pardiso_calls_leave_the_real_block_time_as_it_was(built, monkeypatch):
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j)
    prepare(op, symmetry="complex_symmetric", kind="direct")  # MKL loads libiomp5
    openmp = pardiso._load_libiomp5()
    assert openmp is not None
    before = openmp.kmp_get_blocktime()
    calls = _wrap_pardiso_calls(monkeypatch, openmp.kmp_get_blocktime)
    handle = prepare(op, symmetry="complex_symmetric", kind="direct")
    handle.solve(np.ones(space.ndof, complex))
    assert [phase for phase, _ in calls] == [12, 33]
    assert all(block_time == 0 for _, block_time in calls)
    assert openmp.kmp_get_blocktime() == before


def test_libiomp5_is_looked_up_until_found_or_a_call_ran_without_it(monkeypatch):
    lookups = []
    monkeypatch.setattr(pardiso, "_load_libiomp5", lambda: lookups.append(1))
    openmp = pardiso._OpenMP()
    assert openmp.find() is None
    assert openmp.find() is None  # before any call: looked up again
    assert len(lookups) == 2
    openmp.record_completed_call()  # MKL has loaded its threading layer by now
    assert openmp.find() is None
    assert openmp.find() is None  # another threading layer: settled
    assert len(lookups) == 3

    found = _FakeOpenMP()
    monkeypatch.setattr(pardiso, "_load_libiomp5", lambda: lookups.append(1) or found)
    lookups.clear()
    openmp = pardiso._OpenMP()
    assert openmp.find() is found
    assert openmp.find() is found
    assert len(lookups) == 1


def test_a_raising_pardiso_call_leaves_libiomp5_to_be_looked_up_again(monkeypatch):
    # a first call that raised may not have loaded MKL's threading layer: only
    # a call that completed settles a miss
    lookups = []
    monkeypatch.setattr(pardiso, "_load_libiomp5", lambda: lookups.append(1))
    monkeypatch.setattr(pardiso, "_OPENMP", pardiso._OpenMP())
    for _ in range(2):
        with (
            pytest.raises(RuntimeError, match="PARDISO failed"),
            pardiso._block_time_zero(),
        ):
            raise RuntimeError("PARDISO failed")
    assert len(lookups) == 2  # looked up again after the first call raised
    for _ in range(3):
        with pardiso._block_time_zero():
            pass
    # the first lookup after a completed call is the last
    assert len(lookups) == 4


def test_a_missing_libiomp5_or_symbol_turns_the_setting_off(monkeypatch):
    def missing(*args, **kwargs):  # noqa: ARG001
        raise OSError("libiomp5.so: cannot open shared object file")

    monkeypatch.setattr(pardiso.ctypes, "CDLL", missing)
    assert pardiso._load_libiomp5() is None

    def without_symbols(*args, **kwargs):  # noqa: ARG001
        return types.SimpleNamespace()

    monkeypatch.setattr(pardiso.ctypes, "CDLL", without_symbols)
    assert pardiso._load_libiomp5() is None


# --- no reliance on NGSolve's default inverse ---------------------------------------


def test_every_gfem_inverse_call_names_its_type():
    # installing mkl switches NGSolve's process-wide default inverse to
    # PARDISO LU with minimum degree, so no call may leave it implicit
    unnamed = []
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "attr", getattr(node.func, "id", None))
            keywords = {k.arg for k in node.keywords}
            if name == "Inverse" and "inverse" not in keywords:
                unnamed.append(f"{path.relative_to(SRC)}:{node.lineno}")
            # an explicit keyword: ``**flags`` may not hold it; a ``coarsetype`` takes
            # the inverse's place (tests/mpi/test_driven_bddc.py runs it with the
            # default forbidden)
            if name == "Preconditioner" and not keywords & {"inverse", "coarsetype"}:
                unnamed.append(f"{path.relative_to(SRC)}:{node.lineno}")
    assert unnamed == []


class _Forbidden(ngs.la.SparseFactorizationInterface):
    def __init__(self, *args, **kwargs):  # noqa: ARG002
        raise AssertionError("gfem used NGSolve's default inverse type")


@pytest.fixture
def forbidden_default():
    """Make NGSolve's default inverse type raise for the test's duration."""
    previous = ngs.BaseMatrix.GetDefaultInverseType()
    ngs.la.RegisterInverseType("gfem_forbidden", _Forbidden)
    ngs.BaseMatrix.SetDefaultInverseType("gfem_forbidden")
    yield
    ngs.BaseMatrix.SetDefaultInverseType(previous)


@pytest.mark.usefixtures("forbidden_default")
@pytest.mark.parametrize("kind", ["direct", "bddc_gmres"])
def test_no_backend_falls_back_to_the_default_inverse(built, kind):
    op, space = _laplace(built, complex_valued=True, shift=1 - 2j)
    handle = prepare(op, symmetry="complex_symmetric", kind=kind)
    assert np.isfinite(handle.solve(np.ones(space.ndof, complex))).all()


# --- the same answers through either factorization ----------------------------------

L, W, H = 10.0, 2.0, 1.0  # mm


@pytest.fixture(scope="module")
def line(tmp_path_factory):
    path = tmp_path_factory.mktemp("line") / "line.msh"
    sm.write_msh22(path, sm.strip_line(L, W, H, (10, 1, 1)))
    return gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={"dielectric": gfem.Material(eps_r=4.0, tan_delta=1e-3)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )


DIRECT = gfem.SolverOptions(linear_solver="direct")


@needs_mkl
def test_pardiso_s_matches_sparse_cholesky(line, monkeypatch):
    problem = gfem.Driven(frequency=(3e9, 5e9, 7e9))
    s = np.asarray(gfem.solve(line, problem, options=DIRECT).s.values)
    monkeypatch.setattr(pardiso, "pardiso_available", lambda: False)
    monkeypatch.setattr(rslab, "rslab_available", lambda: False)
    ref = np.asarray(gfem.solve(line, problem, options=DIRECT).s.values)
    np.testing.assert_allclose(s, ref, rtol=0, atol=1e-10)


@needs_mkl
def test_pardiso_eigenmodes_match_sparse_cholesky(line, monkeypatch):
    problem = gfem.Eigenmode(target=8e9, n_modes=2)
    result = gfem.solve(line, problem, options=DIRECT)
    monkeypatch.setattr(pardiso, "pardiso_available", lambda: False)
    monkeypatch.setattr(rslab, "rslab_available", lambda: False)
    ref = gfem.solve(line, problem, options=DIRECT)
    np.testing.assert_allclose(result.omega, ref.omega, rtol=1e-10)
    np.testing.assert_allclose(result.q, ref.q, rtol=1e-8)


@needs_mkl
@pytest.mark.usefixtures("ngsolve_threads")
def test_a_driven_bddc_sweep_without_reuse_analyses_its_coarse_problem_once(
    line, phases, monkeypatch
):
    # an adaptive sweep sets BDDC up at every sample: three samples
    problem = gfem.Driven(
        frequency=np.linspace(1e9, 9e9, 9),
        sweep="adaptive",
        samples=[1e9, 5e9, 9e9],
    )
    options = gfem.SolverOptions(linear_solver="bddc_gmres")
    s = np.asarray(gfem.solve(line, problem, options=options).s.values)
    # one analysis (phase 12), then numeric factorizations only
    assert [p for p in phases if p in ANALYSES] == [12]
    assert phases.count(22) == 2
    phases.clear()
    monkeypatch.setattr(pardiso, "_current_pool", lambda: None)
    ref = np.asarray(gfem.solve(line, problem, options=options).s.values)
    assert [p for p in phases if p in ANALYSES] == [12, 12, 12]
    # a sample is an S entry |S| <= 1 solved to GMRES's relative tolerance
    # (SolverOptions.tolerance), twice, with the same coarse matrix values
    # either way: they differ by the solve's error, not by the pooling
    tolerance = gfem.SolverOptions().tolerance
    np.testing.assert_allclose(s, ref, rtol=0, atol=20 * tolerance)
