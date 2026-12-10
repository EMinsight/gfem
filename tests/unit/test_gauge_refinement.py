r"""The gauged direct solve ends with one refinement step in the driven space.

On the parallel-plate line (strip_line 10 x 2 x 1 mm, 20 x 4 x 4 cells, order
2, eps_r 4, 50 ohm ports), the gauged S matches the ungauged S to the
ungauged solve's own rounding, with good-conductor plates at 10 GHz and with
PEC plates at 100 GHz. The step's pieces are checked alone: the product by
parts against the summed matrix, the residual against an independent product,
and the cases where no step is taken (no gauge, a reused-factor solve).

Rounding unit: u = 2**-53. Tolerances are derived in the comments from the
errors measured on both backends, with the margin stated at each one.
"""

import dataclasses
import importlib.metadata
import math
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import structured_meshes as sm

import gfem
from gfem._engine import cache, driven, gauge
from gfem._engine.port_network import PortNetwork
from gfem._linalg import Operator, direct
from gfem._linalg.direct import DirectHandle
from gfem._linalg.factor_reuse import AmortizedRule
from gfem._linalg.gauge import GaugedHandle, GaugedPieces
from gfem._linalg.pieces import AssembledPieces, PieceSum

L, W, H = 10.0, 2.0, 1.0  # mm
U = 2.0**-53
SIGMA, THICKNESS = 5.8e7, 1e-6  # copper, 1 um
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")


def _mkl_installed() -> bool:
    try:
        importlib.metadata.distribution("mkl")
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


needs_mkl = pytest.mark.skipif(not _mkl_installed(), reason="needs the mkl extra")


@pytest.fixture(params=[pytest.param("pardiso", marks=needs_mkl), "sparsecholesky"])
def backend(request, monkeypatch):
    """The direct handle's factorization: PARDISO, or the fallback without MKL."""
    cache.release_memory()  # no plan pooled by another backend
    if request.param == "sparsecholesky":
        monkeypatch.setattr(direct, "pardiso_inverse", lambda *_, **__: None)
        monkeypatch.setattr(direct, "rslab_inverse", lambda *_, **__: None)
    return request.param


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("line") / "line.msh"
    sm.write_msh22(path, sm.strip_line(L, W, H, (20, 4, 4)))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _model(mesh, *, conductor):
    plates = [
        gfem.Conductor(name, SIGMA, THICKNESS) if conductor else gfem.PEC(name)
        for name in ("bottom", "top")
    ]
    return gfem.Model(
        mesh,
        materials={"dielectric": gfem.Material(eps_r=4.0)},
        boundaries=plates,
        ports=[
            gfem.LumpedPort("p1", "port1", "+z", impedance=50.0),
            gfem.LumpedPort("p2", "port2", "+z", impedance=50.0),
        ],
    )


def _s(model, frequency, gauge_mode):
    options = dataclasses.replace(OPTIONS, gauge=gauge_mode)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gfem.LowFrequencyWarning)
        result = gfem.solve(model, gfem.Driven(frequency=frequency), options=options)
    return np.asarray(result.s.values)[0]


# The ungauged direct solve's S carries rounding of the operator's condition
# number (about 1e-14 on the conductor line, 6e-15 on the PEC one). The
# gauged S, with the step, differs from it by the rounding of the gauged
# factorization: at most 1.5e-14 (conductor, 10 GHz) and 6.5e-15 (PEC,
# 100 GHz) on the two backends measured. The bounds, 1e-13 and 5e-14, are
# 6.7x and 7.7x over those, margin for other BLAS and PARDISO builds, whose
# rounding moved these by less than 2x in the runs measured. On the
# conductor line the step is what brings the error under the bound (1.6e-11
# to 2.1e-11 without it, 160x over); the PEC bound is not claimed to fail
# without the step.
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize(
    ("conductor", "frequency", "bound"),
    [(True, 1e10, 1e-13), (False, 1e11, 5e-14)],
    ids=["conductor-10GHz", "pec-100GHz"],
)
def test_gauged_s_matches_the_ungauged_s(mesh, conductor, frequency, bound):
    model = _model(mesh, conductor=conductor)
    gauged = _s(model, frequency, "tree_cotree")
    plain = _s(model, frequency, "none")
    assert np.abs(gauged - plain).max() <= bound


# S12 - S21 measured at 4e-16 (PARDISO) and 8.6e-16 (sparse Cholesky): the
# step solves with the gauged operator's own symmetric residual. The bound
# 1e-13 is the level of the ungauged comparison above, 100x over the larger.
@pytest.mark.usefixtures("backend")
def test_gauged_s_is_reciprocal_with_conductor_plates(mesh):
    s = _s(_model(mesh, conductor=True), 1e10, "tree_cotree")
    assert abs(s[0, 1] - s[1, 0]) <= 1e-13


@pytest.mark.usefixtures("backend")
def test_no_gauge_never_takes_the_step(mesh, monkeypatch):
    def refuse(*_, **__):
        raise AssertionError("a gauged handle was built without a gauge")

    monkeypatch.setattr(GaugedHandle, "__init__", refuse)
    monkeypatch.setattr(GaugedPieces, "residual", refuse)
    s = _s(_model(mesh, conductor=False), 1e9, "none")
    assert np.all(np.isfinite(s))


# ---- the pieces alone ----------------------------------------------------

FREQUENCY = 1e10


@pytest.fixture(scope="module")
def line(mesh):
    """The driven operator, gauge basis, gauged pieces and port loads."""
    model = _model(mesh, conductor=True)
    op = driven.driven_operator(model, 2)
    network = PortNetwork.build(model, op, [], columns=[0, 1], n_freq=1)
    loads = np.asarray(network.rhs(2 * math.pi * FREQUENCY))
    basis = gauge.gauge_basis(op)
    inner = AssembledPieces(
        op.space, [p.integrand for p in op.pieces], symmetric=op.symmetric
    )
    pieces = GaugedPieces(inner, basis, [p.kind for p in op.pieces])
    return op, basis, pieces, inner, loads


def _weights(op):
    omega = 2 * math.pi * FREQUENCY
    return tuple(complex(p.theta(omega)) for p in op.pieces)


def _csr(matrix):
    data, cols, rowptr = matrix.CSR()
    return sp.csr_matrix(
        (np.array(data), np.array(cols), np.array(rowptr)),
        shape=(matrix.height, matrix.width),
    )


def _random(n, k=3):
    rng = np.random.default_rng(0)
    return rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k))


def _bound(inner, weights, X):
    """Elementwise forward bound of a product of the weighted pieces by parts.

    Each product by parts, and the product by the summed matrix, is a sum of
    at most m + K terms (m: the longest row, K: the pieces) with weights
    |theta_k| |A_k| |X|; each carries a relative error of (m + K) u at most
    (the standard dot-product bound), and the two computations differ by twice
    that: 2 (m + K) u * sum_k |theta_k| |A_k| |X|. Complex products and sums
    carry a factor sqrt(2) on the real-arithmetic bound (a complex product's
    relative error is at most sqrt(2) gamma_2, Higham 3.3), so the bound is
    sqrt(2) times that.
    """
    absolute = sum(
        abs(w) * abs(inner.piece(k)) for k, w in enumerate(weights) if w != 0
    )
    m = int(np.diff(absolute.indptr).max())
    return math.sqrt(2) * 2 * (m + len(weights)) * U * (absolute @ np.abs(X))


def test_the_product_by_parts_matches_the_summed_matrix(line):
    op, _, _, inner, _ = line
    weights = _weights(op)
    X = _random(op.space.ndof)
    by_parts = inner.apply(weights, X)
    summed = _csr(inner.matrix(weights)) @ X
    assert np.all(np.abs(by_parts - summed) <= _bound(inner, weights, X))
    # a zero weight leaves its piece out
    off = (0,) * len(weights)
    assert np.all(inner.apply(off, X) == 0)


def test_the_residual_forms_in_the_driven_space(line):
    op, basis, pieces, inner, loads = line
    weights = _weights(op)
    ndof = op.space.ndof
    k = loads.shape[1]
    X = _random(ndof, k)
    y = _random(basis.ndof_y, k)[basis.y_dofs]
    r = pieces.residual(weights, loads, X, y)
    # the same sum by SciPy products of each piece alone: the non-curl pieces
    # on X, mapped by T^T; the curl pieces on the cotree field, cotree rows only
    Z = np.zeros_like(X)
    cotree = basis.v_dofs[basis.cotree_rows]
    Z[cotree] = y[: basis.cotree]
    driven_part = loads[basis.v_dofs].copy()
    curl_part = np.zeros((basis.cotree, k), complex)
    for j, (w, piece) in enumerate(zip(weights, op.pieces, strict=True)):
        if piece.kind in gauge.CURL_KINDS:
            curl_part += w * (inner.piece(j) @ Z)[cotree]
        else:
            driven_part -= w * (inner.piece(j) @ X)[basis.v_dofs]
    expected = basis.TT @ driven_part
    expected[: basis.cotree] -= curl_part
    # The same operations on different containers. In V: a few units of
    # rounding on the sum of |theta_k| |A_k| |.| (as the product by parts
    # above) plus the loads' own; T^T (entries 0 or +-1, at most mt per row)
    # carries that bound through |T^T| and adds 2 mt u of its own result.
    absolute = sum(abs(w) * abs(inner.piece(j)) for j, w in enumerate(weights))
    m = int(np.diff(absolute.indptr).max())
    scale = (absolute @ np.maximum(np.abs(X), np.abs(Z)))[basis.v_dofs]
    in_v = 2 * (m + len(weights) + 2) * U * scale + 2 * U * np.abs(driven_part)
    tt = abs(basis.TT)
    mt = int(np.diff(tt.indptr).max())
    tolerance = tt @ in_v + 2 * (mt + 1) * U * (tt @ np.abs(driven_part))
    tolerance[: basis.cotree] += in_v[basis.cotree_rows]
    assert np.all(np.abs(r - expected) <= tolerance)


def test_a_pure_gradient_leaves_the_loads_when_only_curl_pieces_weigh(line):
    op, basis, pieces, _, loads = line
    weights = tuple(
        w if p.kind in gauge.CURL_KINDS else 0
        for w, p in zip(_weights(op), op.pieces, strict=True)
    )
    X = _random(op.space.ndof, loads.shape[1])
    y = np.zeros((len(basis.y_dofs), loads.shape[1]), complex)
    y[basis.cotree :] = _random(len(basis.y_dofs) - basis.cotree, loads.shape[1])
    r = pieces.residual(weights, loads, X, y)
    # y_c = 0: the curl pieces multiply exact zeros and the others have no
    # weight, so the residual is T^T B by the same product
    assert np.array_equal(r, basis.TT @ loads[basis.v_dofs])


def test_curl_only_weights_leave_the_gradient_rows_to_the_loads(line):
    op, basis, pieces, _, loads = line
    weights = tuple(
        w if p.kind in gauge.CURL_KINDS else 0
        for w, p in zip(_weights(op), op.pieces, strict=True)
    )
    X = _random(op.space.ndof, loads.shape[1])
    y = _random(len(basis.y_dofs), loads.shape[1])  # y_c != 0
    r = pieces.residual(weights, loads, X, y)
    # the curl term lands on the cotree rows only: the gradient rows are
    # T^T B by the same operations as here, exactly (an all-rows curl term
    # would change them)
    expected = basis.TT @ loads[basis.v_dofs]
    assert np.array_equal(r[basis.cotree :], expected[basis.cotree :])
    assert not np.array_equal(r[: basis.cotree], expected[: basis.cotree])


def test_the_kept_pieces_are_counted(line):
    _, _, pieces, inner, _ = line
    pieces.residual(
        (0,) * len(pieces._kinds),
        np.zeros((inner.pattern.height, 1), complex),
        np.zeros((inner.pattern.height, 1), complex),
        np.zeros((len(pieces.basis.y_dofs), 1), complex),
    )
    assert inner.nbytes > 0
    index = inner._index
    assert index is not None
    assert inner.nbytes >= index[0].nbytes + index[1].nbytes
    assert pieces.nbytes >= inner.nbytes
    assert set(inner.shared()) <= set(pieces.shared())


# ---- where no step is taken -----------------------------------------------


class _Counting:
    """A base handle that counts its solves."""

    def __init__(self, base):
        self._base = base
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self._base, name)

    def solve_counted(self, *args, **kwargs):
        self.calls += 1
        return self._base.solve_counted(*args, **kwargs)


def _operator(line, scale=1.0):
    op, _, pieces, _, _ = line
    weights = list(_weights(op))
    kinds = [p.kind for p in op.pieces]
    weights[kinds.index("value")] *= scale
    omega = 2 * math.pi * FREQUENCY
    return Operator(op.form(omega), line[1].free, PieceSum(pieces, tuple(weights)))


def _wrap(line, base, operator, calls):
    op, basis, pieces, _, _ = line
    weights = operator.piece_sum.weights
    scaling = pieces.scaling(weights)

    def residual(B, X, y):
        calls.append(1)
        return pieces.residual(weights, B, X, y)

    return GaugedHandle(
        base, basis, scaling, ndof=op.space.ndof, residual=residual, borrow=True
    )


@pytest.mark.usefixtures("backend")
def test_a_direct_solve_takes_one_step_and_a_reused_one_none(line, monkeypatch):
    monkeypatch.setattr(DirectHandle, "_reuse_pays", lambda _: True)
    monkeypatch.setattr(AmortizedRule, "cap", property(lambda _: 100))
    loads = line[4]
    start, near = _operator(line), _operator(line, 1.001)
    handle = DirectHandle.from_operator(
        _operator(line, 2.0), "complex_symmetric", tolerance=1e-6
    )
    handle.refactorize(start, frequency=FREQUENCY)
    counting = _Counting(handle)
    calls: list[int] = []
    _, counts = _wrap(line, counting, start, calls).solve_counted(loads)
    assert counts == ()
    assert counting.calls == 2
    assert len(calls) == 1
    handle.refactorize(near, frequency=FREQUENCY)
    assert handle.last_action == "reused"
    counting.calls = 0
    _, counts = _wrap(line, counting, near, calls).solve_counted(loads)
    assert all(c > 0 for c in counts)
    assert counting.calls == 1
    assert len(calls) == 1
    handle.free()


class _Mixed:
    """A base handle that reports a reused-factor step with capped columns.

    Its solve returns the unit vector scaled by the column number, and the
    counts ``its``; the residual stub records the columns it is given.
    """

    def __init__(self, base, its):
        self._base = base
        self._its = its
        self.loads: list[np.ndarray] = []

    def __getattr__(self, name):
        return getattr(self._base, name)

    def solve_counted(self, loads, **_):
        self.loads.append(np.array(loads))
        return np.array(loads), self._its[: loads.shape[1]]


def test_a_mixed_count_steps_only_the_columns_solved_direct(line):
    op, basis, _, _, _ = line
    k = 4
    B = _random(op.space.ndof, k)
    its = (3, 0, 5, 0)
    base = _Mixed(object(), its)
    base.kind, base.symmetry, base.layout = "direct", "complex_symmetric", None
    seen: list[tuple[int, ...]] = []

    def residual(Bs, Xs, ys):
        seen.append((Bs.shape[1], Xs.shape[1], ys.shape[1]))
        # a recognisable residual per stepped column
        return np.ones((len(basis.y_dofs), Bs.shape[1]), complex)

    scaling = np.ones(len(basis.y_dofs))
    handle = GaugedHandle(
        base, basis, scaling, ndof=op.space.ndof, residual=residual, borrow=True
    )
    X, counts = handle.solve_counted(B)
    assert counts == its
    assert seen == [(2, 2, 2)]  # the two zero-count columns only
    # the second solve got two columns of loads; the others were left alone
    assert base.loads[1].shape[1] == 2
    first = base.loads[0]
    plain = np.zeros_like(X)
    y = first[basis.y_dofs]
    plain[basis.v_dofs] = basis.T @ y
    delta = basis.T @ np.ones((len(basis.y_dofs), 1))
    # unstepped columns hold the first solve; stepped ones add T (ones)
    # (identical operations on identical data per column: exact)
    for j in (0, 2):
        assert np.array_equal(X[:, j], plain[:, j])
    for j in (1, 3):
        assert np.array_equal(X[basis.v_dofs, j], plain[basis.v_dofs, j] + delta[:, 0])
