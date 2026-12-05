"""Merged positions, merged template mask, row-parallel gauged products.

The positions of a gauged piece and the template's mask come from sorted
merges instead of searches; the template's pattern comes from the whole
element graph instead of a submatrix; the gauged products run on row
blocks. Each gives what the plain formula gives.
"""

from pathlib import Path

import ngsolve as ngs
import numpy as np
import pytest
import scipy.sparse as sp
import structured_meshes as sm

import gfem
from gfem._engine import driven, gauge
from gfem._engine.runtime import serial_spaces
from gfem._linalg import pieces as piece_sums

L, W, H = 10.0, 2.0, 1.0  # mm
CPW = Path(__file__).parents[2] / "docs/tutorials/data/cpw.msh"


@pytest.fixture(scope="module")
def line(tmp_path_factory):
    path = tmp_path_factory.mktemp("merge") / "line.msh"
    sm.write_msh22(path, sm.strip_line(L, W, H, (10, 1, 1)))
    mesh = gfem.Mesh.from_gmsh(path, length_unit="mm")
    return gfem.Model(
        mesh,
        materials={"dielectric": gfem.Material(eps_r=4.0)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top"), gfem.Absorbing("side")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )


@pytest.fixture(scope="module")
def cpw():
    mesh = gfem.Mesh.from_gmsh(CPW, length_unit="um")
    return gfem.Model(
        mesh,
        materials={"substrate": gfem.Material(eps_r=4.0), "air": gfem.Material()},
        excluded=("signal_metal", "ground_metal"),
        boundaries=[
            gfem.PEC("signal"),
            gfem.PEC("signal_wall"),
            gfem.PEC("ground"),
            gfem.PEC("backside"),
            gfem.Absorbing("top"),
            gfem.Absorbing("side"),
        ],
        ports=[
            gfem.LumpedPort("p1", ("p1a", "p1b"), ("+y", "-y"), impedance=50.0),
            gfem.LumpedPort("p2", ("p2a", "p2b"), ("+y", "-y"), impedance=50.0),
        ],
    )


def _gauged_pieces(model, order=1):
    operator = driven.driven_operator(model, order)
    basis = gauge.gauge_basis(operator)
    assembled = piece_sums.AssembledPieces(
        operator.space,
        [piece.integrand for piece in operator.pieces],
        symmetric=operator.symmetric,
    )
    hats = [
        basis.transform(assembled.piece(k), piece.kind)
        for k, piece in enumerate(operator.pieces)
    ]
    return operator, basis, hats


@pytest.mark.parametrize("name", ["cpw", "line"])
def test_merged_positions_equal_the_searched_ones(request, monkeypatch, name):
    _, basis, hats = _gauged_pieces(request.getfixturevalue(name))
    sizes = {hat.nnz for hat in hats}
    assert len(sizes) > 1  # the pieces span both branches' shares
    for hat in hats:
        monkeypatch.setattr(gauge, "_MERGE_RATIO", 10**12)  # always merge
        merged = basis.positions(hat)
        monkeypatch.setattr(gauge, "_MERGE_RATIO", 0)  # always search
        searched = basis.positions(hat)
        assert merged.dtype == np.int64
        # positions are integers: equal exactly
        assert np.array_equal(merged, searched)
    # the whole pattern sits at its own positions
    monkeypatch.setattr(gauge, "_MERGE_RATIO", 10**12)
    assert np.array_equal(basis.positions(basis.pattern), np.arange(basis.pattern.nnz))


@pytest.mark.parametrize("ratio", [0, 10**12])
def test_an_entry_outside_the_pattern_raises_on_both_branches(line, monkeypatch, ratio):
    _, basis, _ = _gauged_pieces(line)
    p = basis.pattern
    row = int(np.argmax(np.diff(p.indptr) < p.shape[1]))
    absent = np.setdiff1d(
        np.arange(p.shape[1]), p.indices[p.indptr[row] : p.indptr[row + 1]]
    )
    coo = sp.coo_matrix(p)
    hat = sp.csr_matrix(
        (
            np.append(coo.data, 1),
            (np.append(coo.row, row), np.append(coo.col, absent[0])),
        ),
        shape=p.shape,
    )
    hat.sum_duplicates()
    hat.sort_indices()
    monkeypatch.setattr(gauge, "_MERGE_RATIO", ratio)
    with pytest.raises(ValueError, match="outside the gauged pattern"):
        basis.positions(hat)


@pytest.mark.parametrize("workers", [1, 2, 3, 7])
def test_a_parallel_product_equals_the_serial_one(workers):
    rng = np.random.default_rng(3)
    a = sp.random(50, 40, density=0.15, format="lil", random_state=rng)
    a[10:25, :] = 0  # empty rows
    a = a.tocsr().astype(complex)
    a.data = a.data * (1 + 0.5j)
    a = sp.vstack(
        [a, sp.csr_matrix((12, 40), dtype=complex)]
    ).tocsr()  # no entries last
    b = sp.random(40, 30, density=0.2, format="csr", random_state=rng)
    serial = sp.csr_matrix(a @ b)
    parallel = gauge._parallel_product(a, b, workers)
    for x in (serial, parallel):
        x.sort_indices()
    # Exact: every output row is made by the same SciPy kernel, from the same
    # row of a and the same b, accumulating its terms in the order of a's
    # stored entries; a block only changes which rows one call handles.
    assert parallel.shape == serial.shape
    assert np.array_equal(parallel.indptr, serial.indptr)
    assert np.array_equal(parallel.indices, serial.indices)
    assert np.array_equal(parallel.data, serial.data)


def _old_mask(values, graph, pattern, y_dofs, width):
    """The searched mask: row-keyed binary search of the pattern in the graph."""
    rowptr, cols = graph
    values[:] = 0
    rowptr = rowptr.astype(np.int64)
    lengths = np.diff(pattern.indptr)
    rows = y_dofs
    starts, ends = rowptr[rows], rowptr[rows + 1]
    span = ends - starts
    offset = np.cumsum(span) - span
    at = np.repeat(starts - offset, span) + np.arange(span.sum())
    n = len(rows)
    keys = np.repeat(np.arange(n, dtype=np.int64), span) * width + cols[at]
    wanted = (
        np.repeat(np.arange(n, dtype=np.int64), lengths) * width
        + y_dofs[pattern.indices]
    )
    found = np.searchsorted(keys, wanted)
    values[at[found]] = 1


class _Matrix:
    """What `_mask` reads of an NGSolve matrix: a value vector and a width."""

    def __init__(self, nze, width):
        self.values = np.zeros(nze)
        self.width = width

    def AsVector(self):  # noqa: N802
        return self

    def FV(self):  # noqa: N802
        return self

    def NumPy(self):  # noqa: N802
        return self.values


def _random_graph(n, rng):
    dense = rng.random((n, n)) < 0.15
    dense[3, :] = True  # a number DOF's dense row
    dense[:, 5] = True
    g = sp.csr_matrix(dense)
    return g.indptr, g.indices.astype(np.uint32)


@pytest.mark.parametrize("chunk", [1 << 22, 40])
def test_the_merged_mask_equals_the_searched_mask(monkeypatch, chunk):
    monkeypatch.setattr(gauge, "_MASK_CHUNK", chunk)  # chunk 40: many chunks
    rng = np.random.default_rng(5)
    n = 60
    rowptr, cols = _random_graph(n, rng)
    y_dofs = np.sort(rng.choice(n, 40, replace=False))
    # a random sub-pattern of the graph on the free rows and columns
    graph = sp.csr_matrix(
        (np.ones(len(cols)), cols.astype(np.int64), rowptr), shape=(n, n)
    )
    free = graph[y_dofs][:, y_dofs]
    free.data[rng.random(free.nnz) < 0.4] = 0
    free.eliminate_zeros()
    pattern = sp.csr_matrix(free)
    new = _Matrix(len(cols), n)
    old = _Matrix(len(cols), n)
    gauge._mask(new, rowptr, cols, pattern, y_dofs)
    _old_mask(old.values, (rowptr, cols), pattern, y_dofs, n + 1)
    assert np.array_equal(new.values, old.values)
    assert new.values.sum() == pattern.nnz
    # an entry the graph lacks
    outside = np.argwhere(~(graph[y_dofs][:, y_dofs].toarray() > 0))
    if len(outside):
        bad = sp.csr_matrix(
            ([1.0], ([outside[0][0]], [outside[0][1]])), shape=pattern.shape
        )
        with pytest.raises(RuntimeError, match="leaves the gauge space"):
            gauge._mask(new, rowptr, cols, bad, y_dofs)


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("name", ["cpw", "line"])
def test_the_template_pattern_equals_the_submatrix_formula(request, name, order):
    operator = driven.driven_operator(request.getfixturevalue(name), order)
    basis = gauge.gauge_basis(operator)
    base = operator.space.GetBaseSpace()
    _, h1 = base.CreateGradient()
    with serial_spaces():
        spaces = [
            base,
            h1,
            *(ngs.NumberSpace(base.mesh, complex=True) for _ in range(basis.floating)),
        ]
        gauge_space = ngs.FESpace(spaces)
    trial, test = gauge_space.TnT()
    form = ngs.BilinearForm(gauge_space, symmetric=False)
    form += trial[0] * test[0] * ngs.dx
    form.Assemble()
    _, cols, rowptr = form.mat.CSR()
    n_y = gauge_space.ndof
    graph = sp.csr_matrix(
        (np.ones(len(cols), np.float32), np.asarray(cols), np.asarray(rowptr)),
        shape=(n_y, n_y),
    )
    v = gauge._active_dofs(operator.space, base)[basis.v_dofs]
    element = graph[v][:, v]
    a = abs(basis.T).astype(np.float32)
    old = sp.csr_matrix(a.T @ (element @ a))
    old.sum_duplicates()
    old.sort_indices()
    assert np.array_equal(basis.pattern.indptr, old.indptr)
    assert np.array_equal(basis.pattern.indices, old.indices)
    assert basis.ungauged_nnz == element.nnz
    assert basis.template.nze == old.nnz


def test_the_template_cases_include_floating_conductors(cpw):
    # the cpw model has several floating potentials, whose dense number rows
    # the template's product leaves out: the pattern test above covers them
    basis = gauge.gauge_basis(driven.driven_operator(cpw, 1))
    assert basis.floating >= 2
