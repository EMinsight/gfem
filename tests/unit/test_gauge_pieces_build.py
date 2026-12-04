"""The gauged pieces formed from each piece's own entries.

`AssembledPieces.piece` gives a piece on its own entries; the gauge basis
transforms it without taking a submatrix of the whole space. Every gauged
piece equals, entry for entry, the one the full-pattern matrix of the piece
gives through the submatrix formula.
"""

from pathlib import Path

import ngsolve as ngs
import numpy as np
import pytest
import scipy.sparse as sp
import structured_meshes as sm
from netgen.csg import unit_cube

import gfem
from gfem._engine import driven, gauge
from gfem._linalg import pieces as piece_sums
from gfem._linalg.gauge import GaugedPieces

L, W, H = 10.0, 2.0, 1.0  # mm
CPW = Path(__file__).parents[2] / "docs/tutorials/data/cpw.msh"


def _line_mesh(tmp):
    path = tmp / "line.msh"
    sm.write_msh22(path, sm.strip_line(L, W, H, (10, 1, 1)))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _line(mesh, boundaries=()):
    return gfem.Model(
        mesh,
        materials={"dielectric": gfem.Material(eps_r=4.0)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top"), *boundaries],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )


def _split_pieces():
    """Two split volume pieces (one positions array) and a surface piece, kept."""
    mesh = ngs.Mesh(unit_cube.GenerateMesh(maxh=0.5))
    space = ngs.H1(mesh, order=2, complex=True)
    region = ngs.IfPos(ngs.x - 0.5, 1 + 0.5j, 0)
    store = piece_sums.KeptParts()

    def build():
        fixed = [
            piece_sums.FixedPart(
                store, "stiffness", "d", lambda u, v: ngs.grad(u) * ngs.grad(v) * ngs.dx
            ),
            piece_sums.FixedPart(store, "mass", "d", lambda u, v: u * v * ngs.dx),
            None,
        ]
        varying = [
            lambda u, v: region * ngs.grad(u) * ngs.grad(v) * ngs.dx,
            lambda u, v: region * u * v * ngs.dx,
            lambda u, v: u * v * ngs.ds(),
        ]
        assembled = piece_sums.AssembledPieces(space, varying, fixed=fixed)
        return assembled, assembled.pattern

    build()  # the digest's first sight: nothing kept
    return build()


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


def _scipy(matrix):
    data, cols, rowptr = matrix.CSR()
    return sp.csr_matrix(
        (np.array(data), np.array(cols), np.array(rowptr)),
        shape=(matrix.height, matrix.width),
    )


def _assembled(operator, fixed=False):
    integrands = [piece.integrand for piece in operator.pieces]
    parts = None
    if fixed:
        integrands, parts = operator.fixed.split(operator.pieces)
    return piece_sums.AssembledPieces(
        operator.space, integrands, symmetric=operator.symmetric, fixed=parts
    )


def _old_transform(basis, a, kind):
    """The submatrix formula: the gauged piece of a full-pattern matrix."""
    if kind in gauge.CURL_KINDS:
        dofs = basis.v_dofs[basis.cotree_rows]
        hat = sp.csr_matrix(a[dofs][:, dofs])
        n = basis.T.shape[1]
        hat.resize((n, n))
    else:
        sub = a[basis.v_dofs][:, basis.v_dofs]
        hat = sp.csr_matrix(basis.TT @ (sub @ basis.T))
    return hat


def _canonical(hat):
    hat = sp.csr_matrix(hat)
    hat.sum_duplicates()
    hat.sort_indices()
    hat.eliminate_zeros()
    return hat


def _unit(n, k):
    unit = np.zeros(n, complex)
    unit[k] = 1.0
    return tuple(unit)


def _models(tmp_path_factory, cpw):
    mesh = _line_mesh(tmp_path_factory.mktemp("build"))
    sheet = _line(mesh, boundaries=[gfem.Conductor("side", 1e5)])
    absorbing = _line(mesh, boundaries=[gfem.Absorbing("side", order=2)])
    return {"cpw": cpw, "sheet": sheet, "absorbing": absorbing}


@pytest.mark.parametrize("name", ["cpw", "sheet", "absorbing"])
@pytest.mark.parametrize("order", [1, 2])
def test_each_gauged_piece_equals_the_submatrix_formula(
    tmp_path_factory,
    cpw,
    name,
    order,
):
    model = _models(tmp_path_factory, cpw)[name]
    operator = driven.driven_operator(model, order)
    basis = gauge.gauge_basis(operator)
    assembled = _assembled(operator)
    n = len(operator.pieces)
    for k, piece in enumerate(operator.pieces):
        own = assembled.piece(k)
        old = _old_transform(basis, _scipy(assembled.matrix(_unit(n, k))), piece.kind)
        new = basis.transform(own, piece.kind)
        old, new = _canonical(old), _canonical(new)
        # Exact: both are one SciPy product (same kernel, same order of the
        # terms of each output entry); a dropped explicit zero only added a
        # signed zero to partial sums, so no nonzero value and no pattern moves.
        assert np.array_equal(new.indptr, old.indptr)
        assert np.array_equal(new.indices, old.indices)
        assert np.array_equal(new.data, old.data)


def test_a_split_piece_equals_the_submatrix_formula(tmp_path):
    path = sm.write_msh22(
        tmp_path / "line.msh", sm.strip_line(3.0, 2.0, 1.0, (6, 2, 1), core=(1.0, 2.0))
    )

    def model():
        mesh = gfem.Mesh.from_gmsh(path, length_unit="mm")
        core = gfem.MaterialField(eps_r=np.full(len(mesh.elements("core")), 3.0))
        return gfem.Model(
            mesh,
            materials={"dielectric": gfem.Material(eps_r=2.0), "core": core},
            boundaries=[
                gfem.PEC("bottom"),
                gfem.PEC("top"),
                gfem.Absorbing("side", order=2),
            ],
            ports=[
                gfem.LumpedPort("p1", "port1", "+z"),
                gfem.LumpedPort("p2", "port2", "+z"),
            ],
        )

    shared = model()
    operator = driven.driven_operator(shared, 1)
    assert _assembled(operator, fixed=True).pattern  # first sight: nothing kept
    assembled = _assembled(operator, fixed=True)
    assert assembled.pattern is not None
    assert assembled._split  # a piece is split
    basis = gauge.gauge_basis(operator)
    n = len(operator.pieces)
    for k, piece in enumerate(operator.pieces):
        old = _old_transform(basis, _scipy(assembled.matrix(_unit(n, k))), piece.kind)
        new = basis.transform(assembled.piece(k), piece.kind)
        old, new = _canonical(old), _canonical(new)
        # exact for the reason of the unsplit pieces above
        assert np.array_equal(new.indptr, old.indptr)
        assert np.array_equal(new.indices, old.indices)
        assert np.array_equal(new.data, old.data)


def test_a_piece_holds_its_own_entries_and_nothing_else(cpw):
    operator = driven.driven_operator(cpw, 1)
    assembled = _assembled(operator)
    n = len(operator.pieces)
    sizes = []
    for k in range(n):
        own = assembled.piece(k)
        full = _scipy(assembled.matrix(_unit(n, k)))
        # the same values where the full-pattern piece is nonzero ...
        diff = (own - full).tocoo()
        assert np.all(diff.data == 0)
        # ... and nothing nonzero elsewhere (own is a sub-pattern of full)
        assert own.nnz <= full.nnz
        assert own.count_nonzero() == full.count_nonzero()
        sizes.append(own.nnz)
    # a surface piece holds far fewer entries than the volume pattern
    assert min(sizes) < max(sizes) // 4


def test_a_split_piece_adds_its_varying_values_where_sum_into_does():
    assembled, _ = _split_pieces()
    n = len(assembled._integrands)
    for k in range(n):
        own = assembled.piece(k)
        full = _scipy(assembled.matrix(_unit(n, k)))
        diff = (own - full).tocoo()
        assert np.all(diff.data == 0)
        assert own.count_nonzero() == full.count_nonzero()


def test_pieces_without_a_piece_method_fall_back_to_matrices(cpw):
    operator = driven.driven_operator(cpw, 1)
    basis = gauge.gauge_basis(operator)
    kinds = [p.kind for p in operator.pieces]
    plain = GaugedPieces(_assembled(operator), basis, kinds)
    inner = _assembled(operator)

    class Bare:
        """The protocol's members only."""

        pattern = inner.pattern
        generation = inner.generation
        nbytes = 0
        matrix = staticmethod(inner.matrix)
        sum_into = staticmethod(inner.sum_into)
        shared = staticmethod(inner.shared)
        free = staticmethod(inner.free)

    bare = GaugedPieces(Bare(), basis, kinds)
    weights = [1.0 + 0.3j * (i + 1) * (-1) ** i for i in range(len(kinds))]
    a, b = plain.matrix(weights), bare.matrix(weights)
    assert np.array_equal(
        a.AsVector().FV().NumPy(), b.AsVector().FV().NumPy()
    )  # same sums, same order


@pytest.mark.parametrize("curl", [True, False])
def test_pieces_on_one_pattern_share_one_positions_array(cpw, curl):
    operator = driven.driven_operator(cpw, 1)
    basis = gauge.gauge_basis(operator)
    chosen = next(p for p in operator.pieces if (p.kind in gauge.CURL_KINDS) == curl)
    other = next(p for p in operator.pieces if p.kind != chosen.kind)
    # two pieces of one integrand (one pattern) and one of another kind
    integrands = [chosen.integrand, chosen.integrand, other.integrand]
    kinds = [chosen.kind, chosen.kind, other.kind]
    inner = piece_sums.AssembledPieces(
        operator.space, integrands, symmetric=operator.symmetric
    )
    gauged = GaugedPieces(inner, basis, kinds)
    assert gauged.generation is not None  # forms the pieces
    (_, first), (_, second), (_, third) = gauged._parts
    assert second is first
    assert third is not first
