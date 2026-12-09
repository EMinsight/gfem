import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp

from gfem._linalg.superlu import (
    EIGS_TOLERANCE,
    SparseFactor,
    backward_error,
    shift_invert_eigs,
    symmetric_assembly,
    symmetrized,
)

#: The unit round-off of binary64.
U = 2.0**-53


def _pencil(n, dtype, seed=0):
    rng = np.random.default_rng(seed)
    a = sp.random(n, n, density=0.2, random_state=rng) + sp.eye(n) * 3
    b = sp.random(n, n, density=0.2, random_state=rng) + sp.eye(n) * 2
    if dtype is complex:
        a = a + 1j * sp.random(n, n, density=0.1, random_state=rng)
    return sp.csr_matrix(a), sp.csr_matrix(b)


@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("sigma", [0.3, -1.0 + 0.5j])
def test_finds_the_eigenvalues_nearest_the_shift(dtype, sigma):
    a, b = _pencil(40, dtype)
    lam, vecs = shift_invert_eigs(a, b, sigma, 4)
    ref = sla.eigvals(a.toarray(), b.toarray())
    nearest = ref[np.argsort(np.abs(ref - sigma))[:4]]
    assert len(lam) == 4
    for value in nearest:
        assert np.abs(lam - value).min() < 1e-9 * abs(value)
    for i in range(len(lam)):
        assert backward_error(a, b, lam[i], vecs[:, i]) < 1e-10


def test_an_indefinite_shifted_operator_is_factored():
    # A - sigma B indefinite (eigenvalues on both sides of sigma)
    a = sp.diags(np.arange(1.0, 21.0)).tocsr()
    b = sp.eye(20, format="csr")
    lam, _ = shift_invert_eigs(a, b, 10.4, 2)
    np.testing.assert_allclose(np.sort(lam.real), [10.0, 11.0])


def test_k_is_capped_by_the_problem_size():
    a = sp.diags(np.arange(1.0, 6.0)).tocsr()
    lam, vecs = shift_invert_eigs(a, sp.eye(5, format="csr"), 0.0, 50)
    assert len(lam) == 3
    assert vecs.shape == (5, 3)


def test_backward_error_of_an_exact_pair_is_zero():
    a = sp.diags([1.0, 2.0]).tocsr()
    b = sp.eye(2, format="csr")
    assert backward_error(a, b, 2.0, np.array([0.0, 1.0])) == 0.0
    assert backward_error(a, b, 1.0, np.array([0.0, 1.0])) > 0.1


# --- the factor backend: rslab when installed, else SuperLU ---------------


@pytest.fixture(params=["superlu", "rslab"])
def backend(request, monkeypatch):
    """Force one backend of `SparseFactor`."""
    if request.param == "rslab":
        pytest.importorskip("rslab")
    monkeypatch.setattr(
        "gfem._linalg.rslab.rslab_available", lambda: request.param == "rslab"
    )
    return request.param


def _symmetric_pencil(n, dtype, seed=1):
    a, b = _pencil(n, dtype, seed)
    # mirrored entries copied, so the assembly is symmetric bit for bit
    a, b = sp.triu(a) + sp.triu(a, 1).T, sp.triu(b) + sp.triu(b, 1).T
    return sp.csr_matrix(a), sp.csr_matrix(b)


def test_the_forced_backend_runs(backend):
    a, b = _symmetric_pencil(30, float)
    assert SparseFactor(a - 0.3 * b).backend == backend


def _mirror_off(a, rel, fraction=0.3, seed=5):
    """``a`` with a ``fraction`` of its strictly lower entries scaled by ``1 + rel``."""
    c = sp.coo_array(a)
    rng = np.random.default_rng(seed)
    data = c.data.copy()
    hit = (c.row > c.col) & (rng.random(data.size) < fraction)
    data[hit] = data[hit] * (1 + rel)
    return sp.csr_array(sp.coo_array((data, (c.row, c.col)), shape=c.shape))


@pytest.mark.parametrize("dtype", [float, complex])
def test_symmetric_to_round_off_is_symmetric_assembly(dtype):
    a, _ = _symmetric_pencil(30, dtype)
    assert symmetric_assembly(a)
    # an assembled pencil differs from its mirror by a few u of the entry; one
    # ulp (2u of the entry) in a third of the lower entries is inside the
    # bound, 8u of the largest entry (`SYMMETRY_ROUNDOFF`)
    near = _mirror_off(a, 2**-52)
    assert (near != near.T).nnz > 0
    assert symmetric_assembly(near)
    # the symmetric part has no asymmetry left, and moved no entry by more
    # than the asymmetry it removed
    sym = symmetrized(near)
    assert (sym != sym.T).nnz == 0
    assert abs(sym - near).max() <= 8 * U * abs(near).max()
    # a real asymmetry (1e-8 relative, ~1e8 u) is not round-off
    assert not symmetric_assembly(_mirror_off(a, 1e-8))


def test_the_rslab_path_follows_the_symmetry():
    pytest.importorskip("rslab")
    a, b = _symmetric_pencil(30, complex)
    na, nb = _pencil(30, complex)
    assert type(SparseFactor(a - 0.3 * b)._rslab).__name__ == "Ldlt"
    assert type(SparseFactor(na - 0.3 * nb)._rslab).__name__ == "Lu"
    # a few u of asymmetry (an assembled pencil's) still takes the LDL^T path,
    # a real asymmetry the LU one
    assert (
        type(SparseFactor(_mirror_off(a - 0.3 * b, 2**-52))._rslab).__name__ == "Ldlt"
    )
    assert type(SparseFactor(_mirror_off(a - 0.3 * b, 1e-8))._rslab).__name__ == "Lu"


def _residual(m, x, r):
    dense = m.toarray()
    return np.linalg.norm(dense @ x - r) / (
        np.linalg.norm(dense) * np.linalg.norm(x) + np.linalg.norm(r)
    )


@pytest.mark.parametrize("dtype", [float, complex])
def test_the_solve_of_a_nearly_symmetric_pencil_is_backward_stable_against_it(dtype):
    pytest.importorskip("rslab")
    n = 40
    a, b = _symmetric_pencil(n, dtype)
    k = _mirror_off(a - (0.3 + 0.1j if dtype is complex else 0.3) * b, 2**-52)
    factor = SparseFactor(k)
    assert factor.backend == "rslab"
    assert type(factor._rslab).__name__ == "Ldlt"
    rng = np.random.default_rng(3)
    r = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    x = factor.solve(r)
    # the factored matrix is (K + K^T)/2 = K + E with |E_ij| <= u |K_ij|
    # (half of a 2u mirrored pair), so |E|_2 <= n u max|K| <= n u |K|_2; the
    # pivoted factorization of that matrix adds its own backward error, the
    # 1e-13 (about 900 u) allowance of the other solve tests
    assert _residual(k, x, r) <= 1e-13 + n * U


@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("dtype", [float, complex])
def test_solve_takes_1d_2d_and_complex_rhs(symmetric, dtype):
    n = 40
    a, b = (_symmetric_pencil if symmetric else _pencil)(n, dtype)
    m = sp.csr_matrix(a - (0.3 + 0.1j if dtype is complex else 0.3) * b)
    rng = np.random.default_rng(2)
    rhs = rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3))
    factor = SparseFactor(m)
    # backward error of a pivoted factorization is a few times u; the
    # forward error is that times the condition number, so compare through
    # the residual, which carries no conditioning
    for r in (rhs[:, 0], rhs, rhs.real[:, 0], rhs.real):
        x = factor.solve(r)
        assert x.shape == r.shape
        # 1e-13 is about 900 u, u = 2^-53 = 1.1e-16, a growth/size allowance
        assert _residual(m, x, r) < 1e-13


@pytest.mark.parametrize("symmetric", [True, False])
def test_the_backends_find_the_same_modes(monkeypatch, symmetric):
    pytest.importorskip("rslab")
    a, b = (_symmetric_pencil if symmetric else _pencil)(40, complex)
    sigma = 0.3 - 0.2j
    found = {}
    for name in ("superlu", "rslab"):
        monkeypatch.setattr(
            "gfem._linalg.rslab.rslab_available", lambda name=name: name == "rslab"
        )
        found[name] = shift_invert_eigs(a, b, sigma, 4)[0]
    s, r = (np.sort_complex(found[k] - sigma) for k in ("superlu", "rslab"))
    # ARPACK stops at a relative error EIGS_TOLERANCE on theta = 1/(lam -
    # sigma), which is the relative error on lam - sigma; each backend is
    # within it of the exact value, so they differ by at most twice it. The
    # factorization round-off (u times the conditioning, ~1e-13 here) is
    # far below.
    np.testing.assert_allclose(r, s, rtol=2 * EIGS_TOLERANCE, atol=0)
