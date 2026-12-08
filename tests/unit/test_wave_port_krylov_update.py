r"""A wave-port sweep on ``bddc_gmres`` or ``pmg_gmres`` solves its excitations only.

The wave ports' modal term :math:`W = U C U^\mathsf{T}` (two columns of
:math:`U` per port) goes inside the Krylov matrix-vector product on one
process, with the preconditioner of :math:`A`; Woodbury would add the
:math:`A^{-1} U` columns to each sample's solve.

The guide is three layers, a lossy anisotropic section between two dielectric
ones, with the modal ports at both ends, on a coarse mesh (under 500 free DOFs)
so that every operator of a solve is recorded as a dense matrix. The tolerance
checks are bounds computed from those matrices, derived below, never constants
fitted to measured differences: they hold wherever the solvers stop as they
promise, whatever the platform's BLAS or the dependency versions.

**What a Krylov solve promises.** GMRES, left preconditioned by :math:`P`,
stops column :math:`j` once its estimate of :math:`\lVert P r_j \rVert` is at
most :math:`\tau \lVert P b_j \rVert` (cold or warm start alike; a reused
preconditioner stops at a tighter tolerance, and a capped column ends on the
rebuilt :math:`P`). Its recurrence estimate drifts from the true preconditioned
residual by round-off growing with the iterations, at most
:math:`g_j = n_j u \lVert P \rVert_F \lVert M \rVert_F \lVert x_j \rVert`
(:math:`n_j` iterations, :math:`u` the unit round-off, Frobenius norms above
the spectral ones). So the true :math:`\rho_j = P r_j` has
:math:`\lVert \rho_j \rVert \le \tau \lVert P b_j \rVert + g_j`.

**From residuals to S.** :math:`S_{ij} = f_i^\mathsf{T} x_j - \delta_{ij}`
with :math:`f_i` port :math:`i`'s outgoing-wave functional. Take the direct
path's system :math:`M_d x = b_d` (free DOFs) as the reference: a computed
:math:`\tilde x_j` of any path has the exact error
:math:`\tilde x_j - x^\star_j = M_d^{-1} (b_{d,j} - M_d \tilde x_j)`, and that
residual splits into the two systems' difference
:math:`(b_d - b) + (M - M_d) \tilde x` (round-off: both assemble the same
operator) and the path's own :math:`b - M \tilde x`:

- direct (Woodbury on a factorization): its residual, computed, plus the
  round-off of computing it;
- inside (GMRES on :math:`M = A + W`): :math:`P^{-1} \rho_j`, so
  :math:`|f_i^\mathsf{T} \delta x_j| \le \lVert P^{-\mathsf{T}} M_d^{-\mathsf{T}}
  f_i \rVert \lVert \rho_j \rVert`;
- Woodbury on GMRES: with :math:`A \tilde Y = B + r^Y`,
  :math:`A \tilde Z = U + r^Z`, :math:`K = I + C V^\mathsf{T} \tilde Z` and any
  :math:`s`, :math:`(A + W)(\tilde Y - \tilde Z s) = B + r^Y - r^Z s
  + U (C V^\mathsf{T} \tilde Y - K s)` exactly, so with :math:`s` the
  combination's own coefficients the error is the GMRES residuals
  :math:`\rho^Y_j + \sum_k |s_{kj}| \rho^Z_k` through the same
  :math:`P^{-1}`, plus the combination's round-off.

Each path's S then lies within the sum of its terms of the exact S of the
direct's system, so two paths agree within the sum of their bounds.
"""

import dataclasses
import pathlib

import jax
import jax.numpy as jnp
import ngsolve as ngs
import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp
import wave_port_cases as w

import gfem
from gfem._engine import cache, port_network, system_operator, terms
from gfem._linalg.krylov_handle import KrylovHandle
from gfem._linalg.krylov_update import KrylovUpdate
from gfem._linalg.lowrank import LowRankUpdate

#: Below the second mode's cutoff crossing.
FREQUENCIES = (14e9, 15e9)
PROBLEM = gfem.Driven(frequency=FREQUENCIES)
#: GMRES relative tolerance of the S checks.
TAU = 1e-8
#: The unit round-off.
UNIT = np.finfo(float).eps / 2
#: A dielectric, the lossy anisotropic section, a dielectric; the ports sit in
#: the dielectric at both ends, so their terms do not depend on the section.
LAYERS = (
    ("dielectric", 4.0, 4.0),
    ("section", w.CASE_L[1][1], 4.0),
    ("dielectric", 4.0, 4.0),
)
#: The mesh file's unit, m.
MM = 1e-3


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = pathlib.Path(tmp_path_factory.mktemp("guide")) / "guide.msh"
    return w.ported_guide(path, LAYERS, left_port=True, nx=3, ny=1, nz_per_mm=0.5)


@pytest.fixture(scope="module")
def guide(mesh):
    return w.ported_model(mesh, LAYERS, w.TWO_PORTS)


# --- every operator of a solve, dense -------------------------------------------


def _dense(apply, free):
    """``apply`` on the free unit vectors, free rows: the operator, dense."""
    E = np.zeros((free.size, int(free.sum())))
    E[np.flatnonzero(free), np.arange(free.sum())] = 1
    return np.asarray(apply(E))[free]


def _preconditioner(handle):
    """``P[:, free]``: the held preconditioner on the free unit vectors."""
    pre = handle._preconditioner.mat
    vec = ngs.la.CreateVVector(handle.ndof, complex=True)
    img = vec.CreateVector()
    columns = []
    for j in np.flatnonzero(handle._free):
        vec[:] = 0
        vec.FV().NumPy()[j] = 1
        img.data = pre * vec
        columns.append(img.FV().NumPy().copy())
    return np.stack(columns, axis=1)


@dataclasses.dataclass
class Solve:
    """One solve of ``A + W`` and its operators.

    ``B`` and ``X`` are full; ``M`` is ``A + W`` on the free DOFs; ``Ps`` the
    preconditioners (``P[:, free]``) its columns may have ended on.
    """

    path: str
    free: np.ndarray
    M: np.ndarray
    B: np.ndarray
    X: np.ndarray
    tolerance: float = 0.0
    its: tuple[int, ...] = ()
    Ps: list[np.ndarray] = dataclasses.field(default_factory=list)
    woodbury: dict | None = None
    space: ngs.FESpace | None = None
    omega: float = np.nan
    F: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0))


class Recorder:
    """Every Krylov solve's columns, the updates built, the update solves."""

    def __init__(self):
        self.columns: list[tuple[int, tuple[int, ...], bool]] = []
        self.krylov: list[tuple[np.ndarray, tuple[int, ...], float, list]] = []
        self.solves: list[Solve] = []
        self.updates = 0
        self.networks: dict[float, port_network.PortNetwork] = {}


@pytest.fixture
def record(monkeypatch):
    seen = Recorder()
    krylov_solve = KrylovHandle.solve_counted
    inside_solve = KrylovUpdate.solve_counted
    woodbury_solve = LowRankUpdate.solve_counted
    init = KrylovUpdate.__init__
    rows = port_network.PortNetwork._rows

    def on_krylov(self, B, **kwargs):
        tolerance = kwargs.get("tolerance") or self.tolerance
        held = self._preconditioner
        Ps = [_preconditioner(self)]
        X, its = krylov_solve(self, B, **kwargs)
        if self._preconditioner is not held:  # a capped column rebuilt it
            Ps.append(_preconditioner(self))
        columns = np.shape(B)[1] if np.ndim(B) > 1 else 1
        seen.columns.append((columns, its, self._update is not None))
        seen.krylov.append((X, its, tolerance, Ps))
        return X, its

    def on_inside(self, B, **kwargs):
        assert not kwargs.get("transpose")
        X, its = inside_solve(self, B, **kwargs)
        _, _, tolerance, Ps = seen.krylov[-1]
        base = self.base
        free = base._free
        seen.solves.append(
            Solve(
                "inside",
                free,
                _dense(self.apply, free),
                np.asarray(B),
                X,
                tolerance,
                its,
                Ps,
                space=base._form.space,
            )
        )
        return X, its

    def on_woodbury(self, B, **kwargs):
        assert not kwargs.get("transpose")
        before = len(seen.krylov)
        X, its = woodbury_solve(self, B, **kwargs)
        base = self.base
        free = base._free
        solve = Solve("direct", free, _dense(self.apply, free), np.asarray(B), X)
        if isinstance(base, KrylovHandle):
            # one base solve of [B, U]: Y and Z, never a cached Z
            assert len(seen.krylov) == before + 1
            out, inner, solve.tolerance, solve.Ps = seen.krylov[before]
            k = solve.B.shape[1]
            U, V, C = self._factors(False)
            solve.path = "woodbury"
            solve.woodbury = {
                "A": _dense(base.apply, free),
                "U": U,
                "V": V,
                "C": C,
                "Y": out[:, :k],
                "Z": out[:, k:],
                "its_Y": np.asarray(inner[:k]),
                "its_Z": np.asarray(inner[k:]),
            }
        seen.solves.append(solve)
        return X, its

    def counted_init(self, *args, **kwargs):
        seen.updates += 1
        return init(self, *args, **kwargs)

    def on_rows(self, omega, projected):
        seen.networks[float(omega)] = self
        return rows(self, omega, projected)

    monkeypatch.setattr(KrylovHandle, "solve_counted", on_krylov)
    monkeypatch.setattr(KrylovUpdate, "solve_counted", on_inside)
    monkeypatch.setattr(LowRankUpdate, "solve_counted", on_woodbury)
    monkeypatch.setattr(KrylovUpdate, "__init__", counted_init)
    monkeypatch.setattr(port_network.PortNetwork, "_rows", on_rows)
    cache.release_memory()
    yield seen
    cache.release_memory()


def _solved(seen, run):
    """``run()`` and its update solves, each with its ω and functional, by ω.

    Each run starts afresh: a Krylov sweep would otherwise start from the
    previous run's solution (the design guess kept with the discretization),
    and the paths would not be compared independently.
    """
    seen.solves.clear()
    seen.networks.clear()
    cache.release_memory()
    out = run()
    cache.release_memory()
    solves = list(seen.solves)
    assert len(solves) == len(FREQUENCIES)
    omegas = list(seen.networks)
    for solve in solves:
        # the sample whose excitation is this solve's right-hand side
        gaps = [np.linalg.norm(seen.networks[o].rhs(o) - solve.B) for o in omegas]
        solve.omega = omegas[int(np.argmin(gaps))]
        solve.F = seen.networks[solve.omega].functional(solve.omega)
    solves.sort(key=lambda s: s.omega)
    return out, solves


# --- the bounds ---------------------------------------------------------------


def _norms(a):
    return np.linalg.norm(a, axis=0)


def _error(solve, ref, lens):
    """A bound of ``|lens (x̃_j - x*_j)|`` (2-norm) per column.

    ``x*`` is the exact solution of ``ref``'s system; ``lens`` maps the free
    DOFs to what is measured (a functional's row, a norm's square root).
    """
    free = ref.free
    assert np.array_equal(solve.free, free)
    n = int(free.sum())
    Md = ref.M
    # every residual reaches the measure through T = lens M_d^-1
    T = sla.solve(Md.T, lens.T).T
    x = solve.X[free]
    bound = np.zeros(x.shape[1])
    if solve is not ref:
        # the two systems' difference, computed, and its round-off
        diff = (ref.B - solve.B)[free] + (solve.M - Md) @ x
        norm_m = np.linalg.norm(solve.M, "fro") + np.linalg.norm(Md, "fro")
        bound += np.linalg.norm(T, 2) * (_norms(diff) + n * UNIT * norm_m * _norms(x))
    M, b = solve.M, solve.B[free]
    if solve.path == "direct":
        residual = _norms(b - M @ x) + n * UNIT * (
            np.linalg.norm(M, "fro") * _norms(x) + _norms(b)
        )
        return bound + np.linalg.norm(T, 2) * residual
    krylov = np.zeros_like(bound)
    for P in solve.Ps:
        through = np.linalg.norm(sla.solve(P[free].T, T.T).T, 2)  # |T P^-1|
        if solve.path == "inside":
            drift = np.asarray(solve.its) * UNIT * np.linalg.norm(P, "fro")
            rho = solve.tolerance * _norms(P @ b) + drift * np.linalg.norm(
                M, "fro"
            ) * _norms(x)
        else:
            rho = _woodbury_residuals(solve, P)
        krylov = np.maximum(krylov, through * rho)
    bound += krylov
    if solve.woodbury is not None:
        bound += _woodbury_rounding(solve, T)
    return bound


def _coefficients(solve):
    """``K`` and the combination's ``s``, from the computed ``Y`` and ``Z``."""
    wb = solve.woodbury
    V, C, Y, Z = wb["V"], wb["C"], wb["Y"], wb["Z"]
    K = np.eye(C.shape[0]) + C @ (V.T @ Z)
    return K, np.linalg.solve(K, C @ (V.T @ Y))


def _woodbury_residuals(solve, P):
    """``|rho^Y_j| + sum_k |s_kj| |rho^Z_k|`` for the base solves on ``P``."""
    wb = solve.woodbury
    free = solve.free
    U, Y, Z = wb["U"][free], wb["Y"][free], wb["Z"][free]
    _, s = _coefficients(solve)
    drift = UNIT * np.linalg.norm(P, "fro") * np.linalg.norm(wb["A"], "fro")
    tau = solve.tolerance
    rho_y = tau * _norms(P @ solve.B[free]) + wb["its_Y"] * drift * _norms(Y)
    rho_z = tau * _norms(P @ U) + wb["its_Z"] * drift * _norms(Z)
    return rho_y + np.abs(s).T @ rho_z


def _woodbury_rounding(solve, T):
    """What the combination ``X = Y - Z s`` misses of the exact identity.

    ``d = X - (Y - Z s)`` and ``q = C Vᵀ Y - K s``, computed, plus the
    round-off of computing them (``p + 2`` terms in each sum).
    """
    wb = solve.woodbury
    free = solve.free
    U, V, C, Y, Z = wb["U"], wb["V"], wb["C"], wb["Y"], wb["Z"]
    K, s = _coefficients(solve)
    d = solve.X - (Y - Z @ s)
    q = C @ (V.T @ Y) - K @ s
    rounding = (C.shape[0] + 2) * UNIT
    combination = _norms(Y) + np.abs(s).T @ _norms(Z)
    small = np.linalg.norm(C, 2) * np.linalg.norm(V, 2) * _norms(Y)
    small += np.linalg.norm(K, 2) * _norms(s)
    return np.linalg.norm(T @ solve.M, 2) * (
        _norms(d[free]) + rounding * combination
    ) + np.linalg.norm(T @ U[free], 2) * (_norms(q) + rounding * small)


def _s_bound(solve, ref):
    """``|S_ij - S*_ij|`` bounded per entry, ``S*`` exact for ``ref``'s system.

    ``S - S* = f*ᵀ (x̃ - x*) + (f - f*)ᵀ x̃``, and the sum ``fᵀ x̃`` rounds.
    """
    free = ref.free
    F, ref_F, x = solve.F[free], ref.F[free], solve.X[free]
    rows = []
    for i in range(F.shape[1]):
        own = np.linalg.norm(F[:, i] - ref_F[:, i])
        own += F.shape[0] * UNIT * np.linalg.norm(F[:, i])
        rows.append(_error(solve, ref, ref_F[:, i][None, :]) + own * _norms(x))
    return np.array(rows)


def _s(model, solver, tolerance=TAU):
    options = gfem.SolverOptions(linear_solver=solver, tolerance=tolerance)
    return np.asarray(gfem.solve(model, PROBLEM, options=options).s.values)


@pytest.mark.parametrize("solver", ["bddc_gmres", "pmg_gmres"])
def test_s_agrees_with_direct_and_with_woodbury(guide, record, monkeypatch, solver):
    direct, refs = _solved(record, lambda: _s(guide, "direct"))
    assert record.updates == 0  # a direct handle keeps Woodbury
    record.columns.clear()
    inside, insides = _solved(record, lambda: _s(guide, solver))
    inside_columns = list(record.columns)
    record.columns.clear()
    with monkeypatch.context() as m:
        m.setattr(system_operator, "_in_the_operator", lambda *_: False)
        woodbury, woodburys = _solved(record, lambda: _s(guide, solver))
    woodbury_columns = list(record.columns)
    paths = [s.path for s in refs + insides + woodburys]
    assert paths == ["direct"] * 2 + ["inside"] * 2 + ["woodbury"] * 2

    for k, (ref, a, b) in enumerate(zip(refs, insides, woodburys, strict=True)):
        assert ref.omega == a.omega == b.omega
        direct_bound = _s_bound(ref, ref)
        inside_bound = _s_bound(a, ref)
        woodbury_bound = _s_bound(b, ref)
        # each S lies within its bound of the exact S of the direct's system
        assert np.all(np.abs(inside[k] - direct[k]) <= inside_bound + direct_bound)
        assert np.all(np.abs(woodbury[k] - direct[k]) <= woodbury_bound + direct_bound)
        assert np.all(np.abs(inside[k] - woodbury[k]) <= inside_bound + woodbury_bound)
        # a real check: far below S, a power-wave ratio of order one
        worst = max(inside_bound.max(), woodbury_bound.max())
        assert worst <= 1e-3 * np.abs(direct[k]).max()

    # one column per excitation (both ports), where Woodbury also solved the
    # two columns of U per wave port
    assert {columns for columns, _, _ in inside_columns} == {2}
    assert all(update for _, _, update in inside_columns)
    assert {columns for columns, _, _ in woodbury_columns} == {2 + 4}
    assert not any(update for _, _, update in woodbury_columns)
    spent_inside = sum(sum(its) for _, its, _ in inside_columns)
    spent_woodbury = sum(sum(its) for _, its, _ in woodbury_columns)
    assert spent_inside < spent_woodbury


def test_an_update_is_built_only_on_a_krylov_base(guide, record):
    _s(guide, "bddc_gmres")
    assert record.updates > 0
    record.updates = 0
    cache.release_memory()
    _s(guide, "direct")
    assert record.updates == 0


def test_woodbury_stays_for_a_floquet_shift_and_a_hermitian_base():
    # the routing's conditions, on the term: a row-scaled or infinite shift is
    # exact in the capacitance, not in GMRES's operator
    term = system_operator.LowRankTerm(np.ones((4, 1)), np.eye(1))

    class Base(KrylovHandle):
        def __init__(self):  # no preconditioner: only the routing reads it
            self.symmetry = "complex_symmetric"
            self._complex = True

    base = Base()
    assert system_operator._in_the_operator(base, term)
    for other in (
        {"row_scaled": True},
        {"infinite": np.array([True])},
    ):
        flagged = system_operator.LowRankTerm(
            np.ones((4, 1)), np.zeros((1, 1)), **other
        )
        assert not system_operator._in_the_operator(base, flagged)
    base.symmetry = "hermitian"
    assert not system_operator._in_the_operator(base, term)


# --- the gradient ---------------------------------------------------------------

#: GMRES tolerance of the gradient test's solves.
TOL_GRADIENT = 1e-10
#: The objective ``sum_f Re S21 + Im S11`` is linear in S: its gradient is
#: ``sum Re(a_ij dS_ij)`` with ``a = 1`` at (2, 1) and ``-i`` at (1, 1).
COTANGENT = ((1, 0, 1.0), (0, 0, -1j))


def _field_model(mesh, eps):
    return gfem.Model(
        mesh,
        materials={
            "dielectric": gfem.Material(eps_r=4.0),
            "section": gfem.MaterialField(eps_r=eps),
        },
        boundaries=[gfem.PEC("walls")],
        ports=list(w.TWO_PORTS),
    )


def _section_mass(space, free):
    """``G^(1/2)`` and ``G``, the section cells' summed mass on the free DOFs."""
    u, v = space.TnT()
    form = ngs.BilinearForm(space)
    form += u * v * ngs.dx(definedon=space.mesh.Materials("section"))
    form.Assemble()
    G = sp.csr_matrix(form.mat.CSR()).toarray()[np.ix_(free, free)]
    assert np.abs(G.imag).max() <= UNIT * np.abs(G).max()
    lam, Q = np.linalg.eigh(G.real)
    return np.sqrt(np.clip(lam, 0, None))[:, None] * Q.T, G.real


def _gradient_bound(solve, ref, G_half):
    r"""``|g - g*|`` (2-norm over the cells) of one sample, ``g*`` exact for ``ref``.

    The adjoint of port :math:`i` is :math:`c_i x_i` (reciprocity, no solve),
    so :math:`g_k = k_0^2 \sum \mathrm{Re}(a_{ij} c_i x_i^\mathsf{T} G_k x_j)`
    with :math:`G_k` cell :math:`k`'s mass, positive semi-definite. Then
    :math:`\tilde x_i^\mathsf{T} G_k \tilde x_j - x_i^\mathsf{T} G_k x_j =
    \delta x_i^\mathsf{T} G_k \tilde x_j + x_i^\mathsf{T} G_k \delta x_j`, and
    Cauchy-Schwarz in each :math:`G_k`, then over the cells, gives
    :math:`\lVert (a^\mathsf{T} G_k b)_k \rVert_2 \le \sum_k \lVert a
    \rVert_{G_k} \lVert b \rVert_{G_k} \le \lVert a \rVert_G \lVert b
    \rVert_G` with :math:`G = \sum_k G_k`.
    """
    free = ref.free
    k0 = terms.wavenumber(solve.omega, MM)
    e = _error(solve, ref, G_half)  # |x̃_j - x*_j|_G
    x = _norms(G_half @ solve.X[free])
    total = 0.0
    for i, j, a in COTANGENT:
        c = port_network.parallel_scale(solve.F[:, i], solve.B[:, i])
        c_ref = port_network.parallel_scale(ref.F[:, i], ref.B[:, i])
        assert c is not None
        assert c_ref is not None
        total += (
            k0**2
            * abs(a)
            * (
                abs(c - c_ref) * x[i] * x[j]
                + abs(c_ref) * (e[i] * x[j] + (x[i] + e[i]) * e[j])
            )
        )
    return total


@pytest.mark.parametrize("solver", ["bddc_gmres", "pmg_gmres"])
def test_a_gradient_through_wave_ports_matches_the_direct_gradient(
    mesh, record, solver
):
    eps = jnp.full(len(mesh.elements("section")), 3.0)

    def gradient(linear_solver):
        # the adjoint tolerance follows the forward's
        options = gfem.SolverOptions(
            linear_solver=linear_solver, tolerance=TOL_GRADIENT
        )

        def f(e):
            s = gfem.solve(_field_model(mesh, e), PROBLEM, options=options).s
            return jnp.sum(jnp.real(s.values[:, 1, 0])) + jnp.sum(
                jnp.imag(s.values[:, 0, 0])
            )

        return lambda: np.asarray(jax.grad(f)(eps))

    want, refs = _solved(record, gradient("direct"))
    got, solves = _solved(record, gradient(solver))
    # forward solves of the two excitations only: each adjoint is a forward
    # column by reciprocity
    assert [s.path for s in solves] == ["inside"] * len(FREQUENCIES)
    assert all(s.B.shape[1] == 2 for s in refs + solves)

    G_half, G = _section_mass(solves[0].space, solves[0].free)
    bound = 0.0
    model = 0.0
    for ref, solve in zip(refs, solves, strict=True):
        assert ref.omega == solve.omega
        bound += _gradient_bound(solve, ref, G_half)
        bound += _gradient_bound(ref, ref, G_half)
        # the model of g the bound rests on, summed over the cells:
        # k0^2 sum Re(a c x_i^T G x_j) is the direct's own gradient's sum
        k0, x = terms.wavenumber(ref.omega, MM), ref.X[ref.free]
        for i, j, a in COTANGENT:
            c = port_network.parallel_scale(ref.F[:, i], ref.B[:, i])
            model += np.real(a * k0**2 * c * (x[:, i] @ G @ x[:, j]))
    assert abs(model - want.sum()) <= 1e-8 * np.abs(want).sum()

    assert np.linalg.norm(got - want) <= bound
    # a real check, which the round-off of the cells' own products (about
    # u |g|) leaves untouched
    assert 1e6 * UNIT * np.linalg.norm(want) <= bound <= 1e-3 * np.linalg.norm(want)
