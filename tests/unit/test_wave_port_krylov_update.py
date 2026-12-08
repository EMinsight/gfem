"""A wave-port sweep on ``bddc_gmres`` or ``pmg_gmres`` solves its excitations only.

The wave ports' modal term ``W = U C Uᵀ`` (two columns of ``U`` per port) goes
inside the Krylov matrix-vector product on one process, with the preconditioner
of ``A``; Woodbury would add the ``A⁻¹ U`` columns to each sample's solve. The
two-port guide is `wave_port_cases.CASE_L` with the modal ports at both ends.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import wave_port_cases as w

import gfem
from gfem._engine import cache, system_operator
from gfem._linalg.krylov_handle import KrylovHandle
from gfem._linalg.krylov_update import KrylovUpdate

#: Below the second mode's cutoff crossing, which warns above 15 GHz.
FREQUENCIES = (14e9, 15e9)
PROBLEM = gfem.Driven(frequency=FREQUENCIES)
#: GMRES relative tolerance of both solvers.
TAU = 1e-8
#: Both paths stop each column at ``|P r| <= tau |P b|``, so a column's error is
#: at most ``kappa tau |x|`` with ``kappa`` the preconditioned operator's
#: condition number, and S (bounded by one, a power-wave ratio) moves by
#: about that. ``kappa`` is read off the iteration counts: GMRES at 1e-8 took
#: 100 to 150 iterations, a rate of 0.88 per iteration, a ``kappa`` of order 10;
#: the measured ``|S_Woodbury - S_direct| / tau`` over tau = 1e-6 to 1e-10 was
#: at most 22 (``pmg_gmres``), the in-operator path's at most 1. The bound
#: ``C_S tau`` leaves five times the worst measured ratio.
C_S = 100.0


@pytest.fixture(scope="module")
def guide(tmp_path_factory):
    path = tmp_path_factory.mktemp("guide") / "l.msh"
    mesh = w.ported_guide(path, w.CASE_L, left_port=True)
    return w.ported_model(mesh, w.CASE_L, w.TWO_PORTS)


class Spy:
    """The columns of each Krylov solve, and the updates built."""

    def __init__(self):
        self.solves: list[tuple[int, tuple[int, ...], bool]] = []
        self.updates = 0


@pytest.fixture
def spy(monkeypatch):
    seen = Spy()
    solve = KrylovHandle.solve_counted
    init = KrylovUpdate.__init__

    def counted_solve(self, B, **kwargs):
        X, its = solve(self, B, **kwargs)
        columns = B.shape[1] if np.ndim(B) > 1 else 1
        seen.solves.append((columns, its, self._update is not None))
        return X, its

    def counted_init(self, *args, **kwargs):
        seen.updates += 1
        return init(self, *args, **kwargs)

    monkeypatch.setattr(KrylovHandle, "solve_counted", counted_solve)
    monkeypatch.setattr(KrylovUpdate, "__init__", counted_init)
    cache.ENTRIES.clear()
    yield seen
    cache.ENTRIES.clear()


def _s(model, solver, **options):
    options = gfem.SolverOptions(linear_solver=solver, tolerance=TAU, **options)
    return np.asarray(gfem.solve(model, PROBLEM, options=options).s.values)


@pytest.mark.parametrize("solver", ["bddc_gmres", "pmg_gmres"])
def test_s_agrees_with_direct_and_with_woodbury(guide, spy, monkeypatch, solver):
    direct = _s(guide, "direct")
    assert spy.updates == 0  # a direct handle keeps Woodbury
    inside = _s(guide, solver)
    inside_solves = list(spy.solves)
    spy.solves.clear()
    cache.ENTRIES.clear()
    monkeypatch.setattr(system_operator, "_in_the_operator", lambda *_: False)
    woodbury = _s(guide, solver)
    woodbury_solves = list(spy.solves)

    assert np.abs(inside - direct).max() <= C_S * TAU
    assert np.abs(woodbury - direct).max() <= C_S * TAU
    assert np.abs(inside - woodbury).max() <= 2 * C_S * TAU

    # one column per excitation (both ports), where Woodbury also solved the
    # two columns of U per wave port
    assert {columns for columns, _, _ in inside_solves} == {2}
    assert all(update for _, _, update in inside_solves)
    assert {columns for columns, _, _ in woodbury_solves} == {2 + 4}
    assert not any(update for _, _, update in woodbury_solves)
    spent_inside = sum(sum(its) for _, its, _ in inside_solves)
    spent_woodbury = sum(sum(its) for _, its, _ in woodbury_solves)
    assert spent_inside < spent_woodbury


def test_an_update_is_built_only_on_a_krylov_base(guide, spy):
    _s(guide, "bddc_gmres")
    assert spy.updates > 0
    spy.updates = 0
    cache.ENTRIES.clear()
    _s(guide, "direct")
    assert spy.updates == 0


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


def _field_model(guide, eps):
    mesh = guide.mesh
    return gfem.Model(
        mesh,
        materials={
            "dielectric": gfem.Material(eps_r=4.0),
            "section": gfem.MaterialField(eps_r=eps),
        },
        boundaries=[gfem.PEC("walls")],
        ports=list(w.TWO_PORTS),
    )


@pytest.mark.parametrize("solver", ["bddc_gmres", "pmg_gmres"])
def test_a_gradient_through_wave_ports_matches_the_direct_gradient(guide, solver):
    mesh = guide.mesh
    n = len(mesh.elements("section"))
    eps = jnp.full(n, 3.0)

    def functional(linear_solver):
        # the adjoint tolerance follows the forward's
        options = gfem.SolverOptions(
            linear_solver=linear_solver, tolerance=TOL_GRADIENT
        )

        def f(e):
            s = gfem.solve(_field_model(guide, e), PROBLEM, options=options).s
            return jnp.sum(jnp.abs(s.values[:, 1, 0]) ** 2) + jnp.sum(
                jnp.real(s.values[:, 0, 0])
            )

        return f

    want = jax.grad(functional("direct"))(eps)
    got = jax.grad(functional(solver))(eps)
    assert float(jnp.linalg.norm(got - want)) <= C_G * TOL_GRADIENT * float(
        jnp.linalg.norm(want)
    )


#: GMRES tolerance of the gradient test's forward and adjoint solves.
TOL_GRADIENT = 1e-10
#: ``|grad - grad_direct| <= C_G tau |grad|`` (2-norm over the cells): the adjoint
#: is one more column of the same operator (``A + W`` equals its transpose), so
#: its error is the forward's, ``kappa tau`` with ``kappa`` of order 10 as for S;
#: the per-cell sensitivities add such errors, and the measured ratio was
#: 3.4 (``bddc_gmres``) and 2.8 (``pmg_gmres``): a bound ten times that.
C_G = 30.0
