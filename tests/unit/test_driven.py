"""gfem.solve on a Driven problem: lumped ports on a parallel-plate line.

The line runs along x between PEC plates at z = 0 and z = h, with PMC side
walls (the default), so its TEM mode is exact: a uniform E_z. Lumped ports
on the end faces see a transmission line of impedance Z0 = eta0 h / (W
sqrt(eps_r)) and the S-parameters have a closed form (ABCD matrices), up to
the discretization's dispersion error.
"""

import cmath
import dataclasses
import logging
import math
import warnings
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as const
import structured_meshes as sm
from petsc_recipe import SOLVER_OPTIONS
from preconditioners import coarse_columns, count_preconditioners
from solver_misses import cannot_converge_at

import gfem
from gfem._engine import driven, driven_sweep, terms, workers
from gfem._engine.cache import ENTRIES
from gfem._engine.driven import DrivenRule
from gfem._engine.solve_request import SolveRequest
from gfem._engine.system_operator import SystemOperator
from gfem._linalg import KRYLOV_KINDS, bddc, krylov_handle, pardiso, prepare
from gfem._linalg import direct as direct_backend
from gfem._linalg.base import PlannedHandle, same_pattern
from gfem._linalg.direct import DirectHandle
from gfem._linalg.krylov_handle import KrylovHandle
from gfem._text import hertz

L, W, H = 10.0, 2.0, 1.0  # mm
EPS = 4.0
F = 5e9
R = 50.0
ETA0 = const.mu_0 * const.c


def _mesh(tmp, cells=(10, 1, 1), **kwargs):
    path = tmp / "line.msh"
    sm.write_msh22(path, sm.strip_line(L, W, H, cells, **kwargs))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _line(mesh):
    """The strip line between PEC plates, a lumped port at each end."""
    return gfem.Model(
        mesh,
        materials={"dielectric": gfem.Material(eps_r=EPS)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return _mesh(tmp_path_factory.mktemp("line"))


@pytest.fixture(scope="module")
def line(mesh):
    return _line(mesh)


@pytest.fixture(scope="module")
def fine_line(tmp_path_factory):
    return _line(_mesh(tmp_path_factory.mktemp("fine_line"), cells=(20, 2, 2)))


def _abcd_line(f, length_m, eps=EPS):
    beta = 2 * math.pi * f / const.c * math.sqrt(eps)
    z0 = ETA0 * H / (W * math.sqrt(eps))
    c, s = math.cos(beta * length_m), math.sin(beta * length_m)
    return np.array([[c, 1j * z0 * s], [1j * s / z0, c]])


def _shunt(y):
    return np.array([[1, 0], [y, 1]], complex)


def _s_from_abcd(m, r=R):
    (a, b), (c, d) = m
    den = a + b / r + c * r + d
    return np.array(
        [
            [(a + b / r - c * r - d) / den, 2 * (a * d - b * c) / den],
            [2 / den, (-a + b / r - c * r + d) / den],
        ]
    )


def _s(model, problem=None, **options):
    problem = problem or gfem.Driven(frequency=F)
    options.setdefault("linear_solver", "direct")
    return gfem.solve(model, problem, options=gfem.SolverOptions(**options))


# --- the problem value -----------------------------------------------------------


def test_driven_normalizes_its_frequencies_and_excitations():
    p = gfem.Driven(frequency=[1e9, 2e9], excite="p1")
    assert p.frequency == (1e9, 2e9)
    assert p.excite == ("p1",)
    assert p.sweep == "uniform"
    assert gfem.Driven(frequency=3e9).frequency == (3e9,)
    assert gfem.Driven(frequency=3e9).excite is None
    assert gfem.Driven(frequency=1e9, excite=["a", "b"]).excite == ("a", "b")


def test_driven_is_frozen_hashable_and_its_frequency_is_a_leaf_only_when_traced():
    p = gfem.Driven(frequency=np.array([1e9, 2e9]))
    assert p == gfem.Driven(frequency=(1e9, 2e9))
    assert hash(p) == hash(gfem.Driven(frequency=[1e9, 2e9]))
    # built from numbers: static, so jax.jit keeps the frequency concrete
    assert jax.tree.leaves(p) == []
    leaves, tree = jax.tree.flatten(p)
    q = jax.tree.unflatten(tree, leaves)
    assert q == p
    assert q.frequency == (1e9, 2e9)
    assert dataclasses.replace(p, excite="p1").frequency == (1e9, 2e9)

    # built from a traced value (the frequency gradient): its one leaf
    def leaves_of(f):
        (leaf,) = jax.tree.leaves(gfem.Driven(f))
        return leaf

    assert jax.jit(leaves_of)(jnp.asarray([1e9, 2e9])).tolist() == [1e9, 2e9]
    with pytest.raises(AttributeError):
        p.sweep = "adaptive"  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"frequency": -1.0}, ValueError, "> 0 Hz"),
        ({"frequency": []}, ValueError, "one frequency"),
        ({"frequency": 1e9, "sweep": "fast"}, ValueError, "'uniform'"),
        ({"frequency": 1e9, "excite": []}, ValueError, "nothing to excite"),
        ({"frequency": 1e9, "excite": ["a", "a"]}, ValueError, "twice"),
        ({"frequency": 1e9, "excite": [1]}, TypeError, "port names"),
    ],
)
def test_driven_rejects_bad_values(kwargs, error, message):
    with pytest.raises(error, match=message):
        gfem.Driven(**kwargs)


# --- network parameters ----------------------------------------------------------


def test_network_parameters_index_by_port_name():
    values = np.arange(12).reshape(3, 2, 2) * (1 + 1j)
    net = gfem.NetworkParameters(
        values=values,
        z_ref=np.full((3, 2), 50.0),
        frequency=(1e9, 2e9, 3e9),
        ports=("a", "b"),
        excited=("a", "b"),
    )
    np.testing.assert_array_equal(net["b", "a"], values[:, 1, 0])
    np.testing.assert_allclose(net.db("a", "b"), 20 * np.log10(np.abs(values[:, 0, 1])))
    np.testing.assert_array_equal(net.frequency, [1e9, 2e9, 3e9])
    leaves = jax.tree_util.tree_flatten_with_path(net)[0]
    assert [jax.tree_util.keystr(p) for p, _ in leaves] == [
        ".values",
        ".z_ref",
        "._frequency",
    ]
    with pytest.raises(KeyError, match="'c'"):
        net["c", "a"]
    with pytest.raises(KeyError, match="not excited"):
        gfem.NetworkParameters(
            values=values[:, :, :1],
            z_ref=np.full((3, 2), 50.0),
            frequency=(1e9, 2e9, 3e9),
            ports=("a", "b"),
            excited=("a",),
        )["a", "b"]


def test_a_network_passed_into_jit_reads_its_frequencies_as_numbers():
    # the frequency is a leaf, so jit traces it; the grid the network was built
    # on stays static, for host readers such as the time responses
    net = gfem.NetworkParameters(
        values=np.ones((2, 1, 1), complex),
        z_ref=np.full((2, 1), 50.0),
        frequency=(1e9, 2e9),
        ports=("a",),
        excited=("a",),
    )
    seen = []

    def inside(n):
        seen.append((n.frequency, n._frequency))
        return n

    out = jax.jit(inside)(net)
    ((labels, leaf),) = seen
    assert labels == (1e9, 2e9)
    assert isinstance(leaf, jax.core.Tracer)
    assert out.frequency == (1e9, 2e9)
    # a grid computed inside jit has no numbers there, and has them after
    traced = jax.jit(lambda f: dataclasses.replace(net, frequency=f).frequency)(
        jnp.array([3e9, 4e9])
    )
    assert traced.tolist() == [3e9, 4e9]


# --- physics on the parallel-plate line ------------------------------------------


def test_two_port_line_matches_the_transmission_line(line):
    result = _s(line)
    assert isinstance(result, gfem.DrivenResult)
    s = np.asarray(result.s.values)
    assert s.shape == (1, 2, 2)
    expected = _s_from_abcd(_abcd_line(F, L * 1e-3))
    np.testing.assert_allclose(s[0], expected, atol=2e-3)
    np.testing.assert_array_equal(result.s.z_ref, [[R, R]])
    assert result.s.ports == result.s.excited == ("p1", "p2")
    np.testing.assert_array_equal(result.frequency, [F])


def test_lossless_line_is_reciprocal_and_conserves_power(line):
    # The port loads also absorb the (tiny) non-TEM part of the discrete field,
    # which the port voltage does not see: S is passive, unitary to ~1e-8.
    s = np.asarray(_s(line, gfem.Driven(frequency=[2e9, 7e9])).s.values)
    for m in s:
        np.testing.assert_allclose(m, m.T, atol=1e-12)
        np.testing.assert_allclose(m.conj().T @ m, np.eye(2), atol=1e-6)
        assert np.linalg.svd(m, compute_uv=False).max() <= 1 + 1e-12


def test_lossy_line_is_passive(mesh):
    lossy = gfem.Model(
        mesh,
        materials={
            "dielectric": gfem.Material(eps_r=EPS, tan_delta=0.02, conductivity=0.01)
        },
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )
    s = np.asarray(_s(lossy).s.values)[0]
    np.testing.assert_allclose(s, s.T, atol=1e-12)
    assert np.linalg.svd(s, compute_uv=False).max() < 1 - 1e-3


def test_per_axis_loss_tangent_acts_along_its_axis(mesh):
    # the TEM field is E_z: only the principal values along z (the second
    # axis here) load the line, as an isotropic material with those values
    # would (up to the discrete field's small E_x / E_y part)
    def model(material):
        return gfem.Model(
            mesh,
            materials={"dielectric": material},
            boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
            ports=[
                gfem.LumpedPort("p1", "port1", "+z"),
                gfem.LumpedPort("p2", "port2", "+z"),
            ],
        )

    per_axis = gfem.Material(
        eps_r=(3.0, EPS, 6.0),
        tan_delta=(0.2, 0.02, 0.1),
        axes=((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    )
    s = np.asarray(_s(model(per_axis)).s.values)
    isotropic = np.asarray(_s(model(gfem.Material(eps_r=EPS, tan_delta=0.02))).s.values)
    np.testing.assert_allclose(s, isotropic, atol=1e-5)


def test_per_axis_conductivity_is_a_loss_tangent_falling_as_one_over_omega(mesh):
    # tan_delta[k] + sigma[k] / (eps0 omega0 eps_r[k]) along each principal
    # axis is the same complex permittivity at omega0, so the two models give
    # the same S there (the conductivity piece is k-linear, the mass piece
    # k-quadratic: at 2 omega0 they differ); tilted axes mix all three into
    # the TEM field's E_z
    def model(material):
        return gfem.Model(
            mesh,
            materials={"dielectric": material},
            boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
            ports=[
                gfem.LumpedPort("p1", "port1", "+z"),
                gfem.LumpedPort("p2", "port2", "+z"),
            ],
        )

    axes = ((1 / 3, 2 / 3, 2 / 3), (2 / 3, 1 / 3, -2 / 3), (2 / 3, -2 / 3, 1 / 3))
    eps, tan, sigma = (3.0, 5.0, 6.0), (0.01, 0.02, 0.03), (0.02, 0.05, 0.03)
    folded = tuple(
        t + s / (const.epsilon_0 * 2 * math.pi * F * e)
        for e, t, s in zip(eps, tan, sigma, strict=True)
    )
    problem = gfem.Driven(frequency=[F, 2 * F])
    conducting = gfem.Material(eps_r=eps, tan_delta=tan, conductivity=sigma, axes=axes)
    s = np.asarray(_s(model(conducting), problem).s.values)
    tangent = gfem.Material(eps_r=eps, tan_delta=folded, axes=axes)
    expected = np.asarray(_s(model(tangent), problem).s.values)
    # measured on MN5: max |dS| 3.5e-14 at f0, 0.022 at 2 f0
    np.testing.assert_allclose(s[0], expected[0], rtol=0, atol=1e-13)
    assert np.abs(s[1] - expected[1]).max() > 1e-3


#: A tilted biaxial crystal with per-axis eps_r, mu_r, tan_delta and conductivity.
CRYSTAL = gfem.Material(
    eps_r=(3.0, 5.0, 6.0),
    mu_r=(1.5, 1.0, 1.2),
    tan_delta=(0.01, 0.02, 0.03),
    conductivity=(0.02, 0.05, 0.03),
    axes=((1 / 3, 2 / 3, 2 / 3), (2 / 3, 1 / 3, -2 / 3), (2 / 3, -2 / 3, 1 / 3)),
)


@pytest.mark.bitwise
def test_a_uniform_field_of_a_crystal_solves_like_the_crystal(mesh):
    # MaterialField.uniform holds the crystal's principal values on its axes:
    # the same tensors in every piece, the first-order absorbing side walls
    # (behind the crystal) included
    def model(material):
        return gfem.Model(
            mesh,
            materials={"dielectric": material},
            boundaries=[gfem.PEC("bottom"), gfem.PEC("top"), gfem.Absorbing("side")],
            ports=[
                gfem.LumpedPort("p1", "port1", "+z"),
                gfem.LumpedPort("p2", "port2", "+z"),
            ],
        )

    problem = gfem.Driven(frequency=[F, 2 * F])
    expected = np.asarray(_s(model(CRYSTAL), problem).s.values)
    field = gfem.MaterialField.uniform("dielectric", CRYSTAL)
    s = np.asarray(_s(model(field), problem).s.values)
    # bit for bit on MN5; 1.3e-15 relative with the lowest supported dependencies
    np.testing.assert_allclose(s, expected, rtol=1e-14, atol=0)


def test_bddc_gmres_matches_direct(line):
    problem = gfem.Driven(frequency=[3e9, 4e9])
    direct = np.asarray(_s(line, problem).s.values)
    rule = DrivenRule(line, problem, gfem.SolverOptions(linear_solver="bddc_gmres"))
    assert rule.linear.kind == "bddc_gmres"
    outputs, entry = rule.forward(line, keep=False)
    assert entry is None
    np.testing.assert_allclose(outputs["s"], direct, atol=1e-6)
    # GMRES at the second frequency starts from the first one's solution
    assert len(outputs["iterations"]) == 2
    assert all(len(its) == 2 for its in outputs["iterations"])


def test_auto_is_direct_while_it_fits(line, monkeypatch, caplog):
    problem = gfem.Driven(frequency=[3e9, 4e9])
    caplog.set_level(logging.INFO, logger="gfem.solver")
    rule = DrivenRule(line, problem, gfem.SolverOptions())
    assert rule.linear.kind == "direct"
    (record,) = [r for r in caplog.records if hasattr(r, "linear_solver")]
    assert record.linear_solver == "direct"
    assert record.estimate <= record.budget
    # a budget below the estimate: the p-multigrid, which fits the memory
    monkeypatch.setattr(driven, "default_retain_memory", lambda: record.estimate - 1)
    rule = DrivenRule(line, problem, gfem.SolverOptions())
    assert rule.linear.kind == "pmg_gmres"
    # and where it does not: GMRES + BDDC
    monkeypatch.setattr(driven, "memory_limit", lambda: 0)
    rule = DrivenRule(line, problem, gfem.SolverOptions())
    assert rule.linear.kind == "bddc_gmres"


@pytest.mark.parametrize("linear_solver", KRYLOV_KINDS)
def test_the_iterative_tolerance_is_the_preconditioned_residual(
    line, monkeypatch, linear_solver
):
    # GMRES stops on |P(b - Ax)| <= tol |P b|; S is accurate to about tol,
    # while |b - Ax| / |b| (1.6e-5 here with BDDC) is not asserted: it is no
    # error measure
    import ngsolve as ngs

    tolerance = 1e-6
    residuals = []
    solve = KrylovHandle._inverse_map

    def spy(self, B, tol, x0=None):
        X, its = solve(self, B, tol, x0)
        matrix, pre = self._matrix, self._preconditioner.mat
        b, x, r, pr, pb = (matrix.CreateColVector() for _ in range(5))
        for j in range(B.shape[1]):
            b.FV().NumPy()[:] = B[:, j]
            x.FV().NumPy()[:] = X[:, j]
            r.data = b - matrix * x
            pr.data = pre * r
            pb.data = pre * b
            residuals.append(ngs.Norm(pr) / ngs.Norm(pb))
        return X, its

    monkeypatch.setattr(KrylovHandle, "_inverse_map", spy)
    problem = gfem.Driven(frequency=1e9)
    s = _s(line, problem, linear_solver=linear_solver, tolerance=tolerance).s.values
    direct = _s(line, problem).s.values
    assert len(residuals) == 2
    assert max(residuals) <= 1.01 * tolerance
    np.testing.assert_allclose(s, direct, rtol=0, atol=10 * tolerance)


@pytest.mark.parametrize("linear_solver", KRYLOV_KINDS)
def test_a_tighter_tolerance_recovers_b_and_power_flow_at_low_frequency(
    line, linear_solver
):
    # at 500 kHz B and the residual-based power flow divide by omega and lose
    # more digits than S at the stop; a tighter tolerance brings both back to
    # the gauged direct solve's (the default's drift is not pinned here)
    problem = gfem.Driven(frequency=5e5, keep_fields=True)

    def read(**options):
        field = _s(line, problem, **options).e_fields[0]
        power = gfem.power_flow(field, lambda c: c[:, 0] < 5e-3, model=line)
        return float(power), np.asarray(field.b().coefficients)

    power, b = read(gauge="auto")
    power_it, b_it = read(linear_solver=linear_solver, tolerance=1e-10)
    assert abs(power_it - power) < 1e-6
    assert np.linalg.norm(b_it - b) <= 1e-5 * np.linalg.norm(b)


def _count_prepares(monkeypatch) -> list[int]:
    """Spy on the driven sweep's `prepare`: one entry per base handle."""
    calls = []

    def spy(*args, **kwargs):
        calls.append(1)
        return prepare(*args, **kwargs)

    monkeypatch.setattr("gfem._linalg.prepare", spy)
    return calls


EXACT = ["direct", pytest.param("petsc", marks=pytest.mark.petsc)]


@pytest.mark.parametrize("linear_solver", EXACT)
@pytest.mark.parametrize("sweep", ["uniform", "adaptive"])
def test_an_exact_sweep_plans_once_per_base_and_matches_fresh_handles(
    line, monkeypatch, sweep, linear_solver
):
    problem = gfem.Driven(frequency=(3e9, 4e9, 5e9, 6e9), sweep=sweep)
    # an earlier solve on `line` left a plan in the pool
    ENTRIES.clear()
    calls = _count_prepares(monkeypatch)
    first = _s(line, problem, linear_solver=linear_solver)
    s = np.asarray(first.s.values)
    solved = 4 if sweep == "uniform" else len(first.sweep.sampled_frequencies)
    # one base: direct meets each frequency for the first time
    assert len(calls) == 1
    calls.clear()
    _s(line, problem, linear_solver=linear_solver)
    # direct: the second time, each frequency but the base's own gets a
    # pooled base; petsc: one base
    assert len(calls) == (solved - 1 if linear_solver == "direct" else 1)
    calls.clear()
    _s(line, problem, linear_solver=linear_solver)
    # the bases came back from the pool: none is planned again
    assert len(calls) == (0 if linear_solver == "direct" else 1)
    # a handle that cannot refactorize is prepared afresh at each frequency
    monkeypatch.delattr(PlannedHandle, "refactorize")
    calls.clear()
    result = _s(line, problem, linear_solver=linear_solver)
    assert len(calls) == solved > 1
    np.testing.assert_allclose(result.s.values, s, rtol=0, atol=1e-12)


@pytest.mark.petsc
def test_petsc_gmres_on_the_first_frequencys_factors_matches_direct(line):
    # the recipe's Krylov example: one MUMPS factorization, at the first
    # frequency, preconditions GMRES at every frequency of a uniform sweep
    from gfem import _petsc

    PETSc = _petsc.require_petsc()
    PETSc.Log.begin()
    factorizations = PETSc.Log.Event("MatCholFctrNum")
    problem = gfem.Driven(frequency=(3e9, 3.5e9, 4e9, 4.5e9))
    direct = np.asarray(_s(line, problem).s.values)
    rule = DrivenRule(
        line, problem, gfem.SolverOptions(**SOLVER_OPTIONS["krylov_reuse"])
    )
    before = factorizations.getPerfInfo()["count"]
    outputs, _ = rule.forward(line, keep=False)
    assert factorizations.getPerfInfo()["count"] - before == 1
    assert all(its for its in outputs["iterations"])  # GMRES ran at each frequency
    np.testing.assert_allclose(outputs["s"], direct, atol=1e-6)  # tolerance 1e-6


def test_a_bddc_sweep_keeps_its_preconditioner_and_matches_fresh_setups(
    line, monkeypatch
):
    problem = gfem.Driven(frequency=(3e9, 3.5e9, 4e9, 4.5e9))
    builds = count_preconditioners(monkeypatch)
    s = np.asarray(_s(line, problem, linear_solver="bddc_gmres").s.values)
    assert len(builds) == 1
    # without refactorization, BDDC is set up afresh at each frequency
    monkeypatch.delattr(KrylovHandle, "refactorize")
    builds.clear()
    fresh = np.asarray(_s(line, problem, linear_solver="bddc_gmres").s.values)
    assert len(builds) == 4
    np.testing.assert_allclose(s, fresh, rtol=0, atol=1e-6)


def test_a_wide_bddc_sweep_rebuilds_its_reused_preconditioner(line, monkeypatch):
    # a preconditioner from 1 GHz costs GMRES 3x its iterations at 15 GHz
    problem = gfem.Driven(frequency=np.linspace(1e9, 29e9, 8))
    direct = np.asarray(_s(line, problem).s.values)
    builds = count_preconditioners(monkeypatch)
    s = np.asarray(_s(line, problem, linear_solver="bddc_gmres").s.values)
    assert 1 < len(builds) < 8
    # GMRES stops at 1e-6 of |P b|; a reused P measures the residual less well
    np.testing.assert_allclose(s, direct, rtol=0, atol=1e-5)


def test_a_reused_bddc_preconditioner_solves_as_accurately_as_fresh_setups(
    line, monkeypatch
):
    # GMRES stops at the tolerance of |P b|; a P set up at another frequency
    # measures the error less well, so a reused solve must stop tighter
    problem = gfem.Driven(frequency=np.linspace(1e9, 29e9, 8))
    direct = np.asarray(_s(line, problem).s.values)
    builds = count_preconditioners(monkeypatch)
    reused = np.asarray(_s(line, problem, linear_solver="bddc_gmres").s.values)
    assert len(builds) < 8
    monkeypatch.delattr(KrylovHandle, "refactorize")
    fresh = np.asarray(_s(line, problem, linear_solver="bddc_gmres").s.values)
    error = np.abs(reused - direct).max(axis=(1, 2))
    error_fresh = np.abs(fresh - direct).max(axis=(1, 2))
    assert error.max() <= 2 * error_fresh.max(), (error, error_fresh)


def test_a_reused_solve_at_its_cap_rebuilds_and_converges(line, monkeypatch):
    # under an octave a step on this short line never caps, so the rule that
    # sets up before an octave step is off here to reach the cap
    monkeypatch.setattr(krylov_handle, "OCTAVE", math.inf)
    # 1.5 GHz sets the reference; 30 GHz would take ~90 iterations per port
    problem = gfem.Driven(frequency=(1e9, 1.5e9, 30e9))
    direct = np.asarray(_s(line, problem).s.values)
    builds = count_preconditioners(monkeypatch)
    s = np.asarray(_s(line, problem, linear_solver="bddc_gmres").s.values)
    # set up at 1 GHz, and again inside the 30 GHz solve (no later refactorization)
    assert len(builds) == 2
    np.testing.assert_allclose(s, direct, rtol=0, atol=1e-5)


def test_a_bddc_sweep_rebuilds_at_the_same_iterations_every_run(line, monkeypatch):
    monkeypatch.setattr(krylov_handle, "OCTAVE", math.inf)  # reach the cap
    # the rebuild rule counts iterations, never times: runs repeat exactly
    # (each from no kept state: the second would start from the first's
    # solution)
    problem = gfem.Driven(frequency=(1e9, 1.5e9, 12e9, 13e9, 20e9, 30e9))
    rule = DrivenRule(line, problem, gfem.SolverOptions(linear_solver="bddc_gmres"))
    gfem.release_memory()
    first, _ = rule.forward(line, keep=False)
    gfem.release_memory()
    second, _ = rule.forward(line, keep=False)
    assert first["iterations"] == second["iterations"]
    assert max(map(max, first["iterations"])) > 45  # a capped solve, set up again


#: The Krylov linear solvers a sweep can miss on, as SolverOptions keywords
KRYLOV = [
    pytest.param({"linear_solver": "bddc_gmres"}, id="bddc_gmres"),
    pytest.param(SOLVER_OPTIONS["krylov_reuse"], id="petsc", marks=pytest.mark.petsc),
]


def _count_setups(monkeypatch, options):
    """Count preconditioner setups: BDDC builds, or PETSc factorizations.

    PETSc's are read off the preconditioner's factor matrix around each
    ``KSPSetUp`` of a handle: a set-up that factors gives new factors (PETSc
    raises their object state), one that reuses the preconditioner leaves
    them. PETSc's ``PCSetUp`` log event is not used: what it counts depends
    on the tests that ran before.
    """
    if options["linear_solver"] == "bddc_gmres":
        builds = count_preconditioners(monkeypatch)
        return lambda: len(builds)
    from gfem._linalg.petsc import PetscHandle

    def factors(handle):
        factor = handle._ksp.getPC().getFactorMatrix()
        return factor.handle, factor.stateGet()

    setups = []
    set_up_now = PetscHandle._set_up_now

    def counted(self):
        # the factors are not asked for before the handle's first set-up:
        # asking would create them
        before = factors(self) if getattr(self, "_was_set_up", False) else None
        set_up_now(self)
        self._was_set_up = True
        if factors(self) != before:
            setups.append(1)

    monkeypatch.setattr(PetscHandle, "_set_up_now", counted)
    return lambda: len(setups)


@pytest.mark.parametrize("options", KRYLOV)
def test_a_uniform_sweep_that_does_not_converge_keeps_the_frequencies_it_solved(
    line, monkeypatch, options
):
    f = (2e9, 3e9, 4e9, 5e9, 6e9)
    problem = gfem.Driven(frequency=f, keep_fields=[f[0], f[3]])
    clean = _s(line, problem, **options)
    setups = _count_setups(monkeypatch, options)
    cannot_converge_at(monkeypatch, (f[2],))
    with pytest.raises(gfem.LinearSolverConvergenceError) as caught:
        _s(line, problem, **options)
    err = caught.value
    assert err.frequency == f[2]
    assert err.unsolved == f[2:]
    assert "4e+09 Hz" in str(err)
    assert "linear_solver='direct'" in str(err)
    # set up at 2 GHz, and again at 4 GHz before the fresh solve misses
    assert setups() == 2
    result = err.result
    assert result.s.frequency == f[:2]
    assert result.sweep.solved == (True, True)
    np.testing.assert_allclose(
        result.s.values, np.asarray(clean.s.values)[:2], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(result.s.z_ref, np.asarray(clean.s.z_ref)[:2])
    assert result.kept == ((f[0], "p1"), (f[0], "p2"))
    for port in ("p1", "p2"):
        np.testing.assert_allclose(
            result.e_field(f[0], port).coefficients,
            clean.e_field(f[0], port).coefficients,
            rtol=0,
            atol=1e-12,
        )


@pytest.mark.parametrize("options", KRYLOV)
def test_a_sweep_that_cannot_converge_at_its_first_frequency_has_no_partial_result(
    line, monkeypatch, options
):
    f = (2e9, 3e9, 4e9)
    cannot_converge_at(monkeypatch, (f[0],))
    gfem.release_memory()  # a cold first solve: no previous design's solution
    with pytest.raises(gfem.LinearSolverConvergenceError) as caught:
        _s(line, gfem.Driven(frequency=f), **options)
    assert caught.value.result is None
    assert caught.value.unsolved == f
    assert caught.value.frequency == f[0]


@pytest.mark.parametrize("keeps", [True, False])
def test_an_error_holds_a_missed_sweeps_outputs_only_until_they_are_read(
    line, monkeypatch, keeps
):
    # the JAX path never asks for them: nothing outlives the error there
    f = (2e9, 3e9, 4e9)
    rule = DrivenRule(
        line, gfem.Driven(frequency=f), gfem.SolverOptions(linear_solver="bddc_gmres")
    )
    cannot_converge_at(monkeypatch, (f[1],))
    with pytest.raises(gfem.LinearSolverConvergenceError) as caught:
        rule.forward(line, keep=False, request=SolveRequest(keeps_partial=keeps))
    partial = rule.partial_result(caught.value, line)
    if keeps:
        assert partial is not None
        assert partial.s.frequency == f[:1]
    else:
        assert partial is None
    assert rule.partial_result(caught.value, line) is None  # read once


def _bddc_forward(model, problem):
    options = gfem.SolverOptions(linear_solver="bddc_gmres")
    outputs, _ = DrivenRule(model, problem, options).forward(model, keep=False)
    return outputs


def test_a_bddc_sweep_sets_up_before_a_step_an_octave_away(line, monkeypatch):
    # 2.5x the setup's frequency: set up before the solve, so the step costs
    # what a fresh solve there does, not a capped stale one plus a setup
    problem = gfem.Driven(frequency=(1e9, 2.5e9))
    builds = count_preconditioners(monkeypatch)
    gfem.release_memory()
    out = _bddc_forward(line, problem)
    assert len(builds) == 2
    monkeypatch.undo()
    gfem.release_memory()
    cold = max(_bddc_forward(line, gfem.Driven(frequency=2.5e9))["iterations"][0])
    assert max(out["iterations"][1]) <= cold + bddc._slack(2)


def test_a_three_frequency_sweep_within_one_percent_sets_up_once(line, monkeypatch):
    problem = gfem.Driven(frequency=(10e9, 10.05e9, 10.1e9))
    builds = count_preconditioners(monkeypatch)
    _bddc_forward(line, problem)
    assert len(builds) == 1


@pytest.mark.parametrize("model", ["line", "fine_line"])
def test_a_bddc_sweep_caps_the_first_warm_solve_after_a_large_jump(
    model, request, monkeypatch
):
    # BDDC set up at 1 GHz and reused at 60 GHz would need more than MAXITER
    # GMRES iterations on the fine line: 60 GHz stops at n_ref + 2 delta, sets
    # BDDC up, and goes on from the partial iterate
    model = request.getfixturevalue(model)
    monkeypatch.setattr(krylov_handle, "OCTAVE", math.inf)  # an octave sets up first
    problem = gfem.Driven(frequency=(1e9, 60e9))
    direct = np.asarray(_s(model, problem).s.values)
    builds = count_preconditioners(monkeypatch)
    gfem.release_memory()  # cold solves: no previous design's solution
    out = _bddc_forward(model, problem)
    np.testing.assert_allclose(out["s"], direct, rtol=0, atol=1e-5)
    assert len(builds) == 2
    monkeypatch.undo()
    slack = bddc._slack(2)
    gfem.release_memory()
    cold = max(_bddc_forward(model, gfem.Driven(frequency=60e9))["iterations"][0])
    # the capped stale part, then a fresh solve from the partial iterate, which
    # may take a few more than a cold one
    bound = max(out["iterations"][0]) + 2 * slack + cold + slack
    assert max(out["iterations"][1]) <= bound


def test_a_bddc_adaptive_sweep_sets_bddc_up_at_every_sample(fine_line, monkeypatch):
    # adaptive samples lie far apart (1 GHz, then 60 GHz): a reused
    # preconditioner would mostly hit its cap, so each sample sets BDDC up
    problem = gfem.Driven(frequency=np.linspace(1e9, 60e9, 60), sweep="adaptive")
    direct = np.asarray(_s(fine_line, problem).s.values)
    builds = count_preconditioners(monkeypatch)
    out = _bddc_forward(fine_line, problem)
    np.testing.assert_allclose(out["s"], direct, rtol=0, atol=1e-4)
    assert len(builds) == len(out["iterations"]) > 1


@pytest.mark.parametrize(("frequency", "expected"), [((3e9, 3.5e9, 4e9), 6), (F, 2)])
def test_a_uniform_bddc_sweep_sets_its_coarse_problem_up_for_every_frequency(
    line, monkeypatch, frequency, expected
):
    # the reused preconditioner serves 2 ports at each frequency
    columns = coarse_columns(monkeypatch)
    _s(line, gfem.Driven(frequency=frequency), linear_solver="bddc_gmres")
    assert columns == [expected]


def test_an_adaptive_bddc_sweep_sets_its_coarse_problem_up_for_one_sample(
    line, monkeypatch
):
    # each sample sets BDDC up afresh for its own 2 ports
    problem = gfem.Driven(frequency=np.linspace(1e9, 20e9, 20), sweep="adaptive")
    columns = coarse_columns(monkeypatch)
    out = _bddc_forward(line, problem)
    assert columns == [2] * len(out["iterations"])
    assert len(columns) > 1


def test_a_bddc_adjoint_solves_on_the_forwards_preconditioner(line, monkeypatch):
    # both ports excited over 2 frequencies; the kept fields' cotangents take
    # one adjoint solve per frequency, cold on the preconditioner the forward
    # sweep set up: it runs there from zero and sets nothing up
    frequency = (3e9, 3.5e9)
    problem = gfem.Driven(frequency=frequency, keep_fields=True)
    options = gfem.SolverOptions(linear_solver="bddc_gmres")

    def objective(eps):
        model = line.with_material("dielectric", gfem.MaterialField(eps_r=eps))
        result = gfem.solve(model, problem, options=options)
        return sum(
            jnp.sum(jnp.abs(result.e_field(f, excite=p).coefficients) ** 2)
            for f in frequency
            for p in ("p1", "p2")
        )

    eps = jnp.full(len(line.mesh.tetrahedra), EPS)
    columns = coarse_columns(monkeypatch)
    jax.grad(objective)(eps)
    assert columns == [4]  # the forward sweep's setup only


TWO_FREQUENCIES = gfem.Driven(frequency=(3e9, 3.5e9))


def test_a_direct_sweep_reports_no_iterations_and_no_reuse(line):
    sweep = _s(line, TWO_FREQUENCIES).sweep
    assert sweep.iterations == ((), ())
    assert sweep.preconditioner_reused == (False, False)


def test_a_bddc_sweep_reports_its_iterations_and_its_reused_preconditioner(line):
    # BDDC set up at the first frequency serves the second
    rule = DrivenRule(
        line, TWO_FREQUENCIES, gfem.SolverOptions(linear_solver="bddc_gmres")
    )
    outputs, _ = rule.forward(line, keep=False)
    sweep = rule.result(outputs, line).sweep
    assert sweep.preconditioner_reused == (False, True)
    assert sweep.iterations == tuple(tuple(its) for its in outputs["iterations"])
    assert [len(its) for its in sweep.iterations] == [2, 2]  # per excited port
    assert all(n > 0 for its in sweep.iterations for n in its)


# --- the BDDC design initial guess --------------------------------------------------


@pytest.fixture
def guesses(caplog):
    """The ``guess`` of each forward ``gfem.solver`` record, from no kept state."""
    gfem.release_memory()
    caplog.set_level(logging.INFO, logger="gfem.solver")

    def read():
        # the solve steps: not the gauge's records
        logged = [r for r in caplog.records if hasattr(r, "direction")]
        caplog.clear()
        return [r.guess for r in logged if r.direction == "forward"]  # ty: ignore[unresolved-attribute]

    yield read
    gfem.release_memory()


def _design(line, eps):
    return line.with_material("dielectric", gfem.Material(eps_r=eps))


def test_a_bddc_design_starts_from_the_previous_designs_solution(line, guesses):
    first = _s(_design(line, EPS), TWO_FREQUENCIES, linear_solver="bddc_gmres")
    assert guesses() == [None, None]
    second = _s(_design(line, 1.02 * EPS), TWO_FREQUENCIES, linear_solver="bddc_gmres")
    assert guesses() == ["previous design", None]
    assert max(second.sweep.iterations[0]) < max(first.sweep.iterations[0])
    direct = _s(_design(line, 1.02 * EPS), TWO_FREQUENCIES).s.values
    np.testing.assert_allclose(second.s.values, direct, rtol=0, atol=1e-5)


def test_a_bddc_design_from_an_exact_guess_keeps_its_preconditioner_over_the_sweep(
    line, guesses, monkeypatch
):
    # the same design again: its first solve starts at the solution and takes
    # an iteration or so; the cold n_ref it carries, not that count, sets the
    # later frequencies' cap, so BDDC is still set up once
    problem = gfem.Driven(frequency=(3e9, 3.5e9, 4e9, 4.5e9))
    _s(_design(line, EPS), problem, linear_solver="bddc_gmres")
    guesses()
    builds = count_preconditioners(monkeypatch)
    again = _s(_design(line, EPS), problem, linear_solver="bddc_gmres")
    assert guesses()[0] == "previous design"
    assert max(again.sweep.iterations[0]) <= 2
    assert len(builds) == 1


@pytest.mark.parametrize("change", ["excitations", "free DOFs", "retain_memory=0"])
def test_a_bddc_design_starts_from_zero_where_the_guess_does_not_fit(
    line, guesses, change
):
    problem, options = TWO_FREQUENCIES, {"linear_solver": "bddc_gmres"}
    model = _design(line, 1.02 * EPS)
    if change == "excitations":
        problem = dataclasses.replace(problem, excite=("p1",))
    elif change == "free DOFs":
        model = model.replace(boundaries=[*model.boundaries, gfem.PEC("side")])
    else:
        options["retain_memory"] = 0
    first_options = {"retain_memory": 0} if change == "retain_memory=0" else {}
    _s(_design(line, EPS), TWO_FREQUENCIES, linear_solver="bddc_gmres", **first_options)
    guesses()
    _s(model, problem, **options)
    assert guesses() == [None, None]


@pytest.mark.parametrize("transform", ["grad", "jit"])
def test_a_transformed_sweep_reports_no_iterations_and_no_reuse(line, transform):
    sweeps = []

    def objective(eps):
        model = line.with_material("dielectric", gfem.MaterialField(eps_r=eps))
        result = _s(model, TWO_FREQUENCIES, linear_solver="bddc_gmres")
        sweeps.append(result.sweep)
        return jnp.sum(jnp.abs(result.s.values) ** 2)

    eps = jnp.full(len(line.mesh.tetrahedra), EPS)
    (jax.grad if transform == "grad" else jax.jit)(objective)(eps)
    assert sweeps
    for sweep in sweeps:
        assert sweep.iterations is None
        assert sweep.preconditioner_reused is None


def test_excite_selects_the_columns_of_s(line):
    full = np.asarray(_s(line).s.values)
    one = _s(line, gfem.Driven(frequency=F, excite="p2")).s
    assert one.excited == ("p2",)
    assert np.asarray(one.values).shape == (1, 2, 1)
    np.testing.assert_allclose(one.values, full[:, :, 1:], atol=1e-12)


def test_a_multi_element_port_drives_its_elements_in_parallel(tmp_path, line):
    split = gfem.Model(
        _mesh(tmp_path, split_ports=True),
        materials={"dielectric": gfem.Material(eps_r=EPS)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", ("port1a", "port1b"), ("+z", "+z")),
            gfem.LumpedPort("p2", ("port2a", "port2b"), ("-z", "-z")),
        ],
    )
    s = np.asarray(_s(split).s.values)
    ref = np.asarray(_s(line).s.values)
    # port 2 is driven the other way round: its waves change sign
    flip = np.diag([1, -1])
    np.testing.assert_allclose(s[0], flip @ ref[0] @ flip, atol=1e-10)


def test_reactive_terminations_load_the_line_in_parallel(mesh):
    lh, cf = 2e-9, 0.3e-12
    model = gfem.Model(
        mesh,
        materials={"dielectric": gfem.Material(eps_r=EPS)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z", resistance=R, inductance=lh),
            gfem.LumpedPort("p2", "port2", "+z", resistance=R, capacitance=cf),
        ],
    )
    s = np.asarray(_s(model).s.values)[0]
    w = 2 * math.pi * F
    abcd = _shunt(1 / (1j * w * lh)) @ _abcd_line(F, L * 1e-3) @ _shunt(1j * w * cf)
    np.testing.assert_allclose(s, _s_from_abcd(abcd), atol=2e-3)


def test_first_order_absorbing_boundary_matches_the_tem_wave(mesh):
    model = gfem.Model(
        mesh,
        materials={"dielectric": gfem.Material(eps_r=EPS)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top"), gfem.Absorbing("port2")],
        ports=[gfem.LumpedPort("p1", "port1", "+z", impedance=R)],
    )
    s = np.asarray(_s(model, gfem.Driven(frequency=[2e9, 6e9])).s.values)
    z0 = ETA0 * H / (W * math.sqrt(EPS))
    np.testing.assert_allclose(s[:, 0, 0], (z0 - R) / (z0 + R), atol=1e-5)


def test_good_conductor_plates_approach_pec_and_lose_power(mesh, line):
    def plates(sigma):
        return gfem.Model(
            mesh,
            materials={"dielectric": gfem.Material(eps_r=EPS)},
            boundaries=[
                gfem.Conductor("bottom", sigma, 1e-6),
                gfem.Conductor("top", sigma, 1e-6),
            ],
            ports=line.ports,
        )

    pec = np.asarray(_s(line).s.values)[0]
    copper = np.asarray(_s(plates(5.8e7)).s.values)[0]
    poor = np.asarray(_s(plates(1e5)).s.values)[0]
    np.testing.assert_allclose(copper, copper.T, atol=1e-12)
    assert abs(copper[1, 0] - pec[1, 0]) < 0.05
    assert np.linalg.svd(copper, compute_uv=False).max() < 1
    assert abs(poor[1, 0]) < abs(copper[1, 0])


def test_conductor_surface_impedance_and_exterior_thickness():
    sigma, t, f = 5.8e7, 1e-6, 10e9
    w = 2 * math.pi * f
    delta = math.sqrt(2 / (const.mu_0 * sigma * w))
    thick = terms.surface_impedance(sigma, None, w)
    assert thick == pytest.approx((1 + 1j) / (sigma * delta), rel=1e-14)
    # a film much thinner than the skin depth: each face carries half the
    # current, 2 / (sigma t) per face
    film = terms.surface_impedance(sigma, delta / 1000, w)
    assert film.real == pytest.approx(2 / (sigma * delta / 1000), rel=1e-5)
    # a film much thicker than the skin depth is the thick conductor
    assert terms.surface_impedance(sigma, 50 * delta, w) == pytest.approx(thick)
    assert terms.surface_impedance(sigma, t, w) != pytest.approx(thick)


def test_frequency_terms_are_affine_pieces():
    piece = terms.Piece("mass", lambda w: -(w**2), lambda u, v: u * v)
    assert piece.theta(2.0) == -4.0
    with pytest.raises(ValueError, match="not affine"):
        terms.Piece("bad", lambda w: np.ones(3) * w, lambda u, v: u * v)


def test_operator_pieces_sum_to_the_driven_operator(line):
    rule = DrivenRule(line, gfem.Driven(frequency=F), gfem.SolverOptions())
    op = rule.operator(line)
    names = [p.name for p in op.pieces]
    assert names[:2] == ["curl_curl", "mass"]
    assert "port p1 R" in names
    assert all(callable(p.theta) for p in op.pieces)


def _every_piece_kind(tmp):
    """A line with a piece of every kind: volume, boundary, sheet and port terms.

    A conductive region, a first- and second-order absorbing side, a one-sided
    conductor plate, an interior impedance sheet with a fill, a lumped R/L/C
    port and a wave port (its Robin piece).
    """
    eps = 1e-9 * L

    def volume(c):
        return "left" if c[0] < L / 2 else "right"

    def surface(c):
        for x, name in ((0.0, "port1"), (L, "port2"), (L / 2, "sheet")):
            if abs(c[0] - x) < eps:
                return name
        if abs(c[2]) < eps:
            return "bottom"
        if abs(c[2] - H) < eps:
            return "top"
        return "side"

    edges = (np.linspace(0, L, 11), np.linspace(0, W, 3), np.linspace(0, H, 2))
    path = sm.write_msh22(tmp / "sheet.msh", sm.structured(edges, volume, surface))
    mesh = gfem.Mesh.from_gmsh(path, length_unit="mm")
    fill = gfem.SheetField(np.linspace(0.2, 1.0, len(mesh.elements("sheet"))))
    rlc = {"resistance": R, "inductance": 1e-9, "capacitance": 1e-13}
    return gfem.Model(
        mesh,
        materials={
            "left": gfem.Material(eps_r=EPS),
            "right": gfem.Material(eps_r=2.0, conductivity=1.0),
        },
        boundaries=[
            gfem.PEC("top"),
            gfem.Conductor("bottom", 1e3, 5e-6),
            gfem.Absorbing("side", order=2),
            gfem.Impedance("sheet", **rlc, fill=fill),
        ],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z", **rlc),
            gfem.WavePort("p2", "port2"),
        ],
    )


def test_a_direct_handle_sums_the_pieces_into_the_assembled_operator(tmp_path):
    model = _every_piece_kind(tmp_path)
    # above the wave port's cutoff (about 22 GHz): at 4 GHz its first mode
    # is evanescent, beta = 0.11 - 0.80j 1/mm
    frequencies = (40e9, 50e9)
    # the ungauged piece sum: on the driven space, as the assembled operator
    options = gfem.SolverOptions(linear_solver="direct", gauge="none")
    rule = DrivenRule(model, gfem.Driven(frequencies), options)
    system, _ = rule.system(model)
    names = {p.name for p in system.operator.pieces}
    assert {
        "conductivity",
        "absorbing",
        "absorbing order 2",
        "conductor bottom (one-sided)",
        "impedance sheet C",
        "port p1 L",
        "waveport p2",
    } <= names
    handle = None
    for f in frequencies:
        omega = 2 * math.pi * f
        operator = system.operator_at(omega)
        if handle is None:
            handle = DirectHandle.from_operator(operator, "complex_symmetric")
        else:
            handle.refactorize(operator)
        with pytest.raises(Exception, match="assemble"):  # the form is not assembled
            _ = operator.form.mat
        form = system.operator.form(omega)
        form.Assemble()
        assert same_pattern(handle._matrix, form.mat)
        summed = handle._matrix.AsVector().FV().NumPy()
        assembled = form.mat.AsVector().FV().NumPy()
        assert np.abs(summed - assembled).max() <= 1e-14 * np.abs(assembled).max()


def test_pieces_restricted_to_a_partition_of_the_mesh_sum_to_the_whole(tmp_path):
    # every tetrahedron and triangle in one of three parts, at random
    model = _every_piece_kind(tmp_path)
    rng = np.random.default_rng(0)
    tets = rng.integers(0, 3, len(model.mesh.tetrahedra))
    tris = rng.integers(0, 3, len(model.mesh.triangles))
    whole = driven.driven_operator(model, 2)
    parts = [
        driven.driven_operator(model, 2, elements=tets == j, faces=tris == j)
        for j in range(3)
    ]
    x = rng.standard_normal((whole.space.ndof, 2)) @ np.array([1.0, 1j])
    names = [p.name for p in whole.pieces]
    assert {"conductivity", "absorbing order 2", "impedance sheet C"} <= set(names)
    assert {"conductor bottom (one-sided)", "port p1 R"} <= set(names)
    for k, name in enumerate(names):
        expected = whole.apply(k, x)
        pieces = [part.apply(k, x) for part in parts]
        assert all(np.abs(y).max() > 0 for y in pieces), name
        error = np.abs(sum(pieces) - expected).max()
        assert error <= 1e-12 * np.abs(expected).max(), name


def test_a_piece_restriction_is_one_boolean_per_element(line):
    n = len(line.mesh.tetrahedra)
    with pytest.raises(ValueError, match="one boolean per tetrahedron"):
        driven.driven_operator(line, 1, elements=np.ones(n - 1, bool))
    with pytest.raises(ValueError, match="one boolean per triangle"):
        driven.driven_operator(line, 1, faces=np.arange(len(line.mesh.triangles)))


@pytest.mark.parametrize(
    "linear_solver", ["direct", pytest.param("petsc", marks=pytest.mark.petsc)]
)
@pytest.mark.parametrize("sweep", ["uniform", "adaptive"])
def test_a_direct_sweep_by_piece_sums_matches_assembled_operators(
    line, monkeypatch, sweep, linear_solver
):
    problem = gfem.Driven(frequency=(3e9, 4e9, 5e9, 6e9), sweep=sweep)
    # the ungauged piece sum: the assembled form is on the driven space
    options = {"linear_solver": linear_solver, "gauge": "none"}
    summed = np.asarray(_s(line, problem, **options).s.values)
    operator_at = SystemOperator.operator_at

    def assembled(system, omega):  # the operator without its piece sum
        return dataclasses.replace(operator_at(system, omega), piece_sum=None)

    monkeypatch.setattr(SystemOperator, "operator_at", assembled)
    s = np.asarray(_s(line, problem, **options).s.values)
    np.testing.assert_allclose(summed, s, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "kind", ["direct", "bddc_gmres", pytest.param("petsc", marks=pytest.mark.petsc)]
)
@pytest.mark.parametrize("keep", [True, False])
def test_a_forward_holds_its_assembled_pieces_with_its_handles(
    line, monkeypatch, kind, keep
):
    options = gfem.SolverOptions(linear_solver=kind)
    rule = DrivenRule(line, gfem.Driven(frequency=(4e9, 5e9)), options)
    built = []
    make_system = rule.system

    def spy(model, **kwargs):
        built.append(make_system(model, **kwargs))
        return built[-1]

    monkeypatch.setattr(rule, "system", spy)
    _, entry = rule.forward(line, keep=keep)
    ((system, ports),) = built
    vectors = {
        id(t.vectors): t.vectors.nbytes for t in (*ports.excitation, *ports.outputs)
    }
    assert ports.shared() == vectors
    form = system.operator.form(1.0)
    form.Assemble()
    if keep:
        # the discretization keeps the port network: the entry does not count it
        assert entry.handle.nbytes == system.nbytes
    if not (kind in ("direct", "petsc") and keep):
        # BDDC assembles forms; a forward that keeps nothing drops its pieces
        # (no wave port on the line: no W vectors); a kept BDDC forward holds
        # its base for the backward
        held = system._adjoint_sweep._base.nbytes if keep else 0
        assert system.nbytes == held
        return
    # at least the values of the curl-curl and mass pieces, its own or kept
    # parts it shares with the discretization's store (counted at the cache)
    values = form.mat.AsVector().FV().NumPy().nbytes
    assert system.nbytes + sum(system.shared().values()) >= 2 * values
    entry.free()
    assert system.nbytes == 0


def test_a_kept_forward_is_freed_once_and_then_holds_nothing():
    freed = []
    system = SimpleNamespace(
        nbytes=10,
        free=lambda **_: freed.append(True),
        operator=SimpleNamespace(built=object()),  # on no cached discretization
        surfaces=[],
        shared=lambda: {1: 7},
    )
    kept = driven._Kept(system, SimpleNamespace(nbytes=5, shared=lambda: {2: 5}))
    # the port network is shared: the cache counts it
    assert kept.nbytes == 10
    assert kept.shared() == {1: 7, 2: 5}
    kept.free()
    kept.free()
    assert freed == [True]
    assert kept.nbytes == 0
    assert kept.shared() == {}


# --- what the driven problem refuses ---------------------------------------------


def _with(line, **changes):
    return line.replace(**changes)


@pytest.mark.parametrize(
    ("change", "problem", "error", "message"),
    [
        ({}, gfem.Driven(frequency=F, excite="p3"), ValueError, "'p3'"),
        ({"ports": []}, None, ValueError, "no ports"),
        (
            {"ports": [gfem.LumpedPort("p1", "port1", "+z", capacitance=1e-12)]},
            None,
            ValueError,
            "resistance",
        ),
        (
            {"ports": [gfem.LumpedPort("p1", "port1", "+x")]},
            None,
            gfem.PortGeometryError,
            "tangent",
        ),
    ],
)
def test_unsupported_or_inconsistent_driven_inputs_raise(
    line, change, problem, error, message
):
    model = _with(line, **change)
    with pytest.raises(error, match=message):
        _s(model, problem)


def test_result_repr_and_db(line):
    result = _s(line)
    assert "p1" in repr(result)
    assert "GHz" in repr(result)
    s21 = complex(np.asarray(result.s["p2", "p1"])[0])
    assert float(result.s.db("p2", "p1")[0]) == pytest.approx(20 * math.log10(abs(s21)))
    assert cmath.isfinite(s21)


# --- kept fields -----------------------------------------------------------------


def test_keep_fields_is_off_by_default_and_normalized():
    assert gfem.Driven(frequency=F).keep_fields is False
    assert gfem.Driven(frequency=F, keep_fields=True).keep_fields is True
    p = gfem.Driven(frequency=[1e9, 2e9, 3e9], keep_fields=[3e9, 1e9 * (1 + 1e-14)])
    assert p.keep_fields == (1e9, 3e9)
    assert gfem.Driven(frequency=[1e9, 2e9], keep_fields=2e9).keep_fields == (2e9,)
    with pytest.raises(ValueError, match=r"4e\+09.*not one of"):
        gfem.Driven(frequency=[1e9, 2e9], keep_fields=[4e9])
    with pytest.raises(TypeError, match="keep_fields"):
        gfem.Driven(frequency=1e9, keep_fields="all")


def test_fields_are_not_kept_by_default(line):
    result = _s(line)
    assert result.e_fields == ()
    with pytest.raises(ValueError, match="keep_fields"):
        result.e_field(F, excite="p1")


def _poynting_power(field):
    """Time-averaged power along +x, (1/2) Re ∫ E x H* . x dV / length, W."""
    import ngsolve as ngs

    from gfem._engine.fields import LENGTH_POWER, fe_space

    b = field.b()
    excluded = field._excluded
    parts = {}
    for f in (field, b):
        built, fes, region = fe_space(f.mesh, f.support, excluded, f.space, f.order)
        factor = built.scale ** LENGTH_POWER[f.space]
        for part, values in (("re", f.coefficients.real), ("im", f.coefficients.imag)):
            gf = ngs.GridFunction(fes)
            gf.vec.FV().NumPy()[:] = np.asarray(values) * factor
            parts[f.quantity, part] = gf
    e_re, e_im, b_re, b_im = (parts[q, p] for q in ("E", "B") for p in ("re", "im"))
    flux = ngs.Cross(e_re, b_re) + ngs.Cross(e_im, b_im)
    volume = ngs.Integrate(flux[0], built.mesh, definedon=region, order=8)
    volume *= built.scale**3  # SI volume
    return 0.5 * volume / const.mu_0 / (L * 1e-3)


def test_kept_field_is_the_peak_phasor_for_one_watt_incident(line):
    result = _s(line, gfem.Driven(frequency=F, keep_fields=True))
    e = result.e_field(F, excite="p1")
    assert isinstance(e, gfem.Field)
    assert (e.quantity, e.unit, e.space, e.order) == ("E", "V/m", "hcurl", 2)
    assert e.support == ("dielectric",)
    assert e.is_complex
    assert float(e.omega) == pytest.approx(2 * math.pi * F)
    s = np.asarray(result.s.values)[0]
    # the lossless line carries 1 - |S11|^2 of the 1 W incident to the far
    # port, where its load absorbs |S21|^2
    power = _poynting_power(e)
    assert power == pytest.approx(1 - abs(s[0, 0]) ** 2, rel=1e-6)
    assert power == pytest.approx(abs(s[1, 0]) ** 2, rel=1e-6)
    # fed from port 2, the power flows the other way
    assert _poynting_power(result.e_field(F, excite="p2")) == pytest.approx(-power)


def test_kept_field_on_a_matched_line_carries_one_watt(mesh):
    z0 = ETA0 * H / (W * math.sqrt(EPS))
    matched = gfem.Model(
        mesh,
        materials={"dielectric": gfem.Material(eps_r=EPS)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z", resistance=z0),
            gfem.LumpedPort("p2", "port2", "+z", resistance=z0),
        ],
    )
    result = _s(matched, gfem.Driven(frequency=F, excite="p1", keep_fields=True))
    e = result.e_field(F)  # the only excited port
    assert _poynting_power(e) == pytest.approx(1.0, rel=1e-4)
    # peak voltage of a 1 W wave on z0: |V| = sqrt(2 z0 P), uniform E_z = V / H
    sampled = e.to_meshio().point_data
    ez = sampled["E_real"][:, 2] + 1j * sampled["E_imag"][:, 2]
    # (sampled per element: the coarse mesh's non-TEM part is ~0.5 %)
    peak = math.sqrt(2 * z0) / (H * 1e-3)
    assert np.mean(np.abs(ez)) == pytest.approx(peak, rel=1e-3)
    np.testing.assert_allclose(np.abs(ez), peak, rtol=1e-2)


def test_keep_fields_selects_frequencies_and_labels_them(line):
    problem = gfem.Driven(frequency=[2e9, 3e9, 4e9], excite="p2", keep_fields=[4e9])
    result = _s(line, problem)
    assert result.kept == ((4e9, "p2"),)
    assert len(result.e_fields) == 1
    assert float(result.e_field(4e9).omega) == pytest.approx(2 * math.pi * 4e9)
    with pytest.raises(ValueError, match=r"3e\+09.*4e\+09"):
        result.e_field(3e9)
    with pytest.raises(KeyError, match="'p1'"):
        result.e_field(4e9, excite="p1")
    both = _s(line, gfem.Driven(frequency=F, keep_fields=True))
    with pytest.raises(ValueError, match="excite="):
        both.e_field(F)


def test_kept_fields_come_out_of_jit_unchanged(line):
    problem = gfem.Driven(frequency=F, excite="p1", keep_fields=True)
    options = gfem.SolverOptions(linear_solver="direct")
    plain = gfem.solve(line, problem, options=options).e_field(F).coefficients

    @jax.jit
    def coefficients(model):
        return gfem.solve(model, problem, options=options).e_field(F).coefficients

    np.testing.assert_allclose(coefficients(line), plain, rtol=1e-12, atol=1e-12)


def test_kept_fields_round_trip_through_a_result_bundle(line, tmp_path):
    problem = gfem.Driven(frequency=F, excite="p1", keep_fields=True)
    options = gfem.SolverOptions(linear_solver="direct")
    result = gfem.Job(line, problem, options).run(out=tmp_path / "out")
    loaded = gfem.load_result(tmp_path / "out")
    assert loaded.kept == result.kept
    e, back = result.e_field(F), loaded.e_field(F)
    np.testing.assert_array_equal(back.coefficients, e.coefficients)
    assert (back.space, back.order, back.support) == (e.space, e.order, e.support)
    assert _poynting_power(back) == pytest.approx(_poynting_power(e), rel=1e-12)


def test_driven_job_and_result_round_trip(line, tmp_path):
    problem = gfem.Driven(frequency=[2e9, 3e9], excite="p1")
    options = gfem.SolverOptions(linear_solver="direct")
    job = gfem.Job.from_json(
        gfem.Job(line, problem, options).to_json(tmp_path / "j.json")
    )
    assert job.problem == problem
    result = job.run(out=tmp_path / "results")
    loaded = gfem.load_result(tmp_path / "results")
    assert type(loaded) is gfem.DrivenResult
    assert (loaded.s.ports, loaded.s.excited) == (("p1", "p2"), ("p1",))
    assert loaded.s.frequency == (2e9, 3e9)
    np.testing.assert_array_equal(loaded.s.values, result.s.values)
    np.testing.assert_array_equal(loaded.s.z_ref, result.s.z_ref)


def _edges(mesh):
    """Brute force: the shortest of each tetrahedron's six edges (m)."""
    x = mesh.imported_nodes[mesh.tetrahedra]
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    return np.min([np.linalg.norm(x[:, i] - x[:, j], axis=1) for i, j in pairs], 0)


def test_shortest_edges_matches_brute_force(mesh):
    h = gfem.mesh._shortest_edges(mesh)
    np.testing.assert_allclose(h, _edges(mesh), rtol=1e-14)
    assert gfem.mesh._shortest_edges(mesh) is h  # cached per topology
    assert not h.flags.writeable


def _f(kh, mesh):
    """The frequency (Hz) at which the vacuum k0 * h_min is ``kh``."""
    return kh * const.c / (2 * math.pi * _edges(mesh).min())


def _low_frequency(record):
    return [w for w in record if w.category is gfem.LowFrequencyWarning]


def test_a_frequency_below_the_low_frequency_floor_warns_once_per_sweep(mesh, line):
    problem = gfem.Driven([_f(5e-7, mesh), 1e9, _f(2e-7, mesh)])
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        DrivenRule(line, problem, gfem.SolverOptions(gauge="none"))
    (w,) = _low_frequency(record)
    message = str(w.message)
    assert "2 of 3 frequencies" in message
    assert f"the lowest {hertz(_f(2e-7, mesh), 4)}," in message
    assert f"floor of {hertz(_f(1e-6, mesh), 4)} (" in message
    assert "k0*h_min = 2e-07" in message
    assert f"h_min = {_edges(mesh).min():.3g} m" in message
    assert "gfem.Electrostatic" in message
    assert message.endswith("gauge='auto' keeps these digits.")


@pytest.mark.parametrize("sweep", ["uniform", "adaptive"])
@pytest.mark.parametrize(
    ("linear_solver", "warns"),
    [
        ("auto", 0),  # "direct" on this line: gauged
        ("bddc_gmres", 1),
        ("direct", 0),
        pytest.param("petsc", 1, marks=pytest.mark.petsc),
    ],
)
def test_only_an_ungauged_solve_warns_below_the_low_frequency_floor(
    mesh, line, linear_solver, warns, sweep
):
    kh = (5e-7,) if sweep == "uniform" else (2e-7, 5e-7, 8e-7)
    problem = gfem.Driven([_f(k, mesh) for k in kh], sweep=sweep)
    options = gfem.SolverOptions(linear_solver=linear_solver)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        DrivenRule(line, problem, options)
    assert len(_low_frequency(record)) == warns


def test_frequencies_above_the_low_frequency_floor_do_not_warn(mesh, line):
    problem = gfem.Driven([_f(1.001e-6, mesh), 10e9])
    with warnings.catch_warnings():
        warnings.simplefilter("error", gfem.LowFrequencyWarning)
        DrivenRule(line, problem, gfem.SolverOptions())


def test_the_low_frequency_warning_points_at_the_solve_call(mesh, line):
    options = gfem.SolverOptions(linear_solver="direct", gauge="none")
    with pytest.warns(gfem.LowFrequencyWarning) as record:
        gfem.solve(line, gfem.Driven(_f(5e-7, mesh)), options=options)
    assert record[0].filename == __file__


def test_frequency_workers_do_not_repeat_the_low_frequency_warning(mesh, line):
    problem = gfem.Driven(_f(5e-7, mesh))
    options = gfem.SolverOptions(linear_solver="direct")
    with warnings.catch_warnings():
        warnings.simplefilter("error", gfem.LowFrequencyWarning)
        driven_sweep.solve_block(*workers.model_parts(line), problem, options, False)


def _pi_model(s, f):
    """The shunt C and series L of the line's pi model, read from S (F, H)."""
    i = np.eye(2)
    y = np.array([(i - sk) @ np.linalg.inv(i + sk) / R for sk in s])
    w = 2 * np.pi * np.asarray(f)
    return (y[:, 0, 0] + y[:, 0, 1]).imag / w, (-1 / y[:, 0, 1]).imag / w


@pytest.mark.petsc
def test_petsc_loses_capacitive_digits_below_the_low_frequency_floor(mesh, line):
    """MUMPS, like the direct solver, loses C read from S like 1e-16/(k0 h)^2
    below the floor; L and reciprocity keep their digits."""
    kh = (5e-7, 1e-3)
    f = [_f(k, mesh) for k in kh]
    options = gfem.SolverOptions(linear_solver="petsc")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gfem.LowFrequencyWarning)
        s = np.asarray(gfem.solve(line, gfem.Driven(f), options=options).s.values)
    ref = np.array([_s_from_abcd(_abcd_line(fk, L * 1e-3)) for fk in f])
    (c, l_), (c_ref, l_ref) = _pi_model(s, f), _pi_model(ref, f)
    c_err, l_err = abs(c / c_ref - 1), abs(l_ / l_ref - 1)
    assert 1e-7 < c_err[0] < 1e-14 / kh[0] ** 2  # 9.6e-4 measured
    assert c_err[1] < 1e-8  # 4.8e-11
    assert l_err.max() < 1e-10  # 4e-14
    np.testing.assert_allclose(s[:, 0, 1], s[:, 1, 0], rtol=0, atol=1e-12)  # 3e-16


@pytest.mark.petsc
def test_petsc_gmres_on_mumps_matches_the_factorization_below_the_low_frequency_floor(
    mesh, line
):
    """GMRES on the MUMPS factorization loses the same digits of C as the
    factorization alone and keeps L; reciprocity holds to the Krylov solves'
    1e-9, not 1e-15, since each excitation is its own solve."""
    kh = (5e-7, 1e-3)
    f = [_f(k, mesh) for k in kh]
    options = gfem.SolverOptions(
        linear_solver="petsc", petsc_options={"ksp_type": "gmres"}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gfem.LowFrequencyWarning)
        s = np.asarray(gfem.solve(line, gfem.Driven(f), options=options).s.values)
    ref = np.array([_s_from_abcd(_abcd_line(fk, L * 1e-3)) for fk in f])
    (c, l_), (c_ref, l_ref) = _pi_model(s, f), _pi_model(ref, f)
    c_err, l_err = abs(c / c_ref - 1), abs(l_ / l_ref - 1)
    assert 1e-7 < c_err[0] < 1e-14 / kh[0] ** 2  # 6.7e-4 measured
    assert c_err[1] < 1e-8  # 4.3e-11
    assert l_err.max() < 1e-10  # 4.4e-14
    np.testing.assert_allclose(s[:, 0, 1], s[:, 1, 0], rtol=0, atol=1e-7)  # 1.5e-9


@pytest.mark.parametrize(
    "factors",
    [
        pytest.param(
            "pardiso",
            marks=pytest.mark.skipif(
                not pardiso.pardiso_available(), reason="needs the mkl extra"
            ),
        ),
        "sparse cholesky",
    ],
)
def test_direct_factors_keep_reciprocity_below_the_low_frequency_floor(
    mesh, line, factors, monkeypatch
):
    """MKL PARDISO and sparse Cholesky, like MUMPS, keep reciprocity and L
    below the floor (down to k0 h = 3e-8) and lose C read from S like
    1e-16/(k0 h)^2, ungauged. The sweep factors at the first frequency and
    refactorizes at the second. Each column's computed backward error is at
    round-off there (0.7-1.2 u), so no column of the solve block is above the
    2 u refinement floor and none is refined: a refinement step taken by one
    excitation's column and not the other's would move S12 and S21 apart by
    the forward error, 3e-10."""
    if factors == "sparse cholesky":
        monkeypatch.setattr(direct_backend, "pardiso_inverse", lambda *_, **__: None)
        monkeypatch.setattr(direct_backend, "rslab_inverse", lambda *_, **__: None)
    kh = (5e-7, 1e-3)
    f = [_f(k, mesh) for k in kh]
    options = gfem.SolverOptions(linear_solver="direct", gauge="none")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gfem.LowFrequencyWarning)
        s = np.asarray(gfem.solve(line, gfem.Driven(f), options=options).s.values)
    np.testing.assert_allclose(s[:, 0, 1], s[:, 1, 0], rtol=0, atol=1e-12)  # 4e-16
    ref = np.array([_s_from_abcd(_abcd_line(fk, L * 1e-3)) for fk in f])
    (c, l_), (c_ref, l_ref) = _pi_model(s, f), _pi_model(ref, f)
    c_err, l_err = abs(c / c_ref - 1), abs(l_ / l_ref - 1)
    assert 1e-7 < c_err[0] < 1e-14 / kh[0] ** 2  # 6e-4 measured
    assert c_err[1] < 1e-8
    assert l_err.max() < 1e-10  # 3e-14
