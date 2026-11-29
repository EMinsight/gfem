r"""The Kerr Newton engine on 2D :math:`E_z` lines, against exact references.

L1 is the loaded line of the topology tutorial (eps 10, 5 GHz,
``line2d.msh``, order 2), whose Kerr response has no turning point. Case B is
the same line with eps 40 at 4.45 GHz and :math:`n_2 = 6\times10^{-3}`
m^2/W on a structured grid (h = 2 mm, order 3), whose response curve folds
twice; with :math:`n_2` equal to the line's width in m^2/W the incident power
in W/m is :math:`n_2 I_\mathrm{in}`, the variable of the exact 1D slab
(``tests/kerr_slab.py``).
"""

import math
from pathlib import Path

import numpy as np
import pytest
import scipy.constants as const
from loaded_line import line_mesh

import gfem
from gfem._engine import kerr_driven as kd

DATA = Path(__file__).parents[2] / "docs" / "tutorials" / "data"
N2 = 6e-3
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")


def line_model(mesh, eps, **kerr):
    return gfem.Model(
        mesh,
        materials={
            "feed": gfem.Material(eps_r=1.0),
            "design": gfem.Material(eps_r=eps, **kerr),
        },
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )


@pytest.fixture(scope="module")
def l1_mesh():
    return gfem.Mesh.from_gmsh(DATA / "line2d.msh", length_unit="mm")


@pytest.fixture(scope="module")
def l1(l1_mesh):
    model = line_model(l1_mesh, 10.0, nonlinear_index=N2)
    return kd.build_system(model, 5e9, excite="p1", order=2)


@pytest.fixture(scope="module")
def case_b(tmp_path_factory):
    mesh = line_mesh(tmp_path_factory.mktemp("line") / "line_h2.msh", 2.0)
    model = line_model(mesh, 40.0, nonlinear_index=N2)
    system = kd.build_system(model, 4.45e9, excite="p1", order=3)
    # below the loop, inside it, above it
    solution = kd.solve_kerr(system, [0.05, 0.0957165044719, 0.12])
    yield solution
    solution.free()


def test_jacobian_matches_central_differences_of_the_residual(l1):
    # The residual is a cubic polynomial in the real and imaginary parts of x, so
    # the central difference error is exactly (h^2/6) f''', relative to J d about
    # h^2 (measured 7e-10 at h = 1e-3, scaling as h^2); round-off is about
    # eps |R| / (h |J d|) (measured 1e-11 at h = 1e-5). h = 1e-4, relative to
    # |x| along a direction of the norm of x, balances them at 7e-12 measured; the
    # gate is 1e-7, four decades above the measured 7e-12 and three below a
    # wrong block (an error of O(1) in J_K or K). A complex random direction
    # exercises both the J_K and the conjugate K blocks.
    rng = np.random.default_rng(1)
    a = math.sqrt(0.5)  # a state at about 60 % Kerr shift
    noise = rng.standard_normal(l1.n) + 1j * rng.standard_normal(l1.n)
    x = a * l1.linear_field * (1 + 0.2 * noise)
    d = rng.standard_normal(2 * l1.n)
    d *= np.linalg.norm(kd.to_real(x)) / np.linalg.norm(d)
    h = 1e-4

    def r(step):
        return kd.to_real(l1.residual(x + kd.to_complex(step * d), a))

    fd = (r(h) - r(-h)) / (2 * h)
    jd = l1.jacobian_apply(x, d)
    assert np.linalg.norm(fd - jd) <= 1e-7 * np.linalg.norm(jd)
    # the conjugate block is not negligible there, so the check tests it
    q = l1.field.evaluate(x)
    assert np.max(np.abs(l1.kappa * q**2)) > 0.1 * np.max(
        np.abs(l1.kappa * q * q.conj())
    )


def test_factored_jacobian_solves_what_it_applies(l1):
    rng = np.random.default_rng(2)
    x = math.sqrt(0.5) * l1.linear_field
    d = rng.standard_normal(2 * l1.n)
    handle = l1.factor(x)
    solved = handle.solve(l1.jacobian_apply(x, d))
    handle.free()
    # direct solve: error is cond(J) eps; measured 5e-14, gate 1e-8
    assert np.linalg.norm(solved - d) <= 1e-8 * np.linalg.norm(d)


def test_low_power_limit_is_the_linear_driven_s(l1, l1_mesh):
    power = 1e-10
    linear = gfem.solve(
        line_model(l1_mesh, 10.0),
        gfem.Driven((5e9,), excite="p1", polarization="Ez"),
        options=OPTIONS,
    ).s
    a = math.sqrt(power)
    x, _, ok = kd.newton(l1, a * l1.linear_field, a)
    assert ok
    b = l1.waves(x, a) / a
    # The Kerr shift is at most the slope (5.5 per W/m) times 1e-10 = 6e-10;
    # the linear solve's Cholesky residual off MKL adds 5e-10: 1e-8 covers both.
    assert abs(b[0] - linear["p1", "p1"][0]) <= 1e-8
    assert abs(b[1] - linear["p2", "p1"][0]) <= 1e-8


def test_tpa_balance_closes_on_the_solves_rule(l1_mesh):
    beta, power = 1.0, 0.15
    model = line_model(l1_mesh, 10.0, two_photon_absorption=beta)
    system = kd.build_system(model, 5e9, excite="p1", order=2)
    solution = kd.solve_kerr(system, [power])
    state = solution.up[0]
    lost = power - np.sum(np.abs(state.waves) ** 2)
    # P_TPA = n^2 c^2 eps0^2 beta / 4 sum w |E|^4: the formula of a plane wave,
    # (n^2 c^2 eps0^2 beta / 12) (2 |E|^4 + |E.E|^2) with E along z; the file unit
    # is mm
    field = system.field
    q = field.evaluate(state.x)
    independent = (
        10.0
        * const.c**2
        * const.epsilon_0**2
        * beta
        / 4
        * 1e-6
        * np.sum(field.weights * np.abs(q) ** 4)
    )
    # lossless otherwise: the balance is exact to the Newton residual (measured
    # 6.5e-13 relative to P), gate 1e-9
    assert system.tpa_power(state.x) > 0.1 * power
    assert abs(lost - system.tpa_power(state.x)) <= 1e-9 * power
    assert abs(lost - independent) <= 1e-9 * power
    solution.free()


def test_bistable_line_has_the_exact_turning_points_ramp_states_and_balance(case_b):
    curve = case_b.curve
    found = [point.power for point in curve.turning_points]
    # The FEM error of h = 2 mm, p = 3 is 5.7e-4 (measured, deterministic grid);
    # the gate is 2e-3, 3.5 times the measured error (platform BLAS changes the
    # factor at the 1e-12 level only)
    np.testing.assert_allclose(
        found, [0.107098450729, 0.0843345582149], rtol=2e-3, atol=0
    )
    # branches are the folds passed from zero power, in order
    assert list(dict.fromkeys(curve.branch)) == [0, 1, 2]
    assert np.all(np.diff(curve.branch) >= 0)
    # lossless: the identity is exact to the Newton residual (measured 1.6e-13 over
    # the whole curve, the turning points included), gate 1e-9
    power = curve.power[1:]
    balance = np.abs(1 - np.sum(np.abs(curve.waves[1:]) ** 2, axis=1) / power)
    assert balance.max() <= 1e-9
    # the middle branch is traced downward: power falls between the two folds
    middle = curve.power[curve.branch == 1]
    assert middle[0] > middle[-1]
    # outside the loop up and down are one state
    for index in (0, 2):
        up, down = case_b.up[index], case_b.down[index]
        assert np.max(np.abs(up.x - down.x)) <= 1e-10 * np.max(np.abs(up.x))
        assert np.max(np.abs(up.waves - down.waves)) <= 1e-10
    # inside it they are the two stable branches: the FEM error of T there is
    # 2.4e-4 (up) and 2.4e-4 (down), gate 3e-3
    up, down = case_b.up[1], case_b.down[1]
    power = up.power
    assert abs(abs(up.waves[1]) ** 2 / power - 0.281310926387) <= 3e-3
    assert abs(abs(down.waves[1]) ** 2 / power - 0.976812450540) <= 3e-3
    for state in (up, down):
        assert abs(1 - np.sum(np.abs(state.waves) ** 2) / power) <= 1e-9


def test_a_forward_only_solve_keeps_no_factorization(l1):
    # Only a backward pass reads a state's factored Jacobian, and one factor is
    # the size of the Jacobian's LU: without keep, no state holds a handle and
    # the solve factors only what the continuation itself uses.
    before = l1.factorizations
    forward = kd.solve_kerr(l1, [0.01, 0.03], keep=False)
    used_forward = l1.factorizations - before
    assert all(s.factor is None for s in (*forward.up, *forward.down))
    forward.free()  # nothing to release: no error
    before = l1.factorizations
    kept = kd.solve_kerr(l1, [0.01, 0.03])
    used_kept = l1.factorizations - before
    assert all(s.factor is not None for s in (*kept.up, *kept.down))
    # one factor per distinct state, two powers without a loop
    assert used_kept - used_forward == len(kd._distinct(kept))
    kept.free()
    zero = kd.solve_kerr(l1, [0.0], keep=False)
    assert zero.up[0].factor is None
    zero.free()
