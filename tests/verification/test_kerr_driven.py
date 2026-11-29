r"""`gfem.KerrDriven` against the exact Kerr slab, on structured loaded lines.

Case B is the loaded line with eps 40 at 4.45 GHz and :math:`n_2 = 6\times10^{-3}`
m^2/W (the line's width in m^2/W, so the incident power in W/m is
:math:`n_2 I_\mathrm{in}`, the variable of ``tests/kerr_slab.py``): its response
curve has two turning points, so a power between them has an up-ramp, a
down-ramp and an unstable state. The mesh is the structured grid of
``loaded_line.line_mesh``, whose triangles are the same on every platform, so the
discretization errors quoted below are deterministic. The reference values come
from the exact slab at ``rtol`` 1e-13.
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import assert_gradient_matches, unit_directions
from kerr_slab import Slab
from loaded_line import SECTION, WIDTH, line_mesh
from scipy.constants import c

import gfem
from gfem._engine import kerr_driven as kd

N2 = 6e-3
OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct", threads=1)
#: Exact turning-point powers, W/m, in curve order (the up-fold, then the
#: down-fold), and the states at the power between them.
TURNING = [0.107098450729, 0.0843345582149]
INSIDE = 0.0957165044719
T_UP, T_DOWN, T_MIDDLE = 0.281310926387, 0.976812450540, 0.640451230408
THICKNESS = (SECTION[1] - SECTION[0]) * 1e-3


def line_model(mesh, eps, **kerr):
    return gfem.Model(
        mesh,
        materials={
            "feed": gfem.Material(eps_r=1.0),
            "design": gfem.Material(eps_r=eps, **kerr),
        },
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )


def case_b(tmp_path_factory, h):
    mesh = line_mesh(tmp_path_factory.mktemp("line") / f"line_h{h:g}.msh", h)
    return line_model(mesh, 40.0, nonlinear_index=N2)


def solve_case_b(model, powers):
    problem = gfem.KerrDriven(
        4.45e9, incident_power=powers, excite="p1", polarization="Ez"
    )
    return gfem.solve(model, problem, options=OPTIONS)


def transmission(result, ramp, k):
    return abs(result.port_wave("p2", ramp)[k]) ** 2 / result.incident_power[k]


def check_loop(result, turning_rtol, t_atol):
    found = result.turning_points
    np.testing.assert_allclose(found, TURNING, rtol=turning_rtol, atol=0)
    # the branches are the folds passed from zero power, in order
    assert list(dict.fromkeys(result.curve_branch.tolist())) == [0, 1, 2]
    assert np.all(np.diff(result.curve_branch) >= 0)
    # inside the loop the two ramps are the two stable branches
    assert abs(transmission(result, "up", 1) - T_UP) <= t_atol
    assert abs(transmission(result, "down", 1) - T_DOWN) <= t_atol
    # outside it, below and above, both ramps read the same state (one crossing),
    # so they agree to rounding; the waves are of order one, 1e-10 absolute is a
    # wide margin on that
    for k in (0, 2):
        up, down = result.port_waves[0, k], result.port_waves[1, k]
        assert np.max(np.abs(np.asarray(up) - np.asarray(down))) <= 1e-10


@pytest.fixture(scope="module")
def model_h2(tmp_path_factory):
    return case_b(tmp_path_factory, 2.0)


@pytest.fixture(scope="module")
def loop_h2(model_h2):
    return solve_case_b(model_h2, [0.05, INSIDE, 0.12])


def test_bistable_line_h2_has_the_exact_loop(loop_h2):
    # The FEM error of h = 2 mm, p = 3 is 5.7e-4 on the turning powers and 2.4e-4 on
    # T (measured, deterministic grid); the gates are 2e-3 and 3e-3.
    check_loop(loop_h2, 2e-3, 3e-3)
    # the up fold is the first one passed: the curve rises, falls, rises
    assert loop_h2.turning_points[0] > loop_h2.turning_points[1]
    assert loop_h2.curve_power[0] == 0.0


def test_curve_branches_zero_one_two_and_the_middle_branch_falls(loop_h2):
    power, branch = loop_h2.curve_power, loop_h2.curve_branch
    middle = power[branch == 1]
    assert middle[0] > middle[-1]
    # a state on the middle branch is the unstable one: its transmission at the
    # power inside the loop lies between the stable two
    k = np.flatnonzero(branch == 1)
    t = np.abs(loop_h2.curve_wave("p2")[k]) ** 2 / power[k]
    assert T_UP < np.interp(INSIDE, power[k][::-1], t[::-1]) < T_DOWN


def test_middle_branch_state_through_the_engine(model_h2):
    # The ramp states skip the unstable branch, so the engine's Newton at fixed
    # power is polished from the curve's middle segment. FEM error of the middle
    # state is 9.1e-4 (measured); the gate is 3e-3.
    system = kd.build_system(model_h2, 4.45e9, excite="p1", order=3)
    # the curve stops where it first passes the largest power: 0.12 is above the loop
    solution = kd.solve_kerr(system, [INSIDE, 0.12])
    try:
        curve = solution.curve
        a = math.sqrt(INSIDE)
        middle = np.flatnonzero(curve.branch[:-1] == 1)
        segment = next(
            int(i)
            for i in middle
            if (curve.amplitude[i] - a) * (curve.amplitude[i + 1] - a) <= 0
        )
        x, _ = kd._polish(system, curve, segment, a)
        t = abs(system.waves(x, a)[1]) ** 2 / INSIDE
        assert abs(t - T_MIDDLE) <= 3e-3
        # it is a third state: not either ramp state
        assert abs(t - abs(solution.up[0].waves[1]) ** 2 / INSIDE) > 0.1
    finally:
        solution.free()


@pytest.mark.slow
def test_bistable_line_h1_is_closer_to_the_exact_loop(tmp_path_factory):
    # h = 1 mm quarters the discretization error: measured 1.0e-5 on the turning
    # powers and 4.2e-6 on T; the gates are 5e-5 and 6e-5.
    model = case_b(tmp_path_factory, 1.0)
    check_loop(solve_case_b(model, [0.05, INSIDE, 0.12]), 5e-5, 6e-5)


@pytest.mark.slow
def test_two_photon_absorption_matches_the_exact_slab_at_h1(tmp_path_factory):
    # L1-TPA: eps 10, 5 GHz, beta = 1 m/W, 0.15 W/m on the width-6 mm line (no fold).
    # The T and the TPA share of the power, 1 - sum |b|^2 / P of a line whose only
    # loss is the TPA, against the exact slab. Measured 2.1e-8 on T and 3e-9 on the
    # TPA share at h = 1 mm p = 3. The gate is 2e-7: about 10 times the measured
    # error, so a mesh-independent regression shows while round-off and the
    # platform's BLAS do not (h = 2 mm measures 1.3e-6, so the gate separates
    # the two meshes).
    mesh = line_mesh(tmp_path_factory.mktemp("tpa") / "line_h1.msh", 1.0)
    model = line_model(mesh, 10.0, two_photon_absorption=1.0)
    power = 0.15
    problem = gfem.KerrDriven(5e9, incident_power=power, excite="p1", polarization="Ez")
    result = gfem.solve(model, problem, options=OPTIONS)
    slab = Slab(wavelength=c / 5e9, thickness=THICKNESS, eps_l=10.0, beta=1.0)
    exact = slab.at_input(power / (WIDTH * 1e-3), samples=40)
    assert len(exact) == 1
    waves = np.asarray(result.port_waves[0, 0])
    t = abs(waves[1]) ** 2 / power
    absorbed = 1 - np.sum(np.abs(waves) ** 2) / power
    assert abs(t - exact[0]["T"]) <= 2e-7
    assert abs(absorbed - exact[0]["A_tpa"]) <= 2e-7


@pytest.mark.slow
def test_both_ramp_states_differentiate_inside_the_loop(model_h2):
    # Inside the loop the up and the down ramps are two states, each with its
    # own adjoint. The objective is T_up + T_down at INSIDE, along one random
    # direction over the permittivity multiplier of the slab elements (a
    # MaterialField), the n2 multiplier and the power multiplier. The point is
    # about 10 % from a fold, where the derivatives are large: the fourth-order
    # truncation h^4 J^(5)/30 stays under 1e-8 relative at the steps measured
    # for it, 3e-5 for the permittivity (its resonance is sharp, a relative change
    # of 3e-5 moves the Fabry-Perot fringe by a visible fraction) and 1e-3 for the
    # n2 and power multipliers; the round-off 1.5 delta / h with the Newton floor
    # delta = 1e-13 is below 5e-9 relative at the smallest. The inputs are u, the
    # multipliers 1 + scale * u, so one unit step in u is the per-input step.
    mesh = model_h2.mesh
    count = len(mesh.elements("design"))
    scale = jnp.asarray([3e-5, 1e-3, 1e-3])

    def objective(u):
        m = 1.0 + scale * u
        model = gfem.Model(
            mesh,
            materials={
                "feed": gfem.Material(eps_r=1.0),
                "design": gfem.MaterialField(
                    eps_r=40.0 * m[0] * jnp.ones(count),
                    nonlinear_index=N2 * m[1] * jnp.ones(count),
                ),
            },
            ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
        )
        power = jnp.stack([0.05, INSIDE * m[2], 0.12])
        problem = gfem.KerrDriven(
            4.45e9, incident_power=power, excite="p1", polarization="Ez"
        )
        result = gfem.solve(model, problem, options=OPTIONS)
        waves = result.port_waves[:, 1, 1]
        return jnp.sum(jnp.abs(waves) ** 2) / power[1]

    assert_gradient_matches(
        objective,
        jnp.zeros(3),
        unit_directions(np.random.default_rng(3), (3,), 1),
        step=1.0,
    )
