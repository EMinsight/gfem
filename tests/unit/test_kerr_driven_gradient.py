r"""Gradients of `gfem.KerrDriven` on the loaded topology line (L1).

L1 is the line of ``line2d.msh`` (order 2, 5 GHz) with a Kerr section of
:math:`n_2 = 6\times10^{-3}` m^2/W and a two-photon absorption of 0.4 m/W, so
that the imaginary part of the Kerr coefficient is about a third of its real
part: the section absorbs and every input moves the port waves. The response
has no turning point, so the states are single-valued and differentiable.

The inputs are multipliers of the design: of :math:`\varepsilon_r`
(per element, a `MaterialField`), of :math:`n_2`, of :math:`\beta` and of the
incident power. Every check differences the whole solve with the fourth-order
difference of ``tests/finite_differences.py`` at its default gate (relative
1e-6 on the directional derivative).

Difference steps. The solve's noise is the Newton floor (every residual row
within 64 ulp of its terms), about :math:`\delta = 10^{-13}` relative on a
wave, so the fourth-order difference carries :math:`1.5\delta/h` of round-off:
under 2e-11 relative to the smallest derivative checked (about 5e-3) at the
smallest step used here (1e-3). The truncation is :math:`h^4 J^{(5)}/30`; the
state depends on the product :math:`n_2 P` with a scale of order one at
:math:`n_2 P/n_2^{(0)} P^{(0)} = 1` and on :math:`\varepsilon_r` with a scale
of order one at a relative change of one, so :math:`J^{(5)}/J'` is a few
units and the steps 1e-2 (:math:`n_2`, :math:`\beta`, :math:`P`) and 1e-3
(:math:`\varepsilon_r`, whose resonance is sharper: a few
:math:`10^{-1}` of relative change moves the line through a Fabry-Perot
fringe) leave the truncation at about :math:`10^{-9}` to :math:`10^{-8}`.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as const
from finite_differences import assert_gradient_matches, unit_directions
from kerr_driven_cases import (
    EPS,
    FREQUENCY,
    N2,
    OPTIONS,
    POWERS,
    STEPS,
    line_mesh,
    model_of,
    port_objective,
    solve,
)

import gfem
from gfem._engine import kerr_driven as kd


@pytest.fixture(scope="module")
def mesh():
    return line_mesh()


@pytest.fixture(scope="module")
def count(mesh):
    return len(mesh.elements("design"))


def test_the_ramp_states_are_one_state_without_a_loop(mesh, count):
    # the merged load below relies on it
    result = solve(mesh, count)
    np.testing.assert_array_equal(result.port_waves[0], result.port_waves[1])


def test_gradient_by_the_permittivity_field_matches_differences(mesh, count):
    rng = np.random.default_rng(0)

    def objective(eps):
        return port_objective(solve(mesh, count, eps=eps))

    assert_gradient_matches(
        objective,
        jnp.ones(count),
        unit_directions(rng, (count,), 1),
        step=STEPS["eps_r"],
    )


@pytest.mark.parametrize("name", ["nonlinear_index", "two_photon_absorption", "power"])
def test_gradient_by_a_coefficient_or_the_power_matches_differences(mesh, count, name):
    arg = {
        "nonlinear_index": "n2",
        "two_photon_absorption": "beta",
        "power": "power",
    }[name]

    def objective(m):
        return port_objective(solve(mesh, count, **{arg: m[0]}))

    assert_gradient_matches(objective, jnp.ones(1), [np.ones(1)], step=STEPS[name])


def test_the_incident_power_and_the_coefficients_enter_as_a_product(mesh, count):
    # The state depends on the products n2 P and beta P only (the Kerr term is
    # kappa |E|^2 E and the field scales with the drive), so the transmission
    # T = |b|^2 / P moves alike with ln P and with ln of the coefficients
    # scaled together. The second is the Kerr coefficients' Integrated term,
    # the first the power's explicit cotangent: the identity checks one against
    # the other with no difference. Both read the same adjoint, so the
    # agreement is the adjoint solve's round-off (a few 1e-12 relative here,
    # measured in the test's first run), and 1e-8 leaves margin.
    def transmission(m):
        result = solve(mesh, count, n2=m[0], beta=m[0], power=m[1])
        wave = result.port_waves[0, 1, 1]
        return jnp.abs(wave) ** 2 / (m[1] * POWERS[1])

    grad = jax.grad(transmission)(jnp.ones(2))
    assert abs(grad[0]) > 1e-4  # a Kerr response the identity can miss
    assert abs(grad[0] - grad[1]) <= 1e-8 * abs(grad[0])


def test_gradient_by_the_kept_field_matches_differences(mesh, count):
    # a cotangent on the kept field takes the load directly: the field of the
    # first power's up-ramp state projected on a fixed complex vector
    rng = np.random.default_rng(1)
    ndof = solve(mesh, count, keep_fields=True).e_fields[0].coefficients.shape[0]
    weights = jnp.asarray(rng.standard_normal(ndof) + 1j * rng.standard_normal(ndof))

    def objective(m):
        result = solve(mesh, count, n2=m[0], power=m[1], keep_fields=True)
        field = result.e_fields[0].coefficients
        return jnp.real(jnp.vdot(weights, field)) / ndof**0.5

    assert_gradient_matches(
        objective,
        jnp.ones(2),
        unit_directions(rng, (2,), 1),
        step=STEPS["nonlinear_index"],
    )


def test_a_jitted_gradient_agrees_with_the_eager_one(mesh, count):
    # Both run the same host solve and the same host backward, in one thread;
    # what differs is XLA's fusion of the cotangent arithmetic around the
    # callbacks, a few ulp (about 1e-15 relative) of the gradient's largest
    # entry. 1e-10 of it leaves the margin of the sums over elements.
    def objective(m):
        return port_objective(solve(mesh, count, eps=m[0], n2=m[1], power=m[2]))

    point = jnp.asarray([1.0, 1.0, 1.0])
    eager = np.asarray(jax.grad(objective)(point))
    jitted = np.asarray(jax.jit(jax.grad(objective))(point))
    assert np.abs(eager - jitted).max() <= 1e-10 * np.abs(eager).max()


def test_a_zero_power_state_has_no_power_derivative(mesh, count):
    def objective(m):
        problem = gfem.KerrDriven(
            FREQUENCY, incident_power=m, excite="p1", polarization="Ez"
        )
        result = gfem.solve(model_of(mesh, count), problem, options=OPTIONS)
        # the wave of the excited port: its cotangent is not zero at zero power,
        # where a modulus squared of a zero wave has a zero one
        return jnp.real(result.port_waves[0, 0, 0])

    with pytest.raises(Exception, match="request a power above zero"):
        jax.grad(objective)(jnp.asarray([0.0, 0.01]))


# --- the refusals --------------------------------------------------------------------


def test_node_gradients_are_refused(mesh, count):
    structure = jax.tree_util.tree_structure(mesh)

    def objective(nodes):
        moved = jax.tree_util.tree_unflatten(structure, [nodes])
        return port_objective(solve(moved, count))

    # the 2D solve refuses a mesh whose nodes moved before the rule is asked
    with pytest.raises(NotImplementedError, match="not available on a 2D mesh"):
        jax.make_jaxpr(jax.grad(objective))(jnp.asarray(mesh.nodes))


def test_the_rule_refuses_what_it_cannot_differentiate(mesh, count):
    rule = kd.KerrDriven2DRule(
        model_of(mesh, count),
        gfem.KerrDriven(
            FREQUENCY, incident_power=POWERS, excite="p1", polarization="Ez"
        ),
        OPTIONS,
    )
    assert "crystal constant" in (
        rule.unsupported_input(("material", "design", "nonlinear_anisotropy")) or ""
    )
    assert rule.unsupported_input(("material", "design", "eps_r")) is None
    assert rule.unsupported_input(("problem", "._powers")) is None


def _fold_fixture(a):
    """A bare curve with one turning point (between branches 0 and 1) at ``a``."""
    solution = type("S", (), {})()
    solution.curve = type("C", (), {})()
    solution.curve.turning_points = (type("T", (), {"amplitude": a, "power": a * a})(),)
    return solution


def _state(a, branch):
    return type("R", (), {"amplitude": a, "power": a * a, "branch": branch})()


def test_a_state_on_a_turning_point_is_refused():
    # the guard reads the kept curve only: a state 5e-7 (relative, in a) from
    # a turning point, on a branch the fold joins, is inside the 1e-6 guard;
    # one at 5e-6 is outside
    a = 0.2
    solution = _fold_fixture(a)
    near = _state(a * (1 + 5e-7), 0)
    far = _state(a * (1 + 5e-6), 0)
    with pytest.raises(ValueError, match="sits on the turning point"):
        kd.KerrDriven2DRule._check_fold(solution, near)
    kd.KerrDriven2DRule._check_fold(solution, far)


def test_a_regular_state_on_another_branch_at_a_fold_power_is_not_refused():
    # the fold joins branches 0 and 1: the state of branch 2 (the down ramp past
    # a second fold) at the same amplitude is regular, so the guard lets it pass
    # while the states of branches 0 and 1 are refused
    a = 0.2
    solution = _fold_fixture(a)
    kd.KerrDriven2DRule._check_fold(solution, _state(a, 2))
    for branch in (0, 1):
        with pytest.raises(ValueError, match="sits on the turning point"):
            kd.KerrDriven2DRule._check_fold(solution, _state(a, branch))


def test_a_zero_nonlinear_index_element_keeps_its_points(mesh, count):
    # a design starting from n2 = 0 in some elements must still feel them:
    # their points exist (zero coefficient), so their derivative is not lost
    ones = np.ones(count)
    ones[: count // 2] = 0.0
    system = kd.build_system(
        gfem.Model(
            mesh,
            materials={
                "feed": gfem.Material(eps_r=1.0),
                "design": gfem.MaterialField(
                    eps_r=EPS * np.ones(count), nonlinear_index=N2 * ones
                ),
            },
            ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
        ),
        FREQUENCY,
        excite="p1",
        order=2,
    )
    # every element keeps its points, the zero-n2 half included: the distinct
    # cells of the point field are all `count` elements, each with the same
    # number of points
    cells, per_cell = np.unique(system.field.cell, return_counts=True)
    assert cells.size == count
    assert np.all(per_cell == per_cell[0])


def test_a_material_field_without_a_permittivity_takes_n_squared_as_one(mesh, count):
    # The linear solve takes eps_r = 1 for a region without a permittivity, so
    # n^2 = Re eps_r = 1 and kappa = c eps_0 n2 (exact arithmetic: rtol 1e-14
    # covers the one product). The gradient by n2 then matches the fourth-order
    # difference of the whole solve at the module's step and gate.
    n2 = 1e-1

    def model(m):
        return gfem.Model(
            mesh,
            materials={
                "feed": gfem.Material(eps_r=1.0),
                "design": gfem.MaterialField(nonlinear_index=n2 * m * jnp.ones(count)),
            },
            ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
        )

    kappa = kd.kerr_coefficients(model(1.0), FREQUENCY)
    expected = const.c * const.epsilon_0 * n2
    used = kappa[mesh.elements("design")]
    np.testing.assert_allclose(used, expected, rtol=1e-14)

    def objective(m):
        problem = gfem.KerrDriven(
            FREQUENCY, incident_power=POWERS[1], excite="p1", polarization="Ez"
        )
        result = gfem.solve(model(m[0]), problem, options=OPTIONS)
        return jnp.abs(result.port_wave("p2")[0]) ** 2

    # the response must feel n2 for the check to mean anything
    assert abs(float(jax.grad(objective)(jnp.ones(1))[0])) > 1e-6
    assert_gradient_matches(
        objective, jnp.ones(1), [np.ones(1)], step=STEPS["nonlinear_index"]
    )


def test_a_traced_frequency_is_refused():
    # the Kerr solve's frequency is fixed: a traced one is refused at
    # construction, before any solve reads it
    def objective(frequency):
        gfem.KerrDriven(
            frequency, incident_power=POWERS, excite="p1", polarization="Ez"
        )
        return frequency

    with pytest.raises(gfem.NonDifferentiableError, match="frequency"):
        jax.grad(objective)(FREQUENCY)
