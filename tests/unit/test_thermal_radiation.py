r"""`gfem.Radiation`: a grey-body boundary of the steady thermal Newton.

The bars are structured tetrahedral slabs along z (lengths in mm, a 10 mm
square cross-section), insulated on their sides, so the solution is one
dimensional and a closed form exists. The net flux out of the radiating end is
$\epsilon\sigma(T^4 - T_\infty^4)$.

Tolerances of the forward. The Newton iteration stops its scaled residual at 64
ulp of the row scale, so the state is within $\kappa \cdot 64\,\epsilon\,|T|$
of the discrete root, with $\kappa$ the 2-norm condition number of the free
Jacobian (measured by `_kappa`: 253 at order 1, 998 at order 2, so 2e-9 K and
9e-9 K at 600 K); the measured error of the closed forms is 4e-12 K and 8e-12 K.
The brentq roots are good to the tolerance stated in `_root`.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants
import scipy.optimize
import structured_meshes as sm
from finite_differences import assert_gradient_matches, unit_directions

import gfem
from gfem._engine.thermal import SteadyThermalRule, _Conduction
from gfem._linalg.base import free_mask

SIGMA = scipy.constants.Stefan_Boltzmann
EPS = float(np.finfo(float).eps)
MM = 1e-3
#: Slab length (m), conductivity (W/(m K)), bottom and enclosure temperature (K),
#: emissivity, source density (W/m^3). A 100 mm slab of k = 1 conducts
#: k dT / L = 10 W/(m^2 K) per kelvin, the same order as the radiated
#: 4 eps sigma T^3 = 12 W/(m^2 K) at 400 K: neither term is negligible.
LENGTH, K, T_B, T_INF, EMISSIVITY, Q = 0.1, 1.0, 600.0, 300.0, 0.9, 5e3
LAYERS = 8


def _direct(order: int = 1) -> gfem.SolverOptions:
    return gfem.SolverOptions(order=order, linear_solver="direct", threads=1)


@pytest.fixture(scope="module")
def slab(tmp_path_factory):
    """A slab of 8 layers: surfaces "bottom", "top" (z = L) and "side"."""
    path = tmp_path_factory.mktemp("radiation") / "slab.msh"
    mesh = sm.plate(10.0, 10.0, (("bar", LENGTH / MM),), (1, 1, LAYERS))
    return gfem.Mesh.from_gmsh(sm.write_msh22(path, mesh), length_unit="mm")


def _model(mesh, *top, bottom=T_B, k=K):
    return gfem.Model(
        mesh,
        materials={"bar": gfem.Material(eps_r=1.0, thermal_conductivity=k)},
        boundaries=[gfem.FixedTemperature("bottom", temperature=bottom), *top],
    )


#: Probe heights (fractions of the slab length) on the axis, off every layer face.
ZS = np.array([0.013, 0.21, 0.4375, 0.62, 0.8, 0.987])


def _axis(fraction):
    """Points on the slab's axis (a 10 mm square), in m."""
    z = np.asarray(fraction) * LENGTH
    return np.stack([np.full_like(z, 5 * MM), np.full_like(z, 5 * MM), z], axis=1)


def _root(f, low, high):
    # brentq stops at |dx| <= xtol + rtol |x|; the 1e-13 K and 4 eps (1e-13 K at
    # 500 K) leave the root's own error below 2e-13 K, plus f's evaluation
    # round-off over its slope (about 3e-16 relative of 1e3 W/m^2 terms over
    # 20 W/(m^2 K), 1.5e-14 K)
    return scipy.optimize.brentq(f, low, high, xtol=1e-13, rtol=4 * EPS)


ROOT_ERROR = 2e-13 + 2e-14


def _kappa(model, order):
    """The 2-norm condition number of the free Jacobian at a uniform 400 K."""
    rule = SteadyThermalRule(model, gfem.SteadyThermal(), _direct(order))
    space, built = rule._space(model)
    free = free_mask(space.FreeDofs(), space.ndof)
    operator = _Conduction(rule, model, built, space, free)
    try:
        full = rule._constant(space, 400.0)
        j = operator.jacobian(full).toarray()[np.ix_(free, free)]
        return float(np.linalg.cond(j))
    finally:
        operator.release()


def _newton_floor(model, order, scale):
    # state error <= kappa * 64 eps * |T|: measured kappa(order 1, 2) = see the
    # test report; the Jacobian's own conditioning is what one Newton step sees
    return _kappa(model, order) * 64 * EPS * scale


# --- R1: the closed form of a slab radiating from its end ---------------------


def _top_radiation(mesh, order, *extra, **kwargs):
    return gfem.solve(
        _model(
            mesh,
            gfem.Radiation("top", emissivity=EMISSIVITY, ambient=T_INF),
            *extra,
            **kwargs,
        ),
        gfem.SteadyThermal(),
        options=_direct(order),
    )


@pytest.mark.parametrize("order", [1, 2])
def test_a_slab_radiating_from_its_end_has_the_closed_form(slab, order):
    def balance(t_l):
        return K * (T_B - t_l) / LENGTH - EMISSIVITY * SIGMA * (t_l**4 - T_INF**4)

    t_l = _root(balance, T_INF, T_B)
    result = _top_radiation(slab, order)
    want = T_B + (t_l - T_B) * ZS
    got = np.asarray(result.temperature.at(_axis(ZS)))
    model = _model(slab, gfem.Radiation("top", emissivity=EMISSIVITY, ambient=T_INF))
    bound = _newton_floor(model, order, T_B) + ROOT_ERROR
    assert np.abs(got - want).max() <= bound
    # the radiation is far from negligible: the end sits well below the bottom
    assert T_B - t_l > 100.0


@pytest.mark.parametrize("order", [1, 2])
def test_the_rise_of_a_source_free_slab_is_zero(slab, order):
    # no source: the temperature is the source-free state
    result = _top_radiation(slab, order)
    assert np.abs(np.asarray(result.rise.coefficients)).max() == 0.0


# --- R2: the same with a uniform volume source (quadratic profile) -------------


def test_a_heated_slab_radiating_from_its_end_has_the_closed_form(slab):
    # -k T'' = q with T(0) = T_b and -k T'(L) = eps sigma (T_L^4 - T_inf^4):
    # T = T_b + a z - q z^2 / (2 k) with a = (T_L - T_b) / L + q L / (2 k), and
    # q L / 2 - k (T_L - T_b) / L = eps sigma (T_L^4 - T_inf^4). Exact at order 2.
    def balance(t_l):
        return (
            Q * LENGTH / 2
            - K * (t_l - T_B) / LENGTH
            - EMISSIVITY * SIGMA * (t_l**4 - T_INF**4)
        )

    t_l = _root(balance, T_INF, 3 * T_B)
    a = (t_l - T_B) / LENGTH + Q * LENGTH / (2 * K)
    z = ZS * LENGTH
    want = T_B + a * z - Q * z**2 / (2 * K)
    radiation = gfem.Radiation("top", emissivity=EMISSIVITY, ambient=T_INF)
    model = _model(slab, radiation)
    problem = gfem.SteadyThermal(gfem.HeatSource.uniform("bar", power_density=Q))
    result = gfem.solve(model, problem, options=_direct(2))
    got = np.asarray(result.temperature.at(_axis(ZS)))
    # the source load is a P0 integral, exact; the sum adds the source's own
    # magnitude (Q L^2 / k = 50 K) to the scale of the round-off
    bound = _newton_floor(model, 2, T_B + 50.0) + ROOT_ERROR
    assert np.abs(got - want).max() <= bound
    # the rise is the temperature less the source-free state of the same slab
    free = _top_radiation(slab, 2)
    rise = np.asarray(result.rise.at(_axis(ZS)))
    cold = np.asarray(free.temperature.at(_axis(ZS)))
    assert np.abs(got - cold - rise).max() <= bound


# --- R3: a uniform state is exact ---------------------------------------------


@pytest.mark.parametrize("order", [1, 2])
def test_an_enclosure_at_the_fixed_temperature_leaves_the_slab_uniform(slab, order):
    model = _model(
        slab,
        gfem.Radiation("top", emissivity=EMISSIVITY, ambient=T_B),
        bottom=T_B,
    )
    result = gfem.solve(model, gfem.SteadyThermal(), options=_direct(order))
    t = np.asarray(result.temperature.coefficients)
    # the uniform state is built, not solved: the vertices carry T_b exactly and
    # a high-order bubble DOF carries 0
    assert np.abs(t[t != 0.0] - T_B).max() == 0.0
    assert np.abs(np.asarray(result.rise.coefficients)).max() == 0.0


def test_a_uniform_slab_stays_uniform_under_a_source_balance(slab):
    # a source heats it: the state is no longer uniform, but the source-free
    # state still is (the rise is the whole difference)
    model = _model(slab, gfem.Radiation("top", emissivity=EMISSIVITY, ambient=T_B))
    problem = gfem.SteadyThermal(gfem.HeatSource.uniform("bar", power_density=Q))
    result = gfem.solve(model, problem, options=_direct(1))
    t = np.asarray(result.temperature.coefficients)
    rise = np.asarray(result.rise.coefficients)
    sf = t - rise
    assert np.abs(sf[sf != 0.0] - T_B).max() == 0.0
    assert rise.max() > 1.0


# --- R4: radiation and convection on one surface --------------------------------


@pytest.mark.parametrize("order", [1, 2])
def test_radiation_and_convection_on_one_surface_cool_together(slab, order):
    h, t_c = 8.0, 350.0

    def balance(t_l):
        return (
            K * (T_B - t_l) / LENGTH
            - EMISSIVITY * SIGMA * (t_l**4 - T_INF**4)
            - h * (t_l - t_c)
        )

    t_l = _root(balance, T_INF, T_B)
    model = _model(
        slab,
        gfem.Radiation("top", emissivity=EMISSIVITY, ambient=T_INF),
        gfem.Convection("top", coefficient=h, ambient=t_c),
    )
    result = gfem.solve(model, gfem.SteadyThermal(), options=_direct(order))
    want = T_B + (t_l - T_B) * ZS
    got = np.asarray(result.temperature.at(_axis(ZS)))
    bound = _newton_floor(model, order, T_B) + ROOT_ERROR
    assert np.abs(got - want).max() <= bound
    # both terms matter: either alone gives another end temperature
    alone = _top_radiation(slab, order)
    assert abs(float(alone.temperature.at(_axis([0.987]))[0]) - got[-1]) > 5.0


# --- a constant law on the radiating slab is a constant material ---------------


@pytest.mark.parametrize("order", [1, 2])
def test_a_constant_law_beside_radiation_is_a_constant_material(slab, order):
    law = gfem.TemperatureLaw.power(K, 0.0, reference_temperature=300.0)
    radiation = gfem.Radiation("top", emissivity=EMISSIVITY, ambient=T_INF)
    with_law = _model(slab, radiation, k=law)
    with_law = gfem.Model(
        slab,
        materials={"bar": gfem.Material(eps_r=1.0, thermal_conductivity=law)},
        boundaries=with_law.boundaries,
    )
    plain = _model(slab, radiation)
    problem = gfem.SteadyThermal(gfem.HeatSource.uniform("bar", power_density=Q))
    got = gfem.solve(with_law, problem, options=_direct(order))
    want = gfem.solve(plain, problem, options=_direct(order))
    # two Newton solves of one system assembled by a few ulp differently: each
    # state is within kappa 64 eps |T| of the discrete root
    bound = 2 * _newton_floor(plain, order, T_B + 50.0)
    for name in ("temperature", "rise"):
        a = np.asarray(getattr(got, name).coefficients)
        b = np.asarray(getattr(want, name).coefficients)
        assert np.abs(a - b).max() <= bound


# --- R8: refusals --------------------------------------------------------------


@pytest.mark.parametrize("value", [0.0, -0.1, 1.5])
def test_an_emissivity_outside_zero_to_one_is_refused(value):
    with pytest.raises(ValueError, match=r"emissivity must be in \(0, 1\]"):
        gfem.Radiation("top", emissivity=value, ambient=300.0)


def test_a_nan_emissivity_is_refused():
    with pytest.raises(ValueError, match=r"emissivity must be finite"):
        gfem.Radiation("top", emissivity=float("nan"), ambient=300.0)


@pytest.mark.parametrize("value", [0.0, -3.0])
def test_a_nonpositive_ambient_is_refused(value):
    with pytest.raises(ValueError, match=r"ambient must be > 0 K"):
        gfem.Radiation("top", emissivity=0.5, ambient=value)


def test_an_emissivity_of_one_is_a_black_body():
    assert gfem.Radiation("top", emissivity=1, ambient=300.0).emissivity == 1.0


def test_a_radiation_on_an_interior_surface_is_refused(tmp_path):
    mesh = sm.plate(1.0, 1.0, (("lower", 2.0), ("upper", 2.0)), (1, 1, 2))
    two = gfem.Mesh.from_gmsh(sm.write_msh22(tmp_path / "two.msh", mesh))
    materials = {
        name: gfem.Material(eps_r=1.0, thermal_conductivity=1.0)
        for name in ("lower", "upper")
    }
    with pytest.raises(ValueError, match=r"Radiation on 'lower__upper'.*interior"):
        gfem.Model(
            two,
            materials=materials,
            boundaries=[
                gfem.Radiation("lower__upper", emissivity=0.5, ambient=300.0),
            ],
        )


@pytest.mark.parametrize(
    "other",
    [
        gfem.FixedTemperature("top", temperature=400.0),
        gfem.HeatFlux("top", flux=10.0),
        gfem.Radiation("top", emissivity=0.2, ambient=290.0),
    ],
    ids=["fixed", "flux", "radiation"],
)
def test_a_radiation_shares_its_surface_with_a_convection_alone(slab, other):
    with pytest.raises(ValueError, match=r"more than one thermal boundary condition"):
        _model(
            slab,
            gfem.Radiation("top", emissivity=EMISSIVITY, ambient=T_INF),
            other,
        )


def test_two_convections_still_share_no_surface(slab):
    with pytest.raises(ValueError, match=r"more than one thermal boundary condition"):
        _model(
            slab,
            gfem.Convection("top", coefficient=5.0, ambient=300.0),
            gfem.Convection("top", coefficient=6.0, ambient=300.0),
        )


def test_a_transient_with_a_radiation_is_refused(slab):
    model = _model(slab, gfem.Radiation("top", emissivity=EMISSIVITY, ambient=T_INF))
    problem = gfem.TransientThermal(
        gfem.HeatSource.uniform("bar", power_density=Q),
        initial_temperature=T_INF,
        duration=1.0,
        steps=2,
    )
    with pytest.raises(NotImplementedError, match=r"SteadyThermal.*4 \* emissivity"):
        gfem.solve(model, problem)


def test_heat_flow_of_a_radiating_model_is_refused(slab):
    model = _model(slab, gfem.Radiation("top", emissivity=EMISSIVITY, ambient=T_INF))
    result = gfem.solve(model, gfem.SteadyThermal(), options=_direct(1))
    with pytest.raises(NotImplementedError, match=r"Stefan_Boltzmann"):
        gfem.heat_flow(result, "bottom", model=model)


@pytest.mark.parametrize("solver", ["bddc_gmres", "pmg_gmres"])
def test_an_iterative_solver_is_refused_on_a_radiating_slab(slab, solver):
    model = _model(slab, gfem.Radiation("top", emissivity=EMISSIVITY, ambient=T_INF))
    with pytest.raises(
        NotImplementedError, match=r"Radiation \(surface 'top'\).*direct"
    ):
        gfem.solve(
            model,
            gfem.SteadyThermal(),
            options=gfem.SolverOptions(linear_solver=solver),
        )


def test_node_gradients_of_a_radiating_model_are_refused(slab):
    def objective(nodes):
        mesh = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(slab), [nodes])
        model = _model(
            mesh, gfem.Radiation("top", emissivity=EMISSIVITY, ambient=T_INF)
        )
        result = gfem.solve(model, gfem.SteadyThermal(), options=_direct(1))
        return gfem.region_mean(result.temperature, "bar")

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"mesh node coordinates \(shape gradients\) are not available",
    ):
        jax.grad(objective)(jnp.asarray(slab.nodes))


# --- R6: gradients against central differences ---------------------------------

OUTPUTS = ("temperature", "rise", "both")


def _case(mesh, x, *, uniform, law=None, convection=False):
    """Model and problem for the multipliers ``x`` of the nominal values.

    ``x = (emissivity, enclosure temperature, bottom temperature, source,
    conductivity, law parameter)``; the uniform variant has its enclosure (and
    its convection ambient) at the bottom's temperature. The conductivity is a
    differentiable `MaterialField` unless ``law`` gives the region a law, whose
    value parameter is ``x[5]`` times 1.
    """
    n = len(mesh.elements("bar"))
    ambient = T_B if uniform else T_INF
    if law is None:
        material = gfem.MaterialField(thermal_conductivity=K * x[4] * jnp.ones(n))
    else:
        material = gfem.Material(eps_r=1.0, thermal_conductivity=law(x[5]))
    top = [gfem.Radiation("top", emissivity=0.5 * x[0], ambient=ambient * x[1])]
    if convection:
        top.append(gfem.Convection("top", coefficient=4.0, ambient=ambient))
    model = gfem.Model(
        mesh,
        materials={"bar": material},
        boundaries=[gfem.FixedTemperature("bottom", temperature=T_B * x[2]), *top],
    )
    return model, gfem.SteadyThermal(
        gfem.HeatSource.uniform("bar", power_density=Q * x[3])
    )


def _read(result, output):
    t = gfem.region_mean(result.temperature, "bar")
    r = gfem.region_mean(result.rise, "bar")
    return {"temperature": t, "rise": r, "both": t + 0.4 * r}[output]


def _check(objective, x, axis_steps, rng):
    """Gradient against the difference along each axis and one random direction.

    Each direction is checked at its step and at half of it: the truncation of
    the half step is 16 times smaller and its round-off twice as large, so
    agreement of both to the gate shows neither dominates.
    """
    grad = jax.grad(objective)(x)
    axes = np.eye(len(x))
    cases = [(axes[i], step) for i, step in enumerate(axis_steps)]
    cases.append((unit_directions(rng, x.shape, 1)[0], min(axis_steps)))
    for direction, step in cases:
        for h in (step, step / 2):
            assert_gradient_matches(objective, x, [direction], step=h, grad=grad)


# Steps. Inputs are multipliers of the nominal values, in the order of `_case`:
# emissivity, enclosure temperature, bottom temperature, source, conductivity.
# The objective is a region mean, f ~ 4e2 K, so the solve's noise is
# delta_f ~ 64 kappa eps |f| at worst; the measured scatter (a fifth
# difference at a step of 1e-7 divided by its noise gain sqrt(252), over the
# nine objectives) is 4e-14 to 3e-12 K. The fourth-order central difference
# errs by h^4 |f5| / 30 + 1.5 delta_f / h, smallest at h_opt = (delta_f /
# |f5|)^(1/5); |f5| measured by a fifth difference at a step of 0.1 over 0.1^5:
# 60 to 4e2 K for the emissivity, bottom temperature and conductivity (h_opt
# 7e-4 to 2e-3), 30 to 1.6e4 K for the enclosure temperature (4e-4 to 2.5e-3;
# the uniform slab's enclosure sits at 600 K, where the radiated flux is
# steep), and 3e-5 to 9e-5 K for the source (the slab is nearly linear in it:
# 0.03). The gate (1e-6 relative) is far above the optimum's error; each step
# sits at 5 to 10 times h_opt of its input where both errors are below 1e-8
# relative. Measured relative error of the gradient against the difference
# (step, half step), mixed slab, "both": emissivity 4.6e-9, 2.9e-10;
# enclosure 4.8e-10, 5.4e-11; bottom 4.4e-10, 2.7e-11; source 2.3e-11,
# 3.2e-12; conductivity 7.1e-9, 4.1e-10 (truncation: the half step is 16
# times better). Through ElectroThermal the same, to the digit.
STEPS = (0.01, 0.005, 0.01, 0.1, 0.01)


@pytest.mark.parametrize("uniform", [True, False], ids=["uniform", "mixed"])
@pytest.mark.parametrize("output", OUTPUTS)
def test_radiation_gradients_match_a_difference(slab, uniform, output):
    def objective(x):
        model, problem = _case(slab, x, uniform=uniform)
        return _read(gfem.solve(model, problem, options=_direct(1)), output)

    _check(objective, jnp.ones(5), STEPS, np.random.default_rng(1))


@pytest.mark.parametrize("output", ["rise", "both"])
def test_a_second_order_radiating_solve_matches_a_difference(slab, output):
    def objective(x):
        model, problem = _case(slab, x, uniform=False)
        return _read(gfem.solve(model, problem, options=_direct(2)), output)

    _check(objective, jnp.ones(5), STEPS, np.random.default_rng(2))


def test_a_radiation_beside_a_convection_matches_a_difference(slab):
    def objective(x):
        model, problem = _case(slab, x, uniform=False, convection=True)
        return _read(gfem.solve(model, problem, options=_direct(1)), "both")

    _check(objective, jnp.ones(5), STEPS, np.random.default_rng(3))


def test_a_law_parameter_beside_a_radiation_matches_a_difference(slab):
    # a power law: value, exponent and reference temperature are multipliers
    def law(p):
        return gfem.TemperatureLaw.power(
            K * p[0], -0.3 * p[1], reference_temperature=300.0 * p[2]
        )

    def objective(p):
        model, problem = _case(slab, jnp.ones(6), uniform=False, law=lambda _: law(p))
        return _read(gfem.solve(model, problem, options=_direct(1)), "both")

    _check(objective, jnp.ones(3), (0.01, 0.05, 0.01), np.random.default_rng(4))


def test_a_jitted_radiation_gradient_matches_the_eager_one(slab):
    def objective(x):
        model, problem = _case(slab, x, uniform=False)
        return _read(gfem.solve(model, problem, options=_direct(1)), "both")

    x = jnp.ones(5)
    eager = np.asarray(jax.grad(objective)(x))
    jitted = np.asarray(jax.jit(jax.grad(objective))(x))
    # the same operations on the same data: the two solves differ by the
    # run-dependent order of threaded sums only (one thread here)
    np.testing.assert_allclose(jitted, eager, rtol=1e-12, atol=0)


def test_a_vmapped_radiation_solve_matches_the_loop(slab):
    def objective(x):
        model, problem = _case(slab, x, uniform=False)
        return _read(gfem.solve(model, problem, options=_direct(1)), "both")

    xs = jnp.stack([jnp.ones(5), jnp.ones(5).at[0].set(1.2)])
    looped = np.array([float(objective(x)) for x in xs])
    mapped = np.asarray(jax.vmap(objective)(xs))
    np.testing.assert_allclose(mapped, looped, rtol=1e-12, atol=0)


# --- R7: ElectroThermal ----------------------------------------------------------

#: Conductivity (S/m) and drive (V): the Joule density sigma (V / L)^2 is Q.
SIGMA_E, VOLTS = 50.0, 1.0
TERMINALS = {"a": "bottom"}


def _electro_model(mesh, emissivity=EMISSIVITY, ambient=T_INF):
    material = gfem.Material(eps_r=1.0, conductivity=SIGMA_E, thermal_conductivity=K)
    return gfem.Model(
        mesh,
        materials={"bar": material},
        boundaries=[
            gfem.FixedTemperature("bottom", temperature=T_B),
            gfem.Radiation("top", emissivity=emissivity, ambient=ambient),
        ],
    )


def test_electro_thermal_with_a_radiation_is_the_chain(slab):
    model = _electro_model(slab)
    got = gfem.solve(
        model, gfem.ElectroThermal(TERMINALS, "top", voltage=VOLTS), options=_direct(1)
    )
    dc = gfem.solve(model, gfem.DCConduction(TERMINALS, "top"), options=_direct(1))
    heat = gfem.joule_heating(dc, voltage=VOLTS)
    want = gfem.solve(model, gfem.SteadyThermal(heat), options=_direct(1))
    scale = float(np.abs(np.asarray(want.temperature.coefficients)).max())
    # The block Newton and the chain solve the same linear systems (the potential
    # rows do not depend on T), so they differ by kappa * eps of each solve plus
    # the 64-ulp residual floor each Newton stops at: kappa * 64 eps * scale,
    # doubled because the Joule load is quadratic in the potential.
    bound = 2 * _newton_floor(model, 1, scale)
    for field in ("temperature", "rise"):
        a = np.asarray(getattr(got, field).coefficients)
        b = np.asarray(getattr(want, field).coefficients)
        assert np.abs(a - b).max() <= bound
    assert float(np.asarray(got.rise.coefficients).max()) > 1.0


def test_an_electro_thermal_emissivity_gradient_matches_a_difference(slab):
    def objective(x):
        model = _electro_model(slab, 0.5 * x[0], T_INF * x[1])
        result = gfem.solve(
            model,
            gfem.ElectroThermal(TERMINALS, "top", voltage=VOLTS),
            options=_direct(1),
        )
        return _read(result, "both")

    x = jnp.ones(2)
    assert np.abs(np.asarray(jax.grad(objective)(x))).min() > 0.1
    # emissivity and enclosure temperature: delta_f and f5 as for the
    # SteadyThermal slab (the potential rows add no nonlinearity in T for a
    # constant conductivity), h_opt about 1e-3; steps 0.01 and 0.005
    _check(objective, x, (0.01, 0.005), np.random.default_rng(5))


# --- the job file -----------------------------------------------------------------


def test_a_radiation_survives_a_job_file(slab, tmp_path):
    model = _model(
        slab,
        gfem.Radiation("top", emissivity=0.37, ambient=288.0),
        gfem.Convection("top", coefficient=3.0, ambient=290.0),
    )
    job = gfem.Job(model, gfem.SteadyThermal(), _direct(1))
    back = gfem.Job.from_json(job.to_json(tmp_path / "job.json"))
    assert back.model.boundaries[1] == gfem.Radiation(
        "top", emissivity=0.37, ambient=288.0
    )
    assert back.model.boundaries == model.boundaries
