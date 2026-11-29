"""The drift-diffusion inputs: mobility, doping, material rows, contacts, problem.

Fixture for the contacts (see test_model.py): "sub" holds a dielectric entity
and a conductor entity whose shell is "metal_xy" + "metal_z"; "air" sits on
top; "air__sub" is their interface; "sub__None" and "air__None" are the
exterior.
"""

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import erfc as scipy_erfc

import gfem
from gfem import materials, semiconductor

DATA = Path(__file__).parent / "data"
N_GRID = np.array([1e21, 1e23, 1e25])  # 1/m^3: 1e15, 1e17, 1e19 cm^-3

# Round-off of a handful of double-precision operations is ~1e-15 relative;
# the closed forms below evaluate the same formula in cm units and convert, a
# different operation order, so 1e-12 leaves three orders of margin.
RTOL = 1e-12


def _masetti(n_cm3, params):
    """The Masetti form in cm units (cm^2/(V s), cm^-3), as gsim writes it."""
    mu_max, mu_min1, mu_min2, mu_1, p_c, c_r, c_s, alpha, beta = params
    return (
        mu_min1 * np.exp(-p_c / n_cm3)
        + (mu_max - mu_min2) / (1 + (n_cm3 / c_r) ** alpha)
        - mu_1 / (1 + (c_s / n_cm3) ** beta)
    )


# gsim's MobilityModel.masetti_silicon, cm units: electrons (As), holes (B)
MASETTI_N = (1417.0, 52.2, 52.2, 43.4, 0.0, 9.68e16, 3.43e20, 0.680, 2.0)
MASETTI_P = (470.5, 44.9, 0.0, 29.0, 9.23e16, 2.23e17, 6.10e20, 0.719, 2.0)
# Caughey-Thomas 1967 silicon: mu_min + (mu_max - mu_min) / (1 + (N/Nref)^a)
CT_N = (1330.0, 65.0, 65.0, 0.0, 0.0, 8.5e16, 1e20, 0.72, 2.0)
CT_P = (495.0, 47.7, 47.7, 0.0, 0.0, 6.3e16, 1e20, 0.76, 2.0)


@pytest.mark.parametrize(
    ("factory", "electrons", "holes"),
    [
        (semiconductor.Mobility.masetti_silicon, MASETTI_N, MASETTI_P),
        (semiconductor.Mobility.caughey_thomas_silicon, CT_N, CT_P),
    ],
)
def test_the_silicon_mobilities_match_their_closed_forms(factory, electrons, holes):
    law = factory()
    for method, params in ((law.electrons, electrons), (law.holes, holes)):
        want = 1e-4 * _masetti(N_GRID * 1e-6, params)
        np.testing.assert_allclose(method(N_GRID), want, rtol=RTOL)
        # jit traces the same operations, so it agrees to round-off as well
        np.testing.assert_allclose(jax.jit(method)(N_GRID), want, rtol=RTOL)


def test_a_constant_mobility_does_not_depend_on_doping():
    law = semiconductor.Mobility.constant(0.14, 0.045)
    np.testing.assert_allclose(law.electrons(N_GRID), 0.14, rtol=RTOL)
    np.testing.assert_allclose(jax.jit(law.holes)(N_GRID), 0.045, rtol=RTOL)


def test_saturation_is_an_option_of_the_silicon_presets():
    assert semiconductor.Mobility.masetti_silicon().saturation_velocity is None
    on = semiconductor.Mobility.masetti_silicon(saturation=True)
    assert on.saturation_velocity == (1.07e5, 8.34e4)
    assert on.saturation_exponent == (1.109, 1.213)
    ct = semiconductor.Mobility.caughey_thomas_silicon(saturation=True)
    assert ct.saturation_velocity == (1.07e5, 8.34e4)


def test_a_mobility_is_a_pytree_of_numbers_and_refuses_bad_parameters():
    law = semiconductor.Mobility.masetti_silicon()
    leaves, treedef = jax.tree_util.tree_flatten(law)
    assert all(isinstance(x, float) for x in leaves)
    assert jax.tree_util.tree_unflatten(treedef, leaves) == law
    with pytest.raises(ValueError, match="pair"):
        semiconductor.Mobility(mu_max=0.14)
    with pytest.raises(ValueError, match="mu_max"):
        semiconductor.Mobility(mu_max=(-0.1, 0.1))


# --- doping ---------------------------------------------------------------------

X = np.linspace(-2e-6, 2e-6, 9)


def _line(y):
    """Points along x at one height."""
    return np.stack([X, np.full_like(X, y)], axis=1)


def test_a_uniform_window_is_the_density_inside_and_zero_outside():
    doping = gfem.Doping.uniform(
        "si", dopant="donor", density=5e23, window=((-1e-6, 1e-6), (None, 3e-7))
    )
    pts = np.array([[0.0, 0.0], [-1e-6, 3e-7], [1.5e-6, 0.0], [0.0, 4e-7], [0.0, -9.0]])
    np.testing.assert_array_equal(doping.density(pts), [5e23, 5e23, 0.0, 0.0, 5e23])
    whole = gfem.Doping.uniform(("a", "b"), dopant="acceptor", density=1e24)
    assert whole.regions == ("a", "b")
    np.testing.assert_array_equal(whole.density(pts), np.full(5, 1e24))


def test_an_implant_is_gaussian_in_depth_below_its_surface():
    peak, rp, dr, surface = 1e25, 100e-9, 40e-9, 220e-9
    doping = gfem.Doping.implant(
        "si", dopant="donor", peak=peak, depth=rp, straggle=dr, surface=surface
    )
    y = np.array([surface - rp, surface - rp - dr, surface - rp + dr])
    got = doping.density(np.stack([np.zeros(3), y], axis=1))
    want = np.array([peak, peak * np.exp(-0.5), peak * np.exp(-0.5)])
    np.testing.assert_allclose(got, want, rtol=RTOL)
    # above the surface (d < 0) the profile is zero
    assert float(doping.density(np.array([[0.0, surface + 1e-9]]))[0]) == 0.0


def test_a_dose_gives_the_peak_of_a_gaussian_of_that_area():
    dose, dr = 1e18, 40e-9  # 1e14 cm^-2
    doping = gfem.Doping.implant(
        "si", dopant="acceptor", dose=dose, depth=1e-7, straggle=dr, surface=0.0
    )
    peak = dose / (np.sqrt(2 * np.pi) * dr)
    np.testing.assert_allclose(doping.amplitude, peak, rtol=RTOL)
    got = doping.density(np.array([[0.0, -1e-7]]))
    np.testing.assert_allclose(got, [peak], rtol=RTOL)


def test_a_lateral_straggle_halves_the_density_at_the_window_edge():
    peak, rp, surface = 1e25, 1e-7, 0.0
    kwargs = {"dopant": "donor", "peak": peak, "depth": rp, "straggle": 4e-8}
    soft = gfem.Doping.implant(
        "si", **kwargs, surface=surface, window=(0.0, 2e-6), lateral_straggle=1e-7
    )
    hard = gfem.Doping.implant("si", **kwargs, surface=surface, window=(0.0, 2e-6))
    y = surface - rp
    # the far edge is 20 straggles away: erfc(14) ~ 1e-86, below any rtol
    edge = np.array([[0.0, y]])
    np.testing.assert_allclose(soft.density(edge), [peak / 2], rtol=RTOL)
    # lateral_straggle 0 is the hard window: full density on the edge, none out
    np.testing.assert_allclose(hard.density(edge), [peak], rtol=RTOL)
    assert float(hard.density(np.array([[-1e-9, y]]))[0]) == 0.0
    # one lateral straggle inside the edge: erfc form of the Gaussian edge
    inside = np.array([[1e-7, y]])
    want = peak * 0.5 * scipy_erfc(-1 / np.sqrt(2))
    np.testing.assert_allclose(soft.density(inside), [want], rtol=RTOL)


def test_a_diffusion_is_the_complementary_error_function_of_depth():
    ns, length, surface = 3e25, 80e-9, 220e-9
    doping = gfem.Doping.diffusion(
        "si",
        dopant="donor",
        surface_density=ns,
        diffusion_length=length,
        surface=surface,
    )
    y = surface - np.array([0.0, 40e-9, 160e-9])
    got = doping.density(np.stack([np.zeros(3), y], axis=1))
    want = ns * scipy_erfc(np.array([0.0, 0.5, 2.0]))
    np.testing.assert_allclose(got, want, rtol=RTOL)


def test_a_function_profile_returns_the_callables_values():
    doping = gfem.Doping.function(
        "si", lambda p: 1e24 * (1 + jnp.sin(p[:, 0] * 1e6)), dopant="acceptor"
    )
    pts = _line(0.0)
    np.testing.assert_allclose(
        doping.density(pts), 1e24 * (1 + np.sin(X * 1e6)), rtol=RTOL
    )


def test_the_gradient_of_an_implant_matches_its_analytic_derivative():
    surface, y = 220e-9, np.linspace(0.0, 2.0e-7, 7)  # all below the surface (d > 0)
    pts = np.stack([np.zeros_like(y), y], axis=1)
    d = surface - y

    def total(peak, depth, straggle):
        doping = gfem.Doping.implant(
            "si",
            dopant="donor",
            peak=peak,
            depth=depth,
            straggle=straggle,
            surface=surface,
        )
        return jnp.sum(doping.density(pts))

    peak, rp, dr = 1e25, 100e-9, 40e-9
    got = jax.grad(total, argnums=(0, 1, 2))(peak, rp, dr)
    n = peak * np.exp(-((d - rp) ** 2) / (2 * dr**2))
    # same formula in a different operation order: round-off ~1e-15 per term,
    # summed over 7 points; the derivative factors are O(1..10) so 1e-10 holds
    want = (
        n.sum() / peak,
        (n * (d - rp) / dr**2).sum(),
        (n * (d - rp) ** 2 / dr**3).sum(),
    )
    np.testing.assert_allclose(got, want, rtol=1e-10)


# --- refusals -------------------------------------------------------------------


def test_a_density_typed_in_cm3_is_refused_with_the_conversion():
    with pytest.raises(ValueError, match="cm"):
        gfem.Doping.uniform("si", dopant="donor", density=1e17)
    with pytest.raises(ValueError, match="cm"):
        gfem.Doping.implant(
            "si", dopant="donor", peak=1e18, depth=1e-7, straggle=4e-8, surface=0.0
        )
    with pytest.raises(ValueError, match="cm"):
        gfem.Doping.diffusion(
            "si",
            dopant="donor",
            surface_density=1e18,
            diffusion_length=1e-7,
            surface=0.0,
        )
    # a dose that implies a peak below the floor
    with pytest.raises(ValueError, match="cm"):
        gfem.Doping.implant(
            "si", dopant="donor", dose=1e10, depth=1e-7, straggle=4e-8, surface=0.0
        )
    # the floor itself is accepted
    gfem.Doping.uniform("si", dopant="donor", density=1e19)


def test_an_implant_takes_exactly_one_of_peak_and_dose():
    base = {"dopant": "donor", "depth": 1e-7, "straggle": 4e-8, "surface": 0.0}
    with pytest.raises(ValueError, match="exactly one of peak"):
        gfem.Doping.implant("si", peak=1e24, dose=1e18, **base)
    with pytest.raises(ValueError, match="exactly one of peak"):
        gfem.Doping.implant("si", **base)


def test_an_unknown_dopant_is_refused():
    with pytest.raises(ValueError, match="'donor' or 'acceptor'"):
        gfem.Doping.uniform("si", dopant="boron", density=1e24)


def test_a_per_element_mobility_is_refused_and_points_to_the_law():
    law = semiconductor.Mobility.masetti_silicon()
    # a Mobility cannot be built with arrays: break its leaves through the pytree
    per_element = jax.tree_util.tree_map(lambda x: jnp.full(4, x), law)
    with pytest.raises(ValueError, match="whole region"):
        gfem.MaterialField(mobility=per_element)
    whole = gfem.MaterialField(mobility=law)
    assert whole.mobility is law
    assert "mobility" in whole.properties


def test_a_field_does_not_blend_or_copy_a_mobility():
    si = materials.silicon_static()
    with pytest.raises(ValueError, match="mobility"):
        gfem.MaterialField.uniform("si", si)
    with pytest.raises(ValueError, match="mobility"):
        gfem.MaterialField.interpolate(jnp.array([0.5]), si, gfem.Material(eps_r=3.9))


@pytest.mark.parametrize(
    "bad",
    [
        {"intrinsic_carrier_density": 0.0},
        {"electron_lifetime": -1e-6},
        {"hole_lifetime": 0.0},
        {"electron_auger_coefficient": -1e-43},
        {"hole_auger_coefficient": -1e-43},
        {"intrinsic_level": -0.5},
    ],
)
def test_a_semiconductor_row_outside_its_range_is_refused(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        gfem.Material(eps_r=11.7, **bad)
    # the same checks run on a field
    with pytest.raises(ValueError, match=next(iter(bad))):
        gfem.MaterialField(**{k: jnp.array([v]) for k, v in bad.items()})


def test_the_rows_that_may_be_zero_or_any_sign_are_accepted():
    gfem.Material(
        trap_level=-0.3,
        electron_affinity=-1.0,
        electron_auger_coefficient=0.0,
        hole_auger_coefficient=0.0,
    )


def test_a_mobility_must_be_a_mobility():
    with pytest.raises(TypeError, match="Mobility"):
        gfem.Material(mobility=(0.14, 0.045))


def test_a_traced_mobility_in_a_material_points_to_the_remedy():
    def build(scale):
        return gfem.Material(
            mobility=semiconductor.Mobility.constant(scale, 0.045)
        ).mobility.mu_max[0]

    with pytest.raises(gfem.NonDifferentiableError, match="fixed constants"):
        jax.grad(build)(0.14)


# --- the problem ----------------------------------------------------------------

DONOR = gfem.Doping.uniform("si", dopant="donor", density=1e24)


def test_the_problem_takes_one_doping_or_a_sequence_of_them():
    one = gfem.DriftDiffusion(DONOR)
    assert one.doping == (DONOR,)
    two = gfem.DriftDiffusion([DONOR, DONOR])
    assert len(two.doping) == 2
    assert gfem.DriftDiffusion([]).doping == ()
    with pytest.raises(TypeError, match=r"gfem\.Doping"):
        gfem.DriftDiffusion(1e24)
    with pytest.raises(TypeError, match=r"gfem\.Doping"):
        gfem.DriftDiffusion([DONOR, "donor"])


def test_the_bias_is_a_voltage_per_point_and_a_scalar_broadcasts():
    problem = gfem.DriftDiffusion(DONOR, bias={"anode": [0.0, -1.0, -2.0], "gate": 0.5})
    assert problem.bias == (("anode", (0.0, -1.0, -2.0)), ("gate", (0.5, 0.5, 0.5)))
    assert problem.n_points == 3
    scalar = gfem.DriftDiffusion(DONOR, bias={"anode": -1.0})
    assert scalar.bias == (("anode", (-1.0,)),)
    equilibrium = gfem.DriftDiffusion(DONOR)
    assert equilibrium.bias == ()
    assert equilibrium.n_points == 1


def test_bias_sequences_of_different_lengths_are_refused():
    with pytest.raises(ValueError, match="one length"):
        gfem.DriftDiffusion(DONOR, bias={"a": [0.0, 1.0], "b": [0.0, 1.0, 2.0]})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), [0.0, float("-inf")]])
def test_a_non_finite_bias_is_refused(value):
    with pytest.raises(ValueError, match="finite"):
        gfem.DriftDiffusion(DONOR, bias={"a": value})


def test_an_empty_bias_sequence_and_a_bad_frequency_are_refused():
    with pytest.raises(ValueError, match="non-empty"):
        gfem.DriftDiffusion(DONOR, bias={"a": []})
    with pytest.raises(ValueError, match="frequencies"):
        gfem.DriftDiffusion(DONOR, bias={"a": 0.0}, frequencies=[0.0])
    assert gfem.DriftDiffusion(DONOR, frequencies=[1e9]).frequencies == (1e9,)


def test_the_problem_is_frozen_and_round_trips_through_the_pytree():
    problem = gfem.DriftDiffusion(DONOR, bias={"a": [0.0, -1.0]}, frequencies=[1e9])
    with pytest.raises(dataclasses.FrozenInstanceError):
        problem.doping = ()  # ty: ignore[invalid-assignment]
    leaves, treedef = jax.tree_util.tree_flatten(problem)
    again = jax.tree_util.tree_unflatten(treedef, leaves)
    assert type(again) is gfem.DriftDiffusion
    assert again.bias == problem.bias
    assert again.frequencies == problem.frequencies
    assert again.doping[0].density(np.array([[0.0, 0.0]])) == 1e24
    # the doping amplitude and the voltages are leaves, so jax.grad reaches them
    assert 1e24 in leaves


def test_the_problem_names_its_physics_and_has_no_solve_yet():
    assert gfem.DriftDiffusion._physics == "semiconductor"
    from gfem._domain import physics_of

    assert physics_of(gfem.DriftDiffusion(DONOR)) == "semiconductor"
    assert physics_of(gfem.Ohmic("a")) == "semiconductor"


# --- the silicon preset ---------------------------------------------------------


def test_silicon_static_holds_the_published_values():
    si = materials.silicon_static()
    assert si.eps_r == 11.7
    assert si.intrinsic_carrier_density == 9.65e15
    assert si.electron_auger_coefficient == 2.8e-43
    assert si.hole_auger_coefficient == 0.99e-43
    assert si.electron_affinity == 4.05
    assert si.intrinsic_level == 0.561
    assert si.mobility == semiconductor.Mobility.masetti_silicon()
    # no default lifetime, no default saturation
    assert si.electron_lifetime is None
    assert si.hole_lifetime is None
    assert si.mobility.saturation_velocity is None


def test_the_lifetimes_and_saturation_switch_their_values_on():
    si = materials.silicon_static(lifetimes=(1e-6, 2e-6), saturation=True)
    assert (si.electron_lifetime, si.hole_lifetime) == (1e-6, 2e-6)
    assert si.mobility == semiconductor.Mobility.masetti_silicon(saturation=True)
    with pytest.raises(ValueError, match="lifetimes"):
        materials.silicon_static(lifetimes=1e-6)
    with pytest.raises(ValueError, match="electron_lifetime"):
        materials.silicon_static(lifetimes=(0.0, 1e-6))


# --- the contacts at Model build ------------------------------------------------

SI = materials.silicon_static()
AIR = gfem.Material(name="air")
METAL = gfem.enclosed_by("metal_xy", "metal_z")


@pytest.fixture(scope="module")
def mesh():
    return gfem.Mesh.from_gmsh(DATA / "two_box_msh22.msh")


def _model(mesh, boundaries, **kwargs):
    kwargs.setdefault("excluded", {"em": (METAL,), "semiconductor": ["air"]})
    return gfem.Model(
        mesh, materials={"sub": SI, "air": AIR}, boundaries=boundaries, **kwargs
    )


def test_contacts_on_the_carrier_domain_and_a_gate_on_the_insulator_build(mesh):
    model = _model(
        mesh,
        [
            gfem.Ohmic("sub__None"),
            gfem.Schottky("air__sub", barrier=0.7),
            gfem.Gate("air__None", work_function=4.1),
        ],
    )
    assert model.excluded_from("semiconductor") == ("air",)
    assert model.excluded_from("em") == (METAL,)
    assert "excluded (semiconductor)" in repr(model)


def test_an_ohmic_or_schottky_must_touch_the_carrier_domain(mesh):
    with pytest.raises(ValueError, match="air__None"):
        _model(mesh, [gfem.Ohmic("air__None")])
    with pytest.raises(ValueError, match="air__None"):
        _model(mesh, [gfem.Schottky("air__None", barrier=0.7)])


def test_a_gate_must_not_touch_a_carrier_region(mesh):
    with pytest.raises(ValueError, match="sub__None"):
        _model(mesh, [gfem.Gate("sub__None", work_function=4.1)])
    # with nothing excluded from the carriers, the insulator carries them too
    with pytest.raises(ValueError, match="air__None"):
        _model(mesh, [gfem.Gate("air__None", work_function=4.1)], excluded={})


def test_two_contacts_on_one_surface_are_refused(mesh):
    with pytest.raises(ValueError, match="sub__None"):
        _model(mesh, [gfem.Ohmic("sub__None"), gfem.Schottky("sub__None", barrier=0.7)])
    with pytest.raises(ValueError, match="sub__None"):
        _model(mesh, [gfem.Ohmic("sub__None"), gfem.Ohmic("sub__None")])


def test_a_contact_may_share_a_surface_with_another_physics(mesh):
    model = _model(mesh, [gfem.Ohmic("sub__None"), gfem.PEC("sub__None")])
    assert len(model.boundaries) == 2


def test_the_contacts_check_their_values():
    with pytest.raises(ValueError, match="barrier"):
        gfem.Schottky("a", barrier=float("nan"))
    with pytest.raises(ValueError, match="velocity"):
        gfem.Schottky("a", barrier=0.7, velocity=(1e4, -1.0))
    with pytest.raises(ValueError, match="work_function"):
        gfem.Gate("a", work_function=float("inf"))
    with pytest.raises(TypeError, match="surface"):
        gfem.Ohmic(3)
    assert gfem.Schottky("a", barrier=0.7, velocity=(2e4, 5e3)).velocity == (2e4, 5e3)
