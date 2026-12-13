"""Metal-dielectric density blends: the index scheme and law ends.

`MaterialField.interpolate(..., scheme="index")` blends n - i kappa
linearly, eps = ((1 - rho) N_void + rho N_solid)^2. With a permittivity law at
either end the field holds the density as its leaf and the ends as fixed
data, and the driven operator reads the blend at each frequency. Here: the
field's construction, the driven forward against a constant per-element
permittivity at one frequency, and the paths that refuse a blend. The
finite-difference cells of the density gradient are cells D11 and D12 of the
gradient matrix (tests/verification/test_gradient_matrix.py, input
``"blend"``).

The line is a 10 x 2 x 1 mm parallel-plate line with lumped ports at both
ends; its 2 mm "core" (x in [4, 6]) holds the blend.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm

import gfem

GHZ = 1e9
OPTIONS = gfem.SolverOptions(linear_solver="direct")

#: A gold-like Drude metal at microwave frequencies: eps = -14.4 - 3.1j at 5 GHz.
METAL = gfem.Material(
    eps_r=gfem.PermittivityLaw(
        eps_inf=1.0,
        terms=[gfem.Drude(plasma_frequency=20 * GHZ, damping=1 * GHZ)],
    )
)
DIELECTRIC = gfem.Material(eps_r=2.0)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("line") / "line.msh"
    sm.write_msh22(path, sm.strip_line(10.0, 2.0, 1.0, (10, 1, 1), core=(4.0, 6.0)))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _line(mesh, core, *, boundaries=(), ports=None):
    return gfem.Model(
        mesh,
        materials={"dielectric": gfem.Material(eps_r=4.0), "core": core},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top"), *boundaries],
        ports=ports
        or [
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )


def _rho(mesh):
    n = len(mesh.elements("core"))
    return np.random.default_rng(3).uniform(0.2, 0.8, n)


# --- the field -------------------------------------------------------------------


def test_index_blend_of_two_constant_materials_blends_the_refractive_index():
    # n = 2 and n = 3: halfway, n = 2.5 and eps = 6.25
    field = gfem.MaterialField.interpolate(
        jnp.array([0.0, 0.5, 1.0]),
        gfem.Material(eps_r=4.0),
        gfem.Material(eps_r=9.0),
        scheme="index",
    )
    np.testing.assert_allclose(np.asarray(field.eps_r), [4.0, 6.25, 9.0], rtol=1e-14)
    assert field.blend is None


def test_index_blend_of_lossy_constants_is_complex_with_negative_imaginary_part():
    field = gfem.MaterialField.interpolate(
        jnp.array([0.5]),
        gfem.Material(eps_r=1.0),
        gfem.Material(eps_r=4.0, tan_delta=0.5, conductivity=2.0),
        scheme="index",
    )
    n_b = np.sqrt(4.0 * (1 - 0.5j))
    np.testing.assert_allclose(np.asarray(field.eps_r), [((1 + n_b) / 2) ** 2])
    assert field.tan_delta is None
    # the other properties blend linearly in rho
    np.testing.assert_allclose(np.asarray(field.conductivity), [1.0])


def test_a_law_end_gives_a_blend_that_holds_the_density_as_a_leaf():
    rho = jnp.array([0.2, 0.7])
    field = gfem.MaterialField.interpolate(rho, DIELECTRIC, METAL, scheme="index")
    assert field.eps_r is None
    assert field.n_elements == 2
    assert field.blend_ends.solid is METAL.eps_r
    assert field.blend_ends.void == 2.0
    np.testing.assert_array_equal(np.asarray(field.blend), np.asarray(rho))
    assert any(leaf is field.blend for leaf in jax.tree.leaves(field))
    assert "blend 'index'" in repr(field)


@pytest.mark.parametrize("scheme", ["linear", "simp", "ramp"])
def test_a_law_end_is_admitted_under_every_weight_scheme(scheme):
    field = gfem.MaterialField.interpolate(
        jnp.array([0.4]), DIELECTRIC, METAL, scheme=scheme
    )
    assert field.blend_ends.scheme == scheme


def test_a_traced_law_inside_a_blend_raises_with_the_remedy():
    def objective(plasma):
        law = gfem.PermittivityLaw(
            eps_inf=1.0, terms=[gfem.Drude(plasma_frequency=plasma, damping=1e9)]
        )
        field = gfem.MaterialField.interpolate(
            jnp.array([0.5]), DIELECTRIC, gfem.Material(eps_r=law), scheme="index"
        )
        return jnp.sum(field.blend)

    with pytest.raises(
        gfem.NonDifferentiableError,
        match="differentiate the law on a `Material` region",
    ):
        jax.grad(objective)(2e10)


def test_index_refuses_an_anisotropic_end():
    with pytest.raises(ValueError, match="anisotropic"):
        gfem.MaterialField.interpolate(
            jnp.array([0.5]),
            gfem.Material(eps_r=(2.0, 3.0, 4.0)),
            gfem.Material(eps_r=4.0),
            scheme="index",
        )


# --- the driven forward ----------------------------------------------------------


def _eps(end, f):
    return (
        complex(end.eps_r(f))
        if isinstance(end.eps_r, gfem.PermittivityLaw)
        else end.eps_r
    )


@pytest.mark.parametrize("scheme", ["index", "linear", "ramp"])
def test_a_law_blend_solves_as_its_permittivity_at_the_frequency(mesh, scheme):
    # at one frequency the blend is a complex eps per element: its closed form
    f = 5 * GHZ
    rho = _rho(mesh)
    blend = gfem.MaterialField.interpolate(rho, DIELECTRIC, METAL, scheme=scheme)
    ea, eb = _eps(DIELECTRIC, f), _eps(METAL, f)
    if scheme == "index":
        na, nb = np.sqrt(ea), np.sqrt(eb)
        nb = -nb if nb.imag > 0 else nb
        eps = ((1 - rho) * na + rho * nb) ** 2
    else:
        w = rho / (1 + 3.0 * (1 - rho)) if scheme == "ramp" else rho
        eps = (1 - w) * ea + w * eb
    problem = gfem.Driven(frequency=f)
    s = gfem.solve(_line(mesh, blend), problem, options=OPTIONS).s.values
    # Re eps < 0 is no MaterialField value: the reference overrides the mass
    reference = _constant_eps_solve(mesh, eps, problem)
    np.testing.assert_allclose(s, reference, rtol=1e-10, atol=1e-12)


def _constant_eps_solve(mesh, eps, problem):
    """The line with ``eps`` per core element in the mass, through a patched reader."""
    from gfem._engine import dispersion

    core = mesh.elements("core")
    original = dispersion.high_frequency_eps

    def patched(model):
        out = original(model).astype(complex)
        out[core] = eps
        return out

    field = gfem.MaterialField(eps_r=np.full(len(core), 2.0))
    model = _line(mesh, field)
    try:
        dispersion.high_frequency_eps = patched
        return gfem.solve(model, problem, options=OPTIONS).s.values
    finally:
        dispersion.high_frequency_eps = original


# --- the paths that refuse a blend ------------------------------------------------

#: The remedy every refusal of a law blend names.
DRIVEN_ONLY = (
    r"metal-dielectric blend \(MaterialField.interpolate with a permittivity "
    r"law\) is supported by the driven problem \(gfem.Driven, uniform or adaptive "
    r"sweep\) and the port mode problem \(gfem.PortMode\) only"
)


def _blend(mesh, end=METAL, scheme="index"):
    return gfem.MaterialField.interpolate(_rho(mesh), DIELECTRIC, end, scheme=scheme)


def test_a_blend_off_the_driven_problem_raises(mesh):
    # the port mode reads a blend on a wave port face; the eigenmode problem
    # meets the cross part's branch cuts in complex omega
    problem = gfem.Eigenmode(target=10 * GHZ)
    with pytest.raises(
        NotImplementedError, match=f"'core'.*Eigenmode problem.*{DRIVEN_ONLY}"
    ):
        gfem.solve(_line(mesh, _blend(mesh)), problem, options=OPTIONS)


def test_a_blend_with_a_drude_end_raises_on_electrostatic(mesh):
    problem = gfem.Electrostatic(terminals={"t": "top"}, ground="bottom")
    with pytest.raises(ValueError, match=r"'core' blends .* Drude"):
        gfem.solve(_line(mesh, _blend(mesh)), problem, options=OPTIONS)


def test_a_blend_behind_an_absorbing_face_raises(mesh):
    model = _line(mesh, _blend(mesh), boundaries=[gfem.Absorbing("side")])
    with pytest.raises(
        NotImplementedError, match="Absorbing 'side' lies on region 'core'"
    ):
        gfem.solve(model, gfem.Driven(frequency=5 * GHZ), options=OPTIONS)


def test_a_reader_that_takes_no_frequency_refuses_a_blend(mesh):
    from gfem._engine.coefficients import element_values

    with pytest.raises(NotImplementedError, match="'core'"):
        element_values(_line(mesh, _blend(mesh)), "eps_r")


def test_a_traced_blend_density_refuses_refinement(mesh):
    from gfem._refine import refine_model

    marked = np.zeros(len(mesh.tetrahedra), bool)

    def objective(rho):
        field = gfem.MaterialField.interpolate(rho, DIELECTRIC, METAL, scheme="index")
        refine_model(_line(mesh, field), marked)
        return jnp.sum(rho)

    with pytest.raises(gfem.NonDifferentiableError, match="materials\\['core'\\]"):
        jax.grad(objective)(jnp.asarray(_rho(mesh)))


def test_refinement_copies_a_blend_density_to_the_children(mesh):
    from gfem._refine import refine_model

    marked = np.zeros(len(mesh.tetrahedra), bool)
    marked[mesh.elements("core")[0]] = True
    fine, _ = refine_model(_line(mesh, _blend(mesh)), marked)
    field = fine.materials["core"]
    assert field.n_elements == len(fine.mesh.elements("core"))
    assert set(np.round(np.asarray(field.blend), 12)) == set(np.round(_rho(mesh), 12))


def test_a_frequency_on_a_lossless_pole_of_a_blend_end_raises(mesh):
    lossless = gfem.Material(
        eps_r=gfem.PermittivityLaw(
            eps_inf=2.0,
            terms=[gfem.Lorentz(delta_eps=1.0, resonance_frequency=8 * GHZ, damping=0)],
        )
    )
    model = _line(mesh, _blend(mesh, end=lossless))
    with pytest.raises(ValueError, match="solid end of the blend in region 'core'"):
        gfem.solve(model, gfem.Driven(frequency=8 * GHZ), options=OPTIONS)


def test_the_static_check_refuses_a_blend_with_a_drude_end(mesh):
    # the electrostatic rule's own check, whatever calls it
    from gfem._engine.dispersion import check_static

    with pytest.raises(ValueError, match=r"'core' blends .* Drude"):
        check_static(_line(mesh, _blend(mesh)))


def test_the_static_check_refuses_a_blend_without_a_drude_end_as_unsupported(mesh):
    lossy = gfem.Material(
        eps_r=gfem.PermittivityLaw.djordjevic_sarkar(4.3, 0.02, frequency=1e9)
    )
    from gfem._engine.dispersion import check_static

    with pytest.raises(NotImplementedError, match=f"'core'.*{DRIVEN_ONLY}"):
        check_static(_line(mesh, _blend(mesh, end=lossy)))


@pytest.fixture(scope="module")
def solved_blend(mesh):
    model = _line(mesh, _blend(mesh))
    problem = gfem.Driven(frequency=[5 * GHZ], excite="p1", keep_fields=True)
    return model, gfem.solve(model, problem, options=OPTIONS)


def test_an_error_estimate_of_a_blend_raises_with_the_remedy(solved_blend):
    model, result = solved_blend
    with pytest.raises(
        NotImplementedError, match=f"'core'.*error_estimate.*{DRIVEN_ONLY}"
    ):
        gfem.error_estimate(result, gfem.FieldEstimator(), model=model)


def test_the_electric_energy_of_a_blend_raises_with_the_remedy(solved_blend):
    model, result = solved_blend
    with pytest.raises(
        NotImplementedError, match=f"'core'.*electric_energy.*{DRIVEN_ONLY}"
    ):
        gfem.electric_energy(result.e_field(5 * GHZ), model=model)


@pytest.mark.parametrize(
    "estimator",
    [gfem.FieldEstimator(), gfem.QuantityEstimator(s=("p2", "p1"))],
    ids=["field", "s"],
)
def test_mesh_refinement_of_a_blend_raises_before_any_solve(
    mesh, monkeypatch, estimator
):
    def solve(*_args, **_kwargs):
        raise AssertionError("refine_mesh solved before refusing")

    monkeypatch.setattr("gfem.refinement._solve", solve)
    with pytest.raises(
        NotImplementedError, match=f"'core'.*refine_mesh.*{DRIVEN_ONLY}"
    ):
        gfem.refine_mesh(
            _line(mesh, _blend(mesh)),
            gfem.Driven(frequency=[5 * GHZ]),
            estimator=estimator,
        )


def test_a_reader_that_takes_no_frequency_names_the_remedy(mesh):
    from gfem._engine.coefficients import lossy_eps

    with pytest.raises(NotImplementedError, match=f"'core'.*{DRIVEN_ONLY}") as err:
        lossy_eps(_line(mesh, _blend(mesh)))
    assert "internal" not in str(err.value)


# --- serialization and the density's range -----------------------------------------


@pytest.mark.parametrize(
    ("void", "solid", "scheme"),
    [
        (gfem.Material(eps_r=3.0, tan_delta=0.01), METAL, "ramp"),
        (METAL, gfem.Material(eps_r=3.0, tan_delta=0.01), "index"),
    ],
    ids=["constant-void", "law-void"],
)
def test_a_job_with_a_law_blend_round_trips(mesh, tmp_path, void, solid, scheme):
    blend = gfem.MaterialField.interpolate(_rho(mesh), void, solid, scheme=scheme)
    model = _line(mesh, blend)
    job = gfem.Job(model, gfem.Driven(frequency=[5 * GHZ]))
    back = gfem.Job.from_json(job.to_json(tmp_path / "job.json"))
    core = back.model.materials["core"]
    assert core.blend_ends == blend.blend_ends
    np.testing.assert_array_equal(np.asarray(core.blend), _rho(mesh))


@pytest.mark.parametrize("value", [1.2, -0.1])
@pytest.mark.parametrize("scheme", ["index", "linear", "simp"])
def test_a_blend_density_outside_0_1_raises(mesh, value, scheme):
    rho = _rho(mesh)
    rho[0] = value
    with pytest.raises(ValueError, match=r"blend.*\[0, 1\]"):
        gfem.MaterialField.interpolate(rho, DIELECTRIC, METAL, scheme=scheme)


@pytest.mark.parametrize("value", [1.2, -0.1])
def test_a_traced_blend_density_outside_0_1_raises_naming_the_region(mesh, value):
    rho = _rho(mesh)
    rho[0] = value

    def objective(r):
        field = gfem.MaterialField.interpolate(r, DIELECTRIC, METAL, scheme="linear")
        problem = gfem.Driven(frequency=[5 * GHZ])
        s = gfem.solve(_line(mesh, field), problem, options=OPTIONS).s.values
        return jnp.sum(jnp.abs(s) ** 2)

    with pytest.raises(Exception, match=r"blend.*\[0, 1\]") as raised:
        jax.grad(objective)(jnp.asarray(rho))
    assert "region 'core'" in str(raised.value)


# --- the adaptive sweep ------------------------------------------------------------

#: The adaptive greedy's tolerance tau, and the linear solve's 0.1 tau or below.
TAU = 1e-5
ADAPTIVE_OPTIONS = gfem.SolverOptions(
    linear_solver="direct", adaptive_tolerance=TAU, tolerance=1e-9
)
GRID = list(np.linspace(4, 6, 21) * GHZ)


@pytest.mark.parametrize("scheme", ["index", "linear", "simp"])
def test_a_law_blend_sweeps_adaptively_as_the_uniform_sweep_does(mesh, scheme):
    model = _line(mesh, _blend(mesh, scheme=scheme))
    uniform = gfem.solve(model, gfem.Driven(frequency=GRID), options=ADAPTIVE_OPTIONS)
    adaptive = gfem.solve(
        model, gfem.Driven(frequency=GRID, sweep="adaptive"), options=ADAPTIVE_OPTIONS
    )
    err = np.max(np.abs(adaptive.s.values - uniform.s.values))
    # S is a bounded linear read of the field, and the greedy keeps the field's
    # error within 1e2 tau (the adaptive sweep's field bound), relative to the
    # largest S. Measured <= 4e-13: this short line's basis spans the whole
    # band, so the test guards the admission and the pieces' wiring, not the
    # reduction's accuracy.
    assert err <= 1e2 * TAU * np.max(np.abs(uniform.s.values))
    assert len(adaptive.sweep.sampled_frequencies) < len(GRID)


def test_a_blend_end_resonance_in_the_band_seeds_the_adaptive_sweep(mesh):
    from gfem._engine.dispersion import resonance_seeds

    def lorentz(f0):
        return gfem.Material(
            eps_r=gfem.PermittivityLaw(
                eps_inf=3.0,
                terms=[
                    gfem.Lorentz(
                        delta_eps=2.0, resonance_frequency=f0, damping=0.2 * GHZ
                    )
                ],
            )
        )

    grid = np.linspace(4, 6, 11) * GHZ  # 0.2 GHz steps
    # a law region with a pole at 4.5 GHz (between grid points 2 and 3), then a
    # blend whose solid end has one at 5.3 GHz (between 6 and 7), in
    # model.materials order
    materials = {
        "dielectric": lorentz(4.5 * GHZ),
        "core": gfem.MaterialField.interpolate(
            _rho(mesh), DIELECTRIC, lorentz(5.3 * GHZ), scheme="index"
        ),
    }
    model = gfem.Model(mesh, materials=materials, boundaries=[gfem.PEC("top")])
    assert resonance_seeds(model, grid) == [2, 3, 6, 7]
    # a pole outside the grid, and constant ends, add none
    out = {**materials, "core": _blend(mesh, end=lorentz(7 * GHZ))}
    assert resonance_seeds(gfem.Model(mesh, materials=out), grid) == [2, 3]
    const = {**materials, "core": _blend(mesh, end=DIELECTRIC)}
    assert resonance_seeds(gfem.Model(mesh, materials=const), grid) == [2, 3]


@pytest.mark.parametrize("scheme", ["index", "linear"])
def test_the_density_gradient_of_a_blend_at_a_sample_is_the_uniform_one(mesh, scheme):
    rho0 = jnp.asarray(_rho(mesh))
    first = gfem.solve(
        _line(mesh, _blend(mesh, scheme=scheme)),
        gfem.Driven(frequency=GRID, sweep="adaptive"),
        options=ADAPTIVE_OPTIONS,
    )
    samples = list(first.sweep.sampled_frequencies)
    k = GRID.index(samples[len(samples) // 2])

    def objective(rho, adaptive):
        field = gfem.MaterialField.interpolate(rho, DIELECTRIC, METAL, scheme=scheme)
        problem = (
            gfem.Driven(frequency=GRID, sweep="adaptive", samples=samples)
            if adaptive
            else gfem.Driven(frequency=GRID)
        )
        s = gfem.solve(_line(mesh, field), problem, options=ADAPTIVE_OPTIONS).s.values
        return jnp.abs(s[k, 1, 0]) ** 2

    ga = np.asarray(jax.grad(lambda r: objective(r, True))(rho0))
    gu = np.asarray(jax.grad(lambda r: objective(r, False))(rho0))
    # At a sample the adjoint loads put the adjoint in the basis, so the two
    # gradients differ by C (eps_u + eps_lambda), each term <= the linear
    # solve's tolerance 1e-9, with C <= 10 and a factor 5 for threaded PARDISO
    # noise: 1e2 * 1e-9 = 1e-7. Measured 3e-14.
    assert np.linalg.norm(ga - gu) <= 1e-7 * np.linalg.norm(gu)


def test_the_heat_of_a_blend_on_an_adaptive_field_is_the_uniform_one(mesh):
    rho0 = jnp.asarray(_rho(mesh))
    first = gfem.solve(
        _line(mesh, _blend(mesh)),
        gfem.Driven(frequency=GRID, sweep="adaptive"),
        options=ADAPTIVE_OPTIONS,
    )
    samples = list(first.sweep.sampled_frequencies)
    f = samples[len(samples) // 2]

    def heat(rho, adaptive):
        field = gfem.MaterialField.interpolate(rho, DIELECTRIC, METAL, scheme="index")
        model = _line(mesh, field)
        kwargs = {"keep_fields": [f], "excite": ["p1"]}
        problem = (
            gfem.Driven(frequency=GRID, sweep="adaptive", samples=samples, **kwargs)
            if adaptive
            else gfem.Driven(frequency=GRID, **kwargs)
        )
        result = gfem.solve(model, problem, options=ADAPTIVE_OPTIONS)
        return gfem.dissipated_power(result.e_field(f, "p1"), model=model)["core"]

    va, ga = jax.value_and_grad(lambda r: heat(r, True))(rho0)
    vu, gu = jax.value_and_grad(lambda r: heat(r, False))(rho0)
    # Same bound as the S gradient: the field at a sample is in the basis, so
    # both differ by C * tolerance (1e-9) with C <= 10 and a factor 5 for
    # threaded PARDISO noise. Measured 1e-14 (value), 1e-13 (gradient).
    assert abs(float(va) - float(vu)) <= 1e-7 * abs(float(vu))
    assert np.linalg.norm(np.asarray(ga) - np.asarray(gu)) <= 1e-7 * np.linalg.norm(
        np.asarray(gu)
    )


# --- the closed form the overlaps read ---------------------------------------------

_LOSSY_LORENTZ = gfem.PermittivityLaw(
    eps_inf=2.5,
    terms=[gfem.Lorentz(delta_eps=1.5, resonance_frequency=30 * GHZ, damping=2 * GHZ)],
)
_PLAIN_LORENTZ = gfem.PermittivityLaw(
    eps_inf=2.0,
    terms=[gfem.Lorentz(delta_eps=2.0, resonance_frequency=40 * GHZ, damping=0.0)],
)
#: A constant end carries its loss as eps (1 - i tan_delta).
_LOSSY_CONSTANT = complex(3.0 * (1 - 0.05j))
_END_PAIRS = {
    "law/law": (_PLAIN_LORENTZ, _LOSSY_LORENTZ),
    "law/const": (_PLAIN_LORENTZ, 4.0 + 0j),
    "const/lossy": (2.0 + 0j, _LOSSY_CONSTANT),
}
_FREQUENCIES = np.array([5 * GHZ, 8 * GHZ, 12 * GHZ])
_DENSITIES = np.array([0.0, 0.1, 0.35, 0.5, 0.8, 1.0])


def _ends(pair, scheme):
    from gfem._materials import Blend

    void, solid = _END_PAIRS[pair]
    return Blend(void=void, solid=solid, scheme=scheme, penalty=3.0)


def _driven_pieces(ends, rho, frequency):
    r"""The driven operator's split: ``mass + sum_p c_p chi_p`` and its slope in rho."""
    from gfem._engine import dispersion

    region = dispersion.BlendRegion(
        "core", ends, np.ones(len(rho), bool), np.asarray(rho, dtype=float)
    )
    mass, d_mass = dispersion.blend_mass(region)
    omega = 2 * np.pi * frequency
    value = mass.astype(complex)
    slope = d_mass.astype(complex)
    for part in dispersion.blend_parts(region):
        value = value + part.c * part.chi(omega)
        slope = slope + part.dc * part.chi(omega)
    return value, slope


@pytest.mark.parametrize("scheme", ["linear", "simp", "ramp", "index"])
@pytest.mark.parametrize("pair", list(_END_PAIRS))
def test_the_closed_form_blend_permittivity_is_the_driven_pieces_sum(pair, scheme):
    from gfem._materials import _blend_permittivity

    ends = _ends(pair, scheme)
    got = np.asarray(_blend_permittivity(ends, jnp.asarray(_DENSITIES), _FREQUENCIES))
    assert got.shape == (len(_FREQUENCIES), len(_DENSITIES))
    for k, f in enumerate(_FREQUENCIES):
        want, _ = _driven_pieces(ends, _DENSITIES, f)
        # both sum a handful of O(1..10) terms (one sqrt, one division per
        # term): round-off is a few 1e-16 relative, the gate 1e-12 leaves
        # three orders of margin
        np.testing.assert_allclose(got[k], want, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("scheme", ["linear", "simp", "ramp", "index"])
def test_the_closed_form_blend_permittivity_of_constant_ends_is_the_numpy_one(scheme):
    from gfem._engine import points
    from gfem._materials import _blend_permittivity

    ends = _ends("const/lossy", scheme)
    got = np.asarray(_blend_permittivity(ends, jnp.asarray(_DENSITIES), _FREQUENCIES))
    want, _ = points.constant_permittivity(ends, _DENSITIES)
    # a constant end does not depend on the frequency: every row is the same
    # NumPy value, up to a few ulp of round-off (gate 1e-12)
    for row in got:
        np.testing.assert_allclose(row, want, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("scheme", ["linear", "simp", "ramp", "index"])
@pytest.mark.parametrize("pair", list(_END_PAIRS))
def test_the_closed_form_blend_slope_is_the_driven_pieces_slope(pair, scheme):
    from gfem._materials import _blend_permittivity

    ends = _ends(pair, scheme)
    rho = jnp.asarray(_DENSITIES)
    for f in _FREQUENCIES:
        _, want = _driven_pieces(ends, _DENSITIES, f)

        def part(rho, f=f, take=jnp.real):
            return jnp.sum(take(_blend_permittivity(ends, rho, np.array([f]))))

        # the sum over elements has the per-element slope as its gradient
        # (each eps depends on its own rho only)
        got = np.asarray(jax.grad(part)(rho)) + 1j * np.asarray(
            jax.grad(lambda r, f=f: part(r, f, jnp.imag))(rho)
        )
        # same operations up to round-off as the value (a few 1e-16 relative)
        # plus one more product by the weight's slope: gate 1e-11
        np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("scheme", ["linear", "simp", "ramp", "index"])
def test_the_jax_blend_weight_is_the_numpy_weight(scheme):
    from gfem._materials import _blend_weight

    ends = _ends("law/const", scheme)
    got = np.asarray(_blend_weight(ends, jnp.asarray(_DENSITIES)))
    # rho for the index scheme; the schemes' powers and quotients differ
    # between NumPy and XLA by a few ulp only
    np.testing.assert_allclose(got, ends.weight(_DENSITIES), rtol=1e-13, atol=1e-15)
