"""A Floquet face over an absorbing half-space medium, against closed forms.

T1: air over absorbing silicon (eps 18.4246 - 0.6242 i), a Floquet face in the
silicon, at 0, 30, 60 and 85 degrees and at conical incidence, TE and TM: the
specular reflection and transmission of the stack, the power the silicon
layer dissipates, and the power balance R + T + A = 1 with every modelled
order declared. T2: a metal half-space, its lossless limit and a Drude law
against the same medium as a constant complex permittivity. T5 also on the
lamellar grating F2 over an absorbing half-space. The cache key, the
frequency workers and every refusal of the absorbing medium close the file.

Each tolerance is 10 times the error measured on the lossless baseline: the
same mesh and order with the silicon's loss set to 0, against its own closed
form (the closed forms are `periodic_cases.fresnel_admittance`).
"""

import dataclasses
import math
import re

import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest

import gfem

F = pc.F1_FREQUENCY
OPTIONS = gfem.SolverOptions(order=3)
#: Absorbing silicon at 1 um, e^{+i omega t}: the loss is a negative imaginary part.
EPS_SI = 18.4246 - 0.6242j
#: The silicon layer and the air layer of the cell, um, and their cells per
#: layer: h about lambda / 10 in air and lambda / (10 n) in silicon.
D_SI, H_AIR = 0.3, 0.3
CELLS = (6, 3)
LATERAL_CELLS = 4
#: |S - closed form| of the specular entries on the lossless baseline (2.7e-5
#: measured at 0, 30, 60, 85 degrees and conical incidence, TE and TM); the
#: absorbing cell measures 2.3e-5.
T1_S_TOL = 3e-4
#: Incidence (theta, phi) in degrees from the air.
ANGLES = ((0, 0), (30, 0), (60, 0), (85, 0), (50, 30))
POLARIZATIONS = ("TE", "TM")


def _stack(mesh, materials):
    return gfem.Model(
        mesh,
        materials=materials,
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
        ports=[],
    )


def _silicon(eps):
    """The silicon of a cell: a plain material, or a uniform field when it absorbs."""
    if np.imag(eps):
        return gfem.MaterialField(eps_r=eps)
    return gfem.Material(eps_r=float(np.real(eps)))


def _declare(model, k, options=OPTIONS, frequency=F):
    """``model`` with every modelled order of both faces, in TE and TM."""
    ports = [
        port
        for surface in ("z_max", "z_min")
        for port in gfem.diffraction.floquet_ports(
            model, surface, frequency, wave_vector=k, options=options
        )
    ]
    return model.replace(ports=ports)


def _solve(model, k, *, frequency=F, options=OPTIONS, keep=True, **kwargs):
    problem = gfem.Driven(
        frequency=frequency,
        wave_vector=k,
        excite=["z_max (0, 0) TE", "z_max (0, 0) TM"],
        keep_fields=[F] if keep else False,
        **kwargs,
    )
    return gfem.solve(model, problem, options=options)


def _closed(eps, kt, pol, *, thickness_si=D_SI, h_air=H_AIR, frequency=F):
    """``(S11, S21, T0)`` of air over ``eps`` at the port planes, from the Fresnel form.

    S11 = r e^{-2 gamma_1 h}; S21 = t sqrt(Re Y_2 / Y_1) e^{-gamma_1 h - gamma_2 d}
    with the power-wave factor of a complex reference admittance; T0 = 1 - |r|^2
    the power that crosses the interface.
    """
    y1, g1 = pc.fresnel_admittance(frequency, kt, 1.0, pol)
    y2, g2 = pc.fresnel_admittance(frequency, kt, eps, pol)
    r = (y1 - y2) / (y1 + y2)
    t = 1 + r
    um = pc.UM
    s11 = r * np.exp(-2 * g1 * h_air * um)
    s21 = (
        t
        * math.sqrt(y2.real / y1.real)
        * np.exp(-g1 * h_air * um - g2 * thickness_si * um)
    )
    return complex(s11), complex(s21), float(1 - abs(r) ** 2), g2


@pytest.fixture(scope="module")
def si_mesh(tmp_path_factory):
    layers = [("si", D_SI, CELLS[0]), ("air", H_AIR, CELLS[1])]
    return pc.flat_cell_mesh(tmp_path_factory.mktemp("si"), layers, LATERAL_CELLS)


@pytest.fixture(scope="module")
def solved(si_mesh):
    """``solved(eps, theta, phi)``: (model, result, kt), each solved once."""
    cache = {}

    def get(eps, theta, phi):
        key = (eps, theta, phi)
        if key not in cache:
            bare = _stack(si_mesh, {"si": _silicon(eps), "air": gfem.Material()})
            k = bare.bloch_wave_vector(
                "z_max", F, theta=math.radians(theta), phi=math.radians(phi)
            )
            model = _declare(bare, k)
            cache[key] = (model, _solve(model, k), float(np.linalg.norm(k)))
        return cache[key]

    return get


# --- T1: air over absorbing silicon ----------------------------------------------


@pytest.mark.parametrize("pol", POLARIZATIONS)
@pytest.mark.parametrize(("theta", "phi"), ANGLES)
@pytest.mark.parametrize("eps", [EPS_SI.real + 0j, EPS_SI], ids=["lossless", "lossy"])
def test_the_specular_s_matches_the_fresnel_stack(solved, eps, theta, phi, pol):
    _, result, kt = solved(eps, theta, phi)
    s11, s21, _, _ = _closed(eps, kt, pol)
    s = result.s
    column = f"z_max (0, 0) {pol}"
    assert abs(complex(s[column, column][0]) - s11) <= T1_S_TOL
    assert abs(complex(s[f"z_min (0, 0) {pol}", column][0]) - s21) <= T1_S_TOL


@pytest.mark.parametrize("pol", POLARIZATIONS)
@pytest.mark.parametrize(("theta", "phi"), ANGLES)
def test_the_silicon_dissipates_the_power_that_crosses_the_interface(
    solved, theta, phi, pol
):
    model, result, kt = solved(EPS_SI, theta, phi)
    _, _, t0, g2 = _closed(EPS_SI, kt, pol)
    expected = t0 * (1 - math.exp(-2 * g2.real * D_SI * pc.UM))
    power = gfem.dissipated_power(result.e_field(F, f"z_max (0, 0) {pol}"), model=model)
    # 2 |S| T1_S_TOL: a power is |S|^2 and |S| <= 1
    assert abs(float(power["si"]) - expected) <= 2 * T1_S_TOL
    assert float(power["air"]) == 0.0


# --- T5: R + T + A = 1 -----------------------------------------------------------

#: 1 - sum |S|^2 of a column of the lossless baseline: 9.7e-7 at most over the
#: angles and polarizations (2.3e-7 on one machine, 9.7e-7 on another: the
#: iterative solve's tolerance), times 10. The laterally uniform cell couples
#: to no order beyond the modelled ones, so nothing is added for them.
T5_POWER_TOL = 1e-5


@pytest.mark.parametrize("pol", POLARIZATIONS)
@pytest.mark.parametrize(("theta", "phi"), ANGLES)
def test_reflected_transmitted_and_dissipated_power_add_to_one(solved, theta, phi, pol):
    model, result, _ = solved(EPS_SI, theta, phi)
    s = result.s
    column = f"z_max (0, 0) {pol}"
    out = np.abs(np.asarray(s.values)[0, :, s.excited.index(column)]) ** 2
    power = gfem.dissipated_power(result.e_field(F, column), model=model)
    assert abs(out.sum() + sum(float(v) for v in power.values()) - 1) <= T5_POWER_TOL
    balance = gfem.diffraction.power_balance(
        result, "z_max", polarization=pol, model=model
    )
    assert abs(float(balance.absorptance[0]) - float(power["si"])) <= T5_POWER_TOL


# --- T2: a metal half-space, its lossless limit, a law ----------------------------

#: Metal at 1 um: eps' < 0, so k^2 has no real part to propagate with; the
#: loss keeps Im k^2 < 0. At normal incidence the power across the interface
#: is 0.01758.
EPS_METAL = -9.8 - 0.3j
#: A metal enters through a law, since a constant permittivity with a negative
#: real part is not passive for `MaterialField`. A Drude term with plasma
#: frequency 1e15 Hz and damping 1e13 Hz is -10.11 - 0.37 i at 1 um.
METAL_LAW = gfem.PermittivityLaw(
    terms=(gfem.Drude(plasma_frequency=1e15, damping=1e13),)
)
#: The metal layer, um: 1 / Re gamma = 0.05 um is the skin depth, 10 cells
#: of 0.01 um cover two of them.
D_METAL = 0.1
METAL_CELLS = (10, 3)
#: |S - closed form| of the metal cell; the lossless baseline is the same mesh with
#: eps = +9.8 (index 3.13, the metal's modulus), measured 4.6e-5 at normal
#: incidence and 30 degrees, TE and TM.
T2_S_TOL = 5e-4
METAL_ANGLES = ((0, 0), (30, 0))


@pytest.fixture(scope="module")
def metal_mesh(tmp_path_factory):
    layers = [("si", D_METAL, METAL_CELLS[0]), ("air", H_AIR, METAL_CELLS[1])]
    return pc.flat_cell_mesh(tmp_path_factory.mktemp("metal"), layers, LATERAL_CELLS)


@pytest.fixture(scope="module")
def solved_metal(metal_mesh):
    cache = {}

    def get(eps, theta, phi):
        key = (eps, theta, phi)
        if key not in cache:
            material = (
                _silicon(eps) if eps is not None else gfem.Material(eps_r=METAL_LAW)
            )
            bare = _stack(metal_mesh, {"si": material, "air": gfem.Material()})
            k = bare.bloch_wave_vector(
                "z_max", F, theta=math.radians(theta), phi=math.radians(phi)
            )
            model = _declare(bare, k)
            cache[key] = (model, _solve(model, k), float(np.linalg.norm(k)))
        return cache[key]

    return get


def test_the_power_across_a_metal_interface_is_the_published_value():
    # the closed form's own value at normal incidence, 4 significant digits
    _, _, t0, _ = _closed(EPS_METAL, 0.0, "TE")
    assert t0 == pytest.approx(0.01758, rel=0, abs=5e-6)


@pytest.mark.parametrize("pol", POLARIZATIONS)
@pytest.mark.parametrize(("theta", "phi"), METAL_ANGLES)
@pytest.mark.parametrize("eps", [9.8 + 0j, None], ids=["lossless", "metal"])
def test_the_metal_cell_matches_the_fresnel_stack(solved_metal, eps, theta, phi, pol):
    _, result, kt = solved_metal(eps, theta, phi)
    if eps is None:  # the law's value at the frequency
        eps = complex(np.asarray(METAL_LAW(F)))
    s11, s21, _, _ = _closed(eps, kt, pol, thickness_si=D_METAL)
    s = result.s
    column = f"z_max (0, 0) {pol}"
    assert abs(complex(s[column, column][0]) - s11) <= T2_S_TOL
    assert abs(complex(s[f"z_min (0, 0) {pol}", column][0]) - s21) <= T2_S_TOL


# the lossless limit: the grating F2 over a half-space of eps 4 - i eps''
F2_EPS = 4.0
F2_CELLS = (4, 2, 2, 2, 2)
#: S changes by at most |dS/d eps''| eps'' on the ports both models declare;
#: |dS/d eps''| is at most k0 times the lengths that the field crosses in the
#: half-space and the cell, about 6.3 um^-1 x 1 um, so 10 x 6.3e-8 rounded up.
LIMIT_S_TOL = 1e-6
EPS_IM = 1e-8


@pytest.fixture(scope="module")
def grating_limit(tmp_path_factory):
    """``(plain, with eps'' = 1e-8, with eps'' = 2e-8)`` solved on one mesh."""
    mesh = pc.f2_mesh(tmp_path_factory.mktemp("f2"), F2_CELLS)
    options = gfem.SolverOptions(order=2)
    out = []
    for im in (0.0, EPS_IM, 2 * EPS_IM):
        sub = (
            gfem.MaterialField(eps_r=jnp.asarray(F2_EPS - 1j * im))
            if im
            else gfem.Material(eps_r=F2_EPS)
        )
        bare = pc.f2(mesh, []).with_material("sub", sub)
        k = bare.bloch_wave_vector("z_max", F, theta=math.radians(20), phi=0.0)
        model = _declare(bare, k, options)
        out.append((model, _solve(model, k, options=options, keep=False)))
    return out


def test_a_vanishing_loss_gives_the_lossless_scattering(grating_limit):
    (_, plain), (_, lossy), _ = grating_limit
    names = plain.s.ports
    rows = [lossy.s.ports.index(n) for n in names]
    cols = [lossy.s.excited.index(n) for n in plain.s.excited]
    a = np.asarray(plain.s.values)[0]
    b = np.asarray(lossy.s.values)[0][np.ix_(rows, cols)]
    assert np.abs(a - b).max() <= LIMIT_S_TOL


def test_rows_off_the_cone_read_power_in_proportion_to_the_loss(grating_limit):
    (_, plain), (_, one), (_, two) = grating_limit
    off = [n for n in one.s.ports if n not in plain.s.ports]
    assert off  # the evanescent orders of the lossy medium have ports
    rows = [one.s.ports.index(n) for n in off]
    col = one.s.excited.index("z_max (0, 0) TE")
    p1 = np.abs(np.asarray(one.s.values)[0][rows, col]) ** 2
    p2 = np.abs(np.asarray(two.s.values)[0][rows, col]) ** 2
    live = p1 > 1e-30
    assert live.any()
    # |S|^2 = Re Y x the field is linear in eps'' with a relative correction
    # of order eps'' (1e-8) and the solve's noise, 1e-15 times its conditioning
    # (1e3) over |S| (the rows' power is at least 1e-12 of the incident power)
    # about 1e-9: 1e-6 bounds both
    assert np.abs(p2[live] / p1[live] - 2).max() <= 1e-6


def test_a_drude_law_enters_at_each_frequency_of_the_grid(metal_mesh):
    grid = (F, 1.1 * F)
    bare = _stack(
        metal_mesh, {"si": gfem.Material(eps_r=METAL_LAW), "air": gfem.Material()}
    )
    model = _declare(bare, None, frequency=grid)
    problem = gfem.Driven(grid, excite=["z_max (0, 0) TE"])
    s = gfem.solve(model, problem, options=OPTIONS).s
    column = "z_max (0, 0) TE"
    seen = []
    for i, f in enumerate(grid):
        eps = complex(np.asarray(METAL_LAW(f)))
        assert eps.real < 0 > eps.imag
        s11, s21, _, _ = _closed(eps, 0.0, "TE", thickness_si=D_METAL, frequency=f)
        seen.append(s11)
        assert abs(complex(s[column, column][i]) - s11) <= T2_S_TOL
        assert abs(complex(s["z_min (0, 0) TE", column][i]) - s21) <= T2_S_TOL
    # the two frequencies' permittivities differ: the check is not one value twice
    assert abs(seen[0] - seen[1]) >= 10 * T2_S_TOL


# --- T5 on the grating F2 over an absorbing half-space ------------------------------

#: F2's cells at p = 3 (`pc.F2_FINE_CELLS`) with a ridge of loss tangent 0.05
#: over a half-space of eps 4 - 0.4 i, 20 degrees from the air. The lossless
#: baseline (the same mesh and order, eps 4 and a lossless ridge) measures
#: 1 - sum |S|^2 = 2.8e-6 (TE) and 1.6e-6 (TM), so 3e-5 is 10 x it rounded up;
#: the modelled orders stop where their round trip falls under
#: `floquet_order_tolerance`, 1e-4, and the Robin weight absorbs the rest: that
#: much more.
F2_POWER_TOL = 3e-5 + gfem.SolverOptions().floquet_order_tolerance


@pytest.fixture(scope="module")
def grating_power(tmp_path_factory):
    mesh = pc.f2_mesh(tmp_path_factory.mktemp("f2fine"), pc.F2_FINE_CELLS)
    bare = pc.f2(mesh, [], tan_delta=0.05).with_material(
        "sub", gfem.MaterialField(eps_r=jnp.asarray(F2_EPS - 0.4j))
    )
    k = bare.bloch_wave_vector("z_max", F, theta=math.radians(20), phi=0.0)
    model = _declare(bare, k)
    return model, _solve(model, k)


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_the_grating_over_an_absorbing_half_space_balances_its_power(
    grating_power, pol
):
    model, result = grating_power
    s = result.s
    column = f"z_max (0, 0) {pol}"
    out = np.abs(np.asarray(s.values)[0, :, s.excited.index(column)]) ** 2
    power = gfem.dissipated_power(result.e_field(F, column), model=model)
    assert float(power["sub"]) > 0.1  # the half-space absorbs: not a vacuous check
    assert abs(out.sum() + sum(float(v) for v in power.values()) - 1) <= F2_POWER_TOL
    balance = gfem.diffraction.power_balance(
        result, "z_max", polarization=pol, model=model
    )
    absorbed = float(power["sub"]) + float(power["ridge"])
    assert abs(float(balance.absorptance[0]) - absorbed) <= F2_POWER_TOL


# --- the cache key, the workers and the result -----------------------------------


def test_two_loss_tangents_on_one_mesh_give_two_scattering_matrices(si_mesh):
    # the couplings are cached on the medium's values: a model that differs only
    # in tan_delta must not read the other's
    out = {}
    for tan_delta in (0.02, 0.05):
        material = gfem.Material(eps_r=EPS_SI.real, tan_delta=tan_delta)
        bare = _stack(si_mesh, {"si": material, "air": gfem.Material()})
        model = _declare(bare, None)
        out[tan_delta] = _solve(model, None, keep=False).s
    for tan_delta, s in out.items():
        eps = EPS_SI.real * (1 - 1j * tan_delta)
        _, s21, _, _ = _closed(eps, 0.0, "TE")
        got = complex(s["z_min (0, 0) TE", "z_max (0, 0) TE"][0])
        assert abs(got - s21) <= T1_S_TOL
    # the transmission differs by 0.1 between them; 10 x the tolerance is far under
    a = complex(out[0.02]["z_min (0, 0) TE", "z_max (0, 0) TE"][0])
    b = complex(out[0.05]["z_min (0, 0) TE", "z_max (0, 0) TE"][0])
    assert abs(a - b) >= 10 * T1_S_TOL


def test_two_frequency_workers_give_the_sequential_sweep(si_mesh):
    grid = (F, 1.1 * F)
    bare = _stack(si_mesh, {"si": _silicon(EPS_SI), "air": gfem.Material()})
    options = gfem.SolverOptions(order=2, linear_solver="direct")
    model = _declare(bare, None, options, frequency=grid)
    one = _solve(model, None, frequency=grid, options=options, keep=False)
    two = _solve(
        model,
        None,
        frequency=grid,
        options=dataclasses.replace(options, frequency_workers=2),
        keep=False,
    )
    assert two.modelled_orders == one.modelled_orders
    # the same factorizations of the same operators in two processes: rounding
    # only, 1e-16 times a conditioning of a few thousand
    np.testing.assert_allclose(two.s.values, one.s.values, rtol=0, atol=1e-11)
    np.testing.assert_allclose(two.s.z_ref, one.s.z_ref, rtol=1e-12)


def test_the_orders_of_an_absorbing_half_space_carry_its_index(solved):
    _, result, _ = solved(EPS_SI, 0, 0)
    order = result.diffraction_orders["z_min (0, 0) TE"]
    # sqrt(eps_r mu_r) with mu_r = 1: the same square root, to the last digit or two
    assert order.index == pytest.approx(np.sqrt(EPS_SI), rel=1e-13, abs=0)
    assert order.index.imag < 0
    assert bool(np.asarray(order.propagating)[0])
    assert bool(np.asarray(order.reads)[0])
    assert order.gamma[0].real > 0  # the principal root, also for a propagating order
    # the surfaces' modelled orders are recorded
    modelled = dict(result.modelled_orders)
    assert (0, 0) in modelled["z_min"]
    air = result.diffraction_orders["z_max (0, 0) TE"]
    assert air.index == 1.0


def test_the_modelled_orders_survive_the_codec(si_mesh, tmp_path):
    bare = _stack(si_mesh, {"si": _silicon(EPS_SI), "air": gfem.Material()})
    options = gfem.SolverOptions(order=1)
    model = _declare(bare, None, options)
    problem = gfem.Driven(frequency=F, excite=["z_max (0, 0) TE"])
    result = gfem.Job(model, problem, options).run(tmp_path / "out")
    again = gfem.load_result(tmp_path / "out")
    assert again.modelled_orders == result.modelled_orders
    order = again.diffraction_orders["z_min (0, 0) TE"]
    expected = result.diffraction_orders["z_min (0, 0) TE"]
    assert order.index == expected.index
    np.testing.assert_array_equal(order.reads, expected.reads)


# --- refusals ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def coarse(si_mesh):
    """The T1 cell at p = 1, solved: for the refusals that read a result."""
    options = gfem.SolverOptions(order=1)
    bare = _stack(si_mesh, {"si": _silicon(EPS_SI), "air": gfem.Material()})
    model = _declare(bare, None, options)
    return model, _solve(model, None, options=options, keep=False), options


def test_a_port_behind_an_absorbing_medium_is_not_excited(coarse):
    model, _, options = coarse
    with pytest.raises(ValueError, match=r"cannot be excited.*absorbs"):
        gfem.solve(
            model, gfem.Driven(frequency=F, excite=["z_min (0, 0) TE"]), options=options
        )


def test_exciting_every_port_includes_the_absorbing_one(coarse):
    model, _, options = coarse
    with pytest.raises(ValueError, match=r"excite=None excites every port"):
        gfem.solve(model, gfem.Driven(frequency=F, excite=None), options=options)


def test_a_real_negative_permittivity_is_not_implemented(si_mesh):
    # a lossless Drude term below its plasma frequency: k^2 real and negative
    law = gfem.PermittivityLaw(terms=(gfem.Drude(plasma_frequency=1e15, damping=0.0),))
    bare = _stack(si_mesh, {"si": gfem.Material(eps_r=law), "air": gfem.Material()})
    with pytest.raises(NotImplementedError, match="passive material"):
        _declare(bare, None, gfem.SolverOptions(order=1))


def test_no_bloch_wave_vector_enters_from_an_absorbing_half_space(si_mesh):
    bare = _stack(si_mesh, {"si": _silicon(EPS_SI), "air": gfem.Material()})
    with pytest.raises(ValueError, match=r"absorbs at .* Hz"):
        bare.bloch_wave_vector("z_min", F, theta=0.3)
    # the air face still takes an angle
    assert bare.bloch_wave_vector("z_max", F, theta=0.3)[0] != 0.0


def test_the_retrieval_refuses_an_absorbing_half_space(solved):
    model, result, _ = solved(EPS_SI, 0, 0)
    with pytest.raises(
        NotImplementedError, match=r"may absorb or follows a permittivity law"
    ):
        gfem.diffraction.effective_medium(result, "z_max", "z_min", model=model)


def test_the_cell_response_refuses_an_absorbing_half_space(coarse):
    model, _, options = coarse
    with pytest.raises(
        NotImplementedError, match=r"may absorb or follows a permittivity law"
    ):
        gfem.diffraction.cell_response(
            lambda _p, _dp: model,
            [0.0],
            frequency=[F],
            excite=["z_max (0, 0) TE"],
            options=options,
        )


def test_a_fixed_angle_sweep_refuses_an_excited_face_that_follows_a_law(si_mesh):
    law = gfem.PermittivityLaw(terms=(gfem.Drude(plasma_frequency=1e14, damping=1e12),))
    bare = _stack(si_mesh, {"si": gfem.Material(), "air": gfem.Material(eps_r=law)})
    model = _declare(bare, None, gfem.SolverOptions(order=1), frequency=(F, 1.1 * F))
    problem = gfem.Driven(
        frequency=(F, 1.1 * F),
        wave_vector=(1e6, 0.0, 0.0),
        wave_vector_frequency=F,
        excite=["z_max (0, 0) TE"],
    )
    with pytest.raises(ValueError, match=r"follows a permittivity law"):
        gfem.solve(model, problem, options=gfem.SolverOptions(order=1))


def test_the_power_balance_refuses_an_offset_behind_an_absorbing_half_space(
    coarse,
):
    model, _, options = coarse
    moved = [
        dataclasses.replace(p, offset=1e-8) if p.surface == "z_min" else p
        for p in model.ports
    ]
    model = model.replace(ports=moved)
    result = _solve(model, None, options=options, keep=False)
    with pytest.raises(ValueError, match=r"R \+ T \+ A would not add to 1"):
        gfem.diffraction.power_balance(result, "z_max", polarization="TE", model=model)


def test_the_power_balance_needs_every_modelled_order_behind_an_absorbing_one(
    si_mesh,
):
    # only the specular order is declared: an evanescent order that the solve
    # models carries power across the face, which S would not hold
    options = gfem.SolverOptions(order=1)
    bare = _stack(si_mesh, {"si": _silicon(EPS_SI), "air": gfem.Material()})
    model = bare.replace(
        ports=[
            gfem.FloquetPort(f"{surface} (0, 0) {pol}", surface, polarization=pol)
            for surface in ("z_max", "z_min")
            for pol in POLARIZATIONS
        ]
    )
    problem = gfem.Driven(frequency=F, excite=["z_max (0, 0) TE"])
    result = gfem.solve(model, problem, options=options)
    modelled = dict(result.modelled_orders)["z_min"]
    if modelled == ((0, 0),):  # nothing else is modelled: the balance is complete
        pytest.skip("the half-space models only its specular order")
    with pytest.raises(ValueError, match=r"without a Floquet port"):
        gfem.diffraction.power_balance(result, "z_max", polarization="TE", model=model)


# --- the modelled orders the power balance reads ----------------------------------

#: A thin absorbing half-space medium under a design layer and air (um): at
#: p = 1 the solve models the specular order and the four first orders behind
#: "z_min" at normal incidence, and one fewer at 30 degrees, where the (1, 0)
#: order decays past the tolerance over the round trip to the design layer.
THIN_LAYERS = (("low", 0.15, 2), ("mid", 0.1, 2), ("up", 0.2, 2))
THIN_OPTIONS = gfem.SolverOptions(order=1)
TE_COLUMN = "z_max (0, 0) TE"


@pytest.fixture(scope="module")
def thin_mesh(tmp_path_factory):
    return pc.flat_cell_mesh(
        tmp_path_factory.mktemp("thin"), list(THIN_LAYERS), LATERAL_CELLS
    )


def _thin_cell(mesh):
    lossy = gfem.Material(eps_r=2.25, tan_delta=0.05)
    return _stack(mesh, {"low": lossy, "mid": gfem.Material(), "up": gfem.Material()})


def _modelled(model, k):
    return {
        p.order
        for p in gfem.diffraction.floquet_ports(
            model, "z_min", F, wave_vector=k, options=THIN_OPTIONS
        )
    }


def _with_low_orders(model, k, orders):
    """``model`` with the air's ports and a TE and TM port of ``orders`` on z_min."""
    top = gfem.diffraction.floquet_ports(
        model, "z_max", F, wave_vector=k, options=THIN_OPTIONS
    )
    low = [
        gfem.FloquetPort(f"z_min {o} {pol}", "z_min", order=o, polarization=pol)
        for o in sorted(orders)
        for pol in POLARIZATIONS
    ]
    return model.replace(ports=[*top, *low])


def _design(model, eps):
    """``model`` with the design layer a uniform field of permittivity ``eps``."""
    field = gfem.MaterialField.uniform("mid", model.materials["mid"])
    return model.with_material("mid", dataclasses.replace(field, eps_r=eps))


def _missing(orders):
    """The message of `power_balance` for ``orders`` without ports on z_min."""
    return "|".join(
        re.escape(f"order {o} TE and TM on 'z_min'") for o in sorted(orders)
    )


def test_a_traced_interior_design_reads_the_modelled_orders(thin_mesh):
    # the orders do not depend on a design inside the cell: under JAX the
    # result keeps them, and the balance refuses the same incomplete port set
    bare = _thin_cell(thin_mesh)
    modelled = _modelled(bare, None)
    assert len(modelled) == 5
    problem = gfem.Driven(frequency=F, excite=[TE_COLUMN], keep_fields=False)
    partial = _with_low_orders(bare, None, {(0, 0)})
    eager = gfem.solve(partial, problem, options=THIN_OPTIONS)
    assert set(dict(eager.modelled_orders)["z_min"]) == modelled
    message = _missing(modelled - {(0, 0)})
    with pytest.raises(ValueError, match=message):
        gfem.diffraction.power_balance(eager, "z_max", polarization="TE", model=partial)
    seen = []

    def absorptance(eps, model):
        designed = _design(model, eps)
        result = gfem.solve(designed, problem, options=THIN_OPTIONS)
        seen.append(result.modelled_orders)
        balance = gfem.diffraction.power_balance(
            result, "z_max", polarization="TE", model=designed
        )
        return jnp.sum(balance.absorptance)

    with pytest.raises(ValueError, match=message):
        jax.value_and_grad(absorptance)(1.0, partial)
    assert seen == [eager.modelled_orders]
    # the complete set: the traced balance is the eager one
    full = _with_low_orders(bare, None, modelled)
    expected = gfem.diffraction.power_balance(
        gfem.solve(full, problem, options=THIN_OPTIONS),
        "z_max",
        polarization="TE",
        model=full,
    ).absorptance
    value, grad = jax.value_and_grad(absorptance)(1.0, full)
    # the traced and the eager forward assemble one matrix from values that
    # may differ in the last bit and solve it with one factorization: S moves
    # by cond(A) eps_mach, below 1e-12 on these cells (as the jitted forward of
    # the unit gradient tests), and A = 1 - sum |S|^2 over 12 rows of modulus
    # at most one moves by at most 2 x 12 x 1e-12
    assert float(value) == pytest.approx(float(expected[0]), rel=0, abs=2.4e-11)
    assert math.isfinite(float(grad))


@pytest.mark.parametrize("leaf", ["wave vector", "medium"])
def test_traced_modelled_orders_refuse_the_power_balance_by_name(thin_mesh, leaf):
    # a traced wave vector or a traced absorbing medium makes the modelled set
    # itself traced: the result cannot hold it, so the balance cannot check it
    bare = _thin_cell(thin_mesh)
    model = _with_low_orders(bare, None, _modelled(bare, None))

    def absorptance(x):
        cell, k = model, None
        if leaf == "medium":
            field = gfem.MaterialField.uniform("low", model.materials["low"])
            cell = model.with_material("low", dataclasses.replace(field, tan_delta=x))
        else:
            k = jnp.stack([x, 0.0, 0.0])
        problem = gfem.Driven(
            frequency=F, wave_vector=k, excite=[TE_COLUMN], keep_fields=False
        )
        result = gfem.solve(cell, problem, options=THIN_OPTIONS)
        assert dict(result.modelled_orders).get("z_min") is None
        balance = gfem.diffraction.power_balance(
            result, "z_max", polarization="TE", model=cell
        )
        return jnp.sum(balance.absorptance)

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"^power_balance: the diffraction orders the solve modelled behind "
        r"'z_min' are traced by JAX",
    ):
        jax.value_and_grad(absorptance)(0.05 if leaf == "medium" else 1e5)


def test_each_angle_of_a_sequence_needs_its_own_modelled_orders(thin_mesh):
    # the sequence's first member models fewer orders than its second: the
    # port set of the first is incomplete for the second
    bare = _thin_cell(thin_mesh)
    ks = [
        bare.bloch_wave_vector("z_max", F, theta=math.radians(t)) for t in (30.0, 0.0)
    ]
    first, second = (_modelled(bare, k) for k in ks)
    assert first < second
    problem = [
        gfem.Driven(frequency=F, wave_vector=k, excite=[TE_COLUMN], keep_fields=False)
        for k in ks
    ]

    def balance(orders, members=(0, 1)):
        model = _with_low_orders(bare, np.array(ks), orders)
        results = [gfem.solve(model, problem[i], options=THIN_OPTIONS) for i in members]
        return gfem.diffraction.power_balance(
            results, "z_max", polarization="TE", model=model
        )

    balance(first, members=(0,))  # complete for the first alone
    with pytest.raises(ValueError, match=_missing(second - first)):
        balance(first)
    balance(second)
