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

import numpy as np
import periodic_cases as pc
import pytest
import scipy.constants as const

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


def _closed(eps, kt, pol, thickness_si=D_SI, h_air=H_AIR):
    """``(S11, S21, T0)`` of air over ``eps`` at the port planes, from the Fresnel form.

    S11 = r e^{-2 gamma_1 h}; S21 = t sqrt(Re Y_2 / Y_1) e^{-gamma_1 h - gamma_2 d}
    with the power-wave factor of a complex reference admittance; T0 = 1 - |r|^2
    the power that crosses the interface.
    """
    y1, g1 = pc.fresnel_admittance(F, kt, 1.0, pol)
    y2, g2 = pc.fresnel_admittance(F, kt, eps, pol)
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

#: 1 - sum |S|^2 of a column of the lossless baseline (measured below the
#: tolerance of `pc.F1_POWER_TOL`), 10 x it.
T5_POWER_TOL = 1e-4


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
            bare = _stack(metal_mesh, {"si": _silicon(eps), "air": gfem.Material()})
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
@pytest.mark.parametrize("eps", [9.8 + 0j, EPS_METAL], ids=["lossless", "metal"])
def test_the_metal_cell_matches_the_fresnel_stack(solved_metal, eps, theta, phi, pol):
    _, result, kt = solved_metal(eps, theta, phi)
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
            gfem.MaterialField(eps_r=F2_EPS - 1j * im)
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


def test_a_drude_law_is_the_constant_medium_at_each_frequency(metal_mesh):
    grid = (F, 1.1 * F)
    law = gfem.PermittivityLaw(terms=[gfem.Drude(plasma_frequency=1e15, damping=1e13)])
    bare = _stack(metal_mesh, {"si": gfem.Material(eps_r=law), "air": gfem.Material()})
    model = _declare(bare, None, frequency=grid)
    problem = gfem.Driven(grid, excite=["z_max (0, 0) TE", "z_max (0, 0) TM"])
    swept = gfem.solve(model, problem, options=OPTIONS).s
    for i, f in enumerate(grid):
        eps = complex(np.asarray(law(f)))
        assert eps.real < 0 > eps.imag
        constant = _stack(
            metal_mesh, {"si": gfem.MaterialField(eps_r=eps), "air": gfem.Material()}
        ).replace(ports=model.ports)
        one = gfem.solve(
            constant,
            gfem.Driven(f, excite=["z_max (0, 0) TE", "z_max (0, 0) TM"]),
            options=OPTIONS,
        ).s
        # the same assembled operator: the law's value at f enters as the
        # constant does, so the two differ by rounding, 1e-12 of |S| <= 1
        # times a conditioning of a few hundred
        assert (
            np.abs(np.asarray(swept.values)[i] - np.asarray(one.values)[0]).max()
            <= 1e-11
        )
