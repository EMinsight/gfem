"""A Floquet face over a transverse-isotropic half-space medium, against closed forms.

T6: a laterally uniform stack of an isotropic incident layer over a medium
whose optic axis is the face normal (the c-cut of a uniaxial crystal), the
Floquet face of the lower medium inside it. The specular reflection and
transmission are the closed forms of two plane-wave admittances
(`periodic_cases.uniaxial_fresnel`): TE is the ordinary wave and TM the
extraordinary one, each with its own light cone. The cases cover several
angles and azimuths, a permeability anisotropy, an angle past the cone of one
polarization only, and a medium where TE propagates and TM does not. Two cells
with the face at different depths of the same medium agree (the order table
carries the right propagation constant), and the equal-valued medium is the
isotropic one.

Each tolerance is 10 times the error measured on the isotropic baseline: the
same mesh and order with the medium's principal values equal, against its own
closed form.
"""

import cmath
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
#: The c-cut of a uniaxial medium and its permeabilities.
CUT = {"eps_t": 2.25, "eps_n": 5.0625, "mu_t": 1.0, "mu_n": 1.0}
MAGNETIC = {"eps_t": 2.25, "eps_n": 5.0625, "mu_t": 1.3, "mu_n": 0.8}
#: The lower medium and the incident layer, um, and their cells per layer.
D_LOW, H_UP = 0.3, 0.3
CELLS = (6, 3)
LATERAL_CELLS = 4
POLARIZATIONS = ("TE", "TM")
#: The principal axes of a field: the coordinate axes.
AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _medium(p):
    return gfem.Material(
        eps_r=(p["eps_t"], p["eps_t"], p["eps_n"]),
        mu_r=(p["mu_t"], p["mu_t"], p["mu_n"]),
    )


def _model(mesh, medium, incident=1.0):
    return gfem.Model(
        mesh,
        materials={"low": medium, "up": gfem.Material(eps_r=incident)},
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
        ports=[],
    )


def _declare(model, k):
    """``model`` with every modelled order of both faces, in TE and TM.

    Where no order propagates behind a face, `floquet_ports` declares the
    specular pair, so a total reflection keeps its evanescent order.
    """
    ports = [
        port
        for surface in ("z_max", "z_min")
        for port in gfem.diffraction.floquet_ports(
            model, surface, F, wave_vector=k, options=OPTIONS
        )
    ]
    return model.replace(ports=ports)


def _closed(p, kt, pol, *, incident=1.0, h=H_UP, d=D_LOW):
    """``(S11, S21)`` at the port planes: the interface of two admittances."""
    y1, g1 = pc.fresnel_admittance(F, kt, incident, pol)
    y2, g2 = pc.uniaxial_fresnel(
        F, kt, p["eps_t"], p["eps_n"], pol, mu_t=p["mu_t"], mu_n=p["mu_n"]
    )
    r = (y1 - y2) / (y1 + y2)
    um = pc.UM
    s11 = r * cmath.exp(-2 * g1 * h * um)
    s21 = 2 * cmath.sqrt(y1 * y2) / (y1 + y2) * cmath.exp(-g1 * h * um - g2 * d * um)
    return complex(s11), complex(s21)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    layers = [("low", D_LOW, CELLS[0]), ("up", H_UP, CELLS[1])]
    return pc.flat_cell_mesh(tmp_path_factory.mktemp("uniaxial"), layers, LATERAL_CELLS)


def _solve(model, k, pol):
    problem = gfem.Driven(
        frequency=F, wave_vector=k, excite=[f"z_max (0, 0) {pol}"], keep_fields=False
    )
    return gfem.solve(model, problem, options=OPTIONS)


def _entries(mesh, p, theta, phi, pol, *, incident=1.0):
    bare = _model(mesh, _medium(p), incident)
    k = bare.bloch_wave_vector(
        "z_max", F, theta=math.radians(theta), phi=math.radians(phi)
    )
    model = _declare(bare, k)
    s = _solve(model, k, pol).s
    column, low = f"z_max (0, 0) {pol}", f"z_min (0, 0) {pol}"
    kt = float(np.linalg.norm(k))
    return (
        complex(s[column, column][0]),
        complex(s[low, column][0]),
        kt,
    )


#: |S - closed form| of the specular entries on the isotropic baseline (the
#: same mesh with the principal values equal): 2.6e-7 at most over 0, 30, 60,
#: 85 degrees and conical incidence, TE and TM, times 10 and rounded up. The
#: laterally uniform cell excites no other order, so the error is the
#: transverse-direction discretization of one plane wave. The anisotropic
#: cells measure 2.6e-7 too.
S_TOL = 3e-6
ANGLES = ((0, 0), (30, 0), (60, 0), (85, 0), (50, 30))


@pytest.mark.parametrize("pol", POLARIZATIONS)
@pytest.mark.parametrize(("theta", "phi"), ANGLES)
@pytest.mark.parametrize("p", [CUT, MAGNETIC], ids=["c-cut", "magnetic"])
def test_the_specular_s_matches_the_two_admittance_closed_form(
    mesh, p, theta, phi, pol
):
    s11, s21, kt = _entries(mesh, p, theta, phi, pol)
    c11, c21 = _closed(p, kt, pol)
    assert abs(s11 - c11) <= S_TOL
    assert abs(s21 - c21) <= S_TOL


# --- one polarization past its light cone -----------------------------------------

#: A dense incident layer (eps 9) puts the in-plane wave number past the light
#: cone of the lower medium: its cones are k0 sqrt(eps_t mu_n) = 1.5 k0 (TE) and
#: k0 sqrt(eps_n mu_t) = 2.25 k0 (TM) for the c-cut, 1.5 k0 and 1.0 k0 for the
#: second medium (eps_n < eps_t).
DENSE = 9.0
THIN = {"eps_t": 2.25, "eps_n": 1.0, "mu_t": 1.0, "mu_n": 1.0}
#: (medium, kappa / k0, the polarization that propagates, the one that does not).
PAST_CONE = {
    "TE evanescent, TM propagates": (CUT, 1.8, "TM", "TE"),
    "TM evanescent, TE propagates": (THIN, 1.2, "TE", "TM"),
}


#: Cells of the dense incident layer (a wavelength of 0.33 um in it).
DENSE_CELLS = 12
#: |S - closed form| of the dense cells on the isotropic baseline: 3.3e-7 where
#: both polarizations propagate in the lower medium and 2.3e-6 where both are
#: totally reflected (the same mesh, the specular order declared in both
#: polarizations), so 10 times the larger. The anisotropic cells measure 2.2e-6
#: at most.
DENSE_TOL = 2.5e-5


@pytest.fixture(scope="module")
def dense_mesh(tmp_path_factory):
    layers = [("low", D_LOW, CELLS[0]), ("up", H_UP, DENSE_CELLS)]
    return pc.flat_cell_mesh(tmp_path_factory.mktemp("dense"), layers, LATERAL_CELLS)


@pytest.mark.parametrize("case", PAST_CONE)
def test_one_polarization_past_its_cone_is_totally_reflected(dense_mesh, case):
    p, ratio, passing, blocked = PAST_CONE[case]
    theta = math.degrees(math.asin(ratio / math.sqrt(DENSE)))
    s11, s21, kt = _entries(dense_mesh, p, theta, 0.0, passing, incident=DENSE)
    c11, c21 = _closed(p, kt, passing, incident=DENSE)
    assert abs(s11 - c11) <= DENSE_TOL
    assert abs(s21 - c21) <= DENSE_TOL
    # the blocked polarization: |r| = 1 (the lower medium's admittance is
    # imaginary), with the phase of the closed form
    s11, _, kt = _entries(dense_mesh, p, theta, 0.0, blocked, incident=DENSE)
    c11, _ = _closed(p, kt, blocked, incident=DENSE)
    assert abs(c11) == pytest.approx(1.0, rel=1e-12, abs=0)
    assert abs(s11 - c11) <= DENSE_TOL


#: An isotropic eps 2.25 under the dense layer, through the parameters of the
#: closed form (equal principal values are the isotropic medium).
ISOTROPIC = {"eps_t": 2.25, "eps_n": 2.25, "mu_t": 1.0, "mu_n": 1.0}


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_a_plain_face_past_its_light_cone_totally_reflects(dense_mesh, pol):
    # kappa = 1.8 k0 is past the cone of the plain eps 2.25 medium (1.5 k0) in
    # both polarizations: no order propagates behind z_min, and the ports come
    # from floquet_ports alone. The face stays a Floquet face through its
    # evanescent specular pair; a face with no port would be PMC, whose |S11|
    # is also 1 but at another phase (3e-2 from the closed form, measured at
    # p = 2 on the coarser cell, against DENSE_TOL).
    bare = _model(dense_mesh, gfem.Material(eps_r=ISOTROPIC["eps_t"]), DENSE)
    theta = math.asin(1.8 / math.sqrt(DENSE))
    k = bare.bloch_wave_vector("z_max", F, theta=theta)
    low = gfem.diffraction.floquet_ports(bare, "z_min", F, wave_vector=k)
    assert [port.name for port in low] == ["z_min (0, 0) TE", "z_min (0, 0) TM"]
    top = gfem.diffraction.floquet_ports(bare, "z_max", F, wave_vector=k)
    model = bare.replace(ports=[*top, *low])
    s = _solve(model, k, pol).s
    column = f"z_max (0, 0) {pol}"
    kt = float(np.linalg.norm(k))
    c11, _ = _closed(ISOTROPIC, kt, pol, incident=DENSE)
    assert abs(c11) == pytest.approx(1.0, rel=1e-12, abs=0)
    assert abs(complex(s[column, column][0]) - c11) <= DENSE_TOL
    # a row reads exactly 0 where its order carries no power across a lossless
    # face (Re Y = 0): the port's row factor is held at zero, not computed
    for row in ("z_min (0, 0) TE", "z_min (0, 0) TM"):
        assert complex(s[row, column][0]) == 0


# --- a lossy transverse-isotropic medium ---------------------------------------------

#: Loss tangents along the face (t) and along the normal (n) of the c-cut.
LOSS_T, LOSS_N = 0.02, 0.05


def _lossy_cell(mesh):
    medium = gfem.Material(
        eps_r=(CUT["eps_t"], CUT["eps_t"], CUT["eps_n"]),
        tan_delta=(LOSS_T, LOSS_T, LOSS_N),
    )
    return _model(mesh, medium)


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_the_lossy_medium_dissipates_the_power_that_crosses_the_interface(mesh, pol):
    bare = _lossy_cell(mesh)
    theta = 40.0
    k = bare.bloch_wave_vector("z_max", F, theta=math.radians(theta))
    model = _declare(bare, k)
    column = f"z_max (0, 0) {pol}"
    problem = gfem.Driven(frequency=F, wave_vector=k, excite=[column], keep_fields=[F])
    result = gfem.solve(model, problem, options=OPTIONS)
    kt = float(np.linalg.norm(k))
    # eps_axis (1 - i tan_delta_axis): the permittivity of each principal axis
    eps_t = CUT["eps_t"] * (1 - 1j * LOSS_T)
    eps_n = CUT["eps_n"] * (1 - 1j * LOSS_N)
    y1, _ = pc.fresnel_admittance(F, kt, 1.0, pol)
    y2, g2 = pc.uniaxial_fresnel(F, kt, eps_t, eps_n, pol)
    r = (y1 - y2) / (y1 + y2)
    expected = (1 - abs(r) ** 2) * (1 - math.exp(-2 * g2.real * D_LOW * pc.UM))
    power = gfem.dissipated_power(result.e_field(F, column), model=model)
    assert abs(float(power["low"]) - expected) <= 2 * S_TOL
    # structurally exact, not a comparison of two computations: the air's
    # -Im eps_eff is exactly 0, so each term of its loss integral is a product
    # with an exact zero (dissipated_power documents a lossless region at 0.0)
    assert float(power["up"]) == 0.0


# --- the face deeper in the same medium ---------------------------------------------


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_the_face_at_two_depths_differs_by_the_propagation_in_between(
    tmp_path_factory, mesh, pol
):
    # two cells of one medium, 0.3 and 0.45 um deep: the reflection is the
    # same, and the transmission differs by exp(-gamma (d2 - d1)) with the
    # table's own gamma (the closed form of both is checked above; this holds
    # the table's propagation constant to the meshed field)
    deep = pc.flat_cell_mesh(
        tmp_path_factory.mktemp("deep"),
        [("low", 1.5 * D_LOW, int(1.5 * CELLS[0])), ("up", H_UP, CELLS[1])],
        LATERAL_CELLS,
    )
    p = MAGNETIC
    a11, a21, kt = _entries(mesh, p, 50.0, 30.0, pol)
    b11, b21, _ = _entries(deep, p, 50.0, 30.0, pol)
    _, gamma = pc.uniaxial_fresnel(
        F, kt, p["eps_t"], p["eps_n"], pol, mu_t=p["mu_t"], mu_n=p["mu_n"]
    )
    delta = 0.5 * D_LOW * pc.UM
    # each entry is good to S_TOL; the ratio divides by |S21| >= 0.8 here
    assert abs(a11 - b11) <= 2 * S_TOL
    assert abs(b21 / a21 - cmath.exp(-gamma * delta)) <= 2 * S_TOL / 0.8


# --- the equal-valued medium is the isotropic one ----------------------------------


def test_equal_principal_values_give_the_isotropic_cell(mesh):
    field = gfem.MaterialField(
        eps_r=jnp.full(3, 2.25),
        mu_r=jnp.full(3, 1.3),
        axes=AXES,
    )
    scalar = gfem.Material(eps_r=2.25, mu_r=1.3)
    out = []
    for medium in (scalar, field):
        bare = _model(mesh, medium)
        k = bare.bloch_wave_vector("z_max", F, theta=0.6, phi=0.4)
        model = _declare(bare, k)
        out.append(np.asarray(_solve(model, k, "TM").s.values))
    # both cells solve one linear system whose entries differ by round-off
    # (the tensor path multiplies by exactly 1.0 ratios and assembles a diagonal
    # tensor): S differs by at most cond(A) * eps_mach, and cond(A) of this
    # 4-cell-wide order-3 cell is below 1e4, so cond * eps_mach <= 1.1e-12 and
    # 1e-12 is the bound's scale (1.1e-15 measured, the entries being O(1)).
    np.testing.assert_allclose(out[1], out[0], rtol=0, atol=1e-12)


# --- the refusals of a medium with one index per polarization ----------------------


@pytest.fixture(scope="module")
def uniaxial(mesh):
    """The c-cut cell with its ports declared at normal incidence."""
    return _declare(_model(mesh, _medium(CUT)), None)


def test_bloch_wave_vector_needs_the_polarization_behind_the_medium(mesh):
    model = _model(mesh, _medium(CUT))
    with pytest.raises(
        ValueError, match=r"pass polarization='TE' or polarization='TM'"
    ):
        model.bloch_wave_vector("z_min", F, theta=0.3)
    # the isotropic incident face ignores the keyword: one index for both
    a = model.bloch_wave_vector("z_max", F, theta=0.3)
    b = model.bloch_wave_vector("z_max", F, theta=0.3, polarization="TM")
    assert a == b


@pytest.mark.parametrize("pol", POLARIZATIONS)
@pytest.mark.parametrize("p", [CUT, MAGNETIC], ids=["c-cut", "magnetic"])
def test_bloch_wave_vector_is_the_wave_of_that_polarization_at_that_angle(mesh, p, pol):
    model = _model(mesh, _medium(p))
    theta, phi = math.radians(35.0), math.radians(20.0)
    k = np.array(
        model.bloch_wave_vector("z_min", F, theta=theta, phi=phi, polarization=pol)
    )
    kappa = float(np.linalg.norm(k))
    # the wave vector (kappa, kz) of the dispersion relation, at angle theta from
    # the normal: tan(theta) = kappa / kz. Solved from the textbook relation
    # kappa^2 / D + kz^2 / (eps_t mu_t) = k0^2 with D = eps_t mu_n (TE) or
    # eps_n mu_t (TM); kappa = K sin(theta), kz = K cos(theta).
    k0 = 2 * math.pi * F / pc.C0
    den = p["eps_t"] * p["mu_n"] if pol == "TE" else p["eps_n"] * p["mu_t"]
    kz = kappa / math.tan(theta)
    # round-off: a handful of operations on O(k0) numbers, 1e-14 relative
    assert kappa**2 / den + kz**2 / (p["eps_t"] * p["mu_t"]) == pytest.approx(
        k0**2, rel=1e-13, abs=0
    )
    assert math.atan2(k[1], k[0]) == pytest.approx(phi, rel=1e-13, abs=0)


@pytest.mark.parametrize("pol", POLARIZATIONS)
@pytest.mark.parametrize("p", [CUT, MAGNETIC], ids=["c-cut", "magnetic"])
def test_a_traced_angle_differentiates_the_wave_vector_of_its_polarization(
    mesh, p, pol
):
    model = _model(mesh, _medium(p))
    theta, phi = 0.61, 0.35
    k0 = 2 * math.pi * F / pc.C0
    den = p["eps_t"] * p["mu_n"] if pol == "TE" else p["eps_n"] * p["mu_t"]
    ref = p["eps_t"] * p["mu_t"]

    def k(t, ph):
        return model.bloch_wave_vector("z_min", F, theta=t, phi=ph, polarization=pol)

    jac_t, jac_p = jax.jacfwd(k, argnums=(0, 1))(theta, phi)
    # kappa = k0 s q^(-1/2), q = s^2 / D + c^2 / (eps_t mu_t), s = sin theta,
    # c = cos theta: d kappa / d theta = k0 (c q^(-1/2) - s q^(-3/2) s c (1 / D
    # - 1 / (eps_t mu_t)))
    s, c = math.sin(theta), math.cos(theta)
    q = s**2 / den + c**2 / ref
    kappa = k0 * s / math.sqrt(q)
    dkappa = k0 * (c / math.sqrt(q) - s * q**-1.5 * s * c * (1 / den - 1 / ref))
    unit = np.array([math.cos(phi), math.sin(phi), 0.0])
    dunit = np.array([-math.sin(phi), math.cos(phi), 0.0])
    # a handful of operations on O(k0) numbers: a few ulp (1e-15) relative, so
    # 1e-13 relative to k0 leaves 100x
    scale = k0
    np.testing.assert_allclose(
        np.asarray(jac_t), dkappa * unit, rtol=0, atol=1e-13 * scale
    )
    np.testing.assert_allclose(
        np.asarray(jac_p), kappa * dunit, rtol=0, atol=1e-13 * scale
    )
    # the traced value is the concrete one
    np.testing.assert_allclose(
        np.asarray(k(jnp.asarray(theta), jnp.asarray(phi))),
        np.asarray(k(theta, phi)),
        rtol=0,
        atol=1e-13 * scale,
    )


def test_angle_sweep_refuses_the_medium(uniaxial):
    with pytest.raises(
        NotImplementedError, match=r"angle_sweep: .*transverse-isotropic"
    ):
        gfem.diffraction.angle_sweep(
            uniaxial, [F], surface="z_min", theta=[0.1], options=OPTIONS
        )


def test_a_fixed_angle_sweep_refuses_an_excited_face_of_the_medium(mesh):
    k = _model(mesh, _medium(CUT)).bloch_wave_vector(
        "z_min", F, theta=0.3, polarization="TE"
    )
    problem = gfem.Driven(
        frequency=[F, 1.1 * F],
        wave_vector=k,
        wave_vector_frequency=F,
        excite=["z_min (0, 0) TE"],
        keep_fields=False,
    )
    with pytest.raises(ValueError, match=r"fixed-angle sweep.*transverse-isotropic"):
        gfem.solve(_declare(_model(mesh, _medium(CUT)), k), problem, options=OPTIONS)


@pytest.mark.parametrize(
    ("tan_delta", "pol"),
    [((0.0, 0.0, LOSS_N), "TM"), ((LOSS_T, LOSS_T, 0.0), "TE")],
    ids=["normal loss", "tangential loss"],
)
def test_a_port_behind_a_medium_that_loses_along_one_axis_is_not_excited(
    mesh, tan_delta, pol
):
    # a loss along the normal alone makes eps_n mu_t complex: the TM wave of
    # the medium decays, and an incident plane wave from inside it would be
    # unbounded, as with a loss along the face
    medium = gfem.Material(
        eps_r=(CUT["eps_t"], CUT["eps_t"], CUT["eps_n"]), tan_delta=tan_delta
    )
    model = _declare(_model(mesh, medium), None)
    column = f"z_min (0, 0) {pol}"
    problem = gfem.Driven(frequency=F, excite=[column], keep_fields=False)
    with pytest.raises(
        ValueError,
        match=rf"FloquetPort '{re.escape(column)}' .* cannot be excited: the "
        r"medium behind 'z_min' absorbs",
    ):
        gfem.solve(model, problem, options=OPTIONS)


def test_a_traced_principal_value_is_refused_by_name(mesh):
    def build(eps_n):
        medium = gfem.MaterialField(
            eps_r=jnp.stack([jnp.asarray(2.25), jnp.asarray(2.25), eps_n]),
            axes=AXES,
        )
        return _declare(_model(mesh, medium), None)

    with pytest.raises(gfem.NonDifferentiableError, match="eps_r"):
        jax.grad(lambda e: build(e).materials["low"].eps_r.sum())(5.0)


def test_the_retrieval_refuses_the_medium(uniaxial):
    result = gfem.solve(
        uniaxial,
        gfem.Driven(
            frequency=F,
            excite=["z_max (0, 0) TE", "z_max (0, 0) TM"],
            keep_fields=False,
        ),
        options=OPTIONS,
    )
    with pytest.raises(
        NotImplementedError, match=r"effective_medium: .*transverse-iso"
    ):
        gfem.diffraction.effective_medium(result, "z_max", "z_min", model=uniaxial)


def test_the_cell_response_refuses_the_medium(uniaxial):
    with pytest.raises(NotImplementedError, match=r"cell_response: .*transverse-iso"):
        gfem.diffraction.cell_response(
            lambda _p, _dp: uniaxial,
            [0.0, 0.1],
            frequency=[F],
            excite=["z_max (0, 0) TE"],
            options=OPTIONS,
        )
