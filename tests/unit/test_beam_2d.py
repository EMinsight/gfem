r"""The Gaussian beam on a 2D model: closed form, 1 W/m, limits, gradient, focal values.

No FEM. The closed form of `gfem._beam2d` is checked against what it must be,
independently of itself: the periodic trapezoid of its angular spectrum, the
Poynting flux through lines across the beam, the paraxial and plane-wave
limits and fourth-order differences. Lengths in wavelengths of 1.55 um.
"""

import math

import numpy as np
import pml_cases as pc
import pytest
import scipy.constants as const
from scipy.integrate import quad
from scipy.special import i0e, i1e

import gfem
from gfem import _beam2d

LAM = 1.55e-6
K = 2 * math.pi / LAM
F = const.c / LAM
ETA = const.mu_0 * const.c
AIR = gfem.Background(gfem.Material())
EPS = np.finfo(float).eps


def _beam(kw0, **kwargs):
    args = {"theta": math.pi / 2, "polarization": "TM"} | kwargs
    return gfem.GaussianBeam("b", waist=kw0 / K, **args)


def _trapezoid(t, s, kw0, nodes):
    """The angular spectrum of :math:`u` by the periodic trapezoid, ``nodes`` angles."""
    a = kw0**2 / 2
    alpha = 2 * np.pi * np.arange(nodes) / nodes
    weight = (1 + np.cos(alpha)) * np.exp(a * (np.cos(alpha) - 1))
    phase = np.exp(-1j * K * (np.outer(t, np.sin(alpha)) + np.outer(s, np.cos(alpha))))
    return phase @ weight / nodes


@pytest.mark.parametrize("kw0", [0.2, 1, 5, 20])
def test_the_closed_form_is_the_angular_spectrum(kw0):
    rng = np.random.default_rng(0)
    t, s = rng.uniform(-10 * LAM, 10 * LAM, (2, 200))
    t[:3], s[:3] = 0.0, [0.0, 1e-9 * LAM, -1e-9 * LAM]  # the focus, to the series
    u, _, _ = _beam2d.profile(t, s, K, kw0 / K)
    a = kw0**2 / 2
    nodes = math.ceil(math.e * (K * np.hypot(t, s).max() + a) / 2) + 40
    got = _trapezoid(t, s, kw0, nodes)
    # the trapezoid's aliasing error is below e^-39 of u(0) at this node count
    # (the Fourier coefficients decay like (e|X|/2n)^n with |X| <= kr + a); the
    # closed form errs by about eps a (AMOS at |X| ~ a, measured 3e-15 to
    # 4e-14 for kw0 <= 20, so eps a = 2e-14 at kw0 = 20); the sum of the nodes adds
    # sqrt(n) eps and the phases k r eps = 1e-14. 1e-13 is a factor of 4 above
    # their sum at kw0 = 20.
    u0 = i0e(a) + i1e(a)
    assert np.abs(u - got).max() <= 1e-13 * u0


def _flux(beam, s0, *, n=2001):
    """The flux of the beam through the line at ``s0`` from its focus, W/m."""
    k_, w0 = K, beam.waist
    b = k_ * w0**2 / 2
    half = 8 * w0 * math.sqrt(1 + (s0 / b) ** 2)
    t = np.linspace(-half, half, n)
    # the beam along +x at phi = 0 has its axis along x and t along y
    points = np.stack([np.full(n, s0), t], axis=1)
    e, h = _beam2d.fields(beam, AIR, points, F)
    # S . x-hat = (1/2) Re(E x H*)_x
    sx = 0.5 * np.real(e[:, 1] * np.conj(h[:, 2]) - e[:, 2] * np.conj(h[:, 1]))
    # the step from the window, not t[1] - t[0]: that difference of two numbers
    # of size half loses their rounding, eps half, against h = 2 half/(n - 1),
    # so it errs by up to eps (n - 1)/2 = 2.2e-13 relative at n = 2001
    return np.sum(sx) * (2 * half / (n - 1))


@pytest.mark.parametrize("polarization", ["TM", "TE"])
@pytest.mark.parametrize("s0", [0.0, 3 * LAM, -10 * LAM])
def test_a_beam_carries_1_w_per_m_through_a_line_across_it(polarization, s0):
    kw0 = 10.0
    power = _flux(_beam(kw0, polarization=polarization), s0)
    # The window (8 w, field e^-64 at its ends) and the grid (0.013 lambda, against
    # a band limit of 2 k) leave neither truncation nor aliasing: the same sum of
    # the fields evaluated to 40 digits gives 1 to 4e-17. What remains is the
    # closed form's round-off: the Bessel functions at |X| ~ a = (k w0)^2/2 = 50
    # are conditioned like e^(|Im X|), so a rounded X costs eps a of the field,
    # coherent along the line. Measured against 40 digits, E_z and H_y both err
    # by 0.5 to 0.93 eps a of their peak (no extra loss in the gradient), so the
    # product E H* errs by at most 2 eps a; the sum adds log2(n) eps/2 = 1e-15.
    # Measured |P' - 1|: 3e-15 to 1e-14 on grids of 401 to 8001 points at the
    # three lines. The gate 3 eps a = 3.3e-14 adds one eps a for the constant
    # of the Bessel routine's own error.
    a = kw0**2 / 2
    assert abs(power - 1.0) <= 3 * EPS * a


@pytest.mark.parametrize("kw0", [0.01, 0.2, 1, 3])
def test_the_power_integral_equals_adaptive_quadrature(kw0):
    c = kw0**2

    def weight(alpha):
        return (1 + np.cos(alpha)) ** 2 * np.exp(c * (np.cos(alpha) - 1))

    forward = quad(weight, -np.pi / 2, np.pi / 2, epsabs=0, epsrel=1.2e-14, limit=500)[
        0
    ]
    backward = quad(
        weight, np.pi / 2, 3 * np.pi / 2, epsabs=0, epsrel=1.2e-14, limit=500
    )[0]
    want = forward - backward
    # quad's smallest accepted epsrel is 50 eps = 1.1e-14; asked 1.2e-14 of each
    # of the forward and backward integrals. The forward one is at most 1.09 K
    # (the backward share is below 0.09 of K), so want = K carries at most
    # 1.2e-14 (1.09 + 0.09) = 1.42e-14 relative error, and the closed form
    # adds a few eps (4 eps = 9e-16): 1.5e-14 in all, gate 2e-14. Measured
    # 1e-16 to 9e-16, quad's estimate being pessimistic on an entire integrand
    assert abs(_beam2d.power_integral(c) / want - 1) <= 2e-14


def test_the_focal_field_approaches_the_paraxial_one():
    kw0 = 100.0
    w0 = kw0 / K
    _, e0 = _beam2d.amplitude(K, ETA, w0)
    paraxial = math.sqrt(2 * ETA / (w0 * math.sqrt(math.pi / 2)))
    # E0 = E_par (1 - 1/(16 (k w0)^2) + O((k w0)^-4)): the next term is of order
    # one over 1e4 times a coefficient of order one, so 1e-3 on a quantity
    # whose limit is -1/16 holds with a factor of 10; round-off (kw0)^2 eps = 1e-12
    assert abs((e0 / paraxial - 1) * kw0**2 + 1 / 16) <= 1e-3


def test_the_profile_approaches_the_paraxial_gaussian():
    kw0 = 30.0
    w0 = kw0 / K
    b = K * w0**2 / 2
    s = 0.7 * b
    t = np.linspace(-3 * w0, 3 * w0, 7)
    w = w0 * math.sqrt(1 + (s / b) ** 2)
    radius = s * (1 + (b / s) ** 2)
    gouy = math.atan(s / b)
    paraxial = (
        math.sqrt(w0 / w)
        * np.exp(-(t**2) / w**2)
        * np.exp(-1j * K * s - 1j * K * t**2 / (2 * radius) + 0.5j * gouy)
    )
    u, _, _ = _beam2d.profile(t, np.full_like(t, s), K, w0)
    u0 = _beam2d.profile(0.0, 0.0, K, w0)[0]
    # the paraxial profile is the leading term of an expansion in 1/(k w0)^2 =
    # 1.1e-3; the next one is of that order times a coefficient below 2
    # (measured 4.7e-4)
    assert np.abs(u / u0 - paraxial).max() <= 2e-3


def test_a_wide_beam_is_a_plane_wave_near_its_focus():
    kw0 = 1000.0
    w0 = kw0 / K
    rng = np.random.default_rng(1)
    r = rng.uniform(0.5 * LAM, 2 * LAM, 100)
    angle = rng.uniform(0, 2 * np.pi, 100)
    t, s = r * np.sin(angle), r * np.cos(angle)
    u, _, _ = _beam2d.profile(t, s, K, w0)
    u0 = _beam2d.profile(0.0, 0.0, K, w0)[0]
    # the departure is the Gaussian drop t^2/w0^2 (1 - t^2/(2 w0^2) at most) plus
    # a Gouy phase and curvature of order s/b = 2 k s/(k w0)^2: for k r >= 3
    # the Gouy phase k r/1e6 stays below the (k r/1000)^2 of the gate; the
    # closed form's own error is 6e-11 there, far below (k r/1000)^2 >= 1e-5
    assert np.all(np.abs(u / u0 - np.exp(-1j * K * s)) < (r / w0) ** 2)


@pytest.mark.parametrize("kw0", [1.0, 5.0])
def test_the_gradient_equals_fourth_order_differences(kw0):
    w0 = kw0 / K
    rng = np.random.default_rng(2)
    t, s = rng.uniform(-3 * LAM, 3 * LAM, (2, 50))
    h = 1e-3 / K
    _, du_dt, du_ds = _beam2d.profile(t, s, K, w0)

    def u(dt, ds):
        return _beam2d.profile(t + dt, s + ds, K, w0)[0]

    def diff(axis):
        d = [(h, 0.0), (0.0, h)][axis]
        f = {m: u(m * d[0], m * d[1]) for m in (-2, -1, 1, 2)}
        return (8 * (f[1] - f[-1]) - (f[2] - f[-2])) / (12 * h)

    scale = K * np.abs(_beam2d.profile(0.0, 0.0, K, w0)[0])
    # u is a superposition of plane waves with |k| = K and weights summing to u(0),
    # so |u^(5)| <= K^5 u(0): truncation h^4 |u^(5)|/30 = (K h)^4/30 K u(0) =
    # 3e-14 of K u(0); round-off of the four terms, 18 eps |u| / (12 h) = 1.7e-13
    # of K u(0) (K h = 1e-3), plus the closed form's own noise eps a/(K h) =
    # 1.4e-12 at kw0 = 5 (a = 12.5). Their sum is below 2e-12; 1e-11 keeps a
    # factor of 5 and is far below the 1e-9 the consumers need.
    assert np.abs(du_dt - diff(0)).max() <= 1e-11 * scale
    assert np.abs(du_ds - diff(1)).max() <= 1e-11 * scale


@pytest.mark.parametrize("phi", [0.0, 0.7])
def test_the_beam_solves_helmholtz_and_maxwell(phi):
    beam = _beam(3.0, phi=phi, polarization="TE")
    rng = np.random.default_rng(3)
    points = rng.uniform(-2 * LAM, 2 * LAM, (20, 2))
    h = _beam2d.fields(beam, AIR, points, F)[1]
    step = 1e-3 / K

    def curl_e_z(shift):
        # (curl E)_z = d_x E_y - d_y E_x by central differences
        ex = _beam2d.fields(beam, AIR, points + shift[0], F)[0]
        ey = _beam2d.fields(beam, AIR, points - shift[0], F)[0]
        fx = _beam2d.fields(beam, AIR, points + shift[1], F)[0]
        fy = _beam2d.fields(beam, AIR, points - shift[1], F)[0]
        return (ex[:, 1] - ey[:, 1]) / (2 * step) - (fx[:, 0] - fy[:, 0]) / (2 * step)

    shifts = (np.array([step, 0.0]), np.array([0.0, step]))
    omega_mu = K * ETA
    # curl E = -i omega mu H, so H_z = -(curl E)_z / (i k eta); the second-order
    # central difference has truncation (K step)^2/6 = 1.7e-7 of K |E| (|E| ~ the
    # scale of H_z eta)
    got = -curl_e_z(shifts) / (1j * omega_mu)
    scale = np.abs(h[:, 2]).max()
    assert np.abs(got - h[:, 2]).max() <= 2e-7 * scale


@pytest.mark.parametrize("kw0", [0.2, 3.0])
def test_the_sign_map_at_the_focus(kw0):
    focus = np.zeros((1, 2))
    _, e0 = _beam2d.amplitude(K, ETA, kw0 / K)
    tm = _beam2d.scalar(_beam(kw0), AIR, focus, F, "Ez")
    te = _beam2d.scalar(_beam(kw0, polarization="TE"), AIR, focus, F, "Hz")
    # both are closed forms of the same operations: u(0) is real, so the
    # imaginary parts are exactly zero and the real ones equal to a few eps
    assert tm[0] == pytest.approx(-e0, rel=1e-14, abs=0)
    assert ETA * te[0] == pytest.approx(e0, rel=1e-14, abs=0)
    assert abs(tm[0].imag) <= 1e-14 * e0


@pytest.fixture(scope="module")
def model_2d():
    import source2d_cases

    mesh = gfem.Mesh.from_gmsh(source2d_cases.disk_in_square(), length_unit="um")
    air = gfem.Material()
    return gfem.Model(
        mesh,
        materials={"disk": air, "air": air},
        boundaries=[gfem.Absorbing("outer")],
        background=air,
    )


@pytest.fixture(scope="module")
def model_3d(tmp_path_factory):
    mesh = gfem.Mesh.from_gmsh(
        pc.box(tmp_path_factory.mktemp("beam") / "b.msh", pc.SIDES, cells=2)
    )
    air = gfem.Material()
    return gfem.Model(
        mesh, materials={"air": air, "pml": air}, pml=gfem.PML("pml"), background=air
    )


@pytest.mark.parametrize("kw0", [0.1, 1.0, 10.0])
def test_focal_values_on_a_2d_model(model_2d, kw0):
    beam = _beam(kw0)
    _, e0 = _beam2d.amplitude(K, ETA, kw0 / K)
    # the same operations as the method's: equal to a few eps (1e-14)
    assert beam.focal_field(F, model=model_2d) == pytest.approx(e0, rel=1e-14, abs=0)
    assert beam.focal_intensity(F, model=model_2d) == pytest.approx(
        e0**2 / (2 * ETA), rel=1e-14, abs=0
    )


def test_focal_field_is_the_floorless_2d_value_and_still_refused_on_3d(
    model_2d, model_3d
):
    beam = _beam(0.1)
    assert beam.focal_field(F, model=model_2d) > 0
    with pytest.raises(ValueError, match=r"k w0 = 0\.1 .* below 0\.2"):
        beam.focal_field(F, model=model_3d)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"focus": (0.0, 0.0, 1e-7)}, ValueError, r"invariant along z.*z = 0"),
        ({"theta": 0.3}, NotImplementedError, r"theta=0\.3.*theta must be pi/2"),
        ({"polarization": "TE"}, NotImplementedError, r"is TE.*solves Ez.*'TM'"),
        ({"polarization": "RCP"}, NotImplementedError, r"RCP.*mixes TM"),
    ],
)
def test_a_beam_a_2d_model_cannot_take_is_refused(kwargs, error, match):
    with pytest.raises(error, match=match):
        gfem.Driven(F, sources=_beam(3.0, **kwargs), polarization="Ez")


@pytest.mark.parametrize("read", ["focal_field", "focal_intensity"])
def test_the_focal_values_refuse_a_beam_out_of_the_plane(model_2d, read):
    beam = _beam(3.0, theta=0.3)
    with pytest.raises(NotImplementedError, match=r"theta=0\.3.*theta must be pi/2"):
        getattr(beam, read)(F, model=model_2d)
