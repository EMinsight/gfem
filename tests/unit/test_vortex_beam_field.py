r"""The Laguerre-Gaussian, radial and azimuthal beams' field on the host.

Evaluated where a solve evaluates a beam, and checked against what it must be
independently of its closed form: the angular spectrum of real plane waves it
is a superposition of, Maxwell's equations by automatic differentiation, 1 W
and :math:`J_z\omega/P = m` through planes normal to the axis, the radial
beam's focal :math:`E_z`, the scaled spherical Bessel functions of SciPy, and
the Gaussian beam at charge 0. Wavelength 1 um in vacuum, :math:`k = 2\pi/`um.

Every tolerance is derived where it stands. :math:`\varepsilon = 2.2\times
10^{-16}` is the double-precision unit round-off.
"""

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as const
from scipy import special

import gfem
from gfem import _beam, _vortex

ETA = const.mu_0 * const.c
UM = 1e-6
F = const.c / UM
K = 2 * math.pi / UM
OMEGA = 2 * math.pi * F
AIR = gfem.Background(gfem.Material())
JONES = {
    "TM": (1.0, 0.0),
    "TE": (0.0, 1.0),
    "RCP": (math.sqrt(0.5), -1j * math.sqrt(0.5)),
    "LCP": (math.sqrt(0.5), 1j * math.sqrt(0.5)),
}
#: (charge, polarization): the kinds and charges the checks run over.
CASES = [
    (0, "TM"),
    (0, "RCP"),
    (1, "TM"),
    (-1, "RCP"),
    (2, "LCP"),
    (-3, "TE"),
    (5, (0.6, 0.8j)),
    (10, "RCP"),
    (-20, "TM"),
    (0, "radial"),
    (0, "azimuthal"),
]


@dataclass(frozen=True)
class Source:
    """The duck-typed source the field is evaluated for."""

    waist: float
    charge: int = 0
    polarization: object = "TM"
    focus: tuple = (0.0, 0.0, 0.0)
    theta: float = 0.0
    phi: float = 0.0
    name: str = "v"


def _source(kw0, charge=0, polarization="TM", **kwargs):
    return Source(waist=kw0 / K, charge=charge, polarization=polarization, **kwargs)


def _jones(polarization):
    pair = (
        JONES.get(polarization, polarization)
        if polarization
        not in (
            "radial",
            "azimuthal",
        )
        else (1.0, 0.0)
    )
    pair = np.asarray(pair, complex)
    return pair / np.linalg.norm(pair)


def _label(charge, polarization):
    return f"l={charge:+d}-{polarization if isinstance(polarization, str) else 'jones'}"


CASE_IDS = [_label(c, p) for c, p in CASES]


def _points(source, count, seed=1):
    """Random points and the special ones: the focus, the axis, the ring."""
    rng = np.random.default_rng(seed)
    w0 = source.waist
    n = max(abs(source.charge), 1)
    ring = w0 * math.sqrt(n / 2)
    rho = rng.uniform(0, ring + 2 * w0, count)
    angle = rng.uniform(0, 2 * np.pi, count)
    z = rng.uniform(-1.5, 1.5, count) * K * w0**2 / 2
    random = np.stack([rho * np.cos(angle), rho * np.sin(angle), z], axis=1)
    special_points = [
        [0, 0, 0],
        [0, 0, 0.3 * K * w0**2 / 2],
        [1e-9 * w0, 0, 0],
        [ring, 0, 0],
    ]
    return np.concatenate([random, np.array(special_points, float)])


def _ring_points(source, count=9):
    """Lines through the ring: the focal plane and a plane just past it.

    In the focal plane :math:`X^2 = k^2(\rho^2 - b^2)` is real and negative
    inside :math:`\rho = b`, where the special functions are hardest.
    """
    w0 = source.waist
    b = K * w0**2 / 2
    ring = w0 * math.sqrt(max(abs(source.charge), 1) / 2)
    rho = np.linspace(0.1, 1.8, count) * ring
    lines = [
        np.stack([rho * math.cos(angle), rho * math.sin(angle), np.full(count, z)], 1)
        for z, angle in ((0.0, 0.3), (0.02 * b, 1.9))
    ]
    return np.concatenate(lines)


#: (k w0, charge, polarization) of the high charges whose ring lies where the
#: special functions are evaluated at :math:`X^2` near the negative real axis.
RING_CASES = [
    (7.0, 17, "TM"),
    (7.0, -20, "RCP"),
    (9.0, -17, "LCP"),
    (9.0, 20, (0.6, 0.8j)),
    (10.0, 17, "TE"),
    (10.0, -20, "TM"),
]
RING_IDS = [f"kw0={k:g}-{_label(c, p)}" for k, c, p in RING_CASES]


# --- the scaled spherical Bessel functions ---


@pytest.mark.parametrize("n", [0, 1, 2, 5, 10, 20, 22])
def test_scaled_bessel_functions_match_scipy_at_complex_argument(n):
    # a = 15: e^{-a} j_n(X)/X^n stays far from overflow, |Im X| <= a as in a
    # beam. The error is scaled by the size the scaled function can have,
    # e^{|Im X| - a}/((2n+1)!! + |X|^{n+1}): near a zero of j_n a relative
    # error is meaningless. Both sides carry the round-off of j_n at complex
    # argument (a few eps times the cancellation of its series or recurrence,
    # about (2n+3)^2 eps = 4e-13 at n = 22 at worst), so the gate is 1e-12
    # for n <= 20 and 2e-12 above.
    a = 15.0
    radius = np.array([0.05, 0.3, 0.9, 2.0, 5.0, 10.0, 17.0, 25.0, 35.0])
    angle = np.linspace(0, np.pi, 9)
    x = np.outer(radius, np.exp(1j * angle)).ravel()
    x = x[np.abs(x.imag) <= a]
    ours = _vortex._scaled(x**2, a, n, np)[n]
    reference = math.exp(-a) * special.spherical_jn(n, x) / x**n
    envelope = np.exp(np.abs(x.imag) - a) / (
        math.prod(range(1, 2 * n + 2, 2)) + np.abs(x) ** (n + 1)
    )
    error = np.abs(ours - reference) / (np.abs(reference) + envelope)
    assert error.max() < (1e-12 if n <= 20 else 2e-12)


@pytest.mark.parametrize("kw0", [7.0, 9.0, 10.0])
@pytest.mark.parametrize("n", [17, 20])
def test_scaled_bessel_functions_match_scipy_through_the_ring(kw0, n):
    # X^2 = (k rho)^2 + (kz + ia)^2 at the waists and charges of a beam, on
    # lines k rho in [0, 1.6 max(a, k rho_ring)] in the focal plane and planes
    # past it, orders n to n + 2 as the field uses them. The error is scaled
    # by |g_m| + |X g_{m+1}|, the local size of the two solutions of the
    # recurrence, which is what an error in g_m is measured against where
    # j_m has a zero. SciPy's j_m at complex argument and ours are both
    # measured within 2e-14 of 60-digit references there (the upward
    # recurrence alone lost up to 2e-7 at k w0 = 7, n = 20); the gate is
    # 2e-13, five times their sum.
    a = kw0**2 / 2
    ring = kw0 * math.sqrt(n / 2)
    k_rho = np.linspace(0, 1.6 * max(a, ring), 41) + 1e-3  # 0 has no x^-m
    k_z = np.array([0.0, 0.02 * a, 0.1 * a, 0.3 * a, -a])
    x2 = (k_rho[None, :] ** 2 + (k_z[:, None] + 1j * a) ** 2).ravel()
    x = np.sqrt(x2)
    ours = _vortex._scaled(x2, a, n + 2, np)
    reference = [
        math.exp(-a) * special.spherical_jn(m, x) / x**m for m in range(n, n + 4)
    ]
    for i, m in enumerate(range(n, n + 3)):
        size = np.abs(reference[i]) + np.abs(x) * np.abs(reference[i + 1])
        error = np.abs(ours[m] - reference[i]) / size
        assert error.max() < 2e-13, m


# --- the angular spectrum ---


def _spectrum_field(source, points, nu=500, extra_phi=0):
    r"""The field as the angular-spectrum integral, evaluated by quadrature.

    :math:`C_n k^2/(4\pi)\int (1+\cos\theta)e^{a(\cos\theta-1)}\sin^n\theta
    e^{-i\ell\phi}` times the Jones pattern, with the phase :math:`i^n`;
    Gauss-Legendre in :math:`\cos\theta`, trapezoidal in :math:`\phi`.
    """
    kw0 = K * source.waist
    a = kw0**2 / 2
    n, charge = abs(source.charge), source.charge
    sigma = 1 if charge >= 0 else -1
    u, wu = np.polynomial.legendre.leggauss(nu)
    nphi = 2 * int(8 * kw0 + 4 * max(n, 1) + 60) + extra_phi
    phase = 2 * np.pi * np.arange(nphi) / nphi
    uu, pp = np.meshgrid(u, phase, indexing="ij")
    weight = np.outer(wu, np.full(nphi, 2 * np.pi / nphi))
    st = np.sqrt(1 - uu**2)
    s = np.stack([st * np.cos(pp), st * np.sin(pp), uu], axis=-1)
    theta = np.stack([uu * np.cos(pp), uu * np.sin(pp), -st], axis=-1)
    azimuth = np.stack([-np.sin(pp), np.cos(pp), 0 * uu], axis=-1)
    radial = (1 + uu) * np.exp(a * (uu - 1))
    if source.polarization in ("radial", "azimuthal"):
        pattern = (radial * st)[..., None] * (
            theta if source.polarization == "radial" else azimuth
        )
        prefactor = 1j * _vortex.amplitude(source, AIR, F)
    else:
        a_tm, a_te = _jones(source.polarization)
        along_x = np.cos(pp)[..., None] * theta - np.sin(pp)[..., None] * azimuth
        along_y = np.sin(pp)[..., None] * theta + np.cos(pp)[..., None] * azimuth
        pattern = (radial * (s[..., 0] - 1j * sigma * s[..., 1]) ** n)[..., None] * (
            a_tm * along_x + a_te * along_y
        )
        prefactor = 1j**n * _vortex.amplitude(source, AIR, F)
    out = np.empty((len(points), 3), complex)
    for i, r in enumerate(points):
        wave = np.exp(-1j * K * (s @ r))
        out[i] = np.einsum("ij,ijc->c", weight * wave, pattern)
    return prefactor * K**2 / (4 * np.pi) * out


SPECTRUM_CASES = [
    (kw0, charge, polarization)
    for kw0 in (1.0, 2 * math.pi)
    for charge, polarization in CASES
    # at k w0 = 1 a charge above 10 sends most of the power backwards
    if abs(charge) <= 10 or kw0 > 3
]


@pytest.mark.parametrize(
    ("kw0", "charge", "polarization"),
    SPECTRUM_CASES,
    ids=[f"kw0={k:.3g}-{_label(c, p)}" for k, c, p in SPECTRUM_CASES],
)
def test_the_field_is_its_angular_spectrum(kw0, charge, polarization):
    # The spectrum is a polynomial of degree n + 2 in cos(theta) times
    # e^{a(cos theta - 1)}, a <= 20: 500 Gauss nodes integrate it to round-off.
    # The trapezoid in phi is exact up to harmonic N - n - 2, with N = 2(8 kw0
    # + 4n + 60) >= 140 nodes, and the harmonics of the plane waves decay as
    # J_m(k rho) with k rho <= 40 at the points: truncation below 1e-30. What
    # is left is round-off of a sum of 1e5 terms each as large as |E| times
    # the cancellation between the plane waves (largest for a high charge at
    # a small waist), plus the 3e-15 of the normalization. Measured at most
    # 1.9e-12 (charge 10 at k w0 = 1), under 1e-12 elsewhere; the gate is
    # 1e-11.
    source = _source(kw0, charge, polarization)
    points = _points(source, 6)
    ours = _vortex.values(source, AIR, points, F)
    reference = _spectrum_field(source, points)
    scale = np.abs(reference).max()
    assert np.abs(ours - reference).max() < 1e-11 * scale


@pytest.mark.parametrize(("kw0", "charge", "polarization"), RING_CASES, ids=RING_IDS)
def test_the_field_is_its_angular_spectrum_through_the_ring(kw0, charge, polarization):
    # The quadrature as above, with a <= 50 and N >= 352 nodes in phi: its
    # own error, against 700 Gauss nodes and 40 more in phi, is at most
    # 4.5e-14 of the peak field at these points, and the closed form is
    # within 4.3e-14 of it (the upward recurrence alone was 2e-11 to 8e-9
    # off here). The gate is 1e-12, ten times their sum.
    source = _source(kw0, charge, polarization)
    points = np.concatenate([_points(source, 6), _ring_points(source)])
    ours = _vortex.values(source, AIR, points, F)
    reference = _spectrum_field(source, points)
    scale = np.abs(reference).max()
    assert np.abs(ours - reference).max() < 1e-12 * scale


# --- Maxwell's equations by automatic differentiation ---


def _autodiff(source, points):
    """The field, its closed-form curl and the jacobians of both by `jacfwd`.

    One trace of `field_and_curl` gives all four: its value comes back as the
    auxiliary output of the derivative. Eager, as `jacobian` evaluates it.
    """

    def both(p):
        e, curl = _vortex.field_and_curl(source, AIR, p[None, :], F, jnp)
        parts = jnp.stack([e[0].real, e[0].imag, curl[0].real, curl[0].imag])
        return parts, parts

    jac, parts = jax.vmap(jax.jacfwd(both, has_aux=True))(jnp.asarray(points))
    jac, parts = np.asarray(jac), np.asarray(parts)  # [point, part, comp(, dir)]
    return (
        parts[:, 0] + 1j * parts[:, 1],
        parts[:, 2] + 1j * parts[:, 3],
        jac[:, 0] + 1j * jac[:, 1],
        jac[:, 2] + 1j * jac[:, 3],
    )


MAXWELL_CASES = [
    (0.2000001, -20, "TM"),  # the smallest waist, just above its round-off
    (3.0, 5, (0.6, 0.8j)),
    (3.0, 0, "radial"),
    (20.0, -3, "TE"),
    (20.0, -20, "TM"),
    # through the ring, where the downward recurrence takes over
    (7.0, 17, "TM"),
    (9.0, -20, "RCP"),
    (10.0, 20, (0.6, 0.8j)),
]


@pytest.mark.parametrize(
    ("kw0", "charge", "polarization"),
    MAXWELL_CASES,
    ids=[f"kw0={k}-{_label(c, p)}" for k, c, p in MAXWELL_CASES],
)
def test_the_field_solves_maxwell_with_a_closed_form_curl(kw0, charge, polarization):
    source = _source(kw0, charge, polarization)
    w0 = source.waist
    b = K * w0**2 / 2
    points = _points(source, 6)
    # the focal plane at the radii |X^2| = k^2 |rho^2 - b^2| = m^2, m = n,
    # n + 1, n + 2
    extra = [[b, 0, 0], [b * (1 + 1e-7), 0, 1e-7 * b], [0, b, 1e-9]]
    for m in {abs(charge), abs(charge) + 1, abs(charge) + 2, 0.5}:
        extra.append([math.sqrt(b * b + (m / K) ** 2), 0, 0])
        if b * b > (m / K) ** 2:
            extra.append([math.sqrt(b * b - (m / K) ** 2), 0, 0])
    # and where the downward recurrence hands over to the upward one, the
    # circle |X| = R and the disk |X|^2 < D |Im X|, and its series to its
    # closed forms, |X^2| = 4
    top = (1 if polarization in ("radial", "azimuthal") else abs(charge)) + 2
    radius, diameter, _ = _vortex._plan(top)
    extra.extend(
        [math.sqrt((K * b) ** 2 + shift) / K, 0, 0]
        for shift in (radius**2, -(radius**2), 4.0, -4.0, -(diameter**2))
        if (K * b) ** 2 + shift > 0
    )
    points = np.concatenate([points, np.array(extra, float), _ring_points(source)])
    field, closed_curl, jac, jac_curl = _autodiff(source, points)
    assert np.isfinite(jac).all()
    assert np.isfinite(jac_curl).all()

    def curl_of(j):
        return np.stack(
            [j[:, 2, 1] - j[:, 1, 2], j[:, 0, 2] - j[:, 2, 0], j[:, 1, 0] - j[:, 0, 1]],
            axis=1,
        )

    size = np.abs(field).max()
    # Faraday: the closed-form curl is the curl of the field
    faraday = np.abs(curl_of(jac) - closed_curl).max() / (K * size)
    # Ampere: curl curl E = k^2 E, the curl of the closed-form curl
    ampere = np.abs(curl_of(jac_curl) - K**2 * field).max() / (K**2 * size)
    div = np.abs(np.einsum("pii->p", jac)).max() / (K * size)
    div_curl = np.abs(np.einsum("pii->p", jac_curl)).max() / (K**2 * size)
    # Round-off only: autodiff is exact for the formula, whose terms are
    # polynomials of degree n + 2 in x, y times h_n..h_{n+2}; the recurrence
    # of those amplifies the round-off of its start by up to (2n+3)^2 = 1681
    # at n = 20, so at most 1681 eps = 3.7e-13 (measured at most 1.2e-13 at
    # k w0 = 0.2, 8e-15 through the rings). The gate is 1e-11, 27 times that
    # bound.
    assert faraday < 1e-11
    assert ampere < 1e-11
    assert div < 1e-11
    assert div_curl < 1e-11


# --- power and angular momentum through planes ---


def _plane_fluxes(source, z0, nr=240, extent=7.0):
    """Power and axial angular momentum flux through the plane z = z0, SI."""
    w0 = source.waist
    b = K * w0**2 / 2
    n = max(abs(source.charge), 1)
    width = w0 * math.sqrt(1 + (z0 / b) ** 2)
    radius = width * (math.sqrt(n / 2) + extent)
    t, wt = np.polynomial.legendre.leggauss(nr)
    rho, wr = radius * (t + 1) / 2, radius / 2 * wt
    nphi = 4 * abs(source.charge) + 48
    angle = 2 * np.pi * np.arange(nphi) / nphi
    rr, pp = np.meshgrid(rho, angle, indexing="ij")
    points = np.stack([rr * np.cos(pp), rr * np.sin(pp), np.full_like(rr, z0)], -1)
    points = points.reshape(-1, 3)
    weights = np.outer(wr * rho, np.full(nphi, 2 * np.pi / nphi)).ravel()
    e, curl = _vortex.field_and_curl(source, AIR, points, F)
    h = curl / (-1j * OMEGA * const.mu_0)
    s_z = 0.5 * np.real(e[:, 0] * h[:, 1].conj() - e[:, 1] * h[:, 0].conj())
    # the Maxwell stress T_iz = Re(eps E_i E_z^* + mu H_i H_z^*)/2
    t_xz = 0.5 * np.real(
        const.epsilon_0 * e[:, 0] * e[:, 2].conj()
        + const.mu_0 * h[:, 0] * h[:, 2].conj()
    )
    t_yz = 0.5 * np.real(
        const.epsilon_0 * e[:, 1] * e[:, 2].conj()
        + const.mu_0 * h[:, 1] * h[:, 2].conj()
    )
    power = np.sum(weights * s_z)
    flux = -np.sum(weights * (points[:, 0] * t_yz - points[:, 1] * t_xz))
    return power, flux


def _expected_m(charge, polarization):
    if polarization in ("radial", "azimuthal"):
        return 0.0
    pair = _jones(polarization)
    spin = (
        abs(np.vdot(np.asarray(JONES["RCP"]), pair)) ** 2
        - abs(np.vdot(np.asarray(JONES["LCP"]), pair)) ** 2
    )
    return charge + spin


@pytest.mark.parametrize(("charge", "polarization"), CASES, ids=CASE_IDS)
def test_one_watt_and_m_hbar_per_photon_cross_every_plane(charge, polarization):
    # k w0 = 12: the wide-angle tail of the spectrum, which the plane of
    # radius w(z)(sqrt(n/2) + 7) cuts, and the Gauss (240 nodes) and
    # trapezoidal (4n + 48 nodes) rules are below 1e-13 of the power for a
    # field of this bandwidth; the sums add about sqrt(1e5) eps of round-off.
    # Measured: |P - 1| at most 2e-14, gate 1e-10. J_z omega/P - m grows with
    # the charge, 6e-13 at n = 2 to 1.2e-11 at n = 20, as the field's
    # bandwidth and the lever arm do; gate 1e-9, 80 times the worst.
    source = _source(12.0, charge, polarization)
    b = K * source.waist**2 / 2
    for z0 in (-b, 0.0, 2 * b):
        power, flux = _plane_fluxes(source, z0)
        assert abs(power - gfem.conventions.INCIDENT_POWER) < 1e-10
        assert abs(flux * OMEGA / power - _expected_m(charge, polarization)) < 1e-9


# --- the radial beam's focus ---


def _focal_integral(a):
    r""":math:`\int_{-1}^1(1+u)(1-u^2)e^{a(u-1)}du` by its antiderivative."""
    q = np.polynomial.Polynomial([1, 1, -1, -1])

    def anti(u):
        total, derivative, order = 0.0, q, 0
        while np.any(derivative.coef):
            total += (-1) ** order * derivative(u) / a ** (order + 1)
            derivative, order = derivative.deriv(), order + 1
        return math.exp(a * (u - 1)) * total

    return anti(1) - anti(-1)


@pytest.mark.parametrize("kw0", [1.0, 2.0, 3.0, 2 * math.pi, 20.0])
def test_the_radial_beam_has_a_longitudinal_focus_and_its_partner_the_magnetic_one(kw0):
    # E_z(0) = -(i/2) C_1 k^2 int (1+u)(1-u^2) e^{a(u-1)} du. The closed
    # antiderivative sums terms of size 1/a^m against a result of order 1/a^2:
    # its cancellation is a few times (a + 1)^2 eps at worst, 1e-14 at a = 200;
    # C_1 comes from the quadrature at 3.4e-15. The gate is 1e-13.
    radial = _source(kw0, 0, "radial")
    azimuthal = _source(kw0, 0, "azimuthal")
    a = kw0**2 / 2
    origin = np.zeros((1, 3))
    e = _vortex.values(radial, AIR, origin, F)[0]
    want = -0.5j * _vortex.amplitude(radial, AIR, F) * K**2 * _focal_integral(a)
    assert abs(e[2] - want) < 1e-13 * abs(want)
    # only a longitudinal field on the axis, and no field of the other beam
    assert np.abs(e[:2]).max() < 1e-13 * abs(want)
    assert np.abs(_vortex.values(azimuthal, AIR, origin, F)).max() < 1e-13 * abs(want)
    # the azimuthal beam's magnetic field is the radial beam's electric one,
    # with the sign the curl gives: eta H_z(0) = -E_z(0)
    _, curl = _vortex.field_and_curl(azimuthal, AIR, origin, F)
    eta_h = curl[0] / (-1j * OMEGA * const.mu_0) * ETA
    assert abs(eta_h[2] + e[2]) < 1e-13 * abs(want)


@pytest.mark.parametrize("kw0", [1.0, 6.0])
def test_radial_and_azimuthal_beams_are_circular_vortices_of_opposite_charge(kw0):
    # radial = (RCP l=-1 + LCP l=+1)/sqrt 2, azimuthal = i (RCP l=-1 - LCP
    # l=+1)/sqrt 2: two different sums of the same terms, so they agree to a
    # few eps of the field, 3e-16 measured; the gate is 1e-13 for the
    # separate normalizations (J_1 in each) and the round-off of the recurrences.
    points = _points(_source(kw0, 1), 8)
    rcp = _vortex.values(_source(kw0, -1, "RCP"), AIR, points, F)
    lcp = _vortex.values(_source(kw0, 1, "LCP"), AIR, points, F)
    scale = np.abs(rcp).max()
    radial = _vortex.values(_source(kw0, 0, "radial"), AIR, points, F)
    azimuthal = _vortex.values(_source(kw0, 0, "azimuthal"), AIR, points, F)
    assert np.abs(radial - (rcp + lcp) / math.sqrt(2)).max() < 1e-13 * scale
    assert np.abs(azimuthal - 1j * (rcp - lcp) / math.sqrt(2)).max() < 1e-13 * scale


@pytest.mark.parametrize("kw0", [1.0, 3.0, 12.0])
def test_radial_and_azimuthal_beams_point_outward_and_around_near_the_axis(kw0):
    # In the focal plane near the axis the radial beam is E_rho rho-hat +
    # E_z z-hat with E_rho real and positive, E_z = -i |E_z|, and the
    # azimuthal beam is E_phi phi-hat with E_phi real and positive: the
    # paraxial E_0 (rho/w0) e^{-rho^2/w0^2} with its sign and phase. The
    # spectrum is real at z = 0, so the other parts are round-off of sums the
    # size of the field (measured below 5e-16 of it); the gate is 1e-13. Over
    # rho = 1e-3 w0 to 1e-2 w0 the slope E/rho changes by the paraxial
    # (1e-2)^2 at most (measured 1e-4 at k w0 = 20); the gate is twice it.
    w0 = kw0 / K
    angle = np.linspace(0, 2 * np.pi, 5, endpoint=False) + 0.1
    out = np.stack([np.cos(angle), np.sin(angle), 0 * angle], 1)
    around = np.stack([-np.sin(angle), np.cos(angle), 0 * angle], 1)
    slopes = []
    for delta in (1e-3, 1e-2):
        points = delta * w0 * out
        radial = _vortex.values(_source(kw0, 0, "radial"), AIR, points, F)
        azimuthal = _vortex.values(_source(kw0, 0, "azimuthal"), AIR, points, F)
        e_rho = np.einsum("pc,pc->p", radial, out)
        e_phi = np.einsum("pc,pc->p", azimuthal, around)
        assert (e_rho.real > 0).all()
        assert (e_phi.real > 0).all()
        assert ((1j * radial[:, 2]).real > 0).all()
        tolerance = 1e-13 * np.abs(radial).max()
        assert np.abs(e_rho.imag).max() < tolerance
        assert np.abs(radial[:, 2].real).max() < tolerance
        assert np.abs(np.einsum("pc,pc->p", radial, around)).max() < tolerance
        tolerance = 1e-13 * np.abs(azimuthal).max()
        assert np.abs(e_phi.imag).max() < tolerance
        assert np.abs(np.einsum("pc,pc->p", azimuthal, out)).max() < tolerance
        assert np.abs(azimuthal[:, 2]).max() < tolerance
        slopes.append(np.stack([e_rho.real, e_phi.real]) / delta)
    assert np.abs(slopes[1] / slopes[0] - 1).max() < 2e-4


# --- the Gaussian beam at charge 0 ---


@pytest.mark.parametrize("kw0", [0.3, 3.0, 12.0])
@pytest.mark.parametrize("polarization", ["TM", "RCP", (0.6, 0.8j)])
def test_charge_zero_is_the_gaussian_beam(kw0, polarization):
    # Same field operations in a different order, with the two normalizations
    # (closed form against quadrature) differing by 3.4e-15, and the series
    # against the closed forms near the ring: about 10 eps of the field. The
    # gate is 1e-13, 30 times that, relative to the field's maximum.
    pose = {"theta": 0.7, "phi": 0.4, "focus": (0.2 * UM, -0.1 * UM, 0.3 * UM)}
    ours = _source(kw0, 0, polarization, **pose)
    gaussian = gfem.GaussianBeam("g", waist=kw0 / K, polarization=polarization, **pose)
    points = _points(ours, 12) + np.array(pose["focus"])
    got = _vortex.values(ours, AIR, points, F)
    want = _beam.values(gaussian, AIR, points, F)
    assert np.abs(got - want).max() < 1e-13 * np.abs(want).max()
    ref = _vortex.reference_intensity(ours, AIR, F)
    assert ref == pytest.approx(
        _beam.focal_field(gaussian, AIR, F) ** 2 / (2 * ETA), rel=1e-14
    )


def test_reference_intensity_ignores_charge_and_polarization():
    base = _vortex.reference_intensity(_source(3.0), AIR, F)
    for charge, polarization in CASES:
        source = _source(3.0, charge, polarization)
        assert _vortex.reference_intensity(source, AIR, F) == base


# --- the point jacobian ---


@pytest.mark.parametrize(
    ("kw0", "charge", "polarization"),
    [(1.0, 3, "TM"), (3.0, 0, "radial"), (12.0, -10, "RCP"), (3.0, 20, (0.6, 0.8j))],
    ids=["l=3", "radial", "l=-10", "l=20"],
)
def test_the_jacobian_is_the_derivative_of_the_field(kw0, charge, polarization):
    source = _source(kw0, charge, polarization, theta=0.5, phi=0.2)
    points = _points(source, 6)
    jac = _vortex.jacobian(source, AIR, points, F)
    assert np.isfinite(jac).all()
    # The field is a superposition of plane waves of wavenumber k, so
    # |d^5 E/dx^5| <= k^5 max|E| and the five-point central difference of step
    # h has truncation h^4 k^5 max|E|/30; its round-off is (1+8+8+1)/(12 h)
    # times the field's own error, taken as delta = 1e-13 relative (a few
    # 1e-14 measured, times the (2n+3)^2 amplification at n = 20 for the
    # steps' difference): total h^4 k^5/30 + 1.5 delta/h in units of max|E|,
    # least at h^5 = 11.25 delta/k^5, h = 4.1e-3/k, bound 4.6e-11 k max|E|.
    # The gate is twice it.
    delta = 1e-13
    h = (11.25 * delta) ** 0.2 / K
    bound = h**4 * K**5 / 30 + 1.5 * delta / h
    field = lambda p: _vortex.values(source, AIR, p, F)  # noqa: E731
    fd = np.zeros_like(jac)
    for d in range(3):
        step = np.zeros(3)
        step[d] = h
        fd[:, :, d] = (
            -field(points + 2 * step)
            + 8 * field(points + step)
            - 8 * field(points - step)
            + field(points - 2 * step)
        ) / (12 * h)
    scale = K * np.abs(field(points)).max()
    assert np.abs(jac - fd).max() < 2 * bound * scale


# --- refusals ---


def test_the_beam_is_refused_where_it_cannot_be_evaluated():
    with pytest.raises(ValueError, match="at most 20"):
        _vortex.check_waist(_source(3.0, 21), AIR, F)
    with pytest.raises(ValueError, match="at most 20"):
        _vortex.check_waist(_source(3.0, -21), AIR, F)
    _vortex.check_waist(_source(3.0, 20), AIR, F)
    with pytest.raises(ValueError, match=r"below 0\.2"):
        _vortex.check_waist(_source(0.19, 0), AIR, F)
    _vortex.check_waist(_source(0.2000001, 20), AIR, F)
    with pytest.raises(ValueError, match="charge 0"):
        _vortex.check_waist(_source(3.0, 1, "radial"), AIR, F)
    layered = gfem.Background(
        [gfem.Material(), gfem.Material(eps_r=4.0)], interfaces=[0.0]
    )
    with pytest.raises(NotImplementedError, match="BesselBeam"):
        _vortex.check_background(_source(3.0), layered)
    lossy = gfem.Background(gfem.Material(eps_r=2.0, tan_delta=0.1))
    with pytest.raises(NotImplementedError, match="lossy"):
        _vortex.check_background(_source(3.0), lossy)


def test_the_power_integral_is_positive_at_the_smallest_waist_for_every_charge():
    # no closed-form cancellation: the quadrature has no floor in the charge
    # (k w0 = 0.2 plus the round-off of waist = kw0/K, then times K)
    for charge in range(-20, 21):
        c = _vortex.amplitude(_source(0.2000001, charge), AIR, F)
        assert math.isfinite(c)
        assert c > 0
