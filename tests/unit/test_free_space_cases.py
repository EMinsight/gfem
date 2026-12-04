"""The closed forms the free-space cases are gated against."""

import math

import free_space_cases as fsc
import numpy as np
import pytest
import scipy.constants as const

import gfem
from gfem._transfer_matrix import StackWave


def test_mie_matches_bohren_and_huffman_s_worked_example():
    # Bohren and Huffman, appendix A: m = 1.55, a = 0.525 um at 0.6328 um
    # (x = 5.213) gives Q_ext = Q_sca = 3.10543
    ext, absorption, sca = fsc.mie(1.55**2, 2 * math.pi * 0.525 / 0.6328)
    assert ext == pytest.approx(3.10543, abs=1e-5)
    assert absorption == pytest.approx(0, abs=1e-12)
    assert sca == pytest.approx(ext, rel=1e-12)


def test_a_small_lossy_sphere_absorbs_as_a_rayleigh_dipole():
    eps, x = 4.0 - 1.0j, 1e-3
    alpha = (eps - 1) / (eps + 2)
    _, absorption, sca = fsc.mie(eps, x)
    # under e^{+i w t} a lossy sphere has Im(alpha) < 0; the Rayleigh terms
    # are exact to O(x^2) = 1e-6, gate 1e-4; abs=0 because Q_sca is ~1e-12,
    # which pytest.approx's default abs=1e-12 would swallow
    assert absorption == pytest.approx(-4 * x * alpha.imag, rel=1e-4, abs=0)
    assert sca == pytest.approx(8 / 3 * x**4 * abs(alpha) ** 2, rel=1e-4, abs=0)


def test_a_small_conducting_sphere_scatters_ten_thirds_x_to_the_fourth():
    _, absorption, sca = fsc.mie(None, 1e-2)
    assert sca == pytest.approx(10 / 3 * 1e-8, rel=1e-3)
    assert abs(absorption) < 1e-12


def test_cross_sections_scale_the_efficiencies_by_the_area():
    values = fsc.mie_cross_sections(4.0, fsc.RADIUS)
    q = fsc.mie(4.0, 2 * math.pi * fsc.RADIUS)
    # the same efficiency times the same area, a few roundings apart: rel 1e-12;
    # abs=0 because the cross section is ~1e-13 m^2
    area = math.pi * (fsc.RADIUS * 1e-6) ** 2
    assert values[0] == pytest.approx(q[0] * area, rel=1e-12, abs=0)


@pytest.mark.parametrize("normal", [True, False])
@pytest.mark.parametrize("height", [0.05, 0.2, 0.41])
def test_the_half_space_integral_over_a_conductor_is_image_theory(normal, height):
    image = fsc.image_power(height, normal=normal, sign=1)
    assert fsc.half_space_power(height, None, normal=normal) == pytest.approx(
        image, rel=1e-9
    )


def test_the_half_space_integral_over_vacuum_is_one():
    for normal in (True, False):
        assert fsc.half_space_power(0.2, 1.0, normal=normal) == pytest.approx(
            1.0, abs=1e-12
        )


def test_far_above_a_dielectric_the_power_tends_to_the_bulk_power():
    # the reflected field falls as 1/h: within a few percent at 5 wavelengths
    for normal in (True, False):
        ratio = fsc.half_space_power(5.0, 2.25, normal=normal)
        assert ratio == pytest.approx(1.0, abs=0.05)


# --- the far field of a dipole over a half-space or a grounded slab -----------

_UM = fsc.UM
_ZI = 0.5 * _UM
_R0 = np.array([0.47, 0.53, 0.71]) * _UM
_DIPOLES = {
    "z": np.array([0, 0, 1e-30]),
    "x": np.array([1e-30, 0, 0]),
    "tilt": np.array([0.6e-30, -0.3e-30, 0.8e-30]),
}


def _directions(theta, phi):
    theta, phi = np.meshgrid(theta, phi, indexing="ij")
    return np.stack(
        [
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta),
        ],
        axis=-1,
    ).reshape(-1, 3)


def _transverse(rhat, p):
    return p - rhat * (rhat @ p)[:, None]


@pytest.mark.parametrize("dipole", list(_DIPOLES))
def test_a_conducting_half_space_is_the_dipole_and_its_image(dipole):
    p = _DIPOLES[dipole]
    rhat = _directions(np.linspace(0.05, math.pi - 0.05, 17), [0.0, 0.7, 2.5, 4.0])
    far = fsc.half_space_far_field(rhat, _R0, p, interface=_ZI, eps=None)
    image_r = _R0 * [1, 1, -1] + [0, 0, 2 * _ZI]
    image_p = p * [-1, -1, 1]
    scale = fsc.OMEGA0**2 * const.mu_0 / (4 * math.pi)
    k = fsc.K0
    expected = scale * (
        _transverse(rhat, p) * np.exp(1j * k * rhat @ _R0)[:, None]
        + _transverse(rhat, image_p) * np.exp(1j * k * rhat @ image_r)[:, None]
    )
    up = rhat[:, 2] > 0
    expected[~up] = 0
    # phases up to k |r| ~ 13 rad times the unit round-off 1.1e-16, a factor
    # 100 of margin; measured 3.2e-16 (2026-12-03)
    peak = np.abs(expected).max()
    assert np.abs(far - expected).max() <= 1e-13 * peak


@pytest.mark.parametrize("dipole", list(_DIPOLES))
def test_a_unit_half_space_is_the_free_dipole(dipole):
    p = _DIPOLES[dipole]
    # an even count leaves out grazing, where the two equal permittivities
    # make the reflection coefficient 0/0
    rhat = _directions(np.linspace(0.05, math.pi - 0.05, 16), [0.0, 0.7, 2.5, 4.0])
    far = fsc.half_space_far_field(rhat, _R0, p, interface=_ZI, eps=1.0)
    scale = fsc.OMEGA0**2 * const.mu_0 / (4 * math.pi)
    expected = scale * _transverse(rhat, p) * np.exp(1j * fsc.K0 * rhat @ _R0)[:, None]
    peak = np.abs(expected).max()
    # same gate as the conductor; measured 7.1e-15 (2026-12-03)
    assert np.abs(far - expected).max() <= 1e-13 * peak


def _sphere_power(p, eps, height, n=128):
    """The emitted power over the bulk power, by quadrature of the far field.

    Gauss-Legendre in theta per segment, split at grazing and the critical
    angle (the square-root kink), 8 uniform phi points (exact for the
    trigonometric degree 2 of the dipole pattern in each factor).
    """
    eta0 = fsc.MU0 * fsc.C0
    eta2 = eta0 / math.sqrt(eps)
    tc = math.asin(1 / math.sqrt(eps))
    r0 = np.array([0, 0, _ZI + height * _UM])
    phis = np.arange(8) * math.pi / 4
    x, wq = np.polynomial.legendre.leggauss(n)
    total = 0.0
    for a, b, eta in (
        (0, math.pi / 2, eta0),
        (math.pi / 2, math.pi - tc, eta2),
        (math.pi - tc, math.pi, eta2),
    ):
        t = (b - a) / 2 * x + (a + b) / 2
        w = (b - a) / 2 * wq
        rhat = _directions(t, phis)
        far = fsc.half_space_far_field(rhat, r0, p, interface=_ZI, eps=eps)
        u = np.sum(np.abs(far) ** 2, axis=-1).reshape(len(t), len(phis)).sum(axis=1)
        total += np.sum(w * np.sin(t) * u) * (math.pi / 4) / (2 * eta)
    return total / fsc.bulk_power(fsc.OMEGA0, np.array([1e-30, 0, 0]))


@pytest.mark.parametrize("height", [0.05, 0.21, 0.41])
@pytest.mark.parametrize("normal", [True, False])
def test_the_far_field_radiates_the_sommerfeld_power(normal, height):
    p = _DIPOLES["z" if normal else "x"]
    got = _sphere_power(p, 2.25, height)
    ref = fsc.half_space_power(height, 2.25, normal=normal)
    # the square-root kink at the critical angle leaves an O(n^-3) error;
    # measured at n = 128 (2026-12-03), normal / tangential: h = 0.05
    # -8.0e-7 / -1.5e-7, h = 0.21 -1.9e-6 / -3.4e-7, h = 0.41 -3.3e-6 /
    # -5.3e-7; the gate is 3 times the largest, the quad default epsrel
    # 1.5e-8 of the reference is negligible
    assert got / ref - 1 == pytest.approx(0, abs=1e-5)


def _stack_far_field(background, rhat_angles, p, mu_s):
    out = []
    for t, ph in rhat_angles:
        row = []
        for jones in ((1.0, 0.0), (0.0, -1.0)):
            wave = gfem.PlaneWave(
                "w", theta=math.pi - t, phi=ph + math.pi, polarization=jones
            )
            w = StackWave(background, wave, fsc.F0).electric(np.atleast_2d(_R0))[0]
            row.append(fsc.OMEGA0**2 * const.mu_0 * mu_s(t) / (4 * math.pi) * p @ w)
        out.append(row)
    return np.array(out)


def _angular(far, t, ph):
    theta_hat = np.array(
        [math.cos(t) * math.cos(ph), math.cos(t) * math.sin(ph), -math.sin(t)]
    )
    phi_hat = np.array([-math.sin(ph), math.cos(ph), 0.0])
    return np.array([far @ theta_hat, far @ phi_hat])


def _against_stack(background, eps, mu, slab, thetas):
    worst = 0.0
    for t in thetas:
        for ph in (0.0, 0.7, 2.5):
            for p in _DIPOLES.values():
                rhat = _directions([t], [ph])
                far = fsc.half_space_far_field(
                    rhat, _R0, p, interface=_ZI, eps=eps, mu=mu, slab=slab
                )[0]
                a = _angular(far, t, ph)
                b = _stack_far_field(
                    background, [(t, ph)], p, lambda t: 1.0 if t < math.pi / 2 else mu
                )[0]
                worst = max(worst, np.abs(a - b).max() / np.abs(b).max())
    return worst


_THETAS = list(np.linspace(0.05, 1.55, 9)) + list(
    np.linspace(math.pi - 1.55, math.pi - 0.05, 13)
)


@pytest.mark.parametrize(
    ("eps", "mu"), [(2.25, 1.0), (1.125, 2.0)], ids=["glass", "magnetic"]
)
def test_the_half_space_far_field_matches_the_stack_by_reciprocity(eps, mu):
    background = gfem.Background(
        [gfem.Material(eps_r=eps, mu_r=mu), gfem.Material()], interfaces=[_ZI]
    )
    # measured 5.4e-14 and 5.5e-14 (2026-12-03): two derivations of the same
    # Fresnel algebra differ by round-off amplified by the phases and the
    # critical-angle square roots; the gate is 1e-10, ~2000 times that, so a
    # wrong mu_s or coefficient (>= 1e-3) is still caught
    assert _against_stack(background, eps, mu, None, _THETAS) < 1e-10


def test_the_grounded_slab_far_field_matches_the_stack_by_reciprocity():
    d = _UM / 6
    background = gfem.Background(
        [gfem.Material(eps_r=2.25), gfem.Material()],
        interfaces=[_ZI],
        ground=_ZI - d,
    )
    # measured 8.9e-14 (2026-12-03); the gate is the glass one, 1e-10
    worst = _against_stack(
        background, None, 1.0, (2.25, d), np.linspace(0.05, 1.55, 13)
    )
    assert worst < 1e-10
