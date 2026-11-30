r"""A Bessel beam's field through a background stack against independent forms.

The closed form (one transfer-matrix solve per polarization, a 16-point FFT of
the per-wave vectors, Bessel functions per layer) is compared with

* a textbook homogeneous form written with :math:`J_m` and :math:`J_m'`
  (a circular split of the Jones pair, no FFT);
* the direct trapezoid sum of `gfem._transfer_matrix.StackWave` plane waves
  over the cone, at the count :math:`N = |\ell| + 3 + \lceil x + 12(x/2)^{1/3}
  \rceil + 6`, :math:`x = k_t\rho_\max`, the definition of the beam;
* Maxwell's equations by fourth-order differences, the continuity of the
  tangential fields, the ground plane and the divergence;
* the rotation eigenphase :math:`e^{i(\ell+\sigma)\beta}` and the plane-wave
  limit of a closing cone.

Every error is relative to the largest modulus of the reference on the same
points. The direct sum and the closed form differ only by round-off (the
truncation of the sum is a Bessel function of order :math:`N - |m| - 3` at
:math:`x`, below :math:`10^{-16}` at this count), so their gate leaves a factor
of 30 over the measured 3e-15.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import scipy.constants as const
import scipy.special as sp

import gfem
from gfem._bessel import (
    BesselField,
    check,
    complex_amplitude,
    reference_intensity,
)
from gfem._sources import PlaneWave, jones, propagation_basis
from gfem._transfer_matrix import StackWave, layer_index

C = const.c
LAMBDA = 1.55e-6
FREQ = C / LAMBDA
K0 = 2 * math.pi / LAMBDA
POLS = ["TM", "TE", "RCP", "LCP", (0.3, 0.7 - 0.2j), "radial", "azimuthal"]

GLASS = gfem.Material(eps_r=1.44**2)
AIR = gfem.Material(eps_r=1.0)
HOMOGENEOUS = gfem.Background(GLASS)
# glass / lossy film / 200 nm air gap (evanescent at 60 degrees) / silicon
UP = gfem.Background(
    [GLASS, gfem.Material(eps_r=4.0, tan_delta=0.05), AIR, gfem.Material(eps_r=12.0)],
    interfaces=[0.0, 300e-9, 500e-9],
)
# from above, over a ground plane
DOWN = gfem.Background(
    [gfem.Material(eps_r=2.1), AIR], interfaces=[0.2e-6], ground=-0.4e-6
)


@dataclass(frozen=True)
class Beam:
    """The duck-typed source the field evaluates."""

    cone_angle: float
    theta: float = 0.0
    phi: float = 0.0
    charge: int = 0
    polarization: Any = "TM"
    amplitude: complex = 1.0
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    name: str = "bessel"


def rel(a, b):
    """Largest difference over the largest modulus of ``b``."""
    return float(np.abs(a - b).max() / np.abs(b).max())


def box(rng, n, r, z0, z1, *, planes=()):
    """Random points in a box, finite-difference stencils kept off the planes."""
    p = np.c_[rng.uniform(-r, r, (n, 2)), rng.uniform(z0, z1, n)]
    for zp in planes:
        p[np.abs(p[:, 2] - zp) < 2e-8, 2] += 5e-8
    return p


# --- the direct sum, the definition -------------------------------------------


def _wave_pair(pol, phi_s):
    if pol == "radial":
        return 1j, 0j
    if pol == "azimuthal":
        return 0j, 1j
    a_tm, a_te = jones(pol)
    c, s = math.cos(phi_s), math.sin(phi_s)
    return a_tm * c + a_te * s, -a_tm * s + a_te * c


def direct(bg, beam, points, n, what="electric"):
    """Trapezoid sum over ``n`` azimuths of the `StackWave` of each cone wave."""
    k_b, e1, e2 = propagation_basis(beam.theta, beam.phi)
    c = np.asarray(beam.center, float)
    j_in = 0 if k_b[2] > 0 else len(bg.layers) - 1
    m = bg.layers[j_in]
    k_in = K0 * math.sqrt(float(m.eps_r) * float(m.mu_r))
    cone = beam.cone_angle
    out = 0
    for phi_s in 2 * np.pi * np.arange(n) / n:
        kap = math.cos(phi_s) * e1 + math.sin(phi_s) * e2
        k_hat = math.cos(cone) * k_b + math.sin(cone) * kap
        t_hat = -math.sin(cone) * k_b + math.cos(cone) * kap
        p_hat = np.cross(k_b, kap)
        a_tm, a_te = _wave_pair(beam.polarization, phi_s)
        theta_w = math.acos(max(-1.0, min(1.0, k_hat[2])))
        phi_w = math.atan2(k_hat[1], k_hat[0])
        _, th, ph = propagation_basis(theta_w, phi_w)
        vec = a_tm * t_hat + a_te * p_hat
        amp = (
            beam.amplitude
            * 1j ** abs(beam.charge)
            * np.exp(-1j * beam.charge * phi_s)
            * np.exp(1j * k_in * (k_hat @ c))
        )
        wave = PlaneWave(
            "w",
            theta=theta_w,
            phi=phi_w,
            polarization=(complex(vec @ th), complex(vec @ ph)),
            amplitude=amp,
        )
        out = out + getattr(StackWave(bg, wave, FREQ), what)(points)
    return out / n


def n_rule(ell, x_max):
    """Trapezoid count for round-off: highest harmonic |l| + 3 past the argument."""
    return abs(ell) + 3 + math.ceil(x_max + 12 * (x_max / 2) ** (1 / 3)) + 6


# --- the textbook form ------------------------------------------------------------


def textbook_perwave(points, k, *, cone, m, pol):
    r"""Up-going cone, per-wave-frame Jones pair, weight :math:`e^{im\phi}`."""
    ct, st = math.cos(cone), math.sin(cone)
    a_tm, a_te = jones(pol)
    p = np.asarray(points, float)
    rho, alpha = np.hypot(p[:, 0], p[:, 1]), np.arctan2(p[:, 1], p[:, 0])
    x = k * st * rho
    jm, djm = sp.jv(m, x), sp.jvp(m, x)
    with np.errstate(divide="ignore", invalid="ignore"):
        jm_x = np.where(x == 0, 0.0, jm / x)
    ph = (-1j) ** m * np.exp(1j * m * alpha) * np.exp(-1j * k * ct * p[:, 2])
    e_rho = ph * (a_tm * ct * 1j * djm + a_te * m * jm_x)
    e_alpha = ph * (-a_tm * ct * m * jm_x + a_te * 1j * djm)
    e_z = ph * (-a_tm * st * jm)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.stack([e_rho * ca - e_alpha * sa, e_rho * sa + e_alpha * ca, e_z], 1)


def textbook(points, k, *, cone, charge, polarization):
    r"""Axis +z, centre 0: circular split of the Jones pair, times i^{|l|}."""
    if polarization in ("radial", "azimuthal"):
        pol = "TM" if polarization == "radial" else "TE"
        field = 1j * textbook_perwave(points, k, cone=cone, m=-charge, pol=pol)
    else:
        a_tm, a_te = jones(polarization)
        c_p, c_m = (a_tm + 1j * a_te) / math.sqrt(2), (a_tm - 1j * a_te) / math.sqrt(2)
        field = c_p * textbook_perwave(
            points, k, cone=cone, m=-(charge + 1), pol="RCP"
        ) + c_m * textbook_perwave(points, k, cone=cone, m=-(charge - 1), pol="LCP")
    return 1j ** abs(charge) * field


def test_homogeneous_closed_form_matches_the_textbook_bessel_form():
    # J_m, J_m' of scipy against themselves in another arrangement: the error is
    # round-off of the sums (about 20 terms of size |E0|) plus jv's absolute error
    # (7e-15 up to order 300); measured 6e-14; the gate leaves 15 x
    rng = np.random.default_rng(0)
    points = box(rng, 600, 3e-6, -2e-6, 2e-6)
    worst = 0.0
    for cone in (0.2, math.radians(30), math.radians(70)):
        for ell in (0, 1, -1, 2, -7, 20):
            for pol in POLS:
                beam = Beam(cone, charge=ell, polarization=pol)
                field = BesselField(beam, HOMOGENEOUS, FREQ)
                ref = textbook(
                    points, K0 * 1.44, cone=cone, charge=ell, polarization=pol
                )
                worst = max(worst, rel(field.electric(points), ref))
    assert worst < 1e-12


_STACK_CASES = {
    "nearly on-axis tilt, homogeneous, RCP": (
        HOMOGENEOUS,
        Beam(math.radians(40), theta=1e-6, phi=0.3, charge=1, polarization="RCP"),
        (-2e-6, 2e-6),
    ),
    "tilted homogeneous, off-center, LCP": (
        HOMOGENEOUS,
        Beam(
            math.radians(40),
            theta=math.radians(35),
            phi=math.radians(-50),
            charge=2,
            polarization="LCP",
            center=(0.3e-6, 0.1e-6, -0.2e-6),
            amplitude=2 - 1j,
        ),
        (-2e-6, 2e-6),
    ),
    "four-layer stack, evanescent gap, RCP, off-center": (
        UP,
        Beam(
            math.radians(60),
            phi=0.7,
            charge=3,
            polarization="RCP",
            center=(0.4e-6, -0.3e-6, 0.1e-6),
        ),
        (-1e-6, 1.5e-6),
    ),
    "four-layer stack, radial": (
        UP,
        Beam(math.radians(25), polarization="radial"),
        (-1e-6, 1.5e-6),
    ),
    "ground plane, Jones pair": (
        DOWN,
        Beam(
            math.radians(40),
            theta=math.pi,
            phi=0.4,
            charge=-2,
            polarization=(0.6, 0.5j),
        ),
        (-0.4e-6, 1.5e-6),
    ),
    "ground plane, azimuthal": (
        DOWN,
        Beam(math.radians(40), theta=math.pi, charge=1, polarization="azimuthal"),
        (-0.4e-6, 1.5e-6),
    ),
}


@pytest.mark.parametrize("case", list(_STACK_CASES))
def test_closed_form_matches_the_direct_stack_sum(case):
    # both sides are the same plane waves summed two ways; they differ by the
    # round-off of two transfer-matrix solves (cond <= 1e3 with the evanescent
    # gap) and of the sums, ~1e-15 measured, and by the truncation of the
    # trapezoid sum, a Bessel function below 1e-16 at the N rule. Gate 1e-13.
    bg, beam, (z0, z1) = _STACK_CASES[case]
    rng = np.random.default_rng(1)
    r = 3e-6
    planes = list(bg.interfaces) + ([bg.ground] if bg.ground is not None else [])
    points = box(rng, 1500, r, z0, z1, planes=planes)
    field = BesselField(beam, bg, FREQ)
    k_in = K0 * math.sqrt(float(bg.layers[0 if math.cos(beam.theta) > 0 else -1].eps_r))
    k_t = k_in * math.sin(beam.cone_angle)
    x_max = k_t * (r * math.sqrt(2) + float(np.linalg.norm(beam.center[:2])))
    n = n_rule(beam.charge, x_max)
    for what in ("electric", "magnetic", "jacobian"):
        ref = direct(bg, beam, points, n, what)
        assert rel(getattr(field, what)(points), ref) < 1e-13, what
    # the degree rule behind the 16-point FFT: no harmonic beyond 3
    assert field.alias < 1e-14


def test_direct_sum_converges_to_the_closed_form_with_the_rule_as_its_floor():
    # the error falls super-exponentially with N: it is O(1) at N = x, small
    # near x + 12 (x/2)^(1/3) and at round-off at the rule, so the rule is a
    # sufficient count and the closed form is the limit of the sum
    bg, beam, (z0, z1) = _STACK_CASES[
        "four-layer stack, evanescent gap, RCP, off-center"
    ]
    rng = np.random.default_rng(2)
    points = box(rng, 500, 3e-6, z0, z1, planes=bg.interfaces)
    e_closed = BesselField(beam, bg, FREQ).electric(points)
    errs = [rel(e_closed, direct(bg, beam, points, n)) for n in (24, 40, 56, 64)]
    # measured 0.5, 5e-6, 8e-15, 2e-15; x = k_t rho_max ~ 24 here, rule N = 64
    assert errs[0] > 0.1
    assert errs[1] < 1e-4
    assert errs[0] > errs[1] > errs[2]
    assert errs[3] < 1e-13


def _box_with_planes(bg, rng, n, z0, z1):
    return box(rng, n, 3e-6, z0, z1, planes=bg.interfaces)


def _fd(fn, points, step):
    """Fourth-order central differences: ``(curl, jacobian[n, a, b] = d_b F_a)``."""
    d = []
    for b in range(3):
        sh = step * np.eye(3)[b]
        d.append(
            (
                8 * (fn(points + sh) - fn(points - sh))
                - (fn(points + 2 * sh) - fn(points - 2 * sh))
            )
            / (12 * step)
        )
    jac = np.stack(d, 2)
    curl = np.stack(
        [
            jac[:, 2, 1] - jac[:, 1, 2],
            jac[:, 0, 2] - jac[:, 2, 0],
            jac[:, 1, 0] - jac[:, 0, 1],
        ],
        1,
    )
    return curl, jac


def test_fields_satisfy_maxwell_in_every_layer_and_the_jacobian_is_the_gradient():
    # step h = 1e-3 / k_max with k_max = k0 sqrt(12) (silicon): truncation of the
    # fourth-order stencil h^4 k^5 / 30 |E| ~ 3e-14 k|E|, round-off ~ 1.5 eps |E| / h
    # ~ 2e-13 k|E|; fields vary over k_max, the curl combines two, and the
    # relative norm is taken over the whole box, so 1e-10 (measured 5e-12) holds
    beam = Beam(
        math.radians(60),
        phi=0.7,
        charge=3,
        polarization="RCP",
        center=(0.4e-6, -0.3e-6, 0.1e-6),
    )
    field = BesselField(beam, UP, FREQ)
    rng = np.random.default_rng(3)
    points = _box_with_planes(UP, rng, 800, -1e-6, 1.5e-6)
    step = 1e-3 / (K0 * math.sqrt(12))
    omega = 2 * math.pi * FREQ
    eps = np.array([1.44**2, 4.0 * (1 - 0.05j), 1.0, 12.0])[
        layer_index(UP, points[:, 2])
    ]
    curl_e, jac_fd = _fd(field.electric, points, step)
    curl_h, _ = _fd(field.magnetic, points, step)
    e = field.electric(points)
    h = field.magnetic(points)
    assert rel(h, curl_e / (-1j * omega * const.mu_0)) < 1e-10
    assert rel(curl_h, 1j * omega * const.epsilon_0 * eps[:, None] * e) < 1e-10
    jac = field.jacobian(points)
    assert rel(jac, jac_fd) < 1e-10
    # the divergence is a sum of three closed-form entries each ~ k|E| eps
    div = np.einsum("naa->n", jac)
    assert np.abs(div).max() / (K0 * np.abs(e).max()) < 1e-13


def test_tangential_fields_are_continuous_across_the_planes():
    # the two sides share every coefficient but the layer's own; the jump is the
    # solve's residual (cond ~ 1e3 with the evanescent gap), ~1e-15 measured
    beam = Beam(
        math.radians(60),
        phi=0.7,
        charge=3,
        polarization="RCP",
        center=(0.4e-6, -0.3e-6, 0.1e-6),
    )
    field = BesselField(beam, UP, FREQ)
    rng = np.random.default_rng(4)
    xy = rng.uniform(-3e-6, 3e-6, (300, 2))
    for fn in (field.electric, field.magnetic):
        for zp in UP.interfaces:
            lo = np.c_[xy, np.full(300, zp)]
            hi = np.c_[xy, np.full(300, np.nextafter(zp, 1.0))]
            assert (
                np.abs(fn(lo)[:, :2] - fn(hi)[:, :2]).max() / np.abs(fn(lo)).max()
                < 1e-13
            )


def test_tangential_electric_field_vanishes_on_the_ground_plane():
    beam = Beam(math.radians(40), theta=math.pi, charge=-2, polarization=(0.6, 0.5j))
    field = BesselField(beam, DOWN, FREQ)
    rng = np.random.default_rng(5)
    xy = rng.uniform(-3e-6, 3e-6, (300, 2))
    on_ground = field.electric(np.c_[xy, np.full(300, DOWN.ground)])
    scale = np.abs(field.electric(box(rng, 300, 3e-6, -0.4e-6, 1e-6))).max()
    # a perfect conductor's cancellation of two waves of size |E0|: round-off
    assert np.abs(on_ground[:, :2]).max() / scale < 1e-13


@pytest.mark.parametrize(
    ("bg", "theta", "ell", "pol", "sigma"),
    [
        (UP, 0.0, 3, "RCP", 1),
        (UP, 0.0, 3, "LCP", -1),
        (DOWN, math.pi, -2, "RCP", 1),
        (DOWN, math.pi, 2, "radial", 0),
        (HOMOGENEOUS, 0.6, 1, "LCP", -1),
    ],
)
def test_rotation_about_the_axis_gives_the_total_angular_momentum_eigenphase(
    bg, theta, ell, pol, sigma
):
    # J.e3 = (l + sigma) hbar: R(b) E(R^-1 r) = e^{i(l+sigma)b} E(r); both sides
    # are the same closed form at rotated points, so round-off of the Bessel
    # arguments (relative 1e-15 at x ~ 50, error x*eps) bounds it; gate 1e-13
    beam = Beam(math.radians(50), theta=theta, phi=0.3, charge=ell, polarization=pol)
    field = BesselField(beam, bg, FREQ)
    e3 = propagation_basis(theta, 0.3)[0]
    beta = 0.37
    kx = np.array([[0, -e3[2], e3[1]], [e3[2], 0, -e3[0]], [-e3[1], e3[0], 0]])
    rot = np.eye(3) + math.sin(beta) * kx + (1 - math.cos(beta)) * kx @ kx
    rng = np.random.default_rng(6)
    points = box(rng, 400, 3e-6, -0.3e-6, 1.2e-6)
    lhs = field.electric(points @ rot) @ rot.T
    rhs = np.exp(1j * (ell + sigma) * beta) * field.electric(points)
    assert rel(lhs, rhs) < 1e-13


@pytest.mark.parametrize("bg_theta", [(UP, 0.0), (DOWN, math.pi), (HOMOGENEOUS, 0.8)])
@pytest.mark.parametrize("pol", ["TM", "RCP", (0.3, 0.7 - 0.2j)])
def test_closing_cone_tends_to_the_plane_wave(bg_theta, pol):
    # the deviation is second order in the cone angle: theta_0^2 / 2 times a
    # phase-gradient factor (1 + k_in |dz| + (k rho)^2 / 2) ~ 15 over a micron
    # box, so ~1e-5 at 1e-3 rad (measured 2.6e-5 worst); the gate is 3e-4,
    # a factor 10 over the measured worst
    bg, theta = bg_theta
    rng = np.random.default_rng(7)
    points = box(rng, 300, 1e-6, -0.3e-6, 1.2e-6, planes=bg.interfaces)
    wave = PlaneWave("p", theta=theta, phi=0.5, polarization=pol, amplitude=1.5j)
    ref = StackWave(bg, wave, FREQ).electric(points)
    beam = Beam(1e-3, theta=theta, phi=0.5, polarization=pol, amplitude=1.5j)
    assert rel(BesselField(beam, bg, FREQ).electric(points), ref) < 3e-4


@pytest.mark.parametrize("ell", [1, 2, 3, -2])
@pytest.mark.parametrize("pol", ["RCP", "LCP"])
def test_near_axis_leading_term_is_real_and_positive(ell, pol):
    # the circular component along the polarization behaves as
    # c (x - i sgn(l) y)^|l| with c > 0 (factor i^|l|). The next terms of the
    # expansion are relative (k_t rho)^2 / 4 ~ 1e-4 at k_t rho = 0.02, real as
    # well, so the phase of c is zero to round-off; the imaginary part is judged
    # against the real one at 1e-10
    cone = 0.5
    k_t = K0 * math.sin(cone)
    rho = 0.02 / k_t
    alpha = np.linspace(0, 2 * math.pi, 7, endpoint=False)
    points = np.c_[rho * np.cos(alpha), rho * np.sin(alpha), np.zeros(7)]
    field = BesselField(
        Beam(cone, charge=ell, polarization=pol), gfem.Background(AIR), FREQ
    ).electric(points)
    sign = 1 if pol == "RCP" else -1
    comp = (field[:, 0] + sign * 1j * field[:, 1]) / math.sqrt(2)
    s = 1 if ell > 0 else -1
    # RCP's co-rotating component is E_x + i E_y, LCP's E_x - i E_y
    q = comp / (points[:, 0] - 1j * s * points[:, 1]) ** abs(ell)
    assert q.real.min() > 0
    assert np.abs(q.imag).max() < 1e-10 * q.real.min()
    assert np.std(q.real) < 1e-2 * np.mean(q.real)


@pytest.mark.parametrize("theta", [0.0, math.pi])
@pytest.mark.parametrize("pol", ["radial", "azimuthal"])
def test_near_axis_vector_beam_component_is_real_and_positive(theta, pol):
    # E_rho (radial) or E_phi (azimuthal), taken about the beam's own axis
    # (the lab azimuth is reversed for a beam going down), is
    # c J_1'(x) or c J_1(x)/x-like with real c > 0 at z = 0 in a homogeneous
    # medium: the other cone terms are real too, so the phase is zero to the
    # round-off of the sums (1e-16 of the field) and the imaginary part is
    # judged against the real one at 1e-13. The field is read at
    # k_t rho = 0.05 off the axis; the transverse component along the other
    # one is zero by symmetry, to the same round-off
    cone = 0.5
    k_t = K0 * 1.44 * math.sin(cone)
    rho = 0.05 / k_t
    alpha = np.linspace(0.1, 2 * math.pi, 5, endpoint=False)
    points = np.c_[rho * np.cos(alpha), rho * np.sin(alpha), np.zeros(5)]
    e = BesselField(
        Beam(cone, theta=theta, polarization=pol), HOMOGENEOUS, FREQ
    ).electric(points)
    along = e[:, 0] * np.cos(alpha) + e[:, 1] * np.sin(alpha)
    around = -e[:, 0] * np.sin(alpha) + e[:, 1] * np.cos(alpha)
    if theta == math.pi:
        around = -around  # the beam frame's azimuth turns the other way
    main, other = (along, around) if pol == "radial" else (around, along)
    assert main.real.min() > 0
    assert np.abs(main.imag).max() < 1e-13 * main.real.min()
    assert np.abs(other).max() < 1e-13 * main.real.min()


def test_beam_on_the_axis_of_a_tilted_homogeneous_frame_is_a_turn_of_the_axial_one():
    # tilting about the model origin with the centre on the axis only turns the
    # points and the vectors: E_tilted(r) = R E_axial(R^T r)
    theta, phi = 0.9, -0.4
    beam = Beam(0.6, theta=theta, phi=phi, charge=2, polarization="RCP")
    axial = Beam(0.6, charge=2, polarization="RCP")
    k_hat, e1, e2 = propagation_basis(theta, phi)
    rot = np.column_stack([e1, e2, k_hat])
    rng = np.random.default_rng(8)
    points = box(rng, 200, 2e-6, -1e-6, 1e-6)
    tilted = BesselField(beam, HOMOGENEOUS, FREQ).electric(points)
    local = BesselField(axial, HOMOGENEOUS, FREQ).electric(points @ rot) @ rot.T
    assert rel(tilted, local) < 1e-14  # the same operations, one matrix product


# --- checks, intensity, amplitude -------------------------------------------------


def test_reference_intensity_is_the_cone_wave_intensity_of_the_incidence_layer():
    beam = Beam(0.5, amplitude=2 - 1j)
    eta = const.mu_0 * C / 1.44
    # |2 - i|^2 = 5, exactly representable; one division and one product
    assert reference_intensity(beam, HOMOGENEOUS) == pytest.approx(
        5 / (2 * eta), rel=1e-14
    )
    # over a ground plane the beam comes from the top layer, eps_r = 1
    down = Beam(0.5, theta=math.pi)
    assert reference_intensity(down, DOWN) == pytest.approx(
        1 / (2 * const.mu_0 * C), rel=1e-14
    )
    assert complex_amplitude(beam) == 2 - 1j


def test_refusals():
    lossy_home = gfem.Background(gfem.Material(eps_r=2.0, tan_delta=0.01))
    lossy_bottom = gfem.Background(
        [gfem.Material(eps_r=2.0, tan_delta=0.01), AIR], interfaces=[0.0]
    )
    with pytest.raises(NotImplementedError, match="lossy"):
        check(Beam(0.5), lossy_home)
    with pytest.raises(NotImplementedError, match="lossy"):
        check(Beam(0.5), lossy_bottom)
    check(Beam(0.5, theta=math.pi), lossy_bottom)  # the top layer is lossless
    with pytest.raises(ValueError, match="ground"):
        check(Beam(0.5), DOWN)
    with pytest.raises(NotImplementedError, match="tilted"):
        check(Beam(0.5, theta=0.3), UP)
    check(Beam(0.5, theta=0.3), HOMOGENEOUS)
    # a tilt of 1e-6 rad is a tilt: refused on a stack, not rounded to the axis
    with pytest.raises(NotImplementedError, match="tilted"):
        check(Beam(0.5, theta=1e-6), UP)
    with pytest.raises(NotImplementedError, match="tilted"):
        BesselField(Beam(0.5, theta=math.pi - 1e-6), UP, FREQ)
    for cone in (0.0, math.pi / 2, -0.1):
        with pytest.raises(ValueError, match="cone_angle"):
            check(Beam(cone), HOMOGENEOUS)
    with pytest.raises(NotImplementedError, match="lossy"):
        BesselField(Beam(0.5), lossy_home, FREQ)
