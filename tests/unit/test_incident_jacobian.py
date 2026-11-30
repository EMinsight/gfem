r"""The Jacobian of an incident field at points, per kind (`gfem._incident.jacobian`).

The node derivative of an incident column's load reads :math:`\partial_b w_a`
at the moment points. Each kind's is checked against fourth-order central
differences of its own values, taken independently of the code under test.
"""

import math

import numpy as np
import pytest
import scipy.constants as const

import gfem
from gfem._incident import jacobian, values

UM = 1e-6
F = const.c / UM
K0 = 2 * math.pi / UM
#: The difference step, in wavelengths over 2 pi: the fourth-order truncation
#: is (k h)^4 / 30 = 3e-14 of the derivative and the round-off about 1e-16 /
#: (k h) = 1e-13, both far under the gate of 1e-9.
H = 1e-3 / K0
GATE = 1e-9

AIR = gfem.Material()
GLASS = gfem.Material(eps_r=2.25)
SILICON = gfem.Material(eps_r=11.7, tan_delta=0.01)


def _points():
    rng = np.random.default_rng(3)
    return rng.uniform(-0.8, 0.8, (40, 3)) * UM


def _differences(source, background, points):
    """``(n, 3, 3)``: the fourth-order central differences of ``values``."""
    out = np.empty((len(points), 3, 3), complex)
    for b in range(3):
        step = np.eye(3)[b] * H
        f = {
            k: values(source, background, points + k * step, F) for k in (-2, -1, 1, 2)
        }
        out[:, :, b] = (8 * (f[1] - f[-1]) - (f[2] - f[-2])) / (12 * H)
    return out


def _check(got, expected):
    scale = np.abs(expected).max()
    assert got.shape == expected.shape
    assert np.abs(got - expected).max() <= GATE * scale
    assert scale > 0


@pytest.mark.parametrize("polarization", ["TE", "TM"])
def test_a_plane_wave_in_a_homogeneous_background(polarization):
    wave = gfem.PlaneWave(
        "w", theta=0.7, phi=0.4, polarization=polarization, amplitude=1.3 - 0.2j
    )
    background = gfem.Background(GLASS)
    points = _points()
    got = jacobian(wave, background, points, F)
    _check(got, _differences(wave, background, points))
    # d_b w_a = -i k khat_b w_a: the wave vector is along (sin t cos p, ...)
    k_hat = np.array(
        [math.sin(0.7) * math.cos(0.4), math.sin(0.7) * math.sin(0.4), math.cos(0.7)]
    )
    w = values(wave, background, points, F)
    np.testing.assert_allclose(
        got,
        -1j * K0 * 1.5 * w[:, :, None] * k_hat,
        rtol=0,
        atol=1e-12 * np.abs(w).max() * K0,
    )


@pytest.mark.parametrize("polarization", ["TE", "TM"])
@pytest.mark.parametrize("theta", [0.5, math.pi - 0.6], ids=["up", "down"])
def test_a_plane_wave_in_a_stack_of_layers_and_over_a_ground(polarization, theta):
    wave = gfem.PlaneWave("w", theta=theta, phi=0.9, polarization=polarization)
    points = _points()
    stack = gfem.Background([GLASS, SILICON, AIR], interfaces=[-0.3 * UM, 0.25 * UM])
    _check(jacobian(wave, stack, points, F), _differences(wave, stack, points))
    if theta > math.pi / 2:
        ground = gfem.Background([AIR], ground=-0.9 * UM)
        _check(jacobian(wave, ground, points, F), _differences(wave, ground, points))


@pytest.mark.parametrize("polarization", ["TE", "TM", "RCP"])
def test_a_gaussian_beam(polarization):
    beam = gfem.GaussianBeam(
        "b",
        waist=0.7 * UM,
        focus=(0.1 * UM, -0.05 * UM, 0.02 * UM),
        theta=0.5,
        phi=1.0,
        polarization=polarization,
    )
    background = gfem.Background(AIR)
    points = _points()
    _check(
        jacobian(beam, background, points, F), _differences(beam, background, points)
    )


def _tilted(points, frequency):
    k = 2 * math.pi * frequency / const.c * np.array([0.3, -0.5, math.sqrt(0.66)])
    return np.exp(-1j * points @ k)[:, None] * np.array([1.0, 0.5j, 0.0])


def test_an_incident_field_function_is_differenced_to_the_closed_form():
    # the difference of a user function: fourth order at 1e-3 / k, 1e-12 on
    # a plane wave (truncation (1e-3)^4 / 30, round-off 1e-13)
    function = gfem.IncidentField("f", _tilted)
    background = gfem.Background(AIR)
    points = _points()
    got = jacobian(function, background, points, F)
    k = K0 * np.array([0.3, -0.5, math.sqrt(0.66)])
    w = _tilted(points, F)
    np.testing.assert_allclose(
        got, -1j * w[:, :, None] * k, rtol=0, atol=1e-10 * np.abs(w).max() * K0
    )


def test_no_points_have_no_jacobian():
    background = gfem.Background(AIR)
    for source in (
        gfem.PlaneWave("w", theta=0.3, polarization="TE"),
        gfem.GaussianBeam("b", waist=0.7 * UM, theta=0.0, polarization="TE"),
        gfem.IncidentField("f", _tilted),
    ):
        assert jacobian(source, background, np.zeros((0, 3)), F).shape == (0, 3, 3)
