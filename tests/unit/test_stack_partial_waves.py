r"""The batched partial waves of the far field's test field against `StackWave`.

For each far-field direction the test field is the stack's total field of
the plane wave arriving from it (`gfem.PlaneWave` with
``theta=pi - theta, phi=phi + pi``); its partial waves are solved for all
directions at once. They must reproduce `StackWave.electric` per direction,
for the Jones vectors :math:`(1, 0)` (:math:`\hat q = \hat\theta`) and
:math:`(0, -1)` (:math:`\hat q = \hat\phi`), above and below the stack, past
the critical angle, with a ground plane, and with a magnetic layer.
"""

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as const

import gfem
from gfem._transfer_matrix import StackWave

C0 = const.c
UM = 1e-6
F = C0 / UM

AIR = gfem.Material()
GLASS = gfem.Material(eps_r=2.25)
MAGNETIC = gfem.Material(eps_r=1.125, mu_r=2.0)
FILM = gfem.Material(eps_r=4.0)

#: name: (background, directions above only)
STACKS = {
    "half-space": (gfem.Background([GLASS, AIR], interfaces=[0.5 * UM]), False),
    "magnetic": (gfem.Background([MAGNETIC, AIR], interfaces=[0.5 * UM]), False),
    "three layers": (
        gfem.Background([GLASS, FILM, AIR], interfaces=[-0.3 * UM, 0.4 * UM]),
        False,
    ),
    "film on ground": (
        gfem.Background([FILM, AIR], interfaces=[0.2 * UM], ground=0.0),
        True,
    ),
    "identical layers": (gfem.Background([AIR, AIR], interfaces=[0.5 * UM]), False),
}

# the directions: above and below the stack, past the critical angle of glass
# (asin(1/1.5) = 0.7297 from the normal), several azimuths
THETA = np.array([0.05, 0.4, 0.8, 1.3, 1.55, math.pi - 1.55, math.pi - 1.0, 2.9])
PHI = np.array([0.0, 0.7, 2.0, 4.0, 5.5, 0.3, 1.1, 3.0])


def _points(background, n=12):
    """Points in every layer of the stack (m), a plane's neighbourhood included."""
    rng = np.random.default_rng(7)
    planes = np.asarray(background.interfaces, float)
    ground = background.ground
    low = (planes[0] if len(planes) else 0.0) - 0.6 * UM
    if ground is not None:
        low = ground
    edges = np.r_[low, planes, planes[-1] + 0.6 * UM if len(planes) else 0.6 * UM]
    points = [
        np.c_[
            rng.uniform(-1, 1, (n, 2)) * UM,
            rng.uniform(a, b, n),
        ]
        for a, b in itertools.pairwise(edges)
    ]
    return np.concatenate(points)


@pytest.mark.parametrize("name", list(STACKS))
def test_partial_waves_equal_the_stack_wave_per_direction(name):
    background, above = STACKS[name]
    theta = THETA[THETA <= 1.5] if above else THETA
    phi = PHI[: len(theta)] if above else PHI
    waves = StackWave.partial_waves(background, F, theta, phi)
    points = _points(background)
    layers = gfem._transfer_matrix.layer_index(background, points[:, 2])
    got = waves.electric(points, layers)
    worst = 0.0
    for i, (t, p) in enumerate(zip(theta, phi, strict=True)):
        for col, jones in enumerate(((1.0, 0.0), (0.0, -1.0))):
            wave = gfem.PlaneWave(
                "w", theta=math.pi - t, phi=p + math.pi, polarization=jones
            )
            ref = StackWave(background, wave, F).electric(points)
            # field magnitude is up to ~3 (evanescent and standing waves)
            worst = max(
                worst, np.abs(got[i, :, :, col] - ref).max() / np.abs(ref).max()
            )
    # round-off: both solve the same 2n x 2n system (cond of a lossless Fresnel
    # stack below ~1e2) in LAPACK, phases below ~15 rad: ~1e2 * 2.2e-16 * 15;
    # gate 1e-12, two orders of margin over that bound
    assert worst < 1e-12, worst


def test_the_half_space_of_a_direction_sets_its_permeability():
    background = STACKS["magnetic"][0]
    waves = StackWave.partial_waves(background, F, [0.3, math.pi - 0.3], [0.0, 0.0])
    # the top layer is air (mu 1), the bottom one the magnetic glass (mu 2)
    np.testing.assert_array_equal(waves.mu, [1.0, 2.0])


def test_partial_waves_refuse_grazing_and_below_a_ground():
    background = STACKS["film on ground"][0]
    with pytest.raises(ValueError, match="grazing"):
        StackWave.partial_waves(background, F, [math.pi / 2], [0.0])
    with pytest.raises(ValueError, match="ground"):
        StackWave.partial_waves(background, F, [2.5], [0.0])


# --- a dense top layer over air: total internal reflection, evanescent below -----

SILICON = gfem.Material(eps_r=12.25)
#: The incidence is 30 degrees from the normal in the dense layer (index 3.5),
#: past its critical angle asin(1/3.5) = 16.6 degrees.
SIN_I = 0.5


def _tir_decay_and_transmission():
    r"""The decay rate a (1/m) and |t| of a TE wave from silicon into air at 30 degrees.

    Fresnel: :math:`t = 2k_{z1}/(k_{z1} + k_{z2})` with :math:`k_{z2} = -ia`,
    :math:`a = k_0\sqrt{n_1^2\sin^2\theta - 1}`, and
    :math:`k_{z1}^2 + a^2 = k_0^2(n_1^2 - 1)`.
    """
    k0 = 2 * math.pi * F / C0
    n1sq = 12.25
    a = k0 * math.sqrt(n1sq * SIN_I**2 - 1)
    kz1 = k0 * math.sqrt(n1sq * (1 - SIN_I**2))
    return a, 2 * kz1 / math.hypot(kz1, a)


# The field below is |t| e^{a z}. Round-off: the exponent a z reaches 541 at 60
# lambda below the plane, and its rounding gives a relative error of 541 * 2.2e-16 =
# 1.2e-13; the solve adds ~1e1 * 2.2e-16. Gate 1e-11, two orders of margin. The
# pinned-to-zero wave that grows away from the stack (1e12 V/m at 3 um, NaN
# at 34 lambda before) shows as O(1) or NaN here.
TIR_RTOL = 1e-11
# the air side: below a dense top layer, or above a dense bottom layer
_DEPTHS = np.array([3 * UM, 60 * UM, 0.2 * UM])
#: side: (background, far-field direction, point layer, height sign)
TIR_SIDES = {
    "below": (
        gfem.Background([AIR, SILICON], interfaces=[0.0]),
        math.asin(SIN_I),
        0,
        -1.0,
    ),
    "above": (
        gfem.Background([SILICON, AIR], interfaces=[0.0]),
        math.pi - math.asin(SIN_I),
        1,
        1.0,
    ),
}


def _deep(side):
    """The points in the air, their layer and the decay :math:`e^{-a|z|}`."""
    _, _, layer, sign = TIR_SIDES[side]
    points = np.c_[np.zeros((3, 2)), sign * _DEPTHS]
    a, _ = _tir_decay_and_transmission()
    return points, np.full(3, layer), np.exp(-a * _DEPTHS)


@pytest.mark.parametrize("side", TIR_SIDES)
def test_the_partial_waves_in_air_next_to_a_dense_layer_decay_as_the_fresnel_field(
    side,
):
    background, theta, _, _ = TIR_SIDES[side]
    _, t = _tir_decay_and_transmission()
    points, layers, decay = _deep(side)
    waves = StackWave.partial_waves(background, F, [theta], [0.4])
    got = waves.electric(points, layers)  # (1, p, 3, 2)
    assert np.isfinite(got).all()
    # column 1 is the TE field; the unit field is divided by the decay first,
    # its square underflows at 60 lambda
    magnitude = np.linalg.norm(got[0, :, :, 1] / decay[:, None], axis=-1)
    np.testing.assert_allclose(magnitude, t, rtol=TIR_RTOL)


@pytest.mark.parametrize("pol", [(0.0, 1.0), (1.0, 0.0)])
@pytest.mark.parametrize("side", TIR_SIDES)
def test_the_stack_wave_in_air_next_to_a_dense_layer_is_finite_and_decays(side, pol):
    background, theta, _, _ = TIR_SIDES[side]
    _, t = _tir_decay_and_transmission()
    points, _, decay = _deep(side)
    wave = gfem.PlaneWave("w", theta=math.pi - theta, phi=0.4, polarization=pol)
    stack = StackWave(background, wave, F)
    field = stack.electric(points)
    assert np.isfinite(field).all()
    assert np.isfinite(stack.magnetic(points)).all()
    assert np.isfinite(stack.jacobian(points)).all()
    assert np.isfinite(stack.plane_derivative(points)).all()
    magnitude = np.linalg.norm(field / decay[:, None], axis=-1)
    if pol == (0.0, 1.0):  # TE: the closed form
        np.testing.assert_allclose(magnitude, t, rtol=TIR_RTOL)
    else:  # TM: the same decay, whatever the transmission amplitude
        np.testing.assert_allclose(magnitude, magnitude[0], rtol=TIR_RTOL)


@pytest.mark.parametrize("side", TIR_SIDES)
def test_partial_waves_in_air_next_to_a_dense_layer_equal_the_stack_wave(side):
    background, theta, _, _ = TIR_SIDES[side]
    points, layers, decay = _deep(side)
    phi = 0.4
    waves = StackWave.partial_waves(background, F, [theta], [phi])
    got = waves.electric(points, layers)
    for col, jones in enumerate(((1.0, 0.0), (0.0, -1.0))):
        wave = gfem.PlaneWave(
            "w", theta=math.pi - theta, phi=phi + math.pi, polarization=jones
        )
        ref = StackWave(background, wave, F).electric(points) / decay[:, None]
        difference = np.linalg.norm(got[0, :, :, col] / decay[:, None] - ref, axis=-1)
        # both are |t| e^{-a|z|} times a unit vector; same gate as above
        assert (difference / np.linalg.norm(ref, axis=-1) < TIR_RTOL).all()


# --- the planes' derivative ---------------------------------------------------------


def _heights(background):
    """The interfaces' heights then the ground's, a vector (m)."""
    ground = [] if background.ground is None else [background.ground]
    return np.r_[np.asarray(background.interfaces, float), ground]


def waves_field(background, theta, phi, points):
    """The partial waves' field at ``points``, ``(n_dir, p, 3, 2)``."""
    waves = StackWave.partial_waves(background, F, theta, phi)
    layers = gfem._transfer_matrix.layer_index(background, points[:, 2])
    return waves.electric(points, layers)


def _field_of_heights(background, theta, phi, points, layers):
    """The partial waves' field at fixed points and layers as a function of heights."""
    count = len(background.interfaces)

    def field(heights):
        moved = gfem.Background(
            background.layers,
            interfaces=heights[:count],
            ground=None if background.ground is None else heights[count],
        )
        waves = StackWave.partial_waves(moved, F, theta, phi, xp=jnp)
        out = jnp.zeros((len(theta), len(points), 3, 2), complex)
        for w, j in enumerate(waves.layer):
            on = layers == j
            phase = jnp.exp(
                -1j * (waves.k_vector[:, w, :] @ points[on].T)
                + waves.phase_shift[:, w, None]
            )
            out = out.at[:, on].add(
                phase[:, :, None, None] * waves.amplitude[:, w, None]
            )
        return out

    return field


@pytest.mark.parametrize("name", list(STACKS))
def test_partial_waves_plane_derivative_equals_the_stack_wave_s(name, record_property):
    background, above = STACKS[name]
    theta = THETA[THETA <= 1.5] if above else THETA
    phi = PHI[: len(theta)] if above else PHI
    points = _points(background)
    layers = gfem._transfer_matrix.layer_index(background, points[:, 2])
    field = _field_of_heights(background, theta, phi, points, layers)
    got = np.asarray(jax.jacfwd(field)(jnp.asarray(_heights(background))))
    scale = 2 * math.pi / UM * np.abs(waves_field(background, theta, phi, points)).max()
    worst = 0.0
    for i, (t, p) in enumerate(zip(theta, phi, strict=True)):
        for col, jones in enumerate(((1.0, 0.0), (0.0, -1.0))):
            wave = gfem.PlaneWave(
                "w", theta=math.pi - t, phi=p + math.pi, polarization=jones
            )
            ref = StackWave(background, wave, F).plane_derivative(points)
            worst = max(worst, np.abs(got[i, :, :, col, :] - ref).max() / scale)
    # the errors are measured against the natural size of a derivative, k |E|
    # (a plane's height enters through phases k z): two identical layers have
    # a derivative that is exactly zero, which a relative error cannot gate.
    # Both differentiate the same steps by forward-mode autodiff, one through
    # a batched solve of the 2n x 2n systems and the other through one
    # solve each: the forward's bound (cond below ~1e2 times 2.2e-16 times
    # phases below ~15 rad, 3.3e-13) times a further factor of 10 for the
    # derivative of the phases and of the solve, 3.3e-12; gate 1e-11
    record_property("worst error over k|E|", str(worst))
    assert worst < 1e-11, worst


@pytest.mark.parametrize("name", ["half-space", "film on ground"])
def test_the_jax_partial_waves_keep_the_numpy_forward(name):
    background, above = STACKS[name]
    theta = THETA[THETA <= 1.5] if above else THETA
    phi = PHI[: len(theta)] if above else PHI
    numpy = StackWave.partial_waves(background, F, theta, phi)
    traced = StackWave.partial_waves(background, F, theta, phi, xp=jnp)
    np.testing.assert_array_equal(traced.k_vector, numpy.k_vector)
    scale = np.abs(numpy.amplitude).max()
    # the same steps in NumPy and in XLA: only the library solve and the
    # transcendental functions differ, a few condition numbers of round-off
    # (cond below ~1e2, 2.2e-16, phases below ~15 rad: 3.3e-13), gate 1e-12
    assert np.abs(np.asarray(traced.amplitude) - numpy.amplitude).max() < 1e-12 * scale
    shift = np.abs(numpy.phase_shift).max()
    assert (
        np.abs(np.asarray(traced.phase_shift) - numpy.phase_shift).max() < 1e-12 * shift
    )
