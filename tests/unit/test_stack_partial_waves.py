r"""The batched partial waves of the far field's test field against `StackWave`.

For each far-field direction the test field is the stack's total field of
the plane wave arriving from it (`gfem.PlaneWave` with
``theta=pi - theta, phi=phi + pi``); its partial waves are solved for all
directions at once. They must reproduce `StackWave.electric` per direction,
for the Jones vectors :math:`(1, 0)` (:math:`\hat q = \hat\theta`) and
:math:`(0, -1)` (:math:`\hat q = \hat\phi`), above and below the stack, past
the critical angle, with a ground plane, and with a magnetic layer.
"""

import math

import numpy as np
import pytest

import gfem
from gfem._transfer_matrix import StackWave

C0 = 299792458.0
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
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    ]
    return np.concatenate(points)


@pytest.mark.parametrize("name", list(STACKS))
def test_partial_waves_equal_the_stack_wave_per_direction(name):
    background, above = STACKS[name]
    theta = THETA[THETA < math.pi / 2] if above else THETA
    phi = PHI[: len(theta)] if above else PHI
    waves = StackWave.partial_waves(background, F, theta, phi)
    points = _points(background)
    layers = gfem._transfer_matrix.layer_index(background, points[:, 2])
    got = waves.electric(points, layers)
    worst = 0.0
    for i, (t, p) in enumerate(zip(theta, phi, strict=True)):
        for col, jones in enumerate(((1.0, 0.0), (0.0, -1.0))):
            wave = gfem.PlaneWave("w", theta=math.pi - t, phi=p + math.pi, polarization=jones)
            ref = StackWave(background, wave, F).electric(points)
            # field magnitude is up to ~3 (evanescent and standing waves)
            worst = max(worst, np.abs(got[i, :, :, col] - ref).max() / np.abs(ref).max())
    # round-off: both solve the same 2n x 2n system (cond of a lossless Fresnel
    # stack below ~1e2) in LAPACK, phases below ~15 rad: ~1e2 * 2.2e-16 * 15;
    # gate 1e-12, two orders of margin over that bound
    assert worst < 1e-12, worst
    print(f"partial waves vs StackWave, {name}: worst {worst:.2e}")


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
