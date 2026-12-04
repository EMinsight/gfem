r"""`StackWave`: the NumPy field unchanged, and its derivative in the plane heights.

The field must stay the transfer matrix it was before its steps ran on an
array module: `_Reference` is that implementation, kept verbatim, and the
NumPy path must reproduce it to the last bit on the same machine (the
same operations in the same order).

`StackWave.plane_derivative` (forward-mode autodiff in double precision)
is checked against a fourth-order central difference of the field in each
plane height, each point keeping its layer. Step: :math:`h = 10^{-4}` of
the thinnest finite layer :math:`t`. Error budget, relative to the largest
derivative, of order :math:`k_z |w|`: truncation
:math:`(k_z h)^4/30 \lesssim (2\pi n\cdot 10^{-4}\,t/\lambda)^4 \approx
10^{-14}` for :math:`t \le \lambda`, :math:`n \le 3.5`; round-off
:math:`1.5\,\epsilon\,|w| / (h\,k_z|w|) = 1.5\,\epsilon/(k_z h) \approx
10^{-11}` with :math:`\epsilon = 2.2\cdot10^{-16}` and :math:`k_z h \ge
3\cdot10^{-5}`, amplified by the condition number of the stack's
:math:`2n\times2n` system (below :math:`10^3` here). Gate :math:`10^{-8}`.
"""

import math

import numpy as np
import pytest
import scipy.constants as const

import gfem
from gfem._background import Background
from gfem._sources import PlaneWave, jones
from gfem._transfer_matrix import (
    StackWave,
    _branch,
    layer_constants,
    layer_index,
)

UM = 1e-6
F = const.c / UM  # vacuum wavelength 1 um
RNG = np.random.default_rng(7)
SI, OXIDE, AIR = (
    gfem.Material(eps_r=12.0),
    gfem.Material(eps_r=2.1),
    gfem.Material(),
)
LOSSY = gfem.Material(eps_r=4.0, tan_delta=0.05)

#: (stack, polar angle): from below and above, a lossy and an evanescent
#: layer (incidence from silicon beyond the oxide's critical angle), over a
#: ground plane, and one layer over a ground plane.
CASES = {
    "up": (
        gfem.Background([OXIDE, LOSSY, SI, AIR], interfaces=[-0.4 * UM, 0.0, 0.3 * UM]),
        0.4,
    ),
    "down": (
        gfem.Background([SI, OXIDE, LOSSY, AIR], interfaces=[-0.5 * UM, 0.0, 0.2 * UM]),
        math.pi - 0.6,
    ),
    "evanescent": (
        gfem.Background([SI, OXIDE, SI], interfaces=[0.0, 0.15 * UM]),
        0.9,
    ),
    "ground": (
        gfem.Background(
            [OXIDE, LOSSY, AIR], interfaces=[-0.3 * UM, 0.1 * UM], ground=-0.7 * UM
        ),
        math.pi - 0.5,
    ),
    "ground only": (gfem.Background(OXIDE, ground=-0.2 * UM), math.pi - 0.3),
}
POLARIZATIONS = ("TE", "TM", "RCP")


def _points(stack, n=60):
    """Random points across the stack, plus points on each plane."""
    planes = [*np.asarray(stack.interfaces, float).tolist()]
    if stack.ground is not None:
        planes.append(float(stack.ground))
    lo = min(planes, default=0.0) - 0.5 * UM
    hi = max(planes, default=0.0) + 0.5 * UM
    if stack.ground is not None:
        lo = float(stack.ground)
    xy = RNG.uniform(-1, 1, (n, 2)) * UM
    z = RNG.uniform(lo, hi, n)
    on = np.c_[RNG.uniform(-1, 1, (len(planes), 2)) * UM, planes]
    return np.r_[np.c_[xy, z], on]


def _wave(theta, pol):
    return PlaneWave("w", theta=theta, phi=0.3, polarization=pol, amplitude=1.5 - 0.5j)


@pytest.mark.parametrize("pol", POLARIZATIONS)
@pytest.mark.parametrize("case", CASES)
def test_the_numpy_field_is_the_transfer_matrix_to_the_last_bit(case, pol):
    stack, theta = CASES[case]
    points = _points(stack)
    wave = _wave(theta, pol)
    new, ref = StackWave(stack, wave, F), _Reference(stack, wave, F)
    # the same NumPy operations in the same order: equal bits
    assert np.array_equal(new.electric(points), ref.electric(points))
    assert np.array_equal(new.magnetic(points), ref.magnetic(points))
    assert np.array_equal(new.jacobian(points), ref.jacobian(points))


def _moved(stack, k, dz):
    """``stack`` with plane ``k`` (interfaces, then the ground) moved by ``dz``."""
    planes = np.asarray(stack.interfaces, float).copy()
    ground = stack.ground
    if k < len(planes):
        planes[k] += dz
    else:
        ground = float(ground) + dz
    return gfem.Background(list(stack.layers), interfaces=planes, ground=ground)


def _thinnest(stack):
    planes = np.asarray(stack.interfaces, float).tolist()
    if stack.ground is not None:
        planes = [float(stack.ground), *planes]
    gaps = np.diff(planes)
    return float(gaps.min()) if len(gaps) else 0.2 * UM


@pytest.mark.parametrize("pol", POLARIZATIONS)
@pytest.mark.parametrize("case", CASES)
def test_the_plane_derivative_is_the_difference_of_the_field(case, pol):
    stack, theta = CASES[case]
    points = _points(stack)
    wave = _wave(theta, pol)
    base = StackWave(stack, wave, F)
    layer = layer_index(stack, points[:, 2])
    d = base.plane_derivative(points)
    count = len(np.asarray(stack.interfaces)) + (stack.ground is not None)
    assert d.shape == (len(points), 3, count)
    h = 1e-4 * _thinnest(stack)

    def field(k, dz):
        # each point keeps the layer it has in the unmoved stack
        return StackWave(_moved(stack, k, dz), wave, F)._fields(
            points, magnetic=False, layer=layer
        )

    for k in range(count):
        fd = (
            -field(k, 2 * h) + 8 * field(k, h) - 8 * field(k, -h) + field(k, -2 * h)
        ) / (12 * h)
        scale = np.abs(fd).max()
        assert scale > 0
        assert np.abs(d[:, :, k] - fd).max() <= 1e-8 * scale


def test_a_homogeneous_stack_has_no_plane():
    wave = StackWave(gfem.Background(AIR), _wave(0.3, "TE"), F)
    assert wave.plane_derivative(_points(gfem.Background(AIR))).shape == (60, 3, 0)


def test_moving_the_top_plane_under_top_incidence_keeps_the_incoming_wave():
    r"""The incident wave keeps its phase at the origin in its own layer.

    Above the stack the field is the incident down wave, whose phase is
    given at the origin, plus the reflected up wave, referenced at the top
    plane: only the reflected wave, :math:`\propto e^{-i k_z z}`, moves with
    the top plane, so its derivative times :math:`e^{+i k_z z}` is the same
    at every height.
    """
    stack, theta = CASES["down"]
    wave = StackWave(stack, _wave(theta, "TE"), F)
    top = np.asarray(stack.interfaces, float)[-1]
    z = top + np.array([0.3, 0.7]) * UM
    points = np.c_[np.zeros((2, 2)), z]
    d = wave.plane_derivative(points)[:, :, -1]
    a, b = (d[i] * np.exp(1j * wave.kz[-1] * z[i]) for i in range(2))
    assert np.abs(d).max() > 0
    # both are one complex vector, computed through different exponentials
    assert np.abs(a - b).max() <= 1e-12 * np.abs(a).max()


class _Reference:
    """The field of a `gfem.PlaneWave` in a background stack at one frequency.

    The source is assumed solvable there (`gfem._incident.check_solvable`):
    a lossless incidence layer, no grazing incidence, and incidence from
    above over a ground plane.
    """

    def __init__(self, background: Background, wave: PlaneWave, frequency: float):
        """Solve the amplitudes (see the module docstring)."""
        eps, mu = layer_constants(background, frequency)
        n = len(eps)
        planes = np.asarray(background.interfaces, float)
        self.background = background
        self.mu = mu
        self.omega = 2 * math.pi * frequency
        k0 = self.omega / const.c
        self.k = k0 * np.sqrt(eps * mu)
        up = math.cos(wave.theta) > 0
        j_in = 0 if up else n - 1
        k_in = float(self.k[j_in].real)
        self.kt = k_in * math.sin(wave.theta)
        self.kappa = np.array([math.cos(wave.phi), math.sin(wave.phi), 0.0])
        self.phi_hat = np.array([-math.sin(wave.phi), math.cos(wave.phi), 0.0])
        self.kz = _branch(self.k**2 - self.kt**2)
        # the plane each wave leaves: the up wave the layer's bottom, the
        # down wave its top; the infinite layers use their one plane
        ground = background.ground
        bottom = planes[0] if n > 1 else 0.0
        top = planes[-1] if n > 1 else 0.0
        self.z_up = np.r_[bottom if ground is None else ground, planes]
        self.z_down = np.r_[planes, top]
        if n == 1 and ground is not None:
            self.z_down = np.array([ground])
        a_tm, a_te = jones(wave.polarization) * complex(wave.amplitude)
        # incident amplitude at its plane, its phase given at the origin
        kz_in = self.kz[j_in]
        if up:
            incident = np.exp(-1j * kz_in * self.z_up[0])
        else:
            incident = np.exp(1j * kz_in * self.z_down[-1])
        self.amplitudes = {
            pol: self._solve(pol, a * incident, up, planes)
            for pol, a in (("TM", a_tm), ("TE", a_te))
        }

    def _tangential(self, pol: str, j: int, sign: int) -> tuple[complex, complex]:
        r"""Unit wave's tangential :math:`E` and :math:`\omega\mu_0 H`, scalars.

        TE: :math:`E` along :math:`\hat\phi`, :math:`H` along
        :math:`\hat\kappa`; TM: :math:`E` along :math:`\hat\kappa`, :math:`H`
        along :math:`\hat\phi`. ``sign`` is +1 for the up wave.
        """
        kz, k, mu = sign * self.kz[j], self.k[j], self.mu[j]
        if pol == "TM":
            return kz / k, k / mu
        return 1.0, -kz / mu

    def _solve(
        self, pol: str, incident: complex, up: bool, planes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.k)
        # unknowns: U_0..U_{n-1}, D_0..D_{n-1}
        size = 2 * n
        m = np.zeros((size, size), complex)
        rhs = np.zeros(size, complex)
        row = 0
        for i, z in enumerate(planes):  # layer i below, i + 1 above
            for j, side in ((i, 1.0), (i + 1, -1.0)):
                e_up = np.exp(-1j * self.kz[j] * (z - self.z_up[j]))
                e_down = np.exp(1j * self.kz[j] * (z - self.z_down[j]))
                for comp in (0, 1):
                    m[row + comp, j] += side * self._tangential(pol, j, 1)[comp] * e_up
                    m[row + comp, n + j] += (
                        side * self._tangential(pol, j, -1)[comp] * e_down
                    )
            row += 2
        # the incident wave, and nothing from infinity on the far side
        if up:
            m[row, 0], rhs[row] = 1.0, incident
            m[row + 1, 2 * n - 1] = 1.0
        else:
            m[row, 2 * n - 1], rhs[row] = 1.0, incident
            ground = self.background.ground
            if ground is None:
                m[row + 1, 0] = 1.0
            else:  # E_t = 0 on the ground plane
                e_down = np.exp(1j * self.kz[0] * (ground - self.z_down[0]))
                m[row + 1, 0] = self._tangential(pol, 0, 1)[0]
                m[row + 1, n] = self._tangential(pol, 0, -1)[0] * e_down
        x = np.linalg.solve(m, rhs)
        # the wave nothing feeds is exactly zero (the solve's round-off is not
        # amplitude): the field sums here add a finite phase times that zero
        if up:
            x[2 * n - 1] = 0.0
        elif self.background.ground is None:
            x[0] = 0.0
        return x[:n], x[n:]

    def _waves(self, j: int, sign: int) -> tuple[np.ndarray, np.ndarray]:
        """The wave vector and the TM unit vector of a wave in layer ``j``."""
        kz = sign * self.kz[j]
        k_vec = self.kt * self.kappa + kz * np.array([0.0, 0.0, 1.0])
        theta_hat = (kz * self.kappa - self.kt * np.array([0.0, 0.0, 1.0])) / self.k[j]
        return k_vec, theta_hat

    def _fields(
        self, points: np.ndarray, magnetic: bool, *, gradient: bool = False
    ) -> np.ndarray:
        points = np.asarray(points, float).reshape(-1, 3)
        z = points[:, 2]
        layer = layer_index(self.background, z)
        lateral = np.exp(-1j * self.kt * (points @ self.kappa))
        out = np.zeros((len(points), 3, 3) if gradient else (len(points), 3), complex)
        for j in np.unique(layer):
            on = layer == j
            for sign, ref, which in ((1, self.z_up[j], 0), (-1, self.z_down[j], 1)):
                k_vec, theta_hat = self._waves(j, sign)
                e = (
                    self.amplitudes["TM"][which][j] * theta_hat
                    + self.amplitudes["TE"][which][j] * self.phi_hat
                )
                if magnetic:
                    e = np.cross(k_vec, e) / (self.omega * const.mu_0 * self.mu[j])
                phase = np.exp(-1j * sign * self.kz[j] * (z[on] - ref)) * lateral[on]
                if gradient:
                    # every partial wave is e^{-i k.r} times a constant
                    out[on] += phase[:, None, None] * e[None, :, None] * (-1j * k_vec)
                else:
                    out[on] += phase[:, None] * e[None, :]
        return out

    def electric(self, points: np.ndarray) -> np.ndarray:
        """The electric field at ``points`` (``(n, 3)``, m), V/m."""
        return self._fields(points, magnetic=False)

    def magnetic(self, points: np.ndarray) -> np.ndarray:
        """The magnetic field at ``points`` (``(n, 3)``, m), A/m."""
        return self._fields(points, magnetic=True)

    def jacobian(self, points: np.ndarray) -> np.ndarray:
        r""":math:`\partial_b E_a` at ``points`` (``(n, 3)``, m): ``(n, 3, 3)``, V/m².

        Indexed ``[point, a, b]``. Each partial wave is a constant times
        :math:`e^{-i\mathbf{k}\cdot\mathbf{r}}`, so its gradient is
        :math:`-i\mathbf{k}` times its field. A point on a stack plane takes
        the layer `layer_index` gives it, as `electric` does.
        """
        return self._fields(points, magnetic=False, gradient=True)
