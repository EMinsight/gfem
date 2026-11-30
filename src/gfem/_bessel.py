r"""A Bessel beam's field in a background stack, exact to round-off.

A Bessel beam is a cone of plane waves of half-angle :math:`\theta_0` about an
axis :math:`e_3`. With the beam frame :math:`(e_1, e_2, e_3)` of
`gfem._sources.propagation_basis` and the azimuth :math:`\phi_s` of a wave
about :math:`e_3`, measured from :math:`e_1` toward :math:`e_2`,

.. math::

    \hat k_s = \cos\theta_0\,e_3 + \sin\theta_0\,\hat\kappa_s,\quad
    \hat\kappa_s = \cos\phi_s\,e_1 + \sin\phi_s\,e_2,\quad
    \hat t_s = \partial_{\theta_0}\hat k_s,\quad
    \hat p_s = e_3\times\hat\kappa_s,

.. math::

    E(\mathbf{r}) = \frac{i^{|\ell|}}{2\pi}\oint E_0\,e^{-i\ell\phi_s}
    \bigl[a_\mathrm{TM}(\phi_s)\,\hat t_s + a_\mathrm{TE}(\phi_s)\,\hat p_s\bigr]
    e^{-ik\hat k_s\cdot(\mathbf{r}-\mathbf{c})}\,d\phi_s

in a homogeneous medium: the axis-frame Jones pair is turned by each wave's
azimuth, :math:`a_\mathrm{TM}(\phi) = a_\mathrm{TM}\cos\phi +
a_\mathrm{TE}\sin\phi` and :math:`a_\mathrm{TE}(\phi) = -a_\mathrm{TM}\sin\phi
+ a_\mathrm{TE}\cos\phi`; ``"radial"`` and ``"azimuthal"`` put every wave on
:math:`\hat t_s` and :math:`\hat p_s` with the coefficient :math:`i`, as the
Laguerre-Gaussian beam's :math:`iC_1`. The factor :math:`i^{|\ell|}` (and that
:math:`i`) makes the near-axis leading term real and positive: :math:`E_\rho`
of the radial and :math:`E_\varphi` of the azimuthal beam. In a stack each wave is the
`gfem._transfer_matrix.StackWave` of the plane wave with that direction and
field, its phase referred to :math:`\mathbf{c}` in the incidence layer.

On an axis along :math:`\pm z` every wave has the same :math:`k_t =
k_\mathrm{in}\sin\theta_0`, so the transfer-matrix amplitudes of the TE and
TM partial waves do not depend on the azimuth: two solves serve the cone. In
each layer and direction the vectors :math:`E`, :math:`H` and the tensor
:math:`\nabla E = -i\,E\otimes\mathbf{k}` of a partial wave are trigonometric
polynomials of the lab azimuth :math:`\phi` of degree at most 2, 2 and 3, so a
16-point FFT gives their coefficients :math:`C_q` exactly, and the integral of
each harmonic over the cone is the Jacobi-Anger identity

.. math::

    \frac{1}{2\pi}\oint e^{in\phi}\,e^{-ik_t\rho\cos(\phi-\alpha)}\,d\phi
    = (-i)^n J_n(k_t\rho)\,e^{in\alpha}.

So, with :math:`m = -h\ell`, :math:`h = \operatorname{sgn}\cos\theta`,
:math:`(\rho, \alpha)` the polar coordinates about the axis through
:math:`\mathbf{c}`, and :math:`K` the phase constant of the weight,

.. math::

    E = K\,e^{ihk_{z,\mathrm{in}}c_z}\sum_\pm e^{\mp ik_{z,j}(z - z^\pm_j)}
    \sum_q (-i)^{m+q}J_{m+q}(k_t\rho)\,e^{i(m+q)\alpha}\,C^\pm_{j,q}.

In a homogeneous background an axis off :math:`\pm z` turns the points into the
beam frame and the vectors back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.constants as const
import scipy.special as sp

from gfem._background import Background, lossless
from gfem._sources import PlaneWave, jones, propagation_basis
from gfem._transfer_matrix import (
    StackWave,
    incidence_layer,
    layer_index,
    number,
)

__all__ = [
    "BesselField",
    "check",
    "complex_amplitude",
    "reference_intensity",
]

# The azimuth samples of the FFT; the per-wave tensors have degree <= 3, so
# 16 leaves the harmonics 4..12 as an alias check
_SAMPLES = 16
# Angle (rad) accepted as on axis on a stack, where a tilt is refused
_AXIS_TOL = 1e-12
# sin(pi) is 1.2e-16: a few ulp of the angle accepts theta = 0 and pi only
_ROUNDOFF_TOL = 4e-16
_MINUS_I_POWERS = (1.0 + 0j, -1j, -1.0 + 0j, 1j)


def _layered(background: Background) -> bool:
    return len(background.layers) > 1 or background.ground is not None


def _on_axis(theta: float, *, layered: bool) -> bool:
    r"""Whether the beam axis is taken to lie along :math:`\pm z`.

    A homogeneous background rotates any other axis exactly, so only
    :math:`\sin\theta` at round-off of :math:`0` or :math:`\pi` counts as on
    axis. On a stack a tilt is refused, so the tolerance `_AXIS_TOL` is the
    angle whose neglect changes the field by about that much: the cone waves'
    directions shift by :math:`\sin\theta`, and a field point a distance
    :math:`d` from the centre sees a phase error :math:`k d \sin\theta`,
    below :math:`10^{-11}` for :math:`k d` up to :math:`10`, under the field
    gates.
    """
    return abs(math.sin(theta)) <= (_AXIS_TOL if layered else _ROUNDOFF_TOL)


def check(source: Any, background: Background) -> None:
    r"""Raise if this version cannot evaluate the Bessel beam ``source``.

    Raises:
        ValueError: The cone angle is outside :math:`(0, \pi/2)`, or an
            up-going beam would start below the background's ground plane.
        NotImplementedError: The incidence layer (or the homogeneous
            background) is lossy, or the axis is tilted on a stack.
    """
    name = getattr(source, "name", "")
    if not 0.0 < float(source.cone_angle) < math.pi / 2:
        raise ValueError(
            f"The BesselBeam {name!r} has cone_angle = {source.cone_angle} rad; "
            "it must lie in the open interval (0, pi/2)."
        )
    if not _layered(background):
        material = background.layers[0]
        if not lossless(material):
            raise NotImplementedError(
                f"The BesselBeam {name!r} comes from a lossy background "
                f"({material!r}); a Bessel beam is solved in a lossless one. "
                "Give the background without tan_delta or conductivity."
            )
        return
    if not _on_axis(float(source.theta), layered=True):
        raise NotImplementedError(
            f"The BesselBeam {name!r} has its axis tilted (theta = "
            f"{source.theta} rad) on a layered background: its cone waves "
            "would have different transverse wave numbers and no shared "
            "transfer matrix. Put the axis along +z or -z (theta = 0 or pi), "
            "or use a homogeneous background."
        )
    if background.ground is not None and math.cos(float(source.theta)) > 0:
        raise ValueError(
            f"The BesselBeam {name!r} travels up (theta = 0), from below the "
            f"ground plane at z = {background.ground} m, where there is no "
            "field; give it from above (theta = pi)."
        )
    j = incidence_layer(background, float(source.theta))
    material = background.layers[j]
    if not lossless(material):
        raise NotImplementedError(
            f"The BesselBeam {name!r} comes from layer {j} of the background "
            f"stack ({material!r}), which is lossy: its cone waves would be "
            "inhomogeneous and the intensity undefined. Make the incidence "
            "layer lossless; the other layers may be lossy."
        )


def complex_amplitude(source: Any) -> complex:
    """The complex peak field :math:`E_0` of each cone wave, V/m."""
    return complex(source.amplitude)


def reference_intensity(source: Any, background: Background) -> float:
    r"""The intensity :math:`|E_0|^2/(2\eta_\mathrm{in})` of one cone wave, W/m².

    :math:`\eta_\mathrm{in} = \eta_0\sqrt{\mu_r/\varepsilon_r}` of the layer
    the beam comes from.
    """
    material = background.layers[incidence_layer(background, float(source.theta))]
    eta = (
        const.mu_0 * const.c * math.sqrt(number(material.mu_r) / number(material.eps_r))
    )
    return abs(complex_amplitude(source)) ** 2 / (2 * eta)


@dataclass(frozen=True)
class _AxialBeam:
    """A beam on the :math:`+z` axis with its centre at the origin."""

    name: str
    cone_angle: float
    charge: int
    polarization: Any
    amplitude: complex
    theta: float = 0.0
    phi: float = 0.0
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _wave_pair(polarization: Any, phi_s: float) -> tuple[complex, complex]:
    r"""The (TM, TE) coefficients on :math:`(\hat t_s, \hat p_s)` of one wave."""
    if polarization == "radial":
        return 1j, 0j
    if polarization == "azimuthal":
        return 0j, 1j
    a_tm, a_te = jones(polarization)
    c, s = math.cos(phi_s), math.sin(phi_s)
    return a_tm * c + a_te * s, -a_tm * s + a_te * c


class BesselField:
    r"""The field of a Bessel beam in a background at one frequency.

    Args:
        source: The beam, with ``name``, ``cone_angle``, ``center``,
            ``theta``, ``phi``, ``charge``, ``polarization`` and
            ``amplitude``.
        background: The stack the beam crosses.
        frequency: The frequency, Hz.

    Raises:
        ValueError: As `check`.
        NotImplementedError: As `check`.

    Attributes:
        alias: The largest level, relative to the largest harmonic, of the
            azimuth harmonics the 16-point FFT should find empty. Round-off
            when the degree rule holds.
    """

    def __init__(self, source: Any, background: Background, frequency: float):
        """Solve the cone's two transfer matrices and tabulate the harmonics."""
        check(source, background)
        self.background = background
        theta, phi = float(source.theta), float(source.phi)
        self.center = np.asarray(source.center, float)
        self.alias = 0.0
        if not _on_axis(theta, layered=_layered(background)):
            k_hat, e1, e2 = propagation_basis(theta, phi)
            self._rot: np.ndarray | None = np.column_stack([e1, e2, k_hat])
            self._inner = BesselField(
                _AxialBeam(
                    getattr(source, "name", ""),
                    float(source.cone_angle),
                    int(source.charge),
                    source.polarization,
                    complex_amplitude(source),
                ),
                background,
                frequency,
            )
            self.alias = self._inner.alias
            return
        self._rot = None
        self._tabulate(source, frequency)

    def _tabulate(self, source: Any, frequency: float) -> None:
        cone = float(source.cone_angle)
        theta, phi_b = float(source.theta), float(source.phi)
        charge = int(source.charge)
        h = 1 if math.cos(theta) > 0 else -1
        self._h, self._m = h, -h * charge
        # e^{-i l phi_s} = K e^{i m phi_lab}, phi_s = h (phi_lab - phi_b) + pi [h < 0]
        self._k = (
            complex_amplitude(source)
            * 1j ** abs(charge)
            * np.exp(1j * charge * h * phi_b)
            * (-1.0 if h < 0 and charge % 2 else 1.0)
        )
        theta_w = cone if h > 0 else math.pi - cone
        solves = [
            StackWave(
                self.background,
                PlaneWave("w", theta=theta_w, phi=0.0, polarization=p),
                frequency,
            )
            for p in ("TM", "TE")
        ]
        sw = solves[0]
        self._sw = sw
        amp = {"TM": solves[0].amplitudes["TM"], "TE": solves[1].amplitudes["TE"]}
        n_layers = len(sw.k)
        self._kz_in = sw.kz[0 if h > 0 else n_layers - 1]
        frame = propagation_basis(theta, phi_b)
        z_hat = np.array([0.0, 0.0, 1.0])
        samples = []
        for phi_lab in 2 * math.pi * np.arange(_SAMPLES) / _SAMPLES:
            phi_s = h * (phi_lab - phi_b) + (math.pi if h < 0 else 0.0)
            k_b, e1, e2 = frame
            kap_s = math.cos(phi_s) * e1 + math.sin(phi_s) * e2
            t_hat = -math.sin(cone) * k_b + math.cos(cone) * kap_s
            p_hat = np.cross(k_b, kap_s)
            a_tm, a_te = _wave_pair(source.polarization, phi_s)
            # the field on the cone wave's own (theta, phi) frame
            kap = np.array([math.cos(phi_lab), math.sin(phi_lab), 0.0])
            th_hat = np.array(
                [
                    math.cos(theta_w) * kap[0],
                    math.cos(theta_w) * kap[1],
                    -math.sin(theta_w),
                ]
            )
            ph_hat = np.cross(z_hat, kap)
            vec = a_tm * t_hat + a_te * p_hat
            samples.append((kap, ph_hat, complex(vec @ th_hat), complex(vec @ ph_hat)))
        self._z_up, self._z_down = sw.z_up, sw.z_down
        self._coef: dict[tuple[int, int], list[dict[int, np.ndarray]]] = {}
        for j in range(n_layers):
            for sign, which in ((1, 0), (-1, 1)):
                kz = sign * sw.kz[j]
                e_s, h_s, g_s = [], [], []
                for kap, ph_hat, p_tm, p_te in samples:
                    k_vec = sw.kt * kap + kz * z_hat
                    th_j = (kz * kap - sw.kt * z_hat) / sw.k[j]
                    e = (
                        p_tm * amp["TM"][which][j] * th_j
                        + p_te * amp["TE"][which][j] * ph_hat
                    )
                    e_s.append(e)
                    h_s.append(np.cross(k_vec, e) / (sw.omega * const.mu_0 * sw.mu[j]))
                    g_s.append(-1j * e[:, None] * k_vec[None, :])
                tables = []
                for arr in (e_s, h_s, g_s):
                    fq = np.fft.fft(np.array(arr), axis=0) / _SAMPLES
                    high = np.abs(fq[4 : _SAMPLES - 3]).max() / max(
                        np.abs(fq).max(), 1e-300
                    )
                    self.alias = max(self.alias, float(high))
                    tables.append({q: fq[q % _SAMPLES] for q in range(-3, 4)})
                self._coef[j, sign] = tables

    def _eval(self, points: np.ndarray, slot: int) -> np.ndarray:
        p = np.asarray(points, float).reshape(-1, 3)
        if self._rot is not None:
            local = (p - self.center) @ self._rot
            v = self._inner._eval(local, slot)  # noqa: SLF001
            if slot == 2:
                return np.einsum("ia,nab,jb->nij", self._rot, v, self._rot)
            return v @ self._rot.T
        sw = self._sw
        z = p[:, 2]
        dx, dy = p[:, 0] - self.center[0], p[:, 1] - self.center[1]
        rho, alpha = np.hypot(dx, dy), np.arctan2(dy, dx)
        x = sw.kt * rho
        span = 3 if slot == 2 else 2
        qs = range(-span, span + 1)
        g = np.array(
            [
                _MINUS_I_POWERS[(self._m + q) % 4]
                * sp.jv(self._m + q, x)
                * np.exp(1j * (self._m + q) * alpha)
                for q in qs
            ]
        )
        a = self._k * np.exp(1j * self._h * self._kz_in * self.center[2])
        layer = layer_index(self.background, z)
        out = np.zeros((len(p), 3, 3) if slot == 2 else (len(p), 3), complex)
        for j in np.unique(layer):
            on = layer == j
            for sign, ref in ((1, self._z_up[j]), (-1, self._z_down[j])):
                table = self._coef[int(j), sign][slot]
                coef = np.array([table[q] for q in qs])
                acc = np.tensordot(g[:, on], coef, axes=(0, 0))
                phase = a * np.exp(-1j * sign * sw.kz[j] * (z[on] - ref))
                out[on] += phase.reshape((-1,) + (1,) * (acc.ndim - 1)) * acc
        return out

    def electric(self, points: np.ndarray) -> np.ndarray:
        """The electric field at ``points`` (``(n, 3)``, m), V/m."""
        return self._eval(points, 0)

    def magnetic(self, points: np.ndarray) -> np.ndarray:
        """The magnetic field at ``points`` (``(n, 3)``, m), A/m."""
        return self._eval(points, 1)

    def jacobian(self, points: np.ndarray) -> np.ndarray:
        r""":math:`\partial_b E_a` at ``points`` (``(n, 3)``, m): ``(n, 3, 3)``, V/m².

        Indexed ``[point, a, b]``, as `gfem._transfer_matrix.StackWave.jacobian`.
        """
        return self._eval(points, 2)
