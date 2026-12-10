r"""The Gaussian beam on a 2D model: the 2D Huygens complex-focus beam, 1 W/m.

A 2D model is uniform along :math:`z`, so a `gfem.GaussianBeam` on it is the
beam of the plane: the same weight :math:`(1 + \cos\alpha)\,e^{a(\cos\alpha -
1)}` as in 3D, over the propagating plane waves of the plane only. In the
frame of the beam (focus at the origin, axis :math:`\hat s`, transverse
:math:`\hat t`, :math:`\hat s \times \hat t = \hat z`), in a homogeneous
lossless background of wavenumber :math:`k` and impedance :math:`\eta`,

.. math::

    u = \frac{1}{2\pi}\int_{-\pi}^{\pi}(1 + \cos\alpha)\,e^{a(\cos\alpha - 1)}
        e^{-ik(t\sin\alpha + s\cos\alpha)}\,d\alpha = g_0 - ik\zeta\,g_1,

with :math:`b = k w_0^2/2` the Rayleigh range, :math:`a = kb`,
:math:`\zeta = s + ib`, :math:`X^2 = k^2(t^2 + \zeta^2)` and
:math:`g_n = e^{-a}J_n(X)/X^n`, entire in :math:`X^2`. The gradient is

.. math::

    \partial_t u = -k^2 t\,g_1 + ik^3\zeta t\,g_2, \qquad
    \partial_s u = -(k^2\zeta + ik)\,g_1 + ik^3\zeta^2 g_2,

by :math:`\partial g_n/\partial(X^2) = -g_{n+1}/2`. :math:`u` is a regular
solution of Helmholtz's equation (no branch cut, unlike the outgoing
complex-source Hankel beam), and its paraxial limit is the 2D Gaussian of
waist :math:`w_0`.

The out-of-plane scalar is :math:`E_z = -a_\mathrm{TM}\,C\,u` (TM, the 3D
:math:`\hat\theta` is :math:`-\hat z` at :math:`\theta = \pi/2`) or
:math:`\eta H_z = a_\mathrm{TE}\,C\,u` (TE); the in-plane field follows from
Maxwell's equations. Plane waves of equal :math:`k_t` travelling forward and
backward carry no cross flux through a line :math:`s = \text{const}`, so the
power per length is

.. math::

    P' = \frac{C^2 K}{4\pi\eta k}, \qquad K = T - 2B, \qquad
    T = 2\pi\left[\tfrac32 i_0 e(c) + 2 i_1 e(c) + \tfrac12 i_2 e(c)\right],

.. math::

    B = e^{-c}\int_{-\pi/2}^{\pi/2}(1 - \cos\beta)^2 e^{-c\cos\beta}\,d\beta,
    \qquad c = (k w_0)^2,

with :math:`i_n e(x) = e^{-x}I_n(x)`. :math:`B < \pi e^{-c}` is the share of
the backward half-plane; it is computed by a 64-point Gauss-Legendre rule for
:math:`c \le 40` and dropped above, where :math:`B/K < 10^{-17}`. Nothing
cancels in :math:`K` (:math:`K(0) = 8`, :math:`B/K \le 0.09`), so the
normalization is exact to round-off at any :math:`k w_0 > 0`. :math:`C` for
1 W/m and the focal field are

.. math::

    C = \sqrt{4\pi\eta k P'/K}, \qquad E_0 = C\left[i_0 e(a) + i_1 e(a)\right].

The closed form of :math:`u` errs by about :math:`10^{-16}(k w_0)^2/2`
relative, from the Bessel function of a complex argument of modulus about
:math:`a`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import i0e, i1e, ive, jve

from gfem import _beam
from gfem._sources import jones
from gfem.conventions import INCIDENT_POWER

if TYPE_CHECKING:
    from gfem._background import Background
    from gfem._sources import GaussianBeam

__all__ = [
    "amplitude",
    "check_plane",
    "fields",
    "focal_field",
    "impedance",
    "power_integral",
    "profile",
    "scalar",
]

#: Below this :math:`|X^2|` the :math:`g_n` are their Taylor series in
#: :math:`X^2`: the closed form is :math:`0/0` at :math:`X = 0`.
_SERIES = 0.25
#: Terms of the series: the term ratio is :math:`|X^2|/4 < 1/16`, so the
#: tenth term is below :math:`16^{-10}/(10!\,10!) \approx 10^{-27}`.
_TERMS = 10
#: Nodes of the Gauss-Legendre rule of :math:`B`, and the :math:`c` above
#: which :math:`B` is dropped (:math:`B/K < 10^{-17}` from there on).
_NODES = 64
_BACKWARD = 40.0
_RULE = np.polynomial.legendre.leggauss(_NODES)


def _scaled(n: int, x2: np.ndarray, a: float) -> np.ndarray:
    r""":math:`e^{-a}J_n(X)/X^n` at the complex ``x2`` :math:`= X^2`."""
    small = np.abs(x2) < _SERIES
    x = np.sqrt(np.where(small, 1.0, x2).astype(complex))
    # jve = J e^{-|Im X|}, and |Im X| <= a, so the exponent is at most 0
    closed = jve(n, x) * np.exp(np.abs(x.imag) - a) / x**n
    series = sum(
        (-1.0) ** m
        * (x2 / 4) ** m
        / (math.factorial(m) * math.factorial(m + n) * 2.0**n)
        for m in range(_TERMS)
    ) * math.exp(-a)
    return np.where(small, series, closed)


def profile(
    t: Any, s: Any, k: float, waist: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r""":math:`u`, :math:`\partial_t u` and :math:`\partial_s u` in the beam frame.

    ``t`` and ``s`` are the transverse and axial coordinates, m (arrays of
    one shape); :math:`u(0) > 0` is real. The gradient is in 1/m.
    """
    t, s = np.broadcast_arrays(np.asarray(t, float), np.asarray(s, float))
    b = k * waist**2 / 2
    a = k * b
    zeta = s + 1j * b
    x2 = k**2 * (t * t + zeta * zeta)
    g0, g1, g2 = (_scaled(n, x2, a) for n in range(3))
    u = g0 - 1j * k * zeta * g1
    du_dt = -(k**2) * t * g1 + 1j * k**3 * zeta * t * g2
    du_ds = -(k**2 * zeta + 1j * k) * g1 + 1j * k**3 * zeta**2 * g2
    return u, du_dt, du_ds


def power_integral(c: float) -> float:
    r""":math:`K = T - 2B` for :math:`c = (k w_0)^2`."""
    t = 2 * math.pi * (1.5 * i0e(c) + 2 * i1e(c) + 0.5 * ive(2, c))
    if c > _BACKWARD:
        return float(t)
    nodes, weights = _RULE
    beta = nodes * math.pi / 2
    back = (
        math.pi
        / 2
        * np.sum(weights * (1 - np.cos(beta)) ** 2 * np.exp(-c * (1 + np.cos(beta))))
    )
    return float(t - 2 * back)


def amplitude(k: float, eta: float, waist: float) -> tuple[float, float]:
    """:math:`C` for 1 W/m and the focal field :math:`E_0`, V/m."""
    c = (k * waist) ** 2
    a = c / 2
    scale = math.sqrt(4 * math.pi * eta * k * INCIDENT_POWER / power_integral(c))
    return scale, scale * float(i0e(a) + i1e(a))


def impedance(source: GaussianBeam, background: Background) -> float:
    """The wave impedance of the beam's medium, ohm."""
    return _beam.impedance(source, background)


def focal_field(
    source: GaussianBeam, background: Background, frequency: float
) -> float:
    """The peak out-of-plane field at the focus, V/m: :math:`E_0`.

    Raises:
        NotImplementedError: As `check_plane`.
        ValueError: As `check_plane`.
    """
    check_plane(source)
    k, eta = _beam._medium(source, background, frequency)  # noqa: SLF001
    return amplitude(k, eta, source.waist)[1]


def check_plane(source: GaussianBeam) -> None:
    r"""Raise unless the beam's axis and focus are in the model's plane.

    Raises:
        NotImplementedError: :math:`\theta \ne \pi/2`.
        ValueError: The focus has :math:`z \ne 0`.
    """
    if not math.isclose(source.theta, math.pi / 2, rel_tol=0, abs_tol=1e-12):
        raise NotImplementedError(
            f"The GaussianBeam {source.name!r} has theta={source.theta:g}: a 2D "
            "model's fields travel in its plane, so theta must be pi/2, with "
            "phi the in-plane direction. Conical incidence couples Ez and Hz "
            "and is not available on a 2D model; solve a 3D model."
        )
    if source.focus[2] != 0:
        raise ValueError(
            f"The GaussianBeam {source.name!r} has its focus at z = "
            f"{source.focus[2]:g} m: a 2D model is invariant along z, so the "
            "focus must have z = 0."
        )


def _beam_frame(
    source: GaussianBeam, background: Background, points: np.ndarray, frequency: float
) -> tuple[Any, ...]:
    r""":math:`k`, :math:`\eta`, :math:`C`, the Jones pair, :math:`u` and its gradient.

    The gradient is ``(n, 2)`` in model coordinates; ``points`` is ``(n, 2)``.
    """
    k, eta = _beam._medium(source, background, frequency)  # noqa: SLF001
    scale, _ = amplitude(k, eta, source.waist)
    phi = source.phi
    k_hat = np.array([math.cos(phi), math.sin(phi)])
    t_hat = np.array([-math.sin(phi), math.cos(phi)])
    rel = np.asarray(points, float).reshape(-1, 2) - np.asarray(source.focus[:2])
    u, du_dt, du_ds = profile(rel @ t_hat, rel @ k_hat, k, source.waist)
    grad = du_ds[:, None] * k_hat + du_dt[:, None] * t_hat
    a_tm, a_te = (complex(a) for a in jones(source.polarization))
    return k, eta, scale, (a_tm, a_te), u, grad


def scalar(
    source: GaussianBeam,
    background: Background,
    points: np.ndarray,
    frequency: float,
    component: str,
) -> np.ndarray:
    r"""The scalar a 2D solve reads at ``(n, 2)`` points, :math:`E_z` or :math:`H_z`.

    Raises:
        NotImplementedError: As `check_plane` and `gfem._beam.check_background`.
        ValueError: ``component`` is the one the beam's polarization does
            not carry.
    """
    check_plane(source)
    _, eta, scale, (a_tm, a_te), u, _ = _beam_frame(
        source, background, points, frequency
    )
    if component == "Ez":
        if a_te != 0:
            raise ValueError(
                f"The GaussianBeam {source.name!r} is TE: it has no E_z to solve."
            )
        return -a_tm * scale * u
    if a_tm != 0:
        raise ValueError(
            f"The GaussianBeam {source.name!r} is TM: it has no H_z to solve."
        )
    return a_te * scale * u / eta


def fields(
    source: GaussianBeam, background: Background, points: np.ndarray, frequency: float
) -> tuple[np.ndarray, np.ndarray]:
    r"""The beam's :math:`E` (V/m) and :math:`H` (A/m) at ``(n, 2)`` points: ``(n, 3)``.

    The in-plane field from the gradient of the scalar, by Maxwell's
    equations under :math:`e^{+i\omega t}`: :math:`H = -\nabla\times E/(i\omega\mu)`
    of a TM beam, :math:`E = \nabla\times H/(i\omega\varepsilon)` of a TE
    one, with :math:`\omega\mu = k\eta` and :math:`\omega\varepsilon = k/\eta`.

    Raises:
        NotImplementedError: As `check_plane` and `gfem._beam.check_background`.
    """
    check_plane(source)
    k, eta, scale, (a_tm, a_te), u, grad = _beam_frame(
        source, background, points, frequency
    )
    n = len(u)
    e, h = np.zeros((n, 3), complex), np.zeros((n, 3), complex)
    # the curl of w z-hat is (d_y w, -d_x w, 0)
    swirl = np.stack([grad[:, 1], -grad[:, 0]], axis=1)
    if a_te == 0:
        e[:, 2] = -a_tm * scale * u
        h[:, :2] = a_tm * scale / (1j * k * eta) * swirl
    else:
        h[:, 2] = a_te * scale * u / eta
        e[:, :2] = a_te * scale / (1j * k) * swirl
    return e, h
