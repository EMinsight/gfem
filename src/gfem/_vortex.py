r"""The Laguerre-Gaussian beam's field: the complex-focus beam times a charge factor.

In the frame of the beam (focus at the origin, axis :math:`\hat z`), in a
homogeneous lossless background of wavenumber :math:`k` and impedance
:math:`\eta`, the Gaussian beam is the Huygens source of the scalar
:math:`\psi = e^{-a}j_0(kR)`, :math:`R^2 = x^2 + y^2 + (z + ib)^2`,
:math:`b = k w_0^2/2`, :math:`a = kb`. Multiplying its angular spectrum
:math:`(1 + \cos\theta)e^{a(\cos\theta - 1)}` by
:math:`\sin^n\theta\,e^{-i\ell\phi}`, :math:`n = |\ell|`, is the operator
:math:`(i/k)^n(\partial_x - i\sigma\partial_y)^n`, :math:`\sigma =
\operatorname{sgn}\ell`, on :math:`\psi`. In closed form, with :math:`v = x -
i\sigma y` and :math:`h_m = (-k^2/2)^m e^{-a} g_m(X)`, :math:`g_m =
j_m(X)/X^m`, :math:`X = k R`,

.. math::

    \varphi_\ell = (2iv/k)^n h_n, \qquad
    E[p, \varphi] = k^2 p\,\varphi + \nabla(p\cdot\nabla\varphi)
        - ik\left[\hat z\,(p\cdot\nabla\varphi) - p\,\partial_z\varphi\right],

    E = i^n C_n\left(a_\mathrm{TM} E[\hat x, \varphi_\ell]
        + a_\mathrm{TE} E[\hat y, \varphi_\ell]\right),
    \qquad \eta H[p, \varphi] = E[\hat z\times p, \varphi],

and :math:`\nabla\times E = -i\omega\mu H`. The field is exact and entire in
:math:`R^2`. The factor :math:`i^n` makes the leading term near the focus
:math:`E_0[(x - i\sigma y)/w_0]^n\hat e` with :math:`E_0 > 0`. With
:math:`\varphi_j = (2i/k)x_j h_1`, the radial and azimuthal beams

.. math::

    E_\mathrm{rad} = iC_1\left(E[\hat x, \varphi_x] + E[\hat y, \varphi_y]\right),
    \qquad
    E_\mathrm{azi} = iC_1\left(E[\hat y, \varphi_x] - E[\hat x, \varphi_y]\right)

are the charge-:math:`\mp1` superpositions of the two circular polarizations.

The power through a plane normal to the axis is :math:`P = \pi k^2 C_n^2
J_n/(4\eta)`, so :math:`C_n = \sqrt{4\eta P/(\pi k^2 J_n)}` carries
:math:`P` = 1 W, with

.. math::

    J_n = \int_{-1}^{1}\operatorname{sgn}(u)(1 + u)^2(1 - u^2)^n e^{2a(u-1)}du
        = T_+ - e^{-c}T_-, \qquad c = 2a,

the two non-negative integrals :math:`T_\pm` computed by composite
Gauss-Legendre quadrature: the closed antiderivative cancels for
:math:`n \ge 1`. Radial and azimuthal beams use :math:`J_1`. The beam is
beam-like only where :math:`\sqrt{2|\ell|} \ll k w_0`.

Evaluation: :math:`e^{-a}g_m` is a function of :math:`X^2` only, the
60-term Taylor series where :math:`|X^2| < \max(1/4, m^2)` and elsewhere the
upward recurrence :math:`g_{m+1} = [(2m+1)g_m - g_{m-1}]/X^2` from the
scaled :math:`e^{\pm iX - a}`, the same code for NumPy and `jax.numpy` (a
double ``where`` keeps the derivative finite on the axis and the ring).
"""

from __future__ import annotations

import math
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.constants as const

from gfem._background import lossless
from gfem._beam import SMALLEST_KW0, _amplitude
from gfem._sources import jones, propagation_basis
from gfem.conventions import INCIDENT_POWER

if TYPE_CHECKING:
    from gfem._background import Background

__all__ = [
    "MAX_CHARGE",
    "SMALLEST_KW0",
    "amplitude",
    "check_background",
    "check_waist",
    "field_and_curl",
    "impedance",
    "jacobian",
    "reference_intensity",
    "values",
]

#: The largest :math:`|\ell|`: the special functions are accurate to about
#: :math:`10^{-13}` up to 22, and degrade beyond.
MAX_CHARGE = 20
#: The series is used below :math:`|X^2| = \max(\text{_FLOOR}, m^2)`.
_FLOOR = 0.25
_TERMS = 60
#: Composite Gauss-Legendre of the power integral: panels by nodes.
_PANELS = 16
_NODES = 20
_NODE_X, _NODE_W = np.polynomial.legendre.leggauss(_NODES)
#: The integrands are below :math:`e^{-40}` of their peak beyond
#: :math:`(n + 80)/c`.
_REACH = 80
_VECTOR = ("radial", "azimuthal")


def _series(order: int) -> np.ndarray:
    r"""Coefficients of :math:`(2m+1)!!\,g_m` in :math:`X^2`, highest power first."""
    c = np.empty(_TERMS)
    c[0] = 1.0
    for i in range(1, _TERMS):
        c[i] = c[i - 1] * (-0.5) / (i * (2 * order + 2 * i + 1))
    return c[::-1].copy()


_COEFFICIENTS = {m: _series(m) for m in range(MAX_CHARGE + 3)}
_ODD_FACTORIAL = {m: float(math.prod(range(1, 2 * m + 2, 2))) for m in _COEFFICIENTS}


def _kind(source: Any) -> str:
    """``"vortex"``, ``"radial"`` or ``"azimuthal"``."""
    return source.polarization if source.polarization in _VECTOR else "vortex"


def _order(source: Any) -> int:
    r"""The index :math:`n` of the power integral: :math:`|\ell|`, or 1."""
    return 1 if _kind(source) in _VECTOR else abs(int(source.charge))


def check_background(source: Any, background: Background) -> Any:
    """The beam's medium: the background's one lossless layer.

    Raises:
        NotImplementedError: A background of several layers or with a
            ground plane, or a lossy one.
    """
    if len(background.layers) > 1 or background.ground is not None:
        raise NotImplementedError(
            f"The LaguerreGaussianBeam {source.name!r} is solved in a homogeneous "
            "background; a vortex beam through a layered background (several "
            "layers or a ground plane) is not solved as a focused beam. Use a "
            "gfem.BesselBeam, or give its field as a gfem.IncidentField."
        )
    material = background.layers[0]
    if not lossless(material):
        raise NotImplementedError(
            f"The LaguerreGaussianBeam {source.name!r} travels in a lossy "
            f"background ({material!r}); its 1 W is a power through planes "
            "across its axis, conserved in a lossless background only. Give the "
            "background without tan_delta or conductivity."
        )
    return material


def _medium(
    source: Any, background: Background, frequency: float
) -> tuple[float, float]:
    """The wavenumber (rad/m) and impedance (ohm) of the beam's medium."""
    material = check_background(source, background)
    eps, mu = float(material.eps_r), float(material.mu_r)
    k = 2 * math.pi * frequency / const.c * math.sqrt(eps * mu)
    return k, const.mu_0 * const.c * math.sqrt(mu / eps)


def impedance(source: Any, background: Background) -> float:
    """The wave impedance of the beam's medium, ohm."""
    return _medium(source, background, 1.0)[1]


def check_waist(source: Any, background: Background, frequency: float) -> None:
    r"""Raise if the beam cannot be evaluated at ``frequency``.

    Raises:
        NotImplementedError: As `check_background`.
        ValueError: :math:`|\ell|` above `MAX_CHARGE`, a radial or azimuthal
            beam with a charge, or :math:`k w_0` below `SMALLEST_KW0`.
    """
    k, _ = _medium(source, background, frequency)
    charge = int(source.charge)
    if abs(charge) > MAX_CHARGE:
        raise ValueError(
            f"The LaguerreGaussianBeam {source.name!r} has charge {charge}; "
            f"|charge| is at most {MAX_CHARGE} (its special functions lose "
            "accuracy beyond). Give the field as a gfem.IncidentField."
        )
    if _kind(source) in _VECTOR and charge:
        raise ValueError(
            f"The {source.polarization!r} LaguerreGaussianBeam {source.name!r} "
            f"has charge {charge}; a radial or azimuthal beam has charge 0."
        )
    kw0 = k * source.waist
    if not kw0 >= SMALLEST_KW0:
        raise ValueError(
            f"The LaguerreGaussianBeam {source.name!r} has k w0 = {kw0:.3g} at "
            f"{frequency:.6g} Hz (waist {source.waist:.6g} m), below "
            f"{SMALLEST_KW0}: its power cannot be normalized to round-off. Give "
            "a waist of at least 0.2 / k, or the field as a gfem.IncidentField."
        )


def _power_integral(n: int, a: float) -> float:
    r""":math:`J_n = T_+ - e^{-c}T_-` by composite Gauss-Legendre, :math:`c = 2a`.

    :math:`T_+ = \int_0^1 v^n(2-v)^{n+2}e^{-cv}dv` and
    :math:`T_- = \int_0^1 (1-s)^{n+2}(1+s)^n e^{-cs}ds`.
    """
    c = 2 * a

    def integral(f: Any, upper: float) -> float:
        edges = np.linspace(0.0, upper, _PANELS + 1)
        lo, hi = edges[:-1, None], edges[1:, None]
        t = lo + (hi - lo) * (_NODE_X + 1) / 2
        return float(np.sum((hi - lo) / 2 * _NODE_W * f(t)))

    forward = integral(
        lambda v: v**n * (2 - v) ** (n + 2) * np.exp(-c * v), min(1.0, (n + _REACH) / c)
    )
    backward = integral(
        lambda s: (1 - s) ** (n + 2) * (1 + s) ** n * np.exp(-c * s),
        min(1.0, _REACH / c),
    )
    return forward - math.exp(-c) * backward


def amplitude(source: Any, background: Background, frequency: float) -> float:
    r""":math:`C_n = \sqrt{4\eta P/(\pi k^2 J_n)}` of the 1 W beam, V/m.

    Raises:
        NotImplementedError: As `check_background`.
        ValueError: As `check_waist`.
    """
    check_waist(source, background, frequency)
    k, eta = _medium(source, background, frequency)
    a = (k * source.waist) ** 2 / 2
    return math.sqrt(
        4 * eta * INCIDENT_POWER / (math.pi * k**2 * _power_integral(_order(source), a))
    )


def reference_intensity(source: Any, background: Background, frequency: float) -> float:
    r"""The focal intensity of the same-waist Gaussian beam, W/m².

    :math:`|E_x(0)|^2/(2\eta)` of the beam of the same waist and 1 W: it
    does not depend on the charge or the polarization.
    """
    check_waist(source, background, frequency)
    k, eta = _medium(source, background, frequency)
    focal = _amplitude(k, eta, source.waist)[1]
    return focal**2 / (2 * eta)


def _scaled(x2: Any, a: float, nmax: int, xp: ModuleType) -> list[Any]:
    r""":math:`e^{-a}g_m(X)` for :math:`m = 0, \dots, m_\max`, entire in :math:`X^2`."""
    away = xp.abs(x2) >= _FLOOR  # the recurrence is needed somewhere
    safe = xp.where(away, x2, 1.0)
    x = xp.sqrt(safe)
    plus, minus = xp.exp(1j * x - a), xp.exp(-1j * x - a)
    sin, cos = (plus - minus) / 2j, (plus + minus) / 2
    previous, current = cos, sin / x
    upward = [current]
    for m in range(nmax):
        previous, current = current, ((2 * m + 1) * current - previous) / safe
        upward.append(current)
    scale = math.exp(-a)
    out = []
    for m in range(nmax + 1):
        small = xp.abs(x2) < max(_FLOOR, m * m)
        near = xp.where(small, x2, 0.0)
        series = (
            scale / _ODD_FACTORIAL[m] * xp.polyval(xp.asarray(_COEFFICIENTS[m]), near)
        )
        out.append(xp.where(small, series, upward[m]))
    return out


def _power(base: Any, exponent: int) -> Any:
    """``base**exponent`` for ``exponent >= 0`` by products: no negative power of 0."""
    out = 1 + 0 * base
    for _ in range(exponent):
        out = out * base
    return out


def _scalar(
    points: Any, medium: tuple[float, float], polynomial: Any, m: int, xp: Any
) -> Any:
    r""":math:`\varphi, \nabla\varphi, \nabla\nabla\varphi` of :math:`P(x, y)h_m`."""
    k, waist = medium
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    b = k * waist**2 / 2
    r = [x, y, z + 1j * b]
    hs = [
        (-(k**2) / 2) ** i * g
        for i, g in enumerate(
            _scaled(k**2 * (x * x + y * y + r[2] ** 2), k * b, m + 2, xp)
        )
    ]
    p, px, py, pxx, pxy, pyy = polynomial
    zero = 0 * x
    d1 = [px, py, zero]
    d2 = [[pxx, pxy, zero], [pxy, pyy, zero], [zero, zero, zero]]
    h0, h1, h2 = hs[m], hs[m + 1], hs[m + 2]
    grad = [d1[i] * h0 + 2 * r[i] * p * h1 for i in range(3)]
    hess = [
        [
            d2[i][j] * h0
            + 2 * (d1[i] * r[j] + d1[j] * r[i]) * h1
            + (2 * p * h1 if i == j else 0)
            + 4 * r[i] * r[j] * p * h2
            for j in range(3)
        ]
        for i in range(3)
    ]
    return p * h0, grad, hess


def _huygens(p: tuple[int, int, int], scalar: Any, k: float, xp: ModuleType) -> Any:
    r""":math:`E[p, \varphi]`, ``p`` a unit vector of the transverse axes."""
    phi, grad, hess = scalar
    along = sum(p[j] * grad[j] for j in range(3) if p[j])
    components = []
    for i in range(3):
        e = sum(p[j] * hess[i][j] for j in range(3) if p[j])
        if p[i]:
            e = e + k**2 * p[i] * phi + 1j * k * p[i] * grad[2]
        if i == 2:
            e = e - 1j * k * along
        components.append(e + 0 * phi)
    return xp.stack(components, axis=1)


def _charge_polynomial(local: Any, k: float, charge: int) -> Any:
    r""":math:`P = (2iv/k)^n` and its :math:`x, y` derivatives to order 2."""
    n, sigma = abs(charge), (1 if charge >= 0 else -1)
    v = local[:, 0] - 1j * sigma * local[:, 1]
    c = (2j / k) ** n
    p = c * _power(v, n)
    pv = c * n * _power(v, n - 1) if n >= 1 else 0 * v
    pvv = c * n * (n - 1) * _power(v, n - 2) if n >= 2 else 0 * v
    dy = -1j * sigma
    return p, pv, dy * pv, pvv, dy * pvv, dy * dy * pvv


_X, _Y = (1, 0, 0), (0, 1, 0)


def _frame_fields(
    local: Any, k: float, source: Any, pair: tuple[complex, complex], xp: ModuleType
) -> Any:
    r"""The beam of Jones pair ``pair`` in its frame, with :math:`C_n = 1`."""
    kind = _kind(source)
    if kind == "vortex":
        n = abs(int(source.charge))
        polynomial = _charge_polynomial(local, k, int(source.charge))
        scalar = _scalar(local, (k, source.waist), polynomial, n, xp)
        a_tm, a_te = pair
        field = 0
        if a_tm:
            field = field + a_tm * _huygens(_X, scalar, k, xp)
        if a_te:
            field = field + a_te * _huygens(_Y, scalar, k, xp)
        return 1j**n * field
    zero = 0 * local[:, 0]
    one = 2j / k + zero
    medium = (k, source.waist)
    sx = _scalar(
        local, medium, ((2j / k) * local[:, 0], one, zero, zero, zero, zero), 1, xp
    )
    sy = _scalar(
        local, medium, ((2j / k) * local[:, 1], zero, one, zero, zero, zero), 1, xp
    )
    if kind == "radial":
        return 1j * (_huygens(_X, sx, k, xp) + _huygens(_Y, sy, k, xp))
    return 1j * (_huygens(_Y, sx, k, xp) - _huygens(_X, sy, k, xp))


def _frame_magnetic(
    local: Any, k: float, source: Any, pair: tuple[complex, complex], xp: ModuleType
) -> Any:
    r""":math:`\eta H` of `_frame_fields`, :math:`C_n = 1`."""
    kind = _kind(source)
    if kind == "vortex":
        a_tm, a_te = pair
        return _frame_fields(local, k, source, (-a_te, a_tm), xp)
    # the radial beam's magnetic field is the azimuthal one, and minus the radial one
    # for the azimuthal beam
    twin = _Twin("azimuthal" if kind == "radial" else "radial", source.waist)
    sign = 1 if kind == "radial" else -1
    return sign * _frame_fields(local, k, twin, pair, xp)


class _Twin:
    """The partner vector beam of the same waist."""

    def __init__(self, polarization: str, waist: float) -> None:
        self.polarization, self.waist, self.charge = polarization, waist, 0


def _frame(source: Any) -> np.ndarray:
    """Columns: the beam frame's x (TM), y (TE) and axis in model coordinates."""
    k_hat, theta_hat, phi_hat = propagation_basis(source.theta, source.phi)
    return np.stack([theta_hat, phi_hat, k_hat], axis=1)


def _pair(source: Any) -> tuple[complex, complex]:
    if _kind(source) != "vortex":
        return 1.0, 0.0
    a_tm, a_te = (complex(a) for a in jones(source.polarization))
    return a_tm, a_te


def field_and_curl(
    source: Any,
    background: Background,
    points: Any,
    frequency: float,
    xp: ModuleType = np,
) -> tuple[Any, Any]:
    r"""The beam's :math:`E` (V/m) and :math:`\nabla\times E` (V/m²) at ``points``.

    The curl in closed form, :math:`\nabla\times E = -i\omega\mu H` with
    :math:`\eta H[p,\varphi] = E[\hat z\times p,\varphi]`. With ``xp`` =
    `jax.numpy` both are differentiable in ``points``.

    Raises:
        NotImplementedError: As `check_background`.
        ValueError: As `check_waist`.
    """
    check_waist(source, background, frequency)
    k, eta = _medium(source, background, frequency)
    c = amplitude(source, background, frequency)
    frame = xp.asarray(_frame(source))
    local = (
        xp.asarray(points).reshape(-1, 3) - xp.asarray(source.focus, float)
    ) @ frame
    pair = _pair(source)
    e = _frame_fields(local, k, source, pair, xp)
    h = _frame_magnetic(local, k, source, pair, xp) / eta
    mu = float(np.real(complex(np.asarray(background.layers[0].mu_r)))) * const.mu_0
    omega = 2 * math.pi * frequency
    return c * e @ frame.T, -1j * omega * mu * c * h @ frame.T


def values(
    source: Any, background: Background, points: Any, frequency: float
) -> np.ndarray:
    """The beam's electric field at ``points`` (``(n, 3)``, m), ``(n, 3)`` V/m.

    Raises:
        NotImplementedError: As `check_background`.
        ValueError: As `check_waist`.
    """
    check_waist(source, background, frequency)
    k, _ = _medium(source, background, frequency)
    frame = _frame(source)
    local = (
        np.asarray(points, float).reshape(-1, 3) - np.array(source.focus, float)
    ) @ frame
    field = _frame_fields(local, k, source, _pair(source), np)
    return amplitude(source, background, frequency) * field @ frame.T


def jacobian(
    source: Any, background: Background, points: Any, frequency: float
) -> np.ndarray:
    r""":math:`\partial_b E_a` of the beam at ``points`` (``(n, 3)``, m): ``(n, 3, 3)``.

    Indexed ``[point, a, b]``, V/m². The derivative of the closed form by
    forward-mode autodiff in the points: exact, with the field's own
    round-off.

    Raises:
        NotImplementedError: As `check_background`.
        ValueError: As `check_waist`.
    """
    import jax
    import jax.numpy as jnp

    points = np.asarray(points, float).reshape(-1, 3)
    if not len(points):
        return np.zeros((0, 3, 3), complex)
    check_waist(source, background, frequency)
    k, _ = _medium(source, background, frequency)
    c = amplitude(source, background, frequency)
    frame = jnp.asarray(_frame(source))
    focus = jnp.asarray(source.focus, float)
    pair = _pair(source)

    def field(p: Any) -> Any:
        return c * _frame_fields((p - focus) @ frame, k, source, pair, jnp) @ frame.T

    x = jnp.asarray(points)
    columns = [
        np.asarray(jax.jvp(field, (x,), (jnp.broadcast_to(jnp.eye(3)[b], x.shape),))[1])
        for b in range(3)
    ]
    return np.stack(columns, axis=2)
