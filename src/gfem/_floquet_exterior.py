r"""The scalars a Floquet face reads from the medium behind it, written once.

Every per-(frequency, order, polarization) number the driven problem takes from
the half-space behind a Floquet face is one output of `exterior_scalars`, a
function of the in-plane wave number :math:`\kappa_t=|\boldsymbol\kappa_o|` of
each order, the vacuum wave number :math:`k_0`, the face medium's values
:math:`(\varepsilon_t,\varepsilon_n,\mu_t,\mu_n)` and the cell area :math:`A`:

.. math::

    \gamma_\mathrm{TE}^2=\frac{\mu_t}{\mu_n}\kappa_t^2-k_0^2\varepsilon_t\mu_t,\quad
    \gamma_\mathrm{TM}^2=\frac{\varepsilon_t}{\varepsilon_n}\kappa_t^2
    -k_0^2\varepsilon_t\mu_t,

.. math::

    \lambda_\mathrm{TE}=\frac{\gamma_\mathrm{TE}}{\mu_t},\quad
    \lambda_\mathrm{TM}=-\frac{k_0^2\varepsilon_t}{\gamma_\mathrm{TM}},\quad
    Y=\frac{\lambda}{i\omega\mu_0},\quad Z=\frac1Y,

.. math::

    e=2\lambda\sqrt{2Z/A},\quad r=\sqrt{A\,\mathrm{Re}\,Y/2}\,/A,

with the principal square root for :math:`\gamma`. :math:`\lambda` is the
order's Dirichlet-to-Neumann value, :math:`e` the load of a port excited with
1 W, :math:`r` the row that reads its amplitude, :math:`Z` the port's
reference impedance. The Robin weight of the face is
:math:`\sqrt{\varepsilon_t/\mu_t}` in a lossless medium and
:math:`\gamma_0/(ik_0\mu_t)` in an absorbing one (complex values).

A *kept* (order, polarization) entry (the ``kept`` mask) replaces the row and
the load by the pseudo-wave of the reciprocal modal amplitude
:math:`b=c\sqrt{AY/2}`, on the principal root wherever :math:`Y\ne0`:

.. math::

    e=\frac{2\lambda}{\sqrt{AY/2}},\quad r=\frac{\sqrt{AY/2}}{A}.

Then :math:`r\,e/(2\lambda)=1/A` and the direct term stays 1, also where the
order is evanescent (:math:`Y` imaginary, no power) or the medium absorbs
(:math:`Y` complex); a join through a uniform spacer is exactly
:math:`e^{-\gamma d}`, and S is reciprocal. Where :math:`Y>0` is real (a
lossless propagating order) the values equal the plain ones to round-off. The
reference impedance is :math:`1/Y` only there, and NaN elsewhere: a pseudo-wave
is not a power wave of any real reference. At exact grazing the entry reads 0.

The function is array-generic: the forward calls it with NumPy, and
`exterior_jvp` differentiates it with ``jax.jvp`` along each real input, so no
derivative is written by hand. Square roots and divisions are taken on safe
arguments where their branch is not the one taken, so no derivative is NaN at
a masked entry (an order exactly at grazing).

The face medium and the half-space medium are the same here, so
:math:`\gamma_s=\gamma` and the direct term :math:`D` is 1. Complex values
(an absorbing medium) take the principal root, so :math:`\mathrm{Re}\,\gamma\ge0`.

Lengths share one unit: :math:`\kappa_t`, :math:`k_0` and :math:`1/\sqrt{A}`
are per that unit, and :math:`Z=i\eta_0k_0/\lambda` does not depend on it.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants as const

from gfem.errors import NonDifferentiableError

__all__ = [
    "ETA0",
    "ExteriorScalars",
    "ExteriorTangent",
    "dtn_lambda",
    "exterior_jvp",
    "exterior_scalars",
    "reference_impedance",
    "reflection",
]

#: The vacuum impedance, ohm, as ``mu_0 c``.
ETA0 = const.mu_0 * const.c


class ExteriorScalars(NamedTuple):
    r"""The scalars of one face over a sweep: ``(n_f, n_o, 2)``, polarization last.

    Attributes:
        gamma: gamma of each order in the face medium, 1/length.
        gamma_s: gamma in the half-space medium (the one a port reports in).
        lam_in: λ seen from the face, 1/length; ``inf+0j`` where infinite.
        robin: ``(n_f,)`` the face's Robin weight (see the module docstring).
        load: The load of a port excited with 1 W; 0 where the row does not read.
        row: The row's factor; 0 where it does not read.
        z_ref: The reference impedance, ohm; NaN where the row does not read.
        direct: The direct term :math:`D`.
        reads: Whether the row reads the order (:math:`\mathrm{Re}\,Y>0`).
        propagating: Whether the order propagates (:math:`\mathrm{Re}\,\gamma^2<0`).
        infinite: Where λ seen from the face is infinite: TM at gamma = 0 of
            a half-space, or the pole of a layered exterior.
        lam_face: λ of the face medium itself (a half-space of it), 1/length.
        propagating_any: Whether the order propagates in any layer of the
            exterior (the face medium, a layer or the half-space medium).
    """

    gamma: Any
    gamma_s: Any
    lam_in: Any
    robin: Any
    load: Any
    row: Any
    z_ref: Any
    direct: Any
    reads: Any
    propagating: Any
    infinite: Any
    lam_face: Any
    propagating_any: Any


class ExteriorTangent(NamedTuple):
    """The derivative of the differentiable outputs of `ExteriorScalars`.

    Same shapes as `ExteriorScalars`; the boolean outputs have no derivative.
    """

    gamma: Any
    gamma_s: Any
    lam_in: Any
    robin: Any
    load: Any
    row: Any
    z_ref: Any
    direct: Any


def dtn_lambda(
    xp: Any, gamma: Any, numerator: Any, mu_t: Any, polarization: str
) -> tuple[Any, Any]:
    r"""λ of an outgoing order, and where it is infinite.

    :math:`\lambda_\mathrm{TE}=\gamma/\mu_t` and
    :math:`\lambda_\mathrm{TM}=-N/\gamma` with :math:`N=k_0^2\varepsilon_t`
    (``numerator``). The TM value is infinite at :math:`\gamma=0`: it holds
    ``inf+0j`` and the flag is set, never ``inf+nanj``.

    Returns:
        ``(lam, infinite)``.
    """
    gamma = xp.asarray(gamma)
    if polarization == "TE":
        lam = gamma / mu_t
        return lam, xp.zeros(lam.shape, bool)
    if polarization != "TM":
        raise ValueError(f"polarization must be 'TE' or 'TM', got {polarization!r}.")
    infinite = gamma == 0
    safe = xp.where(infinite, 1.0, gamma)
    lam = xp.where(infinite, complex(np.inf, 0.0), -numerator / safe)
    return lam, infinite


_EPS = float(np.finfo(float).eps)


def reference_impedance(xp: Any, lam: Any, infinite: Any, k0: Any) -> tuple[Any, Any]:
    r"""The admittance :math:`Y=\lambda/(i\omega\mu_0)` and where a row reads it.

    :math:`\omega\mu_0=k_0\eta_0`. A row reads where :math:`\mathrm{Re}\,Y>0`
    and λ is finite.

    Returns:
        ``(Y, reads)``; ``Y`` is 0 where λ is infinite.
    """
    y = xp.where(infinite, 0.0, lam) / (1j * ETA0 * k0)
    return y, (xp.real(y) > 0) & ~infinite


def _upper_cut(xp: Any, g2: Any) -> Any:
    r"""``g2`` with a zero imaginary part taken as +0, so the root has Re >= 0, Im >= 0.

    A lossless medium held in a complex array has :math:`-k^2` with imaginary
    part :math:`-0`, which the principal square root would send to the
    decaying side of the cut.

    The selected branch drops the tangent of :math:`\mathrm{Im}\,\gamma^2`. Where
    the values are real it is zero (the wave vector and the angle move
    :math:`\mathrm{Im}\,\gamma^2` only through a complex ratio
    :math:`\mu_t/\mu_n` or :math:`\varepsilon_t/\varepsilon_n`); a loss direction
    at zero loss, where it would not be, is refused on the host before the
    function is differentiated; any other exact zero is isolated.
    """
    return xp.where(xp.imag(g2) == 0, xp.real(g2) + 0j, g2)


def _robin(  # noqa: PLR0917
    xp: Any, k0: Any, k2: Any, eps_t: Any, mu_t: Any, absorbing: bool
) -> Any:
    r"""The face's Robin weight, :math:`\lambda_\mathrm{TE}(\kappa=0)/(ik_0)`.

    :math:`\sqrt{\varepsilon_t/\mu_t}` in a lossless medium,
    :math:`\gamma_0/(ik_0\mu_t)` with :math:`\gamma_0=\sqrt{-k^2}` in an
    absorbing one (principal root). The lossless one keeps its own form, so the
    values of a lossless face do not change.
    """
    if not absorbing:
        return xp.sqrt(eps_t / mu_t)
    g2 = _upper_cut(xp, -k2 + 0j)
    return xp.sqrt(g2) / (1j * k0 * mu_t)


def reflection(xp: Any, a: Any, b: Any) -> Any:
    r"""The reflection :math:`(a-b)/(a+b)` where either value may be infinite.

    An infinite :math:`b` gives :math:`-1`, an infinite :math:`a` gives
    :math:`+1` (both infinite: 0, a value no caller reads).
    """
    a_inf, b_inf = xp.isinf(xp.real(a)), xp.isinf(xp.real(b))
    a_s, b_s = xp.where(a_inf, 1.0, a), xp.where(b_inf, 1.0, b)
    den = a_s + b_s
    r = (a_s - b_s) / xp.where(den == 0, 1.0, den)
    return xp.where(a_inf, xp.where(b_inf, 0.0, 1.0), xp.where(b_inf, -1.0, r))


def _layer(  # noqa: PLR0917
    xp: Any, lam: Any, gamma: Any, slab: Any, thickness: Any, far: Any
) -> tuple[Any, Any]:
    r"""λ seen through one layer, and the field's transfer across it.

    A layer of thickness :math:`t`, value :math:`\lambda` and exponent
    :math:`\gamma` in front of a medium that presents :math:`L` at its far
    plane has

    .. math::

        \Gamma=\frac{\lambda-L}{\lambda+L},\quad
        \lambda_\mathrm{in}=\lambda\,\frac{1-\Gamma e^{-2\gamma t}}
        {1+\Gamma e^{-2\gamma t}},\quad
        \frac{E_t}{E_0}=e^{-\gamma t}\,\frac{\lambda+\lambda_\mathrm{in}}
        {\lambda+L},

    with only :math:`e^{-\gamma t}`, :math:`\mathrm{Re}\,\gamma\ge0`: no
    growing exponential, so a thick evanescent layer cannot overflow. At
    :math:`\gamma=0` exactly the layer is a slab of the limit: TM has
    :math:`\lambda_\mathrm{in}=L-k_0^2\varepsilon t` and a transfer of 1, TE
    has :math:`\lambda_\mathrm{in}=L/(1+\mu tL)` and a transfer of
    :math:`\lambda_\mathrm{in}/L`. ``slab`` is :math:`\mu` for TE and
    :math:`k_0^2\varepsilon` for TM (the last axis; entries 0 and 1).

    Returns:
        ``(lam_in, transfer)``; ``lam_in`` is ``inf+0j`` at a pole.
    """
    inf = complex(np.inf, 0.0)
    graze = gamma == 0
    far_inf = xp.isinf(xp.real(far))
    lam_s = xp.where(graze, 1.0, lam)
    far_s = xp.where(far_inf, 1.0, far)
    gam = xp.where(graze, 1.0 + 0j, gamma)
    ge = reflection(xp, lam_s, far) * xp.exp(-2 * gam * thickness)
    den = 1 + ge
    pole = den == 0
    lam_in = lam_s * (1 - ge) / xp.where(pole, 1.0, den)
    transfer = (
        xp.exp(-gam * thickness)
        * (lam_s + lam_in)
        / xp.where(far_inf | (lam_s + far_s == 0), 1.0, lam_s + far_s)
    )
    transfer = xp.where(far_inf | pole, 0.0, transfer)
    lam_in = xp.where(pole, inf, lam_in)
    # the grazing slab: TE has L / (1 + mu t L), TM has L - k0^2 eps t
    is_te = xp.asarray([True, False])
    pinch = 1 + slab * thickness * far_s
    te = far_s / xp.where(pinch == 0, 1.0, pinch)
    open_te = xp.where(
        thickness > 0, 1 / (slab * xp.where(thickness > 0, thickness, 1.0)), inf
    )
    te = xp.where(far_inf, open_te, te)
    tm = xp.where(far_inf, inf, far_s - slab * thickness)
    slab_in = xp.where(is_te, te, tm)
    slab_tf = xp.where(
        is_te & ~far_inf & (far_s != 0), te / xp.where(far_s == 0, 1.0, far_s), 1.0
    )
    return xp.where(graze, slab_in, lam_in), xp.where(graze, slab_tf, transfer)


def _medium(  # noqa: PLR0917
    xp: Any,
    kappa2: Any,
    k0c: Any,
    eps_t: Any,
    eps_n: Any,
    mu_t: Any,
    mu_n: Any,
    absorbing: bool,
) -> tuple[Any, ...]:
    r"""One medium's :math:`\gamma^2`, :math:`\gamma`, :math:`\lambda`, infinite flag.

    The arguments are ``(n_f, 1)`` or ``(n_f, n_o)`` arrays; the results
    ``(n_f, n_o, 2)``, polarization last, and ``slab`` (:math:`\mu_t` and
    :math:`k_0^2\varepsilon_t` on the last axis).
    """
    k2 = k0c**2 * eps_t * mu_t
    g2 = xp.stack([(mu_t / mu_n) * kappa2 - k2, (eps_t / eps_n) * kappa2 - k2], -1)
    if absorbing:
        g2 = _upper_cut(xp, g2)
    zero = g2 == 0
    # the square root of 0 has an infinite derivative: take it off 0
    gamma = xp.where(zero, 0.0 + 0j, xp.sqrt(xp.where(zero, 1.0, g2) + 0j))
    numerator = k0c**2 * eps_t
    lam_te, no = dtn_lambda(xp, gamma[..., 0], numerator, mu_t, "TE")
    lam_tm, inf_tm = dtn_lambda(xp, gamma[..., 1], numerator, mu_t, "TM")
    slab = xp.stack(
        [xp.broadcast_to(mu_t, lam_te.shape), xp.broadcast_to(numerator, lam_te.shape)],
        -1,
    )
    return (
        g2,
        gamma,
        xp.stack([lam_te, lam_tm], -1),
        xp.stack([no, inf_tm], -1),
        slab,
    )


def exterior_scalars(  # noqa: PLR0917
    xp: Any,
    kappa: Any,
    k0: Any,
    eps_t: Any,
    eps_n: Any,
    mu_t: Any,
    mu_n: Any,
    *,
    area: Any,
    layers: Any = None,
    thickness: Any = None,
    kept: Any = None,
) -> ExteriorScalars:
    r"""The exterior scalars of a face (see the module docstring).

    Args:
        xp: ``numpy`` or ``jax.numpy``.
        kappa: ``(n_f, n_o)`` :math:`\kappa_t`, 1/length.
        k0: ``(n_f,)`` the vacuum wave number, 1/length.
        eps_t: The face medium's tangential relative permittivity (a scalar
            or ``(n_f,)``).
        eps_n: Its normal one.
        mu_t: Its tangential relative permeability.
        mu_n: Its normal one.
        area: The cell area, length squared, in the same unit.
        layers: ``(eps, mu)``, each ``(n_f, N)``, the isotropic layers beyond
            the face, outward, the last the half-space medium (complex values
            when absorbing). ``None`` is a half-space of the face medium.
        thickness: ``(N,)`` the lengths, in the unit of ``kappa``, of the rest
            of the face layer and of the layers :math:`1..N-1`; the
            half-space medium has none. Required with ``layers``.
        kept: ``(n_o, 2)`` a static boolean mask of the (order, polarization)
            entries that are kept pseudo-waves (see the module docstring);
            ``None`` or all False is the plain row and load, with the same
            arrays bit for bit. Not combined with ``layers``.

    Raises:
        ValueError: ``layers`` and ``thickness`` do not come together, or
            their lengths differ, or ``kept`` has a True entry with
            ``layers``, or has another shape than ``(n_o, 2)``.
    """
    if (layers is None) != (thickness is None):
        raise ValueError("layers and thickness come together")
    kept = None if kept is None else np.asarray(kept, bool)
    if kept is not None:
        if kept.shape != (np.shape(kappa)[1], 2):
            raise ValueError(
                f"kept has shape {kept.shape}, expected {(np.shape(kappa)[1], 2)}"
            )
        if layers is not None and kept.any():
            raise ValueError("a kept order has no layers beyond its face")
    kappa = xp.asarray(kappa)
    n_f = kappa.shape[0]

    def per_frequency(x: Any) -> Any:
        x = xp.asarray(x)
        x = x if xp.iscomplexobj(x) else x.astype(float)
        return xp.broadcast_to(x, (n_f,))[:, None]

    k0c = per_frequency(k0)
    eps_t, eps_n = per_frequency(eps_t), per_frequency(eps_n)
    mu_t, mu_n = per_frequency(mu_t), per_frequency(mu_n)
    # an absorbing medium has complex values: the real inputs never do
    absorbing = any(xp.iscomplexobj(v) for v in (eps_t, eps_n, mu_t, mu_n))
    k2 = k0c**2 * eps_t * mu_t
    kappa2 = kappa**2
    g2, gamma, lam, infinite, slab = _medium(
        xp, kappa2, k0c, eps_t, eps_n, mu_t, mu_n, absorbing
    )
    area = xp.asarray(area, float)
    robin = _robin(xp, k0c[:, 0], k2[:, 0], eps_t[:, 0], mu_t[:, 0], absorbing)
    if layers is None:
        y, reads = reference_impedance(xp, lam, infinite, k0c[..., None])
        # square roots and quotients on arguments that are never 0 or negative
        y_safe = xp.where(reads, y, 1.0)
        z = 1 / y_safe
        re_y = xp.where(reads, xp.real(y), 1.0)
        row = xp.where(reads, xp.sqrt(area * re_y / 2) / area, 0.0)
        load = xp.where(
            reads, 2 * xp.where(infinite, 0.0, lam) * xp.sqrt(2 * z / area + 0j), 0.0
        )
        z_ref = xp.where(reads, z, xp.nan)
        if kept is not None and kept.any():
            row, load, z_ref, reads = _kept_pseudo_waves(
                xp, kept, (lam, y, infinite, area), (row, load, z_ref, reads)
            )
        return ExteriorScalars(
            gamma=gamma,
            gamma_s=gamma,
            lam_in=lam,
            robin=robin,
            load=load,
            row=row,
            z_ref=z_ref,
            direct=xp.ones(g2.shape) + 0j,
            reads=reads,
            propagating=xp.real(g2) < 0,
            infinite=infinite,
            lam_face=lam,
            propagating_any=xp.real(g2) < 0,
        )
    return _through_stack(
        xp,
        (kappa2, k0c, area),
        (g2, gamma, lam, slab, robin),
        layers,
        thickness,
    )


def _kept_pseudo_waves(
    xp: Any, kept: Any, scalars: Any, plain: Any
) -> tuple[Any, Any, Any, Any]:
    r"""``plain`` with the kept entries replaced by their pseudo-wave values.

    ``scalars`` is ``(lam, y, infinite, area)`` and ``plain`` is
    ``(row, load, z_ref, reads)``. A kept entry reads wherever :math:`Y\ne0`
    and :math:`\lambda` is finite, with the principal root throughout. Every
    square root and quotient is taken on :math:`Y=1` where the entry is not
    read, so no derivative is NaN there.
    """
    lam, y, infinite, area = scalars
    row, load, z_ref, reads = plain
    live = kept & ~infinite & (y != 0)
    y_safe = xp.where(live, y, 1.0)
    root = xp.sqrt(area * y_safe / 2 + 0j)
    row_k = xp.where(live, root / area, 0.0)
    load_k = xp.where(live, 2 * xp.where(infinite, 0.0, lam) / root, 0.0)
    # A real reference impedance exists only where Y is real and positive. Y is
    # real in exact arithmetic wherever lambda is real or imaginary (a lossless
    # medium), but its imaginary part is computed through a complex division
    # and products whose zero parts another platform's complex arithmetic may
    # round to a few ulp of |Y|: a part within 8 eps |Y| (a few operations of
    # one rounding each, doubled for the two parts) is that round-off, and a
    # loss that small moves nothing a reference impedance is used for.
    real = live & (xp.abs(xp.imag(y)) <= 8 * _EPS * xp.abs(y)) & (xp.real(y) > 0)
    z_k = xp.where(real, 1 / y_safe, xp.nan)
    return (
        xp.where(kept, row_k, row),
        xp.where(kept, load_k, load),
        xp.where(kept, z_k, z_ref),
        xp.where(kept, live, reads),
    )


def _through_stack(
    xp: Any, grid: Any, face: Any, layers: Any, thickness: Any
) -> ExteriorScalars:
    r"""The scalars of a face in front of layers (see `exterior_scalars`)."""
    kappa2, k0c, area = grid
    g2, gamma, lam, slab, robin = face
    eps, mu = (xp.asarray(v, complex) for v in layers)
    t = xp.asarray(thickness, float)
    n = eps.shape[1]
    if t.shape != (n,):
        raise ValueError(f"thickness has shape {t.shape}, expected {(n,)}")
    gammas, lams, slabs, props = [gamma], [lam], [slab], [xp.real(g2) < 0]
    for j in range(n):
        gj2, gj, lj, _, sj = _medium(
            xp,
            kappa2,
            k0c,
            eps[:, j, None],
            eps[:, j, None],
            mu[:, j, None],
            mu[:, j, None],
            True,
        )
        gammas.append(gj)
        lams.append(lj)
        slabs.append(sj)
        props.append(xp.real(gj2) < 0)
    # the face's lambda through the stack, and the field's transfer to the last layer
    far, transfer = lams[n], xp.ones(lam.shape, complex)
    for j in range(n - 1, -1, -1):
        far, step = _layer(xp, lams[j], gammas[j], slabs[j], t[j], far)
        transfer = transfer * step
    # the half-space medium looking toward the face: the face layer's rest dropped
    near = lams[0]
    for j in range(1, n):
        near, _ = _layer(xp, lams[j], gammas[j], slabs[j], t[j], near)
    lam_s, gamma_s = lams[n], gammas[n]
    inf_s = xp.isinf(xp.real(lam_s))
    rho = reflection(xp, lam_s, near)
    y, reads = reference_impedance(xp, lam_s, inf_s, k0c[..., None])
    y_safe = xp.where(reads, y, 1.0)
    z = 1 / y_safe
    re_y = xp.where(reads, xp.real(y), 1.0)
    row = xp.where(reads, transfer * xp.sqrt(area * re_y / 2) / area, 0.0)
    load = xp.where(
        reads,
        2 * xp.where(inf_s, 0.0, lam_s) * transfer * xp.sqrt(2 * z / area + 0j),
        0.0,
    )
    # D = T^2 2 lambda_N / (lambda_0 + lambda_in) - rho_s; the first term is 0
    # where lambda_0 is infinite, and no row reads it where lambda_N is
    inf_f = xp.isinf(xp.real(lam))
    inf_in = xp.isinf(xp.real(far))
    den = xp.where(inf_f | inf_in, 1.0, lam + far)
    first = transfer**2 * 2 * xp.where(inf_s, 0.0, lam_s) / xp.where(den == 0, 1.0, den)
    direct = xp.where(inf_f | inf_in | inf_s, 0.0, first) - xp.where(inf_s, 0.0, rho)
    any_prop = props[0]
    for p in props[1:]:
        any_prop = any_prop | p
    return ExteriorScalars(
        gamma=gamma,
        gamma_s=gamma_s,
        lam_in=far,
        robin=robin,
        load=load,
        row=row,
        z_ref=xp.where(reads, z, xp.nan),
        direct=direct,
        reads=reads,
        propagating=props[n],
        infinite=inf_in,
        lam_face=lam,
        propagating_any=any_prop,
    )


def _lossless_loss_direction(
    kappa: Any, k0: Any, values: tuple[Any, ...], moved: tuple[Any, ...]
) -> bool:
    r"""Whether a medium has an imaginary tangent where :math:`\mathrm{Im}\,\gamma^2=0`.

    `exterior_scalars` takes a zero imaginary part of :math:`\gamma^2` as
    :math:`+0` (`_upper_cut`), which drops the tangent of the imaginary part of
    :math:`\gamma^2` there: the jvp along a loss direction of a medium that does
    not lose would be a silent zero, where the true derivative is one-sided at
    best. ``values`` are ``(eps_t, eps_n, mu_t, mu_n)`` of the medium and
    ``moved`` their tangents, in the same order.
    """
    if not any(np.any(np.imag(np.asarray(t)) != 0) for t in moved):
        return False
    eps_t, eps_n, mu_t, mu_n = (np.asarray(v, complex) for v in values)
    k2 = np.asarray(k0, float)[:, None] ** 2 * eps_t * mu_t
    kappa2 = np.asarray(kappa, float) ** 2
    te = (mu_t / mu_n) * kappa2 - k2
    tm = (eps_t / eps_n) * kappa2 - k2
    return bool(np.any(np.imag(te) == 0) or np.any(np.imag(tm) == 0))


def exterior_jvp(  # noqa: PLR0917
    primals: tuple[Any, ...],
    tangents: tuple[Any, ...],
    layers: tuple[Any, Any] | None = None,
    thickness: Any = None,
    layer_tangents: tuple[Any, Any] | None = None,
    thickness_tangent: Any = None,
    kept: Any = None,
) -> ExteriorTangent:
    r"""The derivative of `exterior_scalars` along one direction of its inputs.

    ``jax.jvp`` on ``jax.numpy`` in double precision: the exact derivative of
    the function the forward evaluates, along a direction in all of its inputs
    at once. The wave numbers and the area are real. The medium's values are
    real in a lossless medium and complex in an absorbing one; their direction
    is then complex too (:math:`1` along the real part, :math:`i` along the
    imaginary part), the function being real-differentiable but not
    holomorphic in them (:math:`\sqrt{\mathrm{Re}\,Y}`).

    Args:
        primals: ``(kappa, k0, eps_t, eps_n, mu_t, mu_n, area)`` as the
            arguments of `exterior_scalars`; ``eps_t`` to ``mu_n`` may be
            scalars.
        tangents: The direction, with the shape and the dtype of each primal
            (a real dtype drops an imaginary part).
        layers: ``(eps, mu)`` of the layers beyond the face, as in
            `exterior_scalars`; ``None`` is a half-space of the face medium.
        thickness: The lengths of the layers, with ``layers``.
        layer_tangents: The direction in ``layers`` (complex, same shapes).
            Default zero.
        thickness_tangent: The direction in ``thickness``, a real length per
            layer. Default zero.
        kept: ``(n_o, 2)`` the static mask of kept entries
            (`exterior_scalars`); their pseudo-wave rows are analytic where
            :math:`Y\ne0`, so the direction goes through them unchanged.

    Raises:
        NonDifferentiableError: A direction along the imaginary part of the
            value of a medium (the face's or a layer's) whose
            :math:`\gamma^2` is real: the tangent of the loss is dropped by the
            principal root's cut and the derivative is not defined at zero
            loss. Give the medium a loss, or move it along the real axis only.
    """
    stacked = layers is not None
    if stacked != (thickness is not None):
        raise ValueError("layers and thickness come together")

    def differentiable(*x: Any) -> ExteriorTangent:
        kappa, k0, eps_t, eps_n, mu_t, mu_n, area = x[:7]
        extra = {}
        if stacked:
            extra = {"layers": (x[7], x[8]), "thickness": x[9]}
        out = exterior_scalars(
            jnp, kappa, k0, eps_t, eps_n, mu_t, mu_n, area=area, kept=kept, **extra
        )
        return ExteriorTangent(*(getattr(out, f) for f in ExteriorTangent._fields))

    plain = tuple(primals)
    moved = tuple(tangents)
    if stacked:
        assert layers is not None  # noqa: S101
        zero = tuple(np.zeros(np.shape(v), complex) for v in layers)
        d_layers = zero if layer_tangents is None else tuple(layer_tangents)
        d_thick = (
            np.zeros(np.shape(thickness))
            if thickness_tangent is None
            else thickness_tangent
        )
        n_f = np.shape(plain[0])[0]
        for j in range(np.shape(layers[0])[1]):
            values = tuple(
                np.broadcast_to(np.asarray(v, complex)[:, j], (n_f,))[:, None]
                for v in (layers[0], layers[0], layers[1], layers[1])
            )
            along = tuple(
                np.broadcast_to(np.asarray(d, complex)[:, j], (n_f,))[:, None]
                for d in (d_layers[0], d_layers[0], d_layers[1], d_layers[1])
            )
            if _lossless_loss_direction(plain[0], plain[1], values, along):
                raise NonDifferentiableError(_LOSSLESS_LAYER.format(layer=j + 1))
        layers = tuple(np.asarray(v, complex) for v in layers)
        plain = (*plain, *layers, thickness)
        moved = (*moved, *d_layers, d_thick)
    if any(np.iscomplexobj(p) for p in plain[2:6]) and _lossless_loss_direction(
        plain[0], plain[1], tuple(plain[2:6]), tuple(moved[2:6])
    ):
        raise NonDifferentiableError(_LOSSLESS_LAYER.format(layer=0))
    primals = tuple(
        jnp.asarray(p, complex if np.iscomplexobj(p) else float) for p in plain
    )
    tangents = tuple(
        jnp.asarray(np.real(t) if not jnp.iscomplexobj(p) else t, p.dtype)
        for t, p in zip(moved, primals, strict=True)
    )
    _, out = jax.jvp(differentiable, primals, tangents)
    return ExteriorTangent(*(np.asarray(v) for v in out))


_LOSSLESS_LAYER = (
    "the exterior has no derivative along the loss of a medium that does not "
    "lose (layer {layer}, 0 being the face's medium): at zero loss gamma^2 is "
    "real, on the edge of the principal root's cut, and its derivative with "
    "the loss is one-sided at best. Give the medium a loss, or differentiate "
    "its real part only"
)
