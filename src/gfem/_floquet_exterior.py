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

__all__ = [
    "ETA0",
    "ExteriorScalars",
    "ExteriorTangent",
    "dtn_lambda",
    "exterior_jvp",
    "exterior_scalars",
    "reference_impedance",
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
        infinite: Where λ is infinite (TM at gamma = 0).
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
    """``g2`` with a zero imaginary part taken as +0, so the root has Re >= 0, Im >= 0.

    A lossless medium held in a complex array has :math:`-k^2` with imaginary
    part :math:`-0`, which the principal square root would send to the
    decaying side of the cut.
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
        layers: Reserved for exterior layers; refused for now.
        thickness: Reserved for their thicknesses; refused for now.

    Raises:
        NotImplementedError: ``layers`` or ``thickness`` is given.
    """
    if layers is not None or thickness is not None:
        raise NotImplementedError("a layered exterior is not implemented")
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
    g2 = xp.stack([(mu_t / mu_n) * kappa2 - k2, (eps_t / eps_n) * kappa2 - k2], -1)
    if absorbing:
        g2 = _upper_cut(xp, g2)
    zero = g2 == 0
    # the square root of 0 has an infinite derivative: take it off 0
    gamma = xp.where(zero, 0.0 + 0j, xp.sqrt(xp.where(zero, 1.0, g2) + 0j))
    numerator = k0c**2 * eps_t
    lam_te, no = dtn_lambda(xp, gamma[..., 0], numerator, mu_t, "TE")
    lam_tm, inf_tm = dtn_lambda(xp, gamma[..., 1], numerator, mu_t, "TM")
    lam = xp.stack([lam_te, lam_tm], -1)
    infinite = xp.stack([no, inf_tm], -1)
    y, reads = reference_impedance(xp, lam, infinite, k0c[..., None])
    # square roots and quotients on arguments that are never 0 or negative
    y_safe = xp.where(reads, y, 1.0)
    z = 1 / y_safe
    re_y = xp.where(reads, xp.real(y), 1.0)
    area = xp.asarray(area, float)
    row = xp.where(reads, xp.sqrt(area * re_y / 2) / area, 0.0)
    load = xp.where(
        reads, 2 * xp.where(infinite, 0.0, lam) * xp.sqrt(2 * z / area + 0j), 0.0
    )
    return ExteriorScalars(
        gamma=gamma,
        gamma_s=gamma,
        lam_in=lam,
        robin=_robin(xp, k0c[:, 0], k2[:, 0], eps_t[:, 0], mu_t[:, 0], absorbing),
        load=load,
        row=row,
        z_ref=xp.where(reads, z, xp.nan),
        direct=xp.ones(g2.shape) + 0j,
        reads=reads,
        propagating=xp.real(g2) < 0,
        infinite=infinite,
    )


def exterior_jvp(
    primals: tuple[Any, ...], tangents: tuple[Any, ...]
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
    """

    def differentiable(*x: Any) -> ExteriorTangent:
        kappa, k0, eps_t, eps_n, mu_t, mu_n, area = x
        out = exterior_scalars(jnp, kappa, k0, eps_t, eps_n, mu_t, mu_n, area=area)
        return ExteriorTangent(*(getattr(out, f) for f in ExteriorTangent._fields))

    primals = tuple(
        jnp.asarray(p, complex if np.iscomplexobj(p) else float) for p in primals
    )
    tangents = tuple(
        jnp.asarray(np.real(t) if not jnp.iscomplexobj(p) else t, p.dtype)
        for t, p in zip(tangents, primals, strict=True)
    )
    _, out = jax.jvp(differentiable, primals, tangents)
    return ExteriorTangent(*(np.asarray(v) for v in out))
