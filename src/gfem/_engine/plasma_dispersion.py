r"""The free-carrier law of the plasma-dispersion shift, on a drift-diffusion result.

The empirical fits give the index change and the absorption change of silicon
from the free-electron and free-hole densities in :math:`\mathrm{cm^{-3}}`:

.. math::

    \Delta n = -(a_e N_e^{b_e} + a_h N_h^{b_h}), \qquad
    \Delta\alpha = c_e N_e^{d_e} + c_h N_h^{d_h},

:math:`\Delta\alpha` in :math:`\mathrm{cm^{-1}}`. They are fitted to the
carrier density itself over intrinsic silicon, so they act on the absolute
local :math:`n` and :math:`p` of a solve, not on a change between biases. Each
power is evaluated as :math:`\exp(b \ln N)`: with :math:`\ln N` finite the
value and its derivative stay finite and positive however small the density
(a depleted hole density is some ten orders below the doping).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax.numpy as jnp

from gfem._field import Field

__all__ = ["LAWS", "carrier_law", "law_fields"]

#: ``(a_e, b_e, a_h, b_h)`` of the index change and ``(c_e, d_e, c_h, d_h)`` of the
#: absorption change at 1.55 um, densities in 1/cm^3, absorption in 1/cm.
#: Nedeljkovic, Soref and Mashanovich, IEEE Photonics J. 3, 1171 (2011); Soref and
#: Bennett, IEEE J. Quantum Electron. 23, 123 (1987), as written in Lin, Painter and
#: Agrawal, Opt. Express 15, 16604 (2007).
LAWS: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "nedeljkovic": (
        (5.4e-22, 1.011, 1.53e-18, 0.838),
        (8.88e-21, 1.167, 5.84e-20, 1.109),
    ),
    "soref": (
        (8.8e-22, 1.0, 8.5e-18, 0.8),
        (8.5e-18, 1.0, 6.0e-18, 1.0),
    ),
}

#: 1/cm^3 per 1/m^3, and 1/m per 1/cm.
_PER_CM3 = 1e-6
_PER_CM = 100.0


def carrier_law(log_n: Any, log_p: Any, law: str) -> tuple[Any, Any]:
    r"""``(delta_n, delta_alpha)`` of the law at :math:`\ln N_e` and :math:`\ln N_h`.

    The logarithms are those of the densities in 1/cm^3; :math:`\Delta n` is
    dimensionless and :math:`\Delta\alpha` in 1/m (the amplitude loss is half
    of it).
    """
    (a_e, b_e, a_h, b_h), (c_e, d_e, c_h, d_h) = LAWS[law]
    dn = -(a_e * jnp.exp(b_e * log_n) + a_h * jnp.exp(b_h * log_p))
    da = c_e * jnp.exp(d_e * log_n) + c_h * jnp.exp(d_h * log_p)
    return dn, _PER_CM * da


def law_fields(carriers: Any, point: int, law: str) -> tuple[Field, Field]:
    """The law on a bias point's carriers as P1 `Field` objects.

    The law is evaluated at the vertices; vertices without carriers (outside the
    carrier regions) hold zero.
    """
    electrons, holes = carriers.electrons(point), carriers.holes(point)
    n, p = electrons.coefficients, holes.coefficients
    have = (n > 0) & (p > 0)
    # the log of a placeholder 1 where there is no carrier: no inf in the value
    # or the gradient
    log_n = jnp.log(jnp.where(have, n, 1.0) * _PER_CM3)
    log_p = jnp.log(jnp.where(have, p, 1.0) * _PER_CM3)
    dn, da = carrier_law(log_n, log_p, law)
    dn, da = jnp.where(have, dn, 0.0), jnp.where(have, da, 0.0)
    return (
        dataclasses.replace(electrons, coefficients=dn, quantity="dn", unit="1"),
        dataclasses.replace(electrons, coefficients=da, quantity="dalpha", unit="1/m"),
    )


def carrier_support(carriers: Any) -> tuple[str, ...]:
    """The carrier regions' names."""
    return tuple(carriers.electrons(0).support)
