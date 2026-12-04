r"""Incident fields with parameters, written with `jax.numpy`.

Module-level functions, so that they pickle for frequency workers (a worker
imports this module). The parameters are the leaves `jax.grad` differentiates;
the settings that stay fixed (a waist, a focus, a phase) are bound with
`functools.partial` as keywords.

- `plane_wave`: a TE plane wave of polar angle ``theta`` (the azimuth fixed at
  `PHI`) and amplitude ``amplitude``, the closed form of
  `gfem.PlaneWave` ``(theta, PHI, "TE")`` times the amplitude;
- `fiber`: the z-invariant TE Gaussian beam of `free_space_cases.Fiber` in the
  oxide of the slab grating, its ``angle`` a parameter, with 1 W through the
  slab.
"""

from __future__ import annotations

import math

import free_space_cases as fsc
import jax.numpy as jnp
import scipy.constants as const

#: The azimuth of the plane wave, rad.
PHI = 0.3


def plane_wave(points, frequency, parameters):
    """The TE plane wave of ``parameters["theta"]`` and ``["amplitude"]``, V/m."""
    k = 2 * math.pi * frequency / const.c
    theta = parameters["theta"]
    khat = jnp.stack(
        [
            jnp.sin(theta) * math.cos(PHI),
            jnp.sin(theta) * math.sin(PHI),
            jnp.cos(theta),
        ]
    )
    e = jnp.array([-math.sin(PHI), math.cos(PHI), 0.0])
    phase = jnp.exp(-1j * k * (jnp.asarray(points) @ khat))
    return parameters["amplitude"] * phase[:, None] * e


def fiber(points, frequency, parameters, *, waist, focus, thickness, samples=201):
    r"""The TE fiber of `free_space_cases.Fiber` at ``parameters["angle"]``, V/m.

    :math:`E_z = \int A(k_x)\,e^{-i(k_x(x - x_0) - k_y(y - y_0))}\,dk_x` over
    the propagating spectrum of the oxide, scaled to 1 W through ``thickness``.
    """
    omega = 2 * math.pi * frequency
    k = omega / const.c * fsc.N_OX
    kx = jnp.linspace(-k, k, samples)[1:-1]
    ky = jnp.sqrt(k**2 - kx**2)
    a = jnp.exp(
        -((jnp.arcsin(kx / k) - parameters["angle"]) ** 2) * (k * waist) ** 2 / 4
    )
    dk = kx[1] - kx[0]
    per_length = math.pi * jnp.sum(jnp.abs(a) ** 2 * ky) * dk / (omega * const.mu_0)
    a = a * dk / jnp.sqrt(per_length * thickness)
    points = jnp.asarray(points)
    parts = []
    for start in range(0, len(points), 4096):
        p = points[start : start + 4096]
        x = p[:, :1] - focus[0]
        y = p[:, 1:2] - focus[1]
        parts.append(jnp.exp(-1j * (kx * x - ky * y)) @ a)
    ez = jnp.concatenate(parts)
    return jnp.stack([0 * ez, 0 * ez, ez], axis=1)
