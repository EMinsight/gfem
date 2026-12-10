r"""The Purcell factor of a point dipole: its emitted power over its bulk power.

`purcell_factor` divides ``DrivenResult.emitted_power`` by the closed-form
power of the same dipole in the unbounded, lossless material at its
position (`gfem.conventions`, Point dipoles), read from the model at each
frequency. The solve refuses a position where that material is lossy,
anisotropic or a `gfem.MaterialField`, so it is always defined.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants as const

from gfem._checks import require_fixed_frequency
from gfem._materials import PermittivityLaw
from gfem._sources import CURRENTS, DIPOLES, MagneticDipole
from gfem._symmetry import describe, is_split, planes_off

if TYPE_CHECKING:
    from gfem.model import Model
    from gfem.results import DrivenResult

__all__ = ["bulk_power", "purcell_factor"]


def bulk_power(
    dipole: Any, omega: Any, *, eps_r: Any = 1.0, mu_r: float = 1.0
) -> jax.Array:
    r"""The power of ``dipole`` in an unbounded lossless medium, W (W/m if a line).

    :math:`\mu_0\mu_r n\,\omega^4|p|^2/(12\pi c)` for an electric dipole,
    :math:`\mu_0\varepsilon_r n\,\omega^4|m|^2/(12\pi c^3)` for a magnetic
    one, :math:`n = \sqrt{\varepsilon_r\mu_r}`. A line dipole (a 2-coordinate
    position, moment per unit length) has the four powers of
    `gfem.conventions` (Line dipoles on a 2D model).

    Args:
        dipole: A `gfem.ElectricDipole` or `gfem.MagneticDipole`; its moment
            is in C m or A m^2 (C or A m per unit length for a line dipole).
        omega: The angular frequency, rad/s.
        eps_r: The relative permittivity of the medium, dimensionless.
        mu_r: The relative permeability of the medium, dimensionless.

    Returns:
        The radiated power, W (W/m for a line dipole).
    """
    moment = np.asarray(dipole.moment, complex)
    if len(dipole.position) == 2:
        return _line_power(dipole, omega, eps_r, mu_r, moment)
    size = float(np.vdot(moment, moment).real)
    n = jnp.sqrt(eps_r * mu_r)
    c = const.c
    if isinstance(dipole, MagneticDipole):
        return const.mu_0 * eps_r * n * omega**4 * size / (12 * math.pi * c**3)
    return const.mu_0 * mu_r * n * omega**4 * size / (12 * math.pi * c)


def _line_power(
    dipole: Any, omega: Any, eps_r: Any, mu_r: float, moment: np.ndarray
) -> jax.Array:
    r"""The power per unit length of a line dipole in an unbounded medium, W/m.

    :math:`\mu_0\mu_r\omega^3|p'_z|^2/8` and
    :math:`\mu_0\mu_r\omega^3|p'_\parallel|^2/16` (electric),
    :math:`\mu_0\varepsilon_r\omega^3|m'_z|^2/(8c^2)` and
    :math:`\mu_0\varepsilon_r\omega^3|m'_\parallel|^2/(16c^2)` (magnetic): a
    moment along :math:`z` radiates twice the power of an in-plane one.
    """
    along = abs(complex(moment[2])) ** 2
    plane = float(np.vdot(moment[:2], moment[:2]).real)
    weight = along / 8 + plane / 16
    omega3 = omega**3
    if isinstance(dipole, MagneticDipole):
        return const.mu_0 * eps_r * omega3 * weight / const.c**2
    return const.mu_0 * mu_r * omega3 * weight * jnp.ones_like(eps_r)


def purcell_factor(result: DrivenResult, name: str, *, model: Model) -> jax.Array:
    r"""The Purcell factor of a point dipole: :math:`F = P / P_0`, ``(n_freq,)``.

    :math:`P` is the dipole's emitted power (``result.emitted_power``) and
    :math:`P_0` the power of the same dipole in the unbounded material at its
    position, lossless and isotropic there (the solve refuses any other); on a
    2D model a line dipole (:math:`p'`, :math:`m'` per unit length) has the
    powers per unit length of `gfem.conventions` (Line dipoles on a 2D
    model), in W/m, and the same factor:

    .. math::

        P_0^{(p)} = \frac{\mu_0 \mu_r n\, \omega^4 |p|^2}{12 \pi c}, \qquad
        P_0^{(m)} = \frac{\mu_0 \varepsilon_r n\, \omega^4 |m|^2}{12 \pi c^3},

    with :math:`n = \sqrt{\varepsilon_r\mu_r}` read at each frequency (a
    permittivity law's value there). In a non-magnetic medium the partial
    local density of states along the moment is :math:`\rho_0 F`, with
    :math:`\rho_0 = \omega^2 n / (\pi^2 c^3)` (`gfem.conventions`, Point
    dipoles).

    With symmetry planes the emitted power is the full device's (the dipole
    and its images), so the factor is that of a dipole on every plane, the
    same as the full model's; a dipole off a plane stands for several
    emitters whose interference is no single emitter's, and is refused.

    Differentiable through the emitted power: :math:`P_0` is a constant of
    the design (the material at the dipole is a fixed `gfem.Material`).

    Example:
        A dipole 50 nm above a substrate::

            dipole = gfem.ElectricDipole("d", position=r0, moment=(0, 0, 1e-30))
            result = gfem.solve(model, gfem.Driven(f, sources=dipole))
            F = gfem.purcell_factor(result, "d", model=model)

    Args:
        result: The `gfem.DrivenResult` of a solve with the dipole among its
            sources.
        name: The dipole's name.
        model: The model it was solved on: the material at the dipole.

    Returns:
        ``(n_freq,)``, dimensionless.

    Raises:
        NonDifferentiableError: The result's frequencies are computed inside
            `jax.jit`, `jax.vmap` or `jax.grad`; close over the frequency.
        KeyError: ``name`` is not a point dipole of the result (a port, or
            not a source).
        NotImplementedError: The dipole lies in a region whose ``mu_r`` is a
            `gfem.PermeabilityLaw`.
        ValueError: ``name`` is an incident-field source, which has no
            emitted power, or a dipole of a ``Driven(source_fields=False)``
            solve, whose own field was not solved; or, on a model with
            symmetry planes (`gfem.SymmetryPlane`), a dipole that is off one of
            them (the message names the planes), or a model with periodic
            pairs (`gfem.Periodic`): the dipole stands for an array, whose
            per-cell power is the array factor, not a Purcell factor.
    """
    require_fixed_frequency(result.s.frequency, "purcell_factor")
    sources = result.sources
    source = sources.get(name)
    if source is None:
        dipoles = [n for n, s in sources.items() if isinstance(s, DIPOLES)]
        listed = ", ".join(map(repr, dipoles)) or "none"
        raise KeyError(
            f"{name!r} is not a point dipole of the result; its dipoles are {listed}."
        )
    if isinstance(source, CURRENTS):
        # a value error: the source exists, but an extended source has no bulk power
        raise ValueError(  # noqa: TRY004
            f"{name!r} is a {type(source).__name__} column: an extended source has "
            "no bulk power to divide its emitted power by, so it has no Purcell "
            "factor (a point dipole's: gfem.ElectricDipole or gfem.MagneticDipole). "
            "Read its emitted power from DrivenResult.emitted_power."
        )
    if not isinstance(source, DIPOLES):
        # a value error: the source exists, its kind has no emitted power
        raise ValueError(  # noqa: TRY004
            f"{name!r} is a {type(source).__name__} column, which emits no power "
            "of its own: the Purcell factor is a point dipole's (gfem."
            "ElectricDipole or gfem.MagneticDipole)."
        )
    result._refuse_unsolved_source(  # noqa: SLF001
        name, "so it has no emitted power and no Purcell factor", remedy="them"
    )
    if model._periodic:  # noqa: SLF001
        pairs = ", ".join(p.label for p in model._periodic)  # noqa: SLF001
        raise ValueError(
            f"The dipole {name!r} sits on a Bloch cell ({pairs}): it stands for "
            "an array of dipoles, and its emitted power is the array's, per cell. "
            "The density-of-states reading of the Purcell factor is a single "
            "emitter's, so there is no Purcell factor here. The array factor is "
            "emitted_power / gfem.bulk_power(dipole, omega, eps_r=..., mu_r=...); "
            "its average over the Brillouin zone is the single emitter's Purcell "
            "factor."
        )
    # a split plane's sectors add up to the single dipole's power: only the
    # declared walls turn the dipole into an array of images
    off = (
        ()
        if len(source.position) == 2
        else tuple(p for p in planes_off(model, source.position) if not is_split(p))
    )
    if off:
        planes = " and ".join(describe(p, model.mesh) for p in off)
        raise ValueError(
            f"The dipole {name!r} is off {planes}: with the planes it stands "
            "for an array of dipoles (itself and its images), whose emitted "
            "power is no single emitter's, so it has no Purcell factor. Put "
            "the dipole on every plane, or solve the full device "
            "(model.replace(symmetry_planes=()))."
        )
    from gfem._engine.coefficients import refuse_mu_law

    region = _region(model, source)
    material = model.materials[region]
    # the bulk power reads mu at the dipole as one number per solve
    refuse_mu_law(material, "gfem.purcell_factor", region)
    omega = 2 * math.pi * np.asarray(result.frequency)
    eps = material.eps_r
    if isinstance(eps, PermittivityLaw):  # real at the solve's frequencies
        eps_r = jnp.real(jnp.stack([jnp.asarray(eps(f)) for f in result.frequency]))
    else:
        eps_r = jnp.asarray(eps)
    # the solve refused an anisotropic material at the dipole
    mu_r = float(np.asarray(material.mu_r))
    bulk = bulk_power(source, omega, eps_r=eps_r, mu_r=mu_r)
    return result.emitted_power[name] / bulk


def _region(model: Model, source: Any) -> str:
    """The volume region of the element the solve placed ``source`` in."""
    from gfem._engine.probe import Layout, locate

    mesh = model.mesh
    layout = Layout(
        support=tuple(mesh.volumes),
        excluded=tuple(model._domain.excluded),  # noqa: SLF001
        space="h1" if mesh.dim == 2 else "hcurl",
        order=1,
    )
    located = locate(mesh, layout, np.array([source.position], float))
    tag = int(mesh._topology.volume_tags[located.tetrahedra[0]])  # noqa: SLF001
    return mesh._region_names()[tag]  # noqa: SLF001
