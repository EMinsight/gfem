r"""Carriers in optics: the plasma-dispersion shift of a wave port's mode.

The free electrons and holes of a `gfem.DriftDiffusionResult` change the
refractive index and absorb light. The empirical fit of silicon at 1.55 um
(``law="nedeljkovic"``, or ``law="soref"``) gives the index change
:math:`\Delta n` and the absorption change :math:`\Delta\alpha` (power, 1/m)
from the local absolute densities :math:`n` and :math:`p`, which make the
complex index

.. math::

    \tilde n = n_0 + \Delta n - i\,\frac{\Delta\alpha}{2 k_0},

with :math:`n_0 = \sqrt{\varepsilon_r}` of the optical material and
:math:`k_0 = 2\pi f/c`. Two ways read it:

- `plasma_dispersion_shift`: the change of a wave port mode's effective index to
  first order in :math:`\tilde n - n_0`, from one mode solve of the carrier-free
  model:

  .. math::

      \delta\tilde n_\mathrm{eff} = \frac{c \varepsilon_0}{4} \sum_e 2 n_{0,e}
          \Delta\tilde n_e \int_e |E_0|^2 \, dA

  over the triangles of the port's section, :math:`E_0` the mode at 1 W and
  :math:`\Delta\tilde n_e` the mean over the tetrahedron behind each triangle.
  A lossy section (a metal contact or a lossy cladding beside the carriers)
  takes the unconjugated reciprocity weights instead, complex: the carrier-free
  ``n_eff`` is complex, and the outputs are the real part of the complex shift
  and :math:`-k_0` times its imaginary part.
- `gfem.Model.with_carriers`: the model with :math:`\varepsilon_r = \tilde n^2`
  per element, for any optical solve (a `gfem.PortMode` re-solve checks the
  first order).

The optical regions that share a name with a carrier region carry the
carriers. The optical model may be another mesh than the drift-diffusion
one (a coarser one, in the same coordinates): each element's mean is then the
degree-4 quadrature mean of the vertex law at points located in the
drift-diffusion mesh.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants

from gfem._engine.plasma_dispersion import LAWS, carrier_support, law_fields
from gfem._materials import Material, MaterialField, PermittivityLaw
from gfem._optical_shift import (
    _check_model,
    _complex_principal,
    _coupling_lossy,
    _frequency,
    _index,
    _mode_weights,
    _region_rows,
    _request,
    _section,
    _section_lossy,
    _wave_port,
)
from gfem._pytree import register_fields
from gfem._symmetry import refuse_planes
from gfem.thermo_optic import _element_rise

if TYPE_CHECKING:
    from gfem.model import Model
    from gfem.results import DriftDiffusionResult, PortModeResult

__all__ = ["PlasmaDispersionShift", "plasma_dispersion_shift"]

#: The wavelengths (m) the 1.55 um fits are accepted at.
_WINDOW = (1.50e-6, 1.60e-6)
#: The degree of the cross-mesh element quadrature.
_DEGREE = 4


@dataclasses.dataclass(frozen=True, eq=False)
class PlasmaDispersionShift:
    r"""The first-order plasma-dispersion shift of a wave port's mode.

    The mode is solved once on the carrier-free optical model. The shift is
    relative to the carrier-free section, so it holds the loss and index of the
    doping at equilibrium as well as of a bias.

    Attributes:
        port: The wave port's name.
        mode: Which mode (1 = the most propagating).
        frequency: The frequency, Hz.
        n_eff: The carrier-free effective index, differentiable with the
            mode: real on a lossless section, complex on a lossy one (a region
            with a complex ``eps_r``, a ``tan_delta`` or ``conductivity``;
            :math:`e^{+i\omega t}`, a negative imaginary part is loss).
        delta_n_eff: The change of the effective index at each bias point,
            ``(n_points,)``: :math:`\mathrm{Re}\sum_e w_e \Delta\tilde n_e`
            (real on a lossy section too).
        phase_per_length: ``k0 delta_n_eff`` at each bias point, rad/m: the
            extra phase delay per unit length of guide, negative for a
            reduction of the index.
        attenuation: The change of the amplitude attenuation at each bias
            point, 1/m: :math:`\mathrm{Re}\,\delta\gamma`
            (:math:`= -k_0\,\mathrm{Im}\sum_e w_e \Delta\tilde n_e`), the sign of
            `gfem.PortModeResult.gamma`, positive for loss. The power loss in
            dB/m is ``20 log10(e) * attenuation``.
    """

    port: str
    mode: int
    frequency: float
    n_eff: jax.Array
    delta_n_eff: jax.Array
    phase_per_length: jax.Array
    attenuation: jax.Array

    def __repr__(self) -> str:
        try:
            n = np.asarray(self.n_eff).item()
            count = int(np.shape(self.delta_n_eff)[0])
        except (TypeError, ValueError, jax.errors.TracerArrayConversionError):
            return f"PlasmaDispersionShift(port {self.port!r}, mode {self.mode})"
        n_text = f"{n:.6f}" if np.isrealobj(n) else f"{n.real:.6f}{n.imag:+.3g}j"
        return (
            f"PlasmaDispersionShift(port {self.port!r}, mode {self.mode}, "
            f"{self.frequency:.6g} Hz, n_eff {n_text}, {count} bias points)"
        )


register_fields(
    PlasmaDispersionShift,
    ("n_eff", "delta_n_eff", "phase_per_length", "attenuation"),
)


def _check_law(law: str, frequency: float, owner: str) -> None:
    if law not in LAWS:
        raise ValueError(f"{owner}: law must be one of {sorted(LAWS)}, got {law!r}.")
    wavelength = scipy.constants.c / frequency
    if not _WINDOW[0] <= wavelength <= _WINDOW[1]:
        raise ValueError(
            f"{owner}: the {law!r} fit is for 1.55 um and is accepted from 1.50 to "
            f"1.60 um; the wavelength is {wavelength * 1e6:.4g} um. It is not "
            "interpolated or rescaled to another wavelength."
        )


def _carrier_regions(
    model: Model, carriers: DriftDiffusionResult, owner: str
) -> tuple[str, ...]:
    """The optical regions that carry carriers: the carrier regions' names."""
    if not hasattr(carriers, "electrons"):
        raise TypeError(
            f"{owner}: carriers must be a gfem.DriftDiffusionResult, got "
            f"{type(carriers).__name__}."
        )
    names = carrier_support(carriers)
    shared = tuple(r for r in names if r in model.materials)
    if not shared:
        raise ValueError(
            f"{owner}: no region of the optical model shares a name with a "
            f"carrier region (the carrier regions are {list(names)}, the model's "
            f"materials are {list(model.materials)}): name the optical regions "
            "as the electrical model's."
        )
    return shared


def _refuse(material: Material | MaterialField, region: str, owner: str):
    """Refuse a blended or anisotropic carrier region."""
    if isinstance(material, MaterialField) and material.blend_ends is not None:
        raise NotImplementedError(
            f"{owner}: carrier region {region!r} is a density blend with a "
            "permittivity-law end (MaterialField.interpolate), which has no "
            "permittivity of its own to perturb. Give the carrier elements a "
            "region of their own with a constant gfem.Material."
        )
    anisotropic = (
        not material.isotropic
        if isinstance(material, Material)
        else material.axes is not None
    )
    if anisotropic:
        raise NotImplementedError(
            f"{owner}: carrier region {region!r} is anisotropic: eps_r = "
            "(n0 + dn - i dalpha/2k0)^2 needs one isotropic eps_r."
        )


def _means(
    carriers: DriftDiffusionResult,
    point: int,
    law: str,
    model: Model,
    tets: np.ndarray,
    *,
    owner: str,
) -> tuple[jax.Array, jax.Array]:
    """The element means ``(delta_n, delta_alpha)`` of the law over ``tets``."""
    dn, da = law_fields(carriers, point, law)
    return (
        _element_rise(dn, model.mesh, tets, owner, _DEGREE),
        _element_rise(da, model.mesh, tets, owner, _DEGREE),
    )


def plasma_dispersion_shift(
    model: Model,
    carriers: DriftDiffusionResult,
    *,
    port: str | None = None,
    frequency: float | None = None,
    mode: int | PortModeResult | None = None,
    law: Literal["nedeljkovic", "soref"] = "nedeljkovic",
) -> PlasmaDispersionShift:
    r"""The first-order plasma-dispersion shift of a wave port's mode.

    Solves the port's mode on ``model`` (a `gfem.PortMode` at one frequency)
    and gives the change of its effective index and the attenuation caused by
    the carriers of every bias point of ``carriers``, to first order:

    .. math::

        \delta n_\mathrm{eff} = \sum_e w_e \Delta n_e, \qquad
        \delta\alpha_\mathrm{amp} = \sum_e w_e \frac{\Delta\alpha_e}{2}, \qquad
        w_e = \frac{c \varepsilon_0}{4}\, 2 n_{0,e} \int_e |E_0|^2 \, dA

    :math:`E_0` is the mode at 1 W, :math:`e` runs over the triangles of the
    port's section, :math:`n_{0,e}` is the index of the material of the
    tetrahedron behind it, and :math:`\Delta n_e`, :math:`\Delta\alpha_e` are
    the law of ``law`` averaged over that tetrahedron (:math:`\Delta\alpha` is
    the power absorption change). The law acts on the absolute local electron
    and hole densities, :math:`\Delta n = -(a_e n^{b_e} + a_h p^{b_h})` and
    :math:`\Delta\alpha = c_e n^{d_e} + c_h p^{d_h}`: Nedeljkovic, Soref and
    Mashanovich (2011) at 1.55 um by default, Soref and Bennett (1987) with
    ``law="soref"``, and the complex index it makes is
    :math:`\tilde n = n_0 + \Delta n - i\Delta\alpha/(2k_0)`. The shift is
    relative to the carrier-free section, and carries the loss of the doping
    itself.

    Only the optical regions that share a name with a carrier region carry
    carriers. ``model`` is the optical model, with the carrier-free
    ``eps_r``: on the electrical model's own mesh (the exact element mean of
    the vertex law) or on a separate mesh in the same coordinates, as a coarser
    window around the core (the degree-4 quadrature mean of the vertex law at
    points located in the carriers' mesh). ``mode`` may also be the
    `gfem.PortModeResult` of that mode on ``model`` (one frequency, not bent);
    ``port`` and ``frequency`` may then be left out and must equal the
    result's when given.

    A lossy section (a region of it with a complex ``eps_r``, a ``tan_delta``
    or ``conductivity`` other than 0, or a permittivity law) weighs the mode
    with the unconjugated reciprocity weights: the weights are complex,

    .. math::

        \delta\tilde n_\mathrm{eff} = \sum_e w_e\,\Delta\tilde n_e, \quad
        \Delta\tilde n = \Delta n - i\,\frac{\Delta\alpha}{2 k_0}, \quad
        \delta n_\mathrm{eff} = \mathrm{Re}\,\delta\tilde n_\mathrm{eff}, \quad
        \delta\alpha_\mathrm{amp} = -k_0\,\mathrm{Im}\,\delta\tilde n_\mathrm{eff}

    (:math:`e^{+i\omega t}`), ``n_eff`` is complex, and ``delta_n_eff``,
    ``phase_per_length`` and ``attenuation`` stay real. On a lossless section
    these are the sums above. A lossy carrier region has the complex
    :math:`\tilde n_{0,e} = \sqrt{\tilde\varepsilon_e}` in the weights
    :math:`2\tilde n_{0,e}`, with :math:`\tilde\varepsilon` the permittivity
    its port mode solves with.

    Under `jax.grad` the shift differentiates with respect to the carriers
    (the electrical inputs behind them) and the optical model's ``eps_r`` and
    ``mu_r`` (through the mode and :math:`n_{0,e}`). A traced loss of a section
    region (``tan_delta``, ``conductivity`` or complex ``eps_r``) makes the
    section lossy, and differentiates through the complex weights and
    ``n_eff``. The optical model's node
    coordinates differentiate too, through the mode and the points the
    carriers are read at, the carriers held in space (the electrical model's
    own nodes raise), on a lossless section only. An ``eps_r`` or ``mu_r`` with a
    ``mode`` result solved outside the differentiated function raises
    `gfem.NonDifferentiableError` (solve it with `gfem.solve` on ``model``,
    inside).

    Example:
        The half-wave voltage-length product of a reverse-biased junction,
        from the shift between 0 V (point 0) and -4 V (point 3)::

            shift = gfem.plasma_dispersion_shift(
                optical, dd, port="wg", frequency=299792458.0 / 1.55e-6
            )
            d_neff = abs(shift.delta_n_eff[3] - shift.delta_n_eff[0])
            v_pi_l = 1.55e-6 * 4.0 / (2 * d_neff)

    Args:
        model: The optical model.
        carriers: A `gfem.DriftDiffusionResult`.
        port: The wave port's name; optional with a ``mode`` result.
        frequency: One frequency, Hz, of a wavelength from 1.50 to 1.60 um;
            optional with a ``mode`` result.
        mode: Which mode (1 = the most propagating), ``None`` for the wave
            port's own, or the `gfem.PortModeResult` of that mode on
            ``model``.
        law: ``"nedeljkovic"`` or ``"soref"``.

    Returns:
        The shift: ``n_eff`` and, per bias point, ``delta_n_eff``,
        ``phase_per_length`` and ``attenuation``.

    Raises:
        TypeError: ``port`` or ``frequency`` is missing with an int or
            ``None`` ``mode``.
        ValueError: ``port`` is not a wave port of the model, ``port`` or
            ``frequency`` differs from the ``mode`` result's, the result has not one
            frequency, a sequence of frequencies is given, the wavelength is outside
            1.50 to 1.60 um, ``law`` is unknown, no optical region shares a name with
            a carrier region, or a section element of a carrier region lies outside
            the carriers' support (the message names the point).
        NotImplementedError: A carrier region of the section is anisotropic or
            a density blend with a permittivity-law end, or ``mode`` is a bent
            result. A lossy region, a carrier region included, is allowed.
            A model with symmetry planes is refused.
        NonDifferentiableError: Under `jax.grad`, an ``eps_r`` or ``mu_r`` with
            a ``mode`` result solved outside the differentiated function; on a
            lossy section traced node coordinates, ``mu_r`` or ``axes``.
    """
    refuse_planes(
        (model, mode),
        "gfem.plasma_dispersion_shift",
        "plasma dispersion with symmetry planes",
    )
    owner = "plasma_dispersion_shift"
    _check_model(model, owner)
    request = _request(owner, port, frequency, mode)
    port, f = request.port, request.frequency
    _check_law(law, f, owner)
    regions = _carrier_regions(model, carriers, owner)
    faces, tets = _section(model, _wave_port(model, port))
    carrying = np.zeros(len(tets), bool)
    pieces = []
    for region, rows in _region_rows(model.mesh, tets).items():
        if region not in regions:
            continue
        pos = np.searchsorted(model.mesh.elements(region), tets[rows])
        _refuse(model.materials[region], region, owner)
        carrying[rows] = True
        pieces.append((rows, _index(model.materials[region], pos, f)))
    if not carrying.any():
        raise ValueError(
            f"{owner}: no element of wave port {port!r}'s section is in a carrier "
            f"region {list(regions)}, so the shift is zero."
        )
    # complex only when a carrier region is lossy; a lossless one keeps the
    # real index
    n0 = jnp.zeros(
        len(tets), complex if any(jnp.iscomplexobj(v) for _, v in pieces) else float
    )
    for rows, value in pieces:
        n0 = n0.at[rows].set(value)
    section = tets[carrying]
    # the element means first: a section element outside the carriers' support
    # is refused before the mode solve
    means = [
        _means(
            carriers,
            k,
            law,
            model,
            section,
            owner=f"{owner} (wave port {port!r}, point {k})",
        )
        for k in range(int(carriers.bias.shape[0]))
    ]
    lossy = _section_lossy(model, tets)
    found, n_eff, weights, k0 = _mode_weights(
        model, port, f, request.mode, faces, owner=owner, lossy=lossy
    )
    weights = (2 * n0 * weights)[carrying]
    if lossy:
        # complex weights: one complex shift, split into the two real fields
        # (e^{+i omega t}: Re delta gamma = -k0 Im delta n~)
        shift = jnp.stack(
            [jnp.sum(weights * (dn - 0.5j * da / k0)) for dn, da in means]
        )
        delta = jnp.real(shift)
        attenuation = -k0 * jnp.imag(shift)
    else:
        delta = jnp.stack([jnp.sum(weights * dn) for dn, _ in means])
        attenuation = jnp.stack([jnp.sum(weights * da) / 2 for _, da in means])
    return PlasmaDispersionShift(
        port=port,
        mode=found,
        frequency=f,
        n_eff=n_eff,
        delta_n_eff=delta,
        phase_per_length=k0 * delta,
        attenuation=attenuation,
    )


def with_carriers(
    model: Model,
    carriers: DriftDiffusionResult,
    point: int | None,
    frequency: float,
    law: str,
) -> Model:
    """`gfem.Model.with_carriers` (see there)."""
    refuse_planes(
        model,
        "Model.with_carriers",
        "drift-diffusion coupling with symmetry planes",
    )
    owner = "Model.with_carriers"
    f = _frequency(frequency, owner)
    _check_law(law, f, owner)
    regions = _carrier_regions(model, carriers, owner)
    n_points = int(carriers.bias.shape[0])
    if point is None:
        if n_points != 1:
            raise ValueError(
                f"{owner}: the carriers have {n_points} bias points, so point= "
                f"is needed (0 to {n_points - 1})."
            )
        point = 0
    point = carriers._point(point, "with_carriers")  # noqa: SLF001
    k0 = 2 * math.pi * f / scipy.constants.c
    mesh = model.mesh
    active = np.asarray(model._domain.active)  # noqa: SLF001
    materials = dict(model.materials)
    for region in regions:
        material = model.materials[region]
        tets = np.asarray(mesh.elements(region))
        read = active[tets]
        if not read.any():  # not in any electromagnetic solve
            continue
        _refuse(material, region, owner)
        if isinstance(material, Material):
            law_at_f = isinstance(material.eps_r, PermittivityLaw)
            # the mobility is the electrical solve's: an optical solve never
            # reads it, and a field does not carry it; a permittivity law
            # (not a Material's complex value) is set aside and read at f below
            field = MaterialField.uniform(
                region,
                dataclasses.replace(
                    material, mobility=None, eps_r=1.0 if law_at_f else material.eps_r
                ),
            )
            if law_at_f:
                # evaluated at ``frequency``, as the port mode reads it; its
                # complex value stands as the field's eps_r
                field = dataclasses.replace(field, eps_r=jnp.asarray(material.eps_r(f)))
        else:
            field = material
        dn, da = _means(
            carriers,
            point,
            law,
            model,
            tets[read],
            owner=f"{owner}: region {region!r}",
        )
        rows = np.flatnonzero(read)
        dn = jnp.zeros(len(tets)).at[rows].set(dn)
        da = jnp.zeros(len(tets)).at[rows].set(da)
        eps = 1.0 if field.eps_r is None else field.eps_r
        if _coupling_lossy(field, np.arange(len(tets))):
            # eps = (n0~ + dn~)^2 with n0~ the root of the complex permittivity
            # the port mode reads: the loss moves into eps_r
            n0 = jnp.sqrt(_complex_principal(field, np.arange(len(tets)), f))
            eps_r = (n0 + dn - 1j * da / (2 * k0)) ** 2
            materials[region] = dataclasses.replace(
                field, eps_r=eps_r, tan_delta=None, conductivity=None, region=region
            )
            continue
        n0 = jnp.sqrt(jnp.asarray(eps, float))
        eps_r = (n0 + dn - 1j * da / (2 * k0)) ** 2
        materials[region] = dataclasses.replace(field, eps_r=eps_r, region=region)
    return model.replace(materials=materials)
