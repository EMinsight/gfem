r"""Temperature in optics: the first-order thermo-optic shift of a wave port's mode.

A material's ``thermo_optic_coefficient`` (:math:`dn/dT`, 1/K) acts on the
temperature rise (the temperature above the source-free temperature, a
`gfem.SteadyThermalResult.rise`) about the index of the material's ``eps_r``.
Two ways read it:

- `thermo_optic_shift`: the change of a wave port mode's effective index to
  first order in the rise, from one mode solve:

  .. math::

      \delta n_\mathrm{eff} = \frac{c \varepsilon_0}{4} \sum_e 2 n_{0,e}
          (dn/dT)_e\, \Delta T_e \int_e |E_0|^2 \, dA

  over the triangles of the port's section, :math:`E_0` the mode at 1 W and
  :math:`\Delta T_e` the mean rise over the tetrahedron behind each
  triangle. It is linear in the rise and in :math:`dn/dT`, and its phase per
  length is :math:`k_0\, \delta n_\mathrm{eff}`.
- `gfem.Model.with_temperature_rise`: the model with
  :math:`\varepsilon_r = (n_0 + (dn/dT)\, \Delta T_e)^2` per element, for any
  optical solve (a `gfem.PortMode` re-solve checks the first order).

The rise may live on another mesh than the optical model (a window around
one core, in the same coordinates): each element's rise is then the
quadrature mean of the rise at points located in its mesh.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from gfem._adjoint.measure import measure
from gfem._checks import is_traced
from gfem._field import Field
from gfem._materials import Material, MaterialField, PermittivityLaw
from gfem._optical_shift import (
    _check_model,
    _index,
    _mode_weights,
    _refuse_blend_end,
    _region_rows,
    _request,
    _Sampling,
    _section,
    _section_lossy,
    _values,
    _wave_port,
)
from gfem._pytree import register_fields
from gfem._symmetry import refuse_planes
from gfem.errors import NonDifferentiableError
from gfem.thermal import Trace

if TYPE_CHECKING:
    from gfem.mesh import Mesh
    from gfem.model import Model
    from gfem.results import PortModeResult

__all__ = ["RoutePhase", "ThermoOpticShift", "route_phase", "thermo_optic_shift"]


def _text(value: complex, spec: str) -> str:
    """A real or complex number for a repr."""
    if isinstance(value, complex):
        return f"({value.real:{spec}}{value.imag:+.3g}j)"
    return f"{value:{spec}}"


def _coefficients(
    model: Model,
    port: str,
    tets: np.ndarray,
    owner: str = "thermo_optic_shift",
    *,
    frequency: float,
) -> jax.Array:
    r"""The factor :math:`2 n_0\,dn/dT` of each tetrahedron behind the section.

    :math:`n_0 = \sqrt{\mathrm{Re}\,\varepsilon_r}` is the material's own, a
    traced `gfem.MaterialField` value included; 0 where no coefficient is
    given. A lossy coefficient region has the complex
    :math:`\tilde n_0 = \sqrt{\tilde\varepsilon}` of its permittivity at that
    frequency, so the factor is complex.

    Raises:
        ValueError: No region behind the section has a coefficient.
        NotImplementedError: A region with a coefficient is anisotropic or a
            density blend with a permittivity-law end.
    """
    mesh = model.mesh
    pieces = []
    for region, rows in _region_rows(mesh, tets).items():
        material = model.materials[region]
        pos = np.searchsorted(mesh.elements(region), tets[rows])
        coefficient = material.thermo_optic_coefficient
        if coefficient is None:
            continue
        _refuse_blend_end(material, owner, port, region)
        anisotropic = (
            not material.isotropic
            if isinstance(material, Material)
            else material.axes is not None
        )
        if anisotropic:
            raise NotImplementedError(
                f"{owner}: region {region!r} of wave port {port!r}'s "
                "section is anisotropic and has a thermo_optic_coefficient: a "
                "scalar dn/dT on a permittivity tensor is not defined in this "
                "version. Give the region an isotropic eps_r."
            )
        pieces.append(
            (rows, 2 * _index(material, pos, frequency) * _values(coefficient, pos))
        )
    if not pieces:
        regions = ", ".join(repr(r) for r in _region_rows(mesh, tets))
        raise ValueError(
            f"{owner}: no element of wave port {port!r}'s section has a "
            f"thermo_optic_coefficient (its regions are {regions}), so the shift "
            "is zero. Set thermo_optic_coefficient on the core's material."
        )
    # complex only when a coefficient region is lossy: the lossless factor
    # keeps its real dtype and values
    complex_ = any(jnp.iscomplexobj(v) for _, v in pieces)
    out = jnp.zeros(len(tets), complex if complex_ else float)
    for rows, value in pieces:
        out = out.at[rows].set(value)
    return out


def _element_rise(
    rise: Any, mesh: Mesh, tets: np.ndarray, owner: str, degree: int | None = None
) -> jax.Array:
    """The mean of ``rise`` over each of ``tets`` of ``mesh``.

    On the rise's own mesh (the same topology and equal concrete node
    coordinates), the exact element mean (`gfem.element_mean`'s kernel). On
    another mesh, or with traced nodes, the quadrature mean of the rise at
    points of each tetrahedron located in the rise's mesh, of degree
    ``degree`` (the rise's order by default), exact to the rise's order when
    the meshes coincide. The points are built from ``mesh.nodes`` in JAX, so
    that they differentiate with the optical nodes (the rise held in space).
    Linear in the rise's coefficients.

    Raises:
        TypeError: ``rise`` is not a scalar `gfem.Field`.
        ValueError: An element is outside the rise's support or mesh.
    """
    from gfem import _probe
    from gfem.measurements import _element_means

    if not isinstance(rise, Field) or _probe.COMPONENTS[rise.space] != 1:
        raise TypeError(
            f"{owner}: the rise must be a scalar gfem.Field (a thermal result's "
            f"rise), got {type(rise).__name__}."
        )
    traced = is_traced(mesh.nodes) or is_traced(rise.mesh.nodes)
    if (
        rise.mesh._topology is mesh._topology  # noqa: SLF001
        and not traced
        and np.array_equal(np.asarray(mesh.nodes), np.asarray(rise.mesh.nodes))
    ):
        return _element_means(
            rise,
            tets,
            f"{owner}: {{n}} of its elements are outside the rise's support (the "
            "thermal domain), where the rise has no value.",
        )
    bary, weights = _probe.engine().tetrahedron_rule(degree or rise.order)
    corner_index = np.asarray(mesh.tetrahedra)[tets]
    if is_traced(mesh.nodes):
        corners = jnp.asarray(mesh.nodes, float)[corner_index]
        points = jnp.einsum("qk,nkd->nqd", jnp.asarray(bary), corners).reshape(-1, 3)
    else:
        corners = np.asarray(mesh.nodes, float)[corner_index]
        points = np.einsum("qk,nkd->nqd", bary, corners).reshape(-1, 3)
    try:
        values = rise.at(points)
    except ValueError as err:
        raise ValueError(f"{owner}: {err}") from err
    return jnp.reshape(values, (len(tets), len(weights))) @ jnp.asarray(weights)


_TRACE_NODES = (
    "{owner}.trace: the window's node coordinates are traced, and the trace "
    "keeps the sampling points built from them, which a transient solve cannot "
    "differentiate through. Wrap the node coordinates in jax.lax.stop_gradient, "
    "or compute the trace outside the differentiated function."
)


@dataclasses.dataclass(frozen=True, eq=False)
class _ShiftTrace(Trace):
    """The thermo-optic phase per length of a section, rad/m, on the rise."""

    _weights: jax.Array
    _sampling: _Sampling
    unit: str = "rad/m"

    def _sample(self, temperature: Field | None, rise: Field) -> jax.Array:
        """``k0 sum_t w_t (dn/dT)_t rise_t``, the phase per length."""
        del temperature
        s = self._sampling
        owner = f"the thermo-optic shift of wave port {s.port!r}"
        return jnp.sum(self._weights * _element_rise(rise, s.mesh, s.tetrahedra, owner))

    def __repr__(self) -> str:
        return (
            f"Trace(thermo-optic phase per length of wave port "
            f"{self._sampling.port!r}, rad/m)"
        )


register_fields(_ShiftTrace, ("_weights",))


@dataclasses.dataclass(frozen=True, eq=False)
class ThermoOpticShift:
    r"""The first-order thermo-optic shift of a wave port's mode.

    The mode is solved once on the optical model: the
    shift is exactly linear in the rise and in the thermo-optic coefficient,
    and differentiable with respect to both (through the rise,
    the thermal inputs).

    Attributes:
        port: The wave port's name.
        mode: Which mode (1 = the most propagating).
        frequency: The frequency, Hz.
        n_eff: The unperturbed effective index, differentiable with the mode:
            real on a lossless section, complex on a lossy one
            (:math:`e^{+i\omega t}`: a negative imaginary part is loss).
        delta_n_eff: The change of the effective index for the rise given,
            ``None`` without one; complex on a lossy section (the imaginary
            part, negative for added loss, changes the field attenuation by
            :math:`-k_0\,\mathrm{Im}\,\delta n_\mathrm{eff}` Np/m).
        phase_per_length: ``k0 delta_n_eff``, rad/m, ``None`` without a
            rise: the extra phase delay per unit length of guide, positive
            for a positive coefficient and a positive rise; complex on a
            lossy section, its imaginary part the change of the field's gain
            per length. A transmission
            through length ``L`` turns its argument by minus
            ``phase_per_length * L`` (`gfem.conventions`). With the heater's
            power per length :math:`P'`, :math:`P_\pi = \pi P' /`
            ``phase_per_length`` (its real part on a lossy section, where
            ``phase_per_length`` is complex).
    """

    port: str
    mode: int
    frequency: float
    n_eff: jax.Array
    delta_n_eff: jax.Array | None
    phase_per_length: jax.Array | None
    _trace: _ShiftTrace

    def trace(self) -> Trace:
        """The phase per length as a trace of a `gfem.TransientThermal` solve.

        A linear functional of the rise in rad/m (``phase_per_length`` at
        each step); its weights depend on the mode and dn/dT only, not on
        the rise this shift was given.

        Raises:
            NonDifferentiableError: The optical model's node coordinates are
                traced: the trace samples the rise at the section's points,
                which a transient solve cannot differentiate through.
        """
        s = self._trace._sampling  # noqa: SLF001
        if is_traced(s.mesh.nodes):
            raise NonDifferentiableError(_TRACE_NODES.format(owner="ThermoOpticShift"))
        return self._trace

    def __repr__(self) -> str:
        try:
            n = np.asarray(self.n_eff).item()
        except (TypeError, ValueError, jax.errors.TracerArrayConversionError):
            return f"ThermoOpticShift(port {self.port!r}, mode {self.mode})"
        head = (
            f"ThermoOpticShift(port {self.port!r}, mode {self.mode}, "
            f"{self.frequency:.6g} Hz, n_eff {_text(n, '.6f')}"
        )
        if self.phase_per_length is None:
            return head + ", no rise)"
        try:
            dn = np.asarray(self.delta_n_eff).item()
            phi = np.asarray(self.phase_per_length).item()
        except (TypeError, ValueError, jax.errors.TracerArrayConversionError):
            return head + ")"
        return head + (
            f", delta_n_eff {_text(dn, '.6g')}, "
            f"phase_per_length {_text(phi, '.6g')} rad/m)"
        )


register_fields(
    ThermoOpticShift, ("n_eff", "delta_n_eff", "phase_per_length", "_trace")
)


def thermo_optic_shift(
    model: Model,
    rise: Field | None,
    *,
    port: str | None = None,
    frequency: float | None = None,
    mode: int | PortModeResult | None = None,
) -> ThermoOpticShift:
    r"""The first-order thermo-optic shift of a wave port's mode.

    Solves the port's mode on ``model`` (a `gfem.PortMode` at one frequency)
    and gives the change of its effective index caused by ``rise`` through
    each element's thermo-optic coefficient, to first order:

    .. math::

        \delta n_\mathrm{eff} = \frac{c \varepsilon_0}{4} \sum_e 2 n_{0,e}
            (dn/dT)_e\, \Delta T_e \int_e |E_0|^2 \, dA

    :math:`E_0` is the mode at 1 W, :math:`e` runs over the triangles of the
    port's section, :math:`n_{0,e}` and :math:`(dn/dT)_e` are the material's
    of the tetrahedron behind it, and :math:`\Delta T_e` is the mean rise
    over that tetrahedron. Elements without a coefficient contribute nothing.

    A lossy section (a region with a complex ``eps_r``, a ``tan_delta`` or
    ``conductivity``: a metal strip, a lossy cladding) takes the unconjugated
    reciprocity weight instead of :math:`|E_0|^2`:

    .. math::

        \int_e |E_0|^2\,dA \to \frac{\mathrm{tr}\int_e
        \tilde E_0 E_0^{\mathsf T}\,dA}{N}, \qquad
        \tilde E = E - 2(E\cdot n)\,n, \qquad
        N = \tfrac12\int (E\times H)\cdot n\,dA,

    with :math:`n` the section's normal and :math:`N` the unconjugated power
    of the mode over the whole section. ``n_eff``, ``delta_n_eff`` and
    ``phase_per_length`` are then complex (:math:`e^{+i\omega t}`: the field
    attenuation changes by :math:`-k_0\,\mathrm{Im}\,\delta n_\mathrm{eff}`
    Np/m); a lossless section keeps the real weight above. A region with a
    coefficient may be lossy: its factor is then
    :math:`2\tilde n_0\,\mathrm{d}n/\mathrm{d}T` with
    :math:`\tilde n_0 = \sqrt{\tilde\varepsilon}` (principal root,
    :math:`\mathrm{Im} \le 0`) of the permittivity its port mode solves with.
    A lossy section's permittivity must not couple the normal with the
    section's plane. `ThermoOpticShift.trace` of a
    lossy section is complex; a transient solve records its real part, the
    phase.

    ``model`` is the optical model, which carries ``eps_r`` and the
    coefficient: the thermal model with the substrate and heater excluded
    from electromagnetic solves (``excluded={"em": [...]}``), or a separate
    window model around one core in the same coordinates. The mode is the
    port's (``mode=None``) or the one given, as `gfem.PortMode` picks it;
    exclusions or a window make the core's mode the first. ``mode`` may also
    be the `gfem.PortModeResult` of that mode on ``model`` (one frequency, not
    bent), so that several shifts of one section solve it once; ``port`` and
    ``frequency`` may then be left out and must equal the result's when given.

    Under `jax.grad` the shift differentiates with respect to the rise (the
    thermal inputs behind it), the thermo-optic coefficient and the optical
    model's ``eps_r`` and ``mu_r`` (through the mode and :math:`n_{0,e}`).
    The loss of a lossy section's regions (``tan_delta``, ``conductivity``,
    the imaginary part of ``eps_r``) differentiates too. The node coordinates
    of ``model`` differentiate too, through the mode and the points the rise is
    read at, the rise held in space (the thermal model's own nodes raise); on
    a lossy section they and ``mu_r`` have no derivative. With a ``mode``
    result, differentiate the optical model by solving the mode with
    `gfem.solve` on the model passed here, inside the differentiated function.

    Example:
        P_pi of a heater driven at power per length ``P1`` (W/m)::

            steady = gfem.solve(model, gfem.SteadyThermal(heat))
            shift = gfem.thermo_optic_shift(
                model, steady.rise, port="p", frequency=299792458.0 / 1.55e-6
            )
            p_pi = np.real(np.pi * steady.power_per_length / shift.phase_per_length)

    Args:
        model: The optical model.
        rise: The temperature rise, a scalar `gfem.Field` on any mesh that
            holds the section's elements (``SteadyThermalResult.rise``), or
            ``None`` for the mode and `ThermoOpticShift.trace` only.
        port: The wave port's name; optional with a ``mode`` result.
        frequency: One frequency, Hz; optional with a ``mode`` result.
        mode: Which mode (1 = the most propagating), ``None`` for the
            wave port's own, or the `gfem.PortModeResult` of that mode on
            ``model``.

    Returns:
        The shift: ``n_eff``, ``delta_n_eff``, ``phase_per_length`` and
        ``trace()``.

    Raises:
        ValueError: ``port`` is not a wave port of the model, ``port`` or
            ``frequency`` differs from the ``mode`` result's, the result has not one
            frequency, a sequence of frequencies is given, no element of the section
            has a thermo_optic_coefficient, or a section element lies outside the
            rise's mesh or support (the message names the point).
        NotImplementedError: A region with a coefficient is anisotropic or a
            density blend with a permittivity-law end, or ``mode`` is a bent
            result.
            A model with symmetry planes is refused.
        TypeError: ``rise`` is not a scalar `gfem.Field`, or ``port`` or
            ``frequency`` is missing with an int or ``None`` ``mode``.
        NonDifferentiableError: Under `jax.grad`, an ``eps_r`` or ``mu_r``
            with a ``mode`` result solved outside the differentiated function,
            or, on a lossy section, traced node coordinates or ``mu_r``.
    """
    refuse_planes(
        (model, rise, mode),
        "gfem.thermo_optic_shift",
        "thermo-optics with symmetry planes",
    )
    _check_model(model, "thermo_optic_shift")
    request = _request("thermo_optic_shift", port, frequency, mode)
    port, f = request.port, request.frequency
    faces, tets = _section(model, _wave_port(model, port))
    coefficients = _coefficients(model, port, tets, frequency=f)
    owner = f"thermo_optic_shift (wave port {port!r})"
    if rise is not None:
        rise_e = _element_rise(rise, model.mesh, tets, owner)
    found, n_eff, weights, k0 = _mode_weights(
        model,
        port,
        f,
        request.mode,
        faces,
        owner="thermo_optic_shift",
        lossy=_section_lossy(model, tets),
    )
    weights = weights * coefficients
    trace = _ShiftTrace(
        _weights=k0 * weights,
        _sampling=_Sampling(model.mesh, tets, port),
    )
    delta = phase = None
    if rise is not None:
        delta = jnp.sum(weights * rise_e)
        phase = k0 * delta
    return ThermoOpticShift(
        port=port,
        mode=found,
        frequency=f,
        n_eff=n_eff,
        delta_n_eff=delta,
        phase_per_length=phase,
        _trace=trace,
    )


def with_temperature_rise(model: Model, rise: Field) -> Model:
    """`gfem.Model.with_temperature_rise` (see there)."""
    refuse_planes(
        (model, rise),
        "Model.with_temperature_rise",
        "thermal coupling with symmetry planes",
    )
    if rise is None:
        raise TypeError("Model.with_temperature_rise needs a rise Field, got None.")
    mesh = model.mesh
    active = np.asarray(model._domain.active)  # noqa: SLF001
    materials = dict(model.materials)
    for region, material in model.materials.items():
        coefficient = material.thermo_optic_coefficient
        if coefficient is None:
            continue
        owner = f"Model.with_temperature_rise: region {region!r}"
        tets = np.asarray(mesh.elements(region))
        read = active[tets]
        if not read.any():  # not in any electromagnetic solve
            continue
        if isinstance(material, Material):
            if isinstance(material.eps_r, PermittivityLaw) or not material.isotropic:
                raise NotImplementedError(
                    f"{owner} has a thermo_optic_coefficient and "
                    + (
                        "a permittivity law"
                        if isinstance(material.eps_r, PermittivityLaw)
                        else "an anisotropic material"
                    )
                    + ": eps_r = (n0 + dn/dT rise)^2 needs one isotropic eps_r."
                )
            field = MaterialField.uniform(region, material)
        else:
            if material.axes is not None or material.blend_ends is not None:
                raise NotImplementedError(
                    f"{owner} has a thermo_optic_coefficient on an anisotropic or "
                    "blended material field: eps_r = (n0 + dn/dT rise)^2 needs one "
                    "isotropic eps_r."
                )
            field = material
        rise_e = (
            jnp.zeros(len(tets))
            .at[np.flatnonzero(read)]
            .set(_element_rise(rise, mesh, tets[read], owner))
        )
        eps = 1.0 if field.eps_r is None else field.eps_r
        n0 = jnp.sqrt(jnp.asarray(eps))
        eps_r = (n0 + jnp.asarray(coefficient) * rise_e) ** 2
        materials[region] = dataclasses.replace(field, eps_r=eps_r, region=region)
    return model.replace(materials=materials)


# --- route phase -------------------------------------------------

#: Window points located per block of stations: bounds the location's memory.
_POINTS_PER_BLOCK = 2_000_000


def _stations(
    name: str, route: np.ndarray, spacing: float, up: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The stations of one route: evenly spaced in arc length, ends included.

    The tangent is the segment's direction (at a vertex a station falls on,
    the mean of its two segments'); left is ``up x tangent`` and the
    section's y the unit vector of ``up`` square to the tangent.

    Returns:
        Arc lengths ``(n,)`` (m), points, tangents, lefts and ups ``(n, 3)``.

    Raises:
        ValueError: Fewer than two distinct points, or a segment parallel to
            ``up`` (the message names the route and the segment).
    """
    route = np.asarray(route, float)
    up = np.asarray(up, float)
    up = up / np.linalg.norm(up)
    d = np.diff(route, axis=0)
    lengths = np.linalg.norm(d, axis=1)
    keep = lengths > 1e-12 * lengths.sum()
    if not keep.any():
        raise ValueError(
            f"route_phase: route {name!r} needs at least two distinct points."
        )
    segments = np.flatnonzero(keep)
    starts, lengths = route[segments], lengths[keep]
    dirs = d[keep] / lengths[:, None]
    sideways = np.linalg.norm(np.cross(up, dirs), axis=1)
    if (sideways < 1e-9).any():
        k = int(segments[np.flatnonzero(sideways < 1e-9)[0]])
        raise ValueError(
            f"route_phase: route {name!r}: segment {k} (points {k} to {k + 1}) is "
            f"parallel to up {tuple(up.tolist())}, so the window's left (up x "
            "tangent) is not defined there. Give a route that never runs along "
            "up, or another up."
        )
    s_v = np.concatenate(([0.0], np.cumsum(lengths)))
    total = s_v[-1]
    n = max(2, int(np.ceil(total / spacing - 1e-9)) + 1)
    s = np.linspace(0.0, total, n)
    k = np.clip(np.searchsorted(s_v, s, side="right") - 1, 0, len(dirs) - 1)
    points = starts[k] + (s - s_v[k])[:, None] * dirs[k]
    points[-1] = starts[-1] + lengths[-1] * dirs[-1]
    tangent = dirs[k].copy()
    if len(dirs) > 1:  # stations on an interior vertex
        inner = s_v[1:-1]
        near = np.clip(np.searchsorted(inner, s), 0, len(inner) - 1)
        for cand in (near, np.maximum(near - 1, 0)):
            hit = np.abs(s - inner[cand]) <= 1e-12 * total
            m = cand[hit] + 1  # the vertex between segments m - 1 and m
            mean = dirs[m - 1] + dirs[m]
            size = np.linalg.norm(mean, axis=1)
            ok = size > 1e-12
            rows = np.flatnonzero(hit)
            tangent[rows[ok]] = mean[ok] / size[ok, None]
            points[rows] = starts[m]
    left = np.cross(up, tangent)
    size = np.linalg.norm(left, axis=1)
    if (size < 1e-9).any():  # pragma: no cover - a vertex mean along up
        j = int(np.flatnonzero(size < 1e-9)[0])
        raise ValueError(
            f"route_phase: route {name!r}: at arc length {s[j]:.6g} m the route "
            f"runs parallel to up {tuple(up.tolist())}."
        )
    left /= size[:, None]
    return s, points, tangent, left, np.cross(tangent, left)


@dataclasses.dataclass(frozen=True, eq=False)
class _RouteSampler:
    """Where a route phase reads the rise: the window placed at each station.

    The window's section triangles (``corners``, section x and y in m) sit at
    every station with x along ``left`` and y along ``up``. The rise's mean
    over each placed triangle, a fixed linear map of the rise coefficients,
    is located once per rise mesh and layout and kept as a sparse matrix.
    """

    name: str
    arc_length: np.ndarray
    points: np.ndarray
    left: np.ndarray
    up: np.ndarray
    trapezoid: np.ndarray
    corners: np.ndarray
    _cache: dict = dataclasses.field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        """``(stations, window triangles)``."""
        return len(self.arc_length), len(self.corners)

    def _placed(self, xy: np.ndarray, j0: int, j1: int) -> np.ndarray:
        """``(points, 3)`` m: section points ``xy`` placed at stations j0..j1."""
        p, l, u = self.points[j0:j1], self.left[j0:j1], self.up[j0:j1]
        x, y = xy[..., 0], xy[..., 1]
        out = (
            p[:, None, None, :]
            + x[None, ..., None] * l[:, None, None, :]
            + y[None, ..., None] * u[:, None, None, :]
        )
        return out.reshape(-1, 3)

    def _outside(self, mesh: Mesh, layout: Any, xy: np.ndarray, j0: int, j1: int):
        """Raise for the first station in j0..j1 whose window leaves the rise."""
        from gfem._engine import probe

        lo, hi = j0, j1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            try:
                probe.locate(mesh, layout, self._placed(xy, lo, mid))
            except ValueError:
                hi = mid
            else:
                lo = mid
        try:
            probe.locate(mesh, layout, self._placed(xy, lo, lo + 1))
        except ValueError as err:
            raise ValueError(
                f"route_phase: route {self.name!r}: the window at the station at "
                f"arc length {self.arc_length[lo]:.6g} m samples outside the rise: "
                f"{err}"
            ) from err
        raise RuntimeError("a window point failed to locate")  # pragma: no cover

    def matrices(
        self, mesh: Mesh, layout: Any, corners: np.ndarray | None = None
    ) -> tuple[Any, Any]:
        """``(M, total)``: per station and triangle, and trapezoid-summed.

        ``corners`` are the window triangles' section coordinates, ``(n_tri,
        3, 2)`` m (default: the sampler's own, which must then be concrete).

        ``M @ c`` is the rise's mean over each placed triangle, ``(stations *
        triangles,)`` station-major; ``total @ c`` its trapezoid integral over
        the arc length, per triangle (m K).
        """
        import scipy.sparse

        from gfem._engine import probe

        nodes = np.ascontiguousarray(mesh.nodes)
        corners = np.ascontiguousarray(
            self.corners if corners is None else corners, dtype=float
        )
        key = (
            id(mesh._topology),  # noqa: SLF001
            hash(nodes.tobytes()),
            hash(corners.tobytes()),
            layout,
        )
        found = self._cache.get(key)
        if found is not None and found[0] is mesh._topology:  # noqa: SLF001
            return found[1]
        bary, wq = probe.triangle_rule(2 * max(layout.order, 1))
        xy = np.einsum("qk,tkd->tqd", bary, corners)
        n_st, n_tri = self.shape
        q = len(wq)
        block = max(1, _POINTS_PER_BLOCK // (n_tri * q))
        blocks = []
        for j0 in range(0, n_st, block):
            j1 = min(n_st, j0 + block)
            try:
                located = probe.locate(mesh, layout, self._placed(xy, j0, j1))
            except ValueError:
                self._outside(mesh, layout, xy, j0, j1)
                raise  # pragma: no cover
            rows = np.repeat(np.arange((j1 - j0) * n_tri), q)
            weights = np.tile(wq, (j1 - j0) * n_tri)
            p = probe.Probe(mesh, layout, located)
            blocks.append(p.rows(weights, rows, (j1 - j0) * n_tri))
        full = scipy.sparse.vstack(blocks).tocsr()
        summing = scipy.sparse.kron(
            self.trapezoid[None, :], scipy.sparse.identity(n_tri), format="csr"
        )
        made = (full, (summing @ full).tocsr())
        self._cache.clear()  # one rise mesh at a time
        self._cache[key] = (mesh._topology, made)  # noqa: SLF001
        return made

    def sample(self, rise: Any, *, total: bool) -> jax.Array:
        """The placed-triangle means of ``rise`` (``total``: route-integrated)."""
        _check_rise(rise)
        kernel = _RouteKernel(self, rise, total=total)
        inputs = {
            "coefficients": rise.coefficients,
            "nodes": rise.mesh.nodes,
            "corners": self.corners,
        }
        return measure(kernel, inputs)["values"]


def _check_rise(rise: Any) -> None:
    from gfem import _probe

    if not isinstance(rise, Field) or _probe.COMPONENTS[rise.space] != 1:
        raise TypeError(
            "route_phase: the rise must be a scalar gfem.Field (a thermal result's "
            f"rise), got {type(rise).__name__}."
        )
    if rise._communicator is not None:  # noqa: SLF001
        raise NotImplementedError(
            "route_phase: the rise is split across ranks; a route phase reads a "
            "rise solved on one process in this version."
        )


class _RouteKernel:
    """A route's placed-triangle rise means: ``M c`` and its transpose."""

    name = "a route phase"
    pieces = frozenset({"coefficients"})
    comm = None

    def __init__(self, sampler: _RouteSampler, rise: Field, *, total: bool) -> None:
        from gfem import _probe

        self.sampler = sampler
        self.topology = rise.mesh._topology  # noqa: SLF001
        self.layout = _probe.layout(rise)
        self.total = total
        n_st, n_tri = sampler.shape
        n = n_tri if total else n_st * n_tri
        dtype = rise.coefficients.dtype
        self.output_specs = {"values": jax.ShapeDtypeStruct((n,), dtype)}

    def role(self, name: str) -> str:
        del name
        return "read"

    def unsupported(self, name: str) -> str | None:
        from gfem import _probe

        return _probe.NODES_REASON if name == "nodes" else None

    def describe(self, name: str) -> str:
        return {
            "nodes": "the mesh node coordinates (field.mesh.nodes)",
            "corners": "the window's node coordinates (window.mesh.nodes)",
        }.get(name, f"the field {name}")

    def _matrix(self, nodes: np.ndarray, corners: np.ndarray) -> Any:
        from gfem.mesh import Mesh

        full, total = self.sampler.matrices(
            Mesh(nodes, self.topology), self.layout, corners
        )
        return total if self.total else full

    def _corner_cotangent(
        self, values: dict[str, np.ndarray], cotangent: np.ndarray
    ) -> np.ndarray:
        r"""The corners' cotangent, ``(n_tri, 3, 2)``, rise and mesh held.

        The point :math:`y_{jtq}=p_j+\xi_{tq}l_j+\eta_{tq}u_j` of station
        :math:`j`, triangle :math:`t` and rule point :math:`q` has section
        coordinates :math:`(\xi,\eta)_{tq}=\sum_k b_{qk}C_{tk}` and the
        triangle mean is :math:`\rho_{jt}=\sum_q w_qT(y_{jtq})`, so with the
        cotangent :math:`\bar\rho_{jt}` of the means

        .. math::

            \bar C_{tk}=\sum_j\bar\rho_{jt}\sum_q w_q b_{qk}
            \big(l_j\cdot\nabla T(y_{jtq}),\;u_j\cdot\nabla T(y_{jtq})\big).

        The gradient is read per block of stations, as the matrix is built.
        """
        from gfem._engine import probe
        from gfem.mesh import Mesh

        sampler = self.sampler
        n_st, n_tri = sampler.shape
        ct = np.asarray(cotangent, float)
        if self.total:  # the trapezoid weights of the route integral
            bar = sampler.trapezoid[:, None] * ct[None, :]
        else:
            bar = ct.reshape(n_st, n_tri)
        corners = np.asarray(values["corners"], float)
        mesh = Mesh(values["nodes"], self.topology)
        bary, wq = probe.triangle_rule(2 * max(self.layout.order, 1))
        xy = np.einsum("qk,tkd->tqd", bary, corners)
        q = len(wq)
        coeff = np.asarray(values["coefficients"])
        out = np.zeros((n_tri, 3, 2))
        block = max(1, _POINTS_PER_BLOCK // (n_tri * q))
        for j0 in range(0, n_st, block):
            j1 = min(n_st, j0 + block)
            points = sampler._placed(xy, j0, j1)  # noqa: SLF001
            located = probe.locate(mesh, self.layout, points)
            grad = probe.GradientProbe(mesh, self.layout, located).values(coeff)[0]
            grad = grad.reshape(j1 - j0, n_tri, q, 3)
            for axis, direction in enumerate((sampler.left, sampler.up)):
                along = np.einsum("jd,jtqd->jtq", direction[j0:j1], grad)
                weighted = np.einsum("jt,q,jtq->tq", bar[j0:j1], wq, along)
                out[..., axis] += np.einsum("tq,qk->tk", weighted, bary)
        return out

    def forward(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        matrix = self._matrix(values["nodes"], values["corners"])
        return {"values": matrix @ values["coefficients"]}

    def backward(
        self,
        values: dict[str, np.ndarray],
        cotangents: dict[str, np.ndarray],
        wanted: tuple[str, ...],
    ) -> dict[str, np.ndarray]:
        if "nodes" in wanted:  # the measure wrapper raised for it
            raise NotImplementedError(f"no route phase gradient for {wanted}")
        ct = np.asarray(cotangents["values"])
        out = {}
        if "coefficients" in wanted:
            matrix = self._matrix(values["nodes"], values["corners"])
            out["coefficients"] = matrix.T @ ct
        if "corners" in wanted:
            out["corners"] = self._corner_cotangent(values, ct)
        return out


@dataclasses.dataclass(frozen=True, eq=False)
class _RouteTrace(Trace):
    """The thermo-optic phase of one route, rad, on the rise."""

    _weights: jax.Array
    _sampler: _RouteSampler
    unit: str = "rad"

    def _sample(self, temperature: Field | None, rise: Field) -> jax.Array:
        """``sum_t (k0 w_t (dn/dT)_t) int rise_t ds``, the route's phase."""
        del temperature
        return jnp.sum(self._weights * self._sampler.sample(rise, total=True))

    def __repr__(self) -> str:
        return f"Trace(thermo-optic phase of route {self._sampler.name!r}, rad)"


register_fields(_RouteTrace, ("_weights",))


@dataclasses.dataclass(frozen=True, eq=False)
class RoutePhase:
    """The thermo-optic phase along named routes through a 3D rise.

    One optical window's first-order weights
    swept along each route: exactly linear in the rise and in the
    window's thermo-optic coefficient, and differentiable with respect to
    both.

    Attributes:
        port: The window's wave port.
        mode: Which mode (1 = the most propagating).
        frequency: The frequency, Hz.
        n_eff: The window's unperturbed effective index, differentiable with
            the mode; complex on a lossy window.
        phase: Per route name, the extra phase delay along the route, rad
            (positive for a positive coefficient and rise); ``None`` without
            a rise; complex on a lossy window, its imaginary part the change
            of the field's gain along the route.
            ``P_pi = pi * steady.power / phase[name]`` (the real part on a
            lossy window).
        phase_per_length: Per route name, the phase per length at each
            station, rad/m (``None`` without a rise); complex on a lossy
            window.
        arc_length: Per route name, the stations' arc lengths, m (constants).
        length: Per route name, the route's length, m.
    """

    port: str
    mode: int
    frequency: float
    n_eff: jax.Array
    phase: dict[str, jax.Array] | None
    phase_per_length: dict[str, jax.Array] | None
    arc_length: dict[str, np.ndarray]
    length: dict[str, float]
    _traces: dict[str, _RouteTrace]

    def trace(self, name: str) -> Trace:
        """Route ``name``'s phase as a trace of a `gfem.TransientThermal` solve.

        A linear functional of the rise in rad (``phase[name]`` at each step);
        its weights depend on the mode, dn/dT and the route only.

        Raises:
            KeyError: No route of that name.
            NonDifferentiableError: The window's node coordinates are traced:
                the trace samples the rise at the section's points, which a
                transient solve cannot differentiate through.
        """
        if name not in self._traces:
            raise KeyError(
                f"route_phase has no route {name!r}: its routes are "
                f"{list(self._traces)}."
            )
        trace = self._traces[name]
        if is_traced(trace._sampler.corners):  # noqa: SLF001
            raise NonDifferentiableError(_TRACE_NODES.format(owner="RoutePhase"))
        return trace

    def __repr__(self) -> str:
        names = ", ".join(repr(n) for n in self._traces)
        return (
            f"RoutePhase(port {self.port!r}, mode {self.mode}, "
            f"{self.frequency:.6g} Hz, routes {names})"
        )


register_fields(
    RoutePhase,
    ("n_eff", "phase", "phase_per_length", "arc_length", "length", "_traces"),
)


def _fixed(value: Any, what: str) -> np.ndarray:
    if is_traced(value):
        raise TypeError(
            f"route_phase: {what} is traced: route points, up and spacing are fixed "
            "numbers, not differentiable inputs."
        )
    return np.asarray(value, float)


def _routes(routes: Any) -> dict[str, np.ndarray]:
    if not isinstance(routes, Mapping) or not routes:
        raise TypeError(
            "route_phase: routes must be a non-empty mapping of name to an (N, 3) "
            f"polyline in m, got {type(routes).__name__}."
        )
    out = {}
    for name, points in routes.items():
        if not isinstance(name, str):
            raise TypeError(f"route_phase: routes names must be str, got {name!r}.")
        p = _fixed(points, f"routes[{name!r}]")
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2:
            raise ValueError(
                f"route_phase: routes[{name!r}] must be an (N, 3) polyline in m with "
                f"N >= 2, got shape {p.shape}."
            )
        if not np.isfinite(p).all():
            raise ValueError(f"route_phase: routes[{name!r}] has non-finite points.")
        out[name] = p
    return out


def _window_corners(model: Model, faces: np.ndarray, port: str) -> Any:
    """``(n_tri, 3, 2)`` section x, y (m) of the window's section triangles.

    A JAX array of the (possibly traced) node coordinates when they are
    traced, a NumPy array otherwise.

    Raises:
        ValueError: The port's surface is not in a plane z = constant (read
            on the imported nodes when the nodes are traced).
    """
    mesh = model.mesh
    tri = np.asarray(mesh.triangles)[faces]
    traced = is_traced(mesh.nodes)
    plane = mesh.imported_nodes if traced else mesh.nodes
    xyz = np.asarray(plane, float)[tri]
    extent = np.ptp(xyz.reshape(-1, 3), axis=0)
    if extent[2] > 1e-9 * max(extent[0], extent[1]):
        raise ValueError(
            f"route_phase reads wave port {port!r}'s section in the window's own "
            "x and y (x to the left of travel, y along up, the station at the "
            "origin): its surface must lie in a plane z = constant, as a "
            "cross-section slab's front does."
        )
    if traced:
        return jnp.asarray(mesh.nodes)[tri][..., :2]
    return np.asarray(mesh.nodes, float)[tri][..., :2]


def route_phase(
    window: Model,
    rise: Field | None,
    *,
    routes: Mapping[str, Any],
    port: str | None = None,
    frequency: float | None = None,
    up: Any = (0.0, 0.0, 1.0),
    spacing: float = 0.5e-6,
    mode: int | PortModeResult | None = None,
) -> RoutePhase:
    r"""The thermo-optic phase along routes through a 3D temperature rise.

    Solves the mode of an optical window (a model of one isolated guide's
    cross-section with a wave port, ``port``) once, and sweeps its first-order
    weights along each route::

        phase = int sum_t k0 w_t (dn/dT)_t rise_t(s) ds

    ``w_t`` are `thermo_optic_shift`'s weights on the window's section
    triangles (unconjugated and complex on a lossy window, so that ``n_eff``
    and the phases are complex, :math:`e^{+i\omega t}`), the same everywhere
    (straight-guide weights, also in bends), and ``rise_t(s)`` is the
    quadrature mean of ``rise`` over triangle ``t`` placed at the station at
    arc length ``s``. Stations are spaced evenly along each polyline, ends
    included, at most ``spacing`` apart, and the integral is the trapezoid rule.

    The window lives in route-local coordinates: its section is its port's
    surface in a plane z = constant, read in its own x and y; at each station
    the section's origin sits on the route, x points to the left of travel
    (``up x tangent``) and y along ``up`` (made square to the route). The
    thermo-optic coefficient is the window's; the 3D model's is not read.

    Under `jax.grad` the phase differentiates with respect to the rise (the
    thermal inputs behind it) and the window's thermo-optic coefficient;
    the window's ``eps_r`` and ``mu_r`` (through the mode and :math:`n_{0,t}`)
    also differentiate, and so does the loss of a lossy window's regions. The
    window's node coordinates differentiate too (not on a lossy window, nor
    ``mu_r``): they move the section's triangles in the window's plane (the weights
    follow through the mode) and so place the window along the routes; a
    node moving out of the plane z = constant has no derivative. ``mode`` may be the
    `gfem.PortModeResult` of the window's mode (one frequency, not bent);
    ``port`` and ``frequency`` may then be left out. With a result, solve
    it with `gfem.solve` on the window, inside the differentiated function,
    to differentiate the window.

    Example:
        P_pi of a spiral and the phase of one pass::

            steady = gfem.solve(thermal, gfem.SteadyThermal(heat))
            route = gfem.route_phase(
                window,
                steady.rise,
                routes={"spiral": centreline, "pass": cut},
                port="core",
                frequency=299792458.0 / 1.55e-6,
            )
            p_pi = np.real(np.pi * steady.power / route.phase["spiral"])

    Args:
        window: The optical window model.
        rise: The temperature rise, a scalar `gfem.Field` on the 3D thermal
            mesh (``SteadyThermalResult.rise``), or ``None`` for the mode, the
            stations and `RoutePhase.trace` only.
        routes: Name to an ``(N, 3)`` polyline in m (the guide's reference
            line, at least two distinct points). Fixed numbers.
        port: The window's wave port; optional with a ``mode`` result.
        frequency: One frequency, Hz; optional with a ``mode`` result.
        up: The wafer normal (any length), a fixed vector.
        spacing: The largest station spacing, m.
        mode: Which mode (1 = the most propagating), ``None`` for the
            wave port's own, or the `gfem.PortModeResult` of that mode on
            ``window``.

    Returns:
        The phase per route: ``phase``, ``phase_per_length``,
        ``arc_length``, ``length``, ``n_eff`` and ``trace(name)``.

    Raises:
        TypeError: ``routes``, ``up`` or ``spacing`` is traced or malformed,
            ``rise`` is not a scalar `gfem.Field`, or ``port`` or
            ``frequency`` is missing with an int or ``None`` ``mode``.
        ValueError: ``port`` or ``frequency`` differs from the ``mode`` result's or
            the result has not one frequency, a route has fewer than two distinct
            points or a segment parallel to ``up`` (named), a placed window samples
            outside the rise's mesh or support (the route and the station's arc length
            named), the port's surface is not in a plane z = constant, no section
            element has a thermo_optic_coefficient, or a sequence of frequencies is
            given.
        NotImplementedError: A region with a coefficient is anisotropic or a
            density blend with a permittivity-law end, the rise is split across
            ranks, or ``mode`` is a bent result.
            A model with symmetry planes is refused.
        NonDifferentiableError: Under `jax.grad`, an ``eps_r`` or ``mu_r``
            with a ``mode`` result solved outside the differentiated function,
            or, on a lossy window, traced node coordinates or ``mu_r``.
    """
    refuse_planes(
        (window, rise, mode),
        "gfem.route_phase",
        "thermo-optics with symmetry planes",
    )
    _check_model(window, "route_phase")
    request = _request("route_phase", port, frequency, mode)
    port, f = request.port, request.frequency
    paths = _routes(routes)
    up_v = _fixed(up, "up")
    if up_v.shape != (3,) or not np.isfinite(up_v).all() or not up_v.any():
        raise ValueError(f"route_phase: up must be a nonzero 3-vector, got {up!r}.")
    step = float(_fixed(spacing, "spacing"))
    if not (math.isfinite(step) and step > 0):
        raise ValueError(f"route_phase: spacing must be > 0 m, got {spacing!r}.")
    if rise is not None:
        _check_rise(rise)
    faces, tets = _section(window, _wave_port(window, port))
    coefficients = _coefficients(window, port, tets, "route_phase", frequency=f)
    corners = _window_corners(window, faces, port)
    found, n_eff, weights, k0 = _mode_weights(
        window,
        port,
        f,
        request.mode,
        faces,
        owner="route_phase",
        lossy=_section_lossy(window, tets),
    )
    samplers = {}
    for name, points in paths.items():
        s, p, _, left, upward = _stations(name, points, step, up_v)
        h = np.diff(s)
        trapezoid = np.zeros(len(s))
        trapezoid[:-1] += h / 2
        trapezoid[1:] += h / 2
        samplers[name] = _RouteSampler(name, s, p, left, upward, trapezoid, corners)
    weights = k0 * weights * coefficients
    phase = per_length = None
    if rise is not None:
        phase, per_length = {}, {}
        for name, sampler in samplers.items():
            rho = jnp.reshape(sampler.sample(rise, total=False), sampler.shape)
            per_length[name] = rho @ weights
            phase[name] = jnp.sum(jnp.asarray(sampler.trapezoid) * per_length[name])
    return RoutePhase(
        port=port,
        mode=found,
        frequency=f,
        n_eff=n_eff,
        phase=phase,
        phase_per_length=per_length,
        arc_length={n: sp.arc_length for n, sp in samplers.items()},
        length={n: float(sp.arc_length[-1]) for n, sp in samplers.items()},
        _traces={
            n: _RouteTrace(_weights=weights, _sampler=sp) for n, sp in samplers.items()
        },
    )
