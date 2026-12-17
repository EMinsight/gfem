r"""`gfem.far_field`: the far-field amplitude and the IEEE 145 radiation outputs.

The amplitude is the reciprocity integral of `gfem._engine.far_field`
over the element layer just outside a side, a linear function of the field
coefficients and a closed-form function of the layer's node coordinates.
The radiated power is `gfem.power_flow`'s residual through the same side,
so the directivity integrates to :math:`4\pi` to the discretization of
:math:`U` alone. One host kernel computes both, behind gfem's gradient
wrapper (`gfem._adjoint.measure`):

- the field coefficients: differentiable (both outputs; through the cotangent
  carrier for a field of an adaptive sweep);
- the field's node coordinates: differentiable (both outputs; the radiated
  power through `power_flow`'s node pass);
- the heights of a layered background's planes (interfaces and ground):
  differentiable in the amplitude, through the test field's partial waves
  (`gfem._transfer_matrix.PartialWaves`), which the host kernel rebuilds on
  `jax.numpy` for the pullback; the radiated power does not read them. The
  checks that read their values (they match the mesh, and each layer element
  lies in one stack layer) run on the host kernel;
- ``omega``: read, not differentiable;
- the model's leaves: as `gfem.power_flow` reads them (a design in its
  layer raises; the far-field layer refuses a design before that).
"""

from __future__ import annotations

import dataclasses
import importlib
import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants as const

from gfem import _curved as curved
from gfem import _incident, _pml, _split
from gfem._adjoint.measure import measure
from gfem._background import Background, traced_planes
from gfem._checks import check_fixed, require_fixed_frequency
from gfem._dim2 import refuse_entry
from gfem._engine.input_kinds import (
    BACKGROUND_GROUND_KIND,
    BACKGROUND_INTERFACES_KIND,
    is_background_kind,
)
from gfem._field_kernels import (
    Role,
    RoleKernel,
    design_key,
    engine,
    field_inputs,
    field_role,
    model_inputs,
    rebuild,
)
from gfem._power_flow import _model_role, concrete_field, side_names
from gfem._pytree import register_fields
from gfem._sources import CURRENTS, DIPOLES, INCIDENT, POLARIZATION, PlaneWave
from gfem._transfer_matrix import GRAZING, StackWave, number
from gfem.errors import NonDifferentiableError
from gfem.mesh import Mesh

if TYPE_CHECKING:
    from gfem._engine.far_field import Layer
    from gfem._engine.power_flow import Surface
    from gfem._field import Field
    from gfem.model import Model
    from gfem.results import DrivenResult

__all__ = ["FarField", "far_field"]


@dataclasses.dataclass(frozen=True, eq=False)
class FarField:
    r"""The far field of one excitation on a grid of directions, per kept frequency.

    Under :math:`e^{+i\omega t}` the field far from the sources is
    :math:`E(r\hat r) \approx F(\hat r)\,e^{-ikr}/r`, with :math:`k` and
    :math:`\eta` of the exterior medium and the phase referred to the
    model's origin (`gfem.conventions`, Far fields). Over a layered
    background each direction reads the half-space it points into: the top
    layer for :math:`\hat r_z \ge 0`, the bottom one below. Every array has
    the kept frequencies first, then the broadcast shape of ``theta`` and
    ``phi``.

    Attributes:
        frequency: The kept frequencies of the column, Hz, ``(n_freq,)``.
        theta: The polar angles from :math:`+z`, rad.
        phi: The azimuths from :math:`+x`, rad.
        e_theta: :math:`F_\theta`, V (m times V/m).
        e_phi: :math:`F_\phi`, V.
        radiated_power: :math:`P_\mathrm{rad}`, W, ``(n_freq,)``: the power
            flowing out of the side, from the residual of the discrete
            equations (`gfem.power_flow`); over a layered background it also
            holds the guided power and what the stack's lossy layers absorb.
        accepted_power: :math:`P_\mathrm{acc}`, W, ``(n_freq,)``: a port's
            :math:`1 - |S_{ii}|^2` (1 W incident), a dipole's emitted power;
            ``None`` for an incident field.
        incident_power: :math:`P_\mathrm{inc}`, W, ``(n_freq,)``: a port's
            1 W, a dipole's emitted power (no mismatch); ``None`` for an
            incident field.
        incident_amplitude: :math:`|E_0|`, V/m, ``(n_freq,)``, of a
            `gfem.PlaneWave` column, ``None`` otherwise.
        impedance: :math:`\eta`, ohm, one per direction (the shape of the
            broadcast ``theta`` and ``phi``, no frequency axis): the wave
            impedance of the half-space :math:`\hat r` points into, the same
            everywhere on a homogeneous background.
    """

    frequency: tuple[float, ...]
    theta: Any
    phi: Any
    e_theta: jax.Array
    e_phi: jax.Array
    radiated_power: jax.Array
    accepted_power: jax.Array | None
    incident_power: jax.Array | None
    incident_amplitude: jax.Array | None
    impedance: np.ndarray
    _incident_impedance: float | None = dataclasses.field(default=None, repr=False)

    def _per_frequency(self, x: Any) -> Any:
        """``x`` of shape ``(n_freq,)`` broadcast against the direction grid."""
        return jnp.reshape(x, (-1,) + (1,) * (jnp.ndim(self.e_theta) - 1))

    @property
    def intensity(self) -> jax.Array:
        r"""The radiation intensity :math:`U = |F|^2 / (2\eta)`, W/sr.

        With :math:`\eta` of the half-space each direction points into.
        """
        return (jnp.abs(self.e_theta) ** 2 + jnp.abs(self.e_phi) ** 2) / (
            2 * self.impedance
        )

    @property
    def directivity(self) -> jax.Array:
        r"""The directivity :math:`D = 4\pi U / P_\mathrm{rad}`.

        :math:`P_\mathrm{rad}` is the power leaving the side through every
        channel, so over a stack that guides a wave (a slab, a grounded
        substrate) or absorbs one (a lossy layer)
        :math:`\oint D\,d\Omega = 4\pi P_\mathrm{sp}/P_\mathrm{rad}
        < 4\pi`, with :math:`P_\mathrm{sp} = \oint U\,d\Omega` the power
        radiated into space; on a homogeneous background, over a ground
        plane or over a lossless dielectric half-space it is :math:`4\pi`.
        """
        return 4 * math.pi * self.intensity / self._per_frequency(self.radiated_power)

    def _driven(self, what: str) -> tuple[jax.Array, jax.Array]:
        if self.accepted_power is None or self.incident_power is None:
            raise ValueError(
                f"The {what} is an antenna's (a port or a dipole column): an "
                "incident field's column has no accepted power; read rcs."
            )
        return self.accepted_power, self.incident_power

    @property
    def gain(self) -> jax.Array:
        r"""The gain :math:`G = 4\pi U / P_\mathrm{acc}` (IEEE 145)."""
        accepted, _ = self._driven("gain")
        return 4 * math.pi * self.intensity / self._per_frequency(accepted)

    @property
    def realized_gain(self) -> jax.Array:
        r"""The realized gain :math:`G_r = 4\pi U / P_\mathrm{inc}` (IEEE 145).

        :math:`4\pi U` for a port column, fed 1 W.
        """
        _, incident = self._driven("realized gain")
        return 4 * math.pi * self.intensity / self._per_frequency(incident)

    @property
    def radiation_efficiency(self) -> jax.Array:
        r""":math:`P_\mathrm{rad} / P_\mathrm{acc}`, ``(n_freq,)``.

        :math:`P_\mathrm{rad}` is the power leaving the side through every
        channel, so over a lossy stack the power the stack's layers absorb and
        the power a layer guides count as radiated: the ratio is the
        fraction of the accepted power that leaves the side, not the fraction
        that reaches space (that one is :math:`\oint U\,d\Omega /
        P_\mathrm{acc}`).
        """
        accepted, _ = self._driven("radiation efficiency")
        return self.radiated_power / accepted

    @property
    def e_right(self) -> jax.Array:
        r"""The right-hand circular component :math:`(F_\theta + iF_\phi)/\sqrt2`, V."""
        return (self.e_theta + 1j * self.e_phi) / math.sqrt(2)

    @property
    def e_left(self) -> jax.Array:
        r"""The left-hand circular component :math:`(F_\theta - iF_\phi)/\sqrt2`, V."""
        return (self.e_theta - 1j * self.e_phi) / math.sqrt(2)

    @property
    def axial_ratio(self) -> jax.Array:
        r"""The axial ratio :math:`(|F_R| + |F_L|)/\big||F_R| - |F_L|\big|`.

        1 for circular polarization, ``inf`` for linear.
        """
        r, left = jnp.abs(self.e_right), jnp.abs(self.e_left)
        return (r + left) / jnp.abs(r - left)

    @property
    def rcs(self) -> jax.Array:
        r"""The bistatic radar cross section :math:`4\pi U/I_\mathrm{inc}`, m².

        Of a `gfem.PlaneWave` column's scattered field, with
        :math:`I_\mathrm{inc} = |E_0|^2/(2\eta_\mathrm{in})` and
        :math:`\eta_\mathrm{in}` of the layer the wave comes from: a power
        ratio in every half-space, :math:`4\pi|F|^2/|E_0|^2` on a homogeneous
        background. :math:`\sigma/4\pi` is the differential scattering cross
        section.

        Raises:
            ValueError: The column is not a plane wave's.
        """
        if self.incident_amplitude is None:
            raise ValueError(
                "The radar cross section is a plane wave's (a gfem.PlaneWave "
                "column): it divides by the incident amplitude |E_0|; compute "
                "4 pi |F|^2 / |E_0|^2 for another incident field."
            )
        f2 = jnp.abs(self.e_theta) ** 2 + jnp.abs(self.e_phi) ** 2
        # the ratio of the incidence layer's impedance to the direction's: 1
        # where they are one medium
        ratio = (
            1.0
            if self._incident_impedance is None
            else self._incident_impedance / self.impedance
        )
        return (
            4 * math.pi * f2 * ratio / self._per_frequency(self.incident_amplitude) ** 2
        )

    def __repr__(self) -> str:
        shape = tuple(np.shape(self.e_theta))
        return f"FarField(frequency={self.frequency!r}, shape={shape})"


register_fields(
    FarField,
    (
        "theta",
        "phi",
        "e_theta",
        "e_phi",
        "radiated_power",
        "accepted_power",
        "incident_power",
        "incident_amplitude",
        "impedance",
    ),
    # a value of the model's layers, not of the excitation: it stays a host
    # array under jit and vmap, so it never takes a batch axis
    host_static=("impedance",),
)


def far_field(
    result: DrivenResult,
    name: str,
    theta: Any,
    phi: Any,
    *,
    model: Model,
    side: str | Sequence[str] | Callable[[np.ndarray], np.ndarray] | None = None,
) -> FarField:
    r"""The far field of one excitation on a grid of directions.

    The far-field amplitude :math:`F(\hat r) = \lim r\,e^{+ikr}E(r\hat r)`
    (V, phase referred to the model origin, :math:`k` of the exterior
    medium; `gfem.conventions`, Far fields) of a port, point dipole or
    incident-field column, for each of its kept frequencies, with the IEEE
    145 quantities built on it (`FarField`): radiation intensity, radiated
    power, directivity, gain, realized gain, radiation efficiency, circular
    components, axial ratio, and for a plane wave the bistatic radar cross
    section of its scattered field.

    The amplitude is a reciprocity integral over the element layer just
    outside ``side``, with :math:`\chi` the side's P1 indicator and
    :math:`w = \hat q\,e^{ik\hat r\cdot r}` the plane wave arriving from
    :math:`\hat r`:

    .. math::

        \hat q\cdot F(\hat r) = \frac{1}{4\pi}\int \Big[
            E\cdot(\nabla\chi\times\nabla\times w)
            + (\nabla\times E)\cdot(\nabla\chi\times w)\Big]\,dV,

    the Stratton-Chu surface integral averaged over the layer: no surface,
    normals or face traces, and the field is read inside elements. The
    radiated power is `power_flow`'s residual through the same side, exact
    for the solved field. A flat PEC or PMC exterior face that the layer
    meets is a ground plane: the test field gets its mirror image, so the
    far field is that of the sources and their images, in the half-space
    above the plane only.

    With declared symmetry planes (`gfem.SymmetryPlane`) the field of the
    meshed part continues on the far side of each plane. The test field is
    summed over the :math:`2^n` reflections of the :math:`n` planes (and of
    a ground plane, which joins them), each image reflected as a vector and
    weighted by :math:`\sigma_g`, the product of its planes' signs
    (:math:`-1` for a PEC plane, :math:`+1` for a PMC one). The amplitude
    is then the full device's in every direction (the planes do not limit
    the half-space), and :math:`P_\mathrm{rad}` is :math:`2^n` times the
    meshed part's flux, so the directivity, gain and efficiency are the full
    device's.

    Over a background with several layers (a lossless half-space, a finite,
    possibly lossy, stack, a stack over a PEC ground plane declared as
    ``Background(ground=...)``) the test field :math:`w` is the stack's own
    total field for the plane wave arriving from :math:`\hat r`, incident,
    reflected and transmitted waves in every layer, and each layer element
    weighs its :math:`1/\mu_r`; no image is added, the field meets the wall.
    :math:`F` is defined with the :math:`k` of the half-space :math:`\hat r`
    points into, and is exactly zero on the stack's horizon
    (:math:`|\hat r_z| \le 10^{-12}`), where what remains is guided and
    lateral power. :math:`P_\mathrm{rad}` counts every channel, guided
    power and the power the stack's lossy finite layers absorb included (see
    `FarField.directivity`). The finite layers may be lossy (``tan_delta``,
    ``conductivity``); the half-spaces the directions point into may not,
    as a lossy half-space has no far field.

    On a split model (planes declared ``"both"``) the amplitude and the
    radiated power are summed over the parity parts of the result, each read
    on its sector, and every derived output (intensity, directivity, gain,
    efficiency) comes from the summed amplitude, so the parts' cross terms
    are kept: the full device's pattern, not the sum of the parts' patterns.

    On a result of a distributed solve it is a collective call: every rank
    calls it and gets the same far field.

    Example:
        The pattern of a dipole on a 2° grid::

            theta = np.radians(np.arange(0, 181, 2))[:, None]
            phi = np.radians(np.arange(0, 360, 2))[None, :]
            ff = gfem.far_field(result, "d", theta, phi, model=model)
            ff.directivity[0]  # (91, 180)

    Args:
        result: A `gfem.DrivenResult` that kept the column's fields
            (``Driven(..., keep_fields=...)``).
        name: The excited port or the source whose far field to read.
        theta: Polar angles from :math:`+z`, rad (fixed numbers).
        phi: Azimuths from :math:`+x`, rad, broadcast against ``theta``.
        model: The model the result was solved on, with its background as
            the exterior medium (``Model(background=...)``).
        side: ``None`` (the default): every physical element with no vertex
            on the perfectly matched layer or an `gfem.Absorbing` face, so
            the layer read is the one touching the truncation. Or volume
            region names, or a predicate ``inside(centroids) -> bool`` on the
            element centroids (m), as for `power_flow`; the side must hold
            every source, port, sheet and scatterer, one element clear of
            its outside layer.

    Returns:
        A `FarField`; its arrays are ``(n_freq, *shape)`` with ``shape`` the
        broadcast shape of ``theta`` and ``phi``.

    Raises:
        NonDifferentiableError: The result's frequencies are computed inside `jax.jit`,
            `jax.vmap` or `jax.grad`; close over the frequency (pass a concrete one to
            `gfem.Driven`), or index the kept fields by row.
        TypeError: ``result`` or ``model`` is of the wrong type, or ``side``
            is neither names, a predicate nor ``None``; or the side is a
            predicate and the node coordinates are computed inside `jax.jit`
            or `jax.vmap` (name the regions, or call outside `jax.jit`).
        KeyError: ``name`` is neither an excited port nor a source.
        RegionNotFoundError: A named region does not exist.
        ValueError: No field of ``name`` was kept, or ``name`` is a dipole of
            a ``Driven(source_fields=False)`` solve, whose field was not
            solved; the model has no background, no PML layer and no
            `gfem.Absorbing` face, or `gfem.Periodic` pairs; ``theta`` and
            ``phi`` do not broadcast or are not finite; the side selects nothing
            or everything; its outside layer is not the exterior medium (another
            material, a `gfem.MaterialField`, the perfectly matched layer); a dipole,
            port, sheet, wall or scatterer is in that layer or outside the
            side; the layer meets a boundary of the solve domain that is not
            one flat PEC or PMC ground plane (also over a layered
            background: a mixed or non-flat wall, an absorbing face); a
            direction points below the ground plane; over a layered
            background, an element of the layer that is not the stack's layer
            at its height (the message names the region, the layer and its
            :math:`z` range), or a horizontal PEC face under the stack that
            ``Background(ground=...)`` does not declare.
        NotImplementedError: Symmetry planes over a layered background
            (mesh the whole device); a ground plane that is not perpendicular
            to a declared plane; a lossy background or a lossy half-space of a
            layered one; over a layered background, a flat PMC wall or a flat PEC
            wall that is not the stack's ground plane; ``name`` is a
            `gfem.PolarizationSource`.
        NonDifferentiableError: ``theta`` or ``phi`` is traced; and, while
            `jax.grad` traces it, the field's ``omega`` or a design in
            `power_flow`'s layer; and the node coordinates of an incident
            column on a result of a distributed solve. Every output is
            differentiable in the node coordinates on one process, and in
            the heights of a layered background's planes (the interfaces and
            the ground plane: build the background from the parameter that
            moves the mesh nodes, as in `gfem.cross_sections`), on one
            process: a result of a distributed solve raises for them. A
            traced ground plane of a single-medium background raises (only a
            layered background's planes are differentiated). While the planes
            are traced, the checks that read their values (the stack matches
            the mesh, each layer element lies in one layer, the wall is the
            ground plane) run on the host: under `jax.grad` their error is
            raised as it is (`ValueError` or `NotImplementedError`); under
            `jax.jit` it reaches the caller wrapped by JAX's runtime error,
            with the same message.
    """
    from gfem.model import Model
    from gfem.results import DrivenResult

    refuse_entry(getattr(model, "mesh", None), "far_field")
    if not isinstance(result, DrivenResult):
        raise TypeError(
            f"far_field needs a gfem.DrivenResult, got {type(result).__name__}."
        )
    if not isinstance(model, Model):
        raise TypeError(
            f"far_field needs model= a gfem.Model, got {type(model).__name__}."
        )
    require_fixed_frequency(result.s.frequency, "far_field")
    theta_b, phi_b = _angles(theta, phi)
    names = side_names(side, "far_field", default="the layer touching the truncation")
    source = result.sources.get(name)
    if source is None and name not in result.s.excited:
        columns = ", ".join(map(repr, result._excitations)) or "none"  # noqa: SLF001
        raise KeyError(
            f"{name!r} is neither an excited port nor a source of the result; its "
            f"columns are {columns}."
        )
    result._refuse_unsolved_source(  # noqa: SLF001
        name, "so it has no far field"
    )
    if isinstance(source, POLARIZATION):
        raise NotImplementedError(
            f"The far field of the PolarizationSource {name!r} is not supported "
            "in this version: read its port waves, result.port_wave(port, name), "
            "or the emitted power, result.emitted_power[name]."
        )
    background = model.background
    if background is None:
        raise ValueError(
            "far_field reads the exterior medium from the model's background: "
            "give Model(background=gfem.Material(...)), the medium the field "
            "radiates into."
        )
    frequencies = [f for f, c in result.kept if c == name]
    if not frequencies:
        raise ValueError(
            f"No field of {name!r} was kept: solve with Driven(..., "
            "keep_fields=True) to read its far field."
        )
    incident = isinstance(source, INCIDENT)
    part = "scattered" if incident else "total"
    fields = [result.e_field(f, name, part=part) for f in frequencies]
    # one basis for every part and frequency: the angles ride with it, the
    # stack's waves are solved by them
    rhat, that, phat = engine("far_field").directions(
        theta_b.reshape(-1), phi_b.reshape(-1)
    )
    basis = (rhat, that, phat, theta_b.reshape(-1), phi_b.reshape(-1))
    layers: dict[int, tuple[Layer, Surface, Callable[..., Layer]]] = {}

    def read(part: Field, *, model: Model) -> tuple[jax.Array, jax.Array]:
        # the layer and its surface depend on the sector's model only: a part
        # of each frequency shares them
        if id(model) not in layers:
            layers[id(model)] = _exterior(
                part, model, names, background, incident=incident, rhat=rhat
            )
        layer, where, resolve = layers[id(model)]
        return _measure(part, model, layer, where, basis, resolve=resolve)

    amplitude = []
    power = []
    for field in fields:
        # amplitude and radiated power of a split result add over its parity
        # parts, each read on its sector (a plain result is one part)
        a, p = _split.summed(read, field, model)
        amplitude.append(a)
        power.append(p)
    # a homogeneous exterior: every sector's layer has the first one's impedance
    layer = next(iter(layers.values()))[0]
    amp = jnp.stack(amplitude)  # (n_freq, n_dir, 2)
    shape = (len(fields), *theta_b.shape)
    accepted, offered, e0 = _normalization(result, name, source, frequencies)
    eta = layer.impedance(rhat).reshape(theta_b.shape)
    eta_in = _incidence_impedance(layer, source, background)
    return FarField(
        frequency=tuple(float(f) for f in frequencies),
        theta=theta_b,
        phi=phi_b,
        e_theta=amp[..., 0].reshape(shape),
        e_phi=amp[..., 1].reshape(shape),
        # the meshed part's flux is 2^-n of the full device's (the images
        # radiate the same power)
        radiated_power=2 ** len(model.symmetry_planes) * jnp.stack(power),
        accepted_power=accepted,
        incident_power=offered,
        incident_amplitude=e0,
        impedance=eta,
        _incident_impedance=eta_in,
    )


def _exterior(
    part: Field,
    model: Model,
    names: Any,
    background: Any,
    *,
    incident: bool,
    rhat: np.ndarray,
) -> tuple[Layer, Surface, Callable[..., Layer]]:
    """The far-field layer of ``part`` on ``model``, its surface and its resolver.

    With traced stack planes the layer is the one the planes do not touch
    (its elements, medium and surface): the resolver ``(field, model,
    background) -> Layer`` is what the host kernel calls on the concrete
    planes, to match them with the mesh and to read each element's layer.
    """
    concrete = concrete_field(part)
    # the kernel rebuilds field and model from one node input: compare them here
    importlib.import_module("gfem._engine.power_flow").check_nodes_at_values(
        part, model
    )

    def resolve(field: Field, model: Model, background: Any) -> Layer:
        return engine("far_field").exterior_layer(
            field,
            model,
            names,
            background,
            nodes=np.asarray(field.mesh.nodes),
            incident=incident,
        )

    layer = resolve(concrete, model, background)
    if traced_planes(background):
        if layer.stack is None:
            raise NonDifferentiableError(
                "far_field reads the ground plane of a single-medium "
                "background as a fixed number (the image of the wall is "
                "placed at the mesh's own face): it is traced here. Close "
                "over its value, or give a layered background (two layers or "
                "more), whose ground plane gfem differentiates."
            )
        # the kernel holds the layer across calls: it keeps the stack's shape,
        # not the tracers (the host kernel resolves the planes' values itself)
        layer = dataclasses.replace(layer, stack=_stripped(layer.stack))
    curved.refuse_tets(
        model.mesh,
        "far_field",
        layer.tetrahedra,
        "The far-field layer of gfem.far_field",
    )
    pf = importlib.import_module("gfem._engine.power_flow")
    where = pf.surface_of(concrete, layer.inside, model)
    # a declared plane is no wall of the device: every direction is allowed.
    # A traced ground plane is matched with the wall on the host, which raises
    # for a wall that is not the ground first: only a horizontal wall is the
    # ground's candidate here
    if layer.ground is not None and (
        not traced_planes(background) or engine("far_field").is_horizontal(layer.ground)
    ):
        _check_half_space(rhat, layer.ground)
    return layer, where, resolve


def _stripped(stack: Background) -> Background:
    """``stack`` with concrete planes (increasing numbers) in place of traced ones."""
    interfaces = np.arange(len(stack.interfaces), dtype=float)
    return Background(
        stack.layers,
        interfaces=interfaces,
        ground=None if stack.ground is None else -1.0,
    )


#: Why the planes' gradient is refused on a result of a distributed solve.
_PLANES_UNDER_RANKS = (
    "gfem does not differentiate far_field by the background stack's planes "
    "on a result of a distributed solve (under MPI ranks) in this version. "
    "Run the gradient on one process, or keep the planes fixed "
    "(jax.lax.stop_gradient)"
)


def _incidence_impedance(layer: Layer, source: Any, background: Any) -> float | None:
    """The impedance of the layer a plane wave comes from, ohm (else ``None``)."""
    if not isinstance(source, PlaneWave):
        return None
    if layer.stack is None:  # one medium
        return float(layer.impedance(np.zeros((1, 3)))[0])
    return _incident.impedance_of(_incident.incidence_material(source, background))


def _angles(theta: Any, phi: Any) -> tuple[np.ndarray, np.ndarray]:
    """``theta`` and ``phi`` broadcast together, checked."""
    check_fixed(theta, "far_field's theta must be fixed numbers")
    check_fixed(phi, "far_field's phi must be fixed numbers")
    try:
        theta_b, phi_b = np.broadcast_arrays(
            np.asarray(theta, float), np.asarray(phi, float)
        )
    except ValueError:
        raise ValueError(
            f"far_field's theta {np.shape(theta)} and phi {np.shape(phi)} do not "
            "broadcast together."
        ) from None
    if not (np.isfinite(theta_b).all() and np.isfinite(phi_b).all()):
        raise ValueError("far_field's theta and phi must be finite, in rad.")
    return theta_b, phi_b


def _check_half_space(rhat: np.ndarray, ground: Any) -> None:
    """Raise for a direction below the ground plane."""
    below = rhat @ ground.normal < -1e-12
    if below.any():
        k = int(np.flatnonzero(below)[0])
        raise ValueError(
            f"The model ends on a {ground.kind} ground plane (normal "
            f"{tuple(np.round(ground.normal, 12))} into the domain), and the far "
            f"field exists on its side only, but direction {tuple(rhat[k])} points "
            "below it: give theta and phi in the half-space above the plane."
        )


def _normalization(
    result: DrivenResult, name: str, source: Any, frequencies: list[float]
) -> tuple[Any, Any, Any]:
    """``(P_acc, P_inc, |E_0|)`` of the column at the kept frequencies."""
    rows = [
        int(np.argmin(np.abs(np.asarray(result.frequency) - f))) for f in frequencies
    ]
    if source is None:  # a port fed 1 W
        s = result.s[name, name]
        accepted = 1.0 - jnp.abs(jnp.asarray(s)[np.asarray(rows)]) ** 2
        return accepted, jnp.ones(len(rows)), None
    if isinstance(source, (*DIPOLES, *CURRENTS)):
        emitted = jnp.asarray(result.emitted_power[name])[np.asarray(rows)]
        return emitted, emitted, None
    peak = _incident.amplitude(source)
    return None, None, None if peak is None else jnp.full(len(rows), peak)


def _measure(
    field: Field,
    model: Model,
    layer: Layer,
    where: Surface,
    basis: tuple[np.ndarray, ...],
    *,
    resolve: Callable[..., Layer] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """``(amplitude (n_dir, 2), radiated power)`` of one field."""
    inputs: dict[str, Any] = {}
    roles: dict[str, Role] = {}
    field_def = field_inputs(
        field,
        inputs,
        roles,
        lambda name: field_role(
            name,
            field,
            nodes=None,
        ),
    )
    stacked = layer.stack is not None

    def model_role(kind: tuple) -> Role:
        if kind[0] == "nodes":
            return Role("read", None, "the mesh node coordinates (model.mesh.nodes)")
        if stacked and is_background_kind(kind):
            # the test field's partial waves are functions of the planes
            return Role(
                "read",
                None if field._communicator is None else _PLANES_UNDER_RANKS,  # noqa: SLF001
                "the heights of the background stack's planes",
            )
        return _model_role(kind, model, where)

    model_def, kinds = model_inputs(model, inputs, roles, model_role)
    kernel = _FarFieldKernel(
        comm=field._communicator,  # noqa: SLF001
        roles=roles,
        field_def=field_def,
        model_def=model_def,
        topology=field.mesh._topology,  # noqa: SLF001
        layer=layer,
        where=where,
        order=field.order,
        basis=basis,
        resolve=resolve if traced_planes(model.background) else None,
        planes={name: kind for name, kind in kinds.items() if is_background_kind(kind)},
    )
    out = measure(kernel, inputs)
    return out["amplitude"], out["power"]


class _FarFieldKernel(RoleKernel):
    """The far-field amplitude and the radiated power of one field.

    Under ranks (``comm``) a collective host call: the coefficients are a
    rank's piece; the field at the layer's quadrature points is gathered by the
    probe, so every rank sums the same amplitude, and the radiated power is the
    flux's pairing, reduced and broadcast. The coefficients' cotangent is a
    rank's part of a load.
    """

    name = "gfem.far_field"
    pieces = frozenset({"coefficients"})
    # the checks that read traced planes run on the host: their error is the user's
    surface_errors = True

    def __init__(
        self,
        *,
        comm: Any,
        roles: dict[str, Role],
        field_def: tuple[Any, tuple[str, ...]],
        model_def: tuple[Any, tuple[str, ...]],
        topology: Any,
        layer: Layer,
        where: Surface,
        order: int,
        basis: tuple[np.ndarray, ...],
        resolve: Callable[..., Layer] | None = None,
        planes: dict[str, tuple] | None = None,
    ) -> None:
        self.comm = comm
        self.roles = roles
        self.field_def = field_def
        self.model_def = model_def
        self.topology = topology
        self.layer = layer
        self.where = where
        self.order = order
        self.basis = basis
        # the model's stack planes among the inputs, by kind; with ``resolve``
        # (traced planes) the layer is rebuilt on the host from their values
        self.resolve = resolve
        self.planes = planes or {}
        self._resolved: tuple[bytes, Layer] | None = None
        self.output_specs = {
            "amplitude": jax.ShapeDtypeStruct((len(basis[0]), 2), jnp.complex128),
            "power": jax.ShapeDtypeStruct((), jnp.float64),
        }
        self._flux: tuple[bytes, Any] | None = None

    # --- host -------------------------------------------------------------------

    def _probe(self, nodes: np.ndarray, field: Field) -> Any:
        from gfem._engine import probe
        from gfem._probe import layout

        ff = engine("far_field")
        bary, _ = ff.rule(self.order)
        mesh = Mesh(nodes, self.topology)
        located = ff.located(self.layer, bary)
        return probe.probe(mesh, layout(field), located, self.comm)

    def _flux_of(
        self, values: dict[str, np.ndarray], model: Model, field: Field
    ) -> Any:
        pf = importlib.import_module("gfem._engine.power_flow")
        key = design_key(values, self.model_def[1])
        if self._flux is None or self._flux[0] != key:
            stretch = _pml.field_stretch(model, field)
            flux = pf.build(
                self.order, model, self.where, stretch=stretch, comm=self.comm
            )
            self._flux = (key, flux)
        return self._flux[1]

    def _layer_at(
        self, values: dict[str, np.ndarray], field: Field, model: Model
    ) -> Layer:
        """The layer at the values: with traced planes, matched with the mesh here."""
        if self.resolve is None:
            return self.layer
        key = b"".join(
            np.ascontiguousarray(values[n]).tobytes() for n in ("nodes", *self.planes)
        )
        if self._resolved is None or self._resolved[0] != key:
            layer = self.resolve(field, model, model.background)
            if layer.ground is not None:
                _check_half_space(self.basis[0], layer.ground)
            self._resolved = (key, layer)
        return self._resolved[1]

    def _function(
        self, nodes: np.ndarray, omega: float, layer: Layer
    ) -> tuple[Callable[..., Any], np.ndarray]:
        """``(F(corners, E, curl E[, planes]) -> (n_dir, 2), corners at the nodes)``.

        Over a stack ``planes`` is the vector of the interfaces' heights then
        the ground plane's, which the amplitude is differentiable in; the
        default is the layer's own.
        """
        ff = engine("far_field")
        mesh = Mesh(nodes, self.topology)
        corners0 = ff.corners(mesh, self.layer, nodes)
        chi = ff.chi_corners(mesh, self.layer)
        bary, weights = ff.rule(self.order)
        rhat, that, phat = self.basis[:3]
        k = omega / const.c * layer.index
        if layer.stack is not None:
            return self._stack_function(ff, omega, corners0, chi, layer), corners0

        def function(corners: Any, e: Any, curl: Any) -> Any:
            e_ref, c_ref = ff.reference_values(corners0, e, curl)
            v = ff.amplitudes(
                corners,
                e_ref,
                c_ref,
                chi=chi,
                bary=bary,
                weights=weights,
                rhat=rhat,
                k=k,
                ground=layer.ground,
                planes=layer.planes,
            )
            v = v / (4 * math.pi)
            return jnp.stack(
                [jnp.sum(v * that, axis=1), jnp.sum(v * phat, axis=1)], axis=1
            )

        return function, corners0

    def _stack_function(
        self,
        ff: Any,
        omega: float,
        corners0: np.ndarray,
        chi: np.ndarray,
        layer: Layer,
    ) -> Callable[..., Any]:
        r"""``F(corners, E, curl E[, planes]) -> (n_dir, 2)`` over the stack.

        A direction at grazing (:math:`|\hat r_z| \le 10^{-12}`) is the
        zero its limit is: assigned, not solved. Given ``planes`` (the
        interfaces' heights, then the ground's), the partial waves are
        rebuilt from them on `jax.numpy`, so that the amplitude is
        differentiable in the heights; without, they are the stack's own, in
        NumPy.
        """
        stack = layer.stack
        assert stack is not None  # noqa: S101 - the caller's branch
        theta, phi = self.basis[3:]
        n_dir = len(theta)
        keep = np.flatnonzero(np.abs(self.basis[0][:, 2]) > GRAZING)
        bary, weights = ff.rule(self.order)
        waves = (
            StackWave.partial_waves(
                stack, omega / (2 * math.pi), theta[keep], phi[keep]
            )
            if len(keep)
            else None
        )
        mu = np.array([number(m.mu_r) for m in stack.layers])

        count = len(stack.interfaces)

        def waves_at(planes: Any) -> Any:
            moved = Background(
                stack.layers,
                interfaces=planes[:count],
                ground=None if stack.ground is None else planes[count],
            )
            return StackWave.partial_waves(
                moved, omega / (2 * math.pi), theta[keep], phi[keep], xp=jnp
            )

        def function(corners: Any, e: Any, curl: Any, planes: Any = None) -> Any:
            out = jnp.zeros((n_dir, 2), complex)
            if waves is None:
                return out
            e_ref, c_ref = ff.reference_values(corners0, e, curl)
            v = ff.stack_amplitudes(
                corners,
                e_ref,
                c_ref,
                chi=chi,
                bary=bary,
                weights=weights,
                waves=waves if planes is None else waves_at(planes),
                layer_of=layer.layer_of,
                mu=mu,
            )
            return out.at[keep].set(v / (4 * math.pi))

        return function

    def forward(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        field, model = (
            rebuild(self.field_def, values),
            rebuild(self.model_def, values),
        )
        pf = importlib.import_module("gfem._engine.power_flow")
        pf.check_nodes(field, model)
        nodes = np.asarray(values["nodes"], float)
        omega = float(np.asarray(values["omega"]).real)
        e = np.asarray(values["coefficients"])
        flux = self._flux_of(values, model, field)
        local = pf.local_coefficients(e, flux.op, self.comm)
        pf.check_size(local, flux.op, self.order)
        prb = self._probe(nodes, field)
        ev = prb.values(e)[0]
        cv = prb.values(e, curl=True)[0]
        function, corners = self._function(
            nodes, omega, self._layer_at(values, field, model)
        )
        amplitude = np.asarray(function(corners, ev, cv))
        return {"amplitude": amplitude, "power": np.asarray(flux.power(local, omega))}

    def _heights(self, values: dict[str, np.ndarray]) -> np.ndarray:
        """The interfaces' heights then the ground's, the stack function's planes."""
        parts = []
        for name, kind in self.planes.items():
            if kind == BACKGROUND_INTERFACES_KIND:
                parts.insert(0, np.asarray(values[name], float).reshape(-1))
            else:
                parts.append(np.asarray(values[name], float).reshape(-1))
        return np.concatenate(parts)

    def _plane_cotangents(
        self, out: dict[str, np.ndarray], wanted: list[str], grad: np.ndarray
    ) -> None:
        """Split the planes' cotangent (`_heights` order) into the wanted inputs."""
        count = grad.size - (BACKGROUND_GROUND_KIND in self.planes.values())
        for name in wanted:
            if self.planes[name] == BACKGROUND_INTERFACES_KIND:
                out[name] = out[name] + grad[:count].reshape(np.shape(out[name]))
            else:
                out[name] = out[name] + grad[count:].reshape(np.shape(out[name]))

    def backward(
        self,
        values: dict[str, np.ndarray],
        cotangents: dict[str, np.ndarray],
        wanted: tuple[str, ...],
    ) -> dict[str, np.ndarray]:
        field, model = (
            rebuild(self.field_def, values),
            rebuild(self.model_def, values),
        )
        positions = np.asarray(values["nodes"], float)
        omega = float(np.asarray(values["omega"]).real)
        e = np.asarray(values["coefficients"])
        out: dict[str, np.ndarray] = {}
        for name in wanted:
            out[name] = np.zeros_like(values[name])
        nodes = [n for n in wanted if n == "nodes" or n.startswith("model.mesh")]
        planes = [n for n in wanted if n in self.planes]
        # the field's and the model's nodes are one position (the host refuses
        # others): the gradient goes to the first wanted
        grad = np.zeros(np.shape(values["nodes"]))
        ct_a = cotangents.get("amplitude")
        if ct_a is not None and ("coefficients" in wanted or nodes or planes):
            prb = self._probe(positions, field)
            ev = prb.values(e)[0]
            cv = prb.values(e, curl=True)[0]
            layer = self._layer_at(values, field, model)
            function, corners = self._function(positions, omega, layer)
            if planes and layer.stack is not None:
                heights = self._heights(values)
                _, pull = jax.vjp(function, corners, ev, cv, jnp.asarray(heights))
                g_corners, g_e, g_c, g_planes = (
                    np.asarray(g) for g in pull(jnp.asarray(ct_a))
                )
                self._plane_cotangents(out, planes, np.real(g_planes))
            else:
                _, pull = jax.vjp(function, corners, ev, cv)
                g_corners, g_e, g_c = (np.asarray(g) for g in pull(jnp.asarray(ct_a)))
            if "coefficients" in wanted:
                g = prb.transpose(g_e[None]) + prb.transpose(g_c[None], curl=True)
                out["coefficients"] = out["coefficients"] + g[0]
            if nodes:
                tets = np.asarray(Mesh(positions, self.topology).tetrahedra)
                np.add.at(grad, tets[self.layer.tetrahedra], np.real(g_corners))
        ct_p = cotangents.get("power")
        if ct_p is not None and ("coefficients" in wanted or nodes):
            pf = importlib.import_module("gfem._engine.power_flow")
            flux = self._flux_of(values, model, field)
            local = pf.local_coefficients(e, flux.op, self.comm)
            if "coefficients" in wanted:
                # a rank's piece is padded: the pullback fills its first entries
                g = float(ct_p) * flux.pullback(local, omega)
                out["coefficients"][: len(g)] += g
            if nodes:
                grad += float(ct_p) * pf.node_pullback(
                    flux,
                    model,
                    local,
                    omega,
                    elements=self.where.layer,
                    faces=self.where.faces,
                    comm=self.comm,
                )
        if nodes:
            out[nodes[0]] = grad.reshape(np.shape(values[nodes[0]]))
        unknown = [
            n
            for n in wanted
            if n not in ("coefficients", "nodes", *self.planes)
            and not n.startswith("model.mesh")
        ]
        if unknown:  # the measure wrapper raised for the others
            raise NotImplementedError(f"no far-field gradient for {unknown}")
        return out
