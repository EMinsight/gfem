r"""Incident fields as host values: a source in its background stack.

An incident-field column (`gfem.PlaneWave`, `gfem.GaussianBeam`,
`gfem.LaguerreGaussianBeam`, `gfem.BesselBeam`, `gfem.IncidentField`,
`gfem.TabulatedIncidentField`) enters a driven solve through its electric
field at points (`values`), evaluated on the host as NumPy values; the
magnetic field a wall check reads comes from the same values by central
differences (`magnetic`). A kept field of such a
column carries an `IncidentPart`, from which its incident and scattered
parts are rebuilt on demand rather than stored.

Under :math:`e^{+i\omega t}` a plane wave in a homogeneous, lossless,
isotropic background of relative permittivity :math:`\varepsilon_r` and
permeability :math:`\mu_r` is

.. math::

    E(r) = E_0\,\hat e\,e^{-i k \hat k\cdot r},
    \qquad k = \frac{\omega}{c}\sqrt{\varepsilon_r\mu_r},

with :math:`\hat e` the unit polarization vector of
`gfem._sources.polarization_vector`. In a stack of several layers, or over
a ground plane, it is the transfer matrix's field
(`gfem._transfer_matrix.StackWave`).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.constants as const

from gfem import _beam, _bessel, _vortex
from gfem._background import Background, lossless
from gfem._materials import Material
from gfem._pytree import register_fields
from gfem._sources import (
    BesselBeam,
    GaussianBeam,
    IncidentField,
    LaguerreGaussianBeam,
    PlaneWave,
    TabulatedIncidentField,
    polarization_vector,
    propagation_basis,
)
from gfem._transfer_matrix import StackWave, incidence_layer, layer_index, number

__all__ = [
    "INCIDENT_KINDS",
    "IncidentKind",
    "IncidentPart",
    "amplitude",
    "background_material",
    "check_frequency",
    "check_solvable",
    "field_and_curl",
    "impedance",
    "impedance_at",
    "impedance_of",
    "incidence_material",
    "intensity",
    "jacobian",
    "kind_of",
    "layered",
    "magnetic",
    "parameter_cotangent",
    "values",
    "wavenumber",
]

#: The central-difference step of `magnetic`, times the wavelength over
#: :math:`2\pi`: its truncation error is about :math:`(k\delta)^2 / 6`, far
#: below the wall check's :math:`10^{-3}`, and its round-off stays near
#: :math:`10^{-12}`.
_STEP = 1e-4

#: The step of `jacobian`'s fourth-order differences of a user function,
#: times the wavelength over :math:`2\pi`: the truncation is about
#: :math:`(k\delta)^4/30 = 3\times10^{-14}` of the derivative and the
#: round-off :math:`10^{-16}/(k\delta) = 10^{-13}`.
_STEP_FUNCTION = 1e-3

Incident = (
    PlaneWave
    | GaussianBeam
    | LaguerreGaussianBeam
    | BesselBeam
    | IncidentField
    | TabulatedIncidentField
)


@dataclasses.dataclass(frozen=True)
class IncidentPart:
    """What a kept field of an incident column needs to rebuild its incident part.

    The incident part is the moment interpolant of the source's field on
    the field's own space, set to zero in the perfectly matched layer: the
    field there is the scattered field (`gfem.conventions`, Incident
    fields). It is evaluated again each time it is read, never stored.

    The stack is a leaf of the part, as the field's coefficients are: its
    planes are the solved model's, traced under a transformation of them, and
    a part returned from `jax.jit` holds them as concrete arrays. The source,
    the layer's regions and the flag are static.

    Attributes:
        source: The incident source.
        background: The solved model's background stack.
        layers: The perfectly matched layer's regions, where the incident
            part is zero.
        is_incident: The field is the incident part itself
            (``e_field(..., part="incident")``), not the total field.
    """

    source: Incident
    background: Background
    layers: tuple[str, ...] = ()
    is_incident: bool = False


# the source is a child: an IncidentField's parameters are leaves that `jax.grad`
# traces (every other kind is a static node without leaves)
register_fields(IncidentPart, ("background", "source"))


def layered(background: Background) -> bool:
    """Whether the stack has several layers or a ground plane."""
    return len(background.layers) > 1 or background.ground is not None


def background_material(background: Background) -> Any:
    """The one layer of a homogeneous background.

    Raises:
        NotImplementedError: The background has several layers or a ground
            plane.
    """
    if layered(background):
        raise NotImplementedError(
            "This measurement of an incident field in a layered background "
            "(several layers or a ground plane) is not made in this gfem "
            "version; give a homogeneous background, "
            "Model(background=gfem.Material(...))."
        )
    return background.layers[0]


def incidence_material(source: PlaneWave, background: Background) -> Material:
    """The layer ``source`` comes from (the incidence layer)."""
    return background.layers[incidence_layer(background, source.theta)]


def check_solvable(source: Incident, background: Background) -> None:
    """Raise if this version cannot solve ``source`` in ``background``.

    Raises:
        NotImplementedError: A `gfem.PlaneWave` from a lossy layer, or a
            `gfem.GaussianBeam` in a layered or lossy background.
        ValueError: A `gfem.PlaneWave` at grazing incidence on a layered
            background, or from below its ground plane.
    """
    kind_of(source).check(source, background)


def check_frequency(source: Incident, background: Background, frequency: float) -> None:
    """Raise if ``source`` cannot be normalized at ``frequency``.

    Raises:
        ValueError: A `gfem.GaussianBeam` whose waist is too small there
            (`gfem._beam.check_waist`).
    """
    kind_of(source).check_frequency(source, background, frequency)


def intensity(
    source: Incident, background: Background, frequencies: Sequence[float]
) -> np.ndarray | None:
    r"""The intensity of ``source`` per frequency, W/m², or ``None``.

    A plane wave's :math:`|E_0|^2 / 2\eta` in its incidence layer, a
    beam's at its focus; ``None`` for a field gfem only evaluates (a
    `gfem.IncidentField`), whose intensity the caller gives.
    """
    return kind_of(source).intensity(source, background, frequencies)


def amplitude(source: Incident) -> float | None:
    """The peak field :math:`|E_0|` of a uniform incident wave, V/m, or ``None``.

    ``None`` for a field with no one amplitude (a beam, a function).
    """
    return kind_of(source).amplitude(source)


def wavenumber(background: Background, frequency: float) -> float:
    """The background's real wavenumber at ``frequency``, rad/m."""
    material = background_material(background)
    n = math.sqrt(float(material.eps_r) * float(material.mu_r))
    return 2 * math.pi * frequency / const.c * n


def impedance(background: Background) -> float:
    r"""The wave impedance of the background, ohm.

    :math:`\eta_0\sqrt{\mu_r/\varepsilon_r}`.
    """
    material = background_material(background)
    return impedance_of(material)


def impedance_of(material: Material) -> float:
    """The lossless wave impedance of ``material``, ohm."""
    eta0 = const.mu_0 * const.c
    return eta0 * math.sqrt(number(material.mu_r) / number(material.eps_r))


def impedance_at(background: Background, points: np.ndarray) -> np.ndarray:
    r"""The lossless wave impedance of the stack layer at each point, ohm.

    :math:`\eta_0\sqrt{\mu_r/\varepsilon_r}` of the layer's real
    :math:`\varepsilon_r` and :math:`\mu_r`: the scale of a magnetic
    field against an electric one.
    """
    per_layer = np.array([impedance_of(m) for m in background.layers])
    return per_layer[layer_index(background, np.asarray(points)[:, 2])]


def values(
    source: Incident,
    background: Background,
    points: np.ndarray,
    frequency: float,
) -> np.ndarray:
    """The incident electric field of ``source`` at ``points``, V/m.

    Args:
        source: The incident source.
        background: The model's background stack.
        points: ``(n, 3)``, m, model coordinates.
        frequency: Hz.

    Returns:
        ``(n, 3)`` complex peak phasors.

    Raises:
        ValueError: An `gfem.IncidentField` function returned a wrong shape,
            a non-numeric array or a non-finite value; a `gfem.GaussianBeam`
            whose waist is too small at ``frequency`` (`gfem._beam`).
        gfem.NonDifferentiableError: An `gfem.IncidentField` function
            computed its value from a JAX tracer.
    """
    points = np.asarray(points, float).reshape(-1, 3)
    return kind_of(source).electric(source, background, points, frequency)


def jacobian(
    source: Incident,
    background: Background,
    points: np.ndarray,
    frequency: float,
) -> np.ndarray:
    r"""The Jacobian :math:`\partial_b w_a` of ``source``'s field at ``points``.

    In closed form for a plane wave (homogeneous or in a stack), by
    forward-mode autodiff for a Gaussian beam, and for an
    `gfem.IncidentField` by fourth-order central differences of its
    function at the step :math:`10^{-3}/k_\max` (`_STEP_FUNCTION`; twelve
    evaluations of the function at ``points``): about
    :math:`10^{-12}` relative on a plane wave.

    Args:
        source: The incident source.
        background: The model's background stack.
        points: ``(n, 3)``, m, model coordinates.
        frequency: Hz.

    Returns:
        ``(n, 3, 3)`` complex, V/m², indexed ``[point, a, b]``.
    """
    points = np.asarray(points, float).reshape(-1, 3)
    return kind_of(source).jacobian(source, background, points, frequency)


def plane_derivative(
    source: Incident,
    background: Background,
    points: np.ndarray,
    frequency: float,
) -> np.ndarray | None:
    r""":math:`\partial w_a/\partial z_i` of ``source``'s field by the stack's planes.

    A `gfem.PlaneWave` in a layered stack (`StackWave.plane_derivative`),
    each point keeping its layer: ``(n, 3, m)`` complex, V/m², with the
    interfaces from the bottom up, then the ground plane. ``None`` where the
    field does not read the planes: a homogeneous background, or another
    source (a `gfem.GaussianBeam` is refused in a layered stack, an
    `gfem.IncidentField`'s values are the user's own).
    """
    if not isinstance(source, PlaneWave) or not layered(background):
        return None
    points = np.asarray(points, float).reshape(-1, 3)
    return StackWave(background, source, frequency).plane_derivative(points)


def _function_values(
    source: IncidentField, points: np.ndarray, frequency: float
) -> np.ndarray:
    import jax.errors

    from gfem._checks import is_traced
    from gfem._engine.moments import incident_values
    from gfem.errors import NonDifferentiableError

    if is_traced(source.parameters):
        raise NonDifferentiableError(
            f"The IncidentField {source.name!r} has traced parameters, and this "
            "reader reads the field as fixed numbers. gfem differentiates the "
            "traced parameters of an IncidentField through a Driven solve's "
            "port waves, kept fields and e_field(part=...) only; pass concrete "
            "parameters (jax.lax.stop_gradient) to this one."
        )
    try:
        return incident_values(
            source.function, points, frequency, source.name, source.parameters
        )
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        raise NonDifferentiableError(
            f"The IncidentField {source.name!r} computes its field from a JAX "
            "tracer: its function is evaluated on the host with NumPy values, "
            "and gfem does not differentiate through it. Pass the values it "
            "differentiates as `parameters` (a function of "
            "(points, frequency, parameters) written with jax.numpy), or close "
            "over concrete values (jax.lax.stop_gradient)."
        ) from None


def parameter_cotangent(
    source: IncidentField, points: np.ndarray, frequency: float, z: np.ndarray
) -> Any:
    r"""The parameter cotangent of ``source``'s field at ``points``.

    :math:`\operatorname{Re}\sum_p z_p\cdot\partial w_p/\partial\theta` for
    the field :math:`w_p = f(x_p, \nu, \theta)`: the vector-Jacobian product of
    the function in its parameters at their concrete values, with the
    cotangent ``z`` of the ``(n, 3)`` complex field. It has the structure of
    ``source.parameters`` and the dtype of each leaf (a real leaf gets the real
    part).

    Raises:
        NonDifferentiableError: The function is not written with `jax.numpy`.
    """
    import jax
    import jax.errors
    import jax.numpy as jnp

    from gfem.errors import NonDifferentiableError

    points = np.asarray(points, float).reshape(-1, 3)
    concrete = jax.tree.map(np.asarray, source.parameters)

    def field(theta: Any) -> Any:
        return source.function(points, frequency, theta)

    try:
        out, pullback = jax.vjp(field, concrete)
        if np.shape(out) != (len(points), 3):
            raise ValueError(
                f"{source.name}: the incident-field function returned shape "
                f"{np.shape(out)} for {len(points)} points; expected "
                f"({len(points)}, 3) (E in V/m per point)."
            )
        # a real-input, complex-output map: the cotangent of a real leaf is the
        # real part of the contraction, with no conjugate
        (grad,) = pullback(jnp.asarray(z, dtype=out.dtype))
    except (
        jax.errors.TracerArrayConversionError,
        jax.errors.ConcretizationTypeError,
    ):
        raise NonDifferentiableError(
            f"The IncidentField {source.name!r} cannot be differentiated in "
            "its parameters: write its function with jax.numpy (no NumPy "
            "calls on the parameters, no float() or item()) so that "
            "jax.vjp traces it."
        ) from None
    return grad


def magnetic(
    source: Incident,
    background: Background,
    points: np.ndarray,
    frequency: float,
) -> np.ndarray:
    r"""The incident magnetic field at ``points``, A/m.

    In closed form where the kind has one (a plane wave in a stack), else
    from the electric field: :math:`H = \nabla\times E / (-i\omega\mu)`
    under :math:`e^{+i\omega t}`, the curl taken by central differences of
    `values` with step :math:`10^{-4}/k`.

    Returns:
        ``(n, 3)`` complex peak phasors.
    """
    points = np.asarray(points, float).reshape(-1, 3)
    return kind_of(source).magnetic(source, background, points, frequency)


def field_and_curl(
    source: Incident, material: Material, points: np.ndarray, frequency: float
) -> tuple[np.ndarray, np.ndarray]:
    r"""``source``'s :math:`E` and :math:`\nabla\times E` in ``material``, NumPy.

    A `gfem.GaussianBeam` in closed form; another field's curl from its
    magnetic field (`magnetic`).
    """
    points = np.asarray(points, float).reshape(-1, 3)
    return kind_of(source).field_and_curl(source, material, points, frequency)


def _differenced_jacobian(
    source: Incident, background: Background, points: np.ndarray, frequency: float
) -> np.ndarray:
    """`jacobian` by fourth-order central differences of `values`."""
    n_max = max(math.sqrt(number(m.eps_r) * number(m.mu_r)) for m in background.layers)
    step = _STEP_FUNCTION / (2 * math.pi * frequency / const.c * n_max)
    out = np.empty((len(points), 3, 3), complex)
    for b in range(3):
        shift = step * np.eye(3)[b]
        f = {
            s: values(source, background, points + s * shift, frequency)
            for s in (-2, -1, 1, 2)
        }
        out[:, :, b] = (8 * (f[1] - f[-1]) - (f[2] - f[-2])) / (12 * step)
    return out


def _differenced(
    source: Incident, background: Background, points: np.ndarray, frequency: float
) -> np.ndarray:
    """`magnetic` by central differences of `values`."""
    n_max = max(math.sqrt(number(m.eps_r) * number(m.mu_r)) for m in background.layers)
    k = 2 * math.pi * frequency / const.c * n_max
    step = _STEP / k
    n = len(points)
    shifted = [points + s * step * np.eye(3)[j] for j in range(3) for s in (1, -1)]
    e = values(source, background, np.concatenate(shifted), frequency)
    e = e.reshape(3, 2, n, 3)
    # row j holds the derivatives of E along x_j
    d = (e[:, 0] - e[:, 1]) / (2 * step)
    curl = np.stack(
        [d[1][:, 2] - d[2][:, 1], d[2][:, 0] - d[0][:, 2], d[0][:, 1] - d[1][:, 0]],
        axis=1,
    )
    mu_r = np.array([number(m.mu_r) for m in background.layers])
    mu_r = mu_r[layer_index(background, points[:, 2])]
    omega = 2 * math.pi * frequency
    return curl / (-1j * omega * const.mu_0 * mu_r[:, None])


# --- the kinds of incident field ----------------------------------------------------


class IncidentKind:
    """What gfem reads of one kind of incident field (`INCIDENT_KINDS`).

    The defaults are a field gfem only evaluates: solvable in any
    background, with no closed-form magnetic field, intensity or amplitude.
    """

    def check(self, source: Any, background: Background) -> None:
        """Raise if this version cannot solve ``source`` in ``background``."""

    def check_frequency(
        self, source: Any, background: Background, frequency: float
    ) -> None:
        """Raise if ``source`` cannot be normalized at ``frequency``."""

    def electric(
        self, source: Any, background: Background, points: np.ndarray, frequency: float
    ) -> np.ndarray:
        """The electric field at ``(n, 3)`` points, V/m."""
        raise NotImplementedError

    def magnetic(
        self, source: Any, background: Background, points: np.ndarray, frequency: float
    ) -> np.ndarray:
        """The magnetic field at ``(n, 3)`` points, A/m."""
        return _differenced(source, background, points, frequency)

    def field_and_curl(
        self, source: Any, material: Material, points: np.ndarray, frequency: float
    ) -> tuple[np.ndarray, np.ndarray]:
        r""":math:`E` and :math:`\nabla\times E` in ``material``."""
        background = Background(material)
        e = self.electric(source, background, points, frequency)
        h = self.magnetic(source, background, points, frequency)
        mu = const.mu_0 * float(np.real(complex(np.asarray(material.mu_r))))
        return e, -1j * 2 * math.pi * frequency * mu * h

    def jacobian(
        self, source: Any, background: Background, points: np.ndarray, frequency: float
    ) -> np.ndarray:
        r""":math:`\partial_b E_a` at ``(n, 3)`` points: ``(n, 3, 3)``, V/m²."""
        return _differenced_jacobian(source, background, points, frequency)

    def intensity(
        self, source: Any, background: Background, frequencies: Sequence[float]
    ) -> np.ndarray | None:
        """The intensity per frequency, W/m², or ``None`` if gfem cannot tell."""

    def amplitude(self, source: Any) -> float | None:
        """The peak field of a uniform wave, V/m, or ``None``."""

    def parameter_cotangent(
        self,
        source: Any,
        points: np.ndarray,  # noqa: ARG002 - the signature of the kinds that have some
        frequency: float,  # noqa: ARG002
        z: np.ndarray,  # noqa: ARG002
    ) -> Any:
        """The cotangent of ``source``'s parameters (only an IncidentField has some)."""
        raise TypeError(f"{type(source).__name__} has no traced parameters.")

    def incident_amplitude(
        self,
        source: Any,  # noqa: ARG002 - a field with its own amplitude uses it
        intensities: np.ndarray,
        eta: float,
    ) -> np.ndarray:
        r"""The incident amplitude per frequency in a multipole expansion, V/m.

        :math:`\sqrt{2\eta I}` of the intensity :math:`I` the cross sections
        divide by, real; a field with its own complex amplitude gives that.
        """
        return np.sqrt(2 * eta * intensities).astype(complex)


class _PlaneWaveKind(IncidentKind):
    def check(self, source: PlaneWave, background: Background) -> None:
        if not layered(background):
            material = background.layers[0]
            if not lossless(material):
                raise NotImplementedError(
                    f"The PlaneWave {source.name!r} comes from a lossy background "
                    f"({material!r}); a plane wave is solved in a lossless one. "
                    "Give the background without tan_delta or conductivity."
                )
            return
        if abs(math.cos(source.theta)) < 1e-12:
            raise ValueError(
                f"The PlaneWave {source.name!r} is at grazing incidence (theta = "
                "pi/2) on a layered background, where it has no incidence layer; "
                "tilt it off the stack's planes."
            )
        if background.ground is not None and math.cos(source.theta) > 0:
            raise ValueError(
                f"The PlaneWave {source.name!r} travels up (theta < pi/2), from "
                f"below the ground plane at z = {background.ground} m, where there "
                "is no field; give it from above (theta > pi/2)."
            )
        j = incidence_layer(background, source.theta)
        material = background.layers[j]
        if not lossless(material):
            raise NotImplementedError(
                f"The PlaneWave {source.name!r} comes from layer {j} of the "
                f"background stack ({material!r}), which is lossy: its wave would "
                "be inhomogeneous and its intensity undefined. Make the incidence "
                "layer lossless; the other layers may be lossy."
            )

    def electric(
        self,
        source: PlaneWave,
        background: Background,
        points: np.ndarray,
        frequency: float,
    ) -> np.ndarray:
        if layered(background):
            return StackWave(background, source, frequency).electric(points)
        k_hat, _, _ = propagation_basis(source.theta, source.phi)
        e = source.amplitude * polarization_vector(
            source.theta, source.phi, source.polarization
        )
        k = wavenumber(background, frequency)
        return np.exp(-1j * k * (points @ k_hat))[:, None] * e[None, :]

    def jacobian(
        self,
        source: PlaneWave,
        background: Background,
        points: np.ndarray,
        frequency: float,
    ) -> np.ndarray:
        if layered(background):
            return StackWave(background, source, frequency).jacobian(points)
        k_hat, _, _ = propagation_basis(source.theta, source.phi)
        k = wavenumber(background, frequency)
        w = self.electric(source, background, points, frequency)
        return -1j * k * w[:, :, None] * k_hat[None, None, :]

    def magnetic(
        self,
        source: PlaneWave,
        background: Background,
        points: np.ndarray,
        frequency: float,
    ) -> np.ndarray:
        if layered(background):
            return StackWave(background, source, frequency).magnetic(points)
        return super().magnetic(source, background, points, frequency)

    def intensity(
        self,
        source: PlaneWave,
        background: Background,
        frequencies: Sequence[float],
    ) -> np.ndarray:
        eta = impedance_of(incidence_material(source, background))
        return np.full(len(frequencies), abs(source.amplitude) ** 2 / (2 * eta))

    def amplitude(self, source: PlaneWave) -> float:
        return abs(source.amplitude)

    def incident_amplitude(
        self, source: PlaneWave, intensities: np.ndarray, eta: float
    ) -> np.ndarray:
        del eta
        return np.full(len(intensities), complex(source.amplitude))


class _BeamKind(IncidentKind):
    def check(self, source: GaussianBeam, background: Background) -> None:
        _beam.check_background(source, background)

    def check_frequency(
        self, source: GaussianBeam, background: Background, frequency: float
    ) -> None:
        _beam.check_waist(source, background, frequency)

    def electric(
        self,
        source: GaussianBeam,
        background: Background,
        points: np.ndarray,
        frequency: float,
    ) -> np.ndarray:
        return _beam.values(source, background, points, frequency)

    def jacobian(
        self,
        source: GaussianBeam,
        background: Background,
        points: np.ndarray,
        frequency: float,
    ) -> np.ndarray:
        return _beam.jacobian(source, background, points, frequency)

    def field_and_curl(
        self,
        source: GaussianBeam,
        material: Material,
        points: np.ndarray,
        frequency: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        return _beam.field_and_curl(source, Background(material), points, frequency)

    def intensity(
        self,
        source: GaussianBeam,
        background: Background,
        frequencies: Sequence[float],
    ) -> np.ndarray:
        eta = _beam.impedance(source, background)
        return np.array(
            [
                _beam.focal_field(source, background, f) ** 2 / (2 * eta)
                for f in frequencies
            ]
        )


class _VortexKind(IncidentKind):
    """A `gfem.LaguerreGaussianBeam`: the host closed form of `gfem._vortex`.

    The field is evaluated from fixed values: the kind refuses a traced
    background plane or frequency, which it cannot differentiate.
    """

    def check(self, source: LaguerreGaussianBeam, background: Background) -> None:
        _refuse_traced(source, background, None)
        _vortex.check_background(source, background)

    def check_frequency(
        self, source: LaguerreGaussianBeam, background: Background, frequency: float
    ) -> None:
        _refuse_traced(source, background, frequency)
        _vortex.check_waist(source, background, frequency)

    def electric(
        self,
        source: LaguerreGaussianBeam,
        background: Background,
        points: np.ndarray,
        frequency: float,
    ) -> np.ndarray:
        _refuse_traced(source, background, frequency)
        return _vortex.values(source, background, points, frequency)

    def jacobian(
        self,
        source: LaguerreGaussianBeam,
        background: Background,
        points: np.ndarray,
        frequency: float,
    ) -> np.ndarray:
        _refuse_traced(source, background, frequency)
        return _vortex.jacobian(source, background, points, frequency)

    def field_and_curl(
        self,
        source: LaguerreGaussianBeam,
        material: Material,
        points: np.ndarray,
        frequency: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        return _vortex.field_and_curl(source, Background(material), points, frequency)

    def intensity(
        self,
        source: LaguerreGaussianBeam,
        background: Background,
        frequencies: Sequence[float],
    ) -> np.ndarray:
        _refuse_traced(source, background, None)
        return np.array(
            [_vortex.reference_intensity(source, background, f) for f in frequencies]
        )


class _BesselKind(IncidentKind):
    """A `gfem.BesselBeam`: the closed form of `gfem._bessel` in the stack.

    Each call tabulates the cone's transfer matrices at its frequency from
    fixed values: the kind refuses a traced background plane or frequency,
    which it cannot differentiate.
    """

    def check(self, source: BesselBeam, background: Background) -> None:
        _refuse_traced(source, background, None)
        _bessel.check(source, background)

    def electric(
        self,
        source: BesselBeam,
        background: Background,
        points: np.ndarray,
        frequency: float,
    ) -> np.ndarray:
        _refuse_traced(source, background, frequency)
        return _bessel.BesselField(source, background, frequency).electric(points)

    def magnetic(
        self,
        source: BesselBeam,
        background: Background,
        points: np.ndarray,
        frequency: float,
    ) -> np.ndarray:
        _refuse_traced(source, background, frequency)
        return _bessel.BesselField(source, background, frequency).magnetic(points)

    def jacobian(
        self,
        source: BesselBeam,
        background: Background,
        points: np.ndarray,
        frequency: float,
    ) -> np.ndarray:
        _refuse_traced(source, background, frequency)
        return _bessel.BesselField(source, background, frequency).jacobian(points)

    def intensity(
        self,
        source: BesselBeam,
        background: Background,
        frequencies: Sequence[float],
    ) -> np.ndarray:
        _refuse_traced(source, background, None)
        return np.full(
            len(frequencies), _bessel.reference_intensity(source, background)
        )

    def incident_amplitude(
        self, source: BesselBeam, intensities: np.ndarray, eta: float
    ) -> np.ndarray:
        del eta
        return np.full(len(intensities), _bessel.complex_amplitude(source))


def _refuse_traced(
    source: LaguerreGaussianBeam | BesselBeam, background: Background, frequency: Any
) -> None:
    """Raise if the stack's planes or the frequency are traced."""
    from gfem._checks import is_traced
    from gfem.errors import NonDifferentiableError

    if is_traced((background.interfaces, background.ground)):
        what = "background planes"
    elif frequency is not None and is_traced(frequency):
        what = "frequency"
    else:
        return
    raise NonDifferentiableError(
        f"The {type(source).__name__} {source.name!r} is evaluated on the host from "
        f"fixed values and gfem does not differentiate it with respect to the "
        f"{what}, which are computed inside jax.grad, jax.jit or jax.vmap here. "
        "Build them from concrete values, outside the transformed function."
    )


class _FunctionKind(IncidentKind):
    def parameter_cotangent(
        self, source: IncidentField, points: np.ndarray, frequency: float, z: np.ndarray
    ) -> Any:
        return parameter_cotangent(source, points, frequency, z)

    def electric(
        self,
        source: IncidentField,
        background: Background,  # noqa: ARG002 - the function holds its medium
        points: np.ndarray,
        frequency: float,
    ) -> np.ndarray:
        return _function_values(source, points, frequency)


class _TableKind(IncidentKind):
    """A table of values: every read is a lookup at the points it holds."""

    def electric(
        self,
        source: TabulatedIncidentField,
        background: Background,  # noqa: ARG002 - the table holds its medium
        points: np.ndarray,
        frequency: float,
    ) -> np.ndarray:
        return source._electric(points, frequency)  # noqa: SLF001

    def magnetic(
        self,
        source: TabulatedIncidentField,
        background: Background,  # noqa: ARG002 - the table holds its medium
        points: np.ndarray,
        frequency: float,
    ) -> np.ndarray:
        return source._magnetic(points, frequency)  # noqa: SLF001

    def jacobian(
        self,
        source: TabulatedIncidentField,
        background: Background,  # noqa: ARG002
        points: np.ndarray,  # noqa: ARG002
        frequency: float,  # noqa: ARG002
    ) -> np.ndarray:
        from gfem.errors import NonDifferentiableError

        raise NonDifferentiableError(
            f"The TabulatedIncidentField {source.name!r} holds the field's values "
            "at fixed points and not its gradient, so it has no derivative by the "
            "node coordinates. Differentiate with the gfem.IncidentField function "
            "it was tabulated from."
        )


#: Per kind of incident field (its class), what gfem reads of it.
INCIDENT_KINDS: tuple[tuple[type, IncidentKind], ...] = (
    (PlaneWave, _PlaneWaveKind()),
    (GaussianBeam, _BeamKind()),
    (LaguerreGaussianBeam, _VortexKind()),
    (BesselBeam, _BesselKind()),
    (IncidentField, _FunctionKind()),
    (TabulatedIncidentField, _TableKind()),
)


def kind_of(source: Incident) -> IncidentKind:
    """The reads of ``source``'s kind.

    Raises:
        TypeError: ``source`` is no incident field.
    """
    for cls, kind in INCIDENT_KINDS:
        if isinstance(source, cls):
            return kind
    raise TypeError(f"{type(source).__name__} is not an incident field.")
