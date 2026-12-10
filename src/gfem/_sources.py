r"""The sources of a driven problem: incident fields, point dipoles and polarizations.

A source is one right-hand-side column of a `gfem.Driven` problem beside its
excited ports, named like a port. Its parameters are fixed values: gfem does
not differentiate with respect to an angle, a waist, a position or a moment.
The exceptions are the amplitudes and the positions of a `gfem.LineCurrent`
and a `gfem.SurfaceCurrent` on a uniform sweep, and the ``parameters`` of a
`gfem.IncidentField`, a pytree of numbers that `jax.grad` traces.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any, Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np

from gfem._checks import is_traced, static_float
from gfem._pytree import readonly, register_fields
from gfem.errors import NonDifferentiableError

__all__ = [
    "BesselBeam",
    "ElectricDipole",
    "GaussianBeam",
    "IncidentField",
    "LaguerreGaussianBeam",
    "LineCurrent",
    "MagneticDipole",
    "PlaneWave",
    "PolarizationSource",
    "Source",
    "SurfaceCurrent",
    "TabulatedIncidentField",
]

#: A named polarization: the Jones pair :math:`(a_\mathrm{TM}, a_\mathrm{TE})`
#: it stands for.
Polarization = Literal["TE", "TM", "RCP", "LCP"]
#: The polarizations of a `LaguerreGaussianBeam` beyond `Polarization`: the
#: transverse field pointing outward from the axis, or around it.
VECTOR_POLARIZATIONS = ("radial", "azimuthal")
_NAMED = {
    "TE": (0.0, 1.0),
    "TM": (1.0, 0.0),
    "RCP": (math.sqrt(0.5), -1j * math.sqrt(0.5)),
    "LCP": (math.sqrt(0.5), 1j * math.sqrt(0.5)),
}
_POLARIZATIONS = get_args(Polarization)
_FIXED = (
    "Build the source from concrete values, outside the transformed function: "
    "source parameters are constants of the solve."
)


def propagation_basis(theta: float, phi: float) -> tuple[np.ndarray, ...]:
    r"""The unit vectors :math:`(\hat k, \hat\theta, \hat\phi)` of a direction.

    :math:`\hat k = (\sin\theta\cos\phi, \sin\theta\sin\phi, \cos\theta)`,
    :math:`\hat\theta = \partial_\theta \hat k`, :math:`\hat\phi = \hat z
    \times \hat\kappa` with :math:`\hat\kappa = (\cos\phi, \sin\phi, 0)`, so
    :math:`(\hat\theta, \hat\phi, \hat k)` is right-handed and :math:`\phi`
    fixes the plane of incidence along :math:`\pm\hat z`.
    """
    st, ct, sp, cp = math.sin(theta), math.cos(theta), math.sin(phi), math.cos(phi)
    k_hat = np.array([st * cp, st * sp, ct])
    theta_hat = np.array([ct * cp, ct * sp, -st])
    phi_hat = np.array([-sp, cp, 0.0])
    return k_hat, theta_hat, phi_hat


def jones(polarization: Polarization | tuple[complex, complex]) -> np.ndarray:
    r"""The normalized Jones pair :math:`(a_\mathrm{TM}, a_\mathrm{TE})`."""
    pair = np.asarray(_NAMED.get(polarization, polarization), dtype=complex)
    return pair / np.linalg.norm(pair)


def polarization_vector(
    theta: float, phi: float, polarization: Polarization | tuple[complex, complex]
) -> np.ndarray:
    r"""The unit complex field direction of a polarization.

    :math:`a_\mathrm{TM}\hat\theta + a_\mathrm{TE}\hat\phi`, with the pair
    :math:`a` normalized and the basis of `propagation_basis`.
    """
    _, theta_hat, phi_hat = propagation_basis(theta, phi)
    a_tm, a_te = jones(polarization)
    return a_tm * theta_hat + a_te * phi_hat


# --- validation ------------------------------------------------------------------


def _name(value: Any, owner: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(
            f"{owner}.name must be a non-empty string, the label of its column "
            f"and of its kept fields; got {value!r}."
        )
    return value


def _angle(value: Any, what: str, *, polar: bool) -> float:
    out = static_float(value, what, _FIXED)
    if polar and not 0.0 <= out <= math.pi:
        raise ValueError(
            f"{what} must be in [0, pi] rad (the propagation direction's angle "
            f"from +z), got {out}."
        )
    return out


def _check_traced(value: Any, what: str) -> None:
    if is_traced(value):
        raise NonDifferentiableError(
            f"{what} is a fixed value and gfem does not differentiate with "
            f"respect to it. {_FIXED}"
        )


def _complex(value: Any, what: str) -> complex:
    _check_traced(value, what)
    try:
        out = complex(np.asarray(value).item())
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a complex number, got {value!r}.") from None
    if not (math.isfinite(out.real) and math.isfinite(out.imag)):
        raise ValueError(f"{what} must be finite, got {out}.")
    return out


def _polarization(
    value: Any, owner: str, *, vector: bool = False
) -> Polarization | tuple[complex, complex] | str:
    what = f"{owner}.polarization"
    if isinstance(value, str):
        if vector and value in VECTOR_POLARIZATIONS:
            return value
        if value in VECTOR_POLARIZATIONS and owner == "GaussianBeam":
            raise ValueError(
                f"{what} {value!r} is a vector beam, whose field is not a "
                "Gaussian beam's: use gfem.LaguerreGaussianBeam("
                f"..., charge=0, polarization={value!r})."
            )
        if value not in _POLARIZATIONS:
            names = "'TE', 'TM', 'RCP', 'LCP'"
            if vector:
                names += ", 'radial', 'azimuthal'"
            raise ValueError(
                f"{what} must be {names} or a Jones pair (a_TM, a_TE), got {value!r}."
            )
        return value
    _check_traced(value, what)
    try:
        pair = np.asarray(value, dtype=complex)
    except (TypeError, ValueError):
        pair = np.empty(0)
    if pair.shape != (2,):
        raise ValueError(
            f"{what} must be 'TE', 'TM', 'RCP', 'LCP' or a Jones pair "
            f"(a_TM, a_TE) of two complex numbers, got {value!r}."
        )
    if not np.isfinite(pair).all():
        raise ValueError(f"{what}: the Jones pair {value!r} must be finite.")
    if not np.abs(pair).any():
        raise ValueError(
            f"{what}: the Jones pair {value!r} is zero, so it has no direction."
        )
    return (complex(pair[0]), complex(pair[1]))


def _vector(value: Any, what: str, *, dtype: type, unit: str) -> tuple:
    _check_traced(value, what)
    try:
        arr = np.asarray(value, dtype=dtype)
    except (TypeError, ValueError):
        arr = np.empty(0)
    if arr.shape != (3,):
        raise ValueError(f"{what} must be 3 {unit}, got {value!r}.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{what} must be 3 finite {unit}, got {value!r}.")
    return tuple(dtype(x) for x in arr)


def _point(value: Any, what: str) -> tuple[float, float, float]:
    return _vector(value, what, dtype=float, unit="coordinates")


def _position(value: Any, what: str) -> tuple[float, ...]:
    r"""A dipole's position: 2 coordinates (a line dipole, per unit length) or 3."""
    _check_traced(value, what)
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        arr = np.empty(0)
    if arr.shape not in ((2,), (3,)):
        raise ValueError(
            f"{what} must be 3 coordinates (a point dipole of a 3D model) or 2 "
            f"(a z-uniform line dipole of a 2D model, whose moment is per unit "
            f"length), got {value!r}."
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{what} must be finite coordinates, got {value!r}.")
    return tuple(float(x) for x in arr)


def _moment(value: Any, what: str) -> tuple[complex, complex, complex]:
    return _vector(value, what, dtype=complex, unit="components")


def _set(obj: Any, **values: Any) -> None:
    for name, value in values.items():
        object.__setattr__(obj, name, value)


# --- incident fields ---------------------------------------------------------------


@dataclasses.dataclass(frozen=True, init=False)
class PlaneWave:
    r"""A plane wave of given direction, polarization and peak amplitude.

    The incident field in the background stack (``Model(background=...)``)
    is, in a homogeneous background of wavenumber :math:`k`,

    .. math::

        E_\mathrm{inc}(r) = E_0\,
            \frac{a_\mathrm{TM}\hat\theta + a_\mathrm{TE}\hat\phi}{\lVert a\rVert}
            \, e^{-i k \hat k\cdot r},
        \qquad \hat k = (\sin\theta\cos\phi, \sin\theta\sin\phi, \cos\theta),

    with :math:`r` in model coordinates, so its phase is referred to the
    model origin (`gfem.conventions`, Incident fields). The direction is that
    of propagation: :math:`\theta < \pi/2` travels up (from the bottom of the
    stack), :math:`\theta > \pi/2` down; a wave arriving 30° off the normal
    from above is ``theta=np.pi - np.radians(30)``.

    On a 2D model (``Driven(polarization="Ez"|"Hz")``) the wave travels in
    the plane: ``theta`` must be :math:`\pi/2` and ``phi`` is its direction.
    ``"TM"`` is :math:`E_z = -E_0` and ``"TE"`` is :math:`H_z = E_0/\eta`,
    with :math:`E_0` still in V/m; ``"RCP"``, ``"LCP"`` and a Jones pair that
    mixes both are refused.

    Example:
        A wave travelling along +z with E along +x::

            wave = gfem.PlaneWave("x", theta=0.0, polarization="TM")
            problem = gfem.Driven(f, sources=wave, keep_fields=True)

    Args:
        name: The label of its column and of its kept fields; unique among
            the problem's sources and the model's ports.
        theta: The angle of the propagation direction from +z, rad, in
            :math:`[0, \pi]`.
        phi: Its azimuth from +x, rad. Along :math:`\pm z` it fixes the
            plane of incidence: TM is then :math:`\pm(\cos\phi, \sin\phi, 0)`.
        polarization: ``"TM"`` (:math:`\hat\theta`, p), ``"TE"``
            (:math:`\hat\phi`, s), ``"RCP"``
            (:math:`(\hat\theta - i\hat\phi)/\sqrt2`, right-handed in the
            IEEE sense under :math:`e^{+i\omega t}`), ``"LCP"``
            (:math:`(\hat\theta + i\hat\phi)/\sqrt2`), or a Jones pair
            :math:`(a_\mathrm{TM}, a_\mathrm{TE})` of complex numbers, which
            is normalized.
        amplitude: :math:`E_0`, the peak field in V/m in the layer the wave
            comes from; complex for a phase.

    Raises:
        TypeError: ``name`` is not a non-empty string.
        ValueError: ``theta`` is outside :math:`[0, \pi]`, an angle or the
            amplitude is not finite, or ``polarization`` is not one of the
            names or a finite nonzero pair.
        NonDifferentiableError: A parameter is computed inside `jax.grad`,
            `jax.jit` or `jax.vmap`; source parameters are fixed values.
    """

    name: str
    theta: float
    phi: float
    polarization: Polarization | tuple[complex, complex]
    amplitude: complex

    def __init__(
        self,
        name: str,
        *,
        theta: float,
        phi: float = 0.0,
        polarization: Polarization | tuple[complex, complex],
        amplitude: complex = 1.0,
    ) -> None:
        """Validate and normalize (see the class docstring)."""
        _set(
            self,
            name=_name(name, "PlaneWave"),
            theta=_angle(theta, "PlaneWave.theta", polar=True),
            phi=_angle(phi, "PlaneWave.phi", polar=False),
            polarization=_polarization(polarization, "PlaneWave"),
            amplitude=_complex(amplitude, "PlaneWave.amplitude"),
        )

    def __repr__(self) -> str:
        amplitude = "" if self.amplitude == 1 else f", amplitude={self.amplitude!r}"
        return (
            f"PlaneWave({self.name!r}, theta={self.theta!r}, phi={self.phi!r}, "
            f"polarization={self.polarization!r}{amplitude})"
        )


@dataclasses.dataclass(frozen=True, init=False)
class GaussianBeam:
    r"""A focused Gaussian beam carrying 1 W, of given waist, focus and direction.

    The beam is an exact solution of Maxwell's equations in a homogeneous
    lossless background, whose paraxial limit is the fundamental Gaussian
    beam of waist :math:`w_0`. Like an excited port it is fed 1 W: 1 W
    time-averaged power through any plane normal to its axis, with the
    focal field real and positive along the polarization (zero phase at the
    focus; `gfem.conventions`, Incident fields). Every output is linear in
    that power, so there is no amplitude; `focal_field` and
    `focal_intensity` give the field and intensity at the focus, which
    `gfem.cross_sections` divides by.

    In the beam's frame (focus at the origin, axis :math:`\hat z`, TM along
    :math:`\hat x`) it is the field of an electric :math:`\hat x` and a
    magnetic :math:`\hat y` dipole at the complex point :math:`-ib\hat z`,
    :math:`b = k w_0^2/2`: a superposition of propagating plane waves of
    weight :math:`(1 + \cos\theta)\,e^{a(\cos\theta - 1)}`,
    :math:`a = kb`, regular everywhere, so the focus may lie anywhere,
    inside a scatterer too. TE is the TM beam turned by 90° about the axis.

    The background must be one lossless material, and :math:`k w_0` at
    least 0.2 at every solved frequency, where the 1 W normalization is
    exact to round-off; `gfem.solve` refuses anything else.

    On a 2D model the beam is its in-plane counterpart: the same weight over
    the propagating plane waves of the plane, carrying 1 W/m, with
    ``theta`` = :math:`\pi/2`, a focus at :math:`z = 0`, TM on an ``"Ez"``
    problem (:math:`E_z = -E_0` at the focus) and TE on an ``"Hz"`` one
    (:math:`\eta H_z = E_0`). There is no floor on :math:`k w_0` in 2D.

    Example:
        A beam of waist 3 µm coming down 10° off the normal, focused on
        the surface::

            beam = gfem.GaussianBeam(
                "fiber",
                waist=3e-6,
                theta=np.pi - np.radians(10),
                polarization="TE",
            )

    Args:
        name: The label of its column and of its kept fields; unique among
            the problem's sources and the model's ports.
        waist: :math:`w_0`, m, the same at every frequency.
        focus: The focal point, m, model coordinates.
        theta: The angle of the beam axis (the propagation direction) from
            +z, rad, in :math:`[0, \pi]`, as for `PlaneWave`.
        phi: Its azimuth from +x, rad.
        polarization: As for `PlaneWave`: ``"TE"``, ``"TM"``, ``"RCP"``,
            ``"LCP"`` or a Jones pair :math:`(a_\mathrm{TM}, a_\mathrm{TE})`.

    Raises:
        TypeError: ``name`` is not a non-empty string.
        ValueError: ``waist`` is not finite and positive, ``focus`` is not 3
            finite coordinates, ``theta`` is outside :math:`[0, \pi]`, or
            ``polarization`` is not one of the names or a finite nonzero
            pair.
        NonDifferentiableError: A parameter is computed inside `jax.grad`,
            `jax.jit` or `jax.vmap`; source parameters are fixed values.
    """

    name: str
    waist: float
    focus: tuple[float, float, float]
    theta: float
    phi: float
    polarization: Polarization | tuple[complex, complex]

    def __init__(
        self,
        name: str,
        *,
        waist: float,
        focus: Sequence[float] = (0.0, 0.0, 0.0),
        theta: float,
        phi: float = 0.0,
        polarization: Polarization | tuple[complex, complex],
    ) -> None:
        """Validate and normalize (see the class docstring)."""
        w0 = static_float(waist, "GaussianBeam.waist", _FIXED)
        if w0 <= 0:
            raise ValueError(f"GaussianBeam.waist must be > 0 m, got {w0}.")
        _set(
            self,
            name=_name(name, "GaussianBeam"),
            waist=w0,
            focus=_point(focus, "GaussianBeam.focus"),
            theta=_angle(theta, "GaussianBeam.theta", polar=True),
            phi=_angle(phi, "GaussianBeam.phi", polar=False),
            polarization=_polarization(polarization, "GaussianBeam"),
        )

    def focal_field(self, frequency: float, *, model: Any) -> float:
        r"""The peak field at the focus, V/m, real and positive.

        It depends on the background's wavenumber :math:`k`, so on the
        frequency and the model's background: about
        :math:`\sqrt{4\eta/(\pi w_0^2)}` for 1 W in the paraxial limit,
        less for a tight waist.

        On a 2D model the beam carries 1 W/m and the value is the peak of
        its out-of-plane field, :math:`|E_z|` (TM) or :math:`\eta|H_z|`
        (TE), V/m: about :math:`\sqrt{2\eta/(w_0\sqrt{\pi/2})}` in the
        paraxial limit. There is no floor on :math:`k w_0` in 2D (its
        normalization does not cancel).

        Args:
            frequency: Hz.
            model: The model the beam lights, whose background
                (``Model(background=...)``) it travels in.

        Raises:
            TypeError: ``model`` is not a `gfem.Model`.
            ValueError: The model has no background, or (3D) :math:`k w_0 <
                0.2`, too tight to normalize.
            NotImplementedError: A layered or lossy background.
        """
        from gfem import _beam, _beam2d

        background = _background(model, self.name)
        if model.mesh.dim == 2:
            return _beam2d.focal_field(self, background, frequency)
        return _beam.focal_field(self, background, frequency)

    def focal_intensity(self, frequency: float, *, model: Any) -> float:
        r"""The focal intensity :math:`I_0 = |E(r_f)|^2/(2\eta)`, W/m².

        The intensity `gfem.cross_sections` divides a beam's powers by;
        :math:`\eta` is the background's wave impedance. On a 2D model the
        beam carries W/m, so this is in W/m² (power per length over
        length). Arguments and errors as for `focal_field`.
        """
        from gfem import _beam, _beam2d

        background = _background(model, self.name)
        if model.mesh.dim == 2:
            peak = _beam2d.focal_field(self, background, frequency)
        else:
            peak = _beam.focal_field(self, background, frequency)
        return peak**2 / (2 * _beam.impedance(self, background))

    def __repr__(self) -> str:
        return (
            f"GaussianBeam({self.name!r}, waist={self.waist!r}, "
            f"focus={self.focus!r}, theta={self.theta!r}, phi={self.phi!r}, "
            f"polarization={self.polarization!r})"
        )


def _charge(value: Any, what: str) -> int:
    r"""``value`` as an int :math:`\ell`, refusing a bool, a non-integer or a tracer."""
    _check_traced(value, what)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"{what} must be an integer, the topological charge (not a bool or a "
            f"float), got {value!r} of type {type(value).__name__}."
        )
    return int(value)


@dataclasses.dataclass(frozen=True, init=False)
class LaguerreGaussianBeam:
    r"""A focused Laguerre-Gaussian (vortex or vector) beam carrying 1 W.

    The beam of `GaussianBeam` (an exact solution of Maxwell's equations in a
    homogeneous lossless background, regular everywhere) whose angular
    spectrum is multiplied by :math:`\sin^{|\ell|}\theta\,e^{-i\ell\phi}`,
    :math:`\ell` the topological charge: a phase vortex about the axis, a zero
    of the field on it for :math:`\ell \ne 0` (`gfem.conventions`, Incident
    fields). Each plane wave of the spectrum has the weight
    :math:`(1 + \cos\theta)\,e^{a(\cos\theta - 1)}\sin^{|\ell|}\theta`,
    :math:`a = k^2 w_0^2/2`, real and non-negative, and the Jones pair
    :math:`(a_\mathrm{TM}, a_\mathrm{TE})` of ``polarization``, given in the
    beam's frame and turned with each wave's azimuth about the axis, as for
    `GaussianBeam`; ``"radial"`` and ``"azimuthal"`` make every wave TM or TE
    about the axis (with the weight of :math:`|\ell| = 1`), so the
    transverse field points outward from the axis or around it, with a
    longitudinal field on the axis for the radial one.

    The beam carries 1 W through any plane normal to its axis. A circularly
    polarized beam is an eigenstate of the angular momentum along its axis,
    :math:`(\ell + \sigma)\hbar` per photon with :math:`\sigma = \pm1` for
    RCP and LCP. Every output is linear in the power, so there is no
    amplitude. The beam has no ``focal_field``: its field vanishes on the axis
    for :math:`\ell \ne 0`. `gfem.cross_sections` divides by
    `reference_intensity`.

    The background must be one lossless material, and :math:`k w_0` at least
    0.2 at every solved frequency, where the 1 W normalization is exact to
    round-off; `gfem.solve` refuses anything else. A beam through a layered
    background is a `gfem.BesselBeam` or a `gfem.IncidentField`. The beam is
    beam-like where :math:`\sqrt{2|\ell|} \ll k w_0`.

    Example:
        A left-handed vortex of charge 1 coming down the z axis, focused on
        the origin::

            beam = gfem.LaguerreGaussianBeam(
                "vortex", waist=1e-6, theta=np.pi, charge=1, polarization="LCP"
            )

    Args:
        name: The label of its column and of its kept fields; unique among
            the problem's sources and the model's ports.
        waist: :math:`w_0`, m, the same at every frequency.
        focus: The point the phase is referred to, m, model coordinates.
        theta: The angle of the beam axis (the propagation direction) from
            +z, rad, in :math:`[0, \pi]`, as for `PlaneWave`.
        phi: Its azimuth from +x, rad.
        charge: The topological charge :math:`\ell`, an integer with
            :math:`|\ell| \le 20`; the phase is :math:`e^{-i\ell\phi}`
            about the propagation direction.
        polarization: ``"TE"``, ``"TM"``, ``"RCP"``, ``"LCP"``, a Jones pair
            :math:`(a_\mathrm{TM}, a_\mathrm{TE})`, or, with ``charge=0``,
            ``"radial"`` or ``"azimuthal"``.

    Raises:
        TypeError: ``name`` is not a non-empty string, or ``charge`` is a
            bool or not an integer.
        ValueError: ``waist`` is not finite and positive, ``focus`` is not 3
            finite coordinates, ``theta`` is outside :math:`[0, \pi]`,
            :math:`|\ell| > 20`, ``polarization`` is not one of the values
            or a finite nonzero pair, or it is ``"radial"`` or
            ``"azimuthal"`` with a charge.
        NonDifferentiableError: A parameter is computed inside `jax.grad`,
            `jax.jit` or `jax.vmap`; source parameters are fixed values.
    """

    name: str
    waist: float
    focus: tuple[float, float, float]
    theta: float
    phi: float
    charge: int
    polarization: Polarization | tuple[complex, complex] | str

    def __init__(
        self,
        name: str,
        *,
        waist: float,
        focus: Sequence[float] = (0.0, 0.0, 0.0),
        theta: float,
        phi: float = 0.0,
        charge: int = 0,
        polarization: Polarization | tuple[complex, complex] | str,
    ) -> None:
        """Validate and normalize (see the class docstring)."""
        from gfem._vortex import MAX_CHARGE

        w0 = static_float(waist, "LaguerreGaussianBeam.waist", _FIXED)
        if w0 <= 0:
            raise ValueError(f"LaguerreGaussianBeam.waist must be > 0 m, got {w0}.")
        ell = _charge(charge, "LaguerreGaussianBeam.charge")
        if abs(ell) > MAX_CHARGE:
            raise ValueError(
                f"LaguerreGaussianBeam.charge is at most {MAX_CHARGE} in "
                f"magnitude (its special functions lose accuracy beyond), got "
                f"{ell}. Give the field as a gfem.IncidentField."
            )
        pol = _polarization(polarization, "LaguerreGaussianBeam", vector=True)
        if pol in VECTOR_POLARIZATIONS and ell:
            raise ValueError(
                f"LaguerreGaussianBeam.polarization {pol!r} needs charge=0, got "
                f"charge={ell}: a radial or azimuthal beam has no vortex of its "
                "own. Use a circular or Jones polarization for a charge."
            )
        _set(
            self,
            name=_name(name, "LaguerreGaussianBeam"),
            waist=w0,
            focus=_point(focus, "LaguerreGaussianBeam.focus"),
            theta=_angle(theta, "LaguerreGaussianBeam.theta", polar=True),
            phi=_angle(phi, "LaguerreGaussianBeam.phi", polar=False),
            charge=ell,
            polarization=pol,
        )

    def reference_intensity(self, frequency: float, *, model: Any) -> float:
        r"""The intensity `gfem.cross_sections` divides by, W/m².

        The focal intensity :math:`|E(r_f)|^2/(2\eta)` of the
        `GaussianBeam` of the same waist, in the model's background at
        ``frequency``: the same for every charge and polarization, and
        equal to that beam's `GaussianBeam.focal_intensity`. The beam's own
        focal intensity is zero or varies by orders of magnitude with the
        polarization, so it is no reference.

        Args:
            frequency: Hz.
            model: The model the beam lights, whose background
                (``Model(background=...)``) it travels in.

        Raises:
            TypeError: ``model`` is not a `gfem.Model`.
            ValueError: The model has no background, or (3D) :math:`k w_0 <
                0.2`, too tight to normalize.
            NotImplementedError: A layered or lossy background.
        """
        from gfem import _vortex

        background = _background(model, self.name, "LaguerreGaussianBeam")
        return _vortex.reference_intensity(self, background, frequency)

    def __repr__(self) -> str:
        return (
            f"LaguerreGaussianBeam({self.name!r}, waist={self.waist!r}, "
            f"focus={self.focus!r}, theta={self.theta!r}, phi={self.phi!r}, "
            f"charge={self.charge!r}, polarization={self.polarization!r})"
        )


@dataclasses.dataclass(frozen=True, init=False)
class BesselBeam:
    r"""A Bessel beam: a cone of plane waves about an axis, of one peak field each.

    The beam is the azimuthal mean of the plane waves whose directions make
    the half-angle :math:`\theta_0` (``cone_angle``) with its axis, each of
    peak field ``amplitude`` :math:`E_0` in the layer the beam comes from,
    with the phase :math:`e^{-i\ell\phi_s}` of the topological charge
    :math:`\ell` (`gfem.conventions`, Incident fields) and the Jones pair of
    ``polarization`` turned with the azimuth :math:`\phi_s` of each wave about
    the axis, as for `LaguerreGaussianBeam`. In a homogeneous medium of
    wavenumber :math:`k` and :math:`k_t = k\sin\theta_0` the field is a ring
    pattern of Bessel functions :math:`J_n(k_t\rho)` that does not diffract; in
    a layered background (`gfem.Background`) each wave is the transfer matrix's
    whole solution, as for `PlaneWave`, and the field is exact to round-off at
    any charge. As the cone closes and for
    :math:`\ell = 0` the beam tends to the `PlaneWave` of the same axis,
    polarization and amplitude, with an error of order :math:`\theta_0^2`.

    The beam carries infinite power: its intensity is that of one cone wave,
    :math:`|E_0|^2/(2\eta_\mathrm{in})` in the layer it comes from, which
    `gfem.cross_sections` divides by, and `gfem.beam_coupling` and a pump's
    ``incident_power`` refuse it. The scattered far field of its column is
    read, its radar cross section is a plane wave's.

    The background is a lossless homogeneous material or a stack whose
    incidence layer is lossless, and a layered background needs the axis along
    :math:`\pm z` (``theta`` 0 or :math:`\pi`), from above over a ground
    plane; `gfem.solve` refuses anything else.

    Example:
        A cone of 20 degrees coming down the z axis, with a charge of 2 and
        left-handed polarization, referred to the origin::

            beam = gfem.BesselBeam(
                "cone",
                cone_angle=np.radians(20),
                theta=np.pi,
                charge=2,
                polarization="LCP",
            )

    Args:
        name: The label of its column and of its kept fields; unique among
            the problem's sources and the model's ports.
        cone_angle: :math:`\theta_0`, rad, in the open interval
            :math:`(0, \pi/2)`, between the axis and each cone wave, in the layer
            the beam comes from; the same at every frequency.
        center: A point on the axis, m, model coordinates, where the phase is
            referred.
        theta: The angle of the beam axis (the propagation direction) from
            +z, rad, in :math:`[0, \pi]`, as for `PlaneWave`.
        phi: Its azimuth from +x, rad.
        charge: The topological charge :math:`\ell`, any integer; the phase
            is :math:`e^{-i\ell\phi_s}` about the propagation direction.
        polarization: ``"TE"``, ``"TM"``, ``"RCP"``, ``"LCP"``, a Jones pair
            :math:`(a_\mathrm{TM}, a_\mathrm{TE})`, or, with ``charge=0``,
            ``"radial"`` or ``"azimuthal"``.
        amplitude: :math:`E_0`, the peak field of each cone wave, V/m, in the
            layer the beam comes from; complex for a phase.

    Raises:
        TypeError: ``name`` is not a non-empty string, or ``charge`` is a
            bool or not an integer.
        ValueError: ``cone_angle`` is outside :math:`(0, \pi/2)`, ``center``
            is not 3 finite coordinates, ``theta`` is outside
            :math:`[0, \pi]`, an angle or the amplitude is not finite,
            ``polarization`` is not one of the values or a finite nonzero
            pair, or it is ``"radial"`` or ``"azimuthal"`` with a charge.
        NonDifferentiableError: A parameter is computed inside `jax.grad`,
            `jax.jit` or `jax.vmap`; source parameters are fixed values.
    """

    name: str
    cone_angle: float
    center: tuple[float, float, float]
    theta: float
    phi: float
    charge: int
    polarization: Polarization | tuple[complex, complex] | str
    amplitude: complex

    def __init__(
        self,
        name: str,
        *,
        cone_angle: float,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        theta: float,
        phi: float = 0.0,
        charge: int = 0,
        polarization: Polarization | tuple[complex, complex] | str,
        amplitude: complex = 1.0,
    ) -> None:
        """Validate and normalize (see the class docstring)."""
        cone = static_float(cone_angle, "BesselBeam.cone_angle", _FIXED)
        if not 0.0 < cone < math.pi / 2:
            raise ValueError(
                "BesselBeam.cone_angle must lie in the open interval (0, pi/2) rad "
                f"(the half-angle between the axis and each cone wave), got {cone}."
            )
        ell = _charge(charge, "BesselBeam.charge")
        pol = _polarization(polarization, "BesselBeam", vector=True)
        if pol in VECTOR_POLARIZATIONS and ell:
            raise ValueError(
                f"BesselBeam.polarization {pol!r} needs charge=0, got "
                f"charge={ell}: a radial or azimuthal beam has no vortex of its "
                "own. Use a circular or Jones polarization for a charge."
            )
        _set(
            self,
            name=_name(name, "BesselBeam"),
            cone_angle=cone,
            center=_point(center, "BesselBeam.center"),
            theta=_angle(theta, "BesselBeam.theta", polar=True),
            phi=_angle(phi, "BesselBeam.phi", polar=False),
            charge=ell,
            polarization=pol,
            amplitude=_complex(amplitude, "BesselBeam.amplitude"),
        )

    def __repr__(self) -> str:
        amplitude = "" if self.amplitude == 1 else f", amplitude={self.amplitude!r}"
        return (
            f"BesselBeam({self.name!r}, cone_angle={self.cone_angle!r}, "
            f"center={self.center!r}, theta={self.theta!r}, phi={self.phi!r}, "
            f"charge={self.charge!r}, polarization={self.polarization!r}{amplitude})"
        )


def _background(model: Any, name: str, owner: str = "GaussianBeam") -> Any:
    """The background of ``model``, which a beam's focal values read."""
    from gfem.model import Model

    if not isinstance(model, Model):
        raise TypeError(
            f"The {owner} {name!r} reads its medium from model= a "
            f"gfem.Model, got {type(model).__name__}."
        )
    if model.background is None:
        raise ValueError(
            f"The {owner} {name!r} travels in the model's background: "
            "give it one, Model(background=...)."
        )
    return model.background


def qualified(function: Callable) -> str:
    module = getattr(function, "__module__", None)
    name = getattr(function, "__qualname__", None) or type(function).__qualname__
    return f"{module}.{name}" if module else name


@dataclasses.dataclass(frozen=True, init=False, eq=False)
class IncidentField:
    r"""An incident field given by a function of position and frequency.

    Without ``parameters``, ``function(points, frequency)`` takes ``points``,
    an ``(n, 3)`` real array of positions in m (model coordinates), and
    ``frequency`` in Hz, and returns the ``(n, 3)`` complex incident electric
    field there, peak V/m under :math:`e^{+i\omega t}`. It must be a pure
    function of its arguments, NumPy in and out; gfem does not differentiate
    through it.

    With ``parameters``, a pytree of numbers (an angle, an amplitude, a
    waist), ``function(points, frequency, parameters)`` returns the same
    field and must be written with `jax.numpy`, so that `jax.grad` of a
    solve reaches the parameters: gfem differentiates it by `jax.vjp` at the
    moment points. The function receives the parameters as NumPy arrays in a
    forward solve and as JAX tracers in that `jax.vjp`; gfem does not ``jax.jit``
    it. Each leaf is a float or complex number or array, and a leaf that
    `jax.grad` traces is differentiated. The parameters are differentiated
    through the port waves, the kept fields and ``e_field(part=...)`` of a
    uniform-sweep `gfem.Driven` solve; a reader of the field as fixed numbers
    (cross sections, corrected power flow, far field, multipoles, beam
    coupling, optical force) refuses traced parameters. Bind fixed settings,
    integers or strings with `functools.partial` of a module-level function:
    it still pickles for frequency workers, which need ``jax.numpy`` imported
    at module level of that module.

    Two incident fields are equal when their name, parameters and ``function``
    are: ``function`` is compared by identity, so pass a module-level function
    (a lambda, or a `functools.partial` rebuilt at each call, is a new function
    each time and misses the solve cache).

    The field must be a solution of Maxwell's equations in the background
    stack (``Model(background=...)``) at that frequency: gfem does not check
    it. On a 2D model it must also be uniform along :math:`z`, also unchecked:
    the solve reads :math:`E_z` (``"Ez"``) or, through :math:`E`,
    :math:`H_z` (``"Hz"``) at :math:`z = 0`. Its node-coordinate gradient
    (``jax.grad`` by ``mesh.nodes``) differences the function at the concrete
    parameters: a fourth-order
    central difference of step :math:`10^{-3}/k_{\max}` along each axis (12
    calls on the moment points), :math:`k_{\max}` the largest wavenumber of
    the background stack, so the function must be smooth at that scale.

    On an adaptive sweep (``Driven(sweep="adaptive")``) the function is also
    called at frequencies between those of ``frequency``, within their band
    (the nodes of its Chebyshev expansion): a function defined only at the
    grid's frequencies, a table lookup, must interpolate there. Traced
    ``parameters`` are refused there (``sweep="uniform"``, or
    `jax.lax.stop_gradient`).

    A result holding one cannot be written to a file (`gfem.Job.to_json`,
    result bundles), and a solve cache passes it by with a
    `gfem.SolveCacheWarning`: the function is code, not data. `tabulate` samples
    it on a model's mesh into a `gfem.TabulatedIncidentField`, which is data:
    solve with that one to save or cache the problem. Across MPI
    ranks each rank calls it on its own points, so it must be the same
    function on every rank. Over frequency workers it must load in a
    spawned process: a function at module level of a script or an
    importable module, not a lambda or one defined in a notebook
    (`ValueError` before any worker starts).

    Args:
        name: The label of its column and of its kept fields; unique among
            the problem's sources and the model's ports.
        function: ``(points, frequency) -> E``, or
            ``(points, frequency, parameters) -> E`` with ``parameters``.
        parameters: A pytree of float or complex numbers and arrays, or
            ``None`` (the two-argument function).

    Raises:
        TypeError: ``name`` is not a non-empty string, ``function`` is not
            callable, or a leaf of ``parameters`` is not a float or complex
            number or array (the message names its path).
    """

    name: str
    function: Callable[..., np.ndarray]
    parameters: Any = None

    def __init__(
        self,
        name: str,
        function: Callable[..., np.ndarray],
        parameters: Any = None,
    ) -> None:
        """Validate (see the class docstring)."""
        if not callable(function):
            raise TypeError(
                "IncidentField.function must be callable as function(points, "
                f"frequency) -> E, got {type(function).__name__}."
            )
        _set(
            self,
            name=_name(name, "IncidentField"),
            function=function,
            parameters=_field_parameters(parameters),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, IncidentField):
            return NotImplemented
        if self.name != other.name or self.function != other.function:
            return False
        mine, theirs = self.parameters, other.parameters
        la, ta = jax.tree.flatten(mine)
        lb, tb = jax.tree.flatten(theirs)
        if ta != tb:
            return False
        return all(
            a is b
            if is_traced(a) or is_traced(b)
            else bool(np.array_equal(np.asarray(a), np.asarray(b)))
            for a, b in zip(la, lb, strict=True)
        )

    def __hash__(self) -> int:
        return hash((self.name, self.function))

    def tabulate(
        self,
        model: Any,
        frequency: float | Sequence[float],
        *,
        order: int = 2,
        sweep: Literal["uniform", "adaptive"] = "uniform",
    ) -> TabulatedIncidentField:
        r"""This field's values on ``model``'s mesh, as data that can be saved.

        Runs the checks of a solve first (the model's topology, and that the
        field is negligible where it must be), then evaluates the function at
        every point a ``gfem.Driven(frequency, order=order, sweep=sweep,
        sources=...)`` solve on ``model`` reads it at: the moment points of
        the physical region (the interpolation points of its load and of its
        kept fields), its mesh vertices, and the faces where the field must
        vanish. A solve with the result gives the port waves and fields of a
        solve with the function, to solver round-off, and the result can be
        written to a file or cached. A parametric field is sampled at its
        concrete parameters.

        Each frequency stores the field at 2.0, 2.4 and 2.7 moment points per
        unknown of the solve space at Nédélec order :math:`p = 1`, 2 and 3
        (48 bytes each, 6 to 8 times the coefficients of a kept field), plus
        24 bytes per point once. Tabulate serially, on the global mesh: every
        MPI rank then reads the whole table.

        Args:
            model: The `gfem.Model` to solve; its ``background`` is the
                medium the function describes.
            frequency: Frequency or frequencies of the sweep, Hz.
            order: The Nédélec order of the solve, 1 or more.
            sweep: ``"uniform"`` for a table valid at ``frequency`` only;
                ``"adaptive"`` also tabulates the frequencies between them
                that an adaptive sweep over the same grid evaluates (the nodes
                of its Chebyshev expansion), at most about twice the grid.

        Returns:
            The table, bound to this mesh, order and set of frequencies.

        Raises:
            TypeError: ``model`` is not a `gfem.Model`.
            ValueError: A frequency is not positive and finite or is repeated,
                ``order`` is below 1, ``sweep`` is unknown, the model has no
                background, or the solve would refuse the field on this model
                (no radiating truncation, the field not negligible at the
                layer, a port or a wall).
            NonDifferentiableError: The parameters, the frequencies, the
                nodes or the background planes are computed inside `jax.grad`,
                `jax.jit` or `jax.vmap`: a table is sampled at concrete
                values.
        """
        from gfem._dim2 import refuse_entry
        from gfem._engine.incident import tabulate

        refuse_entry(getattr(model, "mesh", None), "IncidentField.tabulate")
        return tabulate(self, model, frequency, order=order, sweep=sweep)

    def __repr__(self) -> str:
        shown = (
            ""
            if self.parameters is None
            else f", parameters={jax.tree.structure(self.parameters)}"
        )
        function = qualified(self.function)
        return f"IncidentField({self.name!r}, function={function}{shown})"


def _field_parameters(parameters: Any) -> Any:
    """The parameters with concrete leaves as arrays, each leaf checked inexact."""
    if parameters is None:
        return None
    paths, treedef = jax.tree_util.tree_flatten_with_path(parameters)
    leaves = []
    for path, leaf in paths:
        where = jax.tree_util.keystr(path) or "(the whole value)"
        if is_traced(leaf):
            dtype = leaf.dtype
            value = leaf
        else:
            try:
                value = np.asarray(leaf)
            except (TypeError, ValueError):
                value = np.asarray(0)  # reported below, as an integer leaf
            dtype = value.dtype
        if not np.issubdtype(dtype, np.inexact):
            raise TypeError(
                f"IncidentField.parameters{where} must be a float or complex "
                f"number or array, got {type(leaf).__name__} of dtype {dtype}. "
                "Bind fixed settings (integers, strings) with functools.partial "
                "of a module-level function."
            )
        leaves.append(value)
    return jax.tree.unflatten(treedef, leaves)


#: The relative gap under which two frequencies of a table are one frequency.
#: A solve takes :math:`f \to \omega = 2\pi f \to \omega/2\pi`, which moves a
#: frequency by a few units of :math:`2\times10^{-16}` relative; a frequency of
#: a sweep is never this close to another one it means.
_SAME_FREQUENCY = 1e-12
#: The distance, as a fraction of a table's extent, under which a point asked
#: for is a point of the table: far above the round-off of coordinates
#: computed twice (:math:`10^{-16}` of the extent), far below any mesh
#: spacing a solve resolves (the finest mesh is about :math:`10^{-4}` of its
#: extent). The precedent of the polarization sources' own points.
_SAME_POINT = 1e-8


def _frozen(value: Any, dtype: type, shape: str, what: str, owner: str) -> np.ndarray:
    """``value`` as a read-only array of ``dtype`` that is finite."""
    if is_traced(value):
        raise NonDifferentiableError(
            f"{owner}.{what} is computed inside jax.grad, jax.jit or jax.vmap: a "
            "table holds concrete values. Tabulate outside the transformed function."
        )
    out = np.asarray(value, dtype)
    if not np.isfinite(out).all():
        raise ValueError(f"{owner}.{what} must be finite ({shape}).")
    return readonly(out) if out.flags.writeable else out


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class TabulatedIncidentField:
    r"""An incident field saved as its values at the points a solve reads it at.

    Built by `gfem.IncidentField.tabulate`, not by hand: it holds the electric
    field :math:`E` of a function at the interpolation points of a model's
    mesh and Nédélec order, per frequency, and the magnetic field :math:`H`
    at the faces where a perfect magnetic wall asks for it. A solve looks the
    values up by coordinates: its load, its kept fields and its checks read
    exactly the numbers the function gave, so the solve is the function's, to
    solver round-off. It is data (arrays, a name, an order), so a job or a
    result holding one can be written to a file and a solve cache keys on it.
    As for `gfem.IncidentField`, the field must solve Maxwell's equations in
    the model's background stack, which gfem does not check, and a
    `gfem.Driven` solve of it takes ``intensity=`` where a measurement needs
    one.

    Its arrays are compared by identity, not by value: a table rebuilt by
    another `gfem.IncidentField.tabulate` call is a new table and a solve of
    it traces again.

    It is bound to the mesh, the order and the frequencies it was tabulated
    on: the solve refuses (``ValueError``, before any factorization) another
    order, a mesh whose points it does not hold (other or moved nodes, a
    layer that shrank), a frequency it does not hold, and an adaptive sweep
    over a table tabulated with ``sweep="uniform"``. A table that holds more
    points than the solve reads works. Its gradient by the node coordinates
    is refused, since only the values at the points are stored; material and
    design gradients are unchanged.

    Attributes:
        name: The label of its column and of its kept fields; unique among
            the problem's sources and the model's ports.
        order: The Nédélec order of the solve it was tabulated for.
        frequencies: The frequencies it holds, Hz.
        points: ``(n, 3)`` the points of :math:`E`, m, distinct.
        values: ``(n_freq, n, 3)`` complex peak :math:`E` there, V/m, under
            :math:`e^{+i\omega t}`.
        h_points: ``(m, 3)`` the points of :math:`H`, m.
        h_values: ``(n_freq, m, 3)`` complex peak :math:`H` there, A/m.

    Raises:
        TypeError: ``name`` is not a non-empty string.
        ValueError: ``order`` is below 1, a frequency is not positive and
            finite or is repeated, or an array has the wrong shape or a
            non-finite value.
        NonDifferentiableError: A value is computed inside `jax.grad`,
            `jax.jit` or `jax.vmap`.
    """

    name: str
    order: int
    frequencies: tuple[float, ...]
    points: np.ndarray
    values: np.ndarray
    h_points: np.ndarray
    h_values: np.ndarray
    # the lookups built on use (KD-trees, per-frequency slices), never written
    _state: dict[str, Any] = dataclasses.field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate and freeze (see the class docstring)."""
        owner = "TabulatedIncidentField"
        _name(self.name, owner)
        if (
            isinstance(self.order, bool)
            or int(self.order) != self.order
            or self.order < 1
        ):
            raise ValueError(f"{owner}.order must be an integer of 1 or more.")
        freq = _frozen(self.frequencies, float, "(n_freq,)", "frequencies", owner)
        if freq.ndim != 1 or len(freq) == 0 or (freq <= 0).any():
            raise ValueError(
                f"{owner}.frequencies must be one or more positive frequencies in Hz, "
                f"got {freq!r}."
            )
        ordered = np.sort(freq)
        if (np.diff(ordered) <= _SAME_FREQUENCY * ordered[1:]).any():
            raise ValueError(f"{owner}.frequencies must be distinct, got {freq!r}.")
        n = len(freq)
        arrays = {}
        for kind, points, values in (
            ("", self.points, self.values),
            ("h_", self.h_points, self.h_values),
        ):
            p = _frozen(points, float, "(n, 3)", f"{kind}points", owner)
            v = _frozen(values, complex, "(n_freq, n, 3)", f"{kind}values", owner)
            if p.ndim != 2 or p.shape[1] != 3:
                raise ValueError(
                    f"{owner}.{kind}points must be (n, 3), got shape {p.shape}."
                )
            if v.shape != (n, len(p), 3):
                raise ValueError(
                    f"{owner}.{kind}values must be (n_freq, n, 3) = "
                    f"{(n, len(p), 3)}, got shape {v.shape}."
                )
            arrays[f"{kind}points"], arrays[f"{kind}values"] = p, v
        _set(
            self,
            order=int(self.order),
            frequencies=tuple(float(f) for f in freq),
            _state={},
            **arrays,
        )

    def __reduce__(self) -> tuple[Any, ...]:
        # a table pickles as its data (workers): the lookups are rebuilt on use
        return (
            type(self),
            (
                self.name,
                self.order,
                self.frequencies,
                self.points,
                self.values,
                self.h_points,
                self.h_values,
            ),
        )

    def __repr__(self) -> str:
        return (
            f"TabulatedIncidentField({self.name!r}, order={self.order}, "
            f"frequencies={len(self.frequencies)}, points={len(self.points)}, "
            f"h_points={len(self.h_points)})"
        )

    # the lookups

    def has_frequency(self, frequency: float) -> bool:
        """Whether the table holds ``frequency``, Hz, to a relative :math:`10^{-12}`."""
        return self._row(frequency) is not None

    def _row(self, frequency: float) -> int | None:
        gap = np.abs(np.asarray(self.frequencies) - float(frequency))
        near = gap <= _SAME_FREQUENCY * abs(float(frequency))
        return int(np.argmax(near)) if near.any() else None

    def at(self, frequency: float) -> TabulatedIncidentField:
        """The table at one frequency: its kept fields' incident part.

        The slice is made once per frequency, so that the static pytree of
        a kept field stays the same object between readers. It shares the
        arrays.

        Raises:
            ValueError: The table does not hold ``frequency``.
        """
        row = self._row(frequency)
        if row is None:
            raise ValueError(self._no_frequency(frequency))
        if len(self.frequencies) == 1:
            return self
        slices = self._state.setdefault("slices", {})
        if row not in slices:
            slices[row] = TabulatedIncidentField(
                self.name,
                self.order,
                self.frequencies[row : row + 1],
                self.points,
                self.values[row : row + 1],
                self.h_points,
                self.h_values[row : row + 1],
            )
        return slices[row]

    def _no_frequency(self, frequency: float) -> str:
        held = self.frequencies
        return (
            f"The TabulatedIncidentField {self.name!r} holds no values at "
            f"{float(frequency):.12g} Hz (it holds {len(held)} frequencies from "
            f"{min(held):.12g} to {max(held):.12g} Hz). Tabulate the field at the "
            "frequencies of the solve; for an adaptive sweep, tabulate with "
            "sweep='adaptive' and the same grid."
        )

    def _tree(self, kind: str) -> tuple[Any, float]:
        """The KD-tree of the points of ``kind`` ("e" or "h") and its tolerance."""
        if kind not in self._state:
            from scipy.spatial import KDTree

            points = self.points if kind == "e" else self.h_points
            tol = (
                _SAME_POINT * float(np.ptp(points, axis=0).max())
                if len(points)
                else 0.0
            )
            tree = KDTree(points) if len(points) else None
            self._state[kind] = (tree, tol)
        return self._state[kind]

    def _nearest(self, kind: str, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The index of the table point of each query point, and whether it is one."""
        tree, tol = self._tree(kind)
        query = np.asarray(query, float).reshape(-1, 3)
        if tree is None:
            return np.zeros(len(query), int), np.zeros(len(query), bool)
        distance, index = tree.query(query)
        return index, distance <= tol

    def missing(self, query: np.ndarray) -> np.ndarray:
        """The ``(k, 3)`` points of ``query`` that are not points of :math:`E`."""
        query = np.asarray(query, float).reshape(-1, 3)
        _, found = self._nearest("e", query)
        return query[~found]

    def _lookup(self, kind: str, query: np.ndarray, frequency: float) -> np.ndarray:
        row = self._row(frequency)
        if row is None:
            raise ValueError(self._no_frequency(frequency))
        query = np.asarray(query, float).reshape(-1, 3)
        index, found = self._nearest(kind, query)
        if not found.all():
            first = query[~found][0]
            field = "E" if kind == "e" else "H"
            raise ValueError(
                f"The TabulatedIncidentField {self.name!r} holds no {field} at the "
                f"point ({first[0]:.6g}, {first[1]:.6g}, {first[2]:.6g}) m, one of "
                f"{int((~found).sum())} the solve reads: it holds the points of the "
                "mesh, the order and the walls it was tabulated on. Tabulate the "
                "field on this model, IncidentField.tabulate(model, ...)."
            )
        table = self.values if kind == "e" else self.h_values
        return table[row][index]

    def _electric(self, points: np.ndarray, frequency: float) -> np.ndarray:
        """:math:`E` at ``points``, ``(n, 3)`` V/m."""
        return self._lookup("e", points, frequency)

    def _magnetic(self, points: np.ndarray, frequency: float) -> np.ndarray:
        """:math:`H` at ``points``, ``(n, 3)`` A/m."""
        return self._lookup("h", points, frequency)


# --- point dipoles -----------------------------------------------------------------


@dataclasses.dataclass(frozen=True, init=False, repr=False)
class _PointDipole:
    """A point source's name, position and moment (see the two dipoles)."""

    name: str
    position: tuple[float, ...]
    moment: tuple[complex, complex, complex]

    def __init__(
        self, name: str, *, position: Sequence[float], moment: Sequence[complex]
    ) -> None:
        """Validate and normalize (see the class docstring)."""
        owner = type(self).__name__
        _set(
            self,
            name=_name(name, owner),
            position=_position(position, f"{owner}.position"),
            moment=_moment(moment, f"{owner}.moment"),
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self.name!r}, position={self.position!r}, "
            f"moment={self.moment!r})"
        )


@dataclasses.dataclass(frozen=True, init=False, repr=False)
class ElectricDipole(_PointDipole):
    r"""A point electric dipole of moment :math:`p` (C·m) at a position (m).

    Its current is :math:`J = i\omega p\,\delta(r - r_0)` under
    :math:`e^{+i\omega t}`, with :math:`p` the same at every frequency; an
    antenna current moment :math:`Il` (A·m) is :math:`p = Il/(i\omega)`
    (`gfem.conventions`, Point dipoles).

    A 2-coordinate ``position`` makes it a z-uniform line dipole of a 2D model,
    whose moment is per unit length, :math:`p'` in C (`gfem.conventions`, Line
    dipoles on a 2D model).

    Args:
        name: The label of its column and of its kept fields; unique among
            the problem's sources and the model's ports.
        position: :math:`r_0`, m, model coordinates: 3 on a 3D model, 2
            :math:`(x, y)` on a 2D one.
        moment: :math:`p`, 3 complex components, C·m (C·m/m on a 2D model):
            orientation and magnitude.

    Raises:
        TypeError: ``name`` is not a non-empty string.
        ValueError: ``position`` is not 2 or 3 finite values, or ``moment`` is
            not 3.
        NonDifferentiableError: A parameter is computed inside `jax.grad`,
            `jax.jit` or `jax.vmap`; source parameters are fixed values.
    """


@dataclasses.dataclass(frozen=True, init=False, repr=False)
class MagneticDipole(_PointDipole):
    r"""A point magnetic dipole of moment :math:`m` (A·m²) at a position (m).

    Its current is :math:`J = \nabla\times(m\,\delta(r - r_0))`, the
    magnetic current :math:`M = i\omega\mu_0 m\,\delta(r - r_0)` under
    :math:`e^{+i\omega t}`, with :math:`m` the same at every frequency
    (`gfem.conventions`, Point dipoles).

    A 2-coordinate ``position`` makes it a z-uniform line dipole of a 2D model,
    whose moment is per unit length, :math:`m'` in A·m (`gfem.conventions`,
    Line dipoles on a 2D model).

    Args:
        name: The label of its column and of its kept fields; unique among
            the problem's sources and the model's ports.
        position: :math:`r_0`, m, model coordinates: 3 on a 3D model, 2
            :math:`(x, y)` on a 2D one.
        moment: :math:`m`, 3 complex components, A·m² (A·m²/m on a 2D model):
            orientation and magnitude.

    Raises:
        TypeError: ``name`` is not a non-empty string.
        ValueError: ``position`` is not 2 or 3 finite values, or ``moment`` is
            not 3.
        NonDifferentiableError: A parameter is computed inside `jax.grad`,
            `jax.jit` or `jax.vmap`; source parameters are fixed values.
    """


# --- line and surface currents -----------------------------------------------------

#: Relative size of a density's component along a sheet's normal that still
#: counts as tangent: round-off of a cross product of unit-size sides is
#: about 1e-16, so 1e-9 accepts a density built from rounded angles only.
_TANGENT = 1e-9


def _vector_leaf(value: Any, what: str, *, unit: str) -> Any:
    """A real 3-vector as a leaf: a read-only float array, or the traced array."""
    if is_traced(value):
        out = jnp.asarray(value)
        if out.shape != (3,):
            raise ValueError(f"{what} must be 3 {unit}, got shape {out.shape}.")
        return out
    return readonly(np.asarray(_point(value, what), float))


def _amplitude_leaves(value: Any, what: str, shape: tuple[int, ...]) -> tuple[Any, Any]:
    """The real and imaginary parts of a complex amplitude, as leaves.

    A traced value stays traced (its parts are `jnp.real` and `jnp.imag`, which
    carry the cotangents of both directions); a concrete one is checked for its
    shape and for finiteness.
    """
    if is_traced(value):
        z = jnp.asarray(value)
        if z.shape != shape:
            raise ValueError(f"{what} must have shape {shape}, got {z.shape}.")
        return jnp.real(z), jnp.imag(z)
    if shape:
        z = np.asarray(_moment(value, what), complex)
    else:
        z = np.asarray(_complex(value, what), complex)
    return readonly(np.real(z).astype(float)), readonly(np.imag(z).astype(float))


def _read_vector(leaf: Any) -> Any:
    """A leaf vector as a tuple of floats when concrete, else as it is."""
    if is_traced(leaf):
        return leaf
    return tuple(float(x) for x in np.asarray(leaf, float))


def _join(re: Any, im: Any, *, shape: tuple[int, ...]) -> Any:
    """The complex amplitude of its real and imaginary leaves."""
    if is_traced(re) or is_traced(im):
        return re + 1j * im
    if shape:
        return tuple(
            complex(a, b)
            for a, b in zip(np.asarray(re, float), np.asarray(im, float), strict=True)
        )
    return complex(float(re), float(im))


def _frozen_key(source: Any) -> tuple | None:
    """The concrete values of a current as a hashable key, ``None`` if traced."""
    leaves = jax.tree.leaves(source)
    if any(is_traced(leaf) for leaf in leaves):
        return None
    return (
        type(source).__name__,
        source.name,
        # + 0.0 turns -0.0 into 0.0: equal sources must have equal bytes
        *((np.asarray(leaf, float) + 0.0).tobytes() for leaf in leaves),
        getattr(source, "sides", None),
    )


def check_current_values(source: LineCurrent | SurfaceCurrent) -> None:
    """Refuse a current whose values are not finite, a degenerate line or a patch.

    The constructor checks concrete values; a source built from traced ones is
    checked here, at the solve, where the values are concrete.

    Raises:
        ValueError: A value is not finite, a line has zero length or a density
            has a component along the patch's normal.
    """
    if isinstance(source, LineCurrent):
        r0, r1 = (np.asarray(v, float) for v in (source.start, source.end))
        _finite(r0, "LineCurrent.start")
        _finite(r1, "LineCurrent.end")
        _finite(np.asarray(source.current), "LineCurrent.current")
        if np.array_equal(r0, r1):
            raise ValueError(
                f"LineCurrent.end must differ from start, got {tuple(r0)!r} twice: a "
                "line of zero length carries no current moment."
            )
        return
    _finite(np.asarray(source.corner, float), "SurfaceCurrent.corner")
    k = np.asarray(source.density, complex)
    _finite(k, "SurfaceCurrent.density")
    a, b = (np.asarray(v, float) for v in source.sides)
    cross = np.cross(a, b)
    normal = cross / float(np.linalg.norm(cross))
    for part, what in ((np.real, "real"), (np.imag, "imaginary")):
        v = part(k)
        if abs(float(v @ normal)) > _TANGENT * float(np.linalg.norm(v)):
            raise ValueError(
                f"SurfaceCurrent.density must be tangent to the patch: its "
                f"{what} part has a component {float(v @ normal):.3g} A/m along "
                f"the normal a x b (|K| = {float(np.linalg.norm(v)):.3g} A/m)."
            )


def _finite(value: np.ndarray, what: str) -> None:
    if not np.isfinite(value).all():
        raise ValueError(f"{what} must be finite, got {value}.")


@dataclasses.dataclass(frozen=True, init=False, eq=False, repr=False)
class LineCurrent:
    r"""A straight filament carrying a uniform current :math:`I` (A).

    The current flows from ``start`` to ``end`` (:math:`C`, of unit tangent
    :math:`\hat t`): :math:`J = I\,\hat t\,\delta_C`, a peak phasor under
    :math:`e^{+i\omega t}`, the same at every frequency. Its current moment
    is :math:`I(r_1 - r_0)` (A·m): a short one equals
    `gfem.ElectricDipole` of moment :math:`p = Il/(i\omega)`
    (`gfem.conventions`, Line and surface currents). It may cross interior
    faces and material interfaces, and touch or end on boundary faces (a
    monopole feed ending on a ground plane), but stays in lossless,
    isotropic, constant `gfem.Material` regions, out of a perfectly matched
    layer and inside the solve domain (checked at the solve). Its column
    gives emitted power, port waves and kept fields as a dipole's, except
    the Purcell factor.

    ``start``, ``end`` and the current may be computed inside `jax.grad` on a
    uniform sweep: the current enters as its real and imaginary parts, whose
    gradients are those of the emitted power and the port waves.

    Args:
        name: The label of its column and of its kept fields; unique among
            the problem's sources and the model's ports.
        start: :math:`r_0`, m, model coordinates.
        end: :math:`r_1`, m, model coordinates; not equal to ``start``.
        current: :math:`I`, one complex number, A.

    Raises:
        TypeError: ``name`` is not a non-empty string.
        ValueError: ``start``, ``end`` or ``current`` is not finite, or the
            line has zero length (concrete values; traced ones are checked at
            the solve).
    """

    name: str
    start: Any
    end: Any
    current_re: Any
    current_im: Any

    def __init__(
        self,
        name: str,
        *,
        start: Sequence[float],
        end: Sequence[float],
        current: complex,
    ) -> None:
        """Validate and normalize (see the class docstring)."""
        r0 = _vector_leaf(start, "LineCurrent.start", unit="coordinates")
        r1 = _vector_leaf(end, "LineCurrent.end", unit="coordinates")
        re, im = _amplitude_leaves(current, "LineCurrent.current", ())
        _set(
            self,
            name=_name(name, "LineCurrent"),
            start=r0,
            end=r1,
            current_re=re,
            current_im=im,
        )
        if not any(is_traced(v) for v in (r0, r1, re, im)):
            check_current_values(self)

    @property
    def current(self) -> Any:
        """:math:`I`, a complex number (the traced value when computed)."""
        return _join(self.current_re, self.current_im, shape=())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LineCurrent):
            return NotImplemented
        mine, theirs = _frozen_key(self), _frozen_key(other)
        if mine is None or theirs is None:
            return self is other
        return mine == theirs

    def __hash__(self) -> int:
        key = _frozen_key(self)
        return hash(key) if key is not None else id(self)

    def __repr__(self) -> str:
        return (
            f"LineCurrent({self.name!r}, start={_read_vector(self.start)!r}, "
            f"end={_read_vector(self.end)!r}, current={self.current!r})"
        )


register_fields(LineCurrent, ("start", "end", "current_re", "current_im"))


@dataclasses.dataclass(frozen=True, init=False, eq=False, repr=False)
class SurfaceCurrent:
    r"""A parallelogram carrying a uniform tangent surface current :math:`K` (A/m).

    The patch is :math:`\{r_c + s\,a + t\,b,\ s, t\in[0, 1]\}` and
    :math:`J = K\,\delta_S`, a peak phasor under :math:`e^{+i\omega t}`,
    the same at every frequency. :math:`K` must be tangent: its component
    along :math:`\hat n = a\times b/|a\times b|` is at most
    :math:`10^{-9}|K|`, for the real and the imaginary part. It may lie in a
    mesh face plane, cross faces and interfaces and touch boundary faces; the
    placement rules are those of `gfem.LineCurrent`.

    ``corner`` and ``density`` may be computed inside `jax.grad` on a uniform
    sweep; ``sides`` are fixed values (rotating the patch would turn it out of
    the tangent plane of a fixed :math:`K`).

    Args:
        name: The label of its column and of its kept fields; unique among
            the problem's sources and the model's ports.
        corner: :math:`r_c`, m, model coordinates.
        sides: :math:`(a, b)`, two 3-vectors in m, not parallel.
        density: :math:`K`, 3 complex components, A/m.

    Raises:
        TypeError: ``name`` is not a non-empty string.
        ValueError: A value is not finite, ``sides`` is not two 3-vectors with
            :math:`|a\times b| > 0`, or ``density`` is not tangent (concrete
            values; a traced ``density`` is checked at the solve).
        NonDifferentiableError: ``sides`` is computed inside `jax.grad`,
            `jax.jit` or `jax.vmap`.
    """

    name: str
    corner: Any
    sides: tuple[tuple[float, float, float], tuple[float, float, float]]
    density_re: Any
    density_im: Any

    def __init__(
        self,
        name: str,
        *,
        corner: Sequence[float],
        sides: Sequence[Sequence[float]],
        density: Sequence[complex],
    ) -> None:
        """Validate and normalize (see the class docstring)."""
        _check_traced(sides, "SurfaceCurrent.sides")
        try:
            pair = np.asarray(sides, float)
        except (TypeError, ValueError):
            pair = np.empty(0)
        if pair.shape != (2, 3):
            raise ValueError(
                f"SurfaceCurrent.sides must be two 3-vectors (a, b) in m, got "
                f"{sides!r}."
            )
        a = _point(pair[0], "SurfaceCurrent.sides[0]")
        b = _point(pair[1], "SurfaceCurrent.sides[1]")
        area = float(np.linalg.norm(np.cross(a, b)))
        if not area > 0.0:
            raise ValueError(
                "SurfaceCurrent.sides must span a parallelogram (a x b != 0), "
                f"got a={a!r}, b={b!r}."
            )
        c = _vector_leaf(corner, "SurfaceCurrent.corner", unit="coordinates")
        re, im = _amplitude_leaves(density, "SurfaceCurrent.density", (3,))
        _set(
            self,
            name=_name(name, "SurfaceCurrent"),
            corner=c,
            sides=(a, b),
            density_re=re,
            density_im=im,
        )
        if not any(is_traced(v) for v in (c, re, im)):
            check_current_values(self)

    @property
    def density(self) -> Any:
        """:math:`K`, 3 complex components (the traced array when computed)."""
        return _join(self.density_re, self.density_im, shape=(3,))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SurfaceCurrent):
            return NotImplemented
        mine, theirs = _frozen_key(self), _frozen_key(other)
        if mine is None or theirs is None:
            return self is other
        return mine == theirs

    def __hash__(self) -> int:
        key = _frozen_key(self)
        return hash(key) if key is not None else id(self)

    def __repr__(self) -> str:
        return (
            f"SurfaceCurrent({self.name!r}, corner={_read_vector(self.corner)!r}, "
            f"sides={self.sides!r}, density={self.density!r})"
        )


register_fields(SurfaceCurrent, ("corner", "density_re", "density_im"))


def load_moment(source: Any) -> np.ndarray:
    r"""The vector :math:`M` of a point or current source's load, complex ``(3,)``.

    The load column is :math:`M\cdot` a fixed sum of shape-function
    evaluations: a dipole's moment, :math:`I(r_1 - r_0)` for a line and
    :math:`A K` (:math:`A` the area) for a sheet.
    """
    if isinstance(source, LineCurrent):
        return source.current * (np.asarray(source.end) - np.asarray(source.start))
    if isinstance(source, SurfaceCurrent):
        a, b = (np.asarray(v) for v in source.sides)
        return float(np.linalg.norm(np.cross(a, b))) * np.asarray(source.density)
    return np.asarray(source.moment, complex)


# --- polarization sources ----------------------------------------------------------

_PROCESSES = ("second-harmonic", "sum-frequency", "difference-frequency")


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class PolarizationSource:
    r"""A polarization :math:`P` at the points of a quadrature rule, as a load column.

    The current is :math:`J = +i\omega P` under :math:`e^{+i\omega t}` and the
    column is its load, :math:`b_j = \mu_0 L\omega^2 \int P\cdot\varphi_j\,
    \mathrm{d}V` (the dipole's, integrated). It is built by
    `gfem.second_order_polarization` from the fields of a pump, not by hand: the
    values live at the points of the rule of the mesh it was built on, in
    the order of the elements ``elements`` (volume elements of the mesh, in
    increasing order) and, within an element, of the rule. Solve it with
    ``gfem.Driven(source.frequency, excite=(), sources=source)`` on a model
    of the same mesh.

    Attributes:
        name: The label of its column and of its kept fields.
        frequency: The generated frequency, Hz.
        process: ``"second-harmonic"``, ``"sum-frequency"`` or
            ``"difference-frequency"``.
        pump_frequencies: The pumps' frequencies, Hz.
        regions: The regions carrying a second-order tensor (a zero tensor
            counts: the gradient of P reaches it).
        order: The order :math:`Q` of the rule space of its points (rule
            degree :math:`2Q`).
        generated_order: The highest Nédélec order of a generated solve that
            integrates the load exactly.
        elements: ``(n_elements,)`` the mesh's volume elements holding points.
        mesh_elements: The number of volume elements of the mesh.
        points: ``(n_points, 3)`` the points' coordinates in the mesh's file
            unit, which a solve compares with its own rule's.
        re: ``(n_points, 3)`` the real part of :math:`P` (C/m²).
        im: ``(n_points, 3)`` the imaginary part of :math:`P` (C/m²).
        wave_vector: The Bloch wave vector (rad/m) its pumps imply,
            :math:`2\mathbf k` for the second harmonic, :math:`\mathbf k_1 +
            \mathbf k_2` for the sum and :math:`\mathbf k_1 - \mathbf k_2`
            for the difference: the vector to give
            ``gfem.Driven(wave_vector=...)`` on a periodic cell. ``None``
            for pumps of plain periodicity or without a periodic pair.
        lattice: The translations (m) of the periodic pairs of the pumps'
            model, which the generated model repeats; ``()`` without pairs.
    """

    name: str
    frequency: float
    process: str
    pump_frequencies: tuple[float, ...]
    regions: tuple[str, ...]
    order: int
    generated_order: int
    elements: np.ndarray
    mesh_elements: int
    points: np.ndarray
    re: Any
    im: Any
    wave_vector: tuple[float, float, float] | None = None
    lattice: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        """Validate and normalize (see the class docstring)."""
        _name(self.name, "PolarizationSource")
        if self.process not in _PROCESSES:
            raise ValueError(
                f"PolarizationSource.process must be one of {_PROCESSES}, got "
                f"{self.process!r}."
            )
        _set(
            self,
            frequency=float(self.frequency),
            pump_frequencies=tuple(float(f) for f in self.pump_frequencies),
            regions=tuple(self.regions),
            order=int(self.order),
            generated_order=int(self.generated_order),
            elements=np.asarray(self.elements, np.int64),
            mesh_elements=int(self.mesh_elements),
            points=np.asarray(self.points, float),
            wave_vector=(
                None
                if self.wave_vector is None
                else tuple(float(c) for c in self.wave_vector)
            ),
            lattice=tuple(tuple(float(c) for c in a) for a in self.lattice),
        )
        for field in ("re", "im"):
            value = getattr(self, field)
            shape = np.shape(value)
            if len(shape) != 2 or shape[1] != 3 or shape[0] != len(self.points):
                raise ValueError(
                    f"PolarizationSource.{field} must be (n_points, 3) = "
                    f"({len(self.points)}, 3), got {shape}."
                )
            if not is_traced(value):
                _set(self, **{field: np.asarray(value, float)})

    def __repr__(self) -> str:
        return (
            f"PolarizationSource({self.name!r}, frequency={self.frequency:.4g}, "
            f"process={self.process!r}, regions={self.regions!r}, "
            f"points={len(self.points)})"
        )


register_fields(PolarizationSource, ("re", "im"))

#: A source of a driven problem: an incident field, a dipole, a current or a
#: polarization.
Source = (
    PlaneWave
    | GaussianBeam
    | LaguerreGaussianBeam
    | BesselBeam
    | IncidentField
    | TabulatedIncidentField
    | ElectricDipole
    | MagneticDipole
    | LineCurrent
    | SurfaceCurrent
    | PolarizationSource
)
#: The sources whose column is an incident field in the background stack.
INCIDENT = (
    PlaneWave,
    GaussianBeam,
    LaguerreGaussianBeam,
    BesselBeam,
    IncidentField,
    TabulatedIncidentField,
)
#: The point sources.
DIPOLES = (ElectricDipole, MagneticDipole)
#: The extended current sources.
CURRENTS = (LineCurrent, SurfaceCurrent)
#: The sources whose column is a load spread over elements.
POLARIZATION = (PolarizationSource,)

for _cls in (
    PlaneWave,
    GaussianBeam,
    LaguerreGaussianBeam,
    BesselBeam,
    TabulatedIncidentField,
    ElectricDipole,
    MagneticDipole,
):
    jax.tree_util.register_static(_cls)

register_fields(IncidentField, ("parameters",))


# --- sources of a 2D model -----------------------------------------------------------

_VERSION_2D = "in this version"


def _refuse_polarization_2d(source: PlaneWave | GaussianBeam, solved: str) -> None:
    r"""Raise unless ``source``'s polarization is the one a 2D solve reads.

    TM is :math:`E_z` (:math:`\hat\theta = -\hat z` at :math:`\theta =
    \pi/2`) and TE is :math:`H_z`; a Jones pair is taken when the other
    component is exactly zero.
    """
    a_tm, a_te = jones(source.polarization)
    other = a_te if solved == "Ez" else a_tm
    if other == 0:
        return
    given = (
        source.polarization
        if isinstance(source.polarization, str)
        else f"the Jones pair {tuple(source.polarization)}"
    )
    own = "TM" if solved == "Ez" else "TE"
    kind = type(source).__name__
    if a_tm != 0 and a_te != 0:
        raise NotImplementedError(
            f"The {kind} {source.name!r} has polarization {given}, which mixes "
            "TM (E along z) and TE (H along z): a 2D model solves one of them. "
            f"Give polarization={own!r} for {solved}, and solve the other part "
            "with its own Driven(polarization=...)."
        )
    mine, theirs, said = (
        ("'TM' (E along -z)", "Hz", "TE (E in the plane)")
        if solved == "Ez"
        else ("'TE' (H along +z)", "Ez", "TM (E along -z)")
    )
    raise NotImplementedError(
        f"The {kind} {source.name!r} is {said}, but the problem solves "
        f"{solved}: an in-plane wave on an {solved} model is polarization="
        f"{mine}; solve its {'TE' if solved == 'Ez' else 'TM'} part with "
        f"Driven(polarization={theirs!r})."
    )


def check_dipole_2d(source: ElectricDipole | MagneticDipole, solved: str) -> None:
    r"""Raise unless ``source`` is a line dipole of the polarization ``solved``.

    Ez takes :math:`p'_z` and the in-plane :math:`m'`, Hz takes :math:`m'_z`
    and the in-plane :math:`p'`.

    Raises:
        ValueError: The position has 3 coordinates, or a nonzero moment
            component belongs to the other polarization.
    """
    name = f"The {type(source).__name__} {source.name!r}"
    if len(source.position) != 2:
        raise ValueError(
            f"{name} has a 3-coordinate position {source.position!r}: on a 2D "
            "model a dipole is a z-uniform line dipole, so give position=(x, y) "
            "and a moment per unit length (C for an ElectricDipole, A·m for a "
            "MagneticDipole). For a point dipole in C·m, solve a 3D model."
        )
    electric = isinstance(source, ElectricDipole)
    mx, my, mz = source.moment
    # the in-plane components of an electric moment drive Hz, its z one Ez; a
    # magnetic moment is the reverse
    own_z = electric == (solved == "Ez")
    wrong = (mz != 0) if not own_z else (mx != 0 or my != 0)
    if not wrong:
        return
    kind = "electric" if electric else "magnetic"
    prime = "p'" if electric else "m'"
    names = "z component" if not own_z else "in-plane (x, y) components"
    other = "Hz" if solved == "Ez" else "Ez"
    raise ValueError(
        f"The {kind} moment {prime} of {name[4:]} has a nonzero {names}, which "
        f"drives {other}, but the problem solves {solved}. A line dipole's "
        f"{prime} of this kind belongs to the other polarization: zero it, or "
        "split the dipole into its Ez and Hz parts, each with its own "
        f"Driven(polarization=...); a general line dipole is the sum of an Ez "
        "solve and an Hz solve. Moment components are per unit length."
    )


def check_sources_2d(problem: Any) -> None:
    """The refusals of a 2D `gfem.Driven` problem's sources that it alone shows.

    A 2D model takes `gfem.PlaneWave` and `gfem.GaussianBeam` (in-plane, of
    its polarization) and `gfem.IncidentField` sources; each other kind has
    its own message.

    Raises:
        NotImplementedError: A source or option a 2D model does not take
            (see the messages, each with its remedy).
    """
    solved = problem.polarization
    for source in problem.sources:
        name = f"The {type(source).__name__} {source.name!r}"
        if isinstance(source, (LaguerreGaussianBeam, BesselBeam)):
            raise NotImplementedError(
                f"A {type(source).__name__} is a 3D beam; on a 2D model use a "
                "GaussianBeam or a PlaneWave, or solve a 3D model."
            )
        if isinstance(source, TabulatedIncidentField):
            raise NotImplementedError(
                f"{name} holds values at the moment points of a tetrahedral mesh: "
                "on a 2D model, solve the IncidentField it was tabulated from."
            )
        if isinstance(source, GaussianBeam):
            from gfem import _beam2d

            _beam2d.check_plane(source)
            _refuse_polarization_2d(source, solved)
        if isinstance(source, PlaneWave):
            if not math.isclose(source.theta, math.pi / 2, rel_tol=0, abs_tol=1e-12):
                raise NotImplementedError(
                    f"{name} has theta={source.theta:g}: a 2D model's fields "
                    "travel in its plane, so theta must be pi/2, with phi the "
                    "in-plane direction. Conical incidence couples Ez and Hz and "
                    "is not available on a 2D model; solve a 3D model."
                )
            _refuse_polarization_2d(source, solved)
        if isinstance(source, (ElectricDipole, MagneticDipole)):
            check_dipole_2d(source, solved)
        if isinstance(source, CURRENTS):
            raise NotImplementedError(
                f"{name} is a current along a line or over a surface of a 3D model: "
                "on a 2D model a source is a current along z, an "
                "ElectricDipole(position=(x, y)) whose moment per length is "
                "p'_z = I/(i omega) for a current I in A. Use it, or solve a "
                "slab model one element thick."
            )
        if isinstance(source, PolarizationSource):
            raise NotImplementedError(
                f"{name} on a 2D model: a PolarizationSource drives a 3D "
                "nonlinear solve; on a 2D model solve a slab model one element "
                "thick."
            )
    if not problem.source_fields:
        raise NotImplementedError(
            "Driven(source_fields=False) is not available on a 2D model "
            f"{_VERSION_2D}: each 2D source solves its own field. Leave "
            "source_fields=True (the default)."
        )
    if problem.sweep == "adaptive":
        raise NotImplementedError(
            f"The adaptive sweep takes no source on a 2D model {_VERSION_2D}: its "
            "reduced model carries the excited ports' columns only. Use "
            "sweep='uniform'."
        )
