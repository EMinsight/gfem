r"""Semiconductor inputs of a drift-diffusion device: mobility and doping.

`Mobility` is the low-field carrier mobility of a semiconductor against the
total ionized impurity density, one law with silicon presets; a `Material`
carries it as its ``mobility``. `Doping` is one doping profile of a
`gfem.DriftDiffusion` problem: a uniform window, an ion implant, a diffused
profile or a function of position. Both are frozen pytrees whose numeric
parameters are leaves, so `jax.grad` reaches them.

Everything is SI: densities in 1/m^3 (:math:`10^{17}\,\mathrm{cm^{-3}}` is
:math:`10^{23}\,\mathrm{m^{-3}}`), mobilities in m^2/(V s), lengths in m.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erfc

from gfem._checks import is_traced
from gfem._pytree import register_fields

__all__ = ["Doping", "Mobility"]

#: Densities below this (1/m^3, :math:`10^{13}\,\mathrm{cm^{-3}}`) are refused: a
#: photonic device is doped far above it, so a smaller number is most likely
#: a density typed in cm^-3.
_DENSITY_FLOOR = 1e19

# Silicon at 300 K, the Masetti arsenic (electrons) and boron (holes) fit,
# converted from cm^2/(V s) and cm^-3: mobilities times 1e-4, densities times
# 1e6.
_CM2 = 1e-4
_CM3 = 1e6
# Canali saturation velocities (m/s) and exponents of silicon at 300 K
_V_SAT = (1.07e5, 8.34e4)
_BETA = (1.109, 1.213)


def _pair(value: Any, name: str) -> Any:
    """``value`` as a pair of floats (traced values kept as they are)."""
    if is_traced(value):
        return tuple(value)
    try:
        out = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        out = ()
    if len(out) != 2 or not all(math.isfinite(v) for v in out):
        raise ValueError(
            f"Mobility.{name} is a pair of finite numbers (electrons, holes), "
            f"got {value!r}."
        )
    return out


@dataclasses.dataclass(frozen=True)
class Mobility:
    r"""The low-field mobility of a semiconductor against doping, per carrier.

    The Masetti form, with :math:`N` the total ionized impurity density
    :math:`N_D + N_A`,

    .. math::

        \mu(N) = \mu_{\min,1}\, e^{-P_c/N}
            + \frac{\mu_{\max} - \mu_{\min,2}}{1 + (N/C_r)^{\alpha}}
            - \frac{\mu_1}{1 + (C_s/N)^{\beta}} ,

    which holds the Caughey-Thomas form (:math:`\mu_{\min,1} = \mu_{\min,2}`,
    :math:`\mu_1 = P_c = 0`) and a constant mobility as parameter choices.
    Each parameter is an ``(electrons, holes)`` pair. Build one with
    `masetti_silicon`, `caughey_thomas_silicon` or `constant`; assign it to
    a `Material` as ``mobility=``. The numeric parameters are pytree leaves.

    Attributes:
        mu_max: Lattice mobility, m^2/(V s).
        mu_min1: First minimum mobility, m^2/(V s).
        mu_min2: Second minimum mobility, m^2/(V s).
        mu_1: Third term amplitude, m^2/(V s).
        p_c: Density of the :math:`P_c` term, 1/m^3 (0: no term).
        c_r: Reference density :math:`C_r`, 1/m^3.
        c_s: Reference density :math:`C_s`, 1/m^3.
        alpha: Exponent :math:`\alpha`.
        beta: Exponent :math:`\beta`.
        saturation_velocity: Saturation velocity, m/s, of the optional
            high-field saturation (driven by the quasi-Fermi gradient);
            ``None``: no saturation.
        saturation_exponent: Exponent of the saturation law.

    Raises:
        ValueError: A parameter is not a pair of finite numbers, a mobility,
            density or exponent that must be positive is not, or a
            saturation velocity is <= 0.
    """

    mu_max: tuple[float, float]
    mu_min1: tuple[float, float] = (0.0, 0.0)
    mu_min2: tuple[float, float] = (0.0, 0.0)
    mu_1: tuple[float, float] = (0.0, 0.0)
    p_c: tuple[float, float] = (0.0, 0.0)
    c_r: tuple[float, float] = (1e23, 1e23)
    c_s: tuple[float, float] = (1e26, 1e26)
    alpha: tuple[float, float] = (1.0, 1.0)
    beta: tuple[float, float] = (2.0, 2.0)
    saturation_velocity: tuple[float, float] | None = None
    saturation_exponent: tuple[float, float] = _BETA

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if value is not None:
                set_(self, f.name, _pair(value, f.name))
        if any(is_traced(getattr(self, f.name)) for f in dataclasses.fields(self)):
            return
        for name in ("mu_max", "mu_min1", "mu_min2", "mu_1", "p_c"):
            if min(getattr(self, name)) < 0:
                raise ValueError(
                    f"Mobility.{name} must be >= 0, got {getattr(self, name)}."
                )
        for name in ("c_r", "c_s", "alpha", "beta", "saturation_exponent"):
            if min(getattr(self, name)) <= 0:
                raise ValueError(
                    f"Mobility.{name} must be > 0, got {getattr(self, name)}."
                )
        if self.saturation_velocity is not None and min(self.saturation_velocity) <= 0:
            raise ValueError(
                f"Mobility.saturation_velocity must be > 0 m/s, got "
                f"{self.saturation_velocity}."
            )

    @classmethod
    def masetti_silicon(cls, *, saturation: bool = False) -> Mobility:
        r"""Silicon at 300 K, the Masetti fit (arsenic electrons, boron holes).

        Args:
            saturation: Add the Canali high-field saturation
                (:math:`v_\mathrm{sat}` 1.07e5 m/s for electrons and
                8.34e4 m/s for holes).
        """
        return cls(
            mu_max=(1417.0 * _CM2, 470.5 * _CM2),
            mu_min1=(52.2 * _CM2, 44.9 * _CM2),
            mu_min2=(52.2 * _CM2, 0.0),
            mu_1=(43.4 * _CM2, 29.0 * _CM2),
            p_c=(0.0, 9.23e16 * _CM3),
            c_r=(9.68e16 * _CM3, 2.23e17 * _CM3),
            c_s=(3.43e20 * _CM3, 6.10e20 * _CM3),
            alpha=(0.680, 0.719),
            beta=(2.0, 2.0),
            saturation_velocity=_V_SAT if saturation else None,
        )

    @classmethod
    def caughey_thomas_silicon(cls, *, saturation: bool = False) -> Mobility:
        """Silicon at 300 K, the Caughey-Thomas fit.

        Args:
            saturation: Add the Canali high-field saturation, as
                `masetti_silicon`.
        """
        return cls(
            mu_max=(1330.0 * _CM2, 495.0 * _CM2),
            mu_min1=(65.0 * _CM2, 47.7 * _CM2),
            mu_min2=(65.0 * _CM2, 47.7 * _CM2),
            c_r=(8.5e16 * _CM3, 6.3e16 * _CM3),
            alpha=(0.72, 0.76),
            saturation_velocity=_V_SAT if saturation else None,
        )

    @classmethod
    def constant(cls, electron: float, hole: float) -> Mobility:
        """A mobility independent of doping (the two minima equal ``mu_max``).

        Args:
            electron: The electron mobility, m^2/(V s).
            hole: The hole mobility, m^2/(V s).
        """
        mu = (electron, hole)
        return cls(mu_max=mu, mu_min1=mu, mu_min2=mu)

    def _mu(self, k: int, impurity: Any) -> jax.Array:
        # a density of 0 would make exp(-P_c/N) and (C_s/N) nan; below 1 /m^3
        # no law differs from its N -> 0 limit in double precision
        n = jnp.maximum(jnp.asarray(impurity, dtype=jnp.float64), 1.0)
        return (
            self.mu_min1[k] * jnp.exp(-self.p_c[k] / n)
            + (self.mu_max[k] - self.mu_min2[k])
            / (1.0 + (n / self.c_r[k]) ** self.alpha[k])
            - self.mu_1[k] / (1.0 + (self.c_s[k] / n) ** self.beta[k])
        )

    def electrons(self, impurity: Any) -> jax.Array:
        """The electron mobility, m^2/(V s), at impurity density ``impurity``, 1/m^3."""
        return self._mu(0, impurity)

    def holes(self, impurity: Any) -> jax.Array:
        """The hole mobility, m^2/(V s), at impurity density ``impurity``, 1/m^3."""
        return self._mu(1, impurity)


register_fields(Mobility, tuple(f.name for f in dataclasses.fields(Mobility)))


# --- doping -----------------------------------------------------------------

_DOPANTS = ("donor", "acceptor")


def _regions(regions: Any) -> tuple[str, ...]:
    names = (regions,) if isinstance(regions, str) else tuple(regions)
    if not names or not all(isinstance(n, str) for n in names):
        raise TypeError(
            f"Doping regions are a region name or a sequence of them, got {regions!r}."
        )
    return names


def _number(value: Any, what: str, *, positive: bool = False) -> Any:
    """A finite real scalar: a float when concrete, a tracer kept as it is."""
    if is_traced(value):
        return value
    try:
        out = float(np.asarray(value))
    except (TypeError, ValueError):
        raise TypeError(f"{what} must be a real number, got {value!r}.") from None
    if not math.isfinite(out) or (positive and out <= 0):
        raise ValueError(
            f"{what} must be finite{' and > 0' if positive else ''}, got {out}."
        )
    return out


def _check_density(value: Any, what: str) -> Any:
    """A density in 1/m^3, refused below the floor (a number typed in cm^-3)."""
    out = _number(value, what)
    if not is_traced(out) and out < _DENSITY_FLOOR:
        raise ValueError(
            f"{what} is {out:g} m^-3 = {out * 1e-6:g} cm^-3, below "
            f"{_DENSITY_FLOOR:g} m^-3 ({_DENSITY_FLOOR * 1e-6:g} cm^-3): densities "
            "are in m^-3, so 1e17 cm^-3 is 1e23 m^-3."
        )
    return out


def _bounds(value: Any, what: str) -> tuple[Any, Any] | None:
    """An interval ``(low, high)``, either end ``None`` (open), or ``None``."""
    if value is None:
        return None
    try:
        low, high = value
    except (TypeError, ValueError):
        raise TypeError(f"{what} is (low, high), got {value!r}.") from None
    low = None if low is None else _number(low, f"{what} low end")
    high = None if high is None else _number(high, f"{what} high end")
    if (
        low is not None
        and high is not None
        and not is_traced((low, high))
        and low >= high
    ):
        raise ValueError(f"{what} needs low < high, got ({low}, {high}).")
    return (low, high)


def _inside(x: jax.Array, bounds: tuple[Any, Any] | None) -> jax.Array:
    """A hard window: 1 where ``x`` is in the closed interval."""
    out = jnp.ones_like(x)
    if bounds is None:
        return out
    low, high = bounds
    if low is not None:
        out = out * (x >= low)
    if high is not None:
        out = out * (x <= high)
    return out


def _soft_edges(x: jax.Array, bounds: tuple[Any, Any] | None, sigma: Any) -> jax.Array:
    r"""A window with complementary-error-function edges of width ``sigma``.

    :math:`\tfrac12[\operatorname{erfc}((a - x)/(\sqrt2\sigma)) -
    \operatorname{erfc}((b - x)/(\sqrt2\sigma))]`: half the value at an
    edge, the hard window when ``sigma`` is 0.
    """
    if bounds is None:
        return jnp.ones_like(x)
    if not is_traced(sigma) and sigma == 0:
        return _inside(x, bounds)
    # a traced sigma may be 0: keep the erfc argument finite there and take
    # the hard window instead
    positive = jnp.asarray(sigma) > 0
    s = jnp.where(positive, sigma, 1.0) * math.sqrt(2.0)
    low, high = bounds
    soft = jnp.ones_like(x)
    if low is not None:
        soft = 0.5 * erfc((low - x) / s)
    if high is not None:
        soft = soft - 0.5 * erfc((high - x) / s)
    return jnp.where(positive, soft, _inside(x, bounds))


@dataclasses.dataclass(frozen=True)
class Doping:
    r"""One doping profile of a drift-diffusion device.

    A profile gives the density of one dopant (``"donor"`` or
    ``"acceptor"``) over the section, in the regions it names. Profiles
    superpose; donors and acceptors stay separate, because the mobility
    reads :math:`N_D + N_A`. Build one with `uniform`, `implant`,
    `diffusion` or `function`.

    Section coordinates are the mesh's: x in the plane, y vertical, and an
    implant or diffusion goes toward :math:`-y` from its ``surface``, with
    depth :math:`d = \text{surface} - y`. The profile is zero where
    :math:`d < 0`. An abrupt edge (a hard window) must lie on mesh edges.

    A density, a peak or a surface density below :math:`10^{19}\,
    \mathrm{m^{-3}}` (:math:`10^{13}\,\mathrm{cm^{-3}}`) is refused, with
    the conversion in the message: a number typed in cm^-3 would otherwise
    pass silently. A `function` is not checked.

    Attributes:
        regions: The region names the profile applies to.
        dopant: ``"donor"`` or ``"acceptor"``.
        kind: ``"uniform"``, ``"implant"``, ``"diffusion"`` or
            ``"function"``.
        amplitude: The density (uniform), the peak :math:`N_p` (implant) or
            the surface density :math:`N_s` (diffusion), 1/m^3.
        depth: The projected range :math:`R_p` of an implant, m.
        straggle: The straggle :math:`\Delta R_p` of an implant, m.
        diffusion_length: The length :math:`L` of a diffusion, m.
        surface: The y coordinate of the implant or diffusion surface, m.
        lateral_straggle: The width of the complementary-error-function
            edges of the window of an implant or diffusion, m (0: a hard
            window).
        window: Where the profile is nonzero. Uniform: ``((x_min, x_max),
            (y_min, y_max))``; implant and diffusion: ``(x_min, x_max)``.
            Each pair, and each end of it, may be ``None`` (open).
        user_function: The user's callable of a `function` profile.
    """

    regions: tuple[str, ...]
    dopant: Literal["donor", "acceptor"]
    kind: Literal["uniform", "implant", "diffusion", "function"]
    amplitude: Any = None
    depth: Any = None
    straggle: Any = None
    diffusion_length: Any = None
    surface: Any = None
    lateral_straggle: Any = None
    window: Any = None
    user_function: Callable[[Any], Any] | None = None

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "regions", _regions(self.regions))
        if self.dopant not in _DOPANTS:
            raise ValueError(
                f"Doping.dopant is 'donor' or 'acceptor', got {self.dopant!r}."
            )

    @classmethod
    def uniform(
        cls,
        regions: str | Sequence[str],
        *,
        dopant: Literal["donor", "acceptor"],
        density: float,
        window: Any = None,
    ) -> Doping:
        """A constant density, in a window if given.

        Args:
            regions: The region name or names.
            dopant: ``"donor"`` or ``"acceptor"``.
            density: The density, 1/m^3 (at least 1e19).
            window: ``((x_min, x_max), (y_min, y_max))`` in m; each pair and
                each end may be ``None`` (open). ``None``: the whole region.

        Raises:
            ValueError: An unknown dopant, a density below 1e19 1/m^3 (the
                message gives the cm^-3 conversion), or an empty window.
        """
        if window is not None:
            try:
                xw, yw = window
            except (TypeError, ValueError):
                raise TypeError(
                    f"Doping.uniform window is ((x_min, x_max), (y_min, y_max)), "
                    f"got {window!r}."
                ) from None
            window = (_bounds(xw, "window x"), _bounds(yw, "window y"))
        return cls(
            _regions(regions),
            dopant,
            "uniform",
            amplitude=_check_density(density, "Doping.uniform density"),
            window=window,
        )

    @classmethod
    def implant(
        cls,
        regions: str | Sequence[str],
        *,
        dopant: Literal["donor", "acceptor"],
        peak: float | None = None,
        dose: float | None = None,
        depth: float,
        straggle: float,
        surface: float,
        window: Any = None,
        lateral_straggle: float = 0.0,
    ) -> Doping:
        r"""A Gaussian ion implant.

        :math:`N = N_p \exp[-(d - R_p)^2 / (2\Delta R_p^2)]`, with
        :math:`d = \text{surface} - y \ge 0`. A ``dose`` :math:`\Phi` (1/m^2)
        gives the peak :math:`N_p = \Phi / (\sqrt{2\pi}\,\Delta R_p)`.

        Args:
            regions: The region name or names.
            dopant: ``"donor"`` or ``"acceptor"``.
            peak: The peak density :math:`N_p`, 1/m^3 (at least 1e19); give
                exactly one of ``peak`` and ``dose``.
            dose: The dose :math:`\Phi`, 1/m^2.
            depth: The projected range :math:`R_p`, m.
            straggle: The straggle :math:`\Delta R_p`, m (> 0).
            surface: The y coordinate of the surface, m.
            window: ``(x_min, x_max)`` in m, either end may be ``None``.
            lateral_straggle: The width of the complementary-error-function
                edges of the window, m (0: a hard window).

        Raises:
            ValueError: Both or neither of ``peak`` and ``dose``, an unknown
                dopant, a peak (or the peak a dose implies) below 1e19 1/m^3
                (the message gives the cm^-3 conversion), a non-positive
                straggle or a negative lateral straggle.
        """
        if (peak is None) == (dose is None):
            raise ValueError(
                "Doping.implant takes exactly one of peak (1/m^3) and dose "
                f"(1/m^2); got peak={peak!r}, dose={dose!r}."
            )
        straggle = _number(straggle, "Doping.implant straggle", positive=True)
        if peak is None:
            dose = _number(dose, "Doping.implant dose", positive=True)
            peak = dose / (math.sqrt(2 * math.pi) * straggle)
            peak = _check_density(peak, "the peak of Doping.implant (from its dose)")
        else:
            peak = _check_density(peak, "Doping.implant peak")
        return cls(
            _regions(regions),
            dopant,
            "implant",
            amplitude=peak,
            depth=_number(depth, "Doping.implant depth"),
            straggle=straggle,
            surface=_number(surface, "Doping.implant surface"),
            lateral_straggle=_lateral(lateral_straggle),
            window=_bounds(window, "window"),
        )

    @classmethod
    def diffusion(
        cls,
        regions: str | Sequence[str],
        *,
        dopant: Literal["donor", "acceptor"],
        surface_density: float,
        diffusion_length: float,
        surface: float,
        window: Any = None,
        lateral_straggle: float = 0.0,
    ) -> Doping:
        r"""A diffused profile :math:`N = N_s \operatorname{erfc}(d / L)`.

        Args:
            regions: The region name or names.
            dopant: ``"donor"`` or ``"acceptor"``.
            surface_density: The surface density :math:`N_s`, 1/m^3 (at
                least 1e19).
            diffusion_length: The length :math:`L`, m (> 0).
            surface: The y coordinate of the surface, m.
            window: ``(x_min, x_max)`` in m, either end may be ``None``.
            lateral_straggle: The width of the complementary-error-function
                edges of the window, m (0: a hard window).

        Raises:
            ValueError: An unknown dopant, a surface density below 1e19 1/m^3
                (the message gives the cm^-3 conversion), a non-positive
                length or a negative lateral straggle.
        """
        return cls(
            _regions(regions),
            dopant,
            "diffusion",
            amplitude=_check_density(
                surface_density, "Doping.diffusion surface_density"
            ),
            diffusion_length=_number(
                diffusion_length, "Doping.diffusion diffusion_length", positive=True
            ),
            surface=_number(surface, "Doping.diffusion surface"),
            lateral_straggle=_lateral(lateral_straggle),
            window=_bounds(window, "window"),
        )

    @classmethod
    def function(
        cls,
        regions: str | Sequence[str],
        density: Callable[[Any], Any],
        *,
        dopant: Literal["donor", "acceptor"],
    ) -> Doping:
        """A density given by a function of position.

        Args:
            regions: The region name or names.
            density: A callable from section points ``(n, 2)`` in m to
                ``(n,)`` densities in 1/m^3. Write it in `jax.numpy` for it
                to be differentiable. It is not checked.
            dopant: ``"donor"`` or ``"acceptor"``.
        """
        if not callable(density):
            raise TypeError(f"Doping.function density is a callable, got {density!r}.")
        return cls(_regions(regions), dopant, "function", user_function=density)

    def density(self, points: Any) -> jax.Array:
        """The profile's density at section points, 1/m^3.

        Args:
            points: ``(n, 2)`` section coordinates (x, y), m.
        """
        pts = jnp.asarray(points, dtype=jnp.float64)
        x, y = pts[:, 0], pts[:, 1]
        if self.kind == "function":
            return jnp.asarray(self.user_function(pts), dtype=jnp.float64).reshape(-1)  # ty: ignore[call-non-callable]
        if self.kind == "uniform":
            xw, yw = (None, None) if self.window is None else self.window
            return self.amplitude * _inside(x, xw) * _inside(y, yw)
        d = self.surface - y
        if self.kind == "implant":
            profile = self.amplitude * jnp.exp(
                -((d - self.depth) ** 2) / (2.0 * self.straggle**2)
            )
        else:
            profile = self.amplitude * erfc(d / self.diffusion_length)
        profile = jnp.where(d >= 0, profile, 0.0)
        return profile * _soft_edges(x, self.window, self.lateral_straggle)


def _lateral(value: Any) -> Any:
    out = _number(value, "Doping lateral_straggle")
    if not is_traced(out) and out < 0:
        raise ValueError(f"Doping lateral_straggle must be >= 0 m, got {out}.")
    return out


register_fields(
    Doping,
    (
        "amplitude",
        "depth",
        "straggle",
        "diffusion_length",
        "surface",
        "lateral_straggle",
        "window",
    ),
)
