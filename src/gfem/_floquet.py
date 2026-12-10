"""Diffraction orders of Floquet surfaces: frame, order table and truncation.

A Floquet surface is an open face of a periodic cell whose rim lies on the
seams of two periodic pairs. Its diffraction orders are plane
waves in the homogeneous lossless medium behind it:

- Lattice frame: ê1 = a1/|a1|, ê3 = a1 x a2 normalized, ê2 = ê3 x ê1, with
  a1, a2 the translations of the face's two pairs in ``boundaries`` order.
- Order (m, n) has the in-plane wave vector κ = k_t + m b1 + n b2, with
  b_i·a_j = 2π δ_ij and k_t the problem's Bloch wave vector.
- gamma = sqrt(|κ|² - k²) with k = k0 n the medium's wavenumber: gamma = iβ (β > 0)
  for a propagating order (gamma² < 0), alpha > 0 for an evanescent one, 0 at
  grazing.
- TE reference ê3 x κ̂, TM reference κ̂, with κ̂ := ê1 at κ = 0.
- The outgoing order's Dirichlet-to-Neumann value
  n x (μ_r⁻¹ curl E) = λ E_t: λ_TE = gamma/μ_r, λ_TM = -k²/(gamma μ_r) (the
  propagating λ_TE = iβ/μ_r, λ_TM = i k²/(β μ_r), and their evanescent
  continuations). λ_TM is infinite at gamma = 0: a flag, never ``inf+nanj``.
- Modelled orders: every propagating order plus the evanescent
  ones with e^{-2|gamma|d} > ``floquet_order_tolerance``, d the distance from
  the face to the nearest scatterer, never beyond the order cap
  ⌊pπ/(|b_i| h_face)⌋; one set per sweep, the union over the grid.

Everything here is NumPy on host values: the order table is a pure
function of the model, the frequencies, the wave vector(s) and the options,
so the parent and every frequency worker compute the same rows. The one
exception is the half-space medium of a face: a uniform `MaterialField` may
carry JAX tracers, which `FloquetFace` holds as they are (its geometry does not
depend on them), so the model builds under a transformation; the order table
reads the concrete values.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
import math
import warnings
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants as const
from jax.custom_derivatives import SymbolicZero

from gfem._background import Background, lossless, traced_planes
from gfem._boundaries import Absorbing, FloquetPort, Periodic, surfaces_of
from gfem._checks import host_values, host_zero, is_traced
from gfem._domain import physics_of
from gfem._floquet_exterior import (
    ExteriorScalars,
    dtn_lambda,
    exterior_scalars,
    reference_impedance,
    reflection,
)
from gfem._materials import (
    Material,
    MaterialField,
    PermittivityLaw,
    _is_law_tuple,
    field_principal_values,
    principal_tensor,
)
from gfem._periodic import Pairing, side_edges
from gfem._text import hertz, hertz_band
from gfem._transfer_matrix import layer_constants
from gfem.errors import (
    FloquetOrderCapWarning,
    NonDifferentiableError,
    ObliqueAbsorberWarning,
    PortGeometryError,
    UnrequestedOrderWarning,
)

if TYPE_CHECKING:
    from gfem.model import Model
    from gfem.options import SolverOptions

__all__ = [
    "OBLIQUE_REFLECTION",
    "POLARIZATIONS",
    "ExteriorStack",
    "FloquetFace",
    "OrderRows",
    "SurfaceOrders",
    "Truncation",
    "check_isotropic",
    "check_medium_fixed",
    "check_passive",
    "check_plain",
    "check_planar",
    "dtn",
    "exterior_values",
    "floquet_face",
    "floquet_ports_in",
    "floquet_surfaces",
    "half_space_leaves",
    "lattice_frame",
    "loss_products",
    "modelled_orders",
    "order_cap",
    "order_rows",
    "order_table",
    "propagating_orders",
    "reciprocal_lattice",
    "sort_orders",
    "surface_lead",
    "warn_oblique_absorbers",
    "warn_order_cap",
    "warn_unrequested",
    "wave_impedance",
    "wavenumber",
]

C0 = const.c
#: The two polarizations, in the order of the table's last axis.
POLARIZATIONS = ("TE", "TM")
#: |κ| at or below this fraction of the reciprocal lattice's scale is κ = 0.
ZERO_KAPPA_RTOL = 1e-12
#: Largest node distance off the face's best-fit plane, relative to its size.
PLANE_RTOL = 1e-6
#: Sine below which a translation counts as lying in the face plane.
IN_PLANE_SINE = 1e-6

Order = tuple[int, int]


# --- lattice --------------------------------------------------------------------


def lattice_frame(a1: Iterable[float], a2: Iterable[float]) -> np.ndarray:
    """The lattice frame ``(ê1, ê2, ê3)`` as rows, ``(3, 3)``."""
    a1, a2 = np.asarray(tuple(a1), float), np.asarray(tuple(a2), float)
    e1 = a1 / np.linalg.norm(a1)
    e3 = np.cross(a1, a2)
    e3 /= np.linalg.norm(e3)
    return np.stack([e1, np.cross(e3, e1), e3])


def reciprocal_lattice(a1: Iterable[float], a2: Iterable[float]) -> np.ndarray:
    """``(b1, b2)`` as rows, rad/m, in the plane of a1 and a2: b_i·a_j = 2πδ_ij."""
    a = np.stack([np.asarray(tuple(a1), float), np.asarray(tuple(a2), float)])
    return 2 * np.pi * np.linalg.solve(a @ a.T, a)


def wavenumber(frequency: Any, eps_r: Any, mu_r: Any) -> Any:
    """K = 2πf/c0 · sqrt(eps_r mu_r), rad/m.

    A JAX array when the medium is traced by JAX, a NumPy array otherwise.
    ``eps_r`` and ``mu_r`` may be complex (an absorbing medium: the principal
    root, Re K > 0, Im K < 0) and arrays per frequency.
    """
    f = np.asarray(frequency, float)
    if is_traced((eps_r, mu_r)):
        return 2 * jnp.pi * jnp.asarray(f) / C0 * jnp.sqrt(eps_r * mu_r)
    em = eps_r * mu_r
    if np.ndim(em) == 0 and not np.iscomplexobj(em):
        return 2 * np.pi * f / C0 * math.sqrt(em)
    return 2 * np.pi * f / C0 * np.sqrt(em)


def sort_orders(orders: Iterable[Order]) -> tuple[Order, ...]:
    """Distinct orders sorted by |m| + |n|, then m, then n."""
    return tuple(sorted(set(orders), key=lambda o: (abs(o[0]) + abs(o[1]), o)))


def _wave_vectors(wave_vector: Any, n_f: int) -> np.ndarray:
    """``None``, one 3-vector or one per frequency, as ``(n_f, 3)`` rad/m."""
    if wave_vector is None:
        return np.zeros((n_f, 3))
    k = np.asarray(wave_vector, float)
    if k.shape == (3,):
        return np.broadcast_to(k, (n_f, 3)).copy()
    if k.shape == (n_f, 3):
        return k.copy()
    raise ValueError(
        f"A wave vector is one 3-vector or one per frequency ({n_f}, 3), got "
        f"shape {k.shape}."
    )


# --- order rows -----------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class OrderRows:
    r"""Per frequency and diffraction order, the plane wave's values.

    Attributes:
        orders: The orders (m, n).
        frequency: ``(n_f,)`` Hz.
        wavenumber: ``(n_f,)`` k = k0 n of the medium, rad/m.
        wave_vector: ``(n_f, n_o, 3)`` κ, rad/m.
        gamma: ``(n_f, n_o, 2)`` complex gamma, 1/m: iβ, alpha > 0 or 0, per
            polarization (`POLARIZATIONS`); the two agree in an isotropic medium.
        propagating: ``(n_f, n_o, 2)`` gamma² < 0, strictly, per polarization.
        theta: ``(n_f, n_o, 2)`` rad, :math:`\arctan2(|\kappa|, \beta)` with
            :math:`\gamma=i\beta`, the angle of the wave vector; π/2 at grazing, NaN
            evanescent.
        phi: ``(n_f, n_o)`` rad from ê1 toward ê2; NaN where neither
            polarization propagates.
        te: ``(n_f, n_o, 3)`` TE reference vector ê3 x κ̂.
        tm: ``(n_f, n_o, 3)`` TM reference vector κ̂.
    """

    orders: tuple[Order, ...]
    frequency: np.ndarray
    wavenumber: np.ndarray
    wave_vector: np.ndarray
    gamma: np.ndarray
    propagating: np.ndarray
    theta: np.ndarray
    phi: np.ndarray
    te: np.ndarray
    tm: np.ndarray

    @property
    def grazing(self) -> np.ndarray:
        """``(n_f, n_o, 2)`` gamma = 0 exactly."""
        return self.gamma == 0


def order_rows(
    orders: Sequence[Order],
    frequency: Any,
    wave_vector: Any,
    *,
    a1: Iterable[float],
    a2: Iterable[float],
    eps_r: float,
    mu_r: float = 1.0,
) -> OrderRows:
    """The plane-wave values of ``orders`` at each frequency.

    Args:
        orders: Orders (m, n) on the reciprocal lattice of a1, a2.
        frequency: Frequencies, Hz.
        wave_vector: ``None`` (k_t = 0), one 3-vector, or one per frequency,
            rad/m, in the plane of a1 and a2.
        a1: The first pair's translation, m.
        a2: The second pair's translation, m.
        eps_r: The medium's relative permittivity (real).
        mu_r: The medium's relative permeability (real).
    """
    f = np.atleast_1d(np.asarray(frequency, float))
    k = wavenumber(f, eps_r, mu_r)
    return _rows(tuple(orders), f, k, _wave_vectors(wave_vector, len(f)), a1=a1, a2=a2)


def in_plane_norm(k1: Any, k2: Any, xp: Any = np) -> Any:
    r"""The length :math:`\sqrt{k_1^2+k_2^2}` of in-plane components.

    On ``jax.numpy`` the square root is taken off 0, where its derivative is
    infinite: the length is 0 there, with a zero derivative.
    """
    if xp is np:
        return np.hypot(k1, k2)
    n2 = k1**2 + k2**2
    return xp.where(n2 > 0, xp.sqrt(xp.where(n2 > 0, n2, 1.0)), 0.0)


def _rows(orders, f, k, kt, *, a1, a2, xp=np, ratio=None) -> OrderRows:
    r"""`order_rows` from the medium's wavenumber ``k`` and the wave vectors ``kt``.

    With ``xp=jax.numpy`` and a traced ``kt`` the values are traced, exact
    functions of it: square roots and arctangents are taken on safe arguments
    where their branch is not the one taken, so the branch not taken has no NaN
    derivative. With ``xp=numpy`` they are the same values as ever.

    ``ratio`` is ``None`` (an isotropic medium: both polarizations have
    :math:`\gamma^2=|\kappa|^2-k^2`) or ``(n_f, 2)``, the coefficients of
    :math:`|\kappa|^2` in :math:`\gamma_\mathrm{TE}^2` and
    :math:`\gamma_\mathrm{TM}^2` of a transverse-isotropic medium,
    :math:`\mu_t/\mu_n` and :math:`\varepsilon_t/\varepsilon_n`.
    """
    frame = lattice_frame(a1, a2)
    b = reciprocal_lattice(a1, a2)
    mn = np.asarray(orders, float).reshape(-1, 2)
    kappa = kt[:, None, :] + (mn @ b)[None, :, :]
    k1 = kappa @ frame[0]
    k2 = kappa @ frame[1]
    if xp.iscomplexobj(k) or (ratio is not None and xp.iscomplexobj(ratio)):
        return _lossy_rows(orders, f, k, kappa, k1, k2, frame, b, xp, ratio)
    if xp is np:
        norm = np.hypot(k1, k2)
        n2 = norm**2
    else:  # the square root of 0 has an infinite derivative: take it off 0
        n2 = k1**2 + k2**2
        norm = xp.where(n2 > 0, xp.sqrt(xp.where(n2 > 0, n2, 1.0)), 0.0)
    g2 = _gamma_squared(xp, n2, k, ratio)
    evanescent = g2 > 0
    propagating = g2 < 0
    root_up = xp.sqrt(xp.where(evanescent, g2, 1.0))
    beta = xp.where(propagating, xp.sqrt(xp.where(propagating, -g2, 1.0)), 0.0)
    gamma = xp.where(g2 >= 0, xp.where(evanescent, root_up, 0.0) + 0j, 1j * beta)
    theta = xp.where(evanescent, xp.nan, xp.arctan2(norm[..., None], beta))
    zero = norm <= ZERO_KAPPA_RTOL * float(np.linalg.norm(b, axis=1).max())
    c = xp.where(zero, 1.0, k1 / xp.where(zero, 1.0, norm))
    s = xp.where(zero, 0.0, k2 / xp.where(zero, 1.0, norm))
    phi = xp.where(evanescent.all(-1), xp.nan, xp.arctan2(s, c))
    tm = c[..., None] * frame[0] + s[..., None] * frame[1]
    te = xp.cross(frame[2], tm)
    return OrderRows(
        orders=tuple((int(m), int(n)) for m, n in orders),
        frequency=f,
        wavenumber=k,
        wave_vector=kappa,
        gamma=gamma,
        propagating=propagating,
        theta=theta,
        phi=phi,
        te=te,
        tm=tm,
    )


def _gamma_squared(xp, n2, k, ratio):
    r""":math:`\gamma^2` per polarization, ``(n_f, n_o, 2)``.

    :math:`|\kappa|^2-k^2` for both where ``ratio`` is ``None`` (an isotropic
    medium, the same operations as ever), else :math:`r_p|\kappa|^2-k^2` with
    :math:`r_p` the polarization's ratio.
    """
    if ratio is None:
        g2 = n2 - k[:, None] ** 2
        return xp.stack([g2, g2], -1)
    return ratio[:, None, :] * n2[..., None] - (k[:, None] ** 2)[..., None]


def _lossy_rows(  # noqa: PLR0917
    orders, f, k, kappa, k1, k2, frame, b, xp=np, ratio=None
) -> OrderRows:
    r"""`_rows` in an absorbing medium, where :math:`k` is complex.

    :math:`\gamma=\sqrt{|\kappa|^2-k^2}` on the principal root, so
    :math:`\mathrm{Re}\,\gamma\ge0` and :math:`\mathrm{Im}\,\gamma\ge0`. An order
    propagates when :math:`\mathrm{Re}\,\gamma^2<0` (it oscillates faster
    than it decays) and only then has :math:`\theta=\arctan2(|\kappa|,
    \mathrm{Im}\,\gamma)` and :math:`\phi`. With ``xp=jax.numpy`` the values are
    exact functions of a traced wave vector and medium: the square roots and
    arctangents are taken off their singular arguments. ``ratio`` is as for
    `_rows`.
    """
    if xp is np:
        norm = np.hypot(k1, k2)
        n2 = norm**2
    else:
        n2 = k1**2 + k2**2
        norm = xp.where(n2 > 0, xp.sqrt(xp.where(n2 > 0, n2, 1.0)), 0.0)
    g2 = _gamma_squared(xp, n2, k, ratio)
    # a zero imaginary part is +0: the root takes the upper side of its cut.
    # This drops the tangent of Im g2 where Im g2 = 0, that is at zero loss
    # only, where a loss or complex leaf's gradient is refused on the host
    # (`_lossy_set_guard`)
    g2 = xp.where(xp.imag(g2) == 0, xp.real(g2) + 0j, g2)
    vanishing = g2 == 0
    gamma = xp.where(vanishing, 0j, xp.sqrt(xp.where(vanishing, 1.0, g2) + 0j))
    propagating = xp.real(g2) < 0
    beta = xp.where(propagating, xp.imag(gamma), 0.0)
    theta = xp.where(
        propagating,
        xp.arctan2(
            xp.where(propagating, norm[..., None], 1.0),
            xp.where(propagating, beta, 1.0),
        ),
        xp.nan,
    )
    zero = norm <= ZERO_KAPPA_RTOL * float(np.linalg.norm(b, axis=1).max())
    c = xp.where(zero, 1.0, k1 / xp.where(zero, 1.0, norm))
    s = xp.where(zero, 0.0, k2 / xp.where(zero, 1.0, norm))
    phi = xp.where(propagating.any(-1), xp.arctan2(s, c), xp.nan)
    tm = c[..., None] * frame[0] + s[..., None] * frame[1]
    te = xp.cross(frame[2], tm)
    return OrderRows(
        orders=tuple((int(m), int(n)) for m, n in orders),
        frequency=f,
        wavenumber=k,
        wave_vector=kappa,
        gamma=gamma,
        propagating=propagating,
        theta=theta,
        phi=phi,
        te=te,
        tm=tm,
    )


def dtn(
    gamma: Any, k: Any, mu_r: float, polarization: str
) -> tuple[np.ndarray, np.ndarray]:
    """λ with n x (μ_r⁻¹ curl E) = λ E_t for an outgoing order, 1/m.

    The values of `gfem._floquet_exterior.dtn_lambda`, from gamma and the
    medium's wavenumber instead of the order's wave number.

    Args:
        gamma: gamma, 1/m (broadcast with ``k``).
        k: The medium's wavenumber, rad/m.
        mu_r: The medium's relative permeability.
        polarization: ``"TE"`` or ``"TM"``.

    Returns:
        ``(lam, infinite)``: λ_TE = gamma/μ_r or λ_TM = -k²/(gamma μ_r), and where
        λ is infinite (TM at gamma = 0); there ``lam`` holds ``inf + 0j``.
    """
    gamma, k = np.broadcast_arrays(np.asarray(gamma, complex), np.asarray(k, float))
    lam, infinite = dtn_lambda(np, gamma, k**2 / mu_r, mu_r, polarization)
    return np.array(lam), np.array(infinite)


def wave_impedance(
    gamma: Any, k: Any, eps_r: float, mu_r: float, polarization: str
) -> np.ndarray:
    """Z_o, ohm: TE η/cos θ, TM η cos θ, η = η0 sqrt(μ_r/eps_r); NaN off propagation.

    cos θ = β/k with gamma = iβ; NaN where gamma² >= 0. Computed as
    :math:`1/Y` from λ (`gfem._floquet_exterior.reference_impedance`), the
    way the exterior scalars are.
    """
    gamma, k = np.broadcast_arrays(np.asarray(gamma, complex), np.asarray(k, float))
    lam, infinite = dtn_lambda(np, gamma, k**2 / mu_r, mu_r, polarization)
    y, reads = reference_impedance(np, lam, infinite, k / math.sqrt(eps_r * mu_r))
    return np.where(reads, (1 / np.where(reads, y, 1.0)).real, np.nan)


# --- truncation -----------------------------------------------------------------


def order_cap(
    b1: Iterable[float], b2: Iterable[float], h_face: float, order: int
) -> tuple[int, int]:
    """The order cap ⌊pπ/(|b_i| h_face)⌋ along each lattice direction."""
    return tuple(  # ty: ignore[invalid-return-type]
        math.floor(order * math.pi / (float(np.linalg.norm(tuple(b))) * h_face))
        for b in (b1, b2)
    )


@dataclasses.dataclass(frozen=True)
class Truncation:
    r"""The modelled orders of a face, and what the order cap cut.

    Attributes:
        orders: The modelled orders, sorted (`sort_orders`).
        cap: The order cap (M1, M2).
        cut: Orders the truncation rule keeps beyond the cap, sorted (the
            first orders past the cap when the rule keeps every order).
        alpha_cap: The smallest alpha of the orders just past the cap over the
            grid, 1/m (0 if one propagates); ``nan`` when nothing is cut.
        weight: The largest amplitude factor of a cut order beyond its
            round-trip decay (:math:`\max(1,|\Gamma_R-\Gamma_0|)`, 1 for a
            half-space of the face medium), at least 1.
    """

    orders: tuple[Order, ...]
    cap: tuple[int, int]
    cut: tuple[Order, ...]
    alpha_cap: float
    weight: float = 1.0


def _orders_within(a: np.ndarray, kt: np.ndarray, radius: float) -> list[Order]:
    """The orders whose |κ| may be below ``radius``, rad/m: a box around the disc.

    ``a`` holds the pairs' translations as rows, ``kt`` the Bloch wave vector.
    """
    centre = a @ kt / (2 * np.pi)
    reach = radius * np.linalg.norm(a, axis=1) / (2 * np.pi)
    ms = range(math.floor(-reach[0] - centre[0]), math.ceil(reach[0] - centre[0]) + 1)
    ns = range(math.floor(-reach[1] - centre[1]), math.ceil(reach[1] - centre[1]) + 1)
    return [(m, n) for m in ms for n in ns]


def modelled_orders(
    face: FloquetFace,
    frequency: Any,
    wave_vector: Any,
    *,
    tolerance: float,
    cap: tuple[int, int],
) -> Truncation:
    """The orders a face models over a sweep.

    Every order that propagates (or grazes) at some frequency, plus every
    evanescent one with e^{-2alpha d} > ``tolerance`` at some frequency, within
    |m| <= cap[0], |n| <= cap[1]: the union over the grid.

    Args:
        face: The face: its lattice, medium and distance d to the nearest
            scatterer (`FloquetFace.distance`).
        frequency: The sweep's frequencies, Hz.
        wave_vector: ``None``, one 3-vector or one per frequency, rad/m.
        tolerance: The round-trip tolerance (``floquet_order_tolerance``).
        cap: The order cap (`order_cap`).
    """
    f = np.atleast_1d(np.asarray(frequency, float))
    k = face.wavenumber(f)
    kt = _wave_vectors(wave_vector, len(f))
    a = np.stack([np.asarray(face.a1, float), np.asarray(face.a2, float)])
    distance = face.distance
    if face.stack is not None:
        face.stack.require_lengths()
        return _modelled_through_stack(face, f, kt, a, tolerance=tolerance, cap=cap)
    # keep Re gamma < alpha_max; with gamma^2 = |κ|² - k², Re gamma^2 = Re gamma²
    # - Im gamma², and 2 Re gamma Im gamma = -Im k², the orders below it have
    # |κ|² < Re k² + alpha_max²
    alpha_max = math.log(1 / tolerance) / (2 * distance) if distance > 0 else math.inf
    kept: set[Order] = set()
    cut: set[Order] = set()
    ratio = face.ratios(f)
    if math.isfinite(alpha_max):
        for i, (kf, ktf) in enumerate(zip(k, kt, strict=True)):
            # gamma_p^2 = r_p |kappa|^2 - k^2 < alpha_max^2 + Re k^2 at the
            # largest |1 / r_p|: the box holds every order of every polarization
            reach = 1.0 if ratio is None else float(np.max(np.abs(1 / ratio[i])))
            radius2 = reach * (float(np.real(kf**2)) + alpha_max**2)
            if radius2 < 0:
                continue
            grid = _orders_within(a, ktf, math.sqrt(radius2))
            rows = _rows(
                grid,
                f[i : i + 1],
                np.array([kf]),
                ktf[None],
                a1=a[0],
                a2=a[1],
                ratio=None if ratio is None else ratio[i : i + 1],
            )
            alpha = rows.gamma[0].real
            # an order is modelled when any polarization of it is
            for o, als, props in zip(grid, alpha, rows.propagating[0], strict=True):
                if (props | (als == 0) | (als < alpha_max)).any():
                    inside = abs(o[0]) <= cap[0] and abs(o[1]) <= cap[1]
                    (kept if inside else cut).add(o)
    else:
        kept = {
            (m, n)
            for m in range(-cap[0], cap[0] + 1)
            for n in range(-cap[1], cap[1] + 1)
        }
        cut = set(_ring(cap))
    alpha_cap = math.nan
    if cut:
        ring = _ring(cap)
        rows = _rows(ring, f, k, kt, a1=a[0], a2=a[1], ratio=ratio)
        alpha_cap = float(rows.gamma.real.min())
    return Truncation(sort_orders(kept), cap, sort_orders(cut), alpha_cap)


def _modelled_through_stack(
    face: FloquetFace,
    f: np.ndarray,
    kt: np.ndarray,
    a: np.ndarray,
    *,
    tolerance: float,
    cap: tuple[int, int],
) -> Truncation:
    r"""`modelled_orders` of a face with layers beyond it.

    An order is kept when it propagates in any layer (the face medium, a layer
    or the half-space medium), or when

    .. math::

        e^{-2\mathrm{Re}\,\gamma_0 d}\max(1,|\Gamma_R-\Gamma_0|)>\mathrm{tol}

    at some frequency and polarization, :math:`\gamma_0` its exponent in the face
    medium, :math:`d` the face's distance to the nearest scatterer,
    :math:`\Gamma_0=(\lambda_0-\lambda_\mathrm{in})/(\lambda_0+\lambda_\mathrm{in})`
    the reflection the stack gives the order at the face and
    :math:`\Gamma_R` that of the face's Robin condition: the round trip of a
    scattered wave through the face and back to the scatterer is
    :math:`e^{-2\gamma_0d}` times the stack's reflection, and the Robin condition
    returns :math:`\Gamma_R`, so what the truncation drops is their difference
    (the factor reads 1 for no stack, :math:`\Gamma_0=\Gamma_R`). A guided
    order has a large :math:`\Gamma_0`, which keeps it past the evanescent
    reach of its decay. The candidates are the orders of the cap box, the ring
    just past it and every order whose :math:`|\kappa|` is below the largest
    wave number of the layers at some frequency.
    """
    stack = face.stack
    if stack is None:  # pragma: no cover - the caller tests it
        raise ValueError("a face without layers")
    eps, mu = face.values(f)
    eps_l, mu_l = stack.values(f)
    k0 = 2 * np.pi * f / C0
    k_face = face.wavenumber(f)
    radii = np.sqrt(
        np.maximum(
            np.max(np.real(k0[:, None] ** 2 * eps_l * mu_l), axis=1, initial=0.0),
            np.real(k_face**2),
        ).clip(min=0.0)
    )
    candidates: set[Order] = {
        (m, n) for m in range(-cap[0], cap[0] + 1) for n in range(-cap[1], cap[1] + 1)
    }
    ring = _ring(cap)
    candidates |= set(ring)
    for r, ktf in zip(radii, kt, strict=True):
        candidates |= set(_orders_within(a, ktf, float(r)))
    orders = sort_orders(candidates)
    rows = _rows(orders, f, k_face, kt, a1=a[0], a2=a[1])
    frame = face.frame
    kappa = np.hypot(rows.wave_vector @ frame[0], rows.wave_vector @ frame[1])
    out = exterior_scalars(
        np,
        kappa,
        k0,
        eps,
        eps,
        mu,
        mu,
        area=face.area,
        layers=(eps_l, mu_l),
        thickness=np.asarray(stack.thickness),
    )
    robin = (1j * k0 * out.robin)[:, None, None]
    gamma_r = reflection(np, out.lam_face, robin)
    gamma_0 = reflection(np, out.lam_face, out.lam_in)
    weight = np.maximum(1.0, np.abs(gamma_r - gamma_0))
    alpha = out.gamma.real
    d = face.distance
    decay = np.where(alpha > 0, np.exp(-2 * alpha * d) if np.isfinite(d) else 0.0, 1.0)
    factor = decay * weight
    keep = (out.propagating_any | (factor > tolerance) | (alpha == 0)).any(axis=(0, 2))
    inside = np.array([abs(o[0]) <= cap[0] and abs(o[1]) <= cap[1] for o in orders])
    kept = tuple(o for o, k, i in zip(orders, keep, inside, strict=True) if k and i)
    cut = tuple(o for o, k, i in zip(orders, keep, inside, strict=True) if k and not i)
    alpha_cap, big = math.nan, 1.0
    if cut:
        at_ring = np.array([o in set(ring) for o in orders])
        alpha_cap = float(alpha[:, at_ring].min())
        past = np.array([o in set(cut) for o in orders])
        big = float(weight[:, past].max())
    return Truncation(sort_orders(kept), cap, sort_orders(cut), alpha_cap, big)


def propagating_orders(
    face: FloquetFace, frequency: Any, wave_vector: Any = None
) -> tuple[Order, ...]:
    """The orders that propagate behind ``face`` at some of ``frequency``.

    Strictly: a grazing order is not listed. ``wave_vector`` is one
    3-vector, rad/m, or ``None`` (normal incidence). Sorted (`sort_orders`).

    Raises:
        NotImplementedError: The medium behind the face is not one a Floquet
            port can sit behind (gain, or a real negative wave number squared).
    """
    f = np.atleast_1d(np.asarray(frequency, float)).ravel()
    check_passive(face, f, f"surface {face.surface!r}")
    a = np.stack([np.asarray(face.a1, float), np.asarray(face.a2, float)])
    kt = np.zeros(3) if wave_vector is None else np.asarray(wave_vector, float)
    found: set[Order] = set()
    for fk, k in zip(f, np.atleast_1d(face.reference_wavenumber(f)), strict=True):
        radius = (
            math.sqrt(max(float(np.real(k**2)), 0.0))
            if np.iscomplexobj(k)
            else float(k)
        )
        ratio = face.ratios(fk)
        reach = 1.0 if ratio is None else float(np.max(np.abs(1 / ratio)))
        grid = _orders_within(a, kt, radius * math.sqrt(reach))
        rows = face.rows(grid, fk, kt)
        found |= {o for o, p in zip(grid, rows.propagating[0], strict=True) if p.any()}
    return sort_orders(found)


def _ring(cap: tuple[int, int]) -> list[Order]:
    """The orders just past the cap: |m| = M1 + 1 or |n| = M2 + 1."""
    m1, m2 = cap[0] + 1, cap[1] + 1
    return [
        (m, n)
        for m in range(-m1, m1 + 1)
        for n in range(-m2, m2 + 1)
        if abs(m) == m1 or abs(n) == m2
    ]


@dataclasses.dataclass(frozen=True)
class ExteriorStack:
    r"""The planar layers between a Floquet face and its half-space medium.

    The face's own layer continues for ``thickness[0]`` beyond the face (0
    when the face lies on an interface); layers :math:`1..N` follow outward,
    the last extending to infinity: the half-space medium. ``thickness[j]`` is
    the length of layer :math:`j` (:math:`j=1..N-1`).

    Attributes:
        layers: The `Material` of layers :math:`1..N`, outward (constant,
            isotropic, possibly lossy: a background stack's).
        thickness: :math:`t_0..t_{N-1}`, m.
        stack: The layers as a `Background`, for their complex values.
        deferred: Whether the lengths are unknown: the planes are traced by
            JAX, so only the layers (outward, every layer the face could see)
            are held, for the half-space medium's structure and values. The
            host model, whose planes are numbers, builds the stack that the
            orders and the scalars read.
        planes: The index in ``Background.interfaces`` of each plane beyond
            the face, outward: the planes whose heights :math:`e_1..e_N` bound
            the lengths, :math:`t_j=\sigma(e_{j+1}-e_j)` with :math:`e_0` the
            face's height and :math:`\sigma` the `sign`.
        sign: :math:`\sigma`: +1 for an exterior toward :math:`+z`, -1 toward
            :math:`-z`.
    """

    layers: tuple[Material, ...]
    thickness: tuple[float, ...]
    stack: Background
    deferred: bool = False
    planes: tuple[int, ...] = ()
    sign: int = 1

    @classmethod
    def of(
        cls,
        layers: Sequence[Material],
        thickness: Sequence[float],
        planes: Sequence[int] = (),
        sign: int = 1,
    ) -> ExteriorStack:
        """The stack of ``layers`` with the lengths ``thickness`` (one per layer).

        ``planes`` and ``sign`` are the plane map (`planes`).
        """
        layers = tuple(layers)
        return cls(
            layers,
            tuple(float(t) for t in thickness),
            Background(layers, interfaces=np.arange(len(layers) - 1.0)),
            planes=tuple(int(i) for i in planes),
            sign=sign,
        )

    def values(self, frequency: Any) -> tuple[np.ndarray, np.ndarray]:
        """``(eps, mu)`` of layers :math:`1..N`, ``(n_f, N)`` complex each."""
        f = np.atleast_1d(np.asarray(frequency, float))
        pairs = [layer_constants(self.stack, float(fk)) for fk in f]
        return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])

    @property
    def half_space_may_absorb(self) -> bool:
        """Whether the half-space medium (the last layer) may absorb."""
        return not lossless(self.layers[-1])

    @property
    def may_absorb(self) -> bool:
        """Whether any layer may absorb."""
        return any(not lossless(m) for m in self.layers)

    @classmethod
    def unplaced(cls, layers: Sequence[Material]) -> ExteriorStack:
        """The stack of ``layers`` whose planes are traced: no lengths yet."""
        built = cls.of(layers, [0.0] * len(layers))
        return dataclasses.replace(built, deferred=True)

    def require_lengths(self) -> None:
        """Raise `RuntimeError` for a stack whose planes were traced.

        The orders and the scalars read the lengths: they are computed from
        the host model only, where the planes are numbers.
        """
        if self.deferred:
            raise RuntimeError(
                "internal error: the lengths of a layered exterior were read from "
                "a model whose planes are traced by JAX."
            )

    def key(self) -> bytes:
        """The lengths as bytes, a part of the cache key."""
        self.require_lengths()
        return np.asarray(self.thickness, float).tobytes()


def loss_products(eps_t: Any, eps_n: Any, mu_t: Any, mu_n: Any) -> np.ndarray:
    r"""The products whose imaginary parts tell whether a medium loses, stacked.

    :math:`\varepsilon_t\mu_t` (the wave along the normal),
    :math:`\varepsilon_t\mu_n` (TE off the normal) and
    :math:`\varepsilon_n\mu_t` (TM off the normal): the medium loses for some
    wave where an imaginary part is negative, and for every wave where all
    three are. Equal pairs of an isotropic medium give one product three times.
    """
    return np.stack(
        [np.asarray(eps_t * mu_t), np.asarray(eps_t * mu_n), np.asarray(eps_n * mu_t)]
    )


# --- the face of a Floquet surface ------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class FloquetFace:
    """A Floquet surface's geometry and medium, measured on the imported mesh.

    Attributes:
        surface: The surface name.
        region: The one volume region behind it.
        eps_r: The region's relative permittivity before loss: a float, a
            complex number (a complex field), or the 0-d JAX tracer of a
            uniform field traced by JAX; a permittivity law's high-frequency
            value (`values` gives the permittivity at each frequency).
        mu_r: The region's relative permeability, as ``eps_r``.
        normal: The unit normal pointing into the solve domain.
        origin: A point of the face plane (its nodes' mean), m.
        a1: The first in-plane pair's translation, m.
        a2: The second in-plane pair's translation, m.
        pairs: The two pairs, in ``boundaries`` order.
        area: The face area, m².
        h_face: The longest edge of the face's triangles, m.
        distance: d, m: the smallest normal distance from the face to a
            vertex of an element of another region or of a surface that
            carries a boundary condition or port (other than the pairs and
            Floquet surfaces); ``inf`` when there is none.
        tan_delta: The region's loss tangent (a float, or a tracer).
        conductivity: Its conductivity, S/m (a float, or a tracer).
        law: Its `PermittivityLaw`, or ``None``.
        stack: The layers beyond the face (`ExteriorStack`), or ``None`` for
            a half-space of the face's medium.
        eps_n: The permittivity along the face normal, before loss, when the
            medium is transverse-isotropic about it (`eps_r`, `mu_r`,
            `tan_delta` and `conductivity` then hold the in-plane values);
            ``None`` for an isotropic medium.
        mu_n: The permeability along the normal, as ``eps_n``.
        tan_delta_n: The loss tangent along the normal, as ``eps_n``.
        conductivity_n: The conductivity along the normal, S/m, as ``eps_n``.
    """

    surface: str
    region: str
    eps_r: Any
    mu_r: Any
    normal: np.ndarray
    origin: np.ndarray
    a1: np.ndarray
    a2: np.ndarray
    pairs: tuple[Pairing, Pairing]
    area: float
    h_face: float
    distance: float
    tan_delta: Any = 0.0
    conductivity: Any = 0.0
    law: PermittivityLaw | None = None
    stack: ExteriorStack | None = None
    eps_n: Any = None
    mu_n: Any = None
    tan_delta_n: Any = None
    conductivity_n: Any = None

    @property
    def anisotropic(self) -> bool:
        r"""Whether the medium is transverse-isotropic about the face normal.

        Structural: a medium given as principal values (even equal ones) is
        read as one, so that the answer does not change with the values.
        """
        return self.eps_n is not None

    @property
    def may_absorb(self) -> bool:
        """Whether the medium may absorb, from its structure alone.

        A permittivity law, a complex value, or a loss tangent or conductivity
        that is nonzero or traced by JAX. Static, so that dtypes that
        depend on it are known before the solve; `lossy_at` tells whether it
        does absorb.
        """
        return (
            self.law is not None
            or any(np.iscomplexobj(v) for v in (self.eps_r, self.mu_r))
            or any(
                is_traced(v) or v != 0
                for v in (
                    self.tan_delta,
                    self.conductivity,
                    *self._normal_losses,
                    *self._normal_complex,
                )
            )
        )

    @property
    def _normal_losses(self) -> tuple[Any, ...]:
        """The loss tangent and conductivity along the normal (none if isotropic)."""
        if not self.anisotropic:
            return ()
        return (self.tan_delta_n, self.conductivity_n)

    @property
    def _normal_complex(self) -> tuple[Any, ...]:
        """The values along the normal that are complex, as 1 (none if isotropic)."""
        if not self.anisotropic:
            return ()
        return tuple(1 for v in (self.eps_n, self.mu_n) if np.iscomplexobj(v))

    @property
    def reference_may_absorb(self) -> bool:
        """`may_absorb` of the half-space medium (the last layer, or the face's)."""
        if self.stack is None:
            return self.may_absorb
        return self.stack.half_space_may_absorb

    @property
    def exterior_may_absorb(self) -> bool:
        """Whether the face's medium or any layer beyond it may absorb."""
        return self.may_absorb or (self.stack is not None and self.stack.may_absorb)

    def half_space_values(self, frequency: Any) -> tuple[np.ndarray, np.ndarray]:
        """``(eps, mu)`` per frequency, ``(n_f,)`` each, of the half-space medium."""
        if self.stack is None:
            return self.values(frequency)
        eps, mu = self.stack.values(frequency)
        return eps[:, -1], mu[:, -1]

    def reference_wavenumber(self, frequency: Any) -> Any:
        """`wavenumber` of the half-space medium, rad/m (the face's without a stack)."""
        if self.stack is None:
            return self.wavenumber(frequency)
        k = wavenumber(frequency, *self.half_space_values(frequency))
        return k if self.stack.half_space_may_absorb else np.real(k)

    def reference_lossy_at(self, frequency: Any) -> bool:
        r"""`lossy_at` of the half-space medium (the face's without a stack)."""
        if self.stack is None:
            return self.lossy_at(frequency)
        eps, mu = self.half_space_values(frequency)
        return bool(np.any((eps * mu).imag < 0))

    def reference_index_at(self, frequency: Any) -> Any:
        """`index_at` of the half-space medium."""
        if self.stack is None:
            return self.index_at(frequency)
        eps, mu = self.half_space_values(frequency)
        n = np.sqrt(eps * mu)
        return n if self.stack.half_space_may_absorb else np.real(n)[0].item()

    def values(self, frequency: Any) -> tuple[np.ndarray, np.ndarray]:
        r"""``(eps, mu)`` per frequency, ``(n_f,)`` each: the medium's values.

        :math:`\varepsilon=\varepsilon_r(1-i\tan\delta)-i\sigma/
        (\varepsilon_0\omega)`, with :math:`\varepsilon_r(f)` a law's value where
        the medium follows one. Real arrays when no value has an imaginary
        part, complex ones otherwise (:math:`e^{+i\omega t}`: loss is a
        negative imaginary part).

        Args:
            frequency: Hz.
        """
        return _medium_values(
            self.eps_r,
            self.mu_r,
            self.tan_delta,
            self.conductivity,
            self.law,
            frequency,
        )

    def normal_values(self, frequency: Any) -> tuple[np.ndarray, np.ndarray]:
        r"""``(eps_n, mu_n)``, ``(n_f,)`` each: the values along the normal.

        As `values`, for the principal values along the face normal of a
        transverse-isotropic medium; `values` itself for an isotropic one.
        """
        if not self.anisotropic:
            return self.values(frequency)
        return _medium_values(
            self.eps_n,
            self.mu_n,
            self.tan_delta_n,
            self.conductivity_n,
            self.law,
            frequency,
        )

    def ratios(self, frequency: Any) -> np.ndarray | None:
        r"""``(n_f, 2)`` the coefficients of :math:`\kappa^2` in :math:`\gamma^2`.

        :math:`\mu_t/\mu_n` (TE) and :math:`\varepsilon_t/\varepsilon_n` (TM), in
        `POLARIZATIONS` order; ``None`` for an isotropic medium, whose both are 1.
        """
        if not self.anisotropic:
            return None
        eps, mu = self.values(frequency)
        eps_n, mu_n = self.normal_values(frequency)
        return np.stack([mu / mu_n, eps / eps_n], axis=-1)

    def wavenumber(self, frequency: Any) -> Any:
        """K = 2πf/c0 · sqrt(eps_r mu_r) of the medium at ``frequency``, rad/m.

        Complex where the medium absorbs (`wavenumber`).
        """
        if not self.may_absorb:
            return wavenumber(frequency, self.eps_r, self.mu_r)
        return wavenumber(frequency, *self.values(frequency))

    def value_tangent(
        self, prop: str, frequency: Any, direction: complex = 1.0
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""``(d eps, d mu)`` per frequency along a leaf of the medium, ``(n_f,)`` each.

        The derivative of `values` with respect to ``prop`` moved by
        ``direction`` (1: the real part of the leaf, :math:`i`: its imaginary
        part, for a complex leaf), with
        :math:`\varepsilon=\varepsilon_r(1-i\tan\delta)-i\sigma/
        (\varepsilon_0\omega)`: :math:`1-i\tan\delta` along
        :math:`\varepsilon_r`, :math:`-i\varepsilon_r` along :math:`\tan\delta`,
        :math:`-i/(\varepsilon_0\omega)` along :math:`\sigma`, and 1 along
        :math:`\mu_r` (in :math:`\mu`). :math:`\varepsilon_r` is a law's value
        where the medium follows one.

        Args:
            prop: ``"eps_r"``, ``"mu_r"``, ``"tan_delta"`` or ``"conductivity"``.
            frequency: Hz.
            direction: The direction of the leaf in the complex plane.
        """
        f = np.atleast_1d(np.asarray(frequency, float))
        one = np.full(f.shape, complex(direction))
        zero = np.zeros(f.shape, complex)
        base = np.asarray(self.law(f)) if self.law is not None else self.eps_r
        match prop:
            case "eps_r":
                return one * (1 - 1j * float(self.tan_delta)), zero
            case "mu_r":
                return zero, one
            case "tan_delta":
                return -1j * base * one, zero
            case "conductivity":
                return -1j * one / (const.epsilon_0 * 2 * np.pi * f), zero
        raise ValueError(f"No medium leaf {prop!r}.")

    def traced_values(self, frequency: Any) -> tuple[Any, Any]:
        r"""``(eps, mu)`` per frequency as JAX arrays, with a traced loss kept.

        The values of `values` on ``jax.numpy``: a loss tangent, a conductivity
        or a complex :math:`\varepsilon_r` or :math:`\mu_r` traced by JAX stays a
        function of it, which `values` (a host function of concrete numbers)
        cannot hold. Real, scalar-like arrays where the medium cannot absorb
        (`may_absorb`), complex ``(n_f,)`` ones otherwise.

        A loss leaf or a complex leaf differentiates only where the medium
        loses strictly, :math:`\mathrm{Im}(\varepsilon\mu)<0` at every
        frequency; elsewhere its gradient is refused on the host
        (`_lossy_set_guard`), as the solve's own backward refuses it.

        Args:
            frequency: Hz, concrete.
        """
        f = np.atleast_1d(np.asarray(frequency, float))
        if not self.may_absorb:
            return jnp.asarray(self.eps_r), jnp.asarray(self.mu_r)
        base = np.asarray(self.law(f)) if self.law is not None else self.eps_r
        guarded = _lossy_set_guard(self.region, self.surface, f)
        return guarded(
            jnp.asarray(base),
            jnp.asarray(self.mu_r),
            jnp.asarray(self.tan_delta),
            jnp.asarray(self.conductivity),
        )

    def traced_index(self, frequency: Any) -> Any:
        r"""`index_at` on JAX arrays: a traced loss stays a function of its value.

        A scalar for a constant medium (a loss tangent alone), ``(n_f,)`` where
        a law or a conductivity makes it depend on the frequency.
        """
        if not self.may_absorb:
            return self.index
        eps, mu = self.traced_values(frequency)
        n = jnp.sqrt(eps * mu)
        if self.law is None and not is_traced(self.conductivity):
            return n[0] if not float(self.conductivity) else n
        return n

    def lossy_at(self, frequency: Any) -> bool:
        r"""Whether :math:`\mathrm{Im}\,k^2<0` at some of ``frequency``.

        For some wave of the medium: `loss_products` of its principal values.
        """
        eps, mu = self.values(frequency)
        eps_n, mu_n = self.normal_values(frequency)
        return bool(np.any(loss_products(eps, eps_n, mu, mu_n).imag < 0))

    def index_at(self, frequency: Any) -> Any:
        r"""The index :math:`\sqrt{\varepsilon_r\mu_r}`: a float, or per frequency.

        A float for a constant real medium; ``(n_f,)`` for a permittivity law
        or a conductivity; complex wherever the medium absorbs.
        """
        if not self.may_absorb:
            return self.index
        eps, mu = self.values(frequency)
        n = np.sqrt(eps * mu)
        if self.law is None and not float(self.conductivity):
            return n[0].item()
        return n

    @property
    def frame(self) -> np.ndarray:
        """The lattice frame ``(ê1, ê2, ê3)`` as rows."""
        return lattice_frame(self.a1, self.a2)

    @property
    def plane(self) -> tuple[tuple[float, ...], ...]:
        """``(a1, a2, inward normal)`` as tuples of floats: the face's static plane."""
        return tuple(
            tuple(float(x) for x in v) for v in (self.a1, self.a2, self.normal)
        )

    @property
    def reciprocal(self) -> np.ndarray:
        """``(b1, b2)`` as rows, rad/m."""
        return reciprocal_lattice(self.a1, self.a2)

    @property
    def index(self) -> Any:
        """N = sqrt(eps_r mu_r): a JAX scalar where the medium is traced."""
        if is_traced((self.eps_r, self.mu_r)):
            return jnp.sqrt(self.eps_r * self.mu_r)
        return math.sqrt(self.eps_r * self.mu_r)

    def cap(self, order: int) -> tuple[int, int]:
        """The order cap at element order ``order``."""
        b1, b2 = self.reciprocal
        return order_cap(b1, b2, self.h_face, order)

    def rows(
        self, orders: Sequence[Order], frequency: Any, wave_vector: Any
    ) -> OrderRows:
        r"""`order_rows` of ``orders`` in this face's lattice and its half-space medium.

        Without layers beyond the face that is the face's own medium; with
        them, the last layer's (an order propagates where the port reads it).
        A transverse-isotropic medium has :math:`\gamma` and the propagation
        per polarization (`OrderRows`).
        """
        if self.stack is not None:
            f = np.atleast_1d(np.asarray(frequency, float))
            return _rows(
                tuple(orders),
                f,
                self.reference_wavenumber(f),
                _wave_vectors(wave_vector, len(f)),
                a1=self.a1,
                a2=self.a2,
            )
        if not self.may_absorb and not self.anisotropic:
            return order_rows(
                orders,
                frequency,
                wave_vector,
                a1=self.a1,
                a2=self.a2,
                eps_r=self.eps_r,
                mu_r=self.mu_r,
            )
        f = np.atleast_1d(np.asarray(frequency, float))
        return _rows(
            tuple(orders),
            f,
            self.wavenumber(f),
            _wave_vectors(wave_vector, len(f)),
            a1=self.a1,
            a2=self.a2,
            ratio=self.ratios(f),
        )


def floquet_ports_in(ports: Iterable[Any]) -> tuple[FloquetPort, ...]:
    """The Floquet ports among ``ports``, in model order (empty: none)."""
    return tuple(p for p in ports if isinstance(p, FloquetPort))


def floquet_surfaces(ports: Iterable[Any]) -> dict[str, tuple[FloquetPort, ...]]:
    """The Floquet ports among ``ports`` by surface, in model order."""
    out: dict[str, list[FloquetPort]] = {}
    for port in floquet_ports_in(ports):
        out.setdefault(port.surface, []).append(port)
    return {s: tuple(group) for s, group in out.items()}


def surface_lead(surface: str, ports: Sequence[FloquetPort]) -> str:
    """What opens a message about Floquet surface ``surface``: its first port."""
    return f"FloquetPort {ports[0].name!r} on surface {surface!r}"


def _edges(triangles: np.ndarray) -> np.ndarray:
    """``(3t, 2)`` sorted node pairs of the triangles' edges."""
    return np.sort(triangles[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2), axis=1)


def _vec(x: Iterable[float]) -> str:
    return "(" + ", ".join(f"{float(v):.6g}" for v in x) + ")"


def floquet_face(
    model: Model,
    surface: str,
    lead: str,
    pairs: Sequence[Pairing] | None = None,
    sources: Sequence[Any] = (),
) -> FloquetFace:
    """Check ``surface`` as a Floquet surface of ``model`` and measure it.

    The checks, in order (the first two after planarity
    and one-sidedness): a periodic pair exists; no pair translates out of
    the face plane; the rim lies on two pairs and nothing else; the face
    spans whole periods (rim twins on the face); one region behind it; that
    region isotropic and passive (lossless, or absorbing: a loss tangent, a
    conductivity, a permittivity law or a complex uniform field) and one
    medium (the same at every point).

    Args:
        model: The model (its pairs may still be being built).
        surface: The surface name.
        lead: What opens every message, e.g. ``FloquetPort 'p' on surface
            'top'``.
        pairs: The model's pairings in ``boundaries`` order; read from the
            model when ``None``.
        sources: The problem's sources: a point dipole, the ends of a line
            current and the corners of a surface current count as scatterers
            for the face's `FloquetFace.distance`.

    Raises:
        ValueError: No pair, or a pair translating along the normal.
        PortGeometryError: Not planar, the domain on both sides, rim edges
            on no pair, or rim twins off the face.
        NotImplementedError: The rim on one pair only, several regions
            behind the face, or a medium that is anisotropic, blended, per
            element, a gain medium or one with :math:`k^2` neither positive
            nor with a negative imaginary part.
    """
    pairs = list(model._periodic if pairs is None else pairs)  # noqa: SLF001
    if not pairs:
        raise ValueError(
            f"{lead}: the model has no gfem.Periodic pair, but a Floquet port's "
            "diffraction orders are those of a periodic cell. Pair the surfaces "
            f"that meet {surface!r} with gfem.Periodic, or end a closed model with "
            "gfem.WavePort or gfem.Absorbing."
        )
    tris, tets, origin, normal = _plane(model, surface, lead)
    for p in pairs:
        a = np.asarray(p.translation)
        if abs(float(a @ normal)) > IN_PLANE_SINE * float(np.linalg.norm(a)):
            raise ValueError(
                f"{lead}: {p.label} translates along the normal of {surface!r}, so "
                f"{surface!r} is not an open face of the cell. Remove that pair: a "
                "Floquet port needs the cell open along its normal."
            )
    p1, p2 = _rim_pairs(model, surface, lead, tris, pairs)
    for p in (p1, p2):
        _check_twins(model, surface, lead, tris, p)
    region, material = _medium(model, surface, lead, tets, normal)
    split = transverse_split(material, normal)
    x = model.mesh.imported_nodes[tris]
    area = 0.5 * float(
        np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1).sum()
    )
    e = _edges(tris)
    nodes = model.mesh.imported_nodes
    stack = _exterior_stack(model, surface, lead, region, material, normal, origin)
    return FloquetFace(
        surface=surface,
        region=region,
        eps_r=_medium_value(material, "eps_r") if split is None else split[0][0],
        mu_r=_medium_value(material, "mu_r") if split is None else split[1][0],
        tan_delta=(
            _medium_value(material, "tan_delta", 0.0) if split is None else split[2][0]
        ),
        conductivity=(
            _medium_value(material, "conductivity", 0.0)
            if split is None
            else split[3][0]
        ),
        eps_n=None if split is None else split[0][1],
        mu_n=None if split is None else split[1][1],
        tan_delta_n=None if split is None else split[2][1],
        conductivity_n=None if split is None else split[3][1],
        law=material.eps_r if isinstance(material.eps_r, PermittivityLaw) else None,
        normal=normal,
        origin=origin,
        a1=np.asarray(p1.translation, float),
        a2=np.asarray(p2.translation, float),
        pairs=(p1, p2),
        area=area,
        h_face=float(np.linalg.norm(nodes[e[:, 0]] - nodes[e[:, 1]], axis=1).max()),
        distance=min(
            _distance(model, region, origin, normal, surface),
            _source_distance(sources, origin, normal),
        ),
        stack=stack,
    )


#: The relative tolerance on the mesh's z extent for a plane lying on the face.
PLANE_ON_FACE = 1e-9


def _traced_leaf(material: Material | MaterialField) -> str:
    """The name of the first leaf of ``material`` traced by JAX, or ``""``."""
    for name in ("eps_r", "mu_r", "tan_delta", "conductivity"):
        if is_traced(getattr(material, name)):
            return name
    return ""


def _check_leaves(
    lead: str, surface: str, layers: Sequence[Material], indices: Sequence[int]
) -> None:
    """Raise `NonDifferentiableError` naming the first layer leaf traced by JAX."""
    for layer, k in zip(layers, indices, strict=True):
        leaf = _traced_leaf(layer)
        if leaf:
            raise NonDifferentiableError(
                f"{lead}: {leaf} of background layer {k} is traced by JAX, but a "
                f"layer beyond the face of {surface!r} is read as a number: its "
                "values enter the orders and the port reference. Give the layer "
                "as a fixed material."
            )


def _exterior_stack(  # noqa: PLR0911, PLR0912, PLR0917
    model: Model,
    surface: str,
    lead: str,
    region: str,
    material: Material | MaterialField,
    normal: np.ndarray,
    origin: np.ndarray,
) -> ExteriorStack | None:
    r"""The layers of ``Model(background=)`` beyond a :math:`\pm\hat z` face, if any.

    The face's layer is the one its region lies in; an interface at the
    face's height (within :math:`10^{-9}` of the mesh's :math:`z` extent)
    counts as beyond it, at distance 0 (so the layer behind the interface is
    the first exterior layer). The exterior side is opposite to ``normal``,
    which points into the solve domain.

    Raises:
        NotImplementedError: A tilted face with an interface or a ground plane
            in the background, or a ground plane beyond the face.
        ValueError: The face's region is not the material of the layer the face
            lies in (a `MaterialField` region must hold that layer's values).
        NonDifferentiableError: A leaf of a layer's material is traced by JAX:
            the layers' values enter the orders and the port reference as
            numbers. The planes and the face's own medium may be traced (the
            former give a stack with no lengths, `ExteriorStack.unplaced`).
    """
    background = model.background
    if background is None:
        return None
    interfaces_present = len(background.interfaces) > 0
    if not interfaces_present and background.ground is None:
        return None
    if math.hypot(float(normal[0]), float(normal[1])) > IN_PLANE_SINE:
        raise NotImplementedError(
            f"{lead}: the face of {surface!r} is not normal to z, and the model's "
            "background has planes (interfaces or a ground plane); a layered "
            "exterior is read beyond a face normal to z only. Rotate the cell so "
            "that the face is normal to z, or give the background one layer."
        )
    mesh = model.mesh
    traced_nodes = is_traced(mesh.nodes)
    if traced_planes(background):
        # whether, and how far, a layer lies beyond the face is read from the
        # planes' heights, which only the host model holds as numbers: here the
        # layers the face could see, outward, for the half-space medium
        if not interfaces_present:
            return None
        outward = list(background.layers)
        outward = outward[-2::-1] if float(normal[2]) > 0 else outward[1:]
        return ExteriorStack.unplaced(outward)
    planes = np.asarray(background.interfaces, float).reshape(-1)
    z = np.asarray(mesh.imported_nodes, float)[:, 2]
    tol = PLANE_ON_FACE * float(np.ptp(z))
    # the face's height is that of its nodes where they stand: a moved face is
    # nearer to or farther from the planes
    used = np.unique(mesh.triangles[mesh.triangle_tags == mesh.region(surface).tag])
    z_face = float(origin[2])
    if not traced_nodes:
        z_face = float(np.asarray(mesh.nodes, float)[used, 2].mean())
    below = float(normal[2]) > 0  # the domain is above: the exterior is below
    ground = background.ground
    if below and ground is not None and float(ground) < z_face - tol:
        raise NotImplementedError(
            f"{lead}: the background's ground plane (z = {float(ground):g} m) lies "
            f"beyond the face of {surface!r} (z = {z_face:g} m), and a PEC beyond a "
            "Floquet face is not modelled. Mesh down to the ground plane and put "
            "gfem.PEC on it, ending the cell there."
        )
    if below:
        i_face = int(np.sum(planes <= z_face + tol))
        count = i_face
    else:
        i_face = int(np.sum(planes < z_face - tol))
        count = len(planes) - i_face
    if count == 0:
        return None
    step = -1 if below else 1
    indices = [i_face + step * j for j in range(count + 1)]
    _check_leaves(lead, surface, [background.layers[k] for k in indices], indices)
    from gfem._engine.incident import same_material

    layer = background.layers[i_face]
    # a face medium traced by JAX is the layer's value at the point of the
    # solve: the host model, whose values are numbers, makes the comparison
    if not _traced_leaf(material):
        if isinstance(material, MaterialField):
            names = ("eps_r", "mu_r", *_LOSS)
            same = all(
                _medium_value(material, n, _DEFAULTS[n]) == getattr(layer, n)
                for n in names
            )
        else:
            same = same_material(material, layer)
        if not same:
            raise ValueError(
                f"{lead}: region {region!r} behind {surface!r} is {material!r}, but "
                f"the background layer the face lies in is {layer!r}. A layer "
                "beyond the face continues the medium behind it, so the two must "
                "be the same gfem.Material (or a uniform MaterialField with "
                "its values)."
            )
    if traced_nodes:
        # the face's height is the host model's, where the nodes are numbers
        return ExteriorStack.unplaced([background.layers[k] for k in indices[1:]])
    beyond = planes[:i_face][::-1] if below else planes[i_face:]
    edges = [z_face, *map(float, beyond)]
    lengths = [abs(b - a) for a, b in itertools.pairwise(edges)]
    lengths = [0.0 if t <= tol else t for t in lengths]
    # the plane of each layer's far side: index i_face - j below the face,
    # i_face + j - 1 above it
    where = [i_face - j if below else i_face + j - 1 for j in range(1, count + 1)]
    return ExteriorStack.of(
        [background.layers[k] for k in indices[1:]],
        lengths,
        planes=where,
        sign=-1 if below else 1,
    )


def _flat(x: np.ndarray, used: np.ndarray, lead: str) -> tuple[np.ndarray, np.ndarray]:
    """The centroid and best-fit normal of the nodes ``used`` of ``x``.

    Raises:
        PortGeometryError: A node is off the best-fit plane by more than
            `PLANE_RTOL` of the face's size.
    """
    origin = x[used].mean(axis=0)
    *_, vt = np.linalg.svd(x[used] - origin, full_matrices=False)
    normal = vt[2]
    size = float(np.ptp(x[used], axis=0).max())
    off = float(np.abs((x[used] - origin) @ normal).max())
    if off > PLANE_RTOL * size:
        raise PortGeometryError(
            f"{lead}: the surface is not planar (its nodes are up to {off:.3g} m "
            "off their best-fit plane). A Floquet surface is one flat face across "
            "the cell."
        )
    return origin, normal


def check_planar(model: Model) -> None:
    """Raise when a moved node has bent a Floquet surface off its plane.

    The face terms of a Floquet port assume a flat face: a rigid translation
    along its normal and any motion in its plane keep it flat (the shape
    derivative of the face's terms is exact for those only), a bump does not.
    Nothing is checked while the nodes sit at their imported positions
    (`floquet_face` checked those).

    Raises:
        PortGeometryError: A Floquet surface is not planar at the moved nodes.
    """
    mesh = model.mesh
    nodes = np.asarray(mesh.nodes)
    if not np.any(nodes != mesh.imported_nodes):
        return
    for surface, ports in floquet_surfaces(model.ports).items():
        used = np.unique(mesh.triangles[mesh.triangle_tags == mesh.region(surface).tag])
        _flat(nodes, used, surface_lead(surface, ports))


def _plane(
    model: Model, surface: str, lead: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The face's triangles, the elements behind them, a point and the inward normal.

    Raises:
        PortGeometryError: The face is not planar, or not one-sided.
    """
    mesh = model.mesh
    x = mesh.imported_nodes
    sel = np.flatnonzero(mesh.triangle_tags == mesh.region(surface).tag)
    tris = mesh.triangles[sel]
    used = np.unique(tris)
    origin, normal = _flat(x, used, lead)
    active = model._domain.active  # noqa: SLF001
    nb = mesh.triangle_neighbours[sel]
    side_ok = (nb >= 0) & active[np.maximum(nb, 0)]
    if (side_ok.sum(axis=1) != 1).any():
        raise PortGeometryError(
            f"{lead}: the solve domain lies on both sides of {surface!r} (or on "
            "neither); a Floquet surface has the domain on one side only."
        )
    tets = np.where(side_ok[:, 0], nb[:, 0], nb[:, 1])
    centroid = x[mesh.tetrahedra[tets]].mean(axis=1)
    inward = np.sign((centroid - x[tris].mean(axis=1)) @ normal)
    return tris, tets, origin, normal * inward[0]


def _rim_surfaces(
    model: Model, surface: str, tris: np.ndarray
) -> dict[tuple[int, int], set[str]]:
    """Per rim edge of the face (node pair), the other surfaces that hold it."""
    mesh = model.mesh
    tag = mesh.region(surface).tag
    keys, counts = np.unique(_edges(tris), axis=0, return_counts=True)
    rim = [tuple(r) for r in keys[counts == 1].tolist()]
    names = mesh._region_names(surfaces=True)  # noqa: SLF001
    on: dict[tuple[int, int], set[str]] = {r: set() for r in rim}
    all_e = _edges(mesh.triangles)
    n = len(mesh.imported_nodes)
    near = np.isin(all_e[:, 0] * n + all_e[:, 1], [i * n + j for i, j in rim])
    tags = np.repeat(mesh.triangle_tags, 3)[near]
    for (i, j), t in zip(all_e[near].tolist(), tags.tolist(), strict=True):
        if t != tag:
            on[i, j].add(names.get(t, str(t)))
    return on


def _rim_pairs(
    model: Model, surface: str, lead: str, tris: np.ndarray, pairs: list[Pairing]
) -> tuple[Pairing, Pairing]:
    """The two pairs the face's rim lies on, in ``boundaries`` order.

    Raises:
        NotImplementedError: The rim lies on one pair, the rest on walls.
        PortGeometryError: Rim edges lie on no pair.
    """
    mesh = model.mesh
    on = _rim_surfaces(model, surface, tris)
    rim = list(on)
    pair_of = {s: k for k, p in enumerate(pairs) for s in (p.first, p.second)}
    met: set[int] = set()
    lone: list[tuple[int, int]] = []
    walls: set[str] = set()
    for key, surfaces in on.items():
        found = {pair_of[s] for s in surfaces if s in pair_of}
        if not found:
            lone.append(key)
            walls |= surfaces
        met |= found
    if lone and len(met) == 1:
        listed = ", ".join(repr(w) for w in sorted(walls)) or "no other surface"
        raise NotImplementedError(
            f"{lead}: its rim lies on one periodic pair ({pairs[min(met)].label}) "
            f"and on {listed}. In this version of gfem a Floquet port needs a cell "
            "periodic along both directions of its face: pair the two walls with "
            "gfem.Periodic as well; one element across them is enough. A 1D "
            "grating is modelled this way: read its section with "
            "gfem.Mesh.from_gmsh_cross_section and pair 'front' with 'back'."
        )
    if lone or len(met) != 2:
        lone = lone or rim
        where = mesh.imported_nodes[list(lone[0])].mean(axis=0)
        raise PortGeometryError(
            f"{lead}: {len(lone)} edges of its rim lie on no periodic pair's "
            f"surface (one at {_vec(where)} m). A Floquet surface spans the "
            "whole cell, its rim on the surfaces of two gfem.Periodic pairs: make "
            f"{surface!r} one planar face across the cell, with no other boundary "
            "or structure on it."
        )
    i, j = sorted(met)
    return pairs[i], pairs[j]


def _check_twins(
    model: Model, surface: str, lead: str, tris: np.ndarray, p: Pairing
) -> None:
    """The face meets both surfaces of ``p`` along twin edges (whole periods).

    Raises:
        PortGeometryError: An edge on one side whose twin is not a face edge.
    """
    edges = side_edges(model.mesh, p, tris)
    for k, other, first, second in (
        (1, 2, p.first, p.second),
        (2, 1, p.second, p.first),
    ):
        missing = edges[k] - edges[other]
        if missing:
            raise PortGeometryError(
                f"{lead}: it meets {first!r} along {len(missing)} edges whose "
                f"twins on {second!r} are not edges of {surface!r}, so the face "
                f"is not one period of the cell. Mesh {surface!r} across the "
                "whole cell."
            )


def _medium(
    model: Model, surface: str, lead: str, tets: np.ndarray, normal: np.ndarray
) -> tuple[str, Material | MaterialField]:
    """The one region behind the face and its material.

    Raises:
        NotImplementedError: Several regions, or an unsupported medium.
        NonDifferentiableError: A transverse-isotropic medium whose values
            are traced by JAX.
    """
    from gfem._engine.coefficients import refuse_mu_law

    mesh = model.mesh
    volumes = mesh._region_names()  # noqa: SLF001
    regions = list(dict.fromkeys(volumes[int(t)] for t in mesh.tetrahedron_tags[tets]))
    if len(regions) > 1:
        raise NotImplementedError(
            f"{lead}: the elements behind {surface!r} belong to regions "
            f"{', '.join(repr(r) for r in regions)}. In this version of gfem a "
            "Floquet port needs one homogeneous region behind its face, because "
            "its orders are plane waves in that medium. Move the face off the "
            "structure, leaving a layer of one material between them."
        )
    region = regions[0]
    material = model.materials[region]
    # the order table reads one wave number per frequency, from a permittivity
    # law at most: a permeability law would be read as its mu_inf
    refuse_mu_law(material, lead, region)
    if isinstance(material, Material) and _is_law_tuple(material.eps_r):
        # the order table reads one law per frequency; a law per principal axis
        # has no single wave number for an order
        what = "a permittivity law per principal axis"
    else:
        what = _unsupported_medium(material, normal)
    if what == _PER_ELEMENT:
        raise NotImplementedError(
            f"{lead}: region {region!r} behind it has {what}. In this version of "
            "gfem a Floquet port needs one homogeneous isotropic medium "
            "behind its face; to differentiate with respect to that medium, assign "
            "gfem.MaterialField.uniform(region, material), or a MaterialField with "
            "one value of eps_r and mu_r."
        )
    if what:
        raise NotImplementedError(_unfit(lead, region, what))
    return region, material


_PER_ELEMENT = "a MaterialField with one value per element"
_LOSS = ("tan_delta", "conductivity")


def _unsupported_medium(material: Material | MaterialField, normal: Any) -> str:
    r"""What makes a half-space medium unsupported, or ``""``.

    A uniform `MaterialField` (one value of eps_r and of mu_r for the region,
    complex or with loss leaves) is supported, and may be traced by JAX: this
    reads only its structure (type, ``n_elements`` and ``blend``), and the
    values only where they are concrete. A medium given as principal values
    (a tensor-valued `Material`, or a field with ``axes``) is supported when it
    is transverse-isotropic about the face ``normal`` (`transverse_split`); its
    values must be concrete. A medium that follows a law has values per
    frequency, checked at the order table (`check_passive`); a traced one is
    checked on the host, where the solve runs on concrete values.

    Raises:
        NonDifferentiableError: A transverse-isotropic medium traced by JAX.
    """
    if isinstance(material, MaterialField):
        checks = [
            (material.blend is not None, "a blended MaterialField"),
            (material.n_elements is not None, _PER_ELEMENT),
        ]
        what = next((what for bad, what in checks if bad), "")
        if what:
            return what
    split = transverse_split(material, normal)
    if isinstance(split, str):
        return split
    leaves = {n: getattr(material, n) for n in ("eps_r", "mu_r", *_LOSS)}
    if isinstance(leaves["eps_r"], PermittivityLaw):
        if any(is_traced(x) for x in jax.tree_util.tree_leaves(leaves["eps_r"])):
            raise NonDifferentiableError(
                "the permittivity law of a medium behind a Floquet port has "
                "parameters traced by JAX: their gradients are not available in "
                "this version. Hold the law's parameters with jax.lax.stop_gradient."
            )
        return ""
    if any(v is not None and is_traced(v) for v in leaves.values()):
        return ""
    if split is not None:
        return _passivity_normal(split)
    held = {n: _concrete(v, _DEFAULTS[n]) for n, v in leaves.items()}
    # the signs of the wave number squared do not depend on the frequency
    # without a law (conductivity adds to the loss at every frequency)
    eps, mu = _medium_values(
        held["eps_r"],
        held["mu_r"],
        held["tan_delta"],
        held["conductivity"],
        None,
        1e12,
    )
    return _passivity(eps, mu)


_DEFAULTS = {"eps_r": 1.0, "mu_r": 1.0, "tan_delta": 0.0, "conductivity": 0.0}

#: Relative tolerance of "two principal values are equal" and "a principal
#: axis lies along the normal": the tensors are compared to the largest entry
#: of the tensor, so a round-off in the rotation (a few ulp, 1e-15) is far
#: below it and a deliberate 1e-6 tilt far above.
_TENSOR_TOL = 1e-9


def _isotropic(material: Material | MaterialField) -> bool:
    """Whether the material is given as one value per property (no principal axes)."""
    if isinstance(material, MaterialField):
        return material.axes is None
    return material.isotropic


def transverse_split(
    material: Material | MaterialField, normal: np.ndarray
) -> tuple[tuple[Any, Any], ...] | str | None:
    r"""The values of a medium along and across the face normal, or why it has none.

    A medium given as principal values (a tensor-valued `Material`, or a
    `MaterialField` with ``axes``) is *transverse-isotropic about* ``normal``
    when each of its four tensor properties :math:`T` (``eps_r``, ``mu_r``,
    ``tan_delta``, ``conductivity``) has the normal as a principal axis,
    :math:`P T n=0` with :math:`P=I-nn^\mathsf{T}`, and equal in-plane values,
    :math:`PTP=t\,P`. Both are tested to `_TENSOR_TOL` of the largest entry
    of :math:`T`, on the structure of the material and its concrete values.

    Args:
        material: The face's material.
        normal: The unit normal of the face.

    Returns:
        ``None`` for an isotropic material (given as one value per property);
        else, for ``eps_r``, ``mu_r``, ``tan_delta`` and ``conductivity`` in
        that order, the pair ``(t, n)`` of the value across the normal and along
        it; or the reason the medium is not transverse-isotropic.

    Raises:
        NonDifferentiableError: A value is traced by JAX.
    """
    if _isotropic(material):
        return None
    names = ("eps_r", "mu_r", "tan_delta", "conductivity")
    for name in names:
        if is_traced(getattr(material, name)):
            raise NonDifferentiableError(
                f"the {name} of the half-space medium behind a Floquet face is "
                "given as principal values and traced by JAX: its derivative is "
                "not available for a transverse-isotropic medium in this version. "
                "Give the values as fixed numbers (jax.lax.stop_gradient)."
            )
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    # an orthonormal frame of the face plane
    helper = np.eye(3)[int(np.argmin(np.abs(n)))]
    e1 = np.cross(n, helper)
    e1 /= np.linalg.norm(e1)
    frame = np.stack([e1, np.cross(n, e1)])
    out = []
    for name in names:
        value = getattr(material, name)
        if isinstance(value, PermittivityLaw):
            values = np.full(3, float(value.eps_inf))
        elif isinstance(material, MaterialField):
            values = np.asarray(field_principal_values(material, name))
        else:
            values = np.broadcast_to(np.asarray(value), (3,))
        tensor = principal_tensor(values, material.axes)
        scale = float(np.abs(tensor).max())
        cross = frame @ tensor @ n
        block = frame @ tensor @ frame.T
        if np.abs(cross).max() > _TENSOR_TOL * scale:
            return f"a principal axis of {name} that is not along the face normal"
        if (
            abs(block[0, 1]) > _TENSOR_TOL * scale
            or abs(block[0, 0] - block[1, 1]) > _TENSOR_TOL * scale
        ):
            return f"{name} with different values across the face normal"
        across = 0.5 * (block[0, 0] + block[1, 1])
        along = n @ tensor @ n
        convert = complex if np.iscomplexobj(tensor) else float
        out.append((convert(across), convert(along)))
    return tuple(out)


def _passivity_normal(split: tuple[tuple[Any, Any], ...]) -> str:
    r"""`_passivity` of a transverse-isotropic medium's concrete values, or ``""``.

    The wave numbers squared that matter are those of the two light cones,
    :math:`\varepsilon_t\mu_n` (TE) and :math:`\varepsilon_n\mu_t` (TM), and
    :math:`\varepsilon_t\mu_t`; each is tested as an isotropic medium would be.
    """
    (eps_t, eps_n), (mu_t, mu_n), (tan_t, tan_n), (sigma_t, sigma_n) = split
    along = {}
    for key, eps, tan, sigma in (
        ("t", eps_t, tan_t, sigma_t),
        ("n", eps_n, tan_n, sigma_n),
    ):
        along[key] = _medium_values(eps, 1.0, tan, sigma, None, 1e12)[0]
    for e, m in (("t", mu_t), ("t", mu_n), ("n", mu_t)):
        what = _passivity(along[e], np.full(1, m))
        if what:
            return what
    return ""


def _concrete(value: Any, default: float) -> Any:
    """A leaf's number, ``default`` for ``None``."""
    return default if value is None else np.asarray(value).item()


def _medium_values(  # noqa: PLR0917
    eps_r: Any,
    mu_r: Any,
    tan_delta: Any,
    conductivity: Any,
    law: PermittivityLaw | None,
    frequency: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """`FloquetFace.values` from the medium's leaves."""
    f = np.atleast_1d(np.asarray(frequency, float))
    eps = np.asarray(law(f)) if law is not None else np.full(f.shape, eps_r)
    if (
        law is not None
        or np.iscomplexobj(eps)
        or float(tan_delta)
        or float(conductivity)
    ):
        eps = eps * (1 - 1j * float(tan_delta))
        eps = eps - 1j * float(conductivity) / (const.epsilon_0 * 2 * np.pi * f)
    mu = np.full(f.shape, mu_r)
    if np.iscomplexobj(eps) and not np.any(eps.imag):
        eps = eps.real
    if np.iscomplexobj(mu) and not np.any(mu.imag):
        mu = mu.real
    return eps, mu


def zero_loss_refusal(prop: str, region: str, surface: str) -> str:
    """Why a loss or complex leaf of a half-space has no derivative at zero loss."""
    return (
        f"the {prop} of region {region!r}, the half-space behind Floquet surface "
        f"{surface!r}, has no derivative where the medium does not lose at every "
        "frequency: at zero loss the medium sits on the edge of the passive set, "
        "where the orders' rows grow as the square root of the loss and a "
        "propagating order's gamma jumps across the branch cut of its root, so "
        "the derivative is not defined. Give the medium a loss (tan_delta or "
        "conductivity above 0) at every frequency, or wrap the input in "
        "jax.lax.stop_gradient"
    )


#: The leaves of a half-space medium, in the order `_lossy_set_guard` takes them.
_GUARDED_LEAVES = ("eps_r", "mu_r", "tan_delta", "conductivity")


def _lossy_set_guard(region: str, surface: str, frequency: np.ndarray) -> Any:
    r"""``(eps_r, mu_r, tan_delta, conductivity) -> (eps, mu)``, refused at zero loss.

    :math:`\varepsilon=\varepsilon_r(1-i\tan\delta)-i\sigma/(\varepsilon_0\omega)`
    and :math:`\mu=\mu_r`, ``(n_f,)`` complex each, as a ``jax.custom_vjp``
    whose backward is JAX's own derivative of that formula. Where the
    cotangent is not zero and the perturbed leaves include a loss leaf or a
    complex :math:`\varepsilon_r` or :math:`\mu_r`, the backward also checks
    on the host that :math:`\mathrm{Im}(\varepsilon\mu)<0` at every frequency
    and raises `gfem.NonDifferentiableError` otherwise.

    At zero loss :math:`\gamma^2=\kappa^2-k_0^2\varepsilon\mu` of a
    propagating order is on the cut of the principal root: the lossy side
    gives :math:`\gamma\to i\beta`, the gain side :math:`-i\beta`, so its
    derivative along the loss is one-sided at best. The order rows also take
    a zero imaginary part of :math:`\gamma^2` as :math:`+0`, which drops the
    loss's tangent there, so without this check the derivative would be a
    silent zero.

    Args:
        region: The region behind the face (named in the refusal).
        surface: The Floquet surface (named in the refusal).
        frequency: ``(n_f,)`` Hz, concrete.
    """
    shape = frequency.shape
    omega_eps0 = const.epsilon_0 * 2 * np.pi * jnp.asarray(frequency)

    def values(eps_r: Any, mu_r: Any, tan_delta: Any, conductivity: Any) -> Any:
        eps = jnp.asarray(eps_r, complex) * (1 - 1j * tan_delta)
        eps = eps - 1j * conductivity / omega_eps0
        mu = jnp.asarray(mu_r, complex)
        return jnp.broadcast_to(eps, shape), jnp.broadcast_to(mu, shape)

    state: dict[str, tuple[str, ...]] = {}

    @jax.custom_vjp
    def guarded(eps_r: Any, mu_r: Any, tan_delta: Any, conductivity: Any) -> Any:
        return values(eps_r, mu_r, tan_delta, conductivity)

    def fwd(*leaves: Any) -> tuple[Any, Any]:
        primals = tuple(x.value for x in leaves)
        # a loss leaf, or a complex leaf moved along i, leaves the medium's
        # passive set at zero loss
        state["strict"] = tuple(
            name
            for name, x in zip(_GUARDED_LEAVES, leaves, strict=True)
            if x.perturbed
            and (name in ("tan_delta", "conductivity") or jnp.iscomplexobj(x.value))
        )
        return values(*primals), primals

    def bwd(primals: Any, cotangents: Any) -> tuple[Any, ...]:
        if all(isinstance(ct, SymbolicZero) for ct in cotangents):
            return tuple(jnp.zeros_like(x) for x in primals)
        live = tuple(
            jnp.zeros(shape, complex) if isinstance(ct, SymbolicZero) else ct
            for ct in cotangents
        )
        _, pullback = jax.vjp(values, *primals)
        grads = pullback(live)
        if not state["strict"]:
            return grads
        prop = state["strict"][0]

        def check(eps: np.ndarray, mu: np.ndarray) -> np.float64:
            if not np.all((np.asarray(eps) * np.asarray(mu)).imag < 0):
                raise NonDifferentiableError(zero_loss_refusal(prop, region, surface))
            return np.float64(0.0)

        zero = host_zero(lambda m: check(*m), values(*primals))
        return tuple(g + zero.astype(g.dtype) for g in grads)

    guarded.defvjp(fwd, bwd, symbolic_zeros=True)
    return guarded


def _passivity(eps: np.ndarray, mu: np.ndarray) -> str:
    r"""What makes the values ``eps``, ``mu`` unfit for a half-space medium, or ``""``.

    A value with no imaginary part must be positive. A lossy one is fit when
    :math:`\mathrm{Im}\,k^2<0` (:math:`k^2\propto\varepsilon\mu`; a metal has
    :math:`\mathrm{Re}\,\varepsilon<0`) and neither part is gain.
    """
    if np.any(eps.imag > 0) or np.any(mu.imag > 0):
        return "gain (a positive imaginary part of eps_r or mu_r)"
    plain = (eps.imag == 0) & (mu.imag == 0)
    for name, v in (("eps_r", eps), ("mu_r", mu)):
        if np.any(plain & (v.real <= 0)):
            return f"a non-positive {name}"
    k2 = (eps * mu)[~plain]
    if np.any(k2.imag > 0):
        return "a wave number squared with a positive imaginary part"
    if np.any((k2.imag == 0) & (k2.real <= 0)):
        return "a lossless wave number squared that is not positive"
    return ""


def check_passive(face: FloquetFace, frequency: Any, lead: str) -> None:
    """Raise unless the medium behind ``face`` is fit at every ``frequency``.

    Raises:
        NotImplementedError: Gain, or a wave number squared that is neither
            positive nor with a negative imaginary part, at a frequency
            (a permittivity law's values depend on it).
    """
    eps, mu = face.values(frequency)
    what = _passivity(eps, mu)
    if not what and face.anisotropic:
        # the light cones of the two polarizations: eps_t mu_n and eps_n mu_t
        eps_n, mu_n = face.normal_values(frequency)
        what = _passivity(eps, mu_n) or _passivity(eps_n, mu) or _passivity(eps_n, mu_n)
    if what:
        raise NotImplementedError(_unfit(lead, face.region, what))
    if face.stack is not None:
        eps, mu = face.stack.values(frequency)
        for j in range(eps.shape[1]):
            what = _passivity(eps[:, j], mu[:, j])
            if what:
                raise NotImplementedError(
                    f"{lead}: layer {j + 1} beyond the face has {what}. A layer of a "
                    "stack beyond a Floquet face must be passive: lossless or "
                    "absorbing, its wave number squared positive or with a negative "
                    "imaginary part."
                )


def check_plain(
    face: FloquetFace, who: str, needs: str, remedy: str, *, layered_ok: bool = False
) -> None:
    """Refuse a medium that may absorb or follow a law, for a caller that needs none.

    For a caller that compares or prints the medium as one real constant
    pair, or that holds it fixed across a parameter: it reads the structure of
    the face only (`FloquetFace.may_absorb`), never a value, so that it
    refuses before a traced value could fail it.

    Args:
        face: The face.
        who: The caller's name, which opens the message.
        needs: What the caller needs of the medium, completing "but ...".
        remedy: What the user does instead.
        layered_ok: Whether the caller reads a lossless layered exterior (a
            stack of layers beyond the face) through the face's scalars.

    Raises:
        NotImplementedError: The medium behind the face may absorb or follows a
            permittivity law, or layers lie beyond the face and the caller does
            not read them (or they may absorb).
    """
    if face.stack is not None and (not layered_ok or face.stack.may_absorb):
        what = "may absorb" if layered_ok else "are not read"
        raise NotImplementedError(
            f"{who}: the layers beyond surface {face.surface!r} (the background "
            f"stack) {what}, but {needs}. {remedy}"
        )
    check_isotropic(face, who, needs, remedy)
    if face.may_absorb:
        raise NotImplementedError(
            f"{who}: the half-space medium behind surface {face.surface!r} (region "
            f"{face.region!r}) may absorb or follows a permittivity law, but "
            f"{needs}. {remedy}"
        )


def check_isotropic(face: FloquetFace, who: str, needs: str, remedy: str) -> None:
    r"""Refuse a transverse-isotropic half-space medium.

    A caller that gives one incidence angle to both polarizations, or that
    compares the medium as one constant pair, reads the structure of the face
    only, as `check_plain` does.

    Args:
        face: The face.
        who: The caller's name, which opens the message.
        needs: What the caller needs of the medium, completing "but ...".
        remedy: What the user does instead.

    Raises:
        NotImplementedError: The medium behind the face is transverse-isotropic
            (`FloquetFace.anisotropic`).
    """
    if face.anisotropic:
        raise NotImplementedError(
            f"{who}: the half-space medium behind surface {face.surface!r} (region "
            f"{face.region!r}) is transverse-isotropic, so the two polarizations "
            f"have different wave numbers, but {needs}. {remedy}"
        )


def _unfit(lead: str, region: str, what: str) -> str:
    """The message of a medium that a Floquet port cannot sit behind."""
    return (
        f"{lead}: region {region!r} behind it has {what}. In this version of gfem "
        "a Floquet port needs a passive material behind its face, isotropic or "
        "transverse-isotropic about the face normal: "
        "lossless or absorbing, constant or dispersive, its wave number squared "
        "positive or with a negative imaginary part. Put a layer of such a "
        "material between the face and that medium."
    )


def _medium_value(
    material: Material | MaterialField, name: str, default: float = 1.0
) -> Any:
    """A leaf of a supported half-space medium: a number, or a 0-d tracer.

    ``default`` stands for a field's property that is ``None``. A permittivity
    law's ``eps_r`` is its high-frequency value (the law gives the rest).
    """
    value = getattr(material, name)
    if value is None:
        return default
    if isinstance(value, PermittivityLaw):
        return float(value.eps_inf)
    if is_traced(value):
        complex_ = jnp.iscomplexobj(value)
        return jnp.asarray(value, jnp.complex128 if complex_ else jnp.float64)
    return np.asarray(value).item()


def exterior_values(face: FloquetFace, frequency: Any) -> bytes:
    """Every value the DtN of ``face`` reads, as bytes: a key of its orders.

    The medium's permittivity and permeability at each frequency (loss and
    law included), as complex numbers, those along the normal of a
    transverse-isotropic medium, then those of each layer beyond the
    face and the lengths of the layers. Two exteriors with the same bytes give
    the same orders, impedances and Robin weight.
    """
    eps, mu = face.values(frequency)
    key = np.stack([eps, mu]).astype(complex).tobytes()
    if face.anisotropic:
        eps_n, mu_n = face.normal_values(frequency)
        key += np.stack([eps_n, mu_n]).astype(complex).tobytes()
    if face.stack is None:
        return key
    eps_l, mu_l = face.stack.values(frequency)
    return key + np.stack([eps_l, mu_l]).tobytes() + face.stack.key()


def check_medium_fixed(face: FloquetFace, who: str, because: str) -> None:
    """Raise if the medium behind ``face`` is traced by JAX.

    For the helpers that return structure of the model (labels, orders, a
    signature) or compare the medium's values: they read it as a number.

    Args:
        face: The face.
        who: The helper's name, which opens the message.
        because: What the helper does with the medium, completing "but ...".

    Raises:
        NonDifferentiableError: eps_r or mu_r of the region behind the face is
            traced by JAX.
    """
    if is_traced((face.eps_r, face.mu_r)):
        raise NonDifferentiableError(
            f"{who}: the medium behind surface {face.surface!r} (region "
            f"{face.region!r}) is traced by JAX, but {because}. Call it outside "
            "the transformed function, with the medium as a fixed number; a "
            "solve of the traced model differentiates with respect to it."
        )


def half_space_leaves(material: Material | MaterialField) -> tuple[Any, ...]:
    """The electromagnetic values a half-space medium's orders read, as held.

    eps_r, mu_r, the loss tangent and the conductivity (a `Material`'s are
    floats; a field's may be tracers, or ``None``), and the numbers of a
    permittivity law in place of its ``eps_r``.
    """
    held = (getattr(material, n) for n in ("eps_r", "mu_r", *_LOSS))
    return tuple(
        leaf
        for value in held
        for leaf in (
            jax.tree_util.tree_leaves(value)
            if isinstance(value, PermittivityLaw)
            else [value]
        )
    )


def _distance(
    model: Model, region: str, origin: np.ndarray, normal: np.ndarray, surface: str
) -> float:
    """d, m: see `FloquetFace.distance`; ``surface`` is the face itself.

    The face is not a scatterer even before it has a port: a model that only
    declares its pairs (`floquet_ports`) leaves it as an unnamed face.
    """
    mesh = model.mesh
    x = mesh.imported_nodes
    active = model._domain.active  # noqa: SLF001
    tag = mesh.region(region).tag
    other = active & (mesh.tetrahedron_tags != tag)
    nodes = [mesh.tetrahedra[other].ravel()]
    skip = {s for b in model.boundaries if isinstance(b, Periodic) for s in b.surfaces}
    skip |= {p.surface for p in floquet_ports_in(model.ports)} | {surface}
    named = [
        s
        for item in (*model.boundaries, *model.ports)
        if physics_of(item) == "em"
        for s in surfaces_of(item)
        if s not in skip
    ]
    for s in dict.fromkeys([*named, *model.default_pmc]):
        if s in skip:
            continue
        nodes.append(mesh.triangles[mesh.triangle_tags == mesh.region(s).tag].ravel())
    scatter = np.unique(np.concatenate(nodes))
    if not scatter.size:
        return math.inf
    return float(np.abs((x[scatter] - origin) @ normal).min())


def _source_distance(
    sources: Sequence[Any], origin: np.ndarray, normal: np.ndarray
) -> float:
    """The smallest distance, m, along ``normal`` from the face to a source's points.

    A point dipole is one point, a line current its two ends and a surface
    current its four corners: the distance along a normal of an affine curve or
    patch is extremal at a vertex. A source scatters into evanescent orders as a
    structure does, whatever the medium around it.
    """
    points = []
    for s in sources:
        if hasattr(s, "position"):
            points.append(s.position)
        elif hasattr(s, "start"):
            points += [s.start, s.end]
        elif hasattr(s, "corner"):
            a, b = s.sides
            c = host_values(s.corner, _SOURCE_POINT)
            points += [c, c + np.asarray(a, float), c + np.asarray(b, float)]
            points.append(c + np.asarray(a, float) + np.asarray(b, float))
    if not points:
        return math.inf
    x = np.array([host_values(p, _SOURCE_POINT) for p in points], float)
    return float(np.abs((x - origin) @ normal).min())


_SOURCE_POINT = "a source's position must have a value (not be staged by jax.jit)"
_SOLVER_LOG = logging.getLogger("gfem.solver")


# --- the order table -------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class SurfaceOrders:
    r"""The order table of one Floquet surface over a sweep.

    Attributes:
        face: The surface's geometry and medium.
        ports: Its Floquet ports, in model order.
        truncation: The modelled orders and what the cap cut.
        rows: The plane-wave rows of `orders`.
        modelled: ``(n_o,)`` whether each of `orders` is modelled.
        lam: ``(n_f, n_o, 2)`` λ per polarization (`POLARIZATIONS`), 1/m.
        infinite: ``(n_f, n_o, 2)`` where λ is infinite (TM at gamma = 0).
        impedance: ``(n_f, n_o, 2)`` Z_o, ohm: complex, :math:`1/Y_o`; NaN
            where the row does not read (:math:`\mathrm{Re}\,Y_o=0`).
        exterior: Every scalar of the face's medium per (frequency, order,
            polarization): `gfem._floquet_exterior.ExteriorScalars`, in m.
            `lam`, `infinite` and `impedance` are views of it.
        exterior_inputs: ``(kappa, k0, eps_t, eps_n, mu_t, mu_n, area)``, the
            real inputs `exterior` was computed from (`exterior_scalars`), which
            a derivative differentiates along.
        layers: ``((eps, mu), thickness)`` of the layers beyond the face
            (`exterior_scalars`'s ``layers`` and ``thickness``), or ``None``.
        kept: ``(n_o, 2)`` the (order, polarization) entries of the ports that
            keep their order as a pseudo-wave (`FloquetPort.allow_evanescent`),
            or ``None`` without one. Static: `exterior_scalars` reads it.
    """

    face: FloquetFace
    ports: tuple[FloquetPort, ...]
    truncation: Truncation
    rows: OrderRows
    modelled: np.ndarray
    lam: np.ndarray
    infinite: np.ndarray
    impedance: np.ndarray
    exterior: ExteriorScalars
    exterior_inputs: tuple[Any, ...]
    layers: tuple[Any, ...] | None = None
    kept: np.ndarray | None = None

    @property
    def lossy(self) -> bool:
        r"""Whether the half-space medium has :math:`\mathrm{Im}\,k^2<0` somewhere.

        In either polarization: `loss_products` of its principal values (the
        layers and the half-space medium behind them are isotropic).
        """
        if self.layers is not None:
            eps, mu = (v[:, -1] for v in self.layers[0])
            return bool(np.any((eps * mu).imag < 0))
        return bool(np.any(loss_products(*self.principal_values).imag < 0))

    @property
    def principal_values(self) -> tuple[np.ndarray, ...]:
        r"""``(eps_t, eps_n, mu_t, mu_n)`` of the face's medium, ``(n_f,)`` each.

        The values `exterior` was computed from (`exterior_inputs`); equal
        pairs for an isotropic medium.
        """
        return tuple(np.asarray(v) for v in self.exterior_inputs[2:6])

    @property
    def orders(self) -> tuple[Order, ...]:
        """The modelled and the declared orders, sorted (`sort_orders`)."""
        return self.rows.orders


def order_table(
    model: Model,
    frequency: Any,
    wave_vector: Any,
    options: SolverOptions,
    sources: Sequence[Any] = (),
) -> dict[str, SurfaceOrders]:
    """The order table of every Floquet surface of ``model``, by surface.

    A pure function of its arguments: the parent and every frequency
    worker compute the same rows.

    Args:
        model: The model.
        frequency: The sweep's frequencies, Hz.
        wave_vector: ``None``, one 3-vector or one per frequency, rad/m.
        options: Read for ``order`` and ``floquet_order_tolerance``.
        sources: The problem's sources (`floquet_face`).
    """
    f = np.atleast_1d(np.asarray(frequency, float))
    out: dict[str, SurfaceOrders] = {}
    for surface, ports in floquet_surfaces(model.ports).items():
        lead = surface_lead(surface, ports)
        face = floquet_face(model, surface, lead, sources=sources)
        if face.may_absorb or face.stack is not None:
            check_passive(face, f, lead)
        truncation = modelled_orders(
            face,
            f,
            wave_vector,
            tolerance=options.floquet_order_tolerance,
            cap=face.cap(options.order),
        )
        truncation = _with_kept_orders(
            face, ports, truncation, f, wave_vector, options.order
        )
        orders = sort_orders([*truncation.orders, *(p.order for p in ports)])
        rows = face.rows(orders, f, wave_vector)
        frame = face.frame
        kappa = np.hypot(rows.wave_vector @ frame[0], rows.wave_vector @ frame[1])
        eps, mu = face.values(f)
        eps_n, mu_n = face.normal_values(f)
        inputs = (kappa, 2 * np.pi * f / C0, eps, eps_n, mu, mu_n, face.area)
        layers = None
        if face.stack is not None:
            face.stack.require_lengths()
            layers = (face.stack.values(f), np.asarray(face.stack.thickness))
        kept_mask = kept_order_mask(orders, ports)
        exterior = exterior_scalars(
            np,
            *inputs[:-1],
            area=face.area,
            layers=None if layers is None else layers[0],
            thickness=None if layers is None else layers[1],
            kept=kept_mask,
        )
        modelled = set(truncation.orders)
        out[surface] = SurfaceOrders(
            face=face,
            ports=ports,
            truncation=truncation,
            rows=rows,
            modelled=np.array([o in modelled for o in orders]),
            lam=exterior.lam_in,
            infinite=exterior.infinite,
            impedance=exterior.z_ref,
            exterior=exterior,
            exterior_inputs=inputs,
            layers=layers,
            kept=kept_mask,
        )
    return out


def kept_order_mask(
    orders: Sequence[tuple[int, int]], ports: Sequence[FloquetPort]
) -> np.ndarray | None:
    """``(len(orders), 2)`` bool of the kept (order, polarization) ports, or ``None``.

    ``None`` when no port keeps its order (``allow_evanescent``); the columns
    follow `POLARIZATIONS`.
    """
    if not any(p.allow_evanescent for p in ports):
        return None
    mask = np.zeros((len(orders), 2), bool)
    for p in ports:
        if p.allow_evanescent:
            mask[list(orders).index(p.order), POLARIZATIONS.index(p.polarization)] = (
                True
            )
    return mask


def _with_kept_orders(  # noqa: PLR0917
    face: FloquetFace,
    ports: Sequence[FloquetPort],
    truncation: Truncation,
    frequency: np.ndarray,
    wave_vector: Any,
    order: int,
) -> Truncation:
    r"""``truncation`` extended by the orders of the ports that keep theirs.

    A kept port's incident pseudo-wave must meet the order's exact
    Dirichlet-to-Neumann value, so its order is modelled whatever the rule
    kept. ``order`` is the element order the cap was computed at.

    Raises:
        NotImplementedError: A kept port on a face with layers beyond it.
        ValueError: A kept order lies past the order cap, or the cap cut an
            order that propagates (a kept face reads a wave the cut leaves
            out of S); both name the face edge that resolves them.
    """
    kept = [p for p in ports if p.allow_evanescent]
    if not kept:
        return truncation
    surface = face.surface
    if face.stack is not None:
        raise NotImplementedError(
            f"FloquetPort {kept[0].name!r} on surface {surface!r} keeps its order "
            "(allow_evanescent), but layers lie between the face and the "
            "half-space behind it: a pseudo-wave is defined for a face in front "
            "of one uniform medium. Declare it without allow_evanescent, or "
            "put the face in the uniform medium."
        )
    past = sorted({p.order for p in kept if _past_cap(p.order, truncation.cap)})
    propagating: list[Order] = []
    if truncation.cut:
        rows = face.rows(truncation.cut, frequency, wave_vector)
        reach = rows.propagating.any(axis=(0, 2))
        propagating = [o for o, hit in zip(truncation.cut, reach, strict=True) if hit]
    if past or propagating:
        wide = dataclasses.replace(
            truncation,
            orders=sort_orders({*truncation.orders, *past}),
            cut=sort_orders({*truncation.cut, *propagating}),
        )
        edge = _resolving_edge(face, wide, order)
        refine = (
            f"refine the mesh of {surface!r} to triangles no longer than {edge:.3g} m"
        )
        shown = ", ".join(str(o) for o in (past or propagating)[:4])
        if past:
            raise ValueError(
                f"FloquetPort on surface {surface!r} keeps order(s) {shown} "
                f"(allow_evanescent), past the order cap |m| <= {truncation.cap[0]}, "
                f"|n| <= {truncation.cap[1]} that the face mesh resolves: its "
                f"pseudo-wave would be read on an unresolved projection. "
                f"R{refine[1:]}, or declare only the orders within the cap."
            )
        raise ValueError(
            f"Surface {surface!r} carries a port that keeps its order "
            f"(allow_evanescent), and its order cap |m| <= {truncation.cap[0]}, "
            f"|n| <= {truncation.cap[1]} cuts the propagating order(s) {shown}, "
            f"whose power the kept ports would not account for. "
            f"R{refine[1:]}."
        )
    extra = {p.order for p in kept} - set(truncation.orders)
    return dataclasses.replace(
        truncation, orders=sort_orders({*truncation.orders, *extra})
    )


def _past_cap(order: Order, cap: tuple[int, int]) -> bool:
    """Whether ``order`` lies outside the cap box."""
    return abs(order[0]) > cap[0] or abs(order[1]) > cap[1]


def _resolving_edge(face: FloquetFace, truncation: Truncation, order: int) -> float:
    r"""The longest face edge whose order cap reaches every order the rule keeps.

    The cap :math:`\lfloor p\pi/(|b_i|h)\rfloor` reaches :math:`M_i`, the largest
    :math:`|m_i|` the rule keeps, where :math:`h\le p\pi/(|b_i|M_i)`: the
    smallest bound over the two directions, rounded down to three digits so the
    printed value still reaches.
    """
    kept = (*truncation.orders, *truncation.cut)
    bound = min(
        order * math.pi / (float(np.linalg.norm(b)) * m)
        for b, m in zip(
            face.reciprocal, (max(abs(o[i]) for o in kept) for i in (0, 1)), strict=True
        )
        if m
    )
    unit = 10.0 ** (math.floor(math.log10(bound)) - 2)
    return math.floor(bound * (1 - 1e-12) / unit) * unit


def warn_order_cap(
    table: dict[str, SurfaceOrders], tolerance: float, order: int
) -> None:
    r"""Warn `FloquetOrderCapWarning` for each surface whose cap cut the rule.

    The remedy names the face edge that resolves the cut orders
    (`_resolving_edge`) and the distance where the round trip
    :math:`w\,e^{-2\alpha d}` of the orders past the cap is a tenth of
    ``tolerance``: the distance where it equals ``tolerance`` silences the
    warning but leaves the dropped orders at the tolerance, and is a move of
    a fraction of a percent when the cut is marginal. A face at the structure
    (:math:`d=0`) keeps every order, which no mesh resolves, so it is told to
    move only. ``order`` is the element order the cap was computed at.

    Called by the parent only (a worker's warnings never reach the user).
    """
    for surface, surface_orders in table.items():
        t, face = surface_orders.truncation, surface_orders.face
        distance = face.distance
        if not t.cut:
            continue
        shown = ", ".join(str(o) for o in t.cut[:4]) + (
            ", ..." if len(t.cut) > 4 else ""
        )
        move = None
        if t.alpha_cap > 0:
            reach = math.log(10 * t.weight / tolerance) / (2 * t.alpha_cap)
            move = (
                f"{surface!r} out to {reach:.3g} m from the nearest structure, "
                "where the round trip of the orders past the cap is a tenth of "
                "the tolerance."
            )
        if move is not None and distance <= 0:
            remedy = f"Move {move} At the structure every order matters."
        else:
            edge = _resolving_edge(face, t, order)
            refine = (
                f"refine the mesh of {surface!r} to triangles no longer than "
                f"{edge:.3g} m"
            )
            remedy = (
                f"R{refine[1:]}, or move {move}"
                if move is not None
                else f"An order past the cap propagates: {refine}."
            )
        warnings.warn(
            FloquetOrderCapWarning(
                f"Floquet surface {surface!r}: its face mesh resolves diffraction "
                f"orders up to |m| <= {t.cap[0]}, |n| <= {t.cap[1]} (the order cap), "
                f"but orders beyond it ({shown}) are not negligible "
                f"{distance:.3g} m from the nearest structure (their round "
                f"trip decays by less than floquet_order_tolerance={tolerance:g}). "
                + remedy
            ),
            stacklevel=3,
        )


def log_modelled_orders(table: dict[str, SurfaceOrders], tolerance: float) -> None:
    r"""One INFO record per Floquet surface: how many orders it models, at what cost.

    Each (order, polarization) is one rank-one correction and one solve column
    per frequency, so :math:`2n` columns for the ``n`` orders of the table. The
    record gives the face's distance :math:`d` from the nearest structure and
    ``tolerance``, the two inputs of the truncation rule
    :math:`e^{-2|\gamma|d} > \mathrm{tol}`. Silent unless ``gfem.solver`` is
    enabled for INFO; called by the parent only, before assembly.
    """
    if not _SOLVER_LOG.isEnabledFor(logging.INFO):
        return
    for surface, surface_orders in table.items():
        n = len(surface_orders.orders)
        _SOLVER_LOG.info(
            "Floquet surface %r: %d diffraction orders modelled (%d rank-one "
            "corrections, one solve column each per frequency), %.3g m from the "
            "nearest structure at floquet_order_tolerance=%g",
            surface,
            n,
            2 * n,
            surface_orders.face.distance,
            tolerance,
        )


def _frequencies(frequency: np.ndarray, where: np.ndarray) -> str:
    """The grid frequencies where ``where`` holds, for a message.

    The band when it holds at every frequency of a grid of several; else
    the first four, then "...".
    """
    f = frequency[where]
    if len(f) == len(frequency) and len(f) > 1:
        return hertz_band(float(f.min()), float(f.max()))
    shown = ", ".join(hertz(float(x)) for x in f[:4])
    return shown + (", ..." if len(f) > 4 else "")


def warn_unrequested(table: dict[str, SurfaceOrders]) -> None:
    """Warn `UnrequestedOrderWarning` for each surface with unread propagating orders.

    An (order, polarization) that propagates at some frequency and has no
    Floquet port on its surface: the surface absorbs it, so its power is
    missing from S. An order declared in one polarization warns for the other.
    Called by the parent only.
    """
    for surface, surface_orders in table.items():
        declared = {(p.order, p.polarization) for p in surface_orders.ports}
        # per order: a polarization that is evanescent still warns when the
        # other propagates (the ports of an order are read in both)
        propagating = surface_orders.rows.propagating.any(-1)
        missing: list[tuple[tuple[int, int], tuple[str, ...]]] = []
        for k, o in enumerate(surface_orders.orders):
            if not propagating[:, k].any():
                continue
            pols = tuple(q for q in ("TE", "TM") if (o, q) not in declared)
            if pols:
                missing.append((o, pols))
        if not missing:
            continue
        columns = [surface_orders.orders.index(o) for o, _ in missing]
        where = propagating[:, columns].any(axis=1)
        freqs = _frequencies(surface_orders.rows.frequency, where)
        shown = ", ".join(
            f"({m}, {n}) {' and '.join(pols)}" for (m, n), pols in missing
        )
        warnings.warn(
            UnrequestedOrderWarning(
                f"Propagating order(s) {shown} on {surface!r} at {freqs} carry "
                "power that S does not report (they are absorbed, not reflected); "
                "add gfem.FloquetPort(..., order=..., polarization=...) to read "
                "them, or filter UnrequestedOrderWarning."
            ),
            stacklevel=3,
        )


# --- the oblique-absorber warning ---------------------------------------------------

#: The amplitude reflection (1 - cos θ)/(1 + cos θ) of a first-order absorbing
#: face from which `warn_oblique_absorbers` warns.
OBLIQUE_REFLECTION = 0.01


def warn_oblique_absorbers(
    model: Model, frequency: Any, wave_vector: Any, *, stacklevel: int
) -> None:
    """Warn `ObliqueAbsorberWarning` once per `Absorbing` face of a periodic model.

    Each face takes the propagating plane waves that meet it:
    every propagating diffraction order of its two in-plane pairs when its
    rim lies on them, else the wave vector's component in its plane, in the
    real index of each material behind it. It warns when one of them has
    an amplitude reflection (1 - cos θ)/(1 + cos θ) >= `OBLIQUE_REFLECTION`
    at some frequency, naming the worst. A face that is not planar has no
    one angle and is skipped, as are material values traced by JAX.
    Called by the parent only (a worker's warnings never reach the user).

    Args:
        model: The model.
        frequency: The sweep's frequencies, Hz.
        wave_vector: ``None``, one 3-vector or one per frequency, rad/m.
        stacklevel: Passed on to `warnings.warn`, counted from the caller.
    """
    pairs = list(model._periodic)  # noqa: SLF001
    if not pairs:
        return
    f = np.atleast_1d(np.asarray(frequency, float))
    kt = _wave_vectors(wave_vector, len(f))
    surfaces = [b.surface for b in model.boundaries if isinstance(b, Absorbing)]
    for surface in dict.fromkeys(surfaces):
        worst = _worst_incidence(model, surface, pairs, f, kt)
        if worst is None:
            continue
        theta, order, fw = worst
        r = (1 - math.cos(theta)) / (1 + math.cos(theta))
        if r < OBLIQUE_REFLECTION:
            continue
        warnings.warn(
            ObliqueAbsorberWarning(
                f"Absorbing {surface!r} meets a plane wave at "
                f"{math.degrees(theta):.1f}° (order {order} at {hertz(fw)}), and "
                f"its first-order condition reflects about {r:.1%} of the "
                "amplitude of such a wave; a gfem.FloquetPort on "
                f"{surface!r} absorbs every order at any angle, also over a lossy "
                "or layered half-space medium, and so does a perfectly matched "
                "layer (gfem.PML) meshed beyond it."
            ),
            stacklevel=stacklevel + 1,
        )


def _worst_incidence(
    model: Model,
    surface: str,
    pairs: list[Pairing],
    f: np.ndarray,
    kt: np.ndarray,
) -> tuple[float, Order, float] | None:
    """The largest angle of a propagating wave on a face: (θ, order, frequency).

    Ties go to the first frequency, then the first order (`sort_orders`).
    ``None`` when the face is not planar or no wave propagates.
    """
    mesh = model.mesh
    x = mesh.imported_nodes
    sel = np.flatnonzero(mesh.triangle_tags == mesh.region(surface).tag)
    tris = mesh.triangles[sel]
    used = np.unique(tris)
    centred = x[used] - x[used].mean(axis=0)
    *_, vt = np.linalg.svd(centred, full_matrices=False)
    normal = vt[2]
    if np.abs(centred @ normal).max() > PLANE_RTOL * float(
        np.ptp(x[used], axis=0).max()
    ):
        return None
    lattice = _in_plane_pairs(model, surface, tris, pairs, normal)
    indices = _indices(model, surface, f)
    best: tuple[float, Order, float] | None = None
    for i, fi in enumerate(f):
        for n in indices[i]:
            k = float(wavenumber(fi, 1.0, 1.0)) * n
            if lattice is None:
                kappa = kt[i] - (kt[i] @ normal) * normal
                s = float(np.linalg.norm(kappa)) / k
                found = [((0, 0), math.asin(s))] if s < 1 else []
            else:
                found = _propagating(lattice, k, kt[i])
            for order, theta in found:
                if best is None or theta > best[0]:
                    best = (theta, order, float(fi))
    return best


def _in_plane_pairs(
    model: Model,
    surface: str,
    tris: np.ndarray,
    pairs: list[Pairing],
    normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """(a1, a2) when the face's rim lies on two pairs in its plane, else ``None``."""
    pair_of = {s: k for k, p in enumerate(pairs) for s in (p.first, p.second)}
    met: set[int] = set()
    for others in _rim_surfaces(model, surface, tris).values():
        found = {pair_of[s] for s in others if s in pair_of}
        if not found:
            return None
        met |= found
    a = [np.asarray(pairs[k].translation, float) for k in sorted(met)]
    if len(a) != 2 or any(
        abs(float(t @ normal)) > IN_PLANE_SINE * float(np.linalg.norm(t)) for t in a
    ):
        return None
    return a[0], a[1]


def _propagating(
    lattice: tuple[np.ndarray, np.ndarray], k: float, kt: np.ndarray
) -> list[tuple[Order, float]]:
    """The propagating orders of a lattice at wavenumber k and their angles θ."""
    a = np.stack(lattice)
    centre = a @ kt / (2 * np.pi)
    reach = k * np.linalg.norm(a, axis=1) / (2 * np.pi)
    grid = [
        (m, n)
        for m in range(
            math.floor(-reach[0] - centre[0]), math.ceil(reach[0] - centre[0]) + 1
        )
        for n in range(
            math.floor(-reach[1] - centre[1]), math.ceil(reach[1] - centre[1]) + 1
        )
    ]
    grid = list(sort_orders(grid))
    rows = _rows(grid, np.ones(1), np.array([k]), kt[None], a1=a[0], a2=a[1])
    return [
        (o, float(t))
        for o, p, t in zip(
            grid, rows.propagating[0, :, 0], rows.theta[0, :, 0], strict=True
        )
        if p
    ]


def _indices(model: Model, surface: str, f: np.ndarray) -> list[np.ndarray]:
    """Per frequency, the distinct real indices of the elements behind a face.

    sqrt(Re[eps_r (1 - i tan_delta)] Re[mu_r]) per principal axis, a
    permittivity law at each frequency; materials traced by JAX, law
    blends and non-positive values are left out.
    """
    from gfem._checks import is_traced
    from gfem._engine import dispersion
    from gfem._engine.coefficients import refuse_mu_law
    from gfem._engine.terms import face_owner

    mesh = model.mesh
    owner = face_owner(model)[mesh.triangle_tags == mesh.region(surface).tag]
    behind = np.unique(owner[owner >= 0])
    volumes = mesh._region_names()  # noqa: SLF001
    columns = [np.zeros((len(f), 0))]
    for tag in np.unique(mesh.tetrahedron_tags[behind]).tolist():
        region = volumes[tag]
        material = model.materials.get(region)
        if material is None or is_traced(material):
            continue
        refuse_mu_law(material, "the Floquet order table", region)
        if isinstance(material, MaterialField):
            if material.blend_ends is not None:
                continue
            at = np.isin(mesh.elements(region), behind)
            eps, tan, mu = (
                default if value is None else np.asarray(value)[at]
                for value, default in (
                    (material.eps_r, 1.0),
                    (material.tan_delta, 0.0),
                    (material.mu_r, 1.0),
                )
            )
            n = _real_index(eps, tan, mu).ravel()
            columns.append(np.broadcast_to(n, (len(f), n.size)))
            continue
        eps = material.eps_r
        if isinstance(eps, PermittivityLaw):
            values = np.array(
                [
                    complex(eps.eps_inf)
                    + dispersion.susceptibility(eps, 2 * np.pi * fi)
                    for fi in f
                ]
            )[:, None]
        else:
            values = np.atleast_1d(np.asarray(eps))[None]
        tan = np.atleast_1d(np.asarray(material.tan_delta, float))
        mu = np.atleast_1d(np.asarray(material.mu_r, float))
        n = _real_index(values, tan, mu)
        columns.append(np.broadcast_to(n, (len(f), n.shape[-1])))
    rows = np.concatenate(columns, axis=1)
    return [np.unique(r[np.isfinite(r) & (r > 0)]) for r in rows]


def _real_index(eps: Any, tan_delta: Any, mu_r: Any) -> np.ndarray:
    """sqrt(Re[eps (1 - i tan_delta)] Re[mu]), NaN where the product is negative."""
    product = np.real(np.asarray(eps) * (1 - 1j * np.asarray(tan_delta)))
    product = product * np.real(np.asarray(mu_r))
    return np.sqrt(np.where(product > 0, product, np.nan))
