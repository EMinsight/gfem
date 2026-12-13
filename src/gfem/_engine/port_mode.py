"""The 2D port mode problem on NGSolve: mesh, spaces and the affine pencil.

Formulation (Lee, Sun and Cendes): a port mode is
``E = (E_t + n E_n) exp(-gamma s)``, ``s`` the distance along the inward
port normal ``n``. With ``e_t = gamma E_t`` and ``e_n = E_n`` in
first-kind Nédélec x H1 elements of the same order, it solves
``A x = lam B x`` with ``lam = gamma^2`` and

    A = [ (nu_nn curl e_t, curl v_t) - k0^2 (eps_tt e_t, v_t), 0 ; 0, 0 ]
    B = [ (nu_tt (e_t + grad e_n), v_t + grad v_n) - k0^2 (eps_nn e_n, v_n) ]

(``B`` holds the whole second row and column), where ``eps_tt`` and
``eps_nn`` include ``-i sigma_tt / (omega eps0)`` and ``-i sigma_nn /
(omega eps0)`` (the conductivity tensor split like the permittivity), and
an absorbing edge adds ``i k0 Y_tau (E_T, V_T)`` to the first diagonal
block and ``i k0 Y_n (E_T, V_T)`` to the second
(`gfem._engine.anisotropy.edge_admittance`). A `Conductor` or `Impedance`
edge adds its admittance to both, as the driven problem's face term
(`gfem._engine.terms`): ``i k0 eta0 / Z_s(omega)`` for a conductor, ``i k0
eta0 / R``, ``mu0 scale / L`` and ``-k0^2 C / (eps0 scale)`` for an
impedance. A region whose eps_r is a permittivity law holds eps_inf in
``eps_tt`` and ``eps_nn`` and adds its susceptibility as one more piece,
``-k0^2 chi(omega) ((e_t, v_t) + (e_n, v_n))`` on its triangles, and an
absorbing edge beside it ``i k0 sqrt(Re eps(omega) / Re mu)`` on both blocks.
A density blend with a permittivity-law end holds its eps_inf limit there and
adds one piece per susceptibility part, the part's coefficient per triangle
times ``-k0^2 X_p(omega)`` (`BlendPartScalar`).
Both matrices are affine: each is a sum of fixed matrices times
1, -k0^2, i k0, a conductor's own scalar or a law's, assembled once.
Coordinates are in the mesh file's unit, so ``k0`` is per local unit.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import netgen.meshing as ngm
import ngsolve as ngs
import numpy as np
import scipy.constants
import scipy.sparse as sp

from gfem._boundaries import Conductor
from gfem._engine import quadrature
from gfem._engine.dispersion import (
    _end_eps_inf,
    d_susceptibility,
    nu_shift,
    susceptibility,
    susceptibility_taylor,
)
from gfem._engine.runtime import serial_spaces
from gfem._engine.stretch import stretch_factors
from gfem._engine.taylor import Taylor
from gfem._engine.terms import _THICK, surface_impedance, surface_impedance_slope
from gfem._linalg.base import free_mask
from gfem._materials import PermittivityLaw
from gfem._port_section import PortSection

# Points this close to a midline of the phase-reference quadrant (relative to
# the port's diameter) count as inside it.
_QUADRANT_RTOL = 1e-10

Z0 = scipy.constants.mu_0 * scipy.constants.c  # vacuum wave impedance, ohm


class PencilScalar(Protocol):
    """A further scalar of the pencil: its value and real-axis Taylor series."""

    def __call__(self, k0: float) -> complex:
        """The value at wavenumber ``k0`` (per local unit)."""
        ...

    def taylor(self, k0: float) -> np.ndarray:
        r""":math:`\theta^{(n)}(k_0)/n!` for :math:`n \le 3` along real ``k0``."""
        ...


@dataclasses.dataclass(frozen=True)
class Pencil:
    """``A(k0) = sum theta_j(k0) A_j`` and ``B(k0)`` likewise, on free DOFs.

    Attributes:
        a: Matrices multiplying 1, -k0^2, i k0, then each of ``extra``.
        b: Likewise for ``B``.
        extra: The further scalars of k0 (one per conductor edge group, then
            one per law and one per law with absorbing edges, then one per
            part of each law blend), each with its
            real-axis Taylor series.
        slopes: The k0-derivative of each of ``extra``, analytic in a
            complex k0, or ``None`` for a scalar that is not analytic (an
            absorbing edge beside a law, which reads Re eps); empty when the
            problem gives none (a line port's).
    """

    a: tuple[sp.csr_matrix, ...]
    b: tuple[sp.csr_matrix, ...]
    extra: tuple[PencilScalar, ...] = ()
    slopes: tuple[Callable[[complex], complex] | None, ...] = ()

    def theta(self, k0: float) -> tuple[complex, ...]:
        """The scalar of each matrix at wavenumber ``k0`` (per local unit)."""
        return (1.0, -(k0**2), 1j * k0, *(f(k0) for f in self.extra))

    def d_theta(self, k0: complex) -> tuple[complex, ...]:
        """The k0-derivative of each scalar of `theta`, at a complex ``k0``.

        Raises:
            NotImplementedError: A scalar is not analytic in k0 (an absorbing
                edge beside a permittivity or permeability law), or has no
                slope.
        """
        if len(self.slopes) != len(self.extra):
            raise NotImplementedError(
                "This port mode problem gives no frequency slope of its "
                "material scalars, so it has no value at a complex frequency."
            )
        if any(f is None for f in self.slopes):
            raise NotImplementedError(
                "An absorbing edge beside a dispersive region in a wave port's "
                "cross-section takes the real part of its eps or mu, which is "
                "not analytic in the frequency, so the port term has no value "
                "at a complex frequency (an eigenmode). Move the absorbing "
                "edge off the law's region, or give that region a constant "
                "permittivity and permeability."
            )
        return (0.0, -2 * k0, 1j, *(f(k0) for f in self.slopes if f is not None))

    def taylor(self, k0: float) -> np.ndarray:
        r"""The Taylor coefficients of each scalar of `theta` along real ``k0``.

        Shape (J, 4): row :math:`j` holds :math:`\theta_j^{(n)}(k_0)/n!`,
        :math:`n = 0..3`, so that
        :math:`A(k_0 + h) = \sum_n h^n \sum_j c_{jn} A_j + O(h^4)`. Real
        ``k0`` only: an absorbing edge beside a law reads
        :math:`\operatorname{Re}\varepsilon`, whose series holds along the
        real axis and nowhere else.
        """
        k = Taylor.variable(k0)
        base = (Taylor.constant(1.0), -(k * k), 1j * k)
        rows = [t.c for t in base] + [f.taylor(k0) for f in self.extra]
        return np.array(rows, dtype=complex)

    def at(self, k0: float) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        """``A`` and ``B`` at wavenumber ``k0`` (per local length unit)."""
        theta = self.theta(k0)
        a = sum(t * m for t, m in zip(theta, self.a, strict=True))
        b = sum(t * m for t, m in zip(theta, self.b, strict=True))
        return sp.csr_matrix(a), sp.csr_matrix(b)


def omega_of(k0: float, scale: float) -> float:
    """The angular frequency (rad/s) of a wavenumber per local unit.

    ``scale`` is the local unit in metres.
    """
    return k0 * scipy.constants.c / scale


def admittance(eps: Any, mu: Any) -> Any:
    r"""The wave admittance relative to vacuum, :math:`\sqrt{\varepsilon_r/\mu_r}`.

    Real ``eps`` and ``mu``, scalars or arrays.
    """
    return np.sqrt(eps / mu)


def susceptibility_series(law: Any, scale: float, k0: float) -> Taylor:
    r""":math:`\chi(\omega(k_0 + h))` of a law as a `Taylor` series in :math:`h`.

    :math:`d\omega/dk_0 = c/s`, ``s`` the ``scale``.
    """
    rate = scipy.constants.c / scale
    omega = omega_of(k0, scale)
    return Taylor(susceptibility_taylor(law, omega) * rate ** np.arange(4))


@dataclasses.dataclass(frozen=True)
class LawScalar:
    r""":math:`-k_0^2\chi(\omega)` of a law's susceptibility piece.

    Attributes:
        law: The permittivity law.
        scale: The local unit in metres.
    """

    law: Any
    scale: float

    def __call__(self, k0: float) -> complex:
        """The value at wavenumber ``k0`` (per local unit)."""
        return -(k0**2) * susceptibility(self.law, omega_of(k0, self.scale))

    def taylor(self, k0: float) -> np.ndarray:
        r""":math:`\theta^{(n)}(k_0)/n!` for :math:`n \le 3` along real ``k0``."""
        k = Taylor.variable(k0)
        return (-(k * k) * susceptibility_series(self.law, self.scale, k0)).c


def _end_series(end: Any, scale: float, k0: float) -> Taylor:
    r""":math:`\chi(\omega(k_0 + h))` of a blend end.

    A law's series, or a constant end's :math:`i\,\mathrm{Im}\,\varepsilon`.
    """
    if isinstance(end, PermittivityLaw):
        return susceptibility_series(end, scale, k0)
    return Taylor.constant(1j * complex(end).imag)


def _index_series(eps: Taylor) -> Taylor:
    r""":math:`N = \sqrt{\varepsilon}` on the branch with :math:`\mathrm{Im}\,N \le 0`.

    The branch of `gfem._materials.refractive_index`, held by the series'
    constant term: a principal root would flip sign across the cut.
    """
    n = eps.sqrt()
    return -n if n.c[0].imag > 0 else n


@dataclasses.dataclass(frozen=True, eq=False)
class BlendPartScalar:
    r""":math:`-k_0^2X_p(\omega)` of a law blend's susceptibility part.

    A blend's permittivity is its high-frequency limit plus
    :math:`\sum_p c_p(\rho)\,X_p(\omega)` over at most three parts
    (`gfem._engine.dispersion.blend_parts`): an end's susceptibility
    (``"void"``, ``"solid"``) or, under the index scheme, the cross part
    :math:`N_aN_b - \sqrt{\varepsilon_{\infty a}\varepsilon_{\infty b}}`.
    The pencil is read at real :math:`k_0` only, so the cross part's square
    roots meet no branch cut.

    Attributes:
        ends: The blend's fixed ends (`gfem.materials.Blend`).
        part: The part, as `gfem._engine.dispersion.blend_parts` gives it.
        scale: The local unit in metres.
    """

    ends: Any
    part: Any
    scale: float

    def __call__(self, k0: float) -> complex:
        """The value at wavenumber ``k0`` (per local unit)."""
        return -(k0**2) * self.part.chi(omega_of(k0, self.scale))

    def taylor(self, k0: float) -> np.ndarray:
        r""":math:`\theta^{(n)}(k_0)/n!` for :math:`n \le 3` along real ``k0``."""
        k = Taylor.variable(k0)
        return (-(k * k) * self._series(k0)).c

    def _series(self, k0: float) -> Taylor:
        r""":math:`X_p(\omega(k_0 + h))` as a series in :math:`h`."""
        ends = self.ends
        if self.part.name != "cross":
            end = ends.void if self.part.name == "void" else ends.solid
            return _end_series(end, self.scale, k0)
        index = [
            _index_series(
                Taylor.constant(_end_eps_inf(end)) + _end_series(end, self.scale, k0)
            )
            for end in (ends.void, ends.solid)
        ]
        root = math.sqrt(_end_eps_inf(ends.void) * _end_eps_inf(ends.solid))
        return index[0] * index[1] - root

    def slope(self, k0: complex) -> complex:
        r"""The :math:`k_0`-derivative, :math:`-2k_0X_p - k_0^2X_p'(\omega)\,c/s`."""
        rate = scipy.constants.c / self.scale
        omega = k0 * rate
        return -2 * k0 * self.part.chi(omega) - k0**2 * rate * self.part.d_chi(omega)


def law_slope(law: Any, scale: float) -> Callable[[complex], complex]:
    r"""The k0-derivative of `LawScalar`, :math:`-2k_0\chi - k_0^2\chi'(\omega)\,c/s`.

    ``s`` is ``scale``, so :math:`d\omega/dk_0 = c/s`.
    """
    rate = scipy.constants.c / scale

    def slope(k0: complex) -> complex:
        omega = k0 * rate
        return -2 * k0 * susceptibility(law, omega) - k0**2 * rate * d_susceptibility(
            law, omega
        )

    return slope


@dataclasses.dataclass(frozen=True)
class MuLawScalar:
    r""":math:`1/\mu(\omega) - 1/\mu_\infty` of a permeability law's inverse.

    The shift :math:`\theta` of :math:`\nu = 1/\mu` the law adds to the
    curl and gradient items of its region, written as
    :math:`-\chi/(\mu_\infty\mu)` (`gfem._engine.dispersion.nu_shift`).

    Attributes:
        law: The permeability law.
        scale: The local unit in metres.
    """

    law: Any
    scale: float

    def __call__(self, k0: float) -> complex:
        """The value at wavenumber ``k0`` (per local unit)."""
        return nu_shift(self.law, omega_of(k0, self.scale))

    def taylor(self, k0: float) -> np.ndarray:
        r""":math:`\theta^{(n)}(k_0)/n!` for :math:`n \le 3` along real ``k0``."""
        mu_inf = float(self.law.mu_inf)
        chi = susceptibility_series(self.law, self.scale, k0)
        return (-(chi * (chi + mu_inf).reciprocal()) / mu_inf).c


def mu_law_slope(law: Any, scale: float) -> Callable[[complex], complex]:
    r"""The k0-derivative of `MuLawScalar`, :math:`-\chi'(\omega)\,(c/s)/\mu^2`.

    ``s`` is ``scale``, so :math:`d\omega/dk_0 = c/s`. Analytic: valid at a
    complex ``k0``.
    """
    rate = scipy.constants.c / scale
    mu_inf = float(law.mu_inf)

    def slope(k0: complex) -> complex:
        omega = k0 * rate
        mu = mu_inf + susceptibility(law, omega)
        return -rate * d_susceptibility(law, omega) / mu**2

    return slope


@dataclasses.dataclass(frozen=True)
class LawEdgeScalar:
    r""":math:`ik_0 Y(\omega)` of the absorbing edges beside a law.

    :math:`Y` is the `admittance` of :math:`\operatorname{Re}\varepsilon_r(\omega)`
    and ``mu``, or its inverse with ``inverse``. Not analytic in
    :math:`k_0`: its series takes the real part of each coefficient of the
    law's, which holds along the real axis only.

    Attributes:
        law: The permittivity law.
        mu: The real relative permeability beside the edges.
        scale: The local unit in metres.
        inverse: Whether the scalar holds :math:`1/Y`.
    """

    law: Any
    mu: float
    scale: float
    inverse: bool = False

    def __call__(self, k0: float) -> complex:
        """The value at wavenumber ``k0`` (per local unit)."""
        eps = (
            float(self.law.eps_inf)
            + susceptibility(self.law, omega_of(k0, self.scale)).real
        )
        mu = self.mu
        return 1j * k0 * (admittance(mu, eps) if self.inverse else admittance(eps, mu))

    def taylor(self, k0: float) -> np.ndarray:
        r""":math:`\theta^{(n)}(k_0)/n!` for :math:`n \le 3` along real ``k0``."""
        k = Taylor.variable(k0)
        chi = susceptibility_series(self.law, self.scale, k0)
        eps = float(self.law.eps_inf) + chi.real
        y = (self.mu / eps).sqrt() if self.inverse else (eps / self.mu).sqrt()
        return (1j * k * y).c


@dataclasses.dataclass(frozen=True)
class MuLawEdgeScalar:
    r""":math:`ik_0\sqrt{\mu_\infty/\operatorname{Re}\mu}` of the edges beside a mu law.

    The factor that takes an absorbing edge's stored admittance, computed at
    :math:`\mu_\infty`, to that of :math:`\operatorname{Re}\mu(\omega)`
    (the admittance :math:`\sqrt{\varepsilon/\mu}` scales as
    :math:`\mu^{-1/2}`, a tensor's too). Not analytic in :math:`k_0`: its
    series takes the real part of each coefficient of the law's, which holds
    along the real axis only.

    Attributes:
        law: The permeability law.
        scale: The local unit in metres.
    """

    law: Any
    scale: float

    def __call__(self, k0: float) -> complex:
        """The value at wavenumber ``k0`` (per local unit)."""
        mu_inf = float(self.law.mu_inf)
        mu = mu_inf + susceptibility(self.law, omega_of(k0, self.scale)).real
        return 1j * k0 * math.sqrt(mu_inf / mu)

    def taylor(self, k0: float) -> np.ndarray:
        r""":math:`\theta^{(n)}(k_0)/n!` for :math:`n \le 3` along real ``k0``."""
        k = Taylor.variable(k0)
        mu_inf = float(self.law.mu_inf)
        chi = susceptibility_series(self.law, self.scale, k0)
        return (1j * k * (mu_inf / (chi.real + mu_inf)).sqrt()).c


@dataclasses.dataclass(frozen=True)
class ConductorScalar:
    r""":math:`ik_0\eta_0/Z_s(\omega)` of a conductor edge group.

    Attributes:
        sigma: Conductivity, S/m.
        thickness: Thickness in m, or ``None`` for thick metal.
        scale: The local unit in metres.
    """

    sigma: float
    thickness: float | None
    scale: float

    def __call__(self, k0: float) -> complex:
        """The value at wavenumber ``k0`` (per local unit)."""
        omega = omega_of(k0, self.scale)
        return 1j * k0 * Z0 / surface_impedance(self.sigma, self.thickness, omega)

    def taylor(self, k0: float) -> np.ndarray:
        r""":math:`\theta^{(n)}(k_0)/n!` for :math:`n \le 3` along real ``k0``.

        `gfem._engine.terms.surface_impedance` as a series, on the same
        thick-film branch.
        """
        k = Taylor.variable(k0)
        omega = k * (scipy.constants.c / self.scale)
        g = (omega * (1j * scipy.constants.mu_0 * self.sigma)).sqrt()
        z = g / self.sigma
        if self.thickness is not None:
            u = g * (0.5 * self.thickness)
            if u.c[0].real < _THICK:
                z = z / u.tanh()
        return (1j * Z0 * k / z).c


@dataclasses.dataclass(frozen=True)
class FormItem:
    r"""One term of the port mode pencil.

    The pencil is the sum of its items, ``A`` and ``B`` slot by slot; every
    pass over the pencil walks the same list.

    Attributes:
        slot: The pencil matrix it adds to: 0, 1, 2 for the scalars 1,
            :math:`-k_0^2`, :math:`i k_0`, then one per extra scalar.
        side: ``"A"`` or ``"B"``.
        kind: The form. ``"curl"``: :math:`c\,\operatorname{curl} e_t
            \operatorname{curl} v_t`; ``"grad_t"``: :math:`(c\,w_t)\cdot w_v` with
            :math:`w = e_t + \nabla e_n`; ``"value_t"``: :math:`(c\,e_t)\cdot
            v_t`; ``"value_n"``: :math:`c\,e_n v_n`; ``"edge_t"``,
            ``"edge_n"``: the same products of the traces along a boundary
            group.
        coefficient: The coefficient :math:`c` (``None``: 1).
        region: ``"dx"`` (the triangles) or the name of a boundary group.
        input: What the coefficient reads: ``("eps",)``, ``("sigma",)``,
            ``("nu",)``, ``("absorbing",)`` (the admittance, which reads both
            :math:`\varepsilon` and :math:`\nu`), ``("law", g)`` and
            ``("absorbing_law", g)`` (the indicator of law ``g``, times the
            bend's metric on a bent section, and the admittance beside it),
            ``("absorbing_mu_law", g)`` (the stored admittance of the edges
            beside permeability law ``g``), ``("blend", b, part)`` (the
            coefficient of blend ``b``'s susceptibility part ``"void"``,
            ``"solid"`` or ``"cross"``, times the same metric as a law),
            ``("fill", g)`` (a conductor group's edge fill) and
            ``("impedance", g, name)`` (the weight of an `Impedance` group's
            ``"resistance"``, ``"inductance"`` or ``"capacitance"``).
        weight: A real factor of the item (``None``: none): the conductivity's
            :math:`\eta_0 s`, an impedance value's weight.
    """

    slot: int
    side: str
    kind: str
    coefficient: Any
    region: str
    input: tuple
    weight: float | None = None


class PortModeSpace:
    """The discrete port mode problem of one `PortSection`.

    Attributes:
        section: The cross-section.
        order: Element order (Nédélec first kind and H1).
        quantity: The mode field's name, ``"E"``.
        unit: Its unit, ``"V/m"``.
        mesh: The 2D NGSolve mesh in local plane coordinates.
        space: The compound space ``HCurl x H1``.
        free: Indices of the free (non-Dirichlet) DOFs.
        n_t: Number of Nédélec DOFs (the first block of ``space``).
        pencil: The affine pieces of ``A`` and ``B``.
        form_items: The `FormItem` list the pencil is assembled from.
    """

    quantity = "E"
    unit = "V/m"

    def __init__(
        self, section: PortSection, order: int, *, geometry: bool = False
    ) -> None:
        """Build the mesh and spaces and assemble the pencil.

        With ``geometry`` only the mesh and spaces are built, to locate a field
        (`evaluate`, `point_columns`): no coefficient is read and no pencil
        is assembled, so the section's material arrays may be placeholders.
        """
        if not isinstance(section, PortSection):
            # a backstop: a 2D mesh's line ports never reach this space
            raise TypeError(
                "PortModeSpace solves the modes of a planar PortSection, got "
                f"{type(section).__name__}."
            )
        self.section = section
        self.order = order
        self.mesh = _build_mesh(section)
        dirichlet = "pec" if len(section.pec_edges) else ""
        with serial_spaces():
            nd = ngs.HCurl(
                self.mesh, order=order, type1=True, complex=True, dirichlet=dirichlet
            )
            h1 = ngs.H1(self.mesh, order=order, complex=True, dirichlet=dirichlet)
            self.space = ngs.FESpace([nd, h1])
        self.n_t = nd.ndof
        self.free = np.flatnonzero(free_mask(self.space.FreeDofs(), self.space.ndof))
        if geometry:
            return
        # u = s / R, the bend's inverse radius per local unit: a parameter so
        # that the forms can be differentiated in it
        self.bend_u = (
            None
            if section.bend is None
            else ngs.Parameter(section.scale / section.bend.radius)
        )
        self._coef = _coefficients(self.mesh, section, self.bend_u)
        self.pencil = self._assemble()

    def __reduce__(self) -> tuple[type[PortModeSpace], tuple[PortSection, int]]:
        """Pickle as the section and order, rebuilt on load.

        The NGSolve mesh and spaces do not pickle; the rebuild from the same
        section is deterministic, so a basis on the old space (the mode
        fields of a result sent across processes) stands on the new one.
        """
        return (PortModeSpace, (self.section, self.order))

    # --- assembly -------------------------------------------------------------

    def _assemble(self) -> Pencil:
        items, extra, slopes = self._form_list()
        self.form_items = items
        n = 3 + len(extra)
        forms = {side: [[] for _ in range(n)] for side in ("A", "B")}
        for item in items:
            forms[item.side][item.slot].append(self._integrand(item))
        a = tuple(self._matrix(f) for f in forms["A"])
        b = tuple(self._matrix(f) for f in forms["B"])
        return Pencil(a=a, b=b, extra=tuple(extra), slopes=tuple(slopes))

    def _form_list(
        self,
    ) -> tuple[list[FormItem], list[PencilScalar], list[Any]]:
        """The pencil's form items, and the scalar and slope of each extra slot.

        The one list that assembly reads (`_integrand`): a pass that
        differentiates the pencil's coefficients or the section's nodes walks
        the same items, so it cannot read a different pencil.
        """
        c = self._coef
        sigma_scale = Z0 * self.section.scale
        items = [
            FormItem(0, "A", "curl", c["nu_nn"], "dx", ("nu",)),
            FormItem(1, "A", "value_t", c["eps_tt"], "dx", ("eps",)),
            FormItem(2, "A", "value_t", c["sigma_tt"], "dx", ("sigma",), sigma_scale),
            FormItem(0, "B", "grad_t", c["nu_tt"], "dx", ("nu",)),
            FormItem(1, "B", "value_n", c["eps_nn"], "dx", ("eps",)),
            FormItem(2, "B", "value_n", c["sigma_nn"], "dx", ("sigma",), sigma_scale),
        ]
        if len(_admittance_groups(self.section)) > 0:
            items += [
                FormItem(2, "A", "edge_t", c["Y_tau"], "absorbing.*", ("absorbing",)),
                FormItem(2, "B", "edge_n", c["Y_n"], "absorbing.*", ("absorbing",)),
            ]
        extra: list[PencilScalar] = []
        slopes: list[Any] = []
        fill = _edge_fill(self.mesh, self.section)
        for g, (item, factor) in enumerate(self.section.impedance_terms):
            region = f"impedance{g}"
            if isinstance(item, Conductor):
                slot = 3 + len(extra)
                items += [
                    FormItem(slot, "A", "edge_t", fill, region, ("fill", g)),
                    FormItem(slot, "B", "edge_n", fill, region, ("fill", g)),
                ]
                h = None if item.thickness is None else factor * item.thickness
                extra.append(ConductorScalar(item.conductivity, h, self.section.scale))
                slopes.append(self._conductor_slope(item, factor))
                continue
            for slot, name, weight in self._impedance_weights(item):
                read = ("impedance", g, name)
                items += [
                    FormItem(slot, "A", "edge_t", fill, region, read, weight),
                    FormItem(slot, "B", "edge_n", fill, region, read, weight),
                ]
        index = self.section.law_index
        absorbing_law = self.section.absorbing_law
        for g, (_, law) in enumerate(self.section.laws):
            slot = 3 + len(extra)
            inside = _p0(self.mesh, self.section.law_rows(g).astype(float))
            block = self.section.law_blocks[g] if self.section.law_blocks else None
            if block is None:
                # a layer's or a bend's metric scales the susceptibility as it
                # scales eps (`_coefficients`); a straight, unlayered section's
                # law sees none
                tt, nn = (
                    (inside * c["law_tt"], inside * c["law_nn"])
                    if "law_tt" in c
                    else (inside, inside)
                )
            else:
                # a law along one principal axis: the projector's blocks in the
                # port frame, under the same metric ($Q P Q$ as $Q\varepsilon Q$)
                p_tt = ngs.CF(tuple(float(v) for v in block[0].ravel()), dims=(2, 2))
                if "law_q" in c:
                    tt = inside * ((c["law_hw"] * c["law_q"]) * p_tt * c["law_q"])
                    nn = inside * (c["law_nn"] * block[1])
                else:
                    tt, nn = inside * p_tt, inside * block[1]
            items += [
                FormItem(slot, "A", "value_t", tt, "dx", ("law", g)),
                FormItem(slot, "B", "value_n", nn, "dx", ("law", g)),
            ]
            extra.append(LawScalar(law, self.section.scale))
            slopes.append(law_slope(law, self.section.scale))
            if absorbing_law is not None and (absorbing_law == g).any():
                slot = 3 + len(extra)
                read = ("absorbing_law", g)
                items += [
                    FormItem(slot, "A", "edge_t", None, f"law{g}", read),
                    FormItem(slot, "B", "edge_n", None, f"law{g}", read),
                ]
                rows = np.asarray(index) == g
                mu = 1 / float(self.section.nu_nn[rows][0].real)
                extra.append(LawEdgeScalar(law, mu, self.section.scale))
                slopes.append(None)  # reads Re eps: not analytic
        self._blend_items(items, extra, slopes)
        # after every eps-law slot: a section without a permeability law keeps
        # its slot numbers
        for g, (_, law) in enumerate(self.section.mu_laws):
            slot = 3 + len(extra)
            items += [
                FormItem(
                    slot,
                    "A",
                    "curl",
                    self._mu_piece("mu_law_nn", g),
                    "dx",
                    ("mu_law", g),
                ),
                FormItem(
                    slot,
                    "B",
                    "grad_t",
                    self._mu_piece("mu_law_tt", g),
                    "dx",
                    ("mu_law", g),
                ),
            ]
            extra.append(MuLawScalar(law, self.section.scale))
            slopes.append(mu_law_slope(law, self.section.scale))
        self._mu_edge_items(items, extra, slopes)
        return items, extra, slopes

    def _blend_items(
        self, items: list[FormItem], extra: list[PencilScalar], slopes: list[Any]
    ) -> None:
        """Append one slot per susceptibility part of each law blend.

        After every law slot. The part's coefficient per triangle carries the
        layer's or the bend's metric as a law's susceptibility does (a blend
        is isotropic).
        """
        c = self._coef
        for b, parts in enumerate(self.section.blend_parts):
            ends = self.section.blends[b][1]
            for part in parts:
                slot = 3 + len(extra)
                weight = _p0(self.mesh, part.c)
                tt, nn = (
                    (weight * c["law_tt"], weight * c["law_nn"])
                    if "law_tt" in c
                    else (weight, weight)
                )
                read = ("blend", b, part.name)
                items += [
                    FormItem(slot, "A", "value_t", tt, "dx", read),
                    FormItem(slot, "B", "value_n", nn, "dx", read),
                ]
                scalar = BlendPartScalar(ends, part, self.section.scale)
                extra.append(scalar)
                slopes.append(scalar.slope)

    def _mu_edge_items(
        self, items: list[FormItem], extra: list[PencilScalar], slopes: list[Any]
    ) -> None:
        """Append one slot per mu law that has absorbing edges beside it.

        After every mu-law volume slot. The edges keep their stored
        admittance (at mu_inf), which the law's own scalar scales.
        """
        absorbing_mu = self.section.absorbing_mu_law
        for g, (_, law) in enumerate(self.section.mu_laws):
            if absorbing_mu is None or not (absorbing_mu == g).any():
                continue
            slot = 3 + len(extra)
            read = ("absorbing_mu_law", g)
            y_tau, y_n = self._mu_edge_admittance(g)
            items += [
                FormItem(slot, "A", "edge_t", y_tau, f"mulaw{g}", read),
                FormItem(slot, "B", "edge_n", y_n, f"mulaw{g}", read),
            ]
            extra.append(MuLawEdgeScalar(law, self.section.scale))
            slopes.append(None)  # reads Re mu: not analytic

    def _mu_edge_admittance(
        self, g: int
    ) -> tuple[ngs.CoefficientFunction, ngs.CoefficientFunction]:
        """The stored ``(Y_tau, Y_n)`` of the edges beside mu law ``g``.

        One number per component when the edges share it (the usual case),
        else a value per boundary element.
        """
        s = self.section
        mask = np.asarray(s.absorbing_mu_law) == g
        values = s.absorbing_admittance[mask]
        # Exact: every edge's value is the same sqrt(eps/mu) expression on
        # equal inputs when the medium is uniform (equal operations, equal
        # bits), and a non-uniform one differs by far more than round-off, or
        # falls back to the per-element branch below with the same values.
        if (values == values[0]).all():
            return ngs.CF(float(values[0, 0])), ngs.CF(float(values[0, 1]))
        space = ngs.SurfaceL2(self.mesh, order=0)
        found = {
            (min(int(a), int(b)), max(int(a), int(b))): v
            for (a, b), v in zip(s.absorbing_edges[mask], values, strict=True)
        }
        gfs = [ngs.GridFunction(space) for _ in range(2)]
        for el in self.mesh.Elements(ngs.BND):
            key = tuple(sorted(v.nr for v in el.vertices))
            if key in found:
                dof = space.GetDofNrs(el)[0]
                for j, gf in enumerate(gfs):
                    gf.vec.FV().NumPy()[dof] = found[key][j]
        return gfs[0], gfs[1]

    def _mu_piece(self, key: str, g: int) -> ngs.CoefficientFunction:
        """The coefficient of permeability law ``g``'s piece: its region's indicator.

        Times the bend's or layer's metric ``key`` (``"mu_law_nn"`` for the
        curl, ``"mu_law_tt"`` for the gradient) when the section has one: the
        factor `_coefficients` applies to ``nu_nn`` or ``nu_tt``, for an
        isotropic coefficient.
        """
        inside = _p0(self.mesh, self.section.mu_law_rows(g).astype(float))
        return inside * self._coef[key] if key in self._coef else inside

    def _integrand(self, item: FormItem) -> Any:
        """The bilinear form term of one item (`FormItem` lists the kinds)."""
        (et, en), (vt, vn) = self.space.TnT()
        q = quadrature.degree(self.order)
        c, w, kind = item.coefficient, item.weight, item.kind
        if item.region == "dx":
            measure = ngs.dx(intrules={ngs.TRIG: ngs.IntegrationRule(ngs.TRIG, q)})
        else:
            measure = ngs.ds(
                item.region, intrules={ngs.SEGM: ngs.IntegrationRule(ngs.SEGM, q)}
            )
        if kind == "curl":
            return c * ngs.curl(et) * ngs.curl(vt) * measure
        if kind == "grad_t":
            return (c * (et + ngs.grad(en))) * (vt + ngs.grad(vn)) * measure
        if kind == "value_t":
            # the weight multiplies the coefficient's product, not the form
            return (c * et if w is None else w * (c * et)) * vt * measure
        if kind == "value_n":
            return (c if w is None else w * c) * en * vn * measure
        trace, test = (et, vt) if kind == "edge_t" else (en, vn)
        # the weight multiplies the coefficient: a form has no scalar product
        if c is None:
            c = 1.0 if w is None else w
        elif w is not None:
            c = w * c
        return c * trace.Trace() * test.Trace() * measure

    def _conductor_slope(
        self, item: Conductor, factor: float
    ) -> Callable[[complex], complex]:
        r"""The k0-derivative of `ConductorScalar`, :math:`\theta (1 - s) / k_0`.

        :math:`s = (\omega / Z_s)\,dZ_s/d\omega`
        (`gfem._engine.terms.surface_impedance_slope`).
        """
        scale = self.section.scale
        h = None if item.thickness is None else factor * item.thickness
        sigma = item.conductivity

        def slope(k0: complex) -> complex:
            omega = k0 * scipy.constants.c / scale
            z = surface_impedance(sigma, h, omega)
            return 1j * Z0 / z * (1 - surface_impedance_slope(sigma, h, omega))

        return slope

    def _impedance_weights(self, item) -> list[tuple[int, str, float]]:
        """(pencil slot, name, weight) of an `Impedance` edge's R, L and C."""
        scale = self.section.scale
        out = []
        # Python floats: NGSolve integrals do not multiply with NumPy scalars,
        # which a design's host values (an Impedance beside the port) are
        if item.resistance is not None:
            out.append((2, "resistance", float(Z0 / item.resistance)))
        if item.inductance is not None:
            out.append(
                (0, "inductance", float(scipy.constants.mu_0 * scale / item.inductance))
            )
        if item.capacitance is not None:
            out.append(
                (
                    1,
                    "capacitance",
                    float(item.capacitance / (scipy.constants.epsilon_0 * scale)),
                )
            )
        return out

    def _matrix(self, integrands) -> sp.csr_matrix:
        n = self.space.ndof
        form = ngs.BilinearForm(self.space)
        for term in integrands:
            if term is not None:
                form += term
        form.Assemble()
        rows, cols, vals = form.mat.COO()
        m = sp.csr_matrix(
            (np.array(vals), (np.array(rows), np.array(cols))), shape=(n, n)
        )
        return m[self.free][:, self.free].tocsr()

    def _vector(self, integrand) -> np.ndarray:
        form = ngs.LinearForm(self.space)
        form += integrand
        form.Assemble()
        return np.array(form.vec.FV().NumPy())[self.free]

    def _dx(self):
        q = quadrature.degree(self.order)
        return ngs.dx(intrules={ngs.TRIG: ngs.IntegrationRule(ngs.TRIG, q)})

    @functools.cached_property
    def mass(self) -> sp.csr_matrix:
        """Unweighted L2 mass of ``(e_t, e_n)`` on free DOFs (real SPD).

        The inner product that tracks a mode across frequencies.
        """
        (et, en), (vt, vn) = self.space.TnT()
        return self._matrix([(et * vt + en * vn) * self._dx()]).real.tocsr()

    @functools.cached_property
    def _energy_forms(self) -> tuple[sp.csr_matrix, ...]:
        """Background-weighted electric energy matrices, on free DOFs.

        ``(T_layer, T, N_layer, N)``: ``int Re(eps_tt) e_t . v_t`` and ``int
        Re(eps_nn) e_n v_n``, over the layer triangles and over all.
        """
        (et, en), (vt, vn) = self.space.TnT()
        c, dx = self._coef, self._dx()
        layer = c["layer"]
        t, n = c["eps_bg_tt"] * et, c["eps_bg_nn"] * en
        return (
            self._matrix([layer * t * vt * dx]),
            self._matrix([t * vt * dx]),
            self._matrix([layer * n * vn * dx]),
            self._matrix([n * vn * dx]),
        )

    def layer_share(self, vecs: np.ndarray, lam: np.ndarray) -> np.ndarray:
        r"""The layer energy share of each pencil eigenvector.

        :math:`\int_\text{layer} \operatorname{Re}\varepsilon\,|E|^2 /
        \int \operatorname{Re}\varepsilon\,|E|^2` with the background
        permittivity, :math:`E_t = e_t / \gamma` and :math:`\gamma^2 =
        \lambda`. Zero without a layer.

        Args:
            vecs: ``(n_free, m)`` eigenvectors ``(e_t, e_n)`` on free DOFs.
            lam: ``(m,)`` their eigenvalues :math:`\gamma^2`.
        """
        vecs = np.asarray(vecs).reshape(len(self.free), -1)
        if self.section.layer is None:
            return np.zeros(vecs.shape[1])
        tl, ta, nl, na = self._energy_forms

        def quad(m: sp.csr_matrix) -> np.ndarray:
            return np.einsum("ik,ik->k", vecs.conj(), m @ vecs).real

        weight = 1.0 / np.abs(np.asarray(lam))
        return (weight * quad(tl) + quad(nl)) / (weight * quad(ta) + quad(na))

    # --- the permeability laws' readers -----------------------------------------

    def _frozen(self, what: str) -> None:
        r"""Raise when ``what``, a reader without a frequency, meets a mu law.

        A reader that does not take the frequency would read the section's
        :math:`1/\mu_\infty` on a permeability-law triangle: fail loudly
        instead.

        Raises:
            NotImplementedError: The section has permeability laws.
        """
        if self.section.mu_laws:
            raise NotImplementedError(
                f"PortModeSpace.{what} reads the inverse permeability without a "
                "frequency, which a section with a permeability law does not "
                "have: use the reader that takes the angular frequency."
            )

    def mu_thetas(self, omega: complex) -> np.ndarray:
        r"""``(G,)`` :math:`1/\mu_g(\omega) - 1/\mu_\infty` of each permeability law.

        ``omega`` in rad/s, complex accepted; the formula of `MuLawScalar`.
        Empty without permeability laws.
        """
        return np.array(
            [nu_shift(law, omega) for _, law in self.section.mu_laws], complex
        )

    def mu_theta_slopes(self, omega: complex) -> np.ndarray:
        r"""``(G,)`` :math:`\mathrm{d}\theta_g/\mathrm{d}\omega` in s/rad.

        The derivative of `mu_thetas`, :math:`-\chi_g'(\omega)/\mu_g(\omega)^2`
        (the analytic slope of `mu_law_slope` without its :math:`c/s`);
        ``omega`` complex accepted. Empty without permeability laws.
        """
        out = []
        for _, law in self.section.mu_laws:
            mu = float(law.mu_inf) + susceptibility(law, omega)
            out.append(-d_susceptibility(law, omega) / mu**2)
        return np.array(out, complex)

    def _mu_tt_piece(self, g: int) -> ngs.CoefficientFunction:
        """The 2x2 coefficient of permeability law ``g``'s piece of ``nu_tt``."""
        piece = self._mu_piece("mu_law_tt", g)
        return piece if "mu_law_tt" in self._coef else piece * ngs.Id(2)

    @functools.cached_property
    def nu_tt_pieces(self) -> tuple[ngs.CoefficientFunction, ...]:
        r"""The pieces of :math:`\nu_{tt}(\omega)`, affine in each :math:`\theta_g`.

        Piece 0 is the stored ``nu_tt`` (:math:`1/\mu_\infty` on a law's
        triangles), piece ``1 + g`` the region coefficient of permeability law
        ``g`` (its indicator, in the metric of a layer or bend).
        """
        return (
            self._coef["nu_tt"],
            *(self._mu_tt_piece(g) for g in range(len(self.section.mu_laws))),
        )

    def nu_tt_at(self, omega: complex) -> ngs.CoefficientFunction:
        r""":math:`\nu_{tt}` with each permeability law read at ``omega`` (rad/s).

        The stored ``nu_tt`` itself without permeability laws.
        """
        pieces = self.nu_tt_pieces
        if len(pieces) == 1:
            return pieces[0]
        nu = pieces[0]
        for theta, piece in zip(self.mu_thetas(omega), pieces[1:], strict=True):
            nu = nu + complex(theta) * piece
        return nu

    def _combine(self, pieces: tuple, weights: np.ndarray) -> tuple:
        """``pieces[0] + sum_g weights[g] pieces[1 + g]``, item by item."""
        out = pieces[0]
        for w, piece in zip(weights, pieces[1:], strict=True):
            out = tuple(o + complex(w) * p for o, p in zip(out, piece, strict=True))
        return out

    def _power_pair(self, nu_tt: ngs.CoefficientFunction):
        (et, en), (vt, _vn) = self.space.TnT()
        nu = self._coef["physical"] * ngs.Conj(nu_tt)
        g = self._matrix([(nu * ngs.grad(en)) * vt * self._dx()])
        t = self._matrix([(nu * et) * vt * self._dx()])
        images = self.section.images
        # a plain section keeps its matrices as built
        return (g, t) if images == 1 else (images * g, images * t)

    @functools.cached_property
    def power_pieces(self) -> tuple[tuple[sp.csr_matrix, sp.csr_matrix], ...]:
        """`power_forms` of each piece of ``nu_tt`` (`nu_tt_pieces`)."""
        return tuple(self._power_pair(nu) for nu in self.nu_tt_pieces)

    @property
    def power_forms(self) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        """The matrices of the power integral, on free DOFs.

        ``int E_t . conj(nu_tt (grad E_n + gamma E_t)) = c^T G conj(c) +
        conj(gamma) c^T T conj(c)``; rows belong to the unconjugated factor
        (see `power`). Over the physical triangles only, as `power`, and times
        the section's ``images``: the integral over the full port.

        Raises:
            NotImplementedError: The section has permeability laws
                (`power_forms_at`).
        """
        self._frozen("power_forms")
        return self.power_pieces[0]

    def power_forms_at(self, omega: complex) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        r"""`power_forms` with each permeability law read at ``omega`` (rad/s).

        The form conjugates :math:`\nu`, so piece :math:`g` takes
        :math:`\bar\theta_g`. The stored forms without permeability laws.
        """
        return self._combine(self.power_pieces, np.conj(self.mu_thetas(omega)))

    def _coupling_pair(self, nu: ngs.CoefficientFunction):
        (et, en), (vt, _vn) = self.space.TnT()
        dx = self._dx()
        out = []
        for integrand in ((nu * ngs.grad(en)) * vt * dx, (nu * et) * vt * dx):
            form = ngs.BilinearForm(self.space)
            form += integrand
            form.Assemble()
            rows, cols, vals = form.mat.COO()
            n = self.space.ndof
            m = sp.csr_matrix(
                (np.array(vals), (np.array(rows), np.array(cols))), shape=(n, n)
            )
            out.append(m[: self.n_t][:, self.free].tocsr())
        return out[0], out[1]

    @functools.cached_property
    def coupling_pieces(self) -> tuple[tuple[sp.csr_matrix, sp.csr_matrix], ...]:
        """`coupling_forms` of each piece of ``nu_tt`` (`nu_tt_pieces`)."""
        return tuple(self._coupling_pair(nu) for nu in self.nu_tt_pieces)

    @property
    def coupling_forms(self) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        """The matrices that couple a mode to the 3D field on the port face.

        ``M_G[i, j] = int (nu_tt grad psi_j) . phi_i`` and ``M_T[i, j] = int
        (nu_tt phi_j) . phi_i``: rows over every Nédélec DOF ``phi_i`` (the
        trace of the 3D field, Dirichlet DOFs included), columns over the free
        DOFs (the mode). ``nu_tt`` is the port's tangential inverse-permeability
        tensor ``A`` in the port frame, the tensor of the mode's n x H (as in
        `power`) and of the 3D Robin term (`gfem._engine.terms`).

        Raises:
            NotImplementedError: The section has permeability laws
                (`coupling_forms_at`).
        """
        self._frozen("coupling_forms")
        return self.coupling_pieces[0]

    def coupling_forms_at(self, omega: complex) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        """`coupling_forms` with each permeability law read at ``omega`` (rad/s)."""
        return self._combine(self.coupling_pieces, self.mu_thetas(omega))

    def _gauge_pair(self, nu: ngs.CoefficientFunction):
        _, (vt, vn) = self.space.TnT()
        weight = self._quadrant() * nu
        t = self._gauge_direction()
        dx = self._dx()
        ln = self._vector((t * (weight * ngs.grad(vn))) * dx)
        lt = self._vector((t * (weight * vt)) * dx)
        return ln, lt

    @functools.cached_property
    def gauge_pieces(self) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        """`gauge_forms` of each piece of ``nu_tt`` (`nu_tt_pieces`)."""
        return tuple(self._gauge_pair(nu) for nu in self.nu_tt_pieces)

    @property
    def gauge_forms(self) -> tuple[np.ndarray, np.ndarray]:
        """``l_n`` and ``l_t`` with ``gauge(c, gamma) = -i (l_n + gamma l_t) . c``.

        Free-DOF vectors; see `gauge`.

        Raises:
            NotImplementedError: The section has permeability laws
                (`gauge_forms_at`).
        """
        self._frozen("gauge_forms")
        return self.gauge_pieces[0]

    def gauge_forms_at(self, omega: complex) -> tuple[np.ndarray, np.ndarray]:
        """`gauge_forms` with each permeability law read at ``omega`` (rad/s)."""
        return self._combine(self.gauge_pieces, self.mu_thetas(omega))

    def _quadrant(self) -> ngs.CoefficientFunction:
        s = self.section
        glob = [
            s.origin[k] + ngs.x * s.frame[0, k] + ngs.y * s.frame[1, k]
            for k in (0, 1, 2)
        ]
        corners = s.to_global(s.points) / s.scale
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        da, db = np.argsort(hi - lo)[::-1][:2]
        # Closed (x >= c), with a margin: symmetric quadrature
        # rules put points on the medians of a structured mesh, which can lie
        # on a midline, and rounding would put them on either side.
        tol = _QUADRANT_RTOL * float((hi - lo).max())
        ca, cb = 0.5 * (lo + hi)[da] - tol, 0.5 * (lo + hi)[db] - tol
        return ngs.IfPos(glob[da] - ca, 1.0, 0.0) * ngs.IfPos(glob[db] - cb, 1.0, 0.0)

    def _gauge_direction(self) -> ngs.CoefficientFunction:
        s = self.section
        return ngs.CF((float(s.frame[0].sum()), float(s.frame[1].sum())))

    # --- the sweep's protocol -------------------------------------------------

    def reduce(self, v: np.ndarray) -> SectionReduction:
        """The sweep's fixed field basis on the reduced basis ``v``.

        The pencil vector is ``(gamma E_t, E_n)``: ``v`` splits into a
        tangential and a normal block, so the field is affine in its
        coordinates.
        """
        return SectionReduction(self, v)

    def port_columns(self, basis: np.ndarray) -> dict[str, np.ndarray]:
        r"""What the 2D forms give per column of the sweep's ``basis``.

        ``r``: the entries of the coupling's ``vectors`` on the free 2D DOFs,
        one block of :math:`2m` columns (tangential, then normal) per piece of
        ``nu_tt`` (`coupling_pieces`: :math:`\nu_\infty`, then each
        permeability law), so that the coupling at :math:`\omega` is
        :math:`r_0 + \sum_g\theta_g(\omega) r_g` with a fixed ``r``;
        ``reaction``: hᵀ e on the port face (the mode vanishes on fixed
        DOFs). A section without laws has the one block.
        """
        w = basis[self.free]
        m = w.shape[1] // 2
        r = np.concatenate(
            [
                np.concatenate([t_form @ w[:, :m], g_form @ w[:, m:]], axis=1)
                for g_form, t_form in self.coupling_pieces
            ],
            axis=1,
        )
        tangential = basis[: self.n_t, :m]
        return {"r": r, "reaction": r.T @ tangential}

    def _block_weights(self, omega: np.ndarray | float) -> np.ndarray:
        r"""``(n_freq, G)`` the weight :math:`\theta_g(\omega)` of each law's block."""
        return np.array([self.mu_thetas(w) for w in np.atleast_1d(omega)], complex)

    def phi(self, coords: np.ndarray, gamma: np.ndarray, omega: np.ndarray):
        r"""``(n_freq, 2 m (1 + G))``: the mode's n x H on the columns of ``r``.

        ``gamma c_t`` and ``c_n`` per block, block :math:`g` of a
        permeability law weighted by :math:`\theta_g(\omega)` (``omega`` in
        rad/s, one per row); ``gamma`` per file unit.
        """
        m = coords.shape[1] // 2
        block = np.concatenate([gamma[:, None] * coords[:, :m], coords[:, m:]], 1)
        if not self.section.mu_laws:
            return block
        theta = self._block_weights(omega)
        return np.concatenate(
            [block, *(theta[:, g : g + 1] * block for g in range(theta.shape[1]))], 1
        )

    def scalar(self, trace: np.ndarray, gamma0: complex, omega: float) -> np.ndarray:
        r"""``gamma0 M E`` on the columns of ``r``, for traces ``(m, n)``.

        Per block :math:`[\gamma_0 e_t, 0]`, block :math:`g` of a permeability
        law weighted by :math:`\theta_g(\omega)` (``omega`` in rad/s).
        """
        block = np.concatenate([gamma0 * trace, np.zeros_like(trace)])
        if not self.section.mu_laws:
            return block
        theta = self._block_weights(omega)[0]
        return np.concatenate([block, *(t * block for t in theta)])

    def pairing_factor(self, omegas: np.ndarray) -> np.ndarray:
        """``factor hᵀ e`` is the reciprocity pairing ``(1/2) int (e x h) . n``, W.

        Of the full port: ``hᵀ e`` is the meshed face's, so the factor carries
        the section's ``images``.
        """
        factor = -0.5j * self.section.scale / (omegas[:, None] * scipy.constants.mu_0)
        return factor if self.section.images == 1 else self.section.images * factor

    # --- fields ---------------------------------------------------------------

    def full(self, x: np.ndarray) -> np.ndarray:
        """A full coefficient vector from free-DOF values (zeros elsewhere)."""
        out = np.zeros(self.space.ndof, complex)
        out[self.free] = x
        return out

    def _gridfunction(self, coeffs: np.ndarray) -> ngs.GridFunction:
        gf = ngs.GridFunction(self.space)
        gf.vec.FV().NumPy()[:] = coeffs
        return gf

    def evaluate(self, coeffs: np.ndarray, local: np.ndarray) -> np.ndarray:
        """``(E_u, E_v, E_n)`` at plane points; zero off the cross-section.

        Args:
            coeffs: Full coefficient vectors of ``(E_t, E_n)``, ``(m, ndof)``.
            local: Plane coordinates ``(n, 2)`` in local units.

        Returns:
            ``(m, n, 3)`` complex.
        """
        coeffs = np.atleast_2d(coeffs)
        mips = [self.mesh(float(x), float(y)) for x, y in np.asarray(local, float)]
        found = [i for i, mip in enumerate(mips) if mip.nr >= 0]
        out = np.zeros((len(coeffs), len(mips), 3), complex)
        gf = ngs.GridFunction(self.space)
        et, en = gf.components
        for j, c in enumerate(coeffs):
            gf.vec.FV().NumPy()[:] = c
            for i in found:
                out[j, i, :2] = et(mips[i])
                out[j, i, 2] = en(mips[i])
        return out

    def point_columns(self, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The field at plane points as a linear map of the full DOF vector.

        Args:
            local: Plane coordinates ``(n, 2)`` in local units.

        Returns:
            ``dofs (n, k)`` the DOF numbers of the element holding each point
            (padded with 0) and ``weights (n, 3, k)`` such that ``(E_u, E_v,
            E_n)`` at point ``p`` is ``weights[p] @ x[dofs[p]]``; zero off the
            cross-section.
        """
        points = np.asarray(local, float)
        mips = [self.mesh(float(x), float(y)) for x, y in points]
        owners = [
            list(self.space.GetDofNrs(ngs.ElementId(ngs.VOL, mip.nr)))
            if mip.nr >= 0
            else []
            for mip in mips
        ]
        width = max((len(d) for d in owners), default=0)
        dofs = np.zeros((len(mips), width), np.int64)
        weights = np.zeros((len(mips), 3, width), complex)
        gf = ngs.GridFunction(self.space)
        et, en = gf.components
        values = gf.vec.FV().NumPy()
        for i, (mip, element) in enumerate(zip(mips, owners, strict=True)):
            for j, dof in enumerate(element):
                if dof < 0:  # an unnumbered DOF of the element
                    continue
                dofs[i, j] = dof
                values[:] = 0.0
                values[dof] = 1.0
                weights[i, :2, j] = et(mip)
                weights[i, 2, j] = en(mip)
        return dofs, weights

    def point_gradients(self, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r"""The in-plane gradient of the field at plane points, per DOF.

        The companion of `point_columns` (same DOF numbers, same order): the
        field's first derivatives in the plane, in local units, as a linear map
        of the full DOF vector, and the section triangle holding each point.
        NGSolve returns the four values of :math:`\nabla E_t` as
        :math:`(\partial_u E_u,\ \partial_u E_v,\ \partial_v E_u,\ \partial_v E_v)`:
        the derivative direction runs slowest.

        Args:
            local: Plane coordinates ``(n, 2)`` in local units.

        Returns:
            ``grads (n, 3, 2, k)`` with ``grads[p, c, d] @ x[dofs[p]]`` the
            derivative of component ``c`` of :math:`(E_u, E_v, E_n)` along
            ``d`` (``u``, ``v``) at point ``p``, and ``elements (n,)`` the
            row of ``section.triangles`` holding it (-1 off the cross-section;
            NGSolve numbers the elements as the triangles were added).
        """
        points = np.asarray(local, float)
        mips = [self.mesh(float(x), float(y)) for x, y in points]
        owners = [
            list(self.space.GetDofNrs(ngs.ElementId(ngs.VOL, mip.nr)))
            if mip.nr >= 0
            else []
            for mip in mips
        ]
        width = max((len(d) for d in owners), default=0)
        grads = np.zeros((len(mips), 3, 2, width), complex)
        gf = ngs.GridFunction(self.space)
        et, en = gf.components
        values = gf.vec.FV().NumPy()
        for i, (mip, element) in enumerate(zip(mips, owners, strict=True)):
            for j, dof in enumerate(element):
                if dof < 0:  # an unnumbered DOF of the element
                    continue
                values[:] = 0.0
                values[dof] = 1.0
                grads[i, :2, :, j] = np.asarray(ngs.grad(et)(mip)).reshape(2, 2).T
                grads[i, 2, :, j] = ngs.grad(en)(mip)
        elements = np.array([mip.nr for mip in mips], np.int64)
        return grads, elements

    def magnetic_parts(
        self, coeffs: np.ndarray, local: np.ndarray, omega: complex | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""The two parts of the in-plane magnetic field at plane points.

        :math:`H_t = \frac{i}{\omega \mu_0 s} (h_n + \gamma h_t)` with
        :math:`h_n = R\, \nu_{tt} \nabla E_n` and :math:`h_t = R\, \nu_{tt}
        E_t` (Faraday under :math:`e^{+i\omega t}`, :math:`R a = a \times n`,
        :math:`s` the scale and :math:`\gamma` per local unit). Zero off the
        cross-section.

        Args:
            coeffs: Full coefficient vectors of ``(E_t, E_n)``, ``(m, ndof)``.
            local: Plane coordinates ``(n, 2)`` in local units.
            omega: Angular frequency, rad/s, where the permeability laws are
                read; ``None`` reads the stored ``nu_tt`` and raises on a
                section with permeability laws.

        Returns:
            ``h_n`` and ``h_t``, each ``(m, n, 2)`` complex in ``(u, v)``.
        """
        nu = self._nu_tt_for("magnetic_parts", omega)
        return self._magnetic_parts_of((nu,), coeffs, local)[0]

    def magnetic_part_pieces(
        self, coeffs: np.ndarray, local: np.ndarray
    ) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        r"""`magnetic_parts` of each piece of ``nu_tt`` (`nu_tt_pieces`).

        Piece 0 is the stored ``nu_tt``; the parts at :math:`\omega` are
        piece 0 plus :math:`\theta_g(\omega)` times piece :math:`1+g`
        (`mu_thetas`), unconjugated: :math:`H` is not conjugated.

        Returns:
            One ``(h_n, h_t)`` pair per piece, each ``(m, n, 2)``.
        """
        return self._magnetic_parts_of(self.nu_tt_pieces, coeffs, local)

    def _magnetic_parts_of(
        self,
        nus: Sequence[ngs.CoefficientFunction],
        coeffs: np.ndarray,
        local: np.ndarray,
    ) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        """`magnetic_parts` of each coefficient ``nu`` of ``nus``."""
        coeffs = np.atleast_2d(coeffs)
        mips = [self.mesh(float(x), float(y)) for x, y in np.asarray(local, float)]
        found = [i for i, mip in enumerate(mips) if mip.nr >= 0]
        gf = ngs.GridFunction(self.space)
        et, en = gf.components
        # R a = a x n = (a_v, -a_u) in the right-handed frame (u, v, n)
        rot = np.array([[0.0, 1.0], [-1.0, 0.0]])
        out = []
        for nu in nus:
            hn = np.zeros((len(coeffs), len(mips), 2), complex)
            ht = np.zeros_like(hn)
            cf_n, cf_t = nu * ngs.grad(en), nu * et
            for j, c in enumerate(coeffs):
                gf.vec.FV().NumPy()[:] = c
                for i in found:
                    hn[j, i] = cf_n(mips[i])
                    ht[j, i] = cf_t(mips[i])
            out.append((hn @ rot.T, ht @ rot.T))
        return tuple(out)

    def _nu_tt_for(self, what: str, omega: complex | None) -> ngs.CoefficientFunction:
        """``nu_tt_at(omega)``; without ``omega`` the stored one (no mu law)."""
        if omega is None:
            self._frozen(what)
            return self._coef["nu_tt"]
        return self.nu_tt_at(omega)

    def power(self, coeffs: np.ndarray, gamma: complex, omega: float) -> complex:
        """Complex power ``1/2 int (E x H*) . n dA`` through the port, W.

        Through the full port: ``images`` times the meshed face's, ``images``
        being 1 without symmetry planes. Over the triangles outside a
        perfectly matched layer: the field in the layer is not physical, so
        the 1 W of a mode does not depend on the layer's thickness or target
        reflection.

        Args:
            coeffs: Full coefficient vector of ``(E_t, E_n)`` (V/m).
            gamma: Propagation constant per local unit.
            omega: Angular frequency, rad/s.
        """
        et, en = self._gridfunction(coeffs).components
        a = ngs.grad(en) + gamma * et
        mu0 = scipy.constants.mu_0
        nu = self.nu_tt_at(omega)
        cf = self._coef["physical"] * (et * ngs.Conj(nu * a))
        value = ngs.Integrate(cf, self.mesh, order=quadrature.degree(self.order))
        value = complex(value)
        if self.section.images != 1:
            value *= self.section.images
        return 0.5 * self.section.scale * 1j / (omega * mu0) * value

    def pairing(self, coeffs: np.ndarray, gamma: complex, omega: float) -> complex:
        """Reciprocity pairing ``1/2 int (E x H) . n dA``, unconjugated, W.

        `power` without the conjugate: 1 W for a lossless 1 W mode of real
        phase; the normalization of a wave port's modal waves. Over the full
        port, as `power`.

        Args:
            coeffs: Full coefficient vector of ``(E_t, E_n)`` (V/m).
            gamma: Propagation constant per local unit.
            omega: Angular frequency, rad/s.
        """
        et, en = self._gridfunction(coeffs).components
        a = ngs.grad(en) + gamma * et
        mu0 = scipy.constants.mu_0
        cf = et * (self.nu_tt_at(omega) * a)
        value = ngs.Integrate(cf, self.mesh, order=quadrature.degree(self.order))
        value = complex(value)
        if self.section.images != 1:
            value *= self.section.images
        return -0.5j * self.section.scale / (omega * mu0) * value

    def gauge(
        self, coeffs: np.ndarray, gamma: complex, omega: complex | None = None
    ) -> complex:
        """Phase reference: ``int_Q t . (n_out x H) dA`` up to a factor.

        ``Q`` is the closed upper-right quadrant of the port's bounding box
        along its two largest global extents and ``t`` the in-plane part of
        (1, 1, 1); the factor is real and positive.

        ``omega`` (rad/s) is where the permeability laws are read; ``None``
        reads the stored ``nu_tt`` and raises on a section with permeability
        laws.
        """
        et, en = self._gridfunction(coeffs).components
        a = ngs.grad(en) + gamma * et
        inside = self._quadrant()
        t = self._gauge_direction()
        nu = self._nu_tt_for("gauge", omega)
        cf = inside * (t * (-1j * (nu * a)))
        return complex(
            ngs.Integrate(cf, self.mesh, order=quadrature.degree(self.order))
        )


def _combine_forms(reduction: Any, omega: complex, order: int) -> Any:
    r"""The forms of ``reduction`` at ``omega`` (``order`` 1), or their slopes (2).

    Piece 0 plus :math:`\theta_g` times piece :math:`1+g`: :math:`\bar\theta_g`
    for the two power forms, :math:`\theta_g` for the two gauge vectors. The
    stored arrays themselves (``None`` for the slopes) without permeability
    laws.
    """
    stored = reduction._g, reduction._t, reduction._ln, reduction._lt  # noqa: SLF001
    extra = reduction._extra  # noqa: SLF001
    if not extra:
        return stored if order == 1 else None
    space = reduction.space
    thetas = space.mu_thetas(omega) if order == 1 else space.mu_theta_slopes(omega)
    weights = [(np.conj(th), np.conj(th), th, th) for th in thetas]
    out = list(stored) if order == 1 else [0 * x for x in stored]
    for pieces, ws in zip(extra, weights, strict=True):
        for k, (piece, wk) in enumerate(zip(pieces, ws, strict=True)):
            out[k] = out[k] + complex(wk) * piece
    return tuple(out)


@dataclasses.dataclass(eq=False)
class SectionReduction:
    """A port mode's field basis, power and gauge on a fixed reduced basis.

    Attributes:
        space: The port mode problem.
        v: ``(n_free, m)`` the reduced basis of pencil vectors.
    """

    space: PortModeSpace
    v: np.ndarray

    def __post_init__(self) -> None:
        space, v = self.space, self.v
        m = v.shape[1]
        tangential = space.free < space.n_t
        w = np.zeros((len(space.free), 2 * m))
        w[tangential, :m] = v[tangential]
        w[~tangential, m:] = v[~tangential]
        self.w = w
        # every piece of nu_tt is projected once; a row combines them at its omega
        power = [(w.T @ (g @ w), w.T @ (t @ w)) for g, t in space.power_pieces]
        gauge = [(ln @ w, lt @ w) for ln, lt in space.gauge_pieces]
        self._g, self._t = power[0]
        self._ln, self._lt = gauge[0]
        self._extra = tuple(
            (*power[1 + g], *gauge[1 + g]) for g in range(len(power) - 1)
        )
        # coordinate k of the field is pencil coordinate `source[k]`, over
        # gamma where `tangential`
        self.source = np.concatenate([np.arange(m), np.arange(m)])
        self.tangential = np.arange(2 * m) < m

    def forms(
        self, omega: complex
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r"""The power forms ``G`` and ``T`` and the gauge ``l_n`` and ``l_t``.

        On the field coordinates (:math:`w^T G w` and so on), each permeability
        law read at ``omega`` (rad/s): the power forms take
        :math:`\bar\theta_g`, the gauge :math:`\theta_g`. The stored arrays
        themselves without permeability laws.
        """
        return _combine_forms(self, omega, 1)

    def form_slopes(
        self, omega: complex
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        r"""The :math:`\omega`-derivatives of `forms` (per rad/s).

        :math:`\sum_g\bar\theta_g' G_g` and the same for ``T``,
        :math:`\sum_g\theta_g' l_g` for the gauge; ``None`` without
        permeability laws.
        """
        return _combine_forms(self, omega, 2)

    def coords(self, y: np.ndarray, gamma: complex) -> np.ndarray:
        """The field's coordinates ``(y / gamma, y)`` of a pencil vector's."""
        return np.concatenate([y / gamma, y])

    def power(self, z: np.ndarray, gamma: complex, omega: complex) -> complex:
        r"""Complex power through the port, W (`PortModeSpace.power`).

        ``omega`` may be complex: :math:`H^*` carries :math:`1/\omega^*`.
        """
        g, t, _, _ = self.forms(omega)
        return (
            0.5
            * self.space.section.scale
            * 1j
            / (np.conj(omega) * scipy.constants.mu_0)
            * (z @ (g @ z.conj()) + gamma.conjugate() * (z @ (t @ z.conj())))
        )

    def gauge(self, z: np.ndarray, gamma: complex, omega: complex) -> complex:
        """Phase reference (`PortModeSpace.gauge`)."""
        _, _, ln, lt = self.forms(omega)
        return -1j * (ln @ z + gamma * (lt @ z))


@dataclasses.dataclass(eq=False)
class FullReduction:
    """`SectionReduction`'s protocol on the whole free-DOF vector, no reduced basis.

    The coordinates are the field's own ``(E_t, E_n)`` on the free DOFs, so
    the forms are the space's sparse matrices and a cotangent may point
    anywhere in the space: a backward pass that pulls a normalization back
    to the pencil vector needs that, since a reduced basis (one column for a
    lossless mode) holds only part of the directions the field can move.

    Attributes:
        space: The port mode problem.
    """

    space: PortModeSpace

    def __post_init__(self) -> None:
        space = self.space
        n = len(space.free)
        self.w = sp.identity(n, format="csr")
        (self._g, self._t), *power = space.power_pieces
        (self._ln, self._lt), *gauge = space.gauge_pieces
        self._extra = tuple((*p, *q) for p, q in zip(power, gauge, strict=True))
        self.source = np.arange(n)
        self.tangential = space.free < space.n_t

    def forms(self, omega: complex) -> tuple[Any, Any, np.ndarray, np.ndarray]:
        """The sparse power forms ``G``, ``T`` and the gauge ``l_n``, ``l_t``.

        Each permeability law read at ``omega`` (`SectionReduction.forms`).
        """
        return _combine_forms(self, omega, 1)

    def form_slopes(
        self, omega: complex
    ) -> tuple[Any, Any, np.ndarray, np.ndarray] | None:
        r"""The :math:`\omega`-derivatives of `forms` (as `SectionReduction`)."""
        return _combine_forms(self, omega, 2)

    def coords(self, y: np.ndarray, gamma: complex) -> np.ndarray:
        """The field ``(y_t / gamma, y_n)`` of a pencil vector."""
        return np.where(self.tangential, y / gamma, y)

    def power(self, z: np.ndarray, gamma: complex, omega: complex) -> complex:
        """Complex power through the port, W (`SectionReduction.power`)."""
        g, t, _, _ = self.forms(omega)
        return (
            0.5
            * self.space.section.scale
            * 1j
            / (np.conj(omega) * scipy.constants.mu_0)
            * (z @ (g @ z.conj()) + gamma.conjugate() * (z @ (t @ z.conj())))
        )

    def gauge(self, z: np.ndarray, gamma: complex, omega: complex) -> complex:
        """Phase reference (`PortModeSpace.gauge`)."""
        _, _, ln, lt = self.forms(omega)
        return -1j * (ln @ z + gamma * (lt @ z))


def _build_mesh(section: PortSection) -> ngs.Mesh:
    m = ngm.Mesh(dim=2)  # ty: ignore[unresolved-attribute]
    pts = np.zeros((len(section.points), 3))
    pts[:, :2] = section.points
    m.AddPoints(pts)
    m.Add(ngm.FaceDescriptor(surfnr=1, domin=1, domout=0, bc=1))  # ty: ignore[unresolved-attribute]
    m.SetMaterial(1, "port")
    m.AddElements(dim=2, index=1, data=section.triangles, base=0)
    m.SetBCName(0, "pec")
    for edge in section.pec_edges:
        m.Add(ngm.Element1D([int(edge[0]) + 1, int(edge[1]) + 1], index=1))  # ty: ignore[unresolved-attribute]
    groups = _admittance_groups(section)
    for g, (_, edges) in enumerate(groups):
        m.SetBCName(g + 1, f"absorbing{g}")
        for edge in edges:
            m.Add(ngm.Element1D([int(edge[0]) + 1, int(edge[1]) + 1], index=g + 2))  # ty: ignore[unresolved-attribute]
    first = len(groups) + 1
    for g in range(len(section.impedance_terms)):
        m.SetBCName(first + g, f"impedance{g}")
        mask = section.impedance_group == g
        for edge in section.impedance_edges[mask]:
            m.Add(
                ngm.Element1D(  # ty: ignore[unresolved-attribute]
                    [int(edge[0]) + 1, int(edge[1]) + 1], index=first + g + 1
                )
            )
    first += len(section.impedance_terms)
    for g in range(len(section.laws)):
        m.SetBCName(first + g, f"law{g}")
        if section.absorbing_law is None:
            continue
        for edge in section.absorbing_edges[section.absorbing_law == g]:
            m.Add(
                ngm.Element1D(  # ty: ignore[unresolved-attribute]
                    [int(edge[0]) + 1, int(edge[1]) + 1], index=first + g + 1
                )
            )
    first += len(section.laws)
    for g in range(len(section.mu_laws)):
        m.SetBCName(first + g, f"mulaw{g}")
        if section.absorbing_mu_law is None:
            continue
        for edge in section.absorbing_edges[section.absorbing_mu_law == g]:
            m.Add(
                ngm.Element1D(  # ty: ignore[unresolved-attribute]
                    [int(edge[0]) + 1, int(edge[1]) + 1], index=first + g + 1
                )
            )
    return ngs.Mesh(m)


def _edge_fill(mesh: ngs.Mesh, section: PortSection) -> ngs.CoefficientFunction:
    """The sheet fields' fill per impedance edge (1 without a sheet field)."""
    if section.impedance_fill is None or (section.impedance_fill == 1.0).all():
        return ngs.CF(1.0)
    fill = {
        (int(min(a, b)), int(max(a, b))): float(w)
        for (a, b), w in zip(
            section.impedance_edges, section.impedance_fill, strict=True
        )
    }
    space = ngs.SurfaceL2(mesh, order=0)
    gf = ngs.GridFunction(space)
    values = gf.vec.FV().NumPy()
    values[:] = 1.0
    for el in mesh.Elements(ngs.BND):
        a, b = sorted(v.nr for v in el.vertices)
        if (a, b) in fill:
            values[space.GetDofNrs(el)[0]] = fill[a, b]
    return gf


def _admittance_groups(
    section: PortSection,
) -> list[tuple[tuple[float, float], np.ndarray]]:
    """The absorbing edges grouped by their ``(Y_tau, Y_n)``.

    Not those beside a law triangle, of permittivity or permeability: each
    law's own edge piece holds them.
    """
    keep = np.ones(len(section.absorbing_edges), bool)
    if section.absorbing_law is not None:
        keep = section.absorbing_law < 0
    if section.absorbing_mu_law is not None:
        keep &= section.absorbing_mu_law < 0
    values, inverse = np.unique(
        section.absorbing_admittance[keep].reshape(-1, 2), axis=0, return_inverse=True
    )
    edges = section.absorbing_edges[keep]
    return [
        ((float(v[0]), float(v[1])), edges[inverse.ravel() == g])
        for g, v in enumerate(values)
    ]


def _p0(mesh: ngs.Mesh, values: np.ndarray) -> ngs.CoefficientFunction:
    """A piecewise-constant coefficient, one value per element (mesh order)."""
    values = np.asarray(values)
    if np.abs(values - values[0]).max() <= 1e-14 * max(np.abs(values).max(), 1.0):
        return ngs.CF(complex(values[0]))
    gf = ngs.GridFunction(ngs.L2(mesh, order=0, complex=True))
    gf.vec.FV().NumPy()[:] = values
    return gf


def _coefficients(
    mesh: ngs.Mesh, s: PortSection, bend_u: ngs.Parameter | None = None
) -> dict[str, ngs.CoefficientFunction]:
    def matrix(t: np.ndarray) -> ngs.CoefficientFunction:
        parts = [_p0(mesh, t[:, i, j]) for i in (0, 1) for j in (0, 1)]
        return ngs.CF(tuple(parts), dims=(2, 2))

    groups = _admittance_groups(s)
    y_tau, y_n = (
        mesh.BoundaryCF(
            {f"absorbing{g}": v[k] for g, (v, _) in enumerate(groups)},
            default=ngs.CF(0.0),
        )
        for k in (0, 1)
    )
    out = {
        "eps_tt": matrix(s.eps_tt),
        "eps_nn": _p0(mesh, s.eps_nn),
        "nu_tt": matrix(s.nu_tt),
        "nu_nn": _p0(mesh, s.nu_nn),
        "sigma_tt": matrix(s.sigma_tt.astype(complex)),
        "sigma_nn": _p0(mesh, s.sigma_nn.astype(complex)),
        "Y_tau": y_tau,
        "Y_n": y_n,
        "physical": ngs.CF(1.0),
    }
    layered = s.stretch is not None and s.layer is not None
    if layered:
        layer = np.asarray(s.layer).astype(float)
        out["physical"] = _p0(mesh, 1.0 - layer)
        out["layer"] = _p0(mesh, layer)
        out["eps_bg_tt"] = matrix(s.eps_tt.real.astype(complex))
        out["eps_bg_nn"] = _p0(mesh, s.eps_nn.real.astype(complex))
    elif s.bend is None:
        return out
    q, w, h = _section_congruence(s, bend_u)
    # the congruence $\det J\,J^{-1}C J^{-1}$ of the stretch, restricted to the
    # section: $Q = (F J^{-1} F^\mathsf{T})_{tt}$, $w = \det J$ and the bend's
    # factor $h$ (`_section_congruence`); a tilted in-plane tensor does not
    # commute with $\Lambda_{tt}$, so the one-sided product is wrong for it
    hw = w if h is None else h * w
    w_h = w if h is None else w / h
    for name in ("eps_tt", "sigma_tt"):
        out[name] = (hw * q) * out[name] * q
    for name in ("eps_nn", "sigma_nn"):
        out[name] = w_h * out[name]
    # the metric of a law's susceptibility, the same as of eps: the
    # congruence of an isotropic coefficient is $(\Lambda_{tt}, \Lambda_{nn})$
    out["law_tt"], out["law_nn"] = hw * (q * q), w_h
    # a law along one principal axis has the projector between the two Q
    out["law_q"], out["law_hw"] = q, hw
    # n x H of the stretched medium: with $Ra = a\times n$, the section's
    # $R^\mathsf{T}(\mu'_{tt})^{-1}R$, $\mu'_{tt} = h w\,Q\mu_{tt}Q$, is
    # $(w/h)\,Q\,\nu_{tt}Q$ in the rotated $\nu_{tt}$ the section stores
    # ($\det Q = 1/w$, $R^\mathsf{T}Q^{-1}R = Q/\det Q$)
    out["nu_tt"] = (w_h * q) * out["nu_tt"] * q
    out["nu_nn"] = out["nu_nn"] / w_h
    # the same factors on an isotropic $\nu$ (a permeability law's shift)
    out["mu_law_tt"], out["mu_law_nn"] = w_h * (q * q), 1 / w_h
    return out


def _section_congruence(
    s: PortSection, bend_u: ngs.Parameter | None = None
) -> tuple[
    ngs.CoefficientFunction, ngs.CoefficientFunction, ngs.CoefficientFunction | None
]:
    r"""The section's congruence factors :math:`Q`, :math:`w` and the bend's :math:`h`.

    :math:`Q = (F J^{-1} F^\mathsf{T})_{tt}` (2x2, symmetric) with :math:`F`
    the frame's rows and :math:`J = \operatorname{diag}(s)` the stretch at
    the global position of each plane point (the identity without a layer),
    :math:`w = \det J`, and :math:`h` the bend's factor
    (`_bend_factor`; ``None`` without a bend). A port normal across every
    stretch axis it meets (checked when the model is built) has :math:`s_n =
    1`, so :math:`w = \det J_{tt}` and the section's blocks are
    :math:`\varepsilon'_{tt} = h w\,Q\varepsilon_{tt}Q`,
    :math:`\varepsilon'_{nn} = (w/h)\varepsilon_{nn}`. ``bend_u`` is the
    parameter :math:`1/R` of the bend, per local unit.
    """
    f = s.frame
    if s.stretch is None or s.layer is None:
        q = ngs.CF((1, 0, 0, 1), dims=(2, 2))
        w = ngs.CF(1.0)
    else:
        glob = tuple(s.origin[k] + ngs.x * f[0, k] + ngs.y * f[1, k] for k in range(3))
        sx, sy, sz = stretch_factors(s.stretch, s.scale, coords=glob)
        inv = (1 / sx, 1 / sy, 1 / sz)

        def entry(a: int, b: int) -> ngs.CoefficientFunction:
            terms = [
                float(f[a, i] * f[b, i]) * inv[i]
                for i in range(3)
                if abs(f[a, i] * f[b, i]) > 0
            ]
            return sum(terms[1:], terms[0]) if terms else ngs.CF(0.0)

        q = ngs.CF(tuple(entry(a, b) for a in (0, 1) for b in (0, 1)), dims=(2, 2))
        w = sx * sy * sz
    return q, w, None if s.bend is None else _bend_factor(s, bend_u)


def _bend_factor(
    s: PortSection, bend_u: ngs.Parameter | None
) -> ngs.CoefficientFunction:
    r"""The bend's :math:`h = 1 + \tilde\xi/R` on the section's plane points.

    :math:`\tilde\xi` is the distance from the reference arc along
    ``outward`` in the stretched coordinate: a layer's complex shift along a
    stretch axis enters through that axis' component of ``outward``, so a
    guided mode sees the real :math:`h` and the layer a complex one that
    keeps :math:`\mathrm{Re}\,h` the physical value.
    """
    bend, f = s.bend, s.frame
    assert bend is not None  # noqa: S101 - callers check
    u = ngs.Parameter(s.scale / bend.radius) if bend_u is None else bend_u
    xi = bend.outward[0] * ngs.x + bend.outward[1] * ngs.y - bend.offset
    if s.stretch is not None and s.layer is not None:
        glob = tuple(s.origin[k] + ngs.x * f[0, k] + ngs.y * f[1, k] for k in range(3))
        outward = np.asarray(bend.outward) @ f[:2]
        for side in s.stretch.layers.sides:
            if abs(outward[side.axis]) < 1e-12:
                continue
            smax = s.stretch.stretch_maximum(side)
            d = side.thickness / s.scale
            depth = side.sign * (glob[side.axis] - side.face / s.scale)
            shift = ngs.IfPos(depth, smax * d / 3 * (depth / d) ** 3, 0.0)
            xi = xi - 1j * float(outward[side.axis]) * side.sign * shift
    return 1 + xi * u
