r"""The 1D port mode problem of a line port on NGSolve: mesh, space and pencil.

A line port of a 2D mesh carries a mode :math:`u(t)\,e^{-\gamma s}`, ``s``
the distance along the inward normal and ``t`` the coordinate along the line,
with :math:`u = E_z` or :math:`u = H_z` by polarization. In H1 elements on
the line's own 1D mesh it solves

.. math::

    (w u', v') - k_0^2 (m u, v) + \sum_\text{ends} i k_0 Y u v
    = \gamma^2 (w u, v),

with :math:`w = \mu_r^{-1}`, :math:`m = \varepsilon_r` for Ez and
:math:`w = \varepsilon_r^{-1}`, :math:`m = \mu_r` for Hz. A PEC end is
:math:`u = 0` in Ez and natural in Hz; a PMC end the reverse; an absorbing
end adds the point term with :math:`Y = \sqrt{\varepsilon_r/\mu_r}` (Ez) or
:math:`\sqrt{\mu_r/\varepsilon_r}` (Hz), real parts of the segment at the end.

The pencil is affine as `gfem._engine.port_mode.Pencil`: matrices times 1,
:math:`-k_0^2`, :math:`ik_0`, then further scalars. In Ez the conductivity
:math:`-i\sigma/(\omega\varepsilon_0)` enters the :math:`ik_0` piece and a
law's susceptibility its own :math:`-k_0^2\chi(\omega)` piece, as a law
blend's high-frequency limit sits in the mass and each susceptibility part of
its density in a piece of its own, the part's coefficient per segment times
:math:`-k_0^2X_p(\omega)`. In Hz the
weight :math:`w` itself depends on the frequency where the permittivity does
(conductivity or a law): each such group of segments gets the pieces
:math:`\int u'v'` (in ``A``) and :math:`\int uv` (in ``B``) with the scalar
:math:`1/\varepsilon_r(\omega)`. An absorbing end beside a law gets its own
point piece with the scalar :math:`ik_0 Y(\omega)`. Coordinates are in the
mesh file's unit, so :math:`k_0` is per local unit.

A bent line (`gfem.Bend` along the line) is the body of revolution about the
axis a distance :math:`R` behind the reference arc, with :math:`h = 1 + \xi/R`
and :math:`\xi` the distance from the arc along the line:

.. math::

    (h w u', v') - k_0^2 (h m u, v) + \ldots = \gamma^2 ((w/h) u, v).

The stiffness, the mass and the conductivity and law pieces carry :math:`h`,
the ``B`` weight :math:`w/h`, so every reader of the ``B`` coefficients (the
pairing, the power, the gauge) follows it. The natural end condition
:math:`h w u' = 0` is :math:`u' = 0`, so PEC and PMC ends are unchanged.
:math:`h = 1 + u\xi` with :math:`u = s/R` an ``ngs.Parameter``, so the radius
derivative reuses the assembly (`LineModeSpace.bend_pencil`).
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

import netgen.meshing as ngm
import ngsolve as ngs
import numpy as np
import scipy.constants
import scipy.sparse as sp

from gfem._engine import points as grid_points
from gfem._engine import quadrature
from gfem._engine.dispersion import BlendRegion, blend_mass, blend_parts, susceptibility
from gfem._engine.port_mode import (
    BlendPartScalar,
    LawEdgeScalar,
    LawScalar,
    Pencil,
    PencilScalar,
    PortModeSpace,
    admittance,
    omega_of,
    susceptibility_series,
)
from gfem._engine.runtime import serial_spaces
from gfem._engine.taylor import Taylor
from gfem._linalg.base import free_mask
from gfem._line_section import LineSection, _has_law
from gfem._port_section import PortSection
from gfem.problems import Polarization

Z0 = scipy.constants.mu_0 * scipy.constants.c  # vacuum wave impedance, ohm

#: Per polarization: which end condition is essential, the field's name and
#: unit, and the vacuum constant of its power (``mu0`` for Ez, ``eps0`` for Hz).
_POLARIZATION = {
    "Ez": ("pec", "Ez", "V/m", scipy.constants.mu_0),
    "Hz": ("pmc", "Hz", "A/m", scipy.constants.epsilon_0),
}


def mode_space(
    section: PortSection | LineSection,
    order: int,
    polarization: Polarization | None = None,
) -> ModeSpace:
    """The discrete port mode problem of a section: planar, or a line's.

    Raises:
        ValueError: A line section without a polarization.
    """
    if isinstance(section, LineSection):
        if polarization is None:
            raise ValueError(
                f"WavePort {section.port.name!r} is a line port: its mode needs "
                'a polarization, "Ez" or "Hz".'
            )
        return LineModeSpace(section, order, polarization)
    return PortModeSpace(section, order)


@dataclasses.dataclass(frozen=True, eq=False)
class GridPoints:
    r"""A layer grid's quadrature points on the line.

    Attributes:
        region: The region's name.
        ends: The blend's ends.
        dofs: The points as degrees of freedom of the rule space, element by
            element in rule order.
        rho: The density :math:`\rho_q` at each point.
        law: Whether an end is a permittivity law.
        index: ``(points, 4)`` the pixels the bilinear map reads at each point.
        weight: ``(points, 4)`` their weights, so that
            :math:`\rho_q = \sum_k w_{qk}\rho_{i_{qk}}`.
        n_pixels: The grid's pixel count.
    """

    region: str
    ends: Any
    dofs: np.ndarray
    rho: np.ndarray
    law: bool
    index: np.ndarray
    weight: np.ndarray
    n_pixels: int

    def to_pixels(self, per_point: np.ndarray) -> np.ndarray:
        r"""The pixel cotangents :math:`P^\mathsf{T} c` of per-point ones."""
        per_point = np.asarray(per_point)
        out = np.zeros(self.n_pixels, dtype=per_point.dtype)
        np.add.at(out, self.index.ravel(), (per_point[:, None] * self.weight).ravel())
        return out

    def permittivity_slope(self) -> np.ndarray:
        r"""The slope :math:`\mathrm{d}\varepsilon_r/\mathrm{d}\rho` of the limit."""
        if self.law:
            br = BlendRegion(
                self.region, self.ends, np.ones(len(self.rho), bool), self.rho
            )
            return blend_mass(br)[1].astype(complex)
        return grid_points.constant_permittivity(self.ends, self.rho)[1]

    def parts(self) -> list:
        r"""The law ends' susceptibility parts (:math:`c_p`, :math:`\mathrm{d}c_p`)."""
        return self.permittivity()[1]

    def other_slope(self, name: str, default: float) -> np.ndarray:
        r""":math:`\mathrm{d}p/\mathrm{d}\rho` of property ``name`` at the points."""
        return grid_points.other(self.ends, name, self.rho, default)[1]

    def permittivity(self) -> tuple[np.ndarray, list]:
        """The permittivity at the points (a law end: its limit) and its parts."""
        if self.law:
            br = BlendRegion(
                self.region, self.ends, np.ones(len(self.rho), bool), self.rho
            )
            return blend_mass(br)[0].astype(complex), blend_parts(br)
        return grid_points.constant_permittivity(self.ends, self.rho)[0], []

    def other(self, name: str, default: float) -> np.ndarray:
        """Property ``name`` of the blend at the points."""
        return grid_points.other(self.ends, name, self.rho, default)[0]


@dataclasses.dataclass(frozen=True, eq=False)
class GridSlopes:
    r"""The derivatives of a grid's coefficients by its density, at its points.

    Attributes:
        w: :math:`\mathrm{d}w/\mathrm{d}\rho` of the weight (:math:`\mu_r^{-1}`
            in Ez, :math:`\varepsilon_r^{-1}` in Hz).
        mass: The mass coefficient's (:math:`\varepsilon_r` or :math:`\mu_r`).
        sigma: The Ez conductivity piece's; zero in Hz.
        parts: By part name, :math:`\mathrm{d}c_p/\mathrm{d}\rho` of a law
            end's susceptibility parts.
    """

    w: np.ndarray
    mass: np.ndarray
    sigma: np.ndarray
    parts: dict[str, np.ndarray]


@dataclasses.dataclass(frozen=True, eq=False)
class LineItem:
    r"""One form of the pencil as a per-segment coefficient times a 1D integral.

    Every line form is :math:`\int_e c_e\,(\cdot)` with a constant :math:`c_e`
    on each affine segment, so a stiffness form scales as :math:`1/L_e` with
    the segment's length and a mass form as :math:`L_e`.

    Attributes:
        slot: The pencil slot whose scalar :math:`\theta_j` multiplies the form.
        side: ``"A"`` or ``"B"``, the pencil matrix the form belongs to.
        kind: ``"stiffness"`` (:math:`\int u'v'`) or ``"mass"`` (:math:`\int uv`).
        values: ``(n_seg,)`` the coefficient :math:`c_e` on each section segment.
    """

    slot: int
    side: str
    kind: str
    values: np.ndarray


@dataclasses.dataclass(frozen=True)
class InverseEpsScalar:
    r""":math:`1/\varepsilon_r(\omega)` of a group of Hz segments.

    Attributes:
        eps: The relative permittivity (eps_inf beside a law).
        sigma: The conductivity, S/m.
        law: The permittivity law, or ``None``.
        scale: The local unit in metres.
    """

    eps: complex
    sigma: float
    law: Any
    scale: float

    def __call__(self, k0: float) -> complex:
        """The value at wavenumber ``k0`` (per local unit)."""
        omega = omega_of(k0, self.scale)
        value = self.eps - 1j * self.sigma / (omega * scipy.constants.epsilon_0)
        if self.law is not None:
            value += susceptibility(self.law, omega)
        return 1 / value

    def taylor(self, k0: float) -> np.ndarray:
        r""":math:`\theta^{(n)}(k_0)/n!` for :math:`n \le 3` along real ``k0``."""
        omega = Taylor.variable(k0) * (scipy.constants.c / self.scale)
        value = self.eps - omega.reciprocal() * (
            1j * self.sigma / scipy.constants.epsilon_0
        )
        if self.law is not None:
            value = value + susceptibility_series(self.law, self.scale, k0)
        return value.reciprocal().c


class LineModeSpace:
    """The discrete port mode problem of one `LineSection`.

    The space protocol of `gfem._engine.port_mode.PortModeSpace` that the port
    mode sweep and the driven couplings read, for a scalar mode.

    Attributes:
        section: The line's cross-section.
        order: H1 element order.
        polarization: ``"Ez"`` or ``"Hz"``.
        quantity: The mode field's name, ``"Ez"`` or ``"Hz"``.
        unit: Its unit, ``"V/m"`` or ``"A/m"``.
        mesh: The 1D NGSolve mesh in the line's coordinate ``t``; vertex ``k``
            is node ``k`` of the section.
        element_segment: The section segment of each NGSolve element.
        space: The H1 space.
        free: Indices of the free (non-Dirichlet) DOFs.
        pencil: The affine pieces of ``A`` and ``B``.
    """

    def __init__(
        self, section: LineSection, order: int, polarization: Polarization
    ) -> None:
        """Build the mesh and space and assemble the pencil."""
        if polarization not in _POLARIZATION:
            raise ValueError(f"Unknown polarization {polarization!r}.")
        if polarization == "Hz" and section.blends:
            raise NotImplementedError(
                f"WavePort {section.port.name!r}: region {section.blends[0][0]!r} "
                "beside the port's line is a density blend with a "
                "permittivity-law end, so its permittivity depends on the "
                "frequency element by element, which an Hz line port does not "
                "take (the Hz mode reads the inverse permittivity, which the "
                "blend does not make affine). Give the region a gfem.Material, "
                'or solve the Ez polarization (PortMode(..., polarization="Ez")).'
            )
        if polarization == "Hz" and section.law_grids:
            region = section.grids[section.law_grids[0]][0]
            raise NotImplementedError(
                f"WavePort {section.port.name!r}: region {region!r} beside the "
                "port's line is a layer-grid design with a permittivity-law end, "
                "so its permittivity depends on the frequency point by point, "
                "which an Hz line port does not take (the Hz mode reads the "
                "inverse permittivity, which the blend does not make affine). "
                "Give the region constant ends, or solve the Ez polarization "
                '(PortMode(..., polarization="Ez")).'
            )
        if polarization == "Hz":
            for g, (region, _field) in enumerate(section.grids):
                ends = section.grid_ends(g)
                if any(n == "conductivity" and (a or b) for n, a, b in ends.others):
                    raise NotImplementedError(
                        f"WavePort {section.port.name!r}: region {region!r} beside "
                        "the port's line is a layer-grid design with a "
                        "conductivity, so its permittivity depends on the "
                        "frequency point by point, which an Hz line port does not "
                        "take (the Hz mode reads the inverse permittivity, which "
                        "the conductivity does not make affine). Give the region "
                        "a gfem.Material, or solve the Ez polarization "
                        '(PortMode(..., polarization="Ez")).'
                    )
        self.section = section
        self.order = order
        self.polarization = polarization
        essential, self.quantity, self.unit, vacuum = _POLARIZATION[polarization]
        # Every power and pairing divides by it: dividing by the section's
        # images makes them the full line's, `images` times the meshed ones.
        self._vacuum = vacuum if section.images == 1 else vacuum / section.images
        self.mesh, self.element_segment = _build_mesh(section, essential)
        with serial_spaces():
            self.space = ngs.H1(
                self.mesh, order=order, complex=True, dirichlet="essential"
            )
        self.free = np.flatnonzero(free_mask(self.space.FreeDofs(), self.space.ndof))
        #: ``scale / R`` of a bent section, an ``ngs.Parameter``; ``None`` if straight.
        self.bend_u: ngs.Parameter | None = None
        if section.bend is not None:
            if section.grids:
                raise NotImplementedError(
                    f"WavePort {section.port.name!r}: region "
                    f"{section.grids[0][0]!r} beside the bent line port is a "
                    "layer-grid design, whose density is read per quadrature "
                    "point with no bend metric in this version. Give the region "
                    "a gfem.Material or a per-element field."
                )
            self.bend_u = ngs.Parameter(section.scale / section.bend.radius)
        self._points = self._grid_points()
        self._blend_slot: dict[tuple[int, str], int] = {}
        self._grid_slot: dict[tuple[int, str], int] = {}
        self.form_items: list[LineItem] = []
        self.pencil, self._b_weights, self._b_values = self._assemble()

    def __reduce__(
        self,
    ) -> tuple[type[LineModeSpace], tuple[LineSection, int, Polarization]]:
        """Pickle as the section, order and polarization, rebuilt on load."""
        return (LineModeSpace, (self.section, self.order, self.polarization))

    # --- assembly -------------------------------------------------------------

    def _grid_points(self) -> list[GridPoints]:
        r"""The quadrature points of each layer grid, and its density there.

        The rule is the pinned one of degree :math:`2p`, whose points are the
        degrees of freedom of an ``IntegrationRuleSpace`` of order :math:`p`:
        a coefficient on it assembles as the analytic one would. The density
        is the bilinear map of the pixels at the points (metres).
        """
        s = self.section
        self._rule_space = None
        self._per_cell = 1
        if not s.grids:
            return []
        from gfem.design import _bilinear  # lazy: no design at import

        n_el = len(self.element_segment)
        irs = ngs.comp.IntegrationRuleSpace(self.mesh, order=self.order, complex=False)
        self._rule_space = ngs.comp.IntegrationRuleSpace(
            self.mesh, order=self.order, complex=True
        )
        self._per_cell = irs.ndof // n_el
        n_rule = len(
            ngs.IntegrationRule(ngs.ET.SEGM, quadrature.degree(self.order)).points
        )
        if irs.ndof != n_el * n_rule:  # pragma: no cover - guards NGSolve's layout
            raise RuntimeError(
                "the rule space does not hold one degree of freedom per point of "
                f"the pinned rule ({irs.ndof} dofs for {n_el} elements of "
                f"{n_rule} points)."
            )
        gf = ngs.GridFunction(irs)
        gf.Set(ngs.x)
        t = np.array(gf.vec.FV().NumPy())
        out = []
        for g, (region, field) in enumerate(s.grids):
            ends = s.grid_ends(g)
            geometry = ends.pixels
            assert geometry is not None  # noqa: S101 - a grid holds its geometry
            elements = np.flatnonzero(
                np.asarray(s.grid_index)[self.element_segment] == g
            )
            dofs = (
                elements[:, None] * self._per_cell + np.arange(self._per_cell)
            ).ravel()
            index, weight = _bilinear(
                s.to_global(t[dofs]),
                np.asarray(geometry.origin),
                geometry.pitch,
                geometry.shape,
                geometry.periodic,
            )
            pixels = np.asarray(field.blend, dtype=float).ravel()
            rho = (pixels[index] * weight).sum(axis=1)
            out.append(
                GridPoints(
                    region,
                    ends,
                    dofs,
                    rho,
                    _has_law(ends),
                    index,
                    weight,
                    pixels.size,
                )
            )
        return out

    def _coefficients(
        self, grid: GridPoints, *, ez: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One grid's weight, mass and conductivity coefficients at its points."""
        eps_q = grid.permittivity()[0]
        mu_q = np.asarray(grid.other("mu_r", 1.0), complex)
        if ez:
            sigma = np.real(grid.other("conductivity", 0.0))
            return 1 / mu_q, eps_q, Z0 * self.section.scale * sigma
        return 1 / eps_q, mu_q, np.zeros(len(eps_q))

    def weight_at(self, g: int, rho: np.ndarray) -> np.ndarray:
        r"""The weight :math:`w` of grid ``g`` where its density is ``rho``.

        For points other than the line's own rule's: the driven Robin term
        reads the weight at the points of the 2D mesh's boundary rule.
        """
        grid = dataclasses.replace(self._points[g], rho=np.asarray(rho, float))
        return self._coefficients(grid, ez=self.polarization == "Ez")[0]

    def _grid_values(self, *, ez: bool) -> tuple[dict, dict, dict]:
        r"""The weight, mass and conductivity coefficients at each grid's points.

        Ez: :math:`\mu_r^{-1}`, :math:`\varepsilon_r` (a law end's limit) and
        :math:`Z_0\sigma` per local unit; Hz: :math:`\varepsilon_r^{-1}` and
        :math:`\mu_r` (no conductivity).
        """
        w_q: dict[int, np.ndarray] = {}
        m_q: dict[int, np.ndarray] = {}
        sigma_q: dict[int, np.ndarray] = {}
        for g, grid in enumerate(self._points):
            w_q[g], m_q[g], sigma_q[g] = self._coefficients(grid, ez=ez)
        return w_q, m_q, sigma_q

    @property
    def grid_points(self) -> list[GridPoints]:
        """The layer grids' quadrature points, in the section's grid order."""
        return self._points

    def grid_slopes(self, g: int) -> GridSlopes:
        r"""The derivatives of grid ``g``'s coefficients by its density, per point."""
        grid = self._points[g]
        eps, d_eps = grid.permittivity()[0], grid.permittivity_slope()
        mu = np.asarray(grid.other("mu_r", 1.0), complex)
        d_mu = grid.other_slope("mu_r", 0.0)
        parts = {part.name: np.asarray(part.dc) for part in grid.parts()}
        if self.polarization == "Ez":
            sigma = (
                Z0 * self.section.scale * np.real(grid.other_slope("conductivity", 0.0))
            )
            return GridSlopes(-d_mu / mu**2, d_eps, sigma, parts)
        return GridSlopes(-d_eps / eps**2, d_mu, np.zeros(len(eps)), parts)

    def blend_slot(self, b: int, name: str) -> int:
        """The pencil slot of susceptibility part ``name`` of law blend ``b``."""
        return self._blend_slot[b, name]

    def grid_slot(self, g: int, name: str) -> int:
        """The pencil slot of susceptibility part ``name`` of grid ``g``."""
        return self._grid_slot[g, name]

    def _cf(self, values: np.ndarray, at_points: dict[int, np.ndarray] | None = None):
        """A per-segment coefficient, with per-point values on the layer grids.

        ``at_points`` maps a grid's index to its values at its points; a grid
        left out keeps the segment's value. Without grids, `_p0`.
        """
        if self._rule_space is None:
            return self._p0(values)
        v = np.repeat(np.asarray(values, complex)[self.element_segment], self._per_cell)
        for g, vals in (at_points or {}).items():
            v[self._points[g].dofs] = vals
        gf = ngs.GridFunction(self._rule_space)
        gf.vec.FV().NumPy()[:] = v
        return gf

    def _p0(self, values: np.ndarray) -> ngs.CoefficientFunction:
        """A per-segment coefficient (``values`` in section segment order)."""
        values = np.asarray(values, complex)
        gf = ngs.GridFunction(ngs.L2(self.mesh, order=0, complex=True))
        gf.vec.FV().NumPy()[:] = values[self.element_segment]
        return gf

    def _dx(self):
        q = quadrature.degree(self.order)
        return ngs.dx(intrules={ngs.SEGM: ngs.IntegrationRule(ngs.SEGM, q)})

    def _metric(
        self, *, derivative: bool = False
    ) -> tuple[ngs.CoefficientFunction | None, ngs.CoefficientFunction | None]:
        r"""The factors of the ``A`` and ``B`` pieces of a bent line, or ``None``.

        :math:`(h, 1/h)`, or with ``derivative`` their derivatives by
        :math:`u`: :math:`(\xi, -\xi/h^2)`, with :math:`\xi` in local units
        (:math:`h = 1 + u\xi`, :math:`u = s/R`).
        """
        bend = self.section.bend
        if bend is None:
            return None, None
        # the offset is the arc's coordinate along outward (`SectionBend`)
        xi = bend.outward[0] * ngs.x - bend.offset
        if self.bend_u is None:  # a bent section always carries its parameter
            raise RuntimeError("bent line without a radius parameter")
        h = 1 + self.bend_u * xi
        if derivative:
            return xi, -xi / (h * h)
        return h, 1 / h

    def bend_factor(
        self, side: str, *, derivative: bool = False
    ) -> ngs.CoefficientFunction | None:
        r"""The metric factor of one side of a bent line; ``None`` if straight.

        :math:`h` for ``"A"`` and :math:`1/h` for ``"B"`` (`_metric`); with
        ``derivative``, their derivatives by :math:`u`.
        """
        ha, hb = self._metric(derivative=derivative)
        return ha if side == "A" else hb

    def bend_pencil(self) -> Pencil:
        r"""The pencil's derivative by :math:`u = s/R` of a bent line.

        Each ``A`` piece carries :math:`h`, so its derivative is the piece
        with :math:`\xi`; each ``B`` piece :math:`1/h`, with :math:`-\xi/h^2`.
        The scalars are the pencil's own.
        """
        if self.section.bend is None:
            raise ValueError("bend_pencil needs the space of a bent section.")
        return self._assemble(derivative=True)[0]

    def _assemble(  # noqa: PLR0912, PLR0915
        self, *, derivative: bool = False
    ) -> tuple[Pencil, list, list]:
        """The pencil, and each slot's ``B`` weight: a coefficient and its values.

        The values are per section segment (``None`` where the slot has no
        ``B`` piece). On a bent line the ``A`` pieces carry the metric factor
        :math:`h` and the ``B`` pieces :math:`1/h` (`_metric`); with
        ``derivative`` their derivatives by :math:`u`, and the forms are not
        recorded.
        """
        s = self.section
        ha, hb = self._metric(derivative=derivative)

        def ah(cf):
            return cf if ha is None else cf * ha

        def bh(cf):
            return cf if hb is None else cf * hb

        saved = self.form_items
        if derivative:
            self.form_items = []
        u, v = self.space.TnT()
        dx = self._dx()
        du, dv = ngs.grad(u), ngs.grad(v)
        index = np.full(len(s.eps), -1) if s.law_index is None else s.law_index
        zero = []
        ez = self.polarization == "Ez"
        # Hz: segments whose permittivity depends on the frequency
        groups: dict[tuple, list[int]] = {}
        if not ez:
            on_grid = (
                np.asarray(s.grid_index) >= 0 if s.grids else np.zeros(len(s.eps), bool)
            )
            for k in np.flatnonzero(((s.sigma > 0) | (index >= 0)) & ~on_grid):
                key = (complex(s.eps[k]), float(s.sigma[k]), int(index[k]))
                groups.setdefault(key, []).append(int(k))
        steady = np.ones(len(s.eps))
        for rows in groups.values():
            steady[rows] = 0.0
        if ez:
            w, m = 1 / s.mu, s.eps
        else:
            w, m = steady / s.eps, s.mu
        w_q, m_q, sigma_q = self._grid_values(ez=ez)
        a = [
            [ah(self._cf(w, w_q)) * du * dv * dx],
            [ah(self._cf(m, m_q)) * u * v * dx],
            [ah(self._cf(Z0 * s.scale * s.sigma, sigma_q)) * u * v * dx]
            if ez
            else zero,
        ]
        b = [bh(self._cf(w, w_q)), None, None]
        values: list[np.ndarray | None] = [np.asarray(w, complex), None, None]
        # the forms as coefficients times 1D integrals, for the node derivative
        # (`gfem._engine.line_mode_shape`); a layer grid's per-point values are
        # no segment's coefficient, and a node derivative refuses a grid
        items = self.form_items
        items.append(LineItem(0, "A", "stiffness", np.asarray(w, complex)))
        items.append(LineItem(0, "B", "mass", np.asarray(w, complex)))
        items.append(LineItem(1, "A", "mass", np.asarray(m, complex)))
        if ez:
            items.append(
                LineItem(2, "A", "mass", np.asarray(Z0 * s.scale * s.sigma, complex))
            )
        points = [None, None, self._end_points(law=False)]
        extra: list[PencilScalar] = []
        if ez:
            for g, (_, law) in enumerate(s.laws):
                items.append(
                    LineItem(len(a), "A", "mass", np.asarray(index == g, complex))
                )
                a.append([ah(self._p0(index == g)) * u * v * dx])
                b.append(None)
                values.append(None)
                points.append(None)
                extra.append(LawScalar(law, s.scale))
        else:
            for (eps, sigma, g), rows in groups.items():
                inside = np.zeros(len(s.eps))
                inside[rows] = 1.0
                items.append(LineItem(len(a), "A", "stiffness", inside.astype(complex)))
                items.append(LineItem(len(a), "B", "mass", inside.astype(complex)))
                a.append([ah(self._p0(inside)) * du * dv * dx])
                b.append(bh(self._p0(inside)))
                values.append(inside.astype(complex))
                points.append(None)
                law = None if g < 0 else s.laws[g][1]
                extra.append(InverseEpsScalar(eps, sigma, law, s.scale))
        for g in range(len(s.laws)):
            beside = self._end_points(law=g)
            if beside is not None:
                a.append(zero)
                b.append(None)
                values.append(None)
                points.append(beside)
                extra.append(self._law_end_theta(g, ez=ez))
        for add in (self._blend_slots, self._grid_slots):
            add(a, b, values, points, extra, ha)
        if derivative:
            # a bent line has no absorbing end: no point term moves with u
            points = [None] * len(points)
            self.form_items = saved
        mats_a = tuple(self._matrix(f, p) for f, p in zip(a, points, strict=True))
        mats_b = tuple(self._matrix([] if c is None else [c * u * v * dx]) for c in b)
        return Pencil(a=mats_a, b=mats_b, extra=tuple(extra)), b, values

    def _blend_slots(  # noqa: PLR0917
        self, a, b, values, points, extra, ha=None
    ) -> None:
        """Append one ``A`` piece per susceptibility part of each law blend.

        After every law slot. The part's coefficient per segment multiplies the
        mass form; the piece has no ``B`` weight.
        """
        s = self.section
        u, v = self.space.TnT()
        dx = self._dx()
        for g, parts in enumerate(s.blend_parts):
            ends = s.blends[g][1]
            for part in parts:
                self._blend_slot[g, part.name] = len(a)
                self.form_items.append(
                    LineItem(len(a), "A", "mass", np.asarray(part.c, complex))
                )
                cf = self._cf(part.c)
                a.append([(cf if ha is None else cf * ha) * u * v * dx])
                b.append(None)
                values.append(None)
                points.append(None)
                extra.append(BlendPartScalar(ends, part, s.scale))

    def _grid_slots(  # noqa: PLR0917
        self, a, b, values, points, extra, ha=None
    ) -> None:
        """Append one ``A`` piece per susceptibility part of each law-end grid.

        As `_blend_slots`, with the part's coefficient at the grid's points
        (``ha`` is always ``None``: a bent line has no layer grid).
        """
        del ha
        s = self.section
        u, v = self.space.TnT()
        dx = self._dx()
        zero = np.zeros(len(s.eps))
        for g, grid in enumerate(self._points):
            if not grid.law:
                continue
            for part in grid.permittivity()[1]:
                self._grid_slot[g, part.name] = len(a)
                a.append([self._cf(zero, {g: part.c}) * u * v * dx])
                b.append(None)
                values.append(None)
                points.append(None)
                extra.append(BlendPartScalar(grid.ends, part, s.scale))

    def _end_points(self, law: int | bool) -> sp.csr_matrix | None:
        """Absorbing ends' point terms: off the laws (``False``) or beside law ``g``.

        The weight is the end segment's admittance (real parts), 1 beside a law
        (its scalar holds the admittance).
        """
        s = self.section
        n = len(self.free)
        out = sp.lil_matrix((n, n), dtype=complex)
        found = False
        for node, kind, seg in zip(s.ends, s.end_kinds, s.end_segments, strict=True):
            if kind != "absorbing":
                continue
            g = -1 if s.law_index is None else int(s.law_index[seg])
            if (law is False and g >= 0) or (law is not False and g != law):
                continue
            dof = self.space.GetDofNrs(ngs.NodeId(ngs.VERTEX, int(node)))[0]
            pos = int(np.searchsorted(self.free, dof))
            eps, mu = float(s.eps[seg].real), float(s.mu[seg].real)
            ez = self.polarization == "Ez"
            y = admittance(eps, mu) if ez else admittance(mu, eps)
            out[pos, pos] += 1.0 if g >= 0 else y
            found = True
        return out.tocsr() if found else None

    def _law_end_theta(self, g: int, *, ez: bool) -> LawEdgeScalar:
        r""":math:`ik_0 Y(\omega)` of an absorbing end beside law ``g``."""
        s = self.section
        rows = np.asarray(s.law_index) == g
        mu = float(s.mu[rows][0].real)
        return LawEdgeScalar(s.laws[g][1], mu, s.scale, inverse=not ez)

    def _full_matrix(self, integrands) -> sp.csr_matrix:
        n = self.space.ndof
        form = ngs.BilinearForm(self.space)
        for term in integrands:
            form += term
        form.Assemble()
        rows, cols, vals = form.mat.COO()
        return sp.csr_matrix(
            (np.array(vals), (np.array(rows), np.array(cols))), shape=(n, n)
        )

    def _matrix(self, integrands, points: sp.csr_matrix | None = None) -> sp.csr_matrix:
        n = len(self.free)
        m = (
            self._full_matrix(integrands)[self.free][:, self.free].tocsr()
            if integrands
            else sp.csr_matrix((n, n), dtype=complex)
        )
        return m if points is None else (m + points).tocsr()

    @functools.cached_property
    def _b_slots(self) -> list[int]:
        """The pencil slots with a ``B`` piece: the weight ``w`` is their sum."""
        return [j for j, c in enumerate(self._b_weights) if c is not None]

    @functools.cached_property
    def mass(self) -> sp.csr_matrix:
        """Unweighted L2 mass of ``u`` on free DOFs (real SPD): tracks the mode."""
        u, v = self.space.TnT()
        return self._matrix([u * v * self._dx()]).real.tocsr()

    @functools.cached_property
    def _gauge_forms(self) -> list[np.ndarray]:
        r"""Per ``B`` slot, the free-DOF vector of :math:`\int w_j v`."""
        v = self.space.TestFunction()
        out = []
        for j in self._b_slots:
            form = ngs.LinearForm(self.space)
            form += self._b_weights[j] * v * self._dx()
            form.Assemble()
            out.append(np.array(form.vec.FV().NumPy())[self.free])
        return out

    @functools.cached_property
    def _coupling_forms(self) -> list[sp.csr_matrix]:
        r"""Per ``B`` slot, :math:`\int w_j \phi_j \phi_i`.

        Rows every DOF, columns the free ones.
        """
        u, v = self.space.TnT()
        return [
            self._full_matrix([self._b_weights[j] * u * v * self._dx()])[
                :, self.free
            ].tocsr()
            for j in self._b_slots
        ]

    def _weights(self, k0: float) -> np.ndarray:
        """The scalar of each ``B`` slot at ``k0`` (per local unit)."""
        theta = self.pencil.theta(k0)
        return np.array([theta[j] for j in self._b_slots])

    @property
    def weight_values(self) -> list[np.ndarray]:
        r"""Per ``B`` slot, its weight :math:`w_j` on each section segment.

        The line's :math:`w` is :math:`\sum_j \theta_j(\omega) w_j`, the
        scalars `weights` gives.

        Raises:
            NotImplementedError: The section is bent (the ``B`` weight
                :math:`w/h` varies within a segment, which a per-segment value
                cannot carry), or holds a layer grid, whose weight varies
                within a segment: a reader of the weight per segment (the
                cascade's field gauge) cannot take it. The driven Robin term
                reads `segment_weights` and `weight_at`.
        """
        self._refuse_bent("weight_values")
        if self.section.grids:
            raise NotImplementedError(
                f"WavePort {self.section.port.name!r}: the line's weight per "
                "segment is read by the cascade's field gauge, which does not "
                "take a layer-grid design beside the line port."
            )
        return [self._b_values[j] for j in self._b_slots]

    def _refuse_bent(self, who: str) -> None:
        """Raise `NotImplementedError` for a reader of per-segment weights on a bend."""
        if self.section.bend is not None:
            raise NotImplementedError(
                f"WavePort {self.section.port.name!r}: {who} reads the line's "
                "pairing weight per segment, and the bent line's weight w/h "
                "varies inside a segment; its readers (a driven wave port's "
                "Robin term and the cascade's field gauge) do not take a "
                "bent line port."
            )

    def segment_weights(self) -> list[np.ndarray]:
        r"""`weight_values` with zero on a layer grid's segments.

        There the first slot's weight is :math:`w(\rho_q)` at points
        (`weight_at`).

        Raises:
            NotImplementedError: The section is bent (see `weight_values`).
        """
        self._refuse_bent("segment_weights")
        values = [np.array(v) for v in (self._b_values[j] for j in self._b_slots)]
        for g, _ in enumerate(self.section.grids):
            for v in values:
                v[np.asarray(self.section.grid_index) == g] = 0.0
        return values

    def weights(self, omega: np.ndarray) -> np.ndarray:
        """``(n_freq, n_slots)``: each ``B`` slot's scalar at ``omega`` (rad/s)."""
        return np.array([self._weights(k) for k in self._k0(omega)])

    def _k0(self, omega) -> np.ndarray:
        return np.asarray(omega, float) * self.section.scale / scipy.constants.c

    # --- the sweep's protocol -------------------------------------------------

    def reduce(self, v: np.ndarray) -> LineReduction:
        """The sweep's fixed field basis on the reduced basis ``v``: ``v`` itself."""
        return LineReduction(self, v)

    def port_columns(self, basis: np.ndarray) -> dict[str, np.ndarray]:
        r"""What the line's forms give per column of the sweep's ``basis``.

        ``r``: per ``B`` slot ``j`` and column :math:`c`, the vector of
        :math:`\int w_j c\,v` over every DOF (the trace of the 2D field,
        Dirichlet DOFs included); ``reaction``: :math:`r^T e` with :math:`e`
        the basis (the mode vanishes on fixed DOFs).
        """
        w = basis[self.free]
        r = np.concatenate([m @ w for m in self._coupling_forms], axis=1)
        return {"r": r, "reaction": r.T @ basis}

    def phi(self, coords: np.ndarray, gamma: np.ndarray, omega: np.ndarray):
        r"""``(n_freq, n_b m)``: :math:`h = \gamma M e` on the columns of ``r``.

        ``gamma`` per file unit; ``M`` the ``w``-weighted line mass, a sum of
        the ``B`` slots times their scalars at ``omega`` (rad/s).
        """
        weights = np.array([self._weights(k) for k in self._k0(omega)])
        return np.concatenate(
            [
                (gamma * weights[:, j])[:, None] * coords
                for j in range(weights.shape[1])
            ],
            axis=1,
        )

    def scalar(self, trace: np.ndarray, gamma0: complex, omega: float) -> np.ndarray:
        r""":math:`\gamma_0 M e` on the columns of ``r``, for traces ``(m, n)``."""
        weights = self._weights(float(self._k0(omega)))
        return np.concatenate([gamma0 * wj * trace for wj in weights])

    def pairing_factor(self, omegas: np.ndarray) -> np.ndarray:
        r"""The factor of the reciprocity pairing per metre, W/m.

        :math:`Q' = \text{factor}\,h^T e`.
        """
        return -0.5j / (omegas[:, None] * self._vacuum)

    def pairing(self, coeffs: np.ndarray, gamma: complex, omega: float) -> complex:
        r"""Reciprocity pairing :math:`p(\omega)\,\gamma\,u^\mathsf{T} M(\omega) u`, W.

        :math:`p = -i/(2\omega v)` per metre (``v`` the vacuum constant of the
        polarization) and :math:`M` the :math:`w`-weighted line mass, so that
        :math:`\gamma\,u^\mathsf{T} M u` is the :math:`h^\mathsf{T} e` of the
        port mode solve, unconjugated: the square of the pseudo-wave scale of a
        port without a voltage path. The mirror of
        `gfem._engine.port_mode.PortModeSpace.pairing`.

        Args:
            coeffs: Full coefficient vector of the field.
            gamma: Propagation constant per local unit.
            omega: Angular frequency, rad/s.
        """
        weights = self._weights(float(self._k0(omega)))
        coeffs = np.asarray(coeffs, complex)
        free = coeffs[self.free]
        mass = sum(
            (
                w * (m @ free)
                for w, m in zip(weights, self._coupling_forms, strict=True)
            ),
            np.zeros(self.space.ndof, complex),
        )
        return -0.5j / (omega * self._vacuum) * gamma * complex(coeffs @ mass)

    def layer_share(self, vecs: np.ndarray, lam: np.ndarray) -> np.ndarray:  # noqa: ARG002
        """Each eigenvector's layer energy share: zero, a line meets no layer."""
        return np.zeros(np.asarray(vecs).reshape(len(self.free), -1).shape[1])

    # --- fields ---------------------------------------------------------------

    def full(self, x: np.ndarray) -> np.ndarray:
        """A full coefficient vector from free-DOF values (zeros elsewhere)."""
        out = np.zeros(self.space.ndof, complex)
        out[self.free] = x
        return out

    def point_columns(self, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The field at line points as a linear map of the full DOF vector.

        Args:
            local: Coordinates along ``t`` ``(n,)``, local units.

        Returns:
            ``dofs (n, k)`` the DOF numbers of the element holding each point
            (padded with 0) and ``weights (n, k)`` such that ``u`` at point
            ``p`` is ``weights[p] @ x[dofs[p]]``; zero off the line.
        """
        points = np.asarray(local, float)
        mips = [self.mesh(float(t)) for t in points]
        owners = [
            list(self.space.GetDofNrs(ngs.ElementId(ngs.VOL, mip.nr)))
            if mip.nr >= 0
            else []
            for mip in mips
        ]
        width = max((len(d) for d in owners), default=0)
        dofs = np.zeros((len(mips), width), np.int64)
        weights = np.zeros((len(mips), width), complex)
        gf = ngs.GridFunction(self.space)
        values = gf.vec.FV().NumPy()
        for i, (mip, element) in enumerate(zip(mips, owners, strict=True)):
            for j, dof in enumerate(element):
                if dof < 0:  # an unnumbered DOF of the element
                    continue
                dofs[i, j] = dof
                values[:] = 0.0
                values[dof] = 1.0
                weights[i, j] = gf(mip)
        return dofs, weights

    def point_gradients(self, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The derivative of the field along the line at points, per DOF.

        The companion of `point_columns` (same DOF numbers, same order).

        Args:
            local: Coordinates along ``t`` ``(n,)``, local units.

        Returns:
            ``grads (n, k)`` with ``grads[p] @ x[dofs[p]]`` the derivative of
            ``u`` along ``t`` at point ``p``, and ``elements (n,)`` the segment
            of the section holding it (-1 off the line).
        """
        points = np.asarray(local, float)
        mips = [self.mesh(float(t)) for t in points]
        owners = [
            list(self.space.GetDofNrs(ngs.ElementId(ngs.VOL, mip.nr)))
            if mip.nr >= 0
            else []
            for mip in mips
        ]
        width = max((len(d) for d in owners), default=0)
        grads = np.zeros((len(mips), width), complex)
        gf = ngs.GridFunction(self.space)
        values = gf.vec.FV().NumPy()
        for i, (mip, element) in enumerate(zip(mips, owners, strict=True)):
            for j, dof in enumerate(element):
                if dof < 0:  # an unnumbered DOF of the element
                    continue
                values[:] = 0.0
                values[dof] = 1.0
                grads[i, j] = np.asarray(ngs.grad(gf)(mip)).reshape(-1)[0]
        elements = np.array(
            [int(self.element_segment[mip.nr]) if mip.nr >= 0 else -1 for mip in mips],
            np.int64,
        )
        return grads, elements

    def evaluate(self, coeffs: np.ndarray, local: np.ndarray) -> np.ndarray:
        """``u`` at coordinates ``t`` along the line; zero off it.

        Args:
            coeffs: Full coefficient vectors, ``(m, ndof)``.
            local: Coordinates along ``t`` ``(n,)``, local units.

        Returns:
            ``(m, n)`` complex.
        """
        coeffs = np.atleast_2d(coeffs)
        mips = [self.mesh(float(t)) for t in np.asarray(local, float)]
        found = [i for i, mip in enumerate(mips) if mip.nr >= 0]
        out = np.zeros((len(coeffs), len(mips)), complex)
        gf = ngs.GridFunction(self.space)
        for j, c in enumerate(coeffs):
            gf.vec.FV().NumPy()[:] = c
            for i in found:
                out[j, i] = gf(mips[i])
        return out


#: The discrete port mode problem of a planar or a line section.
ModeSpace = PortModeSpace | LineModeSpace


@dataclasses.dataclass(eq=False)
class LineReduction:
    """A line mode's power and gauge on a fixed reduced basis.

    The field basis is the reduced basis itself (a scalar mode has one
    block), so a pencil vector's coordinates are the field's.

    Attributes:
        space: The line's port mode problem.
        w: ``(n_free, m)`` the field basis on the free DOFs.
    """

    space: LineModeSpace
    w: np.ndarray

    def __post_init__(self) -> None:
        space = self.space
        self._b = [
            self.w.T @ (space.pencil.b[j] @ self.w)
            for j in space._b_slots  # noqa: SLF001
        ]
        self._gauge = [g @ self.w for g in space._gauge_forms]  # noqa: SLF001

    def coords(self, y: np.ndarray, gamma: complex) -> np.ndarray:
        """The field's coordinates of a pencil vector's (the same)."""
        del gamma
        return np.array(y, complex)

    def power(self, z: np.ndarray, gamma: complex, omega: float) -> complex:
        r"""Complex power per metre :math:`\frac12\int (E\times H^*)\cdot n\,dt`, W/m.

        :math:`\frac{i\gamma^*}{2\omega\mu_0}\int|u|^2/\mu_r^*` for Ez and
        :math:`\frac{-i\gamma}{2\omega\varepsilon_0}\int|u|^2/\varepsilon_r`
        for Hz (``gamma`` per local unit: the scale cancels against ``dt``).
        """
        space = self.space
        k0 = float(space._k0(omega))  # noqa: SLF001
        b = sum(
            wj * m
            for wj, m in zip(space._weights(k0), self._b, strict=True)  # noqa: SLF001
        )
        if space.polarization == "Ez":
            quad = z @ np.conj(b) @ z.conj()
            return 1j * np.conj(gamma) / (2 * omega * space._vacuum) * quad  # noqa: SLF001
        quad = z @ b @ z.conj()
        return -1j * gamma / (2 * omega * space._vacuum) * quad  # noqa: SLF001

    def gauge(self, z: np.ndarray, gamma: complex, omega: float) -> complex:
        r"""Phase reference: :math:`\int w u\,dt`."""
        del gamma
        space = self.space
        k0 = float(space._k0(omega))  # noqa: SLF001
        weights = space._weights(k0)  # noqa: SLF001
        return complex(
            sum(wj * (g @ z) for wj, g in zip(weights, self._gauge, strict=True))
        )


def _build_mesh(section: LineSection, essential: str) -> tuple[ngs.Mesh, np.ndarray]:
    """The 1D mesh, and the section segment of each NGSolve element.

    The ends' points carry ``"essential"`` where their condition is the
    polarization's Dirichlet one, ``"natural"`` otherwise.
    """
    m = ngm.Mesh(dim=1)  # ty: ignore[unresolved-attribute]
    ids = [
        m.Add(ngm.MeshPoint(ngm.Pnt(float(t), 0.0, 0.0)))  # ty: ignore[unresolved-attribute]
        for t in section.points
    ]
    for a, b in section.segments:
        m.Add(ngm.Element1D([ids[int(a)], ids[int(b)]], index=1))  # ty: ignore[unresolved-attribute]
    m.SetMaterial(1, "line")
    m.SetBCName(0, "essential")
    m.SetBCName(1, "natural")
    for node, kind in zip(section.ends, section.end_kinds, strict=True):
        m.Add(ngm.Element0D(ids[int(node)], index=1 if kind == essential else 2))  # ty: ignore[unresolved-attribute]
    mesh = ngs.Mesh(m)
    by_nodes = {
        (int(min(a, b)), int(max(a, b))): k for k, (a, b) in enumerate(section.segments)
    }
    order = np.array(
        [
            by_nodes[tuple(sorted(v.nr for v in el.vertices))]
            for el in mesh.Elements(ngs.VOL)
        ]
    )
    return mesh, order
