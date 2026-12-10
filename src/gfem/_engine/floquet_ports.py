r"""Floquet ports in the driven problem: plane-wave orders coupled to the cell.

A Floquet surface (`gfem._floquet`) enters the driven operator as follows, in the units
of `gfem._engine.terms` (lengths in mesh file units):

- one Robin term ``i k0 ∫ (n_f / mu_f) E_t · v_t`` on the surface, the
  first-order absorbing admittance of the half-space behind it
  (`floquet_piece`);
- one rank-one correction ``(λ_o - i k0 n_f / mu_f) / A ṽ_o ṽ_oᴴ`` per
  modelled (order, polarization), ``λ_o`` the order's Dirichlet-to-Neumann
  value (`gfem._floquet.dtn`) and ``A`` the face area, applied by Woodbury
  and never assembled: a `LowRankTerm` ``U C Vᵀ`` with ``U`` the vectors
  ``ṽ = Pᴴ v``, ``V = conj(U)`` and ``C`` diagonal, row-scaled, with an
  infinite TM shift at grazing as an exact constraint row.

The vectors are Fourier projections ``v_o = ∫ N · ψ_o dS``, ``ψ_o = ê_o
exp(-i κ_o · r)``, assembled as complex linear forms on the unpaired H(curl)
space and carried to the solve space by ``Pᴴ`` (the expansion of the
periodic space, `gfem._engine.driven.expansion_matrix`); no port mode is
solved.

Each Floquet port reads its order's coefficient ``c_o = vᴴ (P x) / A`` and
is fed by the load ``2 λ_q Pᴴ v_q``, scaled to power waves: an
order carries ``|c|² A / (2 Z_o)`` through one cell, so the load is
multiplied by :math:`\sqrt{2 Z_q/A}` (1 W incident) and the row by
:math:`\sqrt{A/(2 Z_p)}`. A row reads exactly 0 where its order carries no power
across the face (:math:`\mathrm{Re}\,Y=0`: where it does not propagate in a
lossless medium),
its ``z_ref`` is the order's wave impedance (complex in an absorbing medium, NaN
there) and its de-embedding :math:`e^{\gamma\,\mathrm{offset}}` (1 there). In an
absorbing medium an order carries power even when it does not propagate, so the row
factor is :math:`\sqrt{A\,\mathrm{Re}\,Y/2}/A` and ``z_ref`` is :math:`1/Y`.

A port that keeps its order (``allow_evanescent``) reads the reciprocal
pseudo-wave instead, on the principal root wherever the order's gamma is not
0: the row is :math:`\sqrt{AY/2}/A` and the load :math:`2\lambda/\sqrt{AY/2}`
(complex where the order is evanescent or the medium absorbs), so that the
direct term is 1 and S obeys Bloch reciprocity. ``z_ref`` is :math:`1/Y` only
where ``Y`` is real and positive (lossless propagation) and NaN elsewhere,
the de-embedding is 1 (such a port takes no offset), and the engine models
the order of every kept port whatever the truncation rule keeps. Such a port
can be excited on a lossless or an absorbing face.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import ngsolve as ngs
import numpy as np
import scipy.constants as const

from gfem._boundaries import FloquetPort
from gfem._engine import quadrature, terms
from gfem._engine.domain import boundary_region
from gfem._engine.mesh import EngineMesh
from gfem._engine.sensitivity import _gridfunctions as _grid_fields
from gfem._engine.sensitivity import assembled_nodes, velocity_space
from gfem._engine.system_operator import LowRankTerm
from gfem._engine.wave_ports import deembedding
from gfem._floquet import POLARIZATIONS, SurfaceOrders, floquet_ports_in
from gfem._linalg.base import free_mask
from gfem._text import hertz
from gfem.model import Model

__all__ = [
    "FloquetNodePass",
    "FloquetPortCoupling",
    "FloquetSurfaceCoupling",
    "check_excitable",
    "floquet_couplings",
    "floquet_piece",
    "projections",
]


def _at(omegas: np.ndarray, omega: float) -> int:
    """The index of ``omega`` on the output grid ``omegas``."""
    k = int(np.argmin(np.abs(omegas - omega)))
    if abs(omegas[k] - omega) > 1e-12 * abs(omega):  # pragma: no cover
        raise ValueError(f"No Floquet order at {omega / (2 * math.pi):g} Hz.")
    return k


@dataclasses.dataclass(eq=False)
class FloquetPortCoupling:
    r"""One Floquet port's terms in the driven problem, over the output grid.

    Attributes:
        index: The port's position in the model's ports.
        port: The Floquet port.
        column: Its (order, polarization) column in its surface's vectors.
        omegas: ``(n_freq,)`` the output grid, rad/s.
        load: ``(n_freq,)`` the load's factor on its column, ``2 λ sqrt(2 Z / A)``
            (1 W incident) in mesh file units; 0 where the row does not read.
        row: ``(n_freq,)`` the row's factor on its conjugated column,
            ``T sqrt(A / (2 Z)) / A`` (:math:`T=1` without layers beyond the
            face), in mesh file units; 0 where it does not read.
        impedance: ``(n_freq,)`` Z_o, ohm (complex: :math:`1/Y_o`); NaN where
            the row does not read.
        gamma: ``(n_freq,)`` gamma of its order, 1/m.
        propagating: ``(n_freq,)`` whether its order propagates.
        reads: ``(n_freq,)`` whether its row reads the order
            (:math:`\mathrm{Re}\,Y>0`).
        direct: ``(n_freq,)`` the direct term :math:`D` its own column
            subtracts from S (1 where the half-space medium is the face's):
            the field the load leaves in its own row with no scatterer.
    """

    index: int
    port: FloquetPort
    column: int
    omegas: np.ndarray
    load: np.ndarray
    row: np.ndarray
    impedance: np.ndarray
    gamma: np.ndarray
    propagating: np.ndarray
    reads: np.ndarray
    direct: np.ndarray | None = None

    def direct_at(self, omega: float) -> complex:
        """The direct term :math:`D` at ``omega``: 1 when there is no stack."""
        if self.direct is None:
            return 1.0 + 0j
        return complex(self.direct[_at(self.omegas, omega)])

    def excitation(self, omega: float) -> complex:
        """The load's factor on its column: ``2 λ sqrt(2 Z / A)`` (1 W incident)."""
        return complex(self.load[_at(self.omegas, omega)])

    def functional(self, omega: float) -> float | complex:
        """The row's factor on its conjugated column: ``T sqrt(A / (2 Z)) / A``.

        0 where the row does not read; real unless layers lie beyond the face
        (the field's transfer :math:`T` through them is complex) or the port
        keeps its order (a pseudo-wave row is complex where the order is
        evanescent).
        """
        return self.row[_at(self.omegas, omega)].item()

    @property
    def z_ref(self) -> np.ndarray:
        """``(n_freq,)`` the order's wave impedance, NaN where the row does not read."""
        return self.impedance

    def deembedding(self, omega: float, offset: float) -> complex:
        """``exp(gamma offset)`` where the row reads, 1 elsewhere.

        ``offset`` (m) is the solve's: a kept coupling serves every offset.
        """
        k = _at(self.omegas, omega)
        if not self.reads[k]:
            return 1.0 + 0j
        return complex(deembedding(self.gamma[k], offset))


@dataclasses.dataclass(eq=False)
class FloquetSurfaceCoupling:
    """The terms of one Floquet surface, over the output grid.

    A surface coupling of `gfem._engine.system_operator.SystemOperator`.

    Attributes:
        surface: The Floquet surface.
        piece: Its Robin term (`floquet_piece`).
        vectors: ``(ndof, 2 n_o)``: ``Pᴴ v`` per (order, polarization), the
            columns order-major in `gfem._floquet.POLARIZATIONS` order; zero
            on the solve space's fixed DOFs.
        shift: ``(n_freq, 2 n_o)``: the diagonal of ``C``, ``(λ - i k0 n /
            mu) / A`` on the modelled columns, 0 elsewhere and where the
            shift is infinite.
        infinite: ``(n_freq, 2 n_o)``: where the shift is infinite (TM at
            grazing).
        omegas: ``(n_freq,)`` the output grid, rad/s.
        ports: The surface's Floquet ports, in model port order.
        may_absorb: Whether the surface's medium may absorb (its structure:
            `gfem._floquet.FloquetFace.may_absorb`), so that its ``z_ref`` may
            be complex.
        transpose: Whether this is the transposed system's coupling
            (``conj(U) Cᵀ Uᵀ``).
        projections: ``(unpaired ndof, 2 n_o)``: the Fourier projections
            ``v`` themselves, before ``Pᴴ`` (zero on the unpaired space's
            fixed DOFs), which a wave-vector derivative differentiates
            (`gfem._engine.floquet_derivatives`).
    """

    surface: str
    piece: terms.Piece
    vectors: np.ndarray
    shift: np.ndarray
    infinite: np.ndarray
    omegas: np.ndarray
    ports: tuple[FloquetPortCoupling, ...]
    transpose: bool = False
    projections: np.ndarray | None = None
    may_absorb: bool = False

    def shift_at(self, omega: float) -> np.ndarray:
        """``(2 n_o,)`` the diagonal of ``C`` at ``omega``."""
        return self.shift[_at(self.omegas, omega)]

    def term(self, omega: float) -> LowRankTerm:
        """``W(ω) = U C Uᴴ`` (``V = conj(U)``), or its transpose."""
        k = _at(self.omegas, omega)
        term = LowRankTerm(
            self.vectors,
            np.diag(self.shift[k]),
            right=np.conj(self.vectors),
            infinite=self.infinite[k] if self.infinite[k].any() else None,
            row_scaled=True,
        )
        return term.transposed() if self.transpose else term

    def transposed(self) -> FloquetSurfaceCoupling:
        """The coupling of the transposed system: ``conj(U) Cᵀ Uᵀ``."""
        return dataclasses.replace(self, transpose=not self.transpose)


def floquet_piece(
    built: EngineMesh, order: int, surface_orders: SurfaceOrders
) -> terms.Piece:
    r"""The Robin term of a Floquet surface: ``i k0 ∫ w E_t · v_t``.

    ``w`` is :math:`\gamma_0/(ik_0\mu_r)`: :math:`\sqrt{\varepsilon_r/\mu_r}` in
    a lossless medium, complex in an absorbing one, and per frequency where the
    medium follows a law or a conductivity (then ``w`` moves into the piece's
    frequency factor, which is tabulated on the table's grid).
    """
    face = surface_orders.face
    region = boundary_region(built, (face.surface,))
    robin = np.asarray(surface_orders.exterior.robin)
    scale = built.scale
    constant = bool(np.all(robin == robin[0]))
    weight: Any = 1.0
    if constant:
        weight = complex(robin[0]) if np.iscomplexobj(robin) else float(robin[0])
        if np.iscomplexobj(robin) and weight.imag == 0:
            weight = weight.real

    def integrand(u: Any, v: Any) -> Any:
        ds = quadrature.ds(order, definedon=region)
        return weight * u.Trace() * v.Trace() * ds

    theta: Any = lambda w: 1j * w * scale / const.c  # i k0, per file unit  # noqa: E731
    if not constant:
        omegas = 2 * np.pi * surface_orders.rows.frequency
        theta = terms.Tabulated(omegas, 1j * omegas * scale / const.c * robin)
    return terms.Piece(
        f"floquet {face.surface}",
        theta,
        integrand,
        kind="port",
        shape="surface",
    )


def _pinned_ds(built: EngineMesh, order: int, surface: str) -> Any:
    """``ds`` of a Floquet surface on the forward's pinned rule.

    The projections oscillate across the face: they are integrated above the
    default rule (``2 order + 6`` on triangles), and a shape derivative of
    them must use the same one.
    """
    region = boundary_region(built, (surface,))
    rule = ngs.IntegrationRule(ngs.ET.TRIG, 2 * order + 6)
    return ngs.ds(definedon=region, intrules={ngs.ET.TRIG: rule})


def projections(
    built: EngineMesh,
    unpaired: ngs.FESpace,
    order: int,
    surface_orders: SurfaceOrders,
    row: int = 0,
) -> np.ndarray:
    """``(unpaired ndof, 2 n_o)``: ``v = ∫ N · ψ dS`` per (order, polarization).

    κ and the reference vectors at the table's row ``row``, the output
    grid's first frequency: one wave vector holds at every frequency of a
    solve (a fixed-angle sweep solves each frequency on its own).
    Zero on the unpaired space's fixed DOFs.
    """
    # ψ oscillates across the face: integrate it above the default rule
    ds = _pinned_ds(built, order, surface_orders.face.surface)
    v = unpaired.TestFunction()
    free = free_mask(unpaired.FreeDofs(), unpaired.ndof)
    kappa = surface_orders.rows.wave_vector[row] * built.scale  # rad per file unit
    references = (surface_orders.rows.te[row], surface_orders.rows.tm[row])
    out = np.zeros((unpaired.ndof, 2 * len(surface_orders.orders)), complex)
    for o, k in enumerate(kappa):
        phase = ngs.exp(-1j * (k[0] * ngs.x + k[1] * ngs.y + k[2] * ngs.z))
        for p, reference in enumerate(references):
            form = ngs.LinearForm(unpaired)
            psi = phase * ngs.CF(tuple(float(c) for c in reference[o]))
            form += psi * v.Trace() * ds
            form.Assemble()
            out[:, 2 * o + p] = form.vec.FV().NumPy() * free
    return out


def floquet_couplings(
    model: Model,
    op: Any,
    table: dict[str, SurfaceOrders],
    frequency: Sequence[float],
    *,
    grid: Sequence[float] | None = None,
) -> list[FloquetSurfaceCoupling]:
    """Each Floquet surface's coupling on the driven operator ``op``.

    Args:
        model: The model.
        op: The driven operator (`gfem._engine.driven.DrivenOperator`) of a
            periodic model: its space, expansion and mesh.
        table: The order table over ``grid`` (`gfem._floquet.order_table`):
            its modelled orders are the whole sweep's.
        frequency: The output grid, Hz: a subset of ``grid`` (a frequency
            worker's block).
        grid: The table's grid, Hz; ``frequency`` by default.

    Returns:
        One coupling per Floquet surface, in the order of the table.
    """
    if not table:
        return []
    if op.expansion is None:  # pragma: no cover - a Floquet model is periodic
        raise ValueError("A Floquet port needs the periodic space's expansion.")
    built, scale = op.built, op.built.scale
    grid = list(frequency if grid is None else grid)
    at = [grid.index(f) for f in frequency]  # the table's rows of the output grid
    omegas = 2 * np.pi * np.asarray(frequency, float)
    k0 = omegas * scale / const.c
    index = {p.name: i for i, p in enumerate(model.ports)}
    expansion = op.expansion.matrix
    free = free_mask(op.space.FreeDofs(), op.space.ndof)
    out = []
    # the table is built from the model as traced, its ports with a traced
    # offset: the couplings hold the concrete model's ports (the port network
    # de-embeds at each solve's own offsets)
    hosted = {p.name: p for p in floquet_ports_in(model.ports)}
    for surface, surface_orders in table.items():
        face = surface_orders.face
        area = face.area / scale**2
        v = projections(built, op.expansion.space, op.order, surface_orders, at[0])
        vectors = (expansion.conj().T @ v) * free[:, None]
        n_o = len(surface_orders.orders)
        exterior = surface_orders.exterior
        infinite = exterior.infinite[at].reshape(len(omegas), 2 * n_o)
        # an infinite λ stays a flag (scaling inf+0j would make it inf+nanj)
        lam = np.where(infinite, 0, exterior.lam_in[at].reshape(len(omegas), 2 * n_o))
        lam = lam * scale
        modelled = np.repeat(surface_orders.modelled, 2)[None, :] & ~infinite
        robin = 1j * k0 * exterior.robin[at]
        # the table is in m and m²; the load 2 λ sqrt(2 Z / A) is in 1/m times
        # 1/sqrt(m²) = scale² per file unit² of area, and the row
        # sqrt(A / 2 Z) / A scale per file unit of area
        load = scale**2 * exterior.load[at].reshape(len(omegas), 2 * n_o)
        row = scale * exterior.row[at].reshape(len(omegas), 2 * n_o)
        safe = np.where(modelled, lam, 0.0)
        shift = np.where(modelled, (safe - robin[:, None]) / area, 0.0)
        infinite = infinite & np.repeat(surface_orders.modelled, 2)[None, :]
        z = surface_orders.impedance[at].reshape(len(omegas), 2 * n_o)
        ports = []
        for port in surface_orders.ports:
            o = surface_orders.orders.index(port.order)
            p = POLARIZATIONS.index(port.polarization)
            column = 2 * o + p
            ports.append(
                FloquetPortCoupling(
                    index=index[port.name],
                    port=hosted[port.name],
                    column=column,
                    omegas=omegas,
                    load=load[:, column],
                    row=row[:, column],
                    impedance=z[:, column],
                    gamma=exterior.gamma_s[at, o, p],
                    propagating=exterior.propagating[at, o, p],
                    reads=exterior.reads[at, o, p],
                    direct=exterior.direct[at, o, p],
                )
            )
        out.append(
            FloquetSurfaceCoupling(
                surface=surface,
                piece=floquet_piece(built, op.order, surface_orders),
                vectors=vectors,
                shift=shift,
                infinite=infinite,
                omegas=omegas,
                ports=tuple(ports),
                projections=v,
                may_absorb=face.reference_may_absorb,
            )
        )
    return out


class FloquetNodePass:
    r"""The node cotangent of the Floquet projections, collected per frequency.

    The Robin term of a Floquet surface differentiates through the node pass
    like any surface form (`floquet_piece`); this collector adds what the
    projections :math:`v_c=\int_\Gamma N\cdot\psi_c\,dS`,
    :math:`\psi_c=\hat e_c\,e^{-i\kappa_c\cdot r}`, contribute: they enter
    the Woodbury term, the load and the S row, so the cotangent of the nodes
    is :math:`\mathrm{Re}\,(\alpha_c^\mathsf{T}\partial v_c
    +\beta_c^\mathsf{T}\partial\bar v_c)`. With :math:`\ell=-\Lambda`
    the unpaired adjoint (`FieldPair.left`), :math:`\xi=Px` the solution
    and :math:`s_c` the shift (`FloquetSurfaceCoupling.shift`)

    .. math::

        \alpha_c = \sum_{q\,\text{fed at}\,c} e_q\,\ell_q
        - s_c\sum_q(v_c^\mathsf{H}\xi_q)\,\ell_q,\qquad
        \beta_c = \sum_{p\,\text{read at}\,c} f_p\sum_q W_{pq}\,\xi_q
        - s_c\sum_q(\ell_q^\mathsf{T}v_c)\,\xi_q,

    with :math:`e_q` the load factor, :math:`f_p` the row factor and
    :math:`W_{pq}=\mathrm{ct}_{pq}\,d_pd_q` the S cotangent folded with the
    de-embedding :math:`d_p`; :math:`e_q` and :math:`f_p` are complex for a kept
    port (a pseudo-wave), and the formulas read them as they are. The columns
    :math:`q` are the excited ports':
    a periodic model refuses the node coordinates beside a dipole, a current
    or a polarization source, and takes no incident field, so no source column
    reaches this pass. Because
    :math:`\mathrm{Re}(\beta^\mathsf{T}\partial\bar v)
    =\mathrm{Re}(\bar\beta^\mathsf{T}\partial v)` the whole term is one
    field per column, :math:`Y_c=\sum_\omega(\alpha_c+\bar\beta_c)`, and `nodes`
    differentiates

    .. math::

        \mathrm{Re}\sum_c\int_\Gamma Y_c\cdot\hat e_c\,
        e^{-i\kappa_c\cdot r}\,dS

    by the shape derivative (its transport, the area change and the phase
    :math:`-i\,(\kappa_c\cdot V)\,\psi_c`). The period, the face area, the
    references :math:`\hat e_c` and :math:`\kappa_c` are constants of an
    allowed motion (in-plane with the twins tied, or a rigid normal
    translation).

    Args:
        surfaces: The Floquet surface couplings of the system.
        orders: Each Floquet surface's order table.
        row: The table's row the forward read: the output grid's first
            frequency (a fixed-angle child's table is the parent's grid).
        built: The engine mesh.
        order: The element order.
        real_space: A real H(curl) space with the pairs' DOF numbering.
        model: The model.

    Raises:
        NotImplementedError: A modelled order of a surface has an infinite TM
            shift (exact grazing): its projection is a constraint row.
    """

    def __init__(  # noqa: PLR0917
        self,
        surfaces: Sequence[FloquetSurfaceCoupling],
        orders: dict[str, SurfaceOrders],
        row: int,
        built: EngineMesh,
        order: int,
        real_space: ngs.FESpace,
        model: Model,
    ) -> None:
        self.surfaces = list(surfaces)
        self.orders, self.row = orders, row
        self.built, self.order = built, order
        self.space, self.model = real_space, model
        for s in self.surfaces:
            if s.infinite.any():
                k, c = np.argwhere(s.infinite)[0]
                found = orders[s.surface]
                label = found.orders[c // 2]
                raise NotImplementedError(
                    f"the node coordinates cannot be differentiated here: the "
                    f"{POLARIZATIONS[c % 2]} order {label} of surface "
                    f"{s.surface!r} is exactly grazing (gamma = 0) at "
                    f"{s.omegas[k] / (2 * math.pi):g} Hz, where its shift is "
                    "infinite and the solve holds it as a constraint row. Move "
                    "the frequency or the wave vector off the anomaly, or hold "
                    "the nodes with jax.lax.stop_gradient."
                )
        self.v = {}
        for s in self.surfaces:
            if s.projections is None:  # pragma: no cover - built by floquet_couplings
                raise ValueError("a Floquet surface coupling holds no projections")
            self.v[s.surface] = s.projections
        self.y = {k: np.zeros_like(v) for k, v in self.v.items()}

    @property
    def active(self) -> bool:
        """Whether there is a Floquet surface."""
        return bool(self.surfaces)

    def collect(
        self,
        n: int,
        omega: float,
        pair: Any,
        ports: Any,
        cotangents: dict[str, np.ndarray],
    ) -> None:
        r"""Add frequency ``n``'s :math:`\alpha_c+\bar\beta_c` to :math:`Y_c`.

        Args:
            n: The frequency's index in the problem's grid.
            omega: The angular frequency.
            pair: The frequency's `FieldPair` on the unpaired space.
            ports: The port network (`gfem._engine.port_network.PortNetwork`).
            cotangents: The cotangents by output name.
        """
        columns = list(ports.columns)
        width = len(columns)
        left = -np.asarray(pair.left)  # conj(P) Lambda, unpaired
        right = np.asarray(pair.right)  # P x, unpaired
        # no source column reaches the node pass: a periodic model refuses
        # incident fields, and the nodes are refused beside a dipole, a current
        # or a polarization source; the S cotangent is the only reading
        ct_s = cotangents.get("s")
        d = ports.deembedding[n]
        w_s = None
        if ct_s is not None and width:
            w_s = np.asarray(ct_s[n]) * d[:, None] * d[columns][None, :]
        for s in self.surfaces:
            v = self.v[s.surface]
            shift = s.shift_at(omega)
            a = v.conj().T @ right  # (2 n_o, q): v^H xi
            b = v.T @ left  # (2 n_o, q): l^T v
            alpha = -(left @ a.T) * shift[None, :]
            beta = -(right @ b.T) * shift[None, :]
            for c in s.ports:
                if c.index in columns:
                    alpha[:, c.column] += (
                        c.excitation(omega) * left[:, columns.index(c.index)]
                    )
                f = c.functional(omega)
                if f and w_s is not None:
                    beta[:, c.column] += f * (right[:, :width] @ w_s[c.index])
            self.y[s.surface] += alpha + beta.conj()

    def nodes(self) -> np.ndarray:
        """The projections' node cotangent, ``(n_nodes, 3)``, per m."""
        built = self.built
        space = velocity_space(built)
        w = space.TestFunction()
        form = ngs.LinearForm(space)
        for s in self.surfaces:
            so = self.orders[s.surface]
            ds = _pinned_ds(built, self.order, so.face.surface)
            kappa = so.rows.wave_vector[self.row] * built.scale  # rad per file unit
            references = (so.rows.te[self.row], so.rows.tm[self.row])
            y = self.y[s.surface]
            re = _grid_fields(self.space, np.ascontiguousarray(y.real))
            im = _grid_fields(self.space, np.ascontiguousarray(y.imag))
            lagrangian = None
            for o, k in enumerate(kappa):
                phase = k[0] * ngs.x + k[1] * ngs.y + k[2] * ngs.z
                cos, sin = ngs.cos(phase), ngs.sin(phase)
                for p, reference in enumerate(references):
                    e = ngs.CF(tuple(float(c) for c in reference[o]))
                    c = 2 * o + p
                    # Re[(Yr + i Yi)(cos - i sin)] = Yr cos + Yi sin
                    part = (re[c].Trace() * e) * cos + (im[c].Trace() * e) * sin
                    lagrangian = part if lagrangian is None else lagrangian + part
            if lagrangian is not None:
                form += (lagrangian * ds).DiffShape(w)
        return assembled_nodes(self.model, built, space, form)


def check_excitable(
    table: dict[str, SurfaceOrders], excite: Sequence[str], frequency: Sequence[float]
) -> None:
    r"""Raise for an excited Floquet port that cannot carry an incident wave.

    A port cannot when its face's medium absorbs (an incident plane wave from
    inside an absorbing medium grows without bound, and with a complex
    admittance the incident and reflected waves interfere, so :math:`|S|^2`
    is no longer a power), or when its order does not propagate somewhere.
    A port that keeps its order (``allow_evanescent``) is a reciprocal
    pseudo-wave: it is fed from a finite section, carries no power claim, and
    is excitable on a lossless or an absorbing face wherever its order does not
    graze exactly (:math:`\gamma\ne0`).

    Raises:
        ValueError: An excited Floquet port sits on an absorbing face, or its
            order has gamma² >= 0 at a frequency of the grid: it carries no
            incident power there; a kept port raises only at exact grazing.
            Raised for the whole sweep, before any factorization.
    """
    propagating = {}
    absorbing = {}
    kept = {}
    for surface_orders in table.values():
        for port in surface_orders.ports:
            o = surface_orders.orders.index(port.order)
            p = POLARIZATIONS.index(port.polarization)
            propagating[port.name] = (
                port,
                surface_orders.face.surface,
                surface_orders.rows.propagating[:, o, p],
            )
            if port.allow_evanescent:
                # exact grazing is where the pseudo-wave's row and load vanish
                kept[port.name] = surface_orders.rows.gamma[:, o, p] != 0
            elif surface_orders.lossy:
                absorbing[port.name] = surface_orders.face.surface
    always = [
        n for n, (_, _, ok) in propagating.items() if ok.all() and n not in absorbing
    ]
    listed = ", ".join(repr(p) for p in always)
    for name in excite:
        if name in kept:
            ok = kept[name]
            if ok.all():
                continue
            port, surface, _ = propagating[name]
            freqs = ", ".join(
                hertz(f) for f, good in zip(frequency, ok, strict=True) if not good
            )
            m, n = port.order
            raise ValueError(
                f"FloquetPort {name!r} (order ({m}, {n}), {port.polarization}) "
                f"keeps its order but cannot be excited at {freqs}: the order "
                f"grazes exactly (gamma = 0) in the medium behind {surface!r} "
                "there, where its pseudo-wave vanishes. Move the frequency or "
                "the wave vector off the Rayleigh anomaly."
            )
        if name in absorbing:
            m, n = propagating[name][0].order
            remedy = (
                f"Excite a port on a lossless face, e.g. Driven(..., excite=[{listed}])"
                if always
                else "Excite a port on a lossless face"
            )
            raise ValueError(
                f"FloquetPort {name!r} (order ({m}, {n}), "
                f"{propagating[name][0].polarization}) cannot be excited: the "
                f"medium behind {absorbing[name]!r} absorbs, so an incident "
                "plane wave from inside it is unbounded and |S|^2 would not be "
                f"a power. {remedy}; this port still reads its order's power, "
                "and excite=None excites every port, this one included."
            )
    for name in excite:
        if name not in propagating or name in kept:
            continue
        port, surface, ok = propagating[name]
        if ok.all():
            continue
        freqs = ", ".join(
            hertz(f) for f, good in zip(frequency, ok, strict=True) if not good
        )
        m, n = port.order
        raise ValueError(
            f"FloquetPort {name!r} (order ({m}, {n}), {port.polarization}) cannot "
            f"be excited at {freqs}: the order is evanescent or grazing in the "
            f"medium behind {surface!r} there and carries no incident power. "
            "Excite only orders that propagate over the whole sweep, e.g. "
            f"Driven(..., excite=[{listed}]), or narrow the frequency grid."
        )
