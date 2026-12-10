"""The loads of the mode-field adjoint for the eigenmode ratios.

The ratios on an `EigenmodeResult` (``q_port``, ``participation``,
``bulk_participation``, ``principal_participation``,
``sheet_participation``) are scale- and phase-invariant functions of a
mode ``(k, u)``: quadratic forms of ``u`` over the electric energy

    E = 1/2 eps0 int Re(eps_r) |u|^2 + sum_ports C_p |V_p|^2 / 2
        + sum_sheets 1/2 eps0 scale u^H A_C u

(``V_p = l_p^T u`` the port voltage, ``A_C`` a capacitive sheet's C piece),
the full device's across symmetry planes: the meshed volume and sheets
count ``images`` times (``2^n`` for ``n`` planes), the ports' ``C |V|^2 / 2``
once (a full port's C at its full V),
and ``Re k``. On a permittivity law region ``Re(eps_r)`` is the
energy permittivity eps_W at the mode's ``Re omega``: the region's
form is built on eps_inf (`gfem._engine.eigen.real_eps`) and scaled by
``s = eps_W / eps_inf`` per mode, so its explicit term's weight carries
``s`` and ``kappa`` gains ``1/2 dG/dE_r dE_r/dRe k`` with ``dE_r/dRe k =
1/2 eps0 (d eps_W / d omega) (c / scale) int_r |u|^2``. A sheet's
participation is its L piece's form ``u^H A_L u / (2 mu0 scale
Re(omega)^2 E)``. A real objective ``G = sum ct g`` of them gives the load
of the mode-field adjoint: its Wirtinger partial ``w = dG/du`` (``dG = 2
Re(w^T du + kappa dk) + ...``),
``kappa = dG/dk``, and the explicit terms, the derivative of ``G`` by each
energy part at fixed ``u``. Scale and phase invariance give ``u^T w = 0``, so
the normalization multipliers vanish and the adjoint's right-hand side is
``w`` itself.

The normalized field ``e`` itself (``e_fields[m].coefficients``, and through
it `gfem.Field.at` and `gfem.interface_participation`) is not invariant: it
is the mode scaled to ``u^H W u = E`` (1 J, ``W`` the energy's Hermitian
form) with ``u^T B u`` real and positive (``B = int Re(eps_r) u . v``, the
phase rule of the forward; eps_inf on a law region, frequency-free). A
cotangent ``ct`` on it pairs as ``dG = Re(ct^T de)`` (JAX's convention,
unconjugated), so its ``w`` is ``ct / 2``, and with ``s = u^T w`` the
normalization multipliers

    mu1 = -Re(s) / E,    mu2 = Im(s) / (u^T B u)

give the adjoint's right-hand side ``r = w + mu1 conj(W u) - i mu2 B u``
(``u^T r = 0``) and the explicit terms ``mu1 u^H (dW/dp) u + mu2 Im(u^T
(dB/dp) u)``: ``mu1`` adds to ``dG`` by the energy, and ``mu2`` weighs the
pair ``(u, u)`` on the same ``Re(eps_r)`` terms with ``-i mu2``.

The explicit part is contracted by the sensitivity kernel through one
`gfem._engine.sensitivity.energy_term` per region (``Re(eps_r)`` there) and
per principal axis of an anisotropic region, weighted by ``1/2 eps0 scale``
times ``dG`` by that part's energy: a pair ``(conj(u), u)``. Every element
lies in one region, so the whole energy's derivative is spread over the
region terms. The sheets' L and C pieces are explicit too, through the
same pair weighted by piece name: the kernel's sheet pass gives their fill
derivative and its node pass their transport, as for the operator, and its
lumped pass their derivative in the sheet's L and C (each piece is
proportional to ``1 / L_s`` or ``C_s``). A lumped port's L and C enter the
ratios through no piece (``1 / L`` in its participation, ``C |V|^2 / 2`` in
the energy), so their explicit terms are scalars (`Load.lumped`) the rule
adds to the lumped pass's values.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np
import scipy.constants as const

from gfem._engine import dispersion, terms
from gfem._engine.driven import DrivenOperator
from gfem._engine.eigen import energy_parts, energy_parts_hz
from gfem._engine.port_term import PortTerm
from gfem._engine.sensitivity import Derivative, Term, energy_term
from gfem._sign import largest_entry
from gfem.errors import NonDifferentiableError
from gfem.model import Model

__all__ = ["Load", "Ratios", "energy_name", "sheet_capacitors", "sheet_inductors"]

#: The prefix of the explicit energy terms' names (no piece has it).
_ENERGY = "mode energy"


def energy_name(region: str, axis: int | None = None) -> str:
    """The name of a region's (or one of its principal axes') energy term."""
    if axis is None:
        return f"{_ENERGY} {region}"
    return f"{_ENERGY} {region} axis {axis}"


def _add_region(
    terms: dict[str, Any], region: str, mode: _Mode, r: int, weight: float
) -> None:
    """Add region ``r``'s energy term at ``weight`` times its energy factor.

    A region's one term at its factor, or each axis term of a tensor of laws
    at the axis's own factor.
    """
    factors = mode.axis_factor[r]
    if factors is None:
        name = energy_name(region)
        terms[name] = terms.get(name, 0.0) + weight * mode.factor[r]
        return
    for j, f in enumerate(factors):
        name = energy_name(region, j)
        terms[name] = terms.get(name, 0.0) + weight * f


def sheet_capacitors(op: DrivenOperator) -> list[int]:
    """The index of each capacitive `Impedance`'s C piece in ``op``."""
    return [
        k
        for k, piece in enumerate(op.pieces)
        if piece.lumped is not None
        and piece.lumped.kind[0] == "boundary"
        and piece.lumped.kind[2] == "capacitance"
    ]


def sheet_inductors(op: DrivenOperator, surfaces: tuple[str, ...]) -> list[int]:
    """The index of each sheet's L piece (``"impedance <surface> L"``) in ``op``."""
    index = {piece.name: k for k, piece in enumerate(op.pieces)}
    return [index[f"impedance {surface} L"] for surface in surfaces]


@dataclasses.dataclass(frozen=True)
class Load:
    """What one mode's cotangents ask of the adjoint.

    Attributes:
        w: ``dG/du`` (Wirtinger, unconjugated pairing) on the solve space.
        kappa: ``dG/dk``.
        energy: The explicit terms: the weight of each energy term
            (`energy_name`) and sheet piece (by name) on the pair
            ``(conj(u), u)``.
        phase: The phase rule's explicit terms: the weight of each region's
            energy term on the pair ``(u, u)`` (empty without a field
            cotangent).
        lumped: The explicit derivative of ``G`` by a lumped port's value at
            fixed ``u`` and ``k``, by ``(port name, "inductance" |
            "capacitance")``: ``-c p / L`` for a participation ``p`` (its
            ``1 / L`` factor), and ``dG/dE |V|^2 / 2`` for a capacitance (the
            port's term of the energy). A sheet's L and C pieces need none: the
            energy pair carries their weights, which the lumped pass contracts.
    """

    w: np.ndarray
    kappa: complex
    energy: dict[str, float]
    phase: dict[str, complex] = dataclasses.field(default_factory=dict)
    lumped: dict[tuple[str, str], float] = dataclasses.field(default_factory=dict)


class Ratios:
    """The ratio outputs' forms on one driven operator, and their loads."""

    def __init__(
        self,
        model: Model,
        op: DrivenOperator,
        *,
        regions: tuple[str, ...],
        anisotropic: tuple[str, ...],
        resistive: tuple[str, ...],
        inductive: tuple[str, ...],
        kinetic: tuple[str, ...] = (),
        coupled: tuple[str, ...] | None = None,
        waves: Mapping[str, tuple[PortTerm, int]] | None = None,
        pair: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        cluster_rtol: float = 0.0,
        polarization: Literal["Ez", "Hz"] | None = None,
    ) -> None:
        r"""The forms on ``op``; ``q_port`` rows follow ``coupled``.

        ``polarization`` is that of a 2D mesh's scalar mode (``None``: a 3D
        mode). In Ez the energy is the 3D one on the scalar field, in J per
        metre (:math:`s^2` per file-unit area). In Hz it is a gradient form
        over :math:`2\varepsilon_0\omega^2` (`unit_at`), and the phase rule is
        the :math:`\operatorname{Re}\mu_r` mass, no longer the energy's regions.

        ``coupled`` (default ``resistive``): the ports with a coupling Q, in
        model order; ``waves`` maps each wave port among them to its
        surface's term and its index there, ``pair`` is the layout's pairing
        of load columns and a state, and ``cluster_rtol`` the relative gap
        under which a wave port's mode is degenerate (`PortTerm.degenerate`).
        """
        built = op.built
        self.regions = regions
        self.anisotropic = anisotropic
        self.resistive = resistive
        self.inductive = inductive
        self.kinetic = kinetic
        self.coupled = resistive if coupled is None else coupled
        self.waves = dict(waves or {})
        self.pair = pair if pair is not None else (lambda a, b: a.T @ b)
        self.cluster_rtol = cluster_rtol
        #: The meshed part's images in the full device: the energies and
        #: sheet forms below are the full device's, ``images`` times the
        #: meshed part's (the port capacitors are the full port's already).
        self.images = 2 ** len(model.symmetry_planes)
        self.polarization = polarization
        #: J per file-unit integral of :math:`\operatorname{Re}\varepsilon_r
        #: |u|^2`, over the images (a 2D mode's per metre of :math:`z`: the area
        #: is :math:`s^2`). In Hz, J per file-unit integral of
        #: :math:`\operatorname{Re}\varepsilon_c / |\varepsilon_c|^2
        #: |\nabla u|^2` and :math:`\omega^2`: see `unit_at`.
        if polarization is None:
            self.unit = self.images * 0.5 * const.epsilon_0 * built.scale
        elif polarization == "Ez":
            self.unit = self.images * 0.5 * const.epsilon_0 * built.scale**2
        else:
            self.unit = self.images / (2 * const.epsilon_0)
        #: rad/s per unit of ``k``.
        self.per_k = const.c / built.scale
        #: The phase rule's parts per region (Hz: the
        #: :math:`\operatorname{Re}\mu_r` mass), or ``None``: the energy's parts,
        #: whose permittivity the phase rule shares.
        self.phase_parts: list | None = None
        if polarization == "Hz":
            self.parts, self.phase_parts = energy_parts_hz(model, op, regions)
            self.axis_parts = []
        else:
            self.parts, self.axis_parts = energy_parts(model, op, regions, anisotropic)
        #: The permittivity law of each law region among ``regions``: their
        #: parts hold eps_inf, scaled to eps_W per mode (`_Mode`).
        regions_laws = dispersion.law_regions(model)
        laws = {lr.region: lr.law for lr in regions_laws if lr.axis is None}
        self.laws = [laws.get(region) for region in regions]
        #: A tensor of laws' regions: each axis's law (``None`` for a constant
        #: entry), and the region's place among ``anisotropic``. Their parts
        #: hold eps_inf per axis; each axis's energy takes its own eps_W.
        by_axis: dict[str, list] = {}
        for lr in regions_laws:
            if lr.axis is not None:
                by_axis.setdefault(lr.region, [None, None, None])[lr.axis] = lr.law
        self.axis_laws = [by_axis.get(region) for region in regions]
        self.axis_place = [
            anisotropic.index(region) if region in by_axis else None
            for region in regions
        ]
        self._op = op
        self.rlc = {data.port.name: data.port.rlc for data in op.ports}
        #: The capacitive sheets' C pieces and the ``kinetic`` sheets' L
        #: pieces: indices in ``op.pieces``.
        self.capacitors = sheet_capacitors(op)
        self.inductors = sheet_inductors(op, kinetic)
        #: The L pieces' form per unit of ``1 / (2 mu0 scale)``.
        self.per_form = self.images / (2 * const.mu_0 * built.scale)

    def unit_at(self, k: complex) -> float:
        r"""The energy's unit of the form integrals at the mode ``k``.

        `unit` in 3D and Ez; in Hz it divides by :math:`\omega^2` at
        :math:`\operatorname{Re}\omega`, the electric field being the gradient
        over :math:`i\omega\varepsilon_0\varepsilon`.
        """
        if self.polarization != "Hz":
            return self.unit
        return self.unit / (k.real * self.per_k) ** 2

    def apply(self, piece: int, u: np.ndarray) -> np.ndarray:
        """``A u`` of ``op``'s piece ``piece``."""
        return self._op.apply(piece, u)

    def piece_name(self, piece: int) -> str:
        """The name of ``op``'s piece ``piece`` (its key in the pairs' weights)."""
        return self._op.pieces[piece].name

    @functools.cached_property
    def voltage(self) -> dict[str, np.ndarray]:
        """Each lumped port's voltage functional ``l`` (built on first use)."""
        op = self._op
        return {
            data.port.name: terms.port_vectors(op.space, op.built, op.order, data)[1]
            for data in op.ports
        }

    def terms(self) -> list[Term]:
        """The explicit energy terms, one per region and per principal axis."""
        if self.polarization == "Hz":
            # the gradient form's coefficient Re(eps_c) / |eps_c|^2 moves with
            # Re(eps_r) only (the loss tangent and the permeability are no
            # input of an Hz mode-field gradient, `Eigenmode2DRule`)
            return [
                Term(
                    energy_name(region),
                    "gradient",
                    coefficient=part.coefficient,
                    derivatives={
                        "eps_r": Derivative(
                            lambda slope=part.slope: slope,  # ty: ignore[unresolved-attribute]
                            holomorphic=False,
                        )
                    },
                )
                for region, part in zip(self.regions, self.parts, strict=True)
            ]
        out = [
            energy_term(energy_name(region), part.coefficient, part.elements)
            for region, part in zip(self.regions, self.parts, strict=True)
        ]
        for region, parts in zip(self.anisotropic, self.axis_parts, strict=True):
            out += [
                energy_term(
                    energy_name(region, part.axis),
                    part.coefficient,
                    part.elements,
                    axis=part.axis,
                )
                for part in parts
            ]
        return out

    def voltages(self, u: np.ndarray) -> dict[str, complex]:
        """Each lumped port's voltage ``l^T u``."""
        return {name: complex(v @ u) for name, v in self.voltage.items()}

    def load(
        self,
        u: np.ndarray,
        k: complex,
        ct: Mapping[str, np.ndarray],
        *,
        mode: int,
        field: np.ndarray | None = None,
        gauge: Literal["energy", "largest"] = "energy",
    ) -> Load:
        r"""The load of the cotangents ``ct`` on the mode ``(k, u)``.

        Args:
            u: The mode on the solve space (any scale for the ratios, which
                are invariant; the normalized mode with a ``field``
                cotangent).
            k: Its eigenvalue.
            ct: This mode's cotangents by output: ``"q_port"`` ``(n_coupled,)``,
                ``"participation"`` ``(n_inductive,)``, ``"bulk"``
                ``(n_regions,)``, ``"principal"`` ``(n_anisotropic, 3)``,
                ``"sheet"`` ``(n_kinetic,)``; a missing output carries none.
            mode: The mode's index, for the error message.
            field: The cotangent on the normalized field's coefficients
                (solve space, complex), or ``None``.
            gauge: The phase rule of the normalized field: ``"energy"``
                (:math:`u^\mathsf{T} B u` real and positive) or
                ``"largest"`` (a Bloch mode: the largest solve-space
                coefficient real and positive).

        Raises:
            NonDifferentiableError: A nonzero cotangent on an infinite
                ``q_port`` (no voltage on the port, no amplitude on a wave
                port's mode), or on a wave port's whose mode is degenerate
                at ``k``.
        """
        mode_state = _Mode(self, u, k)
        partials = _Partials(self)
        bulk = ct.get("bulk")
        if bulk is not None:
            for r, c in enumerate(bulk):
                partials.share(c, mode_state, r, mode_state.region_energy[r])
        principal = ct.get("principal")
        if principal is not None and np.any(principal):
            mode_state.apply_axes(self)
            for (r, a), share in np.ndenumerate(mode_state.axis_energy):
                partials.share(principal[r, a], mode_state, (r, a), share)
        slopes: dict[int, tuple] = {}
        for c, name in zip(ct.get("q_port", ()), self.coupled, strict=False):
            if c:
                self._q_port(c, mode_state, partials, name, slopes, mode=mode)
        for c, name in zip(ct.get("participation", ()), self.inductive, strict=False):
            if c:
                partials.participation(c, mode_state, name)
        for s, c in enumerate(ct.get("sheet", ())):
            if c:
                partials.sheet(c, mode_state, s)
        load = partials.load(mode_state)
        if field is None or not np.any(field):
            return load
        return _normalized(self, mode_state, load, field, gauge)

    def _q_port(
        self,
        c: float,
        mode_state: _Mode,
        partials: _Partials,
        name: str,
        slopes: dict[int, tuple],
        *,
        mode: int,
    ) -> None:
        """``c`` times port ``name``'s ``q_port`` into ``partials``.

        A wave port's reads ``slopes``, which keeps each surface's
        `PortTerm.power_slopes` and `PortTerm.degenerate` for the mode, by
        the term's identity.

        Raises:
            NonDifferentiableError: An infinite ``q_port``, or a wave port's
                mode degenerate at ``k``.
        """
        if name not in self.waves:
            partials.q_port(c, mode_state, name, index=mode)
            return
        term, p = self.waves[name]
        k, u = mode_state.k, mode_state.u
        if id(term) not in slopes:
            slopes[id(term)] = (
                *term.power_slopes(k, u, self.pair),
                term.degenerate(k, self.cluster_rtol),
            )
        power, d_x, d_k, degenerate = slopes[id(term)]
        if p in degenerate:
            raise NonDifferentiableError(
                f"NonDifferentiableError: q_port[{name!r}] of mode {mode} has no "
                "derivative: the port's mode is degenerate with another mode of "
                "its surface at the resonance (relative gap under "
                f"SolverOptions.cluster_rtol={self.cluster_rtol:g}), so its shape "
                "has no derivative in the frequency. Differentiate omega or q "
                "instead, or wrap q_port in jax.lax.stop_gradient."
            )
        partials.wave_q_port(
            c, mode_state, name, (power[p], d_x[:, p], d_k[p]), index=mode
        )


class _Mode:
    """One mode's quadratic forms: port voltages, region and axis energies."""

    def __init__(self, ratios: Ratios, u: np.ndarray, k: complex) -> None:
        self.u = u
        self.k = k
        #: The energy's unit at this mode (`Ratios.unit_at`).
        self.unit = ratios.unit_at(k)
        self.volts = ratios.voltages(u)
        self.region_applied = [part.apply(u) for part in ratios.parts]
        #: The phase rule's form on the mode: the energy's regions, or Hz's mass.
        self.phase_applied = (
            self.region_applied
            if ratios.phase_parts is None
            else [part.apply(u) for part in ratios.phase_parts]
        )
        forms = np.array([float(np.real(np.conj(u) @ a)) for a in self.region_applied])
        #: Each region part's factor to its energy weight (eps_W / eps_inf on
        #: a law region, 1 elsewhere), and its energy's derivative in Re k.
        self.factor = np.ones(len(forms))
        self.slope = np.zeros(len(forms))
        omega = k.real * ratios.per_k
        #: The principal axes' parts on the mode, and their energies.
        self.axis_applied: list[list[np.ndarray]] = [[] for _ in ratios.anisotropic]
        self.axis_energy = np.zeros((len(ratios.anisotropic), 3))
        #: Each principal axis's factor to its energy weight (1 off a tensor
        #: of laws) and its energy's derivative in Re k.
        self.axis_weight = np.ones((len(ratios.anisotropic), 3))
        self.axis_slope = np.zeros((len(ratios.anisotropic), 3))
        #: A tensor of laws' region: its axes' factors (1 on a constant
        #: entry), else ``None``. Its energy is the sum over the axes of the
        #: factor times the axis's eps_inf energy: no one factor scales the
        #: region's part.
        self.axis_factor: list[Any] = [None] * len(forms)
        if any(laws is not None for laws in ratios.axis_laws):
            self.apply_axes(ratios)
        for r, law in enumerate(ratios.laws):
            if law is not None:
                eps_inf = float(law.eps_inf)
                self.factor[r] = dispersion.energy_eps(law, omega) / eps_inf
                self.slope[r] = (
                    self.unit
                    * forms[r]
                    * dispersion.d_energy_eps(law, omega)
                    * ratios.per_k
                    / eps_inf
                )
        self.region_energy = self.unit * self.factor * forms
        if ratios.polarization == "Hz":
            # the 1 / omega^2 of the Hz energy's unit
            self.slope = self.slope - 2 * self.region_energy / k.real
        for r, laws in enumerate(ratios.axis_laws):
            if laws is None:
                continue
            a = ratios.axis_place[r]
            factor = np.ones(3)
            for j, law in enumerate(laws):
                if law is not None:
                    eps_inf = float(law.eps_inf)
                    factor[j] = dispersion.energy_eps(law, omega) / eps_inf
                    self.axis_slope[a, j] = (
                        self.axis_energy[a, j]
                        * dispersion.d_energy_eps(law, omega)
                        * ratios.per_k
                        / eps_inf
                    )
            self.axis_factor[r] = factor
            self.axis_weight[a] = factor
            self.slope[r] = self.axis_slope[a].sum()
            self.axis_energy[a] *= factor
            self.region_energy[r] = self.axis_energy[a].sum()
        #: Each region part applied with its energy weight: ``factor`` times
        #: the part, or the axes' parts at their factors.
        self.weighted = [self._weigh(ratios, r) for r in range(len(forms))]
        self.capacitors = {
            name: rlc[2] for name, rlc in ratios.rlc.items() if rlc[2] is not None
        }
        #: The capacitive sheets' C pieces on the mode, and their energies.
        self.sheet_applied = [ratios.apply(piece, u) for piece in ratios.capacitors]
        self.sheet_energy = [
            self.unit * float(np.real(np.conj(u) @ a)) for a in self.sheet_applied
        ]
        #: The kinetic sheets' L pieces on the mode, and their forms.
        self.inductor_applied = [ratios.apply(piece, u) for piece in ratios.inductors]
        self.inductor_form = [
            float(np.real(np.conj(u) @ a)) for a in self.inductor_applied
        ]
        #: The mode energy, J.
        self.energy = (
            self.region_energy.sum()
            + sum(
                0.5 * c * abs(self.volts[name]) ** 2
                for name, c in self.capacitors.items()
            )
            + sum(self.sheet_energy)
        )
        self.omega = k.real * ratios.per_k

    def _weigh(self, ratios: Ratios, r: int) -> np.ndarray:
        """Region ``r``'s part applied to the mode, at its energy weight."""
        factors = self.axis_factor[r]
        if factors is None:
            return self.factor[r] * self.region_applied[r]
        axes = self.axis_applied[ratios.axis_place[r]]  # ty: ignore[invalid-argument-type]
        return sum(
            (f * x for f, x in zip(factors, axes, strict=True)),
            np.zeros_like(self.region_applied[r]),
        )

    def apply_axes(self, ratios: Ratios) -> None:
        """The principal axes' parts on the mode, and their energies."""
        for r, parts in enumerate(ratios.axis_parts):
            self.axis_applied[r] = [part.apply(self.u) for part in parts]
            self.axis_energy[r] = self.axis_weight[r] * [
                self.unit * float(np.real(np.conj(self.u) @ a))
                for a in self.axis_applied[r]
            ]


class _Partials:
    """``dG`` by the energy, each region's and axis's part, each ``|V|^2``, ``k``."""

    def __init__(self, ratios: Ratios) -> None:
        self.ratios = ratios
        self.energy = 0.0
        self.region = np.zeros(len(ratios.regions))
        self.axis = np.zeros((len(ratios.anisotropic), 3))
        self.volts2 = dict.fromkeys(ratios.voltage, 0.0)
        self.inductor = np.zeros(len(ratios.kinetic))
        self.kappa: complex = 0.0
        #: ``dG/du`` of the terms no energy form carries (a wave port's power).
        self.w = None
        #: ``dG`` by each inductive port's ``L`` at fixed ``u`` and ``k``.
        self.inductance = dict.fromkeys(ratios.inductive, 0.0)

    def share(self, c: float, mode: _Mode, where: int | tuple, value: float) -> None:
        """``c`` times a share ``value / E`` of a region (or axis ``where``)."""
        if not c:
            return
        if isinstance(where, tuple):
            self.axis[where] += c / mode.energy
        else:
            self.region[where] += c / mode.energy
        self.energy -= c * value / mode.energy**2

    def q_port(self, c: float, mode: _Mode, name: str, *, index: int) -> None:
        """``c`` times ``q = omega 2 R E / |V|^2`` (mode ``index``, for messages)."""
        v2 = abs(mode.volts[name]) ** 2
        if v2 == 0:
            raise NonDifferentiableError(
                f"NonDifferentiableError: q_port[{name!r}] of mode {index} is "
                "infinite: the mode puts no voltage on the port, and an infinite "
                f"value has no derivative. Differentiate 1 / q_port[{name!r}] "
                "instead, whose value there is an exact 0 (and the sum of 1 / Q "
                "terms is what a loss objective wants anyway)."
            )
        q = mode.omega * 2 * self.ratios.rlc[name][0] * mode.energy / v2
        self.energy += c * q / mode.energy
        self.volts2[name] -= c * q / v2
        self.kappa += c * q / (2 * mode.k.real)

    def wave_q_port(
        self, c: float, mode: _Mode, name: str, power: tuple, *, index: int
    ) -> None:
        """``c`` times ``q = omega E / P`` of a wave port.

        ``power``: ``P`` and its Wirtinger partials in ``u`` and ``k``
        (`PortTerm.power_slopes`); ``index`` the mode, for messages.
        """
        value, d_x, d_k = power
        if not value > 0:
            raise NonDifferentiableError(
                f"NonDifferentiableError: q_port[{name!r}] of mode {index} is "
                "infinite: the mode carries no power out through the port's "
                "mode, and an infinite value has no derivative. Differentiate "
                f"1 / q_port[{name!r}] instead, whose value there is an exact 0 "
                "(and the sum of 1 / Q terms is what a loss objective wants "
                "anyway)."
            )
        q = mode.omega * mode.energy / value
        self.energy += c * q / mode.energy
        self.kappa += c * q / (2 * mode.k.real) - c * q / value * d_k
        w = -c * q / value * d_x
        self.w = w if self.w is None else self.w + w

    def participation(self, c: float, mode: _Mode, name: str) -> None:
        """``c`` times ``p = sign(Re V) |V|^2 / (2 omega^2 L E)``."""
        sign = math.copysign(1.0, mode.volts[name].real)
        inductance = self.ratios.rlc[name][1]
        factor = sign / (2 * mode.omega**2 * inductance * mode.energy)
        g = factor * abs(mode.volts[name]) ** 2
        self.energy -= c * g / mode.energy
        self.volts2[name] += c * factor
        self.kappa -= c * g / mode.k.real
        self.inductance[name] -= c * g / inductance

    def sheet(self, c: float, mode: _Mode, s: int) -> None:
        """``c`` times sheet ``s``'s ``p = u^H A_L u / (2 mu0 scale omega^2 E)``."""
        factor = self.ratios.per_form / (mode.omega**2 * mode.energy)
        g = factor * mode.inductor_form[s]
        self.energy -= c * g / mode.energy
        self.inductor[s] += c * factor
        self.kappa -= c * g / mode.k.real

    def load(self, mode: _Mode) -> Load:
        """The load: ``w``, ``kappa`` and the energy terms' weights.

        ``w = dG/du``, with ``d(u^H A u)/du = conj(A u)`` (``A`` real
        symmetric) and ``d|V|^2/du = conj(V) l``.
        """
        ratios = self.ratios
        w = np.zeros_like(mode.u, dtype=complex)
        if self.w is not None:
            w += self.w
        weights = {}
        whole = self.region + self.energy
        for r, (region, c) in enumerate(zip(ratios.regions, whole, strict=True)):
            if c:
                w += c * mode.unit * np.conj(mode.weighted[r])
                _add_region(weights, region, mode, r, c * mode.unit)
        # a law region's energy depends on Re k through eps_W
        kappa = self.kappa + 0.5 * float(whole @ mode.slope)
        for (r, a), c in np.ndenumerate(self.axis):
            if c:
                scale = mode.unit * mode.axis_weight[r, a]
                w += c * scale * np.conj(mode.axis_applied[r][a])
                name = energy_name(ratios.anisotropic[r], a)
                weights[name] = weights.get(name, 0.0) + c * scale
                # a tensor of laws' axis energy depends on Re k through eps_W
                kappa += 0.5 * c * mode.axis_slope[r, a]
        # the energy's sheet terms, and the sheets' L forms
        sheets = [
            (piece, applied, self.energy * mode.unit)
            for piece, applied in zip(
                ratios.capacitors, mode.sheet_applied, strict=True
            )
        ] + list(
            zip(ratios.inductors, mode.inductor_applied, self.inductor, strict=True)
        )
        for piece, applied, c in sheets:
            if c:
                w += c * np.conj(applied)
                weights[ratios.piece_name(piece)] = c
        volts2 = dict(self.volts2)
        for name, c in mode.capacitors.items():
            volts2[name] += self.energy * 0.5 * c
        for name, c in volts2.items():
            if c:
                w += c * np.conj(mode.volts[name]) * ratios.voltage[name]
        # the explicit lumped terms: participation's 1 / L, the energy's C |V|^2 / 2
        lumped = {(name, "inductance"): c for name, c in self.inductance.items() if c}
        for name in mode.capacitors:
            c = self.energy * 0.5 * abs(mode.volts[name]) ** 2
            if c:
                lumped[name, "capacitance"] = c
        return Load(w=w, kappa=complex(kappa), energy=weights, lumped=lumped)


def _normalized(
    ratios: Ratios,
    mode: _Mode,
    load: Load,
    field: np.ndarray,
    gauge: Literal["energy", "largest"] = "energy",
) -> Load:
    r"""``load`` plus a cotangent ``field`` on the normalized mode :math:`u`.

    :math:`w = \text{field} / 2` (:math:`\mathrm{d}G =
    \operatorname{Re}(\text{field}^T \mathrm{d}u)`), and the normalization
    multipliers of the module docstring: :math:`\mu_1` on
    :math:`\mathrm{d}G` by the energy (:math:`\overline{W u}` in :math:`w`,
    :math:`\mu_1` times the unit pair on each region's and capacitive
    sheet's :math:`(\bar u, u)` pair), :math:`\mu_2` on the phase rule
    (:math:`-i \mu_2 B u` in :math:`w`, :math:`-i \mu_2` on each region's
    :math:`(u, u)` pair). :math:`s = u^T w` is taken over the whole
    :math:`w`, whose ratio part has :math:`u^T w = 0` up to round-off.

    With the ``"largest"`` gauge (a Bloch mode: the largest solve-space
    coefficient :math:`u_i` real and positive, :math:`i` locally constant),
    :math:`\mu_2 = \operatorname{Im}(s) / u_i` and the multiplier is
    :math:`-i \mu_2 e_i`, a unit vector independent of the design: no
    :math:`B` term and no phase pair. The energy's multiplier is the same.
    """
    u = mode.u
    w = load.w + 0.5 * field
    s = complex(u @ w)
    mu1 = -s.real / mode.energy
    if gauge == "largest":
        i = largest_entry(u)
        multiplier = np.zeros_like(u, dtype=complex)
        multiplier[i] = 1.0
        mu2 = s.imag / float(np.real(u[i]))
    else:
        multiplier = sum(mode.phase_applied, np.zeros_like(u, dtype=complex))
        mu2 = s.imag / float(np.real(u @ multiplier))
    # conj(W u): the energy's Wirtinger partial (volume, port capacitors and
    # capacitive sheets); W weighs a law region with eps_W, B with eps_inf
    w_u = mode.unit * np.conj(
        sum(
            mode.weighted,
            np.zeros_like(u, dtype=complex),
        )
    )
    for name, c in mode.capacitors.items():
        w_u = w_u + 0.5 * c * np.conj(mode.volts[name]) * ratios.voltage[name]
    for applied in mode.sheet_applied:
        w_u = w_u + mode.unit * np.conj(applied)
    w = w + mu1 * w_u - 1j * mu2 * multiplier
    energy = dict(load.energy)
    for piece in ratios.capacitors:
        name = ratios.piece_name(piece)
        energy[name] = energy.get(name, 0.0) + mu1 * mode.unit
    phase = {}
    for r, region in enumerate(ratios.regions):
        _add_region(energy, region, mode, r, mu1 * mode.unit)
        if gauge == "energy" and ratios.phase_parts is None:
            phase[energy_name(region)] = -1j * mu2
    # mu1 u^H (dW/dC) u: a capacitive port's term of the energy
    lumped = dict(load.lumped)
    for name in mode.capacitors:
        key = (name, "capacitance")
        lumped[key] = lumped.get(key, 0.0) + mu1 * 0.5 * abs(mode.volts[name]) ** 2
    # mu1 dE/dRe k: a law region's eps_W
    kappa = load.kappa + 0.5 * mu1 * float(mode.slope.sum())
    return Load(w=w, kappa=kappa, energy=energy, phase=phase, lumped=lumped)
