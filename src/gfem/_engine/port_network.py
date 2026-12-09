"""The port network of a driven solve: S forward and S adjoint in one place.

Every port enters S twice, both affine in ω: through its incident wave's
right-hand side (one column per excited port) and through its S
functional (one row of S per port: ``1 / sqrt(2 R)`` times the port
voltage for a lumped port, the biorthogonal projection on its mode for a
wave port, `gfem._engine.wave_ports`). A `PortNetwork` holds them with the
reference impedances ``z_ref`` and the wave ports' de-embedding, and
answers what S is and what an S cotangent asks of the solver: S from the
outgoing waves (`PortNetwork.scattering`), and the split of a cotangent on
S into adjoint columns given by reciprocity, adjoint loads and undefined
columns (`split_cotangent`).

Reciprocity: with ``A`` complex symmetric and port i's S functional
``f_i`` parallel to its excitation ``b_i`` (every lumped port; a lone wave
port on its surface, lossy or not), ``A^-1 f_i`` is port i's own solution
scaled, so its row needs no adjoint solve. With a Bloch wave vector
``A(k)^T = A(-k)``: port i's adjoint is its own solution at -k, which a
sweep at k does not have, so the network takes no shortcut there
(`PortNetwork.reciprocal`) and every row with a cotangent is an adjoint
load. A port without a resistance
has no reference impedance: its S row and ``z_ref`` are NaN, and a
cotangent on that row makes the gradient NaN like the value.

A row that reciprocity does not cover needs its own adjoint solution: the
row of a lumped port that is not excited, or of a wave port on a shared
surface, whose functional mixes the surface's modes. A uniform sweep
solves it in the backward pass; an adaptive sweep, whose backward has no
full-size solver, solves these S functionals at every sample and adds them
to its basis
(`PortNetwork.adjoint_loads`).

The network only consumes the wave port couplings and holds them once: a
wave port's output term reads them as they are, a Floquet
port's conjugated on the fly (`AffineTerm.conjugate`). The system operator
(`gfem._engine.system_operator`) solves with the same couplings.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from gfem import _mpi
from gfem._boundaries import LumpedPort, Port, WavePort
from gfem._engine import terms
from gfem._engine.floquet_ports import FloquetPortCoupling, FloquetSurfaceCoupling
from gfem._engine.wave_ports import PortSurfaceCoupling, WavePortCoupling
from gfem._linalg.layout import ONE_PROCESS, DofLayout
from gfem._sweep.adaptive import AffineTerm
from gfem.model import Model

if TYPE_CHECKING:
    from gfem._engine.driven import DrivenOperator

__all__ = [
    "PARALLEL_RTOL",
    "CotangentSplit",
    "PortNetwork",
    "PortSolutions",
    "complex_reference",
    "parallel_scale",
    "resistance",
    "split_cotangent",
]

#: A port's S functional counts as parallel to its excitation (so its
#: adjoint is the port's own solution scaled) to this relative residual.
PARALLEL_RTOL = 1e-10


def complex_reference(ports: Sequence[Port], floquet_may_absorb: bool = False) -> bool:
    """Whether ``z_ref`` is complex.

    True when some `WavePort` has a ``voltage_path`` (its reference is its
    mode's complex ``Z_PV``), or when the medium behind some Floquet surface
    that has ports may absorb (a Floquet order's reference is then
    :math:`1/Y`, complex). Every other port's is real (a resistance, a
    lossless Floquet order's wave impedance) or NaN. Static: JAX needs the
    dtype before the solve, so it reads the structure of the media, not
    their values.

    Args:
        ports: The model's ports.
        floquet_may_absorb: Whether a Floquet surface's medium may absorb
            (`gfem._floquet.FloquetFace.may_absorb`).
    """
    return floquet_may_absorb or any(
        isinstance(p, WavePort) and p.voltage_path is not None for p in ports
    )


def resistance(port: Port) -> float:
    """A lumped port's resistance in ohm, NaN without one (an undefined S row)."""
    if not isinstance(port, LumpedPort):  # pragma: no cover - refused earlier
        return math.nan
    r = port.rlc[0]
    return math.nan if r is None else r


def parallel_scale(
    functional: np.ndarray, excitation: np.ndarray, layout: DofLayout = ONE_PROCESS
) -> complex | None:
    """``c`` with ``functional = c excitation`` to `PARALLEL_RTOL`, else ``None``.

    True for every lumped port and every wave port, lone or shared: a wave
    port's functional is row k of ``R⁻¹ Hᵀ`` and ``R`` is diagonal by
    reciprocity, lossy or not. Both are load
    columns, so across ranks each product is the layout's agreed one.
    """
    norm = np.real(layout.inner(excitation, excitation))
    if norm == 0:  # pragma: no cover - an excited port always has a load
        return None
    c = layout.inner(excitation, functional) / norm
    residual = layout.norm(functional - c * excitation)
    if residual > PARALLEL_RTOL * layout.norm(functional):
        return None
    return complex(c)


def _reciprocal_scale(
    functional: np.ndarray,
    i: int,
    columns: Sequence[int],
    rhs: np.ndarray,
    layout: DofLayout = ONE_PROCESS,
) -> complex | None:
    """``c`` if port ``i`` is excited, its S functional ``c`` times its excitation.

    Its adjoint is then ``c`` times its own solution (reciprocity). ``None``
    for a port that is not excited or not parallel (`parallel_scale`).

    Args:
        functional: ``(N,)``, port i's S functional.
        i: The port's index.
        columns: The excited ports' indices.
        rhs: ``(N, width)``, the excitations, one column per excited port.
    """
    if i not in columns:
        return None
    return parallel_scale(functional, rhs[:, columns.index(i)], layout)


@dataclasses.dataclass(frozen=True, eq=False)
class CotangentSplit:
    """An S cotangent at one frequency, split for the adjoint.

    Columns are the excited ports.

    Attributes:
        free: ``(N, width)``: the adjoint columns given by reciprocity, no
            solve (zeros without it).
        loads: ``(N, width)``: the right-hand sides of the adjoint solve,
            always finite.
        undefined: ``(width,)`` bool: the columns whose cotangent meets an S
            row of a port without a reference impedance (NaN gradient).
    """

    free: np.ndarray
    loads: np.ndarray
    undefined: np.ndarray


def split_cotangent(
    ct: np.ndarray,
    d: np.ndarray,
    columns: Sequence[int],
    functional: np.ndarray,
    *,
    own: tuple[np.ndarray, np.ndarray] | None = None,
    layout: DofLayout = ONE_PROCESS,
) -> CotangentSplit:
    """Split the cotangent ``ct`` on S at one frequency (see `CotangentSplit`).

    Row i adds ``functional[:, i] ⊗ ct_i`` to the loads, or, with
    reciprocity, ``c x_m ⊗ ct_i`` to the free columns when port i is the
    excited column m and its S functional is ``c`` times its excitation
    (`parallel_scale`). A row without a cotangent is skipped (even where its
    functional is undefined); an undefined row with one marks its nonzero
    columns undefined and adds nothing.

    Args:
        ct: ``(n_ports, width)``, the cotangent on S (de-embedded), its
            columns the excited ports'; a driven block's source columns may
            follow (the cotangent on their port waves, de-embedded on the
            row only).
        d: ``(n_ports,)``, the de-embedding at this frequency: ``ct`` is
            scaled by ``d_i d_{columns[j]}``.
        columns: The excited ports' indices.
        functional: ``(N, n_ports)``, the S functionals (full or reduced).
        own: ``(rhs, x)``, the excitations and solutions ``(N, width)``
            each; turns reciprocity on.
    """
    columns = list(columns)
    # a source column after the excited ports' is de-embedded on its row only
    scale = np.ones(np.shape(ct)[1], complex)
    scale[: len(columns)] = d[columns]
    ct = np.asarray(ct) * d[:, None] * scale[None, :]
    shape = (functional.shape[0], ct.shape[1])
    free = np.zeros(shape, complex)
    loads = np.zeros(shape, complex)
    undefined = np.zeros(ct.shape[1], bool)
    for i in map(int, np.flatnonzero((ct != 0).any(axis=1))):
        f_i = functional[:, i]
        # S row of a port without R; a rank without port DOFs sees no NaN
        if not _mpi.agree_all(layout.comm, flag=bool(np.isfinite(f_i).all())):
            undefined |= ct[i] != 0
            continue
        if own is not None:
            rhs, x = own
            scale = _reciprocal_scale(f_i, i, columns, rhs, layout)
            if scale is not None:  # reciprocity: no solve
                free += np.outer(scale * x[:, columns.index(i)], ct[i])
                continue
        loads += np.outer(f_i, ct[i])
    return CotangentSplit(free, loads, undefined)


@dataclasses.dataclass(frozen=True, eq=False)
class PortSolutions:
    r"""The loads that complete every port's own solution beside the excitations.

    Port :math:`i`'s own solution is :math:`z_i = A^{-1} g_i`, with :math:`g_i` its
    S functional. The excited ports' solutions scaled give it where
    :math:`g_i` is parallel to the excitation (`parallel_scale`); every other
    port with a defined row takes one more load, solved beside the excitations.

    Attributes:
        loads: ``(N, q)``, the S functionals to solve, one per port of
            ``ports``.
        ports: The port index of each load column.
        own: The excited ports whose own solution is the excitation's,
            scaled: port index -> scale, or ``None`` where the functional is
            undefined (NaN row).
        n_ports: The model's ports.
    """

    loads: np.ndarray
    ports: tuple[int, ...]
    own: dict[int, complex | None]
    n_ports: int

    def solutions(self, columns: Sequence[int], x: np.ndarray) -> np.ndarray:
        """``(N, n_ports)``: every port's own solution; NaN where it has none.

        ``x`` holds the solved block: the excited ports' columns (``columns``,
        port indices), then the loads'.
        """
        out = np.full((x.shape[0], self.n_ports), np.nan + 0j)
        for i, scale in self.own.items():
            if scale is not None:
                out[:, i] = scale * x[:, list(columns).index(i)]
        width = len(columns)
        for k, i in enumerate(self.ports):
            out[:, i] = x[:, width + k]
        return out


@dataclasses.dataclass(eq=False)
class PortNetwork:
    """Every port's incident wave and S functional in one driven solve.

    Attributes:
        excitation: The right-hand sides, one column per excited port.
        outputs: The S functionals, one row per port.
        waves: The wave ports' couplings, in model port order.
        columns: The excited ports' indices.
        z_ref: ``(n_freq, n_ports)`` reference impedances, ohm.
        reciprocal: Whether the operator is complex symmetric (no Bloch
            wave vector), so that `pullback` may take S rows from the
            solutions by reciprocity.
        layout: The DOF layout of the excitation and output vectors, load columns
            under ranks; S is their pairing with state columns.
        floquet: The Floquet ports' couplings, in model port order.
        lumped: The lumped ports' term of ``excitation`` (its load is
            :math:`ik_0 b`, linear in the frequency), or ``None`` when no
            lumped port is excited.
        deembedding: ``(n_freq, n_ports)``: S_ij is scaled by ``d_i d_j``
            (1 for lumped; a wave or Floquet port's ``exp(gamma offset)``
            moves its reference plane, 1 where a Floquet order does not
            propagate).
        offsets: ``(n_ports,)`` the offsets (m) ``deembedding`` is at, 0 for
            a lumped port: the couplings' ports' at build, the solve's model's
            after `at_offsets`.
    """

    excitation: list[AffineTerm]
    outputs: list[AffineTerm]
    waves: list[WavePortCoupling]
    columns: list[int]
    z_ref: np.ndarray
    reciprocal: bool = True
    layout: DofLayout = ONE_PROCESS
    floquet: list[FloquetPortCoupling] = dataclasses.field(default_factory=list)
    lumped: AffineTerm | None = None
    direct: np.ndarray | None = None
    deembedding: np.ndarray = dataclasses.field(init=False)
    offsets: np.ndarray = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        offsets = np.zeros(self.z_ref.shape[1])
        for c in (*self.waves, *self.floquet):
            offsets[c.index] = float(c.port.offset)
        self._deembed(offsets)

    def _deembed(self, offsets: np.ndarray) -> None:
        d = np.ones((len(self.z_ref), len(offsets)), complex)
        for c in (*self.waves, *self.floquet):
            d[:, c.index] = [c.deembedding(w, offsets[c.index]) for w in c.omegas]
        self.offsets, self.deembedding = offsets, d

    def at_offsets(self, offsets: Sequence[float]) -> PortNetwork:
        """This network de-embedded at ``offsets`` (m, one per port, 0 for lumped).

        A kept network serves every solve whose ports differ only in their
        offsets (`gfem._engine.driven_system.ports_key`): each solve
        de-embeds at its own model's. Returns this network when they are its
        offsets, a shallow copy otherwise.
        """
        at = np.asarray(offsets, dtype=float)
        if np.array_equal(at, self.offsets):
            return self
        out = copy.copy(self)
        out._deembed(at)  # noqa: SLF001 - the copy's own
        return out

    @classmethod
    def build(
        cls,
        model: Model,
        operator: DrivenOperator,
        surfaces: Sequence[PortSurfaceCoupling],
        *,
        columns: Sequence[int],
        n_freq: int,
        floquet: Sequence[FloquetSurfaceCoupling] = (),
    ) -> PortNetwork:
        """The network of ``model``'s ports on ``operator``'s space.

        Args:
            model: The model.
            operator: The driven operator (lumped ports and space).
            surfaces: The wave port surfaces' couplings: one excitation
                term (if any of its ports is excited) and one output term
                each.
            columns: The excited ports' indices.
            n_freq: The output grid's size.
            floquet: The Floquet surfaces' couplings: their vectors carry
                every port of the surface, the load ``2 λ sqrt(2 Z / A)`` on
                an excited port's column and the row ``sqrt(A / (2 Z)) / A``
                on its conjugate (`gfem._engine.floquet_ports`).
        """
        names = model.port_names
        columns = list(columns)
        n_ports, width = len(names), len(columns)
        excitation: list[AffineTerm] = []
        outputs: list[AffineTerm] = []
        fed_lumped = None
        lumped = [names.index(data.port.name) for data in operator.ports]
        if lumped:
            vectors = [
                terms.port_vectors(operator.space, operator.built, operator.order, data)
                for data in operator.ports
            ]
            r = np.array([resistance(model.ports[i]) for i in lumped])
            fed = [(k, columns.index(i)) for k, i in enumerate(lumped) if i in columns]
            if fed:
                b = np.stack([vectors[k][0] for k, _ in fed], axis=1)
                select = np.zeros((len(fed), width))
                for a, (_, pos) in enumerate(fed):
                    select[a, pos] = 1.0

                # the scale, not the operator: a kept network holds no pieces
                def lumped_rhs(
                    w: float, select=select, scale=operator.built.scale
                ) -> np.ndarray:
                    return 1j * terms.wavenumber(w, scale) * select

                fed_lumped = AffineTerm(b, lumped_rhs)
                excitation.append(fed_lumped)
            rows = np.zeros((n_ports, len(lumped)))
            rows[lumped, range(len(lumped))] = 1.0 / np.sqrt(2 * r)
            voltage = np.stack([v[1] for v in vectors], axis=1)
            outputs.append(AffineTerm(voltage, lambda _, rows=rows: rows))
        # a Robin-only surface (no ports) has no wave to feed or read
        for surface in (s for s in surfaces if s.ports):
            m2 = surface.vectors.shape[1]
            fed = [
                (c, columns.index(c.index)) for c in surface.ports if c.index in columns
            ]
            if fed:

                def wave_rhs(w: float, fed=fed, m2=m2) -> np.ndarray:
                    out = np.zeros((m2, width), complex)
                    for c, pos in fed:
                        out[:, pos] = c.excitation(w)
                    return out

                excitation.append(AffineTerm(surface.vectors, wave_rhs))

            def wave_rows(w: float, ports=surface.ports, m2=m2) -> np.ndarray:
                out = np.zeros((n_ports, m2), complex)
                for c in ports:
                    out[c.index] = c.functional(w)
                return out

            outputs.append(AffineTerm(surface.vectors, wave_rows))
        for surface in floquet:
            m2 = surface.vectors.shape[1]
            fed = [
                (c, columns.index(c.index)) for c in surface.ports if c.index in columns
            ]
            if fed:

                def floquet_rhs(w: float, fed=fed, m2=m2) -> np.ndarray:
                    out = np.zeros((m2, width), complex)
                    for c, pos in fed:
                        out[c.column, pos] = c.excitation(w)
                    return out

                excitation.append(AffineTerm(surface.vectors, floquet_rhs))

            def floquet_rows(w: float, ports=surface.ports, m2=m2) -> np.ndarray:
                out = np.zeros((n_ports, m2), complex)
                for c in ports:
                    out[c.index, c.column] = c.functional(w)
                return out

            outputs.append(AffineTerm(surface.vectors, floquet_rows, conjugate=True))
        waves = sorted((c for s in surfaces for c in s.ports), key=lambda c: c.index)
        orders = sorted((c for s in floquet for c in s.ports), key=lambda c: c.index)
        z_ref = np.zeros(
            (n_freq, n_ports),
            complex
            if complex_reference(model.ports, any(s.may_absorb for s in floquet))
            else float,
        )
        for i in lumped:
            z_ref[:, i] = resistance(model.ports[i])
        for c in (*waves, *orders):
            # real (or NaN) unless a voltage path made it complex
            z_ref[:, c.index] = c.z_ref if np.iscomplexobj(z_ref) else np.real(c.z_ref)
        return cls(
            excitation,
            outputs,
            list(waves),
            columns,
            z_ref,
            reciprocal=operator.symmetric,
            layout=operator.layout or ONE_PROCESS,
            floquet=orders,
            lumped=fed_lumped,
            direct=_direct_terms(orders, columns, n_freq),
        )

    def rhs(self, omega: float) -> np.ndarray:
        """The right-hand sides at ω, ``(N, width)``."""
        return sum(
            t.vectors @ np.asarray(t.coefficients(omega)) for t in self.excitation
        )

    def lumped_rhs(self, omega: float) -> np.ndarray | None:
        """The lumped ports' part of `rhs` at ω, ``(N, width)``, or ``None``."""
        t = self.lumped
        return None if t is None else t.vectors @ np.asarray(t.coefficients(omega))

    def outgoing(self, omega: float, x: np.ndarray) -> np.ndarray:
        """``(n_ports, width)``: each port's outgoing wave in the solutions ``x``."""
        pair = self.layout.pair
        return self._rows(omega, (t.project(x, pair) for t in self.outputs))

    def reduced_functional(
        self, omega: float, projected: Sequence[np.ndarray]
    ) -> np.ndarray:
        """``(n_ports, n)``: the S functionals on a basis V.

        ``projected`` holds ``L_tᵀ V`` per output term (``ReducedModel.outputs``).
        """
        return self._rows(omega, projected)

    def _rows(self, omega: float, projected: Iterable[np.ndarray]) -> np.ndarray:
        """``Σ_t coefficients_t(ω) @ projected_t`` over the output terms."""
        return sum(
            np.asarray(t.coefficients(omega)) @ r
            for r, t in zip(projected, self.outputs, strict=True)
        )

    def functional(self, omega: float) -> np.ndarray:
        """``(N, n_ports)``: port i's outgoing wave is ``functional[:, i] @ x``.

        A wave port's is its biorthogonal mode projection (`WavePortCoupling`).
        """
        return np.asarray(
            sum(t.combine(np.asarray(t.coefficients(omega)).T) for t in self.outputs)
        )

    def _direct(self) -> Any:
        """The direct term of each excited column: ``(n_freq, width)``, or 1."""
        return 1.0 if self.direct is None else self.direct

    def scattering(self, waves: np.ndarray) -> np.ndarray:
        """S from the outgoing waves ``(n_freq, n_ports, width)``.

        Subtracts the direct term at each excited port (1: the incident wave;
        a Floquet port over layers beyond its face has the stack's own,
        `FloquetPortCoupling.direct`), then de-embeds each wave port by
        ``exp(gamma offset)`` on its row and column.
        """
        s = np.array(waves, dtype=complex)
        s[:, self.columns, range(len(self.columns))] -= self._direct()
        d = self.deembedding
        return s * d[:, :, None] * d[:, None, self.columns]

    def adjoint_loads(self, omega: float) -> np.ndarray:
        """``(N, q)``: the S functionals whose adjoints the solutions miss.

        A wave port's S functional, unless the port is excited and its
        functional parallel to its excitation (lossy or not: the adjoint is
        the port's own solution); then the S functional of every lumped port
        that is not excited (an excited one's adjoint is its own solution)
        and has a resistance (without one the functional is NaN and the row
        undefined). An adaptive sweep adds their solutions to its basis at
        every sample (`gfem._sweep.adaptive`), so the frozen-basis
        gradient of every defined S entry is exact at the samples.
        """
        return self.solution_loads(omega).loads

    def solution_loads(
        self, omega: float, rhs: np.ndarray | None = None
    ) -> PortSolutions:
        """The loads that complete every port's own solution (`PortSolutions`).

        Args:
            omega: The angular frequency.
            rhs: ``(N, width)``, the excitations at ``omega`` when the caller
                has them already.
        """
        if rhs is None and self.columns:
            rhs = self.rhs(omega)
        functional = self.functional(omega)
        wave = [c.index for c in self.waves]
        ports, waves = self.nonparallel(omega, wave, rhs, functional=functional)
        loads = list(waves.T)
        indices = list(ports)
        for i in range(functional.shape[1]):
            if i in wave or i in self.columns:
                continue
            f = functional[:, i]
            # a rank without port DOFs sees no NaN: the ranks agree
            if _mpi.agree_all(self.layout.comm, flag=bool(np.isfinite(f).all())):
                loads.append(f)
                indices.append(i)
        own = {}
        if rhs is not None:
            for i in self.columns:
                if i not in indices:
                    own[i] = _reciprocal_scale(
                        functional[:, i], i, self.columns, rhs, self.layout
                    )
        stacked = (
            np.stack(loads, axis=1)
            if loads
            else np.zeros((len(functional), 0), complex)
        )
        return PortSolutions(stacked, tuple(indices), own, functional.shape[1])

    def nonparallel(
        self,
        omega: float,
        indices: Sequence[int],
        rhs: np.ndarray | None,
        *,
        functional: np.ndarray | None = None,
    ) -> tuple[list[int], np.ndarray]:
        """The ports of ``indices`` whose adjoint is not their own solution scaled.

        Those not excited, or whose S functional is not parallel to their
        excitation ``rhs`` (`parallel_scale`; ``None``: none is excited; the
        check guards a pair that is not biorthogonal in floating point, and
        every wave port measured is parallel). Returns them and their S functionals,
        ``(N, len(them))``, the adjoint loads. ``functional`` is
        `functional` at ``omega`` when the caller has it already.
        """
        if functional is None:
            functional = self.functional(omega)
        ports = [
            i
            for i in indices
            if rhs is None
            or _reciprocal_scale(functional[:, i], i, self.columns, rhs, self.layout)
            is None
        ]
        return ports, np.array(functional[:, ports], complex)

    def pullback(
        self, n: int, omega: float, ct: np.ndarray, x: np.ndarray
    ) -> CotangentSplit:
        """Split the S cotangent ``ct`` at frequency ``n``, with reciprocity.

        ``x`` ``(N, width)`` holds the excited ports' solutions at ω. Without
        `reciprocal` (a Bloch wave vector) every row is an adjoint load.
        """
        return split_cotangent(
            ct,
            self.deembedding[n],
            self.columns,
            self.functional(omega),
            own=(self.rhs(omega), x) if self.reciprocal else None,
            layout=self.layout,
        )

    def shared(self) -> dict[int, int]:
        """The excitation and output vectors' bytes, each array once by identity.

        A wave port's excitation and output are its coupling's vectors,
        which a discretization and the system operator hold too.
        """
        return {
            id(t.vectors): _nbytes(t.vectors) for t in (*self.excitation, *self.outputs)
        }


def _direct_terms(
    orders: Sequence[FloquetPortCoupling], columns: Sequence[int], n_freq: int
) -> np.ndarray | None:
    """``(n_freq, width)`` the direct term of each excited column, or ``None`` for 1."""
    if not any(c.direct is not None and np.any(c.direct != 1) for c in orders):
        return None
    direct = np.ones((n_freq, len(columns)), complex)
    for c in orders:
        if c.index in columns and c.direct is not None:
            direct[:, columns.index(c.index)] = c.direct
    return direct


def _nbytes(vectors: Any) -> int:
    """The bytes of a dense array or of a sparse matrix's three buffers."""
    if hasattr(vectors, "indptr"):
        return int(vectors.data.nbytes + vectors.indices.nbytes + vectors.indptr.nbytes)
    return int(getattr(vectors, "nbytes", 0))
