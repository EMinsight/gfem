"""The NGSolve side of the eigenmode solve (`gfem._eigen` stays NGSolve-free).

`eigen_operator` assembles the eigenmode operator ``T(k) = K + k D + k^2 M
+ A(k)`` from the driven operator's pieces, sorted by `gfem._eigen.operator.
split`: ``D``, ``M`` and each nonpolynomial ``A_p`` become NumPy linear maps
of the H(curl) space, and ``T(k)`` is a `gfem._linalg` handle of the driven
form at ``ω = k c / scale``. `projector` builds the divergence-free
projection (`DivFreeProjector`) and `element_energy` the electric energy of
a mode per element.

A wave port surface (`EigenPort`) adds its Robin term as a nonpolynomial
piece, ``θ = γ₀(k)``, and its modal correction as a low-rank term
(`gfem._eigen.operator.LowRank`), both from its port mode sweep's reduced
model at the complex wavenumber (`gfem._engine.port_term`). Near a requested
port mode's cutoff the seed freezes both at their value alone: there the
slope of ``γ₀`` is large, and a first-order freeze puts a cluster of rough
seeds in front of the modes.

Under a Bloch wave vector the operator is ``"general"`` (the driven
operator's `DrivenOperator.symmetry`): every map is assembled, because a
matrix-free form's transpose silently applies the form itself on a
Bloch-phased space, and the projection is complex and periodic with the same
phases.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any, Literal

import ngsolve as ngs
import numpy as np
import scipy.constants as const
import scipy.sparse as sp

from gfem import _linalg, _timing
from gfem._eigen.operator import (
    EigenOperator,
    LinearMap,
    LowRank,
    NonPolynomial,
    split,
)
from gfem._eigen.seed import MIN_SUBSPACE
from gfem._engine import dispersion, quadrature, terms
from gfem._engine.cache import discretization
from gfem._engine.coefficients import (
    coefficient,
    element_tensors,
    element_values,
    principal_permittivity,
)
from gfem._engine.domain import (
    h1_space,
    hcurl_space,
    pec_surfaces,
    potential_surfaces,
    space_key,
)
from gfem._engine.driven import EXPANSION_FLOOR, DrivenOperator, real_space
from gfem._engine.floquet_ports import floquet_couplings, floquet_piece
from gfem._engine.port_term import PortTerm, outgoing, port_terms
from gfem._engine.stretch import stretch_metric
from gfem._floquet import (
    POLARIZATIONS,
    SurfaceOrders,
    _orders_within,
    _wave_vectors,
    order_table,
    sort_orders,
)
from gfem._linalg import Handle, Operator, ResolvedLinearSolver, Symmetry
from gfem._linalg.base import free_mask, host_bytes
from gfem._linalg.layout import ONE_PROCESS, DofLayout, RankLayout
from gfem._linalg.petsc import FreeNumbering
from gfem._materials import PermittivityLaw
from gfem._periodic import bloch_phases
from gfem._pml import Stretch, layer_tetrahedra
from gfem.model import Model

__all__ = [
    "DivFreeProjector",
    "EigenPort",
    "FloquetTerm",
    "assemble",
    "curl_energy",
    "eigen_operator",
    "eigen_ports",
    "element_energy",
    "energy_parts",
    "energy_parts_hz",
    "floquet_eigen_ports",
    "law_axis_scale",
    "law_scale",
    "layer_energy",
    "matvec",
    "principal_energy",
    "projector",
    "real_eps",
    "scale_per_tetrahedron",
]

#: Relative weight of the mass term that makes the H1 form definite.
_REGULARIZATION = 1e-10
#: The seed freezes a wave port surface's terms at their value alone when
#: ``εμ sigma^2 < _NEAR_CUTOFF k_c^2`` for one of its requested modes. Near
#: cutoff the first-order freeze's slope ``γ₀' = i εμ k / sqrt(εμ k^2 -
#: k_c^2)`` is large and puts a cluster of spurious seeds above the target.
#: Refinement steps, value alone against first order, at order 3 with the
#: ratio ``εμ sigma^2 / k_c^2`` (WR-90 TE10 ports; a shared TE10 + TE20
#: surface for 1.172 and 1.343; two ports for 2.312), an observation:
#: 1.044: 85 against 489 (a root at 0.977 of cutoff) and 88 against 394;
#: 1.107: 28 against 47; 1.140: 28 against 17; 1.172: 21 against 12;
#: 1.206: 32 against 29; 1.239: 35 against 30; 1.343: 15 against 14;
#: 2.312: 23 against 8; 3.167: 39 against 16. The value alone pays below
#: 1.11 and first order from 1.14 on; the threshold sits between them.
_NEAR_CUTOFF = 1.125


@dataclasses.dataclass(frozen=True)
class EigenPort:
    """A wave port or Floquet surface in an eigenmode operator.

    Attributes:
        term: Its Robin scalar and modal correction at complex wavenumbers
            (a wave port surface's), or its order operator (a Floquet
            surface's, `FloquetTerm`).
        piece: Its Robin term, a nonpolynomial driven piece of ``kind``
            ``"port"`` (`PortTerm.robin_piece`), or a Floquet surface's
            (linear in ``k``: it lands in the damping).
    """

    term: PortTerm | FloquetTerm
    piece: terms.Piece

    def seed_order(self, sigma: complex) -> Literal[0, 1]:
        r"""How the seed freezes this surface's terms at ``sigma``.

        0 near a requested mode's cutoff (`_NEAR_CUTOFF`), else 1. With
        :math:`\beta^2 = -\gamma^2` and :math:`\beta\beta' = -\gamma\gamma'`
        at :math:`\sigma`, a homogeneous section has :math:`\varepsilon\mu
        \sigma^2 = \sigma\beta\beta'` and :math:`k_c^2 = \sigma\beta\beta' -
        \beta^2`, so the test reads the sweep alone, for any section.
        """
        if isinstance(self.term, FloquetTerm):
            # each order's term is closed form: the first-order freeze is
            # exact to the slope, and C is finite at the shift's complex part
            return 1
        value = self.term.at(sigma)
        for gamma, slope in zip(value.gamma, value.d_gamma, strict=True):
            beta2 = (-gamma * gamma).real
            sloped = (-sigma * gamma * slope).real
            if sloped < _NEAR_CUTOFF * (sloped - beta2):
                return 0
        return 1


@dataclasses.dataclass(frozen=True)
class FloquetValue:
    r"""A Floquet surface's order operator at one wavenumber.

    Attributes:
        c: ``(2 n_o, 2 n_o)`` the diagonal :math:`C(k)`.
        d_c: Its slope :math:`C'(k)`.
        lam: ``(2 n_o,)`` the Dirichlet-to-Neumann value :math:`\lambda_o(k)`
            of each column, per file unit.
    """

    c: np.ndarray
    d_c: np.ndarray
    lam: np.ndarray


class FloquetTerm:
    r"""One Floquet surface's order operator :math:`U C(k) V^\mathsf{T}`.

    The face looks into a homogeneous lossless isotropic half-space
    (:math:`\varepsilon`, :math:`\mu`). Per modelled (order, polarization)
    column of ``U`` (`gfem._engine.floquet_ports.FloquetSurfaceCoupling`),
    with in-plane wavenumber :math:`|\kappa_o|` and :math:`k` per file unit,

    .. math::

        \gamma_o^2 = |\kappa_o|^2 - \varepsilon\mu k^2,\qquad
        \gamma_o = s_o(k)\,\mathrm{out}(\gamma_o^2),\qquad
        \lambda_\mathrm{TE} = \gamma_o/\mu,\quad
        \lambda_\mathrm{TM} = -\varepsilon k^2/\gamma_o,

    :math:`C_{oo} = (\lambda_o - i k \sqrt{\varepsilon/\mu})/A` with :math:`A`
    the face area, the Robin term's :math:`ik\sqrt{\varepsilon/\mu}` being
    the face's own piece (`piece`). :math:`\mathrm{out}` is
    `gfem._engine.port_term.outgoing` and :math:`s_o = +1` where the order is
    open at :math:`\mathrm{Re}\,k` (:math:`|\kappa_o| <
    \sqrt{\varepsilon\mu}\,\mathrm{Re}\,k`), :math:`-1` where it is closed. At
    every real :math:`k` this is the driven operator; between two openings it
    continues that segment analytically, so no incoming or anti-bound root
    arises.

    The right factor is :math:`V = \overline U`, as the driven face's.

    Attributes:
        vectors: ``(ndof, 2 n_o)`` the columns :math:`U`.
        ports: The surface's Floquet ports, in model order.
        columns: Each port's column in `vectors`.
        modelled: ``(2 n_o,)`` which columns carry a term.
        orders: Each column's ``(order, polarization)``.
    """

    def __init__(self, coupling: Any, orders: SurfaceOrders, scale: float) -> None:
        face = orders.face
        # |kappa| per file unit, from the table's first (only) frequency row
        kappa = np.asarray(orders.exterior_inputs[0])[0] * scale
        self._kappa2 = np.repeat(kappa**2, 2)
        eps = float(np.real(np.asarray(orders.exterior_inputs[2])[0]))
        mu = float(np.real(np.asarray(orders.exterior_inputs[4])[0]))
        self._eps, self._mu = eps, mu
        self._robin = math.sqrt(eps / mu)
        self._area = face.area / scale**2
        self._scale = scale
        self._kc = np.sqrt(self._kappa2 / (eps * mu))
        self._tm = np.tile([False, True], len(orders.orders))
        self.modelled = np.repeat(orders.modelled, 2)
        self.vectors = coupling.vectors
        self._right = np.conj(self.vectors)
        self.ports = orders.ports
        self.columns = tuple(
            2 * orders.orders.index(p.order) + POLARIZATIONS.index(p.polarization)
            for p in orders.ports
        )
        self.orders = tuple((o, p) for o in orders.orders for p in POLARIZATIONS)
        self.surface = face.surface
        self.table = orders
        self._coupling = coupling

    @property
    def nbytes(self) -> int:
        """Bytes of ``U`` and of its conjugate ``V``."""
        return int(self.vectors.nbytes + self._right.nbytes)

    @property
    def right(self) -> np.ndarray:
        r""":math:`V = \overline U`, formed once: a Floquet term never enriches."""
        return self._right

    def sheet(self, k: complex) -> np.ndarray:
        """``(2 n_o,)`` :math:`s_o`: +1 for the columns open at ``Re k``."""
        return np.where(self._kc < k.real, 1.0, -1.0)

    def cut(self, column: int) -> float:
        r"""The cut :math:`k_c = |\kappa_o|/\sqrt{\varepsilon\mu}` of a column."""
        return float(self._kc[column])

    def anomaly(self, f: float, scale: float) -> list[tuple[Any, str]]:
        """The modelled (order, polarization) columns grazing at ``f`` (Hz)."""
        k = 2 * math.pi * f * scale / const.c
        # only exact grazing makes gamma = 0 (a division by zero); off it C is
        # large but finite, factorized as in Driven. 1e-12 covers the round-off
        # of k_c and 2 pi f s / c, a few ulp
        bad = self.modelled & np.isclose(self._kc, k, rtol=1e-12, atol=0.0)
        return [self.orders[i] for i in np.flatnonzero(bad)]

    def unmodelled_open(
        self, f: float, wave_vector: Any
    ) -> tuple[tuple[int, int], ...]:
        """The orders outside the operator that propagate at the real ``f`` (Hz).

        Those a root above the table's frequency sees through the face's Robin
        term alone, so its Q is approximate.
        """
        face = self.table.face
        medium = math.sqrt(self._eps * self._mu)
        radius = 2 * math.pi * f * medium / const.c
        a = np.stack([np.asarray(face.a1, float), np.asarray(face.a2, float)])
        kt = _wave_vectors(wave_vector, 1)[0]
        held = {
            o for o, m in zip(self.table.orders, self.table.modelled, strict=True) if m
        }
        extra = sort_orders(o for o in _orders_within(a, kt, radius) if o not in held)
        if not extra:
            return ()
        rows = face.rows(extra, [f], wave_vector)
        open_ = np.asarray(rows.propagating)[0].any(axis=-1)
        return tuple(o for o, on in zip(extra, open_, strict=True) if on)

    def at(self, k: complex) -> FloquetValue:
        r""":math:`C(k)`, :math:`C'(k)` and :math:`\lambda_o(k)`."""
        k = complex(k)
        em = self._eps * self._mu
        g2 = self._kappa2 - em * k * k
        g = self.sheet(k) * np.array([outgoing(z) for z in g2])
        dg = -em * k / g
        lam = np.where(self._tm, -self._eps * k * k / g, g / self._mu)
        dlam = np.where(
            self._tm,
            -2 * self._eps * k / g + self._eps * k * k * dg / g**2,
            dg / self._mu,
        )
        r, dr = 1j * k * self._robin, 1j * self._robin
        c = np.where(self.modelled, (lam - r) / self._area, 0)
        d_c = np.where(self.modelled, (dlam - dr) / self._area, 0)
        return FloquetValue(np.diag(c), np.diag(d_c), lam)

    def column_powers(
        self,
        k: complex,
        x: np.ndarray,
        pair: Callable[[np.ndarray, np.ndarray], np.ndarray] = lambda a, b: a.T @ b,
    ) -> np.ndarray:
        r"""``(2 n_o,)`` the power each column carries out of the face, W.

        :math:`P_o = \mathrm{Im}(\lambda_o)\,|u_o^\mathsf{H}x|^2 / (2 A\,
        \mathrm{Re}\,\omega\,\mu_0 s)`, 0 on an unmodelled column, for the
        field ``x`` at the wavenumber ``k`` per file unit.
        """
        lam = self.at(k).lam
        a = pair(self.right, x)  # U^H x
        omega = (k * const.c / self._scale).real
        p = np.imag(lam * np.abs(a) ** 2 / self._area) / (
            2 * omega * const.mu_0 * self._scale
        )
        return np.where(self.modelled, p, 0.0)

    def outgoing_power(
        self,
        k: complex,
        x: np.ndarray,
        pair: Callable[[np.ndarray, np.ndarray], np.ndarray] = lambda a, b: a.T @ b,
    ) -> np.ndarray:
        """``(n,)`` the power each declared port's column carries out, W."""
        return self.column_powers(k, x, pair)[list(self.columns)]

    def robin_piece(self, model: Model, built: Any, order: int) -> terms.Piece:  # noqa: ARG002
        """The face's Robin term (`gfem._engine.floquet_ports.floquet_piece`)."""
        return floquet_piece(built, order, self.table)


def floquet_eigen_ports(
    model: Model,
    op: DrivenOperator,
    *,
    target: float,
    wave_vector: tuple[float, float, float] | None,
    options: Any,
    top: float | None = None,
) -> tuple[EigenPort, ...]:
    r"""Each Floquet surface of ``model`` for the eigen operator of ``op``.

    The order table is built at ``top`` (Hz, the target by default), beyond
    the least reach of the coverage search (``cover_top``): an order's decay
    rate falls as
    the frequency grows, so the orders modelled there contain those modelled
    at every lower frequency, and an order that opens between the target and
    ``top`` is in the operator, not left to the face's Robin piece (which
    holds only the orders the driven operator's tolerance drops). Empty
    without Floquet ports.
    """
    top = target if top is None else max(top, target)
    table = order_table(model, [top], wave_vector, options)
    if not table:
        return ()
    couplings = floquet_couplings(model, op, table, [top])
    out = []
    for coupling, orders in zip(couplings, table.values(), strict=True):
        term = FloquetTerm(coupling, orders, op.built.scale)
        out.append(EigenPort(term, coupling.piece))
    return tuple(out)


def eigen_ports(
    model: Model,
    op: DrivenOperator,
    *,
    target: float,
    tolerance: float,
    stretch: Stretch | None = None,
) -> tuple[EigenPort, ...]:
    """Each wave port surface of ``model`` for the eigen operator of ``op``.

    Runs each surface's port mode sweep over its band around ``target``
    (Hz) at ``SolverOptions.port_mode_tolerance`` ``tolerance``
    (`gfem._engine.port_term.port_terms`). Empty without wave ports.

    Raises:
        PortModeError: A requested port mode does not propagate at the
            target.
    """
    found = port_terms(
        model,
        op.built,
        op.space,
        order=op.order,
        target=target,
        tolerance=tolerance,
        stretch=stretch,
    )
    return tuple(
        EigenPort(term, term.robin_piece(model, op.built, op.order)) for term in found
    )


def eigen_operator(
    op: DrivenOperator,
    sigma: float,
    *,
    linear: ResolvedLinearSolver,
    tolerance: float,
    numbers: np.ndarray | None = None,
    ports: Sequence[EigenPort] = (),
) -> EigenOperator:
    """The eigen operator ``T(k)`` of the driven operator, shifted at ``sigma``.

    With the Robin pieces and modal corrections of the wave port surfaces
    ``ports`` (`eigen_ports`). Nothing is factorized until the handle is
    first used. ``linear`` at
    ``tolerance`` is the linear solver of every shift (`gfem._linalg`), of
    the driven operator's symmetry. A ``"general"`` operator's damping and
    nonpolynomial maps are assembled, so their transposes are exact.

    Under ranks (``op.layout``) every shift is prepared on the layout, the seed's
    rows are the owned free DOFs (`gfem._linalg.petsc.FreeNumbering`), and
    ``numbers`` are each local DOF's one-process number
    (`gfem._engine.fields.one_process_dofs`).
    """
    space, scale = op.space, op.built.scale
    robin = [p.piece for p in ports]
    pieces = [*op.pieces, *robin]
    seed_orders = {p.piece.name: p.seed_order(sigma) for p in ports}
    classes = split(pieces, scale, sigma)
    powers = classes.powers
    # the constant θ of polynomial law pieces (lossless Drude), out of the
    # curl energy of the longitudinal-mode test
    constant = [(c, p) for c, p in powers[0] if p.law is not None]
    free = free_mask(space.FreeDofs(), space.ndof)
    symmetry, matrix_free = op.symmetry, op.symmetric
    layout = op.layout or ONE_PROCESS
    numbering = None
    if isinstance(op.layout, RankLayout):
        numbering = FreeNumbering(
            op.layout.pardofs,
            space.FreeDofs(),
            ngs.GridFunction(space).vec.CreateVector(),
            op.layout.comm,
        )

    def _linear_map(matrix) -> LinearMap:
        return _Map(matrix, layout)

    def operator(k: complex) -> Operator:
        # the driven operator's form with the Robin pieces of the ports
        return Operator(
            op.form(k * const.c / scale, robin), space.FreeDofs(), layout=op.layout
        )

    def prepare_shift(t: Operator, solves: int = MIN_SUBSPACE) -> Handle:
        """Prepare ``t``: ``T(k)`` at one shift (`operator`), for ``solves``.

        The seed solve applies it `MIN_SUBSPACE` times or more; a refinement
        reshift `gfem._eigen.operator.RESHIFT_SOLVES` times.
        """
        return linear.prepare(
            t,
            symmetry=symmetry,
            width=1,
            solves=solves,
            tolerance=tolerance,
        )

    return EigenOperator(
        shift=sigma,
        operator=operator,
        prepare=prepare_shift,
        damping=(
            _linear_map(
                assemble(
                    space, powers[1], matrix_free=matrix_free, symmetric=op.symmetric
                )
            )
            if powers[1]
            else None
        ),
        mass=_linear_map(assemble(space, powers[2], symmetric=op.symmetric)),
        free=free,
        scale=scale,
        nonpolynomial=tuple(
            NonPolynomial.from_piece(
                piece,
                _linear_map(
                    assemble(
                        space,
                        [(1.0, piece)],
                        matrix_free=matrix_free,
                        symmetric=op.symmetric,
                    )
                ),
                scale,
                seed_order=seed_orders.get(piece.name, 1),
            )
            for piece in classes.nonpolynomial
        ),
        low_rank=tuple(
            LowRank(
                p.piece.name,
                p.term,
                free,
                seed_order=seed_orders[p.piece.name],
            )
            for p in ports
        ),
        symmetry=symmetry,
        law_constant=(
            _linear_map(assemble(space, constant, symmetric=op.symmetric))
            if constant
            else None
        ),
        layout=layout,
        numbers=numbers,
        numbering=numbering,
    )


def assemble(
    space: ngs.FESpace,
    items: list[tuple[complex, terms.Piece]],
    *,
    matrix_free: bool = False,
    symmetric: bool = True,
):
    """``Σ c_p a_p`` as an NGSolve operator.

    Assembled, or applied element by element when ``matrix_free`` (no
    matrix stored: the damping is mostly boundary terms, which an assembled
    matrix would hold in a graph of the whole space). ``symmetric``: the
    form's flag, False on a Bloch-phased space (A^T != A).
    """
    u, v = space.TnT()
    form = ngs.BilinearForm(space, symmetric=symmetric, nonassemble=matrix_free)
    for c, piece in items:
        form += c * piece.integrand(u, v)
    if not matrix_free:
        with _timing.phase("assemble"):
            form.Assemble()
    return form.mat


def matvec(
    matrix,
    x: np.ndarray,
    *,
    transpose: bool = False,
    layout: DofLayout = ONE_PROCESS,
) -> np.ndarray:
    """An NGSolve matrix (``transpose``: its transpose) applied to a NumPy vector.

    The transpose of an assembled matrix only: a matrix-free form's ``.T``
    applies the form itself on a Bloch-phased space. ``x`` is a state column of
    ``layout`` (marked so, as the driven solves mark theirs), the result a load.
    """
    a = matrix.CreateColVector()
    a.FV().NumPy()[:] = x
    layout.mark_state(a)
    b = matrix.CreateColVector()
    b.data = (matrix.T if transpose else matrix) * a
    return b.FV().NumPy().copy()


class _Map:
    """``matrix @ x`` (or ``matrix.T @ x``) on NumPy vectors, and its bytes.

    ``x`` is a state of ``layout``, the result a load (`matvec`).
    """

    def __init__(self, matrix, layout: DofLayout = ONE_PROCESS) -> None:
        self.matrix = matrix
        self.layout = layout

    def __call__(self, x: np.ndarray, /, *, transpose: bool = False) -> np.ndarray:
        """``matrix x``, or ``matrix^T x``."""
        return matvec(self.matrix, x, transpose=transpose, layout=self.layout)

    @property
    def nbytes(self) -> int:
        """The assembled matrix's host bytes; 0 for a matrix-free form."""
        return host_bytes(self.matrix)


def real_eps(model: Model) -> np.ndarray:
    """``Re(eps_r)`` per tetrahedron, ``(n,)`` or ``(n, 3, 3)``: the projector's weight.

    A permittivity law region reads its eps_inf
    (`gfem._engine.dispersion.high_frequency_eps`): the
    divergence-free projection's inner product and the phase rule's form.
    The energies integrate it too, and `law_scale` turns a law region's
    eps_inf into the weight at a frequency. A model without a law reads
    ``element_tensors`` as before (bit-identical).
    """
    if not dispersion.law_regions(model):
        return np.real(element_tensors(model, "eps_r"))
    return np.real(dispersion.high_frequency_eps(model))


def law_scale(
    model: Model, omega: float, weight: Callable[[PermittivityLaw, float], float]
) -> dict[str, float]:
    """``weight(law, omega) / eps_inf`` by law region: the energies' factor there.

    `real_eps` holds eps_inf on a law region, and an energy integrates it
    times ``|x|^2`` per element: the factor turns that into ``weight`` times
    ``|x|^2`` (`gfem._engine.dispersion.energy_eps` for the mode energy,
    `gfem._engine.dispersion.brillouin_eps` for `gfem.electric_energy`).
    Empty without a law. An entry of a tensor of laws has no one factor
    (`law_axis_scale` gives its per-axis one) and is left out.
    """
    return {
        lr.region: weight(lr.law, omega) / float(lr.law.eps_inf)
        for lr in dispersion.law_regions(model)
        if lr.axis is None
    }


def law_axis_scale(
    model: Model, omega: float, weight: Callable[[PermittivityLaw, float], float]
) -> np.ndarray | None:
    """``weight(law_k, omega) / eps_inf_k`` per tetrahedron and principal axis.

    ``(n, 3)`` (gfem order), 1 where a tetrahedron is not in a tensor of laws
    and for a constant entry (whose weight is its number, eps_inf there);
    ``None`` without a tensor of laws. An energy of such a region is the
    sum over its axes of this factor times the axis's eps_inf form
    (`principal_energy`): a tensor weight is no scalar factor of the
    eps_inf tensor.
    """
    entries = [lr for lr in dispersion.law_regions(model) if lr.axis is not None]
    if not entries:
        return None
    out = np.ones((len(model.mesh.volume_elements), 3))
    for lr in entries:
        out[model.mesh.elements(lr.region), lr.axis] = weight(lr.law, omega) / float(
            lr.law.eps_inf
        )
    return out


def tensor_law_tetrahedra(model: Model) -> np.ndarray:
    """``(n,)`` bool (gfem order): the tetrahedra holding a tensor of laws.

    The membership is structural (a law axis is there), whatever the factors
    of `law_axis_scale` happen to be.
    """
    out = np.zeros(len(model.mesh.volume_elements), bool)
    for lr in dispersion.law_regions(model):
        if lr.axis is not None:
            out[model.mesh.elements(lr.region)] = True
    return out


def scale_per_tetrahedron(model: Model, factors: dict[str, float]) -> np.ndarray:
    """`law_scale`'s ``factors`` per tetrahedron (gfem order), 1 elsewhere."""
    mesh = model.mesh
    out = np.ones(len(mesh.volume_elements))
    for region, factor in factors.items():
        out[mesh.elements(region)] = factor
    return out


def projector(
    model: Model,
    op: DrivenOperator,
    wave_vector: tuple[float, float, float] | None = None,
    stretch: Stretch | None = None,
) -> DivFreeProjector:
    r"""The divergence-free projection on ``op``'s space (`DivFreeProjector`).

    The H(curl) space has the solve's DOF numbering and `PEC` DOFs; the H1
    space of the same order is fixed on the `PEC` surfaces and on every
    lossy wall (`gfem._engine.domain.potential_surfaces`). Both
    are real
    (`gfem._engine.driven.real_space` without pairs), and periodic over a
    model's pairs. Under a Bloch ``wave_vector`` (rad/m) the H(curl) space
    is the solve's own complex one and the H1 space complex, with the same
    Bloch phases. Under ranks (``op.layout``) both spaces are the distributed
    mesh's, and the projection maps states to states (`DivFreeProjector`).

    With a perfectly matched layer's ``stretch`` the physical modes are
    orthogonal to the gradients in the stretched mass form
    :math:`\int \operatorname{Re}(\varepsilon_r)\Lambda\, u \cdot v`, not in
    the background one: a background weight leaves each projected vector a
    gradient part that refinement amplifies when the target lies below the
    mode. So the weight is :math:`\operatorname{Re}(\varepsilon_r)\Lambda`,
    on the complex solve space and a complex H1 space, its H1 form complex
    symmetric (general under a Bloch phase). The phase convention keeps a
    real form of its own, :math:`\operatorname{Re}(\varepsilon_r)` on the
    physical regions only (`DivFreeProjector.energy`).
    """
    built, order = op.built, op.order
    periodic = model._periodic  # noqa: SLF001
    disc = discretization(model.mesh, periodic, built.comm)
    pec = pec_surfaces(model)
    fixed = potential_surfaces(model)
    if stretch is not None:
        return _stretched_projector(model, op, wave_vector, stretch)
    if not periodic:
        hcurl = real_space(model, op)
        h1_key = space_key(model, "h1", order, fixed=fixed)
        h1 = disc.space(h1_key, lambda: h1_space(model, built, order, fixed))
    else:
        phases = bloch_phases(model, wave_vector)
        h1_key = space_key(
            model, "h1", order, periodic=True, phases=phases, fixed=fixed
        )
        h1 = disc.space(
            h1_key,
            lambda: h1_space(model, built, order, fixed, periodic=True, phases=phases),
            group=phases,
        )
        if phases is None:
            hcurl = disc.space(
                space_key(model, "hcurl", order, periodic=True, real=True),
                lambda: hcurl_space(
                    model,
                    built,
                    order,
                    complex_valued=False,
                    dirichlet=pec,
                    periodic=True,
                ),
            )
        else:
            hcurl = op.space
    gradient = _bloch_gradient(model, op, h1, wave_vector, stretched=False)
    eps = coefficient(built, real_eps(model))
    nodes = np.asarray(model.mesh.nodes) / built.scale
    diameter = float(np.linalg.norm(np.ptp(nodes, axis=0)))
    h1_layout = None
    if op.layout is not None:
        h1_layout = disc.space((*h1_key, "layout"), lambda: RankLayout(h1, built.comm))
    return DivFreeProjector(
        hcurl,
        h1,
        eps,
        order,
        diameter,
        layout=op.layout,
        h1_layout=h1_layout,
        periodic=bool(periodic),
        gradient=gradient,
    )


def gradient_embedding(h1: ngs.FESpace, hcurl: ngs.FESpace) -> sp.csr_matrix:
    """G, the embedding of the gradients of ``h1`` into ``hcurl`` (one process).

    NGSolve's conversion, with entries below `EXPANSION_FLOOR` dropped as
    the periodic expansion's are: between Bloch-phased spaces most stored
    entries are round-off, below 1e-14 of the largest, with no meaningful
    phase.
    """
    rows, cols, values = ngs.ConvertOperator(
        h1, hcurl, trial_proxy=ngs.grad(h1.TrialFunction())
    ).COO()
    g = sp.csr_matrix(
        (np.asarray(values), (np.asarray(rows), np.asarray(cols))),
        shape=(hcurl.ndof, h1.ndof),
    )
    g.data[np.abs(g.data) < EXPANSION_FLOOR] = 0
    g.eliminate_zeros()
    return g


def _bloch_gradient(
    model: Model,
    op: DrivenOperator,
    h1: ngs.FESpace,
    wave_vector: tuple[float, float, float] | None,
    *,
    stretched: bool,
) -> sp.csr_matrix | None:
    """The projector's G under a Bloch phase on one process, else ``None``.

    G from the discretization's phase template once the mesh met a second
    phase set (`gfem._engine.cache.Discretization.phased`), NGSolve's
    floored conversion before (`gradient_embedding`). ``h1`` is the
    projector's H1 space (complex, ``stretched`` for a layer's).
    """
    periodic = model._periodic  # noqa: SLF001
    phases = bloch_phases(model, wave_vector) if periodic else None
    if phases is None or op.layout is not None:
        return None
    built, order = op.built, op.order
    disc = discretization(model.mesh, periodic, built.comm)
    pec, fixed = pec_surfaces(model), potential_surfaces(model)

    def convert(probe: tuple[complex, ...]) -> sp.csr_matrix:
        hcurl = hcurl_space(
            model, built, order, dirichlet=pec, periodic=True, phases=probe
        )
        h1 = h1_space(
            model,
            built,
            order,
            fixed,
            periodic=True,
            phases=probe,
            complex_valued=stretched,
        )
        return gradient_embedding(h1, hcurl)

    key = (
        *space_key(model, "h1", order, periodic=True, fixed=fixed),
        *(("complex",) if stretched else ()),
        "gradient template",
    )
    return disc.phased(key, phases, lambda: gradient_embedding(h1, op.space), convert)


def _stretched_projector(
    model: Model,
    op: DrivenOperator,
    wave_vector: tuple[float, float, float] | None,
    stretch: Stretch,
) -> DivFreeProjector:
    """`projector` with a layer: complex spaces, the stretched weight."""
    built, order = op.built, op.order
    periodic = model._periodic  # noqa: SLF001
    disc = discretization(model.mesh, periodic, built.comm)
    fixed = potential_surfaces(model)
    phases = bloch_phases(model, wave_vector) if periodic else None
    h1_key = (
        *space_key(
            model, "h1", order, periodic=bool(periodic), phases=phases, fixed=fixed
        ),
        "complex",
    )
    h1 = disc.space(
        h1_key,
        lambda: h1_space(
            model,
            built,
            order,
            fixed,
            periodic=bool(periodic),
            phases=phases,
            complex_valued=True,
        ),
        group=phases,
    )
    gradient = _bloch_gradient(model, op, h1, wave_vector, stretched=True)
    # the divergence constraint of the stretched medium: the same congruence
    # as the mass, so a tilted background keeps the weight complex symmetric
    weight = stretch_metric(stretch, "value", built.scale).compose(
        coefficient(built, real_eps(model))
    )
    nodes = np.asarray(model.mesh.nodes) / built.scale
    diameter = float(np.linalg.norm(np.ptp(nodes, axis=0)))
    h1_layout = None
    if op.layout is not None:
        h1_layout = disc.space((*h1_key, "layout"), lambda: RankLayout(h1, built.comm))
    return DivFreeProjector(
        op.space,
        h1,
        weight,
        order,
        diameter,
        layout=op.layout,
        h1_layout=h1_layout,
        periodic=bool(periodic),
        symmetry="complex_symmetric" if phases is None else "general",
        energy_weight=coefficient(built, _physical_eps(model)),
        gradient=gradient,
    )


def _physical_eps(model: Model) -> np.ndarray:
    """`real_eps`, zero on a perfectly matched layer's tetrahedra."""
    values = real_eps(model)
    layer = layer_tetrahedra(model.mesh, model.pml)
    if layer is None:
        return values
    return np.where(layer.reshape((-1,) + (1,) * (values.ndim - 1)), 0.0, values)


def layer_energy(
    model: Model, op: DrivenOperator
) -> Callable[[np.ndarray], np.ndarray] | None:
    r"""The layer and total energies of a coefficient vector; ``None`` without a layer.

    :math:`x \mapsto [W_\text{layer}(x),\ W(x)]` with
    :math:`W_\Omega(x) = \int_\Omega \operatorname{Re}\varepsilon_r\,|x|^2`.

    The background-weighted energy in a perfectly matched layer's
    tetrahedra and in the whole solve domain, of a coefficient vector of
    ``op.space``: their ratio is the share of a mode in the layer. Under
    ranks the integrals are those of the rank's own tetrahedra.
    """
    layer = layer_tetrahedra(model.mesh, model.pml)
    if layer is None:
        return None
    built = op.built
    eps = coefficient(built, real_eps(model))
    inside = layer[built.cell_order]
    gf = ngs.GridFunction(op.space)
    layout = op.layout or ONE_PROCESS

    def energy(x: np.ndarray) -> np.ndarray:
        gf.vec.FV().NumPy()[:] = x
        layout.mark_state(gf.vec)
        values = ngs.Integrate(
            (eps * gf) * ngs.Conj(gf),
            built.mesh,
            order=2 * op.order,
            element_wise=True,
        ).NumPy()
        values = np.real(values)
        return np.array([values[inside].sum(), values.sum()])

    return energy


def element_energy(
    model: Model, op: DrivenOperator
) -> Callable[[np.ndarray], np.ndarray]:
    """``x -> ∫ Re(eps_r) x . conj(x)`` per element of ``op``'s space.

    The returned function takes a coefficient vector of ``op.space`` and
    gives the integral over each tetrahedron in the engine mesh's element
    order (`gfem._engine.mesh.EngineMesh.cell_order` maps it to the
    mesh's), in the mesh's file units, at quadrature order ``2 order``.
    ``Re(eps_r)`` is `real_eps`'s: eps_inf on a law region, which the
    caller scales to its weight at a frequency (`law_scale`). Under ranks the
    integrals are those of the rank's own tetrahedra
    (`gfem._engine.mesh.EngineMesh.cell_order` is then the rank's).

    A perfectly matched layer's tetrahedra integrate to zero
    (`gfem._pml.layer_tetrahedra`): the energies, the mode normalization
    and the participations count the physical regions only.
    """
    built = op.built
    eps = coefficient(built, _physical_eps(model))
    gf = ngs.GridFunction(op.space)
    layout = op.layout or ONE_PROCESS

    def density(x: np.ndarray) -> np.ndarray:
        gf.vec.FV().NumPy()[:] = x
        layout.mark_state(gf.vec)
        values = ngs.Integrate(
            (eps * gf) * ngs.Conj(gf),
            built.mesh,
            order=2 * op.order,
            element_wise=True,
        )
        return values.NumPy()

    return density


def curl_energy(
    model: Model, op: DrivenOperator
) -> Callable[[np.ndarray], np.ndarray] | None:
    r"""``x -> \int |\nabla\times x|^2`` per element of the permeability-law regions.

    ``None`` without a permeability law. The returned function takes a
    coefficient vector of ``op.space`` and gives the integral over each
    tetrahedron in the engine mesh's element order, zero off the law
    regions and in a perfectly matched layer (the energies count the physical
    regions only), in the mesh's file units, at quadrature order ``2 order``.
    The mode energy weighs it per law region
    (`gfem._engine.dispersion.mu_energy_weight`).
    """
    regions = dispersion.mu_law_regions(model)
    if not regions:
        return None
    mask = np.zeros(len(model.mesh.volume_elements), bool)
    for mlr in regions:
        mask |= mlr.mask
    layer = layer_tetrahedra(model.mesh, model.pml)
    if layer is not None:
        mask &= ~layer
    built = op.built
    indicator = coefficient(built, mask.astype(float))
    gf = ngs.GridFunction(op.space)
    layout = op.layout or ONE_PROCESS

    def density(x: np.ndarray) -> np.ndarray:
        gf.vec.FV().NumPy()[:] = x
        layout.mark_state(gf.vec)
        curl = ngs.curl(gf)
        values = ngs.Integrate(
            indicator * (curl * ngs.Conj(curl)),
            built.mesh,
            order=2 * op.order,
            element_wise=True,
        )
        return values.NumPy()

    return density


class EnergyPart:
    """One part of the mode energy's volume term: ``int C u . v`` on some elements.

    ``C`` is ``Re(eps_r)`` on the part's tetrahedra (a region's, or one
    principal axis's ``Re(eps_k) a_k a_k^T`` of an anisotropic region's),
    zero elsewhere, as `element_energy` and `principal_energy` integrate it:
    eps_inf on a law region (`real_eps`), the phase rule's form there, which
    the mode energy scales by `law_scale` per mode.

    Attributes:
        values: ``C`` per tetrahedron (gfem order), ``(n,)`` or ``(n, 3, 3)``.
        elements: The part's tetrahedra, one boolean per tetrahedron.
        axis: The principal axis of an axis's part, else ``None``.
    """

    def __init__(
        self,
        op: DrivenOperator,
        values: np.ndarray,
        elements: np.ndarray,
        axis: int | None = None,
    ) -> None:
        self.values = values
        self.elements = elements
        self.axis = axis
        self.coefficient = coefficient(op.built, values)
        self._op = op
        self._form: ngs.BilinearForm | None = None

    def _integrand(self, u: Any, v: Any) -> Any:
        """The form's integrand on the test and trial functions."""
        return (self.coefficient * u) * v

    def apply(self, x: np.ndarray) -> np.ndarray:
        """``A x`` of the part's form (file units), matrix-free."""
        space = self._op.space
        if self._form is None:
            u, v = space.TnT()
            form = ngs.BilinearForm(space, symmetric=True, nonassemble=True)
            form += self._integrand(u, v) * quadrature.dx(self._op.order)
            self._form = form
        source = ngs.GridFunction(space).vec
        target = source.CreateVector()
        source.FV().NumPy()[:] = x
        # under ranks the piece is a state (cumulated); the result is a load
        (self._op.layout or ONE_PROCESS).mark_state(source)
        self._form.Apply(source, target)
        return target.FV().NumPy().copy()


class GradientEnergyPart(EnergyPart):
    r"""One part of a 2D Hz electric energy: :math:`\int C\,\nabla u\cdot\nabla v`.

    The electric field of an :math:`H_z` mode is
    :math:`\nabla H_z\times\hat z/(\mathrm i\omega\varepsilon_0\varepsilon)`, so
    its energy is a gradient form of :math:`\operatorname{Re}\varepsilon_c /
    |\varepsilon_c|^2` (a loss tangent included, no conductivity) over
    :math:`2\varepsilon_0\omega^2`. ``values`` is that ratio on the part's
    triangles, zero elsewhere; the factor of :math:`\omega` is the caller's.

    Attributes:
        slope: :math:`\mathrm d C/\mathrm d\operatorname{Re}\varepsilon_r` per
            triangle (gfem order), zero off the part.
    """

    def __init__(
        self,
        op: DrivenOperator,
        values: np.ndarray,
        elements: np.ndarray,
        slope: np.ndarray,
    ) -> None:
        super().__init__(op, values, elements)
        self.slope = slope

    def _integrand(self, u: Any, v: Any) -> Any:
        return (self.coefficient * ngs.grad(u)) * ngs.grad(v)


def energy_parts_hz(
    model: Model, op: DrivenOperator, regions: tuple[str, ...]
) -> tuple[list[EnergyPart], list[EnergyPart]]:
    r"""The 2D Hz mode energy's gradient parts per region, and its phase parts.

    The electric energy of an :math:`H_z` mode is
    :math:`\sum_r \int_r C\,|\nabla H_z|^2/(2\varepsilon_0\omega^2)` with
    :math:`C = \operatorname{Re}\varepsilon_c/|\varepsilon_c|^2 =
    1/(\varepsilon_r(1 + \tan^2\delta))` (`GradientEnergyPart`); the phase
    rule of the mode is the form :math:`\int\operatorname{Re}\mu_r\,u v`
    (`EnergyPart`), which has no permittivity in it.
    """
    mesh = model.mesh
    # The factor reads the real permittivity and the loss tangent only. A law
    # region's weight is eps_W / |eps(omega)|^2, not what the law=1.0
    # placeholder gives, and an imaginary eps_r changes |eps_c|: the 2D rule
    # refuses the mode-field gradients of both. The omega gradient of such a
    # model still builds these parts and reads them under a zero cotangent,
    # so no assertion can stand here.
    eps = np.real(element_values(model, "eps_r", law=1.0))
    tan = np.real(element_values(model, "tan_delta"))
    mu = np.real(element_values(model, "mu_r"))
    ratio = 1.0 / (eps * (1.0 + tan**2))
    slope = -ratio / eps
    energy, phase = [], []
    for region in regions:
        inside = np.zeros(len(mesh.volume_elements), dtype=bool)
        inside[mesh.elements(region)] = True
        energy.append(
            GradientEnergyPart(
                op,
                np.where(inside, ratio, 0.0),
                inside,
                np.where(inside, slope, 0.0),
            )
        )
        phase.append(EnergyPart(op, np.where(inside, mu, 0.0), inside))
    return energy, phase


def energy_parts(
    model: Model,
    op: DrivenOperator,
    regions: tuple[str, ...],
    anisotropic: tuple[str, ...],
) -> tuple[list[EnergyPart], list[list[EnergyPart]]]:
    """The volume energy's parts per region, and per principal axis.

    Returns one `EnergyPart` per region of ``regions`` (they add up to the
    `element_energy` form on the solve domain), and for each region of
    ``anisotropic`` its three axis parts (adding up to its region part),
    the forms of the eigenmode ratios' explicit energy terms
    (`gfem._engine.sensitivity.energy_term`).
    """
    mesh = model.mesh
    eps = real_eps(model)

    def members(region: str) -> np.ndarray:
        inside = np.zeros(len(mesh.volume_elements), dtype=bool)
        inside[mesh.elements(region)] = True
        return inside

    def masked(values: np.ndarray, inside: np.ndarray) -> np.ndarray:
        shape = (-1,) + (1,) * (values.ndim - 1)
        return np.where(inside.reshape(shape), values, 0.0)

    parts = [
        EnergyPart(op, masked(eps, inside), inside)
        for inside in (members(r) for r in regions)
    ]
    axes_parts = []
    if anisotropic:
        values, axes = principal_permittivity(model, anisotropic)
        for region in anisotropic:
            inside = members(region)
            axes_parts.append(
                [
                    EnergyPart(
                        op,
                        masked(
                            values[:, k, None, None]
                            * axes[:, k, :, None]
                            * axes[:, k, None, :],
                            inside,
                        ),
                        inside,
                        axis=k,
                    )
                    for k in range(3)
                ]
            )
    return parts, axes_parts


def principal_energy(
    model: Model, op: DrivenOperator, regions: tuple[str, ...]
) -> Callable[[np.ndarray], np.ndarray]:
    """``x -> ∫ eps_k |a_k . x|^2`` per element and principal axis.

    `element_energy` split along the principal axes ``a_k`` of the
    anisotropic ``regions`` (`gfem._engine.coefficients.anisotropic_regions`),
    with their real principal ``eps_k``: ``(n, 3)`` in the engine mesh's
    element order, zero outside ``regions``. The three columns add up to
    `element_energy` on ``regions``.
    """
    built = op.built
    values, axes = principal_permittivity(model, regions)
    parts = [
        coefficient(
            built,
            values[:, k, None, None] * axes[:, k, :, None] * axes[:, k, None, :],
        )
        for k in range(3)
    ]
    gf = ngs.GridFunction(op.space)
    layout = op.layout or ONE_PROCESS

    def density(x: np.ndarray) -> np.ndarray:
        gf.vec.FV().NumPy()[:] = x
        layout.mark_state(gf.vec)
        return np.stack(
            [
                ngs.Integrate(
                    (part * gf) * ngs.Conj(gf),
                    built.mesh,
                    order=2 * op.order,
                    element_wise=True,
                ).NumPy()
                for part in parts
            ],
            axis=1,
        )

    return density


class DivFreeProjector:
    """``x -> x - G (G^H M0 G)^-1 G^H M0 x`` on an H(curl) space.

    The curl-curl operator vanishes on gradients, so every gradient of an
    H1 function (zero on the `PEC` surfaces and the lossy walls, where a
    gradient with a tangential part is no null vector: the wall term acts
    on it) is an eigenvector of the
    eigenmode problem at frequency 0, a huge null space next to the
    physical modes. When the target lies below about half a mode's
    frequency, shift-invert returns these first. Projecting every Arnoldi
    vector onto the complement of the gradients, orthogonal in the
    electric-energy inner product ``M0`` (``∫ Re(eps_r) u . v``), keeps
    them out, with ``G`` the exact embedding of ``grad H1(p)`` into
    first-kind Nédélec of order p and ``G^H M0 G`` the H1 form ``∫ Re(eps_r)
    grad φ . grad ψ``, factorized once. A volume of the solve domain without
    a fixed surface has constant potentials (zero gradient) in the kernel of that
    form; a mass term about 1e-10 of the stiffness removes them without
    affecting the projection.

    The spaces are real (``G`` real, ``G^H = G^T``), or complex under a
    Bloch phase: then ``G``, ``M0`` (Hermitian) and the H1 form (Hermitian
    positive definite, factored by LU, never sparse Cholesky) are complex,
    and a Bloch eigenvector satisfies ``G^H M0 x = 0``, not ``G^T M0 x =
    0``.

    Under ranks (``layout``, real spaces only) ``x`` is a state, ``M0 x`` a load,
    :math:`G^T` maps a load to a load and ``G`` a state to a state, through NGSolve's
    own ``ParallelMatrix`` ``G``, and the H1 form is factored by MUMPS on
    ``h1_layout``. Between periodic spaces ``G`` is instead the
    conversion each rank computes alone, a local CSR, as the periodic
    expansion is (`gfem._engine.driven.expansion_matrix`): NGSolve's parallel
    conversion is wrong on a paired mesh. One process keeps SciPy's
    CSR ``G``.

    Args:
        hcurl: The H(curl) space (the solve's numbering and `PEC` DOFs):
            real, or the complex Bloch-phased solve space.
        h1: The H1 space of the same order, domain, periodicity and phases,
            fixed on the `PEC` surfaces and the lossy walls (complex iff
            ``hcurl`` is).
        eps: ``Re(eps_r)`` per element, an NGSolve coefficient (scalar or
            3x3).
        order: The polynomial order (quadrature).
        diameter: Size of the domain in mesh file units.
        layout: The H(curl) space's layout across ranks, ``None`` on one process.
        h1_layout: The H1 space's, with ``layout``.
        periodic: Whether the spaces are periodic (a local ``G`` under ranks).
        symmetry: The H1 form's (`gfem._linalg` symmetry): ``"hermitian"``
            for a real weight, ``"complex_symmetric"`` for a perfectly
            matched layer's complex weight on plain spaces, ``"general"``
            for that weight under a Bloch phase.
        energy_weight: The weight of `energy`'s form when it is not
            ``eps`` (a layer's: the physical regions' ``Re(eps_r)``),
            ``None`` to read the projection's own form.
        gradient: ``G`` as the caller built it, on one process (a Bloch
            phase's, `projector`), ``None`` for NGSolve's conversion here.
    """

    def __init__(
        self,
        hcurl: ngs.FESpace,
        h1: ngs.FESpace,
        eps: ngs.CoefficientFunction,
        order: int,
        diameter: float,
        *,
        layout: DofLayout | None = None,
        h1_layout: DofLayout | None = None,
        periodic: bool = False,
        symmetry: Symmetry = "hermitian",
        energy_weight: ngs.CoefficientFunction | None = None,
        gradient: sp.csr_matrix | None = None,
    ) -> None:
        """Build ``G``, ``M0`` and factorize the H1 form."""
        dx = quadrature.dx(order)
        self._layout = layout or ONE_PROCESS
        #: Whether the spaces are complex (a Bloch phase, or a layer).
        self.complex = bool(hcurl.is_complex)
        self._symmetry = symmetry
        # a complex Hermitian form is not symmetric: PARDISO reads the flag
        symmetric = symmetry == "complex_symmetric" or not self.complex
        u, v = hcurl.TnT()

        def mass_form(weight):
            form = ngs.BilinearForm(hcurl, symmetric=symmetric)
            form += (weight * u) * v * dx
            with _timing.phase("assemble"):
                form.Assemble()
            return form.mat

        #: The projection's form on the H(curl) space.
        self._weight = mass_form(eps)
        #: ``M0``, the electric-energy form `energy` applies.
        self.mass = self._weight if energy_weight is None else mass_form(energy_weight)
        phi = h1.TrialFunction()
        local = layout is not None and periodic
        #: NGSolve's G under ranks between plain spaces, a ``ParallelMatrix``;
        #: ``None`` on one process and between periodic spaces.
        self._parallel_g: Any = None
        #: Whether ``_g`` is a rank's local G (periodic spaces under ranks).
        self._local_g = local
        if gradient is not None:
            self._g = gradient
        else:
            if local:
                g = ngs.ConvertOperator(
                    h1, hcurl, trial_proxy=ngs.grad(phi), localop=True, parmat=False
                )
            else:
                g = ngs.ConvertOperator(h1, hcurl, trial_proxy=ngs.grad(phi))
            if layout is not None and not local:
                self._parallel_g = g
            else:
                rows, cols, values = g.COO()
                self._g = sp.csr_matrix(
                    (np.asarray(values), (np.asarray(rows), np.asarray(cols))),
                    shape=(g.height, g.width),
                )
                self._g.eliminate_zeros()
        if self._parallel_g is None:
            # G^H as CSR, so a product with it runs row by row like G's
            self._gh = self._g.conj().T.tocsr()
        phi, psi = h1.TnT()
        laplace = ngs.BilinearForm(h1, symmetric=symmetric)
        laplace += (eps * ngs.grad(phi)) * ngs.grad(psi) * dx
        laplace += (_REGULARIZATION / diameter**2) * phi * psi * dx
        self._laplace = _linalg.prepare(
            Operator(laplace, h1.FreeDofs(), layout=h1_layout),
            symmetry=symmetry,
            kind="direct",
        )

    def energy(self, x: np.ndarray) -> np.ndarray:
        """``M0 x`` (on a real space, complex ``x`` part by part): a load."""
        return self._apply(self.mass, x)

    def _apply(self, matrix, x: np.ndarray) -> np.ndarray:
        layout = self._layout
        if self.complex:
            return matvec(matrix, x, layout=layout)
        return matvec(matrix, x.real, layout=layout) + 1j * matvec(
            matrix, x.imag, layout=layout
        )

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """``x`` without its gradient part (``(n,)`` complex).

        A real ``G`` and ``G^T`` act on the real and imaginary parts
        separately: a product with a complex vector would copy ``G`` to
        complex on every call. The result is bit-identical.
        """
        energy = self._apply(self._weight, x)
        if self._parallel_g is not None or self._local_g:
            return self._project_on_ranks(x, energy)
        if self.complex:
            return x - self._g @ self._laplace.solve(self._gh @ energy)
        rhs = self._gh @ energy.real + 1j * (self._gh @ energy.imag)
        phi = self._laplace.solve(rhs)
        return x - (self._g @ phi.real + 1j * (self._g @ phi.imag))

    def _project_on_ranks(self, x: np.ndarray, energy: np.ndarray) -> np.ndarray:
        """`__call__` under ranks: :math:`G^T` of the load, MUMPS, ``G`` of the state.

        The real H1 factors solve the real and imaginary parts as two columns;
        a layer's complex factors solve them as one complex column (``G`` is
        real there: no Bloch phase).
        """
        if self._symmetry != "hermitian":
            rhs = self._g_apply(energy.real, transpose=True) + 1j * self._g_apply(
                energy.imag, transpose=True
            )
            phi = self._laplace.solve(rhs)
            return x - (
                self._g_apply(phi.real).real + 1j * self._g_apply(phi.imag).real
            )
        rhs = np.stack(
            [self._g_apply(e, transpose=True) for e in (energy.real, energy.imag)],
            axis=1,
        )
        phi = self._laplace.solve(rhs).real
        return x - (self._g_apply(phi[:, 0]) + 1j * self._g_apply(phi[:, 1]))

    def _g_apply(self, values: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        """``G`` of a real H1 state (a state), or :math:`G^T` of a real load (a load).

        A local ``G`` maps them on each rank's own DOFs, with no exchange.
        """
        if self._local_g:
            return (self._gh if transpose else self._g) @ values
        g = self._parallel_g
        source = g.CreateColVector() if transpose else g.CreateRowVector()
        target = g.CreateRowVector() if transpose else g.CreateColVector()
        source.FV().NumPy()[:] = values
        if transpose:
            self._layout.mark_load(source)
            target.data = g.T * source
            target.Distribute()
        else:
            self._layout.mark_state(source)
            target.data = g * source
            target.Cumulate()
        return target.FV().NumPy().copy()

    def free(self) -> None:
        """Release the H1 factorization."""
        self._laplace.free()
