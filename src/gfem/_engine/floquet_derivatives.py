r"""The derivative of a driven solve's Floquet terms along an in-plane direction.

Everything a Floquet surface adds to the driven problem is a function of the
wave vectors :math:`\kappa_o=\mathbf{k}+m\,b_1+n\,b_2` of its orders, so
differentiating the solve along a direction :math:`u` of the lattice plane
differentiates these terms, with no extra solve. One frequency's solve space
holds :math:`A=P^\mathsf{H}KP+UCU^\mathsf{H}`, with

- :math:`K` the plain operator on the unpaired space, the surfaces' Robin
  terms included, and :math:`P` the Bloch-phased periodic expansion;
- :math:`U=\Phi\,P^\mathsf{H}v` the Fourier projections
  :math:`v_o=\int_\Gamma N\cdot\hat e_o\,e^{-i\kappa_o\cdot r}\,dS` (one
  column per order and polarization, :math:`\Phi` the free-DOF mask);
- :math:`C=\operatorname{diag}\big((\lambda_o-i k_0 n/\mu)/A\big)`.

A port reads :math:`S_{pq}=d_pd_q(w_{pq}-\delta_{pq}D_q)` with
:math:`w_{pq}=r_p\,U_{c_p}^\mathsf{H}x_q`, and is fed by
:math:`b_q=e_q\,U_{c_q}`, with :math:`e_q=2\lambda_q\sqrt{2Z_q/A}`,
:math:`r_p=\sqrt{A/(2Z_p)}/A` and :math:`d_p=e^{\gamma_p\ell_p}`.

What moves along :math:`u` is the contents of `OrderDerivative`: the
derivatives of the scalars of `gfem._floquet_exterior.exterior_scalars`
(:math:`\gamma_o`, :math:`\lambda_o`, the load, the row, :math:`Z_o` and the
direct term; `order_derivatives`, one ``jax.jvp`` of that function), of the
projections :math:`v`
(`projections_derivative`) and from them of :math:`U`, :math:`C`,
:math:`e`, :math:`r` and :math:`d`. `order_term` contracts them with the
adjoint, the solution and the cotangents.

The polarization basis :math:`\hat e_o` is frozen on the forward's
:math:`\kappa=0` branch (:math:`\partial\hat e:=0`): an unported order there
leaves the operator smooth, and a ported one has an S entry that jumps with
the direction of approach, so only basis-invariant functionals (powers summed
over both polarizations) have a gradient.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import ngsolve as ngs
import numpy as np
import scipy.constants as const
import scipy.sparse

from gfem._engine.domain import boundary_region
from gfem._engine.floquet_ports import (
    FloquetPortCoupling,
    FloquetSurfaceCoupling,
    projections,
)
from gfem._engine.mesh import EngineMesh
from gfem._floquet import (
    POLARIZATIONS,
    ZERO_KAPPA_RTOL,
    SurfaceOrders,
    loss_products,
    zero_loss_refusal,
)
from gfem._floquet_exterior import ExteriorTangent, exterior_jvp
from gfem._linalg.base import free_mask
from gfem.errors import NonDifferentiableError

__all__ = [
    "FloquetColumns",
    "FloquetDirections",
    "MediumDerivatives",
    "OrderDerivative",
    "UnpairedForms",
    "medium_derivative",
    "medium_derivatives",
    "order_derivatives",
    "order_term",
    "projections_derivative",
]


@dataclasses.dataclass(frozen=True, eq=False)
class OrderDerivative:
    r"""The derivative of one frequency's Floquet terms along one direction.

    Attributes:
        dK: :math:`\sum_q L_q^\mathsf{T}\,\partial K_\mathrm{vol}\,x_q`, the
            derivative of the solve operator's part that is not the surfaces'
            low-rank term, contracted with the negated adjoint :math:`L=-\Lambda`
            and the solution (0 if the direction moves none of it).
        dU: ``(ndof, n_cols)`` :math:`\partial U`, the columns of the Floquet
            surfaces in the order of `FloquetColumns`; ``None`` where the
            direction does not move them (the half-space medium).
        dC: ``(n_cols,)`` the diagonal of :math:`\partial C`.
        de: ``(n_ports,)`` :math:`\partial e_q`, the excitation's factor.
        dr: ``(n_ports,)`` :math:`\partial r_p`, the reading's factor.
        dgamma: ``(n_ports,)`` :math:`\partial\gamma_p` of the port's order:
            `order_term` forms the de-embedding's
            :math:`\partial d_p=\ell_p\,\partial\gamma_p\,d_p` at the solve's
            offsets :math:`\ell_p` (a kept coupling serves every offset).
        dz: ``(n_ports,)`` :math:`\partial Z_p`, the reference impedance.
        ddirect: ``(n_ports,)`` :math:`\partial D_p`, the direct term the
            excited port subtracts from its own reading (1 over a homogeneous
            exterior, so 0 there).
            The per-port arrays are 0 at a port that is not a Floquet
            port, and at a Floquet port whose order does not propagate.
    """

    dK: complex  # noqa: N815
    dU: np.ndarray | None  # noqa: N815
    dC: np.ndarray  # noqa: N815
    de: np.ndarray
    dr: np.ndarray
    dgamma: np.ndarray
    dz: np.ndarray
    ddirect: np.ndarray


@dataclasses.dataclass(eq=False)
class FloquetColumns:
    r"""The Floquet surfaces' columns of :math:`U`, side by side.

    Attributes:
        surfaces: The Floquet surface couplings, in the system's order.
        offsets: The first column of each surface.
        vectors: ``(ndof, n_cols)`` :math:`U` of all of them.
        column: The column of each Floquet port (by port index).
        ports: Each Floquet port's coupling (by port index).
    """

    surfaces: list[FloquetSurfaceCoupling]
    offsets: list[int]
    vectors: np.ndarray
    column: dict[int, int]
    ports: dict[int, FloquetPortCoupling]

    @classmethod
    def of(cls, couplings: Sequence[Any]) -> FloquetColumns | None:
        """The Floquet couplings among ``couplings``, or ``None`` without any."""
        surfaces = [c for c in couplings if isinstance(c, FloquetSurfaceCoupling)]
        if not surfaces:
            return None
        offsets, column, ports = [], {}, {}
        n = 0
        for c in surfaces:
            offsets.append(n)
            for port in c.ports:
                column[port.index] = n + port.column
                ports[port.index] = port
            n += c.vectors.shape[1]
        vectors = np.concatenate([c.vectors for c in surfaces], axis=1)
        return cls(surfaces, offsets, vectors, column, ports)

    def shift(self, omega: float) -> np.ndarray:
        r"""``(n_cols,)`` the diagonal of :math:`C` at ``omega``."""
        return np.concatenate([c.shift_at(omega) for c in self.surfaces])


def _lattice_directions(frame: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The in-plane part of ``u``, ``(3,)``."""
    return (u @ frame[0]) * frame[0] + (u @ frame[1]) * frame[1]


def _zero_tangent(surface_orders: SurfaceOrders) -> ExteriorTangent:
    """The derivative of a surface that the direction does not move."""
    return ExteriorTangent(
        *(
            np.zeros_like(getattr(surface_orders.exterior, f))
            for f in ExteriorTangent._fields
        )
    )


def _unit_tangents(primals: Sequence[Any], moved: int, value: Any) -> tuple[Any, ...]:
    """The tangents of ``primals``: ``value`` on the input ``moved``, 0 elsewhere."""
    return tuple(
        value if i == moved else np.zeros(np.shape(x)) for i, x in enumerate(primals)
    )


def _jvp(
    surface_orders: SurfaceOrders,
    tangents: tuple[Any, ...],
    *,
    layer_tangents: tuple[Any, Any] | None = None,
    thickness_tangent: Any = None,
) -> ExteriorTangent:
    """`exterior_jvp` of the surface's exterior along a direction of its inputs.

    ``tangents`` are those of ``surface_orders.exterior_inputs``; the layers
    beyond the face, with their lengths, are passed along when there are any
    (a direction in them is ``layer_tangents`` and ``thickness_tangent``).
    """
    primals = surface_orders.exterior_inputs
    if surface_orders.layers is None:
        return exterior_jvp(primals, tangents, kept=surface_orders.kept)
    layers, thickness = surface_orders.layers
    return exterior_jvp(
        primals,
        tangents,
        kept=surface_orders.kept,
        layers=layers,
        thickness=thickness,
        layer_tangents=layer_tangents,
        thickness_tangent=thickness_tangent,
    )


def _guard_grazing(surface_orders: SurfaceOrders, what: str, remedy: str) -> None:
    """Raise `NonDifferentiableError` for a modelled order exactly at grazing.

    The scalars are infinite there (TM) or have an infinite derivative, and the
    forward carries the order as a constraint row. This runs before JAX, which
    would return inf or NaN. An unmodelled order may graze: the solve does not
    hold it.
    """
    rows, face = surface_orders.rows, surface_orders.face
    modelled = surface_orders.modelled[None, :]
    bad = (rows.gamma == 0).any(-1) | surface_orders.infinite.any(-1)
    bad &= modelled
    if bad.any():
        f, o = np.argwhere(bad)[0]
        raise NonDifferentiableError(
            f"{what} cannot be differentiated here: the diffraction order "
            f"{rows.orders[o]} of surface {face.surface!r} is exactly grazing "
            f"(gamma = 0) at {rows.frequency[f]:g} Hz, where its derivative is "
            f"infinite and the solve holds it as a constraint; {remedy}"
        )


def order_derivatives(
    surface_orders: SurfaceOrders, directions: Sequence[np.ndarray]
) -> list[ExteriorTangent]:
    r"""The derivatives of the exterior scalars along in-plane wave vector directions.

    The scalars of a surface (`gfem._floquet_exterior.exterior_scalars`) depend
    on the wave vector through :math:`\kappa_t=|\boldsymbol\kappa_{o,t}|` of
    each order only. Along a unit direction :math:`u` of the lattice plane
    (the wave vector in rad/m), :math:`\partial\kappa_t=
    \boldsymbol\kappa_{o,t}\cdot u/\kappa_t` (0 at :math:`\kappa_t=0`, where
    the scalars depend on :math:`\kappa_t^2`), and one ``jax.jvp`` of the
    function gives the rest.

    Args:
        surface_orders: The surface's order table (all its frequency rows).
        directions: Unit vectors in the lattice plane, ``(3,)`` each.

    Returns:
        One `ExteriorTangent` per direction: the derivatives of
        :math:`\gamma`, :math:`\gamma_s`, :math:`\lambda`, the load, the row,
        :math:`Z` and :math:`D` per (frequency, order, polarization), and of the
        Robin weight (0). In 1/m, not scaled to file units.

    Raises:
        NonDifferentiableError: A modelled order has :math:`\gamma_o=0`
            exactly at a frequency: the derivative is infinite there, and the
            forward carries the order as a constraint row. Also in a layer
            between the face and the half-space medium, where the forward takes
            the layer's limit.
    """
    _guard_grazing(
        surface_orders,
        "the Bloch wave vector (problem.wave_vector)",
        "move the wave vector or the frequency off the anomaly, or wrap "
        "problem.wave_vector in jax.lax.stop_gradient",
    )
    _guard_interior_grazing(surface_orders)
    frame = surface_orders.face.frame
    kappa = surface_orders.rows.wave_vector
    in_plane = (kappa @ frame[0])[..., None] * frame[0] + (kappa @ frame[1])[
        ..., None
    ] * frame[1]
    primals = surface_orders.exterior_inputs
    norm = np.asarray(primals[0])
    out = []
    for u in directions:
        along = in_plane @ np.asarray(u, float)
        d_norm = np.where(norm > 0, along / np.where(norm > 0, norm, 1.0), 0.0)
        out.append(_jvp(surface_orders, _unit_tangents(primals, 0, d_norm)))
    return out


def _reference_derivatives(
    surface_orders: SurfaceOrders, row: int, direction: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    r"""``(dte, dtm)``: ``(n_o, 3)`` the derivatives of the references :math:`\hat e`.

    :math:`\partial\hat e^\mathrm{TM}=(\Pi u-\hat\kappa(\hat\kappa\cdot
    u))/|\kappa_{o,t}|` and :math:`\partial\hat e^\mathrm{TE}=\hat e_3\times
    \partial\hat e^\mathrm{TM}`, with :math:`\Pi` the projector onto the
    lattice plane; 0 on the forward's :math:`\kappa=0` branch.
    """
    face = surface_orders.face
    frame = face.frame
    kappa = surface_orders.rows.wave_vector[row]
    k1, k2 = kappa @ frame[0], kappa @ frame[1]
    norm = np.hypot(k1, k2)
    zero = norm <= ZERO_KAPPA_RTOL * float(
        np.linalg.norm(face.reciprocal, axis=1).max()
    )
    safe = np.where(zero, 1.0, norm)
    that = (k1[:, None] * frame[0] + k2[:, None] * frame[1]) / safe[:, None]
    along = _lattice_directions(frame, np.asarray(direction, float))
    dtm = (along - that * (that @ along)[:, None]) / safe[:, None]
    dtm = np.where(zero[:, None], 0.0, dtm)
    return np.cross(frame[2], dtm), dtm


def projections_derivative(
    built: EngineMesh,
    unpaired: ngs.FESpace,
    order: int,
    surface_orders: SurfaceOrders,
    directions: Sequence[np.ndarray],
    *,
    row: int = 0,
    v: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    r"""The projections :math:`v` and their derivatives along ``directions``.

    Along a unit direction :math:`u` (:math:`r` in metres, the mesh
    coordinates times ``built.scale``)

    .. math::

        \partial v_o = \int_\Gamma N\cdot\big(\partial\hat e_o
        - i\,(u\cdot r)\,\hat e_o\big)\,e^{-i\kappa_o\cdot r}\,dS,

    assembled as one linear form per column on the forward's pinned
    quadrature (`gfem._engine.floquet_ports.projections`).

    Args:
        built: The engine mesh.
        unpaired: The complex unpaired H(curl) space.
        order: The element order.
        surface_orders: The surface's order table.
        directions: Unit vectors in the lattice plane, ``(3,)`` each.
        row: The table's row the forward read (the output grid's first
            frequency).
        v: The surface's projections, when the caller has them.

    Returns:
        ``(v, dv)``: ``(unpaired ndof, 2 n_o)`` each, zero on the space's
        fixed DOFs, ``dv`` one per direction.
    """
    if v is None:
        v = projections(built, unpaired, order, surface_orders, row)
    region = boundary_region(built, (surface_orders.face.surface,))
    # the forward's rule: psi oscillates across the face
    rule = ngs.IntegrationRule(ngs.ET.TRIG, 2 * order + 6)
    ds = ngs.ds(definedon=region, intrules={ngs.ET.TRIG: rule})
    test = unpaired.TestFunction()
    free = free_mask(unpaired.FreeDofs(), unpaired.ndof)
    rows = surface_orders.rows
    kappa = rows.wave_vector[row] * built.scale  # rad per file unit
    references = (rows.te[row], rows.tm[row])
    out = []
    for direction in directions:
        u = np.asarray(direction, float)
        along = built.scale * (
            float(u[0]) * ngs.x + float(u[1]) * ngs.y + float(u[2]) * ngs.z
        )
        dte, dtm = _reference_derivatives(surface_orders, row, u)
        derivatives = (dte, dtm)
        dv = np.zeros_like(v)
        for o, k in enumerate(kappa):
            phase = ngs.exp(-1j * (k[0] * ngs.x + k[1] * ngs.y + k[2] * ngs.z))
            for p in range(len(POLARIZATIONS)):
                ref = ngs.CF(tuple(float(c) for c in references[p][o]))
                dref = ngs.CF(tuple(float(c) for c in derivatives[p][o]))
                form = ngs.LinearForm(unpaired)
                form += phase * (dref - 1j * along * ref) * test.Trace() * ds
                form.Assemble()
                dv[:, 2 * o + p] = form.vec.FV().NumPy() * free
        out.append(dv)
    return v, out


class UnpairedForms:
    """Matrix-free forms of extra pieces on the unpaired space.

    The Floquet surfaces' Robin terms, which the plain operator of the
    unpaired space does not carry but the periodic one does.
    """

    def __init__(self, space: ngs.FESpace, pieces: Sequence[Any]) -> None:
        self.space = space
        self.pieces = list(pieces)
        u, v = space.TnT()
        self._forms = []
        for piece in self.pieces:
            form = ngs.BilinearForm(space, symmetric=True, nonassemble=True)
            form += piece.integrand(u, v)
            self._forms.append(form)

    def apply(self, omega: float, x: np.ndarray) -> np.ndarray:
        r""":math:`\sum_k\theta_k(\omega)A_kX` of the pieces, ``X`` ``(ndof, m)``."""
        out = np.zeros(x.shape, complex)
        source = ngs.GridFunction(self.space).vec
        target = source.CreateVector()
        for piece, form in zip(self.pieces, self._forms, strict=True):
            theta = complex(piece.theta(omega))
            for j, column in enumerate(x.T):
                source.FV().NumPy()[:] = column
                form.Apply(source, target)
                out[:, j] += theta * target.FV().NumPy()
        return out


def _surface_derivatives(
    columns: FloquetColumns,
    tables: Sequence[SurfaceOrders],
    scalars: Sequence[ExteriorTangent],
    *,
    scale: float,
    n: int,
    row: int,
    n_ports: int,
    shift: Sequence[complex] | None = None,
) -> tuple[np.ndarray, ...]:
    r"""``(dC, de, dr, dgamma, dz, ddirect)`` of one frequency along one direction.

    The eigenvalue :math:`\lambda` of the forward is multiplied by the mesh's
    ``scale`` (per file unit) and the face area is in file units squared, so
    :math:`\partial C=\mathrm{scale}\,\partial\lambda/A`, plus ``shift`` (per
    surface) on its modelled columns where the direction moves the Robin
    weight. The load and the row carry the file units of the couplings
    (`gfem._engine.floquet_ports.floquet_couplings`): ``scale**2`` and
    ``scale`` times the table's.

    Args:
        columns: The Floquet columns.
        tables: The surfaces' order tables, in the order of ``columns``.
        scalars: Per surface, the derivative of its exterior scalars along the
            direction (`ExteriorTangent`, ``(n_f, n_o, 2)`` each).
        scale: The mesh file unit, m.
        n: The frequency's index in the problem's grid (the ports' arrays).
        row: The frequency's row of the order tables.
        n_ports: The model's number of ports.
        shift: Per surface, :math:`\partial C` added to its modelled
            columns (0 by default).
    """
    dC = np.zeros(columns.vectors.shape[1], complex)
    de, dr, dg, dz, dd = (np.zeros(n_ports, complex) for _ in range(5))
    for k, (c, off, so, t) in enumerate(
        zip(columns.surfaces, columns.offsets, tables, scalars, strict=True)
    ):
        area = so.face.area / scale**2
        extra = 0.0 if shift is None else shift[k]
        for o in np.flatnonzero(so.modelled):
            for p in range(len(POLARIZATIONS)):
                dC[off + 2 * o + p] = scale * t.lam_in[row, o, p] / area + extra
        for port in c.ports:
            o, p = divmod(port.column, 2)
            if not port.reads[n]:
                continue  # r = 0, d = 1: the row reads exactly 0
            de[port.index] = scale**2 * t.load[row, o, p]
            dr[port.index] = scale * t.row[row, o, p]
            dg[port.index] = t.gamma_s[row, o, p]
            dz[port.index] = t.z_ref[row, o, p]
            dd[port.index] = t.direct[row, o, p]
    return dC, de, dr, dg, dz, dd


@dataclasses.dataclass(eq=False)
class MediumDerivatives:
    r"""The derivatives of one surface's order scalars along its medium.

    Along one leaf of the half-space behind the surface, in one direction of
    the complex plane (`medium_derivatives`).

    Attributes:
        coupling: The surface's coupling.
        orders: The surface's order table.
        tangent: The derivative of the exterior scalars
            (`ExteriorTangent`, 1/m, not scaled to file units).
        dw: :math:`\partial w` of the Robin weight per frequency of the order
            table, ``(n_f,)``: real in a lossless medium, complex in an
            absorbing one.
        w: The Robin weight :math:`w` itself, ``(n_f,)`` (:math:`\sqrt{\varepsilon_r/
            \mu_r}` in a lossless medium).
    """

    coupling: FloquetSurfaceCoupling
    orders: SurfaceOrders
    tangent: ExteriorTangent
    dw: np.ndarray
    w: np.ndarray


#: The leaves whose derivative needs a medium that loses at every frequency.
LOSS_PROPS = ("tan_delta", "conductivity")


def medium_derivatives(
    surface_orders: SurfaceOrders,
    coupling: FloquetSurfaceCoupling,
    prop: str,
    direction: complex = 1.0,
    *,
    strict: bool = False,
) -> MediumDerivatives:
    r"""The order scalars' derivatives with respect to the medium behind a surface.

    One ``jax.jvp`` of `gfem._floquet_exterior.exterior_scalars` along a leaf
    of the isotropic half-space (`gfem._floquet.FloquetFace.value_tangent`):
    :math:`\varepsilon_r` or :math:`\mu_r` (both its tangential and its normal
    value move together), :math:`\tan\delta` or :math:`\sigma`. The orders'
    in-plane wave vectors, polarization references and projections do not
    move. A complex leaf is moved along :math:`1` (its real part) and along
    :math:`i` (its imaginary part), one call each.

    A loss leaf (``tan_delta``, ``conductivity``) and a complex leaf
    (``strict``) are differentiated only where the medium loses strictly,
    :math:`\mathrm{Im}(\varepsilon\mu)<0` at every frequency: at zero loss the
    medium sits on the edge of the passive set, where the rows that read grow
    as :math:`\sqrt{\text{loss}}` and the derivative is infinite.

    Args:
        surface_orders: The surface's order table (all its frequency rows).
        coupling: The surface's coupling (its ports and columns).
        prop: ``"eps_r"``, ``"mu_r"``, ``"tan_delta"`` or ``"conductivity"``.
        direction: ``1`` or ``1j``: the direction in the leaf's complex plane.
        strict: Whether the strictly lossy set is required (set for a complex
            leaf; a loss leaf always requires it).

    Raises:
        NonDifferentiableError: A modelled order has :math:`\gamma_o=0` exactly
            at a frequency (the derivative is infinite there, and the forward
            carries the order as a constraint row), or the leaf is a loss or
            a complex one and the medium does not lose at every frequency.
    """
    face = surface_orders.face
    if strict or prop in LOSS_PROPS:
        # every wave of the medium loses: each product of its principal values
        products = loss_products(*surface_orders.principal_values)
        if not np.all(products.imag < 0):
            raise NonDifferentiableError(
                zero_loss_refusal(prop, face.region, face.surface)
            )
    _guard_grazing(
        surface_orders,
        f"the medium behind Floquet surface {face.surface!r} (its {prop})",
        f"move the medium or the frequency off the anomaly, or wrap the "
        f"region's {prop} in jax.lax.stop_gradient",
    )
    primals = surface_orders.exterior_inputs
    d_eps, d_mu = face.value_tangent(prop, surface_orders.rows.frequency, direction)
    # the half-space is isotropic: the tangential and the normal value move together
    moved = {2: d_eps, 3: d_eps, 4: d_mu, 5: d_mu}
    tangents = tuple(
        np.asarray(moved[i], complex)
        if i in moved
        else np.zeros_like(np.asarray(x, float))
        for i, x in enumerate(primals)
    )
    tangent = _jvp(surface_orders, tangents)
    return MediumDerivatives(
        coupling,
        surface_orders,
        tangent,
        np.asarray(tangent.robin),
        np.asarray(surface_orders.exterior.robin),
    )


def medium_derivative(
    columns: FloquetColumns,
    tables: Mapping[str, SurfaceOrders],
    terms: Mapping[str, MediumDerivatives],
    *,
    n: int,
    row: int,
    omega: float,
    scale: float,
    n_ports: int,
    dK: complex,
) -> OrderDerivative:
    r"""One frequency's `OrderDerivative` along the medium of some surfaces.

    The projections do not move (:math:`\partial U=0`), the Robin weight does:
    :math:`\partial K=(\delta w/w)R` is the caller's ``dK`` (contracted with
    the adjoint and the solution) and the shift gains
    :math:`-ik_0'\,\delta w/A` on every modelled column, with
    :math:`k_0'=\omega\,\mathrm{scale}/c` per file unit. The surfaces that are
    not in ``terms`` do not move.

    Args:
        columns: The Floquet columns.
        tables: Every Floquet surface's order table, by surface.
        terms: The `medium_derivatives` of the surfaces behind the medium, by
            surface.
        n: The frequency's index in the problem's grid (the ports' arrays).
        row: The frequency's row of the order tables.
        omega: The angular frequency.
        scale: The mesh file unit, m.
        n_ports: The model's number of ports.
        dK: :math:`\sum_qL_q^\mathsf{T}(\delta w/w)R\,\xi_q`, the adjoint's
            contraction with the Robin terms of the surfaces in ``terms``.
    """
    k0_file = omega * scale / const.c
    ordered, scalars, shift = [], [], []
    for c in columns.surfaces:
        so = tables[c.surface]
        ordered.append(so)
        if c.surface in terms:
            t = terms[c.surface]
            scalars.append(t.tangent)
            area = so.face.area / scale**2
            shift.append(-1j * k0_file * t.dw[row] / area)
        else:
            scalars.append(_zero_tangent(so))
            shift.append(0.0)
    dC, de, dr, dg, dz, dd = _surface_derivatives(
        columns,
        ordered,
        scalars,
        scale=scale,
        n=n,
        row=row,
        n_ports=n_ports,
        shift=shift,
    )
    return OrderDerivative(dK, None, dC, de, dr, dg, dz, dd)


def thickness_derivatives(surface_orders: SurfaceOrders) -> list[ExteriorTangent]:
    r"""The derivatives of the exterior scalars along each length of the layers.

    One `ExteriorTangent` per length :math:`t_0..t_{N-1}` of the stack beyond
    the face (the rest of the face's layer, then the layers up to the one
    before the half-space medium), per m: a jvp of `exterior_scalars` along
    that length with the face and the layers fixed.

    Args:
        surface_orders: The surface's order table, with layers beyond its face.

    Raises:
        NonDifferentiableError: A modelled order is exactly grazing in the face
            medium, in the half-space medium (its derivative is infinite and the
            forward carries the order as a constraint row), or in a layer
            between them (the forward takes the slab limit there, which is not
            the limit of the derivative).
    """
    _guard_grazing(
        surface_orders,
        "the heights of the background stack's planes",
        "move the planes or the frequency off the anomaly, or wrap the heights "
        "in jax.lax.stop_gradient",
    )
    _guard_interior_grazing(surface_orders)
    thickness = () if surface_orders.layers is None else surface_orders.layers[1]
    primals = surface_orders.exterior_inputs
    zero = tuple(np.zeros(np.shape(x)) for x in primals)
    n = len(thickness)
    return [
        _jvp(surface_orders, zero, thickness_tangent=np.eye(n)[j]) for j in range(n)
    ]


def _guard_interior_grazing(surface_orders: SurfaceOrders) -> None:
    r"""Raise for a modelled order grazing in a layer between the face and the end.

    :math:`\gamma_j^2=\kappa^2-k_0^2\varepsilon_j\mu_j=0` exactly in a layer
    :math:`j<N`: the forward takes the layer's slab limit there, which is
    continuous in the values but not in the derivative's formula (the safe
    branch has a zero tangent where the true one is finite).
    """
    if surface_orders.layers is None:
        return
    (eps, mu), _ = surface_orders.layers
    kappa, k0 = surface_orders.exterior_inputs[:2]
    eps, mu = np.asarray(eps)[:, :-1], np.asarray(mu)[:, :-1]
    k0 = np.asarray(k0)
    g2 = (
        np.asarray(kappa)[:, :, None] ** 2
        - k0[:, None, None] ** 2 * eps[:, None, :] * mu[:, None, :]
    )
    bad = (g2 == 0) & surface_orders.modelled[None, :, None]
    if bad.any():
        f, o, j = np.argwhere(bad)[0]
        raise NonDifferentiableError(
            f"the derivative of the layered exterior of surface "
            f"{surface_orders.face.surface!r} cannot be taken here: the diffraction "
            f"order {surface_orders.rows.orders[o]} is exactly grazing "
            f"(gamma = 0) in layer {j} at "
            f"{surface_orders.rows.frequency[f]:g} Hz, where the forward takes the "
            "layer's limit and the derivative is not its limit. Move the layer's "
            "values or the frequency off the anomaly, or wrap the input in "
            "jax.lax.stop_gradient"
        )


def stack_derivative(
    columns: FloquetColumns,
    tables: Mapping[str, SurfaceOrders],
    tangents: Mapping[str, ExteriorTangent],
    *,
    n: int,
    row: int,
    scale: float,
    n_ports: int,
) -> OrderDerivative:
    r"""One frequency's `OrderDerivative` along a length of some surfaces' layers.

    The operator and the projections do not move (:math:`\partial K=0`,
    :math:`\partial U=0`): only the orders' scalars do. The surfaces that are
    not in ``tangents`` do not move.

    Args:
        columns: The Floquet columns.
        tables: Every Floquet surface's order table, by surface.
        tangents: The `thickness_derivatives` entry of each moved surface.
        n: The frequency's index in the problem's grid (the ports' arrays).
        row: The frequency's row of the order tables.
        scale: The mesh file unit, m.
        n_ports: The model's number of ports.
    """
    ordered = [tables[c.surface] for c in columns.surfaces]
    scalars = [
        tangents[so.face.surface] if so.face.surface in tangents else _zero_tangent(so)
        for so in ordered
    ]
    dC, de, dr, dg, dz, dd = _surface_derivatives(
        columns, ordered, scalars, scale=scale, n=n, row=row, n_ports=n_ports
    )
    return OrderDerivative(0.0, None, dC, de, dr, dg, dz, dd)


@dataclasses.dataclass(eq=False)
class FloquetDirections:
    r"""The Floquet surfaces' state along the in-plane directions of one backward.

    :math:`v`, :math:`\partial v` and :math:`\partial P` do not depend on the
    frequency of a uniform sweep (one wave vector per solve), so they are
    built once, with the per-order scalars of the table.

    Attributes:
        columns: The Floquet columns.
        d_u: Per direction, ``(ndof, n_cols)`` :math:`\partial U`.
        scalars: Per surface, `order_derivatives` of the table: one
            `ExteriorTangent` per direction.
        tables: The surfaces' order tables.
        scale: The mesh file unit, m.
    """

    columns: FloquetColumns
    d_u: list[np.ndarray]
    scalars: list[list[ExteriorTangent]]
    tables: list[SurfaceOrders]
    scale: float

    @classmethod
    def build(
        cls,
        columns: FloquetColumns,
        table: Mapping[str, SurfaceOrders],
        *,
        built: EngineMesh,
        unpaired: ngs.FESpace,
        order: int,
        expansion: scipy.sparse.csr_matrix,
        d_expansion_conj: Sequence[scipy.sparse.csr_matrix],
        solve_free: np.ndarray,
        directions: Sequence[np.ndarray],
        row: int,
    ) -> FloquetDirections:
        r"""Build :math:`\partial U` and the order scalars.

        Args:
            columns: The Floquet columns.
            table: The order tables by surface.
            built: The engine mesh.
            unpaired: The unpaired space.
            order: The element order.
            expansion: :math:`P`.
            d_expansion_conj: Per direction, :math:`\overline{\partial_uP}`.
            solve_free: The solve space's free-DOF mask.
            directions: Unit vectors in the lattice plane.
            row: The table's row the forward's projections read.
        """
        tables = [table[c.surface] for c in columns.surfaces]
        v_all, dv_all = [], [[] for _ in directions]
        for c, so in zip(columns.surfaces, tables, strict=True):
            v, dv = projections_derivative(
                built, unpaired, order, so, directions, row=row, v=c.projections
            )
            v_all.append(v)
            for d, part in enumerate(dv):
                dv_all[d].append(part)
        v = np.concatenate(v_all, axis=1)
        p_h = expansion.conj().T
        d_u = []
        for d in range(len(directions)):
            dv = np.concatenate(dv_all[d], axis=1)
            d_u.append((d_expansion_conj[d].T @ v + p_h @ dv) * solve_free[:, None])
        scalars = [order_derivatives(so, directions) for so in tables]
        return cls(columns, d_u, scalars, tables, built.scale)

    def derivative(
        self,
        n: int,
        row: int,
        direction: int,
        *,
        dK: complex,
        n_ports: int,
    ) -> OrderDerivative:
        r"""One frequency's `OrderDerivative` along one direction.

        The eigenvalue :math:`\lambda` of the forward is multiplied by the
        mesh's ``scale`` (per file unit) and the face area is in file units
        squared, so :math:`\partial C=\mathrm{scale}\,\partial\lambda/A`.

        Args:
            n: The frequency's index in the problem's grid (the ports' arrays).
            row: The frequency's row of the order tables.
            direction: The direction's index.
            dK: The operator's volume term (`OrderDerivative.dK`).
            n_ports: The model's number of ports.
        """
        scalars = [per_direction[direction] for per_direction in self.scalars]
        dC, de, dr, dg, dz, dd = _surface_derivatives(
            self.columns,
            self.tables,
            scalars,
            scale=self.scale,
            n=n,
            row=row,
            n_ports=n_ports,
        )
        return OrderDerivative(dK, self.d_u[direction], dC, de, dr, dg, dz, dd)


def order_term(
    columns: FloquetColumns,
    ports: Any,
    adjoint: np.ndarray,
    x: np.ndarray,
    ct: Mapping[str, np.ndarray],
    *,
    n: int,
    omega: float,
    derivative: OrderDerivative,
) -> complex:
    r"""One frequency's term of a Floquet derivative: the contraction.

    With :math:`L=-\Lambda` the negated adjoint columns (the pair's left
    factor), :math:`X` the solution and :math:`W` the cotangent of :math:`S`,
    the (complex) value, whose real part is the derivative, is

    .. math::

        \sum_q L_q^\mathsf{T}\big[\partial K\,x_q + \partial U\,C\,U^\mathsf{H}x_q
        + U\,\partial C\,U^\mathsf{H}x_q + U\,C\,\partial U^\mathsf{H}x_q\big]
        + \sum_q\Lambda_q^\mathsf{T}\,\partial b_q
        + \sum_{pq}W_{pq}\big[d_pd_q(\partial r_p\,U_{c_p}^\mathsf{H}x_q
        + r_p\,\partial U_{c_p}^\mathsf{H}x_q)
        + (\partial d_p\,d_q + d_p\,\partial d_q)(w_{pq}-\delta_{pq}D_q)
        - \delta_{pq}\,d_pd_q\,\partial D_q\big]
        + \sum_p \mathrm{ct}_{z,p}\,\partial Z_p,

    with :math:`\partial b_q=\partial e_q\,U_{c_q}+e_q\,\partial U_{c_q}`.
    The rows :math:`p` run over every port: a lumped port's row (or a wave
    port's) has :math:`\partial d_p=0` and no reading term here, but its
    entry in a Floquet column still moves with :math:`\partial d_q`. The
    port waves of the source columns read :math:`d_p w_{pq}` and take the
    same explicit terms with :math:`d_q=1`. No solve is needed: the adjoint is
    the backward's own.

    Args:
        columns: The Floquet columns.
        ports: The port network (`gfem._engine.port_network.PortNetwork`).
        adjoint: ``(ndof, n_x)`` the adjoint columns :math:`\Lambda`, on the
            solve space.
        x: ``(ndof, n_x)`` the solution: the excited ports' columns, then the
            sources'.
        ct: The cotangents by output name; ``"s"``, ``"port_waves"`` and
            ``"z_ref"`` are read, with the frequency on the leading axis.
        n: The frequency's index.
        omega: The angular frequency.
        derivative: The frequency's derivatives along one direction.

    Returns:
        The complex value; its real part is the derivative.
    """
    left = -np.asarray(adjoint)
    x = np.asarray(x)
    u, du = columns.vectors, derivative.dU
    shift = columns.shift(omega)
    ux = u.conj().T @ x  # (n_cols, n_x)
    lu = left.T @ u  # (n_x, n_cols)
    if du is None:  # the direction leaves the projections alone
        dux, ldu = np.zeros_like(ux), np.zeros_like(lu)
    else:
        dux, ldu = du.conj().T @ x, left.T @ du
    total = complex(derivative.dK)
    total += np.sum(ldu * (shift[:, None] * ux).T)
    total += np.sum(lu * (derivative.dC[:, None] * ux + shift[:, None] * dux).T)
    width = len(ports.columns)
    for q in range(min(width, x.shape[1])):  # Lambda^T db = -L^T db
        i = ports.columns[q]
        if i not in columns.column:
            continue
        col = columns.column[i]
        e = columns.ports[i].excitation(omega)
        total -= derivative.de[i] * lu[q, col] + e * ldu[q, col]
    d = ports.deembedding[n]
    dd = ports.offsets * derivative.dgamma * d  # d_p = exp(gamma_p offset_p)
    cols_q = list(ports.columns)
    ct_s, ct_w = ct.get("s"), ct.get("port_waves")
    ct_z = ct.get("z_ref")
    # the direct term of each excited column (1 over a half-space), subtracted
    # from the port's own entry of that column
    direct = np.broadcast_to(
        1.0 if ports.direct is None else np.asarray(ports.direct)[n], (width,)
    )
    for i, port in columns.ports.items():
        col = columns.column[i]
        r, dr = port.functional(omega), derivative.dr[i]
        reading = dr * ux[col] + r * dux[col]  # d(U^H x r) per column
        w = r * ux[col]
        if ct_s is not None and width:
            w_s = np.asarray(ct_s)[n][i]
            delta = np.array([1.0 if j == i else 0.0 for j in cols_q])
            base = w[:width] - delta * direct
            d_q, dd_q = d[cols_q], dd[cols_q]
            total += np.sum(
                w_s
                * (d[i] * d_q * reading[:width] + (dd[i] * d_q + d[i] * dd_q) * base)
            )
            if i in cols_q:  # the direct term of the port's own column
                total -= w_s[cols_q.index(i)] * d[i] * d[i] * derivative.ddirect[i]
        # source columns beside Floquet ports come from a polarization source,
        # which refuses a Bloch wave vector but not a half-space medium input
        if ct_w is not None and x.shape[1] > width:
            w_w = np.asarray(ct_w)[n][i]
            total += np.sum(w_w * (d[i] * reading[width:] + dd[i] * w[width:]))
        if ct_z is not None and derivative.dz[i] != 0:
            total += np.asarray(ct_z)[n][i] * derivative.dz[i]
    others = [i for i in range(len(d)) if i not in columns.ports]
    if ct_s is not None and width and others and np.any(dd[cols_q]):
        # the other ports' rows of a Floquet column: d_p is a constant there
        waves = ports.outgoing(omega, x[:, :width])  # (n_ports, width)
        for i in others:
            w_s = np.asarray(ct_s)[n][i]
            delta = np.array([1.0 if j == i else 0.0 for j in cols_q])
            total += np.sum(w_s * d[i] * dd[cols_q] * (waves[i] - delta * direct))
    return total
