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

A port reads :math:`S_{pq}=d_pd_q(w_{pq}-\delta_{pq})` with
:math:`w_{pq}=r_p\,U_{c_p}^\mathsf{H}x_q`, and is fed by
:math:`b_q=e_q\,U_{c_q}`, with :math:`e_q=2\lambda_q\sqrt{2Z_q/A}`,
:math:`r_p=\sqrt{A/(2Z_p)}/A` and :math:`d_p=e^{\gamma_p\ell_p}`.

What moves along :math:`u` is the contents of `OrderDerivative`: the
derivatives of :math:`\gamma_o`, :math:`\lambda_o` and :math:`Z_o`
(`order_derivatives`), of the projections :math:`v`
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
import math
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
from gfem._floquet import ETA0, POLARIZATIONS, ZERO_KAPPA_RTOL, SurfaceOrders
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
            The four per-port arrays are 0 at a port that is not a Floquet
            port, and at a Floquet port whose order does not propagate.
    """

    dK: complex  # noqa: N815
    dU: np.ndarray | None  # noqa: N815
    dC: np.ndarray  # noqa: N815
    de: np.ndarray
    dr: np.ndarray
    dgamma: np.ndarray
    dz: np.ndarray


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


def order_derivatives(
    surface_orders: SurfaceOrders, directions: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""The order derivatives along ``directions``.

    The derivatives of :math:`\gamma_o`, :math:`\lambda_o` and :math:`Z_o`.

    With :math:`\kappa_{o,t}` the in-plane part of the order's wave vector,
    along a unit direction :math:`u` (the wave vector in rad/m)

    .. math::

        \partial\gamma_o = \frac{\kappa_{o,t}\cdot u}{\gamma_o},\quad
        \partial\lambda^\mathrm{TE} = \frac{\partial\gamma_o}{\mu_r},\quad
        \partial\lambda^\mathrm{TM} = \frac{k^2\,\partial\gamma_o}{\gamma_o^2\,\mu_r},

    .. math::

        \partial Z^\mathrm{TE} = -i\,\eta\,k\,\frac{\partial\gamma_o}{\gamma_o^2},\quad
        \partial Z^\mathrm{TM} = -\frac{i\,\eta}{k}\,\partial\gamma_o,

    with :math:`\eta=\eta_0\sqrt{\mu_r/\varepsilon_r}` and :math:`k` the
    medium's wavenumber. :math:`\partial\gamma_o` is exactly 0 at
    :math:`\gamma_o=0` of an order that is not modelled, and :math:`\partial Z`
    is 0 where the order does not propagate (its impedance is a constant NaN).

    Args:
        surface_orders: The surface's order table (all its frequency rows).
        directions: Unit vectors in the lattice plane, ``(3,)`` each.

    Returns:
        ``(dgamma, dlam, dz)``: ``(n_dir, n_f, n_o)``, ``(n_dir, n_f, n_o,
        2)`` (per polarization, 1/m: not scaled to file units) and
        ``(n_dir, n_f, n_o, 2)`` (ohm).

    Raises:
        NonDifferentiableError: A modelled order has :math:`\gamma_o=0`
            exactly at a frequency: the derivative is infinite there, and the
            forward carries the order as a constraint row.
    """
    rows, face = surface_orders.rows, surface_orders.face
    frame = face.frame
    kappa = rows.wave_vector
    in_plane = (kappa @ frame[0])[..., None] * frame[0] + (kappa @ frame[1])[
        ..., None
    ] * frame[1]
    gamma = np.asarray(rows.gamma)
    grazing = gamma == 0
    modelled = surface_orders.modelled[None, :]
    # an unmodelled order may be grazing or infinite: the solve does not hold it
    bad = (grazing | surface_orders.infinite.any(-1)) & modelled
    if bad.any():
        f, o = np.argwhere(bad)[0]
        raise NonDifferentiableError(
            f"the Bloch wave vector (problem.wave_vector) cannot be "
            f"differentiated here: the diffraction order {rows.orders[o]} of "
            f"surface {face.surface!r} is exactly grazing (gamma = 0) at "
            f"{rows.frequency[f]:g} Hz, where its derivative is infinite and "
            "the solve holds it as a constraint; move the wave vector or the "
            "frequency off the anomaly, or wrap problem.wave_vector in "
            "jax.lax.stop_gradient"
        )
    safe = np.where(grazing, 1.0, gamma)
    k = rows.wavenumber[:, None]
    eta = ETA0 * math.sqrt(face.mu_r / face.eps_r)
    propagating = rows.propagating
    dgamma, dlam, dz = [], [], []
    for u in directions:
        along = in_plane @ np.asarray(u, float)
        dg = np.where(grazing, 0.0, along / safe)
        dgamma.append(dg)
        te = dg / face.mu_r
        tm = np.where(grazing, 0.0, k**2 * dg / (safe**2 * face.mu_r))
        dlam.append(np.stack([te, tm], axis=-1))
        z_te = np.where(propagating, -1j * eta * k * dg / safe**2, 0.0)
        z_tm = np.where(propagating, -1j * eta / k * dg, 0.0)
        dz.append(np.stack([z_te, z_tm], axis=-1))
    return np.stack(dgamma), np.stack(dlam), np.stack(dz)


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
    scalars: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    scale: float,
    n: int,
    row: int,
    omega: float,
    n_ports: int,
    shift: Sequence[complex] | None = None,
) -> tuple[np.ndarray, ...]:
    r"""``(dC, de, dr, dgamma, dz)`` of one frequency along one direction.

    The eigenvalue :math:`\lambda` of the forward is multiplied by the mesh's
    ``scale`` (per file unit) and the face area is in file units squared, so
    :math:`\partial C=\mathrm{scale}\,\partial\lambda/A`, plus ``shift`` (per
    surface) on its modelled columns where the direction moves the Robin
    weight.

    Args:
        columns: The Floquet columns.
        tables: The surfaces' order tables, in the order of ``columns``.
        scalars: Per surface, ``(dgamma, dlam, dz)`` along the direction:
            ``(n_f, n_o)``, ``(n_f, n_o, 2)`` and ``(n_f, n_o, 2)``.
        scale: The mesh file unit, m.
        n: The frequency's index in the problem's grid (the ports' arrays).
        row: The frequency's row of the order tables.
        omega: The angular frequency.
        n_ports: The model's number of ports.
        shift: Per surface, :math:`\partial C` added to its modelled
            columns (0 by default).
    """
    dC = np.zeros(columns.vectors.shape[1], complex)
    de, dr, dg, dz = (np.zeros(n_ports, complex) for _ in range(4))
    for k, (c, off, so, (dgamma, dlam, dzs)) in enumerate(
        zip(columns.surfaces, columns.offsets, tables, scalars, strict=True)
    ):
        area = so.face.area / scale**2
        extra = 0.0 if shift is None else shift[k]
        for o in np.flatnonzero(so.modelled):
            for p in range(len(POLARIZATIONS)):
                dC[off + 2 * o + p] = scale * dlam[row, o, p] / area + extra
        for port in c.ports:
            o, p = divmod(port.column, 2)
            if not port.propagating[n]:
                continue  # r = 0, d = 1: the row reads exactly 0
            lam, z, a = port.lam[n], port.impedance[n], port.area
            d_lam = scale * dlam[row, o, p]
            d_z = dzs[row, o, p]
            s = math.sqrt(2 * z / a)
            de[port.index] = 2 * d_lam * s + 2 * lam * d_z / (a * s)
            dr[port.index] = -port.functional(omega) * d_z / (2 * z)
            dg[port.index] = dgamma[row, o]
            dz[port.index] = d_z
    return dC, de, dr, dg, dz


@dataclasses.dataclass(eq=False)
class MediumDerivatives:
    r"""The derivatives of one surface's order scalars along its medium.

    Along :math:`p\in\{\varepsilon_r,\mu_r\}` of the half-space behind the
    surface (`medium_derivatives`).

    Attributes:
        coupling: The surface's coupling.
        orders: The surface's order table.
        dgamma: ``(n_f, n_o)`` :math:`\partial\gamma_o`, 1/m.
        dlam: ``(n_f, n_o, 2)`` :math:`\partial\lambda_o` per polarization,
            1/m (not scaled to file units).
        dz: ``(n_f, n_o, 2)`` :math:`\partial Z_o`, ohm; 0 where the order does
            not propagate.
        dw: :math:`\partial w` of the Robin weight :math:`w=\sqrt{\varepsilon_r/
            \mu_r}`.
        w: :math:`w`.
    """

    coupling: FloquetSurfaceCoupling
    orders: SurfaceOrders
    dgamma: np.ndarray
    dlam: np.ndarray
    dz: np.ndarray
    dw: float
    w: float


def medium_derivatives(
    surface_orders: SurfaceOrders, coupling: FloquetSurfaceCoupling, prop: str
) -> MediumDerivatives:
    r"""The order scalars' derivatives with respect to the medium behind a surface.

    With :math:`\delta=\partial/\partial p`, :math:`p` one of
    :math:`\varepsilon_r,\mu_r` (:math:`\delta\varepsilon=1,\delta\mu=0` or the
    reverse), :math:`k=k_0\sqrt{\varepsilon\mu}` and :math:`k_0` the vacuum
    wavenumber, the orders' in-plane wave vectors, polarization references and
    projections do not move, so

    .. math::

        \delta k=\frac{k}{2}\Big(\frac{\delta\varepsilon}{\varepsilon}
        +\frac{\delta\mu}{\mu}\Big),\quad
        \delta\gamma_o=-\frac{k\,\delta k}{\gamma_o},\quad
        \delta w=\frac{w}{2}\Big(\frac{\delta\varepsilon}{\varepsilon}
        -\frac{\delta\mu}{\mu}\Big),

    .. math::

        \delta\lambda^\mathrm{TE}=\frac{\delta\gamma_o}{\mu}
        -\frac{\gamma_o\,\delta\mu}{\mu^2},\quad
        \delta\lambda^\mathrm{TM}=-k_0^2\Big(\frac{\delta\varepsilon}{\gamma_o}
        -\frac{\varepsilon\,\delta\gamma_o}{\gamma_o^2}\Big),

    .. math::

        \delta Z^\mathrm{TE}=i\eta_0k_0\Big(\frac{\delta\mu}{\gamma_o}
        -\frac{\mu\,\delta\gamma_o}{\gamma_o^2}\Big),\quad
        \delta Z^\mathrm{TM}=-\frac{i\eta_0}{k_0}\Big(\frac{\delta\gamma_o}{\varepsilon}
        -\frac{\gamma_o\,\delta\varepsilon}{\varepsilon^2}\Big),

    with :math:`\lambda^\mathrm{TM}=-k^2/(\gamma_o\mu)=-k_0^2\varepsilon/\gamma_o`
    (it reads :math:`\varepsilon` directly, not only through :math:`k`) and
    :math:`\delta Z` 0 where the order does not propagate (its impedance is a
    constant NaN there). An order that is not modelled and exactly grazing has
    all of them 0: it enters no term.

    Args:
        surface_orders: The surface's order table (all its frequency rows).
        coupling: The surface's coupling (its ports and columns).
        prop: ``"eps_r"`` or ``"mu_r"``.

    Raises:
        NonDifferentiableError: A modelled order has :math:`\gamma_o=0` exactly
            at a frequency: the derivative is infinite there, and the forward
            carries the order as a constraint row.
    """
    rows, face = surface_orders.rows, surface_orders.face
    eps, mu = face.eps_r, face.mu_r
    d_eps, d_mu = (1.0, 0.0) if prop == "eps_r" else (0.0, 1.0)
    gamma = np.asarray(rows.gamma)
    grazing = gamma == 0
    modelled = surface_orders.modelled[None, :]
    if (grazing & modelled).any():
        f, o = np.argwhere(grazing & modelled)[0]
        raise NonDifferentiableError(
            f"the medium behind Floquet surface {face.surface!r} (its {prop}) "
            f"cannot be differentiated here: the diffraction order "
            f"{rows.orders[o]} is exactly grazing (gamma = 0) at "
            f"{rows.frequency[f]:g} Hz, where its derivative is infinite and the "
            "solve holds it as a constraint; move the medium or the frequency "
            f"off the anomaly, or wrap the region's {prop} in jax.lax.stop_gradient"
        )
    safe = np.where(grazing, 1.0, gamma)
    k = rows.wavenumber[:, None]
    k0 = k / math.sqrt(eps * mu)
    d_k = 0.5 * k * (d_eps / eps + d_mu / mu)
    d_gamma = np.where(grazing, 0.0, -k * d_k / safe)
    lam_te = d_gamma / mu - np.where(grazing, 0.0, gamma) * d_mu / mu**2
    lam_tm = np.where(grazing, 0.0, -(k0**2) * (d_eps / safe - eps * d_gamma / safe**2))
    propagating = rows.propagating
    z_te = 1j * ETA0 * k0 * (d_mu / safe - mu * d_gamma / safe**2)
    z_tm = -1j * ETA0 / k0 * (d_gamma / eps - gamma * d_eps / eps**2)
    dz = np.stack(
        [np.where(propagating, z_te, 0.0), np.where(propagating, z_tm, 0.0)], axis=-1
    )
    w = math.sqrt(eps / mu)
    return MediumDerivatives(
        coupling,
        surface_orders,
        d_gamma,
        np.stack([lam_te, lam_tm], axis=-1),
        dz,
        0.5 * w * (d_eps / eps - d_mu / mu),
        w,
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
        n_f, n_o = so.rows.gamma.shape
        if c.surface in terms:
            t = terms[c.surface]
            scalars.append((t.dgamma, t.dlam, t.dz))
            area = so.face.area / scale**2
            shift.append(-1j * k0_file * t.dw / area)
        else:
            scalars.append(
                (np.zeros((n_f, n_o)), np.zeros((n_f, n_o, 2)), np.zeros((n_f, n_o, 2)))
            )
            shift.append(0.0)
    dC, de, dr, dg, dz = _surface_derivatives(
        columns,
        ordered,
        scalars,
        scale=scale,
        n=n,
        row=row,
        omega=omega,
        n_ports=n_ports,
        shift=shift,
    )
    return OrderDerivative(dK, None, dC, de, dr, dg, dz)


@dataclasses.dataclass(eq=False)
class FloquetDirections:
    r"""The Floquet surfaces' state along the in-plane directions of one backward.

    :math:`v`, :math:`\partial v` and :math:`\partial P` do not depend on the
    frequency of a uniform sweep (one wave vector per solve), so they are
    built once, with the per-order scalars of the table.

    Attributes:
        columns: The Floquet columns.
        d_u: Per direction, ``(ndof, n_cols)`` :math:`\partial U`.
        scalars: Per surface, `order_derivatives` of the table.
        tables: The surfaces' order tables.
        scale: The mesh file unit, m.
    """

    columns: FloquetColumns
    d_u: list[np.ndarray]
    scalars: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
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
        omega: float,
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
            omega: The angular frequency.
            direction: The direction's index.
            dK: The operator's volume term (`OrderDerivative.dK`).
            n_ports: The model's number of ports.
        """
        scalars = [
            (dgamma[direction], dlam[direction], dzs[direction])
            for dgamma, dlam, dzs in self.scalars
        ]
        dC, de, dr, dg, dz = _surface_derivatives(
            self.columns,
            self.tables,
            scalars,
            scale=self.scale,
            n=n,
            row=row,
            omega=omega,
            n_ports=n_ports,
        )
        return OrderDerivative(dK, self.d_u[direction], dC, de, dr, dg, dz)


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
        + (\partial d_p\,d_q + d_p\,\partial d_q)(w_{pq}-\delta_{pq})\big]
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
    for i, port in columns.ports.items():
        col = columns.column[i]
        r, dr = port.functional(omega), derivative.dr[i]
        reading = dr * ux[col] + r * dux[col]  # d(U^H x r) per column
        w = r * ux[col]
        if ct_s is not None and width:
            w_s = np.asarray(ct_s)[n][i]
            delta = np.array([1.0 if j == i else 0.0 for j in cols_q])
            base = w[:width] - delta
            d_q, dd_q = d[cols_q], dd[cols_q]
            total += np.sum(
                w_s
                * (d[i] * d_q * reading[:width] + (dd[i] * d_q + d[i] * dd_q) * base)
            )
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
            total += np.sum(w_s * d[i] * dd[cols_q] * (waves[i] - delta))
    return total
