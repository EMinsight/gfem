r"""Point dipoles and line and surface currents as load columns of the driven solve.

A dipole's load is the transpose of the point probe (`gfem._engine.probe`)
at its position: with :math:`\varphi_j` the H(curl) basis in SI units and
the driven equations scaled by :math:`\mu_0 L` (`gfem._engine.terms`,
:math:`L` the metres per file unit),

.. math::

    b_j = \mu_0 L\,\omega^2\, p\cdot\varphi_j(r_0) \quad\text{(electric)},
    \qquad
    b_j = -i\mu_0 L\,\omega\, m\cdot(\nabla\times\varphi_j)(r_0)
    \quad\text{(magnetic)},

a fixed vector times a scalar of :math:`\omega` (affine, as the adaptive
sweep needs). The emitted power is the pair of that load with the solution,
:math:`P = -\operatorname{Im}(b^H x) / (2\omega\mu_0 L)`: finite for the
discrete field though the exact one is singular at :math:`r_0`.

`locate` settles a point on a face, edge or vertex in one element
deterministically (in the support, then the largest index); the load sits
on that element's DOFs. Positions where the bulk power is undefined raise
(`check_positions`).

A line current :math:`J = I\hat t\,\delta_C` or a surface current
:math:`J = K\delta_S` loads :math:`b_j = -i\mu_0 L\omega\int J\cdot\varphi_j`
(the magnetic dipole's coefficient, the vector :math:`\int J\cdot\varphi_j`
fixed): a weighted sum of point evaluations of :math:`\varphi_j`, each point
carrying the share :math:`\hat w_q` of the line's or patch's moment
(:math:`I(r_1-r_0)`, :math:`AK`). The points are the Gauss points of the
pieces of the source cut by the elements (`current_points`): a line is cut
at every crossing of every element, a patch clipped by every element's four
half-planes, and each piece carries a rule exact for the order-:math:`p`
basis (degree :math:`p+1`, the degree the node gradients integrate).
:math:`\hat t\cdot\varphi` and :math:`K\cdot\varphi` are continuous across
the faces a tangent source lies on, so a piece on a face is counted once,
whichever element holds it; a patch in a face plane takes the element on
the :math:`+\hat n` side.

Node gradients of a current (:math:`\delta\lambda = -\mathcal L_W\lambda`, the
Lie derivative along the P1 displacement :math:`W` of the nodes, per piece of
the clipped quadrature): the covariant transport of each point would miss the
jumps of the normal component where element faces cross the source, so the
load is differentiated in Stokes form from point values and curls only,

.. math::

    -cI\Big([W\cdot\lambda]_{r_0}^{r_1}
    + \int_C \hat t\cdot\big((\nabla\times\lambda)\times W\big)\Big),
    \qquad
    -c\Big(\oint (K\cdot\hat\nu)\,(W\cdot\lambda)
    + \int_S K\cdot\big((\nabla\times\lambda)\times W\big)\Big),

with :math:`c` the load's coefficient. The curl terms are the interior
points of the quadrature; the endpoint and rim terms are points of
`current_rim` (the ends of a line, the four edges of a patch, each cut by the
elements). A point on a face, edge or vertex is evaluated in every element of
the solve holding it, each with the weight one over their number: the load
is not smooth in the nodes when the source lies in a face plane or along an
edge, where moving the nodes leaves it in one element or another, and the
central derivative is the mean of the one-sided ones, which this average is
exactly for a point interior to a face and a heuristic on an edge or a
vertex. A sheet whose own edges lie on edges of the mesh has no such
derivative.

Gradients: with :math:`\lambda = A^{-T} g` the adjoint of an output whose
cotangent on :math:`x` is :math:`g`, the node coordinates move the
electric load through its point evaluation. For a field :math:`l_h` of
fixed coefficients, the value at the fixed point :math:`r_0` moves under a
P1 node displacement :math:`W` by :math:`\delta l_h(r_0) = -[(\nabla
W)^\mathsf{T} l_h + (\nabla l_h)\,W](r_0)` (covariant transport through the
element's affine map), so :math:`\lambda^\mathsf{T}\delta b = \mu_0
L\omega^2\, p\cdot\delta\lambda_h(r_0)`: twelve numbers on the owning
element's vertices (`transport`).

The magnetic load reads the curl :math:`c = \nabla\times l_h`, a 2-form: the
affine map :math:`F_t = x + tW` carries it by the contravariant Piola
transport, :math:`c_t(F_t(x)) = \nabla F_t\,c(x)/\det\nabla F_t`, so at the fixed
point
:math:`\delta c(r_0) = (\nabla W)c - (\operatorname{div}W)\,c - (\nabla c)W`
(`transport` with ``curl``), with :math:`\nabla c` from `Probe.curl_jet`.
Then :math:`\lambda^\mathsf{T}\delta b = -i\mu_0 L\omega\,
m\cdot\delta c_\lambda(r_0)`, and the node term has the same structure as
the electric one.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any, cast

import ngsolve as ngs
import numpy as np
import scipy.constants as const
import scipy.sparse

from gfem import _mpi
from gfem._boundaries import (
    PEC,
    PMC,
    Absorbing,
    Conductor,
    FloquetPort,
    Impedance,
    LumpedPort,
    Periodic,
    WavePort,
    surfaces_of,
)
from gfem._engine.probe import (
    ON_FACE,
    Layout,
    Located,
    _barycentric,
    in_support,
    locate,
    probe,
)
from gfem._linalg.base import free_mask
from gfem._linalg.layout import ONE_PROCESS, DofLayout
from gfem._sources import (
    CURRENTS,
    ElectricDipole,
    LineCurrent,
    MagneticDipole,
    SurfaceCurrent,
    check_current_values,
    load_moment,
)
from gfem.mesh import Mesh

__all__ = [
    "PointLoads",
    "check_positions",
    "current_points",
    "point_loads",
    "source_positions",
]

#: The four faces of a tetrahedron, by the vertex each one leaves out.
_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
#: Relative imaginary part under which a law's value counts as real.
_REAL = 1e-12

_Dipole = ElectricDipole | MagneticDipole
_Current = LineCurrent | SurfaceCurrent


@dataclasses.dataclass(frozen=True, eq=False)
class PointLoads:
    r"""The dipoles' and currents' load columns on one operator's space.

    A column is a weighted sum of point evaluations: one point for a dipole,
    the quadrature points of the pieces of a line or a patch for a current.

    Attributes:
        names: The sources' names, in column order.
        moments: ``(n, 3)`` complex, :math:`p` (C m), :math:`m` (A m²),
            :math:`I(r_1 - r_0)` (A m) or :math:`K` (A/m) of each column
            (`gfem._sources.load_moment`): what decides whether the column
            is real up to one phase.
        magnetic: ``(n,)``, whether each column is a magnetic dipole (its
            load reads the curl).
        current: ``(n,)``, whether each column is a line or surface current.
        vectors: ``(N, n)`` complex ``scipy.sparse`` CSC matrix (a column holds
            the DOFs of the elements of its points), the fixed parts: column
            k's load at ω is ``coefficients(ω)[k] * vectors[:, k]``, zero on
            fixed DOFs.
        located: Every column's points, element and barycentric coordinates,
            column by column.
        first_point: ``(n,)`` the index in ``located`` of each column's first
            point (a dipole's only one).
        scale: The metres per file unit.
        share: ``(n_points,)`` each point's share of its source's moment
            (1 for a dipole).
        rim: The points of the boundary terms of the currents' node gradients
            (`current_rim`), over all columns (none for a dipole).
        rim_weight: ``(n_rim,)`` complex, the rim points' weights.
        rim_owner: ``(n_rim,)`` the column of each rim point.
        param: ``(n_points,)`` each point's position :math:`s\in[0, 1]` along its
            line (0 for a dipole or a patch).
        rim_param: ``(n_rim,)`` the same for the rim points (a line's ends).
        line: ``(n,)``, whether each column is a line current.
        unit: ``(n, 3)`` real, the moment per unit amplitude of each current:
            :math:`r_1 - r_0` (a line), :math:`A` repeated (a patch).
        layout: The DOF layout of the loads (``DISTRIBUTED`` columns).
        images: The meshed part's images in the full device, ``2**n`` for ``n``
            symmetry planes: the emitted power is the full device's, the
            source and its images together.
    """

    names: tuple[str, ...]
    moments: np.ndarray
    magnetic: np.ndarray
    current: np.ndarray
    vectors: scipy.sparse.csc_matrix
    located: Located
    first_point: np.ndarray
    scale: float
    share: np.ndarray
    rim: Located
    rim_weight: np.ndarray
    rim_owner: np.ndarray
    param: np.ndarray
    rim_param: np.ndarray
    line: np.ndarray
    unit: np.ndarray
    layout: DofLayout = ONE_PROCESS
    images: int = 1

    def _column_points(self, k: int) -> slice:
        """The slice of `located` holding column ``k``'s points."""
        last = k + 1 == len(self.names)
        end = len(self.located.tetrahedra) if last else int(self.first_point[k + 1])
        return slice(int(self.first_point[k]), end)

    def _stokes_points(
        self,
        mesh: Mesh,
        layout: Layout,
        k: int,
        *,
        fields: np.ndarray,
        conjugate: Sequence[bool],
        comm: Any = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r"""The Stokes-form vectors of current column ``k`` at its evaluation points.

        ``fields`` ``(m, N)`` are ``m`` coefficient vectors and ``conjugate``
        whether each is paired with the conjugate load (the emitted power's
        own term). Every point of the quadrature and of the rim is expanded to
        the elements of the solve holding it (`_expand_holders`). Returns
        ``(tets, bary, held, lam, s)``: the elements and barycentric
        coordinates of the ``n`` evaluation points, the fraction of each this
        rank counts (zero on the ranks that do not hold its element), ``lam``
        ``(m, n, 3)`` complex, the rim points' :math:`f_q\lambda(r_q)` and the
        quadrature points' :math:`\hat w_q M\times(\nabla\times\lambda)(r_q)`,
        and ``s`` the position along the line of the point each came from.
        """
        span = self._column_points(k)
        rim = np.flatnonzero(self.rim_owner == k)
        n = span.stop - span.start
        tets, bary, origin, frac = _expand_holders(
            mesh,
            layout,
            np.concatenate([self.located.tetrahedra[span], self.rim.tetrahedra[rim]]),
            np.concatenate([self.located.barycentric[span], self.rim.barycentric[rim]]),
        )
        probed = probe(mesh, layout, Located(tets, bary), comm)
        held = np.zeros(len(tets))
        held[probed._own] = frac[probed._own]  # noqa: SLF001
        curls = probed.values(fields, curl=True)
        values = probed.values(fields)
        interior = origin < n
        lam = np.zeros((len(fields), len(tets), 3), complex)
        share = self.share[span][np.minimum(origin, n - 1)]
        for a in range(len(fields)):
            flip = np.conj if conjugate[a] else np.asarray
            m = flip(self.moments[k])
            f = flip(self.rim_weight[rim])
            stokes = share[:, None] * np.cross(m[None, :], curls[a])
            edge = f[np.maximum(origin - n, 0)][:, None] * values[a]
            lam[a] = np.where(interior[:, None], stokes, edge)
        along = np.concatenate([self.param[span], self.rim_param[rim]])[origin]
        return tets, bary, held, lam, along

    def _current_terms(
        self,
        mesh: Mesh,
        layout: Layout,
        k: int,
        *,
        fields: np.ndarray,
        weights: np.ndarray,
        conjugate: Sequence[bool],
        comm: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""The Stokes-form node terms of current column ``k``'s load.

        ``fields`` ``(m, N)`` are ``m`` coefficient vectors, ``weights`` ``(m,)``
        the scalar in front of each (the load's coefficient) and ``conjugate``
        whether the field is paired with the conjugate load (the emitted
        power's own term). Returns ``(vertices, moved)``: the ``(n, 4)``
        vertices of the elements holding the column's points and rim points,
        and ``(m, n, 4, 3)`` complex, the derivative by a unit displacement of
        each vertex along each axis (per metre) of

        .. math::

            -w\Big(\sum_q f_q\, W\cdot\lambda(r_q)
            + \sum_q \hat w_q\, M\cdot\big((\nabla\times\lambda)\times W\big)(r_q)
            \Big),

        :math:`\lambda` the field, :math:`W` the P1 field of the displacement
        (the barycentric coordinate of the displaced vertex) and :math:`M` the
        column's moment, over its quadrature points, :math:`f_q` the rim
        weights (`current_rim`). Under ranks a point counts on the rank
        that holds it.
        """
        tets, bary, held, lam, _ = self._stokes_points(
            mesh, layout, k, fields=fields, conjugate=conjugate, comm=comm
        )
        out = -weights[:, None, None, None] * (
            bary[None, :, :, None] * (held[:, None] * lam)[:, :, None, :]
        )
        return np.asarray(mesh.tetrahedra)[tets], out

    def _current_parameters(
        self,
        mesh: Mesh,
        layout: Layout,
        k: int,
        *,
        adjoint: np.ndarray,
        solution: np.ndarray | None,
        coefficient: complex,
        comm: Any = None,
    ) -> dict[str, np.ndarray]:
        r"""The derivatives of current column ``k``'s load by its own parameters.

        ``adjoint`` and ``solution`` ``(N,)`` are the column's adjoint
        :math:`\lambda` and field :math:`x` (``None``: no emitted power's own
        term) and ``coefficient`` the load's :math:`c`. Each value is
        ``(m, d)`` complex, row 0 the pairing :math:`g = \lambda^\mathsf T
        \partial_p b` and, with a solution, row 1 :math:`h = \partial_p
        b^{H} x`, for ``d`` components of the parameter:

        - ``amplitude``: per unit of amplitude the load is :math:`c\,u\cdot
          \sum_q\hat w_q\varphi(r_q)`, :math:`u` the moment per unit
          amplitude (`unit`): one component for a line (summed over the
          axes), the three of the density for a patch;
        - ``start``, ``end`` (a line) and ``corner`` (a patch): with the
          curve moved by :math:`\delta r` the load moves by :math:`c\big(
          \sum_q f_q\,\delta r\cdot\lambda(r_q) + \sum_q\hat w_q\,
          \delta r\cdot (M\times(\nabla\times\lambda))(r_q)\big)`, the
          node terms of `_current_terms` with the sign reversed and
          :math:`\delta r` the displacement of the point: constant over a
          patch, :math:`(1-s)\delta r_0 + s\,\delta r_1` along a line,
          :math:`s` the position along it. The values are the gradients per
          axis (per metre).

        Under ranks a point counts on the rank that holds it.
        """
        pair = solution is not None
        fields = np.stack([adjoint, solution] if pair else [adjoint])
        conjugate = [False, True][: len(fields)]
        w = np.array([coefficient, np.conj(coefficient)])[: len(fields)]
        _, _, held, lam, along = self._stokes_points(
            mesh, layout, k, fields=fields, conjugate=conjugate, comm=comm
        )
        # the amplitude's derivative reads the forward's own points
        span = self._column_points(k)
        located = Located(self.located.tetrahedra[span], self.located.barycentric[span])
        probed = probe(mesh, layout, located, comm)
        own = np.zeros(span.stop - span.start)
        own[probed._own] = 1.0  # noqa: SLF001
        mean = np.einsum("n,n,ant->at", own, self.share[span], probed.values(fields))
        amplitude = w[:, None] * mean * self.unit[k][None, :]
        out: dict[str, np.ndarray] = {}
        if self.line[k]:
            out["amplitude"] = amplitude.sum(axis=1, keepdims=True)
            for name, weight in (
                ("start", held * (1.0 - along)),
                ("end", held * along),
            ):
                out[name] = w[:, None] * np.einsum("n,ant->at", weight, lam)
        else:
            out["amplitude"] = amplitude
            out["corner"] = w[:, None] * np.einsum("n,ant->at", held, lam)
        return out

    def current_leaves(
        self,
        mesh: Mesh,
        layout: Layout,
        omega: float,
        *,
        adjoint: np.ndarray,
        solution: np.ndarray | None,
        power: np.ndarray | None,
        comm: Any = None,
    ) -> dict[int, dict[str, np.ndarray]]:
        r"""The cotangents of the currents' parameters at :math:`\omega`, by column.

        ``adjoint`` and ``solution`` are ``(N, n)`` (``solution`` and ``power``
        ``None`` for port waves read by reciprocity: no emitted power). For a
        real leaf the cotangent is :math:`\operatorname{Re} g` plus the
        emitted power's own term :math:`-\operatorname{Im} h\cdot s` times
        its cotangent, :math:`s` the `power_scale`; the real part of a
        complex amplitude gets that of :math:`g`, its imaginary part that of
        :math:`i g` (:math:`-\operatorname{Im} g`, and :math:`+\operatorname{Re}
        h\cdot s`). Each value has the leaf's shape (a vector per position,
        ``()`` per line amplitude part, ``(3,)`` per density part).
        """
        coefficients = self.coefficients(omega)
        scale = self.power_scale(omega)
        out: dict[int, dict[str, np.ndarray]] = {}
        for column in np.flatnonzero(self.current):
            k = int(column)
            found = self._current_parameters(
                mesh,
                layout,
                k,
                adjoint=adjoint[:, k],
                solution=None if solution is None else solution[:, k],
                coefficient=coefficients[k],
                comm=comm,
            )
            ct = 0.0 if power is None else float(power[k]) * scale
            leaves: dict[str, np.ndarray] = {}
            for name, value in found.items():
                g = value[0]
                h = value[1] if len(value) > 1 else np.zeros_like(g)
                if name == "amplitude":
                    re = np.real(g) - ct * np.imag(h)
                    im = -np.imag(g) + ct * np.real(h)
                    shape = () if self.line[k] else (3,)
                    prefix = "current" if self.line[k] else "density"
                    leaves[f"{prefix}_re"] = re.reshape(shape)
                    leaves[f"{prefix}_im"] = im.reshape(shape)
                else:
                    leaves[name] = np.real(g) - ct * np.imag(h)
            out[k] = leaves
        return out

    def coefficients(self, omega: float) -> np.ndarray:
        r"""``(n,)``: :math:`\mu_0 L\omega^2` (electric dipole), else the curl's.

        The rest (a magnetic dipole, a current) have :math:`-i\mu_0 L\omega`.
        """
        unit = const.mu_0 * self.scale
        return unit * np.where(self._affine, -1j * omega, omega**2)

    @property
    def _affine(self) -> np.ndarray:
        r"""Columns of coefficient :math:`-i\mu_0 L\omega`: not an electric dipole."""
        return np.asarray(self.magnetic) | np.asarray(self.current)

    def rhs(self, omega: float) -> np.ndarray:
        """The loads at ω, ``(N, n)`` dense."""
        return (self.vectors @ scipy.sparse.diags(self.coefficients(omega))).toarray()

    def d_coefficients(self, omega: float) -> np.ndarray:
        r"""``(n,)``: the slopes of `coefficients`.

        :math:`2\mu_0 L\omega` (electric dipole) and :math:`-i\mu_0 L` (the rest).
        """
        unit = const.mu_0 * self.scale
        return unit * np.where(self._affine, -1j, 2.0 * omega)

    def frequency_term(
        self,
        omega: float,
        *,
        adjoint: np.ndarray,
        solution: np.ndarray,
        power: np.ndarray | None,
    ) -> float:
        r"""The loads' own derivative by :math:`\omega` at fixed fields.

        :math:`\operatorname{Re}\sum_k \lambda_k^\mathsf{T} b_k'` with
        :math:`b_k' = c_k'(\omega)\, v_k` (`d_coefficients`, `vectors`),
        plus the emitted power's own dependence on :math:`\omega`: its load
        and its scale :math:`s = 1/(2\omega\mu_0 L)`, whose slope is
        :math:`-s/\omega`, give
        :math:`P_k' = -\operatorname{Im}(b_k'^\mathsf{H} x_k)\, s - P_k/\omega`,
        times its cotangent ``power[k]`` (``None``: no cotangent).
        ``adjoint`` and ``solution`` are ``(N, n)``, the dipoles' columns.
        """
        slopes = scipy.sparse.csc_matrix(
            self.vectors @ scipy.sparse.diags(self.d_coefficients(omega))
        )
        pair = self.layout.pair
        out = float(np.real(np.sum(np.diagonal(np.asarray(pair(slopes, adjoint))))))
        if power is not None:
            scale = self.power_scale(omega)
            emitted = self.emitted_power(omega, solution)
            moved = -np.imag(np.diagonal(np.asarray(pair(slopes.conj(), solution))))
            out += float(np.sum(np.asarray(power) * (moved * scale - emitted / omega)))
        return out

    def __call__(self, omega: float) -> np.ndarray:
        """`rhs`: the loads of a source kind as `SourceColumns` reads them."""
        return self.rhs(omega)

    def port_waves(self, omega: float, z: np.ndarray) -> np.ndarray:
        r"""``(n_ports, n)``: :math:`c_k\, b_k^\mathsf{T} z_i` by reciprocity.

        ``z`` ``(N, n_ports)`` holds each port's own solution :math:`z_i =
        A^{-1} g_i`; the dipole's load is :math:`c_k b_k`
        (`coefficients`, `vectors`), so the product is :math:`g_i^\mathsf{T}
        A^{-1} c_k b_k` for a complex symmetric :math:`A`: the port wave
        before de-embedding, without solving the dipole.
        """
        pairs = np.asarray(self.layout.pair(self.vectors, z))
        return (pairs * self.coefficients(omega)[:, None]).T

    def reduced_port_waves(
        self, omega: float, projected: np.ndarray, coordinates: np.ndarray
    ) -> np.ndarray:
        r"""``(n_ports, n)``: `port_waves` from the ports' reduced solutions.

        ``projected`` is :math:`B^\mathsf{T} V` (`vectors` on the real basis
        :math:`V`, dense, read once for all frequencies) and ``coordinates``
        ``(n_basis, n_ports)`` the ports' solutions on :math:`V`.
        """
        pairs = projected @ coordinates
        return (pairs * self.coefficients(omega)[:, None]).T

    def port_wave_loads(self, omega: float, weights: np.ndarray) -> np.ndarray:
        r"""``(N, r)``: :math:`\sum_k w_{jk}\, c_k b_k`, one column per row ``j``.

        ``weights`` is ``(r, n)``. The backward of port waves read by
        reciprocity loads port :math:`i`'s adjoint column with its cotangent
        row, de-embedded: one column per port, whatever the number of dipoles.
        """
        scaled = self.coefficients(omega)[:, None] * np.asarray(weights).T
        return np.asarray(self.vectors @ scaled)

    def port_wave_nodes(
        self,
        mesh: Mesh,
        layout: Layout,
        omega: float,
        *,
        solutions: np.ndarray,
        weights: np.ndarray,
        comm: Any = None,
    ) -> np.ndarray:
        r"""The node term of port waves read by reciprocity at ω, ``(n_nodes, 3)``.

        `nodes` with dipole :math:`k`'s adjoint :math:`\lambda_k = \sum_i
        w_{ik} z_i`, read at the dipoles' positions from the ports' own
        solutions ``solutions`` ``(N, n_ports)`` (one jet per port with a
        nonzero row of ``weights`` ``(n_ports, n)``, the cotangent
        de-embedded), and no power term: no dipole is solved.
        """
        out = np.zeros((len(mesh.nodes), 3))
        rows = np.flatnonzero(np.any(weights != 0, axis=1))
        if not rows.size:
            return out
        probed = probe(mesh, layout, self.located, comm)
        coefficients = self.coefficients(omega)
        n = len(self.names)
        for magnetic in (False, True):
            kind = np.flatnonzero((self.magnetic == magnetic) & ~self.current)
            if not kind.size:
                continue
            jet = probed.curl_jet if magnetic else probed.jet
            values = np.zeros((n, 3), complex)
            gradients = np.zeros((n, 3, 3), complex)
            for i in rows:
                value, gradient = jet(solutions[:, i])
                values += weights[i][:, None] * value[self.first_point]
                gradients += weights[i][:, None, None] * gradient[self.first_point]
            for k in kind:
                vertices, moved = transport(
                    mesh,
                    self.located,
                    int(self.first_point[k]),
                    values=values[k][None],
                    gradients=gradients[k][None],
                    weight=(coefficients[k] * self.moments[k])[None],
                    curl=magnetic,
                )
                np.add.at(out, vertices, np.real(moved[0]))
        for k in np.flatnonzero(self.current):
            adjoint = solutions[:, rows] @ weights[rows, k]
            vertices, moved = self._current_terms(
                mesh,
                layout,
                int(k),
                fields=adjoint[None],
                weights=coefficients[k][None],
                conjugate=[False],
                comm=comm,
            )
            np.add.at(out, vertices, np.real(moved[0]))
        return out

    def port_wave_current_leaves(
        self,
        mesh: Mesh,
        layout: Layout,
        omega: float,
        *,
        solutions: np.ndarray,
        weights: np.ndarray,
        comm: Any = None,
    ) -> dict[int, dict[str, np.ndarray]]:
        r"""`current_leaves` of port waves read by reciprocity at :math:`\omega`.

        As `port_wave_nodes`: current :math:`k`'s adjoint is
        :math:`\lambda_k = \sum_i w_{ik} z_i` from the ports' own solutions
        ``solutions`` ``(N, n_ports)`` and ``weights`` ``(n_ports, n)``, and no
        emitted power is read.
        """
        rows = np.flatnonzero(np.any(weights != 0, axis=1))
        adjoint = np.zeros((solutions.shape[0], len(self.names)), complex)
        if rows.size:
            adjoint = solutions[:, rows] @ weights[rows]
        return self.current_leaves(
            mesh,
            layout,
            omega,
            adjoint=adjoint,
            solution=None,
            power=None,
            comm=comm,
        )

    def power_scale(self, omega: float) -> float:
        r"""Emitted power per :math:`-\operatorname{Im}(b^H x)`, in W."""
        return self.images / (2 * omega * const.mu_0 * self.scale)

    def emitted_power(self, omega: float, x: np.ndarray) -> np.ndarray:
        r"""``(n,)`` W: :math:`2^n\,(-\operatorname{Im}(b_k^H x_k)) / (2\omega\mu_0 L)`.

        ``x`` ``(N, n)`` holds the dipoles' solutions, column k dipole k's. The
        factor :math:`2^n` for :math:`n` symmetry planes counts the source and
        its images: the pairing is the meshed share's.
        """
        b = self.rhs(omega)
        pairs = np.asarray(self.layout.pair(np.conj(b), x))
        return -np.imag(np.diagonal(pairs)) * self.power_scale(omega)

    def nodes(
        self,
        mesh: Mesh,
        layout: Layout,
        omega: float,
        *,
        adjoint: np.ndarray,
        solution: np.ndarray,
        power: np.ndarray,
        comm: Any = None,
    ) -> np.ndarray:
        r"""The loads' node term at ω, ``(n_nodes, 3)`` real, per metre.

        :math:`\operatorname{Re}(\lambda_k^\mathsf{T}\,\delta b_k)` (the load
        moves with its element) plus the emitted power's own dependence on
        the load, :math:`-\operatorname{Im}(\delta b_k^H x_k) / (2\omega\mu_0
        L)` times its cotangent ``power[k]``. ``adjoint`` and ``solution``
        are ``(N, n)``, the dipoles' columns (this rank's piece); each rank
        adds the dipoles it holds, so a sum over ranks counts each once.
        A magnetic dipole moves the curl (2-form) transport of its fields; a
        current the Stokes-form terms of `_current_terms`.
        """
        out = np.zeros((len(mesh.nodes), 3))
        probed = probe(mesh, layout, self.located, comm)
        coefficients = self.coefficients(omega)
        scale = self.power_scale(omega)
        for k in range(len(self.names)):
            if self.current[k]:
                vertices, moved = self._current_terms(
                    mesh,
                    layout,
                    k,
                    fields=np.stack([adjoint[:, k], solution[:, k]]),
                    weights=np.array([coefficients[k], np.conj(coefficients[k])]),
                    conjugate=[False, True],
                    comm=comm,
                )
                term = np.real(moved[0]) - power[k] * scale * np.imag(moved[1])
                np.add.at(out, vertices, term)
                continue
            magnetic = bool(self.magnetic[k])
            jet = probed.curl_jet if magnetic else probed.jet
            point = int(self.first_point[k])
            lam_value, lam_grad = jet(adjoint[:, k])
            x_value, x_grad = jet(solution[:, k])
            c, p = coefficients[k], self.moments[k]
            vertices, moved = transport(
                mesh,
                self.located,
                point,
                values=np.stack([lam_value[point], x_value[point]]),
                gradients=np.stack([lam_grad[point], x_grad[point]]),
                weight=np.stack([c * p, np.conj(c * p)]),
                curl=magnetic,
            )
            term = np.real(moved[0]) - power[k] * scale * np.imag(moved[1])
            np.add.at(out, vertices, term)
        return out

    def power_loads(self, omega: float, cotangent: np.ndarray) -> np.ndarray:
        r"""``(N, n)``: the cotangent on :math:`x_k` of a cotangent on `emitted_power`.

        JAX's convention: the cotangent of :math:`-\operatorname{Im}(b^H x)`
        on :math:`x` is :math:`i\bar b`.
        """
        ct = np.asarray(cotangent, float) * self.power_scale(omega)
        return 1j * np.conj(self.rhs(omega)) * ct[None, :]


def check_positions(
    model: Any,
    sources: Sequence[_Dipole | _Current],
    layout: Layout,
    frequency: Sequence[float],
    comm: Any = None,
) -> Located:
    """Locate the sources' points and raise where their power is undefined.

    Returns:
        Every point of every source, column by column: a dipole's position,
        a current's quadrature points (`current_points`).

    Raises:
        ValueError: A dipole lies outside the mesh or the solve domain (an
            excluded or conductor volume), on a material interface, in a
            perfectly matched layer, on a boundary or sheet face, or in a
            lossy, anisotropic or `MaterialField` material (a permittivity
            law is accepted where its value is real and positive). A current
            leaves the solve domain (it is not covered to 1e-9 of its length
            or area), reaches a perfectly matched layer, or lies in a lossy,
            anisotropic or `MaterialField` material; it may cross faces and
            interfaces and touch boundary faces.
    """
    return _place(model, sources, layout, frequency, comm)[0]


def _place(
    model: Any,
    sources: Sequence[_Dipole | _Current],
    layout: Layout,
    frequency: Sequence[float],
    comm: Any = None,
) -> tuple[Located, np.ndarray, np.ndarray]:
    """`check_positions` with each point's column and share of the column's moment."""
    dipoles = [k for k, s in enumerate(sources) if not isinstance(s, CURRENTS)]
    points = [cast("_Dipole", sources[k]) for k in dipoles]
    parts: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if dipoles:
        located = _check_dipoles(points, model, layout, frequency, comm)
        for j, k in enumerate(dipoles):
            parts[k] = (
                located.tetrahedra[j : j + 1],
                located.barycentric[j : j + 1],
                np.ones(1),
            )
    for k, source in enumerate(sources):
        if isinstance(source, CURRENTS):
            parts[k] = _check_current(source, model, layout, frequency)
    order = range(len(sources))
    tets = np.concatenate([parts[k][0] for k in order])
    bary = np.concatenate([parts[k][1] for k in order])
    share = np.concatenate([parts[k][2] for k in order])
    owner = np.concatenate([np.full(len(parts[k][0]), k) for k in order])
    located = Located(tets, bary)
    if model.symmetry_planes:
        from gfem._symmetry import plane_share

        # a point on k planes loads 2^-k of itself: the half model's weak form
        # is half of the full one, and the point lies on its boundary
        share = share * plane_share(model, _positions(model.mesh, located))
    return located, owner, share


def _positions(mesh: Mesh, located: Located) -> np.ndarray:
    """``(n, 3)`` the positions (m) of located points."""
    corners = np.asarray(mesh._topology.volume_elements)[located.tetrahedra]  # noqa: SLF001
    return np.einsum(
        "pi,pij->pj", located.barycentric, np.asarray(mesh.nodes, float)[corners]
    )


def _check_dipoles(
    sources: Sequence[_Dipole],
    model: Any,
    layout: Layout,
    frequency: Sequence[float],
    comm: Any = None,
) -> Located:
    """`check_positions` of dipoles."""
    mesh = model.mesh
    points = np.array([s.position for s in sources], float)
    try:
        located = locate(mesh, layout, points, comm)
    except ValueError as err:
        name = _first_failing(mesh, layout, points)
        raise _mpi.agreed(
            ValueError(
                f"{_label(sources[name])} cannot be placed: {err} A dipole needs a "
                "position inside the solve domain (not in an excluded or "
                "conductor volume)."
            )
        ) from None
    names = mesh._region_names()  # noqa: SLF001
    tags = mesh._topology.volume_tags  # noqa: SLF001
    pml = set(model.pml.regions) if model.pml is not None else set()
    faces = _boundary_faces(model, layout)
    for k, source in enumerate(sources):
        holders = _holders(mesh, located.tetrahedra[k], points[k])
        regions = sorted({names[int(tags[t])] for t in holders})
        layer = [r for r in regions if r in pml]
        if layer:
            raise ValueError(
                f"{_label(source)} lies in the perfectly matched layer region "
                f"{layer[0]!r}: the layer is not a physical medium, so the dipole "
                "has no emitted power there. Move it into the physical region."
            )
        face = _on_face(mesh, holders, points[k], faces)
        if face is not None and face.startswith("periodic face"):
            raise ValueError(
                f"{_label(source)} lies on the {face}, the seam of a gfem.Periodic "
                "pair: its load would sit on one side of the seam. Shift the cell "
                "(move the pair's faces) so the dipole lies inside it, or move the "
                "dipole off the face."
            )
        if face is not None:
            raise ValueError(
                f"{_label(source)} lies on the {face}; a dipole needs a position "
                "inside the volume (its bulk power is undefined on a boundary "
                "face). Move it off the face."
            )
        materials = {r: model.materials.get(r) for r in regions}
        if (
            len({id(m) for m in materials.values()}) > 1
            and len(set(map(_key, materials.values()))) > 1
        ):
            raise ValueError(
                f"{_label(source)} lies on the interface between regions "
                f"{', '.join(map(repr, regions))}, of different materials: the "
                "field normal to it and the bulk power are ambiguous there. Move "
                "the dipole off the interface."
            )
        _check_material(source, regions[0], materials[regions[0]], frequency)
    return located


#: Parameter lengths (shares of a line, of a patch) under which a piece is
#: dropped and breakpoints merge: far above the round-off of an affine
#: barycentric coordinate (1e-16 times the element's aspect ratio), far
#: below the 1e-9 coverage the source must reach.
_PIECE = 1e-12
#: A barycentric coordinate that is constant along the source and at most
#: this off zero puts the source in the element's face plane: round-off of
#: a barycentric coordinate on a sliver element reaches 1e-11, and a source
#: 1e-9 of an element away from the plane (the nearest the checks
#: distinguish) must not count as in it.
_COPLANAR = 1e-11
#: The share of a source's length or area the pieces must cover.
_COVERAGE = 1e-9


def current_points(
    mesh: Mesh,
    layout: Layout,
    source: _Current,
) -> tuple[Located, np.ndarray]:
    r"""The quadrature points of a current over the elements it crosses.

    A line is cut at every entry and exit of every supporting element (its
    barycentric coordinates are affine in the line's parameter :math:`s`),
    the breakpoints sorted and merged to 1e-12, and each sub-interval, which
    lies in one element, gets the Gauss-Legendre rule of degree
    :math:`p + 1` (:math:`p` the field's order). A patch is clipped, in its
    parameters :math:`(s, t)`, against the four half-planes of each element
    (Sutherland-Hodgman); pieces of positive area are fanned into triangles
    carrying NGSolve's rule of degree :math:`p + 1`. A sub-interval or a
    piece is owned by one element, the largest index: where two elements
    share it (a line along an edge, a patch in a face plane) the integrand
    :math:`\hat t\cdot\varphi` or :math:`K\cdot\varphi` is the same in both, so
    counting it once is exact. A patch in a face plane takes the element on
    its :math:`+\hat n` side, :math:`\hat n = a\times b/|a\times b|`.

    Returns:
        The points and each one's share of the source's length (area), summing
        to 1 over the source.

    Raises:
        ValueError: The pieces do not cover the source to 1e-9 of its length
            (area): it leaves the mesh or crosses an element the solve does
            not hold (an excluded or conductor volume, a layer region not in
            the layout's support).
    """
    nodes = np.asarray(mesh.nodes, float)
    elements = np.asarray(mesh._topology.volume_elements)  # noqa: SLF001
    support = np.flatnonzero(in_support(mesh, layout))
    corners = elements[support]
    if isinstance(source, LineCurrent):
        tets, bary, share = _line_pieces(nodes, corners, support, source, layout.order)
    else:
        tets, bary, share = _patch_pieces(nodes, corners, support, source, layout.order)
    covered = float(share.sum())
    if abs(covered - 1.0) > _COVERAGE:
        what = "length" if isinstance(source, LineCurrent) else "area"
        raise _mpi.agreed(
            ValueError(
                f"{_label(source)} is inside the solve domain over only "
                f"{100 * covered:.6g} % of its {what}: it leaves the mesh or crosses "
                "an excluded or conductor volume. Keep the whole source inside the "
                "solve domain."
            )
        )
    from gfem import _curved

    if mesh.curved and len(tets):
        bent = _curved.curved_tetrahedra(mesh, _curved.moved_nodes(mesh))[tets]
        if bent.any():
            _curved.refuse_tets(
                mesh, "point_read", tets, f"A current's quadrature in {_label(source)}"
            )
    return Located(tets, bary), share


def current_rim(
    mesh: Mesh, layout: Layout, source: _Current, comm: Any = None
) -> tuple[Located, np.ndarray]:
    r"""The points and weights of the boundary term of a current's node gradient.

    The node derivative of the load pairs the field :math:`\lambda` with the
    boundary of the source: :math:`I\,[W\cdot\lambda]_{r_0}^{r_1}` for a
    line, :math:`\oint (K\cdot\hat\nu)\,W\cdot\lambda\,\mathrm dl` for a
    patch, :math:`\hat\nu` the outward normal of the patch in its plane.
    Returns the points (a line's two ends in the element `locate` settles on;
    each edge of a patch cut at the elements it crosses, with Gauss points of
    degree :math:`p+2`, the degree of :math:`W\cdot\lambda`) and the weight
    :math:`f_q` of each, so that the term is :math:`\sum_q f_q\,
    W\cdot\lambda(r_q)`.
    """
    if isinstance(source, LineCurrent):
        ends = np.array([source.start, source.end], float)
        located = locate(mesh, layout, ends, comm)
        return located, np.array([-source.current, source.current], complex)
    nodes = np.asarray(mesh.nodes, float)
    elements = np.asarray(mesh._topology.volume_elements)  # noqa: SLF001
    support = np.flatnonzero(in_support(mesh, layout))
    corners = elements[support]
    c = np.asarray(source.corner, float)
    a, b = (np.asarray(v, float) for v in source.sides)
    k = np.asarray(source.density, complex)
    # the in-plane outward normal of each edge: the other side less its
    # component along the edge, signed away from the patch
    b_perp = b - a * (a @ b) / (a @ a)
    a_perp = a - b * (a @ b) / (b @ b)
    edges = [
        (c, c + a, -b_perp),
        (c + a, c + a + b, a_perp),
        (c + b, c + a + b, b_perp),
        (c, c + b, -a_perp),
    ]
    tets, bary, weight = [], [], []
    for start, end, outward in edges:
        nu = outward / np.linalg.norm(outward)
        length = float(np.linalg.norm(end - start))
        edge = LineCurrent("edge", start=start.tolist(), end=end.tolist(), current=1.0)
        t, w, share = _line_pieces(nodes, corners, support, edge, layout.order + 1)
        tets.append(t)
        bary.append(w)
        weight.append(length * share * (k @ nu))
    return Located(np.concatenate(tets), np.concatenate(bary)), np.concatenate(weight)


def _affine_bary(
    nodes: np.ndarray, corners: np.ndarray, points: Sequence[np.ndarray]
) -> list[np.ndarray]:
    """Barycentric coordinates of each of ``points`` in every element, ``(n, 4)`` each.

    A flat element (``-inf`` rows) is made hold nothing: ``nan`` rows are zeroed
    by the callers' masks.
    """
    return [
        _barycentric(nodes, corners, np.repeat(p[None, :], len(corners), axis=0))
        for p in points
    ]


def _line_pieces(
    nodes: np.ndarray,
    corners: np.ndarray,
    support: np.ndarray,
    source: LineCurrent,
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r0 = np.asarray(source.start, float)
    r1 = np.asarray(source.end, float)
    b0, b1 = _affine_bary(nodes, corners, [r0, r1])
    ok = np.isfinite(b0).all(axis=1) & np.isfinite(b1).all(axis=1)
    b0, b1, ids = b0[ok], b1[ok], support[ok]
    slope = b1 - b0
    lo = np.zeros(len(ids))
    hi = np.ones(len(ids))
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = -b0 / slope
    for i in range(4):
        # a segment in the face plane has both endpoint values at zero; its slope is
        # their difference, whose round-off grows with the segment's length over the
        # element's size, so the endpoints decide, the slope only offsets
        in_plane = np.maximum(np.abs(b0[:, i]), np.abs(b1[:, i])) <= _COPLANAR
        parallel = in_plane | (np.abs(slope[:, i]) <= 1e-13)
        lo = np.where(~parallel & (slope[:, i] > 0), np.maximum(lo, cross[:, i]), lo)
        hi = np.where(~parallel & (slope[:, i] < 0), np.minimum(hi, cross[:, i]), hi)
        out = parallel & (b0[:, i] < -_COPLANAR)
        hi = np.where(out, -1.0, hi)
    keep = hi - lo > _PIECE
    lo, hi, ids, b0, slope = lo[keep], hi[keep], ids[keep], b0[keep], slope[keep]
    breaks = np.unique(np.concatenate([[0.0, 1.0], lo, hi]))
    merged = [breaks[0]]
    for value in breaks[1:]:
        if value - merged[-1] > _PIECE:
            merged.append(value)
    cuts = np.asarray(merged)
    owner = np.full(len(cuts) - 1, -1, np.int64)
    first = np.searchsorted(cuts, lo - _PIECE, side="left")
    last = np.searchsorted(cuts, hi + _PIECE, side="right") - 1
    held = np.full(len(cuts) - 1, -1, np.int64)
    for k in range(len(ids)):
        span = slice(first[k], max(first[k], last[k]))
        better = ids[k] > owner[span]
        owner[span] = np.where(better, ids[k], owner[span])
        held[span] = np.where(better, k, held[span])
    n = (order + 3) // 2  # 2n - 1 >= order + 1
    xi, wi = np.polynomial.legendre.leggauss(n)
    covered = owner >= 0
    left, right = cuts[:-1][covered], cuts[1:][covered]
    s = ((left + right)[:, None] + (right - left)[:, None] * xi[None, :]) / 2
    share = (right - left)[:, None] * wi[None, :] / 2
    k = held[covered]
    bary = b0[k][:, None, :] + s[:, :, None] * slope[k][:, None, :]
    tets = np.repeat(owner[covered], n)
    return tets, bary.reshape(-1, 4), share.ravel()


def _patch_pieces(
    nodes: np.ndarray,
    corners: np.ndarray,
    support: np.ndarray,
    source: SurfaceCurrent,
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from gfem._engine.probe import triangle_rule

    c = np.asarray(source.corner, float)
    a, b = (np.asarray(v, float) for v in source.sides)
    normal = np.cross(a, b)
    base, along_a, along_b = _affine_bary(nodes, corners, [c, c + a, c + b])
    ok = np.isfinite(base).all(axis=1)
    alpha = base
    beta, gamma = along_a - base, along_b - base
    # the extreme of an affine function over the parallelogram is at a corner
    vertex = np.stack([alpha, alpha + beta, alpha + gamma, alpha + beta + gamma])
    near = ok & (vertex.max(axis=0) >= -_COPLANAR).all(axis=1)
    rule, weight = triangle_rule(order + 1)
    tets, bary, share = [], [], []
    for e in np.flatnonzero(near):
        polygon = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        for i in range(4):
            # every corner of the patch on the face plane (the values are affine, so
            # the slopes' round-off over a long patch does not decide)
            coplanar = bool(np.abs(vertex[:, e, i]).max() <= _COPLANAR)
            if coplanar:
                # the opposite vertex (lambda_i = 1) decides the side
                apex = nodes[corners[e, i]]
                if float((apex - c) @ normal) <= 0.0:
                    polygon = []
                    break
                continue
            polygon = _clip(polygon, alpha[e, i], beta[e, i], gamma[e, i])
            if not polygon:
                break
        if len(polygon) < 3:
            continue
        p = np.asarray(polygon)
        for j in range(1, len(p) - 1):
            tri = p[[0, j, j + 1]]
            area = 0.5 * abs(
                (tri[1, 0] - tri[0, 0]) * (tri[2, 1] - tri[0, 1])
                - (tri[2, 0] - tri[0, 0]) * (tri[1, 1] - tri[0, 1])
            )
            if area <= _PIECE:
                continue
            uv = rule @ tri
            tets.append(np.full(len(rule), support[e]))
            bary.append(
                alpha[e][None, :]
                + uv[:, :1] * beta[e][None, :]
                + uv[:, 1:] * gamma[e][None, :]
            )
            share.append(area * weight)
    if not tets:
        return np.zeros(0, np.int64), np.zeros((0, 4)), np.zeros(0)
    return np.concatenate(tets), np.concatenate(bary), np.concatenate(share)


def _clip(
    polygon: list[tuple[float, float]], alpha: float, beta: float, gamma: float
) -> list[tuple[float, float]]:
    r"""``polygon`` cut to :math:`\alpha + \beta u + \gamma v \ge 0`, clipped."""
    out: list[tuple[float, float]] = []
    values = [alpha + beta * u + gamma * v for u, v in polygon]
    for j, (p, f) in enumerate(zip(polygon, values, strict=True)):
        q, g = polygon[j - 1], values[j - 1]
        if (f >= 0) != (g >= 0):
            t = g / (g - f)
            out.append((q[0] + t * (p[0] - q[0]), q[1] + t * (p[1] - q[1])))
        if f >= 0:
            out.append(p)
    return out


def _check_current(
    source: _Current, model: Any, layout: Layout, frequency: Sequence[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One current's points and shares, after the region refusals."""
    from gfem._symmetry import check_current as check_current_planes

    mesh = model.mesh
    check_current_values(source)
    check_current_planes(source, model)
    try:
        located, share = current_points(mesh, layout, source)
    except ValueError as err:
        if not model.periodic_translations:
            raise
        # a source across a seam lies in no single copy of the cell
        raise ValueError(
            f"{err} If the source crosses a periodic face, shift the cell so the "
            "whole source lies inside it."
        ) from None
    names = mesh._region_names()  # noqa: SLF001
    tags = mesh._topology.volume_tags  # noqa: SLF001
    pml = set(model.pml.regions) if model.pml is not None else set()
    regions = sorted({names[int(tags[t])] for t in np.unique(located.tetrahedra)})
    layer = [r for r in regions if r in pml]
    if layer:
        raise ValueError(
            f"{_label(source)} reaches the perfectly matched layer region "
            f"{layer[0]!r}: the layer is not a physical medium, so the current has "
            "no emitted power there. Keep it in the physical region."
        )
    for region in regions:
        _check_material(
            source, region, model.materials.get(region), frequency, "current"
        )
    return located.tetrahedra, located.barycentric, share


def source_positions(
    mesh: Mesh, layout: Layout, source: _Current
) -> tuple[tuple[float, float, float], ...]:
    """One point (m) in each element a current's pieces lie in, for the layer checks."""
    located, _ = current_points(mesh, layout, source)
    _, first = np.unique(located.tetrahedra, return_index=True)
    corners = np.asarray(mesh._topology.volume_elements)[located.tetrahedra[first]]  # noqa: SLF001
    nodes = np.asarray(mesh.nodes, float)[corners]
    points = np.einsum("pi,pij->pj", located.barycentric[first], nodes)
    return tuple((float(x), float(y), float(z)) for x, y, z in points)


def _label(source: _Dipole | _Current) -> str:
    return f"{type(source).__name__} {source.name!r}"


def _first_failing(mesh: Mesh, layout: Layout, points: np.ndarray) -> int:
    for k in range(len(points)):
        try:
            locate(mesh, layout, points[k : k + 1])
        except ValueError:
            return k
    return 0  # pragma: no cover - locate raised for some point


def _key(material: Any) -> Any:
    try:
        hash(material)
    except TypeError:
        return id(material)
    return material


def _holders(mesh: Mesh, tet: int, point: np.ndarray) -> np.ndarray:
    """The volume elements holding ``point``, to `ON_FACE`, around element ``tet``."""
    from gfem._engine.probe import _barycentric, _tets_of_nodes

    nodes = np.asarray(mesh.nodes, float)
    tets = np.asarray(mesh._topology.volume_elements)  # noqa: SLF001
    of_node, start = _tets_of_nodes(mesh)
    around = np.unique(
        np.concatenate([of_node[start[n] : start[n + 1]] for n in tets[tet]])
    )
    lowest = _barycentric(
        nodes, tets[around], np.repeat(point[None, :], len(around), axis=0)
    ).min(axis=1)
    return around[lowest >= -ON_FACE]


def _expand_holders(
    mesh: Mesh, layout: Layout, tets: np.ndarray, bary: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every point of a face, edge or vertex in each element of the solve holding it.

    Returns the elements, the barycentric coordinates in them, the index of the
    point each row comes from, and its fraction (one over the number of
    elements holding the point).
    """
    nodes = np.asarray(mesh.nodes, float)
    corners = np.asarray(mesh._topology.volume_elements)  # noqa: SLF001
    support = in_support(mesh, layout)
    on_face = bary.min(axis=1) < ON_FACE
    rows: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(len(tets)):
        if not on_face[i]:
            rows.append((tets[i : i + 1], bary[i : i + 1]))
            continue
        point = bary[i] @ nodes[corners[tets[i]]]
        around = _holders(mesh, int(tets[i]), point)
        around = around[support[around]]
        found = _barycentric(
            nodes, corners[around], np.repeat(point[None, :], len(around), axis=0)
        )
        rows.append((around, found))
    count = np.array([len(r[0]) for r in rows])
    return (
        np.concatenate([r[0] for r in rows]),
        np.concatenate([r[1] for r in rows]),
        np.repeat(np.arange(len(tets)), count),
        np.repeat(1.0 / count, count),
    )


def _boundary_faces(model: Any, layout: Layout) -> dict[tuple[int, ...], str]:
    """The faces a dipole may not lie on, by sorted node triple, described.

    Every face of a boundary condition or a port (interior sheets
    included), and every face of the solve domain's boundary.
    """
    from gfem._engine.probe import in_support
    from gfem._symmetry import hull_faces_on_planes

    mesh = model.mesh
    out: dict[tuple[int, ...], str] = {}
    tets = np.asarray(mesh._topology.volume_elements)  # noqa: SLF001
    support = in_support(mesh, layout)
    faces = np.sort(tets[support][:, _FACES], axis=2).reshape(-1, 3)
    unique, counts = np.unique(faces, axis=0, return_counts=True)
    for f in unique[counts == 1]:
        out[tuple(int(v) for v in f)] = "boundary of the solve domain"
    # the faces on a symmetry plane are not a boundary: the dipole sees its image
    if model.symmetry_planes:
        on_plane = hull_faces_on_planes(model, np.array(list(out), dtype=int))
        for key, plane in zip(list(out), on_plane, strict=True):
            if plane:
                del out[key]
    triangles = np.sort(np.asarray(mesh.triangles), axis=1)
    for item in (*model.boundaries, *model.ports):
        kind = _kind(item)
        if kind is None:
            continue
        for surface in surfaces_of(item):
            if surface in model._derived_walls:  # noqa: SLF001
                continue
            what = f"{kind} face {surface!r}"
            if isinstance(item, (LumpedPort, WavePort, FloquetPort)):
                what = f"{kind} face {item.name!r} (surface {surface!r})"
            for f in triangles[mesh.elements(surface)]:
                out[tuple(int(v) for v in f)] = what
    return out


def _kind(item: Any) -> str | None:
    kinds = {
        PEC: "PEC",
        PMC: "PMC",
        Absorbing: "Absorbing",
        Conductor: "Conductor",
        Impedance: "Impedance",
        LumpedPort: "lumped port",
        WavePort: "wave port",
        FloquetPort: "Floquet port",
        Periodic: "periodic",
    }
    for cls, name in kinds.items():
        if isinstance(item, cls):
            return name
    return None


def _on_face(
    mesh: Mesh,
    holders: np.ndarray,
    point: np.ndarray,
    faces: dict[tuple[int, ...], str],
) -> str | None:
    """The description of a refused face holding ``point``, or ``None``."""
    from gfem._engine.probe import _barycentric

    nodes = np.asarray(mesh.nodes, float)
    tets = np.asarray(mesh._topology.volume_elements)  # noqa: SLF001
    bary = _barycentric(nodes, tets[holders], np.repeat(point[None], len(holders), 0))
    for t, b in zip(holders, bary, strict=True):
        for i in np.flatnonzero(b < ON_FACE):
            key = tuple(sorted(int(v) for v in tets[t][_FACES[i]]))
            if key in faces:
                return faces[key]
    return None


def _check_material(
    source: _Dipole | _Current,
    region: str,
    material: Any,
    frequency: Sequence[float],
    noun: str = "dipole",
) -> None:
    from gfem._materials import Material, PermittivityLaw

    where = f"{_label(source)} lies in region {region!r}"
    if not isinstance(material, Material):
        # a value error: the position, not the material's type, is wrong
        raise ValueError(  # noqa: TRY004
            f"{where}, whose material is a {type(material).__name__}: the bulk power "
            "is defined in a constant gfem.Material only. Give the elements around "
            f"the {noun} a region of their own with a constant material."
        )
    if not material.isotropic:
        raise ValueError(
            f"{where}, whose material is anisotropic: this version has no bulk "
            f"power of a {noun} in an anisotropic medium. Move the {noun} into an "
            "isotropic region."
        )
    lossy = "a loss" if material.tan_delta or material.conductivity else None
    eps = material.eps_r
    if isinstance(eps, PermittivityLaw):
        values = [complex(np.asarray(eps(f))) for f in frequency]
        if any(abs(v.imag) > _REAL * abs(v) for v in values):
            lossy = "a lossy permittivity law"
        elif any(v.real <= 0 for v in values):
            lossy = "a permittivity law whose value is not positive"
    if lossy is not None:
        raise ValueError(
            f"{where}, which has {lossy} at the solve frequencies: the power a "
            f"{noun} emits into an absorbing medium grows without bound as the "
            f"mesh is refined. Move the {noun} into a lossless region, or remove "
            "the loss around it."
        )


def point_loads(
    model: Any,
    sources: Sequence[_Dipole | _Current],
    layout: Layout,
    space: ngs.FESpace,
    frequency: Sequence[float],
    *,
    dof_layout: DofLayout | None = None,
    comm: Any = None,
    expansion: Any = None,
) -> PointLoads:
    r"""The sources' `PointLoads` on ``space`` (the fields' space, ``layout``).

    On a periodic cell (``expansion`` given) the points read the unpaired
    space, where the probes number their DOFs, and the load is carried to the
    solve space by :math:`\mathsf{P}^H` of the Bloch-phased expansion
    :math:`\mathsf{P}`: the test functions of the phased space are
    :math:`\overline{\mathsf{P}}y`, not :math:`\mathsf{P}y`, as for
    `gfem._engine.volume_loads`. An array element at the lattice vector
    :math:`R` then carries the moment :math:`p\,e^{-i k\cdot R}`. Truncating
    the unpaired numbering instead would read other DOFs.

    Args:
        expansion: The solve operator's `Expansion`, or ``None`` off a periodic
            cell.

    Raises:
        ValueError: See `check_positions`.
    """
    located, owner, share = _place(model, sources, layout, frequency, comm)
    probed = probe(model.mesh, layout, located, comm)
    moments = np.array([load_moment(s) for s in sources], complex)
    magnetic = np.array([isinstance(s, MagneticDipole) for s in sources])
    current = np.array([isinstance(s, CURRENTS) for s in sources])
    line = np.array([isinstance(s, LineCurrent) for s in sources])
    unit = np.zeros((len(sources), 3))
    origin = np.zeros((len(sources), 3))
    for k, s in enumerate(sources):
        if isinstance(s, LineCurrent):
            origin[k] = np.asarray(s.start, float)
            unit[k] = np.asarray(s.end, float) - origin[k]
        elif isinstance(s, SurfaceCurrent):
            a, b = (np.asarray(v, float) for v in s.sides)
            unit[k] = float(np.linalg.norm(np.cross(a, b)))
    # a point carries its share of its source's moment (1 for a dipole)
    at_points = share[:, None] * moments[owner]
    # one shape-function pass for all points; a point's column holds only its
    # element's DOFs, and a source's column is the sum over its points
    points = probed.columns(at_points, magnetic[owner]).astype(complex).tocsr()
    n_points = len(owner)
    assign = scipy.sparse.csr_matrix(
        (np.ones(n_points), (np.arange(n_points), owner)),
        shape=(n_points, len(sources)),
    )
    vectors = (points @ assign).tocsr()
    free = free_mask(space.FreeDofs(), space.ndof)
    if expansion is None:
        vectors = vectors[: space.ndof]
    else:
        vectors = scipy.sparse.csr_matrix(expansion.matrix).conj().T @ vectors
    vectors = (scipy.sparse.diags(free.astype(float)) @ vectors).tocsc()
    rim = [
        (k, *current_rim(model.mesh, layout, s, comm))
        for k, s in enumerate(sources)
        if isinstance(s, CURRENTS)
    ]
    rim_points = Located(
        np.concatenate([r[1].tetrahedra for r in rim] or [np.zeros(0, np.int64)]),
        np.concatenate([r[1].barycentric for r in rim] or [np.zeros((0, 4))]),
    )
    rim_weight = np.concatenate([r[2] for r in rim] or [np.zeros(0, complex)])
    if model.symmetry_planes and len(rim_weight):
        from gfem._symmetry import plane_share

        # the boundary terms of a current on a plane are halved with the load
        rim_weight = rim_weight * plane_share(model, _positions(model.mesh, rim_points))
    corners = np.asarray(model.mesh._topology.volume_elements)[located.tetrahedra]  # noqa: SLF001
    at = np.einsum(
        "pi,pij->pj", located.barycentric, np.asarray(model.mesh.nodes, float)[corners]
    )
    param = np.zeros(len(owner))
    for k in np.flatnonzero(line):
        mine = owner == k
        d = unit[k]
        param[mine] = (at[mine] - origin[k]) @ d / (d @ d)
    rim_param = np.concatenate(
        [np.array([0.0, 1.0]) if line[r[0]] else np.zeros(len(r[2])) for r in rim]
        or [np.zeros(0)]
    )
    return PointLoads(
        images=2 ** len(model.symmetry_planes),
        names=tuple(s.name for s in sources),
        param=param,
        rim_param=rim_param,
        line=line,
        unit=unit,
        moments=moments,
        magnetic=magnetic,
        vectors=vectors,
        located=located,
        scale=float(probed._built.scale),  # noqa: SLF001
        layout=dof_layout or ONE_PROCESS,
        current=current,
        first_point=np.searchsorted(owner, np.arange(len(sources))),
        share=share,
        rim=rim_points,
        rim_weight=rim_weight,
        rim_owner=np.concatenate(
            [np.full(len(r[2]), r[0], np.int64) for r in rim] or [np.zeros(0, np.int64)]
        ),
    )


def transport(
    mesh: Mesh,
    located: Located,
    k: int,
    *,
    values: np.ndarray,
    gradients: np.ndarray,
    weight: np.ndarray,
    curl: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    r"""``weight · δl(r_0)`` per vertex and axis of dipole ``k``'s element.

    ``values`` ``(m, 3)`` and ``gradients`` ``(m, 3, 3)`` (``[i, j]`` is
    :math:`\partial_j l_i`) are ``m`` fields at the point, SI; ``weight``
    ``(m, 3)``. Returns the element's four nodes and ``(m, 4, 3)``: row
    ``(a, i, c)`` is :math:`w_a\cdot\delta l_a` for a unit displacement of
    vertex ``i`` along axis ``c``, per metre. With ``curl`` the fields are
    curls (2-forms) and the row is :math:`w_a\cdot\delta c_a`,
    :math:`\delta c = (\nabla W)c - (\operatorname{div}W)c - (\nabla c)W`.
    """
    tet = int(located.tetrahedra[k])
    vertices = np.asarray(mesh.tetrahedra[tet])
    x = np.asarray(mesh.nodes, float)[vertices]
    edges = np.stack([x[i] - x[3] for i in range(3)], axis=1)
    inverse = np.linalg.inv(edges)  # rows: gradients of barycentric 0..2
    grad_bary = np.vstack([inverse, -inverse.sum(axis=0)])  # (4, 3)
    bary = np.asarray(located.barycentric[k])  # (4,)
    # (w . grad λ_i) l_c + λ_i (w . ∂_c l)
    first = np.einsum("ad,id,ac->aic", weight, grad_bary, values)
    second = np.einsum("i,ad,adc->aic", bary, weight, gradients)
    if curl:
        # w_c (grad λ_i . c) - d_c λ_i (w . c) - λ_i w_d d_c c_d
        along = np.einsum("ac,id,ad->aic", weight, grad_bary, values)
        divergence = np.einsum("ic,ad,ad->aic", grad_bary, weight, values)
        return vertices, along - divergence - second
    return vertices, -(first + second)
