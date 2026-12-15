r"""The line port mode's derivative by its section's points.

A line form is :math:`\int_e c_e\,(\cdot)` with a constant :math:`c_e` on each
affine segment (`gfem._engine.line_mode.LineItem`), so moving the segment's
end points changes only its length :math:`L_e = |t_b - t_a|`: a stiffness form
scales as :math:`1/L_e`, a mass form, the power's weight and the gauge as
:math:`L_e`, and a point form (an absorbing end) not at all. With
:math:`S_e = \int_e q'x'` and :math:`M_e = \int_e qx`,

.. math::

    \partial_{L_e}\,q^\mathsf{T}(A - \lambda B)x
    = \frac{1}{L_e}\Big(-\sum_{\text{A stiffness}}\theta_j c_{j,e} S_e
    + \sum_{\text{A mass}}\theta_j c_{j,e} M_e
    - \lambda\sum_{\text{B mass}}\theta_j c_{j,e} M_e\Big),

which `LineShape` sums over the pairs of a mode's backward and chains to the
section's points. The normalization's phase-only rows (the gauge) have no
node term.

`line_chain_to_nodes` maps the cotangent of the points to the 2D mesh's nodes.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from gfem._engine.line_mode import LineModeSpace
from gfem._engine.line_mode_sensitivity import LineKernel, LinePair
from gfem._line_section import LineSection

__all__ = ["LineShape", "line_chain_to_nodes"]


class LineShape:
    r"""The cotangent of a line section's points from a mode's backward.

    Args:
        space: The line's port mode problem.

    Raises:
        NotImplementedError: The section holds a layer grid, whose
            coefficients are read per quadrature point, or is bent (its forms
            carry the metric :math:`h`, which varies within a segment and
            moves with the points).
    """

    def __init__(self, space: LineModeSpace) -> None:
        if space.section.bend is not None:
            msg = "A bent line port has no node derivative."
            raise NotImplementedError(msg)
        if space.grid_points:
            msg = "A layer grid beside a line port has no node derivative."
            raise NotImplementedError(msg)
        self.space = space
        section = space.section
        self._kernel = LineKernel(space, 1.0)
        pts = np.asarray(section.points, float)
        seg = np.asarray(section.segments)
        delta = pts[seg[:, 1]] - pts[seg[:, 0]]
        self._length = np.abs(delta)
        self._sign = np.sign(delta)
        self._seg = seg
        self._cot = np.zeros(len(pts))

    def _add(self, per_length: np.ndarray) -> None:
        """Add the real parts of ``per_length``, the derivative by each ``L_e``."""
        d = np.asarray(per_length).real * self._sign
        np.add.at(self._cot, self._seg[:, 1], d)
        np.add.at(self._cot, self._seg[:, 0], -d)

    def add_pencil(
        self, q: np.ndarray, x: np.ndarray, lam: complex, theta: Sequence[complex]
    ) -> None:
        r"""Add the points' cotangent of the pencil's form.

        The form is :math:`\mathrm{Re}\,q^\mathsf{T}(A-\lambda B)x`.

        Args:
            q: The adjoint vector on the free DOFs.
            x: The pencil vector on the free DOFs.
            lam: The eigenvalue :math:`\lambda = \gamma^2`.
            theta: The pencil's scalars at the row's wavenumber.
        """
        stiff = self._kernel._products(q, x, gradient=True)  # noqa: SLF001
        mass = self._kernel._products(q, x)  # noqa: SLF001
        total = np.zeros(len(self._length), complex)
        for item in self.space.form_items:
            c = theta[item.slot] * item.values
            if item.side == "B":
                total += -lam * c * mass
            elif item.kind == "stiffness":
                total -= c * stiff
            else:
                total += c * mass
        self._add(total / self._length)

    def add_pair(self, pair: LinePair) -> None:
        r"""Add the points' cotangent of a normalization's power pair.

        The pair is :math:`\mathrm{Re}\,w\sum_e \bar w_e\int_e\ell r` with
        the line's weight :math:`\bar w_e = \sum_j\theta_j w_{j,e}` at the
        pair's wavenumber, which scales as :math:`L_e`. A pair without a test
        side is the gauge, a phase-only row: no term.
        """
        if pair.left is None:
            return
        space = self.space
        k0 = self._kernel.k0 if pair.k0 is None else pair.k0
        theta = space.pencil.theta(k0)
        weight = sum(theta[j] * space._b_values[j] for j in space._b_slots)  # noqa: SLF001
        at = self._kernel._products(pair.left, pair.right)  # noqa: SLF001
        self._add(pair.weight * weight * at / self._length)

    def result(self) -> np.ndarray:
        """``(n_points,)`` the cotangent of the section's points, per local unit."""
        return self._cot.copy()


def line_chain_to_nodes(
    section: LineSection, surface_elements: np.ndarray, cot: np.ndarray, n_nodes: int
) -> np.ndarray:
    r"""The 2D nodes' cotangent of a cotangent on a line section's points.

    The points are :math:`t_k = (X_k/s - o)\cdot\hat t` of the line's nodes
    :math:`X` (metres), with the frame :math:`\hat t`, the unit length
    :math:`s` and the origin :math:`o` held. The line's nodes are collinear,
    so a turn of the frame changes no :math:`t_k` and normal motion only at
    second order: the cotangent of :math:`X_k` is :math:`\bar t_k\hat t/s`,
    and nodes off the line get exactly zero.

    Args:
        section: The line section.
        surface_elements: The mesh's boundary segments (node indices), whose
            rows ``section.faces`` are the line's.
        cot: ``(n_points,)`` the points' cotangent, per local unit.
        n_nodes: The mesh's node count.

    Returns:
        ``(n_nodes, 2)`` per metre.
    """
    used = np.unique(np.asarray(surface_elements)[section.faces])
    out = np.zeros((n_nodes, 2))
    out[used] = np.asarray(cot, float)[:, None] * section.frame[0] / section.scale
    return out
