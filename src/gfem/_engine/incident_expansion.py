r"""The incident columns' load on an adaptive sweep: terms of a frequency expansion.

The load of an incident column is :math:`b(\omega) = A_\mathrm{bg}(\omega)\,
\chi\Pi w(\omega)` plus the wave ports' modal correction on the same vector
(`gfem._engine.incident.IncidentColumns`). The adaptive sweep needs fixed
vectors times scalars of ω, so :math:`\chi\Pi w` is expanded over the grid's
band (`gfem._sweep.chebyshev`), :math:`\chi\Pi w \approx W\,t(\omega)`, and
the operator is applied to the fixed :math:`W` once:

.. math::

    b_m(\omega) = \sum_k \theta_k(\omega)\,(A_{\mathrm{bg},k} W)\,t(\omega)
        + U\,C(\omega)\,(U^\mathsf{T} W)\,t(\omega).

Every coefficient function (the pieces' :math:`\theta_k`, the modal
correction :math:`C`) is called at grid frequencies only, where a wave port's
mode is defined; only the analytic incident field is evaluated off the grid,
at the expansion's nodes. The same expansion gives the ports' reading of
:math:`\chi\Pi w` at each grid frequency (`at`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gfem._engine.wave_ports import PortSurfaceCoupling
from gfem._sweep.adaptive import AffineTerm
from gfem._sweep.chebyshev import expand

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gfem._engine.incident import IncidentColumns
    from gfem._engine.port_network import PortNetwork


class IncidentExpansion:
    r"""The expansion :math:`W\,t(\omega)` of the incident columns' :math:`\chi\Pi w`.

    Attributes:
        terms: The number of terms :math:`m` per source.
        nodes: How many times :math:`\chi\Pi w` was evaluated.
        tabulated: Whether the terms are the grid's values (the incident
            field does not converge to a series that short of the grid).
    """

    def __init__(
        self, columns: IncidentColumns, omegas: np.ndarray, tail: float
    ) -> None:
        """Expand ``columns`` over the grid ``omegas`` (rad/s) to a relative tail."""
        series = expand(columns.coefficients, omegas, tail)
        m, ndof, n = series.coefficients.shape
        #: ``W`` as columns, term-major: column ``k * n + j`` is term ``k`` of
        #: source ``j``
        self.vectors = np.moveaxis(series.coefficients, 0, 1).reshape(ndof, m * n)
        self.weights = series.weights
        self.terms, self.nodes, self.tabulated = m, series.nodes, series.tabulated
        self.n_sources = n
        self.columns = columns

    def at(self, omega: float) -> np.ndarray:
        r""":math:`W\,t(\omega)`, ``(N, n_sources)``: the expanded :math:`\chi\Pi w`."""
        w = self.vectors.reshape(self.vectors.shape[0], self.terms, self.n_sources)
        return np.tensordot(w, self.weights(omega), axes=(1, 0))

    def outgoing(self, ports: PortNetwork, omegas: Sequence[float]) -> list[np.ndarray]:
        r"""The ports' reading of :math:`W\,t(\omega)` at each of ``omegas``.

        The projection of :math:`W` on the ports' output terms is formed
        once, so each frequency costs the weights' contraction alone: the
        same as ``ports.outgoing(omega, self.at(omega))``.

        Returns:
            Per frequency, ``(n_ports, n_sources)``.
        """
        pair = ports.layout.pair
        projected = [
            t.project(self.vectors, pair).reshape(-1, self.terms, self.n_sources)
            for t in ports.outputs
        ]
        return [
            ports.reduced_functional(
                omega,
                [np.tensordot(p, self.weights(omega), axes=(1, 0)) for p in projected],
            )
            for omega in omegas
        ]

    def affine_terms(self, columns: Sequence[int], width: int) -> list[AffineTerm]:
        r"""The load as `AffineTerm` blocks, the sources in block columns ``columns``.

        The load is the pieces' (the background's and the wave ports' Robin
        ones), each on :math:`A_{\mathrm{bg},k} W` with rows off the free DOFs
        zero, and the modal correction on :math:`U^\mathsf{T} W`.
        """
        source = self.columns
        n, m = self.n_sources, self.terms
        into = np.asarray(columns)

        def select(omega: float) -> np.ndarray:
            """``(m n, width)``: term ``k`` of source ``j`` weighs into its column."""
            out = np.zeros((m, n, width), complex)
            out[:, np.arange(n), into] = self.weights(omega)[:, None]
            return out.reshape(m * n, width)

        out = []
        for k, piece in enumerate(source.operator.pieces):
            applied = np.asarray(source.operator.apply(k, self.vectors))
            applied[~source.free] = 0

            def theta_select(w: float, piece=piece) -> np.ndarray:
                return complex(piece.theta(w)) * select(w)

            out.append(AffineTerm(applied, theta_select))
        for coupling in source.system.surfaces:
            if not isinstance(coupling, PortSurfaceCoupling):  # pragma: no cover
                raise NotImplementedError(
                    "An adaptive incident load reads wave port surfaces only."
                )
            if coupling.vectors.shape[1] == 0:  # a Robin-only surface
                continue
            term = AffineTerm(coupling.vectors, coupling.correction_coefficients)
            projected = term.project(self.vectors).reshape(-1, m, n)

            def correct(w: float, coupling=coupling, projected=projected) -> np.ndarray:
                reading = np.tensordot(
                    projected, self.weights(w), axes=(1, 0)
                )  # (m2, n)
                out = np.zeros((reading.shape[0], width), complex)
                out[:, into] = coupling.correction_coefficients(w) @ reading
                return out

            out.append(AffineTerm(coupling.vectors, correct))
        return out
