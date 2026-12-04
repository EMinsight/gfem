r"""Expansion of a smooth array-valued function of ω over a frequency grid.

The adaptive sweep needs a load as :math:`\sum_j \phi_j(\omega) b_j` with
fixed vectors :math:`b_j`. An incident field's interpolant :math:`g(\omega)`
is not of that form, so it is written as a Chebyshev series over the grid's
band :math:`[\omega_\mathrm{min}, \omega_\mathrm{max}]`,

.. math::

    g(\omega) \approx \sum_{k<m} c_k\, T_k(x), \qquad
    x = \frac{2\omega - \omega_\mathrm{min} - \omega_\mathrm{max}}
        {\omega_\mathrm{max} - \omega_\mathrm{min}},

from nested Clenshaw-Curtis nodes: level :math:`L` holds the :math:`2^L + 1`
points :math:`x_j = \cos(\pi j / 2^L)`, and level :math:`L + 1` keeps them and
adds the midpoints, so a doubling evaluates :math:`g` at the new nodes only.

The doubling stops at the first level :math:`L \ge 2` whose top quarter of
coefficients is negligible, :math:`\sum_{k \ge 3M/4} \|c_k\| \le \epsilon
\min_j \|g(\omega_j)\|` with :math:`M = 2^L` (per column, norms over the
function's own axes, :math:`\omega_j` the nodes), and the series is chopped to
the smallest :math:`m` whose dropped tail :math:`\sum_{k \ge m} \|c_k\|`
passes the same test; that sum bounds the truncation at every :math:`\omega`
of the band, and the converged top quarter keeps the aliasing from beyond
:math:`M` below it.

A column's norm :math:`\min_j \|g(\omega_j)\|` is floored at a thousandth of
its largest, so the rule is continuous in it, and the tail target at about a
hundred times the round-off of the transform relative to that scale.

When the next level would evaluate more nodes than the grid has frequencies,
the function is tabulated on the grid instead: one term per frequency and
the weight of a term the indicator of its frequency. That is exact at the
grid. The doubling's last level was evaluated for nothing then, so the cost
is at most the grid's length plus that level, below twice the grid's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
import scipy.fft

__all__ = ["Expansion", "Weights", "expand", "nodes"]

#: Smallest nested level: five nodes.
_MIN_LEVEL = 2


@dataclasses.dataclass(frozen=True, eq=False)
class Weights:
    r"""The weights :math:`t_k(\omega)` of an expansion's terms.

    Attributes:
        omegas: The grid the expansion was built for, rad/s, in the order given.
        terms: The number of terms.
        tabulated: ``True``: one term per grid frequency, the weight of a term
            the indicator of its frequency (exact at the grid, undefined off it).
            ``False``: Chebyshev terms over ``[omegas.min(), omegas.max()]``.
    """

    omegas: np.ndarray
    terms: int
    tabulated: bool

    def __call__(self, omega: float) -> np.ndarray:
        r"""The weights at ω, ``(terms,)``.

        Raises:
            ValueError: A tabulated expansion asked at a frequency off its grid.
        """
        if self.tabulated:
            k = int(np.argmin(np.abs(self.omegas - omega)))
            # the sweep hands back the frequencies it was given
            if abs(self.omegas[k] - omega) > 1e-9 * abs(omega):
                raise ValueError(
                    f"A tabulated expansion is defined at its grid only, not at "
                    f"{omega / (2 * np.pi):g} Hz."
                )
            out = np.zeros(self.terms)
            out[k] = 1.0
            return out
        lo, hi = float(self.omegas.min()), float(self.omegas.max())
        x = np.clip((2 * omega - lo - hi) / (hi - lo), -1.0, 1.0)
        return np.cos(np.arange(self.terms) * np.arccos(x))


@dataclasses.dataclass(frozen=True, eq=False)
class Expansion:
    r"""A function of ω as :math:`\sum_k c_k\,t_k(\omega)`, fixed terms and weights.

    Attributes:
        coefficients: The terms :math:`c_k`, ``(m, ...)``.
        weights: Their weights :math:`t_k`.
        nodes: How many times the function was evaluated.
    """

    coefficients: np.ndarray
    weights: Weights
    nodes: int

    @property
    def tabulated(self) -> bool:
        """Whether the terms are the grid's values (`Weights.tabulated`)."""
        return self.weights.tabulated

    def at(self, omega: float) -> np.ndarray:
        r"""The expanded function at ω, ``coefficients.shape[1:]``."""
        return np.tensordot(self.weights(omega), self.coefficients, axes=(0, 0))


def expand(
    f: Callable[[float], np.ndarray], omegas: np.ndarray, tail: float
) -> Expansion:
    r"""The expansion of ``f`` over the grid ``omegas``, to a relative ``tail``.

    Args:
        f: :math:`\omega \mapsto g(\omega)`, ``(N, n)`` complex, called at
            the Clenshaw-Curtis nodes only (and at the grid frequencies when
            tabulating), each at most once.
        omegas: The grid, rad/s, distinct, any order.
        tail: The relative tail :math:`\epsilon` of the dropped coefficients
            (per column, against the smallest norm of the column at a node).

    Returns:
        A Chebyshev expansion, or the tabulation when the doubling would
        evaluate more nodes than the grid has frequencies.
    """
    omegas = np.asarray(omegas, float)
    lo, hi = float(omegas.min()), float(omegas.max())
    n_grid = len(omegas)
    level = _MIN_LEVEL
    values: np.ndarray | None = None
    evaluated = 0
    while 2**level + 1 <= n_grid:
        m = 2**level
        if values is None:
            first = np.asarray(f(_node(lo, hi, 0, m)), complex)
            evaluated += 1
            nodes = np.empty((m + 1, *first.shape), complex)
            nodes[0] = first
            todo = range(1, m + 1)
        else:
            nodes = np.empty((m + 1, *values.shape[1:]), complex)
            nodes[::2] = values  # the nested nodes: kept
            todo = range(1, m + 1, 2)
        for j in todo:
            nodes[j] = f(_node(lo, hi, j, m))
            evaluated += 1
        values = nodes
        coefficients, converged = _series(values, tail)
        if converged:
            return Expansion(
                coefficients, Weights(omegas, len(coefficients), False), evaluated
            )
        level += 1
    table = np.stack([f(float(w)) for w in omegas])
    return Expansion(table, Weights(omegas, n_grid, True), evaluated + n_grid)


def nodes(omegas: np.ndarray) -> np.ndarray:
    r"""Every frequency `expand` may call its function at over the grid ``omegas``.

    The nested Clenshaw-Curtis nodes of the deepest level the grid allows
    (:math:`2^L + 1 \le n_\mathrm{grid}`), which hold those of the levels
    above them: ``expand`` stops at the first level that converges, so this
    is a superset, bitwise the same values. Empty when the grid is too short
    for any level (``expand`` then tabulates, at the grid's own frequencies).

    Args:
        omegas: The grid, rad/s, distinct, any order.

    Returns:
        ``(n_nodes,)`` rad/s, from the highest down, at most
        :math:`n_\mathrm{grid}` of them.
    """
    omegas = np.asarray(omegas, float)
    lo, hi = float(omegas.min()), float(omegas.max())
    level = _MIN_LEVEL
    if 2**level + 1 > len(omegas):
        return np.empty(0)
    while 2 ** (level + 1) + 1 <= len(omegas):
        level += 1
    m = 2**level
    return np.array([_node(lo, hi, j, m) for j in range(m + 1)])


def _node(lo: float, hi: float, j: int, m: int) -> float:
    """Node ``j`` of ``m`` intervals, from ``hi`` (``j = 0``) down to ``lo``."""
    return 0.5 * (lo + hi) + 0.5 * (hi - lo) * float(np.cos(np.pi * j / m))


def _series(values: np.ndarray, tail: float) -> tuple[np.ndarray, bool]:
    """Chebyshev coefficients of the node values and whether they converged.

    The converged series is chopped to its smallest passing length.
    """
    m = values.shape[0] - 1
    # DCT-I: y_k = x_0 + (-1)^k x_M + 2 sum_j x_j cos(pi k j / M)
    coefficients = scipy.fft.dct(values, type=1, axis=0) / m
    coefficients[0] *= 0.5
    coefficients[-1] *= 0.5
    norms = np.linalg.norm(coefficients, axis=1)  # (M + 1, n)
    at_nodes = np.linalg.norm(values, axis=1)
    smallest, largest = at_nodes.min(axis=0), at_nodes.max(axis=0)  # (n,)
    # One rule per column, continuous in the smallest norm: the smallest norm
    # at a node, but not below a thousandth of the largest (a column that dips
    # to zero at a node is no stricter than one that dips to 1e-3 of its peak),
    # and 1 for a column that vanishes everywhere.
    scale = np.where(largest > 0, np.maximum(smallest, 1e-3 * largest), 1.0)
    relative = norms / scale
    # The DCT's round-off is of the order of eps times the largest value over
    # the scale; a tail target below a hundred times that is never reached,
    # and the series would be tabulated for nothing.
    limit = np.maximum(tail, 1e2 * np.finfo(float).eps * (largest / scale))
    top = relative[(3 * m) // 4 :].sum(axis=0)
    if not np.all(top <= limit):
        return coefficients, False
    tails = np.cumsum(relative[::-1], axis=0)[::-1]  # tails[k] = sum_{j >= k}
    passing = np.all(tails <= limit, axis=1)
    keep = int(np.argmax(passing)) if passing.any() else len(passing)
    return coefficients[: max(keep, 1)], True
