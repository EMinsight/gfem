"""Residual inverse iteration (Neumaier 1985) on the shift factorization.

Each step takes ``k`` from the two-sided Rayleigh functional
``x^T T(k) x = 0`` (``T`` is complex symmetric, so the left eigenvector is
``x`` unconjugated) and corrects ``x <- x - T(sigma)^-1 T(k) x``, reusing
the ``T(sigma)`` factorization of the shift-invert Arnoldi. It stops when
the backward error reaches the eigen tolerance.

The error contracts by about ``|k - sigma| / |k' - sigma|`` per step (``k'``
the next eigenvalue). When it contracts by less than 2x over two steps, the
operator is refactorized at the current ``k`` (complex: a low-Q mode is far
from any real shift), at most `MAX_SHIFTS` times per mode; the iteration
then converges like Rayleigh quotient iteration. A pair that converges on
its shift, but too slowly to meet the tolerance in the steps left, is
refactorized at its ``k`` too, past `MAX_SHIFTS` (`_misses`).

A general ``T`` (a Bloch wave vector, `EigenOperator.general`) is refined
two-sided: a left vector ``y`` (``T(k)^T y = 0``), started at ``conj(x)``
(exact for a lossless, undamped cell), takes the same steps on the transposed
system, ``y <- y - T(sigma)^-T T(k)^T y`` on the same factorization; ``k``
comes from ``y^T T(k) x = 0``, second order in both errors, and a pair
converges when both backward errors meet the tolerance.

The vectors are state columns: their norms are the layout's
(`gfem._linalg.layout.DofLayout.state_norm`), over owned DOFs under ranks.

For a polynomial ``T`` an Arnoldi pair usually meets the tolerance at once
(step 0 is only the Rayleigh functional, which sharpens ``k`` to second
order in the eigenvector's error); the iteration repairs the pairs that the
divergence-free projection (exact only without boundary damping) or an
early stop of the seed solve left short.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from gfem._eigen.operator import EigenOperator
from gfem._engine.port_term import PortTermRefusalError

__all__ = ["MAX_SHIFTS", "Refined", "refine"]

#: Refactorizations allowed per refined mode.
MAX_SHIFTS = 3
#: A seed of a frozen (nonpolynomial) operator this close to an eigenpair
#: (backward error) has a Ritz value accurate enough to refactorize at; a
#: rougher one is refined on the current shift, which pulls it to the mode
#: nearest that shift. A polynomial operator's Ritz values are its own, so
#: its seeds are always refactorized at.
TRUSTED = 1e-6
#: A slowly converging pair is refactorized at its ``k`` (past `MAX_SHIFTS`)
#: only once its backward error is this fraction of its first one on the
#: current shift: each such refactorization needs a tenfold fall on the last
#: shift, so a seed that wanders, its error not falling, takes none.
_CONVERGING = 0.1


@dataclasses.dataclass(frozen=True)
class Refined:
    """A refined eigenpair.

    Attributes:
        k: Wavenumber per file unit.
        x: Eigenvector (unit 2-norm).
        error: Its backward error (the larger of ``x``'s and ``y``'s).
        iterations: Correction steps taken.
        converged: Whether ``error`` met the tolerance.
        y: The left eigenvector (unit 2-norm) of a general operator,
            ``None`` when complex symmetric (the left vector is ``x``).
        refusal: The wave port term's refusal that stopped the refinement
            (the seed is lost: ``converged`` is False and the pair is the
            best seen before it), ``None`` otherwise.
        cut: ``((order, polarization), k_c)`` of a Floquet order whose cut
            the iterates crossed between the first and the pair returned
            (`EigenOperator.crossing`), ``None`` otherwise.
    """

    k: complex
    x: np.ndarray
    error: float
    iterations: int
    converged: bool
    y: np.ndarray | None = None
    refusal: PortTermRefusalError | None = None
    cut: tuple[tuple[Any, str], float] | None = None


def refine(
    op: EigenOperator,
    k: complex,
    x: np.ndarray,
    *,
    tolerance: float,
    max_iterations: int,
    reshift: bool = True,
    reshift_first: bool = False,
    _again: bool = True,
) -> Refined:
    """Refine the pair ``(k, x)`` to backward error ``tolerance``.

    ``reshift_first``: refactorize at ``k`` before the first correction
    step (the current shift is nearer another mode than this one), unless
    the operator is nonpolynomial and the seed's backward error is above
    `TRUSTED`.

    Returns the best pair seen (``converged`` False if it misses the
    tolerance after ``max_iterations`` steps, or if the wave port term
    refuses an iterate: a lost seed, ``refusal`` set). With ``reshift`` False the
    operator is never refactorized.
    """
    # the eigenvector lives on the free DOFs: weight on the fixed ones would
    # hide the residual from the backward error (corrections never touch it)
    x = np.where(op.free, x, 0)
    norm = op.layout.state_norm
    x = x / norm(x)
    y = np.conj(x) if op.general else None
    best: Refined | None = None
    history: list[float] = []
    shifts = 0
    first: complex | None = None
    try:
        for step in range(max_iterations + 1):
            k = op.rayleigh(x, k, left=y)
            first = k if first is None else first
            error = op.backward_error(k, x)
            if y is not None:
                error = max(error, op.backward_error(k, y, transpose=True))
            history.append(error)
            if best is None or error < best.error:
                best = Refined(k, x, error, step, error <= tolerance, y)
            if error <= tolerance or step == max_iterations:
                break
            stalled = len(history) >= 3 and history[-1] > 0.5 * history[-3]
            rough = bool(op.nonpolynomial) and error > TRUSTED
            trusted = reshift_first and step == 0 and not rough
            slow = _misses(history, tolerance, max_iterations - step)
            if reshift and (trusted or (stalled and shifts < MAX_SHIFTS) or slow):
                op.reshift(k)
                shifts += 1
                history.clear()
            x = x - op.solve(op.apply(k, x))
            x = x / norm(x)
            if y is not None:
                y = y - op.solve(op.apply(k, y, transpose=True), transpose=True)
                y = y / norm(y)
    except PortTermRefusalError as refusal:
        # an iterate left the range where the port term follows its mode: the
        # seed is lost, with the best pair seen (or the seed itself)
        if best is None:
            best = Refined(k, x, math.inf, 0, False, y)
        return dataclasses.replace(best, converged=False, refusal=refusal)
    if best is None or first is None:  # pragma: no cover - the loop runs at least once
        raise RuntimeError("No refinement step ran.")
    cut = op.crossing(first, best.k)
    if cut is None:
        return best
    # The iterates moved across a Floquet order's cut (the term's sheet follows
    # Re k), so the pair is a root of the band it ended in only if that band's
    # operator, with no more crossing, still has it: restart at the pair. One
    # that sits on the cut itself keeps crossing, and is flagged.
    if _again and best.converged:
        restart = refine(
            op,
            best.k,
            best.x,
            tolerance=tolerance,
            max_iterations=max_iterations,
            reshift=reshift,
            _again=False,
        )
        if restart.converged and restart.cut is None:
            return restart
    return dataclasses.replace(best, cut=cut)


def _misses(history: list[float], tolerance: float, steps: int) -> bool:
    r"""Whether a converging pair misses ``tolerance`` in its ``steps`` left.

    ``history`` holds the backward errors on the current shift. Residual
    inverse iteration contracts the error by a steady
    :math:`\rho = |k - \sigma| / |k' - \sigma|` per step, read off the last
    two steps as :math:`\rho = \sqrt{e_n / e_{n-2}}`; reaching the
    tolerance :math:`\tau` takes :math:`\log(\tau / e_n) / \log \rho` more
    steps. A low-Q mode whose shift was set while its seed was still rough
    contracts by 0.6 to 0.7 a step (measured on a second-order absorbing
    wall): about 45 steps from :math:`10^{-3}` to :math:`10^{-10}`, as many as
    the refinement allows, so round-off decided whether it converged. A
    refactorization at its ``k``, accurate to second order in the vector's
    error, makes :math:`|k - \sigma|` and so :math:`\rho` small. Only a pair
    whose error has fallen to `_CONVERGING` of its first on this shift
    counts: a stall is the stall rule's.
    """
    if len(history) < 3 or history[-1] > _CONVERGING * history[0]:
        return False
    rate = math.sqrt(history[-1] / history[-3])
    if not 0 < rate < 1:
        return False
    return math.log(tolerance / history[-1]) / math.log(rate) > steps
