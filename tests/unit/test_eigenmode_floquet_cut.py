r"""A refinement that crosses a Floquet order's cut, and the order table's top.

The term of a Floquet order is continued analytically on each side of its cut
$\mathrm{Re}\,k = k_c$ (the order opens there), so the iterates of a refinement
that move across the cut have evaluated two different operators. `refine`
restarts such a pair on the band it ended in, and keeps it when that band still
has it with no more crossing; a root that keeps crossing sits on the cut and is
dropped, with a warning. The tests drive `refine` with a scripted operator (the
sequence of iterates is the thing under test, not a mesh) and the search's
selection with a constructed `Refined`.
"""

import types

import numpy as np
import pytest

from gfem._eigen.operator import EigenOperator, LowRank
from gfem._eigen.refine import Refined, refine
from gfem._eigen.search import ModeSearch
from gfem._linalg.layout import ONE_PROCESS

CUT = (((0, 0), "TE"), 2.0)


class _Scripted:
    """An operator whose Rayleigh iterates are a given sequence, then a fixed point."""

    free = np.ones(3, dtype=bool)
    layout = ONE_PROCESS
    general = False
    nonpolynomial = ()

    def __init__(self, iterates, cuts):
        self.iterates = list(iterates)
        self.cuts = list(cuts)
        self.crossings = 0

    def rayleigh(self, x, k, left=None):  # noqa: ARG002
        return self.iterates.pop(0) if len(self.iterates) > 1 else self.iterates[0]

    def backward_error(self, k, x, transpose=False):  # noqa: ARG002
        # error 1e-6 |k - 2.5| is under the tolerance 1e-12 once the iterate is
        # within 1e-6 of the fixed point 2.5
        return abs(k - 2.5) * 1e-6

    def apply(self, k, x, transpose=False):  # noqa: ARG002
        return x

    def solve(self, x, transpose=False):  # noqa: ARG002
        return 0 * x

    def reshift(self, k):
        pass

    def crossing(self, first, last):  # noqa: ARG002
        self.crossings += 1
        return self.cuts.pop(0) if self.cuts else self.cuts_after

    cuts_after = None


def _refine(op):
    return refine(op, 1.0 + 0j, np.ones(3), tolerance=1e-12, max_iterations=5)


def test_a_pair_that_ended_across_a_cut_is_kept_when_its_own_band_has_it():
    # the iterates leave one side (2.0 < k_c) and converge on the other
    # (2.5 > k_c): the restart at the pair sees no more crossing
    op = _Scripted([2.0 + 0j, 2.5 + 0j], [CUT, None])
    mode = _refine(op)
    assert mode.converged
    assert mode.cut is None
    assert op.crossings == 2


def test_a_pair_that_keeps_crossing_is_flagged_with_its_cut():
    op = _Scripted([2.0 + 0j, 2.5 + 0j], [CUT])
    op.cuts_after = CUT
    mode = _refine(op)
    assert mode.converged
    assert mode.cut == CUT


def test_a_refinement_that_stays_on_one_band_never_restarts():
    op = _Scripted([2.4 + 0j, 2.5 + 0j], [])
    mode = _refine(op)
    assert mode.cut is None
    assert op.crossings == 1


def _search():
    return ModeSearch(
        n_modes=1,
        target=1.0,
        eigen_tolerance=1e-12,
        max_refine_iterations=5,
        cluster_rtol=1e-6,
        laws=False,
        eigen_solver=None,  # ty: ignore[invalid-argument-type]
        crowding=lambda: None,
    )


def test_the_selection_drops_a_flagged_root_once_and_records_it():
    op = types.SimpleNamespace(crossed=[])
    flagged = Refined(2.5 + 0.1j, np.ones(3), 1e-13, 1, True, cut=CUT)
    clean = Refined(2.5 + 0.1j, np.ones(3), 1e-13, 1, True)
    search = _search()
    assert search._crossed(op, flagged)
    assert search._crossed(op, flagged)  # a twin of the same root: one record
    assert not search._crossed(op, clean)
    assert op.crossed == [(2.5 + 0.1j, *CUT)]


class _Source:
    """A Floquet source with two columns: cuts at 1 and 3 per file unit."""

    orders = ((0, 0), (1, 0))
    _kc = np.array([1.0, 3.0])

    def sheet(self, k):
        return np.where(self._kc < k.real, 1.0, -1.0)

    def cut(self, column):
        return float(self._kc[column])


def test_the_operator_names_the_first_cut_between_two_iterates():
    op = object.__new__(EigenOperator)
    free = np.ones(2, dtype=bool)
    face = LowRank("face", _Source(), free)  # ty: ignore[invalid-argument-type]
    object.__setattr__(op, "low_rank", (face,))
    assert op.crossing(0.5 + 0j, 0.9 + 0j) is None
    assert op.crossing(0.5 + 0j, 2.0 + 0j) == ((0, 0), 1.0)
    # both cuts lie between: the first column is named
    assert op.crossing(0.5 + 1j, 4.0 + 0j) == ((0, 0), 1.0)
    assert op.crossing(2.0 + 0j, 4.0 + 0j) == ((1, 0), 3.0)
    assert [s.tolist() for s in op.sheets(2.0 + 0j)] == [[1.0, -1.0]]


def test_without_a_floquet_surface_the_operator_has_no_cut():
    op = object.__new__(EigenOperator)
    object.__setattr__(op, "low_rank", ())
    assert op.crossing(0.5 + 0j, 4.0 + 0j) is None
    assert op.sheets(1.0 + 0j) == ()


@pytest.mark.parametrize("sigma", [1.0, 3.5e14])
def test_the_order_table_reaches_a_quarter_above_the_target(sigma):
    from gfem._eigen.search import cover_top

    # a strip of height h = sigma / (2 Q_floor), Q_floor = 2, above the target
    assert cover_top(sigma) == pytest.approx(1.25 * sigma, rel=1e-15)
