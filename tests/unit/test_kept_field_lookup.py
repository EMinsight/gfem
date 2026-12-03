"""The kept-frequency lookup shared by the driven and piezoelectric results."""

from __future__ import annotations

import re

import pytest

from gfem.results import _kept_row

KEPT = ((1e9, "p1"), (1e9, "p2"), (2e9, "p1"))


def test_hit_within_relative_tolerance():
    assert _kept_row(KEPT, 1e9 * (1 + 5e-10), "p2", problem="Driven") == 1
    assert _kept_row(KEPT, 2e9, "p1", problem="Driven") == 2


def test_first_matching_row_wins():
    kept = ((1e9, "p1"), (1e9, "p1"))
    assert _kept_row(kept, 1e9, "p1", problem="Driven") == 0


@pytest.mark.parametrize("column", ["p1", "p3"])
def test_miss_lists_kept_frequencies(column):
    # 2e-9 relative is beyond rel_tol=1e-9; a wrong column misses too
    frequency = 1e9 * (1 + 2e-9) if column == "p1" else 2e9
    with pytest.raises(ValueError) as err:
        _kept_row(KEPT, frequency, column, problem="Piezoelectric")
    assert str(err.value) == (
        f"No field kept at {frequency:g} Hz; the kept frequencies are "
        "1e+09, 2e+09 Hz (Piezoelectric.keep_fields)."
    )


def test_wrong_column_at_kept_frequency():
    with pytest.raises(ValueError, match=re.escape("No field kept at 2e+09 Hz")):
        _kept_row(KEPT, 2e9, "p2", problem="Driven")


@pytest.mark.parametrize("problem", ["Driven", "Piezoelectric"])
def test_empty_refused(problem):
    with pytest.raises(ValueError) as err:
        _kept_row((), 1e9, "p1", problem=problem)
    assert str(err.value) == (
        f"This result keeps no fields: solve with {problem}(..., "
        "keep_fields=True) or keep_fields=[frequencies] to keep them."
    )
