"""The gate and scatter helpers of the launched measurement tests."""

import numpy as np
import pytest
from rank_gates import U, element_gate, gamma, round_off_gate, scattered_piece


def test_gamma_is_n_u_over_one_minus_n_u():
    # n u is exact in float for these n (u is a power of two), so one division
    # is the only rounding: a few ulp of the value
    for n in (1, 7, 1000):
        want = n * U / (1 - n * U)
        assert gamma(n) == pytest.approx(want, rel=4 * np.finfo(float).eps)
    assert gamma(0) == 0.0


def test_gamma_refuses_a_count_at_or_past_one_over_u():
    with pytest.raises(ValueError, match="n u < 1"):
        gamma(2**53)
    with pytest.raises(ValueError, match="n u < 1"):
        gamma(2**53 + 1)
    assert gamma(2**53 - 1) > 1.0


def test_the_gate_is_twice_gamma_of_the_summed_counts_times_the_bound():
    n, ranks, terms, bound = 1000, 4, 36, 2.5
    want = 2 * gamma(n + ranks + terms) * bound
    assert round_off_gate(n, ranks, terms, bound) == want
    each = element_gate(terms, np.array([1.0, 3.0]))
    np.testing.assert_array_equal(each, [2 * gamma(terms), 6 * gamma(terms)])


def test_a_scattered_piece_is_the_whole_at_its_numbers_then_zeros():
    whole = np.array([10.0, 11, 12, 13, 14]) + 1j
    piece = scattered_piece(whole, np.array([4, 0, 2]), 6)
    assert piece.dtype == whole.dtype
    # pure data movement: bitwise
    np.testing.assert_array_equal(piece[:3], whole[[4, 0, 2]])
    assert not piece[3:].any()
    assert piece.shape == (6,)
