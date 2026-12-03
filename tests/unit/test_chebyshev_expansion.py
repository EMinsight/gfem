r"""The Chebyshev expansion of a function of ω over a grid (`gfem._sweep.chebyshev`).

The analytic family :math:`g(\omega) = e^{i a\xi(\omega)} v` has the
Chebyshev coefficients :math:`2 i^k J_k(a) v` (:math:`\xi` the band
coordinate), so its length and its truncation are known in closed form.
"""

import numpy as np
import pytest

from gfem._sweep.chebyshev import expand

#: Phase spread over the band (rad): about a = 6 needs ~20 terms at 1e-6.
A = 6.0
LO, HI = 1.0e9, 3.0e9
TAIL = 1e-6
#: Two columns of three entries with different phase rates and amplitudes.
RATES = np.array([[1.0, 0.5], [0.7, -1.0], [0.2, 0.9]])
AMPLITUDES = np.array([[1.0, 2.0], [0.5, 1.5], [2.0, 1.0]])


def _g(omega):
    xi = (2 * omega - LO - HI) / (HI - LO)
    return AMPLITUDES * np.exp(1j * A * RATES * xi)


def test_an_analytic_family_recovers_to_the_tail_target():
    calls = []

    def f(omega):
        calls.append(omega)
        return _g(omega)

    grid = np.linspace(LO, HI, 200)
    series = expand(f, grid, TAIL)
    assert not series.tabulated
    # the band's grid points are not the nodes: only the doubling's are called
    assert series.nodes == len(calls) < len(grid)
    # the chop keeps sum_{k >= m} ||c_k|| <= TAIL * min_j ||g(omega_j)||, the
    # pointwise truncation bound; the aliasing of the coefficients beyond the
    # converged length (Bessel J_k(a) < 1e-12 past k = 28 for a = 6) and the
    # round-off of the transform (~ 1e-15) add far less than half of it, so
    # twice the target bounds the error per column
    floor = np.linalg.norm(AMPLITUDES, axis=0)  # |g| is constant in omega
    fine = np.linspace(LO, HI, 301)
    for omega in fine:
        error = np.linalg.norm(series.at(omega) - _g(omega), axis=0)
        assert np.all(error <= 2 * TAIL * floor)
    # the length stays within the closed-form bound m <= a + 2 a^(1/3) l^(2/3)
    # + l/2 + 1 for the largest phase spread a = 6 and l = log10(1/tail) = 6
    assert len(series.coefficients) <= 6 + 2 * 6 ** (1 / 3) * 6 ** (2 / 3) + 3 + 1


def test_a_doubling_keeps_its_nodes():
    calls = []

    def f(omega):
        calls.append(omega)
        return _g(omega)

    series = expand(f, np.linspace(LO, HI, 1000), TAIL)
    # nodes are 2^L + 1 on the final level: nothing was evaluated twice (the
    # nodes are cosines of the same angles, so a repeat would be bit-identical)
    assert len(set(calls)) == len(calls) == series.nodes
    assert series.nodes - 1 in {2**level for level in range(2, 10)}


def test_the_tabulation_is_exact_at_the_grid_when_the_nodes_would_not_fit():
    grid = np.linspace(LO, HI, 17)  # 17 nodes fit, but a = 6 needs 33
    calls = []

    def f(omega):
        calls.append(omega)
        return _g(omega)

    series = expand(f, grid[::-1], TAIL)  # any order
    assert series.tabulated
    # the doubling stopped before a level that would exceed the grid: at most
    # 17 nodes, then one evaluation per grid frequency
    assert len(calls) <= 2 * len(grid)
    assert len(series.coefficients) == len(grid)
    for omega in grid:
        # one-hot weights: 1 * v and 0 * v and sums with exact zeros are exact
        np.testing.assert_array_equal(series.at(omega), _g(omega))
    with pytest.raises(ValueError, match="grid only"):
        series.at(0.5 * (grid[3] + grid[4]))


def test_a_grid_shorter_than_the_first_level_is_tabulated_at_once():
    calls = []

    def f(omega):
        calls.append(omega)
        return _g(omega)

    series = expand(f, np.linspace(LO, HI, 4), TAIL)
    assert series.tabulated
    assert len(calls) == 4 == series.nodes


def test_a_constant_function_has_one_term():
    series = expand(
        lambda _omega: np.ones((3, 2)) * (1 + 2j), np.linspace(LO, HI, 50), TAIL
    )
    assert len(series.coefficients) == 1
    np.testing.assert_allclose(series.at(0.5 * (LO + HI)), (1 + 2j) * np.ones((3, 2)))


def test_a_column_that_vanishes_is_measured_against_one():
    def f(omega):
        out = _g(omega)
        out[:, 1] = 0.0
        return out

    series = expand(f, np.linspace(LO, HI, 200), TAIL)
    assert not series.tabulated
    np.testing.assert_array_equal(series.at(LO)[:, 1], 0.0)


def _dip(depth):
    """A column whose norm at the band's centre node is ``depth`` of its peak."""

    def f(omega):
        xi = (2 * omega - LO - HI) / (HI - LO)
        return (depth + xi**2) * np.exp(1j * A * xi) * np.ones((3, 1))

    return f


def test_a_column_that_dips_to_zero_at_a_node_is_measured_like_one_that_nearly_does():
    grid = np.linspace(LO, HI, 400)
    # the same rule on both sides of the exact zero: the two series have the
    # length of the rule's floor (a thousandth of the peak), not a length
    # that jumps with the smallest norm
    at_zero = expand(_dip(0.0), grid, TAIL)
    nearly = expand(_dip(1e-12), grid, TAIL)
    assert not at_zero.tabulated
    assert not nearly.tabulated
    assert len(at_zero.coefficients) == len(nearly.coefficients)
    # and the truncation is the target on that floor: tail * 1e-3 * peak,
    # the peak being the norm of the column at the band's ends (sqrt(3))
    peak = np.sqrt(3) * 1.0
    omega = np.linspace(LO, HI, 301)
    error = max(np.linalg.norm(at_zero.at(w) - _dip(0.0)(w)) for w in omega)
    assert error <= TAIL * 1e-3 * peak


def test_a_tail_below_the_transforms_round_off_still_converges():
    # the transform's round-off over M = 64 nodes is below 1e-15 per
    # coefficient, 16 coefficients in the top quarter: under the 1e2 eps
    # (2.2e-14) floor, so a target of 1e-16 is met at that floor, not never
    series = expand(_g, np.linspace(LO, HI, 400), 1e-16)
    assert not series.tabulated
    omega = 0.5 * (LO + 1.37 * LO)
    assert np.abs(series.at(omega) - _g(omega)).max() <= 1e-12
