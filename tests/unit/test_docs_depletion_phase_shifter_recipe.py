"""The depletion phase shifter recipe runs and prints what the page shows.

docs/recipes/depletion-phase-shifter.md runs nothing at docs build time. This
runs its blocks in order on the repository's own docs/recipes/pn_rib_section.py
(the page downloads it) and checks the printed numbers: the V_pi L lines follow
from the printed shifts, the index rises and the loss falls with the reverse
bias, the capacitance falls and its inverse square is linear in the bias, the
printed bandwidth is 1 / (2 pi R' C'), and the first-order shift agrees with the
mode re-solved with the carriers.
"""

import docs_pages as dp
import numpy as np
import pytest

pytestmark = pytest.mark.slow  # ~35 s: a 10 nm junction mesh and five biases

PAGE = dp.DOCS / "recipes" / "depletion-phase-shifter.md"
WAVELENGTH = 1.55e-6
VOLTS = np.array([0.0, -1.0, -2.0, -3.0, -4.0])


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("depletion_phase_shifter")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(workdir))  # a script imports from its folder
        return dp.run_page(PAGE, workdir)


def _example(ran, section: str) -> dp.Example:
    (example,) = [example for example in ran if example.section == section]
    return example


def _lines(ran, section: str) -> list[np.ndarray]:
    return [dp.numbers(line) for line in _example(ran, section).printed.splitlines()]


def test_every_output_block_is_what_the_code_prints(ran):
    assert not dp.output_problems(ran), "\n".join(dp.output_problems(ran))


def test_the_shift_rises_and_the_loss_falls_with_reverse_bias(ran):
    lines = _lines(ran, "The shift and $V_\\pi L$")
    n_eff = lines[0][-1]
    assert 2.5 < n_eff < 2.7
    rows = np.array([line[-3:] for line in lines[1:6]])  # V, dn_eff, loss
    np.testing.assert_array_equal(rows[:, 0], VOLTS)
    assert np.all(np.diff(rows[:, 1]) > 0)
    assert np.all(np.diff(rows[:, 2]) < 0)


def test_v_pi_l_follows_from_the_printed_shifts(ran):
    lines = _lines(ran, "The shift and $V_\\pi L$")
    shifts = np.array([line[-2] for line in lines[1:6]])
    for line, k in zip(lines[6:], (2, 4), strict=True):
        # lambda |dV| / (2 |dn|), V cm. The printed V_pi L has three digits
        # (half a unit in the last place is 0.005 / 1.44 = 3.5e-3) and dn four
        # (5e-4 at worst), so 5e-3 holds both.
        expected = 100 * WAVELENGTH * abs(VOLTS[k]) / (2 * abs(shifts[k]))
        assert line[-1] == pytest.approx(expected, rel=5e-3)
    # Reed et al. 2014 report 1.4 to 1.9 V cm for slightly different junctions.
    assert 1.2 < lines[6][-1] < 2.1
    assert 1.2 < lines[7][-1] < 2.1


def test_first_order_and_exact_agree(ran):
    first, exact = _lines(ran, "An exact check")
    # The first order drops O(|dn~| / n_eff) ~ 2e-4 of the shift (measured
    # 1e-4); 1e-3 is the recipe's stated agreement.
    assert exact[-2] == pytest.approx(first[-2], rel=1e-3)
    assert exact[-1] == pytest.approx(first[-1], rel=1e-3)


def test_capacitance_and_bandwidth(ran):
    lines = _lines(ran, "Capacitance, resistance and bandwidth")
    rows = np.array([line[-4:] for line in lines[:5]])  # V, C, R, f_RC
    c_nf, r_mohm, f_ghz = rows[:, 1], rows[:, 2], rows[:, 3]
    assert np.all(np.diff(c_nf) < 0)
    # 1/C^2 = 2 (V_bi - V) / (q eps N): a line in V once the junction is
    # depleted. The recipe prints the deviation from a fit (1.5 % measured);
    # 5 % is three times that and well above the three printed digits of C.
    inverse_square = 1 / c_nf[1:] ** 2
    fit = np.polyval(np.polyfit(VOLTS[1:], inverse_square, 1), VOLTS[1:])
    assert np.max(np.abs(inverse_square / fit - 1)) < 0.05
    assert lines[5][-2] < 5.0  # percent, as printed
    # f_RC = 1 / (2 pi R' C') in GHz from nF/m and mohm m: R' C' = 1e-12 s
    # per unit of the printed numbers, so 1e3 / (2 pi r c). f has two digits:
    # half a unit is 0.9 % at 55 GHz, plus 0.2 % from R' and C'; 2e-2 holds both.
    expected = 1e3 / (2 * np.pi * r_mohm * c_nf)
    np.testing.assert_allclose(f_ghz, expected, rtol=2e-2)
