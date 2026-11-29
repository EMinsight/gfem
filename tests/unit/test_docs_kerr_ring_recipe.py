"""The Kerr ring bistability recipe runs and prints what the page shows.

docs/recipes/kerr-ring-bistability.md runs nothing at docs build time. This
runs its blocks in order on the repository's own docs/recipes/kerr_ring.py (the
page downloads it) and checks the printed numbers: the ring's resonance and
loaded Q, two turning points inside the requested powers, the ramps' states
differing inside the loop and equal outside it, and the three states of the
middle power ordered by transmission.

The mesh is built by netgen on one thread, so the numbers reproduce from run to
run. Across platforms the factorizations differ at round-off, which a fitted
width and a continuation amplify to a few 1e-4 at most; every bound below is the
measured value with a margin far above that, set by the quantity's meaning.
"""

import docs_pages as dp
import numpy as np
import pytest

pytestmark = (
    pytest.mark.slow
)  # a minute and a half: a continuation trace of ~270 factorizations

PAGE = dp.DOCS / "recipes" / "kerr-ring-bistability.md"
POWERS = np.linspace(3.1e6, 6.3e6, 17)  # the page's requested powers, W/m
#: Measured on the page's mesh: the resonance (nm), the loaded Q and the turning
#: points (W/m).
RESONANCE, Q = 1526.36, 7477.0
LOW, HIGH = 3.308e6, 5.984e6


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("kerr_ring_bistability")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(workdir))  # a script imports from its folder
        examples = dp.run_page(PAGE, workdir)
    return examples, workdir


def _lines(ran, section: str) -> list[np.ndarray]:
    examples, _ = ran
    (example,) = [e for e in examples if e.section == section and e.printed.strip()]
    return [dp.numbers(line) for line in example.printed.splitlines()]


def test_every_output_block_is_what_the_code_prints(ran):
    assert not dp.output_problems(ran[0]), "\n".join(dp.output_problems(ran[0]))


def test_the_resonance_and_its_quality_factor(ran):
    resonance, width = _lines(ran, "The ring and its resonance")
    # The dip sits where a wide scan put it, to a quarter of its 0.2 nm width
    # (the fit's own noise on 41 points is a few percent of the width).
    assert resonance[0] == pytest.approx(RESONANCE, abs=0.05)
    assert 0.0 < resonance[1] < 1.0
    # The width and Q of a fitted Lorentzian move by a few percent with the
    # mesh's last digits; 15 % keeps the claim "a Q of several thousand".
    assert width[-1] == pytest.approx(Q, rel=0.15)


def test_two_turning_points_inside_the_requested_powers(ran):
    points, inside, _ = _lines(ran, "Drive through the loop")
    low, high = points
    # The continuation sets the folds to 1e-4 or better; the drive follows the
    # fitted resonance and width (few percent, above), and the turning power
    # scales as about the detuning cubed over that, so 5 % is the stated bound.
    assert low == pytest.approx(LOW, rel=5e-2)
    assert high == pytest.approx(HIGH, rel=5e-2)
    assert POWERS[0] < low < high < POWERS[-1]
    assert inside[0] == np.count_nonzero((low < POWERS) & (high > POWERS))
    assert inside[1] == POWERS.size


def test_the_ramps_differ_inside_the_loop_and_agree_outside_it(ran):
    *_, gap = _lines(ran, "Drive through the loop")
    # Inside, the two states are two branches: the printed smallest difference
    # in T is 0.120 and the figure's branches are 0.1 apart. Outside the ramps
    # are one state read twice: the difference is 0 to the printed digit, and
    # 1e-9 is the solver's linear-solve tolerance.
    assert gap[0] > 0.05
    assert gap[1] <= 1e-9


def test_three_states_at_one_power_are_ordered_and_bounded(ran):
    lines = _lines(ran, "Two states at one power")
    transmissions = [line[-1] for line in lines[:3]]
    assert transmissions[0] > transmissions[1] > transmissions[2] > 0
    for line in lines[3:5]:
        assert 0 <= line[-1] <= 100  # percent of the input, as printed
    # The printed watts are 4.5e6 W/m times the 0.22 um film; two digits shown
    # (half a unit is 0.5 % of 0.99).
    assert lines[5][-2] == pytest.approx(4.5e6 * 0.22e-6, rel=1e-2)


def test_the_figure_is_written(ran):
    _, workdir = ran
    figure = workdir / "kerr_ring_bistability.png"
    assert figure.stat().st_size > 1000
