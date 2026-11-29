"""The exact Kerr slab reference: its linear limit is the loaded line's closed form."""

import math

import numpy as np
import pytest
from kerr_slab import Slab
from loaded_line import EPS, LENGTH, SECTION, loaded_line
from scipy.constants import c

#: The ports sit at the line's ends, 10 mm of feed from the section.
FEED = (SECTION[0] * 1e-3, (LENGTH - SECTION[1]) * 1e-3)


def line_slab(frequency, **kerr):
    """The loaded line's section as a slab, SI units."""
    return Slab(
        wavelength=c / frequency,
        thickness=(SECTION[1] - SECTION[0]) * 1e-3,
        eps_l=EPS,
        **kerr,
    )


@pytest.mark.parametrize("frequency", [5e9, 8e9])
def test_linear_slab_is_the_loaded_line_to_integration_error(frequency):
    # The ODE runs at rtol 1e-13 and the closed form is a 4x4 solve, so the two
    # differ by a few 1e-14 (measured 4e-14 to 7e-14); 1e-12 is 15x that.
    slab = line_slab(frequency)
    state = slab.from_transmitted(1.0)
    s11, s21 = slab.ports(state, *FEED)
    expected = loaded_line(frequency, "Ez")
    np.testing.assert_allclose([s11, s21], expected, atol=1e-12, rtol=0)


def test_bistable_slab_has_the_two_reference_turning_points():
    # The reference values come from this oracle at rtol 1e-13, which moves the
    # input intensity by 3e-13 relative (rtol 1e-12 against 1e-13); the root
    # polish is at 1e-15, so 1e-9 is a wide margin and still far below the
    # engine's discretization error.
    n2 = 6e-3
    slab = Slab(
        wavelength=c / 4.45e9,
        thickness=(SECTION[1] - SECTION[0]) * 1e-3,
        eps_l=40.0,
        n2=n2,
    )
    points = slab.turning_points(math.sqrt(0.2 / n2), samples=30)
    powers = sorted(n2 * p["I_in"] for p in points)
    np.testing.assert_allclose(
        powers, [0.0843345582149, 0.107098450729], rtol=1e-9, atol=0
    )
