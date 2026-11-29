r"""`gfem.KerrDriven` on the 3D slab line against the exact Kerr slab.

The line of ``docs/tutorials/data/line.msh`` (40 mm long, 6 x 1 mm, PEC top
and bottom, lumped ports at the TEM impedance) with a 20 mm design section of
:math:`\varepsilon_r = 10` and :math:`n_2 = 10^{-8}` m^2/W, at 5 GHz and order
2. The section is uniform across the line, so the field is the TEM mode of a
three-part line and its nonlinear response is the exact slab of
``tests/kerr_slab.py`` at the intensity :math:`P/(6\\times10^{-6}\\ \\mathrm{m^2})`.
At 1 and 3 W the transmission drops by 1.3 % and 2.9 %.
"""

import math
from pathlib import Path

import numpy as np
import pytest
from kerr_slab import Slab
from loaded_line import WIDTH, loaded_line
from scipy.constants import c, epsilon_0, mu_0

import gfem

DATA = Path(__file__).parents[2] / "docs" / "tutorials" / "data"
FREQUENCY = 5e9
N2 = 1e-8
POWERS = [1.0, 3.0]
AREA = 6e-3 * 1e-3  # m^2: the line's cross-section
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct", threads=1)


def line_model(mesh, **kerr):
    z_line = math.sqrt(mu_0 / epsilon_0) / WIDTH
    return gfem.Model(
        mesh,
        materials={
            "feed": gfem.Material(),
            "design": gfem.Material(eps_r=10.0, **kerr),
        },
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z", impedance=z_line),
            gfem.LumpedPort("p2", "port2", "+z", impedance=z_line),
        ],
    )


@pytest.fixture(scope="module")
def mesh():
    return gfem.Mesh.from_gmsh(DATA / "line.msh", length_unit="mm")


@pytest.fixture(scope="module")
def solved(mesh):
    problem = gfem.KerrDriven(FREQUENCY, incident_power=POWERS, excite="p1")
    return gfem.solve(line_model(mesh, nonlinear_index=N2), problem, options=OPTIONS)


@pytest.fixture(scope="module")
def linear_error(mesh):
    # the mesh's error of the linear transmission against the closed form of the
    # three-part line: the scale of the discretization error of the field
    s = gfem.solve(
        line_model(mesh), gfem.Driven((FREQUENCY,), excite="p1"), options=OPTIONS
    ).s
    _, s21 = loaded_line(FREQUENCY, "Ez")
    return abs(abs(s["p2", "p1"][0]) ** 2 - abs(s21) ** 2)


def test_the_response_follows_the_exact_slab(solved, linear_error):
    # The linear mesh error is 3.7e-6 on T (measured); the Kerr state is the same
    # field bent by 1-3 %, so its discretization error is that of the linear one
    # (measured 3.8e-6 at 1 W and at 3 W): the gate is twice the linear error.
    slab = Slab(c / FREQUENCY, 20e-3, 10.0, n2=N2)
    assert linear_error > 1e-7  # the gate is not a vacuous one
    for k, power in enumerate(POWERS):
        # the curve is monotone here: a coarse grid finds the root
        (exact,) = slab.at_input(power / AREA, samples=40)
        t = abs(solved.port_wave("p2")[k]) ** 2 / power
        r = abs(solved.port_wave("p1")[k]) ** 2 / power
        assert abs(t - exact["T"]) <= 2 * linear_error
        assert abs(r - exact["R"]) <= 2 * linear_error
        # the shift is the effect under test: it is far above the gate
        assert abs(exact["T"] - abs(loaded_line(FREQUENCY, "Ez")[1]) ** 2) > 3e-3


def test_the_lossless_balance_closes(solved):
    # Reflected plus transmitted power equals the incident power to the Newton
    # update tolerance (1e-10 relative) and the direct solve's residual: measured
    # 3.5e-12 relative; the gate is 1e-9.
    for k, power in enumerate(POWERS):
        out = abs(solved.port_wave("p1")[k]) ** 2 + abs(solved.port_wave("p2")[k]) ** 2
        assert out == pytest.approx(power, rel=1e-9, abs=0)


def test_the_curve_has_no_turning_point_and_the_ramps_agree(solved):
    assert len(solved.turning_points) == 0
    up, down = np.asarray(solved.port_waves[0]), np.asarray(solved.port_waves[1])
    # one state: both ramps polish the same crossing from the same curve point
    assert np.max(np.abs(up - down)) <= 1e-10
