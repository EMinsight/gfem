r"""`gfem.Radiation` on a slab with a temperature-dependent conductivity.

The slab (100 mm long along z, a 10 mm square cross-section, insulated sides)
is held at $T_b$ on its bottom and radiates from its top to an enclosure at
$T_\infty$, with $k = k_0 (T/T_0)^a$. The Kirchhoff transform

    U(T) = k_0 T_0 (T / T_0)^{a + 1} / (a + 1),    dU/dT = k,

makes $U$ linear in z, and the radiating end satisfies

    U(T_b) - U(T_L) = L \epsilon \sigma (T_L^4 - T_\infty^4),

whose root $T_L$ (brentq) gives the exact temperature $U^{-1}(U(T_b) - (U(T_b) -
U(T_L)) z / L)$ at every height. A mesh refined along z alone is enough: the
solution does not depend on x and y, and a column of one cell holds it exactly
in-plane.
"""

import itertools

import numpy as np
import pytest
import scipy.constants
import scipy.optimize
import structured_meshes as sm

import gfem

pytestmark = pytest.mark.verification

SIGMA = scipy.constants.Stefan_Boltzmann
MM = 1e-3
LENGTH = 0.1  # m
K0, T0, EXPONENT = 1.0, 300.0, -1.3
T_B, T_INF, EMISSIVITY = 600.0, 300.0, 0.9
LAW = gfem.TemperatureLaw.power(K0, EXPONENT, reference_temperature=T0)


def _transform(t):
    return K0 * T0 / (EXPONENT + 1) * (t / T0) ** (EXPONENT + 1)


def _exact(z):
    """The exact temperature at heights ``z`` (m)."""

    def balance(t_l):
        return (
            _transform(T_B)
            - _transform(t_l)
            - LENGTH * EMISSIVITY * SIGMA * (t_l**4 - T_INF**4)
        )

    t_l = scipy.optimize.brentq(balance, T_INF, T_B, xtol=1e-13, rtol=1e-15)
    u = _transform(T_B) + (_transform(t_l) - _transform(T_B)) * z / LENGTH
    return T0 * (u * (EXPONENT + 1) / (K0 * T0)) ** (1 / (EXPONENT + 1))


def _error(tmp_path, cells, order):
    mesh = gfem.Mesh.from_gmsh(
        sm.write_msh22(
            tmp_path / f"slab{cells}.msh",
            sm.plate(10.0, 10.0, (("bar", LENGTH / MM),), (1, 1, cells)),
        ),
        length_unit="mm",
    )
    model = gfem.Model(
        mesh,
        materials={"bar": gfem.Material(eps_r=1.0, thermal_conductivity=LAW)},
        boundaries=[
            gfem.FixedTemperature("bottom", temperature=T_B),
            gfem.Radiation("top", emissivity=EMISSIVITY, ambient=T_INF),
        ],
    )
    result = gfem.solve(
        model,
        gfem.SteadyThermal(),
        options=gfem.SolverOptions(order=order, linear_solver="direct", threads=1),
    )
    # the root-mean-square error at 5 points inside every layer (the error of
    # the interpolant is largest between the nodes; the nodal values of a 1D
    # solve are superconvergent, so the nodes alone would measure the quadrature)
    layer = LENGTH / cells
    inside = (np.arange(5) + 0.5) / 5
    z = (np.arange(cells)[:, None] + inside[None, :]).ravel() * layer
    points = np.stack([np.full_like(z, 5 * MM), np.full_like(z, 5 * MM), z], axis=1)
    error = np.asarray(result.temperature.at(points)) - _exact(z)
    return float(np.sqrt(np.mean(error**2)))


def _rates(errors):
    return [float(np.log2(a / b)) for a, b in itertools.pairwise(errors)]


# Measured on 4, 8, 16, 32, 64 cells, with $k_0 = 1$, $a = -1.3$ (so the profile is
# no polynomial), $T_b = 600$ K, $T_\infty = 300$ K, $\epsilon = 0.9$:
#   order 1: rms error 0.556, 0.139, 0.0346, 0.00864, 0.00216 K; rates 2.0044,
#     2.0029, 2.0009, 2.0002 (the asymptote is 2);
#   order 2: 4.3e-3, 3.9e-4, 3.7e-5, 4.3e-6, 5.4e-7 K; rates 3.48, 3.37, 3.13,
#     2.97 (the order-2 error approaches its asymptote 3 from above).
# Order 1: every rate within 0.05 of 2. Order 2: the last two rates within [2.9,
# 3.25] and [2.9, 3.1]; the round-off floor (1e-12 K) is far below the finest error.
def test_a_radiating_kirchhoff_slab_converges_at_order_1_rate_2(tmp_path):
    errors = [_error(tmp_path, n, 1) for n in (4, 8, 16, 32, 64)]
    assert all(1.95 <= r <= 2.05 for r in _rates(errors)), errors


def test_a_radiating_kirchhoff_slab_converges_at_order_2_rate_3(tmp_path):
    errors = [_error(tmp_path, n, 2) for n in (4, 8, 16, 32, 64)]
    rates = _rates(errors)
    assert 2.9 <= rates[-2] <= 3.25, errors
    assert 2.9 <= rates[-1] <= 3.1, errors
