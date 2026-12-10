r"""Capacitance per metre of a 2D mesh against the closed forms.

A two-layer parallel plate has an exactly linear potential in each layer, so
it is a round-off check; a coaxial line has the logarithmic closed form
$C' = 2\pi\varepsilon_0 / \sum_k \ln(r_k/r_{k-1})/\varepsilon_k$ and the meshes'
straight chords set its discretization error. The meshes are structured and written
without gmsh (`capacitor2d`).
"""

import math

import numpy as np
import pytest
from capacitor2d import write_coax, write_plate
from scipy.constants import epsilon_0

import gfem

WIDTH, THICKNESSES, EPS = 4.0, (0.5, 0.25), (3.9, 7.5)
A, C_MID, B = 0.5, 1.0, 2.0
EPS_COAX = (2.0, 5.0)
LAYERS = (("d1", C_MID), ("d2", B))


def _plate(tmp_path, unit="nm"):
    mesh = gfem.Mesh.from_gmsh(write_plate(tmp_path / "plate.msh"), length_unit=unit)
    return gfem.Model(
        mesh,
        materials={f"layer{k}": gfem.Material(eps_r=e) for k, e in enumerate(EPS)},
    )


def _coax(tmp_path, n, unit="mm", *, n_theta=None):
    path = write_coax(
        tmp_path / f"coax{n}.msh", A, B, n, n_theta or 8 * n, layers=LAYERS
    )
    mesh = gfem.Mesh.from_gmsh(path, length_unit=unit)
    return gfem.Model(
        mesh,
        materials={
            name: gfem.Material(eps_r=e)
            for (name, _), e in zip(LAYERS, EPS_COAX, strict=True)
        },
    )


PLATE_PROBLEM = gfem.Electrostatic(["top"], ground="bottom")
COAX_PROBLEM = gfem.Electrostatic(["inner"], ground="outer")
#: The closed-form per-metre capacitance of the two-layer coax, in F/m.
COAX_C = (
    2
    * math.pi
    * epsilon_0
    / (math.log(C_MID / A) / EPS_COAX[0] + math.log(B / C_MID) / EPS_COAX[1])
)
PLATE_C = epsilon_0 * WIDTH / sum(d / e for d, e in zip(THICKNESSES, EPS, strict=True))


def _solve(model, problem, order):
    return gfem.solve(
        model, problem, options=gfem.SolverOptions(order=order, linear_solver="direct")
    )


@pytest.mark.parametrize("order", [1, 2])
def test_a_two_layer_plate_gives_the_series_capacitance_per_metre(tmp_path, order):
    result = _solve(_plate(tmp_path), PLATE_PROBLEM, order)
    # the potential is piecewise linear, in both P1 and P2 spaces, so the error is
    # the direct solver's round-off: measured 7e-16 (P1) and 4e-15 (P2); 1e-12 is
    # that times a condition bound of a few hundred for this 20-node mesh
    rtol = 1e-12
    np.testing.assert_allclose(result.capacitance[0, 0], PLATE_C, rtol=rtol)
    # the 2D value is already per metre
    np.testing.assert_array_equal(result.capacitance_per_length, result.capacitance)


def test_the_region_energies_add_to_half_the_capacitance(tmp_path):
    result = _solve(_plate(tmp_path), PLATE_PROBLEM, 2)
    total = sum(float(w[0]) for w in result.energy.values())
    # the same quadratic form summed per region: round-off of the P2 plate,
    # measured 1.3e-15, tolerance the plate's 1e-12
    np.testing.assert_allclose(total, 0.5 * float(result.capacitance[0, 0]), rtol=1e-12)
    # the layer holding the larger voltage drop (d/eps) stores more
    drops = [d / e for d, e in zip(THICKNESSES, EPS, strict=True)]
    shares = [float(result.energy[f"layer{k}"][0]) / total for k in range(2)]
    np.testing.assert_allclose(shares, np.array(drops) / sum(drops), rtol=1e-12)


def test_a_coax_converges_to_the_closed_form_at_second_order(tmp_path):
    errors = []
    for n in (4, 8):
        c = float(_solve(_coax(tmp_path, n), COAX_PROBLEM, 1).capacitance[0, 0])
        errors.append(abs(c / COAX_C - 1))
    # P1 on straight chords: the error is O(h^2) from the polygon, measured 6.0e-3
    # and 1.5e-3 (ratio 3.996). Ratio bounds [3, 5.5] bracket 4 for the
    # pre-asymptotic drift (below 4 by 25 %, above by 38 %); the finer error is
    # held to twice its measured value
    assert 3.0 <= errors[0] / errors[1] <= 5.5
    assert errors[1] <= 2 * 1.51e-3


def test_the_two_layer_coax_stores_each_layer_s_energy(tmp_path):
    result = _solve(_coax(tmp_path, 4), COAX_PROBLEM, 2)
    c = float(result.capacitance[0, 0])
    # layer k stores Q V_k / 2 with Q = C (1 V) and V_k = Q ln(r_k/r_{k-1}) /
    # (2 pi eps0 eps_k): measured 5.5e-4 and 1.4e-5 off it at this mesh (P2,
    # n = 4, the polygon's O(h^2) error); 2e-3 leaves a factor 3.6, and is
    # under the 1 % the layers' shares are read to
    radii = (A, C_MID, B)
    for k, (name, _) in enumerate(LAYERS):
        v = (
            c
            * math.log(radii[k + 1] / radii[k])
            / (2 * math.pi * epsilon_0 * EPS_COAX[k])
        )
        np.testing.assert_allclose(
            float(result.energy[name][0]), 0.5 * c * v, rtol=2e-3
        )


def test_the_length_unit_does_not_enter_a_2d_capacitance(tmp_path):
    # the form int eps grad u . grad v dA does not scale with the mesh unit: the
    # two readings of one file differ by round-off times the stiffness matrix's
    # condition number (below 1e3 here, eps 1e-16; measured 1e-16), tolerance 1e-12
    values = [
        float(_solve(_coax(tmp_path, 2, unit), COAX_PROBLEM, 2).capacitance[0, 0])
        for unit in ("mm", "nm")
    ]
    np.testing.assert_allclose(values[0], values[1], rtol=1e-12)
