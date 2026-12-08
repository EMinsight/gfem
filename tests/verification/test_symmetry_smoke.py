"""A half model with a declared symmetry plane solves like the full device."""

import numpy as np
import pytest
from symmetry_cases import F, plate_mesh, plate_model, plate_planes

import gfem

OPTIONS = gfem.SolverOptions(order=2)


def _s(tmp_path, half_x, half_y):
    mesh = plate_mesh(tmp_path / "plate.msh", half_x=half_x, half_y=half_y)
    planes = plate_planes(half_x=half_x, half_y=half_y)
    model = plate_model(mesh, planes)
    result = gfem.solve(model, gfem.Driven(F), options=OPTIONS)
    return model, np.asarray(result.s.values)


@pytest.mark.parametrize(
    ("half_x", "half_y"), [(True, False), (True, True)], ids=["half", "quarter"]
)
def test_a_cut_plate_solves_like_the_full_plate(tmp_path, half_x, half_y):
    _, full = _s(tmp_path, False, False)
    model, s = _s(tmp_path, half_x, half_y)
    assert np.isfinite(s).all()
    assert "symmetry_x" in model.mesh.surfaces
    assert "symmetry_x" not in model.default_pmc
    # the same discrete problem up to the unknowns of the cut: the solves differ
    # by round-off amplified by the conditioning, kappa * eps = 1e6 * 2.2e-16 =
    # 2e-10 at most for these few-hundred-DOF meshes; 1e-8 is 50 times that
    # (measured: below 1e-12)
    np.testing.assert_allclose(s, full, rtol=1e-8, atol=1e-8 * np.abs(full).max())
    # a lossless two-port conserves power up to what the port term leaves out:
    # the block (|x| < W / 4) excites evanescent modes of higher order that
    # still reach the ports (decay length 7.6 um against 6.7 um to the block),
    # and the port keeps only the fundamental. The deficit is 1.9e-4 and
    # 7.3e-4 at the two frequencies, the same for the full plate; a plate
    # without that mismatch (block over the whole width) has 4e-8, the
    # order-2 discretization of the mode, not round-off. Bound: 2e-3.
    power = np.abs(s[:, 0, 0]) ** 2 + np.abs(s[:, 1, 0]) ** 2
    np.testing.assert_allclose(power, 1.0, atol=2e-3)
