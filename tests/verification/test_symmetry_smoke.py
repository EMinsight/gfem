"""A half model with a declared symmetry plane solves like a lossless device."""

import numpy as np
import pytest
from symmetry_cases import F, plate_mesh, plate_model, plate_planes

import gfem


@pytest.mark.parametrize(
    ("half_x", "half_y"), [(True, False), (True, True)], ids=["half", "quarter"]
)
def test_a_cut_plate_conserves_power(tmp_path, half_x, half_y):
    mesh = plate_mesh(tmp_path / "plate.msh", half_x=half_x, half_y=half_y)
    model = plate_model(mesh, plate_planes(half_x=half_x, half_y=half_y))
    result = gfem.solve(model, gfem.Driven(F), options=gfem.SolverOptions(order=2))
    s = np.asarray(result.s.values)
    assert np.isfinite(s).all()
    # a lossless two-port: the first column carries all the power. The solve
    # is direct on a few hundred DOFs, so the residual is round-off amplified
    # by the condition number (kappa ~ 1e6 at most): 1e6 * 2.2e-16 ~ 2e-10 on
    # the amplitudes, the 1e-10 bound holds on the power to its measured value.
    power = np.abs(s[:, 0, 0]) ** 2 + np.abs(s[:, 1, 0]) ** 2
    np.testing.assert_allclose(power, 1.0, atol=1e-10)
    # the derived wall is on the cut faces, none left to the default
    assert "symmetry_x" in model.mesh.surfaces
    assert "symmetry_x" not in model.default_pmc
