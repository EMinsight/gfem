"""The parity rule of the force and torque on declared symmetry planes."""

from types import SimpleNamespace

import numpy as np
import pytest

import gfem
from gfem._engine.optical_force import parity_scales


def _model(*axes):
    planes = tuple(gfem.SymmetryPlane(a, "PEC") for a in axes)
    return SimpleNamespace(symmetry_planes=planes)


@pytest.mark.parametrize(
    ("axes", "force", "torque"),
    [
        ((), [1, 1, 1], [1, 1, 1]),
        (("y",), [2, 0, 2], [0, 2, 0]),
        (("x", "z"), [0, 4, 0], [0, 0, 0]),
        (("x", "y", "z"), [0, 0, 0], [0, 0, 0]),
    ],
)
def test_the_scales_follow_the_planes_normals(axes, force, torque):
    f, t = parity_scales(_model(*axes))
    np.testing.assert_array_equal(f, force)
    np.testing.assert_array_equal(t, torque)
