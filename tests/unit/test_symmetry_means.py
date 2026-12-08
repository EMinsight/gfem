"""Which components of a region mean the declared planes cancel."""

import numpy as np
import pytest

import gfem
from gfem import _symmetry


def _carried(*planes):
    return tuple((p, 1) for p in planes)


@pytest.mark.parametrize(
    ("planes", "quantity", "weights"),
    [
        # a PMC plane keeps the tangential E and cancels the normal one
        ((("y", "PMC"),), "E", [1, 0, 1]),
        ((("y", "PEC"),), "E", [0, 1, 0]),
        # B is the opposite of E
        ((("y", "PMC"),), "B", [0, 1, 0]),
        ((("y", "PEC"),), "B", [1, 0, 1]),
        # two planes: a component survives only when both leave it alone
        ((("x", "PMC"), ("y", "PEC")), "E", [0, 1, 0]),
        ((("x", "PMC"), ("y", "PMC")), "E", [0, 0, 1]),
        ((("x", "PEC"), ("y", "PEC")), "E", [0, 0, 0]),
        ((("x", "PEC"), ("z", "PEC")), "E", [0, 0, 0]),
    ],
)
def test_a_vectors_surviving_components(planes, quantity, weights):
    carried = _carried(*(gfem.SymmetryPlane(a, w) for a, w in planes))
    got = _symmetry.mean_weights(carried, quantity, vector=True)
    np.testing.assert_array_equal(got, weights)


@pytest.mark.parametrize(
    ("wall", "quantity", "weight"),
    [("PMC", "Ez", 1), ("PMC", "Hz", 0), ("PEC", "Ez", 0), ("PEC", "Hz", 1)],
)
def test_a_2d_scalar_survives_on_the_matching_wall(wall, quantity, weight):
    carried = _carried(gfem.SymmetryPlane("y", wall))
    assert _symmetry.mean_weights(carried, quantity, vector=False) == weight


def test_no_planes_keep_everything():
    np.testing.assert_array_equal(
        _symmetry.mean_weights((), "E", vector=True), [1, 1, 1]
    )
