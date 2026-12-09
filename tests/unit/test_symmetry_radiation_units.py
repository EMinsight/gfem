"""Pieces of the radiation outputs of cut models: image group and wall exemptions."""

import numpy as np
import pytest
from symmetry_cases import radiation_box_mesh, radiation_box_model

import gfem
from gfem import _symmetry
from gfem._engine import far_field as ff
from gfem._multipoles import _check_walls

PLANES = (gfem.SymmetryPlane("x", "PMC"), gfem.SymmetryPlane("y", "PEC", position=0.3))


def test_the_image_group_has_the_signs_and_offsets_of_the_planes():
    model = type("M", (), {"symmetry_planes": PLANES})()
    walls = ff.declared_planes(model)
    group = ff.reflections(walls)
    assert len(group) == 3
    # signs are exact products of +-1; reflections of a point through the planes
    # are exact in float for these values
    x = np.array([0.2, 0.5, 0.1])
    images = {tuple(np.round(m @ x + t, 12)): s for m, t, s in group}
    assert images == {
        (-0.2, 0.5, 0.1): 1,  # x plane, PMC
        (0.2, 0.1, 0.1): -1,  # y plane at 0.3, PEC
        (-0.2, 0.1, 0.1): -1,  # both
    }


def test_the_image_group_signs_are_the_field_image_rule():
    # a vector transforms as sigma R v: the same factors as the field's rule
    group = ff.reflections(
        ff.declared_planes(type("M", (), {"symmetry_planes": PLANES})())
    )
    v = np.array([1.0, 2.0, 3.0])
    for i, subset in enumerate(((0,), (1,), (0, 1))):
        image = np.zeros((1, 2), dtype=bool)
        image[0, list(subset)] = True
        factor = _symmetry.image_signs(PLANES, image, "E", vector=True)[0]
        # the group lists the planes in order: x, y, then both
        mirror, _, sign = group[i]
        np.testing.assert_array_equal(sign * (mirror @ v), factor * v)


def test_no_plane_has_no_reflection():
    assert ff.reflections(()) == []


def test_declared_walls_are_no_physical_walls_to_the_multipole_check(tmp_path):
    mesh = radiation_box_mesh(tmp_path / "q.msh", half_x=True, half_y=True)
    planes = (gfem.SymmetryPlane("x", "PMC"), gfem.SymmetryPlane("y", "PMC"))
    model = radiation_box_model(mesh, planes)
    _check_walls(model)  # the planes' faces are skipped
    # without the declaration the same cut mesh ends on natural PMC walls
    bare = model.replace(symmetry_planes=())
    with pytest.raises(NotImplementedError, match="wall"):
        _check_walls(bare)
