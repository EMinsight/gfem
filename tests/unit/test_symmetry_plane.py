"""`gfem.SymmetryPlane` declared on a `Model`: validation, storage, round trips."""

import dataclasses

import jax
import numpy as np
import pytest
import structured_meshes as sm
from strip2d import write_strip

import gfem
from gfem._refine import refine_model

LAYERS = (("oxide", 0.5), ("nitride", 0.25))
MATERIALS = {"oxide": gfem.Material(eps_r=3.9), "nitride": gfem.Material(eps_r=7.5)}
PY = gfem.SymmetryPlane("y", "PMC")
PX = gfem.SymmetryPlane("x", "PEC", position=1e-6)
PZ = gfem.SymmetryPlane("z", "PEC")


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("plate") / "plate.msh"
    sm.write_msh22(path, sm.plate(4.0, 3.0, LAYERS, (1, 1, 1)))
    return gfem.Mesh.from_gmsh(path)


@pytest.fixture(scope="module")
def mesh2d(tmp_path_factory):
    path = write_strip(tmp_path_factory.mktemp("strip") / "strip.msh")
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def _model(mesh, planes=(), **kwargs):
    return gfem.Model(mesh, materials=MATERIALS, symmetry_planes=planes, **kwargs)


def test_public_name_is_the_model_one():
    assert gfem.SymmetryPlane is gfem.model.SymmetryPlane
    assert "SymmetryPlane" in gfem.model.__all__
    assert "SymmetryPlane" in gfem.__all__


def test_construction_and_defaults():
    plane = gfem.SymmetryPlane("x", "PMC")
    assert (plane.axis, plane.wall, plane.position) == ("x", "PMC", 0.0)
    assert isinstance(plane.position, float)
    assert gfem.SymmetryPlane("z", "PEC", position=2).position == 2.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        plane.axis = "y"  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "hint"),
    [
        (("w", "PEC"), {}, ValueError, r"'x', 'y', 'z'"),
        (("x", "pec"), {}, ValueError, r"'PEC', 'PMC'"),
        ((1, "PEC"), {}, TypeError, "axis must be a string"),
        (("x", None), {}, TypeError, "wall must be a string"),
        (("x", "PEC"), {"position": float("nan")}, ValueError, "finite"),
        (("x", "PEC"), {"position": float("inf")}, ValueError, "finite"),
        (("x", "PEC"), {"position": "0"}, TypeError, "real number"),
    ],
)
def test_invalid_plane(args, kwargs, error, hint):
    with pytest.raises(error, match=hint):
        gfem.SymmetryPlane(*args, **kwargs)


def test_wall_is_required():
    with pytest.raises(TypeError):
        gfem.SymmetryPlane("x")  # ty: ignore[missing-argument]


def test_a_traced_position_is_a_type_error():
    def build(p):
        gfem.SymmetryPlane("x", "PEC", position=p)
        return p

    with pytest.raises(TypeError, match="does not differentiate"):
        jax.grad(build)(1.0)


def test_model_takes_one_plane_or_an_iterable_sorted_by_axis(mesh):
    assert _model(mesh).symmetry_planes == ()
    assert _model(mesh, PY).symmetry_planes == (PY,)
    assert _model(mesh, [PY, PX]).symmetry_planes == (PX, PY)
    assert _model(mesh, iter([PZ, PY, PX])).symmetry_planes == (PX, PY, PZ)


def test_two_planes_on_one_axis(mesh):
    with pytest.raises(ValueError, match="two planes on axis 'y'"):
        _model(mesh, [PY, gfem.SymmetryPlane("y", "PEC", position=1e-6)])


def test_z_plane_on_a_2d_mesh(mesh2d):
    with pytest.raises(ValueError, match="'z' symmetry plane needs a 3D mesh"):
        gfem.Model(
            mesh2d, materials={n: gfem.Material() for n in "abc"}, symmetry_planes=PZ
        )


@pytest.mark.parametrize("bad", ["y", ("y",), [PY, "y"], 3])
def test_a_non_plane_is_a_type_error(mesh, bad):
    with pytest.raises(TypeError, match="symmetry_planes"):
        _model(mesh, bad)


def test_replace_round_trip(mesh):
    plain = _model(mesh)
    model = plain.replace(symmetry_planes=[PY, PX])
    assert model.symmetry_planes == (PX, PY)
    assert model.replace(symmetry_planes=()).symmetry_planes == ()
    # other changes keep the planes
    assert model.replace(boundaries=(gfem.PEC("top"),)).symmetry_planes == (PX, PY)
    assert plain.symmetry_planes == ()


def test_pytree_keeps_planes_in_the_static_aux(mesh):
    model = _model(mesh, [PY, PX])
    leaves, treedef = jax.tree_util.tree_flatten(model)
    assert PX not in leaves
    assert PY not in leaves
    back = jax.tree_util.tree_unflatten(treedef, leaves)
    assert back.symmetry_planes == (PX, PY)


def test_repr_block_only_with_planes(mesh):
    assert "symmetry planes" not in repr(_model(mesh))
    text = repr(_model(mesh, [PY, PX]))
    assert "  symmetry planes (electromagnetic problems):" in text
    # lengths are written in the mesh's unit (um here)
    assert "    PEC  x = 1 um" in text
    assert "    PMC  y = 0 um" in text
    assert text.index("x = ") < text.index("y = ")


def test_job_round_trip(mesh, tmp_path):
    problem = gfem.Electrostatic(terminals={"top": "top", "mid": "oxide__nitride"})
    model = _model(mesh, [PY, PX])
    back = gfem.Job.from_json(gfem.Job(model, problem).to_json(tmp_path / "a.json"))
    assert back.model.symmetry_planes == (PX, PY)
    plain = gfem.Job(_model(mesh), problem).to_json(tmp_path / "b.json")
    assert "symmetry_planes" not in plain.read_text()
    assert gfem.Job.from_json(plain).model.symmetry_planes == ()


def test_refinement_keeps_planes(mesh):
    model = _model(mesh, [PY, PX])
    marked = np.zeros(len(mesh.tetrahedra), bool)
    marked[::3] = True
    refined, _ = refine_model(model, marked)
    assert refined.symmetry_planes == (PX, PY)


_PROBLEMS = [
    gfem.Electrostatic(terminals={"top": "top"}),
    gfem.DCConduction(terminals={"top": "top"}),
    gfem.SteadyThermal(),
    gfem.TransientThermal(duration=1.0, steps=2),
    gfem.DriftDiffusion(gfem.Doping.uniform("oxide", dopant="donor", density=1e24)),
    gfem.KerrDriven(1e14, incident_power=1e-3, excite="p1"),
    gfem.Piezoelectric(1e9, terminals={"top": "top"}),
    gfem.MechanicalEigenmode(1e9),
]


@pytest.mark.parametrize("problem", _PROBLEMS, ids=lambda p: type(p).__name__)
def test_other_problems_refuse_planes(mesh, problem):
    from gfem.problems import check_problem

    name = type(problem).__name__
    check_problem(problem, _model(mesh))
    with pytest.raises(NotImplementedError, match=name) as info:
        check_problem(problem, _model(mesh, PY))
    assert "model.replace(symmetry_planes=())" in str(info.value)


@pytest.mark.parametrize(
    "problem",
    [gfem.Driven(1e9), gfem.Eigenmode(1e9), gfem.PortMode("p1", 1e9)],
    ids=lambda p: type(p).__name__,
)
def test_electromagnetic_problems_pass_the_refusal(mesh, problem):
    from gfem.problems import _check_symmetry_planes

    _check_symmetry_planes(problem, _model(mesh, PY))
