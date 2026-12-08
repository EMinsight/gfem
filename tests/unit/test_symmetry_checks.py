"""What a model with symmetry planes must satisfy: layers, stack, cell, tensors, fields.

Every case is a refusal or an acceptance at `gfem.Model` construction (or at the
incident-field wall check), on tiny structured meshes; nothing is solved.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pml_cases as pc
import pytest
from symmetry_cases import box_mesh

import gfem
from gfem._engine.incident import check_contact

AIR = gfem.Material()
PMC_X = gfem.SymmetryPlane("x", "PMC")
PMC_Z = gfem.SymmetryPlane("z", "PMC")
PEC_X = gfem.SymmetryPlane("x", "PEC")
PLANE_X = "the PMC symmetry plane x = 0 m"


def _at(axis, value):
    k = "xyz".index(axis)
    return lambda c: "mid" if abs(c[k] - value) < 1e-9 else ""


# --- the perfectly matched layer ---------------------------------------------------


def _layered(tmp_path, *, far):
    """x in [0, 3]; the layer is the cells of x < 1 (far) or of x > 2."""
    edges = (0.0, 1.0, 2.0, 3.0)
    inside = (lambda c: "pml" if c[0] < 1 else "air") if far else None
    outside = (lambda c: "pml" if c[0] > 2 else "air") if not far else None
    return box_mesh(
        tmp_path / "pml.msh",
        x=edges,
        volume=inside or outside,
    )


def _pml_model(mesh):
    return gfem.Model(
        mesh,
        materials={"air": AIR, "pml": AIR},
        pml=gfem.PML(("pml",)),
        symmetry_planes=PMC_X,
    )


def test_model_pml_on_the_far_side_of_a_plane_is_refused(tmp_path):
    with pytest.raises(ValueError, match=r"layer 'pml'.*beyond") as info:
        _pml_model(_layered(tmp_path, far=True))
    assert PLANE_X in str(info.value)


def test_model_pml_on_the_kept_side_of_a_plane_passes(tmp_path):
    model = _pml_model(_layered(tmp_path, far=False))
    assert model.symmetry_planes == (PMC_X,)


# --- the background stack ----------------------------------------------------------

OXIDE = gfem.Material(eps_r=2.1)
SILICON = gfem.Material(eps_r=12.0)


@pytest.fixture(scope="module")
def stack_mesh(tmp_path_factory):
    # z in [0, 2] m, cells at the unit interfaces
    return box_mesh(
        tmp_path_factory.mktemp("stack") / "s.msh", z=(0.0, 1.0, 2.0), x=(0.0, 1.0)
    )


def _stack_model(mesh, background, planes=PMC_Z):
    return gfem.Model(
        mesh,
        materials={"box": AIR},
        background=background,
        symmetry_planes=planes,
    )


def test_model_symmetric_stack_passes(stack_mesh):
    stack = gfem.Background([AIR, SILICON, AIR], interfaces=[-0.5, 0.5])
    assert _stack_model(stack_mesh, stack).background is stack


def test_model_homogeneous_background_passes(stack_mesh):
    assert _stack_model(stack_mesh, AIR).background is not None


def test_model_stack_with_a_shifted_interface_is_refused(stack_mesh):
    stack = gfem.Background([AIR, SILICON, AIR], interfaces=[-0.5, 0.6])
    with pytest.raises(ValueError, match=r"Background layer 0 and layer 1 meet") as e:
        _stack_model(stack_mesh, stack)
    assert "the PMC symmetry plane z = 0 m" in str(e.value)


def test_model_stack_with_different_end_layers_is_refused(stack_mesh):
    stack = gfem.Background([OXIDE, SILICON, AIR], interfaces=[-0.5, 0.5])
    with pytest.raises(ValueError, match=r"Background layer 0 and layer 2 .*differ"):
        _stack_model(stack_mesh, stack)


def test_model_stack_with_a_ground_is_refused(stack_mesh):
    stack = gfem.Background([AIR, SILICON], interfaces=[-0.5], ground=-1.0)
    with pytest.raises(ValueError, match="PEC ground plane"):
        _stack_model(stack_mesh, stack)


def test_model_stack_about_a_shifted_plane_passes(stack_mesh):
    plane = gfem.SymmetryPlane("z", "PMC", position=0.0)
    stack = gfem.Background([AIR, SILICON, AIR], interfaces=[-1.0, 1.0])
    assert _stack_model(stack_mesh, stack, plane).symmetry_planes == (plane,)


def test_model_stack_of_an_x_plane_is_not_read(stack_mesh):
    # the stack is invariant along x: any stack is its own mirror image there
    stack = gfem.Background([OXIDE, SILICON], interfaces=[0.5])
    model = _stack_model(stack_mesh, stack, PMC_X)
    assert model.background is stack


def test_model_staged_stack_planes_are_skipped(stack_mesh):
    # an asymmetric stack under jit has no value to read: the check is skipped
    def build(z):
        stack = gfem.Background([AIR, SILICON, AIR], interfaces=[-0.5, z])
        return _stack_model(stack_mesh, stack).mesh.nodes.sum() + z

    jax.jit(build)(0.6)


def test_model_traced_stack_planes_are_read_under_grad(stack_mesh):
    def build(z):
        stack = gfem.Background([AIR, SILICON, AIR], interfaces=[-0.5, z])
        return _stack_model(stack_mesh, stack).mesh.nodes.sum() + z

    assert float(jax.grad(build)(0.5)) == 1.0
    with pytest.raises(ValueError, match="layer 0 and layer 1 meet"):
        jax.grad(build)(0.6)


# --- periodic cells and Floquet ports ----------------------------------------------


@pytest.fixture(scope="module")
def cell_mesh(tmp_path_factory):
    def surface(c):
        if abs(c[0]) < 1e-9:
            return "left"
        if abs(c[0] - 2) < 1e-9:
            return "right"
        return "top" if abs(c[2] - 1) < 1e-9 else ""

    return box_mesh(
        tmp_path_factory.mktemp("cell") / "c.msh", surface=surface, y=(0.0, 1.0)
    )


PLANE_Y = gfem.SymmetryPlane("y", "PMC")


@pytest.mark.parametrize(
    ("kind", "item"),
    [
        ("bands and Bloch vectors", gfem.Periodic(("left", "right"))),
        (
            "diffraction orders",
            gfem.FloquetPort("top_te", "top", polarization="TE"),
        ),
    ],
    ids=["periodic", "floquet"],
)
def test_model_periodic_cells_refuse_planes_at_build(cell_mesh, kind, item):
    # `bloch_wave_vector`, `propagating_orders`, `band_diagram`,
    # `wave_vector_path` and every `gfem.diffraction` function start from a
    # model with such an item; there is none to hand them
    boundaries = [item] if isinstance(item, gfem.Periodic) else []
    ports = [] if isinstance(item, gfem.Periodic) else [item]
    with pytest.raises(NotImplementedError, match="symmetry plane y = 0 m") as e:
        gfem.Model(
            cell_mesh,
            materials={"box": AIR},
            symmetry_planes=PLANE_Y,
            boundaries=boundaries,
            ports=ports,
        )
    assert "model.replace(symmetry_planes=())" in str(e.value), kind


def test_model_periodic_cell_without_planes_still_builds(cell_mesh):
    model = gfem.Model(
        cell_mesh, materials={"box": AIR}, boundaries=[gfem.Periodic(("left", "right"))]
    )
    assert len(model._periodic) == 1


# --- linear tensors ----------------------------------------------------------------


def _rotation(angle, axis):
    c, s = np.cos(angle), np.sin(angle)
    r = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return np.roll(np.roll(r, axis - 2, 0), axis - 2, 1)


# principal values 2.5, 1.5, 3 along axes turned 45 degrees about z: a tensor
# with an xy coupling (0.5) only, even under z -> -z, not under x -> -x
AXES_Z = tuple(map(tuple, _rotation(np.pi / 4, 2)))
VALUES = (2.5, 1.5, 3.0)


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    return box_mesh(tmp_path_factory.mktemp("tensor") / "t.msh")


def _tensor_model(mesh, material, plane=PMC_X):
    return gfem.Model(mesh, materials={"box": material}, symmetry_planes=plane)


def test_model_tensor_coupling_the_normal_is_refused(box):
    with pytest.raises(ValueError, match=r"permittivity of region 'box'") as e:
        _tensor_model(box, gfem.Material(eps_r=VALUES, axes=AXES_Z))
    message = str(e.value)
    assert "couples the x and y axes" in message
    assert PLANE_X in message


@pytest.mark.parametrize(
    "plane", [gfem.SymmetryPlane("z", "PEC"), gfem.SymmetryPlane("z", "PMC")]
)
def test_model_tensor_invariant_under_the_reflection_passes(tmp_path, plane):
    mesh = box_mesh(tmp_path / "z.msh", z=(0.0, 1.0))
    # xy coupling only: even under z -> -z
    assert _tensor_model(
        mesh, gfem.Material(eps_r=VALUES, axes=AXES_Z), plane
    ).symmetry_planes


def test_model_permeability_and_conductivity_are_read(box):
    cases = [
        ("permeability", gfem.Material(mu_r=VALUES, axes=AXES_Z)),
        ("conductivity", gfem.Material(conductivity=VALUES, axes=AXES_Z)),
    ]
    for name, material in cases:
        with pytest.raises(ValueError, match=f"The {name} of region 'box'"):
            _tensor_model(box, material)


def test_model_diagonal_tensor_passes_on_any_plane(box):
    material = gfem.Material(eps_r=(2.0, 3.0, 4.0))
    assert _tensor_model(box, material, PEC_X).symmetry_planes == (PEC_X,)


def test_model_law_passes(box):
    law = gfem.PermittivityLaw(
        eps_inf=2.0,
        terms=(gfem.Lorentz(delta_eps=1.0, resonance_frequency=1e12, damping=1e10),),
    )
    assert _tensor_model(box, gfem.Material(eps_r=law)).symmetry_planes


def test_model_field_axes_are_checked_structurally(box):
    values = jnp.array([2.0, 3.0, 4.0])
    about_z = gfem.MaterialField(
        eps_r=values, axes=tuple(map(tuple, _rotation(0.4, 2)))
    )
    about_x = gfem.MaterialField(
        eps_r=values, axes=tuple(map(tuple, _rotation(0.4, 0)))
    )
    with pytest.raises(ValueError, match=r"permittivity of region 'box'"):
        _tensor_model(box, about_z)
    assert _tensor_model(box, about_x).symmetry_planes == (PMC_X,)


def test_model_field_with_equal_principal_values_passes(box):
    values = jnp.array([2.0, 2.0, 2.0])
    field = gfem.MaterialField(eps_r=values, axes=tuple(map(tuple, _rotation(0.4, 2))))
    assert _tensor_model(box, field).symmetry_planes == (PMC_X,)


def test_model_field_traced_values_are_not_read(box):
    def build(v):
        axes = tuple(map(tuple, _rotation(0.4, 0)))
        field = gfem.MaterialField(eps_r=jnp.stack([v, 3.0, 4.0]), axes=axes)
        return _tensor_model(box, field).mesh.nodes.sum() + v

    jax.grad(build)(2.0)


def test_model_field_without_axes_and_scalar_fields_pass(box):
    for field in (
        gfem.MaterialField(eps_r=jnp.array(2.0)),
        gfem.MaterialField.uniform("box", gfem.Material(eps_r=3.0)),
    ):
        assert _tensor_model(box, field).symmetry_planes == (PMC_X,)


# --- the incident field on a derived wall --------------------------------------------


def _plane_face(c):
    return "plane" if abs(c[0]) < 1e-9 else ""


@pytest.fixture(scope="module")
def open_cube(tmp_path_factory):
    path = tmp_path_factory.mktemp("incident") / "i.msh"
    pc.box(path, ("+x", "-y", "+y", "-z", "+z"), cells=2, surface=_plane_face)
    return gfem.Mesh.from_gmsh(path)


def _cut(mesh, wall):
    return gfem.Model(
        mesh,
        materials={"air": AIR, "pml": AIR},
        pml=gfem.PML(("pml",)),
        background=AIR,
        symmetry_planes=gfem.SymmetryPlane("x", wall),
    )


# along +z; "TM" at phi = 0 has E along x, "TE" has E along y
E_NORMAL = gfem.PlaneWave("n", theta=0.0, polarization="TM")
E_TANGENT = gfem.PlaneWave("t", theta=0.0, polarization="TE")
F = pc.F0


@pytest.mark.parametrize(
    ("wall", "source", "wrong"),
    [("PMC", E_NORMAL, "H"), ("PEC", E_TANGENT, "E")],
    ids=["pmc", "pec"],
)
def test_model_wrong_parity_incident_field_names_the_symmetry_remedy(
    open_cube, wall, source, wrong
):
    model = _cut(open_cube, wall)
    with pytest.raises(ValueError, match=f"the {wall} symmetry plane x = ") as e:
        check_contact(model, [source], [F])
    assert f"{wrong}_inc" in str(e.value)
    assert "must have the plane's parity" in str(e.value)
    assert "put a PML layer" not in str(e.value)


@pytest.mark.parametrize(
    ("wall", "source"), [("PMC", E_TANGENT), ("PEC", E_NORMAL)], ids=["pmc", "pec"]
)
def test_model_right_parity_incident_field_passes(open_cube, wall, source):
    check_contact(_cut(open_cube, wall), [source], [F])
