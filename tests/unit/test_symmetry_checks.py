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
from gfem.problems import check_problem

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


# --- sources and ports against a plane ("problem" checks) ----------------------------

F_SRC = 1e9
EM = {"box": AIR}


@pytest.fixture(scope="module")
def cube(tmp_path_factory):
    """x in [0, 2], y and z in [0, 2]; the face x = 2 is the named ``wall``."""
    path = tmp_path_factory.mktemp("source") / "cube.msh"
    return box_mesh(
        path,
        x=(0.0, 1.0, 2.0),
        y=(0.0, 1.0, 2.0),
        z=(0.0, 1.0, 2.0),
        surface=lambda c: "wall" if abs(c[0] - 2.0) < 1e-9 else "",
    )


def _cut_cube(cube, plane):
    return gfem.Model(
        cube, materials=EM, boundaries=[gfem.PEC("wall")], symmetry_planes=plane
    )


def _driven(*sources):
    return gfem.Driven(F_SRC, sources=sources)


def _check(model, *sources):
    check_problem(_driven(*sources), model)


def _electric(moment, at=(0.0, 0.7, 0.9)):
    return gfem.ElectricDipole("d", position=at, moment=moment)


def _magnetic(moment, at=(0.0, 0.7, 0.9)):
    return gfem.MagneticDipole("d", position=at, moment=moment)


# the plane x = 0 has the normal along x; each row is a moment the image keeps
# (accepted) or cancels (refused, naming the part)
DIPOLES = [
    ("PEC", _electric, (1e-20, 0, 0), None),
    ("PEC", _electric, (0, 1e-20, 0), "tangential"),
    ("PMC", _electric, (0, 1e-20, 1e-20), None),
    ("PMC", _electric, (1e-20, 0, 0), "normal"),
    ("PEC", _magnetic, (0, 1e-20, 1e-20), None),
    ("PEC", _magnetic, (1e-20, 0, 0), "normal"),
    ("PMC", _magnetic, (1e-20, 0, 0), None),
    ("PMC", _magnetic, (0, 0, 1e-20), "tangential"),
]


@pytest.mark.parametrize(
    ("wall", "make", "moment", "cancelled"),
    DIPOLES,
    ids=[f"{w}-{m.__name__[1:]}-{c}" for w, m, _, c in DIPOLES],
)
def test_problem_dipole_on_a_plane_must_keep_its_moment(
    cube, wall, make, moment, cancelled
):
    model = _cut_cube(cube, gfem.SymmetryPlane("x", wall))
    if cancelled is None:
        _check(model, make(moment))
        return
    with pytest.raises(ValueError, match=f"the {wall} symmetry plane x = 0 m") as e:
        _check(model, make(moment))
    assert "'d'" in str(e.value)
    assert f"{cancelled} moment" in str(e.value)


def test_problem_dipole_off_the_plane_is_accepted_with_any_moment(cube):
    model = _cut_cube(cube, gfem.SymmetryPlane("x", "PEC"))
    _check(model, _electric((0, 1e-20, 0), at=(0.5, 0.7, 0.9)))


def test_problem_dipole_cancelled_part_is_read_against_1e_9_of_the_norm(cube):
    model = _cut_cube(cube, gfem.SymmetryPlane("x", "PEC"))
    # the tangential part is 1e-12 and 1e-8 of the norm
    _check(model, _electric((1e-20, 1e-32, 0)))
    with pytest.raises(ValueError, match="tangential moment"):
        _check(model, _electric((1e-20, 1e-28, 0)))


def test_problem_dipole_on_a_second_plane_is_checked_against_it_too(cube):
    planes = (gfem.SymmetryPlane("x", "PMC"), gfem.SymmetryPlane("y", "PEC"))
    model = _cut_cube(cube, planes)
    at = (0.0, 0.0, 0.9)
    # p along y is tangential to x (kept by PMC) and normal to y (kept by PEC);
    # p along z is tangential to both, which a PEC plane y shorts
    _check(model, _electric((0, 1e-20, 0), at=at))
    with pytest.raises(ValueError, match="the PEC symmetry plane y = 0 m"):
        _check(model, _electric((0, 0, 1e-20), at=at))


def test_problem_polarization_source_is_refused(cube):
    model = _cut_cube(cube, gfem.SymmetryPlane("x", "PMC"))
    zero = np.zeros((1, 3))
    source = gfem.PolarizationSource(
        "shg",
        frequency=F_SRC,
        process="second-harmonic",
        pump_frequencies=(F_SRC / 2,),
        regions=("box",),
        order=1,
        generated_order=1,
        elements=[0],
        mesh_elements=len(cube.volume_elements),
        points=zero,
        re=zero,
        im=zero,
    )
    with pytest.raises(NotImplementedError, match="PolarizationSource 'shg'"):
        check_problem(gfem.Driven(F_SRC, excite=(), sources=source), model)


@pytest.fixture(scope="module")
def layout():
    from gfem._engine.probe import Layout

    return Layout(("box",), (), "hcurl", 1)


def _place(model, layout, source):
    from gfem._engine.dipoles import check_positions

    check_positions(model, [source], layout, [F_SRC])


def test_problem_dipole_on_a_plane_is_not_a_boundary_dipole(cube, layout):
    model = _cut_cube(cube, gfem.SymmetryPlane("x", "PEC"))
    _place(model, layout, _electric((1e-20, 0, 0)))


def test_problem_dipole_on_a_real_boundary_face_is_still_refused(cube, layout):
    model = _cut_cube(cube, gfem.SymmetryPlane("x", "PEC"))
    with pytest.raises(ValueError, match="PEC face 'wall'"):
        _place(model, layout, _electric((1e-20, 0, 0), at=(2.0, 0.7, 0.9)))
    # a face of the solve domain's hull off the plane stays a boundary too
    with pytest.raises(ValueError, match="boundary of the solve domain"):
        _place(model, layout, _electric((1e-20, 0, 0), at=(0.7, 0.7, 0.0)))


def _line(at, to):
    return gfem.LineCurrent("i", start=at, end=to, current=1.0)


def test_problem_line_current_in_a_pec_plane_is_refused(cube, layout):
    model = _cut_cube(cube, gfem.SymmetryPlane("x", "PEC"))
    with pytest.raises(ValueError, match="the PEC symmetry plane x = 0 m") as e:
        _place(model, layout, _line((0.0, 0.5, 0.5), (0.0, 1.5, 0.5)))
    assert "LineCurrent 'i'" in str(e.value)


def test_problem_line_current_in_a_pmc_plane_and_off_planes_is_accepted(cube, layout):
    pmc = _cut_cube(cube, gfem.SymmetryPlane("x", "PMC"))
    _place(pmc, layout, _line((0.0, 0.5, 0.5), (0.0, 1.5, 0.5)))
    pec = _cut_cube(cube, gfem.SymmetryPlane("x", "PEC"))
    _place(pec, layout, _line((0.5, 0.5, 0.5), (0.5, 1.5, 0.5)))
    # a monopole ending on the plane is not lying in it
    _place(pec, layout, _line((0.0, 0.5, 0.5), (0.5, 0.5, 0.5)))


def _sheet(x):
    return gfem.SurfaceCurrent(
        "k",
        corner=(x, 0.4, 0.4),
        sides=((0, 0.5, 0), (0, 0, 0.5)),
        density=(0, 1.0, 0),
    )


def test_problem_surface_current_in_a_plane_is_refused_by_wall(cube, layout):
    pec = _cut_cube(cube, gfem.SymmetryPlane("x", "PEC"))
    with pytest.raises(ValueError, match="the PEC symmetry plane x = 0 m"):
        _place(pec, layout, _sheet(0.0))
    pmc = _cut_cube(cube, gfem.SymmetryPlane("x", "PMC"))
    with pytest.raises(NotImplementedError, match="the PMC symmetry plane x = 0 m"):
        _place(pmc, layout, _sheet(0.0))
    _place(pec, layout, _sheet(0.5))


# --- wave ports ----------------------------------------------------------------------


def _port_mesh(tmp_path, *, near=lambda c: abs(c[2]) < 1e-9, shear=0.0):
    """x in [0, 2], y in [0, 1], z in [0, 1]; ``port`` the faces ``near`` accepts."""
    import structured_meshes as sm

    nodes, *rest = sm.structured(
        tuple(np.asarray(e, float) for e in ((0.0, 1.0, 2.0), (0.0, 1.0), (0.0, 1.0))),
        lambda _: "box",
        lambda c: "port" if near(c) else "",
    )
    nodes = nodes.copy()
    nodes[:, 2] += shear * nodes[:, 0]
    path = tmp_path / "port.msh"
    sm.write_msh22(path, (nodes, *rest))
    return gfem.Mesh.from_gmsh(path, length_unit="m")


def _port_model(mesh, port, plane):
    return gfem.Model(
        mesh,
        materials=EM,
        ports=[port],
        symmetry_planes=plane,
    )


WAVE = gfem.WavePort("p", "port")


def test_problem_wave_port_cut_by_the_plane_is_accepted(tmp_path):
    mesh = _port_mesh(tmp_path)
    for plane in (
        gfem.SymmetryPlane("x", "PMC"),
        gfem.SymmetryPlane("y", "PEC"),
        gfem.SymmetryPlane("y", "PMC", position=1.0),
    ):
        assert _port_model(mesh, WAVE, plane).symmetry_planes == (plane,)


def test_problem_wave_port_parallel_to_the_plane_is_refused(tmp_path):
    mesh = _port_mesh(tmp_path)
    plane = gfem.SymmetryPlane("z", "PMC", position=1.0)
    with pytest.raises(NotImplementedError, match="second port") as e:
        _port_model(mesh, WAVE, plane)
    assert "WavePort 'p'" in str(e.value)
    assert "the PMC symmetry plane z = 1 m" in str(e.value)
    assert "mesh the device across the plane" in str(e.value)


def test_problem_wave_port_away_from_the_plane_is_refused(tmp_path):
    mesh = _port_mesh(tmp_path, near=lambda c: abs(c[2]) < 1e-9 and c[0] > 1)
    with pytest.raises(NotImplementedError, match="second port"):
        _port_model(mesh, WAVE, gfem.SymmetryPlane("x", "PMC"))


def _line_mesh(tmp_path):
    """The square [0, 2] x [0, 1] (m), its left side the surface ``port``."""
    import structured_meshes as sm

    nodes, tets, names, tris, tri_names = sm.structured(
        (np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0])),
        lambda _: "area",
        lambda _: "edge",
    )
    pts, tri, tri_names, seg, _seg_names = sm.z0_face(
        (nodes, tets, names, tris, tri_names)
    )
    named = ["port" if pts[s][:, 0].max() < 1e-9 else "edge" for s in seg]
    path = tmp_path / "line.msh"
    sm.write_msh22(path, (pts, tri, tri_names, seg, named))
    return gfem.Mesh.from_gmsh(path, length_unit="m")


def test_problem_line_port_is_cut_when_the_plane_meets_its_end(tmp_path):
    mesh = _line_mesh(tmp_path)
    cut = gfem.SymmetryPlane("y", "PMC")
    model = gfem.Model(mesh, materials={"area": AIR}, ports=[WAVE], symmetry_planes=cut)
    assert model.symmetry_planes == (cut,)
    parallel = gfem.SymmetryPlane("x", "PMC", position=2.0)
    with pytest.raises(NotImplementedError, match="second port"):
        gfem.Model(
            mesh, materials={"area": AIR}, ports=[WAVE], symmetry_planes=parallel
        )


# --- lumped ports --------------------------------------------------------------------


def _gap(x_max):
    return lambda c: abs(c[2]) < 1e-9 and c[0] < x_max


def _lumped(direction):
    return gfem.LumpedPort("p", "port", direction=direction)


# (wall, direction, accepted): the plane x = 0 cuts the element across its width
# when the direction is in the plane, along its length when it is the normal
LUMPED = [
    ("PMC", "y", True),
    ("PMC", "x", False),
    ("PEC", "x", True),
    ("PEC", "y", False),
    ("PMC", (0.5, 1, 0), False),
]


@pytest.mark.parametrize(
    ("wall", "direction", "accepted"),
    LUMPED,
    ids=[f"{w}-{d}" for w, d, _ in LUMPED],
)
def test_problem_lumped_port_cut_by_a_plane_needs_its_direction_kept(
    tmp_path, wall, direction, accepted
):
    mesh = _port_mesh(tmp_path, near=_gap(1.5))
    plane = gfem.SymmetryPlane("x", wall)
    if accepted:
        assert _port_model(mesh, _lumped(direction), plane).symmetry_planes == (plane,)
        return
    with pytest.raises(ValueError, match=f"the {wall} symmetry plane x = 0 m") as e:
        _port_model(mesh, _lumped(direction), plane)
    assert "LumpedPort 'p'" in str(e.value)


def _off_plane(tmp_path):
    return _port_mesh(tmp_path, near=lambda c: abs(c[2]) < 1e-9 and c[0] > 1)


def test_problem_lumped_port_off_a_pmc_plane_takes_any_direction(tmp_path):
    # the image of an element across a PMC plane is in phase with it
    mesh = _off_plane(tmp_path)
    for direction in ("x", "y"):
        plane = gfem.SymmetryPlane("x", "PMC")
        assert _port_model(mesh, _lumped(direction), plane).symmetry_planes == (plane,)


def test_problem_lumped_port_off_a_pec_plane_is_refused(tmp_path):
    # E(Rx).(Rd) = -E(x).d across a PEC plane: the union port's voltage cancels
    mesh = _off_plane(tmp_path)
    for direction in ("x", "y"):
        with pytest.raises(ValueError, match="the PEC symmetry plane x = 0 m") as e:
            _port_model(mesh, _lumped(direction), gfem.SymmetryPlane("x", "PEC"))
        assert "LumpedPort 'p'" in str(e.value)
        assert "'port'" in str(e.value)
        assert "PMC" in str(e.value)


def test_problem_lumped_port_lying_in_a_plane_is_refused(tmp_path):
    mesh = _port_mesh(tmp_path, near=lambda c: abs(c[0]) < 1e-9)
    for wall in ("PEC", "PMC"):
        with pytest.raises(ValueError, match=f"the {wall} symmetry plane x = 0 m") as e:
            _port_model(mesh, _lumped("y"), gfem.SymmetryPlane("x", wall))
        assert "LumpedPort(name='p', surface='port'" in str(e.value)


def test_problem_lumped_port_tilted_from_the_plane_is_refused(tmp_path):
    # z = z + 0.2 x tilts the element's normal 11 degrees off the plane's tangent
    mesh = _port_mesh(tmp_path, near=_gap(1.5), shear=0.2)
    with pytest.raises(ValueError, match="tilted") as e:
        _port_model(mesh, _lumped("y"), gfem.SymmetryPlane("x", "PMC"))
    assert "LumpedPort 'p'" in str(e.value)
