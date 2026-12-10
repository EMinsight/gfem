"""Split symmetry planes (``wall="both"``): declaration, sector models, sources.

A split plane picks no parity: every sector (PMC and PEC on each split plane)
is solved and the answers are added. These tests check what needs no solve:
the declaration and its refusals, the sector characters and models, the
projection of each source type onto a sector, the refusals of what a split
cannot do yet, the codec and the solve key.

Tolerances. Every projection is a multiplication by 1/2 or the zeroing of
components: exact in floating point, so the checks are equalities (the one
read back through ``jax.grad`` is a product by a power of two, also exact).
"""

import ast
import json
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from symmetry_cases import (
    F as PLATE_F,
)
from symmetry_cases import (
    box_mesh,
    interior_point,
    plate_mesh,
    split_plate_model,
)

import gfem
from gfem import _solve_cache, _split, _symmetry
from gfem.errors import PortModeError

BOTH_X = gfem.SymmetryPlane("x", "both")
BOTH_Y = gfem.SymmetryPlane("y", "both")
BOTH_Z = gfem.SymmetryPlane("z", "both")
PEC_Y = gfem.SymmetryPlane("y", "PEC")
MATERIALS = {"box": gfem.Material(eps_r=2.0)}
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
F = 1e9
SRC = Path(__file__).parents[2] / "src" / "gfem"


def _at(axis, value=0.0, *, name="mid"):
    """A surface rule naming the faces whose centroid lies on a plane."""
    k = "xyz".index(axis)
    return lambda c: name if abs(c[k] - value) < 1e-9 else ""


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    """The unit box ``[0, 2] x [0, 1] x [0, 1]`` m, no face named."""
    return box_mesh(tmp_path_factory.mktemp("split") / "box.msh")


def _model(mesh, planes, **kwargs):
    return gfem.Model(mesh, materials=MATERIALS, symmetry_planes=planes, **kwargs)


def _dipole(position, moment=(1.0, 2.0, 3.0), *, name="d", magnetic=False):
    cls = gfem.MagneticDipole if magnetic else gfem.ElectricDipole
    return cls(name, position=position, moment=moment)


# --- declaration ---------------------------------------------------------------


def test_a_split_plane_is_declared_with_both():
    assert BOTH_X.wall == "both"
    assert _symmetry.is_split(BOTH_X)
    assert not _symmetry.is_split(PEC_Y)


def test_an_unknown_wall_names_the_three_choices():
    with pytest.raises(ValueError, match=r"'PEC', 'PMC', 'both'"):
        gfem.SymmetryPlane("x", "split")


def test_a_split_plane_reaches_no_wall_dependent_code():
    with pytest.raises(RuntimeError, match="split plane reached a wall-dependent"):
        _symmetry.is_pec(BOTH_X)
    assert _symmetry.is_pec(gfem.SymmetryPlane("x", "PEC"))
    assert not _symmetry.is_pec(gfem.SymmetryPlane("x", "PMC"))


def test_describe_and_repr_name_the_both_plane(mesh):
    model = _model(mesh, BOTH_X)
    assert _symmetry.describe(BOTH_X, model.mesh) == (
        'the "both" symmetry plane x = 0 m'
    )
    assert "both  x = 0 m" in repr(model)
    # the PMC wall of a sector is not a default of the split model
    assert "symmetry_x" not in model.default_pmc
    assert model.mesh.surfaces[-1] == "symmetry_x"


def test_a_split_model_holds_no_wall_of_the_split_plane(mesh):
    model = _model(mesh, (BOTH_X, PEC_Y))
    assert model._derived_walls == ("symmetry_y",)
    assert [type(b).__name__ for b in model.boundaries] == ["PEC"]
    assert model._split == ()


def test_the_split_guard_finds_no_raw_wall_comparison():
    """Every wall test goes through ``is_pec``: a split plane must not read as PMC.

    A comparison such as ``plane.wall == "PEC"`` with an implicit PMC ``else``
    would take a ``"both"`` plane for PMC without a word. Only the two helpers
    that define the wall test may compare it.
    """
    comparison = re.compile(r"\.wall\s*[!=]=|\bwall\s*[!=]=\s*[\"']P")
    found = []
    for path in sorted(SRC.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        skipped = set()
        if path.name == "_symmetry.py":
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.FunctionDef) and node.name in {
                    "is_pec",
                    "is_split",
                }:
                    skipped.update(range(node.lineno, node.end_lineno + 1))
        found += [
            f"{path.relative_to(SRC)}:{n}: {line.strip()}"
            for n, line in enumerate(lines, 1)
            if n not in skipped and comparison.search(line)
        ]
    assert not found, "\n".join(found)


# --- build -----------------------------------------------------------------------


def test_a_user_item_on_a_split_plane_surface_is_refused(tmp_path):
    named = box_mesh(tmp_path / "named.msh", surface=_at("x"))
    with pytest.raises(ValueError, match="PEC wall in one sector and a PMC wall"):
        _model(named, BOTH_X, boundaries=[gfem.PEC("mid")])
    with pytest.raises(ValueError, match="PEC wall in one sector and a PMC wall"):
        _model(named, BOTH_X, boundaries=[gfem.PMC("mid")])


def test_a_sheet_in_a_split_plane_is_not_supported(tmp_path):
    named = box_mesh(tmp_path / "named.msh", surface=_at("x"))
    sheet = gfem.Conductor("mid", conductivity=5.8e7, thickness=1e-6)
    with pytest.raises(NotImplementedError, match="sheet in a split symmetry plane"):
        _model(named, BOTH_X, boundaries=[sheet])


def test_a_surface_partly_on_a_split_plane_needs_a_name_of_its_own(tmp_path):
    # the x = 0 and the x = 2 faces share one name: only half lie on the plane,
    # which a PEC sector would leave open
    both_ends = box_mesh(
        tmp_path / "ends.msh",
        surface=lambda c: "ends" if min(abs(c[0]), abs(c[0] - 2.0)) < 1e-9 else "",
    )
    with pytest.raises(ValueError, match=r"lies partly on the .both. symmetry plane"):
        _model(both_ends, BOTH_X)


def test_a_port_does_not_stop_the_build_of_a_split_model(tmp_path):
    named = box_mesh(tmp_path / "port.msh", surface=_at("z", name="p"))
    port = gfem.LumpedPort("p1", "p", direction="+x", resistance=50.0)
    model = _model(named, BOTH_X, ports=[port])
    assert model.ports == (port,)


# --- characters and sector models ----------------------------------------------


def test_the_sector_order_is_binary_with_pmc_first(mesh):
    assert _split.sectors(_model(mesh, BOTH_X)) == ((1,), (-1,))
    assert _split.sectors(_model(mesh, (BOTH_X, BOTH_Y))) == (
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    )
    three = _split.sectors(_model(mesh, (BOTH_X, BOTH_Y, BOTH_Z)))
    assert len(three) == 8
    assert three[0] == (1, 1, 1)
    assert three[1] == (1, 1, -1)
    assert three[4] == (-1, 1, 1)
    assert three[-1] == (-1, -1, -1)
    assert len(set(three)) == 8


def test_only_the_split_planes_carry_characters(mesh):
    mixed = _model(mesh, (BOTH_X, PEC_Y))
    assert _split.sectors(mixed) == ((1,), (-1,))
    assert [p.axis for p in _split.split_planes(mixed)] == ["x"]
    assert _split.sectors(_model(mesh, PEC_Y)) == ((),)
    assert not _split.is_split_model(_model(mesh, PEC_Y))


def test_a_sector_gives_each_split_plane_the_wall_of_its_character(mesh):
    model = _model(mesh, (BOTH_X, BOTH_Y, gfem.SymmetryPlane("z", "PMC")))
    sector = _split._sector(model, (-1, 1))
    assert [p.wall for p in sector.symmetry_planes] == ["PEC", "PMC", "PMC"]
    assert [p.wall for p in sector._split] == ["both", "both", "PMC"]
    assert [type(b).__name__ for b in sector.boundaries] == ["PEC", "PMC", "PMC"]
    assert sector._derived_walls == ("symmetry_x", "symmetry_y", "symmetry_z")
    # the split model itself is not changed
    assert [p.wall for p in model.symmetry_planes] == ["both", "both", "PMC"]
    assert model._split == ()


def test_a_sector_needs_one_sign_per_split_plane(mesh):
    model = _model(mesh, (BOTH_X, PEC_Y))
    with pytest.raises(
        ValueError, match=r"one sign.*per split plane: this model has 1"
    ):
        _split._sector(model, (1, 1))
    with pytest.raises(ValueError, match="one sign"):
        _split._sector(model, (0,))


def test_sectors_share_what_the_split_model_holds_by_identity(tmp_path):
    named = box_mesh(tmp_path / "pml.msh", surface=_at("z", 1.0, name="top"))
    model = _model(named, BOTH_X, boundaries=[gfem.PEC("top")])
    even, odd = (_split._sector(model, chi) for chi in _split.sectors(model))
    for sector in (even, odd):
        assert sector.mesh is model.mesh
        assert sector._domains is model._domains
        assert sector._domain is model._domain
        assert sector._layers is model._layers
        assert sector.materials is model.materials
        assert all(sector.materials[k] is model.materials[k] for k in MATERIALS)
        assert sector.ports is model.ports
        assert sector.boundaries[0] is model.boundaries[0]  # the user's PEC
    assert [type(b).__name__ for b in even.boundaries] == ["PEC", "PMC"]
    assert [type(b).__name__ for b in odd.boundaries] == ["PEC", "PEC"]
    assert even is not odd


def test_a_sector_is_built_once_per_model_and_character(mesh):
    model = _model(mesh, BOTH_X)
    first = _split._sector(model, (1,))
    assert _split._sector(model, (1,)) is first
    assert _split._sector(model, (-1,)) is not first
    assert _split._sector(model, (1,), robin_leads=(("p", 1),)) is not first
    other = _model(mesh, BOTH_X)
    assert _split._sector(other, (1,)) is not first


def test_the_sector_records_survive_the_pytree_round_trip(mesh):
    model = _model(mesh, (BOTH_X, PEC_Y))
    sector = _split._sector(model, (-1,), robin_leads=(("p", "lead", (1,)),))
    leaves, tree = jax.tree.flatten(sector)
    back = jax.tree.unflatten(tree, leaves)
    assert back._split == sector._split
    assert back._robin_leads == (("p", "lead", (1,)),)
    assert back.symmetry_planes == sector.symmetry_planes
    # the split model's own records are empty and stay so
    leaves, tree = jax.tree.flatten(model)
    again = jax.tree.unflatten(tree, leaves)
    assert again._split == ()
    assert again._robin_leads == ()
    assert again.symmetry_planes == model.symmetry_planes


# --- projection of the sources ---------------------------------------------------

#: The unit box's tolerance-free positions: in the plane x = 0, and off it.
ON = (0.0, 0.3, 0.4)
OFF = (0.5, 0.3, 0.4)


def _projected(model, source, chi):
    (out,) = _split.project_sources(model, [source], chi) or (None,)
    return out


@pytest.fixture(scope="module")
def one(mesh):
    return _model(mesh, BOTH_X)


@pytest.fixture(scope="module")
def two(tmp_path_factory):
    return _model(
        box_mesh(tmp_path_factory.mktemp("two") / "b.msh", y=(0.0, 1.0, 2.0)),
        (BOTH_X, BOTH_Y),
    )


@pytest.mark.parametrize(
    ("magnetic", "chi", "moment"),
    [
        # the electric moment keeps its tangential part in a PMC sector and its
        # normal part in a PEC one; the magnetic moment the opposite
        (False, (1,), (0.0, 2.0, 3.0)),
        (False, (-1,), (1.0, 0.0, 0.0)),
        (True, (1,), (1.0, 0.0, 0.0)),
        (True, (-1,), (0.0, 2.0, 3.0)),
    ],
)
def test_a_dipole_in_the_plane_keeps_the_part_its_sector_carries(
    one, magnetic, chi, moment
):
    got = _projected(one, _dipole(ON, magnetic=magnetic), chi)
    assert got.moment == moment  # weight 1: no halving in the plane
    assert got.position == ON
    assert type(got).__name__ == ("MagneticDipole" if magnetic else "ElectricDipole")
    assert got.name == "d"


@pytest.mark.parametrize("chi", [(1,), (-1,)])
def test_a_dipole_off_the_plane_loads_both_sectors_with_half_of_itself(one, chi):
    got = _projected(one, _dipole(OFF, (1.0, 2.0j, 3.0)), chi)
    assert got.moment == (0.5, 1.0j, 1.5)


def test_a_moment_a_sector_cannot_carry_is_dropped_there(one):
    along_plane = _dipole(ON, (0.0, 2.0, 3.0))
    assert _projected(one, along_plane, (-1,)) is None
    assert _projected(one, along_plane, (1,)).moment == (0.0, 2.0, 3.0)
    normal = _dipole(ON, (1.0, 0.0, 0.0))
    assert _projected(one, normal, (1,)) is None
    assert _projected(one, normal, (-1,)).moment == (1.0, 0.0, 0.0)


def test_two_planes_multiply_their_projections(two):
    # on the x plane, off the y plane: the x projection, then half for y
    got = _projected(two, _dipole((0.0, 0.5, 0.4)), (1, -1))
    assert got.moment == (0.0, 1.0, 1.5)
    got = _projected(two, _dipole((0.0, 0.5, 0.4)), (-1, 1))
    assert got.moment == (0.5, 0.0, 0.0)
    # on both planes: tangential to x and normal to y keeps the y component only
    got = _projected(two, _dipole((0.0, 0.0, 0.4), (1.0, 2.0, 3.0)), (1, -1))
    assert got.moment == (0.0, 2.0, 0.0)
    # off both: a quarter
    got = _projected(two, _dipole((0.5, 0.5, 0.4)), (-1, -1))
    assert got.moment == (0.25, 0.5, 0.75)


def test_the_sectors_of_a_dipole_add_up_to_it(two):
    """The sum of the projections over the sectors is the source itself.

    :math:`\\sum_s P_s = 1`: moments on a plane split into the parts of each
    sector, moments off it into halves that add to the whole (the image is the
    other half) per plane, so the weights add to one for every position.
    """
    for position in ((0.0, 0.0, 0.4), (0.0, 0.5, 0.4), (0.5, 0.0, 0.4)):
        for magnetic in (False, True):
            source = _dipole(position, (1.0, 2.0, 3.0), magnetic=magnetic)
            share = np.zeros(3)
            for chi in _split.sectors(two):
                kept = _projected(two, source, chi)
                share += 0 if kept is None else np.abs(kept.moment)
            on = [abs(position[k]) < 1e-9 for k in (0, 1)]
            # a plane the dipole is off carries 1/2 per sector: 2 sectors give 1;
            # on it, the sectors partition the components: sum 1 per component
            assert np.allclose(share, [1.0, 2.0, 3.0]), (position, on, share)


LINE_ON = {"start": (0.0, 0.2, 0.4), "end": (0.0, 0.7, 0.4)}
LINE_OFF = {"start": (0.3, 0.2, 0.4), "end": (0.3, 0.7, 0.4)}
LINE_TOUCH = {"start": (0.0, 0.2, 0.4), "end": (0.3, 0.7, 0.4)}


def test_a_line_in_the_plane_is_loaded_in_the_pmc_sector_only(one):
    line = gfem.LineCurrent("i", current=2.0 - 1.0j, **LINE_ON)
    assert _projected(one, line, (1,)) is line
    assert _projected(one, line, (-1,)) is None


@pytest.mark.parametrize("ends", [LINE_OFF, LINE_TOUCH])
@pytest.mark.parametrize("chi", [(1,), (-1,)])
def test_a_line_off_or_touching_the_plane_carries_half_its_current(one, ends, chi):
    line = gfem.LineCurrent("i", current=2.0 - 1.0j, **ends)
    got = _projected(one, line, chi)
    assert complex(got.current) == 1.0 - 0.5j
    np.testing.assert_array_equal(got.start, line.start)
    np.testing.assert_array_equal(got.end, line.end)
    assert got.name == "i"
    assert complex(line.current) == 2.0 - 1.0j  # the user's source is untouched


def test_a_surface_current_off_the_plane_carries_half_its_density(one):
    patch = gfem.SurfaceCurrent(
        "k",
        corner=(0.3, 0.2, 0.2),
        sides=((0.0, 0.5, 0.0), (0.0, 0.0, 0.5)),
        density=(0.0, 1.0 + 1.0j, 0.0),
    )
    for chi in ((1,), (-1,)):
        got = _projected(one, patch, chi)
        assert tuple(got.density) == (0.0, 0.5 + 0.5j, 0.0)


def test_a_traced_current_stays_traced_through_the_half(one, two):
    def amplitude(model, chi, a):
        line = gfem.LineCurrent("i", current=a * (1.0 + 2.0j), **LINE_OFF)
        got = _projected(model, line, chi)
        return got.current_re, got.current_im

    d_re, d_im = jax.jacobian(lambda a: jnp.stack(amplitude(one, (-1,), a)))(3.0)
    assert (float(d_re), float(d_im)) == (0.5, 1.0)
    # two planes: a quarter (a power of two, so exact)
    d_re, d_im = jax.jacobian(lambda a: jnp.stack(amplitude(two, (1, -1), a)))(3.0)
    assert (float(d_re), float(d_im)) == (0.25, 0.5)
    # a line in the plane, kept in the PMC sector, is the traced source itself
    on = jax.grad(
        lambda a: (
            _projected(
                one, gfem.LineCurrent("i", current=a + 0j, **LINE_ON), (1,)
            ).current_re
        )
    )(3.0)
    assert float(on) == 1.0


# --- refusals ------------------------------------------------------------------


def _solve(model, **kwargs):
    return gfem.solve(model, gfem.Driven([F], **kwargs), options=OPTIONS)


def test_an_incident_field_on_a_split_model_is_refused(one):
    wave = gfem.PlaneWave("w", theta=0.1, phi=0.0, polarization="TE")
    with pytest.raises(NotImplementedError, match="incident field on a split symmetry"):
        _solve(one, sources=[wave])


def test_a_surface_current_in_the_plane_is_refused(one):
    patch = gfem.SurfaceCurrent(
        "k",
        corner=(0.0, 0.2, 0.2),
        sides=((0.0, 0.5, 0.0), (0.0, 0.0, 0.5)),
        density=(0.0, 1.0, 0.0),
    )
    with pytest.raises(NotImplementedError, match="surface current in a split"):
        _solve(one, sources=[patch])


@pytest.mark.parametrize(
    "source",
    [
        _dipole((-0.3, 0.3, 0.4)),
        gfem.LineCurrent("i", start=(-0.3, 0.2, 0.4), end=(-0.3, 0.7, 0.4), current=1),
    ],
)
def test_a_source_beyond_the_plane_names_the_mirror_remedy(one, source):
    with pytest.raises(ValueError, match="mirror image on the meshed side") as info:
        _solve(one, sources=[source])
    assert 'the "both" symmetry plane x = 0 m' in str(info.value)
    assert "lies outside the mesh" in str(info.value)


def test_a_current_with_staged_positions_is_refused(one):
    # under jax.grad the values are readable (a constant of the derivative);
    # jax.jit stages them, so there is no value to test against the plane
    def run(x):
        line = gfem.LineCurrent(
            "i", start=(x, 0.2, 0.4), end=(0.3, 0.7, 0.4), current=1.0
        )
        _split.check_sources(one, [line])
        return x

    with pytest.raises(NotImplementedError, match="positions staged by"):
        jax.jit(run)(0.1)


def test_a_polarization_source_keeps_its_refusal(one):
    # check_source refuses it before the geometry is read; no pump is needed
    source = object.__new__(gfem.PolarizationSource)
    object.__setattr__(source, "name", "chi2")
    with pytest.raises(NotImplementedError, match="PolarizationSource 'chi2'"):
        _split.check_sources(one, [source])


@pytest.mark.parametrize(
    "problem", [gfem.Eigenmode(1e9, n_modes=1), gfem.PortMode("p1", [F])]
)
def test_modes_on_a_split_model_are_refused_with_the_per_wall_remedy(one, problem):
    with pytest.raises(NotImplementedError, match="already of one parity") as info:
        gfem.solve(one, problem, options=OPTIONS)
    assert type(problem).__name__ in str(info.value)
    assert "PEC or PMC" in str(info.value)


def test_another_problem_on_a_split_model_is_refused(one):
    with pytest.raises(NotImplementedError, match=r"does not honour.*Driven alone"):
        gfem.solve(one, gfem.Electrostatic(terminals={"a": "mid"}), options=OPTIONS)


def test_adjoint_loads_and_mesh_refinement_on_a_split_model_are_refused(one):
    with pytest.raises(
        NotImplementedError, match=r"refine_mesh on a model with a split"
    ):
        gfem.refine_mesh(one, gfem.Driven([F]))
    from gfem.solve import _solve as solve_with_loads

    with pytest.raises(NotImplementedError, match="adjoint_loads"):
        solve_with_loads(
            one,
            gfem.Driven([F], sources=[_dipole(OFF)]),
            adjoint_loads=[object()],
        )


def test_kept_fields_on_a_split_model_are_refused_for_now(one):
    with pytest.raises(
        NotImplementedError, match="keep_fields on a model with a split"
    ):
        _solve(one, sources=[_dipole(OFF)], keep_fields=True)


# --- cut lumped ports ----------------------------------------------------------


def _gap_mesh(tmp_path, *, name="gap", near=lambda c: c[0] < 1.0):
    """The unit box; ``port`` the faces of z = 0 that ``near`` accepts."""
    return box_mesh(
        tmp_path / f"{name}.msh",
        surface=lambda c: "port" if abs(c[2]) < 1e-9 and near(c) else "",
    )


def _port_model(mesh, planes, port):
    return _model(mesh, planes, ports=[port])


def _lumped(direction, surface="port"):
    return gfem.LumpedPort("p1", surface, direction=direction, resistance=50.0)


@pytest.mark.parametrize(
    ("planes", "direction", "chi"),
    [
        (BOTH_X, "y", (1,)),  # in the plane x = 0: PMC keeps the voltage
        (BOTH_X, "x", (-1,)),  # along the normal: PEC keeps it
        (BOTH_X, "-x", (-1,)),
        (BOTH_Y, "x", (1,)),
        (BOTH_Y, "y", (-1,)),
        ((BOTH_X, BOTH_Y), "x", (-1, 1)),
        ((BOTH_X, BOTH_Y), "y", (1, -1)),
    ],
)
def test_a_cut_lumped_port_is_excited_in_the_sector_that_keeps_its_voltage(
    tmp_path, planes, direction, chi
):
    model = _port_model(_gap_mesh(tmp_path), planes, _lumped(direction))
    _symmetry.check_split_ports(model)
    assert _symmetry.lumped_character(model, model.ports[0]) == chi


def test_a_lumped_port_off_the_split_plane_keeps_its_voltage_in_every_sector(
    tmp_path,
):
    # the plane x = 0 lies off the port (x > 1): the port is imaged, and both
    # sectors keep its voltage, so the character is +1 on that plane
    mesh = _gap_mesh(tmp_path, near=lambda c: c[0] > 1.0)
    model = _port_model(mesh, BOTH_X, _lumped("y"))
    _symmetry.check_split_ports(model)
    assert _symmetry.port_cuts(model, model.ports[0]) == (False,)
    assert _symmetry.lumped_character(model, model.ports[0]) == (1,)
    assert _symmetry.port_images(model, model.ports[0]) == (("p1~x", (0,)),)


def test_an_oblique_direction_across_a_split_plane_is_refused(tmp_path):
    model = _port_model(_gap_mesh(tmp_path), BOTH_X, _lumped((0.5, 1.0, 0.0)))
    with pytest.raises(ValueError, match=r"neither in the plane nor along"):
        _symmetry.check_split_ports(model)


def test_a_lumped_port_tilted_from_the_split_plane_is_refused(tmp_path):
    import structured_meshes as sm

    nodes, *rest = sm.structured(
        (np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0])),
        lambda _: "box",
        lambda c: "port" if abs(c[2]) < 1e-9 and c[0] < 1 else "",
    )
    nodes = nodes.copy()
    # z -> z + 0.2 x tilts the element 11 degrees off the plane's tangent
    nodes[:, 2] += 0.2 * nodes[:, 0]
    path = tmp_path / "tilt.msh"
    sm.write_msh22(path, (nodes, *rest))
    mesh = gfem.Mesh.from_gmsh(path, length_unit="m")
    with pytest.raises(ValueError, match="tilted"):
        _symmetry.check_split_ports(_port_model(mesh, BOTH_X, _lumped("y")))


def test_a_port_mixing_cut_and_off_plane_elements_is_refused(tmp_path):
    mesh = box_mesh(
        tmp_path / "two.msh",
        surface=lambda c: (
            "near"
            if abs(c[2]) < 1e-9 and c[0] < 1.0
            else "far"
            if abs(c[2] - 1.0) < 1e-9 and c[0] > 1.0
            else ""
        ),
    )
    port = gfem.LumpedPort("p1", ("near", "far"), direction=("y", "y"))
    with pytest.raises(ValueError, match=r"cuts and others it does not"):
        _symmetry.check_split_ports(_port_model(mesh, BOTH_X, port))


def test_elements_of_different_parity_across_a_split_plane_are_refused(tmp_path):
    mesh = box_mesh(
        tmp_path / "two.msh",
        surface=lambda c: (
            "a"
            if abs(c[2]) < 1e-9 and c[0] < 1.0
            else "b"
            if abs(c[2] - 1.0) < 1e-9 and c[0] < 1.0
            else ""
        ),
    )
    port = gfem.LumpedPort("p1", ("a", "b"), direction=("y", "x"))
    with pytest.raises(ValueError, match=r"different directions"):
        _symmetry.check_split_ports(_port_model(mesh, BOTH_X, port))


def test_a_wave_port_surface_cut_in_part_is_refused(tmp_path):
    # two pieces of one surface: the first meets x = 0, the second does not
    mesh = box_mesh(
        tmp_path / "pieces.msh",
        x=(0.0, 1.0, 2.0, 3.0),
        surface=lambda c: (
            "port" if abs(c[2]) < 1e-9 and (c[0] < 1.0 or c[0] > 2.0) else ""
        ),
    )
    model = _model(mesh, BOTH_X, ports=[gfem.WavePort("p1", "port")])
    with pytest.raises(ValueError, match=r"cut by .* in some pieces only"):
        _symmetry.check_split_ports(model)


def test_lumped_extent_follows_the_geometry_under_either_sector_wall(tmp_path):
    # the same cut element, direction in the plane (spread) or along its
    # normal (stretch), whichever wall the sector gives the plane
    mesh = _gap_mesh(tmp_path)
    for direction, want in (("y", (1, 2, 1)), ("x", (1, 1, 2))):
        for chi in ((1,), (-1,)):
            sector = _split._sector(_model(mesh, BOTH_X), chi)
            got = _symmetry.lumped_extent(sector, "port", _unit(direction))
            assert got == want, (direction, chi, got)


def test_lumped_extent_counts_only_the_fixed_planes_off_the_element(tmp_path):
    # the element (on z = 0) is cut by the split plane x = 0 and does not
    # touch the fixed plane z = 1: one fixed plane off it, two images
    mesh = _gap_mesh(tmp_path)
    fixed = gfem.SymmetryPlane("z", "PMC", position=1.0)
    split = _model(mesh, (BOTH_X, fixed))
    sector = _split._sector(split, (-1,))
    assert _symmetry.lumped_extent(sector, "port", _unit("x")) == (2, 1, 2)


def _unit(direction):
    return {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0)}[direction]


def test_the_remedies_of_the_wrong_wall_name_the_split(mesh):
    pec = _model(mesh, gfem.SymmetryPlane("x", "PEC"))
    with pytest.raises(ValueError, match=r'wall="both"'):
        _symmetry.check_source(_dipole(ON, (0.0, 2.0, 3.0)), pec)
    line = gfem.LineCurrent("i", current=1.0, **LINE_ON)
    with pytest.raises(ValueError, match=r'wall="both"'):
        _symmetry.check_current(line, pec)


def test_the_fixed_checks_skip_a_split_plane(one):
    # a moment a fixed wall would refuse, and a line a PEC wall would short
    _symmetry.check_source(_dipole(ON, (0.0, 2.0, 3.0)), one)
    _symmetry.check_current(gfem.LineCurrent("i", current=1.0, **LINE_ON), one)


# --- the codec and the solve key -------------------------------------------------


def test_a_split_plane_round_trips_through_a_job(mesh, tmp_path):
    model = _model(mesh, (BOTH_X, PEC_Y))
    job = gfem.Job(model, gfem.Driven([F], sources=[_dipole(OFF)]), OPTIONS)
    back = gfem.Job.from_json(job.to_json(tmp_path / "job.json"))
    assert back.model.symmetry_planes == model.symmetry_planes
    assert [p.wall for p in back.model.symmetry_planes] == ["both", "PEC"]
    assert back.model._derived_walls == model._derived_walls
    assert back.problem == job.problem


def test_a_sector_is_keyed_by_the_split_model_and_its_character(mesh):
    model = _model(mesh, BOTH_X)
    problem = gfem.Driven([F], sources=[_dipole(OFF)])
    whole, _ = _solve_cache.solve_key(model, problem, OPTIONS)
    even, _ = _solve_cache.solve_key(model, problem, OPTIONS, part=(1,))
    odd, _ = _solve_cache.solve_key(model, problem, OPTIONS, part=(-1,))
    assert len({whole, even, odd}) == 3
    assert _solve_cache.solve_key(model, problem, OPTIONS, part=(1,))[0] == even
    # the key of a solve with no part is the key it always was
    assert _solve_cache.solve_key(model, problem, OPTIONS, part=None)[0] == whole


def test_a_split_solve_hits_only_when_every_sector_hits(mesh, tmp_path):
    model = _model(mesh, BOTH_X)
    problem = gfem.Driven([F], sources=[_dipole(OFF)])
    cache = _solve_cache.SolveCache(tmp_path / "cache")
    children = [cache.sector(model, chi) for chi in _split.sectors(model)]
    assert [c._keyed[1] for c in children] == [(1,), (-1,)]
    for states, want in (
        (("hit", "hit"), "hit"),
        (("hit", "miss"), "miss"),
        (("miss", "miss"), "miss"),
        (("hit", "bypass"), "bypass"),
    ):
        fresh = _solve_cache.SolveCache(tmp_path / "cache")
        for child, state in zip(children, states, strict=True):
            child.status = state
            child.solved = {"device": "cpu", "ranks": 1, "wall_time_s": 0.0}
        fresh.absorb(children, model, problem, OPTIONS)
        assert fresh.status == want
        report = fresh.report()
        assert report["status"] == want
        assert (report["key"] is None) == (want == "bypass")
        assert ("solved" in report) == (want == "hit")


def test_a_generic_point_lies_strictly_inside_one_cell(tmp_path):
    plate = plate_mesh(tmp_path / "plate.msh", half_x=True)
    w, d, length = 40e-6, 10e-6, 20e-6
    point = (-0.137 * w, 0.41 * d, 0.29 * length)
    assert 0 <= interior_point(plate, point) < len(plate.tetrahedra)
    # a node, an edge midpoint and a point on a cell's diagonal face are refused
    for bad in ((-w / 2, 0.0, 0.0), (-w / 4, d / 2, length / 2), (-w / 4, d / 2, 0.0)):
        with pytest.raises(AssertionError):
            interior_point(plate, bad)


# --- the Robin lead across sectors ---------------------------------------------


@pytest.fixture(scope="module")
def plate_half(tmp_path_factory):
    return plate_mesh(tmp_path_factory.mktemp("lead") / "half.msh", half_x=True)


LEAD = ("port1", gfem.WavePort("p1", "port1"), (1,))


def test_a_surface_that_only_carries_a_borrowed_robin_term_is_covered(plate_half):
    model = split_plate_model(plate_half, (BOTH_X,), ports=False)
    bare = _split._sector(model, (-1,))
    assert {"port1", "port2"} <= set(bare.default_pmc)
    borrowing = _split._sector(model, (-1,), robin_leads=(LEAD,))
    assert "port1" not in borrowing.default_pmc
    assert "port2" in borrowing.default_pmc
    # the leads are a record of the sector, not of the model it came from
    assert model.default_pmc == bare.default_pmc


def test_the_sibling_of_a_sector_has_the_other_walls_and_no_leads(plate_half):
    model = split_plate_model(plate_half, (BOTH_X,), ports=False)
    odd = _split._sector(model, (-1,), robin_leads=(LEAD,))
    even = _split.sibling(odd, (1,))
    assert even.symmetry_planes == _split._sector(model, (1,)).symmetry_planes
    assert even._split == model.symmetry_planes
    assert even._robin_leads == ()
    assert even.mesh is odd.mesh
    assert _split.sibling(odd, (1,)) is even
    # a sector is its own sibling's sibling: the walls follow the character only
    assert _split.sibling(even, (-1,)).symmetry_planes == odd.symmetry_planes
    with pytest.raises(ValueError, match="one sign"):
        _split.sibling(odd, (1, 1))
    with pytest.raises(ValueError, match="needs a sector model"):
        _split.sibling(model, (1,))


def test_the_ghost_gamma_is_sliced_with_the_grid_and_a_robin_only_surface_has_no_rows():
    from gfem._sweep.port_mode import GHOST_GAMMA, rows_of

    gamma = np.arange(5.0) + 0j
    rows = rows_of({GHOST_GAMMA: gamma}, [1, 3])
    np.testing.assert_array_equal(rows[GHOST_GAMMA], gamma[[1, 3]])


def test_the_plate_mesh_names_the_side_strips_and_cuts_at_half_length(tmp_path):
    full = plate_mesh(tmp_path / "full.msh", mirror_z=True, side=True)
    assert {"side", "side_m", "port1", "port2"} <= set(full.surfaces)
    half = plate_mesh(tmp_path / "half.msh", half_x=True, half_z=True, side=True)
    assert "port2" not in half.surfaces
    assert "side_m" not in half.surfaces
    nodes = np.asarray(half.imported_nodes, float)
    assert nodes[:, 2].max() == pytest.approx(10e-6, rel=1e-12)  # m: L / 2
    plain = plate_mesh(tmp_path / "plain.msh", half_x=True)
    assert "side" not in plain.surfaces


# --- the rank merge of the wave ports -------------------------------------------
#
# Synthetic eigenvalue lists: lam = -beta^2 per unit^2 (negative for a
# propagating mode), best rank first in each sector, the shift below every lam.
# The merge reads only the key 1/(lam - shift) and the propagation constants,
# so the values are exact decimal fractions and every tie below is exact or
# 1e-6 apart, far from the degeneracy tolerance of 1e-8.

SHIFT = -10.0


def test_merge_ranks_the_sectors_modes_by_the_sweep_key():
    even = (np.array([-4.0, -1.0]), 2)
    odd = (np.array([-2.0, -0.5]), 2)
    merged = _split.merge_modes([even, odd], 4, shift=SHIFT)
    # the more negative lam (the larger beta) ranks first: -4, -2, -1, -0.5
    assert merged == ((0, 1), (1, 1), (0, 2), (1, 2))
    assert _split.merge_modes([even, odd], 3, shift=SHIFT) == merged[:3]


def test_merge_breaks_a_tie_across_sectors_by_sector_order_pmc_first():
    # equal beta to 1e-12 relative, well inside the degeneracy tolerance 1e-8
    pmc = (np.array([-4.0, -1.0]), 2)
    pec = (np.array([-4.0 * (1 + 2e-12), -0.5]), 2)
    for lists in ([pmc, pec], [pec, pmc]):
        merged = _split.merge_modes(lists, 2, shift=SHIFT)
        # whichever sector is first in the list is first: sector order, not value
        assert merged == ((0, 1), (1, 1))
    # the tie is not a window: a gap of 1e-6 relative is ordered by value
    apart = (np.array([-4.0 * (1 + 2e-6), -0.5]), 2)
    assert _split.merge_modes([pmc, apart], 2, shift=SHIFT) == ((1, 1), (0, 1))


def test_merge_puts_the_evanescent_after_the_propagating_by_descending_lam():
    # one propagating mode each; the evanescent lam > 0 follow, the smaller first
    first = (np.array([-3.0, 2.0]), 1)
    second = (np.array([-1.0, 1.0]), 1)
    merged = _split.merge_modes([first, second], 4, shift=SHIFT)
    assert merged == ((0, 1), (1, 1), (1, 2), (0, 2))


def test_merge_keeps_the_error_of_a_degenerate_pair_in_one_sector():
    clash = (np.array([-4.0, -4.0 * (1 + 2e-12)]), 2)
    other = (np.array([-1.0]), 1)
    with pytest.raises(PortModeError, match=r"one parity sector.*wall=\"both\""):
        _split.merge_modes([clash, other], 2, shift=SHIFT, surface="port1")
    # a clash below the ranks wanted is not one
    top = (np.array([-9.0]), 1)
    assert _split.merge_modes([top, clash], 1, shift=SHIFT) == ((0, 1),)


def test_merge_names_the_surface_when_the_sectors_hold_too_few_modes():
    with pytest.raises(PortModeError, match=r"'port1' has 3 modes.*4 ranks"):
        _split.merge_modes(
            [(np.array([-1.0, -2.0]), 2), (np.array([-3.0]), 1)],
            4,
            shift=SHIFT,
            surface="port1",
        )


def test_the_degenerate_remedy_names_the_split_plane():
    from gfem._sweep.port_mode import _DEGENERATE_REMEDY

    assert 'wall="both"' in _DEGENERATE_REMEDY


# --- PortModeResult.walls --------------------------------------------------------


def _mode(**kwargs):
    return gfem.PortModeResult(
        port="p",
        mode=1,
        frequency=jnp.array([F]),
        gamma=jnp.array([1j]),
        Z_PV=jnp.array([np.nan]),
        residual=jnp.zeros(1),
        solved=jnp.array([True]),
        **kwargs,
    )


def test_walls_default_to_none_and_round_trip_through_the_codec(tmp_path):
    from gfem import _codec

    assert _mode().walls == {}
    for walls in ({}, {"x": "PMC"}, {"x": "PMC", "y": "PEC"}):
        result = _mode(walls=walls)
        context = _codec.Context(tmp_path)
        encoder = _codec.Encoder(context)
        doc = json.loads(json.dumps(encoder.encode(result)))
        back = _codec.Decoder(context, encoder.arrays).decode(doc)
        assert dict(back.walls) == walls
        stored = next(
            v
            for v in _walk(doc)
            if isinstance(v, dict) and v.get("$type") == "PortModeResult"
        )
        # an unsplit result writes what it always wrote: no key
        assert ("walls" in stored) == bool(walls)


def _walk(node):
    yield node
    if isinstance(node, dict):
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


# --- what a split solve with wave ports refuses before any sector is solved -------


def test_excite_is_validated_against_the_full_port_list(plate_half):
    model = split_plate_model(plate_half, (BOTH_X,))
    problem = gfem.Driven(PLATE_F, excite=("p1", "nope"))
    with pytest.raises(ValueError, match=r"excite names port 'nope'.*'p1', 'p2'"):
        gfem.solve(model, problem, options=OPTIONS)


def test_a_wave_port_off_the_split_plane_is_listed_with_its_image(tmp_path):
    # the side strip lies on x = -W / 2, off the plane x = 0
    side = plate_mesh(tmp_path / "side.msh", half_x=True, side=True)
    model = split_plate_model(side, (BOTH_X,), side=True)
    names = [c.name for c in _split.copies(model)]
    assert names == ["p1", "p2", "out", "out~x"]
    problem = gfem.Driven(PLATE_F, excite=("p1", "nope"))
    with pytest.raises(ValueError, match=r"excite names port 'nope'.*'out~x'"):
        gfem.solve(model, problem, options=OPTIONS)


def _corner_model(tmp_path, planes, **port_kwargs):
    """A port on the face x = 2 over y, z > 1: no plane at 0 cuts it."""
    mesh = box_mesh(
        tmp_path / "corner.msh",
        x=(0.0, 1.0, 2.0),
        y=(0.0, 1.0, 2.0),
        z=(0.0, 1.0, 2.0),
        surface=lambda c: "out" if c[0] > 1.9 and c[1] > 1 and c[2] > 1 else "",
    )
    return _model(mesh, planes, ports=[gfem.WavePort("p", "out", **port_kwargs)])


def test_the_images_of_a_port_come_in_the_order_x_y_z_xy_xz_yz_xyz(tmp_path):
    model = _corner_model(tmp_path, (BOTH_X, BOTH_Y, BOTH_Z))
    port = model.ports[0]
    assert _symmetry.port_cuts(model, port) == (False, False, False)
    images = _symmetry.port_images(model, port)
    assert [n for n, _ in images] == [
        f"p~{a}" for a in ("x", "y", "z", "xy", "xz", "yz", "xyz")
    ]
    assert [g for _, g in images] == [
        (0,),
        (1,),
        (2,),
        (0, 1),
        (0, 2),
        (1, 2),
        (0, 1, 2),
    ]
    # the copies are the meshed port, then its images: 8 for |G/H| = 8
    assert [c.name for c in _split.copies(model)] == ["p"] + [n for n, _ in images]


def test_a_port_with_no_split_plane_has_no_image(tmp_path):
    model = _corner_model(tmp_path, ())
    assert _symmetry.port_images(model, model.ports[0]) == ()


def test_a_port_named_like_an_image_is_refused_at_build(tmp_path):
    mesh = box_mesh(
        tmp_path / "two.msh",
        x=(0.0, 1.0, 2.0),
        surface=lambda c: (
            "out" if c[0] > 1.9 else "p" if abs(c[2]) < 1e-9 and c[0] < 1 else ""
        ),
    )
    with pytest.raises(ValueError, match=r"image port 'p~x'.*port 'p~x'"):
        _model(
            mesh,
            (BOTH_X,),
            ports=[gfem.WavePort("p", "out"), gfem.WavePort("p~x", "p")],
        )


def test_a_kept_modes_port_with_an_image_is_not_implemented(tmp_path):
    from slab2d import write_slab

    mesh = gfem.Mesh.from_gmsh(
        write_slab(
            tmp_path / "half.msh",
            0.4,
            0.6,
            h_core=0.1,
            h_clad=0.3,
            length=0.8,
            n_x=4,
            mirror_x=True,
            half_x=True,
        ),
        length_unit="um",
    )
    plane = gfem.SymmetryPlane("x", "both", position=0.4e-6)
    model = gfem.Model(
        mesh,
        materials={"core": gfem.Material(eps_r=12.0), "clad": gfem.Material(eps_r=2.1)},
        ports=list(gfem.WavePort.kept_modes("sec", "port1", 1)),
        symmetry_planes=(plane,),
    )
    with pytest.raises(NotImplementedError, match=r"kept_modes.*imaged"):
        _symmetry.check_split_ports(model)


def test_a_port_beside_a_split_plane_is_not_cut_by_it(tmp_path):
    # no plane cuts the corner port, so a sector section of it is not folded
    base = _corner_model(tmp_path, (BOTH_X, BOTH_Y))
    assert _symmetry.cutting(base, "out") == ()
    assert _symmetry.port_cuts(base, base.ports[0]) == (False, False)


def test_image_polarity_reflects_the_point_and_the_direction():
    plane = _symmetry.SymmetryPlane("z", "both", position=2.0)
    port = gfem.WavePort("p", "s", polarity=((0.1, 0.2, 0.3), (0.0, 1.0, 1.0)))
    image = _split.image_wave_port(port, "p~z", [plane])
    point, direction = image.polarity
    np.testing.assert_allclose(point, (0.1, 0.2, 3.7), rtol=1e-15)
    # the port keeps the arrow as a unit vector: 1/sqrt(2) = 0.7071067811865476,
    # equal to a rounding of either side; 1e-15 is about 6 ulp (an ulp of 0.707
    # is 1.1e-16), the room for the sqrt and division roundings of a component
    np.testing.assert_allclose(
        direction, (0.0, 1 / np.sqrt(2), -1 / np.sqrt(2)), rtol=1e-15
    )
    assert image.name == "p~z"
    # a voltage path is reflected point by point, its order kept (the points
    # are one subtraction from the plane: exact to one rounding)
    path = gfem.WavePort("p", "s", voltage_path=((0.0, 0.0, 0.5), (0.0, 1.0, 0.25)))
    reflected = _split.image_wave_port(path, "p~z", [plane]).voltage_path
    np.testing.assert_allclose(
        reflected, ((0.0, 0.0, 3.5), (0.0, 1.0, 3.75)), rtol=1e-15
    )
    assert image.surface == "s"
    # a 2D line port's arrow is normal to the plane: R does not turn it
    line = gfem.WavePort("p", "s", polarity=((0.0, 0.0), "+z"))
    flat = _symmetry.SymmetryPlane("x", "both", position=1.0)
    ez = _split.image_wave_port(line, "p~x", [flat])
    assert tuple(ez.polarity[1]) == (0.0, 0.0, 1.0)
    assert ez.polarity[0][0] == 2.0


def test_keep_fields_stays_refused_with_wave_ports(plate_half):
    model = split_plate_model(plate_half, (BOTH_X,))
    problem = gfem.Driven(PLATE_F, keep_fields=True)
    with pytest.raises(
        NotImplementedError, match="keep_fields on a model with a split"
    ):
        gfem.solve(model, problem, options=OPTIONS)


def test_a_failing_sector_solve_leaves_no_partial_result_and_names_the_sector(
    plate_half, monkeypatch
):
    import importlib

    from gfem.errors import LinearSolverConvergenceError

    model = split_plate_model(plate_half, (BOTH_X,), ports=False)
    partial = object()

    def failing(*_args, **_kwargs):
        raise LinearSolverConvergenceError("no convergence", result=partial)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(importlib.import_module("gfem.solve"), "_solve", failing)
    with pytest.raises(LinearSolverConvergenceError) as caught:
        _split.solve_split(
            model,
            gfem.Driven(PLATE_F[:1]),
            options=gfem.SolverOptions(order=1, linear_solver="direct"),
            comm=None,
            adjoint_loads=None,
            cache=None,
        )
    # the sector's partial result is not the device's
    assert caught.value.result is None
    assert any("sector" in n and "(1,)" in n for n in caught.value.__notes__)
