"""A dispersive crystal beside the entry points that do not read it: clean errors.

`eps_r` is three principal values with a permittivity law among them. The 3D
driven, electrostatic and gradient paths read it; every other entry point that
would crash on the tuple (a `TypeError` or an `AttributeError` from deep in an
assembly) raises a named error that mentions the region (or, for a blend, its
end) and the limit, and the readers that refuse any anisotropic material keep
refusing it, now by name rather than by crash. No test here solves beyond a
one-element-thick line at order 2, so the checks are on the messages.
"""

import jax
import numpy as np
import periodic_cases as pc
import pytest
import structured_meshes as sm
from strip2d import write_strip

import gfem
from gfem import _refine, kerr

GHZ = 1e9
F = 7 * GHZ
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct", threads=1)


def _law(eps_inf):
    return gfem.PermittivityLaw(
        eps_inf=eps_inf,
        terms=[gfem.Lorentz(delta_eps=1.0, resonance_frequency=15 * GHZ, damping=0.0)],
    )


LAWS = (_law(2.0), _law(2.5), _law(3.0))
CRYSTAL = gfem.Material(eps_r=LAWS)
PER_AXIS = r"permittivity law per principal axis"


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("line") / "line.msh"
    sm.write_msh22(path, sm.strip_line(3.0, 2.0, 1.0, (3, 1, 1), core=(1.0, 2.0)))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _line(mesh, core):
    return gfem.Model(
        mesh,
        materials={"dielectric": gfem.Material(eps_r=4.0), "core": core},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )


@pytest.fixture(scope="module")
def model(mesh):
    return _line(mesh, CRYSTAL)


@pytest.fixture(scope="module")
def solved(model):
    problem = gfem.Driven(F, excite="p1", keep_fields=True)
    return gfem.solve(model, problem, options=OPTIONS)


# --- Floquet ports: the medium behind a face ------------------------------------------


@pytest.fixture(scope="module")
def cell(tmp_path_factory):
    return pc.f1_mesh(tmp_path_factory.mktemp("f1"))


@pytest.mark.parametrize("region", ["sub", "air"])
def test_a_floquet_port_refuses_a_law_per_axis_in_the_medium_behind_its_face(
    cell, region
):
    base = pc.f1(cell)
    materials = dict(base.materials) | {region: CRYSTAL}
    with pytest.raises(NotImplementedError, match=rf"region '{region}'.*{PER_AXIS}"):
        gfem.Model(
            cell,
            materials=materials,
            boundaries=base.boundaries,
            ports=base.ports,
        )


# --- fields and blends ----------------------------------------------------------------


@pytest.mark.parametrize("end", ["void", "solid"])
@pytest.mark.parametrize("scheme", ["linear", "index"])
def test_a_blend_refuses_a_law_per_axis_at_either_end_naming_it(end, scheme):
    ends = {"void": gfem.Material(eps_r=1.0), "solid": gfem.Material(eps_r=2.0)}
    ends[end] = CRYSTAL
    with pytest.raises(ValueError, match=rf"the {end} material.*{PER_AXIS}"):
        gfem.MaterialField.interpolate(np.full(4, 0.5), **ends, scheme=scheme)


def test_a_uniform_field_refuses_a_law_per_axis_naming_the_region():
    with pytest.raises(ValueError, match=rf"region 'core'.*{PER_AXIS}"):
        gfem.MaterialField.uniform("core", CRYSTAL)


# --- estimators -----------------------------------------------------------------------


def test_refine_mesh_refuses_a_law_per_axis_before_any_solve(model):
    with pytest.raises(
        gfem.MeshRefinementUnsupportedError, match=rf"Region 'core'.*{PER_AXIS}"
    ):
        gfem.refine_mesh(model, gfem.Driven(F), options=OPTIONS)


@pytest.mark.parametrize(
    "estimator",
    [
        gfem.FieldEstimator(),
        gfem.QuantityEstimator(objective=lambda r, _: abs(r.s.values[0, 0, 0])),
    ],
    ids=["field", "objective"],
)
def test_error_estimate_refuses_a_law_per_axis(model, solved, estimator):
    with pytest.raises(
        gfem.MeshRefinementUnsupportedError, match=rf"Region 'core'.*{PER_AXIS}"
    ):
        gfem.error_estimate(solved, estimator, model=model)


def test_refinement_checks_the_parameters_of_a_law_per_axis_for_tracers(mesh):
    def check(shift):
        laws = (_law(2.0 + shift), LAWS[1], LAWS[2])
        _refine._check_concrete(_line(mesh, gfem.Material(eps_r=laws)))
        return 0.0

    with pytest.raises(gfem.NonDifferentiableError, match="permittivity law"):
        jax.grad(check)(0.0)


# --- Kerr -----------------------------------------------------------------------------


def test_a_kerr_solve_refuses_a_law_per_axis_in_a_kerr_region(mesh):
    kerr_crystal = gfem.Material(eps_r=LAWS, nonlinear_index=1e-20)
    problem = gfem.KerrDriven(F, incident_power=1.0, excite="p1")
    with pytest.raises(NotImplementedError, match=rf"Region 'core'.*{PER_AXIS}"):
        gfem.solve(_line(mesh, kerr_crystal), problem, options=OPTIONS)


def test_the_kerr_overlap_refuses_a_law_per_axis_in_the_section():
    with pytest.raises(NotImplementedError, match=rf"region 'core'.*{PER_AXIS}"):
        kerr._region_permittivity(
            CRYSTAL,
            np.arange(3),
            np.array([F]),
            port="p",
            region="core",
            owner="gfem.kerr_nonlinearity",
        )


# --- heat -----------------------------------------------------------------------------


def test_the_dissipated_power_has_no_gradient_to_the_laws_of_a_crystal(model, solved):
    field = solved.e_field(F)

    def power(shift):
        laws = (_law(2.0 + shift), LAWS[1], LAWS[2])
        changed = model.with_material("core", gfem.Material(eps_r=laws))
        return sum(gfem.dissipated_power(field, model=changed).values())

    # the forward reads the law at the field's frequency and works
    assert np.isfinite(float(power(0.0)))
    with pytest.raises(
        gfem.NonDifferentiableError, match=rf"materials\['core'\].*{PER_AXIS}"
    ):
        jax.grad(power)(0.0)


# --- 2D -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "problem",
    [
        gfem.Driven(1e9, polarization="Ez"),
        gfem.PortMode("p", 1e9, polarization="Ez"),
    ],
    ids=["driven", "port mode"],
)
def test_a_2d_solve_refuses_a_law_per_axis_naming_the_region(tmp_path, problem):
    section = gfem.Mesh.from_gmsh(write_strip(tmp_path / "s.msh"), length_unit="um")
    materials = {name: gfem.Material(eps_r=2.0) for name in "abc"} | {"a": CRYSTAL}
    model = gfem.Model(section, materials=materials, boundaries=(gfem.PEC("outer"),))
    with pytest.raises(NotImplementedError, match=r"anisotropic material of 'a'"):
        gfem.solve(model, problem)


# --- readers that refuse an anisotropic material ---------------------------------


def test_a_dipole_in_a_crystal_region_is_refused_by_name(model):
    dipole = gfem.ElectricDipole(
        "d", position=(1.5e-3, 1e-3, 0.5e-3), moment=(0.0, 0.0, 1e-30)
    )
    with pytest.raises(ValueError, match=r"region 'core'.*anisotropic"):
        gfem.solve(model, gfem.Driven(F, sources=dipole), options=OPTIONS)


def test_a_temperature_rise_on_a_crystal_with_a_thermo_optic_coefficient_is_refused(
    mesh,
):
    hot = gfem.Material(eps_r=LAWS, thermo_optic_coefficient=1e-4)
    with pytest.raises(NotImplementedError, match=r"region 'core'.*anisotropic"):
        _line(mesh, hot).with_temperature_rise(np.ones(len(mesh.tetrahedra)))


def test_a_background_layer_of_a_crystal_is_refused():
    with pytest.raises(NotImplementedError, match=r"layer 0 is anisotropic"):
        gfem.Background(CRYSTAL)
