"""Every reader that takes mu_r as a number refuses a `gfem.PermeabilityLaw`.

Only 3D driven and eigenmode solves read a permeability law. Each other entry point
raises `NotImplementedError` (`TypeError` for a `gfem.MaterialField`) that
names the region and the permeability, instead of crashing on the law or
reading its high-frequency value as the permeability.
"""

import types

import numpy as np
import periodic_cases as pc
import pytest
import structured_meshes as sm
import wave_port_cases as wp
from line_port_cases import write_guide

import gfem
from gfem import _heat2d, _optical_shift
from gfem._engine import heat, terms
from gfem._engine import optical_force as force
from gfem.measurements import _refuse_law_sides

RING = gfem.Lorentz(delta_eps=0.5, resonance_frequency=10e9, damping=0.5e9)
LAW = gfem.PermeabilityLaw(mu_inf=1.2, terms=[RING])
RING_MATERIAL = gfem.Material(eps_r=2.0, mu_r=LAW)
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
#: The refusal names the permeability law and the region it is in.
MENTIONS = r"permeability law \(region '{region}'\)"


def _plate(tmp_path, **boundaries):
    path = sm.write_msh22(
        tmp_path / "stack.msh", sm.plate(4.0, 3.0, (("a", 0.5), ("b", 0.25)), (1, 1, 1))
    )
    return gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"a": RING_MATERIAL, "b": gfem.Material()},
        **boundaries,
    )


def _floquet(tmp_path):
    """F1 with Floquet ports, and its mesh."""
    mesh = pc.f1_mesh(tmp_path)
    return pc.f1(mesh), mesh


def _guide(tmp_path, material):
    layers = [("g", material, 6.0)]
    path = tmp_path / "guide.msh"
    mesh = wp.ported_guide(path, layers, left_port=False)
    return wp.ported_model(mesh, layers, [gfem.WavePort("p", "port")])


def _line_model(tmp_path):
    mesh = gfem.Mesh.from_gmsh(write_guide(tmp_path / "line.msh"))
    return gfem.Model(
        mesh,
        materials={
            "clad": gfem.Material(),
            "core1": RING_MATERIAL,
            "core2": gfem.Material(eps_r=2.0),
        },
        boundaries=[gfem.PEC("side")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


def _solve_driven(model, **kwargs):
    return gfem.solve(model, gfem.Driven([12e9], **kwargs), options=OPTIONS)


# --- the entry points that build a model's discretization -----------------------------


def test_a_2d_driven_solve_refuses(tmp_path):
    model = _line_model(tmp_path)
    with pytest.raises(NotImplementedError, match=MENTIONS.format(region="core1")):
        gfem.solve(
            model,
            gfem.Driven([40e9], excite=["p1"], polarization="Ez"),
            options=OPTIONS,
        )


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
def test_a_2d_eigenmode_solve_refuses(tmp_path, polarization):
    model = _line_model(tmp_path)
    model = gfem.Model(
        model.mesh,
        materials=model.materials,
        boundaries=[gfem.PEC("side"), gfem.PEC("port1"), gfem.PEC("port2")],
    )
    problem = gfem.Eigenmode(target=40e9, n_modes=1, polarization=polarization)
    with pytest.raises(NotImplementedError, match=MENTIONS.format(region="core1")):
        gfem.solve(model, problem, options=OPTIONS)


def test_a_2d_line_port_section_refuses(tmp_path):
    from gfem import _line_section

    model = _line_model(tmp_path)
    port = model.ports[0]
    cells = np.asarray(model.mesh.elements("core1"))[:2]
    with pytest.raises(NotImplementedError, match=MENTIONS.format(region="core1")):
        _line_section._materials(model, port, cells)


def test_a_wave_port_or_port_mode_on_a_mu_law_face_refuses(tmp_path):
    from gfem._port_section import port_section

    model = _guide(tmp_path, RING_MATERIAL)
    where = MENTIONS.format(region="g")
    # the section build is the one place a port reads the permeability
    with pytest.raises(NotImplementedError, match=r"WavePort 'p'.*" + where):
        port_section(model, model.ports[0])
    # a solve refuses before it reaches the port
    with pytest.raises(NotImplementedError, match=where):
        _solve_driven(model, excite=["p"])
    with pytest.raises(NotImplementedError, match=where):
        gfem.solve(model, gfem.PortMode("p", frequency=[12e9]), options=OPTIONS)


def test_a_wave_port_away_from_a_mu_law_region_is_not_refused(tmp_path):
    """The port section reads only the regions on its face."""
    layers = [("g", gfem.Material(), 6.0), ("h", RING_MATERIAL, 3.0)]
    path = tmp_path / "two.msh"
    mesh = wp.ported_guide(path, layers, left_port=True)
    model = wp.ported_model(
        mesh, layers, [gfem.WavePort("l", "portl"), gfem.WavePort("r", "port")]
    )
    from gfem._port_section import port_section

    port_section(model, model.ports[0])  # the "g" face holds no law
    with pytest.raises(NotImplementedError, match=MENTIONS.format(region="h")):
        port_section(model, model.ports[1])


def test_floquet_faces_refuse_a_mu_law_behind_them(tmp_path):
    plain, _ = _floquet(tmp_path)
    # the model's own check builds each face: a law behind one never gets a solve
    with pytest.raises(NotImplementedError, match=r"FloquetPort 'R_TE'.*'air'"):
        plain.replace(materials=plain.materials | {"air": RING_MATERIAL})


def test_the_floquet_order_table_refuses(tmp_path):
    from gfem._floquet import _indices

    _, mesh = _floquet(tmp_path)
    # no Floquet port: the model builds, and the table is read from its materials
    model = pc.f1(mesh).replace(ports=[])
    model = model.replace(materials=model.materials | {"air": RING_MATERIAL})
    with pytest.raises(NotImplementedError, match=MENTIONS.format(region="air")):
        _indices(model, "z_max", np.array([pc.F1_FREQUENCY]))


def test_effective_medium_cannot_meet_a_mu_law_medium(tmp_path):
    """The retrieval reads the faces of a model, and no model builds with one."""
    plain, _ = _floquet(tmp_path)
    with pytest.raises(NotImplementedError, match=MENTIONS.format(region="sub")):
        plain.replace(materials=plain.materials | {"sub": RING_MATERIAL})


def test_an_absorbing_face_on_a_mu_law_region_refuses(tmp_path):
    model = _plate(tmp_path, boundaries=[gfem.Absorbing("bottom")])
    for dispersive in (False, True):
        with pytest.raises(NotImplementedError, match=r"Absorbing 'bottom'.*'a'"):
            terms.check_absorbing(model, dispersive=dispersive)
    # a face on the constant region of the same model is read as before
    other = _plate(tmp_path, boundaries=[gfem.Absorbing("top")])
    terms.check_absorbing(other)


def test_the_background_refuses_a_mu_law_layer():
    with pytest.raises(NotImplementedError, match=r"layer 0.*permeability law"):
        gfem.Background(RING_MATERIAL)
    with pytest.raises(NotImplementedError, match=r"layer 1.*permeability law"):
        gfem.Background([gfem.Material(), RING_MATERIAL], interfaces=[0.0])


# --- fields, estimators, nonlinear and shift readers ---------------------------------


def test_a_material_field_has_no_value_for_a_law():
    with pytest.raises(TypeError, match=r"MaterialField.uniform.*region 'a'.*mu_r"):
        gfem.MaterialField.uniform("a", RING_MATERIAL)
    for ends in ((RING_MATERIAL, gfem.Material()), (gfem.Material(), RING_MATERIAL)):
        with pytest.raises(TypeError, match=r"MaterialField.interpolate.*mu_r"):
            gfem.MaterialField.interpolate(np.full(3, 0.5), *ends)


def test_estimators_and_refinement_refuse(tmp_path):
    model = _plate(tmp_path)
    where = MENTIONS.format(region="a")
    with pytest.raises(gfem.errors.MeshRefinementUnsupportedError, match=where):
        gfem.error_estimate(None, gfem.FieldEstimator(), model=model)
    with pytest.raises(gfem.errors.MeshRefinementUnsupportedError, match=where):
        gfem.refine_mesh(model, gfem.Driven([12e9]), tolerance=0.1)


def test_kerr_driven_refuses(tmp_path):
    model = _guide(tmp_path, RING_MATERIAL)
    problem = gfem.KerrDriven(12e9, incident_power=1.0, excite="p")
    with pytest.raises(NotImplementedError, match=r"KerrDriven.*region 'g'"):
        gfem.solve(model, problem, options=OPTIONS)


def test_a_first_order_shift_refuses_a_mu_law_in_its_section(tmp_path):
    model = _plate(tmp_path)
    tets = np.asarray(model.mesh.elements("a"))[:2]
    with pytest.raises(NotImplementedError, match=MENTIONS.format(region="a")):
        _optical_shift._section_lossy(model, tets)
    # the section of the constant region is read as before
    other = np.asarray(model.mesh.elements("b"))[:2]
    assert not _optical_shift._section_lossy(model, other)
    assert _optical_shift._lossy(RING_MATERIAL, np.arange(1)) == (
        "a permeability law (mu_r)"
    )


def test_optomechanics_names_the_law_not_a_number(tmp_path):
    from gfem import optomechanics

    model = _plate(tmp_path)
    setup = types.SimpleNamespace(tets=np.asarray(model.mesh.elements("a"))[:2])
    caller = types.SimpleNamespace(owner="gfem.brillouin_gain")
    with pytest.raises(NotImplementedError, match=r"gfem.brillouin_gain.*region 'a'"):
        optomechanics._check_nonmagnetic(model, setup, "p", caller)


def test_purcell_refuses_a_dipole_in_a_mu_law_region(tmp_path):
    import free_space_cases as fsc

    mesh = gfem.Mesh.from_gmsh(fsc.dipole_box(tmp_path / "box.msh"))
    plain = gfem.Model(
        mesh,
        materials={"air": gfem.Material(), "pml": gfem.Material()},
        pml=gfem.PML("pml"),
    )
    dipole = gfem.ElectricDipole(
        "p1", position=(0.5e-6, 0.5e-6, 0.5e-6), moment=(0, 0, 1e-30)
    )
    result = gfem.solve(
        plain, gfem.Driven(fsc.F0, sources=dipole), options=OPTIONS
    )  # the constant-mu solve, whose result the law model is read against
    law = plain.replace(materials=plain.materials | {"air": RING_MATERIAL})
    with pytest.raises(NotImplementedError, match=MENTIONS.format(region="air")):
        gfem.purcell_factor(result, "p1", model=law)


def test_interface_participation_refuses_a_mu_law_side(tmp_path):
    model = _plate(tmp_path)
    on_side = np.asarray(model.mesh.elements("a"))[:2]
    geometry = types.SimpleNamespace(
        sides=on_side.reshape(2, 1), exists=np.ones((2, 1), bool)
    )
    with pytest.raises(NotImplementedError, match=MENTIONS.format(region="a")):
        _refuse_law_sides(model.materials, model.mesh, geometry, ("top",))
    away = types.SimpleNamespace(
        sides=np.asarray(model.mesh.elements("b"))[:2].reshape(2, 1),
        exists=np.ones((2, 1), bool),
    )
    _refuse_law_sides(model.materials, model.mesh, away, ("top",))


def test_heat_with_a_mu_law_refuses(tmp_path):
    model = _plate(tmp_path)
    where = MENTIONS.format(region="a")
    with pytest.raises(NotImplementedError, match=where):
        heat.check_magnetic_loss(model, np.ones(len(model.mesh.volume_elements), bool))
    with pytest.raises(NotImplementedError, match=where):
        _heat2d.check_magnetic_loss(model, {"a": np.arange(2)})


def test_the_optical_force_shell_refuses(tmp_path):
    model = _plate(tmp_path)
    around = np.ones(len(model.mesh.volume_elements), bool)
    with pytest.raises(NotImplementedError, match=MENTIONS.format(region="a")):
        force._check_medium(model, around)


def test_a_mu_law_region_beside_symmetry_planes_does_not_crash():
    """A scalar law is isotropic: the symmetry check reads no tensor of it."""
    from gfem import _symmetry

    material = RING_MATERIAL
    assert material.isotropic
    assert _symmetry._material_coupling(material, 0) is None
