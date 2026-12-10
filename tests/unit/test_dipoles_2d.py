r"""Line dipoles of a 2D model: construction, refusals and position checks.

The closed forms and the power balances are in
``tests/verification/test_2d_sources.py``; here a coarse disk (`dipole2d_cases`)
and the disk in a square of two materials (`source2d_cases`) show what the
solve refuses.
"""

from types import SimpleNamespace

import dipole2d_cases
import jax
import numpy as np
import pytest
import source2d_cases
from scipy.constants import c

import gfem
from gfem._engine.dipoles2d import check_positions

F = c / 1e-6
UM = 1e-6
DIRECT = gfem.SolverOptions(order=2, linear_solver="direct")


@pytest.mark.parametrize("cls", [gfem.ElectricDipole, gfem.MagneticDipole])
@pytest.mark.parametrize("position", [(1e-6, 2e-6), (1e-6, 2e-6, 3e-6)])
def test_two_and_three_coordinate_positions_are_accepted(cls, position):
    dipole = cls("d", position=position, moment=(0, 0, 1))
    assert dipole.position == position


@pytest.mark.parametrize("position", [(1.0,), (1.0, 2.0, 3.0, 4.0), 1.0, (1.0, np.nan)])
def test_other_positions_are_refused(position):
    with pytest.raises(
        ValueError, match=r"position must be 3 coordinates.*or 2|finite"
    ):
        gfem.ElectricDipole("d", position=position, moment=(0, 0, 1))


def test_a_3d_problem_refuses_a_2_coordinate_position():
    dipole = gfem.ElectricDipole("d", position=(0, 0), moment=(0, 0, 1))
    with pytest.raises(ValueError, match=r"2-coordinate position.*per unit length"):
        gfem.Driven(F, sources=dipole)


def test_a_2d_problem_refuses_a_3_coordinate_position():
    dipole = gfem.ElectricDipole("d", position=(0, 0, 0), moment=(0, 0, 1))
    with pytest.raises(ValueError, match=r"3-coordinate position.*position=\(x, y\)"):
        gfem.Driven(F, sources=dipole, polarization="Ez")


@pytest.mark.parametrize(
    ("polarization", "cls", "moment", "match"),
    [
        ("Ez", gfem.ElectricDipole, (1, 0, 1), r"in-plane \(x, y\) components.*Hz"),
        ("Ez", gfem.MagneticDipole, (0, 0, 1), r"z component.*Hz"),
        ("Hz", gfem.ElectricDipole, (0, 0, 1), r"z component.*Ez"),
        ("Hz", gfem.MagneticDipole, (0, 1, 0), r"in-plane \(x, y\) components.*Ez"),
    ],
)
def test_components_of_the_other_polarization_are_refused(
    polarization, cls, moment, match
):
    dipole = cls("d", position=(0, 0), moment=moment)
    with pytest.raises(ValueError, match=match + r".*split the dipole"):
        gfem.Driven(F, sources=dipole, polarization=polarization)


@pytest.mark.parametrize(
    ("polarization", "cls", "moment"),
    [
        ("Ez", gfem.ElectricDipole, (0, 0, 1)),
        ("Ez", gfem.MagneticDipole, (1, 1j, 0)),
        ("Hz", gfem.ElectricDipole, (1, 1j, 0)),
        ("Hz", gfem.MagneticDipole, (0, 0, 1)),
    ],
)
def test_the_components_of_its_polarization_are_accepted(polarization, cls, moment):
    dipole = cls("d", position=(0, 0), moment=moment)
    assert gfem.Driven(F, sources=dipole, polarization=polarization).sources == (
        dipole,
    )


@pytest.mark.parametrize("field", ["position", "moment"])
def test_a_traced_moment_or_position_is_not_differentiable(field):
    def build(x):
        position = (x, 0.0) if field == "position" else (0.0, 0.0)
        moment = (0, 0, x) if field == "moment" else (0, 0, 1)
        gfem.ElectricDipole("d", position=position, moment=moment)
        return x

    with pytest.raises(gfem.NonDifferentiableError, match=rf"ElectricDipole.{field}"):
        jax.grad(build)(0.3)


@pytest.fixture(scope="module")
def disk():
    return gfem.Mesh.from_gmsh(dipole2d_cases.disk(1.0, 0.25), length_unit="um")


def _model(mesh, material=None):
    return gfem.Model(
        mesh,
        materials={"disk": material or gfem.Material(eps_r=2.25)},
        boundaries=[gfem.Absorbing("outer", order=2)],
    )


def _solve(model, dipole, polarization="Ez"):
    problem = gfem.Driven(
        F, excite=(), sources=dipole, polarization=polarization, keep_fields=True
    )
    return gfem.solve(model, problem, options=DIRECT)


def _dipole(position=(0.1 * UM, 0.05 * UM), moment=(0, 0, 1e-18)):
    return gfem.ElectricDipole("d", position=position, moment=moment)


def test_a_dipole_on_an_absorbing_line_is_refused(disk):
    node = disk.nodes[disk.surface_elements[disk.elements("outer")[0]][0]]
    dipole = _dipole(position=tuple(node))
    with pytest.raises(ValueError, match=r"Absorbing line 'outer'.*Move it off"):
        _solve(_model(disk), dipole)


def test_a_dipole_outside_the_mesh_is_refused(disk):
    with pytest.raises(ValueError, match=r"cannot be placed.*outside the mesh"):
        _solve(_model(disk), _dipole(position=(5 * UM, 0)))


def test_a_dipole_in_a_lossy_region_is_refused(disk):
    lossy = gfem.Material(eps_r=2.25, tan_delta=0.1)
    with pytest.raises(ValueError, match=r"line dipole.*a loss.*remove the loss"):
        _solve(_model(disk, lossy), _dipole())


def test_a_dipole_on_a_material_interface_is_refused():
    mesh = gfem.Mesh.from_gmsh(source2d_cases.disk_in_square(), length_unit="um")
    model = gfem.Model(
        mesh,
        materials={"disk": gfem.Material(eps_r=4.0), "air": gfem.Material()},
        boundaries=[gfem.Absorbing("outer", order=1)],
    )
    cells = np.asarray(mesh.volume_elements)
    names = mesh._region_names()
    tags = mesh._topology.volume_tags
    regions = [set() for _ in mesh.nodes]
    for cell, tag in zip(cells, tags, strict=True):
        for node in cell:
            regions[node].add(names[int(tag)])
    shared = next(i for i, r in enumerate(regions) if len(r) == 2)
    with pytest.raises(ValueError, match=r"on the interface between regions"):
        _solve(model, _dipole(position=tuple(mesh.nodes[shared])))


def test_a_dipole_in_a_permittivity_law_refuses_the_in_plane_hz_load(disk):
    law = gfem.PermittivityLaw(
        eps_inf=2.0,
        terms=[gfem.Lorentz(delta_eps=1.0, resonance_frequency=3 * F, damping=0)],
    )
    model = _model(disk, gfem.Material(eps_r=law))
    dipole = _dipole(moment=(1e-18, 0, 0))
    with pytest.raises(ValueError, match=r"in-plane electric line dipole.*constant"):
        _solve(model, dipole, "Hz")


def test_power_flow_refuses_a_side_whose_read_layer_holds_the_dipole(disk):
    model = _model(disk)
    dipole = _dipole()
    result = _solve(model, dipole)
    field = result.e_field(F, "d")
    refused = 0
    for cut in np.linspace(-0.4, 0.4, 9) * UM:
        side = lambda cent, cut=cut: cent[:, 0] < cut  # noqa: E731
        try:
            gfem.power_flow(field, side, model=model)
        except ValueError as err:
            text = str(err)
            assert "holds the dipole 'd'" in text
            assert "Move the side's surface at least one element away" in text
            refused += 1
    # the cuts through the dipole's neighbourhood are refused, the far ones are not
    assert 0 < refused < 9


def test_a_dipole_with_symmetry_planes_is_refused(disk):
    # a symmetry plane needs a mesh on one side and no absorbing line on it, so
    # the disk cannot carry one; the rule reads the model's planes only
    model = SimpleNamespace(symmetry_planes=(object(),), mesh=disk)
    with pytest.raises(NotImplementedError, match=r"symmetry planes.*whole model"):
        check_positions(model, [_dipole()], None, [F])
