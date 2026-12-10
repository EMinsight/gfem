"""Gradients of a 2D `gfem.Eigenmode` by material field values.

The fixture is the 20 mm x 10 mm PEC rectangle of `test_2d_eigenmode`, meshed
with structured triangles (8 x 4 cells) and solved at order 2. Its "left" area
holds a `gfem.MaterialField`, its "right" area a constant material (a
permittivity law in the law test). Each objective is checked against the
fourth-order difference of `finite_differences`, whose step follows from the
truncation budget it states: 1e-2 for a relative permittivity of 1 to 2,
where the objectives respond on a scale of 1.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as const
from finite_differences import assert_gradient_matches, unit_directions
from rect2d import write_rect

import gfem

A_MM, B_MM = 20.0, 10.0
OPTIONS = gfem.SolverOptions(order=2)
PEC = tuple(gfem.PEC(s) for s in ("bottom", "east", "top", "west"))
#: A target just under the first mode of each polarization.
TARGET = {
    "Ez": 0.95 * const.c / 2 * np.hypot(1 / (A_MM * 1e-3), 1 / (B_MM * 1e-3)),
    "Hz": 0.95 * const.c / 2 / (A_MM * 1e-3),
}
POLARIZATIONS = ["Ez", "Hz"]


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = write_rect(tmp_path_factory.mktemp("rect") / "rect.msh", A_MM, B_MM, 8, 4)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def problem(pol, n_modes=1):
    return gfem.Eigenmode(target=TARGET[pol], n_modes=n_modes, polarization=pol)


def model_of(mesh, eps, right=1.2):
    """The box with a field on "left" and ``right`` (a number or a material) beside."""
    material = right if isinstance(right, gfem.Material) else gfem.Material(eps_r=right)
    return gfem.Model(
        mesh,
        materials={"left": gfem.MaterialField(eps_r=eps), "right": material},
        boundaries=PEC,
    )


def start(mesh):
    """A permittivity per "left" triangle that is not uniform (1.5 to 1.6)."""
    n = len(mesh.elements("left"))
    return jnp.full(n, 1.5) + 0.1 * jnp.arange(n) / n


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_bulk_participation_gradient_matches_central_differences(mesh, pol):
    def objective(eps):
        result = gfem.solve(model_of(mesh, eps), problem(pol), options=OPTIONS)
        return result.bulk_participation["left"][0]

    eps = start(mesh)
    directions = unit_directions(np.random.default_rng(11), eps.shape, 2)
    # the share is smooth in eps on a scale of 1: the step of the 3D checks
    assert_gradient_matches(objective, eps, directions, step=1e-2)


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_mode_field_functional_gradient_matches_central_differences(mesh, pol):
    def field(result):
        return (result.e_fields or result.h_fields)[0]

    eps = start(mesh)
    reference = float(
        jnp.sum(
            jnp.abs(
                field(
                    gfem.solve(model_of(mesh, eps), problem(pol), options=OPTIONS)
                ).coefficients
            )
            ** 2
        )
    )

    def objective(eps):
        result = gfem.solve(model_of(mesh, eps), problem(pol), options=OPTIONS)
        # the field is normalized to 1 J/m and phased by its energy: a smooth
        # function of eps; divided by its value at the start to be of order 1
        return jnp.sum(jnp.abs(field(result).coefficients) ** 2) / reference

    directions = unit_directions(np.random.default_rng(12), eps.shape, 2)
    assert_gradient_matches(objective, eps, directions, step=1e-2)


LAW = gfem.PermittivityLaw(
    eps_inf=2.0,
    terms=[gfem.Lorentz(delta_eps=1.5, resonance_frequency=60e9, damping=0.0)],
)


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_a_law_cavity_omega_gradient_by_a_material_field(mesh, pol):
    # a law fills "right", a field "left": omega differentiates by the field
    # through the operator's law pieces, as in 3D
    def objective(eps):
        model = model_of(mesh, eps, right=gfem.Material(eps_r=LAW))
        omega = gfem.solve(model, problem(pol), options=OPTIONS).omega[0].real
        return omega / 1e10

    eps = start(mesh) + 0.5
    directions = unit_directions(np.random.default_rng(13), eps.shape, 2)
    assert_gradient_matches(objective, eps, directions, step=1e-2)


def test_law_parameters_are_not_differentiated(mesh):
    def objective(strength):
        law = gfem.PermittivityLaw(
            eps_inf=2.0,
            terms=[
                gfem.Lorentz(delta_eps=strength, resonance_frequency=60e9, damping=0.0)
            ],
        )
        model = model_of(mesh, start(mesh), right=gfem.Material(eps_r=law))
        omega = gfem.solve(model, problem("Ez"), options=OPTIONS).omega[0].real
        return omega / 1e10

    with pytest.raises(gfem.NonDifferentiableError, match=r"material field values"):
        jax.grad(objective)(1.5)


def test_an_ez_law_cavity_differentiates_its_bulk_participation(mesh):
    # the Ez energy weight of a law region is eps_W / eps_inf, as in 3D
    def objective(eps):
        model = model_of(mesh, eps, right=gfem.Material(eps_r=LAW))
        result = gfem.solve(model, problem("Ez"), options=OPTIONS)
        return result.bulk_participation["left"][0]

    eps = start(mesh) + 0.5
    directions = unit_directions(np.random.default_rng(14), eps.shape, 2)
    assert_gradient_matches(objective, eps, directions, step=1e-2)


@pytest.mark.parametrize("case", ["law", "conductivity"])
def test_an_hz_mode_field_gradient_refuses_a_frequency_dependent_weight(mesh, case):
    right = (
        gfem.Material(eps_r=LAW)
        if case == "law"
        else gfem.Material(eps_r=1.2, conductivity=1e-3)
    )

    def objective(eps):
        result = gfem.solve(
            model_of(mesh, eps, right=right), problem("Hz"), options=OPTIONS
        )
        return result.bulk_participation["left"][0]

    with pytest.raises(gfem.NonDifferentiableError, match=r"conductivity or a perm"):
        jax.grad(objective)(start(mesh))


def test_an_hz_mode_field_gradient_refuses_the_permeability(mesh):
    n = len(mesh.elements("left"))

    def objective(mu):
        model = gfem.Model(
            mesh,
            materials={
                "left": gfem.MaterialField(eps_r=jnp.full(n, 1.5), mu_r=mu),
                "right": gfem.Material(),
            },
            boundaries=PEC,
        )
        result = gfem.solve(model, problem("Hz"), options=OPTIONS)
        return result.bulk_participation["left"][0]

    with pytest.raises(gfem.NonDifferentiableError, match=r"only the permittivity"):
        jax.grad(objective)(jnp.ones(n))


def test_an_hz_mode_field_gradient_refuses_a_complex_permittivity(mesh):
    n = len(mesh.elements("left"))

    def objective(eps):
        # the loss in the imaginary part, which the energy gradient does not read
        model = gfem.Model(
            mesh,
            materials={
                "left": gfem.MaterialField(eps_r=eps * (1 - 0.1j)),
                "right": gfem.Material(),
            },
            boundaries=PEC,
        )
        result = gfem.solve(model, problem("Hz"), options=OPTIONS)
        return result.bulk_participation["left"][0]

    with pytest.raises(gfem.NonDifferentiableError, match=r"tan_delta"):
        jax.grad(objective)(jnp.full(n, 1.5))
