r"""Node gradients of a driven solve under a plane wave, on the sphere mesh.

The tutorial sphere (order 2, a lossy sphere in air in a perfectly matched
layer) under a plane wave at 30 degrees from the vertical, with the sphere's
surface moved by `boundary_morph` and the interior following by the elastic
extension. Two objectives of the coefficient vector :math:`u` of the total
field, each against a fourth-order central difference along random
directions (`finite_differences`):

- :math:`\mathrm{Re}\,(g^{T} u)` for a fixed complex vector :math:`g`;
- :math:`\lVert u \rVert^2 / n`.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import assert_gradient_matches, unit_directions

import gfem
from gfem.shape import boundary_morph

pytestmark = [pytest.mark.verification, pytest.mark.slow]

MESH = Path(__file__).parents[2] / "docs" / "tutorials" / "data" / "sphere.msh"
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
FREQUENCY = 299792458.0 / 1e-6
WAVE = gfem.PlaneWave("w", theta=np.radians(30), phi=0.0, polarization="TE")
#: Node displacement step in m. The fourth-order difference truncates at
#: (h/L)^4 / 30 with L the element size (0.2 um): ~1e-14 relative at 1 nm,
#: and the objective's round-off (1e-15 relative) over h/L = 5e-3 is ~1e-12.
#: Both sit four orders under the gate.
NODE_STEP = 1e-9
RTOL = 1e-6


@pytest.fixture(scope="module")
def sphere():
    mesh = gfem.Mesh.from_gmsh(MESH, length_unit="um")
    air = gfem.Material()
    model = gfem.Model(
        mesh,
        materials={
            "sphere": gfem.Material(eps_r=4.0, tan_delta=0.25),
            "air": air,
            "pml": air,
        },
        pml=gfem.PML("pml"),
        background=air,
    )
    return model, boundary_morph(model, "shell", grows="sphere")


def _field(model, morph, t):
    problem = gfem.Driven(FREQUENCY, sources=WAVE, keep_fields=True)
    result = gfem.solve(model.replace(mesh=morph(t)), problem, options=OPTIONS)
    return result.e_field(FREQUENCY, "w").coefficients


def _check(sphere, objective, seed):
    model, morph = sphere
    t = jnp.zeros(morph.n_params)
    directions = unit_directions(np.random.default_rng(seed), t.shape, 3)
    assert_gradient_matches(
        lambda t: objective(_field(model, morph, t)),
        t,
        directions,
        step=NODE_STEP,
        rel=RTOL,
    )


def test_a_linear_functional_of_the_field_by_the_node_coordinates(sphere):
    u0 = np.asarray(_field(sphere[0], sphere[1], jnp.zeros(sphere[1].n_params)))
    rng = np.random.default_rng(3)
    g = jnp.asarray(rng.normal(size=u0.shape) + 1j * rng.normal(size=u0.shape))
    g = g / np.sqrt(u0.size)
    _check(sphere, lambda u: jnp.real(jnp.sum(g * u)), 21)


def test_the_squared_norm_of_the_field_by_the_node_coordinates(sphere):
    _check(sphere, lambda u: jnp.sum(jnp.abs(u) ** 2) / u.size, 22)
