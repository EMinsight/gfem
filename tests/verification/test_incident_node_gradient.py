r"""Node gradients of a driven solve and of its readers under a plane wave.

The tutorial sphere (order 2, a lossy sphere in air in a perfectly matched
layer) under a plane wave at 30 degrees from the vertical, with the sphere's
surface moved by `boundary_morph` and the interior following by the elastic
extension. One `jax.jacrev` over the outputs, each against a fourth-order
central difference along random directions (`finite_differences`):

- the coefficients :math:`u` of the total field: :math:`\mathrm{Re}\,(g^{T}u)`
  for a fixed complex vector :math:`g`, and :math:`\lVert u\rVert^2/n`;
- the cross sections (scattering, absorption, extinction) and the corrected
  power through the sphere's side;
- the scattered field :math:`u_s`: :math:`\mathrm{Re}\,(g^{T}u_s)`;
- the summed electric and magnetic partial scattering, :math:`\mathrm{Re}\,
  \alpha_{10}` and :math:`|p|^2` of the multipoles at degree 3, and the radar
  cross section of the column.

At order 3 the solve's gradient and the extinction are checked alone.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import assert_jacobian_matches_by_group, unit_directions

import gfem
from gfem.shape import boundary_morph

pytestmark = [pytest.mark.verification, pytest.mark.slow]

MESH = Path(__file__).parents[2] / "docs" / "tutorials" / "data" / "sphere.msh"
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
FREQUENCY = 299792458.0 / 1e-6
WAVE = gfem.PlaneWave("w", theta=np.radians(30), phi=0.0, polarization="TE")
#: Node displacement step in m, on elements of L ~ 0.2 um. Measured against
#: this step: the fourth-order difference's truncation falls as h^4, at most
#: 3e-8 relative at 1 nm (3.7e-7 at 4 nm), and its round-off is at most
#: 4.5e-9 (the objectives' ~1e-15 over h/L = 5e-3 and a derivative a few
#: percent of the value). Both sit more than 20 times under the gate of 1e-6.
NODE_STEP = 1e-9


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


def _outputs(sphere, t, g, options):
    model, morph = sphere
    moved = model.replace(mesh=morph(t))
    problem = gfem.Driven(FREQUENCY, sources=WAVE, keep_fields=True)
    result = gfem.solve(moved, problem, options=options)
    total = result.e_field(FREQUENCY, "w")
    scattered = result.e_field(FREQUENCY, "w", part="scattered")
    xs = gfem.cross_sections(result, "w", model=moved)
    power = gfem.power_flow(total, "sphere", model=moved)
    mp = gfem.multipoles(result, "w", model=moved, lmax=3)
    ff = gfem.far_field(
        result, "w", theta=np.array([0.3]), phi=np.array([0.2]), model=moved
    )
    u = total.coefficients
    p = mp.electric_dipole[0]
    # scaled to order one: the derivatives are read relative to each output
    return {
        "re_u": jnp.real(jnp.sum(g * u)),
        "norm_u": jnp.sum(jnp.abs(u) ** 2) / u.size,
        "sigma_sca": 1e12 * xs.scattering[0],
        "sigma_abs": 1e12 * xs.absorption[0],
        "sigma_ext": 1e12 * xs.extinction[0],
        "power": -1e15 * power,
        "re_u_s": jnp.real(jnp.sum(g * scattered.coefficients)),
        "mp_electric": 1e12 * jnp.sum(mp.electric_scattering[0]),
        "mp_magnetic": 1e12 * jnp.sum(mp.magnetic_scattering[0]),
        "re_alpha_10": jnp.real(mp.alpha[0, mp.index(1, 0)]),
        "p_squared": 1e36 * jnp.sum(jnp.abs(p) ** 2),
        "rcs": 1e12 * jnp.ravel(ff.rcs)[0],
    }


def _g(sphere, options):
    model = sphere[0]
    problem = gfem.Driven(FREQUENCY, sources=WAVE, keep_fields=True)
    result = gfem.solve(model, problem, options=options)
    u0 = np.asarray(result.e_field(FREQUENCY, "w").coefficients)
    rng = np.random.default_rng(3)
    g = jnp.asarray(rng.normal(size=u0.shape) + 1j * rng.normal(size=u0.shape))
    return g / np.sqrt(u0.size)


def _check(sphere, options, names, seed):
    morph = sphere[1]
    g = _g(sphere, options)
    t = jnp.zeros(morph.n_params)
    directions = unit_directions(np.random.default_rng(seed), t.shape, 2)

    def objective(t):
        out = _outputs(sphere, t, g, options)
        return jnp.stack([out[n] for n in names])

    # one group per output: each is read against its own derivative
    groups = {n: [i] for i, n in enumerate(names)}
    assert_jacobian_matches_by_group(objective, t, directions, NODE_STEP, groups)


def test_the_solve_and_its_readers_by_the_node_coordinates(sphere):
    names = (
        "re_u",
        "norm_u",
        "sigma_sca",
        "sigma_abs",
        "sigma_ext",
        "power",
        "re_u_s",
        "mp_electric",
        "mp_magnetic",
        "re_alpha_10",
        "p_squared",
        "rcs",
    )
    _check(sphere, OPTIONS, names, 21)


@pytest.mark.reference
def test_the_solve_and_the_extinction_at_order_three(sphere):
    options = gfem.SolverOptions(order=3, linear_solver="direct")
    _check(sphere, options, ("re_u", "sigma_ext"), 23)
