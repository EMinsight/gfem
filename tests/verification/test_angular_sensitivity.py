r"""Angular sensitivity of a grating order, the pattern of the Floquet recipe.

F2 at 20 degrees TE (`periodic_cases.f2`, default coarse cells, p = 2), the
transmitted -1 order. The incidence angle is traced through
`Model.bloch_wave_vector` as in the recipe, and `jax.grad` over
`argnums=(0, 1)` gives the slope in the angle and the gradient in the ridge's
permittivity from one adjoint.

The slope is checked against the fourth-order central difference of two
incidences at h = 1e-3 rad. Its truncation error is $h^4 \eta^{(5)} / 30$,
measured 2e-10 relative at this step (the second order difference gives 9e-7);
the round-off error is $1.5\,\delta\eta / (h\,\eta')$ with $\delta\eta \approx
10^{-12}$ the solve's relative accuracy (two factorizations differ by up to
that) and $\eta' = 0.331$ per rad, so about 8e-10 at $\eta = 0.185$. The gate
1e-7 sits two decades above both. The nearest Rayleigh anomalies (9.6 and 41.8
degrees) are far from the four samples at 20 degrees plus or minus 2e-3 rad.

The design half of the same call is checked against a separate `jax.grad` in
the permittivity at the fixed angle, which differs only by the thread count's
effect on the factorization: the gate is the larger of 1e-12 and ten times the
relative change of that gradient between one and two threads.
"""

import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest
from finite_differences import derivative

import gfem

jax.config.update("jax_enable_x64", True)

FREQUENCY = pc.F1_FREQUENCY
THETA0 = np.radians(pc.F2_CASES["G20"][0])
STEP = 1e-3  # rad
SLOPE_GATE = 1e-7
ORDERS = ((0, 0), (-1, 0), (1, 0), (-2, 0))
EXCITE = "R0,0_TE"
OUTPUT = "T-1,0_TE"


@pytest.fixture(scope="module")
def grating(tmp_path_factory):
    mesh = pc.f2_mesh(tmp_path_factory.mktemp("f2_angular"))
    return pc.f2(mesh, pc.f2_ports(ORDERS))


def _efficiency(model, theta, eps, threads):
    options = gfem.SolverOptions(order=2, threads=threads, linear_solver="direct")
    ridged = model.with_material("ridge", gfem.MaterialField(eps_r=eps))
    k = model.bloch_wave_vector("z_max", FREQUENCY, theta=theta)
    problem = gfem.Driven([FREQUENCY], excite=EXCITE, wave_vector=k)
    s = gfem.solve(ridged, problem, options=options).s
    return jnp.abs(s[OUTPUT, EXCITE][0]) ** 2


def test_the_slope_in_the_angle_matches_central_differences(grating):
    n = len(grating.mesh.elements("ridge"))
    eps0 = jnp.full(n, pc.F2_EPS_RIDGE)

    def at(theta):
        return _efficiency(grating, theta, eps0, 2)

    slope = float(jax.grad(at)(jnp.asarray(THETA0)))
    fd = derivative(at, jnp.asarray(THETA0), 1.0, STEP)
    error = abs(slope - fd) / abs(fd)
    print(f"\nangular sensitivity: slope {slope:.10f} fd {fd:.10f} rel err {error:.2e}")  # noqa: T201
    assert error <= SLOPE_GATE


def test_the_design_half_of_the_joint_gradient_matches_the_fixed_angle_gradient(
    grating,
):
    n = len(grating.mesh.elements("ridge"))
    eps0 = jnp.full(n, pc.F2_EPS_RIDGE)
    theta0 = jnp.asarray(THETA0)

    def joint(theta, eps):
        return _efficiency(grating, theta, eps, 2)

    _, joint_eps = jax.grad(joint, argnums=(0, 1))(theta0, eps0)

    def fixed(threads):
        return jax.grad(lambda e: _efficiency(grating, theta0, e, threads))(eps0)

    fixed_eps, other = fixed(2), fixed(1)

    def relative(a, b):
        return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))

    spread = relative(other, fixed_eps)
    gate = max(1e-12, 10 * spread)
    error = relative(joint_eps, fixed_eps)
    print(f"\ndesign half: rel err {error:.2e} gate {gate:.2e} spread {spread:.2e}")  # noqa: T201
    assert error <= gate
