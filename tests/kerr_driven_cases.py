r"""The Kerr line of the gradient checks: L1 with a design of Kerr multipliers.

Shared by `tests/unit/test_kerr_driven_gradient.py` and the gradient matrix.
L1 is the line of ``line2d.msh`` (order 2, 5 GHz) with a Kerr section of
:math:`n_2 = 6\times10^{-3}` m^2/W and a two-photon absorption of 0.4 m/W, so
that the imaginary part of the Kerr coefficient is about a third of its real
part: the section absorbs and every input moves the port waves. The response
has no turning point, so the states are single-valued and differentiable.
"""

from pathlib import Path

import jax.numpy as jnp

import gfem

DATA = Path(__file__).parents[1] / "docs" / "tutorials" / "data"
N2, BETA, EPS = 6e-3, 0.4, 10.0
#: The conductivity baseline, S/m, of the cell that differentiates it only (a
#: tenth of the displacement conductivity of the section at 5 GHz).
SIGMA = 0.3
FREQUENCY = 5e9
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct", threads=1)
#: Two powers below the single-valued limit, in W/m (the weak-Kerr regime of
#: the exact slab: the response bends by about ten percent).
POWERS = (0.01, 0.03)
#: Steps by input, relative to the multiplier (see the module docstring).
STEPS = {"eps_r": 1e-3, "nonlinear_index": 1e-2, "two_photon_absorption": 1e-2}
STEPS["power"] = 1e-2
STEPS["conductivity"] = 1e-2


def line_mesh():
    return gfem.Mesh.from_gmsh(DATA / "line2d.msh", length_unit="mm")


def model_of(mesh, count, eps=1.0, n2=1.0, beta=1.0, *, sigma=None):
    """The line with the design's multipliers applied (any may be traced)."""
    ones = jnp.ones(count)
    loss = {} if sigma is None else {"conductivity": SIGMA * sigma * ones}
    return gfem.Model(
        mesh,
        materials={
            "feed": gfem.Material(eps_r=1.0),
            "design": gfem.MaterialField(
                eps_r=EPS * eps * ones,
                nonlinear_index=N2 * n2 * ones,
                two_photon_absorption=BETA * beta * ones,
                **loss,
            ),
        },
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )


def solve(
    mesh,
    count,
    *,
    eps=1.0,
    n2=1.0,
    beta=1.0,
    sigma=None,
    power=1.0,
    options=OPTIONS,
    **kwargs,
):
    problem = gfem.KerrDriven(
        FREQUENCY,
        incident_power=power * jnp.asarray(POWERS),
        excite="p1",
        polarization="Ez",
        **kwargs,
    )
    return gfem.solve(
        model_of(mesh, count, eps, n2, beta, sigma=sigma), problem, options=options
    )


def port_objective(result):
    """The port waves of both ramps: sum of :math:`|b|^2`, a phase, a weighted modulus.

    The first power's up-ramp gives the sum, the second power's the phase of the
    transmitted wave, and the down ramp of the first power a weighted modulus
    (an up and a down state are one state here, so its cotangent merges).
    """
    w = result.port_waves  # (2, n_powers, n_ports)
    return (
        jnp.sum(jnp.abs(w[0, 0]) ** 2)
        + jnp.angle(w[0, 1, 1])
        + 0.5 * jnp.abs(w[1, 0, 1]) ** 2
    )
