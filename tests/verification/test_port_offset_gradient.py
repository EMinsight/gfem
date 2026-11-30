r"""A port offset's gradient against finite differences of solves at moved planes.

The lossy two-layer line (`gradient_cases.wave_line`) is solved with
`gfem.WavePort(offset=...)` at $\ell \pm h$ and $\ell \pm 2h$: the host
de-embeds at each concrete distance, so the differences see the factor
$e^{\gamma\ell}$ of the real build, not the closed form that the unit test
compares with. The objective is a real functional of every S entry at both
frequencies.

Step. The fourth-order central difference has the truncation error
$(|\gamma| h)^4 / 30$ relative to the derivative of $e^{\gamma\ell}$, and
its round-off is $1.5\,\delta / (|\gamma| h)$, with $\delta = 10^{-12}$ the
relative noise bound of one solve (separate factorizations of the same matrix, 4
digits above its rounding). With a phase step of 1 mrad,
$h = 10^{-3} / |\gamma|$: truncation $3\times10^{-14}$, round-off
$1.5\times10^{-9}$. The gate $10^{-7}$ is 60 times the round-off and
$10^{6}$ times the truncation, so the test checks the gradient (a wrong
sign, a lost factor 2 on the diagonal, a missing excited column all move it
by order 1), not the step. Errors measured at $h$ and $h/2$ (the second has
round-off twice the first and truncation 16 times smaller, so a step-bound
error would show):

    port p1: 2.9e-13 at h, 6.3e-13 at h/2;
    port p2: 2.8e-13 at h, 7.2e-13 at h/2

(h = 1.16 micrometres). The errors are round-off alone: they double when
the step halves, and sit four orders below the gate, so the noise of one
solve is near $10^{-16}$, not the $10^{-12}$ the derivation assumes.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import derivative
from gradient_cases import WAVE_OFFSETS, wave_line, wave_mesh

import gfem

FREQUENCIES = (20e9, 25e9)
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
#: The gate, relative to the derivative along the offset (see the docstring).
GATE = 1e-7
#: The phase step $|\gamma| h$, rad.
PHASE_STEP = 1e-3


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return wave_mesh(tmp_path_factory.mktemp("wave"))


def functional(values):
    """A real functional of every S entry, S ``(n_f, 2, 2)``."""
    weights = jnp.array([[1.0, 0.5], [2.0, -1.0]])
    return (
        jnp.sum(weights * jnp.abs(values) ** 2)
        + jnp.real((0.3 - 0.7j) * values[:, 1, 0]).sum()
    )


def objective_of(mesh):
    def objective(planes):
        model = wave_line(mesh, "lossy").replace(
            ports=[
                gfem.WavePort("p1", "port1", offset=planes[0]),
                gfem.WavePort("p2", "port2", offset=planes[1]),
            ]
        )
        solved = gfem.solve(model, gfem.Driven(FREQUENCIES), options=OPTIONS)
        return functional(solved.s.values)

    return objective


@pytest.mark.parametrize("port", [0, 1])
def test_the_offset_gradient_is_the_difference_of_solves(mesh, port):
    objective = objective_of(mesh)
    planes = np.asarray(WAVE_OFFSETS["lossy"])
    zero = gfem.solve(
        wave_line(mesh, "lossy").replace(
            ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")]
        ),
        gfem.Driven(FREQUENCIES),
        options=OPTIONS,
    )
    gamma = np.abs(np.asarray(zero.port_modes[f"p{port + 1}"].gamma)).max()
    h = PHASE_STEP / gamma
    direction = np.eye(2)[port]
    exact = float(jnp.dot(jax.grad(objective)(jnp.asarray(planes)), direction))
    assert abs(exact) > 0
    errors = []
    for step in (h, h / 2):
        fd = derivative(objective, planes, direction, step)
        errors.append(abs(fd - exact) / abs(exact))
    assert errors[0] <= GATE
    assert errors[1] <= GATE
