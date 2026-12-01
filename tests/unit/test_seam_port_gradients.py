"""The Bloch wave vector's gradient with a lumped port on the seam of a pair.

On the solve space a lumped port's excitation is :math:`b=P^\\mathsf{H}b_0` and
its voltage functional :math:`l=P^\\mathsf{T}l_0`: where the port's surface
touches a periodic pair, the rows of :math:`P` it reads carry the Bloch phase,
so both vectors move with the wave vector, beside the operator. c1edge puts port
p1 on the seam of C1's x pair (`periodic_cases.c1edge`); C1 itself keeps both
ports away from it, where the two vectors are constants. Both are checked
against fourth-order differences of the public solve, for a single frequency
and a fixed-angle sweep.
"""

import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest
import scipy.constants as const
from finite_differences import derivative

import gfem
from gfem._engine.driven import DrivenRule

#: One thread: the direct factorization is serial, so one S sample carries a
#: round-off of about 2e-15 relative.
OPTS = gfem.SolverOptions(order=2, threads=1, linear_solver="direct")
#: The scale of S in the wave vector: the line's wavenumber
#: :math:`L=k_0\sqrt{\varepsilon_r}` (210 rad/m at 5 GHz), against which the
#: Bloch phase :math:`kA` of the cell beats the line's own. The step is
#: :math:`h=tL` with :math:`t=10^{-3}`. The fourth-order difference's relative
#: error is :math:`a t^4+1.5\delta/t`: measured at one thread it is 1.5e-12 to
#: 2.4e-11 over the four cases and grows 6 to 76 times per doubled step (16
#: for the truncation alone): it is the truncation, with :math:`a\le 25`. The
#: round-off is :math:`3\times10^{-12}` at :math:`\delta=2\times10^{-15}`
#: (one serial solve) and :math:`1.5\times10^{-9}` at the 1e-12 of two
#: factorizations on other thread counts, both under the gate.
STEP = 1e-3 * 2 * np.pi * pc.C1_FREQUENCY * np.sqrt(pc.C1_EPS) / const.c
#: Relative to the difference. Without the seam terms c1edge is off by 1.6 to 9.6.
GATE = 1e-8
#: The spread of a fixed-angle sweep's frequencies about ``C1_FREQUENCY``.
SPREAD = (1.0, 1.15)


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    return {
        "c1": pc.c1(pc.c1_mesh(tmp_path_factory.mktemp("c1"))),
        "c1edge": pc.c1edge(pc.c1edge_mesh(tmp_path_factory.mktemp("c1edge"))),
    }


def _problem(x, *, fixed_angle):
    spread = SPREAD if fixed_angle else (1.0,)
    return gfem.Driven(
        [s * pc.C1_FREQUENCY for s in spread],
        wave_vector=jnp.stack([x, 0.0 * x, 0.0 * x]),
        wave_vector_frequency=pc.C1_FREQUENCY if fixed_angle else None,
    )


def _objective(model, *, fixed_angle):
    # every entry of S: the port's own reading, its excitation and both
    # cross terms, with complex weights and a power
    rng = np.random.default_rng(11)
    shape = (len(SPREAD) if fixed_angle else 1, 2, 2)
    w = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    w2 = rng.standard_normal(shape)

    def objective(x):
        problem = _problem(x, fixed_angle=fixed_angle)
        s = gfem.solve(model, problem, options=OPTS).s.values
        return jnp.sum(jnp.real(w * s)) + jnp.sum(w2 * jnp.abs(s) ** 2)

    return objective


@pytest.mark.parametrize("fixed_angle", [False, True], ids=["single", "fixed_angle"])
@pytest.mark.parametrize("case", ["c1", "c1edge"])
def test_the_wave_vector_gradient_matches_differences_with_a_seam_port(
    models, case, fixed_angle
):
    objective = _objective(models[case], fixed_angle=fixed_angle)
    x = jnp.asarray(pc.C1_K[0])
    got = float(jax.grad(objective)(x))
    want = float(derivative(objective, x, 1.0, STEP))
    assert want != 0.0
    error = abs(got - want) / abs(want)
    assert error < GATE, f"{case}: adjoint {got}, difference {want}, error {error}"


def test_a_backward_keeps_no_wave_vector_state(models, monkeypatch):
    # the wave vector's term builds the unpaired operator and dense
    # per-direction vectors once per backward; a fixed-angle sweep runs one
    # rule per frequency, and none of them may hold these past its backward
    rules = []
    backward = DrivenRule.backward

    def spy(self, *args, **kwargs):
        rules.append(self)
        return backward(self, *args, **kwargs)

    monkeypatch.setattr(DrivenRule, "backward", spy)
    objective = _objective(models["c1edge"], fixed_angle=True)
    jax.grad(objective)(jnp.asarray(pc.C1_K[0]))
    # the parent's backward and one child's per frequency
    assert len(rules) == 1 + len(SPREAD)
    for rule in rules:
        assert rule.__dict__.get("_wave_vector_state") is None
        assert rule.__dict__.get("_medium_state") is None
    for rule in rules[1:]:
        assert "_last_plain" not in rule.__dict__
        assert "_last_operator" not in rule.__dict__
