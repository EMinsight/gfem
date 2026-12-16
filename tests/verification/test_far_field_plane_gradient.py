r"""The far field's gradient by the heights of a background stack's planes, solved.

The setups of `test_stack_plane_gradient`: the mesh nodes move with a 1D hat
equal to 1 on the moving plane and the stack is rebuilt from the same parameter
:math:`t`; both are moved together in the fourth-order differences
(`finite_differences`), solved direct, each evaluation as if alone. The
objective is :math:`\mathrm{Re}\,F`, :math:`\mathrm{Im}\,F` and :math:`|F|^2`
of `gfem.far_field`:

- a dipole over the film on glass by the film-top plane, in both half-spaces;
- the same stack on a PEC ground plane, by the ground's height;
- a plane wave over the film, the scattered field of a particle on it: the
  field's incident part carries the plane too.

Error budget (``STEP``, ``DELTA``): the step is :math:`10^{-3}` of the film's
thickness, so the fourth-order truncation is about :math:`(k h)^4/30 \approx
10^{-13}` relative (:math:`k h = 2.4\times10^{-3}`); the round-off of a
difference is :math:`1.5\,\delta\,|J|/h` with the solves' relative spread
:math:`\delta = 8.4\times10^{-13}` of `test_stack_plane_gradient`. Both sit far
below the :math:`10^{-6}` gate; the measured errors are in each test.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import RTOL, _alone
from test_stack_plane_gradient import (  # noqa: F401 - fixtures
    PROBE_ABOVE,
    STEP,
    UM,
    F,
    _options,
    _problem,
    _stack,
    film,
    grounded,
)

import gfem

pytestmark = pytest.mark.verification

#: The solves' relative spread (the sibling module's measure).
DELTA = 8.4e-13
#: Directions above and below the stack, off the axis and the horizon.
UP, DOWN = (1.1, 0.4), (np.pi - 0.9, 0.4)


def _outputs(amplitudes):
    """Re, Im of the amplitudes ``(2 n,)`` and :math:`|F|^2` of each pair."""
    power = jnp.sum(jnp.abs(amplitudes.reshape(-1, 2)) ** 2, axis=1)
    return jnp.concatenate([jnp.real(amplitudes), jnp.imag(amplitudes), power])


def _amplitudes(result, model, name, directions):
    out = []
    for theta, phi in directions:
        ff = gfem.far_field(result, name, theta, phi, model=model)
        out += [ff.e_theta[0], ff.e_phi[0]]
    return jnp.stack(out)


def _samples(objective, h):
    return [np.asarray(_alone(objective, jnp.asarray(k * h))) for k in (-2, -1, 1, 2)]


def _assert_matches(objective, record_property):
    gradient = np.asarray(_alone(jax.jacrev(objective), jnp.asarray(0.0)))
    for h in (STEP, STEP / 2):
        samples = _samples(objective, h)
        difference = (8 * (samples[2] - samples[1]) - (samples[3] - samples[0])) / (
            12 * h
        )
        # each sample off by up to DELTA |J|, the weights' magnitudes sum to
        # 18/12: the difference's round-off is at most 1.5 DELTA |J| / h
        allowed = RTOL * np.abs(difference) + 1.5 * DELTA * np.max(np.abs(samples)) / h
        error = np.abs(gradient - difference)
        record_property(
            f"worst error over the gate at h={h:.3g}",
            str(float(np.max(error / allowed))),
        )
        assert (error < allowed).all(), (gradient, difference, error / allowed)


def _dipole_case(case, directions, position, record_property):
    dipole = gfem.ElectricDipole("d", position=position, moment=(0, 1e-30, 1e-30))
    problem = gfem.Driven(F, sources=dipole, keep_fields=True)

    def objective(t):
        model = case.model.replace(
            mesh=case.mesh.with_nodes(case.x0 + t * case.velocity),
            background=case.stack(t),
        )
        result = gfem.solve(model, problem, options=_options(2))
        return _outputs(_amplitudes(result, model, "d", directions))

    _assert_matches(objective, record_property)


def test_a_dipole_over_a_film_on_glass_by_the_film_top_plane(request, record_property):
    case = request.getfixturevalue("film")
    # above the particle, off the grid's faces
    position = np.array([0.37, 0.43, 0.81]) * UM
    _dipole_case(case, (UP, DOWN), position, record_property)


def test_a_dipole_over_a_grounded_slab_by_the_ground_height(request, record_property):
    case = request.getfixturevalue("grounded")
    _dipole_case(case, (UP, (0.5, 2.0)), PROBE_ABOVE[0], record_property)


@pytest.mark.parametrize("polarization", ["TE", "TM"])
def test_the_scattered_field_of_a_plane_wave_by_the_film_top_plane(
    request, polarization, record_property
):
    case = request.getfixturevalue("film")
    problem = _problem(polarization)

    def objective(t):
        model = case.model.replace(
            mesh=case.mesh.with_nodes(case.x0 + t * case.velocity),
            background=_stack(t),
        )
        result = gfem.solve(model, problem, options=_options(1))
        return _outputs(_amplitudes(result, model, "w", (UP, DOWN)))

    _assert_matches(objective, record_property)
