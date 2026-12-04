r"""Gradients of the parameters of an `gfem.IncidentField` against differences.

The field's function is written with `jax.numpy` and takes its parameters
(`incident_parameter_cases`). The cases:

- a lossy dielectric cube in an air box in a perfectly matched layer
  (`free_space_cases.scatterer_model`, order 2, direct solves) lit by a TE
  plane wave of polar angle :math:`\theta` and amplitude :math:`a`:

  - the kept field equals `gfem.PlaneWave`'s at the same angle (the function
    is its closed form), and so does its incident part;
  - the mean squared coefficient of the kept field is quadratic in
    :math:`a`, so :math:`\partial J/\partial a = 2J/a` exactly;
  - its derivative by :math:`\theta` matches a fourth-order central difference;
  - so does the scattered part's, and the incident part's;
  - the gradient by the cube's permittivity and by :math:`\theta` in one call
    equals two calls;
  - over two frequency workers the gradient is the sequential one;

- a z-invariant Gaussian fiber lighting a slab grating
  (`free_space_cases.grating_slab`): the coupling efficiency :math:`|a_p|^2`
  of the wave port by the fiber's angle matches a difference, with the port
  waves read by the column and by reciprocity (`gfem.Driven`
  ``source_fields=False``), both gradients equal.
"""

import dataclasses
import functools
import math

import free_space_cases as fsc
import incident_parameter_cases as ipc
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import assert_gradient_matches

import gfem

pytestmark = pytest.mark.verification

OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
F = fsc.F0 / 2
T0 = 0.4
#: The cube's loss: the solve's field is complex everywhere.
EPS = fsc.SCATTERER_EPS - 0.3j
#: The angle's step, rad. The objectives vary on the scale
#: $s \approx 1/(k L)$ of the angular spectrum of the box, $k L \gtrsim 10$ for
#: a box of one wavelength with its layer, so $s \gtrsim 0.1$ rad. A fourth-order
#: central difference truncates at $(h/s)^4/30 \approx 3\times10^{-10}$ relative
#: at $h = 10^{-3}$; its round-off is $1.5\,\delta\, s/h$ with the solve's noise
#: $\delta \approx 10^{-12}$ relative (the factorization of an order-2 box with
#: condition number near $10^5$ times $\varepsilon$ is $2\times10^{-11}$ at most,
#: 1e-13 measured on this one), at most $1.5\times10^{-10}$. Gate: $10^{-7}$.
ANGLE_STEP = 1e-3
ANGLE_GATE = 1e-7
#: The gradient that the exact adjoint gives against the exact solution's
#: closed form $2J/a$: the two solves (forward and adjoint) of one system
#: differ from the exact ones by backward errors amplified by the operator's
#: condition number, $\kappa(A)\,\varepsilon \lesssim 10^{6}\times
#: 2.2\times10^{-16} = 2\times10^{-10}$ per solve; the gate is ten times that.
ADJOINT_GATE = 2e-9
#: Two evaluations of the same field's pullback: the function is one closed
#: form, so only the argument of its phase differs, by one rounding of
#: $k\cdot r$ (at most $|k r| \varepsilon \approx 10\times1.1\times10^{-16}$
#: relative), times the condition number of the solve's response to the
#: right-hand side, at most $\kappa(A) \approx 10^{5}$ at order 2 on this box:
#: $10^{-10}$ worst case, $10^{-14}$ measured.
FIELD_GATE = 1e-10


#: Each block's factorization is the sequential sweep's up to the order of a
#: direct solve's reductions, which a thread count changes (5e-14 measured
#: between counts on a similar box): the same sums, a few ulps apart.
WORKERS_GATE = 1e-12


@pytest.fixture(scope="module")
def cube(tmp_path_factory):
    return fsc.scatterer_model(
        fsc.scatterer_box(tmp_path_factory.mktemp("cube") / "cube.msh"), field=True
    )


def _lossy(model, eps=EPS):
    n = len(model.mesh.elements("scat"))
    return model.with_material("scat", gfem.MaterialField(eps_r=jnp.full(n, eps)))


def _field(theta, amplitude=1.0):
    return gfem.IncidentField(
        "w", ipc.plane_wave, parameters={"theta": theta, "amplitude": amplitude}
    )


def _result(model, source, frequency=F, **options):
    problem = gfem.Driven(frequency, excite=(), sources=source, keep_fields=True)
    return gfem.solve(model, problem, options=dataclasses.replace(OPTIONS, **options))


def _mean_square(c):
    return jnp.sum(jnp.abs(c) ** 2) / c.shape[0]


def _total(model, theta, amplitude=1.0):
    result = _result(model, _field(theta, amplitude))
    return _mean_square(result.e_field(F, "w").coefficients)


def _part(model, theta, part):
    result = _result(model, _field(theta))
    return _mean_square(result.e_field(F, "w", part=part).coefficients)


def test_the_function_is_the_plane_wave_s_closed_form(cube):
    model = _lossy(cube)
    plane = gfem.PlaneWave("w", theta=T0, phi=ipc.PHI, polarization="TE")
    got, want = _result(model, _field(T0)), _result(model, plane)
    for part in ("total", "incident"):
        a = np.asarray(got.e_field(F, "w", part=part).coefficients)
        b = np.asarray(want.e_field(F, "w", part=part).coefficients)
        error = np.abs(a - b).max() / np.abs(b).max()
        print(f"{part}: relative difference {error:.2g}")  # noqa: T201
        assert error < FIELD_GATE, part


def test_the_amplitude_gradient_is_twice_the_value_over_the_amplitude(cube):
    model = _lossy(cube)
    value, grad = jax.value_and_grad(_total, argnums=(1, 2))(
        model, jnp.asarray(T0), jnp.asarray(1.0)
    )
    value = float(value)
    error = abs(float(grad[1]) - 2 * value) / (2 * value)
    print(f"d J / d a against 2 J / a: {error:.2g}")  # noqa: T201
    assert value > 0
    assert error < ADJOINT_GATE


def test_the_angle_gradient_of_the_kept_field(cube):
    model = _lossy(cube)
    assert_gradient_matches(
        lambda t: _total(model, t),
        jnp.asarray(T0),
        [np.asarray(1.0)],
        step=ANGLE_STEP,
        rel=ANGLE_GATE,
    )


@pytest.mark.parametrize("part", ["scattered", "incident"])
def test_the_angle_gradient_of_a_part_of_the_kept_field(cube, part):
    model = _lossy(cube)
    assert_gradient_matches(
        lambda t: _part(model, t, part),
        jnp.asarray(T0),
        [np.asarray(1.0)],
        step=ANGLE_STEP,
        rel=ANGLE_GATE,
    )


def test_a_design_and_the_angle_in_one_call_are_two_calls(cube):
    n = len(cube.mesh.elements("scat"))
    eps = jnp.full(n, EPS.real) * jnp.asarray(np.linspace(0.95, 1.05, n))

    def objective(eps, theta):
        moved = cube.with_material("scat", gfem.MaterialField(eps_r=eps - 0.3j))
        return _total(moved, theta)

    theta = jnp.asarray(T0)
    both = jax.grad(objective, argnums=(0, 1))(eps, theta)
    by_eps = jax.grad(objective, argnums=0)(eps, theta)
    by_theta = jax.grad(objective, argnums=1)(eps, theta)
    assert np.abs(by_eps).max() > 0
    assert float(by_theta) != 0
    # the same adjoint columns and factorization, the same sums: the two
    # computations run the same operations (1e-12 leaves room for a thread
    # count that reorders a direct solve: 5e-14 measured between counts)
    scale = np.abs(by_eps).max()
    assert np.abs(both[0] - by_eps).max() <= 1e-12 * scale
    assert abs(float(both[1]) - float(by_theta)) <= 1e-12 * abs(float(by_theta))


def test_two_frequency_workers_give_the_sequential_gradient(cube):
    model = _lossy(cube)
    grid = (F, 1.1 * F)

    def objective(theta, workers):
        source = gfem.IncidentField(
            "w", ipc.plane_wave, parameters={"theta": theta, "amplitude": 1.0}
        )
        problem = gfem.Driven(grid, excite=(), sources=source, keep_fields=True)
        options = dataclasses.replace(OPTIONS, frequency_workers=workers)
        result = gfem.solve(model, problem, options=options)
        return sum(_mean_square(result.e_field(f, "w").coefficients) for f in grid)

    theta = jnp.asarray(T0)
    one = float(jax.grad(objective)(theta, 1))
    two = float(jax.grad(objective)(theta, 2))
    assert one != 0
    error = abs(one - two) / abs(one)
    print(f"workers: gradient difference {error:.2g}")  # noqa: T201
    assert error < WORKERS_GATE


# --- a fiber lighting a grating: the coupling efficiency --------------------------

UM = fsc.UM
FIBER_ANGLE = math.radians(10)


@pytest.fixture(scope="module")
def grating(tmp_path_factory):
    mesh = fsc.grating_slab(
        tmp_path_factory.mktemp("grating") / "grating.msh", h_ox=0.25
    )
    function = functools.partial(
        ipc.fiber,
        waist=1.5 * UM,
        focus=(1.6 * UM, 0.22 * UM),
        thickness=mesh.section_thickness,
    )
    return fsc.grating_model(mesh), function


def _coupling(grating, angle, *, source_fields=True):
    model, function = grating
    fiber = gfem.IncidentField("fiber", function, parameters={"angle": angle})
    problem = gfem.Driven(fsc.GRATING_F0, sources=fiber, source_fields=source_fields)
    result = gfem.solve(model, problem, options=OPTIONS)
    return jnp.abs(result.port_wave("p1", "fiber")[0]) ** 2


#: The fiber's angular spectrum has width $s = 2/(k n w_0) \approx 0.18$ rad,
#: so a fourth-order difference at $h = 10^{-3}$ truncates at
#: $(h/s)^4/30 \approx 3\times10^{-11}$ and rounds off at $1.5\,\delta\,s/h$,
#: $\delta = 10^{-12}$: $3\times10^{-10}$ (measured $8\times10^{-10}$, a
#: solver noise near $2\times10^{-12}$). The gate is $10^{-8}$, a dozen times the
#: measured error, so that it sees the direct reading of the scattered field
#: $F D\bar a$: its size is $4.5\times10^{-8}$ of the gradient here (the fiber
#: is far from the port), and dropping it must fail.
COUPLING_GATE = 1e-8
#: The column and reciprocal paths solve different right-hand sides on the
#: same factorization, so they differ by the solves' backward errors amplified
#: by the condition number: $\kappa(A)\,\varepsilon \lesssim 10^{6}\times
#: 2.2\times10^{-16}$ per solve; the same bound as the cube's incident
#: gradients by reciprocity, whose gate this is.
RECIPROCAL_GATE = 2e-9


def test_the_coupling_gradient_by_the_fiber_angle(grating):
    angle = jnp.asarray(FIBER_ANGLE)
    assert_gradient_matches(
        lambda a: _coupling(grating, a),
        angle,
        [np.asarray(1.0)],
        step=ANGLE_STEP,
        rel=COUPLING_GATE,
    )


def test_the_coupling_gradient_by_reciprocity_is_the_column_path_s(grating):
    angle = jnp.asarray(FIBER_ANGLE)
    column = float(jax.grad(lambda a: _coupling(grating, a))(angle))
    reciprocal = float(
        jax.grad(lambda a: _coupling(grating, a, source_fields=False))(angle)
    )
    assert column != 0
    error = abs(reciprocal - column) / abs(column)
    print(f"reciprocal against column gradient: {error:.2g}")  # noqa: T201
    assert error < RECIPROCAL_GATE
