r"""Driven(sweep="adaptive") on a 2D mesh, against the uniform sweep.

The line of ``docs/tutorials/data/line2d.msh`` (mm): a 40 mm line of width 6 mm
whose design layer holds a random lossy layer-grid design, swept over 41
points of 4-8 GHz at order 2, in Ez and in Hz (with ``PEC("side")``). The
uniform sweep of the same discrete problem is the reference.

Tolerances. Every solve here is a direct one: its error is round-off,
:math:`\kappa u` with :math:`u = 1.1\times10^{-16}` and :math:`\kappa` the
condition number of the system matrix (a few :math:`10^3` on this lossy
line), so two solves of one matrix agree to about :math:`10^{-12}` relative.
Gradients read the solution through an adjoint solve and a sum over elements,
which loses another factor :math:`10^2` to cancellation. The gates below are
a factor 10 above those estimates (the measured values sit near
:math:`10^{-13}`). Between samples the reduced model's own error governs:
the field error :math:`e` measured against the uniform solve, and gradient
errors of the order :math:`e`.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import derivative, unit_directions

import gfem
from gfem import design
from gfem._engine.driven2d import hz_signs

DATA = Path(__file__).parents[2] / "docs" / "tutorials" / "data"
GRID = tuple(float(f) for f in np.linspace(4e9, 8e9, 41))
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
ADAPTIVE_TOLERANCE = OPTIONS.adaptive_tolerance
#: Round-off of one direct solve of this line, relative: kappa u with kappa
#: up to a few 1e3 and u = 1.1e-16, and a factor 10 of margin.
SOLVE = 1e-11
#: The same through an adjoint solve and the sum over elements: two more
#: factors, 10 for the second solve and 10 for the cancellation of the sum.
GRADIENT = 1e-9
#: Rows read off the samples (the greedy may sample some of them), and the
#: fields kept: those and the last grid point, always a sample.
PROBES = (6, 17, 29, 36)
KEPT = [GRID[i] for i in PROBES] + [GRID[-1]]
POINTS = np.array([[x, y] for x in (5e-3, 20e-3, 35e-3) for y in (1e-3, 4e-3)])
PHASE = 0.3


@pytest.fixture(scope="module")
def mesh():
    return gfem.Mesh.from_gmsh(DATA / "line2d.msh", length_unit="mm")


@pytest.fixture(scope="module")
def layer(mesh):
    return design.LayerGrid(mesh, "design", pitch=1e-3)


def _relative(a, b):
    return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))


def _boundaries(polarization):
    return (gfem.PEC("side"),) if polarization == "Hz" else ()


def _ports():
    return (gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2"))


def _lossy(layer, rho):
    return gfem.MaterialField.interpolate(
        layer.to_elements(rho),
        gfem.Material(),
        gfem.Material(eps_r=6.0, tan_delta=0.02),
        scheme="linear",
    )


class Case:
    """One polarization: its model of a design, and what it solves."""

    def __init__(self, mesh, layer, polarization):
        self.mesh, self.layer, self.polarization = mesh, layer, polarization
        self.hz = polarization == "Hz"
        self.rho = jnp.asarray(np.random.default_rng(0).uniform(0.2, 0.8, layer.shape))
        self.kept = KEPT
        # the greedy sweep keeps the probe rows itself: its reduced model is
        # the one the frozen re-solve of its samples would build
        self.adaptive = gfem.solve(
            self.model(self.rho),
            self.problem(sweep="adaptive", keep_fields=KEPT),
            options=OPTIONS,
        )
        self.samples = self.adaptive.sweep.sampled_frequencies
        self.uniform = gfem.solve(
            self.model(self.rho), self.problem(keep_fields=KEPT), options=OPTIONS
        )
        sampled = set(self.samples)
        self.off = [i for i in PROBES if GRID[i] not in sampled]
        self.sample_rows = [GRID.index(f) for f in self.samples]
        # the checks below loop over these: none may be vacuous
        assert len(self.off) >= 2
        assert len(self.samples) >= 3
        assert GRID[-1] in sampled  # the greedy's endpoints come first
        # the reduced model's field error at each off-sample row: the worst
        # relative coefficient error over the two excited ports
        self.error = {
            i: max(
                _relative(
                    self.field(self.adaptive, GRID[i], p).coefficients,
                    self.field(self.uniform, GRID[i], p).coefficients,
                )
                for p in ("p1", "p2")
            )
            for i in self.off
        }
        #: a sample row, then two rows between samples
        self.rows = [self.sample_rows[2], *self.off[:2]]
        self._jacobians = {}

    def model(self, rho):
        return gfem.Model(
            self.mesh,
            materials={
                "feed": gfem.Material(),
                "design": _lossy(self.layer, rho),
            },
            boundaries=_boundaries(self.polarization),
            ports=_ports(),
        )

    def problem(self, **kwargs):
        return gfem.Driven(frequency=GRID, polarization=self.polarization, **kwargs)

    def field(self, result, f, port):
        return (result.h_field if self.hz else result.e_field)(f, port)

    def frozen(self, **kwargs):
        return self.problem(sweep="adaptive", samples=self.samples, **kwargs)

    def uniform_problem(self, **kwargs):
        """The uniform reference, over the whole grid and read at its rows.

        A wave port's mode between the grid's ends comes from the port mode
        sweep's reduced model, accurate to ``SolverOptions.port_mode_tolerance``
        and dependent on the grid; sweeping the same grid as the adaptive
        problem gives both the same modes, so a difference is the frozen
        basis's alone.
        """
        return self.problem(**kwargs)

    def jacobian(self, adaptive):
        """Gradients of `_functional` at ``rows``, one per row, solved once."""
        if adaptive not in self._jacobians:
            problem = self.frozen() if adaptive else self.uniform_problem()

            def objective(rho):
                s = gfem.solve(self.model(rho), problem, options=OPTIONS).s.values
                return jnp.stack([_functional(s[i]) for i in self.rows])

            self._jacobians[adaptive] = jax.jacrev(objective)(self.rho)
        return self._jacobians[adaptive]


@pytest.fixture(scope="module", params=["Ez", "Hz"])
def case(request):
    return request.getfixturevalue(f"{request.param.lower()}_case")


@pytest.fixture(scope="module")
def ez_case(mesh, layer):
    return Case(mesh, layer, "Ez")


@pytest.fixture(scope="module")
def hz_case(mesh, layer):
    return Case(mesh, layer, "Hz")


def _functional(s):
    """|S21|^2 plus a phase term of S11, of one S row."""
    return jnp.abs(s[1, 0]) ** 2 + PHASE * jnp.angle(s[0, 0])


def _row_objective(case, rows, adaptive):
    """The S functional summed over the grid ``rows``."""
    problem = case.frozen() if adaptive else case.uniform_problem()

    def objective(rho):
        s = gfem.solve(case.model(rho), problem, options=OPTIONS).s.values
        return sum(_functional(s[i]) for i in rows)

    return objective


# --- the sweep --------------------------------------------------------------------


def test_adaptive_s_matches_the_uniform_sweep(case):
    # The greedy holds the field's relative error e to adaptive_tolerance. S is
    # a bilinear functional of the field and its adjoint, stationary at the
    # exact pair, so its error is second order in e (Driven.sweep documents
    # this; the 3D gate is tolerance squared too): e^2 times a constant of the
    # order of |S| <= 1 on a passive line. The gate takes a factor 10 for that
    # constant, far above the 1e-11 round-off floor of a direct solve.
    diff = np.abs(
        np.asarray(case.adaptive.s.values) - np.asarray(case.uniform.s.values)
    ).max()
    assert diff <= 10 * ADAPTIVE_TOLERANCE**2
    assert case.adaptive.s.frequency == case.uniform.s.frequency
    assert case.adaptive.s.ports == case.uniform.s.ports


def test_sweep_info_reports_what_was_solved(case):
    info = case.adaptive.sweep
    assert info.kind == "adaptive"
    assert info.converged
    assert info.tolerance == ADAPTIVE_TOLERANCE
    assert info.sampled_frequencies == case.samples
    assert 3 <= len(info.sampled_frequencies) < len(GRID) // 2
    assert sum(info.solved) == len(info.sampled_frequencies)
    assert len(info.solved) == len(GRID)
    # at most 4 basis vectors per sample: real and imaginary part of the
    # solution, for each of the two excitations
    assert 0 < info.basis_size <= 4 * len(info.sampled_frequencies)
    assert len(info.sample_errors) == len(info.sampled_frequencies)
    assert "adaptive" in repr(case.adaptive)


# --- the kept fields ---------------------------------------------------------------


def test_kept_fields_are_reduced_fields_of_the_polarization(case):
    result = case.adaptive
    fields = result.h_fields if case.hz else result.e_fields
    other = result.e_fields if case.hz else result.h_fields
    assert isinstance(fields, gfem.results.ReducedFields)
    assert other == ()
    assert len(fields) == 2 * len(case.kept)
    assert result.kept == case.uniform.kept
    assert fields.quantity == case.polarization
    assert fields.unit == ("A/m" if case.hz else "V/m")
    assert (fields.space, fields.order) == ("h1", OPTIONS.order)
    # the frozen basis is padded to a size known before the solve
    assert fields.basis.shape[1] >= result.sweep.basis_size


def test_a_kept_field_at_a_sample_equals_the_uniform_one(case):
    f = GRID[-1]
    for port in ("p1", "p2"):
        got = case.field(case.adaptive, f, port)
        ref = case.field(case.uniform, f, port)
        assert (got.space, got.order, got.quantity, got.unit) == (
            ref.space,
            ref.order,
            ref.quantity,
            ref.unit,
        )
        assert float(got.omega) == pytest.approx(2 * np.pi * f, rel=1e-15)
        assert _relative(got.coefficients, ref.coefficients) <= SOLVE
        np.testing.assert_allclose(
            got.at(POINTS),
            ref.at(POINTS),
            rtol=0,
            atol=SOLVE * abs(ref.at(POINTS)).max(),
        )


def test_a_kept_field_off_a_sample_is_within_the_measured_error(case):
    # The greedy stops when its error estimate at the sampled frequencies
    # stays under adaptive_tolerance for adaptive_memory samples in a row; once
    # converged that estimate bounds the error between samples, so the
    # measured field error e (the Case fixture) is at most a factor 10 above
    # it. e bounds a point value's error up to the field's peak against that
    # point value: another factor 10.
    for i in case.off:
        assert 0 < case.error[i] <= 10 * ADAPTIVE_TOLERANCE
        for port in ("p1", "p2"):
            got = case.field(case.adaptive, GRID[i], port)
            ref = case.field(case.uniform, GRID[i], port)
            diff = np.abs(np.asarray(got.at(POINTS)) - np.asarray(ref.at(POINTS)))
            peak = np.abs(np.asarray(ref.at(POINTS))).max()
            assert diff.max() <= 10 * case.error[i] * peak


# --- gradients at the samples ------------------------------------------------------


def test_the_gradient_at_a_sample_equals_the_uniform_one(case):
    # At a sample the full solution lies in the reduced basis: the two
    # gradients are the same adjoint of the same matrix, to round-off.
    grad, full = case.jacobian(True)[0], case.jacobian(False)[0]
    assert _relative(grad, full) <= GRADIENT


def _feed_model(case, eps):
    """The feed region, touching both line ports, takes the design ``eps``."""
    n = len(case.mesh.elements("feed"))
    return gfem.Model(
        case.mesh,
        materials={
            "feed": gfem.MaterialField(region="feed", eps_r=jnp.full(n, 1.0) * eps),
            "design": gfem.Material(eps_r=6.0),
        },
        boundaries=_boundaries(case.polarization),
        ports=_ports(),
    )


def test_a_port_face_design_differentiates_like_the_uniform_sweep(case):
    row = case.sample_rows[2]
    eps = 1.5

    def objective(adaptive):
        problem = case.frozen()
        k = row
        if not adaptive:
            problem = case.uniform_problem()

        def f(e):
            s = gfem.solve(_feed_model(case, e), problem, options=OPTIONS).s.values
            return _functional(s[k])

        return f

    grad, full = jax.grad(objective(True))(eps), jax.grad(objective(False))(eps)
    assert abs(float(full)) > 1e-3
    assert abs(float(grad - full)) <= GRADIENT * abs(float(full))


# --- gradients between the samples -------------------------------------------------


def test_the_gradient_between_samples_follows_the_field_error(case):
    adaptive, full = case.jacobian(True), case.jacobian(False)
    for k, i in enumerate(case.rows[1:], start=1):
        # each gradient is the full solve's with the reduced solution in
        # place of the solution: off by about e kappa, kappa >= 1 the
        # conditioning of the gradient in the field; 10 e as in 3D.
        assert _relative(adaptive[k], full[k]) <= 10 * case.error[i]


def test_a_finite_difference_of_the_frozen_objective_follows_the_gradient(ez_case):
    # The Hz sign enters only through the port reads, which the carrier test
    # below and the gradient tests above cover; the difference is run in Ez.
    #
    # The frozen-sample objective J(rho) solves a basis that moves with rho;
    # the adaptive gradient holds the basis fixed. They differ by the basis'
    # motion, of the order of the field error e times |grad J|, plus the
    # fourth-order difference's own error: truncation h^4 J^(5) / 30 and
    # round-off 1.5 delta / h with delta = SOLVE |J|.
    case = ez_case
    rows = case.off[:1]
    objective = _row_objective(case, rows, True)
    grad = jax.grad(objective)(case.rho)
    full = case.jacobian(False)[1]
    d = unit_directions(np.random.default_rng(3), case.rho.shape, 1)[0]
    # h balances the two: J varies on a scale L >= 1 along the unit direction d
    # (the permittivity moves by 5 per unit of density, spread over the
    # pixels), so J^(5) ~ |J| / L^5 and truncation = round-off at
    # h^5 = 45 SOLVE L^5, h = 1.4e-2 L; 2e-2 is within a factor 2 of it, and
    # a larger L only lowers the truncation
    h = 2e-2
    fd = derivative(objective, case.rho, d, h)
    # truncation: the difference at 2h has 16 times the error of that at h,
    # so |fd(2h) - fd(h)| / 15 is the error at h
    truncation = abs(derivative(objective, case.rho, d, 2 * h) - fd) / 15
    roundoff = 1.5 * SOLVE * abs(float(objective(case.rho))) / h
    along = float(jnp.sum(grad * d))
    error = max(case.error[i] for i in rows)
    # the factor 10 of the gradient's own bound, on the norm of the gradient
    bound = 10 * error * float(jnp.linalg.norm(full)) + truncation + roundoff
    assert abs(fd - along) <= bound


# --- the sign of an Hz field -------------------------------------------------------


def test_an_hz_field_takes_its_ports_sign_on_the_cotangent_too(hz_case):
    # In Hz the field of a port whose orientation flips is the solved one
    # times -1. The sign is applied to the coordinates and to the cotangent
    # carrier; a measurement that is sensitive to the sign (the real part of a
    # complex multiple of the point value, not its modulus) would give the
    # opposite gradient without the carrier's.
    case = hz_case
    signs = hz_signs(case.model(case.rho), "Hz")
    assert list(signs) == [1.0, -1.0]
    f = GRID[case.sample_rows[2]]
    c = 0.3 - 0.7j
    point = np.array([[20e-3, 3e-3]])

    def objective(adaptive):
        problem = (
            case.frozen(keep_fields=[f])
            if adaptive
            else case.uniform_problem(keep_fields=[f])
        )

        def j(rho):
            result = gfem.solve(case.model(rho), problem, options=OPTIONS)
            return jnp.real(c * result.h_field(f, "p2").at(point)[0])

        return j

    grad, full = (
        jax.grad(objective(True))(case.rho),
        jax.grad(objective(False))(case.rho),
    )
    assert float(jnp.linalg.norm(full)) > 0
    assert _relative(grad, full) <= GRADIENT
    # and the value is the uniform one
    assert float(objective(True)(case.rho)) == pytest.approx(
        float(objective(False)(case.rho)), rel=SOLVE, abs=0
    )


# --- transformations ----------------------------------------------------------------


def test_a_jitted_frozen_objective_equals_the_eager_one(ez_case):
    # the transformation does not depend on the polarization: Ez only
    case = ez_case
    objective = _row_objective(case, case.off + case.sample_rows[:2], True)
    eager = float(objective(case.rho))
    jitted = float(jax.jit(objective)(case.rho))
    # the same operations compiled and not, so different rounding of the
    # same sums: agreement to the solve's round-off, not bitwise
    assert jitted == pytest.approx(eager, rel=SOLVE)


def test_a_greedy_sweep_cannot_be_differentiated(ez_case):
    # the refusal is the sweep's, not the polarization's: Ez only
    case = ez_case
    problem = case.problem(sweep="adaptive")

    def objective(rho):
        s = gfem.solve(case.model(rho), problem, options=OPTIONS).s.values
        return _functional(s[10])

    with pytest.raises(NotImplementedError, match="frozen sample set"):
        jax.grad(objective)(case.rho)


def test_a_field_measurement_differentiates_under_vmap(ez_case):
    case = ez_case
    f = GRID[case.sample_rows[2]]
    problem = case.frozen(keep_fields=[f])

    def objective(rho):
        result = gfem.solve(case.model(rho), problem, options=OPTIONS)
        return jnp.sum(jnp.abs(result.e_field(f, "p1").coefficients) ** 2)

    batch = jnp.stack([case.rho, 0.9 * case.rho])
    together = np.asarray(jax.vmap(jax.grad(objective))(batch))
    for member, got in zip(batch, together, strict=True):
        alone = np.asarray(jax.grad(objective)(member))
        assert np.abs(alone).max() > 0
        # the same solves, one per member (a sequential host call): only the
        # summation order of a direct solve differs, a few thousand ulp of a
        # system conditioned to a few 1e3, below the adjoint's GRADIENT bound
        assert np.linalg.norm(got - alone) <= GRADIENT * np.linalg.norm(alone)


# --- the result file ------------------------------------------------------------------


def test_an_adaptive_result_with_hz_fields_round_trips(mesh, tmp_path):
    model = gfem.Model(
        mesh,
        materials={"feed": gfem.Material(), "design": gfem.Material(eps_r=6.0)},
        boundaries=(gfem.PEC("side"),),
        ports=_ports(),
    )
    grid = GRID[::4]
    problem = gfem.Driven(
        frequency=grid,
        polarization="Hz",
        sweep="adaptive",
        samples=[grid[0], grid[-1], grid[5]],
        keep_fields=grid[3],
    )
    job = gfem.Job.from_json(
        gfem.Job(model, problem, OPTIONS).to_json(tmp_path / "j.json")
    )
    assert job.problem == problem
    result = job.run(out=tmp_path / "out")
    loaded = gfem.load_result(tmp_path / "out")
    assert loaded.sweep == result.sweep
    np.testing.assert_array_equal(loaded.s.values, result.s.values)
    got, back = result.h_field(grid[3], "p2"), loaded.h_field(grid[3], "p2")
    np.testing.assert_array_equal(back.coefficients, got.coefficients)
    assert back.quantity == "Hz"
    np.testing.assert_array_equal(loaded.h_fields.basis, result.h_fields.basis)
