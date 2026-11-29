r"""`gfem.KerrDriven` through the public API, on the loaded topology line.

L1 is the line of ``line2d.msh`` (eps 10, 5 GHz, order 2) with a Kerr section
of :math:`n_2 = 6\times10^{-3}` m^2/W, the width of the line in m: the incident
power in W/m is then :math:`n_2 I_\mathrm{in}`, the variable of the exact 1D
slab (``tests/kerr_slab.py``), and its response has no turning point.
"""

import dataclasses
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kerr_slab import Slab
from loaded_line import SECTION, WIDTH
from scipy.constants import c

import gfem
from gfem._engine import kerr_driven as kd

DATA = Path(__file__).parents[2] / "docs" / "tutorials" / "data"
N2 = 6e-3
FREQUENCY = 5e9
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct", threads=1)
#: Unsorted on purpose: results keep the order given.
POWERS = [0.04, 1e-10, 1e-6, 0.01]


def line_model(mesh, eps=10.0, feed=None, **kerr):
    return gfem.Model(
        mesh,
        materials={
            "feed": gfem.Material(eps_r=1.0) if feed is None else feed,
            "design": gfem.Material(eps_r=eps, **kerr),
        },
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )


def problem(powers=POWERS, **kwargs):
    kwargs = {"excite": "p1", "polarization": "Ez"} | kwargs
    return gfem.KerrDriven(FREQUENCY, incident_power=powers, **kwargs)


@pytest.fixture(scope="module")
def mesh():
    return gfem.Mesh.from_gmsh(DATA / "line2d.msh", length_unit="mm")


@pytest.fixture(scope="module")
def model(mesh):
    return line_model(mesh, nonlinear_index=N2)


class Records(logging.Handler):
    """The records of ``gfem.solver``, kept."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture(scope="module")
def run(model, tmp_path_factory):
    """One job run (the solve all but the jitted test read), its logs and bundle."""
    out = tmp_path_factory.mktemp("kerr") / "out"
    job = gfem.Job(model, problem(keep_fields=True), OPTIONS)
    handler, logger = Records(), logging.getLogger("gfem.solver")
    # setLevel, not the attribute: it clears the logger's cache of enabled levels,
    # which an earlier solve in the process may have filled
    level = logger.level
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    try:
        result = job.run(out)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return SimpleNamespace(job=job, result=result, records=handler.records, out=out)


@pytest.fixture(scope="module")
def solved(run):
    return run.result


def transmission(result, ramp="up"):
    return abs(np.asarray(result.port_wave("p2", ramp))) ** 2 / np.asarray(
        result.incident_power
    )


# --- the surface ---------------------------------------------------------------------


def test_problem_properties_and_pytree():
    p = problem()
    assert p.frequency == FREQUENCY
    assert p.incident_power == tuple(POWERS)
    assert p.n_powers == 4
    assert (p.excite, p.polarization, p.keep_fields) == ("p1", "Ez", False)
    assert problem(0.5).incident_power == (0.5,)
    leaves = jax.tree_util.tree_leaves(p)
    assert len(leaves) == 1
    assert "KerrDriven(" in repr(p)


def test_result_surface_and_shapes(solved):
    r = solved
    assert r.ports == ("p1", "p2")
    assert (r.frequency, r.excite, r.polarization) == (FREQUENCY, "p1", "Ez")
    # the order given, not sorted
    np.testing.assert_array_equal(np.asarray(r.incident_power), POWERS)
    assert r.port_waves.shape == (2, 4, 2)
    assert r.port_wave("p2").shape == (4,)
    assert len(r.e_fields) == 8
    # curve: from zero power, nondecreasing here (no fold), branch 0, no turning point
    assert r.curve_power[0] == 0.0
    assert r.curve_power[-1] > max(POWERS)
    assert np.all(np.diff(r.curve_power) > 0)
    assert r.curve_branch.dtype.kind == "i"
    assert not r.curve_branch.any()
    assert r.turning_points.shape == (0,)
    assert r.curve_wave("p2").shape == r.curve_power.shape
    assert "KerrDrivenResult(4 powers" in repr(r)


def test_ramp_order_and_one_state_without_a_loop(solved):
    # no turning point: the first and last crossings are the same state, and the
    # engine returns one object for both, so the two ramps hold the same numbers
    # bit for bit (the values are copies of one array)
    np.testing.assert_array_equal(solved.port_waves[0], solved.port_waves[1])
    for power in POWERS:
        up, down = solved.e_field(power), solved.e_field(power, ramp="down")
        np.testing.assert_array_equal(up.coefficients, down.coefficients)
    with pytest.raises(ValueError, match="'up' or 'down'"):
        solved.port_wave("p2", ramp="sideways")
    with pytest.raises(KeyError, match="no port 'p9'"):
        solved.port_wave("p9")
    with pytest.raises(KeyError, match="no port 'p9'"):
        solved.curve_wave("p9")


def test_e_field_matches_the_requested_power_to_1e_9(solved):
    field = solved.e_field(0.01 * (1 + 5e-10))
    assert field.quantity == "Ez"
    assert field.unit == "V/m"
    with pytest.raises(KeyError, match="not requested"):
        solved.e_field(0.01 * (1 + 5e-9))


def test_e_field_without_kept_fields_raises(solved):
    bare = dataclasses.replace(solved, e_fields=())
    with pytest.raises(KeyError, match="keep_fields=True"):
        bare.e_field(0.01)


def test_to_xarray(solved):
    xr = pytest.importorskip("xarray")
    data = solved.to_xarray()
    assert isinstance(data, xr.Dataset)
    assert data["port_waves"].dims == ("ramp", "power", "port")
    assert data["curve_wave"].shape == (solved.curve_power.size, 2)
    assert data["turning_points"].shape == (0,)
    assert data["port_waves"].attrs["units"] == "sqrt(W/m)"
    assert data["curve_power"].attrs["units"] == "W/m"
    # a 3D result has no polarization and carries powers in W
    cubic = dataclasses.replace(solved, polarization=None).to_xarray()
    assert cubic["port_waves"].attrs["units"] == "sqrt(W)"
    assert cubic["curve_wave"].attrs["units"] == "sqrt(W)"
    assert cubic["curve_power"].attrs["units"] == "W"
    assert cubic["turning_points"].attrs["units"] == "W"


# --- the physics, through the public API --------------------------------------------


def test_low_power_limit_is_the_linear_driven_s(solved, mesh):
    linear = gfem.solve(
        line_model(mesh, nonlinear_index=N2),
        gfem.Driven((FREQUENCY,), excite="p1", polarization="Ez"),
        options=OPTIONS,
    ).s
    i = POWERS.index(1e-10)
    a = math.sqrt(1e-10)
    # The deviation is the Kerr shift: the slope (5.7 per W/m, measured 5.5e-10
    # and 5.7e-10 at this power) times 1e-10 = 6e-10. The direct solves add
    # cond(A) eps, measured below 1e-14 here and far below the shift on any
    # platform. The gate 2e-9 is 3.5 times the measured deviation.
    assert abs(solved.port_wave("p1")[i] / a - linear["p1", "p1"][0]) <= 2e-9
    assert abs(solved.port_wave("p2")[i] / a - linear["p2", "p1"][0]) <= 2e-9


def test_kept_field_is_the_driven_field_at_low_power(solved, mesh):
    linear = gfem.solve(
        line_model(mesh, nonlinear_index=N2),
        gfem.Driven((FREQUENCY,), excite="p1", polarization="Ez", keep_fields=True),
        options=OPTIONS,
    )
    reference = np.asarray(linear.e_field(FREQUENCY, "p1").coefficients)
    kept = np.asarray(solved.e_field(1e-10).coefficients) / math.sqrt(1e-10)
    # as the waves: a Kerr shift of 6e-10 (measured 6.3e-10 relative to the
    # field's largest entry), the direct-solve round-off negligible; the gate
    # 2e-9 is 3.2 times the measured value
    assert np.max(np.abs(kept - reference)) <= 2e-9 * np.max(np.abs(reference))


def test_first_order_slope_matches_the_exact_slab(solved):
    # T(P) = T0 + T1 P + O(P^2); the FEM T1 against the exact 1D slab's, from the
    # difference of two powers. The second-order term is P T2 / T1 ~ 1e-6 of the
    # slope at 1e-6 W/m; the discretization error of the slope on this mesh is
    # measured at 1.9e-6; the gate is 1e-2, three decades above the measured
    # error and well under any wrong-coefficient error (a factor 4/3 or 2 in kappa
    # moves the slope by 33 % or more).
    slab = Slab(
        wavelength=c / FREQUENCY,
        thickness=(SECTION[1] - SECTION[0]) * 1e-3,
        eps_l=10.0,
        n2=N2,
    )
    low, high = 1e-10, 1e-6
    exact = [slab.at_input(p / (WIDTH * 1e-3), samples=8)[0]["T"] for p in (low, high)]
    t = transmission(solved)
    fem = (t[POWERS.index(high)] - t[POWERS.index(low)]) / (high - low)
    reference = (exact[1] - exact[0]) / (high - low)
    assert abs(fem / reference - 1) <= 1e-2


def test_lossless_balance_on_the_ramp_states_and_the_curve(solved):
    # n2 only: the identity P = sum |b|^2 holds to the Newton residual (measured
    # 3e-13 on this line); the gate is 1e-9, three decades
    # above that and far below any term of the physics (the Kerr shift is 1e-1)
    power = np.asarray(solved.incident_power)
    for ramp in (0, 1):
        total = np.sum(np.abs(np.asarray(solved.port_waves[ramp])) ** 2, axis=1)
        assert np.max(np.abs(1 - total / power)) <= 1e-9
    curve = solved.curve_power[1:]
    waves = np.stack([solved.curve_wave(p) for p in solved.ports], axis=1)[1:]
    balance = np.abs(1 - np.sum(np.abs(waves) ** 2, axis=1) / curve)
    assert balance.max() <= 1e-9


def test_driven_answer_is_unchanged_when_materials_carry_n2(mesh):
    # `gfem.Driven` never reads the Kerr properties: both solves run the same
    # operations on the same mesh, one thread, so the S-matrices are equal
    driven = gfem.Driven((FREQUENCY,), excite="p1", polarization="Ez")
    plain = gfem.solve(line_model(mesh), driven, options=OPTIONS).s.values
    kerr = gfem.solve(line_model(mesh, nonlinear_index=N2), driven, options=OPTIONS)
    np.testing.assert_array_equal(np.asarray(kerr.s.values), np.asarray(plain))


def test_a_traced_solve_returns_the_ramp_states_and_no_curve(model, solved):
    @jax.jit
    def run(powers):
        return gfem.solve(model, problem(powers, keep_fields=True), options=OPTIONS)

    traced = run(jnp.asarray(POWERS))
    assert traced.port_waves.shape == (2, 4, 2)
    assert len(traced.e_fields) == 8
    assert traced.curve_power is None
    assert traced.curve_branch is None
    assert traced.turning_points is None
    # the same host solve as the eager one: its Newton iterations are identical, so
    # the values agree to the iteration's own update tolerance of 1e-10
    np.testing.assert_allclose(
        np.asarray(traced.port_waves), np.asarray(solved.port_waves), rtol=1e-10
    )
    with pytest.raises(ValueError, match="eager solve"):
        traced.curve_wave("p2")

    @jax.jit
    def curve(powers):
        return gfem.solve(model, problem(powers), options=OPTIONS).curve_wave("p2")

    with pytest.raises(ValueError, match="eager solve"):
        curve(jnp.asarray(POWERS))


def test_job_codec_round_trips_the_problem_and_the_result(run, tmp_path):
    again = gfem.Job.from_json(run.job.to_json(tmp_path / "job.json"))
    q, p = again.problem, run.job.problem
    assert isinstance(q, gfem.KerrDriven)
    assert (q.frequency, q.incident_power, q.excite) == (
        FREQUENCY,
        p.incident_power,
        "p1",
    )
    assert (q.polarization, q.keep_fields) == ("Ez", True)
    loaded = gfem.load_result(run.out)
    assert isinstance(loaded, gfem.KerrDrivenResult)
    np.testing.assert_array_equal(
        np.asarray(loaded.port_waves), np.asarray(run.result.port_waves)
    )
    np.testing.assert_array_equal(loaded.curve_power, run.result.curve_power)
    np.testing.assert_array_equal(loaded.curve_branch, run.result.curve_branch)
    np.testing.assert_array_equal(loaded.turning_points, run.result.turning_points)
    assert loaded.ports == run.result.ports
    assert len(loaded.e_fields) == 8


def test_solve_logs_one_info_record_and_one_debug_record_per_state(run):
    kerr = [r for r in run.records if r.getMessage().startswith("kerr driven")]
    info = [r for r in kerr if r.levelname == "INFO"]
    debug = [r for r in kerr if r.levelname == "DEBUG"]
    assert len(info) == 1
    assert "continuation steps" in info[0].getMessage()
    assert len(debug) == 8  # four powers, two ramps
    assert "relative residual" in debug[0].getMessage()


# --- refusals, each by its message ---------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"frequency": [4e9, 5e9]}, ValueError, "solve one KerrDriven per frequency"),
        ({"frequency": 0.0}, ValueError, "one frequency in Hz"),
        ({"frequency": float("nan")}, ValueError, "one frequency in Hz"),
        ({"incident_power": []}, ValueError, "each > 0 and given once"),
        ({"incident_power": [1.0, float("inf")]}, ValueError, "each > 0"),
        ({"incident_power": [1.0, -2.0]}, ValueError, "each > 0"),
        ({"incident_power": [0.0]}, ValueError, "each > 0"),
        ({"incident_power": [1.0, 2.0, 1.0]}, ValueError, "is repeated"),
        ({"excite": None}, TypeError, "feeds one port"),
        ({"excite": ["p1", "p2"]}, TypeError, "do not superpose"),
        ({"excite": 3}, TypeError, "Give one port name"),
        ({"polarization": "Hz"}, NotImplementedError, "curl term"),
        ({"polarization": "Xz"}, ValueError, "polarization must be"),
        ({"keep_fields": 1}, TypeError, "keep_fields is True or False"),
    ],
)
def test_construction_refusals(kwargs, error, message):
    arguments = {
        "frequency": FREQUENCY,
        "incident_power": 1.0,
        "excite": "p1",
        "polarization": "Ez",
    } | kwargs
    frequency = arguments.pop("frequency")
    with pytest.raises(error, match=message):
        gfem.KerrDriven(frequency, **arguments)


def test_a_traced_frequency_is_refused():
    @jax.jit
    def build(f):
        return gfem.KerrDriven(f, incident_power=1.0, excite="p1").n_powers

    with pytest.raises(gfem.NonDifferentiableError, match="fixed number"):
        build(jnp.asarray(FREQUENCY))


def test_no_polarization_on_a_2d_mesh(model):
    with pytest.raises(ValueError, match='pass KerrDriven\\(polarization="Ez"\\)'):
        gfem.solve(model, problem(polarization=None), options=OPTIONS)


def test_excite_must_be_a_port(model):
    with pytest.raises(ValueError, match=r"names port 'nowhere'.*'p1', 'p2'"):
        gfem.solve(model, problem(excite="nowhere"), options=OPTIONS)


def test_a_model_without_a_nonlinear_region(mesh):
    with pytest.raises(ValueError, match=r"No nonlinear region: solve gfem.Driven"):
        gfem.solve(line_model(mesh), problem(), options=OPTIONS)


def test_a_nonlinear_region_touching_a_port_face(mesh):
    feed = gfem.Material(eps_r=1.0, two_photon_absorption=1e-3)
    with pytest.raises(ValueError, match="'feed' \\(nonlinear\\) touches port 'p1'"):
        gfem.solve(line_model(mesh, feed=feed), problem(), options=OPTIONS)


def test_a_3d_mesh_is_refused_by_the_rule():
    # the 3D refusal comes before anything reads the model
    stub = SimpleNamespace(mesh=SimpleNamespace(dim=3))
    with pytest.raises(NotImplementedError, match="solves 2D models"):
        kd.KerrDriven2DRule(stub, problem(polarization=None), OPTIONS)


def test_periodic_cells_are_refused():
    stub = SimpleNamespace(mesh=SimpleNamespace(dim=2), _periodic=(1,), ports=())
    with pytest.raises(NotImplementedError, match="periodic cell"):
        kd.KerrDriven2DRule(stub, problem(), OPTIONS)


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        (
            gfem.SolverOptions(order=2, linear_solver="petsc"),
            ValueError,
            "linear_solver='direct'",
        ),
        (
            gfem.SolverOptions(order=2, linear_solver="bddc_gmres"),
            NotImplementedError,
            "bddc_gmres",
        ),
        (
            gfem.SolverOptions(order=2, device="cuda"),
            NotImplementedError,
            "device='cuda'",
        ),
        (
            gfem.SolverOptions(order=2, frequency_workers=2),
            ValueError,
            "frequency_workers",
        ),
    ],
)
def test_solver_option_refusals(model, options, error, message):
    with pytest.raises(error, match=message):
        gfem.solve(model, problem(), options=options)


def test_several_processes_are_refused(model):
    with pytest.raises(NotImplementedError, match="several processes"):
        gfem.solve(model, problem(), options=OPTIONS, comm=object())


def test_a_port_offset_is_refused(mesh):
    # the waves are read at the port surface: no de-embedding is applied
    shifted = gfem.Model(
        mesh,
        materials=line_model(mesh, nonlinear_index=N2).materials,
        ports=(gfem.WavePort("p1", "port1", offset=1e-3), gfem.WavePort("p2", "port2")),
    )
    with pytest.raises(NotImplementedError, match="does not de-embed"):
        gfem.solve(shifted, problem(), options=OPTIONS)


def test_a_lost_continuation_raises_with_the_power_reached(model, monkeypatch):
    monkeypatch.setattr(kd, "MAX_STEPS", 1)
    with pytest.raises(gfem.KerrConvergenceError, match=r"did not reach .* W/m"):
        gfem.solve(model, problem([0.05]), options=OPTIONS)
    assert issubclass(gfem.KerrConvergenceError, RuntimeError)


def test_gradient_refusals_of_the_rule(model):
    rule = kd.KerrDriven2DRule(model, problem(), OPTIONS)
    assert "shape gradients of KerrDriven are not supported" in (
        rule.unsupported_input(("nodes",)) or ""
    )
    assert "crystal constant" in (
        rule.unsupported_input(("material", "design", "nonlinear_anisotropy")) or ""
    )
    assert rule.unsupported_input(("material", "design", "eps_r")) is None
