r"""An incident field sampled on the mesh (`gfem.IncidentField.tabulate`).

The table holds the function's own values at the points a solve reads it at
(`gfem.TabulatedIncidentField`), so a solve with it and a solve with the
function share every input but the lookup.

Gates.

- The load's coefficients and the kept incident part are exact: the table
  returns the numbers the function gave, the interpolation applies the same
  operations to them, and gfem makes no other use of the field. They are
  compared with `numpy.array_equal`.
- The solved quantities (port waves, kept total and scattered fields) of the
  function and of the table, as two sources of one problem, agree to
  :math:`10^{-12}` relative to the field's norm. The two right-hand sides are
  the same bit pattern and the factorization is shared; what differs is the
  arithmetic of a blocked solve on different columns, which is the round-off
  of one solve, :math:`\kappa\epsilon` with :math:`\kappa\sim10^{2}`-:math:`10^{3}`
  here and :math:`\epsilon = 1.1\times10^{-16}`, so about :math:`10^{-13}`; the
  gate is the one the same kind of comparison has in
  ``test_incident_solve.py``, with its margin.
- A reciprocal port wave is a different computation (a port's own solve and a
  subtraction, see ``test_incident_solve.py``): its gate is that file's
  :math:`2\times10^{-12}`.
"""

import json

import free_space_cases as fs
import jax
import jax.numpy as jnp
import numpy as np
import pml_cases as pc
import pytest
import scipy.constants as const

import gfem
from gfem._engine import incident_expansion
from gfem._engine.incident import _physical
from gfem._engine.moments import moment_interpolant
from gfem.errors import NonDifferentiableError

pytestmark = pytest.mark.unit

ALL = ("-x", "+x", "-y", "+y", "-z", "+z")
AIR = gfem.Material()
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
F = pc.F0
#: The walled cube is a waveguide along z, PEC at x = 0 and 1 um, PMC at y = 0
#: and 1 um: off the cutoffs of its modes at this frequency.
F_WALL = 0.85 * F
ADAPTIVE_OPTIONS = gfem.SolverOptions(
    order=1, linear_solver="direct", tolerance=1e-8, adaptive_tolerance=1e-5
)
#: Nine frequencies over a 5 % band: 2^3 + 1, one level of nested nodes.
GRID = tuple(np.linspace(fs.F0 / 2, 1.05 * fs.F0 / 2, 9))


def _scatterer(c):
    if ((c > 0.25) & (c < 0.75)).all():
        return "scat"
    return "air" if ((c > 0) & (c < 1)).all() else "pml"


def _slab(c):
    if c[0] > 0.75 and ((c > 0) & (c < 1)).all():
        return "slab"
    return "air" if ((c > 0) & (c < 1)).all() else "pml"


def _feed(c):
    on = abs(c[0] - 0.75) < 1e-9 and 0.25 < c[1] < 0.75 and 0.25 < c[2] < 0.75
    return "feed" if on else ""


def _walls(c):
    if abs(c[0]) < 1e-9 and 0.25 < c[1] < 0.75 and 0.25 < c[2] < 0.75:
        return "xfeed"
    if abs(c[0]) < 1e-9 or abs(c[0] - 1) < 1e-9:
        return "xwall"
    if abs(c[1]) < 1e-9 or abs(c[1] - 1) < 1e-9:
        return "ywall"
    return ""


@pytest.fixture(scope="module")
def meshes(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tabulated")
    return {
        "closed": gfem.Mesh.from_gmsh(pc.box(tmp / "c.msh", (), cells=4, volume=_slab)),
        "walls": gfem.Mesh.from_gmsh(
            pc.box(tmp / "w.msh", ("-z", "+z"), cells=4, surface=_walls)
        ),
        "fed": gfem.Mesh.from_gmsh(
            pc.box(tmp / "f.msh", ALL, cells=4, volume=_scatterer, surface=_feed)
        ),
        "scatterer": gfem.Mesh.from_gmsh(
            pc.box(tmp / "s.msh", ALL, cells=4, volume=_scatterer)
        ),
    }


def _model(mesh, scat=None, *, region="scat", **kw):
    materials = {"air": AIR, "pml": AIR}
    if scat is not None:
        materials[region] = scat
    return gfem.Model(
        mesh, materials=materials, pml=gfem.PML("pml"), background=AIR, **kw
    )


def _fed_model(mesh):
    port = gfem.LumpedPort("p1", "feed", "+z", resistance=50.0)
    return _model(mesh, gfem.Material(eps_r=4.0), ports=[port])


def _walled(mesh, **kw):
    return _model(mesh, **kw)


def _same_wave(points, frequency):
    """A TM plane wave of polar angle 0.4 and azimuth 0.3 as a function."""
    k = 2 * np.pi * frequency / const.c
    k_hat = np.array(
        [np.sin(0.4) * np.cos(0.3), np.sin(0.4) * np.sin(0.3), np.cos(0.4)]
    )
    e = np.array([np.cos(0.4) * np.cos(0.3), np.cos(0.4) * np.sin(0.3), -np.sin(0.4)])
    return np.exp(-1j * k * points @ k_hat)[:, None] * e


def _coefficients(field):
    return np.asarray(field.coefficients)


def _lossy_box(path):
    """A lossy cube with a 50 ohm lumped port on its feed (first-order checks)."""
    mesh = gfem.Mesh.from_gmsh(fs.scatterer_box(path))
    lossy = gfem.Material(eps_r=fs.SCATTERER_EPS, tan_delta=0.05)
    return gfem.Model(
        mesh,
        materials={"air": AIR, "pml": AIR, "scat": lossy},
        ports=[gfem.LumpedPort("p1", "feed", "+z", resistance=50.0)],
        pml=gfem.PML("pml"),
        background=AIR,
    )


#: See the module docstring.
SOLVE_GATE = 1e-12
RECIPROCAL_GATE = 2e-12
EPS4 = gfem.Material(eps_r=4.0)


def _normal_tm(points, frequency):
    """``NORMAL_TM`` as a function: along +z, E along x."""
    k = 2 * np.pi * frequency / const.c
    e = np.exp(-1j * k * points[:, 2])
    return np.stack([e, 0 * e, 0 * e], axis=1)


def _parametric(points, frequency, parameters):
    return parameters["amplitude"] * jnp.asarray(_same_wave(points, frequency))


def _pair(model, function, frequency, *, order=2, sweep="uniform"):
    """The function and its table, named "f" and "t"."""
    field = gfem.IncidentField("f", function)
    table = gfem.IncidentField("t", function).tabulate(
        model, frequency, order=order, sweep=sweep
    )
    return field, table


def _same_solve(result, *, frequencies, ports=()):
    """Assert the "f" and "t" columns of one solve are the same solve."""
    for f in frequencies:
        # both against the total field: the scattered field of a problem the
        # incident field solves (walls) is round-off, which no relative gate
        # on itself can hold
        total = np.linalg.norm(_coefficients(result.e_field(f, "f")))
        for part in ("total", "scattered"):
            a = _coefficients(result.e_field(f, "f", part=part))
            b = _coefficients(result.e_field(f, "t", part=part))
            assert np.linalg.norm(b - a) <= SOLVE_GATE * total, (f, part)
        # the same operations on the same numbers
        a = _coefficients(result.e_field(f, "f", part="incident"))
        b = _coefficients(result.e_field(f, "t", part="incident"))
        assert np.array_equal(a, b), f
    for port in ports:
        a = np.asarray(result.port_wave(port, "f"))
        b = np.asarray(result.port_wave(port, "t"))
        assert np.abs(b - a).max() <= SOLVE_GATE * np.abs(a).max()
        assert np.abs(a).max() > 0


# --- the load ----------------------------------------------------------------------


def test_the_table_gives_the_load_the_values_the_function_gave(meshes):
    model = _model(meshes["scatterer"], EPS4)
    field, table = _pair(model, _same_wave, F)
    interpolant = moment_interpolant(model, 2, elements=_physical(model))
    background = model.background
    from gfem import _incident

    for f in table.frequencies:
        want = _incident.values(field, background, interpolant.points, f)
        got = _incident.values(table, background, interpolant.points, f)
        assert np.array_equal(got, want)
        # the interpolation of the same numbers is the same numbers
        assert np.array_equal(interpolant(got), interpolant(want))


def test_a_table_holds_every_physical_moment_point_once(meshes):
    model = _model(meshes["scatterer"], EPS4)
    _, table = _pair(model, _same_wave, F)
    interpolant = moment_interpolant(model, 2, elements=_physical(model))
    assert len(np.unique(table.points, axis=0)) == len(table.points)
    assert len(table.missing(interpolant.points)) == 0
    assert table.values.shape == (1, len(table.points), 3)
    assert table.order == 2
    assert table.frequencies == (F,)


# --- a solve with it ---------------------------------------------------------------


def _solve(model, sources, frequency=F, **kw):
    problem = gfem.Driven(frequency, sources=sources, keep_fields=True, **kw)
    return gfem.solve(model, problem, options=OPTIONS)


def test_a_table_and_its_function_solve_alike(meshes):
    model = _model(meshes["scatterer"], EPS4)
    field, table = _pair(model, _same_wave, F)
    _same_solve(_solve(model, (field, table)), frequencies=[F])


def test_a_table_and_its_function_solve_alike_on_a_fed_model(meshes):
    model = _fed_model(meshes["fed"])
    field, table = _pair(model, _same_wave, F)
    result = _solve(model, (field, table), excite="p1")
    _same_solve(result, frequencies=[F], ports=["p1"])


def test_a_table_solves_on_walls_with_the_magnetic_checks(meshes):
    model = _walled(meshes["walls"], boundaries=[gfem.PEC("xwall"), gfem.PEC("xfeed")])
    field, table = _pair(model, _normal_tm, F_WALL)
    # PEC where E is normal, PMC (by default) where H is normal: both checks ran
    assert len(table.h_points) > 0
    assert table.h_values.shape == (1, len(table.h_points), 3)
    _same_solve(_solve(model, (field, table), F_WALL), frequencies=[F_WALL])


def test_a_table_solves_by_reciprocity_as_its_function_does(meshes):
    model = _fed_model(meshes["fed"])
    field, table = _pair(model, _same_wave, F)
    waves = []
    for source in (field, table):
        problem = gfem.Driven(F, excite=(), sources=source, source_fields=False)
        waves.append(np.asarray(gfem.solve(model, problem, options=OPTIONS).port_waves))
    a, b = waves
    assert np.abs(b - a).max() <= RECIPROCAL_GATE * np.abs(a).max()
    assert np.abs(a).max() > 0


def test_a_parametric_field_is_sampled_at_its_parameters(meshes):
    model = _model(meshes["scatterer"], EPS4)
    field = gfem.IncidentField("f", _parametric, {"amplitude": 2.0})
    table = gfem.IncidentField("t", _parametric, {"amplitude": 2.0}).tabulate(model, F)
    _same_solve(_solve(model, (field, table)), frequencies=[F])
    # the table is the field at 2.0: its values are twice those of the unit one
    unit = gfem.IncidentField("u", _same_wave).tabulate(model, F)
    assert np.array_equal(table.points, unit.points)
    assert (
        np.abs(table.values - 2 * unit.values).max()
        <= 4e-16 * np.abs(table.values).max()
    )


# --- the adaptive sweep ------------------------------------------------------------


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    return _lossy_box(tmp_path_factory.mktemp("tbox") / "b.msh")


@pytest.fixture
def expansions(monkeypatch):
    built = []
    expand = incident_expansion.expand

    def spy(f, omegas, tail):
        built.append(expand(f, omegas, tail))
        return built[-1]

    monkeypatch.setattr(incident_expansion, "expand", spy)
    return built


def test_an_adaptive_table_gives_the_expansion_the_function_s_vectors(box, expansions):
    field, table = _pair(box, _same_wave, GRID, order=1, sweep="adaptive")
    # the grid plus the nested nodes of the deepest level a 9-point grid allows
    # (2^3 + 1 = 9): two of them are the grid's ends
    assert 9 < len(table.frequencies) <= 18
    problem = gfem.Driven(
        GRID, excite=("p1",), sources=(field, table), keep_fields=True, sweep="adaptive"
    )
    result = gfem.solve(box, problem, options=ADAPTIVE_OPTIONS)
    (series,) = expansions
    # (terms, ndof, sources): the function's terms are the table's, bit for bit
    assert series.coefficients.shape[2] == 2
    assert np.array_equal(series.coefficients[:, :, 0], series.coefficients[:, :, 1])
    _same_solve(result, frequencies=GRID, ports=["p1"])


def test_a_uniform_table_on_an_adaptive_sweep_is_refused_before_solving(box):
    _, table = _pair(box, _same_wave, GRID, order=1)
    problem = gfem.Driven(GRID, excite=("p1",), sources=table, sweep="adaptive")
    with pytest.raises(ValueError, match=r"holds no values at .*sweep='adaptive'"):
        gfem.solve(box, problem, options=ADAPTIVE_OPTIONS)


# --- a file and a cache ------------------------------------------------------------


def test_a_job_with_a_table_round_trips_through_its_files(meshes, tmp_path):
    model = _fed_model(meshes["fed"])
    _, table = _pair(model, _same_wave, F)
    problem = gfem.Driven(F, excite="p1", sources=table, keep_fields=True)
    job = gfem.Job(model, problem, OPTIONS)
    before = job.run(tmp_path / "before")
    back = gfem.Job.from_json(job.to_json(tmp_path / "job.json"))
    (read,) = back.problem.sources
    assert isinstance(read, gfem.TabulatedIncidentField)
    assert (read.name, read.order, read.frequencies) == ("t", 2, table.frequencies)
    for name in ("points", "values", "h_points", "h_values"):
        assert np.array_equal(getattr(read, name), getattr(table, name)), name
    after = back.run(tmp_path / "after")
    a = np.asarray(before.port_wave("p1", "t"))
    b = np.asarray(after.port_wave("p1", "t"))
    assert np.abs(b - a).max() <= SOLVE_GATE * np.abs(a).max()
    saved = _coefficients(before.e_field(F, "t", part="incident"))
    for bundle in ("before", "after"):
        loaded = gfem.load_result(tmp_path / bundle)
        got = _coefficients(loaded.e_field(F, "t", part="incident"))
        assert np.array_equal(got, saved), bundle


def test_the_solve_cache_stores_and_hits_a_table(meshes, tmp_path):
    model = _model(meshes["scatterer"], EPS4)
    _, table = _pair(model, _same_wave, F)
    job = gfem.Job(model, gfem.Driven(F, sources=table, keep_fields=True), OPTIONS)
    status = []
    for name in ("first", "second"):
        job.run(tmp_path / name, cache=tmp_path / "cache")
        run = json.loads((tmp_path / name / "result.json").read_text())["run"]
        status.append(run["cache"]["status"])
    assert status == ["miss", "hit"]


def test_a_function_still_cannot_be_written_and_the_message_points_to_tabulate(
    meshes,
    tmp_path,
):
    model = _model(meshes["scatterer"], EPS4)
    problem = gfem.Driven(F, sources=gfem.IncidentField("f", _same_wave))
    with pytest.raises(TypeError, match=r"IncidentField\.tabulate"):
        gfem.Job(model, problem, OPTIONS).to_json(tmp_path / "job.json")


# --- what does not fit is refused before factorizing --------------------------------


@pytest.fixture
def no_factorization(monkeypatch):
    """Fail the test if a solve reaches a factorization."""
    from gfem._linalg.direct import DirectHandle

    def refuse(*_a, **_k):
        raise AssertionError("factorized")

    monkeypatch.setattr(DirectHandle, "_factor", refuse)


@pytest.mark.usefixtures("no_factorization")
def test_another_order_is_refused(meshes):
    model = _model(meshes["scatterer"], EPS4)
    _, table = _pair(model, _same_wave, F, order=1)
    with pytest.raises(ValueError, match=r"tabulated for order=1 .* order=2"):
        _solve(model, table)


@pytest.mark.usefixtures("no_factorization")
def test_moved_nodes_are_refused(meshes):
    model = _model(meshes["scatterer"], EPS4)
    _, table = _pair(model, _same_wave, F)
    # interior nodes of the scatterer shifted by a thousandth of a micron: far
    # above the lookup's 1e-8 of the table's extent (3e-14 m), far below any
    # element, so the model stays a valid one
    nodes = np.array(model.mesh.nodes)
    inside = ((nodes > 0.3e-6) & (nodes < 0.7e-6)).all(axis=1)
    nodes[inside, 0] += 1e-9
    moved = model.replace(mesh=model.mesh.with_nodes(nodes))
    with pytest.raises(ValueError, match="does not hold every point the solve reads"):
        _solve(moved, table)


@pytest.mark.usefixtures("no_factorization")
def test_a_frequency_that_was_not_tabulated_is_refused(meshes):
    model = _model(meshes["scatterer"], EPS4)
    _, table = _pair(model, _same_wave, F)
    with pytest.raises(ValueError, match=r"holds no values at .* Hz"):
        _solve(model, table, 1.01 * F)


@pytest.mark.usefixtures("no_factorization")
def test_walls_of_another_model_are_refused(meshes):
    both = _walled(meshes["walls"], boundaries=[gfem.PEC("xwall"), gfem.PEC("xfeed")])
    _, table = _pair(both, _normal_tm, F_WALL)
    # the same mesh with the x walls left PMC: the magnetic check reads H on them
    other = _walled(meshes["walls"])
    with pytest.raises(ValueError, match=r"holds no H at the point .* on this model"):
        _solve(other, table, F_WALL)


def test_the_node_gradient_is_refused(meshes):
    model = _fed_model(meshes["fed"])
    _, table = _pair(model, _same_wave, F)
    problem = gfem.Driven(F, excite="p1", sources=table)

    def objective(x):
        moved = model.replace(mesh=model.mesh.with_nodes(x))
        result = gfem.solve(moved, problem, options=OPTIONS)
        return jnp.sum(jnp.abs(result.port_waves) ** 2)

    with pytest.raises(NonDifferentiableError, match="holds the field's values"):
        jax.grad(objective)(jnp.asarray(model.mesh.nodes))


def test_a_traced_frequency_is_refused(meshes):
    model = _fed_model(meshes["fed"])
    _, table = _pair(model, _same_wave, F)

    def objective(f):
        problem = gfem.Driven(f, excite="p1", sources=table)
        result = gfem.solve(model, problem, options=OPTIONS)
        return jnp.sum(jnp.abs(result.port_waves) ** 2)

    with pytest.raises(NonDifferentiableError, match="frequency"):
        jax.grad(objective)(F)


def test_tabulating_under_a_trace_is_refused(meshes):
    model = _model(meshes["scatterer"], EPS4)

    def by_parameters(amplitude):
        field = gfem.IncidentField("f", _parametric, {"amplitude": amplitude})
        return jnp.sum(jnp.abs(field.tabulate(model, F).values))

    def by_nodes(x):
        moved = model.replace(mesh=model.mesh.with_nodes(x))
        return jnp.sum(
            jnp.abs(gfem.IncidentField("f", _same_wave).tabulate(moved, F).values)
        )

    def by_frequency(f):
        return jnp.sum(
            jnp.abs(gfem.IncidentField("f", _same_wave).tabulate(model, f).values)
        )

    for objective, value in (
        (by_parameters, 1.0),
        (by_nodes, jnp.asarray(model.mesh.nodes)),
        (by_frequency, F),
    ):
        with pytest.raises(NonDifferentiableError, match="concrete values"):
            jax.grad(objective)(value)


def test_tabulating_refuses_what_the_solve_would(meshes):
    # a closed cube takes dipoles only
    model = gfem.Model(
        meshes["closed"], materials={"air": AIR, "slab": EPS4}, background=AIR
    )
    with pytest.raises(ValueError, match="needs a radiating truncation"):
        gfem.IncidentField("f", _same_wave).tabulate(model, F)
    with pytest.raises(ValueError, match="order"):
        gfem.IncidentField("f", _same_wave).tabulate(
            _model(meshes["scatterer"], EPS4), F, order=0
        )
    with pytest.raises(ValueError, match="sweep"):
        gfem.IncidentField("f", _same_wave).tabulate(
            _model(meshes["scatterer"], EPS4), F, sweep="x"
        )
    with pytest.raises(TypeError, match=r"gfem\.Model"):
        gfem.IncidentField("f", _same_wave).tabulate("model", F)


def test_a_table_checks_its_arrays():
    kw = {
        "name": "t",
        "order": 2,
        "frequencies": (1e14,),
        "points": np.zeros((2, 3)),
        "values": np.zeros((1, 2, 3), complex),
        "h_points": np.zeros((0, 3)),
        "h_values": np.zeros((1, 0, 3), complex),
    }
    assert gfem.TabulatedIncidentField(**kw).missing(np.zeros((1, 3))).shape == (0, 3)
    for bad, error in (
        ({"values": np.zeros((2, 2, 3), complex)}, ValueError),
        ({"points": np.zeros((2, 2))}, ValueError),
        ({"values": np.full((1, 2, 3), np.nan, complex)}, ValueError),
        ({"frequencies": (1e14, 1e14)}, ValueError),
        ({"order": 0}, ValueError),
        ({"name": ""}, TypeError),
    ):
        with pytest.raises(error):
            gfem.TabulatedIncidentField(**{**kw, **bad})


@pytest.mark.parametrize("bad", [0.0, -F, np.nan, (F, F), ()])
def test_tabulating_refuses_frequencies_that_are_not_a_distinct_positive_set(
    meshes, bad
):
    model = _model(meshes["scatterer"], EPS4)
    with pytest.raises(ValueError, match="frequency must be"):
        gfem.IncidentField("f", _same_wave).tabulate(model, bad)


@pytest.mark.parametrize("n_grid", [3, 5, 8, 9, 17, 21])
@pytest.mark.parametrize("converges", [True, False])
def test_the_nodes_cover_every_call_of_the_expansion(n_grid, converges):
    from gfem._sweep.chebyshev import expand, nodes

    omegas = 2 * np.pi * np.linspace(1e14, 1.2e14, n_grid)
    called = []

    def function(omega):
        called.append(omega)
        x = (omega - omegas.min()) / np.ptp(omegas)
        # a polynomial converges within the nodes; a comb of tones never does
        if converges:
            return np.array([[1.0 + x + x**2]], complex)
        return np.array([[np.cos(1e3 * x) + 1j * np.sin(7e2 * x**2)]])

    expand(function, omegas, 1e-9)
    known = np.concatenate([nodes(omegas), omegas])
    # exact: `expand` calls with the very floats `nodes` computes
    assert all(w in known for w in called)
    assert len(nodes(omegas)) <= n_grid


def test_a_table_of_a_lambda_goes_to_frequency_workers(meshes):
    model = _fed_model(meshes["fed"])
    frequencies = (F, 1.1 * F)
    # a lambda does not pickle: tabulated, its values do
    function = gfem.IncidentField("f", _same_wave)
    table = gfem.IncidentField(
        "t", lambda points, f: 1.0 * _same_wave(points, f)
    ).tabulate(model, frequencies)
    waves = []
    for source, workers in ((function, 1), (table, 2)):
        problem = gfem.Driven(frequencies, excite="p1", sources=source)
        options = gfem.SolverOptions(
            order=2, linear_solver="direct", frequency_workers=workers
        )
        waves.append(np.asarray(gfem.solve(model, problem, options=options).port_waves))
    a, b = waves
    # separate solves on separate factorizations of the same matrix: the
    # backward error of the direct solve, below 3.1e-13 relative to the
    # largest term (see the reciprocal gate in test_incident_solve.py), twice
    assert np.abs(b - a).max() <= RECIPROCAL_GATE * np.abs(a).max()
    assert np.abs(a).max() > 0
