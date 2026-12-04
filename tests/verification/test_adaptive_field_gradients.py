"""Gradients of measurements read from an adaptive sweep's kept fields.

A kept field of an adaptive sweep is differentiated by a full-size adjoint at
its own frequency (the cotangent carrier), so the gradient of a measurement of
the field equals the uniform sweep's at a sample frequency, where the reduced
solution is the full one, and follows the sweep's field error between them.
A frozen-basis gradient (the Galerkin adjoint on the basis) misses a point
read next to the design by orders of magnitude more than the bounds below.

The cell is a parallel-plate line along x with a lossy core (3 mm long) and
wave ports at both ends, swept over 18-22 GHz with the samples frozen at the
ends and the field kept at 18 GHz (a sample) and 20 GHz (between).
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pml_cases
import pytest
import scipy.constants
import structured_meshes as sm
from finite_differences import assert_gradient_matches, unit_directions

import gfem

GRID = (18e9, 20e9, 22e9)
SAMPLES = (18e9, 22e9)
# the iterative or direct solve error of one solve and of one adjoint solve
TOLERANCE = 1e-8
OPTIONS = gfem.SolverOptions(tolerance=TOLERANCE)
# At a sample the reduced solution is the full one, so the gradient is the full
# solve's and its error is that of one solve and one adjoint solve:
# C (eps_u + eps_lambda) with eps_u, eps_lambda <= TOLERANCE, and C the
# objective's conditioning (the largest entry of the gradient against the
# norms of u and of the adjoint, a quadratic form's cancellation). C = 10
# covers it: the same cancellation makes the gradient error 0.5 to 1.4 times
# the field's between samples (measured, see below). A further factor 5 covers
# the threaded direct solver's noise, so 10 * 5 * TOLERANCE would be 5e-7;
# the bound is the round 1e-6 = 1e2 TOLERANCE. A frozen basis misses this
# objective by more than 5e-3.
AT_SAMPLE = 1e2 * TOLERANCE
# a point next to the design, in the lead (design: core) or the core (design:
# the lead's material), one element away
POINT = {"core": (0.8e-3, 0.5e-3, 0.5e-3), "dielectric": (1.5e-3, 0.5e-3, 0.5e-3)}


def _ramp(mesh, region):
    # values vary per element, so the objectives depend on each of them
    n = len(mesh.elements(region))
    return np.linspace(2.0, 3.0, n) if region == "dielectric" else np.linspace(1, 2, n)


@pytest.fixture(scope="module")
def wave_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("wave") / "line.msh"
    # cells 0.5 mm along x: the leads are 2 cells each, the core 2
    sm.write_msh22(path, sm.strip_line(3.0, 2.0, 1.0, (6, 1, 1), core=(1.0, 2.0)))
    mesh = gfem.Mesh.from_gmsh(path, length_unit="mm")
    return gfem.Model(
        mesh,
        materials={
            "dielectric": gfem.MaterialField(
                eps_r=_ramp(mesh, "dielectric"), conductivity=0.05
            ),
            "core": gfem.MaterialField(
                eps_r=_ramp(mesh, "core"),
                conductivity=np.full(len(_ramp(mesh, "core")), 0.1),
            ),
        },
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


@pytest.fixture(scope="module")
def dipole_model(wave_model):
    """The line with a constant lossless lead, where a dipole may sit."""
    return wave_model.with_material("dielectric", gfem.Material(eps_r=2.5))


def _problem(sweep):
    if sweep == "uniform":
        return gfem.Driven(frequency=GRID, keep_fields=GRID[:2])
    return gfem.Driven(
        frequency=GRID, sweep="adaptive", samples=SAMPLES, keep_fields=GRID[:2]
    )


def _design(model, region, e):
    return model.with_material(
        region, dataclasses.replace(model.materials[region], eps_r=e)
    )


def _objective(model, region, kind, frequency, sweep):
    problem = _problem(sweep)

    def objective(e):
        m = _design(model, region, e)
        field = gfem.solve(m, problem, options=OPTIONS).e_field(frequency, "p1")
        if kind == "point":
            return jnp.sum(jnp.abs(field.at(np.asarray(POINT[region]))) ** 2)
        # the power leaving the first lead through x = 0.5 mm: reads the layer
        # of elements beside it, not the design's
        return gfem.power_flow(field, lambda c: c[:, 0] < 0.5e-3, model=m)

    return objective


def _relative(a, b):
    return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))


def _field_error(model, region, frequency):
    """Relative error of the adaptive field against the uniform one."""
    eps = jnp.asarray(model.materials[region].eps_r)
    m = _design(model, region, eps)
    ad = gfem.solve(m, _problem("adaptive"), options=OPTIONS).e_field(frequency, "p1")
    un = gfem.solve(m, _problem("uniform"), options=OPTIONS).e_field(frequency, "p1")
    return _relative(ad.coefficients, un.coefficients)


# (region of the design, measurement): the lead's material is at both wave ports'
# faces, so its design moves the ports' modes too (the port pass), where the
# core's moves none; a power flow beside the lead's design is refused outright
CASES = [("core", "point"), ("core", "power_flow"), ("dielectric", "point")]


@pytest.mark.parametrize(("region", "kind"), CASES)
def test_the_gradient_at_a_sample_is_the_uniform_sweeps(wave_model, region, kind):
    eps = jnp.asarray(wave_model.materials[region].eps_r)
    adaptive = jax.grad(_objective(wave_model, region, kind, GRID[0], "adaptive"))(eps)
    uniform = jax.grad(_objective(wave_model, region, kind, GRID[0], "uniform"))(eps)
    assert float(jnp.linalg.norm(uniform)) > 0
    assert _relative(adaptive, uniform) <= AT_SAMPLE


@pytest.mark.parametrize(("region", "kind"), CASES)
def test_the_gradient_between_samples_follows_the_field_error(wave_model, region, kind):
    eps = jnp.asarray(wave_model.materials[region].eps_r)
    adaptive = jax.grad(_objective(wave_model, region, kind, GRID[1], "adaptive"))(eps)
    uniform = jax.grad(_objective(wave_model, region, kind, GRID[1], "uniform"))(eps)
    error = _field_error(wave_model, region, GRID[1])
    assert 0 < error < 1e-1
    # The gradient is bilinear in the solution and its adjoint, and the reduced
    # solution replaces the solution in both, so the error is about 2 kappa e
    # for e the field error measured above and kappa >= 1 the objective's
    # conditioning. The ratio measured on these cells is 0.5 to 1.4, so
    # kappa = 10 (bound 20 e) leaves a factor 14; the solves add the
    # same-sample bound.
    assert _relative(adaptive, uniform) <= 20 * error + AT_SAMPLE


# --- every measurement ships ------------------------------------------------------


MEASUREMENTS = {
    "dissipated_power": lambda field, m: gfem.dissipated_power(field, model=m)["core"],
    "electric_energy": lambda field, m: gfem.electric_energy(field, model=m)["core"],
}


@pytest.mark.parametrize("name", sorted(MEASUREMENTS))
def test_a_measurement_at_a_sample_has_the_uniform_sweeps_gradient(wave_model, name):
    eps = jnp.asarray(wave_model.materials["core"].eps_r)

    def grad(sweep):
        problem = _problem(sweep)

        def objective(e):
            m = _design(wave_model, "core", e)
            field = gfem.solve(m, problem, options=OPTIONS).e_field(GRID[0], "p1")
            return MEASUREMENTS[name](field, m)

        return jax.grad(objective)(eps)

    uniform = grad("uniform")
    assert float(jnp.linalg.norm(uniform)) > 0
    assert _relative(grad("adaptive"), uniform) <= AT_SAMPLE


def test_the_heating_at_a_sample_has_the_uniform_sweeps_gradient(wave_model):
    eps = jnp.asarray(wave_model.materials["core"].eps_r)

    def grad(sweep):
        problem = _problem(sweep)

        def objective(e):
            m = _design(wave_model, "core", e)
            heat = gfem.electromagnetic_heating(
                gfem.solve(m, problem, options=OPTIONS),
                model=m,
                frequency=GRID[0],
                incident_power={"p1": 1.0},
            )
            return jnp.sum(heat._density_on(m.mesh) ** 2)

        return jax.grad(objective)(eps)

    uniform = grad("uniform")
    assert float(jnp.linalg.norm(uniform)) > 0
    assert _relative(grad("adaptive"), uniform) <= AT_SAMPLE


def _cube(c):
    # one grid cell (0.25 um), below the plane the coupling reads at
    if ((c > 0.25) & (c < 0.5)).all():
        return "scat"
    return "air" if ((c > 0) & (c < 1)).all() else "pml"


@pytest.fixture(scope="module")
def scatterer(tmp_path_factory):
    """A one-cell scatterer in a layered box, lit by a plane wave."""
    path = pml_cases.box(
        tmp_path_factory.mktemp("scatterer") / "box.msh",
        ("-x", "+x", "-y", "+y", "-z", "+z"),
        thickness=0.25,
        cells=4,
        volume=_cube,
    )
    mesh = gfem.Mesh.from_gmsh(path)
    n = len(mesh.elements("scat"))
    return gfem.Model(
        mesh,
        materials={
            "air": gfem.Material(),
            "pml": gfem.Material(),
            "scat": gfem.MaterialField(eps_r=np.linspace(2.0, 3.0, n)),
        },
        # pinned, so the layer's stretch holds while the frequency moves
        pml=gfem.PML("pml", reference_frequency=pml_cases.F0),
        background=gfem.Material(),
    )


def _scatterer_problem(sweep):
    f = (0.95 * pml_cases.F0, pml_cases.F0, 1.05 * pml_cases.F0)
    wave = gfem.PlaneWave("w", theta=0.4, phi=0.3, polarization="TM")
    if sweep == "uniform":
        return gfem.Driven(frequency=f, sources=wave, keep_fields=f[0])
    return gfem.Driven(
        frequency=f,
        sources=wave,
        sweep="adaptive",
        samples=(f[0], f[2]),
        keep_fields=f[0],
    )


def _far(result, m):
    return jnp.sum(gfem.far_field(result, "w", 0.3, 0.2, model=m).rcs)


def _down_wave(points, frequency):
    """A plane wave coming down along -z, along x, 1 V/m."""
    k = 2 * np.pi * frequency / scipy.constants.c
    e = np.zeros((len(points), 3), complex)
    e[:, 0] = np.exp(1j * k * points[:, 2])
    return e


def _coupling(result, m):
    beam = gfem.IncidentField("down", _down_wave)

    # a half-space under the wave: it crosses no lateral truncation, and its
    # surface is one element away from the design
    def below(c):
        return c[:, 2] < 0.7e-6

    c = gfem.beam_coupling(result, "w", beam, model=m, side=below)
    return jnp.sum(jnp.abs(c) ** 2)


@pytest.mark.parametrize(
    "measure", [_far, _coupling], ids=["far_field", "beam_coupling"]
)
def test_an_incident_measurement_at_a_sample_has_the_uniform_sweeps_gradient(
    scatterer, measure
):
    eps = jnp.asarray(scatterer.materials["scat"].eps_r)

    def grad(sweep):
        problem = _scatterer_problem(sweep)

        def objective(e):
            m = scatterer.with_material(
                "scat", dataclasses.replace(scatterer.materials["scat"], eps_r=e)
            )
            return measure(gfem.solve(m, problem, options=OPTIONS), m)

        return jax.grad(objective)(eps)

    uniform = grad("uniform")
    assert float(jnp.linalg.norm(uniform)) > 0
    assert _relative(grad("adaptive"), uniform) <= AT_SAMPLE


def _shelled(c):
    # the cube of the middle third, in air to the layer one third thick
    if ((c > 1 / 3) & (c < 2 / 3)).all():
        return "scat"
    return "air" if ((c > 0) & (c < 1)).all() else "pml"


@pytest.fixture(scope="module")
def shelled(tmp_path_factory):
    """A cube with a shell of air a cell thick before the layer."""
    path = pml_cases.box(
        tmp_path_factory.mktemp("shelled") / "box.msh",
        ("-x", "+x", "-y", "+y", "-z", "+z"),
        thickness=1 / 3,
        cells=6,
        volume=_shelled,
    )
    mesh = gfem.Mesh.from_gmsh(path)
    n = len(mesh.elements("scat"))
    return gfem.Model(
        mesh,
        materials={
            "air": gfem.Material(),
            "pml": gfem.Material(),
            "scat": gfem.MaterialField(eps_r=np.linspace(2.0, 3.0, n)),
        },
        pml=gfem.PML("pml", reference_frequency=pml_cases.F0),
        background=gfem.Material(),
    )


@pytest.mark.slow  # 60 s on one thread: two gradients through the layer
def test_an_optical_force_at_a_sample_has_the_uniform_sweeps_gradient(shelled):
    eps = jnp.asarray(shelled.materials["scat"].eps_r)

    def grad(sweep):
        problem = _scatterer_problem(sweep)

        def objective(e):
            m = shelled.with_material(
                "scat", dataclasses.replace(shelled.materials["scat"], eps_r=e)
            )
            result = gfem.solve(m, problem, options=OPTIONS)
            field = result.e_field(0.95 * pml_cases.F0, "w")
            # the stress of the shell of air around the cube, its three components
            return jnp.sum(gfem.optical_force(field, "scat", model=m).force)

        return jax.grad(objective)(eps)

    uniform = grad("uniform")
    assert float(jnp.linalg.norm(uniform)) > 0
    assert _relative(grad("adaptive"), uniform) <= AT_SAMPLE


@pytest.mark.slow  # 40 s on one thread: a uniform and an adaptive solve
def test_an_optical_force_between_samples_follows_the_uniform_sweeps(shelled):
    f = pml_cases.F0
    wave = gfem.PlaneWave("w", theta=0.4, phi=0.3, polarization="TM")
    grid = (0.95 * f, f, 1.05 * f)
    kept = {"keep_fields": grid[:2], "sources": wave}
    uniform = gfem.solve(shelled, gfem.Driven(grid, **kept), options=OPTIONS)
    adaptive = gfem.solve(
        shelled,
        gfem.Driven(grid, sweep="adaptive", samples=(grid[0], grid[2]), **kept),
        options=OPTIONS,
    )
    ad, un = (r.e_field(grid[1], "w") for r in (adaptive, uniform))
    e = _relative(ad.coefficients, un.coefficients)
    scattered = uniform.e_field(grid[1], "w", part="scattered").coefficients
    rho = float(jnp.linalg.norm(un.coefficients) / jnp.linalg.norm(scattered))
    got, want = (
        np.asarray(gfem.optical_force(x, "scat", model=shelled).force) for x in (ad, un)
    )
    assert 0 < e < 1e-1
    # the force is quadratic in the field and reads the scattered part against
    # the incident one: to first order twice the field's relative error times
    # rho = |u| / |u - w|; the second-order term (e rho)^2 is added
    assert np.linalg.norm(got - want) <= (
        2 * e * rho + (e * rho) ** 2
    ) * np.linalg.norm(want)


def test_the_value_and_the_gradient_at_a_sample_are_consistent(wave_model):
    # The adaptive value is differenced with the samples frozen and the basis
    # rebuilt at every evaluation. Step 1e-2 on a relative permittivity of 1-2
    # (the suite's choice: fourth-order truncation under 1e-8 relative, noise of
    # the 1e-12 direct solve times 1.5 / h under 1e-9), gate 1e-6.
    options = gfem.SolverOptions(linear_solver="direct", tolerance=1e-12)
    problem = _problem("adaptive")
    eps = jnp.asarray(wave_model.materials["core"].eps_r)

    def objective(e):
        m = _design(wave_model, "core", e)
        field = gfem.solve(m, problem, options=options).e_field(GRID[0], "p1")
        return jnp.sum(jnp.abs(field.at(np.asarray(POINT["core"]))) ** 2)

    directions = unit_directions(np.random.default_rng(0), eps.shape, 2)
    assert_gradient_matches(objective, eps, directions, step=1e-2)


# --- a periodic model: the field is P V c ----------------------------------------


def test_a_point_read_on_a_periodic_model_at_a_sample_has_the_uniform_sweeps_gradient(
    tmp_path,
):
    mesh = pc.c1_mesh(tmp_path)
    model = pc.c1(mesh)
    n = len(mesh.elements("cell"))
    eps = jnp.asarray(np.linspace(pc.C1_EPS, 1.3 * pc.C1_EPS, n))
    frequencies = (0.9 * pc.C1_FREQUENCY, pc.C1_FREQUENCY, 1.1 * pc.C1_FREQUENCY)
    # a point beside the seam x = 0, where the periodic expansion matters
    point = np.array([0.1 * pc.C1_A, 0.5 * pc.C1_W, 0.5 * pc.C1_H]) * 1e-3

    def grad(sweep):
        if sweep == "uniform":
            problem = gfem.Driven(frequency=frequencies, keep_fields=frequencies[0])
        else:
            problem = gfem.Driven(
                frequency=frequencies,
                sweep="adaptive",
                samples=(frequencies[0], frequencies[2]),
                keep_fields=frequencies[0],
            )

        def objective(e):
            m = model.with_material(
                "cell", gfem.MaterialField(eps_r=e, tan_delta=pc.C1_TAN_DELTA)
            )
            result = gfem.solve(m, problem, options=OPTIONS)
            return jnp.sum(jnp.abs(result.e_field(frequencies[0], "p1").at(point)) ** 2)

        return jax.grad(objective)(eps)

    uniform = grad("uniform")
    assert float(jnp.linalg.norm(uniform)) > 0
    assert _relative(grad("adaptive"), uniform) <= AT_SAMPLE


# --- a point dipole: its column of the field, and the nodes -----------------------


def _dipole_problem(sweep):
    dipole = gfem.ElectricDipole(
        "d", position=(0.7e-3, 0.5e-3, 0.5e-3), moment=(0, 0, 1e-12)
    )
    if sweep == "uniform":
        return gfem.Driven(frequency=GRID, sources=dipole, keep_fields=GRID[0])
    return gfem.Driven(
        frequency=GRID,
        sources=dipole,
        sweep="adaptive",
        samples=SAMPLES,
        keep_fields=GRID[0],
    )


def test_a_dipole_columns_field_at_a_sample_has_the_uniform_sweeps_gradient(
    dipole_model,
):
    eps = jnp.asarray(dipole_model.materials["core"].eps_r)

    def grad(sweep):
        problem = _dipole_problem(sweep)

        def objective(e):
            m = _design(dipole_model, "core", e)
            result = gfem.solve(m, problem, options=OPTIONS)
            return jnp.sum(
                jnp.abs(result.e_field(GRID[0], "d").at(np.asarray(POINT["core"]))) ** 2
            )

        return jax.grad(objective)(eps)

    uniform = grad("uniform")
    assert float(jnp.linalg.norm(uniform)) > 0
    assert _relative(grad("adaptive"), uniform) <= AT_SAMPLE


def test_a_dipole_columns_energy_at_a_sample_has_the_uniform_sweeps_node_gradient(
    dipole_model,
):
    # the dipole's load moves with the nodes: the node term of the carrier pair
    x = jnp.asarray(dipole_model.mesh.nodes)

    def grad(sweep):
        problem = _dipole_problem(sweep)

        def objective(scale):
            m = dipole_model.replace(mesh=dipole_model.mesh.with_nodes(scale * x))
            result = gfem.solve(m, problem, options=OPTIONS)
            return gfem.electric_energy(result.e_field(GRID[0], "d"), model=m)["core"]

        return jax.grad(objective)(1.0)

    uniform = grad("uniform")
    assert abs(float(uniform)) > 0
    assert abs(float(grad("adaptive")) - float(uniform)) <= AT_SAMPLE * abs(
        float(uniform)
    )
