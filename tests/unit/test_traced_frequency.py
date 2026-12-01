"""A traced frequency solves a uniform driven sweep under `jax.jit` and `jax.vmap`.

Every frequency-valued structure of the solve (the swept port modes, the
layer's stretch, the systems) is built on the host from the concrete
frequency, so a traced frequency gives the eager solve's S. Its gradient is
verified with lumped ports, wave ports and point dipoles
(tests/verification); under MPI ranks, and for port waves read by
reciprocity it raises naming the input. The configurations whose structure
the frequency shapes before the host refuse a traced frequency at
construction.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import multipole_cases as mc
import numpy as np
import periodic_cases as pc
import pml_cases
import pytest
import scipy.constants
from gradient_cases import LUMPED, lumped_line, sheet_mesh, wave_line, wave_mesh

import gfem
from gfem._engine.driven import DrivenRule
from gfem._engine.sensitivity import FREQUENCY_KIND

DATA_2D = Path(__file__).parents[2] / "docs" / "tutorials" / "data"
#: One thread and a direct solve: the jit and eager forwards then run the same
#: host operations on the same concrete frequencies.
OPTIONS = gfem.SolverOptions(linear_solver="direct", threads=1)
#: The S of two separate solves of one grid differ by the round-off of the
#: factorization. Measured as the largest |S| difference (|S| <= 1) of one
#: grid solved twice with each of 1, 2, 4 and 8 threads (MN5): 6.1e-15 on
#: the wave line, 0 on the lumped and layered ones. Ten times that is
#: 6.1e-14, so the gate is the 1e-13 floor.
VMAP_ATOL = 1e-13


def _pml_line(directory: Path, pml: gfem.PML) -> gfem.Model:
    """The TEM line of `pml_cases` closed by ``pml``, h = 1/6 um."""
    mesh = gfem.Mesh.from_gmsh(pml_cases.tem_line(directory / "line.msh", cells=6))
    return gfem.Model(
        mesh,
        materials={"air": gfem.Material(), "pml": gfem.Material()},
        boundaries=[gfem.PEC("pec")],
        ports=[gfem.WavePort("p1", "port")],
        pml=pml,
    )


@pytest.fixture(scope="module")
def lines(tmp_path_factory):
    """name -> (model, two frequency grids): lumped, wave and layered lines."""
    d = tmp_path_factory.mktemp("lines")
    pinned = gfem.PML("pml", reference_frequency=pml_cases.F0)
    f0 = pml_cases.F0
    return {
        "lumped": (lumped_line(sheet_mesh(d), LUMPED), ((5e9, 6e9), (5.5e9, 6.5e9))),
        "wave": (wave_line(wave_mesh(d), "lossy"), ((11e9, 12e9), (11.5e9, 12.5e9))),
        "pml": (_pml_line(d, pinned), ((0.9 * f0, f0), (0.95 * f0, 1.05 * f0))),
    }


@pytest.fixture(scope="module")
def lumped(lines):
    return lines["lumped"][0]


def _s(model, **kwargs):
    def s(frequency):
        problem = gfem.Driven(frequency, **kwargs)
        return gfem.solve(model, problem, options=OPTIONS).s.values

    return s


@pytest.mark.parametrize("name", ["lumped", "wave", "pml"])
def test_a_jitted_solve_gives_the_eager_s(lines, name):
    model, (grid, _) = lines[name]
    s = _s(model)
    eager = np.asarray(s(grid))
    traced = np.asarray(jax.jit(s)(jnp.asarray(grid)))
    # two solves of one grid: equal to their round-off (VMAP_ATOL, |S| <= 1)
    np.testing.assert_allclose(traced, eager, rtol=0, atol=VMAP_ATOL)


@pytest.mark.parametrize("name", ["lumped", "wave", "pml"])
def test_a_vmapped_solve_gives_two_eager_solves(lines, name):
    model, grids = lines[name]
    s = _s(model)
    batched = np.asarray(jax.vmap(s)(jnp.asarray(grids)))
    for row, grid in zip(batched, grids, strict=True):
        np.testing.assert_allclose(row, np.asarray(s(grid)), rtol=0, atol=VMAP_ATOL)


def test_the_kept_fields_and_the_frequency_follow_the_traced_grid(lumped):
    grid = (5e9, 6e9)

    def solved(frequency):
        problem = gfem.Driven(frequency, keep_fields=True)
        result = gfem.solve(lumped, problem, options=OPTIONS)
        return result.s.frequency, result.e_fields[-1].coefficients

    eager = gfem.solve(lumped, gfem.Driven(grid, keep_fields=True), options=OPTIONS)
    frequency, field = jax.jit(solved)(jnp.asarray(grid))
    # the frequency is the input carried through, not computed: the same bits
    np.testing.assert_array_equal(frequency, grid)
    # the field of two solves: their round-off, VMAP_ATOL relative to its largest
    # coefficient (the gate is measured on S, whose largest entry is about 1)
    reference = np.asarray(eager.e_fields[-1].coefficients)
    atol = VMAP_ATOL * np.abs(reference).max()
    np.testing.assert_allclose(field, reference, rtol=0, atol=atol)


def test_a_concrete_solve_keeps_a_tuple_frequency(lumped):
    result = gfem.solve(lumped, gfem.Driven((5e9, 6e9)), options=OPTIONS)
    assert result.s.frequency == (5e9, 6e9)
    assert isinstance(result.s.frequency, tuple)
    assert gfem.Driven(5e9).frequency == (5e9,)


def test_the_frequency_gradient_beside_a_wave_port_is_finite(lines):
    # the wave ports' modes follow the frequency through the port pass
    model, (grid, _) = lines["wave"]

    def objective(f):
        return jnp.sum(jnp.real(_s(model)(f)))

    gradient = jax.grad(objective)(jnp.asarray(grid))
    assert np.isfinite(gradient).all()
    assert np.abs(gradient).max() > 0


def test_the_frequency_gradient_of_a_lumped_line_is_finite(lumped):
    def objective(f):
        return jnp.sum(jnp.real(_s(lumped)(f)))

    gradient = jax.grad(objective)(jnp.asarray([5e9, 6e9]))
    assert gradient.shape == (2,)
    assert np.isfinite(gradient).all()
    assert np.abs(gradient).max() > 0


def test_port_waves_read_by_reciprocity_refuse_the_frequency(lumped):
    dipole = gfem.ElectricDipole(
        "d", position=(2.3e-3, 0.7e-3, 0.37e-3), moment=(0, 1e-12, 0)
    )
    problem = gfem.Driven(5e9, sources=[dipole], source_fields=False)
    reason = DrivenRule(lumped, problem, OPTIONS).unsupported_input(FREQUENCY_KIND)
    assert reason is not None
    assert "source_fields=False" in reason


# --- refusals of a traced frequency ---------------------------------------------


def _refused(build, match, frequency=5e9):
    with pytest.raises(gfem.NonDifferentiableError, match=match):
        jax.jit(build)(jnp.asarray(frequency))


def test_the_adaptive_sweep_refuses(lumped):
    _refused(_s(lumped, sweep="adaptive"), "adaptive sweep", (5e9, 6e9))


@pytest.fixture(scope="module")
def c1(tmp_path_factory):
    return pc.c1(pc.c1_mesh(tmp_path_factory.mktemp("c1")))


def test_a_bloch_wave_vector_refuses(c1):
    _refused(_s(c1, wave_vector=pc.C1_K), "Bloch wave_vector")


def test_jit_over_a_concrete_fixed_angle_problem_gives_the_eager_s(c1):
    # built from numbers, its frequency is static: jit keeps it concrete
    problem = gfem.Driven(
        pc.C1_FREQUENCY, wave_vector=pc.C1_K, wave_vector_frequency=pc.C1_FREQUENCY
    )

    def s(m, p):
        return gfem.solve(m, p, options=OPTIONS).s.values

    traced = np.asarray(jax.jit(s)(c1, problem))
    np.testing.assert_allclose(traced, s(c1, problem), rtol=0, atol=VMAP_ATOL)


def test_wave_vector_frequency_refuses_a_traced_frequency():
    def build(f):
        gfem.Driven(f, wave_vector=pc.C1_K, wave_vector_frequency=pc.C1_FREQUENCY)
        return f

    _refused(build, "wave_vector_frequency")


def test_a_floquet_port_refuses(tmp_path):
    model = pc.f2(pc.f2_mesh(tmp_path))
    _refused(_s(model), "FloquetPort", pc.F1_FREQUENCY)


def test_an_incident_field_refuses(lumped):
    wave = gfem.PlaneWave("w", theta=0.0, polarization="TM")
    model = lumped.replace(background=gfem.Material())
    _refused(_s(model, excite=(), sources=[wave]), "PlaneWave")


def test_a_polarization_source_refuses(lumped):
    zero = np.zeros((1, 3))
    source = gfem.PolarizationSource(
        "pol",
        frequency=5e9,
        process="second-harmonic",
        pump_frequencies=(2.5e9,),
        regions=("lower",),
        order=1,
        generated_order=1,
        elements=[0],
        mesh_elements=len(lumped.mesh.elements("lower")),
        points=zero,
        re=zero,
        im=zero,
    )

    def build(f):
        gfem.Driven(f, excite=(), sources=[source])
        return f

    _refused(build, "PolarizationSource")


def test_an_unpinned_layer_refuses(tmp_path):
    model = _pml_line(tmp_path, gfem.PML("pml"))
    _refused(_s(model), "reference_frequency", pml_cases.F0)


def test_frequency_workers_refuse(lumped):
    options = gfem.SolverOptions(linear_solver="direct", frequency_workers=2)

    def s(f):
        return gfem.solve(lumped, gfem.Driven(f), options=options).s.values

    _refused(s, "frequency_workers", (5e9, 6e9))


def test_a_2d_model_refuses():
    mesh = gfem.Mesh.from_gmsh(DATA_2D / "line2d.msh", length_unit="mm")
    model = gfem.Model(
        mesh,
        materials={"feed": gfem.Material(), "design": gfem.Material(eps_r=2.0)},
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )
    _refused(_s(model, polarization="Ez"), "2D model")


def test_keep_fields_by_value_refuses():
    def build(f):
        gfem.Driven(f, keep_fields=(5e9,))
        return f

    _refused(build, "keep_fields")


def test_a_library_material_refuses_a_traced_frequency():
    def build(f):
        gfem.materials.silicon(frequency=f)
        return f

    _refused(build, "frequency", 193e12)


def test_mpi_ranks_refuse_the_frequency_input(lumped):
    rule = DrivenRule(lumped, gfem.Driven(5e9), OPTIONS)
    assert rule.unsupported_input(FREQUENCY_KIND) is None
    rule.comm = object()  # the reason reads only whether ranks share the solve
    reason = rule.unsupported_input(FREQUENCY_KIND)
    assert reason is not None
    assert "MPI ranks" in reason


# --- a problem built from numbers keeps a concrete frequency under jit ------------


def _concrete(name, tmp_path, lumped):
    """``(model, problem, read)`` of a configuration that refuses a traced frequency."""
    if name == "unpinned layer":
        model = _pml_line(tmp_path, gfem.PML(("pml",)))
        return model, gfem.Driven(pml_cases.F0), lambda r: r.s.values
    if name == "incident field":
        # air around a dielectric cube, in a layer with no reference frequency
        model = mc.portless_scatterer_model(mc.cube(tmp_path / "c.msh", centred=True))
        wave = gfem.PlaneWave("w", theta=0.4, phi=0.3, polarization="TE")
        problem = gfem.Driven(
            scipy.constants.c / 1e-6, sources=[wave], keep_fields=True
        )
        return model, problem, lambda r: r.e_fields[0].coefficients
    # a transformation needs the adaptive samples frozen, whatever the frequency
    grid = (5e9, 6e9)
    first = gfem.solve(lumped, gfem.Driven(grid, sweep="adaptive"), options=OPTIONS)
    assert first.sweep is not None
    samples = first.sweep.sampled_frequencies
    problem = gfem.Driven(grid, sweep="adaptive", samples=samples)
    return lumped, problem, lambda r: r.s.values


@pytest.mark.parametrize("name", ["unpinned layer", "incident field", "adaptive"])
def test_jit_over_a_concrete_model_and_problem_runs_as_eagerly(tmp_path, lumped, name):
    """``jax.jit(f)(model, problem)``: the frequency built from numbers stays static.

    These configurations refuse a frequency traced at construction; a problem
    passed in as an argument is not one. The gate is VMAP_ATOL relative to the
    largest entry (two solves, as in the vmapped solve test).
    """
    model, problem, read = _concrete(name, tmp_path, lumped)

    def f(m, p):
        return read(gfem.solve(m, p, options=OPTIONS))

    eager = np.asarray(f(model, problem))
    traced = np.asarray(jax.jit(f)(model, problem))
    atol = VMAP_ATOL * max(np.abs(eager).max(), 1.0)
    np.testing.assert_allclose(traced, eager, rtol=0, atol=atol)


# --- readers under a traced frequency --------------------------------------------

GRID = (5e9, 6e9)


def _kept(model, grid):
    """The result of the lumped line with its fields kept, over ``grid``."""
    problem = gfem.Driven(grid, keep_fields=True)
    return gfem.solve(model, problem, options=OPTIONS)


def _refused_reader(model, read):
    """``read(result, model)`` on a result solved inside jit over the frequency."""

    def run(frequency):
        return read(_kept(model, frequency), model)

    # the message names the reader and gives the remedy (close over, or rows)
    with pytest.raises(gfem.NonDifferentiableError) as caught:
        jax.jit(run)(jnp.asarray(GRID))
    return str(caught.value)


def _beam():
    return gfem.GaussianBeam(
        "fiber",
        waist=1e-3,
        focus=(0.0, 0.0, 1e-3),
        theta=3.0,
        phi=0.0,
        polarization="TM",
    )


READERS = {
    "DrivenResult.e_field": lambda r, _m: r.e_field(5e9, "p1"),
    "DrivenResult.h_field": lambda r, _m: r.h_field(5e9, "p1"),
    "far_field": lambda r, m: gfem.far_field(r, "p1", 0.5, 0.5, model=m),
    "beam_coupling": lambda r, m: gfem.beam_coupling(r, "p1", _beam(), model=m),
    "cross_sections": lambda r, m: gfem.cross_sections(r, "p1", model=m),
    "multipoles": lambda r, m: gfem.multipoles(r, "p1", model=m),
    "current_moments": lambda r, m: gfem.current_moments(r, "p1", model=m),
    "electromagnetic_heating": lambda r, m: gfem.electromagnetic_heating(
        r, model=m, frequency=5e9, incident_power=1.0
    ),
    "purcell_factor": lambda r, m: gfem.purcell_factor(r, "p1", model=m),
    "Pump": lambda r, _m: gfem.Pump(r, 5e9),
    "NetworkParameters.to_skrf": lambda r, _m: r.s.to_skrf(),
}


@pytest.mark.parametrize("reader", READERS)
def test_a_reader_that_needs_the_frequency_values_refuses_by_name(lumped, reader):
    message = _refused_reader(lumped, READERS[reader])
    assert reader in message
    assert "Close over the frequency" in message
    assert "index the kept fields by row" in message


def test_the_frequency_lookup_refuses_before_any_other_check(lumped):
    # a frequency that is not kept, and a port that was not excited: still the
    # refusal of the traced frequency, not a lookup error
    message = _refused_reader(lumped, lambda r, _m: r.e_field(1.0, "nope"))
    assert "DrivenResult.e_field" in message


def test_a_cascade_of_a_traced_frequency_refuses(lumped):
    message = _refused_reader(lumped, lambda r, _m: gfem.cascade([r], {}))
    assert "cascade" in message


def test_a_concrete_frequency_still_looks_a_field_up(lumped):
    result = _kept(lumped, GRID)
    np.testing.assert_array_equal(
        result.e_field(GRID[1], "p1").coefficients, result.e_fields[2].coefficients
    )


def _middle(centroids):
    """The elements of the line's middle, 2 mm from either port (x in 0 to 8 mm)."""
    return (centroids[:, 0] > 2e-3) & (centroids[:, 0] < 6e-3)


# Readers that take the frequency from the field's omega, or read rows, work
# on a traced frequency: the same operations on the same values, so the bits
# of jit and eager agree (one thread, direct solve, as in the solve tests).
SAFE = {
    "dissipated_power": lambda r, m: gfem.dissipated_power(r.e_fields[0], model=m),
    "power_flow": lambda r, m: gfem.power_flow(r.e_fields[0], _middle, model=m),
    "to_sdict": lambda r, _m: r.s.to_sdict(circuit="optical"),
    "e_fields_row": lambda r, _m: r.e_fields[-1].coefficients,
}


@pytest.mark.parametrize("reader", SAFE)
def test_a_reader_of_rows_or_of_the_field_omega_stays_traced_safe(lumped, reader):
    read = SAFE[reader]
    eager = read(_kept(lumped, GRID), lumped)
    traced = jax.jit(lambda f: read(_kept(lumped, f), lumped))(jnp.asarray(GRID))
    jax.tree.map(np.testing.assert_array_equal, traced, eager)
