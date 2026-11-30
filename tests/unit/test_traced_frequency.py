"""A traced frequency solves a uniform driven sweep under `jax.jit` and `jax.vmap`.

Every frequency-valued structure of the solve (the swept port modes, the
layer's stretch, the systems) is built on the host from the concrete
frequency, so a traced frequency gives the eager solve's S. Its gradient is
verified with lumped ports and point dipoles (tests/verification); beside a
wave port, under MPI ranks, and for port waves read by reciprocity it raises
naming the input. The configurations whose structure the frequency shapes
before the host refuse a traced frequency at construction.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pml_cases
import pytest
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
    # the same host operations on the same frequencies: the same bits
    np.testing.assert_array_equal(traced, eager)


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
    np.testing.assert_array_equal(frequency, grid)
    np.testing.assert_array_equal(field, eager.e_fields[-1].coefficients)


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


def test_a_fixed_angle_sweep_refuses(c1):
    # its problem built eagerly, its frequency leaf traced as an argument
    problem = gfem.Driven(
        pc.C1_FREQUENCY, wave_vector=pc.C1_K, wave_vector_frequency=pc.C1_FREQUENCY
    )

    def s(p):
        return gfem.solve(c1, p, options=OPTIONS).s.values

    with pytest.raises(gfem.NonDifferentiableError, match="fixed-angle"):
        jax.jit(s)(problem)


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
