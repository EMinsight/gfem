"""gfem.solve of an Electrostatic problem on a 2D mesh: per-metre capacitance.

Terminals and ground are lines; a conductor is a hole in the mesh or an
excluded area. The values are per metre along z (F/m, J/m) under the field
names of the 3D result. Numerical accuracy against closed forms lives in
tests/verification/test_2d_electrostatic.py.
"""

import importlib.util
import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from capacitor2d import write_coax, write_plate
from finite_differences import assert_gradient_matches, unit_directions
from scipy.constants import epsilon_0

import gfem

A, B, N, N_THETA = 0.5, 2.0, 2, 12
LAYERS = (("d1", 1.0), ("d2", B))
MATERIALS = {"d1": gfem.Material(eps_r=2.0), "d2": gfem.Material(eps_r=5.0)}
PROBLEM = gfem.Electrostatic(["inner"], ground="outer")
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
GHZ = 1e9


def _mesh(path, **kwargs):
    return gfem.Mesh.from_gmsh(
        write_coax(path, A, B, N, N_THETA, layers=LAYERS, **kwargs), length_unit="um"
    )


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return _mesh(tmp_path_factory.mktemp("coax") / "coax.msh")


@pytest.fixture(scope="module")
def model(mesh):
    return gfem.Model(mesh, materials=MATERIALS)


@pytest.fixture(scope="module")
def result(model):
    return gfem.solve(model, PROBLEM, options=OPTIONS)


def _c(model, problem=PROBLEM):
    return gfem.solve(model, problem, options=OPTIONS).capacitance


# --- conductors as holes, areas and lines --------------------------------------


def test_a_hole_and_an_excluded_area_give_the_same_capacitance(result, tmp_path):
    area = gfem.Model(
        _mesh(tmp_path / "area.msh", inner="area"),
        materials=MATERIALS | {"metal": gfem.Material(eps_r=1.0)},
        excluded=("metal",),
    )
    # the same elements and nodes outside the conductor: the two matrices differ
    # by the order of the unknowns, so round-off times the condition number
    # (below 1e3 here, 1e-16), measured 2e-16; tolerance 1e-12
    np.testing.assert_allclose(_c(area), result.capacitance, rtol=1e-12)


def test_a_pec_line_is_grounded(model, result):
    pec = gfem.Model(model.mesh, materials=MATERIALS, boundaries=(gfem.PEC("outer"),))
    got = _c(pec, gfem.Electrostatic(["inner"]))
    # the same system as ground="outer": identical operations, so round-off only
    np.testing.assert_allclose(got, result.capacitance, rtol=1e-12)


def test_without_ground_the_rows_sum_to_zero(model):
    c = np.asarray(_c(model, gfem.Electrostatic(["inner", "outer"])))
    # the constant potential is in the null space of the form: a row sums to the
    # direct solver's round-off times the matrix condition (below 1e3 here)
    # relative to the diagonal, tolerance 1e-12
    np.testing.assert_allclose(c.sum(axis=1), 0.0, atol=1e-12 * c[0, 0])
    assert c[0, 0] > 0
    assert c[0, 1] < 0
    np.testing.assert_allclose(c[0, 1], c[1, 0], rtol=1e-12)


# --- the result reads per metre ------------------------------------------------


def test_the_result_reads_per_metre(result):
    np.testing.assert_array_equal(result.capacitance_per_length, result.capacitance)
    text = repr(result)
    assert "capacitance per length in pF/m" in text
    assert "fF" not in text
    # the closed-form two-layer coax is about 100 pF/m: the repr is in pF/m
    expected = float(result.capacitance[0, 0]) * 1e12
    assert f"{expected:10.4g}" in text
    if importlib.util.find_spec("xarray"):
        data = result.to_xarray()
        assert data["capacitance"].attrs["units"] == "F/m"
        assert data["capacitance_per_length"].attrs["units"] == "F/m"
        assert data["energy"].attrs["units"] == "J/m"
        np.testing.assert_array_equal(
            data["capacitance_per_length"].values, np.asarray(result.capacitance)
        )


def test_a_job_round_trips_a_2d_capacitance(model, result, tmp_path):
    gfem.Job(model, PROBLEM, OPTIONS).run(out=tmp_path / "out")
    back = gfem.load_result(tmp_path / "out")
    # the stored arrays are the solve's own, read back unchanged
    np.testing.assert_allclose(back.capacitance, result.capacitance, rtol=1e-12)
    np.testing.assert_array_equal(back.capacitance_per_length, back.capacitance)
    # the 2D flag is written, where a 3D result omits it (the codec goldens)
    written = json.loads((tmp_path / "out" / "result.json").read_text(encoding="utf-8"))
    assert "_section" in json.dumps(written["result"])


# --- gradients -----------------------------------------------------------------


def _field_model(model, values, region="d1"):
    return model.with_material(region, gfem.MaterialField(eps_r=values))


def _objective(model, which):
    """A real objective and its input: a uniform permittivity or a field of d1."""
    n = len(model.mesh.elements("d1"))
    p = jnp.asarray(np.random.default_rng(3).uniform(1.5, 4.0, n))
    if which == "uniform":

        def uniform(e):
            field = gfem.MaterialField(eps_r=e, region="d1")
            return _c(model.with_material("d1", field))[0, 0] * 1e12

        return uniform, jnp.asarray(2.0)

    def capacitance(e):
        return _c(_field_model(model, e))[0, 0] * 1e12

    def energy(e):
        result = gfem.solve(_field_model(model, e), PROBLEM, options=OPTIONS)
        return result.energy["d2"][0] * 1e12

    return {"per_element": capacitance, "energy": energy}[which], p


@pytest.mark.parametrize("which", ["uniform", "per_element", "energy"])
def test_capacitance_gradients_match_central_differences(model, which):
    objective, p = _objective(model, which)
    directions = unit_directions(np.random.default_rng(4), p.shape, 2)
    # the objective is a rational function of eps (about 2): a unit direction
    # moves each of the ~50 element permittivities by ~0.14, so the fourth-order
    # truncation is below (step * 0.5)^4 ~ 6e-10 at step 1e-2, and round-off is
    # 1e-15 / step: both far below the 1e-6 gate
    assert_gradient_matches(objective, p, directions, step=1e-2)


def test_jit_matches_eager(model):
    objective, p = _objective(model, "per_element")
    # the jitted and the eager solve run the same assembly and factorization
    # through a callback: they differ by reordering round-off times the condition
    # (below 1e3), tolerance 1e-12
    np.testing.assert_allclose(
        float(jax.jit(objective)(p)), float(objective(p)), rtol=1e-12
    )


# --- refusals ------------------------------------------------------------------

REFUSALS = {
    "moved_nodes": (NotImplementedError, r"moved.*not available on a 2D mesh.*gmsh"),
    "enclosed_by": (
        NotImplementedError,
        r"enclosed_by.*2D mesh.*excluded=\('name', \.\.\.\)",
    ),
    "area_terminal": (
        ValueError,
        r"'d1' is a volume.*lines of the conductor's boundary",
    ),
}


@pytest.mark.parametrize("item", REFUSALS)
def test_refusals_name_their_remedy(mesh, item):
    error, remedy = REFUSALS[item]

    def build_and_solve():
        problem = PROBLEM
        if item == "moved_nodes":
            moved = jax.tree_util.tree_map(lambda x: 1.01 * x, mesh)
            model = gfem.Model(moved, materials=MATERIALS)
        elif item == "enclosed_by":
            excluded = (gfem.enclosed_by("inner"),)
            model = gfem.Model(mesh, materials=MATERIALS, excluded=excluded)
        else:
            model = gfem.Model(mesh, materials=MATERIALS)
            problem = gfem.Electrostatic(["d1"], ground="outer")
        gfem.solve(model, problem, options=OPTIONS)

    with pytest.raises(error, match=remedy):
        build_and_solve()


# --- permittivity laws ---------------------------------------------------------

WIDTH, THICKNESSES = 4.0, (0.5, 0.25)
LAW = gfem.PermittivityLaw(
    eps_inf=2.3,
    terms=[
        gfem.Lorentz(delta_eps=1.7, resonance_frequency=37 * GHZ, damping=2 * GHZ),
        gfem.Debye(delta_eps=0.9, relaxation_frequency=3 * GHZ),
    ],
)
PLATE = gfem.Electrostatic(["top"], ground="bottom")


@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    path = write_plate(tmp_path_factory.mktemp("plate") / "plate.msh")
    return gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={
            "layer0": gfem.Material(eps_r=3.9),
            "layer1": gfem.Material(eps_r=LAW),
        },
    )


def _static(law):
    return float(np.real(complex(law(0))))


def test_a_law_layer_solves_at_its_static_permittivity(plate):
    constant = plate.with_material("layer1", gfem.Material(eps_r=_static(LAW)))
    got = gfem.solve(plate, PLATE, options=OPTIONS)
    want = gfem.solve(constant, PLATE, options=OPTIONS)
    # the same coefficient reaches the same assembly; two computations of
    # eps(0) agree to round-off (1e-16 times a few terms), then the direct solve:
    # 1e-12 stands for both
    np.testing.assert_allclose(got.capacitance, want.capacitance, rtol=1e-12)
    for region in ("layer0", "layer1"):
        np.testing.assert_allclose(got.energy[region], want.energy[region], rtol=1e-12)
    series = THICKNESSES[0] / 3.9 + THICKNESSES[1] / _static(LAW)
    np.testing.assert_allclose(
        got.capacitance[0, 0], epsilon_0 * WIDTH / series, rtol=1e-12
    )


def test_eps_inf_differentiates_as_the_static_permittivity(plate):
    def capacitance(law):
        model = plate.with_material("layer1", gfem.Material(eps_r=law))
        return _c(model, PLATE)[0, 0] * 1e12

    grad = jax.grad(capacitance)(LAW)
    # C' = eps0 w / (d0/e0 + d1/e), e = eps_inf + the strengths: dC'/de is
    # eps0 w d1 / (e^2 s^2) with s the series sum, and de/d eps_inf is 1. The
    # adjoint solve's round-off is below 1e-13 relative: tolerance 1e-10
    e = _static(LAW)
    series = THICKNESSES[0] / 3.9 + THICKNESSES[1] / e
    want = epsilon_0 * WIDTH * THICKNESSES[1] / (e**2 * series**2) * 1e12
    np.testing.assert_allclose(grad.eps_inf, want, rtol=1e-10)
    assert math.isfinite(want)
    assert want > 0
