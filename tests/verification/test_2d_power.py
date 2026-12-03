r"""`gfem.power_flow` and `gfem.dissipated_power` on 2D driven fields.

A straight slab of three core regions (left quarter, middle half, right
quarter) between two line ports, 2 um long in 8 columns of cells. The
discrete identities hold to the direct solver's residual: the power through
a cut does not depend on the cut, and the power a region absorbs is minus
the power that leaves it. The S-parameters are read by projecting the field
on each port's mode, which is not the discrete flux, so the balances with
them hold to the mesh's discretization error only.
"""

import dataclasses
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import c

import gfem

sys.path.insert(0, str(Path(__file__).parents[1]))
from finite_differences import assert_gradient_matches
from slab2d import write_slab

LENGTH = 2.0e-6
F = c / 1.55e-6
TAN = 0.02
# the S-based balances: the mode projection is not the discrete flux; each
# comparison measured at most 8e-4 (Ez) on this mesh, lossless and lossy, so
# 2.5x margin; a sum of two projections (1 - |S11|^2 - |S21|^2) gets twice that
S_TOL = 2e-3
# discrete identities hold to the direct solver's residual, measured 2e-15 on
# quantities of order 1 (relative residual ~1e-13 at most): 1e-9 is a
# platform margin (MKL or not) for the conditioning of the 1/omega division
DISCRETE = 1e-9


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = write_slab(
        tmp_path_factory.mktemp("power") / "slab.msh",
        thick=0.22,
        clear=0.6,
        h_core=0.055,
        h_clad=0.165,
        length=2.0,
        n_x=8,
        split_core=True,
    )
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def make_model(
    mesh,
    *,
    tan_left=0.0,
    tan_mid=TAN,
    tan_right=0.0,
    eps_left=3.476**2,
    eps_mid=3.476**2,
):
    def core(region, tan, eps):
        material = gfem.Material(eps_r=3.476**2, tan_delta=tan)
        if isinstance(eps, float):
            return material
        # a traced permittivity lives in a MaterialField
        field = gfem.MaterialField.uniform(region, material)
        return dataclasses.replace(field, eps_r=eps)

    return gfem.Model(
        mesh,
        materials={
            "core_left": core("core_left", tan_left, eps_left),
            "core_mid": core("core_mid", tan_mid, eps_mid),
            "core_right": core("core_right", tan_right, 3.476**2),
            "clad": gfem.Material(eps_r=1.444**2),
        },
        boundaries=[gfem.PEC("outer")],
        ports=[
            gfem.WavePort("p1", "port1", pec_edges=("outer",)),
            gfem.WavePort("p2", "port2", pec_edges=("outer",)),
        ],
    )


def solve(model, pol):
    problem = gfem.Driven([F], excite="p1", polarization=pol, keep_fields=True)
    result = gfem.solve(model, problem, options=gfem.SolverOptions(order=2))
    s11 = complex(np.asarray(result.s["p1", "p1"])[0])
    s21 = complex(np.asarray(result.s["p2", "p1"])[0])
    field = result.e_field(F) if pol == "Ez" else result.h_field(F)
    return field, abs(s11) ** 2, abs(s21) ** 2


def left_of(x):
    return lambda cent: cent[:, 0] < x * LENGTH


@pytest.fixture(scope="module", params=["Ez", "Hz"])
def lossless(request, mesh):
    model = make_model(mesh, tan_mid=0.0)
    return (model, *solve(model, request.param))


@pytest.fixture(scope="module", params=["Ez", "Hz"])
def lossy(request, mesh):
    model = make_model(mesh)
    return (model, *solve(model, request.param))


def test_lossless_power_is_the_same_through_every_cut_and_matches_s(lossless):
    model, field, r, t = lossless
    cuts = [
        float(gfem.power_flow(field, left_of(x), model=model))
        for x in (0.25, 0.5, 0.75)
    ]
    assert np.ptp(cuts) <= DISCRETE
    assert cuts[1] == pytest.approx(1 - r, abs=S_TOL)
    assert cuts[1] == pytest.approx(t, abs=S_TOL)
    # positive out of the side, minus into its complement
    right = float(
        gfem.power_flow(field, lambda cent: cent[:, 0] > LENGTH / 2, model=model)
    )
    assert right == pytest.approx(-cuts[1], abs=DISCRETE)


def test_lossless_regions_dissipate_exactly_zero(lossless):
    model, field, _, _ = lossless
    p = gfem.dissipated_power(field, model=model)
    assert set(p) == {"core_left", "core_mid", "core_right", "clad"}
    assert all(float(v) == 0.0 for v in p.values())


def test_lossy_balances(lossy):
    model, field, r, t = lossy
    p = gfem.dissipated_power(field, model=model)
    assert all(v.dtype == np.float64 and v.shape == () for v in p.values())
    mid = float(p["core_mid"])
    assert mid > 0.1
    assert float(p["core_left"]) == 0.0
    # a region away from the ports: absorbed is minus the power leaving it
    out = float(gfem.power_flow(field, ["core_mid"], model=model))
    assert mid == pytest.approx(-out, rel=DISCRETE, abs=0)
    # the cuts either side of the lossy middle enclose exactly its triangles
    # (the clad between them is lossless): the difference is what it absorbs
    before = float(gfem.power_flow(field, left_of(0.25), model=model))
    after = float(gfem.power_flow(field, left_of(0.75), model=model))
    assert before - after == pytest.approx(mid, abs=DISCRETE)
    # with the S-parameters, to the mode projection's error
    assert before == pytest.approx(1 - r, abs=S_TOL)
    assert after == pytest.approx(t, abs=S_TOL)
    assert 1 - r - t == pytest.approx(sum(float(v) for v in p.values()), abs=2 * S_TOL)
    # the clad is lossless
    assert float(p["clad"]) == 0.0


# --- gradients ----------------------------------------------------------------------

# the objective responds on the scale of the permittivity's tenths, and the
# fourth-order difference's truncation (h^4 times the fifth derivative / 30)
# is far below the 1e-6 gate at this step
STEP = 1e-2
DIRECT = gfem.SolverOptions(order=2, linear_solver="direct")


def objective_of(mesh, pol, measure, leaf="eps_left"):
    """``measure(field, model)`` as a function of one scalar permittivity."""

    def objective(eps):
        model = make_model(mesh, **{leaf: eps})
        problem = gfem.Driven([F], excite="p1", polarization=pol, keep_fields=True)
        result = gfem.solve(model, problem, options=DIRECT)
        field = result.e_field(F) if pol == "Ez" else result.h_field(F)
        return measure(field, model)

    return objective


@pytest.mark.parametrize("pol", ["Ez", "Hz"])
def test_power_flow_gradient_in_a_material_outside_the_layer(mesh, pol):
    objective = objective_of(
        mesh, pol, lambda f, m: gfem.power_flow(f, left_of(0.5), model=m)
    )
    eps = jnp.asarray(3.476**2)
    assert_gradient_matches(objective, eps, [np.array(1.0)], step=STEP)


@pytest.mark.parametrize("pol", ["Ez", "Hz"])
def test_dissipated_power_gradient_through_the_field(mesh, pol):
    objective = objective_of(
        mesh, pol, lambda f, m: gfem.dissipated_power(f, model=m)["core_mid"]
    )
    eps = jnp.asarray(3.476**2)
    assert_gradient_matches(objective, eps, [np.array(1.0)], step=STEP)


def test_a_traced_material_in_the_layer_raises(mesh):
    objective = objective_of(
        mesh,
        "Ez",
        lambda f, m: gfem.power_flow(f, left_of(0.5), model=m),
        leaf="eps_mid",
    )
    with pytest.raises(gfem.NonDifferentiableError, match="element layer"):
        jax.grad(objective)(jnp.asarray(3.476**2))


def test_a_traced_material_of_a_lossy_region_raises(mesh):
    objective = objective_of(
        mesh,
        "Ez",
        lambda f, m: gfem.dissipated_power(f, model=m)["core_mid"],
        leaf="eps_mid",
    )
    with pytest.raises(gfem.NonDifferentiableError, match="stop_gradient"):
        jax.grad(objective)(jnp.asarray(3.476**2))


@pytest.mark.parametrize("pol", ["Ez", "Hz"])
def test_a_traced_complex_permittivity_at_zero_loss_is_refused(mesh, pol):
    # eps = n^2 - 1j t has a derivative in t at t = 0 although its value is
    # real there: a silent zero would be wrong, so it is read and refused
    def objective(t):
        eps = 3.476**2 - 1j * t
        model = make_model(mesh, eps_left=eps, tan_mid=0.0)
        problem = gfem.Driven([F], excite="p1", polarization=pol, keep_fields=True)
        result = gfem.solve(model, problem, options=DIRECT)
        field = result.e_field(F) if pol == "Ez" else result.h_field(F)
        return gfem.dissipated_power(field, model=model)["core_left"]

    with pytest.raises(gfem.NonDifferentiableError, match="stop_gradient"):
        jax.grad(objective)(jnp.asarray(0.0))


def test_node_coordinates_of_a_measurement_are_not_differentiable_on_2d(mesh):
    model = make_model(mesh)
    field, _, _ = solve(model, "Ez")

    def objective(shift):
        nodes = jnp.asarray(mesh.nodes) + shift * jnp.asarray([1.0, 0.0])
        moved = mesh.with_nodes(nodes)
        return gfem.power_flow(
            dataclasses.replace(field, mesh=moved),
            left_of(0.5),
            model=make_model(moved),
        )

    with pytest.raises(gfem.NonDifferentiableError, match="2D measurements"):
        jax.grad(objective)(0.0)


def test_a_field_that_is_not_ez_or_hz_is_refused(mesh):
    model = make_model(mesh)
    field, _, _ = solve(model, "Ez")
    other = dataclasses.replace(field, quantity="E")
    with pytest.raises(ValueError, match="'Ez' or 'Hz'"):
        gfem.power_flow(other, left_of(0.5), model=model)
    with pytest.raises(ValueError, match="'Ez' or 'Hz'"):
        gfem.dissipated_power(other, model=model)
    # the message names the accessor of each polarization
    with pytest.raises(ValueError, match=r"result\.h_field\(f\)"):
        gfem.power_flow(other, left_of(0.5), model=model)
