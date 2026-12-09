"""Driven and electrostatic solves, and their gradients, on a dispersive crystal.

`eps_r` is three principal values (laws or numbers) along `axes`. The mass
piece holds the per-axis eps_inf tensor, and each law entry is its own
susceptibility piece with the coefficient mask times a_k a_k^T. The line is a
3 x 2 x 1 mm parallel-plate line with lumped ports at both ends; its 1 mm
"core" (x in [1, 2]) holds the crystal.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm
from finite_differences import assert_gradient_matches

import gfem
from gfem._engine import dispersion

GHZ = 1e9
OPTIONS = gfem.SolverOptions(linear_solver="direct")
FREQUENCY = 7 * GHZ


def _rotation(about_z, about_y):
    """Rows a_k of Rz(about_z) Ry(about_y): right-handed, all axes oblique."""
    cz, sz, cy, sy = np.cos(about_z), np.sin(about_z), np.cos(about_y), np.sin(about_y)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    return tuple(tuple(float(x) for x in row) for row in (rz @ ry).T)


AXES = _rotation(0.5, 0.6)


def _lorentz(eps_inf, delta_eps, resonance, damping):
    return gfem.PermittivityLaw(
        eps_inf=eps_inf,
        terms=[
            gfem.Lorentz(
                delta_eps=delta_eps,
                resonance_frequency=resonance,
                damping=damping,
            )
        ],
    )


# lossless Sellmeier-like laws (a Lorentz pole without damping, far above 7 GHz)
SELLMEIER = (
    _lorentz(2.0, 1.2, 15 * GHZ, 0.0),
    _lorentz(2.4, 0.8, 20 * GHZ, 0.0),
    _lorentz(3.1, 1.6, 11 * GHZ, 0.0),
)
LOSSY = _lorentz(2.5, 2.0, 9 * GHZ, 1.5 * GHZ)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("line") / "line.msh"
    sm.write_msh22(path, sm.strip_line(3.0, 2.0, 1.0, (3, 1, 1), core=(1.0, 2.0)))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _model(mesh, core, host=4.0):
    return gfem.Model(
        mesh,
        materials={"dielectric": gfem.Material(eps_r=host), "core": core},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )


def _solve(model, **kwargs):
    problem = gfem.Driven(frequency=[FREQUENCY], **kwargs)
    return gfem.solve(model, problem, options=OPTIONS)


def _s(model):
    return np.asarray(_solve(model).s.values)


# --- driven: the frozen tensor ------------------------------------------------------


def test_a_lossless_law_tuple_solves_as_the_frozen_tensor_at_that_frequency(mesh):
    frozen = tuple(float(np.real(complex(law(FREQUENCY)))) for law in SELLMEIER)
    got = _s(_model(mesh, gfem.Material(eps_r=SELLMEIER, axes=AXES)))
    want = _s(_model(mesh, gfem.Material(eps_r=frozen, axes=AXES, name="frozen")))
    assert np.max(np.abs(want)) > 0.01
    # the mass (eps_inf) and the susceptibility pieces sum to law_k(f) with a
    # few ulp of error (2e-16 relative each); the direct solve of this small
    # system amplifies it by its condition number, ~1e1 to 1e2 here (measured
    # 3e-15); the gate 1e-12 is the one of the scalar-law driven tests
    assert np.max(np.abs(got - want)) < 1e-12


def test_equal_lossy_laws_on_oblique_axes_solve_as_the_scalar_law(mesh):
    scalar = _s(_model(mesh, gfem.Material(eps_r=LOSSY)))
    tensor = _s(_model(mesh, gfem.Material(eps_r=(LOSSY, LOSSY, LOSSY), axes=AXES)))
    # the three projectors sum to the identity to ~2e-16, then as above
    # (measured 1.6e-15)
    assert np.max(np.abs(tensor - scalar)) < 1e-12


def test_a_number_entry_is_a_constant_principal_value(mesh):
    law = SELLMEIER[2]
    frozen = (2.7, 3.3, float(np.real(complex(law(FREQUENCY)))))
    got = _s(_model(mesh, gfem.Material(eps_r=(2.7, 3.3, law), axes=AXES)))
    want = _s(_model(mesh, gfem.Material(eps_r=frozen, axes=AXES, name="frozen")))
    assert np.max(np.abs(got - want)) < 1e-12


# --- the engine's per-axis pieces ---------------------------------------------------


def test_the_law_regions_are_one_entry_per_axis_holding_a_law(mesh):
    model = _model(mesh, gfem.Material(eps_r=(SELLMEIER[0], 9.0, LOSSY), axes=AXES))
    regions = dispersion.law_regions(model)
    assert [lr.key for lr in regions] == [("core", 0), ("core", 2)]
    assert [lr.axis for lr in regions] == [0, 2]
    for lr in regions:
        a = np.asarray(AXES[lr.axis])
        np.testing.assert_allclose(lr.projector, np.outer(a, a), atol=0)
    scalar = _model(mesh, gfem.Material(eps_r=LOSSY))
    (only,) = dispersion.law_regions(scalar)
    assert only.key == ("core", None)
    assert only.axis is None
    assert only.projector is None


def test_the_mass_and_eps_at_hold_the_per_axis_tensors(mesh):
    material = gfem.Material(eps_r=(SELLMEIER[0], 9.0, LOSSY), axes=AXES)
    model = _model(mesh, material)
    core = mesh.elements("core")
    a = np.asarray(AXES)
    omega = 2 * np.pi * FREQUENCY
    values = np.array(
        [
            complex(material.eps_r[0](FREQUENCY)),
            9.0,
            complex(material.eps_r[2](FREQUENCY)),
        ]
    )
    want = np.einsum("k,ki,kj->ij", values, a, a)
    mass = dispersion.high_frequency_eps(model)
    eps_inf = np.array([SELLMEIER[0].eps_inf, 9.0, LOSSY.eps_inf])
    np.testing.assert_allclose(
        mass[core[0]], np.einsum("k,ki,kj->ij", eps_inf, a, a), rtol=1e-14
    )
    np.testing.assert_allclose(
        dispersion.eps_at(model, omega)[core[0]], want, rtol=1e-13, atol=1e-13
    )


# --- gradients ------------------------------------------------------------------------


def _objective(mesh, make):
    def objective(p):
        result = _solve(_model(mesh, make(p)))
        return jnp.sum(jnp.abs(result.s.values[:, 1, 0]) ** 2)

    return objective


def _replace_law(law, **fields):
    return dataclasses.replace(law, **fields)


def test_gradients_reach_each_axis_s_law_parameters(mesh):
    laws = (SELLMEIER[0], LOSSY, SELLMEIER[2])

    def with_eps_inf(p):
        entries = list(laws)
        entries[1] = _replace_law(LOSSY, eps_inf=p)
        return gfem.Material(eps_r=tuple(entries), axes=AXES)

    def with_resonance(p):
        term = dataclasses.replace(LOSSY.terms[0], resonance_frequency=p)
        entries = list(laws)
        entries[1] = _replace_law(LOSSY, terms=[term])
        return gfem.Material(eps_r=tuple(entries), axes=AXES)

    # the objective is smooth in eps_inf on a scale of ~1 (the fourth-order
    # truncation h^4 J'''''/30 stays below 1e-8 for h = 1e-2), and in the
    # resonance on a scale of its linewidth, 1.5 GHz (h = 0.03 GHz)
    one = [np.ones(())]
    assert_gradient_matches(_objective(mesh, with_eps_inf), 2.5, one, step=1e-2)
    assert_gradient_matches(
        _objective(mesh, with_resonance), 9 * GHZ, one, step=0.03 * GHZ
    )


def test_the_gradient_pytree_has_an_entry_for_each_law_entry(mesh):
    laws = (SELLMEIER[0], 9.0, LOSSY)
    model = _model(mesh, gfem.Material(eps_r=laws, axes=AXES))

    def objective(m):
        return jnp.sum(jnp.abs(_solve(m).s.values[:, 1, 0]) ** 2)

    grads = jax.grad(objective)(model)
    material = grads.materials["core"]
    assert material.eps_r[1] == 9.0
    for k in (0, 2):
        assert np.isfinite(float(material.eps_r[k].eps_inf))
        assert np.isfinite(float(material.eps_r[k].terms[0].delta_eps))
        assert abs(float(material.eps_r[k].eps_inf)) > 0
    # the two axes carry their own values
    assert float(material.eps_r[0].eps_inf) != float(material.eps_r[2].eps_inf)


def test_the_node_gradient_of_a_law_tuple_model_matches_differences(mesh):
    nodes = np.asarray(mesh.nodes, float)
    lo, hi = nodes.min(axis=0), nodes.max(axis=0)
    u = (nodes - lo) / (hi - lo)
    # a bump that is exactly zero on every outer face (u = 0 and u = 1), so
    # the port faces stay put
    bump = np.prod(4 * u * (1 - u), axis=1)
    shift = jnp.asarray(bump[:, None] * np.array([0.3, 0.2, 0.1]))
    treedef = jax.tree_util.tree_structure(mesh)
    x0 = jnp.asarray(mesh.nodes)
    model0 = _model(mesh, gfem.Material(eps_r=(SELLMEIER[0], LOSSY, 9.0), axes=AXES))

    def objective(t):
        moved = jax.tree_util.tree_unflatten(treedef, [x0 + t * shift])
        result = _solve(model0.replace(mesh=moved))
        return jnp.sum(jnp.abs(result.s.values[:, 1, 0]) ** 2)

    # the node moves are at most 0.3 mm on a 1 mm cell: the response is smooth
    # on a scale of ~0.5 (truncation h^4 J'''''/30 below 1e-8 at h = 5e-3)
    assert_gradient_matches(objective, 0.0, [np.ones(())], step=5e-3)


# --- electrostatic -------------------------------------------------------------------


def _plate(tmp_path_factory):
    path = tmp_path_factory.mktemp("plate") / "plate.msh"
    sm.write_msh22(
        path, sm.plate(4.0, 3.0, (("oxide", 0.5), ("nitride", 0.25)), (2, 2, 1))
    )
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def test_electrostatic_reads_each_axis_at_zero_frequency(tmp_path_factory):
    plate = _plate(tmp_path_factory)
    laws = (
        _lorentz(2.0, 1.7, 37 * GHZ, 2 * GHZ),
        gfem.PermittivityLaw(
            eps_inf=2.3, terms=[gfem.Debye(delta_eps=0.9, relaxation_frequency=3 * GHZ)]
        ),
        8.0,
    )
    frozen = tuple(
        float(np.real(complex(e(0.0)))) if hasattr(e, "terms") else e for e in laws
    )
    problem = gfem.Electrostatic(terminals={"top": "top"}, ground="bottom")

    def model(eps_r):
        return gfem.Model(
            plate,
            materials={
                "oxide": gfem.Material(eps_r=3.9),
                "nitride": gfem.Material(eps_r=eps_r, axes=AXES),
            },
        )

    got = gfem.solve(model(laws), problem, options=OPTIONS)
    want = gfem.solve(model(frozen), problem, options=OPTIONS)
    # the same tensor up to the principal_tensor sum, the same assembly
    np.testing.assert_allclose(got.capacitance, want.capacitance, rtol=1e-13)
    assert float(got.capacitance[0, 0]) > 0


def test_electrostatic_refuses_a_drude_entry_naming_the_axis(tmp_path_factory):
    plate = _plate(tmp_path_factory)
    drude = gfem.PermittivityLaw(
        eps_inf=1.0,
        terms=[gfem.Drude(plasma_frequency=2e15, damping=1e13)],
    )
    model = gfem.Model(
        plate,
        materials={
            "oxide": gfem.Material(eps_r=3.9),
            "nitride": gfem.Material(eps_r=(2.0, drude, 3.0), name="wire"),
        },
    )
    problem = gfem.Electrostatic(terminals={"top": "top"}, ground="bottom")
    with pytest.raises(ValueError, match=r"'wire'.*axis 1.*Drude"):
        gfem.solve(model, problem, options=OPTIONS)


# --- checks -------------------------------------------------------------------------


def test_the_fitted_range_warning_names_the_region_and_axis(mesh):
    narrow = dataclasses.replace(LOSSY, frequency_range=(1 * GHZ, 2 * GHZ))
    material = gfem.Material(eps_r=(SELLMEIER[0], narrow, 3.0), axes=AXES)
    with pytest.warns(gfem.FittedRangeWarning, match=r"region 'core'.*axis 1"):
        _solve(_model(mesh, material))


def test_an_absorbing_face_on_the_region_raises(mesh):
    model = gfem.Model(
        mesh,
        materials={
            "dielectric": gfem.Material(eps_r=4.0),
            "core": gfem.Material(eps_r=SELLMEIER, axes=AXES),
        },
        boundaries=[gfem.PEC("bottom"), gfem.Absorbing("side")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )
    with pytest.raises(ValueError, match=r"Absorbing.*region 'core'.*per principal"):
        _solve(model)
