r"""A predicate side on traced node coordinates.

`gfem.power_flow`, `gfem.far_field` and `gfem.beam_coupling` take a side as
volume region names or as a predicate on the element centroids. With the node
coordinates traced by `jax.grad`, the predicate is read on their values: the
selected elements are a discrete set, locally constant in the nodes, so the
derivative at the selection is the whole derivative. For each measurement:

- the node gradient of a predicate that selects exactly the elements of a set
  of named regions equals the named side's gradient;
- a central difference along a node move that keeps the selection matches it;
- under `jax.jit` or `jax.vmap` the nodes have no values to read: a
  `TypeError` names the measurement and the remedies.

The measurements are at the solved coefficients (the field is not re-solved),
so that the differences hold the field fixed, as in the gradient gates.
"""

import dataclasses
import math

import free_space_cases as fsc
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import assert_gradient_matches, unit_directions

import gfem
from gfem._engine.sides import selection

OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
#: Node step of the differences, m. The cells are about 1/6 um = 1.7e-7 m, so
#: the fourth-order truncation relative to the derivative is
#: (h / 1.7e-7)^4 / 30 = 4e-11 and the round-off 1.5 * 1e-15 * 1.7e-7 / h = 2.5e-13.
NODE_STEP = 1e-9
#: Relative gate of a difference of a function with no solve in it: the
#: directional derivative of a random unit direction sits up to two orders
#: below the gradient's norm, which leaves both errors well below the gate.
KERNEL = 1e-8
#: The predicate's own bounds sit a hundredth of an extent beyond the selected
#: centroids, 1e-8 m: far below the half cell to the next centroid (8e-8 m)
#: and far above the node step, so no move of the differences changes the set.
MARGIN = 1e-2
#: Two gradients of the same operations on the same selection differ by the
#: summation order of threaded assembly: about 1e-15 per sum of 1e4 terms, so
#: 1e-10 of the largest component is a wide gate.
SAME = 1e-10


def _bounds(mesh, names):
    """A predicate selecting exactly the elements of the volume regions ``names``.

    The box of their centroids, widened by `MARGIN`; the test asserts that it
    selects the same elements (the regions are boxes of the grid).
    """
    tets = np.asarray(mesh.tetrahedra)
    centroids = np.asarray(mesh.nodes)[tets].mean(axis=1)
    chosen = centroids[selection(mesh, tuple(names))]
    low, high = chosen.min(axis=0), chosen.max(axis=0)
    pad = MARGIN * (high - low)

    def inside(c):
        return ((c >= low - pad) & (c <= high + pad)).all(axis=1)

    assert (selection(mesh, inside) == selection(mesh, tuple(names))).all()
    return inside


def _at(model, x, result=None):
    """``model`` (and ``result``) with node coordinates ``x``, coefficients kept."""
    structure = jax.tree_util.tree_structure(model.mesh)
    mesh = jax.tree_util.tree_unflatten(structure, [x])
    if result is None:
        return model.replace(mesh=mesh)
    leaves, treedef = jax.tree_util.tree_flatten_with_path(result)
    moved = [
        x if jax.tree_util.keystr(p).endswith("mesh.nodes") else v for p, v in leaves
    ]
    return jax.tree_util.tree_unflatten(treedef, moved), model.replace(mesh=mesh)


def _check(measure, named, predicate, x0, seed, *, fixed=None):
    """The predicate's gradient is the named side's; its difference matches."""
    by_name = np.asarray(jax.grad(lambda x: measure(x, named))(x0))
    by_predicate = np.asarray(jax.grad(lambda x: measure(x, predicate))(x0))
    assert np.abs(by_name).max() > 0
    assert np.abs(by_predicate - by_name).max() <= SAME * np.abs(by_name).max()
    directions = []
    for d in unit_directions(np.random.default_rng(seed), x0.shape, 2):
        if fixed is not None:
            d[fixed] = 0.0
        directions.append(d / np.linalg.norm(d))
    assert_gradient_matches(
        lambda x: measure(x, predicate),
        x0,
        directions,
        step=NODE_STEP,
        rel=KERNEL,
        grad=jnp.asarray(by_predicate),
    )


# --- power_flow ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def lid(tmp_path_factory):
    model = fsc.lid_box(tmp_path_factory.mktemp("lid") / "lid.msh")
    model = model.with_material("block", gfem.Material(eps_r=2.0, tan_delta=0.2))
    dipole = gfem.ElectricDipole(
        "d", position=np.array([0.24, 0.27, 0.22]) * fsc.UM, moment=(0, 0, 1e-30)
    )
    problem = gfem.Driven(fsc.F0, sources=dipole, keep_fields=True)
    result = gfem.solve(model, problem, options=OPTIONS)
    return model, result


def test_power_flow_on_a_predicate_has_the_named_sides_node_gradient(lid):
    model, result = lid
    field = result.e_field(fsc.F0, "d")
    names = ("block",)

    def power(x, side):
        moved = _at(model, x)
        return gfem.power_flow(
            dataclasses.replace(field, mesh=moved.mesh), side, model=moved
        )

    _check(
        power,
        names,
        _bounds(model.mesh, names),
        jnp.asarray(model.mesh.nodes),
        seed=7,
    )


def test_power_flow_on_a_predicate_raises_under_jit_and_vmap(lid):
    model, result = lid
    field = result.e_field(fsc.F0, "d")
    inside = _bounds(model.mesh, ("block",))

    def power(x):
        moved = _at(model, x)
        return gfem.power_flow(
            dataclasses.replace(field, mesh=moved.mesh), inside, model=moved
        )

    x0 = jnp.asarray(model.mesh.nodes)
    with pytest.raises(TypeError, match=r"power_flow.*jax\.jit.*region"):
        jax.jit(power)(x0)
    with pytest.raises(TypeError, match=r"power_flow.*jax\.jit.*region"):
        jax.vmap(power)(x0[None])


# --- far_field ----------------------------------------------------------------------

#: The side around the strip's core.
CORE = ("left", "right", "design")
THETA, PHI = 1.1, 0.4


@pytest.fixture(scope="module")
def strip(tmp_path_factory):
    model = fsc.strip(tmp_path_factory.mktemp("strip") / "strip.msh", margin=True)
    problem = gfem.Driven(fsc.F0, keep_fields=True)
    return model, gfem.solve(model, problem, options=OPTIONS)


def test_far_field_on_a_predicate_has_the_named_sides_node_gradient(strip):
    model, result = strip
    mesh = model.mesh

    def intensity(x, side):
        solved, moved = _at(model, x, result)
        ff = gfem.far_field(solved, "p1", THETA, PHI, model=moved, side=side)
        return ff.directivity[0]

    # a lumped port's geometry is checked: its nodes stay put
    feed = np.unique(np.asarray(mesh.triangles)[mesh.elements("feed")])
    _check(
        intensity,
        CORE,
        _bounds(mesh, CORE),
        jnp.asarray(mesh.nodes),
        seed=5,
        fixed=feed,
    )


def test_far_field_on_a_predicate_raises_under_jit(strip):
    model, result = strip
    inside = _bounds(model.mesh, CORE)

    def intensity(x):
        solved, moved = _at(model, x, result)
        ff = gfem.far_field(solved, "p1", THETA, PHI, model=moved, side=inside)
        return ff.directivity[0]

    with pytest.raises(TypeError, match=r"far_field.*jax\.jit.*region"):
        jax.jit(intensity)(jnp.asarray(model.mesh.nodes))


# --- beam_coupling ------------------------------------------------------------------

BEAM = gfem.GaussianBeam(
    "beam",
    waist=0.2 * fsc.UM,
    focus=(0.5 * fsc.UM, 0.5 * fsc.UM, fsc.LID * fsc.UM),
    theta=math.pi - 0.2,
    phi=0.3,
    polarization="TM",
)
#: The lid box's open side: the plane z = 4/6 um.
LID_SIDE = ("below", "block")


@pytest.fixture(scope="module")
def coupled(tmp_path_factory):
    model = fsc.lid_box(tmp_path_factory.mktemp("coupling") / "lid.msh")
    source = gfem.ElectricDipole("d", position=fsc.LID_DIPOLE, moment=(1e-30, 0, 5e-31))
    problem = gfem.Driven(fsc.F0, sources=source, keep_fields=True)
    return model, gfem.solve(model, problem, options=OPTIONS)


@pytest.mark.filterwarnings("ignore:The beam 'beam' carries")
def test_beam_coupling_on_a_predicate_has_the_named_sides_node_gradient(coupled):
    model, result = coupled

    def power(x, side):
        solved, moved = _at(model, x, result)
        c = gfem.beam_coupling(solved, "d", BEAM, model=moved, side=side)
        return jnp.abs(c[0]) ** 2

    _check(
        power,
        LID_SIDE,
        _bounds(model.mesh, LID_SIDE),
        jnp.asarray(model.mesh.nodes),
        seed=2,
    )


@pytest.mark.filterwarnings("ignore:The beam 'beam' carries")
def test_beam_coupling_on_a_predicate_raises_under_jit(coupled):
    model, result = coupled
    inside = _bounds(model.mesh, LID_SIDE)

    def power(x):
        solved, moved = _at(model, x, result)
        c = gfem.beam_coupling(solved, "d", BEAM, model=moved, side=inside)
        return jnp.abs(c[0]) ** 2

    with pytest.raises(TypeError, match=r"beam_coupling.*jax\.jit.*region"):
        jax.jit(power)(jnp.asarray(model.mesh.nodes))
