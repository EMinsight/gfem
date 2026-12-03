"""Point and surface reads of H(curl) and H(div) fields, differentiated by nodes.

Every check holds the coefficients fixed (no solve) and moves the mesh nodes
(or the probe points) of a jittered 3D straight mesh, so the derivative under
test is the read's own: the Piola transport of the element under a fixed point
(Lagrangian reads) plus the convective term of a fixed physical point
(Eulerian reads, `Field.at`). The loss is a real nonlinear function of the
complex reads, :math:`\\sum \\mathrm{Re}(\\bar w v) + 0.3\\sum|v|^2`, so the complex
cotangent convention is part of what is checked.

Finite-difference budget (the same for every check below). The directional
derivative is taken along :math:`U = \\ell d`, with :math:`d` uniform in
:math:`[-1, 1]` per coordinate and :math:`\\ell` = 1 mm the cell size, by the
fourth-order central difference of :math:`f(t) = L(X + tU)`.

- Truncation: :math:`f` is rational in :math:`t`, with poles where an element
  inverts (:math:`|t| \\approx 0.3`-:math:`0.5`), so the difference errs by
  :math:`C t^4 |L|`, :math:`C \\approx 2\\cdot10^2` (measured at
  :math:`t = 10^{-2}` on these meshes).
- Round-off: :math:`(5/4)\\,R|L|/t` with :math:`R \\approx 3\\cdot10^{-16}`
  (a few ulp of the loss).
- The step :math:`t^* = (R/4C)^{1/5} \\approx 2\\cdot10^{-4}` balances the two
  and leaves an error near :math:`2\\cdot10^{-12}|L|`. The gate is
  :math:`10^{-9}|L|`: 500 times that, and 8 orders under what a missing or
  transposed term gives (the transport term alone is of order |L|).
- The error is normalized by :math:`|L|`, not by the directional derivative,
  which a direction nearly orthogonal to the gradient can make arbitrarily
  small.
- Points keep a barycentric coordinate of at least 0.15, and the largest
  displacement of a point is :math:`2 t^* \\ell`, so no point leaves its element.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem import _probe
from gfem import measurements as ms
from gfem._engine.fields import dof_shape
from gfem._field import ReducedFields

jax.config.update("jax_enable_x64", True)

STEP = 2e-4  # t*, in cell sizes (derivation in the module docstring)
GATE = 1e-9  # of |L| (derivation in the module docstring)
CELL = 1e-3  # m
SUPPORT = ("lower", "upper")
QUANTITY = {"hcurl": ("E", "V/m"), "hdiv": ("B", "T")}


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    """A jittered sheet line, 4 x 2 x 2 mm in 2 x 2 x 2 cells, with its interface."""
    nodes, tets, vols, tris, surfs = sm.sheet_line(4.0, 2.0, 2.0, (2, 2, 1))
    rng = np.random.default_rng(0)
    nodes = nodes + 0.12 * rng.uniform(-1, 1, nodes.shape)
    path = sm.write_msh22(
        tmp_path_factory.mktemp("vector_nodes") / "m.msh",
        (nodes, tets, vols, tris, surfs),
    )
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def make_field(mesh, space="hcurl", order=1, seed=1):
    width, _ = dof_shape(mesh, SUPPORT, (), space, order)
    rng = np.random.default_rng(seed)
    c = rng.standard_normal(width) + 1j * rng.standard_normal(width)
    quantity, unit = QUANTITY[space]
    return gfem.Field(
        coefficients=c,
        mesh=mesh,
        quantity=quantity,
        unit=unit,
        space=space,
        order=order,
        support=SUPPORT,
        omega=2 * np.pi * 1e9,
    )


def interior_points(mesh, n_points=12, margin=0.15, seed=2):
    """Points inside random tetrahedra with every barycentric coordinate >= margin."""
    rng = np.random.default_rng(seed)
    nodes = np.asarray(mesh.nodes)
    tets = np.asarray(mesh.tetrahedra)
    pick = rng.choice(len(tets), n_points, replace=False)
    lam = rng.dirichlet(np.ones(4), n_points)
    lam = margin + (1 - 4 * margin) * lam
    return np.einsum("pa,pak->pk", lam, nodes[tets[pick]]), pick, lam


def real_loss(v):
    """A real, nonlinear function of complex reads: Re(conj(w) v) + 0.3 |v|^2."""
    v = v if v.ndim > 1 else v[:, None]
    w = np.random.default_rng(11).standard_normal((v.shape[0], 3)) * (1 + 0.5j)
    return jnp.sum(jnp.real(jnp.conj(w[:, : v.shape[1]]) * v)) + 0.3 * jnp.sum(
        jnp.abs(v) ** 2
    )


def fourth_order(f, t):
    return (8 * (f(t) - f(-t)) - (f(2 * t) - f(-2 * t))) / (12 * t)


def assert_matches(loss, x0, seed=7):
    """The gradient of ``loss`` at ``x0`` against differences, along one direction."""
    x0 = np.asarray(x0, float)
    u = CELL * np.random.default_rng(seed).uniform(-1, 1, x0.shape)
    value = float(loss(jnp.asarray(x0)))
    gradient = np.asarray(jax.grad(loss)(jnp.asarray(x0)))
    difference = fourth_order(lambda s: float(loss(jnp.asarray(x0 + s * u))), STEP)
    assert abs(difference - np.sum(gradient * u)) <= GATE * abs(value)


def euler_loss(mesh, field, points):
    def loss(nodes):
        moved = dataclasses.replace(field, mesh=mesh.with_nodes(nodes))
        return real_loss(moved.at(points))

    return loss


def lagrange_loss(mesh, field, tets, lam):
    layout = _probe.layout(field)
    located = _probe.engine().Located(tets, lam)

    def loss(nodes):
        values = _probe.evaluate(
            field.coefficients[None], mesh.with_nodes(nodes), layout, located
        )
        return real_loss(values[0])

    return loss


CASES = [
    ("hcurl", 1),
    ("hcurl", 2),
    ("hcurl", 3),
    ("hdiv", 0),
    ("hdiv", 1),
    ("hdiv", 2),
]


@pytest.mark.parametrize(("space", "order"), CASES)
def test_a_fixed_point_read_differentiates_by_the_nodes(mesh, space, order):
    field = make_field(mesh, space, order)
    points, _, _ = interior_points(mesh)
    assert_matches(euler_loss(mesh, field, points), mesh.nodes)


@pytest.mark.parametrize(("space", "order"), CASES)
def test_a_fixed_element_read_differentiates_by_the_nodes(mesh, space, order):
    field = make_field(mesh, space, order)
    _, tets, lam = interior_points(mesh)
    assert_matches(lagrange_loss(mesh, field, tets, lam), mesh.nodes)


@pytest.mark.parametrize("space", ["hcurl", "hdiv"])
def test_a_vector_read_differentiates_by_its_points(mesh, space):
    field = make_field(mesh, space, 2)
    points, _, _ = interior_points(mesh)

    def loss(p):
        return real_loss(field.at(p))

    # the read is a polynomial of the point in its element: the same budget
    assert_matches(loss, points)


@pytest.mark.parametrize("order", [1, 2])
def test_the_flux_density_of_a_field_differentiates_by_the_nodes(mesh, order):
    field = make_field(mesh, "hcurl", order)
    points, _, _ = interior_points(mesh)

    def loss(nodes):
        moved = dataclasses.replace(field, mesh=mesh.with_nodes(nodes))
        return real_loss(moved.b().at(points))

    assert_matches(loss, mesh.nodes)


@pytest.mark.parametrize("kind", ["default", "MA", "MS", "SA"])
@pytest.mark.parametrize("order", [1, 2])
def test_the_layer_energy_of_an_interface_differentiates_by_the_nodes(
    mesh, kind, order
):
    field = make_field(mesh, "hcurl", order)
    geometry = ms._surface_geometry(field, ("sheet",))
    materials = {"lower": gfem.Material(eps_r=4.0), "upper": gfem.Material(eps_r=1.0)}
    c = jnp.stack([field.coefficients, 0.5 * field.coefficients[::-1]])

    def loss(nodes):
        e = ms._layer_energy(
            geometry,
            kind,
            None,
            coefficients=c,
            nodes=nodes,
            materials=materials,
            thickness=jnp.asarray(3e-9),
            eps_l=jnp.asarray(10.0),
        )
        return e[0] + 0.7 * e[1]

    assert_matches(loss, mesh.nodes, seed=5)


@pytest.mark.parametrize("mode", ["euler", "lagrange"])
def test_jit_and_vmap_agree_with_the_eager_gradient(mesh, mode):
    field = make_field(mesh, "hcurl", 2)
    points, tets, lam = interior_points(mesh)
    loss = (
        euler_loss(mesh, field, points)
        if mode == "euler"
        else lagrange_loss(mesh, field, tets, lam)
    )
    rng = np.random.default_rng(3)
    stack = np.asarray(mesh.nodes) + CELL * 1e-2 * rng.uniform(
        -1, 1, (3, *mesh.nodes.shape)
    )
    eager = np.stack([np.asarray(jax.grad(loss)(jnp.asarray(n))) for n in stack])
    jitted = np.stack(
        [np.asarray(jax.jit(jax.grad(loss))(jnp.asarray(n))) for n in stack]
    )
    batched = np.asarray(jax.vmap(jax.grad(loss))(jnp.asarray(stack)))
    # The host kernel runs on the same inputs in all three; only the jnp
    # arithmetic around it (the loss, the cotangent sums) is compiled or
    # batched differently, a few ulp (1e-16) per operation: 1e-13 of the
    # largest entry leaves three orders for the sums.
    scale = np.max(np.abs(eager))
    assert np.max(np.abs(jitted - eager)) <= 1e-13 * scale
    assert np.max(np.abs(batched - eager)) <= 1e-13 * scale


# --- refusals ---------------------------------------------------------------------


def kernel(mesh, space="hcurl", *, eulerian=True, comm=None, reduced=False):
    field = make_field(mesh, space, 1)
    return _probe._PointKernel(
        mesh._topology,
        _probe.layout(field),
        (1, 3),
        np.dtype(complex),
        None,
        comm=comm,
        eulerian=eulerian,
        reduced=reduced,
    )


def test_a_vector_read_by_nodes_and_points_is_allowed_on_one_process(mesh):
    for space in ("hcurl", "hdiv"):
        assert kernel(mesh, space).unsupported("nodes") is None
        assert kernel(mesh, space).unsupported("points") is None
        assert kernel(mesh, space, eulerian=False).unsupported("nodes") is None


def test_ranks_refuse_vector_node_and_point_reads(mesh):
    k = kernel(mesh, comm=object())
    assert "ranks" in k.unsupported("nodes")
    assert "ranks" in k.unsupported("points")


def test_a_curved_mesh_refuses_vector_node_reads(mesh):
    topology = mesh._topology
    curved = dataclasses.replace(topology, volume_midnodes=np.zeros((1, 6), int))
    k = _probe._PointKernel(
        curved,
        _probe.layout(make_field(mesh)),
        (1, 3),
        np.dtype(complex),
        None,
        eulerian=True,
    )
    assert "curved" in k.unsupported("nodes")
    assert k.unsupported("points") is None


def test_a_two_dimensional_mesh_refuses_vector_reads(mesh):
    two_d = dataclasses.replace(mesh._topology, dim=2)
    k = _probe._PointKernel(
        two_d,
        _probe.layout(make_field(mesh)),
        (1, 3),
        np.dtype(complex),
        None,
        eulerian=True,
    )
    assert "2D" in k.unsupported("nodes")
    assert "2D" in k.unsupported("points")


def test_l2_reads_refuse_nodes_and_points(mesh):
    layout = dataclasses.replace(_probe.layout(make_field(mesh)), space="l2", order=0)
    k = _probe._PointKernel(
        mesh._topology,
        layout,
        (1, 1),
        np.dtype(float),
        None,
        eulerian=True,
    )
    assert "L2" in k.unsupported("nodes")
    assert "L2" in k.unsupported("points")


def test_a_fixed_element_read_of_an_h1_field_refuses_nodes(mesh):
    width, _ = dof_shape(mesh, SUPPORT, (), "h1", 1)
    field = dataclasses.replace(
        make_field(mesh),
        coefficients=np.ones(width),
        space="h1",
        order=1,
        quantity="V",
        unit="V",
    )
    _, tets, lam = interior_points(mesh)
    layout = _probe.layout(field)
    located = _probe.engine().Located(tets, lam)

    def loss(nodes):
        values = _probe.evaluate(
            field.coefficients[None], mesh.with_nodes(nodes), layout, located
        )
        return jnp.sum(values)

    with pytest.raises(gfem.NonDifferentiableError, match="H1"):
        jax.grad(loss)(jnp.asarray(mesh.nodes))


def reduced_member(mesh):
    full = make_field(mesh)
    rng = np.random.default_rng(4)
    basis = rng.standard_normal((full.coefficients.shape[0], 2))
    coordinates = rng.standard_normal((1, 2)) + 1j * rng.standard_normal((1, 2))
    return ReducedFields(
        basis=basis,
        coordinates=coordinates,
        omega=np.array([2 * np.pi * 1e9]),
        mesh=mesh,
        quantity="E",
        unit="V/m",
        space="hcurl",
        order=1,
        support=SUPPORT,
    )[0]


def test_a_reduced_field_refuses_nodes_and_keeps_its_points(mesh):
    field = reduced_member(mesh)
    assert "adaptive sweep" in kernel(mesh, reduced=True).unsupported("nodes")
    assert kernel(mesh, reduced=True).unsupported("points") is None
    points, _, _ = interior_points(mesh)

    def by_nodes(nodes):
        moved = dataclasses.replace(field, mesh=mesh.with_nodes(nodes))
        return real_loss(moved.at(points))

    with pytest.raises(gfem.NonDifferentiableError, match="adaptive sweep"):
        jax.grad(by_nodes)(jnp.asarray(mesh.nodes))
    # the points stay allowed: the read at fixed coefficients is exact
    assert_matches(lambda p: real_loss(field.at(p)), points)


def test_the_flux_density_of_a_reduced_field_refuses_nodes_too(mesh):
    # b() keeps the frozen-basis marker: its coefficients are as frozen as E's
    field = reduced_member(mesh)
    points, _, _ = interior_points(mesh)

    def by_nodes(nodes):
        moved = dataclasses.replace(field, mesh=mesh.with_nodes(nodes))
        return real_loss(moved.b().at(points))

    with pytest.raises(gfem.NonDifferentiableError, match="adaptive sweep"):
        jax.grad(by_nodes)(jnp.asarray(mesh.nodes))
