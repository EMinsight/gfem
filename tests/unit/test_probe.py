"""Point probes: `Field.at` evaluates a result field at points."""

import dataclasses
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as const
import structured_meshes as sm
from finite_differences import assert_gradient_matches, assert_keeps_cells
from near_faces import interior_faces, into

import gfem
from gfem._engine import fields as engine_fields
from gfem._engine.probe import Located, locate
from gfem._engine.probe import _settle as settle
from gfem._engine.probe import _tets_of_nodes as tets_of_nodes
from gfem._probe import evaluate, gradient_at, layout

LAYERS = (("oxide", 0.5), ("nitride", 0.25))
MATERIALS = {"oxide": gfem.Material(eps_r=3.9), "nitride": gfem.Material(eps_r=7.5)}


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    path = tmp_path_factory.mktemp("mesh") / "stack.msh"
    sm.write_msh22(path, sm.plate(4.0, 3.0, LAYERS, (2, 2, 1)))
    return gfem.Model(gfem.Mesh.from_gmsh(path), materials=MATERIALS)


@pytest.fixture(scope="module")
def cap(stack):
    problem = gfem.Electrostatic(
        terminals={"top": "top", "mid": "oxide__nitride"}, ground="bottom"
    )
    return gfem.solve(stack, problem, options=gfem.SolverOptions(order=2))


def _random_points(n, z_lo=0.0, z_hi=0.75, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform([0, 0, z_lo], [4.0, 3.0, z_hi], size=(n, 3))
    return p * 1e-6  # m


def test_probe_reads_the_exact_potential_at_points(cap):
    # the potentials are piecewise linear in z: exact in the discrete space
    p = _random_points(40)
    z = p[:, 2] * 1e6
    v = cap.potential["mid"].at(p)
    assert v.shape == (40,)
    expected = np.where(z <= 0.5, z / 0.5, (0.75 - z) / 0.25)
    np.testing.assert_allclose(v, expected, atol=1e-12)


def test_probe_of_one_point_is_a_scalar(cap):
    v = cap.potential["top"].at([2e-6, 1e-6, 0.625e-6])
    assert v.shape == ()
    np.testing.assert_allclose(v, 0.5, atol=1e-12)


# --- vector fields ---------------------------------------------------------------

L, W, H = 10.0, 2.0, 1.0  # mm
EPS = 4.0


@pytest.fixture(scope="module")
def line(tmp_path_factory):
    path = tmp_path_factory.mktemp("line") / "line.msh"
    sm.write_msh22(path, sm.strip_line(L, W, H, (20, 1, 1)))
    mesh = gfem.Mesh.from_gmsh(path, length_unit="mm")
    return gfem.Model(
        mesh,
        materials={"dielectric": gfem.Material(eps_r=EPS)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
    )


@pytest.fixture(scope="module")
def mode(line):
    return gfem.solve(line, gfem.Eigenmode(target=8e9)).e_field(0)


def test_probe_of_a_mode_reads_its_cosine_profile_in_volts_per_metre(mode):
    # E_z = A cos(pi x / L), uniform across the line, 1 J of electric energy
    amplitude = np.sqrt(4 / (const.epsilon_0 * EPS * W * H * L * 1e-9))
    x = np.linspace(0.3, 9.7, 9)
    p = np.stack([x, np.full_like(x, 0.7), np.full_like(x, 0.4)], axis=1) * 1e-3
    e = np.asarray(mode.at(p))
    assert e.shape == (9, 3)
    np.testing.assert_allclose(e[:, :2], 0.0, atol=1e-2 * amplitude)
    sign = np.sign(e[0, 2].real)
    np.testing.assert_allclose(
        sign * e[:, 2], amplitude * np.cos(np.pi * x / L), atol=5e-3 * amplitude
    )
    # uniform across the line: same value at another (y, z)
    q = p.copy()
    q[:, 1:] = [1.9e-3, 0.95e-3]
    np.testing.assert_allclose(mode.at(q)[:, 2], e[:, 2], atol=5e-3 * amplitude)


def test_probe_of_b_reads_the_magnetic_flux_density(mode):
    b = mode.b().at([[2.5e-3, 1e-3, 0.5e-3]])
    assert b.shape == (1, 3)
    # B_y only: the curl of E_z(x) z-hat
    assert abs(b[0, 1]) > 1e3 * max(abs(b[0, 0]), abs(b[0, 2]))


# --- where a field is not defined ------------------------------------------------


def test_probe_outside_the_mesh_raises(cap):
    with pytest.raises(ValueError, match="outside the mesh"):
        cap.potential["top"].at([[2e-6, 1e-6, 2e-6]])


def test_probe_outside_the_support_names_the_region(cap):
    # the "mid" potential restricted to the oxide: the nitride is outside
    field = cap.potential["mid"]
    oxide = gfem.Field(**{**_kwargs(field), "support": ("oxide",)})
    with pytest.raises(ValueError, match="'nitride'"):
        oxide.at([[2e-6, 1e-6, 0.7e-6]])


def test_probe_inside_an_excluded_volume_raises(tmp_path):
    path = tmp_path / "plate.msh"
    layers = (("metal", 0.5), ("oxide", 0.5))
    sm.write_msh22(path, sm.plate(4.0, 3.0, layers, (1, 1, 1)))
    mesh = gfem.Mesh.from_gmsh(path)
    model = gfem.Model(
        mesh,
        materials={"oxide": gfem.Material(eps_r=3.9)},
        excluded=("metal",),
    )
    problem = gfem.Electrostatic(terminals={"t": "top"}, ground="metal__oxide")
    field = gfem.solve(model, problem).potential["t"]
    np.testing.assert_allclose(field.at([2e-6, 1e-6, 0.75e-6]), 0.5, atol=1e-12)
    with pytest.raises(ValueError, match="'metal'"):
        field.at([2e-6, 1e-6, 0.25e-6])


# --- which tetrahedron holds a point ----------------------------------------------


@pytest.fixture(scope="module")
def rough(tmp_path_factory):
    """A field whose normal component jumps at every face: random coefficients."""
    path = tmp_path_factory.mktemp("rough") / "line.msh"
    sm.write_msh22(path, sm.strip_line(3.0, 2.0, 1.0, (6, 4, 4)))
    mesh = gfem.Mesh.from_gmsh(path, length_unit="mm")
    support = ("dielectric",)
    width, _ = engine_fields.dof_shape(mesh, support, (), "hcurl", 2)
    rng = np.random.default_rng(3)
    return gfem.Field(
        coefficients=jnp.asarray(rng.standard_normal(width) + 0j),
        mesh=mesh,
        quantity="E",
        unit="V/m",
        space="hcurl",
        order=2,
        support=support,
        omega=jnp.asarray(1.0),
    )


@pytest.mark.parametrize("delta", [1e-4, 7e-5, 1e-6, 1e-8])
def test_a_point_inside_a_tet_gets_that_tet_in_netgens_band(rough, delta):
    # netgen takes a tet up to 1e-4 outside the point, the neighbour half the time
    pairs, faces = interior_faces(rough.mesh)
    tets = np.concatenate([pairs[:, 0], pairs[:, 1]])
    points, bary = into(rough.mesh, tets, np.concatenate([faces, faces]), delta)
    np.testing.assert_array_equal(
        locate(rough.mesh, layout(rough), points).tetrahedra, tets
    )
    own = evaluate(
        rough.coefficients[None], rough.mesh, layout(rough), Located(tets, bary)
    )[0]
    np.testing.assert_allclose(rough.at(points), own, rtol=1e-10)


def test_a_point_on_a_face_gets_the_largest_tet_holding_it(rough):
    pairs, faces = interior_faces(rough.mesh)
    points, _ = into(rough.mesh, pairs[:, 0], faces, 0.0)
    found = locate(rough.mesh, layout(rough), points)
    np.testing.assert_array_equal(found.tetrahedra, pairs.max(axis=1))


@pytest.mark.parametrize("delta", [3e-11, -3e-11, 5e-10, -5e-10])
def test_a_point_at_round_off_from_a_face_counts_as_on_it(rough, delta):
    # round-off on a sliver reaches 1e-11: within 1e-9 of a face is on it
    pairs, faces = interior_faces(rough.mesh)
    points, _ = into(rough.mesh, pairs[:, 0], faces, delta)
    found = locate(rough.mesh, layout(rough), points)
    np.testing.assert_array_equal(found.tetrahedra, pairs.max(axis=1))


def test_the_node_to_tet_map_is_built_once_per_mesh_topology(rough):
    moved = gfem.Mesh(np.asarray(rough.mesh.nodes) * 1.0, rough.mesh._topology)
    assert tets_of_nodes(moved) is tets_of_nodes(rough.mesh)


class _Topology:
    """A stand-in for a mesh's topology: `_settle` reads its tetrahedra."""


def test_a_flat_tet_beside_a_point_is_skipped():
    # tets 0 and 1 share the face z = 0 under x + y <= 1; tet 2 is flat, in z = 0
    nodes = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1], [1, 1, 0]], float
    )
    topology = _Topology()
    topology.volume_elements = np.array([[0, 1, 2, 3], [0, 1, 2, 4], [1, 2, 5, 0]])
    mesh = types.SimpleNamespace(
        nodes=nodes, tetrahedra=topology.volume_elements, _topology=topology
    )
    point = np.array([[0.25, 0.25, 0.0]])
    support = np.ones(3, bool)
    tets, bary = settle(mesh, support, np.array([0]), point)
    np.testing.assert_array_equal(tets, [1])
    np.testing.assert_allclose(bary @ nodes[[0, 1, 2, 4]], point, atol=1e-15)


@pytest.fixture(scope="module")
def beside_metal(tmp_path_factory):
    """``V = (z - 0.5) / 0.5`` (z in um) above an excluded metal volume."""
    path = tmp_path_factory.mktemp("beside") / "plate.msh"
    sm.write_msh22(
        path, sm.plate(4.0, 3.0, (("metal", 0.5), ("oxide", 0.5)), (3, 3, 1))
    )
    mesh = gfem.Mesh.from_gmsh(path)
    model = gfem.Model(
        mesh, materials={"oxide": gfem.Material(eps_r=3.9)}, excluded=("metal",)
    )
    problem = gfem.Electrostatic(terminals={"t": "top"}, ground="metal__oxide")
    return gfem.solve(model, problem).potential["t"]


def _metal_faces(mesh):
    """``(n, 2)`` tets ``(metal, oxide)`` across the interface, and its faces."""
    pairs, faces = interior_faces(mesh)
    in_metal = np.isin(np.arange(len(mesh.tetrahedra)), mesh.elements("metal"))[pairs]
    across = in_metal[:, 0] != in_metal[:, 1]
    pairs, faces, in_metal = pairs[across], faces[across], in_metal[across]
    metal = np.where(in_metal[:, 0], pairs[:, 0], pairs[:, 1])
    oxide = np.where(in_metal[:, 0], pairs[:, 1], pairs[:, 0])
    return np.stack([metal, oxide], axis=1), faces


@pytest.mark.parametrize("delta", [-1e-10, 0.0, 1e-12, 1e-10, 1e-6, 7e-5, 1e-4])
def test_a_point_on_or_just_above_an_excluded_conductor_has_a_value(
    beside_metal, delta
):
    mesh = beside_metal.mesh
    pairs, faces = _metal_faces(mesh)
    points, _ = into(mesh, pairs[:, 1], faces, delta)
    np.testing.assert_allclose(
        beside_metal.at(points), (points[:, 2] * 1e6 - 0.5) / 0.5, atol=1e-10
    )


@pytest.mark.parametrize("delta", [1e-8, 1e-6, 1e-4])
def test_a_point_just_inside_an_excluded_conductor_raises(beside_metal, delta):
    pairs, faces = _metal_faces(beside_metal.mesh)
    points, _ = into(beside_metal.mesh, pairs[:, 0], faces, delta)
    for point in points:
        with pytest.raises(ValueError, match="'metal'"):
            beside_metal.at(point)


def test_netgens_band_still_accepts_a_point_just_outside_the_mesh(beside_metal):
    # a cell is 0.5 um high: 1e-6 of it above the top plate, where V = 1
    just_above = [1.7e-6, 1.1e-6, (1.0 + 0.5e-6) * 1e-6]
    np.testing.assert_allclose(beside_metal.at(just_above), 1.0, atol=1e-4)
    with pytest.raises(ValueError, match="outside the mesh"):
        beside_metal.at([1.7e-6, 1.1e-6, (1.0 + 0.5e-2) * 1e-6])


# --- JAX ---------------------------------------------------------------------------

IN_LINE = (
    np.array([[2.5, 1.0, 0.5], [7.5, 0.3, 0.2], [1.1, 1.7, 0.9], [5.2, 0.5, 0.6]])
    * 1e-3
)


def test_probe_backward_is_the_transpose_of_the_forward(mode):
    # the probe is linear in the coefficients: <vjp(w), c> = <w, at(c)>
    rng = np.random.default_rng(5)
    shape = mode.coefficients.shape
    c = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    w = rng.standard_normal((4, 3)) + 1j * rng.standard_normal((4, 3))

    def f(coefficients):
        return gfem.Field(**{**_kwargs(mode), "coefficients": coefficients}).at(IN_LINE)

    values, pullback = jax.vjp(f, jnp.asarray(c))
    (g,) = pullback(jnp.asarray(w))
    np.testing.assert_allclose(jnp.sum(g * c), jnp.sum(w * values), rtol=1e-12)


def test_probe_runs_under_jit_and_vmap(mode):
    p = jnp.asarray(IN_LINE)
    eager = mode.at(p)
    np.testing.assert_allclose(jax.jit(lambda f: f.at(p))(mode), eager, rtol=1e-14)
    # traced points: located inside the host callback
    np.testing.assert_allclose(jax.jit(mode.at)(p), eager, rtol=1e-14)
    stacked = jax.vmap(mode.at)(p[:, None, :])
    np.testing.assert_allclose(stacked[:, 0], eager, rtol=1e-14)


def test_a_vector_probe_of_fixed_coefficients_has_node_and_point_gradients(mode):
    # the coefficients are held (a field built by hand, no solve), so the nodes'
    # and the points' derivatives are the read's own; the transport of the value
    # with its element makes them nonzero (checked against differences in
    # test_probe_vector_nodes)
    p = jnp.asarray(IN_LINE)
    topology = mode.mesh._topology

    def moved(nodes):
        field = gfem.Field(**{**_kwargs(mode), "mesh": gfem.Mesh(nodes, topology)})
        return jnp.abs(field.at(p)).sum()

    nodes = jax.grad(moved)(mode.mesh.nodes)
    assert np.isfinite(np.asarray(nodes)).all()
    assert np.asarray(nodes).any()
    points = jax.grad(lambda q: jnp.abs(mode.at(q)).sum())(p)
    assert np.isfinite(np.asarray(points)).all()
    # stop_gradient is still the opt-out
    g = jax.grad(lambda q: jnp.abs(mode.at(jax.lax.stop_gradient(q))).sum())(p)
    assert not np.asarray(g).any()


def test_a_3d_h1_reading_has_a_node_derivative_at_a_fixed_point(cap):
    """A stretch of z moves the layers under the point: ``-u . grad f`` of the value."""
    field = cap.potential["mid"]
    topology = field.mesh._topology
    nodes = jnp.asarray(field.mesh.nodes)
    # in the oxide, at (0.15, 0.73, 0.6) of its Kuhn cell: 0.13 or more from the
    # diagonal faces, which a stretch of 2e-3 moves by about 1e-3 of the cell
    point = jnp.asarray([2.3e-6, 1.1e-6, 0.3e-6])

    def moved(s):
        scaled = nodes * jnp.asarray([1.0, 1.0, s])
        mesh = gfem.Mesh(scaled, topology)
        return field.__class__(**{**_kwargs(field), "mesh": mesh}).at(point)

    got = float(jax.grad(lambda s: moved(s).real)(1.0))
    # fourth-order difference at h = 1e-3: the reading is a P1 function of z / s,
    # truncation 4 h^4 = 4e-12 relative, round-off 1.5 * 1e-16 / h = 1.5e-13
    h = 1e-3
    f = [float(moved(1.0 + k * h).real) for k in (-2, -1, 1, 2)]
    difference = (8 * (f[2] - f[1]) - (f[3] - f[0])) / (12 * h)
    assert difference != 0
    assert got == pytest.approx(difference, rel=1e-8)


def test_a_p2_vector_reading_has_a_node_derivative_at_a_fixed_point(tmp_path):
    """The displacement of a 3D mode (P2, three components): ``-u . grad f`` too."""
    import mechanical_cases as mc

    mesh = mc.box(tmp_path / "box.msh", (1.0, 1.0, 1.0), 2)
    model = gfem.Model(mesh, materials={"body": mc.material()})
    problem = gfem.MechanicalEigenmode(3.2e9, clamped=mc.ROLLERS)
    result = gfem.solve(model, problem, options=gfem.SolverOptions(order=2))
    fields = [result.displacement(0)[axis] for axis in "xyz"]
    topology = fields[0].mesh._topology
    nodes = jnp.asarray(fields[0].mesh.nodes)
    # (0.31, 0.17, 0.12) um in the cells of 0.5 um: the fractional coordinates
    # 0.62 > 0.34 > 0.24 sit 0.10 cell = 0.05 um from the nearest face of the Kuhn
    # grid, which a stretch of z by 2e-3 moves by 1.2e-4 um at most
    point = jnp.asarray([0.31e-6, 0.17e-6, 0.12e-6])

    def moved(s):
        mesh = gfem.Mesh(nodes * jnp.asarray([1.0, 1.0, s]), topology)
        return jnp.stack(
            [f.__class__(**{**_kwargs(f), "mesh": mesh}).at(point).real for f in fields]
        )

    got = np.asarray(jax.jacrev(moved)(1.0))
    # fourth-order difference at h = 1e-3 of the P2 reading, a quadratic in z / s:
    # truncation h^4 f^(5) / 30 is at most 12 h^4 = 1.2e-11 relative to the s^-2
    # term, round-off 1.5 * 1e-15 / h = 1.5e-12 relative to the reading (a sum of
    # ten terms, each good to 1e-16); the gate 1e-8 sits far above both
    h = 1e-3
    f = np.array([np.asarray(moved(1.0 + k * h)) for k in (-2, -1, 1, 2)])
    difference = (8 * (f[2] - f[1]) - (f[3] - f[0])) / (12 * h)
    assert np.abs(difference).max() > 0
    np.testing.assert_allclose(
        got, difference, rtol=0, atol=1e-8 * np.abs(difference).max()
    )


def _kwargs(field):
    return {f.name: getattr(field, f.name) for f in dataclasses.fields(field)}


# --- the curl jet: the gradient of a curl by a reference-coordinate stencil ----------


def _fitted_curl(probed, gf, k, rng):
    """Curl and its gradient at point k from a polynomial fit of the element's curl.

    The curl of a field of the space is a polynomial of degree ``order - 1`` in
    its element: fit that degree, as a Legendre series in the reference
    coordinates (conditioned like the orthogonal basis, not the monomials), to
    ``4 n`` curls at random points of the element, and differentiate the
    series at the point. The fit shares no step or stencil with
    `Probe.curl_jet`.
    """
    import itertools

    import ngsolve as ngs
    from numpy.polynomial import legendre

    degree = probed.layout.order - 1
    exps = [
        e for e in itertools.product(range(degree + 1), repeat=3) if sum(e) <= degree
    ]
    n_fit = 4 * len(exps)
    cell = np.repeat(probed._mips[k : k + 1], n_fit)
    ref = rng.dirichlet(np.ones(4), n_fit)[:, :3]
    cell["x"], cell["y"], cell["z"] = ref[:, 0], ref[:, 1], ref[:, 2]
    coord = ngs.CF((ngs.x, ngs.y, ngs.z))
    curls = np.asarray(ngs.curl(gf)(cell)).reshape(n_fit, 3)
    # the element's affine map x = x0 + J xi, from the samples
    affine = np.linalg.lstsq(
        np.c_[np.ones(n_fit), ref],
        np.asarray(coord(cell)).reshape(n_fit, 3),
        rcond=None,
    )[0]
    jacobian = affine[1:].T  # (3 coordinates, 3 reference axes)

    def series(t, derivative):
        """L_n (or L_n') at ``t = 2 xi - 1``, n = 0..degree, ``(n_fit, degree + 1)``."""
        out = []
        for n in range(degree + 1):
            poly = legendre.Legendre.basis(n)
            out.append((poly.deriv() if derivative else poly)(t))
        return np.stack(out, axis=-1)

    def basis(xi, axis=None):
        t = 2 * np.atleast_2d(xi) - 1
        parts = [series(t[:, j], axis == j) for j in range(3)]
        columns = [parts[0][:, a] * parts[1][:, b] * parts[2][:, c] for a, b, c in exps]
        return np.stack(columns, axis=1) * (2 if axis is not None else 1)

    coef = np.linalg.lstsq(basis(ref), curls, rcond=None)[0]
    xi0 = np.array([probed._mips[name][k] for name in "xyz"])
    value = basis(xi0)[0] @ coef
    d_xi = np.stack([basis(xi0, axis=j)[0] @ coef for j in range(3)], axis=1)
    grad = d_xi @ np.linalg.inv(jacobian)
    scale = probed._built.scale
    unit = probed.factor / scale
    return value * unit, grad * unit / scale


def _curl_jet_error(stack, p):
    """Worst relative error of `Probe.curl_jet` on a random field of order ``p``."""
    import ngsolve as ngs

    from gfem._engine.probe import Layout, probe

    mesh = stack.mesh
    lay = Layout(support=tuple(MATERIALS), excluded=(), space="hcurl", order=p)
    rng = np.random.default_rng(p)
    # interior points and, as the stencil leaves the element there, mesh vertices
    points = np.vstack([_random_points(3, seed=p), np.asarray(mesh.nodes)[[0, 13, 26]]])
    probed = probe(mesh, lay, locate(mesh, lay, points))
    gf = ngs.GridFunction(probed._fes)
    gf.vec.FV().NumPy()[:] = rng.standard_normal(probed.ndof)
    values, grads = probed.curl_jet(np.asarray(gf.vec.FV().NumPy()))
    worst = 0.0
    for k in range(len(points)):
        want, want_grad = _fitted_curl(probed, gf, k, rng)
        # the gradient is measured against its own size plus the curl over
        # the mesh's 1 um: at order 1 the curl is constant and its gradient 0
        size = np.abs(want_grad).max() + np.abs(want).max() / 1e-6
        worst = max(
            worst,
            np.abs(values[k] - want).max() / np.abs(want).max(),
            np.abs(grads[k] - want_grad).max() / size,
        )
    return worst


# The stencil is exact for the polynomial curl, so the error is round-off: the
# curl's values (about eps relative) divided by the stencil spacing 1/(4 s) and
# multiplied by its weights, which grow with the pair count s, plus the fit's
# own conditioning. Measured 2e-16 (order 1) rising to 1e-11 (order 8),
# 7e-9 (order 11) and 3e-7 (order 12); the 1e-6 gate is that of the gradients
# the jet feeds.
CURL_JET_GATE = 1e-6


@pytest.mark.parametrize(
    "order",
    [
        *range(1, 9),
        *(pytest.param(p, marks=pytest.mark.reference) for p in range(9, 13)),
    ],
)
def test_the_curl_jet_is_the_exact_gradient_of_the_polynomial_curl(stack, order):
    assert _curl_jet_error(stack, order) < CURL_JET_GATE


# --- traced points ----------------------------------------------------------------


def _random_potential(stack, order, seed):
    """A potential of ``order`` with random coefficients (solved ones: linear in z)."""
    problem = gfem.Electrostatic(
        terminals={"top": "top", "mid": "oxide__nitride"}, ground="bottom"
    )
    solved = gfem.solve(stack, problem, options=gfem.SolverOptions(order=order))
    field = solved.potential["mid"]
    c = np.random.default_rng(seed).standard_normal(field.coefficients.shape)
    return dataclasses.replace(field, coefficients=jnp.asarray(c))


@pytest.mark.parametrize("reading", ["at", "gradient_at"])
def test_traced_points_of_an_h1_reading_match_a_difference(stack, reading):
    """Centroids of 12 tetrahedra, a random linear functional of the readings.

    Inside an element the order-2 field's reading is a quadratic (``at``) or
    linear (``gradient_at``) polynomial of the position, so the fourth-order
    difference has no truncation error and only round-off ``eps |f| / h``
    remains. At ``h = 1e-12`` m with unit coefficients on a micrometre mesh:
    ``at`` has ``|f| ~ 1`` and ``|grad f| ~ 1e6`` V/m, noise
    ``1e-16 / 1e-12 = 1e-4`` against ``1e6``; ``gradient_at`` has ``|f| ~ 1e6``
    and ``|H| ~ 1e12``, noise ``1e2`` against ``1e12``. Both are about
    ``1e-10`` relative, under the ``1e-6`` gate. The positions ``~1e-6`` m
    have spacing ``2e-22``, ``2e-10`` of the step.
    """
    field = _random_potential(stack, 2, seed=3)
    mesh = field.mesh
    tets = np.random.default_rng(4).choice(len(mesh.tetrahedra), 12, replace=False)
    centroids = np.asarray(mesh.nodes)[np.asarray(mesh.tetrahedra)[tets]].mean(axis=1)
    rng = np.random.default_rng(5)
    weights = jnp.asarray(rng.standard_normal((12, 1 if reading == "at" else 3)))
    read = field.at if reading == "at" else (lambda q: gradient_at(field, q))

    def objective(q):
        return jnp.sum(weights * read(q.reshape(-1, 3)).reshape(12, -1))

    p = jnp.asarray(centroids.ravel())
    step = 1e-12
    directions = [rng.standard_normal(p.shape) for _ in range(2)]
    directions = [d / np.linalg.norm(d) for d in directions]
    for d in directions:
        assert_keeps_cells(field, lambda q: q.reshape(-1, 3), np.asarray(p), d, step)
    assert_gradient_matches(objective, p, directions, step=step)


def test_traced_points_of_an_order_1_gradient_reading_have_no_derivative(stack):
    """The Hessian of a P1 field is zero, and so is the cotangent of the points."""
    field = _random_potential(stack, 1, seed=6)
    p = jnp.asarray(_random_points(5, seed=7))
    grad = jax.grad(lambda q: jnp.sum(gradient_at(field, q) ** 2))(p)
    assert not np.asarray(grad).any()
    # the value reading of the same field is not constant in the points
    assert np.abs(np.asarray(jax.grad(lambda q: jnp.sum(field.at(q)))(p))).max() > 1.0


def test_assert_keeps_cells_names_a_step_across_a_face(cap):
    field = cap.potential["mid"]
    mesh = field.mesh
    corners = np.asarray(mesh.nodes)[np.asarray(mesh.tetrahedra)[0]]
    point = corners.mean(axis=0)
    # toward the first vertex: the step leaves the tetrahedron beyond the vertex
    d = corners[0] - point
    d /= np.linalg.norm(d)
    assert_keeps_cells(field, lambda q: q[None], point, d, 1e-9)
    with pytest.raises(AssertionError, match="step crosses a field-mesh face"):
        assert_keeps_cells(field, lambda q: q[None], point, d, 1e-6)
