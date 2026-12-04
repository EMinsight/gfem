r"""Line and surface currents: validation, load quadrature and placement.

The load of a current is checked against a field it integrates exactly. A
quadratic vector field is set on the Nedelec space of order 3, which holds
it, so :math:`\int J\cdot E` of a line or a patch is a polynomial integral a
Gauss rule over the whole source gives to round-off, whatever the source's
position against the mesh. The load of every case reads that integral; a
piece counted twice (a line along an edge, a patch in a face plane) or
dropped changes it by a whole piece.

Tolerance of those checks: the load is a sum of ``Q`` terms (``Q`` a few
hundred) of size up to the integral's scale, each good to a few ``eps``, and
the barycentric coordinates of a piece come from a 3 x 3 solve with a
condition number of a few: ``RTOL = 1e-12`` is about 1e4 ``eps`` of the sum,
over two decades above the measured 7e-15 at most.
"""

from __future__ import annotations

import free_space_cases as fsc
import jax
import ngsolve as ngs
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._engine import dipoles
from gfem._engine.fields import fe_space
from gfem._engine.probe import Layout, locate

UM = 1e-6
ORDER = 3
#: Relative round-off of a load against the exact polynomial integral.
RTOL = 1e-12


@pytest.fixture(scope="module")
def cube(tmp_path_factory):
    """The unit cube in um, h = 0.25 um, one region "air", no layer."""
    edges = tuple(np.linspace(0.0, 1.0, 5) for _ in range(3))
    mesh = sm.structured(edges, lambda _: "air", lambda _: "")
    path = sm.write_msh22(tmp_path_factory.mktemp("cube") / "cube.msh", mesh)
    return gfem.Mesh.from_gmsh(path)


def _setup(mesh):
    layout = Layout(("air",), (), "hcurl", ORDER)
    built, fes, _ = fe_space(mesh, layout.support, layout.excluded, "hcurl", ORDER)
    model = gfem.Model(mesh, materials={"air": gfem.Material()})
    return layout, built, fes, model


#: E (V/m) as a quadratic polynomial of the position in um: one row per
#: component of ``(1, x, y, z, x^2, y^2, z^2, xy, yz, zx)``.
COEFFICIENTS = np.array(
    [
        [0.3, 1.1, -0.7, 0.4, 0.9, -0.5, 0.2, 0.6, -0.3, 0.8],
        [-0.2, 0.5, 0.9, -1.3, 0.4, 0.7, -0.6, -0.8, 0.5, 0.1],
        [0.7, -0.9, 0.3, 1.2, -0.4, 0.2, 0.6, 0.3, 0.9, -0.7],
    ]
)


def _monomials(r_um):
    x, y, z = np.asarray(r_um, float).T
    return np.stack(
        [np.ones_like(x), x, y, z, x * x, y * y, z * z, x * y, y * z, z * x]
    )


def _field(r):
    """E (V/m) at positions ``r`` (m), ``(n, 3)``."""
    return _monomials(np.asarray(r) / UM).T @ COEFFICIENTS.T


def _coefficients(built, fes):
    """The DOFs of the quadratic field on the order-3 space (it is in it)."""
    x, y, z = ngs.x, ngs.y, ngs.z
    mono = [1, x, y, z, x * x, y * y, z * z, x * y, y * z, z * x]
    # engine value = SI value x scale (covariant), in the engine's coordinates (um)
    components = [
        sum(float(c) * m for c, m in zip(row, mono, strict=True)) * built.scale
        for row in COEFFICIENTS
    ]
    gf = ngs.GridFunction(fes)
    gf.Set(ngs.CF(tuple(components)))
    return np.asarray(gf.vec.FV().NumPy()).copy()


def _loads(model, layout, fes, sources):
    return dipoles.point_loads(model, sources, layout, fes, [fsc.F0])


def _gauss(n):
    xi, w = np.polynomial.legendre.leggauss(n)
    return (xi + 1) / 2, w / 2


def _line_integral(source):
    r""":math:`I\int \hat t\cdot E\,dl` by a 3-point rule, exact to degree 5."""
    s, w = _gauss(3)
    r0, r1 = np.asarray(source.start), np.asarray(source.end)
    points = r0 + s[:, None] * (r1 - r0)
    return source.current * np.sum(w * (_field(points) @ (r1 - r0)))


def _patch_integral(source):
    s, w = _gauss(3)
    a, b = (np.asarray(v) for v in source.sides)
    area = np.linalg.norm(np.cross(a, b))
    total = 0.0
    for si, wi in zip(s, w, strict=True):
        for ti, wj in zip(s, w, strict=True):
            r = np.asarray(source.corner) + si * a + ti * b
            total += wi * wj * (_field(r[None])[0] @ np.asarray(source.density))
    return area * total


def _pairing(loads, coefficients, k=0):
    return complex(loads.vectors[:, k].toarray()[:, 0] @ coefficients)


def test_the_setup_field_is_the_quadratic_one(cube):
    # the reference integrals below are those of the field the space holds: its
    # values at a generic point are the polynomial's, to the interpolation's
    # round-off (a few eps times the condition of the element's map)
    layout, built, fes, _ = _setup(cube)
    where = np.array([[0.37, 0.52, 0.61]]) * UM
    probe = dipoles.probe(cube, layout, locate(cube, layout, where))
    got = probe.values(_coefficients(built, fes))[0, 0]
    assert got == pytest.approx(_field(where)[0], rel=1e-11, abs=0)


def _line(name, a, b, current=1.0):
    return gfem.LineCurrent(
        name, start=np.asarray(a) * UM, end=np.asarray(b) * UM, current=current
    )


LINES = {
    # along the z grid edge at (0.25, 0.5): shared by many tetrahedra
    "edge": ((0.25, 0.5, 0.0), (0.25, 0.5, 1.0)),
    "generic angle": ((0.13, 0.21, 0.17), (0.83, 0.77, 0.71)),
    # through the grid vertex (0.5, 0.5, 0.5) at a generic direction
    "vertex": ((0.2, 0.3, 0.4), (0.8, 0.7, 0.6)),
    # in the plane x = 0.5 of a face of the grid
    "face plane": ((0.5, 0.13, 0.2), (0.5, 0.81, 0.77)),
    # along the main diagonal: through vertices, along the Kuhn diagonal edges
    "diagonal": ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
}


@pytest.mark.parametrize("case", list(LINES))
def test_a_line_load_integrates_a_quadratic_field_exactly(cube, case):
    layout, built, fes, model = _setup(cube)
    source = _line("l", *LINES[case], current=0.7 - 0.2j)
    loads = _loads(model, layout, fes, [source])
    got = _pairing(loads, _coefficients(built, fes))
    assert got == pytest.approx(_line_integral(source), rel=RTOL, abs=0)


def _patch(name, corner, a, b, density):
    return gfem.SurfaceCurrent(
        name,
        corner=np.asarray(corner) * UM,
        sides=(np.asarray(a) * UM, np.asarray(b) * UM),
        density=density,
    )


def _tangent(a, b, alpha, beta):
    return tuple(alpha * np.asarray(a) + beta * np.asarray(b))


PATCHES = {
    "generic": ((0.2, 0.15, 0.3), (0.5, 0.1, 0.2), (0.1, 0.6, 0.3)),
    # in the face plane x = 0.5 (shared by two tetrahedra everywhere)
    "face plane": ((0.5, 0.1, 0.1), (0.0, 0.6, 0.1), (0.0, 0.1, 0.7)),
    # in the plane x = 0.25 and along a diagonal plane of the Kuhn split
    "diagonal plane": ((0.1, 0.1, 0.1), (0.8, 0.8, 0.0), (0.0, 0.0, 0.7)),
    # the whole z = 0.5 plane, a face plane across the cube
    "full plane": ((0.0, 0.0, 0.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
}


@pytest.mark.parametrize("case", list(PATCHES))
def test_a_patch_load_integrates_a_quadratic_field_exactly(cube, case):
    layout, built, fes, model = _setup(cube)
    corner, a, b = PATCHES[case]
    source = _patch("s", corner, a, b, _tangent(a, b, 0.8 + 0.1j, -0.3j))
    loads = _loads(model, layout, fes, [source])
    got = _pairing(loads, _coefficients(built, fes))
    assert got == pytest.approx(_patch_integral(source), rel=RTOL, abs=0)


def test_a_patch_in_a_face_plane_counts_once_as_one_shifted_off_it(cube):
    """A coplanar patch is the limit of the same patch moved off the plane.

    The load differs by the field's variation over the shift, to first
    order :math:`\\delta\\,\\partial_n E / E` with :math:`\\delta = 10^{-9} h`
    and :math:`\\partial_n E / E \\lesssim 1/h`: 1e-9, measured 4.5e-9;
    the gate is 1e-6 (the patch sees both neighbours of the face twice if
    counted twice: a relative 1).
    """
    layout, _, fes, model = _setup(cube)
    h = 0.25
    corner, a, b = PATCHES["face plane"]
    density = _tangent(a, b, 0.8, 0.5)
    base = _patch("s", corner, a, b, density)
    reference = _loads(model, layout, fes, [base]).vectors[:, 0].toarray()[:, 0]
    for sign in (1.0, -1.0):
        moved = (corner[0] + sign * 1e-9 * h, *corner[1:])
        shifted = _patch("s", moved, a, b, density)
        got = _loads(model, layout, fes, [shifted]).vectors[:, 0].toarray()[:, 0]
        assert np.linalg.norm(got - reference) <= 1e-6 * np.linalg.norm(reference)


def test_a_current_may_end_on_a_boundary_face(cube):
    layout, built, fes, model = _setup(cube)
    source = _line("feed", (0.4, 0.4, 0.0), (0.4, 0.4, 0.5))
    got = _pairing(_loads(model, layout, fes, [source]), _coefficients(built, fes))
    assert got == pytest.approx(_line_integral(source), rel=RTOL, abs=0)


def test_dipoles_and_currents_share_one_set_of_columns(cube):
    layout, _, fes, model = _setup(cube)
    dipole = gfem.ElectricDipole(
        "d", position=np.array([0.3, 0.4, 0.5]) * UM, moment=(0, 0, 1e-30)
    )
    line = _line("l", *LINES["generic angle"])
    corner, a, b = PATCHES["generic"]
    patch = _patch("s", corner, a, b, _tangent(a, b, 1.0, 0.0))
    alone = _loads(model, layout, fes, [dipole])
    both = _loads(model, layout, fes, [line, dipole, patch])
    assert both.names == ("l", "d", "s")
    # the dipole's column is the same whatever its neighbours
    assert abs(both.vectors[:, 1] - alone.vectors[:, 0]).max() == 0.0
    assert both.current.tolist() == [True, False, True]
    # a current's coefficient is the magnetic dipole's, -i mu_0 L omega; the
    # electric dipole's is mu_0 L omega^2
    omega = 2 * np.pi * fsc.F0
    c = both.coefficients(omega)
    assert c[0] / (-1j * omega) == pytest.approx(c[2] / (-1j * omega), rel=1e-15, abs=0)
    assert c[1] / omega**2 == pytest.approx(c[0] / (-1j * omega), rel=1e-15, abs=0)


# --- validation ---------------------------------------------------------------------


def test_a_line_refuses_a_zero_length_or_a_non_finite_value():
    with pytest.raises(ValueError, match="end must differ from start"):
        gfem.LineCurrent("a", start=(0, 0, 0), end=(0, 0, 0), current=1)
    with pytest.raises(ValueError, match="finite"):
        gfem.LineCurrent("a", start=(0, 0, 0), end=(0, 0, np.inf), current=1)
    with pytest.raises(ValueError, match="finite"):
        gfem.LineCurrent("a", start=(0, 0, 0), end=(0, 0, 1), current=np.nan)
    with pytest.raises(ValueError, match="3 coordinates"):
        gfem.LineCurrent("a", start=(0, 0), end=(0, 0, 1), current=1)
    with pytest.raises(TypeError, match="name"):
        gfem.LineCurrent("", start=(0, 0, 0), end=(0, 0, 1), current=1)


def test_a_surface_refuses_parallel_sides_and_a_normal_density():
    ok = {"corner": (0, 0, 0), "sides": ((1, 0, 0), (0, 1, 0))}
    with pytest.raises(ValueError, match="parallelogram"):
        gfem.SurfaceCurrent(
            "s", corner=(0, 0, 0), sides=((1, 0, 0), (2, 0, 0)), density=(1, 0, 0)
        )
    with pytest.raises(ValueError, match="two 3-vectors"):
        gfem.SurfaceCurrent(
            "s", corner=(0, 0, 0), sides=((1, 0, 0),), density=(1, 0, 0)
        )
    with pytest.raises(ValueError, match="tangent"):
        gfem.SurfaceCurrent("s", **ok, density=(0, 0, 1))
    with pytest.raises(ValueError, match="imaginary part"):
        gfem.SurfaceCurrent("s", **ok, density=(1, 0, 1e-3j))
    with pytest.raises(ValueError, match="finite"):
        gfem.SurfaceCurrent("s", **ok, density=(np.nan, 0, 0))
    # a normal component under 1e-9 of |K| is round-off of the angle
    gfem.SurfaceCurrent("s", **ok, density=(1, 0, 1e-12))


def test_a_traced_parameter_is_refused():
    # the sides turn the patch out of the tangent plane of a fixed density
    def build(x):
        return gfem.SurfaceCurrent(
            "a",
            corner=(0, 0, 0),
            sides=((x, 0, 0), (0, 1, 0)),
            density=(1, 0, 0),
        )

    with pytest.raises(gfem.NonDifferentiableError):
        jax.grad(lambda x: build(x) and 0.0)(1.0)


def test_an_adaptive_sweep_refuses_a_traced_current():
    def build(z):
        line = gfem.LineCurrent("a", start=(0, 0, 0), end=(0, 0, 1), current=z)
        return gfem.Driven(fsc.F0, sources=line, sweep="adaptive")

    with pytest.raises(NotImplementedError, match="adaptive sweep"):
        jax.grad(lambda z: build(z) and 0.0, holomorphic=True)(1.0 + 0j)

    def sheet(x):
        patch = gfem.SurfaceCurrent(
            "s",
            corner=(x, 0, 0),
            sides=((1, 0, 0), (0, 1, 0)),
            density=(1, 0, 0),
        )
        return gfem.Driven(fsc.F0, sources=patch, sweep="adaptive")

    with pytest.raises(NotImplementedError, match="adaptive sweep"):
        jax.grad(lambda x: sheet(x) and 0.0)(1.0)


def test_a_current_is_a_driven_source_with_its_own_message():
    line = _line("l", (0.1, 0.1, 0.1), (0.1, 0.1, 0.2))
    problem = gfem.Driven(fsc.F0, sources=line)
    assert problem.sources == (line,)
    with pytest.raises(TypeError, match="LineCurrent, SurfaceCurrent"):
        gfem.Driven(fsc.F0, sources=object())


def test_a_job_with_currents_round_trips(cube, tmp_path):
    line = _line("l", (0.1, 0.1, 0.1), (0.1, 0.1, 0.2), current=2 - 1j)
    patch = _patch("s", (0.1, 0.1, 0.1), (0.2, 0, 0), (0, 0.3, 0), (1, -2j, 0))
    model = gfem.Model(cube, materials={"air": gfem.Material()})
    problem = gfem.Driven(fsc.F0, sources=(line, patch))
    path = gfem.Job(model, problem).to_json(tmp_path / "job.json")
    assert gfem.Job.from_json(path).problem.sources == (line, patch)


# --- placement ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    return gfem.Mesh.from_gmsh(
        fsc.dipole_box(tmp_path_factory.mktemp("box") / "box.msh")
    )


def _solve_error(mesh, source, **materials):
    mats = {"air": gfem.Material(), "pml": gfem.Material()} | materials
    model = gfem.Model(mesh, materials=mats, pml=gfem.PML("pml"))
    options = gfem.SolverOptions(order=1, linear_solver="direct")
    with pytest.raises(ValueError) as err:
        gfem.solve(model, gfem.Driven(fsc.F0, sources=source), options=options)
    return str(err.value)


def test_a_current_leaving_the_domain_is_refused(box):
    source = _line("l", (0.5, 0.5, 0.5), (0.5, 0.5, 2.0))
    assert "inside the solve domain over only" in _solve_error(box, source)
    patch = _patch("s", (0.5, 0.5, 0.5), (2.0, 0, 0), (0, 0.2, 0), (1, 0, 0))
    assert "inside the solve domain over only" in _solve_error(box, patch)


def test_a_current_in_a_layer_is_refused(box):
    # the layer cells run from 1 to 1.5 um: the line ends in them, inside the mesh
    source = _line("l", (0.5, 0.5, 0.5), (0.5, 0.5, 1.2))
    assert "perfectly matched layer" in _solve_error(box, source)


def test_a_current_in_a_lossy_region_is_refused(box):
    source = _line("l", (0.5, 0.5, 0.4), (0.5, 0.5, 0.6))
    message = _solve_error(box, source, air=gfem.Material(eps_r=2.0, tan_delta=0.1))
    assert "absorbing medium" in message


def test_a_current_has_no_purcell_factor(box):
    model = gfem.Model(
        box,
        materials={"air": gfem.Material(), "pml": gfem.Material()},
        pml=gfem.PML("pml"),
    )
    source = _line("l", (0.5, 0.5, 0.4), (0.5, 0.5, 0.6))
    result = gfem.solve(
        model,
        gfem.Driven(fsc.F0, sources=source),
        options=gfem.SolverOptions(order=1, linear_solver="direct"),
    )
    assert result.emitted_power["l"].shape == (1,)
    with pytest.raises(ValueError, match="no Purcell factor"):
        gfem.purcell_factor(result, "l", model=model)


# --- node-coordinate derivative of the load -----------------------------------

#: Sources of the node-term checks, none with a corner or edge on a face plane
#: of the grid or a piercing point at a vertex (the load is piecewise smooth in
#: the nodes, with a kink when such a coincidence is crossed): at a generic
#: angle, along a grid edge from the middle of one edge to the middle of
#: another (z edges at (0.25, 0.5)), and a patch in the face plane x = 0.5
#: that touches no grid line along its sides.
NODE_LINES = {
    "generic angle": ((0.13, 0.21, 0.17), (0.83, 0.77, 0.71)),
    "along edges": ((0.25, 0.5, 0.375), (0.25, 0.5, 0.875)),
}
NODE_PATCHES = {
    "generic": ((0.21, 0.13, 0.31), (0.47, 0.11, 0.17), (0.11, 0.58, 0.29)),
    "face plane": ((0.5, 0.11, 0.13), (0.0, 0.59, 0.07), (0.0, 0.07, 0.71)),
}
#: Step (m) of the node differences, chosen by convergence on the hardest case,
#: the patch on a face plane (one-sided differences, whose truncation is the
#: largest): its error scales as h^4 above the optimum (3.2e-7 at 5e-10 m, 8e-9
#: at 2e-10 m, the ratio 2.5^4 = 39 of the fourth power) and as 1/h below it
#: (round-off 1.5 eps k / (h f'/f), k <= 1e2 the condition of the sum of a few
#: hundred terms and of the 3 x 3 barycentric solves, h f'/f ~ 1e-4 at a vertex
#: displacement 0.14 h: 3e-8 at 5e-11 m). 2e-10 m sits at the crossing.
NODE_STEP = 2e-10
#: Gate on a derivative against the differences, relative to the largest of
#: the directions' derivatives: 12 times the largest measured error (8.3e-9, the
#: patch on a face plane; 1.2e-9 at a generic angle; 3e-13 along edges, where
#: the load is linear in the sliding nodes).
NODE_RTOL = 1e-7


def _node_source(name):
    if name in NODE_LINES:
        return _line("s", *NODE_LINES[name], current=0.7 - 0.2j)
    corner, a, b = NODE_PATCHES[name]
    return _patch("s", corner, a, b, _tangent(a, b, 0.8 + 0.1j, -0.3j))


def _near(nodes, source):
    s = np.linspace(0.0, 1.0, 21)
    if isinstance(source, gfem.LineCurrent):
        r0, r1 = np.asarray(source.start), np.asarray(source.end)
        points = r0 + s[:, None] * (r1 - r0)
    else:
        a, b = (np.asarray(v) for v in source.sides)
        points = np.array(
            [np.asarray(source.corner) + u * a + v * b for u in s for v in s]
        )
    distance = np.linalg.norm(nodes[:, None] - points[None], axis=2).min(axis=1)
    if isinstance(source, gfem.LineCurrent):
        # the nodes on the line's axis, the whole edges that hold its ends
        t = r1 - r0
        off = nodes - r0 - np.outer((nodes - r0) @ t / (t @ t), t)
        return distance < 0.3 * UM, np.linalg.norm(off, axis=1) < 1e-9
    return distance < 0.3 * UM, distance < 1e-9


def _one_sided(f, nodes, d, h):
    """The mean of the two one-sided fourth-order derivatives along ``d``.

    A source on a face plane has a load with a kink (a first derivative that
    differs on the two sides) where the nodes move it across the face; the
    node gradient is the mean of the two one-sided derivatives, which each are
    of fourth order on the side's smooth load.
    """
    f0 = f(nodes)
    weights = np.array([-25.0, 48.0, -36.0, 16.0, -3.0]) / (12 * h)
    right = weights @ np.array([f0] + [f(nodes + k * h * d) for k in (1, 2, 3, 4)])
    left = -weights @ np.array([f0] + [f(nodes - k * h * d) for k in (1, 2, 3, 4)])
    return (right + left) / 2


def _central(f, nodes, d, h):
    samples = [f(nodes + k * h * d) for k in (-2, -1, 1, 2)]
    return (8 * (samples[2] - samples[1]) - (samples[3] - samples[0])) / (12 * h)


@pytest.mark.parametrize(
    "case",
    [f"line {n}" for n in NODE_LINES] + [f"patch {n}" for n in NODE_PATCHES],
)
def test_the_node_term_of_a_load_is_its_derivative_by_the_nodes(cube, case):
    source = _node_source(case.split(" ", 1)[1])
    omega = 2 * np.pi * fsc.F0
    nodes = np.asarray(cube.nodes)
    rng = np.random.default_rng(3)
    layout, _, fes, model = _setup(cube)
    ndof = fes.ndof
    lam = rng.standard_normal(ndof) + 1j * rng.standard_normal(ndof)
    x = rng.standard_normal(ndof) + 1j * rng.standard_normal(ndof)
    zeros = np.zeros((ndof, 1), complex)

    def pair(index):
        def f(moved):
            mesh = cube.with_nodes(moved)
            layout_now, _, fes_now, model_now = _setup(mesh)
            loads = _loads(model_now, layout_now, fes_now, [source])
            if index == 0:
                return float(np.real(lam @ loads.rhs(omega)[:, 0]))
            return float(loads.emitted_power(omega, x[:, None])[0])

        return f

    base = _loads(model, layout, fes, [source])
    grads = [
        base.nodes(
            cube, layout, omega, adjoint=lam[:, None], solution=zeros, power=np.zeros(1)
        ),
        base.nodes(
            cube, layout, omega, adjoint=zeros, solution=x[:, None], power=np.ones(1)
        ),
    ]
    near, on_source = _near(nodes, source)
    # a node on a wall of the cube slides along it, so that a source on the
    # wall does not leave the mesh
    on_wall = (np.abs(nodes) < 1e-9) | (np.abs(nodes - UM) < 1e-9)
    allowed = np.ones(nodes.shape, bool)
    allowed[on_wall] = False
    if case == "line along edges":
        # a node of the line slides along it: the line stays on the grid edge
        allowed[on_source] = [False, False, True]
    difference = _one_sided if case == "patch face plane" else _central
    errors = []
    for index, grad in enumerate(grads):
        f = pair(index)
        got, want = [], []
        directions = []
        for _ in range(2):
            d = rng.standard_normal(nodes.shape) * allowed * near[:, None]
            directions.append(d / np.linalg.norm(d))
        masked = grad * allowed
        directions.append(masked / np.linalg.norm(masked))
        directions.append(np.tile([0.0, 0.0, 1.0], (len(nodes), 1)))
        if case != "line along edges":
            directions.append(np.tile([0.6, -0.5, 0.62], (len(nodes), 1)))
        for d in directions:
            got.append(float(np.sum(grad * d)))
            want.append(difference(f, nodes, d, NODE_STEP))
        got, want = np.array(got), np.array(want)
        errors.append(np.abs(got - want).max() / np.abs(want).max())
    assert max(errors) <= NODE_RTOL


@pytest.fixture(scope="module")
def sliver(tmp_path_factory):
    """A box of 1500 x 2 x 2 cells, 1 x 1 x 1 um: elements 1/1500 um long in x.

    A source across x spans 1500 elements, so the round-off of the difference
    of two endpoint barycentric values (the slope along the source) is of order
    $1500\\,\\epsilon \\approx 3\\times10^{-13}$, above the $10^{-13}$ an
    absolute slope test takes for parallel.
    """
    edges = (
        np.linspace(0.0, 1.0, 1501),
        np.linspace(0.0, 1.0, 3),
        np.linspace(0.0, 1.0, 3),
    )
    mesh = sm.structured(edges, lambda _: "air", lambda _: "")
    path = sm.write_msh22(tmp_path_factory.mktemp("sliver") / "sliver.msh", mesh)
    return gfem.Mesh.from_gmsh(path)


#: The shares of a source sum to one. Each piece's cut parameters are good to
#: about $1500\,\epsilon$ (the barycentric values scale with the cell count), and a
#: few thousand pieces add up: below $10^{-11}$ in total. The gate is the
#: coverage the code itself requires, $10^{-9}$, two decades above that.
SHARE_ATOL = 1e-9


@pytest.mark.parametrize(
    "source",
    [
        # the plane z = 0.5 is a face plane of the grid; the line crosses 1500 cells of it
        _line("l", (0.0011, 0.13, 0.5), (0.9989, 0.87, 0.5)),
        _patch(
            "s",
            (0.0011, 0.13, 0.5),
            (0.9978, 0.0, 0.0),
            (0.0, 0.74, 0.0),
            (1.0, 0.0, 0.0),
        ),
    ],
    ids=["line", "patch"],
)
def test_a_long_source_in_a_face_plane_is_covered_once(sliver, source):
    layout = Layout(("air",), (), "hcurl", ORDER)
    _, share = dipoles.current_points(sliver, layout, source)
    assert share.sum() == pytest.approx(1.0, rel=0, abs=SHARE_ATOL)
    assert share.min() > 0
