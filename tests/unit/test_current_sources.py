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
    def build(x):
        return gfem.LineCurrent("a", start=(0, 0, 0), end=(0, 0, x), current=1)

    with pytest.raises(gfem.NonDifferentiableError):
        jax.grad(lambda x: build(x) and 0.0)(1.0)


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


def test_node_gradients_of_a_current_are_not_available_yet(cube):
    layout, _, fes, model = _setup(cube)
    loads = _loads(model, layout, fes, [_line("l", *LINES["generic angle"])])
    n = fes.ndof
    with pytest.raises(NotImplementedError, match="LineCurrent"):
        loads.nodes(
            cube,
            layout,
            2 * np.pi * fsc.F0,
            adjoint=np.zeros((n, 1), complex),
            solution=np.zeros((n, 1), complex),
            power=np.zeros(1),
        )
