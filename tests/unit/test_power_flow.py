"""`gfem.power_flow`: the net power a solved driven field carries out of a side.

A parallel-plate TEM line with wave ports carries an exact TEM mode, so the
power through any surface equals the network power 1 - |S11|^2 = |S21|^2
to solver precision, whatever the mesh error of the field itself. The line
is structured so that its permittivity step is a plane: on the unstructured
tests/unit/data/parallel_plate.msh the step is a staircase that scatters
into evanescent modes reaching the ports, whose terms absorb that non-modal
power (1 - |S11|^2 - |S21|^2 = 9e-4 there, and power_flow is plane-
independent but 3e-4 off 1 - |S11|^2).
"""

import dataclasses

import jax
import numpy as np
import pytest
import scipy.constants as const
import structured_meshes as sm
from anisotropy import turned

import gfem

LENGTH, WIDTH, HEIGHT = 20.0, 4.0, 2.0  # um, the line along x
CELLS = (8, 1, 1)
F0 = 2.0e12
EPS = (4.0, 9.0)  # before and after the step at mid-length
OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct")
# um: the grid planes x = 2.5, 7.5, 12.5, 15 and two staircases through cells
BEFORE = (2.5, 4.0, 7.5)
AFTER = (12.5, 13.6, 15.0)


@pytest.fixture(scope="module")
def plate_mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("plate") / "plate.msh"
    sm.write_msh22(path, sm.strip_line(LENGTH, WIDTH, HEIGHT, CELLS))
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def _centroids(mesh, region="dielectric"):
    return mesh.nodes[mesh.tetrahedra[mesh.elements(region)]].mean(axis=1)


def _line(mesh, tan_delta=None):
    x = _centroids(mesh)[:, 0]
    fill = {"eps_r": np.where(x < LENGTH / 2 * 1e-6, *EPS)}
    if tan_delta is not None:
        fill["tan_delta"] = tan_delta
    return gfem.Model(
        mesh,
        materials={"dielectric": gfem.MaterialField(**fill)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


def _solve(model):
    problem = gfem.Driven(frequency=F0, excite="p1", keep_fields=True)
    result = gfem.solve(model, problem, options=OPTIONS)
    s = np.asarray(result.s.values)[0]
    return result.e_field(F0), abs(s[0, 0]) ** 2, abs(s[1, 0]) ** 2


@pytest.fixture(scope="module")
def step(plate_mesh):
    model = _line(plate_mesh)
    return model, *_solve(model)


def _below(x_um):
    return lambda c: c[:, 0] < x_um * 1e-6


def test_power_through_a_plane_is_the_network_power(step):
    model, e, s11, s21 = step
    assert 0.03 < s11 < 0.05  # a non-trivial step
    for x in BEFORE:
        p = float(gfem.power_flow(e, _below(x), model=model))
        assert p == pytest.approx(1 - s11, rel=1e-9), x
    for x in AFTER:
        p = float(gfem.power_flow(e, _below(x), model=model))
        assert p == pytest.approx(s21, rel=1e-9), x


def test_superposed_fields_carry_the_power_of_both_incident_waves(plate_mesh):
    # power_flow is quadratic in the field: with incident waves a at the two
    # ports, the net power into the line at port 1 is |a1|^2 - |b1|^2 and
    # out of it at port 2 is |b2|^2 - |a2|^2, b = S a
    model = _line(plate_mesh)
    problem = gfem.Driven(frequency=F0, keep_fields=True)
    result = gfem.solve(model, problem, options=OPTIONS)
    e1, e2 = result.e_field(F0, "p1"), result.e_field(F0, "p2")
    a = np.array([0.6 + 0.2j, -0.3 + 0.7j])
    both = dataclasses.replace(
        e1, coefficients=a[0] * e1.coefficients + a[1] * e2.coefficients
    )
    b = np.asarray(result.s.values)[0] @ a
    into = abs(a[0]) ** 2 - abs(b[0]) ** 2
    assert abs(into) > 0.05
    near_1 = float(gfem.power_flow(both, _below(2.5), model=model))
    near_2 = float(gfem.power_flow(both, _below(15.0), model=model))
    assert near_1 == pytest.approx(into, rel=1e-9)
    assert near_2 == pytest.approx(abs(b[1]) ** 2 - abs(a[1]) ** 2, rel=1e-9)


def test_power_flow_is_the_same_through_every_plane(step):
    model, e, _, _ = step
    p = [float(gfem.power_flow(e, _below(x), model=model)) for x in BEFORE + AFTER]
    assert np.ptp(p) <= 1e-11


def test_power_flow_is_positive_out_of_the_side(step):
    model, e, _, _ = step
    forward = float(gfem.power_flow(e, _below(7.5), model=model))
    backward = float(gfem.power_flow(e, lambda c: c[:, 0] > 7.5e-6, model=model))
    assert forward > 0.9
    assert backward == pytest.approx(-forward, abs=1e-12)


@pytest.fixture(scope="module")
def open_line(tmp_path_factory):
    # a two-layer line with lumped ports and absorbing side walls, a "core"
    # region across both layers for 1 < x < 3 mm
    path = tmp_path_factory.mktemp("open") / "open.msh"
    layers = (("sub", 0.5), ("cover", 0.5))
    raw = sm.strip_line(4.0, 2.0, 1.0, (8, 2, 1), layers=layers, core=(1.0, 3.0))
    sm.write_msh22(path, raw)
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={
            "sub": gfem.Material(eps_r=4.0),
            "cover": gfem.Material(eps_r=2.0),
            "core": gfem.Material(eps_r=3.0),
        },
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top"), gfem.Absorbing("side")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )
    problem = gfem.Driven(frequency=25e9, excite="p1", keep_fields=True)
    options = gfem.SolverOptions(order=2, linear_solver="direct")
    return model, gfem.solve(model, problem, options=options).e_field(25e9)


def test_a_side_and_its_complement_carry_opposite_power(open_line):
    # the absorbing faces on the surface's edge are split once, not dropped
    model, e = open_line
    for x in (1.7e-3, 2.0e-3, 2.5e-3):
        out = float(gfem.power_flow(e, lambda c, x=x: c[:, 0] < x, model=model))
        back = float(gfem.power_flow(e, lambda c, x=x: c[:, 0] >= x, model=model))
        assert abs(out) > 0.01
        assert abs(out + back) <= 1e-12, x


def test_a_region_and_its_predicate_give_the_same_power(open_line):
    model, e = open_line

    def core(c):
        return (c[:, 0] > 1e-3) & (c[:, 0] < 3e-3)

    by_name = float(gfem.power_flow(e, "core", model=model))
    assert by_name < 0  # the core's absorbing walls take power in
    assert float(gfem.power_flow(e, core, model=model)) == by_name
    rest = float(gfem.power_flow(e, ["sub", "cover"], model=model))
    assert float(gfem.power_flow(e, lambda c: ~core(c), model=model)) == rest


def _tetrahedron_rule(n):
    """Collapsed Gauss rule on the unit tetrahedron, exact to degree 2n - 3."""
    t, w = np.polynomial.legendre.leggauss(n)
    t, w = (t + 1) / 2, w / 2
    u, v, s = (a.ravel() for a in np.meshgrid(t, t, t, indexing="ij"))
    weight = np.einsum("i,j,k->ijk", w, w, w).ravel() * (1 - u) ** 2 * (1 - v)
    points = np.stack([u, v * (1 - u), s * (1 - u) * (1 - v)], axis=1)
    return points, weight


def _band_loss(e, mesh, band, loss):
    """``1/2 ∫ E* . G E`` over the band, from point values.

    ``loss`` holds each band element's loss tensor ``G = ω eps0 eps_r
    tan_delta + sigma`` (S/m) in the global frame, ``(n_band, 3, 3)``.
    """
    ref, weight = _tetrahedron_rule(5)  # |E|^2 of order 3: degree 6
    total = 0.0
    tets = mesh.elements("dielectric")
    for g, k in zip(loss, np.flatnonzero(band), strict=True):
        p = mesh.nodes[mesh.tetrahedra[tets[k]]]
        jac = (p[1:] - p[0]).T
        values = np.asarray(e.at(p[0] + ref @ jac.T))
        density = np.einsum("qi,ij,qj->q", values.conj(), g, values).real
        total += abs(np.linalg.det(jac)) * (weight @ density)
    return 0.5 * total


def test_a_lossy_band_absorbs_the_power_between_two_planes(plate_mesh):
    tan_delta = 0.05
    x = _centroids(plate_mesh)[:, 0]
    band = (x > 7.5e-6) & (x < 12.5e-6)
    model = _line(plate_mesh, tan_delta=np.where(band, tan_delta, 0.0))
    e, s11, s21 = _solve(model)
    before = float(gfem.power_flow(e, _below(5.0), model=model))
    after = float(gfem.power_flow(e, _below(15.0), model=model))
    eps_r = np.where(x < LENGTH / 2 * 1e-6, *EPS)[band]
    omega = 2 * np.pi * F0
    loss = (omega * const.epsilon_0 * tan_delta * eps_r)[:, None, None] * np.eye(3)
    absorbed = _band_loss(e, plate_mesh, band, loss)
    assert absorbed > 0.01
    assert before - after == pytest.approx(absorbed, rel=1e-9)
    assert before - after == pytest.approx(1 - s11 - s21, rel=1e-9)


def test_a_lossy_anisotropic_band_absorbs_its_tensor_loss(plate_mesh):
    # a field on axes turned about the line (x stays a principal axis, as
    # the wave ports need), with per-axis loss tangents and conductivities
    # in the band only: the power lost between two planes is the tensor
    # volume loss 1/2 ω ∫ E*.ε''E + 1/2 ∫ E*.sigma E
    axes = turned(0, 35)
    a = np.asarray(axes)
    x = _centroids(plate_mesh)[:, 0]
    band = (x > 7.5e-6) & (x < 12.5e-6)
    n = len(x)
    eps_r = np.repeat(np.where(x < LENGTH / 2 * 1e-6, *EPS)[:, None], 3, axis=1)
    tan_delta = np.where(band[:, None], [0.02, 0.06, 0.01], 0.0)
    sigma = np.where(band[:, None], [5.0, 0.0, 20.0], 0.0)  # S/m
    model = gfem.Model(
        plate_mesh,
        materials={
            "dielectric": gfem.MaterialField(
                eps_r=eps_r, tan_delta=tan_delta, conductivity=sigma, axes=axes
            )
        },
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )
    assert tan_delta.shape == sigma.shape == (n, 3)
    e, s11, s21 = _solve(model)
    before = float(gfem.power_flow(e, _below(5.0), model=model))
    after = float(gfem.power_flow(e, _below(15.0), model=model))
    omega = 2 * np.pi * F0
    principal = omega * const.epsilon_0 * eps_r * tan_delta + sigma
    loss = np.einsum("ek,ki,kj->eij", principal[band], a, a)
    absorbed = _band_loss(e, plate_mesh, band, loss)
    assert absorbed > 0.01
    # measured on MN5: 7.0e-13 and 1.2e-10
    assert before - after == pytest.approx(absorbed, rel=3e-12)
    assert before - after == pytest.approx(1 - s11 - s21, rel=4e-10)


def test_power_flow_names_what_it_needs(step):
    model, e, _, _ = step
    side = _below(7.5)
    with pytest.raises(TypeError, match=r"gfem\.Field"):
        gfem.power_flow(np.asarray(e.coefficients), side, model=model)
    with pytest.raises(TypeError, match=r"model= a gfem\.Model"):
        gfem.power_flow(e, side, model=model.mesh)
    for bad in (3, [], ["dielectric", 2]):
        with pytest.raises(TypeError, match="side must be"):
            gfem.power_flow(e, bad, model=model)


def test_power_flow_rejects_a_port_mode_field(plate_mesh):
    problem = gfem.Driven(frequency=F0, excite="p1", keep_fields=True)
    result = gfem.solve(_line(plate_mesh), problem, options=OPTIONS)
    mode = result.port_modes["p1"].e_field
    with pytest.raises(TypeError, match="PortModeField"):
        gfem.power_flow(mode, _below(7.5), model=_line(plate_mesh))


def test_power_flow_checks_the_side(step):
    model, e, _, _ = step
    with pytest.raises(gfem.RegionNotFoundError):
        gfem.power_flow(e, "core", model=model)
    with pytest.raises(ValueError, match="'top' is a surface region"):
        gfem.power_flow(e, ["dielectric", "top"], model=model)
    with pytest.raises(ValueError, match="one boolean per tetrahedron"):
        gfem.power_flow(e, lambda c: c[:, 0], model=model)
    with pytest.raises(ValueError, match="one boolean per tetrahedron"):
        gfem.power_flow(e, lambda c: c[:-1, 0] < 0, model=model)
    with pytest.raises(ValueError, match="selects no element"):
        gfem.power_flow(e, _below(-1.0), model=model)
    with pytest.raises(ValueError, match="the whole solve domain"):
        gfem.power_flow(e, "dielectric", model=model)


def test_power_flow_raises_next_to_a_port(step):
    # the Kuhn tetrahedra of an end cell with centroids at mid-cell share an
    # edge with the port face, but not the face itself: its term is outside
    model, e, s11, s21 = step
    for x, port in ((1.25, "p1"), (18.75, "p2")):
        mid = lambda c, x=x: np.abs(c[:, 0] - x * 1e-6) < 0.1e-6  # noqa: E731
        with pytest.raises(ValueError, match=f"port {port!r}"):
            gfem.power_flow(e, mid, model=model)
    # the elements on a port face may be outside, if A has no edge on it
    out = float(gfem.power_flow(e, _below(17.5), model=model))
    back = float(gfem.power_flow(e, lambda c: c[:, 0] > 2.5e-6, model=model))
    assert out == pytest.approx(s21, rel=1e-9)
    assert back == pytest.approx(s11 - 1, rel=1e-9)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda e: e.b(), "quantity 'B' in 'hdiv'"),
        (lambda e: dataclasses.replace(e, omega=None), "static"),
        (
            lambda e: dataclasses.replace(e, omega=e.omega * (1 + 1e-3j)),
            "eigenmode fields have no time-averaged power flow",
        ),
        (
            lambda e: dataclasses.replace(e, coefficients=e.coefficients.real),
            "real coefficients",
        ),
        (lambda e: dataclasses.replace(e, order=2), "not solved on this model"),
    ],
)
def test_power_flow_needs_a_driven_e_field(step, change, message):
    model, e, _, _ = step
    with pytest.raises(ValueError, match=message):
        gfem.power_flow(change(e), _below(7.5), model=model)


def test_power_flow_needs_the_model_the_field_was_solved_on(step, open_line):
    model, e, _, _ = step
    other, _ = open_line
    with pytest.raises(ValueError, match="another mesh"):
        gfem.power_flow(e, _below(7.5), model=other)
    moved = model.replace(mesh=gfem.Mesh(model.mesh.nodes * 1.01, model.mesh._topology))
    with pytest.raises(ValueError, match="another mesh"):
        gfem.power_flow(e, _below(7.5), model=moved)


def test_power_flow_accepts_the_same_mesh_read_again(step):
    model, e, _, _ = step
    p = float(gfem.power_flow(e, _below(7.5), model=model))
    again = gfem.Mesh.from_gmsh(model.mesh.source, length_unit="um")
    assert again._topology is not model.mesh._topology
    reread = float(gfem.power_flow(e, _below(7.5), model=model.replace(mesh=again)))
    assert reread == p


def test_power_flow_takes_a_loaded_field(step, tmp_path):
    model, e, _, _ = step
    problem = gfem.Driven(frequency=F0, excite="p1", keep_fields=True)
    gfem.Job(model, problem, OPTIONS).run(out=tmp_path / "out")
    loaded = gfem.load_result(tmp_path / "out").e_field(F0)
    p = float(gfem.power_flow(e, _below(7.5), model=model))
    assert float(gfem.power_flow(loaded, _below(7.5), model=model)) == pytest.approx(
        p, rel=1e-12
    )


def test_the_gradient_in_the_field_is_the_quadratic_form_s_derivative(step):
    # P is a real quadratic form of e: a central difference is exact up to
    # rounding, along any complex direction d (JAX: dP/dx - i dP/dy, so the
    # derivative along d is Re(sum(grad * d)))
    model, e, _, _ = step

    def through(coefficients):
        field = dataclasses.replace(e, coefficients=coefficients)
        return gfem.power_flow(field, _below(7.5), model=model)

    c = e.coefficients
    grad = jax.grad(through)(c)
    rng = np.random.default_rng(0)
    for _ in range(2):
        d = rng.normal(size=c.shape) + 1j * rng.normal(size=c.shape)
        d *= 0.01 * np.linalg.norm(c) / np.linalg.norm(d)
        fd = (float(through(c + d)) - float(through(c - d))) / 2
        assert float(np.real(np.sum(grad * d))) == pytest.approx(fd, rel=1e-9)


def test_power_flow_maps_over_fields_and_compiles(step):
    model, e, _, _ = step
    scales = jax.numpy.asarray([1.0, 2.0, 0.5j])

    def scaled(a):
        field = dataclasses.replace(e, coefficients=a * e.coefficients)
        return gfem.power_flow(field, _below(7.5), model=model)

    p = float(gfem.power_flow(e, _below(7.5), model=model))
    np.testing.assert_allclose(
        jax.vmap(scaled)(scales), p * np.abs(scales) ** 2, rtol=1e-12
    )
    assert float(jax.jit(scaled)(2.0)) == pytest.approx(4 * p, rel=1e-12)


def test_a_predicate_side_needs_fixed_node_coordinates(step):
    model, e, _, _ = step
    with pytest.raises(TypeError, match=r"power_flow.*jax\.jit.*region"):
        jax.jit(lambda m: gfem.power_flow(e, _below(7.5), model=m))(model)


def test_a_piece_of_another_width_is_refused_before_it_is_cut(monkeypatch):
    """Under ranks the piece is cut to its DOFs only after its width is checked.

    A stub communicator whose widest rank has 6 DOFs: a piece of width 6 is cut
    to this rank's 4; one of width 9 (a field of another model) is refused, with
    the error marked as raised by every rank.
    """
    import types

    from gfem import _mpi
    from gfem._engine import power_flow

    monkeypatch.setattr(_mpi, "agree_max", lambda *_: 6)
    op = types.SimpleNamespace(space=types.SimpleNamespace(ndof=4))
    comm = object()
    assert power_flow.checked_coefficients(np.arange(6.0), op, comm).shape == (4,)
    with pytest.raises(ValueError, match="9 coefficients") as raised:
        power_flow.checked_coefficients(np.arange(9.0), op, comm)
    assert _mpi.is_agreed(raised.value)
    # one process: the check of the whole column is `check_size`
    assert power_flow.checked_coefficients(np.arange(9.0), op, None).shape == (9,)
