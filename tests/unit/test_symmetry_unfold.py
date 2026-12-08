"""Fields carry their model's symmetry planes and read as the full device's.

The sign rule, the fold helper (NumPy and traced), a synthetic scalar field
across a plane, the planes a port section carries, and the solved half and
quarter plates against the full plate through `Field.at`, `gfem.sample` and
`PortModeField.at`.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm
from slab2d import write_slab
from symmetry_cases import (
    D,
    F,
    L,
    W,
    plate_mesh,
    plate_model,
    plate_planes,
)

import gfem
from gfem import _symmetry
from gfem._engine.fields import fe_space
from gfem._field import ReducedFields
from gfem._port_section import port_section, port_section_key

PMC = "PMC"
PEC = "PEC"
UM = 1e-6
OPTIONS = gfem.SolverOptions(order=2)

# --- the fold helper and the sign table -----------------------------------------


def _planes(walls, sides, positions=(0.0, 0.0, 0.0)):
    """One plane per axis for ``walls``, ``None`` leaving the axis out."""
    sides = iter(sides)  # one side per plane that is there
    return tuple(
        (gfem.SymmetryPlane(axis, wall, position=position), next(sides))
        for axis, wall, position in zip("xyz", walls, positions, strict=True)
        if wall is not None
    )


def _reflect(axis, position, x):
    out = np.array(x, float)
    k = "xyz".index(axis)
    out[..., k] = 2 * position - out[..., k]
    return out


def test_fold_reflects_only_points_beyond_a_plane():
    carried = _planes((PMC, PEC, None), (+1, -1), (0.5, 2.0, 0.0))
    planes = tuple(p for p, _ in carried)
    sides = tuple(s for _, s in carried)
    # x kept above 0.5, y kept below 2.0
    points = np.array(
        [
            [1.0, 1.0, 7.0],  # kept
            [0.0, 1.0, 7.0],  # beyond x
            [1.0, 3.0, 7.0],  # beyond y
            [0.0, 3.0, 7.0],  # beyond both
            [0.5, 2.0, 7.0],  # on both planes: not flipped
        ]
    )
    folded, image = _symmetry.fold(planes, sides, points)
    np.testing.assert_array_equal(
        folded,
        [[1, 1, 7], [1, 1, 7], [1, 1, 7], [1, 1, 7], [0.5, 2.0, 7]],
    )
    np.testing.assert_array_equal(image, [[0, 0], [1, 0], [0, 1], [1, 1], [0, 0]])


def test_fold_without_planes_is_the_identity():
    folded, image = _symmetry.fold((), (), np.ones((3, 3)))
    np.testing.assert_array_equal(folded, 1.0)
    assert image.shape == (3, 0)


def test_fold_of_traced_points_equals_the_concrete_fold():
    carried = _planes((PMC, PEC, PMC), (+1, -1, +1), (0.1, -0.2, 0.3))
    planes = tuple(p for p, _ in carried)
    sides = tuple(s for _, s in carried)
    rng = np.random.default_rng(1)
    points = rng.uniform(-1, 1, (40, 3))
    want, want_image = _symmetry.fold(planes, sides, points)
    got, got_image = jax.jit(lambda q: _symmetry.fold(planes, sides, q))(points)
    # the same selections and one subtraction each: equal to round-off of one
    # operation, 2 eps relative to unit-size points
    np.testing.assert_allclose(got, want, rtol=0, atol=4.4e-16)
    np.testing.assert_array_equal(got_image, want_image)


@pytest.mark.parametrize("quantity", ["E", "B", "Ez", "Hz"])
@pytest.mark.parametrize(
    "walls",
    [w for w in itertools.product([None, PEC, PMC], repeat=3) if w != (None,) * 3],
)
def test_signs_make_a_field_of_the_declared_parity_read_as_itself(quantity, walls):
    """The unfolded reading of a field with the parity of the wall is the field.

    A smooth field is symmetrized plane by plane to the parity of its quantity
    (E, Ez even across a PMC plane and odd across a PEC plane; B, Hz the
    reverse), and the half-space reading of the symmetrized field, unfolded,
    must equal it everywhere. Exact up to round-off of a few products.
    """
    carried = _planes(walls, (+1, -1, +1), (0.2, -0.1, 0.3))
    planes = tuple(p for p, _ in carried)
    sides = tuple(s for _, s in carried)
    vector = quantity in ("E", "B")
    parity = 1 if quantity in ("E", "Ez") else -1
    rng = np.random.default_rng(7)

    def vector_field(x):
        x = np.asarray(x, float)
        # generic in every coordinate, so no parity projection vanishes
        cols = [
            np.sin(1.3 * x[..., 0] + 0.4 + k)
            * np.cos(0.7 * x[..., 1] + 0.9 * k)
            * np.cos(0.5 * x[..., 2] + 0.3)
            + 0.3 * x[..., 0]
            + 0.2 * x[..., 1] * x[..., 2]
            + 0.1 * (k + 1)
            for k in range(3)
        ]
        return np.stack(cols, axis=-1)

    def symmetrized(x):
        """The raw field averaged over every subset of planes, with its parity."""
        total = 0.0
        for subset in itertools.product([0, 1], repeat=len(planes)):
            y = np.asarray(x, float)
            sign = 1.0
            for flag, plane in zip(subset, planes, strict=True):
                if flag:
                    y = _reflect(plane.axis, plane.position, y)
                    s = -1.0 if plane.wall == PEC else 1.0
                    sign *= parity * s
            value = vector_field(y)
            if vector:
                for flag, plane in zip(subset, planes, strict=True):
                    if flag:
                        value[..., "xyz".index(plane.axis)] *= -1
            else:
                value = value[..., 0]
            total = total + sign * value
        return total / 2 ** len(planes)

    points = rng.uniform(-1, 1, (60, 3))
    folded, image = _symmetry.fold(planes, sides, points)
    signs = _symmetry.image_signs(planes, image, quantity, vector=vector)
    got = symmetrized(folded) * signs
    want = symmetrized(points)
    # a handful of products and sums of unit-size terms: 1e-15 is 5 eps
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-15 * 8)
    assert np.abs(want).max() > 1e-4  # not a trivially zero field (3 planes: ~1e-3)


def test_sign_table_of_a_single_plane():
    pmc = gfem.SymmetryPlane("y", PMC)
    pec = gfem.SymmetryPlane("y", PEC)
    image = np.array([[True]])
    for quantity, plane, vector, want in [
        # E is even across a PMC plane (tangential components kept, normal flipped)
        ("E", pmc, True, [1, -1, 1]),
        ("E", pec, True, [-1, 1, -1]),
        ("B", pmc, True, [-1, 1, -1]),
        ("B", pec, True, [1, -1, 1]),
        ("Ez", pmc, False, 1),
        ("Ez", pec, False, -1),
        ("Hz", pmc, False, -1),
        ("Hz", pec, False, 1),
    ]:
        got = _symmetry.image_signs((plane,), image, quantity, vector=vector)
        np.testing.assert_array_equal(np.squeeze(got), want, err_msg=f"{quantity}")


def test_unfolded_reading_is_differentiable_by_the_point():
    planes = (gfem.SymmetryPlane("x", PEC),)
    # the kept side is x >= 0; f(x) = a . x read for Ez (odd across PEC)
    a = jnp.array([1.0, 2.0, 3.0])

    def read(q):
        folded, image = _symmetry.fold(planes, (1,), q)
        signs = _symmetry.image_signs(planes, image, "Ez", vector=False)
        return jnp.sum((folded @ a) * signs)

    at = jnp.array([[-0.5, 0.3, 0.2]])
    grad = jax.jit(jax.grad(read))(at)
    # value -(a . R x); d/dx = -R a = (a_x, -a_y, -a_z), exact (linear)
    np.testing.assert_allclose(grad, [[1.0, -2.0, -3.0]], rtol=0, atol=0)


# --- Field refuses planes on other quantities -----------------------------------


@pytest.fixture(scope="module")
def face(tmp_path_factory):
    """A 4 um x 3 um rectangle of two areas, "left" (x < 2 um) and "right"."""
    edges = (np.linspace(0, 4, 5), np.linspace(0, 3, 4), np.linspace(0, 1, 2))

    def area(c):
        return "left" if c[0] < 2 else "right"

    def outer(c):
        eps = 1e-9
        on = c[0] < eps or c[0] > 4 - eps or c[1] < eps or c[1] > 3 - eps
        return "outer" if on else ""

    path = tmp_path_factory.mktemp("face") / "face.msh"
    mesh = sm.write_msh22(path, sm.z0_face(sm.structured(edges, area, outer)))
    return gfem.Mesh.from_gmsh(mesh, length_unit="um")


def _scalar_field(face, quantity, planes):
    """The quadratic ``1 + x + 0.5 y^2 + x y`` (um) in P2, exact, as a field."""
    import ngsolve as ngs

    support = ("left", "right")
    built, fes, _ = fe_space(face, support, (), "h1", 2)
    gf = ngs.GridFunction(fes)
    x, y = ngs.x * built.scale / UM, ngs.y * built.scale / UM
    gf.Set(1 + x + 0.5 * y * y + x * y)
    return gfem.Field(
        coefficients=(1 - 2j) * gf.vec.FV().NumPy().copy(),
        mesh=face,
        quantity=quantity,
        unit="V/m",
        space="h1",
        order=2,
        support=support,
        omega=2 * np.pi * 1e9,
        _symmetry_planes=planes,
    )


def _quadratic(x, y):
    return 1 + x + 0.5 * y * y + x * y


@pytest.mark.parametrize(
    ("quantity", "wall", "sign"),
    [("Ez", PMC, 1), ("Ez", PEC, -1), ("Hz", PMC, -1), ("Hz", PEC, 1)],
)
def test_a_scalar_field_reads_the_far_side_as_the_mirror_image(
    face, quantity, wall, sign
):
    # the mesh keeps x >= 0 of a plane at x = 0
    carried = ((gfem.SymmetryPlane("x", wall), 1),)
    field = _scalar_field(face, quantity, carried)
    rng = np.random.default_rng(3)
    inside = rng.uniform((0.1, 0.1), (3.9, 2.9), (30, 2)) * UM
    beyond = inside * np.array([-1, 1])
    # P2 reproduces the quadratic: the values are exact to round-off, 1e-12
    np.testing.assert_allclose(
        np.asarray(field.at(beyond)),
        sign * np.asarray(field.at(inside)),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(field.at(inside)),
        (1 - 2j) * _quadratic(inside[:, 0] / UM, inside[:, 1] / UM),
        rtol=0,
        atol=1e-12,
    )
    one = field.at(beyond[0])
    assert one.shape == ()
    np.testing.assert_allclose(one, sign * field.at(inside[0]), atol=1e-12)


def test_a_point_beyond_the_far_edge_of_the_mirror_image_raises(face):
    field = _scalar_field(face, "Ez", ((gfem.SymmetryPlane("x", PMC), 1),))
    with pytest.raises(ValueError, match="outside the mesh"):
        field.at(np.array([-4.5 * UM, 1.0 * UM]))


def test_a_field_without_planes_still_refuses_a_far_point(face):
    field = _scalar_field(face, "Ez", ())
    with pytest.raises(ValueError, match="outside the mesh"):
        field.at(np.array([-1.0 * UM, 1.0 * UM]))


def test_planes_on_a_non_electromagnetic_quantity_are_refused(face):
    carried = ((gfem.SymmetryPlane("x", PMC), 1),)
    with pytest.raises(ValueError, match="electromagnetic"):
        _scalar_field(face, "V", carried)


def test_repr_names_the_planes(face):
    carried = ((gfem.SymmetryPlane("x", PMC, position=1e-6), 1),)
    text = repr(_scalar_field(face, "Ez", carried))
    assert "PMC symmetry plane x=1e-06 m" in text
    assert "symmetry" not in repr(_scalar_field(face, "Ez", ()))


def test_reduced_fields_pass_their_planes_to_each_field(face):
    carried = ((gfem.SymmetryPlane("x", PMC), 1),)
    one = _scalar_field(face, "Ez", carried)
    reduced = ReducedFields(
        basis=np.asarray(one.coefficients.real)[:, None],
        coordinates=np.array([[1.0], [2.0]]),
        omega=np.array([1.0, 2.0]),
        mesh=face,
        quantity="Ez",
        unit="V/m",
        space="h1",
        order=2,
        support=one.support,
        _symmetry_planes=carried,
    )
    assert reduced[1]._symmetry_planes == carried
    with pytest.raises(ValueError, match="electromagnetic"):
        ReducedFields(
            basis=np.zeros((4, 1)),
            coordinates=np.zeros((1, 1)),
            omega=np.ones(1),
            mesh=face,
            quantity="T",
            unit="K",
            space="h1",
            order=1,
            support=one.support,
            _symmetry_planes=carried,
        )


# --- the V1 plate ----------------------------------------------------------------


@pytest.fixture(scope="module")
def plates(tmp_path_factory):
    """Full, half and quarter plate: models and their driven results."""
    folder = tmp_path_factory.mktemp("plates")
    out = {}
    for name, half_x, half_y in (
        ("full", False, False),
        ("half", True, False),
        ("quarter", True, True),
    ):
        mesh = plate_mesh(folder / f"{name}.msh", half_x=half_x, half_y=half_y)
        model = plate_model(mesh, plate_planes(half_x=half_x, half_y=half_y))
        result = gfem.solve(
            model, gfem.Driven(F, excite="p1", keep_fields=True), options=OPTIONS
        )
        out[name] = (model, result)
    return out


def _points(seed=11, n=80):
    """Points off every element face (random), over the whole full plate."""
    rng = np.random.default_rng(seed)
    return rng.uniform((-W / 2, 0.0, 0.0), (W / 2, D, L), (n, 3))


def _same(got, want, note, *, phase=False):
    """``got`` and ``want`` agree to 1e-8 of the largest ``|want|``, as they are.

    The port column of a cut plate is normalized to 1 W on the full port, so the
    unfolded field is the full one with no factor. With ``phase``, one unit
    complex number is allowed (the arbitrary phase of a port mode solved
    twice) and returned; its modulus is checked to be 1 to the same bound.
    """
    factor = 1.0
    if phase:
        flat = want.reshape(-1)
        k = int(np.argmax(np.abs(flat)))
        factor = flat[k] / got.reshape(-1)[k]
        np.testing.assert_allclose(abs(factor), 1.0, rtol=0, atol=1e-8, err_msg=note)
    np.testing.assert_allclose(
        factor * got,
        want,
        rtol=0,
        atol=1e-8 * np.abs(want).max(),
        err_msg=note,
    )
    return factor


@pytest.mark.parametrize("cut", ["half", "quarter"])
@pytest.mark.parametrize("which", [0, 1])
def test_a_cut_plate_field_reads_as_the_full_plates_on_both_sides(plates, cut, which):
    _, result = plates[cut]
    _, full = plates["full"]
    points = _points()
    # the cut and the full solve are the same discrete problem up to round-off
    # amplified by the conditioning, kappa eps = 1e6 * 2.2e-16 = 2e-10 at most;
    # 1e-8 of the largest |E| is 50 times that (measured: below 2e-13 for E and
    # B at both frequencies)
    f = F[which]
    e_cut, e_full = result.e_field(f, "p1"), full.e_field(f, "p1")
    assert len(e_cut._symmetry_planes) == (1 if cut == "half" else 2)
    assert e_full._symmetry_planes == ()
    want = np.asarray(e_full.at(points))
    got = np.asarray(e_cut.at(points))
    assert np.isfinite(got).all()
    # the points lie on both sides of every plane
    assert (points[:, 0] > 0).any()
    assert (points[:, 1] > D / 2).any() or cut == "half"
    _same(got, want, "E")
    # B = curl E / (-i omega) of the reduced field, signed as a pseudovector
    b_want = np.asarray(e_full.b().at(points))
    b_got = np.asarray(e_cut.b().at(points))
    # one more curl: the same bound, scaled by the largest |B|
    np.testing.assert_allclose(
        b_got, b_want, rtol=0, atol=1e-8 * np.abs(b_want).max(), err_msg="B"
    )


def test_sample_reads_the_far_side_of_a_plane(plates):
    _, cut = plates["half"]
    _, full = plates["full"]
    f = F[0]
    # not x = 0: the normal E of a PMC plane jumps there by the discretization error
    x = np.linspace(-0.45 * W, 0.45 * W, 6)
    got = gfem.sample(cut.e_field(f, "p1"), x=x, y=0.37 * D, z=0.21 * L)
    want = gfem.sample(full.e_field(f, "p1"), x=x, y=0.37 * D, z=0.21 * L)
    assert not np.isnan(got.values).any()
    _same(got.values, want.values, "sample")
    # a plane of the sample across the plane
    plane = gfem.sample(
        cut.e_field(f, "p1"),
        x=np.linspace(-0.4 * W, 0.4 * W, 5),
        y=np.linspace(0.1 * D, 0.9 * D, 4),
        z=0.21 * L,
    )
    assert not np.isnan(plane.values).any()


def test_the_cut_ports_sections_carry_the_planes(plates):
    for name, n in (("full", 0), ("half", 1), ("quarter", 2)):
        model, _ = plates[name]
        for port in model.ports:
            section = port_section(model, port)
            assert len(section.symmetry_planes) == n
            assert section.images == 2**n
            assert [p.axis for p, _ in section.symmetry_planes] == ["x", "y"][:n]
        # the kept side: the half keeps x <= 0, the quarter also y <= D / 2
        assert [s for _, s in section.symmetry_planes] == [-1, -1][:n]


def test_the_section_key_holds_the_planes(plates):
    model, _ = plates["half"]
    plain = model.replace(symmetry_planes=())
    port = model.ports[0]
    assert port_section_key(model, port) != port_section_key(plain, port)


def test_a_cut_port_mode_reads_as_the_full_ports(plates):
    modes = {}
    for name in ("full", "half", "quarter"):
        model, _ = plates[name]
        modes[name] = gfem.solve(model, gfem.PortMode("p1", F), options=OPTIONS).e_field
    rng = np.random.default_rng(5)
    points = np.column_stack(
        [
            rng.uniform(-W / 2, W / 2, 40),
            rng.uniform(0.02 * D, 0.98 * D, 40),
            np.zeros(40),
        ]
    )
    want = np.asarray(modes["full"].at(points))
    for name in ("half", "quarter"):
        got = np.asarray(modes[name].at(points))
        assert got.shape == want.shape
        for row in range(len(F)):
            # the same discrete mode up to the normalization of a cut port and
            # the arbitrary phase of each solve: one unit factor per row;
            # the 2D mode problems differ by round-off times kappa eps, 1e-8
            # of the largest |E| as for the 3D fields (measured: below 4e-14)
            _same(got[row], want[row], f"{name} mode {row}", phase=True)
    # a single point
    one = modes["half"].at(points[0])
    assert one.shape == (len(F), 3)


# --- the full plate with a declared plane that is not a cut ---------------------


def test_a_plain_model_gives_fields_without_planes(plates):
    _, result = plates["full"]
    assert result.e_field(F[0], "p1")._symmetry_planes == ()


# --- the 2D slab ---------------------------------------------------------------


THICK, CLEAR = 0.4, 0.6
SLAB_EPS = 12.0


def _slab(tmp_path, name, *, mirror, half, wall):
    path = write_slab(
        tmp_path / f"{name}.msh",
        thick=THICK,
        clear=CLEAR,
        h_core=0.1,
        h_clad=0.3,
        length=0.8,
        mirror=mirror,
        half=half,
    )
    mesh = gfem.Mesh.from_gmsh(path, length_unit="um")
    model = gfem.Model(
        mesh,
        materials={
            "core": gfem.Material(eps_r=SLAB_EPS),
            "clad": gfem.Material(eps_r=2.1),
        },
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
        symmetry_planes=(gfem.SymmetryPlane("y", wall),) if half else (),
    )
    return model


@pytest.mark.parametrize(
    ("polarization", "wall"), [("Ez", PMC), ("Hz", PEC)], ids=["Ez-PMC", "Hz-PEC"]
)
def test_a_half_slab_field_reads_as_the_full_slabs(tmp_path, polarization, wall):
    from scipy.constants import c

    frequency = c / 1.55e-6
    fields = {}
    for name, half in (("full", False), ("half", True)):
        model = _slab(tmp_path, name, mirror=True, half=half, wall=wall)
        result = gfem.solve(
            model,
            gfem.Driven(
                [frequency],
                excite="p1",
                polarization=polarization,
                keep_fields=True,
            ),
            options=gfem.SolverOptions(order=2, linear_solver="direct"),
        )
        fields[name] = (
            result.e_field(frequency)
            if polarization == "Ez"
            else result.h_field(frequency)
        )
    assert fields["half"]._symmetry_planes[0][1] == -1
    rng = np.random.default_rng(2)
    outer = THICK / 2 + CLEAR
    points = rng.uniform((0.0, -outer), (0.8, outer), (60, 2)) * UM
    assert (points[:, 1] > 0).any()
    want = np.asarray(fields["full"].at(points))
    got = np.asarray(fields["half"].at(points))
    # one discrete problem solved twice (kappa eps ~ 1e-10, bound 1e-8 of the
    # largest value); the line port carries 1 W/m on the full line
    _same(got, want, polarization)


def test_a_traced_point_reads_as_a_concrete_one(plates):
    _, cut = plates["quarter"]
    field = cut.e_field(F[0], "p1")
    points = _points(seed=4, n=12)
    want = np.asarray(field.at(points))
    got = np.asarray(jax.jit(field.at)(jnp.asarray(points)))
    # the same located elements and the same weights: round-off of the products
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * np.abs(want).max())


def test_the_point_gradient_follows_the_reflection(plates):
    """``d/dx`` of a far reading is the sign times ``R`` times the gradient there."""
    _, cut = plates["half"]
    field = cut.e_field(F[0], "p1")
    near = jnp.array([-0.31 * W, 0.37 * D, 0.21 * L])
    far = near * jnp.array([-1.0, 1.0, 1.0])

    def component(k):
        return lambda q: jnp.real(field.at(q)[k])

    for k in range(3):
        g_near = np.asarray(jax.grad(component(k))(near))
        g_far = np.asarray(jax.grad(component(k))(far))
        # E even across the PMC x plane: the x component flips; d/dx flips
        sign = -1.0 if k == 0 else 1.0
        want = sign * g_near * np.array([-1.0, 1.0, 1.0])
        # the same located element, the same jet: equal to round-off
        np.testing.assert_allclose(
            g_far, want, rtol=0, atol=1e-12 * max(np.abs(g_near).max(), 1.0)
        )


def test_planes_survive_a_job_round_trip(tmp_path, plates):
    model, _ = plates["quarter"]
    problem = gfem.Driven(F[:1], excite="p1", keep_fields=True)
    job = gfem.Job(model, problem, OPTIONS)
    result = job.run(out=tmp_path / "out")
    loaded = gfem.load_result(tmp_path / "out")
    kept = result.e_field(F[0], "p1")._symmetry_planes
    assert len(kept) == 2
    assert loaded.e_field(F[0], "p1")._symmetry_planes == kept
    section = loaded.port_modes["p1"].e_field._section
    assert section.symmetry_planes == kept
    assert section.images == 4
    point = _points(n=3)
    np.testing.assert_array_equal(
        np.asarray(loaded.e_field(F[0], "p1").at(point)),
        np.asarray(result.e_field(F[0], "p1").at(point)),
    )


def test_a_plain_result_is_written_without_planes(tmp_path, plates):
    model, _ = plates["full"]
    job = gfem.Job(model, gfem.Driven(F[:1], excite="p1", keep_fields=True), OPTIONS)
    job.run(out=tmp_path / "out")
    files = list((tmp_path / "out").glob("*.json"))
    assert files
    text = "".join(p.read_text() for p in files)
    assert "symmetry_planes" not in text


def test_reduced_fields_round_trip_their_planes(tmp_path, face):
    from gfem import _codec

    carried = ((gfem.SymmetryPlane("x", PMC, position=1e-6), 1),)
    one = _scalar_field(face, "Ez", carried)
    reduced = ReducedFields(
        basis=np.asarray(one.coefficients.real)[:, None],
        coordinates=np.array([[1.0], [2.0]]),
        omega=np.array([1.0, 2.0]),
        mesh=face,
        quantity="Ez",
        unit="V/m",
        space="h1",
        order=2,
        support=one.support,
        _symmetry_planes=carried,
    )
    context = _codec.Context(tmp_path)
    encoder = _codec.Encoder(context)
    import json

    doc = json.loads(json.dumps(encoder.encode((one, reduced))))
    back_one, back = _codec.Decoder(context, encoder.arrays).decode(doc)
    assert back_one._symmetry_planes == carried
    assert back._symmetry_planes == carried
    assert back[0]._symmetry_planes == carried
