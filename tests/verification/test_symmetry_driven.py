"""Driven solves of cut models equal the full device's, with no rescaling.

A port mode carries 1 W on the full port, so a half or quarter model's S,
modes and fields are the full plate's. The full, half and quarter plates share
the cells of the full mesh's lower part (`symmetry_cases`), so the cut solves
are the same discrete problem as the full one.

Tolerances. The cut and the full solve differ by round-off amplified by the
conditioning, kappa * eps = 1e6 * 2.2e-16 = 2e-10 at most for these
few-hundred-DOF meshes. 1e-8 of the largest value is 50 times that (measured
values are noted at each check). A gradient is one more solve with the
transposed operator, and its measured spread is 7e-14 (the slope is -0.017), so
1e-7 is far above round-off yet well below any factor-of-2^(n/2) error.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from slab2d import write_slab
from symmetry_cases import (
    EPS_BLOCK,
    F,
    L,
    plate_materials,
    plate_mesh,
    plate_model,
    plate_planes,
)

import gfem

OPTIONS = gfem.SolverOptions(order=2)
CUTS = (("half", True, False), ("quarter", True, True))
RTOL = 1e-8


@pytest.fixture(scope="module")
def plates(tmp_path_factory):
    """Full, half and quarter plate: models and their driven results."""
    folder = tmp_path_factory.mktemp("plates")
    out = {}
    for name, half_x, half_y in (("full", False, False), *CUTS):
        mesh = plate_mesh(folder / f"{name}.msh", half_x=half_x, half_y=half_y)
        model = plate_model(mesh, plate_planes(half_x=half_x, half_y=half_y))
        result = gfem.solve(
            model, gfem.Driven(F, excite="p1", keep_fields=True), options=OPTIONS
        )
        out[name] = (model, result)
    return out


@pytest.mark.parametrize("cut", ["half", "quarter"])
def test_s_and_port_modes_of_a_cut_plate_are_the_full_plates(plates, cut):
    _, full = plates["full"]
    _, result = plates[cut]
    s_full, s_cut = np.asarray(full.s.values), np.asarray(result.s.values)
    assert np.isfinite(s_cut).all()
    # measured: 5e-15 of the largest |S|
    np.testing.assert_allclose(
        s_cut, s_full, rtol=RTOL, atol=RTOL * np.abs(s_full).max()
    )
    for name in ("p1", "p2"):
        want, got = full.port_modes[name], result.port_modes[name]
        # the 2D mode problem is the same discrete one up to round-off; the
        # propagation constant agrees to 4e-16 (measured)
        np.testing.assert_allclose(
            np.asarray(got.gamma), np.asarray(want.gamma), rtol=RTOL
        )
        np.testing.assert_array_equal(np.asarray(got.solved), np.asarray(want.solved))


@pytest.mark.parametrize("cut", ["half", "quarter"])
@pytest.mark.parametrize("which", [0, 1])
def test_a_cut_plates_field_is_the_full_plates_with_no_factor(plates, cut, which):
    _, full = plates["full"]
    _, result = plates[cut]
    rng = np.random.default_rng(3)
    points = rng.uniform((-20e-6, 0.0, 0.0), (20e-6, 10e-6, 20e-6), (60, 3))
    f = F[which]
    want = np.asarray(full.e_field(f, "p1").at(points))
    got = np.asarray(result.e_field(f, "p1").at(points))
    assert np.abs(want).max() > 0.0
    # measured: 5e-14 of the largest |E|
    np.testing.assert_allclose(got, want, rtol=0, atol=RTOL * np.abs(want).max())


@pytest.mark.parametrize("cut", ["half", "quarter"])
def test_the_gradient_of_s21_by_the_block_permittivity_is_the_full_plates(
    tmp_path, cut
):
    """`jax.grad` of $|S_{21}|^2$ with respect to the block's eps_r."""

    def grad(half_x, half_y):
        mesh = plate_mesh(
            tmp_path / f"g{half_x}{half_y}.msh", half_x=half_x, half_y=half_y
        )
        model = plate_model(mesh, plate_planes(half_x=half_x, half_y=half_y))

        field = gfem.MaterialField.uniform("block", gfem.Material(eps_r=EPS_BLOCK))

        def loss(scale):
            # the block's permittivity is a design field scaled by one number
            eps = scale * jnp.asarray(field.eps_r)
            m = model.with_material("block", dataclasses.replace(field, eps_r=eps))
            m = m.replace(mesh=jax.lax.stop_gradient(m.mesh))
            result = gfem.solve(m, gfem.Driven(F[:1], excite="p1"), options=OPTIONS)
            return jnp.abs(result.s.values[0, 1, 0]) ** 2

        value, slope = jax.value_and_grad(loss)(jnp.asarray(1.0))
        return float(value), float(slope)

    full_value, full_slope = grad(False, False)
    value, slope = grad(*{n: (x, y) for n, x, y in CUTS}[cut])
    assert abs(full_slope) > 1e-6  # the block moves |S21|^2
    np.testing.assert_allclose(value, full_value, rtol=RTOL)
    np.testing.assert_allclose(slope, full_slope, rtol=1e-7)


@pytest.mark.parametrize("cut", ["half", "quarter"])
def test_a_plain_model_has_no_planes_and_full_images(plates, cut):
    model, _ = plates["full"]
    assert model.symmetry_planes == ()
    assert plates[cut][0].symmetry_planes != ()


def test_a_sax_component_of_the_half_plate_returns_the_full_s(tmp_path):
    sax = pytest.importorskip("sax")
    del sax
    from scipy.constants import c

    def component(half_x, half_y):
        mesh = plate_mesh(
            tmp_path / f"s{half_x}{half_y}.msh", half_x=half_x, half_y=half_y
        )
        # the polarity reference points along the plates' field, inside the part
        # every model meshes
        reference = ((-10e-6, 2e-6, 0.0), (0.0, 1.0, 0.0))
        reference2 = ((-10e-6, 2e-6, 20e-6), (0.0, 1.0, 0.0))
        model = gfem.Model(
            mesh,
            materials=plate_materials(),
            boundaries=[gfem.PEC("plates")],
            ports=[
                gfem.WavePort("p1", "port1", polarity=reference),
                gfem.WavePort("p2", "port2", polarity=reference2),
            ],
            symmetry_planes=plate_planes(half_x=half_x, half_y=half_y),
        )
        return gfem.SaxComponent(
            model,
            gfem.Driven(F),
            circuit="optical",
            ports={"p1": "o1", "p2": "o2"},
            options=OPTIONS,
        )

    wl = c / F[0] * 1e6
    full = component(False, False)(wl=wl)
    for half_x, half_y in ((True, False), (True, True)):
        got = component(half_x, half_y)(wl=wl)
        assert set(got) == set(full)
        for key, want in full.items():
            # entries are at most 1 in modulus, so atol 1e-8 is the same bound
            np.testing.assert_allclose(
                np.asarray(got[key]), np.asarray(want), rtol=0, atol=1e-8
            )


# --- the 2D slab -----------------------------------------------------------------

THICK, CLEAR = 0.4, 0.6


@pytest.mark.parametrize(
    ("polarization", "wall"), [("Ez", "PMC"), ("Hz", "PEC")], ids=["Ez-PMC", "Hz-PEC"]
)
def test_a_half_slabs_s_is_the_full_slabs(tmp_path, polarization, wall):
    from scipy.constants import c

    frequency = c / 1.55e-6
    values = {}
    for name, half in (("full", False), ("half", True)):
        path = write_slab(
            tmp_path / f"{name}.msh",
            thick=THICK,
            clear=CLEAR,
            h_core=0.1,
            h_clad=0.3,
            length=0.8,
            mirror=True,
            half=half,
        )
        model = gfem.Model(
            gfem.Mesh.from_gmsh(path, length_unit="um"),
            materials={
                "core": gfem.Material(eps_r=12.0),
                "clad": gfem.Material(eps_r=2.1),
            },
            ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
            symmetry_planes=(gfem.SymmetryPlane("y", wall),) if half else (),
        )
        result = gfem.solve(
            model,
            gfem.Driven([frequency], polarization=polarization),
            options=gfem.SolverOptions(order=2, linear_solver="direct"),
        )
        values[name] = np.asarray(result.s.values)
    # one discrete problem solved twice (kappa eps ~ 1e-10, bound 1e-8 of the
    # largest value)
    np.testing.assert_allclose(
        values["half"],
        values["full"],
        rtol=RTOL,
        atol=RTOL * np.abs(values["full"]).max(),
    )


# --- the outputs: power, energy, means -----------------------------------------------
#
# The cut plates' fields are the full plate's at 1 W on the full port, so each
# integral over the meshed part is 2^-n of the full plate's and the public
# measurement multiplies it back. The same conditioning bound as above (1e-8 of
# the largest value) applies to a discrete problem solved three times.


@pytest.fixture(scope="module")
def lossy_plates(tmp_path_factory):
    """Full, half and quarter lossy plate: models and driven results."""
    folder = tmp_path_factory.mktemp("lossy_plates")
    out = {}
    for name, half_x, half_y in (("full", False, False), *CUTS):
        mesh = plate_mesh(folder / f"{name}.msh", half_x=half_x, half_y=half_y)
        model = plate_model(
            mesh, plate_planes(half_x=half_x, half_y=half_y), lossy=True
        )
        result = gfem.solve(
            model, gfem.Driven(F, excite="p1", keep_fields=True), options=OPTIONS
        )
        out[name] = (model, result)
    return out


@pytest.mark.parametrize("cut", ["half", "quarter"])
@pytest.mark.parametrize("which", [0, 1])
def test_a_cut_plates_power_flow_is_the_full_plates(lossy_plates, cut, which):
    full_model, full = lossy_plates["full"]
    model, result = lossy_plates[cut]
    for side in ("block", lambda c: c[:, 2] < L / 2):
        want = float(
            gfem.power_flow(full.e_field(F[which], "p1"), side, model=full_model)
        )
        got = float(gfem.power_flow(result.e_field(F[which], "p1"), side, model=model))
        assert abs(want) > 1e-4  # a fraction of the 1 W the lossy block eats
        # measured: 5e-14 relative
        np.testing.assert_allclose(got, want, rtol=RTOL)


@pytest.mark.parametrize("cut", ["half", "quarter"])
@pytest.mark.parametrize("which", [0, 1])
def test_a_cut_plates_dissipated_power_is_the_full_plates(lossy_plates, cut, which):
    full_model, full = lossy_plates["full"]
    model, result = lossy_plates[cut]
    want = gfem.dissipated_power(full.e_field(F[which], "p1"), model=full_model)
    got = gfem.dissipated_power(result.e_field(F[which], "p1"), model=model)
    assert set(got) == set(want) == {"fill", "block"}
    for region, value in want.items():
        assert float(value) > 1e-4
        # measured: 7e-16 relative (round-off), 1e-8 is the conditioning bound
        np.testing.assert_allclose(float(got[region]), float(value), rtol=RTOL)
    # a region's loss is minus the power flowing out of it
    field = result.e_field(F[which], "p1")
    np.testing.assert_allclose(
        float(gfem.power_flow(field, "block", model=model)),
        -float(got["block"]),
        rtol=RTOL,
    )


@pytest.mark.parametrize("cut", ["half", "quarter"])
@pytest.mark.parametrize("which", [0, 1])
def test_the_dissipated_power_sums_to_what_the_ports_do_not_return(
    lossy_plates, cut, which
):
    # The wave ports keep only the fundamental mode, so the S balance
    # 1 - sum |S_i1|^2 holds up to the evanescent power the block sends to a
    # port. That deficit is a property of the discrete problem, the full plate
    # has it too: compare the cut plate's balance with the full plate's, and
    # require the balance itself to be the dissipation to within the deficit.
    full_model, full = lossy_plates["full"]
    model, result = lossy_plates[cut]

    def balance(res, mdl):
        total = sum(
            float(v)
            for v in gfem.dissipated_power(
                res.e_field(F[which], "p1"), model=mdl
            ).values()
        )
        s = np.asarray(res.s.values)[which, :, 0]
        return total, 1.0 - float(np.sum(np.abs(s) ** 2))

    total_full, expected_full = balance(full, full_model)
    total, expected = balance(result, model)
    np.testing.assert_allclose(total, total_full, rtol=RTOL)
    np.testing.assert_allclose(expected, expected_full, rtol=RTOL)
    # Measured: the deficit is 2.7e-5 of the 1 W at the first frequency and
    # 1.08e-3 at the second, equal to the full plate's to 3e-16; the sum and the
    # balance each agree to RTOL of their value, so RTOL bounds their difference.
    deficit = expected - total
    assert abs(deficit) < 2e-3
    np.testing.assert_allclose(deficit, expected_full - total_full, rtol=0, atol=RTOL)


@pytest.mark.parametrize("cut", ["half", "quarter"])
@pytest.mark.parametrize("which", [0, 1])
def test_a_cut_plates_electric_energy_is_the_full_plates(lossy_plates, cut, which):
    full_model, full = lossy_plates["full"]
    model, result = lossy_plates[cut]
    want = gfem.electric_energy(full.e_field(F[which], "p1"), model=full_model)
    got = gfem.electric_energy(result.e_field(F[which], "p1"), model=model)
    assert set(got) == set(want)
    for region, value in want.items():
        assert float(value) > 0.0
        # measured: 2e-15 relative
        np.testing.assert_allclose(float(got[region]), float(value), rtol=RTOL)


@pytest.mark.parametrize("cut", ["half", "quarter"])
def test_the_region_mean_of_a_cut_field_is_the_full_plates_projected(lossy_plates, cut):
    _, full = lossy_plates["full"]
    _, result = lossy_plates[cut]
    want = np.asarray(gfem.region_mean(full.e_field(F[0], "p1"), "block"))
    got = np.asarray(gfem.region_mean(result.e_field(F[0], "p1"), "block"))
    assert abs(want[1]) > 0.0
    # E_y is the gap field, even about both planes. E_x and E_z cancel in the
    # full plate by symmetry only to round-off, and are exactly 0 on a cut one.
    np.testing.assert_allclose(got[1], want[1], rtol=RTOL)
    assert abs(want[0]) < RTOL * abs(want[1])
    assert abs(want[2]) < RTOL * abs(want[1])
    assert got[0] == 0.0  # the PMC plane x = 0 cancels E_x
    if cut == "quarter":
        assert got[2] == 0.0  # the PEC plane y = D / 2 cancels E_x and E_z
    # the mean over the union of the images, not of the meshed part
    full_b = np.asarray(gfem.region_mean(full.e_field(F[0], "p1").b(), "block"))
    cut_b = np.asarray(gfem.region_mean(result.e_field(F[0], "p1").b(), "block"))
    np.testing.assert_allclose(cut_b, full_b, rtol=0, atol=RTOL * np.abs(full_b).max())


@pytest.mark.parametrize(
    ("polarization", "wall"), [("Ez", "PMC"), ("Hz", "PEC")], ids=["Ez-PMC", "Hz-PEC"]
)
def test_a_half_slabs_outputs_are_the_full_slabs(tmp_path, polarization, wall):
    from scipy.constants import c

    frequency = c / 1.55e-6
    kept = {}
    for name, half in (("full", False), ("half", True)):
        path = write_slab(
            tmp_path / f"{name}.msh",
            thick=THICK,
            clear=CLEAR,
            h_core=0.1,
            h_clad=0.3,
            length=0.8,
            n_x=6,
            mirror=True,
            half=half,
        )
        model = gfem.Model(
            gfem.Mesh.from_gmsh(path, length_unit="um"),
            materials={
                "core": gfem.Material(eps_r=12.0, tan_delta=0.01),
                "clad": gfem.Material(eps_r=2.1),
            },
            ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
            symmetry_planes=(gfem.SymmetryPlane("y", wall),) if half else (),
        )
        result = gfem.solve(
            model,
            gfem.Driven([frequency], polarization=polarization, keep_fields=True),
            options=gfem.SolverOptions(order=2, linear_solver="direct"),
        )
        read = result.h_field if polarization == "Hz" else result.e_field
        kept[name] = (model, read(frequency, "p1"))
    (full_model, full), (model, half) = kept["full"], kept["half"]

    # one discrete problem solved twice: the conditioning bound, as above
    # a slice of the line, more than one element from either port (um centroids
    # are in m)
    def slice_(c):
        return (c[:, 0] > 0.25e-6) & (c[:, 0] < 0.55e-6)

    want = float(gfem.power_flow(full, slice_, model=full_model))
    assert abs(want) > 1e-4
    np.testing.assert_allclose(
        float(gfem.power_flow(half, slice_, model=model)), want, rtol=RTOL
    )
    for measure in (gfem.dissipated_power, gfem.electric_energy):
        a, b = measure(full, model=full_model), measure(half, model=model)
        assert set(a) == set(b)
        for region in a:
            np.testing.assert_allclose(float(b[region]), float(a[region]), rtol=RTOL)
    np.testing.assert_allclose(
        complex(gfem.region_mean(half, "core")),
        complex(gfem.region_mean(full, "core")),
        rtol=RTOL,
    )
    # the per-element mean stays per meshed element, with no image factor
    means = np.asarray(gfem.element_mean(half, "core"))
    assert means.shape == (len(model.mesh.elements("core")),)
    assert means.shape[0] < len(full_model.mesh.elements("core"))


# --- V6: a source on the planes --------------------------------------------------

from symmetry_cases import (  # noqa: E402
    BOX_F,
    BOX_SOURCE_Z,
    source_box_mesh,
    source_box_model,
    source_box_planes,
)

# The quarter box is the full box's meshed part (the cells are its mirror
# images), so a source on the axis of both planes loads a quarter of itself
# and its field and emitted power are the full box's.
# On the axis of both planes: a z dipole (tangential to PMC planes), and a z
# line current across the air.
AXIS = (0.0, 0.0, BOX_SOURCE_Z * 1e-6)
SOURCES = (
    gfem.ElectricDipole("dipole", position=AXIS, moment=(0.0, 0.0, 1e-15)),
    gfem.LineCurrent(
        "line",
        start=(0.0, 0.0, 0.5e-6),
        end=(0.0, 0.0, 1.1e-6),
        current=1e-3,
    ),
)


@pytest.fixture(scope="module")
def boxes(tmp_path_factory):
    """Full and quarter source box, models and driven results."""
    folder = tmp_path_factory.mktemp("boxes")
    out = {}
    for name, half_x, half_y in (("full", False, False), ("quarter", True, True)):
        mesh = source_box_mesh(folder / f"{name}.msh", half_x=half_x, half_y=half_y)
        model = source_box_model(mesh, source_box_planes(half_x=half_x, half_y=half_y))
        result = gfem.solve(
            model,
            gfem.Driven([BOX_F], sources=SOURCES, keep_fields=True),
            options=gfem.SolverOptions(order=2, linear_solver="direct"),
        )
        out[name] = (model, result)
    return out


def test_a_source_on_two_planes_loads_a_quarter_of_itself(boxes):
    from gfem._engine.dipoles import point_loads
    from gfem._engine.driven import driven_operator
    from gfem._engine.probe import Layout

    def shares(model):
        op = driven_operator(model, 2)
        layout = Layout(support=("air", "pml"), excluded=(), space="hcurl", order=2)
        loads = point_loads(model, list(SOURCES), layout, op.space, (BOX_F,))
        return loads

    full = shares(boxes["full"][0])
    quarter = shares(boxes["quarter"][0])
    # a meshed share of exactly 2^-k: a power of two scales a float exactly
    assert full.share[0] == 1.0
    # the dipole is the first column's only point; the line's points sum to 1/4
    assert quarter.share[0] == 0.25
    assert quarter.share[1:].sum() == pytest.approx(0.25, rel=0, abs=1e-12)
    assert full.share[1:].sum() == pytest.approx(1.0, rel=0, abs=1e-12)


@pytest.mark.parametrize("name", ["dipole", "line"])
def test_emitted_power_of_a_source_on_two_planes_is_the_full_boxs(boxes, name):
    _, full = boxes["full"]
    _, quarter = boxes["quarter"]
    want = float(np.asarray(full.emitted_power[name])[0])
    got = float(np.asarray(quarter.emitted_power[name])[0])
    assert want > 0.0
    # measured: 2e-14 relative (dipole), 1e-15 (line); the bound is the
    # conditioning one
    np.testing.assert_allclose(got, want, rtol=RTOL)


@pytest.mark.parametrize("name", ["dipole", "line"])
def test_the_field_of_a_source_on_two_planes_is_the_full_boxs(boxes, name):
    _, full = boxes["full"]
    _, quarter = boxes["quarter"]
    rng = np.random.default_rng(5)
    # points in all four quadrants of the air, off the planes
    points = rng.uniform((-0.5e-6, -0.5e-6, 0.5e-6), (0.5e-6, 0.5e-6, 1.1e-6), (40, 3))
    want = np.asarray(full.e_field(BOX_F, name).at(points))
    got = np.asarray(quarter.e_field(BOX_F, name).at(points))
    # measured: 1.2e-14 of the largest |E|
    np.testing.assert_allclose(got, want, rtol=0, atol=RTOL * np.abs(want).max())


def test_the_gradient_of_a_line_currents_power_is_the_full_boxs(boxes):
    # P is quadratic in the current, so dP/dI = 2 P / I, the same for the full
    # and the quarter box: an independent value for both. The solve adds one
    # transposed solve; 1e-7 is the bound of the other gradient checks above.
    amplitude = 1e-3

    def power(model, current):
        line = gfem.LineCurrent(
            "line", start=(0.0, 0.0, 0.5e-6), end=(0.0, 0.0, 1.1e-6), current=current
        )
        result = gfem.solve(
            model,
            gfem.Driven([BOX_F], sources=[line]),
            options=gfem.SolverOptions(order=2, linear_solver="direct"),
        )
        return result.emitted_power["line"][0]

    values = {}
    for name in ("full", "quarter"):
        model = boxes[name][0]
        value, slope = jax.value_and_grad(lambda i, m=model: power(m, i))(
            jnp.asarray(amplitude)
        )
        np.testing.assert_allclose(
            float(slope), 2 * float(value) / amplitude, rtol=1e-7
        )
        values[name] = (float(value), float(slope))
    np.testing.assert_allclose(values["quarter"], values["full"], rtol=1e-7)
