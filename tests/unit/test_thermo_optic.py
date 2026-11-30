"""`gfem.thermo_optic_shift` and `gfem.Model.with_temperature_rise`.

A silicon core in oxide under a heater on a small cross-section slab: the
heater is excluded from electromagnetic solves, so the port's section is
the oxide and the core. The shift is first order in the rise from one mode
solve, so it is exactly linear in the rise and in dn/dT; the
re-solve checks live in tests/verification/test_thermo_optic.py.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants
import thermal_cases as tc
from finite_differences import (
    assert_gradient_matches,
    assert_keeps_cells,
    unit_directions,
)

import gfem
from gfem import _probe
from gfem._optical_shift import _section, _wave_port
from gfem.mesh import Mesh

WAVELENGTH = 1.55e-6
FREQUENCY = scipy.constants.c / WAVELENGTH
N_SI, N_OX = 3.4777, 1.444
DN_SI, DN_OX = 1.86e-4, 1.0e-5
#: A section: oxide cladding, a 500 x 220 nm silicon core, a heater above.
RECTS = [
    (-1.75, -1.0, 1.75, 1.8, "clad", None),
    (-0.25, 0.0, 0.25, 0.22, "core", 0.05),
    (-0.5, 1.5, 0.5, 1.65, "heater", 0.1),
]
BOTTOM = [(lambda p: abs(p[1] + 1.0) < 1e-9, "bottom")]
#: A permittivity law (lossless here): the shift refuses any law.
LAW = gfem.PermittivityLaw(
    eps_inf=N_OX**2,
    terms=[gfem.Lorentz(delta_eps=0.1, resonance_frequency=1e12, damping=0.0)],
)


def _materials(dn_core=DN_SI, dn_clad=DN_OX, **clad):
    return {
        "clad": gfem.Material(
            eps_r=N_OX**2,
            thermal_conductivity=1.38,
            thermo_optic_coefficient=dn_clad,
            **clad,
        ),
        "core": gfem.Material(
            eps_r=N_SI**2, thermal_conductivity=90.0, thermo_optic_coefficient=dn_core
        ),
        "heater": gfem.Material(thermal_conductivity=28.0),
    }


def _model(mesh, materials):
    return gfem.Model(
        mesh,
        materials=materials,
        boundaries=[gfem.FixedTemperature("bottom", temperature=300.0)],
        ports=[gfem.WavePort("p", "front")],
        excluded={"em": ["heater"]},
    )


def _heat(power_per_length):
    return gfem.HeatSource.uniform("heater", power_per_length=power_per_length)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("thermo_optic") / "section.msh"
    return tc.section(path, RECTS, 0.3, BOTTOM)


@pytest.fixture(scope="module")
def model(mesh):
    return _model(mesh, _materials())


@pytest.fixture(scope="module")
def steady(model):
    return gfem.solve(model, gfem.SteadyThermal(_heat(1.0)))


@pytest.fixture(scope="module")
def shift(model, steady):
    return gfem.thermo_optic_shift(model, steady.rise, port="p", frequency=FREQUENCY)


def test_the_shift_is_linear_in_the_rise(model, shift):
    doubled = gfem.solve(model, gfem.SteadyThermal(_heat(2.0)))
    twice = gfem.thermo_optic_shift(model, doubled.rise, port="p", frequency=FREQUENCY)
    np.testing.assert_allclose(twice.delta_n_eff, 2 * shift.delta_n_eff, rtol=1e-12)
    np.testing.assert_allclose(
        twice.phase_per_length, 2 * shift.phase_per_length, rtol=1e-12
    )
    np.testing.assert_allclose(twice.n_eff, shift.n_eff, rtol=1e-12)


def test_the_shift_is_linear_in_the_coefficient(mesh, steady, shift):
    def delta(dn_core, dn_clad):
        model = _model(mesh, _materials(dn_core, dn_clad))
        result = gfem.thermo_optic_shift(
            model, steady.rise, port="p", frequency=FREQUENCY
        )
        return float(result.delta_n_eff)

    core, clad = delta(DN_SI, None), delta(None, DN_OX)
    np.testing.assert_allclose(core + clad, float(shift.delta_n_eff), rtol=1e-12)
    np.testing.assert_allclose(delta(3 * DN_SI, None), 3 * core, rtol=1e-12)
    # the core carries almost all of it (0.988 on the femwell heater)
    assert 0.9 < core / float(shift.delta_n_eff) < 1.0


def test_a_positive_coefficient_gives_a_positive_phase(mesh, steady, shift):
    assert float(shift.delta_n_eff) > 0
    assert float(shift.phase_per_length) > 0
    k0 = 2 * np.pi / WAVELENGTH
    np.testing.assert_allclose(
        shift.phase_per_length, k0 * shift.delta_n_eff, rtol=1e-14
    )
    # the mode is the core's: between the oxide and silicon indices
    assert N_OX < float(shift.n_eff) < N_SI
    negative = _model(mesh, _materials(-DN_SI, -DN_OX))
    cooled = gfem.thermo_optic_shift(
        negative, steady.rise, port="p", frequency=FREQUENCY
    )
    assert float(cooled.phase_per_length) < 0


def test_p_pi_is_half_a_wavelength_over_the_slope(steady, shift):
    # pi P' / phase_per_length, the slope s = delta_n_eff per W/m
    p_pi = np.pi * steady.power_per_length / shift.phase_per_length
    slope = shift.delta_n_eff / steady.power_per_length
    np.testing.assert_allclose(p_pi, WAVELENGTH / (2 * slope), rtol=1e-12)


def test_without_a_rise_the_shift_gives_the_mode_and_the_trace(model, steady, shift):
    bare = gfem.thermo_optic_shift(model, None, port="p", frequency=FREQUENCY)
    assert bare.delta_n_eff is None
    assert bare.phase_per_length is None
    np.testing.assert_allclose(bare.n_eff, shift.n_eff, rtol=1e-12)
    trace = bare.trace()
    assert isinstance(trace, gfem.thermal.Trace)
    assert trace.unit == "rad/m"
    assert "'p'" in repr(trace)
    # the trace's value on a rise is the shift's phase per length
    value = trace._sample(None, steady.rise)
    np.testing.assert_allclose(value, shift.phase_per_length, rtol=1e-12)


def test_a_section_without_a_coefficient_raises_naming_the_port(mesh, steady):
    model = _model(mesh, _materials(None, None))
    with pytest.raises(ValueError, match=r"wave port 'p'.*thermo_optic_coefficient"):
        gfem.thermo_optic_shift(model, steady.rise, port="p", frequency=FREQUENCY)


@pytest.mark.parametrize(
    ("loss", "match"),
    [
        ({"tan_delta": 1e-3}, "tan_delta"),
        ({"conductivity": 1e-3}, "conductivity"),
        ({"eps_r": N_OX**2 * (1 - 1e-4j)}, "complex eps_r"),
        ({"eps_r": LAW}, "permittivity law"),
    ],
)
def test_a_lossy_section_raises(mesh, steady, loss, match):
    # a field holds a complex eps_r; a Material any other loss
    kind = gfem.MaterialField if np.iscomplexobj(loss.get("eps_r")) else gfem.Material
    clad = kind(
        **{"eps_r": N_OX**2, **loss},
        thermal_conductivity=1.38,
        thermo_optic_coefficient=DN_OX,
    )
    model = _model(mesh, {**_materials(), "clad": clad})
    with pytest.raises(NotImplementedError, match=rf"'clad'.*{match}.*lossless"):
        gfem.thermo_optic_shift(model, steady.rise, port="p", frequency=FREQUENCY)


def test_a_sequence_of_frequencies_raises(model, steady):
    with pytest.raises(ValueError, match=r"one frequency.*loop"):
        gfem.thermo_optic_shift(
            model, steady.rise, port="p", frequency=[FREQUENCY, 1.01 * FREQUENCY]
        )


def test_an_unknown_port_raises(model, steady):
    with pytest.raises(ValueError, match="'q'"):
        gfem.thermo_optic_shift(model, steady.rise, port="q", frequency=FREQUENCY)


def test_a_rise_that_is_no_field_raises(model):
    with pytest.raises(TypeError, match=r"scalar gfem\.Field"):
        gfem.thermo_optic_shift(model, 1.0, port="p", frequency=FREQUENCY)


def test_a_section_outside_the_rise_raises_naming_the_point(tmp_path, model):
    # a thermal model on a smaller window: the section reaches past it
    rects = [
        (-1.0, -0.5, 1.0, 0.8, "clad", None),
        (-0.25, 0.0, 0.25, 0.22, "core", 0.05),
    ]
    bottom = [(lambda p: abs(p[1] + 0.5) < 1e-9, "bottom")]
    window = tc.section(tmp_path / "window.msh", rects, 0.3, bottom)
    thermal = gfem.Model(
        window,
        materials={k: v for k, v in _materials().items() if k != "heater"},
        boundaries=[gfem.FixedTemperature("bottom", temperature=300.0)],
    )
    rise = gfem.solve(
        thermal, gfem.SteadyThermal(gfem.HeatSource.uniform("core", power_density=1e12))
    ).rise
    with pytest.raises(ValueError, match=r"wave port 'p'.*Point \(.*outside the mesh"):
        gfem.thermo_optic_shift(model, rise, port="p", frequency=FREQUENCY)


def _phase_of(mesh, steady, **core):
    """The phase per length with the core's MaterialField properties ``core``."""
    values = {
        "eps_r": N_SI**2,
        "thermal_conductivity": 90.0,
        "thermo_optic_coefficient": DN_SI,
    } | core
    model = _model(mesh, {**_materials(), "core": gfem.MaterialField(**values)})
    return gfem.thermo_optic_shift(
        model, steady.rise, port="p", frequency=FREQUENCY
    ).phase_per_length


def test_the_coefficient_differentiates(mesh, steady, shift):
    clad_only = float(_phase_of(mesh, steady, thermo_optic_coefficient=0.0))
    # linear in the core's dn/dT: the derivative is the core's share per unit
    grad = float(
        jax.grad(lambda dn: _phase_of(mesh, steady, thermo_optic_coefficient=dn))(DN_SI)
    )
    expected = (float(shift.phase_per_length) - clad_only) / DN_SI
    np.testing.assert_allclose(grad, expected, rtol=1e-9)


@pytest.mark.parametrize(
    ("name", "value", "step"),
    [("eps_r", N_SI**2, 4e-3 * N_SI**2), ("mu_r", 1.0, 4e-3)],
)
def test_the_optical_eps_and_mu_of_a_region_differentiate(
    mesh, steady, name, value, step
):
    # the mode, n0 (for eps_r) and the rise's weights all move with the input.
    # Fourth-order difference at h = 4e-3 of the value: truncation
    # ~ 1e2 (h/value)^4 = 3e-8 (the second-order constant of the response is
    # 13.7 (h/eps)^2), round-off 1.5 delta value / h with the mode solve's
    # delta = 1e-15: 4e-10, both under the 1e-6 gate (measured 5e-9, 7e-10)
    def phase(x):
        return _phase_of(mesh, steady, **{name: x})

    assert_gradient_matches(phase, jnp.asarray(value), [np.array(1.0)], step=step)


def test_a_per_element_optical_eps_differentiates(mesh, model, steady):
    n = len(model.mesh.elements("core"))
    ramp = np.linspace(-1.0, 1.0, n)
    base = N_SI**2 * (1 + 0.02 * ramp)

    def phase(eps):
        return _phase_of(mesh, steady, eps_r=eps)

    directions = unit_directions(np.random.default_rng(3), base.shape, 2)
    # unit-norm directions over the 300 core elements: each element moves by
    # h / sqrt(300) = 3e-3 at h = 5e-2, so the fourth-order truncation is far
    # below the round-off 1.5 delta J / (h |J' d|) = 1.5e-15 * 190 rad/m /
    # (5e-2 * 3e-3 rad/m) = 2e-9 (delta = 1e-15 of one mode solve; measured
    # 9e-10 and 2e-10), under the 1e-6 gate
    assert_gradient_matches(phase, jnp.asarray(base), directions, step=5e-2)


def test_a_solved_mode_serves_the_shift_and_differentiates_inside(
    mesh, model, steady, shift
):
    mode = gfem.solve(model, gfem.PortMode("p", FREQUENCY))
    # port and frequency come from the result
    again = gfem.thermo_optic_shift(model, steady.rise, mode=mode)
    # two solves of one problem: eigensolver tolerance 1e-10 over a mode gap of
    # order one, and the threaded factorization's 1e-12 scatter; gate 1e-9
    np.testing.assert_allclose(again.delta_n_eff, shift.delta_n_eff, rtol=1e-9)
    assert again.mode == shift.mode
    assert again.port == "p"
    assert again.frequency == FREQUENCY
    # the result's own number through the shift is the same mode
    np.testing.assert_allclose(again.n_eff, shift.n_eff, rtol=1e-9)

    def inside(eps):
        core = gfem.MaterialField(
            eps_r=eps, thermal_conductivity=90.0, thermo_optic_coefficient=DN_SI
        )
        solved = _model(mesh, {**_materials(), "core": core})
        found = gfem.solve(solved, gfem.PortMode("p", FREQUENCY))
        return gfem.thermo_optic_shift(solved, steady.rise, mode=found).phase_per_length

    by_number = jax.grad(lambda eps: _phase_of(mesh, steady, eps_r=eps))(N_SI**2)
    # the same mode solved inside: the same operations, in the same order
    np.testing.assert_allclose(jax.grad(inside)(N_SI**2), by_number, rtol=1e-9)


def test_a_mode_solved_outside_refuses_a_traced_optical_input(mesh, model, steady):
    mode = gfem.solve(model, gfem.PortMode("p", FREQUENCY))

    def phase(eps):
        core = gfem.MaterialField(
            eps_r=eps, thermal_conductivity=90.0, thermo_optic_coefficient=DN_SI
        )
        solved = _model(mesh, {**_materials(), "core": core})
        return gfem.thermo_optic_shift(solved, steady.rise, mode=mode).phase_per_length

    with pytest.raises(gfem.NonDifferentiableError, match=r"core.*inside the function"):
        jax.grad(phase)(N_SI**2)


def test_a_mode_result_takes_its_port_and_frequency_from_the_result(model, steady):
    mode = gfem.solve(model, gfem.PortMode("p", FREQUENCY))
    with pytest.raises(ValueError, match=r"frequency.*mode result's"):
        gfem.thermo_optic_shift(
            model, steady.rise, mode=mode, frequency=1.01 * FREQUENCY
        )
    with pytest.raises(ValueError, match=r"port 'q'.*mode result's port 'p'"):
        gfem.thermo_optic_shift(model, steady.rise, mode=mode, port="q")
    # stated and equal: accepted
    gfem.thermo_optic_shift(
        model, steady.rise, mode=mode, port="p", frequency=FREQUENCY
    )


@pytest.mark.parametrize("mode", [None, 1])
def test_a_mode_number_needs_its_port_and_frequency(model, steady, mode):
    with pytest.raises(TypeError, match="port is needed"):
        gfem.thermo_optic_shift(model, steady.rise, frequency=FREQUENCY, mode=mode)
    with pytest.raises(TypeError, match="frequency is needed"):
        gfem.thermo_optic_shift(model, steady.rise, port="p", mode=mode)


@pytest.mark.parametrize("name", ["tan_delta", "conductivity", "complex_eps_r"])
def test_a_traced_loss_of_a_section_region_raises(mesh, steady, name):
    def phase(x):
        loss = (
            {"eps_r": (N_SI**2 + 0j) * (1 + 0j * x)}
            if name == "complex_eps_r"
            else {name: x}
        )
        return _phase_of(mesh, steady, **loss)

    with pytest.raises(
        gfem.NonDifferentiableError, match=r"lossless section.*stop_gradient"
    ):
        jax.grad(phase)(0.0)


@pytest.fixture(scope="module")
def window(tmp_path_factory):
    """A second read of the section: own topology, equal node coordinates."""
    path = tmp_path_factory.mktemp("thermo_optic_window") / "section.msh"
    return tc.section(path, RECTS, 0.3, BOTTOM)


def _held_outline(nodes):
    """Mask of the nodes on the section's outer box (held fixed)."""
    x = np.asarray(nodes, float)
    return (
        (np.abs(np.abs(x[:, 0]) - 1.75e-6) < 1e-12)
        | (np.abs(x[:, 1] + 1e-6) < 1e-12)
        | (np.abs(x[:, 1] - 1.8e-6) < 1e-12)
    )


@pytest.mark.parametrize(
    ("kind", "step"), [("slide", 1e-9), ("random", 1e-10)], ids=["slide", "random"]
)
def test_the_optical_nodes_differentiate_with_the_rise_held_in_space(
    window, steady, kind, step
):
    # The optical window is another mesh than the rise's, so the rise is read
    # at the window's quadrature points (degree 2, located in the rise's
    # mesh) and the shift moves with the points, the mode and the weights.
    # The direction has unit displacement per node (not unit norm), the step
    # is that displacement. A rigid slide in y (nothing is held) at h = 1e-9
    # and a random in-plane direction with the outer box held at h = 1e-10:
    # 1e-3 of the smallest edge (5e-8 m) at the larger step is the largest
    # step that keeps every point in its rise tetrahedron (checked by
    # assert_keeps_cells at +-2h). Truncation h^4 J^(5)/30 is below 1e-12 there
    # (the probe's 4th-order and 2nd-order differences agree to 10 digits at
    # 1e-9 and 1e-10), round-off 1.5 delta / (h |J'|) with delta = 1e-15 of
    # a mode solve relative to J = 5e-5 and |J'| ~ 3e4 J: 1e-15 / (1e-9 * 3e4)
    # = 3e-11, under the 1e-6 gate.
    x0 = jnp.asarray(window.nodes)
    topo = window._topology
    d = np.zeros(x0.shape)
    if kind == "slide":
        d[:, 1] = 1.0
    else:
        d = np.random.default_rng(0).standard_normal(x0.shape)
        d[:, 2] = 0.0
        d[_held_outline(x0)] = 0.0
    optical = _model(window, _materials())

    def phase(nodes):
        moved = optical.replace(mesh=Mesh(nodes, topo))
        return gfem.thermo_optic_shift(
            moved, steady.rise, port="p", frequency=FREQUENCY
        ).phase_per_length

    faces_tets = _section(optical, _wave_port(optical, "p"))[1]
    bary, _ = _probe.engine().tetrahedron_rule(steady.rise.order)

    def points(nodes):
        corners = np.asarray(nodes)[np.asarray(window.tetrahedra)[faces_tets]]
        return np.einsum("qk,nkd->nqd", bary, corners).reshape(-1, 3)

    assert_keeps_cells(steady.rise, points, np.asarray(x0), d, step)
    assert_gradient_matches(phase, x0, [d], step=step)


def test_a_second_read_of_the_mesh_reads_the_rise_by_location(model, steady, window):
    # the rise's own mesh: the element means; a second read of the same node
    # values: located points, equal to the means (the degree-2 rule is exact
    # for the order-2 rise) to the round-off of two separate mode solves
    # (ARPACK tolerance 1e-10 over a gap of order 1), 1e-9 relative
    own = gfem.thermo_optic_shift(
        model, steady.rise, port="p", frequency=FREQUENCY
    ).phase_per_length
    other = gfem.thermo_optic_shift(
        _model(window, _materials()), steady.rise, port="p", frequency=FREQUENCY
    ).phase_per_length
    np.testing.assert_allclose(other, own, rtol=1e-9)


def test_with_temperature_rise_sets_the_heated_index(model, steady):
    hot = model.with_temperature_rise(steady.rise)
    for region, n0, dn in (("core", N_SI, DN_SI), ("clad", N_OX, DN_OX)):
        rise = np.asarray(gfem.element_mean(steady.rise, region))
        material = hot.materials[region]
        assert isinstance(material, gfem.MaterialField)
        np.testing.assert_allclose(
            np.asarray(material.eps_r), (n0 + dn * rise) ** 2, rtol=1e-14
        )
        assert float(material.thermal_conductivity) == float(
            model.materials[region].thermal_conductivity
        )
    # a region without a coefficient keeps its material
    assert hot.materials["heater"] is model.materials["heater"]


def test_a_trace_refuses_traced_optical_nodes(window):
    # the trace keeps the sampling points built from the nodes: a traced one
    # would leak out of the differentiated function into a transient solve
    optical = _model(window, _materials())
    topo = window._topology

    def phase(nodes):
        moved = optical.replace(mesh=Mesh(nodes, topo))
        bare = gfem.thermo_optic_shift(moved, None, port="p", frequency=FREQUENCY)
        bare.trace()
        return 0.0

    with pytest.raises(gfem.NonDifferentiableError, match=r"ThermoOpticShift.trace"):
        jax.grad(phase)(jnp.asarray(window.nodes))


def test_a_mode_solved_outside_refuses_a_traced_sheet_fill(tmp_path):
    # a conducting sheet 0.3 um under the core moves the mode: its fill is an
    # input of the port mode, and a field solved with constants has no
    # derivative with respect to it
    rects = [
        (-1.25, -0.6, 1.25, -0.3, "clad", None),
        (-1.25, -0.3, 1.25, 0.82, "clad", None),
        (-0.25, 0.0, 0.25, 0.22, "core", 0.05),
    ]
    sheet = [(lambda p: abs(p[1] + 0.3) < 1e-9, "sheet")]
    mesh = tc.section(tmp_path / "sheet.msh", rects, 0.3, sheet)
    n = len(mesh.elements("sheet"))
    clad = gfem.Material(eps_r=N_OX**2, thermo_optic_coefficient=DN_OX)
    core = gfem.Material(eps_r=N_SI**2, thermo_optic_coefficient=DN_SI)

    def optical(fill):
        return gfem.Model(
            mesh,
            materials={"clad": clad, "core": core},
            boundaries=[
                gfem.Conductor("sheet", 5.8e7, 1e-7, fill=gfem.SheetField(fill=fill))
            ],
            ports=[gfem.WavePort("p", "front")],
        )

    x = jnp.full(n, 0.5)
    mode = gfem.solve(optical(np.asarray(x)), gfem.PortMode("p", FREQUENCY))

    def reused(fill):
        return gfem.thermo_optic_shift(optical(fill), None, mode=mode).n_eff

    with pytest.raises(gfem.NonDifferentiableError, match=r"Conductor.*inside the"):
        jax.grad(reused)(x)
    # solved inside the function the fill differentiates; with a concrete fill
    # the reused mode is accepted
    inside = jax.grad(
        lambda fill: (
            gfem.thermo_optic_shift(
                optical(fill), None, port="p", frequency=FREQUENCY
            ).n_eff
        )
    )(x)
    assert float(jnp.linalg.norm(inside)) > 0.0
    assert np.isfinite(float(reused(np.asarray(x))))
