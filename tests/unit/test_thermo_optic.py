"""`gfem.thermo_optic_shift` and `gfem.Model.with_temperature_rise`.

A silicon core in oxide under a heater on a small cross-section slab: the
heater is excluded from electromagnetic solves, so the port's section is
the oxide and the core. The shift is first order in the rise from one mode
solve, so it is exactly linear in the rise and in dn/dT; the
re-solve checks live in tests/verification/test_thermo_optic.py.
"""

import dataclasses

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
    "loss",
    [
        {"tan_delta": 1e-3},
        {"conductivity": 1e-3},
        {"eps_r": N_OX**2 * (1 - 1e-4j)},
        {"eps_r": LAW},
    ],
    ids=["tan_delta", "conductivity", "complex_eps_r", "law"],
)
def test_a_lossy_coefficient_region_gives_a_complex_shift(mesh, steady, loss):
    # the coupling region may be lossy (a field holds a complex eps_r, a
    # Material any other loss): the factor 2 n0~ dn/dT is complex
    kind = gfem.MaterialField if np.iscomplexobj(loss.get("eps_r")) else gfem.Material
    clad = kind(
        **{"eps_r": N_OX**2, **loss},
        thermal_conductivity=1.38,
        thermo_optic_coefficient=DN_OX,
    )
    model = _model(mesh, {**_materials(), "clad": clad})
    shift = gfem.thermo_optic_shift(model, steady.rise, port="p", frequency=FREQUENCY)
    assert np.iscomplexobj(np.asarray(shift.delta_n_eff))
    assert np.iscomplexobj(np.asarray(shift.n_eff))


def test_a_blend_end_in_the_coefficient_region_raises(mesh, steady):
    ends = [
        gfem.Material(eps_r=LAW, thermo_optic_coefficient=DN_OX),
        gfem.Material(eps_r=LAW, thermo_optic_coefficient=DN_SI),
    ]
    blend = gfem.MaterialField.interpolate(
        jnp.full(len(mesh.elements("clad")), 0.5), *ends
    )
    model = _model(mesh, {**_materials(), "clad": blend})
    with pytest.raises(NotImplementedError, match=r"'clad'.*density blend"):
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
def test_a_traced_loss_of_the_coefficient_region_differentiates(mesh, steady, name):
    # the core carries dn/dT: its loss enters the index change and the mode
    def phase(x):
        loss = {"eps_r": N_SI**2 - 1j * x} if name == "complex_eps_r" else {name: x}
        return jnp.imag(_phase_of(mesh, steady, **loss))

    g = jax.grad(phase)(0.0)
    assert np.isfinite(g)
    # The loss moves the permittivity by d eps / dx = N_SI^2 (tan_delta),
    # 1 / (omega eps_0) (conductivity) or 1 (complex eps_r): a share
    # d eps / (N_SI^2 dx) of it. Measured |g| / |phase| = 0.25 times that
    # share in all three cases; the gate is 0.1 times, 2.5 times below the
    # measure and 15 orders above the round-off of a vanishing derivative.
    share = {
        "tan_delta": 1.0,
        "conductivity": 1
        / (2 * np.pi * FREQUENCY * scipy.constants.epsilon_0 * N_SI**2),
        "complex_eps_r": 1 / N_SI**2,
    }[name]
    scale = abs(complex(_phase_of(mesh, steady)))
    assert abs(g) > 0.1 * share * scale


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


# --- a lossy section ---------------------------------------------------------------

#: A lossy cladding without a coefficient (loss tangent 0.05: the mode's
#: attenuation is some 1e-2 of its index, far above the solver's round-off and
#: far from a leaky mode).
LOSS = 0.05


def _lossy_model(mesh, tan=LOSS, core_eps=N_SI**2, thermal=False):
    extra = {"mass_density": 2200.0, "specific_heat": 700.0} if thermal else {}
    clad = gfem.Material(
        eps_r=N_OX**2, tan_delta=tan, thermal_conductivity=1.38, **extra
    )
    core = gfem.Material(
        eps_r=core_eps,
        thermal_conductivity=90.0,
        thermo_optic_coefficient=DN_SI,
        **extra,
    )
    heater = gfem.Material(thermal_conductivity=28.0, **extra)
    return _model(mesh, {"clad": clad, "core": core, "heater": heater})


@pytest.fixture(scope="module")
def lossy(mesh, steady):
    model = _lossy_model(mesh)
    return gfem.thermo_optic_shift(model, steady.rise, port="p", frequency=FREQUENCY)


def test_a_lossless_section_stays_real(shift):
    assert np.isrealobj(np.asarray(shift.n_eff))
    assert np.isrealobj(np.asarray(shift.delta_n_eff))
    assert np.isrealobj(np.asarray(shift.phase_per_length))
    assert np.isrealobj(np.asarray(shift.trace()._weights))
    assert "j" not in repr(shift)


def test_a_lossy_cladding_makes_the_shift_and_the_index_complex(lossy):
    assert np.iscomplexobj(np.asarray(lossy.n_eff))
    assert np.iscomplexobj(np.asarray(lossy.delta_n_eff))
    assert np.iscomplexobj(np.asarray(lossy.phase_per_length))
    assert np.iscomplexobj(np.asarray(lossy.trace()._weights))
    # e^{+i omega t}: a lossy mode decays
    assert np.asarray(lossy.n_eff).imag < 0
    assert float(np.asarray(lossy.delta_n_eff).real) > 0
    k0 = 2 * np.pi / WAVELENGTH
    np.testing.assert_allclose(
        lossy.phase_per_length, k0 * lossy.delta_n_eff, rtol=1e-14
    )
    assert "j" in repr(lossy)


def test_a_lossy_trace_samples_the_complex_phase_per_length(steady, lossy):
    np.testing.assert_allclose(
        lossy.trace()._sample(None, steady.rise), lossy.phase_per_length, rtol=1e-12
    )


def test_a_transient_solve_records_the_real_part_of_a_lossy_trace(mesh):
    # a trace is a functional of a real temperature: the solve records the real
    # part (the phase) of the complex trace
    model = _lossy_model(mesh, thermal=True)
    bare = gfem.thermo_optic_shift(model, None, port="p", frequency=FREQUENCY)
    problem = gfem.TransientThermal(
        _heat(1.0), duration=5e-6, steps=4, traces={"phase": bare.trace()}
    )
    result = gfem.solve(model, problem)
    end = result.kept_times[-1]
    expected = gfem.thermo_optic_shift(
        model, result.rise(end), port="p", frequency=FREQUENCY
    ).phase_per_length
    recorded = np.asarray(result.traces["phase"])
    assert np.isrealobj(recorded)
    assert recorded[0] == 0.0
    # one linear functional applied twice: the same operations up to the sums'
    # order (a few ulp of 1e3 terms)
    np.testing.assert_allclose(recorded[-1], np.real(expected), rtol=1e-10)


def test_a_lossy_shift_equals_the_two_solve_central_difference(mesh):
    # A uniform rise on the core (the only region with dn/dT) changes its
    # permittivity by 2 n0 dn/dT per kelvin, so the shift per kelvin is
    # 2 n0 dn/dT times d n_eff / d eps_core, the central difference of two full
    # mode solves at eps_core +- h. Truncation h^2 |n'''| / 6, round-off
    # 1.5 delta |n| / h with delta ~ 1e-12 (separate solves). Measured relative
    # error of the real part (0.153) and absolute error of the imaginary part
    # (1.6e-3) at h = 3e-2, 1e-2, 3e-3, 1e-3:
    # 1.1e-6, 1.2e-7, 1.1e-8, 1.2e-9 and 1.5e-8, 1.7e-9, 1.5e-10, 1.7e-11:
    # the h^2 law, truncation. At h = 3e-3 the truncation is 1.1e-8 relative;
    # the round-off bound 1.5e-12 * 3 / 3e-3 / 0.153 = 1e-8 is above what the
    # law leaves (nothing measurable), so the real part is gated at their sum,
    # 3e-8. The round-off of a complex eigenvalue has an arbitrary phase, so
    # the imaginary part carries the same absolute error delta |n| / h =
    # 1.5e-12 * 3.4 / 3e-3 = 1.7e-9 as the real part, plus the truncation
    # 1.5e-10: gated at their sum rounded up, 2e-9.
    k0 = 2 * np.pi / WAVELENGTH

    def n_eff(d):
        model = _lossy_model(mesh, core_eps=N_SI**2 + d)
        result = gfem.solve(model, gfem.PortMode("p", FREQUENCY))
        return complex(np.asarray(result.gamma)[0] / (1j * k0))

    model = _lossy_model(mesh)
    bare = gfem.thermo_optic_shift(model, None, port="p", frequency=FREQUENCY)
    per_kelvin = np.sum(np.asarray(bare.trace()._weights)) / k0
    predicted = complex(per_kelvin) / (2 * N_SI * DN_SI)
    h = 3e-3
    difference = (n_eff(h) - n_eff(-h)) / (2 * h)
    assert abs(predicted.imag) > 1e-3 * abs(predicted.real)
    np.testing.assert_allclose(difference.real, predicted.real, rtol=3e-8)
    np.testing.assert_allclose(difference.imag, predicted.imag, rtol=0, atol=2e-9)


def _lossy_core_model(mesh, **core):
    clad = gfem.Material(eps_r=N_OX**2, thermal_conductivity=1.38)
    kind = gfem.MaterialField if np.iscomplexobj(core["eps_r"]) else gfem.Material
    core = kind(thermal_conductivity=90.0, thermo_optic_coefficient=DN_SI, **core)
    heater = gfem.Material(thermal_conductivity=28.0)
    return _model(mesh, {"clad": clad, "core": core, "heater": heater})


#: The lossy coefficient region's loss tangent (the core carries dn/dT).
CORE_TAN = 0.01


def test_a_lossy_coefficient_region_shift_equals_the_two_solve_central_difference(
    mesh,
):
    # A uniform rise of 1 K on the core (the only region with dn/dT) changes its
    # complex permittivity by c = 2 n0~ dn/dT, n0~ = sqrt(eps~), eps~ =
    # eps_r (1 - i tan) (the permittivity the port mode reads), so the shift per
    # kelvin is d n_eff / d eps~ times c: the central difference of two full
    # mode solves at eps~ +- h c (n_eff is holomorphic in eps~). |h c| stays far
    # below |Im eps~| = 0.12, so the lower solve is no gain medium. Truncation
    # h^2 |n'''| / 6, round-off delta |n| / h with delta ~ 1e-12 (separate
    # solves differ by that); h in kelvin (|c| = 1.3e-3 per kelvin). Measured
    # at h = 20, 10, 5 K: the real part's relative error 8.2e-7, 2.0e-7,
    # 5.1e-8 (the h^2 law: truncation) and the imaginary part's absolute error
    # 1.1e-11, 2.8e-12, 7e-13. At h = 5 K the round-off of the difference,
    # 2 delta |n| / (2 h) = 6e-13 absolute (3e-9 of the real part 2.0e-4), adds
    # to the truncation: gates 2 x truncation + round-off, 1.1e-7 relative on
    # the real part and 2e-12 absolute on the imaginary one.
    k0 = 2 * np.pi / WAVELENGTH
    eps0 = N_SI**2 * (1 - 1j * CORE_TAN)
    c = 2 * np.sqrt(eps0) * DN_SI

    def n_eff(h):
        model = _lossy_core_model(mesh, eps_r=complex(eps0 + h * c))
        result = gfem.solve(model, gfem.PortMode("p", FREQUENCY))
        return complex(np.asarray(result.gamma)[0] / (1j * k0))

    model = _lossy_core_model(mesh, eps_r=N_SI**2, tan_delta=CORE_TAN)
    bare = gfem.thermo_optic_shift(model, None, port="p", frequency=FREQUENCY)
    predicted = complex(np.sum(np.asarray(bare.trace()._weights))) / k0
    h = 5.0
    difference = (n_eff(h) - n_eff(-h)) / (2 * h)
    assert abs(predicted.imag) > 1e-3 * abs(predicted.real)
    np.testing.assert_allclose(difference.real, predicted.real, rtol=1.1e-7)
    np.testing.assert_allclose(difference.imag, predicted.imag, rtol=0, atol=2e-12)


def test_a_conductive_coefficient_region_shift_equals_the_two_solve_central_difference(
    mesh,
):
    # As the loss-tangent region above, with the loss a conductivity: eps~ =
    # eps_r - i sigma / (omega eps_0), sigma chosen for Im eps~ = -0.12. The
    # uniform 1 K rise changes eps~ by c = 2 n0~ dn/dT, n0~ = sqrt(eps~), and
    # the shift per kelvin is d n_eff / d eps~ times c, the central difference
    # of two full mode solves at eps~ +- h c (n_eff is holomorphic in eps~);
    # |h c| = 0.026 stays far below |Im eps~| = 0.12, so the lower solve is no
    # gain medium. Truncation h^2 |n'''| / 6, round-off delta |n| / h with
    # delta ~ 1e-12 (separate solves); h in kelvin (|c| = 1.3e-3 per kelvin).
    # Measured at h = 20, 10, 5 K: the real part's relative error 8.1e-7,
    # 2.0e-7, 5.1e-8 and the imaginary part's absolute error 1.1e-11, 2.8e-12,
    # 7.0e-13 (the h^2 law: truncation; nearly the numbers of the loss-tangent
    # region, whose eps~ is nearly the same). The gate is at h = 20 K, where the
    # truncation is 66 times the imaginary part's round-off bound 1.7e-13
    # (delta |n| / h; it is 1 times at 5 K): 2 x truncation + round-off, 1.7e-6
    # relative on the real part (round-off 8.6e-10 relative) and 2.4e-11
    # absolute on the imaginary one.
    k0 = 2 * np.pi / WAVELENGTH
    sigma = 0.12 * 2 * np.pi * FREQUENCY * scipy.constants.epsilon_0
    eps0 = N_SI**2 - 1j * 0.12
    c = 2 * np.sqrt(eps0) * DN_SI

    def n_eff(h):
        model = _lossy_core_model(mesh, eps_r=complex(eps0 + h * c))
        result = gfem.solve(model, gfem.PortMode("p", FREQUENCY))
        return complex(np.asarray(result.gamma)[0] / (1j * k0))

    model = _lossy_core_model(mesh, eps_r=N_SI**2, conductivity=sigma)
    bare = gfem.thermo_optic_shift(model, None, port="p", frequency=FREQUENCY)
    predicted = complex(np.sum(np.asarray(bare.trace()._weights))) / k0
    h = 20.0
    difference = (n_eff(h) - n_eff(-h)) / (2 * h)
    assert abs(predicted.imag) > 1e-3 * abs(predicted.real)
    np.testing.assert_allclose(difference.real, predicted.real, rtol=1.7e-6)
    np.testing.assert_allclose(difference.imag, predicted.imag, rtol=0, atol=2.4e-11)


def _lossy_phase(mesh, steady, clad, **core):
    values = {
        "eps_r": N_SI**2,
        "thermal_conductivity": 90.0,
        "thermo_optic_coefficient": DN_SI,
    } | core
    materials = {
        **_materials(),
        "clad": gfem.MaterialField(thermal_conductivity=1.38, **clad),
        "core": gfem.MaterialField(**values),
    }
    return gfem.thermo_optic_shift(
        _model(mesh, materials), steady.rise, port="p", frequency=FREQUENCY
    ).phase_per_length


@pytest.mark.parametrize("part", [jnp.real, jnp.imag], ids=["re", "im"])
def test_a_lossy_phase_gradient_matches_finite_differences(mesh, steady, part):
    # Gradients of Re and Im of the phase per length in the core's permittivity
    # (a lossless region), in the cladding's loss tangent and in the imaginary
    # part of its permittivity (the lossy region). Fourth-order differences:
    # truncation h^4 J^(5)/30, round-off 1.5 delta |J| / h, delta ~ 1e-12 of
    # one mode solve. The steps are the measured truncation-limited ones.
    def of_eps(x):
        return part(
            _lossy_phase(mesh, steady, {"eps_r": N_OX**2, "tan_delta": LOSS}, eps_r=x)
        )

    def of_tan(x):
        return part(
            _lossy_phase(mesh, steady, {"eps_r": jnp.asarray(N_OX**2), "tan_delta": x})
        )

    def of_imag(x):
        return part(_lossy_phase(mesh, steady, {"eps_r": N_OX**2 - 1j * x}))

    assert_gradient_matches(
        of_eps, jnp.asarray(N_SI**2), [np.asarray(1.0)], step=4e-3 * N_SI**2
    )
    step = 5e-4 if part is jnp.imag else 1e-3
    assert_gradient_matches(of_tan, jnp.asarray(LOSS), [np.asarray(1.0)], step=step)
    assert_gradient_matches(of_imag, jnp.asarray(0.1), [np.asarray(1.0)], step=1e-3)


@pytest.mark.parametrize("part", [jnp.real, jnp.imag], ids=["re", "im"])
def test_a_lossy_coefficient_region_gradient_matches_finite_differences(
    mesh, steady, part
):
    # Gradients of Re and Im of the phase per length in the loss of the core,
    # the region that carries dn/dT: its loss tangent (at 0.01) and the
    # imaginary part of its permittivity (at 0.12, the same loss). The loss
    # enters the mode and the factor 2 n0~ dn/dT. Fourth-order differences:
    # truncation h^4 J^(5)/30, round-off 1.5 delta |J| / h with delta ~ 1e-12
    # of one mode solve and |J| = 190 / m the complex phase per length, in each
    # part. Relative to the derivative that bound is 1.0e-7 (Re in tan, 2.7 / m
    # at h = 1e-3), 6e-9 (Im in tan, 47 / m), 1.3e-7 (Re in Im eps, 0.23 / m at
    # h = 1e-2) and 7e-9 (Im in Im eps, 3.9 / m). Measured relative error at
    # h = 2e-3, 1e-3, 5e-4 in tan: Re 9.6e-11, 5.4e-11, 3.6e-11, Im 3.3e-10,
    # 2.7e-11, 8.2e-12 (the h^4 law); at h = 2e-2, 1e-2, 5e-3 in Im eps: Re
    # 3.4e-11, 1.2e-10, 2.9e-11, Im 1.6e-10, 1.6e-11, 7.6e-12. Truncation under
    # 2e-10 at the steps used: 2 x truncation + round-off is under 1.4e-7, far
    # below the 1e-6 gate.
    def of_tan(x):
        return part(_phase_of(mesh, steady, tan_delta=x))

    def of_imag(x):
        return part(_phase_of(mesh, steady, eps_r=N_SI**2 - 1j * x))

    assert_gradient_matches(of_tan, jnp.asarray(CORE_TAN), [np.asarray(1.0)], step=1e-3)
    assert_gradient_matches(of_imag, jnp.asarray(0.12), [np.asarray(1.0)], step=1e-2)


def test_traced_nodes_on_a_lossy_section_raise(mesh, steady):
    model = _lossy_model(mesh)

    def phase(nodes):
        moved = model.replace(mesh=Mesh(nodes, mesh._topology))
        shift = gfem.thermo_optic_shift(
            moved, steady.rise, port="p", frequency=FREQUENCY
        )
        return jnp.real(shift.phase_per_length)

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"lossy section.*not available.*stop_gradient",
    ):
        jax.grad(phase)(jnp.asarray(mesh.nodes))


def test_a_lithium_niobate_law_core_shifts_as_the_frozen_core(mesh, steady):
    from gfem import materials

    axes = ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))

    def run(ln):
        core = dataclasses.replace(ln, thermal_conductivity=5.6)
        model = _model(mesh, {**_materials(None, DN_OX), "core": core})
        return gfem.thermo_optic_shift(
            model, steady.rise, port="p", frequency=FREQUENCY
        )

    frozen = run(materials.lithium_niobate(frequency=FREQUENCY, axes=axes))
    law = run(materials.lithium_niobate(axes=axes))
    # the laws' values at f equal the frozen principal values to 1e-14, so the
    # two shifts are two port-mode solves of tensors equal to round-off: direct
    # solves differ by about 1e-12 relative; any law counts lossy, so the law's
    # result is complex with an imaginary part of round-off size
    np.testing.assert_allclose(np.real(law.n_eff), frozen.n_eff, rtol=1e-11)
    np.testing.assert_allclose(np.real(law.delta_n_eff), frozen.delta_n_eff, rtol=1e-11)
    assert abs(np.imag(law.delta_n_eff)) <= 1e-12 * abs(float(frozen.delta_n_eff))
    assert abs(np.imag(law.n_eff)) <= 1e-12 * float(frozen.n_eff)


def test_a_law_tensor_on_a_coefficient_region_raises(mesh, steady):
    from gfem import materials

    axes = ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    clad = dataclasses.replace(
        materials.lithium_niobate(axes=axes),
        thermal_conductivity=1.38,
        thermo_optic_coefficient=DN_OX,
    )
    model = _model(mesh, {**_materials(), "clad": clad})
    with pytest.raises(NotImplementedError, match="anisotropic"):
        gfem.thermo_optic_shift(model, steady.rise, port="p", frequency=FREQUENCY)
