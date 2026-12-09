"""Readers that do not support symmetry planes refuse them, naming what and why.

Each message names the reader, the plane and the follow-up.

Every guard row runs on a half-plate model, or on a result or mode of one; the
guard fires before any other argument is read, so those take placeholders. A
plain (full-plate) twin of each call must not trip the guard. The upstream
rows (periodic cells, Floquet ports, non-electromagnetic problems) refuse at
`gfem.Model` construction or in `check_problem`.
"""

import types

import cad_cases as cc
import pytest
from symmetry_cases import (
    F,
    box_mesh,
    plate_mesh,
    plate_model,
    plate_planes,
)

import gfem
from gfem import _symmetry
from gfem.problems import check_problem

OPTIONS = gfem.SolverOptions(order=2)
REMEDY = "model.replace(symmetry_planes=())"
# the half plate's mesh is in um; a section keeps no mesh and names it in m
PLANE_MODEL = "the PMC symmetry plane x = 0 um"
PLANE_SECTION = "the PMC symmetry plane x = 0 m"
HZ = 1.9e14


def _namespace(model):
    """The model with a driven result and a port mode of one tiny solve each."""
    result = gfem.solve(
        model, gfem.Driven(F[:1], excite="p1", keep_fields=True), options=OPTIONS
    )
    mode = gfem.solve(model, gfem.PortMode("p1", F[:1]), options=OPTIONS)
    return types.SimpleNamespace(model=model, result=result, mode=mode)


@pytest.fixture(scope="module")
def half(tmp_path_factory):
    folder = tmp_path_factory.mktemp("guard_half")
    mesh = plate_mesh(folder / "half.msh", half_x=True)
    return _namespace(plate_model(mesh, plate_planes(half_x=True)))


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    folder = tmp_path_factory.mktemp("guard_plain")
    return _namespace(plate_model(plate_mesh(folder / "full.msh")))


# (id, who, follow-up, {carrier kind: call(namespace)}); the placeholders are
# never read, as the guard comes first
_Q = None
ROWS = [
    (
        "with_temperature_rise",
        "Model.with_temperature_rise",
        "thermal coupling with symmetry planes",
        {"model": lambda h: h.model.with_temperature_rise(_Q)},
    ),
    (
        "thermo_optic.with_temperature_rise",
        "Model.with_temperature_rise",
        "thermal coupling with symmetry planes",
        {"model": lambda h: gfem.thermo_optic.with_temperature_rise(h.model, _Q)},
    ),
    (
        "with_carriers",
        "Model.with_carriers",
        "drift-diffusion coupling with symmetry planes",
        {"model": lambda h: h.model.with_carriers(_Q, frequency=HZ)},
    ),
    (
        "plasma_dispersion.with_carriers",
        "Model.with_carriers",
        "drift-diffusion coupling with symmetry planes",
        {
            "model": lambda h: gfem.plasma_dispersion.with_carriers(
                h.model, _Q, None, HZ, "soref"
            )
        },
    ),
    (
        "multipoles",
        "gfem.multipoles",
        "multipoles with symmetry planes",
        {
            "model": lambda h: gfem.multipoles(_Q, "x", model=h.model),
            "result": lambda h: gfem.multipoles(h.result, "x", model=_Q),
        },
    ),
    (
        "current_moments",
        "gfem.current_moments",
        "current moments with symmetry planes",
        {
            "model": lambda h: gfem.current_moments(_Q, "x", model=h.model),
            "result": lambda h: gfem.current_moments(h.result, "x", model=_Q),
        },
    ),
    (
        "beam_coupling",
        "gfem.beam_coupling",
        "beam coupling on a half port section",
        {
            "model": lambda h: gfem.beam_coupling(_Q, "x", _Q, model=h.model),
            "result": lambda h: gfem.beam_coupling(h.result, "x", _Q, model=_Q),
        },
    ),
    (
        "cascade",
        "gfem.cascade",
        "mode overlaps on half port sections",
        {
            "result": lambda h: gfem.cascade([h.result], {}),
            "block": lambda h: gfem.cascade([(h.result, {})], {}),
        },
    ),
    (
        "acousto_optic_shift",
        "gfem.acousto_optic_shift",
        "acousto-optics with symmetry planes",
        {
            "model": lambda h: gfem.acousto_optic_shift(h.model, _Q),
            "mode": lambda h: gfem.acousto_optic_shift(_Q, _Q, mode=h.mode),
        },
    ),
    (
        "electro_optic_shift",
        "gfem.electro_optic_shift",
        "electro-optics with symmetry planes",
        {"model": lambda h: gfem.electro_optic_shift(h.model, _Q)},
    ),
    (
        "thermo_optic_shift",
        "gfem.thermo_optic_shift",
        "thermo-optics with symmetry planes",
        {"model": lambda h: gfem.thermo_optic_shift(h.model, _Q)},
    ),
    (
        "route_phase",
        "gfem.route_phase",
        "thermo-optics with symmetry planes",
        {"model": lambda h: gfem.route_phase(h.model, _Q, routes={})},
    ),
    (
        "plasma_dispersion_shift",
        "gfem.plasma_dispersion_shift",
        "plasma dispersion with symmetry planes",
        {"model": lambda h: gfem.plasma_dispersion_shift(h.model, _Q)},
    ),
    (
        "kerr_nonlinearity",
        "gfem.kerr_nonlinearity",
        "nonlinear overlaps with symmetry planes",
        {
            "model": lambda h: gfem.kerr_nonlinearity(h.model, _Q),
            "mode": lambda h: gfem.kerr_nonlinearity(_Q, h.mode),
        },
    ),
    (
        "free_carriers",
        "gfem.free_carriers",
        "nonlinear overlaps with symmetry planes",
        {
            "model": lambda h: gfem.free_carriers(h.model, _Q),
            "mode": lambda h: gfem.free_carriers(_Q, h.mode),
        },
    ),
    (
        "kerr_coupling",
        "gfem.kerr_coupling",
        "nonlinear overlaps with symmetry planes",
        {
            "model": lambda h: gfem.kerr_coupling(h.model, _Q),
            "mode": lambda h: gfem.kerr_coupling(_Q, [h.mode]),
        },
    ),
    (
        "raman_gain",
        "gfem.raman_gain",
        "nonlinear overlaps with symmetry planes",
        {
            "model": lambda h: gfem.raman_gain(h.model, _Q),
            "mode": lambda h: gfem.raman_gain(_Q, [h.mode]),
        },
    ),
    (
        "three_wave_coupling",
        "gfem.three_wave_coupling",
        "nonlinear overlaps with symmetry planes",
        {
            "model": lambda h: gfem.three_wave_coupling(h.model, _Q),
            "mode": lambda h: gfem.three_wave_coupling(_Q, [h.mode]),
        },
    ),
    (
        "second_harmonic",
        "gfem.second_harmonic",
        "nonlinear overlaps with symmetry planes",
        {
            "model": lambda h: gfem.second_harmonic(h.model, _Q, _Q),
            "mode": lambda h: gfem.second_harmonic(_Q, h.mode, _Q),
        },
    ),
    (
        "second_order_polarization",
        "gfem.second_order_polarization",
        "nonlinear overlaps with symmetry planes",
        {"model": lambda h: gfem.second_order_polarization(h.model, _Q)},
    ),
    (
        "Pump",
        "gfem.Pump",
        "nonlinear overlaps with symmetry planes",
        {"result": lambda h: gfem.Pump(h.result, F[0])},
    ),
    (
        "spdc",
        "gfem.spdc",
        "nonlinear overlaps with symmetry planes",
        {
            "model": lambda h: gfem.spdc(h.model, _Q, _Q, _Q),
            "mode": lambda h: gfem.spdc(_Q, _Q, h.mode, _Q),
        },
    ),
    (
        "sfwm",
        "gfem.sfwm",
        "nonlinear overlaps with symmetry planes",
        {
            "model": lambda h: gfem.sfwm(h.model, _Q, _Q, _Q),
            "mode": lambda h: gfem.sfwm(_Q, h.mode, _Q, _Q),
        },
    ),
    (
        "optomechanical_overlap",
        "gfem.optomechanical_overlap",
        "optomechanics with symmetry planes",
        {
            "model": lambda h: gfem.optomechanical_overlap(
                h.model, _Q, port="p1", frequency=HZ
            )
        },
    ),
    (
        "optomechanical_coupling",
        "gfem.optomechanical_coupling",
        "optomechanics with symmetry planes",
        {
            "model": lambda h: gfem.optomechanical_coupling(
                h.model, _Q, port="p1", frequency=HZ
            )
        },
    ),
    (
        "brillouin_gain",
        "gfem.brillouin_gain",
        "optomechanics with symmetry planes",
        {"model": lambda h: gfem.brillouin_gain(h.model, _Q, port="p1", frequency=HZ)},
    ),
    (
        "electromagnetic_heating",
        "gfem.electromagnetic_heating",
        "electromagnetic heating with symmetry planes",
        {
            "model": lambda h: gfem.electromagnetic_heating(
                _Q, model=h.model, frequency=F[0]
            ),
            "result": lambda h: gfem.electromagnetic_heating(
                h.result, model=_Q, frequency=F[0]
            ),
        },
    ),
    (
        "heat_flow",
        "gfem.heat_flow",
        "thermal problems with symmetry planes",
        {"model": lambda h: gfem.heat_flow(_Q, _Q, model=h.model)},
    ),
    (
        "heat_flow_per_length",
        "gfem.heat_flow_per_length",
        "thermal problems with symmetry planes",
        {"model": lambda h: gfem.heat_flow_per_length(_Q, _Q, model=h.model)},
    ),
]

CASES = [
    pytest.param(who, follow, kind, call, id=f"{name}-{kind}")
    for name, who, follow, calls in ROWS
    for kind, call in calls.items()
]


@pytest.mark.parametrize(("who", "follow", "kind", "call"), CASES)
def test_guard_row_refuses_planes(half, who, follow, kind, call):
    with pytest.raises(NotImplementedError) as info:
        call(half)
    message = str(info.value)
    assert message.startswith(f"{who}: a model with symmetry planes (")
    # a model and a kept field know their mesh's unit; a port mode field's
    # section does not and names its planes in m
    assert (PLANE_SECTION if kind == "mode" else PLANE_MODEL) in message
    assert f"({follow})" in message
    assert REMEDY in message


@pytest.mark.parametrize(
    "call", [c.values[3] for c in CASES], ids=[c.id for c in CASES]
)
def test_guard_row_passes_a_plain_model(plain, call):
    # the placeholders fail later, for another reason: never with the guard's
    with pytest.raises(Exception) as info:  # the type does not matter
        call(plain)
    assert "symmetry planes" not in str(info.value)


def test_the_row_count_is_every_guarded_reader_entry_point():
    # the thermal and the carrier couplings have two entry points each (4),
    # the field readers from multipoles to electromagnetic_heating one name
    # each (23) and the heat flow readers two (heat_flow,
    # heat_flow_per_length); cad_morph is tested below
    names = {name for name, *_ in ROWS}
    assert len(names) == len(ROWS) == 4 + 23 + 2


# --- the helper ----------------------------------------------------------------


def test_refuse_planes_reads_models_fields_results_and_sequences(half, plain):
    refuse = _symmetry.refuse_planes
    field = half.result.e_field(F[0], "p1")
    port_field = half.mode.e_field
    for subject in (
        half.model,
        field,
        port_field,
        half.mode,
        half.result,
        [plain.model, half.mode],
        {"a": plain.result, "b": field},
        (plain.model, (half.model,)),
    ):
        with pytest.raises(NotImplementedError, match="symmetry plane x = 0"):
            refuse(subject, "gfem.reader", "a follow-up")


def test_refuse_planes_lets_plain_subjects_and_other_values_pass(plain):
    refuse = _symmetry.refuse_planes
    for subject in (
        None,
        1.0,
        "model",
        plain.model,
        plain.result,
        plain.mode,
        plain.mode.e_field,
        [plain.model, plain.result, None],
    ):
        refuse(subject, "gfem.reader", "a follow-up")


def test_refuse_planes_names_every_plane_once(tmp_path):
    mesh = plate_mesh(tmp_path / "q.msh", half_x=True, half_y=True)
    model = plate_model(mesh, plate_planes(half_x=True, half_y=True))
    with pytest.raises(NotImplementedError) as info:
        _symmetry.refuse_planes([model, model], "gfem.reader", "f")
    assert str(info.value).count("symmetry plane x = 0 um") == 1
    assert "the PEC symmetry plane y = 5 um" in str(info.value)
    assert str(info.value).startswith(
        "gfem.reader: a model with symmetry planes (the PMC symmetry plane x = 0 um, "
    )


# --- cad_morph ----------------------------------------------------------------------


def test_cad_morph_refuses_a_model_with_planes():
    def make_model(mesh):
        return gfem.Model(
            mesh,
            materials={"core": gfem.Material(eps_r=3.9), "clad": gfem.Material()},
            symmetry_planes=gfem.SymmetryPlane("x", "PMC"),
        )

    with pytest.raises(
        NotImplementedError, match=r"gfem.shape.cad_morph: a model with symmetry planes"
    ) as info:
        gfem.shape.cad_morph(
            cc.strip_build(0.5), {"width": cc.W0, "height": cc.T0}, make_model
        )
    assert "(CAD morphing with symmetry planes)" in str(info.value)
    assert "the PMC symmetry plane x = 0 um" in str(info.value)
    assert REMEDY in str(info.value)


# --- upstream refusals: periodic cells, Floquet ports, other physics -----------


@pytest.fixture(scope="module")
def cell_mesh(tmp_path_factory):
    def surface(c):
        if abs(c[0]) < 1e-9:
            return "left"
        if abs(c[0] - 2) < 1e-9:
            return "right"
        return "top" if abs(c[2] - 1) < 1e-9 else ""

    return box_mesh(
        tmp_path_factory.mktemp("guard_cell") / "c.msh",
        surface=surface,
        y=(0.0, 1.0),
    )


@pytest.mark.parametrize(
    ("readers", "boundaries", "ports"),
    [
        # bloch_wave_vector, propagating_orders, band_diagram, wave_vector_path,
        # BandDiagram.e_field start from a periodic cell
        ("the periodic-cell readers", [gfem.Periodic(("left", "right"))], []),
        # the diffraction functions start from a Floquet-port model
        (
            "the diffraction readers",
            [],
            [gfem.FloquetPort("top_te", "top", polarization="TE")],
        ),
    ],
    ids=["periodic", "floquet"],
)
def test_periodic_and_floquet_models_refuse_planes_at_build(
    cell_mesh, readers, boundaries, ports
):
    with pytest.raises(NotImplementedError, match="symmetry plane y = 0 m") as info:
        gfem.Model(
            cell_mesh,
            materials={"box": gfem.Material()},
            symmetry_planes=gfem.SymmetryPlane("y", "PMC"),
            boundaries=boundaries,
            ports=ports,
        )
    assert REMEDY in str(info.value), readers


_PROBLEMS = [
    # the conduction and piezoelectric problems
    gfem.DCConduction(terminals={"top": "top"}),
    gfem.Piezoelectric(1e9, terminals={"top": "top"}),
    # the other single-physics problems
    gfem.Electrostatic(terminals={"top": "top"}),
    gfem.SteadyThermal(),
    gfem.TransientThermal(duration=1.0, steps=2),
    gfem.DriftDiffusion(gfem.Doping.uniform("box", dopant="donor", density=1e24)),
    gfem.KerrDriven(1e14, incident_power=1e-3, excite="p1"),
    gfem.MechanicalEigenmode(1e9),
]


@pytest.mark.parametrize("problem", _PROBLEMS, ids=lambda p: type(p).__name__)
def test_non_electromagnetic_problems_refuse_planes(cell_mesh, problem):
    model = gfem.Model(
        cell_mesh,
        materials={"box": gfem.Material()},
        symmetry_planes=gfem.SymmetryPlane("y", "PMC"),
    )
    with pytest.raises(NotImplementedError, match=type(problem).__name__) as info:
        check_problem(problem, model)
    assert REMEDY in str(info.value)
