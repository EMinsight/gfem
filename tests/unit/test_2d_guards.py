"""On a 2D mesh, a feature with no 2D path raises `NotImplementedError` by name.

Each message names its remedy: a supported option, or the slab model through
`gfem.Mesh.from_gmsh_cross_section`. No 3D-only code runs on a 2D model.
"""

import re
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from strip2d import write_strip

import gfem

SLAB = "Mesh.from_gmsh_cross_section"
AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = write_strip(tmp_path_factory.mktemp("strip") / "strip.msh")
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def materials():
    return {name: gfem.Material(eps_r=2.0) for name in "abc"}


@pytest.fixture(scope="module")
def model(mesh):
    return gfem.Model(mesh, materials=materials(), boundaries=(gfem.PEC("outer"),))


def _raises(remedy: str, call) -> None:
    with pytest.raises(NotImplementedError, match="2D mesh") as info:
        call()
    assert re.search(remedy, str(info.value)), str(info.value)


# --- the 2D block of Model -----------------------------------------------------

MODEL_ITEMS = {
    "lumped port": (
        {"ports": (gfem.LumpedPort("p", "ab", "+x"),)},
        r"LumpedPort.*WavePort on a straight exterior line",
    ),
    "two Periodic pairs": (
        {
            "boundaries": (
                gfem.Periodic(("ab", "cb")),
                gfem.Periodic(("outer", "ab")),
            )
        },
        rf"2 periodic pairs.*one gfem\.Periodic pair.*photonic crystal.*{SLAB}",
    ),
    "conductor sheet": (
        {"boundaries": (gfem.Conductor("ab", 1e7),)},
        r"Conductor.*PEC.*area of its own",
    ),
    "impedance sheet": (
        {"boundaries": (gfem.Impedance("ab", resistance=50.0),)},
        r"Impedance.*PEC.*area of its own",
    ),
    "SheetField": (
        {"boundaries": (gfem.Conductor("ab", 1e7, fill=gfem.SheetField(jnp.ones(1))),)},
        rf"SheetField.*{SLAB}",
    ),
    "fixed temperature": (
        {"boundaries": (gfem.FixedTemperature("outer", temperature=300.0),)},
        rf"FixedTemperature.*{SLAB}",
    ),
    "convection": (
        {"boundaries": (gfem.Convection("outer", coefficient=10.0, ambient=300.0),)},
        rf"Convection.*{SLAB}",
    ),
    "radiation": (
        {"boundaries": (gfem.Radiation("outer", emissivity=0.5, ambient=300.0),)},
        rf"Radiation.*{SLAB}",
    ),
    "heat flux": (
        {"boundaries": (gfem.HeatFlux("outer", flux=1.0),)},
        rf"HeatFlux.*{SLAB}",
    ),
    "enclosed_by": (
        {"excluded": (gfem.enclosed_by("ab"),)},
        r"enclosed_by.*excluded=\('name', \.\.\.\)",
    ),
    "voltage_path": (
        {"ports": (gfem.WavePort("p", "outer", voltage_path=((0, 0, 0), (1, 0, 0))),)},
        r"voltage_path.*leave it out",
    ),
    "perfectly matched layer": (
        {"pml": gfem.PML("c")},
        rf"perfectly matched layer \(gfem\.PML on 'c'\).*gfem\.Absorbing.*{SLAB}",
    ),
}


@pytest.mark.parametrize("item", MODEL_ITEMS)
def test_a_model_on_a_2d_mesh_refuses_by_name(mesh, item):
    change, remedy = MODEL_ITEMS[item]
    mats = materials() | change.get("materials", {})
    kwargs = {k: v for k, v in change.items() if k != "materials"}
    _raises(remedy, lambda: gfem.Model(mesh, materials=mats, **kwargs))


def test_a_model_on_a_2d_mesh_builds_with_pec_and_named_exclusions(mesh):
    model = gfem.Model(
        mesh,
        materials=materials(),
        boundaries=(gfem.PEC("outer"),),
        excluded=("c",),
    )
    assert model.mesh.dim == 2
    assert model.excluded == ("c",)


ANISOTROPIC = {
    "anisotropic material": (
        {"a": gfem.Material(eps_r=(2.0, 3.0, 4.0))},
        rf"anisotropic.*'a'.*one value per property.*{SLAB}",
    ),
    "anisotropic material field": (
        {"a": gfem.MaterialField(eps_r=jnp.ones((2, 3)), axes=AXES, region="a")},
        rf"anisotropic.*'a'.*axes.*{SLAB}",
    ),
}


@pytest.mark.parametrize("item", ANISOTROPIC)
def test_a_2d_electromagnetic_solve_of_an_anisotropic_material_refuses_by_name(
    mesh, item
):
    change, remedy = ANISOTROPIC[item]
    model = gfem.Model(
        mesh, materials=materials() | change, boundaries=(gfem.PEC("outer"),)
    )
    _raises(remedy, lambda: gfem.solve(model, gfem.Driven(1e9, polarization="Ez")))


@pytest.mark.parametrize("item", ANISOTROPIC)
def test_a_2d_port_mode_solve_of_an_anisotropic_material_refuses_by_name(mesh, item):
    change, remedy = ANISOTROPIC[item]
    model = gfem.Model(
        mesh, materials=materials() | change, boundaries=(gfem.PEC("outer"),)
    )
    _raises(
        remedy, lambda: gfem.solve(model, gfem.PortMode("p", 1e9, polarization="Ez"))
    )


# --- the solve entry -----------------------------------------------------------

F = 1e9

SOLVE_ITEMS = {
    "eigenmode wave_vector": (
        lambda: gfem.Eigenmode(F, polarization="Ez", wave_vector=(1.0, 0.0, 0.0)),
        {},
        rf"wave_vector.*{SLAB}",
    ),
    "eigenmode petsc": (
        lambda: gfem.Eigenmode(F, polarization="Ez"),
        {"options": gfem.SolverOptions(linear_solver="petsc")},
        r"'petsc'.*linear_solver=\"direct\".*eigen_solver=\"arpack\"",
    ),
    "eigenmode slepc": (
        lambda: gfem.Eigenmode(F, polarization="Ez"),
        {"options": gfem.SolverOptions(eigen_solver="slepc")},
        r"'slepc'.*linear_solver=\"direct\".*eigen_solver=\"arpack\"",
    ),
    "DC conduction": (
        lambda: gfem.DCConduction(["ab"]),
        {},
        rf"DCConduction.*{SLAB}",
    ),
    "steady thermal": (gfem.SteadyThermal, {}, rf"SteadyThermal.*{SLAB}"),
    "transient thermal": (
        lambda: gfem.TransientThermal(duration=1.0, steps=1),
        {},
        rf"TransientThermal.*{SLAB}",
    ),
    "wave_vector": (
        lambda: gfem.Driven(F, wave_vector=(1.0, 0.0, 0.0)),
        {},
        rf"wave_vector.*normal incidence.*{SLAB}",
    ),
    "comm": (lambda: gfem.Driven(F), {"comm": object()}, r"one process"),
    "BDDC": (
        lambda: gfem.Driven(F),
        {"options": gfem.SolverOptions(linear_solver="bddc_gmres")},
        r"'bddc_gmres'.*linear_solver=\"direct\"",
    ),
    "GPU": (
        lambda: gfem.Driven(F),
        {"options": gfem.SolverOptions(device="cuda")},
        r"'cuda'.*device=\"cpu\"",
    ),
}


@pytest.mark.parametrize("item", SOLVE_ITEMS)
def test_a_solve_on_a_2d_mesh_refuses_by_name(model, item):
    problem, kwargs, remedy = SOLVE_ITEMS[item]
    _raises(remedy, lambda: gfem.solve(model, problem(), **kwargs))


def test_a_2d_eigenmode_refuses_a_line_wave_port(mesh):
    model = gfem.Model(
        mesh,
        materials=materials(),
        ports=(gfem.WavePort("p", "outer"),),
    )
    problem = gfem.Eigenmode(F, polarization="Ez")
    _raises(
        r"WavePort.*gfem\.Absorbing.*Driven\(polarization",
        lambda: gfem.solve(model, problem),
    )


def test_a_driven_solve_on_moved_2d_nodes_runs_and_the_others_refuse_by_name(mesh):
    moved = jax.tree_util.tree_map(lambda x: 1.01 * x, mesh)
    model = gfem.Model(moved, materials=materials(), boundaries=(gfem.PEC("outer"),))
    # a Driven solve passes the entry (the strip has no port: the next check
    # refuses, and a complete solve on moved nodes is tested with the gradients)
    with pytest.raises(ValueError, match="no ports and the problem no sources"):
        gfem.solve(model, gfem.Driven(F, polarization="Ez"))
    remedy = r"moved.*gmsh.*gfem\.Driven takes moved nodes on a 2D mesh"
    _raises(remedy, lambda: gfem.solve(model, gfem.Eigenmode(F, polarization="Ez")))
    _raises(
        remedy, lambda: gfem.solve(model, gfem.Electrostatic(["a"], ground="outer"))
    )


def test_a_port_mode_solves_on_moved_2d_nodes():
    data = Path(__file__).parents[2] / "docs" / "tutorials" / "data" / "line2d.msh"
    line = gfem.Mesh.from_gmsh(data, length_unit="mm")
    model = gfem.Model(
        jax.tree_util.tree_map(lambda x: 1.01 * x, line),
        materials={"feed": gfem.Material(eps_r=4.0), "design": gfem.Material()},
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )
    result = gfem.solve(model, gfem.PortMode("p1", 50e9, polarization="Ez"))
    assert np.isfinite(np.asarray(result.gamma)).all()


# --- measurements and other entries ----------------------------------------------


def field_on(mesh):
    return gfem.Field(
        coefficients=jnp.zeros(len(mesh.nodes), complex),
        mesh=mesh,
        quantity="E",
        unit="V/m",
        space="h1",
        order=1,
        support=("a", "b", "c"),
        omega=2 * np.pi * F,
    )


def line_port_mode():
    """A port mode result whose field has a 2-component normal: a line port's."""
    return gfem.PortModeResult(
        port="p",
        mode=1,
        frequency=jnp.array([F]),
        gamma=jnp.array([1j]),
        Z_PV=jnp.array([np.nan]),
        residual=jnp.zeros(1),
        solved=jnp.array([True]),
        e_field=types.SimpleNamespace(normal=(1.0, 0.0)),
    )


ENTRIES = {
    "electromagnetic_heating": (
        lambda model: gfem.electromagnetic_heating(
            object.__new__(gfem.DrivenResult),
            model=model,
            frequency=F,
            incident_power=1.0,
        ),
        r"electromagnetic_heating.*from_gmsh_cross_section.*incident_power_per",
    ),
    "electro_optic_shift": (
        lambda model: gfem.electro_optic_shift(
            model, field_on(model.mesh), port="p", frequency=F
        ),
        rf"electro_optic_shift.*{SLAB}",
    ),
    "interface_participation": (
        lambda model: gfem.interface_participation(
            gfem.EigenmodeResult(
                omega=jnp.array([2j * np.pi * F]),
                error=jnp.zeros(1),
                e_fields=(field_on(model.mesh),),
                materials=model.materials,
            ),
            "ab",
            1e-9,
            4.0,
        ),
        rf"interface_participation.*{SLAB}",
    ),
    "characteristic_impedance": (
        lambda _model: gfem.characteristic_impedance(
            line_port_mode(), voltage_path=((0, 0, 0), (1, 0, 0))
        ),
        r"characteristic_impedance.*1 W/m.*no reference impedance",
    ),
    "refine_mesh": (
        lambda model: gfem.refine_mesh(model, gfem.Driven(F)),
        r"refine_mesh.*gmsh",
    ),
    "error_estimate": (
        lambda model: gfem.error_estimate(None, gfem.FieldEstimator(), model=model),
        r"error_estimate.*gmsh",
    ),
    "boundary_morph sliding_ports": (
        lambda model: gfem.shape.boundary_morph(model, "ab", sliding_ports=("p",)),
        rf"sliding_ports.*where=.*{SLAB}",
    ),
    "helmholtz_filter": (
        lambda model: gfem.design.helmholtz_filter(model.mesh, "a", radius=1e-6),
        r"helmholtz_filter.*LayerGrid",
    ),
}


@pytest.mark.parametrize("entry", ENTRIES)
def test_an_entry_on_a_2d_mesh_refuses_by_name(model, entry):
    call, remedy = ENTRIES[entry]
    _raises(remedy, lambda: call(model))


# --- backstops behind the solve entry --------------------------------------------


def test_a_planar_port_mode_space_refuses_a_section_that_is_not_planar():
    from gfem._engine.port_mode import PortModeSpace

    with pytest.raises(TypeError, match="planar PortSection"):
        PortModeSpace(types.SimpleNamespace(), 1)


def test_a_driven_solve_on_a_2d_mesh_needs_a_polarization(mesh):
    model = gfem.Model(
        mesh, materials=materials(), ports=(gfem.WavePort("p", "outer"),)
    )
    with pytest.raises(ValueError, match=r'Driven\(polarization="Ez"\).*"Hz"'):
        gfem.solve(model, gfem.Driven(F))


# --- the table of refused entries ------------------------------------------------

#: Keys that reach ``refuse_entry`` through a variable of the caller, not a
#: module constant: the call sites' names, with the keys they pass checked by
#: the ``_ENTRIES`` loop below.
DYNAMIC = {"who", "entry", "caller.owner"}


def _entry_keys():
    """The keys of every ``refuse_entry``/``entry_refusal`` call of ``src/gfem``.

    Returns:
        ``(keys, dynamic)``: the string keys, resolved through the module's
        constants (``_PATH``, ``_OWNER``), and the arguments that are neither.
    """
    import ast
    import importlib
    from pathlib import Path

    root = Path(gfem.__file__).parent
    keys, dynamic = set(), set()
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        module = None
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                continue
            index = {"refuse_entry": 1, "entry_refusal": 0}.get(node.func.id)
            if index is None or len(node.args) <= index:
                continue
            arg = node.args[index]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                keys.add(arg.value)
            elif isinstance(arg, ast.Name) and arg.id.strip("_").isupper():
                if module is None:
                    name = ".".join(path.relative_to(root.parent).with_suffix("").parts)
                    module = importlib.import_module(name)
                keys.add(getattr(module, arg.id))
            else:
                dynamic.add(ast.unparse(arg))
    return keys, dynamic


def test_every_refused_entry_has_a_row():
    from gfem._dim2 import _ENTRIES, entry_refusal

    keys, dynamic = _entry_keys()
    assert keys, "the grep found no refused entry"
    # the arguments the grep cannot resolve are the callers' variables that
    # the table loop below covers; a new one must be listed
    assert dynamic <= DYNAMIC, dynamic - DYNAMIC
    for key in sorted(keys | set(_ENTRIES)):
        assert isinstance(entry_refusal(key), NotImplementedError), key


@pytest.mark.parametrize("entry", ["far_field", "beam_coupling"])
def test_far_field_and_beam_coupling_on_a_2d_result_are_not_implemented(model, entry):
    # a 2D result's model reaches the entry guard before any field is read
    result = object.__new__(gfem.DrivenResult)
    calls = {
        "far_field": lambda: gfem.far_field(result, "w", [0.0], [0.0], model=model),
        "beam_coupling": lambda: gfem.beam_coupling(result, "w", None, model=model),
    }
    with pytest.raises(NotImplementedError, match=rf"gfem\.{entry}.*2D mesh"):
        calls[entry]()
