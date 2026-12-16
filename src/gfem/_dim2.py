"""The refusals of features with no path on a mesh of dimension 2.

On a 2D mesh, a feature that only has a tetrahedral path raises
`NotImplementedError` before any of its code runs, naming the remedy: a
supported option, or the slab model through `gfem.Mesh.from_gmsh_cross_section`.
Each table holds one entry per refused feature, so giving a feature its 2D path
deletes its entry.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from gfem._boundaries import (
    Conductor,
    Convection,
    FixedTemperature,
    FloquetPort,
    HeatFlux,
    Impedance,
    LumpedPort,
    Periodic,
    Radiation,
    ThermalContact,
    WavePort,
)
from gfem._checks import is_traced
from gfem._materials import Material, MaterialField

if TYPE_CHECKING:
    from gfem.mesh import Mesh
    from gfem.model import Model
    from gfem.options import SolverOptions

SLAB = "read the section as a slab with gfem.Mesh.from_gmsh_cross_section"
_PAIRS = (
    "A 2D cell takes one gfem.Periodic pair of lines (a 1D grating, periodic "
    "along the pair), with an in-plane wave vector along it. A 2D photonic "
    f"crystal, with two pairs, runs as a slab one element thick: {SLAB}."
)
_CONICAL = (
    "A 2D cell takes a wave vector in its plane, along the periodic pair. "
    "Conical incidence (a nonzero z component of the wave vector) runs on the "
    f"slab: pair the grating's two walls and its end faces with gfem.Periodic, "
    f"give the z component, and {SLAB}."
)
_THERMAL = f"Thermal problems on a cross-section run on the slab: {SLAB}."
_SHEET = (
    "Name a perfect conductor's line PEC, or mesh a lossy metal as an area of "
    f"its own with a conducting Material; or {SLAB}."
)
_GEOMETRY = "Change the geometry in gmsh and read the mesh again."
_BANDS = (
    "A 2D photonic crystal runs as a slab one element thick: PEC faces give the "
    f"Ez bands, natural faces the Hz bands; {SLAB}."
)


def _refusal(what: str, remedy: str) -> NotImplementedError:
    return NotImplementedError(f"{what} is not available on a 2D mesh. {remedy}")


def _named(item: Any) -> str:
    """``LumpedPort 'p1'`` or ``Conductor on 'strip'``."""
    name = getattr(item, "name", None)
    what = type(item).__name__
    if name is not None:
        return f"{what} {name!r}"
    return f"{what} on {getattr(item, 'surface', None)!r}"


#: Boundaries and ports with no 2D path: (refused?, what, remedy), first match.
_ITEMS: tuple[tuple[Callable[[Any], bool], Callable[[Any], str], str], ...] = (
    (
        lambda i: isinstance(i, LumpedPort),
        _named,
        f"Feed the line with a WavePort on a straight exterior line, or {SLAB}.",
    ),
    (
        lambda i: isinstance(i, (Conductor, Impedance)) and i.fill is not None,
        lambda i: f"A SheetField on {_named(i)}",
        f"A patterned sheet needs the slab: {SLAB}.",
    ),
    (lambda i: isinstance(i, (Conductor, Impedance)), _named, _SHEET),
    (
        lambda i: isinstance(
            i, (FixedTemperature, Convection, Radiation, ThermalContact, HeatFlux)
        ),
        _named,
        _THERMAL,
    ),
    (
        lambda i: isinstance(i, WavePort) and i.voltage_path is not None,
        lambda i: f"{_named(i)} with a voltage_path",
        (
            "A line port's mode carries 1 W/m and its S-parameters need no "
            "reference impedance: leave it out."
        ),
    ),
)


def refuse_anisotropic(model: Model) -> None:
    """Raise for an anisotropic material of a 2D model an EM rule is about to read.

    The 2D electromagnetic rules (`gfem.Driven`, `gfem.PortMode`) solve a
    scalar field with one value per property; a piezoelectric solve reads the
    tensors itself, so it does not call this.

    Raises:
        NotImplementedError: A region's material is anisotropic.
    """
    if model.mesh.dim != 2:
        return
    for region, material in model.materials.items():
        if isinstance(material, Material) and not material.isotropic:
            raise _refusal(
                f"The anisotropic material of {region!r}",
                f"Give it one value per property, or {SLAB}.",
            )
        if isinstance(material, MaterialField) and material.axes is not None:
            raise _refusal(
                f"The anisotropic material field of {region!r}",
                f"Build the field without axes, or {SLAB}.",
            )


def refuse_model(
    mesh: Mesh,
    items: tuple[Any, ...],
    excluded: tuple[tuple[Any, ...], ...],
    pml: Any = None,
) -> None:
    """Raise for a `gfem.Model` part with no 2D path, on a 2D mesh.

    Args:
        mesh: The model's mesh.
        items: The boundaries and ports.
        excluded: The ``excluded=`` entries of each physics.
        pml: The user's ``pml=``.

    Raises:
        NotImplementedError: A part has no 2D path; the message names the remedy.
    """
    if mesh.dim != 2:
        return
    pairs = [i for i in items if isinstance(i, Periodic)]
    if len(pairs) > 1:
        named = ", ".join(repr(i.surfaces) for i in pairs)
        raise _refusal(f"{len(pairs)} periodic pairs ({named})", _PAIRS)
    for item in items:
        for refused, what, remedy in _ITEMS:
            if refused(item):
                raise _refusal(what(item), remedy)
    if pml is not None:
        regions = ", ".join(map(repr, pml.regions))
        raise _refusal(
            f"A perfectly matched layer (gfem.PML on {regions})",
            f"Close the domain with gfem.Absorbing on its outer lines, or {SLAB}.",
        )
    for entries in excluded:
        for entry in entries:
            if not isinstance(entry, str):
                raise _refusal(
                    f"{entry!r} in excluded=",
                    "Name the enclosed areas as regions of their own and exclude "
                    "them by name: excluded=('name', ...).",
                )


#: Problem types with no 2D solve, by class name. A `PortMode` solves the mode
#: of a line port (every wave port of a 2D model is one).
_PROBLEMS = {
    "DCConduction": f"DC conduction on a cross-section runs on the slab: {SLAB}.",
    "SteadyThermal": _THERMAL,
    "ElectroThermal": _THERMAL,
    "TransientThermal": _THERMAL,
    "DriftDiffusion": f"Drift-diffusion on a cross-section runs on the slab: {SLAB}.",
}


def _moved(mesh: Mesh) -> bool:
    """Whether the nodes are traced or moved from the imported ones."""
    nodes = mesh.nodes
    return is_traced(nodes) or not np.array_equal(nodes, mesh.imported_nodes)


def refuse_solve(model: Model, problem: Any, options: SolverOptions, comm: Any) -> None:
    """Raise for a `gfem.solve` on a 2D mesh that has no 2D path.

    Raises:
        NotImplementedError: An input or the problem type has no 2D path; the
            message names the remedy.
    """
    if model.mesh.dim != 2:
        return
    # one check per refused input, in order
    if comm is not None:
        raise _refusal(
            "A solve under several processes (comm= or mpiexec/srun)",
            "Solve on one process: leave comm out and run without mpiexec or srun.",
        )
    from gfem._linalg import KRYLOV_KINDS  # loads NGSolve, which `import gfem` defers

    eigenmode = type(problem).__name__ == "Eigenmode"
    if options.linear_solver in KRYLOV_KINDS:
        raise _refusal(
            f"linear_solver={options.linear_solver!r}",
            # a 2D eigenmode solve refuses petsc too
            'Use linear_solver="direct" or "auto".'
            if eigenmode
            else 'Use linear_solver="direct", "auto" or "petsc".',
        )
    if options.device != "cpu":
        raise _refusal(f"device={options.device!r}", 'Solve on device="cpu".')
    wave_vector = getattr(problem, "wave_vector", None)
    if wave_vector is not None:
        paired = bool(model.periodic_translations)
        if eigenmode or not paired:
            raise _refusal(
                "A wave vector (wave_vector=)",
                _BANDS
                if eigenmode
                else "A 2D model without a gfem.Periodic pair is solved at normal "
                "incidence: leave wave_vector out. "
                f"For oblique or conical incidence, {SLAB}.",
            )
        # a traced vector's values are read by the rule once they are concrete
        if not is_traced(wave_vector) and float(np.asarray(wave_vector)[2]) != 0.0:
            raise _refusal("A wave vector with a z component", _CONICAL)
    if _moved(model.mesh) and not getattr(problem, "_moves_nodes_2d", False):
        raise _refusal(
            "A mesh whose nodes moved from the imported ones",
            _GEOMETRY + " gfem.Driven takes moved nodes on a 2D mesh "
            "(and PortMode, Piezoelectric, MechanicalEigenmode).",
        )
    if eigenmode and (
        options.linear_solver == "petsc" or options.eigen_solver == "slepc"
    ):
        raise _refusal(
            "linear_solver='petsc'"
            if options.linear_solver == "petsc"
            else "eigen_solver='slepc'",
            'Use linear_solver="direct" and eigen_solver="arpack" (or "auto").',
        )
    name = type(problem).__name__
    if name in _PROBLEMS:
        raise _refusal(f"A {name} problem", _PROBLEMS[name])
    floquet = [p for p in model.ports if isinstance(p, FloquetPort)]
    if floquet and name != "Driven":
        raise _refusal(
            f"A {name} problem with {_named(floquet[0])}",
            "A Floquet line port is read by gfem.Driven: solve the driven "
            f"problem, or {SLAB}.",
        )
    if eigenmode and model.periodic_translations:
        raise _refusal("An eigenmode solve of a cell with a gfem.Periodic pair", _BANDS)


_HARMONICS = (
    "The cylindrical-harmonic split of a 2D scatterer is not in this version: "
    "read its extinction, absorption and scattering widths with "
    "gfem.cross_sections, or pose the scatterer on a 3D mesh."
)

#: Public entries with no 2D path, by name, and their remedies.
_ENTRIES = {
    "electromagnetic_heating": "Pose the driven solve on the slab from "
    "gfem.Mesh.from_gmsh_cross_section, the mesh the thermal problem runs on, "
    "and give incident_power_per_length=.",
    "electro_optic_shift": f"The electro-optic shift runs on the slab: {SLAB}.",
    "acousto_optic_shift": f"The acousto-optic shift runs on the slab: {SLAB}.",
    "optomechanical_overlap": f"The optomechanical overlap runs on the slab: {SLAB}.",
    "optomechanical_coupling": f"The optomechanical coupling runs on the slab: {SLAB}.",
    "brillouin_gain": f"The Brillouin gain runs on the slab: {SLAB}.",
    "interface_participation": f"For the participations, {SLAB}.",
    "characteristic_impedance": "A line port's mode carries 1 W/m and has no "
    "characteristic impedance: its S-parameters need no reference impedance. "
    "For a line's impedance, solve gfem.PortMode on its cross-section as the "
    "port face of a 3D mesh and read gfem.characteristic_impedance.",
    "refine_mesh": f"Refine the mesh in gmsh and read it again. {_GEOMETRY}",
    "error_estimate": f"Refine the mesh in gmsh and read it again. {_GEOMETRY}",
    "helmholtz_filter": "Filter the pixels of a LayerGrid instead: "
    "helmholtz_filter(grid, radius=...).",
    "wave_vector_path": _BANDS,
    "band_diagram": _BANDS,
    "multipoles": _HARMONICS,
    "current_moments": _HARMONICS,
    "far_field": "A 2D far field (scattering width per angle) is not in this "
    "version: gfem.cross_sections gives the total widths; for a pattern, sample "
    "the scattered part (result.e_field(f, source, part='scattered') or "
    "h_field) on a circle a few wavelengths out with gfem.sample.",
    "beam_coupling": "Beam coupling on a 2D model is not in this version: pose "
    "the device on a 3D mesh, or couple through a line port (port_waves).",
    "IncidentField.tabulate": "A table holds moment points of a tetrahedral "
    "mesh: solve the IncidentField it was tabulated from.",
}


def refuse_entry(mesh: Any, entry: str) -> None:
    """Raise when ``mesh`` is a 2D mesh and ``entry`` has no 2D path.

    ``mesh`` may be any user input: only a mesh of dimension 2 raises.

    Raises:
        NotImplementedError: Naming ``gfem.<entry>`` and its remedy.
    """
    if getattr(mesh, "dim", None) == 2:
        raise entry_refusal(entry)


def sliding_ports_refusal() -> NotImplementedError:
    """The error of ``boundary_morph(sliding_ports=...)`` on a 2D mesh."""
    return _refusal(
        "boundary_morph(sliding_ports=...)",
        "A line port's line is held by shape gradients: keep the moving line off "
        f"it (narrow where=), or {SLAB}.",
    )


def entry_refusal(entry: str) -> NotImplementedError:
    """The error of ``gfem.<entry>`` called on a 2D model."""
    return _refusal(f"gfem.{entry}", _ENTRIES[entry])
