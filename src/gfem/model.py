"""The immutable `Model`: mesh, materials, boundaries and ports."""

from __future__ import annotations

import dataclasses
import itertools
import math
import types
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from gfem._background import Background, background_of
from gfem._boundaries import (
    PEC,
    PMC,
    Absorbing,
    Boundary,
    Conductor,
    Convection,
    FixedTemperature,
    FloquetPort,
    Gate,
    HeatFlux,
    Impedance,
    LumpedPort,
    Ohmic,
    Periodic,
    Polarity,
    Port,
    Radiation,
    Schottky,
    ThermalContact,
    WavePort,
    sheet_of,
    surfaces_of,
)
from gfem._checks import check_fixed, is_traced
from gfem._curved import refuse_model as refuse_curved
from gfem._dim2 import refuse_model
from gfem._domain import EMDomain, em_domain, enclosed_entities, physics_of
from gfem._floquet import (
    C0,
    IN_PLANE_SINE,
    FloquetFace,
    check_medium_fixed,
    floquet_face,
    floquet_surfaces,
    propagating_orders,
    surface_lead,
)
from gfem._materials import (
    Debye,
    DjordjevicSarkar,
    Drude,
    Lorentz,
    Material,
    MaterialField,
    PermittivityLaw,
    isotropic_stiffness,
)
from gfem._periodic import (
    Pairing,
    check_domain,
    check_nodes,
    check_pec,
    check_wave_vector,
    pairing,
)
from gfem._permittivity_fit import PermittivityFit, fit_permittivity
from gfem._pml import (
    PML,
    Layers,
    _length,
    check_regions,
    check_surfaces,
    derive_layers,
    describe,
    missing_background,
)
from gfem._sheet import SheetField
from gfem._symmetry import (
    SymmetryPlane,
    as_tuple,
    augmented,
    check_model,
    derive_walls,
    sorted_planes,
    split_surfaces,
)
from gfem.errors import NonDifferentiableError, RegionNotFoundError
from gfem.mesh import Mesh

if TYPE_CHECKING:
    from gfem._field import Field
    from gfem.results import DriftDiffusionResult

__all__ = [
    "PEC",
    "PMC",
    "PML",
    "Absorbing",
    "Background",
    "Boundary",
    "Conductor",
    "Convection",
    "Debye",
    "DjordjevicSarkar",
    "Drude",
    "EnclosedBy",
    "FixedTemperature",
    "FloquetPort",
    "Gate",
    "HeatFlux",
    "Impedance",
    "Lorentz",
    "LumpedPort",
    "Material",
    "MaterialField",
    "Model",
    "Ohmic",
    "Periodic",
    "PermittivityFit",
    "PermittivityLaw",
    "Port",
    "Radiation",
    "Schottky",
    "SheetField",
    "SymmetryPlane",
    "ThermalContact",
    "WavePort",
    "enclosed_by",
    "fit_permittivity",
    "isotropic_stiffness",
]

_BOUNDARY_TYPES = (
    PEC,
    PMC,
    Absorbing,
    Conductor,
    Impedance,
    Periodic,
    FixedTemperature,
    Convection,
    Radiation,
    ThermalContact,
    HeatFlux,
    Ohmic,
    Schottky,
    Gate,
)
#: The most periodic pairs a model takes (a 3D cell).
_MAX_PERIODIC_PAIRS = 3
#: Sine of the angle below which two translations count as parallel.
_PARALLEL_SINE = 1e-6
_PORT_TYPES = (LumpedPort, WavePort, FloquetPort)
#: Each physics' key in ``excluded=`` and its name in messages, in order.
_PHYSICS_NAMES = {
    "em": "electromagnetic",
    "thermal": "thermal",
    "dc_conduction": "DC conduction",
    "mechanical": "mechanical",
    "semiconductor": "semiconductor",
}
_PHYSICS = tuple(_PHYSICS_NAMES)
_KEYS = ", ".join(repr(k) for k in _PHYSICS)


@dataclasses.dataclass(frozen=True)
class EnclosedBy:
    """An ``excluded=`` entry: every volume entity enclosed by some surfaces.

    Build it with `enclosed_by`.

    Attributes:
        surfaces: The surface names that together enclose the volumes.
    """

    surfaces: tuple[str, ...]

    def __repr__(self) -> str:
        return f"enclosed_by({', '.join(repr(s) for s in self.surfaces)})"


jax.tree_util.register_static(EnclosedBy)


def enclosed_by(*surfaces: str) -> EnclosedBy:
    """Select, for ``Model(excluded=...)``, the volumes enclosed by surfaces.

    Every gmsh volume entity (elementary volume) whose whole boundary lies on
    the named surfaces is excluded, whatever region it is tagged with; the
    rest of its region keeps its material. Use it when the mesh tags a meshed
    conductor with the name of the dielectric around it (gsim does), so the
    conductor has no region name of its own: name the conductor's shell, for
    example ``enclosed_by("metal_xy", "metal_z")``.

    Args:
        *surfaces: Surface region names.

    Raises:
        ValueError: No surface was given.
        TypeError: A surface is not a name.
    """
    if not surfaces:
        raise ValueError("enclosed_by needs at least one surface name.")
    for s in surfaces:
        if not isinstance(s, str):
            raise TypeError(f"enclosed_by takes surface names, got {s!r}.")
    return EnclosedBy(tuple(surfaces))


Excluded = str | EnclosedBy


def _check_volume(mesh: Mesh, name: str, remedy: str) -> None:
    if name in mesh.volumes:
        return
    if name in mesh.surfaces:
        raise ValueError(f"{name!r} is a surface, not a volume region. {remedy}")
    raise RegionNotFoundError(name, mesh.volumes, kind="volume")


def check_surface(mesh: Mesh, name: Any, what: str, hint: str = "") -> None:
    """Check that ``name`` names a surface region of ``mesh``.

    Args:
        mesh: The mesh.
        name: The user's surface name.
        what: Who names it, opening the error messages.
        hint: The remedy appended when ``name`` is a volume.

    Raises:
        TypeError: ``name`` is not a string.
        ValueError: ``name`` is a volume region.
        RegionNotFoundError: The mesh has no region ``name``.
    """
    if not isinstance(name, str):
        raise TypeError(f"{what}: surface names are strings, got {name!r}.")
    if name in mesh.surfaces:
        return
    if name in mesh.volumes:
        raise ValueError(f"{what}: {name!r} is a volume, not a surface region.{hint}")
    raise RegionNotFoundError(name, mesh.surfaces, kind="surface")


def _as_tuple(value: Any, what: str) -> tuple:
    if isinstance(value, (list, tuple)):
        return tuple(value)
    raise TypeError(f"{what} must be a list or tuple, got {type(value).__name__}.")


def _check_physics(physics: Any, what: str) -> str:
    if physics not in _PHYSICS_NAMES:
        raise ValueError(
            f"{what}: unknown physics {physics!r}; the physics keys are {_KEYS}."
        )
    return physics


def _excluded_by_physics(excluded: Any) -> tuple[tuple, ...]:
    """``excluded=`` as one tuple per physics, in `_PHYSICS` order.

    A list or tuple excludes for electromagnetic problems only.
    """
    if not isinstance(excluded, Mapping):
        return (_as_tuple(excluded, "excluded"), *(() for _ in _PHYSICS[1:]))
    for key in excluded:
        if key not in _PHYSICS_NAMES:
            raise ValueError(
                f"excluded= has the unknown physics key {key!r}; the keys are "
                f"{_KEYS}. A list or tuple excludes for electromagnetic problems "
                "only."
            )
    return tuple(_as_tuple(excluded.get(k, ()), f"excluded[{k!r}]") for k in _PHYSICS)


@jax.tree_util.register_pytree_with_keys_class
class Model:
    """Everything physical about a device: mesh, materials, boundaries, ports.

    A model is independent of the problem type: one model feeds driven,
    eigenmode, electrostatic and port mode problems. It is validated on
    construction and immutable; derive variants with `replace` and
    `with_material`. A `Model` is a JAX
    `pytree <https://docs.jax.dev/en/latest/pytrees.html>`__:
    `jax.grad` of an objective reaches the mesh node coordinates and every
    `MaterialField` array; everything else is fixed.

    Regions are addressed by gmsh physical-group name. Every volume region
    of the electromagnetic solve domain gets a material. Exterior surfaces of
    the electromagnetic solve domain that no boundary condition or port names
    are PMC (n x H = 0) for electromagnetic problems; `default_pmc` lists
    them. Each physics solves on its own domain (``excluded=``), and each
    boundary condition is checked against its own physics' domain: thermal
    conditions (`FixedTemperature`, `Convection`, `Radiation`,
    `ThermalContact`, `HeatFlux`) against the thermal domain. Exterior
    surfaces of the thermal domain that no thermal
    condition names are insulated; `default_insulated` lists them.

    A perfectly matched layer (``pml=``) is refused with a `ValueError` when
    a region is a surface or excluded from electromagnetic solves, a layer
    tetrahedron lies inside the interior box, a side does not end on one
    plane, the layer stretches along no axis, or an `Absorbing` sits on a
    face of a layer tetrahedron; with a `NotImplementedError` for a layer
    that is not a box shell, a sheet in the layer, a lumped port or a
    Floquet face touching it, a wave port whose normal is not across the
    stretch axes it meets, or a stretch along a periodic axis.

    Example:
        A two-port microstrip on a substrate::

            model = gfem.Model(
                gfem.Mesh.from_gmsh("filter.msh"),
                materials={"substrate": gfem.Material(eps_r=4.4)},
                boundaries=[gfem.PEC("ground"), gfem.Absorbing("outer")],
                ports=[
                    gfem.LumpedPort("p1", "port1", "+z"),
                    gfem.LumpedPort("p2", "port2", "+z"),
                ],
            )

    Args:
        mesh: The mesh.
        materials: A `Material` or `MaterialField` per volume region name.
        boundaries: Boundary conditions (`PEC`, `PMC`, `Absorbing`,
            `Conductor`, `Impedance`), periodic pairs (`Periodic`, one to
            three), thermal conditions (`FixedTemperature`, `Convection`,
            `Radiation`, `ThermalContact`, `HeatFlux`) and semiconductor
            contacts (`Ohmic`, `Schottky`, `Gate`). At most one condition or
            port per physics and surface, except several wave ports
            (`WavePort`), one mode each (a shared port surface), and one
            `Radiation` beside one `Convection` (both cool the surface); an
            electromagnetic and a thermal condition may share a surface.
        ports: `LumpedPort`, `WavePort` and `FloquetPort` values; their
            order is the order of the network parameters. Several Floquet
            ports share a Floquet surface, one (order, polarization) each.
        excluded: Volumes removed from the solve domain of electromagnetic
            problems, typically meshed conductors whose shell carries a
            `Conductor` or `PEC`: volume region names, or
            ``enclosed_by(*surfaces)`` (see `enclosed_by`). A mapping with
            the keys ``"em"``, ``"thermal"``, ``"dc_conduction"``,
            ``"mechanical"`` and ``"semiconductor"`` (the regions that carry
            no carriers, which stay in the Poisson solve) sets the volumes
            removed for each physics (a missing key removes nothing); a list
            or tuple is the ``"em"``
            entry. The mechanical domain is the solid a piezoelectric
            problem solves the displacement on: every volume not excluded
            from it gives a `Material.stiffness` and a ``mass_density``, so
            exclude the air and the vacuum by name. A meshed
            conductor excluded from electromagnetic problems stays in the
            thermal domain (it is often the heater) and may carry a
            material; a region excluded from every physics has none.
        pml: A `PML` naming every perfectly matched layer region, or
            ``None``. Each layer region keeps its background material in
            ``materials``; the stretch axes and thicknesses are read from the
            mesh (see `PML`).
        background: The background stack (`Background`) of the model's
            incident fields, or one `Material` for a homogeneous one;
            ``None`` (the default) for a model without incident fields.
            Point dipoles do not need one.
        symmetry_planes: One `SymmetryPlane`, or several (at most one per
            axis): mirror planes of the device. The mesh holds one side;
            electromagnetic `Driven`, `Eigenmode` and `PortMode` solves
            treat the plane as a PEC or PMC wall; a plane declared with
            ``wall="both"`` is split: a `Driven` solve runs every parity
            sector and adds the answers (the full device's, under any
            source). Every other problem
            refuses a model with planes (``model.replace(symmetry_planes=())``
            gives the plain model). Stored as a tuple sorted by axis. The
            plane's faces become the surface region ``symmetry_x``,
            ``symmetry_y`` or ``symmetry_z`` with a derived PEC or PMC wall
            (so ``model.mesh`` is an augmented copy of the mesh), and the
            full device must equal its own image: a mesh node on the far
            side, a material tensor, a truncation layer or a background
            stack that the plane does not map onto itself is refused here,
            and a source or port at the solve, naming the region.

    Raises:
        RegionNotFoundError: A name is not a region of the mesh.
        ValueError: The model is physically inconsistent (a volume without a
            material, a symmetry plane that the device does not respect, two
            conditions of one physics on one surface (except
            several wave ports, one mode each), an absorbing boundary, a
            `Convection` or a `Radiation` on an interior surface, two touching
            `FixedTemperature` surfaces with different values, ...), an
            unknown physics key in ``excluded=``, or a `Periodic` pair's
            two meshes do not match under a translation, there are more than
            three pairs, or two translations are parallel; the message gives the remedy.
        TypeError: An argument has the wrong type.
        NotImplementedError: A `WavePort` shares a mesh node with a surface
            of a `Periodic` pair (for plane-wave incidence on a periodic
            cell, use `FloquetPort`); a `FloquetPort` surface whose rim lies
            on one pair only, with several regions behind it, or with a
            medium that is not lossless, isotropic and constant. On a 2D
            mesh, a part with no 2D path (lumped and Floquet ports,
            `Periodic`, sheets, thermal boundaries, `enclosed_by`, a
            ``voltage_path``, an anisotropic material); the message names
            the remedy.
        PortGeometryError: A `FloquetPort` surface that is not planar, or
            whose rim is not on the seams of two pairs over whole periods.

    A ``background`` raises as `Background` does: `TypeError` for a layer
    that is not a `Material`, `NotImplementedError` for one that is a
    `MaterialField`, has a permittivity law or is anisotropic.
    """

    mesh: Mesh
    materials: Mapping[str, Material | MaterialField]
    boundaries: tuple[Boundary, ...]
    ports: tuple[Port, ...]
    excluded: tuple[Excluded, ...]
    pml: PML | None
    background: Background | None
    _layers: Layers | None
    _excluded_by: tuple[tuple[Excluded, ...], ...]
    _domains: tuple[EMDomain, ...]
    _domain: EMDomain
    _periodic: tuple[Pairing, ...]
    symmetry_planes: tuple[SymmetryPlane, ...]
    _derived_walls: tuple[str, ...]
    #: A sector model's private records (`gfem._split`), empty on every other
    #: model: the planes as declared, with the split ones (``"both"``), and the
    #: wave-port Robin leads borrowed from other sectors.
    _split: tuple[SymmetryPlane, ...] = ()
    _robin_leads: tuple = ()

    def __init__(
        self,
        mesh: Mesh,
        *,
        materials: Mapping[str, Material | MaterialField],
        boundaries: Iterable[Boundary] = (),
        ports: Iterable[Port] = (),
        excluded: Iterable[Excluded] | Mapping[str, Iterable[Excluded]] = (),
        pml: PML | None = None,
        background: Background | Material | None = None,
        symmetry_planes: SymmetryPlane | Iterable[SymmetryPlane] = (),
    ) -> None:
        """Validate and build the model (see the class docstring)."""
        self._build(
            mesh=mesh,
            materials=materials,
            boundaries=boundaries,
            ports=ports,
            excluded=excluded,
            pml=pml,
            background=background,
            symmetry_planes=symmetry_planes,
            domains=None,
        )

    def _build(
        self,
        *,
        mesh,
        materials,
        boundaries,
        ports,
        excluded,
        pml,
        background,
        domains,
        layers=None,
        symmetry_planes=(),
    ) -> None:
        if not isinstance(mesh, Mesh):
            raise TypeError(
                f"Model needs a gfem.Mesh, got {type(mesh).__name__}; read one "
                "with gfem.Mesh.from_gmsh(path)."
            )
        if pml is not None and not isinstance(pml, PML):
            raise TypeError(
                "Model: pml takes one gfem.PML naming every layer region, got "
                f"{type(pml).__name__}; write pml=gfem.PML(('pml_x', 'pml_y'))."
            )
        by = _excluded_by_physics(excluded)
        if mesh.curved:
            # before any check that reads corner geometry; malformed arguments
            # are left to the checks below
            listed = (list, tuple)
            refuse_curved(
                mesh,
                tuple(boundaries) if isinstance(boundaries, listed) else (),
                tuple(ports) if isinstance(ports, listed) else (),
                pml,
                materials if isinstance(materials, dict) else {},
            )
        if mesh.dim == 2:
            items = (*_as_tuple(boundaries, "boundaries"), *_as_tuple(ports, "ports"))
            refuse_model(mesh, items, by, pml)
        mesh, planes = _with_planes(mesh, symmetry_planes)
        if domains is None:
            # physics with the same exclusions share one domain
            keys = [frozenset(_excluded_entities(mesh, e)) for e in by]
            # carriers live in the Poisson (electromagnetic) domain only: what
            # it excludes, the carrier domain excludes too
            semi = _PHYSICS.index("semiconductor")
            keys[semi] = keys[semi] | keys[0]
            built = {k: em_domain(mesh, set(k)) for k in dict.fromkeys(keys)}
            domains = tuple(built[k] for k in keys)
            if not any(d.active.any() for d in domains):
                raise ValueError(
                    "Every volume is excluded from every physics, so there is "
                    "nothing left to solve on. Exclude only the meshed "
                    "conductors."
                )
        set_ = object.__setattr__
        set_(self, "mesh", mesh)
        set_(self, "excluded", by[0])
        set_(self, "_excluded_by", by)
        set_(self, "_domains", domains)
        set_(self, "_domain", domains[0])
        everywhere = set.intersection(*(self._fully_excluded(p) for p in _PHYSICS))
        set_(
            self,
            "materials",
            _materials(mesh, materials, everywhere, self._fully_excluded("em"), pml),
        )
        set_(self, "pml", pml)
        set_(self, "background", background_of(background))
        if pml is not None:
            check_regions(mesh, pml, self._fully_excluded("em"))
            if layers is None:
                layers = derive_layers(mesh, pml, self._domain.active)
        set_(self, "_layers", layers if pml is not None else None)
        user = _items(boundaries, _BOUNDARY_TYPES, "boundaries")
        set_(self, "ports", _items(ports, _PORT_TYPES, "ports"))
        set_(self, "symmetry_planes", planes)
        # the walls of the planes follow the user's items
        walls = derive_walls(mesh, planes, user, self.ports)
        set_(self, "boundaries", (*user, *walls))
        set_(self, "_derived_walls", tuple(w.surface for w in walls))
        check_model(self)
        self._check_surfaces()
        set_(self, "_periodic", self._check_periodic())
        if self._layers is not None:
            check_surfaces(
                mesh,
                self._layers,
                boundaries=self.boundaries,
                ports=self.ports,
                domain=self._domain,
                pairs=self._periodic,
            )

    # --- validation -----------------------------------------------------------

    def _domain_of(self, physics: str) -> EMDomain:
        """The solve domain of ``physics`` (a key of `_PHYSICS_NAMES`)."""
        return self._domains[_PHYSICS.index(physics)]

    def _fully_excluded(self, physics: str) -> set[str]:
        """Volume regions with no element left in the solve domain of ``physics``."""
        active = self._domain_of(physics).active
        return {
            name
            for name in self.mesh.volumes
            if not active[self.mesh.elements(name)].any()
        }

    def _check_surfaces(self) -> None:
        mesh = self.mesh
        names = [p.name for p in self.ports]
        for name in names:
            if names.count(name) > 1:
                raise ValueError(
                    f"Port name {name!r} is used twice; port names must be unique."
                )
        taken: dict[tuple[str, str], list[Boundary | Port]] = {}
        for item in (*self.boundaries, *self.ports):
            what = type(item).__name__
            physics = physics_of(item)
            # a gate sits on the Poisson domain and must touch no carrier
            where = "em" if isinstance(item, Gate) else physics
            domain = self._domain_of(where)
            for surface in surfaces_of(item):
                check_surface(mesh, surface, what)
                if not domain.touches(surface):
                    raise ValueError(_off_domain(what, surface, where))
                taken.setdefault((physics, surface), []).append(item)
            if isinstance(item, (Convection, Radiation)) and domain.interior(
                item.surface
            ):
                raise ValueError(
                    f"{what} on {item.surface!r}: this surface is interior (it "
                    "has the thermal solve domain on both sides), but a "
                    f"{what.lower()} boundary must be an exterior surface of the "
                    "thermal solve domain: an interior face has no ambient. Use "
                    "a HeatFlux or a FixedTemperature there, or exclude the "
                    'volume on one side with excluded={"thermal": (...)}.'
                )
            if isinstance(item, (Absorbing, WavePort, FloquetPort)) and (
                domain.interior(item.surface)
            ):
                raise ValueError(
                    f"{what} on {item.surface!r}: this surface is interior (it has "
                    "the solve domain on both sides), but an absorbing boundary, "
                    "a wave port or a Floquet port must be an exterior surface of "
                    "the electromagnetic solve domain."
                )
            sheet = sheet_of(item)
            if sheet is not None:
                (surface,) = surfaces_of(item)
                self._check_sheet(what, surface, sheet)
            if isinstance(item, WavePort):
                if item.allow_evanescent and mesh.dim == 3:
                    raise NotImplementedError(
                        f"WavePort {item.name!r}: allow_evanescent (a mode below "
                        "cutoff kept at the port) is supported on line ports of "
                        "2D meshes only; this mesh is 3D."
                    )
                for edge in item.pec_edges:
                    check_surface(mesh, edge, f"WavePort {item.name!r} pec_edges")
                if item.polarity is not None:
                    _check_polarity(item.name, item.polarity, mesh.dim)
        _check_one_per_surface(taken)
        self._check_fixed_temperatures()
        self._check_gates()

    def _check_gates(self) -> None:
        """A `Gate` borders no carrier region: it sits on an insulator."""
        carriers = self._domain_of("semiconductor")
        for gate in self.boundaries:
            if isinstance(gate, Gate) and carriers.touches(gate.surface):
                raise ValueError(
                    f"Gate on {gate.surface!r}: this surface borders a carrier "
                    "region, but a gate sits on an insulator that carries no "
                    "carriers. Exclude the insulator with "
                    'excluded={"semiconductor": (...)}, or use a Schottky for a '
                    "metal directly on the semiconductor."
                )

    def _check_fixed_temperatures(self) -> None:
        """Two `FixedTemperature` surfaces with different values share no node.

        A traced value is compared on the host, on every thermal forward.
        """
        fixed = [b for b in self.boundaries if isinstance(b, FixedTemperature)]
        mesh = self.mesh
        nodes = {
            b.surface: np.unique(mesh.triangles[mesh.elements(b.surface)])
            for b in fixed
        }
        for i, b in enumerate(fixed):
            for a in fixed[:i]:
                if is_traced((a.temperature, b.temperature)):
                    continue
                if a.temperature == b.temperature:
                    continue
                shared = np.intersect1d(nodes[a.surface], nodes[b.surface]).size
                if shared:
                    raise ValueError(
                        f"FixedTemperature on {a.surface!r} ({a.temperature} K) "
                        f"and on {b.surface!r} ({b.temperature} K) share {shared} "
                        "mesh nodes, where the temperature would have two values: "
                        "merge them, or separate them in the geometry."
                    )

    def _check_periodic(self) -> tuple[Pairing, ...]:
        """Pair the nodes of every `Periodic` and check the pairs."""
        pairs = [b for b in self.boundaries if isinstance(b, Periodic)]
        if len(pairs) > _MAX_PERIODIC_PAIRS:
            raise ValueError(
                f"A cell has at most three periodic pairs, got {len(pairs)}: "
                f"{', '.join(repr(p) for p in pairs)}."
            )
        pec = tuple(
            dict.fromkeys(b.surface for b in self.boundaries if isinstance(b, PEC))
        )
        for item in pairs:
            for surface in item.surfaces:
                if self._domain.interior(surface):
                    raise ValueError(
                        f"Periodic on {surface!r}: this surface is interior (it has "
                        "the solve domain on both sides), but a periodic pair "
                        "joins two exterior surfaces of the electromagnetic solve "
                        "domain."
                    )
        out = []
        for item in pairs:
            p = pairing(self.mesh, *item.surfaces)
            check_domain(self.mesh, p, self._domain)
            check_pec(self.mesh, p, pec)
            out.append(p)
        _check_independent(out)
        self._check_wave_ports(out)
        self._check_floquet_ports(out)
        if out and not is_traced(self.mesh.nodes):
            check_nodes(self.mesh.nodes, out)
        return tuple(out)

    def _check_wave_ports(self, pairs: list[Pairing]) -> None:
        """No wave port shares a mesh node with a surface of a periodic pair.

        Raises:
            NotImplementedError: A wave port touches a pair, even at one node.
        """
        if not pairs:
            return
        mesh = self.mesh
        for port in self.ports:
            if not isinstance(port, WavePort):
                continue
            nodes = np.unique(mesh.surface_elements[mesh.elements(port.surface)])
            for p in pairs:
                shared = np.intersect1d(
                    nodes, np.concatenate([p.first_nodes, p.second_nodes])
                )
                if shared.size:
                    raise NotImplementedError(
                        f"WavePort {port.name!r} touches {p.label} at {shared.size} "
                        "nodes: a wave port's mode solve cannot be periodic. Move "
                        "the port off the pair's surfaces; for plane-wave incidence "
                        "on the open face of a periodic cell, use gfem.FloquetPort."
                    )

    def _check_floquet_ports(self, pairs: list[Pairing]) -> None:
        """Each Floquet surface is an open face of the cell (`floquet_face`).

        Raises:
            ValueError, PortGeometryError, NotImplementedError: As
                `gfem._floquet.floquet_face`, naming the surface's first port.
        """
        for surface, ports in floquet_surfaces(self.ports).items():
            lead = surface_lead(surface, ports)
            face = floquet_face(self, surface, lead, pairs)
            for port in ports:
                if face.line and port.order[1] != 0:
                    raise ValueError(
                        f"FloquetPort {port.name!r}: order {port.order} has "
                        f"n = {port.order[1]}, but a 2D cell is periodic along one "
                        "pair of lines and its orders are (m, 0). Give "
                        f"order=({port.order[0]}, 0), or read the section as a "
                        "slab with gfem.Mesh.from_gmsh_cross_section to model a "
                        "conical order."
                    )

    def _check_sheet(self, what: str, surface: str, field: SheetField) -> None:
        """A sheet field: on an interior surface, one fill value per face."""
        if field.surface is not None and field.surface != surface:
            raise ValueError(
                f"{what} on {surface!r} carries a SheetField built for surface "
                f"{field.surface!r}; attach it to a boundary on that surface."
            )
        n0, n1, _ = self._domain.sides[surface]
        if n0 or n1:
            raise ValueError(
                f"{what} on {surface!r}: a SheetField needs an interior surface, "
                "with the electromagnetic solve domain on both sides of every "
                f"face, but {n0 + n1} face(s) of {surface!r} are on the domain's "
                "exterior (the mesh boundary or the shell of an excluded volume). "
                "There, fill 0 would not be a void (it would leave a PMC wall or "
                "a hole in a conductor). Put the design on an interior sheet."
            )
        expected = len(self.mesh.elements(surface))
        if field.n_faces != expected:
            raise ValueError(
                f"{what} on {surface!r}: its SheetField has {field.n_faces} fill "
                f"values, but {surface!r} has {expected} faces: give one value per "
                f"face, in the order of mesh.elements({surface!r})."
            )

    # --- public views ---------------------------------------------------------

    @property
    def port_names(self) -> tuple[str, ...]:
        """Port names, in network-parameter order."""
        return tuple(p.name for p in self.ports)

    @property
    def periodic_translations(self) -> tuple[tuple[float, float, float], ...]:
        """The translation a of each `Periodic`, in m, in ``boundaries`` order.

        Measured from the imported mesh, from the pair's first surface
        (``surfaces[0]``) to its second; it stays fixed when the nodes move.
        A Bloch wave vector k (rad/m) gives the pair the phase exp(-i k·a).
        Empty without a periodic pair.
        """
        return tuple(p.translation for p in self._periodic)

    @property
    def reciprocal_lattice(self) -> tuple[tuple[float, float, float], ...]:
        r"""The reciprocal lattice vector :math:`\mathbf b_i` of each `Periodic`, rad/m.

        One per pair, in ``boundaries`` order, inside the span of the
        `periodic_translations` :math:`\mathbf a_j`, with
        :math:`\mathbf b_i \cdot \mathbf a_j = 2\pi\delta_{ij}`: the rows of
        :math:`B = 2\pi (A A^T)^{-1} A`, where the rows of :math:`A` are the
        translations. A Bloch wave vector is
        :math:`\mathbf k = \sum_i c_i \mathbf b_i` in reduced coordinates
        :math:`c_i`, and :math:`\mathbf k` and :math:`\mathbf k + \mathbf b_i`
        give every pair the same phase. Empty without a periodic pair.
        """
        if not self._periodic:
            return ()
        a = np.asarray(self.periodic_translations, dtype=float)
        b = 2 * np.pi * np.linalg.solve(a @ a.T, a)
        return tuple((float(x), float(y), float(z)) for x, y, z in b)

    @property
    def excluded_entities(self) -> tuple[tuple[str, int], ...]:
        """``(region name, gmsh entity number)`` of each EM-excluded volume entity.

        These are the entities excluded from electromagnetic problems; see
        `excluded_from` for the other physics.
        """
        return self._excluded_entities_of("em")

    def excluded_from(self, physics: str) -> tuple[Excluded, ...]:
        """The ``excluded=`` entries of one physics.

        Args:
            physics: ``"em"``, ``"thermal"``, ``"dc_conduction"``,
                ``"mechanical"`` or ``"semiconductor"``.

        Raises:
            ValueError: An unknown physics.
        """
        _check_physics(physics, "Model.excluded_from")
        return self._excluded_by[_PHYSICS.index(physics)]

    def _excluded_entities_of(self, physics: str) -> tuple[tuple[str, int], ...]:
        """``(region name, gmsh entity number)`` excluded from ``physics``."""
        names = self.mesh._region_names()  # noqa: SLF001
        domain = self._domain_of(physics)
        return tuple((names[tag], ent) for tag, ent in domain.excluded)

    def _default(self, physics: str) -> tuple[str, ...]:
        """Exterior surfaces of the ``physics`` domain no item of it names."""
        named = {
            s
            for item in (*self.boundaries, *self.ports)
            if physics_of(item) == physics
            for s in surfaces_of(item)
        }
        if physics == "em":
            # a split plane's faces get their wall in each sector
            named |= split_surfaces(self)
            # a surface that only carries a borrowed Robin term is covered
            named |= {surface for surface, _, _ in self._robin_leads}
        domain = self._domain_of(physics)
        return tuple(
            s for s in self.mesh.surfaces if s not in named and domain.exterior(s)
        )

    @property
    def default_pmc(self) -> tuple[str, ...]:
        """Exterior surfaces that are PMC by default in electromagnetic problems.

        These are the surfaces of the electromagnetic solve domain's exterior
        (the mesh boundary and the shells of excluded volumes) that no
        electromagnetic boundary condition or port names.
        """
        return self._default("em")

    @property
    def default_insulated(self) -> tuple[str, ...]:
        """Exterior surfaces that are insulated by default in thermal problems.

        These are the surfaces of the thermal domain's exterior (the mesh
        boundary, the end faces ``front`` and ``back`` of a slab
        cross-section, and the shells of volumes excluded from thermal
        problems) that no thermal condition names: no heat crosses them.
        """
        return self._default("thermal")

    def _face(self, surface: Any, owner: str) -> FloquetFace:
        check_surface(self.mesh, surface, owner)
        if not self._domain.exterior(surface):
            raise ValueError(
                f"{owner}: {surface!r} is not an exterior surface of the "
                "electromagnetic solve domain; name an open face of the cell."
            )
        return floquet_face(self, surface, f"{owner}: surface {surface!r}")

    def bloch_wave_vector(
        self,
        surface: str,
        frequency: float,
        *,
        theta: float,
        phi: float = 0.0,
        polarization: str | None = None,
    ) -> tuple[float, float, float] | jax.Array:
        r"""The Bloch wave vector of a plane wave incident through a face, rad/m.

        :math:`k_0 n \sin\theta\, (\cos\phi\, \hat e_1 + \sin\phi\, \hat e_2)`,
        with :math:`n = \sqrt{\varepsilon_r \mu_r}` of the medium behind
        ``surface`` (the half-space medium, the last layer of the background
        when layers lie beyond the face) and :math:`(\hat e_1, \hat e_2)` its lattice
        frame (`gfem.conventions`). Pass it as ``wave_vector`` of
        `gfem.Driven`: it is the specular order's in-plane wave vector, the
        same on every face of the cell.

        Behind a transverse-isotropic half-space medium (principal axis along
        the face normal, values :math:`\varepsilon_t, \varepsilon_n,
        \mu_t, \mu_n`) the two polarizations have different wave numbers, so
        the angle names a wave of one polarization (``polarization``):
        :math:`k_0 \sin\theta / \sqrt{\sin^2\theta / D +
        \cos^2\theta / (\varepsilon_t \mu_t)}` along the same unit
        vector, with :math:`D = \varepsilon_t \mu_n` for ``"TE"`` (the
        ordinary wave) and :math:`D = \varepsilon_n \mu_t` for ``"TM"``.

        Args:
            surface: An open face of the cell (a Floquet surface, with or
                without ports yet).
            frequency: Hz.
            theta: The angle from the face's inward normal, rad,
                :math:`|\theta| \le \pi/2`.
            phi: The azimuth from :math:`\hat e_1` toward :math:`\hat e_2`,
                rad.
            polarization: ``"TE"`` or ``"TM"``: required behind a
                transverse-isotropic medium; an isotropic medium ignores it.

        Returns:
            ``(kx, ky, kz)`` in rad/m, in model coordinates; a float64
            ``(3,)`` array when ``theta``, ``phi`` or the medium behind the
            face is traced by JAX (it differentiates with respect to them: a
            fixed angle held while the medium moves; behind a
            transverse-isotropic medium only the angles, per polarization).

        Raises:
            NonDifferentiableError: ``frequency`` is traced by JAX, or the
                principal values of a transverse-isotropic medium are.
            ValueError: A non-positive frequency, an angle out of range (a
                concrete angle only), ``surface`` is not an open face of
                the cell, the medium behind it absorbs at ``frequency``, or
                ``polarization`` is missing behind a transverse-isotropic
                medium or is neither ``"TE"`` nor ``"TM"``.
            PortGeometryError, NotImplementedError: As for a `FloquetPort`
                on ``surface``.
        """
        owner = "Model.bloch_wave_vector"
        check_fixed(frequency, f"{owner}: frequency must be a fixed number")
        traced = is_traced((theta, phi))
        f = float(frequency)
        if not (math.isfinite(f) and f > 0):
            raise ValueError(f"{owner}: frequency must be > 0 Hz, got {frequency!r}.")
        if not traced:
            th, ph = float(theta), float(phi)
            if not (math.isfinite(th) and abs(th) <= math.pi / 2 and math.isfinite(ph)):
                raise ValueError(
                    f"{owner}: theta must be in [-pi/2, pi/2] rad and phi finite, "
                    f"got theta={theta!r}, phi={phi!r} (angles are in radians)."
                )
        face = self._face(surface, owner)
        e1, e2, _ = face.frame
        if face.line:
            # a 2D cell's wave vector lies along its pair: phi is 0 or pi, and
            # the z component is exactly 0 (the solve refuses any other)
            if is_traced(phi) or (abs(math.sin(float(phi))) > IN_PLANE_SINE):
                raise NotImplementedError(
                    f"{owner}: a 2D cell takes a wave vector along its periodic "
                    f"pair: phi must be 0 or pi (a number), got phi={phi!r}. "
                    "Conical incidence runs on the slab: read the section with "
                    "gfem.Mesh.from_gmsh_cross_section, pair 'front' with "
                    "'back', and give the z component."
                )
            e2 = np.zeros(3)
        if polarization not in (None, "TE", "TM"):
            raise ValueError(
                f"{owner}: polarization must be 'TE', 'TM' or None, got "
                f"{polarization!r}."
            )
        if face.anisotropic:
            return self._anisotropic_wave_vector(
                face,
                surface,
                f,
                theta=theta,
                phi=phi,
                polarization=polarization,
                traced=traced,
                owner=owner,
            )
        # the medium behind the face is a uniform MaterialField's value, which
        # JAX may trace too: one expression of it and the angles
        # (behind layers, the half-space medium is their last one, a number)
        traced = traced or (face.stack is None and is_traced((face.eps_r, face.mu_r)))
        if face.reference_may_absorb and (
            is_traced((face.tan_delta, face.conductivity)) or face.reference_lossy_at(f)
        ):
            raise ValueError(
                f"{owner}: the half-space medium behind {surface!r} absorbs at "
                f"{f:g} Hz, so no real angle in it sets a Bloch wave vector (the "
                "wave in an absorbing medium is not a plane wave of real angle). "
                "Pass the wave_vector of the incident wave directly, from the "
                "angle in the medium the light comes from."
            )
        k = face.reference_wavenumber(f)
        k = k if traced else float(np.real(k[0] if np.ndim(k) else k))
        if traced:  # one expression of the angles and the medium: JAX differentiates it
            th, ph = jnp.asarray(theta, jnp.float64), jnp.asarray(phi, jnp.float64)
            return (k * jnp.sin(th)) * (jnp.cos(ph) * e1 + jnp.sin(ph) * e2)
        v = (k * math.sin(th)) * (math.cos(ph) * e1 + math.sin(ph) * e2)
        return (float(v[0]), float(v[1]), float(v[2]))

    @staticmethod
    def _anisotropic_wave_vector(
        face: FloquetFace,
        surface: str,
        f: float,
        *,
        theta: Any,
        phi: Any,
        polarization: str | None,
        traced: bool,
        owner: str,
    ) -> tuple[float, float, float] | jax.Array:
        """`bloch_wave_vector` behind a transverse-isotropic half-space medium."""
        if is_traced((face.eps_r, face.mu_r, face.eps_n, face.mu_n)):
            raise NonDifferentiableError(
                f"{owner}: the half-space medium behind {surface!r} is "
                "transverse-isotropic and its principal values are traced by "
                "JAX, and their gradient is not carried; give concrete values."
            )
        if polarization is None:
            raise ValueError(
                f"{owner}: the half-space medium behind {surface!r} is "
                "transverse-isotropic, so TE and TM waves of one angle have "
                "different in-plane wave vectors; pass polarization='TE' or "
                "polarization='TM'."
            )
        if face.may_absorb and face.lossy_at(f):
            raise ValueError(
                f"{owner}: the half-space medium behind {surface!r} absorbs at "
                f"{f:g} Hz, so no real angle in it sets a Bloch wave vector (the "
                "wave in an absorbing medium is not a plane wave of real angle). "
                "Pass the wave_vector of the incident wave directly, from the "
                "angle in the medium the light comes from."
            )
        freq = np.array([f])
        (eps_t,), (mu_t,) = (np.real(v) for v in face.values(freq))
        (eps_n,), (mu_n,) = (np.real(v) for v in face.normal_values(freq))
        den = eps_t * mu_n if polarization == "TE" else eps_n * mu_t
        k0 = 2 * math.pi * f / C0
        e1, e2, _ = face.frame
        if traced:  # one expression of the angles: JAX differentiates it
            th, ph = jnp.asarray(theta, jnp.float64), jnp.asarray(phi, jnp.float64)
            kappa = (
                k0
                * jnp.sin(th)
                / jnp.sqrt(jnp.sin(th) ** 2 / den + jnp.cos(th) ** 2 / (eps_t * mu_t))
            )
            return kappa * (jnp.cos(ph) * e1 + jnp.sin(ph) * e2)
        th, ph = float(theta), float(phi)
        kappa = (
            k0
            * math.sin(th)
            / math.sqrt(math.sin(th) ** 2 / den + math.cos(th) ** 2 / (eps_t * mu_t))
        )
        v = kappa * (math.cos(ph) * e1 + math.sin(ph) * e2)
        return (float(v[0]), float(v[1]), float(v[2]))

    def propagating_orders(
        self, surface: str, frequency: Any, *, wave_vector: Any = None
    ) -> tuple[tuple[int, int], ...]:
        r"""The diffraction orders that propagate behind a face.

        Orders (m, n) on the reciprocal lattice of the face's two pairs
        (`gfem.FloquetPort`) whose in-plane wave vector is shorter than the
        medium's wavenumber at some of the frequencies (strictly: a grazing
        order is not listed). In an absorbing medium an order is listed when
        :math:`\mathrm{Re}\,\gamma^2<0`, as for the ports' rows.

        Args:
            surface: An open face of the cell.
            frequency: One frequency or several, Hz.
            wave_vector: The problem's Bloch wave vector, rad/m, or ``None``
                (normal incidence).

        Returns:
            The orders, sorted by ``|m| + |n|``, then m, then n.

        Raises:
            NonDifferentiableError: An argument is traced by JAX.
            ValueError: A non-positive frequency, a wave vector off the
                pairs' span, or ``surface`` is not an open face of the cell.
        """
        owner = "Model.propagating_orders"
        check_fixed(frequency, f"{owner}: frequency must be fixed numbers")
        check_fixed(wave_vector, f"{owner}: wave_vector must be fixed numbers")
        f = np.atleast_1d(np.asarray(frequency, float)).ravel()
        if not (np.isfinite(f).all() and (f > 0).all()) or not f.size:
            raise ValueError(f"{owner}: frequencies must be > 0 Hz, got {frequency!r}.")
        if wave_vector is not None:
            wave_vector = tuple(float(v) for v in np.asarray(wave_vector, float))
            check_wave_vector(self, wave_vector, owner)  # ty: ignore[invalid-argument-type]
        face = self._face(surface, owner)
        check_medium_fixed(
            face, owner, "it returns the orders, a structure of the model"
        )
        return propagating_orders(face, f, wave_vector)

    # --- derived models -------------------------------------------------------

    def replace(self, **changes: Any) -> Model:
        """A new model with some fields changed, validated again.

        The fields are ``mesh``, ``materials``, ``boundaries``, ``ports``,
        ``excluded``, ``pml``, ``background`` and ``symmetry_planes``
        (``symmetry_planes=()`` gives the plain model). Shape optimization passes
        ``mesh=moved_mesh``. A new ``excluded`` replaces every physics'
        entries (a list or tuple: the electromagnetic ones, nothing excluded
        for the others); without it, each physics keeps its entries.

        Raises:
            TypeError: An unknown field name.
        """
        fields = (
            "mesh",
            "materials",
            "boundaries",
            "ports",
            "excluded",
            "pml",
            "background",
            "symmetry_planes",
        )
        unknown = sorted(set(changes) - set(fields))
        if unknown:
            raise TypeError(
                f"Model.replace got unknown field(s) {', '.join(unknown)}; "
                f"use {', '.join(fields)}."
            )
        args = {f: changes.get(f, getattr(self, f)) for f in fields}
        if "boundaries" not in changes:
            # the walls of the planes are derived again
            args["boundaries"] = self._user_boundaries
        elif self._derived_walls:
            # walls derived for the planes that come back (model.boundaries
            # passed again) stay derived, not user items: they are derived
            # again, and dropping the planes later drops them too
            derived = self.boundaries[len(self.boundaries) - len(self._derived_walls) :]
            args["boundaries"] = tuple(
                b
                for b in _as_tuple(changes["boundaries"], "boundaries")
                if b not in derived
            )
        if "excluded" not in changes:
            args["excluded"] = dict(zip(_PHYSICS, self._excluded_by, strict=True))
        same_domain = (
            isinstance(args["mesh"], Mesh)
            and self._same_topology(args["mesh"], args["symmetry_planes"])
            and "excluded" not in changes
        )
        # the layer geometry is read from the imported nodes: a moved mesh
        # of the same topology keeps it
        keep = same_domain and args["pml"] is not None and args["pml"] == self.pml
        new = object.__new__(Model)
        new._build(
            **args,
            domains=self._domains if same_domain else None,
            layers=self._layers if keep else None,
        )
        return new

    def _same_topology(self, mesh: Mesh, planes: Any) -> bool:
        """Whether ``mesh`` with ``planes`` has this model's topology (after planes)."""
        topology = mesh._topology  # noqa: SLF001
        try:
            topology = augmented(
                topology,
                sorted_planes(
                    _items(as_tuple(planes), (SymmetryPlane,), "symmetry_planes")
                ),
            )
        except (TypeError, ValueError):
            return False  # the build raises it
        return topology is self.mesh._topology  # noqa: SLF001

    @property
    def _user_boundaries(self) -> tuple[Boundary, ...]:
        """The boundaries as given: without the walls derived for the planes."""
        return self.boundaries[: len(self.boundaries) - len(self._derived_walls)]

    def with_material(self, region: str, material: Material | MaterialField) -> Model:
        """A new model with one volume region's material replaced.

        Raises:
            RegionNotFoundError: ``region`` is not a volume of the mesh.
        """
        _check_volume(self.mesh, region, "Materials are assigned to volumes.")
        return self.replace(materials={**self.materials, region: material})

    def with_temperature_rise(self, rise: Field) -> Model:
        r"""A new model whose permittivity follows a temperature rise.

        Each region with a ``thermo_optic_coefficient`` gets a
        `MaterialField` with, per element,
        :math:`\varepsilon_r = (n_0 + (dn/dT)\, \Delta T_e)^2`:
        :math:`n_0 = \sqrt{\varepsilon_r}` of its material (the index at the
        source-free temperature) and :math:`\Delta T_e` the mean rise over the
        element (the exact element mean on the rise's own mesh, else the
        quadrature mean of the rise at points located in its mesh). Its
        other properties are kept; regions without a coefficient, and
        elements excluded from electromagnetic solves, keep their index.
        Any optical solve then reads the heated index: a `PortMode`
        re-solve checks `gfem.thermo_optic_shift`'s first order.
        Differentiable with respect to the rise and the coefficient.

        Args:
            rise: The temperature rise, a scalar `Field` on any mesh that
                holds the heated elements (``SteadyThermalResult.rise``).

        Raises:
            TypeError: ``rise`` is not a scalar `Field`.
            ValueError: An element lies outside the rise's mesh or support
                (the message names the point).
            NotImplementedError: A region with a coefficient has a
                permittivity law or an anisotropic material. A model with
                symmetry planes is refused.
        """
        from gfem.thermo_optic import with_temperature_rise

        return with_temperature_rise(self, rise)

    def with_carriers(
        self,
        carriers: DriftDiffusionResult,
        *,
        point: int | None = None,
        frequency: float,
        law: Literal["nedeljkovic", "soref"] = "nedeljkovic",
    ) -> Model:
        r"""A new model whose permittivity follows the carriers of a bias point.

        Each optical region that shares a name with a carrier region of
        ``carriers`` gets a `MaterialField` with, per element,
        :math:`\varepsilon_r = (n_0 + \Delta n_e - i\Delta\alpha_e/(2k_0))^2`:
        :math:`n_0 = \sqrt{\varepsilon_r}` of its material (the carrier-free
        index), :math:`\Delta n_e` and :math:`\Delta\alpha_e` the plasma-dispersion
        ``law`` at the absolute electron and hole densities averaged over the
        element (the exact element mean on the carriers' own mesh, else the
        degree-4 quadrature mean at points located in it) and :math:`k_0 =
        2\pi f/c`. A lossy carrier region (a ``tan_delta``, ``conductivity`` or
        complex ``eps_r``) has the complex :math:`\tilde n_0 =
        \sqrt{\tilde\varepsilon_r}` of the permittivity its port mode solves
        with, and its loss moves into the new ``eps_r``; a permittivity law is
        evaluated at ``frequency``. The returned model's ``tan_delta`` and
        ``conductivity`` are gone from those regions (``None``), so its loss
        holds at ``frequency`` only, as the carriers' own term does: solve it at
        that frequency. Any optical solve then reads the carriers: a
        `gfem.PortMode` re-solve checks `gfem.plasma_dispersion_shift`'s first
        order.

        Args:
            carriers: A `gfem.DriftDiffusionResult`.
            point: The bias point, ``None`` for a result with one point.
            frequency: The optical frequency, Hz, of a wavelength from 1.50 to
                1.60 um.
            law: ``"nedeljkovic"`` or ``"soref"``.

        Raises:
            ValueError: The wavelength is outside 1.50 to 1.60 um, ``law`` is
                unknown, ``point`` is ``None`` with several bias points or out of
                range, no region shares a name with a carrier region, or an
                element lies outside the carriers' mesh or support (the message
                names the point).
            NotImplementedError: A carrier region is a density blend with a
                permittivity-law end, or is anisotropic. A model with symmetry
                planes is refused.
        """
        from gfem.plasma_dispersion import with_carriers

        return with_carriers(self, carriers, point, frequency, law)

    # --- pytree ---------------------------------------------------------------

    def tree_flatten_with_keys(self):
        """JAX pytree protocol: mesh, materials, boundaries, ports, background."""
        key = jax.tree_util.GetAttrKey
        children = (
            (key("mesh"), self.mesh),
            (key("materials"), dict(self.materials)),
            (key("boundaries"), self.boundaries),
            (key("ports"), self.ports),
            (key("background"), self.background),
        )
        aux = (
            tuple(self.materials),
            self._excluded_by,
            self._domains,
            self._periodic,
            self.pml,
            self._layers,
            self.symmetry_planes,
            self._derived_walls,
            self._split,
            self._robin_leads,
        )
        return children, aux

    def tree_flatten(self):
        """JAX pytree protocol."""
        children, aux = self.tree_flatten_with_keys()
        return tuple(c for _, c in children), aux

    @classmethod
    def tree_unflatten(cls, aux, children) -> Model:
        """JAX pytree protocol (no validation: the structure is unchanged)."""
        (
            order,
            excluded_by,
            domains,
            periodic,
            pml,
            layers,
            planes,
            walls,
            split,
            leads,
        ) = aux
        mesh, materials, boundaries, ports, background = children
        new = object.__new__(cls)
        set_ = object.__setattr__
        set_(new, "mesh", mesh)
        set_(new, "materials", types.MappingProxyType({k: materials[k] for k in order}))
        set_(new, "boundaries", boundaries)
        set_(new, "ports", ports)
        set_(new, "excluded", excluded_by[0])
        set_(new, "_excluded_by", excluded_by)
        set_(new, "_domains", domains)
        set_(new, "_domain", domains[0])
        set_(new, "_periodic", periodic)
        set_(new, "pml", pml)
        set_(new, "_layers", layers)
        set_(new, "background", background)
        set_(new, "symmetry_planes", planes)
        set_(new, "_derived_walls", walls)
        set_(new, "_split", split)
        set_(new, "_robin_leads", leads)
        return new

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(
            "Model is immutable; derive a new one with model.replace(...) or "
            "model.with_material(...)."
        )

    def __repr__(self) -> str:
        lines = [f"Model({self.mesh!r}", "  materials:"]
        lines += [f"    {r}: {m!r}" for r, m in self.materials.items()]
        for physics, entries in zip(_PHYSICS, self._excluded_by, strict=True):
            if not entries:
                continue
            ents = ", ".join(
                f"{r} entity {e}" for r, e in self._excluded_entities_of(physics)
            )
            spec = ", ".join(repr(x) for x in entries)
            name = _PHYSICS_NAMES[physics]
            lines.append(f"  excluded ({name}): {ents} (from {spec})")
        if self.boundaries:
            lines.append("  boundaries:")
            user = len(self.boundaries) - len(self._derived_walls)
            lines += [
                f"    {b!r}" + ("" if i < user else "  (symmetry plane)")
                for i, b in enumerate(self.boundaries)
            ]
        if self.ports:
            lines.append("  ports:")
            lines += [f"    {p!r}" for p in self.ports]
        if self.pml is not None and self._layers is not None:
            lines.append(f"  pml: {self.pml!r}")
            lines += [f"    {line}" for line in describe(self._layers, self.mesh)]
        if self.background is not None:
            lines.append(f"  background: {self.background!r}")
        if self.symmetry_planes:
            lines.append("  symmetry planes (electromagnetic problems):")
            lines += [
                f"    {p.wall}  {p.axis} = {_length(p.position, self.mesh)}"
                for p in self.symmetry_planes
            ]
        if self.default_pmc:
            lines.append(
                "  default PMC (electromagnetic problems): "
                + ", ".join(self.default_pmc)
            )
        thermal = self._excluded_by[_PHYSICS.index("thermal")] or any(
            physics_of(b) == "thermal" for b in self.boundaries
        )
        if thermal and self.default_insulated:
            lines.append(
                "  insulated by default (thermal): " + ", ".join(self.default_insulated)
            )
        return "\n".join(lines) + ")"


def _with_planes(
    mesh: Mesh, symmetry_planes: Any
) -> tuple[Mesh, tuple[SymmetryPlane, ...]]:
    """The sorted planes and ``mesh`` with the faces on them as surface regions."""
    planes = sorted_planes(
        _items(as_tuple(symmetry_planes), (SymmetryPlane,), "symmetry_planes")
    )
    if mesh.dim == 2 and any(p.axis == "z" for p in planes):
        raise ValueError(
            "Model: a 'z' symmetry plane needs a 3D mesh, but this mesh is "
            "2D (its plane is x-y). Declare planes on x or y only."
        )
    if planes:
        # the faces become regions before the domains and the boundary checks
        # read the mesh
        topology = augmented(mesh._topology, planes)  # noqa: SLF001
        if topology is not mesh._topology:  # noqa: SLF001
            mesh = Mesh(mesh.nodes, topology)
    return mesh, planes


def _check_independent(pairs: list[Pairing]) -> None:
    """The translations of a cell's pairs are linearly independent."""
    a = [np.asarray(p.translation) for p in pairs]
    for i, j in itertools.combinations(range(len(a)), 2):
        sine = np.linalg.norm(np.cross(a[i], a[j])) / (
            np.linalg.norm(a[i]) * np.linalg.norm(a[j])
        )
        if sine < _PARALLEL_SINE:
            raise ValueError(
                f"Pairs {pairs[i].label} and {pairs[j].label} are translated along "
                "parallel directions; a cell has one pair per lattice direction."
            )
    if len(a) == _MAX_PERIODIC_PAIRS:
        volume = abs(np.linalg.det(np.stack(a))) / np.prod(
            [np.linalg.norm(v) for v in a]
        )
        if volume < _PARALLEL_SINE:
            raise ValueError(
                f"Pairs {', '.join(p.label for p in pairs)} are translated along "
                "coplanar directions; a cell has one pair per lattice direction, "
                "along independent directions."
            )


def _excluded_entities(mesh: Mesh, excluded: tuple) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    for entry in excluded:
        if isinstance(entry, str):
            _check_volume(
                mesh,
                entry,
                "excluded= takes volume regions; to exclude the volume a surface "
                f"shell encloses, use gfem.enclosed_by({entry!r}, ...).",
            )
            idx = mesh.elements(entry)
            tag = mesh.region(entry).tag
            entities = mesh._topology.volume_entities[idx]  # noqa: SLF001 - either dimension
            out |= {(tag, int(e)) for e in set(entities.tolist())}
        elif isinstance(entry, EnclosedBy):
            for s in entry.surfaces:
                check_surface(mesh, s, repr(entry))
            found = enclosed_entities(mesh, entry.surfaces)
            if not found:
                raise ValueError(
                    f"{entry!r} encloses no volume entity: no gmsh volume has its "
                    "whole boundary on these surfaces. Name every surface of the "
                    "conductor's shell."
                )
            out |= found
        else:
            raise TypeError(
                f"excluded= takes volume region names or gfem.enclosed_by(...), "
                f"got {entry!r}."
            )
    return out


def _off_domain(what: str, surface: str, physics: str) -> str:
    """The refusal of an item on a surface its physics' domain does not reach."""
    if physics == "em":
        return (
            f"{what} on {surface!r}: the surface does not border the "
            "electromagnetic solve domain (it lies inside excluded volumes). "
            "Remove it, or exclude fewer volumes."
        )
    name = _PHYSICS_NAMES[physics]
    return (
        f"{what} on {surface!r}: the surface does not border the {name} solve "
        f"domain (it lies inside volumes excluded from {name} problems). Remove "
        f'it, or exclude fewer volumes with excluded={{"{physics}": (...)}}.'
    )


def _materials(
    mesh: Mesh,
    materials: Any,
    everywhere: set[str],
    em_excluded: set[str],
    pml: PML | None = None,
) -> Mapping[str, Material | MaterialField]:
    """Check ``materials``: none on ``everywhere``, all on EM-active volumes.

    ``everywhere`` holds the regions excluded from every physics,
    ``em_excluded`` those excluded from electromagnetic problems: a region
    only some physics solves on may go without a material (a thermal problem
    raises `MissingMaterialPropertyError` there).
    """
    if not isinstance(materials, Mapping):
        raise TypeError(
            "materials must map volume region names to gfem.Material or "
            f"gfem.MaterialField, got {type(materials).__name__}."
        )
    for region, value in materials.items():
        _check_volume(mesh, region, "Materials are assigned to volumes.")
        if not isinstance(value, (Material, MaterialField)):
            raise TypeError(
                f"materials[{region!r}] must be a gfem.Material or MaterialField, "
                f"got {type(value).__name__}."
            )
        if region in everywhere:
            raise ValueError(
                f"Region {region!r} is excluded from every physics "
                "(electromagnetic, thermal, DC conduction and mechanical), so it "
                "cannot also have a material. Remove one of the two."
            )
        if isinstance(value, MaterialField):
            _check_field(mesh, region, value)
    missing = [v for v in mesh.volumes if v not in materials and v not in em_excluded]
    if missing:
        raise ValueError(
            f"No material for volume(s) {', '.join(repr(v) for v in missing)}. "
            "Give each volume a material, e.g. materials={..., "
            f"{missing[0]!r}: gfem.Material(eps_r=...)}}, or remove it from the "
            "solve with excluded=(...)." + missing_background(missing, pml)
        )
    return types.MappingProxyType(
        {v: materials[v] for v in mesh.volumes if v in materials}
    )


def _check_field(mesh: Mesh, region: str, field: MaterialField) -> None:
    if field.region is not None and field.region != region:
        raise ValueError(
            f"materials[{region!r}] is a MaterialField built for region "
            f"{field.region!r}; assign it to that region."
        )
    if field.blend_ends is not None and field.blend_ends.pixels is not None:
        # a layer grid's pixels: the solve samples them at its own points
        if mesh.dim != 2:
            raise ValueError(
                f"materials[{region!r}] is a MaterialField over the pixels of a "
                "layer grid of a 2D mesh, which a tetrahedral model cannot "
                "sample. Build the grid on this model's mesh."
            )
        return
    n = field.n_elements
    expected = len(mesh.elements(region))
    if n is not None and n != expected:
        raise ValueError(
            f"materials[{region!r}] is a MaterialField with {n} values, but region "
            f"{region!r} has {expected} elements: give one value per element, in "
            f"the order of mesh.elements({region!r})."
        )


def _items(values: Any, kinds: tuple[type, ...], what: str) -> tuple:
    items = _as_tuple(values, what)
    for item in items:
        if not isinstance(item, kinds):
            names = ", ".join(k.__name__ for k in kinds)
            raise TypeError(f"{what} takes {names}; got {item!r}.")
    return items


def _check_polarity(
    name: str,
    polarity: Polarity,
    dim: int,
) -> None:
    """A polarity's point has the mesh's dimension; a line port's arrow is ±z."""
    point, direction = polarity
    owner = f"WavePort {name!r} polarity"
    if dim == 3 and len(point) != 3:
        raise ValueError(
            f"{owner}: the mesh is 3D, so the point needs 3 coordinates (x, y, z) "
            f"in m, got {point!r}."
        )
    if dim == 2:
        if len(point) != 2:
            raise ValueError(
                f"{owner}: the mesh is 2D, so the point is (x, y) in m on the "
                f"port's line, got {point!r}."
            )
        if abs(direction[2]) != 1.0:
            raise ValueError(
                f"{owner}: on a line port the direction is '+z' or '-z' (the "
                f"solved field is normal to the plane), got {direction!r}."
            )


def _check_one_per_surface(taken: dict[tuple[str, str], list]) -> None:
    """One condition or port per surface, or only wave or only Floquet ports.

    Several wave ports share a port surface; several Floquet ports share a
    Floquet surface; a `Radiation` and a `Convection` share a thermal surface
    (both cool it). The mixed-kinds error comes first on every surface,
    then each shared surface's rules.
    """
    for (physics, surface), items in taken.items():
        contacts = [i for i in items if isinstance(i, ThermalContact)]
        if contacts and len(items) > 1:
            other = next(i for i in items if i is not contacts[0])
            raise ValueError(
                f"Surface {surface!r} has a gfem.ThermalContact and a "
                f"gfem.{type(other).__name__}: a contact surface takes no other "
                "thermal condition. Put the condition on a surface of its own."
            )
        shared = (
            all(isinstance(i, WavePort) for i in items)
            or all(isinstance(i, FloquetPort) for i in items)
            or sorted(type(i).__name__ for i in items) == ["Convection", "Radiation"]
        )
        if len(items) > 1 and not shared:
            raise ValueError(
                f"Surface {surface!r} has more than one "
                f"{_PHYSICS_NAMES[physics]} boundary condition or port: "
                f"{', '.join(repr(i) for i in items)}. Keep one."
            )
    for (_, surface), items in taken.items():
        if len(items) > 1 and isinstance(items[0], FloquetPort):
            _check_floquet_surface(surface, items)
        elif len(items) > 1 and isinstance(items[0], WavePort):
            _check_shared_port_surface(surface, items)


def _check_floquet_surface(surface: str, ports: list) -> None:
    """Several Floquet ports on one surface: distinct (order, polarization)."""
    for k, b in enumerate(ports):
        for a in ports[:k]:
            if (a.order, a.polarization) == (b.order, b.polarization):
                raise ValueError(
                    f"FloquetPorts {a.name!r} and {b.name!r} on surface {surface!r} "
                    f"both request order {a.order} in {a.polarization}; give each "
                    "Floquet port on a surface a different (order, polarization)."
                )


def _check_shared_port_surface(surface: str, ports: list) -> None:
    """Several wave ports on one surface: distinct modes, equal ``pec_edges``."""
    for k, b in enumerate(ports):
        for a in ports[:k]:
            if a.mode == b.mode:
                raise ValueError(
                    f"WavePorts {a.name!r} and {b.name!r} on surface {surface!r} "
                    f"both request mode {a.mode}; give each wave port on a surface "
                    "a different mode."
                )
    first = ports[0]
    for other in ports[1:]:
        if set(other.pec_edges) != set(first.pec_edges):
            raise ValueError(
                f"WavePorts {first.name!r} and {other.name!r} on surface "
                f"{surface!r} share one port mode problem, so they need the same "
                f"pec_edges; got {first.pec_edges!r} and {other.pec_edges!r}."
            )
