r"""Incident-field columns of a driven solve: load, scatterer and truncation rules.

An incident field :math:`w` of the background stack enters as the exact
total/scattered change of variables of the scattered-field problem. The
unknown is the total field on every DOF of an element outside the perfectly
matched layer and the scattered field in the layer, and the right-hand side
is

.. math::

    b = A_\mathrm{bg}(\chi\,\Pi w),

with :math:`\Pi` the moment interpolant (`gfem._engine.moments`),
:math:`\chi` the mask of the DOFs of the elements outside the layer, and
:math:`A_\mathrm{bg}` the **background operator**: the operator of the
model with every scatterer element's material replaced by the background
stack's layer at its height, its interior sheets (`gfem.Conductor`,
`gfem.Impedance`) and lumped ports left out, and the same truncation
(layer, `gfem.Absorbing` faces) and wave port terms (`background_model`).
The scatterer difference :math:`D = A - A_\mathrm{bg}` is then the
scatterer: the elements whose region's material is not the stack's layer
at their height (`stack_layers`: no element crosses a stack plane, each
takes the layer at its centroid), compared by region and layer, never by a
value that could move with a design (a `gfem.MaterialField`, a permittivity
law or an anisotropic material is always one, whatever its values), and
the interior sheet and lumped terms.
:math:`b` reads no scatterer material, so it does not depend on a material
design, and none that touches the truncation: the background operator
reads no design. It does read the wave ports' modes, which follow a design
at a port face, so a port's wave is read on the scattered field
:math:`u - \chi\Pi w` (the field the port's condition holds for), forward
and backward alike. A `gfem.PEC` surface fixes the total field: a perfect
conductor in the scatterer needs no lift.

The node coordinates move the load twice. The moment points and test
functions are affine images of reference ones, so the interpolated
coefficients move by the interpolant of the Lie derivative of :math:`w`
along the node velocity :math:`V`, exactly and quadrature included
(`gfem._engine.moments.MomentInterpolant.pullback`); and the background
operator moves with the mesh. With :math:`A = A_\mathrm{bg} + D` and
:math:`u_s = u - \chi\Pi w`,

.. math::

    -\lambda^\mathsf{T}\delta A\,u + \lambda^\mathsf{T}\delta A_\mathrm{bg}\,
    \chi\Pi w = -\lambda^\mathsf{T}\delta A\,u_s
    - \lambda^\mathsf{T}\delta D\,\chi\Pi w,

so the stock node pass runs on the scattered field and one more runs on the
scatterer's terms alone (`IncidentColumns.node_term`).

With ``Driven(source_fields=False)`` no incident column is solved: the
port waves are read from the ports' own solutions :math:`z_i = A^{-1} g_i`,
:math:`a_{ic} = d_i (z_i^\mathsf{T} b_c - g_i^\mathsf{T}\chi\Pi w_c)`,
the second term being the port's reading of the incident field, which the
column path also leaves out. :math:`b` and :math:`g` read no material, so
the stock adjoint pair :math:`(-y_i, z_i)` is the whole derivative of a
material, a law or a lumped value, with :math:`y_i = A^{-1}\sum_c C_{ic} b_c`.
For the nodes the pair's left side shifts by :math:`s_i = \sum_c C_{ic}
\chi\Pi w_c` and `IncidentColumns.node_term` runs on :math:`\Lambda_c =
\sum_i C_{ic} z_i`.

The solution holds the total field, the kept field; the scattered part is
:math:`u - \chi\Pi w` and the incident part :math:`\chi\Pi w`, interpolated
again on the field's own space when read (`incident_coefficients`).

Truncation and walls: the incident field is dropped in the layer, so it must
be negligible (`CONTACT`, relative to its peak over the physical region's
vertices) wherever a scatterer meets the layer or an `gfem.Absorbing` face,
and on the physical part of every wave port face; an exterior `gfem.PEC`
wall must hold :math:`|n\times E_\mathrm{inc}|`, an exterior PMC wall
(named, or by default) :math:`\eta|n\times H_\mathrm{inc}|`, below the same
level. The values are read at the vertices and edge midpoints of the faces,
before any factorization. An exterior impedance, conductor or lumped port
face, and a model without a layer or an absorbing face, are refused.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, TypeGuard

import jax
import jax.numpy as jnp
import numpy as np

from gfem import _incident, _mpi
from gfem._background import Background, lossless, traced_planes
from gfem._boundaries import (
    PEC,
    Absorbing,
    Conductor,
    FloquetPort,
    Impedance,
    LumpedPort,
    surfaces_of,
)
from gfem._checks import is_traced
from gfem._engine.domain import em_region
from gfem._engine.fields import face_keys
from gfem._engine.moments import moment_interpolant
from gfem._incident import Incident, IncidentPart, layered
from gfem._linalg.base import free_mask
from gfem._linalg.layout import ONE_PROCESS
from gfem._materials import Material, MaterialField, _is_law
from gfem._sources import _SAME_FREQUENCY, IncidentField, TabulatedIncidentField
from gfem._symmetry import plane_surfaces
from gfem._transfer_matrix import layer_index, number
from gfem.mesh import _TET_FACES, Mesh
from gfem.model import Model

if TYPE_CHECKING:
    from gfem._engine.driven import DrivenOperator
    from gfem._engine.system_operator import SystemOperator
    from gfem._field import Field
    from gfem._pml import Stretch

__all__ = [
    "CONTACT",
    "Faces",
    "IncidentColumns",
    "background_model",
    "check_incident_model",
    "check_stack",
    "check_tabulated",
    "constant_isotropic",
    "incident_coefficients",
    "layer_regions",
    "one_medium",
    "planes_on_faces",
    "region_of",
    "same_material",
    "scatterer_elements",
    "scatterer_regions",
    "stack_layers",
    "tabulate",
]

#: The largest incident field, relative to its peak in the physical region,
#: where the field is dropped or a wall must hold it: below it the error of
#: dropping the field sits under a layer's own reflection floor.
CONTACT = 1e-3


def layer_regions(model: Model) -> tuple[str, ...]:
    """The perfectly matched layer's regions; empty without a layer."""
    return () if model.pml is None else tuple(model.pml.regions)


def _elements_of(mesh: Mesh, regions: Sequence[str]) -> np.ndarray:
    """One boolean per tetrahedron: in one of ``regions``."""
    out = np.zeros(len(mesh.volume_elements), bool)
    for region in regions:
        out[mesh.elements(region)] = True
    return out


def same_material(material: Any, layer: Material) -> bool:
    """Whether ``material`` is the background ``layer`` for the electric field.

    A constant isotropic `Material` with the layer's electromagnetic values;
    a `gfem.MaterialField`, a law, an anisotropic or a traced material never
    is, whatever its values: the scatterer is chosen per region, not by
    value, so that it does not move with a design.
    """
    if type(material) is not Material or is_traced(material):
        return False
    if not material.isotropic:
        return False
    names = ("eps_r", "mu_r", "tan_delta", "conductivity")
    try:
        return all(getattr(material, n) == getattr(layer, n) for n in names)
    except (TypeError, ValueError):  # a law against a number
        return False


def constant_isotropic(material: Any) -> TypeGuard[Material]:
    """Whether ``material`` is a `Material` of one constant isotropic pair.

    Its ``eps_r`` and ``mu_r`` are numbers: no permittivity law, no tensor,
    no `gfem.MaterialField`.
    """
    if not isinstance(material, Material):
        return False
    values = (material.eps_r, material.mu_r)
    return not any(_is_law(v) or np.ndim(v) for v in values)


def one_medium(
    model: Model, regions: Iterable[str], medium: Material | None = None
) -> tuple[Material | None, str | None]:
    """The one constant, isotropic, lossless medium ``regions`` hold.

    The regions are walked in sorted order; each must hold a
    `constant_isotropic` lossless material, the same (`same_material`)
    as ``medium``, or as the first region's when ``medium`` is ``None``.

    Returns:
        ``(medium, None)`` when every region holds it, else the medium met
        so far and the first region that does not hold it.
    """
    for region in sorted(set(regions)):
        material = model.materials.get(region)
        if not (
            constant_isotropic(material)
            and lossless(material)
            and (medium is None or same_material(material, medium))
        ):
            return medium, region
        medium = material
    return medium, None


def region_of(mesh: Mesh, regions: Sequence[str] | None = None) -> np.ndarray:
    """Per tetrahedron, the name of its volume region, or ``""``.

    Only the regions among ``regions`` are named; ``None`` names every
    volume region of the mesh.
    """
    out = np.full(len(mesh.volume_elements), "", object)
    for region in mesh.volumes if regions is None else regions:
        if region in mesh.volumes:
            out[mesh.elements(region)] = region
    return out


def _heights(mesh: Mesh) -> np.ndarray:
    """The nodes' :math:`z`, m; the imported ones while the nodes are traced.

    A solve with an incident field refuses traced nodes by name later on.
    """
    nodes = mesh.imported_nodes if is_traced(mesh.nodes) else mesh.nodes
    return np.asarray(nodes, float)[:, 2]


def stack_layers(model: Model, background: Background) -> np.ndarray:
    """The background stack's layer of each tetrahedron, from its centroid.

    Raises:
        ValueError: A tetrahedron of the solve domain has vertices on both
            sides of a stack plane, beyond :math:`10^{-9}` of the mesh's
            :math:`z` extent.
    """
    mesh = model.mesh
    tets = mesh.volume_elements
    if not len(background.interfaces):
        return np.zeros(len(tets), int)
    z = _heights(mesh)
    zt = z[tets]
    tol = 1e-9 * float(np.ptp(z))
    active = model._domain.active  # noqa: SLF001
    names = region_of(mesh)
    for plane in background.interfaces:
        cut = active & (zt.min(axis=1) < plane - tol) & (zt.max(axis=1) > plane + tol)
        if cut.any():
            regions = ", ".join(repr(r) for r in sorted(set(names[cut])))
            raise ValueError(
                f"The background stack plane z = {plane:g} m cuts {int(cut.sum())} "
                f"tetrahedra of regions {regions}: every element must lie on one "
                "side of each plane. Mesh the stack's planes (split the regions "
                "there), or move the interfaces onto the mesh's planes."
            )
    return layer_index(background, zt.mean(axis=1))


def planes_on_faces(
    model: Model, background: Background, *, interfaces: bool, ground: bool
) -> list[str]:
    """The stack's planes a face of the solve domain lies on, by name.

    A plane lies on a face when the three nodes of a face of an element of
    the solve domain are on it, within the :math:`10^{-9}` of the mesh's
    :math:`z` extent `stack_layers` allows. With ``interfaces`` the
    interfaces are looked at, with ``ground`` the ground plane.
    """
    mesh = model.mesh
    z = _heights(mesh)
    zt = z[mesh.tetrahedra][model._domain.active]  # noqa: SLF001
    tol = 1e-9 * float(np.ptp(z))
    named = []
    if interfaces:
        planes = np.asarray(background.interfaces, float).ravel()
        named += [(f"interface {i} (z = {p:g} m)", p) for i, p in enumerate(planes)]
    if ground and background.ground is not None:
        z_g = float(background.ground)
        named.append((f"ground plane (z = {z_g:g} m)", z_g))
    return [
        name
        for name, plane in named
        if ((np.abs(zt - plane) <= tol).sum(axis=1) >= 3).any()
    ]


def scatterer_elements(model: Model, background: Background) -> np.ndarray:
    """One boolean per tetrahedron of the solve domain: in the scatterer.

    An element is background when its region's material is the stack's
    layer at its height (`stack_layers`, `same_material`).
    """
    mesh = model.mesh
    layers = stack_layers(model, background)
    out = np.zeros(len(mesh.volume_elements), bool)
    for region, material in model.materials.items():
        if region not in mesh.volumes:
            continue
        rows = mesh.elements(region)
        same = np.array([same_material(material, layer) for layer in background.layers])
        out[rows] = ~same[layers[rows]]
    return out & model._domain.active  # noqa: SLF001


def scatterer_regions(model: Model, background: Background) -> tuple[str, ...]:
    """The volume regions with an element in the scatterer.

    Regions without an element in the electromagnetic solve domain are left
    out.
    """
    mesh = model.mesh
    scatterer = scatterer_elements(model, background)
    return tuple(
        region
        for region in model.materials
        if region in mesh.volumes and scatterer[mesh.elements(region)].any()
    )


def _stack_material(
    background: Background, layers: np.ndarray
) -> Material | MaterialField:
    """The stack's material on elements of the given layers, in their order."""
    unique = np.unique(layers)
    if len(unique) == 1:
        return background.layers[int(unique[0])]
    stack = background.layers

    def per(name: str) -> jax.Array:
        return jnp.asarray([number(getattr(stack[j], name)) for j in layers])

    return MaterialField(
        eps_r=per("eps_r"),
        mu_r=per("mu_r"),
        tan_delta=per("tan_delta"),
        conductivity=per("conductivity"),
    )


def background_model(model: Model, background: Background) -> Model:
    """The model whose operator is the background operator (module docstring)."""
    mesh = model.mesh
    scatterer = scatterer_elements(model, background)
    layers = stack_layers(model, background)
    materials = {}
    for region, material in model.materials.items():
        if region in mesh.volumes and scatterer[mesh.elements(region)].any():
            materials[region] = _stack_material(
                background, layers[mesh.elements(region)]
            )
        else:
            materials[region] = material
    return model.replace(
        materials=materials,
        boundaries=[
            b for b in model.boundaries if not isinstance(b, (Conductor, Impedance))
        ],
        ports=[p for p in model.ports if not isinstance(p, LumpedPort)],
    )


def check_stack(model: Model, background: Background) -> None:
    """The stack's match with the mesh, and its ground plane's PEC face.

    Raises:
        ValueError: A tetrahedron across a stack plane (`stack_layers`); with
            a ground plane, an element of the solve domain below it, or a
            face of the physical region's boundary on it that is not a
            `gfem.PEC` wall, or none.
    """
    stack_layers(model, background)
    z_g = background.ground
    if z_g is None:
        return
    mesh = model.mesh
    z = _heights(mesh)
    tol = 1e-9 * float(np.ptp(z))
    active = model._domain.active  # noqa: SLF001
    below = active & (z[mesh.tetrahedra].mean(axis=1) < z_g - tol)
    if below.any():
        raise ValueError(
            f"The model has {int(below.sum())} elements of the solve domain "
            f"below the background stack's ground plane at z = {z_g} m, where "
            "the stack has no field: end the mesh on the ground plane, a PEC "
            "wall there, or exclude what lies below."
        )
    faces = Faces.of(model)
    layer = _elements_of(mesh, layer_regions(model))
    a, b = faces.tets[:, 0], faces.tets[:, 1]
    on_plane = (np.abs(z[faces.nodes] - z_g) <= tol).all(axis=1)
    wall = on_plane & (b < 0) & ~layer[a]
    pec = {
        s
        for item in model.boundaries
        if isinstance(item, PEC)
        for s in surfaces_of(item)
    }
    covered = np.array([bool(pec & set(n)) for n in faces.surfaces], bool)
    if not wall.any() or not covered[wall].all():
        raise ValueError(
            f"The background stack's ground plane at z = {z_g} m needs an "
            "exterior gfem.PEC wall on that plane under the whole physical "
            "region (outside the PML layer): end the mesh there and put "
            "gfem.PEC on its bottom face."
        )


def _name(source: Incident) -> str:
    return f"incident field {source.name!r}"


def check_incident_model(model: Model, sources: Sequence[Incident]) -> None:
    """The refusals the model's topology alone shows, before any assembly.

    Raises:
        ValueError: The model has no perfectly matched layer and no
            `gfem.Absorbing` face, or an exterior `gfem.Impedance`,
            `gfem.Conductor` or `gfem.LumpedPort` face.
        NotImplementedError: A source or background this version does not
            solve (`gfem._incident.check_solvable`).
    """
    if not sources:
        return
    background = model.background
    if background is None:  # pragma: no cover - refused at solve
        raise ValueError("An incident field needs Model(background=...).")
    for source in sources:
        _incident.check_solvable(source, background)
    # traced planes are matched with the mesh on the host, where both are
    # concrete (the rule's forward runs `check_stack` there)
    if not traced_planes(background):
        check_stack(model, background)
    first = _name(sources[0])
    absorbing = any(isinstance(b, Absorbing) for b in model.boundaries)
    floquet = any(isinstance(p, FloquetPort) for p in model.ports)
    if model.pml is None and not absorbing and not floquet:
        raise ValueError(
            f"The {first} needs a radiating truncation: the model has no PML layer, "
            "no Absorbing face and no Floquet port. A closed model takes dipole "
            "sources only."
        )
    domain = model._domain  # noqa: SLF001
    for item in (*model.boundaries, *model.ports):
        if not isinstance(item, (Impedance, Conductor, LumpedPort)):
            continue
        kind = type(item).__name__
        for surface in surfaces_of(item):
            if not domain.exterior(surface):
                continue
            what = (
                f"the lumped port {item.name!r} on the exterior face {surface!r}"
                if isinstance(item, LumpedPort)
                else f"the exterior {kind} face {surface!r}"
            )
            raise ValueError(
                f"The {first} cannot meet {what}; use a PML layer or an Absorbing "
                "face, or put the lossy ground in the background stack."
            )


# --- the faces of the solve domain -----------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class Faces:
    """Every face of the solve domain's tetrahedra, once.

    Attributes:
        nodes: ``(n, 3)`` node numbers.
        tets: ``(n, 2)`` the active tetrahedra on either side, -1 for none.
        hull: Whether the face is on the mesh's outer boundary (one
            tetrahedron of the whole mesh).
        surfaces: Per face, the names of the mesh surfaces holding it.
    """

    nodes: np.ndarray
    tets: np.ndarray
    hull: np.ndarray
    surfaces: list[tuple[str, ...]]

    @classmethod
    def of(cls, model: Model) -> Faces:
        mesh = model.mesh
        active = model._domain.active  # noqa: SLF001
        n_nodes = len(mesh.imported_nodes)
        tets = mesh.tetrahedra
        local = tets[:, _TET_FACES].reshape(-1, 3)
        keys = face_keys(local, n_nodes)
        owner = np.repeat(np.arange(len(tets)), 4)
        on = active[owner]
        # by face, the active tetrahedra first
        order = np.lexsort((~on, keys))
        keys, local, owner, on = keys[order], local[order], owner[order], on[order]
        unique, first, counts = np.unique(keys, return_index=True, return_counts=True)
        side = np.full((len(unique), 2), -1)
        side[on[first], 0] = owner[first][on[first]]
        second = np.minimum(first + 1, len(keys) - 1)
        both = (counts > 1) & on[second]
        side[both, 1] = owner[second][both]
        filled = (side >= 0).sum(axis=1)
        keep = filled > 0
        names = mesh._region_names(surfaces=True)  # noqa: SLF001
        by_key: dict[int, list[str]] = {}
        tri_keys = face_keys(mesh.triangles, n_nodes)
        for key, tag in zip(tri_keys, mesh.triangle_tags, strict=True):
            by_key.setdefault(int(key), []).append(names[tag])
        return cls(
            nodes=local[first][keep],
            tets=side[keep],
            hull=(counts == 1)[keep],
            surfaces=[tuple(by_key.get(int(k), ())) for k in unique[keep]],
        )


def _face_points(nodes: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Vertices and edge midpoints of each face: ``(n, 6, 3)``, m."""
    x = nodes[faces]  # (n, 3, 3)
    mid = (x[:, [0, 0, 1]] + x[:, [1, 2, 2]]) / 2
    return np.concatenate([x, mid], axis=1)


def _normals(nodes: np.ndarray, faces: np.ndarray) -> np.ndarray:
    x = nodes[faces]
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


@dataclasses.dataclass(frozen=True)
class _Check:
    r"""Points where the incident field must be negligible, and how to say so.

    Attributes:
        what: The message's head: where the field must vanish.
        remedy: The message's tail.
        points: ``(n, 6, 3)`` face points, m.
        normals: ``(n, 3)`` unit normals for a wall (the tangential part is
            checked), ``None`` for the whole field.
        magnetic: The wall is PMC: check :math:`\eta\, n\times H`.
    """

    what: str
    remedy: str
    points: np.ndarray
    normals: np.ndarray | None = None
    magnetic: bool = False


_LAYER_REMEDY = (
    "Move the layer or the scatterer's end out of the incident field, narrow "
    "or move the beam, or make the structure part of the background stack."
)
_ABSORBING_REMEDY = (
    "Keep scatterers off absorbing faces under an incident field, or replace "
    "the face by a PML layer clear of the field."
)
_PORT_REMEDY = (
    "Ports read the scattered field and must lie outside the incident field. "
    "Move the port or the beam; for a receiving antenna, drive the port and "
    "use the far field (reciprocity)."
)
_SYMMETRY_REMEDY = (
    "The incident field must have the plane's parity: an E field tangential to "
    "a PEC plane (normal to a PMC plane) is cancelled by its image; choose the "
    "other wall or rotate the polarization."
)
_WALL_REMEDY = (
    "With an incident field an exterior wall must be a symmetry plane of the "
    "incident field or part of the background stack; put a PML layer or an "
    "Absorbing face there."
)


def _near(points: np.ndarray) -> str:
    centre = points.reshape(-1, 3).mean(axis=0)
    return "near ({:.3g}, {:.3g}, {:.3g}) m".format(*centre)


def _checks(model: Model, background: Background) -> list[_Check]:  # noqa: PLR0912, PLR0915 - one pass over the faces
    """Every place the incident field must be negligible (see the module docstring)."""
    mesh = model.mesh
    nodes = np.asarray(mesh.nodes, float)
    faces = Faces.of(model)
    layer = _elements_of(mesh, layer_regions(model))
    scatterers = scatterer_regions(model, background)
    scatterer_of = region_of(mesh, scatterers)
    scatterer_of[~scatterer_elements(model, background)] = ""
    stack = stack_layers(model, background) if layered(background) else None
    pml = set(layer_regions(model))
    kinds: dict[str, str] = {}
    for b in model.boundaries:
        for s in surfaces_of(b):
            kinds.setdefault(s, type(b).__name__)
    for p in model.ports:
        for s in surfaces_of(p):
            kinds.setdefault(s, type(p).__name__)
    a, b = faces.tets[:, 0], faces.tets[:, 1]
    two = b >= 0
    in_layer_a = layer[a]
    in_layer_b = np.where(two, layer[np.maximum(b, 0)], False)
    scat_a = scatterer_of[a] != ""
    scat_b = np.where(two, scatterer_of[np.maximum(b, 0)] != "", False)
    out: list[_Check] = []

    def add(what: str, remedy: str, rows: np.ndarray, **kw: Any) -> None:
        if rows.any():
            out.append(
                _Check(what, remedy, _face_points(nodes, faces.nodes[rows]), **kw)
            )

    # a scatterer meets the layer
    crossing = two & (in_layer_a != in_layer_b) & (scat_a | scat_b)
    for region in scatterers:
        rows = crossing & (
            (scatterer_of[a] == region) | (scatterer_of[np.maximum(b, 0)] == region)
        )
        if rows.any():
            pts = _face_points(nodes, faces.nodes[rows])
            what = f"region {region!r}, layer face {_near(pts)}"
            if stack is not None and region in pml:
                # a layer region whose material is not the stack's there
                tets = np.where(scatterer_of[a[rows]] == region, a[rows], b[rows])
                j = int(stack[tets[0]])
                what += (
                    f"; its material {model.materials[region]!r} differs from "
                    f"the background stack's layer {j} there, "
                    f"{background.layers[j]!r}"
                )
            out.append(
                _Check(
                    f"reaches the scatterer where it enters the PML layer "
                    f"({what}): |E_inc| there",
                    _LAYER_REMEDY,
                    pts,
                )
            )
    touches_layer = in_layer_a | in_layer_b
    physical_side = ~in_layer_a | (two & ~in_layer_b)
    surface_rows: dict[str, list[int]] = {}
    for row, names in enumerate(faces.surfaces):
        for name in names:
            surface_rows.setdefault(name, []).append(row)
    for surface, listed in surface_rows.items():
        rows = np.zeros(len(faces.nodes), bool)
        rows[listed] = True
        kind = kinds.get(surface)
        sheet = kind in ("Conductor", "Impedance", "LumpedPort", "PEC")
        if sheet:
            # a sheet, a lumped feed or a conductor's shell in the scatterer
            add(
                f"reaches the {kind} surface {surface!r} where it meets the PML "
                "layer: |E_inc| there",
                _LAYER_REMEDY,
                rows & touches_layer & (two | ~faces.hull),
            )
        if kind == "Absorbing":
            add(
                f"reaches a scatterer on the absorbing face {surface!r}: |E_inc| there",
                _ABSORBING_REMEDY,
                rows & scat_a,
            )
        if kind == "WavePort":
            add(
                f"reaches wave port surface {surface!r}: |E_inc| on the port face",
                _PORT_REMEDY,
                rows & physical_side,
            )
    # the walls: faces of the domain's boundary beside the physical region
    planes = plane_surfaces(model)
    boundary = ~two & ~in_layer_a
    named = np.array([bool(n) for n in faces.surfaces], bool)
    for surface, listed in [*surface_rows.items(), ("", None)]:
        if listed is None:
            rows = boundary & ~named
            kind = None
        else:
            rows = np.zeros(len(faces.nodes), bool)
            rows[listed] = True
            rows &= boundary
            kind = kinds.get(surface)
        if not rows.any():
            continue
        if kind == "PEC":
            rows &= faces.hull  # a conductor's shell is in the scatterer
            on = planes.get(surface)
            add(
                f"does not satisfy the PEC wall {surface!r}"
                + ("" if on is None else f" ({on})")
                + ": |n x E_inc|",
                _WALL_REMEDY if on is None else _SYMMETRY_REMEDY,
                rows,
                normals=_normals(nodes, faces.nodes[rows]) if rows.any() else None,
            )
        elif kind in (None, "PMC"):
            on = planes.get(surface)
            if kind == "PMC":
                where = f"the PMC wall {surface!r}"
                if on is not None:
                    where += f" ({on})"
            elif surface:
                where = (
                    f"the exterior face {surface!r} (PMC by default, no boundary "
                    "condition given)"
                )
            else:
                where = "an unnamed exterior face (PMC by default)"
            add(
                f"does not satisfy {where}: eta |n x H_inc|",
                _WALL_REMEDY if on is None else _SYMMETRY_REMEDY,
                rows,
                normals=_normals(nodes, faces.nodes[rows]),
                magnetic=True,
            )
    return out


def check_contact(
    model: Model, sources: Sequence[Incident], frequencies: Sequence[float]
) -> None:
    """Raise where an incident field is not negligible (see the module docstring).

    Raises:
        ValueError: Naming the face or region, the measured ratio and the
            remedy; a `gfem.GaussianBeam` too tight to normalize at one of
            ``frequencies``.
    """
    background = model.background
    if not sources or background is None:
        return
    if model.mesh.dim == 2:
        from gfem._engine.incident2d import check_contact_2d

        check_contact_2d(model, sources, frequencies)
        return
    for source in sources:
        for f in frequencies:
            _incident.check_frequency(source, background, f)
    _check_floquet_faces(model, background, sources)
    checks = _checks(model, background)
    if not checks:
        return
    peak_points = _vertices(model)
    for source in sources:
        for f in frequencies:
            peak = np.abs(_incident.values(source, background, peak_points, f)).max()
            if peak == 0:
                continue
            for check in checks:
                ratio = _ratio(check, source, background, f) / peak
                if ratio > CONTACT:
                    raise ValueError(
                        f"The {_name(source)} {check.what} is {ratio:.1e} of its peak "
                        f"in the physical region, above {CONTACT:.0e}. "
                        f"{check.remedy}"
                    )


def _check_floquet_faces(
    model: Model, background: Background, sources: Sequence[Incident]
) -> None:
    """Raise where a scatterer owns a face of a Floquet surface.

    The scattered field leaves a Floquet port in the medium behind it, which
    is the background's layer there: a scatterer on the face would radiate
    into a medium the port does not describe.

    Raises:
        ValueError: Naming the surface and the region.
    """
    surfaces = {
        s for p in model.ports if isinstance(p, FloquetPort) for s in surfaces_of(p)
    }
    if not surfaces:
        return
    faces = Faces.of(model)
    scatterer = scatterer_elements(model, background)
    owner = region_of(model.mesh, scatterer_regions(model, background))
    for row, names in enumerate(faces.surfaces):
        for name in sorted(surfaces.intersection(names)):
            tet = int(faces.tets[row, 0])
            if scatterer[tet]:
                raise ValueError(
                    f"The {_name(sources[0])} meets a scatterer on the Floquet "
                    f"surface {name!r} (region {owner[tet]!r}): the scattered "
                    "field leaves through that face in the background stack's "
                    "medium. Put that layer in Model(background=...), or keep the "
                    "scatterer off the face."
                )


def _vertices(model: Model) -> np.ndarray:
    """The vertices of the physical region (outside the layer), ``(n, 3)`` m."""
    mesh = model.mesh
    return np.asarray(mesh.nodes, float)[
        np.unique(mesh.volume_elements[_physical(model)])
    ]


def _ratio(
    check: _Check,
    source: Incident,
    background: Background,
    f: float,
    *,
    electric: Any = _incident.values,
    magnetic: Any = _incident.magnetic,
) -> float:
    """The peak of the check's quantity, read with ``electric`` and ``magnetic``."""
    pts = check.points.reshape(-1, 3)
    if check.magnetic:
        eta = _incident.impedance_at(background, pts)[:, None]
        field = eta * magnetic(source, background, pts, f)
    else:
        field = electric(source, background, pts, f)
    field = field.reshape(check.points.shape)
    if check.normals is not None:
        field = np.cross(check.normals[:, None, :], field)
    return float(np.abs(field).max()) if field.size else 0.0


# --- a field saved as values --------------------------------------------------------


def check_tabulated(
    model: Model,
    sources: Sequence[Incident],
    frequencies: Sequence[float],
    *,
    order: int,
    adaptive: bool,
    comm: Any = None,
) -> None:
    """Raise if a table of values does not fit the solve about to run.

    Checks, before any factorization, the order, that every frequency the
    solve evaluates the field at is held (the grid, and on an adaptive sweep
    the nodes of the load's expansion), and that every moment point of the
    physical region is held. The points of the contact and wall checks are
    found by `check_contact`'s own lookups.

    Raises:
        ValueError: Naming what is missing and how to tabulate it. Under
            ``comm`` every rank raises when one rank misses a point.
    """
    tables = [s for s in sources if isinstance(s, TabulatedIncidentField)]
    if not tables:
        return
    wanted = [float(f) for f in frequencies]
    if adaptive:
        from gfem._sweep.chebyshev import nodes

        omegas = 2 * np.pi * np.asarray(wanted)
        wanted += [float(w) / (2 * math.pi) for w in nodes(omegas)]
    interpolant = moment_interpolant(model, order, elements=_physical(model), comm=comm)
    for table in tables:
        if table.order != order:
            raise ValueError(
                f"The TabulatedIncidentField {table.name!r} was tabulated for "
                f"order={table.order} and the solve is of order={order}: its points "
                "are those of its order. Tabulate it again with "
                f"IncidentField.tabulate(model, frequency, order={order})."
            )
        for f in wanted:
            if not table.has_frequency(f):
                raise ValueError(table._no_frequency(f))  # noqa: SLF001
        lost = table.missing(interpolant.points)
        if _mpi.agree_any(comm, flag=len(lost) > 0):
            where = (
                ""
                if len(lost) == 0
                else f" ({len(lost)} on this rank, the first at "
                f"({lost[0, 0]:.6g}, {lost[0, 1]:.6g}, {lost[0, 2]:.6g}) m)"
            )
            raise ValueError(
                f"The TabulatedIncidentField {table.name!r} does not hold every "
                f"point the solve reads the field at{where}: it was tabulated on "
                "another mesh, on moved nodes, or on a model whose layer is "
                "larger. Tabulate the field on this model, "
                "IncidentField.tabulate(model, frequency, order=...)."
            )


def _table_points(
    model: Model, background: Background, order: int
) -> tuple[np.ndarray, np.ndarray]:
    """The points of :math:`E` and of :math:`H` a solve of ``order`` reads.

    The moment points of the physical region (the load and the kept fields), and
    with checks to make, its vertices (their peak) and the faces' points of the
    checks; :math:`H` at the faces of the perfect magnetic walls only.
    """
    checks = _checks(model, background)
    moment = moment_interpolant(model, order, elements=_physical(model), comm=None)
    e_points = [moment.points]
    h_points: list[np.ndarray] = []
    if checks:
        e_points.append(_vertices(model))
    for check in checks:
        (h_points if check.magnetic else e_points).append(check.points.reshape(-1, 3))
    h_all = np.concatenate(h_points) if h_points else np.empty((0, 3))
    return np.unique(np.concatenate(e_points), axis=0), np.unique(h_all, axis=0)


def tabulate(
    source: IncidentField,
    model: Any,
    frequency: float | Sequence[float],
    *,
    order: int,
    sweep: str,
) -> TabulatedIncidentField:
    """`IncidentField.tabulate`: ``source``'s values at the points of a solve."""
    from gfem._checks import is_traced
    from gfem._sweep.chebyshev import nodes
    from gfem.errors import NonDifferentiableError

    if not isinstance(model, Model):
        raise TypeError(
            "IncidentField.tabulate takes model= a gfem.Model, got "
            f"{type(model).__name__}."
        )
    if sweep not in ("uniform", "adaptive"):
        raise ValueError(f"sweep must be 'uniform' or 'adaptive', got {sweep!r}.")
    if isinstance(order, bool) or int(order) != order or order < 1:
        raise ValueError(f"order must be an integer of 1 or more, got {order!r}.")
    background = model.background
    if background is None:
        raise ValueError(
            f"The IncidentField {source.name!r} travels in the model's background: "
            "give it one, Model(background=...)."
        )
    traced = {
        "parameters": source.parameters,
        "frequency": frequency,
        "mesh nodes": model.mesh.nodes,
        "background planes": (background.interfaces, background.ground),
    }
    for what, value in traced.items():
        if is_traced(value):
            raise NonDifferentiableError(
                f"IncidentField.tabulate samples the field at concrete values, and "
                f"the {what} are computed inside jax.grad, jax.jit or jax.vmap "
                "here. Tabulate outside the transformed function, from "
                "concrete values."
            )
    grid = np.atleast_1d(np.asarray(frequency, float))
    if (
        grid.ndim != 1
        or len(grid) == 0
        or not np.isfinite(grid).all()
        or (grid <= 0).any()
    ):
        raise ValueError(
            f"frequency must be one or more positive finite frequencies in Hz, got "
            f"{frequency!r}."
        )
    if len(np.unique(grid)) != len(grid):
        raise ValueError(f"frequency must be distinct, got {frequency!r}.")
    # what the solve refuses of the function, refused here with the same words
    check_incident_model(model, [source])
    check_contact(model, [source], tuple(float(f) for f in grid))
    # the table is keyed by the frequencies given and the expansion's nodes; the
    # function is called where the solve calls it: f -> omega -> omega / 2 pi
    held = [float(f) for f in grid]
    if sweep == "adaptive":
        for w in nodes(2 * np.pi * grid):
            f = float(w) / (2 * math.pi)
            if all(abs(f - g) > _SAME_FREQUENCY * g for g in held):
                held.append(f)
    calls = [2 * math.pi * f / (2 * math.pi) for f in held]
    points, h_all = _table_points(model, background, order)
    e_values = np.stack(
        [_incident.values(source, background, points, f) for f in calls]
    )
    h_values = np.stack(
        [
            _incident.magnetic(source, background, h_all, f)
            if len(h_all)
            else np.empty((0, 3), complex)
            for f in calls
        ]
    )
    return TabulatedIncidentField(
        source.name, int(order), tuple(held), points, e_values, h_all, h_values
    )


# --- the load -------------------------------------------------------------------


def _physical(model: Model) -> np.ndarray:
    """One boolean per tetrahedron: in the solve domain, outside the layer."""
    layer = _elements_of(model.mesh, layer_regions(model))
    return model._domain.active & ~layer  # noqa: SLF001


def _robin(coupling: Any) -> tuple[Any, ...]:
    pieces = getattr(coupling, "pieces", None)
    return (coupling.piece,) if pieces is None else tuple(pieces)


#: Relative quasi-periodicity residual above which an incident field is refused
#: on a periodic cell. Paired nodes match within 1e-6 of the shortest edge
#: (`gfem._periodic.REL_TOL`), which shifts a field that resolves its wave by
#: at most k h 1e-6, about 1e-6; a real phase error of dphi gives a residual
#: of about dphi, and round-off gives 1e-14: 1e-5 sits a decade above the
#: first, and a phase error under it moves the array less than the
#: discretization does.
QUASI_PERIODIC_TOL = 1e-5


class IncidentColumns:
    r"""The right-hand sides :math:`A_\mathrm{bg}(\chi\Pi w)` of incident sources.

    Built per forward on the concrete model, after the contact and wall
    checks (`check_contact`) at every frequency of the sweep.
    """

    def __init__(
        self,
        model: Model,
        system: SystemOperator,
        sources: Sequence[Incident],
        *,
        order: int,
        stretch: Stretch | None,
        comm: Any = None,
        wave_vector: Any = None,
        swept: bool = False,
    ) -> None:
        """Prepare the loads (`check_contact` has run on the model).

        ``wave_vector`` and ``swept`` are the solve's: the background operator
        lives on the same Bloch space.

        Under ``comm`` each rank builds its own rows: the interpolant is a
        state every holder of a DOF agrees on, and the background operator
        applied to it gives this rank's part of the load, which the solve
        sums over ranks.
        """
        from gfem._engine.driven import driven_operator

        background = model.background
        assert background is not None  # noqa: S101 - checked at the rule
        self.sources = tuple(sources)
        self.background = background
        self.model = model
        self.interpolant = moment_interpolant(
            model, order, elements=_physical(model), comm=comm
        )
        op = system.operator
        if comm is not None and op.expansion is not None:
            raise NotImplementedError(
                "An incident field on a periodic cell across MPI ranks is not "
                "supported: solve it on one process."
            )
        self.layout = ONE_PROCESS if op.layout is None else op.layout
        bg_model = background_model(model, background)
        bg = driven_operator(
            bg_model,
            order,
            wave_vector=wave_vector,
            swept=swept,
            stretch=stretch,
            comm=comm,
        )
        if bg.space is not op.space:  # pragma: no cover - same key by construction
            raise RuntimeError("The background operator is not on the solve space.")
        self.bg_model, self.bg = bg_model, bg
        robin = [p for c in system.surfaces for p in _robin(c)]
        self.operator = dataclasses.replace(bg, pieces=[*bg.pieces, *robin], fixed=None)
        self.system = system
        self.free = free_mask(op.space.FreeDofs(), op.space.ndof)
        #: The solve space's expansion to the unpaired space (periodic cell).
        self.expansion = op.expansion
        self._last: tuple[float, np.ndarray] | None = None

    def coefficients(self, omega: float) -> np.ndarray:
        r""":math:`\chi\Pi w` of each source at ω, ``(N, n_sources)``.

        The last frequency's is kept: the load and the scattered field a
        port wave reads share one evaluation of :math:`w`. Do not modify it.
        """
        if self._last is not None and self._last[0] == omega:
            return self._last[1]
        f = omega / (2 * math.pi)
        points = self.interpolant.points
        w = np.stack(
            [self.interpolant(self._values(s, points, f)) for s in self.sources],
            axis=1,
        )
        if self.expansion is not None:
            w = self._restricted(w, f)
        self._last = (omega, w)
        return w

    def _restricted(self, w: np.ndarray, frequency: float) -> np.ndarray:
        r"""The interpolant on the periodic solve space, :math:`R w_u`.

        The interpolant lives on the unpaired space; :math:`R w_u` is its
        field when it repeats across the pairs with the solve's Bloch phase,
        and then :math:`P R w_u = w_u`. The relative residual
        :math:`\lVert w_u - PRw_u\rVert / \lVert w_u\rVert` of each source is
        checked against `QUASI_PERIODIC_TOL`.

        Raises:
            ValueError: A source does not repeat across the pairs.
        """
        expansion = self.expansion
        assert expansion is not None  # noqa: S101 - the caller's guard
        restricted = expansion.restrict(w)
        reach = np.asarray(expansion.matrix @ restricted)
        size = np.linalg.norm(w, axis=0)
        residual = np.linalg.norm(w - reach, axis=0)
        for k, source in enumerate(self.sources):
            if residual[k] > QUASI_PERIODIC_TOL * size[k]:
                raise ValueError(
                    f"The incident field {source.name!r} does not repeat across "
                    "the cell's periodic pairs with the solve's Bloch phase: its "
                    "relative residual off the Bloch-periodic "
                    f"space is {residual[k] / size[k]:.1e} at {frequency:g} Hz "
                    f"(above {QUASI_PERIODIC_TOL:g}). Give a field with "
                    "w(x + a) = exp(-i k.a) w(x) for each pair translation a "
                    "and the Driven's wave_vector."
                )
        return restricted

    def _values(self, source: Incident, points: np.ndarray, f: float) -> np.ndarray:
        """The values of ``source`` at the moment points: the field's ``(n, 3)``."""
        return _incident.values(source, self.background, points, f)

    def transposed(self, omega: float, adjoint: np.ndarray) -> np.ndarray:
        r""":math:`A_\mathrm{bg}^\mathsf{T}\lambda` at ω, ``(N, n_sources)``.

        The load's operator transposed: the background pieces and the wave
        ports' Robin pieces (complex symmetric), and the modal correction
        :math:`U C V^\mathsf{T}` as :math:`V C^\mathsf{T} U^\mathsf{T}`. Rows
        off the free DOFs are zero, as the load's are.
        """
        lam = np.where(self.free[:, None], adjoint, 0)
        op = self.operator
        y = np.zeros_like(lam)
        for k, piece in enumerate(op.pieces):
            y += complex(piece.theta(omega)) * op.apply(k, lam)
        if self.system.corrected:
            term = self.system.corrections(omega).transposed()
            right = term.left if term.right is None else term.right
            y += term.left @ (term.coefficients @ self.layout.pair(right, lam))
        y[~self.free] = 0
        return y

    def plane_term(self, omega: float, adjoint: np.ndarray) -> np.ndarray:
        r"""The stack planes' cotangent of the load at fixed nodes, ``(m,)`` real.

        With :math:`\lambda` the adjoint of the incident columns and
        :math:`z = P^\mathsf{T}A_\mathrm{bg}^\mathsf{T}\lambda` the cotangent
        `node_term` contracts with :math:`w`, the term
        :math:`\operatorname{Re}\sum_p z_p\cdot\partial w(x_p)/\partial z_i`
        per plane :math:`z_i` (the interfaces from the bottom up, then the
        ground plane), each moment point keeping the layer the load's
        :math:`w` gives it (`gfem._incident.plane_derivative`). Only
        `gfem.PlaneWave` columns read the planes; the others add zero. The
        mesh nodes that move with a plane are the node term's.

        Args:
            omega: Angular frequency, rad/s.
            adjoint: :math:`\lambda`, ``(N, n_sources)``: the incident columns'.
        """
        background = self.background
        count = len(background.interfaces) + (background.ground is not None)
        out = np.zeros(count)
        frequency = omega / (2 * math.pi)
        points = self.interpolant.points
        lam = np.where(self.free[:, None], adjoint, 0)
        y = None
        for j, source in enumerate(self.sources):
            d = _incident.plane_derivative(source, background, points, frequency)
            if d is None:
                continue
            if y is None:
                y = self.transposed(omega, lam)
            z = self.interpolant.transposed(y[:, j])
            out += np.real(np.einsum("na,nai->i", z, d))
        return out

    def parameter_term(
        self, omega: float, adjoint: np.ndarray, direct: np.ndarray
    ) -> list[Any]:
        r"""The parameter cotangent of each source's load and port reading at ω.

        With :math:`\lambda_j` the adjoint of incident column :math:`j`
        (``adjoint``, ``(N, n_sources)``) and :math:`F D\bar a_j` the port
        waves' cotangent loaded on the ports' functionals (``direct``, the same
        shape), the cotangent of the field's values at the moment points is
        :math:`z_j = P^\mathsf{T} y_j` with

        .. math::

            y_j = A_\mathrm{bg}^\mathsf{T}\lambda_j - F D\bar a_j

        on the free DOFs (`transposed`; zero elsewhere): the first term is the
        load, reached through the total field :math:`u`, the second the ports'
        direct reading of the scattered field :math:`u - \chi\Pi w`. The
        parameter cotangent is the vector-Jacobian product of the source's
        function at :math:`z_j` (`gfem._incident.parameter_cotangent`).

        Args:
            omega: Angular frequency, rad/s.
            adjoint: :math:`\lambda_j`: the incident columns' adjoint, or, with
                port waves read by reciprocity, :math:`Z\bar a_j` from the
                ports' own solutions :math:`Z`.
            direct: :math:`F D\bar a_j` on the same rows.

        Returns:
            Per source, the cotangent of its ``parameters`` (a pytree of
            their structure), or ``None`` for a source without parameters.
        """
        frequency = omega / (2 * math.pi)
        points = self.interpolant.points
        y = self.transposed(omega, np.where(self.free[:, None], adjoint, 0))
        y -= np.where(self.free[:, None], direct, 0)
        out: list[Any] = []
        for j, source in enumerate(self.sources):
            if getattr(source, "parameters", None) is None:
                out.append(None)
                continue
            z = self.interpolant.transposed(y[:, j])
            out.append(
                _incident.kind_of(source).parameter_cotangent(
                    source, points, frequency, z
                )
            )
        return out

    def node_term(
        self,
        omega: float,
        adjoint: np.ndarray,
        op: DrivenOperator,
        *,
        form: str,
        waves: str | None,
        comm: Any = None,
    ) -> np.ndarray:
        r"""The node cotangent of the load's own dependence, ``(n_nodes, 3)``, per m.

        With :math:`\lambda` the adjoint of the incident columns, the
        :math:`\operatorname{Re}(\lambda^\mathsf{T}\delta b)` that the stock
        pass on the scattered field :math:`u - \chi\Pi w` leaves out
        (`gfem._engine.incident` module docstring):

        - the interpolant's own, :math:`z = P^\mathsf{T}A_\mathrm{bg}^\mathsf{T}
          \lambda` (`transposed`) contracted with :math:`w` and
          :math:`\nabla w` at the moment points (`MomentInterpolant.pullback`);
        - the scatterer's: :math:`-\lambda^\mathsf{T}\delta D\,\chi\Pi w`, one
          node pass on the model's volume terms and the background model's, on
          the scatterer elements, with the pairs :math:`(-\lambda, \chi\Pi w)` and
          :math:`(\lambda, \chi\Pi w)`; on the absorbing traces of both
          models with the same pairs, on the faces a scatterer element lies
          behind (their admittance reads that element's material, so they
          differ there); and on the model's own interior sheet and impedance
          traces. The layer's terms and the absorbing faces of background
          elements are the same in both models, so they cancel in :math:`D`;
          the port pass carries the wave ports' (`gfem._engine.port_pass`).

        Args:
            omega: Angular frequency, rad/s.
            adjoint: :math:`\lambda`, ``(N, n_sources)``: the incident columns'.
            op: The model's driven operator (`DrivenRule.operator`).
            form: The sensitivity form of the rule.
            waves: Who holds the wave ports' faces (`DrivenRule.wave_faces_held`).
            comm: The resolved communicator.

        Returns:
            This rank's part under ranks.
        """
        from gfem._engine.driven import operator_terms
        from gfem._engine.sensitivity import sensitivity
        from gfem._engine.terms import _bits, face_owner

        model, bg_model, bg = self.model, self.bg_model, self.bg
        frequency = omega / (2 * math.pi)
        lam = np.where(self.free[:, None], adjoint, 0)
        out = np.zeros(np.shape(model.mesh.nodes))
        nodes = np.asarray(model.mesh.nodes)
        y = self.transposed(omega, lam)
        points = self.interpolant.points
        for j, source in enumerate(self.sources):
            w = _incident.values(source, self.background, points, frequency)
            jacobian = _incident.jacobian(source, self.background, points, frequency)
            out += self.interpolant.pullback(y[:, j], w, jacobian, nodes)
        # the scatterer's terms: its volume terms on its elements, the
        # absorbing traces on the faces it lies behind (their admittance reads
        # that element's material), and the model's traces the background has
        # none of
        x = self.coefficients(omega)
        mask = scatterer_elements(model, self.background)
        part = comm is not None
        bits = _bits(mask, op.built.cell_order, "tetrahedron", part=part)
        owner = face_owner(model)
        behind = (owner >= 0) & mask[np.maximum(owner, 0)]
        faces = _bits(behind, op.built.facet_order, "triangle", part=part)
        own = operator_terms(model, op, nodes=True, waves=waves)
        background = operator_terms(bg_model, bg, nodes=True, waves=waves)
        absent = {t.name for t in background}
        terms = [
            _restricted(t, bits, faces)
            for t in own
            if t.kind in _VOLUME or t.owner is not None or t.name not in absent
        ]
        shared = [
            _restricted(t, bits, faces)
            for t in background
            if t.kind in _VOLUME or t.owner is not None
        ]
        for pair_op, pair_model, pair_terms, sign in (
            (op, model, terms, -1),
            (bg, bg_model, shared, 1),
        ):
            pair = pair_op.pair(
                sign * lam,
                x,
                weights=pair_op.weights(omega, laws=False),
                domain=em_region(pair_model, pair_op.built),
            )
            found = sensitivity(
                pair_model,
                [pair],
                {("nodes",)},
                form=form,
                terms=lambda _nodes, t=pair_terms: t,
                comm=comm,
            )
            out += found["nodes",]
        return out

    def port_waves(self, omega: float, z: np.ndarray) -> np.ndarray:
        r"""``(n_ports, n_sources)``: :math:`z_i^\mathsf{T} b_c`, the ports' overlaps.

        ``z`` ``(N, n_ports)`` holds each port's own solution :math:`z_i =
        A^{-1} g_i`, and :math:`b_c` is the load (`__call__`), so the product
        is :math:`g_i^\mathsf{T} A^{-1} b_c` for a complex symmetric
        :math:`A`: the port's reading of the total field, before the port's own
        reading of :math:`\chi\Pi w` is taken out (`SourceColumns.port_waves`).
        """
        return np.asarray(self.layout.pair(self(omega), z)).T

    def __call__(self, omega: float) -> np.ndarray:
        """The loads at ω, ``(N, n_sources)``."""
        w = self.coefficients(omega)
        op = self.operator
        b = np.zeros_like(w)
        for k, piece in enumerate(op.pieces):
            b += complex(piece.theta(omega)) * op.apply(k, w)
        if self.system.corrected:
            term = self.system.corrections(omega)
            right = term.left if term.right is None else term.right
            b += term.left @ (term.coefficients @ self.layout.pair(right, w))
        b[~self.free] = 0
        return b


#: The kinds of the volume terms of a driven operator.
_VOLUME = ("gradient", "value", "curl")


def _restricted(term: Any, elements: Any, faces: Any) -> Any:
    """``term`` restricted to the scatterer (``elements``) or its faces.

    A volume term goes on the scatterer's elements and an absorbing trace (a
    face term whose coefficient reads the element behind each face) on the
    faces behind which a scatterer element lies; any other trace stays whole.
    """
    if term.kind in _VOLUME:
        return dataclasses.replace(term, elements=elements)
    if term.owner is not None:
        return dataclasses.replace(term, elements=faces)
    return term


def incident_columns(
    model: Model,
    system: SystemOperator,
    sources: Sequence[Incident],
    *,
    order: int,
    stretch: Stretch | None,
    comm: Any = None,
    wave_vector: Any = None,
    swept: bool = False,
) -> Callable[[float], np.ndarray]:
    """The loads of ``sources`` as a function of ω (see `IncidentColumns`)."""
    return IncidentColumns(
        model,
        system,
        sources,
        order=order,
        stretch=stretch,
        comm=comm,
        wave_vector=wave_vector,
        swept=swept,
    )


def incident_coefficients(field: Field, part: IncidentPart) -> np.ndarray:
    r""":math:`\chi\Pi w` on ``field``'s space and rows, engine coefficients.

    The moment interpolant of ``part``'s source at the field's frequency,
    on the elements of the field's support outside the layer. Under ranks,
    this rank's piece, padded like the field's (collective).
    """
    from gfem._engine.moments import field_interpolant

    mesh = field.mesh
    if mesh.dim == 2:
        from gfem._engine.incident2d import incident_coefficients_2d

        return incident_coefficients_2d(field, part)
    comm = field._communicator  # noqa: SLF001
    elements = ~_elements_of(mesh, part.layers)
    interpolant = field_interpolant(
        mesh,
        field.support,
        field._excluded,  # noqa: SLF001
        field.order,
        elements=elements,
        comm=comm,
    )
    f = float(np.real(np.asarray(field.omega))) / (2 * math.pi)
    values = interpolant(
        _incident.values(part.source, part.background, interpolant.points, f)
    )
    if comm is None:
        return values
    out = np.zeros(np.shape(field.coefficients)[0], complex)
    out[: len(values)] = values
    return out


def incident_node_pullback(
    field: Field, part: IncidentPart, cotangent: np.ndarray
) -> np.ndarray:
    r"""The node cotangent of :math:`\operatorname{Re}(y^\mathsf{T}\chi\Pi w)`.

    The adjoint of `incident_coefficients`' node derivative: with the node
    velocity :math:`V`, :math:`\delta(\chi\Pi w) = P\,[(\nabla V)^\mathsf{T}w
    + (\nabla w)V]` at the moment points
    (`gfem._engine.moments.MomentInterpolant.pullback`), the cutoff
    :math:`\chi` being the interpolant's element set, which topology fixes.

    Args:
        field: The field whose space and nodes the coefficients live on.
        part: Its incident part.
        cotangent: :math:`y`, on the field's rows (under ranks this rank's
            piece).

    Returns:
        ``(n_nodes, 3)``, real, per metre: under ranks this rank's part.
    """
    from gfem._engine.moments import field_interpolant

    mesh = field.mesh
    interpolant = field_interpolant(
        mesh,
        field.support,
        field._excluded,  # noqa: SLF001
        field.order,
        elements=~_elements_of(mesh, part.layers),
        comm=field._communicator,  # noqa: SLF001
    )
    f = float(np.real(np.asarray(field.omega))) / (2 * math.pi)
    points = interpolant.points
    w = _incident.values(part.source, part.background, points, f)
    jacobian = _incident.jacobian(part.source, part.background, points, f)
    rows = interpolant.matrix.shape[0]
    return interpolant.pullback(
        np.asarray(cotangent)[:rows], w, jacobian, np.asarray(mesh.nodes, float)
    )


def incident_plane_pullback(
    field: Field, part: IncidentPart, cotangent: np.ndarray
) -> np.ndarray:
    r"""The stack-plane cotangent of :math:`\operatorname{Re}(y^\mathsf{T}\chi\Pi w)`.

    At fixed nodes the interpolant moves with the plane wave's field alone:
    with :math:`z = P^\mathsf{T}y` at the moment points, the term is
    :math:`\operatorname{Re}\sum_p z_p\cdot\partial w(x_p)/\partial z_i` per
    plane :math:`z_i` (`gfem._incident.plane_derivative`; each point keeps
    the layer the field's :math:`w` gives it), the same contraction as the
    load's (`IncidentColumns.plane_term`). The mesh nodes that move with a
    plane are the node pullback's.

    Args:
        field: The field whose space and nodes the coefficients live on.
        part: Its incident part, with concrete planes.
        cotangent: :math:`y`, on the field's rows.

    Returns:
        The interfaces from the bottom up, then the ground plane (when there
        is one): ``(m,)``, real, per metre. Zero where the source reads no
        plane.
    """
    from gfem._engine.moments import field_interpolant

    background = part.background
    count = len(background.interfaces) + (background.ground is not None)
    mesh = field.mesh
    interpolant = field_interpolant(
        mesh,
        field.support,
        field._excluded,  # noqa: SLF001
        field.order,
        elements=~_elements_of(mesh, part.layers),
        comm=field._communicator,  # noqa: SLF001
    )
    f = float(np.real(np.asarray(field.omega))) / (2 * math.pi)
    d = _incident.plane_derivative(part.source, background, interpolant.points, f)
    if d is None:
        return np.zeros(count)
    rows = interpolant.matrix.shape[0]
    z = interpolant.transposed(np.asarray(cotangent)[:rows])
    return np.real(np.einsum("na,nai->i", z, d))


def incident_parameter_pullback(
    field: Field, part: IncidentPart, cotangent: np.ndarray
) -> Any:
    r"""The parameter cotangent of :math:`\operatorname{Re}(y^\mathsf{T}\chi\Pi w)`.

    With :math:`z = P^\mathsf{T}y` at the moment points, the vector-Jacobian
    product of the source's function in its parameters at :math:`z`
    (`gfem._incident.parameter_cotangent`): the same contraction as the
    load's (`IncidentColumns.parameter_term`).

    Args:
        field: The field whose space the coefficients live on.
        part: Its incident part, with concrete parameters.
        cotangent: :math:`y`, on the field's rows.

    Returns:
        A pytree of the structure of ``part.source.parameters``.
    """
    from gfem._engine.moments import field_interpolant

    mesh = field.mesh
    interpolant = field_interpolant(
        mesh,
        field.support,
        field._excluded,  # noqa: SLF001
        field.order,
        elements=~_elements_of(mesh, part.layers),
        comm=field._communicator,  # noqa: SLF001
    )
    f = float(np.real(np.asarray(field.omega))) / (2 * math.pi)
    rows = interpolant.matrix.shape[0]
    z = interpolant.transposed(np.asarray(cotangent)[:rows])
    return _incident.kind_of(part.source).parameter_cotangent(
        part.source, interpolant.points, f, z
    )
