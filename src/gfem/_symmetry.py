"""Mirror-symmetry planes declared on a `Model`."""

from __future__ import annotations

import dataclasses
import itertools
import math
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np

from gfem._boundaries import (
    PEC,
    PMC,
    Conductor,
    FloquetPort,
    Impedance,
    LumpedPort,
    Periodic,
    WavePort,
    surfaces_of,
)
from gfem._checks import host_values, is_traced, static_float
from gfem._domain import physics_of
from gfem._materials import (
    _TENSOR_TOL,
    Material,
    MaterialField,
    PermeabilityLaw,
    PermittivityLaw,
    _is_law_tuple,
    lossy_permittivity,
    principal_tensor,
)
from gfem._periodic import REL_TOL
from gfem._pytree import readonly
from gfem.mesh import (
    _TET_EDGES,
    _TET_FACES,
    _TRI_EDGES,
    Mesh,
    Region,
    _segment_neighbours,
    _shortest_edges,
    _Topology,
    _triangle_neighbours,
)

if TYPE_CHECKING:
    from gfem.model import Model


def _length(value: float, mesh: Mesh) -> str:
    """``value`` in the mesh's length unit (`gfem._pml._length`, imported late).

    `gfem._pml` reads the problems, which read the guarded readers, which read
    this module: the import waits until a message is built.
    """
    from gfem._pml import _length as length

    return length(value, mesh)


_AXES = ("x", "y", "z")
_WALLS = ("PEC", "PMC", "both")


@dataclasses.dataclass(frozen=True)
class SymmetryPlane:
    r"""A mirror-symmetry plane of the device, declared on a `Model`.

    The mesh holds one side of the plane; the full device is the meshed part
    and its mirror image through the plane, with the reflection
    :math:`R = I - 2\hat n\hat n^\mathsf{T}` and :math:`\hat n` the unit
    vector of ``axis``. The ``wall`` is the condition the fields obey on the
    plane. A ``"PEC"`` plane makes the electric field odd under :math:`R`
    (parity :math:`-1`: :math:`\hat n\times E = 0` on the plane) and the
    magnetic field even. A ``"PMC"`` plane is the opposite, with :math:`E`
    even (parity :math:`+1`: :math:`\hat n\times H = 0`).

    A ``"both"`` plane picks no parity: the device is symmetric, but the drive
    need not be. Every field splits as :math:`E = E_+ + E_-` into its even and
    odd parts, :math:`E_\pm = \tfrac12(E \pm R\,E\circ R)`, and each part
    solves on the meshed side with its own wall, PMC for :math:`E_+` and PEC
    for :math:`E_-`. With :math:`m` such planes the :math:`2^m` sectors are all
    solved, each under the part of the drive of its parity
    :math:`P_s = \prod_i (1 + \chi_{s,i} g_i)/2`, and added: the answer is the
    full device's under any drive, at the cost of :math:`2^m` solves on
    :math:`1/2^m` of the volume. A source lying in the plane loads each sector
    with the part of its moment that sector can carry; a source off the plane
    loads each with half of itself per split plane, the other half being its
    image. Split and fixed planes can be mixed on one model (the characters run
    over the split planes only), and only `gfem.Driven` is solved on a model
    with a split plane.

    Attributes:
        axis: ``"x"``, ``"y"`` or ``"z"``, the axis of the plane's normal.
        wall: ``"PEC"``, ``"PMC"`` or ``"both"``, required.
        position: Where the plane cuts its axis, in m (a fixed finite
            number, not differentiated).

    Raises:
        TypeError: ``axis`` or ``wall`` is not a string, or ``position`` is
            not a number or is traced by JAX.
        ValueError: ``axis`` is not ``"x"``, ``"y"`` or ``"z"``, ``wall`` is
            not ``"PEC"``, ``"PMC"`` or ``"both"``, or ``position`` is not
            finite.

    Example:
        A half model, the mesh covering :math:`y \ge 0` of a device that is
        symmetric about :math:`y = 0` (the field is even there)::

            model = gfem.Model(
                mesh,
                materials=materials,
                symmetry_planes=gfem.SymmetryPlane("y", "PMC"),
            )
    """

    axis: str
    wall: str
    position: float = dataclasses.field(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        for name, choices in (("axis", _AXES), ("wall", _WALLS)):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(
                    f"SymmetryPlane {name} must be a string, one of "
                    f"{', '.join(map(repr, choices))}; got {value!r}."
                )
            if value not in choices:
                raise ValueError(
                    f"SymmetryPlane {name} {value!r} is unknown; the choices "
                    f"are {', '.join(map(repr, choices))}."
                )
        if is_traced(self.position):
            raise TypeError(
                "SymmetryPlane position is a fixed value and gfem does not "
                "differentiate with respect to it. Pass a concrete number "
                "in m."
            )
        if isinstance(self.position, (str, bytes, bool)) or not hasattr(
            self.position, "__float__"
        ):
            raise TypeError(
                f"SymmetryPlane position must be a real number in m, got "
                f"{self.position!r}."
            )
        position = static_float(self.position, "SymmetryPlane position", "")
        if not math.isfinite(position):  # pragma: no cover - static_float raises
            raise ValueError("SymmetryPlane position must be finite.")
        object.__setattr__(self, "position", position)


def as_tuple(value: Any) -> tuple:
    """One plane or an iterable of items, as a tuple (items not checked)."""
    if isinstance(value, SymmetryPlane):
        return (value,)
    if isinstance(value, (str, bytes)):
        raise TypeError(f"symmetry_planes takes SymmetryPlane values; got {value!r}.")
    try:
        return tuple(value)
    except TypeError:
        raise TypeError(
            "symmetry_planes takes a SymmetryPlane or an iterable of them, "
            f"got {type(value).__name__}."
        ) from None


def sorted_planes(planes: tuple[SymmetryPlane, ...]) -> tuple[SymmetryPlane, ...]:
    """``planes`` sorted by axis.

    Raises:
        ValueError: Two planes share an axis.
    """
    axes = [p.axis for p in planes]
    for axis in _AXES:
        if axes.count(axis) > 1:
            raise ValueError(
                f"symmetry_planes has two planes on axis {axis!r}; a device "
                "has at most one symmetry plane per axis."
            )
    return tuple(sorted(planes, key=lambda p: _AXES.index(p.axis)))


# --- the wall on the plane -----------------------------------------------------


def describe(plane: SymmetryPlane, mesh: Mesh) -> str:
    """The plane as messages name it: ``the PMC symmetry plane y = 0 um``.

    A split plane is ``the "both" symmetry plane y = 0 um``.
    """
    wall = '"both"' if is_split(plane) else plane.wall
    return f"the {wall} symmetry plane {plane.axis} = {_length(plane.position, mesh)}"


def is_split(plane: SymmetryPlane) -> bool:
    """Whether ``plane`` is a split plane (``wall="both"``): every sector is solved."""
    return plane.wall == "both"


def is_pec(plane: SymmetryPlane) -> bool:
    """Whether ``plane`` is a PEC wall (else a PMC one).

    Every wall-dependent branch asks here, so that a split plane, which has
    no wall, never falls on the PMC side of an ``else``.

    Raises:
        RuntimeError: ``plane`` is a split plane: only a sector model, whose
            planes have concrete walls, reaches a wall-dependent code path.
    """
    if is_split(plane):
        raise RuntimeError(
            f"a split plane reached a wall-dependent code path: {plane!r} has "
            "no wall; only a sector model (concrete walls) is solved or read."
        )
    return plane.wall == "PEC"


def region_name(plane: SymmetryPlane) -> str:
    """The surface region that holds the unnamed faces of ``plane``."""
    return f"symmetry_{plane.axis}"


@dataclasses.dataclass(frozen=True, eq=False)
class _PlaneFaces:
    """What the mesh holds on one plane (static, from the imported nodes).

    Attributes:
        sigma: The kept side, +1 or -1.
        tol: The distance (m) within which a node is on the plane.
        tets: The volume element behind each hull face on the plane.
        named: ``(surface, faces on the plane, faces in all)`` of every
            surface region with a face on the plane, region-tag order,
            the region of the unnamed faces included.
    """

    sigma: int
    tol: float
    tets: np.ndarray
    named: tuple[tuple[str, int, int], ...]


@dataclasses.dataclass(frozen=True, eq=False)
class _Layout:
    """The plane faces of a topology and, when faces were added, its new topology.

    ``topology`` is ``None`` when nothing was appended. It holds no reference
    to the topology the layout is memoized on, so the memo pins nothing.
    """

    topology: _Topology | None
    planes: tuple[_PlaneFaces, ...]


_LAYOUTS: weakref.WeakKeyDictionary[_Topology, dict[tuple, _Layout]] = (
    weakref.WeakKeyDictionary()
)

# Tet edge number of the edge opposite vertex m of the triangle that is face k.
_FACE_MID = np.array(
    [
        [_TET_EDGES.index(tuple(sorted(set(face) - {face[m]}))) for m in range(3)]
        for face in _TET_FACES.tolist()
    ]
)


def layout(topology: _Topology, planes: tuple[SymmetryPlane, ...]) -> _Layout:
    """The plane faces of ``topology``, with the unnamed ones appended as regions.

    ``planes`` is sorted by axis. Memoized per topology and plane positions
    (not walls); asking again with the returned topology gives the same layout
    with ``topology=None``.

    Raises:
        ValueError: A node lies on the far side of a plane, a plane meets no
            face of the mesh, or a region is already named like the one to add
            and is not wholly on its plane.
    """
    # the faces do not depend on the wall
    key = tuple((p.axis, p.position) for p in planes)
    memo = _LAYOUTS.setdefault(topology, {})
    found = memo.get(key)
    if found is None:
        found = memo[key] = _layout(topology, planes)
        if found.topology is not None:
            _LAYOUTS.setdefault(found.topology, {})[key] = _Layout(None, found.planes)
    return found


def augmented(topology: _Topology, planes: tuple[SymmetryPlane, ...]) -> _Topology:
    """``topology`` with the unnamed faces on every plane as regions (`layout`)."""
    if not planes:
        return topology
    new = layout(topology, planes).topology
    return topology if new is None else new


def _plane_nodes(
    topology: _Topology, edges: np.ndarray, plane: SymmetryPlane, mesh: Mesh
) -> tuple[np.ndarray, float, float]:
    """The signed distances to the plane, ``tol`` and the kept side.

    ``tol`` is `REL_TOL` times the shortest edge of the elements with a node
    on the plane. A node is on the plane when it is within `REL_TOL` times the
    shortest edge of its own elements; a plane that holds none uses the
    mesh's shortest edge.
    """
    nodes = topology.imported_nodes
    d = nodes[:, "xyz".index(plane.axis)] - plane.position
    own = np.full(len(nodes), np.inf)
    corners = topology.volume_elements
    np.minimum.at(own, corners.ravel(), np.repeat(edges, corners.shape[1]))
    touching = (np.abs(d) <= REL_TOL * own)[corners].any(axis=1)
    tol = REL_TOL * float(edges[touching].min() if touching.any() else edges.min())
    if d.min() >= -tol:
        sigma = 1.0
    elif d.max() <= tol:
        sigma = -1.0
    else:
        # the side holding the larger part is the kept one
        sigma = 1.0 if d.max() >= -d.min() else -1.0
        _refuse_both_sides(topology, plane, mesh, (d, tol, sigma))
    return d, tol, sigma


def _element_nodes(topology: _Topology) -> np.ndarray:
    """The nodes of each volume element, mid-edge nodes of a curved mesh included."""
    corners = topology.volume_elements
    mid = topology.volume_midnodes
    return corners if mid is None else np.concatenate([corners, mid], axis=1)


def _refuse_both_sides(topology, plane, mesh, side) -> None:
    d, tol, sigma = side
    far = sigma * d < -tol
    reaching = far[_element_nodes(topology)].any(axis=1)
    names = {r.tag: r.name for r in topology.regions if r.dim == topology.dim}
    tags = sorted(set(topology.volume_tags[reaching].tolist()))
    listed = ", ".join(repr(names[t]) for t in tags) or "none (unused nodes only)"
    axis = plane.axis
    lo, hi = (_length(float(v) + plane.position, mesh) for v in (d.min(), d.max()))
    raise ValueError(
        f"The mesh lies on both sides of {describe(plane, mesh)} (nodes from "
        f"{axis} = {lo} to {hi}); volumes reaching the far side: {listed}. Mesh "
        "one side only (cut the CAD at the plane), or set position=."
    )


def _rows_in(rows: np.ndarray, among: np.ndarray) -> np.ndarray:
    """Whether each row of ``rows`` is a row of ``among`` (vertices sorted)."""
    if len(among) == 0 or len(rows) == 0:
        return np.zeros(len(rows), dtype=bool)
    both = np.concatenate([among, rows])
    _, inverse = np.unique(both, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    present = np.zeros(inverse.max() + 1, dtype=bool)
    present[inverse[: len(among)]] = True
    return present[inverse[len(among) :]]


def _layout(topology: _Topology, planes: tuple[SymmetryPlane, ...]) -> _Layout:
    mesh = Mesh(topology.imported_nodes, topology)
    edges = _shortest_edges(mesh)
    # every plane is checked on the mesh as read, before any face is added
    sides = [_plane_nodes(topology, edges, p, mesh) for p in planes]
    current, found = topology, []
    for plane, side in zip(planes, sides, strict=True):
        current, info = _add_region(current, plane, side, mesh)
        found.append(info)
    return _Layout(None if current is topology else current, tuple(found))


def _add_region(topology, plane, side, mesh):
    """One plane: its faces, and ``topology`` with the unnamed ones as a region."""
    d, tol, sigma = side
    on = np.abs(d) <= tol
    dim = topology.dim
    local = _TET_FACES if dim == 3 else _TRI_EDGES
    volumes = topology.volume_elements
    # a face is on the plane when its corners, and a curved face's mid nodes, are
    ok = on[volumes[:, local]].all(axis=2)
    if topology.volume_midnodes is not None:
        mid = topology.volume_midnodes[:, _FACE_MID]
        ok &= on[mid].all(axis=2)
    tet, k = np.nonzero(ok)
    faces = volumes[tet[:, None], local[k]]
    keys = np.sort(faces, axis=1)
    if len(keys):
        unique, first, counts = np.unique(
            keys, axis=0, return_index=True, return_counts=True
        )
    else:
        unique, first, counts = keys, np.zeros(0, int), np.zeros(0, int)
    if not len(unique):
        near = float(np.abs(d).min())
        raise ValueError(
            f"{describe(plane, mesh)} does not meet the mesh: no boundary face "
            f"lies on it (nearest node at {_length(near, mesh)}). Put the plane "
            "on a face of the mesh (position=)."
        )
    if (counts > 1).any():  # pragma: no cover - the side check leaves none
        raise ValueError(
            f"{describe(plane, mesh)} lies inside the mesh: a face on it has an "
            "element on each side. Mesh one side only (cut the CAD at the plane)."
        )
    tet, k = tet[first], k[first]
    faces = faces[first]
    surfaces = topology.surface_elements
    surface_on = on[surfaces].all(axis=1)
    if dim == 3 and topology.surface_midnodes is not None:
        surface_on &= on[topology.surface_midnodes].all(axis=1)
    unnamed = ~_rows_in(unique, np.sort(surfaces[surface_on], axis=1))
    name = region_name(plane)
    taken = [r for r in topology.regions if r.name == name]
    tags = topology.surface_tags
    if taken:
        (region,) = taken
        mine = tags == region.tag
        wholly = region.dim == dim - 1 and mine.any() and bool(surface_on[mine].all())
        if not wholly or unnamed.any():
            raise ValueError(
                f"The mesh already has a region named {name!r}, the name gfem gives "
                f"the faces on {describe(plane, mesh)}, and it is not the plane's "
                "faces alone. Rename the gmsh group."
            )
    new = topology
    if unnamed.any():
        new = _append(topology, name, faces[unnamed], tet[unnamed], k[unnamed])
    tags = new.surface_tags
    names = {r.tag: r.name for r in new.regions if r.dim == dim - 1}
    on_plane = on[new.surface_elements].all(axis=1)
    if new.surface_midnodes is not None:
        on_plane &= on[new.surface_midnodes].all(axis=1)
    named = tuple(
        (names[int(t)], int(on_plane[tags == t].sum()), int((tags == t).sum()))
        for t in sorted(names)
        if on_plane[tags == t].any()
    )
    return new, _PlaneFaces(int(sigma), float(tol), readonly(tet), named)


def _append(topology, name, faces, tet, k) -> _Topology:
    """``topology`` with surface region ``name`` made of ``faces`` at the end.

    The faces are sorted by their vertex sets, which `np.unique` returned, so the
    digest depends on the mesh alone. The tag is the largest surface tag plus one.
    """
    dim = topology.dim
    tag = max((r.tag for r in topology.regions if r.dim == dim - 1), default=0) + 1
    points, volumes = topology.imported_nodes, topology.volume_elements
    path = topology.source or Path("the mesh")
    if dim == 3:
        neighbours = _triangle_neighbours(points, volumes, faces, path)
    else:
        neighbours = _segment_neighbours(points, volumes, faces, path)
    mids = topology.surface_midnodes
    if mids is not None:
        added = topology.volume_midnodes[tet[:, None], _FACE_MID[k]]
        mids = readonly(np.concatenate([mids, added]))
    ids = np.full(len(faces), tag, dtype=np.int64)
    return dataclasses.replace(
        topology,
        regions=(*topology.regions, Region(name, tag, dim - 1)),
        surface_elements=readonly(np.concatenate([topology.surface_elements, faces])),
        surface_tags=readonly(np.concatenate([topology.surface_tags, ids])),
        surface_entities=readonly(np.concatenate([topology.surface_entities, ids])),
        surface_neighbours=readonly(
            np.concatenate([topology.surface_neighbours, neighbours])
        ),
        surface_midnodes=mids,
    )


# --- the walls the planes give -------------------------------------------------


def derive_walls(
    mesh: Mesh,
    planes: tuple[SymmetryPlane, ...],
    boundaries: tuple,
    ports: tuple,
) -> tuple[PEC | PMC, ...]:
    """The wall items to append after the user's: one per plane surface without one.

    ``mesh`` is the augmented mesh. Only electromagnetic items count. A split
    plane gets no wall (each sector gives it one), but its surfaces are
    checked as a PEC and a PMC plane both would.

    Raises:
        ValueError: A surface on a plane carries another electromagnetic item,
            a sheet on a PEC plane, or part of it lies on a PEC plane with no
            item; a surface on a split plane carries an electromagnetic item,
            or has part of it on the plane with no item.
        NotImplementedError: A sheet lies in a PMC or a split plane.
    """
    if not planes:
        return ()
    found = layout(mesh._topology, planes)  # noqa: SLF001
    items = [i for i in (*boundaries, *ports) if physics_of(i) == "em"]
    derived: list[PEC | PMC] = []
    for plane, info in zip(planes, found.planes, strict=True):
        split = is_split(plane)
        wall = None if split else (PEC if is_pec(plane) else PMC)
        for surface, on, total in info.named:
            here = [i for i in items if surface in surfaces_of(i)]
            _check_plane_items(mesh, plane, wall, surface, here)
            if wall is not None and any(isinstance(i, wall) for i in here):
                continue
            if on == total and wall is not None:
                derived.append(wall(surface))
            elif on != total and wall in (PEC, None):
                # a sector with a PEC wall would leave the faces on the plane
                # open: the split refuses what its PEC sector would
                raise ValueError(
                    f"Surface {surface!r} lies partly on {describe(plane, mesh)} "
                    f"({on} of its {total} faces) and has no boundary condition, "
                    "so the faces on the plane would not be PEC. Split the group "
                    "in gmsh, so that the faces on the plane have a name of "
                    "their own."
                )
    return tuple(derived)


def _check_plane_items(mesh, plane, wall, surface, here) -> None:
    where = f"{describe(plane, mesh)}"
    for item in here:
        if isinstance(item, (Conductor, Impedance)):
            if wall is not PEC:
                raise NotImplementedError(
                    f"{type(item).__name__} on {surface!r} lies in {where}: a "
                    f"sheet in a {'split' if wall is None else 'PMC'} symmetry "
                    "plane is not supported in this gfem version. Mesh the whole "
                    "device and solve without planes "
                    "(model.replace(symmetry_planes=()))."
                )
            raise ValueError(  # noqa: TRY004
                f"{type(item).__name__} on {surface!r} lies in {where}, which is "
                "a PEC wall that shorts the sheet. Move the sheet off the plane, "
                "or declare a PMC plane."
            )
    if wall is None and here:
        raise ValueError(
            f"{here[0]!r} sits on surface {surface!r}, which lies on {where}: "
            "the plane is a PEC wall in one sector and a PMC wall in the "
            "other, so no boundary condition of the surface holds in both. "
            "Take the surface off the plane, or name another one."
        )
    for item in here:
        if not isinstance(item, wall):
            raise ValueError(  # noqa: TRY004
                f"{item!r} sits on surface {surface!r}, which lies on {where}: "
                f"the plane is the wall {plane.wall} there. Take the surface "
                "off the plane, or name another one."
            )


def plane_surfaces(model: Model) -> dict[str, str]:
    """The surfaces lying wholly on a plane, each with its plane as messages name it."""
    out: dict[str, str] = {}
    if not model.symmetry_planes:
        return out
    found = layout(model.mesh._topology, model.symmetry_planes)  # noqa: SLF001
    for plane, info in zip(model.symmetry_planes, found.planes, strict=True):
        for surface, on, total in info.named:
            if on == total:
                out.setdefault(surface, describe(plane, model.mesh))
    return out


def split_surfaces(model: Model) -> set[str]:
    """The surfaces lying wholly on a split plane of ``model``."""
    out: set[str] = set()
    if not any(is_split(p) for p in model.symmetry_planes):
        return out
    found = layout(model.mesh._topology, model.symmetry_planes)  # noqa: SLF001
    for plane, info in zip(model.symmetry_planes, found.planes, strict=True):
        if is_split(plane):
            out.update(s for s, on, total in info.named if on == total)
    return out


def check_model(model: Model) -> None:
    """The model checks of the planes that need the solve domain.

    Raises:
        ValueError: A plane meets only volumes excluded from electromagnetic
            solves, a perfectly matched layer lies beyond a plane, a
            background stack or a linear material tensor is not its own
            mirror image, or a lumped port element a plane cuts has a
            direction its image cancels or is tilted from the plane.
        NotImplementedError: A periodic pair or a Floquet port, or a wave port
            that a plane does not cut.
    """
    if not model.symmetry_planes:
        return
    _refuse_periodic(model)
    found = layout(model.mesh._topology, model.symmetry_planes)  # noqa: SLF001
    active = model._domain.active  # noqa: SLF001
    for plane, info in zip(model.symmetry_planes, found.planes, strict=True):
        if not active[info.tets].any():
            raise ValueError(
                f"{describe(plane, model.mesh)} meets only excluded volumes: "
                "every face of the mesh on it belongs to a volume removed from "
                "electromagnetic solves. Put the plane through the solved "
                "device."
            )
        _check_pml(model, plane, info)
        _check_stack(model, plane, info)
        _check_tensors(model, plane)
        if not is_split(plane):  # a split plane's ports are sector rules
            _check_ports(model, plane, info)
    check_image_names(model)


def _refuse_periodic(model: Model) -> None:
    for item in (*model.boundaries, *model.ports):
        if isinstance(item, (Periodic, FloquetPort)):
            plane = describe(model.symmetry_planes[0], model.mesh)
            raise NotImplementedError(
                f"{item!r} cannot be combined with {plane}: a symmetry plane "
                "in a periodic cell or a Floquet port is not supported in this "
                "gfem version. Mesh the whole cell and solve without planes "
                "(model.replace(symmetry_planes=()))."
            )


def _check_pml(model: Model, plane: SymmetryPlane, info: _PlaneFaces) -> None:
    layers = model._layers  # noqa: SLF001
    if layers is None:
        return
    axis = _AXES.index(plane.axis)
    for side in layers.sides:
        if side.axis == axis and side.sign == -info.sigma:
            regions = ", ".join(repr(r) for r in side.regions)
            raise ValueError(
                f"The perfectly matched layer {regions} (side {side.label}) lies "
                f"beyond {describe(plane, model.mesh)}, where the device's mirror "
                "image would put the plane's far side. A symmetry plane cuts "
                "the device's layers only across their length: remove the "
                "layer on that side from the mesh, or mesh the whole device."
            )


def _check_stack(model: Model, plane: SymmetryPlane, info: _PlaneFaces) -> None:
    stack = model.background
    if plane.axis != "z" or stack is None:
        return
    where = describe(plane, model.mesh)
    if stack.ground is not None:
        raise ValueError(
            f"The background stack has a PEC ground plane, which the mirror "
            f"image through {where} would put above the stack. Remove the "
            "ground, or solve without that plane."
        )
    count = len(stack.layers)
    if count == 1:
        return
    try:
        planes = host_values(stack.interfaces, "staged").reshape(-1)
    except TypeError:
        # staged by jit or vmap: no value to read, as for the periodic pairs
        return
    layers = stack.layers
    for k in range(count // 2):
        if layers[k] != layers[count - 1 - k]:
            raise ValueError(
                f"Background layer {k} and layer {count - 1 - k} (counted from the "
                f"bottom) differ, but {where} maps one onto the other: the stack "
                "must be its own mirror image. Make the two layers the same "
                "Material, or solve without that plane."
            )
    mirror = 2.0 * plane.position - planes[::-1]
    off = np.abs(mirror - planes)
    if (off > info.tol).any():
        i = int(np.argmax(off > info.tol))
        raise ValueError(
            f"Background layer {i} and layer {i + 1} meet at z = "
            f"{_length(float(planes[i]), model.mesh)}, whose mirror image through "
            f"{where} is z = {_length(float(mirror[len(planes) - 1 - i]), model.mesh)}"
            ", not an interface of the stack: the stack must be its own mirror "
            "image. Move the interfaces, or solve without that plane."
        )


_COMPONENTS = ("xy", "xz", "yz")


def _check_tensors(model: Model, plane: SymmetryPlane) -> None:
    """Every linear tensor of an electromagnetic region has no $T_{nt}$ term."""
    n = _AXES.index(plane.axis)
    excluded = model._fully_excluded("em")  # noqa: SLF001
    for region, material in model.materials.items():
        if region in excluded:
            continue
        if isinstance(material, MaterialField):
            found = _field_coupling(material, n)
        else:
            found = _material_coupling(material, n)
        if found is not None:
            name, (i, j) = found
            raise ValueError(
                f"The {name} of region {region!r} couples the {_AXES[i]} and "
                f"{_AXES[j]} axes, but {describe(plane, model.mesh)} is normal "
                f"to {plane.axis}: the material is not its own mirror image "
                f"(a {_AXES[i]}{_AXES[j]} component maps to its opposite). "
                "Rotate its principal axes so that each lies along the plane's "
                "normal or in the plane, or solve without that plane."
            )


def _material_coupling(material: Material, n: int):
    """The first tensor of ``material`` with a $T_{nt}$ term: ``(name, (n, t))``."""
    if material.axes is None:
        return None
    # a permeability law is a scalar, isotropic: it never couples
    mu_r = 1.0 if isinstance(material.mu_r, PermeabilityLaw) else material.mu_r
    tensors = {
        "permeability": principal_tensor(mu_r, material.axes),
        "conductivity": principal_tensor(material.conductivity, material.axes),
    }
    if _is_law_tuple(material.eps_r):
        tensors = {
            "permittivity": principal_tensor(
                _entry_placeholders(material.eps_r), material.axes
            ),
            **tensors,
        }
    elif not isinstance(material.eps_r, PermittivityLaw):
        tensors = {"permittivity": lossy_permittivity(material), **tensors}
    for name, tensor in tensors.items():
        bound = _TENSOR_TOL * np.linalg.norm(tensor)
        for t in range(3):
            if t != n and abs(tensor[n, t]) > bound:
                return name, tuple(sorted((n, t)))
    return None


def _entry_placeholders(entries: tuple) -> tuple[float, float, float]:
    """One stand-in number per principal entry of a tensor of laws.

    The mirror check only asks which principal values are equal. Numbers that
    compare equal get the same value, any other pair a distinct one. A law
    entry is always distinct, even beside an equal law: each law axis then has
    to lie along the plane's normal or in the plane, so every axis projector
    is its own mirror image and a per-axis law gradient on the half model is
    the full model's.
    """
    distinct: list[Any] = []
    out = []
    for entry in entries:
        for k, seen in enumerate(distinct):
            if isinstance(entry, PermittivityLaw) or isinstance(seen, PermittivityLaw):
                continue
            try:
                same = bool(entry == seen)
            except Exception:  # noqa: BLE001 (an array-valued or traced ==)
                same = False
            if same:
                out.append(float(k + 2))
                break
        else:
            distinct.append(entry)
            out.append(float(len(distinct) + 1))
    return out[0], out[1], out[2]


def _field_coupling(field: MaterialField, n: int):
    """A principal axis of ``field`` that couples $n$ to a tangential direction.

    The values are arbitrary per element, so only the axes decide: an axis
    must be along the normal or in the plane. A property whose principal
    values are concrete and equal everywhere is a multiple of the identity.
    """
    if field.axes is None:
        return None
    named = (
        ("eps_r", "permittivity"),
        ("mu_r", "permeability"),
        ("tan_delta", "loss tangent"),
        ("conductivity", "conductivity"),
    )
    held = []
    for attribute, name in named:
        value = getattr(field, attribute)
        if value is None:
            continue
        if not is_traced(value):
            values = np.asarray(value)
            if np.all(values == values[..., :1]):
                continue
        held.append(name)
    if not held:
        return None
    axes = np.asarray(field.axes, float)
    for a in axes:
        for t in range(3):
            # unit axes: the coupling a_n a_t is a fraction of the value
            if t != n and abs(a[n] * a[t]) > _TENSOR_TOL:
                return held[0], tuple(sorted((n, t)))
    return None


def check_moved(model: Model) -> None:
    """The plane checks on the concrete nodes of a moved mesh.

    A node on a plane of the imported mesh must stay within the plane's ``tol``
    of it, and no node may cross it: the half model stands for the device only
    while the moved mesh lies on its side with its faces on the plane.

    Raises:
        ValueError: A node of a plane's surface moved off the plane, or a node
            lies on the far side of a plane.
    """
    mesh = model.mesh
    if not model.symmetry_planes or is_traced(mesh.nodes):
        return
    nodes = np.asarray(mesh.nodes)
    imported = np.asarray(mesh.imported_nodes)
    if np.array_equal(nodes, imported):
        return
    topology = mesh._topology  # noqa: SLF001
    found = layout(topology, model.symmetry_planes)
    for plane, info in zip(model.symmetry_planes, found.planes, strict=True):
        k = _AXES.index(plane.axis)
        was = np.abs(imported[:, k] - plane.position) <= info.tol
        d = nodes[:, k] - plane.position
        off = was & (np.abs(d) > info.tol)
        if off.any():
            worst = float(np.abs(d[off]).max())
            raise ValueError(
                f"The moved mesh moves {int(off.sum())} nodes of the faces on "
                f"{describe(plane, mesh)} off it (surfaces "
                f"{_surfaces_of_nodes(topology, was, off)}; worst "
                f"{_length(worst, mesh)} from the plane, tolerance "
                f"{_length(info.tol, mesh)}). Nodes on a plane must stay in it: "
                "build the shape with gfem.shape.boundary_morph, which slides "
                "them, or move the mesh in the plane."
            )
        far = info.sigma * d < -info.tol
        if far.any():
            raise ValueError(
                f"The moved mesh puts {int(far.sum())} nodes on the far side of "
                f"{describe(plane, mesh)} (worst "
                f"{_length(float(-(info.sigma * d).min()), mesh)} beyond it). The "
                "mesh must stay on one side: limit the move."
            )


def _surfaces_of_nodes(topology, on: np.ndarray, moved: np.ndarray) -> str:
    """The surface regions with a face on the plane that hold a moved node."""
    faces = topology.surface_elements
    here = on[faces].all(axis=1) & moved[faces].any(axis=1)
    names = {r.tag: r.name for r in topology.regions if r.dim == topology.dim - 1}
    tags = sorted(set(topology.surface_tags[here].tolist()))
    return ", ".join(repr(names[t]) for t in tags) or "none"


# --- sources and ports ---------------------------------------------------------------

#: A cancelled component is at most this share of the vector's norm: unit-size
#: products round off at 1e-16, so a rounded angle passes while a real
#: component (1e-8 of the norm and up) is caught.
COMPONENT_TOL = 1e-9


def _unit(plane: SymmetryPlane, dim: int = 3) -> np.ndarray:
    n = np.zeros(dim)
    n[_AXES.index(plane.axis)] = 1.0
    return n


def _infos(model: Model) -> tuple[tuple[SymmetryPlane, _PlaneFaces], ...]:
    found = layout(model.mesh._topology, model.symmetry_planes)  # noqa: SLF001
    return tuple(zip(model.symmetry_planes, found.planes, strict=True))


def split_infos(model: Model) -> tuple[tuple[SymmetryPlane, _PlaneFaces], ...]:
    """The split planes of ``model`` with what the mesh holds on each."""
    return tuple((p, i) for p, i in _infos(model) if is_split(p))


def hull_faces_on_planes(model: Model, faces: np.ndarray) -> np.ndarray:
    """Whether each face (rows of node numbers) lies on a symmetry plane.

    A face is on a plane when all its nodes, in the imported mesh, are within
    the plane's ``tol``.
    """
    on = np.zeros(len(faces), dtype=bool)
    if not model.symmetry_planes or not len(faces):
        return on
    nodes = np.asarray(model.mesh._topology.imported_nodes)  # noqa: SLF001
    for plane, info in _infos(model):
        d = nodes[:, _AXES.index(plane.axis)] - plane.position
        on |= (np.abs(d) <= info.tol)[faces].all(axis=1)
    return on


def plane_share(model: Model, points: Any) -> np.ndarray:
    """The share of a source point that lies in the meshed part, ``2**-k``.

    A point within a plane's ``tol`` of ``k`` of the planes carries ``2**-k`` of
    its weight, as the half model's weak form is half of the full one for
    symmetric test functions and a point on the boundary counts once. A point
    off every plane has share 1 (its images are implicit in the reduced space).

    Args:
        model: The model with the planes.
        points: ``(n, 3)`` positions, in m.

    Returns:
        ``(n,)`` shares, all 1 without planes.
    """
    points = np.asarray(points, float).reshape(-1, 3)
    on = np.zeros(len(points), dtype=int)
    for plane, info in _infos(model):
        k = _AXES.index(plane.axis)
        on += np.abs(points[:, k] - plane.position) <= info.tol
    return 0.5**on


def planes_off(model: Model, point: Any) -> tuple[SymmetryPlane, ...]:
    """The model's planes that ``point`` (m) is farther from than their ``tol``."""
    point = np.asarray(point, float).reshape(3)
    return tuple(
        plane
        for plane, info in _infos(model)
        if abs(point[_AXES.index(plane.axis)] - plane.position) > info.tol
    )


def check_source(source: Any, model: Model) -> None:
    r"""The checks of a problem's source against the planes (before assembly).

    A point dipole on a plane must be fixed by the reflection: an electric
    moment :math:`p = sRp`, a magnetic one :math:`m = -sRm`, with :math:`s` the
    wall's parity (:math:`-1` PEC, :math:`+1` PMC). A dipole off the planes is
    imaged and needs nothing.

    Raises:
        ValueError: A dipole on a plane has a moment its image cancels.
        NotImplementedError: A `PolarizationSource`.
    """
    from gfem._sources import DIPOLES, POLARIZATION

    if isinstance(source, POLARIZATION):
        raise NotImplementedError(
            f"PolarizationSource {source.name!r} on a model with symmetry planes: "
            "the parity of the polarization depends on the second-order tensor "
            "and the pump parities and cannot be checked from its values. Solve "
            "it on the full model (model.replace(symmetry_planes=()))."
        )
    if not isinstance(source, DIPOLES):
        return
    magnetic = type(source).__name__ == "MagneticDipole"
    position = np.asarray(source.position, float)
    moment = np.asarray(source.moment, complex)
    for plane, info in _infos(model):
        k = _AXES.index(plane.axis)
        # a split plane projects the moment instead (`gfem._split`)
        if is_split(plane) or abs(position[k] - plane.position) > info.tol:
            continue
        # the electric moment keeps its normal part on a PEC wall and its
        # tangential part on a PMC wall; the magnetic moment the opposite
        keeps_normal = is_pec(plane) != magnetic
        lost = moment.copy()
        if keeps_normal:
            lost[k] = 0.0
        else:
            lost = np.zeros(3, complex)
            lost[k] = moment[k]
        if np.linalg.norm(lost) <= COMPONENT_TOL * np.linalg.norm(moment):
            continue
        part = "tangential" if keeps_normal else "normal"
        unit = "A m^2" if magnetic else "C m"
        kind = "a magnetic" if magnetic else "an electric"
        remedy = "along the normal" if keeps_normal else "in the plane"
        raise ValueError(
            f"{type(source).__name__} {source.name!r} lies on "
            f"{describe(plane, model.mesh)} but has a {part} moment "
            f"{tuple(moment.tolist())!r} {unit}: its image cancels the {part} "
            f"part of {kind} moment on a {plane.wall} wall. Turn the moment "
            f'{remedy}, choose the other wall or wall="both" (the sector split '
            "takes any moment), or move the dipole off the plane."
        )


def check_current(source: Any, model: Model) -> None:
    """The checks of a line or surface current against the planes.

    Run where the solve reads the current's values. A current lying in a plane
    (every endpoint, or the whole patch, within ``tol`` of it) is shorted by a
    PEC plane; a line in a PMC plane is a symmetric source, a sheet in one is
    not supported yet. Staged values are not read.

    Raises:
        ValueError: A current lies in a PEC plane.
        NotImplementedError: A surface current lies in a PMC plane.
    """
    from gfem._sources import LineCurrent

    if not model.symmetry_planes:
        return
    try:
        corner, flat = current_geometry(source)
    except TypeError:
        return

    name = f"{type(source).__name__} {source.name!r}"
    for plane, info in _infos(model):
        # a split plane projects the current instead (`gfem._split`)
        if is_split(plane) or not current_in_plane(corner, flat, plane, info):
            continue
        where = describe(plane, model.mesh)
        if is_pec(plane):
            raise ValueError(
                f"{name} lies in {where}: a current along a PEC plane is "
                "shorted by its image. Move it off the plane, or declare a PMC "
                'plane or wall="both".'
            )
        if not isinstance(source, LineCurrent):
            raise NotImplementedError(
                f"{name} lies in {where}: a surface current in a PMC symmetry "
                "plane is not supported in this gfem version. Move it off the "
                "plane, or solve the full model "
                "(model.replace(symmetry_planes=()))."
            )


def current_geometry(source: Any) -> tuple[np.ndarray, np.ndarray | None]:
    """A line or surface current's points on the host and a patch's unit normal.

    Returns:
        ``(points, normal)``: a line's two endpoints, ``(2, 3)``, with
        ``normal=None``; a patch's corner, ``(1, 3)``, and its unit normal.

    Raises:
        TypeError: A position is traced, so its values are not on the host.
    """
    from gfem._sources import LineCurrent

    msg = "A symmetry plane check reads the current's values, which are staged"
    if isinstance(source, LineCurrent):
        ends = np.stack([host_values(v, msg) for v in (source.start, source.end)])
        return ends, None
    corner = host_values(source.corner, msg)[None]
    a, b = (np.asarray(v, float) for v in source.sides)
    cross = np.cross(a, b)
    return corner, cross / float(np.linalg.norm(cross))


def current_in_plane(
    corner: np.ndarray, flat: np.ndarray | None, plane: SymmetryPlane, info: _PlaneFaces
) -> bool:
    """Whether a current (`current_geometry`) lies in ``plane``.

    A line lies in it when both endpoints are within ``tol``; a patch when its
    corner is and its normal is along the plane's to `REL_TOL`.
    """
    if not _within(corner, plane, info):
        return False
    if flat is None:
        return True
    n = _unit(plane)
    # the patch's normal is along the plane's normal to REL_TOL
    return float(np.linalg.norm(flat - (flat @ n) * n)) <= REL_TOL


def _within(points: np.ndarray, plane: SymmetryPlane, info: _PlaneFaces) -> bool:
    k = _AXES.index(plane.axis)
    return bool((np.abs(points[:, k] - plane.position) <= info.tol).all())


def _face_normals(nodes: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit normals of triangles, or of segments in a 2D mesh (rotated tangent)."""
    p = nodes[faces]
    if faces.shape[1] == 3:
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    else:
        t = p[:, 1] - p[:, 0]
        n = np.stack([-t[:, 1], t[:, 0]], axis=1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def _cuts(model: Model, surface: str, plane: SymmetryPlane, info: _PlaneFaces):
    """The faces of ``surface`` the plane cuts: ``(cut, tilt)`` per face.

    A face is cut when exactly one vertex fewer than the face has lies on the
    plane (an edge of a triangle, an end of a segment); ``tilt`` is its unit
    normal's component along the plane's normal.
    """
    topology = model.mesh._topology  # noqa: SLF001
    nodes = np.asarray(topology.imported_nodes)
    faces = np.asarray(topology.surface_elements)[model.mesh.elements(surface)]
    faces = faces[:, : topology.dim]
    d = nodes[:, _AXES.index(plane.axis)] - plane.position
    on = (np.abs(d) <= info.tol)[faces]
    cut = on.sum(axis=1) == topology.dim - 1
    tilt = _face_normals(nodes[:, : topology.dim], faces)[:, _AXES.index(plane.axis)]
    return cut, np.abs(tilt)


def _lies_in(model: Model, surface: str, plane: SymmetryPlane, info: _PlaneFaces):
    """Whether every node of ``surface`` lies on ``plane``."""
    topology = model.mesh._topology  # noqa: SLF001
    nodes = np.asarray(topology.imported_nodes)
    faces = np.asarray(topology.surface_elements)[model.mesh.elements(surface)]
    used = np.unique(faces[:, : topology.dim])
    return _within(nodes[used], plane, info)


def _check_ports(model: Model, plane: SymmetryPlane, info: _PlaneFaces) -> None:
    for port in model.ports:
        if isinstance(port, WavePort):
            cut, tilt = _cuts(model, port.surface, plane, info)
            if not (cut & (tilt <= REL_TOL)).any():
                raise NotImplementedError(
                    f"WavePort {port.name!r} does not meet "
                    f"{describe(plane, model.mesh)}: in the full device its "
                    "image would be a second port, and the even and odd parts "
                    "of S are not supported yet. Declare only planes that cut "
                    "every wave port (mesh the device across the plane), declare "
                    'the plane with wall="both", or solve the full model '
                    "(model.replace(symmetry_planes=()))."
                )
        elif isinstance(port, LumpedPort):
            _check_lumped(model, port, plane, info)


def _pieces(model: Model, surface: str) -> np.ndarray:
    """The connected piece (by shared node) each face of ``surface`` belongs to."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    topology = model.mesh._topology  # noqa: SLF001
    faces = np.asarray(topology.surface_elements)[model.mesh.elements(surface)]
    faces = faces[:, : topology.dim]
    _, local = np.unique(faces, return_inverse=True)
    local = local.reshape(faces.shape)
    count = int(local.max()) + 1
    # every node of a face is linked to the face's first node
    rows = np.repeat(local[:, :1], faces.shape[1], axis=1).ravel()
    graph = coo_matrix((np.ones(rows.size), (rows, local.ravel())), (count, count))
    _, label = connected_components(graph, directed=False)
    return label[local[:, 0]]


def _check_cut_wave_port(
    model: Model, port: WavePort, plane: SymmetryPlane, info: _PlaneFaces
) -> None:
    """Refuse a wave port a split plane cuts in part, lies in or meets obliquely.

    A port the plane does not touch is fine: its image is a separate port.
    """
    where = describe(plane, model.mesh)
    cut, tilt = _cuts(model, port.surface, plane, info)
    meets = cut & (tilt <= REL_TOL)
    if not meets.any():
        if _lies_in(model, port.surface, plane, info):
            raise ValueError(
                f"WavePort {port.name!r} lies in {where}: a port is a face of "
                "the device, and a split plane runs through its interior. Move "
                "the plane off the port, or the port off the plane."
            )
        if cut.any():
            raise ValueError(
                f"WavePort {port.name!r} meets {where} along an edge but is "
                f"tilted from it: its normal makes {float(tilt[cut].max()):.3g} "
                "with the plane's tangent, so the image of the face would bend. "
                "Make the port face perpendicular to the plane, or mesh the "
                "whole device."
            )
        return
    piece = _pieces(model, port.surface)
    if not np.isin(piece, piece[meets]).all():
        raise ValueError(
            f"WavePort {port.name!r}: its surface {port.surface!r} is cut by "
            f"{where} in some pieces only. The even and odd modes of a port "
            "are those of the whole surface: give each piece its own port, or "
            "mesh the device across the plane."
        )


def port_cuts(model: Model, port: WavePort | LumpedPort) -> tuple[bool, ...]:
    """Whether each split plane of ``model`` cuts ``port``, in the planes' order.

    A wave port is cut by a plane that meets its face along an edge (`_cuts`);
    a lumped port by one that cuts every element of it. A port a split plane
    does not cut is imaged by it: its full-device copy is a separate port
    (`port_images`). A port some of whose elements are cut and others not is
    taken as uncut here and refused by `check_split_ports`.
    """
    out = []
    for plane, info in split_infos(model):
        if isinstance(port, LumpedPort):
            cuts = [
                _cuts(model, surface, plane, info)[0].any()
                for surface, _ in port.elements
            ]
            out.append(bool(all(cuts)))
        else:
            cut, tilt = _cuts(model, port.surface, plane, info)
            out.append(bool((cut & (tilt <= REL_TOL)).any()))
    return tuple(out)


def port_images(
    model: Model, port: WavePort | LumpedPort
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """The images of ``port`` through the split planes that do not cut it.

    Returns ``(name, planes)`` per image: the name ``f"{port.name}~{axes}"``
    with the axes of the reflections in the order x, y, z, and the indices of
    those planes among the model's split planes. The images come in the order
    x, y, z, xy, xz, yz, xyz. A port every split plane cuts has none.
    """
    planes = split_infos(model)
    free = [i for i, cut in enumerate(port_cuts(model, port)) if not cut]
    return tuple(
        (f"{port.name}~{''.join(planes[i][0].axis for i in g)}", g)
        for size in range(1, len(free) + 1)
        for g in itertools.combinations(free, size)
    )


def check_image_names(model: Model) -> None:
    """Refuse a port named like the image of another (``out`` and ``out~x``).

    Only a user name with a ``"~"`` can collide, so a model without one is not
    read.

    Raises:
        ValueError: Two ports of the full device (meshed ports and images)
            share a name.
    """
    if not any("~" in p.name for p in model.ports):
        return
    seen = {p.name: f"port {p.name!r}" for p in model.ports}
    for port in model.ports:
        if not isinstance(port, WavePort | LumpedPort):
            continue
        for name, g in port_images(model, port):
            if name in seen:
                axes = ", ".join(
                    describe(split_infos(model)[i][0], model.mesh) for i in g
                )
                raise ValueError(
                    f"{type(port).__name__} {port.name!r} has an image port "
                    f"{name!r} (its reflection through {axes}), and {seen[name]} "
                    "has that name already. Rename the port: a split plane "
                    'names the images of an off-plane port "<name>~<axes>".'
                )
            seen[name] = f"the image of {port.name!r}"


def lumped_character(model: Model, port: LumpedPort) -> tuple[int, ...]:
    r"""The sector that excites a lumped port: its character on the split planes.

    A cut element is compatible with the sector whose parity keeps its voltage:
    PMC (``+1``) where the direction :math:`\mathbf d` lies in the plane, PEC
    (``-1``) where it runs along the plane's normal. In the other sectors the
    port stays a passive sheet.

    A plane that does not cut the port has no parity to keep: the port is
    compatible with both sectors there, and its entry is ``+1``. Which planes
    cut it is `port_cuts`.

    Returns:
        One sign per split plane, in the planes' order.

    Raises:
        ValueError: A plane cuts some elements and not others, an element is
            tilted from the plane or its direction is neither in the plane nor
            along its normal, or the elements disagree on the parity.
    """
    chi = []
    for plane, info in split_infos(model):
        where = describe(plane, model.mesh)
        n = _unit(plane)
        cuts = [_cuts(model, surface, plane, info) for surface, _ in port.elements]
        if not any(c.any() for c, _ in cuts):
            chi.append(1)  # off the plane: an image port, any parity of its own
            continue
        if not all(c.any() for c, _ in cuts):
            raise ValueError(
                f"LumpedPort {port.name!r} has elements that {where} cuts and "
                "others it does not: one port cannot be both a cut port and "
                "an off-plane one with its image. Split the port in two, one "
                "per kind."
            )
        signs = set()
        for (surface, direction), (cut, tilt) in zip(port.elements, cuts, strict=True):
            if (tilt[cut] > REL_TOL).any():
                raise ValueError(
                    f"LumpedPort {port.name!r} element {surface!r} is cut by "
                    f"{where} but tilted from it: its normal makes "
                    f"{float(tilt[cut].max()):.3g} with the plane's tangent, so "
                    "the image of the element would bend. Make the element "
                    "perpendicular to the plane, or mesh the whole device."
                )
            d = np.asarray(direction, float)
            along = float(d @ n) * n
            size = COMPONENT_TOL * np.linalg.norm(d)
            if np.linalg.norm(d - along) <= size:
                signs.add(-1)
            elif np.linalg.norm(along) <= size:
                signs.add(1)
            else:
                raise ValueError(
                    f"LumpedPort {port.name!r} element {surface!r} is cut by "
                    f"{where} with direction {tuple(float(v) for v in d)!r}: it "
                    "is neither in the plane nor along its normal, so no "
                    "parity keeps the port voltage. Use a direction in the "
                    "plane or along its normal."
                )
        if len(signs) > 1:
            raise ValueError(
                f"LumpedPort {port.name!r} has elements across {where} of "
                "different directions (in the plane and along its normal): no "
                "one parity keeps the voltage of all. Split the port in two."
            )
        chi.append(signs.pop())
    return tuple(chi)


def check_split_ports(model: Model) -> None:
    """Refuse the ports a split solve cannot carry yet.

    Raises:
        NotImplementedError: A floquet port, or the image of a
            ``WavePort.kept_modes`` port (a cascade section).
        ValueError: A wave port's surface is cut in part, lies in a split
            plane or is tilted from it, or a lumped port's elements are cut in
            part or have no parity (`lumped_character`); two ports of the full
            device share a name (`check_image_names`).
    """
    for port in model.ports:
        if not isinstance(port, WavePort | LumpedPort):
            raise NotImplementedError(
                f"{type(port).__name__} {port.name!r} on a model with a split "
                "symmetry plane is not supported in this gfem version: only "
                "wave ports and lumped ports are. Declare the plane's wall, "
                "PEC or PMC, to solve one sector, or solve without the plane."
            )
    for port in model.ports:
        if isinstance(port, LumpedPort):
            lumped_character(model, port)
    for plane, info in split_infos(model):
        for port in model.ports:
            if isinstance(port, WavePort):
                _check_cut_wave_port(model, port, plane, info)
    for port in model.ports:
        if isinstance(port, WavePort) and "@" in port.name and port_images(model, port):
            raise NotImplementedError(
                f"WavePort {port.name!r} (kept_modes) is imaged by a split "
                "symmetry plane that does not cut it: the images of the ports "
                "of a mode cascade's section are not supported in this gfem "
                "version. Put the plane across the section, or solve the "
                "full model (model.replace(symmetry_planes=()))."
            )
    check_image_names(model)


def _check_lumped(
    model: Model, port: LumpedPort, plane: SymmetryPlane, info: _PlaneFaces
) -> None:
    where = describe(plane, model.mesh)
    n = _unit(plane)
    for surface, direction in port.elements:
        cut, tilt = _cuts(model, surface, plane, info)
        if not cut.any():
            if is_pec(plane) and not _lies_in(model, surface, plane, info):
                raise ValueError(
                    f"LumpedPort {port.name!r} element {surface!r} is off "
                    f"{where}: its image there has the field's voltage with "
                    "the opposite sign (a PEC plane makes the tangential "
                    "field odd), so the voltage of the port and its image "
                    "cancels. Put the port on the plane, or use a PMC plane."
                )
            continue
        if (tilt[cut] > REL_TOL).any():
            raise ValueError(
                f"LumpedPort {port.name!r} element {surface!r} is cut by "
                f"{where} but tilted from it: its normal makes "
                f"{float(tilt[cut].max()):.3g} with the plane's tangent, so the "
                "image of the element would bend. Make the element "
                "perpendicular to the plane, or mesh the whole device."
            )
        d = np.asarray(direction, float)
        along = float(d @ n)
        lost = d - along * n if is_pec(plane) else along * n
        if np.linalg.norm(lost) > COMPONENT_TOL * np.linalg.norm(d):
            how = "along the plane's normal" if is_pec(plane) else "in the plane"
            raise ValueError(
                f"LumpedPort {port.name!r} element {surface!r} is cut by {where} "
                f"with direction {tuple(float(v) for v in d)!r}: its field is "
                "odd across the plane there, so the port voltage cancels. Use a "
                f"direction {how} (or the other wall)."
            )


def lumped_extent(model: Model, surface: str, direction: Any) -> tuple[int, int, int]:
    """How a lumped port element's meshed part stands for the full device's.

    Returns ``(images, spread, stretch)``: the number of full-device elements
    the meshed element stands for, ``2 ** (n - c)`` with ``n`` the fixed planes
    and ``c`` those cutting it; the factor its width grows by (each plane
    cutting it with the direction in the plane doubles it); the factor its
    length grows by (each plane cutting it with the direction along its normal
    doubles it). The geometry decides, whatever the wall: a wall that cancels
    the port's voltage is refused before.

    A plane that was declared split counts in ``spread`` and ``stretch`` but
    not in ``n`` or ``c``: the element it cuts is the sector's own, and an
    element it does not cut is an image port, a separate port.
    """
    declared = model._split or model.symmetry_planes  # noqa: SLF001
    fixed = sum(1 for p in declared if not is_split(p))
    fixed_cut = a = b = 0
    d = np.asarray(direction, float)
    for was, (plane, info) in zip(declared, _infos(model), strict=True):
        if not _cuts(model, surface, plane, info)[0].any():
            continue
        fixed_cut += not is_split(was)
        if abs(d @ _unit(plane)) > 0.5 * np.linalg.norm(d):
            b += 1
        else:
            a += 1
    return 2 ** (fixed - fixed_cut), 2**a, 2**b


# --- the planes a field carries, and the unfold --------------------------------

#: What a field carries of its model's planes: each plane with the side the mesh
#: keeps, +1 or -1 (the sign of the mesh's distance to the plane).
Sided = tuple[tuple[SymmetryPlane, int], ...]

#: The quantities of electromagnetic fields, with their parity under the
#: reflection of a PMC plane: E and Ez are even there, B and Hz odd.
_PARITY = {"E": 1, "Ez": 1, "B": -1, "Hz": -1}


def sided(model: Model) -> Sided:
    """The planes of ``model`` with the side its mesh keeps (``()`` without planes)."""
    if not model.symmetry_planes:
        return ()
    found = layout(model.mesh._topology, model.symmetry_planes)  # noqa: SLF001
    return tuple(
        (plane, info.sigma)
        for plane, info in zip(model.symmetry_planes, found.planes, strict=True)
    )


def cutting(model: Model, surface: str) -> Sided:
    """The planes of ``model`` that cut ``surface``, each with the side the mesh keeps.

    A plane cuts a port's face when it meets it along an edge (`_cuts`): the
    meshed face is then one part of a full face whose other parts are its
    images. A plane the face lies beside, or one whose normal runs along the
    port's, leaves the face whole: the port is then a copy of its own, and
    for a split plane the images are separate ports.
    """
    if not model.symmetry_planes:
        return ()
    found = layout(model.mesh._topology, model.symmetry_planes)  # noqa: SLF001
    carried = []
    for plane, info in zip(model.symmetry_planes, found.planes, strict=True):
        cut, tilt = _cuts(model, surface, plane, info)
        if (cut & (tilt <= REL_TOL)).any():
            carried.append((plane, info.sigma))
    return tuple(carried)


def check_quantity(carried: Sided, quantity: str) -> None:
    """Refuse planes on a quantity that is not an electromagnetic field.

    Raises:
        ValueError: ``carried`` is not empty and ``quantity`` is none of
            ``"E"``, ``"B"``, ``"Ez"`` and ``"Hz"``.
    """
    if carried and quantity not in _PARITY:
        raise ValueError(
            f"symmetry planes belong to electromagnetic fields (quantities "
            f"{', '.join(map(repr, _PARITY))}); a {quantity!r} field has none."
        )


def fold(
    planes: tuple[SymmetryPlane, ...], sides: tuple[int, ...], points: Any
) -> tuple[Any, Any]:
    """Points reflected onto the meshed side of every plane.

    A point whose distance to a plane has the sign opposite to the kept side is
    reflected through it; a point on the plane, or on the kept side, stays.
    NumPy for concrete ``points``, ``jnp.where`` for traced ones, so a reading
    of the folded points stays differentiable (the Jacobian is the constant
    reflection).

    Args:
        planes: The planes, any order.
        sides: The kept side (+1 or -1) of each plane.
        points: ``(..., dim)`` points, in m.

    Returns:
        The folded points, same shape, and ``(..., len(planes))`` booleans: the
        planes each point was reflected through (the image it lay in).
    """
    traced = is_traced(points)
    xp = jnp if traced else np
    p = points if traced else np.asarray(points, float)
    columns = [p[..., k] for k in range(p.shape[-1])]
    far = []
    for plane, side in zip(planes, sides, strict=True):
        k = _AXES.index(plane.axis)
        beyond = side * (columns[k] - plane.position) < 0
        columns[k] = xp.where(beyond, 2.0 * plane.position - columns[k], columns[k])
        far.append(beyond)
    folded = xp.stack(columns, axis=-1)
    if far:
        return folded, xp.stack(far, axis=-1)
    return folded, xp.zeros((*p.shape[:-1], 0), dtype=bool)


def image_signs(
    planes: tuple[SymmetryPlane, ...],
    image: Any,
    quantity: str,
    *,
    vector: bool,
) -> Any:
    r"""The factors that turn a folded reading into the value in the image.

    The value at :math:`x` in the image of the planes :math:`S` is
    :math:`\prod_{i\in S}(p_q s_i)\,R_S F(R_S x)`, with :math:`s_i = -1` on a
    PEC plane and :math:`+1` on a PMC plane, :math:`p_q = +1` for E and Ez and
    :math:`-1` for B and Hz, and :math:`R_S` reflecting the components of a
    vector along the normals of :math:`S` (a scalar is not reflected).

    Args:
        planes: As for `fold`.
        image: The second result of `fold`.
        quantity: ``"E"``, ``"B"``, ``"Ez"`` or ``"Hz"``.
        vector: Whether the field has three components.

    Returns:
        ``(...,)`` factors for a scalar, ``(..., 3)`` for a vector.
    """
    xp = jnp if is_traced(image) else np
    parity = _PARITY[quantity]
    shape = image.shape[:-1]
    sign = xp.ones((*shape, 3) if vector else shape)
    for i, plane in enumerate(planes):
        base = float(parity * (-1 if is_pec(plane) else 1))
        if vector:
            factor = np.full(3, base)
            factor[_AXES.index(plane.axis)] = -base
            sign = sign * xp.where(image[..., i, None], factor, 1.0)
        else:
            sign = sign * xp.where(image[..., i], base, 1.0)
    return sign


def mean_weights(carried: Sided, quantity: str, *, vector: bool) -> np.ndarray:
    r"""Which components of a mean over the meshed part survive the images.

    The full device's mean of a field over a region and its images is
    :math:`\frac{1}{2^n}\sum_g \sigma_g R_g \bar v` for the meshed mean
    :math:`\bar v`. For one plane the sum is :math:`\bar v_j (1 + f_j)/2`
    with :math:`f_j` the image factor of component :math:`j` (`image_signs`),
    so a component survives (weight 1) when every plane leaves it unchanged
    in its image and cancels (weight 0) when one of them flips its sign.

    Args:
        carried: The planes with their kept sides (`sided`).
        quantity: ``"E"``, ``"B"``, ``"Ez"`` or ``"Hz"``.
        vector: Whether the field has three components.

    Returns:
        ``(3,)`` weights for a vector, a 0-d weight for a scalar, each 0.0 or 1.0.
    """
    planes = tuple(p for p, _ in carried)
    weight = np.ones(3 if vector else ())
    for i in range(len(planes)):
        image = np.zeros((1, len(planes)), dtype=bool)
        image[0, i] = True
        flip = image_signs(planes, image, quantity, vector=vector)[0]
        weight = weight * (flip > 0)
    return weight


def unfolded(carried: Sided, quantity: str, points: Any, read: Any, *, vector: bool):
    """``read`` at the folded ``points``, as the full device's field there.

    ``read(folded)`` returns the values at the folded points: the points on
    the last axis of a scalar field, the components last for a vector, and
    any leading axes (frequency) before them. With no planes it is
    ``read(points)``.
    """
    if not carried:
        return read(points)
    planes = tuple(p for p, _ in carried)
    folded, image = fold(planes, tuple(s for _, s in carried), points)
    signs = image_signs(planes, image, quantity, vector=vector)
    return read(folded) * signs


def unfold_sample(sample: Any, planes: tuple[SymmetryPlane, ...], quantity: str):
    r"""A field sample with the images of its cells across ``planes`` appended.

    ``sample`` is what the engine's ``sample`` returns: points, cells, point
    data and cell data (or ``None`` on a rank that holds none). The
    :math:`2^n - 1` images are appended after the solved part, each with the
    points reflected through the planes of its set, the cells reordered so
    that volumes stay positive (an odd number of reflections reverses them),
    the point data multiplied by the sign rule of `image_signs`, ``region``
    and ``entity`` copied, and the integer cell data ``image`` set to the
    bitmask of the image: bit :math:`i` is set when the image is reflected
    across the :math:`i`-th plane in ``planes``, and 0 marks the solved part.
    The nodes on a plane are duplicated, not merged.

    Args:
        sample: ``(points, cells, point_data, cell_data)`` or ``None``.
        planes: The planes, in sorted order (the bit order of ``image``).
        quantity: ``"E"``, ``"B"``, ``"Ez"`` or ``"Hz"``.

    Returns:
        The same four items for the full device, or ``sample`` itself without
        planes or on a rank with none.
    """
    if sample is None or not planes:
        return sample
    points, cells, point_data, cell_data = sample
    n = len(planes)
    axes = [_AXES.index(p.axis) for p in planes]
    where = np.array([p.position for p in planes])
    out_points, out_cells = [points], [cells]
    out_data = {k: [v] for k, v in point_data.items()}
    out_cell = {k: [v] for k, v in cell_data.items()}
    out_cell["image"] = [np.zeros(len(cells), np.int64)]
    for mask in range(1, 2**n):
        bits = np.array([(mask >> i) & 1 for i in range(n)], bool)
        mirrored = points.copy()
        for i in np.flatnonzero(bits):
            mirrored[:, axes[i]] = 2.0 * where[i] - mirrored[:, axes[i]]
        moved = cells + (mask * len(points)) * np.ones_like(cells)
        if bits.sum() % 2:
            moved[:, [-2, -1]] = moved[:, [-1, -2]]
        out_points.append(mirrored)
        out_cells.append(moved)
        image = np.broadcast_to(bits, (len(points), n))
        for key, values in point_data.items():
            vector = values.ndim == 2
            signs = image_signs(planes, image, quantity, vector=vector)
            out_data[key].append(values * signs)
        for key, values in cell_data.items():
            out_cell[key].append(values)
        out_cell["image"].append(np.full(len(cells), mask, np.int64))
    return (
        np.concatenate(out_points),
        np.concatenate(out_cells),
        {k: np.concatenate(v) for k, v in out_data.items()},
        {k: np.concatenate(v) for k, v in out_cell.items()},
    )


# --- readers that refuse -------------------------------------------------------


def _carried(subject: Any, found: dict, seen: set[int]) -> None:
    """Add the planes ``subject`` carries to ``found`` (key to description).

    A Model, a Field, a port mode field, a port mode result, a driven or
    eigenmode result, or a sequence or mapping of these; anything else carries
    none. Planes read off a section are named in m, as a section keeps no mesh.
    """
    if subject is None or isinstance(subject, (str, bytes, int, float, complex)):
        return
    if id(subject) in seen:
        return
    seen.add(id(subject))
    if isinstance(subject, dict):
        subject = tuple(subject.values())
    if isinstance(subject, (list, tuple)):
        for item in subject:
            _carried(item, found, seen)
        return
    for plane, text in _own_planes(subject):
        found.setdefault(_key(plane), text)
    if hasattr(subject, "e_field") and hasattr(subject, "gamma"):  # a PortModeResult
        _carried(subject.e_field, found, seen)
    for name in ("e_fields", "h_fields", "port_modes"):  # a result
        _carried(getattr(subject, name, None), found, seen)


def _own_planes(subject: Any) -> list[tuple[SymmetryPlane, str]]:
    """The planes a Model, a Field or a port mode field itself carries, described."""
    planes = getattr(subject, "symmetry_planes", None)
    if planes is not None and hasattr(subject, "mesh"):  # a Model
        return [(p, describe(p, subject.mesh)) for p in planes]
    sided_planes = getattr(subject, "_symmetry_planes", None)
    if sided_planes is not None and hasattr(subject, "mesh"):  # a Field
        return [(p, describe(p, subject.mesh)) for p, _ in sided_planes]
    if hasattr(subject, "_space") and hasattr(subject, "_port"):  # a PortModeField
        try:
            carried = subject._space.section.symmetry_planes  # noqa: SLF001
        except Exception:  # noqa: BLE001  # a traced deferred field has no section
            return []
        return [
            (p, f"the {p.wall} symmetry plane {p.axis} = {p.position:.6g} m")
            for p, _ in carried
        ]
    return []


def _key(plane: SymmetryPlane) -> tuple[str, str, float]:
    return plane.axis, plane.wall, plane.position


def refuse_split(subject: Any, who: str, follow_up: str) -> None:
    """Refuse ``subject`` when it carries a split plane (``wall="both"``).

    ``subject`` is anything `refuse_planes` reads.

    Raises:
        NotImplementedError: ``subject`` carries a split plane; the message
            names ``who``, the plane and ``follow_up``.
    """
    found: dict = {}
    _carried(subject, found, set())
    split = [text for (_, wall, _), text in found.items() if wall == "both"]
    if split:
        raise NotImplementedError(
            f"{who} on a model with a split symmetry plane ({', '.join(split)}) "
            f"is not supported in this gfem version ({follow_up}). Declare the "
            "plane's wall, PEC or PMC, to solve one sector, or solve without the "
            "plane."
        )


def refuse_planes(subject: Any, who: str, follow_up: str) -> None:
    """Refuse ``subject`` when it carries symmetry planes.

    ``subject`` is a `Model`, a `Field`, a `PortModeField`, a `PortModeResult`
    (its ``e_field``), a driven or eigenmode result (its kept fields and port
    modes), or a sequence or mapping of these.

    Raises:
        NotImplementedError: ``subject`` carries planes; the message names
            ``who``, the planes and ``follow_up``.
    """
    found: dict = {}
    _carried(subject, found, set())
    if found:
        raise NotImplementedError(
            f"{who}: a model with symmetry planes ({', '.join(found.values())}) "
            f"is not supported in this gfem version ({follow_up}). Mesh the whole "
            "device and solve without planes (model.replace(symmetry_planes=()))."
        )
