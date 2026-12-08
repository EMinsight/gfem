"""Mirror-symmetry planes declared on a `Model`."""

from __future__ import annotations

import dataclasses
import math
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np

from gfem._boundaries import PEC, PMC, Conductor, Impedance, surfaces_of
from gfem._checks import is_traced, static_float
from gfem._domain import physics_of
from gfem._periodic import REL_TOL
from gfem._pml import _length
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

_AXES = ("x", "y", "z")
_WALLS = ("PEC", "PMC")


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

    Attributes:
        axis: ``"x"``, ``"y"`` or ``"z"``, the axis of the plane's normal.
        wall: ``"PEC"`` or ``"PMC"``, required.
        position: Where the plane cuts its axis, in m (a fixed finite
            number, not differentiated).

    Raises:
        TypeError: ``axis`` or ``wall`` is not a string, or ``position`` is
            not a number or is traced by JAX.
        ValueError: ``axis`` is not ``"x"``, ``"y"`` or ``"z"``, ``wall`` is
            not ``"PEC"`` or ``"PMC"``, or ``position`` is not finite.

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
    """The plane as messages name it: ``the PMC symmetry plane y = 0 um``."""
    return (
        f"the {plane.wall} symmetry plane {plane.axis} = "
        f"{_length(plane.position, mesh)}"
    )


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

    ``mesh`` is the augmented mesh. Only electromagnetic items count.

    Raises:
        ValueError: A surface on a plane carries another electromagnetic item,
            a sheet on a PEC plane, or part of it lies on a PEC plane with no
            item.
        NotImplementedError: A sheet lies in a PMC plane.
    """
    if not planes:
        return ()
    found = layout(mesh._topology, planes)  # noqa: SLF001
    items = [i for i in (*boundaries, *ports) if physics_of(i) == "em"]
    derived: list[PEC | PMC] = []
    for plane, info in zip(planes, found.planes, strict=True):
        wall = PEC if plane.wall == "PEC" else PMC
        for surface, on, total in info.named:
            here = [i for i in items if surface in surfaces_of(i)]
            _check_plane_items(mesh, plane, wall, surface, here)
            if any(isinstance(i, wall) for i in here):
                continue
            if on == total:
                derived.append(wall(surface))
            elif wall is PEC:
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
            if wall is PMC:
                raise NotImplementedError(
                    f"{type(item).__name__} on {surface!r} lies in {where}: a "
                    "sheet in a PMC symmetry plane is not supported in this gfem "
                    "version. Mesh the whole device and solve without planes "
                    "(model.replace(symmetry_planes=()))."
                )
            raise ValueError(  # noqa: TRY004
                f"{type(item).__name__} on {surface!r} lies in {where}, which is "
                "a PEC wall that shorts the sheet. Move the sheet off the plane, "
                "or declare a PMC plane."
            )
    for item in here:
        if not isinstance(item, wall):
            raise ValueError(  # noqa: TRY004
                f"{item!r} sits on surface {surface!r}, which lies on {where}: "
                f"the plane is the wall {plane.wall} there. Take the surface "
                "off the plane, or name another one."
            )


def check_model(model: Model) -> None:
    """The model checks of the planes that need the solve domain.

    Raises:
        ValueError: A plane meets only volumes excluded from electromagnetic
            solves.
    """
    if not model.symmetry_planes:
        return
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


def cutting(carried: Sided, normal: Any) -> Sided:
    """The planes of ``carried`` that cut a section with inward normal ``normal``.

    A plane cuts the section when its normal is not along the port's, so that
    the section holds points on both sides of it.
    """
    normal = np.asarray(normal, float)
    return tuple(
        (plane, side)
        for plane, side in carried
        if abs(normal[_AXES.index(plane.axis)]) < math.sqrt(0.5)
    )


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
        base = float(parity * (-1 if plane.wall == "PEC" else 1))
        if vector:
            factor = np.full(3, base)
            factor[_AXES.index(plane.axis)] = -base
            sign = sign * xp.where(image[..., i, None], factor, 1.0)
        else:
            sign = sign * xp.where(image[..., i], base, 1.0)
    return sign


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
