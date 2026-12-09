"""Meshes and models of the declared-mirror-symmetry tests.

The parallel-plate line of tests/unit/test_driven_wave_ports.py as a full, a
half and a quarter structured mesh, and one-cube meshes for unit checks. The
three plate meshes share the cells of the full mesh's lower half, so a half or
quarter model is the exact reduced part of the full one.
"""

from __future__ import annotations

import numpy as np
import scipy.constants
import structured_meshes as sm

import gfem

W, D, L = 40e-6, 10e-6, 20e-6  # plate width, gap and length, m
EPS = 4.0
EPS_BLOCK = 6.0
#: The plate's frequencies, Hz.
F = (1.5e12, 2.0e12)

_UM = 1e6


def plate_mesh(
    path,
    *,
    half_x: bool = False,
    half_y: bool = False,
    half_z: bool = False,
    mirror_z: bool = False,
    side: bool = False,
) -> gfem.Mesh:
    """The plate line, full or cut at ``x = 0``, ``y = D / 2`` and ``z = L / 2``.

    PEC ``plates`` at ``y = 0`` and ``y = D``, ports ``port1`` and ``port2`` at
    ``z = 0`` and ``z = L``, a ``block`` for ``|x| < W / 4`` and
    ``L / 3 < z < 2 L / 3``, ``fill`` elsewhere. The open sides and the
    cut faces carry no name. Coordinates are in um.

    Args:
        path: The gmsh file to write.
        half_x: Keep ``x <= 0``.
        half_y: Keep ``y <= D / 2``.
        half_z: Keep ``z <= L / 2`` (so no ``port2``).
        mirror_z: On a full-length mesh, make the cells of ``z > L / 2`` the
            mirror images of those below (the node at ``z = L / 2`` is the
            fourth of seven): the reference of the cases that cut at
            ``z = L / 2``, whose half is `half_z`.
        side: Name the strip ``x = -W / 2``, ``L / 2 < z < 5 L / 6`` (nodes 3
            to 5) ``"side"`` and, on a mesh that holds ``x > 0``, its mirror at
            ``x = +W / 2`` ``"side_m"``. ``port2`` is untouched.
    """
    w, d, length = W * _UM, D * _UM, L * _UM
    x = np.linspace(-w / 2, 0.0 if half_x else w / 2, 3 if half_x else 5)
    y = np.linspace(0.0, d / 2 if half_y else d, 2 if half_y else 3)
    z = np.linspace(0.0, length / 2 if half_z else length, 4 if half_z else 7)

    def volume(c):
        in_block = abs(c[0]) < w / 4 and length / 3 < c[2] < 2 * length / 3
        return "block" if in_block else "fill"

    def surface(c):
        if abs(c[1]) < 1e-9 or abs(c[1] - d) < 1e-9:
            return "plates"
        if abs(c[2]) < 1e-9:
            return "port1"
        if abs(c[2] - length) < 1e-9:
            return "port2"
        if side and length / 2 + 1e-9 < c[2] < 5 * length / 6:
            if abs(c[0] + w / 2) < 1e-9:
                return "side"
            if not half_x and abs(c[0] - w / 2) < 1e-9:
                return "side_m"
        return ""

    mesh = sm.structured(
        (x, y, z),
        volume,
        surface,
        mirror=(not half_x, not half_y, mirror_z and not half_z),
    )
    sm.write_msh22(path, mesh)
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def plate_materials(*, lossy: bool = False) -> dict:
    """The plate's materials: ``fill`` and a denser ``block``.

    With ``lossy`` both carry a loss tangent (0.02 and 0.05), so each region
    dissipates.
    """
    loss = {"tan_delta": 0.02} if lossy else {}
    loss_block = {"tan_delta": 0.05} if lossy else {}
    return {
        "fill": gfem.Material(eps_r=EPS, **loss),
        "block": gfem.Material(eps_r=EPS_BLOCK, **loss_block),
    }


def plate_planes(*, half_x: bool = False, half_y: bool = False) -> tuple:
    """The planes of a cut plate: PMC at ``x = 0``, PEC at ``y = D / 2``."""
    planes = []
    if half_x:
        planes.append(gfem.SymmetryPlane("x", "PMC"))
    if half_y:
        planes.append(gfem.SymmetryPlane("y", "PEC", position=D / 2))
    return tuple(planes)


def plate_model(mesh, planes=(), *, lossy: bool = False) -> gfem.Model:
    """The plate line with two wave ports, the model of any of its meshes."""
    return gfem.Model(
        mesh,
        materials=plate_materials(lossy=lossy),
        boundaries=[gfem.PEC("plates")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
        symmetry_planes=planes,
    )


#: A generic point of the plate (m): in no face of the structured mesh,
#: diagonals included, in the meshed side of x and in the air.
PLATE_POINT = (-0.137 * W, 0.41 * D, 0.29 * L)


def split_plate_model(
    mesh, planes=(), *, side: bool = False, dipole=None, ports: bool = True
) -> gfem.Model:
    """The plate line of any of its meshes, for a split or its full twin.

    The twin of a split model is the same call on the mirrored full mesh with
    no planes. The ports are ``p1`` and ``p2`` (wave ports on ``port1`` and
    ``port2``; ``ports=False`` leaves them out, the model of a sector that has
    none of its own), and with ``side`` a wave port ``out`` on ``side`` and, on
    a mesh that holds ``x > 0``, ``out_m`` on ``side_m``.

    Args:
        mesh: A `plate_mesh`.
        planes: The symmetry planes.
        side: Add the side ports.
        dipole: A point (m) the test will load: asserted to lie strictly
            inside one cell of ``mesh`` (`interior_point`), so that the split
            and the full solves load the same discrete cell.
        ports: Keep the wave ports of the end faces.
    """
    if dipole is not None:
        interior_point(mesh, dipole)
    wave = []
    if ports:
        wave += [gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")]
    if side:
        wave.append(gfem.WavePort("out", "side"))
        if "side_m" in mesh.surfaces:
            wave.append(gfem.WavePort("out_m", "side_m"))
    return gfem.Model(
        mesh,
        materials=plate_materials(),
        boundaries=[gfem.PEC("plates")],
        ports=wave,
        symmetry_planes=planes,
    )


def box_mesh(
    path,
    *,
    x=(0.0, 1.0, 2.0),
    y=(0.0, 1.0),
    z=(0.0, 1.0),
    surface=lambda _: "",
    volume=lambda _: "box",
    unit: str = "m",
) -> gfem.Mesh:
    """A box of structured cells, regions named from the parameter centroid.

    ``x``, ``y`` and ``z`` are the cell edges in ``unit``; ``surface`` and
    ``volume`` name a face and a tetrahedron from its centroid (``""``
    leaves a face unnamed).
    """
    edges = tuple(np.asarray(e, dtype=float) for e in (x, y, z))
    sm.write_msh22(path, sm.structured(edges, volume, surface))
    return gfem.Mesh.from_gmsh(path, length_unit=unit)


def line_mesh(path, *, drop=lambda _: False) -> gfem.Mesh:
    """A 2D mesh of the square ``[0, 2] x [0, 1]`` m, its sides named ``edge``.

    The lines whose midpoint ``drop`` accepts are left out of the file.
    """
    nodes, tets, names, tris, tri_names = sm.structured(
        (np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0])),
        lambda _: "area",
        lambda _: "edge",
    )
    face = sm.z0_face((nodes, tets, names, tris, tri_names))
    pts, tri, tri_names, seg, seg_names = face
    keep = [i for i, s in enumerate(seg) if not drop(pts[s].mean(axis=0))]
    kept = [seg_names[i] for i in keep]
    sm.write_msh22(path, (pts, tri, tri_names, seg[keep], kept))
    return gfem.Mesh.from_gmsh(path, length_unit="m")


# --- V3: the open eigen line, full / half / quarter, in mm ---------------------

#: The eigen line's length, width and height, mm (tests/eigen_cases.py).
LINE_L, LINE_W, LINE_H = 10.0, 2.0, 1.0
LINE_EPS = 4.0


def line_eigen_mesh(
    path, *, half: bool = False, quarter: bool = False, ends: bool = False
) -> gfem.Mesh:
    """The structured eigen line, full or cut at ``y = W / 2`` and ``z = H / 2``.

    ``half`` keeps ``y`` in ``[0, W / 2]``; ``quarter`` also keeps ``z`` in
    ``[0, H / 2]``. Twenty cells along x, two along y and z in the full line,
    so the cut meshes are its exact lower part (mirror-symmetric cells). PEC
    ``bottom`` at ``z = 0`` and ``top`` at ``z = H`` (absent in the quarter);
    the other faces carry no name, except with ``ends``, which names the faces
    ``port1`` at ``x = 0`` and ``port2`` at ``x = L``. Coordinates are in mm.
    """
    cut_y = half or quarter
    x = np.linspace(0.0, LINE_L, 21)
    y = np.linspace(0.0, LINE_W / 2 if cut_y else LINE_W, 2 if cut_y else 3)
    z = np.linspace(0.0, LINE_H / 2 if quarter else LINE_H, 2 if quarter else 3)

    def surface(c):
        if abs(c[2]) < 1e-9:
            return "bottom"
        if abs(c[2] - LINE_H) < 1e-9:
            return "top"
        if ends and abs(c[0]) < 1e-9:
            return "port1"
        if ends and abs(c[0] - LINE_L) < 1e-9:
            return "port2"
        return ""

    mesh = sm.structured(
        (x, y, z),
        lambda _: "dielectric",
        surface,
        mirror=(False, not cut_y, not quarter),
    )
    sm.write_msh22(path, mesh)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def line_eigen_planes(*, half: bool = False, quarter: bool = False) -> tuple:
    """The planes of a cut eigen line: PMC at ``y = W / 2``, PEC at ``z = H / 2``."""
    planes = []
    if half or quarter:
        planes.append(gfem.SymmetryPlane("y", "PMC", position=LINE_W / 2 * 1e-3))
    if quarter:
        planes.append(gfem.SymmetryPlane("z", "PEC", position=LINE_H / 2 * 1e-3))
    return tuple(planes)


def line_eigen_model(mesh, planes=(), *, impedance=None) -> gfem.Model:
    """The eigen line on any of its meshes: open ends, or ``impedance`` ohm on each.

    A resistive end is a `gfem.LumpedPort` ``p1`` and ``p2`` on the mesh's
    ``port1`` and ``port2`` faces (built with ``ends``), directed along +z: the
    full port is the full line's cross-section, whatever part is meshed.
    """
    ports = (
        []
        if impedance is None
        else [
            gfem.LumpedPort(n, f"port{i}", "+z", impedance=impedance)
            for i, n in enumerate(("p1", "p2"), 1)
        ]
    )
    plates = [n for n in ("bottom", "top") if n in mesh.surfaces]
    return gfem.Model(
        mesh,
        materials={"dielectric": gfem.Material(eps_r=LINE_EPS)},
        boundaries=[gfem.PEC(n) for n in plates],
        ports=ports,
        symmetry_planes=planes,
    )


# --- V6: a source on the planes of a free-space box -----------------------------

#: The free-space box's cell size, the half width of the air, the layer's
#: thickness and the air's height, um (a vacuum wavelength of 1 um).
BOX_H, BOX_AIR, BOX_PML, BOX_Z = 0.2, 0.6, 0.4, 0.8
#: The box's source height above its floor and the vacuum frequency, um and Hz.
BOX_SOURCE_Z = 0.7
BOX_F = scipy.constants.c / 1e-6


def source_box_mesh(path, *, half_x: bool = False, half_y: bool = False) -> gfem.Mesh:
    """Air in a perfectly matched layer, full or cut at ``x = 0`` and ``y = 0``.

    The box spans ``|x|, |y| <= BOX_AIR + BOX_PML`` and
    ``0 <= z <= BOX_Z + 2 * BOX_PML`` (a layer of two cells on every side:
    ``pml``; ``air`` inside). Every face on the outer side is ``outer``; the
    cut faces carry no name. The cut meshes are the exact upper part of the full
    one (mirror-symmetric cells). Coordinates are in um.
    """
    half = BOX_AIR + BOX_PML
    height = BOX_Z + 2 * BOX_PML
    n = round(2 * half / BOX_H)
    x = np.linspace(-half, 0.0 if half_x else half, n // 2 + 1 if half_x else n + 1)
    y = np.linspace(-half, 0.0 if half_y else half, n // 2 + 1 if half_y else n + 1)
    z = np.linspace(0.0, height, round(height / BOX_H) + 1)

    def volume(c):
        inside = abs(c[0]) < BOX_AIR and abs(c[1]) < BOX_AIR
        return "air" if inside and BOX_PML < c[2] < BOX_PML + BOX_Z else "pml"

    def surface(c):
        on = (
            abs(abs(c[0]) - half) < 1e-9,
            abs(abs(c[1]) - half) < 1e-9,
            abs(c[2]) < 1e-9,
            abs(c[2] - height) < 1e-9,
        )
        return "outer" if any(on) else ""

    mesh = sm.structured(
        (x, y, z), volume, surface, mirror=(not half_x, not half_y, False)
    )
    sm.write_msh22(path, mesh)
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def source_box_model(mesh, planes=()) -> gfem.Model:
    """The source box's model: vacuum, a layer, PEC outside, optional planes."""
    air = gfem.Material()
    return gfem.Model(
        mesh,
        materials={"air": air, "pml": air},
        boundaries=[gfem.PEC("outer")],
        pml=gfem.PML("pml"),
        symmetry_planes=planes,
    )


def source_box_planes(*, half_x: bool = False, half_y: bool = False) -> tuple:
    """PMC planes at ``x = 0`` and ``y = 0``: what a ``z`` moment on the axis keeps."""
    planes = []
    if half_x:
        planes.append(gfem.SymmetryPlane("x", "PMC"))
    if half_y:
        planes.append(gfem.SymmetryPlane("y", "PMC"))
    return tuple(planes)


# --- V9, V10: the radiation of a source in a free-space box -----------------------


def radiation_box_mesh(
    path,
    *,
    half_x: bool = False,
    half_y: bool = False,
    ground: bool = False,
    shift_x: float = 0.0,
) -> gfem.Mesh:
    """The source box (`source_box_mesh`), optionally over a ground plane.

    ``shift_x`` (um) moves the box along ``x``, so that its mirror plane is
    ``x = shift_x``.

    With ``ground`` the air reaches the floor ``z = 0`` (named ``ground``) and
    the layer lines the sides and the top only. Cut meshes are the exact upper
    part of the full one, as for `source_box_mesh`. Coordinates are in um.
    """
    half = BOX_AIR + BOX_PML
    height = BOX_Z + 2 * BOX_PML
    n = round(2 * half / BOX_H)
    x = shift_x + np.linspace(
        -half, 0.0 if half_x else half, n // 2 + 1 if half_x else n + 1
    )
    y = np.linspace(-half, 0.0 if half_y else half, n // 2 + 1 if half_y else n + 1)
    z = np.linspace(0.0, height, round(height / BOX_H) + 1)
    floor = 0.0 if ground else BOX_PML

    def volume(c):
        inside = abs(c[0] - shift_x) < BOX_AIR and abs(c[1]) < BOX_AIR
        return "air" if inside and floor < c[2] < BOX_PML + BOX_Z else "pml"

    def surface(c):
        if ground and abs(c[2]) < 1e-9:
            return "ground"
        on = (
            abs(abs(c[0] - shift_x) - half) < 1e-9,
            abs(abs(c[1]) - half) < 1e-9,
            abs(c[2]) < 1e-9,
            abs(c[2] - height) < 1e-9,
        )
        return "outer" if any(on) else ""

    mesh = sm.structured(
        (x, y, z), volume, surface, mirror=(not half_x, not half_y, False)
    )
    sm.write_msh22(path, mesh)
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def radiation_box_model(mesh, planes=()) -> gfem.Model:
    """The radiation box's model: vacuum background, a layer, PEC outside."""
    air = gfem.Material()
    walls = [gfem.PEC(n) for n in ("outer", "ground") if n in mesh.surfaces]
    return gfem.Model(
        mesh,
        materials={"air": air, "pml": air},
        boundaries=walls,
        pml=gfem.PML("pml"),
        background=air,
        symmetry_planes=planes,
    )


# --- generic points --------------------------------------------------------------


def interior_point(mesh, point, *, margin: float = 1e-3) -> int:
    """The tetrahedron that holds ``point`` strictly inside, asserted unique.

    ``point`` (m) must lie in no face of any tetrahedron, the diagonal faces of
    a structured mesh included: every barycentric coordinate of the one cell
    that holds it is at least ``margin``, and no other cell holds it even on its
    closure. A source there is loaded in one cell, so a split solve and a solve
    of the full mirrored mesh load the same discrete cell.

    Returns:
        The index of the tetrahedron.
    """
    nodes = np.asarray(mesh.imported_nodes, float)
    corners = nodes[np.asarray(mesh.tetrahedra)]  # (n, 4, 3)
    # barycentric coordinates: solve [v1-v0, v2-v0, v3-v0] w = p - v0
    edges = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
    w = np.linalg.solve(edges, (np.asarray(point, float) - corners[:, 0])[..., None])
    bary = np.concatenate([1.0 - w.sum(axis=1), w[..., 0]], axis=1)
    closure = np.flatnonzero(bary.min(axis=1) >= -1e-12)
    assert len(closure) == 1, f"{point!r} lies on a face: {len(closure)} cells hold it"
    (cell,) = closure
    assert bary[cell].min() >= margin, f"{point!r} is within {margin} of a face"
    return int(cell)
