"""Meshes and models of the declared-mirror-symmetry tests.

The parallel-plate line of tests/unit/test_driven_wave_ports.py as a full, a
half and a quarter structured mesh, and one-cube meshes for unit checks. The
three plate meshes share the cells of the full mesh's lower half, so a half or
quarter model is the exact reduced part of the full one.
"""

from __future__ import annotations

import numpy as np
import structured_meshes as sm

import gfem

W, D, L = 40e-6, 10e-6, 20e-6  # plate width, gap and length, m
EPS = 4.0
EPS_BLOCK = 6.0
#: The plate's frequencies, Hz.
F = (1.5e12, 2.0e12)

_UM = 1e6


def plate_mesh(path, *, half_x: bool = False, half_y: bool = False) -> gfem.Mesh:
    """The plate line, full or cut at ``x = 0`` and at ``y = D / 2``.

    PEC ``plates`` at ``y = 0`` and ``y = D``, ports ``port1`` and ``port2`` at
    ``z = 0`` and ``z = L``, a ``block`` for ``|x| < W / 4`` and
    ``L / 3 < z < 2 L / 3``, ``fill`` elsewhere. The open sides and the
    cut faces carry no name. Coordinates are in um.
    """
    w, d, length = W * _UM, D * _UM, L * _UM
    x = np.linspace(-w / 2, 0.0 if half_x else w / 2, 3 if half_x else 5)
    y = np.linspace(0.0, d / 2 if half_y else d, 2 if half_y else 3)
    z = np.linspace(0.0, length, 7)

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
        return ""

    mesh = sm.structured(
        (x, y, z), volume, surface, mirror=(not half_x, not half_y, False)
    )
    sm.write_msh22(path, mesh)
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def plate_materials() -> dict:
    """The plate's materials: ``fill`` and a denser ``block``."""
    return {
        "fill": gfem.Material(eps_r=EPS),
        "block": gfem.Material(eps_r=EPS_BLOCK),
    }


def plate_planes(*, half_x: bool = False, half_y: bool = False) -> tuple:
    """The planes of a cut plate: PMC at ``x = 0``, PEC at ``y = D / 2``."""
    planes = []
    if half_x:
        planes.append(gfem.SymmetryPlane("x", "PMC"))
    if half_y:
        planes.append(gfem.SymmetryPlane("y", "PEC", position=D / 2))
    return tuple(planes)


def plate_model(mesh, planes=()) -> gfem.Model:
    """The plate line with two wave ports, the model of any of its meshes."""
    return gfem.Model(
        mesh,
        materials=plate_materials(),
        boundaries=[gfem.PEC("plates")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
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
