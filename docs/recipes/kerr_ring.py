"""The mesh of the Kerr ring recipe, built with netgen.

``kerr_ring`` is a 2D silicon ring beside a straight bus, in oxide. The regions
are ``"ring"``, ``"bus"`` (the bus between its two leads), ``"lead"`` (the
0.6 um of bus next to each port) and ``"clad"``. The bus ends are the lines
``"port1"`` (left) and ``"port2"`` (right), and the other three sides are
``"outer"``. Netgen meshes on one thread here, so each mesh is the same on every
run and the page's numbers reproduce.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import ngsolve as ngs
import numpy as np
from netgen.occ import Circle, Glue, OCCGeometry, Rectangle

import gfem


def kerr_ring(
    radius: float = 2.0,
    width: float = 0.4,
    gap: float = 0.25,
    *,
    h_core: float = 0.06,
    h_clad: float = 0.2,
    lead: float = 0.6,
    margin: float = 1.0,
) -> gfem.Mesh:
    """Mesh the ring and its bus: every length in um.

    The ring is centred at the origin with its centre-line ``radius``; the bus
    runs below it, ``gap`` from the ring. ``h_core`` is the element size in the
    silicon, ``h_clad`` in the oxide, and ``margin`` the oxide beyond the ring
    and the bus.
    """
    bus_y = -(radius + width + gap)  # centre line of the bus
    x = radius + width / 2 + margin
    top, bottom = radius + width / 2 + margin, bus_y - width / 2 - margin
    inner = Circle((0, 0), radius - width / 2).Face()
    ring = Circle((0, 0), radius + width / 2).Face() - inner
    bus = (
        Rectangle(2 * x - 2 * lead, width)
        .Face()
        .Move((-x + lead, bus_y - width / 2, 0))
    )
    leads = [
        Rectangle(lead, width).Face().Move((x0, bus_y - width / 2, 0))
        for x0 in (-x, x - lead)
    ]
    clad = Rectangle(2 * x, top - bottom).Face().Move((-x, bottom, 0))
    clad = clad - ring - inner - bus - leads[0] - leads[1]
    parts = [(clad, "clad", h_clad), (inner, "clad", h_clad), (ring, "ring", h_core)]
    parts += [(bus, "bus", h_core)] + [(face, "lead", h_core) for face in leads]
    for face, name, size in parts:
        face.faces.name = name
        face.faces.maxh = size
    shape = Glue([face for face, _, _ in parts])
    for edge in shape.edges:
        if abs(edge.center.x + x) < 1e-9:
            edge.name = "port1"
        elif abs(edge.center.x - x) < 1e-9:
            edge.name = "port2"
        elif min(abs(edge.center.y - top), abs(edge.center.y - bottom)) < 1e-9:
            edge.name = "outer"
    mesh = ngs.Mesh(OCCGeometry(shape, dim=2).GenerateMesh(maxh=h_clad))
    nodes = np.array([v.point for v in mesh.vertices])[:, :2]
    triangles = [
        (el.mat, [v.nr + 1 for v in el.vertices]) for el in mesh.Elements(ngs.VOL)
    ]
    lines = [
        (el.mat, [v.nr + 1 for v in el.vertices])
        for el in mesh.Elements(ngs.BND)
        if el.mat in ("port1", "port2", "outer")
    ]
    names = [(2, n) for n in dict.fromkeys(n for n, _ in triangles)]
    names += [(1, n) for n in dict.fromkeys(n for n, _ in lines)]
    tag = {name: i + 1 for i, (_, name) in enumerate(names)}
    out = [
        "$MeshFormat",
        "2.2 0 8",
        "$EndMeshFormat",
        "$PhysicalNames",
        str(len(names)),
    ]
    out += [f'{dim} {tag[name]} "{name}"' for dim, name in names]
    out += ["$EndPhysicalNames", "$Nodes", str(len(nodes))]
    out += [f"{i + 1} {px:.17g} {py:.17g} 0" for i, (px, py) in enumerate(nodes)]
    out += ["$EndNodes", "$Elements", str(len(lines) + len(triangles))]
    k = 0
    for kind, items in ((1, lines), (2, triangles)):
        for name, vertices in items:
            k += 1
            out.append(
                f"{k} {kind} 2 {tag[name]} {tag[name]} "
                + " ".join(str(v) for v in vertices)
            )
    out.append("$EndElements")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "kerr_ring.msh"
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
        return gfem.Mesh.from_gmsh(path, length_unit="um")
