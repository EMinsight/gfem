"""The lateral PN rib section of the plasma-dispersion recipe, meshed with netgen.

The section in the (x, y) plane, y up, y = 0 at the bottom of the silicon: a
slab ``"slab"`` 90 nm thick and 4 um wide, a rib ``"rib"`` 500 nm wide on it
(220 nm in all), a ``"box"`` oxide 2 um below and an oxide cladding
``"clad"`` around them. The slab ends are the contact edges ``"anode"`` (at
x = -2 um) and ``"cathode"`` (at x = +2 um). The junction x = 0 is a line of the
mesh, and a band around it is meshed finely, because the carrier densities
change by decades across the depletion layer. `pn_rib_section` writes the mesh
as a gmsh 2.2 file and reads it back through
`gfem.Mesh.from_gmsh_cross_section`, as a mesh of your own would be; its end
face ``"front"`` carries a wave port.
"""

from __future__ import annotations

import itertools
import tempfile
from pathlib import Path

import ngsolve as ngs
import numpy as np
from netgen.occ import Glue, OCCGeometry, Rectangle

import gfem

UM = 1e-6


def pn_rib_section(
    h_junction: float = 0.01 * UM,
    *,
    band: float = 0.125 * UM,
    h_silicon: float = 0.04 * UM,
    h_outer: float = 0.2 * UM,
    rib_width: float = 0.5 * UM,
    height: float = 0.22 * UM,
    slab: float = 0.09 * UM,
    half_width: float = 2.0 * UM,
    box: float = 2.0 * UM,
    thickness: float = 0.05 * UM,
) -> gfem.Mesh:
    """Mesh the section: every length in m.

    The silicon has edge length ``h_junction`` within ``band`` of x = 0 and
    ``h_silicon`` elsewhere; the oxide has at most ``h_outer``. The slab
    that stands for the section is ``thickness`` thick: the same on every mesh,
    so that a field of one mesh is defined on the others.
    """
    w, hh, t, a, b, d, c = (
        v / UM for v in (rib_width, height, slab, half_width, box, band, h_outer)
    )
    margin = 0.5
    cuts = [-a, -d, 0.0, d, a]
    pieces = []  # (face, edge length)
    for lo, hi in itertools.pairwise(cuts):
        fine = h_junction / UM if lo >= -d and hi <= d else h_silicon / UM
        pieces.append((Rectangle(hi - lo, t).Face().Move((lo, 0, 0)), fine))
        lo_r, hi_r = max(lo, -w / 2), min(hi, w / 2)
        if hi_r > lo_r:
            pieces.append(
                (Rectangle(hi_r - lo_r, hh - t).Face().Move((lo_r, t, 0)), fine)
            )
    for face, fine in pieces:
        face.faces.name = "slab" if face.center.y < t else "rib"
        face.faces.maxh = fine
    silicon = Glue([face for face, _ in pieces])
    oxide_x = a + margin
    below = Rectangle(2 * oxide_x, b).Face().Move((-oxide_x, -b, 0))
    around = Rectangle(2 * oxide_x, hh + margin).Face().Move((-oxide_x, 0, 0))
    below.faces.name = "box"
    below.faces.maxh = c
    around = around - silicon
    around.faces.name = "clad"
    around.faces.maxh = c
    parts = Glue([below, silicon, around])
    # contact edges: the slab's two end edges
    for face, _ in pieces:
        for edge in face.edges:
            if abs(edge.center.x + a) < 1e-9 and edge.center.y < t:
                edge.name = "anode"
            elif abs(edge.center.x - a) < 1e-9 and edge.center.y < t:
                edge.name = "cathode"
    geometry = OCCGeometry(parts, dim=2)
    mesh = ngs.Mesh(geometry.GenerateMesh(maxh=c))
    nodes = np.array([v.point for v in mesh.vertices])
    triangles = [(el.mat, [v.nr for v in el.vertices]) for el in mesh.Elements(ngs.VOL)]
    lines = [
        (el.mat, [v.nr for v in el.vertices])
        for el in mesh.Elements(ngs.BND)
        if el.mat in ("anode", "cathode")
    ]
    names = [*dict.fromkeys(n for n, _ in triangles), "anode", "cathode"]
    tags = {name: k for k, name in enumerate(names, 1)}
    text = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames"]
    text += [str(len(tags))]
    for name, k in tags.items():
        text.append(f'{1 if name in ("anode", "cathode") else 2} {k} "{name}"')
    text += ["$EndPhysicalNames", "$Nodes", str(len(nodes))]
    text += [f"{i + 1} {x:.17g} {y:.17g} 0" for i, (x, y) in enumerate(nodes[:, :2])]
    text += ["$EndNodes", "$Elements", str(len(triangles) + len(lines))]
    elements = [(1, n, v) for n, v in lines] + [(2, n, v) for n, v in triangles]
    text += [
        f"{k} {dim} 2 {tags[n]} {tags[n]} " + " ".join(str(v + 1) for v in vs)
        for k, (dim, n, vs) in enumerate(elements, 1)
    ]
    text.append("$EndElements")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "pn_rib.msh"
        path.write_text("\n".join(text) + "\n", encoding="utf-8")
        return gfem.Mesh.from_gmsh_cross_section(
            path, length_unit="um", thickness=thickness
        )
