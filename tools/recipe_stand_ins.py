"""Stand-in meshes for recipe figures whose page reads a mesh that does not ship.

A recipe that reads ``bragg_cell.msh`` or ``strip.msh`` is drawn, for its figure,
on a small structured mesh with the page's own volume and surface names, so that
the page's code runs unchanged. Each builder writes one gmsh 2.2 file into the
figure script's work directory (``build_stand_in`` in ``docs/_figures``); the
meshes are Kuhn-split boxes from ``structured_meshes``, with no gmsh needed.
"""

import itertools
from pathlib import Path

import numpy as np
import structured_meshes as sm

#: The layered cell of the periodic-cell recipe, in mm: period, width, height,
#: thickness of the low-index layer.
BRAGG_PERIOD, BRAGG_WIDTH, BRAGG_HEIGHT, BRAGG_LOW = 10.0, 2.0, 1.0, 4.0
#: Cells along x, y and z: ten 1 mm cells put the layer boundary at x = 4 mm on a
#: grid plane, so each tetrahedron lies in one layer.
BRAGG_CELLS = (10, 1, 1)


def bragg_cell(workdir, name="bragg_cell.msh"):
    """Write the line cell of two layers, 10 mm along x, into ``workdir``.

    Volumes ``low`` (x below 4 mm) and ``high``; faces ``x_min`` and ``x_max``
    (a periodic pair), ``z_min`` and ``z_max``; 60 tetrahedra; coordinates in mm.
    """
    edges = tuple(
        np.linspace(0.0, size, n + 1)
        for size, n in zip(
            (BRAGG_PERIOD, BRAGG_WIDTH, BRAGG_HEIGHT), BRAGG_CELLS, strict=True
        )
    )
    cell = sm.periodic_cell(edges, lambda c: "low" if c[0] < BRAGG_LOW else "high")
    return sm.write_msh22(Path(workdir) / name, cell)


def _axis(*knots, cell):
    """Grid coordinates through ``knots``, each interval cut into cells <= ``cell``."""
    parts = [np.array([knots[0]])]
    for a, b in itertools.pairwise(knots):
        n = max(1, int(np.ceil((b - a) / cell - 1e-9)))
        parts.append(np.linspace(a, b, n + 1)[1:])
    return np.concatenate(parts)


#: The filter of the s-parameter-gradient recipe, in um: substrate thickness, width,
#: gap between feed and resonator, feed length, resonator length.
FILTER_HEIGHT, FILTER_WIDTH, FILTER_GAP, FILTER_FEED = 800.0, 2880.0, 50.0, 2000.0
FILTER_PATCH = 400.0  # half-length bound of the absorbing patch on a side wall
FILTER_LENGTH = 12400.0  # tuned so that the passband centre sits at 5 GHz


def filter_line(workdir, name="filter.msh"):
    """Write the page's ``filter.msh``: a gap-coupled half-wave line, in um.

    One volume ``substrate`` between a ground plane (``ground``, z = 0) and a top
    face that carries the strips (``ground`` again: feed, resonator, feed) and the
    two gaps between them (``outer``, where the top face is open to radiation).
    ``port1`` and ``port2`` are the end faces, from the ground plane to the strip.
    The side walls carry no surface: magnetic walls, so the line is a
    parallel-plate TEM line of the width of the box.
    """
    h, w = FILTER_HEIGHT, FILTER_WIDTH
    x1 = FILTER_FEED
    x2 = x1 + FILTER_GAP
    x3 = x2 + FILTER_LENGTH
    xm = (x2 + x3) / 2
    x4 = x3 + FILTER_GAP
    x5 = x4 + FILTER_FEED
    edges = (
        _axis(0.0, x1, x2, xm, x3, x4, x5, cell=500.0),
        _axis(0.0, w, cell=360.0),
        _axis(0.0, h, cell=200.0),
    )
    eps = 1e-9 * x5

    def surface(c):
        x, y, z = c
        if abs(z) < eps:
            return "ground"
        if abs(z - h) < eps:
            return "" if x1 < x < x2 or x3 < x < x4 else "ground"
        for end, port in ((0.0, "port1"), (x5, "port2")):
            if abs(x - end) < eps:
                return port
        # the side walls: magnetic, but for a patch at the resonator's centre, where
        # the half-wave mode has its voltage node and the patch takes no power
        return "outer" if y < eps and abs(x - xm) < FILTER_PATCH else ""

    return sm.write_msh22(
        Path(workdir) / name, sm.structured(edges, lambda _: "substrate", surface)
    )


#: The stack of the capacitance-gradient recipe, in um: width of the cell, its
#: depth, the thickness of oxide and nitride, and the strip electrode between them.
STACK_WIDTH, STACK_DEPTH, STACK_OXIDE, STACK_NITRIDE = 4.0, 0.2, 0.5, 0.25
STACK_STRIP = (1.5, 2.5)


def strip_stack(workdir, name="stack.msh"):
    """Write the page's ``stack.msh``: oxide under nitride, a strip between them, um.

    Volumes ``oxide`` and ``nitride``; ``bottom`` (z = 0), ``top`` (the whole top
    face) and ``oxide__nitride`` only on the strip, 1.5 < x < 2.5 um, so that the
    interface elsewhere is plain dielectric (a full-face terminal there would
    shield the oxide and the gradient would vanish). One cell across the depth: a
    quasi-2D section, 3 600 tetrahedra.
    """
    t = STACK_OXIDE
    top = STACK_OXIDE + STACK_NITRIDE
    edges = (
        np.linspace(0.0, STACK_WIDTH, 41),
        np.linspace(0.0, STACK_DEPTH, 2),
        np.linspace(0.0, top, 16),
    )
    eps = 1e-9 * top

    def volume(c):
        return "oxide" if c[2] < t else "nitride"

    def surface(c):
        if abs(c[2]) < eps:
            return "bottom"
        if abs(c[2] - top) < eps:
            return "top"
        if abs(c[2] - t) < eps and STACK_STRIP[0] < c[0] < STACK_STRIP[1]:
            return "oxide__nitride"
        return ""

    return sm.write_msh22(Path(workdir) / name, sm.structured(edges, volume, surface))


#: The sheet line of the sheet-design recipe, in um: length, width between the
#: plates, height, and the cells along each (the pitch of the page's grid, 2 um).
SHEET_SIZE, SHEET_CELLS = (60.0, 40.0, 40.0), (30, 20, 2)


def sheet_design_line(workdir, name="sheet.msh"):
    """Write a 60 um parallel-plate line bridged by a mid-plane sheet ``M1_design``.

    Plates ``plate1`` and ``plate2`` (y = 0 and 40 um), ``port1`` and ``port2`` (the
    ends), the sheet an interior surface of 30 x 20 cells of 2 um, as the page's
    pitch; volumes ``lower`` and ``upper`` (about 14 400 tetrahedra).
    """
    nodes, tets, names, tris, tri_names = sm.sheet_line(*SHEET_SIZE, SHEET_CELLS)
    tri_names = ["M1_design" if n == "sheet" else n for n in tri_names]
    return sm.write_msh22(Path(workdir) / name, (nodes, tets, names, tris, tri_names))


#: The resonator of the eigenmode-gradient recipe, in um: box, strip.
BOX_SIZE, BOX_STRIP = (8000.0, 3000.0, 1000.0), (5500.0, 400.0)


def resonator_box(workdir, name="resonator.msh"):
    """Write the page's ``resonator.msh``: a half-wave stripline in a copper box, um.

    One volume ``substrate`` filling the 8 x 3 x 1 mm box; ``box`` on all six walls;
    ``metal``, a 5.5 mm x 400 um strip at mid-height (an interior surface, so the
    box is built in two halves that both take the name ``substrate``).
    """
    lx, ly, lz = BOX_SIZE
    sx, sy = BOX_STRIP
    x0, x1 = (lx - sx) / 2, (lx + sx) / 2
    y0, y1 = (ly - sy) / 2, (ly + sy) / 2
    edges = (
        _axis(0.0, x0, x1, lx, cell=250.0),
        _axis(0.0, y0, y1, ly, cell=200.0),
        _axis(0.0, lz / 2, lz, cell=125.0),
    )
    eps = 1e-9 * lx

    def surface(c):
        x, y, z = c
        if min(abs(x), abs(x - lx), abs(y), abs(y - ly), abs(z), abs(z - lz)) < eps:
            return "box"
        if abs(z - lz / 2) < eps and x0 < x < x1 and y0 < y < y1:
            return "metal"
        return ""

    nodes, tets, names, tris, tri_names = sm.structured(
        edges, lambda c: "lo" if c[2] < lz / 2 else "hi", surface
    )
    names = ["substrate"] * len(names)
    return sm.write_msh22(Path(workdir) / name, (nodes, tets, names, tris, tri_names))


#: The microstrip of the loss-budget recipe, in um: the box, the strip.
MICROSTRIP_BOX, MICROSTRIP_STRIP = (9000.0, 3000.0, 1000.0), (7000.0, 400.0)


def microstrip_box(workdir, name="microstrip.msh"):
    """Write a half-wave microstrip on 500 um of substrate under 500 um of vacuum, um.

    Volumes ``substrate`` and ``vacuum`` in a PEC box (``box``, all six walls); the
    interface carries ``metal`` (the strip) and ``gaps`` (the rest). Cells are 100 um
    across the strip and 100 um high at the interface, where the film-edge
    participations are read.
    """
    lx, ly, lz = MICROSTRIP_BOX
    sx, sy = MICROSTRIP_STRIP
    x0, x1 = (lx - sx) / 2, (lx + sx) / 2
    y0, y1 = (ly - sy) / 2, (ly + sy) / 2
    mid = lz / 2
    edges = (
        _axis(0.0, x0, x1, lx, cell=250.0),
        np.unique(
            np.concatenate(
                [
                    _axis(0.0, 1000.0, cell=250.0),
                    _axis(1000.0, 2000.0, cell=100.0),
                    _axis(2000.0, ly, cell=250.0),
                ]
            )
        ),
        _axis(0.0, lz, cell=100.0),
    )
    eps = 1e-9 * lx

    def surface(c):
        x, y, z = c
        if min(abs(x), abs(x - lx), abs(y), abs(y - ly), abs(z), abs(z - lz)) < eps:
            return "box"
        if abs(z - mid) < eps:
            return "metal" if x0 < x < x1 and y0 < y < y1 else "gaps"
        return ""

    return sm.write_msh22(
        Path(workdir) / name,
        sm.structured(
            edges, lambda c: "substrate" if c[2] < mid else "vacuum", surface
        ),
    )


def transmon_pads(workdir, name="transmon.msh"):
    """Write the transmon tutorial's mesh with every pad face named ``pads``, in mm.

    The tutorial names the pad, the stub walls and the stub tips apart; the page's
    ``PEC("pads")`` has to cover all of them, so the three become one surface.
    """
    source = Path(__file__).resolve().parents[1] / "docs/tutorials/data/transmon.msh"
    merged = {"13", "14", "15"}  # stub_wall, stub_tip, pad
    out, section = [], None
    for text in source.read_text(encoding="utf-8").splitlines():
        fields = text.split()
        line = text
        if text.startswith("$"):
            section = text
        elif section == "$PhysicalNames" and len(fields) == 1:
            line = str(int(text) - 2)  # two names less
        elif section == "$PhysicalNames" and fields[1] in merged - {"15"}:
            continue
        elif section == "$PhysicalNames" and fields[1] == "15":
            line = '2 15 "pads"'
        elif section == "$Elements" and len(fields) > 5 and fields[3] in merged:
            line = " ".join([*fields[:3], "15", "15", *fields[5:]])
        out.append(line)
    path = Path(workdir) / name
    path.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    return path


#: The in-plane cell of the straight strip (um): 173 280 tetrahedra, the finest
#: the four-port solve fits in a node's memory with room to spare.
STRIP_CELL = 0.15


def straight_strip(workdir, name="strip.msh"):
    """Write the straight strip with its design gap into ``workdir``, in um.

    A 500 x 220 nm core along x through a 5 x 5 x 2.2 um box of cladding, cut by
    the 3 um square ``design`` region; surfaces ``port1`` (x = -2.5), ``port2``
    (x = 2.5) and ``outer``.
    """
    import bend3d_mesh

    mesh = bend3d_mesh.bend3d(STRIP_CELL, half=False, kind="straight")
    return sm.write_msh22(Path(workdir) / name, mesh)
