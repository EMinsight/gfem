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
FILTER_LENGTH = 12400.0  # tuned so that the passband peaks near 4.9 GHz


def filter_line(workdir, name="filter.msh"):
    """Write the page's ``filter.msh``: a gap-coupled half-wave line, in um.

    One volume ``substrate`` between a ground plane (``ground``, z = 0) and a top
    face that carries the strips (``ground`` again: feed, resonator, feed). The two
    top gaps between the strips keep the default boundary (no name: the page's
    default magnetic wall), as do the side walls but for one patch: ``outer``
    is only the side face y = 0, within 400 um of the resonator's centre. ``port1``
    and ``port2`` are the end faces, from the ground plane to the strip.
    The side walls carry no other surface: magnetic walls, so the line is a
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


def _lattice_face(top):
    """A classifier naming the box's z faces ``bottom`` and ``top``."""

    def name(c):
        if abs(c[2]) < 1e-9:
            return "bottom"
        return "top" if abs(c[2] - top) < 1e-9 else ""

    return name


def _write(workdir, name, cell):
    return sm.write_msh22(Path(workdir) / name, cell)


def emitter_cell(workdir, name="emitter_cell.msh"):
    """Write a flat lossy film on the bottom face, in um, into ``workdir``.

    Volumes ``film`` (1.4 um) and ``air`` (2 um) in a 2 um square cell; faces
    ``x_min``, ``x_max``, ``y_min``, ``y_max`` (periodic pairs), ``bottom`` and
    ``top``; 960 tetrahedra. The film sits directly on the ``bottom`` face, so
    the page's perfect conductor there is the metal back of the emitter.
    """
    period, film, air = 2.0, 1.4, 2.0
    lateral = np.linspace(0.0, period, 5)
    z = np.concatenate(
        [np.linspace(0.0, film, 7), np.linspace(film, film + air, 5)[1:]]
    )
    cell = sm.periodic_cell(
        (lateral, lateral, z),
        lambda c: "film" if c[2] < film else "air",
        surface=_lattice_face(z[-1]),
        paired="xy",
    )
    return _write(workdir, name, cell)


def grating_cell(workdir, name="grating_cell.msh"):
    """Write the lamellar grating on a substrate, in um, into ``workdir``.

    Period 1.2 um along x and 0.4 um along y; a ridge from x = 0.3 to 0.9 um,
    0.3 um tall, on a substrate 0.3 um thick below and 0.3 um of air above the
    ridge layer. Volumes ``substrate``, ``ridge`` and ``air`` (the grooves are
    air); faces ``bottom`` and ``top`` and the x and y pairs; 2592 tetrahedra.
    """
    period = (1.2, 0.4)
    x0, x1 = 0.3, 0.9
    height, gap = 0.3, 0.3
    nx, ny, ns, nh, na = 6, 4, 3, 3, 3
    x = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, x0, nx // 2 + 1),
                np.linspace(x0, x1, nx + 1),
                np.linspace(x1, period[0], nx // 2 + 1),
            ]
        )
    )
    y = np.linspace(0.0, period[1], ny + 1)
    z = np.concatenate(
        [
            np.linspace(0.0, gap, ns + 1),
            np.linspace(gap, gap + height, nh + 1)[1:],
            np.linspace(gap + height, 2 * gap + height, na + 1)[1:],
        ]
    )

    def volume(c):
        if c[2] < gap:
            return "substrate"
        return "ridge" if (c[2] < gap + height and x0 < c[0] < x1) else "air"

    cell = sm.periodic_cell(
        (x, y, z), volume, surface=_lattice_face(z[-1]), paired="xy"
    )
    return _write(workdir, name, cell)


def ridge_cell(workdir, name="ridge_cell.msh"):
    """Write one ridge of a metasurface row, in um, into ``workdir``.

    A ridge 0.15 um wide and 0.6 um tall in a 0.3 by 0.16 um cell, on 0.2 um of
    substrate under 0.25 um of air. Volumes ``substrate``, ``ridge`` and ``air``;
    faces ``bottom``, ``top``, the ridge's two walls ``sidewall`` and the x and
    y pairs (``x_min`` ... ``y_max``); 2016 tetrahedra.
    """
    pitch, depth, width, height, sub, air = 0.3, 0.16, 0.15, 0.6, 0.2, 0.25
    lo, hi = (pitch - width) / 2, (pitch + width) / 2
    x = np.concatenate(
        [
            np.linspace(0.0, lo, 3),
            np.linspace(lo, hi, 5)[1:],
            np.linspace(hi, pitch, 3)[1:],
        ]
    )
    y = np.array([0.0, depth / 2, depth])
    z = np.concatenate(
        [
            np.linspace(0.0, sub, 5),
            np.linspace(sub, sub + height, 13)[1:],
            np.linspace(sub + height, sub + height + air, 6)[1:],
        ]
    )
    top = z[-1]
    eps = 1e-9

    def volume(c):
        if c[2] < sub:
            return "substrate"
        return "ridge" if (lo < c[0] < hi and c[2] < sub + height) else "air"

    def surface(c):
        for axis, name_, far in ((0, "x", pitch), (1, "y", depth)):
            if abs(c[axis]) < eps:
                return f"{name_}_min"
            if abs(c[axis] - far) < eps:
                return f"{name_}_max"
        if abs(c[2]) < eps:
            return "bottom"
        if abs(c[2] - top) < eps:
            return "top"
        wall = abs(c[0] - lo) < eps or abs(c[0] - hi) < eps
        return "sidewall" if wall and sub < c[2] < sub + height else ""

    return _write(workdir, name, sm.structured((x, y, z), volume, surface))


#: The layer of lines of the effective-medium recipe, in um: pitch, line width,
#: line thickness and air gap to each open face; and the lines' relative
#: permittivity, which the page sets (the mesh carries none).
ROD_PITCH, ROD_WIDTH, ROD_THICKNESS, ROD_GAP = 0.2, 0.1, 0.2, 0.4
ROD_EPS = 4.0


def rod_cell(workdir, name="rod_cell.msh"):
    """Write a layer of lines along y, in um, into ``workdir``.

    Lines 0.1 um wide and 0.2 um tall at a 0.2 um pitch, with 0.4 um of air to
    each open face. Volumes ``rod`` and ``air``; faces ``bottom`` and ``top`` and
    the x and y pairs; 1440 tetrahedra.
    """
    pitch, width, thickness, gap = ROD_PITCH, ROD_WIDTH, ROD_THICKNESS, ROD_GAP
    x = np.linspace(0.0, pitch, 9)
    y = np.linspace(0.0, 0.1, 3)
    z = np.concatenate(
        [
            np.linspace(0.0, gap, 6),
            np.linspace(gap, gap + thickness, 6)[1:],
            np.linspace(gap + thickness, 2 * gap + thickness, 6)[1:],
        ]
    )

    def volume(c):
        on_layer = gap < c[2] < gap + thickness
        return "rod" if on_layer and abs(c[0] - pitch / 2) < width / 2 else "air"

    cell = sm.periodic_cell(
        (x, y, z), volume, surface=_lattice_face(z[-1]), paired="xy"
    )
    return _write(workdir, name, cell)


def slab_cell(workdir, name="slab_cell.msh"):
    """Write a slab in air between two open faces, in um, into ``workdir``.

    A 0.4 um square cell; volumes ``below`` (0.25 um), ``slab`` (0.3 um) and
    ``above`` (0.25 um); faces ``bottom`` and ``top`` and the x and y pairs;
    1248 tetrahedra.
    """
    period, gap, thickness = 0.4, 0.25, 0.3
    n, ns, nh, na = 4, 4, 6, 3
    lateral = np.linspace(0.0, period, n + 1)
    z = np.concatenate(
        [
            np.linspace(0.0, gap, ns + 1),
            np.linspace(gap, gap + thickness, nh + 1)[1:],
            np.linspace(gap + thickness, 2 * gap + thickness, na + 1)[1:],
        ]
    )

    def volume(c):
        if c[2] < gap:
            return "below"
        return "slab" if c[2] < gap + thickness else "above"

    cell = sm.periodic_cell(
        (lateral, lateral, z), volume, surface=_lattice_face(z[-1]), paired="xy"
    )
    return _write(workdir, name, cell)
