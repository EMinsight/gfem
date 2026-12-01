"""Stand-in meshes for recipe figures whose page reads a mesh that does not ship.

A recipe that reads ``bragg_cell.msh`` or ``strip.msh`` is drawn, for its figure,
on a small structured mesh with the page's own volume and surface names, so that
the page's code runs unchanged. Each builder writes one gmsh 2.2 file into the
figure script's work directory (``build_stand_in`` in ``docs/_figures``); the
meshes are Kuhn-split boxes from ``structured_meshes``, with no gmsh needed.
"""

from pathlib import Path

import numpy as np
import structured_meshes as sm

#: The layered cell of the periodic-cell recipe, in mm: period, width, height,
#: thickness of the low-index layer.
BRAGG_PERIOD, BRAGG_WIDTH, BRAGG_HEIGHT, BRAGG_LOW = 10.0, 2.0, 1.0, 4.0
#: Cells along x, y and z: ten 1 mm cells put the layer boundary at x = 4 mm on a
#: grid plane, so each tetrahedron lies in one layer.
BRAGG_CELLS = (10, 1, 1)


def _lattice_face(top):
    """A classifier naming the box's z faces ``bottom`` and ``top``."""

    def name(c):
        if abs(c[2]) < 1e-9:
            return "bottom"
        return "top" if abs(c[2] - top) < 1e-9 else ""

    return name


def _write(workdir, name, cell):
    return sm.write_msh22(Path(workdir) / name, cell)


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


def rod_cell(workdir, name="rod_cell.msh"):
    """Write a layer of lines along y, in um, into ``workdir``.

    Lines 0.1 um wide and 0.2 um tall at a 0.2 um pitch, with 0.4 um of air to
    each open face. Volumes ``rod`` and ``air``; faces ``bottom`` and ``top`` and
    the x and y pairs; 1440 tetrahedra.
    """
    pitch, width, thickness, gap = 0.2, 0.1, 0.2, 0.4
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
