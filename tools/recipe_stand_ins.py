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
