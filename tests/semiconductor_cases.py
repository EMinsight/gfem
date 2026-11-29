"""Strip sections for drift-diffusion tests: one element across, graded along x.

A strip is a row of cells, each a quadrilateral split into two right triangles,
written as a gmsh msh 2.2 file without gmsh. The nodes are graded along $x$
(fine at the junction or interface lines, coarse far from them); regions are
intervals of $x$ and the two ends are named contact lines. Every cell is one
element across, so the front triangles of the slab section carry the 1D device.
"""

import functools
import importlib.util
from pathlib import Path

import numpy as np
import scipy.constants as sc

import gfem

#: The contact lines at the ends of a strip, left and right.
CONTACTS = ("anode", "cathode")


def graded(centers, *, fine, coarse, ratio, lo, hi):
    """Nodes (um) on ``[lo, hi]``: ``fine`` at ``centers``, growing by ``ratio``.

    The spacing at a point is ``min(coarse, fine * ratio ** (n))`` with ``n`` the
    number of cells already placed away from the nearest center, so the mesh is
    fine around every center and each cell is at most ``ratio`` times its
    neighbour (up to the final cell). The centers themselves are nodes.
    """
    nodes = {float(lo), float(hi), *(float(c) for c in centers)}
    for c in centers:
        for sign, edge in ((1.0, hi), (-1.0, lo)):
            x, h = float(c), float(fine)
            while True:
                x += sign * h
                if sign * (edge - x) <= 0.5 * h:
                    break
                nodes.add(round(x, 12))
                h = min(coarse, h * ratio)
    ordered = np.array(sorted(nodes))
    # drop nodes closer than a tenth of the fine spacing (where two ramps meet)
    keep = [ordered[0]]
    for x in ordered[1:]:
        if x - keep[-1] > 0.1 * fine:
            keep.append(x)
    keep[-1] = float(hi)
    return np.array(keep)


def write_strip(
    path: Path, xs, regions, *, width: float = 0.05, sheet: float | None = None
) -> Path:
    """A strip over the nodes ``xs`` (um) of height ``width`` (um), as a msh 2.2 file.

    ``regions`` is a list of ``(name, x_min, x_max)``: a cell belongs to the region
    holding its midpoint. Lines ``"anode"`` (at ``xs[0]``) and ``"cathode"`` (at
    ``xs[-1]``) are the two ends. The triangles split each cell along the
    diagonal from its lower left to its upper right corner, so every angle is at
    most a right angle. ``sheet`` (a node of ``xs``) adds the interior line
    ``"sheet"`` there, for a boundary the solve never reads.
    """
    xs = np.asarray(xs, dtype=float)
    n = len(xs)

    def bottom(i):
        return 1 + i

    def top(i):
        return 1 + n + i

    nodes = [(bottom(i), x, 0.0) for i, x in enumerate(xs)]
    nodes += [(top(i), x, width) for i, x in enumerate(xs)]
    tags = {name: tag for tag, (name, _, _) in enumerate(regions, start=1)}
    elements = []
    for i in range(n - 1):
        mid = 0.5 * (xs[i] + xs[i + 1])
        name = next(r for r, lo, hi in regions if lo <= mid <= hi)
        tag = tags[name]
        a, b, c, d = bottom(i), bottom(i + 1), top(i + 1), top(i)
        elements += [(2, tag, (a, b, c)), (2, tag, (a, c, d))]
    line_tag = len(regions) + 1
    elements.append((1, line_tag, (bottom(0), top(0))))
    elements.append((1, line_tag + 1, (bottom(n - 1), top(n - 1))))
    names = [(2, tag, name) for name, tag in tags.items()]
    names += [(1, line_tag, CONTACTS[0]), (1, line_tag + 1, CONTACTS[1])]
    if sheet is not None:
        k = int(np.argmin(abs(xs - sheet)))
        elements.append((1, line_tag + 2, (bottom(k), top(k))))
        names.append((1, line_tag + 2, "sheet"))
    text = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames"]
    text += [str(len(names))]
    text += [f'{dim} {tag} "{name}"' for dim, tag, name in names]
    text += ["$EndPhysicalNames", "$Nodes", str(len(nodes))]
    text += [f"{k} {float(x)!r} {float(y)!r} 0" for k, x, y in nodes]
    text += ["$EndNodes", "$Elements", str(len(elements))]
    for e, (dim, tag, conn) in enumerate(elements, start=1):
        kind = 2 if dim == 2 else 1
        text.append(f"{e} {kind} 2 {tag} {tag} " + " ".join(map(str, conn)))
    text += ["$EndElements", ""]
    path.write_text("\n".join(text), encoding="utf-8")
    return path


#: The rib section of the plasma-dispersion recipe and its optical constants.
N_SI, N_OX = 3.4777, 1.444
LAMBDA = 1.55e-6
FREQUENCY = sc.c / LAMBDA
RIB_DOPING = 5e23


@functools.cache
def _rib_module():
    """The recipe's netgen section builder, loaded by path."""
    path = Path(__file__).parents[1] / "docs" / "recipes" / "pn_rib_section.py"
    spec = importlib.util.spec_from_file_location("pn_rib_section", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rib_mesh(h_junction, **lengths):
    """The PN rib section meshed at ``h_junction`` (m) within ``band`` of the junction.

    ``lengths`` are the recipe's other keyword lengths (``band``,
    ``h_silicon``, ``half_width``, ...), in m.
    """
    return _rib_module().pn_rib_section(h_junction, **lengths)


def rib_electrical(mesh, contacts=("anode", "cathode")):
    """The electrical model of a rib mesh: silicon rib and slab, oxide excluded."""
    si = gfem.materials.silicon_static(lifetimes=(1e-6, 1e-6))
    oxide = gfem.Material(eps_r=3.9)
    return gfem.Model(
        mesh,
        materials={"rib": si, "slab": si, "box": oxide, "clad": oxide},
        boundaries=[gfem.Ohmic(name) for name in contacts],
        excluded={"semiconductor": ["box", "clad"]},
    )


def rib_doping():
    """Acceptors left of the junction and donors right of it."""
    return [
        gfem.Doping.uniform(
            ["rib", "slab"],
            dopant="acceptor",
            density=RIB_DOPING,
            window=((None, 0.0), None),
        ),
        gfem.Doping.uniform(
            ["rib", "slab"],
            dopant="donor",
            density=RIB_DOPING,
            window=((0.0, None), None),
        ),
    ]


def rib_optical(mesh, **core):
    """The carrier-free optical model of a rib mesh, a wave port ``"wg"``."""
    silicon = gfem.Material(eps_r=N_SI**2, **core)
    oxide = gfem.Material(eps_r=N_OX**2)
    return gfem.Model(
        mesh,
        materials={"rib": silicon, "slab": silicon, "box": oxide, "clad": oxide},
        ports=[gfem.WavePort("wg", "front")],
    )
