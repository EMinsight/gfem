"""Build the meshes of the 3D band-pass filter (no gmsh needed).

Usage: python tools/bandpass3d_mesh.py OUTDIR --h H [--full] [--box-x X]
[--box-y Y]

The stack is the 3D bend's (tools/bend3d_mesh.py): a 0.5 x 0.22 um Si strip
in SiO2 with 1.0 um of oxide above and below it (|z| <= 1.11 um). The strip
runs straight along x and is cut by a design volume 5 um long and 2.5 um wide
(|x| < 2.5, |y| < 1.25, through the core height |z| < 0.11). The box is
x in [-3.5, 3.5] and y in [-2.25, 2.25] by default.

The default is the quarter model y >= 0, z >= 0: the strip, the stack and a
design mirrored about y = 0 are symmetric under y -> -y and z -> -z, and the
TE0 mode is even under both (E_y even in y and z). The surface "ywall"
(y = 0) takes ``PEC`` (the tangential E_x, E_z of a y-even TE field vanish
there) and "mirror" (z = 0) takes ``PMC``. ``--full`` keeps the whole box.

Volumes: "design", "core" (|y| < 0.25, |z| < 0.11, outside the design) and
"cladding". Surfaces: "port1" (x = -box_x, |y| < 1.75, the full height),
"port2" (x = +box_x, the same window), "outer" (every other box face, top and
bottom included), and on the quarter model "ywall" and "mirror".

The grid: in-plane lines at the core edge, the design edge, the port window
and the box, each segment cut into ceil(L / h) equal cells; in z the bend's
graded grid (`bend3d_mesh.z_edges`).
"""

import argparse
from pathlib import Path

import bend3d_mesh as bm
import structured_meshes as sm

CORE_W, CORE_T = bm.CORE_W, bm.CORE_T  # um
DESIGN_X, DESIGN_Y = 2.5, 1.25  # half-sizes of the design volume (um)
PORT = 1.75  # half-width of the port window (um)
BOX_X, BOX_Y = 3.5, 2.25  # half-sizes of the box (um)
Z_TOP = bm.Z_TOP


def bandpass3d(h, *, quarter=True, box_x=BOX_X, box_y=BOX_Y):
    """The filter mesh, as `structured_meshes.structured` returns it.

    Args:
        h: The in-plane cell size (um).
        quarter: Keep y >= 0 and z >= 0, with "ywall" at y = 0 and "mirror"
            at z = 0.
        box_x, box_y: The half-sizes of the box (um).
    """
    xl = {DESIGN_X, box_x}
    yl = {CORE_W / 2, DESIGN_Y, PORT, box_y}
    x = bm.axis({-v for v in xl} | xl, h)
    y = bm.axis({0.0} | yl, h) if quarter else bm.axis({-v for v in yl} | yl, h)
    z = bm.z_edges(h, half=quarter)
    eps = 1e-9
    zc = CORE_T / 2

    def volume(c):
        x, y, z = c
        if abs(z) >= zc:
            return "cladding"
        if abs(x) < DESIGN_X and abs(y) < DESIGN_Y:
            return "design"
        if abs(y) < CORE_W / 2:
            return "core"
        return "cladding"

    def surface(c):  # noqa: PLR0911
        x, y, z = c
        if quarter and abs(z) < eps:
            return "mirror"
        if quarter and abs(y) < eps:
            return "ywall"
        if abs(abs(z) - Z_TOP) < eps:
            return "outer"
        if abs(x + box_x) < eps:
            return "port1" if abs(y) < PORT else "outer"
        if abs(x - box_x) < eps:
            return "port2" if abs(y) < PORT else "outer"
        if abs(abs(y) - box_y) < eps:
            return "outer"
        if abs(x) < box_x - eps and abs(y) < box_y - eps and abs(z) < Z_TOP - eps:
            return ""  # the region interfaces carry no boundary
        raise ValueError(f"unclassified exterior face at {c}")

    if quarter:
        # built on z in [-1.11, 0] and reflected, as the bend's half model
        return sm.structured(
            (x, y, -z[::-1]), volume, surface, lambda p: p * [1.0, 1.0, -1.0]
        )
    return sm.structured((x, y, z), volume, surface, mirror=(False, False, True))


def mesh_name(h, *, quarter=True, box_x=BOX_X, box_y=BOX_Y):
    """The file name of a `bandpass3d` mesh, e.g. ``bandpass3d_h0.07_quarter.msh``."""
    name = f"bandpass3d_h{h:g}_{'quarter' if quarter else 'full'}"
    name += "" if (box_x, box_y) == (BOX_X, BOX_Y) else f"_box{box_x:g}x{box_y:g}"
    return name + ".msh"


def main(argv=None):
    """Write one `bandpass3d` mesh into OUTDIR and print its path."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("outdir", type=Path, help="the directory to write into")
    parser.add_argument("--h", type=float, required=True, help="in-plane cell (um)")
    parser.add_argument("--full", action="store_true", help="the whole box")
    parser.add_argument("--box-x", type=float, default=BOX_X, help="half-length (um)")
    parser.add_argument("--box-y", type=float, default=BOX_Y, help="half-width (um)")
    args = parser.parse_args(argv)
    opts = dict(quarter=not args.full, box_x=args.box_x, box_y=args.box_y)
    args.outdir.mkdir(parents=True, exist_ok=True)
    path = sm.write_msh22(
        args.outdir / mesh_name(args.h, **opts), bandpass3d(args.h, **opts)
    )
    print(path)
    return path


if __name__ == "__main__":
    main()
