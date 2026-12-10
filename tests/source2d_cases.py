r"""Meshes of a disk in a square, for the sources of a 2D model.

A dielectric disk of radius :math:`a = 0.6` um about the origin in a
:math:`4 \times 4` um square (micrometres, the build's unit): areas ``disk``
and ``air``, outer lines ``outer`` (the whole boundary, a lateral
cross-section whose truncation is a `gfem.Absorbing` line). The ported
variant is :math:`10 \times 4` um, so that a beam travelling along :math:`y`
is negligible on its two straight line ports on the sides :math:`x = \pm 5`
(``port1`` on the left, ``port2`` on the right); ``outer`` stays on the top
and the bottom.

Each mesh is written once per module run to a temporary directory and kept
(``functools.cache``). gmsh is imported when a case is built, never at
import, so collecting a test file needs no gmsh. ``General.NumThreads`` is 1
and the size is the one the tests of the slab comparison were measured on.
"""

import functools
import tempfile
from pathlib import Path

#: The disk's radius, the square's half side and the mesh size, micrometres.
RADIUS, HALF, SIZE = 0.6, 2.0, 0.2
#: The tolerance of the geometric tests of a line's place, micrometres: gmsh
#: pads bounding boxes by 1e-7 um.
PAD = 1e-6


def _lines(ports):
    """The boundary lines of the square by name: ``{name: [tags]}``."""
    import gmsh

    groups = {"outer": [], "port1": [], "port2": []}
    for _, tag in gmsh.model.getEntities(1):
        x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(1, tag)
        on_edge = max(abs(x0), abs(x1), abs(y0), abs(y1)) > HALF - PAD
        if not on_edge:
            continue  # the disk's circle
        name = "outer"
        if ports and x1 - x0 < PAD:
            name = "port1" if x0 < 0 else "port2"
        groups[name].append(tag)
    return groups


def write(directory, *, ports=False):
    """Mesh the disk in the square into ``directory``; return the ``.msh`` path."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.MeshSizeMin", SIZE)
        gmsh.option.setNumber("Mesh.MeshSizeMax", SIZE)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.add("disk")
        occ = gmsh.model.occ
        half_x = 2.5 * HALF if ports else HALF
        square = occ.addRectangle(-half_x, -HALF, 0, 2 * half_x, 2 * HALF)
        disk = occ.addDisk(0, 0, 0, RADIUS, RADIUS)
        occ.fragment([(2, square)], [(2, disk)])
        occ.synchronize()
        inside, outside = [], []
        for _, tag in gmsh.model.getEntities(2):
            x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(2, tag)
            (
                inside
                if max(abs(x0), abs(x1), abs(y0), abs(y1)) < HALF - PAD
                else outside
            ).append(tag)
        gmsh.model.addPhysicalGroup(2, inside, name="disk")
        gmsh.model.addPhysicalGroup(2, outside, name="air")
        for name, tags in _lines(ports).items():
            if tags:
                gmsh.model.addPhysicalGroup(1, tags, name=name)
        gmsh.model.mesh.generate(2)
        path = Path(directory) / ("disk_ports.msh" if ports else "disk.msh")
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


@functools.cache
def _directory():
    return tempfile.mkdtemp(prefix="source2d_")


@functools.cache
def disk_in_square(*, ports=False):
    """The path of the disk-in-a-square mesh, with line ports when ``ports``."""
    return write(_directory(), ports=ports)


#: The outer circle of `disk_in_circle`: 12 um, 4.8 wavelengths at k a = 1.5
#: (a wavelength is 2 pi a / 1.5 = 2.51 um). The `gfem.Absorbing` line is
#: curvature-blind, so it reflects the scattered wave by an amount that
#: falls as 1/R: the widths of the disk are 2.3 % low at 5.5 um (2.2
#: wavelengths), 1.6 % at 8 um and 0.5 % at 12 um (measured, order 1 and 2
#: alike, and unchanged by the mesh size and the element order).
CIRCLE = 12.0
#: Mesh sizes of `disk_in_circle`, micrometres: the disk's circle (a straight
#: facet's sagitta is 0.09 % of the radius, and the polygon's area 0.1 %
#: short) and the rest (10 elements per free-space wavelength).
SIZE_DISK, SIZE_AIR = 0.05, 0.25


def write_circle(directory):
    """Mesh the disk in a circle into ``directory``; return the ``.msh`` path.

    Areas ``disk`` and ``air``, outer line ``outer``.
    """
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.MeshSizeMin", SIZE_DISK)
        gmsh.option.setNumber("Mesh.MeshSizeMax", SIZE_AIR)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.add("disk_circle")
        occ = gmsh.model.occ
        outer = occ.addDisk(0, 0, 0, CIRCLE, CIRCLE)
        disk = occ.addDisk(0, 0, 0, RADIUS, RADIUS)
        occ.fragment([(2, outer)], [(2, disk)])
        occ.synchronize()
        inside, outside, lines = [], [], []
        for _, tag in gmsh.model.getEntities(2):
            x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(2, tag)
            small = max(abs(x0), abs(x1), abs(y0), abs(y1)) < 2 * RADIUS
            (inside if small else outside).append(tag)
        for _, tag in gmsh.model.getEntities(1):
            x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(1, tag)
            if max(abs(x0), abs(x1), abs(y0), abs(y1)) > CIRCLE - PAD:
                lines.append(tag)
        gmsh.model.addPhysicalGroup(2, inside, name="disk")
        gmsh.model.addPhysicalGroup(2, outside, name="air")
        gmsh.model.addPhysicalGroup(1, lines, name="outer")
        # size field: fine on the disk's circle, growing to the air size
        circle = [t for _, t in gmsh.model.getEntities(1) if t not in lines]
        field = gmsh.model.mesh.field
        field.add("Distance", 1)
        field.setNumbers(1, "CurvesList", circle)
        field.setNumber(1, "Sampling", 100)
        field.add("Threshold", 2)
        field.setNumber(2, "InField", 1)
        field.setNumber(2, "SizeMin", SIZE_DISK)
        field.setNumber(2, "SizeMax", SIZE_AIR)
        field.setNumber(2, "DistMin", 0.1)
        field.setNumber(2, "DistMax", 0.8)
        field.setAsBackgroundMesh(2)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.model.mesh.generate(2)
        path = Path(directory) / "disk_circle.msh"
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


@functools.cache
def disk_in_circle():
    """The path of the disk-in-a-circle mesh (a circular outer line)."""
    return write_circle(_directory())


#: The width of the design strip of `disk_strip_ports`, micrometres.
STRIP = 0.6


def write_strip(directory):
    r"""Mesh the ported square with a design strip on port 1 into ``directory``.

    The :math:`10 \times 4` um ported square of `write`, with the strip
    :math:`-5 \le x \le -5 + 0.6`, :math:`|y| \le 1` um as area ``design``
    (its left side is part of the line ``port1``; it keeps off the absorbing
    lines, which an incident field refuses to meet a scatterer on), the disk
    and the rest of the air as ``disk`` and ``air``. Returns the ``.msh`` path.
    """
    import gmsh

    half_x = 2.5 * HALF
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.MeshSizeMin", SIZE)
        gmsh.option.setNumber("Mesh.MeshSizeMax", SIZE)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.add("disk_strip")
        occ = gmsh.model.occ
        square = occ.addRectangle(-half_x, -HALF, 0, 2 * half_x, 2 * HALF)
        disk = occ.addDisk(0, 0, 0, RADIUS, RADIUS)
        strip = occ.addRectangle(-half_x, -HALF / 2, 0, STRIP, HALF)
        occ.fragment([(2, square)], [(2, disk), (2, strip)])
        occ.synchronize()
        groups = {"disk": [], "design": [], "air": []}
        for _, tag in gmsh.model.getEntities(2):
            x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(2, tag)
            if x1 < -half_x + STRIP + PAD:
                groups["design"].append(tag)
            elif max(abs(x0), abs(x1), abs(y0), abs(y1)) < HALF - PAD:
                groups["disk"].append(tag)
            else:
                groups["air"].append(tag)
        lines = {"outer": [], "port1": [], "port2": []}
        for _, tag in gmsh.model.getEntities(1):
            x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(1, tag)
            if x1 - x0 < PAD and abs(x0) > half_x - PAD:
                lines["port1" if x0 < 0 else "port2"].append(tag)
            elif max(abs(y0), abs(y1)) > HALF - PAD and y1 - y0 < PAD:
                lines["outer"].append(tag)
        for name, tags in {**groups, **lines}.items():
            dim = 2 if name in groups else 1
            gmsh.model.addPhysicalGroup(dim, tags, name=name)
        gmsh.model.mesh.generate(2)
        path = Path(directory) / "disk_strip.msh"
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


@functools.cache
def disk_strip_ports():
    """The path of the ported mesh with a design strip at port 1."""
    return write_strip(_directory())
