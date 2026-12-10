r"""Meshes of a disk for the line dipoles of a 2D model.

A homogeneous disk of radius ``radius`` (micrometres, the build's unit), area
``disk`` and outer circle ``outer`` (the truncation, a `gfem.Absorbing`
line). The mesh is written once per module run and kept; gmsh is imported when
a case is built, never at import.
"""

import functools
import tempfile
from pathlib import Path


@functools.cache
def _directory():
    return tempfile.mkdtemp(prefix="dipole2d_")


@functools.cache
def disk(radius, size):
    """The path of a disk mesh of ``radius`` and element size ``size``, um."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.add("disk")
        tag = gmsh.model.occ.addDisk(0, 0, 0, radius, radius)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(2, [tag], name="disk")
        circle = [t for _, t in gmsh.model.getEntities(1)]
        gmsh.model.addPhysicalGroup(1, circle, name="outer")
        gmsh.model.mesh.generate(2)
        path = Path(_directory()) / f"disk_{radius}_{size}.msh"
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path
