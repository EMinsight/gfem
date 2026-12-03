"""The topology of `gfem.power_flow` on a 2D mesh: triangles, segments, H1 DOFs.

The residual identity is the 3D one (`gfem._engine.power_flow`), read on the
scalar field of a 2D driven solve. H1 DOFs sit on vertices, edges and cells, so
two triangles couple exactly when they share a vertex:

- the layer is the outside triangles of the field's support that share a vertex
  with the selected ones, the rim the selected triangles that share a vertex
  with the outside;
- a line segment's term belongs to the selected side only when every
  solve-domain triangle beside it is selected, so the faces the power reads are
  the segments owned by the outside that touch a vertex of the selected
  triangles;
- the test function is the field on every DOF of the rim triangles (vertex,
  edge and cell DOFs); there are no periodic pairs on a 2D mesh to tie.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import ngsolve as ngs
import numpy as np

from gfem._boundaries import surfaces_of
from gfem._engine.mesh import inverse_order

if TYPE_CHECKING:
    from gfem._engine.driven import DrivenOperator
    from gfem.mesh import Mesh
    from gfem.model import Model

__all__ = ["check_ports", "dofs", "sets"]


def sets(
    mesh: Mesh, inside: np.ndarray, support: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ``(layer, rim, faces)`` masks of the selected triangles ``inside``.

    ``inside`` is within ``support``, the field's triangles.
    """
    cells = mesh.volume_elements
    outside = support & ~inside
    closure = np.unique(cells[inside])
    layer = outside & np.isin(cells, closure).any(axis=1)
    rim = inside & np.isin(cells, np.unique(cells[outside])).any(axis=1)
    return layer, rim, _outside_segments(mesh, inside, support, closure)


def _outside_segments(
    mesh: Mesh, inside: np.ndarray, support: np.ndarray, closure: np.ndarray
) -> np.ndarray:
    """Segments whose terms belong to the outside and touch a selected vertex.

    A segment term belongs to the selected side only when every solve-domain
    triangle beside it is selected.
    """
    topology = mesh._topology  # noqa: SLF001
    nb = topology.surface_neighbours
    cell = np.maximum(nb, 0)
    beside = (nb >= 0) & support[cell]
    owned = beside.any(axis=1) & ~(~beside | inside[cell]).all(axis=1)
    touching = np.isin(topology.surface_elements, closure).any(axis=1)
    return owned & touching


def check_ports(model: Model, faces: np.ndarray) -> None:
    """Raise if a segment the power reads lies on a line port.

    Raises:
        ValueError: The surface is within one element of a port.
    """
    mesh = model.mesh
    for port in model.ports:
        for name in surfaces_of(port):
            if faces[mesh.elements(name)].any():
                raise ValueError(
                    f"The surface of this side is within one element of port "
                    f"{port.name!r}'s surface {name!r}: power_flow cannot "
                    "count a port's excitation. Move the surface at least one "
                    "element away from the port, or put the port's elements "
                    "inside the side."
                )


def dofs(op: DrivenOperator, elements: np.ndarray) -> np.ndarray:
    """Every DOF of the given gfem triangles (vertices, edges and cells)."""
    space = op.space
    ngs_index = inverse_order(op.built.cell_order, len(elements))
    out = np.zeros(space.ndof, bool)
    for t in ngs_index[np.flatnonzero(elements)]:
        if t < 0:
            continue
        nrs = np.asarray(space.GetDofNrs(ngs.ElementId(ngs.VOL, int(t))), np.int64)
        out[nrs[nrs >= 0]] = True
    return out
