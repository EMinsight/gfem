"""The elements a measurement's side selects: named volume regions or a predicate.

`gfem.power_flow` and `gfem.heat_flow` (and a heat-out trace) take a side
as volume region names or a predicate on the element centroids; this
module turns either into a per-tetrahedron mask.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from gfem._checks import host_values, is_traced

if TYPE_CHECKING:
    from gfem.mesh import Mesh

__all__ = ["SideSpec", "predicate_nodes", "require_predicate_nodes", "selection"]

#: A side: names, or a centroid predicate.
SideSpec = tuple[str, ...] | Callable[[np.ndarray], np.ndarray]


def predicate_nodes(nodes: Any, measurement: str) -> np.ndarray:
    """The node coordinates a predicate side is read on, as numbers (m).

    Raises:
        TypeError: The coordinates are computed inside `jax.jit` or
            `jax.vmap`, which have no values to read.
    """
    return host_values(
        nodes,
        f"{measurement}: a predicate on element centroids needs the node "
        "coordinates as numbers, but they are computed inside jax.jit or "
        "jax.vmap here: name the volume regions instead, or call "
        f"{measurement} outside jax.jit and jax.vmap (under jax.grad the "
        "predicate reads their values).",
    )


def require_predicate_nodes(side: SideSpec, nodes: Any, measurement: str) -> None:
    """Raise if ``side`` is a predicate and ``nodes`` have no values to read.

    For a measurement that fixes its elements from the imported mesh at trace
    time: a predicate there would select on other positions than the traced
    ones, so the staged or batched case is refused at the entry.

    Raises:
        TypeError: As `predicate_nodes`.
    """
    if callable(side) and is_traced(nodes):
        predicate_nodes(nodes, measurement)


def selection(
    mesh: Mesh,
    side: SideSpec,
    *,
    subject: str = "The side",
    measurement: str = "the measurement",
    refuse_surfaces: str | None = None,
) -> np.ndarray:
    """The selected tetrahedra (triangles on a 2D mesh): named volume regions or a centroid predicate.

    Args:
        mesh: The mesh.
        side: Volume region names, or ``inside(centroids) -> bool`` on the
            ``(n_tetrahedra, 3)`` element centroids.
        subject: How messages name the side (``"The side"``,
            ``"heat_flow's side"``).
        measurement: The measurement named in the message when the node
            coordinates have no values to read.
        refuse_surfaces: The measurement that refuses a surface name, named
            in its message; ``None`` when the caller has kept volume
            regions only.

    Raises:
        RegionNotFoundError: A named region does not exist.
        ValueError: A name is a surface (with ``refuse_surfaces``), or the
            predicate does not return one boolean per tetrahedron.
        TypeError: The side is a predicate and the node coordinates are
            computed inside `jax.jit` or `jax.vmap`.

    The predicate reads the values of the node coordinates, also while
    `jax.grad` traces them: the selected set is discrete, locally constant
    in the nodes, so a measurement's derivative at the set is the whole
    derivative.
    """
    cells = mesh.volume_elements
    n = len(cells)
    if callable(side):
        nodes = predicate_nodes(mesh.nodes, measurement)
        centroids = nodes[cells].mean(axis=1)
        out = np.asarray(side(centroids))
        if out.dtype != bool or out.shape != (n,):
            # the 2D mesh's elements are triangles, centroids (n, 2)
            kind, cname = (
                ("tetrahedron", "tetrahedra")
                if mesh.dim == 3
                else ("triangle", "triangles")
            )
            raise ValueError(
                f"{subject} predicate must return one boolean per {kind} "
                f"({n},) from the (n_{cname}, {centroids.shape[1]}) element "
                f"centroids, got an array of {out.dtype} of shape {out.shape}."
            )
        return out
    out = np.zeros(n, bool)
    for name in side:
        if refuse_surfaces is not None and mesh.region(name).dim != mesh.dim:
            raise ValueError(
                f"{name!r} is a surface region; {refuse_surfaces}'s side is a set "
                "of elements: volume regions, or a predicate on element centroids."
            )
        out[mesh.elements(name)] = True
    return out
