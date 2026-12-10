"""Structured 2D capacitor meshes written as gmsh files, with no gmsh needed.

`write_plate` is a two-layer parallel plate (rectangles of right triangles);
`write_coax` is a coaxial line of polar rings with straight chords, its
centre a hole or a metal area. Both are deterministic, so every platform
reads the same nodes.
"""

import math
from pathlib import Path


def _write(path: Path, nodes, areas, lines) -> Path:
    """A msh 2.2 file from nodes, ``{name: triangles}`` and ``{name: segments}``.

    Node numbers in the triangles and segments are 0-based.
    """
    names = [(2, i, n) for i, n in enumerate(areas, start=1)]
    names += [(1, i, n) for i, n in enumerate(lines, start=len(areas) + 1)]
    elements = []
    for dim, tag, name in names:
        for cell in (areas if dim == 2 else lines)[name]:
            kind = 2 if dim == 2 else 1
            elements.append(
                f"{kind} 2 {tag} {tag} " + " ".join(str(i + 1) for i in cell)
            )
    text = [
        "$MeshFormat",
        "2.2 0 8",
        "$EndMeshFormat",
        "$PhysicalNames",
        str(len(names)),
        *(f'{dim} {tag} "{name}"' for dim, tag, name in names),
        "$EndPhysicalNames",
        "$Nodes",
        str(len(nodes)),
        *(f"{i} {x!r} {y!r} 0" for i, (x, y) in enumerate(nodes, start=1)),
        "$EndNodes",
        "$Elements",
        str(len(elements)),
        *(f"{i} {e}" for i, e in enumerate(elements, start=1)),
        "$EndElements",
        "",
    ]
    path.write_text("\n".join(text), encoding="utf-8")
    return path


def write_plate(
    path: Path,
    width: float = 4.0,
    thicknesses: tuple[float, ...] = (0.5, 0.25),
    *,
    nx: int = 3,
    ny: int = 2,
) -> Path:
    """A parallel plate of stacked layers, ``nx`` by ``ny`` cells per layer.

    The areas are ``"layer0"`` (at the bottom), ``"layer1"``, ...; the
    lines are ``"bottom"`` (y = 0), ``"top"`` and ``"sides"``. Lengths are in
    the unit the caller reads the file in.
    """
    xs = [width * i / nx for i in range(nx + 1)]
    ys = [0.0]
    for t in thicknesses:
        ys += [ys[-1] + t * j / ny for j in range(1, ny + 1)]
    ncol = nx + 1
    nodes = [(x, y) for y in ys for x in xs]
    areas = {f"layer{k}": [] for k in range(len(thicknesses))}
    for k in range(len(thicknesses)):
        for row in range(k * ny, (k + 1) * ny):
            for i in range(nx):
                a = row * ncol + i
                b, c, d = a + 1, a + 1 + ncol, a + ncol
                areas[f"layer{k}"] += [(a, b, c), (a, c, d)]
    top = (len(ys) - 1) * ncol
    sides = [
        (r * ncol + e, (r + 1) * ncol + e) for e in (0, nx) for r in range(len(ys) - 1)
    ]
    lines = {
        "bottom": [(i, i + 1) for i in range(nx)],
        "top": [(top + i, top + i + 1) for i in range(nx)],
        "sides": sides,
    }
    return _write(path, nodes, areas, lines)


def write_coax(
    path: Path,
    a: float,
    b: float,
    n_r: int,
    n_theta: int,
    *,
    inner: str = "hole",
    layers: tuple[tuple[str, float], ...] | None = None,
) -> Path:
    """A coaxial section of polar rings between radii ``a`` and ``b``.

    ``layers`` lists ``(name, outer radius)`` outwards from ``a``, the last
    radius being ``b`` (default: one area ``"d1"``). Each layer has ``n_r``
    rings of cells and every ring ``n_theta`` points, joined by straight
    chords. The lines are ``"inner"`` (r = a) and ``"outer"`` (r = b).
    ``inner="hole"`` leaves the disk r < a out of the mesh; ``"area"`` meshes
    it as the area ``"metal"``, from a centre node.
    """
    layers = (("d1", b),) if layers is None else layers
    radii = [a]
    for _, outer in layers:
        r0 = radii[-1]
        radii += [r0 + (outer - r0) * k / n_r for k in range(1, n_r + 1)]

    def ring(r: float, shift: float = 0.0):
        return [
            (
                r * math.cos(2 * math.pi * j / n_theta + shift),
                r * math.sin(2 * math.pi * j / n_theta + shift),
            )
            for j in range(n_theta)
        ]

    nodes: list[tuple[float, float]] = []
    areas: dict[str, list] = {}
    first: list[int] = []  # node offset of each ring from r = a outwards
    if inner == "area":
        nodes.append((0.0, 0.0))
        starts = []
        for k in range(1, n_r):
            starts.append(len(nodes))
            nodes += ring(a * k / n_r)
        starts.append(len(nodes))  # the ring r = a, shared with the dielectric
        metal = [(0, 1 + j, 1 + (j + 1) % n_theta) for j in range(n_theta)]
        for k in range(len(starts) - 1):
            metal += _band(starts[k], starts[k + 1], n_theta)
        areas["metal"] = metal
        first.append(starts[-1])
        nodes += ring(radii[0])
    else:
        first.append(len(nodes))
        nodes += ring(radii[0])
    for r in radii[1:]:
        first.append(len(nodes))
        nodes += ring(r)
    for k, (name, _) in enumerate(layers):
        cells = []
        for i in range(k * n_r, (k + 1) * n_r):
            cells += _band(first[i], first[i + 1], n_theta)
        areas[name] = cells
    lines = {
        "inner": [(first[0] + j, first[0] + (j + 1) % n_theta) for j in range(n_theta)],
        "outer": [
            (first[-1] + j, first[-1] + (j + 1) % n_theta) for j in range(n_theta)
        ],
    }
    return _write(path, nodes, areas, lines)


def _band(r0: int, r1: int, n: int) -> list[tuple[int, int, int]]:
    """Two triangles per cell between the rings that start at nodes r0 and r1."""
    cells = []
    for j in range(n):
        k = (j + 1) % n
        cells += [(r0 + j, r1 + j, r1 + k), (r0 + j, r1 + k, r0 + k)]
    return cells
