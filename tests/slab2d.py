"""A structured triangle mesh of a symmetric slab crossed by line ports, no gmsh."""

from pathlib import Path

import numpy as np

NAMES = [
    (2, 1, "core"),
    (2, 2, "clad"),
    (1, 3, "outer"),
    (1, 4, "port1"),
    (1, 5, "port2"),
]


def write_slab(  # noqa: PLR0912
    path: Path,
    thick: float,
    clear: float,
    *,
    h_core: float,
    h_clad: float,
    length: float = 0.2,
    n_x: int = 2,
    split_core: bool = False,
    mirror: bool = False,
    half: bool = False,
    mirror_x: bool = False,
    half_x: bool = False,
) -> Path:
    """A slab of thickness ``thick`` ("core") in "clad" to ``clear`` beyond each face.

    Cells are at most ``h_core`` in the core and ``h_clad`` outside; lengths in um.
    Line "port1" is at $x = 0$, "port2" at $x$ = ``length``, "outer" runs along
    $y = \\pm Y$. A gmsh msh 2.2 ASCII file. ``n_x`` is the number of cell
    columns along $x$; with ``split_core`` the core is three regions,
    "core_left", "core_mid" and "core_right": the first and last quarter of the
    columns and the half between.

    With ``mirror`` the diagonals above $y = 0$ are the reflections of those below,
    so the mesh is invariant under $y \\to -y$. With ``half`` only the part
    $y \\le 0$ is written (the line $y = 0$ has no name, and "outer" is $y = -Y$
    only).

    ``mirror_x`` and ``half_x`` do the same for the reflection $x \\to$
    ``length`` $- x$ (``n_x`` even): the cells beyond the middle column have the
    reflected diagonals, and with ``half_x`` only the columns up to
    $x$ = ``length`` / 2 are written, so "port2" is absent and the middle line
    has no name.
    """
    core_half = thick / 2
    n_core = max(1, int(np.ceil(core_half / h_core - 1e-9)))
    n_clad = max(1, int(np.ceil(clear / h_clad - 1e-9)))
    up = np.concatenate(
        [
            np.linspace(0, core_half, n_core + 1),
            core_half + np.linspace(0, clear, n_clad + 1)[1:],
        ]
    )
    ys = np.concatenate([-up[::-1], up[1:]])
    if half:
        ys = ys[ys <= 1e-12 * ys.max()]
    xs = np.linspace(0, length, n_x + 1)
    if n_x == 2:
        xs = np.array([0.0, length / 2, length])
    if half_x:
        xs = xs[xs <= length / 2 * (1 + 1e-12)]
    ny = len(ys)

    def node(i, j):
        return 1 + i * ny + j

    nodes = [(node(i, j), x, y) for i, x in enumerate(xs) for j, y in enumerate(ys)]
    elements = []
    for i in range(len(xs) - 1):
        for j in range(ny - 1):
            tag = 1 if abs(0.5 * (ys[j] + ys[j + 1])) < core_half else 2
            if split_core and tag == 1:
                # left, middle and right quarters-half-quarters of the core
                tag = 6 if i < n_x // 4 else 7 if i >= n_x - n_x // 4 else 8
            a, b, c, d = node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)
            # a reflection through y = 0 or x = length / 2 turns a cell's diagonal
            # into the other one; both reflections turn it back
            flipped = (mirror and ys[j] + ys[j + 1] > 0) != (
                mirror_x and xs[i] + xs[i + 1] > length
            )
            if flipped:
                elements += [(2, tag, (a, b, d)), (2, tag, (b, c, d))]
            else:
                elements += [(2, tag, (a, b, c)), (2, tag, (a, c, d))]
    for j in range(ny - 1):
        elements.append((1, 4, (node(0, j), node(0, j + 1))))
        if not half_x:
            elements.append((1, 5, (node(len(xs) - 1, j + 1), node(len(xs) - 1, j))))
    for i in range(len(xs) - 1):
        elements.append((1, 3, (node(i + 1, 0), node(i, 0))))
        if not half:
            elements.append((1, 3, (node(i, ny - 1), node(i + 1, ny - 1))))
    text = [
        "$MeshFormat",
        "2.2 0 8",
        "$EndMeshFormat",
        "$PhysicalNames",
        str(len(NAMES)),
    ]
    names = NAMES
    if split_core:
        names = [n for n in NAMES if n[2] != "core"]
        names += [(2, 6, "core_left"), (2, 7, "core_right"), (2, 8, "core_mid")]
    text = [*text[:4], str(len(names))]
    text += [f'{dim} {tag} "{name}"' for dim, tag, name in names]
    text += ["$EndPhysicalNames", "$Nodes", str(len(nodes))]
    text += [f"{k} {float(x)!r} {float(y)!r} 0" for k, x, y in nodes]
    text += ["$EndNodes", "$Elements", str(len(elements))]
    for e, (dim, tag, conn) in enumerate(elements, start=1):
        kind = 2 if dim == 2 else 1
        text.append(f"{e} {kind} 2 {tag} {tag} " + " ".join(map(str, conn)))
    text += ["$EndElements", ""]
    path.write_text("\n".join(text))
    return path
