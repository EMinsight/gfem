"""A structured-triangle rectangle as a gmsh file: a 2D mesh with no gmsh run."""

from pathlib import Path


def write_rect(
    path: Path | str,
    a: float,
    b: float,
    nx: int,
    ny: int,
    *,
    mirror: bool = False,
    half: bool = False,
) -> Path:
    """The rectangle ``a`` x ``b`` as a gmsh msh 2.2 ASCII file, ``nx`` x ``ny`` cells.

    With ``mirror`` the right half of the cells is the mirror image of the
    left one about ``x = a / 2`` (diagonals included), so the full mesh and
    its half carry the same discretization. With ``half`` only the left half
    is written (``nx / 2`` columns, ``x`` up to ``a / 2``): its "east" line is
    the plane ``x = a / 2`` and there is no "right" area. Both default to the
    plain rectangle, bit for bit.

    Areas "left" (``x < a / 2``) and "right" (``nx`` is even); lines "bottom",
    "east", "top" and "west", each segment oriented anticlockwise. The
    diagonals alternate, so the mesh has no preferred direction. Coordinates
    are in the file's unit (read it with ``length_unit``).
    """
    if half:
        # the cells left of x = a / 2: the same grid, cut at its middle column
        nx, a = nx // 2, a / 2
        mirror = False
    nodes = [(i * a / nx, j * b / ny) for j in range(ny + 1) for i in range(nx + 1)]

    def nid(i: int, j: int) -> int:
        return j * (nx + 1) + i + 1

    def reflected(n: int) -> int:
        j, i = divmod(n - 1, nx + 1)
        return nid(nx - i, j)

    tris = []
    for j in range(ny):
        for i in range(nx):
            tag = 1 if (half or i < nx // 2) else 2
            if mirror and i >= nx // 2:
                # the image of cell nx - 1 - i, nodes reflected and the order
                # reversed to stay anticlockwise
                n00, n10, n11, n01 = (
                    nid(nx - 1 - i, j),
                    nid(nx - i, j),
                    nid(nx - i, j + 1),
                    nid(nx - 1 - i, j + 1),
                )
                if (nx - 1 - i + j) % 2:
                    parts = [(n00, n10, n11), (n00, n11, n01)]
                else:
                    parts = [(n00, n10, n01), (n10, n11, n01)]
                for t in parts:
                    r = [reflected(n) for n in t]
                    tris.append((tag, (r[0], r[2], r[1])))
                continue
            n00, n10, n11, n01 = (
                nid(i, j),
                nid(i + 1, j),
                nid(i + 1, j + 1),
                nid(i, j + 1),
            )
            if (i + j) % 2:
                tris += [(tag, (n00, n10, n11)), (tag, (n00, n11, n01))]
            else:
                tris += [(tag, (n00, n10, n01)), (tag, (n10, n11, n01))]
    lines = [(11, (nid(i, 0), nid(i + 1, 0))) for i in range(nx)]
    lines += [(12, (nid(nx, j), nid(nx, j + 1))) for j in range(ny)]
    lines += [(13, (nid(i + 1, ny), nid(i, ny))) for i in range(nx)]
    lines += [(14, (nid(0, j + 1), nid(0, j))) for j in range(ny)]
    names = {
        (2, 1): "left",
        **({} if half else {(2, 2): "right"}),
        (1, 11): "bottom",
        (1, 12): "east",
        (1, 13): "top",
        (1, 14): "west",
    }
    els = [f"2 2 {t} {t} {' '.join(map(str, c))}" for t, c in tris]
    els += [f"1 2 {t} {t} {' '.join(map(str, c))}" for t, c in lines]
    text = [
        "$MeshFormat",
        "2.2 0 8",
        "$EndMeshFormat",
        "$PhysicalNames",
        str(len(names)),
        *(f'{d} {t} "{n}"' for (d, t), n in names.items()),
        "$EndPhysicalNames",
        "$Nodes",
        str(len(nodes)),
        *(f"{i} {x} {y} 0" for i, (x, y) in enumerate(nodes, 1)),
        "$EndNodes",
        "$Elements",
        str(len(els)),
        *(f"{i} {e}" for i, e in enumerate(els, 1)),
        "$EndElements",
        "",
    ]
    path = Path(path)
    path.write_text("\n".join(text), encoding="utf-8")
    return path
