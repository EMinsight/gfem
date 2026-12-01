"""The mesh the page builds, seen from above and coloured by region."""

SECTION = "Read it and check the names"


def compute(ns):
    """The triangles of the top plate's face, with the region of the cell below.

    The top face is the plane $z = 1$ mm, which every cell of the line touches
    at most once, so the triangles are the surface edges of the mesh there.
    """
    import numpy as np
    from gfem_recipe_figures import boundary

    mesh = ns["mesh"]
    nodes = np.asarray(mesh.nodes)
    tets = np.asarray(mesh.tetrahedra)
    top = float(nodes[:, 2].max())
    data = {"regions": np.array(mesh.volumes)}
    for name in mesh.volumes:
        points, triangles = boundary(nodes, tets, np.asarray(mesh.elements(name)))
        # Metres: the face is at z = 1e-3 and its nodes are there to the round-off of
        # float64 (1e-19 m); the next layer of nodes is a good part of the plate's
        # 1 mm below. 1 nm is a millionth of the plate: far above the one, far below
        # the other.
        flat = np.all(np.abs(points[triangles][:, :, 2] - top) < 1e-9, axis=1)
        data[f"points_{name}"] = points[:, :2] * 1e3  # mm
        data[f"triangles_{name}"] = triangles[flat]
    return data


def draw(data, save):
    """The top face's triangles, one colour per region, with the edges drawn."""
    from gfem_recipe_figures import new_figure
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch

    fig = new_figure(1.9)
    ax = fig.subplots()
    patches = []
    for number, name in enumerate(str(r) for r in data["regions"]):
        points, triangles = data[f"points_{name}"], data[f"triangles_{name}"]
        colour = f"C{number}"
        ax.add_collection(
            PolyCollection(
                points[triangles],
                facecolors=colour,
                edgecolors="#262626",
                linewidths=0.3,
            )
        )
        patches.append(Patch(facecolor=colour, edgecolor="#262626", label=name))
    ax.set_xlim(0.0, 40.0)
    ax.set_ylim(0.0, 6.0)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ (mm)")
    ax.set_ylabel("$y$ (mm)")
    ax.grid(visible=False)
    ax.legend(
        handles=patches,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
    )
    save(
        fig,
        alt=(
            "Top face of the meshed line, 40 mm by 6 mm, as triangles with their "
            "edges: the middle 20 mm is the design region and the two 10 mm ends "
            "the feed region"
        ),
    )
