"""The field in the ceramic line at 5 GHz."""

SECTION = "S-parameters over a band"

FREQUENCY = 5e9  # Hz, a transmission peak of the line (|S21| = 0.90)


def compute(ns):
    """$|E|$ on the mid-plane between the plates, and the ceramic's outline."""
    import numpy as np
    from gfem_recipe_figures import boundary, grid

    import gfem

    solved = gfem.solve(
        ns["model"],
        gfem.Driven(frequency=FREQUENCY, excite="p1", keep_fields=True),
    )
    x = np.linspace(0.0, 40e-3, 161)
    y = np.linspace(0.0, 6e-3, 25)
    points, shape = grid(x=x, y=y, z=0.5e-3)
    field = np.asarray(solved.e_field(FREQUENCY, excite="p1").at(points))
    mesh = ns["mesh"]
    nodes, triangles = boundary(
        mesh.nodes, mesh.tetrahedra, np.asarray(mesh.tetrahedron_tags) == 2
    )
    return {
        "e_mid": np.linalg.norm(field, axis=1).reshape(shape),
        "ceramic_nodes": nodes,
        "ceramic_triangles": triangles,
    }


def draw(data, save):
    """The field's magnitude on a plane through the ceramic, drawn in 3D."""
    import pyvista as pv
    from gfem_recipe_figures import plane, surface

    view = pv.Plotter(off_screen=True)
    plane(
        view,
        (0.0, 0.0, 0.5e-3),
        ((40e-3, 0.0, 0.0), (0.0, 6e-3, 0.0)),
        data["e_mid"],
        "magnitude",
        label="|E| (V/m)",
    )
    surface(view, data["ceramic_nodes"], data["ceramic_triangles"], opacity=0.25)
    view.set_scale(zscale=4.0)  # the line is 1 mm high: stretch it
    save(
        view,
        kind="magnitude",
        alt=(
            "Magnitude of the electric field at 5 GHz on the mid-plane of a line "
            "40 mm long with ceramic over its middle 20 mm: the field is strongest "
            "in the ceramic"
        ),
    )
