"""The total field of a plane wave lighting a sphere, in the plane of incidence."""

SECTION = "Read the total, scattered and incident fields"

HALF_UM = 0.8  # the air's half-width, from the sphere's centre
SAMPLES = 161


def compute(ns):
    r"""$E_y$ (total) and $|\mathbf{E}_s|$ (scattered) on the plane $y = 0$, V/m."""
    import numpy as np
    from gfem_recipe_figures import boundary, grid

    side = np.linspace(-HALF_UM, HALF_UM, SAMPLES) * 1e-6
    points, shape = grid(x=side, y=0.0, z=side)
    total = np.asarray(ns["total"].at(points))
    scattered = np.asarray(ns["scattered"].at(points))
    mesh = ns["mesh"]
    nodes, triangles = boundary(
        mesh.nodes, mesh.tetrahedra, np.asarray(mesh.elements("sphere"))
    )
    return {
        "e_y": np.nan_to_num(total[:, 1]).reshape(shape),
        "e_sca": np.nan_to_num(np.linalg.norm(scattered, axis=1)).reshape(shape),
        "sphere_nodes": nodes,
        "sphere_triangles": triangles,
    }


def draw(data, save):
    """The magnitude on the plane in 3D, then the wave travelling past the sphere."""
    draw_render(data, save)
    draw_wave(data, save)


def draw_render(data, save):
    r"""$|\mathbf{E}_s|$ on a plane through the sphere's centre."""
    import pyvista as pv
    from gfem_recipe_figures import plane, surface

    side = HALF_UM * 1e-6
    view = pv.Plotter(off_screen=True)
    plane(
        view,
        (-side, 0.0, -side),
        ((2 * side, 0.0, 0.0), (0.0, 0.0, 2 * side)),
        data["e_sca"],
        "magnitude",
        label="|E_s| (V/m)",
    )
    surface(view, data["sphere_nodes"], data["sphere_triangles"], opacity=0.35)
    save(
        view,
        kind="magnitude",
        alt=(
            "Magnitude of the field a sphere of radius 0.25 um scatters from a "
            "plane wave at 30 degrees from the vertical, in the plane of incidence: "
            "it is strongest on and around the sphere and falls away from it"
        ),
    )


def draw_wave(data, save):
    r"""$\mathrm{Re}[E_y e^{i\phi}]$: the wave runs up and to the right."""
    import numpy as np
    from gfem_recipe_figures import field_map, harmonic, new_figure

    fig = new_figure(3.3)
    ax = fig.subplots()
    extent = (-HALF_UM, HALF_UM, -HALF_UM, HALF_UM)
    image = field_map(ax, extent, data["e_y"], "signed", label="$E_y$ (V/m)")
    angle = np.linspace(0.0, 2 * np.pi, 200)
    radius = 0.25  # um, the page's sphere
    ax.plot(radius * np.cos(angle), radius * np.sin(angle), color="#262626", lw=0.8)
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$z$ (µm)")
    ax.set_aspect("equal")
    save(
        fig,
        "wave",
        frames=harmonic(image, data["e_y"]),
        alt=(
            "Real part of the transverse field of a TE plane wave at 30 degrees "
            "from the vertical, past a sphere of radius 0.25 um: the phase fronts "
            "travel up and to the right and the sphere scatters them"
        ),
    )
