"""The total field of a plane wave lighting a sphere, in the plane of incidence."""

SECTION = "Read the total, scattered and incident fields"

HALF_UM = 0.55  # the square's half-width: clear of the layer, whose edge is at 0.8
SAMPLES = 221
CUT_UM = 0.0  # the plane of incidence
AVERAGE_UM = (-0.04, -0.02, 0.0, 0.02, 0.04)  # planes averaged across y
SMOOTH_UM = 0.02  # Gaussian width in the plane


def compute(ns):
    r"""$E_y$ (total) and $|\mathbf{E}_s|$ (scattered) on the plane $y = 0$, V/m."""
    import numpy as np
    from gfem_recipe_figures import boundary, grid
    from scipy.constants import c
    from scipy.ndimage import gaussian_filter

    side = np.linspace(-HALF_UM, HALF_UM, SAMPLES) * 1e-6
    theta = float(ns["theta"])  # the wave's angle from +z
    k_hat = np.array([np.sin(theta), 0.0, np.cos(theta)])
    k0 = 2.0 * np.pi * float(ns["f"]) / c
    # The field's normal component jumps across element faces (the mesh is about
    # half a wavelength coarse), which draws the elements on a fine grid. The
    # total field is averaged over five planes 0.02 um apart and smoothed over
    # 0.02 um (a twentieth of the wavelength): the wave and the sphere's
    # pattern are untouched, the jumps are not drawn.
    total = 0.0
    for offset in AVERAGE_UM:
        points, shape = grid(x=side, y=(CUT_UM + offset) * 1e-6, z=side)
        total = total + np.asarray(ns["total"].at(points)) / len(AVERAGE_UM)
    points, shape = grid(x=side, y=CUT_UM * 1e-6, z=side)
    # The scattered field is the total minus the wave itself, written out: the
    # solver's incident part is its projection on the mesh, rough near the layer.
    wave = np.exp(-1j * k0 * points @ k_hat)[:, None] * np.array([0, 1, 0])
    sigma = SMOOTH_UM * 1e-6 / (side[1] - side[0])

    def smooth(values):
        values = values.reshape(shape)
        return gaussian_filter(values.real, sigma) + 1j * gaussian_filter(
            values.imag, sigma
        )

    e_y = smooth(total[:, 1])
    scattered = np.stack([smooth(total[:, i] - wave[:, i]) for i in range(3)], axis=-1)
    mesh = ns["mesh"]
    nodes, triangles = boundary(
        mesh.nodes, mesh.tetrahedra, np.asarray(mesh.elements("sphere"))
    )
    return {
        "e_y": e_y,
        "e_sca": np.linalg.norm(scattered, axis=-1),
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
        (-side, CUT_UM * 1e-6, -side),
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
    image = field_map(
        ax, extent, data["e_y"], "signed", label=r"$\mathrm{Re}\,E_y$ (V/m)"
    )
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
