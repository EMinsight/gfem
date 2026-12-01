"""The partial cross sections of the Kerker sphere, and the field round it."""

SECTION = "Compare with Mie"

PLANE = 201  # samples a side of the field's plane
PLANE_UM = 0.6  # its half-width: the sphere and its near field fill it
AVERAGE_UM = (-0.03, -0.015, 0.0, 0.015, 0.03)  # planes averaged across y
SMOOTH_UM = 0.015  # Gaussian width in the plane
GRID = 33  # samples a side of the cube for the power flow
HALF_UM = 0.8  # the air's half-width
SHOWN = 3  # degrees drawn: beyond them gfem reads the mesh's noise floor, not Mie
SEEDS_UM = (
    -0.3,
    -0.15,
    0.0,
    0.15,
    0.3,
)  # a square grid of tubes upstream of the sphere
UPSTREAM_UM = -0.72  # where they start


def compute(ns):
    r"""The partial cross sections up to the top degree, and the total field.

    The Mie series is read to the same degree. The total power flow
    $\tfrac12\mathrm{Re}(\mathbf{E}\times\mathbf{H}^*)$ is read on a coarse
    cube with $\mathbf{H} = i\nabla\times\mathbf{E}/(\omega\mu_0)$ by central
    differences over $d = 0.05$ µm, a truncation error of $(k\,d)^2/6 \approx 0.3$ \%
    of the curl at the page's $\lambda = 1.93$ µm.
    """
    import numpy as np
    from gfem_recipe_figures import boundary, grid

    mp, f = ns["mp"], ns["f"]
    lmax = int(mp.lmax)
    um2 = 1e12
    a, b = ns["mie"](12.25, mp.wavenumber[0] * ns["radius"], lmax)
    degree = np.arange(1, lmax + 1)
    k = float(mp.wavenumber[0])
    field = ns["result"].e_field(f, "z")
    # The normal component of E jumps across element faces, which draws the
    # elements on a fine grid: average five planes 0.015 um apart and smooth over
    # 0.015 um (a hundredth of the wavelength).
    from scipy.ndimage import gaussian_filter

    side = np.linspace(-PLANE_UM, PLANE_UM, PLANE) * 1e-6
    mean = 0.0
    for offset in AVERAGE_UM:
        points, shape = grid(x=side, y=offset * 1e-6, z=side)
        mean = mean + np.nan_to_num(np.asarray(field.at(points))) / len(AVERAGE_UM)
    sigma = SMOOTH_UM * 1e-6 / (side[1] - side[0])
    plane = np.sqrt(
        sum(
            gaussian_filter(mean[:, i].real.reshape(shape), sigma) ** 2
            + gaussian_filter(mean[:, i].imag.reshape(shape), sigma) ** 2
            for i in range(3)
        )
    )
    s = np.linspace(-HALF_UM, HALF_UM, GRID) * 1e-6
    x, y, z = np.meshgrid(s, s, s, indexing="ij")
    cube = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    e = np.nan_to_num(np.asarray(field.at(cube))).reshape(GRID, GRID, GRID, 3)
    d = s[1] - s[0]
    de = [np.gradient(e, d, axis=axis) for axis in range(3)]  # de[i][..., j] = d_i E_j
    curl = np.stack(
        [
            de[1][..., 2] - de[2][..., 1],
            de[2][..., 0] - de[0][..., 2],
            de[0][..., 1] - de[1][..., 0],
        ],
        axis=-1,
    )
    mu0 = 4e-7 * np.pi  # H/m
    h = 1j * curl / (2 * np.pi * f * mu0)
    flow = 0.5 * np.real(np.cross(e, np.conj(h)))
    mesh = ns["mesh"]
    nodes, triangles = boundary(
        mesh.nodes, mesh.tetrahedra, np.asarray(mesh.elements("sphere"))
    )
    return {
        "degree": degree,
        "gfem_e": np.asarray(mp.electric_scattering)[0] * um2,
        "gfem_m": np.asarray(mp.magnetic_scattering)[0] * um2,
        "mie_e": 2 * np.pi * (2 * degree + 1) * abs(a) ** 2 / k**2 * um2,
        "mie_m": 2 * np.pi * (2 * degree + 1) * abs(b) ** 2 / k**2 * um2,
        "plane_mag": plane,
        "flow": flow,
        "cube_um": s * 1e6,
        "sphere_nodes": nodes,
        "sphere_triangles": triangles,
    }


def draw(data, save):
    """The cross sections by degree, then the field and the power flow in 3D."""
    draw_degrees(data, save)
    draw_render(data, save)


def draw_degrees(data, save):
    """The electric and magnetic partial cross sections against the degree, and Mie."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.9)
    ax = fig.subplots()
    keep = data["degree"] <= SHOWN
    degree = data["degree"][keep]
    ax.semilogy(degree, data["gfem_e"][keep], "o", markersize=5, label="electric")
    ax.semilogy(degree, data["gfem_m"][keep], "s", markersize=5, label="magnetic")
    for key in ("mie_e", "mie_m"):
        ax.semilogy(
            degree,
            data[key][keep],
            "--",
            color="#262626",
            lw=0.9,
            label="Mie" if key == "mie_e" else None,
        )
    ax.set_xlabel("multipole degree $l$ (dimensionless)")
    ax.set_ylabel(r"partial cross section (µm$^2$)")
    ax.set_xticks(degree)
    ax.legend()
    save(
        fig,
        dimensionless=("multipole degree $l$ (dimensionless)",),
        alt=(
            "Electric and magnetic partial scattering cross sections of a sphere "
            "of index 3.5 at its first Kerker point, by multipole degree 1 to 3 "
            "on a logarithmic axis, solved with gfem and from the Mie series: the "
            "dipoles carry 0.19 square micrometres each and the quadrupoles are "
            "a thousandth of that"
        ),
    )


def draw_render(data, save):
    r"""$|\mathbf{E}|$ in the plane of the incident field, with the power flow."""
    import numpy as np
    import pyvista as pv
    from gfem_recipe_figures import plane, surface, tubes

    s = data["cube_um"] * 1e-6
    view = pv.Plotter(off_screen=True)
    half = PLANE_UM * 1e-6
    plane(
        view,
        (-half, 0.0, -half),
        ((2 * half, 0.0, 0.0), (0.0, 0.0, 2 * half)),
        data["plane_mag"],
        "magnitude",
        label="|E| (V/m)",
    )
    surface(view, data["sphere_nodes"], data["sphere_triangles"], opacity=0.5)
    flow = data["flow"]
    cloud = pv.ImageData(
        dimensions=(len(s),) * 3, spacing=(s[1] - s[0],) * 3, origin=(s[0],) * 3
    )
    cloud["S"] = np.transpose(flow, (2, 1, 0, 3)).reshape(-1, 3)
    sx, sy = np.meshgrid(SEEDS_UM, SEEDS_UM)
    seeds = 1e-6 * np.column_stack(
        [sx.ravel(), sy.ravel(), np.full(sx.size, UPSTREAM_UM)]
    )
    tubes(view, cloud, "S", seeds, quantity="power flow", max_length=3e-6)
    save(
        view,
        "field",
        kind="magnitude",
        alt=(
            "Magnitude of the total electric field of a plane wave on a sphere of "
            "index 3.5 at its first Kerker point, in the plane of the wave, with "
            "streamlines of the power flow: the tubes run straight up the z axis, "
            "with the sphere's field around them"
        ),
    )
