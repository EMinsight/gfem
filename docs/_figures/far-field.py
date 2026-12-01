"""The strip dipole's directivity in two planes and the power flow it sends out."""

SECTION = "Read the pattern of an antenna"

GRID = 33  # samples a side of the cube of air, for the power flow
PLANE = 201  # samples a side of the field's plane
CUT_Y_UM = 0.5833  # the plane of the field, across the feed
AVERAGE_UM = (-0.03, -0.015, 0.0, 0.015, 0.03)  # planes averaged across y
SMOOTH_UM = 0.012  # Gaussian width in the plane
NEAR_UM = 0.2  # the reactive near field, left out of the tubes: they start outside it
START_UM = 0.28  # radius of the sphere of seeds
FEED_UM = (0.5, 0.5833, 0.5833)  # the middle of the port's face


def compute(ns):
    r"""The directivity along two great circles, $|\mathbf{E}|$ and the power flow.

    The strip lies in the plane $x = 0.5$ µm along $z$. The E plane is the great
    circle through $z$ and $x$ (angle $\alpha$ from $+z$, towards $+x$ for
    positive values), the H plane the circle $\theta = 90°$ round the strip.
    The power flow $\tfrac12\mathrm{Re}(\mathbf{E}\times\mathbf{H}^*)$ is read on
    a coarse cube of air: $\mathbf{H} = i\nabla\times\mathbf{E}/(\omega\mu_0)$ by
    central differences over $\lambda/32$, a truncation error of
    $(k\,\mathrm{d})^2/6 \approx 0.6$ \% of the curl.
    """
    import numpy as np
    from gfem_recipe_figures import grid

    import gfem

    model, result, f0 = ns["model"], ns["result"], ns["f0"]
    alpha = np.linspace(-np.pi, np.pi, 181)
    in_e_plane = {
        "theta": np.abs(alpha),
        "phi": np.where(alpha < 0.0, np.pi, 0.0),
    }
    e_cut = gfem.far_field(
        result, "p1", in_e_plane["theta"], in_e_plane["phi"], model=model
    )
    around = np.linspace(-np.pi, np.pi, 181)
    h_cut = gfem.far_field(result, "p1", np.pi / 2, around, model=model)
    field = result.e_field(f0, "p1")
    side = np.linspace(0.0, 1.0, PLANE) * 1e-6
    # The normal component of E jumps across element faces, which draws the
    # elements on a fine grid: average five planes 0.015 um apart and smooth over
    # 0.012 um (a hundredth of the wavelength).
    from scipy.ndimage import gaussian_filter

    mean = 0.0
    for offset in AVERAGE_UM:
        points, shape = grid(x=side, y=(CUT_Y_UM + offset) * 1e-6, z=side)
        mean = mean + np.nan_to_num(np.asarray(field.at(points))) / len(AVERAGE_UM)
    sigma = SMOOTH_UM * 1e-6 / (side[1] - side[0])
    parts = [mean[:, i].reshape(shape) for i in range(3)]
    smooth = [
        gaussian_filter(q.real, sigma) + 1j * gaussian_filter(q.imag, sigma)
        for q in parts
    ]
    e_plane = np.sqrt(sum(np.abs(q) ** 2 for q in smooth))
    # the power flow on a cube of air
    s = np.linspace(0.0, 1.0, GRID) * 1e-6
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
    mu0 = 4e-7 * np.pi  # H/m (the vacuum of the page's air)
    h = 1j * curl / (2 * np.pi * f0 * mu0)
    flow = 0.5 * np.real(np.cross(e, np.conj(h)))
    mesh = ns["mesh"]
    strip = np.asarray(mesh.triangles)[mesh.elements("wire")]
    used, flat = np.unique(strip, return_inverse=True)
    return {
        "alpha_deg": np.degrees(alpha),
        "e_plane_directivity": np.asarray(e_cut.directivity)[0],
        "around_deg": np.degrees(around),
        "h_plane_directivity": np.asarray(h_cut.directivity)[0],
        "peak_directivity": np.array(float(np.asarray(e_cut.directivity).max())),
        "plane_mag": e_plane,
        "flow": flow,
        "cube_um": s * 1e6,
        "strip_nodes": (np.asarray(mesh.nodes)[used]).astype(np.float32),
        "strip_triangles": flat.reshape(-1, 3).astype(np.int32),
    }


def draw(data, save):
    """The pattern in two planes, then the field and its power flow in 3D."""
    draw_pattern(data, save)
    draw_render(data, save)


def draw_pattern(data, save):
    """The directivity against the angle in the plane of the strip and across it."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.9)
    ax = fig.subplots()
    ax.plot(data["alpha_deg"], data["e_plane_directivity"], label="plane of the strip")
    ax.plot(
        data["around_deg"], data["h_plane_directivity"], label="plane across the strip"
    )
    ax.set_xlabel("angle in the plane (°)")
    ax.set_ylabel("directivity $D$ (dimensionless)")
    ax.set_xlim(-180, 180)
    ax.set_xticks(range(-180, 181, 60))
    ax.set_ylim(bottom=0.0)
    ax.legend(loc="lower center")
    save(
        fig,
        dimensionless=("directivity $D$ (dimensionless)",),
        alt=(
            "Directivity of a strip dipole two thirds of a wavelength long against "
            "the angle, in the plane of the strip from the z axis and in the plane "
            "across it: two lobes of peak 2.3 in the first and between 1.4 and 1.7 in "
            "the second, no radiation along the strip"
        ),
    )


def draw_render(data, save):
    r"""$|\mathbf{E}|$ across the feed, with tubes of the power flow leaving it."""
    import numpy as np
    import pyvista as pv
    from gfem_recipe_figures import plane, surface, tubes

    s = data["cube_um"] * 1e-6
    view = pv.Plotter(off_screen=True)
    plane(
        view,
        (0.0, CUT_Y_UM * 1e-6, 0.0),
        ((1e-6, 0.0, 0.0), (0.0, 0.0, 1e-6)),
        data["plane_mag"] / 1e6,
        "magnitude",
        label="|E| (MV/m)",
    )
    surface(view, data["strip_nodes"], data["strip_triangles"])
    cloud = pv.ImageData(
        dimensions=(len(s),) * 3, spacing=(s[1] - s[0],) * 3, origin=(0.0, 0.0, 0.0)
    )
    # ImageData orders points with x fastest
    flow = np.array(data["flow"])
    xs, ys, zs = np.meshgrid(s, s, s, indexing="ij")
    near = (
        np.sqrt(
            sum((q - c * 1e-6) ** 2 for q, c in zip((xs, ys, zs), FEED_UM, strict=True))
        )
        < NEAR_UM * 1e-6
    )
    flow[near] = (
        0.0  # a tube stops where the flow vanishes: none runs back into the feed
    )
    cloud["S"] = np.transpose(flow, (2, 1, 0, 3)).reshape(-1, 3)
    # seeds on both sides of the strip, within 45 degrees of the x axis: where the
    # power leaves, not along the strip, where the near field winds
    side_angles = np.radians([-45.0, -22.5, 0.0, 22.5, 45.0])
    turn = np.concatenate([side_angles, np.pi + side_angles])
    ring = (
        START_UM
        * 1e-6
        * np.column_stack([np.cos(turn), np.zeros(len(turn)), np.sin(turn)])
    )
    tubes(
        view,
        cloud,
        "S",
        np.asarray(FEED_UM) * 1e-6 + ring,
        quantity="power flow",
        max_length=0.9e-6,
    )
    save(
        view,
        "field",
        kind="magnitude",
        alt=(
            "Magnitude of the electric field of a strip dipole across its feed, "
            "with streamlines of the power flow leaving the feed radially: the "
            "field is strongest at the feed and along the strip"
        ),
    )
