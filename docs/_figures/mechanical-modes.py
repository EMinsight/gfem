"""The first mode of the suspended plate, vibrating: displacement and outline."""

SECTION = "A solid and its modes"

# The pages print four significant digits: 1e-3 relative covers the rounding, as
# the page's own test does.
TOLERANCE = 1e-3

LABEL = r"$\mathrm{Re}\,u_y\,/\,\max|u|$"
SAMPLES = 200  # points along each edge of the outline


def compute(ns):
    """The first mode's displacement on the section, normalised to its largest $|u|$.

    The grid carries $u_y$ for the colours; the plate's four edges carry the
    complex $(u_x, u_y)$ that moves the outline. The phase is turned so that the
    largest $|u_y|$ is real and positive: phase 0 is the instant of the peak.
    """
    import numpy as np
    from gfem_recipe_figures import grid

    mesh, u = ns["mesh"], ns["res"].displacement(0)
    lo, hi = mesh.nodes.min(axis=0)[:2], mesh.nodes.max(axis=0)[:2]
    x = np.linspace(lo[0], hi[0], 361)
    y = np.linspace(lo[1], hi[1], 41)
    points, shape = grid(x=x, y=y, z=0.0)
    uy = np.nan_to_num(np.asarray(u["y"].at(points[:, :2])))
    turn = np.exp(-1j * np.angle(uy[np.argmax(np.abs(uy))]))
    top = np.max(np.abs(uy))
    s = np.linspace(0.0, 1.0, SAMPLES)
    edges = {
        "bottom": np.column_stack(
            [lo[0] + s * (hi[0] - lo[0]), np.full(s.size, lo[1])]
        ),
        "top": np.column_stack([lo[0] + s * (hi[0] - lo[0]), np.full(s.size, hi[1])]),
        "left": np.column_stack([np.full(s.size, lo[0]), lo[1] + s * (hi[1] - lo[1])]),
        "right": np.column_stack([np.full(s.size, hi[0]), lo[1] + s * (hi[1] - lo[1])]),
    }
    out = {
        "x_um": x * 1e6,
        "y_um": y * 1e6,
        "u_y": (uy * turn / top).reshape(shape),
        "frequency_ghz": np.array(float(ns["res"].frequency[0]) / 1e9),
    }
    for name, edge in edges.items():
        out[f"{name}_um"] = edge * 1e6
        out[f"{name}_u"] = (
            np.column_stack([np.asarray(u[c].at(edge)) for c in ("x", "y")])
            * turn
            / top
        )
    return out


def draw(data, save):
    """A loop: the displacement of the first mode over one period."""
    import numpy as np
    from gfem_recipe_figures import WARP_SPAN, field_map, harmonic, new_figure

    x, y = data["x_um"], data["y_um"]
    fig = new_figure(1.9)
    ax = fig.subplots()
    image = field_map(
        ax, (x[0], x[-1], y[0], y[-1]), data["u_y"], "signed", label=LABEL
    )
    scale = (
        0.5 * WARP_SPAN * (x[-1] - x[0])
    )  # um at the largest |u| = 1: half the usual, the plate is thin
    lines = []
    for name in ("bottom", "top", "left", "right"):
        edge = data[f"{name}_um"]
        ax.plot(edge[:, 0], edge[:, 1], ":", color="#262626", lw=0.6)
        (line,) = ax.plot([], [], "-", color="#262626", lw=1.1)
        lines.append((line, edge, data[f"{name}_u"]))
    update_image = harmonic(image, data["u_y"])

    def update(phase):
        update_image(phase)
        for line, edge, u in lines:
            moved = edge + scale * np.real(u * np.exp(1j * phase))
            line.set_data(moved[:, 0], moved[:, 1])

    ax.set_xlim(x[0] - 0.2, x[-1] + 0.2)
    ax.set_ylim(-0.5, 1.0)
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$y$ (µm)")
    ax.set_aspect("equal")
    save(
        fig,
        dimensionless=(LABEL,),
        frames=update,
        alt=(
            "Vertical displacement of the first mode of a 0.5 um thick glass plate "
            f"({1e3 * float(data['frequency_ghz']):.1f} MHz, wavenumber 2 rad per um "
            "along the guide) over one period: "
            "the 3 um suspended film moves up and down as a whole between the two "
            "clamped frames, and the warped outline shows the motion enlarged"
        ),
    )
