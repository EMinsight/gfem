"""The loss against the radius and the bent mode travelling round a 90 degree bend."""

SECTION = "Loss against radius"

RADII = 11  # radii from 1.0 to 1.5 um, the span of the page's sweep
LAYER_UM = 2.0  # where the absorbing layer starts, from the guide's centre line
CORE_UM = (0.0, 0.22)  # the core's bottom and top, y


def compute(ns):
    """The loss on a dense grid of radii and the bent mode's radial line, in V/m.

    The radial line is $E_x$ at the core's mid-height from the inner edge of the
    section to the layer that absorbs the radiation. The mode's phase is
    arbitrary: it is turned so that the largest $|E_x|$ is real and positive,
    which makes phase 0 the instant of the field's peak.
    """
    import numpy as np

    bent = ns["bent"]
    radii = np.linspace(1.0, 1.5, RADII)
    x = np.linspace(-0.5e-6, LAYER_UM * 1e-6, 1251)
    points = np.zeros((x.size, 3))
    points[:, 0] = x
    points[:, 1] = 0.5 * sum(CORE_UM) * 1e-6
    field = np.nan_to_num(np.asarray(bent.e_field.at(points))[0])
    turn = np.exp(-1j * np.angle(field[np.argmax(np.abs(field[:, 0]))][0]))
    radius = float(bent.bend.radius)
    return {
        "radius_um": radii,
        "loss_db": np.array([float(ns["bend_loss_um"](float(r))) for r in radii]),
        "printed_um": np.array([1.0, 1.25, 1.5]),
        "printed_db": np.array(
            [float(ns[k]) for k in ("loss_100", "loss_125", "loss_150")]
        ),
        "slope_db_um": np.array(float(ns["slope"])),
        "x_um": x * 1e6,
        "e_x": (field * turn)[:, 0],
        "nu": np.array(-1j * complex(bent.gamma[0]) * radius),
        "radius_ref_um": np.array(radius * 1e6),
        "caustic_um": np.array(float(ns["x_c"])),
    }


def draw(data, save):
    """The top view of the bent mode, then the loss against the radius."""
    draw_top_view(data, save)
    draw_loss(data, save)


def draw_loss(data, save):
    """The loss per 90 degrees on a log axis, with the tangent the gradient gives."""
    import numpy as np
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    ax.semilogy(data["radius_um"], data["loss_db"], label="solves")
    (dots,) = ax.semilogy(
        data["printed_um"], data["printed_db"], "o", markersize=4, label="printed"
    )
    dots.set_color("#262626")
    loss, slope = float(data["printed_db"][-1]), float(data["slope_db_um"])
    radii = np.array([1.3, 1.5])
    ax.semilogy(
        radii,
        loss * np.exp(slope / loss * (radii - 1.5)),
        "--",
        color="#262626",
        label=r"$\mathrm{d}L/\mathrm{d}R$ at 1.5 µm",
    )
    ax.set_xlabel("bend radius $R$ (µm)")
    ax.set_ylabel("loss (dB per 90°)")
    ax.legend()
    save(
        fig,
        "loss",
        alt=(
            "Bend loss per 90 degrees of a 500 nm by 220 nm silicon strip against the "
            "bend radius from 1 to 1.5 um on a logarithmic axis: it falls by a factor "
            "of 4 for each 0.25 um, as the gradient at 1.5 um says"
        ),
    )


def draw_top_view(data, save):
    r"""$\mathrm{Re}[E_x(r)\,e^{i(\omega t-\nu\varphi)}]$ in the bend plane."""
    import numpy as np
    from gfem_recipe_figures import field_map, harmonic, new_figure

    x, e_x, nu = data["x_um"], data["e_x"], complex(data["nu"])
    radius, caustic = float(data["radius_ref_um"]), float(data["caustic_um"])
    # The section's x is the offset from the reference arc: r = R + x.
    side = np.linspace(0.0, radius + x[-1], 500)
    px, py = np.meshgrid(side, side)
    r, phi = np.hypot(px, py), np.arctan2(py, px)
    inside = (r >= radius + x[0]) & (phi <= np.pi / 2)
    near = np.clip(r - radius, x[0], x[-1])
    line = np.interp(near, x, e_x.real) + 1j * np.interp(near, x, e_x.imag)
    field = np.where(inside, line * np.exp(-1j * nu * phi), np.nan) / 1e6  # MV/m
    fig = new_figure(3.9)
    ax = fig.subplots()
    image = field_map(
        ax,
        (side[0], side[-1], side[0], side[-1]),
        field,
        "signed",
        label=r"$\mathrm{Re}\,E_r$ (MV/m)",
    )
    angle = np.linspace(0.0, np.pi / 2, 100)
    for offset, style in ((0.25, "-"), (-0.25, "-"), (caustic, "--"), (LAYER_UM, ":")):
        arc = radius + offset
        ax.plot(
            arc * np.cos(angle), arc * np.sin(angle), style, color="#262626", lw=0.8
        )
    ax.annotate(
        "caustic", (0.62 * (radius + caustic), 0.78 * (radius + caustic)), fontsize=7
    )
    ax.set_xlim(side[0], side[-1])
    ax.set_ylim(side[0], side[-1])
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$y$ (µm)")
    ax.set_aspect("equal")
    save(
        fig,
        "mode",
        frames=harmonic(image, field),
        alt=(
            "Top view of the mode of a silicon strip bent at a 1 um radius, travelling "
            "round a 90 degree turn: the field sits in the strip and leaks outward "
            "beyond the caustic"
        ),
    )
