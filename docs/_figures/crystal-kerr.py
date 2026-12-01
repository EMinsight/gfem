"""The Kerr coefficient of the silicon strip against the crystal's orientation."""

SECTION = "Lithium niobate: the index matrix"


def compute(ns):
    r"""$\gamma_\mathrm{NL}$ of the page's strip, the crystal turned about the vertical.

    The page's two orientations are 0 degrees (guide along $[001]$) and 45 degrees
    (guide along $[110]$): the axes are turned about the vertical axis between them.
    """
    import numpy as np

    from gfem import kerr_nonlinearity

    angles = np.linspace(0.0, 90.0, 19)
    gamma = []
    for angle in np.radians(angles):
        s, c = np.sin(angle), np.cos(angle)
        axes = ((c, 0, -s), (0, 1, 0), (s, 0, c))
        gamma.append(
            kerr_nonlinearity(ns["oriented"](axes), ns["mode"]).gamma_nl[0].real
        )
    return {
        "angle_deg": angles,
        "gamma": np.array(gamma),
        "rho": np.array(float(ns["rho"])),
        "printed_deg": np.array([0.0, 45.0]),
        "printed": np.array([float(ns["g_100"].real), float(ns["g_110"].real)]),
    }


def draw(data, save):
    r"""The real part of $\gamma_\mathrm{NL}$ against the angle, and the estimate."""
    import numpy as np
    from gfem_recipe_figures import new_figure

    angle, gamma = data["angle_deg"], data["gamma"]
    rho = float(data["rho"])
    fig = new_figure(2.8)
    ax = fig.subplots()
    (line,) = ax.plot(angle, gamma, label="mode of the strip")
    ax.plot(
        data["printed_deg"],
        data["printed"],
        "o",
        color=line.get_color(),
        markersize=4,
    )
    turn = np.radians(np.linspace(0.0, 90.0, 91))
    sum4 = np.cos(turn) ** 4 + np.sin(turn) ** 4
    (ref,) = ax.plot(
        np.degrees(turn),
        gamma[0] * (rho + (1 - rho) * sum4),
        "--",
        label="uniform $x$ field",
    )
    ref.set_color("#262626")
    ax.set_xlabel("crystal rotation about the vertical axis (°)")
    ax.set_ylabel(r"$\mathrm{Re}\,\gamma_\mathrm{NL}$ (1/(W m))")
    ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.legend(loc="lower center")
    save(
        fig,
        alt=(
            "Kerr coefficient of a silicon strip against the rotation of its "
            "crystal about the vertical axis, from a guide along [001] through "
            "[110] at 45 degrees, with the estimate of a uniform horizontal field"
        ),
    )
