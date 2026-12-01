"""The capacitance against the strip width, with the gradient at the solution."""

SECTION = "Size the strip for 42 aF"

WIDTHS_UM = (0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5)  # the page's widths run 0.5-1.18 um


def compute(ns):
    """$C$ at each width on its own mesh, and the page's last iterate and slope.

    Every width is remeshed by the same build function, so each point carries
    its own discretization noise, as the page says; the noise is far below the
    plot's scale.
    """
    import numpy as np

    capacitance, morph = ns["capacitance"], ns["morph"]
    width = np.array(WIDTHS_UM)
    values = [
        float(capacitance((m := morph.remesh({"width": w})).p0, m)) for w in WIDTHS_UM
    ]
    return {
        "width_um": width,
        "capacitance_af": np.array(values),
        "start_um": np.array(0.5),
        "start_af": np.array(values[WIDTHS_UM.index(0.5)]),
        "final_um": np.array(float(ns["p"]["width"])),
        "final_af": np.array(float(ns["c"])),
        "slope_af_um": np.array(float(ns["grad"]["width"])),
        "target_af": np.array(float(ns["target"])),
    }


def draw(data, save):
    """$C(w)$ as a line, the target as a dashed level and the tangent in ink."""
    import numpy as np
    from gfem_recipe_figures import new_figure

    fig = new_figure(3.0)
    ax = fig.subplots()
    ax.plot(
        data["width_um"],
        data["capacitance_af"],
        "-s",
        markersize=3,
        label="remeshed solves",
    )
    (dots,) = ax.plot(
        [data["start_um"], data["final_um"]],
        [data["start_af"], data["final_af"]],
        "o",
        markersize=4,
        label="Newton iterates",
    )
    dots.set_color("#262626")
    w, c = float(data["final_um"]), float(data["final_af"])
    reach = np.array([w - 0.3, w + 0.3])
    ax.plot(
        reach,
        c + float(data["slope_af_um"]) * (reach - w),
        "--",
        color="#262626",
        lw=0.9,
        label=r"$\mathrm{d}C/\mathrm{d}w$ at the solution",
    )
    ax.set_xlabel("strip width $w$ (µm)")
    ax.set_ylabel("capacitance $C$ (aF)")
    ax.legend(loc="upper left")
    save(
        fig,
        alt=(
            "Capacitance of the parallel-plate cell in attofarads against the strip "
            "width from 0.3 to 1.5 um: it rises almost linearly, from 37.5 aF to "
            "43.6 aF, and the dashed gradient line at 1.18 um, where C is 42 aF, "
            "lies along it"
        ),
    )
