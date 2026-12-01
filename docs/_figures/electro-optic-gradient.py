r"""$V_\pi L$ against the electrode gap, with the adjoint slope, and shares."""

SECTION = "$V_\\pi L$ against width and gap"

GAPS_UM = (3.0, 3.25, 3.5, 3.75, 4.0)  # the remeshed gaps, around the page's 3.5 um


def compute(ns):
    r"""$V_\pi L$ of arm a on sections remeshed at other gaps, and the page's gradients.

    Each remesh moves the shift by about $10^{-3}$ of itself, so the points are
    read at gaps a quarter of a micrometre apart, large next to that noise.
    """
    import numpy as np

    um, width = ns["um"], ns["w0"]
    vpl = []
    for gap in GAPS_UM:
        section = ns["tfln_section"](gap=gap * um, width=width, coarsen=2.0)
        static = ns["static_model"](section.static, *ns["inputs"][1:4])
        potential = ns["gfem"].solve(static, ns["drive"], options=ns["options"])
        shift = ns["gfem"].electro_optic_shift(
            ns["window_model"](section.window_a, ns["inputs"][0]),
            potential.potential["signal"],
            port="arm",
            frequency=ns["frequency"],
            mode=2,
        )
        dn = abs(float(shift.delta_n_eff_per_volt))
        vpl.append(100 * 299_792_458.0 / ns["frequency"] / (2 * dn))
    r, eps_ln = np.asarray(ns["inputs"][0]), np.asarray(ns["inputs"][1])
    value = float(ns["value"])
    return {
        "gap_um": np.array(GAPS_UM),
        "v_pi_l": np.array(vpl),
        "page_gap_um": np.array(ns["section"].gap / um),
        "page_v_pi_l": np.array(float(ns["vpl"])),
        "page_slope": np.array(float(ns["d_g"]) * um),  # V cm per m -> V cm per um
        "tensor_share": r * np.asarray(ns["d_r"]) / value,
        "static_share": np.array(
            [
                *(eps_ln * np.asarray(ns["d_ln"]) / value),
                float(ns["inputs"][2]) * float(ns["d_ox"]) / value,
                float(ns["inputs"][3]) * float(ns["d_air"]) / value,
            ]
        ),
    }


def draw(data, save):
    """The slope in the gap, then the shares of the phase."""
    draw_gap(data, save)
    draw_shares(data, save)


def draw_gap(data, save):
    r"""$V_\pi L$ of remeshed sections and the adjoint's tangent at the page's gap."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.6)
    ax = fig.subplots()
    gap, g0 = data["gap_um"], float(data["page_gap_um"])
    ax.plot(gap, data["v_pi_l"], "o-", markersize=4, label="remeshed sections")
    line = float(data["page_v_pi_l"]) + float(data["page_slope"]) * (gap - g0)
    (tangent,) = ax.plot(gap, line, "--", label="adjoint slope")
    tangent.set_color("#262626")
    ax.set_xlabel("electrode gap (µm)")
    ax.set_ylabel("$V_\\pi L$ (V cm)")
    ax.legend(loc="upper left")
    save(
        fig,
        alt=(
            "Voltage-length product of arm a of the lithium niobate modulator against "
            "the electrode gap from 3 to 4 micrometres, remeshed sections and the "
            "straight line of the adjoint slope at 3.5 micrometres"
        ),
    )


def draw_shares(data, save):
    r"""Each input's share of the phase, $x\,\partial\varphi/\partial x/\varphi$."""
    import numpy as np
    from gfem_recipe_figures import new_figure

    names = ["$r_{13}$", "$r_{22}$", "$r_{33}$", "$r_{51}$"]
    names += [
        "$\\varepsilon_x$ (crystal)",
        "$\\varepsilon_y$ (crystal)",
        "$\\varepsilon_z$ (crystal)",
    ]
    names += ["$\\varepsilon$ (oxide)", "$\\varepsilon$ (air)"]
    shares = np.concatenate([data["tensor_share"], data["static_share"]])
    fig = new_figure(3.0)
    ax = fig.subplots()
    ax.barh(np.arange(len(names)), shares)
    ax.set_axisbelow(True)  # the grid runs under the bars
    ax.set_yticks(np.arange(len(names)), names)
    ax.invert_yaxis()
    ax.axvline(0.0, color="#262626", lw=0.8)
    ax.set_xlabel("share of the phase (dimensionless)")
    ax.set_ylabel("input")
    save(
        fig,
        "shares",
        dimensionless=("input",),
        alt=(
            "Share of the phase of arm a carried by each tensor entry and each static "
            "permittivity, the tensor entries adding to one and the others to zero"
        ),
    )
