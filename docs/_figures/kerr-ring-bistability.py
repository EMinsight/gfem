"""The ring's transmission against the incident power, and its resonance dip."""

SECTION = "Two states at one power"


def compute(ns):
    """The curve of states, the ramps, the folds and the linear sweep of the page."""
    import numpy as np

    result, powers = ns["result"], np.asarray(ns["powers"])
    curve_power = np.asarray(result.curve_power)
    curve_t = np.abs(np.asarray(result.curve_wave("out"))) ** 2 / np.maximum(
        curve_power, 1e-30
    )
    ramps = {
        ramp: np.abs(np.asarray(result.port_wave("out", ramp))) ** 2 / powers
        for ramp in ("up", "down")
    }
    centre = float(ns["centre"])
    return {
        "curve_power_mw": curve_power * 1e-6,  # W/m -> MW/m
        "curve_t": curve_t,
        "curve_branch": np.asarray(result.curve_branch),
        "power_mw": powers * 1e-6,
        "t_up": ramps["up"],
        "t_down": ramps["down"],
        "turning_mw": np.sort(np.asarray(result.turning_points)) * 1e-6,
        "detuning_ghz": (np.asarray(ns["frequencies"]) - centre) * 1e-9,
        "linear_t": np.asarray(ns["t"]),
        "fit_t": np.asarray(
            ns["dip"](
                np.asarray(ns["frequencies"]),
                ns["base"],
                ns["depth"],
                ns["centre"],
                ns["half_width"],
            )
        ),
        "drive_ghz": np.array((float(ns["drive"]) - centre) * 1e-9),
        "fwhm_ghz": np.array(float(ns["fwhm"]) * 1e-9),
    }


def draw(data, save):
    """The curve of states, then the resonance the drive sits on."""
    draw_curve(data, save)
    draw_resonance(data, save)


def draw_curve(data, save):
    """T along the curve, the three branches, the ramps' states and the folds."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(3.0)
    ax = fig.subplots()
    power, t, branch = data["curve_power_mw"], data["curve_t"], data["curve_branch"]
    for number in range(3):
        mask = (branch == number) & (power > 0)
        ax.plot(
            power[mask],
            t[mask],
            "--" if number == 1 else "-",
            color="#262626",
            label="unstable branch" if number == 1 else None,
        )
    for key, marker, name in (("t_up", "^", "up ramp"), ("t_down", "v", "down ramp")):
        ax.plot(data["power_mw"], data[key], marker, markersize=4, label=name)
    for fold in data["turning_mw"]:
        ax.axvline(fold, color="#808080", lw=0.8)
    ax.set_xlabel("incident power (MW/m)")
    ax.set_ylabel("transmission")
    ax.legend(loc="lower left")
    save(
        fig,
        dimensionless=("transmission",),
        alt=(
            "Transmission of a silicon microring against incident power: the "
            "stable branches, the unstable middle branch between the two turning "
            "points, and the states reached by a ramp up and a ramp down"
        ),
    )


def draw_resonance(data, save):
    """The linear dip, its Lorentzian fit and the drive's detuning."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.6)
    ax = fig.subplots()
    detuning = data["detuning_ghz"]
    ax.plot(detuning, data["linear_t"], "o", markersize=3.5, label="solve")
    (fit,) = ax.plot(detuning, data["fit_t"], "--", label="Lorentzian fit")
    fit.set_color("#262626")
    drive = float(data["drive_ghz"])
    ax.axvline(drive, color="#808080", lw=0.8)
    ax.annotate(
        "drive",
        (drive, data["linear_t"].min() + 0.02),
        xytext=(3, 0),
        textcoords="offset points",
        ha="left",
    )
    ax.set_xlabel("detuning from the resonance (GHz)")
    ax.set_ylabel("transmission")
    ax.legend(loc="lower right")
    save(
        fig,
        "resonance",
        dimensionless=("transmission",),
        alt=(
            "Linear transmission of the ring against detuning from its resonance "
            "with the Lorentzian fit, and the drive 1.5 linewidths below the dip"
        ),
    )
