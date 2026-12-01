"""The impedance profile behind port 1 and the reflected and transmitted steps."""

SECTION = "The transmitted step and the rise time"

END_NS = 3.0  # the plots stop here; the record runs to 10 ns


def compute(ns):
    """Z(t), the reflected and transmitted steps and the two impedances of the page."""
    import numpy as np

    step, z_line = ns["step"], ns["z_line"]
    time = np.asarray(step.time)
    keep = (time >= 0.0) & (time <= END_NS * 1e-9)
    return {
        "time_ns": time[keep] * 1e9,
        "z_ohm": np.asarray(ns["z"])[keep].real,
        "tdr": np.asarray(step["p1", "p1"])[keep].real,
        "tdt": np.asarray(step["p2", "p1"])[keep].real,
        "z_line": np.array(float(z_line)),
        "z_ceramic": np.array(float(z_line) / np.sqrt(10.0)),
    }


def draw(data, save):
    """The impedance profile, then the steps."""
    draw_impedance(data, save)
    draw_steps(data, save)


def draw_impedance(data, save):
    """Z(t) with the two values the page computes by hand as dashed lines."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    ax.plot(data["time_ns"], data["z_ohm"], label="from the step")
    ax.axhline(
        float(data["z_ceramic"]),
        ls="--",
        color="#262626",
        lw=0.9,
        label="$Z_0/\\sqrt{10}$ and $Z_0$",
    )
    ax.axhline(float(data["z_line"]), ls="--", color="#262626", lw=0.9)
    ax.set_xlabel("time (ns)")
    ax.set_ylabel("impedance $Z(t)$ (Ω)")
    ax.legend(loc="center right")
    save(
        fig,
        alt=(
            "Impedance profile seen from port 1 of the ceramic line against time, "
            "from 0 to 3 ns: it reads the ceramic's 19.9 ohm from 67 ps and settles "
            "on the line's 62.8 ohm after the ceramic's echoes"
        ),
    )


def draw_steps(data, save):
    """The reflected step (TDR) and the transmitted step (TDT) at port 1's step."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    ax.plot(data["time_ns"], data["tdr"], label=r"reflected $\rho(t)$")
    ax.plot(data["time_ns"], data["tdt"], label="transmitted")
    ax.set_xlabel("time (ns)")
    ax.set_ylabel("step response (wave ratio)")
    ax.legend(loc="center right")
    save(
        fig,
        "step",
        dimensionless=("step response (wave ratio)",),
        alt=(
            "Reflected and transmitted steps of the ceramic line against time from 0 "
            "to 3 ns: the reflection jumps negative at the ceramic's front face, the "
            "transmitted step settles at 1"
        ),
    )
