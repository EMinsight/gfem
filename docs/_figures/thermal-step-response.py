"""The core and heater temperatures through a 70 W/m step, and the field halfway."""

SECTION = "The time scheme"

X_UM = (-8.0, 8.0)  # the window of the field: the heater, the core and the oxide below
Y_UM = (-10.0, 2.8)  # down into the substrate, to just under the top of the oxide
PITCH_UM = 0.1


def compute(ns):
    r"""The traces in us and K, the one-pole reference, and the rise at 40 us on a grid.

    The reference is the single-time-constant response the page's $\tau$
    describes: $T_\infty(1 - e^{-t/\tau})$ on,
    $T_\infty e^{-(t-t_\mathrm{off})/\tau}$ off,
    with $T_\infty$ the core's steady rise.
    """
    import numpy as np
    from gfem_recipe_figures import grid

    import gfem

    t, t_off, tau = np.asarray(ns["t"]), float(ns["t_off"]), float(ns["tau"])
    rise_inf = float(gfem.region_mean(ns["steady"].rise, "core"))
    reference = np.where(
        t <= t_off,
        1.0 - np.exp(-t / tau),
        np.exp(-(t - t_off) / tau) * (1.0 - np.exp(-t_off / tau)),
    )
    x = np.arange(X_UM[0], X_UM[1] + PITCH_UM / 2, PITCH_UM)
    y = np.arange(Y_UM[0], Y_UM[1] + PITCH_UM / 2, PITCH_UM)
    z = 0.5 * float(ns["section"].section_thickness)
    points, shape = grid(x=x * 1e-6, y=y * 1e-6, z=z)
    return {
        "time_us": t * 1e6,
        "core_k": np.asarray(ns["core"]),
        "heater_k": np.asarray(ns["heater"]),
        "reference_k": 300.0 + rise_inf * reference,
        "t_off_us": np.array(t_off * 1e6),
        "tau_us": np.array(tau * 1e6),
        "x_um": x,
        "y_um": y,
        "halfway_k": 300.0
        + np.nan_to_num(np.asarray(ns["halfway"].at(points)).reshape(shape)),
    }


def draw(data, save):
    """The traces, then the temperature map at 40 us."""
    draw_traces(data, save)
    draw_halfway(data, save)


def draw_traces(data, save):
    """Core and heater temperature against time, the one-pole core response dashed."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    ax.plot(data["time_us"], data["heater_k"], label="heater centre")
    ax.plot(data["time_us"], data["core_k"], label="core mean")
    ax.plot(
        data["time_us"],
        data["reference_k"],
        "--",
        color="#262626",
        lw=0.9,
        label=r"core, one time constant $\tau$",
    )
    ax.axvline(float(data["t_off_us"]), color="#262626", lw=0.6, ls=":")
    ax.set_xlabel("time (µs)")
    ax.set_ylabel("temperature (K)")
    ax.legend(loc="center right")
    save(
        fig,
        alt=(
            "Temperature of the heater centre and the mean temperature of the core "
            "against time for a 70 W per metre step on at 0 and off at 80 us: the "
            "heater reaches 332 K and the core 312 K, and both return to 300 K; "
            "a dashed single-time-constant curve with tau of 8.6 us follows the core"
        ),
    )


def draw_halfway(data, save):
    """The temperature of the section 40 us after the step."""
    from gfem_recipe_figures import field_map, new_figure
    from matplotlib.patches import Rectangle

    x, y = data["x_um"], data["y_um"]
    fig = new_figure(3.6)
    ax = fig.subplots()
    field_map(
        ax,
        (x[0], x[-1], y[0], y[-1]),
        data["halfway_k"],
        "temperature",
        label="temperature at 40 µs (K)",
    )
    for x0, x1, y0, y1 in ((-0.25, 0.25, 0.0, 0.22), (-1.0, 1.0, 2.22, 2.36)):
        ax.add_patch(
            Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=0.8, ec="#262626")
        )
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$y$ (µm)")
    ax.set_aspect("equal")
    save(
        fig,
        "field",
        alt=(
            "Temperature of the heater section 40 us after the step: the heat has "
            "reached the core under the heater and the top of the substrate"
        ),
    )
