"""The temperature rise behind the phase per watt, and its profile on the 3D route."""

SECTION = "Along a route through a 3D heater"

X_UM = (-4.0, 14.0)  # the heater and core at the left, the neighbour at x = 10 um
Y_UM = (-3.0, 2.8)  # under the core to just under the top of the oxide (2.86)
PITCH_UM = 0.05
PLATE = (
    (-0.25, 0.25, 0.0, 0.22),  # core
    (9.75, 10.25, 0.0, 0.22),  # neighbour
    (-1.0, 1.0, 2.22, 2.36),  # heater
)


def compute(ns):
    """The section's rise per W/m on a grid, and the 3D rise along the route (K)."""
    import numpy as np
    from gfem_recipe_figures import grid

    x = np.arange(X_UM[0], X_UM[1] + PITCH_UM / 2, PITCH_UM)
    y = np.arange(Y_UM[0], Y_UM[1] + PITCH_UM / 2, PITCH_UM)
    z_mid = 0.5 * float(ns["section"].section_thickness)
    points, shape = grid(x=x * 1e-6, y=y * 1e-6, z=z_mid)
    section = np.nan_to_num(np.asarray(ns["unit"].rise.at(points)).reshape(shape))
    length = float(ns["length"])
    z = np.linspace(0.0, length, 81)
    line = np.zeros((z.size, 3))
    line[:, 2] = z
    # The 3D heater dissipates 1 mW over the route; spread over its length the
    # section has 1 mW / L per metre, so its rise is the unit rise times that. The
    # route runs along the core's bottom centre, so the section is read at that
    # same point (the core's mean differs: the rise has a gradient across it).
    centre = np.array([[0.0, 0.0, z_mid]])
    return {
        "x_um": x,
        "y_um": y,
        "rise": section,
        "z_um": z * 1e6,
        "route_k": np.asarray(ns["heated"].rise.at(line)),
        "section_k": np.array(
            float(np.asarray(ns["unit"].rise.at(centre))[0]) * 1e-3 / length
        ),
    }


def draw(data, save):
    """The section's rise map, then the rise along the route."""
    draw_section(data, save)
    draw_route(data, save)


def draw_section(data, save):
    """The temperature rise for 1 W/m in the heater, over the core and its neighbour."""
    from gfem_recipe_figures import field_map, new_figure
    from matplotlib.patches import Rectangle

    x, y = data["x_um"], data["y_um"]
    fig = new_figure(2.6)
    ax = fig.subplots()
    field_map(
        ax,
        (x[0], x[-1], y[0], y[-1]),
        data["rise"],
        "temperature",
        label="rise (K m/W)",
    )
    for x0, x1, y0, y1 in PLATE:
        ax.add_patch(
            Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=0.8, ec="#262626")
        )
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$y$ (µm)")
    ax.set_aspect("equal")
    save(
        fig,
        alt=(
            "Temperature rise of the section for 1 W per metre in the heater, with "
            "the heater, the core under it and the neighbouring waveguide 10 um "
            "away outlined: the core is warmed, the neighbour hardly"
        ),
    )


def draw_route(data, save):
    """The rise along the route of the 3D heater against the section's value."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    ax.plot(data["z_um"], data["route_k"], label="3D heater")
    ax.axhline(
        float(data["section_k"]),
        ls="--",
        color="#262626",
        lw=0.9,
        label="section at the same point, same power per length",
    )
    ax.set_xlabel("position along the route $z$ (µm)")
    ax.set_ylabel("temperature rise (K)")
    ax.set_ylim(0.0, 1.25 * float(data["section_k"]))  # from 0: the two agree
    ax.legend(loc="lower right")
    save(
        fig,
        "route",
        alt=(
            "Temperature rise along the 20 um route through the core of a 3D heater "
            "dissipating 1 mW, against the section's value at the same point for the "
            "same power per length"
        ),
    )
