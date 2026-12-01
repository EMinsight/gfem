"""The temperature of the section at the page's drive, with the heat flux."""

SECTION = "The temperature at a drive"

X_UM = (-8.0, 8.0)  # the window: the heater, the core and the oxide below them
Y_UM = (
    -10.0,
    2.8,
)  # down into the substrate, to just under the top of the oxide (2.86)
PITCH_UM = 0.1  # the grid's step; the core is 0.22 um tall
# Thermal conductivity (W/m/K) of the layers by their extent in um, painted in
# order: (x0, x1, y0, y1, k). Windows and cladding are oxide, as the box.
LAYERS = (
    (-20, 20, -15.14, -2, 148.0),  # substrate
    (-20, 20, -2, 2.86, 1.38),  # box, windows and cladding
    (-0.25, 0.25, 0.0, 0.22, 90.0),  # core
    (9.75, 10.25, 0.0, 0.22, 90.0),  # neighbour
    (-1.0, 1.0, 2.22, 2.36, 28.0),  # heater
)


def conductivity(x, y):
    """The conductivity on a grid of positions in um."""
    import numpy as np

    k = np.zeros(np.shape(x))
    for x0, x1, y0, y1, value in LAYERS:
        k[(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)] = value
    return k


def compute(ns):
    r"""The temperature (K) and the heat flux $-k\nabla T$ (W/m$^2$) on a grid."""
    import numpy as np
    from gfem_recipe_figures import grid

    x = np.arange(X_UM[0], X_UM[1] + PITCH_UM / 2, PITCH_UM)
    y = np.arange(Y_UM[0], Y_UM[1] + PITCH_UM / 2, PITCH_UM)
    z = 0.5 * float(ns["mesh"].section_thickness)
    points, shape = grid(x=x * 1e-6, y=y * 1e-6, z=z)
    temperature = np.asarray(ns["steady"].temperature.at(points)).reshape(shape)
    # The temperature is outside the mesh nowhere in the window, but a point on
    # the outer edge may miss by round-off: fill it from its neighbour.
    temperature = np.nan_to_num(temperature, nan=300.0)
    xx, yy = np.meshgrid(x, y)
    k = conductivity(xx, yy)
    d_y, d_x = np.gradient(temperature, y * 1e-6, x * 1e-6)
    return {
        "x_um": x,
        "y_um": y,
        "temperature_k": temperature,
        "flux_x": -k * d_x,
        "flux_y": -k * d_y,
        "core_rise_k": np.array(float(ns["core"])),
    }


def draw(data, save):
    """The temperature map with the heat flux in ink."""
    from gfem_recipe_figures import field_map, new_figure, quiver
    from matplotlib.patches import Rectangle

    x, y = data["x_um"], data["y_um"]
    fig = new_figure(3.6)
    ax = fig.subplots()
    field_map(
        ax,
        (x[0], x[-1], y[0], y[-1]),
        data["temperature_k"],
        "temperature",
        label="temperature (K)",
    )
    quiver(ax, x, y, data["flux_x"], data["flux_y"], quantity="heat flux")
    for x0, x1, y0, y1 in ((-0.25, 0.25, 0.0, 0.22), (-1.0, 1.0, 2.22, 2.36)):
        ax.add_patch(
            Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=0.8, ec="#262626")
        )
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$y$ (µm)")
    ax.set_aspect("equal")
    save(
        fig,
        alt=(
            "Temperature of the heated silicon waveguide section for a current of "
            "6.74 mA, with arrows of the heat flux: the heater at the top is at "
            "about 332 K, the core at 312 K, and the heat spreads down through the "
            "oxide into the substrate held at 300 K"
        ),
    )
