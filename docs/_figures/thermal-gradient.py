"""Which layer's conductivity sets the phase: the elasticity of the phase to each."""

SECTION = "Check the gradient against closed forms"

LABEL = r"$k\,\partial\phi/\partial k\,/\,\phi$"
REGIONS = {  # the page's regions: the three oxide layers by elasticity, then the rest
    "box": "box",
    "cladding": "cladding",
    "window": "window",
    "substrate": "substrate",
    "heater": "heater",
    "core": "core",
    "neighbour": "neighbour",
    "neighbour_window": "neighbour window",
}


def compute(ns):
    r"""The phase, and each region's elasticity $k\,\partial\phi/\partial k/\phi$."""
    import numpy as np

    value = float(ns["value"])
    return {
        "regions": np.array(list(REGIONS)),
        "elasticity": np.array([ns["weighted"][r] / value for r in REGIONS]),
        "phase": np.array(value),
    }


def draw(data, save):
    r"""A bar a region; they add up to $-1$, the closed form for $\phi\propto 1/k$."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    names = [REGIONS[str(r)] for r in data["regions"]]
    ax.barh(names, data["elasticity"])
    ax.set_axisbelow(True)  # the grid runs under the bars
    ax.invert_yaxis()
    ax.set_xlabel(LABEL)
    ax.set_ylabel("region")
    ax.axvline(0.0, color="#262626", lw=0.8)
    save(
        fig,
        dimensionless=(LABEL, "region"),
        alt=(
            "Elasticity of the thermo-optic phase to the thermal conductivity of "
            "each region: the oxide layers around the heater carry most of it, with "
            "the box at minus 0.44, the cladding minus 0.30 and the window minus "
            "0.23; the silicon core and the heater barely count; the bars sum to "
            "minus 1"
        ),
    )
