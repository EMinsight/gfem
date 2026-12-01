"""The second-harmonic power in each diffraction order, upward and downward."""

SECTION = "The power in each order"


def compute(ns):
    """The page's per-order powers leaving the top and the bottom face, nW per cell."""
    import numpy as np

    orders = list(ns["orders"])
    return {
        "orders": np.array(orders),
        "top_nw": np.array([float(ns["powers"]["top"][o]) * 1e9 for o in orders]),
        "bottom_nw": np.array([float(ns["powers"]["bottom"][o]) * 1e9 for o in orders]),
    }


def draw(data, save):
    """Grouped bars: the three orders, the air side and the silica side."""
    import numpy as np
    from gfem_recipe_figures import new_figure

    orders = [f"$({o})$" for o in data["orders"]]
    at = np.arange(len(orders))
    fig = new_figure(2.6)
    ax = fig.subplots()
    ax.bar(at - 0.2, data["top_nw"], 0.4, label="into the air")
    ax.bar(at + 0.2, data["bottom_nw"], 0.4, label="into the silica")
    ax.set_axisbelow(True)  # the grid runs under the bars
    ax.set_xticks(at, orders)
    ax.set_xlabel("diffraction order $(m, n)$")
    ax.set_ylabel("SH power per cell (nW)")
    ax.legend(loc="upper left")
    save(
        fig,
        dimensionless=("diffraction order $(m, n)$",),
        alt=(
            "Second-harmonic power per unit cell in the three diffraction orders "
            "of a lithium niobate grating, upward into air and downward into "
            "silica, the specular order strongest upward"
        ),
    )
