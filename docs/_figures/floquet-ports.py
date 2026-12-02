"""Efficiency of each diffraction order of a ridge grating against a frozen RCWA."""

SECTION = "Name the orders"
STAND_IN = (
    "a grating of ε = 4 ridges 0.6 µm wide and 0.3 µm tall on ε = 2.25, "
    "in a 1.2 by 0.4 µm cell"
)


def build_stand_in(workdir):
    """Write the page's ``slab_cell.msh`` and ``grating_cell.msh``."""
    from recipe_stand_ins import grating_cell, slab_cell

    slab_cell(workdir)
    grating_cell(workdir)


def compute(ns):
    """Sum the page's port efficiencies over the output polarization, per order.

    The reference is a frozen lamellar-grating RCWA for the same geometry
    and materials, TE incidence at normal incidence from the air.
    """
    import numpy as np
    import periodic_cases as pc

    orders = np.array([-1, 0, 1])
    efficiency = ns["efficiency"]
    ours, ref = {}, {}
    for side in ("R", "T"):
        ours[side] = np.array(
            [
                sum(efficiency[f"{side}{m:+d},+0 {pol}"] for pol in ("TE", "TM"))
                for m in orders
            ]
        )
        ref[side] = np.array([pc.F2_RCWA["G0"]["TE"][(side, int(m))] for m in orders])
    return {
        "order": orders,
        "reflected": ours["R"],
        "transmitted": ours["T"],
        "reflected_rcwa": ref["R"],
        "transmitted_rcwa": ref["T"],
    }


def draw(data, save):
    """Grouped bars of the efficiencies, the RCWA values as ink markers."""
    import numpy as np
    from gfem_recipe_figures import new_figure

    fig = new_figure(3.0)
    ax = fig.subplots()
    ink = "#262626"
    x = np.arange(len(data["order"]))
    width = 0.36
    for shift, key, label in (
        (-width / 2, "reflected", "reflected (into the air)"),
        (width / 2, "transmitted", "transmitted (into the substrate)"),
    ):
        ax.bar(x + shift, data[key], width, label=label)
        ax.plot(
            x + shift,
            data[f"{key}_rcwa"],
            "o",
            color=ink,
            markersize=4,
            linestyle="none",
        )
    ax.plot([], [], "o", color=ink, markersize=4, label="RCWA")
    ax.set_xticks(x, [f"{m:+d}" if m else "0" for m in data["order"]])
    ax.set_xlabel("diffraction order $m$ (dimensionless)")
    ax.set_ylabel("efficiency (dimensionless)")
    ax.set_ylim(0.0, 0.75)  # head room above the tallest bar for the legend
    ax.legend(loc="upper right")
    save(
        fig,
        dimensionless=(
            "diffraction order $m$ (dimensionless)",
            "efficiency (dimensionless)",
        ),
        alt=(
            "Bars of the efficiency of orders -1, 0 and +1 of a ridge grating: "
            "reflected 0.003, 0.047 and 0.003, transmitted 0.258, 0.431 and 0.258, "
            "with the frozen RCWA values as markers on top of each bar"
        ),
    )
