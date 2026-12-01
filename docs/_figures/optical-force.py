"""The attraction between two silicon slabs against the gap between them."""

SECTION = "Force between two waveguides"
SKIP = ("Eigenmodes at 1 J",)  # needs a cavity mesh the page does not ship

GAPS_NM = (100, 150, 200, 250, 300, 350, 400)  # the page's 100 and 300 nm, and between


def compute(ns):
    """The force per guided power of the page's ``force_per_power``, in pN/um per mW."""
    import numpy as np

    pn_um_per_mw = 1e-3 * 1e6  # N/m per W -> pN/um per mW
    return {
        "gap_nm": np.array(GAPS_NM, float),
        "force": np.array(
            [ns["force_per_power"](gap * 1e-9) * pn_um_per_mw for gap in GAPS_NM]
        ),
    }


def draw(data, save):
    """The magnitude of the attraction, per unit length and per mW, on a log axis."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.9)
    ax = fig.subplots()
    ax.semilogy(data["gap_nm"], -data["force"], "o-", markersize=4)
    ticks = [0.2, 0.5, 1.0, 2.0, 5.0]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("gap (nm)")
    ax.set_ylabel("attraction (pN/µm per mW)")
    save(
        fig,
        alt=(
            "Attraction between two silicon slabs 220 nm wide in the bonding "
            "supermode, per micrometre of length and milliwatt of guided power, "
            "against the gap from 100 to 400 nm on a logarithmic axis: 4.76 pN at "
            "100 nm, falling by a factor 8 at 300 nm"
        ),
    )
