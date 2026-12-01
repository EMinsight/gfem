"""The backward Brillouin gain of the wire's 24 modes nearest 18 GHz, and the peaks."""

SECTION = "The gain of every mode"

PUBLISHED = (
    (13.99, 890.0),
    (15.54, 860.0),
)  # GHz, 1/(W m): the page's two reference modes


def compute(ns):
    """Frequency (GHz) and gain (1/(W m)): total and the two mechanisms, per mode."""
    import numpy as np

    gain = ns["gain"]
    return {
        "frequency_ghz": np.asarray(ns["modes"].frequency) / 1e9,
        "total": np.asarray(gain.total),
        "moving_boundary": np.asarray(gain.moving_boundary),
        "photoelastic": np.asarray(gain.photoelastic),
        "published": np.array(PUBLISHED),
    }


def draw(data, save):
    """A stem per mode for the total gain, the two mechanisms as markers."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    f = data["frequency_ghz"]
    (dot,) = ax.plot(f, data["total"], "o", markersize=4, label="total")
    ax.vlines(f, 0.0, data["total"], lw=1.0, color=dot.get_color())
    ax.plot(f, data["moving_boundary"], "s", markersize=3.5, label="moving boundary")
    ax.plot(f, data["photoelastic"], "^", markersize=3.5, label="photoelastic")
    (ref,) = ax.plot(
        data["published"][:, 0],
        data["published"][:, 1],
        "x",
        markersize=7,
        label="published",
    )
    ref.set_color("#262626")
    ax.set_xlabel("mechanical frequency (GHz)")
    ax.set_ylabel(r"gain $G$ (1/(W m))")
    ax.legend(loc="upper right")
    save(
        fig,
        alt=(
            "Backward Brillouin gain of the 24 mechanical modes of the silicon wire "
            "nearest 18 GHz against their frequency from 10 to 29 GHz, with the "
            "moving-boundary "
            "and photoelastic parts of each, and the two published peaks near 14 "
            "and 15.5 GHz marked"
        ),
    )
