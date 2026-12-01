"""The half-wave voltage-length product: one arm, the push-pull pair, incident."""

SECTION = "Push-pull and the incident wave"


def compute(ns):
    r"""$V_\pi L$ in V cm at the three acoustic frequencies, three ways."""
    import numpy as np

    return {
        "frequency_ghz": np.asarray(ns["a"].acoustic_frequency) / 1e9,
        "one_arm": 100.0 * np.asarray(ns["a"].v_pi_l).real,
        "push_pull": np.asarray(ns["v_pi_l"]),
        "incident": np.asarray(ns["v_pi_l"]) * np.asarray(ns["refer"]),
    }


def draw(data, save):
    """One arm, the push-pull pair on the fingers' voltage and on the incident wave."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    f = data["frequency_ghz"]
    ax.plot(f, data["one_arm"], "o-", markersize=4, label="one arm")
    ax.plot(f, data["push_pull"], "o-", markersize=4, label="push-pull, on the fingers")
    ax.plot(f, data["incident"], "o-", markersize=4, label="push-pull, incident")
    ax.set_xlabel("acoustic frequency (GHz)")
    ax.set_ylabel(r"$V_\pi L$ (V cm)")
    ax.set_ylim(0.0, 13.0)  # room for the legend above the curves
    ax.legend(loc="upper left")
    save(
        fig,
        alt=(
            "Half-wave voltage-length product of the acousto-optic modulator at the "
            "three acoustic frequencies from 0.85 to 0.875 GHz: 8 to 9 V cm for one "
            "arm, 3.9 to 4.7 V cm for the push-pull pair against the fingers' "
            "voltage and 2.1 to 2.5 V cm against the incident wave"
        ),
    )
