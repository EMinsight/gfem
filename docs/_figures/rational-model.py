"""The rational model against the solved S, and its exact step against the data's."""

SECTION = "The step a transient must reproduce"

END_NS = 6.0  # the step plot stops here; the record runs to 10 ns


def compute(ns):
    """$|S_{11}|$ and $|S_{21}|$ of the solve and the model, and their steps."""
    import numpy as np

    s, rational, step = ns["s"], ns["rational"], ns["step"]
    frequency = np.asarray(s.frequency)
    modelled = np.asarray(rational.network(frequency).values)
    solved = np.asarray(s.values)
    time = np.asarray(step.time)
    keep = (time >= 0.0) & (time <= END_NS * 1e-9)
    return {
        "frequency_ghz": frequency / 1e9,
        "s11": solved[:, 0, 0],
        "s21": solved[:, 1, 0],
        "model_s11": modelled[:, 0, 0],
        "model_s21": modelled[:, 1, 0],
        "poles": np.array(int(rational.poles.size)),
        "error": np.array(float(rational.error)),
        "time_ns": time[keep] * 1e9,
        "step_data": np.asarray(step.values)[keep, 1, 0].real,
        "step_model": np.asarray(rational.step_response(time[keep]).values)[
            :, 1, 0
        ].real,
    }


def draw(data, save):
    """The spectrum, then the step."""
    draw_spectrum(data, save)
    draw_step(data, save)


def draw_spectrum(data, save):
    """|S11| and |S21| in dB: the solve as lines, the model dashed over them."""
    import numpy as np
    from gfem_recipe_figures import new_figure

    fig = new_figure(3.4)
    ax = fig.subplots()
    f = data["frequency_ghz"]
    for key, name in (("s11", "$S_{11}$"), ("s21", "$S_{21}$")):
        ax.plot(f, 20 * np.log10(np.abs(data[key])), "-", label=name)
        ax.plot(
            f,
            20 * np.log10(np.abs(data[f"model_{key}"])),
            "--",
            color="#262626",
            lw=0.8,
        )
    ax.plot([], [], "--", color="#262626", lw=0.8, label="rational model")
    ax.set_xlabel("frequency (GHz)")
    ax.set_ylabel("$|S|$ (dB)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    save(
        fig,
        alt=(
            "Magnitude of S11 and S21 of the ceramic line from 0.05 to 20 GHz in dB, "
            "the solve and the 24-pole rational model over it: they cannot be "
            "told apart"
        ),
    )


def draw_step(data, save):
    """The transmitted step: the model's exact response and the windowed data."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    ax.plot(data["time_ns"], data["step_data"], label="data, windowed")
    ax.plot(
        data["time_ns"],
        data["step_model"],
        "--",
        color="#262626",
        lw=0.9,
        label="model, exact",
    )
    ax.set_xlabel("time (ns)")
    ax.set_ylabel("transmitted step (wave ratio)")
    ax.legend(loc="lower right")
    save(
        fig,
        "step",
        dimensionless=("transmitted step (wave ratio)",),
        alt=(
            "Transmitted step of the ceramic line against time from 0 to 6 ns, the "
            "windowed data and the rational model's exact step: they differ while the "
            "edges pass and agree after 3 ns"
        ),
    )
