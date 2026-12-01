"""The brightness of the poled ridge at four lengths, and the joint spectrum."""

SECTION = "Compared with published sources"


def compute(ns):
    """Brightness against signal frequency at four lengths, and the joint spectrum."""
    import warnings

    import numpy as np

    import gfem

    source, spectrum = ns["source"], ns["spectrum"]
    out = {
        "signal_thz": np.asarray(source.signal_frequency) * 1e-12,
        "lengths_mm": np.array([3.5, 5.0, 7.0, 14.0]),
    }
    curves = []
    with warnings.catch_warnings():
        # the longest guide is near the high-gain limit on purpose
        warnings.simplefilter("ignore", gfem.HighGainWarning)
        for mm in out["lengths_mm"]:
            density = source.spectral_brightness(
                mm * 1e-3, ns["power"], period=ns["period"]
            )
            curves.append(np.asarray(density))
    out["density"] = np.array(curves)  # pairs/(s Hz)
    out["idler_thz"] = np.asarray(spectrum.idler_frequency) * 1e-12
    out["jsa_signal_thz"] = np.asarray(spectrum.signal_frequency) * 1e-12
    out["jsa"] = np.abs(np.asarray(spectrum.jsa)) ** 2  # 1/Hz^2
    return out


def draw(data, save):
    """The brightness for four lengths, then the joint spectral intensity."""
    draw_brightness(data, save)
    draw_jsa(data, save)


def draw_brightness(data, save):
    """Pairs per second and per MHz of signal against the signal frequency."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.9)
    ax = fig.subplots()
    for mm, curve in zip(data["lengths_mm"], data["density"], strict=True):
        ax.plot(
            data["signal_thz"], curve * 1e6, label=f"{mm:g} mm"
        )  # per Hz -> per MHz
    ax.set_xlabel("signal frequency (THz)")
    ax.set_ylabel("spectral brightness (pairs/(s MHz))")
    ax.legend(loc="upper right")
    save(
        fig,
        alt=(
            "Spectral brightness of a poled lithium niobate ridge pumped at 1 mW "
            "against signal frequency for guide lengths of 3.5, 5, 7 and 14 mm, "
            "growing and narrowing with the length"
        ),
    )


def draw_jsa(data, save):
    """$|f|^2$ of the pulse, the signal frequency down and the idler across."""
    import numpy as np
    from gfem_recipe_figures import field_map, new_figure

    idler, signal = data["idler_thz"], data["jsa_signal_thz"]
    jsa = data["jsa"] / data["jsa"].max()
    fig = new_figure(3.6)
    ax = fig.subplots()
    field_map(
        ax,
        (idler[0], idler[-1], signal[0], signal[-1]),
        jsa,
        "magnitude",
        label="$|f|^2$ relative to its peak (dimensionless)",
    )
    ax.set_xlabel("idler frequency (THz)")
    ax.set_ylabel("signal frequency (THz)")
    ax.set_aspect("equal")
    # zoom on where the intensity exceeds 1e-2 of its peak, plus a margin
    # (the 1e-3 level fills the whole grid)
    rows, cols = np.nonzero(jsa > 1e-2)
    lo = min(idler[cols].min(), signal[rows].min()) - 1.0
    hi = max(idler[cols].max(), signal[rows].max()) + 1.0
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    save(
        fig,
        "jsa",
        alt=(
            "Joint spectral intensity of the photon pairs made by a 1 ps pulse in "
            "the 5 mm poled ridge, a narrow ridge along the line of constant "
            "pump frequency across a 28 THz band"
        ),
    )
