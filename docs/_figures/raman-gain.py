"""The Raman gain of the silicon wire across its 15.6 THz line."""

SECTION = "Pump loss and the Stokes column"


def compute(ns):
    """The Stokes gain at 1.55 um for pumps across the silicon line, TE0 and TM0.

    One `PortMode` grid holds the Stokes frequency and 41 pumps within 0.4 THz of
    the line; the gain matrix of the page's silicon model gives the Stokes row.
    """
    import numpy as np

    import gfem

    f_s = ns["f_s"]
    pumps = ns["f_si"] + np.linspace(-0.4e12, 0.4e12, 41)
    waves = np.concatenate([[f_s], pumps])
    out = {"shift_thz": (pumps - f_s) * 1e-12}
    for name, number in (("te", 1), ("tm", 2)):
        mode = gfem.solve(
            ns["model"],
            gfem.PortMode("wg", waves, mode=number),
            options=ns["options"],
        )
        gain = gfem.raman_gain(ns["silicon_only"], mode).gain
        out[f"{name}_gain"] = np.asarray(gain)[0, 1:]
    out["page_thz"] = np.array((ns["f_si"] - f_s) * 1e-12)
    out["page_te"] = np.array(float(ns["gain"][0, 1]))
    return out


def draw(data, save):
    """TE0 and TM0 gain against the pump's shift from the Stokes wave."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    ax.plot(data["shift_thz"], data["te_gain"], label="TE0")
    ax.plot(data["shift_thz"], data["tm_gain"], label="TM0")
    (mark,) = ax.plot(
        [float(data["page_thz"])],
        [float(data["page_te"])],
        "o",
        markersize=4,
        label="page's TE0 row",
    )
    mark.set_color("#262626")
    ax.set_xlabel("pump shift from the Stokes wave (THz)")
    ax.set_ylabel("Stokes gain (1/(W m))")
    ax.legend(loc="upper right")
    save(
        fig,
        alt=(
            "Raman gain of the silicon wire for its TE0 and TM0 modes against the "
            "pump's frequency shift across the 15.6 THz line, a Lorentzian about "
            "100 GHz wide, the TE0 peak near 1750 per watt per metre"
        ),
    )
