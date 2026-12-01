r"""The index and loss of the PN rib against reverse bias, and its junction figures."""

SECTION = "Capacitance, resistance and bandwidth"


def compute(ns):
    r"""The shifts against 0 V, the exact point at the last bias, $C'$ and $f_{RC}$."""
    import numpy as np

    volts = np.asarray(ns["volts"])
    dn = np.asarray(ns["dn"])
    point = ns["point"]
    return {
        "reverse_v": -volts,
        "delta_n": dn - dn[0],
        "loss_db_cm": np.asarray(ns["loss"]),
        "exact_v": np.array(-volts[point]),
        "exact_delta_n": np.array(ns["dn_exact"] - dn[0]),
        "exact_loss": np.array(float(ns["loss_exact"])),
        "c_nf_m": np.asarray(ns["c_per_length"]) * 1e9,  # F/m -> nF/m
        "f_rc_ghz": np.asarray(ns["f_rc"]) * 1e-9,
    }


def draw(data, save):
    """The optical shift and loss, then the junction's electrical figures."""
    draw_optical(data, save)
    draw_electrical(data, save)


def draw_optical(data, save):
    r"""$\Delta n_\mathrm{eff}$ and the loss, first order and the exact point."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(4.2)
    top, bottom = fig.subplots(2, 1, sharex=True)
    v = data["reverse_v"]
    for ax, key, exact, scale in (
        (top, "delta_n", "exact_delta_n", 1e4),
        (bottom, "loss_db_cm", "exact_loss", 1.0),
    ):
        ax.plot(v, data[key] * scale, "o-", markersize=4)
        (mark,) = ax.plot(
            [float(data["exact_v"])],
            [float(data[exact]) * scale],
            "x",
            markersize=7,
            label="exact solve",
        )
        mark.set_color("#262626")
    top.set_ylabel(r"$\Delta n_\mathrm{eff}$ ($10^{-4}$)")
    bottom.set_ylabel("loss (dB/cm)")
    bottom.set_xlabel("reverse bias $-V$ (V)")
    top.legend(loc="lower right")
    top.label_outer()
    save(
        fig,
        dimensionless=(r"$\Delta n_\mathrm{eff}$ ($10^{-4}$)",),
        alt=(
            "Change of the effective index and loss of a silicon PN rib waveguide "
            "against reverse bias from 0 to 4 volts, the index rising and the loss "
            "falling, with the exact solve at 4 volts"
        ),
    )


def draw_electrical(data, save):
    """$C'$ and $f_{RC}$ against the reverse bias."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(4.2)
    top, bottom = fig.subplots(2, 1, sharex=True)
    v = data["reverse_v"]
    top.plot(v, data["c_nf_m"], "o-", markersize=4)
    bottom.plot(v, data["f_rc_ghz"], "o-", markersize=4)
    top.set_ylabel("capacitance $C'$ (nF/m)")
    bottom.set_ylabel("bandwidth $f_{RC}$ (GHz)")
    bottom.set_xlabel("reverse bias $-V$ (V)")
    top.label_outer()
    save(
        fig,
        "junction",
        alt=(
            "Junction capacitance per length falling and intrinsic RC bandwidth "
            "rising with reverse bias from 0 to 4 volts for the silicon PN rib"
        ),
    )
