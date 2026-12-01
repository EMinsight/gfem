"""The reflection of the layer that closes the line, over its band."""

SECTION = "Close a line with a layer"

SPAN = 2.0  # the sweep runs from f0 to SPAN f0
POINTS = 11


def compute(ns):
    """$|S_{11}|$ on a grid of $f/f_0$, and at the page's two frequencies."""
    import numpy as np

    import gfem

    f0, model, options = ns["f0"], ns["model"], ns["options"]
    ratio = np.linspace(1.0, SPAN, POINTS)
    swept = gfem.solve(model, gfem.Driven(frequency=ratio * f0), options=options)
    printed = ns["result"]
    return {
        "f0_thz": np.array(f0 / 1e12),
        "ratio": ratio,
        "s11": np.abs(np.asarray(swept.s["p1", "p1"])),
        "printed_ratio": np.asarray(printed.frequency) / f0,
        "printed_s11": np.abs(np.asarray(printed.s["p1", "p1"])),
        "target": np.array(1e-2),
    }


def draw(data, save):
    """$|S_{11}|$ on a log axis against $R_0^{f/f_0}$, the page's points marked."""
    from gfem_recipe_figures import new_figure

    f0 = float(data["f0_thz"])
    fig = new_figure(3.0)
    ax = fig.subplots()
    ax.semilogy(data["ratio"] * f0, data["s11"], label="solve")
    (dots,) = ax.semilogy(
        data["printed_ratio"] * f0,
        data["printed_s11"],
        "o",
        markersize=4,
        label="printed",
    )
    dots.set_color("#262626")
    fine = [data["ratio"][0], data["ratio"][-1]]
    ax.semilogy(
        [r * f0 for r in fine],
        [float(data["target"]) ** r for r in fine],
        "--",
        color="#262626",
        lw=0.8,
        label=r"$R_0^{\,f/f_0}$",
    )
    ax.set_xlabel("frequency (THz)")
    ax.set_ylabel("$|S_{11}|$ (dimensionless)")
    ax.legend(loc="lower left")
    save(
        fig,
        dimensionless=("$|S_{11}|$ (dimensionless)",),
        alt=(
            "Reflection |S11| of a line closed by a perfectly matched layer with a "
            "target reflection of 1e-2 at 300 THz, on a logarithmic axis from 300 to "
            "600 THz: it falls as the target raised to the power f over f0 down to a "
            "mesh floor near 1e-4, and the two printed points sit on it"
        ),
    )
