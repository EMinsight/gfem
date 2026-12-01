"""The fitted law against the table of gold's $n$ and $k$."""

SECTION = "How good the fit is"
SKIP = ("Give the law to a model",)  # reads a mesh the page does not ship

POINTS = (
    400  # wavelengths of the law's curve, a hundred times the table's feature scale
)


def compute(ns):
    """The table's rows and the law's $n$ and $k$ on a dense wavelength grid."""
    import numpy as np
    from scipy.constants import c

    wavelength, rows, fit = ns["wavelength"], ns["rows"], ns["fit"]
    dense = np.linspace(wavelength[rows].min(), wavelength[rows].max(), POINTS)
    index = np.sqrt(np.asarray(fit.law(c / (dense * 1e-6))))  # n - ik
    return {
        "table_um": wavelength[rows],
        "table_n": ns["n"][rows],
        "table_k": ns["k"][rows],
        "law_um": dense,
        "law_n": index.real,
        "law_k": -index.imag,
    }


def draw(data, save):
    """$n$ over $k$ against the wavelength: the table as dots, the law as a line."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(4.0)
    top, bottom = fig.subplots(2, 1, sharex=True)
    for ax, key, name in ((top, "n", "$n$"), (bottom, "k", "$k$")):
        (dots,) = ax.plot(
            data["table_um"],
            data[f"table_{key}"],
            "o",
            markersize=3.0,
            markerfacecolor="none",
            label="table",
        )
        dots.set_color("#262626")
        ax.plot(data["law_um"], data[f"law_{key}"], lw=1.2, label="fit")
        ax.set_ylabel(f"{name} (dimensionless)")
    top.set_yscale("log")  # n spans a decade: the gap at its minimum shows
    top.legend(loc="upper right")
    bottom.set_xlabel("wavelength (µm)")
    save(
        fig,
        dimensionless=("$n$ (dimensionless)", "$k$ (dimensionless)"),
        alt=(
            "Refractive index n and extinction coefficient k of gold from 0.4 to "
            "1.7 um, the table as dots and the fitted law as a line: k follows the "
            "table, and n, on a logarithmic axis, departs from it near 0.7 um where n "
            "is smallest"
        ),
    )
