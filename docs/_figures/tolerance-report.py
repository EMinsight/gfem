r"""The report's effect of each parameter at its tolerance, on each quantity."""

SECTION = "The script"


def compute(ns):
    r"""$J_{ij} t_j$ of the report: the change of each quantity at $+t_j$."""
    import numpy as np

    report = ns["report"]
    return {
        "parameters": np.array(report.parameters),
        "quantities": np.array(report.quantities),
        "tolerance": np.array([report.tolerance[p] for p in report.parameters]),
        "effect": np.asarray(report.effect),
    }


def draw(data, save):
    """Horizontal bars, one group per parameter and one bar per quantity."""
    import numpy as np
    from gfem_recipe_figures import new_figure

    parameters = [str(p) for p in data["parameters"]]
    quantities = [str(q) for q in data["quantities"]]
    labels = {
        "edge bias": "edge bias\n±{:g} mm".format(
            1e3 * float(data["tolerance"][parameters.index("edge bias")])
        ),
        "eps_r": "$\\varepsilon_r$\n±{:g}".format(
            float(data["tolerance"][parameters.index("eps_r")])
        ),
    }
    fig = new_figure(2.8)
    ax = fig.subplots()
    rows = np.arange(len(parameters))
    height = 0.8 / len(quantities)
    for k, name in enumerate(quantities):
        shift = (k - 0.5 * (len(quantities) - 1)) * height
        ax.barh(
            rows + shift,
            data["effect"][k],
            height=0.9 * height,
            color=f"C{k}",
            label=name.replace("|S21|²", "$|S_{21}|^2$"),
        )
    ax.set_axisbelow(True)  # the grid runs under the bars
    ax.axvline(0.0, color="#262626", lw=0.8)
    ax.set_yticks(rows, [labels.get(p, p) for p in parameters])
    ax.invert_yaxis()
    ax.set_xlabel(r"change of $|S_{21}|^2$ at $+$tolerance (dimensionless)")
    ax.set_ylabel("parameter")  # a category axis, not a quantity
    ax.grid(visible=False, axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save(
        fig,
        dimensionless=(
            r"change of $|S_{21}|^2$ at $+$tolerance (dimensionless)",
            "parameter",
        ),
        alt=(
            "Bars of the change of the transmitted power at 5 and 8 GHz when each "
            "parameter moves by its tolerance: at 5 GHz the permittivity lowers it by "
            "0.06 and the edge bias raises it by 0.035; at 8 GHz the edge bias lowers "
            "it by 0.058 and the permittivity by 0.026"
        ),
    )
