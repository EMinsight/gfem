"""Which inputs set the conductance, and the pitch gradient against solves."""

SECTION = "The pitch, through a node map"

# Pitch scales around the page's 1. The conductance bends with the resonance, so
# the tangent holds over a percent or so: wider and the curvature shows.
SIGMAS = (0.99, 0.995, 1.0, 1.005, 1.01)
LABEL = r"$x\,\partial(\mathrm{Re}\,Y')/\partial x\,/\,\mathrm{Re}\,Y'$"


def compute(ns):
    r"""The elasticities of $\mathrm{Re}\,Y'$, and it against the pitch scale."""
    import numpy as np

    value = float(ns["value"])
    names = list(ns["pairs"])
    return {
        "names": np.array(names),
        "elasticity": np.array([float(ns["pairs"][n]) / value for n in names]),
        "sigma": np.array(SIGMAS),
        "conductance": np.array([float(ns["of_sigma"](s)) for s in SIGMAS]),
        "slope": np.array(float(ns["dg"])),
        "at_one": np.array(float(ns["g"])),
    }


def draw(data, save):
    """The elasticities, then the conductance against the pitch scale."""
    draw_elasticities(data, save)
    draw_pitch(data, save)


def draw_elasticities(data, save):
    r"""A bar per input: relative change of $\mathrm{Re}\,Y'$ per relative change."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    ax.barh([str(n) for n in data["names"]], data["elasticity"])
    ax.set_axisbelow(True)  # the grid runs under the bars
    ax.invert_yaxis()
    ax.axvline(0.0, color="#262626", lw=0.8)
    ax.set_xlabel(LABEL)
    ax.set_ylabel("input")
    save(
        fig,
        dimensionless=(LABEL, "input"),
        alt=(
            "Elasticity of the transducer's conductance at 0.86 GHz to each input: "
            "the piezoelectric tensor at plus 1.68, the stiffness at minus 1.13 and "
            "the density at plus 0.98 dominate; the permittivity, the quality "
            "factor and the fingers' moduli are below 0.03"
        ),
    )


def draw_pitch(data, save):
    """Solves at five pitch scales and the tangent the adjoint gives at 1."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    sigma = data["sigma"]
    ax.plot(sigma, data["conductance"], "o", markersize=4, label="solves")
    ax.plot(
        sigma,
        float(data["at_one"]) + float(data["slope"]) * (sigma - 1.0),
        "--",
        color="#262626",
        lw=0.9,
        label="adjoint gradient at 1",
    )
    ax.set_xlabel(r"pitch scale $\sigma$")
    ax.set_ylabel(r"$\mathrm{Re}\,Y'$ (S/m)")
    ax.legend()
    save(
        fig,
        "pitch",
        dimensionless=(r"pitch scale $\sigma$",),
        alt=(
            "Conductance of the transducer at 0.86 GHz against the pitch scale "
            "from 0.99 to 1.01: five solves follow the tangent that the adjoint "
            "gradient gives at 1"
        ),
    )
