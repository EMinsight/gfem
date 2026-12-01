"""Retrieved permittivity of a layer of lines against the form-birefringence limits."""

SECTION = "Retrieve"
STAND_IN = (
    "a layer of ε = 4 lines 0.1 µm wide and 0.2 µm tall at a 0.2 µm pitch, "
    "running along e2"
)


def build_stand_in(workdir):
    """Write the page's ``rod_cell.msh``."""
    from recipe_stand_ins import rod_cell

    rod_cell(workdir)


def compute(ns):
    r"""The page's retrieved $\varepsilon_{11}$ and $\varepsilon_{22}$ and the limits.

    The reference is the zeroth-order effective medium of a lamellar mixture of
    filling fraction $f = 1/2$ (lines 0.1 µm wide at a 0.2 µm pitch):
    $\varepsilon_\perp = (f/\varepsilon + 1 - f)^{-1}$ for $\mathbf{E}$ across the
    lines and $\varepsilon_\parallel = f\varepsilon + 1 - f$ along them.
    """
    import numpy as np
    from recipe_stand_ins import ROD_EPS, ROD_PITCH, ROD_WIDTH
    from scipy.constants import c

    em = ns["em"]
    eps = ROD_EPS
    fill = ROD_WIDTH / ROD_PITCH
    return {
        "wavelength_um": c / np.asarray(em.frequency, dtype=float) * 1e6,
        "permittivity": np.asarray(em.permittivity).real,
        "perpendicular": np.array(1.0 / (fill / eps + 1.0 - fill)),
        "parallel": np.array(fill * eps + 1.0 - fill),
    }


def draw(data, save):
    """Re of both retrieved permittivities against wavelength, limits dashed."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(3.0)
    ax = fig.subplots()
    ink = "#262626"
    wavelength = data["wavelength_um"]
    for column, limit, label in (
        (0, "perpendicular", r"$\mathbf{E}$ across the lines, $\varepsilon_{11}$"),
        (1, "parallel", r"$\mathbf{E}$ along the lines, $\varepsilon_{22}$"),
    ):
        ax.plot(
            wavelength, data["permittivity"][:, column], "o-", markersize=4, label=label
        )
        ax.axhline(float(data[limit]), color=ink, lw=1.0, ls="--")
    ax.plot([], [], "--", color=ink, lw=1.0, label="zeroth-order limits")
    ax.set_xlabel("wavelength (µm)")
    ax.set_ylabel(r"$\operatorname{Re}\,\varepsilon$ (dimensionless)")
    ax.legend(loc="center right")
    save(
        fig,
        dimensionless=(r"$\operatorname{Re}\,\varepsilon$ (dimensionless)",),
        alt=(
            "Retrieved relative permittivity of a layer of lines against wavelength "
            "from 0.83 to 1.25 micrometres: 1.64 to 1.66 for the field across the "
            "lines and 2.62 to 2.54 along them, each close to its zeroth-order limit "
            "of 1.6 and 2.5"
        ),
    )
