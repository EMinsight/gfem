"""Reflectance, transmittance and absorptance of a lossy grating against angle."""

SECTION = "Sweep the incidence angle"
STAND_IN = (
    "a grating of ε = 4 ridges (tan δ = 0.01) 0.6 µm wide and 0.3 µm tall on "
    "ε = 2.25, in a 1.2 by 0.4 µm cell"
)


def build_stand_in(workdir):
    """Write the page's ``grating_cell.msh``."""
    from recipe_stand_ins import grating_cell

    grating_cell(workdir)


def compute(ns):
    """The unpolarized power balance of the sweep, at the page's centre frequency."""
    import numpy as np

    bal = ns["bal"]
    sweep = ns["sweep"]
    centre = len(bal.frequency) // 2  # the page's f, a wavelength of 1 um
    out = {
        "theta": np.degrees(np.asarray(sweep.theta, dtype=float)),
        "frequency": np.asarray(bal.frequency, dtype=float)[centre : centre + 1],
    }
    for name in ("reflectance", "transmittance", "absorptance"):
        out[name] = np.asarray(getattr(bal, name), dtype=float)[:, centre]
    return out


def draw(data, save):
    """R, T and A against the angle of incidence, markers at the solved angles."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(3.0)
    ax = fig.subplots()
    for key, label in (
        ("reflectance", "$R$"),
        ("transmittance", "$T$"),
        ("absorptance", "$A$"),
    ):
        ax.plot(data["theta"], data[key], "o-", markersize=4, label=label)
    ax.set_xticks(data["theta"])  # the solved angles
    ax.set_xlabel("angle of incidence $\\theta$ (°)")
    ax.set_ylabel("power fraction (dimensionless)")
    ax.legend(loc="center right")
    save(
        fig,
        dimensionless=("power fraction (dimensionless)",),
        alt=(
            "Reflectance, transmittance and absorptance of a lossy ridge grating "
            "against the angle of incidence from 0 to 40 degrees at a wavelength of "
            "1 micrometre: transmittance stays between 0.87 and 0.93, reflectance "
            "between 0.05 and 0.08 and absorptance between 0.02 and 0.05"
        ),
    )
