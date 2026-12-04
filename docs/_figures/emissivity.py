"""Directional and hemispherical emissivity of a metal-backed film, closed form."""

STAND_IN = (
    "a flat 1.4 µm film (ε = 4, tan δ = 0.1) on a perfect conductor in a 2 µm cell"
)

FIGURES = {
    "emissivity": {
        "height": 3.0,
        "alt": (
            "Transverse-magnetic emissivity of a metal-backed lossy film "
            "against emission angle from 0 to 80 degrees at wavelengths of 8.3, "
            "10 and 12.5 micrometres: from 0.43, 0.51 and 0.37 at normal "
            "emission to 0.20, 0.15 and 0.12 at 80 degrees, the computed points "
            "on the closed-form curves"
        ),
        "dimensionless": ("TM emissivity (dimensionless)",),
    },
    "emissivity-hemispherical": {
        "height": 3.0,
        "alt": (
            "Hemispherical emissivity of the film against wavelength from 8.3 "
            "to 12.5 micrometres: it rises from 0.47 to 0.55 near 9.5 "
            "micrometres and falls to 0.32, the computed points on the "
            "closed-form curve"
        ),
        "dimensionless": ("$e_h$ (dimensionless)",),
    },
}


def build_stand_in(workdir):
    """Write the page's ``emitter_cell.msh``."""
    from recipe_stand_ins import emitter_cell

    emitter_cell(workdir)
