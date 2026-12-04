"""Retrieved permittivity of a layer of lines against the form-birefringence limits."""

STAND_IN = (
    "a layer of ε = 4 lines 0.1 µm wide and 0.2 µm tall at a 0.2 µm pitch, "
    "running along e2"
)

FIGURES = {
    "effective-medium": {
        "height": 3.0,
        "alt": (
            "Retrieved relative permittivity of a layer of lines against "
            "wavelength from 0.83 to 1.25 micrometres: 1.64 to 1.66 for the "
            "field across the lines and 2.62 to 2.54 along them, each close to "
            "its zeroth-order limit of 1.6 and 2.5"
        ),
        "dimensionless": ("$\\operatorname{Re}\\,\\varepsilon$ (dimensionless)",),
    },
}


def build_stand_in(workdir):
    """Write the page's ``rod_cell.msh``."""
    from recipe_stand_ins import rod_cell

    rod_cell(workdir)
