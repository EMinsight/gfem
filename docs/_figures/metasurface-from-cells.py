"""Phase and transmission of a ridge cell against its width, samples and interpolant."""

STAND_IN = (
    "silicon nitride ridges 0.6 µm tall at a 0.3 µm pitch on glass, infinite along e2"
)

FIGURES = {
    "metasurface-from-cells": {
        "height": 4.2,
        "alt": (
            "Phase and transmittance of the specular order of a silicon nitride "
            "ridge cell against ridge width from 70 to 230 nanometres at 532 "
            "and 633 nanometres: the phase, relative to the narrowest ridge, "
            "falls by about 170 degrees at 532 nm and 150 at 633 nm, the "
            "transmittance stays between 0.83 and 0.98, and the interpolating "
            "lines pass through the 21 solved widths"
        ),
        "dimensionless": ("$|t|^2$ (dimensionless)",),
    },
}


def build_stand_in(workdir):
    """Write the page's ``ridge_cell.msh``."""
    from recipe_stand_ins import ridge_cell

    ridge_cell(workdir)
