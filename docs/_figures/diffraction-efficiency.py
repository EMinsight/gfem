"""Reflectance, transmittance and absorptance of a lossy grating against angle."""

STAND_IN = (
    "a grating of ε = 4 ridges (tan δ = 0.01) 0.6 µm wide and 0.3 µm tall on "
    "ε = 2.25, in a 1.2 by 0.4 µm cell"
)

FIGURES = {
    "diffraction-efficiency": {
        "height": 3.0,
        "alt": (
            "Reflectance, transmittance and absorptance of a lossy ridge "
            "grating against the angle of incidence from 0 to 40 degrees at a "
            "wavelength of 1 micrometre: transmittance stays between 0.87 and "
            "0.93, reflectance between 0.05 and 0.08 and absorptance between "
            "0.02 and 0.05"
        ),
        "dimensionless": ("power fraction (dimensionless)",),
    },
}


def build_stand_in(workdir):
    """Write the page's ``grating_cell.msh``."""
    from recipe_stand_ins import grating_cell

    grating_cell(workdir)
