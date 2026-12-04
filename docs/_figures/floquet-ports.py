"""Efficiency of each diffraction order of a ridge grating against a frozen RCWA."""

STAND_IN = (
    "a grating of ε = 4 ridges 0.6 µm wide and 0.3 µm tall on ε = 2.25, "
    "in a 1.2 by 0.4 µm cell"
)

FIGURES = {
    "floquet-ports": {
        "height": 3.0,
        "alt": (
            "Bars of the efficiency of orders -1, 0 and +1 of a ridge grating: "
            "reflected 0.003, 0.047 and 0.003, transmitted 0.258, 0.431 and "
            "0.258, with the frozen RCWA values as markers on top of each bar"
        ),
        "dimensionless": (
            "diffraction order $m$ (dimensionless)",
            "efficiency (dimensionless)",
        ),
    },
}


def build_stand_in(workdir):
    """Write the page's ``slab_cell.msh`` and ``grating_cell.msh``."""
    from recipe_stand_ins import grating_cell, slab_cell

    slab_cell(workdir)
    grating_cell(workdir)
