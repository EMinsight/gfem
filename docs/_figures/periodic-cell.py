"""The two lowest bands of the layered cell against the transfer-matrix roots."""

STAND_IN = (
    "a 10 mm period of ε = 2 (4 mm) and ε = 9 (6 mm) layers "
    "between PEC plates 1 mm apart"
)

FIGURES = {
    "periodic-cell": {
        "height": 3.0,
        "alt": (
            "The two lowest bands of a layered line cell against ka over pi "
            "from 0 to 1: the first rises from 0 to 5.2 GHz, the second falls "
            "from 11.2 to 7.2 GHz, leaving a gap, and the computed points lie "
            "on the transfer-matrix curves"
        ),
        "dimensionless": ("$ka/\\pi$",),
    },
}


def build_stand_in(workdir):
    """Write the page's ``bragg_cell.msh``: the cell the page describes, 60 tets."""
    from recipe_stand_ins import bragg_cell

    bragg_cell(workdir)
