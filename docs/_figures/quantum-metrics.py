"""The dispersive shift of the page's qubit against its frequency, as L_J is swept."""

STAND_IN = (
    "the transmon tutorial's two-pad qubit in an 8 x 34 x 28 mm box cavity; "
    "L_J swept for the curve"
)

FIGURES = {
    "quantum-metrics": {
        "height": 2.9,
        "alt": (
            "Dispersive shift chi over 2 pi in megahertz against the dressed "
            "qubit frequency in gigahertz, for junction inductances from 6 to "
            "12 nanohenry: the diagonalized curve and the first-order curve, "
            "which lies away from it"
        ),
    },
}


def build_stand_in(workdir):
    """Write the page's ``transmon.msh``: the tutorial's, pad faces joined."""
    from recipe_stand_ins import transmon_pads

    transmon_pads(workdir)
