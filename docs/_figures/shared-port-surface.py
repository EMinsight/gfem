"""The TE0 and TM0 modes of the strip's port: the field the two ports share."""

HEAVY = True  # a driven solve of four wave ports on 173 280 tetrahedra
STAND_IN = (
    "a 500 by 220 nm silicon strip in oxide, cut by a 3 µm oxide-filled "
    "design gap, in a 5 by 5 by 2.2 µm box"
)

FIGURES = {
    "shared-port-surface": {
        "height": 2.6,
        "alt": (
            "Electric field magnitude of the TE0 and TM0 modes of a 500 nm by "
            "220 nm silicon strip on the port face, with arrows of the transverse "
            "field at the instant of its peak: TE0 points along the wafer, "
            "TM0 normal to it"
        ),
    },
}


def build_stand_in(workdir):
    """Write the page's ``strip.msh``: the straight strip with its design gap."""
    from recipe_stand_ins import straight_strip

    straight_strip(workdir)
