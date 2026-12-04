"""Where the substrate's permittivity lowers the resonator's frequency."""

STAND_IN = (
    "a 5.5 mm half-wave stripline resonator in a silicon-filled copper box; "
    "frequency gradient only"
)


def build_stand_in(workdir):
    """Write the page's ``resonator.msh``: the stripline in its box, 24 576 tets."""
    from recipe_stand_ins import resonator_box

    resonator_box(workdir)


FIGURES = {
    "eigenmode-gradient": {
        "height": 2.7,
        "alt": (
            "Sensitivity of the first eigenfrequency to the substrate permittivity "
            "on the plan of an 8 by 3 millimetre box, with the strip outlined: "
            "strongest under the strip's two open ends and weak elsewhere"
        ),
    },
}
