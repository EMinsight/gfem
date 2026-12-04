"""Where the oxide's permittivity moves the mutual capacitance, and the check."""

STAND_IN = (
    "a 1 µm strip electrode on the oxide-nitride interface under a full top "
    "electrode, oxide 0.5 µm, nitride 0.25 µm"
)


def build_stand_in(workdir):
    """Write the page's ``stack.msh``: a strip between the oxide and the nitride."""
    from recipe_stand_ins import strip_stack

    strip_stack(workdir)


FIGURES = {
    "capacitance-gradient": {
        "height": 2.5,
        "alt": (
            "Gradient of the mutual capacitance with respect to the permittivity "
            "of each oxide element, on a section 4 µm wide and 0.5 µm high: it "
            "is confined to the edges of the strip electrode on the oxide's top "
            "face and nearly zero elsewhere"
        ),
    },
    "capacitance-gradient-check": {
        "height": 2.8,
        "dimensionless": ("step $h$", "relative gap to the adjoint"),
        "alt": (
            "Relative gap between the adjoint directional derivative and a "
            "central difference of the mutual capacitance against the step, on "
            "logarithmic axes from 1e-7 to 1: a V shape with round-off on the "
            "left and truncation on the right"
        ),
    },
}
