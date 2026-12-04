"""The first mode of the suspended plate, vibrating: displacement and outline."""

# The pages print four significant digits: 1e-3 relative covers the rounding, as
# the page's own test does.
TOLERANCE = 1e-3

FIGURES = {
    "mechanical-modes": {
        "height": 1.9,
        "dimensionless": (r"$\mathrm{Re}\,u_y\,/\,\max|u|$",),
        "alt": (
            "Vertical displacement of the first mode of a 0.5 um thick glass plate "
            "(974.6 MHz, wavenumber 2 rad per um "
            "along the guide) over one period: "
            "the 3 um suspended film moves up and down as a whole between the two "
            "clamped frames, and the warped outline shows the motion enlarged"
        ),
    },
}
