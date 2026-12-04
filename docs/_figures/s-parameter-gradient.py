"""The passband the objective averages, and where the permittivity moves it."""

STAND_IN = (
    "a gap-coupled half-wave line, 12.4 mm long, in ε = 4.4 above a ground "
    "plane, between 50 Ω lumped ports"
)


def build_stand_in(workdir):
    """Write the page's ``filter.msh``: the line resonator, 6 912 tets, in µm."""
    from recipe_stand_ins import filter_line

    filter_line(workdir)


FIGURES = {
    "s-parameter-gradient": {
        "height": 2.9,
        "dimensionless": (r"$|S_{21}|^2$",),
        "alt": (
            "Transmission power of a gap-coupled half-wave line between 4 and "
            "6 GHz on 21 points: a passband peaks near 4.9 GHz at about 0.9 and "
            "falls below 0.1 at the edges of the band"
        ),
    },
    "s-parameter-gradient-gradient": {
        "height": 3.0,
        "dimensionless": (r"$10^{3}\,\partial J/\partial\varepsilon_r$ per column",),
        "alt": (
            "Gradient of the mean transmission deficit with respect to the "
            "permittivity, summed over the thickness of each column of cells, on "
            "the plan of the line: negative stripes at the two gaps and positive "
            "values towards the "
            "resonator ends"
        ),
    },
}
