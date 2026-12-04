"""The partial cross sections of the Kerker sphere, and the field round it."""

FIGURES = {
    "multipoles": {
        "height": 2.9,
        "dimensionless": ("multipole degree $l$ (dimensionless)",),
        "alt": (
            "Electric and magnetic partial scattering cross sections of a sphere "
            "of index 3.5 at its first Kerker point, by multipole degree 1 to 3 "
            "on a logarithmic axis, solved with gfem and from the Mie series: the "
            "dipoles carry 0.19 square micrometres each and the quadrupoles are "
            "a thousandth of that"
        ),
    },
    "multipoles-field": {
        # The streamlines of the power flow: a 5 by 5 grid of seeds upstream.
        "vectors": [
            {
                "style": "tubes",
                "quantity": "power flow",
                "phase": None,
                "colour": "ink",
                "grid": [25],
            }
        ],
        "alt": (
            "Magnitude of the total electric field of a plane wave on a sphere of "
            "index 3.5 at its first Kerker point, in the plane of the wave, with "
            "streamlines of the power flow: the tubes run straight up the z axis, "
            "with the sphere's field around them"
        ),
    },
}
