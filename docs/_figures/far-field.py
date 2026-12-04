"""The strip dipole's directivity in two planes and the power flow it sends out."""

FIGURES = {
    "far-field": {
        "height": 2.9,
        "dimensionless": ("directivity $D$ (dimensionless)",),
        "alt": (
            "Directivity of a strip dipole two thirds of a wavelength long against "
            "the angle, in the plane of the strip from the z axis and in the plane "
            "across it: two lobes of peak 2.3 in the first and between 1.4 and 1.7 in "
            "the second, no radiation along the strip"
        ),
    },
    "far-field-field": {
        # The streamlines of the power flow: ten seeds on a ring round the feed.
        "vectors": [
            {
                "style": "tubes",
                "quantity": "power flow",
                "phase": None,
                "colour": "ink",
                "grid": [10],
            }
        ],
        "alt": (
            "Magnitude of the electric field of a strip dipole across its feed, "
            "with streamlines of the power flow leaving the feed radially: the "
            "field is strongest at the feed and along the strip"
        ),
    },
}
