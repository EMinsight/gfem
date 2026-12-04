"""The two flexural modes of the clamped cantilever, as warped bodies."""

# The pages print four significant digits: 1e-3 relative covers the rounding, as
# the page's own test does.
TOLERANCE = 1e-3

FIGURES = {
    "mechanical-resonators": {
        # The warp: the displacement of the surface's 2747 nodes at phase 0.
        "vectors": [
            {
                "style": "warp",
                "quantity": "displacement",
                "phase": 0.0,
                "colour": "ink",
                "grid": [2747],
            }
        ],
        "alt": (
            "The vertical bending mode at 171.6 kHz, of a 100 um by 10 um by 2 um "
            "silica cantilever clamped at its anchor, seen from an oblique angle, "
            "drawn warped by its displacement and coloured by the vertical (z) "
            "displacement, red positive and blue negative"
        ),
    },
    "mechanical-resonators-overtone": {
        # The warp: the displacement of the surface's 2747 nodes at phase 0.
        "vectors": [
            {
                "style": "warp",
                "quantity": "displacement",
                "phase": 0.0,
                "colour": "ink",
                "grid": [2747],
            }
        ],
        "alt": (
            "The sideways bending mode at 849.6 kHz, of a 100 um by 10 um by 2 um "
            "silica cantilever clamped at its anchor, seen from an oblique angle, "
            "drawn warped by its displacement and coloured by the sideways (y) "
            "displacement, red positive and blue negative"
        ),
    },
}
