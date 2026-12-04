"""The rational model against the solved S, and its exact step against the data's."""

FIGURES = {
    "rational-model": {
        "height": 3.4,
        "alt": (
            "Magnitude of S11 and S21 of the ceramic line from 0.05 to 20 GHz "
            "in dB, the solve and the 24-pole rational model over it: they "
            "cannot be told apart"
        ),
    },
    "rational-model-step": {
        "height": 2.8,
        "alt": (
            "Transmitted step of the ceramic line against time from 0 to 6 ns, "
            "the windowed data and the rational model's exact step: they differ"
            " while the edges pass and agree after 3 ns"
        ),
        "dimensionless": ("transmitted step (wave ratio)",),
    },
}
