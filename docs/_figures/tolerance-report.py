"""The report's effect of each parameter at its tolerance, on each quantity."""

FIGURES = {
    "tolerance-report": {
        "height": 2.8,
        "alt": (
            "Bars of the change of the transmitted power at 5 and 8 GHz when "
            "each parameter moves by its tolerance: at 5 GHz the permittivity "
            "lowers it by 0.06 and the edge bias raises it by 0.035; at 8 GHz "
            "the edge bias lowers it by 0.058 and the permittivity by 0.026"
        ),
        "dimensionless": (
            r"change of $|S_{21}|^2$ at $+$tolerance (dimensionless)",
            "parameter",
        ),
    },
}
