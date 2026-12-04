"""Which layer's conductivity sets the phase: the elasticity of the phase to each."""

FIGURES = {
    "thermal-gradient": {
        "height": 2.8,
        "alt": (
            "Elasticity of the thermo-optic phase to the thermal conductivity of "
            "each region: the oxide layers around the heater carry most of it, with "
            "the box at minus 0.44, the cladding minus 0.30 and the window minus "
            "0.23; the silicon core and the heater barely count; the bars sum to "
            "minus 1"
        ),
        "dimensionless": (r"$k\,\partial\phi/\partial k\,/\,\phi$", "region"),
    },
}
