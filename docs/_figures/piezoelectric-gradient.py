"""Which inputs set the conductance, and the pitch gradient against solves."""

FIGURES = {
    "piezoelectric-gradient": {
        "height": 2.8,
        "dimensionless": (
            r"$x\,\partial(\mathrm{Re}\,Y')/\partial x\,/\,\mathrm{Re}\,Y'$",
            "input",
        ),
        "alt": (
            "Elasticity of the transducer's conductance at 0.86 GHz to each input: "
            "the piezoelectric tensor at plus 1.68, the stiffness at minus 1.13 and "
            "the density at plus 0.98 dominate; the permittivity, the quality "
            "factor and the fingers' moduli are below 0.03"
        ),
    },
    "piezoelectric-gradient-pitch": {
        "height": 2.8,
        "dimensionless": (r"pitch scale $\sigma$",),
        "alt": (
            "Conductance of the transducer at 0.86 GHz against the pitch scale "
            "from 0.99 to 1.01: five solves follow the tangent that the adjoint "
            "gradient gives at 1"
        ),
    },
}
