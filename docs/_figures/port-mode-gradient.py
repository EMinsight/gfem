r"""The reflection against the feed filling, and the adjoint against differences."""

HEAVY = True  # about 6 minutes of 3D solves: 7 fillings and 12 central differences

FIGURES = {
    "port-mode-gradient": {
        "height": 2.8,
        "alt": (
            "Mean reflected power of the line into 50 ohm terminations against "
            "the relative permittivity of its feed filling from 1 to 4: it "
            "falls from 0.63, and the dashed line of the adjoint gradient is "
            "tangent to it at 1"
        ),
        "dimensionless": (
            r"feed permittivity $\varepsilon_r$ (dimensionless)",
            r"mean $|S_{11}|^2$ (dimensionless)",
        ),
    },
    "port-mode-gradient-gap": {
        "height": 2.8,
        "alt": (
            "Distance between the central difference and the adjoint gradient "
            "against the step, on logarithmic axes: it falls as the square of "
            "the step until the solves' noise takes over, so the difference "
            "converges to it"
        ),
        "dimensionless": (
            r"step $h$ in $\varepsilon_r$ (dimensionless)",
            "gap to the adjoint (dimensionless)",
        ),
    },
}
