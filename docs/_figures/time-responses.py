"""The impedance profile behind port 1 and the reflected and transmitted steps."""

FIGURES = {
    "time-responses": {
        "height": 2.8,
        "alt": (
            "Impedance profile seen from port 1 of the ceramic line against "
            "time, from 0 to 3 ns: it reads the ceramic's 19.9 ohm from 67 ps "
            "and settles on the line's 62.8 ohm after the ceramic's echoes"
        ),
    },
    "time-responses-step": {
        "height": 2.8,
        "alt": (
            "Reflected and transmitted steps of the ceramic line against time "
            "from 0 to 3 ns: the reflection jumps negative at the ceramic's "
            "front face, the transmitted step settles at 1"
        ),
        "dimensionless": ("step response (wave ratio)",),
    },
}
