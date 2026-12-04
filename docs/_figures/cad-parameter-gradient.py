"""The capacitance against the strip width, with the gradient at the solution."""

# Over distinct gmsh meshes at one width the capacitance spreads 7e-6 relative, the
# gradient 1.4e-4 and the next Newton width 3.5e-4 (range): the page's own test
# takes 1e-3 for the blocks up to this section, which clears them.
TOLERANCE = 1e-3

FIGURES = {
    "cad-parameter-gradient": {
        "height": 3.0,
        "alt": (
            "Capacitance of the parallel-plate cell in attofarads against the strip "
            "width from 0.3 to 1.5 um: it rises almost linearly, from 37.5 aF to "
            "43.6 aF, the dashed target level is 42 aF, three Newton iterates "
            "(0.5, 1.17 and 1.18 um) climb to it, and the dotted gradient line at "
            "1.18 um lies along the curve"
        ),
    },
}
