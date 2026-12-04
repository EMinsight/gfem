"""The loss channels of one mode, as 1/Q on a log axis, with the T1 each one limits."""

STAND_IN = (
    "a 7 mm half-wave microstrip on a lossless silicon-like substrate in a PEC box; "
    "film edges at 100 µm cells"
)

FIGURES = {
    "loss-budget": {
        "height": 2.9,
        "alt": (
            "Bars of the inverse quality factor of one resonator mode on a "
            "logarithmic axis for metal-air, metal-substrate and substrate-air "
            "interfaces, the substrate and their total, each labelled with the "
            "relaxation time it limits"
        ),
        "dimensionless": ("$1/Q_i$", "loss channel"),
    },
}


def build_stand_in(workdir):
    """Write the microstrip mesh, and the lossless ``model`` the page reads."""
    from recipe_stand_ins import microstrip_box

    import gfem

    mesh = gfem.Mesh.from_gmsh(microstrip_box(workdir), length_unit="um")
    model = gfem.Model(
        mesh,
        materials={"substrate": gfem.Material(eps_r=11.45), "vacuum": gfem.Material()},
        boundaries=[gfem.PEC("metal"), gfem.PEC("box")],
    )
    return {"model": model}
