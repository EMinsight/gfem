"""The transmission of the sheet against its density, and the page's gradient there."""

STAND_IN = (
    "a 60 µm parallel-plate line whose mid-plane sheet bridges the plates; "
    "uniform densities sweep the curves"
)

FIGURES = {
    "sheet-design": {
        "height": 2.9,
        "alt": (
            "Transmission power of the line against the density of the sheet "
            "bridging its plates, at 5 and 8 GHz: near 1 for a void sheet and "
            "near 0 for a solid one, with the drop around the dashed centre of "
            "the interpolation window, and the start point with the tangent of "
            "the page's 8 GHz objective there"
        ),
        "dimensionless": (r"projected density $\tilde\rho$", r"$|S_{21}|^2$"),
    },
}


def build_stand_in(workdir):
    """Write the sheet mesh; return the ``mesh``, ``model`` and ``fixed`` it reads."""
    from recipe_stand_ins import sheet_design_line
    from scipy.constants import physical_constants

    import gfem

    path = sheet_design_line(workdir)
    mesh = gfem.Mesh.from_gmsh(path, length_unit="um")
    eta0 = physical_constants["characteristic impedance of vacuum"][0]
    # a parallel-plate line of plate separation d = 40 um and width w = 40 um has
    # Z = eta0 d / w
    z = eta0 * 40.0 / 40.0
    fixed = [gfem.PEC("plate1"), gfem.PEC("plate2")]
    model = gfem.Model(
        mesh,
        materials={"lower": gfem.Material(), "upper": gfem.Material()},
        boundaries=fixed,
        ports=[
            gfem.LumpedPort("p1", "port1", "+y", resistance=z),
            gfem.LumpedPort("p2", "port2", "+y", resistance=z),
        ],
    )
    return {"mesh": mesh, "model": model, "fixed": fixed}
