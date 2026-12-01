"""The line's S-parameters over the band, and the field in the ceramic at 5 GHz."""

SECTION = "S-parameters over a band"

FREQUENCY = 5e9  # Hz, a transmission peak of the line (|S21| = 0.90)
POINTS = 121  # the dense sweep: 0.05 GHz steps, so that the S11 dips are resolved


def compute(ns):
    """$|E|$ on the mid-plane between the plates, and the ceramic's outline."""
    import numpy as np
    from gfem_recipe_figures import boundary, grid

    import gfem

    band = np.linspace(2e9, 8e9, POINTS)
    swept = gfem.solve(ns["model"], gfem.Driven(frequency=band)).s
    solved = gfem.solve(
        ns["model"],
        gfem.Driven(frequency=FREQUENCY, excite="p1", keep_fields=True),
    )
    x = np.linspace(0.0, 40e-3, 161)
    y = np.linspace(0.0, 6e-3, 25)
    points, shape = grid(x=x, y=y, z=0.5e-3)
    field = np.asarray(solved.e_field(FREQUENCY, excite="p1").at(points))
    mesh = ns["mesh"]
    nodes, triangles = boundary(
        mesh.nodes, mesh.tetrahedra, np.asarray(mesh.tetrahedron_tags) == 2
    )
    printed = ns["s"]
    return {
        "frequency_ghz": band / 1e9,
        "s11": np.asarray(swept["p1", "p1"]),
        "s21": np.asarray(swept["p2", "p1"]),
        "printed_ghz": np.asarray(printed.frequency) / 1e9,
        "printed_s11": np.asarray(printed["p1", "p1"]),
        "printed_s21": np.asarray(printed["p2", "p1"]),
        "e_mid": np.linalg.norm(field, axis=1).reshape(shape),
        "ceramic_nodes": nodes,
        "ceramic_triangles": triangles,
    }


def draw(data, save):
    """The spectrum, then the field."""
    draw_spectrum(data, save)
    draw_field(data, save)


def draw_spectrum(data, save):
    """$|S_{11}|$ and $|S_{21}|$ in dB over the band, the printed points marked."""
    import numpy as np
    from gfem_recipe_figures import new_figure

    fig = new_figure(3.2)
    ax = fig.subplots()
    for key, name in (("s11", "$S_{11}$"), ("s21", "$S_{21}$")):
        (line,) = ax.plot(
            data["frequency_ghz"], 20 * np.log10(np.abs(data[key])), label=name
        )
        ax.plot(
            data["printed_ghz"],
            20 * np.log10(np.abs(data[f"printed_{key}"])),
            "o",
            markersize=4,
            color=line.get_color(),
        )
    ax.set_xlabel("frequency (GHz)")
    ax.set_ylabel("$|S|$ (dB)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save(
        fig,
        "spectrum",
        alt=(
            "Magnitude of S11 and S21 of the ceramic line from 2 to 8 GHz in dB, with "
            "the seven frequencies the page prints marked: S21 runs between -5 and "
            "0 dB in fringes about 2.3 GHz apart, and S11 dips below -20 dB where S21 "
            "peaks"
        ),
    )


def draw_field(data, save):
    """The field's magnitude on a plane through the ceramic, drawn in 3D."""
    import pyvista as pv
    from gfem_recipe_figures import plane, surface

    view = pv.Plotter(off_screen=True)
    plane(
        view,
        (0.0, 0.0, 0.5e-3),
        ((40e-3, 0.0, 0.0), (0.0, 6e-3, 0.0)),
        data["e_mid"],
        "magnitude",
        label="|E| (V/m)",
    )
    surface(view, data["ceramic_nodes"], data["ceramic_triangles"], opacity=0.25)
    view.set_scale(zscale=4.0)  # the line is 1 mm high: stretch it
    save(
        view,
        kind="magnitude",
        alt=(
            "Magnitude of the electric field at 5 GHz on the mid-plane of a line "
            "40 mm long with ceramic over its middle 20 mm: the field is strongest "
            "in the ceramic"
        ),
    )
