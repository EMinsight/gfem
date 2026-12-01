"""The bar spectrum of the unbalanced interferometer and the bend of its arms."""

SECTION = "The band and the circuit's wavelengths"


def compute(ns):
    """The spectrum, the bend's field at the page's wavelength in V/m, its core."""
    import numpy as np
    from gfem_recipe_figures import grid, rotate_phase

    import gfem

    um = ns["um"]
    spectrum = np.asarray(ns["spectrum"])  # the page's, on its 1001 wavelengths
    band = (float(ns["wl"][0]), float(ns["wl"][-1]))  # um: the component's band
    wavelength = np.linspace(*band, spectrum.size)
    wl0 = float(ns["guide"]["wl0"])  # um: the wavelength the page evaluates

    frequency = ns["c"] / (wl0 * um)
    solved = gfem.solve(
        ns["bend_at"](),
        gfem.Driven(
            frequency=frequency, polarization="Ez", excite="p1", keep_fields=True
        ),
    )
    nodes = np.asarray(ns["mesh"].nodes)  # m, the bend's square section
    x = np.linspace(nodes[:, 0].min(), nodes[:, 0].max(), 251) / um
    y = np.linspace(nodes[:, 1].min(), nodes[:, 1].max(), 251) / um
    points, shape = grid(x=x * um, y=y * um, z=0.0)
    field = np.nan_to_num(
        np.asarray(solved.e_field(frequency, excite="p1").at(points[:, :2]))
    )
    return {
        "wavelength_um": wavelength,
        "bar": np.asarray(ns["bar_spectrum"](wavelength)),
        "printed_um": np.array(wl0),
        "printed_bar": np.array(float(ns["power"])),
        "x_um": x,
        "y_um": y,
        "e_z": rotate_phase(field).reshape(shape),
        "core": _core(ns, points[:, :2]).reshape(shape),
    }


def _core(ns, xy):
    """1 where the core is at the points $(x, y)$ (m), else 0: the page's pattern.

    The core is the mesh's access guides and the design pixels of the page's
    ``arc`` that are above one half.
    """
    import numpy as np
    from matplotlib.tri import Triangulation

    mesh, grid = ns["mesh"], ns["grid"]
    nodes = np.asarray(mesh.nodes)
    triangles = np.asarray(mesh.volume_elements)
    found = Triangulation(nodes[:, 0], nodes[:, 1], triangles).get_trifinder()(
        xy[:, 0], xy[:, 1]
    )
    kind = np.full(len(triangles), "", dtype="<U8")
    for name in ("core", "design"):
        kind[np.asarray(mesh.elements(name))] = name
    where = np.where(found >= 0, kind[np.maximum(found, 0)], "")
    pitch = float(grid.x[1] - grid.x[0])
    column = np.clip(np.floor((xy[:, 0] - grid.x[0]) / pitch + 0.5), 0, grid.x.size - 1)
    row = np.clip(np.floor((xy[:, 1] - grid.y[0]) / pitch + 0.5), 0, grid.y.size - 1)
    pixel = np.asarray(ns["arc"])[row.astype(int), column.astype(int)]
    return ((where == "core") | ((where == "design") & (pixel > 0.5))).astype(float)


def draw(data, save):
    """The spectrum, then the bend's field travelling round its turn."""
    draw_spectrum(data, save)
    draw_bend(data, save)


def draw_spectrum(data, save):
    """The power at the bar output against wavelength, the printed point marked."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    ax.plot(data["wavelength_um"] * 1e3, data["bar"])
    (dot,) = ax.plot(
        [float(data["printed_um"]) * 1e3],
        [float(data["printed_bar"])],
        "o",
        markersize=4,
    )
    dot.set_color("#262626")
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("power at the bar output")
    low, high = (f"{float(data['wavelength_um'][i]) * 1e3:.0f}" for i in (0, -1))
    printed = f"{float(data['printed_um']) * 1e3:.0f}"
    save(
        fig,
        "spectrum",
        dimensionless=("power at the bar output",),
        alt=(
            "Power at the bar output of an unbalanced Mach-Zehnder interferometer "
            f"against wavelength from {low} to {high} nm, with the {printed} nm value "
            "the page prints marked: the fringes are slow"
        ),
    )


def draw_bend(data, save):
    r"""$\mathrm{Re}\,E_z$ of the 2D bend at the page's wavelength over one period."""
    from gfem_recipe_figures import field_map, harmonic, new_figure
    from matplotlib.collections import LineCollection

    x, y = data["x_um"], data["y_um"]
    e = data["e_z"] / 1e3  # kV/m: a scaled unit, no offset text
    printed = f"{float(data['printed_um']) * 1e3:.0f}"
    fig = new_figure(3.9)
    ax = fig.subplots()
    image = field_map(
        ax,
        (x[0], x[-1], y[0], y[-1]),
        e,
        "signed",
        label=r"$\mathrm{Re}\,E_z$ (kV/m)",
    )
    # The outline is the 0.5 level of the core's indicator; its segments are drawn
    # as lines (a contour set would be a colormapped artist the dark recolour refuses).
    levels = ax.contour(x, y, data["core"], [0.5])
    segments = levels.allsegs[0]
    levels.remove()
    ax.add_collection(LineCollection(segments, colors="#262626", linewidths=0.7))
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$y$ (µm)")
    ax.set_aspect("equal")
    save(
        fig,
        "bend",
        frames=harmonic(image, e),
        alt=(
            f"Out-of-plane electric field at {printed} nm of the 2D bend that makes "
            "the arms of the interferometer, over one period: the wave enters from the "
            "left, follows the arc and leaves downward, while part of it radiates "
            "outward; the core is outlined"
        ),
    )
