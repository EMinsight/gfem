"""The bar spectrum of the unbalanced interferometer and the bend of its arms."""

SECTION = "The band and the circuit's wavelengths"

BAND_UM = (1.50, 1.60)  # the band of the component, as on the page
SIDE_UM = 2.5  # the bend's section spans +-2.5 um in both directions


def compute(ns):
    """The spectrum, and the bend's field at 1.55 um in V/m."""
    import numpy as np
    from gfem_recipe_figures import grid

    import gfem

    um = ns["um"]
    wavelength = np.linspace(*BAND_UM, 1001)

    frequency = ns["c"] / (1.55 * um)
    solved = gfem.solve(
        ns["bend_at"](),
        gfem.Driven(
            frequency=frequency, polarization="Ez", excite="p1", keep_fields=True
        ),
    )
    x = np.linspace(-SIDE_UM, SIDE_UM, 251)
    points, shape = grid(x=x * um, y=x * um, z=0.0)
    field = np.nan_to_num(
        np.asarray(solved.e_field(frequency, excite="p1").at(points[:, :2]))
    )
    # The phase is arbitrary: turn it so that the largest |E_z| is real and positive.
    field = (field * np.exp(-1j * np.angle(field[np.argmax(np.abs(field))]))).reshape(
        shape
    )
    return {
        "wavelength_um": wavelength,
        "bar": np.asarray(ns["bar_spectrum"](wavelength)),
        "printed_um": np.array(1.55),
        "printed_bar": np.array(float(ns["power"])),
        "x_um": x,
        "e_z": field,
    }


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
    save(
        fig,
        "spectrum",
        dimensionless=("power at the bar output",),
        alt=(
            "Power at the bar output of an unbalanced Mach-Zehnder interferometer "
            "against wavelength from 1500 to 1600 nm, with the 1550 nm value the page "
            "prints marked: the fringes are slow"
        ),
    )


def draw_bend(data, save):
    r"""$\mathrm{Re}\,E_z$ of the 2D bend at 1.55 µm over one period."""
    from gfem_recipe_figures import field_map, harmonic, new_figure
    from matplotlib.collections import LineCollection

    x, e = data["x_um"], data["e_z"] / 1e3  # kV/m: a scaled unit, no offset text
    fig = new_figure(3.9)
    ax = fig.subplots()
    image = field_map(
        ax,
        (x[0], x[-1], x[0], x[-1]),
        e,
        "signed",
        label=r"$\mathrm{Re}\,E_z$ (kV/m)",
    )
    ax.add_collection(LineCollection(_core_outline(), colors="#262626", linewidths=0.7))
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$y$ (µm)")
    ax.set_aspect("equal")
    save(
        fig,
        "bend",
        frames=harmonic(image, e),
        alt=(
            "Out-of-plane electric field at 1550 nm of the 2D bend that makes the arms "
            "of the interferometer, over one period: the wave enters from the left, "
            "follows the arc and leaves downward, while part of it radiates "
            "outward; the "
            "core is outlined"
        ),
    )


def _core_outline():
    """The core's outline as the page defines it, in um.

    The arc of radius 1.5 um about (-1.5, -1.5) and half-width 0.275 um, with the
    two access guides of the same width reaching the ports.
    """
    import numpy as np

    angle = np.linspace(0.0, np.pi / 2, 60)
    arcs = [
        np.column_stack([-1.5 + r * np.cos(angle), -1.5 + r * np.sin(angle)])
        for r in (1.5 - 0.275, 1.5 + 0.275)
    ]
    half = 0.275
    leads = [
        [(-SIDE_UM, half), (-1.5, half)],
        [(-SIDE_UM, -half), (-1.5, -half)],
        [(-half, -1.5), (-half, -SIDE_UM)],
        [(half, -1.5), (half, -SIDE_UM)],
    ]
    return [*arcs, *leads]
