"""The group index and dispersion of the 500 nm strip over the band of the page."""

# The page runs through the frozen-index guide: the same 500 nm strip, whose mesh
# gives the core's outline.
SECTION = "Material and waveguide dispersion"


def compute(ns):
    """The band's wavelengths, group index and dispersion from the page's solve."""
    import numpy as np

    mode = ns["mode"]
    wavelength = np.asarray(ns["wavelength"])
    core = _core_um(ns["frozen"].mesh)
    return {
        "wavelength_nm": wavelength * 1e9,
        "n_g": mode.n_g.real,
        "D_ps_nm_km": mode.D.real * 1e6,  # s/m^2 -> ps/(nm km)
        "printed": np.array([0, 5, 10, 15, 20]),  # the rows the page prints
        **_mode_field(ns, wavelength, core),
        "core_um": core,
    }


def _core_um(mesh):
    """The core's section $(x_0, x_1, y_0, y_1)$ in um, from the page's own mesh."""
    import numpy as np

    elements = np.asarray(mesh.volume_elements)[np.asarray(mesh.elements("core"))]
    corners = np.asarray(mesh.nodes)[elements.ravel()][:, :2] * 1e6  # m -> um
    (x0, y0), (x1, y1) = corners.min(axis=0), corners.max(axis=0)
    return np.array([x0, x1, y0, y1])


def _mode_field(ns, wavelength, core_um):
    """The transverse field of the mode at 1.55 um on a plane of the section, in V/m.

    The mode's phase is arbitrary: it is turned so that the largest $|E_x|$ is
    real and positive, which makes phase 0 the instant of the field's peak.
    """
    import numpy as np
    from gfem_recipe_figures import grid, rotate_phase

    index = int(np.argmin(np.abs(wavelength - 1.55e-6)))
    # The window: 0.65 um beside the core and 0.45 um above and below it.
    x0, x1, y0, y1 = core_um * 1e-6
    x = np.linspace(x0 - 0.65e-6, x1 + 0.65e-6, 91)
    y = np.linspace(y0 - 0.45e-6, y1 + 0.45e-6, 57)
    points, shape = grid(x=x, y=y, z=0.0)
    field = np.asarray(ns["mode"].e_field.at(points))[index]
    field = rotate_phase(np.nan_to_num(field), 0)
    return {
        "mode_x_um": x * 1e6,
        "mode_y_um": y * 1e6,
        "mode_e": field.reshape(*shape, 3),
    }


def draw(data, save):
    """Group index above, dispersion below, one wavelength axis."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(4.2)
    top, bottom = fig.subplots(2, 1, sharex=True)
    wavelength, rows = data["wavelength_nm"], data["printed"]
    for ax, key in ((top, "n_g"), (bottom, "D_ps_nm_km")):
        (line,) = ax.plot(wavelength, data[key])
        ax.plot(
            wavelength[rows],
            data[key][rows],
            "o",
            color=line.get_color(),
            markersize=4,
        )
    top.set_ylabel("group index $n_g$")
    bottom.set_ylabel("dispersion $D$ (ps nm$^{-1}$ km$^{-1}$)")
    bottom.set_xlabel("wavelength (nm)")
    top.label_outer()
    save(
        fig,
        dimensionless=("group index $n_g$",),
        alt=(
            "Group index and dispersion of a 500 nm by 220 nm silicon strip "
            "against wavelength from 1450 to 1650 nm"
        ),
    )

    draw_mode(data, save)


def draw_mode(data, save):
    r"""The fundamental mode: $\mathrm{Re}\,E_x$ and its arrows at phase 0."""
    from gfem_recipe_figures import field_map, new_figure, quiver, rectangle

    x, y = data["mode_x_um"], data["mode_y_um"]
    e = data["mode_e"] / 1e6  # V/m -> MV/m: a scaled unit, no offset text
    fig = new_figure(3.2)
    ax = fig.subplots()
    field_map(
        ax,
        (x[0], x[-1], y[0], y[-1]),
        e[..., 0],
        "signed",
        label="$\\mathrm{Re}\\,E_x$ (MV/m)",
    )
    quiver(ax, x, y, e[..., 0], e[..., 1], quantity="field", phase=0.0)
    ax.add_patch(rectangle(*data["core_um"]))
    ax.set_xlabel("$x$ (\u00b5m)")
    ax.set_ylabel("$y$ (\u00b5m)")
    ax.set_aspect("equal")
    save(
        fig,
        "mode",
        alt=(
            "Horizontal electric field of the fundamental mode of a 500 nm by "
            "220 nm silicon strip at 1550 nm, with arrows of the transverse field "
            "at the instant of its peak"
        ),
    )
