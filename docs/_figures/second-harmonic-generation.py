"""The efficiency over the pump band and the pump and harmonic modes of the ridge."""

SECTION = "Efficiency over a band"

HALF_WIDTH_UM = 0.7  # the ridge's top half-width, as the page builds it
FILM_UM, ETCH_UM = 0.6, 0.3  # the page's film and etch


def compute(ns):
    r"""$\eta(\lambda)$ on a finer band than the page, and the two modes' fields.

    Each wavelength has its own models and solves, as in the page's loop; the
    page's five wavelengths are every fourth point of the grid.
    """
    import numpy as np

    import gfem

    c = ns["c"]
    wavelength = np.linspace(1.546e-6, 1.554e-6, 17)
    efficiency, delta_beta = [], []
    for lam in wavelength:
        f = c / lam
        model = ns["guide"](f)
        p = gfem.solve(model, gfem.PortMode("wg", np.array([f])), options=ns["options"])
        h = gfem.solve(
            ns["guide"](2 * f),
            gfem.PortMode("wg", np.array([2 * f]), mode=3),
            options=ns["options"],
        )
        found = gfem.second_harmonic(model, p, h)
        efficiency.append(
            float(found.efficiency(ns["length"], ns["power"], period=ns["period"])[0])
        )
        delta_beta.append(float(found.delta_beta[0]))
    return {
        "wavelength_nm": wavelength * 1e9,
        "efficiency_pct": 100 * np.array(efficiency),
        "delta_beta": np.array(delta_beta),
        "page_nm": np.asarray(ns["wavelength"]) * 1e9,
        "page_pct": 100 * np.asarray(ns["ratio"]),
        **_fields(ns),
    }


def _fields(ns):
    """$E_x$ of the pump mode and of the third harmonic mode on one plane, V/m.

    Each mode's phase is arbitrary: it is turned so that its largest $|E_x|$ is
    real and positive, which makes phase 0 the instant of the field's peak.
    """
    import numpy as np
    from gfem_recipe_figures import grid

    x = np.linspace(-1.6e-6, 1.6e-6, 161)
    y = np.linspace(-0.5e-6, 1.2e-6, 86)
    points, shape = grid(x=x, y=y, z=0.0)
    out = {"mode_x_um": x * 1e6, "mode_y_um": y * 1e6}
    for key in ("pump", "harmonic"):
        field = np.nan_to_num(np.asarray(ns[key].e_field.at(points))[0])
        turn = np.exp(-1j * np.angle(field[np.argmax(np.abs(field[:, 0]))][0]))
        out[f"{key}_e"] = (field * turn).reshape(*shape, 3)
    return out


def draw(data, save):
    """The efficiency against the pump wavelength, then the two modes."""
    draw_band(data, save)
    draw_modes(data, save)


def draw_band(data, save):
    r"""$\eta$ of the 4 mm guide, in per cent of 1 mW, with the page's five rows."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    (line,) = ax.plot(data["wavelength_nm"], data["efficiency_pct"])
    ax.plot(
        data["page_nm"], data["page_pct"], "o", color=line.get_color(), markersize=4
    )
    ax.set_xlabel("pump wavelength (nm)")
    ax.set_ylabel("efficiency, harmonic over pump power (%)")
    save(
        fig,
        alt=(
            "Second-harmonic efficiency of a 4 mm periodically poled lithium "
            "niobate ridge against pump wavelength within 4 nm of 1550 nm, "
            "a single peak at the poled period"
        ),
    )


def draw_modes(data, save):
    r"""$\mathrm{Re}\,E_x$ of the quasi-TE pump and harmonic modes at phase 0."""
    from gfem_recipe_figures import field_map, new_figure, quiver
    from matplotlib.patches import Polygon

    x, y = data["mode_x_um"], data["mode_y_um"]
    slab, top = FILM_UM - ETCH_UM, FILM_UM
    outline = [  # the film: the slab and the ridge on it, beyond the window's edges
        (-3, 0),
        (-3, slab),
        (-HALF_WIDTH_UM, slab),
        (-HALF_WIDTH_UM, top),
        (HALF_WIDTH_UM, top),
        (HALF_WIDTH_UM, slab),
        (3, slab),
        (3, 0),
    ]
    fig = new_figure(5.0)
    axes = fig.subplots(2, 1, sharex=True)
    for ax, key, name in zip(
        axes, ("pump", "harmonic"), ("1550 nm", "775 nm"), strict=True
    ):
        e = data[f"{key}_e"] / 1e6  # V/m -> MV/m: a scaled unit, no offset text
        field_map(
            ax,
            (x[0], x[-1], y[0], y[-1]),
            e[..., 0],
            "signed",
            label=f"$\\mathrm{{Re}}\\,E_x$ at {name} (MV/m)",
        )
        quiver(ax, x, y, e[..., 0], e[..., 1], quantity="field", phase=0.0)
        ax.add_patch(Polygon(outline, closed=False, fill=False, lw=0.8, ec="#262626"))
        ax.set_ylabel("$y$ (µm)")
        ax.set_aspect("equal")
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-0.4, 1.1)
    axes[1].set_xlabel("$x$ (µm)")
    save(
        fig,
        "modes",
        alt=(
            "Horizontal electric field of the quasi-TE pump mode at 1550 nm and of "
            "the third mode at 775 nm of an x-cut lithium niobate ridge, with arrows "
            "of the transverse field at the instant of its peak"
        ),
    )
