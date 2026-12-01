"""The static potential and field of the section, and the TE mode they shift."""

SECTION = "Choose the window and the mode"

SLAB_UM, RIDGE_TOP_UM = (
    0.3,
    0.7,
)  # the section's film after the etch, and the ridge's top
ELECTRODE_UM = (0.3, 0.5)  # the electrodes' lower and upper faces
SIGNAL_HALF_UM, GROUND_UM = 2.0, 4.0  # the signal's half-width and the grounds' width


def compute(ns):
    r"""$\varphi$ of 1 V on the signal on a fine grid, and $E_x$, $E_y$ of the TE mode.

    The static potential is read on a regular grid of the whole section, the
    electrodes (out of the solve) set to their potentials. The mode is the page's
    second one, read on a grid of its window and turned so that its largest
    $|E_x|$ is real and positive.
    """
    import numpy as np
    from gfem_recipe_figures import grid

    section, um = ns["section"], ns["um"]
    out = {
        "gap_um": np.array(section.gap / um),
        "width_um": np.array(section.width / um),
    }
    x = np.linspace(-8.0e-6, 8.0e-6, 321)
    y = np.linspace(-1.4e-6, 2.2e-6, 145)
    points, shape = grid(x=x, y=y, z=0.0)
    px, py = points[:, 0], points[:, 1]
    margin = 5e-9  # m: points this close to an electrode face are kept out of the read
    on_band = (py > (ELECTRODE_UM[0] * um - margin)) & (
        py < (ELECTRODE_UM[1] * um + margin)
    )
    signal = on_band & (np.abs(px) < SIGNAL_HALF_UM * um + margin)
    ground = on_band & (np.abs(px) > section.ground_edge - margin)
    phi = np.zeros(len(points))
    phi[signal] = 1.0  # the electrodes (out of the solve) sit at their potentials
    free = ~(signal | ground)
    phi[free] = np.asarray(ns["es"].potential["signal"].at(points[free])).real
    phi = np.nan_to_num(phi).reshape(shape)
    out |= {"static_x_um": x * 1e6, "static_y_um": y * 1e6, "potential": phi}
    centre = section.ridge_centre
    xm = np.linspace(centre - 1.75e-6, centre + 1.75e-6, 141)
    ym = np.linspace(-1.2e-6, 1.7e-6, 117)
    points, shape = grid(x=xm, y=ym, z=0.0)
    field = np.nan_to_num(np.asarray(ns["mode"].e_field.at(points))[0])
    field = field * np.exp(-1j * np.angle(field[np.argmax(np.abs(field[:, 0]))][0]))
    out |= {
        "mode_x_um": xm * 1e6,
        "mode_y_um": ym * 1e6,
        "mode_e": field.reshape(*shape, 3),
        "centre_um": np.array(centre * 1e6),
    }
    return out


def draw(data, save):
    """The static section, then the mode."""
    draw_static(data, save)
    draw_mode(data, save)


def _film(ax, centre, width, *, left, right):
    """Outline of the slab across ``left`` to ``right`` and the ridge of each arm."""
    from matplotlib.patches import Polygon, Rectangle

    ax.add_patch(
        Rectangle((left, 0.0), right - left, SLAB_UM, fill=False, lw=0.7, ec="#262626")
    )
    for sign in (1, -1):
        c = sign * centre
        top = [
            (c - width / 2, SLAB_UM),
            (c - width / 2, RIDGE_TOP_UM),
            (c + width / 2, RIDGE_TOP_UM),
            (c + width / 2, SLAB_UM),
        ]
        ax.add_patch(Polygon(top, closed=False, fill=False, lw=0.7, ec="#262626"))


def draw_static(data, save):
    r"""$\varphi$ for 1 V on the signal and arrows of $\mathbf E = -\nabla\varphi$."""
    import numpy as np
    from gfem_recipe_figures import field_map, new_figure, quiver
    from matplotlib.patches import Rectangle

    x, y = data["static_x_um"], data["static_y_um"]
    phi = data["potential"]
    ey, ex = np.gradient(-phi, y, x)  # V/um: the field is -grad(phi)
    gap, centre = float(data["gap_um"]), float(data["centre_um"])
    fig = new_figure(2.4)
    ax = fig.subplots()
    field_map(
        ax, (x[0], x[-1], y[0], y[-1]), phi, "signed", label=r"potential $\varphi$ (V)"
    )
    sx, sy = slice(None, None, 6), slice(None, None, 6)
    xs, ys = x[sx], y[sy]
    us, vs = ex[sy, sx].copy(), ey[sy, sx].copy()
    keep_out = 0.5  # um: about one arrow length around the metal
    gx, gy = np.meshgrid(xs, ys)
    near = np.zeros(gx.shape, dtype=bool)
    spans = [(-SIGNAL_HALF_UM, SIGNAL_HALF_UM)]
    for sign in (1, -1):
        edge = sign * (SIGNAL_HALF_UM + gap)
        spans.append(
            (min(edge, sign * (SIGNAL_HALF_UM + gap + GROUND_UM)),) * 1
            + (max(edge, sign * (SIGNAL_HALF_UM + gap + GROUND_UM)),)
        )
    for lo, hi in spans:
        near |= (
            (gx > lo - keep_out)
            & (gx < hi + keep_out)
            & (gy > ELECTRODE_UM[0] - keep_out)
            & (gy < ELECTRODE_UM[1] + keep_out)
        )
    us[near] = 0.0
    vs[near] = 0.0
    quiver(
        ax,
        xs,
        ys,
        us.astype(complex),
        vs.astype(complex),
        quantity="field",
        phase=0.0,
    )
    for sign in (1, -1):
        edge = sign * (SIGNAL_HALF_UM + gap)
        far = sign * (SIGNAL_HALF_UM + gap + GROUND_UM)
        ax.add_patch(
            Rectangle(
                (min(edge, far), ELECTRODE_UM[0]),
                GROUND_UM,
                0.2,
                fc="#c4c4c4",
                ec="#262626",
                lw=0.7,
            )
        )
    ax.add_patch(
        Rectangle(
            (-SIGNAL_HALF_UM, ELECTRODE_UM[0]),
            2 * SIGNAL_HALF_UM,
            0.2,
            fc="#c4c4c4",
            ec="#262626",
            lw=0.7,
        )
    )
    _film(ax, centre, float(data["width_um"]), left=x[0], right=x[-1])
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$y$ (µm)")
    ax.set_aspect("equal")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    save(
        fig,
        alt=(
            "Electrostatic potential of the push-pull lithium niobate modulator "
            "section with 1 V on the signal electrode and the grounds at 0 V, with "
            "arrows of the static field crossing both ridges in opposite directions"
        ),
    )


def draw_mode(data, save):
    r"""$\mathrm{Re}\,E_x$ of the TE mode of arm a, with arrows at phase 0."""
    from gfem_recipe_figures import field_map, new_figure, quiver
    from matplotlib.patches import Polygon

    x, y = data["mode_x_um"], data["mode_y_um"]
    centre, width = float(data["centre_um"]), float(data["width_um"])
    e = data["mode_e"] / 1e6  # V/m -> MV/m: a scaled unit, no offset text
    fig = new_figure(3.0)
    ax = fig.subplots()
    field_map(
        ax,
        (x[0], x[-1], y[0], y[-1]),
        e[..., 0],
        "signed",
        label=r"$\mathrm{Re}\,E_x$ (MV/m)",
    )
    quiver(ax, x, y, e[..., 0], e[..., 1], quantity="field", phase=0.0)
    outline = [
        (x[0], 0.0),
        (x[0], SLAB_UM),
        (centre - width / 2, SLAB_UM),
        (centre - width / 2, RIDGE_TOP_UM),
        (centre + width / 2, RIDGE_TOP_UM),
        (centre + width / 2, SLAB_UM),
        (x[-1], SLAB_UM),
        (x[-1], 0.0),
    ]
    ax.add_patch(Polygon(outline, closed=True, fill=False, lw=0.8, ec="#262626"))
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$y$ (µm)")
    ax.set_aspect("equal")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    save(
        fig,
        "mode",
        alt=(
            "Horizontal electric field of the TE mode of the lithium niobate ridge "
            "of arm a at 1550 nm, with arrows of the transverse field at the "
            "instant of its peak"
        ),
    )
