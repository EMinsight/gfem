"""The wire's three lowest vibrations and the coupling of each to the optical mode."""

SECTION = "The coupling of every mode"

SAMPLES = 80  # points along each edge of an outline
SWING = 0.15  # the largest in-plane displacement of the outline, of the wire's width
COMPONENTS = "xyz"
LABEL = r"Re $u_i$ / max|$u$|"  # $i$ is the main component, named in each panel


def compute(ns):
    r"""Each mode's main displacement on the wire, its edges, and $g_0\sqrt{L}$.

    A mode is divided by its largest $|u|$ and its phase turned so that the peak of
    its main component is real and positive. Couplings are in rad s$^{-1}$ m$^{1/2}$.
    """
    import numpy as np
    from gfem_recipe_figures import grid

    mesh, modes, coupling = ns["mechanical"].mesh, ns["modes"], ns["coupling"]
    lo, hi = mesh.nodes.min(axis=0)[:2], mesh.nodes.max(axis=0)[:2]
    x = np.linspace(lo[0], hi[0], 81)
    y = np.linspace(lo[1], hi[1], 73)
    points, shape = grid(x=x, y=y, z=0.0)
    s = np.linspace(0.0, 1.0, SAMPLES)
    edges = {
        "bottom": np.column_stack(
            [lo[0] + s * (hi[0] - lo[0]), np.full(s.size, lo[1])]
        ),
        "top": np.column_stack([lo[0] + s * (hi[0] - lo[0]), np.full(s.size, hi[1])]),
        "left": np.column_stack([np.full(s.size, lo[0]), lo[1] + s * (hi[1] - lo[1])]),
        "right": np.column_stack([np.full(s.size, hi[0]), lo[1] + s * (hi[1] - lo[1])]),
    }
    out = {
        "x_nm": x * 1e9,
        "y_nm": y * 1e9,
        "frequency_ghz": np.asarray(modes.frequency)[:3] / 1e9,
        "total": np.abs(np.asarray(coupling.total)),
        "moving_boundary": np.abs(np.asarray(coupling.moving_boundary)),
        "photoelastic": np.abs(np.asarray(coupling.photoelastic)),
    }
    for k in range(3):
        u = modes.displacement(k)
        grids = [np.nan_to_num(np.asarray(u[c].at(points[:, :2]))) for c in COMPONENTS]
        top = max(np.abs(g).max() for g in grids)
        main = int(np.argmax([np.abs(g).max() for g in grids]))
        turn = np.exp(-1j * np.angle(grids[main][np.argmax(np.abs(grids[main]))]))
        out[f"main_{k}"] = np.array(main)
        out[f"u_{k}"] = (grids[main] * turn / top).reshape(shape)
        for name, edge in edges.items():
            out[f"{name}_nm"] = edge * 1e9
            out[f"{name}_u{k}"] = (
                np.column_stack(
                    [np.nan_to_num(np.asarray(u[c].at(edge))) for c in "xy"]
                )
                * turn
                / top
            )
    return out


def draw(data, save):
    """The three displacement maps, then the couplings."""
    draw_modes(data, save)
    draw_coupling(data, save)


def draw_modes(data, save):
    """Signed main displacement of each mode, the outline warped in plane."""
    import numpy as np
    from gfem_recipe_figures import field_map, new_figure

    x, y = data["x_nm"], data["y_nm"]
    fig = new_figure(2.3)
    axes = fig.subplots(1, 3)
    scale = SWING * (x[-1] - x[0])
    for k, ax in enumerate(axes):
        c = COMPONENTS[int(data[f"main_{k}"])]
        image = field_map(
            ax, (x[0], x[-1], y[0], y[-1]), data[f"u_{k}"], "signed", label=LABEL
        )
        if k < 2:  # one scale for the three: keep the last bar
            image.colorbar.remove()
        for name in ("bottom", "top", "left", "right"):
            edge = data[f"{name}_nm"]
            moved = edge + scale * np.real(data[f"{name}_u{k}"])
            ax.plot(edge[:, 0], edge[:, 1], ":", color="#262626", lw=0.5)
            ax.plot(moved[:, 0], moved[:, 1], "-", color="#262626", lw=0.9)
        ax.set_title(f"{float(data['frequency_ghz'][k]):.2f} GHz, $u_{c}$", fontsize=8)
        ax.set_xlim(-0.75 * scale / SWING, 0.75 * scale / SWING)  # one window for all
        ax.set_ylim(-0.75 * scale / SWING, 0.75 * scale / SWING)
        ax.set_xlabel("$x$ (nm)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("$y$ (nm)")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    save(
        fig,
        dimensionless=(LABEL,),
        alt=(
            "The three lowest vibrations of a 315 nm by 283.5 nm silicon wire at "
            "12.56, 12.67 and 13.14 GHz, coloured by their main displacement "
            "component with the outline warped by the in-plane motion: two "
            "in-plane modes and, in the middle, a mode moving along the wire"
        ),
    )


def draw_coupling(data, save):
    r"""$|g_0\sqrt{L}|$ of each mode: the two mechanisms and their sum, log axis."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    modes = [0, 1, 2]
    for key, label, marker, shift in (
        ("moving_boundary", "moving boundary", "s", -0.08),
        ("photoelastic", "photoelastic", "^", 0.0),
        ("total", "total", "o", 0.08),
    ):
        ax.semilogy(
            [m + shift for m in modes], data[key][:3], marker, markersize=5, label=label
        )
    ax.set_xticks(modes, [f"{float(f):.2f}" for f in data["frequency_ghz"]])
    ax.set_xlabel("mechanical mode frequency (GHz)")
    ax.set_ylabel(r"$|g_0\sqrt{L}|$ (rad s$^{-1}$ m$^{1/2}$)")
    ax.legend(loc="center right")
    save(
        fig,
        "coupling",
        alt=(
            "Coupling of the wire's three lowest modes to the optical mode on a "
            "logarithmic axis: the first mode couples at 1.1e4 rad per second per "
            "square-root metre, from a moving boundary and the photoelastic effect "
            "of equal size; the third at 157; the middle mode, which moves along "
            "the wire, at 1e-11, which is zero"
        ),
    )
