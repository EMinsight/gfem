"""The wire's three lowest vibrations and the coupling of each to the optical mode."""

SECTION = "The coupling of every mode"

SAMPLES = 80  # points along each edge of an outline
SWING = 0.15  # the largest in-plane displacement of the outline, of the wire's width
COMPONENTS = "xyz"
LABEL = (
    r"$\mathrm{Re}\,u_i\,/\,\max|u|$"  # $i$ is the main component, named in each panel
)


def compute(ns):
    r"""Each mode on the wire, its edges, and $g_0\sqrt{L}$ with its two parts.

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
    }
    total = np.asarray(coupling.total)[:3]
    turn = np.conj(total) / np.maximum(np.abs(total), 1e-300)  # total made positive
    out["total"] = np.abs(total)
    for key in ("moving_boundary", "photoelastic"):
        out[key] = np.real(np.asarray(getattr(coupling, key))[:3] * turn)
    for k in range(3):
        u = modes.displacement(k)
        grids = [np.nan_to_num(np.asarray(u[c].at(points[:, :2]))) for c in COMPONENTS]
        top = max(np.abs(g).max() for g in grids)
        main = int(np.argmax([np.abs(g).max() for g in grids]))
        rotate = np.exp(-1j * np.angle(grids[main][np.argmax(np.abs(grids[main]))]))
        out[f"main_{k}"] = np.array(main)
        out[f"u_{k}"] = (grids[main] * rotate / top).reshape(shape)
        for name, edge in edges.items():
            out[f"{name}_nm"] = edge * 1e9
            out[f"{name}_u{k}"] = (
                np.column_stack(
                    [np.nan_to_num(np.asarray(u[c].at(edge))) for c in "xy"]
                )
                * rotate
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
    r"""Signed $g_0\sqrt{L}$ of each mode: the two mechanisms and their sum, in bars."""
    import numpy as np
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    unit = 1e4
    width = 0.26
    # A coupling forbidden by symmetry is left at the overlap integrals' round-off
    # (about 1e-12 of the largest); the weakest allowed one here is 1e-2 of it. 1e-6
    # sits between, many decades from either.
    forbidden = data["total"][:3] < 1e-6 * data["total"][:3].max()
    for j, (key, label) in enumerate(
        (
            ("moving_boundary", "moving boundary"),
            ("photoelastic", "photoelastic"),
            ("total", "total"),
        )
    ):
        values = np.where(forbidden, np.nan, data[key][:3] / unit)
        ax.bar(np.arange(3) + (j - 1) * width, values, width, label=label)
    ax.set_axisbelow(True)  # the grid runs under the bars
    for k in np.flatnonzero(forbidden):
        ax.text(
            k, 0.0, "≈ 0 (forbidden\nby symmetry)", ha="center", va="bottom", fontsize=7
        )
    ax.axhline(0.0, color="#262626", lw=0.6)
    ax.set_xticks(range(3), [f"{float(f):.2f}" for f in data["frequency_ghz"]])
    ax.set_xlabel("mechanical mode frequency (GHz)")
    ax.set_ylabel(r"$g_0\sqrt{L}$ ($10^4$ rad s$^{-1}$ m$^{1/2}$)")
    ax.legend(loc="upper right")
    save(
        fig,
        "coupling",
        alt=(
            "Grouped bars of the coupling of the wire's three lowest modes to the "
            "optical mode, signed so the total is positive: the first mode, at "
            "12.56 GHz, has a moving-boundary part of 0.55 and a photoelastic part "
            "of 0.54 in units of 1e4 rad per second per square-root metre, adding "
            "to a total of 1.1; the middle mode is zero by symmetry; the third is "
            "about 0.016"
        ),
    )
