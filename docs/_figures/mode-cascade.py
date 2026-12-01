"""The coupler's transmission against its length and the field at the best length."""

SECTION = "Kept modes"


def compute(ns):
    """T(L) on the page's lengths, the printed rows, and the full solve's field at L*.

    The field is $E_z$ of the whole coupler at $L^*$ for the first guide's mode at
    1 W, turned so that the largest $|E_z|$ is real and positive.
    """
    import sys

    import numpy as np
    from gfem_recipe_figures import grid, rotate_phase

    import gfem

    best = float(ns["best"])
    device = sys.modules[ns["full_device"].__module__]  # the page's mmi_blocks
    lead, guide, core, mid = device.LEAD, device.GUIDE, device.CORE, device.WIDTH / 2
    table = np.asarray(ns["table"], float)  # the page's printed lengths
    model = gfem.Model(
        ns["full_device"](best),
        materials=ns["materials"],
        boundaries=[gfem.PEC("side")],
        ports=[
            gfem.WavePort("in1", "left"),
            gfem.WavePort("out1", "right", mode=1),
            gfem.WavePort("out2", "right", mode=2),
        ],
    )
    solved = gfem.solve(
        model,
        gfem.Driven(ns["FREQUENCY"], polarization="Ez", excite="in1", keep_fields=True),
        options=ns["options"],
    )
    x = np.linspace(-lead, best + lead, 321)
    y = np.linspace(0.0, device.WIDTH, 101)
    points, shape = grid(x=x * 1e-6, y=y * 1e-6, z=0.0)
    field = np.nan_to_num(
        np.asarray(solved.e_field(ns["FREQUENCY"], excite="in1").at(points[:, :2]))
    )
    field = rotate_phase(field)
    return {
        "length_um": np.asarray(ns["lengths"]),
        "transmission": np.asarray(ns["power"]),
        "table_um": table,
        "table_t": np.array([float(ns["transmission"](float(v))) for v in table]),
        "best_um": np.array(best),
        "best_t": np.array(float(ns["transmission"](best))),
        "full_t": np.array(abs(np.asarray(ns["full"].s.values)[0, 1, 0]) ** 2),
        "x_um": x,
        "y_um": y,
        "e_z": field.reshape(shape),
        # the cores' outlines: the input guide, the section, the two output guides
        "cores_um": np.array(
            [
                (-lead, 0.0, mid - guide / 2, mid + guide / 2),
                (0.0, best, mid - core / 2, mid + core / 2),
                (
                    best,
                    best + lead,
                    mid + core / 4 - guide / 2,
                    mid + core / 4 + guide / 2,
                ),
                (
                    best,
                    best + lead,
                    mid - core / 4 - guide / 2,
                    mid - core / 4 + guide / 2,
                ),
            ]
        ),
    }


def draw(data, save):
    """The sweep, then the field at the best length."""
    draw_sweep(data, save)
    draw_field(data, save)


def draw_sweep(data, save):
    """T against the coupler's length, the printed rows and the full-solve check."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    ax.plot(data["length_um"], data["transmission"], label="cascade")
    (rows,) = ax.plot(
        data["table_um"], data["table_t"], "o", markersize=4, label="printed"
    )
    rows.set_color("#262626")
    (full,) = ax.plot(
        [float(data["best_um"])],
        [float(data["full_t"])],
        "x",
        markersize=7,
        label="full solve at $L^*$",
    )
    full.set_color("#262626")
    ax.set_xlabel("coupler length $L$ (µm)")
    ax.set_ylabel("$T$ at the first output")
    ax.legend(loc="lower right")
    low, high = (f"{float(data['length_um'][i]):.0f}" for i in (0, -1))
    save(
        fig,
        "sweep",
        dimensionless=("$T$ at the first output",),
        alt=(
            "Power at the first output of the multimode coupler against its length "
            f"from {low} to {high} um: it peaks at {float(data['best_t']):.2f} near "
            f"{float(data['best_um']):.1f} um, where a full solve agrees"
        ),
    )


def draw_field(data, save):
    r"""$\mathrm{Re}\,E_z$ of the whole coupler at $L^*$ over one period."""
    from gfem_recipe_figures import field_map, harmonic, new_figure, rectangle

    x, y, e = (
        data["x_um"],
        data["y_um"],
        data["e_z"] / 1e3,
    )  # kV/m: a scaled unit, no offset text
    fig = new_figure(2.8)
    ax = fig.subplots()
    image = field_map(
        ax,
        (x[0], x[-1], y[0], y[-1]),
        e,
        "signed",
        label=r"$\mathrm{Re}\,E_z$ (kV/m)",
    )
    for box in data["cores_um"]:
        ax.add_patch(rectangle(*box))
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$y$ (µm)")
    ax.set_aspect("equal")
    save(
        fig,
        "field",
        frames=harmonic(image, e),
        alt=(
            "Out-of-plane electric field of the multimode coupler at its best length "
            "over one period: the input mode spreads into the multimode section and "
            "refocuses into the pair of output guides"
        ),
    )
