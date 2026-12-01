"""The TE0 and TM0 modes of the strip's port: the field the two ports share."""

SECTION = "Set up the ports"
HEAVY = True  # a driven solve of four wave ports on 173 280 tetrahedra
STAND_IN = (
    "a 500 by 220 nm silicon strip in oxide, cut by a 3 µm oxide-filled "
    "design gap, in a 5 by 5 by 2.2 µm box"
)

MODES = ("in_TE0", "in_TM0")
HALF_Y_UM, HALF_Z_UM = 1.0, 0.6  # the window of the maps, inside the port face
PORT_X_M = -2.5e-6  # the port1 face of the box
CORE_UM = (0.5, 0.22)  # the strip's width and thickness


def build_stand_in(workdir):
    """Write the page's ``strip.msh``: the straight strip with its design gap."""
    from recipe_stand_ins import straight_strip

    straight_strip(workdir)


def compute(ns):
    """The $E$ of each mode on the port face and its effective index.

    The phase of a mode is arbitrary: it is turned so that the largest component
    is real and positive, which makes phase 0 the instant of the field's peak.
    """
    import numpy as np
    from gfem_recipe_figures import grid

    y = np.linspace(-HALF_Y_UM, HALF_Y_UM, 81) * 1e-6
    z = np.linspace(-HALF_Z_UM, HALF_Z_UM, 49) * 1e-6
    points, shape = grid(x=PORT_X_M, y=y, z=z)
    data = {"y_um": y * 1e6, "z_um": z * 1e6}
    for name in MODES:
        mode = ns["result"].port_modes[name]
        field = np.nan_to_num(np.asarray(mode.e_field.at(points))[0])
        flat = field.reshape(-1)
        turn = np.exp(-1j * np.angle(flat[np.argmax(np.abs(flat))]))
        data[f"{name}_e"] = (field * turn).reshape(*shape, 3)
        data[f"{name}_n_eff"] = np.array(float(np.real(mode.n_eff[0])))
    data["tm0_n_eff_page"] = np.array(float(np.real(ns["tm0"].n_eff[0])))
    return data


def draw(data, save):
    r"""$|\mathbf{E}|$ of TE0 and TM0 on the port face, with the transverse arrows."""
    from gfem_recipe_figures import field_map, new_figure, quiver
    from matplotlib.patches import Rectangle

    y, z = data["y_um"], data["z_um"]
    fig = new_figure(2.6)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, name, title in zip(axes, MODES, ("TE0", "TM0"), strict=True):
        e = data[f"{name}_e"] / 1e6  # V/m -> MV/m: a scaled unit, no offset text
        field_map(
            ax,
            (y[0], y[-1], z[0], z[-1]),
            np_norm(e),
            "magnitude",
            label=r"$|\mathbf{E}|$ (MV/m)",
        )
        quiver(ax, y, z, e[..., 1], e[..., 2], quantity="field", phase=0.0)
        half_w, half_t = CORE_UM[0] / 2, CORE_UM[1] / 2
        ax.add_patch(
            Rectangle(
                (-half_w, -half_t),
                CORE_UM[0],
                CORE_UM[1],
                fill=False,
                lw=0.8,
                ec="#262626",
            )
        )
        n_eff = float(data[f"{name}_n_eff"])
        ax.set_title(f"{title}, $n_\\mathrm{{eff}}={n_eff:.3f}$")
        ax.set_xlabel("$y$ (µm)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("$z$ (µm)")
    save(
        fig,
        alt=(
            "Electric field magnitude of the TE0 and TM0 modes of a 500 nm by "
            "220 nm silicon strip on the port face, with arrows of the transverse "
            "field at the instant of its peak: TE0 points along the wafer, "
            "TM0 normal to it"
        ),
    )


def np_norm(e):
    """The modulus of the three components of a field, per point."""
    import numpy as np

    return np.sqrt((np.abs(e) ** 2).sum(axis=-1))
