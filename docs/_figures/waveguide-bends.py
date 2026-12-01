"""The field of the 1 um bent mode over one period."""

SECTION = "A bent strip"


def compute(ns):
    """The bent mode's field on a plane of the section, in V/m.

    The mode's phase is arbitrary: it is turned so that the largest $|E_x|$ is
    real and positive, which makes phase 0 the instant of the field's peak.
    """
    import numpy as np
    from gfem_recipe_figures import grid

    # The layer that absorbs the bend's radiation starts at 2 um: past it the field
    # is the stretched one, not a physical field.
    x = np.linspace(-0.6e-6, 2.0e-6, 131)
    y = np.linspace(-0.45e-6, 0.67e-6, 57)
    points, shape = grid(x=x, y=y, z=0.0)
    field = np.nan_to_num(np.asarray(ns["bent"].e_field.at(points))[0])
    turn = np.exp(-1j * np.angle(field[np.argmax(np.abs(field[:, 0]))][0]))
    return {
        "x_um": x * 1e6,
        "y_um": y * 1e6,
        "e": (field * turn).reshape(*shape, 3),
    }


def draw(data, save):
    r"""$\mathrm{Re}\,E_x$ of the bent mode, a loop over one period."""
    from gfem_recipe_figures import field_map, harmonic, new_figure
    from matplotlib.patches import Rectangle

    x, y, e = data["x_um"], data["y_um"], data["e"][..., 0]
    fig = new_figure(2.6)
    ax = fig.subplots()
    image = field_map(
        ax,
        (x[0], x[-1], y[0], y[-1]),
        e,
        "signed",
        label="$\\mathrm{Re}\\,E_x$ (V/m)",
    )
    ax.add_patch(Rectangle((-0.25, 0.0), 0.5, 0.22, fill=False, lw=0.8, ec="#262626"))
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$y$ (µm)")
    ax.set_aspect("equal")
    save(
        fig,
        "mode",
        frames=harmonic(image, e),
        alt=(
            "Horizontal electric field of the mode of a 500 nm by 220 nm silicon "
            "strip bent at a 1 um radius, over one period: the field is pushed "
            "towards the outer side of the bend"
        ),
    )
