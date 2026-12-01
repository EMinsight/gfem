"""The group index of the filled guide against its scale, with the adjoint slope."""

SECTION = "The gradient with respect to the face"


def compute(ns):
    r"""$n_g$ of the stencil for the port face scaled by $1 + s$, and the closed form.

    The closed form is the TE10 mode of a filled guide of width $a(1+s)$:
    $n_g = N^2/n_\mathrm{eff}$, $n_\mathrm{eff}^2 = N^2 - (\lambda_0/2a(1+s))^2$.
    """
    import numpy as np

    scale = np.linspace(-0.06, 0.06, 9)
    nodes = np.asarray(ns["nodes"])
    move = np.asarray(ns["move"])
    stencil = [float(ns["stencil"](nodes + s * move)[0]) for s in scale]
    width = nodes[:, 0].max() - nodes[:, 0].min()  # m: the mesh holds SI nodes
    n, f0, c = ns["N"], ns["f0"], ns["c"]
    fine = np.linspace(scale[0], scale[-1], 61)
    n_eff = np.sqrt(n**2 - (c / f0 / (2 * width * (1 + fine))) ** 2)
    return {
        "scale": scale,
        "n_g": np.array(stencil),
        "fine_scale": fine,
        "closed_n_g": n**2 / n_eff,
        "n_g_0": np.array(float(ns["n_g"])),
        "slope": np.array(float(ns["jnp"].sum(ns["grad_n_g"] * ns["move"]))),
    }


def draw(data, save):
    """The stencil's points, the closed form and the adjoint slope at $s = 0$."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    (closed,) = ax.plot(
        data["fine_scale"], data["closed_n_g"], "--", label="closed form"
    )
    closed.set_color("#262626")
    ax.plot(data["scale"], data["n_g"], "o", markersize=4, label="stencil")
    slope, n_0 = float(data["slope"]), float(data["n_g_0"])
    short = data["scale"][[2, 6]]
    ax.plot(short, n_0 + slope * short, "-", lw=2.2, label="adjoint slope at $s=0$")
    ax.set_xlabel("face scale $s$ (dimensionless)")
    ax.set_ylabel("group index $n_g$")
    ax.legend(loc="upper right")
    save(
        fig,
        dimensionless=("face scale $s$ (dimensionless)", "group index $n_g$"),
        alt=(
            "Group index of the TE10 mode of a filled rectangular guide against "
            "the scale of its section, the stencil and the closed form agreeing, "
            "with the slope that the adjoint gives at zero"
        ),
    )
