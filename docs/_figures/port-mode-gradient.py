r"""The reflection against the feed filling, and the adjoint against differences."""

SECTION = "A design that reaches the ports"
HEAVY = True  # about 6 minutes of 3D solves: 7 fillings and 12 central differences

FILLINGS = (
    1.0,
    1.5,
    2.0,
    2.5,
    3.0,
    3.5,
    4.0,
)  # feed $\varepsilon_r$, from the page's 1
STEPS = (
    1e-1,
    1e-2,
    1e-3,
    1e-4,
    1e-5,
    1e-6,
)  # central-difference steps in $\varepsilon_r$


def compute(ns):
    r"""$\langle|S_{11}|^2\rangle$ on a grid of fillings, and the gap to the adjoint.

    The adjoint is the page's ``jax.grad`` at a filling of 1; each central
    difference is released from memory before its solve, as the page does.
    """
    import numpy as np

    import gfem

    reflection, grad = ns["reflection"], float(ns["grad"])
    curve = []
    for eps in FILLINGS:
        if eps == 1.0:  # the page's own value
            curve.append(float(ns["value"]))
            continue
        gfem.release_memory()
        curve.append(float(reflection(eps)))
    gaps = []
    for h in STEPS:
        gfem.release_memory()
        up = float(reflection(1.0 + h))
        gfem.release_memory()
        down = float(reflection(1.0 - h))
        gaps.append(abs((up - down) / (2 * h) - grad))
    return {
        "filling": np.array(FILLINGS),
        "reflection": np.array(curve),
        "value": np.array(float(ns["value"])),
        "gradient": np.array(grad),
        "step": np.array(STEPS),
        "gap": np.array(gaps),
    }


def draw(data, save):
    """The curve with the adjoint's tangent, then the gap to the central difference."""
    draw_curve(data, save)
    draw_gap(data, save)


def draw_curve(data, save):
    r"""$\langle|S_{11}|^2\rangle$ against the feed's $\varepsilon_r$, tangent."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    ax.plot(data["filling"], data["reflection"], "-o", markersize=3, label="solves")
    # The tangent spans the first interval of the solves only: further on the curve
    # bends away from it, and a longer line would hide the tangency at 1.
    reach = [1.0, 2.0]
    value, slope = float(data["value"]), float(data["gradient"])
    ax.plot(
        reach,
        [value + slope * (eps - 1.0) for eps in reach],
        "--",
        color="#262626",
        lw=0.9,
        label="adjoint gradient at 1",
    )
    ax.set_xlabel(r"feed permittivity $\varepsilon_r$ (dimensionless)")
    ax.set_ylabel(r"mean $|S_{11}|^2$ (dimensionless)")
    ax.legend(loc="upper right")
    save(
        fig,
        dimensionless=(
            r"feed permittivity $\varepsilon_r$ (dimensionless)",
            r"mean $|S_{11}|^2$ (dimensionless)",
        ),
        alt=(
            "Mean reflected power of the line into 50 ohm terminations against the "
            "relative permittivity of its feed filling from 1 to 4: it falls from "
            "0.63, and the dashed line of the adjoint gradient is tangent to it at 1"
        ),
    )


def draw_gap(data, save):
    """The central difference's distance from the adjoint against its step, log-log."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    ax.loglog(data["step"], data["gap"], "-o", markersize=3, label="central difference")
    first = float(data["gap"][0]) / float(data["step"][0]) ** 2
    ax.loglog(
        data["step"],
        first * data["step"] ** 2,
        "--",
        color="#262626",
        lw=0.8,
        label=r"$\propto h^2$",
    )
    ax.set_xlabel(r"step $h$ in $\varepsilon_r$ (dimensionless)")
    ax.set_ylabel("gap to the adjoint (dimensionless)")
    ax.legend(loc="upper left")
    save(
        fig,
        "gap",
        dimensionless=(
            r"step $h$ in $\varepsilon_r$ (dimensionless)",
            "gap to the adjoint (dimensionless)",
        ),
        alt=(
            "Distance between the central difference and the adjoint gradient against "
            "the step, on logarithmic axes: it falls as the square of the step "
            "until the solves' noise takes over, so the difference converges to it"
        ),
    )
