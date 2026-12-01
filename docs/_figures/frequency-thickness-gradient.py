"""The line's group delay: the adjoint and the difference against the cascade."""

SECTION = "Group delay of the line"

# frequencies of the cascade's curve: 80 a GHz, so about 190 per fringe (the shortest
# fringe is 1/tau = 2.4 GHz wide)
POINTS = 400


def compute(ns):
    r"""$\tau$ of the cascade on a dense grid, and the page's two solved estimates."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    dense = jnp.linspace(3e9, 8e9, POINTS)
    exact = -jax.vmap(jax.grad(ns["cascade_phase"]))(dense) / (2 * jnp.pi)
    return {
        "frequency_ghz": np.asarray(dense) / 1e9,
        "cascade_ps": np.asarray(exact) * 1e12,
        "sweep_ghz": np.asarray(ns["f"]) / 1e9,
        "adjoint_ps": np.asarray(ns["tau"]) * 1e12,
        "difference_ps": np.asarray(ns["tau_fd"]) * 1e12,
    }


def draw(data, save):
    r"""$\tau(f)$ as the closed form's line, with the two solved estimates as marks."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(3.0)
    ax = fig.subplots()
    ax.plot(data["frequency_ghz"], data["cascade_ps"], label="cascade")
    (adjoint,) = ax.plot(
        data["sweep_ghz"],
        data["adjoint_ps"],
        "o",
        markersize=5,
        label="adjoint, one reverse pass",
    )
    (fd,) = ax.plot(
        data["sweep_ghz"],
        data["difference_ps"],
        "x",
        markersize=7,
        label="central difference",
    )
    adjoint.set_color("#262626")
    fd.set_color("#262626")
    ax.set_xlabel("frequency (GHz)")
    ax.set_ylabel(r"group delay $\tau$ (ps)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    save(
        fig,
        alt=(
            "Group delay of the ceramic line from 3 to 8 GHz in picoseconds: the "
            "closed-form cascade oscillates between about 190 and 435 ps, and the "
            "adjoint and the central difference at six frequencies sit on it"
        ),
    )
