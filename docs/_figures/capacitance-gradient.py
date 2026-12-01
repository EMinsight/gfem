"""Where the oxide's permittivity moves the mutual capacitance, and the check."""

SECTION = "A mutual capacitance against a permittivity field"
STAND_IN = (
    "a 1 µm strip electrode on the oxide-nitride interface under a full top "
    "electrode, oxide 0.5 µm, nitride 0.25 µm"
)
# Central difference along a random direction v with entries in [-1, 1]:
# (f(p + h v) - f(p - h v)) / 2h. Its error is about h^2 |f'''| / 6 (truncation, a
# slope of 2 on the log-log axes) plus eps |f| / h (round-off of two direct solves,
# a slope of -1). A decade grid from 1e-7 to 1 shows both sides of the minimum,
# which sits near h = 1e-3.
STEPS = tuple(10.0**k for k in range(-7, 1))


def build_stand_in(workdir):
    """Write the page's ``stack.msh``: a strip between the oxide and the nitride."""
    from recipe_stand_ins import strip_stack

    strip_stack(workdir)


def compute(ns):
    r"""The page's ``grad`` on the section of the oxide, and its finite-difference gap.

    ``grad`` is summed over each column of elements (one across the depth, so one
    value per cell of the section) and divided by the cell's volume, a derivative
    in fF per unit $\varepsilon_r$ and per $\mu\mathrm{m}^3$. The gap is
    $|g\cdot v - D_h|/|g\cdot v|$ against the central difference $D_h$ of the
    page's ``coupling`` along one random $v$.
    """
    import jax.numpy as jnp
    import numpy as np
    from recipe_stand_ins import STACK_OXIDE

    import gfem

    mesh = ns["mesh"]
    nodes = np.asarray(mesh.imported_nodes) * 1e6  # µm
    grad = np.asarray(ns["grad"])
    rows = mesh.volume_elements[mesh.elements("oxide")]
    corners = nodes[rows]
    centre = corners.mean(axis=1)
    volume = (
        np.abs(
            np.einsum(
                "ij,ij->i",
                np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
                corners[:, 3] - corners[:, 0],
            )
        )
        / 6
    )
    x_edges, z_edges = (np.unique(np.round(nodes[:, i], 9)) for i in (0, 2))
    z_edges = z_edges[z_edges <= STACK_OXIDE + 1e-9]
    column = np.searchsorted(x_edges, centre[:, 0]) - 1
    layer = np.searchsorted(z_edges, centre[:, 2]) - 1
    total = np.zeros((len(z_edges) - 1, len(x_edges) - 1))
    cell = np.zeros_like(total)
    np.add.at(total, (layer, column), grad)
    np.add.at(cell, (layer, column), volume)

    n = len(grad)
    v = np.random.default_rng(0).uniform(-1.0, 1.0, n)
    exact = float(grad @ v)
    gaps = []
    for h in STEPS:
        values = []
        for sign in (1.0, -1.0):
            gfem.release_memory()
            values.append(float(ns["coupling"](jnp.full(n, 3.9) + sign * h * v)))
        gaps.append(abs((values[0] - values[1]) / (2 * h) - exact) / abs(exact))
    return {
        "x_um": 0.5 * (x_edges[1:] + x_edges[:-1]),
        "z_um": 0.5 * (z_edges[1:] + z_edges[:-1]),
        "grad_per_um3": total / cell,
        "value": np.array(float(ns["value"])),
        "steps": np.array(STEPS),
        "gap": np.array(gaps),
    }


def draw(data, save):
    r"""The gradient on the section of the oxide, then the check against $h$."""
    from gfem_recipe_figures import field_map, new_figure

    x, z = data["x_um"], data["z_um"]
    dx, dz = x[1] - x[0], z[1] - z[0]
    fig = new_figure(2.5)
    ax = fig.subplots()
    field_map(
        ax,
        (x[0] - dx / 2, x[-1] + dx / 2, z[0] - dz / 2, z[-1] + dz / 2),
        data["grad_per_um3"],
        "signed",
        label=r"$\partial C/\partial\varepsilon_r$ (fF/µm$^3$)",
    )
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$z$ (µm)")
    ax.set_aspect("equal")
    save(
        fig,
        alt=(
            "Gradient of the mutual capacitance with respect to the permittivity "
            "of each oxide element, on a section 4 µm wide and 0.5 µm high: it "
            "is confined to the edges of the strip electrode on the oxide's top "
            "face and nearly zero elsewhere"
        ),
    )

    fig = new_figure(2.8)
    ax = fig.subplots()
    ax.loglog(data["steps"], data["gap"], "o-", markersize=4)
    ax.set_xlabel("step $h$")
    ax.set_ylabel("relative gap to the adjoint")
    save(
        fig,
        "check",
        dimensionless=("step $h$", "relative gap to the adjoint"),
        alt=(
            "Relative gap between the adjoint directional derivative and a "
            "central difference of the mutual capacitance against the step, on "
            "logarithmic axes from 1e-7 to 1: a V shape with round-off on the "
            "left and truncation on the right"
        ),
    )
