"""The passband the objective averages, and where the permittivity moves it."""

SECTION = "A passband objective"
STAND_IN = (
    "a gap-coupled half-wave line, 12.4 mm long, in ε = 4.4 above a ground "
    "plane, between 50 Ω lumped ports"
)
PIXEL_UM = 25.0  # the map's pixel: half the narrowest cell (the 50 µm gap)


def build_stand_in(workdir):
    """Write the page's ``filter.msh``: the line resonator, 3 264 tets, in µm."""
    from recipe_stand_ins import filter_line

    filter_line(workdir)


def compute(ns):
    r"""The page's sweep read as $|S_{21}|^2$, and its gradient over the strip plane.

    The sweep is one more forward solve of the page's ``model`` and ``problem``
    (the page's objective keeps only the mean). ``grad`` is summed over the
    elements of each column of cells (the same $x$ and $y$), so the map is the
    derivative of the objective with respect to the permittivity of a column,
    and the sum over the map is the page's gradient summed over all elements.
    """
    import numpy as np

    import gfem

    result = gfem.solve(ns["model"], ns["problem"])
    s21 = np.abs(np.asarray(result.s["p2", "p1"])) ** 2
    mesh = ns["mesh"]
    nodes = np.asarray(mesh.imported_nodes) * 1e6  # µm
    rows = mesh.volume_elements[mesh.elements("substrate")]
    centre = nodes[rows].mean(axis=1)
    x_edges, y_edges = (np.unique(np.round(nodes[:, i], 6)) for i in (0, 1))
    column = np.searchsorted(x_edges, centre[:, 0]) - 1
    row = np.searchsorted(y_edges, centre[:, 1]) - 1
    total = np.zeros((len(y_edges) - 1, len(x_edges) - 1))
    np.add.at(total, (row, column), np.asarray(ns["grad"]))
    # a regular pixel grid by nearest cell
    x = np.arange(x_edges[0] + PIXEL_UM / 2, x_edges[-1], PIXEL_UM)
    y = np.arange(y_edges[0] + PIXEL_UM / 2, y_edges[-1], PIXEL_UM)
    image = total[np.searchsorted(y_edges, y) - 1, :][
        :, np.searchsorted(x_edges, x) - 1
    ]
    gap = _check(ns)
    return {
        "check_h": np.array(CHECK_H),
        "check_gap": gap,
        "frequency_ghz": np.asarray(ns["problem"].frequency) / 1e9,
        "s21_power": s21,
        "x_um": x,
        "y_um": y,
        "grad_column": image,
        "value": np.array(float(ns["value"])),
        "grad_sum": np.array(float(np.sum(ns["grad"]))),
    }


# Central difference along a random direction v with entries in [-1, 1]. Its error
# is about h^2 |f'''| / 6 (truncation) plus eps |f| / h (round-off of two solves,
# eps about 1e-12 relative, f about 0.8): the round-off alone is 8e-9 at
# h = 1e-4 and 8e-10 at 1e-3, against a directional derivative of 1.2e-3, so
# 1e-3 is the better step and 1e-4 shows the round-off side.
CHECK_H = (1e-3, 1e-4)


def _check(ns):
    """Relative gap between ``grad @ v`` and a central difference, per step."""
    import jax.numpy as jnp
    import numpy as np

    import gfem

    n = len(ns["grad"])
    v = np.random.default_rng(0).uniform(-1.0, 1.0, n)
    exact = float(np.asarray(ns["grad"]) @ v)
    gaps = []
    for h in CHECK_H:
        values = []
        for sign in (1.0, -1.0):
            gfem.release_memory()  # each evaluation afresh, as the page says
            values.append(float(ns["passband_loss"](jnp.full(n, 4.4) + sign * h * v)))
        fd = (values[0] - values[1]) / (2 * h)
        gaps.append(abs(fd - exact) / abs(exact))
        print(  # noqa: T201  (the check's result is read on the console)
            f"h={h:g}: adjoint {exact:.6e}, central {fd:.6e}, gap {gaps[-1]:.2e}"
        )
    return np.array(gaps)


def draw(data, save):
    r"""$|S_{21}|^2$ against frequency, then the gradient on the plan of the line."""
    from gfem_recipe_figures import field_map, new_figure

    fig = new_figure(2.9)
    ax = fig.subplots()
    ax.plot(data["frequency_ghz"], data["s21_power"], "o-", markersize=4)
    ax.set_xlabel("frequency (GHz)")
    ax.set_ylabel(r"$|S_{21}|^2$")
    ax.set_ylim(0, 1)
    save(
        fig,
        dimensionless=(r"$|S_{21}|^2$",),
        alt=(
            "Transmission power of a gap-coupled half-wave line between 4 and "
            "6 GHz on 21 points: a passband peaks near 4.8 GHz at about 0.9 and "
            "falls below 0.1 at the edges of the band"
        ),
    )

    x, y = data["x_um"] / 1e3, data["y_um"] / 1e3
    fig = new_figure(3.0)
    ax = fig.subplots()
    field_map(
        ax,
        (x[0], x[-1], y[0], y[-1]),
        data["grad_column"] * 1e3,  # a scaled unit, no offset text
        "signed",
        label=r"$10^{3}\,\partial J/\partial\varepsilon_r$ per column",
    )
    ax.set_xlabel("$x$ (mm)")
    ax.set_ylabel("$y$ (mm)")
    ax.set_aspect("equal")
    save(
        fig,
        "gradient",
        dimensionless=(r"$10^{3}\,\partial J/\partial\varepsilon_r$ per column",),
        alt=(
            "Gradient of the mean transmission deficit with respect to the "
            "permittivity, summed over the thickness of each column of cells, on "
            "the plan of the line: negative stripes at the two gaps and positive "
            "values towards the "
            "resonator ends"
        ),
    )
