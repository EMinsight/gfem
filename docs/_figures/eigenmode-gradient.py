"""Where the substrate's permittivity lowers the resonator's frequency."""

SECTION = "A frequency and loss objective"
STAND_IN = (
    "a 5.5 mm half-wave stripline resonator in a silicon-filled copper box; "
    "frequency gradient only"
)
PIXEL_UM = 50.0  # the map's pixel: a quarter of the coarsest cell
# Central difference along a random direction v with entries in [-1, 1] of the
# first eigenfrequency. Its error is about h^2 |f'''| / 6 (truncation) plus
# eps_eig f / h (the eigensolver's relative tolerance 1e-10, which the page sets,
# times the 7.6 GHz frequency, over the step): at h = 1e-3 the noise is 7.6e-4 Hz /
# 1e-3 = 0.8 Hz against a directional derivative of order 1e9 Hz, so 1e-3 is
# noise-limited at 1e-9 and 1e-2 shows the truncation side.
CHECK_H = (1e-2, 1e-3)


def build_stand_in(workdir):
    """Write the page's ``resonator.msh``: the stripline in its box, 26 112 tets."""
    from recipe_stand_ins import resonator_box

    resonator_box(workdir)


def _frequency(ns):
    """The first eigenfrequency (Hz) as a function of the substrate's permittivity."""
    import jax.numpy as jnp

    import gfem

    def f0(eps):
        m = ns["model"].with_material(
            "substrate", gfem.MaterialField(eps_r=eps, tan_delta=1e-6)
        )
        modes = gfem.solve(m, ns["problem"], options=ns["options"])
        return jnp.real(modes.frequency[0])

    return f0


def compute(ns):
    r"""$-\partial f_0/\partial\varepsilon_r$ on the plan, and its check.

    The page's own objective mixes the detuning with an arbitrarily weighted
    $1/Q$, so the figure differentiates the first eigenfrequency alone through
    the page's ``model``, ``problem`` and ``options``. The gradient is summed over
    each column of cells and divided by its footprint: GHz per unit $\varepsilon_r$
    and per mm$^2$ of plan. The gap is $|g\cdot v - D_h|/|g\cdot v|$ against a
    central difference $D_h$ along one random $v$.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    import gfem

    mesh, f0 = ns["mesh"], _frequency(ns)
    n = len(mesh.elements("substrate"))
    base = jnp.full(n, 11.45)
    freq, grad = jax.value_and_grad(f0)(base)
    grad = np.asarray(grad)
    nodes = np.asarray(mesh.imported_nodes) * 1e6  # µm
    rows = mesh.volume_elements[mesh.elements("substrate")]
    centre = nodes[rows].mean(axis=1)
    x_edges, y_edges = (np.unique(np.round(nodes[:, i], 6)) for i in (0, 1))
    column = np.searchsorted(x_edges, centre[:, 0]) - 1
    row = np.searchsorted(y_edges, centre[:, 1]) - 1
    total = np.zeros((len(y_edges) - 1, len(x_edges) - 1))
    np.add.at(total, (row, column), grad)
    area = np.outer(np.diff(y_edges), np.diff(x_edges)) * 1e-6  # mm^2
    x = np.arange(x_edges[0] + PIXEL_UM / 2, x_edges[-1], PIXEL_UM)
    y = np.arange(y_edges[0] + PIXEL_UM / 2, y_edges[-1], PIXEL_UM)
    per_area = -total / area / 1e9  # GHz per unit eps_r per mm^2
    image = per_area[np.searchsorted(y_edges, y) - 1, :][
        :, np.searchsorted(x_edges, x) - 1
    ]

    v = np.random.default_rng(0).uniform(-1.0, 1.0, n)
    exact = float(grad @ v)
    gaps = []
    for h in CHECK_H:
        values = []
        for sign in (1.0, -1.0):
            gfem.release_memory()
            values.append(float(f0(base + sign * h * v)))
        fd = (values[0] - values[1]) / (2 * h)
        gaps.append(abs(fd - exact) / abs(exact))
        print(  # noqa: T201  (the check's result is read on the console)
            f"h={h:g}: adjoint {exact:.6e} Hz, central {fd:.6e} Hz, gap {gaps[-1]:.2e}"
        )
    return {
        "x_um": x,
        "y_um": y,
        "sensitivity": image,
        "frequency_ghz": np.array(float(freq) / 1e9),
        "check_h": np.array(CHECK_H),
        "check_gap": np.array(gaps),
    }


def draw(data, save):
    r"""$-\partial f_0/\partial\varepsilon_r$ on the plan, the strip outlined in ink."""
    from gfem_recipe_figures import field_map, new_figure
    from matplotlib.patches import Rectangle

    x, y = data["x_um"] / 1e3, data["y_um"] / 1e3
    fig = new_figure(2.7)
    ax = fig.subplots()
    field_map(
        ax,
        (x[0], x[-1], y[0], y[-1]),
        data["sensitivity"],
        "sensitivity",
        label=r"$-\partial f_0/\partial\varepsilon_r$ (GHz/mm$^2$)",
    )
    ax.add_patch(Rectangle((1.25, 1.3), 5.5, 0.4, fill=False, lw=0.8, ec="#262626"))
    ax.set_xlabel("$x$ (mm)")
    ax.set_ylabel("$y$ (mm)")
    ax.set_aspect("equal")
    save(
        fig,
        alt=(
            "Sensitivity of the first eigenfrequency to the substrate permittivity "
            "on the plan of an 8 by 3 millimetre box, with the strip outlined: "
            "strongest under the strip's two open ends and weak elsewhere"
        ),
    )
