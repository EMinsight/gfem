"""The transmission of the sheet against its density, and the page's gradient there."""

SECTION = "The chain"
STAND_IN = (
    "a 60 µm parallel-plate line whose mid-plane sheet bridges the plates; "
    "uniform densities sweep the curves"
)
FREQUENCIES = (5e9, 8e9)  # the page's problem
DENSITIES = 21  # uniform densities of the sweep, 0 to 1
BETA = 4.0  # the page's projection sharpness
RHO0 = 0.5  # the page's start
CHECK_H = (1e-2, 1e-3)  # steps of the central difference, in rho


def build_stand_in(workdir):
    """Write the sheet mesh; return the ``mesh``, ``model`` and ``fixed`` it reads."""
    from recipe_stand_ins import sheet_design_line
    from scipy.constants import physical_constants

    import gfem

    path = sheet_design_line(workdir)
    mesh = gfem.Mesh.from_gmsh(path, length_unit="um")
    eta0 = physical_constants["characteristic impedance of vacuum"][0]
    # a parallel-plate line of plate separation d = 40 um and width w = 40 um has
    # Z = eta0 d / w
    z = eta0 * 40.0 / 40.0
    fixed = [gfem.PEC("plate1"), gfem.PEC("plate2")]
    model = gfem.Model(
        mesh,
        materials={"lower": gfem.Material(), "upper": gfem.Material()},
        boundaries=fixed,
        ports=[
            gfem.LumpedPort("p1", "port1", "+y", resistance=z),
            gfem.LumpedPort("p2", "port2", "+y", resistance=z),
        ],
    )
    return {"mesh": mesh, "model": model, "fixed": fixed}


def compute(ns):
    r"""$|S_{21}|^2$ at the page's two frequencies against a uniform density.

    The sweep builds the page's chain without its filter and projection: a
    uniform projected density $\tilde\rho$ on every face, the exponential
    interpolation and the same conductor. The page's own start ($\rho = 0.5$) is
    plotted with its tangent: the sum of ``grad`` is the derivative along a
    uniform change of $\rho$, divided by the slope of the filter and projection
    there to put it against $\tilde\rho$.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np
    from scipy.constants import physical_constants

    import gfem
    from gfem import design

    grid, blur = ns["grid"], ns["blur"]
    model, fixed = ns["model"], ns["fixed"]
    problem = gfem.Driven(frequency=FREQUENCIES)
    options = ns["options"]

    def power(density):
        fill = gfem.SheetField.interpolate(grid.to_faces(jnp.full(grid.shape, density)))
        metal = gfem.Conductor(
            "M1_design", conductivity=5.8e7, thickness=2e-6, fill=fill
        )
        s = gfem.solve(
            model.replace(boundaries=[*fixed, metal]), problem, options=options
        ).s
        return np.abs(np.asarray(s["p2", "p1"])) ** 2

    rho = np.linspace(0.0, 1.0, DENSITIES)
    curves = np.array([power(d) for d in rho])  # (densities, 2)
    # the slope of the filtered, projected density at the start, for a uniform change
    start = jnp.full(grid.shape, RHO0)
    _, slope = jax.jvp(
        lambda r: design.project(blur(r), beta=BETA), (start,), (jnp.ones_like(start),)
    )
    slope = float(np.mean(slope))
    tilde = float(np.mean(design.project(blur(start), beta=BETA)))
    eta0 = physical_constants["characteristic impedance of vacuum"][0]
    y_solid = 5.8e7 * 2e-6 / 2  # the page's sigma t / 2, S per square
    rho_c = 1.0 - np.log10(eta0 * y_solid) / np.log10(1e10)
    # The page's own function at uniform rho = 0.5 +- h: its central difference is
    # the sum of grad (a uniform change of every pixel). The error is about
    # h^2 |f'''| / 6 (truncation) plus eps |f| / h (round-off, eps about 1e-12 of
    # the direct solves). The transition of f has a width w of about 0.03 in rho,
    # so f''' / f' is about 1 / w^2 and the truncation is h^2 / (6 w^2) of the
    # slope, about 2e2 h^2 (2e-2 at h = 1e-2, 2e-4 at 1e-3: as measured), against
    # round-off of about 4e-10 at 1e-3.
    gaps = []
    exact = float(np.sum(ns["grad"]))
    for h in CHECK_H:
        values = []
        for sign in (1.0, -1.0):
            gfem.release_memory()  # each evaluation afresh
            values.append(
                float(ns["objective"](jnp.full(grid.shape, RHO0 + sign * h), BETA))
            )
        fd = (values[0] - values[1]) / (2 * h)
        gaps.append(abs(fd - exact) / abs(exact))
        print(  # noqa: T201  (the check's result is read on the console)
            f"h={h:g}: adjoint {exact:.6e}, central {fd:.6e}, gap {gaps[-1]:.2e}"
        )
    return {
        "check_h": np.array(CHECK_H),
        "check_gap": np.array(gaps),
        "density": rho,
        "power": curves,
        "frequency_ghz": np.array(FREQUENCIES) / 1e9,
        "rho_c": np.array(rho_c),
        "start_density": np.array(tilde),
        "start_value": np.array(float(ns["value"])),
        "start_slope": np.array(float(np.sum(ns["grad"])) / slope),
    }


def draw(data, save):
    r"""$|S_{21}|^2$ against the projected density, at 5 and 8 GHz."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.9)
    ax = fig.subplots()
    for k, f in enumerate(data["frequency_ghz"]):
        ax.plot(
            data["density"],
            data["power"][:, k],
            "o-",
            markersize=3.5,
            label=f"{f:g} GHz",
        )
    ax.axvline(float(data["rho_c"]), color="#262626", lw=0.9, ls="--")
    x0, y0, m = (
        float(data[k]) for k in ("start_density", "start_value", "start_slope")
    )
    ax.plot([x0], [y0], "o", color="#262626", markersize=5)
    ax.plot(
        [x0 - 0.12, x0 + 0.12],
        [y0 - 0.12 * m, y0 + 0.12 * m],
        color="#262626",
        lw=1.2,
        label="start and tangent (8 GHz objective)",
    )
    ax.set_xlabel(r"projected density $\tilde\rho$")
    ax.set_ylabel(r"$|S_{21}|^2$")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="center left")
    save(
        fig,
        dimensionless=(r"projected density $\tilde\rho$", r"$|S_{21}|^2$"),
        alt=(
            "Transmission power of the line against the density of the sheet "
            "bridging its plates, at 5 and 8 GHz: near 1 for a void sheet and near "
            "0 for a solid one, with the drop around the dashed centre of the "
            "interpolation window, and the start point with the tangent of the "
            "page's 8 GHz objective there"
        ),
    )
