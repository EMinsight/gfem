"""The ceramic line's temperature rise at 1 W, and the heat of two coherent ports."""

SECTION = "Coherent and incoherent drives"

PHASES = 13  # incident phase of port 2: 0 to 2 pi in steps of pi / 6


def compute(ns):
    """The rise on the mid-plane, the ceramic's outline and the heat against phase."""
    import numpy as np
    from gfem_recipe_figures import boundary, grid

    import gfem

    mesh, model, result, f = ns["mesh"], ns["model"], ns["result"], ns["f"]
    x = np.linspace(0.0, 40e-3, 161)
    y = np.linspace(0.0, 6e-3, 25)
    points, shape = grid(x=x, y=y, z=0.5e-3)
    rise = np.nan_to_num(np.asarray(ns["steady"].rise.at(points)).reshape(shape))
    nodes, triangles = boundary(
        mesh.nodes, mesh.tetrahedra, np.asarray(mesh.elements("design"))
    )
    phase = np.linspace(0.0, 2.0 * np.pi, PHASES)
    power = []
    for p in phase:
        both = gfem.electromagnetic_heating(
            result,
            model=model,
            frequency=f,
            incident_power={"p1": 0.5, "p2": 0.5},
            incident_phase={"p2": float(p)},
        )
        power.append(float(gfem.solve(model, gfem.SteadyThermal(both)).power))
    return {
        "rise_k": rise,
        "ceramic_nodes": nodes,
        "ceramic_triangles": triangles,
        "phase_rad": phase,
        "power_w": np.array(power),
        "separate_w": np.array(float(ns["apart"].power)),
    }


def draw(data, save):
    """The 3D render of the rise, then the heat against the phase between the ports."""
    draw_render(data, save)
    draw_phase(data, save)


def draw_render(data, save):
    """The temperature rise on the plane midway between the plates."""
    import pyvista as pv
    from gfem_recipe_figures import plane, surface

    view = pv.Plotter(off_screen=True)
    plane(
        view,
        (0.0, 0.0, 0.5e-3),
        ((40e-3, 0.0, 0.0), (0.0, 6e-3, 0.0)),
        data["rise_k"],
        "temperature",
        label="rise (K)",
    )
    surface(view, data["ceramic_nodes"], data["ceramic_triangles"], opacity=0.25)
    view.set_scale(zscale=4.0)  # the line is 1 mm high: stretch it
    save(
        view,
        kind="temperature",
        alt=(
            "Temperature rise of the 40 mm ceramic line for 1 W incident on port 1 "
            "at 5 GHz, on the plane midway between the plates, held at 300 K at the "
            "bottom: the ceramic over the middle 20 mm warms by a few hundredths of "
            "a kelvin, the air-filled ends by a tenth"
        ),
    )


def draw_phase(data, save):
    """The total heat of two equal tones against their phase, and the separate tones."""
    import numpy as np
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    ax.plot(data["phase_rad"], data["power_w"], "o-", markersize=4, label="coherent")
    ax.axhline(
        float(data["separate_w"]),
        ls="--",
        color="#262626",
        lw=0.9,
        label="separate tones",
    )
    ax.set_xlabel("phase of port 2, $\\phi_2$ (rad)")
    ax.set_ylabel("heat (W)")
    ax.set_xticks([0.0, np.pi, 2.0 * np.pi], ["0", r"$\pi$", r"$2\pi$"])
    ax.legend()
    save(
        fig,
        "phase",
        alt=(
            "Total heat of 0.5 W incident on each of the two ports against the phase "
            "of port 2: 0.30 W when the waves add, 0.042 W when they oppose, and the "
            "0.171 W of the separate tones between"
        ),
    )
