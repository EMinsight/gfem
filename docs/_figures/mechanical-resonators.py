"""The two flexural modes of the clamped cantilever, as warped bodies."""

SECTION = "A 3D body"

# The pages print four significant digits: 1e-3 relative covers the rounding, as
# the page's own test does.
TOLERANCE = 1e-3

SWING = (
    0.1  # the largest displacement, of the length: the beam is thin, so show the bend
)


def compute(ns):
    """The cantilever's outer surface and the displacement of its two modes.

    The displacement is $(u_x, u_y, u_z)$ at the surface nodes, each mode turned so
    that its largest component's peak is real and positive, and divided by its
    largest $|u|$.
    """
    import numpy as np
    from gfem_recipe_figures import boundary

    mesh, res = ns["model"].mesh, ns["res"]
    nodes, triangles = boundary(
        mesh.nodes, mesh.tetrahedra, np.ones(len(mesh.tetrahedra), bool)
    )
    out = {"nodes": nodes, "triangles": triangles}
    for k in range(2):
        u = res.displacement(k)
        field = np.column_stack(
            [np.nan_to_num(np.asarray(u[c].at(nodes.astype(float)))) for c in "xyz"]
        )
        main = int(
            np.argmax(np.abs(field).max(axis=0))
        )  # the component that moves most
        field = field * np.exp(
            -1j * np.angle(field[np.argmax(np.abs(field[:, main])), main])
        )
        out[f"u{k}"] = field / np.abs(field).max()
        out[f"f{k}_khz"] = np.array(float(res.frequency[k]) / 1e3)
    return out


def draw(data, save):
    """The vertical bending mode, then the sideways one."""
    draw_mode(
        data,
        save,
        0,
        "",
        2,
        what=f"vertical bending mode at {float(data['f0_khz']):.1f} kHz",
        along="vertical (z)",
    )
    draw_mode(
        data,
        save,
        1,
        "overtone",  # the page's figure name; the mode is the sideways fundamental
        1,
        what=f"sideways bending mode at {float(data['f1_khz']):.1f} kHz",
        along="sideways (y)",
        top=True,
    )


def draw_mode(data, save, k, suffix, c, *, what, along, top=False):
    """One mode: the warped surface coloured by its signed main component."""
    import numpy as np
    import pyvista as pv
    from gfem_recipe_figures import surface, warp

    nodes, triangles, u = data["nodes"], data["triangles"], data[f"u{k}"]
    body = pv.PolyData(
        nodes, np.column_stack([np.full(len(triangles), 3), triangles]).ravel()
    )
    moved = warp(
        body,
        u,
        # A display choice: from above the bend reads against the 10 um width only
        # at twice the swing of the side view; the colours carry the amplitude.
        scale=(2 * SWING if top else SWING) * float(np.ptp(nodes, axis=0).max()),
    )
    view = pv.Plotter(off_screen=True)
    if top:  # from above: the sideways bend is in the plane of the plate
        view.view_xy()
    else:  # from the side: the bend is in the thickness
        view.view_xz()
        view.camera.azimuth = 12.0
        view.camera.elevation = 18.0
    shown = surface(view, moved.points, triangles, np.real(u[:, c]), "signed")
    shown._gfem_warp = moved._gfem_warp  # noqa: SLF001  (the sidecar's displacement)
    save(
        view,
        suffix,
        kind="signed",
        alt=(
            f"The {what}, of a 100 um by 10 um by 2 um silica cantilever clamped at "
            f"its anchor, seen {'from above' if top else 'from the side'}, drawn "
            f"warped by its displacement and coloured by the {along} displacement, "
            "red positive and blue negative"
        ),
    )
