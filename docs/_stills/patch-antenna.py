"""Card still of the patch-antenna tutorial: the tuned patch and its substrate field."""

CLIP = 0.6  # of the peak field: the colour scale tops out here, so the field reads


def card(ns):
    """Draw |E| on the plane inside the tuned patch's substrate, under its copper."""
    import pyvista as pv
    from gfem_stills import save_still

    plane, part, tuned = ns["plane"], ns["part"], ns["tuned_model"].mesh
    view = pv.Plotter(off_screen=True)
    view.add_mesh(
        plane,
        scalars="E (kV/m)",
        clim=(0, CLIP * float(plane["E (kV/m)"].max())),
        show_scalar_bar=False,
    )
    view.add_mesh(part("patch", on=tuned), color="grey", opacity=0.5)
    save_still(view, "patch-antenna", "magnitude")
