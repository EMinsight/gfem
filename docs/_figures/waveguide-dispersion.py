"""The group index and dispersion of the 500 nm strip over the band of the page."""

SECTION = "Over a band"


def compute(ns):
    """The band's wavelengths, group index and dispersion from the page's solve."""
    import numpy as np

    mode = ns["mode"]
    wavelength = np.asarray(ns["wavelength"])
    return {
        "wavelength_nm": wavelength * 1e9,
        "n_g": mode.n_g.real,
        "D_ps_nm_km": mode.D.real * 1e6,  # s/m^2 -> ps/(nm km)
        "printed": np.array([0, 5, 10, 15, 20]),  # the rows the page prints
    }


def draw(data, save):
    """Group index above, dispersion below, one wavelength axis."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(4.2)
    top, bottom = fig.subplots(2, 1, sharex=True)
    wavelength, rows = data["wavelength_nm"], data["printed"]
    for ax, key in ((top, "n_g"), (bottom, "D_ps_nm_km")):
        (line,) = ax.plot(wavelength, data[key])
        ax.plot(
            wavelength[rows],
            data[key][rows],
            "o",
            color=line.get_color(),
            markersize=4,
        )
    top.set_ylabel("group index $n_g$")
    bottom.set_ylabel("dispersion $D$ (ps nm$^{-1}$ km$^{-1}$)")
    bottom.set_xlabel("wavelength (nm)")
    top.label_outer()
    save(
        fig,
        dimensionless=("group index $n_g$",),
        alt=(
            "Group index and dispersion of a 500 nm by 220 nm silicon strip "
            "against wavelength from 1450 to 1650 nm"
        ),
    )
