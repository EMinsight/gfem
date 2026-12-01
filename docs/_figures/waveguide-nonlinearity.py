"""The Kerr coefficient of the 500 nm strip over the band of the page."""

SECTION = "The nonlinear coefficient over a band"


def compute(ns):
    r"""The band's wavelengths, $\gamma$ and the effective area, from the page."""
    import numpy as np

    gamma = np.asarray(ns["gamma"])
    return {
        "wavelength_nm": np.asarray(ns["wavelength"]) * 1e9,
        "gamma_re": gamma.real,
        "gamma_im": gamma.imag,
        "a_eff_um2": np.asarray(ns["a_eff"]) * 1e12,  # m^2 -> um^2
        "printed": np.array([0, 5, 10, 15, 20]),  # the rows the page prints
    }


def draw(data, save):
    r"""The real part of $\gamma_\mathrm{NL}$ above, its imaginary part below."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(4.2)
    top, bottom = fig.subplots(2, 1, sharex=True)
    wavelength, rows = data["wavelength_nm"], data["printed"]
    for ax, key in ((top, "gamma_re"), (bottom, "gamma_im")):
        (line,) = ax.plot(wavelength, data[key])
        ax.plot(
            wavelength[rows],
            data[key][rows],
            "o",
            color=line.get_color(),
            markersize=4,
        )
    top.set_ylabel(r"$\mathrm{Re}\,\gamma_\mathrm{NL}$ (1/(W m))")
    bottom.set_ylabel(r"$\mathrm{Im}\,\gamma_\mathrm{NL}$ (1/(W m))")
    bottom.set_xlabel("wavelength (nm)")
    top.label_outer()
    save(
        fig,
        alt=(
            "Real and imaginary parts of the Kerr coefficient of a 500 nm by "
            "220 nm silicon strip against wavelength from 1450 to 1650 nm"
        ),
    )
