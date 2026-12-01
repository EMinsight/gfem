"""The free-carrier loss of the strip against wavelength, at 100 mW and 1 ns."""

SECTION = "Handoff to a pulse equation"


def compute(ns):
    r"""$\Gamma_R\sigma\theta\tau P^2$ on eleven wavelengths of the band, dB/cm.

    The mode is solved again on the denser grid; the page's three wavelengths are
    the ends and the middle of it.
    """
    import numpy as np

    import gfem

    wavelength = np.linspace(1.45e-6, 1.65e-6, 11)
    mode = gfem.solve(
        ns["model"],
        gfem.PortMode("wg", ns["c"] / wavelength),
        options=gfem.SolverOptions(order=3),
    )
    fc = gfem.free_carriers(ns["model"], mode, regions="core")
    sigma = 1.45e-21 * (wavelength / 1.55e-6) ** 2  # m^2, scaled as lambda^2
    density = np.asarray(fc.generation) * ns["tau"] * ns["power"] ** 2
    loss = np.asarray(fc.overlap) * sigma * density  # 1/m, power
    return {
        "wavelength_nm": wavelength * 1e9,
        "loss_db_cm": 4.343e-2 * loss,  # the page's factor: 1/m -> dB/cm
        "page_nm": np.asarray(ns["wavelength"]) * 1e9,
        "page_db_cm": 4.343e-2 * np.asarray(ns["loss"]),
    }


def draw(data, save):
    """The loss against the wavelength, the page's three rows marked."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.6)
    ax = fig.subplots()
    (line,) = ax.plot(data["wavelength_nm"], data["loss_db_cm"])
    ax.plot(
        data["page_nm"], data["page_db_cm"], "o", color=line.get_color(), markersize=4
    )
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("free-carrier loss (dB/cm)")
    save(
        fig,
        alt=(
            "Free-carrier absorption of a 500 nm by 220 nm silicon strip carrying "
            "100 mW with a 1 ns lifetime, against wavelength from 1450 to 1650 nm"
        ),
    )
