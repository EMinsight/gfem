"""The cross sections of the sphere against its Mie series, across the near infrared."""

SECTION = "Compare with Mie"

WAVELENGTHS_UM = (0.7, 1.5)  # the span of the sweep
SOLVED = 9  # wavelengths solved with gfem
DENSE = 81  # wavelengths of the Mie curves


def compute(ns):
    """The gfem sweep and the Mie series from 0.7 to 1.5 um, at a fixed index.

    The page's model (order 3, the TE wave) is solved at ``SOLVED`` wavelengths in
    one call; the Mie series at the meshed volume's radius is read on a dense grid.
    Cross sections are in um$^2$.
    """
    import numpy as np
    from scipy.constants import c as c0

    import gfem

    sphere = ns["model"].materials["sphere"]
    eps = float(sphere.eps_r) * (1.0 - 1j * float(sphere.tan_delta))  # 4 - i
    radius = float(ns["radius"])
    wavelength = np.linspace(*WAVELENGTHS_UM, SOLVED)
    problem = gfem.Driven(
        c0 / (wavelength * 1e-6), sources=ns["waves"][:1], keep_fields=True
    )
    result = gfem.solve(ns["model"], problem, options=gfem.SolverOptions(order=3))
    xs = gfem.cross_sections(result, "te", model=ns["model"])
    solved = np.stack(
        [
            np.asarray(q, float) * 1e12
            for q in (xs.extinction, xs.absorption, xs.scattering)
        ]
    )
    dense = np.linspace(*WAVELENGTHS_UM, DENSE)
    mie = np.stack(
        [
            np.array(ns["mie"](eps, 2 * np.pi * radius / (w * 1e-6)))
            * np.pi
            * radius**2
            * 1e12
            for w in dense
        ],
        axis=1,
    )
    return {
        "wavelength_um": wavelength,
        "gfem": solved,
        "mie_wavelength_um": dense,
        "mie": mie,
    }


def draw(data, save):
    """Extinction, absorption and scattering against the wavelength: gfem and Mie."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.9)
    ax = fig.subplots()
    names = ("extinction", "absorption", "scattering")
    for row, name in enumerate(names):
        ax.plot(
            data["wavelength_um"], data["gfem"][row], "o-", markersize=4, label=name
        )
        ax.plot(
            data["mie_wavelength_um"],
            data["mie"][row],
            "--",
            color="#262626",
            lw=0.9,
            label="Mie" if row == 0 else None,
        )
    ax.set_xlabel("wavelength (µm)")
    ax.set_ylabel(r"cross section (µm$^2$)")
    ax.set_ylim(bottom=0.0)
    ax.legend()
    save(
        fig,
        alt=(
            "Extinction, absorption and scattering cross sections of a sphere of "
            "radius 0.24 um and permittivity 4 - i against the wavelength from 0.7 "
            "to 1.5 um, solved with gfem and from the Mie series: they agree to "
            "a few percent, the absorption least well"
        ),
    )
