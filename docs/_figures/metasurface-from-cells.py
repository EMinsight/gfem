"""Phase and transmission of a ridge cell against its width, samples and interpolant."""

SECTION = "Tabulate the cell"
STAND_IN = (
    "silicon nitride ridges 0.6 µm tall at a 0.3 µm pitch on glass, infinite along e2"
)


def build_stand_in(workdir):
    """Write the page's ``ridge_cell.msh``."""
    from recipe_stand_ins import ridge_cell

    ridge_cell(workdir)


def compute(ns):
    """The tabulated transmission and its Hermite interpolant, per wavelength."""
    import numpy as np
    from scipy.constants import c

    response = ns["response"]
    row = response.ports.index("top (0, 0) TE")
    column = response.excited.index("bottom (0, 0) TE")
    widths = np.asarray(response.parameter, dtype=float)
    fine = np.linspace(widths[0], widths[-1], 161)
    line = np.array([np.asarray(response(w).values)[:, row, column] for w in fine])
    samples = np.asarray(response.values)[:, :, row, column]
    return {
        "width_nm": widths * 1e3,
        "fine_nm": fine * 1e3,
        "wavelength_nm": c / np.asarray(response.frequency, dtype=float) * 1e9,
        "samples": samples,
        "line": line,
    }


def draw(data, save):
    """Phase delay and transmittance of the specular order against the width."""
    import numpy as np
    from gfem_recipe_figures import new_figure

    fig = new_figure(4.2)
    top, bottom = fig.subplots(2, 1, sharex=True)
    for k, wavelength in enumerate(data["wavelength_nm"]):
        # the dense line unwraps along the width; the samples take its branch
        # at the first width (the two agree there up to a multiple of 360 deg)
        phase = np.degrees(np.unwrap(np.angle(data["line"][:, k])))
        samples = np.degrees(np.unwrap(np.angle(data["samples"][:, k])))
        samples += 360.0 * np.round((phase[0] - samples[0]) / 360.0)
        # the absolute branch is arbitrary; a metasurface uses the phase delay
        # across the library, so both curves start at 0 deg at the narrowest ridge
        samples -= phase[0]
        phase -= phase[0]
        (line,) = top.plot(data["fine_nm"], phase, lw=1.2, label=f"{wavelength:.0f} nm")
        top.plot(data["width_nm"], samples, "o", color=line.get_color(), markersize=4)
        bottom.plot(
            data["fine_nm"],
            abs(data["line"][:, k]) ** 2,
            lw=1.2,
            color=line.get_color(),
        )
        bottom.plot(
            data["width_nm"],
            abs(data["samples"][:, k]) ** 2,
            "o",
            color=line.get_color(),
            markersize=4,
        )
    top.set_ylabel(r"$\Delta \arg t$ (°)")
    bottom.set_ylabel(r"$|t|^2$ (dimensionless)")
    bottom.set_xlabel("ridge width (nm)")
    top.legend(loc="best")
    save(
        fig,
        dimensionless=(r"$|t|^2$ (dimensionless)",),
        alt=(
            "Phase and transmittance of the specular order of a silicon nitride ridge "
            "cell against ridge width from 70 to 230 nanometres at 532 and 633 "
            "nanometres: the phase, relative to the narrowest ridge, falls by about "
            "170 degrees at 532 nm and 150 at "
            "633 nm, the transmittance stays between 0.83 and 0.98, and the "
            "interpolating lines pass through the 21 solved widths"
        ),
    )
