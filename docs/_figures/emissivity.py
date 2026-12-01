"""Directional and hemispherical emissivity of a metal-backed film, closed form."""

SECTION = "Hemispherical emissivity"
STAND_IN = (
    "a flat 1.4 µm film (ε = 4, tan δ = 0.1) on a perfect conductor in a 2 µm cell"
)

FILM = 1.4e-6  # m, the stand-in film's thickness
EPS = 4.0 * (1 - 0.1j)  # the page's film, e^{+i omega t}


def build_stand_in(workdir):
    """Write the page's ``emitter_cell.msh``."""
    from recipe_stand_ins import emitter_cell

    emitter_cell(workdir)


def _absorptance(frequency, theta, polarization):
    r"""$1 - |r|^2$ of the film on a perfect conductor, from the air at angle ``theta``.

    The tangential field $(E, H) = (0, 1)$ at the conductor is carried through
    the film by its transfer matrix and the air's admittance reads the
    reflection; the loss of the film is the only absorption.
    """
    import numpy as np
    from scipy.constants import c

    k0 = 2 * np.pi * frequency / c
    kt = k0 * np.sin(theta)

    def admittance(eps):
        kz = np.sqrt(complex(k0**2 * eps - kt**2))
        return kz, (kz if polarization == "TE" else k0**2 * eps / kz)

    kz, y = admittance(EPS)
    arg = kz * FILM
    e, h = 1j * np.sin(arg) / y, np.cos(arg)
    y0 = admittance(1.0)[1]
    return 1.0 - abs((y0 * e - h) / (y0 * e + h)) ** 2


def compute(ns):
    """The page's TM and hemispherical emissivities and their closed forms."""
    import numpy as np

    band = np.asarray(ns["band"], dtype=float)
    e = ns["e"]
    theta = np.asarray(e.theta, dtype=float)
    fine = np.linspace(0.0, np.radians(88.0), 89)
    picks = [8, 4, 0]  # the shortest, the central and the longest wavelength
    closed = np.array([[_absorptance(band[i], t, "TM") for t in fine] for i in picks])
    # the cosine-weighted mean of the unpolarized emissivity over the hemisphere:
    # Gauss-Legendre in cos(theta), e_h = 2 * int_0^1 e(mu) mu dmu
    mu, weight = np.polynomial.legendre.leggauss(64)
    mu, weight = (mu + 1) / 2, weight / 2
    t = np.arccos(mu)
    hemispherical = np.array(
        [
            2
            * np.sum(
                weight
                * mu
                * 0.5
                * np.array(
                    [_absorptance(f, a, "TE") + _absorptance(f, a, "TM") for a in t]
                )
            )
            for f in band
        ]
    )
    from scipy.constants import c

    return {
        "theta_deg": np.degrees(theta),
        "values": np.asarray(e.values, dtype=float)[:, picks].T,  # (3, n_theta)
        "wavelength_um": c / band[picks] * 1e6,
        "fine_deg": np.degrees(fine),
        "closed": closed,
        "band_um": c / band * 1e6,
        "e_h": np.asarray(ns["e_h"], dtype=float),
        "e_h_closed": hemispherical,
    }


def draw(data, save):
    """TM emissivity against emission angle, then hemispherical against wavelength."""
    from gfem_recipe_figures import new_figure

    ink = "#262626"
    fig = new_figure(3.0)
    ax = fig.subplots()
    for k, wavelength in enumerate(data["wavelength_um"]):
        (line,) = ax.plot(data["fine_deg"], data["closed"][k], "--", lw=1.0)
        ax.plot(
            data["theta_deg"],
            data["values"][k],
            "o",
            color=line.get_color(),
            markersize=4,
            label=f"{wavelength:.1f} µm",
        )
    ax.plot([], [], "--", color=ink, lw=1.0, label="closed form")
    ax.set_xlabel("emission angle $\\theta$ (°)")
    ax.set_ylabel("TM emissivity (dimensionless)")
    ax.legend(loc="lower left")
    save(
        fig,
        dimensionless=("TM emissivity (dimensionless)",),
        alt=(
            "Transverse-magnetic emissivity of a metal-backed lossy film against "
            "emission angle from 0 to 80 degrees at wavelengths of 8.3, 10 and 12.5 "
            "micrometres: from 0.43, 0.51 and 0.37 at normal emission to 0.20, 0.15 "
            "and 0.12 at 80 degrees, the computed points on the closed-form curves"
        ),
    )

    fig = new_figure(3.0)
    ax = fig.subplots()
    ax.plot(
        data["band_um"],
        data["e_h_closed"],
        "--",
        color=ink,
        lw=1.0,
        label="closed form",
    )
    ax.plot(data["band_um"], data["e_h"], "o", markersize=4, label="gfem")
    ax.set_xlabel("wavelength (µm)")
    ax.set_ylabel("$e_h$ (dimensionless)")
    ax.legend(loc="best")
    save(
        fig,
        "hemispherical",
        dimensionless=("$e_h$ (dimensionless)",),
        alt=(
            "Hemispherical emissivity of the film against wavelength from 8.3 to "
            "12.5 micrometres: it rises from 0.47 to 0.55 near 9.5 micrometres and "
            "falls to 0.32, the computed points on the closed-form curve"
        ),
    )
