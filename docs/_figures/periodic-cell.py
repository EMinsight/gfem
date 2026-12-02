"""The two lowest bands of the layered cell against the transfer-matrix roots."""

SECTION = "Band diagram of a layered cell"
STAND_IN = (
    "a 10 mm period of ε = 2 (4 mm) and ε = 9 (6 mm) layers "
    "between PEC plates 1 mm apart"
)


def build_stand_in(workdir):
    """Write the page's ``bragg_cell.msh``: the cell the page describes, 60 tets."""
    from recipe_stand_ins import bragg_cell

    bragg_cell(workdir)


def compute(ns):
    r"""The page's bands on $\Gamma$ to X, and the exact bands on a finer path.

    The reference is the root of the layers' transfer-matrix dispersion relation
    (the Rytov relation), found at each $k$ from the page's band by interpolation
    and then continued along the fine path; the static band sits at 0 Hz at
    $\Gamma$.
    """
    import warnings

    import numpy as np
    import periodic_cases as pc
    from scipy.constants import pi

    bands = np.asarray(ns["bands"].frequency).real
    period = 10e-3  # m: the page's cell
    ka = np.linspace(0.0, 1.0, len(bands))  # k a / pi along Gamma to X
    fine = np.linspace(0.0, 1.0, 81)
    exact = np.zeros((len(fine), bands.shape[1]))
    # fsolve's xtol (1e-14 of a root near 1e10 Hz) is below one ulp, so it warns
    # that it cannot improve a root already at round-off; the roots agree with
    # the page's bands to 1e-6 GHz (the interpolation of the fine path).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for band in range(bands.shape[1]):
            guess = np.interp(fine, ka, bands[:, band])
            for i in range(len(fine)):
                if band == 0 and i == 0:
                    continue  # the static band: 0 Hz at Gamma
                exact[i, band] = pc.tmm_frequency(
                    fine[i] * pi / period, complex(guess[i])
                ).real
    return {"ka_over_pi": ka, "frequency": bands, "fine_ka": fine, "exact": exact}


def draw(data, save):
    r"""Band frequency (GHz) against $ka/\pi$: the page's solve as markers."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(3.0)
    ax = fig.subplots()
    ink = "#262626"
    for band in range(data["frequency"].shape[1]):
        (line,) = ax.plot(
            data["fine_ka"], data["exact"][:, band] / 1e9, "--", color=ink, lw=1.0
        )
        (points,) = ax.plot(
            data["ka_over_pi"],
            data["frequency"][:, band] / 1e9,
            "o",
            markersize=4,
        )
        if band == 0:  # the legend's markers are the first band's, in its colour
            line.set_label("transfer matrix")
            points.set_label("gfem")
    ax.set_xlabel(r"$ka/\pi$")
    ax.set_ylabel("frequency (GHz)")
    ax.legend(loc="lower right")
    save(
        fig,
        dimensionless=(r"$ka/\pi$",),
        alt=(
            "The two lowest bands of a layered line cell against ka over pi from 0 "
            "to 1: the first rises from 0 to 5.2 GHz, the second falls from 11.2 to "
            "7.2 GHz, leaving a gap, and the computed points lie on the "
            "transfer-matrix curves"
        ),
    )
