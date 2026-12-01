"""The dispersive shift of the page's qubit against its frequency, as L_J is swept."""

SECTION = "What you get"
STAND_IN = (
    "the transmon tutorial's two-pad qubit in an 8 x 34 x 28 mm box cavity; "
    "L_J swept for the curve"
)
INDUCTANCES_NH = (6.0, 7.0, 7.5, 8.0, 9.0, 10.0, 11.0, 12.0)  # includes the page's 7.5


def build_stand_in(workdir):
    """Write the page's ``transmon.msh``: the tutorial's, pad faces joined."""
    from recipe_stand_ins import transmon_pads

    transmon_pads(workdir)


def compute(ns):
    r"""$\chi/2\pi$ and the dressed qubit frequency at each $L_J$, two methods.

    Each value re-solves the page's ``model`` with the junction's inductance set to
    $L_J$ (the page's ``problem``, target 5.5 GHz). The qubit is the mode with the
    larger junction participation: above about 6.15 GHz the readout is nearer the
    target and comes first, so the index is not the label. ``dressed_modes`` gets
    the qubit first, then the readout.
    """
    import numpy as np
    from scipy.constants import pi

    import gfem

    model, problem = ns["model"], ns["problem"]
    qubit, shift, first = [], [], []
    for l_nh in INDUCTANCES_NH:
        inductance = l_nh * 1e-9
        port = gfem.LumpedPort("jj", "junction", "+x", inductance=inductance)
        modes = gfem.solve(model.replace(ports=[port]), problem)
        p = np.abs(np.asarray(modes.participation["jj"]))
        order = [int(np.argmax(p)), int(np.argmin(p))]  # qubit, readout
        omega = np.asarray(modes.omega)[order]
        part = np.asarray(modes.participation["jj"])[order]
        exact = gfem.quantum.dressed_modes(omega, part, inductance=inductance)
        approx = gfem.quantum.dressed_modes(
            omega, part, inductance=inductance, method="first_order"
        )
        qubit.append(float(np.real(exact.omega[0])) / (2 * pi) / 1e9)
        shift.append(float(exact.dispersive_shift[0, 1]) / (2 * pi) / 1e6)
        first.append(float(approx.dispersive_shift[0, 1]) / (2 * pi) / 1e6)
    return {
        "inductance_nh": np.array(INDUCTANCES_NH),
        "qubit_ghz": np.array(qubit),
        "chi_mhz": np.array(shift),
        "chi_first_order_mhz": np.array(first),
        "page_chi_mhz": np.array(float(ns["chi"]) / (2 * pi) / 1e6),
    }


def draw(data, save):
    r"""$\chi/2\pi$ (MHz) against the dressed qubit frequency (GHz)."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.9)
    ax = fig.subplots()
    x = data["qubit_ghz"]
    ax.plot(x, data["chi_mhz"], "o-", markersize=4, label="diagonalized")
    ax.plot(x, data["chi_first_order_mhz"], "s--", markersize=3.5, label="first order")
    page = list(data["inductance_nh"]).index(7.5)  # the page's L_J, in ink
    ax.plot(
        [x[page]],
        [float(data["page_chi_mhz"])],
        "o",
        color="#262626",
        markersize=7,
        markerfacecolor="none",
        label="page, 7.5 nH",
    )
    ax.set_xlabel("dressed qubit frequency (GHz)")
    ax.set_ylabel(r"$\chi/2\pi$ (MHz)")
    ax.legend(loc="best")
    save(
        fig,
        alt=(
            "Dispersive shift chi over 2 pi in megahertz against the dressed "
            "qubit frequency in gigahertz, for junction inductances from 6 to "
            "12 nanohenry: the diagonalized curve and the first-order curve, "
            "which lies away from it"
        ),
    )
