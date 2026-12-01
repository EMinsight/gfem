"""The loss channels of one mode, as 1/Q on a log axis, with the T1 each one limits."""

SECTION = "A budget of one mode"
STAND_IN = (
    "a 7 mm half-wave microstrip on a lossless silicon-like substrate in a PEC box; "
    "film edges at 100 µm cells"
)
CHANNELS = ("MA", "MS", "SA", "substrate", "total")


def build_stand_in(workdir):
    """Write the microstrip mesh, and the lossless ``model`` the page reads."""
    from recipe_stand_ins import microstrip_box

    import gfem

    mesh = gfem.Mesh.from_gmsh(microstrip_box(workdir), length_unit="um")
    model = gfem.Model(
        mesh,
        materials={"substrate": gfem.Material(eps_r=11.45), "vacuum": gfem.Material()},
        boundaries=[gfem.PEC("metal"), gfem.PEC("box")],
    )
    return {"model": model}


def compute(ns):
    """Each channel's $1/Q$ for mode 0, the total, and the $T_1$ of each (µs)."""
    import numpy as np

    mode = 0
    inverse = np.array(
        [
            float(ns["ma"].inverse_q[mode]),
            float(ns["ms"].inverse_q[mode]),
            float(ns["sa"].inverse_q[mode]),
            float(ns["substrate"][mode]),
            float(ns["inverse_q"][mode]),
        ]
    )
    omega = float(np.real(ns["modes"].omega[mode]))
    return {
        "inverse_q": inverse,
        "t1_us": 1e6 / (omega * inverse),
        "frequency_ghz": np.array(omega / (2 * np.pi) / 1e9),
        "inverse_q_model": np.array(float(1 / ns["modes"].q[mode])),
    }


def draw(data, save):
    r"""Horizontal bars of $1/Q_i$ on a log axis, $T_1$ in µs written at each bar."""
    import math

    from gfem_recipe_figures import new_figure

    fig = new_figure(2.9)
    ax = fig.subplots()
    inverse, t1 = data["inverse_q"], data["t1_us"]
    y = list(range(len(CHANNELS)))[::-1]
    bars = ax.barh(y, inverse, height=0.6)
    bars[-1].set_color("#262626")  # the total, in ink
    ax.set_xscale("log")
    ax.set_axisbelow(True)  # the grid behind the bars
    ax.set_yticks(y, CHANNELS)
    lo = 10 ** (math.floor(math.log10(inverse.min())) - 1)
    ax.set_xlim(lo, inverse.max() * 30)
    for yi, q, t in zip(y, inverse, t1, strict=True):
        ax.text(q * 1.3, yi, f"$T_1$ = {t:,.0f} µs", va="center", fontsize=8)
    ax.set_xlabel(r"$1/Q_i$")
    ax.set_ylabel("loss channel")
    ax.grid(axis="y", visible=False)
    save(
        fig,
        dimensionless=(r"$1/Q_i$", "loss channel"),
        alt=(
            "Bars of the inverse quality factor of one resonator mode on a "
            "logarithmic axis for metal-air, metal-substrate and substrate-air "
            "interfaces, the substrate and their total, each labelled with the "
            "relaxation time it limits"
        ),
    )
