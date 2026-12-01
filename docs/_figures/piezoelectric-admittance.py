"""The admittance of the transducer over the band and the acoustic wave it launches."""

SECTION = "Fields and strain"

BAND_GHZ = (0.84, 0.88)  # the page's band
POINTS = 33  # a dense sweep of it
X_UM = (0.5, 55.5)  # the section's width, inside its edges
Y_UM = (-12.0, -0.05)  # the crystal and substrate, up to the surface (y = 0)
LABEL = r"$\mathrm{Re}\,u_z\,/\,\max|u_z|$"


def compute(ns):
    r"""$Y'(f)$ on a dense band and the shear displacement at the page's $f$.

    The page's wave is polarised along $z$ (the shear $S_{xz} = \partial_x u_z$), so
    $u_z$ is drawn; $u_y$ is cached with its peak to show it is the smaller one. The
    displacement phase is turned so that the largest $|u_z|$ is real and positive:
    phase 0 is the instant of its peak.
    """
    import numpy as np
    from gfem_recipe_figures import grid

    import gfem

    frequencies = np.linspace(*BAND_GHZ, POINTS) * 1e9
    sweep = gfem.solve(
        ns["model"],
        gfem.Piezoelectric(
            frequencies,
            terminals={"signal": "signal"},
            ground="ground",
            clamped="bottom",
            damping_frame=ns["frame"],
        ),
    )
    f = float(ns["f"])
    x = np.linspace(X_UM[0], X_UM[1], 221)
    y = np.linspace(Y_UM[0], Y_UM[1], 95)
    points, shape = grid(x=x * 1e-6, y=y * 1e-6, z=0.0)
    # At the page's frequency the largest |u_z| is 1.47e-11 m/V against 5.9e-12 for
    # |u_y|, 2.5 times more: the shear component the page names dominates.
    displacement = ns["res"].displacement(f)
    u = {c: np.nan_to_num(np.asarray(displacement[c].at(points[:, :2]))) for c in "yz"}
    peaks = {c: float(np.abs(u[c]).max()) for c in "yz"}
    u_z = u["z"] * np.exp(-1j * np.angle(u["z"][np.argmax(np.abs(u["z"]))]))
    section = ns["section"]
    return {
        "frequency_ghz": frequencies / 1e9,
        "admittance": np.asarray(sweep.admittance_per_length)[:, 0, 0],
        "printed_ghz": np.asarray(ns["res"].frequency) / 1e9,
        "printed_y": np.asarray(ns["y"])[:, 0, 0],
        "f_ghz": np.array(f / 1e9),
        "x_um": x,
        "y_um": y,
        "u_z": (u_z / peaks["z"]).reshape(shape),
        "peak_y": np.array(peaks["y"]),
        "peak_z": np.array(peaks["z"]),
        "arms_um": np.asarray(section.arms)[:, 0] * 1e6,
        "interior_um": np.asarray(section.interior) * 1e6,
    }


def draw(data, save):
    """The admittance against frequency, then the wave."""
    draw_admittance(data, save)
    draw_wave(data, save)


def draw_admittance(data, save):
    r"""$\mathrm{Re}\,Y'$ and $\mathrm{Im}\,Y'$ per metre of aperture, three points."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.8)
    ax = fig.subplots()
    f, y = data["frequency_ghz"], data["admittance"]
    (conductance,) = ax.plot(f, y.real, label=r"$\mathrm{Re}\,Y'$")
    (susceptance,) = ax.plot(f, y.imag, label=r"$\mathrm{Im}\,Y'$")
    for part, line in (
        (data["printed_y"].real, conductance),
        (data["printed_y"].imag, susceptance),
    ):
        ax.plot(
            data["printed_ghz"],
            part,
            "o",
            color=line.get_color(),
            markersize=4,
        )
    ax.set_xlabel("frequency (GHz)")
    ax.set_ylabel("admittance $Y'$ (S/m)")
    ax.legend()
    save(
        fig,
        alt=(
            "Admittance per metre of aperture of the transducer from 0.84 to "
            "0.88 GHz, real part and imaginary part, with the page's three "
            "frequencies marked"
        ),
    )


def draw_wave(data, save):
    r"""$\mathrm{Re}[u_z e^{i\omega t}]$ in the crystal: the wave leaves the fingers."""
    from gfem_recipe_figures import field_map, harmonic, new_figure

    x, y = data["x_um"], data["y_um"]
    fig = new_figure(2.4)
    ax = fig.subplots()
    image = field_map(
        ax, (x[0], x[-1], y[0], y[-1]), data["u_z"], "signed", label=LABEL
    )
    for edge in data["interior_um"]:
        ax.axvline(edge, ls="--", color="#262626", lw=0.7)
    ax.plot(
        data["arms_um"],
        [0.35] * len(data["arms_um"]),
        "v",
        color="#262626",
        markersize=4,
        clip_on=False,
    )
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$y$ (µm)")
    ax.set_aspect("equal")
    save(
        fig,
        "wave",
        dimensionless=(LABEL,),
        frames=harmonic(image, data["u_z"]),
        alt=(
            "Out-of-plane (z) shear displacement of the lithium niobate on silicon "
            "transducer at 0.86 GHz over one period: the wave launched by the two "
            "fingers (marked above the surface) travels sideways and into the depth, "
            "and fades in the damping frames beyond the dashed lines"
        ),
    )
