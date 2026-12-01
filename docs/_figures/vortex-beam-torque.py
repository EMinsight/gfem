"""The torque on the absorbing sphere against the angular momentum of the beam."""

SECTION = "Compare the torque with the absorbed power"

CHARGES = (-2, -1, 0, 1, 2)  # the beams' topological charges; both spins each


def compute(ns):
    r"""$\tau_z\omega / P_\mathrm{abs}$ for ten beams: five charges, two spins.

    One factorization of the page's model holds the ten sources. The torque is
    about the sphere's centroid, as on the page.
    """
    import numpy as np

    import gfem

    model, f = ns["model"], ns["f"]
    spins = {"RCP": 1, "LCP": -1}
    beams = [
        gfem.LaguerreGaussianBeam(
            f"b{charge}{pol}", waist=0.6e-6, theta=0.0, charge=charge, polarization=pol
        )
        for charge in CHARGES
        for pol in spins
    ]
    result = gfem.solve(
        model,
        gfem.Driven(f, sources=beams, keep_fields=True),
        options=gfem.SolverOptions(order=3, linear_solver="direct"),
    )
    omega = 2 * np.pi * f
    m, ratio = [], []
    for charge in CHARGES:
        for pol, spin in spins.items():
            field = result.e_field(f, f"b{charge}{pol}")
            absorbed = float(gfem.dissipated_power(field, model=model)["sphere"])
            torque = float(gfem.optical_force(field, "sphere", model=model).torque[2])
            m.append(charge + spin)
            ratio.append(torque * omega / absorbed)
    return {"m": np.array(m, float), "ratio": np.array(ratio)}


def draw(data, save):
    r"""$\tau_z\omega/P_\mathrm{abs}$ against $m = \ell + \sigma$, and the line $m$."""
    import numpy as np
    from gfem_recipe_figures import new_figure

    fig = new_figure(2.9)
    ax = fig.subplots()
    ax.plot([-3.5, 3.5], [-3.5, 3.5], "--", color="#262626", lw=0.9, label="$m$")
    ax.plot(data["m"], data["ratio"], "o", markersize=5, label="gfem")
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3.5, 3.5)
    ax.set_xticks(np.arange(-3, 4))
    ax.set_xlabel("angular momentum $m = \\ell + \\sigma$ (dimensionless)")
    ax.set_ylabel(r"$\tau_z\,\omega / P_\mathrm{abs}$ (dimensionless)")
    ax.legend(loc="upper left")
    save(
        fig,
        dimensionless=(
            "angular momentum $m = \\ell + \\sigma$ (dimensionless)",
            r"$\tau_z\,\omega / P_\mathrm{abs}$ (dimensionless)",
        ),
        alt=(
            "Torque on an absorbing sphere times the frequency over the absorbed "
            "power, for Laguerre-Gaussian beams of charge minus 2 to 2 in both "
            "circular polarizations, against the angular momentum m per photon: "
            "the points sit on the line of slope 1"
        ),
    )
