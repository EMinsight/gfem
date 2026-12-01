"""The Purcell factor and the share of the power guided to the port, along the line."""

SECTION = "Many positions: port waves by reciprocity"


def compute(ns):
    """Solve the page's ten positions with their own fields, and read both ways.

    One solve holds the ten dipoles as columns: each gives its emitted power, its
    Purcell factor and the power it sends into the port. The page's reciprocity
    read ``|b|^2`` gives the same guided power from one solve of the port alone.
    """
    import numpy as np

    import gfem

    model, f0, r0 = ns["model"], ns["f0"], ns["r0"]
    z = ns["z"]
    dipoles = [
        gfem.ElectricDipole(f"z{i}", position=(r0[0], r0[1], zi), moment=(0, 1e-30, 0))
        for i, zi in enumerate(z)
    ]
    result = gfem.solve(
        model,
        gfem.Driven(f0, excite=(), sources=dipoles, keep_fields=True),
        options=gfem.SolverOptions(order=3),
    )
    power = np.array([float(result.emitted_power[d.name][0]) for d in dipoles])
    guided = np.array([abs(result.port_wave("p1", d.name)[0]) ** 2 for d in dipoles])
    return {
        "z_um": z * 1e6,
        "purcell": np.array(
            [
                float(gfem.purcell_factor(result, d.name, model=model)[0])
                for d in dipoles
            ]
        ),
        "beta_solved": guided / power,
        "beta_reciprocity": np.abs(np.asarray(ns["b"])) ** 2 / power,
    }


def draw(data, save):
    r"""$F$ and the guided share $\beta$ against the dipole's position."""
    from gfem_recipe_figures import new_figure

    fig = new_figure(3.4)
    top, bottom = fig.subplots(2, 1, sharex=True)
    top.plot(data["z_um"], data["purcell"], "o-", markersize=4)
    top.set_ylabel("$F$ (dimensionless)")
    top.set_ylim(0.0, 1.25 * float(data["purcell"].max()))
    bottom.plot(
        data["z_um"], data["beta_solved"], "o-", markersize=4, label="dipole solved"
    )
    bottom.plot(
        data["z_um"],
        data["beta_reciprocity"],
        "x",
        markersize=6,
        color="#262626",
        label="reciprocity",
    )
    bottom.set_ylabel(r"$\beta$ (dimensionless)")
    bottom.set_ylim(0.0, 1.0)
    bottom.set_xlabel("dipole position $z$ (µm)")
    bottom.legend(loc="lower right")
    save(
        fig,
        dimensionless=(
            "$F$ (dimensionless)",
            r"$\beta$ (dimensionless)",
        ),
        alt=(
            "Purcell factor and port beta factor of an electric dipole at ten "
            "positions from 0.3 to 1.2 um along a TEM line, from solving each "
            "dipole and, for beta, from reciprocity: both are constant, 5.97 and "
            "0.5, since the line carries one mode"
        ),
    )
