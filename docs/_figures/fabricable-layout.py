"""The design's filtered density, and the pattern the polygons print from it."""

SECTION = "The pattern"


def compute(ns):
    """The density before the threshold and the area fraction of the pattern.

    Both are fractions of a pixel that is solid, on the design grid, rows along $y$.
    """
    import numpy as np

    grid, pattern = ns["grid"], ns["pattern"]
    return {
        "filtered": np.asarray(ns["blur"](ns["rho"])),
        "pattern": np.asarray(grid.area_fraction(pattern)),
        "x_um": np.asarray(grid.x) * 1e6,
        "y_um": np.asarray(grid.y) * 1e6,
        "pitch_um": np.array(float(grid.pitch) * 1e6),
    }


def draw(data, save):
    """Two panels in one image, so that one colour bar and one scale serve both."""
    import numpy as np
    from gfem_recipe_figures import field_map, new_figure

    before, after = data["filtered"], data["pattern"]
    pitch = float(data["pitch_um"])
    x, y = data["x_um"], data["y_um"]
    gap = 6  # pixels between the panels
    side = after.shape[1]
    joined = np.full((after.shape[0], 2 * side + gap), np.nan)
    joined[:, :side], joined[:, side + gap :] = before, after
    left = x[0] - 0.5 * pitch  # the left edge of the first pixel, µm
    shift = (side + gap) * pitch  # from the first panel's x to the second's
    fig = new_figure(2.6)
    ax = fig.subplots()
    field_map(
        ax,
        (left, left + joined.shape[1] * pitch, y[0] - 0.5 * pitch, y[-1] + 0.5 * pitch),
        joined,
        "magnitude",
        label="density (dimensionless)",
    )
    ticks = np.array([-1.0, 0.0, 1.0])
    ax.set_xticks(np.r_[ticks, ticks + shift], [f"{t:g}" for t in (*ticks, *ticks)])
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$y$ (µm)")
    for offset, name in ((0.0, "filtered density"), (shift, "pattern")):
        ax.text(
            offset + 0.5 * (x[0] + x[-1]),
            y[-1] + 0.5 * pitch,
            name,
            ha="center",
            va="bottom",
            fontsize=8,
        )
    save(
        fig,
        dimensionless=("density (dimensionless)",),
        alt=(
            "Two maps of a 3 um square design area, in the fraction of each pixel that "
            "is solid from 0 to 1: left, the filtered density, a soft quarter ring "
            "from the left edge to the bottom edge; right, the pattern contoured "
            "from it at a threshold of 0.5, the same ring with sharp edges"
        ),
    )
