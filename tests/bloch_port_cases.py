"""A periodic cell with two wave ports off its Bloch pair, for the gradient checks.

A 10 x 7 x 2 mm cell periodic along x, on an (8, 4, 4) grid of cells, in
three layers: ``face`` (z < 0.5 mm, on wave port ``p1``'s face), ``inner``
(touching no port face) and ``top`` (on ``p2``'s face). Wave port ``p1`` sits
on a patch of ``z_min`` (2.5 < x < 7.5 mm) and ``p2`` on a patch of ``z_max``
(1.25 < x < 6.25 mm); the other walls are PEC. The regions hold lossy
`MaterialField` permittivities in [3.5, 4.5](1 - 0.02i). At 13 GHz both ports
propagate; under the wave vector `K` the cell is not reciprocal
(|S21 - S12| = 0.38), so the adjoint at -k and the split without the
reciprocity shortcut are both exercised.
"""

import jax
import jax.numpy as jnp
import numpy as np
import structured_meshes as sm

import gfem

#: The Bloch wave vector, rad/m: k a = 1.5 rad on the 10 mm period.
K = (150.0, 0.0, 0.0)
#: The centre frequency, Hz.
F0 = 13e9
#: The two frequencies of a fixed-angle sweep, as fractions of `F0`.
SPREAD = (0.96, 1.04)

DRUDE = gfem.PermittivityLaw(
    eps_inf=6.0, terms=[gfem.Drude(plasma_frequency=15e9, damping=2e9)]
)
LORENTZ = gfem.PermittivityLaw(
    eps_inf=2.5,
    terms=[gfem.Lorentz(delta_eps=1.5, resonance_frequency=30e9, damping=2e9)],
)
LAWS = {"drude": DRUDE, "lorentz": LORENTZ}
LAYERS = ("face", "inner", "top")


def slab_mesh(directory):
    """The cell's mesh, written under ``directory``."""
    edges = (np.linspace(0, 10, 9), np.linspace(0, 7, 5), np.linspace(0, 2, 5))

    def volume(c):
        return "face" if c[2] < 0.5 else ("top" if c[2] > 1.5 else "inner")

    def surface(c):
        if abs(c[2]) < 1e-9 and 2.5 < c[0] < 7.5:
            return "p1"
        if abs(c[2] - 2) < 1e-9 and 1.25 < c[0] < 6.25:
            return "p2"
        return ""

    path = directory / "slab.msh"
    sm.write_msh22(path, sm.periodic_cell(edges, volume, surface=surface))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


#: A voltage path across ``p1``'s face, along x at y = 1 mm inside its elements.
P1_PATH = ((3e-3, 1e-3, 0.0), (7e-3, 1e-3, 0.0))


def slab_model(mesh, *, path=None, **materials):
    """The cell's model; the layers named in ``materials`` replace the random ones.

    ``path`` is the voltage path of ``p1`` (its ``z_ref`` is NaN without one).
    """
    rng = np.random.default_rng(7)

    def field(region):
        n = len(mesh.elements(region))
        return gfem.MaterialField(eps_r=rng.uniform(3.5, 4.5, n) * (1 - 0.02j))

    return gfem.Model(
        mesh,
        materials={r: materials.get(r) or field(r) for r in LAYERS},
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.PEC("y_min"),
            gfem.PEC("y_max"),
            gfem.PEC("z_min"),
            gfem.PEC("z_max"),
        ],
        ports=[gfem.WavePort("p1", "p1", voltage_path=path), gfem.WavePort("p2", "p2")],
    )


def problem(name):
    """The solve ``name``: ``bloch`` (one frequency at `K`) or ``angle``.

    ``angle`` is a fixed-angle sweep over `SPREAD` times `F0`, the wave vector
    held at its `F0` value: two single-frequency rules under one parent.
    """
    if name == "bloch":
        return gfem.Driven(frequency=F0, wave_vector=K)
    return gfem.Driven(
        frequency=[f * F0 for f in SPREAD], wave_vector=K, wave_vector_frequency=F0
    )


def single(n):
    """The single-frequency fixed-angle solve of frequency ``n`` of ``angle``."""
    return gfem.Driven(
        frequency=SPREAD[n] * F0, wave_vector=K, wave_vector_frequency=F0
    )


#: S weighted differently in S12 and S21, so a wrong non-reciprocal split shows.
_W = np.array([[1.0, 0.4], [-0.6, 1.5]])


def s_objective(s):
    """A real functional of S whose S12 and S21 weights differ."""
    return (
        jnp.sum(_W * jnp.abs(s) ** 2)
        + jnp.sum(jnp.real((0.3 - 0.7j) * s[:, 1, 0]))
        + jnp.sum(jnp.real((-0.5 + 0.2j) * s[:, 0, 1]))
    )


def scaled_law(law, t):
    """``law`` with every parameter ``p`` replaced by ``p (1 + t)``."""
    leaves, tree = jax.tree.flatten(law)
    return jax.tree.unflatten(tree, [p * (1 + t[i]) for i, p in enumerate(leaves)])


def face_nodes(mesh, *surfaces):
    """The nodes on the triangles of ``surfaces``, sorted."""
    return np.unique(
        np.concatenate(
            [
                mesh.triangles[mesh.triangle_tags == mesh.region(s).tag].ravel()
                for s in surfaces
            ]
        )
    )


def moved(model, nodes, t):
    """``model`` with the in-plane (x, y) coordinates of ``nodes`` shifted by ``t``.

    ``t`` has one row of two entries per node. No node of ``nodes`` sits on
    the periodic pair, so its twin does not move.
    """
    x0 = jnp.asarray(model.mesh.nodes)
    assert not np.any(
        np.isclose(np.asarray(x0)[nodes, 0], 0)
        | np.isclose(np.asarray(x0)[nodes, 0], 0.01)
    )
    dx = jnp.zeros_like(x0).at[np.ix_(nodes, [0, 1])].set(t.reshape(len(nodes), 2))
    return model.replace(mesh=model.mesh.with_nodes(x0 + dx))
