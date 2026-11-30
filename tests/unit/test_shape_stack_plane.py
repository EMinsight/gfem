"""`boundary_morph` on a layered background: stack-plane nodes slide in their plane.

A particle on a film on a substrate, the particle's x walls moving. The film
and substrate planes cut the mesh, and a morph that lifts one of their nodes
leaves a stack plane cutting tetrahedra, which the solve refuses.
"""

import jax.numpy as jnp
import numpy as np
import pml_cases as pc
import pytest

import gfem
from gfem.shape import boundary_morph

UM = 1e-6
ALL = ("-x", "+x", "-y", "+y", "-z", "+z")
SUB, FILM, AIR = gfem.Material(eps_r=2.25), gfem.Material(eps_r=4.0), gfem.Material()
PLANES = (0.25 * UM, 0.5 * UM)
STACK = gfem.Background([SUB, FILM, AIR], interfaces=PLANES)


def _layer(z):
    return "sub" if z < 0.25 else "film" if z < 0.5 else "air"


def _volume(c):
    if 0.25 < c[0] < 0.75 and 0.25 < c[1] < 0.75 and 0.5 < c[2] < 0.75:
        return "particle"
    return _layer(c[2]) if ((c > 0) & (c < 1)).all() else f"pml_{_layer(c[2])}"


def _surface(c):
    on_particle = 0.25 < c[1] < 0.75 and 0.5 < c[2] < 0.75
    if on_particle and (abs(c[0] - 0.25) < 1e-9 or abs(c[0] - 0.75) < 1e-9):
        return "walls"
    if abs(c[2] - 0.5) < 1e-9 and 0.25 < c[0] < 0.75 and 0.25 < c[1] < 0.75:
        return "foot"
    return ""


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = pc.box(
        tmp_path_factory.mktemp("stack") / "film.msh",
        ALL,
        thickness=0.25,
        cells=8,
        volume=_volume,
        surface=_surface,
    )
    mats = {
        "sub": SUB,
        "film": FILM,
        "air": AIR,
        "pml_sub": SUB,
        "pml_film": FILM,
        "pml_air": AIR,
        "particle": gfem.Material(eps_r=6.0),
    }
    return gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials=mats,
        pml=gfem.PML(["pml_sub", "pml_film", "pml_air"]),
        background=STACK,
    )


def test_stack_plane_nodes_stay_in_their_plane(model):
    morph = boundary_morph(model, "walls", grows="particle")
    x0 = np.asarray(model.mesh.imported_nodes)
    moved = np.asarray(morph(0.02 * UM * jnp.ones(morph.n_params)).nodes)
    # the straddle tolerance of the solve: 1e-9 of the mesh's z extent
    tol = 1e-9 * np.ptp(x0[:, 2])
    for plane in PLANES:
        on = np.abs(x0[:, 2] - plane) <= tol
        assert on.sum() > 100
        assert np.abs(moved[on, 2] - plane).max() <= tol
    # the walls still move by the step, and plane nodes slide in x or y
    assert np.abs(moved - x0).max() > 0.01 * UM
    # the moved mesh is accepted by the layered solve
    gfem.solve(
        model.replace(mesh=morph(0.02 * UM * jnp.ones(morph.n_params))),
        gfem.Driven(
            pc.F0,
            sources=gfem.PlaneWave("w", theta=np.pi - 0.5, phi=0.0, polarization="TE"),
        ),
        options=gfem.SolverOptions(order=1, linear_solver="direct"),
    )


def test_a_moving_wall_node_on_a_plane_moves_along_its_wall_normal(model):
    morph = boundary_morph(model, "walls", grows="particle")
    x0 = np.asarray(model.mesh.imported_nodes)
    t = 0.02 * UM
    moved = np.asarray(morph(t * jnp.ones(morph.n_params)).nodes)
    tol = 1e-9 * np.ptp(x0[:, 2])
    # the moving nodes are the selected nodes of the walls, in node order
    index = np.array(
        [np.flatnonzero(np.abs(x0 - p).max(axis=1) < 1e-12)[0] for p in morph.points]
    )
    foot = np.abs(x0[index, 2] - PLANES[1]) < tol
    assert foot.any()
    # the wall's normal is in the plane: the node moves by t along it, in plane
    d = (moved - x0)[index[foot]]
    assert np.allclose(d[:, 2], 0.0, atol=1e-9 * np.ptp(x0[:, 2]))
    assert np.allclose(np.abs(d[:, 0]), t, rtol=1e-9)


def test_a_moving_surface_in_a_stack_plane_raises(model):
    with pytest.raises(ValueError, match="background stack plane"):
        boundary_morph(model, "foot", grows="particle")


def test_a_homogeneous_background_keeps_its_nodes_free(model):
    flat = model.replace(background=AIR)
    morph = boundary_morph(flat, "walls", grows="particle")
    x0 = np.asarray(model.mesh.imported_nodes)
    moved = np.asarray(morph(0.02 * UM * jnp.ones(morph.n_params)).nodes)
    on = np.abs(x0[:, 2] - PLANES[0]) < 1e-9 * np.ptp(x0[:, 2])
    assert np.abs(moved[on, 2] - PLANES[0]).max() > 1e-10
