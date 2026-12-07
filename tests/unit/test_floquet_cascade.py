r"""`gfem.cascade` through Floquet sections: 3D periodic cells and a uniform spacer.

Two cells of a laterally uniform stack are solved once each, with kept Floquet
orders on the faces they share (`gfem.diffraction.floquet_ports` with
``section=`` and ``facing=``), and joined by ``gfem.cascade`` through a spacer
whose thickness is a plain number: each (order, polarization) crosses it as
:math:`e^{-\gamma d}`. The cells are p = 2 stacks on `periodic_cases.flat_cell_mesh`
(0.1 um element layers, 2 lateral cells on the 0.2 um period) at
:math:`\lambda_0 = 1` um; the references are the whole cell and the analytic
stack `periodic_cases.airy`.
"""

import dataclasses

import cascade_cases as cc
import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest

import gfem
from gfem import diffraction as dif

UM = pc.UM
F0 = pc.C0 / UM
EPS = np.finfo(float).eps
OPTIONS = cc.FLOQUET_OPTIONS
AIR, GLASS, SLAB = gfem.Material(), gfem.Material(eps_r=2.25), gfem.Material(eps_r=4.0)


def _bare(path_factory, name, layers, lateral=2):
    directory = path_factory.mktemp(name)
    return cc.floquet_cell(directory, layers, lateral=lateral)


# --- the builder ------------------------------------------------------------------


@pytest.fixture(scope="module")
def near(tmp_path_factory):
    """Substrate, slab, 0.1 um of air: its top face keeps nine orders."""
    layers = [(GLASS, 0.3), (SLAB, 0.3), (AIR, 0.1)]
    return _bare(tmp_path_factory, "near", layers)


@pytest.fixture(scope="module")
def far(tmp_path_factory):
    """0.3 um of air under a slab: its bottom face keeps the specular order only."""
    return _bare(tmp_path_factory, "far", [(AIR, 0.3), (SLAB, 0.3), (AIR, 0.3)])


def _sections(ports):
    return [(p.name, p.order, p.polarization) for p in ports]


def test_two_ends_built_facing_each_other_rank_the_same_union(near, far):
    a = dif.floquet_ports(
        near,
        "z_max",
        F0,
        options=OPTIONS,
        allow_evanescent=True,
        section="gap",
        facing=(far, "z_min"),
    )
    b = dif.floquet_ports(
        far,
        "z_min",
        F0,
        options=OPTIONS,
        allow_evanescent=True,
        section="gap",
        facing=(near, "z_max"),
    )
    own = dif.floquet_ports(near, "z_max", F0, options=OPTIONS, allow_evanescent=True)
    alone = dif.floquet_ports(far, "z_min", F0, options=OPTIONS, allow_evanescent=True)
    # the union of the two faces' modelled sets: the far face's is inside the near one
    assert len(alone) == 2
    assert len(own) == 18
    assert [(p.order, p.polarization) for p in a] == [
        (p.order, p.polarization) for p in b
    ]
    assert [(p.order, p.polarization) for p in a] == [
        (p.order, p.polarization) for p in own
    ]
    assert [p.name for p in a] == [f"gap@{k}" for k in range(1, 19)]
    assert [p.name for p in b] == [p.name for p in a]
    assert all(p.allow_evanescent for p in a + b)
    assert {p.surface for p in a} == {"z_max"}
    assert {p.surface for p in b} == {"z_min"}
    # TE before TM, orders as the solver sorts them
    assert [p.polarization for p in a] == ["TE", "TM"] * 9


def test_without_a_facing_face_a_section_ranks_its_own_set(far):
    ports = dif.floquet_ports(
        far, "z_min", F0, options=OPTIONS, allow_evanescent=True, section="gap"
    )
    assert [p.name for p in ports] == ["gap@1", "gap@2"]
    assert [p.order for p in ports] == [(0, 0), (0, 0)]


def test_a_section_without_allow_evanescent_is_refused(far):
    with pytest.raises(ValueError, match=r"section.*allow_evanescent"):
        dif.floquet_ports(far, "z_min", F0, options=OPTIONS, section="gap")
    with pytest.raises(ValueError, match=r"facing.*section"):
        dif.floquet_ports(
            far,
            "z_min",
            F0,
            options=OPTIONS,
            allow_evanescent=True,
            facing=(far, "z_max"),
        )


def test_an_order_of_the_union_past_this_faces_cap_names_the_resolving_edge(
    near, tmp_path_factory
):
    # at tolerance 1e-8 the finer face (3 lateral cells, cap 2) keeps (2, 0) at
    # 0.1 um: exp(-2 alpha d) = 1e-8 at alpha = 9.2e7 > |b| 2 = 6.3e7 /m
    tight = dataclasses.replace(OPTIONS, floquet_order_tolerance=1e-8)
    fine = _bare(
        tmp_path_factory, "fine", [(AIR, 0.1), (SLAB, 0.3), (AIR, 0.3)], lateral=3
    )
    with pytest.raises(ValueError, match=r"past the order cap.*no longer than"):
        dif.floquet_ports(
            near,
            "z_max",
            F0,
            options=tight,
            allow_evanescent=True,
            section="gap",
            facing=(fine, "z_min"),
        )


# --- the private plane of an order ----------------------------------------------------


@pytest.fixture(scope="module")
def uniform(tmp_path_factory):
    """One 0.3 um air cell: a plain port below, kept ports above, solved once."""
    bare = _bare(tmp_path_factory, "uniform", [(AIR, 0.3)])
    model = cc.floquet_ported(bare, F0, None, exposed="z_min", joined="z_max")
    return model, cc.floquet_solve(model, F0, None)


def test_an_order_carries_its_lattice_and_inward_normal(uniform):
    _model, uniform = uniform
    order = uniform.diffraction_orders["gap@1"]
    a1, a2, normal = order._plane
    # the 0.2 um lattice, and the face z_max looks down into the cell
    np.testing.assert_allclose(a1, (pc.FLAT_A * UM, 0.0, 0.0), rtol=1e-12)
    np.testing.assert_allclose(a2, (0.0, pc.FLAT_A * UM, 0.0), rtol=1e-12)
    np.testing.assert_allclose(normal, (0.0, 0.0, -1.0), atol=1e-12)
    below = uniform.diffraction_orders["z_min (0, 0) TE"]._plane
    np.testing.assert_allclose(below[2], (0.0, 0.0, 1.0), atol=1e-12)


def test_the_plane_survives_jit_vmap_and_replace(uniform):
    _model, uniform = uniform
    order = uniform.diffraction_orders["gap@1"]
    kept = order._plane
    assert kept is not None
    assert dataclasses.replace(order, port="other")._plane == kept
    # the plane is static: it comes back from jit and vmap unchanged
    assert jax.jit(lambda o: o)(order)._plane == kept
    batch = jax.tree.map(lambda x: jnp.stack([x, x]), order)
    assert jax.vmap(lambda o: o)(batch)._plane == kept
    assert jax.jit(lambda r: r.diffraction_orders["gap@1"])(uniform)._plane == kept


def test_a_result_read_back_from_a_bundle_has_no_plane(uniform, tmp_path):
    model, _ = uniform
    path = tmp_path / "out"
    job = gfem.Job(model, gfem.Driven([F0], excite=None), OPTIONS)
    job.run(out=path)
    loaded = gfem.load_result(path)
    assert loaded.diffraction_orders["gap@1"]._plane is None
    assert "_plane" not in (path / "result.json").read_text()
