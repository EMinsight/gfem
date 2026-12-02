"""The mode weights an optical shift reads on a wave port's section.

A silicon core in oxide on a small cross-section slab. The scalar weight
per section triangle is the thermo-optic one,
:math:`w_t = \\tfrac{c\\varepsilon_0}{4} 2 n_{0,t} \\int_t |E_0|^2 \\, dA`;
the tensor weight
:math:`W_t = \\tfrac{c\\varepsilon_0}{4} \\mathrm{Re} \\int_t E_0 E_0^H \\, dA`
is real symmetric in the global frame with trace
:math:`w_t / (2 n_{0,t})` (both read from one mode: two solves agree only to
the eigensolver's threaded scatter), and a lossless mode's transverse and
normal components are in quadrature, so its transverse-normal entries vanish.

The weights are formed in JAX from the mode's quadrature columns. The
independent reference here integrates the same DOF vector with NGSolve on the
section's own mesh (tests/section_weights_reference.py).
"""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pml_cases
import pytest
import scipy.constants
import thermal_cases as tc
from section_weights_reference import section_tensor_weights, section_weights

import gfem
from gfem._mode_overlap import _vector
from gfem._optical_shift import _mode_weights, _section, _wave_port

FREQUENCY = scipy.constants.c / 1.55e-6
N_SI, N_OX = 3.4777, 1.444
RECTS = [
    (-1.75, -1.0, 1.75, 1.0, "clad", None),
    (-0.25, 0.0, 0.25, 0.22, "core", 0.05),
]


def reference(result, faces):
    """The reference weights of ``result``'s DOF vector, in the order of ``faces``."""
    space = result.e_field._space
    vector = np.asarray(_vector(result.e_field)[0])
    own = np.asarray(space.section.faces)
    order = np.argsort(own)
    where = order[np.searchsorted(own, faces, sorter=order)]
    assert np.array_equal(own[where], faces)
    return (
        section_weights(space, vector)[where],
        section_tensor_weights(space, vector)[where],
    )


@pytest.fixture(scope="module")
def section(tmp_path_factory):
    path = tmp_path_factory.mktemp("optical_shift") / "section.msh"
    mesh = tc.section(path, RECTS, 0.3, [])
    model = gfem.Model(
        mesh,
        materials={
            "clad": gfem.Material(eps_r=N_OX**2),
            "core": gfem.Material(eps_r=N_SI**2),
        },
        ports=[gfem.WavePort("p", "front")],
    )
    faces, tets = _section(model, _wave_port(model, "p"))
    result = gfem.solve(model, gfem.PortMode("p", FREQUENCY))
    _, _, tensor, _ = _mode_weights(model, "p", FREQUENCY, result, faces, tensor=True)
    corners = np.asarray(mesh.nodes)[np.asarray(mesh.triangles)[faces[0]]]
    normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
    return (
        (model, faces, tets, np.asarray(tensor), normal / np.linalg.norm(normal)),
        result,
    )


@pytest.fixture
def parts(section):
    return section[0]


def test_the_tensor_weight_is_real_symmetric_per_triangle(parts):
    _, faces, _, tensor, _ = parts
    assert tensor.shape == (len(faces), 3, 3)
    assert tensor.dtype == np.float64
    # symmetrized from one array: the two halves are the same numbers
    np.testing.assert_array_equal(tensor, np.swapaxes(tensor, 1, 2))


def test_the_weights_are_the_reference_ones_on_the_same_mode(section):
    (model, faces, tets, tensor, _), result = section
    scalar_ref, tensor_ref = reference(result, faces)
    # the same DOF vector through two integrators (a degree-4p rule in JAX, a
    # degree-2p one in NGSolve), exact for the degree-2p integrand on straight
    # triangles: they differ by the round-off of 10-50-point sums, ~50 eps =
    # 1e-14 of the largest entry (measured 1e-14); gate 1e-12, 100x
    atol = 1e-12 * np.abs(tensor_ref).max()
    np.testing.assert_allclose(tensor, tensor_ref, rtol=0, atol=atol)
    _, _, energy, _ = _mode_weights(model, "p", FREQUENCY, result, faces)
    core = np.isin(tets, model.mesh.elements("core"))
    n0 = np.where(core, N_SI, N_OX)
    atol = 1e-12 * np.abs(scalar_ref).max()
    np.testing.assert_allclose(
        2 * n0 * np.asarray(energy), scalar_ref, rtol=0, atol=atol
    )


def test_the_trace_of_the_tensor_weight_is_the_energy_weight(section):
    (model, faces, _, tensor, _), result = section
    _, _, energy, _ = _mode_weights(model, "p", FREQUENCY, result, faces)
    # the same array summed in two orders: round-off of three terms
    np.testing.assert_allclose(
        np.trace(tensor, axis1=1, axis2=2), np.asarray(energy), rtol=1e-14, atol=0
    )


def test_a_solved_mode_and_a_mode_number_give_the_same_weights(section):
    (model, faces, _, tensor, _), result = section
    found, n_eff, again, k0 = _mode_weights(
        model, "p", FREQUENCY, None, faces, tensor=True
    )
    assert found == result.mode
    # two solves: the eigensolver's tolerance 1e-10 over a mode gap of order
    # one, and the threaded factorization's 1e-12 scatter; gate 1e-9
    atol = 1e-9 * np.abs(tensor).max()
    np.testing.assert_allclose(np.asarray(again), tensor, rtol=0, atol=atol)
    np.testing.assert_allclose(
        float(n_eff), float(np.real(result.n_eff[0])), rtol=1e-9, atol=0
    )
    assert k0 == pytest.approx(2 * np.pi * FREQUENCY / scipy.constants.c)


@pytest.fixture(scope="module")
def strip(tmp_path_factory):
    # the coarse strip of the Kerr tests: the layer holds under 0.1 of the mode's
    # energy and the solve takes seconds
    path = pml_cases.strip_guide(
        tmp_path_factory.mktemp("strip") / "strip.msh",
        0.8,
        quarter=False,
        length=0.15,
        core_h=0.2,
        clad_h=0.3,
        thickness=0.5,
    )
    model = pml_cases.strip_model(path)
    result = gfem.solve(model, gfem.PortMode("p1", pml_cases.STRIP_F))
    return model, result


def test_section_triangles_on_a_layer_weigh_exactly_zero(strip):
    model, result = strip
    faces, tets = _section(model, _wave_port(model, "p1"))
    on_layer = np.isin(tets, model.mesh.elements("pml"))
    assert on_layer.any()
    assert not on_layer.all()
    _, _, tensor, _ = _mode_weights(
        model, "p1", pml_cases.STRIP_F, result, faces, tensor=True
    )
    _, _, energy, _ = _mode_weights(model, "p1", pml_cases.STRIP_F, result, faces)
    assert np.all(np.asarray(tensor)[on_layer] == 0)
    assert np.all(np.asarray(energy)[on_layer] == 0)
    # the others are the reference weights of the same vector
    _, tensor_ref = reference(result, faces)
    atol = 1e-12 * np.abs(tensor_ref[~on_layer]).max()
    np.testing.assert_allclose(
        np.asarray(tensor)[~on_layer], tensor_ref[~on_layer], rtol=0, atol=atol
    )


def test_a_lossy_section_with_a_layer_weighs_zero_on_it_and_matches_two_solves(strip):
    # The strip's cladding gets a loss tangent (the layer keeps its lossless
    # background Material: a layer takes no MaterialField). The unconjugated
    # weights are 0 on the layer's triangles, and the shift of a uniform change
    # d of the core's permittivity, sum_core tr W_t, is the central difference
    # d n_eff / d eps_core of two full mode solves at eps_core +- h.
    # Truncation h^2 |n'''| / 6, round-off 1.5 delta |n| / h, delta ~ 1e-12
    # (separate solves), 1.5e-12 * 1.64 / 3e-3 = 8e-10. Measured error of the
    # real part (0.1852) and of the imaginary part (0.00677) at h = 3e-2, 1e-2,
    # 3e-3: 7.4e-6, 8.2e-7, 7.4e-8 and 1.4e-6, 1.6e-7, 1.4e-8: the h^2 law
    # (ratio 11.1 per step of 3.33), truncation. The gates are the truncation
    # measured at 3e-3 plus the round-off, 7.4e-8 + 8e-10 = 8.2e-8 rounded up to
    # 9e-8, and 1.4e-8 + 8e-10 = 1.5e-8 rounded up to 1.6e-8.
    model, _ = strip
    loss = 0.05

    def lossy(d=0.0):
        materials = dict(model.materials)
        materials["clad"] = gfem.MaterialField(
            eps_r=jnp.asarray(pml_cases.STRIP_CLADDING**2), tan_delta=loss
        )
        materials["core"] = gfem.Material(eps_r=pml_cases.STRIP_CORE**2 + d)
        return model.replace(materials=materials)

    k0 = 2 * np.pi * pml_cases.STRIP_F / scipy.constants.c

    def n_eff(d):
        result = gfem.solve(lossy(d), gfem.PortMode("p1", pml_cases.STRIP_F))
        return complex(np.asarray(result.gamma)[0] / (1j * k0))

    base = lossy()
    result = gfem.solve(base, gfem.PortMode("p1", pml_cases.STRIP_F))
    faces, tets = _section(base, _wave_port(base, "p1"))
    on_layer = np.isin(tets, base.mesh.elements("pml"))
    assert on_layer.any()
    _, _, weights, _ = _mode_weights(
        base, "p1", pml_cases.STRIP_F, result, faces, tensor=True, lossy=True
    )
    weights = np.asarray(weights)
    assert np.iscomplexobj(weights)
    assert np.all(weights[on_layer] == 0)
    assert np.abs(weights[~on_layer]).max() > 1e-3
    core = np.isin(tets, base.mesh.elements("core"))
    predicted = np.trace(weights[core], axis1=1, axis2=2).sum()
    assert abs(predicted.imag) > 1e-3 * abs(predicted.real)
    errors = []
    for h in (1e-2, 3e-3):
        difference = (n_eff(h) - n_eff(-h)) / (2 * h)
        errors.append(abs(difference - predicted))
    np.testing.assert_allclose(difference.real, predicted.real, rtol=0, atol=9e-8)
    np.testing.assert_allclose(difference.imag, predicted.imag, rtol=0, atol=1.6e-8)
    # the h^2 law: the error shrinks by (1e-2 / 3e-3)^2 = 11.1 (truncation)
    assert 9 < errors[0] / errors[1] < 13


def test_the_optomechanical_convention_weighs_the_layer_triangles(strip):
    # pml=True keeps the triangles on the layer: every triangle weighs the
    # reference weights of the same DOF vector, to the round-off of one
    # quadrature sum against the reference's (1e-12 of the largest weight)
    model, result = strip
    faces, tets = _section(model, _wave_port(model, "p1"))
    on_layer = np.isin(tets, model.mesh.elements("pml"))
    assert on_layer.any()
    _, _, tensor, _ = _mode_weights(
        model, "p1", pml_cases.STRIP_F, result, faces, tensor=True, pml=True
    )
    _, _, energy, _ = _mode_weights(
        model, "p1", pml_cases.STRIP_F, result, faces, pml=True
    )
    assert np.all(np.abs(np.asarray(tensor)[on_layer]).max(axis=(1, 2)) > 0)
    _, tensor_ref = reference(result, faces)
    atol = 1e-12 * np.abs(tensor_ref).max()
    np.testing.assert_allclose(np.asarray(tensor), tensor_ref, rtol=0, atol=atol)
    np.testing.assert_allclose(
        np.asarray(energy),
        np.trace(tensor_ref, axis1=1, axis2=2),
        rtol=0,
        atol=atol,
    )


def test_the_transverse_normal_entries_vanish(parts):
    _, _, _, tensor, normal = parts
    across = np.eye(3) - np.outer(normal, normal)
    tn = np.einsum("ij,tjk,k->ti", across, tensor, normal)
    tt = np.einsum("ij,tjk,kl->til", across, tensor, across)
    assert np.max(np.abs(tn)) < 1e-12 * np.max(np.abs(tt))


def test_a_mode_result_with_several_frequencies_or_a_bend_is_refused(section):
    from gfem._optical_shift import _request

    _, result = section
    several = dataclasses.replace(
        result, frequency=np.array([FREQUENCY, 1.1 * FREQUENCY])
    )
    with pytest.raises(ValueError, match="2 frequency rows"):
        _request("a shift", None, None, several)
    bent = dataclasses.replace(result, bend=object())
    with pytest.raises(NotImplementedError, match="bent port mode"):
        _request("a shift", None, None, bent)
    taken = _request("a shift", None, None, result)
    assert (taken.port, taken.frequency) == ("p", FREQUENCY)
    # an int or None mode needs both
    with pytest.raises(TypeError, match="port is needed"):
        _request("a shift", None, FREQUENCY, 0)


def test_a_traced_loss_is_refused_unless_the_caller_takes_a_lossy_section(section):
    # plasma dispersion and the optomechanical overlap call the weights without
    # `lossy`: they keep refusing a traced loss of a section region
    import jax
    import jax.numpy as jnp

    model, faces, *_ = section[0]

    def weights(tan):
        clad = gfem.MaterialField(eps_r=jnp.asarray(N_OX**2), tan_delta=tan)
        lossy = model.replace(materials={**model.materials, "clad": clad})
        return jnp.sum(_mode_weights(lossy, "p", FREQUENCY, None, faces)[2])

    with pytest.raises(
        gfem.NonDifferentiableError, match=r"lossless section.*stop_gradient"
    ):
        jax.grad(weights)(0.0)
