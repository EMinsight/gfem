"""The free-carrier figures of a port mode: regions, refusals and consistency."""

import dataclasses

import designed_section_cases as dc
import jax
import jax.numpy as jnp
import numpy as np
import pml_cases
import pytest
import scipy.constants as sc
from finite_differences import assert_gradient_matches, unit_directions
from scipy.interpolate import RegularGridInterpolator
from slab2d import write_slab

import gfem
from gfem import kerr

ORDER = gfem.SolverOptions(order=2)
TPA = 8e-12
RHO = 1.27


@pytest.fixture(scope="module")
def strip(tmp_path_factory):
    # a coarse strip with a wide cladding and a layer (3 regions: core, clad, pml)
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
    mode = gfem.solve(model, gfem.PortMode("p1", pml_cases.STRIP_F), options=ORDER)
    return model, mode


def _with(model, **changes):
    materials = dict(model.materials)
    for region, update in changes.items():
        materials[region] = dataclasses.replace(materials[region], **update)
    return model.replace(materials=materials)


def _kerr_loss(model, mode, fc):
    hw = sc.hbar * 2 * np.pi * fc.frequency
    return float(fc.generation[0] * hw[0] * fc.area), float(
        np.imag(gfem.kerr_nonlinearity(model, mode).gamma_nl[0])
    )


def test_the_default_regions_are_those_with_an_absorption(strip):
    model, mode = strip
    model = _with(model, core={"two_photon_absorption": TPA})
    fc = gfem.free_carriers(model, mode)
    assert fc.regions == ("core",)
    assert fc.overlap.shape == fc.generation.shape == (1,)
    assert float(fc.overlap[0]) > 0
    assert fc.area > 0
    assert "FreeCarriers" in repr(fc)
    # the layer's triangles are skipped: a property on the layer changes nothing
    on_layer = _with(model, pml={"two_photon_absorption": 1e-11})
    assert gfem.free_carriers(on_layer, mode).regions == ("core",)


def test_the_generation_is_linear_in_the_absorption(strip):
    model, mode = strip
    one = gfem.free_carriers(_with(model, core={"two_photon_absorption": TPA}), mode)
    two = gfem.free_carriers(
        _with(model, core={"two_photon_absorption": 2 * TPA}), mode
    )
    # the same quadrature, a factor 2 on beta: exact up to one rounding
    assert float(two.generation[0]) == pytest.approx(
        2 * float(one.generation[0]), rel=1e-14
    )
    assert float(two.overlap[0]) == float(one.overlap[0])


def test_the_generation_is_the_kerr_loss_of_the_region(strip):
    model, mode = strip
    # R holds every absorbing element: theta hbar omega A_R = Im gamma_NL, the same
    # integrand summed in another order (relative round-off of ~1e3 terms, 1e-12)
    model = _with(model, core={"two_photon_absorption": TPA})
    lhs, rhs = _kerr_loss(model, mode, gfem.free_carriers(model, mode))
    assert lhs == pytest.approx(rhs, rel=1e-12)


def test_the_consistency_holds_with_a_cubic_anisotropy(strip):
    model, mode = strip
    model = _with(
        model,
        core={"two_photon_absorption": TPA, "nonlinear_anisotropy": RHO},
    )
    model = _with(model, core={"nonlinear_index": 6e-18})
    fc = gfem.free_carriers(model, mode)
    lhs, rhs = _kerr_loss(model, mode, fc)
    assert lhs == pytest.approx(rhs, rel=1e-12)
    # rho changes the figure: the isotropic one differs
    iso = _with(model, core={"nonlinear_anisotropy": None})
    assert float(gfem.free_carriers(iso, mode).generation[0]) != pytest.approx(
        float(fc.generation[0]), rel=1e-3
    )


def test_the_consistency_holds_with_a_birefringent_cladding(strip):
    model, mode = strip
    model = _with(
        model,
        core={"two_photon_absorption": TPA, "nonlinear_index": 6e-18},
        clad={"eps_r": (2.1, 2.1, 2.3), "nonlinear_index": 2.6e-20},
    )
    fc = gfem.free_carriers(model, mode)
    lhs, rhs = _kerr_loss(model, mode, fc)
    assert lhs == pytest.approx(rhs, rel=1e-12)
    both = gfem.free_carriers(model, mode, regions=["core", "clad"])
    assert float(both.overlap[0]) > float(fc.overlap[0])


def test_the_consistency_holds_with_a_birefringent_field_cladding(strip):
    model, mode = strip
    model = _with(model, core={"two_photon_absorption": TPA, "nonlinear_index": 6e-18})
    crystal = gfem.Material(
        eps_r=(2.1, 2.1, 2.3),
        axes=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        nonlinear_index=2.6e-20,
    )
    materials = dict(model.materials)
    materials["clad"] = gfem.MaterialField.uniform("clad", crystal)
    model = model.replace(materials=materials)
    fc = gfem.free_carriers(model, mode)
    lhs, rhs = _kerr_loss(model, mode, fc)
    assert lhs == pytest.approx(rhs, rel=1e-12)
    both = gfem.free_carriers(model, mode, regions=["core", "clad"])
    assert float(both.overlap[0]) > float(fc.overlap[0])


def test_the_overlap_of_a_region_without_absorption_needs_one_beside_it(strip):
    model, mode = strip
    model = _with(model, core={"two_photon_absorption": TPA})
    both = gfem.free_carriers(model, mode, regions=("core", "clad"))
    core = gfem.free_carriers(model, mode, regions="core")
    assert both.regions == ("core", "clad")
    assert both.area > core.area
    assert float(both.overlap[0]) > float(core.overlap[0])


def test_the_refusals(strip):
    model, mode = strip
    absorbing = _with(model, core={"two_photon_absorption": TPA})
    with pytest.raises(ValueError, match=r"no region.*two_photon_absorption"):
        gfem.free_carriers(model, mode)
    with pytest.raises(ValueError, match=r"'nope' is not in wave port 'p1'"):
        gfem.free_carriers(absorbing, mode, regions=["core", "nope"])
    with pytest.raises(ValueError, match=r"'pml'.*wholly in a perfectly matched"):
        gfem.free_carriers(
            _with(absorbing, pml={"two_photon_absorption": 1e-11}), mode, regions="pml"
        )
    with pytest.raises(ValueError, match=r"\['clad'\].*no two_photon_absorption"):
        gfem.free_carriers(absorbing, mode, regions="clad")
    with pytest.raises(ValueError, match=r"repeat"):
        gfem.free_carriers(absorbing, mode, regions=["core", "core"])
    with pytest.raises(TypeError, match=r"regions"):
        gfem.free_carriers(absorbing, mode, regions=[1])
    with pytest.raises(TypeError, match=r"PortModeResult"):
        gfem.free_carriers(absorbing, "mode")
    # an absorption of zero is no source either
    zero = _with(model, core={"two_photon_absorption": 0.0})
    with pytest.raises(ValueError, match=r"zero"):
        gfem.free_carriers(zero, mode)


def test_the_figures_differentiate_through_the_absorption(strip):
    model, mode = strip
    core = _with(model, core={"two_photon_absorption": TPA}).materials["core"]
    field = gfem.MaterialField.uniform("core", core)

    def theta(beta):
        traced = dataclasses.replace(field, two_photon_absorption=beta)
        m = model.replace(materials={**model.materials, "core": traced})
        return gfem.free_carriers(m, mode).generation[0]

    # linear in beta: the derivative is the value over beta, to round-off
    g = float(jax.grad(theta)(jax.numpy.asarray(TPA)))
    assert g == pytest.approx(float(theta(jax.numpy.asarray(TPA))) / TPA, rel=1e-12)


def test_a_non_member_blend_with_negative_permittivity_stays_finite(strip):
    # a metal-like law blend beside the carrier region, never a member: its
    # Re eps < 0 must not reach the square root of the overlap, whose gradient
    # would be NaN there (0 * NaN)
    model, mode = strip
    metal = gfem.PermittivityLaw(
        eps_inf=1.0,
        terms=[gfem.Drude(plasma_frequency=1e16, damping=1e13)],
    )
    n_el = len(model.mesh.elements("clad"))
    rho0 = np.full(n_el, 0.5)
    ends = (
        gfem.Material(eps_r=metal, nonlinear_index=1e-18),
        gfem.Material(eps_r=2.0, nonlinear_index=1e-18),
    )
    model = _with(model, core={"two_photon_absorption": TPA})

    def overlap(rho):
        field = gfem.MaterialField.interpolate(rho, *ends)
        fc = gfem.free_carriers(model.with_material("clad", field), mode)
        return fc.overlap[0]

    # the blend's Re eps at the evaluation frequency is negative on the region
    from gfem._materials import _blend_permittivity

    eps = _blend_permittivity(
        gfem.MaterialField.interpolate(rho0, *ends).blend_ends,
        rho0,
        np.asarray(mode.frequency),
    )
    assert float(np.min(np.real(np.asarray(eps)))) < 0
    value, grad = jax.value_and_grad(overlap)(rho0)
    assert np.isfinite(float(value))
    assert np.all(np.isfinite(np.asarray(grad)))


# --- a designed carrier region: the density through the traced mode ----------------

#: The mode's backward error, tight so that the differences see the gradient.
TIGHT = dataclasses.replace(dc.OPTIONS, port_mode_tolerance=1e-12)


def _designed_figures(mesh, rho):
    # both ends absorb: the whole region is a carrier region, whatever the density
    ends = tuple(
        gfem.Material(eps_r=law, nonlinear_index=2.6e-20, two_photon_absorption=TPA)
        for law in (dc.LORENTZ_A, dc.LORENTZ_B)
    )
    field = gfem.MaterialField.interpolate(rho, *ends, scheme="index")
    model = dc.guide_model(field, mesh)
    mode = gfem.solve(model, gfem.PortMode("p1", [10 * dc.GHZ]), options=TIGHT)
    return gfem.free_carriers(model, mode)


def test_a_designed_carrier_region_differentiates_in_the_density():
    mesh = dc.guide_mesh()
    rho = jnp.asarray(dc.random_density(mesh))
    face = dc.face_elements(mesh)
    base = _designed_figures(mesh, rho)
    assert base.regions == ("air",)
    # the carriers spread over the whole region: its area does not depend on
    # the density, void elements included
    other = _designed_figures(mesh, jnp.asarray(dc.uniform(mesh, 0.0)))
    assert other.area == pytest.approx(base.area, rel=1e-12)
    scale = float(base.generation[0])

    def objective(p):
        return _designed_figures(mesh, p).generation[0] / scale

    grad = np.asarray(jax.grad(objective)(rho))
    assert np.abs(grad[face]).max() > 0
    # elements behind the port's face are read by neither the mode nor the overlap
    assert np.abs(grad[~face]).max() == 0
    directions = []
    for full in unit_directions(np.random.default_rng(3), rho.shape, 3):
        on_face = full * face
        directions.append(on_face / np.linalg.norm(on_face))
    # the generation is quadratic in the field over the power: a fourth-order
    # difference at h = 1e-2 over the face's 44 elements has a truncation below
    # 1e-8 J' (J smooth, of order one) and a round-off of the mode's backward
    # error 1e-12 times 1.5 / h, about 2e-10 of J, so about 2e-9 of J'; the
    # field enters twice, so the gate is 1e-7, a decade over that bound.
    assert_gradient_matches(objective, rho, directions, step=1e-2, rel=1e-7, grad=grad)


def test_a_layer_grid_carrier_region_differentiates_in_the_pixels(tmp_path):
    mesh = dc.slab_mesh(tmp_path)
    grid = dc.slab_grid(mesh)
    # both ends absorb: the whole core is a carrier region, whatever the pixels
    ends = (
        gfem.Material(eps_r=2.0, nonlinear_index=2.6e-20, two_photon_absorption=TPA),
        gfem.Material(eps_r=12.0, nonlinear_index=6e-18, two_photon_absorption=TPA),
    )

    def generation(pixels):
        field = dc.grid_field(mesh, *ends, lambda _g: pixels, "index")
        model = dc.slab_model(field, mesh)
        problem = gfem.PortMode("p1", [dc.SLAB_FREQUENCY], polarization="Ez")
        mode = gfem.solve(model, problem, options=TIGHT)
        return gfem.free_carriers(model, mode).generation[0]

    rng = np.random.default_rng(43)
    pixels = jnp.asarray(rng.uniform(0.2, 0.8, grid.shape))
    scale = float(generation(pixels))
    assert scale > 0

    def objective(p):
        return generation(p) / scale

    grad = np.asarray(jax.grad(objective)(pixels))
    assert np.abs(grad).max() > 0
    directions = unit_directions(rng, pixels.shape, 3)
    # the generation is quadratic in the field over the power: a fourth-order
    # difference at h = 2.5e-3 has a truncation far below 1e-8 J' (J smooth, of
    # order one; a unit direction moves each pixel by 1e-1 h at most) and a
    # round-off of the mode's backward error 1e-12 times 1.5 / h, 6e-10 of J;
    # the field enters twice, so the gate 1e-7 is a decade over that bound
    assert_gradient_matches(
        objective, pixels, directions, step=2.5e-3, rel=1e-7, grad=grad
    )


@pytest.fixture(scope="module")
def slab(tmp_path_factory):
    path = write_slab(
        tmp_path_factory.mktemp("slab") / "slab.msh",
        thick=0.22,
        clear=1.0,
        h_core=0.055,
        h_clad=0.2,
    )
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="um"),
        materials={
            "core": gfem.Material(eps_r=3.476**2, nonlinear_index=6e-18),
            "clad": gfem.Material(eps_r=1.444**2, nonlinear_index=2.6e-20),
        },
        ports=[gfem.WavePort("p1", "port1", pec_edges=("outer",))],
    )
    mode = gfem.solve(
        model,
        gfem.PortMode("p1", sc.c / 1.55e-6, polarization="Ez"),
        options=gfem.SolverOptions(order=3),
    )
    return model, mode


def test_a_layer_grid_carrier_region_reads_its_pixels(slab):
    # the mode is the plain slab's, held fixed (solved on `model`, not on the
    # grid), and the overlap reads the same mesh with the core as a pixel design
    model, mode = slab
    grid = gfem.design.LayerGrid(model.mesh, "core", pitch=0.05e-6)
    clad = gfem.Material(
        eps_r=1.444**2, nonlinear_index=2.6e-20, two_photon_absorption=0
    )
    solid = gfem.Material(
        eps_r=3.476**2, nonlinear_index=6e-18, two_photon_absorption=TPA
    )
    pixels = np.random.default_rng(31).uniform(0.2, 0.8, grid.shape)
    field = gfem.MaterialField.interpolate(
        grid.to_elements(jnp.asarray(pixels)), clad, solid, scheme="index"
    )
    on_grid = model.replace(materials={**model.materials, "core": field})
    fc = gfem.free_carriers(on_grid, mode)
    assert fc.regions == ("core",)

    # the overlap again from the field at the rule's points, the density read by
    # scipy's bilinear interpolation (edge pixels beyond the outermost centres)
    space = mode.e_field._space
    cols = kerr._columns(space)
    _, tags = kerr._elements(on_grid, space.section)
    names = model.mesh._region_names()
    in_core = np.array([names[int(t)] == "core" for t in tags])
    xy = cols.line_points.reshape(-1, 2)
    read = RegularGridInterpolator(
        (grid.y, grid.x), pixels, method="linear", bounds_error=False, fill_value=None
    )
    rho = read(
        np.stack(
            [
                np.clip(xy[:, 1], grid.y[0], grid.y[-1]),
                np.clip(xy[:, 0], grid.x[0], grid.x[-1]),
            ],
            axis=1,
        )
    ).reshape(cols.measure.shape)
    e = np.asarray(mode.e_field.at(xy))[0].reshape((*cols.measure.shape, -1))
    index = (1 - rho) * 1.444 + rho * 3.476
    reference = (
        sc.c
        * sc.epsilon_0
        / 2
        * np.sum(
            in_core[:, None] * cols.measure * index * np.sum(np.abs(e) ** 2, axis=-1)
        )
    )
    # two evaluations of one sum of about 40 terms by different bilinear and
    # field code: round-off a few 1e-15 relative, the gate 1e-11 leaves margin
    # for the interpolation of a pixel weight (weights are exact to 1e-16)
    assert float(fc.overlap[0]) == pytest.approx(reference, rel=1e-11, abs=0)

    # the generation is the loss of the region, as for a constant core (same
    # integrand, another summation order: 1e-12)
    hw = sc.hbar * 2 * np.pi * fc.frequency
    lost = float(fc.generation[0] * hw[0] * fc.area)
    assert lost == pytest.approx(
        float(np.imag(gfem.kerr_nonlinearity(on_grid, mode).gamma_nl[0])), rel=1e-12
    )
