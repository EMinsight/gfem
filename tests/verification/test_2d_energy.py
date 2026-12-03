r"""Electric energy and area means of Ez and Hz fields on a 2D model.

Solve-free fields (a quadratic interpolated exactly in P2 on a two-area
rectangle of 4 um x 3 um, mesh unit um) are integrated against quadratures
written here with numpy; a driven slab checks the loss identity
:math:`2\omega\tan\delta\,W_e = P_\mathrm{abs}` of each polarization against an
independent NGSolve integral of the loss.

Tolerances. The integrands are polynomials of degree at most 4 per variable
on straight triangles, and the library's rule (degree 2p = 4) is exact for
them, as is the Gauss rule written here, so each value agrees to the
round-off of a sum of a few hundred terms of the same sign: about
``1e-14`` relative; ``RTOL = 1e-11`` leaves three orders for the compiled
sum order differing between platforms. The identities on a driven field
hold to the same level: both sides are the same polynomial integral
assembled two ways (``RTOL`` again).
"""

import dataclasses

import jax
import jax.numpy as jnp
import ngsolve as ngs
import numpy as np
import pytest
import structured_meshes as sm
from scipy.constants import c, epsilon_0
from slab2d import write_slab

import gfem
from gfem._engine.fields import fe_space, support_region

UM = 1e-6
OMEGA = 2 * np.pi * 150e12
RTOL = 1e-11
# dissipated_power is Im(e^H M e) of the assembled operator, where the real
# stiffness part (of the size of the stored energy, about 1/tan_delta times the
# absorbed power) cancels: round-off ~ 1e-16 * (stored / absorbed) * (growth of
# the matrix apply over a few hundred terms) ~ 1e-16 * 50 * 10 = 5e-14 at
# tan_delta = 0.02; 1e-9 leaves a platform margin (MKL or not) for the solver
# residual of the field it is applied to
LOSS_RTOL = 1e-9
EPS_LEFT, EPS_RIGHT, TAN_LEFT = 4.0, 9.0, 0.03
COEFF = 1 - 2j


def _area(centroid):
    return "left" if centroid[0] < 2 else "right"


def _outer(centroid):
    eps = 1e-9
    on = (
        centroid[0] < eps
        or centroid[0] > 4 - eps
        or centroid[1] < eps
        or centroid[1] > 3 - eps
    )
    return "outer" if on else ""


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    """A 4 um x 3 um rectangle of two areas: "left" (x < 2 um) and "right"."""
    edges = (np.linspace(0, 4, 5), np.linspace(0, 3, 4), np.linspace(0, 1, 2))
    face = sm.z0_face(sm.structured(edges, _area, _outer))
    path = tmp_path_factory.mktemp("face") / "face.msh"
    return gfem.Mesh.from_gmsh(sm.write_msh22(path, face), length_unit="um")


def _model(mesh):
    return gfem.Model(
        mesh,
        materials={
            "left": gfem.Material(eps_r=EPS_LEFT, tan_delta=TAN_LEFT),
            "right": gfem.Material(eps_r=EPS_RIGHT),
        },
    )


def _quadratic(u, v):
    """A quadratic in the plane, u and v in um."""
    return u**2 - 2 * u * v + 0.5 * v**2 + u - 3


def _grad(u, v):
    return 2 * u - 2 * v + 1, -2 * u + v


def _field(mesh, quantity, support=("left", "right"), coefficient=COEFF):
    """``coefficient`` times the quadratic, interpolated exactly in P2."""
    _built, fes, _ = fe_space(mesh, support, (), "h1", 2)
    gf = ngs.GridFunction(fes)
    gf.Set(_quadratic(ngs.x, ngs.y))
    return gfem.Field(
        coefficients=coefficient * gf.vec.FV().NumPy().copy(),
        mesh=mesh,
        quantity=quantity,
        unit="V/m" if quantity == "Ez" else "A/m",
        space="h1",
        order=2,
        support=support,
        omega=OMEGA,
    )


def _gauss(f, rect, n=3):
    """The integral of ``f(u, v)`` over a rectangle (exact to degree 2n - 1)."""
    x0, x1, y0, y1 = rect
    t, w = np.polynomial.legendre.leggauss(n)
    u = 0.5 * (x1 - x0) * t + 0.5 * (x1 + x0)
    v = 0.5 * (y1 - y0) * t + 0.5 * (y1 + y0)
    weights = np.outer(w, w) * 0.25 * (x1 - x0) * (y1 - y0)
    return float(np.sum(weights * f(u[:, None], v[None, :])))


RECTANGLES = {"left": (0, 2, 0, 3), "right": (2, 4, 0, 3)}


def test_ez_energy_of_a_quadratic_matches_a_gauss_quadrature(mesh):
    energy = gfem.electric_energy(_field(mesh, "Ez"), model=_model(mesh))
    for region, eps in (("left", EPS_LEFT), ("right", EPS_RIGHT)):
        # |a q|^2 = |a|^2 q^2 over the region (um^2), times 1e-12 m^2/um^2
        area_integral = _gauss(lambda u, v: _quadratic(u, v) ** 2, RECTANGLES[region])
        expected = 0.25 * epsilon_0 * eps * abs(COEFF) ** 2 * area_integral * UM**2
        assert float(energy[region]) == pytest.approx(expected, rel=RTOL, abs=0)


def test_hz_energy_of_a_quadratic_matches_a_gauss_quadrature(mesh):
    energy = gfem.electric_energy(_field(mesh, "Hz"), model=_model(mesh))
    eps_c = {"left": EPS_LEFT * (1 - 1j * TAN_LEFT), "right": EPS_RIGHT}
    for region, eps in eps_c.items():
        # |grad|^2 dA does not change with the unit of length
        area_integral = _gauss(
            lambda u, v: sum(g**2 for g in _grad(u, v)), RECTANGLES[region], n=2
        )
        weight = eps.real / (4 * OMEGA**2 * epsilon_0 * abs(eps) ** 2)
        expected = weight * abs(COEFF) ** 2 * area_integral
        assert float(energy[region]) == pytest.approx(expected, rel=RTOL, abs=0)


def test_a_field_on_one_region_has_that_region_only(mesh):
    field = _field(mesh, "Ez", support=("left",))
    model = gfem.Model(
        mesh,
        materials={"left": gfem.Material(eps_r=EPS_LEFT)},
        excluded=("right",),
    )
    assert list(gfem.electric_energy(field, model=model)) == ["left"]


def test_the_energy_gradient_is_the_hermitian_form_and_is_quadratic(mesh):
    field, model = _field(mesh, "Ez"), _model(mesh)

    def objective(scale):
        moved = dataclasses.replace(field, coefficients=scale * field.coefficients)
        return 1e18 * sum(gfem.electric_energy(moved, model=model).values())

    got = float(jax.grad(objective)(1.0))
    # E(s) = s^2 E(1) for a real s: dE/ds = 2 E(1), to the round-off of the sums
    assert got == pytest.approx(2 * float(objective(1.0)), rel=RTOL, abs=0)


@pytest.mark.parametrize("quantity", ["Ez", "Hz"])
def test_the_coefficient_gradient_matches_central_differences(mesh, quantity):
    field, model = _field(mesh, "Ez" if quantity == "Ez" else "Hz"), _model(mesh)
    rng = np.random.default_rng(3)
    direction = rng.normal(size=field.coefficients.shape) + 1j * rng.normal(
        size=field.coefficients.shape
    )
    scale = 1e15 if quantity == "Ez" else 1e-3

    def objective(coefficients):
        moved = dataclasses.replace(field, coefficients=coefficients)
        return scale * gfem.electric_energy(moved, model=model)["left"]

    e0 = jnp.asarray(field.coefficients)
    grad = np.asarray(jax.grad(objective)(e0))
    # JAX's gradient of a real function of z = x + iy is dE/dx - i dE/dy: the
    # directional derivative along d is Re(sum(grad * d))
    exact = float(np.real(np.sum(grad * direction)))
    # E is quadratic in e: the central difference is exact up to round-off
    # ~ eps_machine * E / h (h = 1e-3 of the coefficient scale), so rel 1e-6.
    h = 1e-3 * float(np.max(np.abs(e0)))
    plus = float(objective(e0 + h * direction))
    minus = float(objective(e0 - h * direction))
    assert (plus - minus) / (2 * h) == pytest.approx(exact, rel=1e-6, abs=0)


def test_a_traced_permittivity_raises_non_differentiable(mesh):
    field = _field(mesh, "Ez")

    def objective(eps):
        model = gfem.Model(
            mesh,
            materials={
                "left": gfem.MaterialField(eps_r=eps, region="left"),
                "right": gfem.Material(eps_r=EPS_RIGHT),
            },
        )
        return gfem.electric_energy(field, model=model)["left"]

    with pytest.raises(gfem.NonDifferentiableError, match="material share"):
        jax.grad(objective)(2.0)


def test_traced_node_coordinates_raise_non_differentiable(mesh):
    field, model = _field(mesh, "Ez"), _model(mesh)
    nodes = jnp.asarray(mesh.nodes)
    structure = jax.tree_util.tree_structure(mesh)

    def objective(t):
        moved = jax.tree_util.tree_unflatten(structure, [nodes * (1 + t)])
        f = dataclasses.replace(field, mesh=moved)
        return gfem.electric_energy(f, model=model)["left"]

    with pytest.raises(gfem.NonDifferentiableError, match="2D measurements"):
        jax.grad(objective)(0.0)


def test_hz_energy_weighs_the_conductivity_in_the_permittivity(mesh):
    sigma = 50.0
    model = gfem.Model(
        mesh,
        materials={
            "left": gfem.Material(eps_r=EPS_LEFT, conductivity=sigma),
            "right": gfem.Material(eps_r=EPS_RIGHT),
        },
    )
    got = float(gfem.electric_energy(_field(mesh, "Hz"), model=model)["left"])
    eps = EPS_LEFT - 1j * sigma / (OMEGA * epsilon_0)
    area_integral = _gauss(
        lambda u, v: sum(g**2 for g in _grad(u, v)), RECTANGLES["left"], n=2
    )
    expected = (
        eps.real
        / (4 * OMEGA**2 * epsilon_0 * abs(eps) ** 2)
        * abs(COEFF) ** 2
        * area_integral
    )
    assert got == pytest.approx(expected, rel=RTOL, abs=0)


def test_hz_with_a_law_region_raises(mesh):
    law = gfem.PermittivityLaw(
        eps_inf=3.0,
        terms=[gfem.Lorentz(delta_eps=1.0, resonance_frequency=3e14, damping=1e12)],
    )
    model = gfem.Model(
        mesh,
        materials={"left": gfem.Material(eps_r=law), "right": gfem.Material(eps_r=2.0)},
    )
    with pytest.raises(NotImplementedError, match="Ez polarization or on the slab"):
        gfem.electric_energy(_field(mesh, "Hz"), model=model)


def test_ez_law_region_takes_the_brillouin_weight(mesh):
    law = gfem.PermittivityLaw(
        eps_inf=3.0,
        terms=[gfem.Lorentz(delta_eps=1.0, resonance_frequency=3e14, damping=1e12)],
    )
    model = gfem.Model(
        mesh,
        materials={"left": gfem.Material(eps_r=law), "right": gfem.Material(eps_r=2.0)},
    )
    field = _field(mesh, "Ez")
    got = float(gfem.electric_energy(field, model=model)["left"])
    f = OMEGA / (2 * np.pi)
    # Re d(f eps)/df by a central difference of step h: truncation
    # h^2 f''' / 6 ~ (h/f)^2 eps * (f/df_res)^3 ~ 1e-8 for h = 1e-4 f, round-off
    # eps_machine / 1e-4 ~ 1e-12: the weight to 1e-7 relative.
    h = 1e-4 * f
    d = (f + h) * law(f + h) - (f - h) * law(f - h)
    weight = float(np.real(d / (2 * h)))
    area_integral = _gauss(lambda u, v: _quadratic(u, v) ** 2, RECTANGLES["left"])
    expected = 0.25 * epsilon_0 * weight * abs(COEFF) ** 2 * area_integral * UM**2
    assert got == pytest.approx(expected, rel=1e-6, abs=0)


@pytest.mark.parametrize("quantity", ["B", "H"])
def test_a_field_of_another_quantity_raises(mesh, quantity):
    field = dataclasses.replace(_field(mesh, "Ez"), quantity=quantity)
    with pytest.raises(ValueError, match="Ez or Hz"):
        gfem.electric_energy(field, model=_model(mesh))


def test_a_static_field_raises(mesh):
    field = dataclasses.replace(_field(mesh, "Ez"), omega=None)
    with pytest.raises(ValueError, match="static"):
        gfem.electric_energy(field, model=_model(mesh))


# --- area means --------------------------------------------------------------------


def _areas(mesh):
    nodes = np.asarray(mesh.nodes)[np.asarray(mesh.volume_elements)] * 1.0
    a, b, c3 = nodes[:, 0], nodes[:, 1], nodes[:, 2]
    cross = (b[:, 0] - a[:, 0]) * (c3[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
        c3[:, 0] - a[:, 0]
    )
    return 0.5 * np.abs(cross)


def test_the_means_of_a_constant_field_are_one(mesh):
    ones = _field(mesh, "Ez")
    # the constant 1 interpolated in P2
    _built, fes, _ = fe_space(mesh, ("left", "right"), (), "h1", 2)
    gf = ngs.GridFunction(fes)
    gf.Set(1.0)
    ones = dataclasses.replace(ones, coefficients=gf.vec.FV().NumPy().astype(complex))
    assert complex(gfem.region_mean(ones, "left")) == pytest.approx(
        1.0, rel=RTOL, abs=0
    )
    assert complex(gfem.region_mean(ones, ["left", "right"])) == pytest.approx(
        1.0, rel=RTOL, abs=0
    )
    means = np.asarray(gfem.element_mean(ones, "right"))
    assert means.shape == (len(mesh.elements("right")),)
    np.testing.assert_allclose(means, 1.0, rtol=RTOL)


def test_the_region_mean_of_a_quadratic_matches_a_gauss_quadrature(mesh):
    field = _field(mesh, "Hz")
    for region, rect in RECTANGLES.items():
        area = (rect[1] - rect[0]) * (rect[3] - rect[2])
        expected = COEFF * _gauss(_quadratic, rect) / area
        assert complex(gfem.region_mean(field, region)) == pytest.approx(
            expected, rel=RTOL, abs=0
        )


def test_the_region_mean_is_the_area_weighted_sum_of_the_element_means(mesh):
    field = _field(mesh, "Ez")
    areas = _areas(mesh)
    names = ["left", "right"]
    rows = np.concatenate([mesh.elements(n) for n in names])
    per_element = np.asarray(gfem.element_mean(field, names))
    got = complex(gfem.region_mean(field, names))
    assert got == pytest.approx(
        np.sum(areas[rows] * per_element) / np.sum(areas[rows]), rel=RTOL, abs=0
    )


def test_an_element_mean_of_an_affine_field_is_the_centroid_value(mesh):
    _built, fes, _ = fe_space(mesh, ("left", "right"), (), "h1", 2)
    gf = ngs.GridFunction(fes)
    gf.Set(2 * ngs.x - 3 * ngs.y + 5)
    field = dataclasses.replace(
        _field(mesh, "Ez"), coefficients=gf.vec.FV().NumPy().astype(complex)
    )
    rows = mesh.elements("left")
    centroids = np.asarray(mesh.nodes)[np.asarray(mesh.volume_elements)[rows]].mean(1)
    # the nodes are in metres, the affine field was set in um
    expected = 2 * centroids[:, 0] / UM - 3 * centroids[:, 1] / UM + 5
    np.testing.assert_allclose(
        np.asarray(gfem.element_mean(field, "left")), expected, rtol=RTOL
    )


def test_the_mean_is_differentiable_in_the_coefficients(mesh):
    field = _field(mesh, "Ez")

    def objective(coefficients):
        moved = dataclasses.replace(field, coefficients=coefficients)
        return jnp.real(gfem.region_mean(moved, "left"))

    grad = jax.grad(objective)(jnp.asarray(field.coefficients))
    assert np.isfinite(np.asarray(grad)).all()
    # linear: the value is the gradient dotted with the coefficients
    value = float(objective(jnp.asarray(field.coefficients)))
    assert float(
        np.real(np.sum(np.asarray(grad) * np.asarray(field.coefficients)))
    ) == (pytest.approx(value, rel=RTOL, abs=0))


# --- a driven slab -------------------------------------------------------------------

THICK, CLEAR = 0.4, 0.6
CORE_EPS, CORE_TAN = 12.0, 0.02
FREQUENCY = c / 1.55e-6


@pytest.fixture(scope="module")
def driven(tmp_path_factory):
    path = write_slab(
        tmp_path_factory.mktemp("slab") / "slab.msh",
        thick=THICK,
        clear=CLEAR,
        h_core=0.1,
        h_clad=0.3,
        length=0.8,
    )
    mesh = gfem.Mesh.from_gmsh(path, length_unit="um")
    model = gfem.Model(
        mesh,
        materials={
            "core": gfem.Material(eps_r=CORE_EPS, tan_delta=CORE_TAN),
            "clad": gfem.Material(eps_r=2.1),
        },
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )
    out = {}
    for polarization in ("Ez", "Hz"):
        result = gfem.solve(
            model,
            gfem.Driven(
                [FREQUENCY],
                excite="p1",
                polarization=polarization,
                keep_fields=True,
            ),
            options=gfem.SolverOptions(order=2, linear_solver="direct"),
        )
        out[polarization] = (
            result.e_field(FREQUENCY)
            if polarization == "Ez"
            else result.h_field(FREQUENCY)
        )
    return model, out


def _core_integral(field, model, integrand):
    """An independent NGSolve integral of ``integrand(re, im)`` over the core, m^k."""
    built, fes, _ = fe_space(model.mesh, field.support, field._excluded, "h1", 2)
    re, im = ngs.GridFunction(fes), ngs.GridFunction(fes)
    coefficients = np.asarray(field.coefficients)
    re.vec.FV().NumPy()[:] = coefficients.real
    im.vec.FV().NumPy()[:] = coefficients.imag
    core = support_region(built, model.mesh, ("core",), field._excluded)
    return ngs.Integrate(integrand(re, im) * ngs.dx(definedon=core), built.mesh), built


def test_ez_loss_identity_in_a_lossy_core(driven):
    model, fields = driven
    field = fields["Ez"]
    energy = float(gfem.electric_energy(field, model=model)["core"])
    integral, built = _core_integral(field, model, lambda re, im: re * re + im * im)
    # absorbed per metre along z: 1/2 omega eps0 eps' tan(delta) int |Ez|^2 dA
    absorbed = 0.5 * omega_of(field) * epsilon_0 * CORE_EPS * CORE_TAN
    absorbed *= integral * built.scale**2
    assert 2 * omega_of(field) * CORE_TAN * energy == pytest.approx(
        absorbed, rel=RTOL, abs=0
    )
    # the same identity against the library's loss measurement (looser tolerance:
    # Im of a cancelling sum, see LOSS_RTOL)
    lost = float(gfem.dissipated_power(field, model=model)["core"])
    assert 2 * omega_of(field) * CORE_TAN * energy == pytest.approx(
        lost, rel=LOSS_RTOL, abs=0
    )


def test_hz_loss_identity_in_a_lossy_core(driven):
    model, fields = driven
    field = fields["Hz"]
    omega = omega_of(field)
    energy = float(gfem.electric_energy(field, model=model)["core"])
    integral, _ = _core_integral(
        field,
        model,
        lambda re, im: ngs.grad(re) * ngs.grad(re) + ngs.grad(im) * ngs.grad(im),
    )
    eps = CORE_EPS * (1 - 1j * CORE_TAN)
    # 1/2 Im(1/eps) / (omega eps0) int |grad Hz|^2 dA, scale-invariant
    absorbed = 0.5 * (1 / eps).imag / (omega * epsilon_0) * integral
    assert 2 * omega * CORE_TAN * energy == pytest.approx(absorbed, rel=RTOL, abs=0)
    # the same identity against the library's loss measurement, LOSS_RTOL
    lost = float(gfem.dissipated_power(field, model=model)["core"])
    assert 2 * omega * CORE_TAN * energy == pytest.approx(lost, rel=LOSS_RTOL, abs=0)


def omega_of(field):
    return float(np.real(np.asarray(field.omega)))


def test_the_driven_ez_energy_is_positive_in_every_region(driven):
    model, fields = driven
    energy = gfem.electric_energy(fields["Ez"], model=model)
    assert set(energy) == {"core", "clad"}
    assert all(float(v) > 0 for v in energy.values())


def _solve_core(mesh, core, polarization):
    model = gfem.Model(
        mesh,
        materials={"core": core, "clad": gfem.Material(eps_r=2.1)},
        ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
    )
    result = gfem.solve(
        model,
        gfem.Driven(
            [FREQUENCY], excite="p1", polarization=polarization, keep_fields=True
        ),
        options=gfem.SolverOptions(order=2, linear_solver="direct"),
    )
    field = (
        result.e_field(FREQUENCY) if polarization == "Ez" else result.h_field(FREQUENCY)
    )
    return model, field


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
def test_a_complex_permittivity_field_has_the_energy_of_the_loss_tangent(
    driven, polarization
):
    model, _ = driven
    tan = 0.2
    eps = CORE_EPS * (1 - 1j * tan)
    _, by_tan = _solve_core(
        model.mesh, gfem.Material(eps_r=CORE_EPS, tan_delta=tan), polarization
    )
    complex_core = dataclasses.replace(
        gfem.MaterialField.uniform("core", gfem.Material(eps_r=CORE_EPS)),
        eps_r=jnp.asarray(eps),
    )
    model_c, by_eps = _solve_core(model.mesh, complex_core, polarization)
    model_t = gfem.Model(
        model.mesh,
        materials={
            "core": gfem.Material(eps_r=CORE_EPS, tan_delta=tan),
            "clad": gfem.Material(eps_r=2.1),
        },
    )
    want = float(gfem.electric_energy(by_tan, model=model_t)["core"])
    got = float(gfem.electric_energy(by_eps, model=model_c)["core"])
    # the two operators differ by one rounding of eps (1e-16 relative) and the
    # direct solves carry a residual of ~1e-13 of the field: 1e-9 is the
    # platform margin; dropping Im(eps) from |eps|^2 is an error of 1 + tan^2
    # = 4e-2, far above it
    assert got == pytest.approx(want, rel=1e-9, abs=0)


def test_dissipated_power_of_a_conductive_region_is_half_sigma_e_squared(driven):
    model, _ = driven
    sigma = 2.0e4
    model_s, field = _solve_core(
        model.mesh, gfem.Material(eps_r=CORE_EPS, conductivity=sigma), "Ez"
    )
    integral, built = _core_integral(field, model_s, lambda re, im: re * re + im * im)
    expected = 0.5 * sigma * integral * built.scale**2
    lost = float(gfem.dissipated_power(field, model=model_s)["core"])
    # Im(e^H M e) against the independent integral: the cancelling real part
    # is the stored energy, at most ~1e3 times the absorbed power here, so
    # round-off ~ 1e-16 * 1e3 = 1e-13 and the direct solver's residual ~1e-13:
    # 1e-9 is the platform margin
    assert lost == pytest.approx(expected, rel=1e-9, abs=0)
