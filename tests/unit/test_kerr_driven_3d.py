r"""`gfem.KerrDriven` on a 3D model of Nedelec elements: the slab line of ``line.msh``.

The line is 40 mm long, 6 mm wide and 1 mm high between PEC top and bottom,
with a 20 mm design section of :math:`\varepsilon_r = 10` between air feeds
and lumped ports at the line's TEM impedance (the loaded line of
``tests/loaded_line.py``). Its cross-section is :math:`6\times10^{-6}` m^2, so
an incident power of :math:`P` W is the intensity :math:`P/(6\times10^{-6})`
W/m^2 of the exact slab (``tests/kerr_slab.py``). Solves here run at order 1
(3.6 s) except where a check needs the accuracy of order 2
(``tests/verification/test_kerr_driven_3d.py``).
"""

import math
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import assert_gradient_matches
from loaded_line import WIDTH
from scipy.constants import epsilon_0, mu_0

import gfem
from gfem._engine import kerr_driven as kd
from gfem._engine import kerr_driven3d as k3

DATA = Path(__file__).parents[2] / "docs" / "tutorials" / "data"
ETA = math.sqrt(mu_0 / epsilon_0)
FREQUENCY = 5e9
#: A Kerr coefficient at which one watt shifts the section's permittivity by a
#: third (|E|^2 = 2 eta I with I = 1 W / 6e-6 m^2).
N2 = 1e-6
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct", threads=1)
#: A rotation of the crystal axes (rows): 30 degrees about z, then 20 about x.
AXES = tuple(
    map(
        tuple,
        np.array(
            [
                [math.cos(0.5), math.sin(0.5), 0.0],
                [-math.sin(0.5), math.cos(0.5), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        @ np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(0.35), math.sin(0.35)],
                [0.0, -math.sin(0.35), math.cos(0.35)],
            ]
        ),
    )
)


@pytest.fixture(scope="module")
def mesh():
    return gfem.Mesh.from_gmsh(DATA / "line.msh", length_unit="mm")


def line_model(mesh, design=None, feed=None, **kerr):
    z_line = ETA / WIDTH  # ohm: the 1 mm high, 6 mm wide line
    return gfem.Model(
        mesh,
        materials={
            "feed": gfem.Material() if feed is None else feed,
            "design": gfem.Material(eps_r=10.0, **kerr) if design is None else design,
        },
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z", impedance=z_line),
            gfem.LumpedPort("p2", "port2", "+z", impedance=z_line),
        ],
    )


def problem(power=1.0, **kwargs):
    return gfem.KerrDriven(FREQUENCY, incident_power=power, excite="p1", **kwargs)


# --- the polarization law --------------------------------------------------------


def _law(form, rng, n_el=3, n_q=4):
    kappa = (1 + 0.3j) * (1 + rng.random(n_el))
    frames = np.stack(
        [np.linalg.qr(rng.standard_normal((3, 3)))[0] for _ in range(n_el)]
    )
    if form == "iso":
        return k3.VectorLaw(kappa, n_q)
    if form == "rho":
        return k3.VectorLaw(kappa, n_q, rho=rng.random(n_el), axes=frames)
    index = np.einsum("ek,eki,ekj->eij", 2 + rng.random((n_el, 3)), frames, frames)
    return k3.VectorLaw(kappa, n_q, index=index)


@pytest.mark.parametrize("form", ["iso", "rho", "index"])
def test_the_slopes_are_the_wirtinger_derivatives_of_the_polarization(form):
    # The polarization is a cubic polynomial in E and conj(E), so the central
    # difference along a perturbation d has the truncation (h^2/6) P''' exactly,
    # about h^2 relative to |dP|; its round-off is eps/h. h = 1e-4 (relative to
    # |E| = 1) leaves 1e-8 and 1e-12, under the gate 1e-7.
    rng = np.random.default_rng(0)
    law = _law(form, rng)
    shape = (len(law.kappa) * law.n_q, 3)
    e = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    d = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    h = 1e-4
    fd = (law.polarization(e + h * d) - law.polarization(e - h * d)) / (2 * h)
    direct, conj = law.slopes(e)
    exact = np.einsum("pij,pj->pi", direct, d) + np.einsum("pij,pj->pi", conj, d.conj())
    assert np.linalg.norm(fd - exact) <= 1e-7 * np.linalg.norm(exact)


@pytest.mark.parametrize("form", ["iso", "rho", "index"])
def test_every_form_is_the_scalar_law_along_a_principal_axis(form):
    # E along a crystal axis (any direction when isotropic), whatever rho: the
    # polarization is kappa |E|^2 E, the 2D law (times n0^2 for the index form,
    # whose N E = n0 E there). Exact algebra: 1e-12 covers round-off.
    law = _law(form, np.random.default_rng(1))
    n_el = len(law.kappa)
    frames = law.axes if form == "rho" else None
    if form == "index":
        values, vectors = np.linalg.eigh(law.index)
        axis, gain = vectors[:, :, 0], values[:, 0] ** 2
    else:
        axis = np.tile([1.0, 0.0, 0.0], (n_el, 1)) if frames is None else frames[:, 0]
        gain = np.ones(n_el)
    amplitude = 0.7 + 0.2j
    e = amplitude * np.repeat(axis, law.n_q, 0)
    want = np.repeat(law.kappa * gain, law.n_q)[:, None] * abs(amplitude) ** 2 * e
    np.testing.assert_allclose(law.polarization(e), want, rtol=1e-12)


def test_a_birefringent_region_gives_n_squared_times_the_scalar_law(mesh):
    # eps_r = (9, 10, 12) along rotated axes, E along principal axis k: the law
    # gives P = eps_k kappa0 |E|^2 E with kappa0 = c eps_0 (n2 - i beta c/2w) (the
    # index n_k = sqrt(eps_k) enters N twice per factor pair, so n_k^2 = eps_k).
    # The mapping of the values to the axes, the square root and the frame
    # rotation each change the result by at least 10 % (the values differ by
    # 10 to 30 %). Exact algebra of a few products: rtol 1e-12 covers round-off.
    from gfem._engine.cache import discretization

    eps = (9.0, 10.0, 12.0)
    material = gfem.Material(eps_r=eps, nonlinear_index=N2, axes=AXES)
    model = line_model(mesh, design=material)
    built = discretization(mesh, model._periodic).built
    element = mesh.elements("design")[0]
    cell = np.flatnonzero(built.cell_order == element)[:1]
    law = k3.kerr_law(model, FREQUENCY, cell, built, 1)
    assert law.index is not None
    kappa0 = 299792458.0 * epsilon_0 * N2
    amplitude = 0.7 + 0.2j
    for k in range(3):
        e = amplitude * np.asarray(AXES[k])[None, :]
        want = eps[k] * kappa0 * abs(amplitude) ** 2 * e
        # the components off the axis are zero up to round-off of the products
        # (1e-25 against 1e-8): an absolute floor of 1e-12 of the largest one
        np.testing.assert_allclose(
            law.polarization(e), want, rtol=1e-12, atol=1e-12 * np.abs(want).max()
        )


# --- the Newton Jacobian ----------------------------------------------------------


def _forms(mesh):
    return {
        "iso": line_model(mesh, nonlinear_index=N2),
        "rho": line_model(
            mesh, nonlinear_index=N2, nonlinear_anisotropy=0.3, axes=AXES
        ),
        "index": line_model(
            mesh,
            design=gfem.Material(
                eps_r=(9.0, 10.0, 12.0), nonlinear_index=N2, axes=AXES
            ),
        ),
    }


@pytest.mark.parametrize("form", ["iso", "rho", "index"])
def test_jacobian_matches_central_differences_of_the_residual(mesh, form):
    # The residual is a cubic polynomial in the real and imaginary parts of x, so
    # the central difference error is exactly (h^2/6) f''' (about h^2 relative to
    # J d, 1e-8 at h = 1e-4 along a direction of the norm of x) and its round-off
    # eps |R| / (h |J d|) about 1e-11; the gate is 1e-7. A random real
    # direction in (Re x, Im x) exercises the J_K and the conjugate K blocks.
    system = kd.build_system(_forms(mesh)[form], FREQUENCY, excite="p1", order=1)
    rng = np.random.default_rng(3)
    a = 1.0
    noise = rng.standard_normal(system.n) + 1j * rng.standard_normal(system.n)
    x = a * system.linear_field * (1 + 0.2 * noise)
    d = rng.standard_normal(2 * system.n)
    d *= np.linalg.norm(kd.to_real(x)) / np.linalg.norm(d)
    h = 1e-4

    def r(step):
        return kd.to_real(system.residual(x + kd.to_complex(step * d), a))

    fd = (r(h) - r(-h)) / (2 * h)
    jd = system.jacobian_apply(x, d)
    assert np.linalg.norm(fd - jd) <= 1e-7 * np.linalg.norm(jd)
    # the Kerr shift is the third of the permittivity it was sized for, and the
    # conjugate block is not negligible, so the check tests it
    direct, conj = system.law.slopes(system.field.evaluate(x))
    assert np.max(np.abs(conj)) > 0.1 * np.max(np.abs(direct))
    assert np.max(np.abs(direct)) * np.max(np.abs(system.field.evaluate(x))) ** 2 > 1e3


# --- the low-power limit -----------------------------------------------------------


def test_low_power_limit_is_the_linear_driven_s(mesh):
    power = 1e-10
    linear = gfem.solve(
        line_model(mesh), gfem.Driven((FREQUENCY,), excite="p1"), options=OPTIONS
    ).s
    system = kd.build_system(
        line_model(mesh, nonlinear_index=N2), FREQUENCY, excite="p1", order=1
    )
    a = math.sqrt(power)
    x, _, ok = kd.newton(system, a * system.linear_field, a)
    assert ok
    b = system.waves(x, a) / a
    # The deviation is the Kerr shift: the slope (0.93 per W, measured 9.0e-11
    # and 9.2e-11 at this power) times 1e-10 W. The direct solves add cond(A) eps,
    # measured 5e-13 at a power where the shift is 1e-16 W; it is 200 times below
    # the gate's margin over the shift. The gate 3e-10 is 3.2 times the measured
    # deviation.
    assert abs(b[0] - linear["p1", "p1"][0]) <= 3e-10
    assert abs(b[1] - linear["p2", "p1"][0]) <= 3e-10


def test_kept_field_is_the_driven_field_at_low_power(mesh):
    power = 1e-10
    model = line_model(mesh, nonlinear_index=N2)
    kept = gfem.solve(model, problem(power, keep_fields=True), options=OPTIONS).e_field(
        power
    )
    linear = gfem.solve(
        model, gfem.Driven((FREQUENCY,), excite="p1", keep_fields=True), options=OPTIONS
    ).e_field(FREQUENCY, "p1")
    assert kept.quantity == "E"
    assert kept.unit == "V/m"
    reference = np.asarray(linear.coefficients)
    got = np.asarray(kept.coefficients) / math.sqrt(power)
    # as the waves: a Kerr shift of 1.0e-10 measured, relative to the field's
    # largest entry, plus direct-solve round-off (measured 1.1e-12 at 1e-16 W);
    # the gate 4e-10 is 3.8 times the measured deviation
    assert np.max(np.abs(got - reference)) <= 4e-10 * np.max(np.abs(reference))


def test_wave_ports_give_the_driven_s_at_low_power(mesh):
    # The same check as with lumped ports, through the sparse port term of the
    # modes: the engine's Newton at 1e-10 W against the linear solve of the
    # same order-1 discretization; measured 9.1e-11 and 9.3e-11, gate 3e-10 as above.
    power = 1e-10
    model = gfem.Model(
        mesh,
        materials={
            "feed": gfem.Material(),
            "design": gfem.Material(eps_r=10.0, nonlinear_index=N2),
        },
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )
    linear = gfem.solve(
        model, gfem.Driven((FREQUENCY,), excite="p1"), options=OPTIONS
    ).s
    result = gfem.solve(model, problem(power), options=OPTIONS)
    a = math.sqrt(power)
    assert abs(result.port_wave("p1")[0] / a - linear["p1", "p1"][0]) <= 3e-10
    assert abs(result.port_wave("p2")[0] / a - linear["p2", "p1"][0]) <= 3e-10


# --- the three forms on the line ----------------------------------------------------


@pytest.fixture(scope="module")
def waves(mesh):
    """The port waves of the line at 2 W for the isotropic form and its relatives."""

    def solve(**material):
        model = line_model(mesh, design=gfem.Material(**material), feed=gfem.Material())
        result = gfem.solve(model, problem(2.0), options=OPTIONS)
        return np.concatenate(
            [np.asarray(result.port_wave(port)) for port in ("p1", "p2")]
        )

    base = {"eps_r": 10.0, "nonlinear_index": 1e-8}
    return {
        "iso": solve(**base),
        "rho_one": solve(**base, nonlinear_anisotropy=1.0, axes=AXES),
        "rho": solve(**base, nonlinear_anisotropy=0.3, axes=AXES),
        "index": solve(**{**base, "eps_r": (10.0, 10.0, 10.0)}, axes=AXES),
        "linear": solve(**{**base, "nonlinear_index": 1e-20}),
    }


def test_the_rho_form_at_one_and_the_index_form_of_equal_values_are_isotropic(waves):
    # The same polarization by another route: rho = 1 drops the cubic part, and
    # three equal values of eps_r collapse to the scalar 10 (a single scalar
    # permittivity, not the birefringent form: that is checked on its own in
    # `test_a_birefringent_region_gives_n_squared_times_the_scalar_law`).
    # The two solves differ from the isotropic one by the Newton update
    # tolerance of 1e-10 relative on waves of order one, and by the round-off of
    # the other sum order, so 1e-8 holds with room.
    for form in ("rho_one", "index"):
        assert np.max(np.abs(waves[form] - waves["iso"])) <= 1e-8


def test_a_rho_below_one_with_rotated_axes_changes_the_response(waves):
    # The Kerr shift of the isotropic form is the reference scale: the crystal
    # form must move the state by a visible part of it (its cubic part mixes
    # polarizations), while the leakage of an aligned cube is 0.2 % of the shift.
    shift = np.max(np.abs(waves["iso"] - waves["linear"]))
    assert shift > 1e-2
    assert np.max(np.abs(waves["rho"] - waves["iso"])) > 1e-2 * shift


# --- a gradient on the 3D line -----------------------------------------------------


def test_gradient_by_the_kerr_coefficient_matches_differences(mesh):
    # The state depends on n2 P with a scale of order one at the baseline's
    # n2 P = 1e-8 W m^2/W: the response bends by 1.3 %, so J^(5)/J' is a few
    # units. The fourth-order truncation h^4 J^(5)/30 at the relative step
    # h = 0.1 is about 1e-5 of J' times (1/30) (J^(5)/J' ~ 1) = 3e-6 at most
    # ... the measured agreement is 7e-10, so the gate is the module's 1e-6.
    count = len(mesh.elements("design"))
    ones = jnp.ones(count)

    def objective(multiplier):
        model = line_model(
            mesh,
            design=gfem.MaterialField(
                eps_r=10.0 * ones, nonlinear_index=1e-8 * multiplier * ones
            ),
        )
        result = gfem.solve(model, problem(2.0), options=OPTIONS)
        return jnp.abs(result.port_wave("p2")[0]) ** 2

    assert_gradient_matches(objective, jnp.asarray(1.0), [np.ones(())], step=0.1)


# --- refusals ----------------------------------------------------------------------


def test_a_polarization_on_a_3d_mesh_is_refused(mesh):
    with pytest.raises(ValueError, match="applies to a 2D mesh"):
        gfem.solve(
            line_model(mesh, nonlinear_index=N2),
            problem(polarization="Ez"),
            options=OPTIONS,
        )


def test_the_tree_cotree_gauge_is_refused(mesh):
    options = gfem.SolverOptions(order=1, gauge="tree_cotree")
    with pytest.raises(ValueError, match="solves ungauged"):
        gfem.solve(line_model(mesh, nonlinear_index=N2), problem(), options=options)


def test_a_frequency_below_the_mesh_floor_is_refused(mesh):
    with pytest.raises(ValueError, match="low-frequency floor"):
        gfem.solve(
            line_model(mesh, nonlinear_index=N2),
            gfem.KerrDriven(1e3, incident_power=1.0, excite="p1"),
            options=OPTIONS,
        )


def test_several_processes_are_refused(mesh):
    # the rule's check, past the solve's own resolution of the communicator
    with pytest.raises(NotImplementedError, match="MPI ranks"):
        k3.KerrDrivenRule(
            line_model(mesh, nonlinear_index=N2), problem(), OPTIONS, comm=object()
        )


def test_a_model_without_a_nonlinear_region(mesh):
    with pytest.raises(ValueError, match="No nonlinear region"):
        gfem.solve(line_model(mesh), problem(), options=OPTIONS)


def test_periodic_cells_are_refused_by_the_rule():
    stub = SimpleNamespace(mesh=SimpleNamespace(dim=3), _periodic=(1,), ports=())
    with pytest.raises(NotImplementedError, match="periodic cell"):
        k3.KerrDrivenRule(stub, problem(), OPTIONS)


def test_a_2d_mesh_is_refused_by_the_rule():
    stub = SimpleNamespace(mesh=SimpleNamespace(dim=2))
    with pytest.raises(NotImplementedError, match="solves 3D models"):
        k3.KerrDrivenRule(stub, problem(), OPTIONS)


def test_the_rho_and_birefringent_forms_are_not_combined(mesh):
    model = line_model(
        mesh,
        design=gfem.Material(eps_r=(9.0, 10.0, 12.0), nonlinear_index=N2, axes=AXES),
        feed=gfem.Material(
            eps_r=1.0, nonlinear_index=N2, nonlinear_anisotropy=0.5, axes=AXES
        ),
    )
    with pytest.raises(NotImplementedError, match="not combined"):
        kd.build_system(model, FREQUENCY, excite="p1", order=1)


def test_the_gradients_the_3d_rule_cannot_read(mesh):
    model = _forms(mesh)["index"]
    rule = k3.KerrDrivenRule(model, problem(), OPTIONS)
    assert "index matrix" in (
        rule.unsupported_input(("material", "design", "eps_r")) or ""
    )
    assert "shape gradients" in (rule.unsupported_input(("nodes",)) or "")
    assert rule.unsupported_input(("material", "design", "nonlinear_index")) is None
