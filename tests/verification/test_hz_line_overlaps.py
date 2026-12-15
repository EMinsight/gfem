r"""The Hz line port's overlaps converge to the closed forms of the TM1 mode.

A line of length $b = 2$ um filled with one material of index $n = 2.2$ and
PEC ends carries $H_z = A\cos(\pi s/b)$ (mode 2 of the Hz polarization) with
$\beta^2 = n^2k_0^2 - (\pi/b)^2$. The Ampere law gives, along the line's
tangent $\hat t$ and normal $\hat n$,

.. math::

    E_t = \frac{i\,i\beta A\cos(ks)}{\omega\varepsilon_0 n^2},\qquad
    E_n = \frac{-i k A\sin(ks)}{\omega\varepsilon_0 n^2},\qquad k = \pi/b,

and 1 W/m fixes $|A|^2 = 4\omega\varepsilon_0 n^2/(\beta b)$. The Kerr
coefficient is the integral of $2|E|^4 + |E\cdot E|^2$, a polynomial in
$\cos$ and $\sin$ that integrates in closed form over the line:

.. math::

    \gamma = \frac{k_0 c^2 \varepsilon_0^2}{12}\, n^2 n_2\, K^2\,
    \frac{b}{8}\,(9\beta^4 + 2\beta^2k^2 + 9k^4),\qquad
    K = \frac{|A|^2}{(\omega\varepsilon_0 n^2)^2}.

The element order refines the mesh's solution of the mode towards these.
"""

import itertools
import math
import types

import designed_section_cases as dc
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as sc
from finite_differences import assert_gradient_matches, unit_directions
from slab2d import write_slab

import gfem
from gfem import _mode_overlap as mo

N = 2.2
F = sc.c / 1.55e-6
OMEGA = 2 * math.pi * F
K0 = OMEGA / sc.c
B = 2e-6
KK = math.pi / B
BETA = math.sqrt(N**2 * K0**2 - KK**2)
N2 = 2.6e-18
ORDERS = (2, 3, 4)
JIT_RTOL = 1e-11


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = write_slab(
        tmp_path_factory.mktemp("line") / "line.msh",
        thick=1.0,
        clear=0.5,
        h_core=0.25,
        h_clad=0.25,
    )
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def line_model(mesh, material):
    return gfem.Model(
        mesh,
        materials={"core": material, "clad": material},
        ports=[gfem.WavePort("p1", "port1", pec_edges=("outer",))],
    )


def tm1(model, order, **kwargs):
    problem = gfem.PortMode("p1", [F], polarization="Hz", mode=2, **kwargs)
    options = gfem.SolverOptions(order=order, port_mode_tolerance=1e-12)
    return gfem.solve(model, problem, options=options)


def _converges(errors, floor):
    """Each order 10x below the last, the last under ``floor``."""
    assert all(e2 < e1 / 10 for e1, e2 in itertools.pairwise(errors)), errors
    assert errors[-1] < floor, errors


def reader(_model, section, *_rest):
    """A material reader with nothing to read: every element is kept."""
    return types.SimpleNamespace(keep=np.ones(len(section.cells), bool))


def test_the_field_of_tm1_converges_to_its_closed_form(mesh):
    model = line_model(mesh, gfem.Material(eps_r=N**2))
    errors = []
    for order in ORDERS:
        result = tm1(model, order)
        waves = mo._waves(model, result, "test", reader)
        e = np.asarray(waves.row(0))
        cols = waves.columns
        t, n = np.asarray(waves.section.frame)
        local = waves.section.to_local(cols.line_points.reshape(-1, 2))[0]
        s = ((local - waves.section.points.min()) * waves.section.scale).reshape(
            cols.measure.shape
        )
        # the field's phase is free: fit it from H_z's own projection
        u = np.einsum(
            "eqk,ek->eq",
            np.asarray(cols.weights)[:, :, 0],
            np.asarray(waves.vectors[0])[np.asarray(cols.dofs)],
        )
        cos, sin = np.cos(KK * s), np.sin(KK * s)
        m = cols.measure
        # the amplitude is a projection of the discrete u on the exact cosine:
        # its relative error is the mesh's L2 error of u, O(h^(p+1)) squared in
        # the normalization; measured 2.0e-7, 2.6e-10, 1.7e-13 at orders 2-4,
        # so the worst (order 2) sits 50x under the gate 1e-5
        amp = np.vdot(cos, u * m) / np.vdot(cos, cos * m)
        assert abs(amp) == pytest.approx(
            math.sqrt(4 * OMEGA * sc.epsilon_0 * N**2 / (BETA * B)), rel=1e-5
        )
        c = 1j / (OMEGA * sc.epsilon_0 * N**2)
        exact = (c * 1j * BETA * amp * cos)[..., None] * t + (-c * KK * amp * sin)[
            ..., None
        ] * n
        diff = np.sum((np.abs(e[..., :2] - exact) ** 2).sum(-1) * m)
        errors.append(math.sqrt(diff / np.sum((np.abs(exact) ** 2).sum(-1) * m)))
    # measured relative L2 errors 1.07e-3, 3.44e-5, 8.4e-7 at orders 2-4 (the
    # mesh's error of u and of its slope, O(h^p)): each at least 10x below the
    # last, the last under 2e-6
    _converges(errors, 2e-6)


def closed_kerr(n2):
    """gamma of the filled line's TM1 (1/W), the quartic integrated in closed form."""
    amp2 = 4 * OMEGA * sc.epsilon_0 * N**2 / (BETA * B)
    k = amp2 / (OMEGA * sc.epsilon_0 * N**2) ** 2
    quartic = k**2 * B / 8 * (9 * BETA**4 + 2 * BETA**2 * KK**2 + 9 * KK**4)
    return K0 * sc.c**2 * sc.epsilon_0**2 / 12 * N**2 * n2 * quartic


def test_the_kerr_coefficient_of_tm1_converges_to_its_closed_form(mesh):
    model = line_model(mesh, gfem.Material(eps_r=N**2, nonlinear_index=N2))
    errors = []
    for order in ORDERS:
        gamma = complex(gfem.kerr_nonlinearity(model, tm1(model, order)).gamma_nl[0])
        # a lossless line has a real mode up to the complex eigen-solve's
        # backward error (port_mode_tolerance 1e-12), carried up to four times
        # by the quartic and 4e-12 at most; measured exactly 0 at every order
        assert abs(gamma.imag) <= 1e-11 * gamma.real
        errors.append(abs(gamma.real / closed_kerr(N2) - 1))
    # measured relative errors 6.0e-7, 6.6e-11, 4.0e-13 at orders 2-4. The
    # constants are scipy's on both sides. Order 4 sits at the floor set by the
    # mode's eigen backward error (1e-12 in the field, carried up to four times
    # by the quartic: 4e-12), so only orders 2 and 3 must fall by 10x and the
    # last is held under 1e-10, a factor 25 above that floor.
    _converges(errors[:2], 1e-9)
    assert errors[2] < 1e-10, errors


# --- gradients ---------------------------------------------------------------------
#
# Fourth-order differences of exact solves at step 1e-2 (relative permittivity
# scale, loss tangent of order 1e-2): truncation h^4 J^(5) / 30 below 1e-9 of
# the derivative, round-off of the mode's backward error 1e-12 times 1.5 / h,
# 1.5e-10, the quartic or the pair of modes carrying it up to four times: both
# far below the 1e-6 gate.


def slab_mesh(tmp_path_factory):
    path = write_slab(
        tmp_path_factory.mktemp("slab") / "slab.msh",
        thick=0.5,
        clear=0.75,
        h_core=0.125,
        h_clad=0.25,
    )
    return gfem.Mesh.from_gmsh(path, length_unit="um")


@pytest.fixture(scope="module")
def slab(tmp_path_factory):
    return slab_mesh(tmp_path_factory)


def slab_model(mesh, core):
    return gfem.Model(
        mesh,
        materials={"core": core, "clad": gfem.Material(eps_r=1.44**2)},
        ports=[gfem.WavePort("p1", "port1", pec_edges=("outer",))],
    )


@pytest.mark.parametrize("what", ["eps_r", "tan_delta"])
def test_the_kerr_coefficient_of_an_hz_slab_differentiates_in_the_core(slab, what):
    base = {"eps_r": 3.4**2, "tan_delta": 1e-2}

    def gamma(p):
        values = {**base, what: base[what] * p}
        core = gfem.MaterialField(
            nonlinear_index=6e-18, two_photon_absorption=5e-12, **values
        )
        model = slab_model(slab, core)
        problem = gfem.PortMode("p1", [F], polarization="Hz")
        options = gfem.SolverOptions(order=3, port_mode_tolerance=1e-12)
        mode = gfem.solve(model, problem, options=options)
        value = gfem.kerr_nonlinearity(model, mode).gamma_nl[0]
        return jnp.real(value) / 1e-3

    p0 = jnp.asarray(1.0)
    assert abs(float(jax.grad(gamma)(p0))) > 0
    # fourth-order difference at step 1e-2: truncation h^4 J^(5)/30 falls as
    # h^4 (measured relative 8.4e-8 for eps_r at 1e-2, 6.8e-6 at 3e-2: slope
    # 3.9; the loss tangent is flat at 2e-9, set by the mode's 1e-12 backward
    # error divided by h); round-off 1.5 * 1e-12 / 1e-2 = 1.5e-10; gate 1e-6,
    # 12x over the largest
    assert_gradient_matches(gamma, p0, [np.array(1.0)], step=1e-2, rel=1e-6)


def test_the_second_harmonic_of_an_hz_line_differentiates_in_the_permittivity(mesh):
    # d_xxx: at this port the normal is x, so E_x is the slope term E_n alone,
    # and sin^3 integrates to 4b/(3 pi): TM1 drives TM1
    d = np.zeros((3, 6))
    d[0, 0] = 20e-12

    def eta(s):
        material = gfem.MaterialField(eps_r=N**2 * s, second_order_nonlinear_tensor=d)
        model = line_model(mesh, material)
        options = gfem.SolverOptions(order=3, port_mode_tolerance=1e-12)
        pump = gfem.solve(
            model, gfem.PortMode("p1", [F], polarization="Hz", mode=2), options=options
        )
        harm = gfem.solve(
            model,
            gfem.PortMode("p1", [2 * F], polarization="Hz", mode=2),
            options=options,
        )
        return gfem.second_harmonic(model, pump, harm).eta_norm[0]

    s0 = jnp.asarray(1.0)
    assert float(eta(s0)) > 0
    # fourth-order difference: truncation h^4 J^(5)/30 falls as h^4 (measured
    # relative error of the gradient 9.0e-3, 6.4e-5, 7.9e-7, 4.9e-8 at steps
    # 1e-1, 3e-2, 1e-2, 5e-3: slope 3.9). The step is 5e-3, where truncation
    # is 5e-8 and round-off 1.5 * 1e-12 / 5e-3 = 3e-10 (the eta carries the
    # mode's backward error twice, pump and harmonic); gate 1e-6, 20x over
    # their sum
    assert_gradient_matches(eta, s0, [np.array(1.0)], step=5e-3, rel=1e-6)


def test_the_second_harmonic_of_an_hz_line_differentiates_in_the_loss_tangent(mesh):
    d = np.zeros((3, 6))
    d[0, 0] = 20e-12

    def eta(s):
        material = gfem.MaterialField(
            eps_r=N**2, tan_delta=1e-2 * s, second_order_nonlinear_tensor=d
        )
        model = line_model(mesh, material)
        options = gfem.SolverOptions(order=3, port_mode_tolerance=1e-12)
        pump = gfem.solve(
            model, gfem.PortMode("p1", [F], polarization="Hz", mode=2), options=options
        )
        harm = gfem.solve(
            model,
            gfem.PortMode("p1", [2 * F], polarization="Hz", mode=2),
            options=options,
        )
        return gfem.second_harmonic(model, pump, harm).eta_norm[0]

    s0 = jnp.asarray(1.0)
    assert abs(float(jax.grad(eta)(s0))) > 0
    # eta is smooth in the loss tangent over a decade: truncation falls as h^4
    # (measured relative error 2.3e-9 at step 3e-1, 4e-11 at 1e-1, where the
    # round-off 1.5 * 1e-12 * 2 / 1e-1 = 3e-11 takes over); gate 1e-8, 250x
    # over the measured value at the step used
    assert_gradient_matches(eta, s0, [np.array(1.0)], step=1e-1, rel=1e-8)


def test_the_jitted_kerr_coefficient_of_an_hz_line_equals_the_eager_one(mesh):
    # the mode is solved outside jit; the overlap is jitted over the nonlinear
    # index, which leaves the permittivity (and so the solved mode) alone
    model = line_model(mesh, gfem.Material(eps_r=N**2, nonlinear_index=N2))
    mode = tm1(model, 3)

    def gamma(n2):
        moved = line_model(mesh, gfem.MaterialField(eps_r=N**2, nonlinear_index=n2))
        return gfem.kerr_nonlinearity(moved, mode).gamma_nl[0]

    n2 = jnp.asarray(1.7 * N2)
    eager = complex(gamma(n2))
    jitted = complex(jax.jit(gamma)(n2))
    assert eager.real > 0
    # eager and jitted run the same sums in another association (XLA fuses and
    # reorders): each of the ~N = 1e3 element and quadrature terms carries a
    # few eps = 2.2e-16 of relative error and the sum is of one sign, so the
    # difference is at most N * eps ~ 2e-13 of the value; gate 1e-11, a factor
    # 50 over that bound, still 1e3 below any wrong-term error
    assert abs(jitted - eager) <= JIT_RTOL * abs(eager)


def test_the_kerr_coefficient_of_an_hz_layer_grid_differentiates_in_the_pixels(
    tmp_path,
):
    mesh = dc.slab_mesh(tmp_path)
    grid = dc.slab_grid(mesh)
    # constant ends (an Hz line takes no law end), the solid absorbs two photons
    void = gfem.Material(eps_r=2.0, nonlinear_index=2.6e-20, two_photon_absorption=0)
    solid = gfem.Material(
        eps_r=12.0, nonlinear_index=6e-18, two_photon_absorption=5e-12
    )
    options = gfem.SolverOptions(order=2, threads=1, port_mode_tolerance=1e-12)

    def gamma(pixels):
        field = dc.grid_field(mesh, void, solid, lambda _g: pixels, "index")
        model = dc.slab_model(field, mesh)
        problem = gfem.PortMode("p1", [dc.SLAB_FREQUENCY], polarization="Hz")
        mode = gfem.solve(model, problem, options=options)
        return gfem.kerr_nonlinearity(model, mode).gamma_nl[0]

    rng = np.random.default_rng(41)
    pixels = jnp.asarray(rng.uniform(0.2, 0.8, grid.shape))
    base = complex(gamma(pixels))
    assert base.real > 0
    assert base.imag > 0

    def objective(p):
        value = gamma(p)
        return jnp.real(value) / base.real + jnp.imag(value) / base.imag

    grad = np.asarray(jax.grad(objective)(pixels))
    assert np.abs(grad).max() > 0
    directions = unit_directions(rng, pixels.shape, 3)
    # a fourth-order difference at h = 2.5e-3 along a unit direction: the
    # truncation h^4 J^(5) / 30 is far below 1e-8 J'; the round-off is the
    # mode's backward error 1e-12 times 1.5 / h, 6e-10 of J, and the quartic
    # overlap carries the field error up to four times: gate 1e-7, a decade
    # over that sum
    assert_gradient_matches(
        objective, pixels, directions, step=2.5e-3, rel=1e-7, grad=grad
    )
