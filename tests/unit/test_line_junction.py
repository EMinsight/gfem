r"""Junction coupling of 2D line port modes (Ez, Hz): exact values, symmetry, gradients.

The exact references are the Bessel modes of the closed bent line
(`bend_cases.LINE_TAU2`). The gates are the measured errors (order 3 on 8
segments, unless stated) times 2 to 10, rounded up to 1, 2 or 5; every
measured error that is a discretization error stays at least 1e3 times the
round-off, so the gates hold on any BLAS and platform.
"""

from __future__ import annotations

import dataclasses

import bend_cases as bc
import finite_differences as fd
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gfem

ORDER = 3
OPTIONS = gfem.SolverOptions(order=ORDER, threads=1)
#: (polarization) -> (frequency, line width in mm)
LINES = {"Ez": (bc.WR90_F, bc.WR90_A), "Hz": (bc.LINE_F, bc.LINE_A)}


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("line_junction")
    return {
        "Ez": bc.line_port_model(root / "ez.msh", bc.WR90_A),
        "Hz": bc.line_port_model(root / "hz.msh", bc.LINE_A),
    }


def _bend(radius, a):
    """The bend of radius ``radius`` (m) about the line's centre, ``a`` in mm."""
    return gfem.Bend(radius, outward="+x", at=(a / 2e3, 0.0, 0.0))


def _mode(model, pol, radius=None, *, frequency=None, mode=1):
    f, a = LINES[pol]
    problem = gfem.PortMode(
        "p1",
        (f if frequency is None else frequency,),
        bend=None if radius is None else _bend(radius, a),
        polarization=pol,
        mode=mode,
    )
    return gfem.solve(model, problem, options=OPTIONS)


@pytest.fixture(scope="module")
def solved(models):
    """``(pol, radius in mm)`` -> the straight mode and the bent one."""
    out = {}
    for pol, radius in bc.LINE_TAU2:
        out[pol, radius] = (
            _mode(models[pol], pol),
            _mode(models[pol], pol, radius * 1e-3),
        )
    return out


# measured relative errors of tau^2 against the exact value, gate = 2x rounded up
_GATE = {
    ("Ez", 20.0): 5e-7,  # measured 1.4e-7
    ("Ez", 30.0): 1e-7,  # 3.6e-8
    ("Ez", 60.0): 2e-8,  # 5.7e-9
    ("Hz", 10.0): 5e-8,  # 1.3e-8
    ("Hz", 20.0): 2e-9,  # 6.5e-10
    ("Hz", 40.0): 1e-10,  # 3.5e-11
}


@pytest.mark.parametrize(("pol", "radius"), sorted(bc.LINE_TAU2))
def test_the_coupling_matches_the_exact_bessel_modes(models, solved, pol, radius):
    straight, bent = solved[pol, radius]
    got = complex(gfem.junction_coupling(models[pol], straight, bent)[0])
    ref = bc.LINE_TAU2[pol, radius]
    assert abs(got - ref) <= _GATE[pol, radius] * ref
    # a closed lossless line has real modes: the imaginary part is round-off
    assert abs(got.imag) <= 1e-12


@pytest.mark.parametrize(("pol", "radius"), [("Ez", 30.0), ("Hz", 10.0)])
def test_the_coupling_is_symmetric(models, solved, pol, radius):
    straight, bent = solved[pol, radius]
    ab = gfem.junction_coupling(models[pol], straight, bent)
    ba = gfem.junction_coupling(models[pol], bent, straight)
    # the two orders sum the same four integrals in another order: a few
    # rounding errors of the sums (measured 4e-16); 1e-13 is ~1e3 eps
    np.testing.assert_allclose(ab, ba, rtol=1e-13)


@pytest.mark.parametrize(("pol", "radius"), [("Ez", 30.0), ("Hz", 10.0)])
def test_a_mode_with_itself_couples_with_one(models, solved, pol, radius):
    for mode in solved[pol, radius]:
        # numerator and denominator are the same integrals; measured 3e-16
        np.testing.assert_allclose(
            gfem.junction_coupling(models[pol], mode, mode), 1.0, rtol=1e-12
        )


def test_two_straight_modes_of_different_order_do_not_couple(models):
    f = 16e9  # TE10 and TE20 both propagate in the 22.86 mm line
    first = _mode(models["Ez"], "Ez", frequency=f)
    second = _mode(models["Ez"], "Ez", frequency=f, mode=2)
    # even and odd about the line's centre on a symmetric mesh: each integral
    # vanishes to round-off ~1e-16 and tau^2 is their square (measured 3e-32)
    assert abs(gfem.junction_coupling(models["Ez"], first, second)[0]) <= 1e-12


def test_a_very_large_radius_is_the_straight_mode(models):
    pol = "Ez"
    far = _mode(models[pol], pol, 1e6 * bc.WR90_A * 1e-3)
    straight = _mode(models[pol], pol)
    # the metric differs from 1 by a/R = 1e-6, so 1 - tau^2 is second order in
    # the difference of the modes, ~1e-12 (measured 7.5e-15); the eigen-solve
    # error 1e-10 enters squared
    np.testing.assert_allclose(
        gfem.junction_coupling(models[pol], straight, far), 1.0, rtol=1e-10
    )


# --- refusals ----------------------------------------------------------------------


def test_an_ez_mode_with_an_hz_mode_is_refused_by_name(models):
    ez = _mode(models["Ez"], "Ez")
    hz = _mode(models["Ez"], "Hz", frequency=bc.WR90_F)
    with pytest.raises(ValueError, match="Ez line port and the other an Hz"):
        gfem.junction_coupling(models["Ez"], ez, hz)


def test_a_density_blend_beside_an_ez_line_is_refused(models):
    # the Ez pairing reads 1/mu_r; a blend's permeability is not read here
    model = models["Ez"]
    straight = _mode(model, "Ez")
    bent = _mode(model, "Ez", 30e-3)
    n = len(model.mesh.elements("left"))
    # constant ends collapse to a plain field; a law end keeps the blend
    law = gfem.PermittivityLaw(
        eps_inf=2.0,
        terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=3e11, damping=1e10)],
    )
    blend = gfem.MaterialField.interpolate(
        jnp.full(n, 0.5), gfem.Material(eps_r=law), gfem.Material(eps_r=1.0)
    )
    blended = model.replace(materials=model.materials | {"left": blend})
    with pytest.raises(
        NotImplementedError, match=r"region 'left' beside the Ez line port"
    ):
        gfem.junction_coupling(blended, straight, bent)


def test_modes_of_two_ports_are_refused(models):
    ez = _mode(models["Ez"], "Ez")
    other = dataclasses.replace(ez, port="p2")
    with pytest.raises(ValueError, match="one port"):
        gfem.junction_coupling(models["Ez"], ez, other)


def test_the_node_coordinates_are_not_differentiable(models):
    model = models["Ez"]
    nodes = np.array(model.mesh.imported_nodes)

    def objective(scale):
        mesh = jax.tree.unflatten(
            jax.tree.structure(model.mesh), [jnp.asarray(nodes) * scale]
        )
        moved = model.replace(mesh=mesh)
        mode = gfem.solve(
            moved, gfem.PortMode("p1", (bc.WR90_F,), polarization="Ez"), options=OPTIONS
        )
        return jnp.abs(gfem.junction_coupling(moved, mode, mode)[0])

    with pytest.raises(gfem.NonDifferentiableError, match="junction_coupling"):
        jax.grad(objective)(1.0)


def test_a_traced_arc_point_is_refused(models):
    model = models["Ez"]
    straight = _mode(model, "Ez")

    def objective(x):
        bend = gfem.Bend(30e-3, outward="+x", at=(x, 0.0, 0.0))
        mode = gfem.solve(
            model,
            gfem.PortMode("p1", (bc.WR90_F,), bend=bend, polarization="Ez"),
            options=OPTIONS,
        )
        return jnp.abs(gfem.junction_coupling(model, straight, mode)[0])

    with pytest.raises(gfem.NonDifferentiableError, match=r"Bend\.at"):
        jax.grad(objective)(bc.WR90_A / 2e3)


# --- gradients and jit -------------------------------------------------------------


def _tau(model, pol, fixed, radius):
    mode = _mode(model, pol, radius)
    return jnp.real(gfem.junction_coupling(model, fixed, mode)[0])


@pytest.mark.parametrize(("pol", "radius"), [("Ez", 30e-3), ("Hz", 10e-3)])
@pytest.mark.parametrize("partner", ["straight", "bent"])
def test_the_radius_gradient_matches_differences(models, pol, radius, partner):
    model, a = models[pol], LINES[pol][1]
    fixed = _mode(model, pol, None if partner == "straight" else 1.5 * radius)
    rho = radius - a / 2e3
    # fourth-order central difference, step 1e-3 rho: truncation (h/rho)^4 ~
    # 1e-12, round-off 1.5 delta / h ~ 1e-10 for a relative solve noise
    # delta ~ 1e-13 of the eigen-solve (measured 2e-11 to 2.6e-10); gate 2e-9
    fd.assert_gradient_matches(
        lambda r: _tau(model, pol, fixed, r),
        jnp.asarray(radius),
        [1.0],
        step=1e-3 * rho,
        rel=2e-9,
    )


def _shapes(model):
    n = {r: len(model.mesh.elements(r)) for r in ("left", "right")}
    return n, {r: jnp.linspace(0.6, 1.4, k) for r, k in n.items()}


def test_the_permittivity_gradient_of_an_hz_line_matches_differences(models):
    # the weight 1/eps_r(omega) enters the pairing explicitly, beside the solves
    model = models["Ez"]
    n, shape = _shapes(model)

    def objective(p):
        materials = {
            r: gfem.MaterialField(
                eps_r=1.0 + p * shape[r], tan_delta=jnp.full(n[r], 0.02)
            )
            for r in n
        }
        moved = model.replace(materials=materials)
        straight = _mode(moved, "Hz", frequency=bc.WR90_F)
        bent = _mode(moved, "Hz", 30e-3, frequency=bc.WR90_F)
        return jnp.real(gfem.junction_coupling(moved, straight, bent)[0])

    # fourth-order difference at step 5e-3: truncation falls as h^4 (measured
    # 1.9e-8 of J' at 1e-2, 1.5e-6 at 3e-2: slope 4), so 1.2e-9 here; round-off
    # 1.5 delta |J| / h ~ 3e-11 of J' for delta = 1e-13; gate 1e-8
    fd.assert_gradient_matches(objective, jnp.asarray(0.5), [1.0], step=5e-3, rel=1e-8)


def test_the_permeability_gradient_of_an_ez_line_matches_differences(models):
    model = models["Ez"]
    n, shape = _shapes(model)

    def objective(p):
        materials = {
            r: gfem.MaterialField(mu_r=1.0 + p * shape[r], eps_r=jnp.ones(n[r]))
            for r in n
        }
        moved = model.replace(materials=materials)
        straight = _mode(moved, "Ez")
        bent = _mode(moved, "Ez", 30e-3)
        return jnp.real(gfem.junction_coupling(moved, straight, bent)[0])

    # step 1e-2: truncation measured 2.6e-9 of J' (slope 4 in h), round-off
    # ~3e-13; gate 1e-8
    fd.assert_gradient_matches(objective, jnp.asarray(0.3), [1.0], step=1e-2, rel=1e-8)


@pytest.mark.parametrize(("pol", "radius"), [("Ez", 30e-3), ("Hz", 10e-3)])
def test_jit_equals_eager(models, pol, radius):
    model = models[pol]
    straight = _mode(model, pol)

    def objective(r):
        return _tau(model, pol, straight, r)

    r0 = jnp.asarray(radius)
    # the same host solves and the same integrals run either way; only XLA's
    # fusion reorders sums (measured 3e-15): ~1e4 eps_mach
    np.testing.assert_allclose(jax.jit(objective)(r0), objective(r0), rtol=1e-11)
    np.testing.assert_allclose(
        jax.jit(jax.grad(objective))(r0), jax.grad(objective)(r0), rtol=1e-11
    )
