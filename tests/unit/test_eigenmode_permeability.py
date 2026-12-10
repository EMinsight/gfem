"""Eigenmode solves, energy, participation and gradients with a permeability law.

The references:

- a closed PEC box (10 x 8 x 5 mm) filled with eps and a lossless Lorentz mu(omega):
  each cavity cutoff omega_c gives the roots of eps mu(omega) omega^2 =
  omega_c^2, solved by hand on the discrete cutoffs of the same space (a
  vacuum solve of the same box), so the discrete problem's spectrum is exact;
- the same box with a constant ``mu_r`` holding the law's value at a lossless
  mode's frequency;
- the mode energy: in a homogeneous lossless cavity the magnetic energy equals
  the electric one by the virial theorem with mu(omega), so the total
  time-averaged energy is (1/4) eps0 eps int |E|^2 (2 + omega mu' / mu): the
  electric share the solve reports is 1 / (1 + omega mu' / (2 mu)).
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as const
import structured_meshes as sm
from finite_differences import derivative

import gfem
from gfem._eigen import rule as eigen_rule
from gfem._engine import dispersion

GHZ = 1e9
A, B, D = 10.0, 8.0, 5.0  # the box, mm
C_MM = const.c * 1e3  # mm/s
ORDER_3 = gfem.SolverOptions(order=3, eigen_tolerance=1e-12)
EPS = 2.0
LORENTZ = gfem.PermeabilityLaw(
    mu_inf=1.2,
    terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=25 * GHZ, damping=0.0)],
)


def _lorentz(damping):
    return gfem.PermeabilityLaw(
        mu_inf=1.2,
        terms=[
            gfem.Lorentz(delta_eps=0.5, resonance_frequency=25 * GHZ, damping=damping)
        ],
    )


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    """The box at (5, 4, 3) cells (h_max 3.28 mm): eight cutoffs below the band."""
    path = tmp_path_factory.mktemp("box") / "box.msh"
    sm.write_msh22(path, sm.plate(A, B, (("box", D),), (5, 4, 3)))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


@pytest.fixture(scope="module")
def core_box(tmp_path_factory):
    """The box at (6, 5, 3 + 3) cells: a 3 mm "host" under a 2 mm "core"."""
    path = tmp_path_factory.mktemp("core") / "box.msh"
    sm.write_msh22(path, sm.plate(A, B, (("host", 3.0), ("core", 2.0)), (6, 5, 3)))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def filled(mesh, mu_r, eps_r=EPS):
    return gfem.Model(
        mesh,
        materials={
            region: gfem.Material(eps_r=eps_r, mu_r=mu_r) for region in mesh.volumes
        },
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top"), gfem.PEC("side")],
    )


def cored(mesh, mu_r, eps_core=3.0):
    """The core box with ``mu_r`` on "core" (eps ``eps_core``), eps 4 on "host"."""
    return gfem.Model(
        mesh,
        materials={
            "host": gfem.Material(eps_r=4.0),
            "core": gfem.Material(eps_r=eps_core, mu_r=mu_r),
        },
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top"), gfem.PEC("side")],
    )


@pytest.fixture(scope="module")
def discrete(box):
    """The box's discrete cutoffs (Hz) from 10 to 45 GHz (a vacuum solve)."""
    vacuum = gfem.solve(
        filled(box, 1.0, 1.0),
        gfem.Eigenmode(target=30 * GHZ, n_modes=8),
        options=ORDER_3,
    )
    return np.sort(np.real(np.asarray(vacuum.omega))) / (2 * math.pi)


def roots(law, fc, eps=EPS):
    """The frequencies (Hz) with eps mu(f) f^2 = fc^2, lossless Lorentz mu.

    With x = f^2, mu = mu_inf + d f0^2 / (f0^2 - x):
    -eps mu_inf x^2 + (eps (mu_inf + d) f0^2 + fc^2) x - fc^2 f0^2 = 0.
    """
    (term,) = law.terms
    m, d = float(law.mu_inf), float(term.delta_eps)
    f0 = float(term.resonance_frequency)
    x = np.roots([-eps * m, eps * (m + d) * f0**2 + fc**2, -(fc**2) * f0**2])
    return np.sqrt(x.astype(complex))


def nearest_root_error(law, f, discrete):
    """The relative distance from ``f`` to the nearest exact root of the space."""
    candidates = np.concatenate([roots(law, fc) for fc in discrete])
    return float(np.min(np.abs(candidates - f)) / abs(f))


@pytest.fixture
def operators(monkeypatch):
    """The eigen operators the solves build."""
    seen = []
    build = eigen_rule.EigenmodeRule.operator

    def spy(self, op, sigma, **kwargs):
        eop = build(self, op, sigma, **kwargs)
        seen.append(eop)
        return eop

    monkeypatch.setattr(eigen_rule.EigenmodeRule, "operator", spy)
    return seen


# --- the closed form ---------------------------------------------------------------


@pytest.mark.parametrize(
    "target", [12 * GHZ, 32 * GHZ], ids=["lower-branch", "upper-branch"]
)
def test_a_filled_box_resonates_at_the_closed_form_branches(box, discrete, target):
    result = gfem.solve(
        filled(box, LORENTZ), gfem.Eigenmode(target=target, n_modes=4), options=ORDER_3
    )
    f = np.asarray(result.omega) / (2 * math.pi)
    for mode in f:
        # the same discrete problem solved by hand: the nonlinear solve's
        # tolerance (1e-12 backward error) times the cutoffs' conditioning
        assert nearest_root_error(LORENTZ, mode, discrete) < 1e-9, mode
        # lossless: the imaginary part is round-off of the complex solve
        assert abs(mode.imag) < 1e-12 * mode.real


# --- a lossless law is the constant material at the mode's frequency ----------------


def test_a_lossless_law_mode_is_the_constant_materials_at_its_frequency(core_box):
    options = gfem.SolverOptions(order=2, eigen_tolerance=1e-12)
    result = gfem.solve(
        cored(core_box, LORENTZ), gfem.Eigenmode(target=15 * GHZ), options=options
    )
    f = float(np.real(result.omega[0])) / (2 * math.pi)
    mu = complex(LORENTZ(f))
    assert mu.imag == 0
    constant = gfem.solve(
        cored(core_box, mu.real), gfem.Eigenmode(target=f), options=options
    )
    # two different solves of the same discrete problem at f: the eigenvalue
    # is stationary in the residual, so a 1e-12 backward error gives ~1e-12
    np.testing.assert_allclose(
        np.real(constant.omega[0]) / (2 * math.pi), f, rtol=1e-10
    )


# --- the mode energy ---------------------------------------------------------------


@pytest.mark.parametrize("target", [12 * GHZ, 32 * GHZ])
def test_the_electric_share_of_a_homogeneous_cavity_is_the_virial_closed_form(
    box, target
):
    result = gfem.solve(
        filled(box, LORENTZ), gfem.Eigenmode(target=target, n_modes=3), options=ORDER_3
    )
    for omega, share in zip(
        np.asarray(result.omega),
        np.asarray(result.bulk_participation["box"]),
        strict=True,
    ):
        w = omega.real
        mu = complex(LORENTZ(w / (2 * math.pi)))
        slope = dispersion.d_susceptibility(LORENTZ, w)
        expected = 1 / (1 + w * slope.real / (2 * mu.real))
        # same quantity two ways (quadrature of |curl E|^2 against the closed
        # form): the discrete mode satisfies the virial identity to the
        # eigen tolerance, 1e-12 relative, times the energy's condition
        np.testing.assert_allclose(share, expected, rtol=1e-9)
    assert not np.allclose(np.asarray(result.bulk_participation["box"]), 1.0)


def test_the_energy_correction_is_the_by_hand_curl_integral(core_box, operators):
    options = gfem.SolverOptions(order=2, eigen_tolerance=1e-12)
    result = gfem.solve(
        cored(core_box, LORENTZ), gfem.Eigenmode(target=15 * GHZ), options=options
    )
    eop = operators[-1]
    omega = float(np.real(result.omega[0]))
    x = np.asarray(result.e_fields[0].coefficients)
    (piece,) = eop.nonpolynomial
    # int_core |curl E|^2 in file units, from the piece's matrix
    # (A = int curl u . curl v)
    curl = float(np.real(np.conj(x) @ eop._matvec(piece.matrix, x)))
    k = omega * eop.scale / const.c
    slope = dispersion.d_susceptibility(LORENTZ, omega)
    mu = complex(LORENTZ(omega / (2 * math.pi)))
    # Re[-(omega/2) dnu/domega] with nu = 1/mu
    weight = (omega / 2 * slope / mu**2).real
    correction = 0.5 * const.epsilon_0 * eop.scale * weight * curl / k**2
    # the field is scaled to a total energy of 1 J: the electric parts and the
    # correction add up to it (the participation is the electric share)
    shares = sum(float(v[0]) for v in result.bulk_participation.values())
    assert correction > 0.01
    np.testing.assert_allclose(shares + correction, 1.0, rtol=1e-10)


def test_a_constant_permeability_leaves_the_energy_and_shares_alone(box):
    result = gfem.solve(
        filled(box, 1.7), gfem.Eigenmode(target=12 * GHZ, n_modes=2), options=ORDER_3
    )
    np.testing.assert_array_equal(np.asarray(result.bulk_participation["box"]), 1.0)


@pytest.mark.parametrize("damping", [1e-3 * GHZ, 1e-2 * GHZ])
def test_the_quality_factor_of_a_lossy_mu_cavity_follows_the_energy(box, damping):
    law = _lorentz(damping)
    result = gfem.solve(
        filled(box, law), gfem.Eigenmode(target=12 * GHZ, n_modes=1), options=ORDER_3
    )
    omega = complex(result.omega[0])
    share = float(result.bulk_participation["box"][0])
    mu = complex(law(omega.real / (2 * math.pi)))
    # weak loss: Q = omega W / P_loss = (mu' + omega mu'_omega / 2) / |mu''|,
    # i.e. Q * share * |mu''| / mu' = 1. The first-order shift of the root
    # cancels, so the error is second order in mu'' / mu': measured -2.1e-11,
    # -2.1e-9 and -2.1e-7 at dampings 1e-3, 1e-2 and 1e-1 GHz, i.e. 0.23
    # (mu'' / mu')^2 each; the bound keeps a factor 4 over that.
    q = omega.real / (2 * abs(omega.imag))
    ratio = q * share * abs(mu.imag) / mu.real
    assert abs(ratio - 1) < (abs(mu.imag) / mu.real) ** 2


# --- the unresolved band and the energy weight --------------------------------------


@pytest.fixture
def seed_solves(monkeypatch):
    from gfem._eigen.rule import EigenmodeRule

    count = [0]
    original = EigenmodeRule.operator

    def spy(self, op, sigma, **kwargs):
        count[0] += 1
        return original(self, op, sigma, **kwargs)

    monkeypatch.setattr(EigenmodeRule, "operator", spy)
    return count


def test_a_target_in_a_mu_law_band_raises_before_any_assembly(box, seed_solves):
    # 24 GHz, 4 % below the lossless 25 GHz pole: mu = 7.0, eps mu = 14: kh > pi
    with pytest.raises(ValueError, match="unresolved band") as raised:
        gfem.solve(
            filled(box, LORENTZ),
            gfem.Eigenmode(target=24 * GHZ),
            options=gfem.SolverOptions(order=1),
        )
    message = str(raised.value)
    assert "region 'box'" in message
    assert "permeability law" in message
    assert "law.terms[0] (Lorentz" in message
    assert seed_solves[0] == 0


def test_check_band_reads_the_product_of_eps_and_mu(box):
    # eps = 2: at 12 GHz mu = 1.85, k0 sqrt(eps mu) h_max = 0.94 < pi, and the
    # product with a huge constant eps crosses it
    model = filled(box, LORENTZ)
    dispersion.check_band(model, 12 * GHZ, "target")
    with pytest.raises(ValueError, match="unresolved band"):
        dispersion.check_band(filled(box, LORENTZ, eps_r=40.0), 12 * GHZ, "target")


def test_check_energy_refuses_a_nonpositive_magnetic_weight(box):
    # a 20 GHz linewidth on the 25 GHz resonance: at the resonance
    # Re[1/mu + omega mu' / mu^2] = -0.18 (measured), loss dominates the law
    model = filled(box, _lorentz(20 * GHZ))
    with pytest.raises(ValueError, match="magnetic energy weight") as raised:
        dispersion.check_energy(model, 25 * GHZ, "mode 0 at")
    assert "region 'box'" in str(raised.value)
    assert "permeability law" in str(raised.value)
    dispersion.check_energy(model, 5 * GHZ, "mode 0 at")


def test_check_energy_accepts_a_lossless_law_off_its_pole(box):
    dispersion.check_energy(filled(box, LORENTZ), 12 * GHZ, "mode 0 at")


# --- gradients ---------------------------------------------------------------------


def test_omega_differentiates_by_the_mu_law_parameters(core_box):
    law = gfem.PermeabilityLaw(
        mu_inf=1.2,
        terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=40 * GHZ, damping=2e9)],
    )
    leaves, tree = jax.tree.flatten(law)
    options = gfem.SolverOptions(order=1, eigen_tolerance=1e-12)
    problem = gfem.Eigenmode(target=15 * GHZ)

    def objective(t):
        moved = [p * (1 + t[i]) for i, p in enumerate(leaves)]
        scaled = jax.tree.unflatten(tree, moved)
        omega = gfem.solve(cored(core_box, scaled), problem, options=options).omega[0]
        return jnp.real(omega * (1 + 3j)) * 1e-9

    t0 = jnp.zeros(len(leaves))
    grad = np.asarray(jax.grad(objective)(t0))
    assert np.all(grad != 0)
    for i in range(len(leaves)):
        e = np.zeros(len(leaves))
        e[i] = 1.0
        fd = derivative(objective, t0, jnp.asarray(e), 1e-3)
        np.testing.assert_allclose(grad[i], fd, rtol=1e-6)


@pytest.mark.parametrize(
    "read",
    [
        lambda r: r.bulk_participation["core"][0],
        lambda r: jnp.real(r.e_fields[0].coefficients[5]),
    ],
    ids=["bulk_participation", "e_fields"],
)
def test_mode_field_outputs_refuse_a_model_with_a_mu_law(core_box, read):
    def objective(delta):
        law = gfem.PermeabilityLaw(
            mu_inf=1.2,
            terms=[
                gfem.Lorentz(delta_eps=delta, resonance_frequency=40 * GHZ, damping=2e9)
            ],
        )
        return read(gfem.solve(cored(core_box, law), gfem.Eigenmode(target=15 * GHZ)))

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"permeability law of model\.materials\['core'\].*eigenfrequency or Q",
    ):
        jax.make_jaxpr(jax.grad(objective))(0.5)
