"""The exterior scalars of a Floquet face: values and derivatives.

`gfem._floquet_exterior.exterior_scalars` is the one function behind every
per-(order, polarization) number a Floquet face takes from the medium behind
it. Its values are checked against the closed forms of a lossless isotropic
half-space (eta/cos and eta cos impedances, i beta and alpha lambdas), its
`exterior_jvp` against fourth-order differences of the NumPy path, input by
input.
"""

import math
from typing import Any

import numpy as np
import periodic_cases as pc
import pytest

import gfem  # (importing gfem turns on JAX double precision)
from gfem import _floquet as fl
from gfem._floquet_exterior import (
    ETA0,
    exterior_jvp,
    exterior_scalars,
)

UM = 1e-6
K0 = 2 * math.pi / UM
AREA = (0.6 * UM) ** 2
#: |kappa| / k of the orders: normal incidence, propagating (0.4, 0.8), grazing
#: soon (1.3), and evanescent (2.5). The smallest |1 - r^2| is 0.36.
RATIOS = np.array([0.0, 0.4, 0.8, 1.3, 2.5])


def _closed_forms(kappa, k0, eps, mu, area):
    """Lambda, Z, row and load of a lossless isotropic medium, from the textbook forms.

    Written from gamma = i beta (propagating) or alpha (evanescent), not from
    the function under test: lambda_TE = gamma / mu, lambda_TM = -k^2 / (gamma mu),
    Z_TE = eta / cos, Z_TM = eta cos with cos = beta / k, row = sqrt(A / 2Z) / A
    and load = 2 lambda sqrt(2Z / A).
    """
    k = k0 * math.sqrt(eps * mu)
    g2 = kappa**2 - k**2
    prop = g2 < 0
    gamma = np.where(prop, 1j * np.sqrt(np.abs(g2)), np.sqrt(np.abs(g2)))
    lam = np.stack([gamma / mu, -(k**2) / (gamma * mu)], -1)
    cos = np.where(prop, np.sqrt(np.abs(g2)) / k, np.nan)
    eta = ETA0 * math.sqrt(mu / eps)
    z = np.stack([eta / cos, eta * cos], -1)
    row = np.where(prop[..., None], np.sqrt(area / (2 * z)) / area, 0.0)
    load = np.where(prop[..., None], 2 * lam * np.sqrt(2 * z / area), 0.0)
    return lam, z, row, load, prop


@pytest.mark.parametrize(
    ("eps", "mu"), [(1.0, 1.0), (2.25, 1.0), (4.0, 1.3), (11.7, 0.8)]
)
def test_values_equal_the_closed_forms_of_a_lossless_isotropic_medium(eps, mu):
    k = K0 * math.sqrt(eps * mu)
    kappa = (RATIOS * k)[None, :]
    out = exterior_scalars(np, kappa, np.array([K0]), eps, eps, mu, mu, area=AREA)
    lam, z, row, load, prop = _closed_forms(kappa, K0, eps, mu, AREA)
    # A few flops on O(1) scaled values: each quantity is a few ulps (2.2e-16)
    # from its closed form, times the conditioning of gamma^2 = kappa^2 - k^2 of
    # about (kappa^2 + k^2) / |gamma^2| <= 4.6 at these ratios, so about 1e-15;
    # 1e-13 leaves 100x.
    rtol = 1e-13
    np.testing.assert_allclose(out.lam_in, lam, rtol=rtol, atol=0)
    np.testing.assert_allclose(out.z_ref[prop], z[prop], rtol=rtol, atol=0)
    np.testing.assert_allclose(out.row, row, rtol=rtol, atol=0)
    np.testing.assert_allclose(out.load, load, rtol=rtol, atol=0)
    assert np.isnan(out.z_ref[~prop]).all()
    np.testing.assert_array_equal(out.propagating[..., 0], prop)
    np.testing.assert_array_equal(
        out.reads, np.broadcast_to(prop[..., None], out.reads.shape)
    )
    np.testing.assert_allclose(out.robin, math.sqrt(eps / mu), rtol=rtol, atol=0)
    np.testing.assert_array_equal(out.direct, np.ones(out.direct.shape))
    assert not out.infinite.any()
    np.testing.assert_array_equal(out.gamma_s, out.gamma)


def test_dtn_and_wave_impedance_are_the_functions_values():
    # `dtn` and `wave_impedance` take gamma, not kappa: they give the same
    # numbers as the function's, to the round-off of one more flop each.
    eps, mu = 4.0, 1.3
    k = K0 * math.sqrt(eps * mu)
    kappa = (RATIOS * k)[None, :]
    out = exterior_scalars(np, kappa, np.array([K0]), eps, eps, mu, mu, area=AREA)
    for p, pol in enumerate(fl.POLARIZATIONS):
        lam, _ = fl.dtn(out.gamma[..., p], np.array([k])[:, None], mu, pol)
        np.testing.assert_allclose(lam, out.lam_in[..., p], rtol=1e-13, atol=0)
        z = fl.wave_impedance(out.gamma[..., p], np.array([k])[:, None], eps, mu, pol)
        np.testing.assert_allclose(
            z, out.z_ref[..., p].real, rtol=1e-13, atol=0, equal_nan=True
        )


def test_an_order_at_exact_grazing_is_flagged_not_infinite_by_value():
    # kappa = k exactly in the arithmetic of the function: g2 = 0
    kappa = np.array([[K0, 0.5 * K0]])
    out = exterior_scalars(np, kappa, np.array([K0]), 1.0, 1.0, 1.0, 1.0, area=AREA)
    assert out.infinite[0, 0].tolist() == [False, True]
    assert out.lam_in[0, 0, 0] == 0
    assert out.lam_in[0, 0, 1] == complex(np.inf, 0)
    assert not np.isnan(out.lam_in).any()
    assert not out.reads[0, 0].any()
    assert not out.propagating[0, 0].any()
    assert out.row[0, 0].tolist() == [0.0, 0.0]
    assert out.load[0, 0].tolist() == [0.0, 0.0]
    assert np.isnan(out.z_ref[0, 0]).all()


def test_uniaxial_values_follow_the_principal_axis_formulas():
    # gamma_TE^2 = (mu_t / mu_n) kappa^2 - k0^2 eps_t mu_t and
    # gamma_TM^2 = (eps_t / eps_n) kappa^2 - k0^2 eps_t mu_t, each an O(1)
    # expression of two terms: a few ulps, 1e-13 as above.
    et, en, mt, mn = 2.25, 5.0625, 1.3, 0.8
    kappa = np.array([[0.0, 0.9 * K0, 2.0 * K0]])
    out = exterior_scalars(np, kappa, np.array([K0]), et, en, mt, mn, area=AREA)
    g2_te = (mt / mn) * kappa**2 - K0**2 * et * mt
    g2_tm = (et / en) * kappa**2 - K0**2 * et * mt
    np.testing.assert_allclose(out.gamma[..., 0] ** 2, g2_te, rtol=1e-13, atol=0)
    np.testing.assert_allclose(out.gamma[..., 1] ** 2, g2_tm, rtol=1e-13, atol=0)
    np.testing.assert_allclose(
        out.lam_in[..., 0], out.gamma[..., 0] / mt, rtol=1e-13, atol=0
    )
    np.testing.assert_allclose(
        out.lam_in[..., 1], -(K0**2) * et / out.gamma[..., 1], rtol=1e-13, atol=0
    )
    np.testing.assert_allclose(out.robin, math.sqrt(et / mt), rtol=1e-13, atol=0)
    # eps_n = eps_t and mu_n = mu_t is the isotropic medium: both ratios are exactly
    # 1, so the two polarizations share gamma bit for bit (the same operations)
    iso = exterior_scalars(np, kappa, np.array([K0]), et, et, mt, mt, area=AREA)
    np.testing.assert_array_equal(iso.gamma[..., 0], iso.gamma[..., 1])


def test_layers_and_thickness_come_together():
    with pytest.raises(ValueError, match="come together"):
        exterior_scalars(
            np, np.zeros((1, 1)), np.array([K0]), 1, 1, 1, 1, area=AREA, layers=[1.0]
        )


# --- a layered exterior against the Airy form -------------------------------------

#: The frequency whose vacuum wave number is `K0`, Hz.
FREQ = K0 * pc.C0 / (2 * math.pi)


def _airy_side(kt, face, layers, thick, pol):
    """``(S11, S21, S21', rho_s)`` of a stack from `pc.airy`, in its textbook form.

    ``face`` is the face medium's eps, ``layers`` the eps of the layers
    1..N (the last the half-space medium), ``thick`` the lengths t_0..t_{N-1}
    in m. S11 and S21 are those of the stack from the face plane to the
    half-space medium's plane (face layer's rest included); S21' the reverse
    transmission and rho_s the reverse reflection without the face layer's
    rest. The square roots of the power normalization cancel in S21 S21'.
    """
    eps = [face, *layers]
    fwd = [(face, 0.0), *zip(eps[:-1], thick, strict=True), (eps[-1], 0.0)]
    s11, s21 = pc.airy(FREQ, kt, fwd, pol)
    inner = list(zip(eps[1:-1][::-1], thick[1:][::-1], strict=True))
    rho = pc.airy(FREQ, kt, [(eps[-1], 0.0), *inner, (face, 0.0)], pol)[0]
    back = [(eps[-1], 0.0), *inner, (face, thick[0]), (face, 0.0)]
    return s11, s21, pc.airy(FREQ, kt, back, pol)[1], rho


def _layered(kt, face, layers, thick):
    eps = np.array([layers], complex)
    return exterior_scalars(
        np,
        np.array([[kt]]),
        np.array([K0]),
        face,
        face,
        1.0,
        1.0,
        area=AREA,
        layers=(eps, np.ones_like(eps)),
        thickness=np.array(thick),
    )


@pytest.mark.parametrize("pol", ["TE", "TM"])
@pytest.mark.parametrize(
    ("face", "layers", "thick", "ratio"),
    [
        (1.0, [2.25], [0.3 * UM], 0.4),  # a film of the face medium, then a half-space
        (1.0, [2.25, 11.7], [0.0, 0.2 * UM], 0.4),  # t0 = 0, two layers
        (1.0, [4.0, 2.25, 1.0], [0.1 * UM, 0.17 * UM, 0.23 * UM], 0.3),
        (2.25, [1.0, 11.7], [0.2 * UM, 0.05 * UM], 0.6),
        (1.0, [1.0], [0.4 * UM], 0.5),  # the face medium repeated: D = e^{-2 gamma t0}
    ],
)
def test_layered_scalars_equal_the_airy_form(face, layers, thick, ratio, pol):
    """lambda_in, T, D, row and load against the Airy form of the same stack.

    Round-off model: each Airy step multiplies a 2x2 matrix of norm at most
    cosh(alpha d) < 3 for the gaps here, at most 5 steps, in double
    precision: a few 10 eps = 1e-14 relative per value, so 1e-13 relative
    holds with a margin of 10. D is a difference of terms of magnitude below
    3, so its absolute error is under 1e-14 and atol = 1e-13 holds with the
    same margin.
    """
    kt = ratio * K0 * math.sqrt(face)
    s11, s21, s21_rev, rho = _airy_side(kt, face, layers, thick, pol)
    out = _layered(kt, face, layers, thick)
    i = 0 if pol == "TE" else 1
    lam0 = out.lam_face[0, 0, i]
    np.testing.assert_allclose(
        out.lam_in[0, 0, i], lam0 * (1 - s11) / (1 + s11), rtol=1e-13, atol=0
    )
    np.testing.assert_allclose(
        out.direct[0, 0, i], s21 * s21_rev / (1 + s11) - rho, rtol=1e-13, atol=1e-13
    )

    # T^2 = S21^2 y_0 / (y_N (1 + S11)^2): the square has no branch to pick
    def y(eps):
        kz = np.sqrt(complex(K0**2 * eps - kt**2))
        return kz if pol == "TE" else K0**2 * eps / kz

    t_sq = s21**2 * y(face) / y(layers[-1]) / (1 + s11) ** 2
    assert out.reads[0, 0, i]  # the half-space medium propagates in every case here
    y_n = 1 / out.z_ref[0, 0, i]
    t_out = out.row[0, 0, i] * AREA / math.sqrt(AREA * y_n.real / 2)
    np.testing.assert_allclose(t_out**2, t_sq, rtol=1e-13, atol=0)
    lam_n = (
        out.gamma_s[0, 0, i] if i == 0 else -(K0**2) * layers[-1] / out.gamma_s[0, 0, i]
    )
    np.testing.assert_allclose(
        out.load[0, 0, i],
        2 * lam_n * t_out * np.sqrt(2 * out.z_ref[0, 0, i] / AREA),
        rtol=1e-13,
        atol=0,
    )


def test_a_repeated_face_medium_has_the_direct_term_of_its_distance():
    """One layer of the face medium: D = e^{-2 gamma t_0}, its own gamma."""
    kt, t0 = 0.4 * K0, 0.3 * UM
    out = _layered(kt, 1.0, [1.0], [t0])
    gamma = out.gamma[0, 0]
    # exp of a pure phase: 1 ulp of the argument (about 10 for t0 k = 1.9)
    np.testing.assert_allclose(
        out.direct[0, 0], np.exp(-2 * gamma * t0), rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(out.gamma_s[0, 0], gamma, rtol=1e-15, atol=0)


def test_a_layered_exterior_with_a_negligible_stack_is_the_half_space_medium():
    """Thickness 0 and one layer of the face medium: the half-space alone.

    The recursion at t = 0 has Gamma e^0 and returns lambda_N through
    lambda_in = lambda (1 - Gamma)/(1 + Gamma) = L: a few ulps of 1, so 1e-14.
    """
    kappa = np.array([[0.0, 0.4 * K0, 0.8 * K0, 1.3 * K0]])
    plain = exterior_scalars(np, kappa, np.array([K0]), 1, 1, 1, 1, area=AREA)
    behind = exterior_scalars(
        np,
        kappa,
        np.array([K0]),
        1.0,
        1.0,
        1.0,
        1.0,
        area=AREA,
        layers=(np.array([[1.0]], complex), np.array([[1.0]], complex)),
        thickness=np.array([0.0]),
    )
    for name in ("lam_in", "load", "row", "gamma_s"):
        np.testing.assert_allclose(
            getattr(behind, name),
            getattr(plain, name),
            rtol=1e-14,
            atol=0,
            err_msg=name,
        )
    np.testing.assert_allclose(behind.direct, plain.direct, rtol=1e-14, atol=0)


@pytest.mark.parametrize("pol", [0, 1])
def test_a_grazing_interior_layer_is_continuous_with_its_neighbours(pol):
    """An interior layer exactly at grazing is the centre of its neighbours' values.

    lambda_in is even in gamma, so analytic in kappa: the mean of the values
    at kg -+ h differs from the value at kg by h^2 f''/2f (truncation). The
    measured relative gaps are 2e-13 (TE) and 1.3e-11 (TM) at h = 1e-6 k0 and
    grow 100x for 10x h, which is that scaling and rules out an order-h slab
    error. Round-off adds 1e-16 k0^2 / (2 kg h) relative on gamma, below
    1e-10. The tolerance is 10x the larger gap, rounded up: 2e-10.
    """
    eps_mid, t = 4.0, 0.15 * UM
    kg = K0 * math.sqrt(eps_mid)
    h = 1e-6 * K0
    vals = []
    for kt in (kg - h, kg, kg + h):
        out = _layered(kt, 1.0, [eps_mid, 11.7], [0.0, t])
        vals.append(out.lam_in[0, 0, pol])
    mean = 0.5 * (vals[0] + vals[2])
    np.testing.assert_allclose(vals[1], mean, rtol=2e-10, atol=0)


# --- the jvp against fourth-order differences ------------------------------------

#: A generic lossless uniaxial point: eps_t, eps_n, mu_t, mu_n.
FACE = {"eps_t": 2.25, "eps_n": 3.0, "mu_t": 1.3, "mu_n": 0.8}
#: |kappa| / k0 of the orders. The TE light line is at sqrt(eps_t mu_n) = 1.342
#: and the TM one at sqrt(eps_n mu_t) = 1.975, so each order is at least 0.24 k0
#: from both.
KAPPA_OVER_K0 = np.array([0.0, 0.6, 1.1, 1.6, 2.5])
INPUTS = ("kappa", "k0", "eps_t", "eps_n", "mu_t", "mu_n", "area")


def _point():
    return {
        "kappa": (KAPPA_OVER_K0 * K0)[None, :],
        "k0": np.array([K0]),
        **FACE,
        "area": AREA,
    }


def _call(p):
    return exterior_scalars(
        np,
        p["kappa"],
        p["k0"],
        p["eps_t"],
        p["eps_n"],
        p["mu_t"],
        p["mu_n"],
        area=p["area"],
    )


def _scale(name, p):
    """L: the distance of the input to the nearest singularity of the scalars.

    gamma^2 is affine in each input or a ratio, with its zero at the light line
    of an order. The roots, per order of |kappa| > 0:

    - kappa: k0 sqrt(eps_t mu_n) (TE) and k0 sqrt(eps_n mu_t) (TM), capped by
      k0 (the isotropic curvature scale |gamma|^2 / k is twice the distance to
      the light line, but the light lines of a uniaxial medium differ from k);
    - k0: |kappa| / sqrt(eps_t mu_n) (TE) and |kappa| / sqrt(eps_n mu_t) (TM);
    - eps_t: kappa^2 / (k0^2 mu_n) (TE only: the TM gamma^2 is proportional to eps_t);
    - eps_n: kappa^2 / (k0^2 mu_t) (TM only);
    - mu_t: kappa^2 / (k0^2 eps_n) (TM only: the TE gamma^2 is proportional to mu_t);
    - mu_n: kappa^2 / (k0^2 eps_t) (TE only);
    - area: itself, nothing in the function is singular in it.

    Each is also capped by the input's own value (a ratio is singular at 0).
    """
    k0, kap = p["k0"][0], p["kappa"][0]
    kap = kap[kap > 0]
    et, en, mt, mn = (p[x] for x in ("eps_t", "eps_n", "mu_t", "mu_n"))
    if name == "kappa":
        roots = k0 * np.array([math.sqrt(et * mn), math.sqrt(en * mt)])
        return min(k0, float(np.abs(p["kappa"][..., None] - roots).min()))
    if name == "area":
        return p["area"]
    roots = {
        "k0": np.concatenate([kap / math.sqrt(et * mn), kap / math.sqrt(en * mt)]),
        "eps_t": kap**2 / (k0**2 * mn),
        "eps_n": kap**2 / (k0**2 * mt),
        "mu_t": kap**2 / (k0**2 * en),
        "mu_n": kap**2 / (k0**2 * et),
    }[name]
    value = k0 if name == "k0" else p[name]
    return min(value, float(np.abs(roots - value).min()))


def _fourth_order(p, name, h):
    """The fourth-order central difference of every output along one input."""

    def at(s):
        q = dict(p)
        q[name] = p[name] + s * h
        return _call(q)

    f = [at(s) for s in (-2, -1, 1, 2)]
    return {
        field: (8 * (f[2][i] - f[1][i]) - (f[3][i] - f[0][i])) / (12 * h)
        for i, field in enumerate(f[0]._fields)
        if field
        in ("gamma", "gamma_s", "lam_in", "robin", "load", "row", "z_ref", "direct")
    }


@pytest.mark.parametrize("name", INPUTS)
def test_jvp_equals_fourth_order_differences_for_every_input(name):
    p = _point()
    out = _call(p)
    tangents = {x: np.zeros_like(np.asarray(p[x], float)) for x in INPUTS}
    tangents[name] = np.ones_like(tangents[name])
    jvp = exterior_jvp(tuple(p[x] for x in INPUTS), tuple(tangents[x] for x in INPUTS))
    length = _scale(name, p)
    # A fourth-order difference of step h has relative error a t^4 + 1.5 delta / t
    # with t = h / L: the truncation h^4 f^(5) / (30 f') with L the nearest
    # singularity's distance, so a <= about 4 (f ~ gamma^-1 has
    # f^(5) / f' = 118 / d^4 at a square-root singularity at distance d >= L),
    # and delta = 2e-15 (a few ulps of a function of conditioning <= 10). At
    # h = 2e-3 L the model gives 4 * 1.6e-11 + 1.5e-12 = 7e-11, and at h / 2
    # 6e-12 + 3e-12: both far below the 1e-9 gate. Measured on this point at h
    # and h / 2: kappa 3e-11 and 2e-12, k0 4e-11 and 3e-12, the four medium
    # values 3e-11 to 4e-11 and 2e-12, the area 3e-11 and 2e-12: the error falls
    # about 16x with h, so it is truncation, not round-off.
    gate = 1e-9
    worst = {}
    for h in (2e-3 * length, 1e-3 * length):
        fd = _fourth_order(p, name, h)
        for field, value in fd.items():
            got = np.asarray(getattr(jvp, field))
            ref = np.asarray(value)
            if field == "z_ref":  # NaN where the row does not read
                keep = out.reads
            elif field == "lam_in":
                keep = ~out.infinite
            else:
                keep = np.ones(got.shape, bool)
            if got.shape != keep.shape and got.ndim == 1:
                keep = np.ones(got.shape, bool)
            size = np.max(np.abs(got[keep])) if keep.any() else 0.0
            err = np.max(np.abs(got[keep] - ref[keep]))
            if size == 0:
                assert err == 0, (field, h)
                continue
            worst[field, h] = err / size
    assert max(worst.values()) < gate, worst


def test_jvp_is_finite_at_an_order_exactly_at_grazing():
    # the safe-where pattern: the square root of 0 and the TM quotient never see
    # their singular argument, so the masked entry has a finite (zero) tangent
    kappa = np.array([[K0, 0.5 * K0]])
    primals = (kappa, np.array([K0]), 1.0, 1.0, 1.0, 1.0, AREA)
    for i in range(len(primals)):
        tangents = tuple(
            np.ones_like(np.asarray(x, float))
            if j == i
            else np.zeros_like(np.asarray(x, float))
            for j, x in enumerate(primals)
        )
        out = exterior_jvp(primals, tangents)
        for field in out._fields:
            value = np.asarray(getattr(out, field))
            if field == "z_ref":
                value = np.where(np.isnan(value), 0.0, value)
            assert np.isfinite(value).all(), (field, i)


# --- the jvp over an absorbing medium (complex values) ---------------------------

#: Absorbing faces: a silicon-like dielectric (loss in eps), a metal (negative
#: Re eps, no order propagates) and a magnetic loss (complex mu with a real
#: eps); eps_t = eps_n and mu_t = mu_n (isotropic), each with Im k^2 < 0.
LOSSY_FACES = {
    "silicon": (11.7 - 0.5j, 1.0),
    "metal": (-9.8 - 0.3j, 1.0),
    "magnetic": (4.0 + 0.0j, 1.2 - 0.15j),
}
#: |kappa| / k0 of the orders: normal incidence, two inside the silicon's cone
#: (n = 3.42), and two beyond it.
LOSSY_KAPPA = np.array([0.0, 0.7, 2.9, 4.0, 8.5])


def _lossy_point(face):
    eps, mu = LOSSY_FACES[face]
    return {
        "kappa": (LOSSY_KAPPA * K0)[None, :],
        "k0": np.array([K0]),
        "eps": eps,
        "mu": mu,
        "area": AREA,
    }


def _lossy_call(p):
    return exterior_scalars(
        np, p["kappa"], p["k0"], p["eps"], p["eps"], p["mu"], p["mu"], area=p["area"]
    )


def _lossy_scale(name, p, direction=1):
    """L: the distance of the input, in its own plane, to the nearest singularity.

    gamma^2 = kappa^2 - k0^2 eps mu vanishes on the light line of each order,
    which for a complex eps or mu is off the real axis by the loss. In the
    complex plane of each input the roots are

    - kappa: k0 sqrt(eps mu), with the curvature scale |gamma|^2 / |k| of the
      isotropic medium (twice the distance to the root near it), capped by k0;
    - k0: kappa / sqrt(eps mu);
    - eps: kappa^2 / (k0^2 mu); mu: kappa^2 / (k0^2 eps).

    The input moves along the real axis or along i, so the distance to a root
    is the complex modulus. Each is capped by the input's own modulus
    (the quotients are singular at 0); area is not singular.

    The row factor sqrt(Re Y) has an infinite slope where Re Y = 0 (zero loss,
    for an evanescent order), and Re Y of each polarization vanishes at its own
    place along a line of eps or mu. L is capped by the nearest zero of Re Y of
    any (order, polarization) along the line, found on a grid of 40001 points
    over 99% of the cap above, by the sign change of Re Y (the grid step
    5e-5 L is 40x under the 2e-3 L step of the difference).
    """
    k0, kap = p["k0"][0], p["kappa"][0]
    eps, mu = p["eps"], p["mu"]
    kap = kap[kap > 0]
    if name == "kappa":
        k = k0 * np.sqrt(eps * mu)
        g = np.abs(p["kappa"] ** 2 - k**2)
        return min(k0, float((g / abs(k)).min()))
    if name == "area":
        return p["area"]
    roots = {
        "k0": kap / np.sqrt(eps * mu),
        "eps": kap**2 / (k0**2 * mu),
        "mu": kap**2 / (k0**2 * eps),
    }[name]
    value = k0 if name == "k0" else p[name]
    length = min(abs(value), float(np.abs(roots - value).min()))
    if name in ("eps", "mu"):
        s = np.linspace(-0.99 * length, 0.99 * length, 40001)
        q = dict(p)
        q[name] = value + s * direction
        n = len(s)
        out = exterior_scalars(
            np,
            np.repeat(p["kappa"], n, axis=0),
            np.repeat(p["k0"], n),
            q["eps"],
            q["eps"],
            q["mu"],
            q["mu"],
            area=p["area"],
        )
        re_y = (out.lam_in / (1j * ETA0 * K0)).real.reshape(n, -1)
        at = np.flatnonzero((np.diff(np.sign(re_y), axis=0) != 0).any(axis=1))
        if at.size:
            length = min(length, float(np.abs(s[at]).min()))
    return length


def _lossy_fourth_order(p, name, direction, h):
    """The fourth-order central difference of every output along one input."""

    def at(s):
        q = dict(p)
        q[name] = p[name] + s * h * direction
        return _lossy_call(q)

    f = [at(s) for s in (-2, -1, 1, 2)]
    return {
        field: (8 * (f[2][i] - f[1][i]) - (f[3][i] - f[0][i])) / (12 * h)
        for i, field in enumerate(f[0]._fields)
        if field
        in ("gamma", "gamma_s", "lam_in", "robin", "load", "row", "z_ref", "direct")
    }


@pytest.mark.parametrize("face", list(LOSSY_FACES))
@pytest.mark.parametrize(
    ("name", "direction"),
    [
        ("kappa", 1),
        ("k0", 1),
        ("eps", 1),
        ("eps", 1j),
        ("mu", 1),
        ("mu", 1j),
        ("area", 1),
    ],
)
def test_jvp_equals_fourth_order_differences_over_an_absorbing_medium(
    face, name, direction
):
    p = _lossy_point(face)
    out = _lossy_call(p)
    assert not out.infinite.any()
    assert out.reads.all()  # an absorbing medium reads every order
    # the positions in `primals`: eps_t and eps_n move together (isotropic)
    medium = {"kappa": (0,), "k0": (1,), "eps": (2, 3), "mu": (4, 5), "area": (6,)}
    primals = (
        p["kappa"],
        p["k0"],
        p["eps"] + 0j,
        p["eps"] + 0j,
        p["mu"] + 0j,
        p["mu"] + 0j,
        p["area"],
    )
    moved = medium[name]
    tangents = tuple(
        np.full(np.shape(x), direction, dtype=np.asarray(x).dtype)
        if i in moved
        else np.zeros(np.shape(x), dtype=np.asarray(x).dtype)
        for i, x in enumerate(primals)
    )
    jvp = exterior_jvp(primals, tangents)
    length = _lossy_scale(name, p, direction)
    # The model of the real-input test: a fourth-order difference has relative
    # error a t^4 + 1.5 delta / t with t = h / L, a <= about 4 and delta =
    # 2e-15, so 7e-11 at h = 2e-3 L and 9e-12 at h / 2, both under the 1e-9
    # gate; the error must fall by about 16x with h (truncation, not round-off).
    # Measured at h and h / 2 over the 21 cases: at most 2.7e-10 and 1.7e-11
    # (kappa in silicon, whose curvature scale |gamma|^2 / |k| undershoots the
    # nearest singularity by 2x), and 6e-11 and 4e-12 for the others.
    gate = 1e-9
    worst = {}
    for h in (2e-3 * length, 1e-3 * length):
        fd = _lossy_fourth_order(p, name, direction, h)
        for field, value in fd.items():
            got, ref = np.asarray(getattr(jvp, field)), np.asarray(value)
            # a derivative is measured against the scale V / L of a function of
            # size V that varies over L (the Robin weight does not depend on k0:
            # its derivative is round-off, and its error is relative to V / L)
            size = max(
                np.max(np.abs(got)), np.max(np.abs(getattr(out, field))) / length
            )
            err = np.max(np.abs(got - ref))
            worst[field, h] = err / size
    assert max(worst.values()) < gate, worst


@pytest.mark.parametrize("mu", [1.0, 1.2])
@pytest.mark.parametrize("name", ["kappa", "k0", "eps", "mu", "area"])
def test_a_medium_with_zero_loss_in_complex_arrays_has_the_lossless_derivatives(
    name, mu
):
    # The lossless medium held in complex arrays (zero imaginary part) takes the
    # absorbing branch of the function: the Robin weight as gamma_0 / (i k0 mu)
    # and the principal root on the upper cut, in place of sqrt(eps / mu) and a
    # real root. Both are the same algebra on the same operands up to a few
    # roundings, so the values and the jvp agree to round-off, not bit for bit.
    # Measured at most 1.2e-16 relative to the field's largest entry (the Robin
    # weight at mu = 1.2); the bound 1e-12 is the same-solve identity's.
    eps = 11.7
    kappa = (RATIOS * K0 * math.sqrt(eps * mu))[None]
    real = (kappa, np.array([K0]), eps, eps, mu, mu, AREA)
    held = (
        kappa,
        np.array([K0]),
        eps + 0j,
        eps + 0j,
        mu + 0j,
        mu + 0j,
        AREA,
    )
    medium = {"kappa": (0,), "k0": (1,), "eps": (2, 3), "mu": (4, 5), "area": (6,)}
    tangents = tuple(
        np.ones(np.shape(x)) if i in medium[name] else np.zeros(np.shape(x))
        for i, x in enumerate(real)
    )
    want, got = exterior_jvp(real, tangents), exterior_jvp(held, tangents)
    for field in want._fields:
        a, b = np.asarray(getattr(want, field)), np.asarray(getattr(got, field))
        scale = np.max(np.abs(a)) if np.any(a) else 1.0
        assert np.max(np.abs(a - b)) <= 1e-12 * scale, field
    values = exterior_scalars(np, *real[:-1], area=AREA)
    values_held = exterior_scalars(np, *held[:-1], area=AREA)
    np.testing.assert_array_equal(values.reads, values_held.reads)
    for field in ("gamma", "lam_in", "robin", "load", "row", "z_ref"):
        a, b = (
            np.asarray(getattr(values, field)),
            np.asarray(getattr(values_held, field)),
        )
        scale = np.nanmax(np.abs(a)) if np.any(a) else 1.0
        assert np.nanmax(np.abs(a - b)) <= 1e-12 * scale, field


# --- the jvp over an absorbing transverse-isotropic medium -----------------------

#: An absorbing uniaxial point: every principal value complex, each with
#: Im(eps mu) < 0 along both axes (eps_t, eps_n, mu_t, mu_n).
TI_FACE = {
    "eps_t": 4.0 - 0.5j,
    "eps_n": 9.0 - 0.8j,
    "mu_t": 1.3 - 0.1j,
    "mu_n": 0.8 - 0.05j,
}
#: |kappa| / k0 of the orders: normal incidence, inside the TE and TM cones
#: (their lines are about 1.6 k0 and 3.4 k0), between them and beyond both.
TI_KAPPA = np.array([0.0, 0.7, 2.4, 3.9, 8.0])
TI_NAMES = ("kappa", "k0", "eps_t", "eps_n", "mu_t", "mu_n", "area")


def _ti_point():
    return {
        "kappa": (TI_KAPPA * K0)[None, :],
        "k0": np.array([K0]),
        **TI_FACE,
        "area": AREA,
    }


def _ti_call(p):
    return exterior_scalars(
        np,
        p["kappa"],
        p["k0"],
        p["eps_t"],
        p["eps_n"],
        p["mu_t"],
        p["mu_n"],
        area=p["area"],
    )


def _ti_reads(p, name, grid):
    """Re Y of every (order, polarization) with ``name`` moved by ``grid``."""
    n = len(grid)
    q = {x: np.full(n, p[x]) for x in ("eps_t", "eps_n", "mu_t", "mu_n")}
    q["k0"] = np.full(n, p["k0"][0])
    q["kappa"] = np.repeat(p["kappa"], n, axis=0)
    q[name] = q[name] + grid
    out = exterior_scalars(
        np,
        q["kappa"],
        q["k0"],
        q["eps_t"],
        q["eps_n"],
        q["mu_t"],
        q["mu_n"],
        area=p["area"],
    )
    return (out.lam_in / (1j * ETA0 * K0)).real.reshape(n, -1)


def _ti_scale(name, p, direction):
    r"""L: the distance of the input, in its complex line, to the nearest singularity.

    :math:`\gamma_\mathrm{TE}^2=(\mu_t/\mu_n)\kappa^2-k_0^2\varepsilon_t\mu_t` and
    :math:`\gamma_\mathrm{TM}^2=(\varepsilon_t/\varepsilon_n)\kappa^2-
    k_0^2\varepsilon_t\mu_t` vanish, per order of :math:`\kappa>0`, at

    - kappa: the complex light lines :math:`k_0\sqrt{\varepsilon_t\mu_n}` (TE)
      and :math:`k_0\sqrt{\varepsilon_n\mu_t}` (TM), the curvature scale being
      :math:`|\kappa^2-k^2|/|k|` as for an isotropic medium, capped by k0;
    - k0: :math:`\kappa/\sqrt{\varepsilon_t\mu_n}`,
      :math:`\kappa/\sqrt{\varepsilon_n\mu_t}`;
    - eps_n: :math:`\kappa^2/(k_0^2\mu_t)`; mu_n: :math:`\kappa^2/(k_0^2\varepsilon_t)`;
      eps_t: :math:`\kappa^2/(k_0^2\mu_n)`; mu_t: :math:`\kappa^2/(k_0^2\varepsilon_n)`
      (the other polarization's :math:`\gamma^2` is proportional to the input,
      singular at 0 only);
    - area: nothing.

    Each is capped by the input's own modulus. The row factor
    :math:`\sqrt{\mathrm{Re}\,Y}` is singular where :math:`\mathrm{Re}\,Y` of an
    (order, polarization) changes sign: L is capped by the nearest sign change
    on a grid of 40001 points over 99% of the cap (a step of 5e-5 L, 40x under
    the difference's 2e-3 L).
    """
    k0, kap = p["k0"][0], p["kappa"][0]
    kap = kap[kap > 0]
    et, en, mt, mn = (p[x] for x in ("eps_t", "eps_n", "mu_t", "mu_n"))
    if name == "kappa":
        lines = k0 * np.sqrt(np.array([et * mn, en * mt]))
        g = np.abs(p["kappa"][..., None] ** 2 - lines**2) / np.abs(lines)
        return min(k0, float(g.min()))
    if name == "area":
        return p["area"]
    roots = {
        "k0": np.concatenate([kap / np.sqrt(et * mn), kap / np.sqrt(en * mt)]),
        "eps_t": kap**2 / (k0**2 * mn),
        "eps_n": kap**2 / (k0**2 * mt),
        "mu_t": kap**2 / (k0**2 * en),
        "mu_n": kap**2 / (k0**2 * et),
    }[name]
    value = k0 if name == "k0" else p[name]
    length = min(abs(value), float(np.abs(roots - value).min()))
    if name != "k0":
        s = np.linspace(-0.99 * length, 0.99 * length, 40001)
        re_y = _ti_reads(p, name, s * direction)
        at = np.flatnonzero((np.diff(np.sign(re_y), axis=0) != 0).any(axis=1))
        if at.size:
            length = min(length, float(np.abs(s[at]).min()))
    return length


def _ti_fourth_order(p, name, direction, h):
    def at(s):
        q = dict(p)
        q[name] = p[name] + s * h * direction
        return _ti_call(q)

    f = [at(s) for s in (-2, -1, 1, 2)]
    return {
        field: (8 * (f[2][i] - f[1][i]) - (f[3][i] - f[0][i])) / (12 * h)
        for i, field in enumerate(f[0]._fields)
        if field
        in ("gamma", "gamma_s", "lam_in", "robin", "load", "row", "z_ref", "direct")
    }


@pytest.mark.parametrize(
    ("name", "direction"),
    [
        ("kappa", 1),
        ("k0", 1),
        ("eps_t", 1),
        ("eps_t", 1j),
        ("eps_n", 1),
        ("eps_n", 1j),
        ("mu_t", 1),
        ("mu_t", 1j),
        ("mu_n", 1),
        ("mu_n", 1j),
        ("area", 1),
    ],
)
def test_jvp_equals_fourth_order_differences_over_an_absorbing_uniaxial_medium(
    name, direction
):
    p = _ti_point()
    out = _ti_call(p)
    assert not out.infinite.any()
    assert out.reads.all()  # an absorbing medium reads every order
    primals = (
        p["kappa"],
        p["k0"],
        p["eps_t"] + 0j,
        p["eps_n"] + 0j,
        p["mu_t"] + 0j,
        p["mu_n"] + 0j,
        p["area"],
    )
    moved = TI_NAMES.index(name)
    tangents = tuple(
        np.full(np.shape(x), direction, dtype=np.asarray(x).dtype)
        if i == moved
        else np.zeros(np.shape(x), dtype=np.asarray(x).dtype)
        for i, x in enumerate(primals)
    )
    jvp = exterior_jvp(primals, tangents)
    length = _ti_scale(name, p, direction)
    # The model of the isotropic cases: relative error a t^4 + 1.5 delta / t,
    # t = h / L, a <= about 4, delta = 2e-15: 7e-11 at h = 2e-3 L and 9e-12 at
    # h / 2, both under the 1e-9 gate, falling about 16x with h. Measured at h
    # and h / 2 over the 11 cases: 1.2e-10 and 7.5e-12 at most (kappa, whose
    # curvature scale undershoots the nearest singularity), 1.6e-11 and 9e-13
    # for the others.
    gate = 1e-9
    worst = {}
    for h in (2e-3 * length, 1e-3 * length):
        fd = _ti_fourth_order(p, name, direction, h)
        for field, value in fd.items():
            got, ref = np.asarray(getattr(jvp, field)), np.asarray(value)
            # a derivative is measured against V / L, V the size of the
            # function (as for the isotropic absorbing cases)
            size = max(
                np.max(np.abs(got)), np.max(np.abs(getattr(out, field))) / length
            )
            worst[field, h] = np.max(np.abs(got - ref)) / size
    assert max(worst.values()) < gate, worst


# --- the jvp through a layered exterior ------------------------------------------

#: Air as the face medium, a film (eps 4) and glass (eps 2.25) behind it, in m.
#: |kappa| / k0 of the orders: 0 and 0.6 propagate everywhere, 1.1 is evanescent
#: in the air and propagates in the film and the glass (frustrated), 1.7 is
#: evanescent in the air and the glass and propagates in the film (guided or
#: total internal reflection, no order reads), 2.5 is evanescent everywhere.
#: The light lines are at 1, 1.5 and 2, so every order is at least 0.1 k0 from
#: each (the nearest, 1.1 against 1).
STACK_KAPPA = np.array([0.0, 0.6, 1.1, 1.7, 2.5])
STACK_EPS = np.array([[4.0, 2.25]])
STACK_MU = np.ones((1, 2))
STACK_THICK = np.array([0.15 * UM, 0.2 * UM])
STACK_NAMES = ("kappa", "k0", "eps_t", "eps1", "eps2", "mu1", "mu2", "t0", "t1")


def _stack_point():
    return {
        "kappa": (STACK_KAPPA * K0)[None, :],
        "k0": np.array([K0]),
        "eps_t": 1.0,
        "eps": STACK_EPS.copy(),
        "mu": STACK_MU.copy(),
        "thick": STACK_THICK.copy(),
    }


def _stack_call(p):
    return exterior_scalars(
        np,
        p["kappa"],
        p["k0"],
        p["eps_t"],
        p["eps_t"],
        1.0,
        1.0,
        area=AREA,
        layers=(p["eps"], p["mu"]),
        thickness=p["thick"],
    )


def _stack_move(p, name, s):
    """The point moved by ``s`` along one named input (a layer value or a length)."""
    q = {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in p.items()}
    if name in ("kappa", "k0", "eps_t"):
        q[name] = q[name] + s
    elif name.startswith("eps"):
        q["eps"] = q["eps"] + s * np.eye(2)[int(name[3]) - 1][None]
    elif name.startswith("mu"):
        q["mu"] = q["mu"] + s * np.eye(2)[int(name[2]) - 1][None]
    else:
        q["thick"] = q["thick"] + s * np.eye(2)[int(name[1])]
    return q


def _stack_jvp(p, name, direction=1.0):
    kappa, k0 = p["kappa"], p["k0"]
    zero = {
        "kappa": np.zeros_like(kappa),
        "k0": np.zeros_like(k0),
        "eps_t": 0.0,
    }
    d = {**zero}
    d_layers = [np.zeros((1, 2), complex), np.zeros((1, 2), complex)]
    d_thick = np.zeros(2)
    if name in ("kappa", "k0", "eps_t"):
        d[name] = np.ones_like(d[name]) * direction
    elif name.startswith("eps"):
        d_layers[0][0, int(name[3]) - 1] = direction
    elif name.startswith("mu"):
        d_layers[1][0, int(name[2]) - 1] = direction
    else:
        d_thick[int(name[1])] = 1.0
    primals = (kappa, k0, p["eps_t"], p["eps_t"], 1.0, 1.0, AREA)
    tangents = (d["kappa"], d["k0"], d["eps_t"], d["eps_t"], 0.0, 0.0, 0.0)
    return exterior_jvp(
        primals,
        tangents,
        layers=(p["eps"], p["mu"]),
        thickness=p["thick"],
        layer_tangents=(d_layers[0], d_layers[1]),
        thickness_tangent=d_thick,
    )


def _stack_scale(name, p):
    r"""L: the distance of one input of the stack to the nearest singularity.

    Every medium's :math:`\gamma_j^2=\kappa^2-k_0^2\varepsilon_j\mu_j` has its
    zero at a light line, a square-root singularity of the scalars at the
    distance of the input to it:

    - kappa: :math:`k_0\sqrt{\varepsilon_j\mu_j}` of each medium;
    - k0: :math:`\kappa/\sqrt{\varepsilon_j\mu_j}`;
    - eps_j, mu_j: :math:`\kappa^2/(k_0^2\mu_j)` and
      :math:`\kappa^2/(k_0^2\varepsilon_j)`;
    - a length :math:`t_j`: the exponentials :math:`e^{-2\gamma_jt_j}` vary on
      :math:`1/|\gamma_j|` for every medium j (never scaled by the thickness
      itself, which would hide a fast phase); a derivative along it is also
      capped by the thickness (a length is not singular at 0 but is by its
      own size).

    Each is capped by k0 (the curvature scale of the root) for the wave
    numbers and by the input's own value for the quotients.
    """
    k0, kap = p["k0"][0], p["kappa"][0]
    n2 = np.concatenate([[p["eps_t"]], p["eps"][0] * p["mu"][0]])
    if name == "kappa":
        roots = k0 * np.sqrt(n2)
        return min(k0, float(np.abs(kap[:, None] - roots).min()))
    if name == "k0":
        return float(np.abs(k0 - kap[kap > 0, None] / np.sqrt(n2)).min())
    if name.startswith("t"):
        gam = np.sqrt(np.abs(kap[:, None] ** 2 - k0**2 * n2))
        return float(1 / gam.max())
    if name == "eps_t":
        return float(np.abs(p["eps_t"] - kap[kap > 0] ** 2 / k0**2).min())
    j = int(name[-1]) - 1
    value = p["eps"][0, j] if name.startswith("eps") else p["mu"][0, j]
    other = p["mu"][0, j] if name.startswith("eps") else p["eps"][0, j]
    roots = kap[kap > 0] ** 2 / (k0**2 * other)
    return float(min(value, np.abs(roots - value).min()))


def _stack_length(name, p):
    r"""L: `_stack_scale` capped by the distance to the nearest guided-mode pole.

    The stack's :math:`\lambda_\mathrm{in}` has a pole where a mode of the
    stack is guided (a bound mode of the film between the face medium and the
    glass), at a distance in each input that no light line gives. It is found
    by the largest value of :math:`|\lambda_\mathrm{in}|` over a grid of 2001
    points on :math:`\pm L_0` (step :math:`10^{-3}L_0`, a pole sits
    within half a step of the maximum, 0.05% of L_0), taken where it exceeds
    100 times the median over the grid.
    """
    length = _stack_scale(name, p)
    s = np.linspace(-length, length, 2001)
    values = []
    for x in s:
        q = _stack_move(p, name, x)
        values.append(np.abs(_stack_call(q).lam_in[0]))
    values = np.array(values)  # (grid, order, polarization)
    near = length
    for k in np.ndindex(values.shape[1:]):
        v = values[(slice(None), *k)]
        peak = np.flatnonzero((v[1:-1] > v[:-2]) & (v[1:-1] > v[2:]))
        peak = peak[v[peak + 1] > 100 * np.median(v)] + 1
        if peak.size:
            near = min(near, float(np.abs(s[peak]).min()))
    return near


def _stack_fourth_order(p, name, h):
    f = [_stack_call(_stack_move(p, name, s * h)) for s in (-2, -1, 1, 2)]
    return {
        field: (8 * (f[2][i] - f[1][i]) - (f[3][i] - f[0][i])) / (12 * h)
        for i, field in enumerate(f[0]._fields)
        if field in ExteriorTangentFields
    }


ExteriorTangentFields = (
    "gamma",
    "gamma_s",
    "lam_in",
    "robin",
    "load",
    "row",
    "z_ref",
    "direct",
)


@pytest.mark.parametrize("name", STACK_NAMES)
def test_the_layered_jvp_equals_fourth_order_differences(name):
    p = _stack_point()
    out = _stack_call(p)
    assert out.propagating_any.any()
    assert not out.infinite.any()
    jvp = _stack_jvp(p, name)
    length = _stack_length(name, p)
    # A fourth-order central difference of step h has relative error
    # a t^4 + 1.5 delta / t, t = h / L, where L is the distance to the nearest
    # singularity (`_stack_scale`): the truncation is h^4 f^(5) / (30 f'), with
    # a <= 4 at a square-root singularity and the rate of an exponential of a
    # phase gamma t, which the scale 1/|gamma| bounds, and delta = 2e-15 (a few
    # ulps of a quantity of conditioning <= 10 through at most 3 media). At
    # h = 2e-3 L the model gives 4 * 1.6e-11 + 1.5e-12 = 7e-11, and at h / 2
    # 6e-12 + 3e-12, far under the 1e-9 gate; the error must also fall with h
    # (truncation, not round-off). Measured over the nine inputs at h and h / 2:
    # at most 6.4e-11 and 5.8e-12, a fall of 11x to 16x.
    gate = 1e-9
    worst = {}
    for h in (2e-3 * length, 1e-3 * length):
        for field, value in _stack_fourth_order(p, name, h).items():
            got, ref = np.asarray(getattr(jvp, field)), np.asarray(value)
            if field == "z_ref":  # NaN where no row reads
                got, ref = np.where(out.reads, got, 0.0), np.where(out.reads, ref, 0.0)
            size = max(
                np.max(np.abs(got)), np.max(np.abs(getattr(out, field))) / length
            )
            if size == 0:
                continue
            worst[field, h] = np.max(np.abs(got - ref)) / size
    assert max(worst.values()) < gate, worst


#: The film of the stack with a loss: Im eps < 0 is a passive medium.
LOSSY_FILM = 4.0 - 0.4j


def _lossy_stack_point():
    p = _stack_point()
    p["eps"] = np.array([[LOSSY_FILM, 2.25 + 0j]])
    return p


@pytest.mark.parametrize("direction", [1.0, 1j])
@pytest.mark.parametrize("name", ["eps1", "mu1"])
def test_the_jvp_along_a_lossy_layer_equals_fourth_order_differences(name, direction):
    p = _lossy_stack_point()
    out = _stack_call(p)
    jvp = _stack_jvp(p, name, direction)
    # gamma_1^2 = kappa^2 - k0^2 eps mu vanishes at eps = kappa^2 / (k0^2 mu),
    # a real value, at the distance |eps - root| in the complex plane of the
    # input (the loss 0.4 keeps it off the real axis), and the film's mu
    # likewise at kappa^2 / (k0^2 eps); the guided poles of the lossless film
    # (a real value, found as `_stack_length` does on a grid of 2001 points
    # over the lossless film's real axis within L_0 of the real part) are at
    # the complex distance from the lossy value, which is the nearest
    # singularity for eps (a pole at 4.35 against the value 4 - 0.4i). L is the
    # smallest, capped by the value's modulus. The truncation model is the real
    # inputs' one (relative error a t^4 + 1.5 delta / t, a <= 4, delta = 2e-15),
    # about 6e-11 at h = 2e-3 L and 4e-12 at h / 2 (measured at most 6.4e-11
    # and 4.2e-12 over the four cases, a fall of 15x: truncation).
    kap = STACK_KAPPA[STACK_KAPPA > 0]
    value = LOSSY_FILM if name == "eps1" else 1.0
    other = 1.0 if name == "eps1" else LOSSY_FILM
    roots = kap**2 / other
    length = float(min(abs(value), np.abs(roots - value).min()))
    lossless = _stack_point()
    key = "eps" if name == "eps1" else "mu"
    grid = np.linspace(value.real - length, value.real + length, 2001)
    values = []
    for x in grid:
        q: dict[str, Any] = {
            k: np.copy(v) for k, v in lossless.items() if isinstance(v, np.ndarray)
        }
        q["eps_t"] = 1.0
        q[key] = q[key].astype(complex)
        q[key][0, 0] = x
        values.append(np.abs(_stack_call(q).lam_in[0]))
    values = np.array(values)
    for k in np.ndindex(values.shape[1:]):
        v = values[(slice(None), *k)]
        peak = np.flatnonzero((v[1:-1] > v[:-2]) & (v[1:-1] > v[2:]))
        peak = peak[v[peak + 1] > 100 * np.median(v)] + 1
        if peak.size:
            length = min(length, float(np.abs(grid[peak] - value).min()))
    worst = {}
    for h in (2e-3 * length, 1e-3 * length):

        def at(s, h=h):
            q = {
                k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in p.items()
            }
            key = "eps" if name == "eps1" else "mu"
            q[key] = q[key].astype(complex)
            q[key][0, 0] += s * h * direction
            return _stack_call(q)

        f = [at(s) for s in (-2, -1, 1, 2)]
        for i, field in enumerate(f[0]._fields):
            if field not in ExteriorTangentFields:
                continue
            ref = (8 * (f[2][i] - f[1][i]) - (f[3][i] - f[0][i])) / (12 * h)
            got = np.asarray(getattr(jvp, field))
            if field == "z_ref":
                got, ref = np.where(out.reads, got, 0), np.where(out.reads, ref, 0)
            size = max(
                np.max(np.abs(got)), np.max(np.abs(getattr(out, field))) / length
            )
            if size:
                worst[field, h] = np.max(np.abs(got - ref)) / size
    assert max(worst.values()) < 1e-9, worst


@pytest.mark.parametrize("name", ["eps1", "eps2", "mu1", "mu2"])
def test_a_loss_direction_of_a_lossless_layer_is_refused(name):
    # Im(gamma^2) = 0 takes the cut of the root as +0 (`_upper_cut`), which drops
    # the tangent of the loss: the jvp would answer 0 where the derivative along
    # the loss is not zero (next test). The real direction is fine.
    p = _stack_point()
    with pytest.raises(gfem.NonDifferentiableError, match="does not lose"):
        _stack_jvp(p, name, 1j)
    assert np.isfinite(np.asarray(_stack_jvp(p, name, 1.0).lam_in)).all()


def test_the_loss_derivative_a_silent_zero_would_hide_is_not_zero():
    # In the lossy limit the derivative of lambda_in along the film's loss is of
    # the size of the one along its real part (both are of the film's phase):
    # the refused answer, 0, would be wrong by 100% of it.
    p = _lossy_stack_point()
    p["eps"] = np.array([[4.0 - 1e-6j, 2.25 + 0j]])
    real = np.abs(np.asarray(_stack_jvp(p, "eps1", 1.0).lam_in)).max()
    loss = np.abs(np.asarray(_stack_jvp(p, "eps1", 1j).lam_in)).max()
    assert loss > 0.1 * real


def _grazing_table(eps_film):
    """A stub order table: one frequency, one modelled order, a film then the end."""
    import types

    kappa = np.array([[1.0]])
    k0 = np.array([1.0])
    layers = ((np.array([[eps_film, 1.0]]), np.ones((1, 2))), np.array([0.1, 0.2]))
    rows = types.SimpleNamespace(
        gamma=np.array([[1.0]]), orders=[(1, 0)], frequency=np.array([1.0e14])
    )
    face = types.SimpleNamespace(surface="z_min")
    return types.SimpleNamespace(
        layers=layers,
        exterior_inputs=(kappa, k0),
        modelled=np.array([True]),
        rows=rows,
        face=face,
        infinite=np.zeros((1, 1, 2), bool),
    )


def test_a_layer_between_the_face_and_the_end_at_exact_grazing_is_refused():
    # gamma^2 = kappa^2 - k0^2 eps mu is exactly 0 in the film: the forward takes
    # the layer's limit there, which is not the limit of the derivative
    from gfem._engine.floquet_derivatives import _guard_interior_grazing

    _guard_interior_grazing(_grazing_table(1.25))
    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"diffraction order \(1, 0\) is exactly grazing \(gamma = 0\) in layer 0",
    ):
        _guard_interior_grazing(_grazing_table(1.0))
