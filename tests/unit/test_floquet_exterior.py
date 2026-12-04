"""The exterior scalars of a Floquet face: values and derivatives.

`gfem._floquet_exterior.exterior_scalars` is the one function behind every
per-(order, polarization) number a Floquet face takes from the medium behind
it. Its values are checked against the closed forms of a lossless isotropic
half-space (eta/cos and eta cos impedances, i beta and alpha lambdas), its
`exterior_jvp` against fourth-order differences of the NumPy path, input by
input.
"""

import math

import numpy as np
import pytest

import gfem  # noqa: F401  (importing gfem turns on JAX double precision)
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


def test_layers_are_refused_until_the_recursion_exists():
    with pytest.raises(NotImplementedError, match="layered exterior"):
        exterior_scalars(
            np, np.zeros((1, 1)), np.array([K0]), 1, 1, 1, 1, area=AREA, layers=[1.0]
        )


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
