r"""Kept Floquet orders: a port that reads and excites its order as a pseudo-wave.

A `gfem.FloquetPort` with ``allow_evanescent=True`` reads
:math:`\sqrt{AY/2}/A` and is fed with :math:`2\lambda/\sqrt{AY/2}` on the
principal root, so its direct term is 1 and S is reciprocal, also where the
order is evanescent or the medium absorbs. The exterior function, the uniform
cells (a pseudo-wave crosses a uniform slab as :math:`e^{-\gamma h}`),
Bloch reciprocity, the face's DtN, the builder keyword, the refusals, the
Bloch-vector derivative and the file round trips are checked here, at p = 2 on
`flat_cell_mesh` cells.
"""

import dataclasses
import json
import math
import re
import types

import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest

import gfem
from gfem import _floquet
from gfem import diffraction as dif
from gfem._boundaries import check_port_offsets
from gfem._diffraction.outputs import circular_power, power_mask
from gfem._engine.floquet_ports import check_excitable
from gfem._floquet_exterior import exterior_jvp, exterior_scalars
from gfem._text import hertz

UM = pc.UM
F0 = pc.C0 / UM
K0 = 2 * math.pi * F0 / pc.C0
EPS = np.finfo(float).eps
#: Two threads, the direct solver: one factorization per frequency.
OPTIONS = gfem.SolverOptions(order=2, threads=2, linear_solver="direct")
#: Down to 1e-6 the glass/air cell below models its first lateral orders.
WIDE = dataclasses.replace(OPTIONS, floquet_order_tolerance=1e-6)
PERIODIC = [gfem.Periodic(("x_min", "x_max")), gfem.Periodic(("y_min", "y_max"))]


def _kept(name, surface, order=(0, 0), pol="TE"):
    return gfem.FloquetPort(
        name, surface, order=order, polarization=pol, allow_evanescent=True
    )


def _model(mesh, materials, ports, **extra):
    return gfem.Model(
        mesh, materials=materials, boundaries=PERIODIC, ports=ports, **extra
    )


# --- exterior_scalars: the mask ----------------------------------------------------


def _exterior_arguments():
    # |kappa| / k0 of the orders: normal, propagating, exactly grazing, evanescent
    kappa = (np.array([0.0, 0.4, 0.8, 1.0, 1.3, 2.5]) * K0)[None, :]
    return kappa, np.array([K0]), 1.0, 1.0, 1.0, 1.0, (0.6 * UM) ** 2


@pytest.mark.parametrize("xp", [np, jnp], ids=["numpy", "jax"])
def test_no_mask_and_an_all_false_mask_give_the_same_arrays_bit_for_bit(xp):
    # one code path: the mask only selects where a kept value is chosen
    *args, area = _exterior_arguments()
    kappa, k0, *medium = args
    plain = exterior_scalars(xp, kappa, k0, *medium, area=area)
    off = exterior_scalars(
        xp, kappa, k0, *medium, area=area, kept=np.zeros((kappa.shape[1], 2), bool)
    )
    for a, b in zip(plain, off, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("eps", [1.0, 2.25])
def test_kept_lossless_propagating_values_equal_the_plain_ones_to_round_off(eps):
    kappa, k0, _, _, mu, _, area = _exterior_arguments()
    plain = exterior_scalars(np, kappa, k0, eps, eps, mu, mu, area=area)
    mask = np.ones((kappa.shape[1], 2), bool)
    kept = exterior_scalars(np, kappa, k0, eps, eps, mu, mu, area=area, kept=mask)
    on = plain.propagating & plain.reads
    assert on.sum() > 4
    # A complex square root of a real positive argument against a real one, and
    # 2 lambda / sqrt(A Y / 2) against 2 lambda sqrt(2 Z / A): each is the
    # same few correctly rounded operations (one division, one square root, a
    # product of 2-3 factors) on different operands, so at most about 4 ulp
    # (ulp = EPS); 8 EPS is twice that bound.
    rtol = 8 * EPS
    for field in ("row", "load", "z_ref"):
        got = np.asarray(getattr(kept, field))[on]
        want = np.asarray(getattr(plain, field))[on]
        np.testing.assert_allclose(got, want, rtol=rtol, atol=0)
    np.testing.assert_array_equal(kept.direct, plain.direct)


def test_a_kept_evanescent_entry_is_the_reciprocal_pseudo_wave():
    kappa, k0, _, _, _, _, area = _exterior_arguments()
    mask = np.ones((kappa.shape[1], 2), bool)
    out = exterior_scalars(np, kappa, k0, 1.0, 1.0, 1.0, 1.0, area=area, kept=mask)
    ev = ~out.propagating & out.reads
    assert ev.sum() == 4  # the 1.3 k0 and 2.5 k0 orders, both polarizations
    # r e / (2 lambda) = 1 / A: the direct term of an unobstructed cell is 1
    lam = np.asarray(out.lam_in)[ev]
    got = np.asarray(out.row)[ev] * np.asarray(out.load)[ev] / (2 * lam) * area
    np.testing.assert_allclose(got, 1.0, rtol=8 * EPS, atol=0)
    # no real reference impedance off lossless propagation
    assert np.isnan(np.asarray(out.z_ref)[ev]).all()
    # exact grazing (kappa = k0): TE and TM do not read
    graze = np.asarray(out.gamma) == 0
    assert graze.sum() == 2
    assert not np.asarray(out.reads)[graze].any()
    np.testing.assert_array_equal(np.asarray(out.row)[graze], 0)


def test_the_mask_goes_through_the_jvp_without_a_nan():
    kappa, k0, _, _, _, _, area = _exterior_arguments()
    mask = np.ones((kappa.shape[1], 2), bool)
    primals = (kappa, k0, 1.0, 1.0, 1.0, 1.0, area)
    tangents = (np.ones_like(kappa) * K0, np.zeros(1), 0.0, 0.0, 0.0, 0.0, 0.0)
    out = exterior_jvp(primals, tangents, kept=mask)
    ok = ~(
        np.asarray(exterior_scalars(np, *primals[:-1], area=area, kept=mask).gamma) == 0
    )
    # off exact grazing, the pseudo-wave's row and load are analytic
    assert np.isfinite(np.asarray(out.row)[ok]).all()
    assert np.isfinite(np.asarray(out.load)[ok]).all()


# --- the uniform cells --------------------------------------------------------------


@pytest.fixture(scope="module")
def air_mesh(tmp_path_factory):
    return pc.flat_cell_mesh(tmp_path_factory.mktemp("air"), [("air", 0.3, 6)], 3)


HEIGHT = 0.3 * UM
SIDES = (("T", "z_max"), ("B", "z_min"))
FOUR = [_kept(f"{s}_{p}", face, pol=p) for s, face in SIDES for p in ("TE", "TM")]
LOSSY = gfem.Material(eps_r=2.0, tan_delta=0.1)

#: The measured errors of the 0.3 um cell on `air_mesh` (6 x 3 x 3 lateral,
#: p = 2, max over TE and TM of |S11| and |S21 - exp(-gamma h)|):
#:   lossless, |k_t| = 1.2 k0:  7.4e-5   lossless, normal incidence: 9.4e-6
#:   lossy,    |k_t| = 1.6 k0:  2.2e-4   lossy,    normal incidence: 1.8e-5
#: The error is the discretization's (a Floquet face reads a mode the FEM
#: space resolves to a few 1e-5 at this mesh); the gate is four times the
#: measurement, no closed form of the FEM constant exists. Round-off is 1e-12.
UNIFORM_CELLS = {
    "lossless-evanescent": (gfem.Material(), 1.2, 3.0e-4),
    "lossless-normal": (gfem.Material(), 0.0, 4.0e-5),
    "lossy-evanescent": (LOSSY, 1.6, 9.0e-4),
    "lossy-normal": (LOSSY, 0.0, 8.0e-5),
}


@pytest.mark.parametrize("case", list(UNIFORM_CELLS))
def test_a_kept_pair_crosses_a_uniform_cell_as_exp_minus_gamma_h(air_mesh, case):
    material, ratio, gate = UNIFORM_CELLS[case]
    model = _model(air_mesh, {"air": material}, FOUR)
    kt = (ratio * K0, 0.0, 0.0)
    result = gfem.solve(model, gfem.Driven([F0], wave_vector=kt), options=OPTIONS)
    s = np.asarray(result.s.values)[0]
    names = result.s.ports
    eps = complex(material.eps_r) * (1 - 1j * (material.tan_delta or 0.0))
    for pol in ("TE", "TM"):
        i, j = names.index(f"T_{pol}"), names.index(f"B_{pol}")
        gamma = np.asarray(result.diffraction_orders[f"T_{pol}"].gamma)[0]
        # gamma = sqrt(kappa^2 - k0^2 eps) of the isotropic medium
        np.testing.assert_allclose(
            gamma, np.sqrt((ratio * K0) ** 2 - K0**2 * eps + 0j), rtol=1e-12
        )
        assert abs(s[i, i]) <= gate
        assert abs(s[j, j]) <= gate
        assert abs(s[j, i] - np.exp(-gamma * HEIGHT)) <= gate
        assert abs(s[i, j] - np.exp(-gamma * HEIGHT)) <= gate
    # the pseudo-wave is evanescent where it should be, and reads there
    order = result.diffraction_orders["T_TE"]
    assert bool(np.asarray(order.propagating)[0]) == (ratio == 0.0)
    assert bool(np.asarray(order.propagating)[0]) == (ratio**2 < complex(eps).real)
    assert order.allow_evanescent
    assert bool(np.asarray(order.reads)[0])


# --- Bloch reciprocity, and the face's DtN -------------------------------------------


@pytest.fixture(scope="module")
def glass_mesh(tmp_path_factory):
    layers = [("glass", 0.2, 4), ("air", 0.2, 4)]
    return pc.flat_cell_mesh(tmp_path_factory.mktemp("glass"), layers, 3)


GLASS = {"glass": gfem.Material(eps_r=2.25), "air": gfem.Material()}
#: |k_t| = 1.2 k0, conical: propagating in the glass, evanescent in the air.
KT = (0.9 * K0, 0.8 * K0, 0.0)


@pytest.fixture(scope="module")
def glass_bare(glass_mesh):
    return _model(glass_mesh, GLASS, [])


def _kept_ports(bare, wave_vector):
    return [
        port
        for surface in ("z_max", "z_min")
        for port in dif.floquet_ports(
            bare,
            surface,
            F0,
            wave_vector=wave_vector,
            options=WIDE,
            allow_evanescent=True,
        )
    ]


def _solve(bare, ports, wave_vector):
    return gfem.solve(
        bare.replace(ports=ports),
        gfem.Driven([F0], wave_vector=wave_vector),
        options=WIDE,
    )


@pytest.fixture(scope="module")
def plus(glass_bare):
    ports = _kept_ports(glass_bare, KT)
    return ports, _solve(glass_bare, ports, KT)


def _mirror(name):
    """The port of the opposite order: same face and polarization, (-m, -n)."""
    face, m, n, pol = re.fullmatch(r"(\w+) \((-?\d+), (-?\d+)\) (TE|TM)", name).groups()
    return f"{face} ({-int(m)}, {-int(n)}) {pol}"


def test_the_full_s_obeys_bloch_reciprocity_with_kept_evanescent_ports(
    glass_bare, plus
):
    # S_{p<-q}(k) = sigma_p sigma_q S_{-q<--p}(-k), sigma = -1 off kappa = 0
    _ports, first = plus
    minus_k = tuple(-c for c in KT)
    mirrored_ports = _kept_ports(glass_bare, minus_k)
    second = _solve(glass_bare, mirrored_ports, minus_k)
    names = first.s.ports
    assert {_mirror(n) for n in names} == set(second.s.ports)
    # the set holds orders that do not propagate in the air, and ports of both
    evanescent = [
        n
        for n in names
        if not np.asarray(first.diffraction_orders[n].propagating).any()
    ]
    assert len(evanescent) >= 4
    s_plus = np.asarray(first.s.values)[0]
    s_minus = np.asarray(second.s.values)[0]
    at = {n: i for i, n in enumerate(second.s.ports)}

    def zero(name):
        return not np.any(np.asarray(first.diffraction_orders[name].wave_vector))

    sigma = np.array([1.0 if zero(n) else -1.0 for n in names])
    mirrored = np.array(
        [[s_minus[at[_mirror(q)], at[_mirror(p)]] for q in names] for p in names]
    )
    scale = max(1.0, float(np.abs(s_plus).max()))
    # S(+k) and S(-k) come from two different matrices, hence two different
    # factorizations: each S entry carries kappa eps of relative error, kappa
    # the condition of the operator (at most about 1e3 on this mesh: the
    # element is lambda/10 and the shifted curl-curl operator conditions as
    # (lambda/h)^2 times a few), so the two differ by 2 kappa eps, times 2 for
    # the growth of the elimination: 4 kappa eps = 9e-13 < 1e-12, relative to
    # the largest entry, which a pseudo-wave can push above 1. Measured 3e-15
    # (14 eps) on one BLAS; the gate leaves for others the factor that their
    # summation orders can use.
    atol = 1e-12 * scale
    assert np.abs(s_plus).max() > 0.1
    np.testing.assert_allclose(
        s_plus, sigma[:, None] * sigma[None, :] * mirrored, rtol=0, atol=atol
    )


def test_a_face_models_every_order_whatever_ports_are_declared(glass_bare, plus):
    # The (0, 0) entries with kept ports on the whole modelled set equal those
    # with the (0, 0) pair alone: the DtN is built from the modelled orders.
    ports, full = plus
    reversed_solve = _solve(glass_bare, ports[::-1], KT)
    pair = [p for p in ports if p.order == (0, 0)]
    assert 0 < len(pair) < len(ports)
    only = _solve(glass_bare, pair, KT)
    names = [p.name for p in pair]

    def block(result):
        index = [result.s.ports.index(n) for n in names]
        return np.asarray(result.s.values)[0][np.ix_(index, index)]

    scale = float(np.abs(np.asarray(full.s.values)).max())
    # Gate: 4 times the difference between two solves of the full set with the
    # port list reversed (a different column order of the same factorization),
    # plus 64 EPS max|S|, the factorization round-off that the difference can
    # itself be below.
    gate = 4 * np.abs(block(full) - block(reversed_solve)).max() + 64 * EPS * scale
    assert np.abs(block(full) - block(only)).max() <= gate


def test_the_builder_declares_the_modelled_set_in_te_then_tm(glass_bare, plus):
    ports, result = plus
    plain = dif.floquet_ports(glass_bare, "z_max", F0, wave_vector=KT, options=WIDE)
    mine = [p for p in ports if p.surface == "z_max"]
    assert all(p.allow_evanescent for p in ports)
    assert len(mine) > len(plain)
    # TE then TM per order, orders in the solver's order
    orders = [p.order for p in mine[::2]]
    assert orders == list(_floquet.sort_orders(orders))
    assert [p.polarization for p in mine] == ["TE", "TM"] * len(orders)
    assert [p.order for p in mine[1::2]] == orders
    modelled = dict(result.modelled_orders)
    assert set(orders) == set(modelled["z_max"])
    assert {p.order for p in ports if p.surface == "z_min"} == set(modelled["z_min"])


# --- refusals -----------------------------------------------------------------------


def test_a_nonzero_offset_is_refused_at_construction_and_by_the_check():
    with pytest.raises(
        ValueError, match="allow_evanescent does not combine with an offset"
    ):
        gfem.FloquetPort(
            "p", "z_max", polarization="TE", allow_evanescent=True, offset=1e-9
        )
    port = _kept("p", "z_max")
    object.__setattr__(port, "offset", 1e-9)  # past the constructor
    with pytest.raises(
        ValueError, match="allow_evanescent does not combine with an offset"
    ):
        check_port_offsets(types.SimpleNamespace(ports=[port]))


def test_a_traced_offset_is_refused_at_construction_and_by_the_check():
    def construct(offset):
        gfem.FloquetPort(
            "p", "z_max", polarization="TE", allow_evanescent=True, offset=offset
        )
        return offset

    with pytest.raises(gfem.NonDifferentiableError, match="traced offset"):
        jax.jit(construct)(1e-9)

    def check(offset):
        port = _kept("p", "z_max")
        object.__setattr__(port, "offset", offset)
        check_port_offsets(types.SimpleNamespace(ports=[port]))
        return offset

    with pytest.raises(gfem.NonDifferentiableError):
        jax.jit(check)(1e-9)


def test_a_kept_port_over_a_layered_exterior_is_refused(glass_mesh):
    stack = gfem.Background(
        [gfem.Material(), gfem.Material(eps_r=4.0), gfem.Material(eps_r=2.25)],
        interfaces=-np.array([0.1 + 0.15, 0.1]) * UM,
    )
    model = _model(
        glass_mesh, GLASS, [_kept("b", "z_min"), _kept("t", "z_max")], background=stack
    )
    with pytest.raises(NotImplementedError, match="layers lie between the face"):
        _floquet.order_table(model, [F0], None, OPTIONS)


def test_a_kept_order_past_the_cap_names_the_resolving_edge(air_mesh):
    model = _model(
        air_mesh,
        {"air": gfem.Material()},
        [_kept("t", "z_max", (9, 0)), _kept("b", "z_min")],
    )
    # |b| = 2 pi / 0.2 um; the cap floor(p pi / (|b| h)) reaches order 9 at
    # h <= 2 pi / (|b| 9) = 22.2 nm, printed to three digits below the bound
    edge = 2 * math.pi / (2 * math.pi / (pc.FLAT_A * UM) * 9)
    assert 2.2e-8 < edge < 2.3e-8
    with pytest.raises(ValueError, match=r"triangles no longer than 2\.2\de-08 m"):
        _floquet.order_table(model, [F0], None, OPTIONS)


def test_a_cut_propagating_order_on_a_kept_face_is_refused(tmp_path_factory):
    # 2 cells over 0.2 um: the cap is |m| <= 2, and at 60 nm wavelength the
    # order (3, 0) propagates
    mesh = pc.flat_cell_mesh(tmp_path_factory.mktemp("cut"), [("air", 0.3, 2)], 2)
    f = pc.C0 / (0.06 * UM)
    plain = _model(
        mesh,
        {"air": gfem.Material()},
        [gfem.FloquetPort(f"{s}", face, polarization="TE") for s, face in SIDES],
    )
    _floquet.order_table(plain, [f], None, OPTIONS)  # a plain port only warns
    model = plain.replace(ports=[_kept("t", "z_max"), _kept("b", "z_min")])
    with pytest.raises(
        ValueError, match=r"cuts the propagating order.*triangles no longer"
    ):
        _floquet.order_table(model, [f], None, OPTIONS)


#: k0 = |b| of the lattice: the top (1, 0) order grazes at normal incidence.
F_GRAZE = pc.C0 / (pc.FLAT_A * UM)


def test_exciting_a_kept_port_at_exact_grazing_names_the_frequency():
    # gamma is zero only when |kappa|^2 - k^2 rounds to exactly 0, which a
    # float grid of spacing 0.125 reaches by chance and another platform's
    # rounding may not. The refusal reads the table's gamma, so the table
    # holds a literal 0 and no platform's arithmetic is involved.
    port = _kept("graze", "z_max", (1, 0))
    gamma = np.zeros((1, 1, 2))  # (frequency, order, polarization)
    table = {
        "z_max": types.SimpleNamespace(
            ports=[port],
            orders=[(1, 0)],
            face=types.SimpleNamespace(surface="z_max"),
            rows=types.SimpleNamespace(
                propagating=np.zeros((1, 1, 2), bool), gamma=gamma
            ),
            lossy=False,
        )
    }
    with pytest.raises(ValueError, match=re.escape(hertz(F_GRAZE))) as err:
        check_excitable(table, ["graze"], [F_GRAZE])
    assert "grazes exactly" in str(err.value)
    # off grazing, the same port is excitable
    gamma[...] = 1.0
    check_excitable(table, ["graze"], [F_GRAZE])


# --- the Bloch-vector derivative ------------------------------------------------------

import structured_meshes as sm  # noqa: E402, F401
from finite_differences import derivative  # noqa: E402

#: One thread: the direct factorization is serial, so one S sample carries the
#: round-off delta of about 2e-15 relative that the step below is derived for.
SERIAL = gfem.SolverOptions(order=2, threads=1, linear_solver="direct")
#: The step is h = 2e-3 L, L the distance in k to the nearest singularity of S
#: (the medium's wave number, or a Rayleigh anomaly). The fourth-order
#: difference's relative error is a t^4 + 1.5 delta / t with t = h / L, a ~ 0.64
#: (measured on the Fresnel cell, same operator; this cell's own error is
#: 4e-13): truncation 1e-11, and
#: round-off 7.5e-10 even at delta = 1e-12 (two factorizations on other thread
#: counts), both under the gate.
STEP = 2e-3
#: Relative to the gradient's largest component.
GATE = 1e-8
DIRECTIONS = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]


def _anomaly_distance(model, wave_vector):
    """The smallest of ``k`` and ``|k - |kappa_t||`` over faces and orders."""
    table = _floquet.order_table(model, [F0], wave_vector, SERIAL)
    best = np.inf
    for t in table.values():
        frame = t.face.frame
        kappa = t.rows.wave_vector
        kt = np.hypot(kappa @ frame[0], kappa @ frame[1])
        medium = t.rows.wavenumber[:, None]
        best = min(best, medium.min(), np.abs(medium - kt).min())
    return best


def test_the_wave_vector_gradient_of_a_kept_block_matches_fourth_order_differences(
    glass_mesh,
):
    ports = [_kept(f"{s}_{p}", face, pol=p) for s, face in SIDES for p in ("TE", "TM")]
    model = _model(glass_mesh, GLASS, ports)
    rng = np.random.default_rng(11)
    w = rng.standard_normal((1, 4, 4)) + 1j * rng.standard_normal((1, 4, 4))

    def functional(p):
        s = gfem.solve(
            model,
            gfem.Driven([F0], wave_vector=jnp.stack([p[0], p[1], 0.0 * p[0]])),
            options=SERIAL,
        ).s.values
        return jnp.sum(jnp.real(w * s))

    p0 = jnp.asarray(KT[:2])
    h = STEP * _anomaly_distance(model, KT)
    grad = np.asarray(jax.grad(functional)(p0))
    fd = [derivative(functional, p0, jnp.asarray(d), h) for d in DIRECTIONS]
    got = [float(grad @ d) for d in DIRECTIONS]
    scale = max(abs(v) for v in fd)
    assert scale > 0
    # the modelled set is piecewise constant in k: no stencil crosses a change
    base = _floquet.order_table(model, [F0], (*KT[:2], 0.0), SERIAL)["z_max"].orders
    for d in DIRECTIONS:
        for sign in (-2, 2):
            k = np.asarray(KT[:2]) + sign * h * d
            table = _floquet.order_table(model, [F0], (*k, 0.0), SERIAL)
            assert table["z_max"].orders == base
    errors = [abs(a - b) / scale for a, b in zip(got, fd, strict=True)]
    assert max(errors) < GATE, f"errors {errors}"


# --- files ----------------------------------------------------------------------------


def test_the_flag_round_trips_through_a_job_file_and_a_plain_port_omits_it(
    air_mesh, tmp_path
):
    kept = _model(air_mesh, {"air": gfem.Material()}, FOUR)
    plain = _model(
        air_mesh,
        {"air": gfem.Material()},
        [gfem.FloquetPort(f"{s}", face, polarization="TE") for s, face in SIDES],
    )
    problem = gfem.Driven([F0])
    text = gfem.Job(kept, problem, OPTIONS).to_json(tmp_path / "kept.json").read_text()
    assert '"allow_evanescent"' in text
    back = gfem.Job.from_json(tmp_path / "kept.json").model.ports
    assert [p.allow_evanescent for p in back] == [True] * 4
    path = gfem.Job(plain, problem, OPTIONS).to_json(tmp_path / "plain.json")
    assert '"allow_evanescent"' not in path.read_text()
    assert [p.allow_evanescent for p in gfem.Job.from_json(path).model.ports] == [
        False
    ] * 2


def test_the_flag_round_trips_through_a_result_bundle_and_a_file_without_it_reads_false(
    air_mesh, tmp_path
):
    ports = [_kept("t", "z_max"), gfem.FloquetPort("b", "z_min", polarization="TE")]
    model = _model(air_mesh, {"air": gfem.Material()}, ports)
    job = gfem.Job(model, gfem.Driven([F0], excite=["b"]), OPTIONS)
    job.run(out=tmp_path / "out")
    loaded = gfem.load_result(tmp_path / "out")
    assert loaded.diffraction_orders["t"].allow_evanescent is True
    assert loaded.diffraction_orders["b"].allow_evanescent is False

    # a bundle written before the flag has no key for it: it reads False
    def strip(node):
        if isinstance(node, dict):
            return sum(strip(v) for v in node.values()) + (
                node.pop("allow_evanescent", None) is not None
            )
        if isinstance(node, list):
            return sum(strip(v) for v in node)
        return 0

    path = tmp_path / "out" / "result.json"
    doc = json.loads(path.read_text())
    assert strip(doc) >= 1
    path.write_text(json.dumps(doc))
    again = gfem.load_result(tmp_path / "out")
    assert again.diffraction_orders["t"].allow_evanescent is False


# --- power outputs on kept rows -------------------------------------------------------

#: |k_t| = 0.5 k0, conical: every (0, 0) order propagates in the glass and the
#: air, and the first lateral orders (5 k0 away) do not.
KT_OPEN = (0.3 * K0, 0.4 * K0, 0.0)


@pytest.fixture(scope="module")
def open_cell(glass_bare):
    kept = _kept_ports(glass_bare, KT_OPEN)
    plain = [
        port
        for surface in ("z_max", "z_min")
        for port in dif.floquet_ports(
            glass_bare, surface, F0, wave_vector=KT_OPEN, options=WIDE
        )
    ]
    assert {p.surface for p in plain} == {"z_max", "z_min"}
    assert len(kept) > len(plain)
    return (
        glass_bare.replace(ports=kept),
        _solve(glass_bare, kept, KT_OPEN),
        glass_bare.replace(ports=plain),
        _solve(glass_bare, plain, KT_OPEN),
    )


#: Two solves of one system matrix with different right-hand-side sets, by the
#: direct factorization: the difference is the factorization's round-off,
#: about 1e-15 relative per entry; 1e-12 leaves three orders for the
#: conditioning of the cell. Not a bit comparison.
ATOL = 1e-12


#: |R + T - 1| of the lossless cells here is the discretization's: the
#: measured values on these meshes are 1e-5 (open cell) and 2.5e-4 (the glass
#: cell, total internal reflection); the gate is four times the larger one.
LOSS_GATE = 1e-3


@pytest.mark.parametrize("surface", ["z_min", "z_max"])
@pytest.mark.parametrize("polarization", ["TE", "TM", "unpolarized"])
def test_a_kept_block_gives_the_balance_and_the_efficiencies_of_the_plain_block(
    open_cell, surface, polarization
):
    kept_model, kept, plain_model, plain = open_cell
    args = {"surface": surface, "polarization": polarization}
    a = dif.power_balance(kept, model=kept_model, **args)
    b = dif.power_balance(plain, model=plain_model, **args)
    for name in ("reflectance", "transmittance", "coupled", "absorptance"):
        np.testing.assert_allclose(
            np.asarray(getattr(a, name)), np.asarray(getattr(b, name)), 0, ATOL
        )
    # a lossless cell: nothing is absorbed, and the evanescent rows add nothing
    assert abs(float(a.reflectance[0] + a.transmittance[0]) - 1) < LOSS_GATE
    ea = dif.efficiencies(kept, model=kept_model, **args)
    eb = dif.efficiencies(plain, model=plain_model, **args)
    assert set(eb.rows) < set(ea.rows)
    va, vb = np.asarray(ea.values), np.asarray(eb.values)
    for i, row in enumerate(ea.rows):
        if row in eb.rows:
            np.testing.assert_allclose(va[..., i], vb[..., eb.rows.index(row)], 0, ATOL)
        else:
            # a kept row counts only where its order propagates: never here
            np.testing.assert_array_equal(va[..., i], 0)


def test_a_kept_circular_basis_masks_the_evanescent_orders_too(open_cell):
    kept_model, kept, plain_model, plain = open_cell
    args = {"polarization": "RCP", "basis": "circular"}
    ea = dif.efficiencies(kept, "z_min", model=kept_model, **args)
    eb = dif.efficiencies(plain, "z_min", model=plain_model, **args)
    va, vb = np.asarray(ea.values), np.asarray(eb.values)
    for i, row in enumerate(ea.rows):
        if row in eb.rows:
            np.testing.assert_allclose(va[..., i], vb[..., eb.rows.index(row)], 0, ATOL)
        else:
            np.testing.assert_array_equal(va[..., i], 0)


def test_the_circular_mask_follows_each_linear_columns_own_propagating_flag():
    # An order that propagates in TE but not in TM (a uniaxial face): the
    # kept TM column is evanescent and must not enter the circular powers,
    # the TE column must. Hand-built table: nothing platform dependent.
    names = ["z@TM", "z@TE"]
    kept = {n: types.SimpleNamespace(allow_evanescent=True) for n in names}
    cell = types.SimpleNamespace(info=kept, frequency=np.zeros(1))
    result = types.SimpleNamespace(
        diffraction_orders={
            "z@TM": types.SimpleNamespace(propagating=np.array([False])),
            "z@TE": types.SimpleNamespace(propagating=np.array([True])),
        }
    )
    keep = power_mask(cell, result, names)
    np.testing.assert_array_equal(np.asarray(keep), [[False, True]])
    b = jnp.array([[3.0 + 0j, 0.5 + 0j]])
    u = jnp.asarray(np.array([[1, 1], [1j, -1j]]) / np.sqrt(2))
    power = np.asarray(circular_power(b, keep, u))
    # only the TE amplitude: |0.5 u_TE|^2 on each circular row, exact to the
    # one rounding of the product, 4 eps relative covers it on any BLAS
    np.testing.assert_allclose(power, [[0.125, 0.125]], rtol=4 * EPS, atol=0)
    # unmasked, the evanescent TM amplitude would add to both rows
    free = np.asarray(circular_power(b, None, u))
    assert (free > power).all()


def test_an_incidence_through_a_propagating_kept_order_works_beside_evanescent_rows(
    plus, glass_bare
):
    ports, result = plus
    model = glass_bare.replace(ports=ports)
    # incident in the glass, where the (0, 0) order propagates: the air face's
    # (0, 0) pseudo-wave is a row that reads 0 power
    balance = dif.power_balance(result, "z_min", polarization="TE", model=model)
    assert abs(float(balance.reflectance[0] + balance.transmittance[0]) - 1) < LOSS_GATE


def test_power_outputs_refuse_kept_ports_on_an_absorbing_face(air_mesh):
    model = _model(air_mesh, {"air": LOSSY}, FOUR)
    result = gfem.solve(model, gfem.Driven([F0]), options=OPTIONS)
    for call in (dif.power_balance, dif.efficiencies):
        with pytest.raises(ValueError, match="allow_evanescent") as err:
            call(result, "z_min", polarization="TE", model=model)
        assert "absorb" in str(err.value)


def test_power_outputs_refuse_an_incidence_through_a_kept_evanescent_order(
    plus, glass_bare
):
    ports, result = plus
    model = glass_bare.replace(ports=ports)
    for call in (dif.power_balance, dif.efficiencies):
        # the (0, 0) order of the air face evanesces at |k_t| = 1.2 k0
        with pytest.raises(ValueError, match="allow_evanescent") as err:
            call(result, "z_max", polarization="TE", model=model)
        assert hertz(F0) in str(err.value)


def test_the_secondary_consumers_refuse_kept_ports(plus, glass_bare):
    ports, result = plus
    model = glass_bare.replace(ports=ports)
    with pytest.raises(ValueError, match="allow_evanescent"):
        dif.effective_medium(result, "z_min", "z_max", model=model)
    with pytest.raises(ValueError, match="allow_evanescent"):
        dif.angle_sweep(model, F0, surface="z_min", theta=[0.1])

    def make_cell(_p, _dp):
        return model

    with pytest.raises(ValueError, match="allow_evanescent"):
        dif.cell_response(make_cell, [0.0, 1.0], frequency=[F0], excite=[ports[0].name])
    sweep = dif.AngleSweepResult(
        results=(result,),
        theta=(0.1,),
        phi=(0.0,),
        surface="z_min",
        frequency=(F0,),
    )
    with pytest.raises(ValueError, match="allow_evanescent"):
        dif.emissivity(sweep, model=model)


def test_with_offsets_refuses_to_move_a_kept_port(plus):
    ports, result = plus
    name = ports[0].name
    # a zero shift of a port at offset 0 is no shift
    result.with_offsets({name: 0.0})
    with pytest.raises(ValueError, match="allow_evanescent"):
        result.with_offsets({name: 1e-9})

    def traced(d):
        return jnp.sum(jnp.abs(result.with_offsets({name: d}).s.values))

    with pytest.raises(gfem.NonDifferentiableError, match="allow_evanescent"):
        jax.jit(traced)(1e-9)
