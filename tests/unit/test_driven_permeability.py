"""Driven solves and gradients of a model with a permeability law.

A law region's 1/mu_inf stays in the curl-curl piece and the rest of the law
enters as one curl piece, theta = 1/mu(omega) - 1/mu_inf. Each sweep must
equal, frequency by frequency, the same model with a constant permeability
holding the law's value there: a real `Material` ``mu_r`` for a lossless law,
and for a lossy one a complex `MaterialField` ``mu_r`` (the only complex
constant path).

The line is a 10 x 2 x 1 mm parallel-plate line with lumped ports at both
ends; its 2 mm "core" (x in [4, 6]) holds the law.
"""

import dataclasses
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._engine import dispersion, terms
from gfem._engine.cache import discretization
from gfem._engine.input_kinds import law_kind_key, law_parameter

GHZ = 1e9
OPTIONS = gfem.SolverOptions(linear_solver="direct")
EPS_HOST = 4.0
EPS_CORE = 2.0

LOSSLESS = gfem.PermeabilityLaw(
    mu_inf=1.2,
    terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=10 * GHZ, damping=0.0)],
)
LOSSY = gfem.PermeabilityLaw(
    mu_inf=1.2,
    terms=[
        gfem.Lorentz(delta_eps=0.5, resonance_frequency=10 * GHZ, damping=0.8 * GHZ),
        gfem.Debye(delta_eps=0.3, relaxation_frequency=4 * GHZ),
    ],
)
FREQS = [3 * GHZ, 7 * GHZ, 9.5 * GHZ, 12 * GHZ]
#: A point inside the core, off every face of the structured mesh.
POINT = np.array([[5.13e-3, 0.87e-3, 0.41e-3]])


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("line") / "line.msh"
    sm.write_msh22(path, sm.strip_line(10.0, 2.0, 1.0, (20, 2, 2), core=(4.0, 6.0)))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


@pytest.fixture(scope="module")
def coarse(tmp_path_factory):
    path = tmp_path_factory.mktemp("coarse") / "line.msh"
    sm.write_msh22(path, sm.strip_line(10.0, 2.0, 1.0, (10, 1, 1), core=(4.0, 6.0)))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _model(mesh, core):
    return gfem.Model(
        mesh,
        materials={"dielectric": gfem.Material(eps_r=EPS_HOST), "core": core},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )


def _law_model(mesh, law, *, name="law"):
    return _model(mesh, gfem.Material(eps_r=EPS_CORE, mu_r=law, name=name))


def _frozen_model(mesh, mu, f):
    """The model with a constant core holding ``mu`` (one value, at ``f``)."""
    name = f"frozen {f:g} {mu!r}"
    if mu.imag == 0:
        return _model(mesh, gfem.Material(eps_r=EPS_CORE, mu_r=mu.real, name=name))
    field = gfem.MaterialField(region="core", eps_r=EPS_CORE, mu_r=mu)
    return _model(mesh, field)


def _solve(model, freqs, **kwargs):
    problem = gfem.Driven(frequency=freqs, keep_fields=freqs, **kwargs)
    return gfem.solve(model, problem, options=OPTIONS)


def _probe(result, f):
    return np.asarray(result.e_field(f, "p1").at(POINT))


# --- a law is a constant permeability at each frequency -----------------------------


@pytest.mark.parametrize("law", [LOSSLESS, LOSSY], ids=["lossless", "lossy"])
def test_a_law_region_solves_as_a_constant_permeability_at_each_frequency(mesh, law):
    result = _solve(_law_model(mesh, law), FREQS)
    s = np.asarray(result.s.values)
    for n, f in enumerate(FREQS):
        mu = complex(law(f))
        assert (mu.imag == 0) == (law is LOSSLESS)
        ref = _solve(_frozen_model(mesh, mu, f), [f])
        # same system up to the order of the sums (1/mu_inf + theta against
        # 1/mu): a few ulp amplified by the direct solve's condition number,
        # measured below 6e-14 on S and 1.3e-12 relative on the field read at a
        # point (the field's small components cost most)
        assert np.max(np.abs(s[n] - np.asarray(ref.s.values)[0])) < 1e-11, (f, mu)
        got, want = _probe(result, f), _probe(ref, f)
        assert np.max(np.abs(got - want)) < 1e-10 * np.max(np.abs(want)), (f, mu)


def test_the_permeability_changes_the_answer(mesh):
    # guard: the equality above is not that of two models that ignore mu
    f = 7 * GHZ
    s = np.asarray(_solve(_law_model(mesh, LOSSLESS), [f]).s.values)
    unit = _model(mesh, gfem.Material(eps_r=EPS_CORE))
    s1 = np.asarray(_solve(unit, [f]).s.values)
    assert np.max(np.abs(s - s1)) > 1e-3


def test_a_unit_mu_inf_and_a_tiny_term_is_the_vacuum_permeability(mesh):
    tiny = gfem.PermeabilityLaw(
        mu_inf=1.0,
        terms=[
            gfem.Lorentz(delta_eps=1e-12, resonance_frequency=10 * GHZ, damping=1e8)
        ],
    )
    f = 7 * GHZ
    got = _solve(_law_model(mesh, tiny), [f])
    ref = _solve(_model(mesh, gfem.Material(eps_r=EPS_CORE, name="mu one")), [f])
    # the law moves mu by 1e-12 * 1 / (1 - 0.49) ~ 2e-12: S moves by at most
    # that times a sensitivity of order 1 (measured below), plus round-off
    assert np.max(np.abs(np.asarray(got.s.values) - np.asarray(ref.s.values))) < 1e-10
    # the field's small transverse components sit 1e-4 below its largest
    # (z) one, so the comparison is relative to the largest
    want = _probe(ref, f)
    assert np.max(np.abs(_probe(got, f) - want)) < 1e-10 * np.max(np.abs(want))


def test_the_adaptive_sweep_with_a_permeability_law_matches_the_direct_sweep(mesh):
    grid = np.linspace(5 * GHZ, 9 * GHZ, 9).tolist()
    model = _law_model(mesh, LOSSY)
    direct = np.asarray(_solve(model, grid).s.values)
    adaptive = _solve(model, grid, sweep="adaptive")
    # the greedy's target is adaptive_tolerance (1e-3) relative; measured
    # error is 5e-14, the basis spanning this narrow band
    assert np.max(np.abs(np.asarray(adaptive.s.values) - direct)) < 1e-3 * np.max(
        np.abs(direct)
    )


def test_the_greedy_solves_the_grid_neighbours_of_an_in_band_mu_resonance_first(mesh):
    grid = [f * GHZ for f in range(24, 3, -1)]
    law = gfem.PermeabilityLaw(
        mu_inf=1.5,
        terms=[
            gfem.Lorentz(delta_eps=0.4, resonance_frequency=13.1 * GHZ, damping=1e8)
        ],
    )
    seeds = dispersion.resonance_seeds(_law_model(mesh, law), grid)
    assert [grid[i] for i in seeds] == [13 * GHZ, 14 * GHZ]


# --- the piece ----------------------------------------------------------------------


def test_the_curl_piece_is_the_law_s_inverse_less_its_high_frequency_limit(mesh):
    model = _law_model(mesh, LOSSY)
    engine = discretization(mesh, model._periodic, None).built
    pieces, _ = terms.pieces(model, engine, 1, ())
    (piece,) = [p for p in pieces if p.name == "permeability core"]
    assert piece.kind == "curl"
    assert piece.frequency_class == "nonpolynomial"
    core = np.zeros(len(mesh.tetrahedra), bool)
    core[mesh.elements("core")] = True
    np.testing.assert_array_equal(piece.values, core.astype(float))
    # curl_curl holds 1/mu_inf on the core and 1 elsewhere
    (curl,) = [p for p in pieces if p.name == "curl_curl"]
    np.testing.assert_array_equal(curl.values, np.where(core, 1 / 1.2, 1.0))
    for f in [2 * GHZ, 9.9 * GHZ, (6 - 0.3j) * GHZ]:
        w = 2 * np.pi * f
        want = 1 / complex(LOSSY(f)) - 1 / 1.2
        assert abs(piece.theta(w) - want) <= 1e-14 * abs(want)
        # d theta / d omega against a central difference of the analytic
        # theta: truncation h^2 |theta'''| / 6 with h = 1e-4 omega is about
        # 1e-8 relative; round-off eps / 1e-4 = 2e-12
        h = 1e-4 * w
        fd = (piece.theta(w + h) - piece.theta(w - h)) / (2 * h)
        assert abs(piece.d_theta(w) - fd) <= 1e-6 * abs(fd)


def test_the_weights_by_each_parameter_are_the_inverse_s_derivative():
    f = (6 - 0.3j) * GHZ
    w = 2 * np.pi * f
    got = dispersion.d_mu(LOSSY, w)
    leaves, tree = jax.tree.flatten(LOSSY)
    values = jnp.asarray([float(v) for v in leaves])

    def inverse(v):
        mu = jax.tree.unflatten(tree, list(v))(f)
        return 1 / mu

    want = jax.jacfwd(
        lambda v: jnp.stack([jnp.real(inverse(v)), jnp.imag(inverse(v))])
    )(values)
    want = np.asarray(want[0] + 1j * want[1])
    paths = [
        ("mu_inf",) if len(p) == 1 else (p[1].idx, p[2].name)
        for p, _ in jax.tree_util.tree_flatten_with_path(LOSSY)[0]
    ]
    assert list(got) == paths
    mu = complex(LOSSY(f))
    np.testing.assert_allclose(
        [-got[p] / mu**2 for p in paths], want, rtol=1e-12, atol=0
    )


def test_the_kind_of_a_mu_law_leaf_is_its_own_family():
    from gfem._adjoint.solve_vjp import _describe, input_kind

    material = gfem.Material(eps_r=2.0, mu_r=LOSSY)
    paths = [
        p
        for p, _ in jax.tree_util.tree_flatten_with_path(
            {"materials": {"r": material}}
        )[0]
    ]
    kinds = [input_kind(p, "model") for p in paths]
    assert ("mu_law", "r", "mu_inf") in kinds
    assert ("mu_law", "r", 0, "delta_eps") in kinds
    assert all(k[0] == "mu_law" for k in kinds)
    kind = ("mu_law", "r", 1, "relaxation_frequency")
    assert law_kind_key(kind) == "r"
    assert law_parameter(kind) == (1, "relaxation_frequency")
    assert _describe(("mu_law", "r", "mu_inf")) == "model.materials['r'].mu_r.mu_inf"
    assert (
        _describe(("mu_law", "r", 0, "delta_eps"))
        == "model.materials['r'].mu_r.terms[0].delta_eps"
    )
    # a permittivity law's kinds are as before
    eps = gfem.Material(eps_r=gfem.PermittivityLaw(eps_inf=2.0, terms=LOSSY.terms))
    paths = [
        p for p, _ in jax.tree_util.tree_flatten_with_path({"materials": {"r": eps}})[0]
    ]
    assert input_kind(paths[0], "model") == ("law", "r", "eps_inf")


# --- the host checks ----------------------------------------------------------------


def test_a_frequency_at_a_zero_of_mu_is_refused_by_name(mesh):
    # lossless: mu = 1.2 + 0.5 f0^2 / (f0^2 - f^2) = 0 at f^2 = f0^2 (1 + 0.5/1.2)
    f0 = 10 * GHZ
    zero = f0 * np.sqrt(1 + 0.5 / 1.2)
    model = _law_model(mesh, LOSSLESS)
    with pytest.raises(
        ValueError, match=r"zero of the permeability law of region 'core'"
    ):
        gfem.solve(model, gfem.Driven(frequency=[zero]), options=OPTIONS)
    with pytest.raises(
        ValueError, match=r"zero of the permeability law of region 'core'"
    ):
        gfem.solve(
            model,
            gfem.Driven(frequency=[7 * GHZ, zero], sweep="adaptive"),
            options=OPTIONS,
        )
    # a frequency near it is solved: 1e-6 relative is far above round-off
    gfem.solve(model, gfem.Driven(frequency=[zero * (1 + 1e-6)]), options=OPTIONS)


def test_a_frequency_on_a_lossless_mu_resonance_is_refused_by_name(mesh):
    with pytest.raises(
        ValueError, match=r"resonance of law.terms\[0\].*permeability law"
    ):
        gfem.solve(
            _law_model(mesh, LOSSLESS),
            gfem.Driven(frequency=[10 * GHZ]),
            options=OPTIONS,
        )


def test_a_frequency_outside_the_fitted_range_warns_naming_the_region_and_mu_r(mesh):
    law = dataclasses.replace(LOSSY, frequency_range=(5 * GHZ, 8 * GHZ))
    model = _law_model(mesh, law)
    with pytest.warns(
        gfem.FittedRangeWarning, match=r"region 'core'.*mu_r.*permeability law"
    ):
        gfem.solve(model, gfem.Driven(frequency=[7 * GHZ, 12 * GHZ]), options=OPTIONS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gfem.solve(model, gfem.Driven(frequency=[6 * GHZ, 7 * GHZ]), options=OPTIONS)


# --- gradients ----------------------------------------------------------------------


def _objective(mesh, make, f=7 * GHZ):
    def objective(x):
        result = gfem.solve(
            _law_model(mesh, make(x)), gfem.Driven(frequency=[f]), options=OPTIONS
        )
        s = result.s.values[0]
        return jnp.abs(s[1, 0]) ** 2 + 0.5 * jnp.real(s[0, 0])

    return objective


def _fourth_order(objective, x0, h):
    """Central difference of 4th order: truncation h^4 |f^(5)| / 30."""
    return (
        8 * (objective(x0 + h) - objective(x0 - h))
        - (objective(x0 + 2 * h) - objective(x0 - 2 * h))
    ) / (12 * h)


@pytest.mark.parametrize(
    ("make", "x0"),
    [
        (lambda x: dataclasses.replace(LOSSY, mu_inf=x), 1.2),
        (
            lambda x: dataclasses.replace(
                LOSSY,
                terms=(
                    dataclasses.replace(LOSSY.terms[0], delta_eps=x),
                    LOSSY.terms[1],
                ),
            ),
            0.5,
        ),
        (
            lambda x: dataclasses.replace(
                LOSSY,
                terms=(
                    dataclasses.replace(LOSSY.terms[0], resonance_frequency=x),
                    LOSSY.terms[1],
                ),
            ),
            10 * GHZ,
        ),
    ],
    ids=["mu_inf", "delta_eps", "resonance_frequency"],
)
def test_law_parameters_match_a_fourth_order_difference(coarse, make, x0):
    objective = _objective(coarse, make)
    grad = float(jax.grad(objective)(x0))
    assert grad != 0
    # step h = 1e-3 x0: truncation h^4 |f^(5)| / 30 ~ 1e-13 |f| (f^(5) of
    # order f / x0^5), round-off delta |f| / h with delta ~ 1e-14 (direct
    # solves repeat to ~1e-12 relative of S) ~ 1e-11 |f| / x0: both far below
    # the 1e-6 asked; a second step 2h checks the pair
    a = _fourth_order(objective, x0, 1e-3 * x0)
    b = _fourth_order(objective, x0, 2e-3 * x0)
    scale = abs(grad) * x0
    assert abs(a - grad) * x0 <= 1e-6 * max(scale, 1e-3), (a, b, grad)
    assert abs(b - grad) * x0 <= 1e-6 * max(scale, 1e-3), (a, b, grad)


def test_node_gradients_through_the_permeability_piece_match_a_difference(coarse):
    law = LOSSY
    nodes = jnp.asarray(coarse.nodes)
    # the nodes between the ports slide along x, in the planes of the PEC
    # walls; the port faces and the walls stay planar and where they are
    x = np.asarray(nodes)[:, 0]
    inside = (x > x.min() + 1e-9) & (x < x.max() - 1e-9)
    direction = np.zeros(nodes.shape)
    direction[inside, 0] = np.random.default_rng(3).standard_normal(inside.sum())
    direction /= np.linalg.norm(direction)

    def objective(t):
        moved = coarse.with_nodes(nodes + t * direction)
        result = gfem.solve(
            _law_model(moved, law), gfem.Driven(frequency=[7 * GHZ]), options=OPTIONS
        )
        s = result.s.values[0]
        return jnp.abs(s[1, 0]) ** 2 + 0.5 * jnp.real(s[0, 0])

    grad = float(jax.grad(objective)(0.0))
    assert grad != 0
    # the nodes move by h x 0.3 (unit direction over 9 x-coordinates) with
    # h = 1e-6 m: 3e-7 m against 1e-3 m edges, so truncation (h/edge)^4 is
    # nil, and round-off is delta |f| / h ~ 1e-14 / 1e-6 = 1e-8
    a = _fourth_order(objective, 0.0, 1e-6)
    b = _fourth_order(objective, 0.0, 2e-6)
    assert abs(a - grad) <= 1e-5 * abs(grad), (a, b, grad)
    assert abs(b - grad) <= 1e-5 * abs(grad), (a, b, grad)


def test_a_gradient_beside_a_mu_law_region_reaches_an_unread_constant_mu(mesh):
    # a constant mu_r elsewhere differentiates beside a mu law (the shared
    # curl_curl derivative never reads the law region's placeholder)
    def objective(mu_host):
        model = gfem.Model(
            mesh,
            materials={
                "dielectric": gfem.MaterialField(
                    region="dielectric", eps_r=EPS_HOST, mu_r=mu_host
                ),
                "core": gfem.Material(eps_r=EPS_CORE, mu_r=LOSSY),
            },
            boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
            ports=[
                gfem.LumpedPort("p1", "port1", "+z"),
                gfem.LumpedPort("p2", "port2", "+z"),
            ],
        )
        s = gfem.solve(
            model, gfem.Driven(frequency=[7 * GHZ]), options=OPTIONS
        ).s.values
        return jnp.abs(s[0, 1, 0]) ** 2

    assert np.isfinite(float(jax.grad(objective)(1.0)))


def _inside(c, lo, hi):
    return bool(((c > lo) & (c < hi)).all())


def _scatterer(c):
    if _inside(c, 0.25, 0.5):
        return "scat"
    if _inside(c, 0.25, 0.75):
        return "box"
    return "air" if _inside(c, 0, 1) else "pml"


def test_a_plane_wave_on_a_lossless_law_scatterer_equals_the_frozen_constant(
    tmp_path,
):
    # the scattered-field source reads the scatterer's permeability: a lossless
    # law must give the same cross section as a constant mu_r frozen at F
    import pml_cases as pc

    path = pc.box(
        tmp_path / "s.msh",
        ("-x", "+x", "-y", "+y", "-z", "+z"),
        thickness=0.25,
        cells=4,
        volume=_scatterer,
    )
    mesh = gfem.Mesh.from_gmsh(path)
    f = pc.F0
    law = gfem.PermeabilityLaw(
        mu_inf=1.2,
        terms=[gfem.Lorentz(delta_eps=0.8, resonance_frequency=3 * f, damping=0.0)],
    )
    air = gfem.Material()
    wave = gfem.PlaneWave("te", theta=0.4, phi=0.3, polarization="TE")

    def scattering(scat):
        model = gfem.Model(
            mesh,
            materials={"air": air, "box": air, "pml": air, "scat": scat},
            pml=gfem.PML("pml"),
            background=air,
        )
        problem = gfem.Driven(f, sources=wave, keep_fields=True)
        result = gfem.solve(
            model, problem, options=gfem.SolverOptions(order=2, linear_solver="direct")
        )
        return gfem.cross_sections(result, "te", model=model).scattering

    frozen = float(np.real(law(f)))
    # same matrix up to the order of summation of two curl pieces (1/mu_inf plus
    # theta vs 1/mu): measured 1e-15 relative; 1e-10 leaves room for any BLAS
    np.testing.assert_allclose(
        scattering(gfem.Material(eps_r=2.0, mu_r=law)),
        scattering(gfem.Material(eps_r=2.0, mu_r=frozen)),
        rtol=1e-10,
    )
