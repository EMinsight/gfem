r"""`gfem.ThermalContact`: a thermal resistance across an interior surface.

The temperature jumps across a contact $S$ of resistance $R$ by $R\,q$, $q$
the heat flux through it. gfem solves on a copy of the mesh cracked along $S$
(each side has its own vertices there) and adds the coupling
$\frac1R\int_S (T^+ - T^-)(w^+ - w^-)$ to the operator, so a result is
discontinuous: its fields are `l2`, of the solve's order, on the model's mesh.

The slabs are structured tetrahedral stacks in SI units (a 1 m square section
unless stated), so the one-dimensional closed form is exact whatever the
order. Tolerances.

- Exact cases (a slab): the direct solve is within $\kappa\,\epsilon$ of the
  discrete solution relative to the field scale, $\kappa$ the condition number
  of the free operator. $\kappa$ is 5e2, 5e3 and 4e4 at orders 1, 2, 3 on the
  slab (measured), so below $10^{5}\cdot 2\times 10^{-16} = 2\times 10^{-11}$
  relative; the gate is rtol 1e-9. Measured errors: 5e-12, 4e-11, 8e-12 K on
  a 3e2 to 8e2 K field (5e-14 relative at worst).
- Reference cases: the compound-space reference and the cracked solve are the
  same discrete problem (equal spaces, equal quadrature), so they agree to the
  two solves' round-off, gate rtol 1e-10.
- Gradients: see the comment at `STEPS`.
"""

import jax
import jax.numpy as jnp
import ngsolve as ngs
import numpy as np
import pytest
import structured_meshes as sm
from finite_differences import assert_gradient_matches, unit_directions

import gfem
from gfem._engine.mesh import to_ngsolve

K1, K2 = 1.5, 4.0
#: Resistance (m^2 K/W): the layers' own resistance 1/K1 = 0.67, 1/K2 = 0.25 are
#: the same order, so the jump is a sizeable part of the drop.
RC = 0.2
#: Heat flux into the top (W/m^2) and the fixed bottom temperature (K).
FLUX, T0 = 1e3, 300.0
DIRECT = gfem.SolverOptions(order=1, linear_solver="direct", threads=1)


def direct(order: int) -> gfem.SolverOptions:
    return gfem.SolverOptions(order=order, linear_solver="direct", threads=1)


def _mesh(path, tets, *, unit="m"):
    return gfem.Mesh.from_gmsh(sm.write_msh22(path, tets), length_unit=unit)


def exact(z, *, k=(K1, K2), r=RC, split=1.0, flux=FLUX, t0=T0):
    """The 1D profile: slope flux/k per layer and a jump flux*r at ``split``."""
    z = np.asarray(z, float)
    low = t0 + flux * z / k[0]
    high = t0 + flux * split / k[0] + flux * r + flux * (z - split) / k[1]
    return np.where(z < split, low, high)


def _axis(z, x=0.3, y=0.4):
    z = np.asarray(z, float)
    return np.stack([np.full_like(z, x), np.full_like(z, y), z], axis=1)


@pytest.fixture(scope="module")
def slab(tmp_path_factory):
    """Two layers of 1 m, 2 x 2 x 2 cells each: "lower__upper" is the interface."""
    mesh = sm.plate(1.0, 1.0, (("lower", 1.0), ("upper", 1.0)), (2, 2, 2))
    return _mesh(tmp_path_factory.mktemp("contact") / "slab.msh", mesh)


def _slab_model(mesh, *, r=RC, lower="lower", upper="upper", **kw):
    return gfem.Model(
        mesh,
        materials={
            lower: gfem.Material(eps_r=1.0, thermal_conductivity=K1),
            upper: gfem.Material(eps_r=1.0, thermal_conductivity=K2),
        },
        boundaries=[
            gfem.FixedTemperature("bottom", temperature=T0),
            gfem.HeatFlux("top", flux=FLUX),
            gfem.ThermalContact("lower__upper", resistance=r),
        ],
        **kw,
    )


# --- C1: the slab's closed form, orders 1 to 3 ------------------------------------

#: Points 1e-3 of a layer off the contact, and inside each layer.
ZS = np.array([0.001, 0.37, 0.999, 1.001, 1.5, 1.999])


@pytest.mark.parametrize("order", [1, 2, 3])
def test_a_two_layer_slab_with_a_contact_has_the_closed_form(slab, order):
    result = gfem.solve(_slab_model(slab), gfem.SteadyThermal(), options=direct(order))
    got = np.asarray(result.temperature.at(_axis(ZS)))
    want = exact(ZS)
    # relative to the temperature scale; measured error is 1e-11 K at 3e2 K
    assert np.abs(got - want).max() <= 1e-9 * np.abs(want).max()
    assert result.temperature.space == "l2"
    assert result.temperature.order == order
    assert result.rise.space == "l2"
    # the jump itself: the two sides of the contact differ by FLUX * RC plus the
    # gradient over 2e-3 of the layers (1e-3 off on each side)
    jump = got[3] - got[2]
    slopes = FLUX * 1e-3 * (1 / K1 + 1 / K2)
    assert jump == pytest.approx(FLUX * RC + slopes, rel=1e-9)


# --- C10: the same slab in a 2D cross-section -------------------------------------


@pytest.fixture(scope="module")
def slab2d(tmp_path_factory):
    """The slab of two layers of 100 um read from a 2D cross-section."""
    from thermal_cases import section

    path = tmp_path_factory.mktemp("contact2d") / "slab2d.msh"
    return section(
        path,
        [
            (0.0, 0.0, 100.0, 100.0, "lower", 50.0),
            (0.0, 100.0, 100.0, 200.0, "upper", 50.0),
        ],
        50.0,
        [
            (lambda c: abs(c[1]) < 1e-9, "bottom"),
            (lambda c: abs(c[1] - 200.0) < 1e-9, "top"),
            (lambda c: abs(c[1] - 100.0) < 1e-9, "lower__upper"),
        ],
    )


@pytest.mark.parametrize("order", [1, 2])
def test_a_two_dimensional_slab_with_a_contact_has_the_closed_form(slab2d, order):
    result = gfem.solve(
        _slab_model(slab2d), gfem.SteadyThermal(), options=direct(order)
    )
    y = ZS * 1e-4  # metres: the layers are 100 um thick
    points = np.stack([np.full_like(y, 3e-5), y, np.full_like(y, 5e-6)], axis=1)
    got = np.asarray(result.temperature.at(points))
    want = exact(y, split=1e-4)
    assert np.abs(got - want).max() <= 1e-9 * np.abs(want).max()
    assert result.temperature.space == "l2"
    assert result.temperature.order == order


# --- C9: an excluded region beside the contact ------------------------------------


@pytest.fixture(scope="module")
def capped(tmp_path_factory):
    """A cap below the layers, excluded from the thermal solve (compressed L2)."""
    mesh = sm.plate(1.0, 1.0, (("cap", 1.0), ("lower", 1.0), ("upper", 1.0)), (2, 2, 2))
    return _mesh(tmp_path_factory.mktemp("capped") / "capped.msh", mesh)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_an_excluded_region_beside_the_contact_keeps_the_closed_form(capped, order):
    model = gfem.Model(
        capped,
        materials={
            "cap": gfem.Material(eps_r=1.0),
            "lower": gfem.Material(eps_r=1.0, thermal_conductivity=K1),
            "upper": gfem.Material(eps_r=1.0, thermal_conductivity=K2),
        },
        boundaries=[
            gfem.FixedTemperature("cap__lower", temperature=T0),
            gfem.HeatFlux("top", flux=FLUX),
            gfem.ThermalContact("lower__upper", resistance=RC),
        ],
        excluded={"thermal": ("cap",)},
    )
    result = gfem.solve(model, gfem.SteadyThermal(), options=direct(order))
    z = ZS + 1.0  # the cap takes the first metre
    got = np.asarray(result.temperature.at(_axis(z)))
    want = exact(ZS)
    assert np.abs(got - want).max() <= 1e-9 * np.abs(want).max()
    # the cap carries no thermal field
    with pytest.raises(ValueError, match="where the field is not defined"):
        result.temperature.at(_axis([0.5]))


# --- C2, C3: against a compound-space reference -----------------------------------


def _reference_values(mesh, *, spaces, k, jumps, heat, order, points):
    """The jump formulation on one H1 space per side of each contact.

    ``spaces`` the ``definedon`` region strings, one H1 space on each (the
    regions a contact does not separate share a space), ``k`` the
    conductivity of each region, and the contact term
    $\\frac1R\\int (\\sum_i s_i u_i)(\\sum_i s_i v_i)$ on each surface in
    ``jumps`` (surface, resistance, signs $s_i$ per space). Test-only: it is the
    textbook formulation the cracked mesh must reproduce, assembled by
    NGSolve's forms rather than by gfem's coupling matrices.
    """
    built = to_ngsolve(mesh)
    m = built.mesh
    fes = [
        ngs.Compress(ngs.H1(m, order=order, definedon=d, dirichlet="zmin"))
        for d in spaces
    ]
    x = ngs.FESpace(fes)
    us, vs = x.TrialFunction(), x.TestFunction()
    kcf = m.MaterialCF(k, default=0)
    a = ngs.BilinearForm(x)
    for i, d in enumerate(spaces):
        a += kcf * ngs.grad(us[i]) * ngs.grad(vs[i]) * ngs.dx(d, bonus_intorder=2)
    for surface, resistance, signs in jumps:

        def jump(w, signs=signs):
            return sum(s * w[i] for i, s in enumerate(signs))

        a += jump(us) * jump(vs) / resistance * ngs.ds(surface, bonus_intorder=2)
    # convection on the top (the surface "zmax" belongs to one space)
    for i in range(len(spaces)):
        a += 7.0 * us[i] * vs[i] * ngs.ds("zmax", bonus_intorder=2)
    a.Assemble()
    lf = ngs.LinearForm(x)
    for i, d in enumerate(spaces):
        for region, density in heat.items():
            if region in d.split("|"):
                lf += density * vs[i] * ngs.dx(region, bonus_intorder=4)
        lf += 7.0 * 310.0 * vs[i] * ngs.ds("zmax", bonus_intorder=2)
    lf.Assemble()
    g = ngs.GridFunction(x)
    for i in range(len(spaces)):
        g.components[i].Set(300.0, ngs.BND, definedon=m.Boundaries("zmin"))
    r = lf.vec.CreateVector()
    r.data = lf.vec - a.mat * g.vec
    g.vec.data += a.mat.Inverse(x.FreeDofs(), inverse="umfpack") * r
    total = sum(g.components)
    xs, ys, zs = points.T
    return np.array(total(m(xs, ys, zs))).ravel()


def _quadrature_points(mesh, order):
    """Points and weights (m^3) of a degree ``2 order`` rule on every tetrahedron."""
    rule = ngs.IntegrationRule(ngs.ET.TET, 2 * order)
    ref = np.array(list(rule.points))
    w = np.array(rule.weights) * 6.0  # the rule's weights sum to the 1/6 volume
    nodes = np.asarray(mesh.nodes)
    tets = np.asarray(mesh.tetrahedra)
    c = nodes[tets]  # (n, 4, 3)
    bary = np.column_stack([1 - ref.sum(1), ref])  # (q, 4)
    pts = np.einsum("qa,nai->nqi", bary, c)
    vol = np.abs(np.linalg.det(c[:, 1:] - c[:, :1])) / 6.0
    return pts, w[None, :] * vol[:, None], tets


def _box(path, *, n, regions, surfaces):
    """The unit box with z in [0, 2] on an n x n x 2n grid."""
    edges = (
        np.linspace(0, 1, n + 1),
        np.linspace(0, 1, n + 1),
        np.linspace(0, 2, 2 * n + 1),
    )
    eps = 1e-9
    return _mesh(
        path,
        sm.structured(edges, regions(eps), surfaces(eps)),
    )


@pytest.fixture(scope="module")
def heater_mesh(tmp_path_factory):
    """z < 1 holds "bottom" and, for x > 1/2, "heater"; z > 1 holds "top"."""

    def regions(_eps):
        def volume(c):
            if c[2] > 1:
                return "top"
            return "heater" if c[0] > 0.5 else "bottom"

        return volume

    def surfaces(eps):
        def surface(c):
            if abs(c[2]) < eps:
                return "zmin"
            if abs(c[2] - 2) < eps:
                return "zmax"
            if abs(c[2] - 1) < eps:
                return "contact"
            return "side"

        return surface

    return _box(
        tmp_path_factory.mktemp("heater") / "heater.msh",
        n=2,
        regions=regions,
        surfaces=surfaces,
    )


def _integral_of_squares(got, weights, regions_of):
    out = {}
    for name in set(regions_of):
        mask = regions_of == name
        out[name] = float(np.sum(weights[mask] * got[mask] ** 2))
    return out


def _tet_regions(mesh, names):
    labels = np.empty(len(np.asarray(mesh.tetrahedra)), dtype=object)
    for name in names:
        labels[np.asarray(mesh.elements(name))] = name
    return labels


@pytest.mark.parametrize("order", [1, 2, 3])
def test_a_heated_contact_matches_a_compound_space_reference(heater_mesh, order):
    q = 5e3
    model = gfem.Model(
        heater_mesh,
        materials={
            "bottom": gfem.Material(eps_r=1.0, thermal_conductivity=K1),
            "heater": gfem.Material(eps_r=1.0, thermal_conductivity=K1),
            "top": gfem.Material(eps_r=1.0, thermal_conductivity=K2),
        },
        boundaries=[
            gfem.FixedTemperature("zmin", temperature=300.0),
            gfem.Convection("zmax", coefficient=7.0, ambient=310.0),
            gfem.ThermalContact("contact", resistance=0.05),
        ],
    )
    problem = gfem.SteadyThermal(gfem.HeatSource.uniform("heater", power_density=q))
    result = gfem.solve(model, problem, options=direct(order))
    parts = ["bottom", "heater", "top"]
    pts, weights, _ = _quadrature_points(heater_mesh, order)
    flat = pts.reshape(-1, 3)
    got = np.asarray(result.temperature.at(flat)).reshape(pts.shape[:2])
    want = _reference_values(
        heater_mesh,
        spaces=["bottom|heater", "top"],
        k={"bottom": K1, "heater": K1, "top": K2},
        jumps=[("contact", 0.05, (1, -1))],
        heat={"heater": q},
        order=order,
        points=flat,
    ).reshape(pts.shape[:2])
    labels = _tet_regions(heater_mesh, parts)
    mine = _integral_of_squares(got, weights, labels)
    ref = _integral_of_squares(want, weights, labels)
    for name in parts:
        # the same discrete problem twice: the two solves differ by kappa eps
        # relative at most (kappa < 1e5: 2e-11); measured 1.6e-14, 3.9e-14,
        # 1.2e-15 at orders 1, 2, 3; the gate is rtol 1e-10
        assert mine[name] == pytest.approx(ref[name], rel=1e-10)
    # the contact matters: the jump is not a small correction
    plain = got[labels == "top"].mean() - got[labels == "bottom"].mean()
    assert abs(plain) > 1.0


@pytest.fixture(scope="module")
def quadrants_mesh(tmp_path_factory):
    """Four regions (x < 1/2, z < 1 ...) and two contacts meeting along an edge."""

    def regions(_eps):
        def volume(c):
            return ("t" if c[2] > 1 else "b") + ("r" if c[0] > 0.5 else "l")

        return volume

    def surfaces(eps):
        def surface(c):
            if abs(c[2]) < eps:
                return "zmin"
            if abs(c[2] - 2) < eps:
                return "zmax"
            if abs(c[2] - 1) < eps:
                return "contact"
            if abs(c[0] - 0.5) < eps:
                return "contact2"
            return "side"

        return surface

    return _box(
        tmp_path_factory.mktemp("quad") / "quad.msh",
        n=4,
        regions=regions,
        surfaces=surfaces,
    )


def test_two_contacts_meeting_at_an_edge_match_a_compound_space_reference(
    quadrants_mesh,
):
    order = 2
    q = 5e3
    ks = {"bl": K1, "br": K1, "tl": K2, "tr": K2}
    model = gfem.Model(
        quadrants_mesh,
        materials={
            n: gfem.Material(eps_r=1.0, thermal_conductivity=k) for n, k in ks.items()
        },
        boundaries=[
            gfem.FixedTemperature("zmin", temperature=300.0),
            gfem.Convection("zmax", coefficient=7.0, ambient=310.0),
            gfem.ThermalContact("contact", resistance=0.05),
            gfem.ThermalContact("contact2", resistance=0.3),
        ],
    )
    problem = gfem.SteadyThermal(gfem.HeatSource.uniform("br", power_density=q))
    result = gfem.solve(model, problem, options=direct(order))
    parts = ["bl", "br", "tl", "tr"]
    pts, weights, _ = _quadrature_points(quadrants_mesh, order)
    flat = pts.reshape(-1, 3)
    got = np.asarray(result.temperature.at(flat)).reshape(pts.shape[:2])
    want = _reference_values(
        quadrants_mesh,
        spaces=parts,
        k=ks,
        jumps=[
            ("contact", 0.05, (1, 1, -1, -1)),
            ("contact2", 0.3, (1, -1, 1, -1)),
        ],
        heat={"br": q},
        order=order,
        points=flat,
    ).reshape(pts.shape[:2])
    labels = _tet_regions(quadrants_mesh, parts)
    mine = _integral_of_squares(got, weights, labels)
    ref = _integral_of_squares(want, weights, labels)
    for name in parts:
        assert mine[name] == pytest.approx(ref[name], rel=1e-10)


# --- C4: a contact over part of an interface (a crack front) ----------------------


@pytest.fixture(scope="module")
def front_mesh(tmp_path_factory):
    """The contact covers x < 1/2 of the plane z = 1; the rest is one piece."""

    def regions(_eps):
        return lambda c: "top" if c[2] > 1 else "bottom"

    def surfaces(eps):
        def surface(c):
            if abs(c[2]) < eps:
                return "zmin"
            if abs(c[2] - 2) < eps:
                return "zmax"
            if abs(c[2] - 1) < eps:
                return "contact" if c[0] < 0.5 else ""
            return "side"

        return surface

    return _box(
        tmp_path_factory.mktemp("front") / "front.msh",
        n=2,
        regions=regions,
        surfaces=surfaces,
    )


def _front_model(mesh, resistance):
    boundaries = [
        gfem.FixedTemperature("zmin", temperature=T0),
        gfem.HeatFlux("zmax", flux=FLUX),
    ]
    if resistance is not None:
        boundaries.append(gfem.ThermalContact("contact", resistance=resistance))
    return gfem.Model(
        mesh,
        materials={
            "bottom": gfem.Material(eps_r=1.0, thermal_conductivity=K1),
            "top": gfem.Material(eps_r=1.0, thermal_conductivity=K2),
        },
        boundaries=boundaries,
    )


def test_a_contact_ending_inside_the_domain_solves_and_stays_continuous_past_it(
    front_mesh,
):
    result = gfem.solve(
        _front_model(front_mesh, RC), gfem.SteadyThermal(), options=direct(2)
    )
    # along the cracked part the jump is about FLUX * RC (the flow there is nearly
    # one dimensional, 0.1 from the front's 0.5 it is within a third of it)
    z = np.array([1 - 1e-3, 1 + 1e-3])
    near = np.asarray(
        result.temperature.at(np.array([[0.1, 0.5, z[0]], [0.1, 0.5, z[1]]]))
    )
    assert near[1] - near[0] > 0.5 * FLUX * RC
    # past the front the field is continuous: the two reads differ by at most the
    # gradient times their distance (2 * offset); the flux is FLUX and the
    # gradient is below FLUX / min(K) times 2 (the flow bends around the
    # front, never more than doubling it); measured 521 K/m of the 1333 K/m
    # bound at both offsets
    gradient = 2 * FLUX / min(K1, K2)
    for offset in (1e-2, 1e-3):
        pair = np.asarray(
            result.temperature.at(
                np.array([[0.9, 0.5, 1 - offset], [0.9, 0.5, 1 + offset]])
            )
        )
        assert abs(pair[1] - pair[0]) <= gradient * 2 * offset


def test_a_vanishing_contact_resistance_is_the_model_without_the_contact(front_mesh):
    # R = 1e-9 h / k with the cell size h = 0.5 and k = K1: the jump F R is
    # 3e-7 K on a 4e2 K field, 1e-9 relative, and the coupling h/(k R) = 1e9
    # costs at most 1e9 eps = 2e-7 relative in the solve; measured 9.5e-9; the
    # gate is rtol 1e-6
    tiny = 1e-9 * 0.5 / K1
    with_contact = gfem.solve(
        _front_model(front_mesh, tiny), gfem.SteadyThermal(), options=direct(2)
    )
    without = gfem.solve(
        _front_model(front_mesh, None), gfem.SteadyThermal(), options=direct(2)
    )
    pts, _, _ = _quadrature_points(front_mesh, 2)
    flat = pts.reshape(-1, 3)
    a = np.asarray(with_contact.temperature.at(flat))
    b = np.asarray(without.temperature.at(flat))
    assert np.abs(a - b).max() <= 1e-6 * np.abs(b).max()


# --- C5: the gradient by the resistance ---------------------------------------


def test_the_gradient_by_the_resistance_is_the_flux(slab):
    def objective(r):
        model = _slab_model(slab, r=r)
        result = gfem.solve(model, gfem.SteadyThermal(), options=direct(2))
        return gfem.region_mean(result.temperature, "upper")

    r = jnp.asarray(RC)
    grad = float(jax.grad(objective)(r))
    # T is affine in R (each solve is linear and R only shifts the upper layer by
    # F R), so d mean / dR = F exactly; round-off is kappa eps relative
    assert grad == pytest.approx(FLUX, rel=1e-8)
    # the central difference of an affine function has no truncation; its
    # round-off is eps |T| / h = 2e-16 * 8e2 / 4e-3 = 4e-11 K per (K/(m^2 K/W)),
    # 4e-14 relative; measured 3e-13 (gradient 3e-14)
    h = 1e-2 * RC
    fd = (objective(r + h) - objective(r - h)) / (2 * h)
    assert float(fd) == pytest.approx(FLUX, rel=1e-8)


# --- C6: gradients through a law, a radiation and a contact -------------------

#: Multipliers of: contact resistance, lower conductivity, convection coefficient,
#: bottom temperature, source density.
TOP_AMBIENT, T_BOTTOM, SOURCE, EMISSIVITY = 300.0, 400.0, 2e3, 0.5
THICK = 0.05


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    mesh = sm.plate(0.05, 0.05, (("lower", THICK), ("upper", THICK)), (1, 1, 2))
    return _mesh(tmp_path_factory.mktemp("small") / "small.msh", mesh)


def _newton_case(mesh, x):
    law = gfem.TemperatureLaw.power(K1 * x[1], -0.3, reference_temperature=300.0)
    model = gfem.Model(
        mesh,
        materials={
            "lower": gfem.Material(eps_r=1.0, thermal_conductivity=law),
            "upper": gfem.Material(eps_r=1.0, thermal_conductivity=K2),
        },
        boundaries=[
            gfem.FixedTemperature("bottom", temperature=T_BOTTOM * x[3]),
            gfem.ThermalContact("lower__upper", resistance=0.02 * x[0]),
            gfem.Radiation("top", emissivity=EMISSIVITY, ambient=TOP_AMBIENT),
            gfem.Convection("top", coefficient=20.0 * x[2], ambient=TOP_AMBIENT),
        ],
    )
    problem = gfem.SteadyThermal(
        gfem.HeatSource.uniform("upper", power_density=SOURCE * x[4])
    )
    return model, problem


def _newton_objective(mesh, order):
    def objective(x):
        model, problem = _newton_case(mesh, x)
        result = gfem.solve(model, problem, options=direct(order))
        return gfem.region_mean(result.temperature, "upper") + 0.4 * gfem.region_mean(
            result.temperature, "lower"
        )

    return objective


#: Steps (relative to the nominal value). The fourth-order difference errs by
#: h^4 |f5| / 30 + 1.5 delta_f / h with delta_f the Newton floor, about
#: kappa 64 eps |f| = 1e3 * 64 * 2e-16 * 5e2 = 6e-9 K at the worst: at
#: h = 1e-3 the round-off term is 9e-6 K on derivatives of 3 to 3e2 K per
#: unit, up to 3e-6 relative (in practice far less: the floor is a bound);
#: the truncation (|f5| of order |f|) is 1e-12 * 5e2 / 30 = 2e-11 K. Measured
#: relative error of the gradient against the difference at h = 1e-3 and 5e-4
#: (R, k, h, T, q): 7e-11 and 3e-12; 2e-11 and 4e-11; 1e-11 and 1e-11; 4e-14
#: and 9e-13; 9e-11 and 4e-10. The second-order difference reads 3e-8 to 5e-7
#: there, so the gate (the design's rtol 1e-5) has a margin of 4 orders.
STEP = 1e-3


@pytest.mark.parametrize("axis", range(5), ids=["R", "k", "h", "T", "q"])
def test_contact_gradients_with_a_law_and_a_radiation_match_a_difference(small, axis):
    objective = _newton_objective(small, 2)
    x = jnp.ones(5)
    grad = jax.grad(objective)(x)
    assert abs(float(grad[axis])) > 1e-6  # every input reaches the objective
    direction = np.eye(5)[axis]
    assert_gradient_matches(objective, x, [direction], step=STEP, rel=1e-5, grad=grad)


def test_a_random_direction_of_all_inputs_matches_a_difference(small):
    objective = _newton_objective(small, 2)
    x = jnp.ones(5)
    direction = unit_directions(np.random.default_rng(5), x.shape, 1)
    assert_gradient_matches(objective, x, direction, step=STEP, rel=1e-5)


# --- C7: the readers --------------------------------------------------------------


def test_a_contact_result_feeds_the_thermo_optic_readers(slab):
    model = gfem.Model(
        slab,
        materials={
            "lower": gfem.Material(
                eps_r=2.25, thermal_conductivity=K1, thermo_optic_coefficient=1e-4
            ),
            "upper": gfem.Material(
                eps_r=2.25, thermal_conductivity=K2, thermo_optic_coefficient=1e-4
            ),
        },
        boundaries=_slab_model(slab).boundaries,
    )
    heated = gfem.SteadyThermal(gfem.HeatSource.uniform("lower", power_density=5e3))
    result = gfem.solve(model, heated, options=direct(1))
    warm = model.with_temperature_rise(result.rise)
    # n = n0 + c dT per element, so the element mean of the rise is
    # (sqrt(eps) - n0) / c; at order 1 the mean is the value at the centroid
    # (the field is affine on an element), a different evaluation of the same
    # field: agreement to round-off of the 1e-4 * 1e2 K = 1e-2 shift (1e-14)
    # over c, gate 1e-9 K
    nodes = np.asarray(slab.nodes)
    for region in ("lower", "upper"):
        tets = np.asarray(slab.elements(region))
        eps = np.asarray(warm.materials[region].eps_r)
        mean = (np.sqrt(eps) - 1.5) / 1e-4
        centroid = nodes[np.asarray(slab.tetrahedra)[tets]].mean(axis=1)
        want = np.asarray(result.rise.at(centroid))
        assert np.abs(mean - want).max() <= 1e-9 * max(1.0, np.abs(want).max())
        assert np.abs(want).max() > 1.0  # a real rise, with a jump in it


def test_the_l2_field_survives_a_result_bundle(slab, tmp_path):
    job = gfem.Job(_slab_model(slab), gfem.SteadyThermal(), direct(2))
    result = job.run(out=tmp_path / "out")
    loaded = gfem.load_result(tmp_path / "out")
    for name in ("temperature", "rise"):
        a, b = getattr(result, name), getattr(loaded, name)
        assert b.space == a.space == "l2"
        assert b.order == a.order == 2
        np.testing.assert_array_equal(b.coefficients, a.coefficients)
    got = np.asarray(loaded.temperature.at(_axis(ZS)))
    assert np.abs(got - exact(ZS)).max() <= 1e-9 * 8e2


# --- C8: refusals ------------------------------------------------------------------


def test_a_transient_with_a_contact_is_refused(slab):
    problem = gfem.TransientThermal(duration=1.0, steps=2)
    with pytest.raises(
        NotImplementedError,
        match=r"TransientThermal does not support "
        r"gfem.ThermalContact.*surface 'lower__upper'.*thin region",
    ):
        gfem.solve(_slab_model(slab), problem, options=direct(1))


def test_a_contact_in_a_one_sided_surface_is_refused(slab):
    # the lower layer is out of the thermal solve: the contact joins nothing
    model = gfem.Model(
        slab,
        materials={
            "lower": gfem.Material(eps_r=1.0),
            "upper": gfem.Material(eps_r=1.0, thermal_conductivity=K2),
        },
        boundaries=[
            gfem.FixedTemperature("top", temperature=T0),
            gfem.ThermalContact("lower__upper", resistance=RC),
        ],
        excluded={"thermal": ("lower",)},
    )
    with pytest.raises(
        ValueError,
        match=r"ThermalContact surface 'lower__upper' has the thermal domain on one "
        r"side only \(\d+ of its faces\), so it joins nothing.*Convection",
    ):
        gfem.solve(model, gfem.SteadyThermal(), options=direct(1))


@pytest.mark.parametrize(
    "other",
    [
        gfem.FixedTemperature("lower__upper", temperature=400.0),
        gfem.HeatFlux("lower__upper", flux=10.0),
        gfem.ThermalContact("lower__upper", resistance=0.1),
    ],
    ids=["fixed", "flux", "contact"],
)
def test_a_contact_surface_takes_no_other_thermal_condition(slab, other):
    with pytest.raises(
        ValueError,
        match=r"Surface 'lower__upper' has a gfem.ThermalContact and a "
        r"gfem\.\w+: a contact surface takes no other thermal condition",
    ):
        _slab_model(slab).replace(boundaries=[*_slab_model(slab).boundaries, other])


def test_a_heat_source_on_a_contact_face_is_refused(slab):
    # a face density (a conductor sheet's Joule heat, from an electromagnetic
    # result) on the contact's triangles: which side takes it is undetermined,
    # so the check that reads each solve's loads refuses it
    from gfem._engine.thermal import _check_heat_inside

    active = np.ones(len(np.asarray(slab.tetrahedra)), bool)
    density = np.zeros(len(active))
    face = np.zeros(len(np.asarray(slab._topology.surface_tags)))
    face[np.asarray(slab.elements("lower__upper"))] = 2.0
    with pytest.raises(
        ValueError,
        match=r"A heat source puts .* W on contact surface 'lower__upper', and "
        r"which side of the contact takes it is undetermined\. Heat a region",
    ):
        _check_heat_inside(slab, active, density, face, ("lower__upper",))


def test_node_gradients_with_a_contact_are_refused(slab):
    def objective(nodes):
        mesh = gfem.Mesh(nodes, slab._topology)
        result = gfem.solve(_slab_model(mesh), gfem.SteadyThermal(), options=direct(1))
        return gfem.region_mean(result.temperature, "upper")

    with pytest.raises(
        gfem.errors.NonDifferentiableError,
        match=r"mesh node coordinates \(shape gradients\) are not available",
    ):
        jax.grad(objective)(jnp.asarray(slab.nodes))


@pytest.mark.parametrize("solver", ["bddc_gmres", "pmg_gmres"])
def test_an_iterative_solver_is_refused_with_a_contact(slab, solver):
    options = gfem.SolverOptions(order=1, linear_solver=solver)
    with pytest.raises(NotImplementedError, match=r"ThermalContact.*direct"):
        gfem.solve(_slab_model(slab), gfem.SteadyThermal(), options=options)


def test_heat_flow_of_a_model_with_a_contact_is_refused(slab):
    result = gfem.solve(_slab_model(slab), gfem.SteadyThermal(), options=direct(1))
    with pytest.raises(
        NotImplementedError,
        match=r"gfem.heat_flow does not support.*"
        r"ThermalContact.*surface 'lower__upper'.*conductivity t / R_c",
    ):
        gfem.heat_flow(result, "top", model=_slab_model(slab))


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_a_resistance_that_is_not_positive_and_finite_is_refused(slab, value):
    with pytest.raises(ValueError, match="resistance"):
        _slab_model(slab, r=value)


def test_a_contact_on_a_two_dimensional_mesh_names_the_cross_section_slab(tmp_path):
    from strip2d import write_strip

    mesh = gfem.Mesh.from_gmsh(write_strip(tmp_path / "strip.msh"), length_unit="um")
    with pytest.raises(NotImplementedError, match=r"ThermalContact.*2D mesh"):
        gfem.Model(
            mesh,
            materials={n: gfem.Material(eps_r=2.0) for n in "abc"},
            boundaries=(gfem.ThermalContact("ab", resistance=1.0),),
        )


def test_an_electro_thermal_with_a_contact_is_refused(slab):
    material = gfem.Material(eps_r=1.0, conductivity=50.0, thermal_conductivity=K1)
    model = gfem.Model(
        slab,
        materials={"lower": material, "upper": material},
        boundaries=_slab_model(slab).boundaries,
    )
    problem = gfem.ElectroThermal({"a": "bottom"}, "top", voltage=1.0)
    with pytest.raises(
        NotImplementedError,
        match=r"ElectroThermal does not support gfem.ThermalContact",
    ):
        gfem.solve(model, problem, options=direct(1))


def test_a_contact_resistance_is_a_kind_apart_from_an_impedance_resistance(slab):
    from gfem._adjoint.solve_vjp import input_kind

    impedance = gfem.Impedance("top", resistance=50.0)
    model = gfem.Model(
        slab,
        materials=_slab_model(slab).materials,
        boundaries=[gfem.ThermalContact("lower__upper", resistance=RC), impedance],
    )
    path = [jax.tree_util.GetAttrKey("boundaries"), jax.tree_util.SequenceKey(0)]
    contact = [*path, jax.tree_util.GetAttrKey("resistance")]
    path[1] = jax.tree_util.SequenceKey(1)
    ohms = [*path, jax.tree_util.GetAttrKey("resistance")]
    assert input_kind(contact, "model", model) == ("boundary", 0, "contact_resistance")
    assert input_kind(ohms, "model", model) == ("boundary", 1, "resistance")


# --- a contact reaching an active-excluded interface ------------------------------

#: A 4 x 4 x 8 cell box: ``air`` (excluded) on x < 0.5, the two layers on x > 0.5,
#: ``wall`` the interface at x = 0.5 where the contact's rim ends.
_RIM_EDGES = (np.linspace(0, 1, 5), np.linspace(0, 1, 5), np.linspace(0, 2, 9))
_EPS = 1e-9


def _rim_surface(c):
    if abs(c[0] - 0.5) < _EPS:
        return "wall"
    if c[0] < 0.5:
        return "outer"
    for name, z in (("bottom", 0.0), ("top", 2.0), ("lower__upper", 1.0)):
        if abs(c[2] - z) < _EPS:
            return name
    return "side"


def _rim_mesh(path, *, carved, flip):
    def volume(c):
        if c[0] < 0.5:
            return None if carved else "air"
        return "upper" if c[2] > 1 else "lower"

    build = sm.carve if carved else sm.structured
    nodes, tets, names, tris, tri_names = build(_RIM_EDGES, volume, _rim_surface)
    if flip:
        # reverse the winding of the wall triangles: which side the mesh lists
        # first for them changes, the geometry does not
        on_wall = np.array([n == "wall" for n in tri_names])
        tris = tris.copy()
        tris[on_wall] = tris[on_wall][:, [0, 2, 1]]
    return _mesh(path, (nodes, tets, names, tris, tri_names))


def _rim_model(mesh, wall, *, excluded):
    materials = {
        "lower": gfem.Material(eps_r=1.0, thermal_conductivity=K1),
        "upper": gfem.Material(eps_r=1.0, thermal_conductivity=K2),
    }
    if excluded:
        materials["air"] = gfem.Material(eps_r=1.0)
    return gfem.Model(
        mesh,
        materials=materials,
        boundaries=[
            gfem.FixedTemperature("bottom", temperature=T0),
            wall,
            gfem.HeatFlux("top", flux=FLUX),
            gfem.ThermalContact("lower__upper", resistance=RC),
        ],
        **({"excluded": {"thermal": ("air",)}} if excluded else {}),
    )


RIM_WALLS = {
    "fixed": gfem.FixedTemperature("wall", temperature=T0),
    "convection": gfem.Convection("wall", coefficient=50.0, ambient=T0),
    "flux": gfem.HeatFlux("wall", flux=300.0),
}


@pytest.mark.parametrize("flip", [False, True], ids=["wound", "reversed"])
@pytest.mark.parametrize("wall", list(RIM_WALLS))
def test_a_condition_on_the_active_excluded_interface_at_the_rim_is_the_carved_problem(
    tmp_path, wall, flip
):
    # The excluded mesh and the mesh with ``air`` cut away are the same discrete
    # problem, so the direct solves differ by kappa eps of the free operator
    # relative to the field scale. Order 1 on 4 x 4 x 8 cells has kappa well
    # below 1e4 (the slab's is 5e2), so below 1e4 * 2.2e-16 = 2e-12; the gate is
    # rtol 1e-10. Both solves ran the same operations in the same order: the
    # measured difference is 0 K at these points. A condition landing on the
    # excluded copy of a rim node moves the field by 3 K instead.
    full = _rim_mesh(tmp_path / "full.msh", carved=False, flip=flip)
    cut = _rim_mesh(tmp_path / "cut.msh", carved=True, flip=flip)
    a = gfem.solve(
        _rim_model(full, RIM_WALLS[wall], excluded=True),
        gfem.SteadyThermal(),
        options=DIRECT,
    )
    b = gfem.solve(
        _rim_model(cut, RIM_WALLS[wall], excluded=False),
        gfem.SteadyThermal(),
        options=DIRECT,
    )
    z = np.array([0.3, 0.999, 1.001, 1.5, 1.9])
    for x in (0.51, 0.55, 0.75):
        p = np.stack([np.full_like(z, x), np.full_like(z, 0.5), z], 1)
        got, want = np.asarray(a.temperature.at(p)), np.asarray(b.temperature.at(p))
        assert np.abs(got - want).max() <= 1e-10 * np.abs(want).max()


# --- a curved mesh has no contact path ---------------------------------------------


def test_a_contact_on_a_curved_mesh_is_refused():
    from pathlib import Path

    curved = gfem.Mesh.from_gmsh(
        Path(__file__).parent / "data" / "cell_order2.msh", length_unit="m"
    )
    assert curved.curved
    model = gfem.Model(
        curved,
        materials={
            r: gfem.Material(eps_r=1.0, thermal_conductivity=K1) for r in curved.volumes
        },
        boundaries=[
            gfem.FixedTemperature("xlo", temperature=T0),
            gfem.ThermalContact("wall", resistance=RC),
        ],
    )
    with pytest.raises(gfem.CurvedMeshUnsupportedError, match="ThermalContact"):
        gfem.solve(model, gfem.SteadyThermal(), options=DIRECT)
