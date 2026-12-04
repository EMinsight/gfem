r"""Mode-field gradients on periodic ($\Gamma$) and Bloch eigenmode solves.

A participation ratio and the normalized field (a projection
$\operatorname{Re}(c^T e)$, and `Field.at` readings) of a damped, periodic
cell differentiate against central finite differences, by the permittivity,
the conductivity, the sheet fill and the node coordinates, plain at $\Gamma$
and at a generic Bloch wave vector (not the zone edge, whose $P$ is real and
would not exercise the transposed adjoint), lossless and lossy. Further
cells: the principal and sheet participations, a lumped port's $Q$ and
participation, and a slab with wave ports and no wave vector.

Step and tolerance of a central difference of $f$: the error is
$E(h) = h^2 |f'''| / 6 + \epsilon_f / h$ (truncation plus the solve's noise
$\epsilon_f$, the solution's change between `eigen_tolerance` 1e-10 and
1e-12, floored at $10^{-15} |f|$), minimal at
$h^* = (3 \epsilon_f / |f'''|)^{1/3}$. $|f'''|$ comes from two central
differences below any gauge switch, $D(h) = f' + h^2 f'''/ 6$. Each cell's
$h$ is $h^*$ rounded, and its tolerance is $3 E(h^*) / |f'|$ (a factor 3 over
the model, which reproduces the measured errors from $h = 10^{-1}$ to
$10^{-3}$ to three digits); the numbers are in the cells below.

The Bloch phase convention makes the largest solve-space coefficient real and
positive. Its index is locally constant but switches, with a relative margin
of about $2\times10^{-5}$, along some directions within
$|h| \le 10^{-3}$; a phase-sensitive reading differenced across a switch is
off by $O(1)$ while the derivative between switches is exact. So every
phase-sensitive Bloch cell asserts the index of the largest field coefficient
is the same at $p_0$ and $p_0 \pm h d$; phase-invariant readings (the ratios,
$|E|^2$) are smooth through switches.
"""

import math

import bloch_port_cases as bp
import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest
import structured_meshes as sm
from anisotropy import TILTED

import gfem
from gfem._sign import largest_entry

MM = pc.MM
#: The probe point of the ``Field.at`` readings, m.
POINT = (3.1 * MM, 1.3 * MM, 0.37 * MM)
DIRECT = gfem.SolverOptions(linear_solver="direct", eigen_tolerance=1e-10)
PLAIN = {"target": 14e9, "wave_vector": None}
BLOCH = {"target": 7e9, "wave_vector": pc.EG_K}


@pytest.fixture(scope="module")
def split(tmp_path_factory):
    """The cell split at x = 5 mm into ``core`` and ``clad`` (a non-trivial share)."""
    edges = tuple(
        np.linspace(0.0, s, n + 1)
        for s, n in zip((pc.EG_A, pc.EG_B, pc.EG_H), (8, 2, 2), strict=True)
    )
    cell = sm.periodic_cell(edges, volume=lambda c: "core" if c[0] < 5.0 else "clad")
    path = sm.write_msh22(tmp_path_factory.mktemp("split") / "cell.msh", cell)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


@pytest.fixture(scope="module")
def sheet_cell(tmp_path_factory):
    return pc.eigen_cell_mesh(tmp_path_factory.mktemp("sheet"))


def _split_model(mesh, eps_core, eps_clad, sigma=None):
    """Periodic in x and y, PEC in z; ``sigma``: (core, clad) conductivities."""
    core, clad = (None, None) if sigma is None else sigma
    return gfem.Model(
        mesh,
        materials={
            "core": gfem.MaterialField(eps_r=eps_core, conductivity=core),
            "clad": gfem.MaterialField(eps_r=eps_clad, conductivity=clad),
        },
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
            gfem.PEC("z_min"),
            gfem.PEC("z_max"),
        ],
    )


class Split:
    """The split cell's design (ramps) and solve, plain or Bloch, lossy or not."""

    def __init__(self, mesh, mode, *, lossy):
        self.mesh, self.mode, self.lossy = mesh, mode, lossy
        nc, nl = len(mesh.elements("core")), len(mesh.elements("clad"))
        self.eps = np.linspace(3.5, 4.5, nc)
        self.clad = jnp.asarray(np.linspace(2.0, 2.5, nl))
        self.sigma = np.linspace(0.02, 0.06, nc)
        self.sigma_clad = jnp.asarray(np.full(nl, 0.02))

    def solve(self, eps=None, sigma=None, mesh=None):
        eps = self.eps if eps is None else eps
        sigma = self.sigma if sigma is None else sigma
        damping = (sigma, self.sigma_clad) if self.lossy else None
        model = _split_model(
            self.mesh if mesh is None else mesh, eps, self.clad, damping
        )
        problem = gfem.Eigenmode(n_modes=2, **self.mode)
        return gfem.solve(model, problem, options=DIRECT)


def _projection(coefficients, seed_rng, scale_to):
    r"""A random complex cotangent $c$ with $\operatorname{Re}(c^T e)$ of order 10."""
    n = coefficients.shape[0]
    c = seed_rng.normal(size=n) + 1j * seed_rng.normal(size=n)
    return jnp.asarray(c / np.linalg.norm(scale_to) / math.sqrt(n) * 10)


def _check(f, p0, d, h, tol, *, guard=None, richardson=False):
    r"""$\mathrm{jacrev}(f)\, d$ equals a central difference at $h$ to relative `tol`.

    `guard(p)`: a value that must be the same at $p_0$ and $p_0 \pm h d$
    (the Bloch gauge's index): a difference across a switch is not a check.
    `richardson`: the extrapolation $(4 D(h/2) - D(h)) / 3$ of the central
    differences $D$ at $h$ and $h/2$ instead, whose truncation is
    $O(h^4)$ and noise at most $3 \epsilon_f / h$ (the guard then also holds
    at $p_0 \pm h d / 2$).
    """
    p0, d = jnp.asarray(p0), jnp.asarray(d)
    ad = np.asarray(jax.jacrev(f)(p0) @ d)
    steps = (h, h / 2) if richardson else (h,)
    if guard is not None:
        index = guard(p0)
        assert all(guard(p0 + s * d) == index == guard(p0 - s * d) for s in steps)

    def central(s):
        return (np.asarray(f(p0 + s * d)) - np.asarray(f(p0 - s * d))) / (2 * s)

    fd = (4 * central(h / 2) - central(h)) / 3 if richardson else central(h)
    rel = np.abs(fd - ad) / np.abs(ad)
    assert np.all(rel <= tol), (rel, ad, fd)


def _index(result):
    return largest_entry(np.asarray(result.e_fields[0].coefficients))


def _direction(rng, n, scale=1.0):
    d = rng.normal(size=n)
    return scale * d / np.abs(d).max()


CASES = {
    "gamma": (PLAIN, False),
    "gamma_lossy": (PLAIN, True),
    "bloch": (BLOCH, False),
    "bloch_lossy": (BLOCH, True),
}
#: Per case: the relative tolerance for eps (h = 1e-4), measured errors 1.8e-10
#: and 1.3e-10 (Γ), 1.3e-9 (Bloch), 2.8e-10 and 1.7e-10 (Γ lossy), 4.7e-9 and
#: 2.1e-9 (Bloch lossy); the budget 3 E(h*) / |f'| is 1e-8 at Γ and 2e-8 under
#: Bloch (|f'''| = 1e-4 to 2e-3, eps_f <= 1e-14, h* = 1.2e-4 to 3e-4).
EPS_TOL = {"gamma": 1e-8, "gamma_lossy": 1e-8, "bloch": 2e-8, "bloch_lossy": 2e-8}


@pytest.mark.parametrize("case", list(CASES))
def test_share_and_field_projection_by_permittivity(split, case):
    mode, lossy = CASES[case]
    cell = Split(split, mode, lossy=lossy)
    rng = np.random.default_rng(3)
    base = cell.solve(cell.eps)
    e0 = np.asarray(base.e_fields[0].coefficients)
    c = _projection(e0, rng, e0)
    d = _direction(rng, len(cell.eps))

    def objective(p):
        r = cell.solve(p)
        return jnp.stack(
            [r.bulk_participation["core"][0], jnp.real(c @ r.e_fields[0].coefficients)]
        )

    bloch = mode["wave_vector"] is not None
    _check(
        objective,
        cell.eps,
        d,
        1e-4,
        EPS_TOL[case],
        guard=(lambda p: _index(cell.solve(p))) if bloch else None,
    )


@pytest.mark.parametrize("case", ["gamma_lossy", "bloch_lossy"])
def test_share_and_field_projection_by_conductivity(split, case):
    # d in units of 0.01 S/m (the 0.02-0.06 ramp stays positive); |f'''| of
    # 1e-10 to 1e-8 and eps_f <= 1e-14 give h* = 1e-2, the budget 5e-8
    # (measured 8.0e-9 and 6.5e-10 at Γ, 6.8e-10 and 2.7e-10 under Bloch)
    mode, lossy = CASES[case]
    cell = Split(split, mode, lossy=lossy)
    rng = np.random.default_rng(3)
    base = cell.solve(cell.eps)
    e0 = np.asarray(base.e_fields[0].coefficients)
    c = _projection(e0, rng, e0)
    d = _direction(rng, len(cell.sigma), 0.01)

    def objective(p):
        r = cell.solve(sigma=p)
        return jnp.stack(
            [r.bulk_participation["core"][0], jnp.real(c @ r.e_fields[0].coefficients)]
        )

    bloch = mode["wave_vector"] is not None
    _check(
        objective,
        cell.sigma,
        d,
        1e-2,
        5e-8,
        guard=(lambda p: _index(cell.solve(sigma=p))) if bloch else None,
    )


@pytest.mark.parametrize("case", ["gamma_lossy", "bloch_lossy"])
def test_share_by_mid_plane_node_coordinates(split, case):
    # the mid-plane nodes move along z, each tie class (twins across the
    # pairs, the corners of both) as one. The quadratic remainder is
    # h^2 * 1.8e5 m^-2 (|f'''|/6 relative), eps_f 1e-14 relative: h* =
    # 8.5e-8 m, rounded to 1e-7 m; the budget 1.2e-8 (measured 8.3e-10 at
    # Γ, 2.2e-9 under Bloch). The share is phase-invariant: no gauge guard.
    mode, lossy = CASES[case]
    cell = Split(split, mode, lossy=lossy)
    nodes = np.asarray(split.imported_nodes)
    mid = np.isclose(nodes[:, 2], 0.5 * pc.EG_H * MM)
    labels = pc.coordinate_classes(split, (pc.EG_A * MM, pc.EG_B * MM, None))
    classes = np.unique(labels[mid])
    tied = jnp.asarray((labels[:, None] == classes[None, :]) & mid[:, None], float)
    x0 = jnp.asarray(nodes)
    tree = jax.tree_util.tree_structure(split)

    def objective(t):
        moved = jax.tree_util.tree_unflatten(tree, [x0.at[:, 2].add(tied @ t)])
        return cell.solve(mesh=moved).bulk_participation["core"][0:1]

    rng = np.random.default_rng(5)
    d = _direction(rng, len(classes))
    _check(objective, np.zeros(len(classes)), d, 1e-7, 1.2e-8)


@pytest.mark.parametrize("case", ["gamma", "gamma_lossy", "bloch", "bloch_lossy"])
def test_field_readings_by_permittivity(split, case):
    # Field.at: Re E_y and |E|^2 at a point, by eps at h = 1e-4; the budget
    # 1e-8 (measured 1.2e-10 and 2.3e-10 at Γ, 1.3e-9 / 4.4e-10 and 5.8e-11 /
    # 7.3e-11 under Bloch lossless / lossy, for Re E_y and |E|^2)
    mode, lossy = CASES[case]
    cell = Split(split, mode, lossy=lossy)
    p = jnp.asarray(POINT)

    def objective(e):
        v = cell.solve(e).e_fields[0].at(p)
        return jnp.stack([jnp.real(v[1]) / 1e3, jnp.sum(jnp.abs(v) ** 2) / 1e6])

    rng = np.random.default_rng(5)
    d = _direction(rng, len(cell.eps))
    bloch = mode["wave_vector"] is not None
    _check(
        objective,
        cell.eps,
        d,
        1e-4,
        2e-8 if bloch else 1e-8,
        guard=(lambda e: _index(cell.solve(e))) if bloch else None,
    )


@pytest.mark.parametrize("case", ["gamma", "bloch"])
def test_field_readings_by_sheet_fill(sheet_cell, case):
    # the damped cell with a resistive sheet. |E(p)|^2 (phase-invariant): at
    # Γ h = 1e-4 to 3e-8 (measured 1.8e-9). Under Bloch |f'| is only 1.7e-3
    # |f|, so the solve's round-off weighs: eps_f / |f'| = 5e-12 (8e-15 |f|;
    # the most of rel * h at h = 1e-5 to 1e-4, which varies from run to run
    # and does not fall from eigen_tolerance 1e-10 to 1e-12), the truncation
    # h^2 * 0.095 relative (8.5e-7 and 9.3e-8 at h = 3e-3 and 1e-3): h* =
    # (3 eps_f / |f'''|)^(1/3) = 3e-4, E(h*) / |f'| = 8.6e-9 + 1.7e-8, the
    # tolerance 3 E = 7.6e-8, rounded to 8e-8 (measured 4.6e-10 to 2e-8; at
    # h = 1e-4 the noise alone reaches 5e-8, measured 4.1e-8). Re E_y,
    # relative to |f'|: at Γ h = 1e-3 to 5e-7 (measured 9.4e-8). Under Bloch
    # Re E_y is 1/73 of |E_y|, so its relative noise is large: eps_f / |f'|
    # = 5e-10 (the most measured, by central differences at h = 5e-5 and
    # 1e-4, eigen_tolerance 1e-10 and 1e-12 alike); the truncation h^2 * 2.7
    # (|f'''| = 60; measured 4.2e-5, 1.1e-5, 2.8e-6 at h = 4e-3, 2e-3, 1e-3).
    # A central difference cannot reach 4e-6 (h* = 4.5e-4, 3 E(h*) = 5e-6);
    # the Richardson extrapolation of h = 2e-3 and 1e-3 can: noise at most
    # 3 eps_f / h = 7.5e-7, an h^4 remainder at most 1e-7 (the spread of the
    # extrapolations from 4e-3 and from 2e-3), tolerance 3 E = 2.6e-6,
    # rounded to 3e-6 (measured 1.1e-7), with the gauge's index held at the
    # four points.
    bloch = case == "bloch"
    mode = BLOCH if bloch else PLAIN
    design = pc.eigen_cell_design(sheet_cell)
    p = jnp.asarray(POINT)

    def solve(fill):
        model = pc.eigen_cell(sheet_cell, design["eps"], design["sigma"], fill)
        return gfem.solve(model, gfem.Eigenmode(n_modes=2, **mode), options=DIRECT)

    def reading(fill):
        v = solve(fill).e_fields[0].at(p)
        return jnp.stack([jnp.real(v[1]) / 1e3, jnp.sum(jnp.abs(v) ** 2) / 1e6])

    x0 = jnp.asarray(design["fill"])
    rng = np.random.default_rng(7)
    d = _direction(rng, len(x0))
    _check(
        lambda f: reading(f)[1:],
        x0,
        d,
        3e-4 if bloch else 1e-4,
        8e-8 if bloch else 3e-8,
    )
    _check(
        lambda f: reading(f)[:1],
        x0,
        d,
        2e-3 if bloch else 1e-3,
        3e-6 if bloch else 5e-7,
        guard=(lambda f: _index(solve(f))) if bloch else None,
        richardson=bloch,
    )


@pytest.mark.parametrize("case", ["gamma", "gamma_lossy", "bloch", "bloch_lossy"])
def test_field_readings_by_node_coordinates(split, case):
    # Field.at at POINT, by the mid-plane tie classes along z (as the share
    # above). The point sits 0.13 mm from the mid-plane and 0.2 mm from the
    # nearest cell face, far over the 1e-7 m steps, so no element changes.
    # Γ: Re E_y and |E|^2, remainder h^2 * 1.3e5 m^-2 (relative; 1.3e-7 at
    # h = 1e-6), noise eps_f <= 4e-16 (the h = 1e-8 error 4e-8): h* = 1.2e-7,
    # rounded to 1e-7 m, budget 3 E(h*) = 1.5e-8 (measured 7.9e-10 and
    # 4.9e-10 lossless, 3.0e-9 and 8.2e-10 lossy, for Re E_y and |E|^2).
    # Bloch: |E|^2 only (phase-invariant). Remainder 3.5e5 m^-2, noise 1e-14
    # (the h = 1e-7 error 9e-8), h* = 2.6e-7 rounded to 3e-7 m, budget
    # 3 E(h*) = 2e-7 (measured 3.2e-8 lossless, 1.6e-8 lossy). Re E_y is not
    # read: its gauge index switches within 3e-8 m along this direction.
    mode, lossy = CASES[case]
    cell = Split(split, mode, lossy=lossy)
    bloch = mode["wave_vector"] is not None
    nodes = np.asarray(split.imported_nodes)
    mid = np.isclose(nodes[:, 2], 0.5 * pc.EG_H * MM)
    labels = pc.coordinate_classes(split, (pc.EG_A * MM, pc.EG_B * MM, None))
    classes = np.unique(labels[mid])
    tied = jnp.asarray((labels[:, None] == classes[None, :]) & mid[:, None], float)
    x0 = jnp.asarray(nodes)
    tree = jax.tree_util.tree_structure(split)
    p = jnp.asarray(POINT)

    def solve(t):
        moved = jax.tree_util.tree_unflatten(tree, [x0.at[:, 2].add(tied @ t)])
        return cell.solve(mesh=moved)

    def objective(t):
        v = solve(t).e_fields[0].at(p)
        both = jnp.stack([jnp.real(v[1]) / 1e3, jnp.sum(jnp.abs(v) ** 2) / 1e6])
        return both[1:] if bloch else both

    d = _direction(np.random.default_rng(5), len(classes))
    _check(
        objective,
        np.zeros(len(classes)),
        d,
        3e-7 if bloch else 1e-7,
        2e-7 if bloch else 1.5e-8,
    )


def _biaxial_split(mesh, eps, clad, axes):
    """The split cell, "core" biaxial on ``axes`` (principal values 1, 0.7, 1.4)."""
    return gfem.Model(
        mesh,
        materials={
            "core": gfem.MaterialField(
                axes=axes, eps_r=eps[:, None] * np.array([1.0, 0.7, 1.4])
            ),
            "clad": gfem.MaterialField(eps_r=clad),
        },
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
            gfem.PEC("z_min"),
            gfem.PEC("z_max"),
        ],
    )


@pytest.mark.parametrize("case", ["gamma", "bloch"])
def test_principal_participation_by_permittivity(split, case):
    # "core" biaxial on tilted axes: a weighted sum of its three principal
    # shares and its bulk share, by the eps ramp at h = 1e-4. Remainder
    # h^2 * 1.6e-2 (1.4e-7 at h = 3e-3), noise 7e-15 (the h = 1e-5 error
    # 7e-10): h* = 6e-5 at Γ, 1.5e-4 under Bloch (remainder 8.9e-3, noise
    # 6e-14); both rounded to 1e-4, budget 3 E(1e-4) = 7e-10 at Γ and 2e-9
    # under Bloch (measured 1.7e-10 and 1.6e-10 at Γ, 3.8e-10 and 1.1e-10
    # under Bloch, for the principal and bulk shares).
    mode = CASES[case][0]
    mesh = split
    nc, nl = len(mesh.elements("core")), len(mesh.elements("clad"))
    clad = jnp.asarray(np.linspace(2.0, 2.5, nl))
    weights = jnp.array([1.0, -0.6, 0.8])

    def objective(eps):
        model = _biaxial_split(mesh, eps, clad, TILTED)
        r = gfem.solve(model, gfem.Eigenmode(n_modes=2, **mode), options=DIRECT)
        return jnp.stack(
            [
                jnp.dot(weights, r.principal_participation["core"][0]),
                r.bulk_participation["core"][0],
            ]
        )

    d = _direction(np.random.default_rng(5), nc)
    _check(
        objective,
        np.linspace(3.5, 4.5, nc),
        d,
        1e-4,
        7e-10 if case == "gamma" else 2e-9,
    )


@pytest.mark.parametrize("case", ["gamma", "bloch"])
def test_sheet_participation_by_fill(sheet_cell, case):
    # an inductive sheet (1 nH per square) on the damped cell's sheet plane:
    # its participation (mode 1 at Γ, mode 0 under Bloch) by the per-face
    # fill, relative to |f'|. Remainder C h^2 with C = 0.70 at Γ and 1.68
    # under Bloch (7.0e-5 and 1.7e-4 at h = 1e-2). The solve's round-off
    # eps_f = 2e-16 (1.5e-15 |f| under Bloch; the value differs by 1.8e-16
    # between 1 and 4 threads, the repeats at one thread by <= 2.8e-16 at Γ)
    # weighs eps_f / (h |f'|), |f'| = 1.6e-2 at Γ and 2.1e-3 under Bloch:
    # 3e-9 at h = 3e-5 under Bloch, measured 3.2e-9 on 4 threads (CI saw
    # 4.6e-9 against the old 4e-9). Γ: h* = (eps_f / (2 C |f'|))^(1/3) =
    # 2.4e-5, rounded to 3e-5, E = 1.3e-9, tolerance 3 E = 4e-9 (measured
    # 3e-10 to 1.6e-9). Bloch: h* = 3e-5 would leave E = 4.6e-9 with the
    # noise at its worst, so h = 1e-4 (E = 1.7e-8 + 1e-9 noise, measured
    # 1.7e-8), tolerance 3 E = 5e-8.
    mode = CASES[case][0]
    index = 1 if case == "gamma" else 0
    n = len(sheet_cell.elements("cell"))
    faces = len(sheet_cell.elements("sheet"))

    def objective(fill):
        model = gfem.Model(
            sheet_cell,
            materials={"cell": gfem.MaterialField(eps_r=np.linspace(3.5, 4.5, n))},
            boundaries=[
                gfem.Periodic(("x_min", "x_max")),
                gfem.Periodic(("y_min", "y_max")),
                gfem.PEC("z_min"),
                gfem.PEC("z_max"),
                gfem.Impedance(
                    "sheet", inductance=1e-9, fill=gfem.SheetField(fill=fill)
                ),
            ],
        )
        r = gfem.solve(model, gfem.Eigenmode(n_modes=2, **mode), options=DIRECT)
        return r.sheet_participation["sheet"][index : index + 1]

    rng = np.random.default_rng(7)
    _check(
        objective,
        rng.uniform(0.5, 1.0, faces),
        _direction(rng, faces),
        3e-5 if case == "gamma" else 1e-4,
        4e-9 if case == "gamma" else 5e-8,
    )


@pytest.fixture(scope="module")
def port_cell(tmp_path_factory):
    """The (10, 3, 1) mm cell with a lumped-port sheet at x = 5 mm."""
    edges = tuple(
        np.linspace(0.0, s, n + 1)
        for s, n in zip((pc.EG_A, pc.EG_B, pc.EG_H), (8, 2, 2), strict=True)
    )
    cell = sm.periodic_cell(edges, sheets=(("port", 5.0),))
    path = sm.write_msh22(tmp_path_factory.mktemp("port") / "cell.msh", cell)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


@pytest.mark.parametrize("case", ["gamma", "bloch"])
def test_lumped_port_q_and_participation_by_permittivity(port_cell, case):
    # A lumped port (2 kohm, 1 nH, 10 fF) across the cell at x = 5 mm: its Q
    # and its participation (mode 1 at Γ, where mode 0 is the port's own
    # near-static mode with Q 3e30; mode 0 under Bloch) by the eps ramp. Q is
    # scaled by 1e-2. Γ: remainder h^2 * 6.4e-3, noise 6e-14 (the h = 1e-5
    # error 6e-9): h* = 1.7e-4, rounded to 1e-4, budget 3 E(1e-4) = 2e-9
    # (measured 7.0e-10 and 7.5e-10). Bloch: the participation is small
    # (1e-4 against a value of 0.13), so noise is large, 2e-12 relative to
    # |f'|, and the remainder h^2 * 5.5e-2: h* = 2.6e-4, rounded to 3e-4,
    # budget 3.5e-8 (measured 1.1e-9 and 2.0e-10).
    mode = CASES[case][0]
    index = 1 if case == "gamma" else 0
    n = len(port_cell.elements("cell"))

    def objective(eps):
        model = gfem.Model(
            port_cell,
            materials={"cell": gfem.MaterialField(eps_r=eps)},
            boundaries=[
                gfem.Periodic(("x_min", "x_max")),
                gfem.Periodic(("y_min", "y_max")),
                gfem.PEC("z_min"),
                gfem.PEC("z_max"),
            ],
            ports=[
                gfem.LumpedPort(
                    "p1",
                    "port",
                    "+z",
                    resistance=2000.0,
                    inductance=1e-9,
                    capacitance=1e-14,
                )
            ],
        )
        r = gfem.solve(model, gfem.Eigenmode(n_modes=2, **mode), options=DIRECT)
        return jnp.stack([r.q_port["p1"][index] / 1e2, r.participation["p1"][index]])

    d = _direction(np.random.default_rng(5), n)
    _check(
        objective,
        np.linspace(3.5, 4.5, n),
        d,
        1e-4 if case == "gamma" else 3e-4,
        2e-9 if case == "gamma" else 3.5e-8,
    )


@pytest.mark.filterwarnings("ignore::gfem.errors.UnrequestedPortModeWarning")
def test_wave_port_slab_share_and_field_projection_by_permittivity(tmp_path):
    # The slab with two wave ports and no wave vector (a Γ eigenmode, target
    # 13 GHz, lossy): mode 0's share of the "inner" layer (which touches no
    # port face) and the projection Re(c^T e), by that layer's real eps ramp
    # (the loss factor 1 - 0.02i held), at h = 1e-3. Remainders h^2 * 2.6e-3
    # and 6e-3 (2.4e-8 and 5.5e-8 at h = 3e-3), noise 3.3e-14 and 2.4e-12
    # (the h = 1e-5 errors 3.3e-9 and 2.4e-7): h* = 1.8e-4 and 5.8e-4, so
    # h = 1e-3 for both, budget 3 E(1e-3) = 2.5e-8 (measured 2.6e-9 and
    # 5.0e-9). The phase is the energy-and-B normalization (no gauge index).
    mesh = bp.slab_mesh(tmp_path)
    base = bp.slab_model(mesh, path=bp.P1_PATH)
    problem = gfem.Eigenmode(target=bp.F0, n_modes=2, wave_vector=None)
    n = len(mesh.elements("inner"))
    e0 = np.asarray(gfem.solve(base, problem, options=DIRECT).e_fields[0].coefficients)
    c = _projection(e0, np.random.default_rng(3), e0)

    def objective(eps):
        model = base.with_material("inner", gfem.MaterialField(eps_r=eps * (1 - 0.02j)))
        r = gfem.solve(model, problem, options=DIRECT)
        return jnp.stack(
            [
                r.bulk_participation["inner"][0],
                jnp.real(c @ r.e_fields[0].coefficients),
            ]
        )

    _check(
        objective,
        np.random.default_rng(1).uniform(3.5, 4.5, n),
        _direction(np.random.default_rng(5), n),
        1e-3,
        2.5e-8,
    )
