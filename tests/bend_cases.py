r"""Bent port mode cases: exact references and the structured sections that meet them.

Three families have exact (Bessel) solutions of the bent guide at real
frequency:

- ``wr90``: the H-plane bend of a vacuum WR-90 rectangular guide, PEC all
  round, the TE10-like mode, $\nu$ real;
- ``line``: a bent parallel-plate line with $E$ in the bend plane (PEC walls
  at $R \mp a/2$, PMC planes in $y$), a TEM-like whispering-gallery mode,
  $\nu$ real;
- ``slab``: a leaky bent dielectric slab (core 2.0, cladding 1.444, width
  0.6 um, 1.55 um, constant indices) between a PEC wall at $x = -1.5$ um and
  a perfectly matched layer on $[2.5, 3.5]$ um; $\nu = -i\gamma R$ complex
  (Ey: PEC planes in $y$; Hy: PMC planes).

The references are 30-60 digit Bessel/Hankel roots of the matching
determinant (``mpmath``), derivatives by a 5-point finite difference of the
root at 60 digits, so every literal is exact to the digits written.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import structured_meshes as sm
from rect2d import write_rect

import gfem

C0 = 299792458.0

# ---- WR-90 H-plane: a = 22.86 mm (bend plane), b = 10.16 mm, 10 GHz --------------
WR90_A, WR90_B = 22.86, 10.16  # mm
WR90_F = 10e9  # Hz
#: $R$ (mm) -> ($\nu$, $n_g$, $\beta_2$ in s^2/m): $\nu$ and $n_g$ from the Bessel
#: root of J_nu(k0 r1) Y_nu(k0 r2) - Y_nu(k0 r1) J_nu(k0 r2) = 0 at 50 digits;
#: $\beta_2$ from a 60-digit 5-point difference of the root in k0.
WR90 = {
    20.0: (3.119479248175464139985494, 1.37948746042206, -2.39607596556203e-20),
    30.0: (4.717263705740480610170115, 1.34703629616968, -4.01031527520825e-20),
    60.0: (9.47945670452375776105301, 1.32987043118888, -4.98154433929138e-20),
}

# ---- E-in-plane parallel-plate line: a = 10 mm, b = 2.5 mm, 10 GHz ---------------
LINE_A, LINE_B = 10.0, 2.5  # mm
LINE_F = 10e9
#: $R$ (mm) -> $\nu$ of the TEM-like mode, from the Bessel root of the PEC
#: pair at $R \mp a/2$ (50 digits).
LINE = {
    10.0: 2.164036486250767491691,
    20.0: 4.224985258252037378612,
    40.0: 8.399936802955517966746,
}

#: $R$ (mm) -> exact $\mathrm{d}\gamma/\mathrm{d}R$ in 1/m^2 (purely imaginary: the
#: values written are $\mathrm{Im}$) of the 2D line ports: the Ez line of `WR90`
#: (a = 22.86 mm) and the Hz line of `LINE` (a = 10 mm), $\gamma = i\nu/R$ with
#: the reference arc through the guide's centre and $\nu$ the Bessel root of the
#: two entries above, by the implicit derivative $-F_R/F_\nu$ of the root of
#: the matching determinant (`mpmath`, 50 digits; 17 digits written).
LINE_DGAMMA_DR_EZ = {20.0: 230.13279616769986}
LINE_DGAMMA_DR_HZ = {10.0: -1409.8065919223304}

#: ($\mathrm{pol}$, $R$ in mm) -> junction $\tau^2$ between the straight mode of the
#: 2D line port and the bent one, $\tau^2 = (\gamma_a I_a + \gamma_b I_b)^2 /
#: (4\gamma_a\gamma_b S_a S_b)$ with $I_X = \int W_X u_a u_b\,\mathrm{d}t$ and
#: $S_X = \int W_X u_X^2\,\mathrm{d}t$, $W = 1/h = R/r$ on the bent mode and 1 on
#: the straight one. Ez: $a$ = `WR90_A`, $u_a = \sin(\pi x/a)$, $u_b = J_\nu(k_0 r)
#: Y_\nu(k_0 r_1) - Y_\nu(k_0 r) J_\nu(k_0 r_1)$ with the root $\nu$ of `WR90`;
#: Hz: $a$ = `LINE_A`, $u_a = 1$, $u_b = J_\nu(k_0 r) Y'_\nu(k_0 r_1) - Y_\nu(k_0 r)
#: J'_\nu(k_0 r_1)$ with the root of `LINE`; $\gamma_a = \mathrm{i}\beta$, $\gamma_b =
#: \mathrm{i}\nu/R$, $r_{1,2} = R \mp a/2$. 35-digit `mpmath` quadrature, 16 digits
#: written, $c = 299792458$ m/s.
LINE_TAU2 = {
    ("Ez", 20.0): 1.011313271882663,
    ("Ez", 30.0): 1.004663835626649,
    ("Ez", 60.0): 1.001115434118502,
    ("Hz", 10.0): 1.00721019816897,
    ("Hz", 20.0): 1.0019904522776,
    ("Hz", 40.0): 1.000505633371828,
}

# ---- leaky slab: 2.0 / 1.444, w = 0.6 um, lambda = 1.55 um -----------------------
SLAB = {"nco": 2.0, "ncl": 1.444, "w": 0.6, "x0": -1.5, "xp": 2.5, "d": 1.0}
SLAB_F = C0 / 1.55e-6
#: ($R$ in um, polarization) -> $\nu$ with the PEC wall at $x = -1.5$ um (45-digit
#: root of the 4x4 matching determinant; the open-slab root differs by less
#: than 3.4e-6).
SLAB_NU = {
    (3, "Ey"): 22.7539258235505 - 0.0567834637758j,
    (3, "Hy"): 22.02396730780945 - 0.142198291152j,
    (5, "Ey"): 37.47458292979335 - 0.00528818775788j,
    (5, "Hy"): 36.19966850858682 - 0.0261154878394j,
    (8, "Ey"): 59.7149372403172 - 9.18743995062e-5j,
    (8, "Hy"): 57.61370811017967 - 0.00140098463565j,
}
#: The closed slab line of `slab_line_model`: the 2.0 / 1.444 slab, PEC at
#: $x = -1.5$ and $+2.5$ um, $R$ = 5 um, 1.55 um. $\nu$ is the root of the 4x4
#: determinant of the Bessel solutions in the three layers ($u$ and $u'$
#: continuous for Ez; $u$ and $u'/\varepsilon_r$ for Hz, with $u = 0$ resp.
#: $u' = 0$ at the walls), 50 digits (`mpmath`), 17 digits written.
CLOSED_SLAB_NU = {"Ez": 37.534485964792164, "Hz": 36.222149836215046}
#: ($R$ = 5 um, polarization) -> ($n_g$, $\beta_2$ in ps^2/m), wall column, from a
#: 5-point difference of the root in k0 at 50 digits (steps 1e-5 and 1e-6 agree to
#: 20 digits).
SLAB_DISPERSION = {
    "Ey": (2.036182759171 + 0.002636507265j, 0.2933147844724933 - 0.0690794434315021j),
    "Hy": (2.048175251604 + 0.012985834292j, 0.6504514734134101 - 0.3212120447985576j),
}
#: ($R$ in um, polarization) -> exact $\mathrm{d}\gamma/\mathrm{d}R$ in 1/um^2
#: (open slab, implicit-function derivative of the root).
SLAB_DGAMMA_DR = {
    (5, "Hy"): -0.00578480250041 - 0.0252844751058j,
    (3, "Ey"): -0.0266710314495 - 0.0883628119408j,
}
#: ($R$ in um, polarization) -> junction $\tau^2$ between the straight mode of the
#: same section and the bent mode (30 digits).
SLAB_TAU2 = {
    (3, "Ey"): 0.924686545007 + 0.0398612203497j,
    (5, "Ey"): 0.966735072404 + 0.00466915543199j,
    (8, "Ey"): 0.988246863195 + 9.35239407337e-5j,
    (3, "Hy"): 0.92121329611 + 0.0845199388674j,
    (5, "Hy"): 0.953106322777 + 0.0189360834048j,
    (8, "Hy"): 0.982133746489 + 0.00121415293946j,
}
#: $|E_x / E_s|$ of the physical field of the Hy slab at $R = 5$ um, at the
#: cladding abscissas $x$ (um) of the bend's outward axis: the exact
#: $|\nu H_y / (r\,\partial_r H_y)|$ with $r = R + x$ and $H_y \propto
#: H^{(2)}_\nu(k_0 n_\mathrm{cl} r)$, $\nu$ the 14-digit `SLAB_NU` (30-digit
#: Hankel functions, `mpmath`; 13 digits written).
SLAB_FIELD_RATIO = {
    0.6: 2.905998149404,
    1.0: 3.967677228794,
    1.5: 2.652930646934,
    2.0: 1.837997280243,
    2.4: 1.506874916368,
}
#: Kerr $\gamma_\mathrm{NL}$ of the exact bent modes, per unit $n_2$ (1/(W m) per
#: m^2/W), vacuum with a Kerr index, 10 GHz, $\gamma_\mathrm{NL} = k_0c^2
#: \varepsilon_0^2 n_2/12 \int [2|E|^4 + |E\cdot E|^2]\,h\,\mathrm{d}A / P^2$ with
#: the Bessel mode, $h = r/R$ and $P$ the physical power: 40-digit `mpmath`
#: quadrature of the closed form at the roots of `WR90` and `LINE` (16 digits
#: written; $\varepsilon_0 = 1/(\mu_0c^2)$, $\mu_0 = 1.25663706212\times10^{-6}$).
#: H: the WR-90 H-plane bend ($R$ in mm); E: the parallel-plate line ($R$ in mm).
KERR_H = {
    20.0: 2598691.648756385,
    30.0: 2466338.058624144,
    60.0: 2396438.959541749,
}
KERR_E = {
    10.0: 10107616.99701453,
    20.0: 8756295.722082433,
    40.0: 8472972.015889645,
}
#: Whispering-gallery slab, w = 2 um, R = 2 um ($n_\mathrm{eff} = 2.549 >
#: n_\mathrm{co}$): $\nu$ at 8 digits (the continuation recipe's pick).
WGM_NU = {"Ey": 20.66859418 - 0.06335274j, "Hy": 20.20448391 - 0.10560599j}
WGM_W = 2.0


def _seg(parts):
    """Grid lines from ``(start, end, cell)`` parts."""
    out = []
    for a, b, h in parts:
        n = max(1, round(np.ceil((b - a) / h - 1e-9)))
        out.append(np.linspace(a, b, n + 1))
    return np.unique(np.round(np.concatenate(out), 12))


def wr90_mesh(path: Path, nx: int = 6, ny: int = 2) -> Path:
    """WR-90 a x b in mm, PEC ``walls``, port ``p1`` at z = 0 (1 mm long)."""
    a, b = WR90_A, WR90_B
    edges = (np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1), np.array([0, 1.0]))
    eps = 1e-9

    def surface(c):
        if abs(c[2]) < eps:
            return "p1"
        if abs(c[0]) < eps or abs(c[0] - a) < eps:
            return "walls"
        if abs(c[1]) < eps or abs(c[1] - b) < eps:
            return "walls"
        return ""

    return sm.write_msh22(path, sm.structured(edges, lambda _: "air", surface))


def line_mesh(path: Path, nx: int = 8, ny: int = 1) -> Path:
    """Parallel-plate line a x b in mm: PEC ``walls`` at x = 0, a; PMC (free) in y."""
    a, b = LINE_A, LINE_B
    edges = (np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1), np.array([0, 1.0]))
    eps = 1e-9

    def surface(c):
        if abs(c[2]) < eps:
            return "p1"
        if abs(c[0]) < eps or abs(c[0] - a) < eps:
            return "walls"
        return ""

    return sm.write_msh22(path, sm.structured(edges, lambda _: "air", surface))


def slab_mesh(
    path: Path,
    pol: str,
    hcell: float = 0.1,
    *,
    xp: float | None = None,
    d: float | None = None,
    x0: float | None = None,
    hcore: float | None = None,
    w: float | None = None,
    inner_d: float = 0.0,
    outer_wall: bool = True,
    height: float = 0.1,
    dz: float = 0.1,
) -> Path:
    """The bent-slab section, x in [x0, xp + d] um, core ``|x| < w/2``.

    The layer lies beyond ``xp``. ``pol`` "Ey": PEC planes in y; "Hy": PMC
    (free). PEC on x = x0 and on the outer face (``outer_wall=False``: the
    outer face is free, i.e. PMC). ``d = 0`` makes no outer layer (the outer
    wall is the face at ``xp``); ``inner_d > 0`` adds a layer on
    ``[x0 - inner_d, x0]`` and moves the inner wall out to it.
    """
    xp = SLAB["xp"] if xp is None else xp
    d = SLAB["d"] if d is None else d
    x0 = SLAB["x0"] if x0 is None else x0
    w = SLAB["w"] if w is None else w
    hcore = hcell if hcore is None else hcore
    parts = [(x0, -w / 2, hcell), (-w / 2, w / 2, hcore), (w / 2, xp, hcell)]
    if inner_d > 0:
        parts.insert(0, (x0 - inner_d, x0, hcell))
    if d > 0:
        parts.append((xp, xp + d, hcell))
    xs = _seg(parts)
    xmin = xs[0]
    edges = (xs, np.array([0.0, height]), np.array([0.0, dz]))
    eps = 1e-9
    xmax = xs[-1]

    def volume(c):
        if (d > 0 and c[0] > xp) or (inner_d > 0 and c[0] < x0):
            return "pml"
        return "core" if abs(c[0]) < w / 2 else "clad"

    def surface(c):
        if abs(c[2]) < eps:
            return "p1"
        if abs(c[0] - xmin) < eps or (outer_wall and abs(c[0] - xmax) < eps):
            return "pec"
        if pol == "Ey" and (abs(c[1]) < eps or abs(c[1] - height) < eps):
            return "pec"
        return ""

    return sm.write_msh22(path, sm.structured(edges, volume, surface))


def wr90_model(path: Path, n2: float | None = None) -> gfem.Model:
    """The guide's model; ``n2`` (m^2/W) gives the vacuum a Kerr index."""
    mesh = gfem.Mesh.from_gmsh(path, length_unit="mm")
    air = gfem.Material() if n2 is None else gfem.Material(nonlinear_index=n2)
    return gfem.Model(
        mesh,
        materials={"air": air},
        boundaries=[gfem.PEC("walls")],
        ports=[gfem.WavePort("p1", "p1")],
    )


line_model = wr90_model


def slab_model(
    path: Path, r0: float = 1e-10, *, nco: float | None = None
) -> gfem.Model:
    mesh = gfem.Mesh.from_gmsh(path)
    clad = gfem.Material(eps_r=SLAB["ncl"] ** 2)
    nco = SLAB["nco"] if nco is None else nco
    materials = {"core": gfem.Material(eps_r=nco**2), "clad": clad}
    pml = None
    if "pml" in mesh.volumes:
        materials["pml"] = clad
        pml = gfem.PML("pml", target_reflection=r0)
    return gfem.Model(
        mesh,
        materials=materials,
        boundaries=[gfem.PEC("pec")],
        ports=[gfem.WavePort("p1", "p1")],
        pml=pml,
    )


def wr90_bend(radius_mm: float) -> gfem.Bend:
    """The bend about the guide's centre line (x = a/2, in the section's plane)."""
    return gfem.Bend(radius_mm * 1e-3, outward="+x", at=(WR90_A / 2 * 1e-3, 0.0, 0.0))


def line_bend(radius_mm: float) -> gfem.Bend:
    return gfem.Bend(radius_mm * 1e-3, outward="+x", at=(LINE_A / 2 * 1e-3, 0.0, 0.0))


def slab_bend(radius_um: float) -> gfem.Bend:
    return gfem.Bend(radius_um * 1e-6, outward="+x", at=(0.0, 0.0, 0.0))


def wr90_bend_m(radius: float) -> gfem.Bend:
    """`wr90_bend` with the radius in m (a value JAX may trace)."""
    return gfem.Bend(radius, outward="+x", at=(WR90_A / 2 * 1e-3, 0.0, 0.0))


def slab_bend_m(radius: float) -> gfem.Bend:
    """`slab_bend` with the radius in m (a value JAX may trace)."""
    return gfem.Bend(radius, outward="+x", at=(0.0, 0.0, 0.0))


def solve_mode(model, frequency, bend=None, *, order=3, **kwargs):
    """``gfem.solve`` of one bent (or straight) port mode, 1 thread, warnings kept."""
    options = gfem.SolverOptions(order=order, threads=1)
    problem = gfem.PortMode("p1", (frequency,), bend=bend, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gfem.UnabsorbedBendWarning)
        return gfem.solve(model, problem, options=options)


def nu_of(result, radius_m: float) -> complex:
    r"""$\nu = -i\gamma R$ of the first frequency (``gamma`` is in 1/m)."""
    return -1j * complex(np.asarray(result.gamma)[0]) * radius_m


def line_port_model(
    path: Path, a: float, *, nx: int = 8, core=None, wall: str = "pec"
) -> gfem.Model:
    """A 2D rectangle ``a`` x ``a / 4`` mm with the line port "bottom" at y = 0.

    Both ends of the port line are walls (``wall``: "pec" or "pmc", the east
    and west edges); the port's mode is along the line, from x = 0 to ``a``.
    ``core`` is the relative permittivity of the area, 1 for vacuum.
    """
    write_rect(path, a, a / 4, nx, 1)
    mesh = gfem.Mesh.from_gmsh(path, length_unit="mm")
    material = gfem.Material() if core is None else gfem.Material(eps_r=core)
    kind = gfem.PEC if wall == "pec" else gfem.PMC
    return gfem.Model(
        mesh,
        materials={"left": material, "right": material},
        boundaries=[kind("east"), kind("west")],
        ports=[gfem.WavePort("p1", "bottom")],
    )


def line_port_bend(radius_mm: float, a: float, outward: str = "+x") -> gfem.Bend:
    """The bend about the line's centre ``x = a / 2`` (mm), ``outward`` along it."""
    return gfem.Bend(radius_mm * 1e-3, outward=outward, at=(a / 2 * 1e-3, 0.0, 0.0))


def slab_line_model(path: Path, cell: float = 0.1) -> gfem.Model:
    """The `SLAB` section as a 2D strip (um): the line port "bottom" along x.

    ``x`` runs from the inner wall ``x0`` to the outer wall ``xp + d``; the
    core is ``|x| < w / 2`` and every cell is at most ``cell`` wide. Both ends
    of the line are PEC walls, the top edge is a wall too.
    """
    x0, x1 = SLAB["x0"], SLAB["xp"]  # the walls: -1.5 and 2.5 um
    w = SLAB["w"]
    xs = _seg([(x0, -w / 2, cell), (-w / 2, w / 2, cell), (w / 2, x1, cell)])
    height = 0.2
    nx = len(xs) - 1
    nid = lambda i, j: j * (nx + 1) + i + 1  # noqa: E731
    nodes = [(x, j * height) for j in range(2) for x in xs]
    tris = []
    for i in range(nx):
        tag = 1 if abs(0.5 * (xs[i] + xs[i + 1])) < w / 2 else 2
        n00, n10, n11, n01 = nid(i, 0), nid(i + 1, 0), nid(i + 1, 1), nid(i, 1)
        tris += [(tag, (n00, n10, n11)), (tag, (n00, n11, n01))]
    lines = [(11, (nid(i, 0), nid(i + 1, 0))) for i in range(nx)]
    lines += [(12, (nid(nx, 0), nid(nx, 1))), (14, (nid(0, 1), nid(0, 0)))]
    lines += [(13, (nid(i + 1, 1), nid(i, 1))) for i in range(nx)]
    names = {
        (2, 1): "core",
        (2, 2): "clad",
        (1, 11): "bottom",
        (1, 12): "east",
        (1, 13): "top",
        (1, 14): "west",
    }
    els = [f"2 2 {t} {t} {' '.join(map(str, c))}" for t, c in tris]
    els += [f"1 2 {t} {t} {' '.join(map(str, c))}" for t, c in lines]
    text = [
        "$MeshFormat",
        "2.2 0 8",
        "$EndMeshFormat",
        "$PhysicalNames",
        str(len(names)),
    ]
    text += [f'{d} {t} "{n}"' for (d, t), n in names.items()]
    text += ["$EndPhysicalNames", "$Nodes", str(len(nodes))]
    text += [f"{i} {float(x)!r} {float(y)!r} 0" for i, (x, y) in enumerate(nodes, 1)]
    text += ["$EndNodes", "$Elements", str(len(els))]
    text += [f"{i} {e}" for i, e in enumerate(els, 1)]
    text += ["$EndElements", ""]
    Path(path).write_text("\n".join(text), encoding="utf-8")
    mesh = gfem.Mesh.from_gmsh(path, length_unit="um")
    return gfem.Model(
        mesh,
        materials={
            "core": gfem.Material(eps_r=SLAB["nco"] ** 2),
            "clad": gfem.Material(eps_r=SLAB["ncl"] ** 2),
        },
        boundaries=[gfem.PEC("east"), gfem.PEC("west")],
        ports=[gfem.WavePort("p1", "bottom")],
    )
