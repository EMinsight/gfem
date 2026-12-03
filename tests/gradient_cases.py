"""Designs shared by the gradient tests (tests/verification).

The gradient verification matrix (tests/verification/test_gradient_matrix.py)
and the per-topic gradient tests around it build their models here, so a
matrix cell and the topic tests next to it differentiate the same design.
Every builder that writes a mesh takes the directory to write it to (a
pytest ``tmp_path_factory.mktemp`` directory).

- `layered_line`: a two-layer parallel-plate line, lumped ports, second-order
  absorbing side walls (driven and adaptive material gradients); first-order
  ones for fields with axes (`with_axes_fields`, on `anisotropy.TILTED`).
- `stack`, `capacitor`: two-layer capacitors (electrostatic material and
  shape gradients).
- `shape_line`: the two-layer line with a conductor top plate and a lossy,
  conducting lower layer (driven shape gradients).
- `wave_mesh` / `wave_line`: a two-layer line between wave ports with a
  design "core" away from the port faces.
- `hybrid_mesh` / `hybrid_line`: a line whose leads carry two hybrid modes,
  both requested at each end (a shared port surface), with the same "core";
  lossy leads with ``tan_delta`` (the matrix's ``shared_lossy`` variant).
- `sheet_mesh` / `sheet_line`: a parallel-plate line glued at mid-height,
  the interior surface "sheet" carrying a `gfem.SheetField`.
- `sheet_cavity` / `cavity_model`: a PEC cavity with a resistive sheet where
  TE101 is largest (eigenmode fill gradients).
- `resonator_mesh` / `terminated`, `layered_resonator`: line resonators
  terminated in resistors (eigenmode material and shape gradients).
- `mirrored_cavity`: a square-based PEC box whose mesh has the square's
  symmetry (an exactly degenerate pair); with ``corner``, a corner of it is a
  region of its own (an energy share), and `split_cavity` splits the pair.
- `junction_mesh` / `junction_line`: fixture J of the quantum-metrics
  cells, a two-layer line resonator with an inductive lumped port "jj"
  (participation ratios and their gradients), in its variants.
- `absorbing_guide`: a shorted guide ended by a second-order absorbing wall.
- `dispersive_mesh` / `dispersive_line`: a strip line whose "core" holds a
  permittivity law (`LAWS`), optionally behind absorbing walls (the blend
  cells put `BLEND_DIELECTRIC` and `BLEND_METAL` there); `scaled_law`
  normalizes a law's parameters for the law cells.
- `dispersive_resonator`: the layered resonator whose cover holds a law
  (`EIGEN_LAWS`), for the eigenmode law cells.
- `junction_law_line`: fixture J whose cover holds a lossy Lorentz law
  (`JUNCTION_LAW`), for the mode-field cells beside a law.
"""

import math
from pathlib import Path

import anisotropy
import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants as const
import structured_meshes as sm
from wave_port_cases import (
    A_MM,
    B_MM,
    C_B_MM,
    CASE_A,
    CASE_A3,
    CASE_A4,
    CASE_L,
    ROOT_A,
    ROOT_A4,
    ROOT_C20,
    ROOT_L,
)

import gfem
from gfem._boundaries import surfaces_of

#: The two layers of the line designs (name, thickness in mm).
LAYERS = (("sub", 0.5), ("cover", 0.5))
#: Weights of |S|^2 in the S objectives (not symmetric on purpose).
WEIGHTS = np.array([[1.0, 0.4], [-0.6, 1.5]])
#: Weights the real and the imaginary part of omega (GHz): frequency and loss.
OMEGA_WEIGHT = (1 - 30j) / (2 * math.pi * 1e9)
EPS0 = const.epsilon_0


def tight(solver: str, **kwargs) -> gfem.SolverOptions:
    """Order 2 on ``solver``, iterative solves to 1e-12 (gradient checks)."""
    return gfem.SolverOptions(order=2, linear_solver=solver, tolerance=1e-12, **kwargs)


def s_functional(s):
    """``<W, |S|^2> + Re(c S21)`` summed over frequencies, S (n_f, 2, 2)."""
    return jnp.sum(WEIGHTS * jnp.abs(s) ** 2) + jnp.sum(
        jnp.real((0.3 - 0.7j) * s[:, 1, 0])
    )


def _mesh(
    directory: Path, name: str, mesh: tuple, unit: str = "mm", rotation=None
) -> gfem.Mesh:
    if rotation is not None:
        mesh = anisotropy.rotate_mesh(mesh, rotation)
    path = sm.write_msh22(Path(directory) / name, mesh)
    return gfem.Mesh.from_gmsh(path, length_unit=unit)


# --- driven: the two-layer line ----------------------------------------------------


def layered_line(
    directory: Path, absorbing_order: int = 2, rotation=None
) -> gfem.Model:
    """Two layers between PEC plates, lumped ports, absorbing sides.

    Of ``absorbing_order``: second-order sides raise next to a field with
    axes, so the principal-value designs take first-order ones. With ``rotation``,
    a 3x3 rotation matrix, the line and its port directions are turned by
    it about the origin.
    """
    mesh = _mesh(
        directory,
        "line.msh",
        sm.strip_line(4.0, 2.0, 1.0, (4, 2, 1), layers=LAYERS),
        rotation=rotation,
    )
    up = "+z" if rotation is None else tuple(float(x) for x in rotation[:, 2])
    return gfem.Model(
        mesh,
        materials={"sub": gfem.Material(), "cover": gfem.Material()},
        boundaries=[
            gfem.PEC("bottom"),
            gfem.PEC("top"),
            gfem.Absorbing("side", order=absorbing_order),
        ],
        ports=[
            gfem.LumpedPort("p1", "port1", up),
            gfem.LumpedPort("p2", "port2", up),
        ],
    )


def line_design(line: gfem.Model, seed: int = 0):
    """Random P0 permittivity (lossy) and conductivity over both layers."""
    rng = np.random.default_rng(seed)
    n = len(line.mesh.tetrahedra)
    eps = rng.uniform(2.0, 6.0, n) * (1 - 0.02j)
    sigma = rng.uniform(0.5, 2.0, n)
    return {"eps_r": jnp.asarray(eps), "conductivity": jnp.asarray(sigma)}, rng


def with_fields(line: gfem.Model, values: dict, axes=None) -> gfem.Model:
    """``line`` with ``values`` (one per tetrahedron, mesh order) as fields.

    With ``axes``, the values are principal values, ``(n, 3)``, on them.
    """
    n_sub = len(line.mesh.elements("sub"))
    parts = {
        "sub": {k: v[:n_sub] for k, v in values.items()},
        "cover": {k: v[n_sub:] for k, v in values.items()},
    }
    return line.replace(
        materials={r: gfem.MaterialField(**p, axes=axes) for r, p in parts.items()}
    )


# --- principal values on fixed axes --------------------------------------------


#: Factors that make one value three distinct principal values (biaxial).
BIAXIAL = np.array([1.0, 1.15, 0.85])


def line_axes_design(line: gfem.Model, seed: int = 0):
    """`line_design` per principal value: ``(n, 3)``, biaxial in every element."""
    rng = np.random.default_rng(seed)
    n = len(line.mesh.tetrahedra)
    eps = rng.uniform(2.0, 6.0, (n, 3)) * (1 - 0.02j)
    sigma = rng.uniform(0.5, 2.0, (n, 3))
    return {"eps_r": jnp.asarray(eps), "conductivity": jnp.asarray(sigma)}, rng


# --- electrostatics ----------------------------------------------------------------

#: Two terminals of `stack`.
STACK_PROBLEM = gfem.Electrostatic(
    terminals={"top": "top", "mid": "oxide__nitride"}, ground="bottom"
)


def stack(directory: Path) -> gfem.Model:
    """A 40 x 30 um oxide / nitride stack (um mesh), materials to be set."""
    layers = (("oxide", 0.5), ("nitride", 0.25))
    mesh = _mesh(directory, "stack.msh", sm.plate(40.0, 30.0, layers, (3, 2, 2)), "um")
    return gfem.Model(
        mesh, materials={"oxide": gfem.Material(), "nitride": gfem.Material()}
    )


def stack_fields(model: gfem.Model, eps, axes=None) -> gfem.Model:
    """``model`` with one P0 permittivity ``eps`` over both layers.

    With ``axes``, ``eps`` holds principal values, ``(n, 3)``, on them.
    """
    n_ox = len(model.mesh.elements("oxide"))
    return model.replace(
        materials={
            "oxide": gfem.MaterialField(eps_r=eps[:n_ox], axes=axes),
            "nitride": gfem.MaterialField(eps_r=eps[n_ox:], axes=axes),
        }
    )


def capacitor(directory: Path, rotation=None) -> gfem.Model:
    """A 2 x 2 mm capacitor of two dielectric layers, one anisotropic.

    With ``rotation``, a 3x3 rotation matrix, the mesh is turned by it
    about the origin (the materials are not).
    """
    layers = (("oxide", 0.5), ("nitride", 0.5))
    mesh = _mesh(
        directory,
        "plate.msh",
        sm.plate(2.0, 2.0, layers, (3, 3, 2)),
        rotation=rotation,
    )
    return gfem.Model(
        mesh,
        materials={
            "oxide": gfem.Material(eps_r=3.9),
            "nitride": gfem.Material(eps_r=(7.5, 6.0, 5.0)),
        },
    )


# --- driven: shape designs ---------------------------------------------------------


def shape_line(directory: Path) -> gfem.Model:
    """The two-layer line with every kind of shape term.

    A lossy, conducting lower layer with random per-element permittivity,
    a magnetic cover with a per-axis loss tangent (an anisotropic mass
    tensor; its real part stays isotropic, as second-order absorbing side
    walls need), and a conductor top plate.
    """
    mesh = _mesh(
        directory, "line.msh", sm.strip_line(4.0, 2.0, 1.0, (4, 2, 1), layers=LAYERS)
    )
    n = len(mesh.elements("sub"))
    eps = np.random.default_rng(3).uniform(2.0, 6.0, n) * (1 - 0.02j)
    return gfem.Model(
        mesh,
        materials={
            "sub": gfem.MaterialField(eps_r=eps, conductivity=np.full(n, 0.5)),
            "cover": gfem.Material(eps_r=2.5, tan_delta=(0.0, 0.01, 0.02), mu_r=1.3),
        },
        boundaries=[
            gfem.PEC("bottom"),
            gfem.Conductor("top", conductivity=5e7, thickness=2e-6),
            gfem.Absorbing("side", order=2),
        ],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )


# --- driven: wave ports ------------------------------------------------------------

WAVE_LAYERS = (("lo", 0.5), ("hi", 0.5))
#: The leads' materials: a lossless and a lossy lower layer.
WAVE_PORTS = {
    "lossless": {"lo": gfem.Material(eps_r=4.0), "hi": gfem.Material(eps_r=2.0)},
    "lossy": {
        "lo": gfem.Material(eps_r=4.0, tan_delta=0.05),
        "hi": gfem.Material(eps_r=2.0),
    },
}
#: Reference-plane offsets (m) of the two ports.
WAVE_OFFSETS = {"lossless": (0.0, 0.0), "lossy": (0.3e-3, 0.1e-3)}


def interface_move(model: gfem.Model, surface: str = "sub__cover"):
    """A shape design moving ``surface``'s nodes along z, one parameter each.

    Its nodes on port surfaces stay put. For the shape line, whose absorbing
    side walls touch every element (so a `gfem.shape.boundary_morph`, which
    holds the elements touching the truncation, would move nothing): the
    interface's nodes on the walls slide in their planes. Returns ``(n,
    moved)``, ``moved(t)`` the mesh with the nodes moved by ``t`` (m).
    """
    mesh = model.mesh
    triangles = np.asarray(mesh.triangles)
    nodes = np.unique(triangles[mesh.elements(surface)])
    ports = [s for port in model.ports for s in surfaces_of(port)]
    held = np.unique(np.concatenate([triangles[mesh.elements(s)] for s in ports]))
    nodes = np.setdiff1d(nodes, held)
    x0 = jnp.asarray(mesh.nodes)
    treedef = jax.tree_util.tree_structure(mesh)

    def moved(t):
        return jax.tree_util.tree_unflatten(treedef, [x0.at[nodes, 2].add(t)])

    return len(nodes), moved


def wave_mesh(directory: Path) -> gfem.Mesh:
    """A two-layer line with a "core" across both layers between x = 1 and 3 mm."""
    return _mesh(
        directory,
        "line.msh",
        sm.strip_line(4.0, 2.0, 1.0, (8, 2, 2), layers=WAVE_LAYERS, core=(1.0, 3.0)),
    )


def wave_line(mesh: gfem.Mesh, port: str) -> gfem.Model:
    """Wave ports at both ends; ``port="mixed"``: lossy p1, lumped p2."""
    if port == "mixed":
        return wave_line(mesh, "lossy").replace(
            ports=[
                gfem.WavePort("p1", "port1", offset=WAVE_OFFSETS["lossy"][0]),
                gfem.LumpedPort("p2", "port2", "+z", impedance=60.0),
            ]
        )
    d1, d2 = WAVE_OFFSETS[port]
    return gfem.Model(
        mesh,
        materials={**WAVE_PORTS[port], "core": gfem.Material(eps_r=3.0)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.WavePort("p1", "port1", offset=d1),
            gfem.WavePort("p2", "port2", offset=d2),
        ],
    )


#: The hybrid line's two requested modes on each end (a shared port surface).
HYBRID_PORTS = ("p1_m1", "p1_m2", "p2_m1", "p2_m2")
#: Its permittivities: the leads' quadrant "block" and the rest, "fill".
HYBRID_EPS = {"block": 4.0, "fill": 2.0}


def hybrid_mesh(directory: Path, cells: tuple[int, int, int] = (8, 8, 4)) -> gfem.Mesh:
    """A 4 x 2 x 1 mm line, "block" in the quadrant y < 1, z < 0.5 of its leads.

    Plates "bottom" (z = 0) and "top" (z = 1), "side" walls (y = 0, 2),
    ports "port1" (x = 0) and "port2" (x = 4); the "core" between x = 1 and
    3 mm spans the cross-section. ``cells`` along x, y and z: multiples of
    4, 2 and 2 align the grid with the core and the quadrant.
    """
    length, width, height = 4.0, 2.0, 1.0
    edges = tuple(
        np.linspace(0, size, n + 1)
        for size, n in zip((length, width, height), cells, strict=True)
    )
    eps = 1e-9

    def volume(c):
        if 1.0 < c[0] < 3.0:
            return "core"
        return "block" if c[1] < width / 2 and c[2] < height / 2 else "fill"

    def surface(c):
        for x, name in ((0.0, "port1"), (length, "port2")):
            if abs(c[0] - x) < eps:
                return name
        if abs(c[2]) < eps:
            return "bottom"
        if abs(c[2] - height) < eps:
            return "top"
        if abs(c[1]) < eps or abs(c[1] - width) < eps:
            return "side"
        return ""  # the interfaces between the volumes

    return _mesh(directory, "hybrid.msh", sm.structured(edges, volume, surface))


def hybrid_line(mesh: gfem.Mesh, tan_delta: float = 0.0) -> gfem.Model:
    """Modes 1 and 2 at both ends of the hybrid line; a uniform eps 3 core.

    ``tan_delta``: the loss tangent of both lead regions (a lossy shared
    surface); the core stays lossless.

    The quadrant block makes the leads asymmetric in y and z, so their two
    propagating modes (from about 48 GHz) are hybrid and not orthogonal in
    the port face's mass product: the shared surface's Gram matrix is full.
    """
    return gfem.Model(
        mesh,
        materials={
            **{
                name: gfem.Material(eps_r=eps, tan_delta=tan_delta)
                for name, eps in HYBRID_EPS.items()
            },
            "core": gfem.Material(eps_r=3.0),
        },
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.WavePort(name, f"port{name[1]}", mode=int(name[-1]))
            for name in HYBRID_PORTS
        ],
    )


def hybrid_leads_core(mesh: gfem.Mesh) -> np.ndarray:
    """Per core element, the leads' permittivity there: a uniform line."""
    nodes = np.asarray(mesh.nodes) / 1e-3  # mm
    c = nodes[mesh.tetrahedra[mesh.elements("core")]].mean(axis=1)
    block = (c[:, 1] < 1.0) & (c[:, 2] < 0.5)
    return np.where(block, HYBRID_EPS["block"], HYBRID_EPS["fill"])


def shared_surface_functional(s, rows):
    """Weighted S of excited port p1_m1 at ``rows``: co-mode and cross-mode.

    ``|S|^2`` of the transmitted co-mode entry ``S[p2_m1, p1_m1]`` and of
    the cross-mode entries ``S[p1_m2, p1_m1]`` and ``S[p2_m2, p1_m1]``, plus
    ``Re(c S[p2_m2, p1_m1])``; ``s`` a `gfem.NetworkParameters`.
    """
    co, back, cross = (s[out, "p1_m1"][rows] for out in ("p2_m1", "p1_m2", "p2_m2"))
    return jnp.sum(
        jnp.abs(co) ** 2 + 1.5 * jnp.abs(back) ** 2 - 0.8 * jnp.abs(cross) ** 2
    ) + jnp.sum(jnp.real((0.3 - 0.7j) * cross))


def core_design(mesh: gfem.Mesh, seed: int = 0):
    """Random P0 permittivity (lossy) and conductivity in the core."""
    rng = np.random.default_rng(seed)
    n = len(mesh.elements("core"))
    eps = rng.uniform(2.0, 6.0, n) * (1 - 0.02j)
    sigma = rng.uniform(0.5, 2.0, n)
    return {"eps_r": jnp.asarray(eps), "conductivity": jnp.asarray(sigma)}, rng


# --- sheet fields ------------------------------------------------------------------

#: Thin film: sigma t / 2 = 5e-4 S per square, comparable with the line's
#: wave admittance over its length.
SHEET_SIGMA, SHEET_THICKNESS = 1e3, 1e-6
SHEETS = {
    "conductor": lambda fill: gfem.Conductor(
        "sheet", SHEET_SIGMA, SHEET_THICKNESS, fill=fill
    ),
    "impedance": lambda fill: gfem.Impedance(
        "sheet", resistance=2e3, inductance=2e-8, fill=fill
    ),
}


def sheet_mesh(directory: Path) -> gfem.Mesh:
    """An 8 x 2 x 1 mm line glued from two halves at the surface "sheet"."""
    return _mesh(directory, "sheet.msh", sm.sheet_line(8.0, 2.0, 1.0, (6, 2, 1)))


def sheet_line(mesh: gfem.Mesh, sheet) -> gfem.Model:
    """The glued line with boundary ``sheet`` on "sheet", 200 ohm lumped ports."""
    return gfem.Model(
        mesh,
        materials={"lower": gfem.Material(eps_r=3.0), "upper": gfem.Material()},
        boundaries=[gfem.PEC("plate1"), gfem.PEC("plate2"), sheet],
        ports=[
            gfem.LumpedPort("p1", "port1", "+y", impedance=200.0),
            gfem.LumpedPort("p2", "port2", "+y", impedance=200.0),
        ],
    )


#: The lumped values of the lumped cells: port p1's inductance (H) and
#: capacitance (F), the sheet's resistance (ohm), inductance (H) and
#: capacitance (F) per square. Each moves S by 10-50 % per unit relative
#: change, and the eigenmode nearest `LUMPED_TARGET` (5.95 + 2.45j GHz) by a
#: few %; the next ones are a pair near 1.78 + 0.55j GHz.
LUMPED = (2e-9, 5e-14, 2e4, 1e-6, 2e-16)
LUMPED_TARGET = 6e9
#: The lossless lumped line's values (a linearized junction on p1): `LUMPED`
#: without the sheet's resistance. Its mode nearest `LUMPED_TARGET` is at
#: 6.02 GHz (participation of p1 0.22), the next ones near 1.87 GHz.
LOSSLESS_LUMPED = (2e-9, 5e-14, 1e-6, 2e-16)


def lumped_line(mesh: gfem.Mesh, values, lower=None) -> gfem.Model:
    """The glued line with an R, L, C port p1 and an R, L, C `gfem.Impedance` sheet.

    ``values``: port p1's inductance and capacitance, the sheet's resistance,
    inductance and capacitance (`LUMPED`); the ports' resistances are 1000 ohm.
    ``lower``: the material of the "lower" region (default ``eps_r=3``).
    """
    l_port, c_port, r_sheet, l_sheet, c_sheet = (values[i] for i in range(5))
    sheet = gfem.Impedance(
        "sheet", resistance=r_sheet, inductance=l_sheet, capacitance=c_sheet
    )
    return gfem.Model(
        mesh,
        materials={
            "lower": gfem.Material(eps_r=3.0) if lower is None else lower,
            "upper": gfem.Material(),
        },
        boundaries=[gfem.PEC("plate1"), gfem.PEC("plate2"), sheet],
        ports=[
            gfem.LumpedPort(
                "p1",
                "port1",
                "+y",
                resistance=1000.0,
                inductance=l_port,
                capacitance=c_port,
            ),
            gfem.LumpedPort("p2", "port2", "+y", impedance=1000.0),
        ],
    )


def lossless_lumped_line(mesh: gfem.Mesh, values) -> gfem.Model:
    """The glued line with an L, C port p1 and an L, C `gfem.Impedance` sheet.

    ``values``: port p1's inductance and capacitance, the sheet's inductance
    and capacitance (`LOSSLESS_LUMPED`). No resistor anywhere: p2 is left
    out, so the modes are lossless.
    """
    l_port, c_port, l_sheet, c_sheet = (values[i] for i in range(4))
    sheet = gfem.Impedance("sheet", inductance=l_sheet, capacitance=c_sheet)
    return gfem.Model(
        mesh,
        materials={"lower": gfem.Material(eps_r=3.0), "upper": gfem.Material()},
        boundaries=[gfem.PEC("plate1"), gfem.PEC("plate2"), sheet],
        ports=[
            gfem.LumpedPort("p1", "port1", "+y", inductance=l_port, capacitance=c_port)
        ],
    )


def sheet_fill(mesh: gfem.Mesh, seed: int):
    """A random grey fill of every face of "sheet"."""
    rng = np.random.default_rng(seed)
    return jnp.asarray(rng.uniform(0.2, 0.8, len(mesh.elements("sheet")))), rng


#: The sheet cavity: A x B x D mm, glued at z = D / 2.
CAVITY = (20.0, 10.0, 20.0)
CAVITY_CELLS = (6, 3, 3)  # per half along z
#: A resistive thin film: Q of a few hundred at TE101 (10.6 GHz).
CAVITY_SIGMA, CAVITY_THICKNESS = 100.0, 1e-6
CAVITY_TARGET = 10e9


def sheet_cavity(directory: Path) -> gfem.Mesh:
    """A PEC box glued at mid-height (surface "sheet"), volumes lower / upper."""
    a, b, d = CAVITY
    edges = (
        np.linspace(0, a, CAVITY_CELLS[0] + 1),
        np.linspace(0, b, CAVITY_CELLS[1] + 1),
        np.linspace(0, d, 2 * CAVITY_CELLS[2] + 1),
    )

    def surface(c):
        if abs(c[2] - d / 2) < 1e-9:
            return "sheet"
        on = (c[0], a - c[0], c[1], b - c[1], c[2], d - c[2])
        return "pec" if min(np.abs(on)) < 1e-9 else ""

    mesh = sm.structured(edges, lambda c: "lower" if c[2] < d / 2 else "upper", surface)
    return _mesh(directory, "cavity.msh", mesh)


def cavity_fill(mesh: gfem.Mesh, seed: int = 0):
    """A partial sheet: about a third of the faces empty, the rest grey."""
    rng = np.random.default_rng(seed)
    n = len(mesh.elements("sheet"))
    fill = rng.uniform(0.2, 1.0, n) * (rng.uniform(size=n) > 0.3)
    return jnp.asarray(fill), rng


def cavity_model(mesh: gfem.Mesh, fill) -> gfem.Model:
    """The sheet cavity with a thin-film `gfem.Conductor` of ``fill``."""
    sheet = gfem.Conductor(
        "sheet", CAVITY_SIGMA, CAVITY_THICKNESS, fill=gfem.SheetField(fill=fill)
    )
    return gfem.Model(
        mesh,
        materials={"lower": gfem.Material(), "upper": gfem.Material()},
        boundaries=[gfem.PEC("pec"), sheet],
    )


#: The kinetic cavity: an inductive (and capacitive) `gfem.Impedance` of the
#: cavity's grey fill at mid-height. Its TE101-like mode sits at 10.9 GHz
#: (10.2 GHz with the capacitance), sheet participation 0.05; the sheet's
#: plasmon modes are below 8.4 GHz (5.1 GHz).
KINETIC_INDUCTANCE, KINETIC_CAPACITANCE = 2e-8, 3e-14
KINETIC_TARGET = 11e9


def kinetic_cavity(
    mesh: gfem.Mesh, fill, eps=None, *, capacitance: float | None = None
) -> gfem.Model:
    """The sheet cavity with an inductive `gfem.Impedance` of ``fill``.

    ``eps``: a P0 permittivity of "lower" (vacuum without); ``capacitance``:
    the sheet's capacitance per square (F) beside its inductance.
    """
    sheet = gfem.Impedance(
        "sheet",
        inductance=KINETIC_INDUCTANCE,
        capacitance=capacitance,
        fill=gfem.SheetField(fill=fill),
    )
    lower = gfem.Material() if eps is None else gfem.MaterialField(eps_r=eps)
    return gfem.Model(
        mesh,
        materials={"lower": lower, "upper": gfem.Material()},
        boundaries=[gfem.PEC("pec"), sheet],
    )


def on_the_sheet(directions, fill):
    """Unit directions moving only the filled faces (a fill stays >= 0)."""
    on = np.asarray(fill) > 0
    return [d * on / np.linalg.norm(d * on) for d in directions]


# --- eigenmode: line resonators ----------------------------------------------------

#: The resonators' length, width and height (mm).
RESONATOR = (10.0, 2.0, 1.0)
RESONATOR_TARGET = 7e9


def resonator_mesh(directory: Path) -> gfem.Mesh:
    """A 10 x 2 x 1 mm parallel-plate line, one volume "dielectric"."""
    return _mesh(directory, "line.msh", sm.strip_line(*RESONATOR, (8, 1, 1)))


def ramp(mesh: gfem.Mesh, region: str, start: float, stop: float):
    """Values from ``start`` to ``stop`` over the region's tetrahedra."""
    return jnp.asarray(np.linspace(start, stop, len(mesh.elements(region))))


def terminated(mesh: gfem.Mesh, eps, sigma, axes=None, **others) -> gfem.Model:
    """The line resonator with P0 fields, ended by 500 ohm lumped ports.

    With ``axes``, ``eps`` and ``sigma`` hold principal values on them.
    ``others``: more properties of the field (``mu_r``, ``tan_delta``).
    """
    field = gfem.MaterialField(eps_r=eps, conductivity=sigma, axes=axes, **others)
    return gfem.Model(
        mesh,
        materials={"dielectric": field},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z", impedance=500.0),
            gfem.LumpedPort("p2", "port2", "+z", impedance=500.0),
        ],
    )


def layered_resonator(directory: Path) -> gfem.Model:
    """A two-layer line resonator ended by 500 ohm lumped ports.

    A conducting lower layer (a quadratic problem); moving the interface
    "sub__cover" changes the effective permittivity, so the frequency.
    """
    mesh = _mesh(
        directory, "layered.msh", sm.strip_line(*RESONATOR, (8, 1, 1), layers=LAYERS)
    )
    return gfem.Model(
        mesh,
        materials={
            "sub": gfem.Material(eps_r=4.0, conductivity=0.3),
            "cover": gfem.Material(eps_r=2.0),
        },
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z", impedance=500.0),
            gfem.LumpedPort("p2", "port2", "+z", impedance=500.0),
        ],
    )


#: The mirrored cavity: TE101 = TE011 at 18.0 GHz, TM110 at 21.2 GHz.
MIRRORED = (10.0, 15.0)  # side and depth, mm
MIRRORED_TARGET = 17e9


def mirrored_cavity(directory: Path, *, corner: bool = False) -> gfem.Mesh:
    """A square-based PEC box (surface "wall", volume "fill").

    Mirrored Kuhn cells: the mesh has the square's symmetry, so the
    TE101 / TE011 pair is degenerate in the discrete problem too. With
    ``corner``, the cells with x < side / 2 and y < side / 4 are the volume
    "corner" (the mesh is the same).
    """
    side, depth = MIRRORED
    edges = (
        np.linspace(0, side, 5),
        np.linspace(0, side, 5),
        np.linspace(0, depth, 7),
    )

    def surface(c):
        on = (c[0], side - c[0], c[1], side - c[1], c[2], depth - c[2])
        return "wall" if min(np.abs(on)) < 1e-9 else ""

    def volume(c):
        if corner and c[0] < side / 2 and c[1] < side / 4:
            return "corner"
        return "fill"

    mesh = sm.structured(edges, volume, surface, mirror=(True, True, False))
    return _mesh(directory, "cavity.msh", mesh)


def split_cavity(mesh: gfem.Mesh, eps_r, delta: float) -> gfem.Model:
    """The corner cavity, its pair split to a relative gap of about delta / 4.

    ``eps_r`` holds one value per tetrahedron of the whole box (mesh order),
    times ``1 + delta cos(2 pi x / side)``: TE101 and TE011 feel it apart.
    """
    side = MIRRORED[0]
    nodes = np.asarray(mesh.imported_nodes) * 1e3  # mm
    centroids = nodes[np.asarray(mesh.tetrahedra)].mean(axis=1)
    pattern = 1.0 + delta * np.cos(2 * math.pi * centroids[:, 0] / side)
    values = jnp.asarray(eps_r) * pattern
    return gfem.Model(
        mesh,
        materials={
            region: gfem.MaterialField(eps_r=values[mesh.elements(region)])
            for region in ("fill", "corner")
        },
        boundaries=[gfem.PEC("wall")],
    )


# --- eigenmode: fixture J and the mode-field fixtures ------------------------------

#: Fixture J's target: its mode 3.18 GHz, the next 9.9 GHz.
JUNCTION_TARGET = 3e9
#: The junction's inductance (H), and the capacitance of the capacitive
#: variant (F); the resistive variant's second port (ohm).
JUNCTION_L, JUNCTION_C, JUNCTION_R = 1e-9, 1e-13, 500.0
#: The chi variant's junction inductance (H): its modes at 1.70 and 7.98 GHz
#: (participations 0.81 and 0.11), the next at 15.3 GHz; E_J / hbar omega
#: about 10 on mode 0. At `JUNCTION_L` (about 50) the junction's cosine
#: cancels to a round-off of 3e-12 of the dispersive shift, which the node
#: cells' differences cannot see past (4e-14 here).
JUNCTION_CHI_L = 1e-8


def junction_mesh(directory: Path) -> gfem.Mesh:
    """Fixture J's mesh: a 10 x 2 x 1 mm two-layer line, layers sub / cover."""
    return _mesh(
        directory,
        "junction.msh",
        sm.strip_line(10.0, 2.0, 1.0, (10, 2, 1), layers=LAYERS),
    )


def junction_values(mesh: gfem.Mesh, variant: str = "inductive") -> dict:
    """Fixture J's material values per region and property.

    Permittivity ramps (3.5 to 4.5) in both layers. ``"lossy"``: ``eps_r (1
    - 0.02i)``, a conductivity ramp (0.2 to 0.6 S/m) in sub and ``tan_delta``
    0.01 in cover. ``"principal"``: the ramps times `BIAXIAL` per axis.
    """
    values = {r: {"eps_r": ramp(mesh, r, 3.5, 4.5)} for r in ("sub", "cover")}
    if variant == "lossy":
        values = {r: {"eps_r": v["eps_r"] * (1 - 0.02j)} for r, v in values.items()}
        values["sub"]["conductivity"] = ramp(mesh, "sub", 0.2, 0.6)
        values["cover"]["tan_delta"] = ramp(mesh, "cover", 0.01, 0.01)
    if variant == "principal":
        values = {
            r: {"eps_r": v["eps_r"][:, None] * BIAXIAL} for r, v in values.items()
        }
    return values


def junction_line(
    mesh: gfem.Mesh, variant: str = "inductive", values: dict | None = None
) -> gfem.Model:
    """Fixture J: the two-layer line with the junction port "jj" on port1.

    ``LumpedPort("jj", "port1", "+z", inductance=1e-9)``, PEC top and
    bottom. Variants: ``"inductive"`` (lossless), ``"resistive"`` (and a 500
    ohm port "r" on port2), ``"lossy"`` (`junction_values`, and port "r"),
    ``"conductor"`` (a `gfem.Conductor` top, 1e5 S/m), ``"capacitive_port"``
    (``capacitance=1e-13`` on "jj"), ``"principal"`` (fields with
    `anisotropy.TILTED` axes) and ``"chi"`` (lossless, ``inductance=1e-8``,
    `JUNCTION_CHI_L`). ``values`` replaces `junction_values`.
    """
    values = junction_values(mesh, variant) if values is None else values
    axes = anisotropy.TILTED if variant == "principal" else None
    top = gfem.Conductor("top", 1e5) if variant == "conductor" else gfem.PEC("top")
    junction = {"inductance": JUNCTION_CHI_L if variant == "chi" else JUNCTION_L}
    if variant == "capacitive_port":
        junction["capacitance"] = JUNCTION_C
    ports = [gfem.LumpedPort("jj", "port1", "+z", **junction)]
    if variant in ("resistive", "lossy"):
        ports.append(gfem.LumpedPort("r", "port2", "+z", impedance=JUNCTION_R))
    return gfem.Model(
        mesh,
        materials={
            region: gfem.MaterialField(axes=axes, **fields)
            for region, fields in values.items()
        },
        boundaries=[gfem.PEC("bottom"), top],
        ports=ports,
    )


#: The guide's core and tail lengths, width and height (mm); its mode near
#: 24.4 + 1.3i GHz (Q about 10).
GUIDE = (3.0, 3.0, 10.0, 1.0)
GUIDE_TARGET = 24e9


def absorbing_guide(directory: Path) -> gfem.Mesh:
    """A TE10 guide shorted at x = 0 with a core, ended by a wall "end".

    Volumes "core" and "tail", surfaces "short", "wall" and "end" (for a
    second-order `gfem.Absorbing`).
    """
    core, tail, width, height = GUIDE
    length = core + tail
    edges = (
        np.concatenate([np.linspace(0, core, 4), np.linspace(core, length, 4)[1:]]),
        np.linspace(0, width, 5),
        np.linspace(0, height, 2),
    )

    def surface(c):
        on = [abs(c[0]), abs(c[0] - length)]
        if min(on) < 1e-9:
            return "short" if on[0] < 1e-9 else "end"
        if min(abs(c[1]), abs(c[1] - width), abs(c[2]), abs(c[2] - height)) < 1e-9:
            return "wall"
        return ""

    mesh = sm.structured(edges, lambda c: "core" if c[0] < core else "tail", surface)
    return _mesh(directory, "guide.msh", mesh)


def guide_model(mesh: gfem.Mesh, core) -> gfem.Model:
    """The absorbing guide with ``core``'s permittivity, the tail a ramp."""
    return gfem.Model(
        mesh,
        materials={
            "core": gfem.MaterialField(eps_r=core),
            "tail": gfem.MaterialField(eps_r=ramp(mesh, "tail", 1.0, 1.5)),
        },
        boundaries=[
            gfem.PEC("short"),
            gfem.PEC("wall"),
            gfem.Absorbing("end", order=2),
        ],
    )


# --- dispersive materials ----------------------------------------------------------

GHZ = 1e9
#: The permittivity laws of the law cells, each with its driven frequencies
#: (Hz): ``poles`` crosses the Lorentz pole's flank and holds Re eps < 0 at 5
#: GHz; ``relaxation`` spans its Debye corner; ``lorentz`` keeps Re eps > 0
#: (0.55 at 14 GHz) behind an absorbing face.
LAWS = {
    "poles": gfem.PermittivityLaw(
        eps_inf=1.5,
        terms=[
            gfem.Drude(plasma_frequency=15 * GHZ, damping=2 * GHZ),
            gfem.Lorentz(delta_eps=1.0, resonance_frequency=30 * GHZ, damping=3 * GHZ),
        ],
    ),
    "relaxation": gfem.PermittivityLaw(
        eps_inf=3.0,
        terms=[
            gfem.Debye(delta_eps=2.0, relaxation_frequency=5 * GHZ),
            gfem.DjordjevicSarkar(
                delta_eps=1.1, low_frequency=1e3, high_frequency=1e12
            ),
        ],
    ),
    "lorentz": gfem.PermittivityLaw(
        eps_inf=2.0,
        terms=[
            gfem.Lorentz(delta_eps=3.0, resonance_frequency=8 * GHZ, damping=0.4 * GHZ)
        ],
    ),
}
LAW_FREQUENCIES = {
    "poles": (5 * GHZ, 12 * GHZ, 20 * GHZ),
    "relaxation": (1 * GHZ, 5 * GHZ, 10 * GHZ),
    "lorentz": (4 * GHZ, 6 * GHZ, 14 * GHZ),
}
#: The magnetic cover of `shape_line` as a Lorentz medium (Re eps > 0 below
#: its 40 GHz pole, behind the second-order side walls).
COVER_LAW = gfem.PermittivityLaw(
    eps_inf=2.5,
    terms=[gfem.Lorentz(delta_eps=1.0, resonance_frequency=40 * GHZ, damping=2 * GHZ)],
)

#: The ends of the blend cells: a constant dielectric and a
#: gold-like Drude metal (eps = -14.4 - 3.1j at 5 GHz), at 5 and 12 GHz.
BLEND_DIELECTRIC = gfem.Material(eps_r=2.0)
BLEND_METAL = gfem.Material(
    eps_r=gfem.PermittivityLaw(
        eps_inf=1.0, terms=[gfem.Drude(plasma_frequency=20 * GHZ, damping=1 * GHZ)]
    )
)
BLEND_FREQUENCIES = (5 * GHZ, 12 * GHZ)


#: The capacitor's nitride as a dielectric law with no Drude term (cell S1):
#: the electrostatic problem reads its static permittivity, 7.0.
STATIC_LAW = gfem.PermittivityLaw(
    eps_inf=3.2,
    terms=[
        gfem.Lorentz(delta_eps=1.5, resonance_frequency=30 * GHZ, damping=2 * GHZ),
        gfem.Debye(delta_eps=1.2, relaxation_frequency=4 * GHZ),
        gfem.DjordjevicSarkar(delta_eps=1.1, low_frequency=1e3, high_frequency=1e12),
    ],
)


def scaled_law(law: gfem.PermittivityLaw, t) -> gfem.PermittivityLaw:
    """``law`` with each parameter p0 as p0 (1 + t): an O(1) input, one per leaf."""
    leaves, tree = jax.tree.flatten(law)
    return jax.tree.unflatten(tree, [p * (1 + t[i]) for i, p in enumerate(leaves)])


def dispersive_mesh(directory: Path) -> gfem.Mesh:
    """The 10 x 2 x 1 mm strip line, (20, 2, 2), with a "core" over x in [4, 6]."""
    return _mesh(
        directory,
        "line.msh",
        sm.strip_line(10.0, 2.0, 1.0, (20, 2, 2), core=(4.0, 6.0)),
    )


def dispersive_line(
    mesh: gfem.Mesh, law, *, host=None, absorbing: int | None = None
) -> gfem.Model:
    """The strip line with ``law`` on "core" and ``host`` (eps 4) on "dielectric".

    PEC plates, lumped ports at both ends; with ``absorbing`` (1 or 2), an
    `gfem.Absorbing` of that order on the y walls "side", on the law region
    too.
    """
    boundaries = [gfem.PEC("bottom"), gfem.PEC("top")]
    if absorbing is not None:
        boundaries.append(gfem.Absorbing("side", order=absorbing))
    return gfem.Model(
        mesh,
        materials={
            "dielectric": gfem.Material(eps_r=4.0) if host is None else host,
            "core": gfem.Material(eps_r=law),
        },
        boundaries=boundaries,
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )


#: The eigenmode law cells' laws on the layered resonator's cover (its mode
#: near 7 GHz): ``lorentz`` and ``drude_lorentz`` with their resonance at
#: 20 GHz, ``relaxation`` (Debye and Djordjevic-Sarkar) and
#: ``drude_lossless``, the polynomial path (theta = k_p^2 in K).
EIGEN_LAWS = {
    "lorentz": gfem.PermittivityLaw(
        eps_inf=2.0,
        terms=[
            gfem.Lorentz(delta_eps=2.0, resonance_frequency=20 * GHZ, damping=0.5 * GHZ)
        ],
    ),
    "drude_lorentz": gfem.PermittivityLaw(
        eps_inf=3.0,
        terms=[
            gfem.Drude(plasma_frequency=5 * GHZ, damping=0.5 * GHZ),
            gfem.Lorentz(delta_eps=1.0, resonance_frequency=20 * GHZ, damping=1 * GHZ),
        ],
    ),
    "relaxation": LAWS["relaxation"],
    "drude_lossless": gfem.PermittivityLaw(
        eps_inf=3.0, terms=[gfem.Drude(plasma_frequency=5 * GHZ, damping=0.0)]
    ),
}


def dispersive_resonator(resonator: gfem.Model, law) -> gfem.Model:
    """The layered resonator (`layered_resonator`) with ``law`` on its cover."""
    return resonator.with_material("cover", gfem.Material(eps_r=law))


#: Fixture J's cover as a lossy Lorentz medium (cells P1-P4): its pole at
#: 6 GHz above J's 3.2 GHz mode, eps 4.0 - 0.06i and an energy permittivity
#: of 4.7 there (eps_inf alone would weigh it 2.0).
JUNCTION_LAW = gfem.PermittivityLaw(
    eps_inf=2.0,
    terms=[gfem.Lorentz(delta_eps=1.5, resonance_frequency=6 * GHZ, damping=0.3 * GHZ)],
)


def junction_law_line(
    mesh: gfem.Mesh, sub=None, inductance: float = JUNCTION_L
) -> gfem.Model:
    """Fixture J with a resistive port "r" and `JUNCTION_LAW` on its cover.

    ``sub``: the sub layer's per-element eps_r (`junction_values`' ramp by
    default); ``inductance``: the junction's (H).
    """
    if sub is None:
        sub = junction_values(mesh)["sub"]["eps_r"]
    return gfem.Model(
        mesh,
        materials={
            "sub": gfem.MaterialField(eps_r=sub),
            "cover": gfem.Material(eps_r=JUNCTION_LAW),
        },
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("jj", "port1", "+z", inductance=inductance),
            gfem.LumpedPort("r", "port2", "+z", impedance=JUNCTION_R),
        ],
    )


# --- eigenmode with wave ports ------------------------------------------------------

#: WR-90's cross-section, mm.
WR90 = (A_MM, B_MM)
#: Case A: a short, eps_r = 4 for 10 mm, 5 mm of air up to the port (Q 5.5).
WAVE_A, WAVE_A_ROOT = CASE_A, ROOT_A
#: Case A with its eps_r = 4 layer split at 6 mm: an inductive lumped port
#: on the split, the design the first 6 mm, the spacer's interface with the
#: air the node cells' moving plane.
WAVE_A_SPLIT = (("dielectric", 4.0, 6.0), ("spacer", 4.0, 4.0), ("air", 1.0, 5.0))
#: The lumped port's inductance and capacitance (H, F) on the split.
WAVE_LUMPED = (1e-8, 1e-14)
#: A4: two eps_r = 10 windows, a partial reflector, Q 869.
WAVE_A4, WAVE_A4_ROOT = CASE_A4, ROOT_A4
#: C: the A3 stack on a guide 5 mm high, one port surface requesting TE10 and
#: TE20; the TE20 family's root.
WAVE_C, WAVE_C_HEIGHT, WAVE_C_ROOT = CASE_A3, C_B_MM, ROOT_C20
#: L: case A with a lossy anisotropic section on the port face (TE10 reads
#: eps_yy alone).
WAVE_L, WAVE_L_ROOT = CASE_L, ROOT_L


def wave_guide(
    directory: Path,
    layers,
    *,
    height: float = WR90[1],
    lumped: float | None = None,
    moving: float | None = None,
    left_port: bool = False,
    nx: int = 6,
    ny: int = 2,
    nz_per_mm: float = 0.5,
) -> gfem.Mesh:
    """WR-90 with ``layers`` ``(name, eps_r, mm)`` from a short to ``"port"``.

    ``lumped``: the plane (mm) of a layer interface that holds surface
    ``"lumped"``, a strip across the guide's height over its two middle
    cells in x; ``moving``: the plane of a layer interface named
    ``"moving"`` (for `gfem.shape.boundary_morph`); ``left_port``: the
    plane z = 0 is surface ``"portl"`` instead of a short. The other
    surfaces are ``"walls"``.
    """
    a = WR90[0]
    tops = np.cumsum([t for _, _, t in layers])
    zs = [np.zeros(1)]
    for (_, _, t), z1 in zip(layers, tops, strict=True):
        n = max(1, round(t * nz_per_mm))
        zs.append(z1 - t + np.linspace(0, t, n + 1)[1:])
    edges = (
        np.linspace(0, a, nx + 1),
        np.linspace(0, height, ny + 1),
        np.concatenate(zs),
    )
    length = tops[-1]
    cell = a / nx

    def volume(c):
        return layers[int(np.searchsorted(tops, c[2]))][0]

    def surface(c):
        if abs(c[2] - length) < 1e-9:
            return "port"
        if left_port and abs(c[2]) < 1e-9:
            return "portl"
        if lumped is not None and abs(c[2] - lumped) < 1e-9:
            return "lumped" if abs(c[0] - a / 2) < cell else ""
        if moving is not None and abs(c[2] - moving) < 1e-9:
            return "moving"
        if any(abs(c[2] - z) < 1e-9 for z in tops[:-1]):
            return ""
        return "walls"

    name = "_".join(n for n, _, _ in layers)
    return _mesh(directory, f"{name}.msh", sm.structured(edges, volume, surface))


def wave_resonator(mesh: gfem.Mesh, layers, design: dict, ports) -> gfem.Model:
    """The guide's model: ``design`` materials by region, the rest's eps_r."""
    materials = {
        name: eps if isinstance(eps, gfem.Material) else gfem.Material(eps_r=eps)
        for name, eps, _ in layers
    }
    return gfem.Model(
        mesh,
        materials=materials | design,
        boundaries=[gfem.PEC("walls")],
        ports=ports,
    )


# --- driven: wave ports with a design at their faces ---------------------------------

#: A voltage path across both layers on the face of p1, inside the elements.
FACE_PATH = ((0.0, 0.5e-3, 0.0), (0.0, 0.5e-3, 1e-3))
#: The face variants of the two-layer line and the lead's loss.
FACE_LEADS = {
    "face_lossless": "lossless",
    "face_lossy": "lossy",
    "face_path": "lossy",
    "face_absorbing": "lossy",
}


def face_line(mesh: gfem.Mesh, variant: str) -> gfem.Model:
    """`wave_line` for a design at its port faces, in a variant of its ports.

    ``"face_lossless"`` and ``"face_lossy"`` are the two lead materials;
    ``"face_path"`` adds a voltage path on p1 (so ``Z_PV`` and ``z_ref`` of p1
    are defined), ``"face_absorbing"`` first-order absorbing side walls.
    """
    model = wave_line(mesh, FACE_LEADS[variant])
    if variant == "face_path":
        d1, d2 = WAVE_OFFSETS["lossy"]
        model = model.replace(
            ports=[
                gfem.WavePort("p1", "port1", offset=d1, voltage_path=FACE_PATH),
                gfem.WavePort("p2", "port2", offset=d2),
            ]
        )
    if variant == "face_absorbing":
        model = model.replace(
            boundaries=[*model.boundaries, gfem.Absorbing("side", order=1)]
        )
    return model


def face_functional(result, rows, paths=(), s_part=None):
    """The S objective, the ports' ``gamma`` and, with a path, ``Z_PV`` and ``z_ref``.

    ``s_functional`` of S at ``rows``, plus per wave port ``(Im gamma + 0.3 Re
    gamma) / k0`` summed over the rows, plus, for each port of ``paths`` (the
    ones with a voltage path, whose ``Z_PV`` is defined), Re and Im of ``Z_PV``
    and of its S reference impedance over 50 ohm. ``s_part`` replaces the S
    objective (a shared surface's). Every term is O(1), so a small entry that
    cancels does not set the margin.
    """
    rows = jnp.asarray(rows)
    value = s_functional(result.s.values[rows]) if s_part is None else s_part
    k0 = 2 * math.pi * jnp.asarray(result.s.frequency)[rows] / const.c
    for mode in result.port_modes.values():
        gamma = mode.gamma[rows]
        value = value + jnp.sum((jnp.imag(gamma) + 0.3 * jnp.real(gamma)) / k0)
    for name in paths:
        z = result.port_modes[name].Z_PV[rows]
        z_ref = result.s.z_ref[rows, result.s.ports.index(name)]
        value = (
            value
            + jnp.sum(
                jnp.real(z)
                + 0.7 * jnp.imag(z)
                + jnp.real(z_ref)
                + 0.4 * jnp.imag(z_ref)
            )
            / 50.0
        )
    return value


# --- port modes ---------------------------------------------------------------------

#: The port mode cells' frequencies on the wave line, and the voltage path of its
#: port p1 (m): across both layers, inside the elements (not on a mesh edge).
PORT_MODE_FREQUENCIES = (12e9, 18e9, 24e9)
PORT_MODE_PATH = ((0.0, 0.7e-3, 0.0), (0.0, 0.7e-3, 1e-3))
#: Points on port p1's face (m) where the cells read the mode's field.
PORT_MODE_POINTS = np.array(
    [
        [0.0, 0.3e-3, 0.2e-3],
        [0.0, 0.7e-3, 0.4e-3],
        [0.0, 1.2e-3, 0.6e-3],
        [0.0, 1.6e-3, 0.8e-3],
        [0.0, 0.9e-3, 0.25e-3],
    ]
)
#: The field's scale at 1 W through the line's 2 x 1 mm face (V/m).
PORT_MODE_E0 = 1e4
#: A polarity reference of port p1 (m): the mode's E_z at a point of the lower
#: layer, read along -z so that it disagrees with the default phase.
PORT_MODE_POLARITY = ((0.0, 0.9e-3, 0.25e-3), "-z")


def port_mode_line(
    mesh: gfem.Mesh, lower, *, path: bool = True, polarity=None
) -> gfem.Model:
    """The wave line with a design ``lower`` on the leads' lower layer "lo".

    ``lo`` touches both port faces. Wave ports with ``path`` a voltage path on
    p1, or else its ``polarity``; "hi" and the core are constants.
    """
    return gfem.Model(
        mesh,
        materials={
            "lo": lower,
            "hi": gfem.Material(eps_r=2.0),
            "core": gfem.Material(eps_r=3.0),
        },
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.WavePort(
                "p1",
                "port1",
                voltage_path=PORT_MODE_PATH if path else None,
                polarity=polarity,
            ),
            gfem.WavePort("p2", "port2"),
        ],
    )


def port_mode_functional(
    result, frequency, points=PORT_MODE_POINTS, e0=PORT_MODE_E0, *, field: bool = True
):
    """``Im gamma/k0 + 0.3 Re gamma/k0``, ``Z_PV/50`` and the field, over the rows.

    The field term carries the phase: ``sum |e|^2`` and ``Re((0.3 - 0.7i) e_z)``
    at ``points``, scaled by ``e0``. Every term is O(1).
    """
    k0 = 2 * math.pi * jnp.asarray(frequency) / const.c
    g = result.gamma / k0
    value = jnp.sum(g.imag + 0.3 * g.real)
    z = result.Z_PV / 50.0
    value += jnp.sum(jnp.nan_to_num(z.real) + 0.5 * jnp.nan_to_num(z.imag))
    if field:
        e = result.e_field.at(points) / e0
        value += jnp.sum(jnp.abs(e) ** 2)
        value += jnp.sum(jnp.real((0.3 - 0.7j) * e[:, :, 2]))
    return value
