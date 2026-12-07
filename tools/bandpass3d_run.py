"""Run the 3D band-pass filter optimization and write its run record.

Usage: python tools/bandpass3d_run.py STAGE --out DIR [--profile full|smoke]
[--record DIR]

A topology-optimized band-pass filter on a real stack: a 0.5 x 0.22 um
silicon strip in SiO2 (220 nm silicon on oxide) cut by a 5 x 2.5 um design
volume through the core layer (meshes: tools/bandpass3d_mesh.py). The
objective is the missed power over 1.3-1.8 um: one minus the mean TE0
transmission |S21|^2 in the pass band 1.55 +- 0.05 um, plus the mean
transmission outside it. Every wavelength comes from one adaptive frequency
sweep whose sample frequencies are chosen once per projection step, outside
the gradient, and frozen under it. The model is the quarter y >= 0, z >= 0
(PEC on y = 0, PMC on z = 0, where TE0 is even), so the design is mirrored
about the strip's axis by construction. Every solve is direct (PARDISO).

The docs page ``docs/tutorials/bandpass3d.ipynb`` reads the record and
solves nothing, and refuses a record whose script hashes differ from these
files', so editing one forces a rerun::

    python tools/bandpass3d_run.py all --out WORK
    python tools/bandpass3d_run.py merge --out WORK --record docs/tutorials/data

Each stage runs in its own process (``all`` runs them in order, each as a
subprocess), saves its outputs in ``DIR/stages`` and reads its
predecessors', so a failed stage reruns alone:

- ``optimize``: Adam on the pixels of the quarter model at h = 0.1 um, five
  projection steps (beta 2 to 32) of 12 iterations; at the start of each
  step one adaptive sweep of the current design picks the samples the step
  differentiates through.
- ``spectrum``: the thresholded design ``final``, the last iterate and the
  straight strip over 101 wavelengths (adaptive sweeps, samples chosen
  afresh), ``final`` by a uniform sweep at 6 wavelengths (the adaptive
  sweep's check), and |E| on the core mid-plane at the pass-band centre and
  in the lower stop band.
- ``robust``: the eroded, nominal and dilated variants of the last iterate
  over the 101 wavelengths.
- ``fine``: ``final`` on the h = 0.07 um quarter model (the mesh error).
- ``full``: ``final`` on the whole box at h = 0.1 um (the symmetry check).
- ``merge``: the run record, ``bandpass3d.json`` (provenance, settings,
  observations; no result) and ``bandpass3d.npz`` (every solver output),
  into ``--record`` (default ``DIR``). It refuses a record over 1 MB, or one
  whose stages ran at another commit, with other scripts or packages, on
  another machine, or with ``src/`` or ``tools/`` uncommitted.

``--profile smoke`` runs every stage at h = 0.4 um (``fine`` at 0.25 um),
with 2 iterations and 11 or 21 wavelengths: a complete record in minutes, for
development only.

The commit comes from ``git`` in a checkout, else from the
``GFEM_RUN_COMMIT`` environment variable (a ``git archive`` export); the host
label from ``GFEM_RUN_HOST``, else the host name.
"""

import argparse
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import bandpass3d_mesh as bpm
import jax
import jax.numpy as jnp
import numpy as np
import structured_meshes as sm
from scipy.constants import c

import gfem
from gfem import design

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = (
    "tools/bandpass3d_run.py",
    "tools/bandpass3d_mesh.py",
    "tools/bend3d_mesh.py",
)
CODE = ("src", "tools")  # committed, for a record

um = 1e-6
BAND = (1.3, 1.8)  # um, the optimized and plotted wavelengths
PASS_CENTRE, PASS_HALF_WIDTH = 1.55, 0.05  # um
STOP_WAVELENGTH = 1.40  # um, the field map in the lower stop band

# --- the stack ---------------------------------------------------------------


def sellmeier(wavelength_um, terms):
    """The index n with n^2 = 1 + sum B l^2 / (l^2 - C^2), (B, C um) in ``terms``."""
    l2 = wavelength_um**2
    return float(np.sqrt(1 + sum(b * l2 / (l2 - cc**2) for b, cc in terms)))


#: Crystalline silicon at 1.55 um and 293 K, from a tabulated, critically
#: evaluated index (H. H. Li, J. Phys. Chem. Ref. Data 9, 561 (1980)): a
#: constant, with no dispersion formula.
N_CORE = 3.4757
#: Sellmeier terms of fused silica (Malitson, J. Opt. Soc. Am. 55, 1205 (1965)).
SIO2_TERMS = ((0.6961663, 0.0684043), (0.4079426, 0.1162414), (0.8974794, 9.896161))
#: Both indices are taken at the pass-band centre and held over the band: the
#: filter is a geometry study, not a dispersion one.
N_CLADDING = sellmeier(PASS_CENTRE, SIO2_TERMS)  # 1.444024
CORE = gfem.Material(eps_r=N_CORE**2, name="Si")
CLADDING = gfem.Material(eps_r=N_CLADDING**2, name="SiO2")
#: By region: (material, n at 1.55 um, source, Sellmeier terms or None).
INDICES = {
    "core": ("Si", N_CORE, "H. H. Li, J. Phys. Chem. Ref. Data 9, 561 (1980)", None),
    "cladding": ("SiO2", N_CLADDING, "Malitson, JOSA 55, 1205 (1965)", SIO2_TERMS),
}

# --- the recipe ---------------------------------------------------------------

PITCH = 0.05 * um  # 100 x 25 pixels over the quarter model's 5 x 1.25 um
FILTER_RADIUS = 0.15 * um
LEARNING_RATE = 0.1
ADAM_B1, ADAM_B2, ADAM_EPS = 0.9, 0.999, 1e-8
THRESHOLD = 0.5
ROBUST_BETA, ROBUST_DELTA = 64.0, 0.1
CHECK_WAVELENGTHS = np.linspace(1.35, 1.75, 6)  # um, the uniform-sweep check


@dataclasses.dataclass(frozen=True)
class Profile:
    """The size of a run.

    Attributes:
        h: The in-plane cell (um) of the optimization and of the
            ``spectrum``, ``robust`` and ``full`` re-solves.
        h_fine: The in-plane cell (um) of the ``fine`` re-solve.
        betas: The projection sharpness of each continuation step.
        steps_per_beta: The Adam iterations per beta.
        n_band: The objective's wavelengths, uniform over `BAND`.
        n_spectrum: The re-solves' wavelengths, uniform over `BAND`.
    """

    h: float
    h_fine: float
    betas: tuple[float, ...]
    steps_per_beta: int
    n_band: int
    n_spectrum: int

    @property
    def iterations(self):
        """The number of optimization iterations."""
        return len(self.betas) * self.steps_per_beta

    @property
    def band(self):
        """The objective's wavelengths (m)."""
        return np.linspace(*BAND, self.n_band) * um

    @property
    def wavelengths(self):
        """The re-solves' wavelengths (m)."""
        return np.linspace(*BAND, self.n_spectrum) * um


PROFILES = {
    "full": Profile(
        h=0.1,
        h_fine=0.07,
        betas=(2.0, 4.0, 8.0, 16.0, 32.0),
        steps_per_beta=12,
        n_band=51,
        n_spectrum=101,
    ),
    "smoke": Profile(
        h=0.4,
        h_fine=0.25,
        betas=(2.0, 4.0),
        steps_per_beta=1,
        n_band=11,
        n_spectrum=21,
    ),
}


def in_pass_band(wavelengths):
    """1.0 where ``wavelengths`` (m) lie in the pass band, else 0.0."""
    offset = np.abs(np.asarray(wavelengths) / um - PASS_CENTRE)
    return (offset <= PASS_HALF_WIDTH + 1e-9).astype(float)


def model(mesh, *, quarter=True):
    """The strip on the stack: SiO2, the Si strip, the design volume.

    A second-order absorbing boundary on every outer face, the top and bottom
    included; on the quarter model a PEC on y = 0 and a PMC on z = 0. A TE0
    wave port at each end, over a 3.5 um wide window through the whole
    height, with PEC window edges.
    """
    walls = [gfem.PEC("ywall"), gfem.PMC("mirror")] if quarter else []
    return gfem.Model(
        mesh,
        materials={"cladding": CLADDING, "core": CORE, "design": CLADDING},
        boundaries=[gfem.Absorbing("outer", order=2), *walls],
        ports=[
            gfem.WavePort("p1", "port1", pec_edges=("outer",)),
            gfem.WavePort("p2", "port2", pec_edges=("outer",)),
        ],
    )


#: The solver of every stage: direct (PARDISO), with up to 40 adaptive
#: samples. The default cap, 20, was reached on a grey design before the
#: sweep met its tolerance.
DIRECT = gfem.SolverOptions(linear_solver="direct", adaptive_max_samples=40)


def layer_grid(mesh):
    """The design volume's pixels, 0.05 um."""
    return design.LayerGrid(mesh, "design", pitch=PITCH)


def density_filter(grid):
    """The Helmholtz filter of radius 0.15 um on the pixels."""
    return design.helmholtz_filter(grid, radius=FILTER_RADIUS)


def physical(rho, beta, blur):
    """Design parameters -> physical density: filter, project."""
    return design.project(blur(rho), beta)


def material(density, grid):
    """The design volume's permittivity: 0 is SiO2, 1 is Si, linear between."""
    return gfem.MaterialField.interpolate(grid.to_elements(density), CLADDING, CORE)


def missed(t, inband):
    """1 - mean in-band |S21|^2 + mean out-of-band |S21|^2."""
    t_in = jnp.sum(inband * t) / inband.sum()
    t_out = jnp.sum((1 - inband) * t) / (1 - inband).sum()
    return 1 - t_in + t_out, (t_in, t_out)


def sweep(strip, grid, density, wavelengths, *, samples=None):
    """``strip`` with ``density`` over ``wavelengths`` (m), p1 fed, adaptive."""
    return gfem.solve(
        strip.with_material("design", material(density, grid)),
        gfem.Driven(
            frequency=c / wavelengths, excite="p1", sweep="adaptive", samples=samples
        ),
        options=DIRECT,
    )


def column(result):
    """(S11, S21) of a p1-fed solve, complex128, ``(frequency, 2)``."""
    return np.stack(
        [np.asarray(result.s[p, "p1"]) for p in ("p1", "p2")], axis=-1
    ).astype(np.complex128)


def straight_design(grid):
    """The strip continued through the design volume: 1 where |y| < 0.25 um."""
    y = np.asarray(grid.y)[:, None]
    return (np.abs(y) < bpm.CORE_W / 2 * um) * np.ones(grid.shape)


def mirrored(quarter):
    """A quarter-model design (rows y >= 0) on the whole design volume."""
    return np.concatenate([quarter[::-1], quarter], axis=0)


MAP_STEP = 0.025 * um
#: |E| sample centres on the core mid-plane z = 0 of the quarter model.
MAP_X = -bpm.BOX_X * um + MAP_STEP * (
    np.arange(round(2 * bpm.BOX_X * um / MAP_STEP)) + 0.5
)
MAP_Y = MAP_STEP * (np.arange(round(bpm.BOX_Y * um / MAP_STEP)) + 0.5)


def field_map(result, wavelength):
    """|E| (MV/m, float16) on z = 0, rows y >= 0, columns x, p1 fed (1 W)."""
    e = result.e_field(c / wavelength, excite="p1")
    yy, xx = np.meshgrid(MAP_Y, MAP_X, indexing="ij")
    points = np.stack([xx, yy, np.zeros_like(xx)], axis=-1)
    values = np.asarray(e.at(points.reshape(-1, 3))).reshape(points.shape)
    return (np.linalg.norm(values, axis=-1) / 1e6).astype(np.float16)


# --- the stages ---------------------------------------------------------------


def check_mesh(name, strip, grid, *, quarter, all_sampled):
    """Refuse a mesh whose model or design pixels are not the run's.

    Raises:
        RuntimeError: An exterior face of ``strip`` has no boundary condition
            (a default PMC), the layer grid is not 25 x 100 (quarter) or
            50 x 100, or, with ``all_sampled``, a pixel is sampled by no
            element.
    """
    if strip.default_pmc:
        raise RuntimeError(f"{name}: default PMC on {strip.default_pmc}")
    shape = (25, 100) if quarter else (50, 100)
    if tuple(grid.shape) != shape:
        raise RuntimeError(f"{name}: layer grid {tuple(grid.shape)}, not {shape}")
    dead = int((~np.asarray(grid.sampled)).sum())
    if all_sampled and dead:
        raise RuntimeError(f"{name}: {dead} of {grid.sampled.size} pixels unsampled")


class Stage:
    """One stage's run: its work directory, profile and what it records."""

    def __init__(self, name, out, profile):
        """Stage ``name`` in work directory ``out``, with ``PROFILES[profile]``."""
        self.name, self.out, self.profile_name = name, Path(out), profile
        self.profile = PROFILES[profile]
        self.meshes, self.options = {}, dataclasses.asdict(DIRECT)

    def mesh(self, h, *, quarter):
        """``(mesh, name)`` of a `bandpass3d_mesh.bandpass3d` mesh, built once."""
        path = self.out / "meshes" / bpm.mesh_name(h, quarter=quarter)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = sm.write_msh22(
                path.with_suffix(".part.msh"), bpm.bandpass3d(h, quarter=quarter)
            )
            Path(partial).replace(path)
        mesh = gfem.Mesh.from_gmsh(path, length_unit="um")
        self.meshes[path.stem] = {
            "h_um": h,
            "quarter": quarter,
            "tets": len(mesh.tetrahedra),
        }
        return mesh, path.stem

    def design_mesh(self, h, *, quarter=True):
        """``(model, layer grid, name)`` on a `mesh`, after `check_mesh`.

        Every pixel must be sampled on the full profile only: the smoke
        profile's coarse cells leave some unsampled.
        """
        mesh, name = self.mesh(h, quarter=quarter)
        strip, grid = model(mesh, quarter=quarter), layer_grid(mesh)
        check_mesh(
            name,
            strip,
            grid,
            quarter=quarter,
            all_sampled=self.profile_name == "full",
        )
        return strip, grid, name

    def load(self, stage):
        """The arrays a predecessor ``stage`` saved in this work directory."""
        info, arrays = load_stage(self.out, stage)
        if info["profile"] != self.profile_name:
            raise RuntimeError(
                f"{stage} ran with --profile {info['profile']}, this stage with "
                f"--profile {self.profile_name}: rerun {stage} or change profile."
            )
        return arrays

    def final(self):
        """The optimization's thresholded design ``final``, as floats."""
        return self.load("optimize")["final"].astype(float)


def spectrum_of(strip, grid, density, wavelengths):
    """``(S column, sample count, converged)`` of a fresh adaptive sweep."""
    result = sweep(strip, grid, density, wavelengths)
    info = result.sweep
    return column(result), len(info.sampled_frequencies), bool(info.converged)


def optimize(stage):
    """Adam on the raw pixels, beta doubling 2 to 32, samples frozen per beta."""
    profile = stage.profile
    strip, grid, _ = stage.design_mesh(profile.h)
    blur = density_filter(grid)
    wavelengths = profile.band
    inband = jnp.asarray(in_pass_band(wavelengths))

    def loss(rho, beta, samples):
        density = physical(rho, beta, blur)
        result = sweep(strip, grid, density, wavelengths, samples=samples)
        t = jnp.abs(result.s["p2", "p1"]) ** 2
        value, (t_in, t_out) = missed(t, inband)
        return value, (t_in, t_out, jnp.mean(density))

    rho = rho_start = 0.5 + 0.01 * jax.random.normal(jax.random.key(0), grid.shape)
    first, second = jnp.zeros_like(rho), jnp.zeros_like(rho)
    history, samples_per_beta, converged, snapshots = [], [], [], []
    for beta in profile.betas:
        tic = time.perf_counter()
        chosen = sweep(strip, grid, physical(rho, beta, blur), wavelengths).sweep
        samples = tuple(chosen.sampled_frequencies)
        samples_per_beta.append(samples)
        converged.append(bool(chosen.converged))
        print(
            f"beta = {beta:g}: {len(samples)} samples, converged "
            f"{chosen.converged}, {time.perf_counter() - tic:.1f} s",
            flush=True,
        )
        value_and_grad = jax.jit(
            jax.value_and_grad(lambda r, b=beta, s=samples: loss(r, b, s), has_aux=True)
        )
        for _ in range(profile.steps_per_beta):
            k, tic = len(history) + 1, time.perf_counter()
            (value, (t_in, t_out, fill)), g = value_and_grad(rho)
            first = ADAM_B1 * first + (1 - ADAM_B1) * g
            second = ADAM_B2 * second + (1 - ADAM_B2) * g**2
            step = (first / (1 - ADAM_B1**k)) / (
                jnp.sqrt(second / (1 - ADAM_B2**k)) + ADAM_EPS
            )
            rho = jnp.clip(rho - LEARNING_RATE * step, 0.0, 1.0)
            row = (float(value), float(t_in), float(t_out), float(fill), beta)
            history.append((*row, len(samples), time.perf_counter() - tic))
            print(
                f"iteration {k - 1}: beta = {beta:g}, missed = {row[0]:.4f}, "
                f"T in = {row[1]:.4f}, T out = {row[2]:.4f}, "
                f"fill = {row[3]:.3f}, {history[-1][-1]:.1f} s",
                flush=True,
            )
        snapshots.append(np.asarray(physical(rho, beta, blur)))
    last = np.asarray(physical(rho, profile.betas[-1], blur))
    columns = np.array(history).T
    widest = max(map(len, samples_per_beta))
    padded = np.full((len(profile.betas), widest), np.nan)
    for i, samples in enumerate(samples_per_beta):
        padded[i, : len(samples)] = samples
    return {
        "missed_history": columns[0],
        "t_in_history": columns[1],
        "t_out_history": columns[2],
        "fill_history": columns[3],
        "beta_history": columns[4],
        "samples_history": columns[5].astype(np.int64),
        "seconds_history": columns[6],
        "band_wavelengths": wavelengths,
        "sample_frequencies": padded,
        "samples_converged": np.array(converged),
        "rho_start": np.asarray(rho_start, np.float64),
        "rho_final": np.asarray(rho, np.float64),
        "snapshots": np.stack(snapshots).astype(np.float32),
        "last": last.astype(np.float32),
        "final": (last > THRESHOLD).astype(np.uint8),
    }


def spectrum(stage):
    """``final``, the last iterate and the straight strip over the band."""
    profile, opt = stage.profile, stage.load("optimize")
    strip, grid, _ = stage.design_mesh(profile.h)
    wavelengths = profile.wavelengths
    out = {"spectrum_wavelengths": wavelengths}
    designs = {
        "final": stage.final(),
        "last": opt["last"].astype(float),
        "straight": straight_design(grid),
    }
    for key, density in designs.items():
        s, n, ok = spectrum_of(strip, grid, density, wavelengths)
        out |= {f"s_{key}": s, f"n_samples_{key}": n, f"converged_{key}": ok}
    check = CHECK_WAVELENGTHS * um
    maps = np.array([PASS_CENTRE, STOP_WAVELENGTH]) * um
    uniform = gfem.solve(
        strip.with_material("design", material(stage.final(), grid)),
        gfem.Driven(
            frequency=c / np.concatenate([check, maps]), excite="p1", keep_fields=True
        ),
        options=DIRECT,
    )
    s = column(uniform)
    return out | {
        "check_wavelengths": check,
        "s_check": s[: len(check)],
        "map_wavelengths": maps,
        "map_pass": field_map(uniform, maps[0]),
        "map_stop": field_map(uniform, maps[1]),
        "map_x": MAP_X.astype(np.float32),
        "map_y": MAP_Y.astype(np.float32),
    }


def robust(stage):
    """The eroded, nominal and dilated variants of the last iterate."""
    profile, opt = stage.profile, stage.load("optimize")
    strip, grid, _ = stage.design_mesh(profile.h)
    blur = density_filter(grid)
    variants = design.robust(
        blur(jnp.asarray(opt["rho_final"])), beta=ROBUST_BETA, delta=ROBUST_DELTA
    )
    out = {}
    for key in ("eroded", "nominal", "dilated"):
        density = np.asarray(getattr(variants, key))
        s, n, ok = spectrum_of(strip, grid, density, profile.wavelengths)
        out |= {
            key: density.astype(np.float32),
            f"s_{key}": s,
            f"n_samples_{key}": n,
            f"converged_{key}": ok,
        }
    return out


def fine(stage):
    """``final`` on the finer quarter model: the quoted mesh error."""
    strip, grid, _ = stage.design_mesh(stage.profile.h_fine)
    s, n, ok = spectrum_of(strip, grid, stage.final(), stage.profile.wavelengths)
    return {"s_final_fine": s, "n_samples_fine": n, "converged_fine": ok}


def full(stage):
    """``final`` mirrored onto the whole box: checks the quarter model."""
    strip, grid, _ = stage.design_mesh(stage.profile.h, quarter=False)
    density = mirrored(stage.final())
    s, n, ok = spectrum_of(strip, grid, density, stage.profile.wavelengths)
    return {"s_final_full": s, "n_samples_full": n, "converged_full": ok}


RUNS = {
    "optimize": optimize,
    "spectrum": spectrum,
    "robust": robust,
    "fine": fine,
    "full": full,
}
STAGES = tuple(RUNS)


# --- provenance and observations ---------------------------------------------


def run_commit(root):
    """``(commit, dirty paths under src/ and tools/)`` of the code that runs.

    In a git checkout at ``root``: ``git rev-parse HEAD`` and ``git status
    --porcelain -- src tools``. Elsewhere (a ``git archive`` export): the
    ``GFEM_RUN_COMMIT`` environment variable, with no dirty paths.

    Raises:
        RuntimeError: ``root`` is no checkout and ``GFEM_RUN_COMMIT`` is unset.
    """
    executable = shutil.which("git")

    def git(*args):
        return subprocess.run(
            [executable, "-C", str(root), *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    top = None
    if executable:
        with contextlib.suppress(OSError, subprocess.CalledProcessError):
            top = Path(git("rev-parse", "--show-toplevel").strip()).resolve()
    if top == Path(root).resolve():
        status = git("status", "--porcelain", "--untracked-files=all", "--", *CODE)
        dirty = [line[3:] for line in status.splitlines()]
        return git("rev-parse", "HEAD").strip(), dirty
    commit = os.environ.get("GFEM_RUN_COMMIT")
    if not commit:
        raise RuntimeError(
            f"{root} is not a git checkout: set GFEM_RUN_COMMIT to the commit "
            "this tree was exported from (git archive)."
        )
    return commit, []


def clean_commit(root):
    """The commit of `run_commit`, which must have clean ``src/`` and ``tools/``.

    Raises:
        RuntimeError: ``src/`` or ``tools/`` has uncommitted changes, or no
            commit is known (see `run_commit`).
    """
    commit, dirty = run_commit(root)
    if dirty:
        raise RuntimeError(
            f"src/ or tools/ differ from commit {commit}: {', '.join(dirty)}. "
            "Commit them and rerun, so the record names the code that ran."
        )
    return commit


def sha256s():
    """The sha256 of the run script and the mesh builder, by path."""
    return {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in SCRIPTS}


def _read(path):
    try:
        return Path(path).read_text()
    except OSError:
        return ""


def _cpu_model():
    """/proc/cpuinfo's model name, else the cpuid brand (``cpu_brand`` on PATH)."""
    for line in _read("/proc/cpuinfo").splitlines():
        if line.startswith("model name") and "unknown" not in line.lower():
            return line.split(":", 1)[1].strip()
    if helper := shutil.which("cpu_brand"):  # gVisor hides the model in /proc
        out = subprocess.run([helper], capture_output=True, text=True, check=False)
        return out.stdout.strip().split("\t")[-1].strip() or "unknown"
    return platform.processor() or "unknown"


def _physical_cores():
    cores, cpu = set(), {}
    for line in [*_read("/proc/cpuinfo").splitlines(), ""]:
        if ":" in line:
            key, value = (s.strip() for s in line.split(":", 1))
            cpu[key] = value
        elif cpu:
            cores.add((cpu.get("physical id"), cpu.get("core id")))
            cpu = {}
    return len(cores) if (None, None) not in cores else os.cpu_count()


def _memory_limit():
    """The cgroup memory limit in bytes, else the physical memory."""
    total = next(
        (
            int(line.split()[1]) * 1024
            for line in _read("/proc/meminfo").splitlines()
            if line.startswith("MemTotal:")
        ),
        None,
    )
    group = _read("/proc/self/cgroup").strip().partition("::")[2]
    for path in (
        f"/sys/fs/cgroup{group}/memory.max",
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        value = _read(path).strip()
        if value.isdigit() and (total is None or int(value) < total):
            return int(value)
    return total


def _os_name():
    for line in _read("/etc/os-release").splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip('"')
    return platform.platform()


def environment():
    """The machine and package versions a stage ran with."""
    from importlib import metadata

    from gfem._linalg.direct import pardiso_available

    def version(dist):
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            return None

    affinity = getattr(os, "sched_getaffinity", None)
    return {
        "versions": {
            "gfem": gfem.__version__,
            "python": platform.python_version(),
            "ngsolve": version("ngsolve"),
            "jax": jax.__version__,
            "jaxlib": version("jaxlib"),
            "numpy": np.__version__,
            "mkl": version("mkl"),
        },
        "pardiso_available": bool(pardiso_available()),
        "os": _os_name(),
        "kernel": platform.release(),
        "cpu_model": _cpu_model(),
        "physical_cores": _physical_cores(),
        "threads": len(affinity(0)) if affinity else os.cpu_count(),
        "memory_limit_bytes": _memory_limit(),
        "host": os.environ.get("GFEM_RUN_HOST") or platform.node(),
    }


class PeakMemory:
    """The peak RSS of this process and its descendants, sampled every 0.2 s."""

    def __init__(self):
        """Start sampling, in a daemon thread."""
        self._peak = 0
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        while True:
            self._peak = max(self._peak, self._tree())
            time.sleep(0.2)

    @staticmethod
    def _tree():
        total, todo = 0, [os.getpid()]
        while todo:
            pid = todo.pop()
            for line in _read(f"/proc/{pid}/status").splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
            with contextlib.suppress(OSError):
                for task in Path(f"/proc/{pid}/task").iterdir():
                    todo += map(int, _read(task / "children").split())
        return total

    @property
    def peak_bytes(self):
        """The largest sample, or this process's own peak if larger."""
        import resource  # Unix only

        own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # kB
        return max(self._peak, self._tree(), own)


def _utc():
    return datetime.now(UTC).isoformat(timespec="seconds")


def _stage_files(out, stage):
    folder = Path(out) / "stages"
    return folder / f"{stage}.json", folder / f"{stage}.npz"


def load_stage(out, stage):
    """``(info, arrays)`` a stage saved in the work directory ``out``."""
    info_path, npz_path = _stage_files(out, stage)
    if not info_path.exists():
        raise FileNotFoundError(
            f"no {stage} outputs in {out}: run "
            f"`python tools/bandpass3d_run.py {stage} --out {out}` first."
        )
    with np.load(npz_path) as npz:
        return json.loads(info_path.read_text()), {k: npz[k] for k in npz.files}


def command_line(argv):
    """The command that reruns ``argv`` (``sys.argv``) from the repository root."""
    return shlex.join(["python", "tools/bandpass3d_run.py", *argv[1:]])


def run_stage(name, out, profile):
    """Run one stage and save its arrays and record in ``out/stages``."""
    memory, start, tic = PeakMemory(), _utc(), time.perf_counter()
    (commit, dirty), hashes = run_commit(ROOT), sha256s()
    info_path, npz_path = _stage_files(out, name)
    info_path.unlink(missing_ok=True)  # a stage's record exists only once it is done
    stage = Stage(name, out, profile)
    arrays = RUNS[name](stage)
    info = {
        "stage": name,
        "profile": profile,
        "command": command_line(sys.argv),
        "start_utc": start,
        "end_utc": _utc(),
        "commit": commit,
        "dirty": dirty,
        "sha256": hashes,
        "environment": environment(),
        "meshes": stage.meshes,
        "solver_options": stage.options,
        "observations": {
            "wall_s": round(time.perf_counter() - tic, 1),
            "peak_rss_bytes": memory.peak_bytes,
        },
    }
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    with npz_path.open("wb") as f:
        np.savez_compressed(f, **arrays)
    info_path.write_text(json.dumps(info, indent=1) + "\n")
    observed = info["observations"]
    print(
        f"{name}: {observed['wall_s']} s, "
        f"peak RSS {observed['peak_rss_bytes'] / 2**30:.2f} GiB"
    )


# --- the run record -----------------------------------------------------------
RECORD = ("bandpass3d.json", "bandpass3d.npz")
#: The caps on the run record: both files together, and each one (bytes).
MAX_RECORD_BYTES = 1_000_000
MAX_FILE_BYTES = 3_000_000

RECORD_KEYS = ("profile", "provenance", "settings", "observations")
PROVENANCE_KEYS = (
    "commit",
    "versions",
    "pardiso_available",
    "os",
    "kernel",
    "cpu_model",
    "physical_cores",
    "threads",
    "memory_limit_bytes",
    "host",
    "stages",
    "sha256",
)
SETTINGS_KEYS = (
    "band_um",
    "pass_band_um",
    "objective",
    "indices",
    "geometry",
    "profile_h_um",
    "meshes",
    "order",
    "solver_options",
    "schedule",
    "filter_radius_um",
    "pitch_um",
    "symmetry",
    "threshold",
    "robust",
    "maps",
)
NPZ_KEYS = (
    *("missed_history", "t_in_history", "t_out_history", "fill_history"),
    *("beta_history", "samples_history", "seconds_history", "band_wavelengths"),
    *("sample_frequencies", "samples_converged", "rho_start", "rho_final"),
    *("snapshots", "last", "final", "spectrum_wavelengths"),
    *("s_final", "s_last", "s_straight", "s_check", "check_wavelengths"),
    *("n_samples_final", "n_samples_last", "n_samples_straight"),
    *("converged_final", "converged_last", "converged_straight"),
    *("map_wavelengths", "map_pass", "map_stop", "map_x", "map_y"),
    *("eroded", "nominal", "dilated", "s_eroded", "s_nominal", "s_dilated"),
    *("n_samples_eroded", "n_samples_nominal", "n_samples_dilated"),
    *("converged_eroded", "converged_nominal", "converged_dilated"),
    *("s_final_fine", "n_samples_fine", "converged_fine"),
    *("s_final_full", "n_samples_full", "converged_full"),
)

#: The observations recorded for every stage: wall time, peak memory.
OBSERVATION_KEYS = ("wall_s", "peak_rss_bytes")


def settings(profile, infos):
    """The record's settings: the model, the meshes, the solvers, the recipe."""
    meshes = {}
    for stage, info in infos.items():
        for name, entry in info["meshes"].items():
            merged = meshes.setdefault(name, {"stages": []})
            merged.update(entry)
            merged["stages"].append(stage)
    return {
        "band_um": [*BAND, profile.n_band, profile.n_spectrum],
        "pass_band_um": [PASS_CENTRE - PASS_HALF_WIDTH, PASS_CENTRE + PASS_HALF_WIDTH],
        "objective": "1 - mean in-band |S21|^2 + mean out-of-band |S21|^2 over "
        "the n_band wavelengths, one adaptive sweep, p1 fed",
        "indices": {
            region: {"material": name, "n": n, "source": source, "sellmeier": terms}
            for region, (name, n, source, terms) in INDICES.items()
        },
        "geometry": {
            "core_width_um": bpm.CORE_W,
            "core_thickness_um": bpm.CORE_T,
            "z_um": [-bpm.Z_TOP, bpm.Z_TOP],
            "box_half_size_um": [bpm.BOX_X, bpm.BOX_Y],
            "design_half_size_um": [bpm.DESIGN_X, bpm.DESIGN_Y],
            "port_window_half_width_um": bpm.PORT,
            "quarter_model": "y >= 0 (PEC on y = 0), z >= 0 (PMC on z = 0)",
        },
        "profile_h_um": {"h": profile.h, "h_fine": profile.h_fine},
        "meshes": meshes,
        "order": DIRECT.order,
        "solver_options": {
            stage: info["solver_options"] for stage, info in infos.items()
        },
        "schedule": {
            "betas": list(profile.betas),
            "steps_per_beta": profile.steps_per_beta,
            "iterations": profile.iterations,
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "adam": [ADAM_B1, ADAM_B2, ADAM_EPS],
            "clip": [0.0, 1.0],
            "start": "0.5 + 0.01 N(0, 1), jax.random.key(0)",
            "samples": "chosen by one adaptive sweep of the projected design at "
            "the start of each beta, frozen under the gradient",
        },
        "filter_radius_um": FILTER_RADIUS / um,
        "pitch_um": PITCH / um,
        "symmetry": "y -> -y and z -> -z, by the quarter model",
        "threshold": THRESHOLD,
        "robust": {"beta": ROBUST_BETA, "delta": ROBUST_DELTA},
        "maps": {
            "quantity": "|E| (MV/m, float16) on z = 0, p1 fed with 1 W incident",
            "step_um": MAP_STEP / um,
            "shape": ["y", "x"],
        },
    }


def _same_keys(what, got, wanted):
    if set(got) != set(wanted):
        missing, extra = set(wanted) - set(got), set(got) - set(wanted)
        raise ValueError(
            f"{what}: missing {sorted(missing)}, unexpected {sorted(extra)}"
        )


def write_record(record, arrays, dest):
    """Write ``bandpass3d.json`` and ``bandpass3d.npz`` into ``dest``, after checks.

    Raises:
        ValueError: A key is missing or unexpected, or the files would pass
            `MAX_FILE_BYTES` each or `MAX_RECORD_BYTES` together (nothing is
            written then).
    """
    _same_keys("record", record, RECORD_KEYS)
    _same_keys("provenance", record["provenance"], PROVENANCE_KEYS)
    _same_keys("settings", record["settings"], SETTINGS_KEYS)
    _same_keys("observations", record["observations"], STAGES)
    for stage, seen in record["observations"].items():
        _same_keys(f"observations of {stage}", seen, OBSERVATION_KEYS)
    _same_keys("arrays", arrays, NPZ_KEYS)
    text = (json.dumps(record, indent=1) + "\n").encode()
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    payloads = dict(zip(RECORD, (text, buffer.getvalue()), strict=True))
    sizes = {name: len(payload) for name, payload in payloads.items()}
    for name, size in sizes.items():
        if size > MAX_FILE_BYTES:
            raise ValueError(f"{name} would be {size} bytes, over {MAX_FILE_BYTES}")
    if sum(sizes.values()) > MAX_RECORD_BYTES:
        raise ValueError(
            f"the run record would be {sum(sizes.values())} bytes ({sizes}), "
            f"over {MAX_RECORD_BYTES}"
        )
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        (dest / name).write_bytes(payload)


#: What `merge` compares across stages: the environment but the host label
#: and the kernel, which change from one container of a machine to the next.
MACHINE_KEYS = (
    "versions",
    "pardiso_available",
    "os",
    "cpu_model",
    "physical_cores",
    "threads",
    "memory_limit_bytes",
)


def mismatches(info, first, commit, hashes):
    """How a stage's ``info`` differs from the run `merge` writes: [] if not.

    The run is at ``commit`` with scripts of sha256 ``hashes``, the profile
    and machine (`MACHINE_KEYS`) of the optimization's ``first``.
    """
    machine = {k: first["environment"][k] for k in MACHINE_KEYS}
    return [
        f"{what} {got!r}, not {wanted!r}"
        for what, got, wanted in (
            ("commit", info["commit"], commit),
            ("uncommitted", info["dirty"], []),
            ("scripts", info["sha256"], hashes),
            ("profile", info["profile"], first["profile"]),
            ("machine", {k: info["environment"][k] for k in MACHINE_KEYS}, machine),
        )
        if got != wanted
    ]


def merge(out, dest):
    """Write the run record from the stages saved in ``out``, into ``dest``.

    Raises:
        RuntimeError: ``src/`` or ``tools/`` is uncommitted, or a stage ran
            at another commit, with other scripts, another profile or on
            another machine or package versions than the optimization (see
            `mismatches`).
    """
    loaded = {stage: load_stage(out, stage) for stage in STAGES}
    infos = {stage: info for stage, (info, _) in loaded.items()}
    commit, hashes = clean_commit(ROOT), sha256s()
    first = infos["optimize"]
    for stage, info in infos.items():
        if problems := mismatches(info, first, commit, hashes):
            raise RuntimeError(f"rerun {stage}: it ran with {'; '.join(problems)}")
    arrays = {}
    for _, stage_arrays in loaded.values():
        arrays |= stage_arrays
    record = {
        "profile": first["profile"],
        "provenance": {
            "commit": commit,
            **first["environment"],
            "stages": {
                stage: {k: info[k] for k in ("start_utc", "end_utc", "command")}
                for stage, info in infos.items()
            },
            "sha256": hashes,
        },
        "settings": settings(PROFILES[first["profile"]], infos),
        "observations": {stage: info["observations"] for stage, info in infos.items()},
    }
    write_record(record, arrays, dest)
    for name in RECORD:
        print(f"{Path(dest) / name}: {(Path(dest) / name).stat().st_size} bytes")


def main(argv=None):
    """Run a stage, the merge, or ``all`` of them in order (one process each)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=(*STAGES, "merge", "all"))
    parser.add_argument("--out", type=Path, required=True, help="the work directory")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="full")
    parser.add_argument(
        "--record", type=Path, help="merge: the record's directory (default --out)"
    )
    args = parser.parse_args(argv)
    if args.stage == "all":
        record = ["--record", str(args.record)] if args.record else []
        for stage in (*STAGES, "merge"):
            command = [sys.executable, __file__, stage, "--out", str(args.out)]
            subprocess.run([*command, "--profile", args.profile, *record], check=True)
    elif args.stage == "merge":
        merge(args.out, args.record or args.out)
    else:
        run_stage(args.stage, args.out, args.profile)


if __name__ == "__main__":
    main()
