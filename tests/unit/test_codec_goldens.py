"""Golden encodings of every value class gfem registers with the codec.

Each case builds one value from literals and pins what the codec makes of it:

- ``file``: the JSON text written to a job or result file, key order as
  written (a changed order is a changed file);
- ``key``: the text of the solve key's encoding, through ``_canonical``;
- ``arrays``: each sidecar array of both modes, by path, with dtype, shape and
  a sha256 of its C-order bytes;
- ``value_key``: the sha256 the solve key takes of a value, the key text then
  the arrays in sorted path order.

A class that has fields left out of its encoding at their default is built
twice, with and without them. Files and keys written by older gfem versions
must read and hash as before, so a refactor of the registrations has to
reproduce every byte of this data.

Regenerate after an intended change of the format::

    GFEM_REGEN_CODEC_GOLDENS=1 pytest tests/unit/test_codec_goldens.py
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem import _codec, _solve_cache
from gfem._field import ReducedFields
from gfem._incident import IncidentPart
from gfem._line_section import LineSection
from gfem._materials import Blend, PixelGeometry
from gfem._optical_shift import _Sampling
from gfem._pml import Layers, Side, Stretch
from gfem._port_section import PortSection, SectionBend
from gfem._raman_spectrum import RamanSpectrum
from gfem.job import _Excluded
from gfem.mesh import Region, _hash_array
from gfem.model import EnclosedBy
from gfem.thermal import _FieldTrace
from gfem.thermo_optic import _RouteSampler, _RouteTrace, _ShiftTrace

DATA = Path(__file__).parent / "data" / "codec_goldens.json"
REGEN = os.environ.get("GFEM_REGEN_CODEC_GOLDENS") == "1"

# the solve key's environment holds gfem's code digest, which any edit changes
ENV = {"gfem": "0.0.0", "gfem_code": "0" * 64, "ngsolve": "0.0"}


def _registered(tag: str) -> type:
    """The class registered under ``tag``."""
    return _codec._BY_TAG[tag].cls


# --- literal inputs -----------------------------------------------------------------

# one tetrahedron and its four faces; every number is an exact literal, so the
# mesh file, its sha256 and its topology digest are the same everywhere
NODES = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
TETS = np.array([[0, 1, 2, 3]])
TRIS = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
TRI_NAMES = ["bottom", "side", "side", "top"]
# two triangles of a square, its four sides
NODES2 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
CELLS2 = np.array([[0, 1, 2], [0, 2, 3]])
SEGS2 = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
SEG_NAMES2 = ["bottom", "right", "top", "left"]


class Workspace:
    """Files of one test: the meshes written as text, and the base directory."""

    def __init__(self, base: Path) -> None:
        self.base = base
        self.path3 = sm.write_msh22(
            base / "tet.msh", (NODES, TETS, ["oxide"], TRIS, TRI_NAMES)
        )
        self.path2 = sm.write_msh22(
            base / "square.msh", (NODES2, CELLS2, ["core", "core"], SEGS2, SEG_NAMES2)
        )
        self.mesh = gfem.Mesh.from_gmsh(self.path3, length_unit="um")
        self.mesh2 = gfem.Mesh.from_gmsh(self.path2, length_unit="um")
        self.section = gfem.Mesh.from_gmsh_cross_section(
            self.path2, length_unit="um", thickness=0.5
        )
        # no file: a refined mesh; a moved mesh holds its nodes
        self.memory = gfem.Mesh(self.mesh.nodes, _no_source(self.mesh))
        self.memory2 = gfem.Mesh(self.mesh2.nodes, _no_source(self.mesh2))
        self.moved = gfem.Mesh(self.mesh.nodes + 0.25, self.mesh._topology)

    def model(self, mesh: Any = None, **kw: Any) -> gfem.Model:
        """The one-region model of a mesh."""
        mesh = self.mesh if mesh is None else mesh
        region = (
            "core" if mesh.nodes.shape[1] == 2 or mesh.section_thickness else "oxide"
        )
        return gfem.Model(mesh, materials={region: gfem.Material(eps_r=4.0)}, **kw)

    def with_pml(self, model: gfem.Model, pml: gfem.PML) -> gfem.Model:
        """``model`` with a layer set as an attribute.

        A real layer needs a mesh with an interior box and a layer around it,
        which a one-tetrahedron mesh has not; the codec reads ``model.pml``.
        """
        out = copy.copy(model)
        object.__setattr__(out, "pml", pml)
        return out


def _no_source(mesh: gfem.Mesh) -> Any:
    return dataclasses.replace(mesh._topology, source=None)


def _new(cls: type, **kw: Any) -> Any:
    """``cls`` with the given fields and the others at their defaults, unchecked.

    The codec reads attributes only, so a result or a field whose constructor
    needs a solve is built field by field from small literal arrays; a field
    without a default must be given.
    """
    obj = object.__new__(cls)
    for f in dataclasses.fields(cls):
        if not f.init:
            continue
        if f.name in kw:
            value = kw.pop(f.name)
        elif f.default is not dataclasses.MISSING:
            value = f.default
        elif f.default_factory is not dataclasses.MISSING:
            value = f.default_factory()
        else:
            raise TypeError(f"{cls.__name__}: {f.name} is required.")
        object.__setattr__(obj, f.name, value)
    if kw:
        raise TypeError(f"{cls.__name__}: no field {sorted(kw)}.")
    return obj


def _arr(*shape: int, dtype: Any = float) -> np.ndarray:
    """The integers ``1 .. n`` as an array of ``shape``: exact in every dtype."""
    n = int(np.prod(shape))
    return np.arange(1, n + 1).reshape(shape).astype(dtype)


def _jarr(*shape: int, dtype: Any = float) -> Any:
    return jnp.asarray(_arr(*shape, dtype=dtype))


# --- the cases ------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Spec:
    """A class, how it is built, its default and the variants with fields set.

    Attributes:
        cls: The registered class.
        base: ``w -> arguments`` of the default-built instance.
        variants: Variant name -> ``w -> arguments`` that replace those of
            ``base``; each is a value with fields left out at their default set.
        new: Build with `_new` instead of the constructor.
    """

    cls: type
    base: Callable[[Workspace], dict[str, Any]]
    variants: dict[str, Callable[[Workspace], dict[str, Any]]] = dataclasses.field(
        default_factory=dict
    )
    new: bool = False
    tag: str | None = None


SPECS: list[Spec] = []


def spec(
    cls: type,
    base: Any = None,
    variants: dict[str, Any] | None = None,
    *,
    new: bool = False,
    tag: str | None = None,
) -> None:
    """Add a class; ``base`` and the variants are dicts or ``w -> dict``."""

    def lift(x: Any) -> Callable[[Workspace], dict[str, Any]]:
        return x if callable(x) else (lambda _w, x=x: x)

    SPECS.append(
        Spec(
            cls,
            lift(base or {}),
            {k: lift(v) for k, v in (variants or {}).items()},
            new=new,
            tag=tag,
        )
    )


def _singles(d: dict[str, Any]) -> dict[str, Any]:
    """Each argument alone, then all together."""
    out = {k: {k: v} for k, v in d.items()}
    out["all"] = dict(d)
    return out


def _built(case: Spec, name: str, w: Workspace) -> Any:
    kw = case.base(w)
    if name:
        kw = kw | case.variants[name](w)
    return _new(case.cls, **kw) if case.new else case.cls(**kw)


# boundaries and ports
spec(gfem.PEC, {"surface": "top"})
spec(gfem.PMC, {"surface": "top"})
spec(gfem.Absorbing, {"surface": "top"}, {"order": {"order": 2}})
spec(
    gfem.Conductor,
    {"surface": "top", "conductivity": 5.8e7},
    {"all": {"thickness": 1e-6}},
)
spec(gfem.Convection, {"surface": "top", "coefficient": 10.0, "ambient": 300.0})
spec(gfem.Radiation, {"surface": "top", "emissivity": 0.5, "ambient": 300.0})
spec(gfem.ThermalContact, {"surface": "top", "resistance": 1e-4})
spec(gfem.FixedTemperature, {"surface": "top", "temperature": 300.0})
spec(gfem.HeatFlux, {"surface": "top", "flux": 5.0})
spec(
    gfem.Impedance,
    {"surface": "top", "resistance": 50.0},
    {"lc": {"inductance": 1e-9, "capacitance": 1e-12}},
)
spec(gfem.Periodic, {"surfaces": ("bottom", "top")})
spec(
    gfem.SymmetryPlane,
    {"axis": "x", "wall": "PEC"},
    {"position": {"position": 0.5}},
)
spec(gfem.Ohmic, {"surface": "top"})
spec(
    gfem.Schottky,
    {"surface": "top", "barrier": 0.7},
    {"velocity": {"velocity": (1e5, 2e5)}},
)
spec(gfem.Gate, {"surface": "top", "work_function": 4.1})
spec(
    gfem.LumpedPort,
    {"name": "p", "surface": "top", "direction": "+z", "resistance": 50.0},
)
spec(
    gfem.WavePort,
    {"name": "w", "surface": "top"},
    _singles({"polarity": ((0.0, 1e-6, 0.0), "+y"), "allow_evanescent": True}),
)
spec(
    gfem.FloquetPort,
    {"name": "f", "surface": "top", "polarization": "TE"},
    {"order": {"order": (1, -1), "offset": 0.5}},
)
spec(
    gfem.PML,
    {"regions": ("oxide",)},
    {"set": {"target_reflection": 1e-4, "reference_frequency": 2e9}},
)
spec(EnclosedBy, {"surfaces": ("a", "b")})

# sources
spec(
    gfem.PlaneWave,
    {"name": "pw", "theta": 0.5, "phi": 0.25, "polarization": "TE", "amplitude": 2.0},
)
spec(
    gfem.GaussianBeam, {"name": "gb", "waist": 1e-6, "theta": 0.5, "polarization": "TM"}
)
spec(
    gfem.LaguerreGaussianBeam,
    {"name": "lg", "waist": 1e-6, "theta": 0.5, "charge": 1, "polarization": "TE"},
)
spec(
    gfem.BesselBeam,
    {"name": "bb", "cone_angle": 0.25, "theta": 0.5, "charge": 1, "polarization": "TE"},
)
spec(
    gfem.ElectricDipole,
    {"name": "ed", "position": (0.0, 0.0, 1.0), "moment": (0.0, 0.0, 1.0)},
    {"line": {"position": (0.5, 1.0)}},
)
spec(
    gfem.MagneticDipole,
    {"name": "md", "position": (0.0, 0.0, 1.0), "moment": (0.0, 1.0, 0.0)},
)
spec(
    gfem.LineCurrent,
    {"name": "lc", "start": (0.0, 0.0, 1.0), "end": (0.0, 0.5, 1.0), "current": 0.5},
)
spec(
    gfem.SurfaceCurrent,
    {
        "name": "sc",
        "corner": (0.0, 0.0, 1.0),
        "sides": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        "density": (1.0, 0.0, 0.0),
    },
)

# materials: the optical, solid and semiconductor properties are left out unset;
# groups that exclude each other (an optical and a solid material) are variants
_EO = np.full((6, 3), 1e-12)
_SEMI = {
    "intrinsic_carrier_density": 1e16,
    "electron_lifetime": 1e-6,
    "hole_lifetime": 2e-7,
    "trap_level": 0.25,
    "electron_auger_coefficient": 1e-43,
    "hole_auger_coefficient": 2e-43,
    "electron_affinity": 4.05,
    "intrinsic_level": 0.5,
}
_MOBILITY = gfem.Mobility.constant(0.14, 0.045)
_OPTICAL = {
    "nonlinear_index": 1e-19,
    "two_photon_absorption": 1e-11,
    "electro_optic_tensor": _EO,
    "photoelastic_tensor": np.full((6, 6), 0.125),
    "second_order_nonlinear_tensor": np.full((3, 6), 1e-12),
}
_SOLID = {
    "stiffness": np.eye(6) * 1e11,
    "piezoelectric_tensor": np.full((3, 6), 0.25),
    "mechanical_quality_factor": 100.0,
}
_RAMAN = gfem.RamanSpectrum.lorentzian(1e-13, 1.5e13, 5e11, 2e14, symmetry="isotropic")
_MATERIAL = {
    **{f"optical_{k}": {k: v} for k, v in _OPTICAL.items()},
    "optical": _OPTICAL,
    "kerr_anisotropy": {"nonlinear_index": 1e-19, "nonlinear_anisotropy": 0.5},
    "raman": {"raman_spectrum": _RAMAN},
    **{
        f"solid_{k}": {"mass_density": 2000.0, "stiffness": _SOLID["stiffness"], k: v}
        for k, v in _SOLID.items()
    },
    "solid": {"mass_density": 2000.0, **_SOLID},
    **{f"semiconductor_{k}": {k: v} for k, v in _SEMI.items()},
    "semiconductor": _SEMI,
    "mobility": {"mobility": _MOBILITY},
}
spec(gfem.Material, {"eps_r": 2.0}, _MATERIAL)
spec(
    gfem.MaterialField,
    lambda _w: {"region": "oxide", "eps_r": jnp.asarray([2.0, 3.0])},
    # a field has no Raman spectrum and no Kerr anisotropy
    {k: v for k, v in _MATERIAL.items() if k not in ("raman", "kerr_anisotropy")},
)

# dispersion terms and laws
_TERMS = (
    gfem.Drude(plasma_frequency=2e15, damping=1e13),
    gfem.Lorentz(delta_eps=1.5, resonance_frequency=3e14, damping=1e12),
    gfem.Debye(delta_eps=2.0, relaxation_frequency=1e10),
    gfem.DjordjevicSarkar(delta_eps=0.5, low_frequency=1e3, high_frequency=1e12),
)
spec(gfem.Drude, {"plasma_frequency": 2e15, "damping": 1e13})
spec(gfem.Lorentz, {"delta_eps": 1.5, "resonance_frequency": 3e14, "damping": 1e12})
spec(gfem.Debye, {"delta_eps": 2.0, "relaxation_frequency": 1e10})
spec(
    gfem.DjordjevicSarkar,
    {"delta_eps": 0.5, "low_frequency": 1e3, "high_frequency": 1e12},
)
spec(
    gfem.PermittivityLaw,
    {"eps_inf": 2.0, "terms": _TERMS[:2]},
    {"range": {"frequency_range": (1e9, 1e10)}},
)
spec(
    gfem.PermeabilityLaw,
    {"mu_inf": 2.0, "terms": _TERMS[:2]},
    {"range": {"frequency_range": (1e9, 1e10)}},
)
spec(
    gfem.Mobility,
    {"mu_max": (0.14, 0.045)},
    {"saturation": {"saturation_velocity": (1e5, 8e4)}},
)
spec(
    RamanSpectrum,
    {
        "shift": np.array([0.0, 1.0, 2.0]),
        "gain": np.array([0.0, 1.0, 0.5]),
        "frequency": 2e14,
        "symmetry": "isotropic",
    },
    {"perpendicular": {"perpendicular_gain": np.array([0.0, 0.25, 0.5])}},
)
spec(
    gfem.SheetField,
    {"fill": jnp.asarray([0.25, 0.5])},
    {"surface": {"surface": "top"}},
)
spec(
    PixelGeometry,
    {"region": "oxide", "origin": (0.0, 0.0), "pitch": 0.5, "shape": (2, 2)},
    {"periodic": {"periodic": (True, False)}},
)
spec(
    Blend,
    {"void": 1.0 + 0.0j, "solid": 4.0 + 0.0j, "scheme": "simp", "penalty": 3.0},
    {
        "others": {"others": (("mu_r", 1.0, 2.0),)},
        "pixels": {
            "pixels": PixelGeometry(
                region="oxide", origin=(0.0, 0.0), pitch=0.5, shape=(2, 2)
            )
        },
    },
)

# model parts
_STACK = {
    "layers": [gfem.Material(eps_r=1.0), gfem.Material(eps_r=2.0)],
    "interfaces": (0.5,),
}
spec(Region, {"name": "oxide", "tag": 1, "dim": 3})
spec(
    gfem.Background,
    {"layers": gfem.Material(eps_r=1.0)},
    {
        "interfaces": {**_STACK},
        "ground": {"layers": [gfem.Material(eps_r=2.0)], "ground": 0.25},
        "all": {**_STACK, "ground": 0.0},
    },
)
spec(
    IncidentPart,
    lambda _w: {
        "source": gfem.PlaneWave("pw", theta=0.5, polarization="TE"),
        "background": gfem.Background(gfem.Material(eps_r=1.0)),
    },
    {"layers": {"layers": ("pml",)}, "is_incident": {"is_incident": True}},
)
spec(
    _Excluded,
    {"em": ("oxide",), "thermal": ("a",), "dc_conduction": ()},
    _singles({"mechanical": ("m",), "semiconductor": ("s",)}),
    new=True,
    tag="Excluded",
)
spec(gfem.DampingFrame, {"regions": ("oxide",), "loss_factor": 1.2})
spec(gfem.Bend, {"radius": 5e-6, "outward": (1.0, 0.0, 0.0), "at": (0.0, 0.0, 0.0)})
_SIDE = Side(axis=2, sign=1, face=1.0, thickness=0.5, regions=("pml",))
_LAYERS = Layers(
    lower=(0.0, 0.0, 0.0),
    upper=(1.0, 1.0, 1.0),
    sides=(_SIDE,),
    elements=_arr(1, 4, dtype=int),
    nodes=_arr(4, 3),
)
spec(Side, {"axis": 2, "sign": 1, "face": 1.0, "thickness": 0.5, "regions": ("pml",)})
spec(
    Layers,
    {
        "lower": (0.0, 0.0, 0.0),
        "upper": (1.0, 1.0, 1.0),
        "sides": (_SIDE,),
        "elements": _arr(1, 4, dtype=int),
        "nodes": _arr(4, 3),
    },
)
spec(
    Stretch, {"layers": _LAYERS, "target_reflection": 1e-6, "reference_frequency": 1e9}
)
spec(SectionBend, {"radius": 5e-6, "outward": np.array([1.0, 0.0]), "offset": 0.5})

# options and problems
spec(
    gfem.SolverOptions,
    {},
    {
        **_singles({"time_scheme": "theta", "theta": 0.5, "gauge": "none"}),
        "petsc_options": {
            "linear_solver": "petsc",
            "petsc_options": {"ksp_type": "gmres", "pc_type": "lu"},
        },
        "theta_scheme": {"time_scheme": "theta", "theta": 0.75},
        "tuned": {
            "order": 1,
            "linear_solver": "direct",
            "tolerance": 1e-8,
            "threads": 2,
        },
    },
)
_DRIVEN = {"frequency": 1e9, "excite": "p"}
spec(
    gfem.Driven,
    _DRIVEN,
    {
        "polarization": {"polarization": "Hz"},
        "sources": {"sources": (gfem.PlaneWave("pw", theta=0.5, polarization="TE"),)},
        "source_fields": {
            "sources": (
                gfem.MagneticDipole(
                    "md", position=(0.0, 0.0, 1.0), moment=(0.0, 1.0, 0.0)
                ),
            ),
            "source_fields": False,
        },
        "sweep": {"frequency": (1e9, 2e9), "sweep": "adaptive", "samples": (1e9, 2e9)},
        "kept": {"keep_fields": True, "wave_vector": (1.0, 2.0, 0.0)},
    },
)
spec(
    gfem.Eigenmode,
    {"target": 1e9},
    {"more": {"n_modes": 3, "wave_vector": (1.0, 0.0, 0.0)}},
)
spec(
    gfem.PortMode,
    {"port": "w", "frequency": 1e9},
    {
        "polarization": {"polarization": "Hz"},
        "bend": {"bend": gfem.Bend(5e-6, outward=(1.0, 0.0, 0.0), at=(0.0, 0.0, 0.0))},
        "mode": {"mode": 2},
    },
)
spec(
    gfem.Electrostatic, {"terminals": {"top": "top"}}, {"ground": {"ground": "bottom"}}
)
spec(gfem.DCConduction, {"terminals": {"top": "top"}}, {"ground": {"ground": "bottom"}})
spec(
    gfem.Piezoelectric,
    {"frequency": 1e9, "terminals": {"top": "top"}},
    {
        "set": {
            "ground": "bottom",
            "clamped": "side",
            "damping_frame": gfem.DampingFrame(("oxide",)),
            "keep_fields": True,
        }
    },
)
spec(
    gfem.MechanicalEigenmode,
    {"target": 1e9},
    {
        "pml": {"pml": gfem.PML(("oxide",))},
        "quality_factor": {"pml": gfem.PML(("oxide",)), "target_quality_factor": 100.0},
    }
    | {
        "clamped": {
            "clamped": {"side": "x"},
            "wavenumber": 1.0,
            "damping_frame": gfem.DampingFrame(("oxide",)),
            "ground": "bottom",
        }
    },
)
_HEAT = gfem.HeatSource.uniform("oxide", power=1.0)
spec(gfem.SteadyThermal, {}, {"heat": {"heat": _HEAT}})
spec(
    gfem.ElectroThermal,
    {"terminals": {"a": "top"}, "ground": "bottom", "voltage": 0.5},
    {"current": {"voltage": None, "current": {"a": 1e-3}}, "heat": {"heat": _HEAT}},
)
spec(
    gfem.TransientThermal,
    {"duration": 1.0, "steps": 4},
    {
        "set": {
            "heat": _HEAT,
            "waveform": ((0.0, 1.0), (0.5, 0.25)),
            "initial_temperature": 300.0,
            "traces": {
                "t": gfem.Trace.point((0.0, 0.0, 0.0)),
                "m": gfem.Trace.mean("oxide"),
            },
            "keep_fields": True,
        }
    },
)
spec(
    gfem.KerrDriven,
    {"frequency": 2e14, "incident_power": 1e-3, "excite": "p"},
    {
        "set": {
            "incident_power": (1e-3, 2e-3),
            "polarization": "Ez",
            "keep_fields": True,
        }
    },
)


# values built by a class method, a conversion or a mesh: named, with their tag
EXTRAS: list[tuple[type, str, Callable[[Workspace], Any], bool]] = []


def extra(
    cls: type, name: str, make: Callable[[Workspace], Any], *, new: bool = False
) -> None:
    """A case built by ``make``; ``new`` says it is built field by field."""
    EXTRAS.append((cls, name, make, new))


# a temperature law writes its form and only the parameters that form uses
for _name, _law in (
    (
        "linear",
        lambda _w: gfem.TemperatureLaw.linear(2.0, 1e-3, reference_temperature=300.0),
    ),
    (
        "reciprocal_linear",
        lambda _w: gfem.TemperatureLaw.reciprocal_linear(
            2.3e6, 3.9e-3, reference_temperature=300.0
        ),
    ),
    (
        "power",
        lambda _w: gfem.TemperatureLaw.power(148.0, -1.3, reference_temperature=300.0),
    ),
    (
        "table",
        lambda _w: gfem.TemperatureLaw.table([200.0, 300.0, 400.0], [1.0, 2.0, 5.0]),
    ),
):
    extra(gfem.TemperatureLaw, _name, _law)

extra(
    gfem.Doping,
    "uniform",
    lambda _w: gfem.Doping.uniform("oxide", dopant="donor", density=1e23),
)
extra(
    gfem.Doping,
    "implant",
    lambda _w: gfem.Doping.implant(
        "oxide",
        dopant="acceptor",
        peak=1e24,
        depth=1e-7,
        straggle=5e-8,
        surface=0.0,
        lateral_straggle=1e-8,
    ),
)
extra(
    gfem.Doping,
    "diffusion",
    lambda _w: gfem.Doping.diffusion(
        "oxide",
        dopant="donor",
        surface_density=1e25,
        diffusion_length=1e-7,
        surface=0.0,
        window=(0.0, 1.0),
    ),
)
extra(gfem.HeatSource, "power", lambda _w: gfem.HeatSource.uniform("oxide", power=2.0))
extra(
    gfem.HeatSource,
    "density",
    lambda _w: gfem.HeatSource.uniform("oxide", power_density=jnp.asarray(5.0)),
)
extra(
    gfem.HeatSource,
    "per_length",
    lambda _w: gfem.HeatSource.uniform("oxide", power_per_length=3.0),
)
extra(_FieldTrace, "point", lambda _w: gfem.Trace.point((0.0, 0.0, 1.0)))
extra(_FieldTrace, "mean", lambda _w: gfem.Trace.mean(("oxide",)))
extra(
    gfem.DriftDiffusion,
    "bias",
    lambda _w: gfem.DriftDiffusion(
        gfem.Doping.uniform("oxide", dopant="donor", density=1e23),
        {"top": [0.0, 0.5]},
        frequencies=(1e6,),
    ),
)

# meshes: a file, no file (a refined mesh), moved nodes, a cross-section, 2D
extra(gfem.Mesh, "file", lambda w: w.mesh)
extra(gfem.Mesh, "memory", lambda w: w.memory)
extra(gfem.Mesh, "moved", lambda w: w.moved)
extra(gfem.Mesh, "file_2d", lambda w: w.mesh2)
extra(gfem.Mesh, "memory_2d", lambda w: w.memory2)
extra(gfem.Mesh, "section", lambda w: w.section)

# models
_SURFACES = (gfem.PEC("top"), gfem.Absorbing("side"))
extra(gfem.Model, "default", lambda w: w.model())
extra(
    gfem.Model,
    "boundaries_ports",
    lambda w: w.model(
        boundaries=_SURFACES,
        ports=[gfem.LumpedPort("p", "bottom", direction="+z", resistance=50.0)],
    ),
)
extra(
    gfem.Model,
    "pml",
    lambda w: w.with_pml(w.model(), gfem.PML(("oxide",))),
    new=True,
)
# the tetrahedron lies on x >= 0, so the plane x = 0 cuts its face
extra(
    gfem.Model,
    "symmetry_plane",
    lambda w: w.model(symmetry_planes=gfem.SymmetryPlane("x", "PMC")),
)
extra(
    gfem.Model,
    "symmetry_plane_both",
    lambda w: w.model(symmetry_planes=gfem.SymmetryPlane("z", "both")),
)
extra(gfem.Model, "background", lambda w: w.model(background=gfem.Material(eps_r=1.5)))
extra(
    gfem.Model,
    "pml_background",
    lambda w: w.with_pml(
        w.model(background=gfem.Material(eps_r=1.5)),
        gfem.PML(("oxide",), target_reflection=1e-4),
    ),
    new=True,
)
extra(gfem.Model, "excluded_em", lambda w: w.model(excluded=["oxide"]))
extra(
    gfem.Model, "excluded_thermal", lambda w: w.model(excluded={"thermal": ["oxide"]})
)
extra(
    gfem.Model,
    "excluded_mechanical",
    lambda w: w.model(excluded={"mechanical": ["oxide"]}),
)
extra(
    gfem.Model,
    "excluded_semiconductor",
    lambda w: w.model(excluded={"semiconductor": ["oxide"]}),
)
extra(
    gfem.Model,
    "excluded_all",
    lambda w: w.model(
        excluded={
            "thermal": ["oxide"],
            "dc_conduction": ["oxide"],
            "mechanical": ["oxide"],
            "semiconductor": ["oxide"],
        }
    ),
)
extra(gfem.Model, "memory_mesh", lambda w: w.model(w.memory))
extra(gfem.Model, "moved_mesh", lambda w: w.model(w.moved))
extra(gfem.Model, "section", lambda w: w.model(w.section))
extra(
    gfem.Model,
    "field_material",
    lambda w: gfem.Model(
        w.mesh,
        materials={
            "oxide": gfem.MaterialField(region="oxide", eps_r=jnp.asarray([2.0]))
        },
    ),
)

# jobs: also pinned by their solve key
_JOBS = {
    "driven": lambda w: gfem.Job(
        w.model(
            boundaries=[gfem.PEC("top")],
            ports=[gfem.LumpedPort("p", "bottom", direction="+z", resistance=50.0)],
        ),
        gfem.Driven(1e9, excite="p"),
        gfem.SolverOptions(order=1),
    ),
    "eigenmode": lambda w: gfem.Job(
        w.model(boundaries=[gfem.PEC("top")]),
        gfem.Eigenmode(1e9, n_modes=2),
        gfem.SolverOptions(order=1, eigen_tolerance=1e-8),
    ),
    "electrostatic": lambda w: gfem.Job(
        w.model(),
        gfem.Electrostatic({"top": "top"}, ground="bottom"),
        gfem.SolverOptions(),
    ),
    "thermal": lambda w: gfem.Job(
        w.model(boundaries=[gfem.FixedTemperature("bottom", temperature=300.0)]),
        gfem.SteadyThermal(gfem.HeatSource.uniform("oxide", power=2.0)),
        gfem.SolverOptions(time_scheme="theta", theta=0.5),
    ),
    "transient": lambda w: gfem.Job(
        w.model(boundaries=[gfem.FixedTemperature("bottom", temperature=300.0)]),
        gfem.TransientThermal(duration=1.0, steps=4),
        gfem.SolverOptions(),
    ),
}
for _name, _make in _JOBS.items():
    extra(gfem.Job, _name, _make)

# fields: a coefficient vector on the mesh, with the optional pieces set
_PART = {
    "source": gfem.PlaneWave("pw", theta=0.5, polarization="TE"),
    "background": gfem.Background(gfem.Material(eps_r=1.0)),
}
_FIELD_SET = {
    "reference_frequency": {"_reference_frequency": 2e9},
    "wave_vector": {"_wave_vector": jnp.asarray([1.0, 2.0, 0.0])},
    "lattice": {"_lattice": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))},
    "incident": {"_incident": IncidentPart(**_PART)},
    "point_sources": {"_point_sources": (("ed", (0.0, 0.0, 0.5)),)},
    "scattered": {"_scattered": True},
}
spec(
    gfem.Field,
    lambda w: {
        "coefficients": jnp.asarray([1.0 + 0.5j, 2.0, 3.0, 4.0]),
        "mesh": w.mesh,
        "quantity": "E",
        "unit": "V/m",
        "space": "hcurl",
        "order": 1,
        "support": ("oxide",),
    },
    {
        "omega": {"omega": 6.0},
        "excluded": {"_excluded": ((1, 2),)},
        **_FIELD_SET,
        "all": {k: v for d in _FIELD_SET.values() for k, v in d.items()},
    },
)
_REDUCED_SET = {
    "reference_frequency": {"_reference_frequency": 2e9},
    "wave_vector": {"_wave_vector": (1.0, 2.0, 0.0)},
    "lattice": {"_lattice": ((1.0, 0.0, 0.0),)},
    "point_sources": {"_point_sources": ((("ed", (0.0, 0.0, 0.5)),), ())},
}
spec(
    ReducedFields,
    lambda w: {
        "basis": _arr(2, 3),
        "coordinates": _arr(2, 3),
        "omega": np.array([1.0, 2.0]),
        "mesh": w.mesh,
        "quantity": "E",
        "unit": "V/m",
        "space": "hcurl",
        "order": 1,
        "support": ("oxide",),
    },
    {
        "excluded": {"_excluded": ((1, 2),)},
        **_REDUCED_SET,
        "all": {k: v for d in _REDUCED_SET.values() for k, v in d.items()},
    },
)


# --- results and sections -------------------------------------------------------------
# Built field by field (`_new`): their constructors take what a solve returns.


def _field(w: Workspace) -> gfem.Field:
    return gfem.Field(
        coefficients=jnp.asarray([1.0 + 0.5j, 2.0, 3.0, 4.0]),
        mesh=w.mesh,
        quantity="E",
        unit="V/m",
        space="hcurl",
        order=1,
        support=("oxide",),
    )


def _split_parts(w: Workspace) -> dict[str, Any]:
    """Two parts of one field on one mesh, the walls of the two sectors of x = 0."""
    plane = lambda wall: gfem.SymmetryPlane("x", wall)  # noqa: E731
    return {
        "parts": tuple(
            dataclasses.replace(_field(w), _symmetry_planes=((plane(wall), 1),))
            for wall in ("PMC", "PEC")
        )
    }


spec(gfem.SplitField, _split_parts)


_PORT = gfem.WavePort("w", "top")
_RES = {"omega": _arr(2) + 0.5j, "error": np.array([1e-12, 2e-12])}
spec(
    _registered("SweepInfo"),
    {
        "kind": "adaptive",
        "solved": (True, False),
        "sampled_frequencies": (1e9, 2e9),
        "sample_errors": (1e-3, float("inf")),
        "converged": True,
    },
    {
        "tolerance": {"tolerance": 1e-3},
        "basis": {
            "basis_size": 2,
            "iterations": ((1, 2), (3,)),
            "preconditioner_reused": (True, False),
        },
    },
)
extra(
    _registered("SweepInfo"),
    "uniform",
    lambda _w: _registered("SweepInfo").uniform((1e9, 2e9)),
)
spec(
    gfem.NetworkParameters,
    {
        "values": _jarr(1, 2, 2, dtype=complex),
        "z_ref": _arr(2),
        "frequency": _arr(1),
        "ports": ("p", "q"),
        "excited": ("p",),
    },
)
spec(
    gfem.DiffractionOrderResult,
    {
        "port": "f",
        "frequency": _arr(1),
        "order": (0, 0),
        "polarization": "TE",
        "surface": "top",
        "index": 0,
        "wave_vector": _arr(1, 3),
        "gamma": _arr(1, dtype=complex),
        "propagating": np.array([True]),
        "theta": _arr(1),
        "phi": _arr(1),
    },
    new=True,
)
spec(
    _registered("CellResponse"),
    {
        "parameter": _arr(2),
        "frequency": _arr(1),
        "values": _jarr(2, 1, 1, 1, dtype=complex),
        "derivative": _jarr(2, 1, 1, 1, dtype=complex),
        "z_ref": _arr(1),
        "ports": ("p",),
        "excited": ("p",),
        "diffraction_orders": {},
        "lattice": {"f": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))},
        "direction": {"f": 1},
    },
    {"set": {"wave_vector": (0.5, 0.0, 0.0), "offsets": {"f": 0.25}}},
    new=True,
)
_SWEEP = _registered("SweepInfo").uniform((1e9,))
_NETWORK = gfem.NetworkParameters(
    values=_jarr(1, 1, 1, dtype=complex),
    z_ref=_arr(1),
    frequency=np.array([1e9]),
    ports=("p",),
    excited=("p",),
)
spec(
    gfem.DrivenResult,
    {"s": _NETWORK},
    {
        "sweep": {"sweep": _SWEEP},
        "e_fields": lambda w: {"e_fields": (_field(w),), "kept": ((1e9, "p"),)},
        "h_fields": lambda w: {"h_fields": (_field(w),)},
        "polarization": {"polarization": "Hz"},
        "sources": {"sources": {"pw": _jarr(1, 2)}},
        "port_waves": {"port_waves": _jarr(1, 2, dtype=complex)},
        "emitted_power": {"emitted_power": {"ed": _jarr(1)}},
        "offsets": {"offsets": (0.25,)},
    },
    new=True,
)
spec(
    gfem.EigenmodeResult,
    _RES,
    {
        "pml": {"pml": gfem.PML(("oxide",))},
        "v_g": {"v_g": _jarr(2)},
        "cluster": {"cluster": np.array([0, 0])},
        "q_port": {"q_port": {"w": _jarr(2)}},
        "participation": {"participation": {"oxide": _jarr(2)}},
        "periodic": {"periodic_surfaces": (("a", "b"),)},
    },
    new=True,
)
spec(
    gfem.InterfaceParticipation,
    {"participation": {"top": _jarr(2)}},
    {"inverse_q": {"inverse_q": {"top": _jarr(2)}}},
)
spec(
    _registered("MechanicalEigenmodeResult"),
    {
        "omega": _jarr(2),
        "error": _jarr(2),
        "group_velocity": _jarr(2),
        "wavenumber": 0.0,
    },
    {"cluster": {"cluster": np.array([0, 0])}},
    new=True,
)
spec(
    gfem.PiezoelectricResult,
    {
        "admittance_per_length": _jarr(1, 1, 1, dtype=complex),
        "clamped_capacitance_per_length": _jarr(1, 1),
        "terminals": ("top",),
        "frequencies": (1e9,),
    },
    {"kept": {"kept": ((1e9, "top"),)}},
    new=True,
)
spec(
    gfem.ElectrostaticResult,
    {"capacitance": _jarr(2, 2), "terminals": ("top", "mid")},
    {
        "energy": {"energy": {"top": _jarr(1)}},
        "thickness": {"_thickness": 0.5, "_fixed": ("bottom",)},
    },
    new=True,
)
spec(
    gfem.DCConductionResult,
    {"conductance": _jarr(2, 2), "terminals": ("top", "mid")},
    {
        "dissipation": {"dissipation": _jarr(2)},
        "set": {
            "_thickness": 0.5,
            "_grounded": True,
            "_regions": ("oxide",),
            "_fixed": ("b",),
        },
    },
    new=True,
)
spec(
    gfem.SteadyThermalResult,
    lambda w: {
        "temperature": _field(w),
        "rise": _field(w),
        "heat": _field(w),
        "power": _jarr(1),
    },
    {"thickness": {"_thickness": 0.5}, "face_heat": {"_face_heat": _jarr(2)}},
    new=True,
)
spec(
    gfem.ElectroThermalResult,
    lambda w: {
        "temperature": _field(w),
        "rise": _field(w),
        "heat": _field(w),
        "power": _jarr(1),
        "potential": _field(w),
        "terminals": ("a",),
        "voltage": _jarr(1),
        "current": _jarr(1),
    },
    {"thickness": {"_thickness": 0.5}, "face_heat": {"_face_heat": _jarr(2)}},
    new=True,
)
spec(
    gfem.TransientThermalResult,
    {
        "time": _jarr(3),
        "traces": {"t": _jarr(3)},
        "_rises": _jarr(3, 2),
        "_source_free": None,
        "power": _jarr(3),
    },
    {"set": {"kept_times": (0.5,), "switch_times": (0.25,), "_thickness": 0.5}},
    new=True,
)
spec(
    gfem.DriftDiffusionResult,
    {
        "contacts": ("a", "b"),
        "bias": _jarr(2, 2),
        "current": _jarr(2, 2),
        "charge": _jarr(2, 2),
        "doping": None,
        "_potential": None,
        "_carrier": None,
        "_carrier_l2": None,
        "_psi": None,
        "_electrons": None,
        "_holes": None,
        "_phi_n": None,
        "_phi_p": None,
        "_jx": None,
        "_jy": None,
        "_thickness": 0.5,
    },
    {
        "small_signal": {
            "capacitance": _jarr(1, 2, 2),
            "conductance": _jarr(1, 2, 2),
            "admittance": _jarr(1, 2, 2, dtype=complex),
            "_frequencies": (1e6,),
        }
    },
    new=True,
)
spec(
    gfem.KerrDrivenResult,
    {
        "frequency": 2e14,
        "excite": "p",
        "ports": ("p",),
        "incident_power": _jarr(2),
        "port_waves": _jarr(2, 1, dtype=complex),
    },
    {
        "curve": {
            "curve_power": _arr(2),
            "curve_branch": np.array([0, 1]),
            "turning_points": _arr(1),
            "_curve_waves": _arr(2, dtype=complex),
            "polarization": "Ez",
        }
    },
    new=True,
)
_SECTION = {
    "port": _PORT,
    "scale": 1e-6,
    "origin": _arr(3),
    "frame": _arr(3, 3),
    "points": _arr(3, 2),
    "triangles": _arr(1, 3, dtype=int),
    "eps_tt": _arr(1, 2, 2),
    "eps_nn": _arr(1),
    "nu_tt": _arr(1, 2, 2),
    "nu_nn": _arr(1),
    "sigma_tt": _arr(1, 2, 2),
    "sigma_nn": _arr(1),
    "pec_edges": _arr(1, 2, dtype=int),
    "absorbing_edges": _arr(1, 2, dtype=int),
    "absorbing_admittance": _arr(1, 2),
}
spec(
    PortSection,
    _SECTION,
    {
        "bend": {
            "bend": SectionBend(radius=5e-6, outward=np.array([1.0, 0.0]), offset=0.5)
        }
    },
    new=True,
)
_LINE = {
    "port": _PORT,
    "scale": 1e-6,
    "origin": _arr(3),
    "frame": _arr(3, 3),
    "points": _arr(3, 2),
    "segments": _arr(2, 2, dtype=int),
    "eps": _arr(2),
    "mu": _arr(2),
    "sigma": _arr(2),
    "faces": _arr(2, dtype=int),
    "ends": _arr(2, dtype=int),
    "end_kinds": ("pec", "pmc"),
    "end_segments": _arr(2, dtype=int),
}
spec(LineSection, _LINE, new=True)
spec(
    _registered("PortModeResult"),
    {
        "port": "w",
        "mode": 1,
        "frequency": 1e9,
        "gamma": 1.0 + 2.0j,
        "Z_PV": 50.0,
        "residual": 1e-12,
        "solved": True,
    },
    {
        "e_field": lambda w: {"e_field": _field(w)},
        "h_field": lambda w: {"h_field": _field(w)},
        "pml": {"pml": gfem.PML(("oxide",))},
        "n_g": {"n_g": 3.5},
        "beta_2": {"beta_2": 1e-26},
        "beta_3": {"beta_3": 1e-40},
        "bend": {"bend": gfem.Bend(5e-6, outward=(1.0, 0.0, 0.0), at=(0.0, 0.0, 0.0))},
        "allow_evanescent": {"allow_evanescent": True},
        "polarity": {"polarity": ((0.0, 1e-6, 0.0), "+y")},
    },
    new=True,
)
spec(
    _registered("PolarizationSource"),
    {
        "name": "ps",
        "frequency": 3e14,
        "process": "shg",
        "pump_frequencies": (1.5e14,),
        "regions": ("oxide",),
        "order": 1,
        "generated_order": 1,
        "elements": _arr(1, dtype=int),
        "mesh_elements": 4,
        "points": _arr(1, 3),
        "re": _arr(1, 3),
        "im": _arr(1, 3),
    },
    {"set": {"wave_vector": (0.5, 0.0, 0.0), "lattice": ((1.0, 0.0, 0.0),)}},
    new=True,
)
spec(
    _registered("TabulatedIncidentField"),
    {
        "name": "tab",
        "order": 2,
        "frequencies": (1e14, 2e14),
        "points": _arr(2, 3),
        "values": _arr(2, 2, 3, dtype=complex),
        "h_points": _arr(1, 3),
        "h_values": _arr(2, 1, 3, dtype=complex),
    },
    new=True,
)
spec(
    _Sampling,
    lambda w: {"mesh": w.mesh, "tetrahedra": _arr(1, dtype=int), "port": "w"},
)
spec(
    _ShiftTrace,
    lambda w: {
        "_weights": _jarr(2),
        "_sampling": _Sampling(w.mesh, _arr(1, dtype=int), "w"),
    },
    {"unit": {"unit": "rad"}},
)
_SAMPLER = {
    "name": "route",
    "arc_length": _arr(2),
    "points": _arr(2, 3),
    "left": _arr(2, 3),
    "up": _arr(2, 3),
    "trapezoid": _arr(2),
    "corners": _arr(1, 3, 2),
}
spec(_RouteSampler, _SAMPLER)
spec(
    _RouteTrace,
    {"_weights": _jarr(2), "_sampler": _RouteSampler(**_SAMPLER)},
    {"unit": {"unit": "rad/m"}},
)


def _mode_field(_w: Workspace, **kw: Any) -> Any:
    """A mode field holding a section and small bases.

    The real mode space builds an NGSolve mesh of the section, which a
    section of literals cannot be (it crashes), and the codec reads only the
    space's section, order and polarization; so the space is a stand-in.
    """
    line = "polarization" in kw
    section = _new(LineSection, **_LINE) if line else _new(PortSection, **_SECTION)
    space = types.SimpleNamespace(section=section, order=2)
    if line:
        space.polarization = kw["polarization"]
    field = object.__new__(_registered("PortModeField"))
    field._bend = kw.get("bend")
    field._parts = (space, _arr(3, 2), _arr(2, 2))
    field._vector = None
    return field


extra(_registered("PortModeField"), "planar", _mode_field, new=True)
extra(
    _registered("PortModeField"),
    "bend",
    lambda w: _mode_field(
        w, bend=gfem.Bend(5e-6, outward=(1.0, 0.0, 0.0), at=(0.0, 0.0, 0.0))
    ),
    new=True,
)
extra(
    _registered("PortModeField"),
    "line",
    lambda w: _mode_field(w, polarization="Hz"),
    new=True,
)
extra(
    _registered("PortModeField"),
    "line_bend",
    lambda w: _mode_field(
        w,
        polarization="Ez",
        bend=gfem.Bend(5e-6, outward=(1.0, 0.0, 0.0), at=(0.0, 0.0, 0.0)),
    ),
    new=True,
)


# --- encoding a case ------------------------------------------------------------------


def _digest(array: Any) -> dict[str, Any]:
    """An array's dtype, shape and the sha256 of its C-order bytes."""
    a = np.asarray(array)
    # an array of literals is exact: the bytes are the same on every platform
    return {
        "dtype": a.dtype.str,
        "shape": list(a.shape),
        "sha256": hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),
    }


def _digests(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    return {path: _digest(arrays[path]) for path in arrays}


def encode(value: Any, base: Path) -> dict[str, Any]:
    """What the codec makes of ``value``, in the shape the goldens record."""
    file_encoder = _codec.Encoder(_codec.Context(base))
    file = json.dumps(file_encoder.encode(value), allow_nan=False)
    key_encoder = _codec.Encoder(_codec.Context(Path("/"), key=True))
    key = json.dumps(
        _solve_cache._canonical(key_encoder.encode(value)),
        separators=(",", ":"),
        allow_nan=False,
    )
    # the solve key's hash of a value: its text, then its arrays by sorted path
    h = hashlib.sha256(key.encode("ascii"))
    for path in sorted(key_encoder.arrays):
        _hash_array(h, path, key_encoder.arrays[path])
    return {
        "file": file,
        "key": key,
        "arrays": {
            "file": _digests(file_encoder.arrays),
            "key": _digests(key_encoder.arrays),
        },
        "value_key": h.hexdigest(),
    }


@dataclasses.dataclass(frozen=True)
class Case:
    """One golden: its id, class, the way it is built and its builder."""

    id: str
    cls: type
    construction: str
    make: Callable[[Workspace], Any]


def _tag(cls: type) -> str:
    return _codec._BY_TYPE[cls].tag


def cases() -> list[Case]:
    """Every case: each spec's default and variants, then the extras."""
    out = []
    for s in SPECS:
        how = "new" if s.new else "constructor"
        tag = _tag(s.cls)
        out.append(Case(tag, s.cls, how, lambda w, s=s: _built(s, "", w)))
        out.extend(
            Case(f"{tag}+{name}", s.cls, how, lambda w, s=s, n=name: _built(s, n, w))
            for name in s.variants
        )
    for cls, name, make, new in EXTRAS:
        how = "new" if new else "constructor"
        out.append(Case(f"{_tag(cls)}+{name}", cls, how, make))
    return out


CASES = cases()


def _pins(jobs: dict[str, Any], w: Workspace) -> dict[str, str]:
    """The solve key of each real job, with a fixed environment record."""
    out = {}
    for name, make in jobs.items():
        job = make(w)
        out[name] = _solve_cache.solve_key(job.model, job.problem, job.options)[0]
    return out


def _refusals(w: Workspace) -> dict[str, dict[str, str]]:
    """The message each value that has no file form is refused with, per mode."""
    import math

    bad = {
        "IncidentField": gfem.IncidentField("fn", math.sqrt),
        "Doping.function": gfem.Doping.function("oxide", lambda x: x, dopant="donor"),
    }
    out: dict[str, dict[str, str]] = {}
    for name, value in bad.items():
        out[name] = {}
        for mode, context in (
            ("file", _codec.Context(w.base)),
            ("key", _codec.Context(Path("/"), key=True)),
        ):
            with pytest.raises((ValueError, TypeError)) as err:
                _codec.Encoder(context).encode(value)
            out[name][mode] = f"{type(err.value).__name__}: {err.value}"
    return out


def compute(w: Workspace) -> dict[str, Any]:
    """The whole golden record, built from the code as it stands."""
    out: dict[str, Any] = {"cases": {}}
    for c in CASES:
        value = c.make(w)
        record = encode(value, w.base)
        out["cases"][c.id] = {"tag": _tag(type(value)), **record}
    out["solve_keys"] = _pins(_JOBS, w)
    out["refusals"] = _refusals(w)
    return out


@pytest.fixture(scope="module")
def actual(tmp_path_factory):
    base = tmp_path_factory.mktemp("codec_goldens").resolve()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_solve_cache, "_env", lambda _options: dict(ENV))
        record = compute(Workspace(base))
    if REGEN:
        DATA.parent.mkdir(exist_ok=True)
        DATA.write_text(
            json.dumps(record, indent=1, ensure_ascii=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return record


@pytest.fixture(scope="module")
def golden():
    return json.loads(DATA.read_text(encoding="utf-8")) if DATA.exists() else None


def _first_difference(want: str, got: str) -> str:
    n = next(
        (i for i, (a, b) in enumerate(zip(want, got, strict=False)) if a != b),
        min(len(want), len(got)),
    )
    return (
        f"first difference at character {n}:\n"
        f"  golden: ...{want[max(0, n - 40) : n + 80]!r}\n"
        f"  actual: ...{got[max(0, n - 40) : n + 80]!r}"
    )


def _same(label: str, want: Any, got: Any) -> None:
    if want == got:
        return
    if isinstance(want, str) and isinstance(got, str):
        pytest.fail(f"{label} changed; {_first_difference(want, got)}")
    pytest.fail(f"{label} changed;\n  golden: {want}\n  actual: {got}")


def test_the_case_ids_are_unique():
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_a_value_encodes_as_pinned(case, actual, golden):
    assert golden is not None, "no goldens: run with GFEM_REGEN_CODEC_GOLDENS=1"
    assert case.id in golden["cases"], f"{case.id} has no golden"
    want, got = golden["cases"][case.id], actual["cases"][case.id]
    for part in ("tag", "file", "key", "arrays", "value_key"):
        _same(f"{case.id}: {part}", want[part], got[part])
    assert list(want) == list(got)


def test_no_golden_is_left_without_a_case(golden):
    stale = set(golden["cases"]) - {c.id for c in CASES}
    assert not stale, f"goldens of cases that no longer exist: {sorted(stale)}"


@pytest.mark.parametrize("name", list(_JOBS))
def test_a_job_has_the_pinned_solve_key(name, actual, golden):
    _same(
        f"solve key of {name}", golden["solve_keys"][name], actual["solve_keys"][name]
    )
    assert len(golden["solve_keys"]) == len(_JOBS)


@pytest.mark.parametrize("name", ["IncidentField", "Doping.function"])
def test_a_value_without_a_file_form_is_refused_as_pinned(name, actual, golden):
    for mode in ("file", "key"):
        _same(
            f"refusal of {name} in {mode} mode",
            golden["refusals"][name][mode],
            actual["refusals"][name][mode],
        )


#: Registered classes that have no encoding: the refusal is pinned above.
UNENCODABLE = {"IncidentField"}


def test_every_registered_gfem_class_has_a_case():
    registered = {
        tag
        for tag, codec in _codec._BY_TAG.items()
        if codec.cls.__module__.split(".")[0] == "gfem"
    }
    covered = {_tag(c.cls) for c in CASES} | UNENCODABLE
    assert registered - covered == set(), "classes without a golden case"
    assert covered - registered == set()
    assert len(registered) == 101


# Per class, the arguments left out of its encoding at their default.
_SEMICONDUCTOR = tuple(_SEMI)
_MATERIAL_OMITTED = (
    "nonlinear_index",
    "two_photon_absorption",
    "electro_optic_tensor",
    "stiffness",
    "piezoelectric_tensor",
    "mechanical_quality_factor",
    "photoelastic_tensor",
    "second_order_nonlinear_tensor",
    *_SEMICONDUCTOR,
    "mobility",
)
OMITTED = {
    "Excluded": ("mechanical", "semiconductor"),
    "Material": (*_MATERIAL_OMITTED, "raman_spectrum", "nonlinear_anisotropy"),
    "MaterialField": _MATERIAL_OMITTED,
    "PermittivityLaw": ("frequency_range",),
    "PermeabilityLaw": ("frequency_range",),
    "WavePort": ("polarity", "allow_evanescent"),
    "Field": (
        "_reference_frequency",
        "_incident",
        "_wave_vector",
        "_lattice",
        "_point_sources",
        "_scattered",
    ),
    "ReducedFields": (
        "_reference_frequency",
        "_wave_vector",
        "_lattice",
        "_point_sources",
    ),
    "EigenmodeResult": ("pml", "v_g"),
    "Blend": ("others", "pixels"),
    "SolverOptions": ("time_scheme", "theta", "gauge"),
    "Driven": ("polarization", "sources", "source_fields"),
    "PortMode": ("polarization", "bend"),
    "PortModeResult": (
        "h_field",
        "pml",
        "n_g",
        "beta_2",
        "beta_3",
        "bend",
        "allow_evanescent",
        "polarity",
    ),
    "DrivenResult": (
        "h_fields",
        "polarization",
        "sources",
        "port_waves",
        "emitted_power",
    ),
    "Background": ("interfaces", "ground"),
    "IncidentPart": ("layers", "is_incident"),
    "ElectrostaticResult": ("_thickness",),
    "PortSection": ("bend",),
    "Model": ("pml", "background", "symmetry_planes"),
    "MechanicalEigenmode": ("pml", "target_quality_factor"),
    "PortModeField": ("polarization", "bend"),
}
#: The case that holds every optional argument at its default.
DEFAULTS = {"Model": "Model+default", "PortModeField": "PortModeField+planar"}


@pytest.mark.parametrize("tag", list(OMITTED))
def test_each_omitted_argument_is_absent_by_default_and_present_when_set(tag, actual):
    got = actual["cases"]
    for mode in ("file", "key"):
        top = {
            id_: set(json.loads(c[mode])) for id_, c in got.items() if c["tag"] == tag
        }
        default = top[DEFAULTS.get(tag, tag)]
        for name in OMITTED[tag]:
            assert name not in default, f"{tag}.{name} is written by default ({mode})"
            assert any(name in keys for keys in top.values()), (
                f"no {tag} case sets {name} ({mode})"
            )
