# Capabilities

What gfem solves, which results it differentiates, and what it refuses.

## What you can solve

"Matrix" in a Gradient cell points to the
{ref}`generated matrix <what-you-can-differentiate>`; "Yes" and "Partial" are
claims of the linked page. In the feature tables, "3D only" is "No" where the
feature also runs in 2D.

### Problems

| Problem | Result | 2D | 3D | Gradient | Page |
|---|---|---|---|---|---|
| {py:obj}`gfem.Driven` | S-parameters and fields over a uniform or adaptive sweep | Uniform or adaptive sweep, one polarization | Yes | Matrix | {doc}`recipes/frequency-sweep` |
| {py:obj}`gfem.Eigenmode` | Resonant frequencies and Q nearest a target | One polarization; no line wave ports | Yes | Matrix | {doc}`recipes/eigenmode-gradient` |
| {py:obj}`gfem.KerrDriven` | Self-consistent port waves and fields at each incident power: up and down ramps, turning points | $E_z$ on a 2D model, the vector $E$ on a 3D one (ungauged, no MPI), one port | No | Partial: not the middle branch or turning points | {doc}`recipes/kerr-ring-bistability` |
| {py:obj}`gfem.Electrostatic` | Maxwell capacitance matrix | Yes, F/m | Yes | Matrix | {doc}`recipes/capacitance-gradient` |
| {py:obj}`gfem.DriftDiffusion` | Carriers, potential and terminal currents at DC bias; capacitance, conductance and admittance per length | Cross-section | n/a | Matrix | {doc}`recipes/depletion-phase-shifter` |
| {py:obj}`gfem.PortMode` | $n_\mathrm{eff}$, $Z_{PV}$, group index, dispersion | Cross-section | n/a | Matrix; group index raises | {doc}`recipes/waveguide-dispersion` |
| {py:func}`gfem.band_diagram` | Bands and {term}`band group velocity` | No | Yes | Band frequencies only | {doc}`recipes/periodic-cell` |
| {py:obj}`gfem.SteadyThermal` | Temperature under heat sources | Cross-section | Yes | Matrix | {doc}`recipes/heater-temperature` |
| {py:obj}`gfem.TransientThermal` | Temperature traces over time | Cross-section | Yes | Matrix | {doc}`recipes/thermal-step-response` |
| {py:obj}`gfem.DCConduction` | Conductance and Joule heat | Cross-section | Yes | Matrix | {doc}`recipes/heater-temperature` |
| {py:obj}`gfem.ElectroThermal` | Potential, temperature, terminal voltages and currents with conductivities that follow the temperature | Cross-section | Yes | Matrix; node gradients raise | {doc}`recipes/temperature-dependent-properties` |
| {py:obj}`gfem.Piezoelectric` | Admittance per length, clamped capacitance | Yes | No | Matrix | {doc}`recipes/piezoelectric-admittance` |
| {py:class}`gfem.MechanicalEigenmode` | Complex frequency, Q, group velocity at an {term}`axial wavenumber` (2D) | Yes | Yes | `omega` and fields | {doc}`recipes/mechanical-modes` |

### Integrated photonics

| Feature | Calls | 3D only | Gradient | Page |
|---|---|---|---|---|
| Bent port modes | {py:obj}`gfem.PortMode` with {py:obj}`gfem.Bend` (3D sections and 2D line ports), {py:obj}`gfem.junction_coupling` | No | $R$, materials and shape of $\gamma$, `bend_loss`, `junction_coupling`; $n_g$, $\beta_k$, $D$ raise | {doc}`recipes/waveguide-bends` |
| Several modes on one wave-port surface | {py:obj}`gfem.WavePort` | Yes | Matrix, at port faces too | {doc}`recipes/shared-port-surface` |
| Circuits | {py:obj}`gfem.SaxComponent`, `to_sdict`, `to_skrf` | No | Yes, not forward mode | {doc}`recipes/sax-circuit` |
| Mode cascades | {py:obj}`gfem.cascade`, {py:obj}`gfem.WavePort.kept_modes`, `gfem.diffraction.floquet_ports`, `FloquetPort.allow_evanescent` | No | Lengths and blocks | {doc}`recipes/mode-cascade` |

### Nonlinear and quantum optics

| Feature | Calls | 3D only | Gradient | Page |
|---|---|---|---|---|
| Kerr nonlinearity | {py:obj}`gfem.kerr_nonlinearity`, {py:obj}`gfem.kerr_coupling` | No | Partial: materials, port nodes (planar and line) | {doc}`recipes/waveguide-nonlinearity` |
| Crystal Kerr effect | `nonlinear_anisotropy` of a {py:obj}`gfem.Material` | No | Partial: materials, port nodes (planar and line) | {doc}`recipes/crystal-kerr` |
| Raman gain | {py:obj}`gfem.raman_gain`, {py:obj}`gfem.RamanSpectrum` | No | Partial: materials, port nodes (planar and line) | {doc}`recipes/raman-gain` |
| Free carriers | {py:obj}`gfem.free_carriers` | No | Partial: materials, port nodes (planar and line) | {doc}`recipes/free-carriers` |
| Second-harmonic and three-wave coupling | {py:obj}`gfem.second_harmonic`, {py:obj}`gfem.three_wave_coupling` | No | Partial: materials, not nodes | {doc}`recipes/second-harmonic-generation` |
| Second harmonic of a patterned film | {py:obj}`gfem.second_order_polarization`, {py:obj}`gfem.Pump`, {py:obj}`gfem.PolarizationSource` | No | Partial: materials, not nodes | {doc}`recipes/metasurface-second-harmonic` |
| Photon pairs | {py:obj}`gfem.spdc`, {py:obj}`gfem.sfwm` | No | Partial: materials, not nodes | {doc}`recipes/photon-pair-sources` |

### Electro-optics

| Feature | Calls | 3D only | Gradient | Page |
|---|---|---|---|---|
| Electro-optic shift, $V_\pi L$ | {py:obj}`gfem.electro_optic_shift` | No | Partial: lossy section and coupling region complex; node gradients of a lossy section raise | {doc}`recipes/electro-optic-phase` |
| Plasma dispersion shift of a PN junction, exact re-solve | {py:obj}`gfem.plasma_dispersion_shift`, {py:obj}`gfem.Model.with_carriers` | No | Partial: carriers held in space; lossy section complex, its node gradients raise | {doc}`recipes/depletion-phase-shifter` |

### Heat and thermo-optics

| Feature | Calls | 3D only | Gradient | Page |
|---|---|---|---|---|
| Thermal boundaries | {py:obj}`gfem.FixedTemperature`, {py:obj}`gfem.Convection`, {py:obj}`gfem.HeatFlux` | No | Matrix | {doc}`recipes/heater-temperature` |
| Heat sources and heat flow | {py:obj}`gfem.joule_heating`, {py:meth}`gfem.HeatSource.uniform`, {py:obj}`gfem.heat_flow` | No | Matrix | {doc}`recipes/heater-temperature` |
| Electromagnetic heating | {py:obj}`gfem.electromagnetic_heating` | Yes | Matrix | {doc}`recipes/electromagnetic-heating` |
| Thermo-optic phase | {py:obj}`gfem.thermo_optic_shift`, {py:obj}`gfem.route_phase` | No | Matrix; a lossy section is complex and its node gradients raise | {doc}`recipes/thermo-optic-phase` |
| Radiation boundary | {py:obj}`gfem.Radiation` on exterior surfaces, steady and electro-thermal solves | No | Emissivity, ambient; node coordinates raise | {doc}`recipes/temperature-dependent-properties` |
| Thermal contact resistance | {py:obj}`gfem.ThermalContact` on interior surfaces, steady solves, `l2` temperature | No | Resistance; node coordinates raise | {doc}`recipes/temperature-dependent-properties` |
| Temperature laws | {py:obj}`gfem.TemperatureLaw` on `thermal_conductivity` or `conductivity` | No | Law parameters; node coordinates raise | {doc}`recipes/temperature-dependent-properties` |
| Rise time, time constant | {py:obj}`gfem.rise_time`, {py:obj}`gfem.time_constant` | No | No | {doc}`recipes/thermal-step-response` |

### Mechanics and acoustics

| Feature | Calls | 3D only | Gradient | Page |
|---|---|---|---|---|
| Acousto-optic shift | {py:obj}`gfem.acousto_optic_shift` | No | Partial: acoustic fields held in space; lossy section complex, its node gradients raise | {doc}`recipes/acousto-optic-shift` |
| Optomechanical $g_0$ | {py:obj}`gfem.optomechanical_coupling`, {py:obj}`gfem.optomechanical_overlap` | No | Partial: optical mode held; lossy section complex (dissipative Im), its node gradients raise | {doc}`recipes/optomechanical-coupling` |
| Brillouin gain | {py:obj}`gfem.brillouin_gain` | No | Partial: optical mode held; lossy section raises | {doc}`recipes/brillouin-gain` |

### Free-space scattering

| Feature | Calls | 3D only | Gradient | Page |
|---|---|---|---|---|
| Incident fields | {py:obj}`gfem.PlaneWave`, {py:obj}`gfem.GaussianBeam`, {py:obj}`gfem.LaguerreGaussianBeam`, {py:obj}`gfem.BesselBeam`, {py:obj}`gfem.IncidentField`, {py:obj}`gfem.TabulatedIncidentField` | No; on a 2D model PlaneWave, GaussianBeam and IncidentField | Matrix | {doc}`recipes/incident-fields`, {doc}`recipes/custom-incident-fields` |
| Point dipoles | {py:obj}`gfem.ElectricDipole`, {py:obj}`gfem.MagneticDipole` | No; on a 2D model line dipoles | Matrix | {doc}`recipes/point-dipoles` |
| Line and surface currents | {py:obj}`gfem.LineCurrent`, {py:obj}`gfem.SurfaceCurrent` | Yes | Matrix | {doc}`recipes/line-and-surface-currents` |
| Cross sections | {py:obj}`gfem.cross_sections`, {py:obj}`gfem.purcell_factor` | No; on a 2D model widths in m | Yes | {doc}`recipes/cross-sections` |
| Far field | {py:obj}`gfem.far_field`, {py:obj}`gfem.beam_coupling` | Yes | Yes | {doc}`recipes/far-field` |
| Multipoles | {py:obj}`gfem.multipoles`, {py:obj}`gfem.current_moments` | Yes | Partial: multipoles | {doc}`recipes/multipoles` |
| Optical force | {py:obj}`gfem.optical_force` | No; on a 2D model driven port columns, per metre | Yes | {doc}`recipes/optical-force`, {doc}`recipes/vortex-beam-torque` |

### Periodic surfaces

| Feature | Calls | 3D only | Gradient | Page |
|---|---|---|---|---|
| Bloch wave vector, fixed-angle sweep | `wave_vector=`, `wave_vector_frequency` | Yes | Matrix | {doc}`recipes/periodic-cell` |
| Floquet ports | {py:obj}`gfem.FloquetPort` | Yes | Matrix (periodic rows) | {doc}`recipes/floquet-ports` |
| Diffraction efficiency, Jones and Mueller matrices | `gfem.diffraction` | Yes | Partial: not `angle_sweep`'s angles | {doc}`recipes/diffraction-efficiency` |
| Effective medium | `gfem.diffraction` | Yes | Yes | {doc}`recipes/effective-medium` |
| Emissivity | `gfem.diffraction` | Yes | Partial: not the angles | {doc}`recipes/emissivity` |
| Metasurface aperture fields | `gfem.diffraction` | Yes | Partial: not the angle | {doc}`recipes/metasurface-from-cells` |

### RF and microwave

| Feature | Calls | 3D only | Gradient | Page |
|---|---|---|---|---|
| Lumped and line ports | {py:obj}`gfem.LumpedPort` | No | Matrix; resistance raises | {doc}`recipes/s-parameter-gradient` |
| Rational model, SPICE and Verilog-A | `NetworkParameters.fit_rational` | n/a | No | {doc}`recipes/rational-model` |
| Time responses, impedance profile | `step_response`, `impulse_response` | n/a | Yes | {doc}`recipes/time-responses` |

### Resonators and qubits

| Feature | Calls | 3D only | Gradient | Page |
|---|---|---|---|---|
| Dressed modes, kinetic inductance | {py:obj}`gfem.quantum.dressed_modes`, `sheet_participation` | Yes | Yes | {doc}`recipes/quantum-metrics` |
| $1/Q$ budget, $T_1$ limits | {py:obj}`gfem.interface_participation`, {py:obj}`gfem.dissipated_power` | Yes | Partial: isolated modes | {doc}`recipes/loss-budget` |

### Meshes, materials and boundaries

| Feature | Calls | 3D only | Gradient | Page |
|---|---|---|---|---|
| Boundaries | {py:obj}`gfem.PEC`, {py:obj}`gfem.PMC`, {py:obj}`gfem.Absorbing`, {py:obj}`gfem.Conductor`, {py:obj}`gfem.Impedance`, {py:obj}`gfem.Periodic` | No | Matrix (impedance values) | {doc}`recipes/periodic-cell` |
| Materials, material and sheet fields | {py:obj}`gfem.Material`, {py:obj}`gfem.MaterialField`, {py:obj}`gfem.SheetField` | No | Matrix | {doc}`recipes/sheet-design` |
| Anisotropic materials, dispersive crystals | {py:obj}`gfem.Material` | No | Matrix (principal values, law parameters) | {doc}`recipes/anisotropic-materials` |
| Dispersive materials | {py:obj}`gfem.PermittivityLaw` | No | Matrix (law parameters) | {doc}`recipes/dispersive-materials` |
| Dispersive permeability: a scalar `mu_r` law in 3D driven, eigenmode and port mode solves, wave ports included | {py:obj}`gfem.PermeabilityLaw` | Yes | Driven outputs, port modes, eigenfrequency and Q by law parameters; driven and eigenmode outputs by nodes; mode fields by other inputs, not on periodic models | {doc}`recipes/dispersive-permeability` |
| Material library and fit | {py:mod}`gfem.materials`, {py:obj}`gfem.fit_permittivity` | n/a | n/a | {doc}`recipes/fit-measured-data` |
| Symmetry planes: full-device outputs, unfolded fields; wall `"both"` splits parity sectors for any `Driven` drive, with image ports and kept fields ({py:obj}`gfem.SplitField`); refused by other problems and by `gfem.multipoles` | {py:obj}`gfem.SymmetryPlane`, `Model(symmetry_planes=)` with {py:obj}`gfem.Driven`, {py:obj}`gfem.Eigenmode`, {py:obj}`gfem.PortMode` | No; a `z` plane needs 3D | Yes, not the plane position | {doc}`recipes/cross-sections` |
| Perfectly matched layer | {py:obj}`gfem.PML` | Yes; also 2D sections in mechanical modes | Yes, not layer parameters | {doc}`recipes/perfectly-matched-layer` |
| Curved meshes | {py:obj}`gfem.Mesh.from_gmsh` of second-order elements, {py:attr}`gfem.Mesh.curved` | Yes | Yes, every corner and mid-edge node | {doc}`recipes/prepare-a-mesh` |

### Design workflow

| Feature | Calls | 3D only | Gradient | Page |
|---|---|---|---|---|
| Layer patterns to GDS | {py:obj}`gfem.design.LayerPattern`, {py:obj}`gfem.design.write_gds` | n/a | No; call it on the final design | {doc}`recipes/fabricable-layout` |
| Tolerance report | {py:obj}`gfem.tolerance_report` | No | n/a | {doc}`recipes/tolerance-report` |
| CAD parameters | {py:obj}`gfem.shape.cad_morph`, {py:obj}`gfem.shape.CadMorph` | Yes | Yes (node coordinates of every problem); needs `gfem[gmsh]` | {doc}`recipes/cad-parameter-gradient` |

### Results and files

| Feature | Calls | 3D only | Gradient | Page |
|---|---|---|---|---|
| Measurements | {py:obj}`gfem.power_flow`, {py:obj}`gfem.dissipated_power`, {py:obj}`gfem.electric_energy`, {py:obj}`gfem.region_mean`, {py:obj}`gfem.element_mean` | No; on a 2D model power flow, loss, energy and area means work, in W/m and J/m | Matrix (energy, loss rows) | {doc}`recipes/measurements` |

## Solvers

| Option | Pick it for | Problems | Gradients | Page |
|---|---|---|---|---|
| `linear_solver="direct"` | A factorization that fits in memory; optimization loops | All | Yes | {doc}`recipes/s-parameter-gradient` |
| `linear_solver="pmg_gmres"` | Driven models several wavelengths across | Driven, order 1-4, CPU; periodic, Bloch and Floquet models included, and the tree-cotree gauge on the other models, on one process; across MPI ranks, the models a distributed solve takes, one periodic pair and a Bloch wave vector included | Yes | {doc}`recipes/large-driven-model` |
| `linear_solver="bddc_gmres"` | MPI ranks, periodic and Bloch models, electrostatics | Driven, electrostatic, thermal; no PML | Matrix | {doc}`recipes/distributed-solve` |
| `linear_solver="petsc"`, `eigen_solver="slepc"` | MUMPS, your own PETSc or SLEPc settings | Driven, eigenmode, thermal, mechanical eigenmode, piezoelectric (MUMPS only) | n/a | {doc}`recipes/petsc-slepc` |
| `device="cuda"` | One NVIDIA GPU, experimental | Driven, direct | n/a | {doc}`recipes/gpu-direct-solver` |
| Several MPI ranks | Uniform driven sweeps, electrostatic and eigenmode solves, one-axis periodic cells, and the measurements of their fields | Others raise {py:obj}`gfem.DistributedUnsupportedError` | Except mode fields and the electro-optic shift by nodes | {doc}`recipes/distributed-solve` |

`"auto"` picks the direct solver while its factorization fits in half the
memory, then `"pmg_gmres"`, then `"bddc_gmres"`. Thermal and DC conduction
problems solve on `"direct"` and accept `"bddc_gmres"` and `"petsc"`; the GPU
solver and several ranks raise there. Mechanical eigenmode and piezoelectric
problems accept `"direct"` and `"petsc"` (MUMPS factorizations only). Install the `mkl` extra for the fastest
factorization. How large a model each solver has finished is in
{doc}`project/scaling`.

(what-you-can-differentiate)=

## What you can differentiate

```{gfem-gradient-matrix}
```

- **FD-verified**: supported; the gradient is checked against finite
  differences.
- **Exact zero**: the result does not depend on this input; `jax.grad`
  returns zero, correctly.
- **Raises**: asking for this gradient raises
  {py:obj}`gfem.NonDifferentiableError` (or the error named) instead of
  returning a wrong value.

How each mark is checked: {doc}`verification`.

### Gradients that raise

Off the matrix, asking for these gradients raises the named error instead of
returning a wrong value:

```{gfem-raises}
```

## Limits

| Feature | Limit | Details |
|---|---|---|
| **Low frequency** | Below $k_0 h_\mathrm{min} = 10^{-6}$, ungauged solves lose digits and warn; for capacitance, solve {py:obj}`gfem.Electrostatic` | {py:obj}`gfem.Driven` |
| **Gyrotropic materials** | Non-symmetric tensors, such as magnetized ferrite, raise `ValueError` | {doc}`recipes/anisotropic-materials` |
| **Anisotropic materials** | At wave ports, a principal axis must lie along the port normal; second-order absorbing boundaries raise next to them | {doc}`recipes/anisotropic-materials` |
| **Periodic models** | Bloch needs the direct solver (eigenmode) or direct, BDDC or p-multigrid (driven); no adaptive sweep; band diagram eager, one process; field error estimates and mesh refinement for port-driven fields of a driven problem only, refinement on a straight-sided mesh | {doc}`recipes/periodic-cell` |
| **Floquet ports** | Uniform driven sweep, direct, BDDC or p-multigrid; on a 2D cell one pair of lines, orders $(m, 0)$, an in-plane wave vector, isotropic half-spaces, no conical incidence (a slab takes it); a homogeneous passive half-space medium, isotropic or transverse-isotropic about the face normal, behind layers of isotropic ones or not; an absorbing one is read, never excited (a kept order, `allow_evanescent`, is the exception). `Eigenmode` reads a homogeneous lossless isotropic half-space, one process, without wave ports; under a wave vector it needs the direct solver. Differentiable: the wave vector and angle, the stack's plane heights, an isotropic medium's `eps_r` and `mu_r` as a uniform field and, where it loses at every frequency, its `tan_delta`, `conductivity` and complex values, and S in `offset`, not the frequency. Not differentiable: a transverse-isotropic medium's principal values, a permittivity law's parameters, the layers' values. Kept ports (`allow_evanescent`): offset 0, no layered exterior; power outputs mask their evanescent rows and refuse an absorbing face; `effective_medium`, `cell_response`, `angle_sweep` and the emissivity refuse them | {doc}`recipes/floquet-ports` |
| **Periodic surfaces** | No gradient in `angle_sweep`'s angles; power balance needs a port per propagating order; `effective_medium` and `cell_response` refuse an absorbing, layered (`cell_response` reads lossless layers) or transverse-isotropic half-space medium, `angle_sweep` a transverse-isotropic one; aperture fields at normal incidence | {doc}`recipes/diffraction-efficiency` |
| **Perfectly matched layers** | Box shells only, over any background; driven field error estimates only; refuses `"bddc_gmres"` | {doc}`recipes/perfectly-matched-layer` |
| **Curved meshes** | 3D, second order, one process. On curved elements, wave ports, lumped ports, Floquet ports, periodic pairs, perfectly matched layers, sheet frames, point reads, incident fields, multipoles, current moments, cross sections, beam coupling, heat inputs, far field and interface participation raise {py:obj}`gfem.CurvedMeshUnsupportedError`, and differentiate along motions that keep their elements straight; optical force and thermal contacts raise on any curved mesh | {doc}`recipes/prepare-a-mesh` |
| **Free space** | Needs a perfectly matched layer, absorbing faces (an `Absorbing` line on 2D) or Floquet ports; on a periodic cell, plane waves, dipoles and currents, not beams, gradients through incident fields or `purcell_factor` | {doc}`recipes/incident-fields` |
| **Multipoles** | Incident-field columns, homogeneous lossless background; `current_moments` is not differentiable | {doc}`recipes/multipoles` |
| **Unrequested port modes** | A propagating mode no port requests is partly reflected, not converted | {doc}`modes-and-ports` |
| **Eigenmodes with wave ports** | One process; a target below a port mode's cutoff raises; Q above about 2 only | {doc}`modes-and-ports` |
| **Lossy port lines** | Give every wave port a `voltage_path`, or none, for a symmetric S | {doc}`recipes/shared-port-surface` |
| **Mode cascades** | 2D line ports or 3D periodic cells through Floquet sections; one spacer medium; no lateral shift between cells; closed or `Absorbing` sections, no perfectly matched layer; one frequency grid; a traced block needs a `polarity` on every kept mode | {doc}`recipes/mode-cascade` |
| **Designs at wave ports** | Law blends on port faces, and layer grids and blends on Ez line ports, enter the port mode and its gradient; renormalize S where a port meets a fixed line; eigenmode solves raise {py:obj}`gfem.PortGeometryError` | {doc}`recipes/port-mode-gradient` |
| **Bent port modes** | Materials invariant about the bend axis; no mirror across the guide. Kerr is the only bend-aware overlap: `three_wave_coupling`, `second_harmonic`, `spdc`, `sfwm`, `raman_gain`, `free_carriers`, and Kerr with anisotropy or a birefringent index refuse a bent mode, `kerr_coupling` refuses a straight mode with a bent one, `junction_coupling` refuses a traced `mu_r` on a planar section and an Ez mode paired with an Hz one on a line; a bent line port refuses node gradients, overlaps and layer grids. $n_g$, $\beta_k$, $D$ and node coordinates raise under `jax.grad` | {doc}`recipes/waveguide-bends` |
| **Group index and dispersion** | `PortMode` results only; not differentiable | {doc}`recipes/waveguide-dispersion` |
| **2D models** | One polarization; driven, eigenmode (no line wave ports), electrostatic, piezo and mechanics only; no participations, characteristic impedance or heating coupling; shape gradients move lines | {doc}`recipes/2d-models` |
| **Dispersive permeability** | A scalar `mu_r` law in 3D driven, eigenmode and port mode solves, wave ports included. Raises: 2D, Floquet faces, an eigenmode `Absorbing` face on the region, a second-order port absorbing edge beside it, a permittivity and a permeability law beside an absorbing boundary, a pole, $\mu_r=0$ or $\mathrm{Re}\,\mu_r\le0$ in a port section or behind an `Absorbing` face, split-symmetry wave ports on it, traced $Z_{PI}$, $Z_{VI}$ by the law, mode-field gradients by the law or on a periodic model, estimators and refinement, Kerr, first-order shifts, Purcell in the region, background layers, `MaterialField` and blends, a law per axis | {doc}`recipes/dispersive-permeability` |
| **Dispersive materials** | One law, or three along the principal axes of a crystal (2D, Kerr, blends and refinement raise); a target in the {term}`unresolved band` raises; outside the {term}`fitted range`, a solve warns | {doc}`recipes/dispersive-materials` |
| **Mode-field gradients** | Isolated modes, direct solver, CPU, one process; on periodic models no lumped value or wave-port `q_port` | {doc}`recipes/eigenmode-gradient` |
| **Quantum metrics** | One or several junctions, transmon regime; checked against identities, not a measured device | {doc}`recipes/quantum-metrics` |
| **Kerr driven problems** | $E_z$ on 2D models or the vector field on 3D ones (ungauged), one excited port and one frequency, direct solver on the CPU, one process; no periodic or Floquet models; a nonlinear region must not touch a wave port; continuous wave, no heating or free carriers | {doc}`recipes/kerr-ring-bistability` |
| **Thermal problems** | Isotropic properties; temperature laws on thermal and electrical conductivity in steady and electro-thermal solves, direct solver; radiation and contact resistance in steady solves only (contact: not electro-thermal); thermo-optic shift is first order | {doc}`recipes/heater-temperature` |
| **Electro-optic shift** | DC, first order in the field; no 2D model | {doc}`recipes/electro-optic-phase` |
| **Drift-diffusion problems** | Boltzmann statistics (doping up to $10^{19}\,\mathrm{cm^{-3}}$), 300 K, cross-sections only, direct solver, one process; intrinsic $f_{RC}$ only, no traveling-wave drive; no shape gradients | {doc}`recipes/depletion-phase-shifter` |
| **Piezoelectric problems** | 2D sections, one process, direct solver or exact PETSc (MUMPS); no PML; damping frames instead | {doc}`recipes/piezoelectric-admittance` |
| **Mechanical eigenmodes** | 2D sections and 3D bodies; one process, direct solver or exact PETSc (MUMPS); `group_velocity` NaN in 3D and refused under `jax.grad` | {doc}`recipes/mechanical-modes` |
| **Layer patterns** | Width and spacing only; a pre-check, not foundry sign-off; layer grids only | {doc}`recipes/fabricable-layout` |
| **SAX circuits** | Answers inside its band; build outside `jax.jit`; no forward mode | {doc}`recipes/sax-circuit` |

## Platforms

| Platform | Python | GPU solver (cuDSS) |
|---|---|---|
| Linux x86_64 (glibc ≥ 2.28) | ≥ 3.12 | Yes |
| macOS arm64 | ≥ 3.12 | No |
| Windows x86_64 | ≥ 3.12 | Yes |

Importing gfem turns on JAX double precision (`jax_enable_x64`), which every
solve needs. See {doc}`get-started`.

## Licence

MIT. gfem depends on NGSolve (LGPL-2.1), whose PyPI wheels also contain
GPL-2.0+ SuiteSparse code; see {doc}`project/licence`.
