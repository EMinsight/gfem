# Heater phase gradients

Find how a heater's phase depends on everything that sets it: the drive
current, the heater's electrical conductivity, the thermal conductivity of
every element, the thermo-optic coefficient. One `jax.grad` call through the
chain {py:obj}`gfem.DCConduction` → {py:obj}`gfem.joule_heating` →
{py:obj}`gfem.SteadyThermal` → {py:obj}`gfem.thermo_optic_shift` gives all of
them, for one adjoint solve per forward solve, however many inputs there
are.

The device is the heater section of {doc}`heater-temperature` and
{doc}`thermo-optic-phase`, 320 µm long, driven at 6.74 mA, close to a $\pi$
shift. Units are SI ({doc}`../conventions`).

## The phase as a function of its inputs

Per-element values go in a {py:obj}`gfem.MaterialField`, in the order of
`mesh.elements(region)`; the optical model's coefficient is scaled by one number:

```python
import jax
import jax.numpy as jnp
import numpy as np

import gfem

gfem.data.fetch("heater_w2.msh")
section = gfem.Mesh.from_gmsh_cross_section("heater_w2.msh", length_unit="um")

k_bulk = {  # W/m/K
    "substrate": 148.0,
    "box": 1.38,
    "cladding": 1.38,
    "window": 1.38,
    "neighbour_window": 1.38,
    "core": 90.0,
    "neighbour": 90.0,
    "heater": 28.0,
}
k0 = {r: jnp.full(len(section.elements(r)), k) for r, k in k_bulk.items()}
boundaries = [
    gfem.FixedTemperature("bottom", temperature=300.0),
    gfem.Convection("top", coefficient=10.0, ambient=300.0),
]
frequency = 299_792_458.0 / 1.55e-6  # Hz
length = 320e-6  # m


def field(region, **values):
    """A material field on one region: each value spread over its elements."""
    n = len(section.elements(region))
    return gfem.MaterialField(**{key: v * jnp.ones(n) for key, v in values.items()})


def phase(current, sigma, k, dn_dt_scale):
    """The core's thermo-optic phase over the heater's length, rad."""
    materials = {r: gfem.MaterialField(thermal_conductivity=k[r]) for r in k}
    materials["heater"] = gfem.MaterialField(
        thermal_conductivity=k["heater"],
        conductivity=sigma * jnp.ones_like(k["heater"]),
    )
    thermal = gfem.Model(section, materials=materials, boundaries=boundaries)
    optical = gfem.Model(
        section,
        materials={
            "window": field(
                "window", eps_r=1.444**2, thermo_optic_coefficient=1e-5 * dn_dt_scale
            ),
            "core": field(
                "core", eps_r=3.4777**2, thermo_optic_coefficient=1.86e-4 * dn_dt_scale
            ),
        },
        ports=[gfem.WavePort("core", "front")],
        excluded={"em": [r for r in k if r not in ("window", "core")]},
    )
    dc = gfem.solve(thermal, gfem.DCConduction({"heater": "front"}, ground="back"))
    heat = gfem.joule_heating(dc, current=current)
    steady = gfem.solve(thermal, gfem.SteadyThermal(heat))
    shift = gfem.thermo_optic_shift(
        optical, steady.rise, port="core", frequency=frequency
    )
    return shift.phase_per_length * length


inputs = (6.74e-3, 2.3e6, k0, 1.0)  # A, S/m, W/m/K per element, 1
gradient = jax.value_and_grad(phase, argnums=(0, 1, 2, 3))
value, (d_current, d_sigma, d_k, d_scale) = gradient(*inputs)
print(f"phase: {float(value):.4f} rad")
```

```text
phase: 3.1454 rad
```

- `jax.grad` differentiates with respect to any argument that reaches a
  material, a source or a drive; `argnums` picks them.
- The mode is solved by the shift, so the gradient also goes through the mode:
  the optical `eps_r`, `mu_r`, a sheet's fill and the window's node
  coordinates can be inputs, if the mode is solved inside the differentiated
  function (see "What raises"). The rise is held in space while the nodes move.
- The heater stays out of the optical solve: a traced electrical conductivity
  in a solved region cannot give a mode.

## Check the gradient against closed forms

Each input enters the phase by a power law, so each gradient times its input
is a whole multiple of the phase:

- the Joule power is $I^2 R'$, so $I\, \partial\varphi/\partial I = 2\varphi$;
- at a fixed current the power is $I^2 / (\sigma A)$, so $\sigma\, \partial\varphi/\partial\sigma = -\varphi$;
- scaling every thermal conductivity by a factor divides the rise by it, so
  $\sum_e k_e\, \partial\varphi/\partial k_e = -\varphi$, apart from the convection on top, which does not
  scale;
- the phase is linear in $\mathrm{d}n/\mathrm{d}T$, so its scale has $\partial\varphi/\partial c = \varphi$.

```python
weighted = {r: float(jnp.sum(k0[r] * d_k[r])) for r in k0}
print(f"I dphi/dI / phi:         {float(6.74e-3 * d_current / value):.6f}")
print(f"sigma dphi/dsigma / phi: {float(2.3e6 * d_sigma / value):.6f}")
print(f"sum k dphi/dk / phi:     {sum(weighted.values()) / float(value):.6f}")
print(f"dphi/dc / phi:           {float(d_scale / value):.6f}")
for region in ("box", "cladding", "window", "heater", "core", "substrate"):
    print(f"  {region:>9}: {weighted[region] / float(value):+.4f}")
```

```text
I dphi/dI / phi:         2.000000
sigma dphi/dsigma / phi: -1.000000
sum k dphi/dk / phi:     -0.999979
dphi/dc / phi:           1.000000
        box: -0.4393
   cladding: -0.3006
     window: -0.2320
     heater: -0.0035
       core: -0.0002
  substrate: -0.0226
```

:::{recipe-figure} thermal-gradient
```python
regions = [
    "box",
    "cladding",
    "window",
    "substrate",
    "heater",
    "core",
    "neighbour",
    "neighbour_window",
]
elasticity = [weighted[r] / float(value) for r in regions]  # k dphi/dk / phi
labels = [r.replace("_", " ") for r in regions]
```

```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
ax.barh(labels, elasticity)
ax.set_axisbelow(True)  # the grid runs under the bars
ax.invert_yaxis()
ax.axvline(0, color="#262626", lw=0.8)
ax.set(xlabel=r"$k\,\partial\phi/\partial k\,/\,\phi$", ylabel="region")
plt.show()
```
:::

The sum misses −1 by 2 × 10⁻⁵, of the order of the heat that leaves through
the top, whose convection coefficient was not scaled. The oxide between the
heater and the core and the buried oxide hold almost all of the sensitivity.
For any other objective, compare a central difference along one input, or a
random direction, with the gradient's projection.

## The heat through a surface as an objective

{py:obj}`gfem.heat_flow_per_length` ({py:obj}`gfem.heat_flow` on a 3D mesh)
is differentiable too. The {term}`heat flow` up through the top, under a
fixed 70 W/m in the heater, as a function of every element's thermal
conductivity, and the heat out of the heater itself:

```python
heater_heat = gfem.HeatSource.uniform("heater", power_per_length=70.0)  # W/m


def flow(k, side):
    """The heat leaving ``side``, W/m, for the conductivities ``k``."""
    materials = {r: gfem.MaterialField(thermal_conductivity=k[r]) for r in k}
    thermal = gfem.Model(section, materials=materials, boundaries=boundaries)
    steady = gfem.solve(thermal, gfem.SteadyThermal(heater_heat))
    return gfem.heat_flow_per_length(steady, side, model=thermal)


up, d_up = jax.value_and_grad(flow)(k0, "top")
out, d_out = jax.value_and_grad(flow)(k0, "heater")
scaled = sum(float(jnp.sum(k0[r] * d_up[r])) for r in k0)
step = 1e-3  # a relative change of every conductivity
fd = flow({r: k * (1 + step) for r, k in k0.items()}, "top")
fd = (fd - flow({r: k * (1 - step) for r, k in k0.items()}, "top")) / (2 * step)
print(f"up through the top: {float(up):.6e} W/m")
print(f"sum k d(up)/dk: {scaled:.6e} W/m, central difference {float(fd):.6e} W/m")
print(f"out of the heater: {float(out):.4f} W/m")
print(f"largest |d(out)/dk|: {max(float(jnp.max(jnp.abs(d_out[r]))) for r in k0)}")
```

```text
up through the top: 2.211500e-03 W/m
sum k d(up)/dk: -2.211421e-03 W/m, central difference -2.211423e-03 W/m
out of the heater: 70.0000 W/m
largest |d(out)/dk|: 0.0
```

- Scaling every conductivity divides the rise nearly by the factor, so the
  gradient times the conductivities is nearly minus the flow, as the central
  difference confirms.
- A side with no heat sink in it, such as the heater, gives off exactly the
  heat it makes: its gradient with respect to the conductivities is exactly
  zero. The heat's own amount, or the drive of `joule_heating`, still
  differentiates.
- The flow is read from the discrete heat balance ({doc}`heater-temperature`,
  "Where the heat goes"). In a transient run the {term}`heat out` trace
  ({py:meth}`gfem.Trace.heat_out`) differentiates too.

## What differentiates

- **Inputs**: `FixedTemperature.temperature`, `Convection.coefficient` and
  `.ambient`, `HeatFlux.flux` (the rise reads only the coefficient, so its
  gradient with respect to the others is exactly zero); per-element
  `thermal_conductivity`, `conductivity`, `thermo_optic_coefficient` and, in a
  transient solve, `mass_density` and `specific_heat`; the amount of a
  {py:meth}`gfem.HeatSource.uniform`; the drive of `joule_heating`; a
  transient's waveform scales. Through {py:obj}`gfem.electromagnetic_heating`,
  the driven solve's materials, sheets and drive ({doc}`electromagnetic-heating`,
  "Gradients").
- **Outputs**: the temperature, rise, heat, power and heat flow of a steady
  solve; the traces and kept fields of a transient one; a DC solve's
  conductance, dissipation and potentials; `delta_n_eff`,
  `phase_per_length`; a route's phase.
- A steady solve's gradient with respect to `mass_density` and
  `specific_heat` is exactly zero.

The full table, with how each mark is checked, is on {doc}`../capabilities`.

## What raises

Rather than return a wrong value, these raise:

- the optical model's node coordinates or `mu_r` on a lossy section under
  `thermo_optic_shift` or `route_phase`
  ({py:obj}`gfem.NonDifferentiableError`): its `tan_delta`, `conductivity` and
  `eps_r` differentiate;
- the optical model's `eps_r` or `mu_r` with a `mode=` result solved outside
  the differentiated function: its field carries no derivative, so solve the
  mode inside;
- the node coordinates of a thermal or DC conduction model (a shape
  gradient);
- {py:func}`gfem.rise_time` and {py:func}`gfem.time_constant` of a traced
  trace: they are crossing times of a sampled curve; differentiate the trace
  itself, or a value of it, instead;
- `duration`, `steps`, the waveform's start times and `initial_temperature`:
  they are fixed numbers, and a traced one raises when the problem is built.

## Limits

- The gradient is of the first-order phase: the mode is the unperturbed one,
  and the gradient includes how it moves with the optical model's inputs, not
  how the temperature moves it. When the optical nodes move, the rise is held
  in space.
- A lossy optical section gives a complex shift; a transient trace records
  its real part only.
- The materials are constant: there is no temperature-dependent property to
  differentiate through.
- MPI ranks and the GPU solver do not run thermal problems.

## Next

- {doc}`heater-temperature`, {doc}`thermo-optic-phase` and
  {doc}`thermal-step-response`: the solves this chain is made of.
- {doc}`electromagnetic-heating`: the gradient of a temperature heated by
  an electromagnetic loss, through the driven solve.
- {doc}`s-parameter-gradient`: the same pattern for an electromagnetic
  objective, with a design loop.
- {doc}`../capabilities`: every gradient gfem computes, and what it refuses.
