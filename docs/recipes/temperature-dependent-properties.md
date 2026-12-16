# Temperature-dependent properties

Let a conductivity follow the temperature. Silicon conducts heat less well as it warms, and a metal film conducts current less well. A {py:obj}`gfem.TemperatureLaw` is the value of a material's `thermal_conductivity` or `conductivity`. {py:obj}`gfem.SteadyThermal` then iterates to the temperature its own conductivity sets, and {py:obj}`gfem.ElectroThermal` solves the current and the temperature together.

The device is the heater section of {doc}`heater-temperature`, with silicon $k = 148\,(T/300)^{-1.3}$ W/m/K and a TiN strip whose resistivity grows linearly with $T$. The TCR of $10^{-3}$ K$^{-1}$ is illustrative.

## Laws on the materials

A law is built from its value at a reference temperature. The `power` form is $v_0 (T/T_0)^a$; `reciprocal_linear` is $v_0 / [1 + \alpha (T - T_0)]$, a resistivity linear in $T$. `linear` and `table` complete the set. A law is called like a function:

```python
import jax

import gfem

gfem.data.fetch("heater_w2.msh")
mesh = gfem.Mesh.from_gmsh_cross_section("heater_w2.msh", length_unit="um")

silicon_law = gfem.TemperatureLaw.power(148.0, -1.3, reference_temperature=300.0)
tin_law = gfem.TemperatureLaw.reciprocal_linear(
    2.3e6, 1.0e-3, reference_temperature=300.0
)


def device(k_silicon, sigma_tin):
    """The heater section with the given silicon k (W/m/K) and TiN sigma (S/m)."""
    oxide = gfem.Material(eps_r=1.444**2, thermal_conductivity=1.38)
    silicon = gfem.Material(eps_r=3.4777**2, thermal_conductivity=k_silicon)
    tin = gfem.Material(thermal_conductivity=28.0, conductivity=sigma_tin)
    materials = {
        "substrate": gfem.Material(thermal_conductivity=k_silicon),
        "box": oxide,
        "cladding": oxide,
        "window": oxide,
        "neighbour_window": oxide,
        "core": silicon,
        "neighbour": silicon,
        "heater": tin,
    }
    boundaries = [
        gfem.FixedTemperature("bottom", temperature=300.0),  # K, the heat sink
        gfem.Convection("top", coefficient=10.0, ambient=300.0),  # W/m^2/K, K
    ]
    return gfem.Model(
        mesh,
        materials=materials,
        boundaries=boundaries,
        excluded={"em": ["substrate", "heater"]},
    )


model = device(silicon_law, tin_law)
cold = device(148.0, 2.3e6)  # the same device with the 300 K values, constant
print(f"k(400 K) = {float(silicon_law(400.0)):.3f} W/m/K")
print(f"sigma(400 K) = {float(tin_law(400.0)):.5e} S/m")
```


```text
k(400 K) = 101.822 W/m/K
sigma(400 K) = 2.09091e+06 S/m
```


- `power(v0, exponent, reference_temperature=T0)`, `linear`, `reciprocal_linear` and `table` give a scalar, isotropic law. Constants stay plain numbers.
- Every law needs a positive value over the temperatures the solve reaches; a table holds its end values beyond its ends.
- The `cold` model is the comparison: constant conductivities at the reference temperature.

## SteadyThermal with and without the law

With a given heat source the temperature solves $-\nabla\cdot(k(T)\nabla T) = q$, a nonlinear problem. `gfem.solve` runs a damped Newton iteration; you call it as before:

```python
heat = gfem.HeatSource.uniform("heater", power_per_length=167.0)  # W/m
linear = gfem.solve(cold, gfem.SteadyThermal(heat))
nonlinear = gfem.solve(model, gfem.SteadyThermal(heat))
rise_linear = float(gfem.region_mean(linear.rise, "core"))  # K
rise_law = float(gfem.region_mean(nonlinear.rise, "core"))
print(f"core rise, constant k: {rise_linear:.4f} K")
print(f"core rise, k(T): {rise_law:.4f} K")
print(f"the law adds {1e3 * (rise_law - rise_linear):.2f} mK")
```


```text
core rise, constant k: 28.5827 K
core rise, k(T): 28.5840 K
the law adds 1.30 mK
```


- The conductivity falls as the silicon warms, so the core is hotter. The change is small because the oxide carries most of the heat from the heater to the substrate.
- A law with exponent 0 is a constant, and the solve returns the linear rise.
- `rise` is still the temperature minus the {term}`source-free temperature`, but it is no longer linear in the sources: doubling the power does not double it.

## The electro-thermal operating point

A heater's resistance depends on its temperature, and its temperature on the power it dissipates. {py:obj}`gfem.ElectroThermal` takes the drive of {py:obj}`gfem.joule_heating`, a voltage, a current or a power, and solves both fields at once. On a cross-section, drive by `current=` or `power_per_length=`:

```python
drive = gfem.ElectroThermal({"heater": "front"}, "back", current=10e-3)  # A
point = gfem.solve(model, drive)
voltage, current = float(point.voltage[0]), float(point.current[0])
r_hot = voltage / current / mesh.section_thickness  # ohm/m
dc = gfem.solve(cold, gfem.DCConduction({"heater": "front"}, ground="back"))
r_cold = float(dc.resistance_per_length[0, 0])
print(f"V = {1e3 * voltage:.5f} mV, I = {1e3 * current:.3f} mA")
print(f"cold R' = {r_cold:.5e} ohm/m, operating R' = {r_hot:.5e} ohm/m")
print(f"power: {float(point.power_per_length):.3f} W/m")
print(f"mean rise: core {float(gfem.region_mean(point.rise, 'core')):.3f} K")
print(f"mean rise: heater {float(gfem.region_mean(point.rise, 'heater')):.3f} K")
```


```text
V = 3.53334 mV, I = 10.000 mA
cold R' = 1.55280e+06 ohm/m, operating R' = 1.66852e+06 ohm/m
power: 166.852 W/m
mean rise: core 28.558 K
mean rise: heater 74.525 K
```

:::{recipe-figure} temperature-dependent-properties
```python
import numpy as np

drive_ma = np.linspace(2.0, 10.0, 5)  # mA
rise_law, rise_constant = [], []
for milliamp in drive_ma:
    for solved, out in ((model, rise_law), (cold, rise_constant)):
        step = gfem.ElectroThermal({"heater": "front"}, "back", current=1e-3 * milliamp)
        out.append(float(gfem.region_mean(gfem.solve(solved, step).rise, "heater")))
```

```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
ax.plot(drive_ma, rise_constant, "o-", markersize=4, label="constant $\\sigma$")
ax.plot(drive_ma, rise_law, "o-", markersize=4, label="TiN law $\\sigma(T)$")
ax.set(xlabel="heater current (mA)", ylabel="heater mean rise (K)")
ax.legend(loc="upper left")
plt.show()
```
:::


- The result is a {py:obj}`gfem.ElectroThermalResult`, a steady result with the potential, `voltage` and `current` (one entry per terminal) added. Read it as in {doc}`heater-temperature`.
- On a cross-section, the voltage is the drop across the slab, `mesh.section_thickness` thick; $V/I$ divided by that thickness is the resistance per length.
- The heater is 74 K warmer than the source-free state, so its resistance is 7.5 % above the cold one, and the same current dissipates 7.5 % more power than $I^2 R'_\mathrm{cold}$.
- With constant conductivities the solve gives the same state as `DCConduction`, `joule_heating` and `SteadyThermal` one after the other.

## A gradient by a law parameter

A law's parameters are inputs to `jax.grad`, like any material number. The derivative of the core rise with respect to the exponent of the silicon law:

```python
def core_rise(exponent):
    law = gfem.TemperatureLaw.power(148.0, exponent, reference_temperature=300.0)
    steady = gfem.solve(device(law, tin_law), gfem.SteadyThermal(heat))
    return gfem.region_mean(steady.rise, "core")


value, slope = jax.value_and_grad(core_rise)(-1.3)
print(f"core rise {float(value):.4f} K")
print(f"d(rise) / d(exponent) = {float(slope):.3e} K")
```


```text
core rise 28.5840 K
d(rise) / d(exponent) = -1.020e-03 K
```


A more negative exponent lowers $k$ above 300 K, so the core warms: the slope is negative. The gradient is the adjoint of the converged Newton Jacobian, one linear solve whatever the number of parameters. Gradients of {py:obj}`gfem.SteadyThermal` by the heat source, the boundaries and the `MaterialField` conductivities work the same way ({doc}`thermal-gradient`).

The operating point differentiates the same way. The derivative of the heater's mean rise at 10 mA with respect to the TCR $\alpha$ of the TiN law:

```python
def heater_rise(alpha):
    law = gfem.TemperatureLaw.reciprocal_linear(
        2.3e6, alpha, reference_temperature=300.0
    )
    point = gfem.solve(device(silicon_law, law), drive)
    return gfem.region_mean(point.rise, "heater")


rise, d_alpha = jax.value_and_grad(heater_rise)(1.0e-3)
print(f"heater rise {float(rise):.3f} K")
print(f"d(rise) / d(alpha) = {float(d_alpha):.1f} K per unit of alpha")
```


```text
heater rise 74.525 K
d(rise) / d(alpha) = 5552.8 K per unit of alpha
```


A larger TCR raises the resistance, so the same current dissipates more and the heater warms: the slope is positive. Drives, law parameters, constant conductivities, `heat=` sources and boundary values are inputs; node coordinates raise.

## Radiation

A {py:obj}`gfem.Radiation` surface loses $\epsilon\sigma(T^4 - T_\infty^4)$ to an enclosure at $T_\infty$. Put it in `boundaries`; it may share a surface with one `Convection`: both terms cool it. The solve is Newton even for constant conductivities.

```python
radiation = gfem.Radiation("top", emissivity=0.9, ambient=300.0)  # -, K
```

{py:obj}`gfem.TransientThermal` refuses it: linearise with `Convection(coefficient=4*emissivity*sigma*ambient**3, ambient=ambient)`.

## Contact resistance

A {py:obj}`gfem.ThermalContact` on an interior surface makes the temperature jump by $q R_c$, with $R_c$ in m$^2$ K/W:

```python
contact = gfem.ThermalContact("box_core", resistance=1e-8)  # m^2 K/W
```

`temperature` and `rise` become `l2` fields. Omit it for a perfect contact. Where a problem is unsupported, use a thin layer of conductivity $t/R_c$.

## Check your results

- **Constant limit.** A law with exponent 0 gives the rise of the constant material.
- **The direction.** A conductivity that falls with $T$ raises the rise; a resistivity that grows with $T$ raises the operating resistance above the cold one.
- **The resistance.** $V/I$ at the operating point, not the cold `DCConduction` value, is the resistance at that drive.

## Limits

- **Steady and electro-thermal solves only.** {py:obj}`gfem.TransientThermal` and {py:obj}`gfem.heat_flow` refuse a material with a law; give them a constant. An electromagnetic solve refuses a conductivity law in its domain; exclude the heater from it.
- **Direct solver only.** The Newton Jacobian is not symmetric, so `linear_solver` is `"auto"` or `"direct"`.
- **Scalar conductivities.** A law is isotropic and real; an anisotropic or complex conductivity takes a constant.
- **Gradients** reach the law parameters, the drive, the sources and the constant material fields. Node-coordinate (shape) gradients through a law raise.
- **Runaway.** A current or power drive on a resistance that grows with $T$ has no steady state past a critical drive: the heat grows faster than the conduction removes it. The solve raises {py:obj}`gfem.errors.ThermalConvergenceError`, naming the drive and the highest temperature reached. A voltage drive of the same power converges.

## Next

- {doc}`heater-temperature`: the constant-conductivity chain this page extends.
- {doc}`thermo-optic-phase`: the phase a temperature puts on the waveguide.
- {doc}`thermal-gradient`: gradients of the linear chain.
