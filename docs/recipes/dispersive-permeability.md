# Dispersive permeability

A magnetic resonance, as in a split-ring medium or a ferrite, is a
{term}`permeability law`: a {py:obj}`gfem.PermeabilityLaw` as the scalar
`mu_r` of a `Material`, beside any `eps_r`. It takes the same terms as a
permittivity law, with `delta_eps` the strength in the permeability. The
board of {doc}`dispersive-materials` gets a magnetic substrate with a
Lorentz resonance at 10 GHz, and the sweep stays below it:

```python
ring = gfem.Material(
    eps_r=2.0,
    mu_r=gfem.PermeabilityLaw(
        mu_inf=1.0,
        terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=10e9, damping=0.5e9)],
    ),
)
magnetic = model.with_material("substrate", ring)
below = np.linspace(1e9, 8e9, 15)
s = gfem.solve(magnetic, gfem.Driven(frequency=below)).s
mu = ring.mu_r(below)  # complex, Im mu <= 0, the value each frequency sees
```

- **What runs.** 3D {py:obj}`gfem.Driven` solves (lumped ports, sources,
  incident fields, a perfectly matched layer, both sweeps) and 3D
  {py:obj}`gfem.Eigenmode` solves (frequency, Q, mode energy with the magnetic
  dispersion term, participation). `jax.grad` reaches the law's numbers
  through driven outputs and the eigenfrequency and Q, and the mesh nodes
  through driven outputs.
- **Loss.** Under $e^{+i\omega t}$ a lossy law has $\mathrm{Im}\,\mu_r < 0$.
- **Where $\mu_r$ is zero.** A frequency where $|\mu_r|$ is at round-off of zero
  raises `ValueError`; above the resonance $\mathrm{Re}\,\mu_r$ changes sign
  and the medium is evanescent.
- **What raises, naming the region.** A port mode or wave port with a
  permeability-law region on its face, a 2D model, a Floquet face, an
  `Absorbing` face on the region, estimators and refinement, Kerr, the
  first-order shifts, a Purcell dipole in the region, a background layer, a
  `MaterialField` or blend, and a permeability law per axis. A permittivity law
  as `mu_r`, or a permeability law as `eps_r`, raises `TypeError`.
- An eigenmode's field outputs do not differentiate by a law's numbers
  ({py:obj}`gfem.NonDifferentiableError`); its frequency and Q do.

## Next

{doc}`dispersive-materials`, {py:obj}`gfem.PermeabilityLaw`,
{py:obj}`gfem.conventions`, {doc}`../capabilities`.
