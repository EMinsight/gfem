---
layout: gfem-section
still: modulator
gradient_rows: electrostatic
---

# Electro-optics

The phase a voltage puts on light in a crystal waveguide, and the modulators it makes.

Free carriers do the same in silicon: {py:obj}`gfem.DriftDiffusion` solves a PN junction under bias and {py:obj}`gfem.plasma_dispersion_shift` turns its carriers into the mode's shift ({doc}`../recipes/depletion-phase-shifter`).
