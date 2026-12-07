"""Feasibility probe: 3D band-pass quarter model, adaptive sweep + frozen-sample gradient."""
import os, sys, time
from pathlib import Path
import numpy as np, jax, jax.numpy as jnp
from scipy.constants import c
sys.path.insert(0, str(Path(__file__).resolve().parent))
import structured_meshes as sm, bandpass3d_mesh as bpm
import gfem
from gfem import design
um = 1e-6
SI = gfem.Material(eps_r=3.4757**2, name="Si"); OX = gfem.Material(eps_r=1.444024**2, name="SiO2")
opt = gfem.SolverOptions(linear_solver="direct", retain_memory=40 * 2**30)
lam = np.linspace(1.3, 1.8, 51); f = c / (lam * um)
for h in [float(a) for a in sys.argv[1:]]:
    path = sm.write_msh22(bpm.mesh_name(h), bpm.bandpass3d(h))
    mesh = gfem.Mesh.from_gmsh(path, length_unit="um")
    m = gfem.Model(mesh, materials={"cladding": OX, "core": SI, "design": OX},
        boundaries=[gfem.Absorbing("outer", order=2), gfem.PMC("mirror"), gfem.PEC("ywall")],
        ports=[gfem.WavePort("p1", "port1", pec_edges=("outer",)), gfem.WavePort("p2", "port2", pec_edges=("outer",))])
    grid = design.LayerGrid(mesh, "design", pitch=0.05 * um)
    def mat(d): return gfem.MaterialField.interpolate(grid.to_elements(d), OX, SI)
    print(f"== h={h}: {len(mesh.volume_elements)} tets, grid {grid.shape}", flush=True)
    straight = (np.asarray(grid.y)[:, None] < 0.25 * um) * np.ones(grid.shape)
    ms = m.with_material("design", mat(straight))
    t = time.time(); u = gfem.solve(ms, gfem.Driven(frequency=f[::10], excite="p1"), options=opt)
    print(f"uniform {len(f[::10])} freqs: {time.time()-t:.1f} s", flush=True)
    t = time.time(); a = gfem.solve(ms, gfem.Driven(frequency=f, excite="p1", sweep="adaptive"), options=opt)
    print(f"adaptive 51: {time.time()-t:.1f} s, {a.sweep.sampled_frequencies.size} samples, converged {a.sweep.converged}", flush=True)
    Tu = np.abs(np.asarray(u.s["p2", "p1"]))**2; Ta = np.abs(np.asarray(a.s["p2", "p1"]))[::10]**2
    print("straight |S21|^2 uniform", Tu.round(5), "adaptive", Ta.round(5), "max diff", np.abs(Tu - Ta).max(), flush=True)
    rho = 0.5 + 0.1 * np.random.default_rng(0).standard_normal(grid.shape)
    t = time.time(); a = gfem.solve(m.with_material("design", mat(rho)), gfem.Driven(frequency=f, excite="p1", sweep="adaptive"), options=opt)
    smp = a.sweep.sampled_frequencies
    print(f"grey adaptive: {time.time()-t:.1f} s, {smp.size} samples", flush=True)
    pb = gfem.Driven(frequency=f, excite="p1", sweep="adaptive", samples=smp)
    def loss(r): return jnp.mean(jnp.abs(gfem.solve(m.with_material("design", mat(r)), pb, options=opt).s["p2", "p1"])**2)
    vg = jax.value_and_grad(loss)
    for k in range(2):
        t = time.time(); v, g = vg(jnp.asarray(rho)); g = np.asarray(g)
        print(f"value_and_grad #{k}: {time.time()-t:.1f} s, value {float(v):.6f}", flush=True)
    i = np.unravel_index(np.argmax(np.abs(g)), g.shape); e = np.zeros_like(rho); e[i] = 1e-3
    fd = (float(loss(rho + e)) - float(loss(rho - e))) / 2e-3
    print(f"FD {fd:.6e} adjoint {g[i]:.6e} rel {abs(fd-g[i])/abs(fd):.2e}", flush=True)
