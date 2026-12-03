r"""The electric energy of a 2D model's field per area region, per metre along z.

The host half of `gfem.electric_energy` on a 2D mesh (`gfem._energy`). The
field is the scalar :math:`E_z` or :math:`H_z` of a driven solve, in H1 on the
mesh file's unit of length :math:`s` (metres per unit). Per area region
:math:`r` of the solve domain the kernel gives, as a quadratic form
:math:`\bar e^T Q_r e` of the coefficients on the pinned rule of the field's
order (exact for the discrete field and element-wise constant weights):

- :math:`E_z`: :math:`\frac{1}{4}\varepsilon_0 s^2 \int_r w\,|E_z|^2\,dA` with
  :math:`dA` in file units, :math:`w = \mathrm{Re}(\varepsilon_r)` and 1 in a
  permittivity law's region, whose Brillouin weight JAX multiplies in as in
  3D;
- :math:`H_z`: :math:`\int_r \mathrm{Re}(\varepsilon_r)/|\varepsilon_r|^2\,
  |\nabla H_z|^2\,dA`, with :math:`\varepsilon_r = \varepsilon_r(1 - i\tan\delta)
  - i\sigma/(\omega\varepsilon_0)`; :math:`|\nabla H_z|^2\,dA` does not change
  with the unit of length, and JAX multiplies in
  :math:`1/(4\omega^2\varepsilon_0)`.

The kernel reads the field's coefficients only: the model's permittivities
are numbers it closes over, so the caller refuses a traced one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import ngsolve as ngs
import numpy as np
import scipy.constants as const
import scipy.sparse as sp

from gfem._engine import quadrature
from gfem._engine.coefficients import coefficient, element_values
from gfem._engine.fields import fe_space
from gfem._engine.terms import _bits
from gfem._power_flow import NODES_2D_REASON
from gfem.errors import NonDifferentiableError
from gfem.mesh import Mesh

if TYPE_CHECKING:
    from gfem.model import Model

__all__ = ["EnergyKernel2D", "weights"]


def weights(model: Model, polarization: str, omega: float | None) -> np.ndarray:
    r"""The integrand's weight per triangle.

    :math:`\mathrm{Re}(\varepsilon_r)` (1 on a permittivity law's region) for
    ``"Ez"``, :math:`\mathrm{Re}(\varepsilon_c)/|\varepsilon_c|^2` for ``"Hz"``
    with the complex :math:`\varepsilon_c = \varepsilon_r(1 - i\tan\delta) -
    i\sigma/(\omega\varepsilon_0)` (the imaginary part of a complex
    :math:`\varepsilon_r` included), whose conductive part needs the concrete
    ``omega``.

    Raises:
        NonDifferentiableError: Hz with a conductivity and a traced ``omega``
            (``None`` here).
    """
    eps_c = np.asarray(element_values(model, "eps_r", law=1.0))
    if polarization == "Ez":
        return np.real(eps_c).astype(float)
    tan = np.real(element_values(model, "tan_delta", per_axis=0.0))
    sigma = np.real(element_values(model, "conductivity", per_axis=0.0))
    eps_c = eps_c * (1 - 1j * tan)
    if np.any(sigma != 0):
        if omega is None:
            raise NonDifferentiableError(
                "gfem cannot differentiate gfem.electric_energy with respect to "
                "the frequency of an Hz field with a conductive region on a 2D "
                "model: the conductive weight is a host number. Close over the "
                "frequency."
            )
        eps_c = eps_c - 1j * sigma / (omega * const.epsilon_0)
    return (np.real(eps_c) / np.abs(eps_c) ** 2).astype(float)


class EnergyKernel2D:
    r"""The regions' energy integrals :math:`\bar e^T Q_r e` and their pullback."""

    name = "gfem.electric_energy"
    pieces = frozenset({"coefficients"})

    def __init__(
        self,
        field: Any,
        regions: tuple[str, ...],
        support: np.ndarray,
        weight: np.ndarray,
    ) -> None:
        self.topology = field.mesh._topology  # noqa: SLF001
        self.layout = (
            tuple(field.support),
            tuple(field._excluded),  # noqa: SLF001
            field.space,
            field.order,
        )
        self.polarization = field.quantity
        self.regions = regions
        self.weight = weight
        self.masks = []
        mesh = field.mesh
        for region in regions:
            inside = np.zeros(len(mesh.volume_elements), bool)
            rows = mesh.elements(region)
            inside[rows[support[rows]]] = True
            self.masks.append(inside)
        self.comm = None
        self.output_specs = {
            "energy": jax.ShapeDtypeStruct((len(regions),), jnp.float64)
        }
        self._cached: tuple[bytes, list[sp.csr_matrix], float] | None = None

    def role(self, name: str) -> str:
        del name
        return "read"

    def unsupported(self, name: str) -> str | None:
        return NODES_2D_REASON if name == "nodes" else None

    def describe(self, name: str) -> str:
        return {"nodes": "the mesh node coordinates (field.mesh.nodes)"}.get(
            name, f"the field {name}"
        )

    def _forms(self, nodes: np.ndarray) -> tuple[list[sp.csr_matrix], float]:
        """The regions' matrices :math:`Q_r` at ``nodes``, and the unit factor."""
        key = np.ascontiguousarray(nodes).tobytes()
        if self._cached is not None and self._cached[0] == key:
            return self._cached[1], self._cached[2]
        support, excluded, space, order = self.layout
        mesh = Mesh(nodes, self.topology)
        built, fes, _ = fe_space(mesh, support, excluded, space, order)
        weight = coefficient(built, self.weight)
        u, v = fes.TrialFunction(), fes.TestFunction()
        ez = self.polarization == "Ez"
        integrand = weight * u * v if ez else weight * ngs.grad(u) * ngs.grad(v)
        matrices = []
        for mask in self.masks:
            dx = quadrature.dx(
                order, definedonelements=_bits(mask, built.cell_order, "triangle")
            )
            form = ngs.BilinearForm(fes)
            form += integrand * dx
            form.Assemble()
            rows, cols, values = form.mat.COO()
            matrices.append(
                sp.csr_matrix(
                    (np.asarray(values), (np.asarray(rows), np.asarray(cols))),
                    shape=(fes.ndof, fes.ndof),
                )
            )
        # mesh areas are in file units squared: only E_z carries the unit
        unit = 0.25 * const.epsilon_0 * built.scale**2 if ez else 1.0
        self._cached = (key, matrices, unit)
        return matrices, unit

    def check_size(self, e: np.ndarray, matrices: list[sp.csr_matrix]) -> None:
        if matrices and e.shape[0] != matrices[0].shape[0]:
            raise ValueError(
                f"The field has {e.shape[0]} coefficients but its layout has "
                f"{matrices[0].shape[0]} DOFs: it was not solved on this model."
            )

    def forward(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        matrices, unit = self._forms(values["nodes"])
        e = values["coefficients"]
        self.check_size(e, matrices)
        return {
            "energy": np.array([unit * np.real(np.vdot(e, q @ e)) for q in matrices])
        }

    def backward(
        self,
        values: dict[str, np.ndarray],
        cotangents: dict[str, np.ndarray],
        wanted: tuple[str, ...],
    ) -> dict[str, np.ndarray]:
        if wanted != ("coefficients",):  # the measure wrapper raised for others
            raise NotImplementedError(f"no energy gradient for {wanted}")
        matrices, unit = self._forms(values["nodes"])
        e = values["coefficients"]
        ct = np.real(np.asarray(cotangents["energy"], dtype=float))
        g = np.zeros(e.shape, complex)
        for c, q in zip(ct, matrices, strict=True):
            if c:
                g += 2 * c * unit * (q @ np.conj(e))
        return {"coefficients": g if np.iscomplexobj(e) else g.real}
