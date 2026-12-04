r"""Gradient passes on elements inside a perfectly matched layer.

The pieces of a stretched volume form are linear in their coefficient, so
the kernel's integral over one element must equal :math:`\ell^\mathsf{T}
A_k r`, with :math:`A_k` the forward piece assembled with a unit
coefficient on element :math:`k` (the stretch composed by
`StretchMetric.compose`): the assembled-derivative identity. A bare
integrand is the negative control.
"""

import dataclasses

import ngsolve as ngs
import numpy as np
import pml_cases
import pytest
import scipy.sparse as sp

import gfem
from gfem import _pml
from gfem._engine import driven, quadrature, sensitivity
from gfem._engine.coefficients import coefficient
from gfem._engine.domain import em_region
from gfem._engine.sensitivity import INTEGRANDS

AIR = gfem.Material()

#: A Lorentz line, the law of the law-pass identity (Hz).
LAW = gfem.PermittivityLaw(
    eps_inf=1.5,
    terms=[
        gfem.Lorentz(
            delta_eps=0.5,
            resonance_frequency=2 * pml_cases.F0,
            damping=0.2 * pml_cases.F0,
        )
    ],
)

#: Element integrals against the assembled form, relative to the sum of the
#: absolute terms of that form (so cancellation cannot fail the check). Both
#: sides sum the same products over about 1e2 quadrature points and basis
#: functions per element in a different order: at most gamma_n ~ n u =
#: 1e2 * 1.1e-16 = 1e-14; 1e-11 leaves 1000x for the coefficient's own
#: rounding (a few operations on the complex stretch factors).
IDENTITY = 1e-11

#: The bare integrand differs from the stretched one by |Lambda - 1| of the
#: element's integral, 0.1 or more on the deepest layer cells at R0 = 1e-4;
#: the negative control asks for 1e-3 of the absolute sum, 100x above
#: IDENTITY's reach and 100x below the measured difference.
DIFFERS = 1e-3

SYMMETRIC = np.array([[2.0, 0.3, -0.4], [0.3, 1.5, 0.7], [-0.4, 0.7, 3.0]])


def _depths(mesh):
    """The depth of each tetrahedron's centroid beyond the cube (length unit)."""
    topology = mesh._topology
    centres = topology.imported_nodes[topology.volume_elements].mean(axis=1)
    air = centres[mesh.elements("air")]
    return np.maximum(
        np.maximum(centres[:, 0] - air[:, 0].max(), air[:, 1].min() - centres[:, 1]),
        0.0,
    )


def _setup(model):
    stretch = _pml.Stretch(model._layers, 1e-4, _pml.C0 / 1e-6)
    op = driven.driven_operator(model, 2, stretch=stretch)
    terms = [
        t
        for t in driven.operator_terms(model, op, nodes=False)
        if t.stretch is not None
    ]
    return op, terms


def _vectors(op, seed):
    rng = np.random.default_rng(seed)
    shape = (int(op.space.ndof), 2)
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def _pair(model, op, term, left, right):
    return op.pair(
        left, right, weights={term.name: 1.0}, domain=em_region(model, op.built)
    )


def _unit_form(op, term, values):
    """The piece's form with ``values`` composed through the term's stretch."""
    u, v = op.space.TnT()
    cf = term.stretch.compose(coefficient(op.built, values))
    dx = quadrature.dx(op.order)
    form = ngs.BilinearForm(op.space)
    if term.kind == "curl":
        form += (cf * ngs.curl(u)) * ngs.curl(v) * dx
    else:
        form += (cf * u) * v * dx
    form.Assemble()
    return form


def _contract(form, left, right):
    """``sum_c l_c^T A r_c`` and ``sum_c |l_c|^T |A| |r_c|``."""
    data, cols, rowptr = form.mat.CSR()
    a = sp.csr_matrix((data, cols, rowptr), shape=(form.mat.height, form.mat.width))
    value = np.einsum("ic,ic->", left, a @ right)
    scale = np.einsum("ic,ic->", np.abs(left), abs(a) @ np.abs(right))
    return value, scale


def _chosen(mesh):
    """Deepest layer tetrahedra and a few of the interior ones."""
    depth = _depths(mesh)
    layer = np.argsort(-depth)[:4]
    interior = mesh.elements("air")[::37][:3]
    assert (depth[layer] > 0).all()
    return layer, interior


def _fields_model(tmp_path):
    mesh = gfem.Mesh.from_gmsh(
        pml_cases.box(tmp_path / "box.msh", ("+x", "-y"), cells=4)
    )
    rng = np.random.default_rng(5)

    def field(region):
        n = len(mesh.elements(region))
        return gfem.MaterialField(
            eps_r=rng.uniform(1.5, 3.0, n),
            tan_delta=rng.uniform(0.0, 0.05, n),
            mu_r=rng.uniform(1.0, 1.5, n),
            conductivity=rng.uniform(0.1, 1.0, n),
        )

    return gfem.Model(
        mesh,
        materials={"air": field("air"), "pml": field("pml")},
        pml=gfem.PML("pml", target_reflection=1e-4),
    )


def _blend_model(tmp_path):
    mesh = gfem.Mesh.from_gmsh(
        pml_cases.box(tmp_path / "box.msh", ("+x", "-y"), cells=4)
    )
    rho = np.random.default_rng(6).uniform(0.2, 0.8, len(mesh.elements("pml")))
    pml = gfem.MaterialField.interpolate(rho, AIR, gfem.Material(eps_r=LAW))
    return gfem.Model(
        mesh,
        materials={"air": AIR, "pml": pml},
        pml=gfem.PML("pml", target_reflection=1e-4),
    )


def _check_elements(model, mesh, op, terms, *, bare):
    layer, interior = _chosen(mesh)
    left, right = _vectors(op, 1), _vectors(op, 2)
    seen = set()
    for term in terms:
        if term.law is not None:
            continue
        seen.add(term.name)
        pair = _pair(model, op, term, left, right)
        probe = dataclasses.replace(term, stretch=None) if bare else term
        scalar = sensitivity._element_pass(model, [pair], probe, 0)
        moments = sensitivity._moment_pass(model, [pair], probe, 0)
        for k in (*layer, *interior):
            unit = np.zeros(len(model.mesh.volume_elements))
            unit[k] = 1.0
            want, scale = _contract(_unit_form(op, term, unit), left, right)
            wanted_moment, moment_scale = _contract(
                _unit_form(op, term, unit[:, None, None] * SYMMETRIC), left, right
            )
            got_moment = np.einsum("ab,ab->", SYMMETRIC, moments[k])
            yield (
                term.name,
                k,
                k in layer,
                (
                    scalar[k] - want,
                    scale,
                    got_moment - wanted_moment,
                    moment_scale,
                ),
            )
    assert seen


@pytest.mark.parametrize(
    "builder", [_fields_model, _blend_model], ids=["fields", "blend"]
)
def test_element_and_moment_integrals_are_the_assembled_derivative(tmp_path, builder):
    model = builder(tmp_path)
    op, terms = _setup(model)
    for name, k, _, (d1, s1, d2, s2) in _check_elements(
        model, model.mesh, op, terms, bare=False
    ):
        assert abs(d1) <= IDENTITY * s1, (name, k)
        assert abs(d2) <= IDENTITY * s2, (name, k)


@pytest.mark.parametrize(
    "builder", [_fields_model, _blend_model], ids=["fields", "blend"]
)
def test_the_bare_integrand_misses_the_layer_and_only_the_layer(tmp_path, builder):
    model = builder(tmp_path)
    op, terms = _setup(model)
    for name, k, in_layer, (d1, s1, d2, s2) in _check_elements(
        model, model.mesh, op, terms, bare=True
    ):
        if in_layer:
            assert abs(d1) > DIFFERS * s1, (name, k)
            assert abs(d2) > DIFFERS * s2, (name, k)
        else:
            assert abs(d1) <= IDENTITY * s1, (name, k)
            assert abs(d2) <= IDENTITY * s2, (name, k)


def test_the_law_pass_contracts_the_stretched_form(tmp_path):
    mesh = gfem.Mesh.from_gmsh(
        pml_cases.box(tmp_path / "box.msh", ("+x", "-y"), cells=4)
    )
    model = gfem.Model(
        mesh,
        materials={"air": AIR, "pml": gfem.Material(eps_r=LAW)},
        pml=gfem.PML("pml", target_reflection=1e-4),
    )
    op, terms = _setup(model)
    left, right = _vectors(op, 3), _vectors(op, 4)
    laws = [t for t in terms if t.law is not None]
    assert laws
    for term in laws:
        pair = _pair(model, op, term, left, right)
        got = sensitivity._law_integral(op.built, term, INTEGRANDS[term.kind], pair)
        piece = next(p for p in op.pieces if p.name == term.name)
        u, v = op.space.TnT()
        form = ngs.BilinearForm(op.space)
        form += piece.integrand(u, v)
        form.Assemble()
        want, scale = _contract(form, left, right)
        assert abs(got - want) <= IDENTITY * scale
