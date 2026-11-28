"""Gate G2 (Hartree and local pseudopotential on a frozen density) and the grid part of G3 (XC potential)."""

import numpy as np
import pytest

from loupdft.pyref import fields as rf
from loupdft.pyref.upf import read_upf
from loupdft.system import System

import util


def hermitian_field(miller, rng, decay=0.5):
    """Random f(G) with f(-G) = conj(f(G)), so f(r) is real."""
    lookup = {tuple(m): i for i, m in enumerate(miller)}
    f = np.zeros(len(miller), complex)
    for i, m in enumerate(miller):
        j = lookup[tuple(-m)]
        if j < i:
            f[i] = np.conj(f[j])
        elif j == i:
            f[i] = rng.standard_normal()
        else:
            f[i] = rng.standard_normal() + 1j * rng.standard_normal()
    return f * np.exp(-decay * np.abs(miller).sum(1))


def test_sphere_grid_transforms_gradient_and_divergence_match_numpy():
    st = util.triclinic_sio()
    with System(ecut=7.0, **st) as s:
        rng = np.random.default_rng(3)
        miller = s.array("rho_miller", np.int32, (s.ng, 3)).astype(int)
        dims, n, ng = s.fft_dims, s.nfft, s.ng
        fg = hermitian_field(miller, rng)
        fr = s.op("g_to_r", fg, np.float64, (n,))
        ref = rf.to_grid(miller, fg, dims)
        assert np.abs(ref.imag).max() < 1e-12
        assert np.abs(fr - ref.real).max() < 1e-12 * np.abs(ref).max()
        back = s.op("r_to_g", fr, np.complex128, (ng,))
        assert np.abs(back - fg).max() < 1e-13
        from loupdft.pyref.basis import reciprocal
        G = miller @ reciprocal(st["cell"])
        grad = s.op("grad", fg, np.float64, (3, n))
        for a in range(3):
            assert np.abs(grad[a] - rf.to_grid(miller, 1j * G[:, a] * fg, dims).real).max() < 1e-11
        h = rng.standard_normal((3, n))
        div = s.op("div", h, np.complex128, (ng,))
        ref_div = sum(1j * G[:, a] * rf.from_grid(h[a], miller, dims) for a in range(3))
        assert np.abs(div - ref_div).max() < 1e-12


@pytest.mark.parametrize("structure", ["lif", "triclinic_sio"])
def test_ionic_fields_match_the_reference(structure):
    st = getattr(util, structure)()
    with System(ecut=9.0, **st) as s:
        miller = s.array("rho_miller", np.int32, (s.ng, 3)).astype(int)
        upfs = [read_upf(p) for p in st["species"]]
        vloc, core, atom = rf.ionic_fields(st["cell"], miller, upfs, st["atom_species"], st["frac"])
        for name, ref in (("vloc_g", vloc), ("rho_core_g", core), ("rho_atom_g", atom)):
            got = s.array(name, np.complex128, (s.ng,))
            assert np.abs(got - ref).max() < 1e-11 * max(1.0, np.abs(ref).max()), name
        # the atomic densities integrate to the valence charge
        nel = sum(upfs[i].zval for i in st["atom_species"])
        # (PP_RHOATOM is normalised to the generation configuration, within a percent of the valence charge)
        assert abs(atom[0].real * s.get_d("volume") - nel) < 1e-2 * nel
        assert s.get_d("nelec") == nel


def test_hartree_potential_and_energy_match_the_reference():
    st = util.triclinic_sio()
    with System(ecut=8.0, **st) as s:
        rng = np.random.default_rng(5)
        miller = s.array("rho_miller", np.int32, (s.ng, 3)).astype(int)
        rho_g = hermitian_field(miller, rng)
        out = s.op("hartree", rho_g, np.float64, (2 * s.ng + 1,))
        vh = out[:-1].view(np.complex128)
        vh_ref, eh_ref = rf.hartree(st["cell"], miller, rho_g)
        assert np.abs(vh - vh_ref).max() < 1e-12 * np.abs(vh_ref).max()
        assert abs(out[-1] - eh_ref) < 1e-12 * eh_ref


def model_density(s, st, rng, nspin, wiggle=0.05, polarisation=0.3):
    """A positive density: the atomic superposition, modulated, split between the spin channels."""
    miller = s.array("rho_miller", np.int32, (s.ng, 3)).astype(int)
    atom_g = s.array("rho_atom_g", np.complex128, (s.ng,))
    base = rf.to_grid(miller, atom_g, s.fft_dims).real
    mod = rf.to_grid(miller, hermitian_field(miller, rng, decay=1.0), s.fft_dims).real
    mod /= np.abs(mod).max()
    rho = np.abs(base) * (1 + wiggle * mod) + 1e-4
    rho_g = rf.from_grid(rho, miller, s.fft_dims)  # keep it on the sphere, as an SCF density is
    rho = np.abs(rf.to_grid(miller, rho_g, s.fft_dims).real) + 1e-6
    # keep valence + core positive: the Fourier-truncated core charge rings below zero at low cutoffs,
    # and the XC potential of a vanishing spin density is not defined
    core = s.array("rho_core_r", np.float64, (s.nfft,))
    rho = rho + 2.0 * np.maximum(0.0, -core)
    if nspin == 1:
        return miller, rho[None, :]
    mod2 = rf.to_grid(miller, hermitian_field(miller, rng, decay=1.0), s.fft_dims).real
    z = polarisation * mod2 / np.abs(mod2).max()
    return miller, np.array([0.5 * rho * (1 + z), 0.5 * rho * (1 - z)])


@pytest.mark.parametrize("xc", ["lda_pz", "lda_pw", "pbe"])
@pytest.mark.parametrize("nspin", [1, 2])
@pytest.mark.parametrize("structure", ["lif", "triclinic_sio"])
def test_effective_potential_and_energies_match_the_reference(structure, nspin, xc):
    st = getattr(util, structure)()
    with System(ecut=8.0, xc=xc, nspin=nspin, **st) as s:
        rng = np.random.default_rng(17)
        miller, rho = model_density(s, st, rng, nspin)
        veff, en = s.potential(rho)
        vloc_g = s.array("vloc_g", np.complex128, (s.ng,))
        core = s.array("rho_core_r", np.float64, (s.nfft,))
        has_core = any(read_upf(p).nlcc for p in st["species"])
        veff_ref, en_ref = rf.potential(xc, st["cell"], miller, s.fft_dims, rho, vloc_g, core if has_core else None)
        for k in en_ref:
            assert abs(en[k] - en_ref[k]) < 1e-11 * max(1.0, abs(en_ref[k])), k
        assert np.abs(veff - veff_ref).max() < 1e-9 * np.abs(veff_ref).max()


@pytest.mark.parametrize("xc", ["lda_pw", "pbe"])
@pytest.mark.parametrize("nspin", [1, 2])
def test_the_xc_potential_is_the_functional_derivative_of_the_energy(nspin, xc):
    """E[rho + h d] - E[rho - h d] = 2 h integral(v d) for a sphere-limited perturbation d."""
    st = util.lif()
    with System(ecut=8.0, xc=xc, nspin=nspin, **st) as s:
        rng = np.random.default_rng(23)
        miller, rho = model_density(s, st, rng, nspin)
        dvol = s.get_d("volume") / s.nfft
        d = np.array([rf.to_grid(miller, hermitian_field(miller, rng, decay=0.8), s.fft_dims).real
                      for _ in range(nspin)])
        d *= 0.02 * rho.min() / np.abs(d).max()
        veff, en = s.potential(rho)
        h = 1e-3
        _, ep = s.potential(rho + h * d)
        _, em = s.potential(rho - h * d)
        total = lambda e: e["hartree"] + e["xc"] + e["local"]
        fd = (total(ep) - total(em)) / (2 * h)
        an = float((veff * d).sum()) * dvol
        assert abs(fd - an) < 1e-8 * max(1.0, abs(an)), (fd, an)
