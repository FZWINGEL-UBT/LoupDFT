"""Ionic fields, Hartree and exchange-correlation potentials on the density sphere (reference side).

Fields on the sphere are arrays f[g] indexed like the Miller list `miller` (n, 3); real-space fields are
flat arrays over the FFT box in C order. Transforms use NumPy FFTs.
"""

from __future__ import annotations

import numpy as np

from . import basis as rb
from . import xc as rxc


def box_index(miller, dims):
    n1, n2, n3 = dims
    return ((miller[:, 0] % n1) * n2 + (miller[:, 1] % n2)) * n3 + (miller[:, 2] % n3)


def to_grid(miller, fg, dims):
    """f(r) = sum_G f(G) exp(i G.r) on the box (complex, flat)."""
    box = np.zeros(int(np.prod(dims)), dtype=complex)
    box[box_index(miller, dims)] = fg
    return (np.fft.ifftn(box.reshape(dims)) * np.prod(dims)).ravel()


def from_grid(fr, miller, dims):
    """f(G) = (1/N) sum_r f(r) exp(-i G.r) at the sphere's G."""
    return (np.fft.fftn(np.asarray(fr).reshape(dims)) / np.prod(dims)).ravel()[box_index(miller, dims)]


def structure_factor(miller, frac_atoms):
    """S(G) = sum_a exp(-i G.r_a) for the given atoms."""
    return np.exp(-2j * np.pi * miller @ np.asarray(frac_atoms).T).sum(1)


def _per_shell(q, f):
    """Evaluate f at each distinct |G| once."""
    key = np.round(q, 13)
    uniq, inv = np.unique(key, return_inverse=True)
    return np.array([f(x) for x in uniq])[inv]


def ionic_fields(cell, miller, upfs, atom_species, frac):
    """(V_loc(G), rho_core(G), rho_atom(G)) on the sphere."""
    cell = np.asarray(cell)
    vol = abs(np.linalg.det(cell))
    q = np.linalg.norm(miller @ rb.reciprocal(cell), axis=1)
    vloc = np.zeros(len(miller), complex)
    core = np.zeros(len(miller), complex)
    atom = np.zeros(len(miller), complex)
    atom_species = np.asarray(atom_species)
    for s, u in enumerate(upfs):
        sf = structure_factor(miller, np.asarray(frac)[atom_species == s])
        vloc += sf * _per_shell(q, lambda x: rb.vloc_of_q(u, x, vol))
        core += sf * _per_shell(q, lambda x: rb.rho_core_of_q(u, x, vol))
        atom += sf * _per_shell(q, lambda x: rb.rho_atom_of_q(u, x, vol))
    return vloc, core, atom


def hartree(cell, miller, rho_g):
    """(V_H(G), E_H)."""
    cell = np.asarray(cell)
    vol = abs(np.linalg.det(cell))
    g2 = ((miller @ rb.reciprocal(cell)) ** 2).sum(1)
    k = np.where(g2 > 1e-14, 4 * np.pi / np.where(g2 > 1e-14, g2, 1.0), 0.0)
    return rho_g * k, 0.5 * vol * float(np.sum(k * np.abs(rho_g) ** 2))


def xc(func, cell, miller, dims, rho, rho_core=None, tau=None):
    """(E_xc, v_xc[nspin, nfft]) for valence spin densities rho[nspin, nfft] (real space).

    Meta-GGA functionals take the kinetic energy densities tau[nspin, nfft] and return
    (E_xc, v_xc, v_tau[nspin, nfft]).
    """
    cell = np.asarray(cell)
    vol = abs(np.linalg.det(cell))
    n = int(np.prod(dims))
    rho = np.asarray(rho, float).reshape(-1, n)
    nspin = rho.shape[0]
    G = miller @ rb.reciprocal(cell)
    tot = rho + (0.0 if rho_core is None else np.asarray(rho_core) / nspin)
    mgga = func in rxc.MGGA
    gga = func in ("pbe", "pbe_qe") or mgga
    grads = []
    for s in range(nspin):
        fg = from_grid(tot[s], miller, dims)
        grads.append(np.array([to_grid(miller, 1j * G[:, a] * fg, dims).real for a in range(3)]) if gga
                     else np.zeros((3, n)))
    if nspin == 1:
        ra = rb_ = 0.5 * tot[0]
        ga = gb = 0.5 * grads[0]
    else:
        ra, rb_ = tot[0], tot[1]
        ga, gb = grads[0], grads[1]
    saa, sab, sbb = (ga * ga).sum(0), (ga * gb).sum(0), (gb * gb).sum(0)
    if mgga:
        tau = np.asarray(tau, float).reshape(-1, n)
        ta, tb = (0.5 * tau[0], 0.5 * tau[0]) if nspin == 1 else (tau[0], tau[1])
        e, vra, vrb, vsaa, vsab, vsbb, vta, vtb = rxc.evaluate_mgga(func, ra, rb_, saa, sab, sbb, ta, tb)
    else:
        with np.errstate(all="ignore"):
            e, vra, vrb, vsaa, vsab, vsbb = rxc.evaluate(func, ra, rb_, saa, sab, sbb, polarised=nspin == 2)
    exc = float(e.sum()) * vol / n
    v = [vra] if nspin == 1 else [vra, vrb]
    if gga:
        hs = [2 * vsaa * ga + vsab * gb] if nspin == 1 else [2 * vsaa * ga + vsab * gb, 2 * vsbb * gb + vsab * ga]
        for s in range(nspin):
            div_g = sum(1j * G[:, a] * from_grid(hs[s][a], miller, dims) for a in range(3))
            v[s] = v[s] - to_grid(miller, div_g, dims).real
    if mgga:
        return exc, np.array(v), np.array([vta] if nspin == 1 else [vta, vtb])
    return exc, np.array(v)


def potential(func, cell, miller, dims, rho, vloc_g, rho_core=None, tau=None):
    """(veff[nspin, nfft], energies) of valence spin densities rho[nspin, nfft]; with tau (meta-GGA):
    (veff, vtau, energies)."""
    cell = np.asarray(cell)
    vol = abs(np.linalg.det(cell))
    n = int(np.prod(dims))
    rho = np.asarray(rho, float).reshape(-1, n)
    rho_g = from_grid(rho.sum(0), miller, dims)
    vh_g, eh = hartree(cell, miller, rho_g)
    eloc = vol * float(np.sum((np.conj(rho_g) * vloc_g).real))
    vhl = to_grid(miller, vh_g + vloc_g, dims).real
    if tau is not None:
        exc, vxc, vtau = xc(func, cell, miller, dims, rho, rho_core, tau)
    else:
        exc, vxc = xc(func, cell, miller, dims, rho, rho_core)
    veff = vxc + vhl[None, :]
    en = dict(hartree=eh, xc=exc, local=eloc, veff_rho=float((veff * rho).sum()) * vol / n)
    return (veff, vtau, en) if tau is not None else (veff, en)
