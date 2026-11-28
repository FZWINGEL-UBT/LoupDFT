"""Explicit dense plane-wave Hamiltonian (reference side).

For one k-point the basis is the sphere of Miller indices `miller` (n, 3); operators are (n, n) matrices.
"""

from __future__ import annotations

import numpy as np

from . import basis as rb


def projectors(cell, kfrac, miller, upfs, atom_species, frac):
    """(B[npw, nproj], D[nproj, nproj]) with V_nl = B D B^H.

    B[G, (a, b, m)] = 4 pi / sqrt(Omega) (-i)^l beta_b(|k+G|) Y_lm(k+G) exp(-i (k+G).r_a).
    """
    cell = np.asarray(cell)
    vol = abs(np.linalg.det(cell))
    q = (miller + np.asarray(kfrac)) @ rb.reciprocal(cell)
    qn = np.linalg.norm(q, axis=1)
    cols, blocks = [], []
    for a, s in enumerate(atom_species):
        u = upfs[s]
        phase = np.exp(-1j * q @ (np.asarray(frac[a]) @ cell))
        start = len(cols)
        index = []
        for b, l in enumerate(u.beta_l):
            rad = np.array([rb.beta_radial(u, b, x) for x in qn])
            ylm = rb.real_ylm(l, q)
            if l > 0:
                ylm[qn < 1e-10] = 0.0
            for m in range(2 * l + 1):
                cols.append(4 * np.pi / np.sqrt(vol) * (-1j) ** l * rad * ylm[:, m] * phase)
                index.append((b, l, m))
        d = np.zeros((len(index), len(index)))
        for i, (b, l, m) in enumerate(index):
            for j, (b2, l2, m2) in enumerate(index):
                if l == l2 and m == m2:
                    d[i, j] = u.dij[b, b2]
        blocks.append((start, d))
    B = np.array(cols).T if cols else np.zeros((len(miller), 0), complex)
    D = np.zeros((B.shape[1], B.shape[1]))
    for start, d in blocks:
        D[start:start + len(d), start:start + len(d)] = d
    return B, D


def local_matrix(miller, dims, v_r):
    """<G|V|G'> = V(G - G') for a real-space potential v_r on the box."""
    vg = np.fft.fftn(np.asarray(v_r).reshape(dims)) / np.prod(dims)
    d = miller[:, None, :] - miller[None, :, :]
    return vg[d[..., 0] % dims[0], d[..., 1] % dims[1], d[..., 2] % dims[2]]


def dense_h(cell, kfrac, miller, dims, v_r, upfs, atom_species, frac):
    """T + V_loc + V_nl as a dense Hermitian matrix."""
    q = (miller + np.asarray(kfrac)) @ rb.reciprocal(np.asarray(cell))
    h = np.diag(0.5 * (q * q).sum(1)).astype(complex)
    h += local_matrix(miller, dims, v_r)
    B, D = projectors(cell, kfrac, miller, upfs, atom_species, frac)
    if B.shape[1]:
        h += B @ D @ B.conj().T
    return h


def to_real(miller, c, dims):
    """sum_G c(G) exp(i G.r) on the box (flat, complex)."""
    box = np.zeros(dims, complex)
    box[miller[:, 0] % dims[0], miller[:, 1] % dims[1], miller[:, 2] % dims[2]] = c
    return (np.fft.ifftn(box) * np.prod(dims)).ravel()


def density(cell, dims, spheres, coeffs, weights):
    """rho(r) = (1/Omega) sum_k sum_n weights[k][n] |psi_nk(r)|^2 for one spin channel.

    spheres[k]: Miller indices; coeffs[k]: (nband, npw); weights[k]: (nband,) = w_k f_nk.
    """
    vol = abs(np.linalg.det(np.asarray(cell)))
    rho = np.zeros(int(np.prod(dims)))
    for m, c, w in zip(spheres, coeffs, weights):
        for n in range(len(c)):
            rho += w[n] * np.abs(to_real(m, c[n], dims)) ** 2
    return rho / vol
