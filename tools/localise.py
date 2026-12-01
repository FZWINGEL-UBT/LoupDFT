"""How small a localised representation of the occupied states of a large gapped cell can be (the plan's
open speed item "a localised representation for large gapped cells"): a measurement, not a solver.

For a converged Gamma-point cell (complex wavefunctions, real_gamma = 0) the occupied bands are rotated
into localised orbitals by SCDM (Damle, Lin and Ying 2015: QR with column pivoting of the occupied
projector's rows; the orbitals Phi = Psi U with U the polar factor of the pivoted columns, an orthonormal
rotation of the same subspace). Each orbital is then cut to a sphere of radius R about its centre (periodic
images), and the density and the kinetic energy density of the cut orbitals compared with the exact ones:

  drho = int |rho_R - rho| / N_e,   dtau = int |tau_R - tau| / int tau,   points = mean sphere volume / cell.

`points` is the fraction of the cell an orbital holds, so the memory and the cost of products with a local
operator scale by points * N_occ instead of N_occ in the cell. A workstation job for the large cells.

    python tools/localise.py [--case si|lif] [--reps 2 3 4] [--radii 4 6 8 10]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import util  # noqa: E402
from loupdft.system import System  # noqa: E402


def cubic(kind: str, reps: int):
    """Conventional cubic cells: diamond Si (8 atoms) or rock-salt LiF (8 atoms), reps^3 of them."""
    if kind == "si":
        a = 10.26
        base = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
        frac = np.concatenate([base, base + 0.25])
        species, sp = [util.upf("Si")], [0] * 8
    else:
        a = 7.6
        base = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
        frac = np.concatenate([base, base + np.array([.5, 0, 0])])
        species, sp = [util.upf("Li"), util.upf("F")], [0] * 4 + [1] * 4
    shifts = np.array([[i, j, k] for i in range(reps) for j in range(reps) for k in range(reps)])
    frac = np.concatenate([(frac + t) / reps for t in shifts]) % 1.0
    return dict(cell=np.eye(3) * a * reps, species=species, atom_species=sp * len(shifts), frac=frac)


def orbitals_real_space(s: System, nocc: int):
    """The occupied bands on the wavefunction sphere's own box (no aliasing of psi): [nocc, n1, n2, n3]."""
    npw_pad = s.get_i("npw_pad")
    nb = s.get_i("nbands")
    psi = s.array("psi", np.complex128, (nb, npw_pad))
    m = s.array("sphere_miller", np.int32, (s.npw(0), 3)).astype(int)
    npw = m.shape[0]
    dims = tuple(int(2 * np.abs(m[:, d]).max() + 2) for d in range(3))
    box = np.zeros((nocc,) + dims, dtype=np.complex128)
    box[:, m[:, 0] % dims[0], m[:, 1] % dims[1], m[:, 2] % dims[2]] = psi[:nocc, :npw]
    return np.fft.ifftn(box, axes=(1, 2, 3)) * np.sqrt(np.prod(dims)), m, dims


def scdm(phi: np.ndarray):
    """Localised orthonormal orbitals of the span of phi [nocc, npts] (SCDM)."""
    _, _, piv = scipy.linalg.qr(phi.conj(), mode="economic", pivoting=True, check_finite=False)
    c = phi[:, piv[: phi.shape[0]]].conj()  # [nocc, nocc]
    u, _, vh = np.linalg.svd(c)
    return (u @ vh).T @ phi  # rows: Phi_j = sum_i U_ij psi_i


def tau_of(orb: np.ndarray, cell: np.ndarray, dims):
    """sum_j 1/2 |grad orb_j|^2 [n1, n2, n3] (spectral gradients on the box)."""
    b = 2 * np.pi * np.linalg.inv(cell).T
    g = [np.fft.fftfreq(n, 1.0 / n) for n in dims]
    G = np.stack(np.meshgrid(*g, indexing="ij"), axis=-1) @ b  # [n1, n2, n3, 3]
    t = np.zeros(dims)
    for o in orb:
        og = np.fft.fftn(o)
        for d in range(3):
            t += 0.5 * np.abs(np.fft.ifftn(1j * G[..., d] * og)) ** 2
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="si")
    ap.add_argument("--reps", type=int, nargs="*", default=[2, 3])
    ap.add_argument("--radii", type=float, nargs="*", default=[4.0, 6.0, 8.0, 10.0, 12.0])
    ap.add_argument("--ecut", type=float, default=None)
    a = ap.parse_args()
    ecut = a.ecut or (12.0 if a.case == "si" else 25.0)
    for reps in a.reps:
        st = cubic(a.case, reps)
        nat = len(st["atom_species"])
        t0 = time.perf_counter()
        with System(ecut=ecut, xc="pbe", kmesh=(1, 1, 1), real_gamma=0, symmetry=False, **st) as s:
            r = s.scf(scf_etol=1e-9, scf_rtol=1e-8, scf_max_iter=100)
            nelec = float(np.sum(r["occupations"]))
            nocc = int(round(nelec / 2))
            psi_r, _, dims = orbitals_real_space(s, nocc)
        t_scf = time.perf_counter() - t0
        cell = np.asarray(st["cell"], dtype=float)
        vol = abs(np.linalg.det(cell))
        npts = int(np.prod(dims))
        dv = vol / npts
        flat = psi_r.reshape(nocc, npts)  # orthonormal rows (sum over the box points)
        t1 = time.perf_counter()
        loc = scdm(flat)
        t_scdm = time.perf_counter() - t1
        rho = 2.0 * np.sum(np.abs(loc) ** 2, axis=0) / dv
        orb = (loc / np.sqrt(dv)).reshape((nocc,) + dims)
        tau = 2.0 * tau_of(orb, cell, dims)
        # centres (periodic mean of |Phi|^2) and distances of the box points from them (minimum image)
        f = [np.arange(n) / n for n in dims]
        F = np.stack(np.meshgrid(*f, indexing="ij"), axis=-1).reshape(-1, 3)
        w = np.abs(loc) ** 2
        ang = np.exp(2j * np.pi * F)  # [npts, 3]
        cen = (np.angle(w @ ang) / (2 * np.pi)) % 1.0  # [nocc, 3]
        print(f"{a.case} {nat} atoms  ecut {ecut}  box {dims}  nocc {nocc}  scf {t_scf:.1f} s  scdm {t_scdm:.1f} s"
              f"  E {r['energy']:.8f}  gap {r['gap'] * 27.211386:.2f} eV", flush=True)
        for R in a.radii:
            rho_r = np.zeros(npts)
            cut = np.zeros((nocc, npts), dtype=np.complex128)
            frac_pts = 0.0
            for j in range(nocc):
                d = F - cen[j]
                d -= np.round(d)
                dist = np.linalg.norm(d @ cell, axis=1)
                mask = dist <= R
                cut[j, mask] = loc[j, mask]
                frac_pts += mask.mean()
            rho_r = 2.0 * np.sum(np.abs(cut) ** 2, axis=0) / dv
            tau_r = 2.0 * tau_of((cut / np.sqrt(dv)).reshape((nocc,) + dims), cell, dims)
            drho = np.sum(np.abs(rho_r - rho)) * dv / nelec
            dtau = np.sum(np.abs(tau_r - tau)) / np.sum(tau)
            norm_lost = 1.0 - np.sum(np.abs(cut) ** 2) / nocc
            print(f"  R {R:5.1f} Bohr  points/orbital {frac_pts / nocc:6.3f} of the cell  drho {drho:.2e}"
                  f"  dtau {dtau:.2e}  norm lost {norm_lost:.2e}", flush=True)


if __name__ == "__main__":
    main()
