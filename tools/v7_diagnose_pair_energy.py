"""Quick physics diagnostic for TenXC v7 pair-breaking (ALKBDE10 / G21EA) and SIE4x4.

Measures exact decomposition (E_x_sr, E_x_hf, E_c_r2SCAN_full, E_c_sr_v7, E_c_dyson, E_c_mr_os)
across:
  - (a_sr, omega_x) exchange settings
  - sigma2 in [4.0, 16.0, 36.0, 64.0]
  - omega_hi in [1.50, 2.00, 1e6]
on 4 diagnostic reactions:
  1. ALKBDE10: HF -> H + F          (ref 142.10, breaks 1 OS pair)
  2. ALKBDE10: BeF -> Be + F        (ref 138.70, preserves OS pairs)
  3. G21EA:    P -> P-              (ref  17.30, forms 1 OS pair in 3p)
  4. SIE4x4:   He2+(1.75) -> He+He+ (ref -16.90, 3e SIE)
"""
from __future__ import annotations

import os
import sys
import numpy as np
from pyscf import gto
from pyscf.data import elements

from loupdft.tenxc import imaginary_freq_quadrature, num_core_orbitals
from loupdft.tenxc_v7 import TenXCV7, _vxc_v7_rks, _vxc_v7_uks, _v7_corr_rks, _v7_corr_uks

KCAL = 627.5094740631
ROOT = sys.argv[1]


def load_mol(sub: str, name: str, basis: str):
    d = os.path.join(ROOT, sub, name)
    chrg = int(open(os.path.join(d, ".CHRG")).read().strip()) if os.path.exists(os.path.join(d, ".CHRG")) else 0
    raw = open(os.path.join(d, "struc.xyz")).readlines()
    nat = int(raw[0].strip())
    atom_lines = [l.strip() for l in raw[2 : 2 + nat] if l.strip()]
    atoms = "\n".join(atom_lines)
    if os.path.exists(os.path.join(d, ".UHF")):
        uhf = int(open(os.path.join(d, ".UHF")).read().strip())
    else:
        uhf = (sum(elements.charge(l.split()[0]) for l in atom_lines) - chrg) % 2
    return gto.M(atom=atoms, basis=basis, charge=chrg, spin=uhf, max_memory=32000, verbose=0)


def eval_diag(mol, a_sr, omega_x, omega_lo=0.45):
    tx = TenXCV7(
        mol, a_sr=a_sr, omega_x=omega_x, omega_lo=omega_lo, omega_hi=1.50,
        c_mr_os=0.65, sigma2=4.0, grid_level=2, dyson_grid_level=0, nomega=20,
        frozen_core=True, lr_compress=1e-6, conv_tol=1e-8, max_cycle=80, ozaki_slices=-1,
    )
    try:
        r = tx.kernel()
        # Separate full r2SCAN c, sr_v7(cmr=0) c, sr_v7(cmr=0.65) c, and MR_OS over (sigma2, omega_hi)
        if not tx.unrestricted:
            nocc = mol.nelectron // 2
            co = r.mo_coeff[:, :nocc]
            x_col = np.sqrt(2.0) * co
            _, ex_sr, _ = _vxc_v7_rks(tx.fit_j, x_col, x_scale=1.0 - a_sr, c_scale=0.0, omega_x=omega_x, omega_lo=omega_lo, omega_hi=1.5, c_mr_os=0.65)
            _, ec_full, _ = _vxc_v7_rks(tx.fit_j, x_col, x_scale=0.0, c_scale=1.0, omega_x=omega_x, omega_lo=0.0, omega_hi=0.0, c_mr_os=0.0)
            _, ec_nodys, _ = _vxc_v7_rks(tx.fit_j, x_col, x_scale=0.0, c_scale=1.0, omega_x=omega_x, omega_lo=omega_lo, omega_hi=1.5, c_mr_os=0.0)
            ec_v7 = r.e_xc_sr - ex_sr
            ncore = min(num_core_orbitals(mol), max(0, nocc - 1))
            cv = r.mo_coeff[:, nocc:]
            eo, ev = r.mo_energy[ncore:nocc], r.mo_energy[nocc:]
            om, wt = imaginary_freq_quadrature(4, 0.1, 20.0)
            mr = {}
            for s2 in [4.0, 16.0, 36.0, 64.0]:
                for ohi in [1.50, 2.00, 1e6]:
                    if eo.size and ev.size:
                        c = _v7_corr_rks(tx.fit_j, co, ncore, cv, eo, ev, tx._dyson_pts[:32],
                                         omega_lo, ohi, s2, om[:1], wt[:1], ozaki_slices=-1)
                        mr[(s2, ohi)] = c["ec_mr_os"]
                    else:
                        mr[(s2, ohi)] = 0.0
        else:
            na, nb = mol.nelec
            coa, cob = r.mo_coeff[0][:, :na], r.mo_coeff[1][:, :nb]
            _, _, ex_sr, _ = _vxc_v7_uks(tx.fit_j, coa, cob, x_scale=1.0 - a_sr, c_scale=0.0, omega_x=omega_x, omega_lo=omega_lo, omega_hi=1.5, c_mr_os=0.65)
            _, _, ec_full, _ = _vxc_v7_uks(tx.fit_j, coa, cob, x_scale=0.0, c_scale=1.0, omega_x=omega_x, omega_lo=0.0, omega_hi=0.0, c_mr_os=0.0)
            _, _, ec_nodys, _ = _vxc_v7_uks(tx.fit_j, coa, cob, x_scale=0.0, c_scale=1.0, omega_x=omega_x, omega_lo=omega_lo, omega_hi=1.5, c_mr_os=0.0)
            ec_v7 = r.e_xc_sr - ex_sr
            nc = num_core_orbitals(mol)
            nca = min(nc, max(0, na - 1)) if na > 0 else 0
            ncb = min(nc, max(0, nb - 1)) if nb > 0 else 0
            cva, cvb = r.mo_coeff[0][:, na:], r.mo_coeff[1][:, nb:]
            eoa, eva = r.mo_energy[0][nca:na], r.mo_energy[0][na:]
            eob, evb = r.mo_energy[1][ncb:nb], r.mo_energy[1][nb:]
            om, wt = imaginary_freq_quadrature(4, 0.1, 20.0)
            mr = {}
            for s2 in [4.0, 16.0, 36.0, 64.0]:
                for ohi in [1.50, 2.00, 1e6]:
                    if eoa.size and eva.size and eob.size and evb.size:
                        c = _v7_corr_uks(tx.fit_j, coa, nca, cva, eoa, eva, cob, ncb, cvb, eob, evb,
                                         tx._dyson_pts[:32], omega_lo, ohi, s2, om[:1], wt[:1], ozaki_slices=-1)
                        mr[(s2, ohi)] = c["ec_mr_os"]
                    else:
                        mr[(s2, ohi)] = 0.0
        return dict(
            e_no_c=r.e_scf - ec_v7,
            ec_full=ec_full,
            ec_nodys=ec_nodys,
            ec_v7=ec_v7,
            e_dyson=r.e_c_dyson,
            mr=mr,
        )
    finally:
        tx.close()


RXNS = [
    ("HF->H+F", "ALKBDE10", "def2-tzvp", [("hf", -1), ("h", 1), ("f", 1)], 142.10),
    ("BeF->Be+F", "ALKBDE10", "def2-tzvp", [("bef", -1), ("be", 1), ("f", 1)], 138.70),
    ("P->P-", "G21EA", "def2-tzvpd", [("EA_p", 1), ("EA_p-", -1)], 17.30),
    ("F->F-", "G21EA", "def2-tzvpd", [("EA_f", 1), ("EA_f-", -1)], 78.40),
    ("He2+(1.75)", "SIE4x4", "def2-tzvp", [("he", 1), ("he+", 1), ("he2+_1.75", -1)], 20.41),
]

for a_sr, omega_x in [(0.25, 0.38), (0.50, 0.42)]:
    print(f"\n==================== a_sr={a_sr}, omega_x={omega_x} ====================")
    cache = {}
    for _, sub, basis, terms, _ in RXNS:
        for sp, _ in terms:
            if (sub, sp) not in cache:
                cache[(sub, sp)] = eval_diag(load_mol(sub, sp, basis), a_sr, omega_x)
    for name, sub, _, terms, ref in RXNS:
        def sm(k): return sum(c * cache[(sub, sp)][k] for sp, c in terms) * KCAL
        e_no_c = sm("e_no_c")
        ec_full = sm("ec_full")
        ec_nodys = sm("ec_nodys")
        ec_v7 = sm("ec_v7")
        edys = sm("e_dyson")
        print(f"\n[{name:12s}] Ref={ref:7.2f}")
        print(f"  dE_no_c={e_no_c:+7.2f}  dEc_r2SCAN_full={ec_full:+7.2f} (=> full-r2SCAN err={e_no_c+ec_full-ref:+6.2f})")
        print(f"  dEc_sr(cmr=0)={ec_nodys:+7.2f}  dEc_sr(cmr=0.65)={ec_v7:+7.2f}  dE_dyson={edys:+7.2f}")
        print(f"  => pure Dyson(cmr=0)={e_no_c+ec_nodys+edys:7.2f} (err={e_no_c+ec_nodys+edys-ref:+6.2f})")
        print(f"  => Subtractive loss (ec_v7 - ec_nodys) = {ec_v7 - ec_nodys:+7.2f} kcal/mol (removed from r2SCAN!)")
        for s2 in [4.0, 16.0, 36.0, 64.0]:
            vals = []
            for ohi in [1.50, 2.00, 1e6]:
                dmr = sum(c * cache[(sub, sp)]["mr"][(s2, ohi)] for sp, c in terms) * KCAL
                vals.append(f"hi={('inf' if ohi>1e5 else f'{ohi:.1f}')}: dMR={dmr:+6.2f} (0.65*dMR={0.65*dmr:+6.2f})")
            print(f"  s2={s2:4.1f} | " + " | ".join(vals))
