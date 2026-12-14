"""Test higher Dyson range-separation omega_lo in [0.42, 0.70, 1.00, 1.30, 1.80, 2.50]
for pure Two-Range Dyson (c_mr_os = 0, ZERO MP2!) vs gentle Three-Range Dyson+MR_OS!

Checks 8 diagnostic reactions spanning SIE4x4, ALKBDE10, G21EA, DARC, and ADIM6.
"""
from __future__ import annotations

import os
import re
import sys
import time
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


def parse_ref(sub: str, idx: int):
    k = 0
    for raw in open(os.path.join(ROOT, sub, ".res")):
        l = raw.strip()
        if not l.startswith("$tmer"):
            continue
        if k == idx:
            toks = l.split()
            iw = toks.index("$w")
            return float(toks[iw + 1])
        k += 1
    raise ValueError(sub)


OM_LOS = [0.42, 0.70, 1.00, 1.30, 1.80, 2.50]

RXNS = [
    ("HF->H+F",    "ALKBDE10", "def2-tzvp",  [("hf", -1), ("h", 1), ("f", 1)], 142.10),
    ("BeO->Be+O",  "ALKBDE10", "def2-tzvp",  [("beo", -1), ("be", 1), ("o", 1)], 106.60),
    ("BeF->Be+F",  "ALKBDE10", "def2-tzvp",  [("bef", -1), ("be", 1), ("f", 1)], 138.70),
    ("MgO->Mg+O",  "ALKBDE10", "def2-tzvp",  [("mgo", -1), ("mg", 1), ("o", 1)], 62.20),
    ("F->F-",      "G21EA",    "def2-tzvpd", [("EA_f", 1), ("EA_f-", -1)], 78.40),
    ("P->P-",      "G21EA",    "def2-tzvpd", [("EA_p", 1), ("EA_p-", -1)], 17.30),
    ("He2+(1.75)", "SIE4x4",   "def2-tzvp",  [("he", 1), ("he+", 1), ("he2+_1.75", -1)], 20.41),
    ("DARC_P1",    "DARC",     "def2-tzvp",  [("ethene", -1), ("butadiene", -1), ("P1", 1)], parse_ref("DARC", 0)),
    ("ADIM6_1",    "ADIM6",    "def2-tzvp",  [("AM2", 2), ("AD2", -1)], 1.34),
]


def eval_mol(mol, a_sr, omega_x):
    tx = TenXCV7(
        mol, a_sr=a_sr, omega_x=omega_x, omega_lo=1.00, omega_hi=1.00, c_mr_os=0.0,
        sigma2=4.0, grid_level=2, dyson_grid_level=0, nomega=20, frozen_core=True,
        lr_compress=1e-6, conv_tol=1e-8, max_cycle=80, ozaki_slices=-1,
    )
    try:
        r = tx.kernel()
        res = {}
        if not tx.unrestricted:
            nocc = mol.nelectron // 2
            co, cv = r.mo_coeff[:, :nocc], r.mo_coeff[:, nocc:]
            x_col = np.sqrt(2.0) * co
            _, ex_sr, _ = _vxc_v7_rks(tx.fit_j, x_col, x_scale=1.0 - a_sr, c_scale=0.0,
                                      omega_x=omega_x, omega_lo=1.0, omega_hi=1.0, c_mr_os=0.0)
            e_no_c = r.e_scf - (r.e_xc_sr - ex_sr)
            ncore = min(num_core_orbitals(mol), max(0, nocc - 1))
            eo, ev = r.mo_energy[ncore:nocc], r.mo_energy[nocc:]
            dmin = max(1e-4, float(ev.min() - eo.max())) if eo.size and ev.size else 0.1
            dmax = max(dmin + 1.0, float(ev.max() - eo.min())) if eo.size and ev.size else 20.0
            om, wt = imaginary_freq_quadrature(20, dmin, dmax)
            for olo in OM_LOS:
                _, ec_sr, _ = _vxc_v7_rks(tx.fit_j, x_col, x_scale=0.0, c_scale=1.0,
                                          omega_x=omega_x, omega_lo=olo, omega_hi=olo, c_mr_os=0.0)
                if eo.size and ev.size:
                    c = _v7_corr_rks(tx.fit_j, co, ncore, cv, eo, ev, tx._dyson_pts,
                                     olo, 1e6, 4.0, om, wt, ozaki_slices=-1)
                    edys, edrpa, mros, xmin = c["ec_dyson"], c["ec_drpa"], c["ec_mr_os"], c["x_min"]
                else:
                    edys = edrpa = mros = xmin = 0.0
                res[olo] = dict(e_no_c=e_no_c, ec_sr=ec_sr, e_dyson=edys, e_drpa=edrpa, mr_inf=mros, x_min=xmin)
        else:
            na, nb = mol.nelec
            coa, cob = r.mo_coeff[0][:, :na], r.mo_coeff[1][:, :nb]
            cva, cvb = r.mo_coeff[0][:, na:], r.mo_coeff[1][:, nb:]
            _, _, ex_sr, _ = _vxc_v7_uks(tx.fit_j, coa, cob, x_scale=1.0 - a_sr, c_scale=0.0,
                                         omega_x=omega_x, omega_lo=1.0, omega_hi=1.0, c_mr_os=0.0)
            e_no_c = r.e_scf - (r.e_xc_sr - ex_sr)
            nc = num_core_orbitals(mol)
            nca = min(nc, max(0, na - 1)) if na > 0 else 0
            ncb = min(nc, max(0, nb - 1)) if nb > 0 else 0
            eoa, eva = r.mo_energy[0][nca:na], r.mo_energy[0][na:]
            eob, evb = r.mo_energy[1][ncb:nb], r.mo_energy[1][nb:]
            gaps_lo, gaps_hi = [], []
            if eoa.size and eva.size:
                gaps_lo.append(float(eva.min() - eoa.max())); gaps_hi.append(float(eva.max() - eoa.min()))
            if eob.size and evb.size:
                gaps_lo.append(float(evb.min() - eob.max())); gaps_hi.append(float(evb.max() - eob.min()))
            dmin = max(1e-4, min(gaps_lo)) if gaps_lo else 0.1
            dmax = max(dmin + 1.0, max(gaps_hi)) if gaps_hi else 20.0
            om, wt = imaginary_freq_quadrature(20, dmin, dmax)
            for olo in OM_LOS:
                _, _, ec_sr, _ = _vxc_v7_uks(tx.fit_j, coa, cob, x_scale=0.0, c_scale=1.0,
                                             omega_x=omega_x, omega_lo=olo, omega_hi=olo, c_mr_os=0.0)
                if gaps_lo:
                    c = _v7_corr_uks(tx.fit_j, coa, nca, cva, eoa, eva, cob, ncb, cvb, eob, evb,
                                     tx._dyson_pts, olo, 1e6, 4.0, om, wt, ozaki_slices=-1)
                    edys, edrpa, mros, xmin = c["ec_dyson"], c["ec_drpa"], c["ec_mr_os"], c["x_min"]
                else:
                    edys = edrpa = mros = xmin = 0.0
                res[olo] = dict(e_no_c=e_no_c, ec_sr=ec_sr, e_dyson=edys, e_drpa=edrpa, mr_inf=mros, x_min=xmin)
        return res
    finally:
        tx.close()


for a_sr, omega_x in [(0.25, 0.50), (0.50, 0.42)]:
    t0 = time.perf_counter()
    print(f"\n================ PURE TWO-RANGE DYSON (c_mr_os=0): a_sr={a_sr}, omega_x={omega_x} ================", flush=True)
    cache = {}
    for _, sub, basis, terms, _ in RXNS:
        for sp, _ in terms:
            if (sub, sp) not in cache:
                cache[(sub, sp)] = eval_mol(load_mol(sub, sp, basis), a_sr, omega_x)
    print(f"  computed in {time.perf_counter()-t0:.1f}s")
    hdr = " | ".join(f"{olo:6.2f}" for olo in OM_LOS)
    print(f"  {'Reaction':12s} {'Ref':>7s} | {hdr}  (Err in kcal/mol, pure Dyson c_mr=0)")
    print("  " + "-" * 80)
    maes = {olo: [] for olo in OM_LOS}
    for name, sub, _, terms, ref in RXNS:
        errs = []
        for olo in OM_LOS:
            e = sum(c * (cache[(sub, sp)][olo]["e_no_c"] + cache[(sub, sp)][olo]["ec_sr"] + cache[(sub, sp)][olo]["e_dyson"]) for sp, c in terms) * KCAL
            errs.append(e - ref)
            maes[olo].append(abs(e - ref))
        print(f"  {name:12s} {ref:7.2f} | " + " | ".join(f"{er:+6.2f}" for er in errs))
    print("  " + "-" * 80)
    print(f"  {'MAE(9 rxns)':12s} {'':>7s} | " + " | ".join(f"{np.mean(maes[olo]):6.2f}" for olo in OM_LOS))
    print("\n  Check min(x_min) across all molecules (must stay > -0.95 for pole freedom!):")
    for olo in OM_LOS:
        xm = min(cache[k][olo]["x_min"] for k in cache)
        print(f"    omega_lo={olo:4.2f}: min(x_min)={xm:+.4f}")
