"""Stage 1.0 First-Contact Molecular Falsification Canary for TenXC v7 (Rev 2.0).

Evaluates TenXC v7 natively on GPU across 5 core GMTKN55 M8 discriminators:
  - SIE4x4   (def2-tzvp,  16 rxns, 23 mols)  [v6 = 2.40 kcal/mol; v7 reject > 3.0]
  - ALKBDE10 (def2-tzvp,  10 rxns, 20 mols)  [v6 = 4.98 kcal/mol]
  - DARC     (def2-tzvp,  14 rxns, 22 mols)  [v6 = 3.03 kcal/mol]
  - ADIM6    (def2-tzvp,   6 rxns, 12 mols)  [v6 = 0.69 kcal/mol]
  - G21EA    (def2-tzvpd, 25 rxns, 50 mols)  [v6 = 5.41 kcal/mol]

Runs full self-consistent TenXCV7 at nominal (a_sr, omega_x, omega_lo=0.45, omega_hi=1.50, c_mr_os=0.65)
and also evaluates the (omega_hi in [1.2, 1.5, 1.8]) x (c_mr_os in [0.40, 0.50, 0.65, 0.75, 0.85])
response surface on the live GPU fit_j handle so we see the exact Pareto sensitivity immediately!
"""
from __future__ import annotations

import gc
import json
import os
import re
import sys
import numpy as np
from pyscf import gto
from pyscf.data import elements

from loupdft._lib import release_cached_devices
from loupdft.tenxc import imaginary_freq_quadrature, num_core_orbitals
from loupdft.tenxc_v7 import TenXCV7, _vxc_v7_rks, _vxc_v7_uks, _v7_corr_rks, _v7_corr_uks

KCAL = 627.5094740631
GMTKN_ROOT = sys.argv[1]
OUT_JSON = sys.argv[2]
A_SR = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25
OMEGA_X = float(sys.argv[4]) if len(sys.argv) > 4 else 0.38
OMEGA_LO = float(sys.argv[5]) if len(sys.argv) > 5 else 0.45

SUBSETS = [
    ("SIE4x4", "def2-tzvp"),
    ("ALKBDE10", "def2-tzvp"),
    ("DARC", "def2-tzvp"),
    ("ADIM6", "def2-tzvp"),
    ("G21EA", "def2-tzvpd"),
]
OM_HIS = [1.20, 1.50, 1.80]
C_MRS = [0.40, 0.50, 0.65, 0.75, 0.85]


def expand_braces(tok: str) -> list[str]:
    m = re.match(r"^([^{]*)\{([^}]+)\}(.*)$", tok)
    if not m:
        return [tok]
    pre, mid, post = m.groups()
    return [pre + p + post for p in mid.split(",")]


def parse_gmtkn55_subset(subset: str):
    path = os.path.join(GMTKN_ROOT, subset, ".res")
    rxns = []
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line.startswith("$tmer"):
                continue
            toks = line.split()
            ix, iw = toks.index("x"), toks.index("$w")
            sp_toks = []
            for t in toks[1:ix]:
                sp_toks.extend(expand_braces(t))
            sps = [s.split("/")[0] for s in sp_toks]
            coefs = [int(c) for c in toks[ix + 1 : iw]]
            ref = float(toks[iw + 1])
            label = toks[iw + 4] if len(toks) > iw + 4 else f"{subset}_{len(rxns)+1}"
            rxns.append((label, sps, coefs, ref))
    return rxns


def load_mol(sub: str, name: str, basis: str):
    d = os.path.join(GMTKN_ROOT, sub, name)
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


def eval_molecule(mol):
    tx = TenXCV7(
        mol,
        a_sr=A_SR,
        omega_x=OMEGA_X,
        omega_lo=OMEGA_LO,
        omega_hi=1.50,
        c_mr_os=0.65,
        sigma2=4.0,
        grid_level=2,
        dyson_grid_level=0,
        nomega=20,
        frozen_core=True,
        lr_compress=1e-6,
        conv_tol=1e-8,
        max_cycle=80,
        ozaki_slices=-1,
    )
    try:
        r = tx.kernel()
        # Base energy excluding e_c_sr (so we can evaluate exact (omega_hi, c_mr_os) surface on live fit_j!)
        # Wait: r.e_xc_sr includes BOTH (1-a_sr)*e_x_sr AND e_c_sr! Evaluate e_x_sr separately (x_scale=1-a_sr, c_scale=0).
        if not tx.unrestricted:
            nocc = mol.nelectron // 2
            co = r.mo_coeff[:, :nocc]
            x_col = np.sqrt(2.0) * co
            _, ex_sr, _ = _vxc_v7_rks(tx.fit_j, x_col, x_scale=1.0 - A_SR, c_scale=0.0,
                                      omega_x=OMEGA_X, omega_lo=OMEGA_LO, omega_hi=1.50, c_mr_os=0.65)
            e_no_csr = r.e_scf - (r.e_xc_sr - ex_sr)
            ncore = min(num_core_orbitals(mol), max(0, nocc - 1))
            cv = r.mo_coeff[:, nocc:]
            eo_act, ev = r.mo_energy[ncore:nocc], r.mo_energy[nocc:]
            dmin = max(1e-4, float(ev.min() - eo_act.max())) if eo_act.size and ev.size else 0.1
            dmax = max(dmin + 1.0, float(ev.max() - eo_act.min())) if eo_act.size and ev.size else 20.0
            om, wt = imaginary_freq_quadrature(20, dmin, dmax)

            mros_by_hi = {"1.50": r.e_c_mr_os}
            for ohi in OM_HIS:
                k_hi = f"{ohi:.2f}"
                if k_hi in mros_by_hi:
                    continue
                if eo_act.size and ev.size:
                    # Quick MR_OS at ohi (reuses fit_j; nomega=1 dummy for dyson since we already have r.e_c_dyson!)
                    c_hi = _v7_corr_rks(tx.fit_j, co, ncore, cv, eo_act, ev, tx._dyson_pts[:64],
                                        OMEGA_LO, ohi, 4.0, om[:1], wt[:1], ozaki_slices=-1)
                    mros_by_hi[k_hi] = c_hi["ec_mr_os"]
                else:
                    mros_by_hi[k_hi] = 0.0

            grid_ec = {}
            for ohi in OM_HIS:
                for cmr in C_MRS:
                    _, ec_sr, _ = _vxc_v7_rks(tx.fit_j, x_col, x_scale=0.0, c_scale=1.0,
                                              omega_x=OMEGA_X, omega_lo=OMEGA_LO, omega_hi=ohi, c_mr_os=cmr)
                    grid_ec[f"{ohi:.2f}_{cmr:.2f}"] = e_no_csr + ec_sr + r.e_c_dyson + cmr * mros_by_hi[f"{ohi:.2f}"]
        else:
            na, nb = mol.nelec
            coa, cob = r.mo_coeff[0][:, :na], r.mo_coeff[1][:, :nb]
            _, _, ex_sr, _ = _vxc_v7_uks(tx.fit_j, coa, cob, x_scale=1.0 - A_SR, c_scale=0.0,
                                         omega_x=OMEGA_X, omega_lo=OMEGA_LO, omega_hi=1.50, c_mr_os=0.65)
            e_no_csr = r.e_scf - (r.e_xc_sr - ex_sr)
            nc = num_core_orbitals(mol)
            nca = min(nc, max(0, na - 1)) if na > 0 else 0
            ncb = min(nc, max(0, nb - 1)) if nb > 0 else 0
            cva, cvb = r.mo_coeff[0][:, na:], r.mo_coeff[1][:, nb:]
            eoa, eva = r.mo_energy[0][nca:na], r.mo_energy[0][na:]
            eob, evb = r.mo_energy[1][ncb:nb], r.mo_energy[1][nb:]
            mros_by_hi = {"1.50": r.e_c_mr_os}
            for ohi in OM_HIS:
                k_hi = f"{ohi:.2f}"
                if k_hi in mros_by_hi:
                    continue
                if eoa.size and eva.size and eob.size and evb.size:
                    om, wt = imaginary_freq_quadrature(4, 0.1, 20.0)
                    c_hi = _v7_corr_uks(tx.fit_j, coa, nca, cva, eoa, eva, cob, ncb, cvb, eob, evb,
                                        tx._dyson_pts[:64], OMEGA_LO, ohi, 4.0, om[:1], wt[:1], ozaki_slices=-1)
                    mros_by_hi[k_hi] = c_hi["ec_mr_os"]
                else:
                    mros_by_hi[k_hi] = 0.0

            grid_ec = {}
            for ohi in OM_HIS:
                for cmr in C_MRS:
                    _, _, ec_sr, _ = _vxc_v7_uks(tx.fit_j, coa, cob, x_scale=0.0, c_scale=1.0,
                                                 omega_x=OMEGA_X, omega_lo=OMEGA_LO, omega_hi=ohi, c_mr_os=cmr)
                    grid_ec[f"{ohi:.2f}_{cmr:.2f}"] = e_no_csr + ec_sr + r.e_c_dyson + cmr * mros_by_hi[f"{ohi:.2f}"]

        return dict(
            converged=r.converged,
            n_iter=r.n_iter,
            e_tot=r.e_tot,
            e_scf=r.e_scf,
            e_drpa=r.e_drpa_lr,
            e_dyson=r.e_c_dyson,
            e_mr_os=r.e_c_mr_os,
            x_min=r.x_min,
            surface=grid_ec,
        )
    finally:
        tx.close()
        gc.collect()


def main():
    print(f"=== TenXC v7 Stage 1.0 Canary: a_sr={A_SR}, omega_x={OMEGA_X}, omega_lo={OMEGA_LO} ===", flush=True)
    cache = {}
    if os.path.exists(OUT_JSON):
        cache = json.load(open(OUT_JSON))

    all_rxns = {}
    for sub, basis in SUBSETS:
        rxns = parse_gmtkn55_subset(sub)
        all_rxns[sub] = rxns
        uniq = sorted({sp for _, sps, _, _ in rxns for sp in sps})
        n_todo = sum(1 for sp in uniq if f"{sub}|{sp}" not in cache)
        print(f"  [{sub:8s} {basis:10s}] {len(uniq)-n_todo}/{len(uniq)} cached, {n_todo} to run", flush=True)
        for sp in uniq:
            key = f"{sub}|{sp}"
            if key in cache:
                continue
            mol = load_mol(sub, sp, basis)
            rec = eval_molecule(mol)
            cache[key] = rec
            if not rec["converged"]:
                print(f"    WARN: {key} did not converge (iters={rec['n_iter']})", flush=True)
        with open(OUT_JSON, "w") as f:
            json.dump(cache, f)
        release_cached_devices()

    # Score nominal + entire (omega_hi, c_mr_os) surface!
    print("\n=== MAE (kcal/mol) Summary vs TenXC v6 Reference ===", flush=True)
    print(f"  {'Arm':22s} | {'SIE4x4':>7s} {'ALKBDE':>7s} {'DARC':>7s} {'ADIM6':>7s} {'G21EA':>7s} | {'Mean5':>7s}")
    print(f"  {'TenXC v6 (ref)':22s} | {2.40:7.2f} {4.98:7.2f} {3.03:7.2f} {0.69:7.2f} {5.41:7.2f} | {(2.40+4.98+3.03+0.69+5.41)/5:7.2f}")
    print("-" * 76)
    for ohi in OM_HIS:
        for cmr in C_MRS:
            sk = f"{ohi:.2f}_{cmr:.2f}"
            maes = []
            for sub, _ in SUBSETS:
                errs = []
                for _, sps, coefs, ref in all_rxns[sub]:
                    de = sum(c * cache[f"{sub}|{sp}"]["surface"][sk] for sp, c in zip(sps, coefs)) * KCAL
                    errs.append(abs(de - ref))
                maes.append(float(np.mean(errs)))
            tag = f"hi={ohi:.2f} cmr={cmr:.2f}" + (" *" if (abs(ohi - 1.5) < 1e-3 and abs(cmr - 0.65) < 1e-3) else "")
            print(f"  {tag:22s} | {maes[0]:7.2f} {maes[1]:7.2f} {maes[2]:7.2f} {maes[3]:7.2f} {maes[4]:7.2f} | {np.mean(maes):7.2f}")


if __name__ == "__main__":
    main()
