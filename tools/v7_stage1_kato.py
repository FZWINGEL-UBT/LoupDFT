"""Fast Stage 1.2 Kato-Cusp Range-Separation Sweep for TenXC v7 (omega_lo ~ 0.85..1.50).

With active-grid PGG compaction (~20x faster!) and streamlined (omega_hi in [3.0, inf], cmr in [0.0..0.75]),
all 5 GMTKN55 M8 subsets (127 molecules) run in ~90 seconds on RTX 4000 Ada!
"""
from __future__ import annotations

import gc
import json
import os
import re
import sys
import time
import numpy as np
from pyscf import gto
from pyscf.data import elements

from loupdft._lib import release_cached_devices
from loupdft.tenxc import imaginary_freq_quadrature, num_core_orbitals
from loupdft.tenxc_v7 import TenXCV7, _vxc_v7_rks, _vxc_v7_uks, _v7_corr_rks, _v7_corr_uks

KCAL = 627.5094740631
GMTKN_ROOT = sys.argv[1]
OUT_JSON = sys.argv[2]
A_SR = float(sys.argv[3])
OMEGA_X = float(sys.argv[4])
OMEGA_LO = float(sys.argv[5])

SUBSETS = [
    ("SIE4x4", "def2-tzvp"),
    ("ALKBDE10", "def2-tzvp"),
    ("DARC", "def2-tzvp"),
    ("ADIM6", "def2-tzvp"),
    ("G21EA", "def2-tzvpd"),
]
OM_HIS = [3.00, 1e6]
C_MRS = [0.00, 0.35, 0.50, 0.65, 0.75]


def hi_key(ohi: float) -> str:
    return "inf" if ohi >= 1e5 else f"{ohi:.2f}"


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
        omega_hi=1e6,
        c_mr_os=0.50,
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
        if not tx.unrestricted:
            nocc = mol.nelectron // 2
            co = r.mo_coeff[:, :nocc]
            x_col = np.sqrt(2.0) * co
            _, ex_sr, _ = _vxc_v7_rks(tx.fit_j, x_col, x_scale=1.0 - A_SR, c_scale=0.0,
                                      omega_x=OMEGA_X, omega_lo=OMEGA_LO, omega_hi=1e6, c_mr_os=0.50)
            _, ec_sr0, _ = _vxc_v7_rks(tx.fit_j, x_col, x_scale=0.0, c_scale=1.0,
                                       omega_x=OMEGA_X, omega_lo=OMEGA_LO, omega_hi=OMEGA_LO, c_mr_os=0.0)
            e_no_c = r.e_scf - (r.e_xc_sr - ex_sr)
            ncore = min(num_core_orbitals(mol), max(0, nocc - 1))
            cv = r.mo_coeff[:, nocc:]
            eo_act, ev = r.mo_energy[ncore:nocc], r.mo_energy[nocc:]
            om, wt = imaginary_freq_quadrature(4, 0.1, 20.0)

            mros = {"inf": r.e_c_mr_os}
            if eo_act.size and ev.size:
                c_hi = _v7_corr_rks(tx.fit_j, co, ncore, cv, eo_act, ev, tx._dyson_pts[:32],
                                    OMEGA_LO, 3.00, 4.0, om[:1], wt[:1], ozaki_slices=-1)
                mros["3.00"] = c_hi["ec_mr_os"]
            else:
                mros["3.00"] = 0.0

            ec_sr_grid = {}
            for ohi in OM_HIS:
                hk = hi_key(ohi)
                for cmr in C_MRS:
                    if cmr == 0.0:
                        ec_sr_grid[f"{hk}_{cmr:.2f}"] = ec_sr0
                    else:
                        _, ec_sr, _ = _vxc_v7_rks(tx.fit_j, x_col, x_scale=0.0, c_scale=1.0,
                                                  omega_x=OMEGA_X, omega_lo=OMEGA_LO, omega_hi=ohi, c_mr_os=cmr)
                        ec_sr_grid[f"{hk}_{cmr:.2f}"] = ec_sr
        else:
            na, nb = mol.nelec
            coa, cob = r.mo_coeff[0][:, :na], r.mo_coeff[1][:, :nb]
            _, _, ex_sr, _ = _vxc_v7_uks(tx.fit_j, coa, cob, x_scale=1.0 - A_SR, c_scale=0.0,
                                         omega_x=OMEGA_X, omega_lo=OMEGA_LO, omega_hi=1e6, c_mr_os=0.50)
            _, _, ec_sr0, _ = _vxc_v7_uks(tx.fit_j, coa, cob, x_scale=0.0, c_scale=1.0,
                                          omega_x=OMEGA_X, omega_lo=OMEGA_LO, omega_hi=OMEGA_LO, c_mr_os=0.0)
            e_no_c = r.e_scf - (r.e_xc_sr - ex_sr)
            nc = num_core_orbitals(mol)
            nca = min(nc, max(0, na - 1)) if na > 0 else 0
            ncb = min(nc, max(0, nb - 1)) if nb > 0 else 0
            cva, cvb = r.mo_coeff[0][:, na:], r.mo_coeff[1][:, nb:]
            eoa, eva = r.mo_energy[0][nca:na], r.mo_energy[0][na:]
            eob, evb = r.mo_energy[1][ncb:nb], r.mo_energy[1][nb:]
            om, wt = imaginary_freq_quadrature(4, 0.1, 20.0)

            mros = {"inf": r.e_c_mr_os}
            if eoa.size and eva.size and eob.size and evb.size:
                c_hi = _v7_corr_uks(tx.fit_j, coa, nca, cva, eoa, eva, cob, ncb, cvb, eob, evb,
                                    tx._dyson_pts[:32], OMEGA_LO, 3.00, 4.0, om[:1], wt[:1], ozaki_slices=-1)
                mros["3.00"] = c_hi["ec_mr_os"]
            else:
                mros["3.00"] = 0.0

            ec_sr_grid = {}
            for ohi in OM_HIS:
                hk = hi_key(ohi)
                for cmr in C_MRS:
                    if cmr == 0.0:
                        ec_sr_grid[f"{hk}_{cmr:.2f}"] = ec_sr0
                    else:
                        _, _, ec_sr, _ = _vxc_v7_uks(tx.fit_j, coa, cob, x_scale=0.0, c_scale=1.0,
                                                     omega_x=OMEGA_X, omega_lo=OMEGA_LO, omega_hi=ohi, c_mr_os=cmr)
                        ec_sr_grid[f"{hk}_{cmr:.2f}"] = ec_sr

        return dict(
            converged=r.converged,
            n_iter=r.n_iter,
            e_no_c=e_no_c,
            ec_sr0=ec_sr0,
            e_drpa=r.e_drpa_lr,
            e_dyson=r.e_c_dyson,
            mros=mros,
            ec_sr_grid=ec_sr_grid,
            x_min=r.x_min,
        )
    finally:
        tx.close()
        gc.collect()


def score(all_rxns, cache, fn):
    maes = []
    for sub, _ in SUBSETS:
        errs = [abs(sum(c * fn(cache[f"{sub}|{sp}"]) for sp, c in zip(sps, coefs)) * KCAL - ref)
                for _, sps, coefs, ref in all_rxns[sub]]
        maes.append(float(np.mean(errs)))
    return maes


def main():
    t0 = time.perf_counter()
    print(f"=== TenXC v7 Stage 1.2 Kato-Cusp Sweep: a_sr={A_SR}, omega_x={OMEGA_X}, omega_lo={OMEGA_LO} ===", flush=True)
    cache = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    all_rxns = {}
    for sub, basis in SUBSETS:
        rxns = parse_gmtkn55_subset(sub)
        all_rxns[sub] = rxns
        uniq = sorted({sp for _, sps, _, _ in rxns for sp in sps})
        n_todo = sum(1 for sp in uniq if f"{sub}|{sp}" not in cache)
        print(f"  [{sub:8s} {basis:10s}] {len(uniq)-n_todo}/{len(uniq)} cached, {n_todo} to run", flush=True)
        ts = time.perf_counter()
        for sp in uniq:
            key = f"{sub}|{sp}"
            if key in cache:
                continue
            rec = eval_molecule(load_mol(sub, sp, basis))
            cache[key] = rec
        with open(OUT_JSON, "w") as f:
            json.dump(cache, f)
        release_cached_devices()
        print(f"    done in {time.perf_counter()-ts:.1f}s", flush=True)

    xm = min(v["x_min"] for v in cache.values())
    print(f"\nTotal wall: {time.perf_counter()-t0:.1f}s | min(x_min)={xm:+.4f}")
    print(f"TenXC v6 (def2-tzvp A2_sosex_ueg): SIE=2.40 ALKB=6.80 DARC=3.87 ADIM=0.97 EA=6.29 | Mean5=4.07")
    print(f"TenXC v6_pure (A4_sosex_pure)    : SIE=2.55 ALKB=6.40 DARC=4.93 ADIM=0.71 EA=5.49 | Mean5=4.02")

    best = []
    for hk in ["3.00", "inf"]:
        for cmr in C_MRS:
            sk = f"{hk}_{cmr:.2f}"
            m = score(all_rxns, cache, lambda r, sk=sk, hk=hk, cmr=cmr: r["e_no_c"] + r["ec_sr_grid"][sk] + r["e_dyson"] + cmr * r["mros"][hk])
            best.append((np.mean(m), f"UEG hi={hk:4s} cmr={cmr:.2f}", m))
            if cmr > 0.0:
                for lam in [0.25, 0.50, 0.75, 1.00]:
                    m = score(all_rxns, cache, lambda r, sk=sk, hk=hk, cmr=cmr, lam=lam: r["e_no_c"] + (1.0 - lam) * r["ec_sr_grid"][sk] + lam * r["ec_sr0"] + r["e_dyson"] + cmr * r["mros"][hk])
                    best.append((np.mean(m), f"DMP hi={hk:4s} cmr={cmr:.2f} lam={lam:.2f}", m))
                for csr in [0.40, 0.55, 0.70, 0.85, 1.00]:
                    m = score(all_rxns, cache, lambda r, hk=hk, csr=csr, cmr=cmr: r["e_no_c"] + csr * r["ec_sr0"] + r["e_dyson"] + cmr * r["mros"][hk])
                    best.append((np.mean(m), f"HYB hi={hk:4s} csr={csr:.2f} cmr={cmr:.2f}", m))
    best.sort(key=lambda x: x[0])
    print("\n=== TOP 15 Overall (sorted by Mean5) ===")
    for m5, lbl, m in best[:15]:
        print(f"  {lbl:30s} | SIE={m[0]:4.2f} ALKB={m[1]:5.2f} DARC={m[2]:4.2f} ADIM={m[3]:4.2f} EA={m[4]:5.2f} | Mean5={m5:4.2f}")
    print("\n=== TOP 10 with SIE4x4 <= 3.00 ===")
    good_sie = [x for x in best if x[2][0] <= 3.00]
    for m5, lbl, m in good_sie[:10]:
        print(f"  {lbl:30s} | SIE={m[0]:4.2f} ALKB={m[1]:5.2f} DARC={m[2]:4.2f} ADIM={m[3]:4.2f} EA={m[4]:5.2f} | Mean5={m5:4.2f}")


if __name__ == "__main__":
    main()
