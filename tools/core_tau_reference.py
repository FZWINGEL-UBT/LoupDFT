"""Qualify the meta-GGA core convention against all-electron references (PLAN.md section 5: the core's tau goes
with its density, `mgga_core_tau = 1`, against Quantum ESPRESSO's core-in-the-gradient-only, 0).

No all-electron r2SCAN code for solids is at hand; PySCF computes molecules all-electron with Libxc's r2SCAN.
For diatomics whose atoms carry a core correction (PseudoDojo: C, N, O, F, Cl; H none) the bond length r_e and
the curvature k = d2E/dR2 at r_e come from a quartic fit to five energies about r_e, in four ways:

  AE PBE, AE r2SCAN        PySCF, def2-QZVPP, grid level 7
  PW PBE                   LoupDFT, PseudoDojo (PBE-generated) data sets
  PW r2SCAN, core tau 1/0  the same data sets with r2SCAN and either convention

PW PBE - AE PBE is the data sets' own error (their PBE construction). A convention is the better one where
PW r2SCAN - AE r2SCAN comes closer to that baseline: the difference between the two is what the meta-GGA's
treatment of the core adds.

    python tools/core_tau_reference.py ae   --out ae.json        (CPU; PySCF)
    python tools/core_tau_reference.py pw   --out pw.json        (GPU; LoupDFT)
    python tools/core_tau_reference.py compare ae.json pw.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

ANG = 1.0 / 0.529177210903
# name: (atom 1, atom 2, starting r_e in Bohr (experiment), spin multiplicity)
MOLECULES = {
    "F2": ("F", "F", 2.668, 1),
    "Cl2": ("Cl", "Cl", 3.757, 1),
    "N2": ("N", "N", 2.074, 1),
    "CO": ("C", "O", 2.132, 1),
    "HF": ("H", "F", 1.733, 1),
    "HCl": ("H", "Cl", 2.409, 1),
}
OFFSETS = np.array([-0.06, -0.03, 0.0, 0.03, 0.06])  # Bohr


def fit(r, e):
    """r_e and d2E/dR2 there from a quartic through the points."""
    c = np.polyfit(r - r.mean(), e, 4)
    p = np.poly1d(c)
    d1, d2 = p.deriv(1), p.deriv(2)
    x = 0.0
    for _ in range(50):
        x -= d1(x) / d2(x)
    return float(x + r.mean()), float(d2(x))


def ae(out):
    from pyscf import dft, gto
    res = {}
    for name, (a, b, r0, mult) in MOLECULES.items():
        res[name] = {}
        for xc in ("pbe", "r2scan"):
            rs, es = [], []
            for d in OFFSETS:
                r = r0 + d
                mol = gto.M(atom=f"{a} 0 0 0; {b} 0 0 {r}", unit="Bohr", basis="def2-qzvpp", spin=mult - 1, verbose=0)
                mf = dft.RKS(mol) if mult == 1 else dft.UKS(mol)
                mf.xc = xc
                mf.grids.level = 7
                mf.conv_tol = 1e-11
                e = mf.kernel()
                assert mf.converged, (name, xc, r)
                rs.append(r)
                es.append(e)
            re_, k = fit(np.array(rs), np.array(es))
            res[name][xc] = dict(r=rs, e=es, re=re_, k=k)
            print(f"AE {name:4s} {xc:7s} r_e {re_:.5f} Bohr  k {k:.5f} Ha/Bohr^2", flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


def pw(out, ecut, box):
    import util
    from loupdft.system import System
    res = {}
    for name, (a, b, r0, mult) in MOLECULES.items():
        res[name] = {}
        species = [a] if a == b else [a, b]
        for label, xc, ct in (("pbe", "pbe", 1), ("r2scan_ct1", "r2scan", 1), ("r2scan_ct0", "r2scan", 0)):
            rs, es = [], []
            for d in OFFSETS:
                r = r0 + d
                frac = np.array([[0.5, 0.5, 0.5 - 0.5 * r / box], [0.5, 0.5, 0.5 + 0.5 * r / box]])
                st = dict(cell=box * np.eye(3), species=[util.dojo(s) for s in species],
                          atom_species=[0, 0] if a == b else [0, 1], frac=frac)
                with System(ecut=ecut, xc=xc, mgga_core_tau=ct, precision="double", **st) as s:
                    rr = s.scf(scf_etol=1e-12, scf_rtol=1e-9, scf_max_iter=200)
                    assert rr["converged"], (name, label, r)
                    rs.append(r)
                    es.append(rr["energy"])
            re_, k = fit(np.array(rs), np.array(es))
            res[name][label] = dict(r=rs, e=es, re=re_, k=k)
            print(f"PW {name:4s} {label:11s} r_e {re_:.5f} Bohr  k {k:.5f} Ha/Bohr^2", flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


def compare(ae_file, pw_file):
    A = json.loads(Path(ae_file).read_text())
    P = json.loads(Path(pw_file).read_text())
    print(f"{'':5s} {'d r_e (mBohr), PW - AE':>40s}   {'d k / k (%)':>34s}")
    print(f"{'mol':5s} {'PBE':>9s} {'r2SCAN ct1':>11s} {'r2SCAN ct0':>11s}   {'PBE':>9s} {'r2SCAN ct1':>11s} {'r2SCAN ct0':>11s}")
    sums = {"ct1": [], "ct0": []}
    for name in MOLECULES:
        if name not in A or name not in P:
            continue
        a, p = A[name], P[name]
        drp = 1e3 * (p["pbe"]["re"] - a["pbe"]["re"])
        dr1 = 1e3 * (p["r2scan_ct1"]["re"] - a["r2scan"]["re"])
        dr0 = 1e3 * (p["r2scan_ct0"]["re"] - a["r2scan"]["re"])
        dkp = 100 * (p["pbe"]["k"] / a["pbe"]["k"] - 1)
        dk1 = 100 * (p["r2scan_ct1"]["k"] / a["r2scan"]["k"] - 1)
        dk0 = 100 * (p["r2scan_ct0"]["k"] / a["r2scan"]["k"] - 1)
        sums["ct1"].append((dr1 - drp, dk1 - dkp))
        sums["ct0"].append((dr0 - drp, dk0 - dkp))
        print(f"{name:5s} {drp:9.2f} {dr1:11.2f} {dr0:11.2f}   {dkp:9.2f} {dk1:11.2f} {dk0:11.2f}")
    for key, v in sums.items():
        v = np.array(v)
        print(f"{key}: beyond the PBE baseline, mean |d r_e| {np.abs(v[:, 0]).mean():.2f} mBohr, "
              f"mean |d k / k| {np.abs(v[:, 1]).mean():.2f} %")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ae", "pw", "compare"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--ecut", type=float, default=60.0)
    ap.add_argument("--box", type=float, default=16.0)
    a = ap.parse_args()
    if a.mode == "ae":
        ae(a.out or "ae.json")
    elif a.mode == "pw":
        pw(a.out or "pw.json", a.ecut, a.box)
    else:
        compare(*a.files)


if __name__ == "__main__":
    main()
