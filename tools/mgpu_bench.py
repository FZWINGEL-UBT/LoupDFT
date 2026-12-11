"""Strong scaling of the multi-GPU paths (PLAN.md section 15) on one node.

    python tools/mgpu_bench.py OUT.json [--gpus 1,2,4] [--cases si64_k,quartz_nmr,si216_gamma]

Every case runs once per GPU count (gpus="0", "0,1", "0,1,2,3", ...): the SCF from a fresh system (and for
quartz the NMR shieldings after it), wall times of commit, SCF and NMR, the iterations and the energy, so
that the counts can be checked against each other as well as timed.
  si64_k       64 Si atoms (2x2x2 conventional cells), 4x4x4 Gamma-centred mesh reduced by symmetry: k-point
               pools (stage A).
  quartz_nmr   alpha-quartz with QE-GIPAW's norm-conserving sets, 25 Ha, full 4x4x4 mesh (time reversal):
               SCF and GIPAW NMR over k-point pools (stages A and C).
  si216_gamma  216 Si atoms (3x3x3 cells), Gamma only, real wavefunctions: the bands split (stage B).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import util  # noqa: E402

from loupdft.system import System  # noqa: E402

A_SI = 10.26  # Bohr

BASE = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0], [0.25, 0.25, 0.25], [0.25, 0.75, 0.75],
                 [0.75, 0.25, 0.75], [0.75, 0.75, 0.25]])


def si_cubic(n: int):
    frac = np.array([(b + np.array([i, j, k])) / n for i in range(n) for j in range(n) for k in range(n)
                     for b in BASE])
    return dict(cell=A_SI * n * np.eye(3), species=[util.upf("Si")], atom_species=[0] * len(frac), frac=frac)


def quartz():
    tests = Path(__file__).resolve().parents[1] / "tests"
    sys.path.insert(0, str(tests.parent))
    from tests import test_nmr  # noqa: E402

    n = 4
    k = np.array([[i / n, j / n, l / n] for i in range(n) for j in range(n) for l in range(n)])
    return (dict(cell=test_nmr.CELL, species=[test_nmr.gipaw_upf("Si"), test_nmr.gipaw_upf("O")],
                 atom_species=test_nmr.ATOM_SPECIES, frac=test_nmr.FRAC),
            dict(ecut=25.0, kpts=k - np.round(k), xc="pbe_qe", nbands=28, nmr=1))


def case(name):
    if name == "si64_k":
        return si_cubic(2), dict(ecut=15.0, kmesh=(4, 4, 4), kshift=(0, 0, 0), symmetry=True), False
    if name == "quartz_nmr":
        g, b = quartz()
        return g, b, True
    if name == "si216_gamma":
        return si_cubic(3), dict(ecut=15.0, kpts=[[0.0, 0.0, 0.0]], symmetry=False), False
    raise SystemExit(f"unknown case {name}")


def run(name, ngpu):
    geometry, build, nmr = case(name)
    gpus = ",".join(str(i) for i in range(ngpu))
    rec = dict(case=name, ngpu=ngpu)
    t0 = time.perf_counter()
    with System(**geometry, **build, gpus=gpus) as s:
        rec["t_commit"] = time.perf_counter() - t0
        rec["nk"] = s.nk
        t1 = time.perf_counter()
        r = s.scf(scf_etol=1e-9, scf_rtol=1e-7, scf_max_iter=100)
        rec["t_scf"] = time.perf_counter() - t1
        rec.update(energy=r["energy"], iterations=r["iterations"], converged=bool(r["converged"]),
                   h_applications=int(r.get("h_applications", 0)))
        if nmr:
            t2 = time.perf_counter()
            n = s.nmr(q=0.01)
            rec["t_nmr"] = time.perf_counter() - t2
            rec["sigma_iso"] = [float(np.trace(t) / 3) for t in np.asarray(n["total"])]
    rec["t_total"] = time.perf_counter() - t0
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--gpus", default="1,2,4")
    p.add_argument("--cases", default="si64_k,quartz_nmr,si216_gamma")
    a = p.parse_args()
    out = []
    for name in a.cases.split(","):
        for g in (int(x) for x in a.gpus.split(",")):
            try:
                rec = run(name, g)
            except Exception as error:  # noqa: BLE001  (record it and go on with the next count)
                rec = dict(case=name, ngpu=g, error=f"{type(error).__name__}: {error}")
            print(json.dumps(rec), flush=True)
            out.append(rec)
            Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    os.sync() if hasattr(os, "sync") else None


if __name__ == "__main__":
    main()
