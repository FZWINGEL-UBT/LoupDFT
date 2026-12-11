"""Strong scaling of the multi-GPU paths (PLAN.md section 15, stages A/B/C/D) on one node.

    python tools/mgpu_bench.py OUT.json [--gpus 1,2,4] [--cases si64_k,si64_k16,quartz_nmr,si216_gamma,ala4_df,ala4_cosx,ala8_df,ala8_cosx]

Before timing each GPU count g > 1, a tiny warm-up system primes the process-wide NCCL/RCCL communicator pool
so one-time ncclCommInitAll latency is reported separately (`t_nccl_warmup`) rather than polluting `t_commit` or `t_scf`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import util  # noqa: E402

from loupdft import release_cached_devices  # noqa: E402
from loupdft.system import System  # noqa: E402

DATA_DIR = ROOT / "tools" / "mgpu_data"

A_SI = 10.26  # Bohr

BASE = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0], [0.25, 0.25, 0.25], [0.25, 0.75, 0.75],
                 [0.75, 0.25, 0.75], [0.75, 0.75, 0.25]])

PW_CASES = {"si64_k", "si64_k16", "quartz_nmr", "si216_gamma"}
GTO_CASES = {"ala4_df", "ala4_cosx", "ala8_df", "ala8_cosx"}


def si_cubic(n: int):
    frac = np.array([(b + np.array([i, j, k])) / n for i in range(n) for j in range(n) for k in range(n)
                     for b in BASE])
    return dict(cell=A_SI * n * np.eye(3), species=[util.upf("Si")], atom_species=[0] * len(frac), frac=frac)


def quartz():
    sys.path.insert(0, str(ROOT))
    from tests import test_nmr  # noqa: E402

    n = 4
    k = np.array([[i / n, j / n, l / n] for i in range(n) for j in range(n) for l in range(n)])
    return (dict(cell=test_nmr.CELL, species=[test_nmr.gipaw_upf("Si"), test_nmr.gipaw_upf("O")],
                 atom_species=test_nmr.ATOM_SPECIES, frac=test_nmr.FRAC),
            dict(ecut=25.0, kpts=k - np.round(k), xc="pbe_qe", nbands=28, nmr=1))


def case(name):
    if name == "si64_k":
        return si_cubic(2), dict(ecut=15.0, kmesh=(4, 4, 4), kshift=(0, 0, 0), symmetry=True), False
    if name == "si64_k16":
        return si_cubic(2), dict(ecut=15.0, kmesh=(2, 2, 4), kshift=(0, 0, 0), symmetry=False), False
    if name == "quartz_nmr":
        g, b = quartz()
        return g, b, True
    if name == "si216_gamma":
        return si_cubic(3), dict(ecut=15.0, kpts=[[0.0, 0.0, 0.0]], symmetry=False), False
    raise SystemExit(f"unknown PW case {name}")


def warmup_nccl(ngpu: int) -> float:
    """Prime the process-wide NCCL/RCCL communicator pool for GPU list 0..ngpu-1."""
    if ngpu <= 1:
        return 0.0
    gpus = ",".join(str(i) for i in range(ngpu))
    t0 = time.perf_counter()
    geom = dict(cell=A_SI * np.eye(3), species=[util.upf("Si")], atom_species=[0, 0],
                frac=np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]))
    with System(**geom, ecut=8.0, kpts=[[0.0, 0.0, 0.0]], symmetry=False, gpus=gpus) as s:
        s.scf(scf_max_iter=1)
    dt = time.perf_counter() - t0
    gc.collect()
    release_cached_devices()
    return dt


def run_pw(name, ngpu):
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
            rec["nmr_seconds"] = {k: float(v) for k, v in n["seconds"].items()}
            rec["sigma_iso"] = [float(np.trace(t) / 3) for t in np.asarray(n["total"])]
    rec["t_total"] = time.perf_counter() - t0
    gc.collect()
    release_cached_devices()
    return rec


def _load_xyz_mol(xyz_name: str):
    from pyscf import gto

    xyz_path = DATA_DIR / f"{xyz_name}.xyz"
    nw_path = DATA_DIR / "pcsseg2_HCNO.nw"
    lines = xyz_path.read_text().splitlines()[2:]
    atom = [(p[0], tuple(map(float, p[1:4]))) for ln in lines if len(p := ln.split()) >= 4]
    els = sorted({a[0] for a in atom})
    bas = {el: gto.basis.load(str(nw_path), el) for el in els}
    return gto.M(atom=atom, basis=bas, verbose=0)


def run_gto(name: str, ngpu: int):
    from loupdft.gto_scf import NativeRKS
    from loupdft.molecular_nmr import giao_shielding

    mol_name, mode = name.split("_", 1)
    mol = _load_xyz_mol(mol_name)
    gpus = None if ngpu == 1 else ",".join(str(i) for i in range(ngpu))
    extra = dict(k_method="cosx", cosx_grid_level=1) if mode == "cosx" else dict(k_method=None)
    rec = dict(case=name, ngpu=ngpu, natm=mol.natm, nao=mol.nao)
    gc.collect()
    release_cached_devices()
    t0 = time.perf_counter()
    mf = NativeRKS(
        mol, xc="pbe0", auxbasis="def2-universal-jkfit",
        grid_level=3, coarse_grid_level=0, coarse_switch=1e-2, single_switch=1e-4,
        conv_tol=1e-10, conv_tol_grad=1e-7, gpus=gpus, **extra,
    )
    e_tot = mf.kernel()
    t_scf_wall = time.perf_counter() - t0
    tm = mf.timings
    rec.update(
        naux=mf.fit.naux,
        b_device_cols=int(mf.fit.b_device_cols),
        work_host=bool(mf.fit.work_host),
        direct=bool(mf.fit.direct),
        backend=mf.fit.mgpu_backend if ngpu > 1 else "single",
        t_df_build=float(tm.get("df_build", 0.0)),
        t_snk_build=float(tm.get("snk_build", 0.0)),
        t_grid_build=float(tm.get("grid", 0.0)),
        t_scf_loop=float(tm.get("scf", 0.0)),
        t_k=float(tm.get("k_time", 0.0)),
        t_scf_wall=t_scf_wall,
        cycles=int(mf.cycles),
        converged=bool(mf.converged),
        energy=float(e_tot),
    )
    t_nmr0 = time.perf_counter()
    sig, parts = giao_shielding(mf, return_parts=True)
    t_nmr = time.perf_counter() - t_nmr0
    nt = parts["timings"]
    iso = np.trace(sig, axis1=1, axis2=2) / 3.0
    rec.update(
        t_nmr=t_nmr,
        t_cphf=float(nt.get("cphf", 0.0)),
        t_giao_jk=float(nt.get("jk_giao", 0.0)),
        t_vxc_giao=float(nt.get("vxc_giao", 0.0)),
        cphf_iterations=int(nt.get("cphf_iterations", 0)),
        t_total=time.perf_counter() - t0,
        sigma_iso_summary=[float(iso.min()), float(iso.mean()), float(iso.max())],
        sigma_iso=[float(x) for x in iso],
    )
    del mf
    gc.collect()
    release_cached_devices()
    return rec


def run(name, ngpu):
    if name in PW_CASES:
        return run_pw(name, ngpu)
    if name in GTO_CASES:
        return run_gto(name, ngpu)
    raise SystemExit(f"unknown case {name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--gpus", default="1,2,4")
    p.add_argument(
        "--cases",
        default="si64_k,si64_k16,quartz_nmr,si216_gamma,ala4_df,ala4_cosx,ala8_df,ala8_cosx",
    )
    a = p.parse_args()
    gpu_counts = [int(x) for x in a.gpus.split(",")]
    out = []
    # Prime NCCL/RCCL pools for each multi-GPU count before timing.
    for g in gpu_counts:
        if g > 1:
            try:
                wt = warmup_nccl(g)
                rec = dict(case="_nccl_warmup", ngpu=g, t_nccl_warmup=wt)
            except Exception as error:  # noqa: BLE001
                rec = dict(case="_nccl_warmup", ngpu=g, error=f"{type(error).__name__}: {error}")
            print(json.dumps(rec), flush=True)
            out.append(rec)
            Path(a.out).write_text(json.dumps(out, indent=1) + "\n")

    for name in a.cases.split(","):
        for g in gpu_counts:
            try:
                rec = run(name, g)
            except Exception as error:  # noqa: BLE001
                rec = dict(case=name, ngpu=g, error=f"{type(error).__name__}: {error}")
            # Print concise summary (omit full per-atom sigma_iso list for large molecules in stdout log)
            printable = {k: v for k, v in rec.items() if k != "sigma_iso" or len(v) <= 16}
            print(json.dumps(printable), flush=True)
            out.append(rec)
            Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    os.sync() if hasattr(os, "sync") else None


if __name__ == "__main__":
    main()
