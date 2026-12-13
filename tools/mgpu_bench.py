"""Strong scaling of the multi-GPU paths (PLAN.md section 15, stages A/B/C/D) on one node.

    python tools/mgpu_bench.py OUT.json [--gpus 1,2,4] [--cases si64_k,si64_k16,quartz_nmr,si216_gamma,ala4_df,ala4_cosx,ala8_df,ala8_cosx]

Each (case, count) starts in a fresh process: first use (cold), then the same calculation
from scratch with warm libraries. Device caches are released and communicators rebuilt between runs.

Optional, non-default TenXC screened cases (explicit --cases only):
``tenxc_smoke`` (closed-shell H2O/def2-SVP) and ``ala4_tenxc``
(tools/mgpu_data/ala4.xyz/def2-TZVP). They pass ``response_gpus=list(range(ngpu))``
to ``TenXC.screened`` and report the native ``response_layout`` verbatim.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import warnings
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

PW_CASES = {"si_smoke", "si64_k", "si64_k16", "quartz_nmr", "quartz_gamma_nmr", "si216_gamma"}
GTO_CASES = {"ala4_df", "ala4_cosx", "ala8_df", "ala8_cosx"}
TENXC_CASES = {"tenxc_smoke", "ala4_tenxc"}
# Screened native response legs: stage -> (ri_drpa mode, quadrature nodes).
TENXC_STAGES = {"rpa": (5, 20), "os_full": (4, 10), "os_sr": (6, 10)}
TENXC_COMPONENTS = ("e_tot", "e_base", "e_scf", "e_c_rse", "e_c_drpa", "e_c_xring",
                    "e_c_os_lr", "e_c_sr_os", "e_c_ueg", "e_c_pure_sr")
# Cross-GPU parity vs the 1-GPU run of the same phase. SCF/base/rSE/UEG stay FP64 on the
# first GPU and must match tightly; FP32 response-derived components get 1e-6 absolute.
# This does not loosen the unrelated PW/GTO 1e-10 gate below.
TENXC_TIGHT_COMPONENTS = ("e_base", "e_scf", "e_c_rse", "e_c_xring", "e_c_ueg")
TENXC_FP32_COMPONENTS = ("e_tot", "e_c_drpa", "e_c_os_lr", "e_c_sr_os", "e_c_pure_sr")


def si_cubic(n: int):
    frac = np.array([(b + np.array([i, j, k])) / n for i in range(n) for j in range(n) for k in range(n)
                     for b in BASE])
    return dict(cell=A_SI * n * np.eye(3), species=[util.upf("Si")], atom_species=[0] * len(frac), frac=frac)


def quartz(n):
    sys.path.insert(0, str(ROOT))
    from tests import test_nmr  # noqa: E402

    k = np.array([[i / n, j / n, l / n] for i in range(n) for j in range(n) for l in range(n)])
    return (dict(cell=test_nmr.CELL, species=[test_nmr.gipaw_upf("Si"), test_nmr.gipaw_upf("O")],
                 atom_species=test_nmr.ATOM_SPECIES, frac=test_nmr.FRAC),
            dict(ecut=25.0, kpts=k - np.round(k), xc="pbe_qe", nbands=28, nmr=1))


def case(name):
    if name == "si_smoke":
        return util.silicon(), dict(ecut=8.0, kmesh=(2, 2, 2), symmetry=False), False
    if name == "si64_k":
        return si_cubic(2), dict(ecut=15.0, kmesh=(4, 4, 4), kshift=(0, 0, 0), symmetry=True), False
    if name == "si64_k16":
        return si_cubic(2), dict(ecut=15.0, kmesh=(2, 2, 4), kshift=(0, 0, 0), symmetry=False), False
    if name in ("quartz_nmr", "quartz_gamma_nmr"):
        g, b = quartz(4 if name == "quartz_nmr" else 1)
        return g, b, True
    if name == "si216_gamma":
        return si_cubic(3), dict(ecut=15.0, kpts=[[0.0, 0.0, 0.0]], symmetry=False), False
    raise SystemExit(f"unknown PW case {name}")


def run_pw(name, ngpu):
    geometry, build, nmr = case(name)
    gpus = ",".join(str(i) for i in range(ngpu))
    rec = dict(case=name, ngpu=ngpu)
    t0 = time.perf_counter()
    with System(**geometry, **build, gpus=gpus) as s:
        rec["t_commit"] = time.perf_counter() - t0
        rec["nk"] = s.nk
        rec.update(s.gpu_layout)
        if sum(rank["count"] for rank in rec["ranks"]) != (s.get_i("nbands") if rec["split"] == "bands" else s.nk):
            raise RuntimeError(f"incomplete split: {rec}")
        t1 = time.perf_counter()
        r = s.scf(scf_etol=1e-9, scf_rtol=1e-7, scf_max_iter=100)
        rec["t_scf"] = time.perf_counter() - t1
        rec.update(energy=r["energy"], iterations=r["iterations"], converged=bool(r["converged"]),
                   h_applications=int(r.get("h_applications", 0)))
        if not rec["converged"]:
            raise RuntimeError(f"SCF failed: {rec}")
        if nmr:
            t2 = time.perf_counter()
            n = s.nmr(q=0.01)
            rec["t_nmr"] = time.perf_counter() - t2
            rec["nmr_seconds"] = {k: float(v) for k, v in n["seconds"].items()}
            rec["nmr_work"] = n["work"]
            rec["nmr_eig_residual"] = float(n["eig_residual"])
            if not (0 <= rec["nmr_eig_residual"] <= 1e-8):
                raise RuntimeError(f"unconverged shifted eigensolve: {rec}")
            nocc = round(s.get_d("nelec") / 2)
            if (sum(rank["zero_rhs"] for rank in n["work"]) != 3 * nocc * s.nk or
                    sum(rank["shifted_k"] for rank in n["work"]) != (3 if n["time_reversal"] else 6) * s.nk):
                raise RuntimeError(f"incomplete quartz NMR split: {rec}")
            rec["sigma_iso"] = [float(np.trace(t) / 3) for t in np.asarray(n["total"])]
    rec["t_total"] = time.perf_counter() - t0
    gc.collect()
    release_cached_devices()
    return rec


def _xyz_atoms(xyz_name: str):
    lines = (DATA_DIR / f"{xyz_name}.xyz").read_text().splitlines()[2:]
    return [(p[0], tuple(map(float, p[1:4]))) for ln in lines if len(p := ln.split()) >= 4]


def _load_xyz_mol(xyz_name: str):
    from pyscf import gto

    nw_path = DATA_DIR / "pcsseg2_HCNO.nw"
    atom = _xyz_atoms(xyz_name)
    els = sorted({a[0] for a in atom})
    bas = {el: gto.basis.load(str(nw_path), el) for el in els}
    return gto.M(atom=atom, basis=bas, verbose=0)


def run_gto(name: str, ngpu: int):
    from loupdft.gto_scf import NativeRKS
    from loupdft.molecular_nmr import giao_shielding

    mol_name, mode = name.split("_", 1)
    mol = _load_xyz_mol(mol_name)
    gpus = list(range(ngpu))
    extra = dict(k_method="cosx", cosx_grid_level=1) if mode == "cosx" else dict(k_method="df")
    rec = dict(case=name, ngpu=ngpu, natm=mol.natm, nao=mol.nao)
    gc.collect()
    release_cached_devices()
    t0 = time.perf_counter()
    mf = NativeRKS(
        mol, xc="pbe0", auxbasis="def2-universal-jkfit",
        grid_level=3, coarse_grid_level=0, coarse_switch=1e-2, single_switch=1e-4,
        conv_tol=1e-10, conv_tol_grad=1e-7, gpus=gpus, fit_method="dense", k_local=0, **extra,
    )
    mf._purpose = "nmr"
    e_tot = mf.kernel()
    t_scf_wall = time.perf_counter() - t0
    tm = mf.timings
    rec.update(
        naux=mf.fit.naux,
        b_device_cols=int(mf.fit.b_device_cols),
        work_host=bool(mf.fit.work_host),
        direct=bool(mf.fit.direct),
        **mf.fit.gpu_layout,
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
    if not rec["converged"]:
        raise RuntimeError(f"SCF failed: {rec}")
    sizes = dict(raw=mf.fit.naux, fitted=mf.fit.b_device_cols, grid=len(mf.grids.coords),
                 cosx=len(mf.cosx_grids.coords) if mode == "cosx" else 0)
    for key, total in sizes.items():
        if sum(rank[key] for rank in rec["ranks"]) != total:
            raise RuntimeError(f"incorrect {key} split: {rec}")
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


def _check_tenxc_layout(layout, ngpu: int):
    """Check the one native screened assignment: rpa/os_full/os_sr modes and nodes,
    FP32 precision as requested, backend single (1 GPU) or peer (distinct GPUs;
    ``shared`` duplicate ordinals are not a distinct-device run), per-leg wall and
    rank times finite, and rank r holding its contiguous floor(n*r/G) interval."""
    if set(layout) != set(TENXC_STAGES):
        raise RuntimeError(f"TenXC response_layout stages {sorted(layout)} != {sorted(TENXC_STAGES)}")
    backend = "single" if ngpu == 1 else "peer"
    for stage, (mode, nnodes) in TENXC_STAGES.items():
        leg = layout[stage]
        if leg["backend"] != backend or leg["mode"] != mode or leg["precision"] != "fp32":
            raise RuntimeError(f"TenXC {stage}: backend={leg['backend']!r} mode={leg['mode']!r} "
                               f"precision={leg['precision']!r}, expected {backend!r}/{mode}/'fp32'")
        if not math.isfinite(leg["wall_s"]) or leg["wall_s"] < 0 or len(leg["ranks"]) != ngpu:
            raise RuntimeError(f"TenXC {stage}: wall_s={leg['wall_s']!r} ranks={leg['ranks']!r} for {ngpu} GPU(s)")
        for r, rank in enumerate(leg["ranks"]):
            first = nnodes * r // ngpu
            count = nnodes * (r + 1) // ngpu - first
            if (rank["gpu"] != r or rank["first"] != first or rank["count"] != count
                    or not math.isfinite(rank["compute_s"]) or rank["compute_s"] < 0):
                raise RuntimeError(f"TenXC {stage} rank {r}: {rank!r} != gpu={r} first={first} count={count}")


def _tenxc_mol(name):
    from pyscf import gto

    if name == "tenxc_smoke":
        # Closed-shell H2O, OH ~0.958 Angstrom, H-O-H ~104.5 degrees.
        return gto.M(atom="O 0 0 0; H 0.752 0.586 0; H -0.752 0.586 0",
                     basis="def2-svp", verbose=0), "def2-svp"
    if name == "ala4_tenxc":
        return gto.M(atom=_xyz_atoms("ala4"), basis="def2-tzvp", verbose=0), "def2-tzvp"
    raise SystemExit(f"unknown TenXC case {name}")


def run_tenxc(name: str, ngpu: int):
    from loupdft.tenxc import TenXC

    mol, basis = _tenxc_mol(name)
    if mol.spin != 0 or mol.nelectron < 2:
        raise RuntimeError(f"TenXC screened requires closed shell, got spin={mol.spin} nelectron={mol.nelectron}")
    rec = dict(case=name, ngpu=ngpu, natm=mol.natm, nao=mol.nao, nelectron=mol.nelectron, basis=basis)
    gc.collect()
    release_cached_devices()
    t0 = time.perf_counter()
    tx = TenXC.screened(mol, response_gpus=list(range(ngpu)), rpa_f32=True)
    tx.kernel()
    t_total = time.perf_counter() - t0
    if not tx.converged:
        raise RuntimeError(f"TenXC SCF failed: e_tot={tx.e_tot!r}")
    components = {k: float(getattr(tx, k)) for k in TENXC_COMPONENTS}
    if not all(math.isfinite(v) for v in components.values()):
        raise RuntimeError(f"TenXC nonfinite energies: {components}")
    _check_tenxc_layout(tx.response_layout, ngpu)
    tm = tx.timings
    rec.update(
        converged=True,
        cycles=int(tx.cycles),
        energy=components["e_tot"],
        components=components,
        response_layout=tx.response_layout,
        t_total=t_total,
        t_scf=float(tm["scf"]),
        t_rpa_total=float(tm["rpa_total"]),
        t_sr_mp2_total=float(tm["sr_mp2_total"]),
        t_pure_sr_total=float(tm["pure_sr_total"]),
        t_df_sr_build=float(tm["df_sr_build"]),
    )
    del tx
    gc.collect()
    release_cached_devices()
    return rec


def run(name, ngpu):
    if name in PW_CASES:
        return run_pw(name, ngpu)
    if name in GTO_CASES:
        return run_gto(name, ngpu)
    if name in TENXC_CASES:
        return run_tenxc(name, ngpu)
    raise SystemExit(f"unknown case {name}")


def _record(path, rows, rec):
    print(json.dumps(rec, allow_nan=False), flush=True)
    rows.append(rec)
    tmp = tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False)
    try:
        with tmp:
            json.dump(rows, tmp, indent=1, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    except OSError:
        Path(tmp.name).unlink(missing_ok=True)
        raise


def _pair(path, name, g):
    rows = json.loads(path.read_text())
    warnings.filterwarnings("error", message="CPHF .*not converged.*")
    for phase in ("cold", "warm"):
        key = dict(case=name, ngpu=g, phase=phase)
        if phase == "warm":
            _record(path, rows, dict(**key, status="started"))
        try:
            rec = run(name, g)
            if name not in TENXC_CASES:
                if [r["gpu"] for r in rec["ranks"]] != list(range(g)):
                    raise RuntimeError(f"wrong devices: {rec['ranks']}")
                if rec["backend"] not in (("single",) if g == 1 else ("nccl", "rccl", "peer")):
                    raise RuntimeError(f"unexpected backend: {rec['backend']}")
            ref = next((r for r in rows if r["case"] == name and r["ngpu"] == 1 and r["phase"] == phase
                        and r["status"] == "ok"), None)
            if ref:
                rec["energy_error"] = abs(rec["energy"] - ref["energy"])
                if name in TENXC_CASES:
                    rec["component_errors"] = {k: abs(rec["components"][k] - ref["components"][k])
                                                for k in TENXC_COMPONENTS}
                    bad = [k for k in TENXC_TIGHT_COMPONENTS if rec["component_errors"][k] > 1e-10]
                    bad += [k for k in TENXC_FP32_COMPONENTS if rec["component_errors"][k] > 1e-6]
                    if bad:
                        raise RuntimeError(f"TenXC parity failed for {bad}: {rec['component_errors']}")
                else:
                    if "sigma_iso" in ref:
                        rec["max_iso_error"] = float(np.max(np.abs(np.array(rec["sigma_iso"]) - ref["sigma_iso"])))
                    if rec["energy_error"] > 1e-10 or rec.get("max_iso_error", 0) > 1e-3:
                        raise RuntimeError(f"parity failed: {rec}")
            _record(path, rows, dict(rec, phase=phase, status="ok"))
        except Exception as error:
            _record(path, rows, dict(**key, status="failed", error=f"{type(error).__name__}: {error}"))
            raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--gpus", default="1,2,4")
    p.add_argument("--timeout", type=float, default=600, help="seconds per cold/warm pair")
    p.add_argument("--total-timeout", type=float, default=1800, help="seconds for the complete benchmark")
    p.add_argument(
        "--cases",
        default="si64_k,si64_k16,quartz_nmr,si216_gamma,ala4_df,ala4_cosx,ala8_df,ala8_cosx",
    )
    a = p.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (a.timeout, a.total_timeout)):
        p.error("deadlines must be finite and positive")
    gpu_counts = [int(x) for x in a.gpus.split(",")]
    cases = a.cases.split(",")
    if not cases or set(cases) - PW_CASES - GTO_CASES - TENXC_CASES or gpu_counts != sorted(set(gpu_counts)) or gpu_counts[0] != 1:
        p.error("choose known cases and increasing GPU counts beginning with 1")
    path = Path(a.out).absolute()
    rows = []
    deadline = time.monotonic() + a.total_timeout
    for name in cases:
        for g in gpu_counts:
            key = dict(case=name, ngpu=g)
            _record(path, rows, dict(**key, phase="cold", status="started"))
            limit = max(0, min(a.timeout, deadline - time.monotonic()))
            try:
                # A subprocess, not multiprocessing: a hung child cannot trigger an unbounded
                # interpreter-shutdown join. The parent owns the initial and crash/timeout records.
                cmd = [sys.executable, __file__, "--pair", str(path), name, str(g)]
                worker = subprocess.Popen(cmd)
                try:
                    code = worker.wait(timeout=limit)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait(timeout=5)
                    raise
                if code:
                    raise subprocess.CalledProcessError(code, cmd)
                rows = json.loads(path.read_text())
                if not all(rows[-1].get(k) == v for k, v in dict(**key, phase="warm", status="ok").items()):
                    raise RuntimeError("worker exited without completing the warm calculation")
            except (subprocess.SubprocessError, OSError, RuntimeError) as error:
                rows = json.loads(path.read_text())
                last = rows[-1]
                if last["status"] != "failed":
                    _record(path, rows, dict(**key, phase=last["phase"], status="failed",
                                             error=f"{type(error).__name__}: {error}"))
                raise SystemExit(f"{name}: {g} GPU worker failed: {error}") from error


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--pair":
        _pair(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    else:
        main()
