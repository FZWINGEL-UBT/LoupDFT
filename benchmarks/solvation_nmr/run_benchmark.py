#!/usr/bin/env python3
"""Validation & performance benchmark suite for solvated LoupDFT + LoupMD GIAO/pNMR and QM/ML-MD.

Supports:
  --suite quick     Fast end-to-end smoke of closed, open, ablation, spillout (def2-svp defaults)
  --suite full      Complete S0-S6 closed + open + cluster ablation + spillout + Mode A + Mode B
  --suite closed    Closed-shell S0-S4 parity & gauge-origin shift (+100, -70, +130 Bohr) across Levels 0-3B
  --suite open      Open-shell UKS solvated GIAO + hyperfine + Curie pNMR parity & gauge checks
  --suite ablation  Full-QM cluster vs Level 0 / 1 / 2 / 3A (MACE-POLAR-1-M) / 3B (Thole PE) in ppm
  --suite spillout  Acetate anion + nearby H+ (1.6 A) diffuse-basis spill-out stress test
  --suite mode_a    Mode A LoupMD explicit-water MD -> semi-explicit GIAO NMR + SEM convergence curve
  --suite mode_b    Mode B NVE drift benchmark comparing WITH vs WITHOUT POLAR-1 g_ext adjoint

All timings, errors, and hardware metadata are strictly MEASURED values (never synthetic/extrapolated)
and written to structured JSON + Markdown reports.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

# Ensure repository root is importable when invoked as a script
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.solvation_nmr.molecules import (
    MOLECULES,
    SOLVENT_PRESETS,
    MoleculeSpec,
    build_solvated_water_box,
    get_molecule,
    get_solvent,
)
from loupdft.qmml import (
    ANG_TO_BOHR,
    BOHR_TO_ANG,
    POLAR_SIGMA_D_BOHR,
    CoupledMDConfig,
    CoupledQMMLMD,
    PolarMacePolarizer,
    SnapshotNMRConfig,
    SnapshotNMRPipeline,
)

GAUGE_SHIFT_BOHR: Tuple[float, float, float] = (100.0, -70.0, 130.0)


# =============================================================================
# Environment & Hardware Metadata Capture
# =============================================================================

def _cmd_out(cmd: Sequence[str]) -> Optional[str]:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5)
        return out.strip()
    except Exception:
        return None


def collect_metadata() -> Dict[str, Any]:
    """Capture host, GPU, git commit, software versions, and German local time (CET/CEST)."""
    tz = ZoneInfo("Europe/Berlin")
    now_de = datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S %Z")
    commit = _cmd_out(["git", "-C", str(_REPO_ROOT), "rev-parse", "--short", "HEAD"])
    if not commit:
        sc = _REPO_ROOT / ".source_commit"
        commit = sc.read_text(encoding="utf-8").strip() if sc.is_file() else "unknown"

    gpu_info = _cmd_out(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    backend = "cuda"
    if not gpu_info:
        gpu_info = _cmd_out(["rocm-smi", "--showproductname"])
        backend = "rocm" if gpu_info else "unknown"

    versions: Dict[str, str] = {"python": platform.python_version(), "numpy": np.__version__}
    for pkg in ("pyscf", "scipy", "ase", "loupmd"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "installed"))
        except ImportError:
            versions[pkg] = "not_installed"

    return {
        "timestamp_de": now_de,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "gpu_backend": backend,
        "gpu_info": gpu_info or "unavailable",
        "git_commit": commit,
        "versions": versions,
    }


def _try_load_loupmd_ff(model: str):
    """Lazily load a LoupMD ForceField, returning (ff, None) or (None, reason_str)."""
    try:
        import loupmd as lm  # strictly lazy import
        return lm.load(model), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


# =============================================================================
# Core Single-Point SCF + GIAO / pNMR Runner with Gauge-Origin Shift Testing
# =============================================================================

def _make_mf(mol, xc: str, auxbasis: str, grid_level: int, conv_tol: float,
             solvent=None, embedding=None):
    from loupdft.gto_scf import NativeRKS, NativeUKS

    cls = NativeUKS if mol.spin != 0 else NativeRKS
    return cls(
        mol,
        xc=xc,
        auxbasis=auxbasis,
        grid_level=grid_level,
        conv_tol=conv_tol,
        conv_tol_grad=min(1e-7, math.sqrt(conv_tol)),
        solvent=solvent,
        embedding=embedding,
    )


def _eval_nmr_single(
    spec: MoleculeSpec,
    *,
    xc: str,
    basis: str,
    auxbasis: str,
    grid_level: int,
    conv_tol: float = 1e-10,
    atom_indices: Optional[Sequence[int]] = None,
    solvent=None,
    embedding=None,
    temperature_K: float = 298.15,
    shift_bohr: Optional[Sequence[float]] = None,
    dm0=None,
    return_dm: bool = False,
    fp64_giao: bool = False,
) -> Dict[str, Any]:
    """Run NativeRKS/NativeUKS SCF + GIAO (and pNMR for open-shell) and return measured results."""
    from loupdft.molecular_nmr import giao_shielding, pnmr_shielding

    t0 = time.perf_counter()
    mol = spec.build_pyscf_mol(basis=basis, atom_indices=atom_indices, shift_bohr=shift_bohr)
    mf = _make_mf(mol, xc=xc, auxbasis=auxbasis, grid_level=grid_level,
                  conv_tol=conv_tol, solvent=solvent, embedding=embedding)
    old_giao_f32 = os.environ.get("LOUPDFT_GIAO_F32")
    old_cphf_f32 = os.environ.get("LOUPDFT_CPHF_F32")
    try:
        if fp64_giao:
            os.environ["LOUPDFT_GIAO_F32"] = "0"
            os.environ["LOUPDFT_CPHF_F32"] = "0"
        t_scf0 = time.perf_counter()
        e_tot = float(mf.kernel(dm0=dm0))
        t_scf = time.perf_counter() - t_scf0
        if not mf.converged:
            raise RuntimeError(f"SCF did not converge for {spec.name} (cycles={getattr(mf, 'cycles', '?')})")

        t_nmr0 = time.perf_counter()
        out: Dict[str, Any] = {
            "e_tot_ha": e_tot,
            "scf_cycles": int(getattr(mf, "cycles", 0)),
            "scf_s": t_scf,
            "nao": int(mol.nao),
            "natm": int(mol.natm),
            "spin": int(mol.spin),
        }
        if return_dm:
            dm_val = mf.make_rdm1()
            out["dm"] = tuple(np.array(d, copy=True) for d in dm_val) if isinstance(dm_val, tuple) else np.array(dm_val, copy=True)
        nmr_kw = {"tol": 1e-12} if fp64_giao else {}
        if mol.spin != 0:
            s2, mult = mf.spin_square()
            pnmr = pnmr_shielding(mf, temperature=temperature_K, **nmr_kw)
            t_nmr = time.perf_counter() - t_nmr0
            sigma_orb = np.asarray(pnmr["sigma_orb"], dtype=np.float64)
            sigma_fc = np.asarray(pnmr["sigma_fc"], dtype=np.float64)
            sigma_sd = np.asarray(pnmr["sigma_sd"], dtype=np.float64)
            sigma_tot = np.asarray(pnmr["sigma_total"], dtype=np.float64)
            out.update({
                "s2": float(s2),
                "multiplicity": float(mult),
                "sigma_orb": sigma_orb,
                "sigma_orb_iso": np.trace(sigma_orb, axis1=1, axis2=2) / 3.0,
                "sigma_fc_iso": np.trace(sigma_fc, axis1=1, axis2=2) / 3.0,
                "sigma_sd_iso": np.trace(sigma_sd, axis1=1, axis2=2) / 3.0,
                "sigma_total": sigma_tot,
                "sigma_iso": np.trace(sigma_tot, axis1=1, axis2=2) / 3.0,
                "a_fc_mhz": np.asarray(pnmr["a_fc_mhz"], dtype=np.float64),
                "a_sd_mhz": np.asarray(pnmr["a_sd_mhz"], dtype=np.float64),
                "nmr_s": t_nmr,
            })
        else:
            sigma = np.asarray(giao_shielding(mf, **nmr_kw), dtype=np.float64)
            t_nmr = time.perf_counter() - t_nmr0
            out.update({
                "sigma_total": sigma,
                "sigma_iso": np.trace(sigma, axis1=1, axis2=2) / 3.0,
                "nmr_s": t_nmr,
            })
    finally:
        if fp64_giao:
            if old_giao_f32 is None:
                os.environ.pop("LOUPDFT_GIAO_F32", None)
            else:
                os.environ["LOUPDFT_GIAO_F32"] = old_giao_f32
            if old_cphf_f32 is None:
                os.environ.pop("LOUPDFT_CPHF_F32", None)
            else:
                os.environ["LOUPDFT_CPHF_F32"] = old_cphf_f32
        mf.close()
    out["wall_s"] = time.perf_counter() - t0
    return out


def _build_env_from_cluster(
    cluster: MoleculeSpec,
    level: str,
    *,
    shift_bohr: Optional[Sequence[float]] = None,
    polar_ff: Any = None,
    solvent_name: str = "water",
    qm_indices: Optional[Sequence[int]] = None,
):
    """Build (solvent_obj, embedding_obj, polarizer_obj) for cluster solvent atoms at ``level``."""
    from loupdft.solvation import Embedding, ImplicitSolvent

    sol_idx = list(cluster.solute_indices if qm_indices is None else qm_indices)
    env_idx = [i for i in range(cluster.natm) if i not in sol_idx]
    coords_ang = cluster.coords_ang()[env_idx]
    if shift_bohr is not None:
        coords_ang = coords_ang + np.asarray(shift_bohr, dtype=np.float64).reshape(1, 3) * BOHR_TO_ANG
    coords_bohr = coords_ang * ANG_TO_BOHR
    env_syms = [cluster.symbols[i] for i in env_idx]
    env_mids = (
        np.asarray([cluster.mol_ids[i] for i in env_idx], dtype=np.int32)
        if cluster.mol_ids else None
    )

    preset = get_solvent(solvent_name)
    q_map = dict(preset.point_charges)
    a_map = dict(preset.isotropic_alpha_bohr3)
    q_cls = np.asarray([q_map.get(s, 0.0) for s in env_syms], dtype=np.float64)
    a_cls = np.asarray([a_map.get(s, 5.0) for s in env_syms], dtype=np.float64)

    if level == "0":
        return ImplicitSolvent(method="iefpcm", solvent=solvent_name), None, None
    if level == "2_classical":
        # Classical TIP3P point charges use standard bare 1/r electrostatics (smearing_sigma=None)
        emb = Embedding(coords=coords_bohr, charges=q_cls, smearing_sigma=None)
        return None, emb, None
    if level == "2_polar":
        if polar_ff is None:
            return None, None, None
        from loupdft.qmml import _oneshot_polar_mace_multipoles
        q_m, d_m = _oneshot_polar_mace_multipoles(polar_ff, env_syms, coords_ang)
        emb = Embedding(coords=coords_bohr, charges=q_m, dipoles=d_m, smearing_sigma=POLAR_SIGMA_D_BOHR)
        return None, emb, None
    if level == "3a":
        if polar_ff is None:
            return None, None, None
        pol = PolarMacePolarizer(
            polar_ff,
            solvent_species=env_syms,
            solvent_positions_ang=coords_ang,
            mode="physical",
        )
        emb = Embedding(
            coords=coords_bohr,
            charges=np.zeros(len(env_idx), dtype=np.float64),
            polarizer=pol,
            smearing_sigma=POLAR_SIGMA_D_BOHR,
        )
        return None, emb, pol
    if level == "3b":
        # Variational Thole PE (Olsen/Aidas/Kongsted 2010): bare sites + mol_ids intramolecular exclusion
        emb = Embedding(
            coords=coords_bohr,
            charges=q_cls,
            polarizabilities=a_cls,
            thole_a=2.1304,
            mol_ids=env_mids,
            smearing_sigma=None,
        )
        return None, emb, None
    raise ValueError(f"Unknown cluster embedding level {level!r}")


# =============================================================================
# Suite 1: Closed-Shell S0-S4 Solvated GIAO + Gauge-Origin Shift Checks
# =============================================================================

def run_closed_suite(args, polar_ff=None, polar_err: Optional[str] = None) -> Dict[str, Any]:
    """Closed-shell implicit (C-PCM, IEF-PCM, SMD, ddCOSMO, ddPCM) + embedding + gauge shift."""
    from loupdft.solvation import Embedding, ImplicitSolvent

    mols_quick = ["water", "acetone", "pyridine", "benzene"]
    mols_full = ["water", "tms", "alanine", "acetone", "pyridine", "benzene",
                 "glycine_zwitterion", "acetate", "caffeine", "ala4"]
    mol_names = mols_quick if args.suite == "quick" else mols_full
    methods = ("cpcm", "iefpcm", "smd", "ddcosmo", "ddpcm") if args.suite != "quick" else ("iefpcm", "ddcosmo")

    results: List[Dict[str, Any]] = []
    for name in mol_names:
        spec = get_molecule(name)
        solv_name = spec.reference_solvent
        for method in methods:
            s0 = ImplicitSolvent(method=method, solvent=solv_name)
            try:
                r0 = _eval_nmr_single(
                    spec, xc=args.xc, basis=args.basis, auxbasis=args.auxbasis,
                    grid_level=args.grid_level, solvent=s0, return_dm=True,
                )
            finally:
                s0.close()

            # Gauge-origin shift check (+100, -70, +130 Bohr) in FP64 GIAO on small/medium molecules
            gauge_err_ppm = None
            if spec.natm <= 24:
                s0_fp64 = ImplicitSolvent(method=method, solvent=solv_name)
                s1 = ImplicitSolvent(method=method, solvent=solv_name)
                try:
                    r0_g = _eval_nmr_single(
                        spec, xc=args.xc, basis=args.basis, auxbasis=args.auxbasis,
                        grid_level=args.grid_level, solvent=s0_fp64, dm0=r0["dm"], fp64_giao=True,
                    )
                    r1 = _eval_nmr_single(
                        spec, xc=args.xc, basis=args.basis, auxbasis=args.auxbasis,
                        grid_level=args.grid_level, solvent=s1, shift_bohr=GAUGE_SHIFT_BOHR,
                        dm0=r0["dm"], fp64_giao=True,
                    )
                    gauge_err_ppm = float(np.max(np.abs(r1["sigma_total"] - r0_g["sigma_total"])))
                finally:
                    s0_fp64.close()
                    s1.close()

            results.append({
                "molecule": name,
                "level": f"L0:{method}",
                "solvent": solv_name,
                "natm": r0["natm"],
                "nao": r0["nao"],
                "e_tot_ha": r0["e_tot_ha"],
                "sigma_iso_ppm": r0["sigma_iso"].tolist(),
                "gauge_shift_max_err_ppm": gauge_err_ppm,
                "gauge_pass": None if gauge_err_ppm is None else bool(gauge_err_ppm < 5e-6),
                "scf_s": r0["scf_s"],
                "nmr_s": r0["nmr_s"],
                "wall_s": r0["wall_s"],
            })

    # Also test Level 2, Level 3B, and Level 3A gauge-origin invariance on acetone_4h2o
    cl = get_molecule("acetone_4h2o")
    for lvl in ("2_classical", "3b", "3a"):
        if lvl == "3a" and polar_ff is None:
            results.append({
                "molecule": cl.name,
                "level": f"L{lvl}",
                "status": f"skipped ({polar_err or 'loupmd unavailable'})",
            })
            continue
        s0, e0, p0 = _build_env_from_cluster(cl, lvl, polar_ff=polar_ff)
        s0_g, e0_g, p0_g = _build_env_from_cluster(cl, lvl, polar_ff=polar_ff)
        s1, e1, p1 = _build_env_from_cluster(cl, lvl, shift_bohr=GAUGE_SHIFT_BOHR, polar_ff=polar_ff)
        try:
            r0 = _eval_nmr_single(
                cl, atom_indices=cl.solute_indices, xc=args.xc, basis=args.basis,
                auxbasis=args.auxbasis, grid_level=args.grid_level, solvent=s0, embedding=e0,
                return_dm=True,
            )
            r0_g = _eval_nmr_single(
                cl, atom_indices=cl.solute_indices, xc=args.xc, basis=args.basis,
                auxbasis=args.auxbasis, grid_level=args.grid_level, solvent=s0_g, embedding=e0_g,
                dm0=r0["dm"], fp64_giao=True,
            )
            r1 = _eval_nmr_single(
                cl, atom_indices=cl.solute_indices, xc=args.xc, basis=args.basis,
                auxbasis=args.auxbasis, grid_level=args.grid_level, solvent=s1, embedding=e1,
                shift_bohr=GAUGE_SHIFT_BOHR, dm0=r0["dm"], fp64_giao=True,
            )
            gerr = float(np.max(np.abs(r1["sigma_total"] - r0_g["sigma_total"])))
            results.append({
                "molecule": cl.name,
                "level": f"L{lvl}",
                "solvent": "water",
                "natm": r0["natm"],
                "nao": r0["nao"],
                "e_tot_ha": r0["e_tot_ha"],
                "sigma_iso_ppm": r0["sigma_iso"].tolist(),
                "gauge_shift_max_err_ppm": gerr,
                "gauge_pass": bool(gerr < 5e-6),
                "scf_s": r0["scf_s"],
                "nmr_s": r0["nmr_s"],
                "wall_s": r0["wall_s"],
            })
        finally:
            for obj in (p0, e0, s0, p0_g, e0_g, s0_g, p1, e1, s1):
                if obj is not None and hasattr(obj, "close"):
                    obj.close()

    return {"suite": "closed", "cases": results}


# =============================================================================
# Suite 2: Open-Shell UKS Solvated GIAO + Paramagnetic Hyperfine & Curie pNMR
# =============================================================================

def run_open_suite(args, polar_ff=None, polar_err: Optional[str] = None) -> Dict[str, Any]:
    """Open-shell UKS solvated GIAO orbital + hyperfine (A_FC, A_SD) + Curie pNMR + gauge check."""
    from loupdft.solvation import ImplicitSolvent

    mols_quick = ["oh_radical", "no2_radical", "ch3_radical", "o2_triplet"]
    mols_full = mols_quick + ["phenoxyl_radical", "tempo_radical"]
    mol_names = mols_quick if args.suite == "quick" else mols_full

    cases: List[Dict[str, Any]] = []
    for name in mol_names:
        spec = get_molecule(name)
        s0 = ImplicitSolvent(method="iefpcm", solvent=spec.reference_solvent)
        s0_g = ImplicitSolvent(method="iefpcm", solvent=spec.reference_solvent)
        s1 = ImplicitSolvent(method="iefpcm", solvent=spec.reference_solvent)
        try:
            r0 = _eval_nmr_single(
                spec, xc=args.xc, basis=args.basis, auxbasis=args.auxbasis,
                grid_level=args.grid_level, solvent=s0, temperature_K=args.temperature,
                return_dm=True,
            )
            # Lock degenerate pi-lobe orientation via dm0=r0["dm"] and check exact FP64 GIAO gauge invariance
            r0_g = _eval_nmr_single(
                spec, xc=args.xc, basis=args.basis, auxbasis=args.auxbasis,
                grid_level=args.grid_level, solvent=s0_g, temperature_K=args.temperature,
                dm0=r0["dm"], fp64_giao=True,
            )
            r1 = _eval_nmr_single(
                spec, xc=args.xc, basis=args.basis, auxbasis=args.auxbasis,
                grid_level=args.grid_level, solvent=s1, temperature_K=args.temperature,
                shift_bohr=GAUGE_SHIFT_BOHR, dm0=r0["dm"], fp64_giao=True,
            )
        finally:
            s0.close()
            s0_g.close()
            s1.close()

        gerr_orb = float(np.max(np.abs(r1["sigma_orb"] - r0_g["sigma_orb"])))
        gerr_tot = float(np.max(np.abs(r1["sigma_total"] - r0_g["sigma_total"])))
        sd_trace_max = float(np.max(np.abs(np.trace(r0["a_sd_mhz"], axis1=1, axis2=2))))
        tol_tot = max(5e-6, 1e-9 * float(np.max(np.abs(r0_g["sigma_total"]))))
        cases.append({
            "molecule": name,
            "spin": spec.spin,
            "level": "L0:iefpcm",
            "solvent": spec.reference_solvent,
            "natm": r0["natm"],
            "nao": r0["nao"],
            "e_tot_ha": r0["e_tot_ha"],
            "s2": r0["s2"],
            "sigma_orb_iso_ppm": r0["sigma_orb_iso"].tolist(),
            "sigma_fc_iso_ppm": r0["sigma_fc_iso"].tolist(),
            "sigma_total_iso_ppm": r0["sigma_iso"].tolist(),
            "a_fc_mhz": r0["a_fc_mhz"].tolist(),
            "a_sd_trace_max_mhz": sd_trace_max,
            "gauge_shift_orb_err_ppm": gerr_orb,
            "gauge_shift_tot_err_ppm": gerr_tot,
            "gauge_pass": bool(gerr_orb < 5e-6 and gerr_tot < tol_tot),
            "scf_s": r0["scf_s"],
            "nmr_s": r0["nmr_s"],
            "wall_s": r0["wall_s"],
        })

    # Open-shell microsolvated cluster: TEMPO + 3 H2O (Level 2/3B/3A)
    if args.suite != "quick":
        cl = get_molecule("tempo_3h2o")
        for lvl in ("2_classical", "3b", "3a"):
            if lvl == "3a" and polar_ff is None:
                cases.append({"molecule": cl.name, "level": f"L{lvl}",
                              "status": f"skipped ({polar_err or 'loupmd unavailable'})"})
                continue
            s0, e0, p0 = _build_env_from_cluster(cl, lvl, polar_ff=polar_ff)
            try:
                r0 = _eval_nmr_single(
                    cl, atom_indices=cl.solute_indices, xc=args.xc, basis=args.basis,
                    auxbasis=args.auxbasis, grid_level=args.grid_level,
                    solvent=s0, embedding=e0, temperature_K=args.temperature,
                )
                cases.append({
                    "molecule": cl.name,
                    "spin": cl.spin,
                    "level": f"L{lvl}",
                    "solvent": "water",
                    "natm": r0["natm"],
                    "nao": r0["nao"],
                    "e_tot_ha": r0["e_tot_ha"],
                    "s2": r0["s2"],
                    "sigma_orb_iso_ppm": r0["sigma_orb_iso"].tolist(),
                    "sigma_total_iso_ppm": r0["sigma_iso"].tolist(),
                    "a_fc_mhz": r0["a_fc_mhz"].tolist(),
                    "scf_s": r0["scf_s"],
                    "nmr_s": r0["nmr_s"],
                    "wall_s": r0["wall_s"],
                })
            finally:
                for obj in (p0, e0, s0):
                    if obj is not None and hasattr(obj, "close"):
                        obj.close()

    return {"suite": "open", "temperature_K": args.temperature, "cases": cases}


# =============================================================================
# Suite 3: Full-QM Cluster vs Level 0 / 1 / 2 / 3A (MACE-POLAR-1-M) / 3B Ablation
# =============================================================================

def run_ablation_suite(args, polar_ff=None, polar_err: Optional[str] = None) -> Dict[str, Any]:
    """Quantify zero-fine-tuning MACE-POLAR-1-M accuracy in ppm vs Full-QM DFT & Thole PE."""
    from loupdft.solvation import ImplicitSolvent

    clusters_quick = ["acetone_4h2o", "pyridine_3h2o"]
    clusters_full = ["acetone_4h2o", "pyridine_3h2o", "acetate_2h2o", "glycine_6h2o", "tempo_3h2o"]
    cluster_names = clusters_quick if args.suite == "quick" else clusters_full

    report: List[Dict[str, Any]] = []
    for cname in cluster_names:
        cl = get_molecule(cname)
        n_sol = len(cl.solute_indices)
        probes = list(cl.probe_atoms) or list(range(n_sol))

        # 1. Full-QM reference (entire cluster treated in QM)
        ref = _eval_nmr_single(
            cl, xc=args.xc, basis=args.basis, auxbasis=args.auxbasis,
            grid_level=args.grid_level, temperature_K=args.temperature,
        )
        ref_iso = ref["sigma_iso"][:n_sol]

        # 2. Gas phase (solute only, vacuum)
        vac = _eval_nmr_single(
            cl, atom_indices=cl.solute_indices, xc=args.xc, basis=args.basis,
            auxbasis=args.auxbasis, grid_level=args.grid_level, temperature_K=args.temperature,
        )

        # 3. Level 1: solute + closest single water molecule in QM + outer IEF-PCM
        # Identify closest solvent mol_id by min distance to solute
        sol_pos = cl.coords_ang()[list(cl.solute_indices)]
        solv_mids = sorted({m for m in cl.mol_ids if m != 0})
        closest_mid = min(
            solv_mids,
            key=lambda m: float(np.min(np.linalg.norm(
                cl.coords_ang()[[i for i, mm in enumerate(cl.mol_ids) if mm == m]][:, None, :]
                - sol_pos[None, :, :], axis=2
            ))),
        )
        l1_idx = list(cl.solute_indices) + [i for i, mm in enumerate(cl.mol_ids) if mm == closest_mid]
        s_l1 = ImplicitSolvent(method="iefpcm", solvent="water")
        try:
            r_l1 = _eval_nmr_single(
                cl, atom_indices=l1_idx, xc=args.xc, basis=args.basis,
                auxbasis=args.auxbasis, grid_level=args.grid_level,
                solvent=s_l1, temperature_K=args.temperature,
            )
        finally:
            s_l1.close()

        def _err_stats(iso_vec: np.ndarray) -> Dict[str, float]:
            diff_all = iso_vec[:n_sol] - ref_iso
            diff_probe = diff_all[probes]
            return {
                "mae_all_ppm": float(np.mean(np.abs(diff_all))),
                "max_all_ppm": float(np.max(np.abs(diff_all))),
                "mae_probe_ppm": float(np.mean(np.abs(diff_probe))),
                "rmse_probe_ppm": float(np.sqrt(np.mean(diff_probe ** 2))),
                "max_probe_ppm": float(np.max(np.abs(diff_probe))),
            }

        levels_out: Dict[str, Any] = {
            "full_qm": {"wall_s": ref["wall_s"], "sigma_iso_ppm": ref_iso.tolist()},
            "vacuum": {"wall_s": vac["wall_s"], **_err_stats(vac["sigma_iso"])},
            "L1_shell_pcm": {"wall_s": r_l1["wall_s"], **_err_stats(r_l1["sigma_iso"])},
        }

        for lvl_key, lvl_code in [
            ("L0_iefpcm", "0"),
            ("L2_classical", "2_classical"),
            ("L2_polar_mace", "2_polar"),
            ("L3B_thole_pe", "3b"),
            ("L3A_polar_mace_scf", "3a"),
        ]:
            if lvl_code in ("2_polar", "3a") and polar_ff is None:
                levels_out[lvl_key] = {"status": f"skipped ({polar_err or 'loupmd unavailable'})"}
                continue
            s_obj, e_obj, p_obj = _build_env_from_cluster(cl, lvl_code, polar_ff=polar_ff)
            try:
                r = _eval_nmr_single(
                    cl, atom_indices=cl.solute_indices, xc=args.xc, basis=args.basis,
                    auxbasis=args.auxbasis, grid_level=args.grid_level,
                    solvent=s_obj, embedding=e_obj, temperature_K=args.temperature,
                )
                levels_out[lvl_key] = {"wall_s": r["wall_s"], **_err_stats(r["sigma_iso"])}
            finally:
                for obj in (p_obj, e_obj, s_obj):
                    if obj is not None and hasattr(obj, "close"):
                        obj.close()

        # Semi-explicit Level 1+3A: closest 1st-shell H-bond water in QM + remaining waters in MACE-POLAR-1-M
        if polar_ff is not None and len(solv_mids) > 1:
            s_13a, e_13a, p_13a = _build_env_from_cluster(cl, "3a", polar_ff=polar_ff, qm_indices=l1_idx)
            try:
                r_13a = _eval_nmr_single(
                    cl, atom_indices=l1_idx, xc=args.xc, basis=args.basis,
                    auxbasis=args.auxbasis, grid_level=args.grid_level,
                    solvent=s_13a, embedding=e_13a, temperature_K=args.temperature,
                )
                levels_out["L1_plus_L3A_polar_mace"] = {"wall_s": r_13a["wall_s"], **_err_stats(r_13a["sigma_iso"])}
            finally:
                for obj in (p_13a, e_13a, s_13a):
                    if obj is not None and hasattr(obj, "close"):
                        obj.close()

        report.append({
            "cluster": cname,
            "spin": cl.spin,
            "n_solute": n_sol,
            "n_total": cl.natm,
            "probe_atoms": probes,
            "levels": levels_out,
        })

    return {"suite": "ablation", "clusters": report}


# =============================================================================
# Suite 4: Diffuse-Basis Spill-Out Stress Test (Acetate- + H+ at 1.6 A)
# =============================================================================

def run_spillout_suite(args) -> Dict[str, Any]:
    """Acetate anion (CH3COO-) + nearby H2O (H+ at 1.60 A): bare vs Gaussian-smeared vs 1st-shell QM."""
    from loupdft.solvation import Embedding

    acetate = get_molecule("acetate")
    basis = args.spillout_basis or ("aug-cc-pvdz" if args.suite == "quick" else "aug-cc-pvtz")

    # Place one water molecule with its donating H+ at exactly 1.60 A from carboxylate O1 (index 2)
    o1 = np.asarray(acetate.positions[2], dtype=np.float64)
    u = np.array([0.65, 0.76, 0.0])
    u /= np.linalg.norm(u)
    h1 = o1 + 1.60 * u
    o_w = h1 + 0.96 * u
    perp = np.array([-u[1], u[0], 0.0])
    ang = math.radians(104.5)
    h2 = o_w + 0.96 * (-math.cos(ang) * u + math.sin(ang) * perp)
    w_syms = ["O", "H", "H"]
    w_pos = np.vstack([o_w, h1, h2])
    w_q = np.array([-0.834, 0.417, 0.417], dtype=np.float64)

    # Full-QM reference (Acetate- + H2O in QM)
    full_spec = MoleculeSpec(
        name="acetate_h2o_1p6A",
        formula="C2H3O2-(H2O)",
        symbols=acetate.symbols + tuple(w_syms),
        positions=acetate.positions + tuple(tuple(float(v) for v in p) for p in w_pos),
        charge=-1,
        spin=0,
        category="cluster",
        solute_indices=tuple(range(acetate.natm)),
        mol_ids=(0,) * acetate.natm + (1, 1, 1),
    )
    r_full = _eval_nmr_single(
        full_spec, xc=args.xc, basis=basis, auxbasis="etb", grid_level=args.grid_level,
    )
    ref_iso = r_full["sigma_iso"][: acetate.natm]

    # Compare bare point charges, Gaussian-smeared charges, and Gaussian-smeared + Pauli wall
    coords_bohr = w_pos * ANG_TO_BOHR
    treatments = [
        ("bare_point_charge", Embedding(coords=coords_bohr, charges=w_q, alphas=0.0)),
        ("gaussian_smeared_1p5A", Embedding(coords=coords_bohr, charges=w_q, smearing_sigma=POLAR_SIGMA_D_BOHR)),
        (
            "smeared_plus_pauli_wall",
            Embedding(
                coords=coords_bohr,
                charges=w_q,
                smearing_sigma=POLAR_SIGMA_D_BOHR,
                pauli_wall={"amplitudes": [2.0, 0.6, 0.6], "exponents": [0.9, 1.2, 1.2]},
            ),
        ),
    ]

    rows: List[Dict[str, Any]] = [
        {
            "treatment": "full_qm_1st_shell",
            "e_tot_ha": r_full["e_tot_ha"],
            "coo_c_iso_ppm": float(ref_iso[0]),
            "coo_o1_iso_ppm": float(ref_iso[2]),
            "err_o1_ppm": 0.0,
            "mae_solute_ppm": 0.0,
            "wall_s": r_full["wall_s"],
        }
    ]
    for label, emb in treatments:
        try:
            r = _eval_nmr_single(
                acetate, xc=args.xc, basis=basis, auxbasis="etb",
                grid_level=args.grid_level, embedding=emb,
            )
            diff = r["sigma_iso"] - ref_iso
            rows.append({
                "treatment": label,
                "e_tot_ha": r["e_tot_ha"],
                "coo_c_iso_ppm": float(r["sigma_iso"][0]),
                "coo_o1_iso_ppm": float(r["sigma_iso"][2]),
                "err_o1_ppm": float(diff[2]),
                "mae_solute_ppm": float(np.mean(np.abs(diff))),
                "wall_s": r["wall_s"],
            })
        finally:
            if hasattr(emb, "close"):
                emb.close()

    return {"suite": "spillout", "basis": basis, "h_distance_ang": 1.60, "cases": rows}


# =============================================================================
# Suite 5: Mode A End-to-End Snapshot NMR Showcase
# =============================================================================

def run_mode_a_suite(args, polar_ff=None, polar_err: Optional[str] = None) -> Dict[str, Any]:
    """Mode A: LoupMD explicit-water MD -> semi-explicit GIAO NMR + TMS reference + SEM curve."""
    solute = get_molecule("acetone")
    n_snap = args.snapshots or (5 if args.suite == "quick" else 50)
    box_atoms, mol_ids, qm_mol_ids = build_solvated_water_box(solute, box_length_ang=16.0, seed=42)

    cfg = SnapshotNMRConfig(
        level="3a" if polar_ff is not None else "2",
        xc=args.xc,
        basis=args.basis,
        auxbasis=args.auxbasis,
        grid_level=args.grid_level,
        r_qm_shell=2.2,
        r_drop=12.0,
        outer_solvent="water",
        outer_method="ddcosmo",
        md_npt_model=args.md_model,
        md_nvt_model=args.md_model,
        polar_model=args.polar_model,
        classical_charge_map=None if polar_ff is not None else {"O": -0.834, "H": 0.417},
    )
    pipe = SnapshotNMRPipeline(cfg, polar_ff=polar_ff)

    md_source = "loupmd"
    try:
        frames = pipe.generate_snapshots(
            box_atoms,
            npt_equil_ps=0.5 if args.suite == "quick" else 10.0,
            nvt_prod_ps=float(n_snap) * (0.1 if args.suite == "quick" else 1.0),
            dt_fs=1.0,
            sample_interval_ps=0.1 if args.suite == "quick" else 1.0,
            seed=42,
        )
    except Exception as exc:
        if not args.allow_synthetic_frames:
            return {
                "suite": "mode_a",
                "status": f"skipped_md ({type(exc).__name__}: {exc})",
                "note": "Pass --allow-synthetic-frames to exercise SnapshotNMRPipeline without LoupMD MD.",
            }
        md_source = f"rattled_fallback ({type(exc).__name__})"
        rng = np.random.default_rng(7)
        frames = []
        for _ in range(n_snap):
            fr = box_atoms.copy()
            fr.positions = fr.positions + rng.normal(0.0, 0.03, size=fr.positions.shape)
            frames.append(fr)

    tms = get_molecule("tms")
    ref = pipe.compute_reference_shielding(tms.symbols, tms.coords_ang())

    out_dir = Path(args.output_dir) / "mode_a_shards"
    res = pipe.run_on_frames(
        frames,
        mol_ids=mol_ids,
        qm_mol_ids=qm_mol_ids,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        output_dir=out_dir,
        ref_by_element=ref["by_element"],
    )
    return {
        "suite": "mode_a",
        "solute": solute.name,
        "md_source": md_source,
        "level": pipe.level,
        "n_snapshots": res["n_snapshots"],
        "tms_ref_by_element_ppm": ref["by_element"],
        "sigma_iso_mean_ppm": res["sigma_iso_mean"].tolist(),
        "sigma_iso_sem_ppm": [None if not np.isfinite(x) else float(x) for x in res["sigma_iso_sem"]],
        "chemical_shifts_ppm": (
            None if res["chemical_shifts_ppm"] is None
            else [None if not np.isfinite(x) else float(x) for x in res["chemical_shifts_ppm"]]
        ),
        "mean_wall_s_per_snapshot": float(np.mean([r["wall_s"] for r in res["per_snapshot"]])),
    }


# =============================================================================
# Suite 6: Mode B NVE Drift Benchmark (WITH vs WITHOUT POLAR-1 g_ext Adjoint)
# =============================================================================

def run_mode_b_suite(args, polar_ff=None, polar_err: Optional[str] = None) -> Dict[str, Any]:
    """Mode B NVE conservation & force-consistency benchmark (WITH vs WITHOUT POLAR-1 g_ext adjoint)."""
    if polar_ff is None:
        return {
            "suite": "mode_b",
            "status": f"skipped ({polar_err or 'loupmd unavailable'})",
        }

    cl = get_molecule("acetone_4h2o")
    dt_fs = 0.25
    steps = args.md_steps or (120 if args.suite == "quick" else 40000)  # 40000 * 0.25 fs = 10 ps
    basis = "def2-svp"
    xc = "pbe"

    runs: Dict[str, Any] = {}
    for label, pmode in [("with_g_ext_adjoint", "variational"), ("without_g_ext_adjoint", "physical")]:
        cfg = CoupledMDConfig(
            scheme="additive",
            integrator="nve",
            dt_fs=dt_fs,
            temperature_K=150.0,
            seed=123,
            xc=xc,
            basis=basis,
            auxbasis="def2-universal-jkfit",
            grid_level=3,
            conv_tol=1e-11,
            conv_tol_grad=1e-8,
            polarizer_mode=pmode,
            use_lj=True,
        )
        md = CoupledQMMLMD(
            species=cl.symbols,
            positions_ang=cl.coords_ang(),
            qm_indices=cl.solute_indices,
            config=cfg,
            ff_env=polar_ff,
        )
        try:
            # Measure exact Newton's 3rd law residual & 1-atom central-FD QM force accuracy before MD
            pos0 = cl.coords_ang().copy()
            _, f0 = md.evaluate_energy_and_forces(pos0)
            sum_f = float(np.linalg.norm(np.sum(f0, axis=0)))
            eps_fd = 1.0e-3
            f_fd = np.zeros(3, dtype=np.float64)
            for ax in range(3):
                pp = pos0.copy(); pp[1, ax] += eps_fd
                pm = pos0.copy(); pm[1, ax] -= eps_fd
                md._prev_mf = None
                ep, _ = md.evaluate_energy_and_forces(pp)
                md._prev_mf = None
                em, _ = md.evaluate_energy_and_forces(pm)
                f_fd[ax] = -(ep - em) / (2.0 * eps_fd)
            fd_qm_err = float(np.max(np.abs(f0[1] - f_fd)))
            md._prev_mf = None
            res = md.run(steps)
        finally:
            md.close()
        runs[label] = {
            "steps": res.steps,
            "duration_ps": res.steps * res.dt_fs * 1e-3,
            "sum_f_ev_ang": sum_f,
            "fd_qm_force_err_ev_ang": fd_qm_err,
            "drift_mev_per_atom_per_ps": res.drift_mev_per_atom_per_ps,
            "max_abs_drift_mev_per_atom": res.max_abs_drift_mev_per_atom,
            "pass_0p05_mev_at_ps": bool(abs(res.drift_mev_per_atom_per_ps) <= 0.05),
            "wall_s": res.wall_s,
            "ms_per_step": 1000.0 * res.wall_s / max(1, res.steps),
        }

    return {"suite": "mode_b", "system": cl.name, "xc": xc, "basis": basis, "dt_fs": dt_fs, "runs": runs}


# =============================================================================
# Report Writer (Structured JSON + Markdown Table)
# =============================================================================

def render_markdown_report(payload: Dict[str, Any]) -> str:
    meta = payload["metadata"]
    lines = [
        "# Solvated LoupDFT + LoupMD NMR Validation & Benchmark Report",
        "",
        "## Hardware & Build Metadata (Measured)",
        "",
        f"- **Timestamp (German time):** {meta['timestamp_de']}",
        f"- **Host:** `{meta['hostname']}` ({meta['platform']})",
        f"- **GPU ({meta['gpu_backend']}):** `{meta['gpu_info']}`",
        f"- **Git Commit:** `{meta['git_commit']}`",
        f"- **Suite / Settings:** `{payload['args']['suite']}` (`xc={payload['args']['xc']}`, `basis={payload['args']['basis']}`, `grid={payload['args']['grid_level']}`)",
        f"- **Software:** " + ", ".join(f"`{k}={v}`" for k, v in meta["versions"].items()),
        "",
    ]

    results = payload["results"]
    if "closed" in results:
        lines.extend([
            "## Closed-Shell Solvated GIAO & Gauge-Origin Shift (+100, -70, +130 Bohr)",
            "",
            "| Molecule | Level | Solvent | $N_{\\text{AO}}$ | $E_{\\text{tot}}$ (Ha) | Gauge Shift Err (ppm) | SCF (s) | NMR (s) |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ])
        for c in results["closed"]["cases"]:
            if "status" in c:
                lines.append(f"| `{c['molecule']}` | `{c['level']}` | — | — | — | {c['status']} | — | — |")
                continue
            gstr = "—" if c["gauge_shift_max_err_ppm"] is None else f"{c['gauge_shift_max_err_ppm']:.2e}"
            lines.append(
                f"| `{c['molecule']}` | `{c['level']}` | `{c['solvent']}` | {c['nao']} | "
                f"{c['e_tot_ha']:.8f} | {gstr} | {c['scf_s']:.3f} | {c['nmr_s']:.3f} |"
            )
        lines.append("")

    if "open" in results:
        lines.extend([
            "## Open-Shell UKS Solvated GIAO + Paramagnetic Hyperfine / Curie pNMR",
            "",
            "| Radical | $2S$ | Level | $\\langle S^2 \\rangle$ | $E_{\\text{tot}}$ (Ha) | Gauge Orb Err (ppm) | $\\max|\\mathrm{Tr}(A_{\\text{SD}})|$ (MHz) | Wall (s) |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ])
        for c in results["open"]["cases"]:
            if "status" in c:
                lines.append(f"| `{c['molecule']}` | — | `{c['level']}` | — | — | {c['status']} | — | — |")
                continue
            gstr = "—" if "gauge_shift_orb_err_ppm" not in c else f"{c['gauge_shift_orb_err_ppm']:.2e}"
            tstr = "—" if "a_sd_trace_max_mhz" not in c else f"{c['a_sd_trace_max_mhz']:.2e}"
            lines.append(
                f"| `{c['molecule']}` | {c['spin']} | `{c['level']}` | {c['s2']:.4f} | "
                f"{c['e_tot_ha']:.8f} | {gstr} | {tstr} | {c['wall_s']:.3f} |"
            )
        lines.append("")

    if "ablation" in results:
        lines.extend([
            "## Full-QM Cluster vs Level 0 / 1 / 2 / 3A (MACE-POLAR-1-M) / 3B (Thole PE) Ablation",
            "",
            "| Cluster | Method | Probe MAE (ppm) | Probe RMSE (ppm) | Probe Max (ppm) | Wall (s) |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for cl in results["ablation"]["clusters"]:
            for mname, mres in cl["levels"].items():
                if "status" in mres:
                    lines.append(f"| `{cl['cluster']}` | `{mname}` | {mres['status']} | — | — | — |")
                elif mname == "full_qm":
                    lines.append(f"| `{cl['cluster']}` | `full_qm (ref)` | 0.000 | 0.000 | 0.000 | {mres['wall_s']:.3f} |")
                else:
                    lines.append(
                        f"| `{cl['cluster']}` | `{mname}` | {mres['mae_probe_ppm']:.3f} | "
                        f"{mres['rmse_probe_ppm']:.3f} | {mres['max_probe_ppm']:.3f} | {mres['wall_s']:.3f} |"
                    )
        lines.append("")

    if "spillout" in results:
        sp = results["spillout"]
        lines.extend([
            f"## Diffuse-Basis Spill-Out Stress Test (Acetate$^-$ + H$^+$ at {sp['h_distance_ang']:.2f} Å, `{sp['basis']}`)",
            "",
            "| Treatment | $E_{\\text{tot}}$ (Ha) | $^{13}\\text{C}$ COO (ppm) | $^{17}\\text{O}_1$ (ppm) | $\\Delta\\sigma(^{17}\\text{O}_1)$ (ppm) | Solute MAE (ppm) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for c in sp["cases"]:
            lines.append(
                f"| `{c['treatment']}` | {c['e_tot_ha']:.8f} | {c['coo_c_iso_ppm']:.3f} | "
                f"{c['coo_o1_iso_ppm']:.3f} | {c['err_o1_ppm']:+.3f} | {c['mae_solute_ppm']:.3f} |"
            )
        lines.append("")

    if "mode_a" in results:
        ma = results["mode_a"]
        lines.extend(["## Mode A End-to-End Snapshot NMR Showcase", ""])
        if "status" in ma:
            lines.append(f"- Status: {ma['status']}")
        else:
            lines.extend([
                f"- Solute: `{ma['solute']}`, Level: `{ma['level']}`, MD source: `{ma['md_source']}`",
                f"- Snapshots: `{ma['n_snapshots']}`, Mean wall time/snapshot: `{ma['mean_wall_s_per_snapshot']:.3f} s`",
                f"- Max SEM across solute atoms: `{max((x for x in ma['sigma_iso_sem_ppm'] if x is not None), default=float('nan')):.4f} ppm`",
            ])
        lines.append("")

    if "mode_b" in results:
        mb = results["mode_b"]
        lines.extend(["## Mode B Coupled QM/ML-MD NVE Energy Drift (WITH vs WITHOUT POLAR-1 `g_ext` Adjoint)", ""])
        if "status" in mb:
            lines.append(f"- Status: {mb['status']}")
        else:
            lines.extend([
                "| Mode | Steps | Duration (ps) | $|\\sum F|$ (eV/Å) | QM FD Force Err (eV/Å) | Drift Slope (meV/atom/ps) | Max |dE| (meV/atom) | ms/step |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for k, r in mb["runs"].items():
                lines.append(
                    f"| `{k}` | {r['steps']} | {r['duration_ps']:.3f} | "
                    f"{r.get('sum_f_ev_ang', float('nan')):.2e} | {r.get('fd_qm_force_err_ev_ang', float('nan')):.2e} | "
                    f"{r['drift_mev_per_atom_per_ps']:+.4f} | {r['max_abs_drift_mev_per_atom']:.4f} | "
                    f"{r['ms_per_step']:.1f} |"
                )
        lines.append("")

    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoupDFT + LoupMD Solvation & NMR Validation Benchmark Suite")
    p.add_argument(
        "--suite",
        choices=("quick", "full", "closed", "open", "ablation", "spillout", "mode_a", "mode_b"),
        default="quick",
        help="Benchmark suite to execute.",
    )
    p.add_argument("--xc", default="pbe0", help="DFT functional (default: pbe0).")
    p.add_argument("--basis", default=None, help="Orbital basis (default: def2-svp for quick, pcSseg-2 otherwise).")
    p.add_argument("--spillout-basis", default=None, help="Diffuse basis for spill-out test (default: aug-cc-pvdz/tz).")
    p.add_argument("--auxbasis", default="def2-universal-jkfit", help="DF auxiliary basis.")
    p.add_argument("--grid-level", type=int, default=3, help="Becke integration grid level.")
    p.add_argument("--temperature", type=float, default=298.15, help="Temperature (K) for Curie pNMR.")
    p.add_argument("--polar-model", default="polar1-m", help="LoupMD MACE-POLAR-1 model label.")
    p.add_argument("--md-model", default="off24-medium", help="LoupMD MD model label for Mode A.")
    p.add_argument("--snapshots", type=int, default=None, help="Number of snapshots for Mode A.")
    p.add_argument("--md-steps", type=int, default=None, help="Number of NVE steps for Mode B.")
    p.add_argument("--shard-idx", type=int, default=0, help="Shard index for Mode A.")
    p.add_argument("--num-shards", type=int, default=1, help="Total shard count for Mode A.")
    p.add_argument("--allow-synthetic-frames", action="store_true",
                   help="Allow rattled fallback frames in Mode A when LoupMD is unavailable.")
    p.add_argument("--output-dir", default=str(_REPO_ROOT / "benchmarks" / "solvation_nmr" / "results"),
                   help="Directory for JSON + Markdown benchmark reports.")
    p.add_argument("--cuda-ref-json", default=None,
                   help="Optional path to export compact CUDA reference JSON for MI210 ROCm verification.")
    args = p.parse_args(argv)
    if args.basis is None:
        args.basis = "def2-svp" if args.suite == "quick" else "pcSseg-2"
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    meta = collect_metadata()

    need_polar = args.suite in ("quick", "full", "closed", "open", "ablation", "mode_a", "mode_b")
    polar_ff, polar_err = _try_load_loupmd_ff(args.polar_model) if need_polar else (None, "not_requested")

    results: Dict[str, Any] = {}
    if args.suite in ("quick", "full", "closed"):
        results["closed"] = run_closed_suite(args, polar_ff=polar_ff, polar_err=polar_err)
    if args.suite in ("quick", "full", "open"):
        results["open"] = run_open_suite(args, polar_ff=polar_ff, polar_err=polar_err)
    if args.suite in ("quick", "full", "ablation"):
        results["ablation"] = run_ablation_suite(args, polar_ff=polar_ff, polar_err=polar_err)
    if args.suite in ("quick", "full", "spillout"):
        results["spillout"] = run_spillout_suite(args)
    if args.suite in ("full", "mode_a"):
        results["mode_a"] = run_mode_a_suite(args, polar_ff=polar_ff, polar_err=polar_err)
    if args.suite in ("full", "mode_b"):
        results["mode_b"] = run_mode_b_suite(args, polar_ff=polar_ff, polar_err=polar_err)

    payload = {"metadata": meta, "args": vars(args), "results": results}

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"bench_{args.suite}_{meta['git_commit']}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(payload), encoding="utf-8")
    print(f"Wrote measured JSON report: {json_path}")
    print(f"Wrote measured Markdown report: {md_path}")

    if args.cuda_ref_json:
        ref_cases: Dict[str, Any] = {}
        for sec in ("closed", "open"):
            if sec in results:
                for c in results[sec]["cases"]:
                    if "e_tot_ha" in c:
                        key = f"{c['molecule']}__{c['level']}"
                        ref_cases[key] = {
                            "e_tot_ha": c["e_tot_ha"],
                            "sigma_iso_ppm": c.get("sigma_iso_ppm", c.get("sigma_total_iso_ppm")),
                            "a_fc_mhz": c.get("a_fc_mhz"),
                        }
        ref_payload = {
            "metadata": meta,
            "xc": args.xc,
            "basis": args.basis,
            "auxbasis": args.auxbasis,
            "grid_level": args.grid_level,
            "temperature_K": args.temperature,
            "cases": ref_cases,
        }
        Path(args.cuda_ref_json).write_text(json.dumps(ref_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote ROCm/CUDA reference JSON: {args.cuda_ref_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
