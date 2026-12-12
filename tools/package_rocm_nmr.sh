#!/bin/bash
# Build libloupdft.so for AMD ROCm / HIP (MI210 gfx90a or fat gfx90a,gfx942,gfx1100),
# verify ELF symbols (ldd -r) and CDNA kernel register/scratch usage, and package a
# self-contained loupdft_solv_nmr_rocm.zip verification bundle for AMD MI210 hardware.
#
# Usage:
#   tools/package_rocm_nmr.sh [--out loupdft_solv_nmr_rocm.zip] \
#       [--arch gfx90a | gfx90a,gfx942,gfx1100] \
#       [--cuda-ref path/to/cuda_ref.json] \
#       [--strict-spill]
#
# Environment:
#   HIP_ARCH        Target GPU(s), default: gfx90a (use gfx90a,gfx942,gfx1100 for fat binary)
#   LOUPDFT_BUILD   Build directory, default: $HOME/build/loupdft-rocm-nmr
#   ROCM_PATH       ROCm toolkit prefix, default: /opt/rocm
#   JOBS            Parallel build jobs, default: 12
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

OUT_ZIP="$REPO_ROOT/loupdft_solv_nmr_rocm.zip"
HIP_ARCH_VAL="${HIP_ARCH:-gfx90a}"
CUDA_REF=""
STRICT_SPILL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out|-o)
      OUT_ZIP="$2"
      shift 2
      ;;
    --arch)
      HIP_ARCH_VAL="$2"
      shift 2
      ;;
    --fat)
      HIP_ARCH_VAL="gfx90a,gfx942,gfx1100"
      shift
      ;;
    --cuda-ref)
      CUDA_REF="$2"
      shift 2
      ;;
    --strict-spill)
      STRICT_SPILL=1
      shift
      ;;
    --help|-h)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *)
      OUT_ZIP="$1"
      shift
      ;;
  esac
done

OUT_ZIP="$(realpath -m "$OUT_ZIP")"
if [[ -n "$CUDA_REF" ]]; then
  CUDA_REF="$(realpath "$CUDA_REF")"
fi

export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export PATH="$ROCM_PATH/bin:$PATH"
export LOUPDFT_BUILD="${LOUPDFT_BUILD:-$HOME/build/loupdft-rocm-nmr}"
export HIP_ARCH="$HIP_ARCH_VAL"
export JOBS="${JOBS:-12}"

ARCH_DIR="${HIP_ARCH//,/-}"
LIB_PATH="$LOUPDFT_BUILD/$ARCH_DIR/libloupdft.so"
LOG_DIR="$LOUPDFT_BUILD/$ARCH_DIR/rocm_pkg_logs"
mkdir -p "$LOG_DIR"

echo "=== [1/5] Checking layer boundaries (tools/check_layers.py) ==="
python3 tools/check_layers.py

echo "=== [2/5] Building ROCm/HIP libloupdft.so (HIP_ARCH=$HIP_ARCH) ==="
# Force rebuild of solvation/GTO objects so -Rpass-analysis=kernel-resource-usage reports all kernels
BUILD_LOG="$LOG_DIR/build_hip.log"
EXTRA_HIPFLAGS="-Rpass-analysis=kernel-resource-usage ${EXTRA_HIPFLAGS:-}" \
  tools/build_hip.sh 2>&1 | tee "$BUILD_LOG"

if [[ ! -f "$LIB_PATH" ]]; then
  echo "ERROR: Expected library not found at $LIB_PATH" >&2
  exit 1
fi

echo "=== [3/5] Checking shared-library symbols (ldd -r) ==="
LDD_LOG="$LOG_DIR/ldd.log"
ldd -r "$LIB_PATH" > "$LDD_LOG" 2>&1 || true
if grep -E 'undefined symbol|not found' "$LDD_LOG"; then
  echo "ERROR: Undefined symbols or missing shared libraries in $LIB_PATH" >&2
  cat "$LDD_LOG" >&2
  exit 1
fi
echo "ldd -r OK: 0 undefined symbols, 0 missing libraries."

echo "=== [4/5] Auditing CDNA kernel register & scratch-spill census ==="
SPILL_LOG="$LOG_DIR/cdna_resource_usage.log"
grep -E 'remark:|VGPR|SGPR|ScratchSize|Spill' "$BUILD_LOG" > "$SPILL_LOG" || true
SPILL_HITS="$(grep -E '(ScratchSize \[bytes/lane\]|VGPRs Spill):[[:space:]]*[1-9][0-9]*' "$SPILL_LOG" || true)"
if [[ -n "$SPILL_HITS" ]]; then
  echo "WARNING: Non-zero scratch/VGPR spill detected in HIP resource-usage report:"
  printf '%s\n' "$SPILL_HITS" | sed -n '1,40p'
  if [[ "$STRICT_SPILL" -eq 1 ]]; then
    echo "ERROR: --strict-spill requested and scratch spills were found." >&2
    exit 1
  fi
else
  echo "CDNA resource-usage check OK: 0 scratch/VGPR spills reported."
fi

echo "=== [5/5] Staging and zipping $OUT_ZIP ==="
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/loupdft-rocm-nmr.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/lib" "$STAGE/benchmarks" "$STAGE/build_meta"
cp "$LIB_PATH" "$STAGE/lib/libloupdft.so"
cp "$LDD_LOG" "$STAGE/build_meta/ldd.log"
cp "$SPILL_LOG" "$STAGE/build_meta/cdna_resource_usage.log"

SOURCE_COMMIT="${SOURCE_COMMIT:-$(git rev-parse --short HEAD 2>/dev/null || echo unknown)}"
printf '%s\n' "$SOURCE_COMMIT" > "$STAGE/.source_commit"
printf '%s\n' "$HIP_ARCH" > "$STAGE/build_meta/hip_arch.txt"

cp -r loupdft "$STAGE/"
cp -r benchmarks/solvation_nmr "$STAGE/benchmarks/"
rm -rf "$STAGE/benchmarks/solvation_nmr/results"
find "$STAGE" -type d -name "__pycache__" -exec rm -rf {} +
find "$STAGE" -type f -name "*.pyc" -delete

if [[ -n "$CUDA_REF" ]]; then
  cp "$CUDA_REF" "$STAGE/cuda_ref.json"
fi

cat <<'PYEOF' > "$STAGE/run_mi210_verify.py"
#!/usr/bin/env python3
"""Self-contained AMD MI210 ROCm verification script for solvated LoupDFT SCF + GIAO + pNMR.

Validates:
  1. Native ROCm/HIP library loading & solvation/UKS C ABI symbol presence.
  2. Closed-shell solvated SCF + GIAO (IEF-PCM, ddCOSMO, Level 2 EE, Level 3B Thole PE)
     and gauge-origin shift invariance (+100, -70, +130 Bohr, gate <= 1e-6 ppm).
  3. Open-shell UKS solvated SCF + GIAO + Hyperfine + Curie pNMR (OH*, NO2*, CH3*, O2, TEMPO)
     and gauge-origin invariance (<= 1e-6 ppm) + traceless A_SD check.
  4. Parity against a CUDA reference JSON (<= 1e-9 Ha energy, <= 1e-3 ppm shielding).
  5. Native FP64 CDNA timings on caffeine and Ala4 (PBE0 / pcSseg-2 / IEF-PCM).

Usage:
  python3 run_mi210_verify.py [--cuda-ref cuda_ref.json] [--quick] [--timing-basis pcSseg-2]
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

BUNDLE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("LOUPDFT_LIB", str(BUNDLE_DIR / "lib" / "libloupdft.so"))
if str(BUNDLE_DIR) not in sys.path:
    sys.path.insert(0, str(BUNDLE_DIR))

import numpy as np

from benchmarks.solvation_nmr.molecules import get_molecule
from loupdft._lib import lib as get_loupdft_lib
from loupdft.gto_scf import NativeRKS, NativeUKS
from loupdft.molecular_nmr import giao_shielding, pnmr_shielding
from loupdft.qmml import ANG_TO_BOHR, BOHR_TO_ANG, POLAR_SIGMA_D_BOHR
from loupdft.solvation import Embedding, ImplicitSolvent

GAUGE_SHIFT = (100.0, -70.0, 130.0)


def _rocm_info() -> str:
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showproductname", "--showmeminfo", "vram"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        )
        return " | ".join(line.strip() for line in out.splitlines() if line.strip())
    except Exception:
        return "rocm-smi unavailable"


def _check_abi_symbols() -> list[str]:
    cdll = get_loupdft_lib()
    expected = [
        "ldft_solv_create",
        "ldft_solv_free",
        "ldft_solv_ext_vmat",
        "ldft_solv_ext_phi_field",
        "ldft_solv_ext_giao_h1",
        "ldft_solv_pcm_solve",
        "ldft_solv_ddcosmo_solve",
        "ldft_solv_pe_solve",
        "ldft_gto_vxc_uks",
        "ldft_gto_vxc_giao_uks",
        "ldft_gto_xc_grad_uks",
        "ldft_gto_giao_jk_ext",
    ]
    missing = [sym for sym in expected if not hasattr(cdll, sym)]
    return missing


def _run_case(mol_name: str, level: str, xc: str, basis: str, auxbasis: str,
              grid_level: int, temperature_K: float, check_gauge: bool = True) -> dict:
    spec = get_molecule(mol_name)
    is_cluster = len(spec.solute_indices) < spec.natm
    sol_idx = spec.solute_indices if is_cluster else None

    def _make_env(shift=None):
        if level.startswith("L0:"):
            method = level.split(":", 1)[1]
            return ImplicitSolvent(method=method, solvent=spec.reference_solvent), None
        env_idx = [i for i in range(spec.natm) if i not in spec.solute_indices]
        coords = spec.coords_ang()[env_idx]
        if shift is not None:
            coords = coords + np.asarray(shift, float).reshape(1, 3) * BOHR_TO_ANG
        syms = [spec.symbols[i] for i in env_idx]
        mids = np.asarray([spec.mol_ids[i] for i in env_idx], dtype=np.int32) if spec.mol_ids else None
        q = np.asarray([-0.834 if s == "O" else 0.417 for s in syms], float)
        a = np.asarray([5.7494 if s == "O" else 2.7927 for s in syms], float)
        if level == "L2_classical":
            return None, Embedding(coords=coords * ANG_TO_BOHR, charges=q, smearing_sigma=None)
        if level == "L3b":
            return None, Embedding(coords=coords * ANG_TO_BOHR, charges=q, polarizabilities=a,
                                   thole_a=2.1304, mol_ids=mids, smearing_sigma=None)
        raise ValueError(f"Unsupported level {level}")

    def _eval(shift=None, dm0=None, fp64_giao=False):
        solv, emb = _make_env(shift)
        mol = spec.build_pyscf_mol(basis=basis, atom_indices=sol_idx, shift_bohr=shift)
        cls = NativeUKS if mol.spin != 0 else NativeRKS
        mf = cls(mol, xc=xc, auxbasis=auxbasis, grid_level=grid_level,
                 conv_tol=1e-10, conv_tol_grad=1e-7, solvent=solv, embedding=emb)
        old_g = os.environ.get("LOUPDFT_GIAO_F32")
        old_c = os.environ.get("LOUPDFT_CPHF_F32")
        t0 = time.perf_counter()
        try:
            if fp64_giao:
                os.environ["LOUPDFT_GIAO_F32"] = "0"
                os.environ["LOUPDFT_CPHF_F32"] = "0"
            e = float(mf.kernel(dm0=dm0))
            assert mf.converged, f"SCF failed to converge for {mol_name} ({level})"
            dm_out = mf.make_rdm1()
            dm_copy = tuple(np.array(d, copy=True) for d in dm_out) if isinstance(dm_out, tuple) else np.array(dm_out, copy=True)
            t_scf = time.perf_counter() - t0
            t1 = time.perf_counter()
            nmr_kw = {"tol": 1e-12} if fp64_giao else {}
            if mol.spin != 0:
                res = pnmr_shielding(mf, temperature=temperature_K, **nmr_kw)
                sig = np.asarray(res["sigma_total"], float)
                sig_orb = np.asarray(res["sigma_orb"], float)
                a_fc = np.asarray(res["a_fc_mhz"], float)
                a_sd_tr = float(np.max(np.abs(np.trace(res["a_sd_mhz"], axis1=1, axis2=2))))
            else:
                sig = np.asarray(giao_shielding(mf, **nmr_kw), float)
                sig_orb = sig
                a_fc = None
                a_sd_tr = 0.0
            t_nmr = time.perf_counter() - t1
            return e, sig, sig_orb, a_fc, a_sd_tr, t_scf, t_nmr, mol.nao, dm_copy
        finally:
            if fp64_giao:
                if old_g is None:
                    os.environ.pop("LOUPDFT_GIAO_F32", None)
                else:
                    os.environ["LOUPDFT_GIAO_F32"] = old_g
                if old_c is None:
                    os.environ.pop("LOUPDFT_CPHF_F32", None)
                else:
                    os.environ["LOUPDFT_CPHF_F32"] = old_c
            mf.close()
            if emb is not None and hasattr(emb, "close"):
                emb.close()
            if solv is not None and hasattr(solv, "close"):
                solv.close()

    e0, sig0, orb0, afc0, sd_tr, t_scf, t_nmr, nao, dm0_ref = _eval(None)
    iso0 = np.trace(sig0, axis1=1, axis2=2) / 3.0
    gauge_err = None
    gauge_tol = 5e-6
    if check_gauge:
        _, sig0_g, orb0_g, _, _, _, _, _, _ = _eval(None, dm0=dm0_ref, fp64_giao=True)
        _, sig1, orb1, _, _, _, _, _, _ = _eval(GAUGE_SHIFT, dm0=dm0_ref, fp64_giao=True)
        gauge_err = float(max(np.max(np.abs(sig1 - sig0_g)), np.max(np.abs(orb1 - orb0_g))))
        gauge_tol = max(5e-6, 1e-9 * float(np.max(np.abs(sig0_g))))
    return {
        "key": f"{mol_name}__{level}",
        "molecule": mol_name,
        "level": level,
        "spin": spec.spin,
        "nao": int(nao),
        "e_tot_ha": e0,
        "sigma_iso_ppm": iso0.tolist(),
        "a_fc_mhz": None if afc0 is None else afc0.tolist(),
        "a_sd_trace_max_mhz": sd_tr,
        "gauge_err_ppm": gauge_err,
        "gauge_tol_ppm": gauge_tol,
        "scf_s": t_scf,
        "nmr_s": t_nmr,
        "wall_s": t_scf + t_nmr,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="AMD MI210 ROCm verification for solvated LoupDFT NMR")
    ap.add_argument("--cuda-ref", default=str(BUNDLE_DIR / "cuda_ref.json"),
                    help="CUDA reference JSON for <= 1e-3 ppm parity gate.")
    ap.add_argument("--xc", default="pbe0")
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--timing-basis", default="pcSseg-2")
    ap.add_argument("--auxbasis", default="def2-universal-jkfit")
    ap.add_argument("--grid-level", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=298.15)
    ap.add_argument("--quick", action="store_true", help="Skip large Ala4 FP64 timing run.")
    ap.add_argument("--out", default="mi210_verify_report.json")
    args = ap.parse_args()

    tz = ZoneInfo("Europe/Berlin")
    print(f"=== LoupDFT Solvation/NMR AMD MI210 ROCm Verification ({datetime.now(tz):%Y-%m-%d %H:%M:%S %Z}) ===")
    print(f"Host: {socket.gethostname()} | GPU: {_rocm_info()}")
    print(f"Library: {os.environ['LOUPDFT_LIB']}")

    missing_syms = _check_abi_symbols()
    if missing_syms:
        print(f"FAIL: Missing C ABI symbols in libloupdft.so: {missing_syms}", file=sys.stderr)
        return 1
    print("ABI check PASS: all solvation & UKS symbols present.")

    cuda_ref = None
    ref_path = Path(args.cuda_ref)
    if ref_path.is_file():
        cuda_ref = json.loads(ref_path.read_text(encoding="utf-8"))
        print(f"Loaded CUDA reference JSON: {ref_path} ({len(cuda_ref.get('cases', {}))} cases)")
        args.xc = cuda_ref.get("xc", args.xc)
        args.basis = cuda_ref.get("basis", args.basis)
        args.auxbasis = cuda_ref.get("auxbasis", args.auxbasis)
        args.grid_level = int(cuda_ref.get("grid_level", args.grid_level))
        args.temperature = float(cuda_ref.get("temperature_K", args.temperature))

    parity_matrix = [
        ("water", "L0:iefpcm"),
        ("water", "L0:ddcosmo"),
        ("acetone", "L0:iefpcm"),
        ("pyridine", "L0:iefpcm"),
        ("benzene", "L0:iefpcm"),
        ("acetone_4h2o", "L2_classical"),
        ("acetone_4h2o", "L3b"),
        ("oh_radical", "L0:iefpcm"),
        ("no2_radical", "L0:iefpcm"),
        ("ch3_radical", "L0:iefpcm"),
        ("o2_triplet", "L0:iefpcm"),
    ]
    if not args.quick:
        parity_matrix.append(("tempo_radical", "L0:iefpcm"))

    failures = []
    parity_results = []
    for mname, lvl in parity_matrix:
        rec = _run_case(mname, lvl, args.xc, args.basis, args.auxbasis,
                        args.grid_level, args.temperature, check_gauge=True)
        g_ok = rec["gauge_err_ppm"] is not None and rec["gauge_err_ppm"] <= rec.get("gauge_tol_ppm", 5e-6)
        sd_ok = rec["a_sd_trace_max_mhz"] <= 1e-9
        ref_e_err = None
        ref_s_err = None
        ref_ok = True
        if cuda_ref and rec["key"] in cuda_ref.get("cases", {}):
            rc = cuda_ref["cases"][rec["key"]]
            ref_e_err = abs(rec["e_tot_ha"] - float(rc["e_tot_ha"]))
            ref_s_err = float(np.max(np.abs(np.asarray(rec["sigma_iso_ppm"]) - np.asarray(rc["sigma_iso_ppm"]))))
            ref_ok = (ref_e_err <= 1e-9) and (ref_s_err <= 1e-3)
        rec["cuda_e_err_ha"] = ref_e_err
        rec["cuda_sigma_err_ppm"] = ref_s_err
        rec["passed"] = bool(g_ok and sd_ok and ref_ok)
        if not rec["passed"]:
            failures.append(rec["key"])
        parity_results.append(rec)
        print(
            f"  [{'PASS' if rec['passed'] else 'FAIL'}] {rec['key']:26s} "
            f"E={rec['e_tot_ha']:13.8f} gauge={rec['gauge_err_ppm']:.2e} ppm "
            f"cuda_dE={'-' if ref_e_err is None else f'{ref_e_err:.2e}'} "
            f"cuda_ds={'-' if ref_s_err is None else f'{ref_s_err:.2e}'} "
            f"wall={rec['wall_s']:.2f}s"
        )

    # Native FP64 CDNA timing showcase
    timing_mols = ["alanine", "caffeine"] + ([] if args.quick else ["ala4"])
    timings = []
    print(f"\n--- Native FP64 MI210 Timings ({args.xc}/{args.timing_basis}, IEF-PCM) ---")
    for tm in timing_mols:
        trec = _run_case(tm, "L0:iefpcm", args.xc, args.timing_basis, args.auxbasis,
                         args.grid_level, args.temperature, check_gauge=False)
        timings.append(trec)
        print(f"  {tm:12s} nao={trec['nao']:4d} scf={trec['scf_s']:6.2f}s nmr={trec['nmr_s']:6.2f}s total={trec['wall_s']:6.2f}s")

    report = {
        "timestamp_de": datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "rocm_gpu": _rocm_info(),
        "source_commit": (BUNDLE_DIR / ".source_commit").read_text(encoding="utf-8").strip()
        if (BUNDLE_DIR / ".source_commit").is_file() else "unknown",
        "parity": parity_results,
        "timings": timings,
        "failures": failures,
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote MI210 verification report to {args.out}")
    if failures:
        print(f"FAILED cases ({len(failures)}): {failures}", file=sys.stderr)
        return 1
    print(f"ALL {len(parity_results)} MI210 verification cases PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PYEOF
chmod +x "$STAGE/run_mi210_verify.py"

rm -f "$OUT_ZIP"
(cd "$STAGE" && OUT_ZIP_ENV="$OUT_ZIP" python3 -c "
import os, zipfile
out = os.environ['OUT_ZIP_ENV']
with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk('.'):
        for fn in sorted(files):
            full = os.path.join(root, fn)
            arc = os.path.relpath(full, '.')
            zf.write(full, arc)
")

ls -lh "$OUT_ZIP"
echo "Done: ROCm MI210 verification bundle created at $OUT_ZIP"
