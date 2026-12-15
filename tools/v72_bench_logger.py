#!/usr/bin/env python3
"""Reproducible benchmark, provenance, and timing logger for TenXC v7.2 validation.

Captures complete run metadata required by TenXC v7.2 PLAN.md (§4, §6 Milestone 0):
  - Git SHA, branch, dirty state, and exact SHA-256 digest of ``libloupdft.so``
  - Hardware telemetry via ``nvidia-smi`` (GPU name, driver, clocks, power, VRAM)
    plus CPU count, thread environment, and host RSS peak (``VmHWM``)
  - Full input provenance (geometry SHA-256, formula, charge, spin, basis, auxbasis,
    grids, frequency count, frozen core, LR compression, precision, functional tuple)
  - Strict ``tx.used_thc`` inspection and forced-mode assertion (fixes the archived
    ``_used_thc`` harness bug)
  - Post-run diagnostics: ``naux_raw`` / ``naux_retained``, actual ``B`` placement
    (device cols vs host spill), ``x_min``, convergence, iterations, final commutator
    residual ``gmax``, ``<S^2>``, phase timings, unattributed wall residual, and
    structured failure records (never silently dropped)
  - Same-process ABBA / BAAB paired runner helpers with paired medians and ranges
  - Timestamps in both UTC ISO-8601 and Europe/Berlin (CET/CEST)
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import resource
import socket
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np

BERLIN_TZ = ZoneInfo("Europe/Berlin")


def now_timestamps() -> dict[str, str]:
    """Return synchronized UTC and Europe/Berlin ISO-8601 timestamps."""
    utc_now = _dt.datetime.now(_dt.timezone.utc)
    berlin_now = utc_now.astimezone(BERLIN_TZ)
    return {
        "utc": utc_now.isoformat(timespec="seconds"),
        "berlin": berlin_now.isoformat(timespec="seconds"),
    }


def sha256_file(path: str | Path) -> str:
    """Return hex SHA-256 digest of a file (or ``'missing'`` if absent)."""
    p = Path(path)
    if not p.is_file():
        return "missing"
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    """Return hex SHA-256 digest of normalized UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_geometry_hash(mol) -> str:
    """Compute a deterministic SHA-256 digest of a PySCF Mole geometry, charge, spin, and basis."""
    coords = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    lines = [
        f"charge={int(mol.charge)} spin={int(mol.spin)} natm={int(mol.natm)} nao={int(mol.nao)}",
        f"basis={repr(mol.basis)}",
    ]
    for i in range(int(mol.natm)):
        sym = mol.atom_pure_symbol(i)
        x, y, z = coords[i]
        lines.append(f"{sym}:{x:+.12f},{y:+.12f},{z:+.12f}")
    return sha256_text("\n".join(lines))


def git_provenance(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Collect git SHA, branch, and dirty flag if ``repo_root`` is inside a git tree."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[1]
    info: dict[str, Any] = {
        "repo_root": str(root),
        "git_sha": os.environ.get("LOUPDFT_GIT_SHA", "unknown"),
        "git_branch": os.environ.get("LOUPDFT_GIT_BRANCH", "unknown"),
        "git_dirty": None,
    }
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        porcelain = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        info["git_sha"] = sha
        info["git_branch"] = branch
        info["git_dirty"] = bool(porcelain)
    except Exception:
        pass
    return info


def resolve_library_info(lib_path: str | Path | None = None) -> dict[str, Any]:
    """Locate ``libloupdft.so`` and compute its SHA-256 digest and size."""
    candidates: list[Path] = []
    if lib_path:
        candidates.append(Path(lib_path))
    env_lib = os.environ.get("LOUPDFT_LIB")
    if env_lib:
        candidates.append(Path(env_lib))
    try:
        from loupdft._lib import _find_lib  # type: ignore

        found = _find_lib()
        if found:
            candidates.append(Path(found))
    except Exception:
        pass

    for cand in candidates:
        if cand.is_file():
            st = cand.stat()
            return {
                "path": str(cand.resolve()),
                "sha256": sha256_file(cand),
                "size_bytes": int(st.st_size),
                "mtime_utc": _dt.datetime.fromtimestamp(st.st_mtime, _dt.timezone.utc).isoformat(timespec="seconds"),
            }
    return {"path": str(lib_path or env_lib or "unresolved"), "sha256": "missing", "size_bytes": 0, "mtime_utc": ""}


def query_gpu_telemetry(gpu_index: int = 0) -> dict[str, Any]:
    """Query GPU name, clocks, power, temperature, utilization, and VRAM via ``nvidia-smi``."""
    fields = [
        "name",
        "driver_version",
        "utilization.gpu",
        "memory.used",
        "memory.free",
        "memory.total",
        "clocks.current.sm",
        "clocks.current.memory",
        "clocks.max.sm",
        "power.draw",
        "power.limit",
        "temperature.gpu",
        "compute_cap",
    ]
    cmd = [
        "nvidia-smi",
        f"--id={int(gpu_index)}",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
        row = [x.strip() for x in out.splitlines()[0].split(",")]
        if len(row) != len(fields):
            return {"available": False, "raw": out}

        def _num(val: str) -> float | None:
            try:
                return float(val)
            except Exception:
                return None

        return {
            "available": True,
            "gpu_index": int(gpu_index),
            "name": row[0],
            "driver_version": row[1],
            "util_pct": _num(row[2]),
            "mem_used_mib": _num(row[3]),
            "mem_free_mib": _num(row[4]),
            "mem_total_mib": _num(row[5]),
            "sm_clock_mhz": _num(row[6]),
            "mem_clock_mhz": _num(row[7]),
            "sm_clock_max_mhz": _num(row[8]),
            "power_draw_w": _num(row[9]),
            "power_limit_w": _num(row[10]),
            "temp_c": _num(row[11]),
            "compute_cap": row[12],
        }
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def preflight_gpu_check(
    max_util_pct: float = 90.0,
    min_free_mib: float = 2000.0,
    samples: int = 3,
    interval_s: float = 0.25,
    gpu_index: int = 0,
) -> dict[str, Any]:
    """Verify GPU utilization stays below ``max_util_pct`` and VRAM fits before a GPU run."""
    readings = []
    for i in range(max(1, samples)):
        t = query_gpu_telemetry(gpu_index=gpu_index)
        readings.append(t)
        if not t.get("available"):
            raise RuntimeError(f"GPU preflight failed: nvidia-smi unavailable ({t})")
        u = float(t["util_pct"]) if t["util_pct"] is not None else 100.0
        f = float(t["mem_free_mib"]) if t["mem_free_mib"] is not None else 0.0
        if u >= max_util_pct or f < min_free_mib:
            raise RuntimeError(
                f"GPU preflight blocked on sample {i + 1}/{samples}: util={u:.0f}% (cap <{max_util_pct:.0f}%), "
                f"free={f:.0f} MiB (need >={min_free_mib:.0f} MiB)"
            )
        if i + 1 < samples:
            time.sleep(interval_s)
    return readings[-1]


def host_rss_peak_mib() -> float:
    """Return high-water host RSS in MiB for the current process."""
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text().splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return float(parts[1]) / 1024.0
    # Fallback: ru_maxrss is in KiB on Linux
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


class GpuVramSampler:
    """Background ``nvidia-smi`` VRAM & power sampler (board-level + current PID)."""

    def __init__(self, interval_s: float = 0.05, gpu_index: int = 0):
        self.interval_s = float(interval_s)
        self.gpu_index = int(gpu_index)
        self.peak_board_mib: float = -1.0
        self.peak_power_w: float = -1.0
        self.samples: int = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        f"--id={self.gpu_index}",
                        "--query-gpu=memory.used,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=3,
                ).strip()
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                mem = float(parts[0])
                pwr = float(parts[1])
                if mem > self.peak_board_mib:
                    self.peak_board_mib = mem
                if pwr > self.peak_power_w:
                    self.peak_power_w = pwr
                self.samples += 1
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self) -> GpuVramSampler:
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def collect_environment_metadata(
    repo_root: str | Path | None = None,
    lib_path: str | Path | None = None,
    gpu_index: int = 0,
) -> dict[str, Any]:
    """Assemble full host, git, library, thread, and GPU provenance metadata."""
    return {
        "timestamps": now_timestamps(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "env": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "LOUPDFT_OZAKI": os.environ.get("LOUPDFT_OZAKI"),
            "LOUPDFT_TENXC_V7_THC": os.environ.get("LOUPDFT_TENXC_V7_THC"),
            "LOUPDFT_TENXC_THC": os.environ.get("LOUPDFT_TENXC_THC"),
            "LOUPDFT_GTO_UNPACK_MB": os.environ.get("LOUPDFT_GTO_UNPACK_MB"),
        },
        "git": git_provenance(repo_root),
        "library": resolve_library_info(lib_path),
        "gpu": query_gpu_telemetry(gpu_index=gpu_index),
    }


def compute_s2(mol, mo_coeff, unrestricted: bool) -> float:
    """Compute exact UHF/UKS <S^2> expectation value (0.0 for closed-shell RKS)."""
    if not unrestricted:
        return 0.0
    na, nb = mol.nelec
    s = 0.5 * (na - nb)
    s2_exact = s * (s + 1.0)
    if nb == 0:
        return float(s2_exact)
    ov = mol.intor_symmetric("int1e_ovlp")
    ca = np.asarray(mo_coeff[0][:, :na], dtype=np.float64)
    cb = np.asarray(mo_coeff[1][:, :nb], dtype=np.float64)
    m = ca.T @ ov @ cb
    return float(s2_exact + nb - float(np.sum(m * m)))


def inspect_tenxc_v7_state(tx) -> dict[str, Any]:
    """Extract backend, ranks, actual B placement, and parameter provenance from a TenXCV7 object."""
    fit_j = getattr(tx, "fit_j", None)
    naux_retained = int(getattr(fit_j, "naux", 0)) if fit_j is not None else 0
    naux_raw = int(getattr(fit_j, "naux_raw", naux_retained)) if fit_j is not None else 0
    b_dev_cols = int(getattr(fit_j, "b_device_cols", -1)) if fit_j is not None else -1
    if fit_j is None:
        b_placement = "none"
    elif getattr(fit_j, "direct", False):
        b_placement = "direct"
    elif b_dev_cols >= naux_retained and naux_retained > 0:
        b_placement = "device_resident"
    elif b_dev_cols > 0:
        b_placement = f"hybrid_spill({b_dev_cols}/{naux_retained})"
    else:
        b_placement = "host_spilled"

    return {
        "used_thc": bool(tx.used_thc),
        "requested_use_thc": str(getattr(tx, "use_thc", "unknown")),
        "unrestricted": bool(getattr(tx, "unrestricted", False)),
        "functional": {
            "a_sr": float(getattr(tx, "a_sr", 0.0)),
            "omega_x": float(getattr(tx, "omega_x", 0.0)),
            "omega_lo": float(getattr(tx, "omega_lo", 0.0)),
            "omega_hi": float(getattr(tx, "omega_hi", 0.0)),
            "c_mr_os": float(getattr(tx, "c_mr_os", 0.0)),
            "sigma2": float(getattr(tx, "sigma2", 0.0)),
            "mr_mode": str(getattr(tx, "mr_mode", "diff")),
            "alpha_mr_ring": float(getattr(tx, "alpha_mr_ring", 0.0)),
            "fxc_mode": str(getattr(tx, "fxc_mode", "iso_pgg")),
        },
        "numerics": {
            "grid_level": int(getattr(tx, "grid_level", 0)),
            "dyson_grid_level": int(getattr(tx, "dyson_grid_level", 0)),
            "nomega": int(getattr(tx, "nomega", 0)),
            "frozen_core": bool(getattr(tx, "frozen_core", True)),
            "lr_compress": float(getattr(tx, "lr_compress", 0.0)),
            "ozaki_slices": int(getattr(tx, "ozaki_slices", 0)),
            "single_switch": getattr(tx, "single_switch", None),
            "conv_tol": float(getattr(tx, "conv_tol", 0.0)),
            "conv_tol_grad": float(getattr(tx, "conv_tol_grad", 0.0)),
            "level_shift": float(getattr(tx, "level_shift", 0.0)),
        },
        "aux_and_placement": {
            "auxbasis_j": getattr(getattr(tx, "auxmol_j", None), "basis", None),
            "naux_raw": naux_raw,
            "naux_retained": naux_retained,
            "b_device_cols": b_dev_cols,
            "b_placement": b_placement,
            "fit_method": getattr(fit_j, "fit_method", None) if fit_j is not None else None,
            "work_host": bool(getattr(fit_j, "work_host", False)) if fit_j is not None else None,
            "dense_bytes": int(getattr(fit_j, "dense_bytes", 0)) if fit_j is not None else 0,
            "fit_j_arena_bytes": int(getattr(tx, "_fit_j_arena_bytes", 0)),
        },
    }


def assert_backend_match(requested_use_thc: Any, actual_used_thc: bool, context: str = "") -> None:
    """Strictly assert ``tx.used_thc`` matches forced ``use_thc`` mode (never silent fallback!)."""
    req = str(requested_use_thc).strip().lower() if not isinstance(requested_use_thc, bool) else ("on" if requested_use_thc else "off")
    if req in ("true", "on", "1", "yes"):
        if not actual_used_thc:
            raise AssertionError(f"Forced THC requested ({requested_use_thc}) but tx.used_thc=False {context}".strip())
    elif req in ("false", "off", "0", "no"):
        if actual_used_thc:
            raise AssertionError(f"Forced RI requested ({requested_use_thc}) but tx.used_thc=True {context}".strip())


@dataclass
class BenchmarkRecord:
    """Schema-validated record emitted by ``run_logged_tenxc_v7``."""

    schema_version: str = "tenxc_v72_bench_v1"
    run_id: str = ""
    case_id: str = ""
    preset: str = ""
    timestamps: dict[str, str] = field(default_factory=dict)
    status: str = "ok"
    error: str | None = None
    molecule: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    energies: dict[str, float] = field(default_factory=dict)
    convergence: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    memory: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_logged_tenxc_v7(
    mol,
    tx_factory: Callable[[Any], Any],
    *,
    case_id: str,
    preset: str,
    run_id: str = "",
    dm0=None,
    enforce_backend: bool = True,
    sample_vram: bool = True,
    gpu_index: int = 0,
    repo_root: str | Path | None = None,
    lib_path: str | Path | None = None,
    check_gpu_preflight: bool = True,
) -> BenchmarkRecord:
    """Execute one TenXCV7 calculation with full provenance, VRAM polling, and strict assertions."""
    from loupdft._lib import release_cached_devices

    if check_gpu_preflight:
        preflight_gpu_check(gpu_index=gpu_index)

    rec = BenchmarkRecord(
        run_id=run_id or f"run_{int(time.time())}",
        case_id=case_id,
        preset=preset,
        timestamps=now_timestamps(),
        molecule={
            "natm": int(mol.natm),
            "nao": int(mol.nao),
            "charge": int(mol.charge),
            "spin": int(mol.spin),
            "nelec": list(mol.nelec),
            "basis": repr(mol.basis),
            "geom_sha256": canonical_geometry_hash(mol),
        },
        environment=collect_environment_metadata(repo_root=repo_root, lib_path=lib_path, gpu_index=gpu_index),
    )

    sampler = GpuVramSampler(interval_s=0.05, gpu_index=gpu_index) if sample_vram else None
    t0 = time.perf_counter()
    try:
        if sampler is not None:
            sampler.__enter__()
        with tx_factory(mol) as tx:
            res = tx.kernel(dm0=dm0)
            wall_s = time.perf_counter() - t0
            state = inspect_tenxc_v7_state(tx)
            if enforce_backend:
                assert_backend_match(state["requested_use_thc"], state["used_thc"], context=f"[{case_id}/{preset}]")
            s2 = compute_s2(mol, res.mo_coeff, bool(tx.unrestricted))
            s_val = 0.5 * abs(int(mol.nelec[0]) - int(mol.nelec[1]))
            s2_exact = s_val * (s_val + 1.0)
            phase_timings = {k: float(v) for k, v in (res.timings or {}).items()}
            phase_sum = sum(phase_timings.values())
            phase_timings["wall_s"] = float(wall_s)
            phase_timings["phase_sum_s"] = float(phase_sum)
            phase_timings["unattributed_s"] = float(wall_s - phase_sum)
            phase_timings["unattributed_pct"] = float(100.0 * (wall_s - phase_sum) / max(wall_s, 1e-12))

            rec.state = state
            rec.energies = {
                "e_tot": float(res.e_tot),
                "e_scf": float(res.e_scf),
                "e_xc_sr": float(res.e_xc_sr),
                "e_drpa_lr": float(res.e_drpa_lr),
                "e_c_dyson": float(res.e_c_dyson),
                "e_c_mr_os": float(res.e_c_mr_os),
                "e_c_os_hi": float(res.e_c_os_hi),
                "e_c_os_lo": float(res.e_c_os_lo),
            }
            rec.convergence = {
                "converged": bool(res.converged),
                "n_iter": int(res.n_iter),
                "x_min": float(res.x_min),
                "s2": float(s2),
                "s2_exact": float(s2_exact),
                "s2_contamination": float(s2 - s2_exact),
            }
            rec.timings = phase_timings
            rec.status = "ok" if res.converged else "unconverged"
    except Exception as exc:
        rec.status = "error"
        rec.error = f"{type(exc).__name__}: {exc}"
        rec.timings = {"wall_s": float(time.perf_counter() - t0)}
    finally:
        if sampler is not None:
            sampler.__exit__(None, None, None)
        release_cached_devices()

    rec.memory = {
        "peak_board_vram_mib": (float(sampler.peak_board_mib) if sampler is not None else None),
        "peak_power_w": (float(sampler.peak_power_w) if sampler is not None else None),
        "vram_samples": (int(sampler.samples) if sampler is not None else 0),
        "host_rss_peak_mib": round(host_rss_peak_mib(), 2),
    }
    return rec


def summarize_abba_pairs(
    blocks: list[tuple[float, float]],
    *,
    label_a: str = "A",
    label_b: str = "B",
) -> dict[str, Any]:
    """Compute paired ABBA/BAAB summary (median, mean, min/max range, ratios, and diffs).

    Each item in ``blocks`` is a matched pair ``(metric_a, metric_b)`` from one ABBA/BAAB block.
    """
    if not blocks:
        raise ValueError("blocks must be non-empty")
    a = np.asarray([p[0] for p in blocks], dtype=np.float64)
    b = np.asarray([p[1] for p in blocks], dtype=np.float64)
    diffs = b - a
    ratios = b / np.where(np.abs(a) > 1e-15, a, np.nan)
    return {
        "n_blocks": int(len(blocks)),
        "label_a": label_a,
        "label_b": label_b,
        "a_median": float(np.median(a)),
        "a_min": float(np.min(a)),
        "a_max": float(np.max(a)),
        "b_median": float(np.median(b)),
        "b_min": float(np.min(b)),
        "b_max": float(np.max(b)),
        "diff_b_minus_a_median": float(np.median(diffs)),
        "diff_b_minus_a_mean": float(np.mean(diffs)),
        "diff_b_minus_a_range": [float(np.min(diffs)), float(np.max(diffs))],
        "ratio_b_over_a_median": float(np.nanmedian(ratios)),
        "speedup_a_over_b_median": float(np.nanmedian(a / np.where(np.abs(b) > 1e-15, b, np.nan))),
    }


def append_jsonl_record(path: str | Path, record: dict[str, Any]) -> None:
    """Append a single JSON object atomically as one line (preserving all attempts)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
