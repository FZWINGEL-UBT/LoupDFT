#!/usr/bin/env python3
"""Time solvated GIAO NMR, MACE-POLAR embedding included, and record GPU memory across each calculation.

For each solute (amide fragments from tools/amide_fragments.py, or catalog molecules such as ala4) the script
puts a water shell of radius R around it and runs SCF + GIAO at each solvation level:

    gas   solute alone, on the fastest path the engine has for it
    gas0  solute alone with an empty embedding (no sites): the same SCF and CPHF path as the solvated levels
    pcm   implicit continuum (IEF-PCM by default)                                         Level 0
    l1    solute + first-shell waters in QM, inside the continuum                          Level 1
    l2c   static classical point charges (TIP3P-like) for the shell                       Level 2
    l2m   static MACE-POLAR-1 charges + dipoles, one MACE evaluation before the SCF       Level 2
    l3b   variational Thole polarizable embedding                                         Level 3B
    l3a   self-consistent MACE-POLAR-1, one MACE evaluation per SCF cycle                 Level 3A

--xc tenxc runs TenXC v4 (TenXC.v4 SCF, then correlated GIAO with dRPA + SR-MP2 response for closed shells) at
every level, solvent and embedding included; NMR time is then the correlated response. Any other shielding() xc
works as well.

Plain closed-shell RKS takes the GPU-resident SCF, the automatic fit/exchange profile and device CPHF;
any solvent or embedding object switches all three off (gto_scf.NativeRKS._plain_rks). So gas -> gas0 is the
cost of leaving the fast path, and gas0 -> any level the cost of the solvation model itself; summary.md shows
both ratios, and each record says which path its SCF (resident_scf, fit/K method) and CPHF (cphf_gpu) took.

gas, gas0, pcm and l1 run once per solute; l2c, l2m, l3b and l3a run once per shell radius (--shells). The waters
are placed on a jittered lattice of liquid density, not equilibrated: the timings and memory are
representative, the shieldings are not. Use LoupMD snapshots for the real thing.

Per calculation it records wall times for setup (building the embedding, MACE load), SCF, NMR and cleanup;
the SCF's and NMR's own sub-timings; SCF cycles; the number and time of MACE-POLAR calls and of embedding Fock
builds; and device memory: the baseline before the calculation, the peak in each phase and what is still held
after cleanup. Memory comes from sysfs (mem_info_vram_used, sampled every --interval s, all cards); the card
the process uses is identified by which one grows during the warm-up calculation. Without the amdgpu sysfs
files it falls back to rocm-smi (slower: short peaks can be missed).

    python tools/solv_nmr_timing.py --xyz frags/ --shells 6,9,12 -o timing/
    python tools/solv_nmr_timing.py --solute ala4 --levels gas,pcm,l3a --basis pcSseg-2 -o timing/
    python tools/solv_nmr_timing.py --xyz frags/ --dry-run          # system sizes only, no GPU, no loupdft
    python tools/solv_nmr_timing.py --report timing/                # rebuild summary.md from results.jsonl

Output in -o: results.jsonl (one line per calculation, written as it finishes), vram_timeline.csv
(time, phase, GiB per card), summary.md (medians over --repeat, time relative to gas, MACE share, peaks).
tools/solv_nmr_timing.sbatch runs it as a batch job (PBE0), tools/solv_nmr_timing_tenxc.sbatch with TenXC.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GIB = 2**30
ANG_TO_BOHR = 1.0 / 0.529177210903
ALL_LEVELS = ("gas", "gas0", "pcm", "l1", "l2c", "l3b", "l2m", "l3a")
SHELL_LEVELS = ("l2c", "l3b", "l2m", "l3a")
MACE_LEVELS = ("l2m", "l3a")
LEVEL_NAMES = {"gas": "gas phase", "gas0": "gas, solvated code path", "pcm": "L0 continuum", "l1": "L1 QM shell + continuum",
               "l2c": "L2 classical charges", "l2m": "L2 MACE-POLAR static", "l3b": "L3B Thole PE",
               "l3a": "L3A MACE-POLAR SCF"}


# --------------------------------------------------------------------------------------------------- systems
def read_xyz(path):
    lines = Path(path).read_text().splitlines()
    nat = int(lines[0].split()[0])
    try:
        meta = json.loads(lines[1])
    except (json.JSONDecodeError, IndexError):
        meta = {}
    sym, pos = [], []
    for ln in lines[2:2 + nat]:
        f = ln.split()
        sym.append(f[0].capitalize())
        pos.append([float(x) for x in f[1:4]])
    return sym, pos, meta if isinstance(meta, dict) else {}


def load_solutes(a):
    import numpy as np
    out = []
    files = []
    for p in a.xyz or []:
        p = Path(p)
        files += sorted(p.glob("*.xyz")) if p.is_dir() else [p]
    for f in files:
        sym, pos, meta = read_xyz(f)
        out.append(dict(name=f.stem, sym=sym, pos=np.asarray(pos, float), charge=int(meta.get("charge", 0)),
                        spin=int(meta.get("spin", 0)), core=meta.get("core")))
    names = a.solute or ([] if files else ["ala4"])
    if names:
        sys.path.insert(0, str(REPO))
        from benchmarks.solvation_nmr.molecules import get_molecule
        for n in names:
            m = get_molecule(n)
            out.append(dict(name=n, sym=list(m.symbols), pos=m.coords_ang(), charge=m.charge, spin=m.spin,
                            core=None))
    if not out:
        sys.exit("no solutes: give --xyz files/directories or --solute names")
    return out


def water_shell(sym, pos, radius, seed):
    """Waters whose O lies within radius (Angstrom) of any solute atom, on a jittered cubic lattice at liquid
    density (3.104 A spacing), randomly oriented, at least 2.6 A (O) / 2.1 A (H) from the solute.
    Returns (symbols, positions (n, 3), water ids (n,), O-to-nearest-solute-atom distance per water)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    pos = np.asarray(pos, float)
    lo, hi = pos.min(0) - radius - 1.0, pos.max(0) + radius + 1.0
    sp = 3.104
    axes = [np.arange(lo[k], hi[k], sp) for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    grid = grid + rng.uniform(-0.22, 0.22, grid.shape)
    d = np.linalg.norm(grid[:, None, :] - pos[None, :, :], axis=2)
    grid = grid[(d.min(1) <= radius) & (d.min(1) >= 2.6)]
    r_oh, half = 0.9572, math.radians(104.52 / 2)
    h_loc = np.array([[0.0, r_oh * math.sin(half), r_oh * math.cos(half)],
                      [0.0, -r_oh * math.sin(half), r_oh * math.cos(half)]])
    ws, wp, wid, wdist = [], [], [], []
    for o in grid:
        q, r = np.linalg.qr(rng.standard_normal((3, 3)))
        q *= np.sign(np.diag(r))
        hs = o + h_loc @ q.T
        if np.linalg.norm(hs[:, None, :] - pos[None, :, :], axis=2).min() < 2.1:
            continue
        k = len(wdist)
        ws += ["O", "H", "H"]
        wp += [o, hs[0], hs[1]]
        wid += [k + 1] * 3
        wdist.append(float(np.linalg.norm(pos - o, axis=1).min()))
    return ws, np.asarray(wp, float).reshape(-1, 3), np.asarray(wid, np.int32), np.asarray(wdist)


# ------------------------------------------------------------------------------------------------- GPU memory
def _kfd_gpu_nodes():
    base = Path("/sys/class/kfd/kfd/topology/nodes")
    nodes = []
    for d in sorted(base.iterdir(), key=lambda p: int(p.name)):
        try:
            if int((d / "gpu_id").read_text().strip() or 0) == 0:
                continue
            props = {}
            for ln in (d / "properties").read_text().splitlines():
                f = ln.split()
                if len(f) >= 2:
                    props[f[0]] = f[1]
            nodes.append(props)
        except (OSError, ValueError):
            continue
    return nodes


def sysfs_cards():
    """[(label, device dir)] for every AMD GPU in KFD order (= ROCm device order), or [] without sysfs."""
    try:
        cards = []
        for i, props in enumerate(_kfd_gpu_nodes()):
            dev = Path(f"/sys/class/drm/renderD{int(props['drm_render_minor'])}/device")
            if (dev / "mem_info_vram_used").exists():
                cards.append((str(i), dev, props.get("unique_id")))
        return cards
    except (OSError, KeyError, ValueError):
        return []


def physical_index(gpu):
    """Physical ROCm index of logical device `gpu` (ROCR/HIP/CUDA_VISIBLE_DEVICES aware)."""
    for v in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        if os.environ.get(v):
            vis = os.environ[v].split(",")
            if int(gpu) < len(vis):
                return vis[int(gpu)]
    return str(gpu)


class MemSampler(threading.Thread):
    """Samples device memory of every card (sysfs) or of one card (rocm-smi) every interval, tags each sample
    with the current phase, keeps per-phase peaks and writes a thinned timeline (a row when the phase
    changes, memory moves by >= 32 MiB, or 1 s has passed)."""

    def __init__(self, interval, timeline_path, phys, source):
        super().__init__(daemon=True)
        self.interval, self.stop = interval, threading.Event()
        self.phase = "start"
        self.peaks = {}          # phase -> [GiB per card]
        self.lock = threading.Lock()
        self.cards = sysfs_cards() if source in ("auto", "sysfs") else []
        if source == "sysfs" and not self.cards:
            sys.exit("--vram-source sysfs: no /sys/class/drm/renderD*/device/mem_info_vram_used")
        self.mode = "sysfs" if self.cards else "rocm-smi"
        if self.mode == "rocm-smi":
            self.cards = [(phys, None, None)]
            self.interval = max(interval, 0.5)
        self.labels = [c[0] for c in self.cards]
        self.own = None          # index into self.cards of the card this process uses (set after warm-up)
        if self.mode == "sysfs" and phys.upper().startswith("GPU-"):
            uid = str(int(phys[4:], 16))
            self.own = next((k for k, c in enumerate(self.cards) if c[2] == uid), None)
        elif self.mode == "sysfs" and phys.isdigit() and int(phys) < len(self.cards):
            self.own = int(phys)
        elif self.mode == "rocm-smi":
            self.own = 0
        self.guess = self.own
        self.f = open(timeline_path, "a", buffering=1)
        if self.f.tell() == 0:
            self.f.write("t_s,phase," + ",".join(f"gpu{lab}_gib" for lab in self.labels) + "\n")
        self.t0 = time.perf_counter()
        self._last = (None, None, -1e9)

    def read(self):
        if self.mode == "sysfs":
            out = []
            for _, dev, _ in self.cards:
                try:
                    out.append(int((dev / "mem_info_vram_used").read_text()) / GIB)
                except (OSError, ValueError):
                    out.append(float("nan"))
            return out
        try:
            r = subprocess.run(["rocm-smi", "-d", self.cards[0][0], "--showmeminfo", "vram", "--json"],
                               capture_output=True, text=True, timeout=20)
            card = next(v for k, v in json.loads(r.stdout).items() if k.lower().startswith("card"))
            used = next(float(v) for k, v in card.items() if "VRAM" in k and "Used" in k)
            return [used / GIB]
        except Exception:
            return [float("nan")]

    def total_gib(self):
        if self.mode != "sysfs" or self.own is None:
            return None
        try:
            return int((self.cards[self.own][1] / "mem_info_vram_total").read_text()) / GIB
        except (OSError, ValueError):
            return None

    def record(self, phase=None):
        v = self.read()
        ph = phase or self.phase
        with self.lock:   # the sampler thread and the main thread (baseline, after) both record
            t = time.perf_counter() - self.t0
            pk = self.peaks.setdefault(ph, [float("-inf")] * len(v))
            self.peaks[ph] = [max(a, b) for a, b in zip(pk, v)]
            lph, lv, lt = self._last
            own = self.own if self.own is not None else 0
            if ph != lph or t - lt >= 1.0 or lv is None or abs(v[own] - lv[own]) >= 1 / 32:
                self.f.write(f"{t:.3f},{ph}," + ",".join(f"{x:.4f}" for x in v) + "\n")
                self._last = (ph, v, t)
        return v

    def run(self):
        while not self.stop.is_set():
            self.record()
            self.stop.wait(self.interval)

    def peak(self, phase):
        with self.lock:
            pk = self.peaks.get(phase)
        if pk is None or self.own is None:
            return None
        x = pk[self.own]
        return None if not math.isfinite(x) else round(x, 3)

    def close(self):
        self.stop.set()
        self.join()
        self.f.close()


# -------------------------------------------------------------------------------------------------- running
class TimedPolarizer:
    """Wraps PolarMacePolarizer: counts and times the per-SCF-cycle MACE-POLAR evaluations, delegates the rest
    (sigmas_bohr, needs_hessian, set_last_hess, recommended_conv_tol_ha, ...)."""

    def __init__(self, inner):
        self._inner, self.calls, self.seconds = inner, 0, 0.0

    def __call__(self, *args, **kw):
        t = time.perf_counter()
        try:
            return self._inner(*args, **kw)
        finally:
            self.calls += 1
            self.seconds += time.perf_counter() - t

    def __getattr__(self, name):
        return getattr(self._inner, name)


def setup_env(a):
    phys = physical_index(a.gpu)
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    if "LOUPDFT_LIB" not in os.environ:
        found = sorted((REPO / "build").rglob("libloupdft.so"), key=lambda q: ("gfx" not in str(q), str(q)))
        if not found:
            sys.exit(f"no libloupdft.so under {REPO / 'build'}; set LOUPDFT_LIB")
        os.environ["LOUPDFT_LIB"] = str(found[0])
    sys.path.insert(0, str(REPO))
    return phys


class Runner:
    def __init__(self, a, sampler):
        self.a, self.sm = a, sampler
        self.ff = None
        self.ff_load_s = None
        import numpy as np
        self.np = np

    def polar_ff(self):
        if self.ff is None:
            import loupmd as lm
            t = time.perf_counter()
            self.ff = lm.load(self.a.polar_model)
            self.ff_load_s = time.perf_counter() - t
            return self.ff, self.ff_load_s
        return self.ff, 0.0

    def build(self, level, sol, shell):
        """(qm symbols, qm positions, solvent, embedding, polarizer, info) for one level."""
        np = self.np
        from loupdft.solvation import Embedding, ImplicitSolvent
        sym, pos = list(sol["sym"]), sol["pos"]
        info = {}
        if level == "gas":
            return sym, pos, None, None, None, info
        if level == "gas0":
            return sym, pos, None, Embedding(coords=np.zeros((0, 3))), None, info
        if level == "pcm":
            return sym, pos, ImplicitSolvent(method=self.a.pcm, solvent="water"), None, None, info
        if level == "l1":
            ws, wp, wid, wd = shell
            near = [k for k in np.argsort(wd) if wd[k] <= self.a.l1_shell][: self.a.l1_max_waters or None]
            keep = np.isin(wid, np.asarray(near, np.int32) + 1)
            info["n_qm_waters"] = len(near)
            return (sym + [s for s, k in zip(ws, keep) if k], np.vstack([pos, wp[keep]]),
                    ImplicitSolvent(method=self.a.pcm, solvent="water"), None, None, info)
        ws, wp, wid, _ = shell
        bohr = wp * ANG_TO_BOHR
        sys.path.insert(0, str(REPO))
        from benchmarks.solvation_nmr.molecules import get_solvent
        water = get_solvent("water")   # the same charges and polarizabilities as the ablation benchmark
        q_cls = np.array([dict(water.point_charges)[s] for s in ws])
        if level == "l2c":
            return sym, pos, None, Embedding(coords=bohr, charges=q_cls, smearing_sigma=None), None, info
        if level == "l3b":
            alpha = np.array([dict(water.isotropic_alpha_bohr3)[s] for s in ws])
            emb = Embedding(coords=bohr, charges=q_cls, polarizabilities=alpha, thole_a=2.1304, mol_ids=wid,
                            smearing_sigma=None)
            return sym, pos, None, emb, None, info
        from loupdft.qmml import POLAR_SIGMA_D_BOHR, PolarMacePolarizer, _oneshot_polar_mace_multipoles
        ff, info["ff_load_s"] = self.polar_ff()
        if level == "l2m":
            t = time.perf_counter()
            q, d = _oneshot_polar_mace_multipoles(ff, ws, wp)
            info["mace_oneshot_s"] = time.perf_counter() - t
            emb = Embedding(coords=bohr, charges=q, dipoles=d, smearing_sigma=POLAR_SIGMA_D_BOHR)
            return sym, pos, None, emb, None, info
        pol = TimedPolarizer(PolarMacePolarizer(ff, solvent_species=ws, solvent_positions_ang=wp,
                                                mode=self.a.polar_mode))
        emb = Embedding(coords=bohr, charges=np.zeros(len(ws)), polarizer=pol, smearing_sigma=POLAR_SIGMA_D_BOHR)
        return sym, pos, None, emb, pol, info

    def run(self, run_id, level, sol, shell, radius, rep, warmup=False):
        a, sm, np = self.a, self.sm, self.np
        import loupdft.molecular_nmr as mn
        tag = f"{run_id}"
        sm.phase = f"{tag}:idle"
        time.sleep(max(2 * sm.interval, 0.2))
        base = sm.record(f"{tag}:baseline")
        rec = {"run": run_id, "solute": sol["name"], "level": level, "shell_A": radius, "repeat": rep,
               "warmup": warmup, "xc": a.xc, "basis": a.basis, "auxbasis": a.auxbasis, "grid": a.grid,
               "n_env_atoms": 0 if shell is None or level in ("gas", "pcm", "l1") else len(shell[0])}
        objs, mf, nmr = [], None, {}
        t_all = time.perf_counter()
        try:
            sm.phase = f"{tag}:setup"
            t = time.perf_counter()
            qsym, qpos, solvent, emb, pol, info = self.build(level, sol, shell)
            rec["setup_s"] = time.perf_counter() - t
            rec.update(info)
            objs = [o for o in (pol, emb, solvent) if o is not None]
            rec["n_qm_atoms"] = len(qsym)
            emb_t = {"calls": 0, "s": 0.0}
            if emb is not None:
                orig_vmat = emb.energy_vmat

                def vmat(*args, **kw):
                    t1 = time.perf_counter()
                    try:
                        return orig_vmat(*args, **kw)
                    finally:
                        emb_t["calls"] += 1
                        emb_t["s"] += time.perf_counter() - t1
                emb.energy_vmat = vmat
            # GIAO entry points: molecular_nmr.giao_shielding (PBE0 and other native functionals) and
            # TenXC.giao_shielding (TenXC: correlated dRPA/MP2 response, or GKS, which calls the former). Only
            # the outermost call is timed and asked for its parts.
            try:
                from loupdft.tenxc import TenXC
            except ImportError:   # only needed for --xc tenxc
                TenXC = type("NoTenXC", (), {"giao_shielding": None})
            orig_mn, orig_tx, depth = mn.giao_shielding, TenXC.giao_shielding, [0]

            def timed(fn):
                def inner(*args, **kw):
                    depth[0] += 1
                    outer = depth[0] == 1
                    if outer:
                        sm.phase = f"{tag}:nmr"
                        kw.setdefault("return_parts", True)
                        t1 = time.perf_counter()
                    try:
                        out = fn(*args, **kw)
                    finally:
                        if outer:
                            nmr["s"] = time.perf_counter() - t1
                        depth[0] -= 1
                    if outer and isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict):
                        out, parts = out
                        nmr["parts"] = {k: (v if isinstance(v, bool) else float(v))
                                        for k, v in (parts.get("timings") or {}).items()
                                        if isinstance(v, (int, float))}
                    return out
                return inner
            mn.giao_shielding = timed(orig_mn)
            if orig_tx is not None:
                TenXC.giao_shielding = timed(orig_tx)
            # self-consistent MACE-POLAR carries FP32 noise in the energy: NativeRKS raises its energy threshold
            # to the polarizer's recommended floor by itself, TenXC does not, so pass it explicitly
            conv = max(1e-10, float(getattr(pol, "recommended_conv_tol_ha", 0.0))) if pol is not None else 1e-10
            rec["conv_tol"] = conv
            sm.phase = f"{tag}:scf"
            t = time.perf_counter()
            try:
                _, iso, mf = mn.shielding(qsym, qpos, xc=a.xc, basis=a.basis, auxbasis=a.auxbasis,
                                          grid_level=a.grid, charge=sol["charge"], spin=sol["spin"],
                                          device="native", conv_tol=conv, return_mf=True,
                                          scf_options={"verbose": False}, solvent=solvent, embedding=emb)
            finally:
                mn.giao_shielding, TenXC.giao_shielding = orig_mn, orig_tx
            scf_nmr = time.perf_counter() - t
            rec["nmr_s"] = nmr.get("s")
            rec["scf_s"] = scf_nmr - (nmr.get("s") or 0.0)
            rec["nmr_timings"] = nmr.get("parts")
            rec["scf_timings"] = {k: float(v) for k, v in getattr(mf, "timings", {}).items()
                                  if isinstance(v, (int, float))}
            rec["cycles"] = int(getattr(mf, "cycles", -1))
            rec["e_tot"] = float(mf.e_tot)
            rec["nao"] = int(mf.mol.nao)
            rec["nelectron"] = int(mf.mol.nelectron)
            fit = getattr(mf, "fit", None)
            rec["path"] = {"resident_scf": getattr(mf, "resident_scf", None),
                           "fit_method": getattr(mf, "fit_method", None), "k_method": getattr(mf, "k_method", None),
                           "auto_profile": getattr(fit, "auto_reason", None),
                           "cphf_gpu": (nmr.get("parts") or {}).get("cphf_gpu"),
                           "scf_class": type(mf).__name__,
                           "nmr": "correlated" if any(k.startswith(("corr", "zvec")) for k in (nmr.get("parts") or {}))
                           else "gks"}
            if emb is not None:
                rec["emb_vmat_calls"], rec["emb_vmat_s"] = emb_t["calls"], emb_t["s"]
            if pol is not None:
                rec["mace_calls"], rec["mace_s"] = pol.calls, pol.seconds
            n_sol = len(sol["sym"])
            rec["iso_solute"] = [round(float(x), 4) for x in np.asarray(iso)[:n_sol]]
            if sol.get("core"):
                rec["iso_core"] = {k: round(float(iso[int(v)]), 4) for k, v in sol["core"].items()}
            rec["status"] = "ok"
        except Exception as e:   # noqa: BLE001 - one failure (e.g. device out of memory) must not end the run
            rec["status"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc(limit=6)
        finally:
            sm.phase = f"{tag}:close"
            t = time.perf_counter()
            for o in ([mf] if mf is not None else []) + objs:
                try:
                    getattr(o, "close", lambda: None)()
                except Exception:
                    pass
            mf = objs = None
            import gc
            gc.collect()
            rec["close_s"] = time.perf_counter() - t
            rec["total_s"] = time.perf_counter() - t_all
            sm.phase = f"{tag}:after"
            time.sleep(max(2 * sm.interval, 0.3))
            after = sm.record(f"{tag}:after")
        if warmup and sm.mode == "sysfs":
            pk = [sm.peaks.get(f"{tag}:{ph}") for ph in ("scf", "nmr")]
            pk = [max(x) for x in zip(*[q for q in pk if q])] if any(pk) else after
            grown = [x - y for x, y in zip(pk, base)]
            k = max(range(len(grown)), key=lambda i: grown[i] if math.isfinite(grown[i]) else -1)
            if grown[k] > 0.05:
                if sm.own is not None and k != sm.own:
                    print(f"!! memory grew on card {sm.labels[k]}, not on card {sm.labels[sm.own]} from the "
                          f"visible-devices mapping: using card {sm.labels[k]}", flush=True)
                sm.own = k
        rec["gpu_card"] = None if sm.own is None else sm.labels[sm.own]
        own = sm.own
        if own is not None:
            gib = lambda x: round(x, 3) if math.isfinite(x) else None   # noqa: E731
            rec["vram_baseline_gib"] = gib(base[own])
            for ph in ("setup", "scf", "nmr", "close"):
                rec[f"vram_peak_{ph}_gib"] = sm.peak(f"{tag}:{ph}")
            pk = [rec[f"vram_peak_{p}_gib"] for p in ("setup", "scf", "nmr") if rec.get(f"vram_peak_{p}_gib")]
            rec["vram_peak_gib"] = max(pk) if pk else None
            rec["vram_peak_delta_gib"] = gib(max(pk) - base[own]) if pk else None
            rec["vram_after_gib"] = gib(after[own])
            rec["vram_retained_gib"] = gib(after[own] - base[own])
        return rec


# ------------------------------------------------------------------------------------------------- report
def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return statistics.median(xs) if xs else None


def fmt(x, nd=1):
    return "–" if x is None else f"{x:.{nd}f}"


def report(out):
    out = Path(out)
    recs = [json.loads(ln) for ln in (out / "results.jsonl").read_text().splitlines() if ln.strip()]
    meta = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
    rows = [r for r in recs if not r.get("warmup")]
    L = [f"# Solvated NMR timing and GPU memory", ""]
    if meta:
        L += [f"- host `{meta.get('host')}`, GPU `{meta.get('gpu')}` ({fmt(meta.get('vram_total_gib'))} GiB), "
              f"memory from {meta.get('vram_source')} every {meta.get('interval')} s",
              f"- {meta.get('xc')}/{meta.get('basis')}, aux {meta.get('auxbasis')}, grid {meta.get('grid')}; "
              f"MACE model `{meta.get('polar_model')}` ({meta.get('polar_mode')}); commit `{meta.get('commit')}`",
              f"- library `{meta.get('lib')}`", ""]
    warm = [r for r in recs if r.get("warmup")]
    if warm:
        w = warm[0]
        L += [f"Warm-up (first calculation in the process, excluded below): {fmt(w.get('total_s'))} s total, "
              f"{fmt(w.get('scf_s'))} s SCF, {fmt(w.get('nmr_s'))} s NMR.", ""]
    fails = [r for r in recs if r.get("status") != "ok"]
    L += ["Times are medians over repeats, in seconds. ×gas / ×gas0: total time over the gas-phase total of "
          "the same solute on the fast path / on the solvated code path (see the docstring). Path: R = resident "
          "GPU SCF, H = host-loop SCF; then the fit and K method; c = CPHF on the GPU, h = on the host; corr = correlated GIAO (TenXC dRPA/MP2 response). Peak: highest device memory in setup/SCF/NMR (Δ: above the baseline before the "
          "calculation). Retained: still held after cleanup (a leak if it grows run to run). MACE: per-cycle "
          "MACE-POLAR calls (L3A) and their time; for L2 MACE, the one-shot evaluation.", ""]
    for sol in dict.fromkeys(r["solute"] for r in rows):
        rs = [r for r in rows if r["solute"] == sol and r.get("status") == "ok"]
        gas = med([r["total_s"] for r in rs if r["level"] == "gas"])
        gas0 = med([r["total_s"] for r in rs if r["level"] == "gas0"])
        L += [f"## {sol}", "",
              "| level | shell Å | env atoms | QM atoms | nao | path | cycles | setup | SCF | NMR | total | ×gas | "
              "×gas0 | MACE calls | MACE s | emb Fock s | peak GiB | Δ GiB | peak SCF | peak NMR | retained |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        keys = dict.fromkeys((r["level"], r["shell_A"]) for r in rs)
        for lv, sh in sorted(keys, key=lambda k: (ALL_LEVELS.index(k[0]), k[1] or 0)):
            g = [r for r in rs if r["level"] == lv and r["shell_A"] == sh]
            tot = med([r["total_s"] for r in g])
            mace_s = med([r.get("mace_s", r.get("mace_oneshot_s")) for r in g])
            pth = g[0].get("path") or {}
            path = "/".join([{True: "R", False: "H"}.get(pth.get("resident_scf"), "?"),
                             str(pth.get("fit_method") or "?"), str(pth.get("k_method") or "exact"),
                             {True: "c", False: "h"}.get(pth.get("cphf_gpu"), "?")]
                            + (["corr"] if pth.get("nmr") == "correlated" else []))
            L.append("| " + " | ".join([
                LEVEL_NAMES[lv], "–" if lv in ("gas", "gas0", "pcm") else fmt(sh, 0),
                str(g[0].get("n_env_atoms", 0)), str(g[0].get("n_qm_atoms")), str(g[0].get("nao")), path,
                fmt(med([r.get("cycles") for r in g]), 0), fmt(med([r.get("setup_s") for r in g]), 2),
                fmt(med([r.get("scf_s") for r in g])), fmt(med([r.get("nmr_s") for r in g])), fmt(tot),
                "–" if not (gas and tot) else f"{tot / gas:.2f}", "–" if not (gas0 and tot) else f"{tot / gas0:.2f}",
                fmt(med([r.get("mace_calls") for r in g]), 0) if lv == "l3a" else ("1" if lv == "l2m" else "–"),
                fmt(mace_s, 2), fmt(med([r.get("emb_vmat_s") for r in g]), 2),
                fmt(med([r.get("vram_peak_gib") for r in g]), 2), fmt(med([r.get("vram_peak_delta_gib") for r in g]), 2),
                fmt(med([r.get("vram_peak_scf_gib") for r in g]), 2), fmt(med([r.get("vram_peak_nmr_gib") for r in g]), 2),
                fmt(med([r.get("vram_retained_gib") for r in g]), 2)]) + " |")
        L.append("")
    if fails:
        L += ["## Failures", ""] + [f"- {r['run']} {r['solute']} {r['level']} shell {r['shell_A']}: "
                                    f"{r['status']}" for r in fails] + [""]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    return out / "summary.md"


# --------------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--xyz", nargs="*", help="solute .xyz files or directories of them (amide_fragments output: "
                   "line 2 JSON gives charge and core N/H)")
    p.add_argument("--solute", nargs="*", help="catalog molecules from benchmarks/solvation_nmr (default ala4 "
                   "when no --xyz)")
    p.add_argument("--levels", default=",".join(ALL_LEVELS), help=f"subset of {','.join(ALL_LEVELS)}")
    p.add_argument("--shells", default="6,9,12", help="water shell radii in Angstrom for l2c/l2m/l3b/l3a")
    p.add_argument("--l1-shell", type=float, default=3.5,
                   help="l1: waters with O within this of any solute atom go into the QM region (first shell)")
    p.add_argument("--l1-max-waters", type=int, default=0, help="l1: at most this many (closest), 0 = all")
    p.add_argument("--l1-max-qm-atoms", type=int, default=0,
                   help="skip l1 when solute + first-shell waters exceed this many atoms (0: never skip)")
    p.add_argument("--l1-from-shell", type=float, default=6.0, help="shell radius the l1 waters are taken from")
    p.add_argument("--xc", default="pbe0")
    p.add_argument("--basis", default="pcSseg-1")
    p.add_argument("--auxbasis", default="def2-universal-jkfit")
    p.add_argument("--grid", type=int, default=3)
    p.add_argument("--pcm", default="iefpcm", help="continuum for pcm and l1 (cpcm, iefpcm, smd, ddcosmo, ...)")
    p.add_argument("--polar-model", default=os.environ.get("POLAR_MODEL", "polar1-m"),
                   help="LoupMD MACE-POLAR-1 model: label (downloaded by LoupMD if missing) or path to a file")
    p.add_argument("--polar-mode", default="physical", choices=("physical", "variational"),
                   help="l3a coupling (the snapshot pipeline uses physical; variational adds the QM field "
                   "Hessian at every solvent site each cycle)")
    p.add_argument("--repeat", type=int, default=1, help="calculations per (solute, level, shell)")
    p.add_argument("--gpu", default="0", help="logical device index within the visible devices")
    p.add_argument("--interval", type=float, default=0.05, help="memory sampling interval in s (sysfs)")
    p.add_argument("--vram-source", default="auto", choices=("auto", "sysfs", "rocm-smi"))
    p.add_argument("--budget", type=float, default=0.0,
                   help="seconds; skip calculations predicted to overrun it (0: no limit)")
    p.add_argument("--deadline", type=float, default=0.0,
                   help="Unix time by which to stop (overrides --budget; the sbatch passes job start + wall - "
                   "margin, so time spent before Python starts counts)")
    p.add_argument("--sort-by-size", action="store_true",
                   help="run solutes smallest first (references and small systems finish before a big one eats "
                   "the wall time)")
    p.add_argument("--only", help="comma-separated solute names to run out of --xyz/--solute; the others still count "
                   "for the water-shell seeds, so e.g. TMS and NH3 get the same waters as in a run over the whole "
                   "directory")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("-o", "--out", default="solv_timing")
    p.add_argument("--dry-run", action="store_true", help="print the systems and calculations, run nothing")
    p.add_argument("--report", metavar="DIR", help="only rebuild DIR/summary.md from DIR/results.jsonl")
    a = p.parse_args()

    if a.report:
        print(report(a.report))
        return
    levels = [x for x in a.levels.split(",") if x]
    bad = set(levels) - set(ALL_LEVELS)
    if bad:
        sys.exit(f"unknown levels {sorted(bad)}; choose from {ALL_LEVELS}")
    shells = sorted(float(x) for x in a.shells.split(",") if x)
    sols = load_solutes(a)
    for k, s in enumerate(sols):   # the water shell's seed follows the input order, not the run order, so a
        s["seed"] = a.seed + k     # --sort-by-size run (e.g. TenXC) gets the same waters as an unsorted one
    if a.only:
        keep = {x.strip() for x in a.only.split(",") if x.strip()}
        unknown = keep - {s["name"] for s in sols}
        if unknown:
            sys.exit(f"--only: {sorted(unknown)} not among the solutes {[s['name'] for s in sols]}")
        sols = [s for s in sols if s["name"] in keep]
    if a.sort_by_size:
        sols.sort(key=lambda s: len(s["sym"]))

    jobs = []   # (level, solute index, radius or None)
    for i, s in enumerate(sols):
        for lv in levels:
            if lv in SHELL_LEVELS:
                jobs += [(lv, i, r) for r in shells]
            else:
                jobs.append((lv, i, a.l1_from_shell if lv == "l1" else None))
    order = {lv: k for k, lv in enumerate(ALL_LEVELS)}
    jobs.sort(key=lambda j: (j[1], j[2] or 0, order[j[0]]))
    radii = sorted({r for _, _, r in jobs if r is not None})
    shell_cache = {(i, r): water_shell(s["sym"], s["pos"], r, s["seed"]) for i, s in enumerate(sols) for r in radii}

    def l1_waters(sh):
        n = int((sh[3] <= a.l1_shell).sum())
        return min(n, a.l1_max_waters) if a.l1_max_waters else n
    if a.l1_max_qm_atoms:
        big = [(lv, i, r) for lv, i, r in jobs
               if lv == "l1" and len(sols[i]["sym"]) + 3 * l1_waters(shell_cache[(i, r)]) > a.l1_max_qm_atoms]
        for lv, i, r in big:
            print(f"  no l1 for {sols[i]['name']}: {len(sols[i]['sym']) + 3 * l1_waters(shell_cache[(i, r)])} "
                  f"QM atoms > --l1-max-qm-atoms {a.l1_max_qm_atoms}", flush=True)
        jobs = [j for j in jobs if j not in big]

    print(f"{len(sols)} solutes, {len(jobs)} calculations x {a.repeat}, levels {','.join(levels)}, "
          f"shells {shells} A", flush=True)
    for i, s in enumerate(sols):
        sizes = ", ".join(f"R={r:g}: {len(shell_cache[(i, r)][3])} waters" for r in radii)
        print(f"  {s['name']}: {len(s['sym'])} atoms, charge {s['charge']}; {sizes}", flush=True)
    if a.dry_run:
        for lv, i, r in jobs:
            sh = shell_cache.get((i, r))
            n_l1 = l1_waters(sh) if (lv == "l1" and sh is not None) else 0
            env = len(sh[0]) if (sh is not None and lv in SHELL_LEVELS) else 0
            print(f"  {sols[i]['name']:>24s} {lv:4s} R={'' if r is None else f'{r:g}':>4s} "
                  f"QM {len(sols[i]['sym']) + 3 * n_l1:4d} atoms, env {env:5d} atoms", flush=True)
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    phys = setup_env(a)
    sm = MemSampler(a.interval, out / "vram_timeline.csv", phys, a.vram_source)
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = None
    meta = dict(host=os.uname().nodename, gpu=phys, vram_source=sm.mode, interval=sm.interval, xc=a.xc,
                basis=a.basis, auxbasis=a.auxbasis, grid=a.grid, polar_model=a.polar_model,
                polar_mode=a.polar_mode, commit=commit, lib=os.environ["LOUPDFT_LIB"],
                slurm_job=os.environ.get("SLURM_JOB_ID"), levels=levels, shells=shells,
                solutes=[s["name"] for s in sols])
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"library {os.environ['LOUPDFT_LIB']}; memory via {sm.mode} "
          f"({len(sm.cards)} card(s), this process: {'?' if sm.own is None else sm.labels[sm.own]})", flush=True)
    if any(lv in MACE_LEVELS for lv in levels):
        try:   # download the MACE-POLAR model through LoupMD if it is not on disk yet
            from loupmd_models import ensure_all
            ensure_all([a.polar_model])
        except Exception as e:   # noqa: BLE001 - the other levels still run
            print(f"!! MACE-POLAR model {a.polar_model!r} unavailable ({type(e).__name__}: {e}): l2m and l3a "
                  "will fail", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # Slurm limit/scancel: run finally, write summary
    sm.start()
    runner = Runner(a, sm)
    res_f = (out / "results.jsonl").open("a", buffering=1)
    t_start = time.perf_counter()
    done = {}

    def emit(rec):
        res_f.write(json.dumps(rec) + "\n")
        st = rec["status"] if rec["status"] == "ok" else "FAILED " + rec["status"]
        print(f"  {rec['run']:>20s} {rec['level']:4s} R={rec['shell_A'] or '':>4} QM {rec.get('n_qm_atoms')} "
              f"env {rec.get('n_env_atoms')}: {fmt(rec.get('total_s'))} s (SCF {fmt(rec.get('scf_s'))}, "
              f"{rec.get('cycles')} cyc; NMR {fmt(rec.get('nmr_s'))}; MACE {rec.get('mace_calls', '-')} calls "
              f"{fmt(rec.get('mace_s'), 2)} s) peak {rec.get('vram_peak_gib')} GiB "
              f"(+{rec.get('vram_peak_delta_gib')}) retained {rec.get('vram_retained_gib')} — {st}", flush=True)

    try:
        s0 = sols[0]
        print("== warm-up (gas phase, excluded from the summary)", flush=True)
        w = runner.run("warmup", "gas", s0, None, None, 0, warmup=True)
        emit(w)
        meta["vram_total_gib"] = sm.total_gib()
        meta["gpu_card"] = w.get("gpu_card")
        (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        for rep in range(a.repeat):
            for n, (lv, i, r) in enumerate(jobs):
                sol = sols[i]
                key = (i, lv, r)
                left = (a.deadline - time.time() if a.deadline else
                        a.budget - (time.perf_counter() - t_start) if a.budget else float("inf"))
                prev = done.get(key) or done.get((i, lv, max((x for (ii, ll, x) in done if ii == i and ll == lv
                                                              and x is not None), default=None)))
                est = 1.3 * prev if prev else 1.5 * (done.get((i, "gas", None)) or 0.0)
                if est > left:
                    print(f"  skip {sol['name']} {lv} R={r}: predicted {est:.0f} s > {left:.0f} s left", flush=True)
                    continue
                run_id = f"{sol['name']}.{lv}{'' if r is None else f'.R{r:g}'}.{rep}"
                rec = runner.run(run_id, lv, sol, shell_cache.get((i, r)), r, rep)
                emit(rec)
                if rec["status"] == "ok":
                    done[key] = rec["total_s"]
    finally:
        sm.close()
        res_f.close()
        print(f"== done after {time.perf_counter() - t_start:.0f} s; summary {report(out)}", flush=True)


if __name__ == "__main__":
    main()
