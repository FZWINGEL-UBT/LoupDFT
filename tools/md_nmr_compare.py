#!/usr/bin/env python3
"""MD-solvated GIAO NMR with PBE0 against correlated TenXC on the same snapshots: shifts and timings.

Three steps (tools/md_nmr_compare.sbatch runs them in one job on two MI210s):

    python tools/md_nmr_compare.py md     --dir run/ --solute ala4 --r-drop 8 --gpu 0
    python tools/md_nmr_compare.py nmr    --dir run/ --xc pbe0  --gpu 0 --budget 30000 &
    python tools/md_nmr_compare.py nmr    --dir run/ --xc tenxc --gpu 1 --budget 30000 &
    python tools/md_nmr_compare.py report --dir run/

md: puts the solute (catalog molecule or .xyz) in a water box, runs LoupMD NPT equilibration then NVT
production (SnapshotNMRPipeline.generate_snapshots, MACE-OFF24 by default) and stores one frame every
--sample-ps in run/frames.npz. The box half-length is solute radius + r_drop + 1 A, so the droplet carved for
the NMR is a whole shell, not clipped by the periodic images.

nmr: for one functional, first the references (TMS for H and C, NH3 for N, each in the outer continuum), then
every frame in van der Corput order (0, 1/2, 1/4, 3/4, ...: a run cut short still spans the trajectory, and
two functionals with different speeds share as many frames as possible). Each frame is carved around the
solute (unwrap_and_carve_droplet: QM solute, optional QM first shell, embedded waters within --r-drop, outer
IEF-PCM) and run through molecular_nmr.shielding with the embedding level of --level. xc "pbe0" is NativeRKS
+ GIAO; xc "tenxc" is correlated GIAO-TenXC v4 (TenXC.v4 SCF, then dRPA + SR-MP2 response) as shielding()
dispatches it. Each frame is a cold start (no warm-start density), the same for both functionals, unless
--warm-start (NativeRKS functionals such as pbe0): then each worker takes a contiguous block of frames in time
order, Kabsch-aligns every frame's droplet on the previous frame's solute, starts the SCF from the previous
converged density (qmml.reorthonormalize_dm0) directly on the target grid in double precision (no coarse-grid or
single-precision start-up) and rotates the shielding tensors back to the frame's own orientation;
frame_NNNN.json records "warm" and "kabsch_rmsd". Shieldings of a rotated droplet differ from the unrotated one by
~0.01 ppm (15N, ala4 L3A + IEF-PCM: the continuum/embedding is not exactly rotation invariant), so warm and cold
runs agree to that level, not to SCF convergence. Per frame it
writes run/<xc>/frame_NNNN.json: solute shieldings, SCF cycles, setup / SCF / NMR wall times, MACE-POLAR calls
and time (3A), and the peak device memory in each phase (sysfs, as tools/solv_nmr_timing.py). Frames already
written are skipped, so a worker can be restarted.

report: run/summary.md and run/shifts.csv from the frames all functionals finished (paired): mean shielding
and shift per solute atom with standard errors, the TenXC - PBE0 shift difference with its paired standard
error (per-frame differences: much tighter than either mean), the N-H pairs an 1H-15N HSQC sees, and per-frame
timings and memory side by side. Needs only numpy: it can run anywhere the run directory is.

Shifts: delta = sigma_ref - sigma with the reference computed at the same level (functional, basis, outer
continuum) on the same engine. 15N against NH3 in the continuum is not the liquid-NH3 scale of experimental
HSQC referencing (offset of order 1-2 ppm); for comparing the two functionals that offset cancels.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

WATER_Q = {"O": -0.834, "H": 0.417}
WATER_ALPHA = {"O": 5.7494, "H": 2.7927}
LEVELS = {"0": "continuum only", "2c": "L2 classical charges", "2m": "L2 static MACE-POLAR",
          "3b": "L3B Thole PE", "3a": "L3A self-consistent MACE-POLAR"}


# Isotropic shieldings outside these bounds (ppm) mean a broken SCF/GIAO, not chemistry: real H shieldings lie
# within ~15-35 ppm and C, N, O within a few hundred; a failed frame in md_nmr_951389 (QM shell, frame 3) had
# |sigma| up to 20,000 ppm with status "ok".
SIGMA_BOUNDS = {"H": (-5.0, 60.0)}
SIGMA_ABS_MAX = 1500.0


def implausible_shieldings(symbols, iso):
    """Reason string if a frame's solute shieldings cannot be physical, else None."""
    import numpy as np
    v = np.asarray(iso, dtype=float)
    if not np.all(np.isfinite(v)):
        return "non-finite shielding"
    for i, (e, x) in enumerate(zip(symbols, v)):
        lo, hi = SIGMA_BOUNDS.get(e, (-SIGMA_ABS_MAX, SIGMA_ABS_MAX))
        if not lo <= x <= hi:
            return f"{e}{i} sigma {x:.1f} ppm outside [{lo:g}, {hi:g}]"
    return None


def load_pauli(path):
    """{element: [A_Ha, beta_Bohr^-2]} from a JSON file (keys other than element symbols, e.g. "meta", dropped)."""
    if not path or str(path).lower() == "none":
        return None
    d = json.loads(Path(path).read_text())
    return {k: [float(v[0]), float(v[1])] for k, v in d.items() if k[:1].isupper() and len(k) <= 2}


def write_json(path, obj):
    tmp = Path(f"{path}.{os.getpid()}.tmp")    # per process: shards write the same settings.json at once
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def vdc(i):
    x, d = 0.0, 0.5
    while i:
        x += d * (i & 1)
        i >>= 1
        d /= 2
    return x


def load_solute(a):
    import numpy as np
    if a.xyz:
        from solv_nmr_timing import read_xyz
        sym, pos, meta = read_xyz(a.xyz)
        return Path(a.xyz).stem, sym, np.asarray(pos, float), int(meta.get("charge", 0))
    sys.path.insert(0, str(REPO))
    from benchmarks.solvation_nmr.molecules import get_molecule
    m = get_molecule(a.solute)
    return a.solute, list(m.symbols), m.coords_ang(), m.charge


# ------------------------------------------------------------------------------------------------------- md
# MD protocols. "npt-nvt" is the original one; its default model MACE-OFF24-medium has non-conservative forces in
# LoupMD 0.0.9 and 0.0.14 (heats ~80 meV/atom/ps in NVE and breaks water apart, md_nmr_951389). "polar-nvt" uses
# MACE-POLAR-1-M, whose forces are conservative (NVE drift 0.07 meV/atom/ps at 0.5 fs), in NVT only at the box's
# packed density (0.0334 waters/A^3), since it refuses barostats: relax, equilibrate, then sample.
PROTOCOLS = {
    "npt-nvt": dict(npt_ps=10.0, nvt_equil_ps=0.0, npt_model="off24-medium", nvt_model="off24-medium", dt_fs=1.0,
                    density=0.0),
    "polar-nvt": dict(npt_ps=0.0, nvt_equil_ps=10.0, npt_model="polar1-m", nvt_model="polar1-m", dt_fs=0.5,
                      density=0.997),
}
WATER_MASS = 18.015           # g/mol
AVOGADRO_A3 = 0.6022140857    # N_A * 1e-24: converts (g/mol) / (g/cm^3) to A^3 per molecule
SOLUTE_PSV = 0.73             # partial specific volume of peptides/proteins (cm^3/g)


def rescale_to_density(atoms, mol_ids, n_solute, density):
    """Shrink or grow the cubic box so the water has `density` (g/cm^3) around the solute's partial volume.

    The box builder leaves gaps around the solute (ala4: 974 waters in 32.3 A = 0.87 g/cm^3); without a barostat
    that density would stay. Molecules move rigidly with their centres of mass, so no bond is stretched.
    V = n_water * M_w / (rho N_A) + 0.73 cm^3/g * M_solute / N_A. Returns (old edge, new edge) in A.
    """
    import numpy as np
    mids = np.asarray(mol_ids)
    masses = atoms.get_masses()
    n_w = len(set(mids[n_solute:].tolist()))
    v = n_w * WATER_MASS / (density * AVOGADRO_A3) + SOLUTE_PSV * float(masses[:n_solute].sum()) / AVOGADRO_A3
    old = float(atoms.cell.lengths()[0])
    new = v ** (1.0 / 3.0)
    s = new / old
    pos = atoms.get_positions()
    for m in np.unique(mids):
        sel = mids == m
        com = (masses[sel, None] * pos[sel]).sum(0) / masses[sel].sum()
        pos[sel] += com * (s - 1.0)
    atoms.set_cell([new, new, new], scale_atoms=False)
    atoms.set_positions(pos)
    atoms.wrap()
    return old, new


def water_integrity(symbols, positions, cell, n_solute, r_bond=1.25):
    """(waters whose O has != 2 H within r_bond A, H atoms with no heavy atom within r_bond A)."""
    import numpy as np
    sym = np.asarray(symbols)
    x = np.asarray(positions, float)
    box = np.diag(np.asarray(cell, float)) if np.ndim(cell) == 2 else np.asarray(cell, float)
    mic = lambda v: v - box * np.round(v / box)   # noqa: E731
    h = np.flatnonzero(sym == "H")
    heavy = np.flatnonzero(sym != "H")
    o_w = np.flatnonzero(sym == "O")
    o_w = o_w[o_w >= n_solute]
    n_h = np.zeros(len(o_w), dtype=int)
    free = 0
    for i0 in range(0, len(h), 512):                   # chunks: N_H x N_heavy distances
        hh = h[i0:i0 + 512]
        d = np.linalg.norm(mic(x[hh][:, None] - x[heavy][None]), axis=-1)
        free += int((d.min(1) > r_bond).sum())
        n_h += (np.linalg.norm(mic(x[hh][:, None] - x[o_w][None]), axis=-1) < r_bond).sum(0)
    return int((n_h != 2).sum()), free


def solvent_components(a):
    """[Component] of --solvent NAME[:mole fraction],... (a name or an .xyz with density) and --salt CAT:AN:molar,...;
    None for plain water, which keeps the original box builder."""
    if a.solvent == "water" and not a.salt:
        return None
    from loupdft.solvent_box import Component, ion_pair
    from solv_nmr_timing import read_xyz
    parts = []
    for item in a.solvent.split(","):
        name, _, x = item.partition(":")
        kw = {"fraction": float(x)} if x else {}
        if name.endswith(".xyz"):
            s, p, meta = read_xyz(name)
            parts.append(Component(s, p, density=float(meta["density"]), name=Path(name).stem, **kw))
        else:
            parts.append(Component.named(name, **kw))
    for item in filter(None, (a.salt or "").split(",")):
        cat, an, c = item.split(":")
        parts += ion_pair(cat, an, float(c))
    return parts


def cmd_md(a):
    import numpy as np
    proto = PROTOCOLS[a.protocol]
    for k, v in proto.items():                         # protocol values unless given on the command line
        if getattr(a, k) is None:
            setattr(a, k, v)
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    name, sym, pos, charge = load_solute(a)
    radius = float(np.linalg.norm(pos - pos.mean(0), axis=1).max())
    box = a.box or round(2 * (radius + a.r_drop + 1.0), 1)
    n_w_est = int(box**3 * 0.0334)
    steps = int(round((a.npt_ps + a.nvt_equil_ps + a.nvt_ps) * 1000 / a.dt_fs))
    print(f"{name}: {len(sym)} atoms, charge {charge}, radius {radius:.1f} A; box {box} A (~{n_w_est} waters, "
          f"~{3 * n_w_est + len(sym)} atoms); protocol {a.protocol}: NPT {a.npt_ps} ps ({a.npt_model}) + NVT "
          f"equilibration {a.nvt_equil_ps} ps + NVT {a.nvt_ps} ps ({a.nvt_model}) at {a.dt_fs} fs = {steps} "
          f"steps; a frame every {a.sample_ps} ps -> {int(round(a.nvt_ps / a.sample_ps))} frames", flush=True)
    parts = solvent_components(a)
    if parts:
        print("solvent: " + ", ".join(f"{c.name} " + (f"{c.molar:g} M" if c.molar else f"x={c.fraction:g}") for c in parts)
              + " (the water count above does not apply)", flush=True)
    if a.dry_run:
        return
    if (d / "frames.npz").exists():
        print(f"{d / 'frames.npz'} exists: delete it to rerun the MD", flush=True)
        return
    if charge and "off2" in (a.nvt_model + a.npt_model):
        print(f"!! solute charge {charge}: MACE-OFF is trained on neutral molecules; check the MD", flush=True)
    if "off24" in (a.nvt_model + (a.npt_model if a.npt_ps else "")):
        print("!! off24 in LoupMD 0.0.9/0.0.14 has non-conservative forces (hot MD, broken water): "
              "prefer --protocol polar-nvt", flush=True)
    from loupmd_models import ensure_all
    from solv_nmr_timing import setup_env
    ensure_all(([a.npt_model] if a.npt_ps else []) + [a.nvt_model])   # LoupMD downloads missing labels
    setup_env(a)
    from benchmarks.solvation_nmr.molecules import MoleculeSpec, build_solvated_water_box
    from loupdft.qmml import SnapshotNMRConfig, SnapshotNMRPipeline
    spec = MoleculeSpec(name=name, formula=name, symbols=tuple(sym), positions=tuple(map(tuple, pos)),
                        charge=charge)
    charges = {}
    if parts:
        from loupdft.solvent_box import build_solvent_box, formula, solvent_charges
        atoms, mol_ids = build_solvent_box(sym, pos, parts, box, charge=charge, seed=a.seed)
        box, charges = float(atoms.cell.lengths()[0]), solvent_charges(parts)
    else:
        atoms, mol_ids, _ = build_solvated_water_box(spec, box_length_ang=box, seed=a.seed)
    if not parts and a.density and a.npt_ps == 0:
        old, box = rescale_to_density(atoms, mol_ids, len(sym), a.density)
        print(f"no barostat: box {old:.2f} -> {box:.2f} A for water at {a.density} g/cm^3", flush=True)
    cfg = SnapshotNMRConfig(temperature_K=a.temperature, md_npt_model=a.npt_model, md_nvt_model=a.nvt_model)
    pipe = SnapshotNMRPipeline(cfg)
    print(f"built {len(atoms)} atoms ({int(mol_ids.max())} solvent molecules); MD with {a.npt_model} / {a.nvt_model}",
          flush=True)
    t0 = time.perf_counter()
    frames = pipe.generate_snapshots(atoms, npt_equil_ps=a.npt_ps, nvt_prod_ps=a.nvt_ps, dt_fs=a.dt_fs,
                                     sample_interval_ps=a.sample_ps, seed=a.seed, work_dir=d / "md_traj",
                                     nvt_equil_ps=a.nvt_equil_ps)
    wall = time.perf_counter() - t0
    P = np.stack([f.get_positions() for f in frames])
    C = np.stack([f.cell.array for f in frames])
    np.savez_compressed(d / "frames.npz", positions=P, cells=C)
    syms = atoms.get_chemical_symbols()
    frame_ids = None
    if parts:
        from loupdft.solvent_box import broken_molecules, reassign_protons
        ids = [mol_ids] * len(P)
        if charges and any("H" in f for f in charges):   # acids: protons change molecules
            ids = [reassign_protons(syms, P[k], C[k], mol_ids, len(sym)) for k in range(len(P))]
            frame_ids = np.stack(ids)
            np.savez_compressed(d / "frames.npz", positions=P, cells=C, mol_ids=frame_ids)
        kinds = {formula(c.symbols) for c in parts}
        integ = [(broken_molecules(syms, P[k], C[k], ids[k], kinds), 0) for k in range(len(P))]
    else:
        integ = [water_integrity(syms, P[k], C[k], len(sym)) for k in range(len(P))]
    worst = max(integ, key=lambda t: t[0] + t[1])
    meta = dict(solute=name, n_solute=len(sym), charge=charge, symbols=atoms.get_chemical_symbols(),
                mol_ids=[int(x) for x in mol_ids], n_waters=int(mol_ids.max()), n_atoms=len(atoms), box_A=box,
                r_drop=a.r_drop, temperature_K=a.temperature, npt_ps=a.npt_ps, nvt_ps=a.nvt_ps, dt_fs=a.dt_fs,
                sample_ps=a.sample_ps, npt_model=a.npt_model, nvt_model=a.nvt_model, md_wall_s=wall,
                solvent=a.solvent, salt=a.salt, solvent_charges=charges,
                protocol=a.protocol, nvt_equil_ps=a.nvt_equil_ps, density=a.density,
                broken_waters_max=max(t[0] for t in integ), free_h_max=max(t[1] for t in integ),
                md_ns_per_day=(a.npt_ps + a.nvt_equil_ps + a.nvt_ps) / 1000 / (wall / 86400), n_frames=len(frames),
                final_cell_A=[float(x) for x in np.diag(C[-1])], host=os.uname().nodename)
    write_json(d / "meta.json", meta)
    print(f"MD done: {wall:.0f} s ({meta['md_ns_per_day']:.2f} ns/day incl. model load and relaxation), "
          f"{len(frames)} frames, final cell {meta['final_cell_A']}", flush=True)
    if worst[0] or worst[1]:
        print(f"!! solvent not intact: up to {meta['broken_waters_max']} broken molecules and {meta['free_h_max']} "
              "free H per frame; do not use these frames", flush=True)
    else:
        print("solvent intact in every frame", flush=True)


# ------------------------------------------------------------------------------------------------------ nmr
class NmrTimer:
    """Marks the NMR phase and times the outermost GIAO call: molecular_nmr.giao_shielding (PBE0) and
    TenXC.giao_shielding (correlated TenXC), whichever shielding() reaches."""

    def __init__(self, sampler):
        import loupdft.molecular_nmr as mn
        from loupdft.tenxc import TenXC
        self.sm, self.depth, self.s, self.tag = sampler, 0, None, ""
        timer = self

        def wrap(fn):
            def inner(*args, **kw):
                timer.depth += 1
                if timer.depth == 1:
                    timer.sm.phase = f"{timer.tag}:nmr"
                    t = time.perf_counter()
                try:
                    return fn(*args, **kw)
                finally:
                    if timer.depth == 1:
                        timer.s = time.perf_counter() - t
                    timer.depth -= 1
            return inner
        mn.giao_shielding = wrap(mn.giao_shielding)
        TenXC.giao_shielding = wrap(TenXC.giao_shielding)


def reference(a, xc, path, solvent_factory):
    import loupdft.molecular_nmr as mn
    import numpy as np
    from solv_nmr_timing import read_xyz
    sym, pos, meta = read_xyz(path)
    t = time.perf_counter()
    solv = solvent_factory()
    try:
        _, iso, mf = mn.shielding(sym, pos, xc=xc, basis=a.basis, auxbasis=a.auxbasis, grid_level=a.grid,
                                  charge=int(meta.get("charge", 0)), device="native", return_mf=True,
                                  scf_options={"verbose": False}, solvent=solv)
        getattr(mf, "close", lambda: None)()
    finally:
        getattr(solv, "close", lambda: None)()
    iso = np.asarray(iso)
    by_el = {el: float(np.mean([iso[i] for i, s in enumerate(sym) if s == el])) for el in sorted(set(sym))}
    return {"file": str(path), "by_element": by_el, "wall_s": time.perf_counter() - t}


def cmd_nmr(a):
    if a.xc.lower().replace(" ", "").removeprefix("c-").startswith("tenxc"):
        if a.lagged_hooks:
            sys.exit("--lagged-hooks requires NativeRKS (e.g. pbe0), not TenXC")
        if a.warm_start:
            sys.exit("--warm-start: TenXC SCFs take no initial density; use it with NativeRKS functionals (pbe0, ...)")
    import numpy as np
    from solv_nmr_timing import MemSampler, TimedPolarizer, physical_index, setup_env
    d = Path(a.dir)
    meta = json.loads((d / "meta.json").read_text())
    fr = np.load(d / "frames.npz")
    P, C = fr["positions"], fr["cells"]
    ids = fr["mol_ids"] if "mol_ids" in fr.files else None   # per frame, when protons move
    r_drop = a.r_drop if a.r_drop is not None else meta["r_drop"]
    if a.periodic:
        r_drop = None
    out = d / (a.tag or a.xc)
    out.mkdir(exist_ok=True)
    phys = physical_index(a.gpu)
    if a.level in ("2m", "3a"):
        from loupmd_models import ensure_all
        ensure_all([a.polar_model])   # LoupMD downloads a missing label (SHA-256 checked)
    setup_env(a)
    import dataclasses
    from types import SimpleNamespace
    import loupdft.molecular_nmr as mn
    from loupdft.qmml import (SnapshotNMRConfig, SnapshotNMRPipeline, kabsch_align, reorthonormalize_dm0,
                              rotate_shielding_tensors, unwrap_and_carve_droplet)
    from loupdft.solvation import ImplicitSolvent
    pauli = load_pauli(a.pauli)
    settings = dict(tag=a.tag or a.xc, xc=a.xc, basis=a.basis, auxbasis=a.auxbasis, grid=a.grid, level=a.level, r_drop=r_drop,
                    r_qm_shell=a.r_qm_shell, outer=a.outer, polar_model=a.polar_model, sigma=a.sigma,
                    split=bool(a.split), pauli=pauli, projector=a.projector, shell_basis=a.shell_basis,
                    outer_cavity=a.outer_cavity, outer_pad=a.outer_pad, periodic=bool(a.periodic),
                    outer_solvent=a.outer_solvent,
                    freeze_polarizer=bool(a.freeze_polarizer), lagged_hooks=bool(a.lagged_hooks), gpu=phys, warm_start=bool(a.warm_start),
                    adaptive_pcm=bool(a.adaptive_pcm), frames=a.frames,
                    host=os.uname().nodename, lib=os.environ["LOUPDFT_LIB"],
                    slurm_job=os.environ.get("SLURM_JOB_ID"))
    old = json.loads((out / "settings.json").read_text()) if (out / "settings.json").exists() else None
    keys = ("xc", "basis", "auxbasis", "grid", "level", "r_drop", "r_qm_shell", "outer", "sigma", "split", "pauli",
            "projector", "shell_basis", "outer_cavity", "outer_pad", "periodic", "outer_solvent",
            "freeze_polarizer", "lagged_hooks", "adaptive_pcm", "warm_start")
    if old:                           # runs from before these options: MACE-POLAR-1 width, no split, no wall
        old.setdefault("sigma", 1.5)
        old.setdefault("split", False)
        old.setdefault("pauli", None)
        old.setdefault("projector", None)
        old.setdefault("shell_basis", None)
        old.setdefault("periodic", False)
        old.setdefault("outer_solvent", "water")
        old.setdefault("outer_cavity", "qm")
        old.setdefault("outer_pad", a.outer_pad)
        old.setdefault("freeze_polarizer", False)
        old.setdefault("lagged_hooks", False)
        old.setdefault("adaptive_pcm", False)
        old.setdefault("warm_start", False)
    if old and any(old.get(k) != settings[k] for k in keys):
        sys.exit(f"{out} holds frames from other settings ({ {k: old.get(k) for k in keys} }); use another --dir "
                 "or delete it")
    write_json(out / "settings.json", settings)
    si, sn = (int(x) for x in a.shard.split("/"))
    if not 0 <= si < sn:
        sys.exit(f"--shard {a.shard}: need i/n with 0 <= i < n")
    sm = MemSampler(a.interval, out / ("vram_timeline.csv" if sn == 1 else f"vram_timeline.s{si}.csv"), phys, "auto")
    print(f"{a.xc} shard {si}/{sn} on GPU {phys} ({sm.mode}); level {a.level} ({LEVELS[a.level]}), r_drop {r_drop} A, "
          f"QM shell {a.r_qm_shell} A, {a.basis}/{a.auxbasis} grid {a.grid}; {len(P)} frames", flush=True)
    sm.start()
    timer = NmrTimer(sm)
    lvl = {"2c": "2", "2m": "2"}.get(a.level, a.level)
    classical = a.level in ("2c", "3b")
    cfg = SnapshotNMRConfig(level=lvl, xc=a.xc, basis=a.basis, auxbasis=a.auxbasis, grid_level=a.grid,
                            charge=meta["charge"], r_qm_shell=a.r_qm_shell, r_drop=r_drop,
                            outer_solvent=None if a.outer == "none" else a.outer_solvent,
                            outer_method="iefpcm" if a.outer == "none" else a.outer, polar_model=a.polar_model, smearing_sigma_ang=a.sigma,
                            **({"charge_split": True} if a.split else {}),
                            **({"pauli_wall_map": pauli} if pauli else {}),
                            **({"freeze_polarizer": True} if a.freeze_polarizer else {}),
                            periodic=a.periodic, outer_cavity=a.outer_cavity, outer_pad_ang=a.outer_pad,
                            **({"projector": True, "projector_scale": a.projector} if a.projector else {}),
                            solvent_charges=meta.get("solvent_charges") or None,
                            classical_charge_map=WATER_Q if classical else None,
                            classical_alpha_map=WATER_ALPHA if classical else None)
    pipe = SnapshotNMRPipeline(cfg)
    t_start = time.perf_counter()
    left = lambda: a.budget - (time.perf_counter() - t_start) if a.budget else float("inf")  # noqa: E731
    try:
        if si == 0 and not (out / "refs.json").exists():   # the references once, by shard 0
            refs = {}
            for p in a.refs.split(","):
                sm.phase = f"ref:{Path(p).stem}"
                r = reference(a, a.xc, p, lambda: None if a.outer == "none" else ImplicitSolvent(method=a.outer, solvent=a.outer_solvent))
                refs[Path(p).stem] = r
                print(f"  reference {Path(p).stem}: {r['by_element']} ({r['wall_s']:.1f} s)", flush=True)
            write_json(out / "refs.json", refs)
        syms, mids = meta["symbols"], np.asarray(meta["mol_ids"])
        n_sol = meta["n_solute"]
        totals = [json.loads(f.read_text()).get("total_s") for f in out.glob("frame_*.json")]
        totals = [t for t in totals if t]
        if a.frames:
            lo, _, hi = a.frames.partition(":")
            todo = list(range(int(lo or 0), min(len(P), int(hi) if hi else len(P))))
        else:
            todo = list(range(len(P)))
        if a.warm_start:   # a contiguous block per worker, in time order: each frame starts from the previous one
            todo = todo[si * len(todo) // sn:(si + 1) * len(todo) // sn]
        else:
            todo = [k for k in sorted(todo, key=vdc) if k % sn == si]
        prev = ref = None   # warm start: previous frame's converged orbitals and aligned solute positions
        for k in todo:
            f = out / f"frame_{k:04d}.json"
            if f.exists():
                prev = ref = None
                continue
            est = 1.2 * float(np.median(totals)) if totals else 0.0
            if est > left():
                print(f"  stop: next frame predicted {est:.0f} s > {left():.0f} s left", flush=True)
                break
            tag = f"f{k:04d}"
            timer.tag, timer.s = tag, None
            rec = {"frame": k, "xc": a.xc, "level": a.level}
            objs, mf = [], None
            time.sleep(0.3)
            base = sm.record(f"{tag}:baseline")
            t0 = time.perf_counter()
            try:
                sm.phase = f"{tag}:setup"
                drop = unwrap_and_carve_droplet(positions=P[k], cell=C[k], species=syms,
                                                mol_ids=mids if ids is None else ids[k], qm_mol_ids=(0,), r_qm_shell=a.r_qm_shell, r_drop=r_drop)
                rot, warm = None, {"used": False}
                if a.warm_start and prev is not None and list(drop.qm_species) == prev.species:
                    kb = kabsch_align(np.asarray(drop.qm_positions)[:n_sol], ref)
                    rot = kb.rotation
                    emb_p = np.asarray(drop.emb_positions)
                    drop = dataclasses.replace(
                        drop, qm_positions=np.asarray(drop.qm_positions) @ rot.T + kb.translation,
                        emb_positions=emb_p @ rot.T + kb.translation if len(emb_p) else emb_p)
                    rec["kabsch_rmsd"] = round(float(kb.rmsd), 4)
                solv, emb, pol = pipe._build_solvent_and_embedding(drop)
                if solv is not None and a.adaptive_pcm:
                    solv.adaptive_tol = True
                if pol is not None:
                    pol = TimedPolarizer(pol)
                    emb.polarizer = pol
                objs = [o for o in (pol, emb, solv) if o is not None]
                conv = max(1e-10, float(getattr(pol, "recommended_conv_tol_ha", 0.0))) if pol else 1e-10
                if a.freeze_polarizer:
                    conv = 1e-10
                rec.update(n_qm_atoms=len(drop.qm_species), n_qm_waters=int(drop.n_qm_solvent_mols),
                           n_emb_atoms=len(drop.emb_species), n_emb_waters=int(drop.n_emb_mols),
                           n_outer_waters=int(drop.n_outer_mols), outer_continuum=bool(solv is not None),
                           conv_tol=conv, setup_s=time.perf_counter() - t0)
                sm.phase = f"{tag}:scf"
                t1 = time.perf_counter()
                # A warm density skips the coarse-grid and single-precision start-up phases: they cost a fixed ~10
                # cycles even from a converged density (ala4 L3A: 12 cycles staged, 3 without).
                scf_opts = {"verbose": False}
                if a.lagged_hooks:
                    scf_opts["lagged_hooks"] = True
                if rot is not None:
                    scf_opts.update(coarse_grid_level=None, single_switch=None)

                def dm0(mol, prev=prev, rot=rot, warm=warm):
                    dm = reorthonormalize_dm0(prev, mol) if rot is not None else None
                    warm["used"] = dm is not None
                    return dm

                basis = a.basis
                if a.shell_basis:   # locally dense: the full basis on the solute only
                    basis = [a.basis] * n_sol + [a.shell_basis] * (len(drop.qm_species) - n_sol)
                sigma, iso, mf = mn.shielding(drop.qm_species, drop.qm_positions, xc=a.xc, basis=basis,
                                              auxbasis=a.auxbasis, grid_level=a.grid, charge=meta["charge"],
                                              device="native", conv_tol=conv, return_mf=True,
                                              scf_options=scf_opts, solvent=solv, embedding=emb,
                                              **({"dm0": dm0} if a.warm_start else {}))
                if rot is not None:   # back from the aligned to the frame's own orientation
                    sigma = rotate_shielding_tensors(np.asarray(sigma), rot.T)
                    iso = np.trace(sigma, axis1=1, axis2=2) / 3.0
                if a.warm_start:
                    rec["warm"] = bool(warm["used"])
                    prev = SimpleNamespace(mol=mf.mol, mo_coeff=np.array(mf.mo_coeff), mo_occ=np.array(mf.mo_occ),
                                           species=list(drop.qm_species))
                    ref = np.array(np.asarray(drop.qm_positions)[:n_sol])
                both = time.perf_counter() - t1
                rec.update(nmr_s=timer.s, scf_s=both - (timer.s or 0.0), cycles=int(getattr(mf, "cycles", -1)),
                           hook_updates=int(getattr(mf, "hook_updates", 0)),
                           e_tot=float(mf.e_tot), nao=int(mf.mol.nao),
                           iso=[round(float(x), 5) for x in np.asarray(iso)[:n_sol]], status="ok")
                if pol is not None:
                    rec.update(mace_calls=pol.calls, mace_s=pol.seconds)
                bad = implausible_shieldings(meta["symbols"][:n_sol], rec["iso"])
                if bad:
                    rec["status"] = f"implausible: {bad}"
            except Exception as e:   # noqa: BLE001 - record and go on (e.g. out of device memory)
                prev = ref = None
                rec.update(status=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=6))
            finally:
                sm.phase = f"{tag}:close"
                for o in ([mf] if mf is not None else []) + objs:
                    try:
                        getattr(o, "close", lambda: None)()
                    except Exception:
                        pass
                mf = objs = None
                import gc
                gc.collect()
                rec["total_s"] = time.perf_counter() - t0
                time.sleep(0.3)
                after = sm.record(f"{tag}:after")
            if sm.own is not None:
                own = sm.own
                for ph in ("setup", "scf", "nmr"):
                    rec[f"vram_peak_{ph}_gib"] = sm.peak(f"{tag}:{ph}")
                pk = [rec[f"vram_peak_{p}_gib"] for p in ("setup", "scf", "nmr") if rec.get(f"vram_peak_{p}_gib")]
                rec["vram_peak_gib"] = max(pk) if pk else None
                fin = lambda x: round(x, 3) if math.isfinite(x) else None  # noqa: E731
                rec["vram_baseline_gib"], rec["vram_retained_gib"] = fin(base[own]), fin(after[own] - base[own])
            write_json(f, rec)
            if rec["status"] == "ok":
                totals.append(rec["total_s"])
            print(f"  frame {k:4d}: {rec['status']}  QM {rec.get('n_qm_atoms')} emb {rec.get('n_emb_atoms')}  "
                  f"SCF {rec.get('scf_s', 0) or 0:.1f} s ({rec.get('cycles')} cyc)  NMR {rec.get('nmr_s') or 0:.1f} s  "
                  f"total {rec['total_s']:.1f} s{'  warm' if rec.get('warm') else ''}  MACE {rec.get('mace_calls', '-')}  peak {rec.get('vram_peak_gib')} GiB",
                  flush=True)
    finally:
        sm.close()
    print(f"{a.xc} worker finished after {time.perf_counter() - t_start:.0f} s", flush=True)


# --------------------------------------------------------------------------------------------------- report
def stats(x):
    import numpy as np
    x = np.asarray(x, float)
    n = len(x)
    return float(x.mean()), (float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan"))


def f2(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def cmd_report(a):
    import numpy as np
    d = Path(a.dir)
    meta = json.loads((d / "meta.json").read_text())
    xcs = [x for x in a.xcs.split(",") if (d / x).is_dir()]
    frames, refs, sets = {}, {}, {}
    for xc in xcs:
        refs[xc] = json.loads((d / xc / "refs.json").read_text()) if (d / xc / "refs.json").exists() else {}
        recs = [json.loads(p.read_text()) for p in sorted((d / xc).glob("frame_*.json"))]
        frames[xc] = {r["frame"]: r for r in recs}
        sets[xc] = json.loads((d / xc / "settings.json").read_text())
    sym_sol = meta["symbols"][:meta["n_solute"]]
    for xc in xcs:                    # re-check frames written before the plausibility check existed
        for r in frames[xc].values():
            if r.get("status") == "ok" and r.get("iso") is not None:
                bad = implausible_shieldings(sym_sol, r["iso"])
                if bad:
                    r["status"] = f"implausible: {bad}"
    ok = {xc: {k for k, r in frames[xc].items() if r.get("status") == "ok"} for xc in xcs}
    paired = sorted(set.intersection(*ok.values())) if ok else []
    n_sol, syms = meta["n_solute"], meta["symbols"][:meta["n_solute"]]
    P0 = np.load(d / "frames.npz")["positions"][0][:n_sol]

    def ref_of(xc, el):
        src = {"H": "TMS", "C": "TMS", "Si": "TMS", "N": "NH3"}.get(el)
        r = refs[xc].get(src) if src else None
        return None if r is None else r["by_element"].get(el)

    L = ["# MD-solvated NMR: " + " vs ".join(xcs), ""]
    s0 = sets[xcs[0]] if xcs else {}
    L += [f"- solute `{meta['solute']}` ({n_sol} atoms, charge {meta['charge']}) in {meta['n_waters']} waters, box "
          f"{meta['box_A']} Å (final {', '.join(f'{x:.1f}' for x in meta['final_cell_A'])})",
          f"- MD: {meta['npt_model']} NPT {meta['npt_ps']} ps + {meta['nvt_model']} NVT "
          f"{(str(meta['nvt_equil_ps']) + ' ps equilibration + ') if meta.get('nvt_equil_ps') else ''}"
          f"{meta['nvt_ps']} ps at "
          f"{meta['dt_fs']} fs, {meta['temperature_K']} K; {meta['n_frames']} frames every {meta['sample_ps']} ps; "
          f"{meta['md_wall_s']:.0f} s wall ({meta['md_ns_per_day']:.2f} ns/day incl. model load and relaxation)",
          *([f"- **water not intact in the MD:** up to {meta['broken_waters_max']} broken waters and "
             f"{meta['free_h_max']} free H per frame"] if meta.get("broken_waters_max") or meta.get("free_h_max")
            else []),
          f"- NMR: level {s0.get('level')} ({LEVELS.get(s0.get('level'), '?')}), embedded waters within "
          f"{s0.get('r_drop')} Å, QM shell {s0.get('r_qm_shell')} Å, outer {s0.get('outer')}; {s0.get('basis')}/"
          f"{s0.get('auxbasis')}, grid {s0.get('grid')}; references TMS (H, C) and NH3 (N) in the same continuum",
          *([f"- runs: " + "; ".join(f"`{x}` = {sets[x].get('xc')}, level {sets[x].get('level')}, QM shell "
                                     f"{sets[x].get('r_qm_shell')} Å, σ {sets[x].get('sigma', 1.5)} Å"
                                     + (", split" if sets[x].get("split") else "")
                                     + (", Pauli wall" if sets[x].get("pauli") else "") for x in xcs)] if len(xcs) > 1 else []),
          f"- frames done: " + ", ".join(f"{xc} {len(ok[xc])} ({len(frames[xc]) - len(ok[xc])} failed)" for xc in xcs)
          + f"; paired (all functionals): **{len(paired)}**",
          *[f"- {xc} frame {k} excluded: {r['status']}" for xc in xcs for k, r in sorted(frames[xc].items())
            if str(r.get("status", "")).startswith("implausible")], ""]
    if not paired:
        (d / "summary.md").write_text("\n".join(L + ["No frame finished with every functional yet.", ""]))
        print(d / "summary.md")
        return

    # ---- timings
    L += ["## Time and memory per snapshot", "",
          "Medians over the paired frames (min–max). Each snapshot is a cold start; references once per functional.", "",
          "| functional | QM atoms | nao | emb atoms | SCF cycles | SCF s | NMR s | total s | ×" + xcs[0] +
          " | MACE calls | MACE s | peak GiB | peak SCF | peak NMR | retained GiB | refs s |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    tot0 = {k: frames[xcs[0]][k]["total_s"] for k in paired}

    def mm(vals, nd=1):
        v = [x for x in vals if isinstance(x, (int, float))]
        return "–" if not v else f"{np.median(v):.{nd}f} ({min(v):.{nd}f}–{max(v):.{nd}f})"
    for xc in xcs:
        rs = [frames[xc][k] for k in paired]
        ratio = [frames[xc][k]["total_s"] / tot0[k] for k in paired]
        L.append("| " + " | ".join([
            xc, mm([r.get("n_qm_atoms") for r in rs], 0), mm([r.get("nao") for r in rs], 0), mm([r.get("n_emb_atoms") for r in rs], 0),
            mm([r.get("cycles") for r in rs], 0), mm([r.get("scf_s") for r in rs]), mm([r.get("nmr_s") for r in rs]),
            mm([r.get("total_s") for r in rs]), f"{np.median(ratio):.2f}",
            mm([r.get("mace_calls") for r in rs], 0), mm([r.get("mace_s") for r in rs], 2),
            mm([r.get("vram_peak_gib") for r in rs], 2), mm([r.get("vram_peak_scf_gib") for r in rs], 2),
            mm([r.get("vram_peak_nmr_gib") for r in rs], 2), mm([r.get("vram_retained_gib") for r in rs], 2),
            f2(sum(r["wall_s"] for r in refs[xc].values()), 0)]) + " |")
    L.append("")

    # ---- shifts
    iso = {xc: np.array([frames[xc][k]["iso"] for k in paired]) for xc in xcs}     # (F, n_sol)
    shift = {}
    for xc in xcs:
        rv = np.array([ref_of(xc, e) if ref_of(xc, e) is not None else np.nan for e in syms])
        shift[xc] = rv[None, :] - iso[xc]
    nh = []
    for i, e in enumerate(syms):
        if e != "N":
            continue
        hs = [j for j, s in enumerate(syms) if s == "H" and np.linalg.norm(P0[j] - P0[i]) < 1.2]
        if hs:
            nh.append((i, hs))
    a0, a1 = xcs[0], xcs[-1]
    if nh:
        L += ["## N–H pairs (what the ¹H–¹⁵N HSQC sees)", "",
              f"δ in ppm, mean ± standard error over {len(paired)} paired frames; H averaged over the H on the same N "
              f"(NH2/NH3 rotate fast). Δ = {a1} − {a0}, with the paired standard error of the per-frame differences.", "",
              "| N | H | " + " | ".join(f"δN {xc}" for xc in xcs) + " | ΔδN | " + " | ".join(f"δH {xc}" for xc in xcs)
              + " | ΔδH |", "|---|---|" + "---|" * (2 * len(xcs) + 2)]
        for i, hs in nh:
            cells = [f"N{i}", ",".join(f"H{j}" for j in hs)]
            for el_idx in ([i], hs):
                per = {xc: shift[xc][:, el_idx].mean(1) for xc in xcs}
                cells += [f"{m:.2f} ± {f2(s)}" for m, s in (stats(per[xc]) for xc in xcs)]
                m, s = stats(per[a1] - per[a0])
                cells.append(f"**{m:+.2f}** ± {f2(s)}")
            L.append("| " + " | ".join(cells) + " |")
        L.append("")

    L += ["## All solute atoms by element", "",
          f"Mean |Δδ| ({a1} − {a0}) and the spread of Δδ over atoms; full table in shifts.csv.", "",
          "| element | atoms | σ_ref " + " / ".join(xcs) + " | mean Δδ | mean |Δδ| | max |Δδ| | median SEM(δ) " + a0 +
          " | median paired SEM(Δδ) |", "|---|---|---|---|---|---|---|---|"]
    for el in sorted(e for e in set(syms) if all(ref_of(xc, e) is not None for xc in xcs)):
        idx = [i for i, s in enumerate(syms) if s == el]
        dd = (shift[a1] - shift[a0])[:, idx]
        mean_dd = dd.mean(0)
        sem0 = [stats(shift[a0][:, i])[1] for i in idx]
        semd = [stats(dd[:, k])[1] for k in range(len(idx))]
        L.append(f"| {el} | {len(idx)} | " + " / ".join(f2(ref_of(xc, el)) for xc in xcs) +
                 f" | {mean_dd.mean():+.2f} | {np.abs(mean_dd).mean():.2f} | {np.abs(mean_dd).max():.2f} | "
                 f"{f2(float(np.nanmedian(sem0)))} | {f2(float(np.nanmedian(semd)))} |")
    L += ["", "Standard errors treat frames as independent (one every "
          f"{meta['sample_ps']} ps); with fewer than ~10 paired frames they are rough.", ""]
    (d / "summary.md").write_text("\n".join(L) + "\n")

    import csv
    with (d / "shifts.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["atom", "element"] + [f"{h}_{xc}" for xc in xcs for h in ("sigma", "sigma_sem", "delta",
                                                                               "delta_sem")]
                   + ["ddelta", "ddelta_sem", "n_frames"])
        for i, e in enumerate(syms):
            row = [i, e]
            for xc in xcs:
                ms, ss = stats(iso[xc][:, i])
                md, sd = stats(shift[xc][:, i])
                row += [f"{ms:.4f}", f2(ss, 4), f2(md, 4), f2(sd, 4)]
            m, s = stats(shift[a1][:, i] - shift[a0][:, i])
            w.writerow(row + [f2(m, 4), f2(s, 4), len(paired)])
    print(d / "summary.md")


# ----------------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("md", help="water box + LoupMD NPT/NVT -> frames.npz")
    q.add_argument("--dir", required=True)
    g = q.add_mutually_exclusive_group()
    g.add_argument("--solute", default="ala4", help="catalog molecule (benchmarks/solvation_nmr)")
    g.add_argument("--xyz", help="solute .xyz (line 2 JSON may give the charge)")
    q.add_argument("--solvent", default="water", help="name[:mole fraction],... of loupdft.solvent_box.LIQUIDS, or an "
                   ".xyz whose line 2 is JSON with the liquid's density in g/cm^3; e.g. cdcl3 or water:0.8,methanol:0.2")
    q.add_argument("--salt", default="", help="cation:anion:mol/l,... e.g. H3O:ClO4:0.1 (loupdft.solvent_box.IONS)")
    q.add_argument("--r-drop", type=float, default=8.0, help="embedded shell radius the box is sized for (A)")
    q.add_argument("--box", type=float, default=0.0, help="cubic box edge (A); 0: 2 (radius + r_drop + 1)")
    q.add_argument("--protocol", default="npt-nvt", choices=sorted(PROTOCOLS),
                   help="npt-nvt: off24 NPT 10 ps + NVT, 1 fs (original; off24 is broken in LoupMD 0.0.9/0.0.14). "
                   "polar-nvt: MACE-POLAR-1-M, NVT only at packed density, relax + 10 ps discarded, 0.5 fs. "
                   "The options below override the protocol's values.")
    q.add_argument("--npt-ps", type=float, default=None)
    q.add_argument("--nvt-equil-ps", type=float, default=None, help="NVT equilibration before sampling (ps)")
    q.add_argument("--nvt-ps", type=float, default=40.0)
    q.add_argument("--sample-ps", type=float, default=1.0)
    q.add_argument("--dt-fs", type=float, default=None)
    q.add_argument("--temperature", type=float, default=298.15)
    q.add_argument("--npt-model", default=None)
    q.add_argument("--density", type=float, default=None,
                   help="without NPT: rescale the box to this water density (g/cm^3) first; 0 = keep the box")
    q.add_argument("--nvt-model", default=None)
    q.add_argument("--seed", type=int, default=1)
    q.add_argument("--gpu", default="0")
    q.add_argument("--dry-run", action="store_true", help="print the box and step counts only")

    q = sub.add_parser("nmr", help="references + per-frame solvated NMR for one functional")
    q.add_argument("--dir", required=True)
    q.add_argument("--xc", required=True, help="pbe0, tenxc (correlated GIAO-TenXC v4), or another shielding() xc")
    q.add_argument("--level", default="3a", choices=sorted(LEVELS), help="embedding of the waters within r_drop")
    q.add_argument("--r-drop", type=float, default=None, help="embedded shell radius (A); default: the MD's")
    q.add_argument("--r-qm-shell", type=float, default=0.0,
                   help="waters with any atom within this (A) of any solute atom go into QM (2.5: the H-bonded ones)")
    q.add_argument("--sigma", type=float, default=1.5,
                   help="Gaussian width (A) of the MACE-POLAR charges/dipoles in the Fock matrix (2m, 3a); 1.5 is the "
                   "model's own width, which nearly hides first-shell H-bonds (tools/mace_charge_tail.py smearing)")
    q.add_argument("--split", action="store_true",
                   help="2m/3a: each water atom's MACE-POLAR charge as point nucleus + Gaussian electron cloud "
                   "(charge penetration) instead of one Gaussian of --sigma")
    q.add_argument("--periodic", action="store_true",
                   help="embed the whole periodic box with Ewald electrostatics (needs --outer none; sets r_drop to all)")
    q.add_argument("--outer-solvent", default="water", help="dielectric of the outer continuum")
    q.add_argument("--lagged-hooks", action="store_true",
                   help="NativeRKS: refresh solvent/embedding intermittently, then check tight self-consistency")
    q.add_argument("--outer-cavity", choices=("auto", "qm", "droplet"), default="auto",
                   help="continuum cavity: around the droplet, or around the QM atoms (overlaps the embedded waters); "
                   "auto: the droplet where the level and continuum support it")
    q.add_argument("--outer-pad", type=float, default=2.0,
                   help="droplet cavity: sphere radius on the solute atoms = r_drop + this (Angstrom)")
    q.add_argument("--shell-basis", default=None,
                   help="basis of the QM-shell waters (default: --basis), for a locally dense basis on the solute")
    q.add_argument("--freeze-polarizer", action="store_true",
                   help="hold MACE's multipoles once the SCF reaches their noise floor and converge to 1e-10 Ha")
    q.add_argument("--projector", type=float, nargs="?", const=1.0, default=None, metavar="SCALE",
                   help="exchange repulsion from the embedded waters' frozen occupied orbitals (projector.py)")
    q.add_argument("--pauli", default=None,
                   help="JSON file {element: [A_Ha, beta_Bohr^-2]} (e.g. from tools/fit_pauli_wall.py): a local "
                   "Gaussian exchange-repulsion wall on each embedded atom (2m, 3a, 3b, 2c)")
    q.add_argument("--tag", help="output subdirectory (default: the xc), e.g. pbe0_mace and pbe0_qmshell for two "
                   "solvation models with one functional on the same frames; report --xcs takes these names")
    q.add_argument("--outer", default="iefpcm", help="continuum outside the droplet and for the references (none: no continuum, gas-phase references)")
    q.add_argument("--basis", default="pcSseg-1")
    q.add_argument("--auxbasis", default="def2-universal-jkfit")
    q.add_argument("--grid", type=int, default=3)
    q.add_argument("--refs", default=str(REPO.parent / "xyz" / "TMS.xyz") + "," + str(REPO.parent / "xyz" / "NH3.xyz"),
                   help="reference geometries: TMS (H, C) and NH3 (N), comma-separated")
    q.add_argument("--polar-model", default=os.environ.get("POLAR_MODEL", "polar1-m"),
                   help="MACE-POLAR-1 model for 2m/3a: LoupMD label (downloaded if missing) or file path")
    q.add_argument("--gpu", default="0")
    q.add_argument("--budget", type=float, default=0.0, help="seconds; stop before a frame would overrun")
    q.add_argument("--shard", default="0/1", help="i/n: this worker takes frames k with k %% n == i (one worker per "
                   "GPU on the same --tag); shard 0 also computes the references")
    q.add_argument("--interval", type=float, default=0.05)
    q.add_argument("--frames", default=None, help="lo:hi, only frames lo <= k < hi (default: all)")
    q.add_argument("--warm-start", action="store_true",
                   help="contiguous frame block per worker in time order; each SCF starts from the previous frame's "
                   "density, Kabsch-aligned on the solute (NativeRKS functionals only)")
    q.add_argument("--adaptive-pcm", action="store_true",
                   help="ImplicitSolvent(adaptive_tol=True) for the outer continuum: loose GMRES early in the SCF")

    q = sub.add_parser("report", help="summary.md + shifts.csv from the paired frames")
    q.add_argument("--dir", required=True)
    q.add_argument("--xcs", default="pbe0,tenxc",
                   help="runs to compare (nmr --tag names, default the xc); the first is the baseline")
    a = p.parse_args()
    {"md": cmd_md, "nmr": cmd_nmr, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
