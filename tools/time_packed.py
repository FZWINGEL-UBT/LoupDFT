"""Labelling F frames of one small cell: one packed SCF (System.label_packed, every frame a channel of one
Hamiltonian) against F single-frame SCFs on one system (set_positions + scf, the restart path) and against F
fresh systems. Energies and forces of the frames, wall time per frame, H applications. A workstation job
(tools/ws_job.sh), not the PC's GPU.

    python tools/time_packed.py [--frames F ...] [--repeat N] [--case NAME ...]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))
import scorecard  # noqa: E402
import util  # noqa: E402
from loupdft.system import System  # noqa: E402

RUN = dict(scf_etol=1e-8, scf_rtol=1e-7, scf_max_iter=100)


def cases():
    return {
        "si2_k222_pbe": (util.silicon(), dict(ecut=15.0, xc="pbe", kmesh=(2, 2, 2))),
        "lif2_k222_r2scan": (util.lif(), dict(ecut=18.0, xc="r2scan", kmesh=(2, 2, 2))),
        "h2o_gamma_pbe": (scorecard.water(), dict(ecut=40.0, xc="pbe", kmesh=(1, 1, 1), real_gamma=0)),
        "ch4_gamma_r2scan": (scorecard.methane(), dict(ecut=40.0, xc="r2scan", kmesh=(1, 1, 1), real_gamma=0)),
    }


def frames(st, nf, amp=0.01, seed=7):
    rng = np.random.default_rng(seed)
    cell = np.asarray(st["cell"], dtype=float)
    frac = np.asarray(st["frac"], dtype=float)
    out = []
    for _ in range(nf):
        d = amp * rng.standard_normal(frac.shape)  # Bohr
        out.append(frac + np.linalg.solve(cell.T, d.T).T)
    return np.array(out)


def packed(st, build, fr):
    # the frames' buffers live in the system's arena: room for all of them
    with System(**build, symmetry=False, **st) as s:
        one = s.get_d("arena_mb")
    with System(**build, symmetry=False, arena_mb=int((len(fr) + 2) * one), **st) as s:
        s.set(**RUN)
        t0 = time.perf_counter()
        out = s.label_packed(fr, forces=True)
        dt = time.perf_counter() - t0
        return dt, out, s.get_i("packed_h_applications")


def restarts(st, build, fr):
    with System(**build, symmetry=False, **{**st, "frac": fr[0]}) as s:
        t0 = time.perf_counter()
        e, h = [], 0
        for k, x in enumerate(fr):
            if k:
                s.set_positions(x)
            r = s.scf(**RUN)
            s.forces()
            e.append(r["energy"])
            h += r["h_applications"]
        return time.perf_counter() - t0, e, h


def fresh(st, build, fr):
    t0 = time.perf_counter()
    e, h = [], 0
    for x in fr:
        with System(**build, symmetry=False, **{**st, "frac": x}) as s:
            r = s.scf(**RUN)
            s.forces()
            e.append(r["energy"])
            h += r["h_applications"]
    return time.perf_counter() - t0, e, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, nargs="*", default=[4, 16])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--case", nargs="*")
    a = ap.parse_args()
    for name, (st, build) in cases().items():
        if a.case and name not in a.case:
            continue
        for nf in a.frames:
            fr = frames(st, nf)
            tp, tr, tf = [], [], []
            for _ in range(a.repeat):
                dt, out, hp = packed(st, build, fr)
                tp.append(dt)
                dt, er, hr = restarts(st, build, fr)
                tr.append(dt)
                dt, ef, hf = fresh(st, build, fr)
                tf.append(dt)
            ep = np.array([o["energy"] for o in out])
            conv = sum(o["converged"] for o in out)
            print(f"{name:20s} F={nf:3d}  packed {1e3 * statistics.median(tp) / nf:8.1f} ms/frame ({hp} H, {conv}/{nf} conv)"
                  f"  restarts {1e3 * statistics.median(tr) / nf:8.1f} ({hr} H)"
                  f"  fresh {1e3 * statistics.median(tf) / nf:8.1f} ({hf} H)"
                  f"  max|dE| vs fresh {np.abs(ep - np.array(ef)).max():.1e}", flush=True)


if __name__ == "__main__":
    main()
