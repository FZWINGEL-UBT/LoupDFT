#!/usr/bin/env python3
"""Fit the Gaussian Pauli wall of embedded water once, against a full-QM water dimer (GPU; LoupDFT + LoupMD).

The wall V(r) = sum_a A_e exp(-beta_e |r - R_a|^2) (per element e of the embedded water) stands in for the exchange
repulsion that a point-charge / Gaussian-charge embedding lacks: without it the QM electrons are pulled into the
embedded molecule (spill-out), most of all with narrow or split charges. Fitted here to one observable only, the
change of the QM water's GIAO shieldings caused by the second water:

    target   d_sigma_ref(g)   = sigma(QM water in the full-QM dimer g)          - sigma(QM water alone)
    model    d_sigma_model(g) = sigma(QM water + embedded water, level 3A, wall) - sigma(QM water alone)

over an O...O scan (2.7-3.5 A) with the QM water as H-bond donor (its H on the embedded O: fixes the O wall) and as
acceptor (an embedded H on the QM O: fixes the H wall); all three QM atoms, residuals scaled by 0.5 ppm (H) and
5 ppm (O). Fit in log(A), log(beta) with scipy least_squares. The charge model is the one the wall will be used with
(--split, or --sigma): fit once per model. Same functional / basis / grid as the production runs. Nothing from the
ala4 frames enters the fit, so the md_nmr_951389 comparison stays an independent test.

    python tools/fit_pauli_wall.py --split --out pauli_split.json --gpu 0
    python tools/fit_pauli_wall.py --sigma 0.7 --out pauli_s07.json --gpu 1

Output JSON: {"O": [A_Ha, beta_Bohr^-2], "H": [...], "meta": {...: rms before/after, per-geometry table}}, the
format tools/md_nmr_compare.py nmr --pauli reads.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

R_OH, THETA = 0.9572, math.radians(104.52)
SCALE = {"H": 0.5, "O": 5.0}


def monomer_donor():
    """Donor water: O at origin, the H-bonding H along +x, the other H in the xy plane."""
    return np.array([[0.0, 0.0, 0.0], [R_OH, 0.0, 0.0],
                     [R_OH * math.cos(THETA), R_OH * math.sin(THETA), 0.0]])


def monomer_acceptor(r_oo, tilt_deg=57.0):
    """Acceptor water at (r_oo, 0, 0): bisector in the xy plane tilted tilt_deg away from the donor, H at +-z."""
    o = np.array([r_oo, 0.0, 0.0])
    t = math.radians(tilt_deg)
    b = np.array([math.cos(t), math.sin(t), 0.0])
    z = np.array([0.0, 0.0, 1.0])
    h = THETA / 2
    return np.array([o, o + R_OH * (math.cos(h) * b + math.sin(h) * z), o + R_OH * (math.cos(h) * b - math.sin(h) * z)])


def geometries(r_list):
    """[(label, qm_positions (3,3), emb_positions (3,3))]: QM water as donor, then as acceptor."""
    out = []
    for r in r_list:
        d, a = monomer_donor(), monomer_acceptor(r)
        out.append((f"donor  R={r:.2f}", d, a))
        out.append((f"acceptor R={r:.2f}", a, d))
    return out


def droplet(qm_pos, emb_pos, full_qm=False):
    from loupdft.qmml import CarvedDroplet
    sym = ["O", "H", "H"]
    qm_p = np.vstack([qm_pos, emb_pos]) if full_qm else qm_pos
    qm_s = sym * 2 if full_qm else sym
    emb_p = np.zeros((0, 3)) if (full_qm or emb_pos is None) else emb_pos
    emb_s = [] if (full_qm or emb_pos is None) else sym
    return CarvedDroplet(
        qm_indices=np.arange(len(qm_s)), solute_indices=np.arange(3), emb_indices=np.arange(len(emb_s)),
        outer_indices=np.arange(0), qm_positions=qm_p, qm_species=qm_s,
        qm_mol_ids=np.repeat(np.arange(len(qm_s) // 3), 3), emb_positions=emb_p, emb_species=emb_s,
        emb_mol_ids=np.ones(len(emb_s), dtype=int), solute_com_orig=np.zeros(3), needs_outer_continuum=False,
        n_qm_solvent_mols=len(qm_s) // 3 - 1, n_emb_mols=len(emb_s) // 3, n_outer_mols=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", action="store_true", help="charge model: nucleus + electron-cloud split")
    ap.add_argument("--sigma", type=float, default=1.5, help="charge model without --split: Gaussian width (A)")
    ap.add_argument("--level", default="3a", choices=["3a", "2"], help="3a (self-consistent) or 2 (MACE one-shot)")
    ap.add_argument("--r", type=float, nargs="+", default=[2.7, 2.85, 3.0, 3.2, 3.5], help="O...O distances (A)")
    ap.add_argument("--xc", default="pbe0")
    ap.add_argument("--basis", default="pcSseg-1")
    ap.add_argument("--auxbasis", default="def2-universal-jkfit")
    ap.add_argument("--grid", type=int, default=3)
    ap.add_argument("--polar-model", default="polar1-m")
    ap.add_argument("--x0", type=float, nargs=4, default=[1.0, 1.0, 0.5, 1.5],
                    help="start A_O beta_O A_H beta_H (Ha, Bohr^-2)")
    ap.add_argument("--max-nfev", type=int, default=40)
    ap.add_argument("--ftol", type=float, default=1e-4, help="relative change of the cost to stop at")
    ap.add_argument("--xtol", type=float, default=1e-3, help="relative change of log(A), log(beta) to stop at")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    a = ap.parse_args()

    from solv_nmr_timing import setup_env
    setup_env(a)
    import loupmd as lm
    from scipy.optimize import least_squares
    from loupdft.qmml import SnapshotNMRConfig, SnapshotNMRPipeline

    ff = lm.load(a.polar_model)
    base = dict(level=a.level, xc=a.xc, basis=a.basis, auxbasis=a.auxbasis, grid_level=a.grid, outer_solvent=None,
                use_kabsch_warmstart=False, smearing_sigma_ang=a.sigma, charge_split=bool(a.split))
    geoms = geometries(a.r)
    sym = ["O", "H", "H"]
    t0 = time.perf_counter()

    def sigma_iso(cfg_kw, d):
        rec, _ = SnapshotNMRPipeline(SnapshotNMRConfig(**base, **cfg_kw), polar_ff=ff).evaluate_snapshot(d)
        return np.asarray(rec["sigma_iso"][:3], float)

    # references: full-QM dimers and the lone QM water (per geometry: the monomers differ between roles)
    ref, vac = [], []
    for label, qm, emb in geoms:
        s_vac = sigma_iso({}, droplet(qm, None))
        s_full = sigma_iso({}, droplet(qm, emb, full_qm=True))
        vac.append(s_vac)
        ref.append(s_full - s_vac)
        print(f"  ref {label}: d_sigma O {ref[-1][0]:+7.2f}  H {ref[-1][1]:+6.2f} {ref[-1][2]:+6.2f} ppm", flush=True)
    ref, vac = np.array(ref), np.array(vac)
    scale = np.array([SCALE[e] for e in sym])

    def model(x):
        wall = None if x is None else {"O": (math.exp(x[0]), math.exp(x[1])), "H": (math.exp(x[2]), math.exp(x[3]))}
        return np.array([sigma_iso({"pauli_wall_map": wall}, droplet(qm, emb)) - v
                         for (_, qm, emb), v in zip(geoms, vac)])

    n_eval = [0]
    t_ref = time.perf_counter() - t0

    def resid(x):
        n_eval[0] += 1
        r = ((model(x) - ref) / scale).ravel()
        print(f"  eval {n_eval[0]:3d}: A_O {math.exp(x[0]):.3f} b_O {math.exp(x[1]):.3f} A_H {math.exp(x[2]):.3f} "
              f"b_H {math.exp(x[3]):.3f}  rms {math.sqrt(np.mean(r * r)):.3f}", flush=True)
        return r

    m0 = model(None)
    rms0 = float(np.sqrt(np.mean(((m0 - ref) / scale) ** 2)))
    print(f"no wall: scaled rms {rms0:.3f}", flush=True)
    lo, hi = np.log([1e-3, 0.1, 1e-3, 0.1]), np.log([50.0, 10.0, 50.0, 10.0])
    fit = least_squares(resid, np.log(a.x0), bounds=(lo, hi), diff_step=0.05, x_scale=1.0, max_nfev=a.max_nfev,
                        ftol=a.ftol, xtol=a.xtol, gtol=1e-6)
    m1 = model(fit.x)
    rms1 = float(np.sqrt(np.mean(((m1 - ref) / scale) ** 2)))
    x = np.exp(fit.x)
    table = [dict(geometry=g[0], ref=ref[k].round(3).tolist(), no_wall=m0[k].round(3).tolist(),
                  wall=m1[k].round(3).tolist()) for k, g in enumerate(geoms)]
    out = {"O": [float(x[0]), float(x[1])], "H": [float(x[2]), float(x[3])],
           "meta": dict(model=("split" if a.split else f"sigma {a.sigma} A"), level=a.level, xc=a.xc, basis=a.basis,
                        grid=a.grid, r_oo=a.r, scale_ppm=SCALE, rms_scaled_no_wall=rms0, rms_scaled_wall=rms1,
                        nfev=int(fit.nfev), n_model_evals=n_eval[0], status=int(fit.status),
                        message=str(fit.message), wall_s=time.perf_counter() - t0, ref_s=t_ref,
                        target="d_sigma(QM water) from the second water: full-QM dimer vs QM + embedded",
                        table=table)}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"wall O A={x[0]:.4f} Ha beta={x[1]:.4f} /Bohr^2; H A={x[2]:.4f} Ha beta={x[3]:.4f} /Bohr^2; "
          f"scaled rms {rms0:.3f} -> {rms1:.3f}; {a.out}", flush=True)
    for t in table:
        print(f"  {t['geometry']:16s} ref O {t['ref'][0]:+7.2f} H {t['ref'][1]:+6.2f}  | no wall O {t['no_wall'][0]:+7.2f}"
              f" H {t['no_wall'][1]:+6.2f}  | wall O {t['wall'][0]:+7.2f} H {t['wall'][1]:+6.2f}")


if __name__ == "__main__":
    main()
