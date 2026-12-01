"""The precision scorecard (the second review's precision programme, PLAN.md section 10): what a label generator
should watch, over label-like cells from a cold start, with nothing corrected afterwards.

Per case and seed (atoms rattled by up to `--rattle` Bohr):
- failed starts: an SCF that does not converge at the default tolerances from a cold start (and whether the
  direct-minimisation fallback, direct_min = 1, rescued it);
- SCF steps;
- the raw net force |sum_a F_a| / N (the calculator subtracts it by default; here it is shown as computed: the
  grid's egg-box drift and anything that breaks translation invariance);
- the residual in the Hamiltonian rebuilt at the output density, and the bands' orthonormality
  (ScfResult::final_residual, final_orthonormality).
Per molecule: translations by fractions of a grid step (0, 1/4, 1/2, 3/4 along a fixed direction): the spread
of the energy (Ha/atom) and of the forces (Ha/Bohr) over them, the egg-box effect a molecular label carries.

    python tools/scorecard.py [--case NAME ...] [--seeds N] [--rattle B] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import util  # noqa: E402
from loupdft.system import System  # noqa: E402


def molecule(symbols, positions, box):
    """A molecule centred in a cubic box (positions in Bohr)."""
    pos = np.asarray(positions, dtype=float)
    pos = pos - pos.mean(axis=0) + 0.5 * box
    species = sorted(set(symbols), key=symbols.index)
    return dict(cell=box * np.eye(3), species=[util.dojo(s) for s in species],
                atom_species=[species.index(s) for s in symbols], frac=pos / box)


def water(box=14.0):
    r, th = 1.809, np.deg2rad(104.5)
    return molecule(["O", "H", "H"], [[0, 0, 0], [r, 0, 0], [r * np.cos(th), r * np.sin(th), 0]], box)


def methane(box=14.0):
    d = 2.06 / np.sqrt(3.0)
    return molecule(["C", "H", "H", "H", "H"],
                    [[0, 0, 0], [d, d, d], [d, -d, -d], [-d, d, -d], [-d, -d, d]], box)


def supercell(st, reps):
    reps = np.asarray(reps)
    shifts = np.array([[i, j, k] for i in range(reps[0]) for j in range(reps[1]) for k in range(reps[2])])
    frac = np.concatenate([(st["frac"] + s) / reps for s in shifts])
    return {**st, "cell": st["cell"] * reps[:, None], "frac": frac,
            "atom_species": list(st["atom_species"]) * len(shifts)}


def iron_bcc(a=5.42):
    return dict(cell=a * np.eye(3), species=[util.dojo("Fe")], atom_species=[0, 0],
                frac=np.array([[0, 0, 0], [0.5, 0.5, 0.5]], dtype=float))


def cases():
    import test_paw
    import test_ultrasoft
    metal = dict(smearing="marzari-vanderbilt", smearing_width=0.01)
    return {
        # name: (structure, build, run, molecule?)
        "si16_pbe": (supercell(util.silicon(), (2, 2, 2)), dict(ecut=12.0, xc="pbe", kmesh=(2, 2, 2)), {}, False),
        "lif_r2scan": (util.lif(), dict(ecut=18.0, xc="r2scan", kmesh=(2, 2, 2)), {}, False),
        "sio_tric_pbe": (util.triclinic_sio(), dict(ecut=20.0, xc="pbe", kmesh=(2, 2, 2)), {}, False),
        "fe2_spin_pbe": (iron_bcc(), dict(ecut=30.0, xc="pbe", kmesh=(4, 4, 4), nspin=2, nbands=28,
                                          smearing="marzari-vanderbilt"),
                         {"smearing_width": 0.01, "start_mag:0": 0.6}, False),
        "si2_paw_pbe": (test_paw.si2(), dict(ecut=15.0, ecut_rho=60.0, nbands=8, kmesh=(2, 2, 2)), {}, False),
        "au2_us_pbe": (test_ultrasoft.gold_pair(), dict(ecut=12.5, ecut_rho=100.0, nbands=18,
                                                        smearing="marzari-vanderbilt", kmesh=(1, 2, 2)),
                       {"smearing_width": 0.02}, False),
        "h2o_pbe": (water(), dict(ecut=40.0, xc="pbe"), {}, True),
        "ch4_r2scan": (methane(), dict(ecut=40.0, xc="r2scan"), {}, True),
    }


def rattle(st, amp, rng):
    cart = st["frac"] @ st["cell"] + rng.uniform(-amp, amp, size=st["frac"].shape)
    return {**st, "frac": cart @ np.linalg.inv(st["cell"])}


def solve(st, build, run, direct_min=0):
    with System(**build, direct_min=direct_min, **st) as s:
        t0 = time.time()
        r = s.scf(**run, direct_min=direct_min) if direct_min else s.scf(**run)
        f = s.forces()["forces"] if r["converged"] else None
        return r, f, time.time() - t0, s.fft_dims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="*")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rattle", type=float, default=0.1)
    ap.add_argument("--json")
    a = ap.parse_args()
    out = {}
    for name, (st0, build, run, is_mol) in cases().items():
        if a.case and name not in a.case:
            continue
        nat = len(st0["atom_species"])
        rows = []
        for seed in range(a.seeds):
            st = rattle(st0, a.rattle, np.random.default_rng(seed)) if seed else st0
            try:
                r, f, dt, dims = solve(st, build, run)
            except Exception as e:  # (a refusal: too few bands, a lost rank)
                print(f"{name:14s} seed {seed}  error: {e}", flush=True)
                rows.append(dict(seed=seed, converged=False, steps=0, time=0.0, error=str(e),
                                 final_residual=float("nan"), orthonormality=float("nan"), rho_err=float("nan")))
                continue
            row = dict(seed=seed, converged=r["converged"], steps=r["iterations"], time=dt,
                       final_residual=r["final_residual"], orthonormality=r["final_orthonormality"],
                       rho_err=r["rho_err"])
            if not r["converged"]:
                r2, f, _, _ = solve(st, build, run, direct_min=1)
                row["rescued"] = r2["converged"]
            if f is not None:
                row["net_force"] = float(np.linalg.norm(f.sum(axis=0)) / nat)
                row["max_force"] = float(np.abs(f).max())
            rows.append(row)
            print(f"{name:14s} seed {seed}  conv {row['converged']!s:5s} steps {row['steps']:3d}  "
                  f"net {row.get('net_force', float('nan')):.1e} (max |F| {row.get('max_force', float('nan')):.1e})  "
                  f"final res {row['final_residual']:.1e}  orth {row['orthonormality']:.0e}  {dt:.1f} s"
                  + ("" if row["converged"] else f"  rescued by direct min: {row['rescued']}"), flush=True)
        entry = dict(runs=rows, failed_starts=sum(not x["converged"] for x in rows))
        if is_mol:
            # translations by fractions of a grid step along a fixed direction
            dirn = np.array([0.31, 0.55, 0.77])
            es, fs = [], []
            dims = None
            for k in range(4):
                if dims is None:
                    _, _, _, dims = solve(st0, build, run)
                shift = k / 4.0 * dirn / np.asarray(dims)
                r, f, _, _ = solve({**st0, "frac": st0["frac"] + shift}, build, run)
                es.append(r["energy"])
                fs.append(f)
            entry["translation_energy_spread"] = float((max(es) - min(es)) / nat)
            entry["translation_force_spread"] = float(max(np.abs(x - fs[0]).max() for x in fs))
            entry["translation_net_force"] = float(max(np.linalg.norm(x.sum(axis=0)) / nat for x in fs))
            print(f"{name:14s} translations by 1/4 grid step: energy spread {entry['translation_energy_spread']:.1e} "
                  f"Ha/atom, force spread {entry['translation_force_spread']:.1e} Ha/Bohr, net force up to "
                  f"{entry['translation_net_force']:.1e}", flush=True)
        out[name] = entry
    print("\nscorecard")
    print(f"{'case':14s} {'failed':>6s} {'steps':>9s} {'net force':>10s} {'final res':>10s} {'orth':>8s} {'transl dE':>10s} {'transl dF':>10s}")
    for name, e in out.items():
        rr = e["runs"]
        steps = [x["steps"] for x in rr]
        net = max((x.get("net_force", 0.0) for x in rr), default=float("nan"))
        fres = max(x["final_residual"] for x in rr if x["converged"]) if any(x["converged"] for x in rr) else float("nan")
        orth = max(x["orthonormality"] for x in rr if x["converged"]) if any(x["converged"] for x in rr) else float("nan")
        te = e.get("translation_energy_spread", float("nan"))
        tf = e.get("translation_force_spread", float("nan"))
        print(f"{name:14s} {e['failed_starts']:>3d}/{len(rr):<2d} {min(steps):>4d}-{max(steps):<4d} {net:10.1e} {fres:10.1e} "
              f"{orth:8.0e} {te:10.1e} {tf:10.1e}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
