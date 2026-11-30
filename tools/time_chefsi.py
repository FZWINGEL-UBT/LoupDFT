"""CheFSI against LOBPCG over several random starts (a workstation job; one SCF is one sample).

    python tools/time_chefsi.py fe16_paw au32_us si512_nb1100 [--seeds 3]

Cases:
  fe16_paw      bcc Fe, 2x2x2 conventional cells (16 atoms), JTH 1.1 PAW, two spins, 2x2x2 k-points
  au32_us       fcc Au, 2x2x2 conventional cells (32 atoms), ultrasoft (LDA), 2x2x2 k-points
  si512_nb1100  Si, 4x4x4 conventional cells, norm-conserving, 1100 bands at one general k-point
                (complex vectors for both solvers), 8 Ha
  si216_nb1000  Si216 with 1000 bands (568 of them empty) at one general k-point, 10 Ha
  si216_nb1000_8ha  the same at 8 Ha (LOBPCG's ten blocks then fit a 20 GiB card)
Variants: LOBPCG (the default, mixed precision), LOBPCG in double precision, CheFSI with the adaptive degree in
double precision and with its filter in single precision (mixed).
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import bench  # noqa: E402
import util  # noqa: E402
from loupdft.system import System  # noqa: E402


def supercell(cell, frac, reps):
    cell, frac = np.asarray(cell, float), np.asarray(frac, float)
    out = []
    for i in range(reps[0]):
        for j in range(reps[1]):
            for k in range(reps[2]):
                out.append((frac + np.array([i, j, k])) / np.array(reps))
    return cell * np.array(reps)[:, None], np.concatenate(out)


def displaced(cell, frac, sigma, seed=703):
    d = np.random.default_rng(seed).normal(0.0, sigma, frac.shape)
    return frac + d @ np.linalg.inv(cell)


def cases():
    out = {}

    def fe16():
        cell, frac = supercell(5.42 * np.eye(3), [[0, 0, 0], [0.5, 0.5, 0.5]], (2, 2, 2))
        st = dict(cell=cell, species=[util.upf("Fe_paw")], atom_species=[0] * 16, frac=displaced(cell, frac, 0.05))
        build = dict(ecut=20.0, ecut_rho=80.0, kmesh=(2, 2, 2), symmetry=False, xc="pbe_qe", nspin=2, nbands=160,
                     smearing="marzari-vanderbilt")
        return st, build, dict(smearing_width=0.01, mix_alpha=0.5, **{"start_mag:0": 0.5})

    def au32():
        fcc = [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]
        cell, frac = supercell(7.67 * np.eye(3), fcc, (2, 2, 2))
        st = dict(cell=cell, species=[util.upf("Au_us")], atom_species=[0] * 32, frac=displaced(cell, frac, 0.05))
        build = dict(ecut=12.5, ecut_rho=100.0, kmesh=(2, 2, 2), symmetry=False, xc="lda_pz", nbands=224,
                     smearing="marzari-vanderbilt")
        return st, build, dict(smearing_width=0.01)

    def si(reps, nbands, ecut):
        st, _ = bench_si(reps)
        build = dict(ecut=ecut, kpts=np.array([[0.25, 0.25, 0.25]]), weights=np.ones(1), symmetry=False, xc="pbe",
                     nbands=nbands)
        return st, build, {}

    def bench_si(reps):
        cell, frac = bench.diamond_conventional(10.2)
        c, f, s = bench.supercell(cell, frac, [0] * 8, reps)
        return dict(cell=c, species=[bench.upf("Si_ONCV_PBE-1.1.upf")], atom_species=s, frac=f), None

    out["fe16_paw"] = fe16
    out["au32_us"] = au32
    out["si512_nb1100"] = lambda: si((4, 4, 4), 1100, 8.0)
    out["si216_nb1000"] = lambda: si((3, 3, 3), 1000, 10.0)
    out["si216_nb1000_8ha"] = lambda: si((3, 3, 3), 1000, 8.0)
    return out


VARIANTS = {
    "lobpcg (mixed)": (dict(), dict()),
    "lobpcg (double)": (dict(precision="double"), dict()),
    "chefsi (adaptive)": (dict(precision="double", eigensolver="chefsi", chefsi_degree=0), dict(eig_iter=1)),
    "chefsi (mixed)": (dict(eigensolver="chefsi", chefsi_degree=0), dict(eig_iter=1)),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", nargs="+", choices=sorted(cases()))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--max-iter", type=int, default=100)
    a = ap.parse_args()
    for name in a.case:
        st, build, scf = cases()[name]()
        rows = {v: [] for v in a.variants}
        for seed in range(0, a.seeds + 1):  # seed 0: warm-up of every variant, not counted
            order = a.variants if seed % 2 else a.variants[::-1]
            for v in order:
                sysk, scfk = VARIANTS[v]
                try:
                    with System(profile=0, **build, **sysk, **st) as s:
                        t0 = time.perf_counter()
                        r = s.scf(seed=max(seed, 1), scf_max_iter=a.max_iter, **scf, **scfk)
                        t1 = time.perf_counter()
                        bands = s.nk * s.get_i("nspin") * s.get_i("nbands")
                        row = (t1 - t0, r["iterations"], r["h_applications"] / bands, r["energy"], r["converged"],
                               s.npw_pad, s.get_i("nbands"))
                except Exception as e:  # (out of memory: report and go on)
                    print(f"{name} {v} seed {seed}: FAILED {str(e)[:200]}", flush=True)
                    continue
                print(f"{name} {v} seed {seed}: {row[0]:.2f} s, {row[1]} steps, H/band {row[2]:.1f}, E {row[3]:.10f}"
                      f"{'' if row[4] else ' NOT CONVERGED'}", flush=True)
                if seed > 0:
                    rows[v].append(row)
        ref = next((r[0][3] for r in rows.values() if r), 0.0)
        some = next((r[0] for r in rows.values() if r), None)
        if some:
            print(f"{name}: {len(st['atom_species'])} atoms, {some[6]} bands, {some[5]} plane waves (padded), "
                  f"{a.seeds} seeds: median SCF time, steps, H applications per band")
        for v in a.variants:
            if not rows[v]:
                print(f"  {v:20s} no result")
                continue
            t = [r[0] for r in rows[v]]
            it = [r[1] for r in rows[v]]
            h = [r[2] for r in rows[v]]
            de = max(abs(r[3] - ref) for r in rows[v])
            print(f"  {v:20s} {statistics.median(t):8.2f} s (min {min(t):.2f}, max {max(t):.2f})  steps "
                  f"{statistics.mean(it):5.1f} ({min(it)}-{max(it)})  H/band {statistics.mean(h):6.1f}  max |dE| {de:.1e}",
                  flush=True)


if __name__ == "__main__":
    main()
