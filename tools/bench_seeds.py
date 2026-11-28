"""Compare engine settings on one system over several random starts.

One SCF is one sample of a trajectory: rounding-level changes move its step count by one, which is 5 to 10%
of its time and more than most switches gain. This driver runs every variant from the same list of seeds,
alternating the variants, and prints medians.

    python tools/bench_seeds.py si64 --xc pbe --seeds 5 --variants precond=0 precond=1 "precond=1 shrink=0"

A variant is a list of key=value settings (SCF or system); "default" stands for none.
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
from loupdft.system import System, split_params  # noqa: E402


def value(text):
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system", choices=sorted(bench.systems()))
    ap.add_argument("--xc", default="pbe")
    ap.add_argument("--kmesh", type=int, nargs=3)
    ap.add_argument("--no-symmetry", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--variants", nargs="+", default=["default"])
    args = ap.parse_args()

    st, defaults = bench.systems()[args.system]()
    kmesh = tuple(args.kmesh) if args.kmesh else defaults.get("kmesh", (1, 1, 1))
    kshift = defaults.get("kshift", (0, 0, 0))

    def run(variant, seed):
        settings = dict(defaults.get("scf", {}))
        if variant != "default":
            settings.update({k: value(v) for k, v in (kv.split("=", 1) for kv in variant.split())})
        sysk, scf = split_params(settings)
        with System(ecut=defaults["ecut"], kmesh=kmesh, kshift=kshift, symmetry=not args.no_symmetry, xc=args.xc,
                    profile=0, **sysk, **st) as s:
            t0 = time.perf_counter()
            r = s.scf(seed=seed, **scf)
            t1 = time.perf_counter()
            if not r["converged"]:
                print(f"NOT CONVERGED: {variant}, seed {seed}")
            bands = s.nk * s.get_i("nspin") * s.get_i("nbands")
            return t1 - t0, r["iterations"], r["h_applications"] / bands, r["energy"]

    run(args.variants[0], 1)  # warm-up
    rows = {v: [] for v in args.variants}
    for seed in range(1, args.seeds + 1):
        order = args.variants if seed % 2 else args.variants[::-1]
        for v in order:
            rows[v].append(run(v, seed))
    e0 = rows[args.variants[0]][0][3]
    print(f"{args.system} {args.xc}, {args.seeds} seeds: median SCF time, steps (mean, range), H applications per band (mean)")
    for v in args.variants:
        t = [r[0] for r in rows[v]]
        it = [r[1] for r in rows[v]]
        h = [r[2] for r in rows[v]]
        de = max(abs(r[3] - e0) for r in rows[v])
        print(f"  {v:34s} {statistics.median(t):8.3f} s  (min {min(t):.3f}, max {max(t):.3f})  steps {statistics.mean(it):5.1f} "
              f"({min(it)}-{max(it)})  H/band {statistics.mean(h):5.1f}  max |dE| {de:.1e}")


if __name__ == "__main__":
    main()
