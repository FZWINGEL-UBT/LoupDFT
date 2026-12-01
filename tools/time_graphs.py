"""SCF wall time with and without CUDA Graphs (ScfOptions::cuda_graphs) on small label-like cells, where the
H products are many short launches. Runs alternate off / on, `--repeat` times each; reports the median and
the replays. A workstation job (tools/ws_job.sh), not the PC's GPU.

    python tools/time_graphs.py [--repeat N] [--case NAME ...]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))
import scorecard  # noqa: E402
import test_paw  # noqa: E402
import test_ultrasoft  # noqa: E402
import util  # noqa: E402
from loupdft.system import System  # noqa: E402


def cases():
    return {
        "si2_k444_pbe": (util.silicon(), dict(ecut=15.0, xc="pbe", kmesh=(4, 4, 4)), {}),
        "si16_k222_pbe": (scorecard.supercell(util.silicon(), (2, 2, 2)), dict(ecut=12.0, xc="pbe", kmesh=(2, 2, 2)), {}),
        "lif_k222_r2scan": (util.lif(), dict(ecut=18.0, xc="r2scan", kmesh=(2, 2, 2)), {}),
        "h2o_gamma_pbe": (scorecard.water(), dict(ecut=40.0, xc="pbe"), {}),
        "ch4_gamma_r2scan": (scorecard.methane(), dict(ecut=40.0, xc="r2scan"), {}),
        "si2_paw_k222": (test_paw.si2(), dict(ecut=15.0, ecut_rho=60.0, nbands=8, kmesh=(2, 2, 2)), {}),
        "au2_us_k122": (test_ultrasoft.gold_pair(), dict(ecut=12.5, ecut_rho=100.0, nbands=18,
                                                         smearing="marzari-vanderbilt", kmesh=(1, 2, 2)),
                        {"smearing_width": 0.02, "mix_alpha": 0.5}),
    }


def once(st, build, run, graphs):
    with System(**build, **st) as s:
        t0 = time.perf_counter()
        r = s.scf(scf_max_iter=100, cuda_graphs=graphs, **run)
        return time.perf_counter() - t0, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=4)
    ap.add_argument("--case", nargs="*")
    a = ap.parse_args()
    for name, (st, build, run) in cases().items():
        if a.case and name not in a.case:
            continue
        once(st, build, run, 1)  # warm the process (kernels loaded, handles made)
        times = {0: [], 1: []}
        info = {}
        for _ in range(a.repeat):
            for g in (0, 1):
                dt, r = once(st, build, run, g)
                times[g].append(dt)
                info[g] = r
        t0, t1 = statistics.median(times[0]), statistics.median(times[1])
        print(f"{name:18s} off {t0:7.3f} s  on {t1:7.3f} s  ({100 * (t1 / t0 - 1):+5.1f} %)  steps "
              f"{info[0]['iterations']}/{info[1]['iterations']}  H {info[1]['h_applications']}  replays "
              f"{info[1]['graph_replays']}  dE {abs(info[1]['energy'] - info[0]['energy']):.1e}", flush=True)


if __name__ == "__main__":
    main()
