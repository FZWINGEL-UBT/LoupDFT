"""Probe TenXC v7 (a_sr, omega_x) on FeO+, Fe(CO)5 BDE, and [CuCl4]2- Jahn-Teller."""
from __future__ import annotations

import math
import time
import numpy as np
from pyscf import gto
from loupdft.tenxc_v7 import TenXCV7, _vxc_v7_rks, _vxc_v7_uks

KCAL = 627.5094740631


def cucl4(r, th_deg):
    th = math.radians(th_deg)
    xy, z = r * math.sin(th), r * math.cos(th)
    return (
        f"Cu 0 0 0\nCl {xy:.5f} 0 {z:.5f}\nCl {-xy:.5f} 0 {z:.5f}\n"
        f"Cl 0 {xy:.5f} {-z:.5f}\nCl 0 {-xy:.5f} {-z:.5f}"
    )


SYS = {
    "FeO+_6": ("Fe 0 0 0; O 0 0 1.64", 1, 5),
    "FeO+_4": ("Fe 0 0 0; O 0 0 1.61", 1, 3),
    "CO": ("C 0 0 0; O 0 0 1.128", 0, 0),
    "FeCO5": (
        "Fe 0 0 0\nC 0 0 1.807\nO 0 0 2.944\nC 0 0 -1.807\nO 0 0 -2.944\n"
        "C 1.827 0 0\nO 2.964 0 0\nC -0.9135 1.5822 0\nO -1.4820 2.5669 0\n"
        "C -0.9135 -1.5822 0\nO -1.4820 -2.5669 0",
        0,
        0,
    ),
    "FeCO4_T": (
        "Fe 0 0 0\nC 0 1.710 0.622\nO 0 2.785 1.013\nC 0 -1.710 0.622\nO 0 -2.785 1.013\n"
        "C 1.430 0 -1.120\nO 2.330 0 -1.825\nC -1.430 0 -1.120\nO -2.330 0 -1.825",
        0,
        2,
    ),
    "CuCl4_D2d": (cucl4(2.26, 62.0), -2, 1),
    "CuCl4_D4h": (cucl4(2.26, 90.0), -2, 1),
}
RXNS = [
    ("FeO+ (6S - 4D) [ref -24.5]", [("FeO+_6", 1), ("FeO+_4", -1)]),
    ("Fe(CO)5 BDE    [ref +42.0]", [("FeCO4_T", 1), ("CO", 1), ("FeCO5", -1)]),
    ("CuCl4 (D2d-D4h)[ref  -8.0]", [("CuCl4_D2d", 1), ("CuCl4_D4h", -1)]),
]

for a_sr, ox in [(0.25, 0.58), (0.35, 0.50), (0.50, 0.42)]:
    t0 = time.perf_counter()
    res = {}
    for k, (geom, chg, spin) in SYS.items():
        m = gto.M(atom=geom, basis="def2-tzvp", charge=chg, spin=spin, verbose=0)
        tx = TenXCV7(
            m, a_sr=a_sr, omega_x=ox, omega_lo=0.42, omega_hi=1e6, c_mr_os=0.65,
            sigma2=4.0, grid_level=2, dyson_grid_level=0, nomega=16, frozen_core=True,
            lr_compress=1e-6, conv_tol=1e-7, max_cycle=120, level_shift=0.1, ozaki_slices=-1,
        )
        r = tx.kernel()
        if not tx.unrestricted:
            nocc = m.nelectron // 2
            xc = np.sqrt(2.0) * r.mo_coeff[:, :nocc]
            _, ex, _ = _vxc_v7_rks(tx.fit_j, xc, x_scale=1.0 - a_sr, c_scale=0.0, omega_x=ox, omega_lo=0.42, omega_hi=1e6, c_mr_os=0.65)
            _, ec0, _ = _vxc_v7_rks(tx.fit_j, xc, x_scale=0.0, c_scale=1.0, omega_x=ox, omega_lo=0.42, omega_hi=0.42, c_mr_os=0.0)
        else:
            na, nb = m.nelec
            ca, cb = r.mo_coeff[0][:, :na], r.mo_coeff[1][:, :nb]
            _, _, ex, _ = _vxc_v7_uks(tx.fit_j, ca, cb, x_scale=1.0 - a_sr, c_scale=0.0, omega_x=ox, omega_lo=0.42, omega_hi=1e6, c_mr_os=0.65)
            _, _, ec0, _ = _vxc_v7_uks(tx.fit_j, ca, cb, x_scale=0.0, c_scale=1.0, omega_x=ox, omega_lo=0.42, omega_hi=0.42, c_mr_os=0.0)
        ecv7 = r.e_xc_sr - ex
        e_no_c = r.e_scf - ecv7
        res[k] = dict(e_no_c=e_no_c, ec0=ec0, ecv7=ecv7, dys=r.e_c_dyson, drpa=r.e_drpa_lr, mros=r.e_c_mr_os, conv=r.converged, nit=r.n_iter)
        tx.close()
    ok = all(v["conv"] for v in res.values())
    print(f"=== a_sr={a_sr:.2f}, ox={ox:.2f} ({time.perf_counter()-t0:.1f}s) | conv={ok} ===", flush=True)
    for k, v in res.items():
        if not v["conv"]:
            print(f"  WARN {k} nit={v['nit']}", flush=True)
    for lbl, terms in RXNS:
        def sm(fn):
            return sum(c * fn(res[k]) for k, c in terms) * KCAL
        e_ueg = sm(lambda r: r["e_no_c"] + r["ecv7"] + r["dys"] + 0.65 * r["mros"])
        e_dmp = sm(lambda r: r["e_no_c"] + 0.75 * r["ecv7"] + 0.25 * r["ec0"] + r["dys"] + 0.65 * r["mros"])
        e_hyb = sm(lambda r: r["e_no_c"] + 0.50 * r["ec0"] + r["dys"] + 0.65 * r["mros"])
        dmr = sm(lambda r: r["mros"])
        print(f"  {lbl:28s} | UEG={e_ueg:+6.2f} | DMP(0.25)={e_dmp:+6.2f} | HYB(0.50)={e_hyb:+6.2f} | dMR={dmr:+6.2f}", flush=True)
