"""Probe GIAO-NMR heavy-atom shieldings across TenXC v6 vs TenXC v7 Rev 2.1 arms (a_sr, omega, OS-only vs OS+SS).

Uses standard Teale et al. (JCP 138, 024111 (2013)) / Gauss CCSD(T) benchmark molecules in pcSseg-2.
"""
from __future__ import annotations

import time
import numpy as np
from pyscf import gto
from loupdft.tenxc import TenXC
from loupdft.tenxc_nmr import giao_shielding_correlated

# Standard equilibrium geometries (Angstrom) and CCSD(T) heavy-atom isotropic shieldings (ppm, Teale 2013 / Auer)
MOLS = [
    ("HF",   "H 0 0 0; F 0 0 0.9168", [(1, "F", 419.7)]),
    ("H2O",  "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", [(0, "O", 337.9)]),
    ("NH3",  "N 0 0 0.1144; H 0 0.9377 -0.2670; H 0.8121 -0.4689 -0.2670; H -0.8121 -0.4689 -0.2670", [(0, "N", 270.7)]),
    ("CH4",  "C 0 0 0; H 0.6291 0.6291 0.6291; H -0.6291 -0.6291 0.6291; H -0.6291 0.6291 -0.6291; H 0.6291 -0.6291 -0.6291", [(0, "C", 198.9)]),
    ("CO",   "C 0 0 -0.6448; O 0 0 0.4836", [(0, "C", 5.6), (1, "O", -52.9)]),
    ("N2",   "N 0 0 -0.5488; N 0 0 0.5488", [(0, "N", -58.1)]),
    ("HCN",  "H 0 0 -1.564; C 0 0 -0.499; N 0 0 0.654", [(1, "C", 86.3), (2, "N", -13.6)]),
    ("F2",   "F 0 0 -0.706; F 0 0 0.706", [(0, "F", -186.5)]),
]

ARMS = [
    ("v6 (a=.50 om=.42 OS50+SS25)", dict(a_sr=0.50, omega=0.42, c_sr_scale=0.50, c_sr_os=0.50, c_sr_ss=0.25)),
    ("v7a (a=.35 om=.50 OS65+SS0)", dict(a_sr=0.35, omega=0.50, c_sr_scale=0.50, c_sr_os=0.65, c_sr_ss=0.00)),
    ("v7b (a=.25 om=.58 OS65+SS0)", dict(a_sr=0.25, omega=0.58, c_sr_scale=0.50, c_sr_os=0.65, c_sr_ss=0.00)),
    ("v7c (a=.25 om=.42 OS65+SS0)", dict(a_sr=0.25, omega=0.42, c_sr_scale=0.50, c_sr_os=0.65, c_sr_ss=0.00)),
]

for name, kw in ARMS:
    t0 = time.perf_counter()
    errs = []
    details = []
    for mname, geom, targets in MOLS:
        mol = gto.M(atom=geom, basis="def2-tzvp", verbose=0)
        tx = TenXC(
            mol,
            omega=kw["omega"], a_lr_scf=1.0, a_sr_scf=kw["a_sr"], a_sr=kw["a_sr"],
            sr_x="r2scan_ityh", sr_corr="sosex",
            c_sr_scale=kw["c_sr_scale"], c_sr_os=kw["c_sr_os"], c_sr_ss=kw["c_sr_ss"],
            sr_mp2_mode="sr_cross", mp2_exact=True, sigma2=4.0, reg_mode="sigma2_p1",
            xring="sosex", grid_level=3, lr_compress=0.0, nomega=16,
        )
        tx.kernel()
        sh = giao_shielding_correlated(tx)
        iso = np.array([np.trace(sh[i]) / 3.0 for i in range(mol.natm)])
        for idx, el, ref in targets:
            er = float(iso[idx] - ref)
            errs.append(abs(er))
            details.append(f"{mname}({el}):{er:+.1f}")
    print(f"{name:30s} ({time.perf_counter()-t0:4.1f}s) | MAE={np.mean(errs):5.2f} ppm | " + " ".join(details), flush=True)
