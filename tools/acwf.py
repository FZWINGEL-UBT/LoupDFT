"""Tier 5 of the blueprint's stress-test suite: the ACWF verification set (Bosoni et al., Nat. Rev. Phys.
6, 45 (2024)): equations of state of unaries (FCC, BCC, SC, diamond) and cubic oxides (X2O, XO, X2O3, XO2,
X2O5, XO3) against the average of the all-electron codes (FLEUR, WIEN2k), a workstation job.

    python tools/acwf.py --data DIR --out results.json [--elements Si Al ...] [--configs X/Diamond XO2 ...]
    python tools/acwf.py --data DIR --out results.json --summary

DIR holds the reference data downloaded from github.com/aiidateam/acwf-verification-scripts (30 Nov 2026):
results-{unaries,oxides}-verification-PBE-v1-AE-average.json and xsf/<element>-<config>.xsf (with "/"
left out of the unaries' names, e.g. Si-X-Diamond.xsf or as the repository names them).

Protocol (ACWF's): seven volumes from 94% to 106% of the reference structure's, PBE, no spin, a k-mesh of
spacing 0.06 1/Angstrom (2 pi included), Fermi-Dirac smearing of 0.0045 Ry, one cutoff for all volumes.
A third-order Birch-Murnaghan fit gives V0, B0, B1; the measure is
    nu = 100 sqrt( dV0^2 + (dB0 / 20)^2 + (dB1 / 400)^2 ),  dY = 2 (Y - Y_AE) / (Y + Y_AE);
nu < 0.10 is excellent, nu < 0.33 good. The blueprint's gate: median nu < 0.10, and nu < 0.33 for at least
98% of the elements.
PseudoDojo NC SR 0.4 PBE standard (72 elements). Where the k-points of a case do not all fit the card, they are
taken in windows (k_window, the largest that fits; --resident: fail instead). Results are appended to --out, and cases already there are
skipped: the run can be stopped and resumed.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loupdft.system import System  # noqa: E402

ANG = 1.0 / 0.529177210903
HA_EV = 27.211386245988
UNARIES = ["X/BCC", "X/Diamond", "X/FCC", "X/SC"]
OXIDES = ["X2O", "XO", "X2O3", "XO2", "X2O5", "XO3"]
# plane-wave cutoffs (Ha): 50 by default; harder data sets of the table (3d metals with semicore states, ...)
ECUT = {"Cr": 60.0, "Mn": 60.0, "Fe": 60.0, "Co": 60.0, "Ni": 60.0, "Cu": 60.0, "Zn": 60.0, "O": 50.0}


SYMBOLS = ("X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr "
           "Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir "
           "Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm").split()


def read_xsf(path):
    lines = [ln.split() for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    i = next(k for k, ln in enumerate(lines) if ln[0] == "PRIMVEC")
    cell = np.array(lines[i + 1:i + 4], float)
    j = next(k for k, ln in enumerate(lines) if ln[0] == "PRIMCOORD")
    n = int(lines[j + 1][0])
    rows = lines[j + 2:j + 2 + n]
    # (the unaries' files name the atoms by atomic number)
    return cell, [SYMBOLS[int(r[0])] if r[0].isdigit() else r[0] for r in rows], np.array([r[1:4] for r in rows], float)


def xsf_path(data, element, config):
    for name in (f"{element}-{config}.xsf", f"{element}-{config.replace('/', '-')}.xsf",
                 f"{element}-{config.split('/')[-1]}.xsf"):
        p = Path(data) / "xsf" / name
        if p.exists():
            return p
    raise FileNotFoundError(f"no structure for {element}-{config} in {data}/xsf")


def birch_murnaghan(volumes, energies):
    """V0, B0, B1 of the third-order Birch-Murnaghan form: a cubic in V^(-2/3), least squares."""
    v, e = np.asarray(volumes, float), np.asarray(energies, float)
    c = np.polyfit(v ** (-2.0 / 3.0), e, 3)
    d1, d2, d3 = np.polyder(c), np.polyder(c, 2), np.polyder(c, 3)
    roots = [r.real for r in np.roots(d1) if abs(r.imag) < 1e-10 and r.real > 0 and np.polyval(d2, r.real) > 0]
    if not roots:
        raise ValueError("no minimum in the fit")
    x0 = min(roots, key=lambda r: abs(r ** -1.5 - v.mean()))
    v0 = x0 ** -1.5
    f2, f3 = np.polyval(d2, x0), np.polyval(d3, x0)
    xv, xvv = -(2.0 / 3.0) * v0 ** (-5.0 / 3.0), (10.0 / 9.0) * v0 ** (-8.0 / 3.0)
    e2 = f2 * xv * xv
    e3 = f3 * xv ** 3 + 3.0 * f2 * xv * xvv
    resid = float(np.abs(np.polyval(c, v ** (-2.0 / 3.0)) - e).max())
    return v0, v0 * e2, -1.0 - v0 * e3 / e2, resid


def nu(v0, b0, b1, ref):
    d = [2.0 * (a - b) / (a + b) for a, b in ((v0, ref["min_volume"]), (b0, ref["bulk_modulus_ev_ang3"]),
                                              (b1, ref["bulk_deriv"]))]
    return 100.0 * float(np.sqrt(d[0] ** 2 + (d[1] / 20.0) ** 2 + (d[2] / 400.0) ** 2)), d


def open_system(windows, **build):
    """The system with every k-point on the device if that fits, else with the largest window of k-points that
    does (k_window: the wavefunctions then live in host memory)."""
    if not windows:
        return System(**build)
    last = None
    for window in (0, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        try:
            return System(k_window=window, **build)
        except Exception as exc:
            if "exceeds the free device memory" not in str(exc):
                raise
            last = exc
    raise last


def run_case(element, config, data, pseudo_dir, ecut, spacing, windows=True):
    cell, symbols, cart = read_xsf(xsf_path(data, element, config))
    kinds = sorted(set(symbols), key=symbols.index)
    species = [str(Path(pseudo_dir) / f"{s}.upf") for s in kinds]
    for p in species:
        if not Path(p).exists():
            raise FileNotFoundError(p)
    frac = cart @ np.linalg.inv(cell)
    cut = ecut if ecut else max(ECUT.get(s, 50.0) for s in kinds)
    volumes, energies, steps, nwin = [], [], [], 1
    for scale in (0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06):
        c = cell * scale ** (1.0 / 3.0)
        b = 2.0 * np.pi * np.linalg.norm(np.linalg.inv(c).T, axis=1)  # 1/Angstrom
        mesh = tuple(int(max(1, np.ceil(x / spacing))) for x in b)
        with open_system(windows, cell=c * ANG, species=species, atom_species=[kinds.index(s) for s in symbols],
                         frac=frac, ecut=cut, xc="pbe", kmesh=mesh, symmetry=True, smearing="fermi-dirac",
                         profile=0) as s:
            r = s.scf(smearing_width=0.00225, scf_etol=1e-10, scf_rtol=1e-8, scf_max_iter=150)
            if not r["converged"]:
                raise RuntimeError(f"SCF not converged at volume scale {scale} ({r['iterations']} steps)")
            volumes.append(abs(np.linalg.det(c)))
            energies.append(r["energy"] * HA_EV)
            steps.append(r["iterations"])
            nk = s.nk
            nwin = max(nwin, s.get_i("k_windows"))
    v0, b0, b1, resid = birch_murnaghan(volumes, energies)
    return dict(v0=v0, b0=b0, b1=b1, fit_residual_ev=resid, volumes=volumes, energies=energies, steps=steps,
                ecut=cut, kmesh=list(mesh), nk=nk, natoms=len(symbols), k_windows=nwin)


def summary(results, refs):
    rows = {k: v for k, v in results.items() if "nu" in v}
    if not rows:
        print("no results")
        return 1
    nus = np.array([v["nu"] for v in rows.values()])
    elements = sorted({k.split("-")[0] for k in rows})
    worst = {el: max(v["nu"] for k, v in rows.items() if k.split("-")[0] == el) for el in elements}
    good = sum(1 for el in elements if worst[el] < 0.33)
    failed = sorted(k for k, v in results.items() if "error" in v)
    print(f"{len(rows)} equations of state, {len(elements)} elements; {len(failed)} cases failed")
    print(f"median nu {np.median(nus):.3f} (gate < 0.10); nu < 0.10: {np.mean(nus < 0.10) * 100:.0f}%, "
          f"nu < 0.33: {np.mean(nus < 0.33) * 100:.0f}% of the equations of state")
    print(f"elements with every nu < 0.33: {good} of {len(elements)} ({100.0 * good / len(elements):.0f}%; gate >= 98%)")
    order = sorted(rows, key=lambda k: -rows[k]["nu"])
    print("largest nu:", ", ".join(f"{k} {rows[k]['nu']:.2f}" for k in order[:12]))
    if failed:
        print("failed:", ", ".join(f"{k} ({results[k]['error'][:60]})" for k in failed[:20]))
    return 0 if np.median(nus) < 0.10 and good >= 0.98 * len(elements) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pseudo", default=str(Path.home() / "loupdft_tables/pseudodojo_nc_sr04_pbe_standard_upf/files"))
    ap.add_argument("--elements", nargs="*")
    ap.add_argument("--configs", nargs="*", default=UNARIES + OXIDES)
    ap.add_argument("--ecut", type=float, default=0.0, help="Ha; 0: the table in this file (50, hard elements 60)")
    ap.add_argument("--spacing", type=float, default=0.06, help="k-point spacing, 1/Angstrom")
    ap.add_argument("--resident", action="store_true",
                    help="every k-point on the device or fail (default: windows of k-points where they do not fit)")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--retry", action="store_true", help="run cases again that failed before")
    a = ap.parse_args()
    refs = {}
    for name in ("unaries", "oxides"):
        refs.update(json.loads((Path(a.data) / f"results-{name}-verification-PBE-v1-AE-average.json").read_text())["BM_fit_data"])
    out = Path(a.out)
    results = json.loads(out.read_text()) if out.exists() else {}
    if a.summary:
        return summary(results, refs)
    elements = a.elements or sorted(p.stem for p in Path(a.pseudo).glob("*.upf"))
    for el in elements:
        for config in a.configs:
            key = f"{el}-{config}"
            if key not in refs or (key in results and not (a.retry and "error" in results[key])):
                continue
            t = time.time()
            try:
                row = run_case(el, config, a.data, a.pseudo, a.ecut, a.spacing, not a.resident)
                row["nu"], row["rel"] = nu(row["v0"], row["b0"], row["b1"], refs[key])
                print(f"{key:<14} nu {row['nu']:6.3f}  dV0 {100 * row['rel'][0]:+.3f}%  dB0 {100 * row['rel'][1]:+.2f}%  "
                      f"dB1 {100 * row['rel'][2]:+.2f}%  {row['nk']} k"
                      f"{' in ' + str(row['k_windows']) + ' windows' if row['k_windows'] > 1 else ''}, "
                      f"{max(row['steps'])} steps, {time.time() - t:.0f} s",
                      flush=True)
            except Exception as exc:  # a failed case is recorded and the run goes on
                row = dict(error=f"{type(exc).__name__}: {exc}")
                print(f"{key:<14} FAILED {row['error'][:160]}", flush=True)
            row["seconds"] = time.time() - t
            results[key] = row
            out.write_text(json.dumps(results, indent=1))
    return summary(results, refs)


if __name__ == "__main__":
    sys.exit(main())
