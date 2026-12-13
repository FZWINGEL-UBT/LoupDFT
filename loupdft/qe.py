"""Quantum ESPRESSO (pw.x) as the end-to-end oracle of gates G5 and G6.

Runs are cached under ``tests/_qe_cache`` keyed by the input text and the QE version, so a repeated test
costs nothing. Energies are returned in Hartree, forces in Ha/Bohr, stresses in Ha/Bohr^3 (QE prints
Rydberg units).

The oracle is the newest release, 7.6 (9 Jul 2026), built in ~/qe-7.6 as 7.5 was before it (MPI, OpenMP,
FFTW, no Libxc). LOUPDFT_QE_VERSION=7.5 with LOUPDFT_PW at that build serves the older results: their keys
hold no version.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

QE_VERSION = os.environ.get("LOUPDFT_QE_VERSION", "7.6")
PW = Path(os.environ.get("LOUPDFT_PW", Path.home() / ("wei-qe-7.5" if QE_VERSION == "7.5" else f"qe-{QE_VERSION}")
                         / "source" / "bin" / "pw.x"))
CACHE = Path(os.environ.get("LOUPDFT_QE_CACHE", Path(__file__).resolve().parents[1] / "tests" / "_qe_cache"))
RY = 0.5
HA_TO_EV = 27.211386245988
EF1_KEYS = ("ef1_z_ang", "ef1_rho_e_per_ang", "ef1_v_hartree_ev", "ef1_v_local_ev", "ef1_v_elstat_ev")

XC_NAMES = {"pbe": "PBE", "pbe_qe": "PBE", "lda_pz": "PZ", "lda_pw": "PW", "lda_pw_qe": "PW"}
SMEARING = {"gaussian": "gaussian", "fermi-dirac": "fermi-dirac", "methfessel-paxton": "methfessel-paxton",
            "marzari-vanderbilt": "marzari-vanderbilt"}


# On machines without pw.x (the workstations) the cached results made elsewhere are served: set
# LOUPDFT_QE_CACHE_ONLY=1 and point LOUPDFT_QE_CACHE at a copy of tests/_qe_cache.
CACHE_ONLY = bool(os.environ.get("LOUPDFT_QE_CACHE_ONLY"))


def available() -> bool:
    return PW.exists() or CACHE_ONLY


def write_input(cell, species, atom_species, frac, ecut, kpts, weights, xc, nbnd=None, nspin=1, smearing="none",
                width=0.0, fft=None, start_mag=None, forces=True, pseudo_dir=".", nosym=True, conv_thr=1e-13,
                mixing_beta=0.5, hubbard=None, ecut_rho=None, startingwfc=None, diagonalization=None,
                hubbard_projectors="atomic", tefield=False, dipfield=False, edir=3, emaxpos=0.5,
                eopreg=0.1, eamp=0.0, assume_isolated=None):
    """pw.x input text. species: UPF file names (in pseudo_dir); ecut, ecut_rho (default 4 ecut) and width
    in Hartree.

    hubbard: {species index: (shell, U in Hartree)}, e.g. {0: ("3d", 0.15)}: Dudarev's DFT+U with the
    atomic wavefunctions of the pseudopotential file as projectors ("atomic") or those orthogonalised over
    all atomic wavefunctions ("ortho-atomic").

    Slab electrostatics options (emitted only when enabled so existing cache keys remain byte-identical):
    ``tefield``, ``dipfield``, ``edir``, ``emaxpos``, ``eopreg``, ``eamp`` (Ha/Bohr), ``assume_isolated``
    (e.g. ``'2D'``)."""
    lines = ["&control", "  calculation = 'scf'", "  prefix = 'ldft'", "  outdir = './out'",
             f"  pseudo_dir = '{pseudo_dir}'", "  verbosity = 'high'", "  disk_io = 'none'"]
    if forces:
        lines.append("  tprnfor = .true.")
        if not tefield:
            # QE 7.6 input.f90 disables tstress when tefield = .true.
            lines.append("  tstress = .true.")
    if tefield:
        lines.append("  tefield = .true.")
    if dipfield:
        lines.append("  dipfield = .true.")
    lines += ["/", "&system", "  ibrav = 0", f"  nat = {len(atom_species)}", f"  ntyp = {len(species)}",
              f"  ecutwfc = {2.0 * ecut:.12f}", f"  ecutrho = {2.0 * ecut_rho if ecut_rho else 8.0 * ecut:.12f}", f"  input_dft = '{XC_NAMES[xc]}'"]
    if nosym:
        lines += ["  nosym = .true.", "  noinv = .true."]
    if nbnd:
        lines.append(f"  nbnd = {nbnd}")
    if fft is not None:
        lines += [f"  nr{i + 1} = {fft[i]}" for i in range(3)]
    if smearing != "none":
        lines += ["  occupations = 'smearing'", f"  smearing = '{SMEARING[smearing]}'", f"  degauss = {2.0 * width:.12f}"]
    else:
        lines.append("  occupations = 'fixed'")
    if nspin == 2:
        lines.append("  nspin = 2")
        for i in range(len(species)):
            m = 0.0 if start_mag is None else start_mag[i]
            lines.append(f"  starting_magnetization({i + 1}) = {m}")
    if tefield:
        lines += [
            f"  edir = {int(edir)}",
            f"  emaxpos = {float(emaxpos):.14f}",
            f"  eopreg = {float(eopreg):.14f}",
            f"  eamp = {float(eamp):.14f}",
        ]
    if assume_isolated is not None:
        iso = str(assume_isolated).strip()
        if iso.lower() != "none":
            if iso.lower() == "2d":
                iso = "2D"
            lines.append(f"  assume_isolated = '{iso}'")
    lines += ["/", "&electrons", f"  conv_thr = {conv_thr:.3e}", f"  mixing_beta = {mixing_beta}",
              "  electron_maxstep = 300", "  diago_thr_init = 1.0d-6"]
    if startingwfc:
        # 'random' for data sets whose atomic wavefunctions overlap too much for an atomic start (JTH PAW)
        lines.append(f"  startingwfc = '{startingwfc}'")
    if diagonalization:
        # 'cg' where Davidson's reduced overlap loses definiteness (JTH 1.1 Si PAW in QE 7.5)
        lines.append(f"  diagonalization = '{diagonalization}'")
    lines += ["/", "ATOMIC_SPECIES"]
    for i, f in enumerate(species):
        lines.append(f"X{i + 1} 1.0 {Path(f).name}")
    lines.append("CELL_PARAMETERS bohr")
    for row in np.asarray(cell):
        lines.append("  " + " ".join(f"{x:.14f}" for x in row))
    lines.append("ATOMIC_POSITIONS crystal")
    for s, x in zip(atom_species, np.asarray(frac)):
        lines.append(f"X{int(s) + 1} " + " ".join(f"{v:.14f}" for v in x))
    lines.append("K_POINTS crystal")
    lines.append(str(len(kpts)))
    for k, w in zip(np.asarray(kpts), np.asarray(weights)):
        lines.append(" ".join(f"{v:.14f}" for v in k) + f" {w:.14f}")
    if hubbard:
        lines.append(f"HUBBARD {{{hubbard_projectors}}}")
        for i in sorted(hubbard):
            shell, u = hubbard[i]
            lines.append(f"U X{int(i) + 1}-{shell.lower()} {u * 27.211386245988:.12f}")
    return "\n".join(lines) + "\n"


def parse_output(text: str) -> dict:
    res = {}

    def last(pattern, cast=float):
        m = re.findall(pattern, text)
        return cast(m[-1]) if m else None

    num = r"([-+]?\d+\.\d+(?:[EeDd][-+]?\d+)?)"
    res["converged"] = "convergence has been achieved" in text
    res["energy"] = last(r"!\s+total energy\s+=\s+" + num) * RY
    for key, label in (("e_one", "one-electron contribution"), ("e_hartree", "hartree contribution"),
                       ("e_xc", "xc contribution"), ("e_ewald", "ewald contribution"),
                       ("smearing_term", r"smearing contrib\. \(-TS\)"), ("internal", r"internal energy E=F\+TS")):
        v = last(label + r"\s+=\s+" + num)
        res[key] = None if v is None else v * RY
    v = last(r"electric field correction\s+=\s+" + num)
    res["e_dipole"] = None if v is None else v * RY
    # QE add_efield.f90:189-195 prints total dipole in e*Bohr (despite the "Ry au" label!) and
    # dipole field (tot_dipole = 4*pi*mu/Omega) in Ha/Bohr; potential amplitude is printed in Ry.
    res["dipole"] = last(r"\n\s+Dipole\s+" + num + r"\s+Ry au")
    res["dipole_field"] = last(r"Dipole field\s+" + num)
    v = last(r"Potential amp\.\s+" + num + r"\s+Ry")
    res["potential_amp"] = None if v is None else v * RY
    v = last(r"Hubbard energy\s+=\s+" + num)
    res["e_hubbard"] = None if v is None else v * RY
    # PAW: the one-centre energy and its parts (verbosity 'high'). QE prints the parts in Hartree although
    # it labels them Ry (they sum to half the one-centre energy in Ry), the pseudo parts with their sign in
    # the energy: e_paw_hartree_ps and e_paw_xc_ps here are E_H[n~1] and E_xc[n~1 + n~_c] themselves.
    v = last(r"one-center paw contrib\.\s+=\s+" + num)
    res["e_paw"] = None if v is None else v * RY
    for key, label, sign in (("e_paw_hartree_ae", "PAW hartree energy AE", 1.0),
                             ("e_paw_hartree_ps", "PAW hartree energy PS", -1.0),
                             ("e_paw_xc_ae", "PAW xc energy AE", 1.0), ("e_paw_xc_ps", "PAW xc energy PS", -1.0)):
        v = last(r"-> " + label + r"\s+=\s+" + num)
        res[key] = None if v is None else sign * v
    v = last(r"the Fermi energy is\s+" + num)
    res["fermi_ev"] = v
    res["fermi"] = None if v is None else v / HA_TO_EV
    m = re.search(r"FFT dimensions:\s*\(\s*(\d+),\s*(\d+),\s*(\d+)\)", text)
    res["fft"] = tuple(int(x) for x in m.groups()) if m else None
    v = last(r"total magnetization\s+=\s+" + num)
    res["magnetization"] = v
    v = last(r"absolute magnetization\s+=\s+" + num)
    res["abs_magnetization"] = v
    res["scf_iterations"] = last(r"convergence has been achieved in\s+(\d+)", int)
    forces = re.findall(r"atom\s+(\d+)\s+type\s+\d+\s+force\s+=\s+" + num + r"\s+" + num + r"\s+" + num, text)
    if forces:
        nat = max(int(f[0]) for f in forces)
        # the first block after "Forces acting on atoms" is the total force
        res["forces"] = np.array([[float(x) for x in f[1:]] for f in forces[:nat]]) * RY
    m = re.search(r"total\s+stress\s+\(Ry/bohr\*\*3\)[^\n]*\n((?:\s+[-\d.]+){6}\s*\n){3}", text)
    if m:
        rows = text[m.start():m.end()].splitlines()[1:4]
        # QE prints the stress with the sign of pressure: sigma_QE = -(1/Omega) dE/d eps
        res["stress"] = np.array([[float(x) for x in r.split()[:3]] for r in rows]) * RY
    # eigenvalues (eV) of the last iteration: blocks after "k =" lines; parsed per spin in file order
    blocks = re.split(r"\n\s+k =.*?bands \(ev\):\s*\n", text[text.rfind("End of self-consistent calculation"):])
    eigs = []
    for b in blocks[1:]:
        vals = []
        for line in b.splitlines():
            if not line.strip():
                if vals:
                    break
                continue
            if "occupation" in line or "highest" in line or "Fermi" in line or "SPIN" in line:
                break
            vals += [float(x) for x in re.findall(r"-?\d+\.\d+", line)]
        eigs.append(vals)
    res["eigenvalues_ev"] = eigs
    return res


def parse_ef1(text: str) -> dict:
    """Parse QE 7.6 ``PW/src/printpot.f90`` ``<prefix>.ef1`` planar-averaged potential file.

    Handles both ``nspin=1`` (5 columns: z, rho, V_H, V_loc, V_H+V_loc+V_saw) and ``nspin=2``
    (7 columns: z, rho, spin_up, spin_dn, V_H, V_loc, V_H+V_loc+V_saw).
    """
    rows = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        rows.append([float(tok) for tok in s.split()])
    if not rows:
        raise ValueError("empty .ef1 file")
    data = np.asarray(rows, dtype=float)
    if data.ndim != 2 or data.shape[1] not in (5, 7):
        raise ValueError(f"unexpected .ef1 table shape {data.shape}; expected 5 (nspin=1) or 7 (nspin=2) columns")
    return {
        "ef1_z_ang": data[:, 0],
        "ef1_rho_e_per_ang": data[:, 1],
        "ef1_v_hartree_ev": data[:, -3],
        "ef1_v_local_ev": data[:, -2],
        "ef1_v_elstat_ev": data[:, -1],
    }


def cache_key(text: str, species) -> str:
    """The cache entry of an input: its text, the pseudopotentials' file names and the QE version (none
    for 7.5, whose entries were made before the version was part of the key)."""
    tag = "" if QE_VERSION == "7.5" else f"\nqe-{QE_VERSION}"
    return hashlib.sha256((text + "".join(Path(p).name for p in species) + tag).encode()).hexdigest()[:24]


def pw_version(out: str) -> str:
    """The release pw.x states in its header ("Program PWSCF v.7.6 starts on ...")."""
    m = re.search(r"Program PWSCF v\.(\S+)", out)
    return m.group(1) if m else "unknown"


def run(nproc: int = 4, timeout: int = 1800, **kw) -> dict:
    """Run pw.x for the given calculation (see write_input) or return the cached result."""
    species = [str(p) for p in kw["species"]]
    text = write_input(**kw)
    key = cache_key(text, species)
    cache_file = CACHE / f"{key}.json"
    # The key holds the input text and the pseudopotentials' file names; the entry also records their
    # contents' hashes, so that another file under an old name cannot be served an old reference. Entries
    # made before the hashes were recorded are stamped at their first use.
    upf_hashes = {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in species}
    if cache_file.exists():
        res = json.loads(cache_file.read_text())
        stored = res.get("upf_sha256")
        if stored is None:
            res["upf_sha256"] = upf_hashes
            try:
                cache_file.write_text(json.dumps(res))
            except OSError:
                pass
        elif stored != upf_hashes:
            raise RuntimeError(f"cached Quantum ESPRESSO result {key} was made with other pseudopotential files "
                               f"than {sorted(upf_hashes)}: remove {cache_file} to recompute it")
        for k in ("forces", "stress", *EF1_KEYS):
            if res.get(k) is not None:
                res[k] = np.array(res[k])
        if "fermi" not in res:
            res["fermi"] = None if res.get("fermi_ev") is None else res["fermi_ev"] / HA_TO_EV
        return res
    if not PW.exists():
        raise FileNotFoundError(f"no cached Quantum ESPRESSO result {key} in {CACHE} and no pw.x at {PW}: make the "
                                "reference where pw.x is installed and copy the cache")
    work = CACHE / f"run_{key}"
    work.mkdir(parents=True, exist_ok=True)
    # QE 7.6 printpot.f90 writes <outdir>/<prefix>.ef1 even when disk_io = 'none'.
    (work / "out").mkdir(exist_ok=True)
    for p in species:
        shutil.copy(p, work / Path(p).name)
    (work / "pw.in").write_text(text)
    cmd = ["mpirun", "-np", str(nproc), str(PW), "-in", "pw.in"] if nproc > 1 else [str(PW), "-in", "pw.in"]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    out = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=timeout, env=env)
    (work / "pw.out").write_text(out.stdout)
    if "JOB DONE" not in out.stdout:
        raise RuntimeError(f"pw.x failed in {work}:\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")
    version = pw_version(out.stdout)
    if version != QE_VERSION:
        raise RuntimeError(f"{PW} is Quantum ESPRESSO {version}, not {QE_VERSION} (LOUPDFT_QE_VERSION)")
    res = parse_output(out.stdout)
    ef1_path = work / "out" / "ldft.ef1"
    if ef1_path.exists():
        res.update(parse_ef1(ef1_path.read_text()))
    ser = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res.items()}
    ser["upf_sha256"] = upf_hashes
    ser["qe_version"] = version
    cache_file.write_text(json.dumps(ser))
    shutil.rmtree(work / "out", ignore_errors=True)
    return res
