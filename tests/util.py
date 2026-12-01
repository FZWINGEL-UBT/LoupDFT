"""Shared test fixtures: pseudopotential files and a few small crystals (Bohr, fractional coordinates)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

PSEUDO_DIR = Path(os.environ.get("LOUPDFT_PSEUDO_DIR", Path.home() / "loupdft_pseudo"))

UPF = {
    "Si": "Si_ONCV_PBE-1.1.upf",
    "O": "O_ONCV_PBE-1.0.upf",
    "Ar": "Ar_ONCV_PBE-1.0.upf",
    "Ag": "Ag_ONCV_PBE-1.0.upf",
    "Li": "Li.upf",
    "F": "F.upf",            # PBE, with non-linear core correction
    "Fe": "Fe.pz-n-nc.UPF",  # LDA, with non-linear core correction
    "Ga": "Ga_ONCV_LDA-1.0.upf",
    "N": "N_ONCV_LDA-1.0.upf",
    "Au_us": "Au.pz-rrkjus_aewfc.UPF",   # ultrasoft, LDA (shipped with Quantum ESPRESSO)
    "H": "H.dojo-sr04-pbe-standard.upf",  # PseudoDojo NC SR v0.4 PBE standard (tools/collect_pseudos.sh)
    "Al": "Al.dojo-sr04-pbe-standard.upf",  # the same table, 3 valence electrons, no core correction
    "Si_paw": "Si.jth11-paw-pbe-standard.upf",  # JTH 1.1 PAW, PBE standard (tools/collect_pseudos.sh)
    "Fe_paw": "Fe.jth11-paw-pbe-standard.upf",  # the same table: 3s 3p 3d 4s, 16 electrons
}


def upf(element: str) -> str:
    p = PSEUDO_DIR / UPF[element]
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run tools/collect_pseudos.sh")
    return str(p)


def dojo(element: str) -> str:
    """The PseudoDojo NC SR v0.4 PBE standard file of an element (tools/collect_pseudos.sh copies them)."""
    p = PSEUDO_DIR / f"{element}.dojo-sr04-pbe-standard.upf"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run tools/collect_pseudos.sh")
    return str(p)


def jth(element: str) -> str:
    """The JTH 1.1 PAW PBE standard file of an element (tools/collect_pseudos.sh copies them)."""
    p = PSEUDO_DIR / f"{element}.jth11-paw-pbe-standard.upf"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run tools/collect_pseudos.sh")
    return str(p)


# The JTH 1.1 Fe table names none of its atomic wavefunctions, and Quantum ESPRESSO's Hubbard shells are
# chosen by those names: in order 3s, 4s, 3p, 4p (unbound), 3d, 4d (unbound).
FE_PAW_LABELS = ["3S", "4S", "3P", "4P", "3D", "4D"]


def labelled_fe_paw(directory) -> str:
    """The JTH Fe table with labels on its atomic wavefunctions, written to directory (the same bytes every
    time, so Quantum ESPRESSO's cached results stay valid)."""
    import re

    text = Path(upf("Fe_paw")).read_text()

    def add(match):
        i = int(match.group(1))
        return f'<PP_CHI.{i} label="{FE_PAW_LABELS[i - 1]}"'

    out, n = re.subn(r"<PP_CHI\.(\d+)(?= )", add, text)
    assert n == len(FE_PAW_LABELS), n
    p = Path(directory) / "Fe.jth11-paw-pbe-standard-labelled.upf"
    p.write_text(out)
    return str(p)


def fcc_primitive(a: float) -> np.ndarray:
    return 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])


def bcc_primitive(a: float) -> np.ndarray:
    return 0.5 * a * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])


def silicon(a: float = 10.2, displace: float = 0.0):
    """Diamond Si, 2 atoms. `displace` shifts the second atom along (1, 0.3, -0.2) (fractional)."""
    cell = fcc_primitive(a)
    frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    frac[1] += displace * np.array([1.0, 0.3, -0.2])
    return dict(cell=cell, species=[upf("Si")], atom_species=[0, 0], frac=frac)


def lif(a: float = 7.6, displace: float = 0.0):
    """Rock-salt LiF, 2 atoms (F carries a non-linear core correction)."""
    cell = fcc_primitive(a)
    frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    frac[1] += displace * np.array([1.0, -0.4, 0.3])
    return dict(cell=cell, species=[upf("Li"), upf("F")], atom_species=[0, 1], frac=frac)


def triclinic_sio(displace: float = 0.02):
    """A low-symmetry Si2O2 cell for operator tests (not a real phase)."""
    cell = np.array([[7.1, 0.3, -0.2], [0.9, 6.4, 0.5], [-0.4, 1.1, 8.3]])
    frac = np.array([[0.02, 0.05, 0.01], [0.51, 0.47, 0.55], [0.27, 0.71, 0.22], [0.76, 0.24, 0.79]])
    frac = frac + displace * np.array([[0.3, -0.2, 0.1], [0.0, 0.4, -0.3], [-0.1, 0.1, 0.5], [0.2, 0.0, -0.4]])
    return dict(cell=cell, species=[upf("Si"), upf("O")], atom_species=[0, 0, 1, 1], frac=frac)


def feo_afm(a: float = 8.18, distort: bool = False):
    """Antiferromagnetic (AFM-II) FeO: rock salt doubled along [111], the Fe of alternate (111) planes as two
    species (start their moments with opposite signs). `distort`: a triclinic strain and displacements that
    leave no operation and unequal moments."""
    cell = a * np.array([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]])
    frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]])
    if distort:
        cell = cell @ np.array([[1.0, 0.02, -0.01], [0.0, 0.99, 0.015], [0.0, 0.0, 1.01]])
        frac = frac + np.array([[0.0, 0.0, 0.0], [0.004, -0.003, 0.002], [0.006, 0.002, -0.004], [-0.003, 0.005, 0.001]])
    return dict(cell=cell, species=[upf("Fe"), upf("Fe"), upf("O")], atom_species=[0, 1, 2, 2], frac=frac)


def monkhorst_pack(n1: int, n2: int, n3: int, shift=(0, 0, 0)):
    """Full Monkhorst-Pack grid (no symmetry reduction), fractional, with equal weights."""
    pts = []
    for i in range(n1):
        for j in range(n2):
            for k in range(n3):
                pts.append([(i + 0.5 * shift[0]) / n1, (j + 0.5 * shift[1]) / n2, (k + 0.5 * shift[2]) / n3])
    k = np.array(pts)
    k = k - np.round(k)  # fold into (-0.5, 0.5]
    return k, np.full(len(k), 1.0 / len(k))
