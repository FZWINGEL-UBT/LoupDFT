"""Reader of norm-conserving UPF version 2 files (reference side)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

RY = 0.5  # Rydberg in Hartree


@dataclass
class Upf:
    element: str
    zval: float
    nlcc: bool
    functional: str
    r: np.ndarray
    rab: np.ndarray
    vloc: np.ndarray  # Ha
    rho_atom: np.ndarray  # 4 pi r^2 rho
    rho_core: np.ndarray | None
    beta_l: list = field(default_factory=list)
    rbeta: list = field(default_factory=list)  # r * beta(r)
    beta_cut: list = field(default_factory=list)
    dij: np.ndarray | None = None  # Ha
    wfc_label: list = field(default_factory=list)  # atomic wavefunctions: label, l, occupation, r * chi(r)
    wfc_l: list = field(default_factory=list)
    wfc_occ: list = field(default_factory=list)
    rchi: list = field(default_factory=list)

    @property
    def msh(self) -> int:
        """Points up to the first r > 10 Bohr, made odd (Quantum ESPRESSO's msh)."""
        beyond = np.nonzero(self.r > 10.0)[0]
        m = int(beyond[0]) + 1 if len(beyond) else len(self.r)
        return 2 * ((m + 1) // 2) - 1

    @property
    def kkbeta(self) -> int:
        return max(self.beta_cut) if self.beta_cut else 0

    @property
    def nproj(self) -> int:
        return sum(2 * l + 1 for l in self.beta_l)


def _attrs(s: str) -> dict:
    return {k: v.strip() for k, v in re.findall(r'([\w.]+)\s*=\s*"([^"]*)"', s)}


def _block(text: str, tag: str):
    m = re.search(r"<" + re.escape(tag) + r"(\s[^>]*)?>(.*?)</" + re.escape(tag) + r">", text, re.S)
    if not m:
        return None, None
    return _attrs(m.group(1) or ""), np.array(m.group(2).replace("D", "E").split(), dtype=float)


def read_upf(path) -> Upf:
    text = open(path, "r", errors="replace").read()
    head = _attrs(re.search(r"<PP_HEADER(.*?)/>", text, re.S).group(1))
    truth = lambda s: s.strip(".").lower() in ("t", "true")
    mesh = int(head["mesh_size"])
    nbeta = int(head["number_of_proj"])
    nlcc = truth(head.get("core_correction", "F"))
    _, r = _block(text, "PP_R")
    _, rab = _block(text, "PP_RAB")
    _, vloc = _block(text, "PP_LOCAL")
    _, rho_atom = _block(text, "PP_RHOATOM")
    rho_core = _block(text, "PP_NLCC")[1] if nlcc else None
    u = Upf(element=head.get("element", "?").strip(), zval=float(head["z_valence"]), nlcc=nlcc,
            functional=head.get("functional", ""), r=r, rab=rab, vloc=vloc * RY, rho_atom=rho_atom,
            rho_core=rho_core)
    assert len(r) == mesh == len(rab) == len(vloc)
    for i in range(1, nbeta + 1):
        a, b = _block(text, f"PP_BETA.{i}")
        u.beta_l.append(int(a["angular_momentum"]))
        cut = int(a.get("cutoff_radius_index", mesh))
        u.beta_cut.append(cut if 0 < cut <= mesh else mesh)
        u.rbeta.append(b)
    if nbeta:
        u.dij = _block(text, "PP_DIJ")[1].reshape(nbeta, nbeta) * RY
    for i in range(1, int(head.get("number_of_wfc", 0)) + 1):
        a, c = _block(text, f"PP_CHI.{i}")
        if a is None or len(c) != mesh:
            continue
        u.wfc_label.append(a.get("label", "").upper())
        u.wfc_l.append(int(a["l"]))
        u.wfc_occ.append(float(a.get("occupation", "0").replace("D", "E")))
        u.rchi.append(c)
    return u
