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
    # GIPAW (PP_GIPAW): valence reconstruction orbitals (label, l, rc, rc_us, r phi_AE, r phi_PS), core
    # orbitals (label, n, l, r R) and the local potentials (Ha; None if absent)
    has_gipaw: bool = False
    paw_as_gipaw: bool = False
    gipaw_orbitals: list = field(default_factory=list)
    gipaw_core: list = field(default_factory=list)
    gipaw_vloc_ae: np.ndarray | None = None
    gipaw_vloc_ps: np.ndarray | None = None
    qqq: np.ndarray | None = None  # ultrasoft / PAW: q_ij = int Q_ij (PP_Q), (nbeta, nbeta)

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
    pm = re.search(r"<PP_MESH(\s[^>]*)>", text, re.S)
    if pm and "mesh" in _attrs(pm.group(1)):  # the arrays' length (some PAW files state a larger mesh_size)
        mesh = int(_attrs(pm.group(1))["mesh"])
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
    _normalise_wfcs(u, text, head, truth)
    _read_gipaw(u, text, head, truth, mesh)
    return u


def _read_gipaw(u, text, head, truth, mesh):
    u.paw_as_gipaw = truth(head.get("paw_as_gipaw", "F"))
    m = re.search(r"<PP_GIPAW(\s[^>]*)?>(.*?)</PP_GIPAW>", text, re.S)
    if not m:
        _paw_as_gipaw(u, text, head, truth, mesh)
        return
    g = m.group(2)
    ival = lambda a, k: int(round(float(a[k])))
    for a, body in re.findall(r"<PP_GIPAW_CORE_ORBITAL\.\d+(\s[^>]*)>(.*?)</PP_GIPAW_CORE_ORBITAL\.\d+>", g, re.S):
        a = _attrs(a)
        v = np.array(body.replace("D", "E").split(), dtype=float)
        assert len(v) == mesh
        u.gipaw_core.append(dict(label=a.get("label", ""), n=ival(a, "n"), l=ival(a, "l"), u=v))
    for a, body in re.findall(r"<PP_GIPAW_ORBITAL\.\d+(\s[^>]*)>(.*?)</PP_GIPAW_ORBITAL\.\d+>", g, re.S):
        a = _attrs(a)
        ae = _block(body, "PP_GIPAW_WFS_AE")[1]
        ps = _block(body, "PP_GIPAW_WFS_PS")[1]
        assert len(ae) == mesh and len(ps) == mesh
        u.gipaw_orbitals.append(dict(label=a.get("label", ""), l=ival(a, "l"), rc=float(a["cutoff_radius"]),
                                     rc_us=float(a.get("ultrasoft_cutoff_radius", a["cutoff_radius"])), ae=ae, ps=ps))
    vae = _block(g, "PP_GIPAW_VLOCAL_AE")[1]
    vps = _block(g, "PP_GIPAW_VLOCAL_PS")[1]
    u.gipaw_vloc_ae = None if vae is None else vae * RY
    u.gipaw_vloc_ps = None if vps is None else vps * RY
    _paw_as_gipaw(u, text, head, truth, mesh)


def _paw_as_gipaw(u, text, head, truth, mesh):
    """PAW sets with paw_as_gipaw: the partial waves are the reconstruction's orbitals, out to the augmentation
    sphere (as the engine reads them)."""
    if truth(head.get("is_paw", "F")) and u.paw_as_gipaw and not u.gipaw_orbitals:
        aug = re.search(r"<PP_AUGMENTATION(.*?)>", text, re.S)
        a = _attrs(aug.group(1)) if aug else {}
        ir = int(a.get("cutoff_r_index", a.get("iraug", 0)))
        for i, l in enumerate(u.beta_l):
            ae = _block(text, f"PP_AEWFC.{i + 1}")[1]
            ps = _block(text, f"PP_PSWFC.{i + 1}")[1]
            assert len(ae) == mesh and len(ps) == mesh
            rc = float(a["cutoff_r"]) if "cutoff_r" in a else float(u.r[ir - 1])
            u.gipaw_orbitals.append(dict(label=f"paw{i + 1}", l=l, rc=rc, rc_us=rc, ae=ae, ps=ps))
    u.has_gipaw = bool(u.gipaw_orbitals)


def _normalise_wfcs(u, text, head, truth):
    """Quantum ESPRESSO's upf_check_atwfc_norm, as the engine reads the files: an atomic wavefunction of
    occupation >= 0 whose norm (with the overlap of ultrasoft and PAW data sets, from the file's q) is off 1
    by more than 1e-6 is scaled to norm 1."""
    from loupdft.pyref.basis import simpson

    us = truth(head.get("is_ultrasoft", "F")) or truth(head.get("is_paw", "F"))
    nbeta = len(u.rbeta)
    q = _block(text, "PP_Q")[1] if us and nbeta else None
    qqq = q.reshape(nbeta, nbeta) if q is not None else None
    u.qqq = qqq
    kk = max(u.beta_cut) if nbeta else 0
    if us and truth(head.get("is_paw", "F")):
        aug = re.search(r"<PP_AUGMENTATION(.*?)>", text, re.S)
        a = _attrs(aug.group(1)) if aug else {}
        kk = max(kk, int(a.get("cutoff_r_index", a.get("iraug", 0))))
    for i, c in enumerate(u.rchi):
        if u.wfc_occ[i] < 0.0:
            continue
        norm = simpson(c * c, u.rab)
        if norm < 1e-8:
            u.wfc_occ[i] = -1e-8
            continue
        if qqq is not None:
            work = np.array([simpson(u.rbeta[b][:kk] * c[:kk], u.rab[:kk]) if u.beta_l[b] == u.wfc_l[i] else 0.0
                             for b in range(nbeta)])
            norm += float(work @ qqq @ work)
        norm = np.sqrt(norm)
        if abs(norm - 1.0) > 1e-6:
            u.rchi[i] = c / norm
