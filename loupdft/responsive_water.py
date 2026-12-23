"""Embedded waters near the solute that respond to it, without a quantum calculation on the solvent.

A water closer than ``r_cut`` to the solute is not a set of MACE-POLAR charges but a frozen molecule: the occupied
orbitals of one gas-phase calculation (its template), placed on the water. Per SCF cycle the solute feels

* the electrostatic potential of the waters' real densities: Gaussian charges and dipoles (``_Template.q0`` ...) for the
  long range plus the density-fitted difference to the real density,
* the Huzinaga repulsion of their occupied orbitals (projector.py), and
* PBE[rho + rho_w] - PBE[rho] of the waters' density on the solver's own grid,

and every water feels the same three from the solute and the other waters, plus the multipoles of the solvent farther
out. Its orbitals follow through the template's inverse orbital Hessian (coupled-perturbed Kohn-Sham, one matrix product
per water): U = -(A + B)^-1 V. Solute and waters converge together. The solvent beyond ``r_cut`` stays as it was.

Shieldings: the current induced in the waters and the overlap of the two sets of orbitals reach the solute's nuclei
through the one-particle density of all orbitals together, P(B) = 2 C (C^T S C)^-1 C^T to first order in the field
(``joint_shielding``). London phases as in projector.py.

Nothing is fitted to shieldings. Templates (one per bond lengths and angle, rounded to 0.015 A and 4 degrees) are
kept in $LOUPDFT_CACHE, or loupdft/ in $XDG_CACHE_HOME or ~/.cache.
"""
from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from pyscf import gto
from pyscf.df import incore
from pyscf.dft import gen_grid, numint
from pyscf.gto.mole import PTR_RINV_ZETA

from ._lib import check, lib
from .gto import _angular_blocks, _ptr, shells_from_mol
from .gto_grad import _atom_of
from .projector import BOHR, _frame, ao_rotation
from .solvation import _ao_centers_from_mol, _nuclear_fields_at_sites

NOCC = 5                      # occupied orbitals of a water
STEP_OH, STEP_ANGLE = 0.015, 4.0  # spacing of the templates, Angstrom and degrees
PAIR_CUT = 9.0                # waters farther apart (O-O, Bohr) do not overlap
FOLLOW_TOL = 1e-4             # the waters stop following the solute below this change of their orbitals
DENSITY_TOL = 1e-4            # ... and below this one their density on the grids is kept
SETTLED, RENEW = 3e-3, 1e-3   # see _potential
FUNCTIONALS = ("pbe", "pbe0")  # repulsion, response and the frozen density's XC term have to fit together

_ARRAYS = ("x", "e", "c", "hinv", "offsets", "z", "q0", "p0", "q_mix", "p_mix", "q_occ", "p_occ", "c1")


@dataclass
class _Template:
    """One gas-phase water. Site quantities are in its local frame; mix: per occupied-virtual rotation (n_mix, sites),
    occ: per occupied orbital."""

    mol: object
    x: np.ndarray        # atoms, Bohr
    e: np.ndarray        # occupied energies
    c: np.ndarray        # all orbitals
    hinv: np.ndarray     # (A + B)^-1
    offsets: np.ndarray  # sites relative to the oxygen
    z: np.ndarray        # their Gaussian widths, as zeta
    q0: np.ndarray
    p0: np.ndarray
    q_mix: np.ndarray
    p_mix: np.ndarray
    q_occ: np.ndarray
    p_occ: np.ndarray
    c1: np.ndarray       # occupied orbitals to first order in the magnetic field
    grid: tuple = None

    def __post_init__(self):
        self.frame = _frame(self.x)

    def points(self):
        """(points relative to the oxygen, weights, orbitals with gradients (4, points, n)) of a small grid."""
        if self.grid is None:
            g = _grid(self.mol)
            ao = numint.eval_ao(self.mol, g.coords, deriv=1) @ self.c
            keep = g.weights * (ao[0][:, :NOCC]**2).sum(axis=1) > 1e-7
            ao = ao[:, keep]
            ao[1:] = np.einsum("xgm,xy->ygm", ao[1:], self.frame)
            self.grid = ((g.coords[keep] - self.x[0]) @ self.frame, g.weights[keep], ao)
        return self.grid


def _grid(mol):
    g = gen_grid.Grids(mol)
    g.level, g.prune = 0, gen_grid.nwchem_prune
    return g.build(with_non0tab=False)


def _ordered(x):
    """A water's atoms with the farther hydrogen (in template steps) first: mirror images share a template."""
    r = [round(np.linalg.norm(x[k] - x[0]) * BOHR / STEP_OH) for k in (1, 2)]
    return x if r[0] >= r[1] else x[[0, 2, 1]]


def _shape(x):
    """(r1, r2, angle) of a water at x (Bohr), rounded to the template spacing."""
    a, b = x[1] - x[0], x[2] - x[0]
    ra, rb = np.linalg.norm(a), np.linalg.norm(b)
    angle = np.degrees(np.arccos(a @ b / ra / rb))
    return (round(round(ra * BOHR / STEP_OH) * STEP_OH, 4), round(round(rb * BOHR / STEP_OH) * STEP_OH, 4),
            round(round(angle / STEP_ANGLE) * STEP_ANGLE, 2))


def _cache_dir():
    root = os.environ.get("LOUPDFT_CACHE")
    if root is None:
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "loupdft"
    return Path(root) / "water_templates_1"


def _path(shape, xc, basis):
    level = re.sub(r"[^a-z0-9]+", "_", f"{xc}_{basis}".lower())
    return _cache_dir() / level / "{:.4f}_{:.4f}_{:.2f}.npz".format(*shape)


_TEMPLATES: dict = {}


def prepare(shapes, xc: str, basis: str):
    """Solve missing templates side by side, one core each (more threads slow such a small molecule down). They come
    back through the cache; template() solves whatever did not make it there."""
    todo = [s for s in dict.fromkeys(map(tuple, shapes))
            if (s, xc.lower(), basis.lower()) not in _TEMPLATES and not _path(s, xc, basis).exists()]
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    n = min(8, cores, len(todo) // 2)
    if n < 2:
        return
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    jobs = [subprocess.Popen([sys.executable, "-m", "loupdft.responsive_water", xc, basis,
                              *(",".join(map(str, s)) for s in todo[i::n])], env=env, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL) for i in range(n)]
    for j in jobs:
        j.wait()


def template(shape, xc: str, basis: str) -> _Template:
    key = (tuple(shape), xc.lower(), basis.lower())
    if key in _TEMPLATES:
        return _TEMPLATES[key]
    from .qmml import _build_pyscf_mol

    r1, r2, angle = shape
    th = np.radians(angle) / 2
    mol = _build_pyscf_mol(["O", "H", "H"], np.array([[0, 0, 0], [r1 * np.sin(th), 0, r1 * np.cos(th)],
                                                      [-r2 * np.sin(th), 0, r2 * np.cos(th)]]), basis)
    path = _path(shape, xc, basis)
    data = None
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as f:
                data = {k: f[k] for k in _ARRAYS}
        except Exception:      # unreadable: solve it again
            data = None
    if data is None or data["c"].shape != (mol.nao, mol.nao):
        data = _solve(mol, xc)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.parent / f".{path.stem}.{os.uname().nodename}.{os.getpid()}.npz"
            np.savez(tmp, **data)
            os.replace(tmp, path)
        except OSError:        # a cache that cannot be written only costs time
            pass
    t = _TEMPLATES[key] = _Template(mol=mol, **data)
    return t


def _solve(mol, xc) -> dict:
    """SCF, inverse Hessian, field response and charge sites of one gas-phase water."""
    from .molecular_nmr import _field_integrals, giao_shielding

    mf = mol.RKS(xc=xc)
    mf.conv_tol = 1e-11
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"water template {xc} did not converge")
    c, e, nvir = mf.mo_coeff, mf.mo_energy, mol.nao - NOCC
    a, b = mf.TDDFT().get_ab()
    hinv = np.linalg.inv((np.asarray(a) + np.asarray(b)).reshape(NOCC * nvir, NOCC * nvir))
    d1 = giao_shielding(mf, return_parts=True)[1]["d1"]
    s, s1, co = mol.intor("int1e_ovlp"), np.asarray(_field_integrals(mol)[1]), c[:, :NOCC]
    c1 = np.array([0.5 * d1[x] @ s @ co + 0.5 * co @ (co.T @ s1[x] @ co) for x in range(3)])

    # Charge sites: s and p Gaussians on the atoms, the bond centres and two lone-pair points, fitted in the Coulomb
    # metric with the electron count as a constraint
    x = mol.atom_coords()
    frame = _frame(x)
    e1, _, e3 = frame.T
    centres = [x[0], x[1], x[2], 0.5 * (x[0] + x[1]), 0.5 * (x[0] + x[2]), x[0] - 0.5 * e1 + 0.6 * e3,
               x[0] - 0.5 * e1 - 0.6 * e3]
    exps = [0.15 * 2.4**np.arange(n) for n in (11, 5, 5)] + [np.array([0.25, 0.6, 1.5])] * 4
    aux = gto.M(atom=[[f"ghost-He{i}", k] for i, k in enumerate(centres)], unit="Bohr", verbose=0,
                basis={f"ghost-He{i}": [[l, [float(z), 1.0]] for l in (0, 1) for z in q] for i, q in enumerate(exps)})
    j3c = incore.aux_e2(mol, aux, "int3c2e")
    far = 1e4                  # monopole and dipole of every function from its potential far away
    vf = gto.intor_cross("int2c2e", gto.fakemol_for_charges(np.vstack([np.eye(3) * far, -np.eye(3) * far])), aux)
    first = [aux.ao_loc[ib] for ib in range(aux.nbas)]
    is_s = np.array([aux.bas_angular(ib) == 0 for ib in range(aux.nbas)])
    moment, mono = np.zeros(aux.nao), np.zeros(aux.nao)
    for k, s_type in zip(first, is_s):
        if s_type:
            moment[k] = mono[k] = vf[:, k].mean() * far
        else:
            for q in range(3):
                moment[k + q] = 0.5 * (vf[q, k + q] - vf[3 + q, k + q]) * far**2
    w, u = np.linalg.eigh(aux.intor("int2c2e"))
    keep = w > 1e-9 * w.max()
    inv = (u[:, keep] / w[keep]) @ u[:, keep].T

    def fit(dm, electrons):    # (n, nao, nao) -> (n, naux)
        y = np.einsum("ijP,nij->nP", j3c, dm, optimize=True) @ inv
        return y + np.outer((electrons - y @ mono) / (mono @ inv @ mono), inv @ mono)

    cv = c[:, NOCC:]
    mix = 2 * np.einsum("pa,qi->iapq", cv, co).reshape(-1, mol.nao, mol.nao)
    pos = np.array([aux.bas_coord(ib) for ib in range(aux.nbas)])
    zeta = np.sqrt([aux.bas_exp(ib)[0] for ib in range(aux.nbas)])
    key = np.round(np.column_stack([(pos - x[0]) @ frame, zeta]), 9)
    _, one, group = np.unique(key, axis=0, return_index=True, return_inverse=True)
    group = np.asarray(group).ravel()

    def sites(y):              # electrons are negative; the s and p functions of one centre and width are one site
        q, p = np.zeros((len(y), len(one))), np.zeros((len(y), len(one), 3))
        for k, s_type, g in zip(first, is_s, group):
            if s_type:
                q[:, g] -= y[:, k] * moment[k]
            else:
                p[:, g] -= (y[:, k:k + 3] * moment[k:k + 3]) @ frame
        return q, p

    q0, p0 = sites(fit(2 * (co @ co.T)[None], 10.0))
    q_mix, p_mix = sites(fit(mix + mix.transpose(0, 2, 1), 0.0))
    q_occ, p_occ = sites(fit(np.einsum("pi,qi->ipq", co, co), 1.0))
    return dict(x=x, e=e[:NOCC], c=c, hinv=hinv, offsets=((pos - x[0]) @ frame)[one], z=zeta[one], q0=q0[0], p0=p0[0],
                q_mix=q_mix, p_mix=p_mix, q_occ=q_occ, p_occ=p_occ, c1=c1)


def _join(mols):
    """One molecule from many, without the quadratic cost of adding them one by one."""
    mols = list(mols)
    while len(mols) > 1:
        mols = [gto.conc_mol(*mols[i:i + 2]) if i + 1 < len(mols) else mols[i] for i in range(0, len(mols), 2)]
    return mols[0]


class _Orbitals:
    """Library handle that only knows an orbital basis (one dummy fitting function): densities and nuclear terms."""

    def __init__(self, mol, gpu="", gib=None):
        aux = gto.M(atom="He 0 0 0", basis={"He": [[0, [1.0, 1.0]]]}, verbose=0)
        si, sd, e, c = shells_from_mol(mol)
        ai, ad, ae, ac = shells_from_mol(aux)
        self.mol, self.h = mol, ctypes.c_void_p()
        orb = None if mol.cart else _ptr(_angular_blocks(int(si[:, 0].max())))
        check(lib().ldft_gto_create_blocks(
            len(si), _ptr(si, "i"), _ptr(sd), _ptr(e), _ptr(c), orb, mol.nao,
            len(ai), _ptr(ai, "i"), _ptr(ad), _ptr(ae), _ptr(ac), _ptr(_angular_blocks(0)), 1,
            ctypes.c_char_p(str(gpu).encode()), ctypes.c_double(self.need(mol.nao_cart()) if gib is None else gib),
            ctypes.c_double(0.0), 0, ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(1e-9),
            ctypes.byref(self.h)))

    @staticmethod
    def need(ncart):           # GiB: four Cartesian and four spherical densities plus work
        return 1.0 + 144.0 * ncart**2 / 2**30

    def set_grid(self, coords, weights):
        p = np.ascontiguousarray(np.column_stack([coords, weights]), dtype=float)
        centres = np.ascontiguousarray(self.mol.atom_coords()[_atom_of(self.mol)])
        check(lib().ldft_gto_set_grid(self.h, len(p), _ptr(p), _ptr(centres), ctypes.c_int(0)))
        self.npoints = len(p)

    def density(self, orbitals):
        r = np.empty((self.npoints, 4))
        check(lib().ldft_gto_density_values(self.h, _ptr(orbitals), orbitals.shape[1], _ptr(r)))
        return r

    def pbe(self, rho):
        """(4, ...) potential factors of (4, ...) densities and gradients."""
        r = np.ascontiguousarray(rho.reshape(4, -1).T)
        v = np.empty_like(r)
        check(lib().ldft_gto_pbe_points(self.h, ctypes.c_longlong(len(r)), _ptr(r), _ptr(v)))
        return v.T.reshape(rho.shape)

    def close(self):
        if self.h:
            lib().ldft_gto_free(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:      # interpreter shutting down
            pass


def _orthonormal(o, s):
    """Symmetric orthonormalization of (n, nao, k) orbitals. The k x k eigenproblems are faster on the host."""
    w, u = np.linalg.eigh((o.transpose(1, 2) @ s @ o if s is not None else o.transpose(1, 2) @ o).cpu().numpy())
    return o @ torch.as_tensor((u / np.sqrt(w)[:, None]) @ u.transpose(0, 2, 1), device=o.device)


def _multipole_field(r, zr, sites, owner=None):
    """(potential, gradient) at Gaussian sites r (zeta zr; 0: points) of Gaussian charges and dipoles
    sites = (coords, q, p, zeta). owner = (molecule of each r, of each site): pairs of one molecule are left out."""
    x, q, p, z = sites
    big = 1e8
    zi, zj = torch.where(zr > 0, zr, big), torch.where(z > 0, z, big)
    phi, grad = [], []
    for i in range(0, len(r), 1024):
        j = slice(i, i + 1024)
        d = r[j, None] - x[None]
        rr = torch.sqrt((d**2).sum(-1)) + 1e-12
        a = zi[j, None]
        zeta = a * zj / torch.sqrt(a**2 + zj**2)
        u = zeta * rr
        erf, g = torch.erf(u), 2 / np.sqrt(np.pi) * torch.exp(-torch.clamp(u * u, max=700.0))
        f0, f1, f2 = erf / rr, (erf - u * g) / rr**3, (3 * (erf - u * g) - 2 * u**3 * g) / rr**5
        if owner is not None:
            other = (owner[0][j, None] != owner[1][None]).to(r.dtype)
            f0, f1, f2 = f0 * other, f1 * other, f2 * other
        pd = (d * p[None]).sum(-1)
        phi.append((f0 * q + f1 * pd).sum(1))
        grad.append(((-f1 * q - f2 * pd)[..., None] * d).sum(1) + f1 @ p)
    return torch.cat(phi), torch.cat(grad)


class ResponsiveWaters:
    """The responding waters of one frame. coords: (n, 3, 3) O, H, H in Bohr of all embedded waters; rows: their (n, 3)
    rows in the embedding's sites. ``Embedding.attach_responsive`` connects it to the SCF."""

    def __init__(self, coords, rows, xc="pbe0", basis="pcSseg-1", r_cut=6.0):
        if xc.lower() not in FUNCTIONALS:
            raise ValueError(f"responsive waters support {', '.join(FUNCTIONALS)}, not {xc}")
        self.coords = np.array([_ordered(x) for x in np.asarray(coords, dtype=float).reshape(-1, 3, 3)])
        self.rows = np.asarray(rows, dtype=int).reshape(-1, 3)
        self.xc, self.basis, self.r_cut = xc, basis, float(r_cut)
        self.near, self.n = np.empty(0, dtype=int), 0
        self._held = self._on_grid = self._pairs = None
        self._clear()

    # ---- set-up ----------------------------------------------------------------------------------------------------

    def _clear(self):
        """Release everything on the GPU."""
        for h in (self._held, self._on_grid, self._pairs):
            if h is not None:
                h.close()
        self._held = self._on_grid = self._pairs = None
        self._three = self._xc = self._xc_grid = None
        self._ref = self._shown = self._far = self._weighted = self._occupied = None
        self._still = self._closed = False

    @property
    def emb(self):
        return self._emb()

    @property
    def mf(self):
        return self._mf()

    def close(self):
        self._clear()
        for k in [k for k, v in vars(self).items() if isinstance(v, torch.Tensor)]:
            delattr(self, k)

    def select(self, mol):
        """Indices of the waters that respond: an atom within r_cut (Bohr) of an atom of mol."""
        d = np.linalg.norm(self.coords.reshape(-1, 1, 3) - mol.atom_coords()[None], axis=-1).min(axis=1)
        self.near = np.where(d.reshape(-1, 3).min(axis=1) < self.r_cut)[0]
        return self.near

    def reserve(self, mol, gpu=""):
        """Hold the device memory the waters will need while the solver plans its own share; bind() releases it."""
        n = len(self.select(mol))
        if n == 0:
            return
        nc, nw = mol.nao_cart(), template(_shape(self.coords[self.near[0]]), self.xc, self.basis).mol.nao_cart()
        fit = 16.0 * n * nw * (nw + 1) / 2 * 4.5 * mol.nao / 2**30
        gib = 2.0 + 1.4 * (_Orbitals.need(n * nw) + _Orbitals.need(nc + n * nw) + fit)
        self._held = _Orbitals(gto.M(atom="He 0 0 0", basis={"He": [[0, [1.0, 1.0]]]}, verbose=0), gpu, gib)

    def bind(self, embedding, mf):
        self._clear()
        self._emb, self._mf, self.mol = weakref.ref(embedding), weakref.ref(mf), mf.mol
        mol, near = mf.mol, self.select(mf.mol)
        self.n = n = len(near)
        if n == 0:
            return self
        self.gpu = mf.fit.gpus[0] if mf.fit.gpus else ""
        self.device = torch.device(f"cuda:{self.gpu}" if self.gpu != "" else "cuda") if torch.cuda.is_available() \
            else torch.device("cpu")
        x0 = self.coords[near]
        shapes = [_shape(x) for x in x0]
        prepare(shapes, self.xc, self.basis)
        self.templates = ts = [template(k, self.xc, self.basis) for k in shapes]
        frames = np.array([_frame(x) for x in x0])
        self.rot = np.array([f @ t.frame.T for f, t in zip(frames, ts)])
        self.x = np.array([x[0] + (t.x - t.x[0]) @ r.T for x, r, t in zip(x0, self.rot, ts)])
        self.waters = []
        for x in self.x:
            w = ts[0].mol.copy()
            w.set_geom_(x, unit="Bohr")
            self.waters.append(w)
        self.big = big = _join(self.waters)
        self.ao_rot = np.array([ao_rotation(ts[0].mol, r) for r in self.rot])
        self.nw = nw = ts[0].mol.nao

        def stack(name):
            return self._put(np.array([getattr(t, name) for t in ts]))

        self.c = self._put(self.ao_rot) @ stack("c")
        self.e0, self.hinv, self.z = stack("e"), stack("hinv"), stack("z")
        self.q0, self.p0, self.q_mix, self.p_mix = stack("q0"), stack("p0"), stack("q_mix"), stack("p_mix")
        self.q_occ, self.p_occ, self.frames = stack("q_occ"), stack("p_occ"), self._put(frames)
        self.nvir, self.ns = nw - NOCC, self.z.shape[1]
        sites = self.x[:, :1] + np.einsum("nax,nyx->nay", np.array([t.offsets for t in ts]), frames)
        # The charge sites and, last, the nuclei
        self.site_x = np.concatenate([sites.reshape(-1, 3), self.x.reshape(-1, 3)])
        self.site_z = np.concatenate([self.z.cpu().numpy().ravel(), np.zeros(3 * n)])
        self.nuc_phi, self.nuc_field, _ = _nuclear_fields_at_sites(
            mol.atom_coords(), np.asarray(mol.atom_charges(), float), self.site_x, self.site_z)
        self.gsite_x, self.gsite_z = self._put(self.site_x), self._put(self.site_z)
        ids = torch.arange(n, device=self.device)
        electron = ids.repeat_interleave(self.ns)
        self.owner = (electron, torch.cat([electron, ids.repeat_interleave(3)]))

        s = gto.intor_cross("int1e_ovlp", mol, big)
        self.sa = self._put(s.reshape(-1, n, nw).transpose(1, 0, 2))
        s = big.intor("int1e_ovlp").reshape(n, nw, n, nw).transpose(0, 2, 1, 3)
        d = np.linalg.norm(self.x[:, None, 0] - self.x[None, :, 0], axis=-1)
        a, b = np.where((d < PAIR_CUT) & (d > 0))
        self.pair_s, self.own_s = self._put(s[a, b]), self._put(s[np.arange(n), np.arange(n)])
        self.pair_a, self.pair_b = (torch.as_tensor(k, device=self.device) for k in (a, b))
        self.u = torch.zeros((n, NOCC, self.nvir), dtype=torch.float64, device=self.device)
        self.de = torch.zeros((n, NOCC), dtype=torch.float64, device=self.device)
        self.change = 1.0
        self._place()
        self._update()
        return self

    def _put(self, a):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=self.device)

    # ---- the waters' effect on the solute --------------------------------------------------------------------------

    def _place(self):
        """Occupied orbitals, their energies and the charge sites for the present rotation u."""
        c = self.c
        self.orb = _orthonormal(c[:, :, :NOCC] + c[:, :, NOCC:] @ self.u.transpose(1, 2), self.own_s)
        self.ep = self.e0 + self.de
        k = self.u.reshape(self.n, 1, -1)
        self.q = self.q0 + (k @ self.q_mix)[:, 0]
        p = self.p0 + (k @ self.p_mix.reshape(self.n, k.shape[2], -1)).reshape(self.p0.shape)
        self.p = p @ self.frames.transpose(1, 2)

    def _sites(self):
        q = np.concatenate([self.q.cpu().numpy().ravel(), np.tile([8.0, 1.0, 1.0], self.n)])
        p = np.concatenate([self.p.cpu().numpy().reshape(-1, 3), np.zeros((3 * self.n, 3))])
        return self.site_x, q, p, self.site_z

    def _update(self):
        """Potential in the solute's basis and energy with its nuclei for the present orbitals."""
        k = (self.sa @ self.orb).permute(1, 0, 2).reshape(self.mol.nao, -1)
        self.overlap, self.weights = k, -2.0 * self.ep.reshape(-1)
        self.v = ((k * self.weights) @ k.T).cpu().numpy() + self._potential()
        _, q, p, _ = self._sites()
        self.e_nuc = float(q @ self.nuc_phi - np.sum(p * self.nuc_field))
        self._show()

    def _densities(self):
        """Lower triangles of the waters' densities, off-diagonal elements doubled."""
        i, j, fac = self._three[1:4]
        return ((2.0 * self.orb @ self.orb.transpose(1, 2))[:, i, j] * fac).reshape(-1)

    def _three_center(self):
        """(ww'|P) of every water with the solute's fitting functions, and their Coulomb integrals with the sites."""
        if self._three is not None:
            return
        fit = self.mf.fit
        n, nw, aux = self.n, self.nw, fit.auxmol
        low = torch.linalg.cholesky(self._put(fit.metric))
        fit.__dict__.setdefault("_aux_cholesky", low.cpu().numpy())   # its cached property, faster from the GPU
        i, j = np.tril_indices(nw)
        t = np.empty((n, len(i), aux.nao))
        nuclei, vn = gto.fakemol_for_charges(self.mol.atom_coords()), np.empty((n, nw, nw))
        for m, w in enumerate(self.waters):
            t[m] = incore.aux_e2(w, aux, "int3c2e", aosym="s2ij").reshape(len(i), -1)
            vn[m] = -incore.aux_e2(w, nuclei, "int3c2e") @ self.mol.atom_charges()
        ne = n * self.ns
        a = np.maximum(self.site_z[:ne], 1e-6)**2
        sm = gto.M(atom=[[f"ghost-He{k}", x] for k, x in enumerate(self.site_x[:ne])], unit="Bohr", verbose=0,
                   basis={f"ghost-He{k}": [[0, [z, 1.0]], [1, [z, 1.0]]] for k, z in enumerate(a)})
        g = gto.intor_cross("int2c2e", aux, sm).reshape(aux.nao, -1, 4)
        g[:, :, 0] /= gto.gto_norm(0, a) / np.sqrt(4 * np.pi) * (np.pi / a)**1.5   # unit charge
        g[:, :, 1:] /= (gto.gto_norm(1, a) * np.sqrt(3 / (4 * np.pi)) / (2 * a) * (np.pi / a)**1.5)[None, :, None]
        self._three = (self._put(t), torch.as_tensor(i, device=self.device), torch.as_tensor(j, device=self.device),
                       self._put(np.where(i == j, 1.0, 2.0)), self._put(vn), self._put(g.reshape(aux.nao, -1)), low)

    def _solve_metric(self, g):
        return torch.cholesky_solve(g[:, None], self._three[6])[:, 0].cpu().numpy()

    def _fit(self):
        """Fitting coefficients of the waters' electron density."""
        t, d = self._three[0], self._densities()
        return self._solve_metric(d @ t.reshape(len(d), -1))

    def _fit_rest(self):
        """The same for the real density minus the charge sites (which count electrons negative)."""
        self._three_center()
        t, d = self._three[0], self._densities()
        qp = torch.cat([self.q.reshape(-1, 1), self.p.reshape(-1, 3)], dim=1).reshape(-1)
        return self._solve_metric(d @ t.reshape(len(d), -1) + self._three[5] @ qp)

    def _potential(self):
        """Electrostatic potential of the waters: exact sites plus the fitted rest at a reference state, only fitted for
        the change since then. The reference is renewed once the waters have settled."""
        if self._ref is not None:
            u, v, c = self._ref
            if self.change > SETTLED or float((self.u - u).abs().max()) < RENEW:
                return v + self.mf.fit.aux_j_from_coeffs(self._fit() - c)
        v = self.emb._engine.ext_vmat(*self._sites()) + self.mf.fit.aux_j_from_coeffs(self._fit_rest())
        self._ref = (self.u.clone(), v, self._fit())
        return v

    def _show(self, force=False):
        """Hand the waters' density to the solver's XC grid."""
        g = self.mf._on_grid or self.mf.grids
        new = self._shown is None or self._shown[0] is not g
        if not new and not force and float((self.u - self._shown[1]).abs().max()) < DENSITY_TOL:
            return
        if self._on_grid is None:
            self._on_grid, new = _Orbitals(self.big, self.gpu), True
        if new:
            self._on_grid.set_grid(g.coords, g.weights)
        c = np.zeros((self.big.nao, NOCC * self.n), order="F")
        self._fill(c, 0, 0)
        check(lib().ldft_gto_set_frozen_orbitals(self.mf.fit._h, self._on_grid.h, _ptr(c), c.shape[1]))
        self._shown = (g, self.u.clone())

    def _fill(self, c, row, col):
        for m, o in enumerate(self.orb.cpu().numpy()):
            c[row + m * self.nw:row + (m + 1) * self.nw, col + NOCC * m:col + NOCC * (m + 1)] = o

    # ---- the solute's effect on the waters -------------------------------------------------------------------------

    def set_energy_weighted(self, w):
        """The SCF's energy-weighted density C (C^T F C) C^T, which carries the repulsion of the solute's orbitals."""
        self._weighted = w

    def set_occupied(self, c):
        """The SCF's occupied orbitals (nao, nocc) of the density that energy_vmat gets next."""
        self._occupied = c

    def _outside(self):
        """Potential of the solvent that does not respond, renewed with every MACE-POLAR evaluation."""
        if self._far is None:
            ne = self.n * self.ns
            x, q, p, z = self.emb.external_sites()
            sites = [self._put(a) for a in (x, q, np.zeros_like(x) if p is None else p, z)]
            self._far = _multipole_field(self.gsite_x[:ne], self.gsite_z[:ne], sites) if len(x) else (0.0, 0.0)
        return self._far

    def _respond(self, dm):
        n, ns, c = self.n, self.ns, self.c
        ne = n * ns
        site_q = torch.cat([self.q.reshape(-1), self._put(np.tile([8.0, 1.0, 1.0], n))])
        site_p = torch.cat([self.p.reshape(-1, 3), torch.zeros((3 * n, 3), dtype=torch.float64, device=self.device)])
        phi, grad = _multipole_field(self.gsite_x[:ne], self.gsite_z[:ne], (self.gsite_x, site_q, site_p, self.gsite_z),
                                     self.owner)
        far_phi, far_grad = self._outside()
        phi, grad = (phi + far_phi).reshape(n, ns), (grad + far_grad).reshape(n, ns, 3) @ self.frames
        dip = grad.reshape(n, -1, 1)
        v = (self.q_mix @ phi[..., None] + self.p_mix.reshape(n, -1, 3 * ns) @ dip).reshape(n, NOCC, self.nvir) / 4
        de = (self.q_occ @ phi[..., None] + self.p_occ.reshape(n, NOCC, -1) @ dip)[..., 0]

        # Repulsion by the solute's and the other waters' orbitals, electrostatics of the solute's fitted density
        m = self.sa.transpose(1, 2) @ (-2.0 * (self._put(self._weighted) @ self.sa))
        y = self.orb[self.pair_b].transpose(1, 2) @ self.pair_s.transpose(1, 2)
        m.index_add_(0, self.pair_a, y.transpose(1, 2) @ (y * (-2.0 * self.ep[self.pair_b])[:, :, None]))
        t, i, j, _, vn, _, _ = self._three
        jw = t @ self._put(self.mf.fit.fit_coeffs(dm))
        off = i != j
        m += vn
        m[:, i, j] += jw
        m[:, j[off], i[off]] += jw[:, off]
        mo = m @ c[:, :, :NOCC]
        xc_v, xc_e = self._exchange_correlation(dm)
        v = v + (c[:, :, NOCC:].transpose(1, 2) @ mo).transpose(1, 2) + xc_v
        de = de + (c[:, :, :NOCC] * mo).sum(1) + xc_e
        u = -(self.hinv @ v.reshape(n, -1, 1)).reshape(n, NOCC, self.nvir)
        self.change = max(float((u - self.u).abs().max()), float((de - self.de).abs().max()))
        self.u, self.de = u, de

    def _build_xc_grid(self):
        """Points for PBE[all] - PBE[own] on every water: its template's grid near it, the solute's near the solute,
        divided by Becke cells. The water's own orbitals are stored on them."""
        mol, x_at = self.mol, self.mol.atom_coords()
        g = _grid(mol)
        light = np.asarray(mol.atom_charges()) == 1

        def one(m):
            x, t, f = self.x[m], self.templates[m], self.frames_host[m]
            at = np.where(np.linalg.norm(x_at[:, None] - x[None], axis=-1).min(axis=1) < 9.0)[0]
            centres = np.vstack([x, x_at[at]])
            size = np.concatenate([[1.0, 0.55, 0.55], np.where(light[at], 0.55, 1.0)])
            tx, tw, tphi = t.points()
            own = x[0] + tx @ f.T
            k = np.where(np.linalg.norm(g.coords[:, None] - x[None], axis=-1).min(axis=1) < 4.0)[0]
            share_own = _becke(own, centres, size, self.device)[:, :3].sum(axis=1)
            share = _becke(g.coords[k], centres, size, self.device)[:, :3].sum(axis=1)
            ao = numint.eval_ao(self.waters[m], g.coords[k], deriv=1) @ self.c_host[m]
            ao[1:] = np.einsum("xgm,xy->ygm", ao[1:], f)
            w = np.concatenate([tw * share_own, g.weights[k] * (1.0 - share)])
            phi, p = np.concatenate([tphi, ao], axis=1), np.vstack([own, g.coords[k]])
            keep = np.where(np.abs(w) * (phi[0][:, :NOCC]**2).sum(axis=1) > 3e-7)[0]
            return p[keep], w[keep], phi[:, keep]

        self.c_host, self.frames_host = self.c.cpu().numpy(), self.frames.cpu().numpy()
        for t in self.templates:
            t.points()
        with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
            parts = list(pool.map(one, range(self.n)))
        size = max(len(w) for _, w, _ in parts)
        used = np.zeros((self.n, size), dtype=bool)
        weights, phi = np.zeros((self.n, size)), np.zeros((self.n, 4, size, self.nw))
        for m, (_, w, f) in enumerate(parts):
            used[m, :len(w)], weights[m, :len(w)], phi[m, :, :len(w)] = True, w, f
        self._pairs = _Orbitals(_join([mol, self.big]), self.gpu)
        self._pairs.set_grid(np.vstack([p for p, _, _ in parts]), np.concatenate([w for _, w, _ in parts]))
        self._xc_grid = (used, self._put(weights), self._put(phi))

    def _exchange_correlation(self, dm):
        """(occupied-virtual block, diagonal) of the XC potential of the solute and the other waters in each water."""
        if self._xc is not None:
            v, d, u, dm_old, fresh = self._xc
            step = max(float((self.u - u).abs().max()), float(np.abs(dm - dm_old).max()))
            if step < DENSITY_TOL:
                return v, d
            if fresh and step > 1e-3:   # far from the solution: every other cycle
                self._xc = (v, d, u, dm_old, False)
                return v, d
        if self._xc_grid is None:
            self._build_xc_grid()
        n, na, nocc = self.n, self.mol.nao, self.mol.nelectron // 2
        used, w, phi = self._xc_grid
        c = np.zeros((self._pairs.mol.nao, nocc + NOCC * n), order="F")
        c[:na, :nocc] = self._occupied
        self._fill(c, na, nocc)
        rho = np.zeros(used.shape + (4,))
        rho[used] = self._pairs.density(c)
        rho[..., 1:] = np.einsum("ngx,nxy->ngy", rho[..., 1:], self.frames_host)
        one = torch.eye(NOCC, dtype=torch.float64, device=self.device).expand(n, NOCC, NOCC)
        y = _orthonormal(torch.cat([one, self.u.transpose(1, 2)], dim=1), None)
        f = phi @ y[:, None]
        own = 2.0 * (f[:, :1] * f).sum(-1)
        own[:, 1:] *= 2.0
        v = self._pairs.pbe(rho.transpose(2, 0, 1)) - self._pairs.pbe(own.permute(1, 0, 2).cpu().numpy())
        v = (self._put(v) * w).permute(1, 0, 2)[..., None]
        occ = phi[..., :NOCC]
        block = (occ * v).sum(1).transpose(1, 2) @ phi[:, 0]
        block += occ[:, 0].transpose(1, 2) @ (phi[:, 1:] * v[:, 1:]).sum(1)
        self._xc = (block[:, :, NOCC:], torch.diagonal(block[:, :, :NOCC], dim1=1, dim2=2), self.u.clone(),
                    np.array(dm), True)
        return self._xc[:2]

    # ---- called by the embedding -----------------------------------------------------------------------------------

    def energy_vmat(self, dm, renewed):
        """(E, V) of the responding waters. renewed: MACE-POLAR has just been evaluated for this density."""
        if self.n == 0:
            return 0.0, 0.0
        if self._weighted is not None and not self._closed:
            if renewed:
                self._still, self._far = False, None
            if not self._still:
                self._three_center()
                self._respond(dm)
                self._still = self.change < FOLLOW_TOL
                self._place()
                self._update()
        return self.e_nuc + float(np.einsum("ij,ij->", dm, self.v)), self.v

    def far_field_cfit(self):
        """Fitted part of the potential in the convention of ``Embedding.far_field_cfit``. The waters stay as they are
        from here on."""
        self._closed = True
        return -self._fit_rest()

    def giao_h1(self):
        """Field derivative of the potential without the fitted part."""
        self._closed = True
        if self._weighted is None:
            raise RuntimeError("the waters never responded: responsive waters need the resident SCF with lagged_hooks "
                               "(enough GPU memory for stored density fitting, one GPU, closed shell)")
        self._show(force=True)    # the shielding's XC term reads the density set here
        for h in (self._on_grid, self._pairs):
            if h is not None:
                h.close()
        self._on_grid = self._pairs = self._three = self._xc = self._xc_grid = self._ref = None
        r = np.array([w.intor("int1e_r") for w in self.waters])
        orb = self.orb.cpu().numpy()
        centre = np.einsum("nak,nxab,nbk->nx", orb, r, orb, optimize=True) / NOCC
        rk = gto.intor_cross("int1e_r", self.mol, self.big, comp=3).reshape(3, -1, self.n, self.nw)
        rk = (self._put(rk.transpose(0, 2, 1, 3)) @ self.orb[None]).permute(0, 2, 1, 3)
        d = self._put(_ao_centers_from_mol(self.mol)[:, None] - centre[None])[..., None]
        s1 = 0.5 * torch.stack([d[:, :, (x + 1) % 3] * rk[(x + 2) % 3] - d[:, :, (x + 2) % 3] * rk[(x + 1) % 3]
                                for x in range(3)]).reshape(3, self.mol.nao, -1)
        h = s1 @ (self.overlap * self.weights).T
        return self.emb._engine.ext_giao_h1(*self._sites()) + (h - h.transpose(1, 2)).cpu().numpy()

    def joint_shielding(self, d1):
        """Shielding (natm, 3, 3), ppm, that the waters' orbitals add at the solute's nuclei. d1: the solute's
        first-order density (3, nao, nao)."""
        from .molecular_nmr import ALPHA

        if self.n == 0:
            return np.zeros((self.mol.natm, 3, 3))
        mol, n, nw, na = self.mol, self.n, self.nw, self.mol.nao
        nocc, both = mol.nelectron // 2, _join([mol, self.big])
        s, s1 = self._put(both.intor("int1e_ovlp")), self._put(-both.intor("int1e_igovlp", 3))
        co, d1 = self._put(np.asarray(self.mf.mo_coeff)[:, :nocc]), self._put(np.asarray(d1))
        c1_a = 0.5 * d1 @ (s[:na, :na] @ co) + 0.5 * co @ (co.T @ (s1[:, :na, :na] @ co))

        # The template's first-order orbitals: an axial vector turned with the molecule, the orbitals turned and mixed
        # like the occupied space, and the London phase of the shift from the template's place
        rot, t0 = self._put(self.rot), self.templates[0].mol
        c1_w = torch.einsum("nyx,nxab->nyab", rot, self._put(np.array([t.c1 for t in self.templates])))
        mix = self.c[:, :, :NOCC].transpose(1, 2) @ self.own_s @ self.orb
        at = _atom_of(t0)
        shift = self.x[:, 0] - np.einsum("nyx,nx->ny", self.rot, np.array([t.x[0] for t in self.templates]))
        phase = self._put(0.5 * np.cross((self.x - shift[:, None])[:, at], shift[:, None]))
        c1_w = self._put(self.ao_rot)[:, None] @ c1_w @ mix[:, None]
        c1_w += phase.permute(0, 2, 1)[..., None] * self.orb[:, None]

        c = torch.zeros((na + n * nw, nocc + NOCC * n), dtype=torch.float64, device=self.device)
        c1 = torch.zeros((3,) + tuple(c.shape), dtype=torch.float64, device=self.device)
        c[:na, :nocc], c1[:, :na, :nocc] = co, c1_a
        for m in range(n):
            a, k = slice(na + m * nw, na + (m + 1) * nw), slice(nocc + NOCC * m, nocc + NOCC * (m + 1))
            c[a, k], c1[:, a, k] = self.orb[m], c1_w[m]
        sc = s @ c
        cm = c @ torch.linalg.inv(c.T @ sc)
        p = 2.0 * cm @ c.T
        p[:na, :na] -= 2.0 * co @ co.T
        dm0, dm1 = p.cpu().numpy(), np.empty((3,) + tuple(p.shape))
        for x in range(3):
            a, b = sc.T @ c1[x], c1[x] @ cm.T
            m1 = c.T @ (s1[x] @ c) + a - a.T
            p1 = 2.0 * (b - b.T - cm @ m1 @ cm.T)
            p1[:na, :na] -= d1[x]
            dm1[x] = p1.cpu().numpy()
        del s, s1, sc, cm, p, p1, c, c1, a, b, m1
        if both.nao > 3000:
            torch.cuda.empty_cache()
        out, xyz = np.empty((mol.natm, 2, 3, 3)), np.ascontiguousarray(mol.atom_coords(), dtype=float)
        h = _Orbitals(both, self.gpu)
        try:
            check(lib().ldft_gto_giao_nuclei(h.h, mol.natm, _ptr(xyz), ctypes.c_double(both._env[PTR_RINV_ZETA]),
                                             _ptr(np.ascontiguousarray(dm0)), _ptr(dm1), _ptr(out)))
        finally:
            h.close()
        return out.sum(axis=1) * ALPHA**2 * 1e6


def _becke(points, atoms, size, device):
    """Becke cell functions (points, atoms) with size-adjusted borders."""
    n = len(atoms)
    p, at = torch.as_tensor(points, device=device), torch.as_tensor(atoms, device=device)
    dist = torch.linalg.norm(at[:, None] - at[None], dim=-1) + torch.eye(n, dtype=at.dtype, device=device)
    chi = torch.as_tensor(size[:, None] / size[None], device=device)
    u = (chi - 1) / (chi + 1)
    a, k, out = torch.clamp(u / (u * u - 1), -0.5, 0.5), torch.arange(n, device=device), []
    for q in p.split(max(1, int(4e7 / n**2))):
        d = torch.linalg.norm(q[:, None] - at[None], dim=-1)
        mu = (d[:, :, None] - d[:, None, :]) / dist
        mu = mu + a * (1 - mu * mu)
        for _ in range(3):
            mu = 1.5 * mu - 0.5 * mu**3
        f = 0.5 * (1 - mu)
        f[:, k, k] = 1.0
        w = f.prod(2)
        out.append(w / w.sum(1)[:, None])
    return torch.cat(out).cpu().numpy() if out else np.zeros((0, n))


if __name__ == "__main__":   # worker of prepare(): xc basis r1,r2,angle ...
    for arg in sys.argv[3:]:
        template(tuple(map(float, arg.split(","))), sys.argv[1], sys.argv[2])
