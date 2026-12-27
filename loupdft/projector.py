"""Projector-based exchange repulsion of frozen solvent molecules on the QM electrons.

Each embedded molecule carries its occupied orbitals |k> (energies e_k) from one gas-phase calculation of a template.
With F_BB |k> ~ e_k S_BB |k>, the Huzinaga-Cantu operator -(F P + P F) of the frozen orbitals reduces to a static
one-electron potential in the QM basis,

    V_mn = -2 s sum_k e_k <m|k><k|n>          (s = scale, 1 by default),

the repulsion of polarizable density embedding (Huzinaga & Cantu, J. Chem. Phys. 55, 5543 (1971); Olsen, Steinmann,
Ruud & Kongsted, J. Phys. Chem. A 119, 5344 (2015)). It needs no fitted parameter: the template's orbitals and
energies come from the QM functional and basis.

NMR: every QM function carries its London phase and each frozen molecule one common phase, centered at its electronic
centroid R_w (the template's, placed with it): |k>_B = exp(-i/2 (B x R_w) . r) |k>. Under a shift of the gauge origin all orbitals of a molecule then
change by the same constant phase, which cancels in |k><k|, so the shieldings stay exactly gauge-origin invariant.
(Phases on the molecule's single basis functions would need field-dependent orbital coefficients to do that.) Beyond
this phase the field response of the frozen orbitals is neglected.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

BOHR = 0.52917721092


def ao_rotation(mol, rot: np.ndarray) -> np.ndarray:
    """T (nao, nao) with chi_i(R^-1 r) = sum_j chi_j(r) T_ji for every shell of mol, taken about its own center:
    a coefficient matrix C of a molecule becomes T C when the molecule is rotated by ``rot`` (r -> rot r)."""
    t = np.zeros((mol.nao, mol.nao))
    blocks, k = {}, 0
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        if l not in blocks:
            pts, inv = _fit_points(l, mol.cart)
            blocks[l] = inv @ _solid_harmonics(l, pts @ rot, mol.cart)
        n = len(blocks[l])
        for _ in range(mol.bas_nctr(ib)):
            t[k:k + n, k:k + n] = blocks[l]
            k += n
    return t


@lru_cache(maxsize=32)
def _shell_mol(l, cart):
    from pyscf import gto

    return gto.M(atom="He 0 0 0", basis={"He": [[int(l), [0.3, 1.0]]]}, cart=cart, verbose=0)


def _solid_harmonics(l, pts, cart):
    return _shell_mol(l, cart).eval_gto("GTOval", pts)


@lru_cache(maxsize=32)
def _fit_points(l, cart):
    pts = np.random.default_rng(1).normal(size=(64, 3))
    return pts, np.linalg.pinv(_solid_harmonics(l, pts, cart))


def _frame(x: np.ndarray) -> np.ndarray:
    """Right-handed local frame (columns) of a molecule: first atom -> centroid of the others, then the direction of
    the last atom (water: bisector, then in-plane)."""
    e1 = x[1:].mean(axis=0) - x[0]
    e1 = e1 / np.linalg.norm(e1)
    e2 = x[-1] - x[0]
    e2 = e2 - (e2 @ e1) * e1
    e2 = e2 / np.linalg.norm(e2)
    return np.column_stack([e1, e2, np.cross(e1, e2)])


@lru_cache(maxsize=8)
def _water_template(xc: str, basis: str):
    r, th = 0.9572, np.radians(104.52) / 2
    x = np.array([[0.0, 0.0, 0.0], [r * np.sin(th), 0.0, r * np.cos(th)], [-r * np.sin(th), 0.0, r * np.cos(th)]])
    return _solve_template(("O", "H", "H"), x, xc, basis)


def _solve_template(symbols, x_ang, xc: str, basis: str, charge: int = 0):
    """(mol, occupied coefficients, energies) of one gas-phase molecule."""
    from pyscf import scf
    from .qmml import _build_pyscf_mol

    mol = _build_pyscf_mol(list(symbols), x_ang, basis, charge=charge)
    mf = scf.RHF(mol) if xc.lower() == "hf" else mol.RKS(xc=xc)
    mf.conv_tol = 1e-11
    if mol.natm > 6:
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"solvent template {''.join(symbols)} {xc}/{basis} did not converge")
    nocc = mol.nelectron // 2
    return mol, mf.mo_coeff[:, :nocc].copy(), mf.mo_energy[:nocc].copy()


def _kabsch(x: np.ndarray, x0: np.ndarray):
    """(rotation with x ~ rot x0 up to a shift, rmsd)."""
    a, b = x - x.mean(axis=0), x0 - x0.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rot = u @ d @ vt
    return rot, float(np.sqrt(np.mean(np.sum((a - b @ rot.T)**2, axis=1))))


_TEMPLATES: dict = {}


def _conformer(symbols, x, xc, basis, charge, tol):
    """Template of a molecule at x (Bohr): the closest stored conformer within tol (RMSD, Bohr), else a new one."""
    pool = _TEMPLATES.setdefault((symbols, xc, basis, charge), [])
    fits = [_kabsch(x, t[0].atom_coords())[1] for t in pool]
    if fits and min(fits) < tol:
        return int(np.argmin(fits)), pool
    pool.append(_solve_template(symbols, x * BOHR, xc, basis, charge))
    return len(pool) - 1, pool


class FrozenOrbitalProjector:
    """V = -2 scale sum_k e_k |k><k| over the occupied orbitals of frozen water molecules.

    Parameters
    ----------
    coords : (natm M, 3) Bohr, the molecules' atoms in the template's order (water: O, H, H of each molecule).
    xc, basis : level of the template calculation (use the QM region's).
    r_cut : Bohr; molecules with no atom within r_cut of a QM atom are skipped (V changes by < 1e-6 Ha).
    scale : factor on V (1 = the operator above).

    template : (mol, C_occ, e_occ) of another molecule than water, oriented by a least-squares fit.

    The template orbitals are rotated into each molecule's local frame, placed on its actual nuclei (the MD's
    molecules are flexible) and symmetrically orthonormalized there.
    """

    def __init__(self, coords, xc: str = "pbe0", basis: str = "pcSseg-1", r_cut: float = 10.0, scale: float = 1.0,
                 template=None):
        self.template = template
        self.natm = 3 if template is None else template[0].natm
        self.coords = np.array(coords, dtype=np.float64).reshape(-1, self.natm, 3)
        self.xc, self.basis = xc, basis
        self.r_cut, self.scale = float(r_cut), float(scale)
        self.near = np.empty(0, dtype=int)
        self.skip = ()   # molecules left out
        self.mol = self.v = self._engine = None

    def _template(self):
        return _water_template(self.xc, self.basis) if self.template is None else self.template

    def _place(self, coords):
        """(C (M, nao_w, n_occ), weights (M n_occ,), phase centers (M n_occ, 3)) of the molecules at coords
        (M, natm, 3) Bohr."""
        tmol, tc, te = self._template()
        x0 = tmol.atom_coords()
        f0 = _frame(x0) if self.template is None else None
        cen0 = np.einsum("nk,xnm,mk->x", tc, tmol.intor("int1e_r", comp=3), tc) / tc.shape[1]
        one = tmol.copy()
        orbs, cens = [], []
        for x in coords:
            rot = _kabsch(x, x0)[0] if f0 is None else _frame(x) @ f0.T
            c = ao_rotation(tmol, rot) @ tc
            one.set_geom_(x, unit="Bohr")
            w, u = np.linalg.eigh(c.T @ one.intor("int1e_ovlp") @ c)
            orbs.append(c @ (u / np.sqrt(w)) @ u.T)
            o, o0 = (x[0], x0[0]) if f0 is not None else (x.mean(axis=0), x0.mean(axis=0))
            cens.append(o + rot @ (cen0 - o0))
        return (np.array(orbs), np.tile(-2.0 * self.scale * te, len(coords)),
                np.repeat(np.array(cens), tc.shape[1], axis=0))

    def _setup(self, coords):
        """Place the molecules and evaluate <m|k>, on the engine's device or (no engine) with PySCF."""
        c, w, cen = self._place(coords)
        tmol = self._template()[0]
        if self._engine is not None:
            self._engine._proj_owner = self
            from .solvation import _c2s_from_mol
            c_cart = np.einsum("pn,mnk->mkp", _c2s_from_mol(tmol), c, optimize=True)
            self._engine.proj_setup(tmol, coords, c_cart, w, cen)
            return
        from pyscf import gto
        from scipy.linalg import block_diag
        sym = [tmol.atom_symbol(i) for i in range(tmol.natm)]
        self._wmol = gto.M(atom=list(zip(sym * len(coords), coords.reshape(-1, 3).tolist())), basis=tmol._basis,
                           ecp=tmol._ecp, unit="Bohr", cart=tmol.cart, charge=tmol.charge * len(coords), spin=None,
                           verbose=0)
        self._cw, self._w, self._cen = block_diag(*c), w, cen
        self._sk = gto.intor_cross("int1e_ovlp", self.mol, self._wmol) @ self._cw

    def bind(self, mol, engine=None) -> "FrozenOrbitalProjector":
        """Evaluate V in the basis of mol. engine: a solvation.SolvEngine of mol (GPU); None: PySCF on the host, the
        reference the kernels are tested against."""
        self.mol, self._engine = mol, engine
        r = np.linalg.norm(self.coords.reshape(-1, 1, 3) - mol.atom_coords()[None], axis=-1).min(axis=1)
        self.near = np.setdiff1d(np.where(r.reshape(-1, self.natm).min(axis=1) < self.r_cut)[0], self.skip)
        if len(self.near) == 0:
            self.v = np.zeros((mol.nao, mol.nao))
            return self
        self._setup(self.coords[self.near])
        v = engine.proj_eval(v=True)[0] if engine is not None else (self._sk * self._w) @ self._sk.T
        self.v = 0.5 * (v + v.T)
        return self

    def giao_h1(self) -> np.ndarray:
        """dV/dB (3, nao, nao) in the sign convention of -int1e_igovlp: d<m|k>/dB = 1/2 (R_m - R_w) x <m|r|k>."""
        if len(self.near) == 0:
            return np.zeros((3,) + self.v.shape)
        if self._engine is not None:
            if getattr(self._engine, "_proj_owner", self) is not self:   # several templates share the engine
                self._setup(self.coords[self.near])
            return self._engine.proj_eval(h1=True)[1]
        from pyscf import gto
        from .solvation import _ao_centers_from_mol

        rmk = gto.intor_cross("int1e_r", self.mol, self._wmol, comp=3) @ self._cw
        dr = _ao_centers_from_mol(self.mol)[:, None, :] - self._cen[None, :, :]
        s1 = 0.5 * np.array([dr[:, :, (x + 1) % 3] * rmk[(x + 2) % 3] - dr[:, :, (x + 2) % 3] * rmk[(x + 1) % 3]
                             for x in range(3)])
        half = np.einsum("xmk,nk->xmn", s1, self._sk * self._w, optimize=True)
        return half - half.transpose(0, 2, 1)

    def grad(self, dm: np.ndarray, step: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
        """(g_qm (natm, 3), g_mm (atoms of all molecules, 3)) of E = Tr[D V], Hartree / Bohr.

        g_qm is analytic. g_mm: 4-point central differences of the frozen-density energy, which is a sum over
        molecules, so 36 cross overlaps give every atom of every molecule (their orbitals follow the local frame).
        """
        g_qm = np.zeros((self.mol.natm, 3))
        g_mm = np.zeros((self.coords.size // 3, 3))
        if len(self.near) == 0:
            return g_qm, g_mm
        dm = 0.5 * (dm + dm.T)
        if self._engine is not None:
            if getattr(self._engine, "_proj_owner", self) is not self:
                self._setup(self.coords[self.near])
            per_ao = self._engine.proj_eval(dm, grad_ao=True)[3]
        else:
            from pyscf import gto
            ds = -gto.intor_cross("int1e_ipovlp", self.mol, self._wmol, comp=3) @ self._cw   # d<m|k>/dR_m
            per_ao = 2.0 * np.einsum("xmk,mk->mx", ds, dm @ (self._sk * self._w))
        for ia, (_, _, p0, p1) in enumerate(self.mol.aoslice_by_atom()):
            g_qm[ia] = per_ao[p0:p1].sum(axis=0)

        def energies(coords):
            self._setup(coords)
            if self._engine is not None:
                e = self._engine.proj_eval(dm, e=True)[2]
            else:
                e = np.einsum("mk,mk->k", self._sk, dm @ self._sk) * self._w
            return e.reshape(len(coords), -1).sum(axis=1)

        x0 = self.coords[self.near]
        for a in range(self.natm):
            for d in range(3):
                for m, cf in ((1, 2.0 / 3.0), (2, -1.0 / 12.0)):
                    for sgn in (1.0, -1.0):
                        x1 = x0.copy()
                        x1[:, a, d] += sgn * m * step
                        g_mm[self.natm * self.near + a, d] += sgn * cf * energies(x1) / step
        self._setup(x0)
        return g_qm, g_mm


def water_projector(species: Sequence[str], positions_bohr: np.ndarray, mol_ids: Optional[np.ndarray] = None,
                    **kw):
    """(projector, atom_index): the embedded waters of a droplet, any atom order inside a molecule. atom_index maps
    the projector's atoms (O, H, H per molecule) to rows of positions_bohr."""
    sp = np.asarray(species)
    ids = np.arange(len(sp)) // 3 if mol_ids is None else np.asarray(mol_ids)
    index = []
    for i in dict.fromkeys(ids.tolist()):
        at = np.where(ids == i)[0]
        if sorted(sp[at]) != ["H", "H", "O"]:
            raise ValueError(f"projector supports water only, molecule {i} is {sp[at].tolist()}")
        index += [at[sp[at] == "O"][0], *at[sp[at] == "H"]]
    index = np.array(index, dtype=int)
    return FrozenOrbitalProjector(np.asarray(positions_bohr)[index], **kw), index


class ProjectorSum:
    """Frozen-orbital projectors of several kinds of molecules (a solvent mixture, conformers) as one."""

    def __init__(self, parts):
        self.parts, self.v = list(parts), None

    def bind(self, mol, engine=None) -> "ProjectorSum":
        self.v = sum(p.bind(mol, engine).v for p in self.parts)
        return self

    def giao_h1(self) -> np.ndarray:
        return sum(p.giao_h1() for p in self.parts)

    def grad(self, dm: np.ndarray, step: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
        g = [p.grad(dm, step) for p in self.parts]
        return sum(a for a, _ in g), np.vstack([b for _, b in g])


def solvent_projector(species: Sequence[str], positions_bohr: np.ndarray, mol_ids: np.ndarray,
                      charges: Optional[dict] = None, conformer_tol: float = 0.5, r_cut: float = 10.0,
                      near: Optional[np.ndarray] = None, xc: str = "pbe0", basis: str = "pcSseg-1",
                      scale: float = 1.0):
    """(projector, atom_index) for embedded molecules of any kind. Molecules with the same symbols in the same order
    share templates: the first molecule met of each conformer (RMSD < conformer_tol Bohr) is solved in the gas phase
    at the QM level and fitted onto the others. Water keeps its fixed template.

    charges: {formula: net charge} of ions, e.g. {"H3O": 1}; near: solute atoms (Bohr), molecules farther than r_cut from all of
    them are left out."""
    sp, pos, ids = np.asarray(species), np.asarray(positions_bohr, float), np.asarray(mol_ids)
    from .solvent_box import formula

    groups, water = {}, []
    for i in dict.fromkeys(ids.tolist()):
        at = np.where(ids == i)[0]
        if near is not None and np.linalg.norm(pos[at][:, None] - near[None], axis=-1).min() > r_cut:
            continue
        if sorted(sp[at]) == ["H", "H", "O"]:
            water += [at[sp[at] == "O"][0], *at[sp[at] == "H"]]
            continue
        at = at[np.argsort(sp[at] == "H", kind="stable")]   # protons last: they may have changed molecule
        key = tuple(str(s) for s in sp[at])
        q = int((charges or {}).get(formula(key), 0))
        k, pool = _conformer(key, pos[at], xc, basis, q, conformer_tol)
        groups.setdefault((key, q, k), (pool[k], []))[1].append(at)
    kw = dict(xc=xc, basis=basis, r_cut=r_cut, scale=scale)
    parts, index = [], []
    if water:
        parts, index = [FrozenOrbitalProjector(pos[water], **kw)], [np.array(water)]
    for template, mols in groups.values():
        at = np.concatenate(mols)
        parts.append(FrozenOrbitalProjector(pos[at], template=template, **kw))
        index.append(at)
    if not parts:
        return None, None
    return parts[0] if len(parts) == 1 else ProjectorSum(parts), np.concatenate(index)
