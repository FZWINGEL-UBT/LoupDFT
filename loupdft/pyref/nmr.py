"""NMR shielding of insulators with norm-conserving GIPAW (reference side, small cells).

Follows Pickard and Mauri, PRB 63, 245101 (2001): the bare current as the q -> 0 limit of
(S(q) - S(-q)) / 2q (their Eqs. 45, 52), with the velocity operator v_{k+q,k} = -i grad + k + d/dk of the
nonlocal potential (Eq. 50), the induced field by Biot-Savart in reciprocal space (Eq. 61), its G = 0 term from
the macroscopic susceptibility of a spherical sample (Eqs. 62-65), the on-site paramagnetic (Eqs. 44, 46, 53,
54) and diamagnetic (Eqs. 58, 59) reconstruction terms, and the core's diamagnetic shielding (Lamb's
formula, 1/(3 c^2) <1/r> over the all-electron core orbitals).

Dense matrices throughout: H at k and at each k + q is diagonalised in full, so the Green's function is exact
in the plane-wave basis. Atomic units; sigma in ppm. Wavefunctions u_k are the periodic parts, normalised in
the cell; all projectors carry the atom phase exp(-i G . tau) (the k-independent "u" convention: the e^{iq.R}
weights of the q-shifted operators cancel against it).
"""

from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy import special

from . import basis as rb
from . import hamiltonian as rh

C_AU = 137.035999084  # speed of light, a.u.
BOHR_CM = 0.529177210903e-8
AVOGADRO = 6.02214076e23


# ---------------------------------------------------------------------------------------------------------
# radial helpers

def simpson_weights(n: int) -> np.ndarray:
    """Weights of rb.simpson (times 1/3) for n points (without rab)."""
    w = np.empty(n)
    w[0] = 1.0
    w[1::2] = 4.0
    w[2::2] = 2.0
    if n % 2 == 1:
        w[-1] = 1.0
    else:
        w[-3], w[-2], w[-1] = 4.0 - 0.25, 3.0, 1.25
    return w / 3.0


def radial_transform(rf, l, r, rab, qn):
    """int r * rf(r) j_l(q r) dr over the given points (rf = r f(r)) for each q in qn."""
    w = simpson_weights(len(r)) * rab * r * rf
    return special.spherical_jn(l, np.outer(qn, r)) @ w


def cutoff_index(r, rc):
    """Points with r <= rc, made odd (at least 3)."""
    n = int(np.searchsorted(r, rc, side="right"))
    n = max(n, 3)
    return n if n % 2 == 1 else n + 1


def smooth_cut(r, rc, rs):
    """1 below rs, 0 beyond rc, a cubic step between."""
    x = np.clip((r - rs) / max(rc - rs, 1e-12), 0.0, 1.0)
    return np.where(r <= rs, 1.0, np.where(r >= rc, 0.0, 1.0 - x * x * (3.0 - 2.0 * x)))


class GipawSet:
    """The GIPAW projectors of one species: per channel (orbital) l, r p~(r), the AE / PS partial waves, and
    the one-centre radial integrals of 1/r^3 (para) and 1/r (dia).

    The projectors are dual to the pseudo partial waves of their l: p~_n = sum_m f phi~_m (O^-1)_{mn},
    O_{nm} = <phi~_n | f | phi~_m>, with f = smooth_cut(r, rc, rs) (projector="smooth", rs = rc / 1.5) or the
    step at rc (projector="step").
    """

    def __init__(self, u, projector="smooth", rs_ratio=1.5, radial="rc_us", proj_radius="rc_us"):
        self.u = u
        orbs = u.gipaw_orbitals
        self.l = np.array([o["l"] for o in orbs], dtype=int)
        self.label = [o["label"] for o in orbs]
        r, rab = u.r, u.rab
        self.rp = []  # r p~(r) per orbital, on the first self.n points
        rkey = "rc_us" if radial == "rc_us" else "rc"
        pkey = "rc_us" if proj_radius == "rc_us" else "rc"
        rc = max(o[rkey] for o in orbs)
        self.n = cutoff_index(r, max(rc, max(o[pkey] for o in orbs)))
        self.nrad = cutoff_index(r, rc)
        n = self.n
        for l in sorted(set(self.l)):
            idx = np.nonzero(self.l == l)[0]
            rcl = max(orbs[i][pkey] for i in idx)
            f = (r[:n] <= rcl).astype(float) if projector == "step" else smooth_cut(r[:n], rcl, rcl / rs_ratio)
            ps = np.array([orbs[i]["ps"][:n] for i in idx])
            w = simpson_weights(n) * rab[:n]
            O = (ps * f * w) @ ps.T
            P = np.linalg.solve(O, ps * f)  # rows: p~_n = sum_m (O^-1)_{nm} f phi~_m  (O symmetric)
            for j, i in enumerate(idx):
                while len(self.rp) <= i:
                    self.rp.append(None)
                self.rp[i] = P[j]
        # one-centre radial integrals over the whole mesh, or up to rc (radial = "rc"): the AE and PS
        # partial waves of unbound states differ slightly beyond rc
        rr = np.where(r > 0, r, np.inf)
        wall = simpson_weights(len(r)) * rab
        if radial in ("rc", "rc_us"):
            wall = np.zeros(len(r))
            wall[:self.nrad] = simpson_weights(self.nrad) * rab[:self.nrad]
        no = len(orbs)
        self.r3 = np.zeros((no, no))
        self.r1 = np.zeros((no, no))
        for a in range(no):
            for b in range(no):
                d = orbs[a]["ae"] * orbs[b]["ae"] - orbs[a]["ps"] * orbs[b]["ps"]
                self.r1[a, b] = np.sum(wall * d / rr)
                if self.l[a] == self.l[b] and self.l[a] > 0:
                    self.r3[a, b] = np.sum(wall * d / rr ** 3)
        # index of the projector functions (orbital, m)
        self.index = [(i, m) for i in range(no) for m in range(2 * self.l[i] + 1)]

    @property
    def nproj(self):
        return len(self.index)


def core_sigma(u) -> float:
    """Diamagnetic shielding (ppm) of the all-electron core: 1/(3 c^2) sum 2(2l+1) <1/r>."""
    r = u.r
    rr = np.where(r > 0, r, np.inf)
    w = simpson_weights(len(r)) * u.rab
    s = sum(2 * (2 * c["l"] + 1) * np.sum(w * c["u"] ** 2 / rr) for c in u.gipaw_core)
    return 1e6 * s / (3.0 * C_AU ** 2)


# ---------------------------------------------------------------------------------------------------------
# angular matrices in the real harmonics of rb.real_ylm

def _sphere_quadrature(n=16):
    x, wx = np.polynomial.legendre.leggauss(n)
    phi = 2 * np.pi * np.arange(2 * n) / (2 * n)
    th = np.arccos(x)
    v = np.array([[np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)] for t in th for p in phi])
    w = np.array([wt * 2 * np.pi / (2 * n) for wt in wx for _ in phi])
    return v, w


def angular_l(l):
    """<Y_lm | L_a | Y_lm'> (a = x, y, z): (3, 2l+1, 2l+1), purely imaginary."""
    v, w = _sphere_quadrature()
    y = rb.real_ylm(l, v)
    eps = 1e-5
    out = np.zeros((3, 2 * l + 1, 2 * l + 1), complex)
    for a in range(3):
        e = np.zeros(3)
        e[a] = 1.0
        t = np.cross(e, v)
        dy = (rb.real_ylm(l, v + eps * t) - rb.real_ylm(l, v - eps * t)) / (2 * eps)
        out[a] = -1j * (y * w[:, None]).T @ dy
    return out


def angular_dia(l1, l2):
    """<Y_l1m | delta_ab - rhat_a rhat_b | Y_l2m'>: (3, 3, 2l1+1, 2l2+1)."""
    v, w = _sphere_quadrature()
    y1, y2 = rb.real_ylm(l1, v), rb.real_ylm(l2, v)
    out = np.zeros((3, 3, 2 * l1 + 1, 2 * l2 + 1))
    for a in range(3):
        for b in range(3):
            k = (1.0 if a == b else 0.0) - v[:, a] * v[:, b]
            out[a, b] = (y1 * (w * k)[:, None]).T @ y2
    return out


# ---------------------------------------------------------------------------------------------------------
# projectors in the plane-wave basis

def _levi():
    e = np.zeros((3, 3, 3))
    e[0, 1, 2] = e[1, 2, 0] = e[2, 0, 1] = 1.0
    e[0, 2, 1] = e[2, 1, 0] = e[1, 0, 2] = -1.0
    return e


LEVI = _levi()


class Projectors:
    """Projector functions of all atoms for a list of radial channels per species.

    channels[s]: list of (l, r f(r) on the first n points, n). B[G, j] = 4 pi / sqrt(Omega) (-i)^l
    F_l(|p|) Y_lm(p) exp(-i G . tau), p = k + G Cartesian; columns grouped by atom, then channel, then m.
    """

    def __init__(self, cell, species_upfs, atom_species, frac, channels):
        self.cell = np.asarray(cell)
        self.B = rb.reciprocal(self.cell)
        self.vol = abs(np.linalg.det(self.cell))
        self.upfs = species_upfs
        self.atom_species = list(atom_species)
        self.frac = np.asarray(frac)
        self.channels = channels
        self.offset = []
        n = 0
        for s in self.atom_species:
            self.offset.append(n)
            n += sum(2 * l + 1 for l, _, _ in channels[s])
        self.nproj = n

    def _spline(self, s, j, qmax):
        """Cubic spline of the radial transform of channel j of species s on q in [0, qmax]."""
        from scipy.interpolate import CubicSpline
        key = (s, j)
        sp = self._splines.get(key)
        if sp is None or sp.x[-1] < qmax:
            l, rf, n = self.channels[s][j]
            u = self.upfs[s]
            top = max(qmax * 1.2, 1.0)
            qs = np.arange(0.0, top + 0.002, 0.002)
            sp = CubicSpline(qs, radial_transform(rf[:n], l, u.r[:n], u.rab[:n], qs))
            self._splines[key] = sp
        return sp

    def matrix(self, kcart, miller):
        g = miller @ self.B
        p = kcart + g
        pn = np.linalg.norm(p, axis=1)
        cols = np.zeros((len(miller), self.nproj), complex)
        cache = {}
        if not hasattr(self, "_splines"):
            self._splines = {}
        for a, s in enumerate(self.atom_species):
            u = self.upfs[s]
            if s not in cache:
                blocks = []
                for j, (l, rf, n) in enumerate(self.channels[s]):
                    rad = self._spline(s, j, pn.max() + 0.1)(pn)
                    y = rb.real_ylm(l, p)
                    blocks.append(4 * np.pi / np.sqrt(self.vol) * (-1j) ** l * rad[:, None] * y)
                cache[s] = np.concatenate(blocks, axis=1) if blocks else np.zeros((len(miller), 0))
            phase = np.exp(-2j * np.pi * (miller @ self.frac[a]))
            o = self.offset[a]
            cols[:, o:o + cache[s].shape[1]] = cache[s] * phase[:, None]
        return cols

    def gradient(self, kcart, miller, delta=1e-4):
        """d B / d p_d (d = x, y, z) by central differences: (3, npw, nproj)."""
        out = []
        for d in range(3):
            e = np.zeros(3)
            e[d] = delta
            out.append((self.matrix(kcart + e, miller) - self.matrix(kcart - e, miller)) / (2 * delta))
        return np.array(out)


def kb_channels(u):
    return [(l, u.rbeta[b], u.kkbeta) for b, l in enumerate(u.beta_l)]


# the occupied part of the first-order states in the q-difference form: -sum_o' |u_o',k+q><u_o',k+q| s |u_o,k>
# (QE-GIPAW's para_oo and bare are reproduced with 1, not the 1/2 of the symmetric-gauge q = 0 formula)
OO_FACTOR = 1.0


def _block_diag(blocks):
    n = sum(len(b) for b in blocks)
    out = np.zeros((n, n), dtype=np.result_type(*blocks) if blocks else float)
    o = 0
    for b in blocks:
        out[o:o + len(b), o:o + len(b)] = b
        o += len(b)
    return out


def kb_qmatrix(upfs, atom_species):
    """q_(b m),(b' m') = qqq[b][b'] for (l, m) = (l', m'), block-diagonal over atoms (zero for NC)."""
    blocks = []
    for s in atom_species:
        u = upfs[s]
        idx = [(b, l, m) for b, l in enumerate(u.beta_l) for m in range(2 * l + 1)]
        q = np.zeros((len(idx), len(idx)))
        if u.qqq is not None:
            for i, (b, l, m) in enumerate(idx):
                for j, (b2, l2, m2) in enumerate(idx):
                    if l == l2 and m == m2:
                        q[i, j] = u.qqq[b, b2]
        blocks.append(q)
    return _block_diag(blocks)


def kb_lqmatrix(upfs, atom_species):
    """(3, nproj, nproj): qqq[b][b'] <l m | L_a | l m'> (same l), block-diagonal over atoms."""
    out = []
    for a in range(3):
        blocks = []
        for s in atom_species:
            u = upfs[s]
            idx = [(b, l, m) for b, l in enumerate(u.beta_l) for m in range(2 * l + 1)]
            q = np.zeros((len(idx), len(idx)), complex)
            if u.qqq is not None:
                lm = {l: angular_l(l) for l in set(u.beta_l)}
                for i, (b, l, m) in enumerate(idx):
                    for j, (b2, l2, m2) in enumerate(idx):
                        if l == l2 and l > 0:
                            q[i, j] = u.qqq[b, b2] * lm[l][a, m, m2]
            blocks.append(q)
        out.append(_block_diag(blocks))
    return out


def kb_dmatrix(upfs, atom_species):
    blocks = []
    for s in atom_species:
        u = upfs[s]
        idx = [(b, l, m) for b, l in enumerate(u.beta_l) for m in range(2 * l + 1)]
        d = np.zeros((len(idx), len(idx)))
        for i, (b, l, m) in enumerate(idx):
            for j, (b2, l2, m2) in enumerate(idx):
                if l == l2 and m == m2:
                    d[i, j] = u.dij[b, b2]
        blocks.append(d)
    n = sum(len(b) for b in blocks)
    D = np.zeros((n, n))
    o = 0
    for b in blocks:
        D[o:o + len(b), o:o + len(b)] = b
        o += len(b)
    return D


# ---------------------------------------------------------------------------------------------------------
# the calculation

class NmrReference:
    """Shielding tensors of a closed-shell insulator from a converged effective potential.

    cell (3, 3) rows in Bohr; upfs: pyref Upf per species (with GIPAW data); atom_species; frac (natoms, 3);
    ecut (Ha); kpts (nk, 3) fractional and weights (sum 1) of a full k-point set (no symmetry used); veff on
    the FFT box dims (flat, the engine's layout); nocc occupied bands (2 electrons each).
    """

    def __init__(self, cell, upfs, atom_species, frac, ecut, kpts, weights, veff, dims, nocc,
                 projector="smooth", rs_ratio=1.5, fft_workers=8, dmat=None, radial="rc_us", proj_radius="rc_us"):
        self.cell = np.asarray(cell, float)
        self.Bm = rb.reciprocal(self.cell)
        self.vol = abs(np.linalg.det(self.cell))
        self.upfs = upfs
        self.atom_species = list(atom_species)
        self.frac = np.asarray(frac, float)
        self.ecut = float(ecut)
        self.kpts = np.asarray(kpts, float)
        self.weights = np.asarray(weights, float)
        self.veff = np.asarray(veff, float).ravel()
        self.dims = tuple(int(x) for x in dims)
        self.nocc = int(nocc)
        self.workers = fft_workers
        self.kb = Projectors(self.cell, upfs, self.atom_species, self.frac, [kb_channels(u) for u in upfs])
        self.D = kb_dmatrix(upfs, self.atom_species)
        # ultrasoft: the screened couplings D (the engine's nl_dmat, [atom][nmax][nmax]), the overlap
        # S = 1 + sum |beta> q <beta| (q from PP_Q) and the one-centre L q of the L_R Q_R term
        self.Qm = kb_qmatrix(upfs, self.atom_species)
        self.LQ = kb_lqmatrix(upfs, self.atom_species)
        self.us = bool(np.any(self.Qm))
        self.self_exclude = False
        if dmat is not None:
            blocks = [np.asarray(dmat)[a, :upfs[sp].nproj, :upfs[sp].nproj] for a, sp in enumerate(self.atom_species)]
            self.D = _block_diag(blocks)
        self.gipaw = [GipawSet(u, projector, rs_ratio, radial, proj_radius) for u in upfs]
        self.gp = Projectors(self.cell, upfs, self.atom_species, self.frac,
                             [[(g.l[i], g.rp[i], g.n) for i in range(len(g.l))] for g in self.gipaw])
        # one-centre operators per species, in the order of the projector functions (orbital, m)
        self.f_para, self.e_dia = [], []
        for g in self.gipaw:
            n = g.nproj
            fp = np.zeros((3, n, n), complex)
            ed = np.zeros((3, 3, n, n))
            lm = {l: angular_l(l) for l in set(g.l)}
            ad = {(l1, l2): angular_dia(l1, l2) for l1 in set(g.l) for l2 in set(g.l)}
            for i1, (o1, m1) in enumerate(g.index):
                for i2, (o2, m2) in enumerate(g.index):
                    l1, l2 = g.l[o1], g.l[o2]
                    if l1 == l2 and l1 > 0:
                        fp[:, i1, i2] = g.r3[o1, o2] * lm[l1][:, m1, m2]
            for i1, (o1, m1) in enumerate(g.index):
                for i2, (o2, m2) in enumerate(g.index):
                    l1, l2 = g.l[o1], g.l[o2]
                    if (l1 - l2) % 2 == 0 and abs(l1 - l2) <= 2:
                        ed[:, :, i1, i2] = g.r1[o1, o2] * ad[(l1, l2)][:, :, m1, m2]
            self.f_para.append(fp)
            self.e_dia.append(ed)

    # ---- one k-point ----
    def _sphere(self, kcart):
        kfrac = kcart @ self.cell.T / (2 * np.pi)
        return rb.sphere(self.cell, kfrac, 2.0 * self.ecut)[0]

    def _hamiltonian(self, kcart, m):
        p = kcart + m @ self.Bm
        h = np.diag(0.5 * (p * p).sum(1)).astype(complex)
        h += rh.local_matrix(m, self.dims, self.veff)
        B = self.kb.matrix(kcart, m)
        h += B @ self.D @ B.conj().T
        return h, B

    def _eigh(self, h, B):
        """Eigenpairs of H c = e S c (S-orthonormal vectors)."""
        if not self.us:
            return np.linalg.eigh(h)
        from scipy import linalg as sl
        return sl.eigh(h, np.eye(len(h)) + B @ self.Qm @ B.conj().T)

    def _to_real(self, m, c):
        """Columns of c (npw, n) on the box: (n, nfft) of sum_G c_G e^{iG.r} / sqrt(Omega)."""
        n1, n2, n3 = self.dims
        box = np.zeros((c.shape[1], n1, n2, n3), complex)
        box[:, m[:, 0] % n1, m[:, 1] % n2, m[:, 2] % n3] = c.T
        out = sfft.ifftn(box, axes=(1, 2, 3), workers=self.workers) * (n1 * n2 * n3)
        return out.reshape(c.shape[1], -1) / np.sqrt(self.vol)

    def run(self, q=0.01, verbose=False):
        nat = len(self.atom_species)
        nfft = int(np.prod(self.dims))
        c = C_AU
        fsum = np.zeros((3, 3))
        Q = {s: np.zeros((3, 3)) for s in (-1, 0, 1)}      # pGv
        Qv = {s: np.zeros((3, 3)) for s in (-1, 0, 1)}     # vGv
        jfield = np.zeros((3, 3, nfft))                     # [b][a](r)
        para = np.zeros((nat, 3, 3))                        # B_Dp,a for B = e_b: [atom][a][b]
        jfield_oo, jfield_lq = np.zeros((3, 3, nfft)), np.zeros((3, 3, nfft))
        para_x, para_oo_x = np.zeros((nat, 3, 3)), np.zeros((nat, 3, 3))
        para_oo, para_lq = np.zeros((nat, 3, 3)), np.zeros((nat, 3, 3))
        dia = np.zeros((nat, 3, 3))
        shifts = [(i, s) for i in range(3) for s in (1, -1)]
        for ik, (kf, wk) in enumerate(zip(self.kpts, self.weights)):
            kc = kf @ self.Bm
            m = self._sphere(kc)
            h, Bk = self._hamiltonian(kc, m)
            eps, vec = self._eigh(h, Bk)
            u = vec[:, :self.nocc]
            e_o = eps[:self.nocc]
            pk = kc + m @ self.Bm
            dBk = self.kb.gradient(kc, m)
            Gk = self.gp.matrix(kc, m)
            Pk = Gk.conj().T @ u                            # <p~|u>
            # diamagnetic on-site term (ground state)
            for a, s in enumerate(self.atom_species):
                o, n = self.gp.offset[a], self.gipaw[s].nproj
                pa = Pk[o:o + n]
                for x in range(3):
                    for y in range(3):
                        dia[a, x, y] += wk * 2.0 * np.real(np.einsum("no,nm,mo->", pa.conj(), self.e_dia[s][x, y], pa))
            ur = self._to_real(m, u)                        # (nocc, nfft)
            pur = [self._to_real(m, pk[:, a:a + 1] * u) for a in range(3)]
            for (i, s) in [(0, 0)] + shifts:
                kq = kc.copy()
                if s:
                    kq[i] += s * q
                mq = m  # the plane waves of k at k + q: smooth in q (no plane wave crosses the sphere)
                if s:
                    hq, Bq = self._hamiltonian(kq, mq)
                    epsq, vecq = self._eigh(hq, Bq)
                    dBq = self.kb.gradient(kq, mq)
                    Gq = self.gp.matrix(kq, mq)
                else:
                    Bq, epsq, vecq, dBq, Gq = Bk, eps, vec, dBk, Gk
                pos = {tuple(g): j for j, g in enumerate(mq)}
                rows = np.array([pos.get(tuple(g), -1) for g in m])
                keep = rows >= 0
                nq = len(mq)

                def to_q(cvec):
                    out = np.zeros((nq,) + cvec.shape[1:], complex)
                    out[rows[keep]] = cvec[keep]
                    return out

                # v_{k+q,k}(eps_o) u (d = x, y, z): local (k + G) and d/dk of the nonlocal V - eps_o Q;
                # s_{k+q,k} u = d/dk of Q (ultrasoft), its occupied part P_occ(k+q) s u
                pb = Bk.conj().T @ u
                vu, oo = [], []
                vself = [[] for _ in range(nat)]
                ooself = [[] for _ in range(nat)]
                uq = vecq[:, :self.nocc]
                for d in range(3):
                    loc = to_q(pk[:, d:d + 1] * u)
                    dpb = dBk[d].conj().T @ u
                    a0 = self.D @ pb - (self.Qm @ pb) * e_o[None, :]
                    a1 = self.D @ dpb - (self.Qm @ dpb) * e_o[None, :]
                    vu.append(loc + dBq[d] @ a0 + Bq @ a1)
                    su = dBq[d] @ (self.Qm @ pb) + Bq @ (self.Qm @ dpb)
                    oo.append(uq @ (uq.conj().T @ su))
                    # per atom: its own nonlocal velocity and overlap velocity (for the self-excluded on-site terms)
                    if self.self_exclude and s:
                        for at in range(nat):
                            o_, n_ = self.kb.offset[at], self.upfs[self.atom_species[at]].nproj
                            c_ = slice(o_, o_ + n_)
                            va = dBq[d][:, c_] @ a0[c_] + Bq[:, c_] @ a1[c_]
                            qa0, qa1 = self.Qm @ pb, self.Qm @ dpb
                            sa = dBq[d][:, c_] @ qa0[c_] + Bq[:, c_] @ qa1[c_]
                            vself[at].append(va)
                            ooself[at].append(uq @ (uq.conj().T @ sa))
                Ee, ee = vecq[:, self.nocc:], epsq[self.nocc:]
                x = []
                for d in range(3):
                    coef = (Ee.conj().T @ vu[d]) / (e_o[None, :] - ee[:, None])
                    x.append(Ee @ coef)                     # G_{k+q}(eps_o) v_d u_o
                pu_q = [to_q(pk[:, a:a + 1] * u) for a in range(3)]   # (-i grad + k) u on the k+q sphere
                if s == 0:
                    for a in range(3):
                        for b in range(3):
                            fsum[a, b] += wk * 4.0 * np.real(np.sum(pu_q[a].conj() * x[b]))
                # susceptibility: Q_ab(s q) = -(1/(c^2 Omega)) sum_i sum_cd e_aic e_bid <p_c u|G v_d u>
                pqv = kq + mq @ self.Bm
                vleft = []
                for cc in range(3):
                    dpb = dBk[cc].conj().T @ u
                    nl = (dBq[cc] @ (self.D @ pb - (self.Qm @ pb) * e_o[None, :])
                          + Bq @ (self.D @ dpb - (self.Qm @ dpb) * e_o[None, :]))
                    vleft.append(nl + (pqv[:, cc:cc + 1] * to_q(u)))
                ilist = range(3) if s == 0 else [i]
                for ii in ilist:
                    for a in range(3):
                        for b in range(3):
                            acc = accv = 0.0
                            for cc in range(3):
                                for d in range(3):
                                    f = LEVI[a, ii, cc] * LEVI[b, ii, d]
                                    if f:
                                        acc += f * np.real(np.sum(pu_q[cc].conj() * x[d]))
                                        accv += f * np.real(np.sum(vleft[cc].conj() * x[d]))
                            Q[s][a, b] += -wk * acc / (c * c * self.vol)
                            Qv[s][a, b] += -wk * accv / (c * c * self.vol)
                if s == 0:
                    if self.us:
                        # H_Q,b = 1/(2c) sum_R |beta> q L_b <beta|: x_b = G_k(eps_o) (sum_R ...) u, currents
                        # 2 (spin) 2 Re <u| J |1/(2c) x_b> and the on-site field with -f / c
                        Ee, ee = vec[:, self.nocc:], eps[self.nocc:]
                        Pq0 = Gk.conj().T
                        for b in range(3):
                            rhs = Bk @ (self.LQ[b] @ pb)
                            xl = Ee @ ((Ee.conj().T @ rhs) / (e_o[None, :] - ee[:, None]))
                            pref = (2.0 / c) * wk
                            xr = self._to_real(m, xl)
                            for a in range(3):
                                pxr = self._to_real(m, pk[:, a:a + 1] * xl)
                                jp = -0.5 * (pur[a].conj() * xr + ur.conj() * pxr)
                                jfield_lq[b, a] += pref * np.real(jp.sum(0))
                            P1 = Pq0 @ xl
                            for at, sp in enumerate(self.atom_species):
                                o, n = self.gp.offset[at], self.gipaw[sp].nproj
                                for a in range(3):
                                    val = np.einsum("no,nm,mo->", Pk[o:o + n].conj(), -self.f_para[sp][a], P1[o:o + n])
                                    para_lq[at, a, b] += pref * np.real(val) / c
                    continue
                # bare current and on-site para field, B = e_b: X_b = sum_d e_bid x_d
                pq = kq + mq @ self.Bm
                if self.self_exclude:
                    for at, sp in enumerate(self.atom_species):
                        o, n = self.gp.offset[at], self.gipaw[sp].nproj
                        xs = [x[d] - Ee @ ((Ee.conj().T @ vself[at][d]) / (e_o[None, :] - ee[:, None])) for d in range(3)]
                        xo = [-OO_FACTOR * (oo[d] - ooself[at][d]) for d in range(3)] if self.us else None
                        for which, xx, acc_ in ((0, xs, para_x), (1, xo, para_oo_x)):
                            if xx is None:
                                continue
                            for b in range(3):
                                Xb = sum(LEVI[b, i, d] * xx[d] for d in range(3) if LEVI[b, i, d])
                                if not isinstance(Xb, np.ndarray):
                                    continue
                                pref = s / (2 * q) * (2.0 / c) * wk
                                P1 = (Gq.conj().T @ Xb)[o:o + n]
                                for a in range(3):
                                    val = np.einsum("no,nm,mo->", Pk[o:o + n].conj(), -self.f_para[sp][a], P1)
                                    acc_[at, a, b] += pref * np.real(-1j * val) / c
                parts = [(x, jfield, para)] + ([([-OO_FACTOR * v for v in oo], jfield_oo, para_oo)] if self.us else [])
                for xs, jf, pa_ in parts:
                    for b in range(3):
                        Xb = sum(LEVI[b, i, d] * xs[d] for d in range(3) if LEVI[b, i, d])
                        if not isinstance(Xb, np.ndarray):
                            continue
                        pref = s / (2 * q) * (2.0 / c) * wk
                        xr = self._to_real(mq, Xb)
                        for a in range(3):
                            pxr = self._to_real(mq, pq[:, a:a + 1] * Xb)
                            jp = -0.5 * (pur[a].conj() * xr + ur.conj() * pxr)   # <u|J^p_a(r)|X>
                            jf[b, a] += pref * np.real(-1j * jp.sum(0))
                        P1 = Gq.conj().T @ Xb
                        for at, sp in enumerate(self.atom_species):
                            o, n = self.gp.offset[at], self.gipaw[sp].nproj
                            for a in range(3):
                                val = np.einsum("no,nm,mo->", Pk[o:o + n].conj(), -self.f_para[sp][a], P1[o:o + n])
                                pa_[at, a, b] += pref * np.real(-1j * val) / c
            if verbose:
                print(f"k {ik + 1}/{len(self.kpts)} done", flush=True)
        # Biot-Savart for the bare current (G != 0)
        n1, n2, n3 = self.dims
        g_m = np.stack(np.meshgrid(np.fft.fftfreq(n1, 1 / n1), np.fft.fftfreq(n2, 1 / n2), np.fft.fftfreq(n3, 1 / n3),
                                   indexing="ij"), -1).reshape(-1, 3)
        g_c = g_m @ self.Bm
        g2 = (g_c * g_c).sum(1)
        g2[0] = 1.0
        phase = np.exp(2j * np.pi * (self.frac @ g_m.T))    # (nat, nG)

        def biot_savart(jf):
            out = np.zeros((nat, 3, 3))
            for b in range(3):
                jg = sfft.fftn(jf[b].reshape(3, n1, n2, n3), axes=(1, 2, 3), workers=self.workers).reshape(3, -1) / nfft
                bg = (4 * np.pi / c) * 1j * np.cross(g_c, jg.T) / g2[:, None]
                bg[0] = 0.0
                out[:, :, b] = np.real(phase @ bg)
            return out

        bare = biot_savart(jfield)
        chi = {}
        for name, QQ in (("pGv", Q), ("vGv", Qv)):
            F = {s: (2.0 - np.eye(3)) * QQ[s] for s in QQ}
            chi[name] = (F[1] - 2 * F[0] + F[-1]) / (q * q)
        out = dict(fsum=fsum, chi=chi, chi_q=Q, chi_qv=Qv)
        out["sigma_bare"] = -1e6 * bare
        out["sigma_para"] = -1e6 * para
        if self.us:
            out["sigma_bare_oo"] = -1e6 * biot_savart(jfield_oo)
            out["sigma_bare_lq"] = -1e6 * biot_savart(jfield_lq)
            out["sigma_para_oo"] = -1e6 * para_oo
            out["sigma_para_lq"] = -1e6 * para_lq
        if self.self_exclude:
            out["sigma_para_x"] = -1e6 * para_x
            out["sigma_para_oo_x"] = -1e6 * para_oo_x
        out["sigma_dia"] = 1e6 * dia / (2 * c * c)
        out["sigma_core"] = np.array([core_sigma(self.upfs[s]) for s in self.atom_species])
        mol = self.vol * BOHR_CM ** 3 * AVOGADRO
        out["chi_cm3_mol"] = {k: v * mol * 1e6 for k, v in chi.items()}
        return out
