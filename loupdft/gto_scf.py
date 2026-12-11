"""Closed-shell Kohn-Sham SCF on the native Gaussian engine (PLAN.md section 14, stage 4).

J, K and V_xc on the GPU (loupdft.gto.DensityFit); the one-electron integrals, ECPs, the grid and the
starting guess from PySCF on the host; DIIS and the generalised eigenproblem in NumPy (nao^2 host work)."""

import os
import time

import numpy as np

# name: (grid kind, exchange scale, correlation scale, exact-exchange fraction)
FUNCTIONALS = {
    "hf": (None, 0.0, 0.0, 1.0),
    "lda": ("lda", 1.0, 1.0, 0.0),
    "lda,pw_mod": ("lda", 1.0, 1.0, 0.0),
    "pbe": ("pbe", 1.0, 1.0, 0.0),
    "pbe,pbe": ("pbe", 1.0, 1.0, 0.0),
    "pbe0": ("pbe", 0.75, 1.0, 0.25),
}


class NativeRKS:
    """mol: a PySCF Mole (basis, ECPs); auxbasis: the fitting set (name or dict); grid_level: PySCF's Becke
    grid level. After kernel(): e_tot, mo_coeff, mo_energy, mo_occ, converged (NumPy arrays)."""

    def __init__(self, mol, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3, conv_tol=1e-10,
                 max_cycle=100, verbose=False, conv_tol_grad=None, coarse_grid_level=None, coarse_switch=1e-4,
                 single_switch=None, level_shift=0.0, damping=0.0, damp_cycles=0, diis_space=8, diis_start=1,
                 k_local=None, k_method=None, cosx_grid_level=None, fit_method=None, ldf_rdom=None, ldf_pcut=None):
        key = xc.lower().replace(" ", "")
        if key not in FUNCTIONALS:
            raise NotImplementedError(f"functional {xc} (native: {', '.join(FUNCTIONALS)})")
        if mol.spin != 0:
            raise NotImplementedError("closed-shell molecules only")
        self.mol, self.xc = mol, key
        self.kind, self.x_scale, self.c_scale, self.hyb = FUNCTIONALS[key]
        self.auxbasis, self.grid_level = auxbasis, grid_level
        self.conv_tol, self.max_cycle, self.verbose = conv_tol, max_cycle, verbose
        # max |F D S - S D F| at convergence (PySCF: sqrt(conv_tol) for its orbital gradient)
        self.conv_tol_grad = conv_tol_grad if conv_tol_grad is not None else np.sqrt(conv_tol)
        # early cycles on a coarser grid until max |[F, D]| < coarse_switch, then the target grid (DIIS restarted)
        self.coarse_grid_level, self.coarse_switch = coarse_grid_level, coarse_switch
        # early cycles with K in single precision until max |[F, D]| < single_switch (None: never)
        self.single_switch = single_switch
        # convergence aids (difficult molecules): virtual orbitals raised by level_shift (Eh; the converged
        # energy and orbitals do not change), F = (1 - damping) F + damping F_old in the first damp_cycles
        # cycles, DIIS over the last diis_space Fock matrices from cycle diis_start
        self.level_shift, self.damping, self.damp_cycles = level_shift, damping, damp_cycles
        self.diis_space, self.diis_start = max(1, int(diis_space)), max(1, int(diis_start))
        # opt-in: K with localized occupied orbitals and AO domains of completeness 1 - k_local (e.g. 1e-6) every
        # cycle (FP32 in the single phase), instead of K_ref + the single-precision change (env LOUPDFT_GTO_LOCAL_K)
        env_kl = os.environ.get("LOUPDFT_GTO_LOCAL_K")
        self.k_local = k_local if k_local is not None else (float(env_kl) if env_kl else None)
        # opt-in exchange method: None / "df" (default, bit-identical) or "cosx" (seminumerical sn-K;
        # env LOUPDFT_GTO_K=cosx, grid level env LOUPDFT_GTO_COSX_GRID, default level 1)
        env_km = os.environ.get("LOUPDFT_GTO_K")
        km = k_method if k_method is not None else (env_km.strip().lower() if env_km else None)
        if km not in (None, "", "df", "cosx"):
            raise ValueError(f"k_method must be None, 'df', or 'cosx' (got {km!r})")
        self.k_method = "cosx" if km == "cosx" else None
        env_cg = os.environ.get("LOUPDFT_GTO_COSX_GRID")
        if cosx_grid_level is not None:
            self.cosx_grid_level = cosx_grid_level
        elif env_cg:
            cg = env_cg.strip().lower()
            self.cosx_grid_level = "tuned" if cg == "tuned" else int(cg)
        else:
            self.cosx_grid_level = "tuned"
        self.fit_method = fit_method if fit_method is not None else os.environ.get("LOUPDFT_GTO_FIT", "dense")
        self.ldf_rdom, self.ldf_pcut = ldf_rdom, ldf_pcut
        # after the single phase: K = K(C_r) (double, once) + single-precision K of the change (see _k_of)
        self._kref = None
        self._kref_pending = False
        self._vref = None  # likewise V_xc: (V_ref, X_ref); the grid keeps the reference potential and density
        self._vref_pending = False
        self._j_mode = 0
        self.converged = False
        self.timings = {}

    def build(self):
        from pyscf import df, dft

        from .gto import DensityFit
        t0 = time.perf_counter()
        mol = self.mol
        aux = self.auxbasis
        if aux == "etb":
            aux = df.aug_etb(mol)
        self.auxmol = df.addons.make_auxmol(mol, aux)
        self.grids = dft.gen_grid.Grids(mol)
        self.grids.level = self.grid_level
        self.grids.build()
        self.coarse_grids = None
        if self.kind is not None and self.coarse_grid_level is not None and self.coarse_grid_level < self.grid_level:
            self.coarse_grids = dft.gen_grid.Grids(mol)
            self.coarse_grids.level = self.coarse_grid_level
            self.coarse_grids.build()
        t1 = time.perf_counter()
        self.fit = DensityFit(mol, self.auxmol, fit_method=self.fit_method,
                              ldf_rdom=self.ldf_rdom, ldf_pcut=self.ldf_pcut)
        self._on_grid = None
        if self.kind is not None:
            self._use_grid(self.coarse_grids or self.grids)
        t2 = time.perf_counter()
        self.s = mol.intor_symmetric("int1e_ovlp")
        self.h = mol.intor_symmetric("int1e_kin") + mol.intor_symmetric("int1e_nuc")
        if mol.has_ecp():
            self.h = self.h + mol.intor_symmetric("ECPscalar")
        t3 = time.perf_counter()
        self._on_cosx_grid = None
        self.coarse_cosx_grids = None
        if self.k_method == "cosx" and self.hyb != 0:
            self.cosx_grids = dft.gen_grid.Grids(mol)
            if self.cosx_grid_level == "tuned":
                # Pruned intermediate per-element COSX grid (H/He (20,50), heavy (25,194), nwchem_prune):
                # ~1.7x fewer points than PySCF level=1, <= 0.016 ppm max NMR error and < 1e-5 Eh/atom.
                els = sorted(set(mol.atom_symbol(i) for i in range(mol.natm)))
                self.cosx_grids.atom_grid = {el: ((20, 50) if el in ("H", "He") else (25, 194)) for el in els}
            elif isinstance(self.cosx_grid_level, (tuple, dict)):
                self.cosx_grids.atom_grid = self.cosx_grid_level
            else:
                self.cosx_grids.level = int(self.cosx_grid_level)
            self.cosx_grids.build()
            if (self.kind is not None and self.coarse_grids is not None
                    and self.cosx_grid_level != 0):
                if self.coarse_grid_level == 0:
                    self.coarse_cosx_grids = self.coarse_grids
                else:
                    self.coarse_cosx_grids = dft.gen_grid.Grids(mol)
                    self.coarse_cosx_grids.level = 0
                    self.coarse_cosx_grids.build()
            self._use_cosx_grid(self.coarse_cosx_grids or self.cosx_grids)
            self.timings["snk_build"] = time.perf_counter() - t3
        self.timings.update(grid=t1 - t0, df_build=t2 - t1, int1e=t3 - t2)
        return self

    def _use_grid(self, g):
        if self._on_grid is not g:
            self.fit.set_grid(g.coords, g.weights)
            self._on_grid = g

    def _use_cosx_grid(self, g):
        if self._on_cosx_grid is not g:
            self.fit.set_snk_grid(g.coords, g.weights, s_exact=self.s)
            self._on_cosx_grid = g

    def get_veff(self, mo_coeff, mo_occ):
        """(V_eff, E_two-electron + E_xc) of the occupied orbitals."""
        return self._veff_factor(mo_coeff[:, mo_occ > 0] * np.sqrt(mo_occ[mo_occ > 0]))

    def get_veff_dm(self, dm):
        """(V_eff, E_two-electron + E_xc) of a positive semidefinite density matrix (a guess)."""
        w, u = np.linalg.eigh(dm)
        keep = w > 1e-12 * w.max()
        return self._veff_factor(u[:, keep] * np.sqrt(w[keep]))

    def _veff_factor(self, co):
        """(V_eff, E_two-electron + E_xc) of D = co co^T."""
        dm = co @ co.T
        if self.hyb != 0:
            if self.k_method == "cosx":
                if self._j_mode:
                    self.fit.set_j_mode(self._j_mode)
                try:
                    j = self.fit.get_j(dm)
                finally:
                    if self._j_mode:
                        self.fit.set_j_mode(0)
                tk = time.perf_counter()
                k = self._k_of(co)
                self.timings["k_time"] = self.timings.get("k_time", 0.0) + (time.perf_counter() - tk)
            else:
                # J after K: with B partly in host memory J rides on K's pass over it (defer_j / take_j)
                self.fit.defer_j(dm)
                tk = time.perf_counter()
                k = self._k_of(co)
                self.timings["k_time"] = self.timings.get("k_time", 0.0) + (time.perf_counter() - tk)
                if self._j_mode:
                    self.fit.set_j_mode(self._j_mode)
                try:
                    j = self.fit.take_j()
                finally:
                    if self._j_mode:
                        self.fit.set_j_mode(0)
        else:
            if self._j_mode:
                self.fit.set_j_mode(self._j_mode)
            try:
                j = self.fit.get_j(dm)
            finally:
                if self._j_mode:
                    self.fit.set_j_mode(0)
        if self._j_mode == 1:
            self._j_mode = 2
        veff = j.copy()
        e = 0.5 * np.einsum("ij,ji->", dm, j)
        if self.hyb != 0:
            veff -= 0.5 * self.hyb * k
            e -= 0.25 * self.hyb * np.einsum("ij,ji->", dm, k)
        if self.kind is not None:
            mode = 1 if self._vref_pending else (2 if self._vref is not None else 0)
            factors = co
            if mode == 2 and co.shape == self._vref[1].shape:
                # the density too from the reference's: x = co U - X_r, y = co U + X_r (U as in _k_of)
                cr = self._vref[1]
                w, _, vt = np.linalg.svd(co.T @ self.s @ cr)
                ca = co @ (w @ vt)
                mode, factors = 3, (ca - cr, ca + cr)
            self.fit.set_xc_mode(mode)
            try:
                exc, nel, vxc = self.fit.vxc(None, self.kind, self.x_scale, self.c_scale, factors=factors)
            finally:
                self.fit.set_xc_mode(0)
            if mode == 1:
                self._vref, self._vref_pending = (vxc, co.copy()), False
            elif mode >= 2:
                vxc = self._vref[0] + vxc
            veff += vxc
            e += exc
            self.nelec_grid = nel
        return veff, e

    def _k_of(self, co):
        """K of co co^T. After the single phase: the first call computes K_ref = K(C_r) in double precision
        (B C_r cached); later ones align co to C_r (co U, U the polar factor of co^T S C_r: the same density),
        Delta = co U - C_r, and add K(Delta, C_r) + its transpose + K(Delta, Delta) in single precision: errors
        ~1e-7 |Delta| instead of ~1e-7 |K|."""
        if self.k_method == "cosx":
            if self._kref_pending and co.shape[1] == self.mol.nelectron // 2:
                self._kref_pending = False
                self.fit.set_k_single(False)
                k = self.fit.get_k_snk_factors(co)
                self._kref = (co.copy(), k)
                return k
            if self._kref is None or co.shape != self._kref[0].shape:
                return self.fit.get_k_snk_factors(co)
            cr, kref = self._kref
            w, _, vt = np.linalg.svd(co.T @ self.s @ cr)
            d = co @ (w @ vt) - cr
            # (cr + d)(cr + d)^T - cr cr^T = d (cr + d/2)^T + (cr + d/2) d^T: one COSX pass
            self.fit.set_k_single(True)
            try:
                m = self.fit.get_k_snk_factors(d, cr + 0.5 * d)
                k = kref + m + m.T
            finally:
                self.fit.set_k_single(False)
            return k
        if self.k_local and self.fit.fit_method == "dense" and self.fit.b_device_cols >= self.fit.naux and not self.fit.direct:
            return self.fit.get_k_local(co, self.k_local)
        if self._kref_pending and co.shape[1] == self.mol.nelectron // 2:
            self._kref_pending = False
            self.fit.set_k_single(False)
            self.fit.set_k_right(co)
            k = self.fit.get_k_right([co])[0]
            self._kref = (co.copy(), k)
            return k
        if self._kref is None or co.shape != self._kref[0].shape:
            return self.fit.get_k_factors(co)
        cr, kref = self._kref
        w, _, vt = np.linalg.svd(co.T @ self.s @ cr)
        d = co @ (w @ vt) - cr
        self.fit.set_k_single(True)
        try:
            m = self.fit.get_k_right([d])[0]
            k = kref + m + m.T + self.fit.get_k_factors(d)
        finally:
            self.fit.set_k_single(False)
        return k

    def _diag(self, f):
        # on the GPU from nao 200 (ala4, nao 1064: SciPy 0.33 s per call on a shared 16-core host);
        # LOUPDFT_GTO_GPU_EIGH=0: SciPy
        if self.mol.nao >= 200 and os.environ.get("LOUPDFT_GTO_GPU_EIGH", "1") != "0":
            return self.fit.eigh(0.5 * (f + f.T), self.s)
        from scipy.linalg import eigh
        return eigh(f, self.s)

    def kernel(self, dm0=None):
        from pyscf import scf
        if not hasattr(self, "fit"):
            self.build()
        t0 = time.perf_counter()
        mol = self.mol
        nocc = mol.nelectron // 2
        occ = np.zeros(mol.nao)
        occ[:nocc] = 2.0
        if dm0 is None:
            dm0 = scf.hf.init_guess_by_minao(mol)
        single = self.single_switch is not None
        if (self.k_method == "cosx" or self.fit.fit_method == "local") and single:
            self.fit.set_k_single(True)
        # orbitals of the guess density's full Fock matrix
        e, c = self._diag(self.h + self.get_veff_dm(dm0)[0])
        enuc = mol.energy_nuc()
        diis_f, diis_e = [], []
        e_old = None
        self.converged = False
        self.coarse_cycles = 0
        self.single_cycles = 0
        self.fit.set_k_single(single)
        self._kref, self._kref_pending = None, False
        self._vref, self._vref_pending = None, False
        self._j_mode = 0
        self.fit.set_j_mode(0)
        f_old = None
        for it in range(1, self.max_cycle + 1):
            veff, e2 = self.get_veff(c, occ)
            f = self.h + veff
            co = c[:, :nocc]
            dm = 2.0 * co @ co.T
            e_tot = np.einsum("ij,ji->", dm, self.h) + e2 + enuc
            err = f @ dm @ self.s - self.s @ dm @ f
            errn = np.abs(err).max()
            if self.verbose:
                print(f"SCF {it:3d} E {e_tot:.12f} |[F,D]| {errn:.2e}", flush=True)
            to_grid = self._on_grid is not None and self._on_grid is not self.grids and errn < self.coarse_switch
            to_double = single and errn < self.single_switch and not (
                self._on_grid is not None and self._on_grid is not self.grids)
            if to_grid or to_double:
                # to the target grid / double-precision K: rebuild this Fock matrix, restart DIIS
                if to_grid:
                    self._use_grid(self.grids)
                    if self.k_method == "cosx" and self.hyb != 0:
                        self._use_cosx_grid(self.cosx_grids)
                    self.coarse_cycles = it
                if to_double or (single and errn < self.single_switch):
                    single = False
                    self.fit.set_k_single(False)
                    self.single_cycles = it
                    self._kref_pending = self.hyb != 0
                    self._vref_pending = self.kind is not None
                    self._j_mode = 1
                diis_f, diis_e = [], []
                veff, e2 = self.get_veff(c, occ)
                f = self.h + veff
                e_tot = np.einsum("ij,ji->", dm, self.h) + e2 + enuc
                err = f @ dm @ self.s - self.s @ dm @ f
                errn = np.abs(err).max()
                e_old = None
            elif e_old is not None and abs(e_tot - e_old) < self.conv_tol and errn < self.conv_tol_grad:
                self.converged = True
                break
            e_old = e_tot
            if self.damping > 0.0 and it <= self.damp_cycles and f_old is not None:
                f = (1.0 - self.damping) * f + self.damping * f_old
            f_old = f
            diis_f.append(f)
            diis_e.append(err)
            if len(diis_f) > self.diis_space:
                diis_f.pop(0)
                diis_e.pop(0)
            nd = len(diis_f) if it >= self.diis_start else 1
            b = -np.ones((nd + 1, nd + 1))
            b[nd, nd] = 0.0
            for i in range(nd):
                for j in range(nd):
                    b[i, j] = np.einsum("ij,ij->", diis_e[-nd + i], diis_e[-nd + j])
            rhs = np.zeros(nd + 1)
            rhs[nd] = -1.0
            try:
                x = np.linalg.solve(b, rhs)[:nd]
                f = sum(xi * fi for xi, fi in zip(x, diis_f[-nd:]))
            except np.linalg.LinAlgError:
                pass
            if self.level_shift > 0.0:
                # F + shift (S - S D S / 2): the virtual space of the current density moves up by the shift
                sd = self.s @ dm
                f = f + self.level_shift * (self.s - 0.5 * sd @ self.s)
            e, c = self._diag(f)
        self.fit.set_k_single(False)
        self._kref, self._kref_pending = None, False
        self._vref, self._vref_pending = None, False
        self._j_mode = 0
        self.fit.set_j_mode(0)
        # the energy of the last density; orbitals: eigenvectors of its (unextrapolated) Fock matrix
        e, c = self._diag(self.h + veff)
        self.e_tot = e_tot
        self.mo_energy, self.mo_coeff, self.mo_occ = e, c, occ
        self.timings["scf"] = time.perf_counter() - t0
        self.cycles = it
        return self.e_tot

    def make_rdm1(self):
        co = self.mo_coeff[:, self.mo_occ > 0]
        return 2.0 * co @ co.T

    def nuc_grad(self):
        """Analytic dE/dR (natm, 3), Hartree / Bohr, of the converged state (loupdft.gto_grad)."""
        from .gto_grad import nuc_grad
        return nuc_grad(self, self.timings)
