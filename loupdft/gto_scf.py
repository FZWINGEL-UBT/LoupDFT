"""Closed-shell Kohn-Sham SCF on the native Gaussian engine (PLAN.md section 14, stage 4).

J, K and V_xc on the GPU (loupdft.gto.DensityFit); the one-electron integrals, ECPs, the grid and the
starting guess from PySCF on the host. Resident SCF keeps the iteration matrices, DIIS history
and orbital solves on device; the host handles scalar decisions and grid replacement."""

import os
import time
from functools import lru_cache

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


def _build_distributed_grid(grid, ranks=0):
    """Match PySCF's stable box ordering, including ties and the trailing padding.

    With ranks, prepare the spatial split on the host worker. The owning
    thread completes the Becke weights on those devices at the grid switch.
    """
    from pyscf.dft import gen_grid

    if not hasattr(grid, "_select_grids"):  # older PySCF owns the permutation inside build()
        grid.build()
        return
    mol = grid.mol
    radii = None
    if (ranks and mol.natm <= 128 and grid.becke_scheme is gen_grid.original_becke
            and grid.radii_adjust in (None, gen_grid.radi.treutler_atomic_radii_adjust,
                                       gen_grid.radi.becke_atomic_radii_adjust)):
        from .gto_grad import becke_radii_table
        radii = np.asfortranarray(becke_radii_table(grid))
        tab = grid.gen_atomic_grids(mol, grid.atom_grid, grid.radi_method, grid.level, grid.prune)
        meshes = [tab[mol.atom_symbol(i)] for i in range(mol.natm)]
        grid.coords = np.vstack([xyz + center for (xyz, _), center in zip(meshes, mol.atom_coords())])
        grid.atm_idx = np.repeat(np.arange(mol.natm, dtype=np.int32), [len(w) for _, w in meshes])
        grid.quadrature_weights = np.concatenate([w for _, w in meshes])
        grid.weights = np.zeros_like(grid.quadrature_weights)
        grid._add_padding()
    else:
        grid.build(sort_grids=False)
    # gen_grid.arg_group_grids assigns dense labels via unique(axis=0), then
    # stable-sorts those labels. A direct lexicographic sort gives the same order.
    # The order matters: ties in native spatial splits affect screening and sums.
    atoms = grid.mol.atom_coords()
    lo = atoms.min(axis=0) - gen_grid.GROUP_BOUNDARY_PENALTY
    span = atoms.max(axis=0) + gen_grid.GROUP_BOUNDARY_PENALTY - lo
    boxes = np.rint(span * (1.0 / gen_grid.GROUP_BOX_SIZE)).astype(int)
    n = np.count_nonzero(grid.atm_idx >= 0)
    # Encode the three box numbers in lexicographic order. A stable integer
    # sort keeps all ties (and thus the native spatial partition) unchanged.
    scale = 1.0 / (span / boxes)
    key = np.zeros(n, dtype=np.int64)
    for axis in range(3):
        q = grid.coords[:n, axis] - lo[axis]
        q *= scale[axis]
        np.floor(q, out=q)
        np.clip(q, -1, boxes[axis], out=q)
        key *= boxes[axis] + 2
        key += q.astype(np.int64)
    order = np.arange(grid.size)
    order[:n] = np.argsort(key, kind="stable")
    grid._select_grids(order)
    if ranks:
        from ._lib import check, lib
        from .gto import _ptr
        pts = np.column_stack((grid.coords, grid.quadrature_weights if radii is not None else grid.weights))
        block = int(os.environ.get("LOUPDFT_GTO_BLOCK", "0"))
        idx = np.empty(len(pts), dtype=np.int32)
        check(lib().ldft_gto_grid_order(len(pts), _ptr(pts), ranks, block, _ptr(idx, "i")))
        return pts, block, idx, radii


def _overlap_above(s, cutoff):
    """Certify the common full-rank case, with a margin for the spectral fallback."""
    from scipy.linalg.lapack import dpotrf

    shifted = s.copy(order="F")
    shifted.flat[::len(s) + 1] -= 2 * cutoff
    _, info = dpotrf(shifted, lower=True, clean=False, overwrite_a=True)
    return info == 0


@lru_cache(maxsize=96)
def _aux_shells(name, label):
    """Immutable PySCF library contractions, without any molecular state."""
    from pyscf import gto

    shells, = gto.mole.format_basis({label: name}).values()
    return tuple(tuple(tuple(x) if isinstance(x, (list, tuple)) else x for x in shell) for shell in shells)


def _make_auxmol(mol, name):
    from pyscf import df, gto

    # Only skip parsing packaged data. A local file takes precedence over
    # a library alias; custom and generated bases may depend on the molecule.
    if (type(mol) is not gto.Mole or not isinstance(name, str)
            or gto.basis._format_basis_name(name) not in gto.basis.ALIAS or os.path.isfile(name)):
        return df.addons.make_auxmol(mol, name)
    labels = {a[0] for a in mol._atom}
    aux = df.addons.make_auxmol(mol, {label: _aux_shells(name, label) for label in labels})
    aux.basis = name
    return aux


@lru_cache(maxsize=96)
def _minao_atom(symbol):
    """Only immutable, element-specific ANO data; never cache a molecule or a projection."""
    from pyscf import gto
    from pyscf.scf import atom_hf

    # As in pyscf.scf.hf.init_guess_by_minao, use ANOs, not the MINAO alias.
    # Parsing the full table for each atom type holds the GIL during DF setup.
    ano = gto.basis.load("ano", symbol)
    shells, weights = [], []
    for l in range(4):
        filled, frac = atom_hf.frac_occ(symbol, l)
        n = filled + int(frac > 0)
        if not n:
            continue
        if l >= len(ano) or ano[l][0] != l or len(ano[l][1]) <= n:
            return None
        shells.append((l, *(tuple(p[:n + 1]) for p in ano[l][1:])))
        weights.extend(np.repeat(([2.] * filled + [frac])[:n], 2 * l + 1))
    return tuple(shells), tuple(weights)


def _project_minao(mol):
    """Return occupied MINAO factors, or None to use PySCF's general projection."""
    from pyscf import gto
    from pyscf.scf import hf
    from scipy.linalg import cho_factor, cho_solve

    # Leave ECP norm restoration, ghosts and super-heavy atoms to PySCF.
    charges = mol.atom_charges()
    if mol.has_ecp() or mol.cart or np.any((charges < 1) | (charges > 96)):
        return None

    basis, occ = {}, {}
    for i in range(mol.natm):
        label = mol.atom_symbol(i)
        if label in basis:
            continue
        atom = _minao_atom(mol.atom_pure_symbol(i))
        if atom is None:
            return None
        basis[label], occ[label] = atom
    weights = np.concatenate([occ[mol.atom_symbol(i)] for i in range(mol.natm)])
    if not 0 < weights.size < mol.nao:
        return None

    # S^-1 S_cross is equivalent to the spectral projection only if PySCF
    # would keep the entire overlap subspace. Never shift the actual solve.
    s = mol.intor_symmetric("int1e_ovlp")
    cutoff = max(1e-6, getattr(hf, "overlap_zero_eigenvalue_threshold", 1e-6))
    if not _overlap_above(s, cutoff):
        return None
    atoms = gto.Mole()
    atoms._atm, atoms._bas, atoms._env = atoms.make_env(mol._atom, basis, [])
    atoms._built = True
    rhs = gto.intor_cross("int1e_ovlp", mol, atoms)
    x = cho_solve(cho_factor(s, lower=True, overwrite_a=True), rhs, overwrite_b=True)
    x *= np.sqrt(weights)
    return x


def _point_giao(mol):
    from pyscf.gto import mole

    return (not mol.has_ecp() and np.all(mol._atm[:, mole.NUC_MOD_OF] == mole.NUC_POINT)
            and np.all(mol.atom_charges() > 0) and mol._bas[:, mole.ANG_OF].max() <= 3
            and not mol._env[mole.PTR_COMMON_ORIG:mole.PTR_COMMON_ORIG + 3].any())


class NativeRKS:
    """mol: a PySCF Mole (basis, ECPs); auxbasis: the fitting set (name or dict); grid_level: PySCF's Becke
    grid level. After kernel(): e_tot, mo_coeff, mo_energy, mo_occ, converged (NumPy arrays)."""

    def __init__(self, mol, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3, conv_tol=1e-10,
                 max_cycle=100, verbose=False, conv_tol_grad=None, coarse_grid_level=None, coarse_switch=1e-4,
                 single_switch=None, level_shift=0.0, damping=0.0, damp_cycles=0, diis_space=8, diis_start=1,
                 k_local=None, k_method=None, cosx_grid_level=None, fit_method=None, ldf_rdom=None, ldf_pcut=None,
                 neural_xc_hook=None, *, gpus=None):
        from .gto_mgpu import parse_gpus
        self.gpus = parse_gpus(gpus)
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

        def method(value, env, choices):
            option = str(os.environ.get(env, "auto") if value is None else value).strip().lower() or "auto"
            if option not in choices:
                raise ValueError(f"{env}: expected one of {choices}, got {option!r}")
            return option

        km = method(k_method, "LOUPDFT_GTO_K", ("auto", "df", "cosx"))
        fm = method(fit_method, "LOUPDFT_GTO_FIT", ("auto", "dense", "local"))
        if self.k_local and (len(self.gpus) > 1 or km == "cosx" or fm == "local"):
            raise ValueError("k_local requires single-GPU dense DF exchange")
        if not self.hyb and (km == "cosx" or self.k_local):
            raise ValueError("COSX and k_local require exact exchange")
        self._methods = fm, km
        self._purpose = "scf"
        self.k_method = "cosx" if km == "cosx" else None
        env_cg = os.environ.get("LOUPDFT_GTO_COSX_GRID")
        if cosx_grid_level is not None:
            self.cosx_grid_level = cosx_grid_level
        elif env_cg:
            cg = env_cg.strip().lower()
            self.cosx_grid_level = "tuned" if cg == "tuned" else int(cg)
        else:
            self.cosx_grid_level = 1 if km == "cosx" else "tuned"
        self.fit_method = "local" if fm == "local" else "dense"
        self.ldf_rdom, self.ldf_pcut = ldf_rdom, ldf_pcut
        if len(self.gpus) > 1 and cosx_grid_level is not None and self.k_method != "cosx":
            raise ValueError("cosx_grid_level requires k_method='cosx'")
        # optional short-range neural XC residual hook: fn(dm, grids) -> (e_nl, v_nl)
        self.neural_xc_hook = neural_xc_hook
        # after the single phase: K = K(C_r) (double, once) + single-precision K of the change (see _k_of)
        self._kref = None
        self._kref_pending = False
        self._vref = None  # likewise V_xc: (V_ref, X_ref); the grid keeps the reference potential and density
        self._vref_pending = False
        self._j_mode = 0
        self.converged = False
        self.timings = {}

    def _auto_profile(self):
        # No extrapolation to other engines, functionals, bases, grid/screening settings
        # or non-default fit parameters. Also recognise PySCF/BSE per-element basis dicts.
        if (type(self) is not NativeRKS or self._methods != ("auto", "auto") or self.k_local
                or len(self.gpus) > 1 or self.neural_xc_hook is not None
                or self.xc != "pbe0" or self.grid_level != 3 or self.cosx_grid_level != "tuned"
                or self.auxbasis != "def2-universal-jkfit" or self.mol.has_ecp() or self.mol.cart
                or self.ldf_rdom is not None or self.ldf_pcut is not None
                or self.coarse_grid_level != 0 or self.coarse_switch != 1e-2 or self.single_switch != 1e-4
                or self.mol.charge != 0 or not 314 <= self.mol.nao <= 2064):
            return None
        if any(os.environ.get(key) for key in (
                "LOUPDFT_GTO_LDF_RDOM", "LOUPDFT_GTO_LDF_PCUT", "LOUPDFT_COSX_THR",
                "LOUPDFT_COSX_HYBRID_THR", "LOUPDFT_COSX_BLOCK", "LOUPDFT_GTO_UNPACK_MB",
                "LOUPDFT_GTO_RAW_CMAX", "LOUPDFT_GTO_OCHUNK", "LOUPDFT_GTO_STAGE", "LOUPDFT_GTO_BLOCK")):
            return None
        return self._purpose

    def build(self):
        self._build()
        return self

    def _build(self, guess_pool=None, initial_factor=None):
        from pyscf import df, dft

        from .gto import DensityFit
        t0 = time.perf_counter()
        mol = self.mol
        aux = self.auxbasis
        if aux == "etb":
            aux = df.aug_etb(mol)
        self.auxmol = _make_auxmol(mol, aux)
        self.grids = dft.gen_grid.Grids(mol)
        self.grids.level = self.grid_level
        self.coarse_grids = None
        if self.kind is not None and self.coarse_grid_level is not None and self.coarse_grid_level < self.grid_level:
            self.coarse_grids = dft.gen_grid.Grids(mol)
            self.coarse_grids.level = self.coarse_grid_level

        fm, km = self._methods
        distributed = len(self.gpus) > 1
        overlap = distributed or mol.nao >= 200

        guess = fine = None

        def build_grids():
            if fine is not None:
                # The coarse Becke partition is also quadratic in atom count.
                # Prepare its permutation concurrently, then use the fit's GPUs.
                return _build_distributed_grid(self.coarse_grids, max(1, len(self.gpus)))
            for grid in (self.grids, self.coarse_grids):
                if grid is not None:
                    if overlap:
                        _build_distributed_grid(grid)
                    else:
                        grid.build()

        def one_electron():
            s = mol.intor_symmetric("int1e_ovlp")
            h = mol.intor_symmetric("int1e_kin") + mol.intor_symmetric("int1e_nuc")
            if mol.has_ecp():
                h += mol.intor_symmetric("ECPscalar")
            return (np.ascontiguousarray(s), np.ascontiguousarray(h)) if distributed else (s, h)

        def build_fit(start_workers=None):
            return DensityFit(mol, self.auxmol, fit_method=fm, ldf_rdom=self.ldf_rdom,
                              ldf_pcut=self.ldf_pcut, gpus=self.gpus, _profile=self._auto_profile(),
                              _prepare_giao=self._purpose == "nmr", _prepare_core=device_core and len(self.gpus) >= 3,
                              _start_workers=start_workers)

        # The CPU normally hides the one-electron terms behind DF and magnetic JK.
        # With enough ranks the field derivative instead outlasts the GPU work.
        self._prepared_fields = None
        default_core = "1" if len(self.gpus) >= 4 and mol.nao >= 512 else "0"
        device_core = (overlap and self._purpose == "nmr" and fm != "local"
                       and os.environ.get("LOUPDFT_GTO_CORE_GIAO", default_core) != "0"
                       and _point_giao(mol))
        int1e = 0.0
        first_plan = None
        if overlap:
            # Keep device ownership here. Charge only exposed host work to the
            # additive breakdown, even if the fit finishes before the grids.
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(1) as pool:
                grid = core = None

                def start_workers():
                    nonlocal guess, fine, grid, core
                    if guess_pool is not None:
                        guess = guess_pool.submit(initial_factor)
                        # Reuse this worker for the grid needed only at the first switch.
                        if self.coarse_grids is not None:
                            fine = guess_pool.submit(_build_distributed_grid, self.grids, max(1, len(self.gpus)))
                    grid = pool.submit(build_grids)
                    if not device_core:
                        core = pool.submit(one_electron)

                t1 = time.perf_counter()
                self.fit = build_fit(start_workers)
                wait = time.perf_counter()
                first_plan = grid.result()
                t1 += time.perf_counter() - wait
                wait = time.perf_counter()
                if core is not None:
                    self.s, self.h = core.result()
                elif self.fit.fit_method == "dense":
                    matrices = self.fit._core_giao()
                    # Keep S and H without pinning the six response matrices
                    # for the lifetime of a returned mean field.
                    self.s, self.h = matrices[:2].copy()
                    self._prepared_fields = matrices[5:], matrices[2:5]
                else:
                    self.s, self.h = one_electron()
                int1e = time.perf_counter() - wait
        else:
            build_grids()
            t1 = time.perf_counter()
            self.fit = build_fit()
        self.fit_method = self.fit.fit_method
        if self.k_local and (self.fit.direct or self.fit.b_device_cols < self.fit.naux):
            raise ValueError("k_local requires B stored entirely on the device")
        self.k_method = "cosx" if km == "cosx" or self.fit.auto_reason else None
        if self.fit.auto_reason:
            import warnings
            warnings.warn(f"NativeRKS selected {self.fit_method} + COSX ({self.fit.auto_reason}); "
                          "use fit_method='dense', k_method='df' for dense DF", stacklevel=2)
        self._on_grid = None
        if self.kind is not None:
            self._use_grid(self.coarse_grids or self.grids, first_plan)
        t2 = time.perf_counter()
        if not overlap:
            self.s, self.h = one_electron()
        t3 = time.perf_counter()
        self._on_cosx_grid = None
        self.coarse_cosx_grids = None
        if self.k_method == "cosx" and self.hyb != 0:
            self.cosx_grids = dft.gen_grid.Grids(mol)
            if self.cosx_grid_level == "tuned":
                # Pruned intermediate per-element COSX grid (H/He (20,50), heavy (25,194), nwchem_prune):
                # ~1.7x fewer points than PySCF level=1. Measured errors: PLAN.md §14.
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
        self.timings.update(grid=t1 - t0, df_build=t2 - t1 - int1e, int1e=t3 - t2 + int1e)
        return guess, fine

    def _use_grid(self, g, plan=None):
        if self._on_grid is not g:
            if plan is not None:
                self.fit._finish_grid(g, plan, install=True)
            else:
                self.fit.set_grid(g.coords, g.weights)
            self._on_grid = g

    def _use_cosx_grid(self, g):
        if self._on_cosx_grid is not g:
            self.fit.set_snk_grid(g.coords, g.weights, s_exact=self.s)
            self._on_cosx_grid = g

    def get_veff(self, mo_coeff, mo_occ):
        """(V_eff, E_two-electron + E_xc) of the occupied orbitals."""
        return self._veff_factor(mo_coeff[:, mo_occ > 0] * np.sqrt(mo_occ[mo_occ > 0]))

    @staticmethod
    def _guess_factor(dm):
        w, u = np.linalg.eigh(dm)
        keep = w > 1e-12 * w.max()
        return u[:, keep] * np.sqrt(w[keep])

    def get_veff_dm(self, dm):
        """(V_eff, E_two-electron + E_xc) of a positive semidefinite density matrix (a guess)."""
        return self._veff_factor(self._guess_factor(dm))

    def _veff_factor(self, co):
        """(V_eff, E_two-electron + E_xc) of D = co co^T."""
        dm = co @ co.T
        # Only dense exchange can carry J on its pass over the host part of B.
        deferred = (len(self.gpus) < 2 and self.hyb != 0 and self.k_method != "cosx"
                    and self.fit.fit_method == "dense")
        if deferred:
            self.fit.defer_j(dm)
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
        if self.hyb != 0:
            tk = time.perf_counter()
            k = self._k_of(co)
            self.timings["k_time"] = self.timings.get("k_time", 0.0) + (time.perf_counter() - tk)
            if deferred:
                j = self.fit.take_j()
        veff = j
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
                vxc += self._vref[0]
            veff += vxc
            e += exc
            self.nelec_grid = nel
        if self.neural_xc_hook is not None:
            e_nl, v_nl = self.neural_xc_hook(dm, self._on_grid)
            veff += v_nl
            e += e_nl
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
            # Form both halves of the density update before applying the one-sided
            # quadrature. M[d,mid] + M[d,mid]^T is not sym(M[d,mid] + M[mid,d]).
            mid = cr + 0.5 * d
            self.fit.set_k_single(True)
            try:
                k = kref + self.fit.get_k_snk_factors(d, mid, update=True)
            finally:
                self.fit.set_k_single(False)
            return k
        if self.k_local:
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
        if self.fit.fit_method == "dense" and not self.fit.direct:
            return kref + self.fit._exchange_delta(d)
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

    def _commutator(self, f, co, dm):
        if len(self.gpus) < 2:
            return f @ dm @ self.s - self.s @ dm @ f
        if self.mol.nao >= 200 and co.shape[1]:
            return self.fit._scf_residual(f, self.s, co)
        # D = 2 Co Co^T. Keep both sides of F explicit: incremental exchange
        # and user-supplied XC contributions need not be exactly symmetric.
        sc = self.s @ co
        return 2.0 * ((f @ co) @ sc.T - sc @ (co.T @ f))

    def _resident_kernel(self, initial, occ, nocc, fine):
        """One upload of H, S and the guess; only scalars until the final canonical orbitals."""
        from ctypes import byref, c_double

        from ._lib import check, lib
        from .gto import _ptr

        api, handle = lib(), self.fit._h
        n = self.mol.nao
        if initial.shape[0] != n:
            raise ValueError("initial density does not match the AO basis")
        initial = np.asfortranarray(initial, float)
        eps = np.empty(n)
        coeff = np.empty((n, n), order="F")
        k_time = c_double()
        metrics = np.empty(4)
        kind = -1 if self.kind is None else self.fit._KINDS[self.kind]
        full, single, reference, incremental = range(4)
        mode = full if self.single_switch is None else single
        coarse = self._on_grid is not None and self._on_grid is not self.grids
        tol = np.array([self.conv_tol, self.conv_tol_grad, self.coarse_switch if coarse else 0.0,
                        self.single_switch or 0.0], float)
        self.converged = False
        self.coarse_cycles = self.single_cycles = 0
        check(api.ldft_gto_scf_begin(
            handle, nocc, min(self.diis_space, self.max_cycle), kind, c_double(self.x_scale), c_double(self.c_scale),
            c_double(self.hyb), int(self.k_method == "cosx"), c_double(self.mol.energy_nuc()), _ptr(tol),
            _ptr(self.h), _ptr(self.s), _ptr(initial), initial.shape[1], int(mode == single)))
        outputs = (None, None, None)
        try:
            for it in range(1, self.max_cycle + 1):
                check(api.ldft_gto_scf_evaluate(handle, mode, int(coarse), _ptr(metrics)))
                if self.verbose:
                    print(f"SCF {it:3d} E {metrics[0]:.12f} |[F,D]| {metrics[1]:.2e}", flush=True)
                decision = int(metrics[3])
                if decision & 4:
                    self.converged = True
                    break
                if decision & 1:
                    self._use_grid(self.grids, fine.result() if fine is not None else None)
                    if self.k_method == "cosx":
                        self._use_cosx_grid(self.cosx_grids)
                    self.coarse_cycles, coarse = it, False
                if decision & 2:
                    self.single_cycles, mode = it, reference
                if decision:
                    # Rebuild at the same density. Do not accept convergence on a switch.
                    check(api.ldft_gto_scf_evaluate(handle, mode, int(coarse), _ptr(metrics)))
                    if mode == reference:
                        mode = incremental
                if it < self.max_cycle:
                    damping = self.damping if it <= self.damp_cycles and self.damping > 0 else 0.0
                    check(api.ldft_gto_scf_advance(handle, int(bool(decision)), int(it >= self.diis_start),
                                                   c_double(damping), c_double(self.level_shift)))
            outputs = (_ptr(eps), _ptr(coeff), byref(k_time))
        finally:
            # Release the separate DIIS arena even if host grid construction failed.
            check(api.ldft_gto_scf_end(handle, *outputs))
        self.e_tot = metrics[0]
        self.mo_energy, self.mo_coeff, self.mo_occ = eps, coeff, occ
        if self.kind is not None:
            self.nelec_grid = metrics[2]
        self.timings["k_time"] = k_time.value
        self.cycles = it
        return self.e_tot

    def kernel(self, dm0=None):
        from pyscf import scf
        mol = self.mol

        def initial_factor():
            if dm0 is not None:
                return self._guess_factor(dm0)
            x = _project_minao(mol) if mol.nao >= 200 else None
            if x is None:
                dm = scf.hf.init_guess_by_minao(mol)
                coeff, occ = getattr(dm, "mo_coeff", None), getattr(dm, "mo_occ", None)
                if coeff is None or occ is None or coeff.ndim != 2 or occ.ndim != 1:
                    return self._guess_factor(dm)
                mask = occ > 0
                if not 0 < np.count_nonzero(mask) < mol.nao:
                    return self._guess_factor(dm)
                x = coeff[:, mask] * np.sqrt(occ[mask])
            # Apply the density's rank cut on the smaller Gram matrix.
            e, u = np.linalg.eigh(x.T @ x)
            keep = e > 1e-12 * e[-1]
            return x if keep.all() else x @ u[:, keep]

        if not hasattr(self, "fit") and mol.nao >= 200:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(1) as pool:
                if type(self) is NativeRKS and self.neural_xc_hook is None:
                    guess, fine = self._build(pool, initial_factor)
                else:
                    guess = pool.submit(initial_factor)
                    self.build()
                    fine = None
                t0 = time.perf_counter()
                initial = guess.result()
                del guess
                energy = self._iterate(initial, t0, fine)
                # A cycle limit can end the solve before the switch. Still
                # finish the public grids and propagate any construction error.
                if fine is not None and self._on_grid is not self.grids:
                    plan = fine.result()
                    if plan is not None:
                        self.fit._finish_grid(self.grids, plan, install=False)
                return energy
        if not hasattr(self, "fit"):
            self.build()
        t0 = time.perf_counter()
        return self._iterate(initial_factor(), t0, None)

    def _iterate(self, initial, t0, fine):
        mol = self.mol
        large_distributed = len(self.gpus) > 1 and mol.nao >= 200
        nocc = mol.nelectron // 2
        occ = np.zeros(mol.nao)
        occ[:nocc] = 2.0
        # A Python XC hook explicitly requests the full density each cycle. Respect
        # that contract and an explicit request for host diagonalization.
        resident = os.environ.get("LOUPDFT_GTO_RESIDENT_SCF", "1")
        self.resident_scf = (resident != "0" and nocc > 0 and self.neural_xc_hook is None
                             and not self.k_local and self.fit._in_core_df
                             and os.environ.get("LOUPDFT_GTO_GPU_EIGH", "1") != "0")
        if self.resident_scf:
            energy = self._resident_kernel(initial, occ, nocc, fine)
            self.timings["scf"] = time.perf_counter() - t0
            return energy
        single = self.single_switch is not None
        self._kref, self._kref_pending = None, False
        self._vref, self._vref_pending = None, False
        self._j_mode = 3 if single and self.fit.fit_method == "local" else 0
        self.fit.set_k_single(single)
        # Match the resident path's initial Fock precision.
        e, c = self._diag(self.h + self._veff_factor(initial)[0])
        del initial
        enuc = mol.energy_nuc()
        diis_f, diis_e = [], []
        history = min(self.diis_space, self.max_cycle)
        gram = np.empty((history, history))
        e_old = None
        self.converged = False
        self.coarse_cycles = 0
        self.single_cycles = 0
        f_old = None
        for it in range(1, self.max_cycle + 1):
            veff, e2 = self.get_veff(c, occ)
            f = self.h + veff
            co = c[:, :nocc]
            dm = 2.0 * co @ co.T
            e_tot = np.einsum("ij,ji->", dm, self.h) + e2 + enuc
            err = self._commutator(f, co, dm)
            errn = np.abs(err).max()
            if self.verbose:
                print(f"SCF {it:3d} E {e_tot:.12f} |[F,D]| {errn:.2e}", flush=True)
            to_grid = self._on_grid is not None and self._on_grid is not self.grids and errn < self.coarse_switch
            to_double = single and errn < self.single_switch and not (
                self._on_grid is not None and self._on_grid is not self.grids)
            if to_grid or to_double:
                # to the target grid / double-precision K: rebuild this Fock matrix, restart DIIS
                if to_grid:
                    self._use_grid(self.grids, fine.result() if fine is not None else None)
                    if self.k_method == "cosx" and self.hyb != 0:
                        self._use_cosx_grid(self.cosx_grids)
                    self.coarse_cycles = it
                if to_double or (single and errn < self.single_switch):
                    single = False
                    self.fit.set_k_single(False)
                    self.single_cycles = it
                    self._kref_pending = self.hyb != 0
                    self._vref_pending = self.kind is not None
                    if self.fit.fit_method == "local":
                        self._j_mode = 1
                diis_f, diis_e = [], []
                veff, e2 = self.get_veff(c, occ)
                f = self.h + veff
                e_tot = np.einsum("ij,ji->", dm, self.h) + e2 + enuc
                err = self._commutator(f, co, dm)
                errn = np.abs(err).max()
                e_old = None
            elif (not single and (self._on_grid is self.grids or self._on_grid is None)
                  and e_old is not None and abs(e_tot - e_old) < self.conv_tol and errn < self.conv_tol_grad):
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
                gram[:-1, :-1] = gram[1:, 1:]
            # Only the newest residual is new. A restart overwrites the active
            # leading triangle, also when diis_start delays the first extrapolation.
            last = len(diis_e) - 1
            for j, prev in enumerate(diis_e):
                gram[last, j] = gram[j, last] = np.einsum("ij,ij->", err, prev)
            nd = len(diis_f) if it >= self.diis_start else 1
            b = -np.ones((nd + 1, nd + 1))
            b[nd, nd] = 0.0
            b[:nd, :nd] = gram[last + 1 - nd:last + 1, last + 1 - nd:last + 1]
            rhs = np.zeros(nd + 1)
            rhs[nd] = -1.0
            try:
                x = np.linalg.solve(b, rhs)[:nd]
                if large_distributed:
                    # Fock matrices are contiguous. Accumulate into a fresh output,
                    # never into the retained history or the damping reference.
                    from scipy.linalg.blas import daxpy
                    f = np.multiply(x[0], diis_f[-nd], order="C")
                    out = f.ravel()
                    for j in range(1, nd):
                        daxpy(diis_f[j - nd].ravel(), out, a=x[j])
                else:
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
