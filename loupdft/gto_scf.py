"""Closed-shell Kohn-Sham SCF on the native Gaussian engine (PLAN.md section 14, stage 4).

J, K and V_xc on the GPU (loupdft.gto.DensityFit); the one-electron integrals, ECPs, the grid and the
starting guess from PySCF on the host. Resident SCF keeps the iteration matrices, DIIS history
and orbital solves on device; the host handles scalar decisions and grid replacement."""

import os
import time
from functools import lru_cache

import numpy as np

# name: (grid kind, exchange scale, correlation scale, exact-exchange fraction)
# "c-" prefix enables Dobson (1993) / Maximoff-Scuseria (2004) current-density response in GIAO NMR.
FUNCTIONALS = {
    "hf": (None, 0.0, 0.0, 1.0),
    "lda": ("lda", 1.0, 1.0, 0.0),
    "lda,pw_mod": ("lda", 1.0, 1.0, 0.0),
    "pbe": ("pbe", 1.0, 1.0, 0.0),
    "pbe,pbe": ("pbe", 1.0, 1.0, 0.0),
    "pbe0": ("pbe", 0.75, 1.0, 0.25),
    "r2scan": ("r2scan", 1.0, 1.0, 0.0),
    "c-r2scan": ("r2scan", 1.0, 1.0, 0.0),
    "r2scan0": ("r2scan", 0.75, 1.0, 0.25),
    "c-r2scan0": ("r2scan", 0.75, 1.0, 0.25),
    "r2scan50": ("r2scan", 0.50, 1.0, 0.50),
    "c-r2scan50": ("r2scan", 0.50, 1.0, 0.50),
}


def _build_distributed_grid(grid, ranks=0):
    """Match PySCF's stable box ordering, including ties and the trailing padding.

    With ranks, prepare the spatial split on the host worker. The owning
    thread completes the Becke weights on those devices at the grid switch.
    """
    from pyscf.dft import gen_grid

    # Only replace the default PySCF host ordering. Subclasses and custom
    # partition builders can own their permutation, padding and extra arrays.
    if not hasattr(grid, "_select_grids") or (not ranks and (
            type(grid) is not gen_grid.Grids or grid.atom_grid or
            any(name in vars(grid) for name in (
                "build", "gen_atomic_grids", "get_partition", "_select_grids", "_add_padding",
                "radi_method", "prune", "atomic_radii", "radii_adjust", "becke_scheme")))):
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
def _minao_atom(symbol, *, trailing=False):
    """Only immutable, element-specific ANO data; never cache a molecule or a projection."""
    from pyscf import gto
    from pyscf.scf import atom_hf

    # As in pyscf.scf.hf.init_guess_by_minao, use ANOs, not the MINAO alias.
    # Parsing the full table for each atom type holds the GIL during DF setup.
    ano = gto.basis.load("ano", symbol)
    shells, weights = [], []
    for l in range(4):
        filled, frac = atom_hf.frac_occ(symbol, l)
        # The full PySCF projection includes one more column even for closed shells.
        n = filled + int(trailing or frac > 0)
        if not n:
            continue
        if l >= len(ano) or ano[l][0] != l or len(ano[l][1]) <= n:
            return None
        shells.append((l, *(tuple(p[:n + 1]) for p in ano[l][1:])))
        weights.extend(np.repeat(([2.] * filled + [frac])[:n], 2 * l + 1))
    return tuple(shells), tuple(weights)


def _minao_basis(mol, *, trailing=False):
    """Cache by element, but key the temporary molecule by full labels (e.g. H1, H2)."""
    # Leave ECP norm restoration, ghosts and super-heavy atoms to PySCF.
    charges = mol.atom_charges()
    if mol.has_ecp() or mol.cart or np.any((charges < 1) | (charges > 96)):
        return None

    basis, occ = {}, {}
    for i in range(mol.natm):
        label = mol.atom_symbol(i)
        if label in basis:
            continue
        atom = _minao_atom(mol.atom_pure_symbol(i), trailing=trailing)
        if atom is None:
            return None
        basis[label], occ[label] = atom
    return basis, np.concatenate([occ[mol.atom_symbol(i)] for i in range(mol.natm)])


def _minao_density(mol):
    """PySCF's full MINAO density, reusing only immutable atomic ANO tables."""
    from pyscf import gto, lib
    from pyscf.scf import addons, hf

    # A local ANO file takes precedence over PySCF's packaged basis. Never
    # substitute library data for custom molecules or nuclear models.
    if (type(mol) is not gto.Mole or os.path.isfile("ano")
            or np.any(mol._atm[:, gto.mole.NUC_MOD_OF] != gto.mole.NUC_POINT)):
        return hf.init_guess_by_minao(mol)
    data = _minao_basis(mol, trailing=True)
    if data is None:
        return hf.init_guess_by_minao(mol)
    basis, occ = data
    atoms = gto.Mole()
    atoms._atm, atoms._bas, atoms._env = atoms.make_env(mol._atom, basis, [])
    atoms._built = True
    # Preserve PySCF scf.hf.init_guess_by_minao's projection, overlap cutoff
    # and contraction order, including zero-occupation columns.
    mo = addons.project_mo_nr2nr(atoms, np.eye(atoms.nao), mol)
    return lib.tag_array(lib.dot(mo * occ, mo.conj().T), mo_coeff=mo, mo_occ=occ)


def _project_minao(mol, overlap=None):
    """Return occupied MINAO factors, or None to use PySCF's general projection."""
    from pyscf import gto
    from pyscf.scf import hf
    from scipy.linalg import cho_factor, cho_solve

    data = _minao_basis(mol)
    if data is None:
        return None
    basis, weights = data
    if not 0 < weights.size < mol.nao:
        return None

    # S^-1 S_cross is equivalent to the spectral projection only if PySCF
    # would keep the entire overlap subspace. Never shift the actual solve.
    s = mol.intor_symmetric("int1e_ovlp") if overlap is None else overlap
    cutoff = max(1e-6, getattr(hf, "overlap_zero_eigenvalue_threshold", 1e-6))
    if not _overlap_above(s, cutoff):
        return None
    atoms = gto.Mole()
    atoms._atm, atoms._bas, atoms._env = atoms.make_env(mol._atom, basis, [])
    atoms._built = True
    rhs = gto.intor_cross("int1e_ovlp", mol, atoms)
    # The SCF may be reading the same matrix on another thread.
    x = cho_solve(cho_factor(s, lower=True, overwrite_a=overlap is None), rhs, overwrite_b=True)
    x *= np.sqrt(weights)
    return x


def _point_giao(mol):
    from pyscf.gto import mole

    return (not mol.has_ecp() and np.all(mol._atm[:, mole.NUC_MOD_OF] == mole.NUC_POINT)
            and np.all(mol.atom_charges() > 0) and mol._bas[:, mole.ANG_OF].max() <= 3
            and not mol._env[mole.PTR_COMMON_ORIG:mole.PTR_COMMON_ORIG + 3].any())


class NativeRKS:
    """mol: a PySCF Mole (basis, ECPs); auxbasis: the fitting set (name or dict); grid_level: PySCF's Becke
    grid level. After kernel(): e_tot, mo_coeff, mo_energy, mo_occ, converged (NumPy arrays).
    lagged_hooks=True refreshes solvent/embedding intermittently on resident RKS. hook_tol is the
    maximum potential change (Ha), not a relaxation of the SCF energy or commutator criteria.
    hook_updates counts resident hook evaluations, including the initial and final densities."""

    _unrestricted = False

    def __init__(self, mol, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3, conv_tol=1e-10,
                 max_cycle=100, verbose=False, conv_tol_grad=None, coarse_grid_level=None, coarse_switch=1e-4,
                 single_switch=None, level_shift=0.0, damping=0.0, damp_cycles=0, diis_space=8, diis_start=1,
                 k_local=None, k_method=None, cosx_grid_level=None, fit_method=None, ldf_rdom=None, ldf_pcut=None,
                 neural_xc_hook=None, solvent=None, embedding=None, *, gpus=None, lagged_hooks=False,
                 hook_tol=1e-5):
        from .gto_mgpu import parse_gpus
        self.gpus = parse_gpus(gpus)
        key = xc.lower().replace(" ", "")
        if key not in FUNCTIONALS:
            raise NotImplementedError(f"functional {xc} (native: {', '.join(FUNCTIONALS)})")
        if mol.spin != 0 and not self._unrestricted:
            raise NotImplementedError("closed-shell molecules only")
        self.mol, self.xc = mol, key
        self.kind, self.x_scale, self.c_scale, self.hyb = FUNCTIONALS[key]
        self.current_response = key.startswith("c-")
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
        # optional duck-typed implicit solvent and explicit/polarizable embedding objects
        self.solvent = solvent
        self.embedding = embedding
        self.lagged_hooks, self.hook_tol = bool(lagged_hooks), float(hook_tol)
        if self.lagged_hooks and not 0 < self.hook_tol < np.inf:
            raise ValueError("hook_tol must be finite and positive")
        self.hook_updates = 0
        self.grad_mm = None
        # after the single phase: K = K(C_r) (double, once) + single-precision K of the change (see _k_of)
        self._kref = None
        self._kref_pending = False
        self._vref = None  # likewise V_xc: (V_ref, X_ref); the grid keeps the reference potential and density
        self._vref_pending = False
        self._j_mode = 0
        self.converged = False
        self.timings = {}

    def _plain_rks(self):
        # Python callbacks need the density each cycle; bind() may also consume the fine grid.
        return (type(self) is NativeRKS and self.neural_xc_hook is None
                and self.solvent is None and self.embedding is None)

    def _lagged(self):
        return (self.lagged_hooks and type(self) is NativeRKS and self.neural_xc_hook is None
                and (self.solvent is not None or self.embedding is not None))

    def _add_hooks(self, dm, is_final, *potentials):
        """The droplet PCM reads the multipoles produced by the embedding at this density."""
        e = 0.0
        for hook in (self.embedding, self.solvent):
            if hook is not None:
                eh, vh = hook.energy_vmat(dm, is_final=is_final)
                e += float(eh)
                for v in potentials:
                    v += vh
        return e

    def _hook_energy_vmat(self, dm, is_final=False):
        v = np.zeros_like(dm)
        return self._add_hooks(dm, is_final, v), v

    def _polarizer_convergence(self):
        self.freeze_cycle = None
        pol = getattr(self.embedding, "polarizer", None)
        if pol is None or getattr(self.embedding, "_frozen", False):
            return False, self.conv_tol
        can_freeze = (getattr(self.embedding, "freeze_polarizer", False)
                      and getattr(pol, "mode", "physical") == "physical")
        return can_freeze, max(self.conv_tol, float(getattr(pol, "recommended_conv_tol_ha", 0.0)))

    def _auto_profile(self):
        # No extrapolation to other engines, functionals, bases, grid/screening settings
        # or non-default fit parameters. Also recognise PySCF/BSE per-element basis dicts.
        if (not self._plain_rks() or self._methods != ("auto", "auto") or self.k_local or len(self.gpus) > 1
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

    def _build(self, guess_pool=None, initial_factor=None, s_initial=None):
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
                    _build_distributed_grid(grid)

        s_job = None

        def one_electron():
            s = s_initial if s_job is None else s_job.result()
            if s is None:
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
                    nonlocal guess, fine, grid, core, s_job
                    if guess_pool is not None:
                        # Both host paths need S. Queue it ahead of MINAO so the
                        # core worker can take it without waiting for projection.
                        if not device_core and s_initial is None:
                            s_job = guess_pool.submit(mol.intor_symmetric, "int1e_ovlp")
                            guess = guess_pool.submit(lambda: initial_factor(s_job.result()))
                        else:
                            guess = guess_pool.submit(initial_factor, s_initial)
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
        if self.solvent is not None:
            self.solvent.bind(self)
        if self.embedding is not None:
            self.embedding.bind(self)
        self.timings.update(grid=t1 - t0, df_build=t2 - t1 - int1e, int1e=t3 - t2 + int1e)
        return guess, fine

    def update_embedding(self, embedding):
        """Replace the embedding object and rebind without rebuilding DF tensors or XC grids."""
        self.embedding = embedding
        self.converged = False
        self.grad_mm = None
        if self.embedding is not None and hasattr(self, "fit"):
            self.embedding.bind(self)
        return self

    def update_solvent(self, solvent):
        """Replace the implicit solvent object and rebind without rebuilding DF tensors or XC grids."""
        self.solvent = solvent
        self.converged = False
        if self.solvent is not None and hasattr(self, "fit"):
            self.solvent.bind(self)
        return self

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

    def get_veff(self, mo_coeff, mo_occ, is_final=False):
        """(V_eff, E_two-electron + E_xc + E_solv/emb) of the occupied orbitals."""
        return self._veff_factor(mo_coeff[:, mo_occ > 0] * np.sqrt(mo_occ[mo_occ > 0]), is_final=is_final)

    @staticmethod
    def _guess_factor(dm):
        w, u = np.linalg.eigh(dm)
        keep = w > 1e-12 * w.max()
        return u[:, keep] * np.sqrt(w[keep])

    def get_veff_dm(self, dm, is_final=False):
        """(V_eff, E_two-electron + E_xc + E_solv/emb) of a positive semidefinite density matrix (a guess)."""
        return self._veff_factor(self._guess_factor(dm), is_final=is_final)

    def _veff_factor(self, co, is_final=False):
        """(V_eff, E_two-electron + E_xc + E_solv/emb) of D = co co^T."""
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
        if self.embedding is not None or self.solvent is not None:
            e += self._add_hooks(dm, is_final, veff)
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
        """Resident iteration with optional intermittent host solvent/embedding refreshes."""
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
        lagged = self._lagged()
        can_freeze, freeze_tol = self._polarizer_convergence()
        freeze_grad = max(self.conv_tol_grad, 1e-5)
        freeze_energy = None
        h, v_ext, seen = self.h, None, None
        if lagged:
            v_ext = self._hook_energy_vmat(initial @ initial.T)[1]
            h = np.asfortranarray(self.h + v_ext)
            self.hook_updates, c_occ = 1, np.empty((n, nocc), order="F")

        def weighted():
            # Energy-weighted density C (C^T F C) C^T of the evaluated orbitals, for embeddings that respond to it
            c, fc = (np.empty((n, nocc), order="F") for _ in range(2))
            check(api.ldft_gto_scf_occupied(handle, _ptr(c)))
            check(api.ldft_gto_scf_occupied_fock(handle, _ptr(fc)))
            m = c.T @ fc
            self.embedding.set_energy_weighted(c @ (0.5 * (m + m.T)) @ c.T)

        wants_w = lagged and hasattr(self.embedding, "set_energy_weighted")
        # Embeddings with a cheap, strongly coupled response follow every density: the SCF then sees one consistent
        # functional instead of a potential that jumps
        each = wants_w and bool(getattr(self.embedding, "follow_each_cycle", False))
        wants_c = lagged and hasattr(self.embedding, "set_occupied")   # C with D = 2 C C^T of the next hook call

        def hooks_now(is_final=False):
            check(api.ldft_gto_scf_occupied(handle, _ptr(c_occ)))
            self.hook_updates += 1
            if wants_c:
                self.embedding.set_occupied(c_occ)
            dm = 2.0 * (c_occ @ c_occ.T)
            e, v = self._hook_energy_vmat(dm, is_final=is_final)
            return e - float(np.einsum("ij,ij->", dm, v)), v

        def use(v):
            nonlocal v_ext
            v_ext = v
            check(api.ldft_gto_scf_set_core(handle, _ptr(np.asfortranarray(self.h + v))))

        def tight_evaluation(weights=wants_w):
            # Rebuild at this density with tight PCM and full-precision J/K/XC. Replace
            # Tr(D V) in the native energy with the physical hook energy at the same D.
            if weights:
                weighted()
            correction, v = hooks_now(is_final=True)
            change = np.max(np.abs(v - v_ext))
            use(v)
            check(api.ldft_gto_scf_evaluate(handle, full, 0, _ptr(metrics)))
            return metrics[0] + correction, change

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
            _ptr(h), _ptr(self.s), _ptr(initial), initial.shape[1], int(mode == single)))
        outputs = (None, None, None)
        try:
            for it in range(1, self.max_cycle + 1):
                check(api.ldft_gto_scf_evaluate(handle, mode, int(coarse), _ptr(metrics)))
                if self.verbose:
                    print(f"SCF {it:3d} E {metrics[0]:.12f} |[F,D]| {metrics[1]:.2e}", flush=True)
                decision = int(metrics[3])
                if each and mode != single and not coarse and metrics[1] < self.conv_tol_grad:
                    # The energy contains the linear term of a moving potential; the residual and the checks of the
                    # potential below decide instead
                    decision |= 4
                if can_freeze:
                    # Only near the noise floor, refresh on consecutive fine-grid densities.
                    # Neither the lagged residual nor the native linear energy measures
                    # convergence of the physical polarizer. Never exit on the freeze step.
                    if not coarse and mode != single and metrics[1] < freeze_grad:
                        energy, _ = tight_evaluation()
                        if (freeze_energy is not None and abs(energy - freeze_energy) < freeze_tol
                                and metrics[1] < freeze_grad):
                            if self.embedding.freeze():
                                self.freeze_cycle = it
                            can_freeze = False
                        freeze_energy = energy
                        decision, seen, mode = 0, metrics[1], full
                    else:
                        freeze_energy = None
                cap = lagged and it == self.max_cycle
                if decision & 1 or (cap and coarse):
                    self._use_grid(self.grids, fine.result() if fine is not None else None)
                    if self.k_method == "cosx":
                        self._use_cosx_grid(self.cosx_grids)
                    self.coarse_cycles, coarse = it, False
                if lagged and (decision & 4 or cap):
                    # A small delta V alone need not imply a small commutator. Check
                    # both the candidate and the orbitals we will actually return.
                    energy, change = tight_evaluation()
                    ready = bool(decision & 4) and change < self.hook_tol and metrics[1] < self.conv_tol_grad
                    if ready or cap:
                        check(api.ldft_gto_scf_canonicalize(handle))
                        final_energy, change = tight_evaluation(weights=False)  # F C is gone, the density the same
                        self.converged = bool(ready and change < self.hook_tol and metrics[1] < self.conv_tol_grad
                                              and abs(final_energy - energy) < self.conv_tol)
                        if self.converged or cap:
                            break
                    # Mix the refreshed residual, not the one for the lagged Hamiltonian.
                    decision, seen, mode = 0, metrics[1], full
                elif decision & 4:
                    self.converged = True
                    break
                if decision & 2:
                    self.single_cycles, mode = it, reference
                if decision:
                    # Rebuild at the same density. Do not accept convergence on a switch.
                    check(api.ldft_gto_scf_evaluate(handle, mode, int(coarse), _ptr(metrics)))
                    if mode == reference:
                        mode = incremental
                if it < self.max_cycle:
                    refresh = (lagged and seen is not None
                               and bool(0.1 * seen > metrics[1] > 10.0 * self.conv_tol_grad))
                    if seen is None or refresh:
                        seen = metrics[1]
                    if wants_w and (refresh or each):
                        weighted()
                    damping = self.damping if it <= self.damp_cycles and self.damping > 0 else 0.0
                    check(api.ldft_gto_scf_advance(handle, int(bool(decision)), int(it >= self.diis_start),
                                                   c_double(damping), c_double(self.level_shift)))
                    if refresh or each:
                        if each:
                            self.embedding.full_refresh = refresh
                        use(hooks_now()[1])  # the orbitals of the next evaluation: no extra Fock build
            outputs = (_ptr(eps), _ptr(coeff), byref(k_time))
        finally:
            # Release the separate DIIS arena even if host grid construction failed.
            check(api.ldft_gto_scf_end(handle, *outputs))
        self.e_tot = final_energy if lagged else metrics[0]
        self.mo_energy, self.mo_coeff, self.mo_occ = eps, coeff, occ
        if self.kind is not None:
            self.nelec_grid = metrics[2]
        self.timings["k_time"] = k_time.value
        self.cycles = it
        return self.e_tot

    def kernel(self, dm0=None):
        return self._run_rks(dm0)

    def _run_rks(self, dm0, s_initial=None):
        from pyscf import scf
        mol = self.mol

        def initial_factor(s=None):
            if dm0 is not None:
                return self._guess_factor(dm0)
            x = _project_minao(mol, s) if mol.nao >= 200 else None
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
                if self._plain_rks() or (self._lagged() and self.solvent is None):
                    guess, fine = self._build(pool, initial_factor, s_initial)
                else:
                    guess = pool.submit(initial_factor, s_initial)
                    self.build()
                    fine = None
                del s_initial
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
        # Re-evaluate on every solve: update_embedding/update_solvent reuse the fit.
        self.hook_updates = 0
        resident = os.environ.get("LOUPDFT_GTO_RESIDENT_SCF", "1")
        self.resident_scf = (resident != "0" and nocc > 0 and (self._plain_rks() or self._lagged())
                             and not self.k_local and self.fit.fit_method == "dense" and not self.fit.direct
                             and os.environ.get("LOUPDFT_GTO_GPU_EIGH", "1") != "0")
        if self.resident_scf and not self.fit._in_core_df:
            # A host spill can consume the device budget previously left for the
            # separate DIIS arena. Keep the host driver if it no longer fits.
            from ctypes import byref, c_int
            from ._lib import check, lib

            fits = c_int()
            check(lib().ldft_gto_scf_fits(self.fit._h, nocc, min(self.diis_space, self.max_cycle),
                                          int(self.hyb != 0), int(self.kind is not None), byref(fits)))
            self.resident_scf = bool(fits.value)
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
        can_freeze, eff_conv_tol = self._polarizer_convergence()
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
                  and e_old is not None and abs(e_tot - e_old) < eff_conv_tol
                  and errn < (max(self.conv_tol_grad, 1e-5) if can_freeze else self.conv_tol_grad)):
                if can_freeze and self.embedding.freeze():
                    # the polarizer's noise floor: hold its multipoles and converge the rest to conv_tol
                    can_freeze, eff_conv_tol = False, self.conv_tol
                    self.freeze_cycle = it
                else:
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
        if self.solvent is not None or self.embedding is not None:
            veff, e2 = self.get_veff(c, occ, is_final=True)
            co = c[:, :nocc]
            dm = 2.0 * co @ co.T
            e_tot = np.einsum("ij,ji->", dm, self.h) + e2 + enuc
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

    def nuc_grad(self, return_mm=False):
        """Analytic dE/dR (natm, 3), Hartree / Bohr, of the converged state (loupdft.gto_grad)."""
        from .gto_grad import nuc_grad
        return nuc_grad(self, self.timings, return_mm=return_mm)

    def close(self):
        """Release GPU arenas (DensityFit, solvent, embedding) while keeping host SCF arrays intact."""
        fit = getattr(self, "fit", None)
        if fit is not None and hasattr(fit, "close"):
            fit.close()
        self.fit = None
        for attr in ("solvent", "embedding"):
            obj = getattr(self, attr, None)
            if obj is not None and hasattr(obj, "close"):
                obj.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class NativeUKS(NativeRKS):
    """Unrestricted (open-shell) Kohn-Sham SCF on the native Gaussian engine (HF, LDA, PBE, PBE0).

    Supports arbitrary mol.spin >= 0 (including 1-electron radicals with nb == 0), CDIIS on stacked
    (F_alpha, F_beta), warm-start dm0 = (dm_a0, dm_b0), implicit solvent / embedding hooks, analytic nuclear
    gradients, GIAO orbital NMR, and paramagnetic hyperfine / Curie pNMR.
    After kernel(): e_tot, mo_coeff (2, nao, nao), mo_energy (2, nao), mo_occ (2, nao), converged."""

    _unrestricted = True

    def __init__(self, mol, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3, conv_tol=1e-10,
                 max_cycle=100, verbose=False, conv_tol_grad=None, coarse_grid_level=None, coarse_switch=1e-4,
                 single_switch=None, level_shift=0.0, damping=0.0, damp_cycles=0, diis_space=8, diis_start=1,
                 k_local=None, k_method=None, cosx_grid_level=None, fit_method=None, ldf_rdom=None, ldf_pcut=None,
                 neural_xc_hook=None, solvent=None, embedding=None, *, gpus=None):
        super().__init__(mol, xc=xc, auxbasis=auxbasis, grid_level=grid_level, conv_tol=conv_tol,
                         max_cycle=max_cycle, verbose=verbose, conv_tol_grad=conv_tol_grad,
                         coarse_grid_level=coarse_grid_level, coarse_switch=coarse_switch,
                         single_switch=single_switch, level_shift=level_shift, damping=damping,
                         damp_cycles=damp_cycles, diis_space=diis_space, diis_start=diis_start,
                         k_local=k_local, k_method=k_method, cosx_grid_level=cosx_grid_level,
                         fit_method=fit_method, ldf_rdom=ldf_rdom, ldf_pcut=ldf_pcut,
                         neural_xc_hook=neural_xc_hook, solvent=solvent, embedding=embedding, gpus=gpus)
        if len(self.gpus) > 1:
            raise NotImplementedError("NativeUKS requires a single GPU")
        if self.neural_xc_hook is not None:
            raise NotImplementedError("NativeUKS does not support neural_xc_hook")
        na, nb = mol.nelec
        if na < 0 or nb < 0 or na + nb != mol.nelectron:
            raise ValueError(f"invalid electron counts nelec={mol.nelec} for nelectron={mol.nelectron}")

    def _dm_to_factor(self, dm_s):
        dm_s = np.asarray(dm_s, dtype=float)
        nao = self.mol.nao
        if dm_s.size == 0 or np.abs(dm_s).max() == 0.0:
            return np.zeros((nao, 0), dtype=float)
        w, u = np.linalg.eigh(0.5 * (dm_s + dm_s.T))
        wmax = float(w.max())
        if wmax <= 0.0:
            return np.zeros((nao, 0), dtype=float)
        keep = w > 1e-12 * wmax
        return u[:, keep] * np.sqrt(w[keep])

    def _k_of_spin(self, co):
        if co.shape[1] == 0:
            return np.zeros((self.mol.nao, self.mol.nao), dtype=float)
        if self.k_method == "cosx":
            return self.fit.get_k_snk_factors(co)
        if self.k_local:
            return self.fit.get_k_local(co, self.k_local)
        return self.fit.get_k_factors(co)

    def get_veff(self, mo_coeff, mo_occ, is_final=False):
        """((V_eff_a, V_eff_b), E_two-electron + E_xc + E_solv/emb) of spin-polarized orbitals."""
        ca_all, cb_all = mo_coeff[0], mo_coeff[1]
        oa, ob = mo_occ[0], mo_occ[1]
        ca = ca_all[:, oa > 0] * np.sqrt(oa[oa > 0])
        cb = cb_all[:, ob > 0] * np.sqrt(ob[ob > 0])
        return self._veff_factors_uks(ca, cb, is_final=is_final)

    def get_veff_dm(self, dm, is_final=False):
        """((V_eff_a, V_eff_b), E_2e + E_xc + E_solv/emb) of a spin-density pair (dm_a, dm_b)."""
        dm_a, dm_b = dm[0], dm[1]
        return self._veff_factors_uks(self._dm_to_factor(dm_a), self._dm_to_factor(dm_b), is_final=is_final)

    def _veff_factors_uks(self, ca, cb, is_final=False):
        """((V_eff_a, V_eff_b), E_2e + E_xc + E_solv/emb) of D_a = ca ca^T, D_b = cb cb^T."""
        nao = self.mol.nao
        dm_a = ca @ ca.T if ca.shape[1] > 0 else np.zeros((nao, nao), dtype=float)
        dm_b = cb @ cb.T if cb.shape[1] > 0 else np.zeros((nao, nao), dtype=float)
        dm_tot = dm_a + dm_b
        deferred = (self.hyb != 0 and self.k_method != "cosx"
                    and self.fit.fit_method == "dense" and ca.shape[1] > 0)
        if deferred:
            self.fit.defer_j(dm_tot)
        else:
            if self._j_mode:
                self.fit.set_j_mode(self._j_mode)
            try:
                j = self.fit.get_j(dm_tot)
            finally:
                if self._j_mode:
                    self.fit.set_j_mode(0)
            if self._j_mode == 1:
                self._j_mode = 2
        if self.hyb != 0:
            tk = time.perf_counter()
            ka = self._k_of_spin(ca)
            if deferred:
                j = self.fit.take_j()
            kb = self._k_of_spin(cb)
            self.timings["k_time"] = self.timings.get("k_time", 0.0) + (time.perf_counter() - tk)
        veff_a = j.copy()
        veff_b = j.copy()
        e = 0.5 * np.einsum("ij,ji->", dm_tot, j)
        if self.hyb != 0:
            veff_a -= self.hyb * ka
            veff_b -= self.hyb * kb
            e -= 0.5 * self.hyb * (np.einsum("ij,ji->", dm_a, ka) + np.einsum("ij,ji->", dm_b, kb))
        if self.kind is not None:
            if self.kind in ("lda", "pbe"):
                exc, nel_a, nel_b, vxc_a, vxc_b = self.fit.vxc_uks(ca, cb, self.kind, self.x_scale, self.c_scale)
                self.nelec_grid = (nel_a, nel_b)
            else:
                exc, nel_tot, vxc_a, vxc_b = self.fit.vxc_uks_rs(
                    None, None, self.kind, self.x_scale, self.c_scale, factors_a=ca, factors_b=cb, omega=0.0
                )
                self.nelec_grid = nel_tot
            veff_a += vxc_a
            veff_b += vxc_b
            e += exc
        if self.embedding is not None or self.solvent is not None:
            e += self._add_hooks(dm_tot, is_final, veff_a, veff_b)
        return (veff_a, veff_b), e

    def kernel(self, dm0=None):
        from pyscf import scf
        if not hasattr(self, "fit"):
            self.build()
        t0 = time.perf_counter()
        mol = self.mol
        nao = mol.nao
        na, nb = mol.nelec
        occ_a = np.zeros(nao)
        occ_b = np.zeros(nao)
        occ_a[:na] = 1.0
        occ_b[:nb] = 1.0
        occ = np.stack([occ_a, occ_b])
        if dm0 is None:
            dm0 = scf.uhf.init_guess_by_minao(mol)
        single = self.single_switch is not None
        self._kref, self._kref_pending = None, False
        self._vref, self._vref_pending = None, False
        self._j_mode = 3 if single and self.fit.fit_method == "local" else 0
        self.fit.set_k_single(single and (self.k_method == "cosx" or self.fit.fit_method == "local"))
        (va0, vb0), _ = self.get_veff_dm(dm0)
        ea, ca = self._diag(self.h + va0)
        eb, cb = self._diag(self.h + vb0)
        enuc = mol.energy_nuc()
        diis_fa, diis_fb, diis_ea, diis_eb = [], [], [], []
        e_old = None
        self.converged = False
        self.coarse_cycles = 0
        self.single_cycles = 0
        self.fit.set_k_single(single)
        can_freeze, eff_conv_tol = self._polarizer_convergence()
        fa_old = fb_old = None
        for it in range(1, self.max_cycle + 1):
            (va, vb), e2 = self.get_veff((ca, cb), occ)
            fa, fb = self.h + va, self.h + vb
            coa, cob = ca[:, :na], cb[:, :nb]
            dm_a = coa @ coa.T if na > 0 else np.zeros((nao, nao), dtype=float)
            dm_b = cob @ cob.T if nb > 0 else np.zeros((nao, nao), dtype=float)
            dm_tot = dm_a + dm_b
            e_tot = np.einsum("ij,ji->", dm_tot, self.h) + e2 + enuc
            err_a = fa @ dm_a @ self.s - self.s @ dm_a @ fa
            err_b = fb @ dm_b @ self.s - self.s @ dm_b @ fb
            errn = max(float(np.abs(err_a).max()), float(np.abs(err_b).max()))
            if self.verbose:
                print(f"UKS {it:3d} E {e_tot:.12f} |[F,D]| {errn:.2e}", flush=True)
            to_grid = self._on_grid is not None and self._on_grid is not self.grids and errn < self.coarse_switch
            to_double = single and errn < self.single_switch and not (
                self._on_grid is not None and self._on_grid is not self.grids)
            if to_grid or to_double:
                if to_grid:
                    self._use_grid(self.grids)
                    if self.k_method == "cosx" and self.hyb != 0:
                        self._use_cosx_grid(self.cosx_grids)
                    self.coarse_cycles = it
                if to_double or (single and errn < self.single_switch):
                    single = False
                    self.fit.set_k_single(False)
                    self.single_cycles = it
                    if self.fit.fit_method == "local":
                        self._j_mode = 1
                diis_fa, diis_fb, diis_ea, diis_eb = [], [], [], []
                (va, vb), e2 = self.get_veff((ca, cb), occ)
                fa, fb = self.h + va, self.h + vb
                e_tot = np.einsum("ij,ji->", dm_tot, self.h) + e2 + enuc
                err_a = fa @ dm_a @ self.s - self.s @ dm_a @ fa
                err_b = fb @ dm_b @ self.s - self.s @ dm_b @ fb
                errn = max(float(np.abs(err_a).max()), float(np.abs(err_b).max()))
                e_old = None
            elif (not single and (self._on_grid is self.grids or self._on_grid is None)
                  and e_old is not None and abs(e_tot - e_old) < eff_conv_tol
                  and errn < (max(self.conv_tol_grad, 1e-5) if can_freeze else self.conv_tol_grad)):
                # Many individually small errors can still change the spin density
                # on canonicalization. Test the full two-spin DIIS residual before
                # returning orbitals for gradients and hyperfine couplings.
                norm2 = np.einsum("ij,ij->", err_a, err_a) + np.einsum("ij,ij->", err_b, err_b)
                if can_freeze and self.embedding.freeze():
                    can_freeze, eff_conv_tol = False, self.conv_tol
                    self.freeze_cycle = it
                elif norm2 < self.conv_tol_grad**2:
                    self.converged = True
                    break
            e_old = e_tot
            if self.damping > 0.0 and it <= self.damp_cycles and fa_old is not None:
                fa = (1.0 - self.damping) * fa + self.damping * fa_old
                fb = (1.0 - self.damping) * fb + self.damping * fb_old
            fa_old, fb_old = fa, fb
            diis_fa.append(fa)
            diis_fb.append(fb)
            diis_ea.append(err_a)
            diis_eb.append(err_b)
            if len(diis_fa) > self.diis_space:
                diis_fa.pop(0)
                diis_fb.pop(0)
                diis_ea.pop(0)
                diis_eb.pop(0)
            nd = len(diis_fa) if it >= self.diis_start else 1
            b = -np.ones((nd + 1, nd + 1))
            b[nd, nd] = 0.0
            for i in range(nd):
                for j in range(nd):
                    b[i, j] = (np.einsum("ij,ij->", diis_ea[-nd + i], diis_ea[-nd + j])
                               + np.einsum("ij,ij->", diis_eb[-nd + i], diis_eb[-nd + j]))
            rhs = np.zeros(nd + 1)
            rhs[nd] = -1.0
            try:
                x = np.linalg.solve(b, rhs)[:nd]
                fa = sum(xi * fi for xi, fi in zip(x, diis_fa[-nd:]))
                fb = sum(xi * fi for xi, fi in zip(x, diis_fb[-nd:]))
            except np.linalg.LinAlgError:
                pass
            if self.level_shift > 0.0:
                fa = fa + self.level_shift * (self.s - self.s @ dm_a @ self.s)
                fb = fb + self.level_shift * (self.s - self.s @ dm_b @ self.s)
            ea, ca = self._diag(fa)
            eb, cb = self._diag(fb)
        self.fit.set_k_single(False)
        self._j_mode = 0
        self.fit.set_j_mode(0)
        if self.solvent is not None or self.embedding is not None:
            (va, vb), e2 = self.get_veff((ca, cb), occ, is_final=True)
            coa, cob = ca[:, :na], cb[:, :nb]
            dm_a = coa @ coa.T if na > 0 else np.zeros((nao, nao), dtype=float)
            dm_b = cob @ cob.T if nb > 0 else np.zeros((nao, nao), dtype=float)
            e_tot = np.einsum("ij,ji->", dm_a + dm_b, self.h) + e2 + enuc
        ea, ca = self._diag(self.h + va)
        eb, cb = self._diag(self.h + vb)
        self.e_tot = e_tot
        self.mo_energy = np.stack([ea, eb])
        self.mo_coeff = np.stack([ca, cb])
        self.mo_occ = occ
        self.timings["scf"] = time.perf_counter() - t0
        self.cycles = it
        return self.e_tot

    def make_rdm1(self):
        nao = self.mol.nao
        coa = self.mo_coeff[0][:, self.mo_occ[0] > 0]
        cob = self.mo_coeff[1][:, self.mo_occ[1] > 0]
        dm_a = coa @ coa.T if coa.shape[1] > 0 else np.zeros((nao, nao), dtype=float)
        dm_b = cob @ cob.T if cob.shape[1] > 0 else np.zeros((nao, nao), dtype=float)
        return np.stack([dm_a, dm_b])

    def spin_square(self):
        """(<S^2>, multiplicity 2S+1) of the converged unrestricted orbitals (as pyscf.scf.uhf.spin_square)."""
        coa = self.mo_coeff[0][:, self.mo_occ[0] > 0]
        cob = self.mo_coeff[1][:, self.mo_occ[1] > 0]
        na, nb = coa.shape[1], cob.shape[1]
        sz = 0.5 * (na - nb)
        ovlp = coa.T @ self.s @ cob
        ss = float(sz * sz + 0.5 * (na + nb) - np.einsum("ij,ij->", ovlp, ovlp))
        mult = float(np.sqrt(max(0.0, 1.0 + 4.0 * ss)))
        return ss, mult
