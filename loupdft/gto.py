"""Gaussian basis sets for the native molecular engine (PLAN.md section 14).

PySCF parses basis sets and ECPs on the host; the engine takes the shells as flat arrays."""

import os
from typing import NamedTuple

import numpy as np

# libcint's extra factor of Cartesian s and p functions (CINTcommon_fac_sp)
_COMMON_FAC = {0: 0.282094791773878143, 1: 0.488602511902919921}


def shells_from_mol(mol, prim_offset=0):
    """Shells of a PySCF Mole, general contractions split into one shell per contraction (the AO order is
    PySCF's): (ints (nshell, 3) [l, nprim, prim offset], doubles (nshell, 4) [x, y, z, fac], exps, coefs)."""
    ints, dbls, exps, coefs = [], [], [], []
    off = prim_offset
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        e = mol.bas_exp(ib)
        c = mol._libcint_ctr_coeff(ib)  # (nprim, nctr), radial normalisation included
        xyz = mol.bas_coord(ib)
        for k in range(c.shape[1]):
            ints.append((l, len(e), off))
            dbls.append((*xyz, _COMMON_FAC.get(l, 1.0)))
            exps.extend(e)
            coefs.extend(c[:, k])
            off += len(e)
    return (np.asarray(ints, np.int32).reshape(-1, 3), np.asarray(dbls, float).reshape(-1, 4),
            np.asarray(exps, float), np.asarray(coefs, float))


def _ptr(a, t="d"):
    import ctypes
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double if t == "d" else ctypes.c_int))


def _opt_ptr(a, t="d"):
    import ctypes
    ctype = ctypes.c_double if t == "d" else ctypes.c_int
    if a is None or a.size == 0:
        return ctypes.POINTER(ctype)()
    return a.ctypes.data_as(ctypes.POINTER(ctype))


def _host_available_bytes():
    """Available host RAM (bytes), respecting Linux cgroup v2 memory limits when present."""
    avail = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = float(line.split()[1]) * 1024.0
                    break
    except OSError:
        pass
    try:
        with open("/sys/fs/cgroup/memory.max") as f:
            mx = f.read().strip()
        if mx.isdigit():
            with open("/sys/fs/cgroup/memory.current") as f:
                cur = float(f.read().strip())
            cg_avail = max(0.0, float(mx) - cur)
            avail = cg_avail if avail is None else min(avail, cg_avail)
    except OSError:
        pass
    return avail


_GIB = 1 << 30


class _Placement(NamedTuple):
    cols: int
    host_work: bool
    direct: bool
    arena: int
    host: int

    def fits(self, room, host_room):
        return self.arena <= room and (host_room is None or self.host <= max(0, host_room))


def _dense_plan(n, aux, occ, room, host_room, host_b, host_work, direct, cap, grid, *, scf_only=False):
    """Mirror the native unpack-block rounding, two staging slots and simultaneous BY / BC'."""
    col = 4 * n * (n + 1)
    unpack = int(float(os.environ.get("LOUPDFT_GTO_UNPACK_MB", "1024")) * 2**20)
    block = max(1, min(aux, unpack // (8 * n * n)))
    base = 3 * min(_GIB, 8 * aux * n * n) + 24 * aux**2 + 500_000_000 + grid
    cubic = 8 * n * aux * occ
    wh = host_work == "1" or (host_work == "auto" and col * aux + base + 2 * cubic > room)
    work = base + (_GIB if wh else 2 * cubic)
    budget = room - work
    can_store = budget >= aux * col and (cap is None or cap >= aux * col)
    cols = aux if host_b == "0" or (host_b == "auto" and can_store) else 0
    if cols < aux:
        stage = 0 if os.environ.get("LOUPDFT_GTO_STAGE") == "0" else 2 * col * block
        if host_b == "auto":
            budget -= stage
            if cap is not None:
                budget = min(budget, cap)
            cols = max(0, budget // (col * block)) * block
        work += stage
    host = col * (aux - cols) + ((1 if scf_only else 2) * cubic if wh else 0)
    stored = _Placement(cols, wh, False, work + col * cols, host)
    if direct != "1" and (direct == "0" or host_b != "auto" or stored.fits(room, host_room)):
        return stored
    # Direct recomputes B and retains Y rather than BY. Try both placements of
    # the GIAO BC' before considering any change of integral model.
    arena = max(base + _GIB, int(0.9 * (room - grid)) + grid)
    wh = host_work == "1" or (host_work == "auto" and cubic > 0.3 * (room - grid))
    if not scf_only and host_work == "auto" and host_room is not None and cubic > host_room:
        wh = False
    if not scf_only and not wh:
        arena = max(arena, base + cubic)
    return _Placement(0, wh, True, arena, cubic if wh and not scf_only else 0)


def _matches_pcsseg2(mol):
    # Reaching here requires that neither stored nor direct DF fits. A normal
    # calculation must not depend on PySCF bundling pcSseg-2 or on BSE.
    if not mol._basis.keys() <= {"H", "C", "N", "O"}:
        return False
    if isinstance(mol.basis, str):
        return mol.basis.lower() == "pcsseg-2"
    from pyscf import gto
    from pyscf.lib.exceptions import BasisNotFoundError
    try:
        return all(gto.basis.load("pcSseg-2", el) == basis for el, basis in mol._basis.items())
    except (BasisNotFoundError, ImportError):
        return False


def _local_bound(mol, auxmol, radius):
    """Pre-screen device C + indices, and host domain inverses including parallel scratch."""
    coords = mol.atom_coords(unit="Angstrom")
    nbr = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1) <= radius + 1e-10
    ao = np.diff(mol.aoslice_by_atom()[:, 2:4], axis=1).ravel()
    aux = np.diff(auxmol.aoslice_by_atom()[:, 2:4], axis=1).ravel()
    size = inverses = biggest = 0
    for a, na in enumerate(ao):
        for b in range(a + 1):
            nd = int(aux[nbr[a] | nbr[b]].sum())
            size += 8 * na * ao[b] * nd + 4 * (na + ao[b] + nd)
            inverses += 8 * nd**2
            biggest = max(biggest, 8 * nd**2)
    # The host deduplicates domains. Inversion scratch is simultaneous only across workers.
    workers = int(os.environ.get("OMP_NUM_THREADS", "0").split(",")[0]) or os.cpu_count() or 1
    return int(size), inverses + 5 * min(inverses, workers * biggest)


def _giao_arena(n, aux, occ, nc, lmax, grid):
    # A Cartesian auxiliary shell must fit in 45% of the remaining arena
    # after grid replacement, metric, resident scratch and six outputs.
    per_cart = 8 * (3 * nc**2 + nc * n + 5 * n**2 + 3.5 * n * occ)
    scratch = per_cart * ((lmax + 1) * (lmax + 2) // 2) / 0.45
    return 24 * aux**2 + 128 * n**2 + 2 * grid + int(np.ceil(scratch))


def _rescue_plan(profile, n, aux, occ, nc, lmax, grid, arena, room, host_room, bounds):
    """Only local + tuned COSX is eligible: no cubic M H(Y) or FP32 C copy in SCF/CPHF.
    GIAO needs BC' regardless of exchange. Host work is forced for this route."""
    if profile not in ("scf", "nmr") or host_room is None or host_room < 0:
        return None
    bcp = right = 0
    if profile == "nmr":
        bcp = 8 * n * aux * occ
        right = 8 * (nc + n) * occ
        arena = max(arena, _giao_arena(n, aux, occ, nc, lmax, grid))
    if bcp > host_room or arena + right > room:
        return None
    sparse, inverses = bounds()
    # The two host peaks do not coincide. XC AO and both COSX AO caches are
    # opportunistic: native allocation checks remaining free bytes after the
    # arena and sparse tensor, leaving max(1 GiB, 10%) untouched.
    if inverses > host_room or arena + sparse + right > room:
        return None
    return _Placement(0, True, False, int(np.ceil(arena)), max(inverses, bcp))

class DensityFit:
    """Density-fitted J and K on the GPU over a PySCF orbital basis `mol` and auxiliary basis `auxmol`
    (spherical functions; PySCF's AO order). B = W (Q|mn) with W the pseudo-inverse square root of the metric
    over eigenvalues above `lindep` (PySCF's linear-dependence threshold)."""

    def __init__(self, mol, auxmol, arena_gib=None, lindep=1e-9, grid_gib=1.0,
                 fit_method=None, ldf_rdom=None, ldf_pcut=None, omega=0.0, compress=0.0, *, gpus=None, _profile=None,
                 _require_stored=False):
        import ctypes

        from ._lib import check, lib
        from .gto_mgpu import create_mgpu_handle, parse_gpus
        self.mol, self.auxmol, self.omega = mol, auxmol, float(omega)
        self.gpus = parse_gpus(gpus)
        distributed = len(self.gpus) > 1
        # Stand-alone auto is exact. Only NativeRKS can supply an eligible profile.
        if fit_method is None:
            fit_method = os.environ.get("LOUPDFT_GTO_FIT", "dense")
        fit_method = str(fit_method).lower().strip()
        if fit_method not in ("auto", "dense", "local"):
            raise ValueError(f"fit_method must be 'auto', 'dense' or 'local', got {fit_method!r}")
        if self.omega != 0.0 or compress > 0.0:
            if distributed:
                raise NotImplementedError("multi-GPU DF does not support range separation or spectral compression")
            if fit_method == "local":
                raise ValueError("local DF does not support range-separated omega or spectral compression")
            _profile = None
        self.fit_method = "local" if fit_method == "local" else "dense"
        self.auto_reason = None
        si, sd, e, c = shells_from_mol(mol)
        ai, ad, ae, ac = shells_from_mol(auxmol)
        c2s = np.ascontiguousarray(mol.cart2sph_coeff())
        a2s = np.ascontiguousarray(auxmol.cart2sph_coeff())
        self.nao, self.naux = c2s.shape[1], a2s.shape[1]
        n, aux, occ = self.nao, self.naux, max(1, mol.nelectron // 2)
        col = 4 * n * (n + 1)
        grid = int(grid_gib * _GIB)
        cubic = 8 * n * aux * occ

        def placement(key):
            value = os.environ.get(key, "auto").strip().lower() or "auto"
            if value not in ("auto", "0", "1"):
                raise ValueError(f"{key} must be auto, 0 or 1")
            return value

        mode = placement("LOUPDFT_GTO_HOST_B")
        hw_env = placement("LOUPDFT_GTO_HOST_WORK")
        dir_env = placement("LOUPDFT_GTO_DIRECT")
        cap = os.environ.get("LOUPDFT_GTO_B_DEVICE_GIB")
        cap = int(float(cap) * _GIB) if cap else None
        if cap is not None and (cap < 0 or (mode == "0" and cap < col * aux)):
            raise ValueError("invalid LOUPDFT_GTO_B_DEVICE_GIB or conflict with HOST_B=0")
        if dir_env == "1" and (mode != "auto" or cap is not None):
            raise ValueError("DIRECT=1 cannot be combined with HOST_B or B_DEVICE_GIB")
        if self.fit_method == "local" and (mode != "auto" or cap is not None or dir_env == "1"):
            raise ValueError("local fitting has no dense B: incompatible DIRECT, HOST_B or B_DEVICE_GIB")
        if (mode != "auto" or hw_env != "auto" or dir_env != "auto" or cap is not None
                or arena_gib is not None or fit_method != "auto"):
            _profile = None
        self._keep = (si, sd, e, c, ai, ad, ae, ac, c2s, a2s)
        if distributed:
            if mode == "1" or hw_env == "1" or dir_env == "1" or cap is not None:
                raise ValueError("multi-GPU GTO requires device-resident B and work arrays; "
                                 "host, direct and B_DEVICE_GIB placement options are unsupported")
            if ldf_rdom is not None or ldf_pcut is not None:
                raise ValueError("multi-GPU GTO does not support local DF options")
            if self.fit_method != "dense":
                raise NotImplementedError("multi-GPU GTO requires dense DF")
            self.direct = self.work_host = False
            self.b_device_cols = self.naux
            self._h = create_mgpu_handle(mol, self.gpus, si, sd, e, c, c2s, ai, ad, ae, ac, a2s,
                                         arena_gib=arena_gib, grid_gib=grid_gib)
        else:
            gpu = self.gpus[0] if self.gpus else -1
            free, total = ctypes.c_double(), ctypes.c_double()
            check(lib().ldft_gpu_mem_info_on(gpu, ctypes.byref(free), ctypes.byref(total)))
            room = int((free.value - max(1, 0.1 * total.value)) * _GIB)
            local_arena = 24 * aux**2 + max(min(3.5 * _GIB, 2.5 * cubic),
                                           min(2 * _GIB, 24 * n**2 * min(aux, 256))) + 400_000_000 + grid
            if self.fit_method == "dense":
                host_avail = _host_available_bytes()
                # Allow for metric factorization, DIIS, GIAO and cached per-atom integrals.
                host_base = 80 * aux**2 + 320 * n**2
                if _profile != "scf":
                    host_base += min(2 * _GIB, 24 * n**2 * mol.natm)
                host_room = None if host_avail is None else int(0.8 * host_avail) - host_base
                plan = _dense_plan(n, aux, occ, room, host_room, mode, hw_env, dir_env, cap, grid,
                                   scf_only=_profile == "scf")
                if ((plan.direct and dir_env == "auto")
                        or (plan.cols < aux and mode == "auto" and cap is None)):
                    # Reclaim uncollected Python handles and pooled Device arenas before spilling B to
                    # host or falling back to direct/local mode (avoids false direct-mode errors on 16 GB GPUs).
                    import gc
                    from ._lib import release_cached_devices

                    gc.collect()
                    release_cached_devices()
                    check(lib().ldft_gpu_mem_info_on(gpu, ctypes.byref(free), ctypes.byref(total)))
                    room = int((free.value - max(1, 0.1 * total.value)) * _GIB)
                    plan = _dense_plan(n, aux, occ, room, host_room, mode, hw_env, dir_env, cap, grid,
                                       scf_only=_profile == "scf")
                if (_profile and plan.direct and host_room is not None and host_room >= 0
                        and not plan.fits(room, host_room) and _matches_pcsseg2(mol)):
                    rescue = _rescue_plan(_profile, n, aux, occ, c2s.shape[0], int(ai[:, 0].max()), grid,
                                          local_arena, room, host_room, lambda: _local_bound(mol, auxmol, 1.8))
                    if rescue:
                        local_arena = rescue.arena
                        self.fit_method = "local"
                        self.auto_reason = "stored and direct DF exceed memory budget"

            args = (len(si), _ptr(si, "i"), _ptr(sd), _ptr(e), _ptr(c), _ptr(c2s), n,
                    len(ai), _ptr(ai, "i"), _ptr(ad), _ptr(ae), _ptr(ac), _ptr(a2s), aux)
            h = ctypes.c_void_p()
        if self.fit_method == "local":
            rdom_ang = float(os.environ.get("LOUPDFT_GTO_LDF_RDOM", "1.8")) if ldf_rdom is None else float(ldf_rdom)
            pcut = float(os.environ.get("LOUPDFT_GTO_LDF_PCUT", "1e-10")) if ldf_pcut is None else float(ldf_pcut)
            if rdom_ang <= 0:
                rdom_ang = 1.8
            if pcut <= 0:
                pcut = 1e-10
            rdom_bohr = rdom_ang / 0.529177210903
            self.ldf_rdom, self.ldf_pcut = rdom_ang, pcut
            self.direct = False
            self.b_device_cols = 0
            # hy_ lives outside the arena and survives into GIAO alongside BC'. C in
            # FP32 and AO caches are opportunistic; do not let them displace mandatory hy_.
            self.work_host = hw_env == "1" or bool(self.auto_reason)
            if hw_env == "auto" and not self.work_host:
                c_est, _ = _local_bound(mol, auxmol, rdom_ang)
                self.work_host = bool(c_est * 1.5 + cubic + local_arena > room)
            if arena_gib is None:
                if hw_env == "0":
                    # BC' and its unpermuted input coexist; hy_ is outside the arena.
                    scratch = _giao_arena(n, aux, occ, c2s.shape[0], int(ai[:, 0].max()), grid)
                    local_arena = max(local_arena, scratch + cubic, 2 * cubic + grid + 24 * aux**2)
                arena_gib = local_arena / _GIB
            local_args = (ctypes.c_double(arena_gib), ctypes.c_double(rdom_bohr), ctypes.c_double(pcut),
                          ctypes.c_double(lindep), ctypes.byref(h))
            if gpu < 0:
                check(lib().ldft_gto_create_local(*args, *local_args))
            else:
                check(lib().ldft_gto_create_on(gpu, 1, *args, *local_args))
            self._h = h
            if self.work_host or hw_env == "0":
                check(lib().ldft_gto_set_work_host(self._h, int(self.work_host)))
            if os.environ.get("LOUPDFT_GTO_PROFILE"):
                print(f"[gto] placement: local DF (rdom={rdom_ang:.2f} A, pcut={pcut:.1e}), work arrays "
                      f"{'host' if self.work_host else 'device'}, arena {arena_gib:.2f} GiB", flush=True)
        elif not distributed:
            self.direct, self.b_device_cols, self.work_host = plan.direct, plan.cols, plan.host_work
            if self.direct and _require_stored:
                raise ValueError("TenXC requires stored B (not direct mode)")
            if self.direct and compress > 0.0:
                raise ValueError("spectral compression requires stored B (not direct mode)")
            if arena_gib is None:
                arena_gib = plan.arena / _GIB
            check(lib().ldft_gto_create_rs_on(gpu, *args, ctypes.c_double(self.omega), ctypes.c_double(arena_gib),
                                              ctypes.byref(h)))
            self._h = h
            if self.direct:
                check(lib().ldft_gto_set_direct(self._h, 1))
            if self.work_host:
                check(lib().ldft_gto_set_work_host(self._h, 1))
            if os.environ.get("LOUPDFT_GTO_PROFILE"):
                print(f"[gto] placement: {'direct (B recomputed)' if self.direct else 'B stored'}, work arrays "
                      f"{'host' if self.work_host else 'device'}, arena {arena_gib:.2f} GiB", flush=True)
            if not self.direct and self.b_device_cols < self.naux:
                check(lib().ldft_gto_set_b_device_cols(self._h, self.b_device_cols))
        m = np.zeros((self.naux, self.naux))
        check(lib().ldft_gto_metric(self._h, _ptr(m)))
        self.metric = m
        self.naux_raw = self.naux
        wfit = None
        if compress > 0.0:
            # Smooth-kernel spectral auxiliary compression (e.g. erf(omega r)/r):
            # keep only eigenmodes of M with eigenvalue > max(compress, lindep), yielding rectangular W_r (r x naux).
            w, v = np.linalg.eigh(m)
            thr = max(float(compress), float(lindep))
            keep = w > thr
            if not np.any(keep):
                keep[-1] = True
            naux_eff = int(np.sum(keep))
            if naux_eff < self.naux:
                wfit = np.ascontiguousarray((v[:, keep] / np.sqrt(w[keep])).T)
                check(lib().ldft_gto_build_df_compressed(self._h, _ptr(wfit), ctypes.c_int(naux_eff)))
                self.naux_raw = self.naux
                self.naux = naux_eff
        if wfit is None:
            if os.environ.get("LOUPDFT_GTO_CHOLESKY_W", "1") != "0":
                # W = L^-1 (M = L L^T): W^T W = M^-1 as for M^-1/2, half the flops in B <- B_raw W^T. Only when
                # the metric is far from linear dependence (smallest pivot^2 / largest diagonal > 1e3 lindep).
                import scipy.linalg
                try:
                    lo = scipy.linalg.cholesky(m, lower=True)
                    piv = np.diag(lo) ** 2
                    if piv.min() > 1e3 * lindep * max(1.0, np.diag(m).max()):
                        wfit = np.ascontiguousarray(scipy.linalg.solve_triangular(
                            lo, np.eye(self.naux), lower=True))
                        wfit[np.triu_indices(self.naux, 1)] = 0.0
                except np.linalg.LinAlgError:
                    wfit = None
            if wfit is None:
                w, v = np.linalg.eigh(m)
                keep = w > lindep
                x = v[:, keep] / np.sqrt(w[keep])
                wfit = np.ascontiguousarray(x @ v[:, keep].T)
            if self.fit_method == "local":
                check(lib().ldft_gto_build_ldf(self._h, _ptr(wfit), _ptr(m)))
            else:
                check(lib().ldft_gto_build_df(self._h, _ptr(wfit)))
        self._wfit = wfit
        if self.fit_method != "local":
            nd = ctypes.c_int()
            check(lib().ldft_gto_b_device_cols(self._h, ctypes.byref(nd)))
            self.b_device_cols = nd.value  # rounded to whole unpack blocks
            if not self.direct and nd.value < self.naux and os.environ.get("LOUPDFT_GTO_PROFILE"):
                print(f"[gto] B split: {nd.value} of {self.naux} auxiliary columns on the device, "
                      f"{(self.naux - nd.value) * col / 2 ** 30:.2f} GiB in pinned host memory", flush=True)
        sb, db = ctypes.c_ulonglong(), ctypes.c_ulonglong()
        check(lib().ldft_gto_fit_bytes(self._h, ctypes.byref(sb), ctypes.byref(db)))
        self.sparse_bytes = int(sb.value)
        self.dense_bytes = int(db.value)

    def close(self):
        """Release the native GPU arena and operator handles immediately."""
        h = getattr(self, "_h", None)
        if h:
            try:
                from ._lib import lib
            except ImportError:  # interpreter shutting down: the process releases the device
                return
            lib().ldft_gto_free(h)
            self._h = None

    def __del__(self):
        self.close()

    @property
    def mgpu_backend(self) -> str:
        import ctypes
        from ._lib import check, lib
        buf = ctypes.create_string_buffer(32)
        check(lib().ldft_gto_mgpu_backend(self._h, buf, 32))
        return buf.value.decode()

    @property
    def gpu_layout(self):
        """Actual rank placement and sizes of the current auxiliary and point partitions."""
        import ctypes
        from ._lib import check, lib
        keys = ("gpu", "fitted", "raw", "grid", "cosx")
        ranks = []
        for r in range(max(1, len(self.gpus))):
            values = [ctypes.c_int() for _ in keys]
            check(lib().ldft_gto_rank_layout(self._h, r, *(ctypes.byref(v) for v in values)))
            ranks.append(dict(zip(keys, (v.value for v in values))))
        return dict(backend=self.mgpu_backend, ranks=ranks)

    def defer_j(self, dm):
        """Starts J of dm for take_j after the next K call (split mode: J rides on that K's pass over the host
        part of B); otherwise take_j computes it."""
        import ctypes

        from ._lib import check, lib
        d = np.asfortranarray(dm, float)
        flag = ctypes.c_int()
        check(lib().ldft_gto_coulomb_defer(self._h, _ptr(d), ctypes.byref(flag)))
        self._pending_j = None if flag.value else d

    def take_j(self):
        from ._lib import check, lib
        if self._pending_j is not None:
            d, self._pending_j = self._pending_j, None
            return self.get_j(d)
        j = np.zeros((self.nao, self.nao), order="F")
        check(lib().ldft_gto_coulomb_take(self._h, _ptr(j)))
        return np.ascontiguousarray(j)

    def eigh(self, f, s):
        """(e, C) of F C = S C e on the GPU (sygvd); C's columns S-orthonormal, e ascending."""
        from ._lib import check, lib
        n = f.shape[0]
        fa = np.ascontiguousarray(f, float)
        sa = np.ascontiguousarray(s, float)
        w = np.zeros(n)
        c = np.zeros((n, n), order="F")
        check(lib().ldft_gto_eigh(self._h, n, _ptr(fa), _ptr(sa), _ptr(w), _ptr(c)))
        return w, c

    def get_j(self, dm):
        from ._lib import check, lib
        d = np.asfortranarray(dm, float)
        j = np.zeros((self.nao, self.nao), order="F")
        check(lib().ldft_gto_coulomb(self._h, _ptr(d), _ptr(j)))
        return np.ascontiguousarray(j)

    def fit_coeffs(self, dm):
        """Raw spherical auxiliary density-fit coefficients c_fit = M^-1 (P|D) (length naux_raw)."""
        from ._lib import check, lib
        d = np.asfortranarray(dm, float)
        c = np.zeros(self.naux_raw, dtype=float)
        check(lib().ldft_gto_fit_coeffs(self._h, _ptr(d), _ptr(c)))
        return c

    def aux_j_from_coeffs(self, c_vec):
        """Coulomb-like AO matrix J_mn = sum_P (mn|P) c_vec[P] for raw spherical aux vector c_vec (naux_raw,)."""
        from ._lib import check, lib
        c_raw = np.ascontiguousarray(c_vec, dtype=float).ravel()
        if c_raw.shape != (self.naux_raw,):
            raise ValueError(f"c_vec length {c_raw.size} != naux_raw {self.naux_raw}")
        c_w = None
        if self.fit_method == "dense" and not self.direct:
            c_w = np.ascontiguousarray(self._wfit @ (self.metric @ c_raw), dtype=float)
        j = np.zeros((self.nao, self.nao), order="F")
        check(lib().ldft_gto_aux_j_from_coeffs(self._h, _ptr(c_raw), _opt_ptr(c_w), _ptr(j)))
        return np.ascontiguousarray(j)

    def get_k_factors(self, x, y=None):
        """K of the density X Y^T (Y = X when None)."""
        from ._lib import check, lib
        xf = np.asfortranarray(x, float)
        if xf.shape[1] == 0:
            return np.zeros((self.nao, self.nao), dtype=float)
        yf = xf if y is None else np.asfortranarray(y, float)
        k = np.zeros((self.nao, self.nao), order="F")
        check(lib().ldft_gto_exchange(self._h, _ptr(xf), _ptr(yf), xf.shape[1], _ptr(k)))
        return np.ascontiguousarray(k)

    def set_k_single(self, on):
        """get_k_factors / get_k and vxc's V product in single precision (about 1e-7 relative) while on."""
        from ._lib import check, lib
        check(lib().ldft_gto_set_exchange_single(self._h, int(bool(on))))

    def set_xc_mode(self, mode):
        """vxc: 0 plain, 1 store the reference potential, 2 the change of V from the reference only."""
        from ._lib import check, lib
        check(lib().ldft_gto_set_xc_mode(self._h, int(mode)))

    def set_j_mode(self, mode):
        """LDF direct J: 0 FP64, 1 store FP64 reference, 2 mixed delta, 3 early mixed J."""
        from ._lib import check, lib
        check(lib().ldft_gto_set_j_mode(self._h, int(mode)))

    def set_k_right(self, y):
        """Caches B_P Y on the device for get_k_right (the first call fixes the column capacity)."""
        from ._lib import check, lib
        yf = np.asfortranarray(y, float)
        self._kright = yf.shape[1]
        check(lib().ldft_gto_set_exchange_right(self._h, _ptr(yf), yf.shape[1]))

    def get_k_right(self, xs, anti=False):
        """K of X_s Y^T (anti: of X_s Y^T - Y X_s^T) for each X_s in xs (nao x ncol of set_k_right), stacked."""
        from ._lib import check, lib
        xs = list(xs)
        assert all(x.shape == (self.nao, self._kright) for x in xs)
        xf = np.asfortranarray(np.hstack(xs), float)
        k = np.zeros((len(xs), self.nao, self.nao))
        check(lib().ldft_gto_exchange_right(self._h, _ptr(xf), len(xs), int(anti), _ptr(k)))
        return np.ascontiguousarray(k.transpose(0, 2, 1))  # each block column-major

    def localize_occ(self, co, thr=1e-6, group=8):
        """Cholesky-localized occupied orbitals of D = co co^T (Aquilante et al., J. Chem. Phys. 125, 174101
        (2006)) with AO domains: per orbital the atoms covering all but `thr` of its sum of squared coefficients;
        orbitals ordered by their leading atom and grouped `group` at a time (domain = union).
        Returns (l in group order, noff, nidx, ooff)."""
        from scipy.linalg import lapack
        co = np.asarray(co, float)
        n, nocc = co.shape
        if nocc == 0:
            return (np.zeros((n, 0), order="F"), np.array([0], np.int32), np.array([], np.int32),
                    np.array([0], np.int32))
        c, piv, rank, info = lapack.dpstrf(co @ co.T, lower=1, tol=-1.0)
        rank = min(int(rank), nocc)
        if rank == 0:
            return (np.zeros((n, 0), order="F"), np.array([0], np.int32), np.array([], np.int32),
                    np.array([0], np.int32))
        lo = np.zeros((n, rank))
        lo[piv - 1, :] = np.tril(c)[:, :rank]
        sl = self.mol.aoslice_by_atom()[:, 2:4]
        lo2 = lo ** 2
        w = np.array([lo2[a0:a1].sum(axis=0) for a0, a1 in sl]).T
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-300)
        doms = []
        for o in range(rank):
            order = np.argsort(-w[o])
            rest = 1.0 - np.cumsum(w[o][order])
            k = int(np.searchsorted(-rest, -thr)) + 1  # first count with rest <= thr
            doms.append(set(order[:max(1, k)].tolist()))
        lead = np.argmax(w, axis=1)
        perm = np.argsort(lead, kind="stable")
        noff, nidx, ooff = [0], [], [0]
        for g0 in range(0, rank, group):
            mem = perm[g0:g0 + group]
            atoms = sorted(set().union(*[doms[o] for o in mem]))
            for a in atoms:
                nidx.extend(range(sl[a][0], sl[a][1]))
            noff.append(len(nidx))
            ooff.append(min(rank, g0 + group))
        return (np.asfortranarray(lo[:, perm]), np.array(noff, np.int32), np.array(nidx, np.int32),
                np.array(ooff, np.int32))

    def get_k_local(self, co, thr=1e-6, group=8):
        """K of co co^T with localized occupied orbitals and AO domains (localize_occ); FP32 under
        set_k_single(True). Opt-in (NativeRKS(k_local=thr)); B stored on the device only."""
        from ._lib import check, lib
        lo, noff, nidx, ooff = self.localize_occ(co, thr, group)
        k = np.zeros((self.nao, self.nao), order="F")
        if lo.shape[1] == 0:
            return np.ascontiguousarray(k)
        check(lib().ldft_gto_exchange_local(self._h, _ptr(lo), lo.shape[1], len(ooff) - 1, _ptr(noff, "i"),
                                            _ptr(nidx, "i"), _ptr(ooff, "i"), _ptr(k)))
        return np.ascontiguousarray(k)

    def get_k(self, dm):
        """K of any density matrix (D = D I^T; nao columns)."""
        return self.get_k_factors(dm, np.eye(self.nao))

    def set_snk_grid(self, coords, weights, s_exact=None, block=0, lindep=1e-10, overlap_fit=True):
        """Seminumerical exchange (COSX / sn-K) grid (Bohr) and overlap-fitting matrix Q = S S_num^-1
        (Izsak & Neese, J. Chem. Phys. 135, 144105 (2011)). Returns S_num."""
        import ctypes

        from ._lib import check, lib
        block = block or int(os.environ.get("LOUPDFT_COSX_BLOCK", "0"))
        pts = np.ascontiguousarray(np.column_stack([coords, weights]), float)
        s_num = np.zeros((self.nao, self.nao), order="F")
        check(lib().ldft_gto_snk_set_grid(self._h, len(pts), _ptr(pts), ctypes.c_int(block), _ptr(s_num)))
        s_num = np.ascontiguousarray(s_num)
        if overlap_fit:
            if s_exact is None:
                s_exact = self.mol.intor_symmetric("int1e_ovlp")
            w, v = np.linalg.eigh(0.5 * (s_num + s_num.T))
            keep = w > lindep * max(1.0, float(w.max()))
            s_inv = (v[:, keep] / w[keep]) @ v[:, keep].T
            q = np.asfortranarray(s_exact @ s_inv, float)
        else:
            q = np.asfortranarray(np.eye(self.nao), float)
        check(lib().ldft_gto_snk_set_q(self._h, _ptr(q)))
        return s_num

    def get_k_snk_factors(self, x, y=None, *, update=False):
        """COSX K of X Y^T (Y = X when None), or X Y^T + Y X^T for a symmetric update."""
        from ._lib import check, lib
        xf = np.asfortranarray(x, float)
        if xf.shape[1] == 0:
            return np.zeros((self.nao, self.nao), dtype=float)
        yf = xf if y is None else np.asfortranarray(y, float)
        k = np.zeros((self.nao, self.nao), order="F")
        exchange = lib().ldft_gto_snk_update if update else lib().ldft_gto_snk_exchange
        check(exchange(self._h, _ptr(xf), _ptr(yf), xf.shape[1], _ptr(k)))
        return np.ascontiguousarray(k)

    def get_k_snk(self, dm):
        """COSX K of any density matrix dm (symmetrises if dm is symmetric, antisymmetrises if antisymmetric)."""
        dm = np.asarray(dm, float)
        k = self.get_k_snk_factors(dm, np.eye(self.nao))
        scale = max(1.0, float(np.abs(dm).max()))
        if np.allclose(dm, dm.T, atol=1e-13 * scale):
            return 0.5 * (k + k.T)
        if np.allclose(dm, -dm.T, atol=1e-13 * scale):
            return 0.5 * (k - k.T)
        return k

    def set_k_snk_right(self, y):
        """Caches right factor Y (in Cartesian AOs) for get_k_snk_right."""
        from ._lib import check, lib
        yf = np.asfortranarray(y, float)
        self._snk_kright = yf.shape[1]
        check(lib().ldft_gto_snk_set_right(self._h, _ptr(yf), yf.shape[1]))

    def get_k_snk_right(self, xs, anti=False):
        """COSX K of X_s Y^T (anti: of X_s Y^T - Y X_s^T) for each X_s in xs, stacked."""
        from ._lib import check, lib
        xs = list(xs)
        assert all(x.shape == (self.nao, self._snk_kright) for x in xs)
        xf = np.asfortranarray(np.hstack(xs), float)
        k = np.zeros((len(xs), self.nao, self.nao))
        check(lib().ldft_gto_snk_exchange_right(self._h, _ptr(xf), len(xs), int(anti), _ptr(k)))
        return np.ascontiguousarray(k.transpose(0, 2, 1))  # each block column-major

    _KINDS = {
        "lda": 0, "pbe": 1, "sr_pbe_drpa": 2, "sr_pbe": 3, "sr_lda": 4,
        "sr_hjs_drpa": 5, "sr_hjs": 6, "r2scan": 7, "sr_r2scan_drpa": 8, "sr_r2scan": 9,
        "sr_r2scan_ityh_drpa": 10, "sr_r2scan_ityh": 11,
    }

    def set_grid(self, coords, weights, block=0):
        """XC grid (Bohr), e.g. PySCF's grids.coords / grids.weights; block: points per chunk (0: the
        library's default, or LOUPDFT_GTO_BLOCK)."""
        import ctypes
        import os

        block = block or int(os.environ.get("LOUPDFT_GTO_BLOCK", "0"))

        from ._lib import check, lib
        pts = np.ascontiguousarray(np.column_stack([coords, weights]), float)
        cen = np.ascontiguousarray(self.mol.atom_coords()[[int(s.split()[0]) for s in self.mol.ao_labels()]])
        check(lib().ldft_gto_set_grid(self._h, len(pts), _ptr(pts), _ptr(cen), ctypes.c_int(block)))

    @staticmethod
    def _factors(dm, factors):
        """(X, Y) with D = X Y^T: the given factors, else from the eigenpairs of the symmetric dm."""
        if factors is not None:
            x, y = factors if isinstance(factors, tuple) else (factors, None)
            x = np.asfortranarray(x, float)
            return x, (x if y is None else np.asfortranarray(y, float))
        w, u = np.linalg.eigh(np.asarray(dm, float))
        keep = np.abs(w) > 1e-14 * max(np.abs(w).max(), 1e-300)
        u = u[:, keep]
        return np.asfortranarray(u * w[keep]), np.asfortranarray(u)

    def vxc(self, dm=None, kind="pbe", x_scale=1.0, c_scale=1.0, factors=None, omega=0.0):
        """(E_xc, electrons, V_xc) of a closed-shell density: dm, or factors X (D = X X^T) or (X, Y) (D = X Y^T)."""
        import ctypes

        from ._lib import check, lib
        x, y = self._factors(dm, factors)
        v = np.zeros((self.nao, self.nao), order="F")
        exc, nel = ctypes.c_double(), ctypes.c_double()
        if omega > 0.0 or self._KINDS[kind] >= 2:
            check(lib().ldft_gto_vxc_rs(self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale),
                                        ctypes.c_double(omega), _ptr(x), _ptr(y), x.shape[1], _ptr(v),
                                        ctypes.byref(exc), ctypes.byref(nel)))
        else:
            check(lib().ldft_gto_vxc(self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale),
                                     _ptr(x), _ptr(y), x.shape[1], _ptr(v), ctypes.byref(exc), ctypes.byref(nel)))
        return exc.value, nel.value, np.ascontiguousarray(v)

    def vxc_uks(self, xa, xb, kind="pbe", x_scale=1.0, c_scale=1.0):
        """(E_xc, nelec_a, nelec_b, V_xc_a, V_xc_b) of D_a = Xa Xa^T, D_b = Xb Xb^T (nb == 0 allowed)."""
        import ctypes

        from ._lib import check, lib
        xaf = np.asfortranarray(xa, float)
        xbf = np.asfortranarray(xb, float)
        va = np.zeros((self.nao, self.nao), order="F")
        vb = np.zeros((self.nao, self.nao), order="F")
        exc, na, nb = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        check(lib().ldft_gto_vxc_uks(self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale),
                                     _opt_ptr(xaf), xaf.shape[1], _opt_ptr(xbf), xbf.shape[1], _ptr(va), _ptr(vb),
                                     ctypes.byref(exc), ctypes.byref(na), ctypes.byref(nb)))
        return exc.value, na.value, nb.value, np.ascontiguousarray(va), np.ascontiguousarray(vb)

    def vxc_uks_rs(self, dma=None, dmb=None, kind="pbe", x_scale=1.0, c_scale=1.0, factors_a=None, factors_b=None,
                   omega=0.0):
        """(E_xc, electrons, V_xc_alpha, V_xc_beta) for general / range-separated / mGGA spin densities D_a, D_b."""
        import ctypes

        from ._lib import check, lib
        xa, ya = self._factors(dma, factors_a) if (dma is not None or factors_a is not None) else (
            np.zeros((self.nao, 0), order="F"), np.zeros((self.nao, 0), order="F"))
        xb, yb = self._factors(dmb, factors_b) if (dmb is not None or factors_b is not None) else (
            np.zeros((self.nao, 0), order="F"), np.zeros((self.nao, 0), order="F"))
        va = np.zeros((self.nao, self.nao), order="F")
        vb = np.zeros((self.nao, self.nao), order="F")
        exc, nel = ctypes.c_double(), ctypes.c_double()
        check(lib().ldft_gto_vxc_uks_rs(
            self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale), ctypes.c_double(omega),
            _ptr(xa) if xa.shape[1] > 0 else None, _ptr(ya) if ya.shape[1] > 0 else None, ctypes.c_int(xa.shape[1]),
            _ptr(xb) if xb.shape[1] > 0 else None, _ptr(yb) if yb.shape[1] > 0 else None, ctypes.c_int(xb.shape[1]),
            _ptr(va), _ptr(vb), ctypes.byref(exc), ctypes.byref(nel)))
        return exc.value, nel.value, np.ascontiguousarray(va), np.ascontiguousarray(vb)

    def vv10(self, dm=None, b=6.0, c=0.0093, factors=None):
        """(E_c^nl, electrons, V_nl) for Vydrov-Van Voorhis (2010) VV10 nonlocal correlation on the current grid.

        dm / factors specify the total spin-summed density D = D_a + D_b = X Y^T.
        """
        import ctypes

        from ._lib import check, lib
        x, y = self._factors(dm, factors)
        v = np.zeros((self.nao, self.nao), order="F")
        ec_nl, nel = ctypes.c_double(), ctypes.c_double()
        check(lib().ldft_gto_vv10(
            self._h, ctypes.c_double(b), ctypes.c_double(c),
            _ptr(x) if x.shape[1] > 0 else None, _ptr(y) if y.shape[1] > 0 else None, ctypes.c_int(x.shape[1]),
            _ptr(v), ctypes.byref(ec_nl), ctypes.byref(nel)))
        return ec_nl.value, nel.value, np.ascontiguousarray(v)

    def grad_jk(self, x, hyb):
        """Nuclear-gradient pieces of E_J - hyb/4 tr(D K[D]) for D = X X^T: (h_ao (nao, 3), h_aux (naux, 3)), the
        derivative by each function's centre (an atom's gradient: the sum over its functions)."""
        import ctypes

        from ._lib import check, lib
        xf = np.asfortranarray(x, float)
        ho = np.zeros((3, self.nao))
        ha = np.zeros((3, self.naux))
        check(lib().ldft_gto_grad_jk(self._h, _ptr(xf), xf.shape[1], ctypes.c_double(hyb), _ptr(ho), _ptr(ha)))
        return ho.T.copy(), ha.T.copy()

    def grad_jk_uks(self, ca, cb, hyb, dm_tot=None):
        """Nuclear-gradient pieces of E_J[D_tot] - hyb/2 (tr(D_a K[D_a]) + tr(D_b K[D_b])): (h_ao, h_aux)."""
        import ctypes

        from ._lib import check, lib
        caf = np.asfortranarray(ca, float)
        cbf = np.asfortranarray(cb, float)
        dmf = None if dm_tot is None else np.asfortranarray(dm_tot, float)
        ho = np.zeros((3, self.nao))
        ha = np.zeros((3, self.naux))
        check(lib().ldft_gto_grad_jk_uks(self._h, _opt_ptr(dmf), _opt_ptr(caf), caf.shape[1], _opt_ptr(cbf),
                                         cbf.shape[1], ctypes.c_double(hyb), _ptr(ho), _ptr(ha)))
        return ho.T.copy(), ha.T.copy()

    def xc_grad(self, x, kind, x_scale, c_scale, atoms, ao_atom, owner, vol, radii_a):
        """(E_xc, gradient (natm, 3)) of the grid XC energy of D = X X^T on the current grid: orbital, moving-point
        and Becke-weight terms. owner / vol: per point of the grid as given to set_grid (owner -1: padding)."""
        import ctypes

        from ._lib import check, lib
        xf = np.asfortranarray(x, float)
        at = np.ascontiguousarray(atoms, float)
        natm = len(at)
        aoa = np.ascontiguousarray(ao_atom, np.int32)
        ow = np.ascontiguousarray(owner, np.int32)
        vo = np.ascontiguousarray(vol, float)
        ra = np.ascontiguousarray(radii_a, float)
        g = np.zeros((natm, 3))
        exc = ctypes.c_double()
        check(lib().ldft_gto_xc_grad(self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale),
                                     _ptr(xf), xf.shape[1], natm, _ptr(at), _ptr(aoa, "i"), _ptr(ow, "i"), _ptr(vo),
                                     _ptr(ra), _ptr(g), ctypes.byref(exc)))
        return exc.value, g

    def xc_grad_uks(self, xa, xb, kind, x_scale, c_scale, atoms, ao_atom, owner, vol, radii_a):
        """(E_xc, gradient (natm, 3)) of spin-polarized grid XC energy for D_a = Xa Xa^T, D_b = Xb Xb^T."""
        import ctypes

        from ._lib import check, lib
        xaf = np.asfortranarray(xa, float)
        xbf = np.asfortranarray(xb, float)
        at = np.ascontiguousarray(atoms, float)
        natm = len(at)
        aoa = np.ascontiguousarray(ao_atom, np.int32)
        ow = np.ascontiguousarray(owner, np.int32)
        vo = np.ascontiguousarray(vol, float)
        ra = np.ascontiguousarray(radii_a, float)
        g = np.zeros((natm, 3))
        exc = ctypes.c_double()
        check(lib().ldft_gto_xc_grad_uks(self._h, self._KINDS[kind], ctypes.c_double(x_scale),
                                         ctypes.c_double(c_scale), _opt_ptr(xaf), xaf.shape[1], _opt_ptr(xbf),
                                         xbf.shape[1], natm, _ptr(at), _ptr(aoa, "i"), _ptr(ow, "i"), _ptr(vo),
                                         _ptr(ra), _ptr(g), ctypes.byref(exc)))
        return exc.value, g

    def _screened_target(self, factors):
        """TenXC.screened final target (energy, potential, separate UEG energy)."""
        import ctypes

        from ._lib import check, lib
        x = np.asfortranarray(factors, float)
        if self.mol.spin or x.shape != (self.nao, self.mol.nelectron // 2):
            raise ValueError("TenXC.screened requires all closed-shell occupied orbitals")
        v = np.empty((self.nao, self.nao), order="F")
        exc, nel, ueg = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        check(lib().ldft_gto_screened_target(self._h, _ptr(x), x.shape[1], _ptr(v),
                                             ctypes.byref(exc), ctypes.byref(nel), ctypes.byref(ueg)))
        return exc.value, v, ueg.value

    def ri_drpa(self, co, cv, eps_o, eps_v, omegas, weights, spin_factor=2.0, xring_mode=0, ozaki_slices=0,
                *, response_gpus=None):
        """GPU Sylvester RI-dRPA / AC-SOSEX / AXK / Laplace & kappa-OS-MP2 using this handle's packed DF tensor B.
        co: (nao, nocc), cv: (nao, nvirt), eps_o: (nocc,), eps_v: (nvirt,), omegas/weights: (nomega,).
        xring_mode: 0=dRPA (+ free ec_os_mp2 in timings['ec_os_mp2']), 1=AC-SOSEX, 2=AXK, 3=freq OS-MP2, 4=Laplace/kappa OS-MP2.
        Modes 5/6 are for TenXC.screened only: normalized LR response / signed erfc Laplace correction.
        ozaki_slices: 0=default gemm_f64, 2..9=custom Ozaki-I when enabled; -1 requests single precision
        when the full tensor fits. Exchange rings and streaming use the double path.
        response_gpus: optional rank list or count, starting with this single dense fit's device.
        Explicit ranks require in-core B_ov and no exchange rings. In that case the timing dict
        includes response_layout with the whole call wall time and per-rank node-loop times.
        Other phase times describe the root. Peer copies can be staged by the driver. Inspect
        ``devices`` for the actual number of unique GPUs (mixed repeated ranks are supported).
        The free-memory check conservatively excludes arenas held in the device cache.
        Returns (ec_drpa, ec_xring, timings_dict).
        """
        import ctypes

        from ._lib import check, lib
        cof = np.asfortranarray(co, float)
        cvf = np.asfortranarray(cv, float)
        eo = np.ascontiguousarray(eps_o, float)
        ev = np.ascontiguousarray(eps_v, float)
        om = np.ascontiguousarray(omegas, float)
        wt = np.ascontiguousarray(weights, float)
        if (eo.ndim != 1 or ev.ndim != 1 or cof.shape != (self.nao, eo.size) or cvf.shape != (self.nao, ev.size)
                or om.ndim != 1 or wt.shape != om.shape or not om.size):
            raise ValueError("incompatible RPA orbital or quadrature dimensions")
        if eo.size and ev.size and not ev.min() - eo.max() > 1e-14:
            raise ValueError("RPA requires a positive excitation gap")
        if xring_mode in (5, 6):
            if self.mol.spin or spin_factor != 2.0:
                raise ValueError("TenXC.screened requires closed-shell orbitals")
            if self.omega != (0.42 if xring_mode == 5 else -0.42):
                raise ValueError("wrong range-separated fit for TenXC.screened")
        elif xring_mode not in (0, 1, 2, 3, 4, 7, 8):
            raise ValueError("invalid xring_mode")
        ec_drpa = ctypes.c_double()
        ec_xring = ctypes.c_double()
        ec_os = ctypes.c_double()
        tim = np.zeros(5, float)
        args = (self._h, _ptr(cof), cof.shape[1], _ptr(cvf), cvf.shape[1], _ptr(eo), _ptr(ev),
                _ptr(om), _ptr(wt), len(om), ctypes.c_double(spin_factor), ctypes.c_int(xring_mode),
                ctypes.c_int(ozaki_slices), ctypes.byref(ec_drpa), ctypes.byref(ec_xring),
                ctypes.byref(ec_os), _ptr(tim))
        if response_gpus is None:
            check(lib().ldft_gto_rpa_ex(*args))
        else:
            import time
            from .gto_mgpu import parse_gpus

            ids = np.asarray(parse_gpus(response_gpus), dtype=np.int32)
            if not 1 <= ids.size <= min(1024, om.size):
                raise ValueError("response_gpus requires at least one node per rank and 1..1024 ranks")
            if xring_mode in (1, 2, 7, 8):
                raise ValueError("response_gpus does not support exchange rings, canonical MP2, or fused mode 8")
            native = np.empty((len(ids), 4), dtype=np.int32)
            compute = np.empty(len(ids))
            start = time.perf_counter()
            check(lib().ldft_gto_rpa_on(*args, len(ids), _ptr(ids, "i"), _ptr(native, "i"), _ptr(compute)))
            wall = time.perf_counter() - start
        tdict = {"bia": float(tim[0]), "scale": float(tim[1]), "gemm": float(tim[2]),
                 "chol": float(tim[3]), "xring": float(tim[4]), "ec_os_mp2": float(ec_os.value)}
        if response_gpus is not None:
            ranks = [dict(gpu=int(gpu), first=int(first), count=int(count), compute_s=float(elapsed))
                     for (gpu, first, count, _), elapsed in zip(native, compute)]
            devices = len({r["gpu"] for r in ranks})
            backend = "single" if len(ranks) == 1 else "shared" if devices == 1 else "peer"
            tdict["response_layout"] = dict(backend=backend, mode=int(xring_mode), wall_s=wall, devices=devices,
                                            precision={4: "fp32", 8: "fp64"}[native[0, 3]], ranks=ranks,
                                            root_s=dict(zip(("bia", "scale", "gemm", "chol"), map(float, tim))),
                                            max_compute_s=float(compute.max()))
        return float(ec_drpa.value), float(ec_xring.value), tdict

    def ri_drpa_uks(self, co_a, cv_a, eps_oa, eps_va, co_b, cv_b, eps_ob, eps_vb, omegas, weights,
                    xring_mode=0, ozaki_slices=0):
        """Unrestricted GPU Sylvester RI-dRPA (mode 0) and exact canonical UKS OS+SS RI-MP2 (mode 7)."""
        import ctypes

        from ._lib import check, lib
        coa = np.asfortranarray(co_a, float)
        cva = np.asfortranarray(cv_a, float)
        eoa = np.ascontiguousarray(eps_oa, float)
        eva = np.ascontiguousarray(eps_va, float)
        cob = np.asfortranarray(co_b, float)
        cvb = np.asfortranarray(cv_b, float)
        eob = np.ascontiguousarray(eps_ob, float)
        evb = np.ascontiguousarray(eps_vb, float)
        om = np.ascontiguousarray(omegas, float)
        wt = np.ascontiguousarray(weights, float)
        if xring_mode not in (0, 1, 2, 7, 8):
            raise ValueError("ri_drpa_uks supports xring_mode 0 (dRPA), 1 (AC-SOSEX), 2 (AXK), 7 (MP2), or 8 (fused)")
        if (eoa.ndim != 1 or eva.ndim != 1 or coa.shape != (self.nao, eoa.size) or cva.shape != (self.nao, eva.size)
                or eob.ndim != 1 or evb.ndim != 1 or cob.shape != (self.nao, eob.size) or cvb.shape != (self.nao, evb.size)
                or om.ndim != 1 or wt.shape != om.shape or not om.size):
            raise ValueError("incompatible UKS RPA orbital or quadrature dimensions")
        if eoa.size and eva.size and not eva.min() - eoa.max() > 1e-14:
            raise ValueError("UKS RPA requires a positive alpha excitation gap")
        if eob.size and evb.size and not evb.min() - eob.max() > 1e-14:
            raise ValueError("UKS RPA requires a positive beta excitation gap")
        ec_drpa = ctypes.c_double()
        ec_xring = ctypes.c_double()
        ec_os = ctypes.c_double()
        tim = np.zeros(5, float)
        check(lib().ldft_gto_rpa_uks(
            self._h,
            _ptr(coa) if eoa.size else None, ctypes.c_int(eoa.size),
            _ptr(cva) if eva.size else None, ctypes.c_int(eva.size),
            _ptr(eoa) if eoa.size else None, _ptr(eva) if eva.size else None,
            _ptr(cob) if eob.size else None, ctypes.c_int(eob.size),
            _ptr(cvb) if evb.size else None, ctypes.c_int(evb.size),
            _ptr(eob) if eob.size else None, _ptr(evb) if evb.size else None,
            _ptr(om), _ptr(wt), ctypes.c_int(len(om)), ctypes.c_int(xring_mode), ctypes.c_int(ozaki_slices),
            ctypes.byref(ec_drpa), ctypes.byref(ec_xring), ctypes.byref(ec_os), _ptr(tim)))
        tdict = {"bia": float(tim[0]), "scale": float(tim[1]), "gemm": float(tim[2]),
                 "chol": float(tim[3]), "xring": float(tim[4]), "ec_os_mp2": float(ec_os.value)}
        return float(ec_drpa.value), float(ec_xring.value), tdict
    def centres(self):
        return np.ascontiguousarray(self.mol.atom_coords()[[int(s.split()[0]) for s in self.mol.ao_labels()]])

    def giao_jk(self, mocc, dm=None, c_ext_far=None, need_j=True, need_k=True):
        """London-orbital J^(1), K^(1) of D (default 2 mocc mocc^T) and K of 2 mocc mocc^T, each (3, nao, nao).
        c_ext_far: optional raw spherical aux vector (length naux_raw) subtracted from c_fit = M^-1 (P|D) for
        exact zero-cost far-field RI embedding (V_ext_far = -sum_P (mn|P) c_ext_far[P])."""
        from ._lib import check, lib
        co = None if mocc is None else np.asfortranarray(mocc, float)
        nocc = 0 if co is None else co.shape[1]
        if need_j:
            if dm is None:
                d = np.asfortranarray(2.0 * co @ co.T) if nocc > 0 else np.zeros((self.nao, self.nao), order="F")
            else:
                d = np.asfortranarray(dm, float)
        else:
            d = None
        cext = None
        if c_ext_far is not None:
            cext = np.ascontiguousarray(c_ext_far, dtype=float).ravel()
            if cext.shape != (self.naux_raw,):
                raise ValueError(f"c_ext_far length {cext.size} != naux_raw {self.naux_raw}")
        vj = np.zeros((3, self.nao, self.nao)) if need_j else None
        vk = np.zeros((3, self.nao, self.nao)) if need_k else None
        check(lib().ldft_gto_giao_jk_ext(self._h, _opt_ptr(co), nocc, _opt_ptr(d), _ptr(self.centres()),
                                         _opt_ptr(cext), _opt_ptr(vj), _opt_ptr(vk)))
        out_j = None if vj is None else -np.ascontiguousarray(vj.transpose(0, 2, 1))
        out_k = None if vk is None else -np.ascontiguousarray(vk.transpose(0, 2, 1))
        return out_j, out_k

    def mo_tensor(self, cl, cr):
        """MO-transformed 3-index DF tensor B_{l, r, P} of shape (nL, nR, naux) on GPU."""
        import ctypes
        from ._lib import check, lib
        clf = np.asfortranarray(cl, float)
        crf = np.asfortranarray(cr, float)
        nL, nR = clf.shape[1], crf.shape[1]
        out = np.zeros((nL, nR, self.naux), dtype=float)
        if nL > 0 and nR > 0 and self.naux > 0:
            check(lib().ldft_gto_mo_ov_tensor(
                self._h, _ptr(clf), ctypes.c_int(nL), _ptr(crf), ctypes.c_int(nR), _ptr(out)))
        return out

    def giao_mo_tensor(self, cl, cr):
        """First-order AO-GIAO MO 3-index tensor G^x_{l, r, P} of shape (3, nL, nR, naux) on GPU.
        Matches omega_mu^* omega_nu = chi_mu chi_nu + i B_x (+1/2 [(R_mu - R_nu) x r]_x chi_mu chi_nu)."""
        import ctypes
        from ._lib import check, lib
        clf = np.asfortranarray(cl, float)
        crf = np.asfortranarray(cr, float)
        nL, nR = clf.shape[1], crf.shape[1]
        out = np.zeros((3, nL, nR, self.naux), dtype=float)
        if nL > 0 and nR > 0 and self.naux > 0:
            check(lib().ldft_gto_giao_mo_tensor(
                self._h, _ptr(clf), ctypes.c_int(nL), _ptr(crf), ctypes.c_int(nR),
                _ptr(self.centres()), _ptr(out)))
        return out

    def vxc_giao(self, dm=None, kind="pbe", x_scale=1.0, c_scale=1.0, factors=None, omega=0.0):
        """The GIAO XC term (3, nao, nao), antisymmetric; supports LDA, GGA, meta-GGA, and range-separated XC."""
        import ctypes

        from ._lib import check, lib
        x, y = self._factors(dm, factors)
        v = np.zeros((3, self.nao, self.nao))
        if omega != 0.0 or kind not in ("lda", "pbe"):
            check(lib().ldft_gto_vxc_giao_rs(
                self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale),
                ctypes.c_double(omega), _opt_ptr(x), _opt_ptr(y), ctypes.c_int(x.shape[1]), _ptr(v)))
        else:
            check(lib().ldft_gto_vxc_giao(
                self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale),
                _ptr(x), _ptr(y), x.shape[1], _ptr(v)))
        return np.ascontiguousarray(v.transpose(0, 2, 1))  # each block column-major

    def vxc_giao_uks(self, xa, xb, kind="pbe", x_scale=1.0, c_scale=1.0, omega=0.0):
        """Spin-polarized GIAO XC terms (va, vb), each (3, nao, nao) antisymmetric, for D_a = Xa Xa^T, D_b = Xb Xb^T."""
        import ctypes

        from ._lib import check, lib
        xaf = np.asfortranarray(xa, float)
        xbf = np.asfortranarray(xb, float)
        va = np.zeros((3, self.nao, self.nao))
        vb = np.zeros((3, self.nao, self.nao))
        if omega != 0.0 or kind not in ("lda", "pbe"):
            check(lib().ldft_gto_vxc_giao_uks_rs(
                self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale),
                ctypes.c_double(omega), _opt_ptr(xaf), ctypes.c_int(xaf.shape[1]),
                _opt_ptr(xbf), ctypes.c_int(xbf.shape[1]), _ptr(va), _ptr(vb)))
        else:
            check(lib().ldft_gto_vxc_giao_uks(
                self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale),
                _opt_ptr(xaf), xaf.shape[1], _opt_ptr(xbf), xbf.shape[1], _ptr(va), _ptr(vb)))
        return np.ascontiguousarray(va.transpose(0, 2, 1)), np.ascontiguousarray(vb.transpose(0, 2, 1))

    def vxc_giao_current_rhs(self, x, kind="r2scan", x_scale=1.0, c_scale=1.0, omega=0.0, l_oo=None):
        """Dobson c-mGGA GIAO current-density RHS V_curr[j_ext - j_p[D_oo^(1)]] (3, nao, nao, antisymmetric).

        Caches per-point current weights wt_c = w * v_tau / rho on the grid for subsequent vxc_current_kernel(0, ...).
        x: (nao, ncol) with D^(0) = x @ x.T (sqrt(2) C_o for closed-shell).
        l_oo: optional sequence of 3 arrays (nao, ncol) with D_oo^(1),x = L_oo^x x^T - x (L_oo^x)^T.
        """
        import ctypes

        from ._lib import check, lib
        xf = np.asfortranarray(x, float)
        lf = None
        if l_oo is not None:
            l_list = list(l_oo)
            assert len(l_list) == 3 and all(a.shape == xf.shape for a in l_list)
            lf = np.asfortranarray(np.hstack(l_list), float)
        v = np.zeros((3, self.nao, self.nao))
        check(lib().ldft_gto_vxc_giao_current_rhs(
            self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale),
            ctypes.c_double(omega), _opt_ptr(xf), ctypes.c_int(xf.shape[1]), _opt_ptr(lf), _ptr(v)))
        return np.ascontiguousarray(v.transpose(0, 2, 1))

    def vxc_giao_current_rhs_uks(self, xa, xb, kind="r2scan", x_scale=1.0, c_scale=1.0, omega=0.0,
                                 l_oo_a=None, l_oo_b=None):
        """Spin-polarized Dobson c-mGGA GIAO current-density RHS (va_curr, vb_curr), each (3, nao, nao) antisymmetric.

        Caches per-point wt_ca (spin=1) and wt_cb (spin=2) on the grid for vxc_current_kernel.
        """
        import ctypes

        from ._lib import check, lib
        xaf = np.asfortranarray(xa, float)
        xbf = np.asfortranarray(xb, float)
        laf = None
        if l_oo_a is not None and xaf.shape[1] > 0:
            l_list = list(l_oo_a)
            assert len(l_list) == 3 and all(a.shape == xaf.shape for a in l_list)
            laf = np.asfortranarray(np.hstack(l_list), float)
        lbf = None
        if l_oo_b is not None and xbf.shape[1] > 0:
            l_list = list(l_oo_b)
            assert len(l_list) == 3 and all(a.shape == xbf.shape for a in l_list)
            lbf = np.asfortranarray(np.hstack(l_list), float)
        va = np.zeros((3, self.nao, self.nao))
        vb = np.zeros((3, self.nao, self.nao))
        check(lib().ldft_gto_vxc_giao_current_rhs_uks(
            self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale),
            ctypes.c_double(omega), _opt_ptr(xaf), ctypes.c_int(xaf.shape[1]), _opt_ptr(laf),
            _opt_ptr(xbf), ctypes.c_int(xbf.shape[1]), _opt_ptr(lbf), _ptr(va), _ptr(vb)))
        return np.ascontiguousarray(va.transpose(0, 2, 1)), np.ascontiguousarray(vb.transpose(0, 2, 1))

    def vxc_current_kernel(self, spin, x, l_pert):
        """Dobson paramagnetic current-density CPHF kernel V_curr[j_p[D^(1)]] (3, nao, nao, antisymmetric).

        spin: 0 (RKS), 1 (UKS alpha), or 2 (UKS beta); requires a prior matching vxc_giao_current_rhs* call.
        D^(1),x = L^x x^T - x (L^x)^T where l_pert is a sequence of 3 arrays of shape x.shape.
        """
        import ctypes

        from ._lib import check, lib
        xf = np.asfortranarray(x, float)
        if xf.shape[1] == 0:
            return np.zeros((3, self.nao, self.nao), dtype=float)
        l_list = list(l_pert)
        assert len(l_list) == 3 and all(a.shape == xf.shape for a in l_list)
        lf = np.asfortranarray(np.hstack(l_list), float)
        v = np.zeros((3, self.nao, self.nao))
        check(lib().ldft_gto_vxc_current_kernel(
            self._h, ctypes.c_int(spin), _opt_ptr(xf), ctypes.c_int(xf.shape[1]), _opt_ptr(lf), _ptr(v)))
        return np.ascontiguousarray(v.transpose(0, 2, 1))

    def drpa_nmr_response(self, b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, omegas, weights):
        """GPU analytic RI-dRPA ground-state and first-order magnetic NMR response
        (Burow et al., J. Chem. Theory Comput. 10, 180 (2014)).

        Returns (P0_oo, P0_vv, Gamma0, P1_oo, P1_vv, Gamma1) matching loupdft.tenxc_nmr._drpa_response.
        """
        import ctypes

        from ._lib import check, lib
        b0 = np.ascontiguousarray(b0_ia, dtype=float)
        b1 = np.ascontiguousarray(b1_ia, dtype=float)
        eo = np.ascontiguousarray(eo_act, dtype=float)
        ev_a = np.ascontiguousarray(ev, dtype=float)
        foo = np.ascontiguousarray(f1_oo, dtype=float)
        fvv = np.ascontiguousarray(f1_vv, dtype=float)
        om = np.ascontiguousarray(omegas, dtype=float)
        wt = np.ascontiguousarray(weights, dtype=float)
        naux, noc, nv = b0.shape
        if (b1.shape != (3, naux, noc, nv) or eo.shape != (noc,) or ev_a.shape != (nv,)
                or foo.shape != (3, noc, noc) or fvv.shape != (3, nv, nv) or om.shape != wt.shape):
            raise ValueError("incompatible drpa_nmr_response array shapes")
        p0_oo = np.zeros((noc, noc), dtype=float)
        p0_vv = np.zeros((nv, nv), dtype=float)
        gam0 = np.zeros((naux, noc, nv), dtype=float)
        p1_oo = np.zeros((3, noc, noc), dtype=float)
        p1_vv = np.zeros((3, nv, nv), dtype=float)
        gam1 = np.zeros((3, naux, noc, nv), dtype=float)
        if naux > 0 and noc > 0 and nv > 0 and om.size > 0:
            check(lib().ldft_gto_drpa_nmr_response(
                self._h, ctypes.c_int(naux), ctypes.c_int(noc), ctypes.c_int(nv),
                _ptr(b0), _ptr(b1), _ptr(eo), _ptr(ev_a), _ptr(foo), _ptr(fvv),
                _ptr(om), _ptr(wt), ctypes.c_int(om.size),
                _ptr(p0_oo), _ptr(p0_vv), _ptr(gam0), _ptr(p1_oo), _ptr(p1_vv), _ptr(gam1)))
        return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1

    def mp2_nmr_response(self, b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, c_os, c_ss, max_tile_mb=0):
        """GPU memory-bounded tiled SCS-RI-MP2 ground-state and first-order magnetic NMR response
        (Gauss, J. Chem. Phys. 99, 3629 (1993); Loibl & Schutz, J. Chem. Phys. 137, 084107 (2012)).

        Returns (P0_oo, P0_vv, Gamma0, P1_oo, P1_vv, Gamma1) matching loupdft.tenxc_nmr._mp2_response.
        """
        import ctypes

        from ._lib import check, lib
        b0 = np.ascontiguousarray(b0_ia, dtype=float)
        b1 = np.ascontiguousarray(b1_ia, dtype=float)
        eo = np.ascontiguousarray(eo_act, dtype=float)
        ev_a = np.ascontiguousarray(ev, dtype=float)
        foo = np.ascontiguousarray(f1_oo, dtype=float)
        fvv = np.ascontiguousarray(f1_vv, dtype=float)
        naux, noc, nv = b0.shape
        if (b1.shape != (3, naux, noc, nv) or eo.shape != (noc,) or ev_a.shape != (nv,)
                or foo.shape != (3, noc, noc) or fvv.shape != (3, nv, nv)):
            raise ValueError("incompatible mp2_nmr_response array shapes")
        p0_oo = np.zeros((noc, noc), dtype=float)
        p0_vv = np.zeros((nv, nv), dtype=float)
        gam0 = np.zeros((naux, noc, nv), dtype=float)
        p1_oo = np.zeros((3, noc, noc), dtype=float)
        p1_vv = np.zeros((3, nv, nv), dtype=float)
        gam1 = np.zeros((3, naux, noc, nv), dtype=float)
        if naux > 0 and noc > 0 and nv > 0 and (float(c_os) != 0.0 or float(c_ss) != 0.0):
            check(lib().ldft_gto_mp2_nmr_response(
                self._h, ctypes.c_int(naux), ctypes.c_int(noc), ctypes.c_int(nv),
                _ptr(b0), _ptr(b1), _ptr(eo), _ptr(ev_a), _ptr(foo), _ptr(fvv),
                ctypes.c_double(c_os), ctypes.c_double(c_ss), ctypes.c_int(max_tile_mb),
                _ptr(p0_oo), _ptr(p0_vv), _ptr(gam0), _ptr(p1_oo), _ptr(p1_vv), _ptr(gam1)))
        return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1

    def giao_k_mat(self, dm):
        """Single-pass exact FP64 GIAO exchange K^(1),x[M] (3, nao, nao) for any real symmetric AO matrix M."""
        from ._lib import check, lib
        d = np.asfortranarray(0.5 * (np.asarray(dm, dtype=float) + np.asarray(dm, dtype=float).T), float)
        vk = np.zeros((3, self.nao, self.nao), dtype=float)
        check(lib().ldft_gto_giao_k_mat(self._h, _ptr(d), _ptr(self.centres()), _ptr(vk)))
        return -np.ascontiguousarray(vk.transpose(0, 2, 1))

    def gamma_lagrangian_nmr(self, co, co_act, c_core, cv, c1, gam0, gam1):
        """AO-contracted GPU 3-index correlated NMR Lagrangian L^Gamma_{aI} and L^Gamma_{ic} (0th & 1st order)
        without forming the O(naux * nv^2) virtual-virtual B_{P,ab} tensor."""
        import ctypes

        from ._lib import check, lib
        cof = np.asfortranarray(co, float)
        co_af = np.asfortranarray(co_act, float)
        cc_f = np.asfortranarray(c_core, float)
        cvf = np.asfortranarray(cv, float)
        c1_cm = np.ascontiguousarray(np.asarray(c1, dtype=float).transpose(0, 2, 1))
        g0 = np.ascontiguousarray(gam0, dtype=float)
        g1 = np.ascontiguousarray(gam1, dtype=float)
        nocc = cof.shape[1]
        noc = co_af.shape[1]
        ncore = cc_f.shape[1]
        nv = cvf.shape[1]
        l0_ai = np.zeros((nv, nocc), dtype=float)
        l1_ai = np.zeros((3, nv, nocc), dtype=float)
        l0_ic = np.zeros((noc, ncore), dtype=float)
        l1_ic = np.zeros((3, noc, ncore), dtype=float)
        if self.naux > 0 and noc > 0 and nv > 0 and nocc > 0:
            check(lib().ldft_gto_gamma_lagrangian_nmr(
                self._h,
                _opt_ptr(cof), ctypes.c_int(nocc),
                _opt_ptr(co_af), ctypes.c_int(noc),
                _opt_ptr(cc_f), ctypes.c_int(ncore),
                _opt_ptr(cvf), ctypes.c_int(nv),
                _ptr(c1_cm), _ptr(g0), _ptr(g1), _ptr(self.centres()),
                _opt_ptr(l0_ai), _opt_ptr(l1_ai), _opt_ptr(l0_ic), _opt_ptr(l1_ic)))
        return l0_ai, l1_ai, l0_ic, l1_ic

    def fxc_set_ref(self, x0):
        """Cache ground-state grid density (rho_0, grad rho_0, tau_0) of D_0 = x0 @ x0.T for fxc_apply / fxc_giao."""
        import ctypes

        from ._lib import check, lib
        xf = np.asfortranarray(x0, float)
        check(lib().ldft_gto_fxc_set_ref(self._h, _opt_ptr(xf), ctypes.c_int(xf.shape[1])))

    def fxc_apply(self, kind="pbe", x_scale=1.0, c_scale=1.0, omega=0.0, dx=None, dy=None, dm_delta=None, h=1e-6,
                  proj_right=False):
        """Fused single-pass GPU central-FD f_xc[delta_D] reusing cached fxc_set_ref density and phi_cache_.

        Pass either (dx, dy) for delta_D = dx @ dy.T + dy @ dx.T, or symmetric AO matrix dm_delta.
        When proj_right=True (factor mode only), returns (f_xc[delta_D] @ dy) directly (nao, ncol).
        """
        import ctypes

        from ._lib import check, lib
        if dm_delta is not None:
            if proj_right:
                raise ValueError("proj_right=True requires (dx, dy) factor mode")
            v = np.zeros((self.nao, self.nao), order="F")
            dmf = np.asfortranarray(0.5 * (np.asarray(dm_delta, float) + np.asarray(dm_delta, float).T), float)
            check(lib().ldft_gto_fxc_apply(
                self._h, ctypes.c_int(self._KINDS[kind]), ctypes.c_double(x_scale), ctypes.c_double(c_scale),
                ctypes.c_double(omega), _ptr(dmf), None, ctypes.c_int(0), ctypes.c_double(h), ctypes.c_int(0),
                _ptr(v)))
        else:
            dxf = np.asfortranarray(dx, float)
            dyf = dxf if dy is None else np.asfortranarray(dy, float)
            if dxf.shape != dyf.shape or dxf.shape[0] != self.nao:
                raise ValueError("incompatible fxc_apply factor shapes")
            v = np.zeros((self.nao, dxf.shape[1]) if proj_right else (self.nao, self.nao), order="F")
            check(lib().ldft_gto_fxc_apply(
                self._h, ctypes.c_int(self._KINDS[kind]), ctypes.c_double(x_scale), ctypes.c_double(c_scale),
                ctypes.c_double(omega), _opt_ptr(dxf), _opt_ptr(dyf), ctypes.c_int(dxf.shape[1]),
                ctypes.c_double(h), ctypes.c_int(1 if proj_right else 0), _opt_ptr(v)))
        return np.ascontiguousarray(v)

    def fxc_giao(self, dm_delta, kind="pbe", x_scale=1.0, c_scale=1.0, omega=0.0, h=1e-6):
        """Fused single-pass GPU central-FD dV_xc^(1),x/dD [dm_delta] (3, nao, nao) antisymmetric."""
        import ctypes

        from ._lib import check, lib
        dmf = np.asfortranarray(0.5 * (np.asarray(dm_delta, float) + np.asarray(dm_delta, float).T), float)
        v = np.zeros((3, self.nao, self.nao), dtype=float)
        check(lib().ldft_gto_fxc_giao(
            self._h, ctypes.c_int(self._KINDS[kind]), ctypes.c_double(x_scale), ctypes.c_double(c_scale),
            ctypes.c_double(omega), _ptr(dmf), ctypes.c_double(h), _ptr(v)))
        return np.ascontiguousarray(v.transpose(0, 2, 1))
