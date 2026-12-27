"""Gaussian basis sets for the native molecular engine (PLAN.md section 14).

PySCF parses basis sets and ECPs on the host; the engine takes the shells as flat arrays."""

import os
from functools import cached_property, lru_cache
from typing import NamedTuple

import numpy as np

# libcint's extra factor of Cartesian s and p functions (CINTcommon_fac_sp)
_COMMON_FAC = (0.282094791773878143, 0.488602511902919921, 1.0)


def shells_from_mol(mol, prim_offset=0):
    """Shells of a PySCF Mole, general contractions split into one shell per contraction (the AO order is
    PySCF's): (ints (nshell, 3) [l, nprim, prim offset], doubles (nshell, 4) [x, y, z, fac], exps, coefs)."""
    from pyscf.gto import mole

    # libcint stores contraction-major coefficients but shares primitive
    # exponents. Gather the flat arrays directly, including radial normalization.
    nctr = mol._bas[:, mole.NCTR_OF]
    shell = np.repeat(np.arange(mol.nbas), nctr)
    bas = mol._bas[shell]
    count = bas[:, mole.NPRIM_OF]
    start = np.cumsum(count) - count
    ctr = np.arange(len(shell)) - (np.cumsum(nctr) - nctr)[shell]
    ints = np.empty((len(shell), 3), np.int32)
    ints[:, 0], ints[:, 1], ints[:, 2] = bas[:, mole.ANG_OF], count, start + prim_offset
    dbls = np.empty((len(shell), 4))
    dbls[:, :3] = mol.atom_coords()[bas[:, mole.ATOM_OF]]
    dbls[:, 3] = np.choose(np.minimum(ints[:, 0], 2), _COMMON_FAC)
    owner = np.repeat(np.arange(len(shell)), count)
    primitive = np.arange(len(owner)) - start[owner]
    exps = mol._env[bas[:, mole.PTR_EXP][owner] + primitive]
    coefs = mol._env[(bas[:, mole.PTR_COEFF] + ctr * count)[owner] + primitive]
    return ints, dbls, exps, coefs


@lru_cache(maxsize=12)
def _angular_blocks(lmax):
    """One immutable transform per angular momentum, not a dense molecular matrix."""
    from pyscf.gto import cart2sph

    blocks = np.concatenate([cart2sph(l, normalized="sp").ravel() for l in range(lmax + 1)])
    blocks.flags.writeable = False
    return blocks


def _ptr(a, t="d"):
    import ctypes
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double if t == "d" else ctypes.c_int))


def _opt_ptr(a, t="d"):
    import ctypes
    ctype = ctypes.c_double if t == "d" else ctypes.c_int
    if a is None or a.size == 0:
        return ctypes.POINTER(ctype)()
    return a.ctypes.data_as(ctypes.POINTER(ctype))


_REG_KINDS = {"none": 0, "kappa": 1, "sigma2_p1": 2, "sigma2_p2": 3}


def _parse_reg_kind(reg_kind) -> int:
    if isinstance(reg_kind, str):
        key = reg_kind.strip().lower()
        if key not in _REG_KINDS:
            raise ValueError(f"reg_kind must be one of {tuple(_REG_KINDS)} or 0..3, got {reg_kind!r}")
        return _REG_KINDS[key]
    rk = int(reg_kind)
    if rk not in (0, 1, 2, 3):
        raise ValueError(f"reg_kind must be 0..3, got {reg_kind!r}")
    return rk


def _bind_thc_api(c_lib):
    """Idempotently register exact ctypes argtypes/restype for the AO-LS-THC and sigma^2-Laplace C API."""
    if getattr(c_lib, "_ldft_thc_api_bound", False):
        return c_lib
    import ctypes

    vp, ci, cd = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    sigs = {
        "ldft_gto_thc_new": (
            [vp, ci, vp, vp, vp, cd, cd, cd, cd, ci, vp],
            ci,
        ),
        "ldft_gto_thc_free": ([vp], None),
        "ldft_gto_thc_info": ([vp, vp, vp], ci),
        "ldft_gto_df_sigma2_os_mp2": (
            [vp, vp, ci, vp, ci, vp, vp, ci, cd, ci, ci, vp, vp],
            ci,
        ),
        "ldft_gto_df_sigma2_os_mp2_uks": (
            [vp, vp, ci, vp, ci, vp, vp, vp, ci, vp, ci, vp, vp, ci, cd, ci, ci, vp, vp],
            ci,
        ),
        "ldft_gto_thc_lr_rpa_xring": (
            [vp, vp, ci, vp, ci, vp, vp, vp, vp, ci, cd, ci, ci, ci, vp, vp, vp, vp, vp],
            ci,
        ),
        "ldft_gto_thc_lr_rpa_xring_uks": (
            [vp, vp, ci, vp, ci, vp, vp, vp, ci, vp, ci, vp, vp, vp, vp, ci, ci, ci, ci, vp, vp, vp, vp, vp],
            ci,
        ),
        "ldft_gto_thc_sr_cross_mp2": (
            [vp, vp, ci, vp, ci, vp, vp, ci, cd, cd, ci, ci, vp, vp, vp, vp],
            ci,
        ),
        "ldft_gto_thc_sr_cross_mp2_uks": (
            [vp, vp, ci, vp, ci, vp, vp, vp, ci, vp, ci, vp, vp, ci, cd, ci, ci, vp, vp, vp, vp],
            ci,
        ),
        "ldft_gto_thc_drpa_grad_dz": (
            [vp, vp, ci, vp, ci, vp, vp, vp, vp, ci, cd, ci, vp, vp, vp, vp],
            ci,
        ),
        "ldft_gto_thc_drpa_grad_dz_uks": (
            [vp, vp, ci, vp, ci, vp, vp, vp, ci, vp, ci, vp, vp, vp, vp, ci, ci, vp, vp, vp, vp, vp, vp],
            ci,
        ),
        "ldft_gto_thc_nmr_response": (
            [vp, vp, ci, vp, ci, vp, vp, vp, vp, vp, vp, vp, vp, ci, cd, ci, vp, vp, vp, vp],
            ci,
        ),
        "ldft_gto_thc_nmr_response_uks": (
            [
                vp,
                vp, ci, vp, ci, vp, vp, vp, vp, vp, vp,
                vp, ci, vp, ci, vp, vp, vp, vp, vp, vp,
                vp, vp, ci, ci,
                vp, vp, vp, vp, vp, vp, vp, vp,
            ],
            ci,
        ),
    }
    for name, (argtypes, restype) in sigs.items():
        fn = getattr(c_lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    opt_sigs = {
        "ldft_gto_thc_new_ex": ([vp, ci, vp, vp, vp, cd, cd, cd, cd, ci, ci, vp], ci),
        "ldft_gto_thc_info_ex": ([vp, vp, vp, vp, vp], ci),
        "ldft_gto_arena_stats": ([vp, vp, vp, vp], ci),
        "ldft_gto_arena_reset_high_water": ([vp], ci),
    }
    for name, (argtypes, restype) in opt_sigs.items():
        fn = getattr(c_lib, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = restype
    c_lib._ldft_thc_api_bound = True
    return c_lib


def _thc_lib():
    from ._lib import lib
    return _bind_thc_api(lib())


def _parse_response_gpu_ids(response_gpus):
    if response_gpus is None:
        return None
    from .gto_mgpu import parse_gpus
    ids = np.ascontiguousarray(parse_gpus(response_gpus), dtype=np.int32)
    if not 1 <= ids.size <= 1024:
        raise ValueError("response_gpus requires 1..1024 ranks")
    return ids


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


def _screened_fit_pairs(mol, si, sd, e, c, ad, min_cols):
    """Conservative vectorized mirror of gto_df.cu:screened_pairs + gto_fit.cuh:fit_rows.
    Returns (np_resident, np_full); never underestimates the native resident row count."""
    n = int(mol.nao)
    np_full = n * (n + 1) // 2
    nsh = len(si)
    if nsh == 0 or len(ad) == 0 or min_cols <= 0:
        return np_full, np_full
    cfac = float(np.max(np.abs(ad[:, 3])))
    if cfac <= 0.0:
        return np_full, np_full
    ls = si[:, 0]
    nprims = si[:, 1]
    prims = si[:, 2]
    nsp = ((ls + 1) * (ls + 2) // 2) if mol.cart else (2 * ls + 1)
    pmax = int(nprims.max())
    facs = np.abs(sd[:, 3])
    ep = np.full((nsh, pmax), np.inf, dtype=float)
    cp = np.zeros((nsh, pmax), dtype=float)
    for s in range(nsh):
        p0, np_s = int(prims[s]), int(nprims[s])
        ep[s, :np_s] = e[p0:p0 + np_s]
        cp[s, :np_s] = np.abs(c[p0:p0 + np_s]) * facs[s]
    amin = ep.min(axis=1)
    cmax = cp.max(axis=1)
    centers = sd[:, :3]
    diff = centers[:, None, :] - centers[None, :, :]
    r2 = np.einsum("ijk,ijk->ij", diff, diff)
    mu_min = (amin[:, None] * amin[None, :]) / (amin[:, None] + amin[None, :])
    ub = np.exp(-mu_min * r2) * (cmax[:, None] * cmax[None, :]) * cfac
    cand_a, cand_b = np.nonzero(np.tril(ub >= 0.45e-15))
    count = 0
    for k0 in range(0, len(cand_a), 8192):
        aa = cand_a[k0:k0 + 8192]
        bb = cand_b[k0:k0 + 8192]
        ea = ep[aa, :, None]
        eb = ep[bb, None, :]
        ca = cp[aa, :, None]
        cb = cp[bb, None, :]
        with np.errstate(over="ignore", invalid="ignore"):
            mu = (ea * eb) / (ea + eb)
            v = np.exp(-mu * r2[aa, bb, None, None]) * (ca * cb) * cfac
        v = np.where(np.isfinite(v), v, 0.0)
        keep = np.max(v, axis=(1, 2)) >= 0.49e-15
        ak = aa[keep]
        bk = bb[keep]
        diag = ak == bk
        count += int(np.sum(np.where(diag, nsp[ak] * (nsp[ak] + 1) // 2, nsp[ak] * nsp[bk])))
    if count > 0 and count * 5 <= np_full * 4 and (np_full - count) * min_cols * 8 >= (np_full + count) * 4 + 512:
        return count, np_full
    return np_full, np_full


def _dense_plan_single(n, aux, occ, room, host_room, host_b, host_work, direct, cap, grid, unpack, *,
                       scf_only=False, res_col=None, need_cubic=True, aux_raw=None, skip_metric=False):
    col = 4 * n * (n + 1)
    rcol = col if res_col is None else res_col
    row_map = (4 * (n * (n + 1) // 2) + 4 * (rcol // 8) + 4096) if (res_col is not None and res_col < col) else 0
    araw = aux if aux_raw is None else aux_raw
    block = max(1, min(aux, unpack // (8 * n * n)))
    metric_work = (8 * aux * araw + (64 << 20)) if skip_metric else (24 * araw**2)
    slack = 500_000_000 if need_cubic else 350_000_000
    base = 3 * min(unpack, 8 * aux * n * n) + metric_work + slack + grid
    cubic = 8 * n * aux * occ
    res_b = aux * rcol + row_map
    if need_cubic:
        wh = host_work == "1" or (host_work == "auto" and res_b + base + 2 * cubic > room)
        work = base + (_GIB if wh else 2 * cubic)
    else:
        wh = host_work == "1"
        work = base + (0 if wh else min(cubic, 256 << 20))
    budget = room - work
    can_store = budget >= res_b and (cap is None or cap >= aux * rcol)
    cols = aux if host_b == "0" or (host_b == "auto" and can_store) else 0
    if cols == aux:
        arena = work + res_b
        host = (1 if scf_only else 2) * cubic if wh else 0
    else:
        stage = 0 if os.environ.get("LOUPDFT_GTO_STAGE") == "0" else 2 * rcol * block
        if host_b == "auto":
            b_rem = budget - stage - row_map
            if cap is not None:
                b_rem = min(b_rem, cap)
            cols = min(aux, max(0, b_rem // max(1, rcol * block)) * block)
        work += stage
        arena = work + row_map + rcol * cols
        host = rcol * (aux - cols) + ((1 if scf_only else 2) * cubic if wh else 0)
    stored = _Placement(cols, wh, False, arena, host)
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


def _dense_plan_with_unpack(n, aux, occ, room, host_room, host_b, host_work, direct, cap, grid, *,
                            scf_only=False, res_col=None, need_cubic=True, shrink_unpack=False,
                            aux_raw=None, skip_metric=False, unpack_cap=None):
    """Mirror the native unpack-block rounding, two staging slots and simultaneous BY / BC'.
    When shrink_unpack is True and LOUPDFT_GTO_UNPACK_MB is unset, shrink unpack dynamically so
    stored B stays device-resident (or fits cleanly in tight room without arena > room OOM)."""
    env_ub = os.environ.get("LOUPDFT_GTO_UNPACK_MB")
    unpack0 = int(float(env_ub if env_ub is not None else "1024") * 2**20)
    if unpack_cap is not None and env_ub is None:
        unpack0 = min(unpack0, int(unpack_cap))
    min_u = min(unpack0, max(16 * n * n, 64 << 20))
    kw = dict(scf_only=scf_only, res_col=res_col, need_cubic=need_cubic,
              aux_raw=aux_raw, skip_metric=skip_metric)
    if not shrink_unpack or env_ub is not None:
        return _dense_plan_single(n, aux, occ, room, host_room, host_b, host_work, direct, cap, grid, unpack0, **kw), unpack0
    cands = []
    for mb in (1024, 768, 512, 256, 128, 64, 32):
        u = min(unpack0, mb << 20)
        if u >= min_u and u not in cands:
            cands.append(u)
    if min_u not in cands:
        cands.append(min_u)
    best = None
    for u in cands:
        p = _dense_plan_single(n, aux, occ, room, host_room, host_b, host_work, direct, cap, grid, u, **kw)
        if p.fits(room, host_room) and p.cols == aux:
            return p, u
        if best is None:
            best = (p, u)
        else:
            bp, _ = best
            p_ok, bp_ok = p.fits(room, host_room), bp.fits(room, host_room)
            if (p_ok and not bp_ok) or (p_ok == bp_ok and p.cols > bp.cols) or (
                not p_ok and not bp_ok and p.arena < bp.arena
            ):
                best = (p, u)
    return best


def _dense_plan(n, aux, occ, room, host_room, host_b, host_work, direct, cap, grid, *, scf_only=False):
    """Mirror the native unpack-block rounding, two staging slots and simultaneous BY / BC'."""
    return _dense_plan_with_unpack(n, aux, occ, room, host_room, host_b, host_work, direct, cap, grid,
                                   scf_only=scf_only)[0]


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
    per_cart = 8 * (3 * nc * (nc + 1) // 2 + 4 * n**2 + 3.5 * n * occ)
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
    (PySCF's AO order and representation). B = W (Q|mn) with W the pseudo-inverse square root of the metric
    over eigenvalues above `lindep` (PySCF's linear-dependence threshold)."""

    def __init__(self, mol, auxmol, arena_gib=None, lindep=1e-9, grid_gib=1.0,
                 fit_method=None, ldf_rdom=None, ldf_pcut=None, omega=0.0, compress=0.0, *, gpus=None, _profile=None,
                 _require_stored=False, _prepare_giao=False, _prepare_core=False, _start_workers=None,
                 _need_cubic=True, _room_cap=None, _unpack_mb=None, _wfit_pre=None, _np_res=None, _exchange=None,
                 _window=None, _window_j=None, _window_pre=None, _nmr_fast_opts=None):
        import ctypes

        from ._lib import check, lib
        from .gto_mgpu import _metric_scratch, mgpu_arena_gib, parse_gpus
        auto_arena = arena_gib is None
        self.mol, self.auxmol, self.omega = mol, auxmol, float(omega)
        self.gpus = parse_gpus(gpus)
        distributed = len(self.gpus) > 1
        self.exchange_stats = None
        if _window is not None or _window_j is not None:
            if (distributed or self.omega or compress or fit_method != "dense" or _exchange is not None
                    or _wfit_pre is not None or (_window is not None and _window_j is not None)):
                raise ValueError("the common Coulomb window needs uncompressed dense single-GPU RI")
        if _window_j is not None:
            if (not _window_j._h or not hasattr(_window_j, "_window_scale") or _window_j.mol is not mol
                    or _window_j.auxmol is not auxmol or not _window_j._in_core_df or _window_j.gpus != self.gpus):
                raise ValueError("window K must share J's basis and resident columns")
            self._window_j = _window_j
        if _exchange is not None:
            full, a, tol, cutoff = _exchange
            if (distributed or full.mol is not mol or full.auxmol is not auxmol
                    or not full._in_core_df or not full._h):
                raise ValueError("combined exchange requires a resident single-GPU common Coulomb fit")
            self._exchange_j = full
        # Stand-alone auto is exact. Only NativeRKS can supply an eligible profile.
        if fit_method is None:
            fit_method = os.environ.get("LOUPDFT_GTO_FIT", "dense")
        fit_method = str(fit_method).lower().strip()
        if fit_method not in ("auto", "dense", "local"):
            raise ValueError(f"fit_method must be 'auto', 'dense' or 'local', got {fit_method!r}")
        if self.omega != 0.0 or compress > 0.0:
            if fit_method == "local":
                raise ValueError("local DF does not support range-separated omega or spectral compression")
            _profile = None
        self.fit_method = "local" if fit_method == "local" else "dense"
        self.auto_reason = None
        si, sd, e, c = shells_from_mol(mol)
        ai, ad, ae, ac = shells_from_mol(auxmol)
        self.nao, self.naux = mol.nao, auxmol.nao
        n, aux, occ = self.nao, self.naux, max(1, mol.nelectron // 2)
        col = 4 * n * (n + 1)
        grid = int(grid_gib * _GIB)
        cubic = 8 * n * aux * occ
        plan_aux = aux
        wfit_pre = None
        unpack_override = None

        def create(rdom_bohr=0.0, pcut=0.0):
            h = ctypes.c_void_p()
            ids = ",".join(map(str, self.gpus)).encode()
            orb = None if mol.cart else _ptr(_angular_blocks(int(si[:, 0].max())))
            aux_map = None if auxmol.cart else _ptr(_angular_blocks(int(ai[:, 0].max())))
            # Shell conversion and per-device placement need the GIL between
            # calls. Start independent SCF work at the long native call instead.
            if _start_workers is not None:
                _start_workers()
            check(lib().ldft_gto_create_blocks(
                len(si), _ptr(si, "i"), _ptr(sd), _ptr(e), _ptr(c), orb, n,
                len(ai), _ptr(ai, "i"), _ptr(ad), _ptr(ae), _ptr(ac), aux_map, aux,
                ctypes.c_char_p(ids), ctypes.c_double(arena_gib), ctypes.c_double(self.omega),
                int(self.fit_method == "local"), ctypes.c_double(rdom_bohr), ctypes.c_double(pcut),
                ctypes.c_double(lindep), ctypes.byref(h)))
            return h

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
            arena_gib = mgpu_arena_gib(mol, auxmol, self.gpus, si, ai, arena_gib, grid_gib, omega=self.omega)
            self._h = create()
        else:
            gpu = self.gpus[0] if self.gpus else -1
            free, total = ctypes.c_double(), ctypes.c_double()
            check(lib().ldft_gpu_mem_info_on(gpu, ctypes.byref(free), ctypes.byref(total)))
            room = int((free.value - max(1, 0.1 * total.value)) * _GIB)
            local_arena = 24 * aux**2 + max(min(3.5 * _GIB, 2.5 * cubic),
                                           min(2 * _GIB, 24 * n**2 * min(aux, 256))) + 400_000_000 + grid
            if self.fit_method == "dense":
                if _wfit_pre is not None:
                    wfit_pre = np.ascontiguousarray(_wfit_pre, dtype=float)
                    plan_aux = int(wfit_pre.shape[0])
                elif compress > 0.0 and self.omega >= 0.0:
                    # Pre-compute the smooth-kernel metric eigenbasis on CPU before arena sizing so
                    # _dense_plan budgets for the compressed auxiliary rank naux_eff, not naux_raw.
                    if self.omega != 0.0:
                        with auxmol.with_range_coulomb(self.omega):
                            m_pre = auxmol.intor("int2c2e")
                    else:
                        m_pre = auxmol.intor("int2c2e")
                    w_pre, v_pre = np.linalg.eigh(m_pre)
                    thr_pre = max(float(compress), float(lindep))
                    keep_pre = w_pre > thr_pre
                    if not np.any(keep_pre):
                        keep_pre[-1] = True
                    plan_aux = int(np.sum(keep_pre))
                    if plan_aux < aux:
                        wfit_pre = np.ascontiguousarray((v_pre[:, keep_pre] / np.sqrt(w_pre[keep_pre])).T)
                    del m_pre, w_pre, v_pre
                if _np_res is not None:
                    np_res = int(_np_res)
                else:
                    np_res, _ = _screened_fit_pairs(mol, si, sd, e, c, ad, plan_aux)
                res_col = 8 * np_res
                host_avail = _host_available_bytes()
                # Metric factorization, DIIS and GIAO. Nuclear operators are contracted on device.
                host_base = 80 * aux**2 + 320 * n**2
                host_room = None if host_avail is None else int(0.8 * host_avail) - host_base
                eff_dir = "0" if (dir_env == "auto" and (_require_stored or compress > 0.0)) else dir_env
                shrink_u = (eff_dir == "0")
                u_cap = None if _unpack_mb is None else int(float(_unpack_mb) * 2**20)
                eff_room = room if _room_cap is None else min(room, int(_room_cap))
                plan_kw = dict(scf_only=_profile == "scf", res_col=res_col, need_cubic=_need_cubic,
                               shrink_unpack=shrink_u, aux_raw=aux, skip_metric=(wfit_pre is not None),
                               unpack_cap=u_cap)
                plan, unpack_used = _dense_plan_with_unpack(
                    n, plan_aux, occ, eff_room, host_room, mode, hw_env, eff_dir, cap, grid, **plan_kw)
                if _room_cap is not None and eff_room < room and (
                    plan.cols < plan_aux or not plan.fits(eff_room, host_room)
                ):
                    plan, unpack_used = _dense_plan_with_unpack(
                        n, plan_aux, occ, room, host_room, mode, hw_env, eff_dir, cap, grid, **plan_kw)
                if ((plan.direct and dir_env == "auto")
                        or (plan.cols < plan_aux and mode == "auto" and cap is None)
                        or (shrink_u and not plan.fits(room, host_room))):
                    # Reclaim uncollected Python handles and pooled Device arenas before spilling B to
                    # host or falling back to direct/local mode (avoids false direct-mode errors on 16 GB GPUs).
                    import gc
                    from ._lib import release_cached_devices

                    gc.collect()
                    release_cached_devices()
                    check(lib().ldft_gpu_mem_info_on(gpu, ctypes.byref(free), ctypes.byref(total)))
                    room = int((free.value - max(1, 0.1 * total.value)) * _GIB)
                    eff_room = room if _room_cap is None else min(room, int(_room_cap))
                    plan, unpack_used = _dense_plan_with_unpack(
                        n, plan_aux, occ, eff_room, host_room, mode, hw_env, eff_dir, cap, grid, **plan_kw)
                    if _room_cap is not None and eff_room < room and (
                        plan.cols < plan_aux or not plan.fits(eff_room, host_room)
                    ):
                        plan, unpack_used = _dense_plan_with_unpack(
                            n, plan_aux, occ, room, host_room, mode, hw_env, eff_dir, cap, grid, **plan_kw)
                if (os.environ.get("LOUPDFT_GTO_UNPACK_MB") is None
                        and (shrink_u or u_cap is not None) and unpack_used < (1024 << 20)):
                    unpack_override = f"{unpack_used / 2**20:.3f}"
                if (_profile and plan.direct and host_room is not None and host_room >= 0
                        and not plan.fits(room, host_room) and _matches_pcsseg2(mol)):
                    rescue = _rescue_plan(_profile, n, aux, occ, mol.nao_cart(), int(ai[:, 0].max()), grid,
                                          local_arena, room, host_room, lambda: _local_bound(mol, auxmol, 1.8))
                    if rescue:
                        local_arena = rescue.arena
                        self.fit_method = "local"
                        self.auto_reason = "stored and direct DF exceed memory budget"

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
                    scratch = _giao_arena(n, aux, occ, mol.nao_cart(), int(ai[:, 0].max()), grid)
                    local_arena = max(local_arena, scratch + cubic, 2 * cubic + grid + 24 * aux**2)
                arena_gib = local_arena / _GIB
            self._h = create(rdom_bohr, pcut)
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
            self._h = create()
            if self.direct:
                check(lib().ldft_gto_set_direct(self._h, 1))
            if self.work_host:
                check(lib().ldft_gto_set_work_host(self._h, 1))
            if os.environ.get("LOUPDFT_GTO_PROFILE"):
                print(f"[gto] placement: {'direct (B recomputed)' if self.direct else 'B stored'}, work arrays "
                      f"{'host' if self.work_host else 'device'}, arena {arena_gib:.2f} GiB", flush=True)
            if not self.direct and self.b_device_cols < plan_aux:
                check(lib().ldft_gto_set_b_device_cols(self._h, self.b_device_cols))
        if _nmr_fast_opts is not None:
            self.set_nmr_fast_opts(*_nmr_fast_opts)
        self.naux_raw = self.naux
        wfit = None
        cholesky = os.environ.get("LOUPDFT_GTO_CHOLESKY_W", "1") != "0"
        # Amortize the solver setup only for large, uncompressed Coulomb fits.
        device_factor = (cholesky and _window is None and _window_j is None and _window_pre is None
                         and self.fit_method == "dense" and self.naux >= 512 and compress <= 0.0 and self.omega == 0.0)
        built = False
        self._fused_giao = False
        self._prepared_core = None
        prev_unpack_env = os.environ.get("LOUPDFT_GTO_UNPACK_MB")
        if unpack_override is not None:
            os.environ["LOUPDFT_GTO_UNPACK_MB"] = unpack_override
        try:
            if _window_j is not None:
                if self.direct or self.work_host:
                    raise MemoryError("common window requires resident exchange work")
                check(lib().ldft_gto_window_view(self._h, _window_j._h, _ptr(_window_j._window_scale)))
                built = True
            if not built and _window_pre is not None:
                if self.direct or self.work_host or self.b_device_cols < self.naux:
                    raise MemoryError("common window requires a resident Coulomb fit")
                wfit = np.ascontiguousarray(_window_pre[0], dtype=np.float64)
                self._window_scale = np.ascontiguousarray(_window_pre[1], dtype=np.float64)
                if wfit.shape != (self.naux, self.naux) or self._window_scale.shape != (self.naux,):
                    raise ValueError("precomputed common window shape does not match auxiliary basis")
                check(lib().ldft_gto_build_window(self._h, ctypes.c_double(0.0), ctypes.c_double(0.0),
                                                   ctypes.c_double(0.0), ctypes.c_double(0.0),
                                                   _ptr(wfit), _ptr(self._window_scale)))
                built = True
            if _exchange is not None:
                values = np.empty(10)
                check(lib().ldft_gto_build_exchange(self._h, full._h, ctypes.c_double(a),
                                                     ctypes.c_double(cutoff), ctypes.c_double(tol), _ptr(values)))
                primary, rank, full_rank = map(int, values[:3])
                self.naux = primary + rank
                self.exchange_stats = dict(
                    primary_rank=primary, residual_rank=rank, residual_full_rank=full_rank,
                    discarded_fraction=float(values[3]), residual_trace=float(values[4]),
                    discarded_trace=float(values[5]), discarded_spectral_norm=float(values[6]),
                    discarded_frobenius_norm=float(values[7]), discarded_pair_rms=float(values[7]) / n**2,
                    factor_bytes=int(values[8]), derivative_map_bytes=int(values[9]),
                    retained_j_bytes=full.sparse_bytes, total_factor_bytes=full.sparse_bytes + int(values[8]),
                    # The rank-matched baseline uses the same common-shell LR support.
                    # Legacy lr_compress=0 additionally stores zero-padded LR columns.
                    baseline_factor_bytes=8 * np_res * (primary + full_rank),
                    unpruned_split_factor_bytes=16 * np_res * primary,
                    exchange_residual_tol=tol, lr_metric_cutoff=cutoff,
                )
                built = True
            if device_factor:
                # Shielding consumes the device factor, not the host metric.
                # Only defer when regenerating it fits inside one planned FP64
                # unpack panel, even with B and the occupied factors still live.
                defer = False
                if _prepare_giao and auto_arena and self._in_core_df:
                    unpack = int(float(os.environ.get("LOUPDFT_GTO_UNPACK_MB", "1024")) * 2**20)
                    pb = min(aux // max(1, len(self.gpus)), 65535, max(1, unpack // (8 * n * n)))
                    defer = _metric_scratch(len(ai), auxmol.nao_cart(), aux) + 4 * 256 <= 8 * n * n * pb
                out = None
                if not defer:
                    self.metric = np.empty((aux, aux))
                    out = _ptr(self.metric)
                accepted, prepared = ctypes.c_int(), ctypes.c_int()
                args = (self._h, out, ctypes.c_double(lindep), ctypes.byref(accepted))
                fuse = distributed and _prepare_giao and os.environ.get("LOUPDFT_GTO_FUSE_GIAO") == "1"
                if distributed and _prepare_core:
                    self._prepared_core = np.empty((8, self.nao, self.nao))
                    check(lib().ldft_gto_build_cholesky_core(*args, ctypes.byref(prepared) if fuse else None,
                                                            *self._core_args(self._prepared_core)))
                elif fuse:
                    check(lib().ldft_gto_build_cholesky_giao(*args, ctypes.byref(prepared)))
                else:
                    check(lib().ldft_gto_build_cholesky(*args))
                self._fused_giao = bool(prepared.value)
                built = bool(accepted.value)
            if not built and wfit_pre is not None:
                wfit = wfit_pre
                check(lib().ldft_gto_build_df_compressed(self._h, _ptr(wfit), ctypes.c_int(plan_aux)))
                self.naux = plan_aux
                if distributed:
                    self.b_device_cols = plan_aux
                built = True
            if not built:
                m = self.metric  # includes the spectral fallback on rejected pivots
            if not built and compress > 0.0:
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
                    self.naux = naux_eff
                    if distributed:
                        self.b_device_cols = naux_eff
                    built = True
            if not built:
                if cholesky and not device_factor:
                    # W = L^-1 (M = L L^T): W^T W = M^-1 as for M^-1/2, half the flops in B <- B_raw W^T. Only when
                    # the metric is far from linear dependence (smallest pivot^2 / largest diagonal > 1e3 lindep).
                    import scipy.linalg
                    try:
                        lo = scipy.linalg.cholesky(m, lower=True)
                        piv = np.diag(lo) ** 2
                        if piv.min() > 1e3 * lindep * max(1.0, np.diag(m).max()):
                            # Use the same factorization at every rank count.
                            rhs = np.eye(self.naux, order="F")
                            wfit = np.ascontiguousarray(scipy.linalg.solve_triangular(
                                lo, rhs, lower=True, overwrite_b=True))
                            del rhs
                    except np.linalg.LinAlgError:
                        wfit = None
                if wfit is None:
                    w, v = np.linalg.eigh(m)
                    keep = w > lindep
                    if _window is not None and not np.all(keep):
                        raise ValueError("common window requires full-rank Coulomb support")
                    if self.fit_method == "local":
                        x = v[:, keep] / np.sqrt(w[keep])
                        wfit = np.ascontiguousarray(x @ v[:, keep].T)
                    else:
                        wfit = np.zeros((self.naux, self.naux), dtype=float)
                        wfit[: int(np.sum(keep)), :] = (v[:, keep] / np.sqrt(w[keep])).T
                if self.fit_method == "local":
                    check(lib().ldft_gto_build_ldf(self._h, _ptr(wfit), _ptr(m)))
                elif _window is not None:
                    if self.direct or self.work_host or self.b_device_cols < self.naux:
                        raise MemoryError("common window requires a resident Coulomb fit")
                    self._window_scale = np.empty(self.naux)
                    check(lib().ldft_gto_build_window(self._h, *(ctypes.c_double(v) for v in _window),
                                                       _ptr(wfit), _ptr(self._window_scale)))
                else:
                    check(lib().ldft_gto_build_df(self._h, _ptr(wfit)))
        finally:
            if unpack_override is not None:
                if prev_unpack_env is None:
                    os.environ.pop("LOUPDFT_GTO_UNPACK_MB", None)
                else:
                    os.environ["LOUPDFT_GTO_UNPACK_MB"] = prev_unpack_env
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

    def arena_stats(self) -> dict[str, int]:
        """Return device arena byte counters {'used', 'high_water', 'capacity'} (0 if unavailable)."""
        import ctypes
        from ._lib import check

        if not getattr(self, "_h", None):
            return {"used": 0, "high_water": 0, "capacity": 0}
        fn = getattr(_thc_lib(), "ldft_gto_arena_stats", None)
        if fn is None:
            return {"used": 0, "high_water": 0, "capacity": 0}
        u, hw, cap = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
        check(fn(self._h, ctypes.byref(u), ctypes.byref(hw), ctypes.byref(cap)))
        return {"used": int(u.value), "high_water": int(hw.value), "capacity": int(cap.value)}

    def reset_arena_high_water(self) -> None:
        """Reset device arena high-water mark to current top (for per-phase peak telemetry)."""
        from ._lib import check

        if not getattr(self, "_h", None):
            return
        fn = getattr(_thc_lib(), "ldft_gto_arena_reset_high_water", None)
        if fn is not None:
            check(fn(self._h))

    @cached_property
    def metric(self):
        """Raw auxiliary metric. Device-only NMR fits materialize it on first access."""
        from ._lib import check, lib

        m = np.empty((self.naux_raw, self.naux_raw))
        check(lib().ldft_gto_metric(self._h, _ptr(m)))
        return m

    @cached_property
    def _aux_cholesky(self):
        # Device Cholesky retains W = L^-1 only on the GPU. RI embedding needs
        # W M = L^T on the host; factor once, only if that operation is requested.
        return np.linalg.cholesky(self.metric)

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

    @property
    def _in_core_df(self):
        return (self.fit_method == "dense" and not self.direct and not self.work_host
                and self.b_device_cols == self.naux)

    def _core_args(self, out):
        centres = np.ascontiguousarray(self.mol.atom_coords(), dtype=float)
        charges = np.ascontiguousarray(self.mol.atom_charges(), dtype=float)
        return len(charges), _ptr(centres), _ptr(charges), _ptr(out)

    def _core_giao(self):
        """S, H and their three field derivatives for an all-electron point-charge fit."""
        from ._lib import check, lib

        if self._prepared_core is not None:
            out, self._prepared_core = self._prepared_core, None
            return out
        out = np.empty((8, self.nao, self.nao))
        check(lib().ldft_gto_core_giao(self._h, *self._core_args(out)))
        return out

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

    def _scf_residual(self, f, s, co):
        from ._lib import check, lib
        f = np.ascontiguousarray(f, float)
        s = np.ascontiguousarray(s, float)
        co = np.asfortranarray(co, float)
        err = np.empty((self.nao, self.nao), order="F")
        check(lib().ldft_gto_scf_residual(self._h, _ptr(f), _ptr(s), _ptr(co), co.shape[1], _ptr(err)))
        return err

    def get_j(self, dm):
        from ._lib import check, lib
        # Distributed DF packs D_ij + D_ji and mirrors J on the root. Either
        # contiguous layout works for D, and the download is already C-contiguous.
        distributed = len(self.gpus) > 1
        d = np.asarray(dm, float)
        if not (distributed and d.flags.c_contiguous):
            d = np.asfortranarray(d)
        j = np.empty((self.nao, self.nao), order="C" if distributed else "F")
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
        if len(self.gpus) < 2 and self.fit_method == "dense" and not self.direct:
            if self._wfit is None:
                c_w = self._aux_cholesky.T @ c_raw
            else:
                c_w = self._wfit @ (self.metric @ c_raw)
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

    def set_v72_xc(self, x_sr2_scale=0.0, omega_x2=0.0, mr_mode_xc=0):
        """Configure TenXC v7.2 opt-in XC extensions (two-scale SR exchange and ring_diff complement)."""
        import ctypes
        from ._lib import check, lib
        c_lib = lib()
        fn = getattr(c_lib, "ldft_gto_set_v72_xc", None)
        if fn is None:
            if float(x_sr2_scale) != 0.0 or int(mr_mode_xc) != 0:
                raise NotImplementedError("ldft_gto_set_v72_xc is not compiled in this libloupdft.so")
            return
        if not getattr(c_lib, "_ldft_v72_xc_bound", False):
            fn.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_int]
            fn.restype = ctypes.c_int
            c_lib._ldft_v72_xc_bound = True
        check(fn(self._h, float(x_sr2_scale), float(omega_x2), int(mr_mode_xc)))

    def set_v8_xc(self, x_sr2_scale=0.0, omega_x2=0.0, mr_mode_xc=0, mr_beta=1.0):
        """Configure TenXC v8 XC extensions (two-scale SR exchange, ring_diff, or universal Log-RPA mr_beta > 0)."""
        import ctypes
        from ._lib import check, lib
        c_lib = lib()
        fn = getattr(c_lib, "ldft_gto_set_v8_xc", None)
        if fn is None:
            if int(mr_mode_xc) == 4:
                raise NotImplementedError("ldft_gto_set_v8_xc is not compiled in this libloupdft.so")
            self.set_v72_xc(x_sr2_scale, omega_x2, mr_mode_xc)
            return
        if not getattr(c_lib, "_ldft_v8_xc_bound", False):
            fn.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double]
            fn.restype = ctypes.c_int
            c_lib._ldft_v8_xc_bound = True
        check(fn(self._h, float(x_sr2_scale), float(omega_x2), int(mr_mode_xc), float(mr_beta)))

    def set_v9_xc(self, x_sr2_scale, omega_x2, mr_eta):
        """Use the TenXC v9 matched complement on all grid calls for this fit."""
        import ctypes
        from ._lib import check, lib
        fn = getattr(lib(), "ldft_gto_set_v9_xc", None)
        if fn is None:
            raise NotImplementedError("ldft_gto_set_v9_xc is not compiled in this libloupdft.so")
        if fn.argtypes is None:
            fn.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double]
            fn.restype = ctypes.c_int
        check(fn(self._h, float(x_sr2_scale), float(omega_x2), float(mr_eta)))

    def set_nmr_fast_opts(self, f32_int3c=False, f32_giao_xc=False, v_rank_thr=0.0):
        """Set per-fit fast NMR precision and rank-reduction options (no global env vars)."""
        import ctypes
        from ._lib import check, lib
        fn = getattr(lib(), "ldft_gto_set_nmr_fast_opts", None)
        if fn is None:
            raise NotImplementedError("ldft_gto_set_nmr_fast_opts is not compiled in this libloupdft.so")
        if fn.argtypes is None:
            fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_double]
            fn.restype = ctypes.c_int
        check(fn(self._h, int(bool(f32_int3c)), int(bool(f32_giao_xc)), float(v_rank_thr)))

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

    def _exchange_delta(self, delta):
        from ._lib import check, lib
        x = np.asfortranarray(delta, float)
        if x.shape != (self.nao, self._kright):
            raise ValueError("exchange update does not match the cached right factor")
        k = np.empty((self.nao, self.nao), order="F")
        check(lib().ldft_gto_exchange_delta(self._h, _ptr(x), _ptr(k)))
        return k

    def _giao_occupied(self, co, rotation):
        """Exchange due to the occupied overlap, with these same orbitals cached."""
        from ._lib import check, lib
        occ = co.shape[1]
        if co.shape != (self.nao, self._kright) or rotation.shape != (3, occ, occ):
            raise ValueError("occupied field does not match the cached right factor")
        co = np.asfortranarray(co, float)
        rot = np.ascontiguousarray(rotation.swapaxes(1, 2), float)
        out = np.empty((3, occ, self.nao))
        check(lib().ldft_gto_giao_occupied(self._h, _ptr(co), occ, _ptr(rot), _ptr(out)))
        return out.swapaxes(1, 2)

    def _exchange_right(self, xs, anti, cosx, project=None):
        """Stack of column-major K blocks, ready for direct contraction with occupied coefficients."""
        from ._lib import check, lib
        ncol = self._snk_kright if cosx else self._kright
        if isinstance(xs, np.ndarray):
            assert xs.shape[1:] == (self.nao, ncol)
            xf = np.ascontiguousarray(xs.swapaxes(1, 2), float)
        else:
            xs = list(xs)
            xf = np.empty((len(xs), ncol, self.nao))
            for i, x in enumerate(xs):
                assert x.shape == (self.nao, ncol)
                xf[i] = x.T
        k = np.empty((len(xs), ncol if project is not None else self.nao, self.nao))
        if project is not None:
            assert not anti and not cosx and project.shape == (self.nao, ncol)
            co = np.asfortranarray(project, float)
            check(lib().ldft_gto_exchange_right_project(self._h, _ptr(xf), len(xs), _ptr(co), ncol, _ptr(k)))
        else:
            exchange = lib().ldft_gto_snk_exchange_right if cosx else lib().ldft_gto_exchange_right
            check(exchange(self._h, _ptr(xf), len(xs), int(anti), _ptr(k)))
        return k.swapaxes(1, 2)

    def get_k_right(self, xs, anti=False):
        """K of X_s Y^T (anti: of X_s Y^T - Y X_s^T) for each X_s in xs (nao x ncol of set_k_right), stacked."""
        return np.ascontiguousarray(self._exchange_right(xs, anti, False))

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
        return np.ascontiguousarray(self._exchange_right(xs, anti, True))

    _KINDS = {
        "lda": 0, "pbe": 1, "sr_pbe_drpa": 2, "sr_pbe": 3, "sr_lda": 4,
        "sr_hjs_drpa": 5, "sr_hjs": 6, "r2scan": 7, "sr_r2scan_drpa": 8, "sr_r2scan": 9,
        "sr_r2scan_ityh_drpa": 10, "sr_r2scan_ityh": 11,
        "sr_r2scan_ityh_sosex": 12, "sr_r2scan_ityh_axk": 13, "sr_r2scan_ityh_drpa_damp": 14,
    }

    def set_grid(self, coords, weights, block=0):
        """XC grid (Bohr), e.g. PySCF's grids.coords / grids.weights; block: points per chunk (0: the
        library's default, or LOUPDFT_GTO_BLOCK)."""
        import ctypes
        import os

        block = block or int(os.environ.get("LOUPDFT_GTO_BLOCK", "0"))

        from ._lib import check, lib
        from .gto_grad import _atom_of
        pts = np.ascontiguousarray(np.column_stack([coords, weights]), float)
        cen = self.mol.atom_coords()[_atom_of(self.mol)]
        check(lib().ldft_gto_set_grid(self._h, len(pts), _ptr(pts), _ptr(cen), ctypes.c_int(block)))

    def _finish_grid(self, grid, plan, *, install):
        from ._lib import check, lib
        from .gto_grad import _atom_of
        pts, block, order, radii = plan
        atoms = np.ascontiguousarray(self.mol.atom_coords())
        if radii is not None:
            check(lib().ldft_gto_grid_weights(self._h, len(atoms), _ptr(atoms), _ptr(radii), len(pts),
                                               _ptr(pts), _ptr(grid.atm_idx, "i"), _ptr(grid.weights)))
            pts[:, 3] = grid.weights
        if install:
            cen = atoms[_atom_of(self.mol)]
            check(lib().ldft_gto_set_grid_ordered(self._h, len(pts), _ptr(pts), _ptr(cen), block, _ptr(order, "i")))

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
        # The distributed reduction unpacks a single triangle into both halves.
        v = np.empty((self.nao, self.nao), order="C" if len(self.gpus) > 1 else "F")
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

    def grad_jk(self, x, hyb, j_scale=1.0, p_corr=None):
        """Nuclear-gradient pieces of j_scale*E_J - hyb/4 tr(D K[D]) + optional separable P_corr cross-term."""
        import ctypes

        from ._lib import check, lib
        xf = np.asfortranarray(x, float)
        pcf = None if p_corr is None else np.asfortranarray(p_corr, float)
        ho = np.zeros((3, self.nao))
        if self.exchange_stats is not None and (not self._exchange_j._h or j_scale != 0.0 or hyb != 1.0):
            raise ValueError("combined exchange needs a live Coulomb fit and unit K only")
        ha = np.zeros((3, self.naux_raw))
        if j_scale == 1.0 and pcf is None:
            check(lib().ldft_gto_grad_jk(self._h, _ptr(xf), xf.shape[1], ctypes.c_double(hyb), _ptr(ho), _ptr(ha)))
        else:
            check(lib().ldft_gto_grad_jk_ex(self._h, _opt_ptr(xf), xf.shape[1], ctypes.c_double(hyb),
                                            ctypes.c_double(j_scale), _opt_ptr(pcf), _ptr(ho), _ptr(ha)))
        return ho.T.copy(), ha.T.copy()

    def grad_jk_uks(self, ca, cb, hyb, dm_tot=None, j_scale=1.0, pa_corr=None, pb_corr=None):
        """Spin-polarized nuclear-gradient pieces of j_scale*E_J[D_tot] - hyb/2 sum_s tr(D_s K[D_s]) + P_corr."""
        import ctypes

        from ._lib import check, lib
        if self.exchange_stats is not None:
            ho = np.zeros((self.nao, 3))
            ha = np.zeros((self.naux_raw, 3))
            for c, pc in ((ca, pa_corr), (cb, pb_corr)):
                if c.shape[1]:
                    go, ga = self.grad_jk(c, hyb, j_scale=j_scale, p_corr=pc)
                    ho += 2.0 * go
                    ha += 2.0 * ga
            return ho, ha
        caf = np.asfortranarray(ca, float)
        cbf = np.asfortranarray(cb, float)
        dmf = None if dm_tot is None else np.asfortranarray(dm_tot, float)
        paf = None if pa_corr is None else np.asfortranarray(pa_corr, float)
        pbf = None if pb_corr is None else np.asfortranarray(pb_corr, float)
        ho = np.zeros((3, self.nao))
        ha = np.zeros((3, self.naux))
        if j_scale == 1.0 and paf is None and pbf is None:
            check(lib().ldft_gto_grad_jk_uks(self._h, _opt_ptr(dmf), _opt_ptr(caf), caf.shape[1], _opt_ptr(cbf),
                                             cbf.shape[1], ctypes.c_double(hyb), _ptr(ho), _ptr(ha)))
        else:
            check(lib().ldft_gto_grad_jk_uks_ex(self._h, _opt_ptr(dmf), _opt_ptr(caf), caf.shape[1], _opt_ptr(cbf),
                                                cbf.shape[1], ctypes.c_double(hyb), ctypes.c_double(j_scale),
                                                _opt_ptr(paf), _opt_ptr(pbf), _ptr(ho), _ptr(ha)))
        return ho.T.copy(), ha.T.copy()

    def grad_corr(self, co_act, cv, b0_ia, gam0):
        """Non-separable 3c+2c correlated DF gradient (h_ao, h_aux) for closed-shell (co_act, cv, b0_ia, gam0)."""
        import ctypes

        from ._lib import check, lib
        cof = np.asfortranarray(co_act, float)
        cvf = np.asfortranarray(cv, float)
        b0c = np.ascontiguousarray(b0_ia, float)
        g0c = np.ascontiguousarray(gam0, float)
        ho = np.zeros((3, self.nao))
        ha = np.zeros((3, self.naux))
        check(lib().ldft_gto_grad_corr(self._h, _opt_ptr(cof), cof.shape[1], _opt_ptr(cvf), cvf.shape[1],
                                       _opt_ptr(b0c), _opt_ptr(g0c), _ptr(ho), _ptr(ha)))
        return ho.T.copy(), ha.T.copy()

    def grad_corr_uks(self, co_a, cv_a, b0_a, gam0_a, co_b, cv_b, b0_b, gam0_b):
        """Non-separable 3c+2c correlated DF gradient (h_ao, h_aux) for UKS alpha + beta channels."""
        import ctypes

        from ._lib import check, lib
        coaf = np.asfortranarray(co_a, float)
        cvaf = np.asfortranarray(cv_a, float)
        b0ac = np.ascontiguousarray(b0_a, float)
        g0ac = np.ascontiguousarray(gam0_a, float)
        cobf = np.asfortranarray(co_b, float)
        cvbf = np.asfortranarray(cv_b, float)
        b0bc = np.ascontiguousarray(b0_b, float)
        g0bc = np.ascontiguousarray(gam0_b, float)
        ho = np.zeros((3, self.nao))
        ha = np.zeros((3, self.naux))
        check(lib().ldft_gto_grad_corr_uks(
            self._h, _opt_ptr(coaf), coaf.shape[1], _opt_ptr(cvaf), cvaf.shape[1], _opt_ptr(b0ac), _opt_ptr(g0ac),
            _opt_ptr(cobf), cobf.shape[1], _opt_ptr(cvbf), cvbf.shape[1], _opt_ptr(b0bc), _opt_ptr(g0bc),
            _ptr(ho), _ptr(ha),
        ))
        return ho.T.copy(), ha.T.copy()

    def xc_grad(self, x, kind, x_scale, c_scale, atoms, ao_atom, owner, vol, radii_a, omega=0.0):
        """(E_xc, gradient (natm, 3)) of grid XC energy (LDA, PBE, r2SCAN, SR functionals) for D = X X^T."""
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
        check(lib().ldft_gto_xc_grad_rs(self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale),
                                        ctypes.c_double(omega), _opt_ptr(xf), xf.shape[1], natm, _ptr(at),
                                        _ptr(aoa, "i"), _ptr(ow, "i"), _ptr(vo), _ptr(ra), _ptr(g), ctypes.byref(exc)))
        return exc.value, g

    def xc_grad_uks(self, xa, xb, kind, x_scale, c_scale, atoms, ao_atom, owner, vol, radii_a, omega=0.0):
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
        check(lib().ldft_gto_xc_grad_uks_rs(
            self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale), ctypes.c_double(omega),
            _opt_ptr(xaf), xaf.shape[1], _opt_ptr(xbf), xbf.shape[1], natm, _ptr(at), _ptr(aoa, "i"),
            _ptr(ow, "i"), _ptr(vo), _ptr(ra), _ptr(g), ctypes.byref(exc),
        ))
        return exc.value, g

    def xc_grad_relaxed(self, x, p_corr, kind, x_scale, c_scale, atoms, ao_atom, owner, vol, radii_a,
                        omega=0.0, h=1e-6):
        """Fused single-pass GPU gradient of E_xc[D_0] + Tr[P_corr V_xc[D_0]] (closed-shell)."""
        import ctypes

        from ._lib import check, lib
        xf = np.asfortranarray(x, float)
        pcf = None if p_corr is None else np.asfortranarray(p_corr, float)
        at = np.ascontiguousarray(atoms, float)
        natm = len(at)
        aoa = np.ascontiguousarray(ao_atom, np.int32)
        ow = np.ascontiguousarray(owner, np.int32)
        vo = np.ascontiguousarray(vol, float)
        ra = np.ascontiguousarray(radii_a, float)
        g = np.zeros((natm, 3))
        exc = ctypes.c_double()
        check(lib().ldft_gto_xc_grad_relaxed(
            self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale), ctypes.c_double(omega),
            _opt_ptr(xf), xf.shape[1], _opt_ptr(pcf), ctypes.c_double(h), natm, _ptr(at), _ptr(aoa, "i"),
            _ptr(ow, "i"), _ptr(vo), _ptr(ra), _ptr(g), ctypes.byref(exc),
        ))
        return exc.value, g

    def xc_grad_relaxed_uks(self, xa, xb, pa_corr, pb_corr, kind, x_scale, c_scale, atoms, ao_atom, owner, vol,
                            radii_a, omega=0.0, h=1e-6):
        """Fused single-pass GPU gradient of E_xc[D_0a, D_0b] + sum_s Tr[P_s V_xc,s[D_0]] (UKS)."""
        import ctypes

        from ._lib import check, lib
        xaf = np.asfortranarray(xa, float)
        xbf = np.asfortranarray(xb, float)
        paf = None if pa_corr is None else np.asfortranarray(pa_corr, float)
        pbf = None if pb_corr is None else np.asfortranarray(pb_corr, float)
        at = np.ascontiguousarray(atoms, float)
        natm = len(at)
        aoa = np.ascontiguousarray(ao_atom, np.int32)
        ow = np.ascontiguousarray(owner, np.int32)
        vo = np.ascontiguousarray(vol, float)
        ra = np.ascontiguousarray(radii_a, float)
        g = np.zeros((natm, 3))
        exc = ctypes.c_double()
        check(lib().ldft_gto_xc_grad_relaxed_uks(
            self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale), ctypes.c_double(omega),
            _opt_ptr(xaf), xaf.shape[1], _opt_ptr(xbf), xbf.shape[1], _opt_ptr(paf), _opt_ptr(pbf),
            ctypes.c_double(h), natm, _ptr(at), _ptr(aoa, "i"), _ptr(ow, "i"), _ptr(vo), _ptr(ra),
            _ptr(g), ctypes.byref(exc),
        ))
        return exc.value, g

    def drpa_grad_density(self, b0_ia, eo_act, ev, omegas, weights):
        """GPU 0th-order RKS RI-dRPA unrelaxed (p0_oo, p0_vv, gam0) for nuclear gradients."""
        import ctypes

        from ._lib import check, lib
        b0 = np.ascontiguousarray(b0_ia, float)
        eo = np.ascontiguousarray(eo_act, float)
        evc = np.ascontiguousarray(ev, float)
        om = np.ascontiguousarray(omegas, float)
        wt = np.ascontiguousarray(weights, float)
        naux, noc, nv = b0.shape
        p0_oo = np.empty((noc, noc), float)
        p0_vv = np.empty((nv, nv), float)
        gam0 = np.empty((naux, noc, nv), float)
        check(lib().ldft_gto_drpa_grad_density(
            self._h, ctypes.c_int(naux), ctypes.c_int(noc), ctypes.c_int(nv),
            _opt_ptr(b0), _opt_ptr(eo), _opt_ptr(evc), _opt_ptr(om), _opt_ptr(wt), ctypes.c_int(len(om)),
            _opt_ptr(p0_oo), _opt_ptr(p0_vv), _opt_ptr(gam0),
        ))
        return p0_oo, p0_vv, gam0

    def drpa_grad_density_uks(self, b0_a, eo_a, ev_a, b0_b, eo_b, ev_b, omegas, weights):
        """GPU 0th-order UKS RI-dRPA unrelaxed (p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b, gam0_b)."""
        import ctypes

        from ._lib import check, lib
        ba = np.ascontiguousarray(b0_a, float)
        eoa = np.ascontiguousarray(eo_a, float)
        eva = np.ascontiguousarray(ev_a, float)
        bb = np.ascontiguousarray(b0_b, float)
        eob = np.ascontiguousarray(eo_b, float)
        evb = np.ascontiguousarray(ev_b, float)
        om = np.ascontiguousarray(omegas, float)
        wt = np.ascontiguousarray(weights, float)
        naux, noc_a, nv_a = ba.shape
        _, noc_b, nv_b = bb.shape
        poa, pva, ga = np.empty((noc_a, noc_a), float), np.empty((nv_a, nv_a), float), np.empty((naux, noc_a, nv_a), float)
        pob, pvb, gb = np.empty((noc_b, noc_b), float), np.empty((nv_b, nv_b), float), np.empty((naux, noc_b, nv_b), float)
        check(lib().ldft_gto_drpa_grad_density_uks(
            self._h, ctypes.c_int(naux), ctypes.c_int(noc_a), ctypes.c_int(nv_a), _opt_ptr(ba), _opt_ptr(eoa),
            _opt_ptr(eva), ctypes.c_int(noc_b), ctypes.c_int(nv_b), _opt_ptr(bb), _opt_ptr(eob), _opt_ptr(evb),
            _opt_ptr(om), _opt_ptr(wt), ctypes.c_int(len(om)),
            _opt_ptr(poa), _opt_ptr(pva), _opt_ptr(ga), _opt_ptr(pob), _opt_ptr(pvb), _opt_ptr(gb),
        ))
        return poa, pva, ga, pob, pvb, gb

    def mp2_grad_density(self, b0_ia, eo_act, ev, c_os, c_ss, reg_mode=0, reg_param=0.0, max_tile_mb=0):
        """GPU 0th-order 1-pass arbitrary-regularizer SCS-RI-MP2 (p0_oo, p0_vv, gam0)."""
        import ctypes

        from ._lib import check, lib
        b0 = np.ascontiguousarray(b0_ia, float)
        eo = np.ascontiguousarray(eo_act, float)
        evc = np.ascontiguousarray(ev, float)
        naux, noc, nv = b0.shape
        p0_oo = np.empty((noc, noc), float)
        p0_vv = np.empty((nv, nv), float)
        gam0 = np.empty((naux, noc, nv), float)
        check(lib().ldft_gto_mp2_grad_density(
            self._h, ctypes.c_int(naux), ctypes.c_int(noc), ctypes.c_int(nv),
            _opt_ptr(b0), _opt_ptr(eo), _opt_ptr(evc), ctypes.c_double(c_os), ctypes.c_double(c_ss),
            ctypes.c_int(reg_mode), ctypes.c_double(reg_param), ctypes.c_int(max_tile_mb),
            _opt_ptr(p0_oo), _opt_ptr(p0_vv), _opt_ptr(gam0),
        ))
        return p0_oo, p0_vv, gam0

    def mp2_os_ab_grad_density(self, b0_a, eo_a, ev_a, b0_b, eo_b, ev_b, c_os, reg_mode=0, reg_param=0.0,
                               max_tile_mb=0):
        """GPU 0th-order 1-pass arbitrary-regularizer UKS OS alpha-beta RI-MP2 (p0_oo/vv/gam0 per spin)."""
        import ctypes

        from ._lib import check, lib
        ba = np.ascontiguousarray(b0_a, float)
        eoa = np.ascontiguousarray(eo_a, float)
        eva = np.ascontiguousarray(ev_a, float)
        bb = np.ascontiguousarray(b0_b, float)
        eob = np.ascontiguousarray(eo_b, float)
        evb = np.ascontiguousarray(ev_b, float)
        naux, noc_a, nv_a = ba.shape
        _, noc_b, nv_b = bb.shape
        poa, pva, ga = np.empty((noc_a, noc_a), float), np.empty((nv_a, nv_a), float), np.empty((naux, noc_a, nv_a), float)
        pob, pvb, gb = np.empty((noc_b, noc_b), float), np.empty((nv_b, nv_b), float), np.empty((naux, noc_b, nv_b), float)
        check(lib().ldft_gto_mp2_os_ab_grad_density(
            self._h, ctypes.c_int(naux), ctypes.c_int(noc_a), ctypes.c_int(nv_a), _opt_ptr(ba), _opt_ptr(eoa),
            _opt_ptr(eva), ctypes.c_int(noc_b), ctypes.c_int(nv_b), _opt_ptr(bb), _opt_ptr(eob), _opt_ptr(evb),
            ctypes.c_double(c_os), ctypes.c_int(reg_mode), ctypes.c_double(reg_param), ctypes.c_int(max_tile_mb),
            _opt_ptr(poa), _opt_ptr(pva), _opt_ptr(ga), _opt_ptr(pob), _opt_ptr(pvb), _opt_ptr(gb),
        ))
        return poa, pva, ga, pob, pvb, gb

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
                *, response_gpus=None, reg_kind=0, reg_param=0.0):
        """GPU Sylvester RI-dRPA / AC-SOSEX / AXK / Laplace & kappa/sigma2-MP2 using this handle's packed DF tensor B."""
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
        elif xring_mode not in (0, 1, 2, 3, 4, 7, 8, 9, 10):
            raise ValueError("invalid xring_mode")
        ec_drpa = ctypes.c_double()
        ec_xring = ctypes.c_double()
        ec_os = ctypes.c_double()
        ec_ss = ctypes.c_double()
        tim = np.zeros(5, float)
        args = (self._h, _ptr(cof), cof.shape[1], _ptr(cvf), cvf.shape[1], _ptr(eo), _ptr(ev),
                _ptr(om), _ptr(wt), len(om), ctypes.c_double(spin_factor), ctypes.c_int(xring_mode),
                ctypes.c_int(ozaki_slices), ctypes.c_int(int(reg_kind)), ctypes.c_double(float(reg_param)),
                ctypes.byref(ec_drpa), ctypes.byref(ec_xring), ctypes.byref(ec_os), ctypes.byref(ec_ss), _ptr(tim))
        if response_gpus is None:
            check(lib().ldft_gto_rpa_ex2(*args))
        else:
            import time
            from .gto_mgpu import parse_gpus

            ids = np.asarray(parse_gpus(response_gpus), dtype=np.int32)
            nomega_rpa = om.size - 1 if xring_mode == 8 else om.size
            max_ranks = 1024 if xring_mode == 7 else min(1024, max(1, nomega_rpa))
            if not 1 <= ids.size <= max_ranks:
                raise ValueError("response_gpus requires at least one node per rank and 1..1024 ranks")
            native = np.empty((len(ids), 4), dtype=np.int32)
            compute = np.empty(len(ids))
            start = time.perf_counter()
            check(lib().ldft_gto_rpa_on2(*args, len(ids), _ptr(ids, "i"), _ptr(native, "i"), _ptr(compute)))
            wall = time.perf_counter() - start
        tdict = {"bia": float(tim[0]), "scale": float(tim[1]), "gemm": float(tim[2]),
                 "chol": float(tim[3]), "xring": float(tim[4]),
                 "ec_os_mp2": float(ec_os.value), "ec_ss_mp2": float(ec_ss.value)}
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
                    xring_mode=0, ozaki_slices=0, *, response_gpus=None, reg_kind=0, reg_param=0.0):
        """Unrestricted GPU Sylvester RI-dRPA / AC-SOSEX / AXK / canonical & fused OS+SS RI-MP2."""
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
        if xring_mode not in (0, 1, 2, 7, 8, 9, 10):
            raise ValueError("ri_drpa_uks supports xring_mode 0, 1, 2, 7, 8, 9, or 10")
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
        ec_ss = ctypes.c_double()
        tim = np.zeros(5, float)
        args = (
            self._h,
            _ptr(coa) if eoa.size else None, ctypes.c_int(eoa.size),
            _ptr(cva) if eva.size else None, ctypes.c_int(eva.size),
            _ptr(eoa) if eoa.size else None, _ptr(eva) if eva.size else None,
            _ptr(cob) if eob.size else None, ctypes.c_int(eob.size),
            _ptr(cvb) if evb.size else None, ctypes.c_int(evb.size),
            _ptr(eob) if eob.size else None, _ptr(evb) if evb.size else None,
            _ptr(om), _ptr(wt), ctypes.c_int(len(om)), ctypes.c_int(xring_mode), ctypes.c_int(ozaki_slices),
            ctypes.c_int(int(reg_kind)), ctypes.c_double(float(reg_param)),
            ctypes.byref(ec_drpa), ctypes.byref(ec_xring), ctypes.byref(ec_os), ctypes.byref(ec_ss), _ptr(tim),
        )
        if response_gpus is None:
            check(lib().ldft_gto_rpa_uks_ex2(*args))
        else:
            import time
            from .gto_mgpu import parse_gpus

            ids = np.asarray(parse_gpus(response_gpus), dtype=np.int32)
            nomega_rpa = om.size - 1 if xring_mode == 8 else om.size
            max_ranks = 1024 if xring_mode == 7 else min(1024, max(1, nomega_rpa))
            if not 1 <= ids.size <= max_ranks:
                raise ValueError("response_gpus requires at least one node per rank and 1..1024 ranks")
            native = np.empty((len(ids), 4), dtype=np.int32)
            compute = np.empty(len(ids))
            start = time.perf_counter()
            check(lib().ldft_gto_rpa_uks_on2(*args, len(ids), _ptr(ids, "i"), _ptr(native, "i"), _ptr(compute)))
            wall = time.perf_counter() - start
        tdict = {"bia": float(tim[0]), "scale": float(tim[1]), "gemm": float(tim[2]),
                 "chol": float(tim[3]), "xring": float(tim[4]),
                 "ec_os_mp2": float(ec_os.value), "ec_ss_mp2": float(ec_ss.value)}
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

    def df_sigma2_os_mp2(self, co, cv, eps_o, eps_v, reg_kind=0, reg_param=0.0, use_f32=True,
                         *, response_gpus=None):
        """Direct DF O(N^4) contour-shifted regularized OS-MP2 (no THC needed).

        Supports unregularized 1/D (0/'none'), kappa-MP2 (1/'kappa'), and sigma^2-MP2
        (2/'sigma2_p1', 3/'sigma2_p2') via real + complex contour-shifted exponential sums
        (Shee et al., JPCL 12, 12084 (2021); Lee & Head-Gordon, JCTC 14, 5203 (2018);
        Braess & Hackbusch, IMA J. Numer. Anal. 25, 685 (2005)).
        """
        import ctypes
        from ._lib import check

        rk = _parse_reg_kind(reg_kind)
        rp = float(reg_param)
        cof = np.asfortranarray(co, float)
        cvf = np.asfortranarray(cv, float)
        eo = np.ascontiguousarray(eps_o, float)
        ev = np.ascontiguousarray(eps_v, float)
        if eo.ndim != 1 or ev.ndim != 1 or cof.shape != (self.nao, eo.size) or cvf.shape != (self.nao, ev.size):
            raise ValueError("incompatible df_sigma2_os_mp2 orbital dimensions")
        if eo.size == 0 or ev.size == 0:
            return 0.0
        gap = float(ev.min() - eo.max())
        if rk in (0, 1) and not gap > 1e-14:
            raise ValueError("df_sigma2_os_mp2 requires a positive excitation gap for reg_kind in (0, 1)")
        if rk in (2, 3) and gap < -1e-12:
            raise ValueError("df_sigma2_os_mp2 requires non-negative excitation gaps")
        ids = _parse_response_gpu_ids(response_gpus)
        nranks = 0 if ids is None else int(ids.size)
        ec_os = ctypes.c_double()
        check(_thc_lib().ldft_gto_df_sigma2_os_mp2(
            self._h, _opt_ptr(cof), ctypes.c_int(eo.size), _opt_ptr(cvf), ctypes.c_int(ev.size),
            _opt_ptr(eo), _opt_ptr(ev), ctypes.c_int(rk), ctypes.c_double(rp),
            ctypes.c_int(1 if use_f32 else 0), ctypes.c_int(nranks), _opt_ptr(ids, "i"),
            ctypes.byref(ec_os),
        ))
        return float(ec_os.value)

    def df_sigma2_os_mp2_uks(self, co_a, cv_a, eps_oa, eps_va, co_b, cv_b, eps_ob, eps_vb,
                             reg_kind=0, reg_param=0.0, use_f32=True, *, response_gpus=None):
        """Unrestricted DF O(N^4) contour-shifted regularized OS-MP2 (exact 0.0 for 1-e systems)."""
        import ctypes
        from ._lib import check

        rk = _parse_reg_kind(reg_kind)
        rp = float(reg_param)
        coa = np.asfortranarray(co_a, float)
        cva = np.asfortranarray(cv_a, float)
        eoa = np.ascontiguousarray(eps_oa, float)
        eva = np.ascontiguousarray(eps_va, float)
        cob = np.asfortranarray(co_b, float)
        cvb = np.asfortranarray(cv_b, float)
        eob = np.ascontiguousarray(eps_ob, float)
        evb = np.ascontiguousarray(eps_vb, float)
        if (eoa.ndim != 1 or eva.ndim != 1 or coa.shape != (self.nao, eoa.size) or cva.shape != (self.nao, eva.size)
                or eob.ndim != 1 or evb.ndim != 1 or cob.shape != (self.nao, eob.size) or cvb.shape != (self.nao, evb.size)):
            raise ValueError("incompatible df_sigma2_os_mp2_uks orbital dimensions")
        for eo_s, ev_s, lbl in ((eoa, eva, "alpha"), (eob, evb, "beta")):
            if eo_s.size and ev_s.size:
                gap = float(ev_s.min() - eo_s.max())
                if rk in (0, 1) and not gap > 1e-14:
                    raise ValueError(f"df_sigma2_os_mp2_uks requires a positive {lbl} excitation gap")
                if rk in (2, 3) and gap < -1e-12:
                    raise ValueError(f"df_sigma2_os_mp2_uks requires non-negative {lbl} excitation gaps")
        ids = _parse_response_gpu_ids(response_gpus)
        nranks = 0 if ids is None else int(ids.size)
        ec_os = ctypes.c_double()
        check(_thc_lib().ldft_gto_df_sigma2_os_mp2_uks(
            self._h,
            _opt_ptr(coa), ctypes.c_int(eoa.size), _opt_ptr(cva), ctypes.c_int(eva.size), _opt_ptr(eoa), _opt_ptr(eva),
            _opt_ptr(cob), ctypes.c_int(eob.size), _opt_ptr(cvb), ctypes.c_int(evb.size), _opt_ptr(eob), _opt_ptr(evb),
            ctypes.c_int(rk), ctypes.c_double(rp), ctypes.c_int(1 if use_f32 else 0),
            ctypes.c_int(nranks), _opt_ptr(ids, "i"), ctypes.byref(ec_os),
        ))
        return float(ec_os.value)

    def centres(self):
        from pyscf.gto.mole import ATOM_OF

        owners = np.repeat(self.mol._bas[:, ATOM_OF], np.diff(self.mol.ao_loc_nr()))
        return self.mol.atom_coords()[owners]

    def _giao_probes(self, probes):
        if probes is None:
            import ctypes
            from pyscf.gto.mole import PTR_RINV_ZETA

            xyz = np.ascontiguousarray(self.mol.atom_coords(), dtype=float)
            zeta = ctypes.c_double(self.mol._env[PTR_RINV_ZETA])
        else:
            from .tenxc_v9_magnetic import MagneticProbes

            if not isinstance(probes, MagneticProbes):
                raise TypeError("probes must be MagneticProbes (bohr)")
            xyz, zeta = probes.centres, _ptr(probes.zeta)
        return xyz, zeta, np.empty((len(xyz), 2, 3, 3))

    def giao_nuclei(self, dm, d1, *, probes=None):
        """Dia and para tensors (au) at nuclei, or at MagneticProbes, using the same AO densities."""
        from ._lib import check, lib

        if np.shape(dm) != (self.nao, self.nao) or np.shape(d1) != (3, self.nao, self.nao):
            raise ValueError("GIAO needs an AO density and three AO response matrices")
        xyz, zeta, out = self._giao_probes(probes)
        contract = lib().ldft_gto_giao_nuclei if probes is None else lib().ldft_gto_giao_probes
        check(contract(self._h, len(xyz), _ptr(xyz), zeta, _ptr(np.ascontiguousarray(dm, dtype=float)),
                       _ptr(np.ascontiguousarray(d1, dtype=float)), _ptr(out)))
        return out[:, 0], out[:, 1]

    def _giao_jk_project(self, co, dm, hybrid, c_ext_far=None):
        """Form (-J^(1) + hybrid/2 K^(1)) Co and keep the right factor for response. c_ext_far: see giao_jk."""
        from ctypes import c_double
        from ._lib import check, lib

        co = np.asfortranarray(co, float)
        out = np.empty((3, co.shape[1], self.nao))
        d = None if dm is None else _ptr(np.asfortranarray(dm, float))
        cext = None
        if c_ext_far is not None:
            far = np.ascontiguousarray(c_ext_far, dtype=float).ravel()
            if far.shape != (self.naux_raw,):
                raise ValueError(f"c_ext_far length {far.size} != naux_raw {self.naux_raw}")
            cext = _ptr(far)
        check(lib().ldft_gto_giao_jk_project(self._h, _ptr(co), co.shape[1], d, _ptr(self.centres()),
                                             c_double(hybrid), cext, _ptr(out)))
        self._kright = co.shape[1]
        return out.swapaxes(1, 2)

    def _vxc_giao_project(self, co, kind, xs, cs):
        from ctypes import c_double
        from ._lib import check, lib

        x = np.asfortranarray(np.sqrt(2.0) * co, float)
        out = np.empty((3, co.shape[1], self.nao))
        check(lib().ldft_gto_vxc_giao_project(self._h, self._KINDS[kind], c_double(xs), c_double(cs),
                                              _ptr(x), co.shape[1], _ptr(out)))
        return out.swapaxes(1, 2)

    def _giao_jk_raw(self, mocc, dm, cache_right, *, c_ext_far=None, need_j=True, need_k=True):
        """Native -J^(1), -K^(1) in column-major blocks."""
        from ._lib import check, lib

        co = None if mocc is None else np.asfortranarray(mocc, float)
        nocc = 0 if co is None else co.shape[1]
        if cache_right and (not nocc or not need_j or not need_k or c_ext_far is not None):
            raise ValueError("cache_right requires occupied orbitals, both J and K, and no external coefficients")
        cext = None
        if c_ext_far is not None:
            cext = np.ascontiguousarray(c_ext_far, dtype=float).ravel()
            if cext.shape != (self.naux_raw,):
                raise ValueError(f"c_ext_far length {cext.size} != naux_raw {self.naux_raw}")
        # Both single-GPU and distributed DF support spin-only K (need_j=False)
        # and pure external/Coulomb J (need_k=False or c_ext_far != None).
        d = None
        if need_j:
            if dm is not None:
                d = np.asfortranarray(dm, float)
            elif nocc:
                d = (co @ co.T).T
                d *= 2.0
        shape = (3, self.nao, self.nao)
        vj = np.empty(shape) if need_j else None
        vk = np.empty(shape) if need_k else None
        args = (self._h, _opt_ptr(co), nocc, _opt_ptr(d), _ptr(self.centres()))
        if cext is None and vj is not None and vk is not None and nocc:
            jk = lib().ldft_gto_giao_jk_cache if cache_right else lib().ldft_gto_giao_jk
            check(jk(*args, _ptr(vj), _ptr(vk)))
            if cache_right:
                self._kright = nocc
        else:
            check(lib().ldft_gto_giao_jk_ext(*args, _opt_ptr(cext), _opt_ptr(vj), _opt_ptr(vk)))
        return (vj.swapaxes(1, 2) if need_j else None, vk.swapaxes(1, 2) if need_k else None)

    def giao_jk(self, mocc, dm=None, c_ext_far=None, need_j=True, need_k=True, *, cache_right=False):
        """London-orbital J^(1) of dm (default 2 mocc mocc^T) and K^(1) of 2 mocc mocc^T.
        Subtract raw auxiliary coefficients c_ext_far from the Coulomb fit for RI embedding.
        With both fields and no external coefficients, optionally retain B mocc for CPHF."""
        vj, vk = self._giao_jk_raw(mocc, dm, cache_right, c_ext_far=c_ext_far, need_j=need_j, need_k=need_k)
        return (np.negative(vj, order="C") if need_j else None, np.negative(vk, order="C") if need_k else None)

    def _cphf(self, coeff, energy, rhs, hybrid, tol, max_cycle, single, cosx, *, left=None, timings=None,
              probes=None, loop=None):
        """Device CG with cached occupied right factor. With left = -Co S1_oo, return
        (dia, para) instead of U and keep the response on the device."""
        from ctypes import byref, c_double, c_int
        from ._lib import check, lib

        no = rhs.shape[2]
        if (coeff.shape != (self.nao, self.nao) or energy.shape != (self.nao,)
                or rhs.shape != (3, self.nao - no, no)):
            raise ValueError("CPHF requires a full set of orbitals and three virtual-occupied blocks")
        c = np.asfortranarray(coeff, float)
        e = np.ascontiguousarray(energy, float)
        b = np.ascontiguousarray(rhs.swapaxes(1, 2), float)
        it, rel = c_int(), c_double()
        args = (self._h, no, _ptr(c), _ptr(e), _ptr(b), c_double(hybrid), c_double(tol),
                max_cycle, int(single), int(cosx))
        if left is None:
            if loop is not None or probes is not None:
                raise ValueError("Magnetic probes and loops require the GIAO occupied response")
            u = np.empty_like(b)
            check(lib().ldft_gto_cphf(*args, _ptr(u), byref(it), byref(rel)))
            result = u.swapaxes(1, 2)
        else:
            if np.shape(left) != (3, self.nao, no):
                raise ValueError("GIAO needs three occupied response factors")
            loops = loop.prepare(self.mol) if loop is not None and no > 1 and loop.strength else None
            if loops is not None and probes is None:
                from .tenxc_v9_magnetic import MagneticProbes
                probes = MagneticProbes.nuclei(self.mol)
            xyz, zeta, out = self._giao_probes(probes)
            times = np.empty(2) if timings is not None else None
            fields = (*args, _ptr(np.ascontiguousarray(left, float)), len(xyz), _ptr(xyz), zeta, _ptr(out),
                      byref(it), byref(rel), _opt_ptr(times))
            if probes is None:
                check(lib().ldft_gto_cphf_nuclei(*fields))
            else:
                check(lib().ldft_gto_cphf_probes(*fields, byref(loops) if loops is not None else None))
            if timings is not None:
                timings["response_density"], timings["assemble"] = map(float, times)
                timings["cphf_residual"] = rel.value
                if loop is not None:
                    timings["loop_triangles"] = loops.count if loops is not None else 0
            result = out[:, 0], out[:, 1]
        if not rel.value < tol:
            import warnings
            warnings.warn(f"CPHF refinement not converged (residual {rel.value:.1e}, tol {tol:.0e})")
        return result, it.value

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

    def drpa_nmr_response(self, b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, omegas, weights,
                          *, complex_rpa_mode=0, xring_mode=0, need_mag=True, max_tile_mb=0, response_gpus=None):
        """GPU analytic RI-dRPA (+ optional LR-AC-SOSEX/AXK, exact Casida, and multi-GPU response_gpus) NMR response."""
        import ctypes
        from ._lib import check, lib
        from .gto_mgpu import parse_gpus

        b0 = np.ascontiguousarray(b0_ia, dtype=float)
        eo = np.ascontiguousarray(eo_act, dtype=float)
        ev_a = np.ascontiguousarray(ev, dtype=float)
        om = np.ascontiguousarray(omegas, dtype=float)
        wt = np.ascontiguousarray(weights, dtype=float)
        naux, noc, nv = b0.shape
        b1 = np.ascontiguousarray(b1_ia, dtype=float) if need_mag else None
        foo = np.ascontiguousarray(f1_oo, dtype=float) if need_mag else None
        fvv = np.ascontiguousarray(f1_vv, dtype=float) if need_mag else None
        if eo.shape != (noc,) or ev_a.shape != (nv,) or om.shape != wt.shape:
            raise ValueError("incompatible drpa_nmr_response array shapes")
        if need_mag and (b1.shape != (3, naux, noc, nv) or foo.shape != (3, noc, noc) or fvv.shape != (3, nv, nv)):
            raise ValueError("incompatible drpa_nmr_response magnetic array shapes")
        p0_oo = np.zeros((noc, noc), dtype=float)
        p0_vv = np.zeros((nv, nv), dtype=float)
        gam0 = np.zeros((naux, noc, nv), dtype=float)
        p1_oo = np.zeros((3, noc, noc), dtype=float) if need_mag else None
        p1_vv = np.zeros((3, nv, nv), dtype=float) if need_mag else None
        gam1 = np.zeros((3, naux, noc, nv), dtype=float) if need_mag else None
        if naux > 0 and noc > 0 and nv > 0 and om.size > 0:
            gpu_ids = np.ascontiguousarray(parse_gpus(response_gpus), dtype=np.int32) if response_gpus is not None else np.empty(0, dtype=np.int32)
            nranks = int(gpu_ids.size)
            layout = np.zeros((nranks, 4), dtype=np.int32) if nranks > 1 else None
            compute = np.zeros(nranks, dtype=float) if nranks > 1 else None
            check(lib().ldft_gto_drpa_nmr_response_ex(
                self._h, ctypes.c_int(naux), ctypes.c_int(noc), ctypes.c_int(nv),
                _ptr(b0), _opt_ptr(b1), _ptr(eo), _ptr(ev_a), _opt_ptr(foo), _opt_ptr(fvv),
                _ptr(om), _ptr(wt), ctypes.c_int(om.size),
                ctypes.c_int(int(complex_rpa_mode)), ctypes.c_int(int(xring_mode)),
                ctypes.c_int(1 if need_mag else 0), ctypes.c_int(int(max_tile_mb)),
                ctypes.c_int(nranks), _ptr(gpu_ids, "i") if nranks > 1 else None,
                _ptr(layout, "i") if layout is not None else None,
                _opt_ptr(compute),
                _ptr(p0_oo), _ptr(p0_vv), _ptr(gam0), _opt_ptr(p1_oo), _opt_ptr(p1_vv), _opt_ptr(gam1)))
        return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1

    def drpa_nmr_response_uks(self, b0_a, b1_a, eo_a, ev_a, f1_oo_a, f1_vv_a,
                              b0_b, b1_b, eo_b, ev_b, f1_oo_b, f1_vv_b, omegas, weights,
                              *, complex_rpa_mode=1, xring_mode=0, need_mag=True, max_tile_mb=0, response_gpus=None):
        """GPU analytic UKS 2-spin RI-dRPA (+ optional AC-SOSEX/AXK & response_gpus) NMR / 1-RDM response."""
        import ctypes
        from ._lib import check, lib
        from .gto_mgpu import parse_gpus

        b0a = np.ascontiguousarray(b0_a, dtype=float)
        b0b = np.ascontiguousarray(b0_b, dtype=float)
        eoa = np.ascontiguousarray(eo_a, dtype=float)
        eva = np.ascontiguousarray(ev_a, dtype=float)
        eob = np.ascontiguousarray(eo_b, dtype=float)
        evb = np.ascontiguousarray(ev_b, dtype=float)
        om = np.ascontiguousarray(omegas, dtype=float)
        wt = np.ascontiguousarray(weights, dtype=float)
        naux, noca, nva = b0a.shape
        _, nocb, nvb = b0b.shape
        b1a = np.ascontiguousarray(b1_a, dtype=float) if need_mag else None
        b1b = np.ascontiguousarray(b1_b, dtype=float) if need_mag else None
        fooa = np.ascontiguousarray(f1_oo_a, dtype=float) if need_mag else None
        fvva = np.ascontiguousarray(f1_vv_a, dtype=float) if need_mag else None
        foob = np.ascontiguousarray(f1_oo_b, dtype=float) if need_mag else None
        fvvb = np.ascontiguousarray(f1_vv_b, dtype=float) if need_mag else None
        p0_oo_a = np.zeros((noca, noca), dtype=float)
        p0_vv_a = np.zeros((nva, nva), dtype=float)
        gam0_a = np.zeros((naux, noca, nva), dtype=float)
        p0_oo_b = np.zeros((nocb, nocb), dtype=float)
        p0_vv_b = np.zeros((nvb, nvb), dtype=float)
        gam0_b = np.zeros((naux, nocb, nvb), dtype=float)
        p1_oo_a = np.zeros((3, noca, noca), dtype=float) if need_mag else None
        p1_vv_a = np.zeros((3, nva, nva), dtype=float) if need_mag else None
        gam1_a = np.zeros((3, naux, noca, nva), dtype=float) if need_mag else None
        p1_oo_b = np.zeros((3, nocb, nocb), dtype=float) if need_mag else None
        p1_vv_b = np.zeros((3, nvb, nvb), dtype=float) if need_mag else None
        gam1_b = np.zeros((3, naux, nocb, nvb), dtype=float) if need_mag else None
        if naux > 0 and om.size > 0 and ((noca > 0 and nva > 0) or (nocb > 0 and nvb > 0)):
            gpu_ids = np.ascontiguousarray(parse_gpus(response_gpus), dtype=np.int32) if response_gpus is not None else np.empty(0, dtype=np.int32)
            nranks = int(gpu_ids.size)
            layout = np.zeros((nranks, 4), dtype=np.int32) if nranks > 1 else None
            compute = np.zeros(nranks, dtype=float) if nranks > 1 else None
            check(lib().ldft_gto_drpa_nmr_response_uks(
                self._h, ctypes.c_int(naux),
                ctypes.c_int(noca), ctypes.c_int(nva), _opt_ptr(b0a), _opt_ptr(b1a), _opt_ptr(eoa), _opt_ptr(eva),
                _opt_ptr(fooa), _opt_ptr(fvva),
                ctypes.c_int(nocb), ctypes.c_int(nvb), _opt_ptr(b0b), _opt_ptr(b1b), _opt_ptr(eob), _opt_ptr(evb),
                _opt_ptr(foob), _opt_ptr(fvvb),
                _ptr(om), _ptr(wt), ctypes.c_int(om.size),
                ctypes.c_int(int(complex_rpa_mode)), ctypes.c_int(int(xring_mode)),
                ctypes.c_int(1 if need_mag else 0), ctypes.c_int(int(max_tile_mb)),
                ctypes.c_int(nranks), _ptr(gpu_ids, "i") if nranks > 1 else None,
                _ptr(layout, "i") if layout is not None else None,
                _opt_ptr(compute),
                _opt_ptr(p0_oo_a), _opt_ptr(p0_vv_a), _opt_ptr(gam0_a),
                _opt_ptr(p0_oo_b), _opt_ptr(p0_vv_b), _opt_ptr(gam0_b),
                _opt_ptr(p1_oo_a), _opt_ptr(p1_vv_a), _opt_ptr(gam1_a),
                _opt_ptr(p1_oo_b), _opt_ptr(p1_vv_b), _opt_ptr(gam1_b)))
        return (
            p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b, gam0_b,
            p1_oo_a, p1_vv_a, gam1_a, p1_oo_b, p1_vv_b, gam1_b,
        )

    def mp2_nmr_response(self, b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, c_os, c_ss, max_tile_mb=0,
                         *, reg_mode=0, reg_param=0.0, need_mag=True):
        """GPU unified 1-pass regularized SCS-RI-MP2 NMR / 1-RDM response (unreg, kappa, sigma2_p1, sigma2_p2)."""
        import ctypes
        from ._lib import check, lib

        b0 = np.ascontiguousarray(b0_ia, dtype=float)
        eo = np.ascontiguousarray(eo_act, dtype=float)
        ev_a = np.ascontiguousarray(ev, dtype=float)
        naux, noc, nv = b0.shape
        b1 = np.ascontiguousarray(b1_ia, dtype=float) if need_mag else None
        foo = np.ascontiguousarray(f1_oo, dtype=float) if need_mag else None
        fvv = np.ascontiguousarray(f1_vv, dtype=float) if need_mag else None
        if eo.shape != (noc,) or ev_a.shape != (nv,):
            raise ValueError("incompatible mp2_nmr_response array shapes")
        if need_mag and (b1.shape != (3, naux, noc, nv) or foo.shape != (3, noc, noc) or fvv.shape != (3, nv, nv)):
            raise ValueError("incompatible mp2_nmr_response magnetic array shapes")
        p0_oo = np.zeros((noc, noc), dtype=float)
        p0_vv = np.zeros((nv, nv), dtype=float)
        gam0 = np.zeros((naux, noc, nv), dtype=float)
        p1_oo = np.zeros((3, noc, noc), dtype=float) if need_mag else None
        p1_vv = np.zeros((3, nv, nv), dtype=float) if need_mag else None
        gam1 = np.zeros((3, naux, noc, nv), dtype=float) if need_mag else None
        if naux > 0 and noc > 0 and nv > 0 and (float(c_os) != 0.0 or float(c_ss) != 0.0):
            check(lib().ldft_gto_mp2_nmr_response_ex(
                self._h, ctypes.c_int(naux), ctypes.c_int(noc), ctypes.c_int(nv),
                _ptr(b0), _opt_ptr(b1), _ptr(eo), _ptr(ev_a), _opt_ptr(foo), _opt_ptr(fvv),
                ctypes.c_double(c_os), ctypes.c_double(c_ss),
                ctypes.c_int(int(reg_mode)), ctypes.c_double(reg_param),
                ctypes.c_int(1 if need_mag else 0), ctypes.c_int(int(max_tile_mb)),
                _ptr(p0_oo), _ptr(p0_vv), _ptr(gam0), _opt_ptr(p1_oo), _opt_ptr(p1_vv), _opt_ptr(gam1)))
        return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1

    def mp2_os_ab_nmr_response(self, b0_a, b1_a, eo_a, ev_a, f1_oo_a, f1_vv_a,
                               b0_b, b1_b, eo_b, ev_b, f1_oo_b, f1_vv_b, c_os,
                               *, reg_mode=0, reg_param=0.0, need_mag=True, max_tile_mb=0):
        """GPU unified 1-pass UKS opposite-spin (alpha-beta) regularized RI-MP2 NMR / 1-RDM response."""
        import ctypes
        from ._lib import check, lib

        b0a = np.ascontiguousarray(b0_a, dtype=float)
        b0b = np.ascontiguousarray(b0_b, dtype=float)
        eoa = np.ascontiguousarray(eo_a, dtype=float)
        eva = np.ascontiguousarray(ev_a, dtype=float)
        eob = np.ascontiguousarray(eo_b, dtype=float)
        evb = np.ascontiguousarray(ev_b, dtype=float)
        naux, noca, nva = b0a.shape
        _, nocb, nvb = b0b.shape
        b1a = np.ascontiguousarray(b1_a, dtype=float) if need_mag else None
        b1b = np.ascontiguousarray(b1_b, dtype=float) if need_mag else None
        fooa = np.ascontiguousarray(f1_oo_a, dtype=float) if need_mag else None
        fvva = np.ascontiguousarray(f1_vv_a, dtype=float) if need_mag else None
        foob = np.ascontiguousarray(f1_oo_b, dtype=float) if need_mag else None
        fvvb = np.ascontiguousarray(f1_vv_b, dtype=float) if need_mag else None
        p0_oo_a = np.zeros((noca, noca), dtype=float)
        p0_vv_a = np.zeros((nva, nva), dtype=float)
        gam0_a = np.zeros((naux, noca, nva), dtype=float)
        p0_oo_b = np.zeros((nocb, nocb), dtype=float)
        p0_vv_b = np.zeros((nvb, nvb), dtype=float)
        gam0_b = np.zeros((naux, nocb, nvb), dtype=float)
        p1_oo_a = np.zeros((3, noca, noca), dtype=float) if need_mag else None
        p1_vv_a = np.zeros((3, nva, nva), dtype=float) if need_mag else None
        gam1_a = np.zeros((3, naux, noca, nva), dtype=float) if need_mag else None
        p1_oo_b = np.zeros((3, nocb, nocb), dtype=float) if need_mag else None
        p1_vv_b = np.zeros((3, nvb, nvb), dtype=float) if need_mag else None
        gam1_b = np.zeros((3, naux, nocb, nvb), dtype=float) if need_mag else None
        if naux > 0 and noca > 0 and nva > 0 and nocb > 0 and nvb > 0 and float(c_os) != 0.0:
            check(lib().ldft_gto_mp2_os_ab_nmr_response(
                self._h, ctypes.c_int(naux),
                ctypes.c_int(noca), ctypes.c_int(nva), _ptr(b0a), _opt_ptr(b1a), _ptr(eoa), _ptr(eva),
                _opt_ptr(fooa), _opt_ptr(fvva),
                ctypes.c_int(nocb), ctypes.c_int(nvb), _ptr(b0b), _opt_ptr(b1b), _ptr(eob), _ptr(evb),
                _opt_ptr(foob), _opt_ptr(fvvb),
                ctypes.c_double(c_os), ctypes.c_int(int(reg_mode)), ctypes.c_double(reg_param),
                ctypes.c_int(1 if need_mag else 0), ctypes.c_int(int(max_tile_mb)),
                _ptr(p0_oo_a), _ptr(p0_vv_a), _ptr(gam0_a), _ptr(p0_oo_b), _ptr(p0_vv_b), _ptr(gam0_b),
                _opt_ptr(p1_oo_a), _opt_ptr(p1_vv_a), _opt_ptr(gam1_a),
                _opt_ptr(p1_oo_b), _opt_ptr(p1_vv_b), _opt_ptr(gam1_b)))
        return (
            p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b, gam0_b,
            p1_oo_a, p1_vv_a, gam1_a, p1_oo_b, p1_vv_b, gam1_b,
        )

    def _k_projected(self, dm, *, dm1=None, co=None, co1=None, need_j=False):
        """K[dm] Co and optionally d(K[dm] Co)/dB for the Co cached by set_k_right.

        Unlike giao_k_mat the returned field includes both the skew density and
        right-orbital response, and already uses the physical London sign.
        need_j appends the explicit (not moving-orbital) J^(1)[dm] Co.
        """
        from ._lib import check, lib
        n, o = self.nao, self._kright
        if dm.shape != (n, n):
            raise ValueError("projected exchange requires an AO density")
        mag = dm1 is not None
        if mag:
            if (co is None or co1 is None or co.shape != (n, o) or co1.shape != (3, n, o)
                    or dm1.shape != (3, n, n)):
                raise ValueError("inconsistent projected exchange field dimensions")
            co = np.asfortranarray(co, float)
            co1 = np.ascontiguousarray(co1.swapaxes(1, 2), float)
            dm1 = np.ascontiguousarray(0.5 * (dm1.swapaxes(1, 2) - dm1), float)
        elif co is not None or co1 is not None or need_j:
            raise ValueError("projected fields require dm1 with moving orbitals")
        dm = np.asfortranarray(0.5 * (dm + dm.T), float)
        out = np.empty((4 if mag else 1, o, n))
        j = np.empty((3, o, n)) if need_j else None
        check(lib().ldft_gto_exchange_projected(
            self._h, o, _ptr(dm), _opt_ptr(dm1), _opt_ptr(co), _opt_ptr(co1),
            _opt_ptr(self.centres() if mag else None), _ptr(out), _opt_ptr(j)))
        out = out.swapaxes(1, 2)
        if need_j:
            return out[0], out[1:], j.swapaxes(1, 2)
        return (out[0], out[1:]) if mag else out[0]

    def giao_k_mat(self, dm):
        """Single-pass exact FP64 GIAO exchange K^(1),x[M] (3, nao, nao) for any real symmetric AO matrix M."""
        from ._lib import check, lib
        d = np.asfortranarray(0.5 * (np.asarray(dm, dtype=float) + np.asarray(dm, dtype=float).T), float)
        vk = np.zeros((3, self.nao, self.nao), dtype=float)
        check(lib().ldft_gto_giao_k_mat(self._h, _ptr(d), _ptr(self.centres()), _ptr(vk)))
        return -np.ascontiguousarray(vk.transpose(0, 2, 1))

    def gamma_lagrangian_nmr(self, co, co_act, c_core, cv, c1, gam0, gam1, *, need_mag=True):
        """AO-contracted GPU 3-index correlated NMR Lagrangian L^Gamma_{aI} and L^Gamma_{ic} (0th & optional 1st order)."""
        import ctypes
        from ._lib import check, lib

        cof = np.asfortranarray(co, float)
        co_af = np.asfortranarray(co_act, float)
        cc_f = np.asfortranarray(c_core, float)
        cvf = np.asfortranarray(cv, float)
        c1_cm = np.ascontiguousarray(np.asarray(c1, dtype=float).transpose(0, 2, 1)) if need_mag else None
        g0 = np.ascontiguousarray(gam0, dtype=float)
        g1 = np.ascontiguousarray(gam1, dtype=float) if need_mag else None
        nocc = cof.shape[1]
        noc = co_af.shape[1]
        ncore = cc_f.shape[1]
        nv = cvf.shape[1]
        l0_ai = np.zeros((nv, nocc), dtype=float)
        l1_ai = np.zeros((3, nv, nocc), dtype=float) if need_mag else None
        l0_ic = np.zeros((noc, ncore), dtype=float)
        l1_ic = np.zeros((3, noc, ncore), dtype=float) if need_mag else None
        if self.naux > 0 and noc > 0 and nv > 0 and nocc > 0:
            check(lib().ldft_gto_gamma_lagrangian_nmr_ex(
                self._h,
                _opt_ptr(cof), ctypes.c_int(nocc),
                _opt_ptr(co_af), ctypes.c_int(noc),
                _opt_ptr(cc_f), ctypes.c_int(ncore),
                _opt_ptr(cvf), ctypes.c_int(nv),
                _opt_ptr(c1_cm), _ptr(g0), _opt_ptr(g1), _ptr(self.centres()),
                ctypes.c_int(1 if need_mag else 0),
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

    def fxc_set_ref_uks(self, xa0, xb0):
        """Cache UKS ground-state grid densities of D_0a = xa0 @ xa0.T, D_0b = xb0 @ xb0.T for fxc_apply_uks / fxc_giao_uks."""
        import ctypes
        from ._lib import check, lib

        xaf = np.asfortranarray(xa0, float)
        xbf = np.asfortranarray(xb0, float)
        check(lib().ldft_gto_fxc_set_ref_uks(
            self._h, _opt_ptr(xaf), ctypes.c_int(xaf.shape[1]), _opt_ptr(xbf), ctypes.c_int(xbf.shape[1])))

    def fxc_apply_uks(self, kind="pbe", x_scale=1.0, c_scale=1.0, omega=0.0,
                      dxa=None, dya=None, dxb=None, dyb=None, dma_delta=None, dmb_delta=None,
                      h=1e-6, proj_right=False):
        """Fused single-pass GPU central-FD UKS f_xc[delta_Da, delta_Db] (matrix or right-projected factor mode)."""
        import ctypes
        from ._lib import check, lib

        if dma_delta is not None or dmb_delta is not None:
            if proj_right:
                raise ValueError("proj_right=True requires (dxa, dya, dxb, dyb) factor mode")
            va = np.zeros((self.nao, self.nao), order="F")
            vb = np.zeros((self.nao, self.nao), order="F")
            dma = None if dma_delta is None else np.asfortranarray(
                0.5 * (np.asarray(dma_delta, float) + np.asarray(dma_delta, float).T), float)
            dmb = None if dmb_delta is None else np.asfortranarray(
                0.5 * (np.asarray(dmb_delta, float) + np.asarray(dmb_delta, float).T), float)
            check(lib().ldft_gto_fxc_apply_uks(
                self._h, ctypes.c_int(self._KINDS[kind]), ctypes.c_double(x_scale), ctypes.c_double(c_scale),
                ctypes.c_double(omega), _opt_ptr(dma), None, ctypes.c_int(-1), _opt_ptr(dmb), None, ctypes.c_int(-1),
                ctypes.c_double(h), ctypes.c_int(0), _ptr(va), _ptr(vb)))
            return np.ascontiguousarray(va), np.ascontiguousarray(vb)
        dxaf = np.asfortranarray(dxa, float) if dxa is not None else np.zeros((self.nao, 0), order="F")
        dyaf = dxaf if dya is None else np.asfortranarray(dya, float)
        dxbf = np.asfortranarray(dxb, float) if dxb is not None else np.zeros((self.nao, 0), order="F")
        dybf = dxbf if dyb is None else np.asfortranarray(dyb, float)
        na_d, nb_d = dxaf.shape[1], dxbf.shape[1]
        if dyaf.shape != (self.nao, na_d) or dybf.shape != (self.nao, nb_d):
            raise ValueError("incompatible fxc_apply_uks factor shapes")
        va = np.zeros((self.nao, na_d) if proj_right else (self.nao, self.nao), order="F")
        vb = np.zeros((self.nao, nb_d) if proj_right else (self.nao, self.nao), order="F")
        check(lib().ldft_gto_fxc_apply_uks(
            self._h, ctypes.c_int(self._KINDS[kind]), ctypes.c_double(x_scale), ctypes.c_double(c_scale),
            ctypes.c_double(omega), _opt_ptr(dxaf), _opt_ptr(dyaf), ctypes.c_int(na_d),
            _opt_ptr(dxbf), _opt_ptr(dybf), ctypes.c_int(nb_d), ctypes.c_double(h),
            ctypes.c_int(1 if proj_right else 0), _opt_ptr(va), _opt_ptr(vb)))
        return np.ascontiguousarray(va), np.ascontiguousarray(vb)

    def fxc_giao_uks(self, dma_delta, dmb_delta, kind="pbe", x_scale=1.0, c_scale=1.0, omega=0.0, h=1e-6):
        """Fused single-pass GPU central-FD dV_xc^(1),x_UKS / d(Da, Db) [dma_delta, dmb_delta] -> (va, vb) (3, nao, nao)."""
        import ctypes
        from ._lib import check, lib

        dma = None if dma_delta is None else np.asfortranarray(
            0.5 * (np.asarray(dma_delta, float) + np.asarray(dma_delta, float).T), float)
        dmb = None if dmb_delta is None else np.asfortranarray(
            0.5 * (np.asarray(dmb_delta, float) + np.asarray(dmb_delta, float).T), float)
        va = np.zeros((3, self.nao, self.nao), dtype=float)
        vb = np.zeros((3, self.nao, self.nao), dtype=float)
        check(lib().ldft_gto_fxc_giao_uks(
            self._h, ctypes.c_int(self._KINDS[kind]), ctypes.c_double(x_scale), ctypes.c_double(c_scale),
            ctypes.c_double(omega), _opt_ptr(dma), _opt_ptr(dmb), ctypes.c_double(h), _ptr(va), _ptr(vb)))
        return np.ascontiguousarray(va.transpose(0, 2, 1)), np.ascontiguousarray(vb.transpose(0, 2, 1))


def _thc_shell_rotation(k: int) -> np.ndarray:
    """Deterministic coordinate-independent SO(3) rotation for radial shell index k.

    Golden-angle Euler twists break ray collinearity across stacked Lebedev shells,
    reducing LS-THC metric condition number and energy error by 10x-25x at fixed N_mu
    while preserving C^infinity smoothness with respect to nuclear coordinates.
    """
    a = 2.399963229728653 * k
    b = 1.1547005383792515 * k
    c = 0.7853981633974483 * k
    ca, sa = np.cos(a), np.sin(a)
    cb, sb = np.cos(b), np.sin(b)
    cc, sc = np.cos(c), np.sin(c)
    rz1 = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=float)
    rz2 = np.array([[cc, -sc, 0.0], [sc, cc, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return rz1 @ ry @ rz2


def _thc_grid_spec(chg: int, na: int, lmax: int, level: int):
    """Return (rmin_f, rmax_f, n_rad, angular_tiers) by element Z, atomic AO count, max l, and level (0/1/2/3).

    Level 3 is an NMR-grade radial-extended grid (finer inner core cutoff, outer dipole tail to 9.0*r0
    for Theorem-3 r_mu * phi_a * phi_b accuracy, and +4 radial shells over level 2 without angular
    overcompleteness) giving <= 0.02 ppm GIAO NMR parity on pcSseg-* bases while leaving levels 0-2 unchanged.
    """
    lvl = max(0, int(level))
    rad_add = 0 if lvl == 0 else (2 if lvl == 1 else (4 if lvl == 2 else 8))
    rmax_f = 9.0 if lvl >= 3 else 5.5
    if chg <= 2:
        rmin_f = 0.01 if lvl >= 3 else 0.02
        n_rad = (6 if na <= 7 else 8) + rad_add
        tiers = ((0.0, 0.22, 6), (0.22, 2.2, 14), (2.2, np.inf, 6))
    elif chg <= 18:
        rmin_f = 0.0075 if lvl >= 3 else 0.015
        if na <= 18:
            n_rad = 11 + rad_add
            n_hi = 38 if lmax >= 2 else 26
            tiers = ((0.0, 0.20, 6), (0.20, 0.50, 14), (0.50, 2.0, n_hi), (2.0, 3.2, 14), (3.2, np.inf, 6))
        elif na > 42 or lmax >= 4:
            n_rad = 16 + rad_add
            tiers = (
                (0.0, 0.16, 6), (0.16, 0.45, 14), (0.45, 0.72, 26), (0.72, 1.85, 50),
                (1.85, 2.7, 26), (2.7, 3.6, 14), (3.6, np.inf, 6),
            )
        else:
            n_rad = 14 + rad_add
            tiers = (
                (0.0, 0.16, 6), (0.16, 0.45, 14), (0.45, 0.72, 26), (0.72, 1.85, 38),
                (1.85, 2.7, 26), (2.7, 3.6, 14), (3.6, np.inf, 6),
            )
    else:
        rmin_f = 0.002 if lvl >= 3 else 0.004
        n_rad = (18 if na > 42 else 16) + rad_add
        n_hi = 50 if lmax >= 3 else 38
        tiers = (
            (0.0, 0.04, 6), (0.04, 0.16, 14), (0.16, 0.40, 26), (0.40, 1.9, n_hi),
            (1.9, 3.0, 26), (3.0, 5.5, 14), (5.5, np.inf, 14),
        ) if lvl >= 3 else (
            (0.0, 0.04, 6), (0.04, 0.16, 14), (0.16, 0.40, 26), (0.40, 1.9, n_hi),
            (1.9, 3.0, 26), (3.0, np.inf, 14),
        )
    if lvl >= 2 and lmax >= 2:
        tiers = tuple((lo, hi, 50 if n_ang == 38 else n_ang) for lo, hi, n_ang in tiers)
    return rmin_f, rmax_f, n_rad, tiers


def build_thc_grid_with_meta(mol, level=None):
    """Build a fixed C^infinity smooth atom-centered Becke grid for AO-LS-THC with nuclear-gradient metadata.

    Uses element- and basis-aware windowed Treutler-Ahlrichs radial shells, deterministic
    golden-angle per-shell rotated Lebedev spheres, and smooth unadjusted original Becke
    partitioning via PySCF's ``gen_grid.get_partition`` with zero coordinate-dependent pruning
    or random pivots (Parrish et al., JCP 138, 194107 (2013); Song & Martinez, JCP 147, 161723 (2017)).

    Returns ``(coords, weights, owner, vol)`` with shapes ``(nmu, 3)``, ``(nmu,)``, ``(nmu,)`` (int32),
    and ``(nmu,)`` (float64).
    """
    from pyscf import gto as pyscf_gto
    from pyscf.dft import gen_grid

    if level is None:
        env = os.environ.get("LOUPDFT_THC_GRID_LEVEL", "0").strip()
        level = int(env) if env else 0
    else:
        level = int(level)

    sl = mol.aoslice_by_atom()
    sym_info = {}
    for ia in range(mol.natm):
        sym = mol.atom_symbol(ia)
        na_i = int(sl[ia, 3] - sl[ia, 2])
        sh0, sh1 = int(sl[ia, 0]), int(sl[ia, 1])
        lmax_i = max((int(mol.bas_angular(s)) for s in range(sh0, sh1)), default=0)
        prev_na, prev_l = sym_info.get(sym, (0, 0))
        sym_info[sym] = (max(prev_na, na_i), max(prev_l, lmax_i))

    bragg = gen_grid.radi.BRAGG_RADII
    atom_grids_tab = {}
    for sym, (na, lmax) in sym_info.items():
        chg = int(pyscf_gto.charge(sym))
        chg_rad = max(1, chg)
        rmin_f, rmax_f, n_rad, tiers = _thc_grid_spec(chg, na, lmax, level)
        r0 = float(bragg[chg_rad]) if chg_rad < len(bragg) and bragg[chg_rad] > 0 else 1.0
        rads, dr = gen_grid.radi.treutler_ahlrichs(n_rad, chg_rad)
        mask = (rads >= rmin_f * r0) & (rads <= rmax_f * r0)
        if int(np.sum(mask)) >= 3:
            rads, dr = rads[mask], dr[mask]
        x = rads / r0
        angs = np.full(len(x), tiers[-1][2], dtype=int)
        for lo, hi, n_ang in reversed(tiers):
            angs[(x >= lo) & (x < hi)] = n_ang
        coords_list, weights_list = [], []
        for k, (rk, drk, nak) in enumerate(zip(rads, dr, angs)):
            leb = gen_grid.MakeAngularGrid(int(nak))
            xyz = leb[:, :3] @ _thc_shell_rotation(k).T
            coords_list.append(rk * xyz)
            weights_list.append((4.0 * np.pi * rk * rk * drk) * leb[:, 3])
        atom_grids_tab[sym] = (np.vstack(coords_list), np.concatenate(weights_list))

    coords, weights = gen_grid.get_partition(mol, atom_grids_tab)
    owner_parts = []
    vol_parts = []
    for ia in range(mol.natm):
        v_ia = atom_grids_tab[mol.atom_symbol(ia)][1]
        owner_parts.append(np.full(v_ia.shape[0], ia, dtype=np.int32))
        vol_parts.append(v_ia)
    owner = np.concatenate(owner_parts) if owner_parts else np.zeros(0, dtype=np.int32)
    vol = np.concatenate(vol_parts) if vol_parts else np.zeros(0, dtype=np.float64)
    keep = weights > 1e-16
    return (
        np.ascontiguousarray(coords[keep], dtype=float),
        np.ascontiguousarray(weights[keep], dtype=float),
        np.ascontiguousarray(owner[keep], dtype=np.int32),
        np.ascontiguousarray(vol[keep], dtype=float),
    )


def build_thc_grid(mol, level=None):
    coords, weights, _, _ = build_thc_grid_with_meta(mol, level=level)
    return coords, weights


class ThcFit:
    """AO-level Least-Squares Tensor Hypercontraction (AO-LS-THC) correlation engine.

    Wraps ``ldft_gto_thc`` with strictly O(N^2) GPU VRAM (zero B_{P,ia} materialized) for:
      - O(N^3) LR-dRPA + O(N^4) LR-AC-SOSEX / LR-AXK (exact Theorem-2 1-e cancellation),
      - O(N^3) OS-MP2 + strict O(N^3) sparse-Z_sr ``sr_cross`` SS-MP2-X difference,
      - Smooth C^infinity THC gradient unrelaxed 1-RDM blocks (``drpa_grad_dz``),
      - Theorem-3 O(N^3) GIAO LR-dRPA magnetic response (``nmr_response``).

    References
    ----------
    - LS-THC: Parrish, Hohenstein, Martinez & Sherrill, JCP 137, 224106 (2012); JCP 138, 194107 (2013).
    - Smooth THC gradients: Song & Martinez, JCP 147, 161723 (2017); Burow et al., JCTC 10, 180 (2014).
    - Regularized MP2 & contour-shifted Laplace: Lee & Head-Gordon, JCTC 14, 5203 (2018);
      Shee et al., JPCL 12, 12084 (2021).
    - GIAO correlated NMR: Gauss, JCP 99, 3629 (1993).
    """

    def __init__(self, fit_lr, coords=None, weights=None, *, fit_full=None, tikhonov=1e-10,
                 sr_omega=None, sr_pair_thr=1e-10, sr_rcut_mult=4.6, build_mag=False, grid_level=None,
                 theta_only=False):
        import ctypes
        from ._lib import check

        self._h = None
        self._fit_lr = None
        self._fit_full = None
        if not isinstance(fit_lr, DensityFit) or fit_lr._h is None:
            raise ValueError("ThcFit requires an open single-GPU stored dense DensityFit as fit_lr")
        if len(fit_lr.gpus) > 1 or fit_lr.fit_method != "dense" or fit_lr.direct:
            raise ValueError("ThcFit requires single-GPU stored dense DensityFit (not multi-GPU, local, or direct)")
        if fit_full is not None:
            if not isinstance(fit_full, DensityFit) or fit_full._h is None:
                raise ValueError("fit_full must be an open single-GPU stored dense DensityFit")
            if len(fit_full.gpus) > 1 or fit_full.fit_method != "dense" or fit_full.direct:
                raise ValueError("fit_full must be a single-GPU stored dense DensityFit")
            if fit_full.nao != fit_lr.nao:
                raise ValueError(f"fit_full nao ({fit_full.nao}) != fit_lr nao ({fit_lr.nao})")

        if coords is None or weights is None:
            if coords is not None or weights is not None:
                raise ValueError("provide both coords and weights, or neither to build the default Becke THC grid")
            coords, weights = build_thc_grid(fit_lr.mol, level=grid_level)
        c_arr = np.ascontiguousarray(coords, dtype=float)
        w_arr = np.ascontiguousarray(weights, dtype=float)
        if c_arr.ndim != 2 or c_arr.shape[1] != 3 or w_arr.ndim != 1 or w_arr.shape[0] != c_arr.shape[0] or c_arr.shape[0] == 0:
            raise ValueError("coords must have shape (nmu, 3) and weights shape (nmu,) with nmu > 0")
        nmu = int(c_arr.shape[0])
        pts = np.empty((nmu, 4), dtype=float)
        pts[:, :3] = c_arr
        pts[:, 3] = w_arr

        if sr_omega is None:
            sr_omega = float(fit_lr.omega) if (fit_full is not None and fit_lr.omega > 0.0) else 0.0
        else:
            sr_omega = float(sr_omega)
        ao_centers = np.ascontiguousarray(fit_lr.centres(), dtype=float) if build_mag else None

        h = ctypes.c_void_p()
        c_lib = _thc_lib()
        fn_ex = getattr(c_lib, "ldft_gto_thc_new_ex", None)
        if fn_ex is not None:
            check(fn_ex(
                fit_lr._h,
                ctypes.c_int(nmu),
                _ptr(pts),
                _opt_ptr(ao_centers),
                fit_full._h if fit_full is not None else None,
                ctypes.c_double(float(tikhonov)),
                ctypes.c_double(sr_omega),
                ctypes.c_double(float(sr_pair_thr)),
                ctypes.c_double(float(sr_rcut_mult)),
                ctypes.c_int(1 if build_mag else 0),
                ctypes.c_int(1 if theta_only else 0),
                ctypes.byref(h),
            ))
        else:
            if theta_only:
                raise NotImplementedError("ldft_gto_thc_new_ex (theta_only) is not compiled in this libloupdft.so")
            check(c_lib.ldft_gto_thc_new(
                fit_lr._h,
                ctypes.c_int(nmu),
                _ptr(pts),
                _opt_ptr(ao_centers),
                fit_full._h if fit_full is not None else None,
                ctypes.c_double(float(tikhonov)),
                ctypes.c_double(sr_omega),
                ctypes.c_double(float(sr_pair_thr)),
                ctypes.c_double(float(sr_rcut_mult)),
                ctypes.c_int(1 if build_mag else 0),
                ctypes.byref(h),
            ))
        self._h = h
        self._fit_lr = fit_lr
        self._fit_full = fit_full
        self.mol = fit_lr.mol
        self.nao = fit_lr.nao
        self.build_mag = bool(build_mag)
        self.theta_only = bool(theta_only)
        self.sr_omega = sr_omega
        self.nmu, self.sr_npairs = self.info()

    def _require_handle(self):
        if not self._h:
            raise RuntimeError("ThcFit has been closed")
        return self._h

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Release the native GPU THC buffers immediately."""
        h = getattr(self, "_h", None)
        if h:
            try:
                _thc_lib().ldft_gto_thc_free(h)
            except ImportError:
                pass
            self._h = None
        self._fit_lr = None
        self._fit_full = None

    def __del__(self):
        self.close()

    def info(self) -> tuple[int, int]:
        """Return (nmu, sr_npairs) for this THC operator."""
        import ctypes
        from ._lib import check

        h = self._require_handle()
        nmu = ctypes.c_int()
        sr_npairs = ctypes.c_int()
        check(_thc_lib().ldft_gto_thc_info(h, ctypes.byref(nmu), ctypes.byref(sr_npairs)))
        return int(nmu.value), int(sr_npairs.value)

    def info_ex(self) -> dict:
        """Return extended THC info {'nmu', 'sr_npairs', 'solver_mode', 'solve_residual', 'theta_only'}."""
        import ctypes
        from ._lib import check

        h = self._require_handle()
        fn = getattr(_thc_lib(), "ldft_gto_thc_info_ex", None)
        if fn is None:
            nmu, sr_npairs = self.info()
            return {
                "nmu": nmu,
                "sr_npairs": sr_npairs,
                "solver_mode": 0,
                "solve_residual": 0.0,
                "theta_only": bool(self.theta_only),
            }
        nmu, sr_npairs, smode = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        sres = ctypes.c_double()
        check(fn(h, ctypes.byref(nmu), ctypes.byref(sr_npairs), ctypes.byref(smode), ctypes.byref(sres)))
        return {
            "nmu": int(nmu.value),
            "sr_npairs": int(sr_npairs.value),
            "solver_mode": int(smode.value),
            "solve_residual": float(sres.value),
            "theta_only": bool(self.theta_only),
        }

    @staticmethod
    def _make_response_layout(ids, wall_s, mode, use_f32):
        devices = len({int(g) for g in ids})
        backend = "single" if len(ids) == 1 else "shared" if devices == 1 else "peer"
        return {
            "backend": backend,
            "thc": True,
            "mode": int(mode),
            "wall_s": float(wall_s),
            "devices": devices,
            "gpus": [int(g) for g in ids],
            "precision": "fp32" if use_f32 else "fp64",
        }

    def lr_rpa_xring(self, co, cv, eps_o, eps_v, omegas, weights, spin_factor=2.0, xring_mode=1, use_f32=True,
                     *, response_gpus=None):
        """AO-LS-THC O(N^3) LR-dRPA + O(N^4) LR-AC-SOSEX / AXK (strictly O(N^2) VRAM)."""
        import ctypes
        import time
        from ._lib import check

        h = self._require_handle()
        cof = np.asfortranarray(co, float)
        cvf = np.asfortranarray(cv, float)
        eo = np.ascontiguousarray(eps_o, float)
        ev = np.ascontiguousarray(eps_v, float)
        om = np.ascontiguousarray(omegas, float)
        wt = np.ascontiguousarray(weights, float)
        if xring_mode not in (0, 1, 2):
            raise ValueError(f"lr_rpa_xring supports xring_mode 0, 1, or 2, got {xring_mode!r}")
        if (eo.ndim != 1 or ev.ndim != 1 or cof.shape != (self.nao, eo.size) or cvf.shape != (self.nao, ev.size)
                or om.ndim != 1 or wt.shape != om.shape or not om.size):
            raise ValueError("incompatible THC RPA orbital or quadrature dimensions")
        if eo.size and ev.size and not float(ev.min() - eo.max()) > 1e-14:
            raise ValueError("THC RPA requires a positive excitation gap")
        ids = _parse_response_gpu_ids(response_gpus)
        nranks = 0 if ids is None else int(ids.size)
        ec_drpa = ctypes.c_double()
        ec_xring = ctypes.c_double()
        ec_os = ctypes.c_double()
        tim = np.zeros(5, dtype=float)
        t0 = time.perf_counter()
        check(_thc_lib().ldft_gto_thc_lr_rpa_xring(
            h, _opt_ptr(cof), ctypes.c_int(eo.size), _opt_ptr(cvf), ctypes.c_int(ev.size),
            _opt_ptr(eo), _opt_ptr(ev), _ptr(om), _ptr(wt), ctypes.c_int(om.size),
            ctypes.c_double(float(spin_factor)), ctypes.c_int(int(xring_mode)),
            ctypes.c_int(1 if use_f32 else 0), ctypes.c_int(nranks), _opt_ptr(ids, "i"),
            ctypes.byref(ec_drpa), ctypes.byref(ec_xring), ctypes.byref(ec_os), _ptr(tim),
        ))
        wall = time.perf_counter() - t0
        tdict = {
            "bia": float(tim[0]), "scale": float(tim[1]), "gemm": float(tim[2]),
            "chol": float(tim[3]), "xring": float(tim[4]),
            "ec_os_mp2": float(ec_os.value),
        }
        if ids is not None:
            tdict["response_layout"] = self._make_response_layout(ids, wall, xring_mode, use_f32)
        return float(ec_drpa.value), float(ec_xring.value), tdict

    def lr_rpa_xring_uks(self, co_a, cv_a, eps_oa, eps_va, co_b, cv_b, eps_ob, eps_vb, omegas, weights,
                         xring_mode=1, use_f32=True, *, response_gpus=None):
        """Unrestricted AO-LS-THC O(N^3) LR-dRPA + O(N^4) LR-AC-SOSEX / AXK."""
        import ctypes
        import time
        from ._lib import check

        h = self._require_handle()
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
        if xring_mode not in (0, 1, 2):
            raise ValueError(f"lr_rpa_xring_uks supports xring_mode 0, 1, or 2, got {xring_mode!r}")
        if (eoa.ndim != 1 or eva.ndim != 1 or coa.shape != (self.nao, eoa.size) or cva.shape != (self.nao, eva.size)
                or eob.ndim != 1 or evb.ndim != 1 or cob.shape != (self.nao, eob.size) or cvb.shape != (self.nao, evb.size)
                or om.ndim != 1 or wt.shape != om.shape or not om.size):
            raise ValueError("incompatible UKS THC RPA orbital or quadrature dimensions")
        if eoa.size and eva.size and not float(eva.min() - eoa.max()) > 1e-14:
            raise ValueError("UKS THC RPA requires a positive alpha excitation gap")
        if eob.size and evb.size and not float(evb.min() - eob.max()) > 1e-14:
            raise ValueError("UKS THC RPA requires a positive beta excitation gap")
        ids = _parse_response_gpu_ids(response_gpus)
        nranks = 0 if ids is None else int(ids.size)
        ec_drpa = ctypes.c_double()
        ec_xring = ctypes.c_double()
        ec_os = ctypes.c_double()
        tim = np.zeros(5, dtype=float)
        t0 = time.perf_counter()
        check(_thc_lib().ldft_gto_thc_lr_rpa_xring_uks(
            h,
            _opt_ptr(coa), ctypes.c_int(eoa.size), _opt_ptr(cva), ctypes.c_int(eva.size), _opt_ptr(eoa), _opt_ptr(eva),
            _opt_ptr(cob), ctypes.c_int(eob.size), _opt_ptr(cvb), ctypes.c_int(evb.size), _opt_ptr(eob), _opt_ptr(evb),
            _ptr(om), _ptr(wt), ctypes.c_int(om.size), ctypes.c_int(int(xring_mode)),
            ctypes.c_int(1 if use_f32 else 0), ctypes.c_int(nranks), _opt_ptr(ids, "i"),
            ctypes.byref(ec_drpa), ctypes.byref(ec_xring), ctypes.byref(ec_os), _ptr(tim),
        ))
        wall = time.perf_counter() - t0
        tdict = {
            "bia": float(tim[0]), "scale": float(tim[1]), "gemm": float(tim[2]),
            "chol": float(tim[3]), "xring": float(tim[4]),
            "ec_os_mp2": float(ec_os.value),
        }
        if ids is not None:
            tdict["response_layout"] = self._make_response_layout(ids, wall, xring_mode, use_f32)
        return float(ec_drpa.value), float(ec_xring.value), tdict

    def sr_cross_mp2(self, co, cv, eps_o, eps_v, reg_kind=0, reg_param=0.0, spin_factor=2.0, use_f32=True,
                     *, response_gpus=None):
        """AO-LS-THC O(N^3) OS-MP2 + strict O(N^3) sparse-Z_sr `sr_cross` SS-MP2-X difference.

        Returns ``(ec_os_diff, ec_ss_diff, timings)`` where ``ec_os_diff = E_OS(full) - E_OS(lr)``
        and ``ec_ss_diff = E_SS(full) - E_SS(lr)``.
        """
        import ctypes
        import time
        from ._lib import check

        h = self._require_handle()
        rk = _parse_reg_kind(reg_kind)
        rp = float(reg_param)
        cof = np.asfortranarray(co, float)
        cvf = np.asfortranarray(cv, float)
        eo = np.ascontiguousarray(eps_o, float)
        ev = np.ascontiguousarray(eps_v, float)
        if eo.ndim != 1 or ev.ndim != 1 or cof.shape != (self.nao, eo.size) or cvf.shape != (self.nao, ev.size):
            raise ValueError("incompatible THC sr_cross_mp2 orbital dimensions")
        if eo.size and ev.size:
            gap = float(ev.min() - eo.max())
            if rk in (0, 1) and not gap > 1e-14:
                raise ValueError("THC sr_cross_mp2 requires a positive excitation gap for reg_kind in (0, 1)")
            if rk in (2, 3) and gap < -1e-12:
                raise ValueError("THC sr_cross_mp2 requires non-negative excitation gaps")
        ids = _parse_response_gpu_ids(response_gpus)
        nranks = 0 if ids is None else int(ids.size)
        ec_os = ctypes.c_double()
        ec_ss = ctypes.c_double()
        tim = np.zeros(5, dtype=float)
        t0 = time.perf_counter()
        check(_thc_lib().ldft_gto_thc_sr_cross_mp2(
            h, _opt_ptr(cof), ctypes.c_int(eo.size), _opt_ptr(cvf), ctypes.c_int(ev.size),
            _opt_ptr(eo), _opt_ptr(ev), ctypes.c_int(rk), ctypes.c_double(rp),
            ctypes.c_double(float(spin_factor)), ctypes.c_int(1 if use_f32 else 0),
            ctypes.c_int(nranks), _opt_ptr(ids, "i"),
            ctypes.byref(ec_os), ctypes.byref(ec_ss), _ptr(tim),
        ))
        wall = time.perf_counter() - t0
        tdict = {
            "bia": float(tim[0]), "scale": float(tim[1]), "gemm": float(tim[2]),
            "chol": float(tim[3]), "xring": float(tim[4]),
        }
        if ids is not None:
            tdict["response_layout"] = self._make_response_layout(ids, wall, 7, use_f32)
        return float(ec_os.value), float(ec_ss.value), tdict

    def sr_cross_mp2_uks(self, co_a, cv_a, eps_oa, eps_va, co_b, cv_b, eps_ob, eps_vb,
                         reg_kind=0, reg_param=0.0, use_f32=True, *, response_gpus=None):
        """Unrestricted AO-LS-THC O(N^3) OS + sparse-Z_sr SS `sr_cross` MP2 difference."""
        import ctypes
        import time
        from ._lib import check

        h = self._require_handle()
        rk = _parse_reg_kind(reg_kind)
        rp = float(reg_param)
        coa = np.asfortranarray(co_a, float)
        cva = np.asfortranarray(cv_a, float)
        eoa = np.ascontiguousarray(eps_oa, float)
        eva = np.ascontiguousarray(eps_va, float)
        cob = np.asfortranarray(co_b, float)
        cvb = np.asfortranarray(cv_b, float)
        eob = np.ascontiguousarray(eps_ob, float)
        evb = np.ascontiguousarray(eps_vb, float)
        if (eoa.ndim != 1 or eva.ndim != 1 or coa.shape != (self.nao, eoa.size) or cva.shape != (self.nao, eva.size)
                or eob.ndim != 1 or evb.ndim != 1 or cob.shape != (self.nao, eob.size) or cvb.shape != (self.nao, evb.size)):
            raise ValueError("incompatible UKS THC sr_cross_mp2 orbital dimensions")
        for eo_s, ev_s, lbl in ((eoa, eva, "alpha"), (eob, evb, "beta")):
            if eo_s.size and ev_s.size:
                gap = float(ev_s.min() - eo_s.max())
                if rk in (0, 1) and not gap > 1e-14:
                    raise ValueError(f"UKS THC sr_cross_mp2 requires a positive {lbl} excitation gap")
                if rk in (2, 3) and gap < -1e-12:
                    raise ValueError(f"UKS THC sr_cross_mp2 requires non-negative {lbl} excitation gaps")
        ids = _parse_response_gpu_ids(response_gpus)
        nranks = 0 if ids is None else int(ids.size)
        ec_os = ctypes.c_double()
        ec_ss = ctypes.c_double()
        tim = np.zeros(5, dtype=float)
        t0 = time.perf_counter()
        check(_thc_lib().ldft_gto_thc_sr_cross_mp2_uks(
            h,
            _opt_ptr(coa), ctypes.c_int(eoa.size), _opt_ptr(cva), ctypes.c_int(eva.size), _opt_ptr(eoa), _opt_ptr(eva),
            _opt_ptr(cob), ctypes.c_int(eob.size), _opt_ptr(cvb), ctypes.c_int(evb.size), _opt_ptr(eob), _opt_ptr(evb),
            ctypes.c_int(rk), ctypes.c_double(rp), ctypes.c_int(1 if use_f32 else 0),
            ctypes.c_int(nranks), _opt_ptr(ids, "i"),
            ctypes.byref(ec_os), ctypes.byref(ec_ss), _ptr(tim),
        ))
        wall = time.perf_counter() - t0
        tdict = {
            "bia": float(tim[0]), "scale": float(tim[1]), "gemm": float(tim[2]),
            "chol": float(tim[3]), "xring": float(tim[4]),
        }
        if ids is not None:
            tdict["response_layout"] = self._make_response_layout(ids, wall, 7, use_f32)
        return float(ec_os.value), float(ec_ss.value), tdict

    def drpa_grad_dz(self, co, cv, eps_o, eps_v, omegas, weights, spin_factor=2.0, xring_mode=0):
        """Smooth C^infinity AO-LS-THC unrelaxed 1-RDM blocks (p0_oo, p0_vv) & correlation energy."""
        import ctypes
        from ._lib import check

        h = self._require_handle()
        cof = np.asfortranarray(co, float)
        cvf = np.asfortranarray(cv, float)
        eo = np.ascontiguousarray(eps_o, float)
        ev = np.ascontiguousarray(eps_v, float)
        om = np.ascontiguousarray(omegas, float)
        wt = np.ascontiguousarray(weights, float)
        if xring_mode not in (0, 1, 2):
            raise ValueError(f"drpa_grad_dz supports xring_mode 0, 1, or 2, got {xring_mode!r}")
        if (eo.ndim != 1 or ev.ndim != 1 or cof.shape != (self.nao, eo.size) or cvf.shape != (self.nao, ev.size)
                or om.ndim != 1 or wt.shape != om.shape or not om.size):
            raise ValueError("incompatible THC drpa_grad_dz dimensions")
        p0_oo = np.zeros((eo.size, eo.size), dtype=float)
        p0_vv = np.zeros((ev.size, ev.size), dtype=float)
        ec_drpa = ctypes.c_double()
        ec_xring = ctypes.c_double()
        if eo.size > 0 and ev.size > 0:
            check(_thc_lib().ldft_gto_thc_drpa_grad_dz(
                h, _ptr(cof), ctypes.c_int(eo.size), _ptr(cvf), ctypes.c_int(ev.size),
                _ptr(eo), _ptr(ev), _ptr(om), _ptr(wt), ctypes.c_int(om.size),
                ctypes.c_double(float(spin_factor)), ctypes.c_int(int(xring_mode)),
                _ptr(p0_oo), _ptr(p0_vv), ctypes.byref(ec_drpa), ctypes.byref(ec_xring),
            ))
        return p0_oo, p0_vv, float(ec_drpa.value), float(ec_xring.value)

    def drpa_grad_dz_uks(self, co_a, cv_a, eps_oa, eps_va, co_b, cv_b, eps_ob, eps_vb, omegas, weights,
                         xring_mode=0):
        """Unrestricted smooth AO-LS-THC unrelaxed 1-RDM blocks (p0_oo_a, p0_vv_a, p0_oo_b, p0_vv_b) & energy."""
        import ctypes
        from ._lib import check

        h = self._require_handle()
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
        if xring_mode not in (0, 1, 2):
            raise ValueError(f"drpa_grad_dz_uks supports xring_mode 0, 1, or 2, got {xring_mode!r}")
        if (eoa.ndim != 1 or eva.ndim != 1 or coa.shape != (self.nao, eoa.size) or cva.shape != (self.nao, eva.size)
                or eob.ndim != 1 or evb.ndim != 1 or cob.shape != (self.nao, eob.size) or cvb.shape != (self.nao, evb.size)
                or om.ndim != 1 or wt.shape != om.shape or not om.size):
            raise ValueError("incompatible UKS THC drpa_grad_dz dimensions")
        p0_oo_a = np.zeros((eoa.size, eoa.size), dtype=float)
        p0_vv_a = np.zeros((eva.size, eva.size), dtype=float)
        p0_oo_b = np.zeros((eob.size, eob.size), dtype=float)
        p0_vv_b = np.zeros((evb.size, evb.size), dtype=float)
        ec_drpa = ctypes.c_double()
        ec_xring = ctypes.c_double()
        if (eoa.size > 0 and eva.size > 0) or (eob.size > 0 and evb.size > 0):
            check(_thc_lib().ldft_gto_thc_drpa_grad_dz_uks(
                h,
                _opt_ptr(coa), ctypes.c_int(eoa.size), _opt_ptr(cva), ctypes.c_int(eva.size), _opt_ptr(eoa), _opt_ptr(eva),
                _opt_ptr(cob), ctypes.c_int(eob.size), _opt_ptr(cvb), ctypes.c_int(evb.size), _opt_ptr(eob), _opt_ptr(evb),
                _ptr(om), _ptr(wt), ctypes.c_int(om.size), ctypes.c_int(int(xring_mode)),
                _opt_ptr(p0_oo_a), _opt_ptr(p0_vv_a), _opt_ptr(p0_oo_b), _opt_ptr(p0_vv_b),
                ctypes.byref(ec_drpa), ctypes.byref(ec_xring),
            ))
        return p0_oo_a, p0_vv_a, p0_oo_b, p0_vv_b, float(ec_drpa.value), float(ec_xring.value)

    @staticmethod
    def _pack_c1_cm(c1, nao: int, ncol: int, label: str):
        if c1 is None:
            return None
        arr = np.asarray(c1, dtype=float)
        if arr.shape != (3, nao, ncol):
            raise ValueError(f"{label} must have shape (3, {nao}, {ncol}), got {arr.shape}")
        return np.ascontiguousarray(arr.transpose(0, 2, 1))

    @staticmethod
    def _pack_f1(f1, n: int, label: str):
        if f1 is None:
            return None
        arr = np.ascontiguousarray(f1, dtype=float)
        if arr.shape != (3, n, n):
            raise ValueError(f"{label} must have shape (3, {n}, {n}), got {arr.shape}")
        return arr

    def nmr_response(self, co, cv, eps_o, eps_v, omegas, weights, c1_o=None, c1_v=None, f1_oo=None, f1_vv=None,
                     *, spin_factor=2.0, need_mag=True):
        """Theorem-3 O(N^3) AO-LS-THC exact Casida/ACFD LR-dRPA GIAO magnetic response kernel.

        Parameters
        ----------
        c1_o, c1_v : optional ndarray of shape (3, nao, nocc) / (3, nao, nvirt)
            First-order magnetic orbital response matrices C^(1),d.
        f1_oo, f1_vv : optional ndarray of shape (3, nocc, nocc) / (3, nvirt, nvirt)
            First-order antisymmetric MO Fock blocks F^(1),d.

        Returns
        -------
        p0_oo, p0_vv : symmetric (nocc, nocc) / (nvirt, nvirt)
        p1_oo, p1_vv : antisymmetric (3, nocc, nocc) / (3, nvirt, nvirt), or (None, None) if not need_mag.
        """
        import ctypes
        from ._lib import check

        h = self._require_handle()
        if need_mag and not self.build_mag:
            raise ValueError("nmr_response(need_mag=True) requires ThcFit(..., build_mag=True)")
        cof = np.asfortranarray(co, float)
        cvf = np.asfortranarray(cv, float)
        eo = np.ascontiguousarray(eps_o, float)
        ev = np.ascontiguousarray(eps_v, float)
        om = np.ascontiguousarray(omegas, float)
        wt = np.ascontiguousarray(weights, float)
        if (eo.ndim != 1 or ev.ndim != 1 or cof.shape != (self.nao, eo.size) or cvf.shape != (self.nao, ev.size)
                or om.ndim != 1 or wt.shape != om.shape or not om.size):
            raise ValueError("incompatible THC nmr_response dimensions")
        c1o_cm = self._pack_c1_cm(c1_o, self.nao, eo.size, "c1_o") if need_mag else None
        c1v_cm = self._pack_c1_cm(c1_v, self.nao, ev.size, "c1_v") if need_mag else None
        foo = self._pack_f1(f1_oo, eo.size, "f1_oo") if need_mag else None
        fvv = self._pack_f1(f1_vv, ev.size, "f1_vv") if need_mag else None
        p0_oo = np.zeros((eo.size, eo.size), dtype=float)
        p0_vv = np.zeros((ev.size, ev.size), dtype=float)
        p1_oo = np.zeros((3, eo.size, eo.size), dtype=float) if need_mag else None
        p1_vv = np.zeros((3, ev.size, ev.size), dtype=float) if need_mag else None
        if eo.size > 0 and ev.size > 0:
            check(_thc_lib().ldft_gto_thc_nmr_response(
                h, _ptr(cof), ctypes.c_int(eo.size), _ptr(cvf), ctypes.c_int(ev.size),
                _ptr(eo), _ptr(ev), _opt_ptr(c1o_cm), _opt_ptr(c1v_cm), _opt_ptr(foo), _opt_ptr(fvv),
                _ptr(om), _ptr(wt), ctypes.c_int(om.size),
                ctypes.c_double(float(spin_factor)), ctypes.c_int(1 if need_mag else 0),
                _ptr(p0_oo), _ptr(p0_vv), _opt_ptr(p1_oo), _opt_ptr(p1_vv),
            ))
        return p0_oo, p0_vv, p1_oo, p1_vv

    def nmr_response_uks(self, co_a, cv_a, eps_oa, eps_va, co_b, cv_b, eps_ob, eps_vb, omegas, weights,
                         c1_oa=None, c1_va=None, f1_ooa=None, f1_vva=None,
                         c1_ob=None, c1_vb=None, f1_oob=None, f1_vvb=None, *, need_mag=True):
        """Unrestricted Theorem-3 O(N^3) AO-LS-THC LR-dRPA GIAO magnetic response kernel."""
        import ctypes
        from ._lib import check

        h = self._require_handle()
        if need_mag and not self.build_mag:
            raise ValueError("nmr_response_uks(need_mag=True) requires ThcFit(..., build_mag=True)")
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
        if (eoa.ndim != 1 or eva.ndim != 1 or coa.shape != (self.nao, eoa.size) or cva.shape != (self.nao, eva.size)
                or eob.ndim != 1 or evb.ndim != 1 or cob.shape != (self.nao, eob.size) or cvb.shape != (self.nao, evb.size)
                or om.ndim != 1 or wt.shape != om.shape or not om.size):
            raise ValueError("incompatible UKS THC nmr_response dimensions")
        c1oa = self._pack_c1_cm(c1_oa, self.nao, eoa.size, "c1_oa") if need_mag else None
        c1va = self._pack_c1_cm(c1_va, self.nao, eva.size, "c1_va") if need_mag else None
        fooa = self._pack_f1(f1_ooa, eoa.size, "f1_ooa") if need_mag else None
        fvva = self._pack_f1(f1_vva, eva.size, "f1_vva") if need_mag else None
        c1ob = self._pack_c1_cm(c1_ob, self.nao, eob.size, "c1_ob") if need_mag else None
        c1vb = self._pack_c1_cm(c1_vb, self.nao, evb.size, "c1_vb") if need_mag else None
        foob = self._pack_f1(f1_oob, eob.size, "f1_oob") if need_mag else None
        fvvb = self._pack_f1(f1_vvb, evb.size, "f1_vvb") if need_mag else None
        p0_oo_a = np.zeros((eoa.size, eoa.size), dtype=float)
        p0_vv_a = np.zeros((eva.size, eva.size), dtype=float)
        p0_oo_b = np.zeros((eob.size, eob.size), dtype=float)
        p0_vv_b = np.zeros((evb.size, evb.size), dtype=float)
        p1_oo_a = np.zeros((3, eoa.size, eoa.size), dtype=float) if need_mag else None
        p1_vv_a = np.zeros((3, eva.size, eva.size), dtype=float) if need_mag else None
        p1_oo_b = np.zeros((3, eob.size, eob.size), dtype=float) if need_mag else None
        p1_vv_b = np.zeros((3, evb.size, evb.size), dtype=float) if need_mag else None
        if (eoa.size > 0 and eva.size > 0) or (eob.size > 0 and evb.size > 0):
            check(_thc_lib().ldft_gto_thc_nmr_response_uks(
                h,
                _opt_ptr(coa), ctypes.c_int(eoa.size), _opt_ptr(cva), ctypes.c_int(eva.size),
                _opt_ptr(eoa), _opt_ptr(eva), _opt_ptr(c1oa), _opt_ptr(c1va), _opt_ptr(fooa), _opt_ptr(fvva),
                _opt_ptr(cob), ctypes.c_int(eob.size), _opt_ptr(cvb), ctypes.c_int(evb.size),
                _opt_ptr(eob), _opt_ptr(evb), _opt_ptr(c1ob), _opt_ptr(c1vb), _opt_ptr(foob), _opt_ptr(fvvb),
                _ptr(om), _ptr(wt), ctypes.c_int(om.size), ctypes.c_int(1 if need_mag else 0),
                _opt_ptr(p0_oo_a), _opt_ptr(p0_vv_a), _opt_ptr(p0_oo_b), _opt_ptr(p0_vv_b),
                _opt_ptr(p1_oo_a), _opt_ptr(p1_vv_a), _opt_ptr(p1_oo_b), _opt_ptr(p1_vv_b),
            ))
        return p0_oo_a, p0_vv_a, p0_oo_b, p0_vv_b, p1_oo_a, p1_vv_a, p1_oo_b, p1_vv_b
