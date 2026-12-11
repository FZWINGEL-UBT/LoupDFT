"""Gaussian basis sets for the native molecular engine (PLAN.md section 14).

PySCF parses basis sets and ECPs on the host; the engine takes the shells as flat arrays."""

import os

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


def _host_available_bytes():
    """MemAvailable of /proc/meminfo (bytes), None where unknown."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) * 1024.0
    except OSError:
        pass
    return None


class DensityFit:
    """Density-fitted J and K on the GPU over a PySCF orbital basis `mol` and auxiliary basis `auxmol`
    (spherical functions; PySCF's AO order). B = W (Q|mn) with W the pseudo-inverse square root of the metric
    over eigenvalues above `lindep` (PySCF's linear-dependence threshold)."""

    def __init__(self, mol, auxmol, arena_gib=None, lindep=1e-9, grid_gib=1.0,
                 fit_method=None, ldf_rdom=None, ldf_pcut=None, omega=0.0, compress=0.0):
        import ctypes

        from ._lib import check, lib
        self.mol, self.auxmol, self.omega = mol, auxmol, float(omega)
        if fit_method is None:
            fit_method = os.environ.get("LOUPDFT_GTO_FIT", "dense")
        fit_method = str(fit_method).lower().strip()
        if fit_method not in ("dense", "local"):
            raise ValueError(f"fit_method must be 'dense' or 'local', got {fit_method!r}")
        if fit_method == "local" and (self.omega != 0.0 or compress > 0.0):
            raise ValueError("local DF does not support range-separated omega or spectral compression")
        self.fit_method = fit_method
        si, sd, e, c = shells_from_mol(mol)
        ai, ad, ae, ac = shells_from_mol(auxmol)
        c2s = np.ascontiguousarray(mol.cart2sph_coeff())
        a2s = np.ascontiguousarray(auxmol.cart2sph_coeff())
        self.nao, self.naux = c2s.shape[1], a2s.shape[1]
        # packed B, one unpacked block (<= 1 GiB) and two GIAO blocks like it, the B Y cache (nao naux nocc)
        # and the GIAO BC' (1 nao naux nocc)
        npair, nocc = self.nao * (self.nao + 1) // 2, max(1, mol.nelectron // 2)
        b_bytes = 8.0 * self.naux * npair
        work_bytes = 2.0 * 8.0 * self.nao * self.naux * nocc  # B Y cache + GIAO BC'
        base = 3 * min(2.0 ** 30, 8.0 * self.naux * self.nao ** 2) + 8.0 * self.naux ** 2 * 3 + 5e8
        col = 8.0 * npair
        # Placement, cheapest first (LOUPDFT_GTO_HOST_B: 1 all of B on the host, 0 all on the device;
        # LOUPDFT_GTO_B_DEVICE_GIB caps the device part; LOUPDFT_GTO_HOST_WORK 0/1 the work arrays;
        # LOUPDFT_GTO_DIRECT 0/1 recomputing B; default automatic):
        #   1. B and the work arrays on the GPU;
        #   2. the work arrays in pinned host memory (streamed per block; ~nocc / (nao / 2) of B's traffic);
        #   3. B split: device columns as far as they fit, the rest in pinned host memory;
        #   4. direct: B not stored, the three-centre integrals recomputed in every product (when B does not
        #      fit in host memory either).
        mode = os.environ.get("LOUPDFT_GTO_HOST_B", "auto")
        hw_env = os.environ.get("LOUPDFT_GTO_HOST_WORK", "auto")
        dir_env = os.environ.get("LOUPDFT_GTO_DIRECT", "auto")
        free = ctypes.c_double()
        total = ctypes.c_double()
        check(lib().ldft_gpu_mem_info(ctypes.byref(free), ctypes.byref(total)))
        room = free.value * 2 ** 30 - max(2 ** 30, 0.1 * total.value * 2 ** 30) - grid_gib * 2 ** 30
        self._keep = (si, sd, e, c, ai, ad, ae, ac, c2s, a2s)
        if self.fit_method == "local":
            rdom_ang = float(os.environ.get("LOUPDFT_GTO_LDF_RDOM", "1.8")) if ldf_rdom is None else float(ldf_rdom)
            pcut = float(os.environ.get("LOUPDFT_GTO_LDF_PCUT", "1e-10")) if ldf_pcut is None else float(ldf_pcut)
            rdom_bohr = rdom_ang / 0.529177210903
            self.ldf_rdom, self.ldf_pcut = rdom_ang, pcut
            self.direct = False
            self.b_device_cols = 0
            # Estimate sparse C size (allocated outside the arena via gpuMalloc) to leave room for it + work arrays.
            coords = mol.atom_coords(unit="Angstrom")
            dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
            ao_cnt = np.diff(mol.aoslice_by_atom()[:, 2:4], axis=1).ravel()
            aux_cnt = np.diff(auxmol.aoslice_by_atom()[:, 2:4], axis=1).ravel()
            nbr = dist <= rdom_ang
            c_est = 0.0
            for a in range(mol.natm):
                for b in range(a, mol.natm):
                    dom = nbr[a] | nbr[b]
                    dom[a] = dom[b] = True
                    c_est += 8.0 * ao_cnt[a] * ao_cnt[b] * float(aux_cnt[dom].sum())
            hy_bytes = 8.0 * self.nao * self.naux * nocc
            # Arena holds M, M_f32, W, scratch for build/J/K (G + tilde_H chunked) + GIAO + grid.
            k_work = min(3.5 * 2 ** 30, 2.5 * hy_bytes)
            giao_work = min(2.0 * 2 ** 30, 3.0 * 8.0 * self.nao ** 2 * min(self.naux, 256))
            arena_need = 3.0 * 8.0 * self.naux ** 2 + max(k_work, giao_work) + 4e8 + grid_gib * 2 ** 30
            self.work_host = hw_env == "1"
            if hw_env == "auto" and c_est + hy_bytes + arena_need > room:
                self.work_host = True
            if arena_gib is None:
                max_arena = max(1.0 * 2 ** 30, room - c_est - (0.0 if self.work_host else hy_bytes))
                arena_gib = min(arena_need, max_arena) / 2 ** 30
            h = ctypes.c_void_p()
            check(lib().ldft_gto_create_local(
                len(si), _ptr(si, "i"), _ptr(sd), _ptr(e), _ptr(c), _ptr(c2s), self.nao,
                len(ai), _ptr(ai, "i"), _ptr(ad), _ptr(ae), _ptr(ac), _ptr(a2s), self.naux,
                ctypes.c_double(arena_gib), ctypes.c_double(rdom_bohr), ctypes.c_double(pcut),
                ctypes.c_double(lindep), ctypes.byref(h)))
            self._h = h
            if self.work_host:
                check(lib().ldft_gto_set_work_host(self._h, 1))
            if os.environ.get("LOUPDFT_GTO_PROFILE"):
                print(f"[gto] placement: local DF (rdom={rdom_ang:.2f} A, pcut={pcut:.1e}), work arrays "
                      f"{'host' if self.work_host else 'device'}, arena {arena_gib:.2f} GiB", flush=True)
        else:
            cap = os.environ.get("LOUPDFT_GTO_B_DEVICE_GIB")
            host_avail = _host_available_bytes()
            self.work_host = hw_env == "1"
            self.direct = dir_env == "1"
            if hw_env == "auto" and not self.direct and b_bytes + base + work_bytes > room:
                self.work_host = True
            work = base + (2.0 ** 30 if self.work_host else work_bytes)
            broom = room - work
            if cap:
                broom = min(broom, float(cap) * 2 ** 30)
            if self.direct:
                self.b_device_cols = 0
            elif mode == "auto":
                eff_bytes = b_bytes * (0.62 if compress > 0.0 else 1.0)
                self.b_device_cols = self.naux if eff_bytes <= broom else max(0, int(broom // col))
            else:
                self.b_device_cols = 0 if mode not in ("0", "") else self.naux
            if not self.direct and self.b_device_cols < self.naux and compress == 0.0:
                # two staging blocks for the host part (np x one unpack block each)
                pblk = max(1.0, min(self.naux, 2.0 ** 30 / (8.0 * self.nao ** 2)))
                stage = 2 * col * pblk
                self.b_device_cols = max(0, self.b_device_cols - int(stage // col) - 1)
                work += stage
                host_need = col * (self.naux - self.b_device_cols) + (work_bytes if self.work_host else 0.0)
                if dir_env == "auto" and host_avail is not None and host_need > 0.8 * host_avail:
                    self.direct = True
            if self.direct:
                # the half-transformed arrays take what the GPU has (chunks of occupied columns); BC' on the host
                # when it does not fit beside them
                self.b_device_cols = 0
                if hw_env == "auto":
                    self.work_host = work_bytes / 2 > 0.3 * room
                work = max(base + 2.0 ** 30, 0.9 * room)
            if arena_gib is None:
                arena_gib = (work + col * (0 if self.direct else self.b_device_cols)) / 2 ** 30 + grid_gib
                max_safe = max(0.5, free.value - 0.5)
                if arena_gib > max_safe:
                    arena_gib = max_safe
            h = ctypes.c_void_p()
            if self.omega != 0.0:
                check(lib().ldft_gto_create_rs(len(si), _ptr(si, "i"), _ptr(sd), _ptr(e), _ptr(c), _ptr(c2s), self.nao,
                                               len(ai), _ptr(ai, "i"), _ptr(ad), _ptr(ae), _ptr(ac), _ptr(a2s), self.naux,
                                               ctypes.c_double(self.omega), ctypes.c_double(arena_gib), ctypes.byref(h)))
            else:
                check(lib().ldft_gto_create(len(si), _ptr(si, "i"), _ptr(sd), _ptr(e), _ptr(c), _ptr(c2s), self.nao,
                                            len(ai), _ptr(ai, "i"), _ptr(ad), _ptr(ae), _ptr(ac), _ptr(a2s), self.naux,
                                            ctypes.c_double(arena_gib), ctypes.byref(h)))
            self._h = h
            if self.direct:
                check(lib().ldft_gto_set_direct(self._h, 1))
            if self.work_host:
                check(lib().ldft_gto_set_work_host(self._h, 1))
            if os.environ.get("LOUPDFT_GTO_PROFILE"):
                print(f"[gto] placement: {'direct (B recomputed)' if self.direct else 'B stored'}, work arrays "
                      f"{'host' if self.work_host else 'device'}, arena {arena_gib:.2f} GiB", flush=True)
            if not self.direct and self.b_device_cols < self.naux and compress == 0.0:
                check(lib().ldft_gto_set_b_device_cols(self._h, self.b_device_cols))
        m = np.zeros((self.naux, self.naux))
        check(lib().ldft_gto_metric(self._h, _ptr(m)))
        self.metric = m
        wfit = None
        naux_eff = self.naux
        if compress > 0.0 and not self.direct:
            # Smooth-kernel spectral auxiliary compression (e.g. erf(omega r)/r):
            # keep only eigenmodes of M with eigenvalue > max(compress, lindep), yielding rectangular W_r (r x naux).
            w, v = np.linalg.eigh(m)
            thr = max(float(compress), float(lindep))
            keep = w > thr
            if not np.any(keep):
                keep[-1] = True
            naux_eff = int(np.sum(keep))
            if naux_eff < self.naux:
                if not self.direct and self.b_device_cols < naux_eff:
                    check(lib().ldft_gto_set_b_device_cols(self._h, self.b_device_cols))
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
    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            try:
                from ._lib import lib
            except ImportError:  # interpreter shutting down: the process releases the device
                return
            lib().ldft_gto_free(h)
            self._h = None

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

    def get_k_factors(self, x, y=None):
        """K of the density X Y^T (Y = X when None)."""
        from ._lib import check, lib
        xf = np.asfortranarray(x, float)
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

    def get_k_snk_factors(self, x, y=None):
        """COSX K of D = X Y^T (Y = X when None, symmetrised)."""
        from ._lib import check, lib
        xf = np.asfortranarray(x, float)
        yf = xf if y is None else np.asfortranarray(y, float)
        k = np.zeros((self.nao, self.nao), order="F")
        check(lib().ldft_gto_snk_exchange(self._h, _ptr(xf), _ptr(yf), xf.shape[1], _ptr(k)))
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

    def ri_drpa(self, co, cv, eps_o, eps_v, omegas, weights, spin_factor=2.0, xring_mode=0, ozaki_slices=0):
        """GPU Sylvester RI-dRPA / AC-SOSEX / AXK / Laplace & kappa-OS-MP2 using this handle's packed DF tensor B.
        co: (nao, nocc), cv: (nao, nvirt), eps_o: (nocc,), eps_v: (nvirt,), omegas/weights: (nomega,).
        xring_mode: 0=dRPA (+ free ec_os_mp2 in timings['ec_os_mp2']), 1=AC-SOSEX, 2=AXK, 3=freq OS-MP2, 4=Laplace/kappa OS-MP2.
        ozaki_slices: 0=default gemm_f64, 2..9=custom Ozaki-I when enabled; -1 requests single precision
        for modes 0/3/4 when the full tensor fits. Exchange rings and streaming use the double path.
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
        if xring_mode not in (0, 1, 2, 3, 4):
            raise ValueError("invalid xring_mode")
        ec_drpa = ctypes.c_double()
        ec_xring = ctypes.c_double()
        ec_os = ctypes.c_double()
        tim = np.zeros(5, float)
        check(lib().ldft_gto_rpa_ex(self._h, _ptr(cof), cof.shape[1], _ptr(cvf), cvf.shape[1], _ptr(eo), _ptr(ev),
                                    _ptr(om), _ptr(wt), len(om), ctypes.c_double(spin_factor),
                                    ctypes.c_int(xring_mode), ctypes.c_int(ozaki_slices),
                                    ctypes.byref(ec_drpa), ctypes.byref(ec_xring), ctypes.byref(ec_os), _ptr(tim)))
        tdict = {"bia": float(tim[0]), "scale": float(tim[1]), "gemm": float(tim[2]),
                 "chol": float(tim[3]), "xring": float(tim[4]), "ec_os_mp2": float(ec_os.value)}
        return float(ec_drpa.value), float(ec_xring.value), tdict
    def centres(self):
        return np.ascontiguousarray(self.mol.atom_coords()[[int(s.split()[0]) for s in self.mol.ao_labels()]])

    def giao_jk(self, mocc):
        """London-orbital J^(1), K^(1) of D = 2 mocc mocc^T, each (3, nao, nao), as molecular_nmr.jk_giao_df."""
        from ._lib import check, lib
        co = np.asfortranarray(mocc, float)
        d = np.asfortranarray(2.0 * co @ co.T)
        vj = np.zeros((3, self.nao, self.nao))
        vk = np.zeros((3, self.nao, self.nao))
        check(lib().ldft_gto_giao_jk(self._h, _ptr(co), co.shape[1], _ptr(d), _ptr(self.centres()), _ptr(vj),
                                     _ptr(vk)))
        return -np.ascontiguousarray(vj.transpose(0, 2, 1)), -np.ascontiguousarray(vk.transpose(0, 2, 1))

    def vxc_giao(self, dm=None, kind="pbe", x_scale=1.0, c_scale=1.0, factors=None):
        """The GIAO XC term (3, nao, nao), antisymmetric; the density as in vxc."""
        import ctypes

        from ._lib import check, lib
        x, y = self._factors(dm, factors)
        v = np.zeros((3, self.nao, self.nao))
        check(lib().ldft_gto_vxc_giao(self._h, self._KINDS[kind], ctypes.c_double(x_scale), ctypes.c_double(c_scale),
                                      _ptr(x), _ptr(y), x.shape[1], _ptr(v)))
        return np.ascontiguousarray(v.transpose(0, 2, 1))  # each block column-major
