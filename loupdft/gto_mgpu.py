"""Multi-GPU coordination for the native Gaussian engine (PLAN.md section 15.1, stage D)."""

from __future__ import annotations

import ctypes
import math
import os
from collections import Counter
from numbers import Integral

_GIB = 1 << 30


def parse_gpus(gpus) -> list[int]:
    """None consults LOUPDFT_GTO_GPUS. Integers are counts; lists and strings are ordinals."""
    if gpus is None:
        gpus = os.environ.get("LOUPDFT_GTO_GPUS", "").strip()
    if isinstance(gpus, Integral) and not isinstance(gpus, bool):
        if not 0 <= gpus <= 1024:
            raise ValueError("gpus: invalid rank count")
        return list(range(gpus))
    if isinstance(gpus, str):
        if not gpus.strip():
            return []
        gpus = gpus.split(",")
    if not isinstance(gpus, (list, tuple)):
        raise ValueError("gpus must be a count or a list of GPU ordinals")
    ids = []
    for item in gpus:
        if not isinstance(item, (str, Integral)) or isinstance(item, bool) or not str(item).strip().isdecimal():
            raise ValueError(f"gpus: invalid GPU ordinal {item!r}")
        gpu = int(item)
        if gpu > 2**31 - 1:
            raise ValueError(f"gpus: invalid GPU ordinal {gpu}")
        ids.append(gpu)
    return ids


def _arena_limit(gpu_list, memory, peer_bytes):
    """Common bytes per rank, with one driver reserve per card and staging per rank."""
    limits = []
    for gpu, copies in Counter(gpu_list).items():
        free, total = memory[gpu]
        limits.append((free - max(_GIB, total // 10)) // copies - peer_bytes)
    return min(limits)


def _partition(naux, ngpu, shells, naux_eff=None):
    # Match the round-robin fitted P columns and whole-shell raw Q ranges of GtoMgpu.
    neff = naux if naux_eff is None else int(naux_eff)
    whole, tail = divmod(neff, ngpu)
    fitted = [whole + (r < tail) for r in range(ngpu)]
    nc = [(l + 1) * (l + 2) // 2 for l in shells]
    total = sum(nc)
    raw, end, at = [], 0, 0
    for r in range(ngpu):
        n = 0
        while end < total * (r + 1) // ngpu:
            end += nc[at]
            n += nc[at] if total == naux else 2 * shells[at] + 1
            at += 1
        raw.append(n)
    return fitted, raw, max(nc)


def _metric_scratch(nshell, nca, naux):
    # Triple list, Cartesian integrals and directly contracted spherical metric.
    return 12 * nshell**2 + 8 * (nca**2 + naux**2)


def mgpu_arena_gib(mol, auxmol, gpu_list, si, ai, arena_gib, grid_gib, *, naux_eff=None, omega=0.0):
    from ._lib import check, lib

    nco, nao = mol.nao_cart(), mol.nao
    nca, naux = auxmol.nao_cart(), auxmol.nao
    ngpu = len(gpu_list)
    if naux < 1:
        raise ValueError("empty auxiliary basis")
    neff = naux if naux_eff is None else int(naux_eff)
    if neff < 1 or neff > naux:
        raise ValueError(f"invalid naux_eff={neff} for naux={naux}")
    fitted, raw, shell = _partition(naux, ngpu, ai[:, 0].tolist(), naux_eff=neff)
    npair, nn = nao * (nao + 1) // 2, nao**2
    nocc = max(1, mol.nelectron // 2)
    sbc = nao * nocc
    unpack = float(os.environ.get("LOUPDFT_GTO_UNPACK_MB", "1024")) * 2**20
    if not math.isfinite(unpack) or unpack <= 0 or not math.isfinite(grid_gib) or grid_gib < 0:
        raise ValueError("invalid multi-GPU unpack or grid memory budget")
    # Reserve each rank's B, W, right-factor cache and basis, then the largest live scratch phase.
    # Grid chunks and integral blocks are not divisible by G; a rank must fit a whole shell.
    pairs = len(si) * (len(si) + 1) // 2
    per_c = 8 * (3 * nco * (nco + 1) // 2 + 4 * nn + 3 * sbc) + 12 * pairs
    metric = _metric_scratch(len(ai), nca, naux)
    basis = 8 * (nco * nao + 2 * nn) + (64 << 20)
    # Rank zero holds its final interleaved shard while factoring the full metric.
    need = basis + metric + 8 * naux * fitted[0]
    max_persistent = 0
    for p, q in zip(fitted, raw):
        pb = min(p, 65535, max(1, int(unpack // (8 * nn))))
        persistent = 8 * p * (npair + naux + sbc)
        max_persistent = max(max_persistent, persistent)
        # BC' and B Co coexist with unpack scratch; integral contractions retain only BC'.
        transform = 8 * sbc * (q + p) + max(64 << 20, 8 * pb * (nn + sbc))
        integral = 8 * sbc * q + math.ceil(shell * per_c / 0.45)
        need = max(need, basis + persistent + int(grid_gib * _GIB) + 8 * (10 * nn + 4 * sbc)
                   + max(transform, integral, 8 * pb * (nn + 2 * sbc)))
    memory = {}
    for gpu in dict.fromkeys(gpu_list):
        free, total = ctypes.c_double(), ctypes.c_double()
        check(lib().ldft_gpu_mem_info_on(gpu, ctypes.byref(free), ctypes.byref(total)))
        memory[gpu] = (int(free.value * _GIB), int(total.value * _GIB))
    largest = max(3 * nn, min(max(raw) * sbc, max(sbc, (64 << 20) // 8)))
    limit = _arena_limit(gpu_list, memory, 16 * ((largest + ngpu - 1) // ngpu))
    if arena_gib is None:
        # Leave rank-0 headroom for in-core FP64 post-SCF RPA / xring / correlated NMR workspaces
        # (gto_rpa.cu requires >= 256 MiB free above B_ov + Pi0), capped so dual fits (fit_j + fit_lr) fit safely.
        nvirt = max(1, nao - nocc)
        rpa_ws = 8 * (4 * neff * nocc * nvirt + 4 * neff * neff) + (384 << 20)
        rpa_need = basis + max_persistent + rpa_ws
        if limit > 0:
            rpa_need = min(rpa_need, max(need, limit // 3))
        arena_gib = max(need, rpa_need) / _GIB
    if not math.isfinite(arena_gib) or arena_gib <= 0 or arena_gib * _GIB > limit:
        raise MemoryError(f"multi-GPU GTO: requested {arena_gib:.3f} GiB/rank, at most "
                          f"{max(0, limit) / _GIB:.3f} GiB/rank usable on {gpu_list} after reserves")
    if os.environ.get("LOUPDFT_GTO_PROFILE"):
        extra = f", omega={omega:.3g}" if omega else ""
        if neff != naux:
            extra += f", naux_eff={neff}/{naux}"
        print(f"[gto] placement: {gpu_list}, fitted {fitted}, raw {raw}{extra}, arena {arena_gib:.2f} GiB/rank",
              flush=True)
    return arena_gib
