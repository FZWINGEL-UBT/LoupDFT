"""Multi-GPU coordination helpers for the native Gaussian engine (PLAN.md section 15.1, stage D)."""

from __future__ import annotations

import ctypes
import os
from collections import Counter


def parse_gpus(gpus) -> list[int]:
    """Parse GPU specification (None, int, list/tuple of ints, or '0,1,...') -> list of GPU ordinals."""
    if gpus is None:
        env = os.environ.get("LOUPDFT_GTO_GPUS", "").strip()
        if not env:
            return []
        gpus = env
    if isinstance(gpus, int):
        if gpus <= 1:
            return []
        return list(range(gpus))
    if isinstance(gpus, (list, tuple)):
        return [int(x) for x in gpus]
    s = str(gpus).strip()
    if not s:
        return []
    return [int(tok.strip()) for tok in s.split(",") if tok.strip()]


def create_mgpu_handle(mol, auxmol, gpu_list: list[int], si, sd, e, c, c2s, ai, ad, ae, ac, a2s,
                       arena_gib=None, grid_gib=1.0):
    """Allocate a multi-GPU ldft_gto handle with 1/G per-GPU arena sizing (safe for repeated ordinals)."""
    from ._lib import check, lib
    from .gto import _ptr

    nao, naux = c2s.shape[1], a2s.shape[1]
    ngpu = len(gpu_list)
    npair = nao * (nao + 1) // 2
    nocc = max(1, mol.nelectron // 2)
    nloc_est = (naux + ngpu - 1) // ngpu + 64
    b_bytes = 8.0 * nloc_est * npair
    work_bytes = 2.0 * 8.0 * nao * nloc_est * nocc
    base = 3.0 * min(2.0 ** 30, 8.0 * nloc_est * nao ** 2) + 8.0 * naux ** 2 * 2 + 2.5e8

    free = ctypes.c_double()
    total = ctypes.c_double()
    check(lib().ldft_gpu_mem_info(ctypes.byref(free), ctypes.byref(total)))
    max_dup = max(Counter(gpu_list).values())
    room_per_rank = (free.value * 2 ** 30 - max(2 ** 30, 0.1 * total.value * 2 ** 30)) / max_dup
    if arena_gib is None:
        need = b_bytes + base + work_bytes + (grid_gib / ngpu) * 2 ** 30
        arena_gib = min(need, max(0.35 * 2 ** 30, 0.85 * room_per_rank)) / 2 ** 30

    gpus_str = ",".join(str(x) for x in gpu_list).encode()
    h = ctypes.c_void_p()
    check(lib().ldft_gto_create_mgpu(
        len(si), _ptr(si, "i"), _ptr(sd), _ptr(e), _ptr(c), _ptr(c2s), nao,
        len(ai), _ptr(ai, "i"), _ptr(ad), _ptr(ae), _ptr(ac), _ptr(a2s), naux,
        ctypes.c_double(arena_gib), ctypes.c_char_p(gpus_str), ctypes.byref(h)))
    if os.environ.get("LOUPDFT_GTO_PROFILE"):
        print(f"[gto] placement: multi-GPU ({gpus_str.decode()}), {nloc_est} aux cols/GPU, "
              f"arena {arena_gib:.2f} GiB/rank", flush=True)
    return h
