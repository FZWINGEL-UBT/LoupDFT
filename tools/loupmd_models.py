#!/usr/bin/env python3
"""Make sure LoupMD models are present, downloading them through LoupMD when they are not.

    python tools/loupmd_models.py polar1-m off24-medium          # labels: fetch what is missing
    python tools/loupmd_models.py /path/to/MACE-POLAR-1-M.model  # a file: only checks it exists

A label is first loaded as it is (LoupMD looks in $LOUPMD_MODELS, then in <cache>/models with cache =
$LOUPMD_CACHE, else $LOUP_CACHE_DIR, else ~/.cache/loupmd). Only if that fails is it loaded with download=True,
which fetches LoupMD's official release URL for the label and checks it against the SHA-256 in LoupMD's model
table (a mismatching file is deleted). Loading does not build an engine; the PyTorch checkpoint is exported to a
.loup bundle at the first evaluation, which needs pip install 'loupmd[export]' (torch, mace-torch, ...).

Compute nodes without internet: run this once on a login node with the same LOUPMD_CACHE (a shared filesystem),
or there: loupmd models --download polar1-m
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


def cache_root():
    return Path(os.environ.get("LOUPMD_CACHE") or os.environ.get("LOUP_CACHE_DIR")
                or Path.home() / ".cache" / "loupmd")


def is_path(name):
    return os.sep in name or name.endswith((".model", ".loup"))


def ensure(name, download=True):
    """'file', 'present' or 'downloaded' for model `name` (LoupMD label or file path); raises when it cannot."""
    if is_path(name):
        p = Path(name).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"model file {p} does not exist (unset it to use a label, which is downloaded)")
        return "file"
    import loupmd as lm
    try:
        lm.load(name)
        return "present"
    except Exception as first:   # noqa: BLE001 - LoupMD's error for a label not on disk
        if not download:
            raise
        print(f"  {name}: not found locally ({type(first).__name__}: {first}); downloading into "
              f"{cache_root() / 'models'}", flush=True)
    try:
        lm.load(name, download=True)
    except Exception as e:   # noqa: BLE001
        raise RuntimeError(
            f"could not download LoupMD model {name!r} ({type(e).__name__}: {e}). Without internet on this node, "
            f"run `loupmd models --download {name}` on a login node with LOUPMD_CACHE={cache_root()}, or give a "
            "file path instead of the label") from e
    return "downloaded"


def ensure_all(names, download=True):
    """Ensure each distinct model; prints one line per model, warns if the .loup export deps are missing."""
    names = list(dict.fromkeys(n for n in names if n))
    for n in names:
        how = ensure(n, download=download)
        print(f"  model {n}: {how}", flush=True)
    if any(not n.endswith(".loup") for n in names):
        missing = [m for m in ("torch", "mace") if importlib.util.find_spec(m) is None]
        if missing:
            print(f"  !! {', '.join(missing)} not importable: the first evaluation exports each checkpoint to a .loup "
                  "bundle and needs pip install 'loupmd[export]' (unless a bundle is already in "
                  f"{cache_root() / 'bundles'})", flush=True)


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    try:
        ensure_all(sys.argv[1:])
    except Exception as e:   # noqa: BLE001
        print(f"!! {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
