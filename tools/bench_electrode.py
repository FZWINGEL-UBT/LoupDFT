"""Spin-polarised PBE electrode slab (dipole correction + host D3) on one or two GPUs.

Reads the geometry from a user ASE structure file (no geometry is generated), runs one
SCF + forces in this process, and prints one JSON record to stdout:

    LOUPDFT_LIB=$HOME/build/loupdft/gfx90a/libloupdft.so \\
        python tools/bench_electrode.py fe_porphine_au111.extxyz --ngpu 1 > bench1.json
    python tools/bench_electrode.py fe_porphine_au111.extxyz --ngpu 2 > bench2.json

Requires ROCm (`libamdhip64` + sysfs VRAM counters; `--no-vram` skips sampling, e.g. on
CUDA) and a Python env with ase, numpy and dftd3. Pseudopotentials default to the
PseudoDojo NC PBE-standard set in $LOUPDFT_PSEUDO_DIR (or ~/loupdft_pseudo); override
per element with --pp EL=path or whole-set with --pp-dir. Structure charge
(atoms.info['charge']) is passed natively as tot_charge; --countercharge-z adds a
fixed counterelectrode at that fractional z. Defaults: 1000 eV cutoff, 2x2x1 mesh
(kshift (1,1,0) auto, zero on unit axes), MV 0.1 eV smearing, FP64 precision and the
stable metallic mixing options of tests/test_electrode_combinations.py. The default
eigensolver is the streamed FP64 mode (band_tile=64, projector_tile=96, sequential
(k,spin) with host backing, multi-k ranks); use --eigensolver lobpcg for USPP/PAW.
--plan-only prints the streamed planner estimate without building a System.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import ctypes
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

EV = 27.211386245988  # eV per Hartree


def fail(msg):
    print(f"bench_electrode: error: {msg}", file=sys.stderr)
    raise SystemExit(2)


# ---------------------------------------------------------------- VRAM (HIP ordinal -> PCI)


def hip_devices(ngpu):
    """HIP ordinal -> PCI BDF + name, via libamdhip64 (the mapping the driver itself uses).

    Signatures per hip_runtime_api.h: hipDeviceGetName(char*, int, int) and
    hipDeviceGetPCIBusId(char*, int, int) — the second argument is the buffer length.
    """
    lib = None
    for name in ("libamdhip64.so", "/opt/rocm/lib/libamdhip64.so"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if lib is None:
        fail("libamdhip64.so not found; run on a ROCm node or pass --no-vram")
    lib.hipDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.hipDeviceGetName.restype = ctypes.c_int
    lib.hipDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.hipDeviceGetPCIBusId.restype = ctypes.c_int
    out = []
    for ordinal in range(ngpu):
        name_buf = ctypes.create_string_buffer(256)
        pci_buf = ctypes.create_string_buffer(32)
        if lib.hipDeviceGetName(name_buf, 256, ordinal) != 0:
            fail(f"hipDeviceGetName failed for ordinal {ordinal}")
        if lib.hipDeviceGetPCIBusId(pci_buf, 32, ordinal) != 0:
            fail(f"hipDeviceGetPCIBusId failed for ordinal {ordinal}")
        raw = pci_buf.value.decode().strip().lower()
        # HIP may print a 4-digit ([domain:]bus:dev.func) or 8-digit domain; keep the
        # trailing 4-digit-domain BDF that sysfs uses.
        m = re.search(r"([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9])$", raw)
        if not m:
            fail(f"unexpected PCI bus id {raw!r} for ordinal {ordinal}")
        out.append(dict(ordinal=ordinal, name=name_buf.value.decode(),
                        bdf=m.group(1),
                        vram_file=f"/sys/bus/pci/devices/{m.group(1)}/mem_info_vram_used"))
    return out


class VramSampler:
    """Synchronous baseline + running peak (no sample history) from sysfs counters.

    Any read failure is recorded and reported by result() — stale peaks are never
    returned silently.
    """

    def __init__(self, devices):
        self.files = []
        for d in devices:
            p = Path(d["vram_file"])
            if not p.is_file():
                fail(f"no VRAM counter at {p} (device {d['name']} {d['bdf']}); "
                     "pass --no-vram to run without sampling")
            self.files.append(p)
        try:
            self.baseline = [int(f.read_text()) for f in self.files]
        except OSError as exc:
            fail(f"cannot read VRAM baseline from sysfs: {exc}")
        self.peak = list(self.baseline)
        self.error = None
        self._finished = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.wait(0.25):
            for i, f in enumerate(self.files):
                try:
                    self.peak[i] = max(self.peak[i], int(f.read_text()))
                except OSError as exc:
                    self.error = f"sysfs VRAM read failed: {exc}"
                    self._stop.set()
                    return

    def __enter__(self):
        self._thread.start()
        return self

    def finish(self):
        """Final synchronous sample, then stop/join. Idempotent; errors are recorded."""
        if self._finished:
            return
        self._finished = True
        for i, f in enumerate(self.files):
            try:
                self.peak[i] = max(self.peak[i], int(f.read_text()))
            except OSError as exc:
                if self.error is None:
                    self.error = f"sysfs VRAM read failed: {exc}"
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)

    def __exit__(self, exc_type, exc, tb):
        self.finish()  # also on exceptions: stop and join, never mask the original error
        return False

    def result(self, devices):
        if self.error is not None:
            fail(f"VRAM sampling failed ({self.error}); refusing to report stale peaks "
                 "(rerun, or pass --no-vram)")
        return [dict(ordinal=d["ordinal"], name=d["name"], bdf=d["bdf"],
                     vram_baseline_bytes=self.baseline[i],
                     vram_peak_bytes=self.peak[i],
                     vram_peak_delta_bytes=self.peak[i] - self.baseline[i])
                for i, d in enumerate(devices)]


# ---------------------------------------------------------------- inputs


def resolve_pp(symbols, args):
    base = Path(args.pp_dir).expanduser() if args.pp_dir else (
        Path(os.environ["LOUPDFT_PSEUDO_DIR"]).expanduser()
        if os.environ.get("LOUPDFT_PSEUDO_DIR") else Path.home() / "loupdft_pseudo")
    pp, missing = {}, []
    # file naming follows the tests/util.py dojo(el) spec: <El>.dojo-sr04-pbe-standard.upf
    for el in sorted(set(symbols)):
        if el in args.pp:
            p = Path(args.pp[el]).expanduser()
        else:
            p = base / f"{el}.dojo-sr04-pbe-standard.upf"
        if p.is_file():
            pp[el] = str(p)
        else:
            missing.append(f"  {el}: {p}")
    if missing:
        fail("missing pseudopotentials:\n" + "\n".join(missing) +
             "\npopulate the pseudo dir (tools/collect_pseudos.sh) or pass --pp EL=path")
    return pp


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("structure", help="ASE structure file (cell required; z must be (0,0,Lz))")
    p.add_argument("--ngpu", type=int, required=True, choices=(1, 2))
    p.add_argument("--ecut-ev", type=float, default=1000.0)
    p.add_argument("--ecut-rho-ha", type=float, default=0.0, help="Hartree; 0 = engine default")
    p.add_argument("--kpts", default="2,2,1")
    p.add_argument("--kshift", default="",
                   help="mesh shift; empty = auto (1 on axes with k>1, 0 on unit axes)")
    p.add_argument("--eigensolver", choices=("streamed", "lobpcg"), default="streamed",
                   help="streamed: native FP64 CheFSI tiled mode, NC only (default); lobpcg: for USPP/PAW")
    p.add_argument("--band-tile", type=int, default=64, help="streamed mode band tile")
    p.add_argument("--projector-tile", type=int, default=96, help="streamed mode projector tile")
    p.add_argument("--plan-only", action="store_true",
                   help="print the streamed planner estimate only (no System build, no HIP init, no D3)")
    p.add_argument("--symmetry", action="store_true",
                   help="symmetry-reduce the mesh (often halves nk/host backing); default unreduced")
    p.add_argument("--smearing-ev", type=float, default=0.1)
    p.add_argument("--initial-fe-moment-ub", type=float, default=3.0,
                   help="initial Fe moment in muB (converted to start_mag via zval:<Fe species>)")
    p.add_argument("--empty-bands", type=int, default=None,
                   help="native empty_bands margin per spin (unset = engine default)")
    p.add_argument("--nbands", type=int, default=None,
                   help="bands per spin (mutually exclusive with --empty-bands)")
    p.add_argument("--u-fe-ev", type=float, default=0.0,
                   help="optional Dudarev U in eV on the Fe 3D shell (structure must contain Fe)")
    p.add_argument("--countercharge-z", type=float, default=None,
                   help="fractional z of a fixed counterelectrode (neutral or charged cells)")
    p.add_argument("--pp", action="append", default=[])
    p.add_argument("--pp-dir", default="")
    p.add_argument("--arena-mb", type=int, default=0)
    p.add_argument("--no-d3", action="store_true")
    p.add_argument("--no-vram", action="store_true", help="skip VRAM sampling (CUDA / no sysfs)")
    p.add_argument("--scf-etol", type=float, default=1e-10)
    p.add_argument("--scf-rtol", type=float, default=1e-8)
    p.add_argument("--scf-max-iter", type=int, default=200)
    a = p.parse_args()

    kpts = tuple(int(x) for x in a.kpts.split(","))
    if len(kpts) != 3 or min(kpts) < 1:
        fail(f"--kpts must be three positive integers, got {a.kpts!r}")
    if a.kshift:
        kshift = tuple(int(x) for x in a.kshift.split(","))
        if len(kshift) != 3:
            fail(f"--kshift must be three integers, got {a.kshift!r}")
    else:
        kshift = tuple(1 if n > 1 else 0 for n in kpts)  # (1,1,0) for the default 2x2x1
    if a.empty_bands is not None and a.empty_bands < 0:
        fail(f"--empty-bands must be nonnegative, got {a.empty_bands}")
    if a.nbands is not None and a.empty_bands is not None:
        fail("--nbands and --empty-bands are mutually exclusive")
    if a.nbands is not None and a.nbands < 1:
        fail(f"--nbands must be positive, got {a.nbands}")
    if a.plan_only and a.eigensolver != "streamed":
        fail("--plan-only requires the streamed planner (--eigensolver streamed)")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from loupdft import dispersion

    if not a.no_d3 and not a.plan_only and not dispersion.available():  # refuse before any costly SCF
        fail("d3 requested but the dftd3 package is not installed "
             "(pip install dftd3 ase numpy), or pass --no-d3")
    a.pp = dict(item.split("=", 1) for item in a.pp)

    from ase.io import read as ase_read
    from ase.units import Bohr as ASE_BOHR

    if not Path(a.structure).is_file():
        fail(f"structure file not found: {a.structure}")
    atoms = ase_read(a.structure, index=0)
    cell = np.asarray(atoms.cell.array, dtype=float)
    lz = float(np.linalg.norm(cell[2])) if cell.shape == (3, 3) else 0.0
    if cell.shape != (3, 3) or lz <= 0 or abs(cell[2, 0]) > 1e-6 * lz or abs(cell[2, 1]) > 1e-6 * lz:
        fail("need a periodic cell with cell[2] = (0, 0, Lz) for the z-dipole correction")
    if tuple(bool(x) for x in atoms.pbc) != (True, True, True):
        fail(f"structure must be fully periodic, got pbc={tuple(atoms.pbc)}")
    charge = float(atoms.info.get("charge", 0.0))
    symbols = list(atoms.get_chemical_symbols())
    if not ({"Fe", "Au", "Pt"} & set(symbols)):
        fail("expected an Fe/Au/Pt electrode structure (or a small Au/Fe/Pt verification slab)")
    pp = resolve_pp(symbols, a)
    elements = list(dict.fromkeys(symbols))
    fe_idx = elements.index("Fe") if "Fe" in elements else None

    if a.u_fe_ev and fe_idx is None:
        fail("--u-fe-ev given but the structure has no Fe to carry U (Fe 3D only)")

    from loupdft.system import System

    cell_bohr = cell / ASE_BOHR
    frac_arr = np.asarray(atoms.get_scaled_positions(), dtype=float)
    # Single build dict shared by System.streamed_memory(**build) and System(**build);
    # mix_history=12 is a construction-time setting (also seen by the planner).
    build = dict(cell=cell_bohr, species=[pp[el] for el in elements],
                 atom_species=[elements.index(s) for s in symbols], frac=frac_arr,
                 ecut=a.ecut_ev / EV, xc="pbe", kmesh=kpts, kshift=kshift, symmetry=a.symmetry,
                 nspin=2, smearing="marzari-vanderbilt", dipole_correction=True,
                 precision="double", eigensolver=a.eigensolver, tot_charge=charge, mix_history=12,
                 ngpu=a.ngpu)
    if a.countercharge_z is not None:
        build["countercharge_z"] = a.countercharge_z
    if a.ecut_rho_ha:
        build["ecut_rho"] = a.ecut_rho_ha
    if a.arena_mb:
        build["arena_mb"] = a.arena_mb
    if a.empty_bands is not None:
        build["empty_bands"] = a.empty_bands
    if a.nbands is not None:
        build["nbands"] = a.nbands
    if fe_idx is not None and a.u_fe_ev:
        build[f"hubbard_u:{fe_idx}"] = a.u_fe_ev / EV
        build[f"hubbard_shell:{fe_idx}"] = "3D"
    if a.eigensolver == "streamed":
        build["band_tile"] = a.band_tile
        build["projector_tile"] = a.projector_tile
    if a.plan_only:  # planner only: no System build, no HIP initialisation, no D3
        plan = System.streamed_memory(**build)
        print(json.dumps(dict(mode="plan-only", structure=a.structure, ngpu=a.ngpu, symmetry=a.symmetry,
                              nk=plan["nk"], nbands=a.nbands, eigensolver=a.eigensolver, band_tile=a.band_tile,
                              projector_tile=a.projector_tile, charge=charge,
                              natoms=len(symbols),
                              composition={el: symbols.count(el) for el in elements},
                              plan=plan, vram="not sampled (plan-only)"),
                         indent=1, default=str))
        return

    devices = [] if a.no_vram else hip_devices(a.ngpu)
    sampler = None if a.no_vram else VramSampler(devices)

    with sampler if sampler is not None else nullcontext():
        t0 = time.perf_counter()
        with System(**build) as s:
            layout = s.gpu_layout
            streamed_active = int(s.get_i("streamed"))  # native key, guaranteed: missing must fail
            if a.eigensolver == "streamed" and not streamed_active:
                raise RuntimeError("eigensolver='streamed' requested but get_i('streamed') == 0")
            arena_mb_rank0 = float(s.get_d("arena_mb"))
            host_wave_bytes_rank0 = int(s.get_i("host_wave_bytes"))  # rank-0 figure, not a total
            nk, nbands, nelec = int(s.nk), int(s.get_i("nbands")), float(s.get_d("nelec"))
            scf = dict(scf_etol=a.scf_etol, scf_rtol=a.scf_rtol,
                       scf_max_iter=a.scf_max_iter, smearing_width=a.smearing_ev / EV,
                       mix_alpha=0.35, mix_alpha_mag=0.2, eig_iter=8,
                       mix_ldos=0, mix_kerker_q0=0.5, eig_tol_factor=0.02)
            if fe_idx is not None:
                frac_mag = a.initial_fe_moment_ub / s.get_d(f"zval:{fe_idx}")
                if abs(frac_mag) > 1:
                    fail(f"--initial-fe-moment-ub {a.initial_fe_moment_ub} exceeds zval: "
                         f"{s.get_d(f'zval:{fe_idx}'):g} (start_mag must lie in [-1, 1])")
                scf[f"start_mag:{fe_idx}"] = frac_mag
            t_build = time.perf_counter() - t0
            t1 = time.perf_counter()
            r = s.scf(**scf)
            t_scf = time.perf_counter() - t1
            if not r["converged"]:
                raise RuntimeError(f"SCF did not converge in {r['iterations']} iterations "
                                   f"(rho_err={r.get('rho_err')}); refusing to compute forces")
            t2 = time.perf_counter()
            forces = np.asarray(s.forces()["forces"], dtype=float)
            t_forces = time.perf_counter() - t2
            arena_high_mb_rank0 = float(s.get_d("arena_high_mb"))  # high water after forces, System still open
            if sampler is not None:
                sampler.finish()  # last sample while the System (arena) is still alive

    e_d3, t_d3, total_f = 0.0, 0.0, forces
    if not a.no_d3:
        t3 = time.perf_counter()
        res = dispersion.d3(cell_bohr, np.asarray(atoms.get_atomic_numbers()), frac_arr, "pbe")
        t_d3 = time.perf_counter() - t3
        e_d3, total_f = float(res["energy"]), forces + np.asarray(res["forces"], dtype=float)

    rec = dict(structure=a.structure, ngpu=a.ngpu, layout=layout, nk=nk, nbands=nbands,
               eigensolver=a.eigensolver, symmetry=a.symmetry,
               band_tile=a.band_tile, projector_tile=a.projector_tile,
               streamed_active=streamed_active,
               arena_mb_rank0=arena_mb_rank0, arena_high_mb_rank0=arena_high_mb_rank0,
               host_wave_bytes_rank0=host_wave_bytes_rank0,
               kmesh=list(kpts), kshift=list(kshift), ecut_ev=a.ecut_ev,
               ecut_rho_ha=a.ecut_rho_ha, smearing_ev=a.smearing_ev, u_fe_ev=a.u_fe_ev,
               nelec=nelec, charge=charge, natoms=len(symbols),
               composition={el: symbols.count(el) for el in elements},
               converged=True, iterations=int(r["iterations"]),
               magnetization=float(r["magnetization"]),
               energy_ha=float(r["energy"]), e_d3_ha=e_d3,
               energy_total_ha=float(r["energy"]) + e_d3,
               t_build_s=t_build, t_scf_s=t_scf, t_forces_s=t_forces, t_d3_host_s=t_d3,
               t_scf_forces_d3_s=t_scf + t_forces + t_d3,
               forces=total_f.tolist(),
               vram=None if sampler is None else sampler.result(devices))
    print(json.dumps(rec, indent=1, default=str))


if __name__ == "__main__":
    main()
