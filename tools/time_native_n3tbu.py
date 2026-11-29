"""Time one energy and analytic gradient on the first archived frame of a given size."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from ase.io import iread
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loupdft.native_molecular import MolecularDFT

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("frames")
    p.add_argument("size", type=int)
    p.add_argument("--radial-order", type=int, default=75)
    p.add_argument("--exchange", choices=["direct","df"], default="direct")
    p.add_argument("--integral-tol", type=float, default=1e-14)
    p.add_argument("--grid-tol", type=float, default=0.0)
    p.add_argument("--save-label", type=Path, help="Save computed and ORCA reference arrays after timing")
    args = p.parse_args()
    frame = next(at for at in iread(args.frames, index=":") if len(at)==args.size)
    t = time.perf_counter()
    frame.calc = MolecularDFT(radial_order=args.radial_order, exchange=args.exchange, integral_tol=args.integral_tol, grid_tol=args.grid_tol)
    forces = frame.get_forces()
    energy = frame.get_potential_energy()
    wall = time.perf_counter()-t
    delta = forces-frame.arrays["REF_forces"]
    if args.save_label:
        with args.save_label.open("xb") as output:
            np.savez(output, numbers=frame.numbers, positions_A=frame.positions, energy_eV=energy,
                     forces_eV_A=forces, reference_energy_eV=frame.info["REF_energy"],
                     reference_forces_eV_A=frame.arrays["REF_forces"])
    print(json.dumps(dict(atoms=len(frame), backend="native-cuda", iterations=frame.calc.iterations,
                          radial_order=args.radial_order, exchange=args.exchange, integral_tol=args.integral_tol,
                          grid_tol=args.grid_tol, wall_s=wall, energy_eV=energy,
                          energy_delta_meV_atom=1000*(energy-frame.info["REF_energy"])/len(frame),
                          force_rms_meV_A=1000*np.sqrt(np.mean(delta**2)),
                          force_max_meV_A=1000*np.max(np.abs(delta)))), flush=True)
