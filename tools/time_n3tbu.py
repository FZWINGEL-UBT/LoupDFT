"""Time one energy and analytic gradient on the first archived frame of a given size."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from ase.io import iread
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loupdft.molecular import MolecularDFT

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("frames")
    p.add_argument("size", type=int)
    p.add_argument("--device", choices=["gpu","cpu"], default="gpu")
    p.add_argument("--exchange", choices=["density_fit", "direct"], default="density_fit")
    p.add_argument("--verbose", type=int, default=0)
    args = p.parse_args()
    frame = next(at for at in iread(args.frames, index=":") if len(at)==args.size)
    t = time.perf_counter()
    frame.calc = MolecularDFT(device=args.device, exchange=args.exchange, verbose=args.verbose)
    forces = frame.get_forces()
    energy = frame.get_potential_energy()
    wall = time.perf_counter()-t
    delta = forces-frame.arrays["REF_forces"]
    print(json.dumps(dict(atoms=len(frame), device=args.device, exchange=args.exchange, wall_s=wall, energy_eV=energy,
                          energy_delta_meV_atom=1000*(energy-frame.info["REF_energy"])/len(frame),
                          force_rms_meV_A=1000*np.sqrt(np.mean(delta**2)),
                          force_max_meV_A=1000*np.max(np.abs(delta)))), flush=True)
