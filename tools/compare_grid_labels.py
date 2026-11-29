"""Compare complete screened and dense runs of time_native_n3tbu.py."""
import argparse
import json
from pathlib import Path

def load_case(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    if len(rows) != 1:
        raise ValueError(f"Expected one complete energy-and-force label in {path}")
    return rows[0]

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense",type=Path)
    parser.add_argument("screened",type=Path)
    args=parser.parse_args()
    dense,screened = map(load_case,(args.dense,args.screened))
    for key in ("atoms","backend","radial_order","exchange","integral_tol"):
        if dense[key]!=screened[key]:
            raise ValueError(f"Different {key} between runs")
    if dense.get("grid_tol",0)!=0 or screened["grid_tol"]<=0:
        raise ValueError("Expected dense then screened")
    ratio=screened["wall_s"]/dense["wall_s"]
    print(json.dumps(dict(atoms=dense["atoms"],speedup=1/ratio,time_reduction_pct=100*(1-ratio),
                          screened_minus_dense_eV=screened["energy_eV"]-dense["energy_eV"],
                          dense=dense,screened=screened),indent=2))

