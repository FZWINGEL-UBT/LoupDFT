"""Project serial GPU-days from three completed native energy-and-force logs."""
import argparse
import json
from pathlib import Path

def read_label(path, size):
    results = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    if len(results) != 1:
        raise ValueError(f"{path} must contain one completed full label")
    row = results[0]
    if row["atoms"] != size or row["exchange"] != "df" or row["backend"] != "native-cuda":
        raise ValueError(f"unexpected benchmark case in {path}")
    return row

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path)
    args = parser.parse_args()
    counts = {60: 60, 120: 60, 240: 25}
    rows = [read_label(args.log_dir / f"full{size}.log",size) for size in counts]
    settings = {(row["radial_order"], row["integral_tol"]) for row in rows}
    if len(settings) != 1:
        raise ValueError("benchmarks used different numerical settings")
    mean = sum(counts[row["atoms"]]*row["wall_s"] for row in rows)/sum(counts.values())
    print(json.dumps({"cases":rows, "mix":counts, "mean_seconds":mean,
          "serial_gpu_days":{str(n):n*mean/86400 for n in (4000,5000)}}, indent=2))

