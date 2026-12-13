# Solvated LoupDFT + LoupMD NMR Validation & Benchmark Suite

This directory provides self-built, clash-free molecular geometries, solvent presets, and an automated validation and performance harness covering **implicit continuum solvation (Level 0)**, **cluster-continuum sampling (Level 1)**, **electrostatic embedding (Level 2)**, **bidirectional `MACE-POLAR-1-M` polarizable QM/MACE (Level 3A)**, **variational Thole polarizable embedding (Level 3B)**, **open-shell UKS GIAO + paramagnetic hyperfine / Curie pNMR**, and **Mode B coupled QM/ML-MD**.

---

## Contents

- `molecules.py`: 21 self-built geometries (zero Materials Project CIFs) and 5 NMR solvent presets (`water`, `dmso`, `cdcl3`, `toluene`, `mecn`):
  - **Closed-shell (`spin=0`):** `water`, `tms` (exact $T_d$ $^1\text{H}/^{13}\text{C}/^{29}\text{Si}$ internal reference), `alanine`, `caffeine`, `acetate` ($\text{CH}_3\text{COO}^-$), `glycine_zwitterion`, `acetone`, `pyridine`, `benzene`, `ala4` (43 atoms).
  - **Microsolvated clusters:** `acetone_4h2o`, `glycine_6h2o`, `pyridine_3h2o`, `acetate_2h2o`, and open-shell `tempo_3h2o`.
  - **Open-shell (`spin > 0`):** `oh_radical` ($S=1/2$), `no2_radical` ($S=1/2$), `ch3_radical` ($S=1/2$), `o2_triplet` ($S=1$), `phenoxyl_radical` ($S=1/2$), and `tempo_radical` (29 atoms, $S=1/2$).
- `run_benchmark.py`: CLI driver outputting structured JSON and Markdown reports with host/GPU/commit metadata and German timestamps (CET/CEST).

---

## Benchmark Tiers & Commands

Run all GPU suites through the local GPU queue (`tools/gpu.sh`) for smoke/gate checks, or on UBT workstations (`murphy`, `leeloo`, `leto`, `coraline`, `trillian`) for wall-clock timings and large production runs.

### 1. Fast Smoke & S0–S4 Gate Check (`--suite quick`)

Runs small closed-shell (`water`, `acetone`, `pyridine`, `benzene`), open-shell (`OH*`, `NO2*`, `CH3*`, `O2`), 2-cluster ablation, and diffuse spill-out checks at `PBE0/def2-svp`:

```bash
tools/gpu.sh "solv-nmr-quick" \
  $HOME/environments/loupdft/bin/python benchmarks/solvation_nmr/run_benchmark.py \
  --suite quick --xc pbe0 --basis def2-svp
```

### 2. Closed-Shell Solvated GIAO & Gauge-Origin Invariance (`--suite closed`)

Tests C-PCM, IEF-PCM, SMD, ddCOSMO, ddPCM, Level 2, Level 3B, and Level 3A across all closed-shell solutes and verifies exact gauge-origin invariance under $\mathbf{R} \to \mathbf{R} + (100, -70, 130)\text{ Bohr}$ ($\Delta\sigma < 10^{-6}\text{ ppm}$):

```bash
python3 benchmarks/solvation_nmr/run_benchmark.py --suite closed --xc pbe0 --basis pcSseg-2
```

### 3. Open-Shell UKS Solvated GIAO + Paramagnetic pNMR (`--suite open`)

Validates `NativeUKS` SCF, `<S^2>`, orbital GIAO shielding (`sigma_orb`), Fermi-contact (`a_fc_mhz`) and traceless spin-dipole (`a_sd_mhz`) hyperfine couplings, Curie pNMR at $T = 298.15\text{ K}$, and gauge invariance on `OH*`, `NO2*`, `CH3*`, `O2`, `phenoxyl_radical`, `tempo_radical`, and `tempo_3h2o`:

```bash
python3 benchmarks/solvation_nmr/run_benchmark.py --suite open --xc pbe0 --basis pcSseg-2 --temperature 298.15
```

### 4. Full-QM Cluster vs Level 0 / 1 / 2 / 3A / 3B Ablation (`--suite ablation`)

Quantifies MAE / RMSE / max error in ppm against Full-QM DFT on `acetone_4h2o`, `pyridine_3h2o`, `acetate_2h2o`, `glycine_6h2o`, and `tempo_3h2o` — directly benchmarking zero-fine-tuning `MACE-POLAR-1-M` against classical EE and variational Thole PE:

```bash
python3 benchmarks/solvation_nmr/run_benchmark.py --suite ablation --xc pbe0 --basis pcSseg-2 --polar-model polar1-m
```

### 5. Diffuse-Basis Electron Spill-Out Stress Test (`--suite spillout`)

Tests $\text{CH}_3\text{COO}^-$ with a nearby water $\text{H}^+$ at $1.60\text{ Å}$ in `aug-cc-pVTZ`: compares bare point charges, Gaussian-smeared charges ($\sigma_d = 1.5\text{ Å}$), smeared charges + local Pauli wall, and 1st-shell QM against Full-QM DFT:

```bash
python3 benchmarks/solvation_nmr/run_benchmark.py --suite spillout --xc pbe0 --spillout-basis aug-cc-pvtz
```

### 6. Mode A End-to-End Snapshot NMR (`--suite mode_a`)

Runs LoupMD NPT equilibration + NVT production on explicit aqueous acetone, extracts decorrelated snapshots, runs semi-explicit GIAO NMR + matched-solvent TMS referencing, and writes the block-averaged SEM convergence curve. Multi-workstation sharding splits snapshots across GPUs:

```bash
# Example: 5-workstation sharded run (pass --shard-idx 0..4 on leto/leeloo/murphy/coraline/trillian)
python3 benchmarks/solvation_nmr/run_benchmark.py \
  --suite mode_a --snapshots 200 --shard-idx 0 --num-shards 5 --basis pcSseg-2
```

### 7. Mode B 10 ps Coupled QM/ML-MD NVE Drift (`--suite mode_b`)

Compares 10 ps (`20,000` steps at `dt = 0.5 fs`, `PBE/def2-SVP`) NVE energy drift on `acetone_4h2o` **WITH** (`polarizer_mode="variational"`, target $\le 0.05\text{ meV/atom/ps}$) vs **WITHOUT** (`polarizer_mode="physical"`) the `MACE-POLAR-1` `g_ext` Fock adjoint:

```bash
python3 benchmarks/solvation_nmr/run_benchmark.py --suite mode_b --md-steps 20000 --polar-model polar1-m
```

### 8. Exporting a CUDA Reference JSON for AMD MI210 ROCm Verification

```bash
python3 benchmarks/solvation_nmr/run_benchmark.py \
  --suite quick --xc pbe0 --basis def2-svp \
  --cuda-ref-json benchmarks/solvation_nmr/results/cuda_ref_mi210.json
```

Pass the resulting JSON to `tools/package_rocm_nmr.sh --cuda-ref ...` to bundle it inside `loupdft_solv_nmr_rocm.zip`.
