# Oracle Verification & Test Suite

LoupDFT is built with an **oracle-first methodology**: every operator in layers L0–L5 was verified against an independent numerical reference *before* any higher layer depended on it (`PLAN.md` §§1, 4). Strict one-way layer boundaries (`L0 src/core` → `L5 src/derived, src/api`) are enforced mechanically by `tools/check_layers.py`.

## Independent Oracles

Rather than testing only internal self-consistency, LoupDFT gates each layer against external codes or independent derivations:

- **In-tree NumPy reference (`loupdft/pyref/`):** Explicit dense plane-wave Hamiltonian matrices, NumPy FFTs, and direct Sternheimer linear-response solves (`pyref/nmr.py`), itself cross-checked end to end against Quantum ESPRESSO.
- **Libxc 7 (via PySCF):** Pointwise energy densities and functional derivatives over 200,000 random phase-space samples per functional.
- **Quantum ESPRESSO 7.5 & 7.6 (`pw.x`) and QE-GIPAW 7.5 / 7.6 (`gipaw.x`):** Total free energies, forces, stresses, DFT+U (`atomic` and `ortho-atomic`), ultrasoft/PAW augmentation, and crystal GIPAW NMR shieldings. Stored r²SCAN references (`tests/refs/r2scan_qe/`) come from QE 7.5 built with Libxc 5.2.3.
- **PySCF, `libcint`, `pyscf.prop.nmr`, GPU4PySCF & ORCA:** Molecular two-/three-center Coulomb and range-separated integrals, grid XC, DF-RKS energies and analytic nuclear gradients, GIAO NMR shieldings, and CCSD(T) benchmarks.
- **Analytic & numeric checks:** Madelung constants, `simple-dftd3`, `spglib`, central and Richardson-extrapolated finite differences, and NVIDIA `compute-sanitizer`.

---

## Layer-by-Layer Oracle Agreement

### Plane-Wave Core, Pseudopotentials & DFT+U (`README.md`, `PLAN.md` §4)

| Gate / Scope | Operator or Quantity | Independent Oracle | Measured Agreement | Test File(s) |
| --- | --- | --- | --- | --- |
| **G0** | Dense 3D FFTs & device reductions | NumPy | `1e-13` relative | `tests/test_g0_core.py` |
| **G0** | Orthogonalisation ladder (CholQR2 → MRCQR → shifted CholQR) | Synthetic singular-value sets up to $\kappa = 10^{14}$ (and duplicate columns at $\kappa = 10^{18}$), complex & real | `1e-12` orthonormal (FP32 up to $\kappa = 10^5$), span preserved, bitwise repeatable | `tests/test_g0_ladder.py` |
| **G1** | Ewald energy, forces, stress | Madelung constants, independent NumPy sum, $\eta$-invariance, finite differences | `1e-12` (deterministic OpenMP sums) | `tests/test_g1_ewald.py` |
| **G2** | Hartree, local potential, ionic fields | `loupdft.pyref` on frozen densities | `1e-11` fields & energies, `1e-9` potential | `tests/test_g2_fields.py` |
| **G3** | LDA (PZ81, PW92) & PBE kernels (polarized & unpolarized) | Hand-written NumPy & Libxc 7 (200,000 points/functional); grid potential FD | `1e-11` energy & derivatives (unpolarized derivs `1e-9` energy-weighted) | `tests/test_g3_xc_points.py`, `test_g3_libxc.py`, `test_xc_unpolarised.py` |
| **G3** | r²SCAN meta-GGA kernel (polarized & unpolarized) | Libxc 7 (200,000 points); $\bar\alpha < 0$ branch by FD & continuity | `1e-10` energy, `1e-9` energy-weighted derivs (`1e-11` at 99.9% quantile) | `tests/test_g3_r2scan.py`, `test_xc_unpolarised.py` |
| **G4** | `H psi`, density, kinetic energy density $\tau$, $-\frac{1}{2}\nabla\cdot(v_\tau\nabla\psi)$, two-transform meta-GGA forms | Explicit dense plane-wave matrices (`loupdft.pyref`) | `1e-12` ($\tau$), `1e-11` (`H psi`, operators), `1e-10` energies, `1e-8` potentials | `tests/test_g4_hamiltonian.py`, `test_mgga.py` |
| **G5** | Fixed-potential eigenvalues | Dense `eigh` of reference Hamiltonian | `1e-10 Ha` | `tests/test_g5_eigensolver.py` |
| **G5** | SCF free energy (15 systems: insulators, metals with 4 smearings, spin-polarized Fe + NLCC) | Quantum ESPRESSO 7.6 | `2e-9` to `2.7e-8 Ha/atom` (`8.3e-9` spin-polarized Fe PBE) | `tests/test_g5_scf_qe.py` |
| **G5/G6** | r²SCAN SCF, forces & stress (7 cases without NLCC: displaced Si, LiF, N₂, triplet O₂) | Stored QE 7.5 + Libxc 5.2.3 (`tests/refs/r2scan_qe/`) | `7.4e-9 Ha/atom`, `1.7e-8 Ha/Bohr` (centered), `9e-10 Ha/Bohr³` | `tests/test_r2scan_qe.py` |
| **G6** | Forces & stress (LDA, PBE, NLCC, triclinic, smeared metals, `ecut_rho > 4 ecut`) | Central finite differences (constant basis for stress); QE 7.6 | `1e-6` FD; stress `3e-9 Ha/Bohr³` vs QE | `tests/test_g6_forces_stress.py`, `test_dense_grid.py` |
| **G6** | r²SCAN forces & stress (incl. spin-polarized Li & AFM-II FeO) | Richardson-extrapolated FD (forces) & central FD (stress) | `1e-7 Ha/Bohr`, `1e-6 Ha/Bohr³` (AFM-II FeO: `1.2e-10 Ha/Bohr`, `1.9e-8 Ha/Bohr³`) | `tests/test_mgga.py` |
| **G5/G6** | Ultrasoft pseudopotentials (fcc Au, displaced Au pair) | QE 7.5/7.6 (`Au.pz-rrkjus_aewfc.UPF`); finite differences | `7.7e-9 Ha`, forces `2e-6 Ha/Bohr`, stress `2e-7 Ha/Bohr³` vs QE | `tests/test_ultrasoft.py` |
| **G5/G6** | PAW data sets (JTH 1.1 Si, spin Fe₂, compressed Si₂ at 108 GPa) | QE 7.6; central FD of $E_{\text{PAW}}$ & free energy | `1.6e-8`–`2.4e-8 Ha`, forces `1.0e-8`–`3.4e-8 Ha/Bohr`, stress `3e-9`–`2.2e-8 Ha/Bohr³` | `tests/test_paw.py` |
| **G5/G6** | DFT+U (Dudarev, `atomic` projectors: NC Fe 3d / F 2p, US Au 5d, PAW Fe 3d) | QE 7.6; `pyref`; finite differences | `7e-9`–`4e-8 Ha`, forces `2e-9`–`3e-8 Ha/Bohr`, stress `2e-9`–`5e-8 Ha/Bohr³` | `tests/test_hubbard.py`, `test_ultrasoft.py`, `test_paw.py` |
| **G5/G6** | DFT+U (`ortho-atomic` projectors: NC, US, PAW) | QE 7.6 (`HUBBARD {ortho-atomic}`); dense NumPy; FD | `6e-9`–`3.9e-8 Ha`, forces `<= 8.1e-8 Ha/Bohr`, stress `<= 4.8e-8 Ha/Bohr³` | `tests/test_hubbard.py`, `test_ultrasoft.py`, `test_paw.py` |
| **G6** | D3(BJ) dispersion (`loupdft.dispersion`) | `simple-dftd3` & central finite differences | Forces `1e-9 Ha/Bohr` (stress limited to `1e-2` by non-smooth upstream CN cutoff; see Oracle Notes) | `tests/test_d3.py` |
| **G5/G6** | Slab $z$-dipole correction & external field (`dipole_correction`, `dipole_eamp`) | QE 7.6 (`tefield+dipfield`, `.ef1` planar potential); `pyref`; central FD (NC, US, PAW, r²SCAN) | Direct non-NLCC LDA `< 1e-7 Ha/atom`, `.ef1` `< 1e-5 eV`; PBE shift `(E_dip-E_3D)` `< 1e-7 Ha/atom` (spin-PAW `< 5e-7`); FD forces `1e-6`, stress `1e-6 Ha/Bohr³` | `tests/test_dipole.py` |
| **G5/G6** | 2D Coulomb truncation (`coulomb_truncation="2d"`, incl. 2D + `dipole_eamp`) | QE 7.6 (`assume_isolated='2D'`); Parry 2D `pyref`; central FD (NC, US, PAW) | Parry Ewald `1e-12`; direct non-NLCC LDA `< 1e-7 Ha/atom` (USPP LDA `< 2e-7`, shift `< 1e-7`); NC PBE shift `< 1e-7 Ha/atom`; 2D stress `< 1e-6` (`sig_2D-sig_3D < 2e-7`); FD forces & stress `1e-6`–`2e-6` | `tests/test_coulomb_2d.py` |

### Invariance, Precision, Restarts & Multi-GPU Gates

| Check | Oracle / Comparison | Measured Agreement | Test File(s) |
| --- | --- | --- | --- |
| Space-group symmetry on vs off | Same engine without symmetry; `spglib` for space-group & irreducible mesh | `1e-8 Ha/atom`, `1e-7 Ha/Bohr`, `1e-8 Ha/Bohr³` (AFM-II FeO r²SCAN: `1.3e-13 Ha`, `1.1e-10 Ha/Bohr`) | `tests/test_symmetry.py`, `test_mgga.py` |
| Mixed precision vs FP64 | Same engine in double precision throughout | `1e-8 eV/atom`, `1e-6 eV/Å` (Si216 at 104,415 PWs: `2.2e-12 eV/atom`, `1.9e-8 eV/Å`) | `tests/test_mixed_precision.py`, `tools/check_precision_large.py` |
| Real $\Gamma$-point vs complex path | Same engine with `real_gamma=0` | Operators `1e-12`; whole SCF `2e-9 Ha`, `2e-7 Ha/Bohr`, `2e-8 Ha/Bohr³` | `tests/test_gamma_real.py` |
| Warm restarts (`set_positions`) & XL-BOMD | Cold `System` at same geometry | `5e-9 Ha`, `2e-6 Ha/Bohr`, `5e-8 Ha/Bohr³` (tight XL `K=3` matches within `5e-9 Ha`) | `tests/test_restart.py`, `test_xlbomd.py` |
| Multi-GPU (k-pool, band/row/col split, GIPAW, GTO) | Same engine on 1 GPU | `<= 1e-10 Ha`, `<= 1e-8 Ha/Bohr`, `<= 1e-9 Ha/Bohr³`, `<= 1e-3 ppm` (`4× A100` max `3.06e-11 Ha`, `3.0e-4 ppm`) | `tests/test_multi_gpu.py`, `test_multi_gpu_gto.py` |

### Molecular GTO, NMR Shielding & TenXC Gates (`PLAN.md` §§12, 14, 16, 17)

| Domain | Operator or Quantity | Independent Oracle | Measured Agreement | Test File(s) |
| --- | --- | --- | --- | --- |
| **Molecular GTO** | 2c/3c Coulomb & range-separated ($\omega = \pm 0.42$) Rys integrals | `libcint` / PySCF `with_range_coulomb` | `1e-11`–`1e-12` relative | `tests/test_gto_integrals.py`, `test_tenxc_v3.py` |
| **Molecular GTO** | Grid XC (`GtoGrid`), DF $J/K$, `NativeRKS` SCF | PySCF `numint` & DF-RKS on identical grid | XC `1e-10`; SCF energy `1e-8 Eh` (mixed vs FP64 `1.26e-10 Eh` on ala4) | `tests/test_gto_integrals.py` |
| **Molecular GTO** | Analytic nuclear gradients (`NativeRKS.nuc_grad`) | PySCF DF-RKS analytic gradients; central FD (`h = 1e-3`) | `5.2e-9`–`1.2e-7 Eh/Bohr` vs PySCF (H₂O, alanine, caffeine; `<= 9.3e-9` across Cholesky/split/direct modes) | `tests/test_gto_grad.py` |
| **Molecular GTO** | Local DF (`fit_method="local"`) | Dense DF on PBE0/pcSseg-2 | Caffeine `+5.9e-7 Eh/atom` / `<= 0.031 ppm`; ala4 `+1.5e-6 Eh/atom` / `<= 0.042 ppm` | `tests/test_gto_ldf.py` |
| **Molecular GTO** | Seminumerical exchange (`COSX / sn-K`) | Full two-call $K$ & explicit $XY^T - YX^T$; dense DF | Update `1.26e-12`, antisymmetric `3.55e-14`; tuned COSX vs dense DF `-4.02e-6 Eh/atom` / `0.0076 ppm` | `tests/test_gto_snk.py` |
| **Crystal GIPAW NMR** | NC α-quartz (27 k, 50 Ry), isolated CH₄ ($\Gamma$, 50 Ry) | `pyref/nmr.py` & QE-GIPAW 7.5 | Every atom within `0.07 ppm` (gate `0.1 ppm`); CH₄ within `0.01 ppm` | `tests/test_nmr.py` |
| **Crystal GIPAW NMR** | US quartz (40/400 Ry) & PAW quartz (40/240 Ry) | `pyref/nmr.py` & QE-GIPAW 7.5 / 7.6 | US totals within `0.07 ppm`; PAW every term `<= 0.05 ppm`, totals `0.04 ppm` | `tests/test_nmr.py` |
| **Molecular GIAO NMR** | Water, methanol, HI (ECP), alanine PBE0/pcSseg-2 | `pyscf.prop.nmr`, GPU4PySCF 1.9.3, ORCA (`alanine_32`) | Water exact `3e-6 ppm` (native DF `4e-5`–`1.1e-4 ppm`); HI ECP `4e-7 ppm`; alanine native vs GPU4PySCF `<= 7e-4 ppm` (DF vs exact CPU `0.018 ppm`) | `tests/test_molecular_nmr.py` |
| **TenXC v3** | Spectral LR compression, active-gap quadrature, multi-rank response | Uncompressed LR-dRPA, canonical RI, 1-rank response | Compression `< 5e-6 Eh`; active-gap OS vs canonical RI `0.01175 µEh` (water/TZVP); 3-rank OH⁻ parity `1.39e-17 Ha` (FP32) / `3.47e-18 Ha` (FP64) | `tests/test_tenxc_v3.py` |

---

## Ten Silent-Failure Checks, Scorecard & Sanitizer

Beyond individual operator gates, LoupDFT tracks the ten blueprint silent-failure modes (`PLAN.md` §11 Track 7) and runs periodic sanitizer and cold-start scorecards:

- **Silent failures 1–10 (`tests/test_silent_failures.py`, `test_mgga.py`, `test_paw.py`, `test_g0_ladder.py`):** Covers spin-polarized meta-GGA FD forces/stress (AFM-II FeO), sheared $\tau$-stress, 108 GPa high-pressure PAW stress, symmetry invariance, non-monotonic smearing forces at `0.05 Ha` (`4e-9`–`9e-9 Ha/Bohr` vs FD), rigid grid translations (`1e-14 Ha` for integer shifts; `<= 4.3e-6 Ha/atom` fractional egg-box), large-cell mixed precision (Si216), Cholesky QR breakdown detection, premature convergence under heavy damping ($\alpha = 0.05$ requires density residual, not $\Delta E$ alone), and deterministic bitwise repeatability (5 runs identical).
- **NVIDIA `compute-sanitizer` (`tools/sanitize.sh`):** Runs `memcheck`, `initcheck`, `racecheck` (`--racecheck-report hazard`), and `synccheck` with `LOUPDFT_ARENA_CHECK=1` (one `cudaMalloc` per allocation) over 10 representative cases (k-points + XL path, symmetry, real-$\Gamma$ SiO, spin Fe, r²SCAN, DFT+U, PAW, ultrasoft Au, `dipole_slab`, `coulomb_2d_slab`). Zero errors in LoupDFT kernels and `0` race hazards reported (`PLAN.md` §§9, 18; `memcheck` reports only internal `cuBLASLt` heuristic lookup notices).
- **Cold-start Precision Scorecard (`tools/scorecard.py`, `a508492` on RTX 4000 Ada, 5 rattled starts per case):** `0/5` failed starts across all 8 label-like systems (`si16_pbe`, `lif_r2scan`, `sio_tric_pbe`, `fe2_spin_pbe`, `si2_paw_pbe`, `au2_us_pbe`, `h2o_pbe`, `ch4_r2scan`), final output-density residuals `4.6e-8`–`7.6e-7`, and band S-orthonormality `1e-15`–`7e-15`.
- **Stress-Test Suite (`tools/stress_suite.py` & `tools/acwf.py`):** Tiers 1 and 4 pass `78/78`; Tier 2 passes `48/48` (including `LiFePO4` + U via warm restarts and `adopt`); Tier 3 metallic/oxide slab 20-step gate remains open (`Al(100)` 23 / 14 with `eig_iter_slab=6`, `Al/SiO2` 20–23, `Pt(111)+CO` 34–39); Tier 5 (`tools/acwf.py`, Bosoni et al. ACWF protocol) has a working driver with `k_window` support and 104 recorded equations of state (`22` at `0.06 Å⁻¹` spacing, median $\nu = 0.142$ on PseudoDojo 0.4), but was not run in full by owner decision since ACWF primarily tests pseudopotential tables rather than MLIP labeling accuracy.

### Notable Oracle Findings (`PLAN.md` §8)

- **PW92 constants (`pbe` vs `pbe_qe`):** Quantum ESPRESSO uses rounded PW92 constants (`Libxc lda_c_pw`), whereas Libxc's PBE uses `pw_mod`, shifting Si total energy by `4e-7 Ha/atom`. LoupDFT provides `lda_pw`/`pbe` (Libxc constants) and `lda_pw_qe`/`pbe_qe` (QE constants) so oracle tests match without residual bias.
- **Even-point radial Simpson rule:** Following QE 7.x and DFTK, radial grids with an even cutoff index use end weights `(2/3, 15/12, 1, 5/12)` rather than dropping the last point (`4e-7 Ha/Li` difference).
- **PZ81 discontinuity at $r_s = 1$:** Perdew-Zunger 1981 correlation jumps by `3.2e-5 Ha/electron` at $r_s = 1$, making finite differences noisy when grid densities cross `0.2387 e/Bohr³`; FD gates use PW92 or PBE for those systems.
- **Raw net force:** Unlike QE, `System.forces()` returns the raw analytic derivative including any grid egg-box net force; oracle comparisons against QE subtract the mean force (as `loupdft.calculator.LoupDFT` does by default).
- **Core kinetic energy density in r²SCAN (`mgga_core_tau`):** By default (`mgga_core_tau=1`), LoupDFT includes the model core's smoothed von Weizsäcker $\tau_W[\rho_c]$ (or all-electron core $\tau$ inside PAW spheres) alongside $\rho_c$ so $\bar\alpha \ge 0$ stays in r²SCAN's physical domain, qualified on 9 diatomics against all-electron PySCF r²SCAN (`tools/core_tau_reference.py`: mean $|\Delta r_e| = 2.53$ vs `5.06 mBohr` without). QE 7.5 uses a different convention (core in gradient only), which corresponds to `mgga_core_tau=0`.
- **D3(BJ) stress smoothness:** `simple-dftd3` coordination-number cutoffs introduce strain-scan slope discontinuities up to `8%`; forces match finite differences to `1e-9 Ha/Bohr`, while stress FD checks hold only to `1e-2`.
- **QE 7.6 vacuum XC conventions (`ABS(rho)` and `rho_threshold_gga = 1e-6`):** In slab cells with vacuum, pseudopotentials with NLCC or USPP/PAW Fourier augmentation ringing produce small negative densities (`-1e-5` to `-1e-3 e/Bohr³`) in vacuum. QE's `v_of_rho.f90` / `XClib` evaluates `ex(|rho|)` and multiplies by signed `rho < 0` (positive spurious energy, attractive negative `v_xc` in vacuum), and zeroes PBE gradient corrections wherever `rho <= 1e-6` or `|grad rho|^2 <= 1e-10`; LoupDFT cleanly clamps `rho <= 0 -> 0` and evaluates smooth PBE down to `1e-25`. This shifts absolute PBE slab energies by `1e-6`–`4e-5 Ha` relative to QE even in plain 3D PBC, while non-NLCC LDA slabs agree directly to `< 1e-7 Ha/atom` and differential dipole/2D shifts match to `< 1e-7 Ha/atom` on NC slabs (`<= 4e-6 Ha/atom` on USPP/PAW when 2D changes vacuum augmentation ringing).
- **QE 7.6 `force_ew.f90` vs `ewald.f90` 2D Ewald Gaussian-overlap artifact:** In QE 7.6 `assume_isolated='2D'`, `ewald.f90` starts at `alpha = 2.9` whereas `force_ew.f90` caps `alpha <= 1.0`. When $L_z/2 - d_{\mathrm{ion}} < 4\text{ Bohr}$, QE's G-space `cutoff_force_ew` leaks Gaussian tails across $z = L_z/2$, introducing spurious equal-and-opposite $z$-forces of $\frac{2\pi Z_a Z_b}{A}\operatorname{erfc}(\sqrt{\alpha}(L_z/2 - d_{\mathrm{ion}}))$ (`2.38e-4 Ha/Bohr` on `Au(111)+CO` at `L_z=36 Bohr`, `1.00e-4` on `H-Si(111)-F` at `L_z=32 Bohr`). LoupDFT's analytic Parry 2D Ewald is $\eta$-independent to `1e-12` and has no such overlap; increasing $L_z$ by 4 Bohr suppresses QE's artifact below `1e-11 Ha/Bohr`.

---

## Test Suite Structure & Execution

The suite lives under `tests/` (`72+` test files, `994` passing tests):

| Group | Files | Coverage |
| --- | --- | --- |
| **Layer gates G0–G6** | `test_g0_core.py`, `test_g0_ladder.py`, `test_g1_ewald.py`, `test_g2_fields.py`, `test_g3_*.py`, `test_g4_hamiltonian.py`, `test_g5_*.py`, `test_g6_forces_stress.py`, `test_l2_crystal.py` | Operator-by-operator verification against `pyref`, Libxc 7, QE 7.6, and FD |
| **Plane-wave features** | `test_mgga.py`, `test_r2scan_qe.py`, `test_ultrasoft.py`, `test_paw.py`, `test_paw_mgga.py`, `test_hubbard.py`, `test_symmetry.py`, `test_dipole.py`, `test_coulomb_2d.py`, `test_gamma_real.py`, `test_fused_k.py`, `test_mixed_precision.py`, `test_restart.py`, `test_xlbomd.py`, `test_direct_min.py`, `test_ldos_mixing.py`, `test_dielectric_mixing.py`, `test_fcc_mixing.py`, `test_kerker_auto.py`, `test_kwindows.py`, `test_cuda_graphs.py`, `test_device_pool.py`, `test_host_lapack.py`, `test_gemm_emulation.py` | Functionals, US/PAW, DFT+U, slab dipole & 2D Coulomb truncation, solvers, mixing, restarts, XL-BOMD, runtime pools |
| **Workflows & ASE** | `test_ase_calculator.py`, `test_d3.py`, `test_phonons.py`, `test_elastic.py`, `test_folding.py`, `test_concurrent.py`, `test_label_packed.py` | Python derived workflows and MLIP labeling paths |
| **Molecular GTO & TenXC** | `test_gto_integrals.py`, `test_gto_grad.py`, `test_gto_ldf.py`, `test_gto_local_k.py`, `test_gto_snk.py`, `test_molecular.py`, `test_native_molecular.py`, `test_tenxc_v3.py` | Native GTO DF/LDF/COSX/gradients, CHNO molecular wrappers, TenXC v3 |
| **NMR & Multi-GPU** | `test_nmr.py`, `test_molecular_nmr.py`, `test_multi_gpu.py`, `test_multi_gpu_gto.py` | Crystal GIPAW, molecular GIAO, NCCL & colocated peer multi-GPU parity |
| **Hardening & regressions** | `test_silent_failures.py`, `test_review_findings.py`, `test_eigensolver_edges.py`, `test_final_residual.py` | Silent-failure traps, external review regressions, solver edge cases |

### Running Tests

```bash
# 1. Standard direct pytest (any Linux/WSL GPU host with libloupdft.so built)
export LOUPDFT_LIB=$HOME/build/loupdft/sm_89/libloupdft.so
export LOUPDFT_PSEUDO_DIR=$HOME/loupdft_pseudo
pytest -q tests/test_g0_core.py

# 2. Local build + queued GPU test helper (uses tools/gpu.sh reservation)
tools/t.sh tests/test_g5_scf_qe.py

# 3. Full suite on a remote workstation (serves cached QE 7.6 results via LOUPDFT_QE_CACHE_ONLY=1)
ARCH=sm_89 tools/ws_test.sh tests/

# 4. CUDA compute-sanitizer check (memcheck, initcheck, racecheck, synccheck with LOUPDFT_ARENA_CHECK=1)
tools/sanitize.sh
```

Tests that require Quantum ESPRESSO look for `pw.x` at `LOUPDFT_PW` (or cached JSON outputs in `LOUPDFT_QE_CACHE`, default `tests/_qe_cache/`) and skip cleanly when neither is present. Multi-GPU test files default to colocated peer ranks (`LOUPDFT_TEST_GPUS2=0,0`, `LOUPDFT_TEST_GPUS3=0,0,0`) on single-GPU machines and run distinct-card NCCL when pointed at separate ordinals (`LOUPDFT_TEST_GPUS2=0,1 LOUPDFT_TEST_GPUS3=0,1,2 LOUPDFT_NCCL=1`).

---

## See Also

- [Performance Benchmarks](benchmarks.md) — wall-time and scaling measurements
- [Development](development.md) — layer checks and code generators
- [Multi-GPU & ROCm/HIP](guide/multi-gpu-and-rocm.md) — distinct-card NCCL and pending AMD verification
- [Environment Variables](reference/environment.md) — `LOUPDFT_QE_*`, `LOUPDFT_PSEUDO_DIR`, `LOUPDFT_ARENA_CHECK`
