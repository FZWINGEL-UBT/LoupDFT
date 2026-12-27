# C ABI Headers

`libloupdft.so` exposes a C ABI through **four** `extern "C"` headers under `include/`:

- `include/loupdft.h` (51 functions) — Plane-wave Kohn-Sham DFT, slab electrostatics, Periodic EXX / rVV10 / TenXC v4–v7.1 (`ldft_system_tenxc_v6`, `ldft_system_tenxc_v7`), GIPAW NMR, runtime/device pool management, and operator-level test hooks (`ldft_test_v7_ueg`).
- `include/loupdft_gto.h` (including [v10 common-fit operators](#v10-common-fit)) — Native GPU Gaussian-basis density fitting (DF / LDF / multi-GPU), device-resident SCF, COSX exchange, RKS/UKS/meta-GGA/VV10 XC grids, TenXC v4–v6 RPA/MP2/AC-SOSEX/AXK/THC correlation, **TenXC v7.1** (`ldft_gto_vxc*_v7`, `ldft_gto_v7_corr[_uks]`, `ldft_gto_thc_v7_corr[_uks]`, `ldft_gto_v7_nmr_response`), GIAO NMR, Dobson current-density response, GPU CPHF, analytic correlated GIAO-TenXC NMR, and analytic RKS/UKS nuclear gradients.
- `include/loupdft_solv.h` (24 functions) — GPU one-electron external-potential engine (`ext1e`), auxiliary RI far-field contractions, local Gaussian Pauli walls, implicit continuum solvation (SwIG C-PCM / COSMO / IEF-PCM / SS(V)PE and $O(N)$ ddCOSMO / ddPCM), and variational Thole-damped Polarizable Embedding (PE).
- `include/loupdft_molecular.h` (1 function) — Standalone closed-shell CHNO $\omega$B97M-D3BJ/def2-TZVPPD labeling entry point.

---

## ABI Conventions, Units & Error Handling

- **Units:** Hartree atomic units throughout — energies in `Ha`, lengths in `Bohr`, charges in elementary charge $e$, forces in `Ha/Bohr`, stresses in `Ha/Bohr³` ($\sigma_{\alpha\beta} = -\Omega^{-1}\,\partial E / \partial \varepsilon_{\alpha\beta}$), NMR shieldings in `ppm` (nuclear GIAO contractions in `ldft_gto_giao_nuclei` / `ldft_gto_cphf_nuclei` return atomic units).
- **Memory layout:**
  - `loupdft.h`: C-ordered (row-major, last index fastest); complex buffers are interleaved `(re, im)`. Lattice vectors are rows of `cell[3][3]`.
  - `loupdft_gto.h`: Matrices (`nao × nao`, `naux × naux`) and exchange factors (`nao × ncol`) are **column-major** (symmetric matrices are equivalent either way); `c2s` (`ncart × nsph`), per-$l$ blocks (`ncart(l) × (2l+1)`), fitting matrices `w` (`naux × naux` or `naux_eff × naux`), `ldft_gto_core_giao` / `ldft_gto_giao_nuclei` / `ldft_gto_mo_ov_tensor` / `ldft_gto_giao_mo_tensor`, and correlated NMR response buffers (`ldft_gto_drpa_nmr_response`, `ldft_gto_mp2_nmr_response`) are **row-major** (C-contiguous).
  - `loupdft_solv.h`: Symmetric `nao × nao` matrices are equivalent in row/col-major; antisymmetric GIAO `H1` (`3 × nao × nao`), site coordinates/dipoles/gradients (`N × 3`), and symmetric Hessians (`N × 6`, ordered `xx, xy, xz, yy, yz, zz`) are **C row-major**.
- **Version macros (`loupdft.h`):** `LOUPDFT_VERSION_MAJOR` (`0`), `LOUPDFT_VERSION_MINOR` (`1`), `LOUPDFT_VERSION_PATCH` (`0`).
- **Error codes (`src/api/guard.hpp`):** Every `int`-returning function in `loupdft.h`, `loupdft_gto.h`, and `loupdft_solv.h` wraps its body in an exception boundary:

| Return Code | Meaning | Diagnostic Retrieval |
| :---: | --- | --- |
| `0` | Success | — |
| `1` | Caught `std::exception` (validation failure, CUDA/HIP error, OOM, etc.) | `ldft_last_error()` (thread-local NUL-terminated string) |
| `2` | Unknown C++ exception | `ldft_last_error()` (`"unknown error"`) |

`ldft_molecular_label()` in `loupdft_molecular.h` instead copies its error text directly into the caller-supplied `(char* errmsg, size_t errlen)` buffer.

---

## Plane-Wave C API (`include/loupdft.h`)

### Process-Wide Runtime, Host LAPACK & Device Pool

| Function | Signature / Role |
| --- | --- |
| `ldft_version` | `const char* ldft_version(void)` — returns library version string (`"0.1.0"`). |
| `ldft_last_error` | `const char* ldft_last_error(void)` — returns thread-local error message from the last failed call. |
| `ldft_set_host_lapack` | `void ldft_set_host_lapack(const char* path)` — selects process-wide host LAPACK (`dsyevd`/`zheevd`/`potrf`/`trtri`, LP64 or ILP64 `_64_`) for small dense solves; `""` = automatic (`LOUPDFT_LAPACK`, then system names), `"none"` = keep all solves on GPU. |
| `ldft_host_lapack` | `const char* ldft_host_lapack(void)` — returns loaded host LAPACK path (`""` if none). |
| `ldft_release_cached_devices` | `int ldft_release_cached_devices(void)` — drains the process-wide `Device` pool (up to 8 devices / $\le 1/8$ GPU VRAM; disabled by `LOUPDFT_DEVICE_POOL=0`) and any cached idle NCCL/RCCL communicator group; returns the number of pooled devices freed. |
| `ldft_cached_devices` | `int ldft_cached_devices(void)` — returns count of currently pooled devices. |

### `ldft_system` Lifecycle & Setup

Opaque handle: `typedef struct ldft_system ldft_system;`

```c
ldft_system* ldft_system_new(void);
void         ldft_system_free(ldft_system* s);

int ldft_system_set_cell(ldft_system* s, const double* cell);                 // 3x3 rows (Bohr)
int ldft_system_set_basis_cell(ldft_system* s, const double* cell);           // optional constant basis cell
int ldft_system_add_species(ldft_system* s, const char* upf_path);            // 0, 1, ... in add order
int ldft_system_set_atoms(ldft_system* s, int natoms, const int* species, const double* frac);
int ldft_system_set_kpoints(ldft_system* s, int nk, const double* kfrac, const double* weights);
int ldft_system_set_kmesh(ldft_system* s, const int* n, const int* shift, int use_symmetry);

int ldft_system_set_d(ldft_system* s, const char* key, double value);
int ldft_system_set_i(ldft_system* s, const char* key, int value);
int ldft_system_set_s(ldft_system* s, const char* key, const char* value);
int ldft_system_commit(ldft_system* s);                                       // builds basis, tables, device state
```

**Named parameters (`ldft_system_set_{d,i,s}`):**

- **Build-time (must be set before `ldft_system_commit`):**
  - Real (`set_d`): `ecut` (Ha), `ecut_rho`, `arena_mb`, `gemm_emulation_work`, `paw_device_share`, `rs_projectors`, `rs_mask`, `hubbard_u:<species>`, `dipole_emaxpos` (fractional in `[0, 1)`, or negative for auto), `dipole_eopreg` (strictly in `(0, 1)`, default `0.1`), `dipole_eamp` (Ha/Bohr, default `0.0`).
  - Integer (`set_i`): `fft1`, `fft2`, `fft3`, `nbands`, `nspin`, `nmr`, `nmr_dual`, `nmr_eig` (`0` LOBPCG, `1` default local shifted subspace correction, `2` cross-rank shared first correction), `ngpu`, `fft_batch`, `chefsi_degree`, `symmetry_all_translations`, `gemm_emulation` (`0..3`), `gemm_mantissa_bits`, `real_gamma`, `fp32_ritz`, `tail_eig`, `dual_grid`, `fft_prune`, `fft_fused`, `fft_coop`, `sym_orbits`, `xc_orbits`, `rho_real_fft`, `table_cache`, `search_metric`, `conj_reuse`, `tail_metric`, `tail_gram`, `tail_rot`, `tail_ortho`, `paw_device`, `paw_device_share`, `gpu_split_rows` (`0..2`), `k_window`, `mgga_core_tau`, `mgga_alpha_reg`, `tau_gradient_form`, `dipole_correction` (`0` or `1`).
  - String (`set_s`): `xc` (`lda_pz`, `lda_pw`, `lda_pw_qe`, `pbe`, `pbe_qe`, `r2scan`), `smearing` (`none`, `gaussian`, `fermi-dirac`, `methfessel-paxton`, `marzari-vanderbilt`), `eigensolver` (`lobpcg`, `davidson`, `chefsi`), `precision` (`mixed`, `double`), `gpus` (`"0,1,..."`), `gpu_split` (`auto`, `k`, `bands`), `hubbard_projectors` (`atomic`, `ortho-atomic`), `hubbard_shell:<species>`, `dipole_emaxpos` (`"auto"`), `coulomb_truncation` (`none`, `2d`).
- **Runtime SCF / restart / XL-BOMD (may be updated before `ldft_system_scf`):**
  - Real (`set_d`): `smearing_width`, `fixed_moment`, `scf_etol`, `scf_rtol`, `mix_alpha`, `mix_alpha_mag`, `mix_kerker_q0`, `mix_metric_q1`, `mix_aux_weight`, `mix_diel_eps`, `mix_screen_tol`, `mix_diel_ktf`, `mix_diel_rho0`, `mix_diel_gap_ref`, `mix_diel_eps_max`, `eig_tol_factor`, `eig_tol_floor`, `eig_noise_ratio`, `paw_step_energy`, `precond_eta`, `fp32_eig_floor_per_ecut`, `max_top_occupation`, `fp32_until`, `fp32_mix_reset`, `mgga_vtau_floor`, `restart_xl_reset`, `start_mag:<species>`.
  - Integer (`set_i`): `scf_max_iter`, `final_residual`, `mix_stall_reset`, `cuda_graphs`, `mix_history`, `mix_screen_iter`, `mix_fcc_repeats`, `mix_tau`, `mix_ldos`, `mix_ldos_model`, `mix_diel_local`, `direct_min` (`0..2`, reserve before commit), `direct_min_start`, `direct_min_iter`, `eig_iter`, `eig_iter_slab`, `shrink` (`0..2`), `precond` (`0..2`), `start_guess` (`0..3`), `restart_history`, `restart_fp32`, `restart_waves`, `restart_xl` (`0` or `3..7`), `restart_xl_steps`, `restart_xl_fp32` (`-1..2`), `restart_xl_rmm` (`0..4`), `restart_xl_eig`, `restart_xl_eig_last`, `restart_xl_h_fp32` (`-1..1`), `restart_xl_forces_fp32` (`-1..1`), `paw_single` (`0..2`), `profile`, `seed`, `verbose`, plus process-wide tuning keys `chol_single`, `host_eig`, `host_eig_batch`, `host_eig_threads`, `rng_gpu`.

### Execution, Periodic EXX / TenXC v4–v7.1, Derivatives, Warm Restarts & NMR

```c
int ldft_system_scf(ldft_system* s);

/* Periodic exact exchange, rVV10, and Periodic TenXC (v3 / v4 / v5 / v6 / v7.1) */
int ldft_system_exx(ldft_system* s, double omega, double* values, int* counts);
int ldft_system_tenxc_base(ldft_system* s, double* values, int* counts);
int ldft_system_tenxc(ldft_system* s, int orbital_space, int ncore, int max_iter,
                      double etol, double gtol, double* values, int* counts);
int ldft_system_rvv10(ldft_system* s, double b, double c, double* energy);
int ldft_system_tenxc_v4(ldft_system* s, int orbital_space, int ncore, int max_iter,
                         double etol, double gtol, double omega, int sr_x, int sr_c,
                         double a_lr_scf, double a_sr_scf, double a_sr, double c_sr_c, double vtau_floor,
                         double vv10_scale, double vv10_b, double vv10_c,
                         int nomega, double pcut_sigma, int ddh_max_iter, double ddh_init_alpha, int flags,
                         double* values, int* counts);
int ldft_system_tenxc_v6(ldft_system* s, int orbital_space, int ncore, int max_iter,
                         double etol, double gtol, double omega, int sr_x, int sr_c,
                         double a_lr_scf, double a_sr_scf, double a_sr, double c_sr_c, double vtau_floor,
                         double vv10_scale, double vv10_b, double vv10_c,
                         int nomega, double pcut_sigma, int ddh_max_iter, double ddh_init_alpha, int flags,
                         int xring_mode, int nomega_xring, double xring_lr_tol, int rse_mode, int xring_flags,
                         int n_response_gpus, const int* response_gpus,
                         double* values, int* counts);
int ldft_system_tenxc_v7(ldft_system* s, int sex_mode, int lr_mode, int mr_mode, int rse_mode,
                         int ncore, int max_sex_iter, double etol, double gtol,
                         double omega_x, double omega_lo, double omega_hi,
                         double a_sr, double alpha_mr, double c_s, double vtau_floor,
                         int nomega, double pcut_sigma, int n_mu, int use_isdf_pi, int flags,
                         double* values, int* counts);
```

**Periodic TenXC v7.1 (`ldft_system_tenxc_v7`) option encodings:**

- `sex_mode`: `0` frozen `r2SCAN` orbitals, `1` `SEX-1shot` ($W_0 = W[\mathrm{r}^2\mathrm{SCAN}]$, default, zero outer DDH loop), `2` iterated `SEX-SCF`.
- `lr_mode`: `0` `dRPA`, `1` Bloch-ISDF `Full-PGG` (default), `2` exact-FFT `PGG+UEG(c_s=1.0)`, `3` `Iso-PGG` (uniform `nspin=1/2` neutral-$X(i\omega)$ $\max(x, 0)$ floor and $q=0$ $P_\perp$ projection).
- `mr_mode`: `0` none (pure LR-only, default), `1` zero-$\sigma^2$ Periodic `MR-OS-Ring` (unresummed $\sigma^2=4.0$ MP2 is intentionally excluded).
- `rse_mode`: `1` exact resummed metallic `rSE(∞)` (default), `2` semicanonical PT2.
- `flags` bitmask: bit `0` = `include_head_wings`, bit `1` = `include_exx_velocity`, bit `2` = `include_exx_quadrupole`.
- Outputs: `values[34]` (energy terms, `gap_r2scan`/`gap_sex_1shot`/`gap`, `eps_inf_rpa`/`eps_inf_px`, `omega_p2`, `w_lr_00_ratio`, `e_x_lr_quad`, `k_tf2`, `mag_sex`) and `counts[10]` (`sex_iterations, nk, nbands, nspin, ncore, nq, ng_lr_max, nomega, n_mu, flags_used`).

```c
/* Forces, stress & crystal GIPAW NMR */
int ldft_system_forces(ldft_system* s);                                       // both forces and stress
int ldft_system_derivatives(ldft_system* s, int forces, int stress);          // either or both
int ldft_system_nmr(ldft_system* s, double q, const char* projector,          // "smooth", "step", "single"
                    double cg_tol, int time_reversal, double eig_tol);

/* Warm restarts, cell adoption, packed multi-frame labeling & profiling */
int ldft_system_set_positions(ldft_system* s, const double* frac);
int ldft_system_adopt(ldft_system* s, ldft_system* source);
int ldft_system_label_packed(ldft_system* s, int nframes, const double* frac,
                             int want_forces, double* energy, double* forces,
                             int* converged, int* iterations);
const char* ldft_system_profile(ldft_system* s);                              // phase wall-time summary (profile=1)
```

**Periodic TenXC v4/v5 (`ldft_system_tenxc_v4`) option encodings:**

- `orbital_space`: `0` full plane-wave GKS (rank-revealing ACE + LOBPCG), `1` band-space GKS, `2` frozen parent orbitals + semi-canonical rSE.
- `sr_x`: `0` legacy HJS ratio, `1` exact-constraint ITYH SR-r²SCAN exchange.
- `sr_c`: `0` `sr_r2scan_drpa` (default in `System.tenxc_v5()`), `1` `sr_pbe_drpa`.
- `a_lr_scf`: $\ge 0$ fixed LR EXX fraction in SCF; `-1.0` auto DDH ($1/\varepsilon_\infty$, auto `0` for metals); `-2.0` global DDH ($a_{\text{sr}} = a_{\text{lr}} = 1/\varepsilon_\infty$).
- `ddh_init_alpha`: $< 0$ auto iter-0 dielectric probe ($\le -1.5$ enables false-metal escape); $\ge 0$ explicit seed $\alpha \in [0, 1]$.
- `flags` bitmask: bit `0` = `include_head_wings`, bit `1` = `include_exx_velocity`, bit `2` = `include_exx_quadrupole`, bit `3` = `ddh_escape_false_metal`.
- Outputs: `values[27]` (Ha/cell energy decomposition, gap, convergence, $\varepsilon_{\infty,x/y/z}$, $\omega_{p,x/y/z}^2$, `a_lr_scf_used`, `e_x_lr_quad`) and `counts[8]` (`iterations, nk, nbands, nspin, ncore, nq, ng_lr_max, nomega`).

### Introspection Getters

```c
int ldft_system_get_i(const ldft_system* s, const char* key, int64_t* value);
int ldft_system_get_d(const ldft_system* s, const char* key, double* value);
int ldft_system_get_array(const ldft_system* s, const char* name, int index, void* buf, int64_t bytes);
```

- **Integer keys (`get_i`):** `nk`, `ngpu`, `band_split`, `nsym`, `invariant_nsym`, `hubbard_nmax`, `fft1`/`fft2`/`fft3`, `fft1_wave`, `fft_batch`, `natoms`, `nbands`, `nspin`, `nproj`, `nmax`, `npw_pad`, `solver_npw_pad`, `npw_max`, `ng`, `nspecies`, `npw:<ik>`, `mesh:<sp>`, `nbeta:<sp>`, `msh:<sp>`, `kkbeta:<sp>`, `beta_l:<sp>:<ib>`, `scf_converged`, `scf_iterations`, `h_applications`, `fp32_iterations`, `repeated_steps`, `mix_resets`, `graph_replays`, `eig_iter_used`, `rs_points`, `projector_columns`, `direct_iterations`, `start_guess`, `scf_restarted`, `waves_extrapolated`, `xl_propagated`, `xl_accepted`, `xl_reset`, `mix_diel_local_used`, `k_windows`, `cached_fft_plans`, `packed_h_applications`, `ultrasoft`, `dipole_correction`, `coulomb_2d`, `real_gamma`, `dual_grid`, `fft_prune`, `fft_fused`, `fft_coop`, `sym_orbits`, `xc_orbits`, `rho_real_fft`, `paw_single`.
- **Real keys (`get_d`):** `energy`, `e_band`, `e_one`, `e_hartree`, `e_xc`, `e_local`, `e_ewald`, `e_hubbard`, `e_dipole`, `e_paw`, `e_paw_hartree_{ae,ps}`, `e_paw_xc_{ae,ps}`, `smearing_term`, `fermi`, `fermi_up`, `fermi_down`, `dipole`, `dipole_el`, `dipole_ion`, `dipole_field`, `dipole_emaxpos_used`, `v_vac_low`, `v_vac_high`, `work_function_low`, `work_function_high`, `dipole_jump_charge`, `vacuum_slope`, `rho_err`, `rho_err_first`, `tau_err`, `scf_de`, `eig_residual`, `final_residual`, `final_orthonormality`, `magnetization`, `abs_magnetization`, `hubbard_err`, `top_occupation`, `aug_charge`, `move_a`, `move_b`, `paw_device_share`, `mix_kerker_q0_used`, `mix_alpha_used`, `mix_diel_eps_used`, `volume`, `ecut_rho`, `nelec`, `arena_mb`, `arena_used_mb`, `arena_high_mb`, `gemm_emulation_work`, `zval:<sp>`, `vloc_g0:<sp>`.
- **Array names (`get_array`):** `eigenvalues`, `occupations` (`[nks][nbands]`), `energy_history`, `psi` (`[nks][nbands][npw_pad]`, complex, `real_gamma=0`), `rho`, `veff`, `tau`, `vtau` (`[nspin][nfft]`), `v_elstat_planar`, `rho_planar` (`[fft3]`), `forces` and `forces_{ewald,local,core,nonlocal,hubbard,augmentation,dipole}` (`[natoms][3]`), `stress` and `stress_{kinetic,hartree,local,xc,core,nonlocal,hubbard,augmentation,ewald,dipole}` (`[3][3]`), `hubbard_ns`, `nmr_{total,bare,para,dia,para_oo,para_lq}` (`[natoms][3][3]`), `nmr_core` (`[natoms]`), `nmr_{fsum,chi_pgv,chi_vgv,shape}` (`[3][3]`), `nmr_work` (`int64[ngpu][2]`), `nmr_eig_work` (`int64[ngpu][2]`), `nmr_stats` (`[12]`), `kpoints`, `kweights`, `sym_{rot,trans}`, `invariant_{rot,trans,map}`, `gpu_backend` (`uint8[16]`), `gpu_ranks` (`int64[ngpu][3]`), plus low-level basis/species inspection arrays (`rho_miller`, `rho_q2`, `sphere_miller`, `sphere_q2`, `d_fft_index`, `d_kin`, `d_kpg`, `d_rho_index`, `d_rho_g`, `nl_table`, `nl_dmat`, `vloc_g`, `rho_core_g`, `rho_atom_g`, `rho_core_r`, `sp_{r,rab,vloc,rho_atom,rho_core,dij}`, `sp_rbeta:<ib>`).

### Operator-Level Test Hooks (`loupdft.h`)

!!! note "Internal verification interface"
    The functions below exist to gate individual operators in `tests/` (see [Oracle Verification](../verification.md)) and are not guaranteed to remain ABI-stable across versions.

- `ldft_system_test_op(s, op, in, in_bytes, out, out_bytes)` — runs named operator tests on a committed system (see `src/api/system_ops.cu`).
- `ldft_test_fft3d`, `ldft_test_reduce_dot`, `ldft_test_orthonormalize`, `ldft_test_special`, `ldft_test_special6`, `ldft_test_occupations`, `ldft_test_gaunt`, `ldft_test_table_eval`, `ldft_test_ewald`, `ldft_test_ewald_2d`, `ldft_test_xc_points`, `ldft_test_xc_points_unpolarised`, `ldft_test_xc_points_tau`.

---

## Native Molecular GTO C API (`include/loupdft_gto.h`)

Opaque handle: `typedef struct ldft_gto ldft_gto;`

**Shell descriptor format:** Orbital and auxiliary shells are passed as flat arrays:

- `shell_int[3 * nshell]`: `[l, nprim, prim_offset]` per shell.
- `shell_dbl[4 * nshell]`: `[x, y, z, fac]` per shell (Cartesian center in Bohr, contraction normalization factor).
- `exps`, `coefs`: primitive exponents and radially normalized contraction coefficients.
- `c2s`: row-major Cartesian-to-spherical transform matrix (`ncart × nsph`), or compact concatenated per-$l$ blocks (`ncart(l) × (2l+1)`, `NULL` for Cartesian identity) via `ldft_gto_create_blocks`.

### Constructors, Placement & Device Info

| Function | Purpose |
| --- | --- |
| `ldft_gto_create_blocks` | Unified constructor accepting compact per-$l$ `c2s` blocks (or `NULL` Cartesian identity), GPU list `gpus`, `omega`, and `local` flags (single-device only for `omega != 0` or `local != 0`). |
| `ldft_gto_create` | Dense DF handle on current device (`omega = 0`). |
| `ldft_gto_create_local` | Opt-in sparse local DF handle ($O(N^2)$ memory; `rdom_bohr <= 0` → 1.8 Å, `pair_cut <= 0` → `1e-10`, `lindep <= 0` → `1e-9`). |
| `ldft_gto_create_rs` | Range-separated DF handle: `omega > 0` gives $\mathrm{erf}(\omega r)/r$, `omega < 0` gives $\mathrm{erfc}(\lvert\omega\rvert r)/r$, `omega == 0` gives $1/r$. |
| `ldft_gto_create_rs_on` | Range-separated handle on explicit GPU ordinal `gpu` (`-1` = current); restores caller's device. |
| `ldft_gto_create_on` | Single-GPU handle on explicit ordinal `gpu` (`local != 0` selects sparse LDF); restores caller's device. |
| `ldft_gto_create_mgpu` | Multi-GPU full-Coulomb dense DF + distributed XC + distributed COSX handle (`gpus` comma-separated ordinals, e.g. `"0,1,2,3"`). Overlaps NCCL/RCCL communicator setup with the metric build. |
| `ldft_gto_free` | Destroys a `ldft_gto` handle. |
| `ldft_gto_mgpu_backend`, `ldft_gto_rank_layout` | Queries active collective backend string and per-rank `(gpu, fitted, raw, grid, cosx)` counts. |
| `ldft_gpu_mem_info`, `ldft_gpu_mem_info_on` | Queries free and total VRAM (GiB) on the current or specified GPU ordinal. |

### Metric, Cholesky / DF Build & Memory/Precision Policies

| Function | Purpose |
| --- | --- |
| `ldft_gto_metric` | Computes two-center auxiliary metric $(P \mid Q)$ (`naux × naux`). |
| `ldft_gto_metric_cholesky` | Computes metric `out` and attempts device Cholesky inversion; sets `accepted=1` and writes row-major inverse lower factor `w` when pivots pass `lindep`. |
| `ldft_gto_build_cholesky` | Builds dense $B$ directly from the device inverse Cholesky factor (`out` may be `NULL` to skip metric download; if `accepted=0`, fall back to spectral `ldft_gto_build_df`). |
| `ldft_gto_build_cholesky_giao` | Distributed shielding variant of `ldft_gto_build_cholesky`; sets `prepared=1` if all cards retained Cartesian dipole caches for the first magnetic $J/K$ contraction. |
| `ldft_gto_build_cholesky_core` | Distributed point-charge shielding variant that overlaps evaluating the 8 `ldft_gto_core_giao` matrices with metric factorization (`prepared` nullable). |
| `ldft_gto_build_df` | Builds dense three-center factor $B = W(Q \mid \mu\nu)$ from row-major `w` (`naux × naux`). |
| `ldft_gto_build_df_compressed` | Spectrally compressed build with `w` of shape `naux_eff × naux` (`naux_eff <= naux`). |
| `ldft_gto_build_ldf` | Builds sparse local DF fit from `w` ($W^T W = M^{-1}$) and global metric `m`. |
| `ldft_gto_fit_bytes` | Queries exact stored fit bytes (`sparse_bytes`) vs dense packed `B` bytes (`dense_bytes`). |
| `ldft_gto_set_b_device_cols`, `ldft_gto_b_device_cols` | Caps device-resident columns of `B` (`-1` = all device, `0` = all pinned host; call before build). |
| `ldft_gto_set_work_host`, `ldft_gto_set_direct` | Places work caches (`BY`, GIAO `BC'`) in pinned host memory, or disables storing `B` (recomputes 3c integrals on the fly). |
| `ldft_gto_set_exchange_single` | Toggles FP32 exchange & XC density products (`on != 0`, ~`1e-7` relative). |
| `ldft_gto_set_xc_mode`, `ldft_gto_set_j_mode` | Incremental reference/delta precision modes for `ldft_gto_vxc` (`0..3`) and global direct LDF $J$ (`0..3`). |
| `ldft_gto_test_gemm` | Test hook comparing DGEMM (`mode=0`), explicit Ozaki-I slices (`mode=1`), and `gemm_f64` (`mode=2`). |

### Coulomb, Exchange, Eigensolve, Resident SCF & COSX

- **Coulomb & Auxiliary Fit Coefficients:** `ldft_gto_coulomb`, `ldft_gto_coulomb_defer`, `ldft_gto_coulomb_take` (piggybacks host-`B` $J$ onto an exchange bus pass), `ldft_gto_fit_coeffs` (raw spherical fit vector $c_{\text{raw}} = M^{-1}(P \mid D)$, single-GPU uncompressed DF), `ldft_gto_aux_j_from_coeffs` (reconstructs $J_{\mu\nu} = \sum_P (\mu\nu \mid P) c_{\text{raw}}[P]$ for far-field solvation/embedding).
- **Eigensolve & Device-Resident RKS SCF:**
  - `ldft_gto_eigh`: GPU generalized symmetric eigensolve $FC = SC\operatorname{diag}(w)$ via cuSOLVER/rocSOLVER `sygvd`.
  - `ldft_gto_scf_residual`: Multi-GPU rank-zero commutator $FDS - SDF$ ($D = 2 C_o C_o^T$).
  - `ldft_gto_scf_begin`, `ldft_gto_scf_evaluate`, `ldft_gto_scf_advance`, `ldft_gto_scf_end`: In-core device-resident RKS loop keeping Fock/density/DIIS history and orbital diagonalizations on GPU (supports `xc = -1..11`, coarse-to-fine grid switch, TF32 coarse predictors, incremental FP32 updates, and guarded occupied-subspace recycling; zero AO matrices cross the host boundary between `begin` and `end`).
- **DF Exchange:** `ldft_gto_exchange` ($K[XY^T]$), `ldft_gto_exchange_local` (localized occupied orbitals with AO domains), `ldft_gto_set_exchange_right`, `ldft_gto_exchange_right` (batched $n_{\text{set}}$ left factors with cached $B_P Y$ and optional antisymmetrization), `ldft_gto_exchange_delta` (incremental $K(X,Y) + K(X,Y)^T + K(X,X)$ for cached $Y$, FP32 products accumulated in FP64).
- **COSX (`sn-K`):** `ldft_gto_snk_set_grid` (builds grid & returns numerical overlap $S_{\text{num}}$), `ldft_gto_snk_set_q` (overlap-fitting matrix $Q = S S_{\text{num}}^{-1}$), `ldft_gto_snk_exchange`, `ldft_gto_snk_update` ($D = XY^T + YX^T$ in one quadrature), `ldft_gto_snk_set_right`, `ldft_gto_snk_exchange_right`.

### TenXC v10 common fit { #v10-common-fit }

These are single-device operators, not a second high-level shielding API. The [Python driver](api.md#tenxc-v10-options) controls SCF, response and lifetime. See [`loupdft_gto.h`](https://github.com/FZWINGEL-UBT/LoupDFT/blob/main/include/loupdft_gto.h) for argument layouts.

- `ldft_gto_build_window` rotates the fitting matrix before building the Coulomb fit. `ldft_gto_window_view` creates an exchange-only view. The immutable Coulomb pack remains alive until **both** handles are released. Do not rebuild a window source in place; create a fresh fit.
- `ldft_gto_window_fields` leases London fields for one magnetic response. Release a successful lease with `no=0`. `ldft_gto_window_response` prepares the correction cache for the given occupied and virtual orbitals; release it with `no=0` as well. `ldft_gto_window_product` applies cached corrections, not the final FP64 convergence test.
- `ldft_gto_fxc_project_v10` and `ldft_gto_v10_nmr_projected` provide projected XC and correlation response actions for the restricted model.
- `ldft_gto_set_nmr_fast_opts(g, f32_int3c, f32_giao_xc, v_rank_thr)` configures per-fit FP32 3-center Coulomb/GIAO Rys integrals, FP32 `vxc_giao`/`fxc_giao` SGEMMs, and `V_lo`/`V_hi` rank reduction with an eigenvalue cutoff (`v_rank_thr`) without global environment variables.

### XC Grids, UKS XC, VV10 & TenXC Correlation

- **XC Grid Setup & GPU Becke Weights:** `ldft_gto_set_grid`, `ldft_gto_grid_order` (precomputes spatial rank/block point permutation on host), `ldft_gto_set_grid_ordered` (activates pre-ordered grid), `ldft_gto_grid_weights` (computes original Becke quadrature weights on GPU for up to 128 atoms).
- **XC & Nonlocal VV10 Evaluation:** `ldft_gto_vxc` (LDA/PBE closed-shell), `ldft_gto_vxc_rs` (closed-shell general RS/meta-GGA), `ldft_gto_vxc_uks` (spin-polarized LDA/PBE), `ldft_gto_vxc_uks_rs` (spin-polarized general RS/meta-GGA with dual-spin stacked GEMMs), `ldft_gto_vv10` (GPU nonlocal VV10 van der Waals correlation potential & energy, Vydrov & Van Voorhis 2010), `ldft_gto_screened_target` (TenXC screened closed-shell target + post-SCF LR UEG shift).
  - Supported `kind` integers across `ldft_gto_vxc_rs`, `ldft_gto_vxc_uks_rs`, `ldft_gto_vxc_giao*`, `ldft_gto_fxc_*`, and `ldft_gto_scf_begin` (`src/operators/gto_grid.hpp`): `0` Slater+PW92 (`kGtoLda`), `1` PBE (`kGtoPbe`), `2`/`3` CHG sr-PBE (`kGtoSrPbeDrpa`/`kGtoSrPbe`), `4` sr-LDA (`kGtoSrLda`), `5`/`6` HJS sr-$\omega$PBE (`kGtoSrHjsDrpa`/`kGtoSrHjs`), `7` full r²SCAN (`kGtoR2Scan`), `8`/`9` TenXC v3 sr-r²SCAN (`kGtoSrR2ScanDrpa`/`kGtoSrR2Scan`), `10`/`11` TenXC v4 exact ITYH sr-r²SCAN (`kGtoSrR2ScanItyhDrpa`/`kGtoSrR2ScanItyh`). For each `Drpa`/pure pair, the even `Drpa` kind adds the UEG-fitted beyond-dRPA short-range correlation term.
- **TenXC Correlation:**
  - `ldft_gto_rpa`: GPU Sylvester RI-dRPA (`xring_mode`: `0` dRPA, `1` +AC-SOSEX, `2` +AXK).
  - `ldft_gto_rpa_ex`: Extended closed-shell modes `0..8`: frequency/Laplace/$\kappa$-OS-MP2 (`3`, `4`), screened LR dRPA (`5`), signed pure-SR Laplace OS correction (`6`), exact canonical closed-shell RI-MP2 (`7`, OS + SS with $\kappa = \text{omegas}[0] \ge 0$), and fused RI-dRPA + canonical $\kappa$-OS/SS RI-MP2 reusing a single $B_{P,ia}$ transform (`8`), plus `ozaki_slices` (`0` default, `2..9` Ozaki, `-1` in-core FP32).
  - `ldft_gto_rpa_uks`: Spin-polarized open-shell GPU Sylvester RI-dRPA (`0`), UKS AC-SOSEX (`1`), UKS AXK (`2`), exact canonical UKS OS+SS RI-MP2 (`7`), and fused UKS RI-dRPA + canonical $\kappa$-OS/SS RI-MP2 (`8`); supports $n_{\text{occ},\beta} = 0$.
  - `ldft_gto_rpa_on`: Explicit multi-GPU in-core response across `gpus[nranks]` for modes `0, 3, 4, 5, 6`, returning per-rank `layout[nranks][4]` (`device, first_node, node_count, B_elem_bytes`) and `compute[nranks]` seconds.
  - **TenXC v6 AO-LS-THC & TenXC v7.1 (`include/loupdft_gto.h`):** `ldft_gto_thc_*` (OV-BOMP AO-LS-THC factorizations and $O(N^3)/O(N^4)$ correlation), `ldft_gto_vxc*_v7` / `ldft_gto_fxc_*_v7` / `ldft_gto_xc_grad*_v7` (exact 3D-UEG-matched `v7-diff`, zero-$\sigma^2$ `MR-OS-Ring` via `omega_c_hi < 0`, and pure LR via `omega_c_hi == 0`), `ldft_gto_v7_corr[_uks]` & `ldft_gto_thc_v7_corr[_uks]` (RI & THC `LR-ph-Dyson` + `OS-MP2_diff` or `MR-OS-Ring` via `sigma2 < 0`), and `ldft_gto_v7_nmr_response` (fused 2-index GPU GIAO NMR & Tier-2 nuclear gradient response).

### Molecular GIAO NMR, Dobson Current Response, GPU CPHF & Correlated GIAO-TenXC NMR

- **GIAO XC & Dobson Current-Density Response:**
  - `ldft_gto_vxc_giao` ($\omega=0$, closed-shell), `ldft_gto_vxc_giao_rs` ($\omega \ge 0$, all `kind` `0..11`), `ldft_gto_vxc_giao_uks` ($\omega=0$, spin-polarized), `ldft_gto_vxc_giao_uks_rs` ($\omega \ge 0$, spin-polarized, all `kind` `0..11`).
  - `ldft_gto_vxc_giao_current_rhs`, `ldft_gto_vxc_giao_current_rhs_uks`: Dobson (1993) / Maximoff-Scuseria (2004) / Holzer-Franzke (2022) c-mGGA paramagnetic current-density GIAO RHS (caches grid weights $w v_\tau / \rho$).
  - `ldft_gto_vxc_current_kernel`: Dobson paramagnetic current-density CPHF kernel $V_{\text{curr}}[j_p[D^{(1)}]]$ reusing cached weights (`spin`: `0` RKS, `1` UKS $\alpha$, `2` UKS $\beta$).
- **One-Electron GIAO, Nuclear Shielding & GIAO J/K:**
  - `ldft_gto_core_giao`: GPU point-charge one-electron matrices (`out[8, nao, nao]`: $S$, $H_{\text{core}}$, $S^{(1)}_{x,y,z}$, $H^{(1)}_{x,y,z}$; orbital $l \le 3$).
  - `ldft_gto_giao_nuclei`: GPU nuclear diamagnetic and paramagnetic shielding contraction (`out[natm, 2, 3, 3]` a.u., point or Gaussian-smeared nuclear probes via `zeta`).
  - `ldft_gto_giao_jk`: 3-component GIAO $J^{(1)}$ and antisymmetrized $K^{(1)}$ (supports $\omega > 0$ and spectrally compressed stored DF).
  - `ldft_gto_giao_jk_ext`: Extended GIAO $J^{(1)}/K^{(1)}$ accepting an optional raw-auxiliary far-field shift `c_ext_far` for exact gauge-invariant solvation/embedding (`vj`, `vk`, `co`, `d` nullable).
  - `ldft_gto_giao_jk_cache`: Evaluates GIAO $J^{(1)}/K^{(1)}$ while caching $B C_o$ for subsequent CPHF exchange (in-core uncompressed DF).
- **Projected GIAO & Device CPHF:**
  - `ldft_gto_vxc_giao_project`, `ldft_gto_giao_jk_project`, `ldft_gto_exchange_right_project`, `ldft_gto_giao_occupied`: In-core projected magnetic contractions returning `nao × nocc` blocks directly (avoiding full `nao × nao` reductions/downloads).
  - `ldft_gto_cphf`: Device 3-field CPHF conjugate-gradient solve (with optional TF32 predictor + FP64 residual replacement on Ampere+ GPUs, DF or COSX exchange).
  - `ldft_gto_cphf_nuclei`: Fused device CPHF solve followed directly by `ldft_gto_giao_nuclei` on GPU without downloading `u`, returning optional `timings[2]` (`response_dm`, `nuclei`).
- **Correlated GIAO-TenXC NMR & Fused $f_{xc}$ Linear Response:**
  - `ldft_gto_mo_ov_tensor`, `ldft_gto_giao_mo_tensor`: GPU 3-index MO-transformed DF tensor $B_{R,lr}$ and its AO-GIAO magnetic derivative $G^x_{R,lr}$ (`(nL, nR, naux_eff)` and `(3, nL, nR, naux_eff)` C-order).
  - `ldft_gto_drpa_nmr_response`, `ldft_gto_mp2_nmr_response`: GPU analytic ground-state and first-order magnetic correlated response densities ($P^{(0/1)}_{oo}$, $P^{(0/1)}_{vv}$, $\Gamma^{(0/1)}$) for RI-dRPA and SCS-RI-MP2.
  - `ldft_gto_giao_k_mat`: Single-pass exact FP64 GIAO exchange $K^{(1),x}[M]$ for a general symmetric AO matrix $M$.
  - `ldft_gto_gamma_lagrangian_nmr`: AO-contracted GPU 3-index correlated NMR Lagrangian ($L^\Gamma_{aI}$, $L^\Gamma_{ic}$ at 0th and 1st order) avoiding $O(N_{\text{aux}} N_v^2)$ storage.
  - `ldft_gto_fxc_set_ref`, `ldft_gto_fxc_apply`, `ldft_gto_fxc_giao`: Fused single-pass GPU $f_{xc}$ linear response and GIAO $f_{xc}$ contraction reusing cached reference densities and AO values on the grid (all `kind` `0..11`).

### Analytic Nuclear Gradients

- `ldft_gto_grad_jk`, `ldft_gto_grad_jk_uks`: Closed-shell and spin-polarized nuclear gradients of fitted $E_J - \frac{\text{hyb}}{4}\operatorname{tr}(DK)$ (or $-\frac{\text{hyb}}{2}[\operatorname{tr}(D_\alpha K_\alpha) + \operatorname{tr}(D_\beta K_\beta)]$); requires full-range uncompressed dense DF and outputs `h_ao[3 × nao]` and `h_aux[3 × naux]`.
- `ldft_gto_xc_grad`, `ldft_gto_xc_grad_uks`: Closed-shell and spin-polarized GPU nuclear gradients of LDA/PBE $E_{xc}$ (orbital, moving-point, and Becke-weight derivatives).

---

## Solvation, External-Potential & Embedding C API (`include/loupdft_solv.h`)

Opaque handle: `typedef struct ldft_solv ldft_solv;`

`loupdft_solv.h` provides a self-contained GPU engine (acquiring a pooled `Device`, default 256 MiB arena) shared by `loupdft.solvation` and `loupdft.qmml`. See [Solvation & QM/MACE Sources](../PAPER_SOURCES_SOLVATION.md) for governing equations and sign conventions.

### Lifecycle

- `ldft_solv_create`: Initializes orbital shells (and optional auxiliary shells when `nauxshell > 0`), `shell_atom` map, optional `ao_centers` (`nao × 3`, required for ddCOSMO GIAO), and arena budget (`arena_mib <= 0` → `256 MiB`).
- `ldft_solv_free`: Releases device buffers and returns the pooled `Device`.

### Layer 1: GPU 1e External Potential, Auxiliary RI Contractions & Pauli Wall

| Function | Role |
| --- | --- |
| `ldft_solv_ext_vmat` | Evaluates Gaussian-smeared (or bare `zeta == 0`) external monopole + dipole potential matrix $V_{\text{ext},\mu\nu}$ (`nao × nao`). |
| `ldft_solv_ext_phi_field` | Evaluates electronic potential $\phi$, electric field $\mathbf{E} = -\nabla\phi$, and symmetric 6-component Hessian $\partial_i\partial_j\phi$ at external sites (each output nullable). |
| `ldft_solv_ext_giao_h1` | Evaluates antisymmetric GIAO derivative $V_{\text{ext},x,\mu\nu}^{(1,B)} = +\frac{1}{2}[(\mathbf{R}_\mu - \mathbf{R}_\nu) \times \langle\mu\vert\mathbf{r} V_{\text{ext}}\vert\nu\rangle]_x$ (`3 × nao × nao`, C row-major). |
| `ldft_solv_ext_grad_qm` | Exact QM-atom Pulay nuclear gradient $\partial_{\mathbf{R}_I}\operatorname{tr}[D V_{\text{ext}}]$ (`natm × 3`). |
| `ldft_solv_aux_v_from_sites` | Single-center auxiliary Gaussian contraction $v_{\text{aux}}[P]$ for charge-constrained far-field RI embedding. |
| `ldft_solv_aux_phi_field` | Evaluates auxiliary-fitted density potential, field, and Hessian at external sites from `c_aux[naux]`. |
| `ldft_solv_aux_grad_qm` | Exact QM auxiliary-center nuclear gradient of $-\sum_P c_{\text{aux}}[P] v_{\text{aux}}[P]$ (`natm × 3`). |
| `ldft_solv_pauli_vmat_giao` | Local multiplicative Gaussian Pauli repulsive wall $V_{\text{pauli}}(\mathbf{r}) = \sum_a A_a e^{-\beta_a \lvert\mathbf{r} - \mathbf{R}_a\rvert^2}$ and/or its GIAO derivative `h1_out` (either nullable). |
| `ldft_solv_pauli_grad` | Exact QM (`natm × 3`) and MM (`nsites × 3`) nuclear gradients of $\operatorname{tr}[D V_{\text{pauli}}]$ (either nullable). |

### Layer 3: SwIG PCM / SMD, $O(N)$ ddCOSMO / ddPCM & Thole Polarizable Embedding

| Domain | Functions | Role |
| --- | --- | --- |
| **SwIG PCM / SMD** | `ldft_solv_pcm_setup`, `ldft_solv_pcm_solve`, `ldft_solv_pcm_giao_h1`, `ldft_solv_pcm_grad`, `ldft_solv_pcm_get_state` | Smooth Gaussian surface-charge cavity (`method`: `0` C-PCM, `1` COSMO, `2` IEF-PCM, `3` SS(V)PE; `swig_mode`: `0` SwIG, `1` ISWIG), matrix-free GPU PCG/GMRES solve, gauge-invariant GIAO $V_{\text{PCM}}^{(1,B)}$, variational adjoint analytical nuclear gradients, and optional readout of `(q_sym, coords, area, phi)`. |
| **$O(N)$ ddCOSMO / ddPCM** | `ldft_solv_ddcosmo_setup`, `ldft_solv_ddcosmo_set_grid`, `ldft_solv_ddcosmo_solve`, `ldft_solv_ddcosmo_giao_h1`, `ldft_solv_ddcosmo_grad` | Overlapping-sphere real spherical harmonic domain decomposition (`lmax`, switching width `eta`, `is_ddpcm` for exact finite-$\varepsilon$ ddPCM), quadrature grid binding, linear-scaling GPU solve, GIAO $H^{(1)}$, and adjoint nuclear gradients. |
| **Thole Polarizable Embedding** | `ldft_solv_pe_setup`, `ldft_solv_pe_solve`, `ldft_solv_pe_grad` | Variational Thole-damped induced dipoles (`aniso=0` isotropic or `aniso!=0` 6-component symmetric polarizability tensor, `thole_a`, intramolecular exclusion groups `mol_ids`, `damp_perm`), GPU matrix-free CG solve for $E_{\text{ind}}$ and $\boldsymbol{\mu}_{\text{ind}}$, and exact analytical MM gradients from `(e_qm, hess_qm)`. |

---

## Standalone Molecular Labeling Header (`include/loupdft_molecular.h`)

```c
int ldft_molecular_label(int nat, const int* z, const double* xyz, int charge, int radial_order,
                         double* energy, double* forces, int* iterations,
                         char* errmsg, size_t errlen);
```

Evaluates isolated closed-shell **$\omega$B97M-D3BJ / def2-TZVPPD** (restricted to H, C, N, O). `xyz` is `nat × 3` in Bohr; pass `forces` (`nat × 3` in Ha/Bohr) or `NULL` for energy only. Returns `0` on success; on failure returns non-zero and writes a NUL-terminated error description into `errmsg` (up to `errlen` bytes). Wrapped in Python by `loupdft.native_molecular.MolecularDFT`.

---

## See Also

- [Python API](api.md) — Python wrappers over these headers
- [Architecture](../architecture.md) — L0–L5 C++/CUDA layer design
- [Environment Variables](environment.md) — runtime overrides read by `libloupdft.so`
- [Solvation & QM/MACE Sources](../PAPER_SOURCES_SOLVATION.md) — working equations and citations for `loupdft_solv.h`
