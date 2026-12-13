# C ABI Headers

`libloupdft.so` exports three `extern "C"` headers under `include/`:

- `include/loupdft.h` — Plane-wave Kohn-Sham DFT, GIPAW NMR, runtime/device pool management, and operator-level test hooks.
- `include/loupdft_gto.h` — Native GPU Gaussian-basis density fitting (DF / LDF), COSX exchange, XC grids, TenXC RPA/OS correlation, GIAO NMR, and analytic nuclear gradients.
- `include/loupdft_molecular.h` — Standalone closed-shell CHNO $\omega$B97M-D3BJ/def2-TZVPPD labeling entry point.

---

## ABI Conventions, Units & Error Handling

- **Units:** Hartree atomic units throughout — energies in `Ha`, lengths in `Bohr`, forces in `Ha/Bohr`, stresses in `Ha/Bohr³` ($\sigma_{\alpha\beta} = -\Omega^{-1}\,\partial E / \partial \varepsilon_{\alpha\beta}$), NMR shieldings in `ppm`.
- **Memory layout:**
  - `loupdft.h`: C-ordered (row-major, last index fastest); complex buffers are interleaved `(re, im)`. Lattice vectors are rows of `cell[3][3]`.
  - `loupdft_gto.h`: Matrices (`nao × nao`, `naux × naux`) and exchange factors (`nao × ncol`) are **column-major** (symmetric matrices are equivalent either way); `c2s` (`ncart × nsph`) and fitting matrices `w` (`naux × naux` or `naux_eff × naux`) are **row-major**.
- **Version macros (`loupdft.h`):** `LOUPDFT_VERSION_MAJOR` (`0`), `LOUPDFT_VERSION_MINOR` (`1`), `LOUPDFT_VERSION_PATCH` (`0`).
- **Error codes (`src/api/guard.hpp`):** Every `int`-returning function in `loupdft.h` and `loupdft_gto.h` wraps its body in an exception boundary:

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
| `ldft_release_cached_devices` | `int ldft_release_cached_devices(void)` — drains the process-wide `Device` pool (up to 8 devices / $\le 1/8$ GPU VRAM; disabled by `LOUPDFT_DEVICE_POOL=0`) and returns the number freed. |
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

**Selected named parameters (`ldft_system_set_{d,i,s}`):**

- **Build-time (must be set before `ldft_system_commit`):**
  - Real (`set_d`): `ecut` (Ha), `ecut_rho`, `arena_mb`, `gemm_emulation_work`, `paw_device_share`, `rs_projectors`, `rs_mask`, `hubbard_u:<species>`, `dipole_emaxpos` (fractional in `[0, 1)`, or negative for auto), `dipole_eopreg` (in `(0, 1)`, default `0.1`), `dipole_eamp` (Ha/Bohr, default `0.0`).
  - Integer (`set_i`): `fft1`, `fft2`, `fft3`, `nbands`, `nspin`, `nmr`, `ngpu`, `fft_batch`, `chefsi_degree`, `symmetry_all_translations`, `gemm_emulation` (`0..3`), `gemm_mantissa_bits`, `real_gamma`, `fp32_ritz`, `tail_eig`, `dual_grid`, `nmr_dual`, `fft_prune`, `fft_fused`, `fft_coop`, `sym_orbits`, `rho_real_fft`, `table_cache`, `search_metric`, `conj_reuse`, `tail_metric`, `tail_gram`, `tail_rot`, `tail_ortho`, `paw_device`, `xc_orbits`, `gpu_split_rows`, `k_window`, `direct_min`, `profile`, `dipole_correction` (`0` or `1`).
  - String (`set_s`): `xc` (`lda_pz`, `lda_pw`, `lda_pw_qe`, `pbe`, `pbe_qe`, `r2scan`), `smearing` (`none`, `gaussian`, `fermi-dirac`, `methfessel-paxton`, `marzari-vanderbilt`), `eigensolver` (`lobpcg`, `davidson`, `chefsi`), `precision` (`mixed`, `double`), `gpus` (`"0,1,..."`), `gpu_split` (`auto`, `k`, `bands`), `hubbard_projectors` (`atomic`, `ortho-atomic`), `hubbard_shell:<species>`, `dipole_emaxpos` (`"auto"`), `coulomb_truncation` (`none`, `2d`).
- **Runtime SCF / restart / XL-BOMD (may be updated before `ldft_system_scf`):**
  - Real (`set_d`): `smearing_width`, `fixed_moment`, `scf_etol`, `scf_rtol`, `mix_alpha`, `mix_alpha_mag`, `mix_kerker_q0`, `mix_diel_eps`, `mix_diel_ktf`, `mix_diel_rho0`, `eig_tol_factor`, `eig_tol_floor`, `eig_noise_ratio`, `fp32_until`, `precond_eta`, `mgga_vtau_floor`, `restart_xl_reset`, `start_mag:<species>`.
  - Integer (`set_i`): `scf_max_iter`, `final_residual`, `cuda_graphs`, `mix_history`, `mix_fcc_repeats`, `mix_tau`, `mix_ldos`, `mix_diel_local`, `direct_min_start`, `direct_min_iter`, `eig_iter`, `eig_iter_slab`, `shrink`, `precond`, `start_guess`, `restart_history`, `restart_fp32`, `restart_waves`, `restart_xl` (`3..7`), `restart_xl_steps`, `restart_xl_fp32`, `restart_xl_rmm`, `restart_xl_eig`, `restart_xl_eig_last`, `restart_xl_h_fp32`, `restart_xl_forces_fp32`, `mgga_core_tau`, `mgga_alpha_reg`, `paw_single`, `seed`, `verbose`.

### Execution, Derivatives, Warm Restarts & NMR

```c
int ldft_system_scf(ldft_system* s);
int ldft_system_forces(ldft_system* s);                                       // both forces and stress
int ldft_system_derivatives(ldft_system* s, int forces, int stress);          // either or both
int ldft_system_nmr(ldft_system* s, double q, const char* projector,          // "smooth", "step", "single"
                    double cg_tol, int time_reversal, double eig_tol);
int ldft_system_set_positions(ldft_system* s, const double* frac);            // warm restart / XL-BOMD move
int ldft_system_adopt(ldft_system* s, ldft_system* source);                   // adopt across slight cell change
int ldft_system_label_packed(ldft_system* s, int nframes, const double* frac, // packed multi-frame SCF
                             int want_forces, double* energy, double* forces,
                             int* converged, int* iterations);
const char* ldft_system_profile(ldft_system* s);                              // phase wall-time summary (profile=1)
```

### Introspection Getters

```c
int ldft_system_get_i(const ldft_system* s, const char* key, int64_t* value);
int ldft_system_get_d(const ldft_system* s, const char* key, double* value);
int ldft_system_get_array(const ldft_system* s, const char* name, int index, void* buf, int64_t bytes);
```

- **Integer keys (`get_i`):** `nk`, `ngpu`, `band_split`, `nsym`, `invariant_nsym`, `fft1`/`fft2`/`fft3`, `fft1_wave`, `nbands`, `nspin`, `npw_pad`, `ng`, `npw:<ik>`, `nspecies`, `scf_converged`, `scf_iterations`, `h_applications`, `fp32_iterations`, `repeated_steps`, `mix_resets`, `graph_replays`, `eig_iter_used`, `direct_iterations`, `scf_restarted`, `waves_extrapolated`, `xl_propagated`, `xl_accepted`, `xl_reset`, `mix_diel_local_used`, `hubbard_nmax`, `k_windows`, `cached_fft_plans`, `packed_h_applications`, `ultrasoft`, `dipole_correction`, `coulomb_2d`, `dual_grid`, `fft_prune`, `fft_fused`, `fft_coop`, `paw_single`.
- **Real keys (`get_d`):** `energy`, `e_band`, `e_one`, `e_hartree`, `e_xc`, `e_local`, `e_ewald`, `e_hubbard`, `e_dipole`, `e_paw`, `e_paw_hartree_{ae,ps}`, `e_paw_xc_{ae,ps}`, `smearing_term`, `fermi`, `fermi_up`, `fermi_down`, `dipole`, `dipole_el`, `dipole_ion`, `dipole_field`, `dipole_emaxpos_used`, `v_vac_low`, `v_vac_high`, `work_function_low`, `work_function_high`, `dipole_jump_charge`, `vacuum_slope`, `rho_err`, `rho_err_first`, `tau_err`, `scf_de`, `eig_residual`, `final_residual`, `final_orthonormality`, `magnetization`, `abs_magnetization`, `hubbard_err`, `top_occupation`, `aug_charge`, `mix_kerker_q0_used`, `mix_alpha_used`, `mix_diel_eps_used`, `volume`, `ecut_rho`, `nelec`, `arena_mb`, `arena_used_mb`, `arena_high_mb`, `gemm_emulation_work`.
- **Array names (`get_array`):** `eigenvalues`, `occupations` (`[nks][nbands]`), `rho`, `veff` (`[nspin][nfft]`), `v_elstat_planar`, `rho_planar` (`[fft3]`), `forces` and `forces_{ewald,local,core,nonlocal,hubbard,augmentation,dipole}` (`[natoms][3]`), `stress` and `stress_{kinetic,hartree,local,xc,core,nonlocal,hubbard,augmentation,ewald,dipole}` (`[3][3]`), `hubbard_ns`, `nmr_{total,bare,para,dia,para_oo,para_lq}` (`[natoms][3][3]`), `nmr_core` (`[natoms]`), `nmr_{fsum,chi_pgv,chi_vgv,shape}` (`[3][3]`), `nmr_stats` (`[12]`), `kpoints`, `kweights`, `sym_{rot,trans}`, `invariant_{rot,trans,map}`, `gpu_backend` (`uint8[16]`), `gpu_ranks` (`int64[ngpu][3]`).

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
- `c2s`: row-major Cartesian-to-spherical transform matrix (`ncart × nsph`).

### Constructors, Placement & Device Info

| Function | Purpose |
| --- | --- |
| `ldft_gto_create` | Dense DF handle on current device (`omega = 0`). |
| `ldft_gto_create_local` | Opt-in sparse local DF handle ($O(N^2)$ memory; `rdom_bohr <= 0` → 1.8 Å, `pair_cut <= 0` → `1e-10`, `lindep <= 0` → `1e-9`). |
| `ldft_gto_create_rs` | Range-separated DF handle: `omega > 0` gives $\mathrm{erf}(\omega r)/r$, `omega < 0` gives $\mathrm{erfc}(\lvert\omega\rvert r)/r$, `omega == 0` gives $1/r$. |
| `ldft_gto_create_rs_on` | Range-separated handle on explicit GPU ordinal `gpu` (`-1` = current); restores caller's device. |
| `ldft_gto_create_on` | Single-GPU handle on explicit ordinal `gpu` (`local != 0` selects sparse LDF); restores caller's device. |
| `ldft_gto_create_mgpu` | Multi-GPU full-Coulomb dense DF + distributed XC + distributed COSX handle (`gpus` comma-separated ordinals, e.g. `"0,1,2,3"`). |
| `ldft_gto_free` | Destroys a `ldft_gto` handle. |
| `ldft_gto_mgpu_backend`, `ldft_gto_rank_layout` | Queries active collective backend string and per-rank `(gpu, fitted, raw, grid, cosx)` counts. |
| `ldft_gpu_mem_info`, `ldft_gpu_mem_info_on` | Queries free and total VRAM (GiB) on the current or specified GPU ordinal. |

### Metric, DF Build & Memory/Precision Policies

| Function | Purpose |
| --- | --- |
| `ldft_gto_metric` | Computes two-center auxiliary metric $(P \mid Q)$ (`naux × naux`). |
| `ldft_gto_build_df` | Builds dense three-center factor $B = W(Q \mid \mu\nu)$ from row-major `w` (`naux × naux`). |
| `ldft_gto_build_df_compressed` | Spectrally compressed build with `w` of shape `naux_eff × naux` (`naux_eff <= naux`). |
| `ldft_gto_build_ldf` | Builds sparse local DF fit from `w` ($W^T W = M^{-1}$) and global metric `m`. |
| `ldft_gto_fit_bytes` | Queries exact stored fit bytes (`sparse_bytes`) vs dense packed `B` bytes (`dense_bytes`). |
| `ldft_gto_set_b_device_cols`, `ldft_gto_b_device_cols` | Caps device-resident columns of `B` (`-1` = all device, `0` = all pinned host; call before build). |
| `ldft_gto_set_work_host`, `ldft_gto_set_direct` | Places work caches (`BY`, GIAO `BC'`) in pinned host memory, or disables storing `B` (recomputes 3c integrals on the fly). |
| `ldft_gto_set_exchange_single` | Toggles FP32 exchange & XC density products (`on != 0`, ~`1e-7` relative). |
| `ldft_gto_set_xc_mode`, `ldft_gto_set_j_mode` | Incremental reference/delta precision modes for `ldft_gto_vxc` (`0..3`) and global direct LDF $J$ (`0..3`). |
| `ldft_gto_test_gemm` | Test hook comparing DGEMM (`mode=0`), explicit Ozaki-I slices (`mode=1`), and `gemm_f64` (`mode=2`). |

### Coulomb, Exchange, Eigensolve & COSX

- **Coulomb & Eigensolve:** `ldft_gto_coulomb`, `ldft_gto_coulomb_defer`, `ldft_gto_coulomb_take` (piggybacks host-`B` $J$ onto an exchange bus pass), `ldft_gto_eigh` (GPU generalized symmetric eigensolve $FC = SC\operatorname{diag}(w)$ via cuSOLVER/rocSOLVER `sygvd`).
- **DF Exchange:** `ldft_gto_exchange` ($K[XY^T]$), `ldft_gto_exchange_local` (localized occupied orbitals with AO domains), `ldft_gto_set_exchange_right`, `ldft_gto_exchange_right` (batched $n_{\text{set}}$ left factors with cached $B_P Y$ and optional antisymmetrization).
- **COSX (`sn-K`):** `ldft_gto_snk_set_grid` (builds grid & returns numerical overlap $S_{\text{num}}$), `ldft_gto_snk_set_q` (overlap-fitting matrix $Q = S S_{\text{num}}^{-1}$), `ldft_gto_snk_exchange`, `ldft_gto_snk_update` ($D = XY^T + YX^T$ in one quadrature), `ldft_gto_snk_set_right`, `ldft_gto_snk_exchange_right`.

### Grid XC, TenXC Correlation, GIAO NMR & Analytic Gradients

- **XC Grid:** `ldft_gto_set_grid(g, npoints, points, centres, block)`, `ldft_gto_vxc`, `ldft_gto_vxc_rs`, `ldft_gto_screened_target` (TenXC screened closed-shell target + post-SCF LR UEG shift).
  - Supported `kind` integers in `ldft_gto_vxc_rs`: `0` Slater+PW92, `1` PBE, `2`/`3` sr-PBE (with/without fitted beyond-dRPA term), `4` sr-LDA, `5`/`6` sr-HJS, `7` full r²SCAN, `8`/`9` TenXC sr-r²SCAN.
- **TenXC Correlation:**
  - `ldft_gto_rpa`: GPU Sylvester RI-dRPA (`xring_mode`: `0` dRPA, `1` +AC-SOSEX, `2` +AXK).
  - `ldft_gto_rpa_ex`: extended modes including Laplace/$\kappa$-OS-MP2, mode `5` screened LR dRPA, mode `6` signed pure-SR Laplace OS correction, plus `ozaki_slices` (`0` default, `2..9` Ozaki, `-1` in-core FP32).
  - `ldft_gto_rpa_on`: explicit multi-GPU in-core response across `gpus[nranks]` for modes `0, 3, 4, 5, 6`, returning per-rank `layout[nranks][4]` (`device, first_node, node_count, B_elem_bytes`) and `compute[nranks]` seconds.
- **GIAO NMR:** `ldft_gto_vxc_giao` (LDA/PBE antisymmetric 3-component XC term), `ldft_gto_giao_jk` (3-component GIAO $J^{(1)}$ and antisymmetrized $K^{(1)}$; incompatible with spectrally compressed DF).
- **Analytic Nuclear Gradients:** `ldft_gto_grad_jk` (requires full-range uncompressed dense DF; outputs `h_ao[3 × nao]` and `h_aux[3 × naux]`), `ldft_gto_xc_grad` (LDA/PBE orbital + moving-point + Becke-weight nuclear gradient on the GPU).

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
