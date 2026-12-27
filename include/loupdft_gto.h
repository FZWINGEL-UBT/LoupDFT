/* Native Gaussian-basis engine (PLAN.md section 14): density fitting, J and K on the GPU.
 *
 * Shells as flat arrays: ints [l, nprim, prim offset] and doubles [x, y, z, fac] per shell (Bohr), primitive
 * exponents and coefficients (radial normalisation included), the Cartesian-to-spherical matrix
 * (ncart x nsph, row-major). Matrices nao x nao, column-major (symmetric ones either way); exchange factors
 * X, Y nao x ncol column-major. Returns 0 or an error code (ldft_last_error). */
#ifndef LOUPDFT_GTO_H
#define LOUPDFT_GTO_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ldft_gto ldft_gto;

/* As for the dense-transform constructors below, but pass a concatenation of
 * row-major ncart(l) x (2l+1) blocks for l=0 through the highest l, including
 * unused intermediate l. Pass NULL for a Cartesian identity on either basis.
 * gpus: empty/current, a single ordinal or a list as for create_mgpu.
 * Only single-device fits support range separation or local fitting. */
int ldft_gto_create_blocks(int nshell, const int* si, const double* sd, const double* e, const double* c,
                           const double* blocks, int nao, int nauxshell, const int* ai, const double* ad,
                           const double* ae, const double* ac, const double* aux_blocks, int naux,
                           const char* gpus, double arena_gib, double omega, int local, double rdom_bohr,
                           double pair_cut, double lindep, ldft_gto** out);

int ldft_gto_create(int nshell, const int* shell_int, const double* shell_dbl, const double* exps,
                    const double* coefs, const double* c2s, int nao, int nauxshell, const int* aux_int,
                    const double* aux_dbl, const double* aux_exps, const double* aux_coefs, const double* aux_c2s,
                    int naux, double arena_gib, ldft_gto** out);
/* Opt-in local density fitting (sparse 3c tensor, O(N^2) memory): rdom_bohr <= 0 uses default (1.8 A),
 * pair_cut <= 0 uses 1e-10, lindep <= 0 uses 1e-9. */
int ldft_gto_create_local(int nshell, const int* shell_int, const double* shell_dbl, const double* exps,
                          const double* coefs, const double* c2s, int nao, int nauxshell, const int* aux_int,
                          const double* aux_dbl, const double* aux_exps, const double* aux_coefs,
                          const double* aux_c2s, int naux, double arena_gib, double rdom_bohr, double pair_cut,
                          double lindep, ldft_gto** out);
/* Positive omega: erf(omega*r)/r; negative: erfc(|omega|*r)/r; zero: 1/r. */
int ldft_gto_create_rs(int nshell, const int* shell_int, const double* shell_dbl, const double* exps,
                       const double* coefs, const double* c2s, int nao, int nauxshell, const int* aux_int,
                       const double* aux_dbl, const double* aux_exps, const double* aux_coefs, const double* aux_c2s,
                       int naux, double omega, double arena_gib, ldft_gto** out);
/* As above on a selected GPU (-1: current device). Restores the calling thread's device. */
int ldft_gto_create_rs_on(int gpu, int nshell, const int* shell_int, const double* shell_dbl, const double* exps,
                          const double* coefs, const double* c2s, int nao, int nauxshell, const int* aux_int,
                          const double* aux_dbl, const double* aux_exps, const double* aux_coefs, const double* aux_c2s,
                          int naux, double omega, double arena_gib, ldft_gto** out);
/* Multi-GPU full Coulomb dense DF + distributed XC grid + distributed COSX (PLAN.md section 15.1, stage D).
 * gpus: comma-separated GPU ordinals (e.g. "0,1,2,3" or "0,0" for single-card peer testing).
 * NCCL/RCCL setup can overlap the metric. The backend query or first device collective
 * waits for completion and reports any asynchronous initialization error. */
int ldft_gto_create_mgpu(int nshell, const int* shell_int, const double* shell_dbl, const double* exps,
                         const double* coefs, const double* c2s, int nao, int nauxshell, const int* aux_int,
                         const double* aux_dbl, const double* aux_exps, const double* aux_coefs,
                         const double* aux_c2s, int naux, double arena_gib, const char* gpus, ldft_gto** out);
int ldft_gto_mgpu_backend(ldft_gto* g, char* buf, int n);
/* Single GPU with explicit ordinal (local != 0: sparse fit). Restores the calling thread's device. */
int ldft_gto_create_on(int gpu, int local, int nshell, const int* shell_int, const double* shell_dbl,
                       const double* exps, const double* coefs, const double* c2s, int nao, int nauxshell,
                       const int* aux_int, const double* aux_dbl, const double* aux_exps, const double* aux_coefs,
                       const double* aux_c2s, int naux, double arena_gib, double rdom_bohr, double pair_cut,
                       double lindep, ldft_gto** out);
int ldft_gpu_mem_info_on(int gpu, double* free_gib, double* total_gib);
int ldft_gto_rank_layout(ldft_gto* g, int rank, int* gpu, int* fitted, int* raw, int* grid, int* cosx);
void ldft_gto_free(ldft_gto* g);
/* The auxiliary metric (P|Q), naux x naux. */
int ldft_gto_metric(ldft_gto* g, double* out);
/* Dense DF: always return the metric. Only when accepted=1 is w the row-major inverse lower Cholesky factor. */
int ldft_gto_metric_cholesky(ldft_gto* g, double* out, double* w, double lindep, int* accepted);
/* Fresh dense fit: build B with the device inverse Cholesky factor. All three build_cholesky
   calls accept NULL out to skip the raw metric download; ldft_gto_metric can regenerate it.
   If accepted=0 no B was built: supply a spectral factor to ldft_gto_build_df. */
int ldft_gto_build_cholesky(ldft_gto* g, double* out, double lindep, int* accepted);
/* Distributed shielding only. Same Cholesky contract, with prepared=1 if all cards
   could retain the Cartesian dipoles for the first magnetic J/K contraction. */
int ldft_gto_build_cholesky_giao(ldft_gto* g, double* out, double lindep, int* accepted, int* prepared);
/* Distributed point-charge shielding: evaluate the eight ldft_gto_core_giao
   matrices while factoring the metric. Core output is valid even if accepted=0.
   Pass NULL for prepared to omit the optional Cartesian dipole cache. */
int ldft_gto_build_cholesky_core(ldft_gto* g, double* out, double lindep, int* accepted, int* prepared,
                                int natm, const double* centres, const double* charges, double* core);
/* B = W (Q|mn) with the fitting matrix W (naux x naux, row-major), e.g. the metric's inverse square root. */
int ldft_gto_build_df(ldft_gto* g, const double* w);
/* Builds the sparse local DF fit with fitting matrix W (W^T W = M^-1) and global metric M (both naux x naux). */
int ldft_gto_build_ldf(ldft_gto* g, const double* w, const double* m);
/* Exact stored fit bytes (sparse_bytes) vs dense packed B bytes (dense_bytes). */
int ldft_gto_fit_bytes(ldft_gto* g, unsigned long long* sparse_bytes, unsigned long long* dense_bytes);
/* Device arena byte telemetry (single-GPU handle): current used, high-water mark, and total capacity. */
int ldft_gto_arena_stats(ldft_gto* g, unsigned long long* used, unsigned long long* high_water,
                         unsigned long long* capacity);
int ldft_gto_arena_reset_high_water(ldft_gto* g);
/* Spectrally compressed build: W_r has shape naux_eff x naux (row-major, naux_eff <= naux). */
int ldft_gto_build_df_compressed(ldft_gto* g, const double* w, int naux_eff);
// K-only, single-GPU, common auxiliary basis. j must outlive x. stats[10] (all FP64):
// primary/retained/full residual ranks, discarded fraction, total and discarded trace,
// discarded spectral norm, discarded Frobenius norm, retained packed bytes, derivative map bytes.
int ldft_gto_build_exchange(ldft_gto* x, ldft_gto* j, double a, double cutoff, double tol, double* stats);
/* Rotate W (in/out, row-major naux x naux) before building the Coulomb fit.
   On success J's pack, rank and map are immutable: no fit builder may reuse
   J as its destination, even when there are no live K views. */
int ldft_gto_build_window(ldft_gto* j, double a, double delta, double omega_x, double omega_f, double* w, double* scale);
/* Create a K-only view in a fresh matching dense handle. A successful view
   retains J until the view is freed. On failure X borrows nothing and its
   arena usage is restored; the caller can retry or free the handle. */
int ldft_gto_window_view(ldft_gto* x, ldft_gto* j, const double* scale);
/* Lease the London fields for one complete common-window magnetic response.
   no>0 returns the cached column count (zero means recompute); no=0 releases a
   successful lease and returns path bits: projected, adjoint, Ward, occupied,
   tiled, transport, moments, orbital MO, orbital K, narrow rotation,
   window roots and grouped chart, from least to most significant. */
int ldft_gto_window_fields(ldft_gto* x, int no, int* result);
/* Restricted common-window correction cache: magnetic K- and real K+ - 4J.
   Co and Cv are column-major doubles. Corrections are float (nv,no,nset)
   with one real or three magnetic sources. no=0 releases the cache.
   Only the unmodified RI actions can certify a response solve. */
int ldft_gto_window_response(ldft_gto* x, int no, int nv, const double* co, const double* cv, int* ready);
int ldft_gto_window_product(ldft_gto* x, int nvo, int nset, int real, const float* u, float* out);
/* J[D]. */
int ldft_gto_coulomb(ldft_gto* g, const double* d, double* j);
/* Raw spherical auxiliary fit coefficients c_raw = M^-1 (P|D) (length naux_raw; uncompressed DF only). */
int ldft_gto_fit_coeffs(ldft_gto* g, const double* d, double* c_raw);
/* J_mn = sum_P (mn|P) c_raw[P] from raw auxiliary coefficients (c_w = W M c_raw for stored dense B). */
int ldft_gto_aux_j_from_coeffs(ldft_gto* g, const double* c_raw, const double* c_w, double* j);
/* F C = S C diag(w) for symmetric f and positive definite s (n x n) on the GPU (cuSOLVER / rocSOLVER sygvd):
 * w ascending, c the eigenvectors column-major (S-orthonormal). */
int ldft_gto_eigh(ldft_gto* g, int n, const double* f, const double* s, double* w, double* c);
/* Multi-GPU SCF: F D S - S D F on rank zero, D = 2 Co Co^T. F, symmetric S row-major;
 * Co (nao x nocc), err (nao x nao) column-major. */
int ldft_gto_scf_residual(ldft_gto* g, const double* f, const double* s, const double* co, int nocc, double* err);
/* Check the separate resident solve/DIIS allocation against current device memory for a stored DF fit. */
int ldft_gto_scf_fits(ldft_gto* g, int nocc, int history, int exchange, int xc, int* fits);
/* Resident stored-DF RKS. One solve per handle. Column-major guess (nao x ninit), symmetric H and S,
 * xc = -1 (HF), 0 (LDA) or 1 (PBE family). tolerances = [energy, commutator, grid, single].
 * Set grid to zero without a coarse phase. Loose coarse-grid starts can use TF32
 * exchange products for the initial guess and at most eight coarse iterations.
 * Optional external hooks can exchange occupied orbitals and the updated core during the solve. */
int ldft_gto_scf_begin(ldft_gto* g, int nocc, int history, int xc, double xs, double cs, double hybrid, int cosx,
                       double enuc, const double* tolerances, const double* h, const double* s,
                       const double* guess, int ninit, int single);
/* mode: 0 full, 1 early FP32, 2 store reference, 3 incremental. out = [energy, residual max, electrons,
 * decisions (1 switch grid, 2 establish reference, 4 converged)]. Re-evaluate after a phase switch. */
int ldft_gto_scf_evaluate(ldft_gto* g, int mode, int coarse, double* out);
int ldft_gto_scf_advance(ldft_gto* g, int restart, int extrapolate, double damping, double shift);
/* During a solve: a new core Hamiltonian (n x n, e.g. with an updated solvent potential), used from the next
 * evaluate on, and the current occupied orbitals (n x nocc, column-major). */
int ldft_gto_scf_set_core(ldft_gto* g, const double* h);
int ldft_gto_scf_occupied(ldft_gto* g, double* c);
/* Diagonalize the current unextrapolated Fock before checking the canonical density. Subsequent
 * evaluations preserve these orbitals for end() unless advance() starts another iteration. */
int ldft_gto_scf_canonicalize(ldft_gto* g);
/* F C (n x nocc, column-major) of the last evaluate, only between evaluate and advance. */
int ldft_gto_scf_occupied_fock(ldft_gto* g, double* fc);
/* Returns final canonical orbital energies, column-major coefficients and K seconds. Pass null eps to
 * abandon an incomplete solve. Releases the SCF workspace in both cases. */
int ldft_gto_scf_end(ldft_gto* g, double* eps, double* c, double* k_time);
/* J around an exchange call (split mode: J on the host blocks the exchange stages, one bus pass): defer sets
 * *deferred (0: not split, call ldft_gto_coulomb instead), take returns J. */
int ldft_gto_coulomb_defer(ldft_gto* g, const double* d, int* deferred);
int ldft_gto_coulomb_take(ldft_gto* g, double* j);
/* K of the density X Y^T: sum_P (B_P X)(B_P Y)^T. */
int ldft_gto_exchange(ldft_gto* g, const double* x, const double* y, int ncol, double* k);
/* ldft_gto_exchange and ldft_gto_vxc's V product in single precision (on != 0; about 1e-7 relative) or double
 * (0, the default). */
/* At most ndev auxiliary columns of B (the packed three-centre tensor) on the device, the rest in pinned host
 * memory read over the bus (-1: all on the device, 0: all on the host); call before ldft_gto_build_df.
 * ldft_gto_b_device_cols: the columns on the device after the build. */
int ldft_gto_set_b_device_cols(ldft_gto* g, int ndev);
int ldft_gto_b_device_cols(ldft_gto* g, int* ndev);
/* Work arrays (the B Y cache of exchange_right, the GIAO BC') in pinned host memory, streamed per block; before
 * the first exchange_right. */
int ldft_gto_set_work_host(ldft_gto* g, int on);
/* K (nao x nao, column-major) of D = L L^T for localized occupied orbitals l (nao x nocc, column-major, columns in
 * group order): group g has orbitals ooff[g] .. ooff[g+1]-1 and AO domain nidx[noff[g] .. noff[g+1]-1]. */
int ldft_gto_exchange_local(ldft_gto* g, const double* l, int nocc, int ngroup, const int* noff, const int* nidx,
                            const int* ooff, double* k);
/* Direct mode (before ldft_gto_build_df): B is not stored, every product recomputes the 3c integrals. */
int ldft_gto_set_direct(ldft_gto* g, int on);
/* Free and total memory of the current GPU (GiB). */
int ldft_gpu_mem_info(double* free_gib, double* total_gib);
int ldft_gto_set_exchange_single(ldft_gto* g, int on);
/* ldft_gto_vxc: 0 plain; 1 also store the grid potential and density as the reference; 2 V of (potential -
 * reference) only (its product in FP32; E_xc and N of the full density); 3 as 2 with x = X - X_r, y = X + X_r
 * (X aligned to the reference's X_r): rho = rho_ref + FP32 sum (Phi x)(Phi y). The reference belongs to the
 * current grid. ldft_gto_set_exchange_single also takes vxc's density product to FP32. */
int ldft_gto_set_xc_mode(ldft_gto* g, int mode);
/* Global direct LDF J: 0 FP64, 1 store FP64 reference, 2 mixed delta, 3 early mixed J. */
int ldft_gto_set_j_mode(ldft_gto* g, int mode);
/* Tests: C = op(A) op(B) + 0.5 C (host, column-major; ta, tb: transpose) by DGEMM (mode 0) or the INT8 Ozaki
 * scheme with `slices` slices (mode 1), or gemm_f64 (mode 2: the scheme where enabled, long contractions in chunks).
 * Modes 3/4 use gemm_small_f64, alpha = -1.25 and beta = 0.5/0 respectively. */
int ldft_gto_test_gemm(ldft_gto* g, int ta, int tb, int m, int n, int k, const double* a, int lda, const double* b,
                       int ldb, double* c, int ldc, int mode, int slices);
/* Caches B_P Y (y: nao x ncol) for ldft_gto_exchange_right; the first call fixes the capacity. */
int ldft_gto_set_exchange_right(ldft_gto* g, const double* y, int ncol);
/* k_s = sum_P (B_P X_s)(B_P Y)^T for nset factors X_s (x: nao x (ncol nset), column-major, sets in order),
 * antisymmetrised (k_s - k_s^T) when anti; k: nset column-major nao x nao blocks. */
int ldft_gto_exchange_right(ldft_gto* g, const double* x, int nset, int anti, double* k);
/* Stored dense DF: K(X,Y) + K(X,Y)^T + K(X,X) for cached Y, FP32 products accumulated in FP64.
 * X (nao x ncol) and k (nao x nao) column-major. */
int ldft_gto_exchange_delta(ldft_gto* g, const double* x, double* k);
/* The XC grid: points npoints x 4 (x, y, z, weight; Bohr), centres nao x 3 (each AO's atom). block: points per
 * batch (0: from the free memory). Replaces the previous grid (its memory is kept: set it once). */
int ldft_gto_set_grid(ldft_gto* g, int npoints, const double* points, const double* centres, int block);
/* Frozen neighbours in the XC potential. ldft_gto_density_values: rho and grad rho of 2 X X^T (x: nao x ncol) on the
 * grid points, 4 values per point in the order given to ldft_gto_set_grid. ldft_gto_set_frozen_density: such values for
 * the same points (null: none); closed-shell XC then includes PBE[rho + rho_f] - PBE[rho] - PBE[rho_f]. */
int ldft_gto_density_values(ldft_gto* g, const double* x, int ncol, double* rho);
int ldft_gto_set_frozen_density(ldft_gto* g, const double* rho);
/* Both in one step on the device: the density of 2 X X^T in source's basis (its grid: the same points as g's). */
int ldft_gto_set_frozen_orbitals(ldft_gto* g, ldft_gto* source, const double* x, int ncol);
/* PBE potential at n points; rho and v: n x 4 (rho, grad rho; de/drho, 2 de/dsigma grad rho). */
int ldft_gto_pbe_points(ldft_gto* g, long long n, const double* rho, double* v);
/* Split host work from activation. order[npoints] depends on xyz, rank count and block, not weights. */
int ldft_gto_grid_order(int npoints, const double* points, int ranks, int block, int* order);
int ldft_gto_set_grid_ordered(ldft_gto* g, int npoints, const double* points, const double* centres, int block,
                              const int* order);
/* Original Becke weights from [x,y,z,quadrature volume], atom owners (-1 for padding),
 * atom coordinates in Bohr and column-major size adjustments (1..128 atoms). */
int ldft_gto_grid_weights(ldft_gto* g, int natm, const double* atoms, const double* radii, int npoints,
                          const double* points, const int* owner, double* weights);
/* V_xc[D] of a closed-shell density (kind 0 Slater + PW92, 1 PBE; exchange and correlation scaled), E_xc and
 * the grid's electron count. */
// The density D = X Y^T (x, y: nao x ncol column-major; y may equal x; D symmetric).
int ldft_gto_vxc(ldft_gto* g, int kind, double x_scale, double c_scale, const double* x, const double* y, int ncol,
                 double* v, double* exc,
                 double* nelec);
/* Same as ldft_gto_vxc, with range-separation omega (bohr^-1) for short-range XC kinds:
 * 2/3 sr-PBE, 4 sr-LDA, 5/6 sr-HJS, 7 full r2SCAN, 8/9 TenXC sr-r2SCAN.
 * For each pair the first adds a fitted beyond-dRPA correction. */
int ldft_gto_vxc_rs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* x,
                    const double* y, int ncol, double* v, double* exc, double* nelec);
/* Unrestricted spin-polarized XC: D_a = X_a Y_a^T (ncola cols), D_b = X_b Y_b^T (ncolb cols; may be 0).
 * Writes nao x nao column-major va and vb, total E_xc and electron count. */
int ldft_gto_vxc_uks_rs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* xa,
                        const double* ya, int ncola, const double* xb, const double* yb, int ncolb, double* va,
                        double* vb, double* exc, double* nelec);
/* Nonlocal VV10 van der Waals correlation (Vydrov & Van Voorhis 2010) on the currently set grid for total
 * density D = X Y^T (x, y: nao x ncol column-major). Writes nao x nao symmetric v, E_c^nl, and nelec. */
int ldft_gto_vv10(ldft_gto* g, double b, double c, const double* x, const double* y, int ncol,
                  double* v, double* ec_nl, double* nelec);
/* TenXC.screened closed-shell target, X = sqrt(2) C_occ. Unmodified target E_xc and V_xc,
 * plus the post-SCF LR uniform-gas shift in ueg. No contribution of that shift to V_xc. */
int ldft_gto_screened_target(ldft_gto* g, const double* x, int ncol, double* v, double* exc, double* nelec,
                             double* ueg);
/* GPU Sylvester RI-dRPA (and optional AC-SOSEX / AXK exchange-ring) using this handle's packed DF tensor B.
 * co: nao x nocc (col-major), cv: nao x nvirt (col-major); spin_factor: 2.0 closed-shell, 1.0 single-spin;
 * xring_mode: 0 dRPA only, 1 dRPA + AC-SOSEX, 2 dRPA + AXK; timings[5] = {bia, scale, gemm, chol, xring} (optional). */
int ldft_gto_rpa(ldft_gto* g, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                 const double* eps_v, const double* omegas, const double* weights, int nomega, double spin_factor,
                 int xring_mode, double* ec_drpa, double* ec_xring, double* timings);
/* Extended GPU RPA / Laplace & kappa-OS-MP2: modes 0 and 5 return the original frequency ec_os_mp2.
 * Closed-shell TenXC.screened only: 5 screened LR dRPA, 6 signed pure-SR Laplace OS correction.
 * Mode 7: exact canonical closed-shell RI-MP2 returning OS in ec_drpa/ec_os_mp2 and SS in ec_xring
 * (omegas[0] = kappa >= 0). ozaki_slices: 0=default, 2..9 request Ozaki, -1 requests in-core FP32 (except modes 1/2). */
int ldft_gto_rpa_ex(ldft_gto* g, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                    const double* eps_v, const double* omegas, const double* weights, int nomega, double spin_factor,
                    int xring_mode, int ozaki_slices, double* ec_drpa, double* ec_xring, double* ec_os_mp2,
                    double* timings);
/* Unrestricted spin-polarized GPU Sylvester RI-dRPA (mode 0) and exact canonical UKS OS+SS RI-MP2 (mode 7). */
int ldft_gto_rpa_uks(ldft_gto* g, const double* co_a, int nocca, const double* cv_a, int nvirta, const double* eps_oa,
                     const double* eps_va, const double* co_b, int noccb, const double* cv_b, int nvirtb,
                     const double* eps_ob, const double* eps_vb, const double* omegas, const double* weights,
                     int nomega, int xring_mode, int ozaki_slices, double* ec_drpa, double* ec_xring,
                     double* ec_os_mp2, double* timings);
/* Explicit in-core response ranks for modes 0,3,4,5,6. gpus[0] must own the single dense fit.
 * layout[nranks][4] = device, first node, node count, B element bytes; compute[nranks] in seconds.
 * timings[5] describes the root only. Peer copies can be staged by the driver. */
int ldft_gto_rpa_on(ldft_gto* g, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                    const double* eps_v, const double* omegas, const double* weights, int nomega, double spin_factor,
                    int xring_mode, int ozaki_slices, double* ec_drpa, double* ec_xring, double* ec_os_mp2,
                    double* timings, int nranks, const int* gpus, int* layout, double* compute);
/* TenXC v6 GPU RPA / fused low-rank AC-SOSEX & AXK (modes 9, 10) / regularized MP2 (RpaReg):
 * reg_kind: 0=none (legacy kappa sentinel in mode 7/8), 1=kappa, 2=sigma2 (p=1), 3=sigma2 (p=2).
 * ec_ss_mp2 (optional): canonical regularized SS-MP2 (populated in modes 7, 8, 9, 10). */
int ldft_gto_rpa_ex2(ldft_gto* g, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                     const double* eps_v, const double* omegas, const double* weights, int nomega, double spin_factor,
                     int xring_mode, int ozaki_slices, int reg_kind, double reg_param, double* ec_drpa,
                     double* ec_xring, double* ec_os_mp2, double* ec_ss_mp2, double* timings);
int ldft_gto_rpa_on2(ldft_gto* g, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                     const double* eps_v, const double* omegas, const double* weights, int nomega, double spin_factor,
                     int xring_mode, int ozaki_slices, int reg_kind, double reg_param, double* ec_drpa,
                     double* ec_xring, double* ec_os_mp2, double* ec_ss_mp2, double* timings, int nranks,
                     const int* gpus, int* layout, double* compute);
int ldft_gto_rpa_uks_ex2(ldft_gto* g, const double* co_a, int nocca, const double* cv_a, int nvirta,
                         const double* eps_oa, const double* eps_va, const double* co_b, int noccb, const double* cv_b,
                         int nvirtb, const double* eps_ob, const double* eps_vb, const double* omegas,
                         const double* weights, int nomega, int xring_mode, int ozaki_slices, int reg_kind,
                         double reg_param, double* ec_drpa, double* ec_xring, double* ec_os_mp2, double* ec_ss_mp2,
                         double* timings);
int ldft_gto_rpa_uks_on2(ldft_gto* g, const double* co_a, int nocca, const double* cv_a, int nvirta,
                         const double* eps_oa, const double* eps_va, const double* co_b, int noccb, const double* cv_b,
                         int nvirtb, const double* eps_ob, const double* eps_vb, const double* omegas,
                         const double* weights, int nomega, int xring_mode, int ozaki_slices, int reg_kind,
                         double reg_param, double* ec_drpa, double* ec_xring, double* ec_os_mp2, double* ec_ss_mp2,
                         double* timings, int nranks, const int* gpus, int* layout, double* compute);
/* The GIAO XC term (all XC kinds, omega = 0; 3 x nao x nao, antisymmetric; each column-major). */
int ldft_gto_vxc_giao(ldft_gto* g, int kind, double x_scale, double c_scale, const double* x, const double* y,
                      int ncol, double* v);
/* Range-separated / meta-GGA GIAO XC term (all XC kinds, omega >= 0; 3 x nao x nao antisymmetric). */
int ldft_gto_vxc_giao_rs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* x,
                         const double* y, int ncol, double* v);
/* Spin-polarized V_xc[D_a, D_b] (LDA or PBE; D_a = Xa Xa^T, D_b = Xb Xb^T; nb == 0 allowed). */
int ldft_gto_vxc_uks(ldft_gto* g, int kind, double x_scale, double c_scale, const double* xa, int na,
                     const double* xb, int nb, double* va, double* vb, double* exc, double* nelec_a, double* nelec_b);
/* Spin-polarized GIAO XC term (all XC kinds, omega = 0; va, vb each 3 x nao x nao antisymmetric). */
int ldft_gto_vxc_giao_uks(ldft_gto* g, int kind, double x_scale, double c_scale, const double* xa, int na,
                          const double* xb, int nb, double* va, double* vb);
/* Range-separated / meta-GGA spin-polarized GIAO XC term (all XC kinds, omega >= 0; 3 x nao x nao each). */
int ldft_gto_vxc_giao_uks_rs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* xa,
                             int na, const double* xb, int nb, double* va, double* vb);
/* Dobson current-density c-mGGA GIAO RHS: caches wt_c = w v_tau / rho on the grid and writes
 * V_curr[j_ext - j_p[D_oo^(1)]] (3 x nao x nao antisymmetric, column-major blocks).
 * l_oo: optional 3 consecutive nao x ncol column-major blocks (D_oo^(1),x = L_oo^x X^T - X (L_oo^x)^T). */
int ldft_gto_vxc_giao_current_rhs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* x,
                                  int ncol, const double* l_oo, double* v_curr);
/* Spin-polarized Dobson current-density c-mGGA GIAO RHS (caches wt_ca, wt_cb on the grid). */
int ldft_gto_vxc_giao_current_rhs_uks(ldft_gto* g, int kind, double x_scale, double c_scale, double omega,
                                      const double* xa, int na, const double* l_oo_a, const double* xb, int nb,
                                      const double* l_oo_b, double* va_curr, double* vb_curr);
/* Dobson paramagnetic current-density CPHF kernel V_curr[j_p[D^(1)]] (3 x nao x nao antisymmetric)
 * using cached grid weights from vxc_giao_current_rhs* (spin: 0=RKS, 1=UKS alpha, 2=UKS beta). */
int ldft_gto_vxc_current_kernel(ldft_gto* g, int spin, const double* x, int ncol, const double* l_pert,
                                double* v_curr);
/* Dense DF, orbital l <= 3. Host point nuclei: centres[natm,3] in Bohr, positive integral charges[natm].
 * Row-major host out[8,nao,nao]: S, Hcore, three GIAO S1 and three GIAO H1 components (x,y,z). */
int ldft_gto_core_giao(ldft_gto* g, int natm, const double* centres, const double* charges, double* out);
/* Nuclear GIAO terms. centres[natm,3] in Bohr, zeta = 0 for point probes or the Gaussian exponent.
 * Row-major dm[nao,nao], d1[3,nao,nao]; out[natm,2,3,3] (dia/para, field, moment) in atomic units. */
int ldft_gto_giao_nuclei(ldft_gto* g, int natm, const double* centres, double zeta, const double* dm,
                         const double* d1, double* out);
/* As above with independent point/Gaussian probes. zetas[nprobe] in Bohr^-2, zero for a point. */
int ldft_gto_giao_probes(ldft_gto* g, int nprobe, const double* centres, const double* zetas, const double* dm,
                         const double* d1, double* out);
/* Host-only v9-M. Sites [n,3], probes [m,3] in bohr; zeta[m] as above. No GPU handle.
 * Calibration: C[n,mu,B,nc], symmetric D[n,mu,B,nd] in au; ppm=1e6*alpha^2.
 * out[m,B,mu,nc+nd] in ppm. Zero channels allow a NULL C or D. */
int ldft_gto_magnetic_design(int n, const double* sites, int m, const double* probes, const double* zeta,
                             double p, double q, double ppm, int nc, const double* c, int nd, const double* d,
                             double* out);
/* Production: weights[2,6] = compensated, susceptibility x (isotropic, charge, coordination,
 * anisotropy, point, current); z[n] nuclear charges. point, high and low: total shielding
 * [n,B,mu] in ppm at point, p and q, NULL if unused. out[m,B,mu] correction ppm, chi[3,3] au. */
int ldft_gto_magnetic_readout(int n, const double* sites, const double* z, int m, const double* probes,
                              const double* zeta, double p, double q, double ppm, const double* weights,
                              const double* point, const double* high, const double* low, double* out, double* chi);
/* GIAO J and K (each 3 x nao x nao, column-major blocks; vk antisymmetrised) of D = 2 Co Co^T (Co nao x nocc
 * column-major), centres nao x 3; the imaginary parts of the field derivatives up to the sign -1.
 * Supports range-separated omega > 0 and spectrally compressed stored on-device DF. */
int ldft_gto_giao_jk(ldft_gto* g, const double* co, int nocc, const double* d, const double* centres, double* vj,
                     double* vk);
/* Extended GIAO J and K: optional raw-aux c_ext_far (length naux_raw, subtracted from c_fit = M^-1 (P|D) for
 * V_ext_far = -sum_P (mn|P) c_ext_far[P]); vj, vk, co (with nocc == 0), d may be NULL. */
int ldft_gto_giao_jk_ext(ldft_gto* g, const double* co, int nocc, const double* d, const double* centres,
                         const double* c_ext_far, double* vj, double* vk);
/* MO-transformed 3-index DF tensor B_{R, l r} = sum_{P, mu, nu} W_{R, P} C_L[mu, l] (mu nu | P) C_R[nu, r]
 * for cl (nao x nL, col-major) and cr (nao x nR, col-major). Output out has shape (nL, nR, naux_eff) in C-order:
 * index R + naux_eff * (r + nR * l). Requires single-GPU stored dense DF. */
int ldft_gto_mo_ov_tensor(ldft_gto* g, const double* cl, int nL, const double* cr, int nR, double* out);
/* First-order AO-GIAO derivative of the MO-transformed 3-index DF tensor:
 *   G^x_{R, l r} = sum_{P, mu, nu} W_{R, P} C_L[mu, l] (+1/2 [(R_mu - R_nu) x (mu r nu | P)]_x) C_R[nu, r]
 * for x in {0, 1, 2}, cl (nao x nL col-major), cr (nao x nR col-major), centres (nao x 3 row-major).
 * Output out has shape (3, nL, nR, naux_eff) in C-order: index R + naux_eff * (r + nR * (l + nL * x)).
 * Supports omega >= 0 and spectrally compressed stored dense DF. */
int ldft_gto_giao_mo_tensor(ldft_gto* g, const double* cl, int nL, const double* cr, int nR, const double* centres,
                            double* out);
/* Also cache B Co for subsequent CPHF exchange. Requires in-core, uncompressed DF. */
int ldft_gto_giao_jk_cache(ldft_gto* g, const double* co, int nocc, const double* d, const double* centres,
                           double* vj, double* vk);
/* In-core dense DF: contract fields with Co before reduction or download. Outputs are
 * column-major nao x nocc blocks. XC: x = sqrt(2) Co, out = Vxc^(1) Co (3 blocks).
 * J/K: D = 2 Co Co^T (formed on device if d is NULL), out = (-J^(1) + hybrid/2 K^(1)) Co,
 * three blocks; caches B Co. c_ext_far (may be NULL): as for ldft_gto_giao_jk_ext.
 * Right: out = K[X Co^T] Co for each of nset blocks of X, using that same cache. */
int ldft_gto_vxc_giao_project(ldft_gto* g, int kind, double xs, double cs, const double* x, int nocc, double* out);
int ldft_gto_giao_jk_project(ldft_gto* g, const double* co, int nocc, const double* d, const double* centres,
                             double hybrid, const double* c_ext_far, double* out);
int ldft_gto_exchange_right_project(ldft_gto* g, const double* x, int nset, const double* co, int nocc, double* out);
/* Cached B Co from the same orbitals. For three column-major nocc x nocc rotations L,
 * return K[2 Co L Co^T] Co in three column-major nao x nocc blocks (FP64). */
int ldft_gto_giao_occupied(ldft_gto* g, const double* co, int nocc, const double* rotation, double* out);
/* Optional host collocation for the variational GIAO loop term. count triangles,
 * one nonnegative Hartree weight per triangle, one-spin density_floor > 0 in bohr^-3.
 * points[3*count,3] and AO centres[nao,3] row-major in bohr; real zero-field
 * ao[3*count,nao] column-major. Each consecutive triple is in cyclic order. */
typedef struct ldft_gto_loop {
  int count;
  double density_floor;
  const double *weights, *points, *centres, *ao;
} ldft_gto_loop;

/* Three-field CPHF with the occupied right factor already cached. C is column-major with occupied
 * columns first, rhs and u are three column-major (nao-nocc) x nocc blocks. */
int ldft_gto_cphf(ldft_gto* g, int nocc, const double* c, const double* energy, const double* rhs,
                  double hybrid, double tol, int max_cycle, int single, int cosx, double* u,
                  int* iterations, double* relative);
/* Same solve followed by ldft_gto_giao_nuclei on device, without returning u.
 * left = -Co S1_oo, row-major [3,nao,nocc]; D = 2 Co Co^T. timings[2] (optional)
 * gives elapsed seconds for the response density and the nuclear contraction. */
int ldft_gto_cphf_nuclei(ldft_gto* g, int nocc, const double* c, const double* energy, const double* rhs,
                         double hybrid, double tol, int max_cycle, int single, int cosx, const double* left,
                         int natm, const double* centres, double zeta, double* out, int* iterations,
                         double* relative, double* timings);
/* Same solve for independent probes as in ldft_gto_giao_probes, optional loop response. */
int ldft_gto_cphf_probes(ldft_gto* g, int nocc, const double* c, const double* energy, const double* rhs,
                         double hybrid, double tol, int max_cycle, int single, int cosx, const double* left,
                         int nprobe, const double* centres, const double* zetas, double* out, int* iterations,
                         double* relative, double* timings, const ldft_gto_loop* loops);
/* Seminumerical exact exchange (COSX / sn-K: Neese et al., Chem. Phys. 356, 98 (2009);
 * Izsak & Neese, J. Chem. Phys. 135, 144105 (2011); Helmich-Paris et al., J. Chem. Phys. 155, 104109 (2021)).
 * Builds the COSX grid (points: npoints x 4 [x, y, z, w], Bohr; block: points per chunk, 0 for default) and
 * writes the numerical overlap matrix S_num = Phi^T W Phi (nao x nao, column-major) into s_num. */
int ldft_gto_snk_set_grid(ldft_gto* g, int npoints, const double* points, int block, double* s_num);
/* Sets the overlap-fitting matrix Q = S S_num^-1 (nao x nao, column-major). */
int ldft_gto_snk_set_q(ldft_gto* g, const double* q);
/* COSX K of D = X Y^T (x, y: nao x ncol column-major; y == x symmetrises 0.5 (M + M^T)). */
int ldft_gto_snk_exchange(ldft_gto* g, const double* x, const double* y, int ncol, double* k);
/* Symmetric density update D = X Y^T + Y X^T, both terms in one quadrature. */
int ldft_gto_snk_update(ldft_gto* g, const double* x, const double* y, int ncol, double* k);
/* Caches right factor Y (nao x ncol, column-major) for ldft_gto_snk_exchange_right. */
int ldft_gto_snk_set_right(ldft_gto* g, const double* y, int ncol);
/* COSX K of X_s Y^T (or X_s Y^T - Y X_s^T when anti != 0) for nset left factors X_s. */
int ldft_gto_snk_exchange_right(ldft_gto* g, const double* x, int nset, int anti, double* k);

/* Nuclear gradient of the fitted E_J - hyb/4 tr(D K[D]), D = X X^T (x: nao x ncol): per orbital function the
 * derivative by its centre, h_ao (3 x nao), and per auxiliary function, h_aux (3 x naux); an atom's gradient is
 * the sum over its functions of both. Requires full-range, uncompressed dense DF. */
int ldft_gto_grad_jk(ldft_gto* g, const double* x, int ncol, double hyb, double* h_ao, double* h_aux);
/* Spin-polarized nuclear gradient of E_J[D_tot] - hyb/2 (tr(D_a K[D_a]) + tr(D_b K[D_b])), D_a = Ca Ca^T,
 * D_b = Cb Cb^T (nb == 0 allowed), D_tot = dm_tot (or D_a + D_b if NULL). */
int ldft_gto_grad_jk_uks(ldft_gto* g, const double* dm_tot, const double* ca, int na, const double* cb, int nb,
                         double hyb, double* h_ao, double* h_aux);
/* Nuclear gradient of LDA or PBE E_xc on the current grid (D = X X^T): orbital, moving-point and Becke-weight terms.
 * atoms natm x 3 (Bohr), ao_atom per AO, owner / vol per grid point (the order given to ldft_gto_set_grid; owner
 * < 0 for padding), radii_a natm x natm (Treutler-Ahlrichs a_AB); grad natm x 3; exc: E_xc on the grid. */
int ldft_gto_xc_grad(ldft_gto* g, int kind, double x_scale, double c_scale, const double* x, int ncol, int natm,
                     const double* atoms, const int* ao_atom, const int* owner, const double* vol,
                     const double* radii_a, double* grad, double* exc);
/* Spin-polarized nuclear gradient of LDA or PBE E_xc on the current grid (D_a = Xa Xa^T, D_b = Xb Xb^T). */
int ldft_gto_xc_grad_uks(ldft_gto* g, int kind, double x_scale, double c_scale, const double* xa, int na,
                         const double* xb, int nb, int natm, const double* atoms, const int* ao_atom,
                         const int* owner, const double* vol, const double* radii_a, double* grad, double* exc);

/* GPU analytic correlated GIAO-TenXC NMR response (RI-dRPA: Burow et al., JCTC 10, 180 (2014);
 * SCS-RI-MP2: Gauss, JCP 99, 3629 (1993); Loibl & Schutz, JCP 137, 084107 (2012)).
 * All input/output buffers are C-contiguous host arrays matching loupdft/tenxc_nmr.py shapes. */
int ldft_gto_drpa_nmr_response(ldft_gto* g, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                               const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                               const double* omegas, const double* weights, int nomega, double* p0_oo, double* p0_vv,
                               double* gam0, double* p1_oo, double* p1_vv, double* gam1);
int ldft_gto_mp2_nmr_response(ldft_gto* g, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                              const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                              double c_os, double c_ss, int max_tile_mb, double* p0_oo, double* p0_vv, double* gam0,
                              double* p1_oo, double* p1_vv, double* gam1);
/* Single-pass exact FP64 GIAO exchange K^(1),x[M] (3 x nao x nao col-major, antisymmetric) for symmetric M. */
int ldft_gto_giao_k_mat(ldft_gto* g, const double* dm, const double* centres, double* vk);
/* Single-GPU stored DF with device B Co from ldft_gto_set_exchange_right. Column-major host
 * blocks. m0 symmetric (nao x nao); out[0] = K[m0] Co (nao x nocc). For the three total field
 * derivatives out[1:4], also supply m1 (3 skew blocks), co (same cached Co), co1 (3 moving
 * occupied blocks) and centres (xyz per AO). Pass all four as NULL for ground only.
 * Optional j1 (3 blocks, nao x nocc) receives just the explicit J^(1)[m0] Co on the same fit. */
int ldft_gto_exchange_projected(ldft_gto* g, int nocc, const double* m0, const double* m1, const double* co,
                                const double* co1, const double* centres, double* out, double* j1);
/* AO-contracted GPU 3-index correlated NMR Lagrangian L^Gamma_{aI} and L^Gamma_{ic} (0th & 1st order). */
int ldft_gto_gamma_lagrangian_nmr(ldft_gto* g, const double* co, int nocc, const double* co_act, int noc,
                                  const double* c_core, int ncore, const double* cv, int nv, const double* c1,
                                  const double* gam0, const double* gam1, const double* centres, double* l0_ai,
                                  double* l1_ai, double* l0_ic, double* l1_ic);
/* Fused single-pass GPU f_xc linear response (reusing cached reference density and phi_cache_). */
int ldft_gto_fxc_set_ref(ldft_gto* g, const double* x0, int ncol0);
int ldft_gto_fxc_apply(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* dx,
                       const double* dy, int ncol_d, double h, int proj_right, double* v);
int ldft_gto_fxc_giao(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* dm_delta,
                      double h, double* v);

/* Extended range-separated & correlated DF nuclear gradients (uncompressed single-GPU dense DF). */
int ldft_gto_grad_jk_ex(ldft_gto* g, const double* x, int ncol, double hyb, double j_scale, const double* p_corr,
                        double* h_ao, double* h_aux);
int ldft_gto_grad_jk_uks_ex(ldft_gto* g, const double* dm_tot, const double* ca, int na, const double* cb, int nb,
                            double hyb, double j_scale, const double* pa_corr, const double* pb_corr,
                            double* h_ao, double* h_aux);
int ldft_gto_grad_corr(ldft_gto* g, const double* co_act, int noc, const double* cv, int nv, const double* b0_ia,
                       const double* gam0, double* h_ao, double* h_aux);
int ldft_gto_grad_corr_uks(ldft_gto* g, const double* co_a, int noc_a, const double* cv_a, int nv_a,
                           const double* b0_a, const double* gam0_a, const double* co_b, int noc_b, const double* cv_b,
                           int nv_b, const double* b0_b, const double* gam0_b, double* h_ao, double* h_aux);

/* Range-separated / mGGA & fused relaxed grid XC nuclear gradients (all GtoXcKind values, omega >= 0). */
int ldft_gto_xc_grad_rs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* x, int ncol,
                        int natm, const double* atoms, const int* ao_atom, const int* owner, const double* vol,
                        const double* radii_a, double* grad, double* exc);
int ldft_gto_xc_grad_uks_rs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* xa,
                            int na, const double* xb, int nb, int natm, const double* atoms, const int* ao_atom,
                            const int* owner, const double* vol, const double* radii_a, double* grad, double* exc);
int ldft_gto_xc_grad_relaxed(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* x,
                             int ncol, const double* p_corr, double h, int natm, const double* atoms,
                             const int* ao_atom, const int* owner, const double* vol, const double* radii_a,
                             double* grad, double* exc);
int ldft_gto_xc_grad_relaxed_uks(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* xa,
                                 int na, const double* xb, int nb, const double* pa_corr, const double* pb_corr,
                                 double h, int natm, const double* atoms, const int* ao_atom, const int* owner,
                                 const double* vol, const double* radii_a, double* grad, double* exc);

/* GPU 0th-order ground-state correlated densities (P0_oo, P0_vv) & 3-index Gamma0 (gto_rpa_grad.hpp). */
int ldft_gto_drpa_grad_density(ldft_gto* g, int naux, int noc, int nv, const double* b0_ia, const double* eo_act,
                               const double* ev, const double* omegas, const double* weights, int nomega,
                               double* p0_oo, double* p0_vv, double* gam0);
int ldft_gto_drpa_grad_density_uks(ldft_gto* g, int naux, int noc_a, int nv_a, const double* b0_a, const double* eo_a,
                                   const double* ev_a, int noc_b, int nv_b, const double* b0_b, const double* eo_b,
                                   const double* ev_b, const double* omegas, const double* weights, int nomega,
                                   double* p0_oo_a, double* p0_vv_a, double* gam0_a, double* p0_oo_b, double* p0_vv_b,
                                   double* gam0_b);
int ldft_gto_mp2_grad_density(ldft_gto* g, int naux, int noc, int nv, const double* b0_ia, const double* eo_act,
                              const double* ev, double c_os, double c_ss, int reg_mode, double reg_param,
                              int max_tile_mb, double* p0_oo, double* p0_vv, double* gam0);
int ldft_gto_mp2_os_ab_grad_density(ldft_gto* g, int naux, int noc_a, int nv_a, const double* b0_a, const double* eo_a,
                                    const double* ev_a, int noc_b, int nv_b, const double* b0_b, const double* eo_b,
                                    const double* ev_b, double c_os, int reg_mode, double reg_param, int max_tile_mb,
                                    double* p0_oo_a, double* p0_vv_a, double* gam0_a, double* p0_oo_b, double* p0_vv_b,
                                    double* gam0_b);

/* TenXC v6 GPU correlated GIAO NMR response (exact Casida dRPA, LR-AC-SOSEX / AXK, kappa & sigma^2 MP2,
 * UKS 2-spin response, and multi-GPU frequency-node sharding via nranks/gpus). */
int ldft_gto_drpa_nmr_response_ex(ldft_gto* g, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                                  const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                                  const double* omegas, const double* weights, int nomega, int complex_rpa_mode,
                                  int xring_mode, int need_mag, int max_tile_mb, int nranks, const int* gpus,
                                  int* layout, double* compute, double* p0_oo, double* p0_vv, double* gam0,
                                  double* p1_oo, double* p1_vv, double* gam1);
int ldft_gto_drpa_nmr_response_uks(ldft_gto* g, int naux, int noc_a, int nv_a, const double* b0_a, const double* b1_a,
                                   const double* eo_a, const double* ev_a, const double* f1_oo_a, const double* f1_vv_a,
                                   int noc_b, int nv_b, const double* b0_b, const double* b1_b, const double* eo_b,
                                   const double* ev_b, const double* f1_oo_b, const double* f1_vv_b,
                                   const double* omegas, const double* weights, int nomega, int complex_rpa_mode,
                                   int xring_mode, int need_mag, int max_tile_mb, int nranks, const int* gpus,
                                   int* layout, double* compute, double* p0_oo_a, double* p0_vv_a, double* gam0_a,
                                   double* p0_oo_b, double* p0_vv_b, double* gam0_b, double* p1_oo_a, double* p1_vv_a,
                                   double* gam1_a, double* p1_oo_b, double* p1_vv_b, double* gam1_b);
int ldft_gto_mp2_nmr_response_ex(ldft_gto* g, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                                 const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                                 double c_os, double c_ss, int reg_mode, double reg_param, int need_mag,
                                 int max_tile_mb, double* p0_oo, double* p0_vv, double* gam0, double* p1_oo,
                                 double* p1_vv, double* gam1);
int ldft_gto_mp2_os_ab_nmr_response(ldft_gto* g, int naux, int noc_a, int nv_a, const double* b0_a, const double* b1_a,
                                    const double* eo_a, const double* ev_a, const double* f1_oo_a,
                                    const double* f1_vv_a, int noc_b, int nv_b, const double* b0_b, const double* b1_b,
                                    const double* eo_b, const double* ev_b, const double* f1_oo_b,
                                    const double* f1_vv_b, double c_os, int reg_mode, double reg_param, int need_mag,
                                    int max_tile_mb, double* p0_oo_a, double* p0_vv_a, double* gam0_a, double* p0_oo_b,
                                    double* p0_vv_b, double* gam0_b, double* p1_oo_a, double* p1_vv_a, double* gam1_a,
                                    double* p1_oo_b, double* p1_vv_b, double* gam1_b);
int ldft_gto_gamma_lagrangian_nmr_ex(ldft_gto* g, const double* co, int nocc, const double* co_act, int noc,
                                     const double* c_core, int ncore, const double* cv, int nv, const double* c1,
                                     const double* gam0, const double* gam1, const double* centres, int need_mag,
                                     double* l0_ai, double* l1_ai, double* l0_ic, double* l1_ic);
/* Fused single-pass GPU UKS f_xc linear response and GIAO f_xc (single-GPU and multi-GPU GtoMgpu). */
int ldft_gto_fxc_set_ref_uks(ldft_gto* g, const double* xa0, int na0, const double* xb0, int nb0);
int ldft_gto_fxc_apply_uks(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* dxa,
                           const double* dya, int na_d, const double* dxb, const double* dyb, int nb_d, double h,
                           int proj_right, double* va, double* vb);
int ldft_gto_fxc_giao_uks(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* dma_delta,
                          const double* dmb_delta, double h, double* va, double* vb);

/* Opaque handle for AO-level fixed-Becke-grid Least-Squares Tensor Hypercontraction (LS-THC) operator
 * (Parrish et al., JCP 137, 224106 (2012); JCP 138, 194107 (2013); Song & Martinez, JCP 147, 161723 (2017)). */
typedef struct ldft_gto_thc ldft_gto_thc;

/* Build O(N^2)-VRAM AO-LS-THC factors from single-GPU stored dense DF handle g_lr (and optional g_full).
 * points: nmu x 4 row-major [x, y, z, w] (Bohr); ao_centers: nao x 3 row-major (required if build_mag != 0,
 * NULL allowed otherwise); tikhonov <= 0 uses 1e-10; sr_omega > 0 builds O(N)-sparse Z_sr = Z_full - Z_lr;
 * sr_pair_thr < 0 uses 1e-10; sr_rcut_mult <= 0 uses 4.6. */
int ldft_gto_thc_new(ldft_gto* g_lr, int nmu, const double* points, const double* ao_centers, ldft_gto* g_full,
                     double tikhonov, double sr_omega, double sr_pair_thr, double sr_rcut_mult, int build_mag,
                     ldft_gto_thc** out);
/* Extended AO-LS-THC constructor: theta_only != 0 skips Z = Theta^T Theta and persistent S^-1 (v7 energy-only). */
int ldft_gto_thc_new_ex(ldft_gto* g_lr, int nmu, const double* points, const double* ao_centers, ldft_gto* g_full,
                        double tikhonov, double sr_omega, double sr_pair_thr, double sr_rcut_mult, int build_mag,
                        int theta_only, ldft_gto_thc** out);
void ldft_gto_thc_free(ldft_gto_thc* t);
int ldft_gto_thc_info(ldft_gto_thc* t, int* nmu, int* sr_npairs);
int ldft_gto_thc_info_ex(ldft_gto_thc* t, int* nmu, int* sr_npairs, int* solver_mode, double* solve_residual);

/* Direct DF O(N^4) contour-shifted regularized OS-MP2 without THC (Shee et al., JPCL 12, 12084 (2021);
 * Lee & Head-Gordon, JCTC 14, 5203 (2018); Braess & Hackbusch, IMA J. Numer. Anal. 25, 685 (2005)).
 * reg_kind: 0=1/D, 1=kappa, 2=sigma^2 p=1, 3=sigma^2 p=2; nranks <= 1 uses single GPU owning g. */
int ldft_gto_df_sigma2_os_mp2(ldft_gto* g, const double* co, int nocc, const double* cv, int nvirt,
                              const double* eps_o, const double* eps_v, int reg_kind, double reg_param, int use_f32,
                              int nranks, const int* gpus, double* ec_os);
int ldft_gto_df_sigma2_os_mp2_uks(ldft_gto* g, const double* co_a, int nocca, const double* cv_a, int nvirta,
                                  const double* eps_oa, const double* eps_va, const double* co_b, int noccb,
                                  const double* cv_b, int nvirtb, const double* eps_ob, const double* eps_vb,
                                  int reg_kind, double reg_param, int use_f32, int nranks, const int* gpus,
                                  double* ec_os);

/* Unified AO-LS-THC O(N^3) LR-dRPA + O(N^4) LR-AC-SOSEX / AXK (strictly O(N^2) VRAM; exact 1-e Theorem 2).
 * xring_mode: 0=dRPA only (+ free ec_os_mp2 for closed-shell), 1=dRPA+AC-SOSEX, 2=dRPA+AXK.
 * timings[5] = {bia, scale, gemm, chol, xring} (optional, may be NULL). */
int ldft_gto_thc_lr_rpa_xring(ldft_gto_thc* t, const double* co, int nocc, const double* cv, int nvirt,
                              const double* eps_o, const double* eps_v, const double* omegas, const double* weights,
                              int nomega, double spin_factor, int xring_mode, int use_f32, int nranks, const int* gpus,
                              double* ec_drpa, double* ec_xring, double* ec_os_mp2, double* timings);
int ldft_gto_thc_lr_rpa_xring_uks(ldft_gto_thc* t, const double* co_a, int nocca, const double* cv_a, int nvirta,
                                  const double* eps_oa, const double* eps_va, const double* co_b, int noccb,
                                  const double* cv_b, int nvirtb, const double* eps_ob, const double* eps_vb,
                                  const double* omegas, const double* weights, int nomega, int xring_mode, int use_f32,
                                  int nranks, const int* gpus, double* ec_drpa, double* ec_xring, double* ec_os_mp2,
                                  double* timings);

/* Unified AO-LS-THC O(N^3) OS-MP2 + strict O(N^3) sparse-Z_sr `sr_cross` SS-MP2-X difference
 * (returns E(full) - E(lr) directly; requires GtoThc built with g_full != NULL and sr_omega > 0). */
int ldft_gto_thc_sr_cross_mp2(ldft_gto_thc* t, const double* co, int nocc, const double* cv, int nvirt,
                              const double* eps_o, const double* eps_v, int reg_kind, double reg_param,
                              double spin_factor, int use_f32, int nranks, const int* gpus, double* ec_os_mp2,
                              double* ec_ss_mp2, double* timings);
int ldft_gto_thc_sr_cross_mp2_uks(ldft_gto_thc* t, const double* co_a, int nocca, const double* cv_a, int nvirta,
                                  const double* eps_oa, const double* eps_va, const double* co_b, int noccb,
                                  const double* cv_b, int nvirtb, const double* eps_ob, const double* eps_vb,
                                  int reg_kind, double reg_param, int use_f32, int nranks, const int* gpus,
                                  double* ec_os_mp2, double* ec_ss_mp2, double* timings);

/* Smooth C^inf AO-LS-THC gradient unrelaxed 1-RDM blocks (p0_oo, p0_vv) & correlation energy
 * (Song & Martinez, JCP 147, 161723 (2017); Burow et al., JCTC 10, 180 (2014)). */
int ldft_gto_thc_drpa_grad_dz(ldft_gto_thc* t, const double* co, int nocc, const double* cv, int nvirt,
                              const double* eps_o, const double* eps_v, const double* omegas, const double* weights,
                              int nomega, double spin_factor, int xring_mode, double* p0_oo, double* p0_vv,
                              double* ec_drpa, double* ec_xring);
int ldft_gto_thc_drpa_grad_dz_uks(ldft_gto_thc* t, const double* co_a, int nocca, const double* cv_a, int nvirta,
                                  const double* eps_oa, const double* eps_va, const double* co_b, int noccb,
                                  const double* cv_b, int nvirtb, const double* eps_ob, const double* eps_vb,
                                  const double* omegas, const double* weights, int nomega, int xring_mode,
                                  double* p0_oo_a, double* p0_vv_a, double* p0_oo_b, double* p0_vv_b,
                                  double* ec_drpa, double* ec_xring);

/* Theorem-3 O(N^3) AO-LS-THC exact Casida/ACFD LR-dRPA GIAO magnetic response kernel.
 * c1_o / c1_v: 3 consecutive col-major (nao x nocc / nao x nvirt) blocks (optional NULL);
 * f1_oo / f1_vv: C-contiguous (3, nocc, nocc) / (3, nvirt, nvirt) antisymmetric blocks (optional NULL);
 * p0_oo / p0_vv: C-contiguous symmetric; p1_oo / p1_vv: C-contiguous (3, n, n) antisymmetric. */
int ldft_gto_thc_nmr_response(ldft_gto_thc* t, const double* co, int nocc, const double* cv, int nvirt,
                              const double* eps_o, const double* eps_v, const double* c1_o, const double* c1_v,
                              const double* f1_oo, const double* f1_vv, const double* omegas, const double* weights,
                              int nomega, double spin_factor, int need_mag, double* p0_oo, double* p0_vv,
                              double* p1_oo, double* p1_vv);
int ldft_gto_thc_nmr_response_uks(ldft_gto_thc* t, const double* co_a, int nocca, const double* cv_a, int nvirta,
                                  const double* eps_oa, const double* eps_va, const double* c1_oa, const double* c1_va,
                                  const double* f1_ooa, const double* f1_vva, const double* co_b, int noccb,
                                  const double* cv_b, int nvirtb, const double* eps_ob, const double* eps_vb,
                                  const double* c1_ob, const double* c1_vb, const double* f1_oob, const double* f1_vvb,
                                  const double* omegas, const double* weights, int nomega, int need_mag,
                                  double* p0_oo_a, double* p0_vv_a, double* p0_oo_b, double* p0_vv_b,
                                  double* p1_oo_a, double* p1_vv_a, double* p1_oo_b, double* p1_vv_b);

/* TenXC v7: three-range cusp-free short-range meta-GGA XC (decoupled omega_x, omega_c_lo, omega_c_hi, c_mr_os)
 * and fused O(N^3)/O(N^4) Analytic-Nlam=0 Dyson LR-RPA+F_xc + VarPro Laplace sigma^2-MR,OS-MP2 correlation. */
int ldft_gto_vxc_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo, double omega_c_hi,
                    double c_mr_os, const double* x, const double* y, int ncol, double* v, double* exc, double* nelec);
int ldft_gto_vxc_uks_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                        double omega_c_hi, double c_mr_os, const double* xa, const double* ya, int ncola,
                        const double* xb, const double* yb, int ncolb, double* va, double* vb, double* exc,
                        double* nelec);
int ldft_gto_vxc_giao_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                         double omega_c_hi, double c_mr_os, const double* x, const double* y, int ncol, double* v);
int ldft_gto_vxc_giao_uks_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                             double omega_c_hi, double c_mr_os, const double* xa, int na, const double* xb, int nb,
                             double* va, double* vb);
int ldft_gto_vxc_giao_current_rhs_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                                     double omega_c_hi, double c_mr_os, const double* x, int ncol, const double* l_oo,
                                     double* v_curr);
int ldft_gto_fxc_apply_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                          double omega_c_hi, double c_mr_os, const double* dx, const double* dy, int ncol_d, double h,
                          int proj_right, double* v);
int ldft_gto_fxc_giao_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                         double omega_c_hi, double c_mr_os, const double* dm_delta, double h, double* v);
/* Optional single-device v8 real-Z inner action, after fxc_set_ref. All matrices column-major.
 * co, dx, v: nao x occ. ready=0 if cache cannot fit; occ=0 releases it. Not a physical residual. */
int ldft_gto_fxc_inner_v8(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                          double omega_c_hi, double c_mr_os, const double* co, int occ, int* ready);
int ldft_gto_fxc_inner_apply_v8(ldft_gto* g, const double* dx, int occ, double* v);
/* Symmetric dm: nao x nao. For magnetic=0 right=Co and v=A0 Co. Otherwise right=[Co, Co1x,y,z]
 * and v=[A0 Co, A0 Co1x,y,z, A1x,y,z Co], blocks of nao x occ. ready=0 if scratch cannot fit. */
int ldft_gto_fxc_project_v8(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                            double omega_c_hi, double c_mr_os, const double* dm, const double* right, int occ,
                            int magnetic, double h, double* v, int* ready);
/* Shared-window pair, same right/output convention. First supply normalized unrelaxed
 * dm and receive 5*npts grid directions. Then supply normalized Cx (nao x occ)
 * and the ratio ||dm_unrel||/||dm_rel|| with those same directions on the same grid. */
int ldft_gto_fxc_project_v10(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                             double omega_c_hi, double c_mr_os, const double* dm_or_cx, const double* right, int occ,
                             int magnetic, double h, double* v, int* ready, double* points, int npts, double ratio);
int ldft_gto_xc_grad_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                        double omega_c_hi, double c_mr_os, const double* x, int ncol, int natm, const double* atoms,
                        const int* ao_atom, const int* owner, const double* vol, const double* radii_a, double* grad,
                        double* exc);
int ldft_gto_xc_grad_uks_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                            double omega_c_hi, double c_mr_os, const double* xa, int na, const double* xb, int nb,
                            int natm, const double* atoms, const int* ao_atom, const int* owner, const double* vol,
                            const double* radii_a, double* grad, double* exc);
int ldft_gto_xc_grad_relaxed_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                                double omega_c_hi, double c_mr_os, const double* x, int ncol, const double* p_corr,
                                double h, int natm, const double* atoms, const int* ao_atom, const int* owner,
                                const double* vol, const double* radii_a, double* grad, double* exc);
int ldft_gto_xc_grad_relaxed_uks_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                                    double omega_c_hi, double c_mr_os, const double* xa, int na, const double* xb,
                                    int nb, const double* pa_corr, const double* pb_corr, double h, int natm,
                                    const double* atoms, const int* ao_atom, const int* owner, const double* vol,
                                    const double* radii_a, double* grad, double* exc);
/* out_e[6] = {ec_drpa, ec_dyson, ec_mr_os, ec_os_hi, ec_os_lo, x_min}; out_t[4] = {t_grid, t_bia, t_dyson, t_mros}. */
int ldft_gto_v7_corr(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                     const double* eps_o_act, const double* eps_v, const double* points, int npoints, double omega_lo,
                     double omega_hi, double sigma2, const double* omegas, const double* weights, int nomega,
                     int ozaki_slices, double* out_e, double* out_t);
int ldft_gto_v7_corr_ex(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                        const double* eps_o_act, const double* eps_v, const double* points, int npoints,
                        double omega_lo, double omega_hi, double sigma2, const double* omegas, const double* weights,
                        int nomega, int ozaki_slices, int fxc_mode, double pgg_rho_cut, double* out_e, double* out_t);
int ldft_gto_v7_corr_uks(ldft_gto* g, const double* co_a_full, int nocca_full, int ncore_a, const double* cv_a,
                         int nvirta, const double* eps_oa_act, const double* eps_va, const double* co_b_full,
                         int noccb_full, int ncore_b, const double* cv_b, int nvirtb, const double* eps_ob_act,
                         const double* eps_vb, const double* points, int npoints, double omega_lo, double omega_hi,
                         double sigma2, const double* omegas, const double* weights, int nomega, int ozaki_slices,
                         double* out_e, double* out_t);
int ldft_gto_v7_corr_uks_ex(ldft_gto* g, const double* co_a_full, int nocca_full, int ncore_a, const double* cv_a,
                            int nvirta, const double* eps_oa_act, const double* eps_va, const double* co_b_full,
                            int noccb_full, int ncore_b, const double* cv_b, int nvirtb, const double* eps_ob_act,
                            const double* eps_vb, const double* points, int npoints, double omega_lo, double omega_hi,
                            double sigma2, const double* omegas, const double* weights, int nomega, int ozaki_slices,
                            int fxc_mode, double pgg_rho_cut, double* out_e, double* out_t);
/* Strict O(N^3), O(N^2)-VRAM AO-LS-THC TenXC v7 post-SCF correlation (RKS & UKS) reusing thc built on fit_j. */
int ldft_gto_thc_v7_corr(ldft_gto* g, ldft_gto_thc* thc, const double* co_full, int nocc_full, int ncore,
                         const double* cv, int nvirt, const double* eps_o_act, const double* eps_v,
                         const double* points, int npoints, double omega_lo, double omega_hi, double sigma2,
                         const double* omegas, const double* weights, int nomega, int ozaki_slices, int fxc_mode,
                         double pgg_rho_cut, double* out_e, double* out_t);
int ldft_gto_thc_v7_corr_uks(ldft_gto* g, ldft_gto_thc* thc, const double* co_a_full, int nocca_full, int ncore_a,
                             const double* cv_a, int nvirta, const double* eps_oa_act, const double* eps_va,
                             const double* co_b_full, int noccb_full, int ncore_b, const double* cv_b, int nvirtb,
                             const double* eps_ob_act, const double* eps_vb, const double* points, int npoints,
                             double omega_lo, double omega_hi, double sigma2, const double* omegas,
                             const double* weights, int nomega, int ozaki_slices, int fxc_mode, double pgg_rho_cut,
                             double* out_e, double* out_t);
/* Detailed telemetry from the most recent v7 correlation call on handle g:
 * timings_d[14] = {t_grid, t_bia, t_dyson, t_mros, t_thc_ao_build, t_vfac, t_pi0, t_pi0_factor, t_x_build, t_syevd,
 *                  t_trace, t_drpa, t_pgg_setup, t_pgg_eval};
 * counts_i[12]  = {nbatches, bmax, ntau, ri_panels, ri_passes, pgg_method, pgg_n_act, pgg_r_used, pgg_r_cap,
 *                  thc_nmu, thc_solver_mode, tiled_ri};
 * arena_hw[5]   = {arena_hw_start, arena_hw_grid, arena_hw_bia, arena_hw_dyson, arena_hw_mros}. */
int ldft_gto_v7_last_stats(ldft_gto* g, double* timings_d, int nt_d, int* counts_i, int nc_i,
                           unsigned long long* arena_hw, int nhw);
/* Native GPU O(N^3)/O(N^4) TenXC v7 analytic GIAO NMR & nuclear-gradient response (RKS, single fit_j pass). */
int ldft_gto_v7_nmr_response(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                             const double* eo_act, const double* ev, const double* b0_ia, const double* b1_ia,
                             const double* f1_oo_act, const double* f1_vv, const double* points, int npoints,
                             const double* omegas, const double* weights, int nomega, double omega_lo, double omega_hi,
                             double c_mr_os, double sigma2, int fxc_mode, double pgg_rho_cut, int ralda_mode,
                             int include_dyson, int include_mros, int need_mag, int ozaki_slices, double* p0_oo,
                             double* p0_vv, double* gam0, double* p1_oo, double* p1_vv, double* gam1, double* m_v_lo,
                             double* m_v_hi, double* out_e);
/* Extended TenXC v7 analytic response returning optional m_k_aux = dE_dyson/dK_aux (naux x naux symmetric). */
int ldft_gto_v7_nmr_response_ex(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv,
                                int nvirt, const double* eo_act, const double* ev, const double* b0_ia,
                                const double* b1_ia, const double* f1_oo_act, const double* f1_vv, const double* points,
                                int npoints, const double* omegas, const double* weights, int nomega, double omega_lo,
                                double omega_hi, double c_mr_os, double sigma2, int fxc_mode, double pgg_rho_cut,
                                int ralda_mode, int include_dyson, int include_mros, int need_mag, int ozaki_slices,
                                double* p0_oo, double* p0_vv, double* gam0, double* p1_oo, double* p1_vv, double* gam1,
                                double* m_v_lo, double* m_v_hi, double* m_k_aux, double* out_e);
/* Exact analytic orbital and explicit nuclear derivatives of Tr[G_K @ F_x^PGG(R, C_o)] (RKS Iso-PGG / Full-PGG). */
int ldft_gto_v7_pgg_grad_rks(ldft_gto* g, const double* co_full, int nocc_full, const double* points, int npoints,
                             const int* owner, const double* vol, int natm, const double* atoms, const int* ao_atom,
                             const int* aux_atom, const double* radii_a, double omega_lo, int fxc_mode,
                             double pgg_rho_cut, const double* g_k_aux, double* v_pgg_ao, double* grad_atoms);
/* Exact gauge-invariant GIAO 0th- and 1st-order magnetic orbital derivatives of Tr[G_K @ F_x^PGG(B, C_o)] (RKS). */
int ldft_gto_v7_pgg_nmr_rks(ldft_gto* g, const double* co_full, int nocc_full, const double* c1_o,
                            const double* ao_centers, const double* points, int npoints, double omega_lo, int fxc_mode,
                            double pgg_rho_cut, int current_mgga, const double* g_k_aux, double* v_pgg_0,
                            double* v_pgg_1);
/* Strict O(N^3)-time, O(N^2)-VRAM AO-LS-THC TenXC v7 analytic nuclear-gradient & GIAO NMR response (RKS). */
int ldft_gto_thc_v7_response_rks(ldft_gto* g, ldft_gto_thc* thc, const double* co_full, int nocc_full, int ncore,
                                 const double* cv, int nvirt, const double* eo_act, const double* ev,
                                 const double* c1_full, const double* f1_oo_act, const double* f1_vv,
                                 const double* points, int npoints, const double* omegas, const double* weights,
                                 int nomega, double omega_lo, double omega_hi, double c_mr_os, double sigma2,
                                 int fxc_mode, double pgg_rho_cut, int ralda_mode, int include_dyson, int include_mros,
                                 int need_mag, int ozaki_slices, int mr_mode, const int* thc_owner,
                                 const double* thc_vol, int natm,
                                 const double* atoms, const int* ao_atom, double* p0_oo, double* p0_vv, double* l0_ai,
                                 double* l0_ic, double* x_oo_act, double* y_ov, double* y_vv, double* p1_oo,
                                 double* p1_vv, double* l1_ai, double* l1_ic, double* m_v_lo, double* m_v_hi,
                                 double* m_k_aux, double* l_j_aux, double* grad_df_ao, double* grad_df_aux,
                                 double* grad_thc_atoms, double* out_e);

/* TenXC v7.2 / v8 opt-in physics extensions (two-scale SR exchange + ring_diff / log_rpa OS-MR + 1A-i SOSEX):
 * - ldft_gto_set_v72_xc configures opt-in (x_sr2_scale, omega_x2, mr_mode_xc) applied by all ldft_gto_*_v7 grid calls.
 * - ldft_gto_set_v8_xc additionally sets mr_beta > 0 for mr_mode_xc == 4 (Log-RPA OS-MR).
 * - ldft_gto_*_v72* forward explicit mr_mode (0=legacy v7 signed sigma2, 3=ring_diff, 4=log_rpa with mr_beta in sigma2)
 *   with zero ABI change to existing v7/v7.2 APIs.
 * - ldft_gto_[thc_]v8_corr_uks additionally accept s_ao + sosex_mode (0=none, 1=vh_res_w2) and write out_e[6] = ec_sosex. */
int ldft_gto_set_v72_xc(ldft_gto* g, double x_sr2_scale, double omega_x2, int mr_mode_xc);
int ldft_gto_set_v8_xc(ldft_gto* g, double x_sr2_scale, double omega_x2, int mr_mode_xc, double mr_beta);
/* TenXC v9, beta=0.85, omega_lo=0.45, omega_hi=2.60. Zero eta selects the v8 complement. */
int ldft_gto_set_v9_xc(ldft_gto* g, double x_sr2_scale, double omega_x2, double mr_eta);
/* Host point probe: out[8] = UEG increment per eta (Ha/electron), d_rs, d_z, SR energy per volume, d_a,d_b,d_sigma,d_tau. */
int ldft_test_v9_ueg(double ra, double rb, double sigma, double tau, double mr_eta, double* out);
int ldft_gto_v72_corr(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                     const double* eps_o_act, const double* eps_v, const double* points, int npoints, double omega_lo,
                     double omega_hi, double sigma2, const double* omegas, const double* weights, int nomega,
                     int ozaki_slices, int fxc_mode, double pgg_rho_cut, int mr_mode, double* out_e, double* out_t);
int ldft_gto_v72_corr_uks(ldft_gto* g, const double* co_a_full, int nocca_full, int ncore_a, const double* cv_a,
                         int nvirta, const double* eps_oa_act, const double* eps_va, const double* co_b_full,
                         int noccb_full, int ncore_b, const double* cv_b, int nvirtb, const double* eps_ob_act,
                         const double* eps_vb, const double* points, int npoints, double omega_lo, double omega_hi,
                         double sigma2, const double* omegas, const double* weights, int nomega, int ozaki_slices,
                         int fxc_mode, double pgg_rho_cut, int mr_mode, double* out_e, double* out_t);
int ldft_gto_v8_corr_uks(ldft_gto* g, const double* co_a_full, int nocca_full, int ncore_a, const double* cv_a,
                         int nvirta, const double* eps_oa_act, const double* eps_va, const double* co_b_full,
                         int noccb_full, int ncore_b, const double* cv_b, int nvirtb, const double* eps_ob_act,
                         const double* eps_vb, const double* points, int npoints, double omega_lo, double omega_hi,
                         double sigma2, const double* omegas, const double* weights, int nomega, int ozaki_slices,
                         int fxc_mode, double pgg_rho_cut, int mr_mode, const double* s_ao, int sosex_mode,
                         double* out_e, double* out_t);
int ldft_gto_thc_v72_corr(ldft_gto* g, ldft_gto_thc* thc, const double* co_full, int nocc_full, int ncore,
                         const double* cv, int nvirt, const double* eps_o_act, const double* eps_v,
                         const double* points, int npoints, double omega_lo, double omega_hi, double sigma2,
                         const double* omegas, const double* weights, int nomega, int ozaki_slices, int fxc_mode,
                         double pgg_rho_cut, int mr_mode, double* out_e, double* out_t);
int ldft_gto_thc_v72_corr_uks(ldft_gto* g, ldft_gto_thc* thc, const double* co_a_full, int nocca_full, int ncore_a,
                             const double* cv_a, int nvirta, const double* eps_oa_act, const double* eps_va,
                             const double* co_b_full, int noccb_full, int ncore_b, const double* cv_b, int nvirtb,
                             const double* eps_ob_act, const double* eps_vb, const double* points, int npoints,
                             double omega_lo, double omega_hi, double sigma2, const double* omegas,
                             const double* weights, int nomega, int ozaki_slices, int fxc_mode, double pgg_rho_cut,
                             int mr_mode, double* out_e, double* out_t);
int ldft_gto_thc_v8_corr_uks(ldft_gto* g, ldft_gto_thc* thc, const double* co_a_full, int nocca_full, int ncore_a,
                             const double* cv_a, int nvirta, const double* eps_oa_act, const double* eps_va,
                             const double* co_b_full, int noccb_full, int ncore_b, const double* cv_b, int nvirtb,
                             const double* eps_ob_act, const double* eps_vb, const double* points, int npoints,
                             double omega_lo, double omega_hi, double sigma2, const double* omegas,
                             const double* weights, int nomega, int ozaki_slices, int fxc_mode, double pgg_rho_cut,
                             int mr_mode, const double* s_ao, int sosex_mode, double* out_e, double* out_t);
int ldft_gto_v72_nmr_response(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                             const double* eo_act, const double* ev, const double* b0_ia, const double* b1_ia,
                             const double* f1_oo_act, const double* f1_vv, const double* points, int npoints,
                             const double* omegas, const double* weights, int nomega, double omega_lo, double omega_hi,
                             double c_mr_os, double sigma2, int fxc_mode, double pgg_rho_cut, int ralda_mode,
                             int include_dyson, int include_mros, int need_mag, int ozaki_slices, int mr_mode,
                             double* p0_oo, double* p0_vv, double* gam0, double* p1_oo, double* p1_vv, double* gam1,
                             double* m_v_lo, double* m_v_hi, double* m_k_aux, double* out_e);
/* Single-pack restricted RI: B and Gamma stay on device. c1 contains three
 * column-major C' blocks. Lagrangians share the ldft_gto_gamma_lagrangian_nmr layout. */
int ldft_gto_v10_nmr_projected(ldft_gto* g, const double* co, int nocc, int ncore, const double* cv, int nv,
                              const double* eo, const double* ev, const double* c1, const double* centres,
                              const double* f1_oo, const double* f1_vv, const double* om, const double* wt, int nq,
                              double lo, double hi, double c_mr, double beta, int ralda, int oz,
                              double* p0_oo, double* p0_vv, double* p1_oo, double* p1_vv,
                              double* l0_ai, double* l1_ai, double* l0_ic, double* l1_ic,
                              double* energy, double* e_omega, double* de_dw);

int ldft_gto_v8_nmr_response(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                             const double* eo_act, const double* ev, const double* b0_ia, const double* b1_ia,
                             const double* f1_oo_act, const double* f1_vv, const double* points, int npoints,
                             const double* omegas, const double* weights, int nomega, double omega_lo, double omega_hi,
                             double c_mr_os, double sigma2, int fxc_mode, double pgg_rho_cut, int ralda_mode,
                             int include_dyson, int include_mros, int need_mag, int ozaki_slices, int mr_mode,
                             double* p0_oo, double* p0_vv, double* gam0, double* p1_oo, double* p1_vv, double* gam1,
                             double* m_v_lo, double* m_v_hi, double* m_k_aux, double* out_e, double* out_e_omega,
                             double* out_de_dw);
int ldft_gto_v8_thc_response_rks(ldft_gto* g, ldft_gto_thc* thc, const double* co_full, int nocc_full, int ncore,
                                 const double* cv, int nvirt, const double* eo_act, const double* ev,
                                 const double* c1_full, const double* f1_oo_act, const double* f1_vv,
                                 const double* points, int npoints, const double* omegas, const double* weights,
                                 int nomega, double omega_lo, double omega_hi, double c_mr_os, double sigma2,
                                 int fxc_mode, double pgg_rho_cut, int ralda_mode, int include_dyson, int include_mros,
                                 int need_mag, int ozaki_slices, int mr_mode, const int* thc_owner,
                                 const double* thc_vol, int natm, const double* atoms, const int* ao_atom,
                                 double* p0_oo, double* p0_vv, double* l0_ai, double* l0_ic, double* x_oo_act,
                                 double* y_ov, double* y_vv, double* p1_oo, double* p1_vv, double* l1_ai,
                                 double* l1_ic, double* m_v_lo, double* m_v_hi, double* m_k_aux, double* l_j_aux,
                                 double* grad_df_ao, double* grad_df_aux, double* grad_thc_atoms, double* out_e,
                                 double* out_e_omega, double* out_de_dw);

/* v9 post-SCF: the final argument is per-call eta, independent of SCF fit state.
 * Nonzero eta requires log_rpa (mr_mode=4), |eta| < 9/32, beta in sigma2. */
int ldft_gto_v9_corr(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                     const double* eps_o_act, const double* eps_v, const double* points, int npoints, double omega_lo,
                     double omega_hi, double sigma2, const double* omegas, const double* weights, int nomega,
                     int ozaki_slices, int fxc_mode, double pgg_rho_cut, int mr_mode, double* out_e, double* out_t, double mr_eta);
int ldft_gto_v9_corr_uks(ldft_gto* g, const double* co_a_full, int nocca_full, int ncore_a, const double* cv_a,
                         int nvirta, const double* eps_oa_act, const double* eps_va, const double* co_b_full,
                         int noccb_full, int ncore_b, const double* cv_b, int nvirtb, const double* eps_ob_act,
                         const double* eps_vb, const double* points, int npoints, double omega_lo, double omega_hi,
                         double sigma2, const double* omegas, const double* weights, int nomega, int ozaki_slices,
                         int fxc_mode, double pgg_rho_cut, int mr_mode, const double* s_ao, int sosex_mode,
                         double* out_e, double* out_t, double mr_eta);
int ldft_gto_thc_v9_corr(ldft_gto* g, ldft_gto_thc* thc, const double* co_full, int nocc_full, int ncore,
                         const double* cv, int nvirt, const double* eps_o_act, const double* eps_v,
                         const double* points, int npoints, double omega_lo, double omega_hi, double sigma2,
                         const double* omegas, const double* weights, int nomega, int ozaki_slices, int fxc_mode,
                         double pgg_rho_cut, int mr_mode, double* out_e, double* out_t, double mr_eta);
int ldft_gto_thc_v9_corr_uks(ldft_gto* g, ldft_gto_thc* thc, const double* co_a_full, int nocca_full, int ncore_a,
                             const double* cv_a, int nvirta, const double* eps_oa_act, const double* eps_va,
                             const double* co_b_full, int noccb_full, int ncore_b, const double* cv_b, int nvirtb,
                             const double* eps_ob_act, const double* eps_vb, const double* points, int npoints,
                             double omega_lo, double omega_hi, double sigma2, const double* omegas,
                             const double* weights, int nomega, int ozaki_slices, int fxc_mode, double pgg_rho_cut,
                             int mr_mode, const double* s_ao, int sosex_mode, double* out_e, double* out_t, double mr_eta);
int ldft_gto_v9_nmr_response(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                             const double* eo_act, const double* ev, const double* b0_ia, const double* b1_ia,
                             const double* f1_oo_act, const double* f1_vv, const double* points, int npoints,
                             const double* omegas, const double* weights, int nomega, double omega_lo, double omega_hi,
                             double c_mr_os, double sigma2, int fxc_mode, double pgg_rho_cut, int ralda_mode,
                             int include_dyson, int include_mros, int need_mag, int ozaki_slices, int mr_mode,
                             double* p0_oo, double* p0_vv, double* gam0, double* p1_oo, double* p1_vv, double* gam1,
                             double* m_v_lo, double* m_v_hi, double* m_k_aux, double* out_e, double* out_e_omega,
                             double* out_de_dw, double mr_eta);
int ldft_gto_v9_thc_response_rks(ldft_gto* g, ldft_gto_thc* thc, const double* co_full, int nocc_full, int ncore,
                                 const double* cv, int nvirt, const double* eo_act, const double* ev,
                                 const double* c1_full, const double* f1_oo_act, const double* f1_vv,
                                 const double* points, int npoints, const double* omegas, const double* weights,
                                 int nomega, double omega_lo, double omega_hi, double c_mr_os, double sigma2,
                                 int fxc_mode, double pgg_rho_cut, int ralda_mode, int include_dyson, int include_mros,
                                 int need_mag, int ozaki_slices, int mr_mode, const int* thc_owner,
                                 const double* thc_vol, int natm, const double* atoms, const int* ao_atom,
                                 double* p0_oo, double* p0_vv, double* l0_ai, double* l0_ic, double* x_oo_act,
                                 double* y_ov, double* y_vv, double* p1_oo, double* p1_vv, double* l1_ai,
                                 double* l1_ic, double* m_v_lo, double* m_v_hi, double* m_k_aux, double* l_j_aux,
                                 double* grad_df_ao, double* grad_df_aux, double* grad_thc_atoms, double* out_e,
                                 double* out_e_omega, double* out_de_dw, double mr_eta);
int ldft_gto_set_nmr_fast_opts(ldft_gto* g, int f32_int3c, int f32_giao_xc, double v_rank_thr);
#ifdef __cplusplus
}
#endif

#endif
