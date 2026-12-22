/* GPU one-electron external-potential engine, implicit solvation (SwIG C-PCM / COSMO / IEF-PCM / SS(V)PE,
 * O(N) ddCOSMO / ddPCM), and variational Thole-damped induced-dipole Polarizable Embedding.
 *
 * All quantities are in atomic units (Bohr, Hartree, elementary charge e).
 * Matrices: symmetric (nao x nao) are identical in row/col-major; antisymmetric GIAO H1 (3 x nao x nao)
 * and coordinate/gradient arrays (N x 3), Hessian arrays (N x 6: xx, xy, xz, yy, yz, zz) are C row-major.
 * Returns 0 on success or a non-zero error code (message via ldft_last_error). */
#ifndef LOUPDFT_SOLV_H
#define LOUPDFT_SOLV_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ldft_solv ldft_solv;

/* Create/destroy self-contained solvation & external-potential handle (acquires a pooled GPU Device).
 * Shell arrays follow loupdft_gto.h conventions: shell_int (nshell x 3: [l, nprim, prim_off]),
 * shell_dbl (nshell x 4: [x, y, z, fac]), c2s (ncart x nsph, row-major), shell_atom (nshell ints).
 * ao_centers: (nao x 3) row-major atom coordinates per AO (optional, required for ddCOSMO GIAO).
 * Auxiliary basis is optional (pass nauxshell = 0 if unused). arena_mib <= 0 selects default (256 MiB). */
int ldft_solv_create(int nshell, const int* shell_int, const double* shell_dbl, const double* exps,
                     const double* coefs, const double* c2s, const int* shell_atom, int nao, const double* ao_centers,
                     int nauxshell, const int* aux_int, const double* aux_dbl, const double* aux_exps,
                     const double* aux_coefs, const double* aux_c2s, const int* aux_shell_atom, int naux,
                     double arena_mib, ldft_solv** out);

void ldft_solv_free(ldft_solv* h);

/* --- Layer 1: GPU 1e external potential, fields, Hessians, GIAO H1, QM Pulay gradients, RI aux, Pauli wall --- */

/* V_ext[mu, nu] = -sum_a [ q_a <mu| erf(zeta_a r_a)/r_a |nu> + p_a . <mu| grad_{R_a}(erf(zeta_a r_a)/r_a) |nu> ].
 * charges (nsites), dipoles (nsites x 3), zetas (nsites, 0 = bare 1/r) are each nullable. */
int ldft_solv_ext_vmat(ldft_solv* h, int nsites, const double* coords, const double* charges, const double* dipoles,
                       const double* zetas, double* v_out);

/* Electronic electrostatic potential phi_out (nsites), electric field efield_out = -grad phi (nsites x 3),
 * and symmetric Hessian hess_out = d_i d_j phi (nsites x 6: xx,xy,xz,yy,yz,zz). Any output may be NULL. */
int ldft_solv_ext_phi_field(ldft_solv* h, const double* dm, int nsites, const double* coords, const double* zetas,
                            double* phi_out, double* efield_out, double* hess_out);

/* ldft_solv_ext_phi_field for nwidths (1..4) uniform Gaussian probe exponents widths_zeta (<= 0: bare 1/r) in one
 * pass over shell pairs. Width-major outputs, each nullable: phi_out (nwidths x nsites), efield_out
 * (nwidths x nsites x 3), hess_out (nwidths x nsites x 6). */
int ldft_solv_ext_phi_field_multi(ldft_solv* h, const double* dm, int nsites, const double* coords, int nwidths,
                                  const double* widths_zeta, double* phi_out, double* efield_out, double* hess_out);

/* Antisymmetric GIAO H1 (3 x nao x nao, C row-major): +1/2 [(R_mu - R_nu) x <mu| r V_ext(r) |nu>]_x. */
int ldft_solv_ext_giao_h1(ldft_solv* h, int nsites, const double* coords, const double* charges, const double* dipoles,
                          const double* zetas, double* h1_out);

/* Exact QM-atom Pulay nuclear gradient d/dR_I Tr[D V_ext] (natm x 3, C row-major). */
int ldft_solv_ext_grad_qm(ldft_solv* h, const double* dm, int nsites, const double* coords, const double* charges,
                          const double* dipoles, const double* zetas, int natm, double* grad_out);

/* Fused variants: the same single pass over shell pairs also adds the local Gaussian Pauli wall
 * V_pauli(r) = sum_a amps[a] exp(-betas[a] |r - coords[a]|^2) (as ldft_solv_pauli_vmat_giao / the QM part of
 * ldft_solv_pauli_grad). amps and betas (nsites each) are both NULL or both set; sites with amps[a] == 0 carry no wall. */
int ldft_solv_ext_vmat_pauli(ldft_solv* h, int nsites, const double* coords, const double* charges,
                             const double* dipoles, const double* zetas, const double* amps, const double* betas,
                             double* v_out);
int ldft_solv_ext_giao_h1_pauli(ldft_solv* h, int nsites, const double* coords, const double* charges,
                                const double* dipoles, const double* zetas, const double* amps, const double* betas,
                                double* h1_out);
int ldft_solv_ext_grad_qm_pauli(ldft_solv* h, const double* dm, int nsites, const double* coords,
                                const double* charges, const double* dipoles, const double* zetas, const double* amps,
                                const double* betas, int natm, double* grad_out);

/* General external sites ("nucleus + electron cloud"): with zval (nsites, nullable) each site is a bare point
 * nucleus +zval[a] plus a Gaussian cloud of charge charges[a] - zval[a] and exponent zetas[a] that carries the
 * dipole and the Pauli wall (charges = total site charge). zval == NULL gives the plain sites above. */
int ldft_solv_ext_vmat_sites(ldft_solv* h, int nsites, const double* coords, const double* charges,
                             const double* dipoles, const double* zetas, const double* zval, const double* amps,
                             const double* betas, double* v_out);
int ldft_solv_ext_giao_h1_sites(ldft_solv* h, int nsites, const double* coords, const double* charges,
                                const double* dipoles, const double* zetas, const double* zval, const double* amps,
                                const double* betas, double* h1_out);
int ldft_solv_ext_grad_qm_sites(ldft_solv* h, const double* dm, int nsites, const double* coords,
                                const double* charges, const double* dipoles, const double* zetas, const double* zval,
                                const double* amps, const double* betas, int natm, double* grad_out);

/* Single-center auxiliary Gaussian contraction v_aux[P] = sum_a [q_a <P|erf/r> + p_a . grad_C <P|erf/r>]. */
int ldft_solv_aux_v_from_sites(ldft_solv* h, int nsites, const double* coords, const double* charges,
                               const double* dipoles, const double* zetas, double* v_aux_out);

/* Single-center auxiliary Gaussian potential/field/Hessian at sites for fitted density c_aux (naux). */
int ldft_solv_aux_phi_field(ldft_solv* h, const double* c_aux, int nsites, const double* coords, const double* zetas,
                            double* phi_out, double* efield_out, double* hess_out);

/* Exact QM aux-center nuclear gradient of -sum_P c_aux[P] v_aux[P] (natm x 3, C row-major). */
int ldft_solv_aux_grad_qm(ldft_solv* h, const double* c_aux, int nsites, const double* coords, const double* charges,
                          const double* dipoles, const double* zetas, int natm, double* grad_out);

/* Local Gaussian Pauli repulsive wall V_pauli(r) = sum_a amps[a] exp(-betas[a] |r - coords[a]|^2).
 * Either v_out (nao x nao) or h1_out (3 x nao x nao) may be NULL. */
int ldft_solv_pauli_vmat_giao(ldft_solv* h, int nsites, const double* coords, const double* amps, const double* betas,
                              double* v_out, double* h1_out);

/* Exact QM (natm x 3) and MM (nsites x 3) nuclear gradients of Tr[D V_pauli]. Either output may be NULL. */
int ldft_solv_pauli_grad(ldft_solv* h, const double* dm, int nsites, const double* coords, const double* amps,
                         const double* betas, int natm, double* grad_qm_out, double* grad_mm_out);

/* --- Layer 3: SwIG C-PCM / COSMO / IEF-PCM / SS(V)PE --- */

/* method: 0 = C-PCM, 1 = COSMO, 2 = IEF-PCM, 3 = SS(V)PE. swig_mode: 0 = SwIG, 1 = ISWIG. */
int ldft_solv_pcm_setup(ldft_solv* h, int natm, const double* atom_coords, const double* atom_charges,
                        const double* atom_radii, int nleb, const double* leb_xyz, const double* leb_w, double xi_leb,
                        int method, double eps, int swig_mode, int* npts_out);

/* External Gaussian charges and dipoles (each nullable; zetas NULL or 0: point sites) that polarize the continuum with
 * the solute, e.g. embedded solvent inside the cavity. Kept until replaced or until the next setup. */
int ldft_solv_pcm_set_sites(ldft_solv* h, int nsites, const double* coords, const double* charges,
                            const double* dipoles, const double* zetas);

int ldft_solv_pcm_solve(ldft_solv* h, const double* dm, double tol, int max_iter, double* e_out, double* v_out,
                        int* iters_out, double* res_out);

int ldft_solv_pcm_giao_h1(ldft_solv* h, double* h1_out);

int ldft_solv_pcm_grad(ldft_solv* h, const double* dm, double* grad_out);

/* Optional diagnostic readout of converged cavity charges, tessera coordinates, and areas (each nullable). */
int ldft_solv_pcm_get_state(ldft_solv* h, double* q_sym_out, double* coords_out, double* area_out, double* phi_out);

/* --- Layer 3: O(N) ddCOSMO & ddPCM --- */

int ldft_solv_ddcosmo_setup(ldft_solv* h, int natm, const double* atom_coords, const double* atom_charges,
                            const double* atom_radii, int nleb, const double* leb_xyz, const double* leb_w, int lmax,
                            double eta, double eps, int is_ddpcm, int* nexp_out);

int ldft_solv_ddcosmo_set_grid(ldft_solv* h, int ngrid, const double* grid_coords, const double* grid_weights,
                               const int* grid_owner, const double* grid_vol, const double* becke_radii_a);

int ldft_solv_ddcosmo_solve(ldft_solv* h, const double* dm, double tol, int max_iter, double* e_out, double* v_out,
                            int* iters_out, double* res_out);

int ldft_solv_ddcosmo_giao_h1(ldft_solv* h, double* h1_out);

int ldft_solv_ddcosmo_grad(ldft_solv* h, const double* dm, double* grad_out);

/* --- Layer 3: Variational Thole-Damped Polarizable Embedding --- */

/* aniso == 0: alphas_pol is (nsites) isotropic; aniso != 0: (nsites x 6) symmetric (xx,xy,xz,yy,yz,zz).
 * charges, perm_dipoles, mol_ids are each nullable. */
int ldft_solv_pe_setup(ldft_solv* h, int nsites, const double* coords, const double* charges,
                       const double* perm_dipoles, const double* alphas_pol, int aniso, double thole_a,
                       const int* mol_ids, int damp_perm);

int ldft_solv_pe_solve(ldft_solv* h, const double* e_qm, double tol, int max_iter, double* e_ind_out,
                       double* mu_ind_out, int* iters_out, double* res_out);

int ldft_solv_pe_grad(ldft_solv* h, const double* e_qm, const double* hess_qm, double* grad_mm_out);

/* --- Layer 3: Frozen-orbital projector V = sum_k weights[k] |k><k| (exchange repulsion of solvent molecules) --- */

/* nmol molecules with the same nsh_mol shells (layout of ldft_solv_create, nmol * nsh_mol rows) and nocc orbitals
 * each. c_cart: (nmol, nocc, ncart_mol) orbitals in Cartesian functions; weights: (nmol * nocc); centers:
 * (nmol * nocc, 3) origin of each molecule's London phase. */
int ldft_solv_proj_setup(ldft_solv* h, int nmol, int nsh_mol, const int* shell_int, const double* shell_dbl,
                         const double* exps, const double* coefs, int nocc, const double* c_cart,
                         const double* weights, const double* centers);

/* Each output may be NULL: v (nao x nao); h1 (3 x nao x nao), dV/dB; e (nmol * nocc), w_k <k|D|k>; grad_ao
 * (nao x 3), whose sum over an atom's functions is d Tr[D V] / dR of that atom. dm is needed for e and grad_ao. */
int ldft_solv_proj_eval(ldft_solv* h, const double* dm, double* v_out, double* h1_out, double* e_out,
                        double* grad_ao_out);

#ifdef __cplusplus
}
#endif

#endif
