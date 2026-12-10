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

int ldft_gto_create(int nshell, const int* shell_int, const double* shell_dbl, const double* exps,
                    const double* coefs, const double* c2s, int nao, int nauxshell, const int* aux_int,
                    const double* aux_dbl, const double* aux_exps, const double* aux_coefs, const double* aux_c2s,
                    int naux, double arena_gib, ldft_gto** out);
void ldft_gto_free(ldft_gto* g);
/* The auxiliary metric (P|Q), naux x naux. */
int ldft_gto_metric(ldft_gto* g, double* out);
/* B = W (Q|mn) with the fitting matrix W (naux x naux, row-major), e.g. the metric's inverse square root. */
int ldft_gto_build_df(ldft_gto* g, const double* w);
/* J[D]. */
int ldft_gto_coulomb(ldft_gto* g, const double* d, double* j);
/* K of the density X Y^T: sum_P (B_P X)(B_P Y)^T. */
int ldft_gto_exchange(ldft_gto* g, const double* x, const double* y, int ncol, double* k);

#ifdef __cplusplus
}
#endif

#endif
