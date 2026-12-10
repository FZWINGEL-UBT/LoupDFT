#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Isolated closed-shell wB97M-D3BJ/def2-TZVPPD, restricted to CHNO.
 * xyz: nat x 3 Bohr; forces: nat x 3 Hartree/Bohr or NULL for energy only.
 * Returns 0 on success; an error is copied to errmsg when space is available.
 */
int ldft_molecular_label(int nat,const int* z,const double* xyz,int charge,int radial_order,
                         double integral_tol,double* energy,double* forces,int* iterations,char* errmsg,size_t errlen);
/* Native RI-JK, spherical def2-universal-jkfit; integral_tol screens AO pair self-norms. */
int ldft_molecular_df_label(int nat,const int* z,const double* xyz,int charge,int radial_order,
                            double integral_tol,double* energy,double* forces,int* iterations,char* errmsg,size_t errlen);
int ldft_molecular_screened_df_label(int nat,const int* z,const double* xyz,int charge,int radial_order,
                                    double integral_tol,double grid_tol,double* energy,double* forces,int* iterations,char* errmsg,size_t errlen);
/* seed: nocc by nsph, row major, occupied orbitals in native real spherical order. */
int ldft_molecular_seeded_df_label(int nat,const int* z,const double* xyz,int charge,int radial_order,
                                  double integral_tol,double grid_tol,const double* seed,int nocc,int nsph,
                                  double* energy,double* forces,int* iterations,char* errmsg,size_t errlen);
#ifdef __cplusplus
}
#endif
