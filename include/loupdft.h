/* LoupDFT C interface.
 *
 * Every function returns 0 on success. On failure it returns a non-zero code and
 * ldft_last_error() gives the message (per thread).
 *
 * Units: Hartree atomic units (energies in Ha, lengths in Bohr) unless a parameter says otherwise.
 * Arrays are C-ordered (last index fastest); complex arrays are interleaved (re, im).
 */
#ifndef LOUPDFT_H
#define LOUPDFT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LOUPDFT_VERSION_MAJOR 0
#define LOUPDFT_VERSION_MINOR 1
#define LOUPDFT_VERSION_PATCH 0

const char* ldft_version(void);
const char* ldft_last_error(void);

/* ---- Test hooks (operator-level gates; not a stable interface) ------------------------ */

/* Batched dense 3D FFT of [batch][n1][n2][n3] complex data. direction: +1 inverse (exp(+i)),
 * -1 forward (exp(-i)); both unnormalised. single: 0 complex128, 1 complex64. */
int ldft_test_fft3d(int n1, int n2, int n3, int batch, int direction, int single, const void* in, void* out);

/* Sum of f(i) = x[i] * y[i] over n doubles through the device reduction (checks parallel_for / reduce_sum). */
int ldft_test_reduce_dot(int64_t n, const double* x, const double* y, double* result);

#ifdef __cplusplus
}
#endif
#endif /* LOUPDFT_H */
