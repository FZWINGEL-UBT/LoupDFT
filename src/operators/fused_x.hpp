// Layer 3 (operators): the x transforms of the pruned Gamma path in registers, fused with the local product.
//
// The pruned transform of real wavefunctions (Fft3d::slab) runs the y-z transforms on the occupied x slabs
// and then a transform along x over the whole grid, the local potential is applied in a second pass over
// the grid, and a third pass transforms back along x. Here one thread owns a line along x: it loads the
// coefficients of the occupied slabs, transforms them to real space on local variables, multiplies by the
// field and transforms back, so the grid is read and written once and only on its occupied slabs (third
// external review, 28 Nov 2026). The kernels are generated per line length by tools/fftgen/gen_fused_x.py.
#pragma once
#include "core/device.hpp"
#include "core/types.hpp"

namespace ldft {

// Whether a generated kernel exists for lines of length nx.
bool fused_x_supported(int nx);
// Whether lines of length nx can be split across lanes (coop: q = 4 or 2 lanes per line, each with n / q of
// the samples in its registers, the first stage across the lanes by warp shuffles; even lengths >= 40).
bool fused_x_coop_supported(int nx);

// Optional shared-memory 108 x 108 y-z transform of the occupied x slabs of a Gamma grid.
bool try_plane_fft108(const Device& dev, c32* box, int nbox, int mx, bool inverse);

// nbox grids laid out [x][box][ny nz] whose y-z transforms are done, so that along x they hold the
// coefficients on the slabs |m_x| <= mx (the other slabs are neither read nor written). In place: inverse
// transform along x, product with the prepared field at every grid point, forward transform (unnormalised:
// the field carries the 1 / N of the pair). field[nfields][n] holds (a, t) per grid point, n = nx yz;
// grid j takes the field (first + j) / per_field (the spin of its wavefunction).
//   paired: the sample is psi + i T psi  ->  (a psi + t T psi) + i t psi   (real wavefunction with the
//           meta-GGA term, t = v_tau / 2)
//   otherwise: a times the sample (two real wavefunctions psi_a + i psi_b, or one complex one)
// coop: the lines split across lanes (needs fused_x_coop_supported(nx)).
template <class R>
void fused_x_local(const Device& dev, int nx, Cplx<R>* box, int nbox, i64 yz, int mx, const Cplx<R>* field, i64 n,
                   i64 first, i64 per_field, bool paired, bool coop = false);

// The density of nbox complex wavefunctions whose y-z transforms are done (the grids laid out
// [x][box][ny nz], the coefficients on the slabs |m_x| <= mx): the inverse transform along x of each line in
// registers, and w[j] |psi_j(r)|^2 added in double precision to partial density j % ngroup, w[nbox] on the
// device. Partial 0 is rho[n], partial g > 0 is part[g - 1][n] (n = nx yz). Each partial's lines belong to
// one thread, which adds its grids in order: no atomics, and the same sums bit for bit from run to run.
template <class R>
void fused_x_density(const Device& dev, int nx, const Cplx<R>* box, int nbox, i64 yz, int mx, double* rho,
                     double* part, int ngroup, const double* w, bool coop = false);

// The same with the meta-GGA term: nb pairs of grids (psi_j, T psi_j) laid out [x][2 j + which][ny nz] add
// w[j] |psi_j|^2 to the partial densities (rho, rpart) and w[j] Re(psi_j^* T psi_j) to those of tau (tau,
// tpart), partial j % ngroup. One thread per line (no lane-split variant).
template <class R>
void fused_x_density_pair(const Device& dev, int nx, const Cplx<R>* box, int nb, i64 yz, int mx, double* rho,
                          double* rpart, double* tau, double* tpart, int ngroup, const double* w);

// Real wavefunctions (gamma_half), nbox grids laid out [x][box][ny nz] as above. Without tau grid j is
// psi_a + i psi_b and adds w[2 j] psi_a^2 + w[2 j + 1] psi_b^2; with tau it is psi + i T psi and adds
// w[2 j] psi^2 to the density, w[2 j] psi (T psi) to tau. Partial j % ngroup as above: rho, then part; tau,
// then tpart. w[2 nbox] on the device.
template <class R>
void fused_x_density_gamma(const Device& dev, int nx, const Cplx<R>* box, int nbox, i64 yz, int mx, double* rho,
                           double* part, double* tau, double* tpart, int ngroup, const double* w, bool coop = false);

// Complex wavefunctions with the meta-GGA term: nb pairs of grids (psi_j, T psi_j) laid out
// [x][2 j + which][ny nz]. In place:  psi -> a psi + t T psi,  T psi -> t psi  (the two lines of a (y, z)
// exchange their samples inside a warp). Pair j takes the field (first + j) / per_field.
template <class R>
void fused_x_pair(const Device& dev, int nx, Cplx<R>* box, int nb, i64 yz, int mx, const Cplx<R>* field, i64 n,
                  i64 first, i64 per_field);

}  // namespace ldft
