// Layer 3 (operators): wavefunctions between their plane-wave spheres and the real-space grid, in batches,
// in single or double precision (R = float or double).
//
// One work buffer of batch * nfft double-complex elements (at least two grids) is shared by every user
// (Hamiltonian, density) and by both precisions: box<R>() is the same memory seen as [batch][nfft] of
// Cplx<R>. Users that need a wavefunction and a second field of it side by side (psi and T psi of the
// meta-GGA operator) take the buffer as two halves: pair_batch<R>() grids each, the second half starting
// at pair_box<R>(). In single precision each half holds a full batch.
// Wavefunctions are [nks][nband][npw_pad]; a batch is the `nb` wavefunctions starting at flat index w0.
//
// With a gamma_half basis the wavefunctions are real functions, and a complex transform carries two of
// them: box = f_a + i f_b. to_real_gamma fills boxes from the half-sphere coefficients (and their
// conjugates at -G), gamma_gather reads the coefficients of f_a or f_b back from the transform of a box.
#pragma once
#include <algorithm>

#include "core/device.hpp"
#include "crystal/pw_basis.hpp"
#include "numerics/fft3d.hpp"

namespace ldft {

// From a box holding the forward transform of f_a + i f_b (f_a, f_b real): the coefficient of f_a (or of
// f_b, second = true) at the plane wave with box positions idx (G) and cidx (-G), in the scaled half-sphere
// storage (times sqrt(2) except at G = 0, where idx = cidx and the coefficient is real).
template <class R>
LDFT_HD inline Cplx<R> gamma_gather(const Cplx<R>* box, i64 idx, i64 cidx, bool second, bool at_zero) {
  const Cplx<R> a = box[idx], b = box[cidx];
  const Cplx<R> v = second ? Cplx<R>{(a.im + b.im) * R(0.5), (b.re - a.re) * R(0.5)}
                           : Cplx<R>{(a.re + b.re) * R(0.5), (a.im - b.im) * R(0.5)};
  return at_zero ? Cplx<R>{v.re, R(0)} : v * R(1.4142135623730951);
}

// Where the grid value r of box j lives in the work buffer, for a chunk of nbox boxes: box by box,
// [box][nfft], or with the x index outermost, [x][box][ny nz], for pruned transforms.
struct BoxLayout {
  i64 n, yz, nbox;
  bool slab;
  LDFT_HD i64 at(i64 j, i64 r) const { return slab ? (r / yz) * nbox * yz + j * yz + r % yz : j * n + r; }
};

class WaveFft {
 public:
  // shared_box: the work buffer of another WaveFft of the same grid and batch (none: its own)
  WaveFft(Device& dev, const PwBasis& basis, Fft3d& fft, int batch, c64* shared_box = nullptr);
  c64* buffer() const { return box_; }

  int batch() const { return batch_; }
  i64 nfft() const { return n_; }
  template <class R>
  Cplx<R>* box() const {
    return reinterpret_cast<Cplx<R>*>(box_);
  }
  const PwBasis& basis() const { return basis_; }
  Fft3d& fft() { return fft_; }
  template <class R>
  int pair_batch() const {
    return sizeof(R) == sizeof(float) ? batch_ : std::max(1, batch_ / 2);
  }
  template <class R>
  Cplx<R>* pair_box() const {
    return box<R>() + static_cast<i64>(pair_batch<R>()) * n_;
  }

  // box[j][r] = sum_G x[w0 + j][G] exp(i G.r), j < nb  (unnormalised inverse transform)
  template <class R>
  void to_real(const Cplx<R>* x, i64 w0, int nb, int nband);
  // box[j][r] = sum_G (k+G)_axis x[w0 + j][G] exp(i G.r): -i times the derivative of the wavefunction
  // along the Cartesian axis (times sqrt(Omega) exp(-i k.r))
  template <class R>
  void to_real_grad(const Cplx<R>* x, i64 w0, int nb, int nband, int axis);
  // forward transform of box<R>[0..nb) in place (unnormalised)
  template <class R>
  void to_recip(int nb);
  // box[j] as to_real, and pair_box[j][r] = sum_G (|k+G|^2 / 2) x[w0 + j][G] exp(i G.r), j < nb <= pair_batch
  template <class R>
  void to_real_pair(const Cplx<R>* x, i64 w0, int nb, int nband);
  // forward transforms of box<R>[0..nb) and pair_box<R>[0..nb)
  template <class R>
  void to_recip_pair(int nb);
  // gamma_half basis: the transforms of to_real_gamma / to_recip_gamma skip the x slabs outside the
  // wavefunction sphere (set_pruning; on by default when at least a quarter of the slabs is empty). The
  // boxes of a chunk are then laid out as layout(nbox) says, also for the plain layout.
  void set_pruning(bool on) {
    slab_ = on && gamma_mx_ >= 0 && 4 * (2 * gamma_mx_ + 1) <= 3 * fft_.n1();
    kslab_ = on && gamma_mx_ < 0 && 4 * (2 * k_mx_ + 1) <= 3 * fft_.n1();
  }
  bool pruned() const { return slab_; }
  BoxLayout layout(int nbox) const {
    return {n_, static_cast<i64>(fft_.n2()) * fft_.n3(), nbox, slab_};
  }
  // The transforms along x of a pruned chunk in registers, fused with the local product (fused_x_local):
  // mode 0 never, 1 in single precision, 2 in both precisions (the default). Needs pruning and a line
  // length with a generated kernel. The caller then asks to_real_gamma / to_recip_gamma for the y-z part
  // alone (yz_only) and transforms along x itself.
  void set_fused(int mode) { fused_mode_ = mode; }
  template <class R>
  bool fused() const {
    return slab_ && fused_ok_ && (fused_mode_ >= 2 || (fused_mode_ == 1 && sizeof(R) == sizeof(float)));
  }
  // The fused x transforms with each line split across 4 or 2 lanes (fused_x_coop_supported): one thread's
  // registers hold a whole line otherwise, and long lines spill (single precision from about 80 samples,
  // double from about 45). Mode 0 never, 1 from the lengths that spill (single precision >= 80, double
  // >= 48), 2 for every length that can be split.
  void set_coop(int mode) { coop_mode_ = mode; }
  template <class R>
  bool coop() const {
    const int n = fft_.n1();
    if (coop_mode_ <= 0 || !coop_ok_) return false;
    return coop_mode_ >= 2 || n >= (sizeof(R) == sizeof(float) ? 80 : 48);
  }
  int gamma_mx() const { return gamma_mx_; }
  // Complex wavefunctions (any k-points): the fused transforms are the only pruned path. to_slabs lays a
  // chunk out [x][box][ny nz], one box per wavefunction or two (psi, T psi) with pair, scatters the
  // coefficients and runs the y-z transforms of the occupied slabs |m_x| <= slab_mx(); from_slabs runs
  // them back. The transforms along x are the caller's (fused_x_local, fused_x_pair).
  template <class R>
  bool fused_k() const {
    return kslab_ && fused_ok_ && (fused_mode_ >= 2 || (fused_mode_ == 1 && sizeof(R) == sizeof(float)));
  }
  int slab_mx() const { return k_mx_; }
  // sel (device, optional): the chunk's wavefunctions are sel[w0 .. w0 + nb) instead of w0 .. w0 + nb.
  template <class R>
  void to_slabs(const Cplx<R>* x, i64 w0, int nb, int nband, bool pair, const i64* sel = nullptr);
  template <class R>
  void from_slabs(int nbox);
  // forward transform of the nbox boxes filled by to_real_gamma (and multiplied on the grid)
  template <class R>
  void to_recip_gamma(int nbox, bool yz_only = false);
  // gamma_half basis: real functions packed into boxes. with_kinetic = false: box[p] = psi_a + i psi_b for
  // the pair a = w0 + 2 p, b = a + 1 (nb wavefunctions fill (nb + 1) / 2 boxes; an odd last one stands
  // alone). with_kinetic = true: box[j] = psi + i (T psi) for wavefunction w0 + j, T = |G|^2 / 2.
  template <class R>
  void to_real_gamma(const Cplx<R>* x, i64 w0, int nb, int nband, bool with_kinetic, bool yz_only = false);
  // out[r] += scale * (lap f)(r) for a real field f[nfft], the Laplacian taken on the density sphere
  // (-|G|^2 there, nothing outside). Uses the first grid of the buffer.
  void add_laplacian(const double* f, double* out, double scale);

 private:
  Device& dev_;
  const PwBasis& basis_;
  Fft3d& fft_;
  int batch_;
  i64 n_;
  int gamma_mx_ = -1;  // gamma_half: the largest |m_x| of the wavefunction sphere
  bool slab_ = false;
  int k_mx_ = 0;        // complex wavefunctions: the largest |m_x| over the spheres of all k-points
  bool kslab_ = false;  // ... and whether their grids are pruned (fused transforms only)
  bool fused_ok_ = false;  // a generated kernel exists for the grid's x length
  int fused_mode_ = 2;
  bool coop_ok_ = false;   // ... and a lane-split one
  int coop_mode_ = 1;
  c64* box_;
};

}  // namespace ldft
