// Layer 3 (operators): the Kohn-Sham Hamiltonian applied to wavefunctions, all (k, spin) channels at once,
// in single or double precision (R = float or double).
//
//   H psi = (|k+G|^2 / 2) psi + FFT[ V_eff,s(r) IFFT[psi] ] + B_k D B_k^H psi
//           + (1/2) sum_a (k+G)_a FFT[ v_tau,s(r) IFFT[(k+G)_a psi] ]          (meta-GGA functionals)
//
// The last term is -(1/2) div (v_tau grad psi) with v_tau = d e_xc / d tau. Written with the gradients it
// costs three more pairs of transforms per wavefunction. Since (k+G).(k+G') = (|k+G|^2 + |k+G'|^2 -
// |G-G'|^2) / 2, the same matrix is, with T = |k+G|^2 / 2,
//
//   (1/2) [ v_tau (T psi) + T (v_tau psi) ] + (1/4) (lap v_tau) psi,
//
// which needs psi and T psi on the grid and two forward transforms: two pairs for the whole local part,
// with the field A = V_eff + (1/4) lap v_tau made once per potential. The Laplacian is taken on the
// density sphere (-|G|^2 there); every G - G' of two wavefunction plane waves lies in it and the grid holds
// it without folding, so the two forms agree to rounding (tests/test_mgga.py). The paired form is the
// default; the gradient form remains for comparison (set_tau_form).
//
// With a gamma_half basis (real wavefunctions at the single k-point Gamma, stored on half the sphere) the
// local part packs two wavefunctions into one complex transform, or a wavefunction and its T psi for the
// meta-GGA term (one pair of transforms per wavefunction for the whole local part), and the projector
// products are real GEMMs (wave_gemm).
//
// Wavefunctions are [nks][nband][npw_pad] with ks = spin * nk + k. The local part runs in chunks of
// wavefunctions through batched 3D FFTs; the non-local part is two strided batched GEMMs per spin.
// Padded plane-wave slots of the result are zero. The potential and the kinetic energies are held in
// double precision and rounded where a single-precision wavefunction meets them.
#pragma once
#include <memory>

#include "core/comm.hpp"
#include "core/device.hpp"
#include "crystal/pw_basis.hpp"
#include "operators/nonlocal.hpp"
#include "operators/ortho_atomic.hpp"
#include "operators/rho_grid.hpp"
#include "operators/wave_fft.hpp"

namespace ldft {

class RealSpaceProjectors;

class Hamiltonian {
 public:
  Hamiltonian(Device& dev, WaveFft& wfft, const NonlocalProjectors& nl, int nspin);

  int nspin() const { return nspin_; }
  int nks() const { return nspin_ * basis_.nk(); }
  bool has_overlap() const { return nl_.has_overlap(); }
  const PwBasis& basis() const { return basis_; }
  const NonlocalProjectors& nonlocal() const { return nl_; }

  // One-channel solve: set_potential receives the selected spin's field. Use the same physical
  // spin for the coupling matrices (notably DFT+U) even though the wave block starts at channel 0.
  void set_active_spin(int spin) {
    LDFT_REQUIRE(nks() == 1 && (spin == 0 || spin == 1), "active spin requires one Hamiltonian channel");
    active_spin_ = spin;
  }
  int active_spin() const { return active_spin_; }

  // The local potential to apply: veff[nspin][nfft] on the device, and for a meta-GGA functional
  // vtau[nspin][nfft] = d e_xc / d tau_s. The pointers are kept, and with a vtau the field
  // A = veff + (1/4) lap vtau is made here: call again whenever the fields' contents change.
  void set_potential(const double* veff, const double* vtau = nullptr);
  bool has_tau() const { return vtau_ != nullptr; }
  const double* veff() const { return veff_; }
  const double* vtau() const { return vtau_; }
  // The meta-GGA term in its paired form (default) or with Cartesian gradients; set before set_potential.
  void set_tau_form(bool paired) { tau_paired_ = paired; }
  bool tau_paired() const { return tau_paired_; }
  // The field that multiplies psi(r) in apply_local: veff, or A in the paired meta-GGA form.
  const double* local_field() const { return vtau_ && tau_paired_ ? prepared_ : veff_; }
  // The means of veff and of v_tau per spin, [nspin][2] on the device (zero without a v_tau; made by
  // set_potential). Between plane waves the diagonal of the local part is T (1 + <v_tau>) + <veff>: the
  // Laplacian term of the paired form has no mean. The eigensolvers' search directions use it
  // (EigenOptions::precond_eta).
  const double* field_means() const { return means_; }
  // out = FFT[ v(r) IFFT[x] ] for any real field v[nspin][nfft] (device): what a change v of the local
  // potential adds to H x. No kinetic term; padded slots are zero. With dvtau, v is a change of
  // local_field() in the paired form and the change dvtau of v_tau is applied with it.
  template <class R>
  void apply_potential(const Cplx<R>* x, Cplx<R>* out, int nband, const double* v, const double* dvtau = nullptr);
  // A second projector set applied like the pseudopotential's (the Hubbard shells of DFT+U); null: none.
  // ortho: the orthogonalisation of orthogonalised atomic projectors (their forces and stress), else null
  void set_hubbard(const NonlocalProjectors* hub, const OrthoAtomic* ortho = nullptr) {
    hub_ = hub;
    hub_ortho_ = ortho;
  }
  const NonlocalProjectors* hubbard() const { return hub_; }
  const OrthoAtomic* hubbard_ortho() const { return hub_ortho_; }
  // int v_tau,s(r) sum_n w_n Re[d_a psi_n^* d_b psi_n](r) d^3r summed over spins, as six components
  // (xx, yy, zz, yz, xz, xy): the strain derivative of the kinetic energy density, times -1. Zero without
  // a v_tau.
  //
  // With q = k+G, q' = k+G' and D = G - G': q_a q'_b + q_b q'_a = q_a q_b + q'_a q'_b - D_a D_b, so the
  // tensor is sum_n w_n sum_G q_a q_b Re[c_G^* (v_tau psi_n)(G)] + (1/2) int rho_w d_a d_b v_tau with
  // rho_w = sum_n w_n |psi_n|^2: one transform pair per wavefunction for all six components, and two
  // transforms of fields per spin (paired form). The gradient form transforms the three gradients there
  // and back.
  void tau_strain(const c64* x, const double* weight, int nband, double* out6) const;
  void tau_strain_gradient(const c64* x, const double* weight, int nband, double* out6) const;

  // hx = H x for x[nks][nband][npw_pad].
  template <class R>
  void apply(const Cplx<R>* x, Cplx<R>* hx, int nband);
  // Parts, for tests and energies: kinetic + local only, and non-local only (added into hx).
  template <class R>
  void apply_local(const Cplx<R>* x, Cplx<R>* hx, int nband);
  template <class R>
  void add_nonlocal(const Cplx<R>* x, Cplx<R>* hx, int nband);
  // sum_v weight[v] <x_v| T + V_nl |x_v> in double precision (weight [nks][nband] on the device): with the
  // local field's term, int v rho, the band energy of the vectors without their eigenvalues. Norm-conserving
  // projectors; no meta-GGA kinetic term or Hubbard projectors (the caller checks). Synchronises.
  double kinetic_nonlocal_energy(const c64* x, const double* weight, int nband);
  // sx = S x = x + B q B^H x, the overlap of ultrasoft data sets (a copy of x without one).
  template <class R>
  void apply_s(const Cplx<R>* x, Cplx<R>* sx, int nband);
  // y = S^-1 x by Woodbury (x == y allowed; a copy without an overlap). Per atom q_a = U_a L_a U_a^T,
  // keeping the eigenvalues above 1e-12 of the atom's largest (q may be indefinite or singular); with
  // C = B U, S = 1 + C L C^H and
  //   S^-1 = 1 - B K B^H,  K = U (L^-1 + U^T P U)^-1 U^T,  P = B^H B per k-point.
  // L^-1 + U^T P U is Hermitian and invertible (S is positive definite) but may be indefinite, so it is
  // inverted through its eigen-decomposition. K [nk][nproj][nproj] is kept and rebuilt when the projectors'
  // version changes. enable_s_inv allocates it (persistent arena memory: call outside any ArenaScope, at
  // setup); apply_s_inv without it fails. Double precision.
  // with_single: also keep K rounded to single precision, for apply_s_inv on single-precision vectors
  // (the projectors must have their single-precision table).
  void enable_s_inv(bool with_single = false);
  template <class R>
  void apply_s_inv(const Cplx<R>* x, Cplx<R>* y, int nband);
  // The largest number of negative eigenvalues of S over the k-points (from the inertia of the Woodbury
  // matrix; builds K if stale). PAW data sets can have an indefinite S on the plane-wave basis (JTH 1.1
  // silicon: one direction per atom at -0.004, at any cutoff): H x = eps S x then has complex eigenvalue
  // pairs, and S^-1 H is no operator to filter with. Solvers that only ever work in the span of the
  // bands (LOBPCG) do not notice.
  int s_negative_directions();
  // (internal, public for device lambdas) rebuild K
  void build_s_inv();
  // hx += B D B^H x for one projector set
  template <class R>
  void add_projectors(const NonlocalProjectors& nl, const Cplx<R>* x, Cplx<R>* hx, int nband);

  i64 napply() const { return napply_; }  // wavefunctions H was applied to so far

  // Several GPUs splitting the bands (PLAN.md section 15, stage B): every rank holds all wavefunctions and
  // calls apply / apply_potential with the same arguments; each transforms its own range of bands
  // [nband q / G, nband (q + 1) / G) of every channel and the results are gathered over the group, so that
  // every rank gets the whole product. Calls with fewer bands than ranks run whole on every rank. Null: off.
  void set_band_split(Comm* c) { split_ = c; }
  Comm* band_split() const { return split_; }

  // CUDA Graphs (ScfOptions::cuda_graphs): apply() records its kernels, transforms and products as a graph
  // the second time it meets the same arguments (pointers, band count, precision, scratch offset, fields,
  // projector sets, GEMM emulation) and replays the graph from then on: one launch instead of tens to
  // hundreds, the host no longer in between. The contents of the fields and coupling matrices are read at
  // replay; a new pointer is a new key. Off with the profiler (its timers synchronise) and in the arena's
  // checked mode; a capture that fails turns the option off for this operator and runs the product as usual.
  void set_graphs(bool on);
  // The pseudopotential's projectors applied in real space (RealSpaceProjectors; null: reciprocal space).
  // Real wavefunctions at Gamma, norm-conserving; the Hubbard projectors stay reciprocal.
  void set_real_space(const RealSpaceProjectors* rs) { rs_ = rs; }
  const RealSpaceProjectors* real_space() const { return rs_; }
  // hx += B D B^H x through the real-space projectors
  template <class R>
  void add_projectors_rs(const Cplx<R>* x, Cplx<R>* hx, int nband);
  int graphs_captured() const;
  i64 graph_replays() const { return graph_replays_; }

  // The local operator for real wavefunctions on the half sphere (gamma_half basis): a multiplicative
  // field a and optionally a vtau in the paired form, with or without the kinetic term.
  template <class R>
  void apply_gamma(const Cplx<R>* x, Cplx<R>* out, int nband, const double* a, const double* vtau, bool kinetic);
  // out = FFT[a IFFT[x]] + (1/2) (FFT[vtau IFFT[T x]] + T FFT[vtau IFFT[x]]) (+ T x): the paired form with
  // any two fields (public only because device lambdas may not sit in private members)
  template <class R>
  void apply_paired(const Cplx<R>* x, Cplx<R>* out, int nband, const double* a, const double* vtau, bool kinetic);
  // Complex wavefunctions on pruned grids, the transforms along x fused with the product (WaveFft::fused_k):
  // out = [kinetic: T x +] the local product with afield, and with vtau the paired meta-GGA term.
  template <class R>
  void apply_fused_k(const Cplx<R>* x, Cplx<R>* out, int nband, const double* afield, const double* vtau, bool kinetic);

  // A grid of their own for the wavefunctions. Plane waves of one k-point differ by vectors of kinetic
  // energy up to four times the wavefunction cutoff, so the local part of H needs the potential (and v_tau)
  // only on that sphere, and the grid that holds it is enough. With a larger density cutoff (ultrasoft
  // data sets: eight to twelve times) the fields live on a finer grid: set_potential then carries them to
  // the small one, and the local part is applied by `on_small`, a Hamiltonian on that grid (fourth
  // external review, 28 Nov 2026: 15 to 24% of an SCF at eight and twelve times the cutoff). Everything
  // else (projectors, tau stress) stays with this object and the fine grid.
  void set_dual(RhoGrid& fine, RhoGrid& small, Hamiltonian& on_small) {
    fine_ = &fine;
    small_ = &small;
    sub_ = &on_small;
    v_small_ = dev_.arena().alloc<double>(static_cast<i64>(nspin_) * small.nfft());
    t_small_ = dev_.arena().alloc<double>(static_cast<i64>(nspin_) * small.nfft());
  }
  bool dual() const { return sub_ != nullptr; }

 private:
  RhoGrid* fine_ = nullptr;
  RhoGrid* small_ = nullptr;
  Hamiltonian* sub_ = nullptr;
  double *v_small_ = nullptr, *t_small_ = nullptr;
  Device& dev_;
  const PwBasis& basis_;
  WaveFft& wfft_;
  const NonlocalProjectors& nl_;
  int nspin_;
  int active_spin_ = 0;
  const double* veff_ = nullptr;
  const double* vtau_ = nullptr;
  double* prepared_ = nullptr;  // A = veff + (1/4) lap vtau [nspin][nfft]
  double* means_ = nullptr;     // [nspin][2]: <veff>, <vtau>
  bool tau_paired_ = true;
  const NonlocalProjectors* hub_ = nullptr;
  const OrthoAtomic* hub_ortho_ = nullptr;
  i64 napply_ = 0;
  Comm* split_ = nullptr;
  bool in_split_ = false;
  // f(xs, os, m) on this rank's bands (copied to a compact block when there are several channels), the
  // results gathered into out; false when the call is not split
  template <class R, class F>
  bool split_bands(const Cplx<R>* x, Cplx<R>* out, int nband, F&& f);
  struct GraphCache;
  struct GraphCacheFree {
    void operator()(GraphCache* c) const;
  };
  std::unique_ptr<GraphCache, GraphCacheFree> graphs_;
  i64 graph_replays_ = 0;
  const RealSpaceProjectors* rs_ = nullptr;
  template <class R>
  bool apply_graph(const Cplx<R>* x, Cplx<R>* hx, int nband);
  c64* sinv_k_ = nullptr;  // [nk][nproj][nproj]
  c32* sinv_k32_ = nullptr;
  unsigned long long sinv_version_ = 0;
  int sinv_negative_ = 0;
};

}  // namespace ldft
