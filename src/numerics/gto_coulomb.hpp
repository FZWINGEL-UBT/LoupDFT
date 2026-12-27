// Layer 1 (numerics): two- and three-centre Coulomb integrals over contracted Cartesian Gaussians, by Rys
// quadrature (gto_rys.hpp), on the device.
//
// A shell: Cartesian monomials x^i y^j z^k (i + j + k = l, PySCF / libcint order: i descending, then j)
// times sum_p c_p exp(-a_p r^2) about its centre; the coefficients c_p carry the radial normalisation and
// `fac` any further per-shell factor (libcint's 1/(2 sqrt pi) for s and sqrt(3/(4 pi)) for p reproduce its
// Cartesian integrals). (ab|c) = int a(r1) b(r1) c(r2) / |r1 - r2|. A shell with one primitive of exponent 0
// and coefficient 1 stands for the constant 1, which turns (ab|c) into (a|c).
#pragma once

#include "core/device.hpp"
#include "core/types.hpp"

#include <vector>

namespace ldft::gto {

 constexpr int kMaxLPair = 12;  // la + lb of a pair
 constexpr int kMaxLAux = 8;    // l of the third shell
 constexpr int kCompactLOrb = 3;
 constexpr int kCompactLAux = 4;

struct Shell {
  double center[3];
  double fac;
  int l, nprim, prim, cart;  // primitives at prim (exps[], coefs[]); first Cartesian function's index
};

struct Triple {
  int a, b, c;
};

// Primitive products for lower-triangle orbital shell pairs. Each offset
// starts an A-major, B-minor run shared by all auxiliary shells in the pass.
struct GaussianProduct {
  double p, kab, center[3];
};

struct ProductCache {
  const int* offsets = nullptr;
  const GaussianProduct* warp = nullptr;
  const GaussianProduct* small = nullptr;
};

// out[ia * sa + ib * sb + ic * sc] = (ia ib | ic) for the Cartesian functions of each listed shell triple,
// ia / ib / ic the functions' indices (shell.cart + component); rys: the device copy of rys_table().
// mirror_ab: also writes out[ib * sa + ia * sb + ic * sc] (list each unordered pair of one basis once).
// nsmall: the first nsmall triples have l_a + l_b + l_c <= kSmallL and run one per thread (order_small_first).
// compact: caller guarantees l_a, l_b <= kCompactLOrb and l_c <= kCompactLAux for every triple.
// Both entry points use the reduced warp tables only for omega == 0.
// omega == 0: standard 1/r_12; omega > 0: long-range erf(omega * r_12) / r_12;
// omega < 0: short-range erfc(|omega| * r_12) / r_12 = 1/r_12 - erf(|omega| * r_12) / r_12
// via exact Rys modification (Gill & Adamson, CPL 261, 105 (1996); Ahlrichs, PCCP 8, 3072 (2006)):
// theta = omega^2 / (rho + omega^2), T_eff = rho * theta * |P - C|^2, prefactor *= sqrt(theta), u_eff = theta * u.
void coulomb_3c(Device& dev, const Shell* shells, const double* exps, const double* coefs, const double* rys,
                const Triple* triples, int ntriples, double* out, i64 sa, i64 sb, i64 sc, bool mirror_ab = false,
                int nsmall = 0, double omega = 0.0, bool compact = false, ProductCache cache = {}, bool f32 = false);
// (ia r_d ib | ic) = (ia (r - B)_d ib | ic) + B_d (ia ib | ic), d = x, y, z (needs l_a + l_b + 1 <= kMaxLPair).
// Symmetric in the two orbital indices. Supply lower-triangular shell pairs;
// each component holds packed lower triangles by columns starting at auxiliary c0.
// Optional ordinary integral output: full Cartesian stride, lower shell pairs,
// same c0. The order used for the raised integrals also integrates the scalar.
constexpr i64 cart_pairs(i64 nc) { return nc * (nc + 1) / 2; }
// Optional pair_off / pair_stride slice the packed lower-triangular orbital-pair axis to a contiguous
// column-shell chunk [pair_off, pair_off + pair_stride) for bounded-VRAM AO-pair-blocked GIAO streaming.
void coulomb_3c_r(Device& dev, const Shell* shells, const double* exps, const double* coefs, const double* rys,
                  const Triple* triples, int ntriples, double* out, int nc, int c0, i64 component_stride,
                  int nsmall, double omega, bool compact, double* scalar = nullptr, ProductCache cache = {},
                  i64 pair_off = 0, i64 pair_stride = 0, bool f32 = false);

// Nuclear derivatives of the same integrals by differentiating the Gaussians,
//   d/dA_x (ia ib|ic) = 2 alpha (ia+1_x ib|ic) - a_x (ia-1_x ib|ic),
//   d/dB_x (ia ib|ic) = 2 beta (ia ib+1_x|ic) - b_x (ia ib-1_x|ic)
// (e.g. Helgaker, Jorgensen, Olsen, Molecular Electronic-Structure Theory, Wiley 2000, section 9.2), the
// raised a by the horizontal recurrence (ia+1_x ib| = (ia ib+1_x| - (A - B)_x (ia ib|: one Rys table with b
// raised by one serves both. out[d][ia * sa + ib * sb + ic * sc] = d/dA_d; with_b: also
// out[d][ib * sa + ia * sb + ic * sc] = d/dB_d (the derivative by the centre of the function written first).
// The derivative by C follows from translational invariance.
// nsmall: the first nsmall triples have l_a + l_b + l_c <= kSmallLIp and run one per thread (order_small_first).
// omega == 0: 1/r_12; omega > 0: erf(omega * r_12)/r_12; omega < 0: erfc(|omega| * r_12)/r_12
// via Gill & Adamson (1996) / Ahlrichs (2006) Rys modification (same as coulomb_3c).
void coulomb_3c_ip(Device& dev, const Shell* shells, const double* exps, const double* coefs, const double* rys,
                   const Triple* triples, int ntriples, double* const out[3], i64 sa, i64 sb, i64 sc, bool with_b,
                   int nsmall = 0, double omega = 0.0);

// GPU-screened pair-loop 3c Coulomb-J contractions (zero 3c tensor storage, zero CPU triple lists, zero atomics in
// build, warp-chunked reduction in fit). Processes pairs k in [0, njp) and aux shells c in [0, naux_sh) where
// u_lo <= bound(k, c) < u_hi.
void coulomb_3c_j_fit_pairs(Device& dev, const Shell* shells, int norb_sh, int naux_sh, const double* exps,
                            const double* coefs, const double* rys, const float* rys_f32, const int* jp_a,
                            const int* jp_b, const double* q_pair, const double* dmax, int njp, const double* q_aux,
                            const double* d_cart, int nco, double* v_cart, double u_lo, double u_hi, bool f32);
void coulomb_3c_j_build_pairs(Device& dev, const Shell* shells, int norb_sh, int naux_sh, const double* exps,
                              const double* coefs, const double* rys, const float* rys_f32, const int* jp_a,
                              const int* jp_b, const double* q_pair, int njp, const double* cmax, double cmax_max,
                              const double* c_cart, int nco, double* j_cart, double u_lo, double u_hi, bool f32);

constexpr int kSmallL = 3;    // l_a + l_b + l_c of the one-thread-per-triple kernel (plain integrals; 4: spills, no gain)
constexpr int kSmallLR = 3;   // the same for coulomb_3c_r (b raised: four outputs per element)
constexpr int kSmallLIp = 4;  // the same for coulomb_3c_ip (4 beats 3: 6.7 vs 7.3 s int3c_ip on ala4, 85% of triples)
// Moves the triples with l_a + l_b + l_c <= lmax to the front (stable); returns their number. shells: host copy.
int order_small_first(std::vector<Triple>& triples, const std::vector<Shell>& shells, int lmax = kSmallL);

}  // namespace ldft::gto
