// Layer 1 (numerics): unified GPU one-electron external-potential engine over contracted Gaussians.
//
// Evaluates exact Gaussian-smeared Coulomb potentials erf(zeta_a |r - R_a|) / |r - R_a| (zeta_a == 0: bare 1/r),
// dipole potentials (grad_{R_a} erf(zeta_a r_a)/r_a), electric fields, electrostatic Hessians (and traceless
// spin-dipole hyperfine tensors when zeta_a == 0), GIAO magnetic-field derivatives H^(1,B), QM Pulay nuclear
// gradients, single-center auxiliary Gaussian Coulomb integrals for O(N_aux N_MM) Lagrange charge-constrained
// RI far-field embedding, and local Gaussian Pauli repulsive wall integrals/GIAO/gradients.
//
// References:
//   - Rys, Dupuis, King, J. Chem. Phys. 65, 111 (1976) (Rys quadrature & 2D/1D recurrences).
//   - Gill & Adamson, Chem. Phys. Lett. 261, 105 (1996); Ahlrichs, PCCP 8, 3072 (2006) (erf-attenuated Rys).
//   - York & Karplus, J. Phys. Chem. A 103, 11060 (1999) (Gaussian-blurred surface charges).
//   - Laio, VandeVondele, Rothlisberger, J. Chem. Phys. 116, 6941 (2002) (smeared QM/MM electrostatics).
//   - Helgaker, Jorgensen, Olsen, Molecular Electronic-Structure Theory (Wiley, 2000), Ch. 9.
#pragma once

#include <vector>

#include "core/device.hpp"
#include "core/types.hpp"
#include "numerics/gto_coulomb.hpp"

namespace ldft::gto {

constexpr int kExtMaxL = 6;       // maximum orbital / auxiliary angular momentum supported (s..i)
constexpr int kExtFastMaxL = 2;   // register-specialized fast path for shell pairs with la <= 2 && lb <= 2

// Device view of a Gaussian basis (shells, primitives, column-major ncart x nsph c2s matrix).
struct ExtBasis {
  const Shell* shells = nullptr;    // device: nshell shells (Shell::cart populated)
  const double* exps = nullptr;     // device: primitive exponents
  const double* coefs = nullptr;    // device: primitive radial-normalized coefficients
  const double* c2s = nullptr;      // device: ncart x nsph column-major Cartesian-to-spherical matrix
  const int* shell_atom = nullptr;  // device: nshell QM atom indices (required for nuclear gradients)
  int nshell = 0;
  int ncart = 0;
  int nsph = 0;
};

// Pre-screened unordered shell pairs (a >= b) on device; the first nsmall pairs satisfy la <= kExtFastMaxL && lb <= kExtFastMaxL.
struct ExtPairs {
  const int* a = nullptr;
  const int* b = nullptr;
  int npair = 0;
  int nsmall = 0;
};

// Host helper: builds screened unordered shell pairs (a >= b), placing la <= kExtFastMaxL && lb <= kExtFastMaxL first.
// When two_center_only is true, skips pairs whose shell centers coincide (for GIAO magnetic derivatives).
// Returns nsmall.
int build_ext_pairs(const std::vector<Shell>& shells, const std::vector<double>& exps,
                    const std::vector<double>& coefs, bool two_center_only, std::vector<int>& out_a,
                    std::vector<int>& out_b);

// Symmetric external potential matrix (nsph x nsph, row/col-major identical):
//   V_ext[mu, nu] = -sum_a [ q_a <mu| erf(zeta_a r_a)/r_a |nu>
//                          + p_a . <mu| grad_{R_a} (erf(zeta_a r_a)/r_a) |nu> ]
// coords: device (nsites, 3) row-major (Bohr); charges: device (nsites) or nullptr;
// dipoles: device (nsites, 3) row-major or nullptr; zetas: device (nsites) or nullptr (0 = bare 1/r).
// v_out: device (nsph x nsph), overwritten.
// Optional fused Pauli wall (ext1e_vmat, ext1e_giao_h1, ext1e_grad_qm): when pauli_amps and pauli_betas are given
// (device, nsites each), the same pass over shell pairs also adds V_pauli = sum_a A_a exp(-beta_a |r - R_a|^2)
// (see ext1e_pauli_vmat_giao) to the output; sites with A_a == 0 carry no wall. MM-site gradients of the wall
// still come from ext1e_pauli_grad.
void ext1e_vmat(Device& dev, const ExtBasis& orb, const ExtPairs& pairs, const double* rys, const double* coords,
                const double* charges, const double* dipoles, const double* zetas, int nsites, double* v_out,
                const double* pauli_amps = nullptr, const double* pauli_betas = nullptr);

// Electronic electrostatic potential, electric field, and optional 3x3 Hessian at external sites:
//   phi_out[a]         = -sum_{mu,nu} D_{mu,nu} <mu| erf(zeta_a r_a)/r_a |nu>
//   efield_out[a, i]   = -d/dR_{a,i} phi_out[a]  = +sum_{mu,nu} D_{mu,nu} <mu| d/dR_{a,i} (erf(zeta_a r_a)/r_a) |nu>
//   hess_out[a, c]     = d_i d_j phi_out[a] in order (xx, xy, xz, yy, yz, zz)
// Note: when zeta_a == 0, the traceless part -(hess_out - (1/3) tr(hess_out) I) is the exact spin-dipole tensor
// <mu| (3 r_i r_j - r^2 delta_ij) / r^5 |nu> contracted with D (and tr(hess_out) = +4 pi rho_e(R_a)).
// Any of phi_out, efield_out, hess_out may be nullptr if not requested.
void ext1e_phi_field(Device& dev, const ExtBasis& orb, const ExtPairs& pairs, const double* rys, const double* dm_sph,
                     const double* coords, const double* zetas, int nsites, double* phi_out, double* efield_out,
                     double* hess_out);

// ext1e_phi_field for several uniform Gaussian probe widths in one pass over shell pairs (site-parallel layout for
// la, lb <= 2 pairs, the per-site kernel for higher L). widths_zeta: host array of nwidths (1..4) exponents
// (<= 0: bare 1/r). Outputs (device, width-major, overwritten, each nullable): phi_out (nwidths x nsites),
// efield_out (nwidths x nsites x 3), hess_out (nwidths x nsites x 6). Pair chunks are summed in a fixed order,
// so results are bitwise reproducible (they agree with ext1e_phi_field to rounding).
void ext1e_phi_field_multi(Device& dev, const ExtBasis& orb, const ExtPairs& pairs, const double* rys,
                           const double* dm_sph, const double* coords, const double* widths_zeta, int nwidths,
                           int nsites, double* phi_out, double* efield_out, double* hess_out);

// Antisymmetric GIAO magnetic-field derivative of V_ext (3 x nsph x nsph, C row-major [x, mu, nu]):
//   h1_out[x, mu, nu] = +1/2 [(R_mu - R_nu) x <mu| r V_ext(r) |nu>]_x
// Matches LoupDFT molecular_nmr.py h1 sign convention. pairs_2c must contain only 2-center pairs (R_a != R_b).
void ext1e_giao_h1(Device& dev, const ExtBasis& orb, const ExtPairs& pairs_2c, const double* rys, const double* coords,
                   const double* charges, const double* dipoles, const double* zetas, int nsites, double* h1_out,
                   const double* pauli_amps = nullptr, const double* pauli_betas = nullptr);

// Exact QM-atom Pulay nuclear gradient d/dR_I Tr[D V_ext] (natm x 3, C row-major, overwritten).
// Requires orb.shell_atom != nullptr.
void ext1e_grad_qm(Device& dev, const ExtBasis& orb, const ExtPairs& pairs, const double* rys, const double* dm_sph,
                   const double* coords, const double* charges, const double* dipoles, const double* zetas, int nsites,
                   int natm, double* grad_out, const double* pauli_amps = nullptr,
                   const double* pauli_betas = nullptr);

// Single-center auxiliary Gaussian contraction from external sites (O(N_aux N_MM)):
//   v_aux_out[P] = sum_a [ q_a <P| erf(zeta_a r_a)/r_a> + p_a . <P| grad_{R_a} (erf(zeta_a r_a)/r_a)> ]
// v_aux_out: device (aux.nsph), overwritten.
void aux_v_from_sites(Device& dev, const ExtBasis& aux, const double* rys, const double* coords, const double* charges,
                      const double* dipoles, const double* zetas, int nsites, double* v_aux_out);

// Single-center auxiliary Gaussian potential, electric field, and optional Hessian at sites for fitted density c_aux:
//   phi_out[a]       = -sum_P c_aux[P] <P| erf(zeta_a r_a)/r_a>
//   efield_out[a, i] = -d/dR_{a,i} phi_out[a]
//   hess_out[a, c]   = d_i d_j phi_out[a] in order (xx, xy, xz, yy, yz, zz)
// Any of phi_out, efield_out, hess_out may be nullptr.
void aux_eval_phi_field(Device& dev, const ExtBasis& aux, const double* rys, const double* c_aux, const double* coords,
                        const double* zetas, int nsites, double* phi_out, double* efield_out, double* hess_out);

// Exact QM aux-center nuclear gradient of E = -sum_P c_aux[P] v_aux[P] (natm x 3, C row-major, overwritten).
// Requires aux.shell_atom != nullptr.
void aux_grad_qm_from_sites(Device& dev, const ExtBasis& aux, const double* rys, const double* c_aux,
                            const double* coords, const double* charges, const double* dipoles, const double* zetas,
                            int nsites, int natm, double* grad_out);

// Strictly local Gaussian Pauli repulsive wall V_pauli(r) = sum_a amps[a] exp(-betas[a] |r - coords[a]|^2):
// Exact closed-form 3-Gaussian overlap matrix v_out (nsph x nsph, optional) and exact GIAO magnetic derivative
// h1_out (3 x nsph x nsph C row-major, optional; pairs_2c used for h1 if v_out == nullptr, else skips 1-center).
void ext1e_pauli_vmat_giao(Device& dev, const ExtBasis& orb, const ExtPairs& pairs, const double* coords,
                           const double* amps, const double* betas, int nsites, double* v_out, double* h1_out);

// Exact QM and MM nuclear gradients of Tr[D V_pauli] (grad_qm_out: natm x 3, grad_mm_out: nsites x 3, either nullable).
void ext1e_pauli_grad(Device& dev, const ExtBasis& orb, const ExtPairs& pairs, const double* dm_sph,
                      const double* coords, const double* amps, const double* betas, int nsites, int natm,
                      double* grad_qm_out, double* grad_mm_out);

// Cartesian overlap block of two bases, bra shells (orb) x ket shells (consecutive in ket_shells, their first
// Cartesian function at ket_shells[0].cart). Column-major (orb.ncart x ncart_ket) per component, overwritten:
//   What::Overlap  1 component:  <m|k>
//   What::Moment   3 components: <m| r |k>, r from the coordinate origin
//   What::GradBra  3 components: d<m|k>/dR_m
enum class CrossWhat { Overlap, Moment, GradBra };
void ext1e_cross(Device& dev, const ExtBasis& orb, const Shell* ket_shells, const double* ket_exps,
                 const double* ket_coefs, int nket_shell, int ncart_ket, CrossWhat what, double* out);

}  // namespace ldft::gto
