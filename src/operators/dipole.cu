#include "operators/dipole.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "core/constants.hpp"
#include "core/error.hpp"
#include "core/parallel_for.cuh"

namespace ldft {
namespace {

double wrap01(double x) {
  double y = x - std::floor(x);
  if (y >= 1.0) y = 0.0;
  return y;
}

double lattice_d_perp(const Lattice& lat) {
  const Mat3& B = lat.b();
  const Vec3 b3{{B.m[2][0] / kTwoPi, B.m[2][1] / kTwoPi, B.m[2][2] / kTwoPi}};
  const double b3_norm = norm(b3);
  return b3_norm > 0.0 ? 1.0 / b3_norm : lat.a_len(2);
}

// Largest periodic gap in wrapped frac[:, 2]: returns (gap_start, gap_width).
std::pair<double, double> largest_z_gap(const AtomList& atoms) {
  const int nat = atoms.natoms();
  LDFT_REQUIRE(nat > 0, "dipole correction: no atoms");
  std::vector<double> s(nat);
  for (int a = 0; a < nat; ++a) s[a] = wrap01(atoms.frac()[a][2]);
  std::sort(s.begin(), s.end());
  double best_start = s.back();
  double best_gap = 1.0 + s.front() - s.back();
  for (int i = 0; i + 1 < nat; ++i) {
    const double g = s[i + 1] - s[i];
    if (g > best_gap) {
      best_gap = g;
      best_start = s[i];
    }
  }
  return {best_start, best_gap};
}

// Circular slab center s_c in [0, 1) and minimum-arc ion fractional span d_ion_frac in [0, 1).
std::pair<double, double> circular_slab_center(const AtomList& atoms) {
  const auto [gap_start, gap_width] = largest_z_gap(atoms);
  const double s_vac = gap_start + 0.5 * gap_width;
  const double s_c = wrap01(s_vac + 0.5);
  const double d_ion_frac = std::max(0.0, 1.0 - gap_width);
  return {s_c, d_ion_frac};
}

}  // namespace

double DipoleCorrection::augmentation_radius(const Species& sp) {
  if (!sp.ultrasoft) return 0.0;
  if (sp.aug_cutoff_r > 0.0) return sp.aug_cutoff_r;
  if (sp.iraug > 0 && sp.iraug <= sp.mesh()) return sp.r[sp.iraug - 1];
  const int kk = std::min(sp.kkbeta(), sp.mesh());
  int last_nz = -1;
  for (const auto& qf : sp.qfunc) {
    const int lim = std::min(kk, static_cast<int>(qf.q.size()));
    for (int j = lim - 1; j > last_nz; --j) {
      if (std::fabs(qf.q[j]) > 1e-12) {
        last_nz = j;
        break;
      }
    }
  }
  if (last_nz >= 0) return sp.r[last_nz];
  return kk > 0 ? sp.r[kk - 1] : 0.0;
}

std::size_t DipoleCorrection::arena_bytes(const RhoGrid& grid) {
  const std::size_t n3 = static_cast<std::size_t>(grid.basis().fft_dims()[2]);
  const std::size_t one = ((n3 * sizeof(double)) + 255) & ~std::size_t(255);
  return 2 * one + 512;
}

// Neugebauer & Scheffler (PRB 46, 16067, 1992); Bengtsson (PRB 59, 12301, 1999);
// Quantum ESPRESSO 7.6 PW/src/extfield.f90:67-89.
double DipoleCorrection::saw(double emaxpos, double eopreg, double s) {
  const double y = wrap01(s - emaxpos);
  if (y <= eopreg) return (0.5 - y / eopreg) * (1.0 - eopreg);
  return y - 0.5 * (1.0 + eopreg);
}

double DipoleCorrection::find_auto_emaxpos(const AtomList& atoms, double eopreg) {
  LDFT_REQUIRE(eopreg > 0.0 && eopreg < 1.0, "dipole_eopreg must lie strictly in (0, 1)");
  const auto [gap_start, gap_width] = largest_z_gap(atoms);
  LDFT_REQUIRE(gap_width > eopreg + 1e-6,
               "dipole_emaxpos='auto': largest periodic vacuum gap ("
                   << gap_width << ") must exceed dipole_eopreg (" << eopreg
                   << "); increase cell vacuum along z");
  const double z0 = gap_start + 0.5 * gap_width;
  return wrap01(z0 - 0.5 * eopreg);
}

DipoleCorrection::DipoleCorrection(Device& dev, const RhoGrid& grid, const AtomList& atoms,
                                   const SpeciesTables& tables, DipoleOptions opt,
                                   const std::vector<Species>* species)
    : dev_(dev), opt_(opt) {
  LDFT_REQUIRE(opt_.eopreg > 0.0 && opt_.eopreg < 1.0, "dipole_eopreg must lie strictly in (0, 1)");
  LDFT_REQUIRE(std::isfinite(opt_.eamp), "dipole_eamp must be finite");
  LDFT_REQUIRE(std::isfinite(opt_.emaxpos), "dipole_emaxpos must be finite");
  if (opt_.emaxpos >= 0.0) {
    LDFT_REQUIRE(opt_.emaxpos < 1.0, "dipole_emaxpos must lie in [0, 1) or be negative for auto");
  }

  const Lattice& lat = grid.basis().lattice();
  const Mat3& A = lat.a();
  const double a0 = lat.a_len(0);
  const double a1 = lat.a_len(1);
  const double a2 = lat.a_len(2);
  LDFT_REQUIRE(a0 > 0.0 && a1 > 0.0 && a2 > 0.0, "dipole correction: degenerate lattice");
  LDFT_REQUIRE(std::fabs(A.m[0][2]) <= 1e-8 * a0 && std::fabs(A.m[1][2]) <= 1e-8 * a1 &&
                   std::fabs(A.m[2][0]) <= 1e-8 * a2 && std::fabs(A.m[2][1]) <= 1e-8 * a2 && A.m[2][2] > 0.0,
               "dipole correction requires a0, a1 in the xy-plane and a2 = (0, 0, L_z) with L_z > 0");

  const Mat3& B = lat.b();
  const Vec3 b3{{B.m[2][0] / kTwoPi, B.m[2][1] / kTwoPi, B.m[2][2] / kTwoPi}};
  const double b3_norm = norm(b3);
  LDFT_REQUIRE(b3_norm > 0.0, "dipole correction: degenerate reciprocal lattice");
  n_hat_ = Vec3{{b3[0] / b3_norm, b3[1] / b3_norm, b3[2] / b3_norm}};
  d_perp_ = 1.0 / b3_norm;
  vol_ = lat.volume();

  dims_ = grid.basis().fft_dims();
  nfft_ = grid.nfft();
  LDFT_REQUIRE(dims_[0] > 0 && dims_[1] > 0 && dims_[2] > 0, "dipole correction: invalid FFT grid");

  emaxpos_used_ = (opt_.emaxpos < 0.0) ? find_auto_emaxpos(atoms, opt_.eopreg) : wrap01(opt_.emaxpos);

  if (species != nullptr) {
    aug_radius_.resize(species->size(), 0.0);
    for (std::size_t s = 0; s < species->size(); ++s) aug_radius_[s] = augmentation_radius((*species)[s]);
  }

  const int n3 = dims_[2];
  u_saw_.resize(n3);
  for (int i3 = 0; i3 < n3; ++i3) {
    u_saw_[i3] = saw(emaxpos_used_, opt_.eopreg, static_cast<double>(i3) / static_cast<double>(n3)) * d_perp_;
  }

  Arena& ar = dev_.arena();
  d_u_ = ar.alloc<double>(n3);
  d_planar_ = ar.alloc<double>(n3);
  dev_.upload(d_u_, u_saw_.data(), static_cast<std::size_t>(n3) * sizeof(double));

  update_ions(atoms, tables);
}

void DipoleCorrection::update_ions(const AtomList& atoms, const SpeciesTables& tables,
                                   const std::vector<Species>* species) {
  if (species != nullptr) {
    aug_radius_.resize(species->size(), 0.0);
    for (std::size_t s = 0; s < species->size(); ++s) aug_radius_[s] = augmentation_radius((*species)[s]);
  }
  const int nat = atoms.natoms();
  double dip = 0.0;
  for (int a = 0; a < nat; ++a) {
    const double s = atoms.frac()[a][2];
    const double y = wrap01(s - emaxpos_used_);
    LDFT_REQUIRE(y > opt_.eopreg + 1e-6 && y < 1.0 - 1e-6,
                 "dipole correction: atom " << a << " (frac z = " << s
                                            << ") lies inside the sawtooth jump region [" << emaxpos_used_ << ", "
                                            << (emaxpos_used_ + opt_.eopreg) << "]");
    const int sp_idx = atoms.species()[a];
    if (sp_idx >= 0 && static_cast<std::size_t>(sp_idx) < aug_radius_.size() && aug_radius_[sp_idx] > 0.0) {
      const double dist_hi = (1.0 - y) * d_perp_;
      const double dist_lo = (y - opt_.eopreg) * d_perp_;
      const double clearance = std::min(dist_hi, dist_lo);
      LDFT_REQUIRE(clearance > aug_radius_[sp_idx],
                   "dipole correction: atom " << a << " augmentation sphere (r_aug = " << aug_radius_[sp_idx]
                                              << " Bohr) overlaps the sawtooth jump region (clearance = " << clearance
                                              << " Bohr); increase vacuum or adjust dipole_emaxpos/dipole_eopreg");
    }
    const double zval = tables.zval(sp_idx);
    dip += zval * saw(emaxpos_used_, opt_.eopreg, s) * d_perp_;
  }
  ion_dipole_ = dip;
}

void DipoleCorrection::planar_average_z(Device& dev, const RhoGrid& grid, const double* field_r, int nspin,
                                        bool sum_spins, std::vector<double>& out_n3) {
  LDFT_REQUIRE(nspin == 1 || nspin == 2, "planar_average_z: nspin must be 1 or 2");
  const std::array<int, 3> dims = grid.basis().fft_dims();
  const i64 nxy = static_cast<i64>(dims[0]) * dims[1];
  const int n3 = dims[2];
  const i64 nfft = grid.nfft();
  ArenaScope scope(dev.arena());
  double* d_out = dev.arena().alloc<double>(n3);
  if (nspin == 1) {
    reduce_rows(dev, n3, nxy, [=] __device__(i64 i3, i64 xy) { return field_r[xy * n3 + i3]; }, d_out);
  } else if (sum_spins) {
    reduce_rows(
        dev, n3, nxy,
        [=] __device__(i64 i3, i64 xy) {
          const i64 idx = xy * n3 + i3;
          return field_r[idx] + field_r[nfft + idx];
        },
        d_out);
  } else {
    reduce_rows(
        dev, n3, nxy,
        [=] __device__(i64 i3, i64 xy) {
          const i64 idx = xy * n3 + i3;
          return 0.5 * (field_r[idx] + field_r[nfft + idx]);
        },
        d_out);
  }
  out_n3.resize(n3);
  dev.download(out_n3.data(), d_out, static_cast<std::size_t>(n3) * sizeof(double));
  const double inv_nxy = 1.0 / static_cast<double>(nxy);
  for (int i3 = 0; i3 < n3; ++i3) out_n3[i3] *= inv_nxy;
}

DipoleState DipoleCorrection::evaluate(const double* rtot, std::vector<double>* rho_planar) const {
  const i64 nxy = static_cast<i64>(dims_[0]) * dims_[1];
  const int n3 = dims_[2];
  reduce_rows(dev_, n3, nxy, [=] __device__(i64 i3, i64 xy) { return rtot[xy * n3 + i3]; }, d_planar_);
  std::vector<double> scratch;
  auto& planar = rho_planar ? *rho_planar : scratch;
  planar.resize(n3);
  dev_.download(planar.data(), d_planar_, static_cast<std::size_t>(n3) * sizeof(double));

  const double inv_nxy = 1.0 / static_cast<double>(nxy);
  const double dz_vol = vol_ / static_cast<double>(n3);
  double dip_el = 0.0;
  double q_jump = 0.0;
  for (int i3 = 0; i3 < n3; ++i3) {
    planar[i3] *= inv_nxy;
    const double rbar = planar[i3];
    dip_el -= dz_vol * rbar * u_saw_[i3];
    const double y = wrap01(static_cast<double>(i3) / static_cast<double>(n3) - emaxpos_used_);
    if (y <= opt_.eopreg) q_jump += dz_vol * rbar;
  }

  DipoleState st;
  st.dipole_ion = ion_dipole_;
  st.dipole_el = dip_el;
  st.dipole_countercharge = opt_.counter_dipole;
  st.dipole = st.dipole_ion + st.dipole_el + st.dipole_countercharge;
  st.dipole_field = opt_.dipfield ? (kFourPi / vol_) * st.dipole : 0.0;
  st.e_dipole = -opt_.eamp * st.dipole + (opt_.dipfield ? (kTwoPi / vol_) * st.dipole * st.dipole : 0.0);
  st.emaxpos_used = emaxpos_used_;
  st.jump_charge = q_jump;
  return st;
}

DipoleState DipoleCorrection::add_potential(const double* rtot, double* vhl_r, std::vector<double>* rho_planar) const {
  const DipoleState st = evaluate(rtot, rho_planar);
  if (vhl_r != nullptr) {
    const double eff_field = opt_.eamp - st.dipole_field;
    const double* du = d_u_;
    const int n3 = dims_[2];
    parallel_for(dev_, nfft_, [=] __device__(i64 r) { vhl_r[r] += eff_field * du[r % n3]; });
  }
  return st;
}

std::vector<Vec3> DipoleCorrection::forces(const AtomList& atoms, const SpeciesTables& tables,
                                           const DipoleState& st) const {
  const int nat = atoms.natoms();
  const double eff_field = opt_.eamp - st.dipole_field;
  std::vector<Vec3> f(nat, Vec3{{0.0, 0.0, 0.0}});
  for (int a = 0; a < nat; ++a) {
    const double coef = eff_field * tables.zval(atoms.species()[a]);
    f[a][0] = coef * n_hat_[0];
    f[a][1] = coef * n_hat_[1];
    f[a][2] = coef * n_hat_[2];
  }
  return f;
}

Mat3 DipoleCorrection::stress(const DipoleState& st) const {
  Mat3 s{};
  const double c_dip = opt_.dipfield ? (kTwoPi * st.dipole * st.dipole) / (vol_ * vol_) : 0.0;
  const double c_ext = (opt_.eamp * st.dipole) / vol_;
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      const double delta = (a == b) ? 1.0 : 0.0;
      const double nn = n_hat_[a] * n_hat_[b];
      s.m[a][b] = c_dip * (delta - 2.0 * nn) + c_ext * nn;
    }
  }
  return s;
}

VacuumLevels DipoleCorrection::extract_vacuum_dipole(const Lattice& lat, double emaxpos, double eopreg, double eamp,
                                                     double fermi, const std::vector<double>& v_elstat_planar,
                                                     const std::vector<double>& rho_planar) {
  VacuumLevels out;
  if (std::fabs(eamp) > 1e-15) return out;
  const int n3 = static_cast<int>(v_elstat_planar.size());
  if (n3 < 6 || static_cast<int>(rho_planar.size()) != n3) return out;

  const double d_perp = lattice_d_perp(lat);
  const double dz = d_perp / static_cast<double>(n3);
  const double emax = wrap01(emaxpos);

  // Collect all grid planes strictly outside the sawtooth jump [emax, emax + eopreg] mod 1,
  // ordered by increasing y = (s - emax) mod 1 in (eopreg, 1).
  std::vector<std::pair<double, int>> phys_y;
  phys_y.reserve(n3);
  for (int k = 0; k < n3; ++k) {
    const double y = wrap01(static_cast<double>(k) / static_cast<double>(n3) - emax);
    if (y > eopreg + 1e-9 && y < 1.0 - 1e-9) phys_y.emplace_back(y, k);
  }
  std::sort(phys_y.begin(), phys_y.end());
  const int m = static_cast<int>(phys_y.size());
  if (m < 4) return out;

  std::vector<int> phys(m);
  for (int j = 0; j < m; ++j) phys[j] = phys_y[j].second;

  auto stencil_eval = [&](int j, double& v_avg, double& slope, double& score) {
    const int km = phys[j - 1];
    const int k0 = phys[j];
    const int kp = phys[j + 1];
    v_avg = (v_elstat_planar[km] + v_elstat_planar[k0] + v_elstat_planar[kp]) / 3.0;
    slope = std::fabs(v_elstat_planar[kp] - v_elstat_planar[km]) / (2.0 * dz);
    const double rho_m =
        (std::fabs(rho_planar[km]) + std::fabs(rho_planar[k0]) + std::fabs(rho_planar[kp])) / 3.0;
    score = slope + 10.0 * rho_m;
  };

  // Skip >= 1 grid plane adjacent to each jump endpoint to avoid kink/Gibbs artifacts.
  const int pad = (m >= 8) ? 1 : 0;
  const int search = std::max(2, n3 / 24);
  const int half = m / 2;

  // Low plateau (y -> eopreg^+, facing the -z face of the slab)
  const int lo_start = pad + 1;
  const int lo_end = std::max(lo_start, std::min(half - 2, lo_start + search));
  double best_lo_score = std::numeric_limits<double>::infinity();
  double v_lo = std::numeric_limits<double>::quiet_NaN();
  double s_lo = std::numeric_limits<double>::quiet_NaN();
  for (int j = lo_start; j <= lo_end; ++j) {
    double va, sl, sc;
    stencil_eval(j, va, sl, sc);
    if (sc < best_lo_score - 1e-15) {
      best_lo_score = sc;
      v_lo = va;
      s_lo = sl;
    }
  }

  // High plateau (y -> 1^-, facing the +z face of the slab); iterate symmetrically from the jump edge inward.
  const int hi_end = m - 2 - pad;
  const int hi_start = std::min(hi_end, std::max(half + 1, hi_end - search));
  double best_hi_score = std::numeric_limits<double>::infinity();
  double v_hi = std::numeric_limits<double>::quiet_NaN();
  double s_hi = std::numeric_limits<double>::quiet_NaN();
  for (int j = hi_end; j >= hi_start; --j) {
    double va, sl, sc;
    stencil_eval(j, va, sl, sc);
    if (sc < best_hi_score - 1e-15) {
      best_hi_score = sc;
      v_hi = va;
      s_hi = sl;
    }
  }

  out.v_vac_low = v_lo;
  out.v_vac_high = v_hi;
  out.vacuum_slope = std::max(s_lo, s_hi);
  if (std::isfinite(fermi)) {
    out.work_function_low = v_lo - fermi;
    out.work_function_high = v_hi - fermi;
  }
  return out;
}

VacuumLevels DipoleCorrection::extract_vacuum_2d(const Lattice& lat, const AtomList& atoms, double eamp, double fermi,
                                                 const std::vector<double>& v_elstat_planar,
                                                 const std::vector<double>& rho_planar) {
  VacuumLevels out;
  if (std::fabs(eamp) > 1e-15) return out;
  const int n3 = static_cast<int>(v_elstat_planar.size());
  if (n3 < 6 || static_cast<int>(rho_planar.size()) != n3 || atoms.natoms() <= 0) return out;

  const double d_perp = lattice_d_perp(lat);
  const double dz = d_perp / static_cast<double>(n3);
  const auto [s_c, d_ion_frac] = circular_slab_center(atoms);

  // Under 2D Coulomb truncation, the turnaround ramp sits around s_c +/- 0.5 mod 1.
  // The two flat vacuum plateaus are centered at s_c + 0.25 mod 1 (+z face) and s_c - 0.25 mod 1 (-z face).
  const int k_hi = static_cast<int>(std::llround(wrap01(s_c + 0.25) * n3)) % n3;
  const int k_lo = static_cast<int>(std::llround(wrap01(s_c - 0.25) * n3)) % n3;
  const int max_safe = std::max(0, static_cast<int>(std::floor(0.25 * std::max(0.0, 0.5 - d_ion_frac) * n3)) - 1);
  const int half_w = std::min(std::max(1, n3 / 32), max_safe);

  auto mod_n3 = [n3](int k) {
    const int r = k % n3;
    return r < 0 ? r + n3 : r;
  };
  auto eval_at = [&](int kc, double& v_avg, double& slope, double& score) {
    const int km = mod_n3(kc - 1);
    const int k0 = mod_n3(kc);
    const int kp = mod_n3(kc + 1);
    v_avg = (v_elstat_planar[km] + v_elstat_planar[k0] + v_elstat_planar[kp]) / 3.0;
    slope = std::fabs(v_elstat_planar[kp] - v_elstat_planar[km]) / (2.0 * dz);
    const double rho_m =
        (std::fabs(rho_planar[km]) + std::fabs(rho_planar[k0]) + std::fabs(rho_planar[kp])) / 3.0;
    score = slope + 10.0 * rho_m;
  };

  auto pick_plateau = [&](int k_center, int dir_sign, double& v_best, double& s_best) {
    double best_score = std::numeric_limits<double>::infinity();
    auto try_off = [&](int off) {
      double va, sl, sc;
      eval_at(k_center + off, va, sl, sc);
      if (sc < best_score - 1e-15) {
        best_score = sc;
        v_best = va;
        s_best = sl;
      }
    };
    try_off(0);
    for (int d = 1; d <= half_w; ++d) {
      try_off(dir_sign * d);
      try_off(-dir_sign * d);
    }
  };

  double v_lo = std::numeric_limits<double>::quiet_NaN();
  double s_lo = std::numeric_limits<double>::quiet_NaN();
  double v_hi = std::numeric_limits<double>::quiet_NaN();
  double s_hi = std::numeric_limits<double>::quiet_NaN();
  pick_plateau(k_lo, -1, v_lo, s_lo);
  pick_plateau(k_hi, +1, v_hi, s_hi);

  out.v_vac_low = v_lo;
  out.v_vac_high = v_hi;
  out.vacuum_slope = std::max(s_lo, s_hi);
  if (std::isfinite(fermi)) {
    out.work_function_low = v_lo - fermi;
    out.work_function_high = v_hi - fermi;
  }
  return out;
}

DipoleState DipoleCorrection::compute_2d_dipole(const Lattice& lat, const AtomList& atoms, const SpeciesTables& tables,
                                                const std::vector<double>& rho_planar, double sheet, double charge) {
  DipoleState st;
  const int n3 = static_cast<int>(rho_planar.size());
  if (n3 <= 0 || atoms.natoms() <= 0) return st;

  const double d_perp = lattice_d_perp(lat);
  const double vol = lat.volume();
  const double dz_vol = vol / static_cast<double>(n3);
  const auto [s_c, d_ion_frac] = circular_slab_center(atoms);
  (void)d_ion_frac;

  double dip_ion = 0.0;
  for (int a = 0; a < atoms.natoms(); ++a) {
    const double u = wrap01(atoms.frac()[a][2] - s_c + 0.5);
    const double z_rel = (u - 0.5) * d_perp;
    dip_ion += tables.zval(atoms.species()[a]) * z_rel;
  }

  double dip_el = 0.0;
  for (int i3 = 0; i3 < n3; ++i3) {
    const double u = wrap01(static_cast<double>(i3) / static_cast<double>(n3) - s_c + 0.5);
    const double z_rel = (u - 0.5) * d_perp;
    dip_el -= dz_vol * rho_planar[i3] * z_rel;
  }

  st.dipole_ion = dip_ion;
  st.dipole_el = dip_el;
  st.dipole_countercharge = -charge * std::remainder(sheet - s_c, 1.0) * d_perp;
  st.dipole = dip_ion + dip_el + st.dipole_countercharge;
  st.e_dipole = 0.0;
  st.dipole_field = 0.0;
  st.emaxpos_used = std::numeric_limits<double>::quiet_NaN();
  st.jump_charge = 0.0;
  return st;
}

}  // namespace ldft
