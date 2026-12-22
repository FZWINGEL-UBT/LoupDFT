#include "operators/planar_environment.hpp"

#include <algorithm>
#include <cmath>

#include "core/constants.hpp"
#include "core/error.hpp"

namespace ldft {

namespace {
double wrap(double s) { return s - std::floor(s); }
}  // namespace

PlanarEnvironment::PlanarEnvironment(const PlanarOptions& opt, const RhoGrid& grid, const SpeciesTables& tables,
                                     const AtomList& atoms, const std::vector<Species>& species,
                                     const DipoleCorrection* dipole, bool truncated)
    : opt_(opt), tables_(tables), dipole_(dipole), truncated_(truncated) {
  const Lattice& lat = grid.basis().lattice();
  length_ = lat.a_len(2);
  area_ = lat.volume() / length_;
  nz_ = grid.basis().fft_dims()[2];
  // Coordinates on the open branch run from 0 to 1 from the middle of the jump.
  // For the 2D kernel use the sheet's antipode (all sources must fit in L/2).
  cut_ = wrap(truncated_ ? opt_.sheet + .5 : dipole_->emaxpos_used() + .5 * dipole_->options().eopreg);
  first_ = static_cast<int>(std::ceil(cut_ * nz_)) % nz_;
  center_ = branch(opt_.sheet);
  const double pad = dipole_ ? .5 * dipole_->options().eopreg : 0.0;
  if (opt_.sheet >= 0.0) {
    if (dipole_) {
      const double y = wrap(opt_.sheet - dipole_->emaxpos_used());
      LDFT_REQUIRE(y > 2 * pad + 1e-6 && y < 1.0 - 1e-6, "countercharge_z overlaps the sawtooth jump");
    }
    sheet_kernel_.resize(nz_);
    for (int k = 0; k < nz_; ++k) sheet_kernel_[k] = kernel(double(k) / nz_ - opt_.sheet);
  }
  solvent_low_ = solvent_high_ = 0.0;
  if (opt_.epsilon > 1.0) {
    solvent_low_ = branch(opt_.zmin);
    solvent_high_ = solvent_low_ + opt_.zmax - opt_.zmin;
    LDFT_REQUIRE(solvent_low_ >= pad && solvent_high_ <= 1.0 - pad,
                 "solvent region overlaps the sawtooth jump");
    LDFT_REQUIRE(opt_.sheet < 0.0 || center_ < solvent_low_ || center_ > solvent_high_,
                 "countercharge_z must be in vacuum, not inside the solvent");
  }
  aug_radius_.reserve(species.size());
  for (const auto& sp : species) aug_radius_.push_back(DipoleCorrection::augmentation_radius(sp));
  validate(atoms);
  update(atoms);
}

double PlanarEnvironment::branch(double z) const { return wrap(z - cut_); }

// Plane-averaged Green functions of one electron sheet, with zero cell mean.
// Periodic: 4 pi/G^2 without G=0. Sohier, Calandra & Mauri, PRB 96, 075448 (2017):
// multiplying by 1-(-1)^m gives the triangular function below. Its constant gives
// +pi L Q^2/(4 A) in the self energy, precisely the Parry offset of Ewald::compute_2d.
// A sheet couples to bare ionic charge, not the short-range PP or its G=0 term:
// the truncated Gaussian tail + vloc_sr already recovers the bare field in vacuum.
double PlanarEnvironment::kernel(double dz) const {
  const double t = std::fabs(std::remainder(dz, 1.0));
  return kTwoPi * length_ / area_ * ((truncated_ ? .25 : t * t + 1.0 / 6.0) - t);
}

double PlanarEnvironment::kernel_derivative(double dz) const {
  const double t = std::remainder(dz, 1.0);
  return kTwoPi / area_ * ((truncated_ ? 0.0 : 2 * t) - std::copysign(1.0, t));
}

void PlanarEnvironment::bounds(const AtomList& atoms, double& low, double& high) const {
  low = 1.0;
  high = 0.0;
  for (int a = 0; a < atoms.natoms(); ++a) {
    const double z = branch(atoms.frac()[a][2]);
    const double radius = aug_radius_[atoms.species()[a]] / length_;
    low = std::min(low, z - radius);
    high = std::max(high, z + radius);
  }
}

void PlanarEnvironment::validate(const AtomList& atoms) const {
  double low, high;
  bounds(atoms, low, high);
  if (truncated_)
    LDFT_REQUIRE(std::max(high, center_) - std::min(low, center_) < .5 - 1e-10,
                 "2d: z-span of ions (including augmentation) and countercharge_z must be strictly less than L_z/2");
  for (int a = 0; a < atoms.natoms(); ++a) {
    const double z = atoms.frac()[a][2], radius = aug_radius_[atoms.species()[a]];
    if (opt_.epsilon > 1.0) {
      const double distance = std::fabs(std::remainder(z - .5 * (opt_.zmin + opt_.zmax), 1.0));
      LDFT_REQUIRE((distance - .5 * (opt_.zmax - opt_.zmin)) * length_ > radius,
                   "solvent interval overlaps ion " << a << " or its augmentation sphere");
    }
    if (opt_.sheet >= 0.0) {
      const double clearance = std::fabs(std::remainder(z - opt_.sheet, 1.0)) * length_;
      LDFT_REQUIRE(clearance > radius, "countercharge_z overlaps augmentation sphere of atom " << a);
      LDFT_REQUIRE(clearance >= 2.0, "countercharge_z must be at least 2 Bohr from every ion");
    }
  }
  LDFT_REQUIRE(opt_.sheet < 0.0 || center_ < low || center_ > high,
               "countercharge_z must be in vacuum outside the slab");
}

void PlanarEnvironment::update(const AtomList& atoms) {
  bounds(atoms, low_, high_);
  if (opt_.sheet >= 0.0) {
    side_ = center_ < low_ ? -1 : 1;
    low_ = std::min(low_, center_);
    high_ = std::max(high_, center_);
  }
  ion_sheet_ = 0.0;
  ion_z_.resize(atoms.natoms());
  ion_valence_.resize(atoms.natoms());
  for (int a = 0; a < atoms.natoms(); ++a) {
    ion_z_[a] = branch(atoms.frac()[a][2]);
    ion_valence_[a] = tables_.zval(atoms.species()[a]);
    if (side_) ion_sheet_ -= ion_valence_[a] * kernel(ion_z_[a] - center_);
  }
  if (opt_.epsilon == 1.0) return;
  // Fixed, ion-free planar dielectric. Gauss's law in the open slab gives D_z=-4pi Q_left/A,
  // Q_left in electron units. Only the longitudinal plane average is screened, not local fields.
  // Integrate A/(8pi) (1/epsilon-1) D_z^2 between planes; clip end cells exactly. Project
  // ionic charge with the same normalized exp(-r^2) Gaussian as the PP long-range split.
  slices_.clear();
  double left = solvent_low_;
  for (int i = 0; i <= nz_ && left < solvent_high_; ++i) {
    const double right = i == nz_ ? solvent_high_ :
        std::min(solvent_high_, branch(double((first_ + i) % nz_) / nz_));
    if (right <= left) continue;
    const double z = .5 * (left + right);
    double ion = 0.0;
    for (int a = 0; a < atoms.natoms(); ++a)
      ion -= .5 * ion_valence_[a] * std::erfc((ion_z_[a] - z) * length_);
    slices_.push_back({i - 1, kTwoPi * length_ / area_ * (1.0 / opt_.epsilon - 1.0) * (right - left),
                       ion, z, side_ && center_ < z});
    left = right;
  }
}

PlanarState PlanarEnvironment::evaluate(const std::vector<double>& rho, std::vector<double>* v,
                                        std::vector<Vec3>* forces) const {
  PlanarState st;
  const double q = opt_.charge, dv = length_ * area_ / nz_;
  if (v) v->assign(nz_, 0.0);
  if (side_) {
    double interaction = ion_sheet_;
    for (int k = 0; k < nz_; ++k) {
      interaction += dv * rho[k] * sheet_kernel_[k];
      if (v) (*v)[k] = q * sheet_kernel_[k];
    }
    st.countercharge = q * (interaction + .5 * q * kernel(0.0));
    st.reference = interaction + q * kernel(0.0);
    if (forces)
      for (std::size_t a = 0; a < ion_z_.size(); ++a)
        (*forces)[a][2] += q * ion_valence_[a] * kernel_derivative(ion_z_[a] - center_);
  }
  if (slices_.empty()) return st;

  // Linear interpolation across the dipole jump: average the left boundary of
  // the flux integral uniformly over the jump. Its adjoint gives the same ramp.
  const double width = dipole_->options().eopreg;
  auto jump = [&](int k) {
    const double z = branch(double(k) / nz_);
    return std::min(0.0, z / width - .5) + std::max(0.0, (z - 1.0) / width + .5);
  };
  double sum = 0.0;
  for (int k = 0; k < nz_; ++k) sum += dv * rho[k] * jump(k);
  int next = 0;
  double total = 0.0;
  std::vector<double> adjoint;
  if (v) adjoint.reserve(slices_.size());
  for (const Slice& s : slices_) {
    while (next <= s.last) sum += dv * rho[(first_ + next++) % nz_];
    const double flux = sum + s.ion + (s.include_sheet ? q : 0.0);
    const double du = 2 * s.coefficient * flux;
    st.solvation += s.coefficient * flux * flux;
    if (s.include_sheet) st.reference += du;
    if (v) {
      adjoint.push_back(du);
      total += du;
    }
    if (forces)
      for (std::size_t a = 0; a < ion_z_.size(); ++a) {
        const double t = (ion_z_[a] - s.z) * length_;
        (*forces)[a][2] -= du * ion_valence_[a] * std::exp(-t * t) / std::sqrt(kPi);
      }
  }
  if (v) {
    double tail = 0.0;
    std::size_t j = slices_.size();
    for (int i = nz_ - 1; i >= 0; --i) {
      while (j > 0 && slices_[j - 1].last >= i) tail += adjoint[--j];
      const int k = (first_ + i) % nz_;
      (*v)[k] += tail + jump(k) * total;
    }
  }
  return st;
}

VacuumLevels PlanarEnvironment::vacuum(double fermi, const std::vector<double>& v,
                                       const std::vector<double>& rho) const {
  VacuumLevels out;
  if (dipole_ && dipole_->options().eamp != 0.0) return out;
  // Search only outside *all* sources, never in the field between slab and sheet,
  // the dielectric, the sawtooth jump or the 2D turnaround of any source.
  const double pad = truncated_ ? 0.0 : .5 * dipole_->options().eopreg;
  const double low = truncated_ ? high_ - .5 : pad;
  const double high = truncated_ ? low_ + .5 : 1.0 - pad;
  const double dz = length_ / nz_;
  double slopes[2] = {INFINITY, INFINITY};
  for (int k = 0; k < nz_; ++k) {
    const double z = branch(double(k) / nz_);
    // Require all five planes to lie in the same source-free fractional interval.
    const double a = z - 2.0 / nz_, b = z + 2.0 / nz_;
    if (a <= low || b >= high || (a <= high_ && b >= low_) ||
        (opt_.epsilon > 1.0 && a <= solvent_high_ && b >= solvent_low_)) continue;
    const int m = (k + nz_ - 1) % nz_, p = (k + 1) % nz_;
    const int mm = (m + nz_ - 1) % nz_, pp = (p + 1) % nz_;
    if (std::max({std::fabs(rho[mm]), std::fabs(rho[m]), std::fabs(rho[k]),
                  std::fabs(rho[p]), std::fabs(rho[pp])}) > 1e-5) continue;

    // A sharp G cutoff leaves near-Nyquist ringing in V_loc + V_H. The symmetric
    // 1:2:1 filter preserves a constant or linear field exactly but suppresses
    // that alternating component before differentiation. Reject stencils where
    // filtering hides more than 1e-4 Ha (~2.7 meV) at any of the three centers.
    const double left = .25 * (v[mm] + 2 * v[m] + v[k]);
    const double level = .25 * (v[m] + 2 * v[k] + v[p]);
    const double right = .25 * (v[k] + 2 * v[p] + v[pp]);
    if (std::max({std::fabs(left - v[m]), std::fabs(level - v[k]), std::fabs(right - v[p])}) > 1e-4) continue;
    const int side = a > high_ ? 1 : 0;
    const double slope = std::max(std::fabs(right - level), std::fabs(level - left)) / dz;
    if (slope > 1e-4 || slope >= slopes[side]) continue;
    slopes[side] = slope;
    (side ? out.v_vac_high : out.v_vac_low) = level;
  }
  out.work_function_low = out.v_vac_low - fermi;
  out.work_function_high = out.v_vac_high - fermi;
  if (std::isfinite(slopes[0]) && std::isfinite(slopes[1])) out.vacuum_slope = std::max(slopes[0], slopes[1]);
  return out;
}

}  // namespace ldft
