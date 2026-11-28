#include "operators/nonlocal.hpp"

#include <algorithm>
#include <cmath>

#include "core/parallel_for.cuh"
#include "numerics/special.hpp"

namespace ldft {

NonlocalProjectors::NonlocalProjectors(Device& dev, const PwBasis& basis, const SpeciesTables& tables,
                                       const std::vector<Species>& species, const AtomList& atoms, bool with_single)
    : dev_(dev), basis_(basis), tables_(tables), npw_pad_(basis.npw_pad()), natoms_(atoms.natoms()) {
  std::vector<i32> p_atom, p_beta, p_l, p_lm, p_local, a_off, a_n;
  for (int a = 0; a < natoms_; ++a) {
    const int s = atoms.species()[a];
    const Species& sp = species[s];
    a_off.push_back(static_cast<i32>(p_atom.size()));
    int local = 0;
    for (int b = 0; b < sp.nbeta(); ++b) {
      const int l = sp.betas[b].l;
      for (int m = -l; m <= l; ++m) {
        p_atom.push_back(a);
        p_beta.push_back(tables.beta_offset(s) + b);
        p_l.push_back(l);
        p_lm.push_back(lm_index(l, m));
        p_local.push_back(local++);
        proj_atom_.push_back(a);
      }
    }
    a_n.push_back(local);
    nmax_ = std::max(nmax_, local);
  }
  nproj_ = static_cast<int>(p_atom.size());
  if (nproj_ == 0) return;

  // coupling blocks: D^a_{(b m),(b' m')} = dij[b][b'] if (l, m) = (l', m')
  std::vector<double> dmat(static_cast<std::size_t>(natoms_) * nmax_ * nmax_, 0.0);
  for (int a = 0; a < natoms_; ++a) {
    const Species& sp = species[atoms.species()[a]];
    int i = 0;
    for (int b = 0; b < sp.nbeta(); ++b)
      for (int m = -sp.betas[b].l; m <= sp.betas[b].l; ++m, ++i) {
        int j = 0;
        for (int b2 = 0; b2 < sp.nbeta(); ++b2)
          for (int m2 = -sp.betas[b2].l; m2 <= sp.betas[b2].l; ++m2, ++j)
            if (sp.betas[b].l == sp.betas[b2].l && m == m2)
              dmat[(static_cast<std::size_t>(a) * nmax_ + i) * nmax_ + j] = sp.dij[b * sp.nbeta() + b2];
      }
  }

  Arena& ar = dev.arena();
  auto put = [&](const std::vector<i32>& v) {
    i32* d = ar.alloc<i32>(v.size());
    dev.upload(d, v.data(), v.size() * sizeof(i32));
    return d;
  };
  d_proj_atom_ = put(p_atom);
  d_proj_beta_ = put(p_beta);
  d_proj_l_ = put(p_l);
  d_proj_lm_ = put(p_lm);
  d_proj_local_ = put(p_local);
  d_atom_off_ = put(a_off);
  d_atom_n_ = put(a_n);
  d_dmat_ = ar.alloc<double>(dmat.size());
  dev.upload(d_dmat_, dmat.data(), dmat.size() * sizeof(double));
  d_table_ = ar.alloc<c64>(static_cast<i64>(basis.nk()) * nproj_ * npw_pad_);
  if (with_single) d_table32_ = ar.alloc<c32>(static_cast<i64>(basis.nk()) * nproj_ * npw_pad_);
  update(atoms);
}

void NonlocalProjectors::update(const AtomList& atoms) {
  if (nproj_ == 0) return;
  const int nk = basis_.nk(), nproj = nproj_, npw = npw_pad_;
  const double* kpg = basis_.d_kpg();
  const i32* fidx = basis_.d_fft_index();
  const double* cart = atoms.d_cart();
  const BetaView* betas = tables_.d_betas();
  const i32* p_atom = d_proj_atom_;
  const i32* p_beta = d_proj_beta_;
  const i32* p_l = d_proj_l_;
  const i32* p_lm = d_proj_lm_;
  c64* table = d_table_;
  const double pref = 4.0 * 3.14159265358979323846 / std::sqrt(basis_.lattice().volume());
  parallel_for(dev_, static_cast<i64>(nk) * nproj * npw, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % npw);
    const int p = static_cast<int>((i / npw) % nproj);
    const int ik = static_cast<int>(i / (static_cast<i64>(npw) * nproj));
    const i64 kg = static_cast<i64>(ik) * npw + g;
    if (fidx[kg] < 0) {
      table[i] = c64{0.0, 0.0};
      return;
    }
    const double qx = kpg[3 * kg], qy = kpg[3 * kg + 1], qz = kpg[3 * kg + 2];
    const double q = sqrt(qx * qx + qy * qy + qz * qz);
    const int l = p_l[p];
    double ang;
    if (l == 0) {
      ang = 0.28209479177387814;
    } else if (q < 1e-10) {
      ang = 0.0;  // beta_l(q) Y_lm vanishes like q^l
    } else {
      double y[16];
      solid_harmonics(l, qx, qy, qz, y);
      ang = y[p_lm[p]];
      for (int j = 0; j < l; ++j) ang /= q;
    }
    const double rad = table_eval(betas[p_beta[p]].table, q);
    const int a = p_atom[p];
    const double ph = -(qx * cart[3 * a] + qy * cart[3 * a + 1] + qz * cart[3 * a + 2]);
    double sn, cs;
    sincos(ph, &sn, &cs);
    const double amp = pref * rad * ang;
    // (-i)^l (cs + i sn)
    c64 v;
    switch (l & 3) {
      case 0: v = c64{cs, sn}; break;
      case 1: v = c64{sn, -cs}; break;
      case 2: v = c64{-cs, -sn}; break;
      default: v = c64{-sn, cs}; break;
    }
    table[i] = v * amp;
  });
  if (d_table32_) convert_complex(dev_, d_table_, d_table32_, static_cast<i64>(nk) * nproj * npw);
}

void NonlocalProjectors::strain_table(const AtomList& atoms, int ea, int eb, c64* out) const {
  if (nproj_ == 0) return;
  const int nk = basis_.nk(), nproj = nproj_, npw = npw_pad_;
  const double* kpg = basis_.d_kpg();
  const i32* fidx = basis_.d_fft_index();
  const double* cart = atoms.d_cart();
  const BetaView* betas = tables_.d_betas();
  const i32* p_atom = d_proj_atom_;
  const i32* p_beta = d_proj_beta_;
  const i32* p_l = d_proj_l_;
  const i32* p_lm = d_proj_lm_;
  const double pref = 4.0 * 3.14159265358979323846 / std::sqrt(basis_.lattice().volume());
  parallel_for(dev_, static_cast<i64>(nk) * nproj * npw, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % npw);
    const int p = static_cast<int>((i / npw) % nproj);
    const int ik = static_cast<int>(i / (static_cast<i64>(npw) * nproj));
    const i64 kg = static_cast<i64>(ik) * npw + g;
    if (fidx[kg] < 0) {
      out[i] = c64{0.0, 0.0};
      return;
    }
    const double qv[3] = {kpg[3 * kg], kpg[3 * kg + 1], kpg[3 * kg + 2]};
    const double q = sqrt(qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2]);
    const int l = p_l[p];
    double drad;
    const double rad = table_eval(betas[p_beta[p]].table, q, &drad);
    // f(q) = rad(|q|) / |q|^l * R_lm(q) and its gradient
    double f = 0.0, df[3] = {0.0, 0.0, 0.0};
    if (q > 1e-10) {
      double y[16], dy[48];
      solid_harmonics(l, qv[0], qv[1], qv[2], y);
      solid_harmonics_grad(l, qv[0], qv[1], qv[2], dy);
      double ql = 1.0;
      for (int j = 0; j < l; ++j) ql *= q;
      const double c = rad / ql;                    // rad / q^l
      const double dc = (drad - l * rad / q) / ql;  // d/dq of rad / q^l
      const int lm = p_lm[p];
      f = c * y[lm];
      for (int a = 0; a < 3; ++a) df[a] = dc * qv[a] / q * y[lm] + c * dy[3 * lm + a];
    } else if (l == 0) {
      f = rad * 0.28209479177387814;
    }
    const double val = -(ea == eb ? 0.5 * f : 0.0) - 0.5 * (qv[eb] * df[ea] + qv[ea] * df[eb]);
    const int at = p_atom[p];
    const double ph = -(qv[0] * cart[3 * at] + qv[1] * cart[3 * at + 1] + qv[2] * cart[3 * at + 2]);
    double sn, cs;
    sincos(ph, &sn, &cs);
    c64 v;
    switch (l & 3) {
      case 0: v = c64{cs, sn}; break;
      case 1: v = c64{sn, -cs}; break;
      case 2: v = c64{-cs, -sn}; break;
      default: v = c64{-sn, cs}; break;
    }
    out[i] = v * (pref * val);
  });
}

template <class R>
void NonlocalProjectors::apply_d(const Cplx<R>* p, Cplx<R>* dp, i64 nvec, int nband) const {
  if (nproj_ == 0) return;
  const int nproj = nproj_, nmax = nmax_, nk = basis_.nk(), nspin_d = nspin_d_, natoms = natoms_;
  const i32* p_atom = d_proj_atom_;
  const i32* p_local = d_proj_local_;
  const i32* a_off = d_atom_off_;
  const i32* a_n = d_atom_n_;
  const double* dmat = d_dmat_;
  parallel_for(dev_, nvec * nproj, [=] __device__(i64 i) {
    const int q = static_cast<int>(i % nproj);
    const i64 w = i / nproj;
    const int spin = nspin_d == 1 ? 0 : static_cast<int>((w / nband) / nk);
    const int a = p_atom[q];
    const double* row = dmat + ((static_cast<i64>(spin) * natoms + a) * nmax + p_local[q]) * nmax;
    const Cplx<R>* pv = p + w * nproj + a_off[a];
    Cplx<R> s{0, 0};
    for (int j = 0; j < a_n[a]; ++j) s += pv[j] * static_cast<R>(row[j]);
    dp[i] = s;
  });
}

template void NonlocalProjectors::apply_d<double>(const c64*, c64*, i64, int) const;
template void NonlocalProjectors::apply_d<float>(const c32*, c32*, i64, int) const;

}  // namespace ldft
