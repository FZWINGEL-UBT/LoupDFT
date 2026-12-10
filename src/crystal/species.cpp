#include "crystal/species.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string_view>

#include "core/constants.hpp"
#include "core/error.hpp"
#include "crystal/form_factors.hpp"
#include "numerics/simpson.hpp"

namespace ldft {
namespace {

struct Elem {
  bool found = false;
  std::string_view attrs, body;
};

// First element <tag ...> ... </tag> (or <tag ... />) at or after `from`.
Elem find_elem(std::string_view text, const std::string& tag, std::size_t from = 0) {
  Elem e;
  const std::string open = "<" + tag;
  std::size_t p = from;
  while (true) {
    p = text.find(open, p);
    if (p == std::string_view::npos) return e;
    const char c = p + open.size() < text.size() ? text[p + open.size()] : '\0';
    if (c == '>' || c == '/' || std::isspace(static_cast<unsigned char>(c))) break;
    p += open.size();  // a longer tag with the same prefix (PP_BETA.1 vs PP_BETA.10)
  }
  const std::size_t gt = text.find('>', p);
  LDFT_REQUIRE(gt != std::string_view::npos, "UPF: unterminated tag " << tag);
  const bool self_closing = text[gt - 1] == '/';
  e.found = true;
  e.attrs = text.substr(p + open.size(), gt - (p + open.size()) - (self_closing ? 1 : 0));
  if (!self_closing) {
    const std::string close = "</" + tag + ">";
    const std::size_t q = text.find(close, gt);
    LDFT_REQUIRE(q != std::string_view::npos, "UPF: missing " << close);
    e.body = text.substr(gt + 1, q - gt - 1);
  }
  return e;
}

// Value of attribute key="value" (or key='value'); empty if absent.
std::string attr(std::string_view attrs, const std::string& key) {
  std::size_t p = 0;
  while ((p = attrs.find(key, p)) != std::string_view::npos) {
    const bool start_ok = p == 0 || std::isspace(static_cast<unsigned char>(attrs[p - 1]));
    std::size_t q = p + key.size();
    while (q < attrs.size() && std::isspace(static_cast<unsigned char>(attrs[q]))) ++q;
    if (start_ok && q < attrs.size() && attrs[q] == '=') {
      ++q;
      while (q < attrs.size() && std::isspace(static_cast<unsigned char>(attrs[q]))) ++q;
      LDFT_REQUIRE(q < attrs.size() && (attrs[q] == '"' || attrs[q] == '\''), "UPF: malformed attribute " << key);
      const char quote = attrs[q];
      const std::size_t end = attrs.find(quote, q + 1);
      LDFT_REQUIRE(end != std::string_view::npos, "UPF: malformed attribute " << key);
      std::string v(attrs.substr(q + 1, end - q - 1));
      const auto b = v.find_first_not_of(" \t\r\n");
      const auto f = v.find_last_not_of(" \t\r\n");
      return b == std::string::npos ? std::string() : v.substr(b, f - b + 1);
    }
    p += key.size();
  }
  return {};
}

bool truthy(const std::string& s) {
  if (s.empty()) return false;
  std::string t;
  for (char c : s)
    if (c != '.') t.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return t == "t" || t == "true";
}

std::vector<double> reals(std::string_view body) {
  std::vector<double> v;
  std::string s(body);  // strtod needs a terminated buffer
  // Fortran exponents may be written with D
  for (char& c : s)
    if (c == 'D' || c == 'd') c = 'E';
  const char* p = s.c_str();
  char* end = nullptr;
  while (true) {
    const double x = std::strtod(p, &end);
    if (end == p) break;
    v.push_back(x);
    p = end;
  }
  return v;
}

// Integer-valued attribute written as an integer or a real ("1", "1.0000000000000000").
int int_attr(std::string_view attrs, const std::string& key) {
  return static_cast<int>(std::lround(std::atof(attr(attrs, key).c_str())));
}

// The PP_GIPAW section: valence reconstruction orbitals, core orbitals, the local potentials.
void read_gipaw(std::string_view text, const std::string& path, int mesh, Species& sp) {
  const Elem g = find_elem(text, "PP_GIPAW");
  const Elem head = find_elem(text, "PP_HEADER");
  sp.paw_as_gipaw = truthy(attr(head.attrs, "paw_as_gipaw"));
  if (!g.found) return;
  auto curve = [&](const Elem& e, const std::string& what) {
    std::vector<double> v = reals(e.body);
    LDFT_REQUIRE(static_cast<int>(v.size()) == mesh, "UPF: " << what << " has " << v.size() << " values, expected "
                                                               << mesh << " in " << path);
    return v;
  };
  const Elem co = find_elem(g.body, "PP_GIPAW_CORE_ORBITALS");
  if (co.found) {
    const int nco = int_attr(co.attrs, "number_of_core_orbitals");
    for (int ic = 1; ic <= nco; ++ic) {
      const std::string tag = "PP_GIPAW_CORE_ORBITAL." + std::to_string(ic);
      const Elem e = find_elem(co.body, tag);
      LDFT_REQUIRE(e.found, "UPF: no " << tag << " in " << path);
      GipawCoreOrbital c;
      c.n = int_attr(e.attrs, "n");
      c.l = int_attr(e.attrs, "l");
      c.label = attr(e.attrs, "label");
      c.u = curve(e, tag);
      sp.gipaw_core.push_back(std::move(c));
    }
  }
  const Elem vo = find_elem(g.body, "PP_GIPAW_ORBITALS");
  if (vo.found) {
    const int nvo = int_attr(vo.attrs, "number_of_valence_orbitals");
    std::size_t from = 0;
    for (int iv = 1; iv <= nvo; ++iv) {
      const std::string tag = "PP_GIPAW_ORBITAL." + std::to_string(iv);
      const Elem e = find_elem(vo.body, tag, from);
      LDFT_REQUIRE(e.found, "UPF: no " << tag << " in " << path);
      GipawOrbital o;
      o.l = int_attr(e.attrs, "l");
      o.label = attr(e.attrs, "label");
      o.rc = std::atof(attr(e.attrs, "cutoff_radius").c_str());
      o.rc_us = std::atof(attr(e.attrs, "ultrasoft_cutoff_radius").c_str());
      const Elem ae = find_elem(e.body, "PP_GIPAW_WFS_AE"), ps = find_elem(e.body, "PP_GIPAW_WFS_PS");
      LDFT_REQUIRE(ae.found && ps.found, "UPF: " << tag << " without PP_GIPAW_WFS_AE / _PS in " << path);
      o.ae = curve(ae, tag + " AE");
      o.ps = curve(ps, tag + " PS");
      sp.gipaw_orbitals.push_back(std::move(o));
      from = static_cast<std::size_t>(e.body.data() - vo.body.data()) + e.body.size();
    }
  }
  const Elem vl = find_elem(g.body, "PP_GIPAW_VLOCAL");
  if (vl.found) {
    const Elem ae = find_elem(vl.body, "PP_GIPAW_VLOCAL_AE"), ps = find_elem(vl.body, "PP_GIPAW_VLOCAL_PS");
    if (ae.found) sp.gipaw_vloc_ae = curve(ae, "PP_GIPAW_VLOCAL_AE");
    if (ps.found) sp.gipaw_vloc_ps = curve(ps, "PP_GIPAW_VLOCAL_PS");
    for (double& v : sp.gipaw_vloc_ae) v *= kRydbergToHartree;
    for (double& v : sp.gipaw_vloc_ps) v *= kRydbergToHartree;
  }
  sp.has_gipaw = !sp.gipaw_orbitals.empty();
}

}  // namespace

Species Species::from_upf(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  LDFT_REQUIRE(in.good(), "cannot open pseudopotential file " << path);
  std::stringstream ss;
  ss << in.rdbuf();
  const std::string text = ss.str();
  LDFT_REQUIRE(text.find("<UPF version=\"2") != std::string::npos, "only UPF version 2 files are read: " << path);

  Species sp;
  sp.path = path;
  const Elem head = find_elem(text, "PP_HEADER");
  LDFT_REQUIRE(head.found, "UPF: no PP_HEADER in " << path);
  sp.element = attr(head.attrs, "element");
  sp.functional = attr(head.attrs, "functional");
  sp.pseudo_type = attr(head.attrs, "pseudo_type");
  sp.paw = truthy(attr(head.attrs, "is_paw")) || sp.pseudo_type == "PAW";
  sp.ultrasoft = sp.paw || truthy(attr(head.attrs, "is_ultrasoft")) || sp.pseudo_type == "US" ||
                 sp.pseudo_type == "USPP";
  LDFT_REQUIRE(!truthy(attr(head.attrs, "has_so")), "fully relativistic pseudopotentials are not supported: " << path);
  sp.zval = std::atof(attr(head.attrs, "z_valence").c_str());
  sp.nlcc = truthy(attr(head.attrs, "core_correction"));
  sp.lmax = std::atoi(attr(head.attrs, "l_max").c_str());
  // the mesh's own size (PP_MESH) wins over the header's (JTH files state 2000 there and give 2342 points)
  int mesh = std::atoi(attr(head.attrs, "mesh_size").c_str());
  {
    const Elem m = find_elem(text, "PP_MESH");
    if (m.found && !attr(m.attrs, "mesh").empty()) mesh = std::atoi(attr(m.attrs, "mesh").c_str());
    if (m.found && !attr(m.attrs, "dx").empty()) sp.dx = std::atof(attr(m.attrs, "dx").c_str());
  }
  const int nbeta = std::atoi(attr(head.attrs, "number_of_proj").c_str());
  const int nwfc = std::atoi(attr(head.attrs, "number_of_wfc").c_str());
  LDFT_REQUIRE(mesh > 0 && sp.zval > 0.0, "UPF: bad header in " << path);

  auto field = [&](const std::string& tag, int expect) {
    const Elem e = find_elem(text, tag);
    LDFT_REQUIRE(e.found, "UPF: no " << tag << " in " << path);
    std::vector<double> v = reals(e.body);
    LDFT_REQUIRE(expect < 0 || static_cast<int>(v.size()) == expect,
                 "UPF: " << tag << " has " << v.size() << " values, expected " << expect << " in " << path);
    return v;
  };

  sp.r = field("PP_R", mesh);
  sp.rab = field("PP_RAB", mesh);
  sp.vloc = field("PP_LOCAL", mesh);
  for (double& v : sp.vloc) v *= kRydbergToHartree;
  if (sp.nlcc) sp.rho_core = field("PP_NLCC", mesh);
  sp.rho_atom = field("PP_RHOATOM", mesh);

  for (int ib = 1; ib <= nbeta; ++ib) {
    const std::string tag = "PP_BETA." + std::to_string(ib);
    const Elem e = find_elem(text, tag);
    LDFT_REQUIRE(e.found, "UPF: no " << tag << " in " << path);
    BetaProjector b;
    b.l = std::atoi(attr(e.attrs, "angular_momentum").c_str());
    b.rbeta = reals(e.body);
    LDFT_REQUIRE(static_cast<int>(b.rbeta.size()) == mesh, "UPF: " << tag << " has the wrong length in " << path);
    b.cutoff_index = std::atoi(attr(e.attrs, "cutoff_radius_index").c_str());
    if (b.cutoff_index <= 0 || b.cutoff_index > mesh) b.cutoff_index = mesh;
    LDFT_REQUIRE(b.l >= 0 && b.l <= 3, "UPF: projector with l = " << b.l << " in " << path);
    sp.betas.push_back(std::move(b));
  }
  if (nbeta > 0) {
    sp.dij = field("PP_DIJ", nbeta * nbeta);
    for (double& v : sp.dij) v *= kRydbergToHartree;
  }
  if (sp.ultrasoft) {
    const Elem aug = find_elem(text, "PP_AUGMENTATION");
    LDFT_REQUIRE(aug.found, "UPF: ultrasoft data set without PP_AUGMENTATION: " << path);
    const bool with_l = truthy(attr(aug.attrs, "q_with_l"));
    const int nqf = std::atoi(attr(aug.attrs, "nqf").c_str());
    LDFT_REQUIRE(with_l || nqf == 0, "ultrasoft data sets with pseudised inner augmentation functions "
                                     "(nqf > 0, PP_QFCOEF) are not supported: " << path);
    sp.qqq = field("PP_Q", nbeta * nbeta);
    for (int ib = 0; ib < nbeta; ++ib)
      for (int jb = ib; jb < nbeta; ++jb) {
        const int li = sp.betas[ib].l, lj = sp.betas[jb].l;
        for (int L = std::abs(li - lj); L <= li + lj; L += 2) {
          const std::string tag = (with_l ? "PP_QIJL." : "PP_QIJ.") + std::to_string(ib + 1) + "." +
                                  std::to_string(jb + 1) + (with_l ? "." + std::to_string(L) : "");
          const Elem e = find_elem(text, tag);
          if (!e.found) continue;  // a pair without augmentation charge
          AugmentationFunction q;
          q.ib = ib;
          q.jb = jb;
          q.L = L;
          q.q = reals(e.body);
          LDFT_REQUIRE(static_cast<int>(q.q.size()) == mesh, "UPF: " << tag << " has the wrong length in " << path);
          sp.qfunc.push_back(std::move(q));
        }
      }
    LDFT_REQUIRE(sp.lmax <= 3, "UPF: projectors up to l = 3 are supported: " << path);
    sp.aug_shape = attr(aug.attrs, "shape");
    // QE reads the cutoff from cutoff_r_index (files also carry iraug, the same number in the JTH tables)
    sp.iraug = std::atoi(attr(aug.attrs, "cutoff_r_index").c_str());
    if (sp.iraug <= 0) sp.iraug = std::atoi(attr(aug.attrs, "iraug").c_str());
    sp.aug_cutoff_r = std::atof(attr(aug.attrs, "cutoff_r").c_str());
    sp.lmax_aug = std::atoi(attr(aug.attrs, "lmax_aug").c_str());
    if (sp.paw) {
      LDFT_REQUIRE(sp.iraug > 0 && sp.iraug <= mesh, "UPF: PAW data set without the augmentation's cutoff: " << path);
      sp.multipoles = field("PP_MULTIPOLES", (sp.lmax_aug + 1) * nbeta * nbeta);
      // as QE (read_upf_new, upf_to_internal): an augmentation function counts only where its multipole
      // (column-major [L][jb][ib]) reaches augmentation_epsilon, and it ends at the cutoff
      std::string eps = attr(aug.attrs, "augmentation_epsilon");
      for (char& c : eps)
        if (c == 'd' || c == 'D') c = 'e';
      const double qeps = eps.empty() ? 0.0 : std::atof(eps.c_str());
      std::vector<AugmentationFunction> kept;
      for (AugmentationFunction& q : sp.qfunc) {
        const double m = sp.multipoles[(static_cast<std::size_t>(q.L) * nbeta + q.jb) * nbeta + q.ib];
        if (std::fabs(m) < qeps) continue;
        std::fill(q.q.begin() + sp.iraug, q.q.end(), 0.0);
        kept.push_back(std::move(q));
      }
      sp.qfunc = std::move(kept);
    }
  }
  if (sp.paw) {
    const Elem pw = find_elem(text, "PP_PAW");
    LDFT_REQUIRE(pw.found, "UPF: PAW data set without PP_PAW: " << path);
    const std::string ce = attr(pw.attrs, "core_energy");
    sp.core_energy = ce.empty() ? 0.0 : std::atof(ce.c_str()) * kRydbergToHartree;
    sp.paw_occ = field("PP_OCCUPATIONS", nbeta);
    sp.ae_core = field("PP_AE_NLCC", mesh);
    sp.ae_vloc = field("PP_AE_VLOC", mesh);
    for (double& v : sp.ae_vloc) v *= kRydbergToHartree;
    for (int ib = 1; ib <= nbeta; ++ib) {
      sp.ae_wfc.push_back(field("PP_AEWFC." + std::to_string(ib), mesh));
      sp.ps_wfc.push_back(field("PP_PSWFC." + std::to_string(ib), mesh));
    }
    // the core orbitals (GIPAW section of JTH and pslibrary files): the all-electron core's tau
    const Elem co = find_elem(text, "PP_GIPAW_CORE_ORBITALS");
    if (co.found) {
      const int nco = std::atoi(attr(co.attrs, "number_of_core_orbitals").c_str());
      std::vector<double> rho(mesh, 0.0), tau(mesh, 0.0), u, du(mesh);
      bool ok = nco > 0;
      for (int ic = 1; ic <= nco && ok; ++ic) {
        const Elem e = find_elem(text, "PP_GIPAW_CORE_ORBITAL." + std::to_string(ic));
        if (!e.found) { ok = false; break; }
        const int l = std::atoi(attr(e.attrs, "l").c_str());
        u = reals(e.body);
        if (static_cast<int>(u.size()) != mesh) { ok = false; break; }
        const double occ = 2.0 * (2 * l + 1);
        // du/dr by central differences in the mesh index
        for (int i = 0; i < mesh; ++i) {
          const double d = i == 0 ? u[1] - u[0] : i == mesh - 1 ? u[mesh - 1] - u[mesh - 2] : 0.5 * (u[i + 1] - u[i - 1]);
          du[i] = d / sp.rab[i];
        }
        for (int i = 0; i < mesh; ++i) {
          const double r = sp.r[i];
          if (r <= 0.0) continue;
          const double R = u[i] / r, dR = (du[i] - R) / r;
          rho[i] += occ * R * R / kFourPi;
          tau[i] += occ / (2.0 * kFourPi) * (dR * dR + l * (l + 1) * R * R / (r * r));
        }
      }
      if (ok) {
        // the orbitals must give the file's core density
        std::vector<double> a(mesh), b(mesh);
        for (int i = 0; i < mesh; ++i) {
          a[i] = sp.r[i] * sp.r[i] * std::fabs(rho[i] - sp.ae_core[i]);
          b[i] = sp.r[i] * sp.r[i] * sp.ae_core[i];
        }
        const double diff = simpson(mesh, a.data(), sp.rab.data()), tot = simpson(mesh, b.data(), sp.rab.data());
        if (tot > 0.0 && diff <= 1e-6 * tot) sp.ae_core_tau = std::move(tau);
      }
    }
  }
  for (int iw = 1; iw <= nwfc; ++iw) {
    const std::string tag = "PP_CHI." + std::to_string(iw);
    const Elem e = find_elem(text, tag);
    if (!e.found) break;
    AtomicWfc w;
    w.l = std::atoi(attr(e.attrs, "l").c_str());
    w.occupation = std::atof(attr(e.attrs, "occupation").c_str());
    w.label = attr(e.attrs, "label");
    w.rchi = reals(e.body);
    if (static_cast<int>(w.rchi.size()) == mesh) sp.wfcs.push_back(std::move(w));
  }
  // As Quantum ESPRESSO reads them (upflib upf_check_atwfc_norm): an atomic wavefunction of occupation >= 0
  // whose norm -- with the overlap of ultrasoft and PAW data sets, from the file's q -- is off 1 by more than
  // 1e-6 is scaled to norm 1, and one of zero norm is given a small negative occupation (no starting
  // wavefunction). The Hubbard projectors are made from these (JTH 1.1 Fe: 4s 3p 4p 3d 4d, the 3d by 1e-5).
  std::vector<double> g(mesh), work(sp.nbeta());
  for (AtomicWfc& w : sp.wfcs) {
    if (w.occupation < 0.0) continue;
    for (int i = 0; i < mesh; ++i) g[i] = w.rchi[i] * w.rchi[i];
    double norm = simpson(mesh, g.data(), sp.rab.data());
    if (norm < 1e-8) {
      w.occupation = -1e-8;
      continue;
    }
    if (sp.ultrasoft && static_cast<int>(sp.qqq.size()) == sp.nbeta() * sp.nbeta()) {
      const int kk = sp.kkbeta();
      for (int b = 0; b < sp.nbeta(); ++b) {
        work[b] = 0.0;
        if (sp.betas[b].l != w.l) continue;
        for (int i = 0; i < kk; ++i) g[i] = sp.betas[b].rbeta[i] * w.rchi[i];
        work[b] = simpson(kk, g.data(), sp.rab.data());
      }
      for (int b1 = 0; b1 < sp.nbeta(); ++b1)
        for (int b2 = 0; b2 < sp.nbeta(); ++b2) norm += sp.qqq[b1 * sp.nbeta() + b2] * work[b1] * work[b2];
    }
    norm = std::sqrt(norm);
    if (std::fabs(norm - 1.0) > 1e-6)
      for (double& v : w.rchi) v /= norm;
  }
  read_gipaw(text, path, mesh, sp);
  // PAW data sets with paw_as_gipaw: the partial waves are the reconstruction's orbitals, out to the
  // augmentation radius cutoff_r (QE-GIPAW's rc for them; the mesh point at cutoff_r_index lies beyond it)
  if (sp.paw && sp.paw_as_gipaw && sp.gipaw_orbitals.empty() && sp.iraug > 0) {
    for (int ib = 0; ib < sp.nbeta(); ++ib) {
      GipawOrbital o;
      o.l = sp.betas[ib].l;
      o.label = "paw" + std::to_string(ib + 1);
      o.rc = o.rc_us = sp.aug_cutoff_r > 0.0 ? sp.aug_cutoff_r : sp.r[sp.iraug - 1];
      o.ae = sp.ae_wfc[ib];
      o.ps = sp.ps_wfc[ib];
      sp.gipaw_orbitals.push_back(std::move(o));
    }
  }
  sp.has_gipaw = !sp.gipaw_orbitals.empty();
  if (sp.nlcc) sp.core_tau = FormFactors::model_core_tau(sp);
  return sp;
}

int Species::msh() const {
  const double rcut = 10.0;
  int m = mesh();
  for (int i = 0; i < mesh(); ++i) {
    if (r[i] > rcut) {
      m = i + 1;  // 1-based index of the first point beyond rcut
      break;
    }
  }
  return 2 * ((m + 1) / 2) - 1;
}

int Species::kkbeta() const {
  int k = 0;
  for (const auto& b : betas) k = std::max(k, b.cutoff_index);
  if (paw) k = std::max(k, iraug);  // QE's kkbeta = max(kbeta, iraug) for PAW
  return k;
}

}  // namespace ldft
