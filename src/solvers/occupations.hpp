// Layer 4 (solvers): occupations, Fermi level and the smearing term of the free energy (host side:
// a few thousand eigenvalues).
//
// With x = (mu - eps) / width, a band holds g * theta(x) electrons, g = 2 / nspin, and the free energy
// is F = E + width * sum_k w_k g * s(x) (the "-TS" term). Smearing functions as in Quantum ESPRESSO:
//   gaussian            theta = erfc(-x) / 2,                         s = -exp(-x^2) / (2 sqrt(pi))
//   fermi-dirac         theta = 1 / (1 + exp(-x)),                    s = f ln f + (1 - f) ln(1 - f)
//   methfessel-paxton 1 theta = erfc(-x)/2 + x exp(-x^2)/(2 sqrt(pi)), s = (x^2 - 1/2) exp(-x^2) / (2 sqrt(pi))
//   marzari-vanderbilt  theta = erf(xp)/2 + exp(-xp^2)/sqrt(2 pi) + 1/2, s = xp exp(-xp^2) / sqrt(2 pi),
//                       xp = x - 1/sqrt(2)
#pragma once
#include <limits>
#include <string>
#include <vector>

namespace ldft {

enum class Smearing { None, Gaussian, FermiDirac, MethfesselPaxton, MarzariVanderbilt };

Smearing smearing_from_name(const std::string& name);
// d theta / dx of the smearing's occupation function (central difference; ensemble direct minimisation)
double smearing_theta_derivative(Smearing s, double x);

struct Occupations {
  double fermi = 0.0;
  std::vector<double> fermi_spin;  // with a fixed moment: the Fermi levels of the two spins (fermi: their mean)
  std::vector<double> occ;      // [nks][nband], electrons per band (0 .. 2 / nspin)
  double smearing_term = 0.0;   // -TS, Ha
  double band_energy = 0.0;     // sum_k w_k sum_n occ eps
  std::vector<double> nspin_electrons;  // electrons per spin channel
  // [nks][nband], 1/Ha: each band's weight in the density of states at the Fermi level, modelled for
  // every smearing by a Gaussian of the smearing width, g exp(-x^2) / (width sqrt(pi)) (zero without
  // smearing). Positive by construction; used by the LDOS preconditioner of the mixing.
  std::vector<double> dos_weight;
};

// eps[nks][nband] with ks = spin * nk + k; kweight[nk] sums to 1.
// Without smearing the lowest nelec / g bands of every channel are filled (nspin = 1), or, with a fixed
// total moment (nspin = 2), the lowest (nelec +- moment) / 2 of each spin's channels. A finite moment with
// nspin = 2 fills the two spins apart with a smearing as well, each to its own Fermi level.
Occupations compute_occupations(const std::vector<double>& eps, const std::vector<double>& kweight, int nspin,
                                int nband, double nelec, Smearing smearing, double width,
                                double moment = std::numeric_limits<double>::quiet_NaN());

}  // namespace ldft
