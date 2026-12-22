// Layer 5 (api): one calculation: the inputs collected by the C interface and, after commit(),
// every object built from them.
#pragma once
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/comm.hpp"
#include "core/device.hpp"
#include "core/mat3.hpp"
#include "crystal/form_factors.hpp"
#include "crystal/lattice.hpp"
#include "crystal/pw_basis.hpp"
#include "crystal/atom_list.hpp"
#include "crystal/species.hpp"
#include "crystal/symmetry.hpp"
#include "derived/forces.hpp"
#include "derived/stress.hpp"
#include "derived/nmr.hpp"
#include "numerics/fft3d.hpp"
#include "operators/coulomb_2d.hpp"
#include "operators/density.hpp"
#include "operators/dipole.hpp"
#include "operators/effective_potential.hpp"
#include "operators/hamiltonian.hpp"
#include "operators/hubbard.hpp"
#include "operators/ionic_fields.hpp"
#include "operators/rho_grid.hpp"
#include "operators/nonlocal.hpp"
#include "operators/nonlocal_rs.hpp"
#include "operators/paw.hpp"
#include "operators/species_tables.hpp"
#include "operators/symmetrizer.hpp"
#include "operators/wave_fft.hpp"
#include "solvers/chefsi.hpp"
#include "solvers/davidson.hpp"
#include "solvers/lobpcg.hpp"
#include "solvers/lobpcg_mixed.hpp"
#include "solvers/scf.hpp"

namespace ldft {

struct SystemParams {
  double ecut = 0.0;                  // wavefunction cutoff, Ha
  double ecut_rho = 0.0;              // density cutoff, Ha (0: four times ecut)
  std::array<int, 3> fft{0, 0, 0};    // 0: smallest grid holding the density sphere
  int nbands = 0;                     // 0: chosen from the electron count
  int empty_bands = -1;               // -1: automatic margin; otherwise above the majority occupied count
  int nspin = 1;
  int fft_batch = 0;                  // wavefunctions per batched FFT; 0: chosen from the grid size
  // k-points held on the device at a time (solvers/kwindows.hpp); 0, or at least the number of k-points:
  // all of them. With fewer, the wavefunctions live in host memory: energies and forces (no stress),
  // norm-conserving data sets, the lobpcg solver in double precision.
  int k_window = 0;
  int band_tile = 64, projector_tile = 96;  // streamed: bounds on the band and whole-atom projector panels
  double arena_mb = 0.0;              // 0: sized from the system (see System::estimate_arena_bytes)
  int nmr = 0;                        // 1: the sized arena also holds System::nmr's working set (all
                                      // k-points in one pass and the start vectors of the shifted passes,
                                      // up to three quarters of the free device memory)
  int gemm_emulation = 3;             // cuBLAS FP64 fixed-point emulation: 0 off, 1 performant, 2 eager,
                                      // 3 per product from the device's measured crossover on
  int gemm_mantissa_bits = 0;         // 0: dynamic (mode 3: 46 bits)
  int rho_real_fft = 1;               // real-to-complex transforms of the density grid's fields (0: complex)
  int table_cache = 1;                // radial tables of known species from the process's cache (0: built anew)
  int search_metric = 2;              // Lobpcg::set_search_metric (the single-precision solver)
  int xc_orbits = 1;                  // the functional once per orbit of grid points (XcGrid::set_orbits)
  int sym_orbits = 1;                 // density symmetrisation by orbits of the sphere (0: the group sum)
  double gemm_emulation_work = 0.0;   // mode 3: emulate products of at least this many real
                                      // multiplications; 0: measured on the device
  int profile = 0;                    // 1: account wall time per phase (see ldft_system_profile)
  // GPUs of the calculation, "0,1,2,3" (PLAN.md section 15): with more than one, the k-points are divided
  // among them (one host thread and one full replica of the density, potential and mixer per GPU). A GPU
  // may be listed twice (several ranks on one card: for tests). One entry: that GPU. Empty: the current one.
  std::string gpus;
  // how a group divides the work: "k" (k-point pools), "bands" (one k-point: every GPU holds all of it and
  // transforms its share of the bands, stage B), "auto" (k with at least as many k-points as GPUs, else bands)
  std::string gpu_split = "auto";
  // bands: also split solver wave_gemm products — Gram A^H B over plane-wave row slices and rotations A B over
  // output column slices (1: >= 2^24 multiply-adds, rotations also k >= 256; 2: all, for tests; 0: none)
  int gpu_split_rows = 1;
  std::string xc = "pbe";
  std::string smearing = "none";
  std::string precision = "mixed";    // "mixed": single-precision start, double-precision finish; "double"
  std::string eigensolver = "lobpcg";  // lobpcg, davidson, chefsi, or streamed (one complex channel)
  int chefsi_degree = 8;  // 0: adaptive (the default with streamed)
  bool precision_set = false, degree_set = false;
  // meta-GGA terms with Cartesian gradients, for comparison: the operator (four transform pairs instead of
  // two), the kinetic energy density (four transforms instead of two) and its stress (three pairs for one)
  int tau_gradient_form = 0;
  // Lower bound on v_tau = d e_xc / d tau of meta-GGAs (see XcGrid): keeps the Hamiltonian bounded below
  // where r2SCAN's v_tau diverges at low density. Below -1e10: no bound.
  double mgga_vtau_floor = -0.9;
  // Real-space projectors (RealSpaceProjectors) with spheres of this factor times the projectors' cutoff
  // radius: real wavefunctions at Gamma, norm-conserving data sets. 0: reciprocal space.
  double rs_projectors = 0.0;
  double rs_mask = 2.0;  // ... King-Smith's construction with the mask exp(-rs_mask (r / R0)^2)
  // Meta-GGAs with a core charge: the core's kinetic energy density (the von Weizsaecker form of each atom's
  // model core) added to tau wherever the core adds to rho (1, PLAN.md section 5), or the core in rho and
  // its gradient only (0: the engine's convention before 1 Dec 2026)
  int mgga_core_tau = 1;
  // r2SCAN's alpha regularised below 0 (xc_tau_alpha_reg): -1 for ultrasoft and PAW data sets only (their
  // grid tau carries no augmentation), 1 for norm-conserving cells too; ultrasoft and PAW take it always
  int mgga_alpha_reg = -1;
  // Real wavefunctions when the only k-point is Gamma (half the coefficients, two wavefunctions per
  // transform, real block algebra): -1 where possible (lobpcg, no Hubbard U, tau_gradient_form = 0), 0 never,
  // 1 required
  int real_gamma = -1;
  // real wavefunctions, single-precision phase: Rayleigh-Ritz problems solved in single precision (1) or double (0)
  int fp32_ritz = 1;
  // a grid of their own for the wavefunctions where the density cutoff exceeds four times theirs (0: never)
  int dual_grid = 1;
  // NMR on the wavefunctions' own grid when there is one (0: on the density grid)
  int nmr_dual = 1;
  int nmr_eig = 1;  // shifted eigensolver: 0 LOBPCG, 1 owner correction, 2 shared correction
  // the mixed tail's projected eigenproblem (LobpcgMixed::set_tail_eig): only its lowest pairs, 1 to 1.6% of
  // an SCF with real wavefunctions (0: the batched routine for all pairs)
  int tail_eig = 2;
  // the new X of a LOBPCG iteration as X c_x + P_new (Lobpcg::set_conj_reuse; 0: every block's product)
  int conj_reuse = 1;
  // the mixed tail: search vectors orthonormal in the small problem (LobpcgMixed::set_tail_metric), and the
  // new block normalised from its own Gram matrix (1), from X^H T and T^H T (0), or after a solve's first
  // update from c and single-precision terms (2) (set_tail_gram; 2 is no faster since 930fc8f made it exact
  // for the bands beyond nconv: PLAN.md section 9, r22)
  int tail_metric = 1;
  int tail_gram = 1;
  int tail_rot = 2;  // LobpcgMixed::set_tail_rot
  int tail_ortho = 1;  // LobpcgMixed::set_tail_ortho
  // PAW one-centre exchange and correlation on the device (1) or the host (0) (PawOneCentre::set_device)
  int paw_device = 1;
  // the device's fraction of the one-centre points, the host's threads taking the rest at the same time;
  // negative: automatic, by the device's double-precision speed and a cost model (PawOneCentre::set_device)
  double paw_device_share = -1.0;
  // the one-centre exchange and correlation of the single-precision SCF steps in single precision on the
  // device: 0 never, 1 where its double precision is slow (fp64_ratio > 4), 2 on any device
  // (PawOneCentre::set_single)
  int paw_single = 1;
  // real wavefunctions: transforms that skip the x slabs outside the wavefunction sphere (1) or full ones (0)
  int fft_prune = 1;
  // x transforms in registers with the local product: 0 never, 1 single precision, 2 both (RTX 4000 Ada,
  // 64 atoms: 12 to 26% of the SCF time in single precision, another 0.3 to 1.5% in double)
  int fft_fused = 2;
  // the fused x transforms with each line split across lanes: 0 never, 1 for lines that spill one thread's
  // registers (single precision >= 80, double >= 48), 2 for every even length >= 40 (WaveFft::set_coop)
  int fft_coop = 1;
  // Slab electrostatics (Neugebauer & Scheffler 1992; Bengtsson 1999; Sohier, Calandra & Mauri 2017):
  // dipole_correction: 1 enables self-consistent z-dipole sawtooth (mutually exclusive with coulomb_truncation="2d").
  // dipole_emaxpos: fractional jump start in [0, 1), or < 0 ("auto") to center in the largest vacuum gap.
  // dipole_eopreg: fractional jump width in (0, 1).
  // dipole_eamp: external uniform z-field in Ha/Bohr (nonzero activates sawtooth even with dipole_correction=0).
  // coulomb_truncation: "none" or "2d" (2D Coulomb cutoff along a_2 / z).
  int dipole_correction = 0;
  double dipole_emaxpos = -1.0;
  double dipole_eopreg = 0.1;
  double dipole_eamp = 0.0;
  std::string coulomb_truncation = "none";
  PlanarOptions planar;
  ScfOptions scf;
};

// One frame's result of System::label_packed.
struct PackedLabel {
  double energy = 0.0, rho_err = 0.0;
  bool converged = false;
  int iterations = 0;
  std::vector<Vec3> forces;  // Ha/Bohr (empty without forces or when not converged)
};

class System {
 public:
  System() = default;
  ~System();
  System(const System&) = delete;
  System& operator=(const System&) = delete;

  // ---- inputs ----
  Mat3 cell{};
  bool have_cell = false;
  Mat3 basis_cell{};  // optional: the cell whose plane-wave sets are used (constant basis under strain)
  bool have_basis_cell = false;
  std::vector<Species> species;
  std::vector<int> atom_species;
  std::vector<Vec3> atom_frac;
  std::vector<Vec3> kfrac;
  std::vector<double> kweight;
  // A Monkhorst-Pack mesh generated at commit (instead of an explicit k-point list), and whether the
  // crystal's symmetry reduces it and symmetrises density, forces and stress.
  bool have_kmesh = false;
  std::array<int, 3> kmesh{1, 1, 1}, kshift{0, 0, 0};
  bool use_symmetry = false;
  bool symmetry_all_translations = false;  // keep operations whose translation is not a grid vector
  // DFT+U per species: U in Ha (0: none) on the atomic shell with this label in the pseudopotential file
  // (e.g. "3D"; set with the keys hubbard_u:<species> and hubbard_shell:<species>)
  std::vector<double> hubbard_u;
  std::vector<std::string> hubbard_shell;
  // "atomic" (the wavefunctions as they stand) or "ortho-atomic" (Loewdin-orthogonalised over all atomic
  // wavefunctions of all atoms), as Quantum ESPRESSO's Hubbard_projectors (key hubbard_projectors)
  std::string hubbard_projectors = "atomic";
  SystemParams params;

  // Fails for a parameter that only takes effect in commit() once the system is committed.
  void check_settable(const std::string& key) const;
  void set_d(const std::string& key, double v);
  void set_i(const std::string& key, int v);
  void set_s(const std::string& key, const std::string& v);

  // Build everything from the inputs.
  void commit();
  // Shared by commit and the device-free capacity planner, on a fresh copy of the inputs.
  void copy_inputs(const System& src);
  void prepare_basis(int rank, int nranks);
  int fft_batch() const;
  bool committed() const { return static_cast<bool>(dev); }
  // Device memory the calculation needs, from the sizes of the committed basis (bytes).
  std::size_t estimate_arena_bytes() const;
  std::string profile_text;  // filled by profile_report()
  const std::string& profile_report();

  // ---- built by commit() ----
  // (from the process's pool of devices and back into it: Device::acquire, Device::release; declared before
  // everything that uses it, so it is released last)
  std::unique_ptr<Device, Device::Release> dev;
  Lattice lat;
  std::unique_ptr<PwBasis> basis;
  std::vector<FormFactors> ff;       // per species
  std::vector<Vec3> atom_cart;       // Cartesian positions, Bohr
  double nelec = 0.0;
  int xc_id = 0;
  Symmetry symmetry;
  std::unique_ptr<DensitySymmetrizer> symmetrizer;
  std::unique_ptr<AtomList> atoms;
  std::unique_ptr<SpeciesTables> tables;
  std::unique_ptr<Fft3d> fft;
  std::unique_ptr<RhoGrid> grid;
  std::unique_ptr<Coulomb2D> coulomb_2d;
  std::unique_ptr<DipoleCorrection> dipole;
  std::unique_ptr<PlanarEnvironment> environment;
  std::unique_ptr<IonicFields> ions;
  std::unique_ptr<EffectivePotential> potential;
  std::unique_ptr<WaveFft> wfft;
  std::unique_ptr<NonlocalProjectors> nonlocal;
  std::unique_ptr<HubbardU> hubbard;
  // Real wavefunctions: `hubbard` lives on the half sphere with the solvers; the test operators on
  // full-sphere complex wavefunctions get a second object when they are first used (ensure_full).
  std::unique_ptr<HubbardU> hubbard_full;
  std::vector<int> hubbard_shell_index;  // per species: the pseudo-atomic wavefunction of the shell, -1 none
  std::vector<double> hubbard_u_species;
  bool ultrasoft = false;                       // a species with augmentation charges
  std::unique_ptr<Augmentation> augmentation;
  std::unique_ptr<PawOneCentre> paw;          // PAW data sets: the one-centre terms (null without)
  std::unique_ptr<Hamiltonian> ham;
  std::unique_ptr<DensityBuilder> density;
  // Real wavefunctions at Gamma (gamma_real): the solvers and the SCF work with these objects on the half
  // sphere. The full-sphere projectors, Hamiltonian and density builder above then exist only once an
  // operator test asked for them (ensure_full); forces and stress expand the wavefunctions and build
  // their full-sphere projectors as scratch.
  bool gamma_real = false;
  std::unique_ptr<PwBasis> basis_g;
  std::unique_ptr<WaveFft> wfft_g;
  std::unique_ptr<NonlocalProjectors> nonlocal_g;
  std::unique_ptr<RealSpaceProjectors> rs_proj;
  std::unique_ptr<Hamiltonian> ham_g;
  std::unique_ptr<DensityBuilder> density_g;
  // The wavefunctions' own grid (Hamiltonian::set_dual), built where the density cutoff exceeds four times
  // the wavefunction cutoff: the same plane-wave spheres on the grid of four times the cutoff.
  std::unique_ptr<PwBasis> basis_w;
  std::unique_ptr<Fft3d> fft_w;
  std::unique_ptr<RhoGrid> grid_w;
  std::unique_ptr<WaveFft> wfft_w;
  std::unique_ptr<Hamiltonian> ham_w;
  std::unique_ptr<DensityBuilder> density_w;
  i32* d_gamma_pos = nullptr;  // [npw of basis_g]: position of G in the full sphere
  i32* d_gamma_neg = nullptr;  // ... of -G
  void ensure_full();
  Hamiltonian& scf_ham() { return gamma_real ? *ham_g : *ham; }
  NonlocalProjectors& scf_nonlocal() { return gamma_real ? *nonlocal_g : *nonlocal; }
  // The operations of the crystal at its present positions under which the calculation as discretised is
  // invariant, whether or not the system uses any: those of the FFT grid (and of the wavefunctions' own
  // grid), and of the k-point mesh; a single k-point at Gamma keeps them all, any other explicit list of
  // k-points only the identity. For work that relates displaced geometries (loupdft/phonons.py).
  Symmetry invariant_operations() const;
  // Half-sphere coefficients [nspin][nband][npw_pad of basis_g] to the full sphere [nspin][nband][npw_pad]
  // and back (the full ones must belong to real functions); the result is allocated in the arena.
  c64* expand_gamma(const c64* half, int nband);
  c64* contract_gamma(const c64* full, int nband);
  std::unique_ptr<WaveBlocks> blocks;
  std::unique_ptr<Lobpcg<float>> solver32;
  std::unique_ptr<Eigensolver> davidson;
  ChannelDriver* channels = nullptr;  // non-owning: davidson holds the streamed solver
  bool resident_waves() const { return davidson && !kwindows && !channels; }
  std::unique_ptr<PwBasis> basis_k;   // k-point windows: the moving view of `basis`
  std::unique_ptr<KWindows> kwindows;
  std::unique_ptr<ScfDriver> scf_driver;
  ScfResult last_scf;

  // Before the first SCF of this system: start it from the converged state of another one of the same atoms
  // in a slightly different cell (a step of a cell relaxation). The wavefunctions are carried over
  // coefficient by coefficient (Miller indices; plane waves the other basis lacks start at zero), each
  // k-point from the same one of the source or its time reverse (the two meshes must agree in fractional
  // coordinates). Both systems are alive on the device.
  void adopt(System& src);
  // Run the self-consistent field loop with the current parameters; results in last_scf.
  void scf();
  // Forces and stress of the last SCF state; results in last_forces / last_stress.
  void forces_and_stress() { derivatives(true, true); }
  // ... either of them alone
  void derivatives(bool want_forces, bool want_stress);
  // New fractional positions of the same atoms in the same cell. Basis, transforms, tables and the
  // electronic state stay: the next scf() starts from the wavefunctions and the density it has (the density
  // carried along with the atoms). The symmetry operations in use must also map the new positions onto
  // themselves (they shaped the k-points); otherwise the call fails and a new system is needed.
  void set_positions(const std::vector<Vec3>& frac);
  // Several frames of this system (fractional positions of the same atoms in the same cell) solved together
  // as one packed SCF (system_packed.cu): every frame a channel of one Hamiltonian, one eigensolver and one
  // density pass for all. Leaves this system's own state untouched. Norm-conserving, one spin, complex
  // wavefunctions, without symmetry, Hubbard term or k-point windows.
  std::vector<PackedLabel> label_packed(const std::vector<std::vector<Vec3>>& frames, bool want_forces);
  i64 last_packed_h_ = 0;  // H applications of the last label_packed (all frames)
  // the wavefunctions extrapolated after a move (ScfOptions::restart_waves, its automatic choice resolved)
  bool extrapolate_waves() const;
  // the precision of an XL-BOMD step budget's steps (ScfOptions::restart_xl_fp32 resolved; 0 without a budget)
  int xl_fp32_mode() const;
  std::unique_ptr<Forces> forces;
  std::unique_ptr<Stress> stress;
  ForceTerms last_forces;
  StressTerms last_stress;
  // NMR shielding tensors of the last SCF state (system_nmr.cu); results in last_nmr.
  void nmr(const NmrOptions& opt);
  NmrResult last_nmr;
  int nbands = 0;

  // Operator-level test entry: runs the named operator on host buffers (sizes are checked).
  void test_op(const std::string& op, const void* in, i64 in_bytes, void* out, i64 out_bytes);

  int natoms() const { return static_cast<int>(atom_species.size()); }

  // ---- several GPUs (PLAN.md section 15) ----
  // With params.gpus listing more than one GPU, this system is rank 0 of a group and `peers` are the other
  // ranks' systems: the same inputs, each holding its own contiguous slice of the k-points, driven by
  // rank_threads. scf, derivatives, set_positions and nmr run on every rank; the results here are the
  // group's (eigenvalues and occupations of all k-points). psi and the basis arrays are this rank's.
  std::vector<std::unique_ptr<Comm>> comms;     // one per rank (held by rank 0)
  std::vector<std::unique_ptr<System>> peers;   // ranks 1 .. G-1
  std::unique_ptr<RankThreads> rank_threads;
  Comm* comm = nullptr;                          // this rank's; null with one GPU
  KSlice kslice;                                 // this rank's k-points among all (nk_all = 0: one GPU)
  bool band_split = false;                       // the group splits the bands of one k-point (gpu_split)
  bool kpar() const { return comm && !band_split; }  // the group divides the k-points
  std::vector<Vec3> kfrac_all;                   // every k-point of the calculation, and its weight
  std::vector<double> kweight_all;
  int ranks() const { return comm ? comm->size() : 1; }
  System& rank_system(int r) { return r == 0 ? *this : *peers[r - 1]; }
  // f on every rank's system, each in its rank's thread (the parameters copied to the peers first), or on
  // this system alone with one GPU
  void on_ranks(const std::function<void(System&)>& f);
  // the GPU this system runs on when params.gpus names one (the C interface makes it current); -1: any
  int home_gpu() const;
  // this rank's part of v[nspin][nk_all][per] (v itself with one GPU)
  std::vector<double> own_channels(const std::vector<double>& v, int per) const;

 private:
  void commit_rank();
  void scf_rank();
  void derivatives_rank(bool want_forces, bool want_stress);
  void set_positions_rank(const std::vector<Vec3>& frac);
  std::unique_ptr<GipawData> gipaw_cache;
  void nmr_rank(const NmrOptions& opt, const GipawData& gipaw, int nocc);
  int stream_history_capacity_ = 0;
  void check_streamed_options() const;
  void drop_group() noexcept;
  // several GPUs: the group's sum of every term (each rank holds its k-points' part, rank 0 the rest)
  void reduce_terms(ForceTerms& f);
  void reduce_terms(StressTerms& s);

 public:

  // ---- introspection for tests: named integers, reals and arrays ----
  i64 get_i(const std::string& key) const;
  double get_d(const std::string& key) const;
  // Copies the named array into buf (bytes must match exactly).
  void get_array(const std::string& name, int index, void* buf, i64 bytes) const;
};

}  // namespace ldft
