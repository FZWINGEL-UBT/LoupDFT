# Solvation, Embedding & QM/MACE Coupling

LoupDFT provides a native GPU one-electron external-potential engine (`ext1e`), implicit continuum solvation models (SwIG C-PCM / COSMO / IEF-PCM / SS(V)PE / SMD and $O(N)$ ddCOSMO / ddPCM), explicit static and variational Thole-damped polarizable embedding (`loupdft.solvation`), and a cross-engine QM/MACE orchestrator (`loupdft.qmml`) coupling LoupDFT with LoupMD's `MACE-POLAR-1-M/-L` foundation models.

All implicit solvent and explicit embedding models interoperate uniformly across closed-shell [`NativeRKS`](molecular-gto.md), open-shell [`NativeUKS`](molecular-gto.md#open-shell-uks-and-roks), analytic nuclear gradients, ASE geometry optimization (`NativeCalculator`, `optimize`, `optimize_shielding`), [molecular GIAO and Curie pNMR shielding](nmr.md#solvated-and-embedded-giao-nmr), and closed-shell [`TenXC.v4`](nmr.md#solvated-and-embedded-giao-nmr) correlated GIAO NMR. [TenXC v10](../limitations.md#tenxc-v10-scope) is vacuum-only.

For full literature citations and exact working equations, see [Solvation & QM/MACE Sources](../PAPER_SOURCES_SOLVATION.md).

---

## Architecture & GPU 1e external-potential engine (`ext1e`)

The solvation and embedding stack is isolated cleanly across LoupDFT's layer hierarchy so the core engine stays MIT-licensed and independent of LoupMD:

| Layer | Files / Classes | Responsibility |
| --- | --- | --- |
| L1 (Numerics) | `src/numerics/gto_ext1e.{hpp,cu}` | Rys-quadrature GPU 1e external-potential kernels ($l \le 6$; register fast path for $l_a, l_b \le 2$; spherical & Cartesian) for bare $1/r$ and Gaussian-smeared $\operatorname{erf}(\zeta_a r_a)/r_a$ charges/dipoles, fields, Hessians, GIAO $H^{(1,B)}$, QM Pulay gradients, single-center auxiliary integrals, and local Gaussian Pauli walls |
| L3 (Operators) | `src/operators/gto_solvation.{hpp,cu}` | `GtoExtBasis`, matrix-free `GtoPcm` (SwIG/ISWIG PCM), $O(N)$ `GtoDdCosmo` (ddCOSMO/ddPCM), and variational `GtoPe` (Thole-damped PE) |
| L5 (C ABI) | `include/loupdft_solv.h`, `src/api/gto_solv_api.cu` | 24 `ldft_solv_*` C functions backed by an opaque `ldft_solv*` handle using pooled `Device::acquire` (default 256 MiB arena) |
| Python Solvation | `loupdft.solvation` (`SolvEngine`, `ImplicitSolvent`, `Embedding`) | `ctypes` bindings, 36-solvent SMD database (`SOLVENT_DB`), smooth analytical SMD CDS SASA, Lagrange RI far-field split, `weakref` mean-field binding |
| Python QM/MACE | `loupdft.qmml` (`PolarMacePolarizer`, `SnapshotNMRPipeline`, `CoupledQMMLMD`) | Pure-Python MIT orchestrator with **strictly lazy** `loupmd` imports (never linked into `libloupdft.so`) |

### Unified external-potential kernels (`SolvEngine`)

`SolvEngine(mol, auxmol=None, arena_mib=256.0)` wraps `ldft_solv*` directly in Hartree atomic units (Bohr, Hartree, elementary charge $e$). For external sites $a$ at $\mathbf{R}_a$ with charges $q_a$, dipoles $\mathbf{p}_a$, and Gaussian damping exponents $\zeta_a = 1/(\sqrt{2}\sigma_a)$ ($\zeta_a = 0$ selects bare $1/r_a$, Gill & Adamson 1996; Laio et al. 2002):

$$
V_{\text{ext},\mu\nu} = -\sum_a \left[
  q_a \left\langle \phi_\mu \middle| \frac{\operatorname{erf}(\zeta_a r_a)}{r_a} \middle| \phi_\nu \right\rangle
  + \mathbf{p}_a \cdot \left\langle \phi_\mu \middle| \nabla_{\mathbf{R}_a} \frac{\operatorname{erf}(\zeta_a r_a)}{r_a} \middle| \phi_\nu \right\rangle
\right].
$$

Key low-level operators exposed on `SolvEngine` (and module-level helpers in `loupdft.solvation`):

- **`ext_vmat` / `ext_phi_field`**: Evaluates $V_{\text{ext}}$ and electronic electrostatic potentials $\phi_e$, electric fields $\mathbf{E}_e = -\nabla\phi_e$, and symmetric Hessians $\partial_i\partial_j\phi_e$ (`xx, xy, xz, yy, yz, zz`) on GPU.
- **`ext_giao_h1`**: Computes the antisymmetric London-orbital magnetic derivative $V_{\text{ext},x,\mu\nu}^{(1,B)} = +\frac{1}{2}[(\mathbf{R}_\mu - \mathbf{R}_\nu) \times \langle\phi_\mu | \mathbf{r} V_\text{ext} | \phi_\nu\rangle]_x$ skipping one-center shell pairs.
- **`ext_grad_qm`**: Exact QM-atom Pulay nuclear gradient $\partial/\partial\mathbf{R}_I \operatorname{Tr}[D V_\text{ext}]$.
- **`aux_v_from_sites` / `aux_phi_field` / `aux_grad_qm`**: Single-center auxiliary Gaussian contractions ($O(N_\text{aux} N_\text{MM})$) used for Lagrange charge-constrained RI far-field embedding.
- **`pauli_vmat_giao` / `pauli_grad`**: Closed-form 3-Gaussian overlap matrices, GIAO magnetic derivatives, and exact QM/MM nuclear gradients for a strictly local Gaussian repulsive wall $V_\text{pauli}(\mathbf{r}) = \sum_a A_a \exp(-\beta_a |\mathbf{r} - \mathbf{R}_a|^2)$. Because the wall is multiplicative rather than a non-local projector, exact GIAO gauge-origin invariance holds without projector London phases (Jørgensen et al. 2022).
- **`eval_qm_fields(mol, dm_tot, sites_bohr, sigmas_bohr, need_hess=True, engine=None)`**: Evaluates total (nuclear + electronic) Gaussian-convolved QM potentials, gradients $\nabla\tilde{\phi}_\text{QM} = -\tilde{\mathbf{E}}_\text{QM}$, and optional Hessians across multiple probe widths $\sigma_s$.
- **`eval_spin_dipole_matrix(mol, dm_spin, atom_coords=None, engine=None)`**: Evaluates the exact traceless spin-dipole hyperfine tensor $T_{\text{sd},ij}$ on GPU from the $\zeta = 0$ electrostatic Hessian (subtracting $\frac{1}{3}\operatorname{Tr}(H)\mathbf{I}$ cancels the $-\frac{4\pi}{3}\delta(\mathbf{r}_N)$ contact term identically).

---

## Implicit continuum solvation (`ImplicitSolvent`)

`loupdft.solvation.ImplicitSolvent` implements smooth, GPU-native continuum solvation models that attach to `NativeRKS`, `NativeUKS`, `TenXC`, `NativeCalculator`, `optimize`, `optimize_shielding`, and `shielding(..., device="native")` via `solvent=...`.

### Supported continuum models

| `method` | Formulation & GPU Solver | Default Cavity Radii & Lebedev Order | Notes |
| --- | --- | --- | --- |
| `"cpcm"` / `"c-pcm"` | SwIG C-PCM ($f(\varepsilon) = (\varepsilon - 1)/\varepsilon$), matrix-free GPU Jacobi-PCG | Modified Bondi ($\text{H}=1.1\ \text{Å}$), `vdw_scale=1.2`, order `29` | Smooth Gaussian surface charges (`swig_mode="swig"` or `"iswig"`; York & Karplus 1999; Lange & Herbert 2010) |
| `"cosmo"` | SwIG COSMO ($f(\varepsilon) = (\varepsilon - 1)/(\varepsilon + 0.5)$), GPU Jacobi-PCG | Modified Bondi ($\text{H}=1.1\ \text{Å}$), `vdw_scale=1.2`, order `29` | Conductor-like screening with $x = 0.5$ |
| `"iefpcm"` / `"ief-pcm"` | SwIG IEF-PCM, matrix-free GPU **BLAS CGS2 GMRES(30)** + variational adjoint | Modified Bondi ($\text{H}=1.1\ \text{Å}$), `vdw_scale=1.2`, order `29` | Exact finite-$\varepsilon$ electrostatics down to low-dielectric NMR solvents ($\text{CDCl}_3$, toluene) |
| `"ssvpe"` / `"ss(v)pe"` | SwIG symmetric SS(V)PE, GPU **BLAS CGS2 GMRES(30)** + adjoint | Modified Bondi ($\text{H}=1.1\ \text{Å}$), `vdw_scale=1.2`, order `29` | Symmetrized integral equation formalism |
| `"smd"` | SwIG IEF-PCM + smooth analytical SwIG SASA non-electrostatic CDS | SMD intrinsic Coulomb radii (Marenich et al. 2009), `vdw_scale=1.0`, order `41` | CDS (`e_cds`, `g_cds`, including 2-body pairs and 3-body $T_{N,C}$) enters energy & nuclear gradients, not $F_{\mu\nu}$ or GIAO directly |
| `"ddcosmo"` | $O(N)$ overlapping-sphere domain decomposition COSMO in $Y_{lm}$ ($l \le l_\text{max}$), GPU Jacobi+DIIS + adjoint | `1.1 * UFF` (matches PySCF ddCOSMO default), `lmax=6`, `eta=0.1`, order `17` | Zero surface tessellation; ideal outer bulk continuum for large QM/MACE droplets |
| `"ddpcm"` | $O(N)$ domain decomposition PCM, GPU sparse **BLAS CGS2 GMRES(30)** + adjoint | `1.1 * UFF`, `lmax=6`, `eta=0.1`, order `17` | Exact finite-$\varepsilon$ boundary conditions with linear $O(N)$ scaling (Stamm et al. 2016) |

!!! tip "BLAS CGS2 GMRES acceleration"
    Both `GtoPcm::solve_gmres` (IEF-PCM / SS(V)PE / SMD) and `GtoDdCosmo::solve_B_gmres` (ddPCM) use 2-pass Classical Gram–Schmidt (`CGS2`) via batched BLAS `dgemv` and a single-`dgemv` basis update (`459c983`), replacing sequential per-dot-product MGS2 loops and cutting host–device synchronizations by roughly $15\times$.

### Built-in solvent database & `ImplicitSolvent` parameters

`SOLVENT_DB` ships 36 SMD solvent parameter sets (Marenich, Cramer & Truhlar 2009) plus common aliases resolved case- and punctuation-insensitively by `resolve_solvent(name)` (e.g., `"water"`/`"h2o"`/`"d2o"`, `"dmso"`/`"dmsod6"`, `"chloroform"`/`"cdcl3"`, `"toluene"`, `"acetonitrile"`/`"mecn"`, `"methanol"`/`"meoh"`, `"ethanol"`/`"etoh"`, `"thf"`, `"dcm"`/`"ch2cl2"`, `"acetone"`, `"dmf"`), with automatic fallback to PySCF's Minnesota solvent database when installed.

| Parameter | Default | Description |
| --- | --- | --- |
| `method` | `"cpcm"` | `"cpcm"`, `"cosmo"`, `"iefpcm"`, `"ssvpe"`, `"smd"`, `"ddcosmo"`, `"ddpcm"` |
| `solvent` | `"water"` | Solvent name or alias resolved via `resolve_solvent()` |
| `eps` | `None` | Static dielectric constant override (defaults to the solvent's table value) |
| `radii` | `None` | `None` (method default), `"bondi"`, `"uff"`, per-element/Z dict (Bohr), or `(natm,)` ndarray (Bohr) |
| `vdw_scale` | `None` | Cavity scaling factor (`1.2` Bondi PCM, `1.1` UFF/ddCOSMO, `1.0` SMD or custom dict) |
| `r_probe` | `0.0` | Additive solvent probe radius in $\text{Å}$ |
| `lebedev_order` | `None` | Angular order (`29` PCM, `41` SMD, `17` ddCOSMO/ddPCM) |
| `lmax`, `eta` | `6`, `0.1` | Real spherical harmonic truncation and switching width for `ddcosmo`/`ddpcm` |
| `swig_mode` | `"swig"` | `"swig"` (standard) or `"iswig"` |
| `tol`, `max_iter` | `1e-12`, `200` | Iterative linear-solver residual tolerance and iteration limit |
| `adaptive_tol` | `False` | During the SCF, solve to $\mathrm{clip}(\texttt{tol\_ratio}\cdot\max|D - D_\text{prev}|,\ \texttt{tol},\ \texttt{tol\_loose})$; back to `tol` from the first `is_final=True` call after `bind()` (end of SCF, reference solve of NMR/gradient code), so properties and finite-difference responses always see tight solves. On ala4 PBE0/pcSseg-1 IEF-PCM: half the GMRES iterations, SCF+GIAO $\approx 31 \to 24$ s, shieldings within $10^{-4}$ ppm |
| `tol_loose`, `tol_ratio` | `1e-6`, `1e-3` | Loosest tolerance and density-change factor for `adaptive_tol` |
| `solvent_descriptors` | `None` | Custom 7-tuple `(n, alpha, beta, gamma, eps, phi, psi)` (or PySCF 8-tuple) |
| `grid_level` | `None` | Volume integration grid level for `ddcosmo`/`ddpcm` (reuses `mf.grids` when `None`) |

---

## Explicit & polarizable embedding (`Embedding`)

`loupdft.solvation.Embedding` exposes four explicit environment models through the same duck-typed protocol (`embedding=...` on `NativeRKS`, `NativeUKS`, `TenXC`, `NativeCalculator`, `optimize`, and `shielding`). All coordinates and parameters passed directly to `Embedding` are in **atomic units** (`Bohr`, `e`, `e*Bohr`, `Bohr^-1`, `Bohr^3`, `Ha`):

1. **Static electrostatic embedding (bare or Gaussian-smeared):**
   Pass `coords`, `charges`, and optionally `dipoles`. With `site_zval` every static site is a **nucleus + electron cloud** pair: a bare point nucleus $+Z_\text{val}$ and a normalized Gaussian cloud of charge $q_a - Z_\text{val}$ carrying the dipole. `nucleus_cloud_params(symbols, zval=None, sigma_ang=None)` returns the valences (H 1, C 4, N 5, O 6, F 7, Na 1, P 5, S 6, Cl 7) and Gaussian exponents `alphas` in Bohr⁻¹. Equivalently, set `smearing_sigma` in Bohr; `alphas` is $1/(\sqrt{2}\sigma)$. Static `site_zval` does not use RI or Thole PE.

   The same default widths apply to `SnapshotNMRConfig(charge_split=True)`. For a Slater orbital $R(r)\propto r^{n-1}e^{-\zeta r}$, the radial probability is proportional to $r^{2n}e^{-2\zeta r}$, so $3\sigma^2=\langle r^2\rangle=(2n+2)(2n+1)/(2\zeta)^2$. Using [Clementi–Raimondi](https://doi.org/10.1063/1.1733573) valence $np$ exponents (Na: $3s$; H: STO-3G $1s$, 1.24 Bohr⁻¹) gives H 0.43, C 0.53, N 0.44, O 0.38 Å. This corrects widths for $n>1$; set `sigma_ang` or `split_cloud_sigma_ang` per element to use other widths in Å.
2. **Lagrange charge-constrained RI far-field split (`r_cut`):**
   For large static environments, sites with minimum distance $\ge r_\text{cut}$ from the QM region are contracted through the auxiliary basis via $V_\text{ext,far} = -\sum_P (\mu\nu|P) c_{\text{ext,far}}[P] - \lambda_\text{far} S$, enforcing exact electronic monopole conservation and scaling as $O(N_\text{aux} N_\text{MM})$. Automatically enabled at $7.0\ \text{Å}$ ($\approx 13.23\ \text{Bohr}$) when $N > 2000$ for static embedding (or explicitly via `r_cut` in Bohr). In GIAO NMR, `far_field_cfit()` injects $-c_\text{ext,far}$ directly into `GtoDf::giao_jk` and $-\lambda_\text{far} S^{(1,B)}$ into `giao_h1`, preserving exact gauge-origin invariance at zero extra 3-center integral cost.
3. **Track 3B — Variational Thole-damped Polarizable Embedding (`GtoPe`):**
   Supply `polarizabilities` as `(N,)` isotropic values or `(N, 6)` / `(N, 3, 3)` symmetric tensors in $\text{Bohr}^3$ alongside `thole_a=2.1304` (Olsen, Aidas & Kongsted 2010), `damp_perm=True`, and **`mol_ids`** (`(N,)` integer molecule IDs). Passing `mol_ids` excludes intramolecular dipole–dipole and permanent-field self-polarization within each classical solvent molecule (`459c983`). Induced dipoles are solved variationally on GPU by matrix-free CG with exact analytical QM and MM nuclear gradients (`g_qm`, `g_mm`).
4. **Track 3A — Bidirectional external polarizer (`polarizer=...`):**
   Accepts any callable implementing the two-channel protocol `(phi_2s, grad_phi_2s, dm_tot, is_final) -> (charges, dipoles, e_pol, fock_dphi_2s, fock_dgrad_2s)` (such as `PolarMacePolarizer`), plus optional `pauli_wall={"amplitudes": A, "exponents": beta}` (also accepts `"heights"` or tuple `(A, beta)` in Ha and $\text{Bohr}^{-2}$). The wall works with every embedding model; with `fuse_pauli=True` (default) it is computed inside the same GPU pass as the electrostatic $V$, GIAO $h^{(1)}$ and QM gradient wherever one call covers all sites (the RI near/far split keeps a separate pass).

### Combined embedding + continuum & zero-rebuild updates

- **Three-layer semi-explicit solvation:** Pass **both** `embedding=emb` and `solvent=solv` to `NativeRKS`, `NativeUKS`, `TenXC`, or `shielding()` to wrap an inner QM core and an explicit polarizable/electrostatic solvent shell inside an outer continuum (e.g., $O(N)$ `ddcosmo` or `iefpcm`).
- **Fast environment swaps:** `mf.update_embedding(new_emb)` and `mf.update_solvent(new_solv)` rebind the external model in place without rebuilding the DF tensor or XC grids.
- **QM + MM analytical gradients:** `g_qm, g_mm = mf.nuc_grad(return_mm=True)` returns both the `(natm, 3)` QM nuclear gradient and the `(N_env, 3)` MM-site gradient in Hartree/Bohr (also cached on `mf.grad_mm`).
- **Prompt arena release:** `ImplicitSolvent`, `Embedding`, `DensityFit`, and `NativeRKS`/`NativeUKS` bind via `weakref` (no reference cycles) and expose `.close()` (and context manager support on `NativeRKS`/`NativeUKS`) to free GPU arenas promptly between snapshots.

---

## Cross-engine QM/MACE coupling (`loupdft.qmml`)

`loupdft.qmml` is a pure-Python MIT orchestrator that imports `loupmd` strictly lazily inside runtime methods. It bridges LoupDFT's GPU GTO engine with LoupMD's zero-fine-tuning MACE foundation models for two complementary production workflows: **Mode A** (explicit-solvent MD snapshot NMR) and **Mode B** (live conservative coupled QM/ML-MD).

### Track 3A: `PolarMacePolarizer` (`MACE-POLAR-1-M/-L`)

`PolarMacePolarizer` implements bidirectional self-consistent coupling between LoupDFT's SCF and LoupMD's `MACE-POLAR-1-M` or `MACE-POLAR-1-L` models (Batatia et al., *arXiv:2602.19411*, 2026):

- **Monopole-only guard:** `MACE-POLAR-1-S` ($l_\text{max}=0$) has identically zero atomic dipoles and zero electric-field response; `PolarMacePolarizer` rejects it by default (`allow_monopole_only=False`) as well as non-long-range MACE models.
- **Two-width Gaussian fields & mean-potential gauge:** `eval_qm_fields` computes the electronic potential, gradient (and Hessian) for all probe widths in one GPU pass (`SolvEngine.ext_phi_field_multi` / `ldft_solv_ext_phi_field_multi`, up to 4 widths per pass, site-parallel kernel with a fixed-order, bitwise-reproducible reduction): on ala4 pcSseg-1 with 849 water sites, 300 → 38 ms per SCF cycle (675 → 97 ms with Hessians). Evaluates Gaussian-convolved QM potentials and gradients at `MACE-POLAR-1`'s native probe widths $\sigma_f = (1.5, 3.0)\ \text{Å}$ (`POLAR_SIGMA_F_ANG`), converts atomic units (`Ha`, `Bohr`) to LoupMD units (`V`, `Å`, `eV`), subtracts the per-channel mean potential (`gauge_subtract_mean=True`) to match `PolarLR`'s $k = 0$ convention, and restores the exact mean-potential chain-rule terms on energy, Fock adjoint, and MM forces (`last_mm_forces_au()`).
- **Physical vs. variational modes:**
    - **`mode="physical"` (Mode A snapshot NMR):** `Embedding` uses the physical $(q_a,\mathbf{p}_a)$ at the requested width (default 1.5 Å), or a bare nucleus plus a Gaussian cloud with `split=(z_val, cloud_sigma)`. The model's probe widths do not change. `Embedding.grad` holds the returned multipoles fixed and moves each nucleus and cloud together. This is the explicit interaction derivative, **not** a neural-response force or a conservative MD force.
    - **`mode="variational"` (Mode B NVE dynamics):** Because `MACE-POLAR-1` uses an unrolled 2-step non-variational neural SCF + `OneBodyMLPFieldReadout`, naive physical multipoles do not satisfy $\partial E_\text{tot}/\partial D = 0$. Variational mode feeds the exact neural external-field adjoints $(\partial E_\text{tot}/\partial\tilde{\phi}_{a,s}, \partial E_\text{tot}/\partial\nabla\tilde{\phi}_{a,s})$ across **both** probe widths back into the QM Fock matrix and returns complete $E_\text{ML}(\tilde{\phi}_\text{QM})$ as `e_pol` (zero electrostatic double-counting), guaranteeing exact conservative forces and Newton's 3rd law.
- **FP32 SIMT convergence floor:** `MACE-POLAR-1` executes its message-passing GEMMs in FP32 SIMT, introducing a small energy scatter on large droplets ($300+$ solvent atoms). `PolarMacePolarizer.recommended_conv_tol_ha` reports `max(1e-7, 2e-9 * N_env)` Ha, which `NativeRKS.kernel()` and `NativeUKS.kernel()` apply automatically to the $|\Delta E|$ check while keeping strict commutator convergence (`conv_tol_grad`) and pure-FP64 behavior untouched (`206c671`).

### Responding waters: `ResponsiveWaters` (`loupdft.responsive_water`)

Default of `SnapshotNMRConfig.preset("full_mace")`. Waters within 6 Bohr of the solute (`responsive_r_cut_ang`) are not MACE-POLAR charges but frozen molecules with the occupied orbitals of one gas-phase calculation. No quantum calculation runs on the solvent and nothing is fitted to shieldings:

- **Solute:** feels the waters' real densities (Gaussian multipoles plus the density-fitted rest), the Huzinaga repulsion of their orbitals and PBE[ρ + ρ_w] − PBE[ρ] on the solver's grid.
- **Waters:** feel the solute, each other and the MACE-POLAR solvent farther out. Their orbitals follow every SCF cycle through a precomputed inverse orbital Hessian, U = −(A + B)⁻¹V.
- **Shielding:** the waters' orbitals and their field response enter through the first-order density of all orbitals together (`joint_shielding`).

Mean absolute errors in ppm against PBE0/pcSseg-1 with all molecules within 2.5 Å in the QM region, 40 frames of Ac-Ala₄-NH₂ in water:

| | amide ¹H | ¹Hα | amide ¹⁵N | ¹³C=O | ¹³Cα | ¹⁷O=C |
|---|---|---|---|---|---|---|
| responding waters | 0.39 | 0.19 | 6.2 | 1.1 | 0.9 | 6.7 |
| fixed waters (`responsive_water=False`) | 1.11 | 0.40 | 8.0 | 2.1 | 1.9 | 37 |

One frame (53 QM atoms) takes 7 to 8 s on one MI210 with the templates stored, 3.5 s with fixed waters.

Limits: closed-shell solutes, one GPU, PBE or PBE0, `lagged_hooks` and `freeze_polarizer` with stored density fitting, no nuclear gradients, no dielectric tested together with it. Only water responds; other solvent molecules keep their MACE-POLAR multipoles. The energy is not meant for energy differences. Templates (one per water shape, about 1.5 s each on one core) are stored in `$LOUPDFT_CACHE` (default `~/.cache/loupdft`), so the first frames take longer.

### Mode A: Explicit & semi-explicit snapshot NMR (`SnapshotNMRPipeline`)

`SnapshotNMRConfig.preset("periodic")` requires a neutral whole cell. The sum of the QM charge and the actual static or returned solvent charges must be zero within $10^{-4}\,e$. Include counterions for charged solutes. For an automatically loaded ionic solvent model give the molecular charges by formula in `solvent_charges`; injected or pre-exported models must already produce the right solvent charge. No compensating background or periodic gradients are provided. With a droplet cavity the continuum uses the current embedding multipoles, or the held values after the polarizer freezes.

`SnapshotNMRPipeline(SnapshotNMRConfig(...))` runs LoupMD explicit-solvent MD sampling followed by GPU-native solvated GIAO or open-shell Curie pNMR across decorrelated snapshots (Flaig, Beer & Ochsenfeld 2012; Dračínský & Bouř 2010):

- **Coupling levels (`SnapshotNMRConfig.level`):**
    - `"0"` (`"implicit"`): Implicit continuum only (`outer_method`, `outer_solvent`).
    - `"1"` (`"cluster"` / `"mechanical"`): Inner QM core (`qm_mol_ids` + optional 1st solvation shell within `r_qm_shell`) + outer continuum.
    - `"2"` (`"ee"` / `"electrostatic"`): One-shot electrostatic embedding (zero-field `MACE-POLAR-1` smeared multipoles, or classical charges if `classical_charge_map` is set) + optional outer continuum.
    - `"3a"` (`"polar_mace"`): Self-consistent bidirectional `PolarMacePolarizer(mode="physical")` + optional outer continuum.
    - `"3b"` (`"thole"` / `"pe"`): Variational GPU Thole-damped PE (passing droplet `mol_ids` and bare classical electrostatics by default) + optional outer continuum.
- **Two-stage LoupMD trajectory generation (`generate_snapshots`):** Runs NPT equilibration (`MTK` barostat with `pressure_bar`, `tdamp_fs`, `pdamp_fs`, falling back to `LangevinBAOAB`/`Langevin`) with `md_npt_model="off24-medium"` (because `MACE-POLAR-1` refuses NPT barostats in LoupMD), including automatic Maxwell–Boltzmann velocity initialization and brief pre-relaxation (`relax_first=True`), followed by NVT production (`BAOAB` / `Langevin`) with `md_nvt_model` (`"off24-medium"` or `"polar1-m"`).
- **Whole-molecule PBC carving & Kabsch warm-starts:**
    - `unwrap_and_carve_droplet(...)` unwraps every molecule via a Prim spanning tree (preserving covalent bonds across arbitrary triclinic PBCs), centers the solute COM at the origin, wraps intact solvent molecules by COM, promotes whole 1st-shell molecules within `r_qm_shell` into `Q`, retains explicit embedding molecules within `r_drop` in `E`, and flags `needs_outer_continuum` when outer molecules are truncated.
    - `outer_cavity="auto"` (the default) starts the outer continuum at the droplet's edge (`r_drop + outer_pad_ang` around the solute atoms), polarized by the embedded multipoles too. This needs Level 2 or 3A and a PCM method (`iefpcm`, `cpcm`, ...). With ddCOSMO, ddPCM, SMD or Level 3B the cavity stays on the QM atoms, where the continuum overlaps the embedded solvent; a warning says so. `outer_cavity="qm"` restores that behaviour, which was the only one in earlier versions.
    - `kabsch_align` / `reorthonormalize_dm0` align each snapshot onto the reference solute frame (proper rotation $\det R = +1$) to warm-start SCF when `qm_mol_ids` match (`206c671`), then `rotate_shielding_tensors` rotates the computed shielding tensors back to the original droplet frame.
- **Referencing, statistics, and multi-workstation sharding:**
    - `compute_reference_shielding` computes internal TMS/DSS references in the matched solvent model (canceling spherical-cavity bulk magnetic susceptibility identically), while `bms_external_correction_ppm(chi_v_solv_si_1e6, chi_v_ref_si_1e6, geometry="parallel"|"perpendicular")` provides Live & Chan (1970) external coaxial BMS corrections.
    - `run_on_frames(..., shard_idx=i, num_shards=K, output_dir=...)` shards snapshots cleanly across workstations, logs live JSON/CSV summaries with `block_average_sem` and `convergence_curve`, and combines shards with `SnapshotNMRPipeline.merge_shards(...)`.
    - Supports both closed-shell GIAO (`spin=0`) and open-shell UKS Curie pNMR (`spin > 0`, `temperature_K`, `g_tensor`, `isotopes`).
    - On the Mode A aqueous acetone benchmark (`benchmarks/solvation_nmr/run_benchmark.py`, $O(N)$ ddCOSMO outer continuum, commit `206c671`), end-to-end throughput reached **`7.77 s/snapshot`** on a single RTX A4000.

### Mode B: Live conservative coupled QM/ML-MD (`CoupledQMMLMD`)

`CoupledQMMLMD` runs symplectic **Velocity-Verlet NVE** (`integrator="nve"`) or **BAOAB Langevin NVT** (`integrator="baoab"`, Leimkuhler & Matthews 2013) dynamics for both closed-shell (`spin=0`) and open-shell (`spin > 0`) QM solutes inside a live MACE solvent environment with two double-counting-free energy schemes:

1. **Additive QM/MACE (`scheme="additive"`, default):**

    $$
    E = E_\text{QM}(Q; V_E) + E_\text{ML}(E) + E_\text{non-elec}(Q, E).
    $$

    Selects `polarizer_mode="variational"` (recommended for conservative NVE with `MACE-POLAR-1-M/-L`: exact `g_ext` Fock adjoint + zero double-counting), `"physical"` (ablation without `g_ext` adjoint), `"thole"` (variational Thole PE + `ff_env`), or `"static"`. Non-electrostatic $Q\text{–}E$ interactions use Lorentz–Berthelot UFF Lennard-Jones 12-6 (or repulsive-only $r^{-12}$ Pauli when `lj_repulsive_only=True`) via `eval_lj_non_electrostatic`, plus optional cross-region DFT-D3(BJ) (`use_d3=True`).
2. **Mechanical Subtractive ONIOM (`scheme="oniom"`):**

    $$
    E = E_\text{QM,vac}(Q) + E_\text{ML}(Q + E) - E_\text{ML}(Q),
    $$

    using two separate LoupMD `ForceField` instances (`ff_env` for $Q + E$, `ff_qm` for isolated $Q$) so neither engine thrashes its neighbor list.

`CoupledQMMLMD.run(steps)` warm-starts each step from the previous step's re-orthonormalized orbitals and returns `CoupledMDResult` containing time series (`times_fs`, `e_pot_ev`, `e_kin_ev`, `e_tot_ev`, `temperature_K`), linear-regression NVE drift (`drift_mev_per_atom_per_ps`, `max_abs_drift_mev_per_atom`), final coordinates/velocities, and wall time.

---

## Python usage examples

=== "Implicit solvation (SCF, grad, Opt & GIAO)"

    ```python
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS
    from loupdft.solvation import ImplicitSolvent
    from loupdft.molecular_nmr import giao_shielding, shielding
    from loupdft.molecular_opt import optimize

    mol = gto.M(
        atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47",
        basis="pcSseg-2",
        unit="Angstrom",
        verbose=0,
    )

    # SwIG IEF-PCM, SMD, C-PCM, COSMO, SS(V)PE, ddCOSMO, or ddPCM
    solv = ImplicitSolvent(method="iefpcm", solvent="cdcl3")
    with NativeRKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", solvent=solv) as mf:
        e_solv = mf.kernel()
        grad = mf.nuc_grad()                   # (natm, 3) Ha/Bohr including smooth cavity grad
        sigma = giao_shielding(mf, tol=1e-8)   # exact GIAO-PCM (gauge-origin invariant)

    # One-call solvated geometry optimization (SMD with analytical CDS gradient)
    res = optimize(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.12], [0.0, 0.80, -0.45], [0.0, -0.74, -0.49]],
        xc="pbe0",
        basis="def2-svp",
        solvent=ImplicitSolvent(method="smd", solvent="water"),
        fmax=0.01,
    )

    # One-call solvated shielding with O(N) ddCOSMO (also supports xc="tenxc"!)
    sigma_dd, iso_dd = shielding(
        res.symbols, res.positions,
        xc="pbe0", basis="pcSseg-2", device="native",
        solvent=ImplicitSolvent(method="ddcosmo", solvent="water"),
    )
    ```

=== "Thole PE & combined embedding + continuum"

    ```python
    import numpy as np
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS
    from loupdft.solvation import ANG_TO_BOHR, Embedding, ImplicitSolvent
    from loupdft.molecular_nmr import giao_shielding

    mol = gto.M(
        atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47",
        basis="def2-svp",
        unit="Angstrom",
        verbose=0,
    )

    # One explicit water molecule in the environment (atomic units: Bohr, e, Bohr^3)
    mm_coords_bohr = np.array([
        [2.90,  0.00,  0.00],
        [3.48,  0.76,  0.00],
        [3.48, -0.76,  0.00],
    ]) * ANG_TO_BOHR
    emb = Embedding(
        coords=mm_coords_bohr,
        charges=np.array([-0.834, 0.417, 0.417]),
        polarizabilities=np.array([5.7494, 2.7927, 2.7927]),
        thole_a=2.1304,
        mol_ids=np.array([1, 1, 1], dtype=np.int32),   # excludes intramolecular self-polarization
    )
    outer = ImplicitSolvent(method="ddcosmo", solvent="water")

    with NativeRKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", embedding=emb, solvent=outer) as mf:
        mf.kernel()
        g_qm, g_mm = mf.nuc_grad(return_mm=True)       # analytical QM and MM nuclear gradients
        sigma = giao_shielding(mf)
    ```

=== "Mode A: Snapshot NMR pipeline"

    ```python
    from loupdft.qmml import SnapshotNMRConfig, SnapshotNMRPipeline

    # Level "3a": self-consistent MACE-POLAR-1-M + O(N) ddCOSMO outer continuum
    # (Use level="3b" for GPU Thole PE, or spin=1 for open-shell Curie pNMR)
    cfg = SnapshotNMRConfig(
        level="3a",
        xc="pbe0",
        basis="pcSseg-2",
        auxbasis="def2-universal-jkfit",
        grid_level=3,
        r_qm_shell=0.0,              # > 0 promotes 1st-shell solvent molecules into QM core Q
        r_drop=15.0,                 # explicit embedding droplet radius (Angstrom)
        outer_solvent="water",
        outer_method="ddcosmo",
        md_npt_model="off24-medium", # NPT equilibration model (POLAR-1 refuses NPT in LoupMD)
        md_nvt_model="off24-medium", # or "polar1-m" for NVT production
        polar_model="polar1-m",
        use_kabsch_warmstart=True,
    )
    pipe = SnapshotNMRPipeline(cfg)

    # 1. Sample decorrelated snapshots from a periodic ASE box (requires loupmd)
    # snapshots = pipe.generate_snapshots(initial_atoms, npt_equil_ps=20.0, nvt_prod_ps=100.0)

    # 2. Evaluate sharded snapshots and merge across workstations
    # summary = pipe.run_on_frames(
    #     snapshots, mol_ids=mol_ids, qm_mol_ids=(0,),
    #     shard_idx=0, num_shards=4, output_dir="nmr_run",
    # )
    # merged = SnapshotNMRPipeline.merge_shards(["nmr_run/nmr_shard_0_of_4.json", ...])
    ```

=== "Mode B: Coupled QM/MACE NVE / NVT MD"

    ```python
    import numpy as np
    import loupmd as lm
    from loupdft.qmml import CoupledMDConfig, CoupledQMMLMD

    ff = lm.load("polar1-m")

    # Solute water (indices 0..2) + two explicit solvent waters (indices 3..8)
    species = ["O", "H", "H"] * 3
    w0 = np.array([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.0, -0.76, -0.47]])
    positions = np.vstack([w0, w0 + [3.0, 0.2, 0.1], w0 + [-3.0, -0.1, 0.2]])

    cfg = CoupledMDConfig(
        scheme="additive",
        integrator="nve",                # Velocity-Verlet NVE (or "baoab" for Langevin NVT)
        dt_fs=0.5,
        temperature_K=200.0,
        xc="pbe",
        basis="def2-svp",
        polarizer_mode="variational",    # exact MACE-POLAR-1 feature adjoint -> dE/dD = 0
        use_lj=True,
    )
    md = CoupledQMMLMD(species, positions, qm_indices=(0, 1, 2), config=cfg, ff_env=ff)
    try:
        res = md.run(steps=20)
        print(f"Drift: {res.drift_mev_per_atom_per_ps:.4f} meV/atom/ps")
    finally:
        md.close()
    ```

---

## Verified accuracy & test gates

All solvation, embedding, and QM/MACE layers are gated in `tests/test_solvation_ext1e.py` (28 GPU tests), `tests/test_uks_pnmr.py`, `tests/test_qmml_integration.py`, and `tests/test_nmr_kappa_solv.py`:

| Component | Oracle / Gate | Verified Agreement |
| --- | --- | --- |
| `ext1e` $V_\text{ext}$, $\phi$, $\mathbf{E}$, Hessian, $T_\text{sd}$ | PySCF `int1e_rinv` / `int1e_ipiprinv` / central FD | $<10^{-11}$ ($V_\text{ext}$, $T_\text{sd}$), $<10^{-9}$ ($\mathbf{E}$, $g_\text{QM}$), $<10^{-8}$ (Hessian) |
| `ext1e` Pauli wall & Lagrange RI far-field | Closed-form 3-Gaussian / exact 1e / central FD | $<10^{-13}$ (Pauli $V$), $<10^{-11}$ (RI $V$, $\lambda_\text{far}$), $<10^{-7}\ E_h/\text{Bohr}$ (QM/MM grads) |
| SwIG C-PCM / COSMO / IEF-PCM / SS(V)PE / SMD | PySCF `solvent` + central FD | $<10^{-10}\ E_h$ (elec energy & $V$), $<10^{-7}\ E_h/\text{Bohr}$ (total grad), $<10^{-9}\ E_h/\text{Bohr}$ (CDS grad) |
| $O(N)$ ddCOSMO & ddPCM | PySCF ddCOSMO + Born ion limit + central FD | $<10^{-9}\ E_h$ (energy & $V$), $<10^{-7}\ E_h/\text{Bohr}$ (analytic grad) |
| Track 3B Thole PE (isotropic & anisotropic) | Central FD + Newton's 3rd law | $<10^{-7}\ E_h/\text{Bohr}$ (QM & MM grads), $<10^{-8}\ E_h/\text{Bohr}$ ($\sum g_\text{QM} + \sum g_\text{MM}$) |
| GIAO gauge invariance ($+178.6\ \text{Bohr}$ shift) | Closed- & open-shell PCM/SMD/ddCOSMO/ddPCM/Thole PE/RI | $<10^{-6}\text{ ppm}$ (exact FP64); $<5\times 10^{-3}\text{ ppm}$ with live FP32 SIMT `MACE-POLAR-1-M` |
| Correlated `TenXC.v4` solvated/embedded GIAO | Complex finite-field oracle + $+178.6\ \text{Bohr}$ shift | $<10^{-3}\text{ ppm}$ vs FF (C-PCM, IEF-PCM, Thole PE, nonlinear polarizer); $<2\times 10^{-5}\text{ ppm}$ gauge shift |
| Mode A & Mode B QM/MACE integration | Shard merge parity & variational NVE drift | $<10^{-4}\text{ ppm}$ 2-shard merge parity; bounded variational NVE drift (`test_qmml_integration.py`) |

---

## Known limitations

- **Single-GPU host SCF loop:** Attaching `solvent` or `embedding` disables `NativeRKS.resident_scf` (the Python reaction-field callback executes on the host loop) and requires a single GPU.
- **No `TenXC` correlated UKS solvation yet:** Solvated/embedded `TenXC.v4` supports closed-shell correlated GIAO NMR (`giao_shielding(correlated=True)`) and open-shell `TenXC-GKS` GIAO/pNMR (`correlated=False`), while open-shell UKS correlated Z-vector solvation response is not yet wired.
- **`MACE-POLAR-1` LoupMD constraints:** `MACE-POLAR-1-S` ($l_\text{max}=0$) has zero dipole response and is refused by default; `MACE-POLAR-1` models cannot run NPT barostats inside LoupMD (`SnapshotNMRPipeline.generate_snapshots` uses `off24-medium` for NPT equilibration).
- **Non-equilibrium excited-state solvation:** Only equilibrium ground-state solvation and time-reversal-symmetric magnetic response ($\partial_B q_\text{ASC} = 0$) are implemented; TDDFT / fast optical $\varepsilon_\infty$ non-equilibrium solvation is not built.

## Related pages

- [Solvation & QM/MACE Sources](../PAPER_SOURCES_SOLVATION.md) — Complete bibliography and exact working equations.
- [Molecular GTO & DF-RKS / UKS](molecular-gto.md) — Underlying `NativeRKS`, `NativeUKS`, analytic gradients, and `molecular_opt`.
- [NMR Shielding (GIPAW & GIAO)](nmr.md) — Solvated/embedded GIAO NMR, Curie pNMR, and correlated GIAO-TenXC NMR.
- [TenXC API](../reference/api.md#tenxc-functional) — `TenXC.v4` with solvation and embedding support.
- [Python API](../reference/api.md) & [C ABI Headers](../reference/c-api.md) — Full `loupdft.solvation`, `loupdft.qmml`, and `include/loupdft_solv.h` references.
