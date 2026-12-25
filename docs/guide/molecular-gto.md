# Molecular GTO & DF-RKS / UKS

LoupDFT includes a GPU-native Gaussian-Type Orbital (GTO) Kohn-Sham engine (`GtoDf`, `GtoLdf`, `GtoSnK`, `GtoGrid`, `GtoScf`, and `GtoMgpu`) for density-fitted closed-shell (`NativeRKS`) and open-shell (`NativeUKS`) molecular DFT, meta-GGAs (`r2SCAN`, `c-r2SCAN0`, native VV10), [implicit solvation, polarizable embedding & QM/MACE coupling](solvation-and-qmml.md), analytic nuclear gradients, geometry optimization, [molecular GIAO and Curie pNMR shielding](nmr.md), and the [TenXC family](../reference/api.md#tenxc-functional) fifth-rung functional.

## Engine overview

The molecular GTO engine keeps all rate-limiting two-electron, external-potential, real-space quadrature, and device-resident SCF kernels in LoupDFT's own C++20/CUDA/HIP library (`include/loupdft_gto.h` and `include/loupdft_solv.h`, wrapped by `loupdft.gto.DensityFit`, `loupdft.gto_scf.NativeRKS`/`NativeUKS`, and `loupdft.solvation`), while using PySCF on the host as a basis-set, ECP, one-electron integral, and Becke-grid parser:

| Component | Module / Class | Where it runs | Responsibility |
| --- | --- | --- | --- |
| Basis, ECPs, 1e integrals, grids | PySCF (`Mole`, `Grids`) | Host CPU | Shell/ECP parsing (with cached library aux contractions), $S$, $T$, $V_\text{nuc}$, `ECPscalar`, `minao` guess, Becke grid coordinates (GPU Becke partitioning on large grids) |
| Dense Density Fitting | `loupdft.gto.DensityFit` (`GtoDf`) | GPU (CUDA / HIP) | Rys 2c/3c Coulomb integrals ($1/r$, $\mathrm{erf}$, $\mathrm{erfc}$), compact screened packed $B$, device-only lazy metric, DF-$J$, DF-$K$, GIAO $J^{(1)}/K^{(1)}$, RI-JK RKS/UKS gradients, Sylvester RI-dRPA & correlated NMR response |
| Local Density Fitting | `DensityFit(..., fit_method="local")` (`GtoLdf`) | GPU | $O(N^2)$-memory sparse pair-domain fit $C$, direct screened global DF-$J$, sparse local $K$ and GIAO $J^{(1)}/K^{(1)}$ |
| Seminumerical Exchange | `GtoSnK` (`k_method="cosx"`) | GPU | Overlap-fitted Cartesian COSX / sn-$K$ for SCF and CPHF |
| Molecular XC & VV10 Grid | `GtoGrid` | GPU | Spatial chunking, reclaimable AO caches, 12 LDA/GGA/meta-GGA/SR XC kernels (RKS & UKS, dual-spin stacked mGGA GEMMs), native GPU VV10, Dobson current kernels, GIAO $V_\text{xc}^{(1)}$, analytic RKS/UKS XC nuclear gradients |
| Closed- & Open-Shell SCF | `loupdft.gto_scf.NativeRKS`, `NativeUKS` | GPU (`GtoScf`) / Host | Device-resident closed-shell RKS SCF (`mf.resident_scf`), collinear open-shell `NativeUKS` (stacked CDIIS, `spin_square`), coarse-to-fine grids, TF32 coarse predictor + guarded occupied solves, mixed-precision incremental $K$/XC |
| Closed-shell molecular [TenXC v10](../tenxc.md) | `loupdft.tenxc_v7.TenXCV7.v10` | One GPU | All-electron vacuum energies and absolute GIAO shieldings; common RI fit, no gradients |
| Second-Order & Open-Shell `TenXC` | `loupdft.tenxc.TenXC` | GPU + PySCF CIAH | `TenXC.v4` closed-shell/UKS/ROKS, CIAH SOSCF (Newton-SCF), GPU orbital-Hessian stability analysis, diffuse `def2-*d-rifit`, native VV10 |
| Solvation & Embedding | `loupdft.solvation`, `loupdft.qmml` | GPU (`ext1e`, `GtoPcm`, `GtoDdCosmo`, `GtoPe`) | SwIG PCM/SMD, $O(N)$ ddCOSMO/ddPCM, static/RI/Thole PE, bidirectional `MACE-POLAR-1-M/-L` coupling |
| Multi-GPU GTO | `loupdft.gto_mgpu` (`GtoMgpu`) | Single process, $G$ GPUs | Distributed auxiliary-column compact dense DF, distributed XC grid/Becke weights, resident SCF, GPU CPHF, multi-GPU `c-r2scan0` GIAO |
| Gradients & Optimization | `loupdft.gto_grad`, `loupdft.molecular_opt` | GPU + Host 1e | Analytic RKS/UKS RI-JK + XC + solvent/embedding gradients (`return_mm`), ASE `NativeCalculator`, `optimize()`, `optimize_many()`, `optimize_shielding()` |

### Specialized CHNO $\omega\text{B97M-D3BJ/def2-TZVPPD}$ calculators

Alongside the general `DensityFit` / `NativeRKS` / `NativeUKS` engine, LoupDFT retains two specialized ASE calculators for isolated closed-shell CHNO clusters at the $\omega\text{B97M-D3BJ/def2-TZVPPD}$ level:

- **`loupdft.native_molecular.MolecularDFT`**: Calls `ldft_molecular_label` (`include/loupdft_molecular.h`), a self-contained native CUDA Gaussian implementation with **no Python/PySCF runtime dependency** (`charge`, `radial_order=75`). It computes analytic direct 4-center JK gradients plus finite-difference local Lagrangian derivatives for moving-grid and 1e terms, together with D3(BJ) dispersion.
- **`loupdft.molecular.MolecularDFT`**: ASE compatibility wrapper running PySCF or GPU4PySCF (`device="gpu"` or `"cpu"`, `exchange="density_fit"` or `"direct"`, `grid_level=4`) with VV10 disabled (`nlc=0`) and D3(BJ) dispersion from `dftd3`.

Neither specialized calculator supports general basis sets, open shells, solvation, or NMR response; use `NativeRKS`, `NativeUKS`, `molecular_opt`, `molecular_nmr`, and `TenXC` for general molecular work.

---

## Functionals, basis sets, grids, and spin

### Supported functionals

The native GTO engine distinguishes between the SCF drivers (`NativeRKS` / `NativeUKS`), the lower-level GPU grid operator (`GtoGrid` / `DensityFit`), and the [TenXC family](../reference/api.md#tenxc-functional) fifth-rung driver:

| Interface | Supported functionals | Notes |
| --- | --- | --- |
| `NativeRKS` / `NativeUKS` | `hf`, `lda` (`lda,pw_mod`), `pbe` (`pbe,pbe`), `pbe0`, `r2scan`, `c-r2scan`, `r2scan0`, `c-r2scan0`, `r2scan50`, `c-r2scan50` | Exact keys in `FUNCTIONALS`. `r2scan0`/`r2scan50` mix 25%/50% exact exchange with `r2scan` (Furness et al., *J. Phys. Chem. Lett.* **11**, 8208 (2020)). The `"c-"` prefix enables Dobson (1993) / Maximoff–Scuseria (2004) paramagnetic current-density response in [GIAO NMR](nmr.md#meta-gga-and-current-dependent-giao-nmr-r2scan-c-r2scan0). **B3LYP is not implemented.** |
| `DensityFit.vxc` / `vxc_uks` / `vxc_uks_rs` (`GtoGrid`) | `lda`, `pbe`, `r2scan`, `sr_lda`, `sr_pbe`, `sr_pbe_drpa`, `sr_hjs`, `sr_hjs_drpa`, `sr_r2scan`, `sr_r2scan_drpa`, `sr_r2scan_ityh`, `sr_r2scan_ityh_drpa` | 12 native CUDA/HIP kernels covering full-range LDA/GGA/meta-GGA and 9 short-range kernels parameterized by $\omega\ (\text{bohr}^{-1})$ (including exact ITYH sr-r²SCAN exchange) for [TenXC family](../reference/api.md#tenxc-functional). |
| `DensityFit.vv10` (`GtoGrid`) | Native GPU VV10 nonlocal correlation (`b=6.0`, `c=0.0093`) | Vydrov & Van Voorhis (*J. Chem. Phys.* **133**, 244103 (2010)) nonlocal dispersion energy and Fock potential on GPU (`ldft_gto_vv10`), also wired into `TenXC(..., vv10_scale=...)`. |
| `DensityFit(..., omega=...)` | Full-range $1/r$ (`omega=0`), long-range $\mathrm{erf}(\omega r)/r$ (`omega > 0`), short-range $\mathrm{erfc}(\lvert\omega\rvert r)/r$ (`omega < 0`) | Exact Rys quadrature modification (Gill & Adamson 1996; Ahlrichs 2006), $<10^{-11}$ relative vs. PySCF `with_range_coulomb`. Optional spectral auxiliary compression (`compress > 0`, now supported in `giao_jk` and `giao_mo_tensor`). |
| `loupdft.native_molecular` / `loupdft.molecular` | $\omega\text{B97M-D3BJ}$ | Hard-wired to isolated closed-shell CHNO with `def2-TZVPPD`. |

### Basis sets, auxiliary bases, and ECPs

For [TenXC v10](../tenxc.md#choose-an-orbital-basis), supply **all-electron** orbitals. `shielding` accepts uniform or per-atom orbital basis names and keeps the selected auxiliary fit. `TenXCV7.v10(mol)` uses the orbital basis on `mol`; it does not apply the high-level default. `tenxc-v10` is not a `NativeRKS` or `NativeUKS` functional name.

- **Orbital bases:** Any spherical or Cartesian contracted Gaussian basis accepted by PySCF `gto.M` (general contractions are split into one shell per contraction in `shells_from_mol`, preserving PySCF's AO ordering). `loupdft.molecular_opt.build_mol`, `loupdft.molecular_nmr.shielding`, and `loupdft.qmml` resolve basis names from PySCF's built-in library, an NWChem-format file path, or `basis_set_exchange` (needed for Jensen's `pcSseg-2`/`pcSseg-3`). Basis transforms sent to the GPU use compact shared angular blocks (`_angular_blocks`) instead of dense atom-by-atom matrices (`2.8 kB` vs. `47.5 MB` on `Ala4`).
- **Angular-momentum limits:** `GtoDf` supports orbital shells up to $2 l_\text{orb} + 1 \le 12$ ($l_\text{orb} \le 5$, leaving headroom for the raised $l+1$ GIAO basis) and auxiliary shells up to $l_\text{aux} \le 8$. `GtoGrid`, `GtoSnK`, and `ext1e` support orbital shells up to $l_\text{orb} \le 6$ (`28` Cartesian components per shell).
- **Scalar ECPs:** Supported in `NativeRKS`, `NativeUKS`, `TenXC`, `nuc_grad`, and `giao_shielding` via PySCF `ECPscalar` / `ECPscalar_ignuc` (loaded automatically when a basis carries ECPs, e.g., `def2-SVP` past Kr).
- **Auxiliary bases & diffuse `def2-*d-rifit`:**
    - SCF/JK default: `"def2-universal-jkfit"` (or any PySCF auxiliary basis name/dict; packaged PySCF library contractions are cached by `_aux_shells` so repeated geometries skip reparsing). Passing `auxbasis="etb"` constructs PySCF's augmented even-tempered basis `df.aug_etb(mol)`.
    - **Diffuse correlation RI fits (`TenXC.v4`):** `TenXC.v4(..., auxbasis_corr="auto")` automatically resolves both standard and diffuse Ahlrichs correlation fits via `_RIFIT_MAP` (`def2-svp-rifit`, `def2-svpd-rifit`, `def2-tzvp-rifit`, `def2-tzvpd-rifit`, `def2-tzvpp-rifit`, `def2-tzvppd-rifit`, `def2-qzvp-rifit`, `def2-qzvpp-rifit`, and `def2-qzvppd-rifit` for both `def2-qzvpd` and `def2-qzvppd`; Weigend et al. 1998; Hellweg et al. 2007; Rappoport & Furche 2010), avoiding fallback to `def2-universal-jkfit` on diffuse anions and polarizable complexes (`9ec48e5`).
- **Device-only auxiliary metric & lazy `mf.fit.metric` (`62f9109`, `7bf8e20`):** By default (`LOUPDFT_GTO_CHOLESKY_W=1`), `DensityFit` factors $M_{PQ} = (P|Q) = L L^T$ via Cholesky on GPU (for uncompressed $\omega = 0$ dense fits with $N_\text{aux} \ge 512$) and forms lower-triangular $W = L^{-1}$ whenever $\min_i L_{ii}^2 > 10^3 \cdot \text{lindep} \cdot \max(1, \max_i M_{ii})$, falling back to symmetric eigendecomposition $W = M^{-1/2}$ above `lindep` (`1e-9`) when near-singular. For automatic in-core NMR fits with enough unpack scratch to regenerate $M$ on demand, setup integrates only lower shell blocks on GPU and skips downloading the full metric to host (`30.2`/`114.0 MiB` dropped to zero on `Ala4`/`Ala8`). Reading `mf.fit.metric` still returns the exact full matrix, computing and caching it lazily on first access.
- **Spectral auxiliary compression (`compress > 0`):** For smooth long-range kernels ($\mathrm{erf}(\omega r)/r$), `DensityFit(..., omega=0.42, compress=1e-6)` retains eigenmodes of $M$ above $\max(\text{compress}, \text{lindep})$ into $W_r \in \mathbb{R}^{N_\text{aux}^\text{eff} \times N_\text{aux}}$, cutting $N_\text{aux}^\text{lr}$ by 40–42% with $<5\times 10^{-6}\ E_h$ impact on `lr-dRPA`. Supported in `get_j`, `get_k*`, `ri_drpa*`, `giao_jk`, and `giao_mo_tensor`; not supported for `grad_jk`, `fit_method="local"`, `direct`, or multi-GPU fits.

### Quadrature grids

- **XC grids:** Built on the host with PySCF's Becke grids (`grid_level=3` default, levels 0–9). On multi-GPU and large ($N_\text{ao} \ge 200$) solves, Becke weights are partitioned directly on GPU using grouped point-lane normalization (`a53664d`, cutting RTX 4000 Ada fine-grid partitioning from `152 -> 79 ms` on `Ala4` and `845 -> 583 ms` on `Ala8`). On upload to `GtoGrid`, points are sorted by recursive bisection into spatial chunks (default `4096` points; override with `LOUPDFT_GTO_BLOCK`).
- **Two-stage grids:** Setting `coarse_grid_level` (e.g., `0`) runs early SCF cycles on the coarse grid until $\max|FDS - SDF| < \text{coarse\_switch}$, then switches to `grid_level` (reusing the FP64 Coulomb matrix $J$ at the switch density in resident SCF) and restarts DIIS.

### Open-shell UKS and ROKS

- **`NativeUKS` (`loupdft.gto_scf.NativeUKS`):** Full collinear spin-unrestricted SCF supporting arbitrary `mol.spin >= 0` (including 1-electron radicals with $n_\beta = 0$) across all `FUNCTIONALS` (`hf`, `lda`, `pbe`, `pbe0`, `r2scan`, `c-r2scan`, `r2scan0`, `c-r2scan0`, `r2scan50`, `c-r2scan50`), plus implicit `solvent` and `embedding` hooks:
    - Uses stacked $(\mathbf{F}_\alpha, \mathbf{F}_\beta)$ CDIIS, accepts warm-start spin densities `dm0=(dm_a0, dm_b0)`, exposes `make_rdm1() -> (2, nao, nao)` and `spin_square() -> (<S^2>, 2S+1)`, and stores `mo_coeff (2, nao, nao)`, `mo_energy (2, nao)`, and `mo_occ (2, nao)`.
    - Convergence checks both the entrywise residual $\max(|\mathbf{r}_\alpha|_\infty, |\mathbf{r}_\beta|_\infty) < \text{conv\_tol\_grad}$ and the joint two-spin Frobenius norm $\sqrt{\|\mathbf{r}_\alpha\|_F^2 + \|\mathbf{r}_\beta\|_F^2} < \text{conv\_tol\_grad}$ (`293f48f`) so spin densities are tightly converged for hyperfine couplings and nuclear gradients.
    - Verified against PySCF DF-UKS to $\le 10^{-8}\ E_h$ on energies and $\le 10^{-7}$ on $\langle S^2 \rangle$ (`tests/test_uks_pnmr.py`).
- **Dual-spin stacked mGGA XC GEMMs & incremental UKS XC/K (`837fbbe`, `b989cc2`):**
    - `GtoGrid::vxc_uks` stacks both spin channels ($n_a \times 2n_a$) and all three gradient axes ($3n$) for meta-GGAs, reducing Ozaki-I A-slicing from 8 to 2 calls per chunk (`uks_f64`: `567.8 -> 401.6 ms`, `1.41×`, `0.00e+00 Ha` diff on RTX 4000 Ada `murphy`).
    - Supports FP32 early/mid UKS XC, exact FP64 signed `tau_product`, and lazy mode `1`/`2`/`3` incremental FP32 UKS XC updates (`uks_m3`: `78.7 ms`, $\max|\Delta V| \le 1.6\times 10^{-10}\ E_h$). Combined with incremental UKS exchange in `TenXC`, this accelerated `cucl4_d2d` SCF from `6.99 -> 5.30 s` (`1.32×`) and `fe_h2o6_hs` SCF from `23.57 -> 19.11 s` (`1.23×`) with $\Delta E_\text{SCF} \le 5\times 10^{-12}\ E_h$.
- **ROKS & ROKS$\to$UKS warm-start (`TenXC`):** Restricted open-shell Kohn–Sham is implemented in [`TenXC`](../reference/api.md#tenxc-functional) (`restricted_open=True`, using semicanonical orbitals for post-SCF correlation). On d/f-block transition-metal complexes, `TenXC.v4(..., warm_start="auto")` automatically runs a Fermi-smeared semilocal warm-start and variational ROKS$\to$UKS guarding.

### CIAH SOSCF (Newton-SCF) & GPU orbital-Hessian stability analysis

For difficult small-gap or multireference molecules (especially 3d transition-metal complexes such as $\text{Fe(CO)}_5$ or $\text{Mn(CO)}_5$), [`TenXC`](../reference/api.md#tenxc-functional) wires PySCF's second-order Co-Iterative Augmented Hessian (CIAH) Newton-SCF solver and internal orbital-Hessian stability analysis directly onto LoupDFT's GPU GTO operators (`loupdft/tenxc.py`, commits `3396332`, `a5f5814`, `1948a2f`, `b989cc2`, `9ec48e5`):

- **Second-order CIAH Newton-SCF (`scf_solver="newton"` or automatic DIIS$\to$Newton escalation under `scf_solver="auto"`):** Evaluates Fock matrices via GPU `_veff_closed` / `_veff_uks`, reuses attached rank-$n_\text{occ}$ orbital factors to avoid `eigh` rank bloat, caps chunked $K$ scratch at `128 MiB`, avoids bump-arena-leaking grid toggles inside the Newton micro-iteration response closure (`9ec48e5`), and applies TenXC's combined $L_\infty$/$L_2$ convergence contract.
- **GPU orbital-Hessian stability analysis (`tx.check_stability(internal=True, follow=True, max_follow=5)`):** Detects internal RKS/UKS/ROKS instabilities (Seeger & Pople 1977; Bauernschmitt & Ahlrichs 1996) using exact occupied-virtual tangent factorization ($d_1 = u c^T + c u^T$) with coarse-grid + FP32 linear exchange inside Davidson response (`6×` faster stability checks; exact FP64 preserved for CIAH Newton descent along negative curvature modes). Enabled automatically on d/f-block transition metals when `stability_check="auto"` at zero overhead on main-group CHNO molecules.

---

## Electron repulsion, exchange, and device-resident SCF

LoupDFT provides three two-electron / exchange formulations in the native GTO engine—**dense DF**, **local DF (LDF)**, and **seminumerical exchange (COSX / sn-K)**—together with a device-resident SCF engine and precision schedules.

### 1. Standard Density Fitting (`GtoDf`, `fit_method="dense"`)

In dense density fitting (Weigend et al. 1998; Weigend 2002), the three-center tensor is transformed once into

$$
B_{P,\mu\nu} = \sum_Q W_{PQ} (Q|\mu\nu), \qquad W^T W = M^{-1},
$$

and stored packed over the lower triangle $\mu \ge \nu$ (`npair = nao * (nao + 1) // 2`), unpacking in auxiliary blocks sized by `LOUPDFT_GTO_UNPACK_MB` (default `1024` MiB).

Key numerical and systems optimizations in `GtoDf`:

- **Compact screened DF rows (`714e2b1`, `8ed9776`):** Both single-GPU (when unsplit $B$ fits on device) and multi-GPU dense fits omit orbital shell pairs eliminated by the existing primitive screen ($0.5\times 10^{-15}$) throughout fitting, $J$, $K$, magnetic integrals, and CPHF via an inverse pair map—with **zero new cutoff** and exact numerical parity. On A100, stored $B$ + map dropped from `8.40 -> 4.82 GiB` (`Ala4/pcSseg-2`) and `11.86 -> 5.36 GiB` (`Ala8/pcSseg-1`) on one GPU, and from `2.102 -> 1.208 GiB` and `2.967 -> 1.341 GiB` per shard on four GPUs.
- **Host Rys reuse & slow-FP64 compact 3c kernels (`195d39e`, `9c62ab6`, `4db8b4e`):** `rys_table()` (`src/numerics/gto_rys.cpp`) builds degree-18 Chebyshev tables once per process ($n = 1 \dots 12$, accurate to $10^{-13}$). Shell pairs are grouped before screening. On GPUs with `fp64_ratio() >= 16` (e.g., RTX 4000 Ada), compact 3c kernels cover 224 Cartesian products per warp (fitting `d-p-f` and `d-d-d` in one pass) and share orbital primitive product tables across auxiliary shells (capped at 64 MiB and 1/8 of remaining scratch), cutting Ada ordinary 3c integral time from `1147 -> 851 ms` on `Ala4/pcSseg-2` and `1317 -> 1041 ms` on `Ala8/pcSseg-1` (`PLAN.md` §§15.36–15.39). Fast-FP64 GPUs retain the 4-slot on-demand kernel.
- **Reclaimable FP32 exchange and grid orbital workspace (`6765b1b`, `a27127e`, `07aba37`, `e7069dc`):** Rather than making separate device allocations for the unpacked FP32 exchange cache (`LOUPDFT_GTO_B32CACHE=0` disables) and grid orbital caches (`LOUPDFT_GTO_AOCACHE=0` disables; `LOUPDFT_GTO_AOCACHE_GIB` caps), `GtoDf` and `GtoGrid` borrow spare workspace from the high end of each rank's existing arena (predicting pending unpack and right-factor headroom across grid switches). Ordinary scratch allocations can reclaim that space at any time without altering precision. Across four A100-80GB GPUs, this avoided `9.08 GiB` (`Ala4/pcSseg-2`) and `12.76 GiB` (`Ala8/pcSseg-1`) of separate allocations (`README.md`, `PLAN.md` §§15.28–15.30).
- **Memory placement tiers (single GPU):** When packed $B$ or cubic intermediates exceed device memory, `DensityFit` steps cleanly through exact placement tiers without changing the energy model (first reclaiming uncollected Python handles and pooled device arenas once before spilling):
    1. **All-device compact stored $B$** (fastest; enables `resident_scf` and GPU CPHF).
    2. **Pinned-host work arrays** (`LOUPDFT_GTO_HOST_WORK=1|auto`): streams `BY` / `BC'` over PCIe.
    3. **Split device/pinned-host $B$** (`LOUPDFT_GTO_HOST_B=auto|1`, `LOUPDFT_GTO_B_DEVICE_GIB`): keeps as many unpack blocks of $B$ on device as fit and double-buffers the remainder (`LOUPDFT_GTO_STAGE=0` disables staging), piggybacking $J$ onto $K$'s host pass via `defer_j`/`take_j`.
    4. **Direct recomputation** (`LOUPDFT_GTO_DIRECT=1|auto`): stores no $B$, recomputing 3-center integrals on the fly in occupied chunks (`LOUPDFT_GTO_OCHUNK`), preserving exact dense DF energies and shieldings ($\le 3\times 10^{-4}$ ppm on `ala4`).
- **Incremental mixed-precision SCF (`single_switch`) & strict large-basis energy gate (`66be54f`):** When `single_switch` is set (e.g., `1e-4`), early SCF cycles evaluate $K$ and XC products in FP32. Once $\max|FDS - SDF| < \text{single\_switch}$ on the target grid, one FP64 reference evaluation stores $K_\text{ref} = K(C_r)$, $V_\text{xc,ref}$, and the reference grid density; subsequent cycles polar-align occupied orbitals to $C_r$ and evaluate only the small update in FP32.
    - **Strict large-basis energy gate:** On large bases such as `Ala4/pcSseg-3` (2238 AOs), incremental SCF at `single_switch=1e-4` (or `1e-5`) met `<0.001 ppm` shielding parity across 1–4 GPUs but showed `2.05e-10 Ha` (`3.26e-10 Ha` at `1e-5`) cross-rank energy spread against a `1e-10 Ha` gate (`PLAN.md` §15.45). When strict sub-`1e-10 Ha` cross-rank energy agreement is required on large bases, set `single_switch=None` (or `scf_options={"single_switch": None}` in `shielding()`), which dropped the 1/2/4-GPU energy spread on `Ala4/pcSseg-3` to `1.19e-11 Ha`.
- **Opt-in localized occupied-orbital exchange (`k_local` / `LOUPDFT_GTO_LOCAL_K`):** `DensityFit.get_k_local` uses Cholesky-localized occupied orbitals (`localize_occ`, Aquilante et al. 2006) with AO completeness `1 - thr`. Strictly opt-in (single-GPU all-device dense $B$ only, disables `resident_scf`).

### 2. Device-resident SCF, TF32 coarse predictor & guarded occupied solves (`GtoScf`)

By default (`LOUPDFT_GTO_RESIDENT_SCF=1`), plain closed-shell `NativeRKS` calculations with a stored dense fit (and `LOUPDFT_GTO_GPU_EIGH != 0`, no `k_local`, `neural_xc_hook`, `solvent`, or `embedding`) use **`GtoScf`** (`src/operators/gto_scf.cu`). On one GPU this includes host-backed integrals or work arrays when the separate SCF workspace fits. Multiple GPUs require an in-core fit.

With `lagged_hooks=True`, solvent and embedding calculations can also use this loop. Each refresh transfers the occupied orbitals and updated core. `mf.hook_updates` counts resident hook evaluations for the current solve, including the guess and final checks. `hook_tol` (default `1e-5` Ha) limits the maximum change in potential; it does not replace `conv_tol_grad`. Convergence requires a tight refresh and a check of the returned canonical density with the full Fock matrix.

- **Device-resident iterations (`mf.resident_scf`):** Uploads $H$, $S$, and the initial guess once; keeps density, Fock matrix, Pulay DIIS history, Cholesky orthogonalizer $X = U^{-1}$, and orbital solves on the primary GPU, returning only 4 convergence scalars per cycle until final canonical orbitals are downloaded. Multi-GPU ranks share $J$, $K$, and grid XC. Set `LOUPDFT_GTO_RESIDENT_SCF=0` to force the host SCF loop.
- **Shared overlap & $J$ reuse (`a0eb252`, `faca54a`):** Reuses the preflight or host overlap matrix $S$ within one solve without re-integrating, and retains the FP64 Coulomb matrix $J$ across grid or precision switches (since the occupied density does not change at a switch, saving two full $J$ builds per solve).
- **Coarse hybrid TF32 predictor (`LOUPDFT_GTO_SCF_TF32`, `59fb6ef`):** On fast-FP64 NVIDIA GPUs (`fp64_ratio() <= 4`, $N_\text{ao} \ge 512$), coarse-grid hybrid single-precision cycles (`coarse_switch >= 1e-2`, `single_switch <= 1e-4`, `!cosx`) use a capped TF32 exchange predictor (up to 9 steps). Disable with `LOUPDFT_GTO_SCF_TF32=0`; convergence criteria and fine-grid/final FP64 evaluations are unchanged.
- **Guarded occupied solves & damped startup (`LOUPDFT_GTO_RECYCLE`, `1faa35e`, `f129d90`, `faca54a`):** On fast-FP64 GPUs with $N_\text{ao} \ge 256$ and $5 n_\text{occ} \le N_\text{ao}$ (`LOUPDFT_GTO_RECYCLE=0` forces full `sygvd` every cycle; `=1` also tries on slow-FP64 GPUs; `=2` prints decisions), `GtoScf` replaces full $N_\text{ao} \times N_\text{ao}$ diagonalization with certified occupied-space updates that contract the orbital graph through its virtual rows (skipping identity blocks). When combined with the coarse TF32 predictor, a large first coarse step is damped by $0.125$ toward the guess Fock before DIIS has a second sample (reducing `Ala4`/`Ala8` SCF counts `18 -> 16` and `18 -> 17`), and a second large step uses a Rayleigh–Ritz preconditioner on the lowest $\min(4 n_\text{occ}, \lfloor N_\text{ao}/2 \rfloor)$ columns. Every occupied update checks gap, orthogonality, and residual certificates and falls back to full FP64 diagonalization on failure; the final canonical solve is always full FP64.

### 3. Local Density Fitting (`GtoLdf`, `fit_method="local"`)

For large molecules where the $O(N^3)$ dense $B$ tensor overflows GPU and host memory, `fit_method="local"` (`LOUPDFT_GTO_FIT=local`) switches to sparse pair-domain local density fitting (Merlot et al. 2013; Manzer et al. 2015; Wirz, Reine & Pedersen 2017):

$$
C_{P,\mu\nu} = \sum_{Q \in D_{AB}} \bigl(M_{D_{AB}}^{-1}\bigr)_{PQ} (Q|\mu\nu), \qquad P \in D_{AB},
$$

where the local auxiliary domain $D_{AB}$ includes atoms $A$, $B$, and neighbors within `ldf_rdom` (default $1.8\ \text{Å}$, `LOUPDFT_GTO_LDF_RDOM`), screened by `ldf_pcut` (default $10^{-10}$, `LOUPDFT_GTO_LDF_PCUT`).

- **$O(N^2)$ memory scaling** (PBE0/`pcSseg-2`/`def2-universal-jkfit`): cuts stored fit bytes `2064 -> 715 MB` on caffeine ($2.89\times$), `9015 -> 1482 MB` on `Ala4` ($6.08\times$), and `65893 -> 4562 MB` on `Ala8` ($14.44\times$, fit build `13.41 s` vs `76.86 s` dense).
- **Exact direct global DF-$J$** (`set_j_mode`: `0` pure FP64, `3` early mixed, `1` FP64 reference, `2` post-switch incremental $\Delta J$ against fixed reference): agrees with FP64 on `Ala4` to $1.26\times 10^{-10}\ E_h$.
- **Accuracy vs. dense DF** (PBE0/`pcSseg-2`): `+5.9e-7 Eh/atom` and $\le 0.031$ ppm on caffeine; `+1.5e-6 Eh/atom` and $\le 0.042$ ppm on `Ala4`. Composes directly with `k_method="cosx"`.

### 4. GPU Seminumerical Exchange (`GtoSnK`, `k_method="cosx"`)

Chain-of-spheres exchange (Neese et al. 2009; overlap-fitted $Q = S S_\text{num}^{-1}$, Izsák & Neese 2011; Helmich-Paris et al. 2021; Laqua et al. 2020) evaluates exact exchange on GPU (`src/operators/gto_snk.cu`) via 10 specialized Cartesian register kernels ($l_a, l_b \le 3$, general fallback to $l \le 6$), L1-resident Chebyshev Rys tables, a hybrid FP64/FP32 pair split (`LOUPDFT_COSX_HYBRID_THR=1e-4`, base `LOUPDFT_COSX_THR=1e-11`), opportunistic FP64/FP32 value-only AO caches (`LOUPDFT_COSX_AOCACHE=0` disables), and two-sided density construction before quadrature so incremental SCF (`get_k_snk_factors(d, mid, update=True)`) and antisymmetric CPHF (`get_k_snk_right(xs, anti=True)`) preserve exact symmetry. Explicit `k_method="cosx"` defaults to grid level `1`; `cosx_grid_level="tuned"` selects `(20, 50)` for H/He and `(25, 194)` for heavy atoms (`0.0076 ppm` vs. dense DF on alanine).

### 5. Memory-aware automatic DF / COSX selection

By default, `NativeRKS` and `shielding(..., device="native")` use `fit_method="auto"` and `k_method="auto"`:

!!! info "Memory policy, not a speed heuristic"
    Automatic selection has **no speed threshold**. It always prefers exact dense DF (all-device $B$, then split host/device $B$, then exact direct recomputation). It falls back to **`local` DF + `"tuned"` COSX** **only** when both stored dense DF and exact direct recomputation exceed the measured GPU + host memory budget (`_dense_plan` and `_rescue_plan` in `loupdft/gto.py`), emitting a `UserWarning` and recording `mf.fit.auto_reason`.

Eligibility is strictly limited to neutral, closed-shell H/C/N/O molecules with spherical `pcSseg-2` (`314 <= nao <= 2064`), `auxbasis="def2-universal-jkfit"`, `xc="pbe0"`, no ECPs, single GPU, no `k_local`/`neural_xc_hook`/`solvent`/`embedding`, exact default NMR SCF switches (`grid_level=3, coarse_grid_level=0, coarse_switch=1e-2, single_switch=1e-4, cosx_grid_level="tuned"`), and no manual placement/screening env overrides. Use `shielding(..., device="native")` so the rescue planner budgets the GIAO `BC'` host peak upfront. Stand-alone `DensityFit` defaults to `"dense"`, and `NativeCalculator` always pins `fit_method="dense", k_method="df"`.

### 6. Signed $\tau$ projection & Ozaki INT8 / precision policies

- **Deterministic signed $\tau$ projection (`tau_product`):** For meta-GGAs (`r2scan`, `sr_r2scan*`) where $w_g v_{\tau,g}$ changes sign, full FP64 evaluation on slow-FP64 GPUs (`fp64_ratio() >= 16`, Ozaki/emulation off) dispatches the lower-triangle split-$3n$ `tau_product` kernel (`src/operators/gto_grid.cu`, for both RKS and UKS), halving FP64 arithmetic with deterministic split reduction and zero extra peak VRAM.
- **Custom Ozaki-I INT8 DGEMM (`src/numerics/ozaki.cu`, `gemm_f64`):** Automatically active on CUDA GPUs with `fp64_ratio() >= 16` for GEMMs with $m n k \ge 2^{24}$ and $m, n, k \ge 16$ (`LOUPDFT_OZAKI_SLICES=8`, range `2..9`; `LOUPDFT_OZAKI=0|1` overrides; disabled on ROCm/HIP). Cuts caffeine `vxc_giao` on RTX 4000 Ada from `1.29 -> 0.56 s` and GIAO $K^{(1)}$ contraction from `0.49 -> 0.17 s`.
- **Optional cuBLAS FP64 fixed-point emulation (`LOUPDFT_GTO_GEMM_EMU=mode,bits`):** Available on `ldft_gto` devices; correlated NMR kernels (`gto_rpa_nmr.cu`) also support `LOUPDFT_NMR_EMU` on CUDA 13+ weak-FP64 GPUs.

See [Environment Variables](../reference/environment.md) for the complete `LOUPDFT_GTO_*`, `LOUPDFT_COSX_*`, and `LOUPDFT_OZAKI*` reference.

---

## Solvated and embedded SCF & gradients

Both `NativeRKS` and `NativeUKS` (as well as `TenXC`, `NativeCalculator`, `optimize`, and `optimize_shielding`) accept optional `solvent=` (`ImplicitSolvent`) and `embedding=` (`Embedding`) objects—independently or simultaneously for 3-layer semi-explicit solvation:

- **Implicit continuum:** SwIG C-PCM, COSMO, IEF-PCM, SS(V)PE, SMD (with smooth analytical CDS SASA energy and gradient), and $O(N)$ ddCOSMO / ddPCM.
- **Explicit & polarizable embedding:** Static bare or Gaussian-smeared charges/dipoles, local Gaussian Pauli walls, $O(N_\text{aux} N_\text{MM})$ Lagrange RI far-field splitting, GPU variational Thole-damped PE (`mol_ids`), and bidirectional `MACE-POLAR-1-M/-L` (`PolarMacePolarizer`, automatically honoring `recommended_conv_tol_ha` in `NativeRKS.kernel` / `NativeUKS.kernel`).
- **In-place environment updates:** Call `mf.update_solvent(new_solv)` or `mf.update_embedding(new_emb)` to swap the environment without rebuilding DF tensors or XC grids.
- **QM and MM gradients:** Call `g_qm, g_mm = mf.nuc_grad(return_mm=True)` to retrieve both the QM nuclear gradient and the embedding MM-site gradient (also cached on `mf.grad_mm`).

See [Solvation, Embedding & QM/MACE Coupling](solvation-and-qmml.md) for the complete guide, equations, and runnable examples.

---

## Analytic nuclear gradients and geometry optimization

### Analytic DF-RKS & DF-UKS nuclear gradients (`loupdft.gto_grad`)

`mf.nuc_grad(return_mm=False)` (wrapping `loupdft.gto_grad.nuc_grad(mf, timings=None, return_mm=False)`) computes the exact analytic nuclear gradient $\partial E / \partial \mathbf{R} \in \mathbb{R}^{N_\text{atom} \times 3}$ (Hartree/Bohr) of both closed-shell **`NativeRKS`** and open-shell **`NativeUKS`** (including 1-electron $n_\beta = 0$ radicals and optional `solvent` / `embedding`):

1. **One-electron and nuclear-repulsion terms (Host, PySCF/libcint):** Kinetic, nuclear-attraction, scalar-ECP, energy-weighted overlap derivative $-2\operatorname{Tr}[S^{(1)} D_e]$ (summed over $\alpha$ and $\beta$ in UKS), and nuclear-repulsion gradient.
2. **Density-fitted Coulomb and exchange gradient (`GtoDf::grad_jk` / `grad_jk_uks`, GPU):** Differentiates the robust RI-JK energy (Weigend et al. 1998; Weigend 2002) using the exact same metric pseudo-inverse $W$ and pair screening as the SCF, accelerated by `coulomb_3c_ip_small_kernel` (`kSmallLIp = 4`, $1.59\times$–$1.68\times$ faster `int3c_ip` on RTX A4000 `coraline`, parity $\le 9.7\times 10^{-13}\ E_h/\text{Bohr}$).
3. **Grid XC nuclear gradient (`GtoGrid::xc_grad` / `xc_grad_uks`, GPU):** Evaluates AO values, gradients, and Hessians (`eval_ao2`), assembling orbital-center, moving-grid-point, and Becke weight response terms (Johnson, Gill & Pople 1993) for LDA and PBE.
4. **Solvation & embedding nuclear gradients (GPU):** Adds `mf.solvent.grad(mf)` (`timings["grad_solvent"]`) and `mf.embedding.grad(mf)` (`timings["grad_embedding"]`, storing `g_mm` in `mf.grad_mm` and returning `(de, g_mm)` when `return_mm=True`).

**Verified accuracy (`PLAN.md` §16, `tests/test_gto_grad.py`, `tests/test_uks_pnmr.py`):**

| System & level | Max $\lvert\mathbf{g} - \mathbf{g}_\text{PySCF DF}\rvert$ ($E_h$/Bohr) | Central FD ($h=10^{-3}$ Bohr) |
| --- | --- | --- |
| $\text{H}_2\text{O}$ (RKS), cc-pVDZ (HF, LDA, PBE, PBE0) | $\le 1.2\times 10^{-8}$ | $\le 1.5\times 10^{-7}$ |
| $\text{H}_2\text{O}$ (RKS), PBE0 / `pcSseg-2` | $5.2\times 10^{-9}$ | $1.5\times 10^{-7}$ |
| Alanine (13 atoms, RKS), `pcSseg-2` (PBE0 / HF / PBE) | $3.9\times 10^{-8}$ / $4.3\times 10^{-8}$ / $1.2\times 10^{-7}$ | $\le 5.8\times 10^{-7}$ |
| Caffeine (24 atoms, RKS), PBE0 / `pcSseg-2` | $1.1\times 10^{-8}$ | $5.7\times 10^{-7}$ ($h=2\times 10^{-3}$) |
| Open-shell radicals (UKS: $\text{OH}^\bullet$, $\text{NO}_2^\bullet$, $\text{O}_2$, $\text{H}^\bullet$; HF/LDA/PBE/PBE0) | Matches PySCF DF-UKS (`tests/test_uks_pnmr.py`) | $<10^{-6}$ (and $<10^{-7}$ with solvation/PE) |

**Measured single-step RKS gradient timings** (PBE0/`pcSseg-2`/`def2-universal-jkfit`, grid 3, `coraline` RTX A4000 `sm_86`):

- **Caffeine** (24 atoms, 644 AOs): gradient `5.37–5.41 s` (`grad_jk` `3.52–3.54 s`, `int3c_ip` `2.18–2.19 s`).
- **Ala$_4$** (43 atoms, 1064 AOs): gradient `18.23–18.24 s` (`grad_jk` `13.15–13.18 s`, `int3c_ip` `6.68–6.70 s`).

### Geometry optimization (`loupdft.molecular_opt`)

`loupdft.molecular_opt` provides four high-level interfaces supporting closed-shell (`spin=0`), open-shell (`spin > 0` via `NativeUKS`), and solvated/embedded (`solvent=`, `embedding=`) molecules:

- **`NativeCalculator`**: ASE `Calculator` returning energy (eV) and forces (eV/$\text{Å}$). Warm-starts each step from the previous step's re-orthonormalized occupied orbitals (both RKS and spin-polarized UKS), defaults to `coarse_grid_level=max(grid_level-3, 0)`, `coarse_switch=1e-3`, `single_switch=1e-5`, `conv_tol=1e-10`, `conv_tol_grad=1e-6`, and pins single-GPU dense DF (`fit_method="dense", k_method="df"`).
- **`optimize(symbols, positions, ..., spin=0, solvent=None, embedding=None, **scf)`**: Relaxes with ASE `"bfgs"` (default), `"lbfgs"`, or `"fire"` to `fmax` (eV/$\text{Å}$, default `0.01`), returning `OptResult(symbols, positions, energy, converged, steps, forces)`.
- **`optimize_many(molecules, **kwargs)`**: Sequential GPU batch optimization capturing per-molecule exceptions inline.
- **`optimize_shielding(..., spin=0, solvent=None, embedding=None, opt_kwargs=None, nmr_kwargs=None)`**: Runs `optimize()` followed by `loupdft.molecular_nmr.shielding(..., device="native")` at the relaxed geometry (ORCA `! PBE0 pcSseg-2 Opt NMR` equivalent).

On MMFF alanine at PBE0/`pcSseg-2` (`fmax=0.001 eV/A`, BFGS, `leeloo` shared RTX 4000 Ada), `optimize()` converged in 78 steps (`412 s`, mean SCF `3.05 s`, mean gradient `2.15 s`, $E = -323.5208984936\ E_h$) compared to PySCF CPU in 77 steps (`800 s`, $E = -323.5208984907\ E_h$, aligned heavy+H RMSD `1.7e-4 A`, max `3.3e-4 A`).

---

## Python usage examples

=== "Resident DF-RKS SCF"

    ```python
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS

    mol = gto.M(
        atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47",
        basis="cc-pvtz",
        unit="Angstrom",
        verbose=0,
    )

    with NativeRKS(
        mol,
        xc="pbe0",
        auxbasis="def2-universal-jkfit",
        grid_level=3,
        coarse_grid_level=0,
        coarse_switch=1e-2,
        single_switch=1e-4,
        conv_tol=1e-10,
        conv_tol_grad=1e-7,
    ) as mf:
        e_tot = mf.kernel()
        assert mf.converged
        print(f"E_tot = {e_tot:.10f} Eh in {mf.cycles} cycles "
              f"(resident_scf={mf.resident_scf}, {mf.timings['scf']:.2f} s)")
    ```

=== "Open-shell NativeUKS & gradients"

    ```python
    from pyscf import gto
    from loupdft.gto_scf import NativeUKS
    from loupdft.molecular_opt import optimize

    # Doublet NO2 radical (spin = 2S = 1)
    mol = gto.M(
        atom="N 0 0 0.32; O 0 1.09 -0.14; O 0 -1.09 -0.14",
        basis="def2-tzvp",
        spin=1,
        unit="Angstrom",
        verbose=0,
    )
    with NativeUKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3) as mf:
        e_tot = mf.kernel()
        s2, mult = mf.spin_square()
        grad = mf.nuc_grad()  # (natm, 3) Ha/Bohr
        print(f"E = {e_tot:.8f} Eh, <S^2> = {s2:.4f} (2S+1 = {mult:.4f})")

    # Open-shell ASE geometry optimization
    res = optimize(
        ["N", "O", "O"],
        [[0.0, 0.0, 0.32], [0.0, 1.09, -0.14], [0.0, -1.09, -0.14]],
        xc="pbe0", basis="def2-svp", spin=1, fmax=0.01,
    )
    ```

=== "Meta-GGA (c-r2SCAN0) & GPU VV10"

    ```python
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS
    from loupdft.molecular_nmr import giao_shielding

    mol = gto.M(
        atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47",
        basis="pcSseg-2",
        unit="Angstrom",
        verbose=0,
    )
    # Hybrid meta-GGA with Dobson current-density response enabled for GIAO NMR
    with NativeRKS(mol, xc="c-r2scan0", auxbasis="def2-universal-jkfit", grid_level=3) as mf:
        e_tot = mf.kernel()
        sigma = giao_shielding(mf, tol=1e-8)
        # Optional post-SCF native GPU VV10 nonlocal dispersion energy on the current grid
        e_vv10, _, _ = mf.fit.vv10(mf.make_rdm1(), b=6.0, c=0.0093)
        print(f"E(c-r2SCAN0) = {e_tot:.8f} Eh, E_VV10 = {e_vv10:.6f} Eh")
    ```

=== "COSX & Local DF options"

    ```python
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS

    mol = gto.M(
        atom="C -0.422 -0.197 0; C 1.084 -0.025 0; O -0.988 1.106 0; "
             "H -0.752 -0.753 0.885; H -0.752 -0.753 -0.885; "
             "H 1.425 0.525 -0.885; H 1.425 0.525 0.885; "
             "H 1.556 -1.012 0; H -1.946 0.996 0",
        basis="cc-pvtz",
        unit="Angstrom",
        verbose=0,
    )

    # Sparse O(N^2) local density fitting + tuned seminumerical exchange
    with NativeRKS(
        mol,
        xc="pbe0",
        auxbasis="def2-universal-jkfit",
        grid_level=3,
        coarse_grid_level=0,
        coarse_switch=1e-2,
        single_switch=1e-4,
        fit_method="local",
        ldf_rdom=1.8,          # Angstrom (default)
        ldf_pcut=1e-10,        # pair screening (default)
        k_method="cosx",
        cosx_grid_level="tuned",
    ) as mf:
        e_tot = mf.kernel()
        print(f"Fit bytes: {mf.fit.sparse_bytes / 1e6:.1f} MB vs dense {mf.fit.dense_bytes / 1e6:.1f} MB")
    ```

=== "Multi-GPU DF-RKS"

    ```python
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS

    mol = gto.M(
        atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47",
        basis="def2-tzvp",
        unit="Angstrom",
        verbose=0,
    )

    # Single-process multi-GPU compact dense DF + device-resident SCF
    with NativeRKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", gpus="0,1") as mf:
        e_tot = mf.kernel()
        print(mf.resident_scf, mf.fit.gpu_layout)
    ```

### `NativeRKS` / `NativeUKS` parameter reference

| Parameter | Default | Description |
| --- | --- | --- |
| `xc` | `"pbe0"` | `"hf"`, `"lda"` / `"lda,pw_mod"`, `"pbe"` / `"pbe,pbe"`, `"pbe0"`, `"r2scan"`, `"c-r2scan"`, `"r2scan0"`, `"c-r2scan0"`, `"r2scan50"`, `"c-r2scan50"` |
| `auxbasis` | `"def2-universal-jkfit"` | PySCF auxiliary basis name/dict, or `"etb"` (`df.aug_etb`) |
| `grid_level` | `3` | PySCF Becke grid level (0–9) |
| `conv_tol`, `conv_tol_grad` | `1e-10`, $\sqrt{\text{conv\_tol}}$ | Energy change ($E_h$, automatically floored by `PolarMacePolarizer.recommended_conv_tol_ha` when coupled to FP32 `MACE-POLAR-1`) and residual thresholds. `NativeRKS` checks max $\lvert FDS - SDF \rvert$; `NativeUKS` also requires the joint two-spin Frobenius norm to pass. |
| `max_cycle` | `100` | Maximum SCF iterations |
| `coarse_grid_level`, `coarse_switch` | `None`, `1e-4` | Coarse early-cycle grid level and commutator threshold to switch to `grid_level` |
| `single_switch` | `None` | If set (e.g. `1e-4`), run early cycles with FP32 $K$/XC, then FP64 reference + FP32 incremental updates. Keep `None` for strict $<10^{-10}\ E_h$ cross-rank energy parity on large bases (`pcSseg-3`). |
| `level_shift`, `damping`, `damp_cycles` | `0.0`, `0.0`, `0` | SCF stabilization: virtual shift ($E_h$) and Fock damping for the first `damp_cycles` iterations |
| `diis_space`, `diis_start` | `8`, `1` | CDIIS subspace size and starting cycle |
| `fit_method` | `None` (`"auto"`) | `"auto"`, `"dense"`, or `"local"` (overrides `LOUPDFT_GTO_FIT`) |
| `ldf_rdom`, `ldf_pcut` | `None` (`1.8` $\text{Å}$, `1e-10`) | Local DF domain radius ($\text{Å}$) and atom-pair screening cutoff |
| `k_method` | `None` (`"auto"`) | `"auto"`, `"df"`, or `"cosx"` (overrides `LOUPDFT_GTO_K`) |
| `cosx_grid_level` | `1` (explicit) / `"tuned"` (auto) | PySCF level int, `"tuned"`, or `atom_grid` tuple/dict (overrides `LOUPDFT_GTO_COSX_GRID`) |
| `k_local` | `None` | Opt-in localized occupied-orbital $K$ completeness threshold (e.g., `1e-6`; overrides `LOUPDFT_GTO_LOCAL_K`) |
| `neural_xc_hook` | `None` | Optional callable `fn(dm, grids) -> (e_nl, v_nl)` added to SCF energy and Fock matrix (`NativeRKS` only) |
| `solvent` | `None` | Optional [`ImplicitSolvent`](solvation-and-qmml.md#implicit-continuum-solvation-implicitsolvent) object (SwIG PCM/SMD, ddCOSMO/ddPCM) |
| `embedding` | `None` | Optional [`Embedding`](solvation-and-qmml.md#explicit-polarizable-embedding-embedding) object (static/RI/Thole PE/MACE-POLAR) |
| `gpus` | `None` | GPU count, ordinal list, or comma-separated string (`None` reads `LOUPDFT_GTO_GPUS`; `[]` forces current GPU; `NativeUKS` requires 1 GPU) |

---

## Known limitations

!!! warning "Current scope of the molecular GTO engine"
    - **Single-GPU `NativeUKS` & host loop for hooks:** `NativeUKS` requires a single GPU, does not support `neural_xc_hook`, and runs the host SCF loop (not `resident_scf`). Attaching `solvent` or `embedding` to `NativeRKS` likewise selects the single-GPU host loop.
    - **Functional scope in `NativeRKS` / `NativeUKS`:** Supports `hf`, `lda`, `pbe`, `pbe0`, `r2scan`, `c-r2scan`, `r2scan0`, `c-r2scan0`, `r2scan50`, and `c-r2scan50`. B3LYP is not implemented. Range-separated hybrids, ROKS, CIAH Newton-SCF, and stability analysis live in [`TenXC`](../reference/api.md#tenxc-functional).
    - **Analytic gradient restrictions:** `nuc_grad()` and `NativeCalculator` support **single-GPU, full-range ($\omega = 0$), uncompressed dense DF** with `hf`, `lda`, `pbe`, and `pbe0` (RKS and UKS, with optional `solvent` and `embedding`), Becke's `original_becke` partition, and no COSX, local DF, `k_local`, or `neural_xc_hook`. These interfaces do not provide meta-GGA (`r2scan*`), VV10 or TenXC gradients or analytic Hessians. See the [separate TenXC drivers](../reference/api.md#tenxc-functional) for supported gradients; v10 has none.
    - **Multi-GPU GTO restrictions:** `GtoMgpu` requires device-resident dense full-range uncompressed DF for closed-shell `NativeRKS`; it rejects `fit_method="local"`, `omega != 0`, `compress > 0`, `k_local`, host/direct placement (`LOUPDFT_GTO_HOST_B=1`, `LOUPDFT_GTO_HOST_WORK=1`, `LOUPDFT_GTO_DIRECT=1`), `grad_jk`, and `ri_drpa` (TenXC splits RPA correlation nodes separately via `response_gpus`).
    - **3-center Rys smoothness floor:** Because the 3-center Rys integrals have $\sim 10^{-11}$ relative precision, total $J$ on larger molecules (e.g., caffeine, $J \approx 1251\ E_h$) exhibits $\sim 10^{-8}\ E_h$ non-smooth jitter under tiny coordinate displacements ($h \le 10^{-3}$ Bohr). Analytic gradients agree with PySCF DF to $\sim 10^{-8}\ E_h/\text{Bohr}$ and geometry optimizations are unaffected, but tight finite-difference checks below $h = 10^{-3}$ Bohr see this floor.
    - **Host dependencies:** `DensityFit` / `NativeRKS` / `NativeUKS` rely on PySCF (and `basis_set_exchange` for bases outside PySCF such as `pcSseg-2`/`pcSseg-3`) for basis parsing, ECPs, 1e integrals, and Becke grids. Geometry optimization uses ASE Cartesian optimizers (`BFGS`, `LBFGS`, `FIRE`); internal-coordinate optimizers (e.g., `geomeTRIC`) are not wired in.

## Related pages

- [Solvation, Embedding & QM/MACE Coupling](solvation-and-qmml.md) — GPU `ext1e`, SwIG PCM/SMD, $O(N)$ ddCOSMO/ddPCM, Thole PE, and `loupdft.qmml`.
- [NMR Shielding (GIPAW & GIAO)](nmr.md) — Crystal GIPAW, closed-/open-shell GIAO, Curie pNMR, `c-r2SCAN0`, and correlated GIAO-TenXC NMR.
- [TenXC v10](../tenxc.md) — restricted molecular energy and correlated GIAO; see [other presets](../reference/api.md#tenxc-functional) for open shells, gradients and periodic methods.
- [Multi-GPU & ROCm/HIP](multi-gpu-and-rocm.md) — Single-process multi-GPU execution model, physical scaling envelope, and HIP build status.
- [Oracle Verification](../verification.md) & [Performance Benchmarks](../benchmarks.md) — Full test gates and hardware-stamped timings.
- [Limitations & Roadmap](../limitations.md) — Ecosystem-wide scope summary.
- [Python API](../reference/api.md), [C ABI Headers](../reference/c-api.md), [Environment Variables](../reference/environment.md), and [Literature & Citations](../reference/papers.md).
