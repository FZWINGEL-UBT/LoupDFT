# Molecular GTO & DF-RKS

LoupDFT includes a GPU-native Gaussian-Type Orbital (GTO) Kohn-Sham engine (`GtoDf`, `GtoLdf`, `GtoSnK`, `GtoGrid`, and `GtoMgpu`) designed for density-fitted closed-shell molecular DFT, analytic nuclear gradients, geometry optimization, [molecular GIAO NMR](nmr.md), and the [TenXC](../tenxc.md) fifth-rung functional.

## Engine overview

The molecular GTO engine keeps all rate-limiting two-electron and real-space quadrature kernels in LoupDFT's own C++20/CUDA/HIP library (`include/loupdft_gto.h`, wrapped by `loupdft.gto.DensityFit` and `loupdft.gto_scf.NativeRKS`), while using PySCF on the host as a basis-set, ECP, one-electron integral, and Becke-grid parser:

| Component | Module / Class | Where it runs | Responsibility |
| --- | --- | --- | --- |
| Basis, ECPs, 1e integrals, grids | PySCF (`Mole`, `Grids`) | Host CPU | Shell/ECP parsing, $S$, $T$, $V_\text{nuc}$, `ECPscalar`, `minao` guess, Becke grid points/weights |
| Dense Density Fitting | `loupdft.gto.DensityFit` (`GtoDf`) | GPU (CUDA / HIP) | Rys 2c/3c Coulomb integrals ($1/r$, $\mathrm{erf}$, $\mathrm{erfc}$), packed $B$, DF-$J$, DF-$K$, GIAO $J^{(1)}/K^{(1)}$, RI-JK gradients, Sylvester RI-dRPA |
| Local Density Fitting | `DensityFit(..., fit_method="local")` (`GtoLdf`) | GPU | $O(N^2)$-memory sparse pair-domain fit $C$, direct screened global DF-$J$, sparse local $K$ and GIAO $J^{(1)}/K^{(1)}$ |
| Seminumerical Exchange | `GtoSnK` (`k_method="cosx"`) | GPU | Overlap-fitted Cartesian COSX / sn-$K$ for SCF and CPHF |
| Molecular XC Grid | `GtoGrid` | GPU | Spatial chunking, AO evaluation + cache, 10 LDA/GGA/meta-GGA/SR XC kernels, GIAO $V_\text{xc}^{(1)}$, analytic XC nuclear gradients |
| SCF Driver | `loupdft.gto_scf.NativeRKS` | GPU + Host DIIS | Closed-shell RKS SCF, coarse-to-fine grids, mixed-precision incremental $K$/XC, GPU `sygvd` diagonalization ($N_\text{ao} \ge 200$) |
| Multi-GPU GTO | `loupdft.gto_mgpu` (`GtoMgpu`) | Single process, $G$ GPUs | Distributed auxiliary-column dense DF, distributed XC grid and COSX chunks |
| Gradients & Optimization | `loupdft.gto_grad`, `loupdft.molecular_opt` | GPU + Host 1e | Analytic RI-JK + XC gradients, ASE `NativeCalculator`, `optimize()`, `optimize_many()`, `optimize_shielding()` |

### Specialized CHNO $\omega\text{B97M-D3BJ/def2-TZVPPD}$ calculators

Alongside the general `DensityFit` / `NativeRKS` engine, LoupDFT retains two specialized ASE calculators for isolated closed-shell CHNO clusters at the $\omega\text{B97M-D3BJ/def2-TZVPPD}$ level:

- **`loupdft.native_molecular.MolecularDFT`**: Calls `ldft_molecular_label` (`include/loupdft_molecular.h`), a self-contained native CUDA Gaussian implementation with **no Python/PySCF runtime dependency** (`charge`, `radial_order=75`). It computes analytic direct 4-center JK gradients plus finite-difference local Lagrangian derivatives for moving-grid and 1e terms, together with D3(BJ) dispersion.
- **`loupdft.molecular.MolecularDFT`**: ASE compatibility wrapper running PySCF or GPU4PySCF (`device="gpu"` or `"cpu"`, `exchange="density_fit"` or `"direct"`, `grid_level=4`) with VV10 disabled (`nlc=0`) and D3(BJ) dispersion from `dftd3`.

Neither specialized calculator supports general basis sets, functionals, or NMR response; use `NativeRKS`, `molecular_opt`, `molecular_nmr`, and `TenXC` for general molecular work.

---

## Functionals, basis sets, grids, and spin

### Supported functionals

The native GTO engine distinguishes between the SCF driver (`NativeRKS`), the lower-level GPU grid operator (`GtoGrid` / `DensityFit.vxc`), and the [TenXC](../tenxc.md) driver:

| Interface | Supported functionals | Notes |
| --- | --- | --- |
| `loupdft.gto_scf.NativeRKS` | `hf`, `lda` (`lda,pw_mod`), `pbe` (`pbe,pbe`), `pbe0` | Exact keys in `FUNCTIONALS`. LDA uses Slater exchange + PW92 correlation; `pbe0` uses $0.25\,E_x^\text{HF} + 0.75\,E_x^\text{PBE} + E_c^\text{PBE}$. **B3LYP is not implemented.** |
| `DensityFit.vxc` (`GtoGrid`) | `lda`, `pbe`, `r2scan`, `sr_lda`, `sr_pbe`, `sr_pbe_drpa`, `sr_hjs`, `sr_hjs_drpa`, `sr_r2scan`, `sr_r2scan_drpa` | Full-range `r2scan` (Furness et al., *J. Phys. Chem. Lett.* 11, 8208 (2020)) and 7 short-range kernels parameterized by $\omega\ (\text{bohr}^{-1})$ for [TenXC](../tenxc.md). |
| `DensityFit(..., omega=...)` | Full-range $1/r$ (`omega=0`), long-range $\mathrm{erf}(\omega r)/r$ (`omega > 0`), short-range $\mathrm{erfc}(\lvert\omega\rvert r)/r$ (`omega < 0`) | Exact Rys quadrature modification (Gill & Adamson 1996; Ahlrichs 2006), $<10^{-11}$ relative vs. PySCF `with_range_coulomb`. Optional spectral auxiliary compression (`compress > 0`). |
| `loupdft.native_molecular` / `loupdft.molecular` | $\omega\text{B97M-D3BJ}$ | Hard-wired to isolated closed-shell CHNO with `def2-TZVPPD`. |

### Basis sets, auxiliary bases, and ECPs

- **Orbital bases:** Any spherical or Cartesian contracted Gaussian basis accepted by PySCF `gto.M` (general contractions are split into one shell per contraction in `shells_from_mol`, preserving PySCF's AO ordering). `loupdft.molecular_opt.build_mol` and `loupdft.molecular_nmr.shielding` resolve basis names from PySCF's built-in library, an NWChem-format file path, or `basis_set_exchange` (needed for Jensen's `pcSseg-2`).
- **Angular-momentum limits:** `GtoDf` supports orbital shells up to $2 l_\text{orb} + 1 \le 12$ ($l_\text{orb} \le 5$, leaving headroom for the raised $l+1$ GIAO basis) and auxiliary shells up to $l_\text{aux} \le 8$. `GtoGrid` and `GtoSnK` support orbital shells up to $l_\text{orb} \le 6$ (`28` Cartesian components per shell).
- **Scalar ECPs:** Supported in `NativeRKS`, `nuc_grad`, and `giao_shielding` via PySCF `ECPscalar` / `ECPscalar_ignuc` (loaded automatically by `build_mol` and `shielding` when a basis carries ECPs, e.g., `def2-SVP` past Kr).
- **Auxiliary bases:** Default `"def2-universal-jkfit"` (or any PySCF auxiliary basis name/dict). Passing `auxbasis="etb"` constructs PySCF's augmented even-tempered basis `df.aug_etb(mol)`.
- **Metric factorization:** By default (`LOUPDFT_GTO_CHOLESKY_W=1`), `DensityFit` factors the auxiliary Coulomb metric $M_{PQ} = (P|Q) = L L^T$ via Cholesky and forms lower-triangular $W = L^{-1}$ whenever $\min_i L_{ii}^2 > 10^3 \cdot \text{lindep} \cdot \max(1, \max_i M_{ii})$ (halving flops in $B \leftarrow B_\text{raw} W^T$). When the metric approaches linear dependence or `LOUPDFT_GTO_CHOLESKY_W=0`, it falls back to symmetric eigendecomposition $W = M^{-1/2}$ retaining eigenvalues above `lindep` (default `1e-9`).
- **Spectral auxiliary compression (`compress > 0`):** For smooth long-range kernels ($\mathrm{erf}(\omega r)/r$), `DensityFit(..., omega=0.42, compress=1e-6)` retains only eigenmodes of $M$ above $\max(\text{compress}, \text{lindep})$ into a rectangular $W_r \in \mathbb{R}^{N_\text{aux}^\text{eff} \times N_\text{aux}}$, reducing $N_\text{aux}^\text{lr}$ by 40–42% (`1242 -> 722` on caffeine, `1989 -> 1193` on `ala4`) with $<5\times 10^{-6}\ E_h$ impact on `lr-dRPA`. Not supported for `giao_jk`, `grad_jk`, `fit_method="local"`, `direct`, or multi-GPU fits.

### Quadrature grids and spin support

- **XC grids:** Built on the host with PySCF's Becke grids (`grid_level=3` default, levels 0–9). On upload to `GtoGrid`, points are sorted by recursive bisection along the longest bounding-box axis into compact spatial chunks (default `4096` points; override with `LOUPDFT_GTO_BLOCK`). Per chunk, only shells whose extent ($|\phi|$ or $|\nabla\phi| \ge 10^{-15}$) intersects the chunk bounding box are evaluated. Because the grid stays fixed across SCF and NMR, `GtoGrid` opportunistically caches chunk AO values and gradients in free device memory (`LOUPDFT_GTO_AOCACHE=0` disables; `LOUPDFT_GTO_AOCACHE_GIB` caps size), always reserving $\max(1\text{ GiB}, 10\%)$ of total GPU memory.
- **Two-stage grids:** Setting `coarse_grid_level` (e.g., `0`) runs early SCF cycles on the coarse grid until $\max|FDS - SDF| < \text{coarse\_switch}$, then switches to the target `grid_level` and restarts DIIS.
- **Spin support:** `NativeRKS`, `nuc_grad`, `molecular_opt`, `molecular`, and `native_molecular` are strictly **closed-shell (`mol.spin == 0`)**. Open-shell unrestricted (UKS) or restricted open-shell (ROKS) SCF is not implemented in `NativeRKS`.

---

## Electron repulsion and exchange acceleration

LoupDFT provides three distinct two-electron / exchange formulations in the native GTO engine—**dense DF**, **local DF (LDF)**, and **seminumerical exchange (COSX / sn-K)**—plus precision schedules and a specialized meta-GGA $\tau$ kernel.

### 1. Standard Density Fitting (`GtoDf`, `fit_method="dense"`)

In dense density fitting (Weigend et al. 1998; Weigend 2002), the three-center tensor is transformed once into

$$
B_{P,\mu\nu} = \sum_Q W_{PQ} (Q|\mu\nu), \qquad W^T W = M^{-1},
$$

and stored packed over the lower triangle $\mu \ge \nu$ (`npair = nao * (nao + 1) // 2`), halving VRAM and halving `fit_W` work relative to dense $N_\text{aux} N_\text{ao}^2$ storage. Coulomb and factored exchange matrices for $D = X Y^T$ are then evaluated as

$$
J[D]_{\mu\nu} = \sum_P B_{P,\mu\nu} \Bigl(\sum_{\kappa\lambda} B_{P,\kappa\lambda} D_{\kappa\lambda}\Bigr), \qquad
K[X, Y]_{\mu\nu} = \sum_P \bigl(B_P X\bigr)_{\mu i}\bigl(B_P Y\bigr)_{\nu i},
$$

unpacking $B$ in auxiliary blocks sized by `LOUPDFT_GTO_UNPACK_MB` (default `1024` MiB).

Key numerical and systems optimizations in `GtoDf`:

- **Host Rys coefficient reuse:** `rys_table()` (`src/numerics/gto_rys.cpp`) constructs Chebyshev degree-18 tables on $[0, 100)$ (25 intervals of width 4) via 160-point Gauss–Legendre discretised Stieltjes recurrence plus generalized Laguerre ($\alpha = -1/2$) asymptotics above $T = 100$ for orders $n = 1 \dots 12$ (moments accurate to $10^{-13}$). The table is initialized once per process (`static const`) and reused thread-safely across all fits and GPU ranks.
- **Dense shell-pair grouping:** At construction, `GtoDf` screens orbital shell pairs against $0.5 \times 10^{-15}$ (half the kernel primitive cut $10^{-15}$) and stably sorts `pairs_` by `(l_a + l_b, l_a, nprim_a, nprim_b)`. For each auxiliary block, `block_triples` places triples with $l_a + l_b + l_c \le L_\text{small}$ first (`kSmallL = 3` for `coulomb_3c`, `kSmallLR = 3` for `coulomb_3c_r`, `kSmallLIp = 4` for `coulomb_3c_ip`) so they execute in one-thread-per-triple kernels with adjacent warp lanes sharing identical primitive loop bounds, while higher-$L$ triples use warp-cooperative shared-memory 1-D tables.
- **Memory placement tiers:** When packed $B$ or cubic intermediates (`BY`, `BC'`, each $8 N_\text{ao} N_\text{aux} N_\text{occ}$ bytes) exceed device memory, `DensityFit` steps cleanly through exact placement tiers without changing the energy model:
    1. **All-device stored $B$** (fastest; opportunistically caches FP32 unpacked blocks unless `LOUPDFT_GTO_B32CACHE=0`).
    2. **Pinned-host work arrays** (`LOUPDFT_GTO_HOST_WORK=1` or `auto`): streams `BY` / `BC'` over PCIe.
    3. **Split device/pinned-host $B$** (`LOUPDFT_GTO_HOST_B=auto|1`, `LOUPDFT_GTO_B_DEVICE_GIB`): keeps as many unpack blocks of $B$ on the device as fit and double-buffers the remainder from pinned host RAM (`LOUPDFT_GTO_STAGE=0` disables staging). During SCF, `defer_j` / `take_j` piggybacks $J$ onto $K$'s pass over the host blocks of $B$, avoiding a second PCIe read.
    4. **Direct recomputation** (`LOUPDFT_GTO_DIRECT=1` or `auto`): stores no $B$ at all, recomputing 3-center integrals on the fly in occupied chunks (`LOUPDFT_GTO_OCHUNK`). Preserves exact dense DF energies and shieldings (within $\le 3\times 10^{-4}$ ppm on `ala4`) at roughly $10\times$ higher wall time.

- **Incremental mixed-precision SCF (`single_switch`):** When `single_switch` is set (e.g., `1e-4`), early SCF cycles evaluate $K$ and the XC matrix products in FP32. Once $\max|FDS - SDF| < \text{single\_switch}$ (on the target grid), one FP64 reference evaluation stores $K_\text{ref} = K(C_r)$, $V_{\text{xc,ref}}$, and the reference grid density/potential. Each subsequent cycle polar-aligns the current occupied orbitals to $C_r$ via the SVD of $C_o^T S C_r$, forms $\Delta = C_o U - C_r$, and evaluates only the small update $K(\Delta, C_r) + K(\Delta, C_r)^T + K(\Delta, \Delta)$ and $\Delta V_\text{xc}$ in FP32. Rounding errors scale as $\sim 10^{-7}\|\Delta\|$ instead of $\sim 10^{-7}\|K\|$, reproducing pure FP64 SCF energies to $10^{-10}\ E_h$.
- **Opt-in localized occupied-orbital exchange (`k_local` / `LOUPDFT_GTO_LOCAL_K`):** `DensityFit.get_k_local` uses Cholesky-localized occupied orbitals (`localize_occ`, Aquilante et al., *J. Chem. Phys.* 125, 174101 (2006)) grouped by leading atom with AO completeness threshold `1 - thr`. Although accurate ($\le 0.0003$ ppm and $\Delta E = -1.60\times 10^{-8}\ E_h$ on `ala4` at `1e-6`), diffuse bases like `pcSseg-2` saturate the AO domains (`mean_nb / nao = 0.98–1.00`) at 24–43 atoms and bypass incremental FP32, making `k_local` 3–8$\times$ slower on caffeine and `ala4`. It remains strictly opt-in (single-GPU device-resident dense $B$ only).

### 2. Local Density Fitting (`GtoLdf`, `fit_method="local"`)

For large molecules where the $O(N^3)$ dense $B$ tensor overflows GPU and host memory, `fit_method="local"` (`LOUPDFT_GTO_FIT=local`) switches to sparse pair-domain local density fitting (Merlot et al., *J. Comput. Chem.* 34, 1486 (2013); Manzer, Epifanovsky & Head-Gordon, *J. Chem. Theory Comput.* 11, 518 (2015); Wirz, Reine & Pedersen, *J. Chem. Theory Comput.* 13, 4897 (2017)):

$$
C_{P,\mu\nu} = \sum_{Q \in D_{AB}} \bigl(M_{D_{AB}}^{-1}\bigr)_{PQ} (Q|\mu\nu), \qquad P \in D_{AB},
$$

where the local auxiliary domain $D_{AB}$ contains atoms $A$, $B$, and all neighbors within `ldf_rdom` (default $1.8\ \text{\AA}$, `LOUPDFT_GTO_LDF_RDOM`), and atom pairs are screened by `ldf_pcut` (default $10^{-10}$, `LOUPDFT_GTO_LDF_PCUT`).

- **$O(N^2)$ memory scaling:** Sparse $C$ scales as $O(N)$ while the global metric $M$ and fitting matrix $W$ scale as $O(N^2)$, cutting stored fit memory sharply on extended molecules (`fit.sparse_bytes` vs `fit.dense_bytes` at PBE0/`pcSseg-2`/`def2-universal-jkfit`):
    - **Caffeine** (24 atoms, 644 AOs): `2064 MB -> 715 MB` ($2.89\times$ smaller)
    - **Ala$_4$** (43 atoms, 1064 AOs): `9015 MB -> 1482 MB` ($6.08\times$ smaller)
    - **Ala$_8$** (83 atoms, 2064 AOs): `65893 MB -> 4562 MB` ($14.44\times$ smaller; fit build `13.41 s` vs `76.86 s` dense)
- **Exact direct global DF-$J$:** To avoid the variational instability of non-robust local Coulomb fitting, `GtoLdf` computes **exact global DF-$J$** (Dunlap et al. 1979; Vahtras et al. 1993) via GPU-screened pair-loop 3-center contractions (`coulomb_3c_j_fit_pairs` / `coulomb_3c_j_build_pairs`) with zero 3-center storage. Under `set_j_mode`:
    - `0`: Pure FP64 (skip bound $< 10^{-13}$).
    - `3` (early mixed SCF): FP64 for bounds $\ge 10^{-4}$, FP32 down to $10^{-9}$.
    - `1` (at `single_switch`): Full FP64 reference $J_\text{ref}(D_\text{ref})$ stored once.
    - `2` (post-switch incremental $J$): Evaluates $\Delta J(D - D_\text{ref})$ against the **fixed** FP64 reference (FP64 $\ge 10^{-8}$, FP32 down to $10^{-13}$), preventing approximate $J$ errors from rolling forward through DIIS. On `ala4`, mixed vs. FP64 agrees to $1.26\times 10^{-10}\ E_h$ in identical cycle count (18 cycles).
- **Local exchange & composability:** Sparse local $K[X, Y] = G(X)^T M H(Y)$ with $G_{P,i,\mu} = \sum_\lambda C_{P,\mu\lambda} X_{\lambda i}$ preserves exact antisymmetry for CPHF (`anti=True`). Local DF composes directly with `k_method="cosx"` (`fit_method="local", k_method="cosx"`), which replaces the cubic $M H(Y)$ exchange workspace while keeping sparse $C$ for GIAO $K^{(1)}$.
- **Accuracy vs. dense DF** (PBE0/`pcSseg-2`): `+5.9e-7 Eh/atom` and $\le 0.031$ ppm on caffeine; `+1.5e-6 Eh/atom` and $\le 0.042$ ppm on `ala4`. On small-to-medium systems (caffeine, `ala4`) where dense $B$ fits in VRAM, direct 3c-$J$ makes LDF slower than dense DF (`caffeine` 34.1 vs 14.6 s; `ala4` 98.6 vs 47.3 s on `leeloo`).

### 3. GPU Seminumerical Exchange (`GtoSnK`, `k_method="cosx"`)

Chain-of-spheres exchange (COSX / sn-$K$; Neese et al., *Chem. Phys.* 356, 98 (2009); overlap-fitted $Q = S S_\text{num}^{-1}$, Izsák & Neese, *J. Chem. Phys.* 135, 144105 (2011); screening, Helmich-Paris et al., *J. Chem. Phys.* 155, 104109 (2021) and Laqua et al., *J. Chem. Theory Comput.* 16, 2046 (2020)) evaluates exact exchange via one analytic $1/r$ Coulomb potential integral and one numerical quadrature:

$$
\begin{aligned}
F_{g\sigma} &= \sum_i (\Phi X)_{gi}\, Y_{\text{cart},\sigma i}, \qquad
A_{\nu\sigma}(\mathbf{g}) = \int \frac{\phi_\nu(\mathbf{r})\,\phi_\sigma(\mathbf{r})}{|\mathbf{r} - \mathbf{g}|}\,d\mathbf{r}, \\
G_{g\nu} &= \sum_\sigma A_{\nu\sigma}(\mathbf{g})\, F_{g\sigma}, \qquad
K_\text{raw} = \Bigl(\sum_g w_g \Phi_g^T G_g\Bigr) C_{\text{cart}\to\text{sph}}, \qquad
M[D] = Q K_\text{raw},
\end{aligned}
$$

where $Q = S S_\text{num}^{-1}$ and $S_\text{num} = \Phi^T W \Phi$.

Implementation details in `src/operators/gto_snk.cu`:

- **Cartesian kernels & compact Rys tables:** Ten compile-time specialized register kernels cover all $(l_a, l_b)$ classes with $l_a, l_b \le 3$ (one thread per grid point, zero local stack, staggered partner-shell loops to minimize `atomicAdd` contention), backed by a general fallback kernel up to $l \le 6$. Compact L1-resident Chebyshev Rys tables cover $n_r = 1 \dots 4$ (FP64: $[0, 52)$ degree 11, $<10^{-15}$ rel. error; FP32: $[0, 36)$ degree 7, $<10^{-8}$ rel. error).
- **Hybrid FP64/FP32 pair split:** In FP64 calls, shell pairs are partitioned by a single float-arithmetic screening bound: strong pairs ($\ge \text{LOUPDFT\_COSX\_HYBRID\_THR}$, default `1e-4`; set `0` to disable) run in FP64, while weak pairs ($[\text{LOUPDFT\_COSX\_THR}, 10^{-4})$, base threshold default `1e-11`, or `1e-9` in pure FP32 mode) run in FP32 and accumulate into the FP64 buffer with zero overlap or gap.
- **Value-only FP64 and FP32 AO caches:** `GtoSnK` opportunistically allocates both `phi_cache_` (FP64) and `phi_cache_f32_` (FP32) outside the arena when free VRAM permits (respecting the $\max(1\text{ GiB}, 10\%)$ reserve; disable with `LOUPDFT_COSX_AOCACHE=0`).
- **Finite-grid exchange correction & incremental COSX:** Because overlap-fitted quadrature is one-sided, on a finite grid $M[X Y^T] \ne M[Y X^T]^T$. Inferring the transpose term after quadrature introduces systematic asymmetry in both incremental SCF updates and antisymmetric CPHF exchange. LoupDFT therefore constructs **both** density halves inside the quadrature before applying $Q$ and symmetrizing/antisymmetrizing:
    - Incremental SCF updates use `get_k_snk_factors(d, mid, update=True)` with $\text{mid} = C_r + \frac{1}{2}\Delta$, evaluating $D = \Delta\,\text{mid}^T + \text{mid}\,\Delta^T$ in a single pass.
    - CPHF calls use `get_k_snk_right(xs, anti=True)`, evaluating $D_s = X_s Y^T - Y X_s^T$ before quadrature.
    - Verified impact on alanine (`314` AOs, tuned grid): max update error vs. two full $K$ calls dropped from `2.04e-8` to `1.26e-12` (`2.06e-10` FP32); antisymmetric error vs. explicit $XY^T - YX^T$ dropped from `3.15e-3` to `3.55e-14` (`1.12e-7` relative in FP32); incremental vs. direct tuned-grid SCF agrees to `1.14e-12 Eh` and `0.000021 ppm`.
- **COSX grids:** Explicit `k_method="cosx"` defaults to PySCF grid level `1` (override with `cosx_grid_level` or `LOUPDFT_GTO_COSX_GRID`). Setting `cosx_grid_level="tuned"` selects a pruned per-element grid `(20, 50)` for H/He and `(25, 194)` for heavy atoms ($\sim 1.7\times$ fewer points than level `1`). When `coarse_grid_level` is active in `NativeRKS`, early SCF cycles also use a level-0 COSX grid. Against dense DF on alanine (PBE0/`pcSseg-2`), corrected tuned COSX and local + tuned COSX both give $-4.02\times 10^{-6}\ E_h/\text{atom}$ and `0.00761` / `0.00757 ppm` max isotropic shielding difference.

### 4. Memory-aware automatic DF / COSX selection

By default, `NativeRKS` and `shielding(..., device="native")` use `fit_method="auto"` and `k_method="auto"`:

!!! info "Memory policy, not a speed heuristic"
    Automatic selection has **no speed threshold**. It always prefers exact dense DF (all-device $B$, then split host/device $B$, then exact direct recomputation). It falls back to **`local` DF + `"tuned"` COSX** **only** when both stored dense DF and exact direct recomputation exceed the measured GPU + host memory budget (`_dense_plan` and `_rescue_plan` in `loupdft/gto.py`), emitting a `UserWarning` and recording `mf.fit.auto_reason`.

Eligibility for automatic memory rescue is intentionally strict:

- Neutral (`charge == 0`), closed-shell H/C/N/O molecule with spherical `pcSseg-2` basis (`314 <= nao <= 2064`), `auxbasis="def2-universal-jkfit"`, `xc="pbe0"`, no ECPs, single GPU, no `k_local` or `neural_xc_hook`.
- Exact default NMR SCF schedule (`grid_level=3`, `coarse_grid_level=0`, `coarse_switch=1e-2`, `single_switch=1e-4`, `cosx_grid_level="tuned"`) and no manual placement/screening environment overrides (`LOUPDFT_GTO_DIRECT`, `LOUPDFT_GTO_HOST_B`, `LOUPDFT_GTO_HOST_WORK`, `LOUPDFT_GTO_B_DEVICE_GIB`, `LOUPDFT_GTO_LDF_*`, `LOUPDFT_COSX_*`, etc.).
- Budgets use free GPU memory less $\max(1\text{ GiB}, 10\%\text{ total})$ and 80% of host `MemAvailable` (capped by Linux cgroup v2 `memory.max` when present) minus metric/DIIS/response overhead.
- **SCF vs. NMR budgeting:** An automatic rescue budgeted only for `NativeRKS` SCF does **not** budget the GIAO `BC'` host peak and is refused if later passed to `giao_shielding(mf)`. Use `shielding(..., device="native")` so the rescue planner budgets the NMR peak upfront.
- Stand-alone `DensityFit` always defaults to `"dense"` (no automatic rescue); `NativeCalculator` always pins `fit_method="dense", k_method="df"`.

### 5. Deterministic signed $\tau$ potential projection for meta-GGAs

Meta-GGAs (`r2scan`, `sr_r2scan`, `sr_r2scan_drpa`) contribute a kinetic-energy-density potential matrix

$$
V^{(\tau)}_{\mu\nu} = \frac{1}{2} \sum_g w_g\, v_{\tau,g}\, \nabla\phi_\mu(\mathbf{r}_g) \cdot \nabla\phi_\nu(\mathbf{r}_g)
= \frac{1}{2} \bigl(G^T \operatorname{diag}(w v_\tau, w v_\tau, w v_\tau)\, G\bigr)_{\mu\nu},
$$

where $G$ stacks the $x, y, z$ AO gradients over $3n$ rows and the pointwise weight $w_g v_{\tau,g}$ can take **both positive and negative signs** (preventing a naive $\sqrt{w_g v_{\tau,g}}$ Cholesky-style rewrite).

In full FP64 evaluation (`mode == 0`, `!single`) on GPUs with slow FP64 (`fp64_ratio() >= 16`) and neither GEMM emulation nor Ozaki active, `GtoGrid::vxc` dispatches the dedicated `tau_product` kernel (`src/operators/gto_grid.cu`, for chunks with $n_a \ge 96$ and $n / n_a \ge 4$):

- Evaluates **only the lower FP64 triangle** in $32 \times 32$ tiles ($r \ge c$), halving FP64 arithmetic relative to three full rectangular GEMMs.
- Splits the $3n$ gradient-point axis across up to $\min(n / n_a, 16)$ thread-block slices for high SM occupancy even on small active AO blocks.
- Reuses the already-consumed $n \times n_a$ scratch buffer `w` for partial tiles (zero peak VRAM increase), with a unique writer per partial and a deterministic reduction in split order before mirroring into the upper triangle.

### 6. Precision and Ozaki INT8 / fixed-point emulation policies

Consumer and workstation GPUs (e.g., RTX 4000 Ada: `0.4 TF/s` FP64 vs. `211 TOP/s` INT8) have FP32/FP64 throughput ratios $\ge 16$. LoupDFT's GTO engine combines two FP64 acceleration mechanisms with controlled mixed-precision schedules:

- **Custom Ozaki-I INT8 DGEMM (`src/numerics/ozaki.cu`, `gemm_f64`):** Scales each row of $\operatorname{op}(A)$ and column of $\operatorname{op}(B)$ by a power of two into $(-1, 1)$, splits them into $s = 8$ signed 7-bit `int8` digits (`LOUPDFT_OZAKI_SLICES`, valid range `2..9`), and computes $s$ exact `int8 -> int32` tensor-core products (`cublasGemmEx` with `CUBLAS_COMPUTE_32I`) per diagonal $t + u = d$, keeping 56 bits relative to $\max_l |A_{il}| \max_l |B_{lj}|$.
    - **Default policy:** Enabled automatically on CUDA GPUs where `fp64_ratio() >= 16` for GEMMs with $m n k \ge 2^{24}$ and $m, n, k \ge 16$ (chunking contracted lengths $k > 12288$ to prevent `int32` overflow). Override with `LOUPDFT_OZAKI=0` (off) or `LOUPDFT_OZAKI=1` (force on). Disabled on ROCm/HIP.
    - **Measured effect on RTX 4000 Ada (`murphy`):** Cuts caffeine `vxc_giao` from `1.29 s` to `0.56 s` and GIAO $K^{(1)}$ contraction from `0.49 s` to `0.17 s`, with errors $\sim 10^{-15}$ relative to $\max|A_{i\cdot}|\max|B_{\cdot j}|k$.
- **Optional cuBLAS FP64 fixed-point emulation (`LOUPDFT_GTO_GEMM_EMU=mode,bits`):** Exposes cuBLAS's native fixed-point emulation on `ldft_gto` devices (mode `3` runs calibration at handle creation). On GTO `fit_W` products this gave no speedup on Ada, which is why `gemm_f64` defaults to LoupDFT's own Ozaki-I path instead.
- **Task-level FP32 controls:** `single_switch` in `NativeRKS` (incremental SCF), `LOUPDFT_GIAO_F32` (default `1`, FP32 $K^{(1)}$ contraction), `LOUPDFT_CPHF_F32` (defaults to `0` for CPHF tolerances below `1e-9`, otherwise `1`), and `ozaki_slices=-1` / `rpa_f32=True` for in-core [TenXC](../tenxc.md) RPA responses.

See [Environment Variables](../reference/environment.md) for the complete list of `LOUPDFT_GTO_*`, `LOUPDFT_COSX_*`, and `LOUPDFT_OZAKI*` controls.

---

## Analytic nuclear gradients and geometry optimization

### Analytic DF-RKS nuclear gradients (`loupdft.gto_grad`)

`NativeRKS.nuc_grad()` (and `loupdft.gto_grad.nuc_grad(mf)`) computes the exact analytic nuclear gradient $\partial E / \partial \mathbf{R} \in \mathbb{R}^{N_\text{atom} \times 3}$ (Hartree/Bohr) of the energy minimized by `NativeRKS`:

1. **One-electron and nuclear-repulsion terms (Host, PySCF/libcint):** Kinetic, nuclear-attraction, scalar-ECP, energy-weighted overlap derivative $-2\operatorname{Tr}[S^{(1)} D_e]$, and nuclear-repulsion gradient.
2. **Density-fitted Coulomb and exchange gradient (`GtoDf::grad_jk`, GPU):** Differentiates the robust RI-JK energy (Weigend et al. 1998; Weigend 2002) using the exact same metric pseudo-inverse $W$ (`lindep=1e-9`) and pair screening as the SCF:

    $$
    \frac{\partial E_\text{JK}}{\partial \mathbf{R}} = \sum_{\mu\nu P} G_{\mu\nu, P}\,\frac{\partial (\mu\nu|P)}{\partial \mathbf{R}} - \frac{1}{2}\sum_{PQ} L_{PQ}\,\frac{\partial (P|Q)}{\partial \mathbf{R}},
    $$

    with $G_P = c_P D - \frac{\alpha_x}{2} D (BC')_P X^T$ and $L = c c^T - \frac{\alpha_x}{2} Y^T Y$ ($D = X X^T$, $c = W^T W d$). Derivative 3-center integrals `coulomb_3c_ip` differentiate the Gaussians analytically via raised-$b$ Rys tables and horizontal recurrence (Helgaker, Jørgensen & Olsen 2000, §9.2), using translational invariance for the auxiliary center $C$. A dedicated one-thread-per-triple small-$L$ kernel (`coulomb_3c_ip_small_kernel`, `kSmallLIp = 4`, covering 85% of triples with 18 $I$-entries/axis via in-place HRR) accelerates `int3c_ip` by $1.59\times$–$1.68\times$ on `coraline` (RTX A4000 `sm_86`) with gradient parity $\le 9.7\times 10^{-13}\ E_h/\text{Bohr}$.
3. **Grid XC nuclear gradient (`GtoGrid::xc_grad`, GPU):** Evaluates AO values, gradients, and Hessians (`eval_ao2`), assembling the orbital-center term, the moving-grid-point term on each point's owner atom, and the Becke weight response with Treutler–Ahlrichs atomic size adjustments (Johnson, Gill & Pople, *J. Chem. Phys.* 98, 5612 (1993)).

**Verified accuracy (`PLAN.md` §16, `tests/test_gto_grad.py`):**

| System & level | Max $\lvert\mathbf{g} - \mathbf{g}_\text{PySCF DF-RKS}\rvert$ ($E_h$/Bohr) | Central FD ($h=10^{-3}$ Bohr) |
| --- | --- | --- |
| $\text{H}_2\text{O}$, cc-pVDZ (HF, LDA, PBE, PBE0) | $\le 1.2\times 10^{-8}$ | $\le 1.5\times 10^{-7}$ |
| $\text{H}_2\text{O}$, PBE0 / `pcSseg-2` | $5.2\times 10^{-9}$ | $1.5\times 10^{-7}$ |
| Alanine (13 atoms), `pcSseg-2` (PBE0 / HF / PBE) | $3.9\times 10^{-8}$ / $4.3\times 10^{-8}$ / $1.2\times 10^{-7}$ | $\le 5.8\times 10^{-7}$ |
| Caffeine (24 atoms), PBE0 / `pcSseg-2` | $1.1\times 10^{-8}$ | $5.7\times 10^{-7}$ ($h=2\times 10^{-3}$) |

**Measured single-step gradient timings** (PBE0/`pcSseg-2`/`def2-universal-jkfit`, grid 3, `coraline` RTX A4000 `sm_86`, 2 reps with small-$L$ `coulomb_3c_ip`):

- **Caffeine** (24 atoms, 644 AOs): gradient `5.37–5.41 s` (`grad_jk` `3.52–3.54 s`, `int3c_ip` `2.18–2.19 s`).
- **Ala$_4$** (43 atoms, 1064 AOs): gradient `18.23–18.24 s` (`grad_jk` `13.15–13.18 s`, `int3c_ip` `6.68–6.70 s`).

### Geometry optimization (`loupdft.molecular_opt`)

`loupdft.molecular_opt` provides four high-level interfaces built on `NativeRKS` and `nuc_grad`:

- **`NativeCalculator`**: ASE `Calculator` returning energy (eV) and forces (eV/$\text{\AA}$). Warm-starts each geometry step from the previous step's converged occupied orbitals, re-orthonormalized in the new overlap matrix $S$ (cutting SCF from ~12 cycles to 4–7 cycles per step). Uses `coarse_grid_level=max(grid_level-3, 0)`, `coarse_switch=1e-3`, `single_switch=1e-5`, `conv_tol=1e-10`, `conv_tol_grad=1e-6` by default, and **pins single-GPU dense DF** (`fit_method="dense", k_method="df"`) so process-wide env vars cannot alter the differentiated energy surface.
- **`optimize(symbols, positions, ...)`**: Relaxes a closed-shell molecule with ASE `"bfgs"` (default), `"lbfgs"`, or `"fire"` to `fmax` (eV/$\text{\AA}$, default `0.01`), returning `OptResult(symbols, positions, energy, converged, steps, forces)` with `positions` in $\text{\AA}$, `energy` in $E_h$, and `forces` in eV/$\text{\AA}$.
- **`optimize_many(molecules, **kwargs)`**: Runs `optimize()` sequentially over a list of `(symbols, positions)` tuples on one GPU, capturing per-molecule exceptions inline so batch campaigns continue.
- **`optimize_shielding(...)`**: Runs `optimize()` followed by `loupdft.molecular_nmr.shielding(..., device="native")` at the relaxed geometry (equivalent to ORCA `! PBE0 pcSseg-2 Opt NMR`).

On MMFF alanine at PBE0/`pcSseg-2` (`fmax=0.001 eV/A`, BFGS, `leeloo` shared RTX 4000 Ada), `optimize()` converged in 78 steps (`412 s`, mean SCF `3.05 s`, mean gradient `2.15 s`, $E = -323.5208984936\ E_h$) compared to PySCF CPU in 77 steps (`800 s`, $E = -323.5208984907\ E_h$, aligned heavy+H RMSD `1.7e-4 A`, max `3.3e-4 A`).

---

## Python usage examples

=== "Single-point DF-RKS SCF"

    ```python
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS

    mol = gto.M(
        atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47",
        basis="cc-pvtz",
        unit="Angstrom",
        verbose=0,
    )

    mf = NativeRKS(
        mol,
        xc="pbe0",
        auxbasis="def2-universal-jkfit",
        grid_level=3,
        coarse_grid_level=0,
        coarse_switch=1e-2,
        single_switch=1e-4,
        conv_tol=1e-10,
        conv_tol_grad=1e-7,
    )
    e_tot = mf.kernel()
    assert mf.converged
    print(f"E_tot = {e_tot:.10f} Eh in {mf.cycles} cycles ({mf.timings['scf']:.2f} s)")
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
    mf = NativeRKS(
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
    )
    e_tot = mf.kernel()
    print(f"Fit bytes: {mf.fit.sparse_bytes / 1e6:.1f} MB vs dense {mf.fit.dense_bytes / 1e6:.1f} MB")
    ```

=== "Analytic nuclear gradients"

    ```python
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS

    mol = gto.M(
        atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0.05 -0.7572 -0.4692",
        basis="cc-pvdz",
        unit="Angstrom",
        verbose=0,
    )
    mf = NativeRKS(
        mol,
        xc="pbe0",
        auxbasis="def2-universal-jkfit",
        grid_level=3,
        coarse_grid_level=0,
        coarse_switch=1e-3,
        single_switch=1e-5,
        conv_tol=1e-10,
        conv_tol_grad=1e-6,
    )
    mf.kernel()
    grad = mf.nuc_grad()  # (natm, 3) Hartree / Bohr
    print("Gradient (Eh/Bohr):\n", grad)
    print("Gradient timings (s):", {k: mf.timings[k] for k in ("grad_1e", "grad_jk", "grad_xc", "grad")})
    ```

=== "Geometry optimization"

    ```python
    from loupdft.molecular_opt import optimize, optimize_shielding

    symbols = ["O", "H", "H"]
    positions = [[0.0, 0.0, 0.12], [0.0, 0.80, -0.45], [0.0, -0.74, -0.49]]

    # 1. Geometry relaxation (BFGS, LBFGS, or FIRE)
    res = optimize(
        symbols,
        positions,
        xc="pbe0",
        basis="cc-pvdz",
        auxbasis="def2-universal-jkfit",
        grid_level=3,
        fmax=0.01,       # eV/Angstrom
        optimizer="bfgs",
    )
    print(f"Converged={res.converged} in {res.steps} steps, E={res.energy:.8f} Eh")

    # 2. Combined Opt + GIAO NMR (ORCA "! PBE0 pcSseg-2 Opt NMR" equivalent)
    opt_res, sigma, iso = optimize_shielding(
        symbols,
        positions,
        xc="pbe0",
        basis="pcSseg-2",
        fmax=0.01,
    )
    print("Isotropic shieldings (ppm):", iso)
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

    # Single-process multi-GPU dense DF + distributed grid (or COSX)
    mf = NativeRKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", gpus="0,1")
    e_tot = mf.kernel()
    print(mf.fit.gpu_layout)
    ```

### `NativeRKS` parameter reference

| Parameter | Default | Description |
| --- | --- | --- |
| `xc` | `"pbe0"` | `"hf"`, `"lda"` / `"lda,pw_mod"`, `"pbe"` / `"pbe,pbe"`, `"pbe0"` |
| `auxbasis` | `"def2-universal-jkfit"` | PySCF auxiliary basis name/dict, or `"etb"` (`df.aug_etb`) |
| `grid_level` | `3` | PySCF Becke grid level (0–9) |
| `conv_tol`, `conv_tol_grad` | `1e-10`, $\sqrt{\text{conv\_tol}}$ | Energy change ($E_h$) and residual thresholds. RKS uses max $\lvert FDS - SDF \rvert$; `NativeUKS` requires the Frobenius norm across both spin residuals to pass. |
| `max_cycle` | `100` | Maximum SCF iterations |
| `coarse_grid_level`, `coarse_switch` | `None`, `1e-4` | Coarse early-cycle grid level and commutator threshold to switch to `grid_level` |
| `single_switch` | `None` | If set (e.g. `1e-4`), run early cycles with FP32 $K$/XC, then FP64 reference + FP32 incremental updates |
| `level_shift`, `damping`, `damp_cycles` | `0.0`, `0.0`, `0` | SCF stabilization: virtual shift ($E_h$) and Fock damping for the first `damp_cycles` iterations |
| `diis_space`, `diis_start` | `8`, `1` | CDIIS subspace size and starting cycle |
| `fit_method` | `None` (`"auto"`) | `"auto"`, `"dense"`, or `"local"` (overrides `LOUPDFT_GTO_FIT`) |
| `ldf_rdom`, `ldf_pcut` | `None` (`1.8` $\text{\AA}$, `1e-10`) | Local DF domain radius ($\text{\AA}$) and atom-pair screening cutoff |
| `k_method` | `None` (`"auto"`) | `"auto"`, `"df"`, or `"cosx"` (overrides `LOUPDFT_GTO_K`) |
| `cosx_grid_level` | `1` (explicit) / `"tuned"` (auto) | PySCF level int, `"tuned"`, or `atom_grid` tuple/dict (overrides `LOUPDFT_GTO_COSX_GRID`) |
| `k_local` | `None` | Opt-in localized occupied-orbital $K$ completeness threshold (e.g., `1e-6`; overrides `LOUPDFT_GTO_LOCAL_K`) |
| `neural_xc_hook` | `None` | Optional callable `fn(dm, grids) -> (e_nl, v_nl)` added to SCF energy and Fock matrix |
| `gpus` | `None` | GPU count, ordinal list, or comma-separated string (`None` reads `LOUPDFT_GTO_GPUS`; `[]` forces current GPU) |

---

## Known limitations

!!! warning "Current scope of the molecular GTO engine"
    - **Closed-shell only:** Open-shell (`mol.spin != 0`) molecules are rejected by `NativeRKS`, `nuc_grad`, `molecular_opt`, `molecular`, and `native_molecular`.
    - **Functional scope in `NativeRKS`:** Only `hf`, `lda`, `pbe`, and `pbe0` are wired into `NativeRKS`. B3LYP is not implemented. Full `r2scan` and short-range functionals (`sr_*`) are available in `GtoGrid` (`DensityFit.vxc`) and through [TenXC](../tenxc.md), not in `NativeRKS`.
    - **Analytic gradient restrictions:** `NativeRKS.nuc_grad()` and `NativeCalculator` require **single-GPU, full-range ($\omega = 0$), uncompressed dense DF** with HF/LDA/PBE/PBE0, Becke's `original_becke` partition, and no COSX, local DF, `k_local`, or `neural_xc_hook`. Second derivatives (analytic Hessians) and TenXC/meta-GGA/SR nuclear gradients are not implemented.
    - **Multi-GPU GTO restrictions:** `GtoMgpu` requires device-resident dense full-range uncompressed DF; it rejects `fit_method="local"`, `omega != 0`, `compress > 0`, `k_local`, host/direct placement (`LOUPDFT_GTO_HOST_B=1`, `LOUPDFT_GTO_HOST_WORK=1`, `LOUPDFT_GTO_DIRECT=1`), `grad_jk`, and `ri_drpa` (TenXC splits RPA correlation nodes separately via `response_gpus`).
    - **3-center Rys smoothness floor:** Because the 3-center Rys integrals have $\sim 10^{-11}$ relative precision, total $J$ on larger molecules (e.g., caffeine, $J \approx 1251\ E_h$) exhibits $\sim 10^{-8}\ E_h$ non-smooth jitter under tiny coordinate displacements ($h \le 10^{-3}$ Bohr). Analytic gradients agree with PySCF DF-RKS to $\sim 10^{-8}\ E_h/\text{Bohr}$ and geometry optimizations are unaffected, but tight finite-difference checks below $h = 10^{-3}$ Bohr see this floor.
    - **Host dependencies:** `DensityFit` / `NativeRKS` rely on PySCF (and `basis_set_exchange` for bases outside PySCF such as `pcSseg-2`) for basis parsing, ECPs, 1e integrals, and Becke grids. Geometry optimization uses ASE Cartesian optimizers (`BFGS`, `LBFGS`, `FIRE`); internal-coordinate optimizers (e.g., `geomeTRIC`) are not wired in.

## Related pages

- [NMR Shielding (GIPAW & GIAO)](nmr.md) — Crystal GIPAW and molecular GIAO NMR built on top of `System` and `NativeRKS`.
- [TenXC Functional](../tenxc.md) — Range-separated hybrid + GPU Sylvester RI-lr-dRPA / rSE / AC-SOSEX / AXK built on `DensityFit` and `GtoGrid`.
- [Multi-GPU & ROCm/HIP](multi-gpu-and-rocm.md) — Single-process multi-GPU execution model and HIP build status.
- [Oracle Verification](../verification.md) & [Performance Benchmarks](../benchmarks.md) — Full test gates and hardware-stamped timings.
- [Limitations & Roadmap](../limitations.md) — Ecosystem-wide scope summary.
- [Python API](../reference/api.md), [C ABI Headers](../reference/c-api.md), [Environment Variables](../reference/environment.md), and [Literature & Citations](../reference/papers.md).
