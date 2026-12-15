---
hide:
  - navigation
---

# TenXC: Range-Separated Fifth-Rung Functional on GPU

**TenXC** is LoupDFT's native GPU range-separated hybrid and fifth-rung electronic-structure engine, now headlined by **`TenXC v7.1` ("Unified Loup-Parquet")** across both **isolated molecules** (`loupdft.tenxc_v7.TenXCV7`, flagship **`TenXCV7.v7_1`** and zero-$\sigma^2$ 3d-TM **`TenXCV7.v7_1_tm`** presets with $O(N^3)/O(N^4)$ RI & AO-LS-THC, native GPU analytic GIAO NMR `loupdft.tenxc_v7_nmr`, and analytic Tier-1/Tier-2 nuclear gradients `loupdft.tenxc_v7_grad`) and **periodic solids** (`System.tenxc_v7()` / `System.tenxc_v7_tm()` in `loupdft.periodic_tenxc_v7` on the GPU plane-wave stack; [Plane-Wave DFT](guide/plane-wave.md)), alongside **`TenXC v6`** (`TenXC.v6`, `System.tenxc_v6()`, dense-RI analytic nuclear gradients `loupdft.tenxc_grad`) and legacy **`TenXC.v4` / `System.tenxc_v5()`** (`loupdft.tenxc`, `loupdft.tenxc_nmr`, `loupdft.tenxc_nmr_uks`; [Molecular GTO & DF-RKS](guide/molecular-gto.md), [NMR Shielding (GIPAW & GIAO)](guide/nmr.md)).

Rather than bolting empirical D3/D4 dispersion or Hubbard $+U$ parameters onto a semilocal functional, **TenXC v7.1** uses a strictly $O(N^3)/O(N^4)$ three-range cusp-free decomposition with **zero $O(N^5)$ contractions**: exact-constraint short-range ITYH $\mathrm{r}^2\mathrm{SCAN}$ exchange and 3D-UEG-matched short-range correlation, a smooth long-range particle–hole Dyson correlation channel with a non-empirical PGG exchange kernel (`Iso-PGG` in molecules, Bloch-ISDF `Full-PGG` / exact-FFT `PGG+UEG` in solids) under a uniform neutral-$X(i\omega)$ rALDA floor, and a cusp-free mid-range opposite-spin correlation channel ($\sigma^2=4.0$ `OS-MP2_diff` in molecular `v7_1` or zero-$\sigma^2$ `MR-OS-Ring` in `v7_1_tm` and periodic `tenxc_v7_tm`).

!!! info "Current scope and release status (`main` — `TenXC v7.2`)"
    - **Molecular `TenXCV7.v7_2(mol)` / `TenXCV7.v7_1(mol)` & `TenXCV7.v7_2_tm(mol)` / `TenXCV7.v7_1_tm(mol)`** (`loupdft/tenxc_v7.py`): Flagship strictly-$O(N^3)/O(N^4)$ molecular engine (`v7_2` preserves the verified `v7_1` general-purpose functional while delivering the unified J/X/grid/RI/tiled-RI/$\Theta$-only THC planner: `C48H98/SVP` `167 → 74–77 s` [`2.2×–2.3×`] at `13.3 GiB` exact resident RI; `C52`/`C60` fit on 20 GiB). Includes exact complete Iso-PGG/Full-PGG & smooth $C^\infty$ AO-LS-THC nuclear gradients (`4.5e-10`–`1.7e-8 Ha/Bohr`), unified energy-consistent shifted-SiLU GIAO NMR (`ralda_mode=2`, `≤8.8e-5 ppm` vs 4-pt total-energy FF, `≤1.3e-7 ppm` `+100 Bohr` gauge invariance, 1-direction magnetic streaming `2.2×–2.4×` faster, Theorem-3 THC NMR `≤0.013 ppm` vs RI), and the `TenXCV7.v7_2_tm(mol)` (`mr_mode="ring_diff"`) 3d-TM specialist (`Ni TZ4 = 0.25 kcal/mol`, `96/122` blind GMTKN55 wins over `v7_1_tm`). `TenXCV7.v7_0(mol)` preserves the earlier $a_{\mathrm{sr}} = 0.25$ thermochemistry preset.
    - **Periodic `System.tenxc_v7()` & `System.tenxc_v7_tm()`** (`loupdft/periodic_tenxc_v7.py`, `src/api/periodic_tenxc_v7{,_grad}.cu`, `src/derived/periodic_dyson_v7.cu`): Zero-DDH-loop `SEX-1shot` ($W_0 = W[\mathrm{r}^2\mathrm{SCAN}]$) + pure LR-only `LR-ph-Dyson` (`Full-PGG` at $\omega_{\mathrm{lo}} = 0.45$ default, or exact-FFT `PGG+UEG(c_s=1.0)`, `Iso-PGG`, `dRPA`) with uniform `nspin=1/2` neutral-$X(i\omega)$ rALDA flooring + exact resummed metallic `rSE(∞)` + optional zero-$\sigma^2$ periodic `MR-OS-Ring` (`tenxc_v7_tm()`). **v7.2 upgrades:** honest SEX convergence reporting (`sex_status`/`sex_converged`/`isdf_rank_rel_err`), dynamic frequency tiling (`16 → 4`) + determinant-lemma G-space reduction (**`3.36×–5.56×`** faster postprocessing, **`-31%` to `-71%`** VRAM at `≤0.15 µHa/at`), and exact analytic periodic nuclear forces & 6-component Cauchy stress (`System.tenxc_v7_forces_and_stress()`, `1.9e-10`–`6.3e-8` vs FD on closed-shell insulators).
    - **Molecular `TenXC.v6(mol)` & Periodic `System.tenxc_v6()`** (`loupdft/tenxc.py`, `loupdft/tenxc_grad.py`): Beyond-dRPA `LR-AC-SOSEX`/`AXK`, $\sigma^2$-regularized MP2, Wave-2 $O(N^3)/O(N^4)$ AO-LS-THC (`4.5×–8.7×`), periodic Bloch-ISDF (`21×–81×`) & G-space (`8.7×–17.8×`) exchange-ring correlation, and dense-RI analytic molecular nuclear gradients (`RKS`/`UKS`).
    - **Legacy `TenXC.v4(mol)`, `System.tenxc_v5()`, & Correlated GIAO/pNMR**: Fully retained with zero regression — including closed-shell solvated/embedded correlated GIAO-NMR (`loupdft/tenxc_nmr.py`) and open-shell UKS correlated hyperfine & Curie pNMR (`loupdft/tenxc_nmr_uks.py`).
    - **Explicit limits:** `TenXCV7` covers gas-phase RKS/UKS energies, RKS GIAO NMR (dense RI & Theorem-3 AO-LS-THC), and RKS/UKS Tier-1 / RKS Tier-2 nuclear gradients (dense RI & smooth AO-LS-THC); periodic `System.tenxc_v7_forces_and_stress()` currently covers closed-shell insulating norm-conserving cells (`nspin=1`, `smearing="none"`, `sex_mode="frozen"`, `mr_mode="none"`). See [Known Limits, Scope, and Active Directions](#known-limits-scope-and-active-directions) and [Limitations & Roadmap](limitations.md).

---

## Motivation and Design Philosophy

Standard semilocal Kohn–Sham functionals (PBE, $\mathrm{r}^2\mathrm{SCAN}$) evaluate quickly on molecular Becke grids and plane-wave FFT meshes but suffer from three structural limitations across molecules and solids:

1. **Delocalization and self-interaction error (SIE):** Semilocal functionals systematically underestimate reaction barrier heights, over-delocalize open-shell 3d transition-metal $d$-electrons (producing wrong spin-state splittings, underestimated battery cathode voltages without empirical $+U$, and closed band gaps in correlated oxides), and overstabilize stretched odd-electron bonds such as $\mathrm{H}_2^+$.
2. **Missing asymptotic non-local correlation:** Semilocal functionals omit the $-C_6/R^6$ London dispersion tail unless empirical pair corrections (D3/D4) are appended.
3. **Unscreened long-range exchange in condensed matter:** Global hybrids and unscreened molecular range-separated hybrids ($a_{\mathrm{lr,scf}} = 1$) recover the correct $-1/r$ vacuum asymptote for isolated molecules, but in bulk solids they neglect macroscopic dielectric screening $\varepsilon_\infty^{-1}$—inflating semiconductor band gaps and inducing an unphysical Hartree–Fock pseudogap at metallic Fermi surfaces.

**TenXC** resolves all three regimes with one unified **two-tier fifth-rung architecture** specialized for vacuum (molecular GTO `TenXC.v4`) and condensed matter (periodic PW `System.tenxc_v5()`):

- **Tier 1 (Reference Generalized Kohn–Sham SCF):** Converges orbitals under an appropriate screened exchange operator—full long-range plus 50% short-range exact exchange ($a_{\mathrm{lr,scf}} = 1.0$, $a_{\mathrm{sr,scf}} = 0.5$) in molecular `TenXC.v4`, or zero-parameter self-consistent dielectric-dependent hybrid screening ($a_{\mathrm{lr,scf}} = 1/\varepsilon_\infty$ for insulators, automatically $0$ for metals) in periodic `System.tenxc_v5()`.
- **Tier 2 (Universal Target Energy & Non-Local Fifth-Rung Correlation):** Re-evaluates the exact 100% long-range exact-exchange target energy and target Fock operator on the converged Tier-1 orbitals, adds semicanonical renormalized single excitations (`rSE`) for orbital relaxation toward the universal target Fock operator, and adds GPU-native long-range direct RPA (`lr-dRPA`, plus canonical spin-component-scaled short-range MP2 in molecules and exact $\mathbf{q}\to\mathbf{0}$ optical head/wings + quadrupole finite-size correction in solids).

Because the smooth long-range Coulomb kernel $\mathrm{erf}(\mu r_{12})/r_{12}$ has a rapidly decaying Gaussian Fourier transform $\frac{4\pi}{|\mathbf{G}+\mathbf{q}|^2}e^{-|\mathbf{G}+\mathbf{q}|^2/(4\mu^2)}$ in solids and a low-rank auxiliary metric $M^{\mathrm{lr}}_{PQ}$ in molecules, both spectral auxiliary compression (`lr_compress=1e-6`), $O(N^3)$ AO-LS-THC / Bloch-ISDF factorizations, and G-space Parseval tensor contractions accelerate fifth-rung correlation by an order of magnitude on a single workstation GPU.

---

## TenXC v7.1: Unified Loup-Parquet Molecular & Periodic Engine

**TenXC v7.1** fuses the results of LoupDFT's 5-team Loup-Parquet design campaign directly into pure C++20/CUDA/HIP across both isolated molecules (`loupdft.tenxc_v7`) and periodic crystals (`System.tenxc_v7()`), eliminating every $O(N^5)$ canonical same-spin MP2 and exchange-ring contraction while simultaneously improving aromatic stabilization energies, non-CO 3d transition-metal spin states, matched-basis GIAO NMR, and periodic insulator/cathode physics.

### Molecular Three-Range Cusp-Free Formulation (`TenXCV7`)

In `loupdft/tenxc_v7.py` (`src/operators/xc_sr_v7.hpp`, `src/operators/gto_dyson_rpa.{hpp,cu}`), the Coulomb interaction is partitioned into **three smooth regimes** using $(\omega_x, \omega_{\mathrm{lo}}, \omega_{\mathrm{hi}})$ with **zero $r_{12} \to 0$ electron-electron cusp in the wavefunction correlation channels** (delivering rapid basis-set convergence at `def2-TZVP` and `pcSseg-2`):

$$
E_{xc}^{\mathrm{v7.1}} = (1 - a_{\mathrm{sr}})\,E_x^{\text{SR-ITYH-r}^2\text{SCAN}}(\omega_x)
+ a_{\mathrm{sr}}\,E_x^{\mathrm{HF}}
+ (1 - a_{\mathrm{sr}})\,E_x^{\mathrm{HF,LR}}(\omega_x)
+ E_c^{\text{SR-v7}}(\omega_{\mathrm{lo}}, \omega_{\mathrm{hi}})
+ E_c^{\text{LR-Dyson}}(\omega_{\mathrm{lo}}; f_{xc}^{\text{Iso-PGG}})
+ E_c^{\mathrm{MR}}(\omega_{\mathrm{lo}}, \omega_{\mathrm{hi}}).
$$

Because Tier-1 SCF uses the exact target exchange operator $a_{\mathrm{sr}} K + (1 - a_{\mathrm{sr}}) K^{\mathrm{LR}}(\omega_x)$ and exact UEG-matched short-range correlation $E_c^{\text{SR-v7}}$, Brillouin's theorem gives $E_c^{\mathrm{rSE}} = 0$ cleanly with no orbital-mismatch singles term.

1. **Exact 3D-UEG-Matched Short-Range Correlation (`src/operators/xc_sr_v7.hpp`):**
   Scales spin-polarized $\mathrm{r}^2\mathrm{SCAN}$ correlation by a strictly positive, smooth $C^\infty$ 3D-UEG attenuation factor $\eta(r_s, \zeta; \omega_{\mathrm{lo}}, \omega_{\mathrm{hi}}) = 1 - g_{\mathrm{lr}}(r_s, \zeta, \omega_{\mathrm{lo}}) - \Delta\eta_{\mathrm{MR}}(r_s, \zeta; \omega_{\mathrm{lo}}, \omega_{\mathrm{hi}}) > 0$ calibrated directly to Paziani–Moroni–Gori-Giorgi–Bachelet (2006) LR-UEG QMC and exact real-frequency Lindhard spectral integrals (`max|Δec| = 4.34e-16` vs. Python across 2,816 $(r_s, \zeta, \alpha, \omega_{\mathrm{lo}}, \omega_{\mathrm{hi}})$ points; analytic GPU $V_{xc}$ vs. central FD $< 2\times 10^{-10}\ \mathrm{Ha}$). Preserves the exact PW92 UEG sum rule and exact 1-electron zero ($\tau = \tau_W, \lvert\zeta\rvert = 1 \implies e_c^{\mathrm{SR}} = 0$).

2. **Long-Range Particle–Hole Dyson Correlation with `Iso-PGG` Kernel (`gto_dyson_rpa.cu`):**
   Replaces bare `LR-dRPA` with the coupling-constant-integrated particle–hole Dyson equation using the non-empirical Petersilka–Gossmann–Gross (1996) iso-orbital exchange kernel $f_x^{\text{Iso-PGG}}(\mathbf{r}, \mathbf{r}') = -w_{\mathrm{iso}}(\mathbf{r}) w_{\mathrm{iso}}(\mathbf{r}') \frac{v_{\mathrm{LR}}(\lvert\mathbf{r}-\mathbf{r}'\rvert)}{\sqrt{\rho(\mathbf{r})\rho(\mathbf{r}')}}$ (with no 1-point local $f_{xc}^{\text{LR-UEG}}$ in molecules, which degraded aromatic stabilization energies). Stability is guaranteed by enforcing the Olsen–Thygesen (2012) rALDA floor **strictly inside the neutral dressed matrix** $X(i\omega) = \Pi_0^{1/2}(i\omega)\,K\,\Pi_0^{1/2}(i\omega)$ (never clipping raw $K$), preserving:

    - **Exact 1-electron self-correlation freedom:** $E_c^{\text{LR-Dyson}} = 0$ on $\mathrm{H}$ and stretched $\mathrm{H}_2^+$ to $< 10^{-12}\ \mathrm{Ha}$ (both RI and THC).
    - **Exact 2-electron unscreened singlet theorem** ($\mathrm{He}$, $\mathrm{H}_2$): $f_x^{\mathrm{PGG}} = -\frac{1}{2} v_{\mathrm{LR}}$ reduces the Dyson kernel identically to $\frac{1}{2} v_{\mathrm{LR}}$.
    - **Exact size consistency** at $100\ \text{Å}$ separation ($< 10^{-8}\ \mathrm{Ha}$ on $\mathrm{H}_2\mathrm{O}\cdots\mathrm{H}_2\mathrm{O}$, $\mathrm{N}_2\cdots\mathrm{N}_2$, $\mathrm{He}\cdots\mathrm{Ne}$).

3. **Two Strictly-$O(N^3)$ Mid-Range Opposite-Spin Channels (`mr_mode`):**

    - **`mr_mode="diff"` (Flagship `TenXCV7.v7_1()` & `TenXCV7.v7_0()`):** Cross-term-inclusive $\sigma^2$-regularized opposite-spin MP2 difference (Shee et al., 2021):

        $$
        E_c^{\text{MR-diff}} = c_{\mathrm{mr}}\left[E_c^{\text{OS-MP2}}(\omega_{\mathrm{hi}}; \sigma^2=4.0) - E_c^{\text{OS-MP2}}(\omega_{\mathrm{lo}}; \sigma^2=4.0)\right],
        $$

        evaluated in strictly $O(N^3)$ via 28-node contour-shifted complex Laplace quadrature ($v_{\mathrm{hi}}^2 - v_{\mathrm{lo}}^2 = v_{\mathrm{mr}}^2 + 2 v_{\mathrm{lo}} v_{\mathrm{mr}}$). Including the $2 v_{\mathrm{lo}} v_{\mathrm{mr}}$ cross-term is essential for both thermochemistry (`ALKBDE10`) and GIAO NMR.

    - **`mr_mode="ring"` (Zero-$\sigma^2$ 3d-TM Preset `TenXCV7.v7_1_tm()`):** Opposite-spin direct-RPA ring difference on the strictly PSD mid-range kernel $v_{\mathrm{mr}} = v(\omega_{\mathrm{hi}}) - v(\omega_{\mathrm{lo}})$:

        $$
        E_c^{\text{MR-OS-Ring}} = E_c^{\mathrm{dRPA}}\left(\alpha v_{\mathrm{mr}}, \Pi_\alpha + \Pi_\beta\right) - E_c^{\mathrm{dRPA}}\left(\alpha v_{\mathrm{mr}}, \Pi_\alpha\right) - E_c^{\mathrm{dRPA}}\left(\alpha v_{\mathrm{mr}}, \Pi_\beta\right),
        $$

        reusing the exact same $\Pi_0(i\omega)$ polarizabilities already formed for Dyson (zero 28-node Laplace loop, zero $\sigma^2$ parameter, exact 1-electron zero, exact closed-shell RKS == UKS). Delivers **chemical accuracy (`1.20 kcal/mol` MAE)** on non-CO Ni(II) spin states and tames strong-MR 3d-TM NMR ($^{57}\mathrm{Fe}$ in $\mathrm{Fe(CO)_5}$, $^{61}\mathrm{Ni}$ in $\mathrm{Ni(CO)_4}$).

#### Molecular `TenXCV7` Presets (`v8`, `v8_tm`, `v7_2`/`v7_1`, `v7_2_tm`, `v7_0`)

| Preset | $a_{\mathrm{sr}}$ | $\omega_x$ | $\omega_{\mathrm{lo}}$ | $\omega_{\mathrm{hi}}$ | `mr_mode` | $c_{\mathrm{mr}}/\beta$ | Primary Role |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| **`TenXCV7.v8(mol)`** *(v8 `Log-RPA` + `1A-i` SOSEX)* | `0.40` | `0.35` | `0.45` | `2.60` | `"log_rpa"` ($\sigma^2=0$, $\beta=0.85$) + `vh_res_w2` | `1.0` | **New v8 chemistry & speed release:** cuts Blind-15 GMTKN55 WTMAD-2 **`4.446 → 3.797` (`-14.6%`, `393/393`, `0` excl.)**, `W4-11*` CBS **`11.28 → 4.68` (`-58.5%`)**, `ALKBDE10` CBS `5.05 → 4.19`, `SIE4x4` `6.64 → 5.46`, Blind 3d-TM **`16.82 → 13.11` (`-22.1%`)**, `¹H` NMR `-10.8%`; `C48H98 51.6 s / 8.40 GiB`, `C72H146` resident, `Caffeine` NMR `159 s`. |
| **`TenXCV7.v8_tm(mol)`** *(v8 3d-TM `Log-RPA`)* | `0.45` | `0.28` | `0.45` | `2.60` | `"log_rpa"` ($\sigma^2=0$, $\beta=1.00$) + `vh_res_w2` | `1.0` | Open-shell 3d-TM specialist with universal $\beta$-scaled 3D-UEG complement and unitarily-invariant `1A-i` LR-AC-SOSEX: Blind 3d-TM **`16.82 → 11.84`** (`p=0.0000` vs `v7_2`), `100 Å` size-consistent across high-spin dimers. |
| **`TenXCV7.v7_2(mol)` / `v7_1(mol)`** *(v7 flagship)* | `0.35` | `0.40` | `0.45` | `2.60` | `"diff"` ($\sigma^2=4.0$) | `0.65` | Retains `#1` Main-16 `pcSseg-2` NMR (`4.57/5.78 ppm`), octahedral `Fe(II)` `TM4=0.96`, and slightly lower `barriers` (`4.33` vs `4.55` for `v8`); inherits all v8 engine/NMR/gradient speedups. |
| **`TenXCV7.v7_2_tm(mol)`** *(zero-$\sigma^2$ `ring_diff` TM)* | `0.25` | `0.38` | `0.52` | `2.20` | `"ring_diff"` (zero $\sigma^2$) | `1.0` | Earlier zero-$\sigma^2$ 3d-TM specialist ($R_{\mathrm{OS}}(V_{\mathrm{hi}}) - R_{\mathrm{OS}}(V_{\mathrm{lo}})$): `Ni(II) TZ4 = 0.25`, `Fe(CO)5 = +42.3`, Blind 3d-TM `8.95` (note: high `22.5 ppm` NMR error). |
| **`TenXCV7.v7_1_tm(mol)`** *(zero-$\sigma^2$ `ring` TM)* | `0.25` | `0.38` | `0.52` | `2.20` | `"ring"` (zero $\sigma^2$) | `alpha=1.0` | Earlier zero-$\sigma^2$ 3d-TM preset (`Ni(II) TZ4 = 1.20` / `0.37` production). |
| **`TenXCV7.v7_0(mol)`** *(thermochem ref)* | `0.25` | `0.38` | `0.45` | `2.60` | `"diff"` ($\sigma^2=4.0$) | `0.65` | Main-group thermochemistry & aromatics (`M8 = 4.25`, `ASE = 0.43`); matches `TenXCV7(mol)` constructor defaults for backward compatibility. |

#### GPU Speed, VRAM, GIAO NMR, and Analytic Gradients in `TenXCV7`

- **Pivoted-Cholesky Nyström Tile-LR Dyson Grid + L1 Chebyshev `erf` LUTs (`gto_dyson_rpa.cu`):** Streaming pre-cache Frobenius compaction (`n_act` ~2× smaller before caching), GPU leaf-aligned Nyström tile-LR factorization for well-separated grid tiles, and L1-resident Chebyshev `erf` tables slashed `t_grid` by **17×–26×** (`c16h34_svp`: `16.89 → 0.98 s`; `c36h74_svp`: `110.8 → 4.20 s` at `1.4e-7 Ha` parity).
- **1-Pass Host-Spilled Compressed DF Build (`gto_df.cu`):** Replaced $O(N_{\mathrm{blocks}})$ PCIe read-modify-write loops when compressed `fit_x` spills to host with a 1-pass host super-block + row-panel GPU GEMM, cutting 146-atom `c48h98_svp` `t_build` from **`333.8 s → 43.7 s` (`7.6×`; `fit_x` `> 26×` faster)** on a 20 GiB RTX 4000 Ada.
- **Exact $O(N^3)$ / $O(N^2)$-VRAM AO-LS-THC (`thc_v7_corr[_uks]`):** Automatically engages at $N_{\mathrm{AO}} \ge 1000$ (`c48h98_svp`) or whenever $B_{P,ia}$ exceeds free VRAM (keeping `c36h74_svp` and smaller on exact RI, which is both faster and accurate to `~1e-7 Ha`), while releasing `fit_x` immediately after SCF (`_ensure_fit_x()` rebuilds on demand for NMR/gradients).
- **Native GPU Analytic GIAO NMR (`loupdft/tenxc_v7_nmr.py`, `src/operators/gto_v7_nmr.cu`):** Exact 2-index GPU response for both `mr_mode="diff"` (28-node complex contour-shifted Laplace-Casida with exact complex Daleckii–Krein 1st/2nd divided differences) and `mr_mode="ring"` (fused directly into Part A's Casida loop reusing $\Pi_0, \Pi_1$ with 1 `sym_eigh` per frequency), supporting both `current_mgga=False` and Dobson `current_mgga=True`. Verified to `< 1e-6 ppm` under `+100 Bohr` gauge shifts and `< 1e-4 ppm` (`1.26e-6 ppm` on `HF 19F`) against independent 4-point complex finite-field oracles.
- **Native GPU Analytic Nuclear Gradients (`loupdft/tenxc_v7_grad.py`):** Exact Tier-1 SCF gradients (`nuc_grad_scf`, RKS & UKS, `< 1e-8 Ha/Bohr` vs. central FD) and Tier-2 correlated gradients (`nuc_grad_correlated`, RKS, `< 1e-7 Ha/Bohr` vs. central FD) across `mr_mode="diff"`, `"ring"`, and `"none"`, including adaptive frequency-quadrature endpoint chain rules.

### Periodic Plane-Wave `TenXC v7.1` (`System.tenxc_v7` & `System.tenxc_v7_tm`)

Implemented natively on GPU in `src/derived/periodic_dyson_v7.{hpp,cu}`, `src/api/periodic_tenxc_v7.{hpp,cu}`, and `loupdft/periodic_tenxc_v7.py` (exposed as `System.tenxc_v7()` and `System.tenxc_v7_tm()`), fusing the Team 4 & Team 5 periodic Loup-Parquet winners:

1. **Pillar 1 — Zero-DDH-Loop `SEX-1shot` (`sex_mode="1shot"`, default):** Builds the static screened exchange operator $W_0 = W[\mathrm{r}^2\mathrm{SCAN}]$ ($\omega_x = 0.40, a_{\mathrm{sr}} = 0.25$) once from converged `r2SCAN` orbitals and evaluates one exact subspace diagonalization (eliminating the outer DDH loop while preserving exact metallic screening safeguards: `gap = 0.00 eV`, `w_lr_00_ratio < 0.01` on `ReO3`, `Li`, `Al`). Also supports `sex_mode="frozen"` and iterated `sex_mode="scf"` (`max_sex_iter=5` for strongly polarizable open-shell cathodes such as `CoO2`).
2. **Pillar 2 — Exact Resummed Metallic Singles `rSE(∞)` (`rse_mode="resum"`):** Evaluates all-order singles via the von Neumann trace inequality smoothly across both insulators and metals.
3. **Pillar 3 — Pure LR-Only `LR-ph-Dyson` (`lr_mode="full_pgg"` default, $\omega_{\mathrm{lo}} = 0.45$):** Zero-parameter Bloch-ISDF `Full-PGG` (plus exact-FFT `PGG+UEG(c_s=1.0)`, `Iso-PGG`, and `dRPA` controls) paired with exact UEG `SR-r2SCAN` ($\eta = 1 - g_{\mathrm{lr}}$). Enforces the neutral-$X(i\omega)$ rALDA floor $\max(x, 0)$ **uniformly in both `nspin=1` and `nspin=2`** together with the $\mathbf{q} = \mathbf{0}$ ISDF $\mathbf{G} = \mathbf{0}$ projection $P_\perp$, completely eliminating negative-$X$ instabilities on open-shell spin-polarized oxides such as cubic `LiMn2O4` (`-> 3.845 V`).
4. **Pillar 4 — Optional Periodic `MR-OS-Ring` (`System.tenxc_v7_tm()`, `mr_mode="ring"`, $\omega_{\mathrm{hi}} = 2.20, \alpha = 1.0$):** Strictly $O(N_k N_\mu^3)$, zero-$\sigma^2$ mid-range opposite-spin ring correlation paired with `eta_mr_os_ring` for 3d battery cathodes (`LiCoO2`), itinerant 3d ferromagnets (`Fe`, `Ni`), and 3d coordination polymers (`Ni(pyz)Cl2`, `Ni(gH)2`).

!!! warning "Why unresummed $\sigma^2=4.0$ `OS-MP2_diff` is excluded from periodic solids"
    During the Loup-Parquet periodic falsification campaign, unresummed $\sigma^2 = 4.0$ `OS-MP2_diff` (`v7-s4`) failed decisively on 3d solids — flipping `Fe BCC` non-magnetic (`+564/+1,559 meV/at`), blowing up `Ni FCC` (`-1,868 meV/at`) and `CO@Pt` (`+862 meV`), crashing `LiCoO2` voltage to `2.56 V`, and adding `+200 meV/at` virtual-band error on `Ar FCC`. Accordingly, `System.tenxc_v7()` explicitly excludes periodic `OS-MP2_diff` (`mr_mode` accepts only `"none"` or zero-$\sigma^2$ `"ring"`).

### Molecular & Periodic `TenXC v6` (`TenXC.v6`, `System.tenxc_v6`)

Between `v4`/`v5` and `v7.1`, **`TenXC v6`** unified all-order beyond-dRPA exchange rings (`xring="sosex"` / `"axk"`), $\sigma^2$-regularized SR-MP2, non-negative UEG short-range correlation modes (`sr_r2scan_sosex`, `sr_r2scan_axk`), resummed `rSE(∞)`, **dense-RI analytic molecular nuclear gradients** (`loupdft/tenxc_grad.py`, `RKS`/`UKS` `< 1e-7 Ha/Bohr` vs. FD), and **Wave-2 $O(N^3)/O(N^4)$ GPU accelerations** (`tenxc-v6-on4`): energy-weighted OV-BOMP AO-LS-THC (`4.5×–8.7×`), zero-spill `DensityFit` sizing + 36-batch INT8 Ozaki `vxc`, periodic Bloch-ISDF + 3D $k$-FFT (`21×–81×`), and single-pass fused G-space `dRPA + xring` (`8.7×–17.8×`). Both `TenXC.v6(mol)` and `System.tenxc_v6()` remain first-class, zero-regression presets alongside `TenXC v7.1`.

---

## Molecular TenXC (`TenXC.v4` / `v6` Presets & Legacy v3 / Screened)

### Range-Separated Coulomb Splitting and Energy Decomposition

For a finite range-separation parameter $\mu \equiv \omega > 0$ (default $\mu = 0.42\ \mathrm{bohr}^{-1}$), the interelectronic Coulomb operator splits cleanly into short- and long-range components:

$$
\frac{1}{r_{12}} = \underbrace{\frac{\mathrm{erfc}(\mu r_{12})}{r_{12}}}_{v_{ee}^{\mathrm{sr}}(r_{12})} + \underbrace{\frac{\mathrm{erf}(\mu r_{12})}{r_{12}}}_{v_{ee}^{\mathrm{lr}}(r_{12})}.
$$

`TenXC` strictly requires $0 < \mu < \infty$: inside `DensityFit`, $\omega = 0$ selects the full Coulomb kernel $1/r_{12}$, $\omega > 0$ selects $\mathrm{erf}(\omega r_{12})/r_{12}$, and $\omega < 0$ selects $\mathrm{erfc}(\lvert\omega\rvert r_{12})/r_{12}$.

#### Tier-1 Reference CAM-SCF (Closed-Shell RKS, Open-Shell UKS/ROKS, and 1-Electron)

Let $s = a_{\mathrm{sr,scf}} \in [0, 1]$ and $l = a_{\mathrm{lr,scf}} \in [0, 1]$. Using $K^{\mathrm{sr}} = K^{\mathrm{full}} - K^{\mathrm{lr}}$, the CAM exact exchange operator and energy are

$$
K^{\mathrm{CAM,scf}}[D_\sigma] = s K^{\mathrm{full}}[D_\sigma] + (l - s) K^{\mathrm{lr}}[D_\sigma],
$$

with closed-shell exchange energy $E_x^{\mathrm{HF,scf}} = -\frac{1}{4}\mathrm{Tr}(D K^{\mathrm{CAM,scf}}[D])$ and unrestricted spin-polarized exchange energy $E_x^{\mathrm{HF,scf}} = -\frac{1}{2}\sum_{\sigma \in \{\alpha,\beta\}} \mathrm{Tr}(D_\sigma K^{\mathrm{CAM,scf}}[D_\sigma])$. The complementary semilocal exchange uses the same parent functional (PBE or $\mathrm{r}^2\mathrm{SCAN}$):

$$
E_x^{\mathrm{sl,scf}} = (1 - s)\,E_x^{\mathrm{sr}}(\mu) + (1 - l)\!\left[E_x^{\mathrm{full}} - E_x^{\mathrm{sr}}(\mu)\right].
$$

Combining nuclear repulsion, core Hamiltonian $h$ (including scalar ECPs when present), full-range Hartree $J[D_\alpha + D_\beta]$, scaled short-range correlation $c_{\mathrm{sr}} E_c^{\mathrm{sr}}(\mu)$ (`c_sr_scale`), optional short-range residual hook $E_{\mathrm{nl}}[D]$ (`neural_xc_hook`), and optional implicit solvent / polarizable embedding $E_{\mathrm{env}}[D]$ (`solvent`, `embedding`) gives the Tier-1 SCF energy:

$$
E_{\mathrm{SCF}} = E_{\mathrm{nuc}} + \mathrm{Tr}(D_{\mathrm{tot}} h) + E_J[D_{\mathrm{tot}}] + s E_x^{\mathrm{full}} + (l - s) E_x^{\mathrm{lr}} + E_x^{\mathrm{sl,scf}} + c_{\mathrm{sr}} E_c^{\mathrm{sr}}(\mu) + E_{\mathrm{nl}}[D] + E_{\mathrm{env}}[D].
$$

When `mol.nelectron == 1` (e.g. $\mathrm{H}_2^+$, $\mathrm{H}$), `TenXC` runs an exact spin-scaled one-electron branch with semilocal correlation omitted; for all many-electron open-shell systems (`mol.spin != 0` or `unrestricted=True`), `TenXC` runs native GPU unrestricted (`UKS`) or Guest–Saunders restricted open-shell (`ROKS`, `restricted_open=True`) SCF.

#### Tier-2 Target Energy and Post-SCF Terms

On the converged Tier-1 orbitals, `TenXC` evaluates the target base energy and target Fock operator ($l = 1$, target $s = a_{\mathrm{sr}}$):

$$
E_{\mathrm{base}} = E_{\mathrm{nuc}} + \mathrm{Tr}(D_{\mathrm{tot}} h) + E_J[D_{\mathrm{tot}}] + E_x^{\mathrm{lr}} + E_x^{\mathrm{sr,HF}} + (1 - a_{\mathrm{sr}})\,E_x^{\mathrm{sr}}(\mu) + c_{\mathrm{sr}}\,E_c^{\mathrm{sr}}(\mu) + E_{\mathrm{nl}}[D] + E_{\mathrm{env}}[D],
$$

where $E_x^{\mathrm{sr,HF}} = a_{\mathrm{sr}}(E_x^{\mathrm{full}} - E_x^{\mathrm{lr}})$. The total molecular TenXC energy is

$$
E_{\mathrm{tot}} = E_{\mathrm{base}} + E_c^{\mathrm{rSE}} + E_c^{\mathrm{lr\text{-}dRPA}} + E_c^{\mathrm{xring}} + E_c^{\mathrm{sr\text{-}OS}} + E_c^{\mathrm{sr\text{-}SS}} + c_{\mathrm{VV10}}\,E_c^{\mathrm{VV10}}
$$

(plus $E_c^{\mathrm{UEG}}(t) + E_c^{\mathrm{pure\text{-}sr}}$ in legacy `TenXC.screened`). In `TenXC.v4`, $a_{\mathrm{sr,scf}} = a_{\mathrm{sr}} = 0.5$ and $a_{\mathrm{lr,scf}} = 1.0$, so for closed-shell and UKS calculations the Tier-1 SCF Fock operator coincides with the Tier-2 target Fock operator ($E_c^{\mathrm{rSE}} = 0$ by Brillouin's theorem); for `ROKS`, `rSE` and semicanonical orbital rotations remain active.

### Short-Range Exchange (`r2scan_ityh`, `hjs`, `chg`, `r2scan`) and Complementary Correlation

All short-range grid kernels live in `src/operators/xc_sr.hpp` and execute natively on GPU in `GtoGrid` (both unpolarized `vxc` and spin-polarized `vxc_uks_rs`):

| Option | Kernel (`src/operators/xc_sr.hpp`) | Formulation & Exact Constraints |
| :--- | :--- | :--- |
| `sr_x="r2scan_ityh"` *(v4 default)* | `xcg_sr_r2scan_x_ityh` | Exact-constraint ITYH attenuation (Iikura, Tsuneda, Yanai & Hirao, 2001) applied to $\mathrm{r}^2\mathrm{SCAN}$ (Furness et al., 2020): $e_x^{\mathrm{sr}}(\rho,\sigma,\tau;\mu) = e_x^{\mathrm{r}^2\mathrm{SCAN}}\,F_{\mathrm{GAP}}\!\left(\frac{k_F}{\mu\sqrt{F_x^{\mathrm{r}^2\mathrm{SCAN}}}}\right)$ with $y = C_y \rho / (\mu\sqrt{-e_x^{\mathrm{r}^2\mathrm{SCAN}}})$. Recovers exact $\mathrm{r}^2\mathrm{SCAN}$ at $\mu = 0$, exact UEG attenuation at $s=0,\alpha=1$, strictly positive GEA2 $c_2(\nu) > 0$, Lieb–Oxford bound $F_x \le 1.174$, and slashes the $-2.67\ \mathrm{kcal/mol}$ 1-electron H-atom over-stabilization of the PBE-HJS ratio. |
| `sr_x="r2scan"` *(legacy v3)* | `xcg_sr_r2scan_x` | Attenuated model hole multiplying full $\mathrm{r}^2\mathrm{SCAN}$ exchange by the HJS PBE ratio $F_x^{\mathrm{HJS}}(s,\nu)/F_x^{\mathrm{HJS}}(s,0)$. |
| `sr_x="hjs"` | `xcg_sr_pbe_x_hjs` | Henderson–Janesko–Scuseria (2008) short-range PBE model exchange hole differentiated analytically via forward-mode dual numbers (`Dual2`; matches Libxc `gga_x_hjs_pbe` to $<10^{-12}$ energy, $<10^{-10}$ potential). |
| `sr_x="chg"` *(base default)* | `xcg_sr_pbe_x_chg` | Chai–Head-Gordon (2008) UEG attenuation of PBE exchange: $e_x^{\mathrm{PBE}}\,F_{\mathrm{sr}}^{\mathrm{UEG}}(k_F/\mu)$. |

!!! note "Exact 1-orbital $\tau = \tau_W$ clipping guard (`81ba3a6`)"
    For $\mathrm{r}^2\mathrm{SCAN}$ meta-GGA kernels (`xcg_sr_r2scan_x`, `xcg_sr_r2scan_x_ityh`, `xcg_sr_r2scan_c`, `xcg_sr_r2scan_c_uks`), `r2scan_clipped_derivatives` propagates derivatives through the active branch $\tau_W = \lvert\nabla\rho\rvert^2/(8\rho)$ only when $\tau < \tau_W(1 - 10^{-9})$. That relative guard ensures physical one-orbital densities ($\tau = \tau_W$ up to FP64 roundoff, e.g. $\mathrm{H}_2$ and $\mathrm{He}$) remain on the physical right-derivative branch matching Libxc/PySCF rather than folding derivatives and corrupting $V_{vv}$ by $\sim 167\ \mathrm{mHa}$.

For **spin-polarized complementary short-range correlation** (`xcg_sr_pbe_c_uks`, `xcg_sr_r2scan_c_uks`), LoupDFT extends the smooth $C^\infty$ $4\times 4$ bicubic Lindhard UEG fit $g_{\mathrm{lr}}(r_s, \mu)$ (`ueg_lr_drpa_frac`, RMSE $2.7\times 10^{-4}\ \mathrm{Ha/e}$) to arbitrary spin polarization $\zeta = (\rho_\alpha - \rho_\beta)/\rho$ via the **exact ferromagnetic long-range dRPA scaling identity** (`ueg_lr_drpa_frac_spin`) interpolated with the PW92 spin function $f(\zeta)$:

$$
g_{\mathrm{lr}}(r_s, \zeta=1, \mu) = g_{\mathrm{lr}}\!\left(2^{-4/3} r_s, 0, 2\mu\right), \qquad
g_{\mathrm{lr}}(r_s, \zeta, \mu) = g_{\mathrm{lr}}(r_s, 0, \mu) + \left[g_{\mathrm{lr}}(r_s, 1, \mu) - g_{\mathrm{lr}}(r_s, 0, \mu)\right] f(\zeta),
$$

with zero additional empirical parameters (cutting $\zeta = 1$ UEG error by 140–296× vs. unpolarized $g_{\mathrm{lr}}$).

- **PBE parents (`xcg_sr_pbe_c` / `xcg_sr_pbe_c_uks`):** Combine the Goll–Werner–Stoll (2005) short-range PBE model $\varepsilon_c^{\mathrm{PW92}}(r_s,\zeta)(1 - g_{\mathrm{lr}}) + H_{\mathrm{sr}}$ (with $\beta_{\mathrm{sr}} = \beta_0 (1 - g_{\mathrm{lr}})^2$) and, when `sr_corr="drpa"` ($\lambda_{\mathrm{bd}} = 1$), add the damped beyond-dRPA long-range UEG complement (Zhu et al., 2010):

    $$
    \varepsilon_c^{\mathrm{sr\text{-}PBE}} = \varepsilon_c^{\mathrm{PW92}}(1 - g_{\mathrm{lr}}) + H_{\mathrm{sr}} + \lambda_{\mathrm{bd}}\,\frac{g_{\mathrm{lr}}\!\left[\varepsilon_c^{\mathrm{PW92}} - \varepsilon_c^{\mathrm{dRPA}}\right]}{1 + 0.25\,t^2}.
    $$

- **$\mathrm{r}^2\mathrm{SCAN}$ parents (`xcg_sr_r2scan_c` / `xcg_sr_r2scan_c_uks`):** Scale full spin-polarized $\mathrm{r}^2\mathrm{SCAN}$ correlation (preserving exact 1-electron self-correlation freedom at $\lvert\zeta\rvert = 1, \tau = \tau_W$) by

    $$
    e_c^{\mathrm{sr\text{-}r^2SCAN}} = e_c^{\mathrm{r}^2\mathrm{SCAN}}\,\eta(r_s, \zeta, \mu), \qquad
    \eta(r_s, \zeta, \mu) = (1 - g_{\mathrm{lr}}) + \lambda_{\mathrm{bd}}\,g_{\mathrm{lr}}\!\left(1 - \frac{\varepsilon_c^{\mathrm{dRPA}}(r_s,\zeta)}{\varepsilon_c^{\mathrm{PW92}}(r_s,\zeta)}\right).
    $$

!!! warning "Opt-in `sr_corr='sr_pbe'` and the UEG low-density tail caveat (`9ec48e5`)"
    In low-density tails ($r_s \gtrsim 5$, where $\lvert\varepsilon_c^{\mathrm{dRPA}}\rvert > \lvert\varepsilon_c^{\mathrm{PW92}}\rvert$), the $\lambda_{\mathrm{bd}} = 1$ beyond-dRPA factor can turn $\eta(r_s, \zeta, \mu)$ slightly negative, penalizing diffuse anions (e.g., `G21EA`) and double-counting beyond-dRPA correlation if combined with explicit exchange rings (`xring="sosex"` or `"axk"`). Passing `sr_corr="sr_pbe"` to `TenXC.v4` sets $\lambda_{\mathrm{bd}} = 0$ (still using scaled $\mathrm{r}^2\mathrm{SCAN}$ correlation when `sr_x="r2scan_ityh"`), removing the diffuse-anion tail bias (Goll, Werner & Stoll, 2005) and avoiding double-counting with `AC-SOSEX`/`AXK`. Default `sr_corr="drpa"` is retained in `TenXC.v4` because it remains optimal on main-group covalent GMTKN55 subsets such as `DARC` and `BHPERI`.

### Post-SCF Correlation: `rSE`, Sylvester LR-dRPA, UKS `AC-SOSEX`/`AXK`, Canonical OS+SS MP2, and VV10

#### Semicanonical Renormalized Single Excitations (`e_c_rse`, `e_c_rse_resum`)

Transforming $F^{\mathrm{MO}}_\sigma = C_\sigma^\top F_\sigma^{\mathrm{target}} C_\sigma$ and diagonalizing the occupied–occupied ($F_{oo,\sigma}$) and virtual–virtual ($F_{vv,\sigma}$) blocks yields semicanonical eigenvalues $\{\tilde{\varepsilon}_{i\sigma}, \tilde{\varepsilon}_{a\sigma}\}$ and couplings $\tilde{F}_{ia,\sigma} = (U_{o,\sigma}^\top F_{ov,\sigma} U_{v,\sigma})_{ia}$. Requiring $\tilde{\varepsilon}_{a\sigma} - \tilde{\varepsilon}_{i\sigma} > 10^{-14}$:

$$
E_c^{\mathrm{rSE}} = \sum_\sigma \sigma_{\mathrm{spin}} \sum_{i \in \mathrm{occ}} \sum_{a \in \mathrm{virt}} \frac{\lvert \tilde{F}_{ia,\sigma}\rvert^2}{\tilde{\varepsilon}_{i\sigma} - \tilde{\varepsilon}_{a\sigma}}, \qquad
E_c^{\mathrm{rSE}(\infty)} = \sum_\sigma \sigma_{\mathrm{spin}}\!\left(\sum_{i=1}^{n_{\mathrm{occ},\sigma}} \lambda_i\!\left(F_\sigma^{\mathrm{MO}}\right) - \sum_{i=1}^{n_{\mathrm{occ},\sigma}} \tilde{\varepsilon}_{i\sigma}\right),
$$

with $\sigma_{\mathrm{spin}} = 2$ for closed-shell RKS and $1$ per spin channel for UKS/ROKS/1-electron (`rse_mode="pt2"` selects $E_c^{\mathrm{rSE}}$, `"resum"` selects $E_c^{\mathrm{rSE}(\infty)}$; Ren et al., 2011, 2013). For Guest–Saunders **ROKS**, `mo_energy` holds effective pseudo-Fock eigenvalues, so `TenXC` **always rotates post-SCF correlation into semicanonical spin-orbitals** (`4b91263`, Knowles et al., 1991). Setting `corr_orbitals="semicanonical"` enables the same rotation for arbitrary Tier-1/Tier-2 RKS/UKS mismatches.

#### Chemical Semicore Frozen-Core Convention (`num_core_orbitals`)

`frozen_core=True` slices core occupied columns from `lr-dRPA`, exchange rings, and `MP2` only (never from SCF, exact exchange, or `rSE`), using the ORCA/GMTKN55 semicore convention (`81ba3a6`, `1948a2f`; Pierloot et al., 2017): 1s remains active on Li–Be (`c=0`), 2s2p remains active on Na–Mg (He core `c=1`), and **3s3p semicore remains active on K–Zn** (Ne core `c=5`, avoiding 3–10 kcal/mol 3d transition-metal errors; `c=9` for Ga–Kr, `18` for Rb–Xe, `27` for Cs+, adjusted for ECP cores). Pass an explicit integer `ncore` to override.

#### GPU Sylvester RI-LR-dRPA and All-Order Exchange Rings (`AC-SOSEX`, `AXK`) for RKS & UKS

For active occupied–virtual transitions $\Delta_{ia,\sigma} = \varepsilon_{a\sigma} - \varepsilon_{i\sigma} > 0$ and long-range three-center tensors $B^{\mathrm{lr}}_{P,ia,\sigma} = \sum_{\mu\nu} B^{\mathrm{lr}}_{P,\mu\nu} C_{\mu i,\sigma} C_{\nu a,\sigma}$, the auxiliary polarizability is

$$
\Pi_{PQ}(i\omega) = \sum_\sigma \sigma_{\mathrm{spin}} \sum_{ia} B^{\mathrm{lr}}_{P,ia,\sigma}\,\frac{2\Delta_{ia,\sigma}}{\Delta_{ia,\sigma}^2 + \omega^2}\,B^{\mathrm{lr}}_{Q,ia,\sigma}
$$

(i.e. $\Pi(i\omega) = \Pi_\alpha(i\omega) + \Pi_\beta(i\omega)$ for UKS with $\sigma_{\mathrm{spin}} = 1$). Via the Sylvester determinant identity (Eshuis, Yarkony & Furche, 2010) and GPU Cholesky $I + \Pi(i\omega_m) = U^\top U$:

$$
E_c^{\mathrm{lr\text{-}dRPA}} = \frac{1}{2\pi}\int_0^\infty \left[\ln\det\!\left(I + \Pi(i\omega)\right) - \mathrm{Tr}\,\Pi(i\omega)\right] d\omega
\approx \frac{1}{2\pi}\sum_{m=1}^{N_\omega} w_m \left[2\sum_{P=1}^{N_{\mathrm{aux}}^{\mathrm{lr}}} \ln U_{PP}(i\omega_m) - \mathrm{Tr}\,\Pi(i\omega_m)\right].
$$

When `xring="sosex"` (AC-SOSEX, Jansen et al., 2010) or `xring="axk"` (AXK, Bates & Furche, 2013) is requested—supported natively on GPU for **both closed-shell RKS (`ri_drpa`) and open-shell UKS (`ri_drpa_uks`, `fa599ed`)**—LoupDFT diagonalizes the total spin-summed $\Pi(i\omega_m) = U\,\mathrm{diag}(q)\,U^\top$ in FP64 (`syevd_real`), forms $M(i\omega_m) = U\,\mathrm{diag}(m(q))\,U^\top$ with

$$
m_{\mathrm{SOSEX}}(q) = \frac{q - \ln(1+q)}{q^2}, \qquad
m_{\mathrm{AXK}}(q) = \frac{\ln(1+q) - \frac{q}{1+q}}{q^2}
$$

(4-term Taylor series for $q < 10^{-4}$), and contracts the same-spin ($\alpha\alpha$ and $\beta\beta$) particle–hole exchange rings with $\bar{B}_\sigma = M^{1/2} B^{\mathrm{lr}}_\sigma$:

$$
E_c^{\mathrm{xring}} = \frac{1}{2\pi}\sum_{m=1}^{N_\omega} w_m \sum_\sigma \sigma_{\mathrm{spin}} \sum_{i,j,a,b} \frac{2\Delta_{ia,\sigma}}{\Delta_{ia,\sigma}^2 + \omega_m^2}\,\frac{2\Delta_{jb,\sigma}}{\Delta_{jb,\sigma}^2 + \omega_m^2}\,(ib\vert ja)^{\mathrm{lr}}_\sigma\!\left[B^{\mathrm{lr}\top}_\sigma M(i\omega_m) B^{\mathrm{lr}}_\sigma\right]_{ia,jb}.
$$

Both closed-shell and UKS `lr-dRPA + lr-AC-SOSEX` cancel 1-electron long-range self-correlation to machine precision (`0.000000000000 Ha` on H atom; $<10^{-11}\ \mathrm{Ha}$ on stretched $\mathrm{H}_2^+$).

#### Exact Canonical OS+SS RI-MP2 (Modes 7 & 8), $\kappa$-Regularization, and Decoupled Correlation Fits

In `src/operators/gto_rpa.cu`, `ri_drpa` and `ri_drpa_uks` expose nine `xring_mode` paths (`0`..`8`):

- **Modes `0`–`4` (legacy v3):** `0` = dRPA + free frequency-domain `ec_os_mp2` $= -\frac{1}{8\pi}\sum_m w_m \mathrm{Tr}[\Pi(i\omega_m)^2]$; `1`/`2` = dRPA + AC-SOSEX/AXK; `3` = frequency OS-MP2; `4` = active-gap Laplace OS-MP2 (Jung et al., 2004) or two-panel signed-weight $\kappa$-Laplace OS-MP2 (Lee & Head-Gordon, 2018).
- **Modes `5`–`6` (legacy `TenXC.screened`, $t = 0.75$):** Screened LR-dRPA $t^{-2} E_c^{\mathrm{lr\text{-}dRPA}}(t\Pi)$ and pure $\mathrm{erfc}$ repricing $E_c^{\mathrm{pure\text{-}sr}} = \frac{t-1}{2} E_c^{\mathrm{OS}}(\mathrm{erfc}) = -\frac{1}{8} E_c^{\mathrm{OS}}(\mathrm{erfc})$.
- **Mode `7` (`81ba3a6`, exact canonical OS+SS RI-MP2):** Computes exact canonical opposite-spin ($E_c^{\mathrm{OS}}$) and same-spin ($E_c^{\mathrm{SS}}$, Grimme, 2003) RI-MP2 directly on GPU with **zero quadrature error** (FP64, FP32, and chunked streaming paths, RKS and UKS), with optional exact Lee–Head-Gordon $\kappa$-regularization replacing $1/D \to (1 - e^{-\kappa D})^2 / D$ directly in the denominator (`omegas[0] = kappa >= 0`).
- **Mode `8` (`b989cc2`, fused LR-dRPA + canonical OS+SS RI-MP2):** Reuses a **single** $B^{\mathrm{lr}}_{P,ia}$ MO transform per spin channel to evaluate LR-dRPA (`ec_drpa`), canonical LR OS-MP2 (`ec_os_mp2`), and canonical LR SS-MP2 (`ec_xring`) in one call with asynchronous GPU block-reduction accumulators.

Using `sr_mp2_mode="sr_cross"` (default in `TenXC.v4`), short-range spin-component-scaled MP2 subtracts the long-range part from the full-Coulomb part:

$$
E_c^{\mathrm{sr\text{-}OS}} = c_{\mathrm{sr,os}}\!\left[E_c^{\mathrm{OS}}(\mathrm{full}) - E_c^{\mathrm{OS}}(\mathrm{lr})\right], \qquad
E_c^{\mathrm{sr\text{-}SS}} = c_{\mathrm{sr,ss}}\!\left[E_c^{\mathrm{SS}}(\mathrm{full}) - E_c^{\mathrm{SS}}(\mathrm{lr})\right].
$$

To eliminate auxiliary-basis incompleteness errors in MP2/dRPA without inflating SCF memory, `TenXC.v4` sets `auxbasis_corr="auto"`, which releases the SCF `fit_j`/`fit_lr` fits and grid buffers (`7cb9eb9`) before sequentially building decoupled correlation fits from `_RIFIT_MAP` (`9ec48e5`, Weigend et al., 1998; Hellweg et al., 2007; Rappoport & Furche, 2010):

- Standard valence bases: `def2-{svp,tzvp,tzvpp,qzvp,qzvpp}` $\to$ `def2-*-rifit`.
- Diffuse bases (for anions and weak interactions): `def2-{svpd,tzvpd,tzvppd,qzvppd}` $\to$ `def2-*-rifit`, and `def2-qzvpd` $\to$ `def2-qzvppd-rifit`.

#### Native GPU VV10 Nonlocal Dispersion (`GtoGrid::vv10`)

Commit `89e550f` added a native GPU VV10 nonlocal van der Waals correlation kernel (`DensityFit.vv10(dm=..., b=..., c=...)`, Vydrov & Van Voorhis, 2010) evaluated on a dedicated coarse NLC Becke grid (`vv10_grid_level=1`), matching PySCF `nr_nlc_vxc` to $<10^{-8}\ \mathrm{Ha}$ in energy and $<5\times 10^{-7}$ in $V_{\mathrm{nl}}$ (central FD $<10^{-9}$, `tests/test_tenxc_v4.py`). Because `TenXC.v4`'s `lr-dRPA` already recovers 100% of the asymptotic $C_6$ dispersion on $\mathrm{Ar}_2$ (`loupdft/tenxc.py`), `TenXC.v4` locks **`vv10_scale=0.0`** (overrideable via `vv10_scale` if desired).

### Locked `TenXC.v4` Preset vs. Legacy `TenXC.screened` ($t = 0.75$)

| Property | **`TenXC.v4(mol)`** *(locked default preset)* | `TenXC.screened(mol)` *(legacy opt-in, $t=0.75$)* |
| :--- | :--- | :--- |
| **Electronic states** | Closed-shell RKS, open-shell UKS, ROKS, 1-electron, 3d-TM | Closed-shell only (`spin == 0`, $N_e \ge 2$) |
| **Short-range XC** | `sr_x="r2scan_ityh"`, `sr_corr="drpa"` *(opt-in `"sr_pbe"`)*, $\mu = 0.42$ | `sr_x="r2scan"` (HJS ratio), `sr_corr="drpa"`, $\mu = 0.42$ |
| **SCF / target HF fractions** | $a_{\mathrm{lr,scf}} = 1.0$, $a_{\mathrm{sr,scf}} = a_{\mathrm{sr}} = 0.5$, $c_{\mathrm{sr}} = 0.5$ | $a_{\mathrm{lr,scf}} = 1.0$, $a_{\mathrm{sr,scf}} = 0.0$, $a_{\mathrm{sr}} = 0.5$, $c_{\mathrm{sr}} = 0.5$ |
| **Post-SCF correlation** | Fused LR-dRPA ($N_\omega = 20$) + exact canonical SR-OS (`0.50`) & SR-SS (`0.25`) MP2 (`mp2_exact=True`, opt-in `kappa`, `xring`, `vv10_scale=0.0`) | Screened LR-dRPA ($t = 0.75$, $N_\omega = 20$) + Laplace SR-OS (`0.50`, $N_\tau = 10$) + `e_c_ueg` + `e_c_pure_sr` ($-\frac{1}{8}\mathrm{OS}(\mathrm{erfc})$) |
| **LR auxiliary reduction** | Smooth spectral compression `lr_compress=1e-6`, `lr_prune=0.0` | Discontinuous pivoted-Cholesky shell pruning `lr_prune=1e-6` |
| **Correlation auxbasis** | `auxbasis_corr="auto"` (`def2-*[d]-rifit` via `_RIFIT_MAP`) | Shared `def2-universal-jkfit` (rejects `auto_etb`) |
| **SCF acceleration & guards** | `coarse_grid_level=0`, `single_switch=3e-5`, auto 3d-TM warm-start + stability + CIAH Newton | `coarse_grid_level=0`, `single_switch=0.01`, DIIS only |
| **Solvation / Embedding / NMR** | Full `solvent`, `embedding`, analytic GPU correlated GIAO NMR & UKS pNMR | Gas-phase energy only |
| **Multi-GPU `response_gpus`** | Unsupported (`mp2_exact=True`) | Supported ($\le 10$ ranks) |

*Legacy `TenXC.screened` energy formula:* Adds $E_c^{\mathrm{lr\text{-}dRPA}}(t) = t^{-2} E_c^{\mathrm{lr\text{-}dRPA}}(t\Pi)$, $E_c^{\mathrm{pure\text{-}sr}} = -\frac{1}{8} E_c^{\mathrm{OS}}(\mathrm{erfc})$, and the fitted LR UEG grid shift $E_c^{\mathrm{UEG}}(t) = \int \rho[\varepsilon_c^{\mathrm{lr,UEG}}(r_s,\mu) - \varepsilon_c^{\mathrm{lr,UEG}}(t r_s, \mu/t)]\,d^3r$. Because `TenXC.screened` failed its preregistered 11-reaction fresh chemistry gate (see [Legacy v3 Phase 2 & Screened Gate](#legacy-v3-phase-2-validation-screened-gate-and-historical-screens)), it remains strictly opt-in and superseded by `TenXC.v4`.

### End-to-End Molecular Evaluation Pipeline

```mermaid
flowchart TD
    IN["Input: Mole, mu > 0\nTenXC.v4 or custom TenXC"] --> FIT["SCF Fits (GPU 0)\nFull 1/r + LR erf(mu r)/r\nOptional solvent / embedding"]
    FIT --> WS{"d/f-block metal or\nwarm_start=semilocal?"}
    WS -->|"Yes"| SEMI["Coarse Fermi-Smeared PBE\n+ ROKS pre-cond (UKS)\nor variational guard (RKS)"]
    WS -->|"No"| MINAO["MINAO Initial Guess"]
    SEMI --> SCF["Tier-1 RKS / UKS / ROKS SCF\nStacked mGGA XC + FP32->FP64\nDIIS -> CIAH Newton fallback"]
    MINAO --> SCF
    SCF --> STAB{"stability_check\nactive?"}
    STAB -->|"Yes"| HESS["GPU Orbital-Hessian Davidson\nCoarse grid + FP32 tangent K\nFollow negative modes (Newton)"]
    STAB -->|"No"| TGT["Tier-2 Target + Semicanonical rSE\n(+ optional GPU VV10)"]
    HESS --> TGT
    TGT --> CFIT{"auxbasis_corr\nset?"}
    CFIT -->|"Yes (v4 default)"| FREE["Release SCF fits\nBuild decoupled RI-fit\nLR (compressed) -> Full"]
    CFIT -->|"No"| REUSE["Reuse SCF fit_lr / fit_j"]
    FREE --> CORR["GPU Fifth-Rung Correlation\nMode 8 fused LR-dRPA + OS/SS MP2\nor UKS/RKS AC-SOSEX / AXK"]
    REUSE --> CORR
    CORR --> SUM["Total Energy e_tot\nOptional correlated GIAO NMR\nor UKS hyperfine / Curie pNMR"]
```

### Molecular GPU Algorithms: Warm-Start, Stability/Newton, Stacked mGGA XC, and Auxiliary Reduction

1. **Range-separated Rys integrals, host Rys reuse, and shell-pair grouping:** Three- and two-center Coulomb integrals (`src/numerics/gto_coulomb.cu`) implement the exact Gill–Adamson (1996) / Ahlrichs (2006) modification ($\theta = \mu^2/(\rho + \mu^2)$, roots scaled by $\theta$, prefactor $\sqrt{\theta}$; two-pass $1/r - \mathrm{erf}/r$ for $\omega < 0$, matching PySCF to $<10^{-11}$ relative). The immutable host Rys table (`rys_table()`) is initialized once per process, and surviving shell pairs are sorted by $(l_a+l_b, l_a, n_{\mathrm{prim},a}, n_{\mathrm{prim},b})$ to eliminate warp divergence.
2. **3d-TM semilocal warm-start (`a5f5814`, `89e550f`, `9ec48e5`):** When `warm_start="auto"` detects a d- or f-block metal (or `warm_start="semilocal"`), `TenXC` runs an 18-step coarse-grid Fermi-smeared ($\sigma = 0.02 \to 0.005 \to 0\ \mathrm{Ha}$) PBE warm-start before turning on exact exchange. For closed-shell molecules, a variational PBE energy guard rejects coarse-grid oscillations on ill-conditioned bases (such as `Fe(CO)5/pcSseg-2`). For open-shell d/f-block UKS, it runs up to 20 coarse-grid Guest–Saunders ROKS pre-conditioning steps (`grad < 5e-3`) to lock the crystal-field $t_{2g}/e_g$ occupation before releasing unconstrained $\alpha/\beta$ spin.
3. **CIAH second-order Newton-SCF & GPU orbital-Hessian stability (`3396332`, `a5f5814`, `1948a2f`, `b080b54`, `b989cc2`, `9ec48e5`):**
   - `scf_solver="auto"` automatically escalates non-converged DIIS runs (`max_cycle > 1`) to GPU-backed PySCF CIAH/SOSCF Newton (`_configure_newton`, enforcing both `conv_tol` and TenXC's $L_\infty/L_2$ orbital-gradient contract).
   - `check_stability()` runs GPU Davidson internal orbital-Hessian stability analysis (Seeger & Pople, 1977; Bauernschmitt & Ahlrichs, 1996) on `coarse_grids` with FP32 linear exchange (`k_single_response=True`) and **exact occupied–virtual tangent factorization** ($d_1 = u c^\top + c u^\top$ with $u = d_1 S c$, cutting exchange columns $2\times$–$4\times$ and evaluating rank-$n_{\mathrm{occ}}$ central-FD XC factors $c \pm \varepsilon u$ with $O(\varepsilon^2)$ cancellation—`6×` faster stability checks), then follows any negative Hessian mode to convergence in exact fine-grid FP64 CIAH Newton (up to `max_stability_follow=5`).
   - Arena hygiene (`9ec48e5`): `gpu_response` never toggles `fit_j.set_grid` inside Newton micro-iterations (eliminating permanent bump-arena leaking grid toggles that caused GPU OOM on `Fe(CO)5/pcSseg-2`, `nao=433`, `grid_level=4`, `single_switch=None`), `veff_from_dm` reuses consistent attached `(mo_coeff, mo_occ)` tags at exact occupied rank, `_get_k_factors_chunked` caps single-call K scratch at `128 MiB`, and `_can_use_k_right` caps permanent device $B_P Y$ right-caches at `256 MiB` (excluding `work_host`/`direct` fits).
4. **Dual-spin stacked mGGA XC GEMMs, incremental UKS/RKS XC/K, and shifted-DIIS handoff (`837fbbe`, `b989cc2`, `d09b1f7`):**
   - In `GtoGrid::vxc_uks` (gated on meta-GGAs so legacy LDA/PBE UKS stays bit-identical), both spin channels (`na x 2*na`) and all three gradient axes (`3*n`) are stacked into single GEMM calls (and `3*n` $\tau$ GEMM is stacked in FP64 `GtoGrid::vxc`), cutting Ozaki-I A-slicing from 8 to 2 calls/chunk (`uks_f64: 567.8 -> 401.6 ms`, **`1.41×`**, `0.00e+00 Ha` diff).
   - Both closed-shell and UKS SCF support early FP32 fine-grid iterations (`single_switch`), polar-aligned incremental FP32 XC (mode 3) and K (`_kref`/`_kref_j`/`_kref_uks`, armed when `errn > 2e-4`), a **shifted-DIIS** subspace carry-over across the FP32$\to$FP64 transition (finishing exact FP64 polish in 2–3 cycles), and reuse of exact final converged Fock parts without a redundant post-convergence evaluation.
   - In full mode-0 FP64 meta-GGA evaluation on weak-FP64 GPUs (`fp64_ratio >= 16`) with Ozaki off, `tau_product` fuses the three Cartesian $\tau$ products into a deterministic split-K symmetric lower-triangle FP64 kernel (`-10.62%` alanine wall time, zero peak VRAM increase).
5. **Long-range auxiliary reduction (`lr_compress` vs. `lr_prune`), active-gap quadratures, and mixed-precision RPA:**
   - **Spectral auxiliary compression (`lr_compress=1e-6`, `TenXC.v4` default):** Truncates eigenmodes of $M^{\mathrm{lr}}_{PQ}$ below $\max(\text{compress}, \text{lindep})$, compressing $N_{\mathrm{aux}}^{\mathrm{lr}}$ by 40–42% (caffeine $1242 \to 722$, `ala4` $1989 \to 1193$) smoothly in nuclear coordinates with $<5\times 10^{-6}\ \mathrm{Ha}$ `lr-dRPA` error, and is supported in both `giao_jk` and `giao_mo_tensor`.
   - **Pivoted-Cholesky shell pruning (`lr_prune=1e-6`, legacy `TenXC.screened`):** Shrinks `auxmol_lr` before 3c integration (alanine $582 \to 429$), but is discontinuous in geometry when pivots enter/leave.
   - **Active-gap elliptic & spectral Laplace quadratures:** Construct frequency nodes ($N_\omega = 20$ in `v4`/`screened`, default `24`) and Laplace nodes ($N_\tau = 10$) directly from the active excitation bounds $[a, b] = [\varepsilon_{\mathrm{LUMO}} - \varepsilon_{\mathrm{HOMO,act}},\; \varepsilon_{\max} - \varepsilon_{\min,\mathrm{act}}]$ with no gap floor.
   - **Precision & streaming:** `rpa_f32=True` forms $B_{P,ia}$ and $\Pi = W W^\top$ in FP32 while keeping Cholesky, $\ln\det(I+\Pi)$, and scalar reductions in FP64. FP64 mode automatically uses Ozaki INT8$\to$FP64 emulation (`LOUPDFT_OZAKI=1`) on weak-FP64 CUDA GPUs (`fp64_ratio >= 16`; customizable via `rpa_ozaki_slices=2..9`). Single-GPU runs with `response_gpus=None` automatically fall back to occupied-chunked streaming when $B_{P,ia}$ exceeds the arena.

### Multi-GPU Response Partitioning and Placement

`TenXC`, `TenXC.screened`, and `DensityFit.ri_drpa` accept an optional keyword-only `response_gpus` argument (count, comma-separated string `"0,1"`, or ordinal list `[0, 1]`, parsed by `loupdft.gto_mgpu.parse_gpus`). See also [Multi-GPU & ROCm/HIP](guide/multi-gpu-and-rocm.md).

- **Contract:** Omitting `response_gpus` keeps current-device TenXC and automatic streaming fallback. Passing `response_gpus` keeps SCF and all dense fits on `response_gpus[0]`, builds $B_{P,ia}$ once per leg on the root GPU, copies $B_{P,ia}$ to distinct cards via `gpuMemcpyPeerAsync` (sharing directly for colocated ranks), and splits contiguous quadrature-node intervals across host threads (`RankThreads`) with only an 8-byte scalar reduction per rank (**no NCCL/RCCL required**). Ozaki policy is evaluated per worker device.
- **Explicit limits & fail-fast checks:**
  - **Excluded modes:** Unsupported with exchange rings (`xring != "none"`) and **unsupported with canonical OS+SS MP2 (`mp2_exact=True`, including `TenXC.v4`)**—explicitly raises `ValueError`. Multi-rank runs ($G > 1$) also reject custom `rpa_ozaki_slices` and `LOUPDFT_GTO_GEMM_EMU`.
  - **In-core & rank bounds:** Requires in-core $B_{P,ia}$ on every card (conservative preflight reserving $\max(1\ \mathrm{GiB}, 10\%\ \text{VRAM})$) and at least one quadrature node per rank in every active leg ($1 \le G \le \min(1024, N_{\mathrm{nodes}})$, so $G \le 10$ for `TenXC.screened`).
  - **Diagnostics (`tx.response_layout`):** Reports per-leg `backend` (`"single"`, `"shared"`, `"peer"`), `devices`, `mode`, `precision`, `wall_s`, `max_compute_s`, `root_s`, and per-rank `ranks`.
  - **Current verification scope:** Verified for partitioning and host reduction on colocated ranks (e.g. `response_gpus="0,0"` in `tests/test_nmr_mgga_tenxc.py` matching single-GPU to $<10^{-10}\ \mathrm{Ha}$, and 3 colocated ranks on RTX A4000 `38a13c0` within $1.39\times 10^{-17}\ \mathrm{Ha}$ FP32 / $3.47\times 10^{-18}\ \mathrm{Ha}$ FP64). Distinct-card TenXC response scaling has not yet been benchmarked on `main`.

---

## Periodic TenXC v5 (`System.tenxc_v5`)

LoupDFT's plane-wave engine (`loupdft/system.py`, `src/api/periodic_tenxc_v4.cu`, `src/operators/periodic_exchange.cu`, `src/derived/periodic_rpa_gspace.cu`, `src/operators/periodic_rvv10.cu`) implements a complete GPU periodic fifth-rung stack on top of a converged norm-conserving `System.scf()` state:

| Method on `System` | Purpose |
| :--- | :--- |
| `s.exx(omega=0.42)` | Frozen valence exact exchange (`e_x`, `e_x_lr`, `e_x_sr`, zero-mode weights `chi*`, `gap`) on a converged spin-paired insulator. |
| `s.tenxc_base()` | Frozen periodic $\mathrm{r}^2\mathrm{SCAN}$ base-energy diagnostic at $\omega = 0.42$ (unscaled semilocal SR terms + `e_base`). |
| `s.tenxc(...)` | Legacy restricted spin-paired insulating periodic TenXC (`src/derived/periodic_response.cu` plasmon transition-Gram correlation). |
| `s.rvv10(b=10.0, c=0.0093)` | Standalone periodic $O(N\log N)$ `rVV10` nonlocal van der Waals correlation energy (Ha/cell) on the converged valence density. |
| `s.tenxc_v4(...)` | General periodic TenXC engine supporting `orbital_space` (`"pw"`, `"bands"`, `"frozen"`), `nspin=1, 2`, smearing, NLCC, ITYH SR-$\mathrm{r}^2\mathrm{SCAN}$, `sr_c` (`"r2scan_drpa"` or `"pbe_drpa"`), DDH screening (`a_lr_scf="ddh"` or `"ddh_global"`), `ddh_init_alpha` / `ddh_escape_false_metal`, G-space LR-dRPA with $\mathbf{q}\to\mathbf{0}$ head/wings & Drude response, `rVV10`, and `include_exx_quadrupole`. |
| **`s.tenxc_v5(...)`** *(blessed preset)* | Zero-parameter Periodic TenXC v5 wrapper over `tenxc_v4`: `orbital_space="bands"`, `omega=0.25`, `sr_x="r2scan_ityh"`, **`sr_c="r2scan_drpa"`** (promoted default in `8063c1a`), `a_lr_scf="ddh"`, `a_sr_scf=a_sr=0.0`, `c_sr_c=1.0`, `vtau_floor=-0.9`, `vv10_scale=0.0`, `nomega=24`, `pcut_sigma=9.0`, `ddh_max_iter=3`, `include_head_wings=True`, `include_exx_velocity=True`, `include_exx_quadrupole=True`. |

### Orbital Spaces, Rank-Revealing ACE, and PW Occupied-Subspace Pulay DIIS

`System.tenxc_v4()` / `System.tenxc_v5()` support three Tier-1 orbital spaces (leaving the parent `System` SCF state untouched):

- **`orbital_space="bands"` (Mode 1, `tenxc_v5` default):** Solves self-consistent GKS/DDH equations inside the fixed retained parent band span $\psi = Q U$ via Pulay DIIS on the parent-basis Fock matrix $F_Q = Y U^\dagger$ and weighted commutator $[F_Q, P_Q]$. When `a_sr_scf == 0` and `omega > 0`, automatically activates `LrBandExchange` (zero 3D FFTs per GKS iteration).
- **`orbital_space="pw"` (Mode 0, full plane-wave GKS):** Solves the full plane-wave GKS/DDH problem using Adaptively Compressed Exchange (**ACE**, Lin, 2016) inside `Lobpcg<double>`. When high virtual bands fall into the nullspace of $K_{\mathrm{LR}}$ and Cholesky ACE (`potrf_batched`) fails, it seamlessly falls back to **rank-revealing eigendecomposed ACE** (`heev_batched`, keeping modes $\lambda > 10^{-12}\max(1,\lambda_{\max})$; verified up to `nbands=48` on Si). For insulators, Mode 0 applies **Hu–Lin–Yang (2017) gauge-fixed occupied-subspace Pulay DIIS** with a strict uphill-energy backtracking guard to eliminate semilocal charge sloshing on polarizable ionic oxides such as MgO.
- **`orbital_space="frozen"` (Mode 2):** Evaluates the universal 100% LR-EXX target energy, `rSE` singles, G-space `lr-dRPA`, and `chi_quad` directly on the parent orbitals with zero GKS iterations.

All three modes support collinear spin (`nspin=1, 2`), metallic smearing (Fermi–Dirac, Gaussian, Methfessel–Paxton, Marzari–Vanderbilt), NLCC (`rho_core`/`tau_core`), and a coercive `vtau_floor=-0.9` lower bound on $v_\tau(\mathbf{r})$ for 3d-TM stability.

### Self-Consistent DDH Screening and False-Metal Escape (`cf2b38b`, `ff49243`)

In periodic `System.tenxc_v5()`, setting `a_lr_scf="ddh"` determines the Tier-1 SCF long-range exact-exchange fraction without empirical parameters from the static macroscopic RPA dielectric constant $\varepsilon_\infty = \frac{1}{3}\mathrm{Tr}\,\boldsymbol{\varepsilon}_\infty(\mathbf{q}\to\mathbf{0}, \omega=0)$ (Skone, Govoni & Galli, 2014):

$$
\alpha_{\mathrm{LR}}^{\mathrm{DDH}} =
\begin{cases}
0, & \text{if } \sum_\alpha \omega_{p,\alpha}^2 \ge 10^{-4}\ \mathrm{Ha}^2 \text{ or } \varepsilon_\infty < 1 - 10^{-6}\quad\text{(metal)}, \\[4pt]
\mathrm{clip}\!\left(\varepsilon_\infty^{-1},\; 0.02,\; 1.0\right), & \text{otherwise}\quad\text{(insulator / semiconductor)},
\end{cases}
$$

iterated up to `ddh_max_iter=3` until $\lvert \alpha_{\mathrm{next}} - \alpha_{\mathrm{cur}}\rvert < 0.005$ (reusing cached optical velocity matrices `cached_vel` when converged to skip redundant velocity builds before the final dRPA step). Setting `a_lr_scf="ddh_global"` additionally sets $a_{\mathrm{sr,scf}} = \alpha_{\mathrm{LR}}^{\mathrm{DDH}}$. Regardless of $\alpha_{\mathrm{LR}}^{\mathrm{DDH}}$, the **Tier-2 target energy always uses exact 100% LR-EXX plus semicanonical/metallic `rSE` singles** (Ren et al., 2013; Klimeš et al., 2015), ensuring universal energy consistency across metal–insulator transitions and battery delithiation reactions (e.g. insulating `LiCoO2` $\to$ metallic `CoO2 + Li`).

!!! tip "Escaping false-metal semilocal parents (`ddh_init_alpha`, `ddh_escape_false_metal`)"
    For correlated Mott or charge-transfer 3d-TM oxides where the semilocal PBE or $\mathrm{r}^2\mathrm{SCAN}$ parent is a **false metal** (such as compressed PBE `NiO AFM-II` or cubic `LiMn2O4`), the `iter-0` dielectric probe sees $\sum_\alpha \omega_{p,\alpha}^2 \ge 10^{-4}$ and locks onto the metallic $\alpha = 0$ basin. Commit `ff49243` adds two clean controls:

    - **`ddh_init_alpha=0.20`** (any float in `[0, 1]`): Explicitly seeds DDH iteration 0 with $\alpha_0 = 0.20$ instead of probing the semilocal parent (reverting cleanly to the parent if the system remains metallic).
    - **`ddh_escape_false_metal=True`** (or shorthand `ddh_init_alpha=-2.0`): Whenever `iter-0` probes $\alpha = 0$ on an integer-electron spin-polarized or multi-species insulator candidate, runs a single `a_seed = 0.20` trial step and keeps it **only if** it opens a stable insulating gap ($\sum_\alpha \omega_{p,\alpha}^2 < 10^{-4}$), reverting genuine metals (`Fe`, `Ni`, `Li`, `Al`) cleanly to exact $\alpha = 0$ with zero trial overhead on odd-electron elemental metals (`Li`, `Al`).

### G-Space LR-dRPA, $\mathbf{q}\to\mathbf{0}$ Optical Head/Wings, Metallic Drude, Universal `chi_quad`, and rVV10

#### G-Space LR-dRPA with Exact $\mathbf{q}\to\mathbf{0}$ Head/Wings and Metallic Drude (`253b1f7`, `01e1293`, `4f4819a`, `cf2b38b`)

Rather than forming an $O((N_k n_{\mathrm{occ}} n_{\mathrm{virt}})^3)$ transition Gram matrix, `periodic_rpa_gspace` evaluates the symmetrized long-range polarizability $\tilde{\chi}_0^{\mathrm{LR}}(\mathbf{q}, i\omega)_{\mathbf{G},\mathbf{G}'}$ directly on the compact LR cutoff sphere $\lvert\mathbf{G}+\mathbf{q}\rvert \le \text{pcut\_sigma}\cdot\omega$ (typically 150–600 G-vectors independent of $N_{\mathrm{bands}}$ and $N_k$; dynamically frequency-chunked on large supercells/vacuum boxes, `d924155`), using Gauss–Legendre mapped imaginary frequencies (`nomega=24` in `tenxc_v5`, `28` in `tenxc_v4`) with balanced FP32 Hermitian `CGEMM` + batched FP64 Cholesky for the dynamic body and exact FP64 for the static dielectric matrix and $\mathbf{q}\to\mathbf{0}$ head/wings:

- **Full GKS velocity operator:** Evaluates $V_{nm}(\mathbf{k}, \alpha) = \langle u_{n\mathbf{k}} \vert \partial H_{\mathrm{GKS}} / \partial k_\alpha \vert u_{m\mathbf{k}}\rangle$ including (1) kinetic + meta-GGA $\frac{1}{2}\{1 + v_\tau(\mathbf{r}),\, k_\alpha + G_\alpha\}$, (2) nonlocal pseudopotential $(\partial B/\partial p_\alpha) D B^\dagger + \mathrm{h.c.}$, and (3) exact LR exchange commutator $i[K_{\mathrm{LR}}, r_\alpha]$ scaled by `a_lr_scf_used`.
- **Insulating $\mathbf{q}\to\mathbf{0}$ head & wings:** Integrates the macroscopic head and local-field wings over the 13 inversion-unique directions of the 26-point octahedral Lebedev rule (exact through $L=7$), yielding both `e_c_drpa_head_wings` and the static dielectric tensor diagonal `eps_inf` (`[eps_x, eps_y, eps_z]`).
- **Degenerate-manifold metallic Drude plasma frequency & Harl–Kresse metallic rule:** Uses exact `smearing_theta_derivative` ($-\partial f/\partial\varepsilon = g_s \theta'((\mu-\varepsilon)/w)/w$, `01e1293`) and a gauge-invariant degenerate-manifold threshold (`kDegTol = 1e-3 Ha`, Gajdoš et al., 2006) to compute `omega_p2` ($\omega_{p,\alpha}^2$ in $\mathrm{Ha}^2$) while excluding singular $1/\Delta$ intraband terms from the optical head. Following Harl & Kresse (*PRB* **81**, 115126, 2010, Sec. II.C), whenever $\sum_\alpha \omega_{p,\alpha}^2 \ge 10^{-4}\ \mathrm{Ha}^2$ (metals), `periodic_rpa_gspace` omits the unscreened $\mathbf{q}\to\mathbf{0}$ head/wings (`e_c_drpa_head_wings = 0.0`), eliminating both the $-1/\omega_{\min}$ Drude counterterm divergence (`4f4819a`) and coarse-mesh spikes on metals (`cf2b38b`).

#### Universal Complete-Basis $O(1/V_{\mathrm{super}})$ LR-EXX Quadrupole Correction (`chi_quad`)

To accelerate $\mathbf{k}$-mesh convergence of periodic LR-EXX (cutting `LiF` $2^3 \to 3^3$ drift by $>4\times$), `System.tenxc_v5()` computes the exact anisotropic Born–von Karman quadrupole tensor via absolutely convergent Ewald splitting (`exchange_quadrupole_zero_mode`, Carrier, Rohra & Görling, 2007; Spencer & Alavi, 2008; Sundararaman & Arias, 2013):

$$
\chi_{\mathrm{quad},ab}(\omega) = \frac{4}{3\sqrt{\pi}}\,\omega^3\,\delta_{ab}
- \frac{4\pi}{V_{\mathrm{super}}}\sum_{\mathbf{Q} \ne \mathbf{0}} \frac{Q_a Q_b}{Q^2}\,e^{-Q^2/(4\omega^2)},
\qquad
\Delta E_x^{\mathrm{LR,quad}} = \frac{1}{2}\sum_{a,b} \Omega_{ab}\,\chi_{\mathrm{quad},ab}(\omega),
$$

contracted with the gauge-invariant complete-basis quantum metric tensor $\Omega_{ab}$ (occupied-only Marzari–Vanderbilt / Resta cumulant for insulators and continuous 1-RDM projector spread for smeared/metallic systems; Marzari & Vanderbilt, 1997; Resta, 1998). Always returned as `e_x_lr_quad` and added to `e_x_lr`/`e_base`/`e_tot` when `include_exx_quadrupole=True` (`tenxc_v5` default).

#### Periodic $O(N\log N)$ `rVV10` (`src/operators/periodic_rvv10.cu`)

Evaluates the exact periodic rVV10 nonlocal correlation energy (Sabatini, Gorni & de Gironcoli, 2013) in $O(N\log N)$ on the fine density FFT grid via cubic-spline interpolation in $q_0 = \omega_0/\kappa$ and the exact analytical 3D Fourier transform of $\Phi_{\mathrm{rVV10}}$ (verified against 1D Hankel quadrature to $<10^{-10}$). Reported as `e_c_rvv10` and weighted by `vv10_scale` (`0.0` default in `tenxc_v5`).

### Periodic GPU Architecture: G-Space Parseval Trilogy and Stacked Ozaki (`8ac1fc3`..`e2ae765`)

Three major bottlenecks in early periodic TenXC v5 (`cf2b38b`) were dominated by $O(N_{\mathrm{spin}} N_k^2 N_{\mathrm{occ}} N_b)$ pruned 3D FFTs for extracting a tiny set of active LR Fourier modes ($\sim 10$–$120$ G-vectors per $\mathbf{k}$-pair). Commits `8ac1fc3`, `ab20d89`, `94ec51a`, `2856bbd`, and `e2ae765` replaced all three FFT loops using **Parseval's identity directly in plane-wave G-space**, combined with GPU-resident 3D Miller lookup tables and single-call stacked INT8 Tensor-Core Ozaki complex GEMMs:

```mermaid
flowchart TD
    PAR["Converged Parent SCF\npsi (Q), eps, occ, v_tau"] --> LUT["GPU 3D Miller LUTs\nUploaded once per call\nZero host shift loops"]
    LUT --> LRB["Stage 1: LrBandExchange\nMode 1 Q-basis tensor T_ab(ka,kb;g)\npcut = 10.5*omega, 65% arena cap"]
    LRB --> GKS["Self-Consistent DDH-GKS Loop\nBatched ZGEMM K_Q (~1-2 ms/iter)\nZero 3D FFTs in Mode 1"]
    GKS --> VEL["Stage 2: G-Space EXX Velocity\ni[K_LR, r] via Parseval GEMM\npcut_vel = min(pcut, 6.5*omega)"]
    VEL --> PROBE{"DDH alpha\nconverged?"}
    PROBE -->|"No (max 3)"| GKS
    PROBE -->|"Yes (reuse vel)"| RPA["Stage 3: G-Space RPA Body\nParseval M_tile (c32 dyn / c64 stat)\n+ exact q->0 head/wings & Drude"]
    RPA --> FINAL["Universal Target + rSE + chi_quad\n+ optional rVV10 -> e_tot"]
```

- **Stage 1 — `LrBandExchange` (`8ac1fc3`, `e2ae765`; toggle `LOUPDFT_TENXC_LR_TENSOR=0`):** Exploits the fixed Mode-1 span $\psi = Q U$ and Gaussian LR decay ($\lvert\mathbf{G}+\mathbf{q}\rvert \le 10.5\omega$, $e^{-10.5^2/4} = 1.07\times 10^{-12}$) to precompute $T_{ab}(\mathbf{k}_a, \mathbf{k}_b; g) = \sqrt{v_{\mathrm{LR}}(\mathbf{G}_g + \mathbf{k}_b - \mathbf{k}_a)/\Omega}\sum_{\mathbf{G}} c_{\mathbf{k}_a,a}^*(\mathbf{G})\,c_{\mathbf{k}_b,b}(\mathbf{G}+\mathbf{G}_g)$ once via G-space batched GEMMs. Subsequent GKS/DDH iterations evaluate exact full $N_b\times N_b$ $K_Q$ and $E_x^{\mathrm{LR}}$ in ~1–2 ms ($<10^{-10}\ \mathrm{Ha}$ parity vs. `add_exchange_occ`). Raising the `gscope` arena cap from 45% to **65%** with dynamic `chunk_g` (`e2ae765`) keeps 28-atom `Pnma` `LiMnPO4` (`nspin=2`, `nbands=136`) on `LrBandExchange` rather than falling back to FFTs (`>25 min -> 217.2 s`).
- **Stage 2 — G-space Parseval EXX velocity (`ab20d89`; toggle `LOUPDFT_TENXC_GSPACE_VEL=0`):** Evaluates $i[K_{\mathrm{LR}}, \mathbf{r}]$ inside `pcut_vel = min(pcut, 6.5*omega)` (~10–25 G-vectors per $\mathbf{k}$-pair) via G-space gather + batched ZGEMMs ($<10^{-11}$ parity in `eps_inf` and `e_c_drpa_head_wings`).
- **Stage 3 — G-space Parseval RPA `M_tile` body (`94ec51a`; toggle `LOUPDFT_TENXC_GSPACE_RPA=0`):** Eliminates the real-space orbital cache and slab-FFT loop in `periodic_rpa_gspace` ($<10^{-10}$ static, $<10^{-6}\ \mathrm{Ha}$ dynamic parity).
- **GPU-side 3D Miller LUT + single-call stacked Ozaki complex GEMM (`2856bbd`):** Uploads flattened 3D Miller tables once to device and accelerates complex $A^H B$ projections on weak-FP64 GPUs via a single real 56-bit INT8 Tensor-Core Ozaki `gemm_f64` on $[A, iA]^\top B$ (slicing $B$ once while doubling $M = 2 N_b$, $<10^{-10}\ \mathrm{Ha}$ SCF and $<10^{-14}\ \mathrm{eV}$ gap parity vs. `LOUPDFT_OZAKI=0`).

### Periodic `System.tenxc_v5()` / `System.tenxc_v4()` API Reference

Verified against `loupdft/system.py`:

| Parameter | `tenxc_v4` Default | `tenxc_v5` Default | Description |
| :--- | :--- | :--- | :--- |
| `orbital_space` | `"pw"` | `"bands"` | `"pw"` (full PW GKS + rank-revealing ACE + PW Pulay), `"bands"` (band-space GKS + `LrBandExchange`), or `"frozen"`. |
| `omega` | `0.42` | `0.25` | Range-separation parameter $\mu$ in $\mathrm{Bohr}^{-1}$ ($\omega > 0$). |
| `sr_x` | `"r2scan_ityh"` | `"r2scan_ityh"` | Short-range exchange: `"r2scan_ityh"` (exact-constraint ITYH) or `"r2scan"` (legacy HJS ratio). |
| `sr_c` | `"r2scan_drpa"` | `"r2scan_drpa"` | Short-range correlation: `"r2scan_drpa"` (promoted default, `8063c1a`) or `"pbe_drpa"`. |
| `a_lr_scf` | `1.0` | `"ddh"` | Float in `[0, 1]`, `"ddh"` (auto $1/\varepsilon_\infty$, `0` for metals), or `"ddh_global"` ($a_{\mathrm{sr,scf}} = a_{\mathrm{lr,scf}} = 1/\varepsilon_\infty$). |
| `a_sr_scf` / `a_sr` | `0.0` / `0.0` | `0.0` / `0.0` | SCF and target short-range exact-exchange fractions. |
| `c_sr_c` | `1.0` | `1.0` | Weight on complementary semilocal short-range correlation. |
| `vtau_floor` | `-0.9` | `-0.9` | Coercive lower bound on meta-GGA $v_\tau(\mathbf{r})$ for 3d-TM stability. |
| `ncore` | `0` | `0` | Lowest pseudopotential bands frozen per $(\text{spin}, \mathbf{k})$ in `lr-dRPA` only. |
| `max_iter` / `etol` / `gtol` | `60` / `1e-8` / `1e-6` | `45` / `1e-7` / `1e-5` | GKS iteration cap, energy tolerance (Ha/cell), and commutator/PW residual tolerance (Ha). |
| `nomega` / `pcut_sigma` | `28` / `9.0` | `24` / `9.0` | Imaginary-frequency Gauss–Legendre nodes (`4..128`) and LR G-sphere cutoff in units of $\omega$. |
| `ddh_max_iter` | `3` | `3` | Maximum self-consistent DDH outer iterations. |
| `ddh_init_alpha` | `-1.0` | `-1.0` | `< 0`: probe parent; `[0, 1]`: explicit iter-0 DDH seed (e.g. `0.20`); `<= -1.5`: shorthand for `ddh_escape_false_metal=True`. |
| `ddh_escape_false_metal` | `False` | `False` | Trial `0.20` DDH seed when iter-0 probes `0.0` on integer-electron spin-polarized or multi-species candidates; reverts real metals to `0.0`. |
| `include_head_wings` | `True` | `True` | Include exact $\mathbf{q}\to\mathbf{0}$ optical head/wings (insulators) and Drude plasma frequency diagnostics. |
| `include_exx_velocity` | `True` | `True` | Include $i[K_{\mathrm{LR}}, \mathbf{r}]$ exchange commutator in the GKS velocity operator. |
| `include_exx_quadrupole` | `False` | `True` | Add analytical anisotropic $O(1/V_{\mathrm{super}})$ LR-EXX quadrupole shift `e_x_lr_quad` to `e_x_lr`, `e_base`, and `e_tot`. |
| `vv10_scale` / `vv10_b` / `vv10_c` | `0.0` / `10.0` / `0.0093` | `0.0` / `10.0` / `0.0093` | Post-SCF $O(N\log N)$ `rVV10` scaling weight and kernel parameters. |

**Returned dictionary keys (Ha/cell unless noted):** `e_one`, `e_hartree`, `e_ewald`, `e_x_lr`, `e_x_sr`, `e_x_sr_semilocal`, `e_c_sr_semilocal`, `e_scf`, `e_base`, `e_c_rse`, `e_c_drpa_body`, `e_c_drpa_head_wings`, `e_c_drpa`, `e_c_rvv10`, `e_smearing`, `e_tot`, `gap` (Ha), `last_de`, `residual`, `eps_inf` (`[x, y, z]` plus `eps_inf_{x,y,z}`), `omega_p2` (`[x, y, z]` in $\mathrm{Ha}^2$ plus `omega_p2_{x,y,z}`), `a_lr_scf_used`, `e_x_lr_quad`, `iterations`, `nk`, `nbands`, `nspin`, `ncore`, `nq`, `ng_lr_max`, `nomega`, `orbital_space`, `sr_x`, `sr_c`, and `converged`.

---

## Correlated GIAO-TenXC NMR and Open-Shell UKS pNMR / Hyperfine

For a comprehensive guide to all LoupDFT NMR workflows (including crystal GIPAW, PBE0 / `c-r2SCAN0` GIAO, and multi-GPU CPHF), see [NMR Shielding (GIPAW & GIAO)](guide/nmr.md). Below is the concise formulation, GPU kernel design, and verified accuracy/speedup summary specific to **analytic correlated GIAO-TenXC NMR** (`loupdft/tenxc_nmr.py`, `loupdft/tenxc_nmr_uks.py`).

### Analytic Correlated GIAO Formulation and Native CUDA Kernels (`1ecdb91`, `f0ab5a2`)

In `loupdft/tenxc_nmr.py` (invoked via `tx.giao_shielding(correlated=True)` or `shielding(..., xc="tenxc"|"tenxc-full", device="native")`), LoupDFT evaluates the **exact analytic second derivative** of the full TenXC energy

$$
E_{\mathrm{tot}}(\mathbf{B}, \mathbf{m}_N) = E_{\mathrm{GKS}}(\mathbf{B}, \mathbf{m}_N) + E_c^{\mathrm{lr\text{-}dRPA}}(\mathbf{B}, \mathbf{m}_N)
+ c_{\mathrm{sr,os}}\!\left[E_{\mathrm{OS}}^{\mathrm{full}} - E_{\mathrm{OS}}^{\mathrm{lr}}\right]
+ c_{\mathrm{sr,ss}}\!\left[E_{\mathrm{SS}}^{\mathrm{full}} - E_{\mathrm{SS}}^{\mathrm{lr}}\right]
$$

using the **non-canonical symmetric-gauge complex Lagrangian** (Gauss, 1993; Loibl & Schütz, 2012; Burow et al., 2014; Stoychev, Auer & Neese, 2018):

1. **GKS magnetic CPHF:** Solves the first-order GKS magnetic response with range-separated exchange ($a_{\mathrm{sr}} K_{\mathrm{full}} + (1 - a_{\mathrm{sr}}) K_{\mathrm{lr}}$) and `vxc_giao` to obtain $D_{\mathrm{GKS}}^{(1),x}$, first-order orbitals $C^{(1),x}$ (symmetric gauge in active–active and virtual–virtual blocks, canonical core–active block), and perturbed MO Fock matrices $\mathcal{F}^{(1),x}$.
2. **Post-SCF correlation densities & 3-index $\Gamma$:** Evaluates 0th- and 1st-order unrelaxed correlation densities ($P^{(0)}_{oo}, P^{(0)}_{vv}, P^{(1)}_{oo}, P^{(1)}_{vv}$) and 3-index amplitude intermediates ($\Gamma^{(0)}, \Gamma^{(1)}$) for both LR-dRPA (pure-real BLAS/CUDA frequency integration of $W_c^{(0)} = (I+\Pi^{(0)})^{-1} - I$ and $W_c^{(1),x} = -M_0 \Pi^{(1),x} M_0$) and canonical SCS-RI-MP2 (complex Hylleraas functional on sequential decoupled `auxbasis_corr` fits).
3. **Real Z-vector (0th-order orbital relaxation):** Solves the real CPKS/Z-vector equation for $Z^{(0)}_{ai}$ (including core–active $Z^{(0)}_{ic}$), yielding the relaxed correlated 1-RDM $D_{\mathrm{corr}}^{(0)}$ (using mixed-precision PCG with exact FP64 outer residual refinement under `LOUPDFT_CPHF_F32=1`).
4. **Magnetic imaginary Z-vector (1st-order orbital relaxation):** Incorporates explicit GIAO derivatives $J^{(1)}[D_{\mathrm{corr}}^{(0)}]$, $K^{(1)}[D_{\mathrm{corr}}^{(0)}]$, and $\frac{\partial V_{xc}^{(1)}}{\partial D}[D_{\mathrm{corr}}^{(0)}]$ (essential for exact gauge-origin invariance) and solves for $Z^{(1),x}_{ai}$ via the same magnetic CPHF operator to obtain $D_{\mathrm{corr}}^{(1),x}$.
5. **Nuclear shielding assembly:** Contracts $(D_0 + D_{\mathrm{corr}}^{(0)})$ and $(D_{\mathrm{GKS}}^{(1)} + D_{\mathrm{corr}}^{(1)})$ against nuclear diamagnetic and paramagnetic operators via GPU `fit_j.giao_nuclei` (`620f458`; CPU `_atom_terms` fallback), returning total, GKS, and correlation parts.

Commit `f0ab5a2` moved every hot stage onto native CUDA/HIP kernels (enabled by default; disable with `LOUPDFT_NMR_GPU_CORR=0` for pure-NumPy reference parity):

- **`drpa_nmr_response` (`src/operators/gto_rpa_nmr.cu`):** Pure-real FP64 GPU RI-dRPA response eliminating 11/28 $P\times P\times OV$ products per frequency via algebraic symmetry and GPU SPD Cholesky inverse (`cholesky_upper_inv_real`).
- **`mp2_nmr_response` (`src/operators/gto_rpa_nmr.cu`):** Memory-bounded in-core, 6-buffer tiled, and 4-buffer tiled GPU SCS-RI-MP2 response halving in-core covariant Fock/$g^{(1)}$ GEMMs via $(k,a) \leftrightarrow (j,b)$ symmetry. Both response kernels use scoped cuBLAS PERFORMANT 53-bit FP64 emulation (`LOUPDFT_NMR_EMU=1`) on CUDA 13+ weak-FP64 GPUs (with Ozaki-I / native FP64 fallbacks).
- **`GtoDf::giao_mo_tensor`, `giao_k_mat`, and `gamma_lagrangian_nmr` (`src/operators/gto_df.cu`):** Single-pass exact FP64 GIAO exchange for general indefinite symmetric AO matrices (`giao_k_mat`), compressed/uncompressed AO-GIAO 3-index MO tensors (`giao_mo_tensor`), and AO-contracted 3-index Lagrangian assembly (`gamma_lagrangian_nmr`, avoiding explicit $O(N_{\mathrm{aux}} N_v^2)$ $B_{P,ab}$ tensors). All three support compact screened DF rows (`92e0c73`).
- **Fused GPU `fxc_set_ref` / `fxc_apply` / `fxc_giao` (`src/operators/gto_grid.cu`):** Single-pass central-FD XC kernel contractions reusing cached reference density and `phi_cache_` (with right-projected $O(N_{\mathrm{ao}} N_{\mathrm{occ}} N_{\mathrm{grid}})$ mode in real Z-vector PCG).

### Analytic $\kappa$-Regularized SR-MP2 and Solvated / Embedded Correlated NMR (`f85d71e`)

On closed-shell 3d transition-metal complexes with small HOMO–LUMO gaps (`Fe(CO)5`, `Ni(CO)4`, `Cr(CO)6`, `VOCl3`), unregularized ($\kappa = 0$) second-order MP2 systematically overshoots the paramagnetic shielding correction (Bühl, 1997; Stoychev et al., 2018). Commit `f85d71e` adds exact analytic magnetic response for Lee–Head-Gordon (2018) $\kappa$-regularized SR-OS/SS-MP2 (`kappa >= 0`, overrideable via `kappa_mp2`) via the exact 3-term exponential factorization:

$$
-\frac{\left(1 - e^{-\kappa D}\right)^2}{D} = -\frac{1}{D} + 2\,\frac{e^{-\kappa D}}{D} - \frac{e^{-2\kappa D}}{D},
\qquad
B_P^{(s)}(\mathbf{B}) = e^{+s F_o(\mathbf{B})}\,B_P(\mathbf{B})\,e^{-s F_v(\mathbf{B})}
\quad\!\left(s \in \left\{0, \tfrac{\kappa}{2}, \kappa\right\}\right),
$$

shifted to the HOMO–LUMO midpoint so all exponents remain strictly negative (zero overflow for any $\kappa$), with the Fréchet chain rule through $F_o(\mathbf{B}), F_v(\mathbf{B})$ evaluated to machine precision via exact **Daleckii–Krein 1st and 2nd divided differences** (including exact Taylor-guarded near-degenerate pairs). All three exponential terms delegate directly through GPU `fit.mp2_nmr_response`, automatically inheriting the CUDA speedup for $\kappa > 0$.

The same commit wires **implicit continuum solvation** (`C-PCM`, `COSMO`, `IEF-PCM`, `SS(V)PE`, `SMD`, `ddCOSMO`, `ddPCM`) and **static / RI far-field / Track-3B Thole PE / Track-3A nonlinear polarizer (MACE-POLAR) embedding** consistently into all four steps of closed-shell correlated GIAO-TenXC NMR: Step-1 `giao_h1` + far-field `c_ext_far`, Step-3 real Z-vector reaction-field response (exact normalized affine scaling for PCM/ddCOSMO/PE, central FD for nonlinear polarizers), Step-4 explicit GIAO $\partial V_{\mathrm{env}}^{(1)}/\partial D$ in $A_{\mathrm{known}}^{(1)}$ for `<2e-5 ppm` gauge-origin invariance, and state restoration to `dm0` on exit. High-level `shielding(..., xc="tenxc", solvent=..., embedding=...)` automatically invokes correlated `TenXC.v4` for closed-shell solvated/embedded molecules. See [Solvation, Embedding & QM/MACE](guide/solvation-and-qmml.md) for solvent/embedding setup.

### Open-Shell UKS Correlated GIAO, Relaxed 1-RDM, Hyperfine, and Curie pNMR (`69f793a`, `620f458`)

`loupdft/tenxc_nmr_uks.py` extends exact analytic correlated NMR response to spin-unrestricted (`UKS`) open-shell radicals and paramagnetic complexes via four public entry points (also exposed as `correlated=True` on `TenXC.giao_shielding`, `TenXC.hyperfine_coupling`, and `TenXC.pnmr_shielding`):

- **`correlated_rdm1_uks(tx)`:** Solves the spin-coupled UKS real Z-vector (preconditioned CG with automatic preconditioned GMRES fallback, GPU $J[D_\alpha+D_\beta]$, same-spin SR/LR $K[D_\sigma]$, and adaptive central-FD `vxc_uks_rs`) for LR-dRPA ($\Pi = \Pi_\alpha + \Pi_\beta$) + $\alpha\beta$ OS-MP2 + antisymmetrized $\alpha\alpha$/$\beta\beta$ SS-MP2, returning exact relaxed $(D_{\mathrm{corr},\alpha}, D_{\mathrm{corr},\beta})$ with $\mathrm{Tr}(D_{\mathrm{corr},\sigma} S) = 0$.
- **`correlated_hyperfine_coupling(tx)`:** Evaluates relaxed correlated Fermi-contact ($A_{\mathrm{FC}}$) and exact traceless spin-dipole ($A_{\mathrm{SD}}$) hyperfine tensors from $D_{\mathrm{spin}} = (D_{0\alpha} + D_{\mathrm{corr},\alpha}) - (D_{0\beta} + D_{\mathrm{corr},\beta})$ (Neese, 2003; Kossmann & Neese, 2010).
- **`giao_shielding_correlated_uks(tx)`:** Evaluates exact correlated UKS GIAO orbital shielding $\boldsymbol{\sigma}_{\mathrm{orb}}$ using GPU `_k_sym`/`_k_anti`/`_giao_k_sym`/`gamma_lagrangian_nmr`, memory-bounded tiled OS/SS MP2 paths, a **PSD-split 2-point Richardson GPU directional derivative** of `fit_j.vxc_giao_uks` for exact gauge-origin invariance, and decoupled $\alpha/\beta$ magnetic imaginary Z-vectors.
- **`pnmr_shielding_correlated(tx, temperature=298.15, g_tensor=None)`:** Combines exact correlated $\boldsymbol{\sigma}_{\mathrm{orb}}$ with relaxed correlated Curie Fermi-contact $\boldsymbol{\sigma}_{\mathrm{fc}}(T)$ and spin-dipole / pseudocontact $\boldsymbol{\sigma}_{\mathrm{sd}}(T)$ shielding (Pennanen & Vaara, 2008; Kaupp & Köhler, 2009), **reusing the correlated 1-RDM from the GIAO solve at zero duplicate Z-vector cost**.

### Verified Correlated NMR Accuracy, Kernel Acceleration, and Test Gates

#### Matched-Basis `pcSseg-2` GIAO-CCSD(T) Benchmark (`1ecdb91`)

Evaluated across **17 heavy nuclei across 12 main-group molecules** in the matched `pcSseg-2` basis against exact `GIAO-CCSD(T)` (`1ecdb91`):

| Method (`pcSseg-2`, 17 heavy nuclei / 12 molecules) | Heavy MAE (ppm) | Heavy RMSE (ppm) |
| :--- | ---: | ---: |
| **PBE0** | 38.33 | 51.55 |
| **GIAO-MP2** | 15.78 | 26.60 |
| **GIAO-CCSD** | 5.07 | 8.29 |
| **`TenXC.v4-FULL`** *(analytic LR-dRPA + SR-MP2)* | **4.67** | **6.20** |

`TenXC.v4-FULL` cuts `PBE0` heavy-atom MAE by **8.2×** and outperforms both `GIAO-MP2` (`15.78 / 26.60 ppm`) and `GIAO-CCSD` (`5.07 / 8.29 ppm`) at the exact same `pcSseg-2` basis.

#### Native CUDA Kernels, $\kappa$-Regularization, Solvation, and Open-Shell Verification Gates

- **Native CUDA response kernels (`f0ab5a2`, `f85d71e`):** `drpa_nmr_response` eliminates 11 of 28 $P\times P\times OV$ GEMMs per frequency via algebraic symmetry and GPU SPD Cholesky inversion (`cholesky_upper_inv_real`); `mp2_nmr_response` halves in-core covariant Fock / $g^{(1)}$ GEMMs via $(k,a) \leftrightarrow (j,b)$ symmetry across in-core, 6-buffer, and 4-buffer tiled paths (automatically inherited by all three Daleckii–Krein exponential terms of $\kappa > 0$ regularized SR-MP2); paired with single-pass `giao_k_mat`, AO-contracted `gamma_lagrangian_nmr`, and fused single-pass `fxc_apply` / `fxc_giao` using scoped cuBLAS PERFORMANT 53-bit FP64 emulation (`LOUPDFT_NMR_EMU`).
- **Analytic $\kappa$-regularized SR-MP2 (`f85d71e`, `tests/test_nmr_kappa_solv.py`):** Main-group default stays **`kappa=0.0`**; opt-in `kappa > 0` (e.g., `kappa_mp2=1.0..1.45`) damps small-gap 3d-TM paramagnetic MP2 overshoots analytically via the exact 3-term Daleckii–Krein Fréchet derivative, verified against complex finite-field oracles to `<1e-3 ppm` (`kappa=1.45`) and `+178.6 Bohr` gauge-origin invariance to `<2e-5 ppm`.
- **Oracle, parity, and gauge-invariance test gates (`tests/test_nmr_{mgga_tenxc,cuda_accel,kappa_solv}.py`, `tests/test_tenxc_nmr_uks.py`, `69f793a`, `92e0c73`):**
  - *Unit kernel GPU vs. CPU parity:* `<1e-11` across `drpa_nmr_response`, `mp2_nmr_response` (in-core, 6-buf & 4-buf tiled), `giao_k_mat`, `gamma_lagrangian_nmr`; `<5e-10` on `fxc_apply`/`fxc_giao` (`<1e-14` factor vs. DM, `<1e-13` projected); `<1e-5 ppm` on compact-row separated $\mathrm{H}_2\mathrm{O}$ dimer (`92e0c73`).
  - *Open-shell UKS parity & finite-field oracles (`69f793a`):* Closed-shell UKS == RKS parity `<1e-6 ppm` on `CO` across LR-dRPA, SR-MP2, and FULL (`fc=True/False`); open-shell complex finite-field GIAO oracle `<1e-3 ppm` on doublet `CN*` (`fc=True/False`); open-shell real finite-field hyperfine oracle `<1e-4 MHz` on `BeH*` (`fc=False`) and `CN*` (`fc=True`); exact $1/T$ Curie scaling.
  - *Solvation & embedding complex finite-field oracles (`f85d71e`):* `<1e-3 ppm` across `kappa=1.45`, `C-PCM`, `IEF-PCM`, `Thole PE`, and nonlinear Track-3A polarizer (`tests/test_nmr_kappa_solv.py`).
  - *$+178.6\ \mathrm{Bohr}$ gauge-origin invariance:* `<2e-5 ppm` across gas-phase, `auxbasis_corr="auto"`, $\kappa = 1.45$, `C-PCM`/`IEF-PCM`/`ddCOSMO`/`Thole PE`/`RI`, and open-shell `NO2*` (`spin=1`) / `O2` (`spin=2`) GIAO and Curie pNMR.

---

## Measured Accuracy, Controlled Ablations, and Benchmarks

All figures below are verified measurements from `main` commits (`927b8cc..380717b`), `plans/tenxc-v3.md`, `PLAN.md`, and regression suites. See also [Oracle Verification](verification.md) and [Performance Benchmarks](benchmarks.md).

### TenXC v8 Integrated Molecular, Blind-15 GMTKN55, Dual-Basis CBS, NMR & Periodic Scorecard (`67c94a8`)

Evaluated on `leto`/`leeloo` (`sm_89`) and `trillian` (`sm_86`) across strictly disjoint blind holdouts (`0` exclusions, `K=15` subset-clustered 10,000-draw paired bootstrap):

| Benchmark Suite | Metric | `TenXCV7.v7_2` (`0ac190d`) | **`TenXCV7.v8`** (`67c94a8`) | Delta / Statistical Significance |
| :--- | :--- | ---: | ---: | :--- |
| **Blind-15 GMTKN55** (`393/393` rxns, 15 disjoint subsets) | Goerigk WTMAD-2 | `4.446` | **`3.797`** | **`-14.60%`** (`p_1s = 0.0481`, `W/L/T = 9/6/0`) |
| **Blind-15 GMTKN55** (`393/393` rxns) | Pooled Raw MAE (kcal/mol) | `7.487` | **`4.928`** | **`-34.2%`** (`thermochem 13.40 → 8.04`, `noncov 0.52 → 0.38`, `charged_sie 3.21 → 2.89`, `barriers 4.33 → 4.55`) |
| **M6-8 Continuity** (`123/123` rxns) | Raw MAE (kcal/mol) | `1.834` | **`1.598`** | **`-12.9%`** (`CI95 = [-0.385, -0.103]`) |
| **Dual-Basis `W4-11*`** (`TZVP / QZVP / CBS-NV`) | MAE (kcal/mol) | `15.51 / 12.77 / 11.28` | **`9.62 / 6.25 / 4.68`** | **`-58.5%` CBS** (`CO -8.61 → -2.14`, `N2 -13.05 → -4.07`) |
| **Dual-Basis `ALKBDE10`** (`TZVP / QZVP / CBS-NV`) | MAE (kcal/mol) | `9.30 / 5.49 / 5.05` | **`7.24 / 4.74 / 4.19`** | **`-17.0%` CBS** (`MSE +0.13 kcal/mol`) |
| **Dual-Basis `SIE4x4`** (`TZVP / QZVP / CBS-NV`) | MAE (kcal/mol) | `6.41 / 6.65 / 6.64` | **`5.08 / 5.41 / 5.46`** | **`-17.8%` CBS** |
| **Blind 3d-TM** (`5/5` spin/reaction holdout) | MAE (kcal/mol) | `16.82` | **`13.11`** (`v8_tm`: **`11.84`**) | **`-22.1%`** (`p = 0.0094`; `v8_tm p = 0.0000`) |
| **Blind Heavy/TM NMR** (`pcSseg-2`, `ralda=2`, RI) | Heavy-14 / `¹H`-5 MAE (ppm) | `7.36 / 0.222` | `7.66 /` **`0.198`** | Heavy flat (`p = 0.81`), `¹H` **`-10.8%`**; `Cr(CO)6` **`2.58×` faster** (`226.2 s`) |
| **Periodic Orig-8 & Cathodes** (`System.tenxc_v7`, `a_sr=0.0`) | Gap MAE / IBZ+ISDF speedup / FD gates | `0.356 eV` / `1×` | **`0.269 eV` / `5.0×–7.8×`** | `Ar +116.6 meV`, `Ice +68.7 meV`, `100%` `SEX-SCF` convergence, **12/12 UKS/ISDF/Ring FD force+stress gates PASS (`< 1.6e-7`)** |

### TenXC v7.1 Self-Consistent Molecular, NMR, Periodic & GPU Speed Benchmarks

#### 1. Self-Consistent Molecular Thermochemistry, Aromatics, 3d-TM & Non-CO Ni(II) (`def2-TZVP` / `def2-TZVPD`, kcal/mol)

Evaluated self-consistently (`a_sr_scf = a_sr`) with native GPU `TenXCV7` (`fxc_mode="iso_pgg"`, 3,342 converged energies across 11 suites; Team 5 non-CO Ni(II) `TZ4` referenced against canonical `DF-CCSD(T)/def2-TZVP` with Ni 3s3p correlated):

| Suite / Metric (kcal/mol) | `TenXC v6` | `TenXCV7.v7_0` (`a25/x38`) | **`TenXCV7.v7_1` (`a35/x40`, default)** | `v7.1` alt (`a38/x42`) | **`TenXCV7.v7_1_tm` (`MR-OS-Ring`)** | Reference |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **GMTKN55 `M8` mean MAE** *(8 subsets)* | **4.19** | 4.25 | **4.91** | 5.28 | — | — |
| `G21EA` / `ALKBDE10` / `W4-11*` | 6.29 / 6.80 / 11.20 | **4.65** / **5.78** / **10.64** | **5.54** / 9.30 / 15.51 | 6.03 / 10.84 / 18.04 | — | — |
| `SIE4x4` / `DARC` / `BHPERI` | **2.40** / 3.87 / 1.29 | 9.12 / **0.63** / 2.71 | 6.41 / **0.82** / 1.49 | 5.28 / **0.93** / **0.97** | — | — |
| `S66-disp` / `ADIM6` *(weak dispersion)* | 0.64 / 0.99 | 0.32 / 0.17 | **0.17** / **0.03** | **0.12** / **0.07** | — | — |
| **Homodesmotic `ASE` MAE** *(Naph err)* | 2.59 (`+5.1`) | **0.43** (`-0.3`) | **0.53** (`+0.4`) | **0.62** (`+0.8`) | — | CCSD(T) |
| **3d-TM5 MAE** / **Octahedral `Fe(II)` `TM4`** | **1.08** / — | 11.37 / 13.18 | **2.64** / **0.96** *(sub-1 kcal!)* | 5.11 / 3.54 | — | — |
| `FeO+` / `H2O6` / `NH36` / `NCH6` / `CO6` | `-25.1` / — / — / — / `+49.0` | `-20.9/-36.0/-11.1/+4.7/+73.6` | `-15.7/`**`-41.7/-20.5/-7.7/+51.9`** | `-13.7/-43.7/-23.8/-12.0/+43.9` | — | `-25.1/-42.5/-20.5/-7.5/+49.0` |
| **MR boundary:** `Fe(CO)5` / `Cu2O2` / `CuCl4` | `+66.8` / `+24.4` / `-6.7` | `+68.1` / **`+8.6`** / `-3.0` | **`+61.1`** / **`+13.1`** / `-5.1` | **`+58.5`** / `+15.0` / `-6.0` | **`+41.5`** / — / — | `+42.5` / `+5` / `-7` |
| **Non-CO `Ni(II)` `TZ4` MAE** *(4 exact CCSD(T))* | 6.92 | 17.57 | 7.56 | **3.92** *(4/4 signs)* | **1.20** *(6/6 signs, **5.8× vs v6**)* | DF-CCSD(T)/TZVP |

#### 2. Matched-Basis `pcSseg-2` GIAO NMR: Main-16, 5-Ring Aromatics & 3d-TM (`ppm`)

Evaluated self-consistently on GPU (`def2-universal-jkfit`, `current_mgga=False`) across 25 heavy nuclei + 9 `¹H` nuclei in Main-16 (vs. matched-basis `GIAO-CCSD(T)`), 5 gas-phase aromatic rings (`benzene`, `pyridine`, `pyrrole`, `furan`, `thiophene` vs. gas-phase experiment), and closed-shell 3d-TM carbonyls on RTX A4000 (`sm_86`):

| Method (`pcSseg-2`, ppm) | Main-16 Heavy MAE / RMSE / Max | Main-16 `¹H` MAE | Arom `¹³C` (10) / `¹H` (11) | Arom `¹⁵N` (2) / `¹⁷O` / `³³S` | `Ni(CO)4` `⁶¹Ni` (`sm_86` wall) | `Fe(CO)5` `⁵⁷Fe` (`sm_86` wall) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GIAO-CCSD** *(ref)* | 5.71 / 9.70 / 32.2 | — | — | — | — | — |
| **`TenXC.v4` (`κ=0`)** *(unregularized)* | **4.36** / 5.80 / 14.7 | — | — | — | — | `+3,697` *(MP2 blowup)* |
| **`TenXC v6`** *(arom ref)* | — | — | 7.63 / 0.340 | 20.5 / `+33.5` / `+26.1` | — | — |
| **`TenXCV7.v7_0`** (`a25/x38`) | 6.77 / 9.39 / 27.87 | 0.171 | **4.23** / **0.231** | **15.95** / `+32.5` / `+31.7` | — | — |
| **`TenXCV7.v7_1`** (`a35/x40`, default) | **4.57 / 5.78 / 15.24** | **0.132** | **5.42** / **0.255** | **17.81** / **`+31.5`** / `+26.4` | — | — |
| **`TenXCV7.v7_1_tm`** (`MR-OS-Ring`, zero $\sigma^2$) | — *(opt-in for 3d-TM)* | — | — | — | **`-1,442.9`** (`113.9 s`) | **`-2,216.4`** (`175.5 s`) |
| **`v7.1` `MR-OS-Ring` (`w45/h26/cs1`)** | — | — | — | — | **`-1,402.4`** (**`56.6 s`**, **`14.7×` vs CPU**) | **`-2,318.8`** (**`89.4 s`**, **`19.3×` vs CPU**) |

#### 3. Native GPU Periodic Plane-Wave `System.tenxc_v7()` Solid-State Benchmarks

Verified on `sm_86` RTX A4000 / `sm_89` RTX 4000 Ada against archived Team 4/5 periodic Loup-Parquet references and experiment (`sex_mode="1shot"`, `lr_mode="full_pgg"`, $\omega_x = 0.40, \omega_{\mathrm{lo}} = 0.45, a_{\mathrm{sr}} = 0.25$):

- **8-Insulator Band-Gap MAE (`SEX-1shot`, zero DDH loop): `0.35 eV`** (vs. `r2SCAN` `1.48 eV`, archived prototype `0.33 eV`): `Si 1.09` (exp `1.17`), `Diamond 6.21` (`5.48`), `SiC 2.37` (`2.39`), `GaAs 1.48` (`1.52`), `GaN 2.77` (`3.29`), `AlN 5.40` (`5.30`), `MgO 8.44` (`7.83`), `LiF 14.91 eV` (`14.20`).
- **Exact Metallic Safeguards:** `ReO3` (`4×4×4`) `gap = 0.00 eV, w_lr_00_ratio = 0.004`; `Li` (`4×4×4`) `gap = 0.00 eV, w_lr_00_ratio = 0.005` (exact 3-digit match to reference).
- **Batched GPU Speedups vs. CPU Prototype:** `Si` (`4×4×4`) **`73.4 s`** (`a_sr=0.25`) / **`32.2 s`** (`a_sr=0.00`) on `sm_86` vs. `228 s` CPU (**`3.1×–7.1×`**); `Ice VIII` **`26.4 s`** on `sm_89` vs. `126.3 s` CPU (**`4.8×`**).
- **Pure LR-Only vdW (`Ar FCC`):** `Full-PGG` cohesive energy **`-39.8 meV/atom`** vs. `dRPA -9.4 meV/atom` (`-30.4 meV/atom` vdW gain).
- **Open-Shell 3d Cathodes & Itinerant Magnets (`nspin=2` neutral-$X$ floor & `MR-OS-Ring`):**
  - **Cubic `LiMn2O4`:** Uniform `nspin=2` neutral-$X(i\omega)$ `max(x, 0)` + $P_\perp$ fix eliminates negative-$X$ blowup, yielding **`3.845 V`** (`r2SCAN 3.274 V`, exp `4.0–4.1 V`).
  - **`Fe BCC` / `Ni FCC` (`4×4×4`, `MR-OS-Ring`):** `Ni FM-NM = -317 meV/atom` (`a_sr=0.00`, beating `TenXC v6 -727` and prototype `-367`); `Fe FM-NM = -2,553 meV/atom` (`mag = 2.76–2.84`).
  - **`LiCoO2` (`3×3×3`, `SEX-SCF(5) + MR-OS-Ring`):** `CoO2` `gap_1s = 2.80 eV` (`mag = 1.000`), delithiation voltage **`4.30 V`** excl. `quad` (**`4.42 V`** incl. `quad`, archived `4.28 V`, exp `4.0–4.2 V`).

#### 4. Mirrored `ABBA` Speed & Peak VRAM on Idle RTX 4000 Ada (`leeloo`, `sm_89`, 20 GiB)

Fresh isolated child processes with 50 ms NVML peak VRAM polling comparing `v7_base` (`1c966f0`), `TenXC v6` (`v6-final-verify`, Wave-2 `tenxc-v6-on4`), `TenXC v7.0` (`fd01b09`), and **`TenXC v7.1`** (`380717b`, `v7_1` & zero-$\sigma^2$ `v7_1_tm`):

| System (Basis, $N_{\mathrm{AO}}$, Atoms) | `v7_base` (`1c966f0`) | `TenXC v6` (Wave-2) | `TenXC v7.0` (`fd01b09`) | **`TenXC v7.1` (`v7_1` / `v7_1_tm`)** | Key Gain & Precision |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `H2O` (`def2-tzvp`, 43, 3) | 0.71 s | 0.80 s (`1,986 MiB`) | **0.63 s** (`924 MiB`) | **0.63 s** (`924 MiB`) | `1.27×` vs `v6`, `2.15×` less VRAM (`+4.9e-9 Ha`) |
| `C6H6` (`def2-tzvp`, 222, 12) | 3.35 s | — (`4,148 MiB`) | **1.53 s** (`2,442 MiB`) | **1.53 s** (`2,442 MiB`) | `2.19×` vs `v7_base`, `1.70×` less VRAM (`+2.6e-7 Ha`) |
| `C16H34` (`def2-svp`, 394, 50) | 28.04 s | — (`11,480 MiB`) | **7.00 s** (`6,848 MiB`) | **7.00 s** (`6,848 MiB`) | **`4.01×`** vs `v7_base`, `1.68×` less VRAM (`+2.1e-8 Ha`) |
| `Caffeine` (`def2-tzvp`, 494, 24) | 20.38 s | — (`12,066 MiB`) | **7.74 s** (`7,634 MiB`) | **7.74 s** (`7,634 MiB`) | **`2.63×`** vs `v7_base`, `1.58×` less VRAM (`+1.8e-6 Ha`) |
| `C24H50` (`def2-svp`, 586, 74) | 76.19 s (`15,646 MiB`) | 15.13 s (`18,010 MiB`) | **16.45 s** (`14,386 MiB`) | **16.45 s** (`14,386 MiB`, exact RI) | **`4.63×`** vs `v7_base`, **`3.6 GiB` less VRAM vs `v6`** (`-9.5e-8 Ha`) |
| `Coronene` (`def2-tzvp`, 816, 36) | 78.36 s (`17,564 MiB`) | 32.91 s (`17,972 MiB`) | **34.61 s** (`17,578 MiB`) | **34.61 s** (`17,578 MiB`, exact RI) | **`2.26×`** vs `v7_base`; `1.80×` faster corr vs `v6` (`-2.3e-7 Ha`) |
| **`C36H74`** (`def2-svp`, 874, 110) | 201.33 s (`19,764 MiB`) | 54.49 s (`17,992 MiB`, THC) | 42.83 s (`17,684 MiB`) | **`42.98 s`** (`17,328 MiB`) / **`40.95 s`** (`v7_1_tm`, exact RI!) | **`4.7×` vs `v7_base`, `1.27×–1.33×` faster than `v6`**, `664 MiB` less VRAM |
| **`C48H98`** (`def2-svp`, 1162, 146) | **OOM** (`20 GiB`) | 142.39 s (`18,010 MiB`, THC) | 460.94 s (`bld=333.8 s`) | **`171.56 s`** (`bld=43.7 s`) / **`163.83 s`** (`v7_1_tm`, THC) | **`7.6×` faster build, `2.69×–2.81×` faster wall vs `v7.0`**, 0 OOM |
| **`C6H6` GIAO NMR** (`pcSseg-2`, 300) | — | 103.83 s (`6,890 MiB`) | **99.93 s** (`6,786 MiB`) | **99.93 s** (`6,786 MiB`) | **`1.04×`** faster & lower VRAM than `v6` |
| **`Caffeine` GIAO NMR** (`pcSseg-1`, 288) | — | `> 600 s` *(timeout; `828 s`)* | **353.16 s** (`15,242 MiB`) | **353.16 s** (`15,242 MiB`) | **`2.34×` faster than `TenXC v6`**, exact analytic GIAO |

---

### Molecular `TenXC.v4` Verification Gates and 3d-TM / UKS GPU Speedups

#### Molecular `TenXC.v4` Functional Verification Gates (`d924155`, `fa599ed`, `9ec48e5`)

- **Exact ITYH short-range $\mathrm{r}^2\mathrm{SCAN}$ exchange (`tests/test_tenxc_v4.py`):** Exact recovery of full $\mathrm{r}^2\mathrm{SCAN}$ at $\mu = 0$ (`<1e-12 Ha` energy, `<1e-11` potential), central-FD potential parity (`<1e-8`) on closed-shell molecules and open-shell `O2`, and 1-electron H-atom diagnostic slashing the `-2.67 kcal/mol` error of `sr_x="r2scan"` to `<0.8 kcal/mol` (`<35%` of original).
- **GPU UKS `AC-SOSEX` & `AXK` exchange rings (`fa599ed`, `tests/test_tenxc_uks.py`):** Closed-shell UKS == RKS parity `<1e-12 Ha`, exact 1-electron H-atom self-correlation cancellation for `AC-SOSEX` (`0.000000000000 Ha`), and open-shell `OH*` parity `<1e-11 Ha` against an independent NumPy reference.
- **3d-TM stability, warm-start, and opt-in chemistry knobs (`loupdft/tenxc.py`, `tests/test_tenxc_v4.py`, `9ec48e5`):** Automatic `warm_start="auto"` (Fermi-smeared PBE + ROKS$\to$UKS pre-conditioning) and `stability_check="auto"` (GPU Davidson + CIAH Newton descent) are verified end-to-end on open-shell `FeO+` (`scf_stable=True`, $\langle S^2 \rangle \ge 8.75 - 10^{-6}$). For small-gap multireference organometallics (e.g., `Fe(CO)5`), pass `kappa=1.45`; for diffuse anions (`G21EA`) or when combining with `xring="sosex"|"axk"`, pass `sr_corr="sr_pbe"` (`loupdft/tenxc.py`).

#### Verified Molecular `TenXC.v4` GPU Speedups (`1948a2f`, `b989cc2`, `837fbbe`, `9ec48e5`)

Same-process ABBA-verified measurements on RTX 4000 Ada (`sm_89`):

| Optimization Stage (Commit) | System (`def2-TZVP`) | Measured Speedup / Wall Time | Parity |
| :--- | :--- | :--- | :--- |
| **Fused mode-8 RPA+MP2 + FP32/shifted-DIIS UKS + tangent stability** (`b989cc2`) | `Fe(CO)5` (RKS) | **`2.16×`** total / **`2.68×`** SCF | $\Delta E_{\mathrm{scf}} = 2.8\times 10^{-9}\ \mathrm{Ha}$ |
| **`b989cc2`:** Same | `Mn(CO)5` (UKS) | **`3.44×`** total / **`3.92×`** SCF | $\Delta E_{\mathrm{scf}} = 8.8\times 10^{-11}\ \mathrm{Ha}$ |
| **`b989cc2`:** Same | `UracilDimer` | **`1.01×–1.06×`** total | $\Delta E_{\mathrm{scf}} < 7\times 10^{-10}\ \mathrm{Ha}$ |
| **`b989cc2`:** Occupied–virtual tangent + FP32 linear $K$ in `check_stability` | Stability Davidson response | **`6×`** faster (exact FP64 for Newton steps) | exact |
| **`1948a2f`:** Coarse-grid + FP32 `gpu_response` | Stability & Newton response | **`~10×`** faster response evaluations | exact SCF/post-SCF |
| **Dual-spin stacked mGGA XC GEMMs + incremental UKS XC/K** (`837fbbe` vs. `288369c`, `murphy`) | `cucl4_d2d` (UKS) | SCF `6.99 -> 5.30 s` (**`1.32×`**), total `7.62 -> 5.94 s` (**`1.28×`**) | $\Delta E_{\mathrm{scf}} = 1.8\times 10^{-12}\ \mathrm{Ha}$ |
| **`837fbbe`:** Same | `fe_h2o6_hs` (UKS) | SCF `23.57 -> 19.11 s` (**`1.23×`**), total `25.19 -> 20.72 s` (**`1.22×`**) | $\Delta E_{\mathrm{scf}} = 5.0\times 10^{-12}\ \mathrm{Ha}$ |
| **`837fbbe`:** Same | `benzene_dimer` | SCF `3.35 -> 3.33 s` (`1.01×`), total `7.21 -> 7.18 s` | $\Delta E_{\mathrm{scf}} = 1.1\times 10^{-12}\ \mathrm{Ha}$ |
| **`837fbbe`:** Isolated `GtoGrid::vxc_uks` kernel | `uks_f64` / `uks_m3` | `567.8 -> 401.6 ms` (**`1.41×`**); `uks_m3`: `78.7 ms` | `0.00e+00 Ha` / $\max\lvert\Delta V\rvert \le 1.6\times 10^{-10}$ |

- **Newton-SCF arena OOM fix (`9ec48e5`):** Eliminating bump-arena-leaking `fit_j.set_grid` toggles inside RKS/UKS `gpu_response`, reusing consistent attached `(mo_coeff, mo_occ)`, and enforcing `128 MiB` chunked $K$-factor / `256 MiB` right-cache caps resolved GPU arena exhaustion during CIAH/Newton SCF on `Fe(CO)5/pcSseg-2` (`nao=433`, `grid_level=4`, `single_switch=None`).

### Periodic `TenXC v5` Validation and G-Space Parseval Speedups

#### Promoted Default `sr_c="r2scan_drpa"` Validation (`8063c1a`, `ff49243`)

Across the 30-solid validation spanning semiconductors, oxides, insulator–metal transitions, polymorphs, equations of state, and Li-ion battery cathodes (`8063c1a`), promoting `sr_c="r2scan_drpa"` over `sr_c="pbe_drpa"` as the `System.tenxc_v5()` default consistently matches or improves accuracy with zero empirical Hubbard $+U$ parameters:

| Periodic Benchmark (`System.tenxc_v5`, `8063c1a`) | `sr_c="pbe_drpa"` | **`sr_c="r2scan_drpa"` (default)** | Reference |
| :--- | ---: | ---: | :---: |
| **4-Cathode Zero-`+U` Battery MAE** (`LiCoO2`, `LiNiO2`, `LiFePO4`, `LiMnPO4`) | 0.14 V | **0.11 V** | — |
| **`Si` ($\beta$-Sn $-$ diamond) transition** | +480.9 meV/atom | **+328.7 meV/atom** | DMC `+315 ± 15` |
| **`C` (diamond $-$ graphite, $6\times 6\times 2$ Dirac-K)** | −32.5 meV/atom | **0.0 meV/atom** | Exp `+20..+25` |
| **`TiO2` (anatase $-$ rutile)** | +32.6 meV/f.u. | **+24.9 meV/f.u.** | DMC `+15..+25` |

- `sr_c="r2scan_drpa"` additionally improves band gaps (`BaTiO3`, `GaP`, `LiCl`, `NiO`), `MgO`/`Si` equations of state, and `DMC-ICE13` relative to `sr_c="pbe_drpa"` (`8063c1a`; `sr_c="pbe_drpa"` remains selectable via keyword argument).
- **False-metal DDH escape & metal/insulator verification (`ff49243`, `tests/test_periodic_tenxc_v4.py`):** `ddh_init_alpha` and `ddh_escape_false_metal=True` escape false-metal semilocal parents (e.g., cubic `LiMn2O4` or compressed PBE `NiO AFM-II` with small-Drude smeared states $10^{-4} \le \sum_\alpha \omega_{p,\alpha}^2 < 3\times 10^{-4}$) by opening a stable insulating gap while reverting genuine metals (`Fe`, `Ni`, `Li`, `Al`) cleanly to exact $\alpha = 0$ (`a_lr_scf_used = 0`, `e_c_drpa_head_wings = 0`).

#### Periodic GPU Speedups — Cumulative `ABBA` Across the G-Space Parseval Trilogy (`8ac1fc3`..`e2ae765`)

Replacing 3D slab FFT loops across Periodic TenXC v5 with G-space Parseval batched GEMMs, a GPU-side 3D Miller LUT, and single-call stacked 56-bit INT8 Ozaki complex GEMMs delivered **14.8×–35.1×** cumulative speedups over `cf2b38b` (which itself already delivered **2.5×–3.6×** via `Opt1-3D` pruned FFTs and FP32 dynamic RPA at `<3e-8 Ha` parity). All rows below are same-process ABBA-verified measurements (matching [Performance Benchmarks](benchmarks.md)):

| Optimization Stage (Commit) | GPU | `Si_222` | `LiCoO2_222` | `NiO_AFM2_222` (`nspin=2`) | `TiO2_rut_224` | Parity |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`LrBandExchange`** exact G-space Q-basis LR exchange (`8ac1fc3` vs. `cf2b38b`) | RTX A4000 (`sm_86`) | `1.39×` | `51.3 -> 9.77 s` (**`5.26×`**) | `281.1 -> 41.73 s` (**`6.74×`**) | — | $\Delta E_{\mathrm{tot}} \le 3.0\times 10^{-8}\ \mathrm{Ha}$ (`Si` `1.1e-14`) |
| **`LrBandExchange`** (`8ac1fc3` vs. `cf2b38b`) | RTX 4000 Ada (`sm_89`) | `1.31×` | `42.2 -> 7.84 s` (**`5.38×`**) | — | — | $\Delta E_{\mathrm{tot}} = 1.3\times 10^{-8}\ \mathrm{Ha}$ |
| **+ G-space Parseval EXX velocity** $i[K_{\mathrm{LR}}, \mathbf{r}]$ (`ab20d89`) | RTX A4000 (`sm_86`) | — | `9.64 -> 4.68 s` (`10.97×` cum.) | `41.66 -> 18.59 s` (`15.12×` cum.) | `68.68 -> 53.24 s` (`4.12×` cum.) | `dHW <= 1.0e-14`, `dEps <= 5.7e-14` |
| **+ G-space Parseval RPA body** `M_tile` (`94ec51a`) | RTX A4000 (`sm_86`) | — | `4.61 -> 3.82 s` (`13.4×` cum.) | `18.35 -> 14.66 s` (`19.2×` cum.) | `53.24 -> 52.25 s` (`4.2×` cum.) | $\Delta E_{\mathrm{tot}} \le 9.5\times 10^{-8}\ \mathrm{Ha}$, `dEps <= 4.8e-14` |
| **+ GPU 3D Miller LUT, `pcut=10.5ω`, stacked Ozaki** (`2856bbd`) | RTX A4000 (`sm_86`) | **0.62 s** (`1.03×` Ozaki) | **3.07 s** (`1.03×`) | **8.19 s** (**`34.3×`** vs. `cf2b38b`) | **14.45 s** (**`15.2×`** vs. `cf2b38b`, `1.55×` Ozaki) | $\Delta\text{Gap} < 10^{-14}\ \mathrm{eV}$, $<10^{-10}\ \mathrm{Ha}$ |
| **+ GPU 3D Miller LUT, `pcut=10.5ω`, stacked Ozaki** (`2856bbd`) | RTX 4000 Ada (`sm_89`) | **0.51 s** (`1.03×` Ozaki) | **2.51 s** (`1.02×`) | **6.61 s** (**`35.1×`** vs. `cf2b38b`) | **11.92 s** (**`14.8×`** vs. `cf2b38b`, `1.45×` Ozaki) | $\Delta\text{Gap} < 10^{-14}\ \mathrm{eV}$, $<10^{-10}\ \mathrm{Ha}$ |

- **Large supercell arena headroom (`e2ae765`):** Raising `LrBandExchange`'s `gscope` budget from 45% to 65% with dynamic `chunk_g` eliminated FFT fallback on 28-atom `Pnma` `LiMnPO4` (`nspin=2`, `nbands=136`, `arena_mb=13312`, RTX 4000 Ada `sm_89`), dropping wall time from **`> 25 min` to `217.2 s`** per `tenxc_v5()` call (**`> 4×`** faster).

---

### Legacy v3 Phase 2 Validation, Screened Gate, and Historical Screens

!!! note "Legacy TenXC v3 & historical `plans/tenxc-v3.md` data"
    The tables in this subsection preserve the original TenXC v3 Phase 2 validation, screened chemistry gate, alanine numerical ablations, and `cb627cf`-era historical reference screens from `plans/tenxc-v3.md`. They document the progression to `TenXC.v4` and explain why `TenXC.screened` remains opt-in.

#### Phase 2 Direct Validation on GMTKN55 Closed-Shell Panels (`3a5ee23`)

Fixed before scoring (`def2-TZVP`, `def2-universal-jkfit`, `grid_level=3`, `coarse_grid_level=0`, `single_switch=0.01`, $\mu = 0.42$, `a_lr_scf=1.0`, `a_sr_scf=0.0`, `a_sr=0.5`, `sr_x="r2scan"`, `sr_corr="drpa"`, `c_sr_scale=0.5`, `c_sr_os=0.5`, `sr_mp2_mode="sr_cross"`, `kappa=0.0`, `frozen_core=True`, `lr_prune=1e-6`, `rpa_f32=True`, `nomega=20`, `n_laplace=10`, `LOUPDFT_OZAKI=1`; `murphy` RTX 4000 Ada + `coraline` RTX A4000; error in kcal/mol):

| GMTKN55 Family | Systems | Reactions | SCF Cycles | Sum Wall (s) | MAE | Signed Mean | RMS | Largest Signed Error (index) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **G2RC** *(previously seen)* | 47 | 25 | 5–18 | 23.95 | 3.5512 | +1.9387 | 4.3613 | +9.5948 (#15) |
| **DARC** *(previously seen)* | 22 | 14 | 9–18 | 65.14 | 1.3640 | +1.3640 | 1.4239 | +1.8677 (#6) |
| **ISO34** | 63 | 34 | 9–16 | 120.19 | 0.8525 | −0.5225 | 1.2159 | −3.5889 (#27) |
| **S66** | 198 | 66 | 8–25 | 477.30 | 1.0355 | −1.0239 | 1.1874 | −2.2428 (#34) |

In S66 (positive binding convention of Řezáč, Riley & Hobza, 2011; 61/66 underbound, all 23 dispersion dimers underbound with signed mean `−1.463 ± 0.356 kcal/mol`), Boys–Bernardi counterpoise on water dimer reduced the raw `def2-SVP` vs. `def2-TZVP` separation from `1.854` to `0.221 kcal/mol`.

#### Screened Preset Selection vs. Fresh Chemistry Gate (`5b3c193`)

- **Initial selection check (7 reserved reactions):** Improved 5/7 (`MAE 1.5575 -> 1.4354 kcal/mol`), adding `+15.6%` alanine wall time (`1.8090 -> 2.0906 s`) for the extra unpruned $\mathrm{erfc}$ fit.
- **Preregistered fresh chemistry check (27 systems, 11 reactions across FH51, TAUT15, INV24, ADIM6, RG18, PNICO23) — gate failed:** Overall MAE moved modestly (`1.6720 -> 1.6448 kcal/mol`), **worst absolute error rose (`3.6906 -> 4.0156 kcal/mol`)**, and **`INV24` inversion-barrier MAE rose (`2.8757 -> 3.2250 kcal/mol`)**. Consequently, `TenXC.screened` remains opt-in.

#### Controlled Numerical Ablations on Alanine (`plans/tenxc-v3.md` §§1.3–1.4, §3)

Alanine (`228` AOs, `def2-TZVP`/`def2-universal-jkfit`, `murphy` RTX 4000 Ada, 4 CPU threads, `LOUPDFT_OZAKI=0`, warmed ABBA/BAAB for A/B):

| Control | Settings Added | LR Aux | SCF Cycles | SCF (s) | dRPA+OS (s) | $B_{ov}$ (s) | Wall (s) | Peak (MiB) | $\Delta E$ vs A ($\mu\mathrm{Eh}$) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A** | Reference (`lr_prune=0`, `rpa_f32=False`, fine FP64 SCF) | 582 | 11 | 3.667 | 0.297 | 0.0193 | 4.626 | 5341 | 0 |
| **C** | A + `lr_prune=1e-6` | 429 | 11 | 3.581 | 0.201 | 0.0168 | 4.431 | 5113 | +0.646 |
| **D** | C + `rpa_f32=True` | 429 | 11 | 3.583 | 0.034 | 0.0027 | 4.268 | 5199 | +0.658 |
| **B** | D + `coarse_grid_level=0`, `single_switch=0.01` | 429 | 17 | 1.439 | 0.034 | 0.0020 | 2.125 | 5199 | +0.740 |

- **Signed $\tau$ projection (Ozaki off):** Alanine wall `2.12510 -> 1.89949 s` (**`-10.62%`**), $\lvert\Delta E\rvert = 5.70\times 10^{-11}\ \mathrm{Eh}$; ethanol `0.59929 -> 0.58102 s`, $\lvert\Delta E\rvert = 3.13\times 10^{-13}\ \mathrm{Eh}$.
- **Host Rys sharing + dense shell-pair grouping (`4226dbf` vs. `5b3c193`, `TenXC.screened`):** Alanine Ozaki on `2.08846 -> 1.94912 s`, Ozaki off `2.20758 -> 2.06301 s`, bitwise-identical energy.
- **Active-gap quadrature accuracy:** Cut absolute OS error ($\mu\mathrm{Eh}$) on stretched $\mathrm{H}_2$ at $10\ \text{Å}$ from `28.682 -> 0.000327`, at $11\ \text{Å}$ from `12.703 -> 0.000002`, and on frozen-core $\mathrm{H}_2\mathrm{O}$/def2-TZVP from `0.470 -> 0.01175`.

#### Historical 1-Electron Self-Interaction Check (`cb627cf`, Stretched H₂⁺, `cc-pVTZ`, Table 7.2c)

Binding energy $E(R) - E(\mathrm{H})$ in kcal/mol and long-range correlation energy $E_c$ in mHa ($\mu = 0.42\ \mathrm{bohr}^{-1}$):

| $R$ ($\text{Å}$) | Exact (UHF) | PBE | PBE0 | $\mathrm{r}^2\mathrm{SCAN}$ | TenXC (`lr-dRPA`) | TenXC (`+AC-SOSEX`) | TenXC (`+AXK`) | $E_c^{\mathrm{lr\text{-}dRPA}}$ (mHa) | $E_c^{\mathrm{dRPA+SOSEX}}$ (mHa) | $E_c^{\mathrm{dRPA+AXK}}$ (mHa) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 | **−63.86** | −67.36 | −66.61 | −66.78 | −64.56 | −64.52 | −64.52 | −0.4066 | $+4.34\times 10^{-16}$ | −0.0115 |
| 2.0 | **−31.95** | −51.95 | −46.36 | −47.10 | −42.97 | −41.52 | −41.74 | −2.6566 | $+4.34\times 10^{-16}$ | −0.3559 |
| 3.0 | **−8.41** | −44.61 | −34.63 | −37.52 | −26.98 | −21.83 | −23.35 | −8.5512 | $-6.94\times 10^{-15}$ | −2.4264 |
| 5.0 | **−0.37** | −50.43 | −37.08 | −43.10 | −27.71 | −14.95 | −20.93 | −20.6762 | $+3.47\times 10^{-15}$ | −9.5441 |

#### Historical Single-GPU Timing Scaling on RTX 4000 Ada (`cb627cf`, `leto`, 20 GB, Table 7.3)

| Molecule (Basis) | Atoms / $N_{\mathrm{AO}}$ / $N_{\mathrm{aux}}$ | Mode | DF $J$ (s) | DF LR (s) | SCF (s) | RPA $B_{ia}$ (s) | RPA GEMM (s) | RPA Chol (s) | RPA Total (s) | rSE (ms) | Total (s) | Peak VRAM (MiB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **alanine** (`def2-TZVP`) | 13 / 228 / 582 | Ozaki INT8→FP64 | 0.06 | 0.40 | 1.43 | 0.02 | 0.08 | 0.07 | 0.17 | 69.3 | 2.49 | 7,397 |
| **caffeine** (`def2-TZVP`) | 24 / 494 / 1,242 | Ozaki INT8→FP64 | 1.04 | 2.14 | 6.12 | 0.20 | 0.97 | 0.19 | 1.45 | 305.9 | 11.66 | 15,247 |
| **caffeine** (`pcSseg-2`) | 24 / 644 / 1,242 | Ozaki INT8→FP64 | 1.40 | 2.18 | 8.14 | 0.33 | 1.40 | 0.19 | 2.02 | 239.4 | 14.58 | 15,997 |
| **ala4** (`def2-TZVP`) | 43 / 783 / 1,989 | Ozaki INT8→FP64 | 3.00 | 6.74 | 20.53 | 0.83 | 4.22 | 0.46 | 5.82 | 496.6 | 37.68 | 19,567 |
| **ala4** (`def2-TZVP`) | 43 / 783 / 1,989 | Native FP64 | 3.12 | 8.08 | 34.09 | 1.35 | 29.22 | 0.41 | 31.30 | 382.9 | 78.04 | 19,567 |
| **ala8** (`def2-TZVP`, host-$B$ stream) | 83 / 1,523 / 3,865 | Ozaki INT8→FP64 | 48.84 | 41.46 | 137.69 | 74.74 | 53.80 | 1.86 | 133.26 | 1113.3 | 365.53 | 15,673 |

---

## Practical Python Usage Guide

All examples below are verified against `loupdft/tenxc_v7.py`, `loupdft/tenxc_v7_nmr.py`, `loupdft/tenxc_v7_grad.py`, `loupdft/periodic_tenxc_v7.py`, `loupdft/tenxc.py`, `loupdft/tenxc_grad.py`, `loupdft/tenxc_nmr.py`, `loupdft/tenxc_nmr_uks.py`, `loupdft/molecular_nmr.py`, and `loupdft/system.py` (see [Python API](reference/api.md) for auto-generated docstrings).

### Flagship `TenXC v7.1` (Molecular Energy, GIAO NMR, Nuclear Gradients & Periodic Solids)

=== "Molecular `TenXCV7.v7_1` (Energy, NMR & Gradients)"

    ```python
    from pyscf import gto
    from loupdft.tenxc_v7 import TenXCV7
    from loupdft.tenxc_v7_nmr import giao_shielding
    from loupdft.tenxc_v7_grad import nuc_grad_correlated

    mol = gto.M(
        atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586",
        basis="def2-tzvp",
        verbose=0,
    )

    # Flagship TenXC v7.1 preset (sc_a35_x40: a_sr=0.35, omega_x=0.40, omega_lo=0.45, omega_hi=2.60, Iso-PGG)
    with TenXCV7.v7_1(mol) as tx:
        res = tx.kernel()
        print(f"v7.1 E_tot = {res.e_tot:.10f} Ha (Dyson={res.e_c_dyson:+.6f}, MR-OS={res.e_c_mr_os:+.6f})")

    # Analytic GPU GIAO NMR & correlated nuclear gradients require uncompressed LR fit (lr_compress=0.0):
    with TenXCV7.v7_1(mol, lr_compress=0.0, conv_tol=1e-11) as tx:
        tx.kernel()
        nmr = giao_shielding(tx)                # exact analytic GPU GIAO shielding (ppm)
        grad = nuc_grad_correlated(tx)          # (natm, 3) Ha/Bohr (< 1e-7 Ha/Bohr vs FD)
        print("Isotropic shieldings (ppm):", nmr["tot"].trace(axis1=1, axis2=2) / 3.0)
        print("Max |grad| (Ha/Bohr):", abs(grad).max())
    ```

=== "Zero-$\sigma^2$ 3d-TM `TenXCV7.v7_1_tm` (`MR-OS-Ring`)"

    ```python
    from pyscf import gto
    from loupdft.tenxc_v7 import TenXCV7
    from loupdft.tenxc_v7_nmr import giao_shielding

    # Zero-sigma^2 MR-OS-Ring preset: 1.20 kcal/mol MAE on non-CO Ni(II) spin states & tamed 3d-TM metal NMR
    mol = gto.M(atom="Ni 0 0 0; Cl 2.27 0 0; Cl -2.27 0 0; Cl 0 2.27 0; Cl 0 -2.27 0",
                basis="def2-tzvp", charge=-2, spin=2, verbose=0)
    with TenXCV7.v7_1_tm(mol) as tx:
        res = tx.kernel()                        # optional: tx.kernel(dm0=dm_pbe) for 3d-TM warm-start
        print(f"v7.1-TM E_tot = {res.e_tot:.10f} Ha (MR-OS-Ring={res.e_c_mr_os:+.6f})")
    ```

=== "Periodic `System.tenxc_v7()` & `tenxc_v7_tm()`"

    ```python
    import numpy as np
    from loupdft.system import System

    a = 10.26  # Bohr
    cell = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    with System(
        cell=cell,
        species=["Si_ONCV_PBE-1.1.upf"],
        atom_species=[0, 0],
        frac=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        ecut=24.0,
        kmesh=(4, 4, 4),
        symmetry=False,
        nbands=16,
        xc="r2scan",
    ) as s:
        assert s.scf()["converged"]
        # Pure LR-only TenXC v7.1: SEX-1shot (0 outer DDH loops) + Bloch-ISDF Full-PGG (omega_lo=0.45) + rSE(inf)
        r = s.tenxc_v7()
        print(f"v7.1 E_tot = {r['e_tot']:.8f} Ha/cell, SEX-1shot gap = {r['gap_sex_1shot'] * 27.211386:.3f} eV")

        # For 3d cathodes, itinerant magnets, or 3d coordination polymers: add zero-sigma^2 MR-OS-Ring:
        # r_tm = s.tenxc_v7_tm()
    ```

### Molecular `TenXC.v4` / `TenXC.v6` (Closed-Shell, Open-Shell 3d-TM, Diffuse Anions & Rings)

=== "Closed-Shell `TenXC.v4`"

    ```python
    from pyscf import gto
    from loupdft.tenxc import TenXC

    mol = gto.M(
        atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586",
        basis="def2-tzvp",
        verbose=0,
    )

    # Locked TenXC.v4 preset (ITYH sr-r2SCAN, mu=0.42, auto def2-tzvp-rifit, vv10_scale=0.0)
    tx = TenXC.v4(mol)
    e_tot = tx.kernel()

    print(f"Converged: {tx.converged} in {tx.cycles} cycles")
    print(f"E_tot    = {tx.e_tot:.10f} Ha  (E_base = {tx.e_base:.10f} Ha)")
    print(f"LR-dRPA  = {tx.e_c_drpa:.10f} Ha  SR-OS = {tx.e_c_sr_os:.10f} Ha  SR-SS = {tx.e_c_sr_ss:.10f} Ha")
    print("Timings (s):", {k: round(v, 4) for k, v in tx.timings.items()})
    ```

=== "Open-Shell 3d-TM (`UKS` / `ROKS` + Stability)"

    ```python
    from pyscf import gto
    from loupdft.tenxc import TenXC

    # Sextet FeO+: auto ROKS->UKS warm-start + GPU orbital-Hessian stability + active 3s3p semicore
    feo = gto.M(atom="Fe 0 0 0; O 0 0 1.64", basis="def2-tzvp", charge=1, spin=5, verbose=0)
    tx = TenXC.v4(feo, scf_solver="auto", warm_start="auto", stability_check="auto")
    e_tot = tx.kernel()
    print(f"E_tot = {e_tot:.10f} Ha, <S^2> = {tx.s2:.4f} (ideal {tx.s2_ideal:.2f}), stable = {tx.scf_stable}")

    # Optional: restricted open-shell (ROKS, exact spin purity, automatic semicanonical post-SCF)
    tx_ro = TenXC.v4(feo, restricted_open=True)
    e_ro = tx_ro.kernel()

    # Optional: kappa=1.45 for small-gap multireference organometallics (e.g. Fe(CO)5)
    # tx_k = TenXC.v4(feco5_mol, kappa=1.45)
    ```

=== "Diffuse Anion + Opt-In `sr_corr='sr_pbe'` & UKS `AC-SOSEX`"

    ```python
    from pyscf import gto
    from loupdft.tenxc import TenXC

    # Auto-selects diffuse def2-tzvpd-rifit; sr_corr="sr_pbe" avoids UEG tail bias & double-counting with SOSEX
    f_anion = gto.M(atom="F 0 0 0", basis="def2-tzvpd", charge=-1, spin=0, verbose=0)
    tx_f = TenXC.v4(f_anion, sr_corr="sr_pbe", xring="sosex")
    e_f = tx_f.kernel()

    # Open-shell radical with GPU UKS AC-SOSEX (or xring="axk")
    oh = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="def2-tzvpd", spin=1, verbose=0)
    tx_oh = TenXC.v4(oh, sr_corr="sr_pbe", xring="sosex")
    e_oh = tx_oh.kernel()
    print(f"OH* dRPA={tx_oh.e_c_drpa:.8f}, AC-SOSEX={tx_oh.e_c_xring:.8f} Ha")
    ```

### Periodic `System.tenxc_v5()` (Semiconductors, Oxides & Metals)

=== "Semiconductor / Insulator (DDH + `chi_quad`)"

    ```python
    import numpy as np
    from loupdft.system import System

    a = 10.26  # Bohr
    cell = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    with System(
        cell=cell,
        species=["Si_ONCV_PBE-1.1.upf"],
        atom_species=[0, 0],
        frac=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        ecut=24.0,
        kmesh=(4, 4, 4),
        symmetry=False,          # full uniform k-mesh required for periodic TenXC
        nbands=16,
        xc="r2scan",
    ) as s:
        assert s.scf()["converged"]
        res = s.tenxc_v5()       # default: omega=0.25, sr_c="r2scan_drpa", a_lr_scf="ddh", include_exx_quadrupole=True

    print(f"E_tot = {res['e_tot']:.8f} Ha/cell, gap = {res['gap'] * 27.211386:.3f} eV")
    print(f"eps_inf = {res['eps_inf']}, a_lr_scf = {res['a_lr_scf_used']:.4f}, e_x_lr_quad = {res['e_x_lr_quad']:.6f} Ha")
    ```

=== "False-Metal 3d-TM Oxide (`ddh_escape_false_metal`)"

    ```python
    # On correlated AFM oxides where the semilocal parent is a false metal (e.g. compressed NiO or cubic LiMn2O4):
    # ddh_escape_false_metal=True runs a single a_seed=0.20 trial and keeps it only if a stable gap opens.
    res_oxide = s_nio.tenxc_v5(ddh_escape_false_metal=True)
    # Or seed DDH iter 0 explicitly:
    # res_oxide = s_nio.tenxc_v5(ddh_init_alpha=0.20)
    ```

=== "Metal (Auto `a_lr_scf=0`, Drude $\omega_p^2$)"

    ```python
    # Converge a smeared metal parent (e.g. smearing="fermi-dirac", smearing_width=0.02, symmetry=False)
    res_metal = s_li.tenxc_v5()
    # Metallic Drude plasma frequency automatically triggers a_lr_scf_used == 0.0 and Harl-Kresse hw == 0.0:
    print("a_lr_scf =", res_metal["a_lr_scf_used"], "omega_p2 (Ha^2) =", res_metal["omega_p2"])
    ```

### Correlated GIAO-TenXC NMR, $\kappa$-Regularization, Solvation, and Open-Shell pNMR

=== "One-Call & Solvated Correlated NMR"

    ```python
    from loupdft.molecular_nmr import shielding
    from loupdft.solvation import ImplicitSolvent

    syms = ["C", "O"]
    pos = [(0.0, 0.0, -0.646), (0.0, 0.0, 0.484)]

    # Gas-phase analytic GPU correlated TenXC.v4-FULL shielding (pcSseg-2)
    sigma, iso = shielding(syms, pos, xc="tenxc", basis="pcSseg-2", device="native")

    # Implicitly solvated correlated TenXC.v4 shielding (C-PCM, IEF-PCM, SMD, ddCOSMO, or Thole PE / MACE-POLAR)
    sigma_aq, iso_aq = shielding(
        syms, pos, xc="tenxc", basis="pcSseg-2", device="native",
        solvent=ImplicitSolvent("cpcm", eps=78.355),
    )

    # Small-gap 3d-TM complex with analytic kappa-regularized SR-MP2 (e.g. kappa=1.0..1.45)
    # sigma_tm, iso_tm = shielding(tm_syms, tm_pos, xc="tenxc", basis="pcSseg-2",
    #                              device="native", scf_options={"kappa": 1.0})
    ```

=== "Low-Level `TenXC.v4` Correlated GIAO & `kappa_mp2`"

    ```python
    from pyscf import gto
    from loupdft.tenxc import TenXC

    mol = gto.M(atom="C 0 0 -0.646; O 0 0 0.484", basis="def2-tzvp", verbose=0)
    tx = TenXC.v4(mol, grid_level=4, conv_tol=1e-11, conv_tol_grad=1e-8)
    tx.kernel()

    # Exact analytic GPU correlated GIAO shielding (LR-dRPA + SR-OS/SS-MP2 + Z-vectors)
    sig_full, parts = tx.giao_shielding(correlated=True, return_parts=True)
    # Override kappa without rerunning SCF (e.g. compare unregularized vs kappa=1.45):
    sig_k145 = tx.giao_shielding(correlated=True, kappa_mp2=1.45)
    print("GKS iso (ppm): ", parts["gks"].trace(axis1=1, axis2=2) / 3.0)
    print("Corr shift:    ", parts["corr"].trace(axis1=1, axis2=2) / 3.0)
    print("Timings (s):   ", parts["timings"])
    ```

=== "Open-Shell UKS Correlated Hyperfine & Curie pNMR"

    ```python
    from pyscf import gto
    from loupdft.tenxc import TenXC

    rad = gto.M(atom="N 0 0 0; O 1.098 0 0.463; O -1.098 0 0.463", basis="def2-tzvp", spin=1, verbose=0)
    tx = TenXC.v4(rad, grid_level=4, conv_tol=1e-11, conv_tol_grad=1e-8)
    tx.kernel()

    # Relaxed correlated Fermi-contact (A_FC) & spin-dipole (A_SD) hyperfine tensors
    hf = tx.hyperfine_coupling(correlated=True)
    print("A_FC (MHz):", hf["a_fc_mhz"], "(corr shift:", hf["a_fc_corr_mhz"], ")")

    # Total correlated Curie pNMR shielding (reuses relaxed correlated 1-RDM automatically)
    pnmr = tx.pnmr_shielding(temperature=298.15, correlated=True)
    print("iso_orb:", pnmr["iso_orb"], "iso_fc:", pnmr["iso_fc"], "iso_total:", pnmr["iso_total"])
    ```

### Legacy `TenXC.screened`, `response_gpus`, and `tools/mgpu_bench.py`

=== "Opt-In `TenXC.screened` & `response_gpus`"

    ```python
    from pyscf import gto
    from loupdft.tenxc import TenXC

    mol = gto.M(atom="O 0 0 0; H 0 0 0.97", charge=-1, basis="def2-svp", verbose=0)

    # Legacy screened preset (t = 0.75); SCF/fits stay on GPU 0, quadrature nodes split across GPUs 0 and 1
    tx = TenXC.screened(mol, response_gpus=[0, 1], rpa_f32=True)
    e_tot = tx.kernel()
    for stage, info in tx.response_layout.items():
        print(stage, info["backend"], f"devices={info['devices']}", info["precision"], f"wall={info['wall_s']:.4f}s")
    ```

=== "Multi-GPU Response Benchmark (`tools/mgpu_bench.py`)"

    ```bash
    # Single-GPU cold + warm screened smoke benchmark
    python tools/mgpu_bench.py tenxc_smoke.json --gpus 1 --cases tenxc_smoke

    # Distinct multi-GPU benchmark on 43-atom ala4/def2-TZVP (requires 2 visible GPUs)
    python tools/mgpu_bench.py tenxc_ala4.json --gpus 1,2 --cases ala4_tenxc
    ```

### Molecular `TenXC` Constructor and Preset Parameter Reference

All 51 parameters of `TenXC.__init__` verified directly against `loupdft/tenxc.py`:

| Parameter | Base `TenXC` Default | `TenXC.v4` Value | `TenXC.screened` Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `omega` | `0.42` | `0.42` *(fixed)* | `0.42` *(fixed)* | Range-separation parameter $\mu$ in $\mathrm{bohr}^{-1}$ ($0 < \omega < \infty$). |
| `a_lr_scf` | `1.0` | `1.0` *(fixed)* | `1.0` *(fixed)* | Long-range exact exchange fraction in Tier-1 SCF ($[0, 1]$). |
| `a_sr` | `0.0` | `0.5` *(fixed)* | `0.5` *(fixed)* | Target short-range exact exchange fraction ($[0, 1]$). |
| `a_sr_scf` | `None` (`= a_sr`) | `0.5` *(fixed)* | `0.0` *(fixed)* | Tier-1 SCF short-range exact exchange fraction ($[0, 1]$). |
| `sr_x` | `"chg"` | `"r2scan_ityh"` *(fixed)* | `"r2scan"` *(fixed)* | Short-range exchange: `"chg"`, `"hjs"`, `"r2scan"`, or `"r2scan_ityh"`. |
| `sr_corr` | `"drpa"` | `"drpa"` *(overrideable)* | `"drpa"` *(fixed)* | `"drpa"` includes beyond-dRPA UEG complement; `"sr_pbe"` omits it. |
| `c_sr_scale` | `1.0` | `0.5` *(fixed)* | `0.5` *(fixed)* | Weight on semilocal short-range correlation. |
| `c_sr_os` | `0.0` | `0.50` *(fixed)* | `0.5` *(fixed)* | Weight on opposite-spin MP2 correlation. |
| `c_sr_ss` | `0.0` | `0.25` *(overrideable)* | `0.0` *(fixed)* | Weight on same-spin MP2 correlation (non-zero activates `mp2_exact`). |
| `sr_mp2_mode` | `"sr"` | `"sr_cross"` *(fixed)* | `"sr_cross"` *(fixed)* | `"sr"` (unpruned $\mathrm{erfc}$ fit) or `"sr_cross"` ($\text{full} - \text{lr}$). |
| `kappa` | `0.0` | `0.0` *(overrideable)* | `0.0` *(fixed)* | Lee–Head-Gordon $\kappa$ regularizer for SR-MP2 ($\kappa = 1.0\text{–}1.45$ opt-in for 3d-TM). |
| `n_laplace` | `10` | `10` *(unused)* | `10` *(fixed)* | Active-gap Laplace nodes when `mp2_exact=False` (`0` uses frequency nodes). |
| `mp2_exact` | `False` | `True` *(fixed)* | `False` *(fixed)* | Exact canonical OS+SS RI-MP2 (modes 7/8, zero quadrature error). |
| `frozen_core` | `False` | `True` *(fixed)* | `True` *(fixed)* | Freeze core orbitals (`num_core_orbitals`, active 3s3p on K–Zn) in post-SCF correlation. |
| `ncore` | `None` | `None` *(auto)* | `None` *(auto)* | Explicit frozen-core orbital count override. |
| `lr_compress` | `0.0` | `1e-6` *(fixed)* | `0.0` *(fixed)* | Smooth spectral eigenmode truncation cutoff for `fit_lr`. |
| `lr_prune` | `0.0` | `0.0` *(fixed)* | `1e-6` *(fixed)* | Pivoted-Cholesky shell pruning cutoff for `auxmol_lr` (geometry-discontinuous). |
| `lindep_lr` | `1e-9` | `1e-9` *(fixed)* | `1e-9` *(fixed)* | Linear-dependence threshold on the LR auxiliary metric. |
| `rpa_f32` | `False` | `True` *(overrideable)* | `True` *(overrideable)* | FP32 $B_{ov}$ and response GEMMs (Cholesky/log-det/reductions stay FP64). |
| `rpa_ozaki_slices` | `0` | `0` *(fixed)* | `0` *(fixed)* | `0` = default `gemm_f64` policy; `2..9` = custom Ozaki slices (single FP64 rank only). |
| `nomega` | `24` | `20` *(fixed)* | `20` *(fixed)* | Imaginary-frequency quadrature nodes for `lr-dRPA`. |
| `xring` | `"none"` | `"none"` *(overrideable)* | `"none"` *(fixed)* | Exchange rings: `"none"`, `"sosex"` (AC-SOSEX), or `"axk"` (RKS & UKS). |
| `corr_orbitals` | `"scf"` | `"scf"` *(semicanonical for ROKS)* | `"scf"` *(fixed)* | Post-SCF orbital basis: `"scf"` or `"semicanonical"`. |
| `rse_mode` | `"pt2"` | `"pt2"` *(fixed)* | `"pt2"` *(fixed)* | Singles energy added to `e_tot`: `"pt2"` (`e_c_rse`) or `"resum"` (`e_c_rse_resum`). |
| `auxbasis` | `"def2-universal-jkfit"` | `"def2-universal-jkfit"` *(overrideable)* | `"def2-universal-jkfit"` *(fixed)* | Full-Coulomb SCF auxiliary basis. |
| `auxbasis_lr` | `None` (`= auxbasis`) | `None` (`= auxbasis`) | `"def2-universal-jkfit"` *(fixed)* | Long-range SCF auxiliary basis. |
| `auxbasis_corr` | `None` | `"auto"` *(overrideable)* | `None` *(fixed)* | Decoupled correlation RI-fit (`"auto"` maps `def2-*[d]` via `_RIFIT_MAP`). |
| `auto_etb` | `True` | `True` | `True` *(rejected if ill-conditioned)* | Auto-switch SCF fit to `"etb"` if $\lambda_{\min}(S) < 10^{-7}$. |
| `grid_level` | `3` | `3` *(overrideable)* | `3` *(fixed)* | Fine PySCF Becke grid level. |
| `coarse_grid_level` | `None` | `0` *(overrideable)* | `0` *(overrideable)* | Early-SCF coarse Becke grid level. |
| `coarse_switch` | `1e-2` | `1e-2` | `1e-2` | Commutator threshold for switching coarse $\to$ fine grid. |
| `single_switch` | `None` | `3.0e-5` *(overrideable)* | `0.01` *(overrideable)* | Commutator threshold for switching FP32 $\to$ FP64 SCF (`None` = pure FP64). |
| `conv_tol` | `1e-9` | `1e-9` *(overrideable)* | `1e-9` *(overrideable)* | SCF energy tolerance (Ha). |
| `conv_tol_grad` | `None` ($\sqrt{\text{conv\_tol}}$) | `None` *(overrideable)* | `None` *(overrideable)* | SCF commutator $\lVert[F, D]\rVert_\infty$ tolerance. |
| `max_cycle` | `80` | `80` *(overrideable)* | `80` *(overrideable)* | Maximum DIIS SCF cycles (or Newton macro-cycles when `scf_solver="newton"`). |
| `unrestricted` | `None` (`mol.spin != 0`) | `None` *(overrideable)* | `False` | Force spin-unrestricted UKS (including broken-symmetry singlets). |
| `restricted_open` | `False` | `False` *(overrideable)* | `False` | Guest–Saunders ROKS with automatic semicanonical post-SCF correlation. |
| `level_shift` | `0.0` | `0.0` | `0.0` | Initial virtual level shift (Ha) for UKS/ROKS SCF (adaptive backoff on oscillation). |
| `scf_solver` | `"auto"` | `"auto"` *(overrideable)* | `"auto"` | `"auto"` (DIIS $\to$ CIAH Newton fallback when `max_cycle > 1`), `"diis"`, or `"newton"`. |
| `warm_start` | `"auto"` | `"auto"` *(overrideable)* | `"auto"` | `"auto"` (coarse Fermi-smeared PBE + ROKS pre-cond on d/f metals), `"semilocal"`, or `"none"`. |
| `stability_check` | `"auto"` | `"auto"` *(overrideable)* | `"auto"` | GPU orbital-Hessian stability analysis (`"auto"` = d/f metals, `True`, `False`). |
| `max_stability_follow` | `5` | `5` | `5` | Maximum negative stability-mode descents via CIAH Newton. |
| `vv10_scale` / `vv10_b` / `vv10_c` / `vv10_grid_level` | `0.0` / `6.0` / `0.0093` / `1` | `0.0` *(overrideable)* / `15.0` / `0.0093` / `1` | `0.0` / `6.0` / `0.0093` / `1` | Optional native GPU VV10 nonlocal correlation scaling, parameters, and NLC grid level. |
| `neural_xc_hook` | `None` | `None` | `None` *(fixed)* | Optional short-range residual callback `fn(dm, grid) -> (e_nl, v_nl)`. |
| `solvent` / `embedding` | `None` / `None` | `None` *(overrideable)* | `None` / `None` | Optional `ImplicitSolvent` and/or `Embedding` (Thole PE / MACE-POLAR) hooks. |
| `verbose` | `False` | `False` *(overrideable)* | `False` *(overrideable)* | Print per-cycle SCF energies, commutator norms, and stability updates. |
| `response_gpus` | `None` *(kw-only)* | `None` *(unsupported with `mp2_exact`)* | `None` *(overrideable)* | Explicit GPU count/ordinals for in-core quadrature-node partitioning. |

---

## Known Limits, Scope, and Active Directions

- **Analytic nuclear gradients & periodic forces/stress:**
  - **Built for dense-RI molecular `TenXC v6` & `TenXC v7.1`:** `loupdft/tenxc_grad.py` provides exact GPU analytic nuclear gradients for dense-RI `TenXC.v6` (`xring="sosex"|"axk"`, RKS & UKS, `< 1e-7 Ha/Bohr` vs. FD), and `loupdft/tenxc_v7_grad.py` provides exact GPU Tier-1 SCF (`RKS`/`UKS`, `< 1e-8 Ha/Bohr`) and Tier-2 correlated (`RKS`, `mr_mode="diff"|"ring"|"none"`, `< 1e-7 Ha/Bohr`) analytic nuclear gradients (`lr_compress=0.0`).
  - **Not yet built:** Molecular AO-LS-THC analytic nuclear gradients, UKS Tier-2 correlated `TenXCV7` gradients, solvated/embedded correlated `TenXCV7` gradients/NMR, and periodic `System.tenxc_*` post-SCF forces or cell stress. Analytic Kohn–Sham molecular gradients (`loupdft/gto_grad.py`) and periodic forces/stress (`System.forces()`/`stress()`) remain available on the KS engines.
- **3d-TM open-shell SCF initial guesses in `TenXCV7`:** Default `minao` DIIS can trap high-symmetry open-shell 3d-TM complexes (`Fe(H2O)6^2+`, `FeO+`, `Ni(NH3)4^2+`) in excited $d$-configurations; pass a semilocal warm-start density via `tx.kernel(dm0=dm_pbe)` to reach the true ground state reliably.
- **Periodic `TenXC v7.1` exclusion of unresummed MP2 & single-GPU scope:** Unresummed $\sigma^2 = 4.0$ `OS-MP2_diff` is deliberately excluded from `System.tenxc_v7()` (falsified on 3d solids); use pure LR-only `System.tenxc_v7()` or zero-$\sigma^2$ `System.tenxc_v7_tm()`. For strongly polarizable open-shell cathodes such as delithiated `CoO2`, pass `sex_mode="scf", max_sex_iter=5` to relax `rSE`. Periodic `System.tenxc_v4()`/`v5()`/`v6()`/`v7()` run on a **single GPU** (`!s.comm && !s.kwindows`, with optional multi-GPU `response_gpus` in `v6` xring) and require norm-conserving pseudopotentials, reciprocal-space projectors, and a full uniform $\mathbf{k}$-mesh (`symmetry=False`).
- **Legacy `TenXC.v4` opt-in chemistry knobs & correlated NMR constraints:** In `TenXC.v4`, `kappa=0.0` and `sr_corr="drpa"` remain the locked defaults (`kappa=1.0..1.45` opt-in for 3d-TM; `sr_corr="sr_pbe"` opt-in for anions/xring). Closed-shell `TenXC.v4` correlated NMR (`loupdft/tenxc_nmr.py`) requires `a_lr_scf == 1.0`, `sr_mp2_mode == "sr_cross"`, `xring == "none"`, and `current_response=False` (use `TenXCV7` `giao_shielding(tx, current_mgga=True)` for correlated Dobson current-mGGA NMR); open-shell UKS correlated NMR/hyperfine/pNMR (`loupdft/tenxc_nmr_uks.py`) requires UKS orbitals, `a_sr == a_sr_scf`, `corr_orbitals == "scf"`, `kappa == 0.0`, `vv10_scale == 0.0`, and gas phase.
- **Multi-GPU placement limits & AMD ROCm / HIP parity:** Molecular `TenXC`/`TenXCV7` requires stored dense $B$ (incompatible with `LOUPDFT_GTO_DIRECT=1` and `LOUPDFT_GTO_FIT=local`). All TenXC v4–v7.1 CUDA/HIP translation units compile with 0 warnings and 0 undefined symbols under ROCm 7.2.4 HIP (`gfx90a,gfx942,gfx1100`), while physical AMD hardware numerical parity remains pending.

---

## Literature References

For the complete bibliography across all LoupDFT modules, see [Literature & Citations](reference/papers.md) and [Solvation & QM/MACE Sources](PAPER_SOURCES_SOLVATION.md). Foundational sources cited directly in TenXC code and validation:

- **Range-separated Coulomb integrals & auxiliary fits:**
    - P. M. W. Gill & R. D. Adamson, *Chem. Phys. Lett.* **261**, 105 (1996); R. Ahlrichs, *Phys. Chem. Chem. Phys.* **8**, 3072 (2006) (range-separated Rys quadrature).
    - F. Weigend, M. Häser, H. Patzelt & R. Ahlrichs, *Chem. Phys. Lett.* **294**, 143 (1998); A. Hellweg et al., *Theor. Chem. Acc.* **117**, 587 (2007); D. Rappoport & F. Furche, *J. Chem. Phys.* **133**, 134105 (2010) (valence & diffuse `def2-*d-rifit` correlation fits).
- **Short-range exchange, complementary correlation, and VV10 / rVV10:**
    - P. M. W. Gill, R. D. Adamson & J. A. Pople, *Mol. Phys.* **88**, 1005 (1996); A. Savin (Elsevier, 1996); J. Toulouse, F. Colonna & A. Savin, *Phys. Rev. A* **70**, 062505 (2004).
    - H. Iikura, T. Tsuneda, T. Yanai & K. Hirao, *J. Chem. Phys.* **115**, 3540 (2001) (ITYH short-range exchange attenuation).
    - J. W. Furness, A. D. Kaplan, J. Ning, J. P. Perdew & J. Sun, *J. Phys. Chem. Lett.* **11**, 8208 (2020) ($\mathrm{r}^2\mathrm{SCAN}$ meta-GGA).
    - E. Goll, H.-J. Werner & H. Stoll, *Phys. Chem. Chem. Phys.* **7**, 3917 (2005); W. Zhu, J. Toulouse, A. Savin & J. G. Ángyán, *J. Chem. Phys.* **132**, 244108 (2010) (short-range PBE & complementary dRPA correlation).
    - J.-D. Chai & M. Head-Gordon, *J. Chem. Phys.* **128**, 084106 (2008) (CHG); T. M. Henderson, B. G. Janesko & G. E. Scuseria, *J. Chem. Phys.* **128**, 194105 (2008) (HJS); J. P. Perdew & Y. Wang, *Phys. Rev. B* **45**, 13244 (1992) (PW92 QMC & RPA UEG).
    - O. A. Vydrov & T. Van Voorhis, *J. Chem. Phys.* **133**, 244103 (2010) (VV10); R. Sabatini, T. Gorni & S. de Gironcoli, *Phys. Rev. B* **87**, 041108(R) (2013) (periodic $O(N\log N)$ rVV10).
- **Fifth-rung correlation, ROKS/stability, and numerical linear algebra:**
    - J. Toulouse et al., *Phys. Rev. Lett.* **102**, 096404 (2009); H. Eshuis, J. Yarkony & F. Furche, *J. Chem. Phys.* **132**, 234114 (2010) (RI-dRPA Sylvester determinant).
    - G. Jansen, R.-F. Liu & J. G. Ángyán, *J. Chem. Phys.* **133**, 174106 (2010) (AC-SOSEX); J. E. Bates & F. Furche, *J. Chem. Phys.* **139**, 171103 (2013) (AXK).
    - X. Ren, A. Tkatchenko, P. Rinke & M. Scheffler, *Phys. Rev. Lett.* **106**, 153003 (2011); X. Ren et al., *Phys. Rev. B* **88**, 035120 (2013); J. Klimeš et al., *J. Chem. Phys.* **143**, 102816 (2015) (semicanonical/metallic rSE).
    - S. Grimme, *J. Chem. Phys.* **118**, 9095 (2003) (SCS-MP2); Y. Jung et al., *J. Chem. Phys.* **121**, 9793 (2004) (Laplace SOS-RI-MP2); J. Lee & M. Head-Gordon, *J. Chem. Theory Comput.* **14**, 5203 (2018) ($\kappa$-regularized MP2).
    - P. J. Knowles, J. S. Andrews, R. D. Amos, N. C. Handy & J. A. Pople, *Chem. Phys. Lett.* **186**, 130 (1991) (ROKS semicanonical post-SCF); K. Pierloot, Q. M. Phung & A. Domingo, *J. Chem. Theory Comput.* **13**, 537 (2017) (3d-TM 3s3p semicore).
    - R. Seeger & J. A. Pople, *J. Chem. Phys.* **66**, 3045 (1977); R. Bauernschmitt & R. Ahlrichs, *J. Chem. Phys.* **104**, 9047 (1996) (orbital-Hessian stability).
    - G. H. Golub & J. H. Welsch, *Math. Comp.* **23**, 221 (1969); NIST DLMF §§19.12, 22.4, 22.5, 22.13; K. Ozaki et al., *Numer. Algorithms* **59**, 95 (2012); H. Ootomo, K. Ozaki & R. Yokota, *Int. J. High Perform. Comput. Appl.* (2024) (Ozaki Scheme I).
- **Periodic EXX, DDH, G-space RPA, and quadrupole corrections:**
    - J. H. Skone, M. Govoni & G. Galli, *Phys. Rev. B* **89**, 195112 (2014) (self-consistent DDH).
    - L. Lin, *J. Chem. Theory Comput.* **12**, 2242 (2016) (ACE); W. Hu, L. Lin & C. Yang, *J. Chem. Theory Comput.* **13**, 5458 (2017) (PW occupied-subspace Pulay DIIS).
    - M. Gajdoš, K. Hummer, G. Kresse, J. Furthmüller & F. Bechstedt, *Phys. Rev. B* **73**, 045112 (2006) (optical velocity & degenerate intraband manifold).
    - J. Harl & G. Kresse, *Phys. Rev. B* **77**, 045136 (2008); *Phys. Rev. B* **81**, 115126 (2010), Sec. II.C (periodic RPA & metallic $\mathbf{q}\to\mathbf{0}$ treatment).
    - P. Broqvist, A. Alkauskas & A. Pasquarello, *Phys. Rev. B* **80**, 085114 (2009); P. Carrier, S. Rohra & A. Görling, *Phys. Rev. B* **75**, 205126 (2007); J. Spencer & A. Alavi, *Phys. Rev. B* **77**, 193110 (2008); R. Sundararaman & T. A. Arias, *Phys. Rev. B* **87**, 165122 (2013) (EXX zero-mode & quadrupole finite-size corrections).
    - N. Marzari & D. Vanderbilt, *Phys. Rev. B* **56**, 12847 (1997); R. Resta, *Phys. Rev. Lett.* **80**, 1800 (1998) (quantum metric / cumulant).
- **Correlated GIAO NMR, c-mGGA, hyperfine, Curie pNMR, and solvation:**
    - J. Gauss, *J. Chem. Phys.* **99**, 3629 (1993); J. Gauss & J. F. Stanton, *J. Chem. Phys.* **104**, 2574 (1996); S. Loibl & M. Schütz, *J. Chem. Phys.* **137**, 084107 (2012) (RI/DF GIAO-MP2).
    - A. M. Burow, J. E. Bates, F. Furche & H. Eshuis, *J. Chem. Theory Comput.* **10**, 180 (2014) (RI-dRPA analytic response & 1-RDM).
    - G. L. Stoychev, A. A. Auer & F. Neese, *J. Chem. Theory Comput.* **14**, 4756 (2018) (GIAO double-hybrid DFT); M. Bühl, *Chem. Phys. Lett.* **267**, 251 (1997) (3d-TM NMR correlation).
    - J. F. Dobson, *J. Chem. Phys.* **98**, 8870 (1993); C. Holzer & Y. J. Franzke, *J. Chem. Phys.* **157**, 204102 (2022) (c-mGGA current response).
    - F. Neese, *J. Chem. Phys.* **118**, 3939 (2003); S. Kossmann & F. Neese, *J. Chem. Theory Comput.* **6**, 2325 (2010) (relaxed correlated hyperfine couplings).
    - T. O. Pennanen & J. Vaara, *J. Chem. Phys.* **128**, 044115 (2008); M. Kaupp & F. H. Köhler, *Coord. Chem. Rev.* **253**, 2376 (2009) (Kurland–McGarvey / Curie pNMR).
    - D. M. York & M. Karplus, *J. Phys. Chem. A* **103**, 11060 (1999); A. W. Lange & J. M. Herbert, *J. Chem. Phys.* **133**, 244111 (2010); E. Cancès, Y. Maday & B. Stamm, *J. Chem. Phys.* **139**, 054111 (2013); J. M. Olsen, K. Aidas & J. Kongsted, *J. Chem. Theory Comput.* **6**, 3721 (2010).
- **TenXC v7.1 LR-ph-Dyson, UEG, $\sigma^2$-MP2, THC & Bloch-ISDF:**
    - M. Petersilka, U. J. Gossmann & E. K. U. Gross, *Phys. Rev. Lett.* **76**, 1212 (1996) (PGG exchange kernel).
    - T. Olsen & K. S. Thygesen, *Phys. Rev. B* **86**, 081103(R) (2012) (rALDA kernel stability floor).
    - S. Paziani, S. Moroni, P. Gori-Giorgi & G. B. Bachelet, *Phys. Rev. B* **73**, 155111 (2006) (long-range UEG QMC correlation).
    - J. Shee, M. Loipersberger, A. Rettig, J. Lee & M. Head-Gordon, *J. Phys. Chem. Lett.* **12**, 12084 (2021) ($\sigma^2$-regularized MP2).
    - E. G. Hohenstein, R. M. Parrish & T. J. Martínez, *J. Chem. Phys.* **137**, 044103 (2012); R. M. Parrish et al., *J. Chem. Phys.* **137**, 224106 (2012) (least-squares tensor hypercontraction, LS-THC).
    - J. Lu & L. Ying, *J. Comput. Phys.* **302**, 329 (2015); W. Hu, L. Lin & C. Yang, *J. Chem. Theory Comput.* **13**, 5420 (2017) (interpolative separable density fitting, ISDF).
- **Benchmarks & counterpoise:**
    - S. F. Boys & F. Bernardi, *Mol. Phys.* **19**, 553 (1970); L. Goerigk et al., *Phys. Chem. Chem. Phys.* **19**, 32184 (2017) (GMTKN55); J. Řezáč, K. E. Riley & P. Hobza, *J. Chem. Theory Comput.* **7**, 2427 (2011) (S66).
