---
description: GPU-native fifth-rung TenXC v8 functional for molecules and periodic solids — formulation, analytic GIAO NMR, molecular & periodic nuclear gradients/stress, benchmarks, and Python usage.
---

<!-- POLICY: This page documents ONLY the newest TenXC version (currently TenXC v8). Replace rather than append legacy version sections on future releases. -->

# TenXC v8: GPU-Native Fifth-Rung Functional

**TenXC v8** is LoupDFT's unified C++20/CUDA/HIP fifth-rung electronic-structure functional across both **isolated molecules** (`loupdft.tenxc_v7`) and **periodic solids** (`System.tenxc_v7()`, `System.tenxc_v7_tm()`). It eliminates every $O(N^5)$ canonical same-spin MP2 and exchange-ring contraction in favor of strictly-$O(N^3)/O(N^4)$ cusp-free three-range correlation, delivering coupled-cluster-class accuracy across main-group thermochemistry, noncovalent dispersion, 3d transition metals, gas-phase NMR, and periodic insulators/cathodes on a single workstation GPU.

---

## 1. Molecular TenXC v8 (`TenXCV7.v8` & `TenXCV7.v8_tm`)

### Three-Range Cusp-Free Formulation

In `loupdft/tenxc_v7.py`, `src/operators/xc_sr_v7.hpp`, and `src/operators/gto_dyson_rpa.{hpp,cu}`, the electron–electron Coulomb interaction is partitioned into three smooth regimes $(\omega_x, \omega_{\mathrm{lo}}, \omega_{\mathrm{hi}})$ with **zero $r_{12} \to 0$ Coulomb cusp in the wavefunction correlation channels** (enabling rapid basis-set convergence at `def2-TZVP`, `def2-QZVP`, and `pcSseg-2`):

$$
E_{xc}^{\mathrm{v8}} =
(1 - a_{\mathrm{sr}})\,E_x^{\text{SR-ITYH-r}^2\text{SCAN}}(\omega_x)
+ a_{\mathrm{sr}}\,E_x^{\mathrm{HF}}
+ (1 - a_{\mathrm{sr}})\,E_x^{\mathrm{HF,LR}}(\omega_x)
+ E_c^{\text{SR-v8}}(\omega_{\mathrm{lo}}, \omega_{\mathrm{hi}}; \beta)
+ E_c^{\text{LR-Dyson}}(\omega_{\mathrm{lo}}; f_x^{\text{Iso-PGG}})
+ E_c^{\text{MR-LogRPA}}(\omega_{\mathrm{lo}}, \omega_{\mathrm{hi}}; \beta)
+ E_c^{\text{1A-i,SOSEX}}(\omega_{\mathrm{lo}}).
$$

Because Tier-1 self-consistent SCF uses the exact target exchange operator $a_{\mathrm{sr}} K + (1 - a_{\mathrm{sr}}) K^{\mathrm{LR}}(\omega_x)$ and exact UEG-matched short-range correlation $E_c^{\text{SR-v8}}$, Brillouin's theorem gives $E_c^{\mathrm{rSE}} = 0$ cleanly with no orbital-mismatch singles correction.

1. **Universal $\beta$-Scaled 3D-UEG Short-Range Correlation (`src/operators/xc_sr_v7.hpp`):**
   Scales spin-polarized $\mathrm{r}^2\mathrm{SCAN}$ correlation by a strictly positive, smooth $C^\infty$ 3D-UEG attenuation factor calibrated directly to Paziani–Moroni–Gori-Giorgi–Bachelet (2006) LR-UEG QMC and exact real-frequency Lindhard spectral integrals (`0.0298 mHa/el` RMSE; C++/Python parity `2.43e-16`; exact PW92 UEG sum rule and exact 1-electron zero $\tau = \tau_W, |\zeta| = 1 \implies e_c^{\mathrm{SR}} = 0$).

2. **Long-Range Particle–Hole Dyson Correlation with `Iso-PGG` Kernel (`gto_dyson_rpa.cu`):**
   The closed-shell kernel before density fitting uses the exchange hole of [Petersilka, Gossmann & Gross, *Phys. Rev. Lett.* **76**, 1212 (1996)](https://doi.org/10.1103/PhysRevLett.76.1212), with TenXC's range separation and iso-orbital weights. For the occupied **one-spin** density matrix $\gamma_s(\mathbf r,\mathbf r')=\sum_{i\in\mathrm{occ}}\phi_i(\mathbf r)\phi_i^*(\mathbf r')$ and $\rho_s(\mathbf r)=\gamma_s(\mathbf r,\mathbf r)$,

   $$
   f_x^{\text{Iso-PGG}}(\mathbf r,\mathbf r') =
   -\frac{1}{2}v_{\mathrm{LR}}(|\mathbf r-\mathbf r'|)
   w_{\mathrm{eff}}(\mathbf r)w_{\mathrm{eff}}(\mathbf r')
   \frac{|\gamma_s(\mathbf r,\mathbf r')|^2}{\rho_s(\mathbf r)\rho_s(\mathbf r')}.
   $$

   The last factor is the squared normalized orbital overlap between the two points. For multiple occupied orbitals, $w_{\mathrm{eff}}=w_{\mathrm{iso}}\rho_s^2/(\rho_s^2+\rho_{\mathrm{cut}}^2)$ includes the vacuum switch (`pgg_rho_cut`). For a single doubly occupied orbital the overlap factor is unity and the implementation uses $f_x=-v_{\mathrm{LR}}/2$ directly, without vacuum damping.

   The Olsen–Thygesen (2012) rALDA positivity floor is enforced **strictly inside the neutral dressed matrix** $X(i\omega) = \Pi_0^{1/2}(i\omega) K \Pi_0^{1/2}(i\omega)$ (never clipping raw $K$), preserving exact 1-electron self-correlation freedom ($< 10^{-12}\ \mathrm{Ha}$ on $\mathrm{H}$ and stretched $\mathrm{H}_2^+$), the exact 2-electron singlet theorem ($f_x^{\mathrm{PGG}} = -\frac{1}{2}v_{\mathrm{LR}}$), and exact $100\ \text{Å}$ size consistency.

3. **Zero-$\sigma^2$ Resummed Opposite-Spin `Log-RPA` Mid-Range Correlation (`mr_mode="log_rpa"`):**
   For closed shells, let $\mu_k(V,i\omega)$ be the eigenvalues of $V^{1/2}(\Pi_\alpha+\Pi_\beta)V^{1/2}$ at imaginary frequency. Each spin supplies half the total polarizability. TenXC applies a scaled trace log (for the underlying direct RPA, see Furche, *J. Chem. Phys.* **129**, 114105 (2008); for range separation, [Toulouse et al., *Phys. Rev. Lett.* **102**, 096404 (2009)](https://doi.org/10.1103/PhysRevLett.102.096404)):

   $$
   \begin{aligned}
   E_c^{\text{MR-LogRPA}}(\beta)
   &= \frac{1}{2\pi}\int_0^\infty d\omega\sum_k
      \left[g_\beta(\mu_k(V_{\mathrm{hi}},i\omega))-g_\beta(\mu_k(V_{\mathrm{lo}},i\omega))\right],\\
   g_\beta(\mu)&=\frac{2}{\beta^2}\left[\ln(1+\beta\mu/2)-\beta\mu/2\right]
     =-\frac{\mu^2}{4}+\frac{\beta\mu^3}{12}+O(\mu^4).
   \end{aligned}
   $$

   The quadratic term retains the $2v_{\mathrm{lo}}v_{\mathrm{mr}}$ cross-term. Subtracting separate same-spin trace logs from a total-spin trace log would already differ at cubic order. For open shells, replace $\mu_k/2$ in the logarithm and linear subtraction by the square roots of the eigenvalues of $M_\alpha^{1/2}M_\beta M_\alpha^{1/2}$, where $M_s=V^{1/2}\Pi_s V^{1/2}$.

4. **Unitarily-Invariant Open-Shell Virtual-Hole LR-AC-SOSEX (`unpaired_sosex="vh_res_w2"`):**
   For open-shell UKS systems ($N_\alpha \neq N_\beta$), adds an exact unitarily-invariant transposed exchange-ring correlation channel $\sum_{k,l}\mathrm{Tr}[A_{kl} B_{kl}]$ acting strictly on the unpaired manifold (`0` on closed-shell RKS, `0` on 1-electron systems, verified exact $100\ \text{Å}$ size-consistent across all 5 dimer classes including ferromagnetic $\mathrm{CH}_3^\uparrow\cdots\mathrm{CH}_3^\uparrow$ and $\mathrm{O}_2\cdots\mathrm{O}_2$).

### Molecular Presets

| Preset | $a_{\mathrm{sr}}$ | $\omega_x$ | $\omega_{\mathrm{lo}}$ | $\omega_{\mathrm{hi}}$ | `mr_mode` ($\beta$) | `unpaired_sosex` | Primary Role |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| **`TenXCV7.v8(mol)`** | `0.40` | `0.35` | `0.45` | `2.60` | `"log_rpa"` (`0.85`) | `"vh_res_w2"` | **Default universal molecular preset:** Blind-15 GMTKN55 WTMAD-2 **`3.797`**, `W4-11*` CBS **`4.68`**, `ALKBDE10` CBS **`4.19`**, Main-16 `pcSseg-2` NMR **`4.67 ppm`** (`¹H 0.126 ppm`), 5 Gas-Phase Exp. Aromatics `¹³C 4.48 ppm` / `¹⁵N 16.65 ppm`. |
| **`TenXCV7.v8_tm(mol)`** | `0.45` | `0.28` | `0.45` | `2.60` | `"log_rpa"` (`1.00`) | `"vh_res_w2"` | **3d transition-metal specialist:** Blind 3d-TM holdout **`11.84 kcal/mol`**, Non-CO Ni(II) `TZ4` **`2.91 kcal/mol`** (`100 Å` size-consistent across high-spin dimers). |

### GPU Engine, GIAO NMR, and Analytic Nuclear Gradients

- **Unified Memory Planner & Single-Pass Fused Tiled RI (`gto_dyson_rpa.cu`, `gto_df.cu`):**
  `PostScfArenaGuard` reclaims `fit_x` immediately after SCF and sizes post-SCF workspaces tightly (exact RI → single-pass fused tiled RI → 2-pass tiled RI → $\Theta$-only AO-LS-THC only when truly cheaper), paired with symmetric lower-triangular `sym_tri` exchange, FP32 `Log-RPA` Dyson (`Max |dE| = 0.17 µHa/at` vs. FP64), and leaf-aligned Nyström tile-LR `Iso-PGG`. Runs 146-atom `C48H98/def2-SVP` in **`51.55 s`** at **`8.40 GiB`** peak VRAM and keeps 218-atom `C72H146/def2-SVP` fully resident on a 20 GiB card (**`182.7 s / 15.63 GiB`**).
- **Native GPU Analytic Correlated GIAO NMR (`loupdft/tenxc_v7_nmr.py`, `src/operators/gto_v7_nmr.cu`):**
  Unified `ralda_mode=2` neutral-$X(i\omega)$ spectral regularization matching the ground-state Dyson energy identically, 1-direction magnetic response streaming, AO-pair-blocked GIAO contractions, `nmr_mag_oz=7` precision (`~1e-13`), zero 4-index tensors, and both dense RI and Theorem-3 AO-LS-THC pullbacks (`current_mgga=False` or Dobson `current_mgga=True`). Verified to **`1.87e-7 ppm`** under `+100 Bohr` gauge shifts and **`4.1e-7–6.6e-6 ppm`** against independent 4-point complex finite-field oracles. Runs `Caffeine/pcSseg-1` in **`137.9 s`** (`sm_89`) / **`159.3 s`** (`sm_86`) and `Cr(CO)6/pcSseg-2` in **`226.2 s`** (`sm_89`).
- **Native GPU Analytic Nuclear Gradients (`loupdft/tenxc_v7_grad.py`):**
  Complete analytic `Iso-PGG` / `Full-PGG` + `Log-RPA` Tier-1 SCF (`RKS`/`UKS`, `< 1e-8 Ha/Bohr`) and Tier-2 correlated (`RKS`, both dense RI and smooth $C^\infty$ AO-LS-THC, **`2.6–9.4e-8 Ha/Bohr`** vs. central FD) gradients, including adaptive frequency-quadrature endpoint chain rules. UKS Tier-2 correlated gradients fail closed cleanly with `NotImplementedError`.

---

## 2. Periodic Plane-Wave TenXC v8 (`System.tenxc_v7` & `System.tenxc_v7_tm`)

Implemented natively on GPU in `src/derived/periodic_dyson_v7.{hpp,cu}`, `src/api/periodic_tenxc_v7.{hpp,cu}`, and `loupdft/periodic_tenxc_v7.py`:

1. **Zero-DDH-Loop `SEX-1shot` & Damped Pulay `SEX-SCF` (`a_sr=0.0` Default):**
   Builds the static screened exchange operator $W_0 = W[\mathrm{r}^2\mathrm{SCAN}]$ ($\omega_x = 0.40$, default $a_{\mathrm{sr}} = 0.0$ for accurate magnetism and improved insulator gaps: Orig-8 gap MAE **`0.269 eV`**, exact `0.00 eV` metallic safeguards on `ReO3`/`Li`/`Al`). Strongly polarizable open-shell cathodes (`CoO2`, `Mn2O4`) support damped Pulay `sex_mode="scf", sex_beta_w=0.5` with honest convergence reporting (`100%` converged across `Li`/`LiCoO2`/`CoO2`/`LiMn2O4`/`Mn2O4`).
2. **Pure LR-Only Bloch-ISDF `Full-PGG` Dyson + Exact Resummed `rSE(∞)` + Optional `MR-OS-Ring`:**
   Zero-parameter Bloch-ISDF `Full-PGG` ($\omega_{\mathrm{lo}} = 0.45$, uniform `nspin=1/2` neutral-$X(i\omega)$ rALDA floor + $\mathbf{q}=\mathbf{0}$ $P_\perp$ projection), exact von Neumann resummed metallic `rSE(∞)`, anisotropic $O(1/V_{\text{super}})$ LR-EXX quadrupole correction, and opt-in zero-$\sigma^2$ periodic `MR-OS-Ring` (`System.tenxc_v7_tm()`, $\omega_{\mathrm{hi}} = 2.20, \alpha = 1.0$) for 3d cathodes and itinerant magnets.
3. **Level-1 / Level-2 IBZ + Bloch-ISDF (`symmetry=True`) `5×–8×` Acceleration:**
   Natively supports irreducible Brillouin-zone parent SCF (`System(..., symmetry=True)`) via GPU Bloch unfolding and verified crystal $\mathbf{k}/\mathbf{q}$ star folding at **`< 0.02 µHa/atom`** exact-FFT parity — running `Si 4×4×4` in **`1.17 s`** total (`sm_89`; `2.23 s` on `sm_86`), `LiCoO2 3×3×3` in **`6.37 s`**, and `LiMn2O4 2×2×2` in **`25.89 s`**.
4. **Production Analytic Periodic Forces & 6-Component Cauchy Stress (`System.tenxc_v7_forces_and_stress()`):**
   Exact coupled-perturbed Sternheimer Z-vector forces and stress across closed-shell and open-shell spin-polarized (`nspin=1/2`), `r2SCAN`, `NLCC`, `real_gamma=0/1`, `SEX-1shot`, Bloch-ISDF `Full-PGG`, `Iso-PGG`, `PGG+UEG`, `dRPA`, head/wings, and zero-$\sigma^2$ `MR-OS-Ring` — verified on **12/12 central-FD gates** at **`1.90e-10..1.51e-7 Ha/Bohr`** and **`4.58e-11..3.40e-8 Ha/Bohr³`**.

---

## 3. Verified Accuracy, Speed & VRAM Benchmarks (`TenXC v8`)

### Molecular Accuracy (Zero Exclusions, Strictly Disjoint Holdouts & Experiment)

| Benchmark Suite | Metric | `PBE0` (GPU) | **`TenXCV7.v8`** | Reference / Notes |
| :--- | :--- | ---: | ---: | :--- |
| **Blind-15 GMTKN55** (`393/393` disjoint rxns) | Goerigk WTMAD-2 / Raw MAE | — | **`3.797` / `4.928 kcal/mol`** | `0` exclusions; `K=15` clustered bootstrap |
| **Dual-Basis `W4-11*`** (`TZVP / QZVP / CBS-NV`) | MAE (kcal/mol) | — | **`9.62 / 6.25 / 4.68`** | `CO -2.14`, `N2 -4.07 kcal/mol` at CBS |
| **Dual-Basis `ALKBDE10`** (`TZVP / QZVP / CBS-NV`) | MAE (kcal/mol) | — | **`7.24 / 4.74 / 4.19`** | Near-zero bias (`MSE +0.13 kcal/mol`) |
| **Dual-Basis `SIE4x4`** (`TZVP / QZVP / CBS-NV`) | MAE (kcal/mol) | — | **`5.08 / 5.41 / 5.46`** | Exact 1e self-correlation freedom |
| **Blind 3d-TM Holdout** (`5/5`) | MAE (kcal/mol) | — | **`13.11`** (`v8_tm`: **`11.84`**) | Open-shell spin & ligand reactions |
| **Non-CO `Ni(II)` `TZ4`** (`def2-TZVP`, 8 states) | MAE (kcal/mol) / GPU Wall | `1.32` (`22.1 s`) | **`5.54`** (`v8_tm`: **`2.91`**, `29.0 s`) | vs. `DF-CCSD(T)` (`30,855 s = 8.57 h` CPU) |
| **Main-16 `pcSseg-2` GIAO NMR** (`25` heavy + `9` `¹H`) | Heavy MAE / `¹H` MAE / Wall | `38.91 / 0.279 ppm` (`3.0 s`) | **`4.67 / 0.126 ppm`** (`43.5 s`) | Beats `GIAO-CCSD` (`5.71 ppm`); `168×` faster than `GIAO-CCSD(T)` (`7,321 s`) |
| **5 Gas-Phase Exp. Hetero-Aromatics** (`pcSseg-2`) | `¹³C` / `¹⁵N` / `¹H` MAE | `10.66 / 36.12 / 0.383 ppm` | **`4.48 / 16.65 / 0.214 ppm`** | Benzene, pyridine, pyrrole, furan, thiophene vs. IUPAC gas-phase exp (`¹⁷O +31.1`, `³³S +24.7`) |
| **Blind Heavy/TM NMR** (`pcSseg-2`, `ralda=2`, RI) | Heavy-14 / `¹H`-5 MAE | — | **`7.66 / 0.198 ppm`** | `Cr(CO)6` exact RI in `226.2 s` (`sm_89`) |

### GPU Speed & Peak VRAM (Single Workstation GPU vs. 24-Core Xeon CPU)

| Workload | Hardware | **`TenXC v8` Wall / Peak VRAM** | Matched Reference Baseline |
| :--- | :--- | ---: | :--- |
| `C36H74 / def2-SVP` (110 at, 874 AO) | 1× RTX 4000 Ada (`20 GiB`) | **`27.22 s` / `7.15 GiB`** | LoupDFT GPU `PBE0`: `11.76 s` · PySCF 24c CPU `PBE0`: `174.67 s` (**`6.4×` faster**) |
| `C48H98 / def2-SVP` (146 at, 1162 AO) | 1× RTX 4000 Ada (`20 GiB`) | **`51.55 s` / `8.40 GiB`** | LoupDFT GPU `PBE0`: `30.59 s` · PySCF 24c CPU `PBE0`: `431.34 s` (**`8.4×` faster**) |
| `C60H122 / def2-SVP` (182 at, 1450 AO) | 1× RTX 4000 Ada (`20 GiB`) | **`106.87 s` / `11.45 GiB`** | LoupDFT GPU `PBE0`: `56.53 s` (exact single-pass fused tiled RI) |
| `C72H146 / def2-SVP` (218 at, 1738 AO) | 1× RTX 4000 Ada (`20 GiB`) | **`182.72 s` / `15.63 GiB`** | Resident 2-pass exact tiled RI on 20 GiB card |
| `Caffeine / pcSseg-1` GIAO NMR (`ralda=2`) | 1× RTX 4000 Ada / RTX A4000 | **`137.9 s`** (`sm_89`) / **`159.3 s` / `7.34 GiB`** (`sm_86`) | LoupDFT GPU `PBE0`: `1.73 s` |
| `Cr(CO)6 / pcSseg-2` GIAO NMR (`ralda=2`) | 1× RTX 4000 Ada (`20 GiB`) | **`226.2 s` / `12.54 GiB`** | Exact RI (`0` THC error) |
| Periodic `Si 4×4×4` (`20 Ha`, IBZ+ISDF) | 1× RTX 4000 Ada / RTX A4000 | **`1.17 s`** (`sm_89` total) · **`2.23 s` / `0.89 GiB`** (`sm_86`) | QE 7.6 24c CPU `PBE0 (nq=4)`: `23.04 s` (**`19.7×` faster** & `5×` better gap!) |
| Periodic `LiCoO2 3×3×3` (`MR-OS-Ring`, IBZ) | 1× RTX A4000 (`16 GiB`) | **`6.37 s` / `1.19 GiB`** | `< 0.02 µHa/at` exact-FFT parity |
| Periodic `LiMn2O4 2×2×2` (`nspin=2`, IBZ) | 1× RTX A4000 (`16 GiB`) | **`25.89 s` / `2.75 GiB`** | `100%` `SEX-SCF` convergence |

---

## 4. Python Usage Guide

### Molecular Energy, Correlated GIAO NMR & Analytic Nuclear Gradients

```python
from pyscf import gto
from loupdft.tenxc_v7 import TenXCV7
from loupdft.tenxc_v7_nmr import giao_shielding
from loupdft.tenxc_v7_grad import nuc_grad_correlated

# 1. Single-point fifth-rung energy (exact RI / auto fused tiled RI)
mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-tzvp", verbose=0)
with TenXCV7.v8(mol) as tx:
    res = tx.kernel()
    print(f"TenXC v8 E_tot = {res.e_tot:.10f} Ha (Dyson={res.e_c_dyson:+.6f}, Log-RPA={res.e_c_mr_os:+.6f})")

# 2. Analytic GPU correlated GIAO NMR (unified ralda_mode=2, exact RI or Theorem-3 THC)
mol_nmr = gto.M(atom="C 0 0 0; O 0 0 1.128", basis="pcSseg-2", verbose=0)
with TenXCV7.v8(mol_nmr, lr_compress=0.0, for_response=True) as tx:
    tx.run_scf_only()
    sigma = giao_shielding(tx, correlated=True, ralda_mode=2, tol=1e-9)  # (natm, 3, 3) ppm
    iso = sigma.trace(axis1=1, axis2=2) / 3.0
    print("Isotropic shieldings (ppm):", iso)

# 3. Complete analytic nuclear gradient (Iso-PGG + Log-RPA, dense RI or smooth C^inf THC)
with TenXCV7.v8(mol, lr_compress=0.0, for_response=True) as tx:
    tx.kernel()
    grad = nuc_grad_correlated(tx, tol=1e-9)  # (natm, 3) Ha/Bohr
    print("Max |grad| (Ha/Bohr):", abs(grad).max())
```

For high-symmetry open-shell 3d transition-metal complexes, use `TenXCV7.v8_tm(mol)` with a semilocal warm-start density (`tx.kernel(dm0=dm_pbe)`) to avoid excited-$d$ DIIS traps.

### Experimental molecular options (v9, opt-in)

**The released preset and default settings remain v8.** The options below are independent experiments, not calibrated replacements. Use the correlated driver to change the energy functional or exchange fit. Use native PBE0 to try the response-only models. Both return orbital shieldings in ppm, indexed by **site, uniform-field axis, dipole axis**.

#### Correlated screening and exchange

`TenXCV7.v9` requires an explicit `mr_eta` with $|\eta|<9/32$. At $\beta=0.85$, $(\omega_{\rm lo},\omega_{\rm hi})=(0.45,2.60)$ bohr$^{-1}$ and $s=\beta/2$, it adds $\eta s^2\mu^4/(1+s\mu)^3$ to $g_\beta(\mu)$ above and subtracts the matching uniform-gas increment in short-range correlation. The quadratic and cubic terms are unchanged. `mr_eta=0` recovers v8; `0.1` below is illustrative.

```python
from pyscf import gto
from loupdft.tenxc_v7 import TenXCV7

mol = gto.M(atom="H 0 0 0; F 0 0 0.917", basis="pcSseg-2", verbose=0)
with TenXCV7.v9(mol, mr_eta=0.1, exchange_residual_tol=0.0,
                lr_compress=0.0, for_response=True, use_thc=False) as tx:
    tx.run_scf_only()
    if not tx.result.converged:
        raise RuntimeError("SCF did not converge")
    sigma = tx.giao_shielding(use_thc=False, ralda_mode=2, tol=1e-9)
    print(sigma, tx.exchange_stats)
```

`exchange_residual_tol=None` keeps the separate exchange fits. `0.0` uses the combined fit with the full residual; $0<t\le1$ permits discarding at most fraction $t$ of the residual AO-pair Gram trace, **not** a shielding error in ppm. Inspect `residual_rank`, `residual_full_rank` and `discarded_fraction` in `tx.exchange_stats`. Use a resident single-GPU dense fit, full-rank Coulomb metric and `lr_compress=0.0` for an unpruned comparison. Correlated GIAO requires a closed shell. Pass `probes=` as below to change its observation sites, not `loop=` or `magnetic=`.

#### Native orbital response and probes

`shielding` takes molecular positions in **Å**. `MagneticProbes` replaces the observation sites without moving the atoms: centres are in **bohr**; `zeta=0` is a point, positive values are Gaussian exponents in **bohr⁻²**. Omit `probes` for the nuclei. This example samples the oxygen twice and one displaced point.

```python
from loupdft.molecular_nmr import shielding
from loupdft.tenxc_v9_loops import LoopConfig
from loupdft.tenxc_v9_magnetic import MagneticModel, MagneticProbes

probes = MagneticProbes([[0, 0, 0], [0, 0, 0], [0, 0, 1]], zeta=[0, 0.3, 0])
sigma, iso = shielding(
    ["O", "H", "H"], [[0, 0, 0], [0, 0.757, 0.587], [0, -0.757, 0.587]],
    xc="pbe0", basis="pcSseg-2", device="native", spin=0, probes=probes,
    loop=LoopConfig(strength=1.0, radii=(0.6, 1.2), cutoff=5.0),
    magnetic=MagneticModel(p=1.5, q=0.3, compensated={"current": 0.01}),
)
print(iso)
```

- Omit both models for native PBE0. `loop` changes the GIAO response equations, not the zero-field SCF. It penalizes $[\operatorname{Im}(\gamma_{12}\gamma_{23}\gamma_{31})]^2$ on local triangles with density normalization ([Bargmann, 1964](https://doi.org/10.1063/1.1704188)). Radii and cutoff are in bohr; nonnegative `strength` bounds the weight per atom in Ha. It requires in-core hybrid device CPHF with complete, occupied-first orbitals.
- `magnetic` uses the resulting **total** response. `current` uses the normalized difference at two Gaussian widths ($p>q>0$), not the paramagnetic part alone. `compensated` leaves uniform magnetizability unchanged; `susceptibility` can change it. Both dictionaries default to empty. Coefficients here are examples, not fitted weights. For a converged `NativeRKS` object, `molecular_nmr.giao_shielding(mf, magnetic=model, return_parts=True)` returns `(sigma, parts)` with the base, correction and design in `parts["magnetic"]`. See [Wolinski, Hinton & Pulay (1990)](https://doi.org/10.1021/ja00179a005) for GIAOs and [Jinger et al. (2021)](https://doi.org/10.1021/acs.jpca.0c10884) for current-derived shieldings.

#### External NS372 calibration and evaluation

Use the original [Schattenberg & Kaupp NS372 workbook](https://doi.org/10.1021/acs.jctc.1c00919.s002) ([paper](https://doi.org/10.1021/acs.jctc.1c00919)). The authors' data are **not bundled or covered by the code license**. Follow [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): use noncommercially, retain attribution and indicate changes. Download [ct1c00919_si_002.xlsx](https://ndownloader.figshare.com/files/31533570) separately, without resaving it. Keep inputs, reports and fitted coefficients outside the repository.

From the repository root on a Linux GPU workstation with the native library available, `tenxc_v9_eval.py` runs a **two-method comparison** or the **eight-molecule pilot** below. `--test all` is exclusive to NS372 and rejects both `--train` and `--fit`. On WSL run this evaluator only through `tools/gpu.sh` with `--accuracy-only`, never `--timing`. The separate loop sweep below requires a Linux workstation.

```bash
export LOUPDFT_NS372_XLSX="$HOME/ct1c00919_si_002.xlsx"
python3 tools/tenxc_v9_eval.py --panel ns372 --test all --arms pbe0 v8 \
    --out "$HOME/ns372-unfitted.json"

python3 tools/tenxc_v9_eval.py --panel ns372 \
    --train BH3 POH3 CH3SH CH3OH NH2F CF2 --test HCP FNO HCOOH Oxirane BF BF3 OCS H2S \
    --arms pbe0 v8 loop m md point screen weighted loop-md screen-weighted \
    --basis pcSseg-2 --auxbasis def2-universal-jkfit --tol 1e-9 \
    --eta 0.1 --residual-tol 1e-5 --loop-strength 1 --out "$HOME/v9.json"
```

The importer uses S23 geometries and S2 column F absolute GIAO-CCSD(T)/pcSseg-3 shieldings. Following S13, exclude ¹⁷O in O₃, ¹⁹F in F₃⁻ and **only ¹¹B** in BH (retain ¹H). Average equivalent atoms first. Each of the 372 retained sites in 117 molecules gets one vote. S13 relative MAE averages $100|\sigma-\sigma_{\rm ref}|/(\max\sigma_{\rm ref}-\min\sigma_{\rm ref})$ over sites, using the **full retained range for each isotope**, even on a subset. This differs from averaging isotope MAEs or dividing by each site's shielding.

`point`, `m`, `md` and `loop-md` require training or a saved fit. Fit only on NS372 (at least two molecules and five sites), with no shared names, formulas or families across train and test. Main-16, Heavy-14, aromatics and their reference compounds are reserved. Replace `--train ...` with `--fit "$HOME/v9.json"` to reuse a frozen fit on named cases and write a different output file. `m` fits compensated point, current and coordination terms; `md` refits these plus point and current susceptibility terms. `point` omits both current terms from `md`; `loop-md` applies the `md` fit to the loop response. The fits use PBE0 residuals without offsets (relative ridge penalty `0.001`).

#### Full NS372: unfitted density-matrix loops

Use a Linux NVIDIA workstation (not WSL) with PySCF, NumPy and `nvidia-smi`.
Set `LOUPDFT_LIB` to the matching `libloupdft.so` and `LOUPDFT_SOURCE_REVISION` to its source revision.
Use the same build for both runs. Keep `OUT` private and outside the checkout; **do not publish the workbook or raw records**.

```bash
umask 077
SI="$HOME/ct1c00919_si_002.xlsx"  # original supporting information linked above
OUT="$HOME/ns372-sweep"
REV="${LOUPDFT_SOURCE_REVISION:?set the source revision}"
python3 tools/tenxc_v9_sweep.py --lane native --source "$SI" --revision "$REV" --out "$OUT" &&
python3 tools/tenxc_v9_sweep.py --lane v8 --source "$SI" --revision "$REV" --out "$OUT" &&
python3 tools/tenxc_v9_score.py --source "$SI" --root "$OUT" --out "$OUT/summary.json"
```

The sweep sets FP64 GPU response (`tol=1e-9`), grid level 3 and `def2-universal-jkfit`.
All three methods use the same gas-phase geometries and `pcSseg-2` against CCSD(T)/`pcSseg-3`.
Native PBE0 and the loops share the zero-field SCF, not the response solve.
The fixed loop uses strength 1 Ha, radii 0.6 and 1.2 bohr, cutoff 5 bohr, density floor 0.01 and 12 azimuths, without `magnetic`.
The scorer requires both complete runs and reproduces the authors' PBE0/`pcSseg-3` S13 score (3.2272%).

| Method (117 molecules, 372 sites) | S13 relative MAE (%) | Heavy MAE (ppm) | ¹H MAE (ppm) |
| :--- | ---: | ---: | ---: |
| Native PBE0 | 3.0664 | 25.286 | 0.14959 |
| PBE0 + fixed loop | 2.8087 | 24.370 | 0.13883 |
| **`v8`** | **0.9132** | **6.452** | **0.09162** |

The fixed loop reduced absolute error at **314/372 sites**. Its S13 change from PBE0 was **−0.2577 percentage points**
(95% interval −0.3616 to −0.1687; 10,000 paired bootstrap draws of whole molecules).
The 14 ¹¹B sites accounted for 63.1% of the gain. Excluding all boron-containing molecules left a reduction of 0.0830 points (328 sites).
The largest site change from 12 to 24 azimuths was 0.0321 ppm (CH₃⁺ carbon).

- **Radius and strength.** At strength 1, single radii of 0.6, 1.2 and 1.8 bohr scored 2.7592%, 3.0433% and 3.0638%. With both default radii, the response showed saturation: quadrupling strength from 1 to 4 and again to 16 multiplied the RMS correction in S13 units by 3.46 and 2.64, respectively. Scores worsened to 2.8420% and 3.4509%.
- **Limit of mixing.** Even choosing a convex mixture separately for each site with knowledge of its target gives a minimum of 1.7903%. This bound applies only to mixtures of the tested PBE0 and 12 loop predictions.
- **Exploratory selection.** Floor 0.003 scored best on the full panel (2.7273%), not an independent estimate. Grouping families that share a molecular formula gave 41 folds. Selecting PBE0 or one of the 12 loops on the other folds scored **2.8463%** on pooled held-out sites. Only the borane fold selected strength 4 instead of floor 0.003.
- **Full-solve time.** On an idle RTX A4000 the fixed loop took 1.14075×/1.14166× the matched FP64-response PBE0 time for BF₃ and 1.19437×/1.18632× for furan (ABBA/BAAB). These two measurements are not full-panel timings.

#### Eight-molecule NS372 pilot

**Keep v8.** On the eight test molecules above (23 sites: 18 heavy, five ¹H), screening improved proton MAE but not the overall score. The fitted magnetic corrections made proton errors much larger. These are **subset results, not full NS372 scores**. All ten methods used matched gas-phase geometries and `pcSseg-2`; the fitted variants used the same six separate training molecules (18 sites) with coefficients frozen before evaluation.

| Method | S13 relative MAE (%) | Heavy MAE (ppm) | ¹H MAE (ppm) |
| :--- | ---: | ---: | ---: |
| Native PBE0 | 4.478676 | 37.03053 | 0.09183 |
| `loop` | 4.022861 | 35.36299 | 0.08760 |
| `point` | 22.543504 | 22.81821 | 14.96769 |
| `m` | 19.599313 | 26.44977 | 12.90044 |
| `md` | 23.870317 | 22.62888 | 15.75430 |
| `loop-md` | 23.424436 | 21.12632 | 15.73450 |
| **`v8`** | **1.253235** | **9.61650** | 0.05249 |
| `screen` | 1.281116 | 9.74103 | 0.04413 |
| `weighted` | 1.253235 | 9.61650 | 0.05249 |
| `screen-weighted` | 1.281116 | 9.74103 | 0.04413 |

The authors' published PBE0/**pcSseg-3** control (S6–S12, column BH) scores **4.540464%** on the same sites. `screen` minus v8 was **+0.02788 percentage points** (exploratory 95% interval −0.09075 to +0.13664; 10,000 paired bootstrap draws of whole molecules). With `--residual-tol 1e-5`, `weighted` retained 866/1,419 residual directions (2,784/3,337 total exchange directions, summed across molecules). Its largest site change from v8 was 0.000122 ppm in H₂S, not a general error bound.

Spatial checks (`--spatial --test HCP FNO OCS H2S` with the frozen fit) compare tensors to **v8, not coupled-cluster labels**. At 16 off-nucleus point probes the RMS Frobenius discrepancies for `loop`, `m` and `md` were respectively 1.00, 1.48 and 38.75 times PBE0's discrepancy. A compensated Gaussian difference has zero net moment: it cannot repair a missing long-range dipolar field. Adding susceptibility permits that field but did not make this fit transferable.

#### Hydrogen fluoride timing, not a throughput estimate

For **Main-16 HF** (0.9168 Å, 50 AOs), use `--panel main16 --source /path/to/nmr_ccsdt_pcsseg2.json --test HF --arms pbe0 v8 --timing v8 --seconds 3` with a separate `--out` path. The external Main-16 reference JSON is required; this is not the NS372 geometry selection. Replace `v8` in both flags for each candidate, using the subset settings above and `--fit "$HOME/v9.json"` for `point` and `md`.

A = native PBE0, B = candidate. Times are **milliseconds per full tensor**, including molecule setup, fresh fits and SCF, after warm-up in one process. For each order, the table gives medians of the two-call means per method and the median of paired B/A ratios. Each order ran at least three seconds (six blocks for the first three rows, two otherwise). The RTX 4000 Ada was shared (2,310 MHz, one other job reaching 78% SM utilization). The first three comparisons **reverse with order**; none demonstrates a speedup.

| B | ABBA: A / B (ms) | ABBA B/A | BAAB: A / B (ms) | BAAB B/A |
| :--- | ---: | ---: | ---: | ---: |
| `point` | 128 / 146 | 1.16 | 128 / 126 | 0.99 |
| `md` | 129 / 140 | 1.10 | 148 / 128 | 0.86 |
| `loop` | 120 / 132 | 1.09 | 139 / 137 | 0.97 |
| `v8` | 140 / 878 | 6.33 | 123 / 905 | 7.38 |
| `screen` | 144 / 859 | 5.97 | 119 / 911 | 7.85 |
| `weighted` | 144 / 878 | 6.14 | 132 / 925 | 7.13 |
| `screen-weighted` | 132 / 939 | 7.16 | 122 / 856 | 7.10 |

A separate v8 diagnostic (dense RI, 16 frequencies, frozen core) spent 45 ms on setup, 51 ms on SCF and 849 ms on response: 58 ms magnetic CPHF, 480 ms correlation response and 193/117 ms real/magnetic Z solves. Reducing HF's residual rank to 53/76 did **not** save memory: `weighted` needed 1.51 MB of exchange factors plus 0.97 MB for a separate Coulomb (J) fit, **2.48 MB vs 1.74 MB** for the baseline. These are factor sizes, not peak GPU memory.

### Periodic Energy, Band Gap, Forces & Stress

```python
import numpy as np
from loupdft.system import System

a = 10.26  # Bohr
cell = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0.0]])
with System(
    cell=cell,
    species=["Si_ONCV_PBE-1.1.upf"],
    atom_species=[0, 0],
    frac=[[0, 0, 0], [0.25, 0.25, 0.25]],
    ecut=20.0,
    kmesh=(4, 4, 4),
    symmetry=True,      # Level-2 IBZ+ISDF 5x-8x acceleration (< 0.02 uHa/at parity)
    nbands=16,
    xc="r2scan",
) as s:
    s.scf()
    v8 = s.tenxc_v7()   # Ha/cell (a_sr=0.0 default, SEX-1shot + Bloch-ISDF Full-PGG + rSE(inf))
    print(f"E_tot = {v8['e_tot']:.8f} Ha, gap = {v8['gap'] * 27.211386:.3f} eV")

    # Analytic forces & 6-component stress (supports nspin=1/2, r2SCAN, NLCC, SEX-1shot, Full-PGG, MR-OS-Ring)
    fs = s.tenxc_v7_forces_and_stress()
    print("Forces (Ha/Bohr):", fs["forces"], "Stress (Ha/Bohr^3):", fs["stress"])
```

For 3d battery cathodes and itinerant magnets, call `s.tenxc_v7_tm()` (zero-$\sigma^2$ periodic `MR-OS-Ring`); on strongly polarizable open-shell delithiated cathodes (`CoO2`, `Mn2O4`), pass `sex_mode="scf", max_sex_iter=5, sex_beta_w=0.5`.

---

## 5. Known Limits & Scope

- **Molecular nuclear gradients & solvation/embedding:** Built for Tier-1 SCF (`RKS`/`UKS`) and complete Tier-2 correlated `Iso-PGG`/`Full-PGG` + `Log-RPA` (`RKS`, both dense RI and smooth $C^\infty$ AO-LS-THC, `lr_compress=0.0`), including GPU implicit solvation (`ImplicitSolvent`: SwIG `C-PCM`/`IEF-PCM`/`SS(V)PE`/`COSMO`/`SMD`, $O(N)$ `ddCOSMO`/`ddPCM`) and polarizable/static/ML embedding (`Embedding`, including `return_mm=True` MM gradients and gauge-invariant correlated GIAO NMR). UKS Tier-2 correlated gradients are not yet built (fail closed with `NotImplementedError`).
- **Periodic scope:** Requires single-GPU norm-conserving pseudopotentials and reciprocal-space projectors. Analytic forces & stress cover `nspin=1/2`, `r2SCAN`, `NLCC`, `real_gamma=0/1`, `SEX-1shot`, `Full-PGG`, and `MR-OS-Ring`, but not finite-temperature metallic smearing (`smearing != "none"`) or iterated `SEX-SCF`.
- **AMD ROCm / HIP:** Compiles cleanly with `0` undefined or leaked CUDA symbols across fat `gfx90a,gfx942,gfx1100` (ROCm 7.2.4); physical AMD hardware numerical parity remains pending.

---

## 6. Literature References

For the complete bibliography across LoupDFT, see [Literature & Citations](reference/papers.md). Foundational works directly underpinning **TenXC v8**:

- **Range separation, short-range exchange, and 3D-UEG calibration:** J. Toulouse, F. Colonna & A. Savin, *Phys. Rev. A* **70**, 062505 (2004); H. Iikura et al., *J. Chem. Phys.* **115**, 3540 (2001) (ITYH); J. W. Furness et al., *J. Phys. Chem. Lett.* **11**, 8208 (2020) ($\mathrm{r}^2\mathrm{SCAN}$); S. Paziani, S. Moroni, P. Gori-Giorgi & G. B. Bachelet, *Phys. Rev. B* **73**, 155111 (2006) (LR-UEG QMC); J. P. Perdew & Y. Wang, *Phys. Rev. B* **45**, 13244 (1992).
- **Dyson `Iso-PGG`/`Full-PGG`, rALDA floor, `Log-RPA`, `AC-SOSEX`, and `rSE(∞)`:** M. Petersilka, U. J. Gossmann & E. K. U. Gross, *Phys. Rev. Lett.* **76**, 1212 (1996); T. Olsen & K. S. Thygesen, *Phys. Rev. B* **86**, 081103(R) (2012) (rALDA); J. Toulouse et al., *Phys. Rev. Lett.* **102**, 096404 (2009); H. Eshuis, J. Yarkony & F. Furche, *J. Chem. Phys.* **132**, 234114 (2010); G. Jansen, R.-F. Liu & J. G. Ángyán, *J. Chem. Phys.* **133**, 174106 (2010) (AC-SOSEX); X. Ren et al., *Phys. Rev. B* **88**, 035120 (2013) & J. Klimeš et al., *J. Chem. Phys.* **143**, 102816 (2015) (`rSE`).
- **AO-LS-THC, Bloch-ISDF, GIAO NMR, and Ozaki GEMM emulation:** E. G. Hohenstein et al., *J. Chem. Phys.* **137**, 044103 (2012) & C. Song & T. J. Martínez, *J. Chem. Phys.* **147**, 161723 (2017) (smooth $C^\infty$ THC gradients); J. Lu & L. Ying, *J. Comput. Phys.* **302**, 329 (2015) & W. Hu, L. Lin & C. Yang, *J. Chem. Theory Comput.* **13**, 5420 (2017) (Bloch-ISDF); J. Gauss, *J. Chem. Phys.* **99**, 3629 (1993) & A. M. Burow et al., *J. Chem. Theory Comput.* **10**, 180 (2014) (correlated GIAO NMR); K. Ozaki et al., *Numer. Algorithms* **59**, 95 (2012).
