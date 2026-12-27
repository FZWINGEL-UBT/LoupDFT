---
description: TenXC v11 two-level GIAO shieldings and TenXC v10 (SignedMid) molecular energies — setup, fast mode, model and NS372 benchmarks.
---

# TenXC v11: molecular GIAO shieldings and SignedMid energies

**TenXC v11** is LoupDFT's closed-shell, all-electron molecular NMR shielding model in vacuum on **one GPU**. It pairs the **SignedMid** energy model (`TenXCV7.v10`) with a two-level basis decomposition, a shared GPU-built hydrogen-lean radial-preserving grid, cached common-window fitting across levels, fixed 6-node tangent Gauss–Legendre quadrature, polarizability-screen rank reduction with a `1e-5` eigenvalue cutoff, and FP32 3-center, GIAO XC and correlated contractions. For **energies** or **uniform-basis shieldings** (`pcSseg-2`, opt-in `fast=True`, or `pcSseg-3`), call `xc="tenxc-v10"` or `TenXCV7.v10(mol)`. All shielding outputs are **absolute orbital shieldings** in ppm; no reference compound, fitted offset or calibration data enter the calculation.

[Run water](#run-a-calculation) · [Choose a preset](#choose-an-orbital-basis) · [Two-level v11](#two-level-decomposition) · [Explicit molecule & energy](#explicit-molecule-energy-and-residuals) · [Energy model](#energy-model) · [Benchmarks](#nmr-benchmarks)

## Run a calculation { #run-a-calculation }

[Build for CUDA and install the molecular dependencies](install.md#tenxc-v10-setup). Pass `device="native"` together with `xc="tenxc-v11"` (or `xc="tenxc-v10"`). This example uses illustrative water coordinates in ångströms, not a benchmark geometry.

```python
from loupdft.molecular_nmr import shielding

symbols = ["O", "H", "H"]
positions = [[0, 0, 0.11], [0, 0.76, -0.47], [0, -0.76, -0.47]]

sigma11, iso11 = shielding(symbols, positions, xc="tenxc-v11", device="native")
sigma2, iso2 = shielding(symbols, positions, xc="tenxc-v10", device="native")
sigma2f, iso2f = shielding(symbols, positions, xc="tenxc-v10", device="native",
                           fast=True)
sigma3, iso3 = shielding(symbols, positions, xc="tenxc-v10", device="native",
                         basis="pcSseg-3")

print("Tensor shape:", sigma11.shape)
print("v11 (ppm):", iso11)
print("v10 pcSseg-2 (ppm):", iso2)
print("v10 pcSseg-2 fast (ppm):", iso2f)
print("v10 pcSseg-3 (ppm):", iso3)
```

Expect shape `(3, 3, 3)` and approximately:

- **v11:** `[342.936, 30.641, 30.641]` ppm
- **v10 (`pcSseg-2`):** `[341.952, 30.815, 30.815]` ppm
- **v10 (`pcSseg-2`, `fast=True`):** `[341.938, 30.817, 30.817]` ppm
- **v10 (`pcSseg-3`):** `[340.201, 30.660, 30.660]` ppm

`sigma[i]` is the tensor at atom `i` (uniform-field axis first, magnetic-dipole axis second). `iso[i]` is its trace divided by three. Symmetry-equivalent atoms retain **one entry per atom**, in input order.

## Choose a preset and orbital basis { #choose-an-orbital-basis }

| Goal | Call to `shielding(..., device="native")` | Interpretation |
| --- | --- | --- |
| Best speed / accuracy balance (all nuclei + ¹H) | `xc="tenxc-v11"` | Two-level basis (`pcSseg-3`/`pcSseg-1` on H, `pcSseg-2` on heavy atoms) with GPU H-lean grid and FP32 3-center/GIAO/correlated stack. `2.72×` faster than default `v10/pcSseg-2`, `1.04×` faster than default `PBE0/pcSseg-2` on RTX 4000 Ada, and `~7.1×` faster than `v10/pcSseg-3`. |
| Fastest uniform-basis shielding | `xc="tenxc-v10", fast=True` | Uniform `pcSseg-2` with relaxed grid, quadrature, SCF and FP32 correlated contractions; near default PBE0 wall time (max shift `0.365 ppm` heavy / `0.006 ppm` ¹H vs tight `v10/pcSseg-2`). |
| Tight uniform-basis reference | `xc="tenxc-v10"` (default `pcSseg-2`) or `basis="pcSseg-3"` | Strict FP64 certification (`tol=1e-9`), grid level 3, 16 frequencies. Prefer uniform `pcSseg-3` for absolute O–H and N–H proton shieldings when resources permit. |
| Exploratory coupled mixed basis (v10) | `xc="tenxc-v10"`, [one basis name per atom](guide/nmr.md#mixed-basis-for-protons) | Assign `pcSseg-3` to H and `pcSseg-2` elsewhere explicitly in one coupled calculation. |

On `xc="tenxc-v10"`, neither hydrogen nor an isotope label triggers an automatic basis switch. Keep the **auxiliary** basis fixed when comparing orbital bases: `def2-universal-jkfit` is the default, without automatic substitution. `auxbasis="etb"` explicitly builds an even-tempered fit from the orbital basis. On `xc="tenxc-v11"`, the orbital bases are fixed by the two-level preset (`basis` must be omitted or `"pcSseg-2"`).

!!! warning "Do not splice together results from different single-level bases"
    A single-level mixed basis describes one coupled molecule and can worsen even a heavy atom whose local basis was left unchanged. See the [full NS372 benchmark and separate eight-molecule diagnostic](benchmarks.md#tenxc-v10-basis-comparison) before choosing it. Neither comparison measures agreement with experimental chemical shifts.

For charge, custom probes, keeping the converged calculation open and incompatible options, see the [Python API](reference/api.md#tenxc-v10-options).

## Two-level decomposition (TenXC v11) { #two-level-decomposition }

For every nucleus alike, TenXC v11 combines two levels built on the unmodified SignedMid energy model:

$$
\boldsymbol{\sigma}^{\mathrm{v11}}
  = \boldsymbol{\sigma}^{\mathrm{GKS}}\!\left[\mathrm{H: pcSseg\text{-}3},\ \mathrm{heavy: pcSseg\text{-}2}\right]
  + \boldsymbol{\sigma}^{\mathrm{corr}}\!\left[\mathrm{H: pcSseg\text{-}1},\ \mathrm{heavy: pcSseg\text{-}2}\right].
$$

- **Correlation level (`small`):** runs SCF (1-FP64 polish, `O(N² n_occ)` DIIS) and full correlated response (fixed 6-node tangent Gauss–Legendre quadrature, `V_lo`/`V_hi` rank reduction with a `1e-5` eigenvalue cutoff, and orbital relaxation) with `pcSseg-1` on H and `pcSseg-2` on heavy atoms. Its occupied orbitals are projected onto the large basis (`transfer_density`) to warm-start the mean-field level.
- **Mean-field level (`large`):** runs FP32 GKS SCF and uncorrelated magnetic CPHF with `pcSseg-3` on H and `pcSseg-2` on heavy atoms, reusing both the centred GPU grid and the precomputed common-window fitting matrix `(W_win, window_scale)` from the small level. Molecules without hydrogen collapse automatically to a single level (`pcSseg-2`).
- **Shared GPU hydrogen-lean radial-preserving grid:** uses `(18, 74)` radial/angular shells on H, `(30, 86)` on $Z \le 10$ and `(40, 86)` on $Z > 10$ with `nwchem_prune` and no coarse grid (`2.3×` fewer points than PySCF level 1 while keeping full level-1 radial resolution on heavy atoms). Unpartitioned single-atom grids are cached and Becke partition weights are evaluated on GPU (`ldft_gto_grid_weights` up to 128 atoms, matching PySCF CPU weights to `~1e-16`; larger molecules fall back automatically to CPU Becke weights).

**Scope and caveats.** The two-level bases are an empirical choice, not a converged basis-set limit:

- On hydrogen, both $\boldsymbol{\sigma}^{\mathrm{GKS}}$ and $\boldsymbol{\sigma}^{\mathrm{corr}}$ depend on the basis; part of v11's ¹H improvement comes from bias cancellation on C–H bonds (`+0.021 ppm` mean, `0.058 ppm` SD). On O–H / N–H and other non-C–H protons, uniform `v10/pcSseg-3` (`0.053 ppm` MAE) remains more accurate than `v11` (`0.089 ppm` MAE).
- Individual heavy-atom sites can shift relative to `v10/pcSseg-2` (largest NS372 regressions: carbonyl `¹⁷O` in acetone `+4.80 → +9.73 ppm` and acetaldehyde `+3.36 → +7.07 ppm`, and `H₂S/³³S` `-0.64 → +3.69 ppm`).
- `xc="tenxc-v11"` returns shieldings only (`return_mf=True` is not supported because two levels are run); use `TenXCV7.v10(mol)` for single-point correlated energies or custom orbital bases, or `loupdft.tenxc_v11.two_level_shielding(mol_large, mol_small)` for custom two-level PySCF molecules.

## Explicit molecule, energy and residuals { #explicit-molecule-energy-and-residuals }

`TenXCV7.v10(mol)` evaluates the SignedMid energy model on any closed-shell all-electron PySCF molecule and keeps its basis, including custom contractions. Pass `fast=True` to opt into the relaxed shielding numerics.

```python
from pyscf import gto
from loupdft.tenxc_v7 import TenXCV7

mol = gto.M(atom="O 0 0 0.11; H 0 0.76 -0.47; H 0 -0.76 -0.47",
            unit="Angstrom", basis="pcSseg-3", verbose=0)
with TenXCV7.v10(mol, auxbasis="def2-universal-jkfit", grid_level=3,
                 coarse_grid_level=0, dyson_grid_level=1, frozen_core=True,
                 nomega=16, conv_tol=1e-10, conv_tol_grad=1e-7, max_cycle=80) as tx:
    tx.run_scf_only()
    if not tx.converged:
        raise RuntimeError("SCF did not converge")
    sigma, parts = tx.giao_shielding(tol=1e-9, max_cycle=80, return_parts=True)
    print("Total energy (Ha):", tx.e_tot)
    print("Isotropic shieldings (ppm):", sigma.trace(axis1=1, axis2=2) / 3)
    for stage in ("cphf", "zvec_real", "zvec_imag"):
        stats = parts["timings"]
        print(stage, stats[stage + "_max_abs_residual"], stats[stage + "_max_rel_residual"])
```

`run_scf_only()` returns the reference energy. A successful response updates `tx.e_tot` with both correlation terms. For **energy only**, replace the context body with `result = tx.kernel()` and check `result.converged` before using `result.e_tot`. Read results inside the context. Rebuild and rerun SCF after changing the molecule, basis or grid levels.

`sigma` contains **absolute orbital shieldings**, not chemical shifts. Its axes are site, uniform field and magnetic dipole. Sites default to nuclei. For other sites, pass `probes=MagneticProbes(centres, zeta)` from `loupdft.tenxc_v9_magnetic`: centres in the original frame in bohr, exponents in bohr⁻² (zero for a point). The London origin is the mean nuclear position, reported in `parts["giao_origin_bohr"]`; the input molecule is not moved. Compare totals, not the separately origin-dependent diamagnetic and paramagnetic terms.

## Energy model { #energy-model }

Both TenXC v10 and TenXC v11 share the **SignedMid** energy model. The self-consistent orbitals are stationary for the generalized Kohn–Sham (GKS) reference energy, not the final correlated energy. Two frequency integrals supply the nonlocal correlation. Their derivatives enter the shielding both directly and through orbital relaxation (the Z-vector equations).

### Exchange window and correlation

Instead of separate exchange fits and a long-range exchange kernel, the model uses **one Coulomb-metric RI fit**, a signed exchange window and long-range direct RPA. For inverse ranges $L=0.45$, $H=2.60$, $f=H/\sqrt{2}$ and $x=(L^{-2}+f^{-2})^{-1/2}$ in bohr⁻¹, the exchange energy is

$$
E_x=K+(1-a)(K_x-K_f+X_x-X_f).
$$

$K$ is full Hartree–Fock exchange, $K_s$ uses $\mathrm{erf}(sr)/r$ and $X_s$ is short-range ITYH–$\mathrm{r}^2\mathrm{SCAN}$ exchange. The same operator enters the orbitals and response. For the fitted polarizability $P_s$ at imaginary frequency, the post-SCF integrand is

$$
\mathrm{Tr}\{2g_2(P_L)+g_\beta(P_H)-g_\beta(P_L)\},\qquad
g_\beta(P)=\frac{2}{\beta^2}\left[\log(I+\beta P/2)-\beta P/2\right].
$$

The first term is direct RPA; the difference is an opposite-spin ring model. `nomega` sets the quadrature order for integration with $d\omega/(2\pi)$. Core orbitals are frozen in correlation by default. There is no PGG kernel or SOSEX term.

### Midpoint exchange and signed subtraction

The window uses half exchange ($a=1/2$). With $h_s(q)=\exp[-q^2/(4s^2)]$, the nonlocal fraction is $A(q)=1-(1-a)(h_f-h_x)$, unity at both momentum limits. Define the scalar screening parameter by the Coulomb-weighted projection

$$
\beta=\frac{\int_0^\infty (1-A(q)/2)(h_H-h_L)\,dq}
           {\int_0^\infty (h_H-h_L)\,dq}
     =0.6100583975267855.
$$

This is a screening model, not an exact exchange kernel. It changes higher orders of the ring expansion while preserving $g_\beta(P)=-P^2/4+O(P^3)$.

For density $n$, let $p$ be PW92 gas correlation per electron, $Q$ its model long-range fraction and $M$ and $2L_2$ the gas approximations to the ring difference at this same $\beta$ and to low-range direct RPA. The short-range energy density is

$$
e_{\rm sr}=(1-Q-M/p)e_c^{\mathrm{r}^2\mathrm{SCAN}}+nW(pQ-2L_2),\qquad
W=\left(\frac{2uv}{u^2+v^2}\right)^2,
$$

where $u=\tau-\tau_W$, $v=\tau_{\rm gas}+\tau_W$, $\tau_W=|\nabla n|^2/(8n)$ and $\tau_{\rm gas}=3(3\pi^2)^{2/3}n^{5/3}/10$. The first factor remains **signed**, avoiding a derivative jump at zero. Only the added term switches off for a single real orbital. Uniform-density cancellation holds for the gas approximations, not an exact continuum response. This model was selected using molecular diagnostics, not by calibrating shifts.

## Convergence and limits { #convergence-and-limits }

- **Strict `v10` (`fast=False`):** SCF checks the energy change (`conv_tol`, Ha) and largest absolute element of $FDS-SDF$ (`conv_tol_grad`). After these pass, a fresh FP64 Fock build must pass again and satisfy $4\|C_v^T F C_o\|_F<\mathtt{conv\_tol\_grad}$ for the occupied and virtual orbitals. This checks stationarity of the reference, not of the post-SCF energy. `single_switch=None` disables the early mixed-precision SCF stage. The full GIAO response certifies each nonzero right-hand side against the unmodified FP64 operator: $\|b-Au\|_2<10^{-9}$ and $\|b-Au\|_2/\|b\|_2<\min(\mathtt{tol},10^{-9})$. Stalling or exhaustion raises an error.
- **Fast uniform mode (`v10(..., fast=True)`):** relaxes numerical settings without changing the energy model: `grid_level=1`, `nomega=10`, SCF tolerances `1e-6` Ha / `1e-4` with occupied-only `eigh` before convergence and a single FP64 Fock polish + extra DIIS step, arena-guarded native 24-bit FP32 SIMT correlated contractions (`LOUPDFT_V7_NMR_F32=0` forces FP64), FP64-certified CPHF to `1e-5`, and converged inner FP32 Z-vector solves to `1e-4` (falling back to full FP64 certification if inner PCG fails to meet `tol`, or when `tol < 1e-5` or `LOUPDFT_CPHF_F32=0`). Leave `grid_level` and `conv_tol` at their defaults on `shielding` (override via `scf_options`).
- **Two-level `v11` speed stack (`xc="tenxc-v11"`):** uses the same SignedMid energy model and adds per-fit FP32 3-center Coulomb/GIAO Rys integrals and division-free FP32 `vxc_giao`/`fxc_giao` SGEMMs (`LOUPDFT_GIAO_F32=0` forces FP64), GPU Becke partition weights on the shared H-lean grid (up to 128 atoms; CPU fallback above), cached `(W_win, window_scale)` across levels, fixed 6-node tangent Gauss–Legendre quadrature (`nomega=6`, no endpoint derivatives), `V_lo`/`V_hi` rank reduction with a `1e-5` eigenvalue cutoff, `O(N² n_occ)` DIIS, converged inner FP32 CPHF (`5e-5` correlated / `3e-4` mean-field) and Z-vector (`5e-4`) solves with automatic FP64 fallback (or forced FP64 certification under `LOUPDFT_CPHF_F32=0`), and FP32 SCF (`5e-5` Ha / `5e-4`) on the warm-started mean-field level.
- `max_cycle` on `giao_shielding` is a separate budget **per solve**, including restarts and backtracking. Residual tolerances **do not bound errors in ppm**. Check orbital gaps, basis, grid and frequency convergence. The kinetic-energy density has no Dobson current correction; London centring does not establish exact local current-gauge invariance.
- Both v10 and v11 require native uncompressed RI, closed-shell all-electron molecules in vacuum on **one GPU**. No open shells, effective core potentials, external grids, solvent, embedding, tensor hypercontraction, nuclear gradients (including SCF-only), periodic forces or stress are provided by these presets.

[Verification and troubleshooting](verification.md#tenxc-v10-verification) · [Scope and alternatives](limitations.md#tenxc-v10-scope)

## NMR benchmarks { #nmr-benchmarks }

### Full NS372 panel (117 molecules, 372 sites)

| Method | Basis / Mode | ¹H MAE (124 sites, ppm) | Non-H MAE (248 sites, ppm) | All-site MAE (372 sites, ppm) | S13 (372 sites, %) | Summed time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Native PBE0 | `pcSseg-2` (default) | 0.150 | 25.286 | 16.907 | 3.0664 | 29.39 |
| Native PBE0 | `pcSseg-2` (`grid=1, tol=1e-6`) | 0.150 | 25.285 | 16.907 | 3.0665 | 23.69 |
| Native PBE0 | `pcSseg-3` | 0.195 | 25.772 | 17.247 | 3.2274 | 71.44* |
| TenXC v10 | `pcSseg-2` (default) | 0.135 | 3.196 | 2.175 | 0.6056 | 76.99 |
| **TenXC v10** | **`pcSseg-2` (`fast=True`)** | **0.135** | **3.189** | **2.171** | **0.6066** | **31.05** |
| **TenXC v11** | **Two-level + GPU H-lean grid** | **0.067** | **3.227** | **2.174** | **0.4758** | **28.27** |
| TenXC v10 | `pcSseg-3` | 0.049 | 3.405 | 2.286 | 0.4955 | 201.73† |

**Timing.** Unmarked rows were measured in a single same-process mirrored run (forward and reverse orders after warm-up, default production environment) on one exclusive **RTX 4000 Ada**. Relative to default PBE0/`pcSseg-2` (`29.39 s`), `v11` is **0.96×** (**1.04× faster**, faster on `90/117` molecules) and `v10 fast=True` is **1.06× slower**; relative to matched-settings PBE0 (`23.69 s`), `v11` is **1.19× slower** (faster on `47/117` molecules, including `5.48 s` vs `6.11 s` on the 36 H-free molecules) and `v10 fast=True` is **1.31× slower**. Relative to default `v10/pcSseg-2` (`76.99 s`), `v11` is **2.72× faster** (`117/117` molecules).

\* Separate exclusive **RTX A4000** run (`71.438 s`). **Do not compute speed ratios across the two GPUs.**  
† Separate exclusive **RTX 4000 Ada** run (`201.730 s`; `v10/pcSseg-2` took `77.968 s` on that build).

All rows use the same GIAO-CCSD(T)/`pcSseg-3` reference, so `pcSseg-2` and `v11` errors include basis mismatch. S13 averages 100 times each site's absolute error divided by its isotope's fixed retained reference range. On the **97 non-development molecules** (314 sites), S13 is **0.4641%** for `v11` vs **0.6000%** for `v10/pcSseg-2`, **0.6014%** for `v10/pcSseg-2 (fast=True)` and **0.4738%** for `v10/pcSseg-3`.

**Within-molecule ¹H spacings** remove a common shielding offset. Across 62 pairs in 29 molecules, contrast MAEs were **0.0953 / 0.0950 ppm** for PBE0 (`pcSseg-2` / `pcSseg-3`), **0.0807 / 0.0813 / 0.0387 ppm** for TenXC v10 (`pcSseg-2` / `pcSseg-2 fast` / `pcSseg-3`), and **0.0517 ppm** for **TenXC v11**. Splitting all 124 ¹H sites by bonding environment: on **C–H** (70 sites) `v11` achieves `0.0508 ppm` MAE (`+0.021 ppm` bias, `0.058 ppm` SD) vs `v10/pcSseg-2` `0.0998` and `v10/pcSseg-3` `0.0454 ppm`; on **other H** (54 sites, O–H / N–H / etc.) `v11` reaches `0.0885 ppm` MAE vs `v10/pcSseg-2` `0.1797` and `v10/pcSseg-3` `0.0531 ppm`.

**Settings.** All rows used `def2-universal-jkfit`, centroid GIAO and no fitted offsets. Strict rows used grid level 3, SCF `1e-10`/`1e-7`, `nomega=16`, `tol=1e-9`; `v10 (fast=True)` and `v11` used the fast settings above (max `v10 fast` vs strict shift: `0.006 ppm` ¹H, `0.365 ppm` heavy on `PN/³¹P`; on the 20 development molecules, `v11` agrees with tight FP64 two-level `v10` to `|ΔS13| = 0.0038 pp`, max `0.007 ppm` ¹H and `0.385 ppm` heavy on `P₄/³¹P`).

### Mixed basis diagnostic (TenXC v10 only, 8 reused development molecules)

This exploratory **single-level TenXC v10** comparison covers 9 ¹H and 14 non-H sites, not the full 117-molecule panel.

| Orbital basis | ¹H MAE (ppm) | Non-H MAE (ppm) | Summed time (s) |
| --- | ---: | ---: | ---: |
| Uniform `pcSseg-2` | 0.10969 | 3.471 | 2.969 |
| `pcSseg-3` on H, `pcSseg-2` elsewhere | 0.05422 | 3.637 | 4.076 |
| Uniform `pcSseg-3` | 0.03650 | 3.170 | 6.595 |

Assigning `pcSseg-3` to hydrogen in a single coupled calculation alters the whole molecular response and increased non-H MAE (sulfur in H₂S worsened and phosphorus in HCP remained problematic). Times cover fresh PySCF `gto.M` construction with an element-to-basis mapping, SCF and native NMR on one RTX 4000 Ada (averaging both mirrored orders after warm-up); they do **not** time `shielding`'s high-level loader or predict full-panel throughput.

**Protocol and attribution.** Derived aggregate metrics against GIAO-CCSD(T)/`pcSseg-3` from Schattenberg & Kaupp ([article](https://doi.org/10.1021/acs.jctc.1c00919), [supporting workbook](https://doi.org/10.1021/acs.jctc.1c00919.s002), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)); no raw SI data are reproduced. The 117-molecule panel includes 20 development molecules (not blind validation), and these absolute shielding errors against calculated references are not experimental chemical-shift claims. See the [full protocol and attribution](benchmarks.md#ns372-protocol).

## Sources { #sources }

The exchange window, scalar screening, signed subtraction and two-level basis decomposition define v10 and v11. See [Literature & Citations](reference/papers.md#tenxc-v10-sources) for the underlying range separation, gas models, RPA, kinetic-density weighting, GIAOs and shielding basis sets.
