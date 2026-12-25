---
description: TenXC v10 molecular energies and absolute GIAO shieldings — setup, energy model and response convergence.
---

# TenXC v10: molecular energies and GIAO shieldings

**TenXC v10 (SignedMid)** is an experimental model for closed-shell, all-electron molecules in vacuum on **one GPU**. It computes a correlated energy and its magnetic response. The results are **absolute orbital shieldings**, not chemical shifts; no reference compound, fitted offset or calibration data enter the calculation.

[Run water](#run-a-calculation) · [Choose a basis](#choose-an-orbital-basis) · [Inspect convergence](#explicit-molecule-energy-and-residuals) · [Read the model](#energy-model) · [Benchmarks](#nmr-benchmarks)

## Run a calculation

[Build for CUDA and install the molecular dependencies](install.md#tenxc-v10-setup). Pass both `xc="tenxc-v10"` and `device="native"` to opt in. This example uses illustrative water coordinates in ångströms, not a benchmark geometry.

```python
from loupdft.molecular_nmr import shielding

symbols = ["O", "H", "H"]
positions = [[0, 0, 0.11], [0, 0.76, -0.47], [0, -0.76, -0.47]]
sigma, iso = shielding(symbols, positions, xc="tenxc-v10", device="native")
sigma3, iso3 = shielding(symbols, positions, xc="tenxc-v10", device="native",
                         basis="pcSseg-3")
print("Tensor shape:", sigma.shape)
print("pcSseg-2 (ppm):", iso)
print("pcSseg-3 (ppm):", iso3)
```

Expect `(3, 3, 3)` and approximately `[341.952, 30.815, 30.815]` and `[340.201, 30.660, 30.660]` ppm, respectively. `sigma[i]` is the tensor at atom `i` (uniform-field axis first, magnetic-dipole axis second). `iso[i]` is its trace divided by three. The two hydrogens are symmetry equivalent, but the result retains **one entry per atom**, in input order.

## Choose an orbital basis

| Goal | `basis` in `shielding` | Interpretation |
| --- | --- | --- |
| Routine calculation | Omit it: `pcSseg-2` on every atom | Smaller uniform orbital space. |
| Absolute ¹H shieldings | `"pcSseg-3"` on every atom | Prefer this if resources permit. Proton errors were smaller on average, not necessarily at every site. |
| Explore a smaller calculation for ¹H only | [One basis name per atom](guide/nmr.md#mixed-basis-for-protons) | Assign `pcSseg-3` to H and `pcSseg-2` elsewhere **explicitly**. All sites respond to that change. |

Neither hydrogen nor an isotope label triggers a switch. Keep the **auxiliary** basis fixed when comparing orbital bases: `def2-universal-jkfit` is the default, without automatic substitution. `auxbasis="etb"` explicitly builds an even-tempered fit from the orbital basis.

!!! warning "Do not splice together results from different bases"
    A mixed basis describes a single coupled molecule. It can worsen even a heavy atom whose local basis was left unchanged. See the [uniform-basis comparison and separate eight-molecule diagnostic](benchmarks.md#tenxc-v10-basis-comparison) before choosing it. Neither comparison measures agreement with experimental shifts.

For charge, custom probes, keeping the converged calculation open and incompatible options, see the [Python API](reference/api.md#tenxc-v10-options).

## Explicit molecule, energy and residuals

`TenXCV7.v10(mol)` always uses the supplied PySCF molecule and its existing basis, including custom contractions. Here `pcSseg-3` is selected when constructing the molecule:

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

## Energy model

The self-consistent orbitals are stationary for the generalized Kohn–Sham (GKS) reference energy, not the final correlated energy. Two frequency integrals supply the nonlocal correlation. Their derivatives enter the shielding both directly and through orbital relaxation (the Z-vector equations).

### Exchange window and correlation

Instead of separate exchange fits and a long-range exchange kernel, v10 uses **one Coulomb-metric RI fit**, a signed exchange window and long-range direct RPA. For inverse ranges $L=0.45$, $H=2.60$, $f=H/\sqrt{2}$ and $x=(L^{-2}+f^{-2})^{-1/2}$ in bohr⁻¹, the exchange energy is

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

## Convergence and limits

- SCF checks the energy change (`conv_tol`, Ha) and largest absolute element of $FDS-SDF$ (`conv_tol_grad`). After these pass, a fresh FP64 Fock build must pass again and satisfy $4\|C_v^T F C_o\|_F<\mathtt{conv\_tol\_grad}$ for the occupied and virtual orbitals. This checks stationarity of the reference, not of the post-SCF energy. `single_switch=None` disables the early mixed-precision SCF stage.
- The full GIAO response includes the moving frequency endpoints, three magnetic CPHF directions, one real Z vector and three imaginary Z directions. `max_cycle` on `giao_shielding` is a separate budget **per solve**, including restarts and backtracking. Mixed precision and cached products can help form corrections. The full FP64 operator, including the numerical XC action, certifies each nonzero right-hand side: $\|b-Au\|_2<10^{-9}$ and $\|b-Au\|_2/\|b\|_2<\min(\mathtt{tol},10^{-9})$. A zero source needs no relative test. Stalling or exhaustion raises an error.
- These residuals **do not bound errors in ppm**. Check orbital gaps, basis, grid and frequency convergence. The kinetic-energy density has no Dobson current correction; London centring does not establish exact local current-gauge invariance.
- Use native uncompressed RI and the complete correlated response. No open shells, effective core potentials, external grids, solvent, embedding, tensor hypercontraction, nuclear gradients (including SCF-only), periodic forces or stress are provided by this preset.

[Verification and troubleshooting](verification.md#tenxc-v10-verification) · [Scope and alternatives](limitations.md#tenxc-v10-scope)

## NMR benchmarks { #nmr-benchmarks }

### Uniform bases (NS372: 117 molecules, 372 sites)

| Method | Basis | ¹H MAE (124 sites, ppm) | Non-H MAE (248 sites, ppm) | All-site MAE (372 sites, ppm) | S13 (372 sites, %) | Summed time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Native PBE0 | `pcSseg-2` | 0.150 | 25.286 | 16.907 | 3.0664 | 28.923 |
| Native PBE0 | `pcSseg-3` | 0.195 | 25.772 | 17.247 | 3.2274 | 71.438* |
| TenXC v10 | `pcSseg-2` (default) | 0.135 | 3.196 | 2.175 | 0.6056 | 77.968 |
| TenXC v10 | `pcSseg-3` | 0.049 | 3.405 | 2.286 | 0.4955 | 201.730 |

**Timing.** Unmarked times are summed whole-call estimates on one **RTX 4000 Ada**. PBE0/`pcSseg-2` used a separate matched-protocol run, not a same-process timing pair with TenXC v10.

\* PBE0/`pcSseg-3` took **71.438 s** on one **RTX A4000** with exclusive use. All timings average mirrored forward and reverse orders after warm-up. **Do not compute speed ratios across the two GPUs.**

All rows use the same GIAO-CCSD(T)/`pcSseg-3` reference, so `pcSseg-2` errors include basis mismatch. S13 averages 100 times each site's absolute error divided by its isotope's fixed retained reference range. Unlike mean absolute error (MAE) in ppm, it gives more weight per ppm to narrow-range isotopes.

**Within-molecule ¹H spacings** remove a common shielding offset. Across 62 pairs in 29 molecules, contrast MAEs for `pcSseg-2` and `pcSseg-3`, respectively, were **0.0953 ppm** and **0.0950 ppm** for PBE0, and **0.0807 ppm** and **0.0387 ppm** for TenXC v10.

**Settings.** All rows used `def2-universal-jkfit`, main grid level 3, SCF tolerances `1e-10`/`1e-7`, centroid GIAO and no fitted offsets. TenXC v10 used coarse/Dyson grids 0/1, frozen core, 16 frequencies and response `tol=1e-9`.

### Mixed basis diagnostic (8 reused development molecules)

This exploratory **TenXC v10 only** comparison covers 9 ¹H and 14 non-H sites, not the full 117-molecule panel.

| Orbital basis | ¹H MAE (ppm) | Non-H MAE (ppm) | Summed time (s) |
| --- | ---: | ---: | ---: |
| Uniform `pcSseg-2` | 0.10969 | 3.471 | 2.969 |
| `pcSseg-3` on H, `pcSseg-2` elsewhere | 0.05422 | 3.637 | 4.076 |
| Uniform `pcSseg-3` | 0.03650 | 3.170 | 6.595 |

Assigning `pcSseg-3` to hydrogen alters the coupled molecular response and increased non-H MAE (sulfur in H₂S worsened and phosphorus in HCP remained problematic). Times cover fresh PySCF `gto.M` construction with an element-to-basis mapping, SCF and native NMR on one RTX 4000 Ada (averaging both mirrored orders after warm-up); they do **not** time `shielding`'s high-level loader or predict full-panel throughput.

**Protocol and attribution.** Derived aggregate metrics against GIAO-CCSD(T)/`pcSseg-3` from Schattenberg & Kaupp ([article](https://doi.org/10.1021/acs.jctc.1c00919), [supporting workbook](https://doi.org/10.1021/acs.jctc.1c00919.s002), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)); no raw SI data are reproduced. The 117-molecule panel includes 20 development molecules (not blind validation), and these absolute shielding errors against calculated references are not experimental chemical-shift claims. See the [full protocol and attribution](benchmarks.md#ns372-protocol).

## Sources

The exchange window, scalar screening and signed subtraction define this model. See [Literature & Citations](reference/papers.md#tenxc-v10-sources) for the underlying range separation, gas models, RPA, kinetic-density weighting, GIAOs and shielding basis sets.
