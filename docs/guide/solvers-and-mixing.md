# Eigensolvers & SCF Mixing

LoupDFT batches every eigensolve across all `(k, spin)` channels on the GPU and pairs it with preconditioned Anderson (Pulay) density mixing on the reciprocal density sphere. Most systems converge well with the defaults, which adapt the mixing preconditioner and precision schedule automatically to cell geometry, vacuum, and occupations.

## Batched eigensolvers

Select the eigensolver at construction with the build-time parameter `eigensolver` (`"lobpcg"`, `"davidson"`, or `"chefsi"`). All three batch matrix products and dense factorizations across channels and support an occupation-weighted residual test so empty buffer bands never hold up an SCF iteration.

| Solver | `eigensolver` | Pseudopotentials | `real_gamma` | `precision="mixed"` | Best use |
| --- | --- | --- | --- | --- | --- |
| **3-block LOBPCG** *(default)* | `"lobpcg"` | NC, US, PAW | Yes | Yes (`Lobpcg<float>` → `LobpcgMixed`) | General default; fewest $H\psi$ applications |
| **2-block Davidson** | `"davidson"` | NC only | No | No (FP64 only) | Baseline comparison / reference debugging |
| **Chebyshev-filtered subspace iteration** | `"chefsi"` | NC, US, PAW (positive-definite $S$ only) | Yes | Yes (FP32 residual filter, FP64 Ritz) | Very large band counts where Rayleigh–Ritz dominates |

### Three-block LOBPCG (`"lobpcg"`, default)

LOBPCG maintains three blocks per channel—Ritz vectors $X$, preconditioned residuals $W$, and conjugate directions $P$—keeping $HP$ (and $SX, SW, SP$ for ultrasoft/PAW) updated linearly so each iteration costs one Hamiltonian application per band. On a fixed-potential triclinic Si$_2$O$_2$ benchmark from random vectors to residual $10^{-8}$, LOBPCG required **24 $H\psi$ applications per band** compared with **46–47** for two-block Davidson and **103–141** for CheFSI.

Key numerical safeguards and options:

- **Search-block orthonormalization with deflation:** `W` and `P` pass through a two-tier orthogonalization: CholeskyQR2 first, falling back to an FP64 eigendecomposition of the Gram matrix that drops linearly dependent or converged directions cleanly (assigning them diagonal energy `kDeadColumnEnergy = 1e3` Ha in the projected matrix rather than $10^8$ Ha, preventing precision loss in the dense eigensolver).
- **Mixed-precision rank loss (`6e2a676`):** If a trial block fails Cholesky normalization on any rank, multi-GPU runs reject the singular update collectively (`factor_update`), discard the step, and restart once from the last accepted vectors without conjugate directions. The solver runs in double precision for the remainder of that eigensolve, keeping the original iteration limit and residual tolerance. A failed final orthonormalization takes the same recovery path. Before returning, the restart checks both eigenvector residuals and orthonormality in the physical overlap metric (and on ROCm/HIP, rejects invalid rocSOLVER status values explicitly).
- **Hamiltonian-diagonal preconditioner (`precond`):** Instead of a pure kinetic preconditioner, LOBPCG preconditions residuals with

    $$K(\mathbf{G}) = \frac{1}{\eta + \frac{1}{2}\left(d + \sqrt{d^2 + \eta^2}\right)}, \qquad d = T\left(1 + \langle v_\tau \rangle\right) + \langle V_{\text{eff}} \rangle - \varepsilon_n,$$

    with `precond_eta=0.3` Ha. Mode `precond=1` *(default)* applies the diagonal preconditioner once occupations are known and non-fractional (and automatically on smeared cells containing $d$- or $f$-block species, where localized shells benefit from it—cutting $H$ applications on bcc Fe$_2$ from 10,368 to 8,064 and fcc Ni from 20,592 to 14,664), while keeping kinetic preconditioning on cold first steps and $sp$ metals such as Li$_{54}$. Set `precond=0` for pure kinetic or `precond=2` for diagonal preconditioning on every solve.
- **Shrinking search block (`shrink`, default `1`) & combined search reductions (`af11c76`):** In the double-precision tail (`shrink=1`), LOBPCG searches only along bands whose weighted residual still exceeds one-fifth of the target (plus two buffer bands above the occupied set), saving 2–5% on 64-atom cells and 12% on Si$_{216}$. Setting `shrink=2` also shrinks the FP32 phase, which usually costs extra SCF steps because empty-band directions contribute to the early density. Both `Lobpcg` and `LobpcgMixed` decide convergence and the next active search width from the same per-band residual norms via `LobpcgSearch`, reducing the maximum residual and widest active channel together across multi-GPU ranks in a single reduction, reusing already-computed norm lengths, and deferring search-index padding (`selected`) until the solver actually continues to another iteration.
- **Search-metric whitening and conjugate reuse:** `search_metric=2` (FP32) and `tail_metric=1` (FP64 tail) whiten $[W, P]$ inside the small Rayleigh–Ritz problem instead of orthonormalizing tall blocks (falling back to tall orthonormalization when ill-conditioned). `conj_reuse=1` forms the updated $X$ as $X c_X + P_{\text{new}}$ rather than multiplying all three blocks separately.

### Two-block Davidson (`"davidson"`)

Davidson expands $X$ with one block of Teter–Payne–Allan kinetic-preconditioned residuals $W$ and solves the $2 n_{\text{band}} \times 2 n_{\text{band}}$ Rayleigh–Ritz problem in `span[X, W]` (norm-conserving, complex wavefunctions, double precision only; requires $2 n_{\text{band}} \le n_{\text{pw}}$ at every k-point).

**Re-orthonormalization safeguard:** Each iteration projects $W$ against $X$ twice to remove cancellation error, then orthonormalizes $W$ through LoupDFT's three-tier ladder (CholeskyQR2 $\to$ MRCQR with a cuFFT trigonometric sketch and host QR $\to$ shifted CholeskyQR). When $2 n_{\text{band}}$ approaches the plane-wave basis size or converged bands leave rounding-noise residuals, falling back to MRCQR or shifted CholeskyQR can amplify residual components along $X$. Whenever the ladder reports a fallback tier (`tier > 0`), Davidson re-projects $W$ against $X$ and re-orthonormalizes up to three additional passes until plain CholeskyQR2 succeeds.

### Chebyshev-filtered subspace iteration (`"chefsi"`)

CheFSI filters the wavefunction block with a degree-$m$ scaled Chebyshev polynomial of $H$ (Zhou & Saad) that damps the spectrum above the highest Ritz value up to an upper bound estimated by 10 Lanczos iterations, followed by one orthonormalization and one $n_{\text{band}} \times n_{\text{band}}$ Rayleigh–Ritz step.

- **Filter degree (`chefsi_degree`, default `8`):** Build-time. Any integer $\ge 2$ uses a fixed polynomial degree; `chefsi_degree=0` selects an adaptive degree per iteration between `4` and `40` based on the slowest unconverged band's Chebyshev damping factor (Zhou & Saad / ChASE).
- **Single-precision residual filter (`precision="mixed"`):** Evaluates $p(A)x = p(\varepsilon)x + d$ by running the Chebyshev recurrence on the residual correction $d$ in FP32 while keeping $x$ and Rayleigh–Ritz in FP64.
- **Real $\Gamma$ and ultrasoft/PAW:** Supports `real_gamma`, and handles ultrasoft/PAW overlaps via the generalized operator $S^{-1} H$ with $S^{-1} = I - B K B^\dagger$ formed by the Woodbury identity.

!!! warning "PAW indefinite-$S$ caveat for CheFSI"
    Some PAW data sets have an **indefinite overlap matrix $S$** on the plane-wave basis (for example, JTH 1.1 Si exhibits one negative eigenvalue of $S$ per atom near $-0.004$ at any plane-wave cutoff). When $S$ has negative directions, $S^{-1} H$ develops complex eigenvalue pairs and cannot be filtered with real Chebyshev polynomials. CheFSI checks the inertia of the Woodbury matrix via `s_negative_directions()` before filtering and **explicitly refuses** with an error if any negative direction is found (no deflation is applied). Use `eigensolver="lobpcg"` (the default), which operates only within the physical occupied-band span and is unaffected.

### Direct minimization fallback (`direct_min`)

For difficult systems where fixed-point density mixing stalls (such as correlated DFT+U insulators like LiFePO$_4$ or narrow-gap cells), LoupDFT provides a preconditioned conjugate-gradient direct energy minimizer (Grassmann CG for fixed occupations; ensemble free-energy direct minimization over orbitals and an auxiliary subspace Hamiltonian for smearing, ultrasoft, and PAW):

- `direct_min=0` *(default)*: off.
- `direct_min=1`: run direct minimization if Anderson SCF has not converged after `scf_max_iter` steps.
- `direct_min=2`: switch to direct minimization unconditionally after `direct_min_start` (default `4`) SCF iterations.
- `direct_min_iter` (default `200`): maximum direct-minimization iterations.

Pass `direct_min` at `System(...)` construction so the device arena reserves its five extra wavefunction work blocks. Not available with `k_window`, multi-GPU, or ultrasoft/PAW + DFT+U.

## Density mixing

LoupDFT uses Anderson (Pulay) mixing on the reciprocal density sphere over `mix_history` (default `8`) residual differences, with a Coulomb-emphasizing inner-product metric $(G^2 + q_1^2)/G^2$ (`mix_metric_q1=0.8` $\text{Bohr}^{-1}$) and Tikhonov-regularized normal equations that reset automatically if the history Gram matrix becomes ill-conditioned. For `nspin=2`, the charge density $\rho = \rho_\uparrow + \rho_\downarrow$ and magnetization $m = \rho_\uparrow - \rho_\downarrow$ are mixed together, with magnetization taking the unscreened step `mix_alpha_mag` (default `1.0`).

For meta-GGAs (`xc="r2scan"`), `mix_tau=1` *(default)* carries the kinetic energy density $\tau(\mathbf{r})$ as a **passenger** that takes the density's Anderson coefficients and plain step $\alpha$ without entering the inner products (and without clipping), adding the convergence check $\int|\tau_{\text{out}}-\tau_{\text{in}}| / \int\tau_{\text{out}} < 10\,\texttt{scf\_rtol}$. This cures period-2 oscillation on correlated meta-GGA systems such as AFM-II FeO (converging in 27–31 steps instead of oscillating past 300). Setting `mix_tau=0` takes each step's output $\tau$ whole.

### Preconditioning stack: Kerker, dielectric model, and LDOS

LoupDFT automatically selects one of four charge-preconditioning regimes based on the cell's shortest reciprocal vector $G_{\min}$, vacuum fraction (fraction of grid points with starting $\rho < 10^{-4}\,e/\text{Bohr}^3$), whether material spans the cell along at least one axis, and occupations:

| Regime | Automatic trigger | Charge preconditioner | Typical `mix_alpha` |
| --- | --- | --- | --- |
| **Plain Anderson** | Small bulk cells ($G_{\min} \ge 0.45\,\text{Bohr}^{-1}$), isolated molecules in vacuum | $\alpha R(\mathbf{G})$ | `0.6` |
| **Kerker filter** | Bulk insulators: fixed occupations, $G_{\min} < 0.45\,\text{Bohr}^{-1}$ (cell $>14\text{ Bohr}$), vacuum $< 2\%$ | $\alpha \dfrac{G^2}{G^2 + q_0^2} R(\mathbf{G})$ with $q_0 = 0.65\,\text{Bohr}^{-1}$ | `0.9` |
| **Dielectric model** | Insulating slabs/wires next to vacuum: fixed occupations, $G_{\min} < 0.45\,\text{Bohr}^{-1}$, vacuum $\ge 2\%$, material spans $\ge 1$ axis | GMRES solve of $(1 - \chi_0^{\text{diel}} v_c) y = R$ with localized Resta kernel | `0.9` |
| **LDOS screening** | Elongated metals / metal slabs: smearing active, $G_{\min} < 0.6\,\text{Bohr}^{-1}$ | GMRES solve of $(1 - \chi_0^{\text{LDOS}} v_c) y = R$ | `0.6` (or `0.9` if combined with dielectric) |

After every `s.scf()`, the returned dictionary reports the resolved choices: `res["mix_kerker_q0"]`, `res["mix_alpha"]`, `res["mix_diel_local"]` (`-1` off, `0` uniform, `1` local), and `res["mix_diel_eps"]`. When 2D Coulomb truncation (`coulomb_truncation="2d"`) is enabled on a slab, the dielectric and LDOS GMRES screening operators automatically use the truncated 2D Coulomb kernel $(4\pi/G^2)\,f_{2\mathrm{D}}(\mathbf{G})$.

#### Dielectric model for insulators next to vacuum

Following Herbst & Levitt (*J. Phys.: Condens. Matter* **33**, 085503 (2021)) and Resta's semiconductor model (*Phys. Rev. B* **16**, 2717 (1977)), LoupDFT models a gapped slab in vacuum via a localized susceptibility

$$\chi_0^{\text{diel}} V = w - L \frac{\langle w \rangle}{\langle L \rangle}, \qquad w = \sqrt{L}\, K \sqrt{L}\, V, \qquad K(G) = -\frac{(\varepsilon - 1)\, k_{\text{TF}}^2 G^2}{4\pi\big(k_{\text{TF}}^2 + (\varepsilon - 1)G^2\big)},$$

where $L(\mathbf{r}) = \rho(\mathbf{r}) / (\rho(\mathbf{r}) + \rho_0)$ (`mix_diel_rho0=1e-3`, `mix_diel_ktf=0.8` $\text{Bohr}^{-1}$) locates the material and the $-L\langle w\rangle/\langle L\rangle$ correction conserves cell charge across the vacuum interface. When `mix_diel_eps < 0` *(default)*, the permittivity $\varepsilon$ is updated at each SCF step from the current Kohn–Sham band gap $E_g$ (Ha):

$$\varepsilon = \min\!\left(\varepsilon_{\max},\; 1 + \left(\frac{E_{\text{ref}}}{E_g}\right)^{0.92}\right), \qquad E_{\text{ref}} = 0.29\text{ Ha}\;(7.9\text{ eV}), \quad \varepsilon_{\max} = 20.0.$$

Measured on an RTX 4000 Ada (`6x6x1` k-mesh, 20 Bohr vacuum, two seeds per cell):

| Slab system | Plain Anderson (`mix_diel_eps=0`) | Automatic dielectric model ($\varepsilon$ chosen) |
| --- | --- | --- |
| H-Si(111), 4 bilayers ($E_g = 0.95\text{ eV}$) | 18, 17 steps (0.91 s) | **16, 13 steps** (0.68 s; $\varepsilon = 8.0$) |
| H-Si(111), 8 bilayers ($E_g = 0.77\text{ eV}$) | 43, 33 steps (6.03 s) | **13, 13 steps** (1.58 s; $\varepsilon = 9.5$) |
| H-Si(111), 12 bilayers ($E_g = 0.73\text{ eV}$) | 26, 33 steps (7.99 s) | **14, 14 steps** (3.63 s; $\varepsilon = 10.0$) |
| H-Si(111), 16 bilayers ($E_g = 0.71\text{ eV}$) | Failed in 80 steps (wrong state) | **15, 14 steps** (6.45 s; $\varepsilon = 10.2$) |
| LiF(001), 6 / 12 layers ($E_g = 6.4\text{ eV}$) | 14, 14 / 15, 15 steps | **14, 14 / 14, 15 steps** ($\varepsilon = 2.2$) |

A uniform Kerker filter ($q_0 = 0.65$) took the Si(111) slabs 18–29 steps and the LiF(001) slabs 21–35 steps, because over-damping an ionic wide-gap slab slows convergence. Set `mix_diel_eps=0` to disable the dielectric model, or pass an explicit permittivity $> 1$ (mutually exclusive with explicit `mix_kerker_q0 > 0`).

#### LDOS preconditioning for metals in long cells

For smeared metals with $G_{\min} < 0.6\,\text{Bohr}^{-1}$ (`mix_ldos=-1` automatic, `1` on, `0` off), LoupDFT computes the local density of states at the Fermi level $D(\mathbf{r})$ each step (modeled with a positive Gaussian weight of width `smearing_width` for every smearing scheme) and solves $(1 - \chi_0^{\text{LDOS}} v_c) y = R$ on the density sphere via restarted GMRES (`kScreenKrylov=30`, tolerance `mix_screen_tol=1e-3`, max applications `mix_screen_iter=90`), right-preconditioned by the homogeneous medium $1 + 4\pi\langle D\rangle/G^2$. LDOS screening damps long-wavelength charge sloshing in metallic slabs without empirical parameters (saving roughly a third of SCF steps over Kerker on metal slabs) and combines seamlessly with the dielectric term in the same GMRES solve for metal-on-insulator interfaces. On metallic slabs that still need more band relaxation per potential step, `eig_iter_slab` (default `0`, e.g., `6`) raises the minimum eigensolver iterations per SCF step on smeared slab cells without slowing bulk metals.

#### FCC-resolved mixing (`mix_fcc_repeats=N`)

For a distorted $N \times N \times N$ repetition of a conventional FCC cell aligned with the supercell axes, setting `scf(mix_fcc_repeats=N)` (run-time parameter, default `0`) partitions the reciprocal density sphere into two subsets:

1. **Parent-lattice components:** Miller indices $(h, k, l)$ divisible by $N$ whose reduced indices $(h/N, k/N, l/N)$ are all even or all odd (the conventional FCC reciprocal lattice).
2. **Remaining supercell components:** All other $\mathbf{G}$-vectors in the density sphere.

The mixer fits separate Anderson coefficients $\gamma$ for each partition while keeping all atoms and all plane waves in the SCF. Spin-polarized calculations (`nspin=2`), auxiliary vectors (Hubbard occupations / PAW `becsum`), and active LDOS preconditioning fall back automatically to the global Anderson fit.

## Cold-start guesses (`start_guess`)

By default (`start_guess=0`), a cold SCF begins from damped Gaussian random numbers in single precision. Three optional guesses are available (run-time parameter):

| `start_guess` | Strategy | Notes |
| --- | --- | --- |
| `0` *(default)* | Damped random numbers, $1/(1 + \lvert\mathbf{k}+\mathbf{G}\rvert^2/2)$ | Reliable across all materials; deterministic for a given `seed` |
| `1` | Lowest kinetic-energy plane waves + small dense perturbation | Helps free-electron metals (Li$_{54}$: 20–21 $\to$ 14 steps), but slowed ferromagnetic Fe |
| `2` | Atomic orbitals from UPF files (s/p Gaussians if absent) + plane waves, Ritz-selected if $> n_{\text{band}}$ | Helpful for localized/covalent systems; falls back when trial space exceeds $2 n_{\text{band}}$ or arena |
| `3` | Atomic orbitals + $n_{\text{band}}$ low plane waves, Ritz-selected | Same fallback rules; falls back to `0` with ultrasoft/PAW overlap |

Because the best guess depends on the material, `start_guess=0` remains the default. `res["start_guess"]` reports the guess actually built (which may fall back to a simpler mode if constraints apply).

## Precision & eigensolver schedule parameters

In mixed precision (`precision="mixed"`, default), LoupDFT runs `Lobpcg<float>` until the density error drops below `fp32_until` or stalls, then promotes wavefunctions to `LobpcgMixed` (FP64 $X, HX$; FP32 search directions $W, P$). Between solves of a norm-conserving cell without Hubbard U, `LobpcgMixed` updates $HX$ incrementally in FP32 from $V_{\text{new}} - V_{\text{old}}$ and recomputes $HX$ in full FP64 whenever the residual drops by $100\times$.

On Ampere and newer NVIDIA GPUs, a large cold start can use TF32 inputs
and FP32 accumulation for tall orbital products in the first three SCF
steps, only while the requested eigensolver tolerance is at least `1e-3`.
This applies to unsmeared, spin-unpolarized norm-conserving systems
without Hubbard U or CUDA graphs, with at least 256 bands per GPU, or
at least 128 bands per GPU and four k-points across all ranks. K-point
splits keep the full band count. The predictor does not apply to
restarts. The next eigensolve rebuilds the Hamiltonian images; the
convergence tolerances and final precision do not change. Iteration
counts can change. Set `LOUPDFT_PW_TF32=0` to disable this predictor
without disabling mixed precision.

For a cold, unsmeared, spin-unpolarized real $\Gamma$ calculation with
at least 128 bands, the default mixed LOBPCG schedule can combine the
rotation within the existing orbitals with the first expanded solve
when updating the potential in the high-accuracy phase. In that phase,
search directions below half the residual target can be omitted.
The single-precision phase is unchanged. All orbitals remain in
the projected problem, two empty levels are protected when available,
and the solver rechecks the full weighted residual after rotation.
This requires `shrink=1`, norm-conserving data, no Hubbard U and no CUDA
graphs. Restarts and repeated SCF steps keep the ordinary schedule.
`LOUPDFT_PW_COMPACT_RITZ=0` disables the change; `1` also enables it
for smaller eligible blocks. With `profile=1`, `Ritz order N` reports
the number and time of projected solves of order `N`.

| Parameter | Scope | Default | Description |
| --- | --- | --- | --- |
| `precision` | Build | `"mixed"` | `"mixed"` (FP32 $\to$ FP64 Ritz tail) or `"double"` (FP64 throughout) |
| `scf_etol` | Run | `1e-9` | Free-energy convergence threshold ($\text{Ha}/\text{atom}$) |
| `scf_rtol` | Run | `1e-7` | Relative density residual threshold $\int\lvert\rho_{\text{out}}-\rho_{\text{in}}\rvert / N_e$ |
| `scf_max_iter` | Run | `100` | Maximum SCF iterations |
| `fp32_until` | Run | `1e-4` | Density error below which the SCF switches from FP32 to the FP64 tail |
| `fp32_ritz` | Build | `1` | Solve real-$\Gamma$ FP32 Rayleigh–Ritz eigenproblems in FP32 (`1`) or FP64 (`0`) |
| `fp32_mix_reset` | Run | `3` | Mixer history reset at FP32$\to$FP64 switch: `0` keep, `1` reset on stall, `2` always reset, `3` reset on stall or repeated step for fixed occupations |
| `fp32_eig_floor` | Run | `2e-5` | Minimum eigensolver residual requested in FP32 |
| `fp32_eig_floor_per_ecut` | Run | `0.0` | Optional cutoff-scaled FP32 floor ($\times\text{ecut}$); solvers already stop if residuals turn upward |
| `eig_iter` | Run | `4` | Max eigensolver iterations per SCF step |
| `eig_tol_factor` | Run | `0.1` | Eigensolver tolerance as a fraction of the current density error |
| `eig_tol_floor` | Run | `1e-11` | Minimum eigensolver residual requested in FP64 |
| `eig_noise_ratio` | Run | `5.0` | If eigenvector residual exceeds `eig_noise_ratio * rho_err`, repeat the step in FP64 at the same potential instead of mixing noise (at most 3 in a row; `0` disables) |
| `mix_stall_reset` | Run | `0` | If $> 0$, empty mixer history after this many FP64 steps without reducing `rho_err` below $0.7\times$ its best value |
| `final_residual` | Run | `1` | Evaluate `final_residual` and `final_orthonormality` at the rebuilt output Hamiltonian after convergence (`0` skips) |

!!! tip "Tail-solver micro-knobs"
    Five build-time switches tune `LobpcgMixed` (defaults are already optimal on Ada/Ampere): `tail_eig=2` (solve only the lowest $n_{\text{band}}$ eigenpairs for real $\Gamma$), `tail_metric=1` (whiten search directions in the small problem), `tail_gram=1` (single exact $Y^\dagger Y$ Gram matrix), `tail_rot=2` (block-diagonal FP64 + off-diagonal FP32 rotations in both update and refresh), and `tail_ortho=1` (single-precision correction when handing over near-orthonormal FP32 blocks).

### Measured cold r²SCAN recipe for displaced Si216 (and the Si64 vs. Si8 tradeoff)

For a cold r²SCAN calculation on a $3 \times 3 \times 3$ repetition of the conventional 8-atom diamond silicon cell (216 atoms, 15 Ha cutoff, $\Gamma$-only, 518 bands, mixed precision, symmetry off), combining Kerker screening, an earlier FP32 exit, a slightly looser eigensolver ratio, and FCC-resolved mixing reduced the SCF from **15 to 13 iterations** on two independently displaced geometries:

```python
result = silicon216_system.scf(
    mix_kerker_q0=0.65,
    mix_alpha=0.9,
    fp32_until=0.003,
    eig_tol_factor=0.18,
    mix_fcc_repeats=3,
    scf_rtol=1e-9,
    scf_etol=1e-11,
)
```

Measured results and important caveats:

- **RTX A4000 (Trillian) wall times (including setup, forces, and stress):** Median times fell from **29.59 s to 25.24 s** on the first displaced Si$_{216}$ geometry and from **28.52 s to 25.39 s** on the second. With global mixing (`mix_fcc_repeats=0`), the same precision/eigensolver schedule took 14 iterations on both geometries; on a third displaced Si$_{216}$ geometry, both took 14 iterations. On smaller LiF cells, the FCC partition increased iteration counts.
- **Cell-size screening tradeoff (Si$_{64}$ vs. Si$_8$):** On displaced Si$_{64}$, `mix_kerker_q0=0.65` with `mix_alpha=0.9` cut iterations from **27 to 14**; on the smaller 8-atom Si$_8$ cell, the very same settings **increased iterations from 21 to 36**. This is why LoupDFT's automatic Kerker rule (`mix_kerker_q0=-1`, `mix_alpha=-1`) engages only when $G_{\min} < 0.45\,\text{Bohr}^{-1}$ (cells larger than ~14 Bohr)—leaving Si$_8$ ($G_{\min} = 0.61\,\text{Bohr}^{-1}$) on the plain step while automatically screening Si$_{64}$ and Si$_{216}$.

## Related pages

- [Plane-Wave Periodic DFT](plane-wave.md) for FFT kernels, precision progression, and Ozaki GEMM emulation
- [Warm Restarts & XL-BOMD](restarts-and-xlbomd.md) for geometry-to-geometry density propagation and step-budgeted dynamics
- [Performance Benchmarks](../benchmarks.md) for full timing comparisons against Quantum ESPRESSO
