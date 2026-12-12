# TenXC: Range-Separated Fifth-Rung Functional on GPU

**TenXC** (`loupdft.tenxc.TenXC`) is LoupDFT's native GPU range-separated hybrid and fifth-rung post-SCF electronic-energy engine, built directly on the molecular Gaussian-type orbital (GTO) density-fitting and Becke-grid stack ([Molecular GTO & DF-RKS](guide/molecular-gto.md)). Rather than relying on empirical dispersion corrections or external post-HF codes, TenXC couples a short-range semilocal exchange-correlation functional with exact long-range Hartree–Fock exchange and GPU-native long-range random-phase-approximation (`lr-dRPA`), renormalized single-excitation (`rSE`), optional all-order exchange-ring (`AC-SOSEX` / `AXK`), and opposite-spin second-order (`OS-MP2`) correlation terms.

!!! warning "Experimental scope"
    TenXC v3 is an **experimental, opt-in electronic-energy model** (see `plans/tenxc-v3.md`). The Phase 2 direct-validation configuration and the `TenXC.screened` preset are opt-in and carry no neural residual, no empirical D3/D4 dispersion, no complete-basis-set claim, no general many-electron open-shell solver, and no post-SCF analytical nuclear forces. See [Known limits, scope, and active directions](#known-limits-scope-and-active-directions) and [Limitations & Roadmap](limitations.md) before relying on it for production workflows.

---

## Motivation and Design Philosophy

Standard semilocal Kohn–Sham functionals (such as PBE and $\mathrm{r}^2\mathrm{SCAN}$) evaluate quickly on molecular grids but suffer from two persistent failures:

1. **Delocalization and one-electron self-interaction error (SIE)**, which systematically underestimate reaction barrier heights and overstabilize stretched odd-electron bonds such as $\mathrm{H}_2^+$.
2. **Missing long-range non-local correlation**, leaving out the asymptotic $-C_6/R^6$ London dispersion interaction unless an empirical correction (D3/D4) is bolted on.

Global hybrids mitigate short-range SIE by mixing a constant fraction of exact exchange everywhere, but they still lack non-local correlation and leave incorrect $-a_x/r$ asymptotic exchange decay. **Range-separated fifth-rung functionals** resolve both regimes cleanly by splitting the interelectronic Coulomb operator into a short-range piece handled by compact semilocal DFT (plus optional short-range hybrid exchange and opposite-spin MP2) and a smooth long-range piece treated with 100% exact exchange and non-local many-body correlation (`lr-dRPA`, `rSE`, and optional `AC-SOSEX`/`AXK`).

TenXC v3 implements this physical decomposition natively on GPU around a **two-tier architecture**:

- **Tier 1 (Reference RSH / CAM-SCF):** Converges closed-shell (or spin-scaled one-electron) orbitals under configurable short-range ($a_{\mathrm{sr,scf}}$) and long-range ($a_{\mathrm{lr,scf}}$) exact exchange fractions, native GPU short-range exchange-correlation (`chg`, `hjs`, or `r2scan`), and an optional short-range `neural_xc_hook(dm, grid)` callback. In the Phase 2 configuration, setting $a_{\mathrm{sr,scf}} = 0$ and $a_{\mathrm{lr,scf}} = 1$ avoids constructing full-range exact exchange $K^{\mathrm{full}}$ during SCF iterations while computing $K^{\mathrm{lr}}$ on a pruned or compressed smooth long-range auxiliary basis.
- **Tier 2 (Post-SCF Target & Fifth-Rung Correlation):** Re-evaluates the target base energy and target Fock operator ($a_{\mathrm{lr}} = 1$, $a_{\mathrm{sr}}$) on the converged Tier-1 orbitals, adds semicanonical renormalized single excitations (`rSE`) to account for orbital relaxation toward the target Fock operator, and evaluates GPU Sylvester RI long-range `dRPA` (optionally with `AC-SOSEX` or `AXK`) plus scaled opposite-spin correlation (`sr` or `sr_cross`, optionally $\kappa$-regularized).

Because the smooth long-range kernel $\mathrm{erf}(\mu r_{12})/r_{12}$ has a numerically low-rank auxiliary metric, the long-range three-center tensor can be pruned or spectrally compressed aggressively, making the entire fifth-rung correlation step take only tens of milliseconds to a few seconds on a single workstation GPU.

---

## Mathematical Formulation and Energy Decomposition

### Range-Separated Coulomb Splitting

For a finite range-separation parameter $\mu \equiv \omega > 0$ (default $\mu = 0.42\ \mathrm{bohr}^{-1}$), the Coulomb interaction is partitioned via the error function:

$$
\frac{1}{r_{12}} = \underbrace{\frac{\mathrm{erfc}(\mu r_{12})}{r_{12}}}_{v_{ee}^{\mathrm{sr}}(r_{12})} + \underbrace{\frac{\mathrm{erf}(\mu r_{12})}{r_{12}}}_{v_{ee}^{\mathrm{lr}}(r_{12})}.
$$

`TenXC` strictly requires $0 < \mu < \infty$: inside `DensityFit`, $\omega = 0$ denotes the full Coulomb kernel $1/r_{12}$ (not a vanishing long-range interaction), while $\omega < 0$ selects the complementary short-range kernel $\mathrm{erfc}(\lvert\omega\rvert r_{12})/r_{12}$.

### Tier-1 Reference SCF Energy and Potential

For a closed-shell molecule with occupied orbitals $C_{\mathrm{occ}}$, factorized density $C_o = \sqrt{2}\,C_{\mathrm{occ}}$, and one-particle density matrix $D = C_o C_o^\top$, let $s = a_{\mathrm{sr,scf}} \in [0, 1]$ (`a_sr_scf`) and $l = a_{\mathrm{lr,scf}} \in [0, 1]$ (`a_lr_scf`). Using $K^{\mathrm{sr}} = K^{\mathrm{full}} - K^{\mathrm{lr}}$, the CAM exact exchange operator and energy are

$$
K^{\mathrm{CAM,scf}}[D] = s K^{\mathrm{full}}[D] + (l - s) K^{\mathrm{lr}}[D], \qquad
E_x^{\mathrm{HF,scf}} = s E_x^{\mathrm{full}} + (l - s) E_x^{\mathrm{lr}},
$$

where $E_x^{\bullet} = -\frac{1}{4}\mathrm{Tr}\!\left(D K^{\bullet}[D]\right)$ and $K^{\mathrm{CAM,scf}}$ enters the closed-shell Fock matrix with the standard $-\frac{1}{2}$ factor. The complementary semilocal exchange uses the same parent functional (PBE or $\mathrm{r}^2\mathrm{SCAN}$):

$$
E_x^{\mathrm{sl,scf}} = (1 - s)\,E_x^{\mathrm{sr}}(\mu) + (1 - l)\!\left[E_x^{\mathrm{full}} - E_x^{\mathrm{sr}}(\mu)\right].
$$

When $s = l$, the $\mu$-dependent short-range exchange cancels identically and full-range hybrid exchange is recovered independently of $\mu$. Combining nuclear repulsion, core Hamiltonian $h$, full-range Hartree $J[D]$, scaled short-range correlation $c_{\mathrm{sr}} E_c^{\mathrm{sr}}(\mu)$ (`c_sr_scale`), and any optional short-range residual callback $E_{\mathrm{nl}}[D]$ (`neural_xc_hook`) gives the Tier-1 SCF energy:

$$
E_{\mathrm{SCF}} = E_{\mathrm{nuc}} + \mathrm{Tr}(D h) + E_J[D] + s E_x^{\mathrm{full}} + (l - s) E_x^{\mathrm{lr}} + E_x^{\mathrm{sl,scf}} + c_{\mathrm{sr}} E_c^{\mathrm{sr}}(\mu) + E_{\mathrm{nl}}[D].
$$

For one-electron systems ($N_e = 1$, such as $\mathrm{H}_2^+$), TenXC runs an exact spin-scaled branch using the orbital fractions $(s, l)$, evaluating semilocal exchange via $E_x[\rho_\alpha, 0] = \frac{1}{2} E_x[2\rho_\alpha]$ and $V_x[\rho_\alpha, 0] = V_x[2\rho_\alpha]$ with semilocal correlation omitted.

### Short-Range Exchange and Complementary Correlation Models

All short-range grid kernels are implemented natively in `src/operators/xc_sr.hpp` and dispatched on GPU inside `GtoGrid`:

| Option | Kernel | Formulation |
| :--- | :--- | :--- |
| `sr_x="chg"` | `xcg_sr_pbe_x_chg` | Chai–Head-Gordon (2008) attenuation of PBE exchange by the Gill–Adamson–Pople (1996) UEG factor: $e_x^{\mathrm{sr,CHG}}(\rho,\sigma;\mu) = e_x^{\mathrm{PBE}}(\rho,\sigma)\,F_{\mathrm{sr}}^{\mathrm{UEG}}(k_F/\mu)$. |
| `sr_x="hjs"` | `xcg_sr_pbe_x_hjs` | Henderson–Janesko–Scuseria (2008) short-range PBE model exchange hole $F_x^{\mathrm{HJS}}(s,\nu)$ with reduced gradient $s = \lvert\nabla\rho\rvert/(2 k_F \rho)$ and $\nu = \mu/k_F$, differentiated analytically via forward-mode dual numbers (`Dual2`; matches Libxc `gga_x_hjs_pbe` to $<10^{-12}$ in energy and $<10^{-10}$ in potential). |
| `sr_x="r2scan"` | `xcg_sr_r2scan_x` | Experimental meta-GGA model multiplying full $\mathrm{r}^2\mathrm{SCAN}$ exchange by the HJS hole ratio: $e_x^{\mathrm{sr\text{-}r^2SCAN}}(\rho,\sigma,\tau;\mu) = e_x^{\mathrm{r^2SCAN}}(\rho,\sigma,\tau)\,F_x^{\mathrm{HJS}}(s,\nu)/F_x^{\mathrm{HJS}}(s,0)$. |

!!! note "Model-hole and clipping contract for `sr_x='r2scan'`"
    Multiplying $\mathrm{r}^2\mathrm{SCAN}$ by $F_x^{\mathrm{HJS}}(s,\nu)/F_x^{\mathrm{HJS}}(s,0)$ recovers exact $\mathrm{r}^2\mathrm{SCAN}$ at $\mu = 0$, but it is an **attenuated model hole**, not an analytical range-separated derivation of the $\mathrm{r}^2\mathrm{SCAN}$ exchange hole. At fixed $\mu$, the denominator $F_x^{\mathrm{HJS}}(s,0)$ carries zero $\nu$-derivative while the numerator propagates $\partial\nu/\partial\rho = -\nu/(3\rho)$. Whenever the kinetic-energy density falls below the von Weizsäcker bound ($\tau < \tau_W = \lvert\nabla\rho\rvert^2/(8\rho)$), `r2scan_clipped_derivatives` propagates derivatives through the active branch $\tau_W(\rho,\sigma)$ rather than differentiating the inactive $\tau$.

For complementary short-range correlation (`sr_corr`), LoupDFT uses a smooth, pole-free $C^\infty$ $4\times 4$ bicubic polynomial fit $g_{\mathrm{lr}}(r_s, \mu) \in (0, 1)$ (`ueg_lr_drpa_frac`) to the exact Lindhard uniform-electron-gas (UEG) long-range dRPA correlation fraction (RMSE $2.7\times 10^{-4}\ \mathrm{Ha/e}$, $<9\times 10^{-5}\ \mathrm{Ha/e}$ over molecular valence densities $r_s \in [0.5, 4.0]$ at $\mu = 0.42$):

- **PBE parents (`sr_x` in `{"chg", "hjs"}`, `xcg_sr_pbe_c`):** Combines the Goll–Werner–Stoll (2005) short-range PBE model $\varepsilon_c^{\mathrm{PW92}}(r_s)(1 - g_{\mathrm{lr}}) + H_{\mathrm{sr}}(\rho,\sigma;\mu)$ (with $\beta_{\mathrm{sr}} = \beta_0 (1 - g_{\mathrm{lr}})^2$) and, when `sr_corr="drpa"` ($\lambda_{\mathrm{bd}} = 1$), adds the damped beyond-dRPA long-range UEG complement (Zhu et al., 2010):

    $$
    \varepsilon_c^{\mathrm{sr\text{-}PBE}}(\rho,\sigma;\mu) = \varepsilon_c^{\mathrm{PW92}}(r_s)\!\left(1 - g_{\mathrm{lr}}(r_s,\mu)\right) + H_{\mathrm{sr}}(\rho,\sigma;\mu) + \lambda_{\mathrm{bd}}\,\frac{g_{\mathrm{lr}}(r_s,\mu)\!\left[\varepsilon_c^{\mathrm{PW92}}(r_s) - \varepsilon_c^{\mathrm{dRPA}}(r_s)\right]}{1 + 0.25\,t^2},
    $$

    where $\varepsilon_c^{\mathrm{PW92}}$ ($p=1$) and $\varepsilon_c^{\mathrm{dRPA}}$ ($p=3/4$) follow Perdew & Wang (1992), Table I. Setting `sr_corr="sr_pbe"` sets $\lambda_{\mathrm{bd}} = 0$ (useful when combining with `AC-SOSEX` or `AXK`).

- **$\mathrm{r}^2\mathrm{SCAN}$ parent (`sr_x="r2scan"`, `xcg_sr_r2scan_c`):** Scales full $\mathrm{r}^2\mathrm{SCAN}$ correlation by the fitted UEG factor

    $$
    e_c^{\mathrm{sr\text{-}r^2SCAN}}(\rho,\sigma,\tau;\mu) = e_c^{\mathrm{r^2SCAN}}(\rho,\sigma,\tau)\,\eta(r_s,\mu), \qquad
    \eta(r_s,\mu) = (1 - g_{\mathrm{lr}}) + \lambda_{\mathrm{bd}}\,g_{\mathrm{lr}}\!\left(1 - \frac{\varepsilon_c^{\mathrm{dRPA}}(r_s)}{\varepsilon_c^{\mathrm{PW92}}(r_s)}\right).
    $$

    With `sr_x="r2scan"`, choosing `sr_corr="sr_pbe"` still uses scaled $\mathrm{r}^2\mathrm{SCAN}$ correlation and omits only the $\lambda_{\mathrm{bd}}$ beyond-dRPA term. Neither this fitted factor nor adding scaled opposite-spin MP2 yields an exact UEG or molecular complement.

### Tier-2 Target Energy and Post-SCF Correlation Terms

On the converged Tier-1 orbitals $\{\psi_p, \varepsilon_p\}$, TenXC re-evaluates the target base energy and target Fock operator with 100% long-range exact exchange ($l = 1$) and target short-range exact exchange fraction $s = a_{\mathrm{sr}}$ (`a_sr`):

$$
E_{\mathrm{base}} = E_{\mathrm{nuc}} + \mathrm{Tr}(D h) + E_J[D] + E_x^{\mathrm{lr}} + E_x^{\mathrm{sr,HF}} + (1 - a_{\mathrm{sr}})\,E_x^{\mathrm{sr}}(\mu) + c_{\mathrm{sr}}\,E_c^{\mathrm{sr}}(\mu) + E_{\mathrm{nl}}[D],
$$

where $E_x^{\mathrm{sr,HF}} = a_{\mathrm{sr}}(E_x^{\mathrm{full}} - E_x^{\mathrm{lr}})$ (stored as `e_x_sr_hf`), so $E_x^{\mathrm{lr}} + E_x^{\mathrm{sr,HF}} = a_{\mathrm{sr}} E_x^{\mathrm{full}} + (1 - a_{\mathrm{sr}}) E_x^{\mathrm{lr}}$. The closed-shell target Fock matrix is

$$
F^{\mathrm{target}} = h + J[D] + V_{xc}^{\mathrm{sr,target}} - \frac{1}{2}(1 - a_{\mathrm{sr}}) K^{\mathrm{lr}}[D] - \frac{1}{2} a_{\mathrm{sr}} K^{\mathrm{full}}[D] + V_{\mathrm{nl}}[D]
$$

(with $-\frac{1}{2} \to -1$ in the one-electron branch). The total unscreened TenXC energy is the sum

$$
E_{\mathrm{tot}} = E_{\mathrm{base}} + E_c^{\mathrm{rSE}} + E_c^{\mathrm{lr\text{-}dRPA}} + E_c^{\mathrm{xring}} + E_c^{\mathrm{sr\text{-}OS}}.
$$

Each post-SCF term is computed as follows:

#### Semicanonical Renormalized Single Excitations (`e_c_rse`)

Transforming $F^{\mathrm{MO}} = C^\top F^{\mathrm{target}} C$ and diagonalizing the occupied-occupied ($F_{oo}$) and virtual-virtual ($F_{vv}$) blocks separately yields semicanonical eigenvalues $\{\tilde{\varepsilon}_i\}$, $\{\tilde{\varepsilon}_a\}$ and rotated couplings $\tilde{F}_{ia} = (U_o^\top F_{ov} U_v)_{ia}$. Requiring $\tilde{\varepsilon}_a - \tilde{\varepsilon}_i > 10^{-14}$, the second-order semicanonical `rSE` energy (Ren et al., 2011) is

$$
E_c^{\mathrm{rSE}} = \sigma_{\mathrm{spin}} \sum_{i \in \mathrm{occ}} \sum_{a \in \mathrm{virt}} \frac{\lvert \tilde{F}_{ia}\rvert^2}{\tilde{\varepsilon}_i - \tilde{\varepsilon}_a},
$$

where $\sigma_{\mathrm{spin}} = 2$ for closed-shell systems and $1$ for one-electron systems. LoupDFT also reports the all-order resummed diagnostic `e_c_rse_resum` (Ren et al., 2013, Eq. 26),

$$
E_c^{\mathrm{rSE}(\infty)} = \sigma_{\mathrm{spin}}\!\left(\sum_{i=1}^{n_{\mathrm{occ}}} \lambda_i\!\left(F^{\mathrm{MO}}\right) - \sum_{i=1}^{n_{\mathrm{occ}}} \tilde{\varepsilon}_i\right),
$$

while `e_tot` uses `e_c_rse`. By Brillouin's theorem, $E_c^{\mathrm{rSE}} = 0$ whenever the Tier-1 SCF uses the target Fock operator ($a_{\mathrm{lr,scf}} = 1$ and $a_{\mathrm{sr,scf}} = a_{\mathrm{sr}}$). Note that `rSE` is a perturbative single-excitation correction, not orbital optimization of the correlated energy, and `frozen_core=True` does **not** remove core orbitals from SCF, exact exchange, or `rSE`—it slices core occupied columns only from `lr-dRPA`, exchange rings, and `OS-MP2`.

#### Long-Range Direct RPA (`e_c_drpa`) via Sylvester RI Determinant

Given active occupied orbitals $i$, virtual orbitals $a$, bare excitation gaps $\Delta_{ia} = \varepsilon_a - \varepsilon_i > 0$, and the three-center long-range RI tensor $B^{\mathrm{lr}}_{P,ia} = \sum_{\mu\nu} B^{\mathrm{lr}}_{P,\mu\nu} C_{\mu i} C_{\nu a}$, form the scaled transition matrix $W_{P,ia}(i\omega) = B^{\mathrm{lr}}_{P,ia}\sqrt{\sigma_{\mathrm{spin}}\,\frac{2\Delta_{ia}}{\Delta_{ia}^2 + \omega^2}}$ and the symmetric positive-semidefinite auxiliary response matrix $\Pi(i\omega) = W(i\omega) W(i\omega)^\top$:

$$
\Pi_{PQ}(i\omega) = \sigma_{\mathrm{spin}} \sum_{ia} B^{\mathrm{lr}}_{P,ia}\,\frac{2\Delta_{ia}}{\Delta_{ia}^2 + \omega^2}\,B^{\mathrm{lr}}_{Q,ia}.
$$

Using the Sylvester determinant identity (Eshuis, Yarkony & Furche, 2010), the long-range direct RPA correlation energy is integrated over imaginary frequencies via GPU Cholesky factorization $I + \Pi(i\omega_m) = U^\top U$:

$$
E_c^{\mathrm{lr\text{-}dRPA}} = \frac{1}{2\pi}\int_0^\infty \left[\ln\det\!\left(I + \Pi(i\omega)\right) - \mathrm{Tr}\,\Pi(i\omega)\right] d\omega
\approx \frac{1}{2\pi}\sum_{m=1}^{N_\omega} w_m \left[2\sum_{P=1}^{N_{\mathrm{aux}}^{\mathrm{lr}}} \ln U_{PP}(i\omega_m) - \mathrm{Tr}\,\Pi(i\omega_m)\right].
$$

For closed-shell systems without exchange rings (`xring="none"`), the Frobenius norm of the same $\Pi(i\omega_m)$ matrices yields the frequency-domain long-range opposite-spin MP2 energy (`e_c_os_lr`) at essentially zero extra cost:

$$
E_c^{\mathrm{OS,lr}} = -\frac{1}{8\pi}\sum_{m=1}^{N_\omega} w_m\,\mathrm{Tr}\!\left[\Pi(i\omega_m)^2\right]
\approx -\sum_{ijab}\frac{\lvert(ia\vert jb)^{\mathrm{lr}}\rvert^2}{\Delta_{ia} + \Delta_{jb}}.
$$

#### Optional All-Order Exchange Rings (`e_c_xring`: `sosex` or `axk`)

When `xring="sosex"` (AC-SOSEX, Jansen et al., 2010) or `xring="axk"` (AXK, Bates & Furche, 2013), LoupDFT diagonalizes $\Pi(i\omega_m) = U\,\mathrm{diag}(q)\,U^\top$ in FP64 (`syevd_real`), constructs the coupling-constant-integrated screening matrix $M(i\omega_m) = U\,\mathrm{diag}(m(q))\,U^\top$ with

$$
m_{\mathrm{SOSEX}}(q) = \int_0^1 \frac{\lambda}{1 + \lambda q}\,d\lambda = \frac{q - \ln(1+q)}{q^2}, \qquad
m_{\mathrm{AXK}}(q) = \int_0^1 \frac{\lambda}{(1 + \lambda q)^2}\,d\lambda = \frac{\ln(1+q) - \frac{q}{1+q}}{q^2}
$$

(using four-term Taylor expansions for $q < 10^{-4}$), forms $\bar{B} = M^{1/2} B^{\mathrm{lr}}$, and contracts over occupied pairs $(i,j)$:

$$
E_c^{\mathrm{xring}} = \frac{\sigma_{\mathrm{spin}}}{2\pi}\sum_{m=1}^{N_\omega} w_m \sum_{i,j} \sum_{a,b} \frac{2\Delta_{ia}}{\Delta_{ia}^2 + \omega_m^2}\,\frac{2\Delta_{jb}}{\Delta_{jb}^2 + \omega_m^2}\,(ib\vert ja)^{\mathrm{lr}}\!\left[B^{\mathrm{lr}\top} M(i\omega_m) B^{\mathrm{lr}}\right]_{ia,jb}.
$$

For one-electron systems, `lr-dRPA + lr-AC-SOSEX` cancels one-electron long-range self-correlation **to all orders** (verified to $<10^{-11}\ \mathrm{Ha}$ on stretched $\mathrm{H}_2^+$).

#### Scaled Short-Range / Cross Opposite-Spin MP2 (`e_c_sr_os`)

When `c_sr_os != 0` on closed-shell systems ($N_e > 1$; identically zero for one-electron systems), LoupDFT evaluates opposite-spin RI-MP2 via Laplace transform (mode 4, `n_laplace > 0`; Jung et al., 2004):

$$
E_c^{\mathrm{OS}}(\bullet) = -\sum_{m=1}^{N_\tau} w_m\,\left\lVert X^{\bullet}(\tau_m)\right\rVert_F^2, \qquad
X^{\bullet}_{PQ}(\tau) = \sum_{ia} B^{\bullet}_{P,ia}\,e^{-\tau \Delta_{ia}}\,B^{\bullet}_{Q,ia},
$$

or via frequency quadrature when `n_laplace == 0` (mode 3). Two decompositions are selectable via `sr_mp2_mode`:

- **`sr_mp2_mode="sr"`** (constructor default): releases `fit_lr`, builds a separate unpruned $\mathrm{erfc}(\mu r)/r$ density fit (`omega = -self.omega`), and adds $E_c^{\mathrm{sr\text{-}OS}} = c_{\mathrm{sr,os}}\,E_c^{\mathrm{OS}}(\mathrm{erfc})$.
- **`sr_mp2_mode="sr_cross"`** (Phase 2 & `TenXC.screened`): avoids building a third fit by subtracting long-range OS from full-Coulomb OS on `fit_j`:

    $$
    E_c^{\mathrm{sr\text{-}OS}} = c_{\mathrm{sr,os}}\!\left[E_c^{\mathrm{OS}}(\mathrm{full}) - E_c^{\mathrm{OS}}(\mathrm{lr})\right].
    $$

    In the exact common-integral limit, $(ia\vert r^{-1}\vert jb)^2 - (ia\vert \mathrm{erf}/r\vert jb)^2$ includes both the pure short-range $\mathrm{erfc}$ square and the SR/LR cross term. At finite auxiliary fits and quadratures—especially when $\kappa = 0$ and `xring="none"`, where $E_c^{\mathrm{OS}}(\mathrm{lr})$ reuses the frequency nodes while $E_c^{\mathrm{OS}}(\mathrm{full})$ uses Laplace nodes—the two terms need not cancel identically without converged active-gap rules.

- **Optional $\kappa$-regularization (`kappa > 0`):** Following Lee & Head-Gordon (2018), replaces $1/D$ (with $D = \Delta_{ia} + \Delta_{jb} > 0$) by

    $$
    \frac{\left(1 - e^{-\kappa D}\right)^2}{D} = \int_0^\kappa e^{-u D}\,du - \int_\kappa^{2\kappa} e^{-u D}\,du,
    $$

    evaluated on identical two-panel signed-weight Laplace nodes (`kappa_laplace_quadrature`) for both `os_full` and `os_lr`. $\kappa$-regularization applies to OS-MP2 only, not to `lr-dRPA`.

### Screened Energy Preset (`TenXC.screened`, t = 0.75)

`TenXC.screened(mol)` is an opt-in closed-shell post-SCF energy preset built on top of the Phase 2 settings (`sr_x="r2scan"`, `sr_corr="drpa"`, $\mu = 0.42\ \mathrm{bohr}^{-1}$, `a_lr_scf=1.0`, `a_sr_scf=0.0`, `a_sr=0.5`, `c_sr_scale=0.5`, `c_sr_os=0.5`, `sr_mp2_mode="sr_cross"`, `frozen_core=True`, `lr_prune=1e-6`, `nomega=20`, `n_laplace=10`, `grid_level=3`, `def2-universal-jkfit`). With fixed screening strength $t = 0.75$ (`kTenXcScreening`), it modifies the post-SCF correlation energy in three coupled ways without altering the SCF or `rSE` Fock operator:

1. **Screened LR dRPA (`xring_mode=5`):** Scales the response matrix $\Pi \to t\,\Pi$ and divides the energy by $t^2$:

    $$
    E_c^{\mathrm{lr\text{-}dRPA}}(t) = \frac{1}{t^2}\,E_c^{\mathrm{lr\text{-}dRPA}}(t\,\Pi)
    = \frac{1}{2\pi t^2}\sum_{m=1}^{20} w_m\!\left[\ln\det\!\left(I + t\,\Pi(i\omega_m)\right) - \mathrm{Tr}\!\left(t\,\Pi(i\omega_m)\right)\right].
    $$

    Because $\ln\det(I + t\Pi) - \mathrm{Tr}(t\Pi) = -\frac{t^2}{2}\mathrm{Tr}(\Pi^2) + \frac{t^3}{3}\mathrm{Tr}(\Pi^3) - \cdots$, dividing by $t^2$ preserves the leading second-order direct ring term while attenuating higher-order ring terms by powers of $t$. Dividing $\mathrm{Tr}[(t\Pi)^2]$ by $t^2$ recovers the unscaled $E_c^{\mathrm{OS}}(\mathrm{lr})$ inside `e_c_sr_os = 0.5 * [OS(full) - OS(lr)]`.

2. **Pure short-range repricing (`e_c_pure_sr`, `xring_mode=6`):** Releases `fit_lr`, builds an unpruned $\mathrm{erfc}(\mu r)/r$ auxiliary fit, and adds a signed correction to the pure short-range OS term only (without rescaling the cross term):

    $$
    E_c^{\mathrm{pure\text{-}sr}} = \frac{t - 1}{2}\,E_c^{\mathrm{OS}}(\mathrm{erfc}) = -\frac{1}{8}\,E_c^{\mathrm{OS}}(\mathrm{erfc}).
    $$

3. **Fitted LR UEG shift (`e_c_ueg`, `ldft_gto_screened_target`):** Integrates on the molecular Becke grid (for points with $\rho > 10^{-15}$):

    $$
    E_c^{\mathrm{UEG}}(t) = \int \rho(\mathbf{r})\!\left[\varepsilon_c^{\mathrm{lr,UEG}}(r_s,\mu) - \varepsilon_c^{\mathrm{lr,UEG}}\!\left(t r_s, \frac{\mu}{t}\right)\right] d^3r,
    \qquad
    \varepsilon_c^{\mathrm{lr,UEG}}(r_s,\mu) = g_{\mathrm{lr}}(r_s,\mu)\,\varepsilon_c^{\mathrm{dRPA,PW92}}(r_s).
    $$

The resulting total energy is

$$
E_{\mathrm{tot}}^{\mathrm{screened}} = E_{\mathrm{base}} + E_c^{\mathrm{rSE}} + E_c^{\mathrm{lr\text{-}dRPA}}(t) + E_c^{\mathrm{sr\text{-}OS}} + E_c^{\mathrm{UEG}}(t) + E_c^{\mathrm{pure\text{-}sr}}.
$$

These post-SCF shifts do **not** enforce an exact total uniform-gas identity. See [Screened preset selection vs. fresh chemistry gate](#screened-preset-selection-vs-fresh-chemistry-gate) for why screening remains opt-in.

### End-to-End Evaluation Pipeline

```mermaid
flowchart TD
    IN["Input: pyscf.gto.Mole, mu > 0, TenXC options"] --> FIT["Auxiliary Setup: Full 1/r fit_j + LR erf(mu r)/r fit_lr (optional lr_prune or lr_compress)"]
    FIT --> SCF["Tier-1 Reference SCF on GPU 0 (GtoDf + GtoGrid: coarse->fine grid, optional FP32/incremental K_lr & V_xc, optional neural_xc_hook)"]
    SCF --> TGT["Tier-2 Target Re-evaluation (l=1, s=a_sr): e_base, F_target (+ e_c_ueg if TenXC.screened)"]
    TGT --> RSE["Semicanonical rSE: diagonalize F_oo, F_vv -> e_c_rse & e_c_rse_resum"]
    TGT --> FC["Frozen-Core Slicing (optional) + Active-Gap Bounds [d_min, d_max]"]
    FC --> QUAD["Active-Gap Quadratures: Elliptic Frequency (N_omega) + Spectral Laplace / kappa-Laplace (N_laplace)"]
    QUAD --> BOV["Root GPU forms B_{P,ia} once per leg (FP32 strided SGEMM or FP64)"]
    BOV --> DIST{"response_gpus set?"}
    DIST -->|"No (default)"| SINGLE["Single-GPU Response (in-core or automatic occupied-chunked FP64 stream; optional AC-SOSEX / AXK)"]
    DIST -->|"Yes (explicit ranks)"| MGPU["RankThreads Node Split: share on root or peer-copy B_{P,ia}, independent disjoint node ranges (no NCCL)"]
    SINGLE --> LEGS["Correlation Legs: lr-dRPA (+ free OS_lr) + OS_full / unpruned erfc OS_sr"]
    MGPU --> LEGS
    LEGS --> SUM["Host Scalar Energy Reduction + Screened Normalization (if enabled) -> e_tot"]
    RSE --> SUM
```

---

## Algorithmic and Numerical Machinery on GPU

### Range-Separated Rys Integrals, Host Rys Reuse, and Shell-Pair Grouping

Three-center and two-center Coulomb integrals (`src/numerics/gto_coulomb.cu`) implement the exact Gill–Adamson (1996) / Ahlrichs (2006) range-separated Rys quadrature modification across both the small-$L$ and warp kernels:

- For $\mathrm{erf}(\mu r)/r$ ($\omega > 0$), define $\theta = \mu^2 / (\rho + \mu^2)$ for primitive composite exponent $\rho = pq/(p+q)$, evaluate the Rys roots and weights at scaled argument $\theta T$, rescale roots $u_r \to \theta u_r$, and multiply the integral prefactor by $\sqrt{\theta}$.
- For $\mathrm{erfc}(\lvert\mu\rvert r)/r$ ($\omega < 0$), evaluate $1/r - \mathrm{erf}(\lvert\mu\rvert r)/r$ in a two-pass kernel. Both $\omega = \pm 0.42$ match PySCF's `with_range_coulomb` to $<10^{-11}$ relative across `cc-pVDZ` and `cc-pVTZ`.

Two host/launch optimizations cut three-center build overhead without changing a single bit of the energy (`4226dbf` vs `5b3c193`):

1. **Shared immutable host Rys table (`rys_table()` in `src/numerics/gto_rys.cpp`):** The Chebyshev/Laguerre Rys coefficient table is computed once per process (thread-safe on first use; verified under 12-thread concurrent initialization) and shared across fits and ranks, retaining zero GPU pointers on the host.
2. **Dense shell-pair grouping (`src/operators/gto_df.cu`):** Surviving orbital shell pairs are stably sorted by $(l_a + l_b,\, l_a,\, n_{\mathrm{prim},a},\, n_{\mathrm{prim},b})$, preserving the small-$L$ prefix for every auxiliary shell while grouping triples with identical primitive loop counts so adjacent GPU lanes avoid divergence.

### Native GPU `sr-r2SCAN`, Incremental SCF, and Deterministic Signed τ Projection

During Tier-1 SCF, TenXC optionally combines coarse-grid early cycles (`coarse_grid_level=0` until $\lVert[F, D]\rVert_\infty < \text{coarse\_switch}$), early FP32 $K$/$V_{xc}$ (`single_switch`), and polar-aligned incremental updates once on the fine grid:

- **Polar-aligned incremental $K^{\mathrm{lr}}$ and $V_{xc}$:** After evaluating an FP64 reference at the precision switch ($C_r$, $K_{\mathrm{ref}}$, $V_{\mathrm{ref}}$), each subsequent SCF cycle aligns the occupied factor $C_o$ to $C_r$ via the SVD polar factor of $C_o^\top S C_r$, forms $C_a = C_o(W V^\top)$, evaluates $V_{xc}$ in mode 3 using FP32 density differences from factors $(C_a - C_r,\, C_a + C_r)$ (including the $\tau$ kinetic-energy term for meta-GGAs), and updates $K^{\mathrm{lr}}$ via cached $B_P C_r$ as $K_{\mathrm{ref}} + M + M^\top + K[C_a - C_r]$ in FP32. After SCF convergence is declared, TenXC always performs a **fresh full FP64 evaluation** on the fine grid for the final energy and target Fock matrix.
- **Deterministic signed $\tau$ projection (`tau_product` in `src/operators/gto_grid.cu`):** In full mode-0 FP64 meta-GGA potential evaluation, when the GPU's FP64 throughput ratio is $\ge 16$ and neither Ozaki nor `LOUPDFT_GTO_GEMM_EMU` is active, chunks with $\ge 96$ active AOs (`na`) and $\ge 4$ points per active AO (`n / na >= 4`) fuse the three Cartesian kinetic-energy products $\sum_{\alpha \in \{x,y,z\}} (\partial_\alpha \Phi)^\top \mathrm{diag}(w_\tau) (\partial_\alpha \Phi)$ (with signed quadrature/potential weights $w_\tau$) into one symmetric lower-triangle FP64 tiled kernel split across up to $\min(\lfloor n/n_a\rfloor, 16)$ blocks along the $3n$-point dimension. The partials reuse the already-dead $n \times n_a$ `W` buffer (zero peak VRAM increase) and reduce in fixed split order, guaranteeing exact symmetry and bitwise determinism. Incremental and reference calls preserve their original reduction order.

### Long-Range Auxiliary Reduction: `lr_prune` vs. `lr_compress`

Because $\mathrm{erf}(\mu r)/r$ is $C^\infty$-smooth at $r = 0$, high-angular-momentum and tight auxiliary functions become strongly redundant in the long-range metric $M^{\mathrm{lr}}_{PQ}$. TenXC exposes two **distinct** opt-in approximations (not equivalent to each other):

| Mechanism | Parameter | Algorithm | Pros & Caveats |
| :--- | :--- | :--- | :--- |
| **Whole-shell pivoted Cholesky pruning** | `lr_prune` (e.g. `1e-6`) | Runs pivoted Cholesky on host $M^{\mathrm{lr}}$ (`prune_auxmol_lr`) until $\max_i \text{diag}_i < \text{thr}$; retains only auxiliary shells containing at least one pivot. | Shrinks `auxmol_lr` *before* GPU 3c integral evaluation (e.g. alanine $582 \to 429$ aux), accelerating both DF build and RPA. **Discontinuous in geometry** when pivot shells enter/leave; not used for the separate $\mathrm{erfc}$ fit or nuclear gradients. |
| **Spectral auxiliary compression** | `lr_compress` (e.g. `1e-6`) | Keeps eigenmodes of $M^{\mathrm{lr}}$ with eigenvalue $> \max(\text{compress}, \text{lindep})$ to build rectangular $W_r \in \mathbb{R}^{r \times N_{\mathrm{aux}}}$; `ldft_gto_build_df_compressed` accumulates $B = B_{\mathrm{raw}} W_r^\top$ directly into $N_{\mathrm{pair}} \times r$. | Smooth in geometry for fixed cutoff; reduces $N_{\mathrm{aux}}^{\mathrm{lr}}$ by 40–42% (caffeine $1242 \to 722$, `ala4` $1989 \to 1193$) with $<5\times 10^{-6}\ \mathrm{Eh}$ `lr-dRPA` error without allocating the uncompressed tensor. Still evaluates raw 3c integrals; requires stored $B$ (no `direct` or GIAO). |

### Active-Gap Spectral Laplace and Elliptic Frequency Quadratures

Replacing earlier fixed-map rules with gap clamping, TenXC constructs both post-SCF quadratures directly from the actual active occupied-to-virtual gap bounds $[a, b] = [\varepsilon_{\mathrm{LUMO}} - \varepsilon_{\mathrm{HOMO,active}},\; \varepsilon_{\mathrm{max}} - \varepsilon_{\mathrm{min,active}}]$ (after frozen-core removal, with **no artificial gap floor**):

- **Spectral Laplace OS quadrature (`laplace_quadrature`, default $N = 10$):** Approximates $1/D$ on $D \in [2a, 2b]$ as a strictly positive exponential sum $\sum_{i=1}^N w_i e^{-u_i D}$ via the Golub–Welsch spectral quadrature idea in an orthonormal basis of decaying exponentials. On an equally spaced Jacobi grid from $0$ to $K(1 - k'^2)$ with complementary modulus $k' = a/b$ (reflected about $K/2$ per DLMF §22.4 for precision near $K$), let rates $r_i = 1/\mathrm{dn}(u_i)$ (with $r_0$ capped at $\min(1,\, 16/\sum_j r_j^{-1})$ at high order to prevent $e^{r_0 t}$ roundoff amplification) and form lower-triangular $A$ with $A_{ii} = r_i/2$ and $A_{ij} = \sqrt{r_i r_j}$ ($i > j$). Solving the continuous Lyapunov equation $A M + M A^\top = I$ (avoiding an ill-conditioned Cauchy Gramian) and diagonalizing $M = V\,\mathrm{diag}(s)\,V^\top$ gives

    $$
    u_i = \frac{s_i}{2a}, \qquad w_i = \frac{v_{0i}^2\,e^{r_0 s_i}}{2a r_0} \qquad (u_i > 0,\; w_i > 0).
    $$

- **Elliptic imaginary-frequency quadrature (`imaginary_freq_quadrature`, default $N_\omega = 24$, Phase 2 / screened $N_\omega = 20$):** Uses a positive Jacobi midpoint rule on $[0, K]$ with complementary modulus $k' = a/(2b)$ (the factor of $2$ allows for collective modes above the bare gap, though it is not a spectral bound):

    $$
    \omega_m = a\,\frac{\mathrm{sn}(u_m)}{\mathrm{cn}(u_m)}, \qquad
    w_m = \frac{K}{N_\omega}\,a\,\frac{\mathrm{dn}(u_m)}{\mathrm{cn}^2(u_m)}
    $$

    (reflected as $\omega_m = 2b\,\mathrm{cn}/\mathrm{sn}$ on the upper half of $[0, K]$).

Against independent canonical RI sums in FP64, moving to active-gap quadratures reduced absolute OS errors ($\mu\mathrm{Eh}$) on stretched $\mathrm{H}_2$ at $10\ \text{\AA}$ from $28.682 \to 0.000327$, at $11\ \text{\AA}$ from $12.703 \to 0.000002$, and on frozen-core $\mathrm{H}_2\mathrm{O}$/def2-TZVP from $0.470 \to 0.01175$ (warm mirrored FP64 water setup + correlation $7.483 \to 7.257\ \mathrm{ms}$). Note that for very broad spectra (gap ratio $b/a = 10^4$), worst sampled relative denominator error is $2.57\times 10^{-3}$ at 10 nodes versus $8.82\times 10^{-9}$ at 24 nodes, so near-degenerate or wide-spectrum systems require quadrature convergence checks (`TenXC.screened` fixes node counts at 20/10).

### Mixed-Precision FP32/FP64 RPA Response, Ozaki Policy, and Streaming

Inside `src/operators/gto_rpa.cu`, `ri_drpa` selects between three precision/memory paths:

1. **Opt-in FP32 response products (`rpa_f32=True`, non-ring modes):** When the full FP32 transition tensor $B_{P,ia}$, scaled $W$, FP32 product buffer, FP64 $\Pi$, and $128\ \mathrm{MiB}$ headroom fit in the arena, `GtoDf::mo_ov_tensor_f32` casts $C_o, C_v$ to FP32 and executes strided batched `SGEMM` writing $(B_P C_o)_i^\top C_v$ directly into its final auxiliary stride `bia + p0 + stride * i0`, eliminating both an intermediate buffer and a scattered transpose (microbenchmark median $B_{ov}$ time on alanine fell from $0.681\text{–}0.686$ to $0.565\text{–}0.568\ \mathrm{ms}$ with identical response energy). Gap/frequency scale factors are evaluated in FP64 before casting to FP32, $\Pi = W W^\top$ runs in FP32 `SGEMM`, and then $\Pi$ is promoted to FP64 so Cholesky factorization (`potrf_real`), $\ln\det(I+\Pi)$, $\mathrm{Tr}\,\Pi$, $\lVert\Pi\rVert_F^2$, and scalar energy accumulations remain **FP64**.
2. **FP64 response with automatic Ozaki INT8→FP64 emulation (`rpa_f32=False` or exchange rings):** Calls `gemm_f64` (`src/numerics/ozaki.cu`), which automatically engages Ozaki fixed-point INT8 tensor-core emulation on weak-FP64 CUDA GPUs (`fp64_ratio >= 16`) when $m,n,k \ge 16$ and $mnk \ge 2^{24}$ (default 8 slices via `LOUPDFT_OZAKI_SLICES`; toggle via `LOUPDFT_OZAKI=1/0`; disabled on ROCm/HIP). For custom accuracy/speed tradeoffs on single-GPU FP64 runs, `rpa_ozaki_slices` accepts `2..9` (e.g., 5 slices provides ~35-bit accuracy at ~2.4× fewer INT8 GEMMs).
3. **Automatic occupied-chunked streaming fallback (single-GPU default only):** When `response_gpus=None` and the full $B_{P,ia}$ tensor exceeds the device arena (as on 83-atom `ala8` on a 20 GB RTX 4000 Ada), `ri_drpa` automatically chunks over occupied orbitals and frequency batches in FP64 while `DensityFit` can split $B$ across device and pinned host memory.

---

## Multi-GPU Response Partitioning and Placement

`TenXC`, `TenXC.screened`, and `DensityFit.ri_drpa` accept an optional keyword-only `response_gpus` argument (an integer count such as `2`, a comma-separated string `"0,1"`, or an explicit ordinal list `[0, 1]`, parsed by `loupdft.gto_mgpu.parse_gpus`). See also [Multi-GPU & ROCm/HIP](guide/multi-gpu-and-rocm.md) and [Environment Variables](reference/environment.md).

### Execution and Ownership Contract

- **Omit `response_gpus` (`None`):** Keeps current-device TenXC (ignoring `LOUPDFT_GTO_GPUS` for TenXC's internal fits) and preserves automatic occupied-chunked streaming fallback.
- **Explicit `response_gpus`:** Splits **only the post-SCF correlation quadrature nodes** across the requested ranks.
  - **SCF and all stored dense fits (`fit_j`, `fit_lr`, and `fit_sr` when built) remain on the first ordinal** (`response_gpus[0]`), which must own the density fit.
  - Per correlation leg (`rpa`, `os_full`, `os_lr`, `os_sr`), the root GPU builds $B_{P,ia}$ **once**. Colocated ranks on the root card share `bia` directly without copying; ranks on distinct cards copy `bia` via `gpuMemcpyPeerAsync` (which may be driver-staged when direct P2P is unavailable) and upload $\varepsilon_o, \varepsilon_v$.
  - Rank $r \in \{0,\dots,G-1\}$ integrates the disjoint contiguous interval of nodes $[\lfloor N r / G \rfloor,\, \lfloor N(r+1) / G \rfloor)$ independently on its own host thread (`RankThreads`). The host then sums partial scalar energies before applying screened normalization. **No NCCL/RCCL collective is required.**
  - **Device-local Ozaki policy:** Automatic Ozaki selection evaluates each worker device's own `fp64_ratio >= 16` independently; explicit `LOUPDFT_OZAKI` on/off overrides and the ROCm policy are unchanged.

### Placement Limits and Preflight Memory Checks

Explicit placement enforces strict fail-fast rules (no silent downgrade to streaming or lower precision):

- **In-core requirement:** Even a single explicit rank (`response_gpus=[0]`) requires the full transition tensor $B_{P,ia}$, response matrices, and scratch to fit in device memory at the requested precision.
- **Conservative preflight:** Counts colocated workers on the same card together, excludes cached arenas held in the device pool from free space, and reserves $\max(1\ \mathrm{GiB},\, 10\%\ \text{total VRAM})$ per card.
- **Rank bounds:** $1 \le G \le 1024$ ranks, with **at least one quadrature node per rank in every active leg**. For `TenXC.screened` (20 frequency nodes, 10 Laplace nodes per OS leg), this caps $G \le 10$.
- **Excluded features:** Exchange rings (`xring="sosex"` or `"axk"`) are unsupported with `response_gpus`. Multi-rank runs ($G > 1$) also reject custom `rpa_ozaki_slices` and `LOUPDFT_GTO_GEMM_EMU`.
- **Diagnostics (`tx.response_layout`):** Maps each executed leg (`"rpa"`, `"os_full"`, `"os_lr"`, `"os_sr"`) to a dictionary reporting `backend` (`"single"`, `"shared"` for colocated ranks on one GPU, or `"peer"` for distinct GPUs), `devices` (unique GPU count), `mode`, `precision` (`"fp32"` or `"fp64"`), `wall_s`, `max_compute_s`, `root_s` (root-only phase times `bia`, `scale`, `gemm`, `chol`, **not** summed across workers), and per-rank `ranks` (`gpu`, `first`, `count`, `compute_s`).

### Decomposition Choice and Single-Card Partitioning Evidence

Why partition over quadrature nodes rather than occupied-virtual transitions? An isolated comparison in `tools/mgpu_rpa_trial.{cu,py}` (RHF $\mathrm{H}_2\mathrm{O}$/6-31G, 71 auxiliaries, 40 transitions, 50 frequencies, FP64; `PLAN.md` §15.2) contrasted:

- **Frequency-node partitioning (Strategy A, adopted in TenXC):** Replicates $B_{P,ia}$ ($22.7\ \mathrm{KB}$ per rank on water) but communicates only one 8-byte scalar energy per rank, avoids per-frequency synchronization, and parallelizes Cholesky/log-determinant across cards.
- **Transition-space partitioning (Strategy B, not adopted):** Cuts $B_{P,ia}$ storage by $1/G$, but replicates $\Pi$, submits $O(N_\omega N_{\mathrm{aux}}^2)$ device all-reduces ($2.02\ \mathrm{MB}$ per rank over 50 all-reduces on water alone), and serializes Cholesky factorization on rank 0.

!!! info "Current placement verification scope"
    On one RTX A4000 (`38a13c0`), screened $\mathrm{OH}^-$/def2-SVP across 3 colocated ranks split the 20 frequencies 6/7/7 and each 10-node OS leg 3/3/4, matching 1-rank component energies within $1.39\times 10^{-17}\ \mathrm{Ha}$ (FP32 products) and $3.47\times 10^{-18}\ \mathrm{Ha}$ (FP64). That check verifies **partitioning and host reduction only**—not physical multi-card peer transport, multi-card speedup, or AMD ROCm execution. No distinct-card TenXC scaling numbers are recorded on `main` yet; see [Benchmarking with `tools/mgpu_bench.py`](#benchmarking-with-toolsmgpu_benchpy).

---

## Measured Accuracy, Controlled Ablations, and Benchmarks

All numbers in this section are measured records from `plans/tenxc-v3.md` and `PLAN.md`, with exact basis sets, grids, hardware, and caveats preserved. See [Oracle Verification](verification.md) and [Performance Benchmarks](benchmarks.md) for the broader LoupDFT test and benchmark tables.

### Phase 2 Direct Validation on GMTKN55 Closed-Shell Panels

Fixed before scoring (`3a5ee23`-era mapped quadratures, `def2-TZVP`, `def2-universal-jkfit`, `grid_level=3`, `coarse_grid_level=0`, `single_switch=0.01`, $\mu = 0.42\ \mathrm{bohr}^{-1}$, `a_lr_scf=1.0`, `a_sr_scf=0.0`, `a_sr=0.5`, `sr_x="r2scan"`, `sr_corr="drpa"`, `c_sr_scale=0.5`, `c_sr_os=0.5`, `sr_mp2_mode="sr_cross"`, `kappa=0.0`, `frozen_core=True`, `lr_prune=1e-6`, `rpa_f32=True`, `nomega=20`, `n_laplace=10`, `xring="none"`, `LOUPDFT_OZAKI=1`, 80-cycle budget, $E_{\mathrm{tol}} = 10^{-9}\ \mathrm{Eh}$). Every system converged with finite correlated energy on native CUDA (`murphy` RTX 4000 Ada `sm_89` for G2RC/DARC/Be$_2$/odd S66; `coraline` RTX A4000 `sm_86` for ISO34/even S66). Error = $627.5094740631 \times \sum \nu E - E_{\mathrm{ref}}$ in kcal/mol:

| GMTKN55 Family | Systems | Reactions | SCF Cycles | Sum Wall (s) | MAE | Signed Mean | RMS | Largest Signed Error (index) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **G2RC** *(previously seen)* | 47 | 25 | 5–18 | 23.95 | 3.5512 | +1.9387 | 4.3613 | +9.5948 (#15) |
| **DARC** *(previously seen)* | 22 | 14 | 9–18 | 65.14 | 1.3640 | +1.3640 | 1.4239 | +1.8677 (#6) |
| **ISO34** | 63 | 34 | 9–16 | 120.19 | 0.8525 | −0.5225 | 1.2159 | −3.5889 (#27) |
| **S66** | 198 | 66 | 8–25 | 477.30 | 1.0355 | −1.0239 | 1.1874 | −2.2428 (#34) |

*Caveats:* Sum wall times are sums of per-system times across two GPUs, not parallel elapsed time or a hardware comparison. ISO34 and S66 extend earlier frozen-orbital screens and are not blind test sets; the closed-shell filter left only Be$_2$ in W4-11 (−3.7698 kcal/mol error, no W4-11 coverage claim). These panels are **not** a full GMTKN55 evaluation or WTMAD-2 score.

#### S66 Signed Energy-Component Decomposition

Using the positive binding convention `(+1 A, +1 B, −1 AB)` of Řezáč, Riley & Hobza (2011), Table 2 (negative residual = underbinding; means in kcal/mol; `Base` = total less `rSE`, `dRPA`, and `OS`; `OS` already includes its 0.5 weight; `r` = Pearson correlation of signed error with reference binding):

| S66 Group (IDs) | Ref | Base | rSE | dRPA | OS | Total | Signed Mean ± SD | MAE | $r$ | Underbound |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1–23** (H-bonds) | 8.907 | 6.485 | +0.013 | +1.391 | +0.230 | 8.120 | −0.787 ± 0.692 | 0.809 | −0.903 | 20 / 23 |
| **24–46** (dispersion) | 3.640 | −1.976 | +0.004 | +3.282 | +0.867 | 2.177 | −1.463 ± 0.356 | 1.463 | −0.609 | 23 / 23 |
| **47–66** (mixed / others) | 3.613 | 0.430 | +0.003 | +1.945 | +0.443 | 2.822 | −0.791 ± 0.396 | 0.804 | −0.273 | 18 / 20 |
| **All 66** | 5.467 | 1.702 | +0.006 | +2.218 | +0.517 | 4.443 | −1.024 ± 0.601 | 1.035 | −0.344 | 61 / 66 |

Non-covalent interactions are underbound in 61 of 66 dimers (and all 23 dispersion complexes, ranging from −2.243 to −0.952 kcal/mol); H-bond residuals span −2.211 to +0.128 kcal/mol and grow more negative with binding strength.

#### S66 Counterpoise Spot Checks and Basis-Set Effects

Boys–Bernardi (1970) counterpoise spot checks added $\sum (E_{\mathrm{frag}}^{\mathrm{dimer\ basis}} - E_{\mathrm{frag}}^{\mathrm{isolated}})$ at the AB geometry (retaining monomer deformation, fixed dimer grids):

| S66 Dimer | Basis | Raw Signed Error (kcal/mol) | Counterpoise-Corrected Error (kcal/mol) |
| :--- | :--- | ---: | ---: |
| **01** Water dimer | `def2-TZVP` | +0.1283 | −0.5771 |
| **01** Water dimer | `def2-SVP` | +1.9824 | −0.7979 |
| **30** Benzene–ethene | `def2-TZVP` | −0.9519 | −1.4407 *(binding −0.0107)* |
| **51** Ethyne dimer | `def2-TZVP` | −0.3832 | −0.5626 |

For the water dimer, counterpoise reduced the SVP-to-TZVP basis separation from $1.854$ to $0.221\ \mathrm{kcal/mol}$. These checks include auxiliary-basis superposition effects and are neither a CBS extrapolation nor a default correction.

### Screened Preset Selection vs. Fresh Chemistry Gate

- **Initial selection check (old quadrature, `plans/tenxc-v3.md` §1.1):** After 10 exploratory reactions locked $t = 0.75$, a 7-reaction reserved set (HAL59 19/21, AL2X6 1/2, BHROT27 1/5, BHDIV10 10) improved on 5/7 reactions: parent $\to$ screened MAE fell $1.5575 \to 1.4354\ \mathrm{kcal/mol}$ ($1.5108 \to 1.3475$ equal family weights; worst $\lvert\text{error}\rvert$ $4.3754 \to 3.8366$, mostly from AL2X6 #2 and BHDIV10 #10), while HAL59 worsened $0.8258 \to 0.8978$. Three separate S66 checks (33/45/59) shifted MAE $0.6773 \to 0.6438$. Warmed mirrored ABBA/BAAB on `murphy` (Ozaki on) increased alanine wall time from $1.8090 \to 2.0906\ \mathrm{s}$ ($+15.6\%$, sampled memory $5201 \to 5459\ \mathrm{MiB}$) due to the extra unpruned $\mathrm{erfc}$ fit.
- **Preregistered fresh chemistry check — gate failed (`5b3c193`):** Evaluated with identical active-gap rules, `def2-TZVP`, and Ozaki on across 27 systems and 11 reactions from six GMTKN55 families (FH51 30/33/49, TAUT15 12/14, INV24 2/7, ADIM6 1, RG18 2, PNICO23 2/4):
  - Seven individual errors decreased and overall MAE changed modestly from **$1.6720 \to 1.6448\ \mathrm{kcal/mol}$**,
  - **Worst absolute error rose from $3.6906 \to 4.0156\ \mathrm{kcal/mol}$**, and **inversion-barrier MAE (`INV24`) rose from $2.8757 \to 3.2250\ \mathrm{kcal/mol}$**,
  - Both parent and screened models underbound all four non-covalent interactions.

Because the mean improvement failed to generalize to worst-case errors and inversion barriers, `TenXC.screened` remains strictly **opt-in**.

### Controlled Numerical Ablations and Wall-Time Breakdown

#### Numerical Control Bundle on Alanine (`plans/tenxc-v3.md` §3)

Alanine (`alanine_mmff.xyz`, 228 AOs, `def2-TZVP` / `def2-universal-jkfit`), `murphy` RTX 4000 Ada, 4 CPU threads, `LOUPDFT_OZAKI=0`, identical physical settings to Phase 2. Wall time spans constructor through `kernel()` (DF builds + SCF + post-SCF); A and B are warmed ABBA/BAAB means of 4 runs each, C and D single diagnostics; VRAM is NVML sampled every 25 ms:

| Control | Settings Added | LR Aux | SCF Cycles | SCF (s) | dRPA+OS (s) | $B_{ov}$ (s) | Wall (s) | Peak (MiB) | $\Delta E$ vs A ($\mu\mathrm{Eh}$) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A** | Reference (`lr_prune=0`, `rpa_f32=False`, fine FP64 SCF) | 582 | 11 | 3.667 | 0.297 | 0.0193 | 4.626 | 5341 | 0 |
| **C** | A + `lr_prune=1e-6` | 429 | 11 | 3.581 | 0.201 | 0.0168 | 4.431 | 5113 | +0.646 |
| **D** | C + `rpa_f32=True` | 429 | 11 | 3.583 | 0.034 | 0.0027 | 4.268 | 5199 | +0.658 |
| **B** | D + `coarse_grid_level=0`, `single_switch=0.01` | 429 | 17 | 1.439 | 0.034 | 0.0020 | 2.125 | 5199 | +0.740 |

Reference energy A = $-323.396406020742\ \mathrm{Eh}$; B = $-323.396405280710\ \mathrm{Eh}$ (sub-$\mu\mathrm{Eh}$ total energy shift at 2.18× lower wall time on this molecule; not a general speedup or reaction-error bound).

#### Signed τ Projection & Host Rys / Shell-Pair Grouping

- **Signed $\tau$ projection (`plans/tenxc-v3.md` §1.3, `murphy`, 4 CPU threads, Ozaki off, warmed ABBA/BAAB):**
  - Alanine (228 AOs): wall $2.12510 \to 1.89949\ \mathrm{s}$ (**$-10.62\%$**), SCF $1.44065 \to 1.29003\ \mathrm{s}$, 17 cycles both, $\lvert\Delta E\rvert = 5.70\times 10^{-11}\ \mathrm{Eh}$ (gap shift $2.11\times 10^{-15}\ \mathrm{Eh}$).
  - Ethanol (129 AOs): wall $0.59929 \to 0.58102\ \mathrm{s}$, SCF $0.34250 \to 0.33023\ \mathrm{s}$, 11 cycles both, $\lvert\Delta E\rvert = 3.13\times 10^{-13}\ \mathrm{Eh}$.
  - Small systems (methanol, water, $\mathrm{F}_2$, $\mathrm{Li}_2$, $\mathrm{H}_2$) were unchanged; no speedup is inferred when Ozaki is on.
- **Host Rys sharing + dense shell-pair grouping (`4226dbf` vs `5b3c193`, `plans/tenxc-v3.md` §1.4, `TenXC.screened` on `murphy` RTX 4000 Ada, `sm_86` binary, warmed ABBA/BAAB):**
  - Alanine, Ozaki on: $2.08846 \to 1.94912\ \mathrm{s}$ (15 cycles, 5577 MiB both, bitwise-identical energy).
  - Alanine, Ozaki off: $2.20758 \to 2.06301\ \mathrm{s}$ (17 cycles, bitwise-identical energy).
  - Cold process (Ozaki on): alanine $2.41950 \to 2.27415\ \mathrm{s}$; warmed ethanol $0.86559 \to 0.78225\ \mathrm{s}$.

#### Paired Orbital, Basis, and κ Trials (`plans/tenxc-v3.md` §4–§5)

Exploratory paired signed errors (kcal/mol) comparing cheap SCF (`a_sr_scf=0`, `def2-SVP`), one target Fock diagonalization (`Update`), direct target SCF (`a_sr_scf=0.5`), `def2-TZVP` (`TZ`), $\kappa = 1.45$ (`κ`), and $\kappa = 1.45$ plus an experimental matched UEG correction (`Matched`, not retained):

| Reaction | Ref | Cheap (SVP) | Update (SVP) | Target (SVP) | TZ (TZVP) | $\kappa=1.45$ (SVP) | Matched (SVP) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **G2RC #2** (`104 − 40 − 1`) | −2.26 | +3.201 | +2.096 | +2.206 | +4.441 | +1.580 | +1.925 |
| **ISO34 #1** (`P1 − E1`) | 1.49 | +0.839 | +0.735 | +0.788 | +0.646 | +0.640 | +0.611 |
| **BHPERI #1** (`TS1 − Cyclobutene`) | 35.30 | +5.710 | +6.022 | +6.086 | +3.417 | +7.790 | +7.261 |
| **S66 #1** (`01A + 01B − 01`) | 4.92 | +1.982 | +1.920 | +1.894 | +0.128 | +1.945 | +2.030 |

Across 13 test systems, one target Fock update lowered mean absolute *molecular* deviation from target SCF from $5.612 \to 0.183\ \mathrm{kcal/mol}$, but as BHPERI #1 shows, closer molecular agreement with target SCF does not guarantee lower reaction errors. The isolated matched UEG trial (§5) improved two reactions and worsened two and was not retained.

### Historical Reference Screens and System-Size Scaling (`plans/tenxc-v3.md` §7)

!!! note "Historical data, not Phase 2 controls"
    The three tables below preserve earlier measurements from `plans/tenxc-v3.md` §7 (`cb627cf`-era models and quadratures). They do **not** represent the converged Phase 2 direct variant or `TenXC.screened`, and no extrapolations to H100, B200, or AMD HIP follow from them.

#### Historical 1-Electron Self-Interaction Check: Stretched H₂⁺ (`cc-pVTZ`, Table 7.2c)

Binding energy $E(R) - E(\mathrm{H})$ in kcal/mol and long-range correlation energy $E_c$ in mHa ($\mu = 0.42\ \mathrm{bohr}^{-1}$):

| $R$ ($\text{\AA}$) | Exact (UHF) | PBE | PBE0 | $\mathrm{r}^2\mathrm{SCAN}$ | TenXC (`lr-dRPA`) | TenXC (`+AC-SOSEX`) | TenXC (`+AXK`) | $E_c^{\mathrm{lr\text{-}dRPA}}$ (mHa) | $E_c^{\mathrm{dRPA+SOSEX}}$ (mHa) | $E_c^{\mathrm{dRPA+AXK}}$ (mHa) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 | **−63.86** | −67.36 | −66.61 | −66.78 | −64.56 | −64.52 | −64.52 | −0.4066 | $+4.34\times 10^{-16}$ | −0.0115 |
| 2.0 | **−31.95** | −51.95 | −46.36 | −47.10 | −42.97 | −41.52 | −41.74 | −2.6566 | $+4.34\times 10^{-16}$ | −0.3559 |
| 3.0 | **−8.41** | −44.61 | −34.63 | −37.52 | −26.98 | −21.83 | −23.35 | −8.5512 | $-6.94\times 10^{-15}$ | −2.4264 |
| 5.0 | **−0.37** | −50.43 | −37.08 | −43.10 | −27.71 | −14.95 | −20.93 | −20.6762 | $+3.47\times 10^{-15}$ | −9.5441 |

`lr-dRPA + AC-SOSEX` cancels one-electron long-range correlation to machine precision ($\sim 10^{-15}\ \mathrm{mHa}$), while residual error at $R = 5.0\ \text{\AA}$ stems from the remaining semilocal short-range one-electron self-interaction.

#### Historical 6-Subset (114-Reaction) Frozen-Orbital Screen (`def2-TZVP`, MAE in kcal/mol, Table 7.5b)

The `DH-Lin` and `Fast-*` columns below were **frozen-orbital reweightings** (not independently converged SCF runs at each weight; `Fast-*` used HJS, `a_sr_scf=0`, unit SR correlation in the parent SCF, and reweighted energy without updating singles). The bottom row is an unweighted mean of the 6 subset MAEs:

| GMTKN55 Subset | $N_{\mathrm{rxn}}$ | PBE | PBE0 | $\mathrm{r}^2\mathrm{SCAN}$ | `TenXC-CHG(0)` | `L1-HJS(0)` | `DH-Lin(0.50)` | `Fast-srCross(0.50,0.50)` | `Fast-srCross(0.50,0.60)` | `Fast-srPBE-Cross(0.50,0.50)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **G2RC** | 25 | 7.51 | 6.86 | 6.48 | 6.17 | 5.06 | 2.96 | 3.95 | 4.59 | 4.13 |
| **DARC** | 14 | 6.39 | 3.01 | 3.49 | 8.21 | 5.95 | 2.94 | 1.35 | 1.75 | 1.19 |
| **BHPERI** | 26 | 4.19 | 1.40 | 4.01 | 1.71 | 1.58 | 5.16 | 2.56 | 1.58 | 2.41 |
| **CARBHB12** | 12 | 1.45 | 0.93 | 1.07 | 0.82 | 0.32 | 0.47 | 0.32 | 0.23 | 0.29 |
| **ACONF** *(no D3/D4)* | 15 | 0.59 | 0.61 | 0.35 | 0.12 | 0.30 | 0.41 | 0.27 | 0.21 | 0.25 |
| **S22** *(no D3/D4)* | 22 | 2.32 | 2.19 | 1.08 | 0.57 | 1.01 | 1.14 | 0.98 | 0.87 | 0.88 |
| **6-Subset Mean MAE** | **114** | **3.74** | **2.50** | **2.75** | **2.93** | **2.37** | **2.18** | **1.57** | **1.54** | **1.53** |

#### Historical Single-GPU Timing Breakdown on RTX 4000 Ada (`leto`, 20 GB, `sm_89`, Table 7.3)

Measured on the earlier `cb627cf` physical baseline (`def2-universal-jkfit`, grid level 3 with coarse level 0 + FP32 incremental SCF, $N_\omega = 20$ Gauss–Legendre nodes; another lightweight process held 1.37 GiB VRAM throughout):

| Molecule (Basis) | Atoms | $N_{\mathrm{AO}}$ | $N_{\mathrm{aux}}$ | Mode | DF $J$ (s) | DF LR (s) | SCF (s) | RPA $B_{ia}$ (s) | RPA GEMM (s) | RPA Chol (s) | RPA Total (s) | rSE (ms) | Total (s) | Peak VRAM (MiB) |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **alanine** (`def2-TZVP`) | 13 | 228 | 582 | Ozaki INT8→FP64 | 0.06 | 0.40 | 1.43 | 0.02 | 0.08 | 0.07 | 0.17 | 69.3 | 2.49 | 7,397 |
| **alanine** (`def2-TZVP`) | 13 | 228 | 582 | Native FP64 | 0.07 | 0.52 | 1.42 | 0.02 | 0.22 | 0.07 | 0.32 | 110.5 | 2.80 | 7,399 |
| **caffeine** (`def2-TZVP`) | 24 | 494 | 1,242 | Ozaki INT8→FP64 | 1.04 | 2.14 | 6.12 | 0.20 | 0.97 | 0.19 | 1.45 | 305.9 | 11.66 | 15,247 |
| **caffeine** (`def2-TZVP`) | 24 | 494 | 1,242 | Native FP64 | 1.05 | 2.15 | 8.50 | 0.22 | 4.52 | 0.19 | 5.00 | 176.0 | 17.46 | 15,247 |
| **caffeine** (`pcSseg-2`) | 24 | 644 | 1,242 | Ozaki INT8→FP64 | 1.40 | 2.18 | 8.14 | 0.33 | 1.40 | 0.19 | 2.02 | 239.4 | 14.58 | 15,997 |
| **caffeine** (`pcSseg-2`) | 24 | 644 | 1,242 | Native FP64 | 1.42 | 3.70 | 11.66 | 0.40 | 6.04 | 0.17 | 6.72 | 293.4 | 24.43 | 15,997 |
| **ala4** (`def2-TZVP`) | 43 | 783 | 1,989 | Ozaki INT8→FP64 | 3.00 | 6.74 | 20.53 | 0.83 | 4.22 | 0.46 | 5.82 | 496.6 | 37.68 | 19,567 |
| **ala4** (`def2-TZVP`) | 43 | 783 | 1,989 | Native FP64 | 3.12 | 8.08 | 34.09 | 1.35 | 29.22 | 0.41 | 31.30 | 382.9 | 78.04 | 19,567 |
| **ala8** (`def2-TZVP`, host-$B$ stream) | 83 | 1,523 | 3,865 | Ozaki INT8→FP64 | 48.84 | 41.46 | 137.69 | 74.74 | 53.80 | 1.86 | 133.26 | 1113.3 | 365.53 | 15,673 |

On 43-atom `ala4`, Ozaki INT8→FP64 cut the FP64 RPA GEMM phase by 6.9× ($29.22 \to 4.22\ \mathrm{s}$) and total wall time by 2.07× ($78.04 \to 37.68\ \mathrm{s}$). On 83-atom `ala8`, automatic host-$B$ streaming kept peak VRAM at $15.7\ \mathrm{GiB}$ inside a 20 GB card.

---

## Practical Python Usage Guide

All examples below use the public `loupdft.tenxc` API (see [Python API](reference/api.md) for auto-generated docstrings).

### Running the Opt-In `TenXC.screened` Preset

```python
from pyscf import gto
from loupdft.tenxc import TenXC

mol = gto.M(
    atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586",
    basis="def2-tzvp",
    verbose=0,
)

# Opt-in closed-shell screened preset (t = 0.75, sr-r2SCAN, mu = 0.42)
tx = TenXC.screened(mol)
e_tot = tx.kernel()

print(f"Converged: {tx.converged} in {tx.cycles} SCF cycles")
print(f"E_tot      = {tx.e_tot:.10f} Ha")
print(f"E_base     = {tx.e_base:.10f} Ha  (E_scf = {tx.e_scf:.10f} Ha)")
print(f"E_x_lr_hf  = {tx.e_x_lr_hf:.10f} Ha  E_x_sr_hf = {tx.e_x_sr_hf:.10f} Ha")
print(f"E_c_rse    = {tx.e_c_rse:.10f} Ha  (resummed = {tx.e_c_rse_resum:.10f} Ha)")
print(f"E_c_drpa   = {tx.e_c_drpa:.10f} Ha  (t=0.75 normalized)")
print(f"E_c_sr_os  = {tx.e_c_sr_os:.10f} Ha  (E_c_os_lr = {tx.e_c_os_lr:.10f} Ha)")
print(f"E_c_ueg    = {tx.e_c_ueg:.10f} Ha  E_c_pure_sr = {tx.e_c_pure_sr:.10f} Ha")
print("Timings (s):", {k: round(v, 4) for k, v in tx.timings.items()})
```

To run fine-grid FP64 SCF and FP64 correlation products with the same screened energy model, pass the keyword overrides directly:

```python
tx_fp64 = TenXC.screened(
    mol,
    rpa_f32=False,
    coarse_grid_level=None,
    single_switch=None,
)
e_fp64 = tx_fp64.kernel()
```

### Custom `TenXC` Configurations

=== "Phase 2 Unscreened Direct Settings"

    ```python
    from pyscf import gto
    from loupdft.tenxc import TenXC

    mol = gto.M(
        atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586",
        basis="def2-tzvp",
        verbose=0,
    )
    tx = TenXC(
        mol,
        omega=0.42,
        a_lr_scf=1.0,
        a_sr_scf=0.0,
        a_sr=0.5,
        sr_x="r2scan",
        sr_corr="drpa",
        c_sr_scale=0.5,
        c_sr_os=0.5,
        sr_mp2_mode="sr_cross",
        kappa=0.0,
        frozen_core=True,
        lr_prune=1e-6,
        rpa_f32=True,
        nomega=20,
        n_laplace=10,
        grid_level=3,
        coarse_grid_level=0,
        single_switch=0.01,
        xring="none",
    )
    e_tot = tx.kernel()
    ```

=== "1-Electron AC-SOSEX Cancellation"

    ```python
    from pyscf import gto
    from loupdft.tenxc import TenXC

    h2p = gto.M(
        atom="H 0 0 0; H 0 0 2.5",
        basis="cc-pvtz",
        charge=1,
        spin=1,
        verbose=0,
    )
    tx = TenXC(
        h2p,
        omega=0.42,
        a_lr_scf=1.0,
        sr_corr="sr_pbe",
        auxbasis="def2-universal-jkfit",
        nomega=20,
        xring="sosex",
    )
    tx.kernel()
    # Exact all-order 1-electron LR self-correlation cancellation (< 1e-11 Ha):
    print("dRPA + AC-SOSEX =", tx.e_c_drpa + tx.e_c_xring)
    ```

=== "Spectral Compression, κ-OS & Residual Hook"

    ```python
    import numpy as np
    from pyscf import gto
    from loupdft.tenxc import TenXC

    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="cc-pvdz", verbose=0)

    def zero_residual(dm, grid):
        # Signature: (dm: nao x nao, grid: PySCF Grids) -> (e_nl: float, v_nl: nao x nao)
        return 0.0, np.zeros_like(dm)

    tx = TenXC(
        mol,
        omega=0.42,
        a_lr_scf=1.0,
        a_sr_scf=0.0,
        a_sr=0.5,
        sr_x="hjs",
        sr_corr="drpa",
        c_sr_scale=0.5,
        c_sr_os=0.6,
        sr_mp2_mode="sr_cross",
        kappa=1.45,
        n_laplace=10,
        frozen_core=True,
        lr_compress=1e-6,
        rpa_ozaki_slices=5,
        nomega=20,
        neural_xc_hook=zero_residual,
    )
    e_tot = tx.kernel()
    ```

### Multi-GPU Response Placement and Benchmarking

```python
from pyscf import gto
from loupdft.tenxc import TenXC

mol = gto.M(atom="O 0 0 0; H 0 0 0.97", charge=-1, basis="def2-svp", verbose=0)

# SCF and dense fits stay on GPU 0; correlation nodes split across GPUs 0 and 1
tx = TenXC.screened(mol, response_gpus=[0, 1], rpa_f32=True)
e_tot = tx.kernel()

for stage, info in tx.response_layout.items():
    print(
        stage,
        info["backend"],
        f"devices={info['devices']}",
        info["precision"],
        f"wall={info['wall_s']:.4f}s",
        info["ranks"],
    )
```

#### Benchmarking with `tools/mgpu_bench.py`

`tools/mgpu_bench.py` includes two opt-in TenXC screened benchmark cases (`tenxc_smoke`: closed-shell $\mathrm{H}_2\mathrm{O}$/def2-SVP; `ala4_tenxc`: 43-atom `ala4`/def2-TZVP; neither is in the default `--cases` list). Each `(case, ngpu)` pair launches in a fresh subprocess, runs cold and warm passes, verifies `response_layout` ownership verbatim, and gates cross-GPU parity against the 1-GPU run ($10^{-10}\ \mathrm{Ha}$ on FP64/SCF components and $10^{-6}\ \mathrm{Ha}$ on FP32 response components):

```bash
# Single-GPU cold + warm smoke benchmark
python tools/mgpu_bench.py tenxc_smoke.json --gpus 1 --cases tenxc_smoke

# Distinct multi-GPU benchmark on ala4/def2-TZVP (requires 2 visible GPUs)
python tools/mgpu_bench.py tenxc_ala4.json --gpus 1,2 --cases ala4_tenxc
```

### Constructor Parameter Reference

All parameters of `TenXC.__init__` verified against `loupdft/tenxc.py`:

| Parameter | Default (`TenXC`) | `TenXC.screened` Value | Description |
| :--- | :--- | :--- | :--- |
| `omega` | `0.42` | `0.42` *(fixed)* | Range-separation parameter $\mu$ in $\mathrm{bohr}^{-1}$ (must satisfy $0 < \omega < \infty$). |
| `a_lr_scf` | `1.0` | `1.0` *(fixed)* | Long-range exact exchange fraction in Tier-1 SCF ($[0, 1]$). |
| `a_sr` | `0.0` | `0.5` *(fixed)* | Target short-range exact exchange fraction ($[0, 1]$). |
| `a_sr_scf` | `None` (`= a_sr`) | `0.0` *(fixed)* | Tier-1 SCF short-range exact exchange fraction ($[0, 1]$). |
| `sr_x` | `"chg"` | `"r2scan"` *(fixed)* | Short-range exchange model: `"chg"`, `"hjs"`, or `"r2scan"`. |
| `sr_corr` | `"drpa"` | `"drpa"` *(fixed)* | `"drpa"` includes fitted beyond-dRPA term; `"sr_pbe"` omits it (still uses $\mathrm{r}^2\mathrm{SCAN}$ correlation when `sr_x="r2scan"`). |
| `c_sr_scale` | `1.0` | `0.5` *(fixed)* | Scaling factor on semilocal short-range correlation. |
| `c_sr_os` | `0.0` | `0.5` *(fixed)* | Scaling factor on opposite-spin MP2 correlation. |
| `sr_mp2_mode` | `"sr"` | `"sr_cross"` *(fixed)* | `"sr"` (unpruned pure $\mathrm{erfc}$ fit) or `"sr_cross"` ($\mathrm{OS}(\mathrm{full}) - \mathrm{OS}(\mathrm{lr})$). |
| `kappa` | `0.0` | `0.0` *(fixed)* | Lee–Head-Gordon $\kappa$-regularization for OS-MP2 ($\kappa > 0$ uses two-panel Laplace nodes). |
| `nomega` | `24` | `20` *(fixed)* | Number of imaginary-frequency nodes for `lr-dRPA` (and frequency OS when `n_laplace=0`). |
| `n_laplace` | `10` | `10` *(fixed)* | Number of active-gap Laplace OS nodes (`0` falls back to frequency nodes). |
| `frozen_core` | `False` | `True` *(fixed)* | Freeze standard chemical core orbitals (`num_core_orbitals`) in dRPA, exchange rings, and OS-MP2 only. |
| `lr_prune` | `0.0` | `1e-6` *(fixed)* | Pivoted-Cholesky shell pruning threshold for `auxmol_lr` only (not for gradients). |
| `lr_compress` | `0.0` | `0.0` *(fixed)* | Spectral eigenmode truncation cutoff for `fit_lr`. |
| `lindep_lr` | `1e-9` | `1e-9` *(fixed)* | Linear-dependence threshold on the long-range auxiliary metric. |
| `rpa_f32` | `False` | `True` *(overrideable)* | Request FP32 $B_{ov}$ and `SGEMM` response products (Cholesky/log-det and reductions stay FP64). |
| `rpa_ozaki_slices` | `0` | `0` *(fixed)* | `0` = default `gemm_f64` policy; `2..9` = custom Ozaki slice count (single FP64 rank only). |
| `xring` | `"none"` | `"none"` *(fixed)* | Exchange-ring mode: `"none"`, `"sosex"` (AC-SOSEX), or `"axk"` (AXK). |
| `auxbasis` | `"def2-universal-jkfit"` | `"def2-universal-jkfit"` *(fixed)* | Auxiliary basis for full-Coulomb `fit_j` (auto-switches to `"etb"` if $\lambda_{\min}(S) < 10^{-7}$, except in `screened`). |
| `auxbasis_lr` | `None` (`= auxbasis`) | `"def2-universal-jkfit"` *(fixed)* | Auxiliary basis for `fit_lr` (and unpruned `fit_sr`). |
| `grid_level` | `3` | `3` *(fixed)* | PySCF Becke grid level for final SCF and target evaluation. |
| `coarse_grid_level` | `None` | `0` *(overrideable)* | Optional coarse grid level for early SCF cycles. |
| `coarse_switch` | `1e-2` | `1e-2` | $\lVert[F, D]\rVert_\infty$ threshold for switching from coarse to fine grid. |
| `single_switch` | `None` | `0.01` *(overrideable)* | Optional $\lVert[F, D]\rVert_\infty$ threshold for switching early FP32 SCF to FP64 + incremental updates. |
| `conv_tol` | `1e-9` | `1e-9` *(overrideable)* | SCF energy convergence threshold (Hartree). |
| `conv_tol_grad` | `None` ($\sqrt{\text{conv\_tol}}$) | `None` *(overrideable)* | SCF commutator $\lVert[F, D]\rVert_\infty$ convergence threshold. |
| `max_cycle` | `80` | `80` *(overrideable)* | Maximum SCF cycles (exhausting budget raises `RuntimeError`). |
| `neural_xc_hook` | `None` | `None` *(fixed)* | Optional callback `fn(dm, grid) -> (e_nl, v_nl)`. |
| `verbose` | `False` | `False` *(overrideable)* | Print per-cycle SCF energies and commutator norms. |
| `response_gpus` | `None` *(kw-only)* | `None` *(overrideable)* | Optional GPU count, ordinal string, or list for explicit in-core response partitioning. |

---

## Known Limits, Scope, and Active Directions

- **Closed-shell and one-electron scope:** TenXC supports closed-shell molecules ($S = 0$) and a spin-scaled one-electron branch ($N_e = 1$). General many-electron open-shell systems (`mol.spin != 0` with $N_e > 1$) raise `NotImplementedError`. `TenXC.screened` strictly requires closed-shell molecules and rejects ill-conditioned orbital overlaps ($\lambda_{\min}(S) < 10^{-7}$) instead of switching to an even-tempered auxiliary basis.
- **No post-SCF nuclear gradients or forces:** LoupDFT's analytical nuclear gradients (`loupdft/gto_grad.py`) require full-range uncompressed dense DF (HF, LDA, PBE, PBE0). No TenXC post-SCF force interface exists. An isolated Tier-1 derivative check on asymmetric $\mathrm{H}_2\mathrm{O}$/def2-SVP (`plans/tenxc-v3.md` §6) confirmed that re-pruning `lr_prune=1e-6` over a $+0.002\ \mathrm{bohr}$ step changed the auxiliary shell count ($92 \to 93$) and raised the finite-difference discrepancy to $1.55\times 10^{-5}\ \mathrm{Eh/bohr}$ (vs. $\sim 8\times 10^{-11}$ with frozen pivots).
- **Screening and UEG constraints:** `TenXC.screened` failed its preregistered 11-reaction chemistry gate (worse maximum error and inversion barriers) and remains opt-in. Neither the fitted UEG complement nor the screened UEG shift enforces an exact total uniform-gas identity, and screened energy shifts do not enter the SCF or `rSE` potential.
- **Basis-set convergence and BSSE:** Reported Phase 2 panels use `def2-TZVP` without counterpoise correction or CBS extrapolation. S66 spot checks show substantial basis-set and auxiliary-basis effects (e.g., water dimer raw SVP–TZVP spread of $1.854\ \mathrm{kcal/mol}$, dropping to $0.221\ \mathrm{kcal/mol}$ after Boys–Bernardi counterpoise).
- **Quadrature and failure hygiene:** Very wide excitation spectra ($b/a \gtrsim 10^4$) require higher node counts than the fixed 20/10 budget of `TenXC.screened`. Exhausted SCF budgets, nonpositive excitation gaps, singular orbital spaces, or failed Cholesky factorizations raise explicit exceptions; in `TenXC.screened` and `response_gpus` runs, failed calls tear down partial GPU state and reset energy attributes to `NaN` so stale results are never published.
- **Storage, multi-GPU, and hardware limits:** TenXC requires stored dense $B$ (incompatible with `LOUPDFT_GTO_DIRECT=1` and `LOUPDFT_GTO_FIT=local`). Explicit `response_gpus` requires in-core $B_{P,ia}$, forbids exchange rings, caps ranks by the smallest leg's node count ($\le 10$ for `screened`), and keeps SCF and fits on GPU 0. Distinct-card multi-GPU TenXC scaling and AMD ROCm/HIP hardware execution have not yet been measured on `main`.
- **Active research directions:** Ongoing work investigates extending range-separated hybrid and long-range correlation methods beyond isolated closed-shell molecules—including periodic and condensed-phase formulations and broader thermochemical/non-covalent validation—while keeping the current molecular `TenXC` engine clearly bounded as an opt-in research implementation.

---

## Literature References

For the complete bibliography across all LoupDFT modules, see [Literature & Citations](reference/papers.md). The foundational sources cited in `plans/tenxc-v3.md`, `loupdft/tenxc.py`, `src/operators/xc_sr.hpp`, and `src/operators/gto_rpa.hpp` are:

- **Range-separated Coulomb integrals & Rys quadrature:**
  - P. M. W. Gill & R. D. Adamson, *Chem. Phys. Lett.* **261**, 105 (1996).
  - R. Ahlrichs, *Phys. Chem. Chem. Phys.* **8**, 3072 (2006).
- **Short-range exchange & complementary correlation:**
  - P. M. W. Gill, R. D. Adamson & J. A. Pople, *Mol. Phys.* **88**, 1005 (1996) (short-range UEG attenuation).
  - A. Savin, in *Recent Developments and Applications of Modern Density Functional Theory* (Elsevier, 1996).
  - J. Toulouse, F. Colonna & A. Savin, *Phys. Rev. A* **70**, 062505 (2004).
  - H. Iikura, T. Tsuneda, T. Yanai & K. Hirao, *J. Chem. Phys.* **115**, 3540 (2001) (ITYH short-range PBE exchange).
  - E. Goll, H.-J. Werner & H. Stoll, *Phys. Chem. Chem. Phys.* **7**, 3917 (2005) (short-range PBE correlation).
  - J.-D. Chai & M. Head-Gordon, *J. Chem. Phys.* **128**, 084106 (2008) (CHG short-range PBE exchange).
  - T. M. Henderson, B. G. Janesko & G. E. Scuseria, *J. Chem. Phys.* **128**, 194105 (2008) (HJS short-range PBE model exchange hole).
  - J. P. Perdew & Y. Wang, *Phys. Rev. B* **45**, 13244 (1992) (Table I QMC & RPA uniform-gas correlation).
  - J. W. Furness, A. D. Kaplan, J. Ning, J. P. Perdew & J. Sun, *J. Phys. Chem. Lett.* **11**, 8208 (2020) ($\mathrm{r}^2\mathrm{SCAN}$ meta-GGA).
  - J. Jaramillo, G. E. Scuseria & M. Ernzerhof, *J. Chem. Phys.* **118**, 1068 (2003) (local hybrid exchange-hole gauge).
- **Range-separated dRPA, rSE, exchange rings & opposite-spin MP2:**
  - J. Lindhard, *K. Dan. Vidensk. Selsk. Mat. Fys. Medd.* **28**, 8 (1954) (uniform-gas Lindhard response).
  - J. Toulouse, I. C. Gerber, G. Jansen, A. Savin & J. G. Ángyán, *Phys. Rev. Lett.* **102**, 096404 (2009) (RSH + lr-dRPA).
  - W. Zhu, J. Toulouse, A. Savin & J. G. Ángyán, *J. Chem. Phys.* **132**, 244108 (2010) (complementary sr-dRPA-PBE correlation).
  - H. Eshuis, J. Yarkony & F. Furche, *J. Chem. Phys.* **132**, 234114 (2010) (RI-dRPA Sylvester determinant).
  - G. Jansen, R.-F. Liu & J. G. Ángyán, *J. Chem. Phys.* **133**, 174106 (2010) (AC-SOSEX).
  - X. Ren, A. Tkatchenko, P. Rinke & M. Scheffler, *Phys. Rev. Lett.* **106**, 153003 (2011); X. Ren, P. Rinke, G. E. Scuseria & M. Scheffler, *Phys. Rev. B* **88**, 035120 (2013) (semicanonical and resummed rSE).
  - J. E. Bates & F. Furche, *J. Chem. Phys.* **139**, 171103 (2013) (AXK approximate exchange kernel).
  - Y. Jung, R. C. Lochan, A. D. Dutoi & M. Head-Gordon, *J. Chem. Phys.* **121**, 9793 (2004) (Laplace-transform SOS-RI-MP2).
  - J. Lee & M. Head-Gordon, *J. Chem. Theory Comput.* **14**, 5203 (2018) ($\kappa$-regularized OS-MP2).
- **Quadrature, counterpoise & benchmark sets:**
  - G. H. Golub & J. H. Welsch, *Math. Comp.* **23**, 221 (1969) (spectral quadrature).
  - NIST Digital Library of Mathematical Functions (DLMF), §§19.12, 22.4, 22.5, 22.13 (Jacobi elliptic functions).
  - S. F. Boys & F. Bernardi, *Mol. Phys.* **19**, 553 (1970) (counterpoise correction).
  - L. Goerigk et al., *Phys. Chem. Chem. Phys.* **19**, 32184 (2017) (GMTKN55).
  - J. Řezáč, K. E. Riley & P. Hobza, *J. Chem. Theory Comput.* **7**, 2427 (2011) (S66).
