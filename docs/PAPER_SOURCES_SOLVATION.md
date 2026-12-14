# Literature & Method Sources: Solvation, QM/MACE Coupling, and Closed/Open-Shell GIAO / pNMR

This document catalogs every primary literature source implemented across LoupDFT's implicit solvation (`loupdft.solvation`, `src/numerics/gto_ext1e.*`, `src/operators/gto_solvation.*`), open-shell UKS GIAO + paramagnetic NMR (`loupdft.gto_scf`, `loupdft.molecular_nmr`), and cross-engine QM/MACE coupling (`loupdft.qmml`, LoupMD `MACE-POLAR-1` external-field coupling), together with exact working equations and explicit notes on any implementation deviations or approximations.

---

## 1. Master Bibliography Table

| Domain / Component | Primary Citation(s) | Code Location(s) | Notes & Deviations |
|---|---|---|---|
| **SwIG C-PCM smooth Gaussian cavity** | D. M. York & M. Karplus, *J. Phys. Chem. A* **103**, 11060–11079 (1999). | `src/operators/gto_solvation.{hpp,cu}`, `loupdft/solvation.py` | Smooth Gaussian surface charges $g_i(\mathbf{r})$ replace singular point ASCs; matrix-free GPU Jacobi-PCG solve for $S\mathbf{q} = -f(\varepsilon)\boldsymbol{\Phi}$. |
| **SwIG IEF-PCM / SS(V)PE & $C^\infty$ gradients** | A. W. Lange & J. M. Herbert, *J. Phys. Chem. Lett.* **1**, 556–561 (2010), DOI `10.1021/jz900282c`; *J. Chem. Phys.* **133**, 244111 (2010), DOI `10.1063/1.3511297`; *Chem. Phys. Lett.* **509**, 77–87 (2011), DOI `10.1016/j.cplett.2011.04.092`. | `src/operators/gto_solvation.{hpp,cu}`, `loupdft/solvation.py` | Exact finite-$\varepsilon$ electrostatics down to nonpolar NMR solvents ($\text{CDCl}_3$, toluene). Uses GPU matrix-free GMRES(30) + variational adjoint solve for analytical cavity gradients. |
| **SMD universal solvation model (radii & CDS)** | A. V. Marenich, C. J. Cramer & D. G. Truhlar, *J. Phys. Chem. B* **113**, 6378–6396 (2009). | `loupdft/solvation.py`, `benchmarks/solvation_nmr/molecules.py` | Uses SMD intrinsic Coulomb radii inside SwIG IEF-PCM plus smooth SASA non-electrostatic CDS energy and analytical gradient. CDS does not enter $F_{\mu\nu}$ or GIAO directly; it acts through cavity radii, equilibrium geometries, and conformer weights. |
| **ddCOSMO ($O(N)$ domain decomposition COSMO)** | E. Cancès, Y. Maday & B. Stamm, *J. Chem. Phys.* **139**, 054111 (2013), DOI `10.1063/1.4816767`. | `src/operators/gto_solvation.{hpp,cu}`, `loupdft/solvation.py` | Overlapping atomic spheres expanded in real spherical harmonics $Y_{lm}$ ($l \le l_{\max}$, default $l_{\max}=6$), solved without surface tessellation. |
| **ddCOSMO analytical forces & QM/MM/ddCOSMO** | F. Lipparini, B. Stamm, E. Cancès, Y. Maday & B. Mennucci, *J. Chem. Theory Comput.* **9**, 3637–3648 (2013); F. Lipparini et al., *J. Chem. Phys.* **141**, 184108 (2014); F. Lipparini et al., *J. Chem. Theory Comput.* **11**, 623–634 (2015), DOI `10.1021/ct500998q`. | `src/operators/gto_solvation.{hpp,cu}`, `loupdft/solvation.py`, `loupdft/qmml.py` | Variational adjoint solve for smooth overlapping-sphere gradients; supports wrapping explicit QM/MACE droplets in an outer bulk continuum. |
| **ddPCM (exact finite-$\varepsilon$ domain decomposition PCM)** | B. Stamm, E. Cancès, F. Lipparini & Y. Maday, *J. Chem. Phys.* **144**, 054101 (2016), DOI `10.1063/1.4940136`. | `src/operators/gto_solvation.{hpp,cu}`, `loupdft/solvation.py` | Extends ddCOSMO to exact finite-$\varepsilon$ IEF-PCM boundary conditions for low-dielectric solvents. |
| **GIAO-PCM theory ($\partial_B q_{\text{ASC}} = 0$)** | R. Cammi, *J. Chem. Phys.* **109**, 3185–3196 (1998). | `loupdft/molecular_nmr.py`, `src/numerics/gto_ext1e.cu` | Establishes that time-reversal symmetry makes $\rho^{(1,B)}(\mathbf{r}) \equiv 0$, so first-order magnetic solvent reaction charges vanish identically in closed-shell RKS (and collinear non-relativistic UKS). |
| **GIAO-PCM CPHF & gauge-origin invariance** | R. Cammi, B. Mennucci & J. Tomasi, *J. Chem. Phys.* **110**, 7627–7638 (1999), DOI `10.1063/1.478674`. | `loupdft/molecular_nmr.py`, `loupdft/solvation.py`, `src/operators/gto_df.cu` | Adds zeroth-order solvent potential GIAO derivative $V_{\text{solv}}^{(1,B)}$ to $H^{(1,B)}$ (CP-KS RHS) while leaving CP-KS LHS unchanged; restores exact gauge-origin invariance ($\Delta\sigma < 10^{-8}\text{ ppm}$). |
| **Bulk Magnetic Susceptibility (BMS) correction** | D. H. Live & S. I. Chan, *Anal. Chem.* **42**, 791–793 (1970). | `loupdft/qmml.py` (`bms_external_correction_ppm`), `benchmarks/solvation_nmr/molecules.py` | Superconducting solenoid ($\parallel \mathbf{B}_0$, $\kappa = 0$): $\Delta\delta_{\text{BMS}}^{\parallel} = \frac{1}{3}(\chi_{v,\text{solv}}^{\text{SI}} - \chi_{v,\text{ref}}^{\text{SI}})$; perpendicular electromagnet ($\kappa=\tfrac{1}{2}$): $-\frac{1}{6}(\chi_{v,\text{solv}}^{\text{SI}} - \chi_{v,\text{ref}}^{\text{SI}})$. Internal TMS/DSS referencing in matched solvent cancels spherical-cavity BMS identically. |
| **`MACE-POLAR-1` Gaussian multipoles & external-field coupling** | I. Batatia, W. J. Baldwin, D. Kuryla, J. Hart, M. Kasoar, A. M. Elena, J. H. Moore, M. Gawkowski, H. Shi, V. Kapil, S. Kourtis, I. B. Magdău & G. Csányi, *arXiv:2602.19411* (2026). | `loupdft/qmml.py` (`PolarMacePolarizer`), LoupMD `src/polar.{hpp,cu}`, `src/engine.cu` | **Critical nuance / deviation from naive PE:** `MACE-POLAR-1` uses an unrolled 2-step non-variational neural SCF + `OneBodyMLPFieldReadout`. Mode A NMR uses physical $(q_a, \mathbf{p}_a)$ ($\sigma_d=1.5\text{ Å}$); Mode B NVE feeds the exact feature adjoint `(dphi, dgrad_phi)` across both probe widths ($\sigma_f = 1.5, 3.0\text{ Å}$) back into $F_{\mu\nu}$ so $\partial E/\partial D = 0$. `POLAR-1-S` ($l_{\max}=0$, monopole-only) is refused by default; use `POLAR-1-M` or `-L`. |
| **Zero-retraining electrostatic ML embedding (EMLE)** | K. Zinovjev, *J. Chem. Theory Comput.* **19**, 1888–1897 (2023), DOI `10.1021/acs.jctc.2c00914`; K. Zinovjev, L. Hedges, R. Montagud Andreu, C. Woods, I. Tuñón & M. W. van der Kamp, *J. Chem. Theory Comput.* **20**, 4514–4522 (2024), DOI `10.1021/acs.jctc.4c00248`. | `loupdft/qmml.py` (additive QM/MACE design & double-counting avoidance) | Conceptual baseline for zero-fine-tuning decoupled electrostatic QM/ML embedding; our architecture inverts ML/MM to **QM solute inside MACE solvent** using additive coupling $E = E_{\text{QM}}(Q; V_E) + E_{\text{ML}}(E) + E_{\text{non-elec}}(Q,E)$ to guarantee zero electrostatic double-counting. |
| **Polarizable Embedding (PE / PDE) for NMR & Thole damping** | J. M. Olsen, K. Aidas & J. Kongsted, *J. Chem. Theory Comput.* **6**, 3721–3734 (2010), DOI `10.1021/ct1003803`; C. Steinmann, J. M. H. Olsen & J. Kongsted, *J. Chem. Theory Comput.* **10**, 981–988 (2014); M. W. Jørgensen, P. Reinholdt, E. D. Hedegård & J. Kongsted, *J. Chem. Theory Comput.* **18**, 7384–7394 (2022), DOI `10.1021/acs.jctc.2c00829`; B. T. Thole, *Chem. Phys.* **59**, 341–350 (1981). | `src/operators/gto_solvation.{hpp,cu}` (`GtoPe`), `loupdft/solvation.py` (`Embedding`) | Track 3B implements variational isotropic Thole-damped induced dipoles ($a = 2.1304$ default) via GPU matrix-free CG with exact analytical QM/MM forces. Per Jørgensen et al. (2022), optional repulsive Pauli walls are strictly local multiplicative Gaussians (not non-local projectors) so exact GIAO gauge invariance holds without projector London phases. |
| **Gaussian-smeared QM/MM charges (spill-out suppression)** | A. Laio, J. VandeVondele & U. Rothlisberger, *J. Chem. Phys.* **116**, 6941–6947 (2002); P. M. W. Gill & R. D. Adamson, *Chem. Phys. Lett.* **261**, 105–110 (1996) (`erf` Rys quadrature). | `src/numerics/gto_ext1e.{hpp,cu}`, `loupdft/solvation.py`, `benchmarks/solvation_nmr/run_benchmark.py` | Replaces singular $q_a / r_a$ with $q_a \operatorname{erf}(\zeta_a r_a)/r_a$ via exact Rys attenuation $\theta = \zeta_a^2 / (\rho + \zeta_a^2)$ ($\zeta_a = 1/(\sqrt{2}\sigma_a)$). Matches `MACE-POLAR-1`'s native $\sigma_d = 1.5\text{ Å}$ Gaussian density. |
| **Paramagnetic NMR (pNMR) theory & hyperfine shielding** | S. Moon & S. Patchkovskii, in *Calculation of NMR and EPR Parameters: Theory and Applications*, ed. M. Kaupp, M. Bühl & V. G. Malkin (Wiley-VCH, 2004), Ch. 20, pp. 325–338. | `loupdft/molecular_nmr.py` (`hyperfine_coupling`, `pnmr_shielding`) | Establishes decomposition $\boldsymbol{\sigma}^{\text{total}} = \boldsymbol{\sigma}^{\text{orb}} + \boldsymbol{\sigma}^{\text{FC}} + \boldsymbol{\sigma}^{\text{SD}}$ for doublet/multiplet open-shell radicals. |
| **General Kurland–McGarvey / Curie pNMR shielding** | R. J. Kurland & B. R. McGarvey, *J. Magn. Reson.* **2**, 286–301 (1970); T. O. Pennanen & J. Vaara, *J. Chem. Phys.* **128**, 044115 (2008). | `loupdft/molecular_nmr.py` (`pnmr_shielding`) | **Scope note / approximation:** LoupDFT implements the non-relativistic / scalar-ECP Curie regime using exact isotropic free-electron $g_e = 2.002319304$ (or user-supplied 3×3 `g_tensor`), Fermi-contact $\rho_s(\mathbf{R}_N)$, and traceless spin-dipole $\mathbf{T}_N$. Two-component relativistic spin-orbit $\Delta\mathbf{g}$ shifts and zero-field splitting (ZFS, $S \ge 1$ beyond Curie) are not yet computed internally. |
| **Paramagnetic NMR radical benchmarks & solvation** | M. Kaupp & F. H. Köhler, *Coord. Chem. Rev.* **253**, 2376–2386 (2009). | `benchmarks/solvation_nmr/molecules.py` (`tempo_radical`, `tempo_3h2o`, `phenoxyl_radical`, `no2_radical`) | Motivates TEMPO, phenoxyl, and small-radical ($S=1/2, S=1$) benchmarks plus explicit H-bonding microsolvation of nitroxide radicals. |
| **Semi-explicit solvation shell convergence for NMR** | D. Flaig, M. Beer & C. Ochsenfeld, *J. Chem. Theory Comput.* **8**, 2260–2271 (2012), DOI `10.1021/ct300036s`. | `loupdft/qmml.py` (`unwrap_and_carve_droplet`, `SnapshotNMRPipeline`) | Motivates 3-layer semi-explicit partitioning: inner QM core $Q$ (solute + 1st solvation shell), middle explicit electrostatic/polarizable droplet $E$, and outer bulk continuum. |
| **Explicit MD snapshot averaging & statistical convergence** | M. Dračínský & P. Bouř, *J. Chem. Theory Comput.* **6**, 288–299 (2010), DOI `10.1021/ct900498b`. | `loupdft/qmml.py` (`block_average_sem`, `convergence_curve`, `SnapshotNMRPipeline`) | Motivates decorrelated MD snapshot averaging ($\Delta t \gtrsim 1\text{–}5\text{ ps}$) and block-averaged SEM tracking ($\text{SE} = \sigma_{\text{inst}} / \sqrt{N_{\text{indep}}}$). |
| **Supporting geometry & MD algorithms** | W. Kabsch, *Acta Crystallogr. A* **32**, 922 (1976); **34**, 827 (1978) (superposition); B. Leimkuhler & C. Matthews, *Appl. Math. Res. Express* **2013**, 34–56 (2013) (BAOAB Langevin); A. K. Rappé et al., *J. Am. Chem. Soc.* **114**, 10024 (1992) (UFF LJ); S. Grimme et al., *J. Chem. Phys.* **132**, 154104 (2010) (DFT-D3(BJ)). | `loupdft/qmml.py` (`kabsch_align`, `CoupledQMMLMD`, `eval_lj_non_electrostatic`) | Exact proper-rotation Kabsch alignment ($\det R = +1$) for density warm-starts and rank-2 tensor back-rotation; symplectic Velocity-Verlet NVE and BAOAB NVT integrators. |

---

## 2. Key Working Equations & Sign Conventions

All internal LoupDFT equations use Hartree atomic units ($\hbar = m_e = e = 1$, $a_0 = 0.529177210903\text{ Å}$, $E_h = 27.211386245988\text{ eV}$). Conversions to LoupMD units (`V`, `Å`, `eV`) occur strictly at the Python boundary in `loupdft/qmml.py`.

### 2.1 Unified Gaussian-Smeared 1e External Potential & GIAO Derivative

For external sites $a$ at $\mathbf{R}_a$ with charges $q_a$, dipoles $\mathbf{p}_a$, and Gaussian damping exponents $\zeta_a = 1 / (\sqrt{2}\sigma_a)$ ($\zeta_a = 0 \Rightarrow$ bare $1/r_a$, with $r_a = |\mathbf{r} - \mathbf{R}_a|$):

$$V_{\text{ext},\mu\nu} = -\sum_a \left[ q_a \left\langle \phi_\mu \middle| \frac{\operatorname{erf}(\zeta_a r_a)}{r_a} \middle| \phi_\nu \right\rangle + \mathbf{p}_a \cdot \left\langle \phi_\mu \middle| \nabla_{\mathbf{R}_a} \frac{\operatorname{erf}(\zeta_a r_a)}{r_a} \middle| \phi_\nu \right\rangle \right]$$

Matching `loupdft/molecular_nmr.py`'s `h1` imaginary-part convention (`int1e_ig*` $= \langle \mu | \frac{i}{2}(\mathbf{R}_\mu - \mathbf{R}_\nu) \times \mathbf{r} \cdots \rangle$), the mandatory GIAO derivative added to $H^{(1,B)}$ is:

$$V_{\text{ext}, x, \mu\nu}^{(1,B)} = +\frac{1}{2} \left[ (\mathbf{R}_\mu - \mathbf{R}_\nu) \times \left\langle \phi_\mu \middle| \mathbf{r}\, V_{\text{ext}}(\mathbf{r}) \middle| \phi_\nu \right\rangle \right]_x$$

### 2.2 Charge-Constrained RI Far-Field Split ($r \ge R_{\text{cut}}$) with Exact Gauge Invariance

For far-field embedding sites ($r \ge R_{\text{cut}} \approx 13.2\text{ Bohr} \approx 7.0\text{ Å}$), the auxiliary potential vector $v_P^{\text{far}}$ and auxiliary monopole integral $s_P = \int P(\mathbf{r})\,d\mathbf{r}$ enter via Lagrange-constrained density fitting:

$$\lambda_{\text{far}} = \frac{\mathbf{s}^T M^{-1} \mathbf{v}^{\text{far}}}{\mathbf{s}^T M^{-1} \mathbf{s}}, \qquad \mathbf{c}_{\text{ext,far}} = M^{-1}\mathbf{v}^{\text{far}} - \lambda_{\text{far}} M^{-1}\mathbf{s}$$

$$V_{\text{ext,far}} = -\sum_P (\mu\nu | P)\, c_{\text{ext,far}}[P] - \lambda_{\text{far}} S$$

In GIAO, shifting the DF Coulomb vector $\mathbf{c}_{\text{fit}} \to \mathbf{c}_{\text{fit}} - \mathbf{c}_{\text{ext,far}}$ inside `GtoDf::giao_jk` AND adding $-\lambda_{\text{far}} S^{(1,B)}$ to `giao_h1` recovers exact gauge-origin invariance ($< 10^{-8}\text{ ppm}$) at zero extra 3c integral cost.

### 2.3 SwIG C-PCM / IEF-PCM / SMD and ddCOSMO / ddPCM

- **SwIG C-PCM:** $S\mathbf{q} = -f(\varepsilon)\boldsymbol{\Phi}$, with $f(\varepsilon) = (\varepsilon - 1)/(\varepsilon + x)$ ($x = 0$ default conductor scaling).
- **SwIG IEF-PCM:** $\left(S - \frac{1}{2\pi}\frac{\varepsilon-1}{\varepsilon+1} D A S\right)\mathbf{q} = -\frac{\varepsilon-1}{\varepsilon+1}\left(I - \frac{1}{2\pi} D A\right)\boldsymbol{\Phi}$, with $E_{\text{PCM}} = \frac{1}{2}\mathbf{q}^T \boldsymbol{\Phi}$ and smooth Gaussian diagonal $S_{ii} = \zeta_i \sqrt{2/\pi} / F_i$.
- **SMD:** SwIG IEF-PCM with SMD intrinsic Coulomb radii plus classical non-electrostatic SASA CDS energy $G_{\text{CDS}} = \sum_k A_k \sigma_k + A_{\text{mol}}\sigma^{[M]}$.
- **ddCOSMO / ddPCM:** Overlapping atomic spheres expanded in atom-centered real spherical harmonics $Y_{lm}$ ($l \le l_{\max}$), scaling linearly as $O(N)$ with sparse neighbor-sphere coupling.

### 2.4 Bidirectional `MACE-POLAR-1-M/-L` Coupling & Gauge-Subtracted Chain Rule

Given Gaussian-convolved QM potentials $\tilde{\phi}_{\text{QM},s}(\mathbf{R}_a)$ and gradients $\nabla\tilde{\phi}_{\text{QM},s}(\mathbf{R}_a) = -\tilde{\mathbf{E}}_{\text{QM},s}(\mathbf{R}_a)$ at `MACE-POLAR-1`'s two probe widths $\sigma_f = (1.5, 3.0)\text{ Å}$ (converted to `V`, `V/Å`):

1. **Mean-potential gauge reference** (matching `PolarLR`'s $k=0$ convention): $\tilde{\phi}_{a,s}^{\text{ref}} = \tilde{\phi}_{a,s} - \bar{\phi}_s$ where $\bar{\phi}_s = \frac{1}{N}\sum_b \tilde{\phi}_{b,s}$.

2. **External-field feature injection** (added as $+\frac{1}{2} f^{\text{ext}}$ to both $\alpha,\beta$ spin channels at both recursion steps $i=0,1$):

    $$
    f^{\text{ext}}_{a,s,0} = \sqrt{4\pi}\,\tilde{\phi}^{\text{ref}}_{a,s}, \qquad f^{\text{ext}}_{a,s,1..3} = \sqrt{\frac{3\pi^2}{2}}\,\sigma_{f,s}\,\nabla_{\text{perm}(y,z,x)}\tilde{\phi}_{a,s}
    $$

3. **Exact conservative energy, Fock adjoint, and MM force chain rule** (with total solvent charge $Q_E = \sum_a q_a^{\text{tot}}$):

    $$
    E_{\text{tot}} = E_{\text{POLAR-1}}(\tilde{\phi}^{\text{ref}}, \nabla\tilde{\phi}) + Q_E \bar{\phi}_0
    $$

    $$
    \frac{\partial E_{\text{tot}}}{\partial \tilde{\phi}_{a,s}} = \text{d}\phi^{\text{raw}}_{a,s} - \overline{\text{d}\phi}^{\text{raw}}_s + \delta_{s,0}\frac{Q_E}{N}
    $$

    $$
    \mathbf{F}^{\text{exact}}_b = \mathbf{F}^{\text{POLAR-1}}_b + \sum_{s=0}^{1}\left(\overline{\text{d}\phi}^{\text{raw}}_s - \delta_{s,0}\frac{Q_E}{N}\right)\nabla_{\mathbf{R}_b}\tilde{\phi}_{b,s}
    $$

    In **Mode B (`mode="variational"`)**, $(\partial E_{\text{tot}}/\partial \tilde{\phi}, \partial E_{\text{tot}}/\partial \nabla\tilde{\phi})$ enter the QM Fock matrix across both probe channels so $\partial E_{\text{tot}}/\partial D = 0$, guaranteeing exact NVE energy conservation and exact Newton's 3rd law ($\sum \mathbf{F}_Q + \sum \mathbf{F}_E = \mathbf{0}$).

### 2.5 Open-Shell UKS GIAO & Paramagnetic Hyperfine / Curie pNMR

For an open-shell molecule with spin density $D_s = D_\alpha - D_\beta$ and total spin $S = \frac{1}{2}(n_\alpha - n_\beta)$:

- **Orbital shielding $\boldsymbol{\sigma}^{\text{orb}}$:** Collinear UKS preserves real symmetric $D_\alpha^{(0)}, D_\beta^{(0)} \implies \rho_\alpha^{(1,B)} = \rho_\beta^{(1,B)} \equiv 0$, yielding two decoupled CP-UKS systems with $K$ factor $-\alpha_x K_\sigma$ and summed total first-order density $D^{(1)} = D_\alpha^{(1)} + D_\beta^{(1)}$.
- **Fermi-contact coupling:** $\rho_s(\mathbf{R}_N) = \sum_{\mu\nu} D_{s,\mu\nu}\phi_\mu(\mathbf{R}_N)\phi_\nu(\mathbf{R}_N)$, yielding isotropic $A_N^{\text{FC}} \propto \frac{8\pi}{3} g_e \mu_B g_N \mu_N \frac{\rho_s(\mathbf{R}_N)}{2S}$.
- **Spin-dipole tensor (traceless, symmetric):** $T_{N,ij} = \sum_{\mu\nu} D_{s,\mu\nu} \langle \phi_\mu | \frac{3 r_{N,i} r_{N,j} - r_N^2 \delta_{ij}}{r_N^5} | \phi_\nu \rangle$, satisfying $\operatorname{Tr}(\mathbf{A}_N^{\text{SD}}) = 0$.
- **Curie pNMR shielding at temperature $T$:**

    $$
    \boldsymbol{\sigma}_N^{\text{total}}(T) = \boldsymbol{\sigma}_N^{\text{orb}} + \boldsymbol{\sigma}_N^{\text{FC}}(T) + \boldsymbol{\sigma}_N^{\text{SD}}(T), \qquad \boldsymbol{\sigma}_N^{\text{FC/SD}}(T) \propto -\frac{S(S+1)}{3 k_B T}\, \mathbf{g}\cdot \mathbf{A}_N^{\text{FC/SD}}
    $$

    exhibiting exact $1/T$ Curie scaling (Kurland & McGarvey 1970; Pennanen & Vaara 2008).

---

## See Also

- [Solvation, Embedding & QM/MACE](guide/solvation-and-qmml.md) — user guide and runnable workflows
- [Literature & Citations](reference/papers.md) — plane-wave, GTO, GIAO/GIPAW NMR, and TenXC bibliography
- [Python API](reference/api.md) — `loupdft.solvation` and `loupdft.qmml` API reference
- [C ABI Headers](reference/c-api.md) — `include/loupdft_solv.h` C interface
