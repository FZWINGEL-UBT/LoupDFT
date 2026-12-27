# NMR Shielding (GIPAW & GIAO)

LoupDFT computes GPU-native nuclear magnetic resonance (NMR) chemical shielding tensors, hyperfine couplings, and paramagnetic Curie shifts across both periodic solids and molecules:

- **Periodic crystals (and box-isolated molecules):** Gauge-Including Projector Augmented Waves (**GIPAW**) in the plane-wave engine via `System.nmr()` (`src/derived/nmr.cu`). Supports norm-conserving, ultrasoft, and PAW pseudopotentials with GIPAW reconstruction data, multi-GPU $\mathbf{k}$-point and single-$\mathbf{k}$ ($\Gamma$) scaling, and projected Newton shifted-subspace solves, verified against QE-GIPAW 7.5/7.6.
- **Molecules:** Gauge-Including Atomic Orbitals (**GIAO** / London orbitals) in `loupdft.molecular_nmr` (`shielding()`, `giao_shielding()`, `hyperfine_coupling()`, `pnmr_shielding()`) and analytic GPU correlated fifth-rung NMR in `loupdft.tenxc_nmr` and `loupdft.tenxc_nmr_uks`. On `device="native"` (zero GPU4PySCF dependency), LoupDFT supports closed-shell `NativeRKS`, open-shell `NativeUKS` (including Fermi-contact/spin-dipole hyperfine tensors and Curie pNMR), meta-GGAs (`r2SCAN`, `c-r2SCAN0` with Dobson current response), range-separated hybrids, implicit continuum solvation (C-PCM / IEF-PCM / SMD / ddCOSMO / ddPCM), polarizable embedding (Thole PE and `MACE-POLAR`), and analytic correlated `TenXC.v4-FULL` NMR (including $\kappa$-regularized SR-MP2).

For **closed-shell molecules in vacuum**, [TenXC v11 and v10](#native-tenxc-v10) compute correlated absolute shieldings on one GPU. Choose the [preset and orbital basis](../tenxc.md#choose-an-orbital-basis) for the observable of interest. The solvation, pNMR and multi-GPU options on this page do not apply to v10 or v11.

!!! tip "Solvated & QM/ML liquid-phase molecular NMR"
    Molecular GIAO shielding supports continuum solvation, variational Thole polarizable embedding, and coupled QM/`MACE-POLAR` snapshot workflows natively via `solvent=` and `embedding=` on `device="native"`. See [Implicit Solvation, Polarizable Embedding & QM/MACE](solvation-and-qmml.md) for the full solvation, embedding, and MD-averaged `SnapshotNMRPipeline` guide. Crystal GIPAW (`System.nmr()`) runs in periodic boundary conditions (or vacuum supercells for isolated molecules).

---

## Crystal GIPAW NMR (`System.nmr`)

### Theoretical formulation

LoupDFT implements the GIPAW method of Pickard & Mauri (*Phys. Rev. B* **63**, 245101 (2001)) for norm-conserving pseudopotentials and its ultrasoft / PAW generalization of Yates, Pickard & Mauri (*Phys. Rev. B* **76**, 024401 (2007)) and d'Avezac, Marzari & Mauri (*Phys. Rev. B* **76**, 165122 (2007)).

Under a uniform external magnetic field $\mathbf{B}$, the all-electron shielding tensor $\boldsymbol{\sigma}_I$ at nucleus $I$ (in ppm) decomposes into

$$
\boldsymbol{\sigma}_I
= \boldsymbol{\sigma}_I^{\text{bare}}
+ \boldsymbol{\sigma}_I^{\text{para}}
+ \boldsymbol{\sigma}_I^{\text{para,oo}}
+ \boldsymbol{\sigma}_I^{\text{para,lq}}
+ \boldsymbol{\sigma}_I^{\text{dia}}
+ \boldsymbol{\sigma}^{\text{shape}}
+ \sigma_I^{\text{core}}\mathbf{I},
$$

using QE-GIPAW's tensor index convention $\sigma_{I,ba} = -\partial B_{\text{in},a}(\mathbf{R}_I) / \partial B_b$ (external field along $b$, induced field component along $a$), with isotropic shielding $\sigma_{I,\text{iso}} = \frac{1}{3}\operatorname{Tr}(\boldsymbol{\sigma}_I)$:

- **$\boldsymbol{\sigma}_I^{\text{bare}}$ (bare induced current):** Evaluated from the first-order periodic current density $\mathbf{j}(\mathbf{r})$ via finite differences at small wavevectors $\pm q\hat{\mathbf{e}}_i$ ($q = 0.01\ \text{Bohr}^{-1}$ default), transformed to reciprocal space and evaluated at each nucleus via the finite-$\mathbf{G}$ Biot–Savart law:

    $$
    \mathbf{B}_{\text{in}}(\mathbf{G}) = \frac{4\pi}{c}\,\frac{i\,\mathbf{G} \times \mathbf{j}(\mathbf{G})}{G^2} \qquad (\mathbf{G} \ne \mathbf{0}).
    $$

    For ultrasoft and PAW data sets, `bare` includes all three current contributions (standard valence, occupied-space $\partial_{\mathbf{k}} Q$, and one-center $\mathbf{L}_R Q_R$), matching QE-GIPAW's printout.
- **$\boldsymbol{\sigma}^{\text{shape}}$ (macroscopic $\mathbf{G} = \mathbf{0}$ term):** For a spherical macroscopic sample, $\boldsymbol{\sigma}^{\text{shape}} = -\frac{8\pi}{3}\boldsymbol{\chi}_{pGv} \times 10^6$, computed from the second difference of the bare magnetic susceptibility $\boldsymbol{\chi}$ with respect to $q$.
- **$\boldsymbol{\sigma}_I^{\text{para}}$ and $\boldsymbol{\sigma}_I^{\text{dia}}$ (on-site GIPAW reconstruction):** Reconstruct the all-electron hyperfine paramagnetic ($-\frac{1}{c}\mathbf{L}/r^3$) and diamagnetic ($(\delta_{ab} - \hat{r}_a\hat{r}_b)/r$) fields inside the augmentation radius $r_c$ ($r_{c,\text{us}}$ for ultrasoft; `cutoff_r` for PAW) using projectors dual to the pseudo partial waves. Integrating radial differences strictly up to the augmentation cutoff (rather than over the whole radial mesh) matches QE-GIPAW's diamagnetic term to $\le 0.01$ ppm.
- **$\boldsymbol{\sigma}_I^{\text{para,oo}}$ and $\boldsymbol{\sigma}_I^{\text{para,lq}}$ (ultrasoft / PAW augmentation response):** Occupied-space projector-overlap response $-P_\text{occ}(\mathbf{k}+\mathbf{q})\,\partial_{\mathbf{k}} Q\,u$ and the $q=0$ Sternheimer response to the one-center $\mathbf{L}_R Q_R$ operator (identically zero for norm-conserving pseudopotentials).
- **$\sigma_I^{\text{core}}$ (frozen all-electron core):** Isotropic diamagnetic shielding from `PP_GIPAW_CORE_ORBITALS`.

!!! warning "Recompute earlier $\Gamma$-containing GIPAW results (nonlocal $p$-projector fix)"
    At $\mathbf{k}+\mathbf{G} = \mathbf{0}$, a nonlocal $p$ projector vanishes, but its Cartesian $\mathbf{k}$-derivative in the velocity commutator does not. Earlier builds (prior to commit `ab9f261`, `PLAN.md` §15.7) omitted this zero-momentum derivative, creating a discontinuity between the unshifted ($q=0$) and shifted ($\pm q$) response equations and a spurious $1/q^2$ divergence in $\boldsymbol{\sigma}^{\text{shape}}$. On 9-atom $\Gamma$ quartz (`25 Ha`, `cg_tol=1e-10`), tightening $q$ from `0.01` to `0.001 Bohr⁻¹` drove $\sigma^{\text{shape}}_{xx}$ from `-135.56` to `-14952.03 ppm` before the fix versus **`14.118` to `14.125 ppm`** after.

    **Recompute any earlier $\Gamma$-containing GIPAW results** for species carrying nonlocal $p$ projectors—tightening `cg_tol` alone cannot remove the bias, and multi-GPU rank agreement did not detect it. For $q < 0.005\ \text{Bohr}^{-1}$, LoupDFT now automatically accumulates shifted currents in FP64 to avoid amplifying FFT roundoff; always verify convergence in SCF and eigensolver tolerances when reducing $q$.

### GPU algorithm and communication design

1. **Fixed plane-wave sphere at $\mathbf{k}+\mathbf{q}$ (`PwBasis::Shifted`) and projected Newton solves (`nmr_eig`):** Shifted occupied states $u_{n,\mathbf{k}\pm\mathbf{q}}$ are solved on the exact same plane-wave sphere as $\mathbf{k}$ (preventing discrete basis jumps that corrupt the $O(q^{-2})$ susceptibility second difference), warm-started from $u_{\mathbf{k}} + q\,\partial u/\partial k$ (and a Newton–Schulz polar step $u(\mathbf{k}+q) - 2q\,\partial u/\partial k$ for $-q$). For single-$\mathbf{k}$ cells with mixed-precision warm starts, `nmr_eig=1` (the default) applies a projected Newton occupied-subspace correction per shift in the Ritz basis (Edelman, Arias & Smith, *SIAM J. Matrix Anal. Appl.* **20**, 303 (1998)), validates residuals against a fresh FP64 Hamiltonian application, and falls back automatically to `LobpcgMixed` (`nmr_eig=0`) if needed.
2. **Transverse shifted linear responses:** Nonzero shift passes ($\pm q\hat{\mathbf{e}}_i$) solve only the **two transverse** velocity directions required by Pickard & Mauri (*PRB* **63**, 245101, Eqs. 45, 52, 64–65), while the $q=0$ pass retains all three directions for the $f$-sum rule and shifted-pass warm starts.
3. **Projected mixed-precision Sternheimer PCG:** The batched linear system $Q^\dagger (H_{\mathbf{k}+\mathbf{q}} - \varepsilon_n S_{\mathbf{k}+\mathbf{q}}) Q\, y = -Q^\dagger v\, u_n$ uses a positive shifted kinetic preconditioner, applies the nonlocal part of $H - \varepsilon S$ in a single projector pass, and runs FP32 PCG corrections with FP64 outer residuals (cutting max CG iterations on 27-atom $\Gamma$ quartz from `34` to `17`). Once half of the transverse columns meet the residual target, the shifted solve finishes on a half-width FFT batch. Current accumulation uses FP32 FFTs for $q \ge 0.005\ \text{Bohr}^{-1}$ (`nmr_dual=1` runs on the wavefunctions' own grid for dual-grid US/PAW systems, agreeing within $3\times 10^{-4}$ ppm of the dense grid) and switches automatically to FP64 below $q = 0.005\ \text{Bohr}^{-1}$.
4. **Time reversal vs. irreducible crystal wedges:** On an inversion-closed full $\mathbf{k}$-mesh (`symmetry=False`), `time_reversal=True` halves the shifted passes from 7 to 4 (using conjugates of $+q$ at $-\mathbf{k}$). With `symmetry=True` (irreducible $\mathbf{k}$-wedge), all 7 passes run on the reduced $\mathbf{k}$-set and all macroscopic and per-atom tensors are symmetrized using the crystal point group and atom images.
5. **Shared host reconstruction tables & rank-local induced atomic fields:** All GPU ranks share a single host GIPAW species reconstruction (`table_cache=1` default caches the last reconstruction across repeat calls; `table_cache=0` rebuilds per call). Each GPU rank evaluates Biot–Savart locally on its partial current and sums only 9 doubles per atom (plus susceptibility and on-site scalars) across ranks, cutting the per-rank field reduction payload on 9-atom $\alpha$-quartz ($45^3$ grid) from `6,561,000 B` to `648 B`.

### Supported pseudopotentials and requirements

- **Norm-conserving UPF v2** containing `PP_GIPAW` (`PP_GIPAW_ORBITALS` and `PP_GIPAW_CORE_ORBITALS`, e.g., Troullier–Martins `*-tm-gipaw.UPF2` collected by `tools/collect_pseudos.sh`).
- **Ultrasoft UPF v2** with GIPAW reconstruction (e.g., `O.pbe-rrkjus-gipaw-dc.UPF2`), with projectors and radial integrals extending to $r_{c,\text{us}}$.
- **PAW UPF v2** with `paw_as_gipaw` (uses `PP_AEWFC`/`PP_PSWFC` out to `cutoff_r` together with `PP_GIPAW_CORE_ORBITALS`).
- **Hard requirements (`src/api/system_nmr.cu`):**
    - Converged SCF state on the same `System` (build with `nmr=1` so the device arena holds all $\mathbf{k}$-points in one pass).
    - Closed-shell **insulator**: `nspin=1`, even electron count, `nbands > nocc`, and $\min_{\mathbf{k}} \varepsilon_\text{LUMO} - \max_{\mathbf{k}} \varepsilon_\text{HOMO} > 10^{-3}\ E_h$.
    - **All $\mathbf{k}$-points resident on device** (`kwindows=0`). Real half-sphere $\Gamma$ wavefunctions (`real_gamma=1`, the default at $\Gamma$) are now expanded automatically once at the start of `s.nmr()` with the SCF's screened US/PAW couplings—setting `real_gamma=0` is no longer required.
    - **Unsupported operators in GIPAW:** No DFT+U (`hubbard`), no meta-GGA (`r2SCAN`), no real-space projectors (`rs_proj`), and no slab electrostatics (`coulomb_truncation="none"`, `dipole_correction=0`, `dipole_eamp=0.0`). Every species must carry GIPAW reconstruction data.

### Crystal GIPAW API usage

=== "Periodic crystal (α-quartz)"

    ```python
    import numpy as np
    from loupdft.system import System

    a = 4.6415377  # Bohr
    cell = a * np.array([
        [1.0, -1.7320581, 0.0],
        [1.0,  1.7320581, 0.0],
        [0.0,  0.0,       2.2],
    ])
    frac = np.array([
        [ 0.4701,  0.0000,  1/3], [ 0.0000,  0.4701,  2/3], [-0.4701, -0.4701,  0.0],
        [ 0.4139,  0.2674,  0.2144], [-0.2674,  0.1465,  0.5477333333], [-0.1465, -0.4139,  0.8810666667],
        [ 0.2674,  0.4139, -0.2144], [ 0.1465, -0.2674,  0.4522666667], [-0.4139, -0.1465,  0.1189333333],
    ])
    species = ["Si.pbe-tm-gipaw.UPF2", "O.pbe-tm-gipaw.UPF2"]
    atom_species = [0, 0, 0, 1, 1, 1, 1, 1, 1]

    with System(
        cell, species, atom_species, frac,
        ecut=25.0,                    # 50 Ry
        kmesh=(3, 3, 3),
        kshift=(1, 1, 1),
        symmetry=True,                # irreducible wedge (10 k-points)
        xc="pbe_qe",
        nbands=28,
        nmr=1,                        # size arena for single-pass GIPAW
    ) as s:
        s.scf(scf_etol=1e-12, scf_rtol=1e-10)
        res = s.nmr(q=0.01, projector="smooth", cg_tol=1e-7)

    print("Isotropic shielding (ppm):", np.round(res["iso"], 2))
    print("Si1 tensor (ppm):\n", np.round(res["total"][0], 2))
    print("Phase timings (s):", res["seconds"])
    print("Per-rank work:", res["work"])
    ```

=== "Box-isolated molecule (CH₄ at Γ)"

    ```python
    import numpy as np
    from loupdft.system import System

    L = 18.0  # Bohr cubic box
    d = 1.189341
    frac = np.array([
        [0, 0, 0], [d, d, d], [-d, -d, d], [-d, d, -d], [d, -d, -d]
    ]) / L

    with System(
        L * np.eye(3),
        ["C.pbe-tm-gipaw.UPF2", "H.pbe-tm-gipaw.UPF2"],
        [0, 1, 1, 1, 1],
        frac,
        ecut=25.0,
        kpts=[[0.0, 0.0, 0.0]],
        xc="pbe_qe",
        nbands=8,
        nmr=1,
        nmr_eig=1,                    # projected Newton shifted-subspace solver (default)
        # real_gamma=1 is now expanded automatically during s.nmr()
    ) as s:
        s.scf(scf_etol=1e-12, scf_rtol=1e-10)
        res = s.nmr(q=0.01)

    print("C, H iso (ppm):", res["iso"][:2])  # ~186.50, 31.14 ppm (matches QE-GIPAW to 0.01 ppm)
    ```

**`System` build options and `System.nmr()` parameters:**

| Parameter | Scope & default | Description |
| --- | --- | --- |
| `nmr` | `System(..., nmr=0)` | Set `nmr=1` to size the device arena for single-pass GIPAW response |
| `nmr_eig` | `System(..., nmr_eig=1)` | Single-$\mathbf{k}$ shifted occupied-subspace solver: `1` (default) runs projected Newton per shift on its owner rank with FP64 check and LOBPCG fallback; `0` forces `LobpcgMixed`; `2` shares the first Newton correction across ranks when `time_reversal=True`, $\ge 3$ ranks, and workspace allow |
| `table_cache` | `System(..., table_cache=1)` | Cache shared host GIPAW reconstruction tables across repeated `s.nmr()` calls (`0` rebuilds per call) |
| `q` | `s.nmr(q=0.01)` | Finite-difference wavevector step in $\text{Bohr}^{-1}$ (switches shifted currents to FP64 automatically when $q < 0.005$) |
| `projector` | `s.nmr(projector="smooth")` | GIPAW dual projector cutoff shape: `"smooth"` (cubic step from $r_c/1.5$ to $r_c$), `"step"`, or `"single"` (testing only) |
| `cg_tol` | `s.nmr(cg_tol=1e-7)` | Per-state Sternheimer PCG residual norm tolerance |
| `time_reversal` | `s.nmr(time_reversal=True)` | Halve shifted passes on inversion-closed full $\mathbf{k}$-meshes (ignored on irreducible symmetric wedges) |
| `eig_tol` | `s.nmr(eig_tol=0.0)` | Residual norm for shifted $\mathbf{k}+\mathbf{q}$ occupied states (`0.0` uses `1e-8`) |

**Returned dictionary keys from `System.nmr()`:**

- **Tensors and scalars:** `total`, `bare`, `para`, `dia`, `para_oo`, `para_lq` (each `(natoms, 3, 3)` in ppm, index order `[atom][b][a]`), `iso` (`(natoms,)` ppm), `core` (`(natoms,)` ppm), `shape` (`(3, 3)` ppm), `fsum`, `chi_pgv`, and `chi_vgv` (`(3, 3)` dimensionless Gaussian volume susceptibility).
- **Solver diagnostics & timings:** `cg_iterations`, `cg_residual`, `cg_rounds`, `eig_iterations`, `eig_residual`, `warm_start`, `k_chunk`, `time_reversal`, and `seconds` (`{"eig", "cg", "current", "other"}`, where `eig`/`cg`/`current` come from the rank with the longest pre-reduction span and `other` covers host setup and the final reduction).
- **Multi-GPU work accounting (`work`):** list of per-rank dicts in `s.gpu_layout["ranks"]` order, each containing:
    - `zero_rhs`: number of zero-shift velocity (and $\mathbf{L}_R Q_R$) columns solved on this rank
    - `shifted_k`: number of nonzero $(\mathbf{k}, \mathbf{q})$ shifted pairs assigned to this rank
    - `eig_rhs`: number of projected Newton eigen-correction columns handled on this rank
    - `eig_newton`: number of accepted Newton shifted subspace solves on this rank

### Validation against QE-GIPAW and single-GPU speed

Measured on `murphy` (RTX 4000 Ada 20 GB vs. same-host 18-core Xeon w5-2565X with MKL; every job alone; commits `a5ae3f8` / `b73f286`):

| System & pseudopotential | Cutoff (Ry) | Agreement vs. QE-GIPAW | QE-GIPAW best (18 cores, 2 pools) | LoupDFT wedge (SCF + NMR) | Speedup (NMR / total) |
| --- | --- | --- | --- | --- | --- |
| $\alpha$-quartz NC (`tm-gipaw`, 3×3×3 shifted) | 50 | $\le 0.07$ ppm all atoms; Si `440.22` vs `440.18`, O `223.48` vs `223.54` | `0.89 + 11.25 s` (QE 7.5) | `1.06 + 4.05 s` (`5.63 s` proc) | `2.8×` / `2.2×` |
| $\alpha$-quartz US (`tm` Si + `rrkjus` O, 3×3×3 shifted) | 40 / 400 | $\le 0.07$ ppm total (`bare`/`dia`/`para_oo` $\le 0.01$–$0.04$ ppm) | `1.15 + 10.20 s` (QE 7.5) | `1.46 + 4.60 s` (`6.7–7.1 s` proc) | `2.2×` / `1.6×` |
| $\alpha$-quartz PAW (PBE, 3×3×3 shifted) | 40 / 240 | $\le 0.05$ ppm per term, `0.04` ppm total | `1.98 + 10.93 s` (QE 7.6 build) | `1.72 + 5.37 s` (`7.7 s` proc) | `2.0×` / `1.7×` |
| $\text{CH}_4$ NC (18 Bohr cube, $\Gamma$) | 50 | $\le 0.01$ ppm every term (C `186.50` vs `186.51`, H `31.14`) | QE-GIPAW 7.5 reference | — | — |

### Multi-GPU crystal GIPAW scaling

Passing `gpus="0,1,..."` (or `ngpu=n`) to `System` scales both multi-$\mathbf{k}$ and single-$\mathbf{k}$ ($\Gamma$) GIPAW across GPUs in a single process via NCCL/RCCL (or peer copies for colocated testing):

- **Multi-$\mathbf{k}$ meshes:** Splits $\mathbf{k}$-points across ranks. On **4× A100-SXM4-40GB** (NCCL 2.30.7, 9-atom 64-$\mathbf{k}$ $\alpha$-quartz, `25 Ha`, $q = 0.01$, `d84c112`, response wall time excluding SCF), NMR scaled from **`3.572 s`** (1 GPU) to **`2.140 s`** (2 GPUs) and **`1.439 s`** (4 GPUs, **`2.48×`**; repeat response **`1.409 s`**).
- **Single-$\mathbf{k}$ ($\Gamma$) cells (band-split SCF + task-split NMR):** Automatically pauses the SCF's band row split, expands real $\Gamma$ wavefunctions once, distributes the independent zero-shift velocity and $\mathbf{L}_R Q_R$ columns across ranks (gathering once per outer refinement round), and assigns each nonzero shifted eigensolve plus its two transverse responses to its own GPU (3 shifts under `time_reversal=True`, 6 without). **Start with 3 GPUs for $\Gamma$-point GIPAW with time reversal**—a 4th GPU shares zero-shift columns but cannot add another independent shift.

Measured on **4× A100-SXM4-40GB** (NCCL, 27-atom $1\times 1\times 3$ $\Gamma$ quartz, `20 Ha`, 84 bands, $q = 0.01$, SCF `1e-10`/`1e-8`, `eig_tol=1e-8`, `cg_tol=1e-7`, `s.nmr()` repeat response excluding SCF; `PLAN.md` §§15.6–15.8):

| Solver stage (`27-atom Γ quartz`) | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `nmr_eig=0` (LOBPCG, baseline) | — | — | — | `219.1 ms` | `eig = 112.8 ms`, first call `321.7 ms` |
| `nmr_eig=1` (projected Newton, default) | `345.8 ms` | `230.9 ms` | `140.4 ms` | `131.8 ms` | `eig = 24.6 ms` (`1.64–1.74×` faster than LOBPCG) |
| `nmr_eig=2` (shared first Newton step) | — | — | — | `145.5 ms` | `eig = 30.0 ms` (slower than `nmr_eig=1` due to transfers) |
| + Projected CG & $\Gamma$ velocity fix (`ab9f261`/`3f7898a`) | `232.7 ms` | `153.0 ms` | `95.1 ms` | `94.9 ms` | Max CG iterations cut `34 → 17` (`1.72–1.75×` faster CG) |
| + Shifted Sternheimer batching (`314c55d`) | — | — | **`86.7 ms`** | **`85.2 ms`** | Independent FP64 shifted residual $\le 4.58\times 10^{-8}$ |

Across 82 NC, ultrasoft, and PAW A100 parity checks, multi-GPU and solver-path differences stayed within $|\Delta\sigma_\text{iso}| \le 0.00012$ ppm and $|\Delta\sigma_\text{total}| \le 0.00029$ ppm. Separately, sharing and factoring host GIPAW reconstruction tables cut CPU table-build time on Si + O NC (`25 Ha`) from `50.47 → 20.78 ms` (1 thread) and `22.95 → 5.79 ms` (4 threads), bitwise identical.

See [Multi-GPU & ROCm/HIP](multi-gpu-and-rocm.md) for the full multi-GPU execution model.

---

## Molecular GIAO NMR (`loupdft.molecular_nmr`)

### Gauge-including atomic orbital formulation on GPU

For both closed-shell (`NativeRKS` / `RKS` / `RHF` / `TenXC`) and collinear open-shell (`NativeUKS` / `UKS` / `UHF` / `TenXC`) molecules, `loupdft.molecular_nmr` implements London (gauge-including) atomic orbitals (Ditchfield 1974; Wolinski, Hinton & Pulay 1990),

$$
\chi_\mu(\mathbf{r}; \mathbf{B}) = \exp\!\Bigl(-\frac{i}{2}(\mathbf{B} \times \mathbf{R}_\mu)\cdot\mathbf{r}\Bigr)\,\chi_\mu(\mathbf{r}),
$$

guaranteeing strict gauge-origin invariance across isolated fragments, meta-GGAs, solvation cavities, polarizable environments, and fifth-rung correlated wavefunctions.

In `libcint`'s conventions, the first-order Hamiltonian and overlap are purely imaginary and antisymmetric; for each spin channel $\sigma$ (or closed-shell $D = 2 C_o C_o^T$), the imaginary parts are

$$
h^{(1)}_\sigma = -\frac{1}{2}\langle \mathbf{r}\times\mathbf{p}\rangle_\text{giao}
- \langle T\rangle_{ig} - \langle V_\text{nuc}\rangle_{ig} - \langle V_\text{ECP}\rangle_{ig}
+ V_{\text{env}}^{(1)}
+ V_{\text{xc},\sigma}^{(1)} + J^{(1)}[D] - \alpha_{\text{sr}} K^{(1)}[D_\sigma] - w_{\text{lr}} K_{\text{lr}}^{(1)}[D_\sigma],
\qquad
S^{(1)} = -\langle 1\rangle_{ig},
$$

where $V_{\text{env}}^{(1)}$ is the optional zeroth-order solvent/embedding GIAO reaction-field operator, $V_{\text{xc},\sigma}^{(1)}$ differentiates the London phase factors (plus Dobson current-density terms for `c-mGGA`), and $D_\sigma = D/2$ in the closed-shell case. Writing $C_\sigma^{(1)} = C_\sigma U_\sigma$, orthonormality fixes the occupied block $U_{\sigma,ij} = -\frac{1}{2} S^{(1)}_{ij}$, while the virtual–occupied block satisfies the coupled-perturbed Kohn–Sham (CP-KS / CPHF) equations. Because $D_\sigma^{(1)}$ is purely imaginary and antisymmetric, the Coulomb, local/GGA XC-kernel, and continuum/PE reaction-field linear responses vanish identically, leaving exact exchange (short-range + long-range) and, when enabled, the Dobson current-density kernel $\mathcal{K}_{\text{curr}}$:

$$
(\varepsilon_{\sigma,a} - \varepsilon_{\sigma,i}) U_{\sigma,ai}
- \bigl[C_{\sigma,v}^T (\alpha_{\text{sr}} K + w_{\text{lr}} K_{\text{lr}} + \mathcal{K}_{\text{curr}})[D_\sigma^{(1)}(U_\sigma)] C_{\sigma,o}\bigr]_{ai}
= -\bigl(h_{\sigma,ai}^{(1)} - \varepsilon_{\sigma,i} S^{(1)}_{ai}\bigr)
+ \bigl[C_{\sigma,v}^T (\alpha_{\text{sr}} K + w_{\text{lr}} K_{\text{lr}})[D_{\sigma,oo}^{(1)}] C_{\sigma,o}\bigr]_{ai}.
$$

- For pure LDA / GGA and uncoupled meta-GGA functionals ($\alpha_{\text{sr}} = w_{\text{lr}} = 0$, `current_response=False`), the equation is diagonal and requires **zero** CPHF iterations.
- For hybrids, range-separated hybrids, and `c-mGGA` functionals, the Hermitian positive-definite system is solved across all three field directions simultaneously by preconditioned conjugate gradients (`tol=1e-7` default for GKS, `1e-8` for correlated TenXC; override via `LOUPDFT_NMR_TOL`).
- Final orbital shielding tensors (in ppm, `sigma[atom][B][mu]` matching PySCF) combine diamagnetic and paramagnetic contractions with the total density $D = D_\alpha + D_\beta$ and $D^{(1)} = D_\alpha^{(1)} + D_\beta^{(1)}$:

    $$
    \boldsymbol{\sigma}_N^{\text{orb}} = \alpha^2 \cdot 10^6 \Bigl(\operatorname{Tr}\bigl[D\, h^{(1,1)}_N\bigr] + \operatorname{Tr}\bigl[D^{(1)}\, h^{(0,1)}_N\bigr]\Bigr).
    $$

### Native GPU execution, GPU CPHF, and nuclear projection

When `shielding(..., device="native")` or `giao_shielding(NativeRKS | NativeUKS | TenXC)` is used, **no GPU4PySCF import is needed**:

- **GIAO XC (`GtoGrid::vxc_giao` / `vxc_giao_uks`):** Covers all 12 XC kinds (LDA, GGA, meta-GGA `r2SCAN`, and range-separated `sr-PBE`/`HJS`/`r2SCAN*` for $\omega \ge 0$), factoring $(\mathbf{R}_\mu \times \mathbf{r})$ in FP64 with centroid-shifted angular terms so translated geometries maintain $<10^{-6}\text{ ppm}$ gauge invariance.
- **GIAO two-electron derivatives (`GtoDf::giao_jk` / `GtoLdf::giao_jk`):** Computes $(\mu\nu|P)$ and dipole integrals $(\mu\mathbf{r}\nu|P)$ in a single Rys pass (`coulomb_3c_r`), skips one-center shell pairs (`LOUPDFT_GIAO_SKIP_ONE_CENTER=1` default), supports spectrally compressed range-separated fits ($\omega > 0$, `compress > 0`), and uses the existing screened-pair map during Cartesian dipole transforms (skipping absent pairs and eliminating `37.1` / `45.7 GiB` of large magnetic clears on 4-GPU `Ala4` / `Ala8`). On multi-GPU NCCL runs, two-stripe reductions overlap occupied projections with raw-shell reductions when arena space permits. Contractions default to FP32 (`LOUPDFT_GIAO_F32=1`, moving caffeine shieldings by $\sim 3\times 10^{-5}$ ppm; set `=0` for FP64). When `k_method="cosx"`, SCF and CPHF exchange use COSX while `giao_jk` uses the chosen dense or local DF fit.
- **Projected occupied RHS & fast occupied overlap exchange:** On in-core closed-shell dense DF hybrids (`NativeRKS`, no current response or far-field RI shift), `(-J^(1) + hyb/2 K^(1)) C_o` and `V_xc^(1) C_o` are projected directly on GPU (`nao × nocc` host transfer rather than `nao × nao`), and the occupied overlap exchange `K[D_oo^(1)] C_o` is evaluated in FP64 directly from cached $B C_o$ whenever $3 N_\text{occ} \le N_\text{ao}$ (cutting 4-GPU `Ala4` occupied correction from `36` to `4 ms`). On $\ge 4$ GPUs, rank 0 overlaps Cholesky metric factorization with GPU core/field integrals (`S`, `H`, and their six field derivatives) on the remaining cards (`LOUPDFT_GTO_CORE_GIAO=0` disables). Retaining magnetic 3c integrals from the DF build is opt-in via `LOUPDFT_GTO_FUSE_GIAO=1` (**off by default**, as it adds $\sim 9.3\text{ GiB/GPU}$ on `Ala4` for minimal net speedup).
- **Device-resident GPU CPHF & fused GPU nuclear projection (`LOUPDFT_GTO_GPU_CPHF`):** For eligible in-core closed-shell dense DF hybrids (`NativeRKS`, complete occupied-first orbital basis, `!verbose`, `!use_current`), GPU CPHF keeps all three search directions, residuals, and response densities on device (`parts["timings"]["cphf_gpu"] == True`). It is **enabled by default** on multi-GPU runs and whenever single-GPU `mf.resident_scf` is active (`LOUPDFT_GTO_GPU_CPHF=0` forces host CG; `=1` requests device CG explicitly). GPU CPHF finishes directly into **GPU FP64 nuclear shielding projection** (`giao_nuclei` / `ldft_gto_cphf_nuclei`), which evaluates and contracts diamagnetic and paramagnetic nuclear integrals together across GPUs by nucleus range without materializing per-nucleus AO matrices—removing the `1.17 GB` host `int1e_prinvxp` cache on `Ala4` and dropping exposed `assemble` time on 4× A100 from `5.838 s` to `18.4 ms`.
- **TF32 CPHF predictor, FP64 residual replacement, and late tensor-core steps (`LOUPDFT_CPHF_TF32`, `LOUPDFT_CPHF_F32`):**
    - On NVIDIA Ampere+ GPUs (`sm >= 80`, `!cosx`, default **on** when FP32 CPHF is active and $N_\text{ao} \ge 512$; set `LOUPDFT_CPHF_TF32=0` to disable), device CPHF runs a TF32 predictor to `1e-4`.
    - On fast-FP64 GPUs (`fp64_ratio <= 4`, e.g., A100 / H100), the outer residual is recomputed once in exact **FP64** (`Ala4` / `Ala8` true FP64 relative residual improved from `6.62e-7` / `2.54e-7` to `1.54e-8` / `4.29e-9`), and once all three axis residuals drop within $10\times$ the target tolerance, late correction steps may use TF32 again (`07b3e36`: 4-GPU A100 CPHF + nuclei `0.225 → 0.172 s` on `Ala4`, `0.665 → 0.524 s` on `Ala8`; worst independent FP64 residual `1.59e-8` / `4.54e-9`).
    - On slow-FP64 GPUs (e.g., RTX 4000 Ada), `LOUPDFT_CPHF_F32` defaults to `1` for `tol >= 1e-9` (FP32 replacement) and `0` for `tol < 1e-9` (exact FP64 occupied RHS and outer residual). Setting `LOUPDFT_CPHF_F32=0` together with `LOUPDFT_CPHF_TF32=1` enables the TF32 predictor + FP64 replacement path explicitly on supported NVIDIA GPUs.
- **Linear-dependence safeguards:** Metric pseudo-inversion drops eigenvalues $\le 10^{-9}$, and `shielding()` automatically switches `auxbasis` to `"etb"` (`df.aug_etb`) with a warning whenever $\lambda_\min(S) < 10^{-7}$ (handling crowded/compressed geometries where GPU4PySCF 1.9.3 fails).

### Open-shell UKS GIAO, hyperfine coupling, and Curie pNMR

Open-shell radicals and paramagnetic complexes are supported end to end on `NativeUKS`, PySCF `UKS`/`UHF`, and open-shell `TenXC`:

- **Open-shell GIAO orbital shielding:** `giao_shielding(mf)` automatically detects unrestricted orbitals, forms spin-resolved $V_{\text{xc},\alpha/\beta}^{(1)}$ and $K^{(1)}[D_{\alpha/\beta}]$, solves the decoupled $\alpha$ and $\beta$ CP-KS systems (larger occupied space first to size the exchange cache), and contracts the total response density $D^{(1)} = D_\alpha^{(1)} + D_\beta^{(1)}$.
- **Hyperfine coupling (`hyperfine_coupling(mf, isotopes=None)`):** Computes non-relativistic / scalar-ECP isotropic Fermi-contact ($A_N^{\text{FC}}$) and exact traceless anisotropic spin-dipole ($A_N^{\text{SD}}$) hyperfine tensors from the spin density $D_s = D_\alpha - D_\beta$ and $S = (n_\alpha - n_\beta)/2$:

    $$
    A_N^{\text{FC}} = \frac{1}{2S}\frac{2\pi}{3} g_e g_N \frac{\alpha^2}{m_p/m_e}\,\rho_s(\mathbf{R}_N),
    \qquad
    A_{N,ij}^{\text{SD}} = \frac{1}{2S}\frac{1}{4} g_e g_N \frac{\alpha^2}{m_p/m_e}\,T_{N,ij},
    $$

    where $T_{N,ij}$ is evaluated analytically from exact 1e Gaussian integrals (`int1e_ipiprinv + int1e_iprinvip`, taking the traceless part so the $-4\pi\delta(\mathbf{r}_N)$ contact term cancels identically). Standard nuclear $g$-factors are built in via `NUCLEAR_G_FACTORS` / `NUCLEAR_G_ISOTOPES` (28 common NMR isotopes from `1H` to `195Pt`), with per-element or per-atom overrides such as `isotopes={"N": "15N", 0: -0.757516}`. Returns `rho_spin_at_nuc`, `T_sd`, `a_fc_au`, `a_sd_au`, `a_fc_mhz`, `a_sd_mhz`, `a_total_mhz`, `g_n`, and `spin`.
- **Paramagnetic Curie NMR (`pnmr_shielding(mf, temperature=298.15, g_tensor=None, isotopes=None, **giao_kwargs)`):** Implements the Kurland–McGarvey / Curie paramagnetic shielding tensor (Moon & Patchkovskii 2004; Pennanen & Vaara, *J. Chem. Phys.* **128**, 044115 (2008); Kaupp & Köhler, *Coord. Chem. Rev.* **253**, 2376 (2009)):

    $$
    \boldsymbol{\sigma}_N^{\text{total}}(T) = \boldsymbol{\sigma}_N^{\text{orb}} + \boldsymbol{\sigma}_N^{\text{FC}}(T) + \boldsymbol{\sigma}_N^{\text{SD}}(T),
    \qquad
    \boldsymbol{\sigma}_N^{\text{pNMR}}(T) = -\frac{\mu_B}{g_N \mu_N}\frac{S(S+1)}{3 k_B T}\,(\mathbf{g}\cdot\mathbf{A}_N)\times 10^6.
    $$

    Because $g_N$ and $m_p/m_e$ cancel identically in $(\mu_B / g_N \mu_N)\mathbf{A}_N$, the electronic shielding tensor is isotope-independent. By default `g_tensor` uses the isotropic free-electron factor $g_e = 2.00231930436256$ (giving zero isotropic pseudocontact trace `iso_sd`); pass a custom $3\times 3$ `g_tensor` (e.g., from experiment or a relativistic EPR calculation) to include $g$-anisotropy and isotropic pseudocontact shifts. Returns `sigma_orb`, `sigma_fc`, `sigma_sd`, `sigma_total`, `iso_orb`, `iso_fc`, `iso_sd`, `iso_total`, plus all hyperfine fields, `temperature`, and `g_tensor`.
- **High-level dispatch:** `shielding(..., spin=2S, temperature=T)` automatically selects `NativeUKS` when `spin != 0`, and returns `sigma_total` when `temperature` is provided.

### Meta-GGA and current-dependent GIAO NMR (`r2SCAN`, `c-r2SCAN0`)

On `device="native"`, `NativeRKS`, `NativeUKS`, and `giao_shielding` support both standard and current-dependent (`c-`) meta-GGAs:

- **Functionals:** `r2scan`, `c-r2scan`, `r2scan0`, `c-r2scan0`, `r2scan50`, `c-r2scan50`, plus `TenXC` GKS (`xc="c-tenxc"` / `"tenxc-gks"` / `"tenxc-nocurrent"`).
- **GPU kernels (`392c2c4`):** `GtoGrid::vxc_giao` and `vxc_giao_uks` evaluate exact physical kinetic-energy-density ($\tau_{\text{phys}}$) London-orbital derivatives across all 12 XC kinds and $\omega \ge 0$. For current-dependent functionals (`c-r2scan*`, `c-tenxc`), LoupDFT evaluates the Dobson (1993) / Maximoff–Scuseria (2004) / Bates–Furche (2012) / Holzer–Franzke (*J. Chem. Phys.* **157**, 204102 (2022)) paramagnetic current-density RHS and linear response kernel on GPU (`vxc_giao_current_rhs`, `vxc_giao_current_rhs_uks`, `vxc_current_kernel`) in $O(N_\text{grid} N_\text{occ})$ using cached per-point weights $w_g v_{\tau,g}/\rho_g$.
- **Control & multi-GPU:** `giao_shielding(..., current_response=None)` follows `mf.current_response` (`True` for `c-r2scan*` and `TenXC` GKS; `False` for `r2scan*`). Multi-GPU `c-r2scan0` GIAO is implemented in `GtoMgpu` (`vxc_giao_current_rhs` and `vxc_current_kernel`), matching single-GPU energies to `<1e-10 Ha` and shieldings to `<1e-7 ppm` (`tests/test_nmr_mgga_tenxc.py`).
- **Gauge-origin invariance ($+178.6\ \text{Bohr}$ shift):** $\text{H}_2\text{O}$/def2-SVP `r2SCAN` `2.1e-7 ppm`, `c-r2SCAN` `7.7e-7 ppm`; open-shell $\text{NO}_2^\bullet$/def2-SVP `r2SCAN` `8.6e-6 ppm`, `c-r2SCAN` `9.9e-6 ppm`.

### Solvated and embedded GIAO NMR

Implicit solvation and explicit/polarizable embedding work seamlessly across `NativeRKS`, `NativeUKS`, `TenXC` (both GKS and closed-shell correlated), and `shielding(..., device="native", solvent=..., embedding=...)`:

- **Supported environment models:** SwIG C-PCM / COSMO / IEF-PCM / SS(V)PE / SMD (`ImplicitSolvent`), $O(N)$ ddCOSMO / ddPCM, static bare or Gaussian-smeared charges with zero-cost Lagrange RI far-field (`c_ext_far`) and local Pauli walls (`Embedding`), Track 3B variational Thole polarizable embedding (`polarizabilities`, `mol_ids`), and Track 3A `MACE-POLAR-1-M/-L` coupling (`PolarMacePolarizer`).
- **Magnetic response physics:** Because a uniform magnetic field is odd under time reversal, the first-order electron density vanishes ($\rho^{(1,B)} \equiv 0$; Cammi 1998; Cammi, Mennucci & Tomasi 1999). Consequently, first-order apparent surface charges and induced dipoles vanish ($\partial_B q_{\text{ASC}} = 0$, $\partial_B \boldsymbol{\mu}_{\text{ind}} = \mathbf{0}$), and only the zeroth-order reaction-field GIAO 1e integral $V_{\text{env}}^{(1,B)}$ enters $h^{(1)}$. (For correlated `TenXC.v4-FULL`, the exact correlated relaxation $dV_{\text{env}}/dD$ and explicit GIAO $dV_{\text{env}}^{(1)}/dD$ are also included in the Z-vector equations.)
- **Gauge invariance:** $+178.6\ \text{Bohr}$ translation invariance is verified to `<1e-6 ppm` across all exact FP64 continuum and Thole PE models (and `<5e-3 ppm` with live FP32 SIMT `MACE-POLAR-1-M`).

For full setup instructions, solvent parameters, and MD-averaged liquid-phase chemical shifts (`SnapshotNMRPipeline`), see [Implicit Solvation, Polarizable Embedding & QM/MACE](solvation-and-qmml.md).

### Analytic GPU correlated GIAO-TenXC NMR and UKS pNMR

#### Native TenXC v11 and v10 { #native-tenxc-v10 }

Use `shielding(symbols, positions, xc="tenxc-v11", device="native")` for the two-level preset (GPU H-lean grid, FP32 3-center/GIAO/correlated stack, improved ¹H accuracy at `2.72×` the speed of default `v10/pcSseg-2` and slightly faster than default `PBE0/pcSseg-2` on RTX 4000 Ada), or `xc="tenxc-v10"` for uniform-basis shieldings and correlated energies. The two keywords select the model and backend independently: `xc="tenxc"` still means v4 and `device="gpu"` selects GPU4PySCF, **not** LoupDFT's native engine. Both presets use an uncompressed Coulomb fit on one GPU and require `spin=0`, an even electron count, no effective core potentials and no solvent or embedding.

[Run the water example](../tenxc.md#run-a-calculation) first. On `xc="tenxc-v10"`, `pcSseg-2` is the default; pass `fast=True` for near-PBE0 speed with relaxed shielding numerics, or `basis="pcSseg-3"` on **all** atoms for tight absolute O–H / N–H proton shieldings (see [Convergence and limits](../tenxc.md#convergence-and-limits)).

#### Mixed basis for protons { #mixed-basis-for-protons }

To explore the cost of improving **¹H only**, pass a list of basis names aligned with `symbols` and `positions`. There is no automatic selection or special mixed-basis name. For O, H, H the list is `["pcSseg-2", "pcSseg-3", "pcSseg-3"]`. For any atom order, build it from the element symbols:

```python
from loupdft.molecular_nmr import shielding

symbols = ["O", "H", "H"]
positions = [[0, 0, 0.11], [0, 0.76, -0.47], [0, -0.76, -0.47]]
basis = ["pcSseg-3" if s == "H" else "pcSseg-2" for s in symbols]
sigma, iso = shielding(symbols, positions, xc="tenxc-v10", device="native",
                        basis=basis, auxbasis="def2-universal-jkfit")
for i, symbol in enumerate(symbols):
    if symbol == "H":
        print(f"H at index {i}: {iso[i]:.4f} ppm")
```

Only **printing** is restricted to protons. The output contains every nucleus, including oxygen. The larger functions on hydrogen change the orbitals and magnetic response of the **whole molecule**. In the [eight-molecule diagnostic](../benchmarks.md#mixed-basis-diagnostic), sulfur in H₂S became less accurate and phosphorus in HCP remained problematic. Do not mix heavy-site entries from one calculation with proton entries from another as if they were a single tensor set. Use a uniform basis and check convergence when heavy sites matter.

For a prebuilt molecule, use [`TenXCV7.v10(mol)`](../tenxc.md#explicit-molecule-energy-and-residuals); it keeps the orbital basis you built. `probes=` replaces the nuclei as observation sites. See [API options and errors](../reference/api.md#tenxc-v10-options).

#### Other correlated molecular methods

The `TenXC` driver (LR-dRPA + SR-OS/SS-MP2 + frozen-core active relaxation; see [TenXC API](../reference/api.md#tenxc-functional)) uses the non-canonical symmetric-gauge complex Lagrangian formulation (Gauss, *J. Chem. Phys.* **99**, 3629 (1993); Loibl & Schütz, *J. Chem. Phys.* **137**, 084107 (2012); Burow, Bates, Furche & Eshuis, *J. Chem. Theory Comput.* **10**, 180 (2014); Stoychev, Auer & Neese, *J. Chem. Theory Comput.* **14**, 4756 (2018)).

#### Native GPU correlated GIAO-TenXC v7.1 (`loupdft.tenxc_v7_nmr`)

Invoke via `TenXCV7.v7_1(mol).giao_shielding()` (or `TenXCV7.v7_1_tm(mol).giao_shielding()` for small-gap 3d-TM complexes):

- **Zero 4-index tensors ($O(N^3)$ MR-OS-MP2 response + GPU Iso-PGG Dyson response):** Native CUDA kernels in `src/operators/gto_v7_nmr.cu` (`ldft_gto_v7_mr_os_mp2_nmr_response`, `ldft_gto_v7_dyson_iso_pgg_nmr_response`, `ldft_gto_v7_mr_os_ring_nmr_response`) match the exact 4-point finite-field oracle to `< 1.3e-6 ppm` (`HF 19F`), `< 2e-5 ppm` gauge invariance (`+100 Bohr`), and `< 1e-9 ppm` parity against the independent `loup_parquet_nmr` prototype (`tests/test_tenxc_v7_nmr.py`).
- **Benchmark accuracy & speed (`pcSseg-2` vs. `GIAO-CCSD(T)` & gas-phase experiment):** **`TenXC v8`** achieves **`4.67 ppm` Heavy MAE / `0.126 ppm` `¹H` MAE** across Main-16 in **`43.5 s`** (`168×` faster than `GIAO-CCSD(T)` and beating `GIAO-CCSD` `5.71 ppm`), **`4.48 ppm` `¹³C` / `16.65 ppm` `¹⁵N`** across 5 gas-phase experimental hetero-aromatic rings (`2.4×` better than `PBE0`), **`137.9 s`** on `Caffeine/pcSseg-1` (`sm_89`; `159.3 s` `sm_86`), and **`226.2 s`** on `Cr(CO)6/pcSseg-2` (`sm_89`). See [v8 timing and memory tables](../benchmarks.md#tenxc-v8-v72-speed-vram-improvements-molecular-periodic).

#### Closed-shell correlated GIAO-TenXC v4/v6 (`loupdft.tenxc_nmr`)

Invoke via `tx.giao_shielding(correlated=True)`, `giao_shielding_correlated(tx, ...)`, or `shielding(..., xc="tenxc" | "tenxc-full", device="native")`:

- **Benchmark accuracy (`pcSseg-2` vs. `GIAO-CCSD(T)`, 17 heavy nuclei across 12 molecules, commit `1ecdb91`):**

| Method | MAE vs. `GIAO-CCSD(T)` (ppm) | RMSE vs. `GIAO-CCSD(T)` (ppm) |
| --- | ---: | ---: |
| **`TenXC.v4-FULL` (analytic correlated)** | **`4.67`** | **`6.20`** |
| `GIAO-CCSD` | `5.07` | `8.29` |
| `GIAO-MP2` | `15.78` | `26.60` |
| `PBE0` | `38.33` | `51.55` |

- **Native GPU response kernels (`f0ab5a2`, `LOUPDFT_NMR_GPU_CORR=1` default; set `=0` for CPU NumPy reference):**
    - `src/operators/gto_rpa_nmr.cu`: native CUDA/HIP `drpa_nmr_response` (eliminating 11/28 $P\times P\times OV$ products per frequency with GPU SPD Cholesky inverse `cholesky_upper_inv_real`) and memory-bounded in-core / 6-buffer / 4-buffer tiled `mp2_nmr_response`. On weak-FP64 CUDA 13+ GPUs, scoped cuBLAS 53-bit FP64 emulation accelerates the response GEMMs (`LOUPDFT_NMR_EMU=0` forces Ozaki-I / native FP64 fallback).
    - `GtoDf::giao_k_mat`: single-pass exact FP64 GIAO exchange for general symmetric AO matrices.
    - `GtoDf::gamma_lagrangian_nmr`: AO-contracted 3-index Lagrangian (1 $B$ unpack + 1 `coulomb_3c_r` pass), avoiding explicit $O(N_\text{aux} N_v^2)$ $B_{P,ab}$ tensors.
    - `GtoGrid::fxc_set_ref` / `fxc_apply` / `fxc_giao`: fused single-pass central-FD $f_\text{xc}$ and $dV_\text{xc}^{(1)}/dD$ operators reusing cached reference densities and `phi_cache_`, with right-projected $O(N_\text{ao} N_\text{occ} N_\text{grid})$ mode and outer-FP64 mixed-precision real Z-vector refinement under `LOUPDFT_CPHF_F32=1`.
    - `GtoDf::giao_nuclei`: GPU FP64 nuclear shielding contraction for both GKS and correlated densities.
    - Every GPU kernel matches its CPU reference to `<1e-11` (`tests/test_nmr_cuda_accel.py`), with $+178\ \text{Bohr}$ gauge invariance `<2e-5 ppm`.
- **Analytic $\kappa$-regularized SR-MP2 (`f85d71e`):** For small-gap 3d transition-metal complexes, `TenXC.v4(..., kappa=1.45)` (or `giao_shielding_correlated(tx, kappa_mp2=1.45)`) evaluates the exact Lee–Head-Gordon (*J. Chem. Theory Comput.* **14**, 5203 (2018)) 3-term exponential identity using HOMO–LUMO midpoint-shifted 3-index factorization and exact Daleckii–Krein 1st/2nd divided-difference matrix-exponential derivatives, delegating the inner contractions to GPU `mp2_nmr_response` (verified `<1e-3 ppm` vs. complex finite-field oracle in `tests/test_nmr_kappa_solv.py`).
- **Solvated and embedded correlated GIAO-TenXC (`f85d71e`):** Full reaction-field coupling enters Step 1 (`giao_h1`, `c_ext_far`), Step 3 real Z-vector (exact normalized affine $dV_{\text{env}}/dD$ for SwIG PCM/SMD, ddCOSMO/ddPCM, and Thole PE; central FD for nonlinear Track 3A polarizers), and Step 4 explicit GIAO $dV_{\text{env}}^{(1)}/dD$ for exact gauge invariance (`<2e-5 ppm`), restoring the cached environment state to `dm0` on exit. Verified `<1e-3 ppm` vs. complex finite-field oracles and enabled by default in `shielding(..., xc="tenxc", solvent=..., embedding=...)`.
- **Defaults:** `tol=1e-8` (`LOUPDFT_NMR_TOL`), `current_response=False` (post-SCF LR-dRPA + SR-MP2 supplies the many-body orbital current response; use `correlated=False` for `c-TenXC-GKS` with Dobson current response).

#### Open-shell UKS correlated GIAO, hyperfine, and Curie pNMR (`loupdft.tenxc_nmr_uks`)

Open-shell unrestricted `TenXC` exposes four correlated response entry points (and matching `TenXC` methods, commit `69f793a` + GPU hooks `620f458`):

- `correlated_rdm1_uks(tx, ...)` — exact spin-coupled UKS relaxed correlated 1-RDM correction `(dm_corr_a, dm_corr_b)`
- `correlated_hyperfine_coupling(tx, isotopes=None, ...)` / `tx.hyperfine_coupling(correlated=True)` — relaxed correlated Fermi-contact and spin-dipole hyperfine tensors (Neese, *J. Chem. Phys.* **118**, 3939 (2003); Kossmann & Neese, *J. Chem. Theory Comput.* **6**, 2325 (2010))
- `giao_shielding_correlated_uks(tx, ...)` / `tx.giao_shielding(correlated=True)` — exact UKS correlated GIAO orbital shielding
- `pnmr_shielding_correlated(tx, temperature=298.15, ...)` / `tx.pnmr_shielding(correlated=True)` — total correlated Curie pNMR (`sigma_orb + sigma_fc + sigma_sd`), reusing the relaxed correlated 1-RDM from the GIAO solve at zero duplicate Z-vector cost

Reuses GPU `_k_sym`, `_k_anti`, `_giao_k_sym`, `gamma_lagrangian_nmr`, and `giao_nuclei`. Verified on RTX A4000 (`tests/test_tenxc_nmr_uks.py`): closed-shell UKS==RKS parity `<1e-6 ppm` (CO), complex finite-field GIAO oracle `<1e-3 ppm` ($\text{CN}^\bullet$), real finite-field hyperfine oracle `<1e-4 MHz` ($\text{BeH}^\bullet$, $\text{CN}^\bullet$), $+178\ \text{Bohr}$ gauge invariance `<2e-5 ppm` ($\text{NO}_2^\bullet$ `spin=1`, $\text{O}_2$ `spin=2`), and exact $1/T$ Curie scaling.

#### Native orbital probes and experimental response models

For a point or Gaussian probe use `MagneticProbes(centres, zeta=...)` from `loupdft.tenxc_v9_magnetic`. Centres are in **bohr** in the input frame, even when molecular positions are in Å. Set `zeta=0` for a point or use positive exponents in bohr⁻². Probes replace the observation sites without moving the atoms.

For native closed-shell PBE0 only in this example, `loop=LoopConfig(strength=1.0, radii=(0.6, 1.2), cutoff=5.0)` from `loupdft.tenxc_v9_loops` modifies the response equations, not the zero-field SCF. The radii and cutoff are in bohr. It requires in-core hybrid device CPHF and complete occupied-first orbitals. `magnetic=MagneticModel(p=1.5, q=0.3, compensated={"current": 0.01})` from `loupdft.tenxc_v9_magnetic` instead uses the resulting total response. These parameters are illustrative. With `giao_shielding(mf, magnetic=model, return_parts=True)` inspect `parts["magnetic"]` for the base, correction and design. Neither option applies to v10. See [reproducibility instructions](../verification.md#ns372-reproduction).

### Supported functionals, bases, and backends

| Backend (`device=`) | Supported functionals & spin | Basis sets, ECPs & environment | Two-electron GIAO (`giao_2e`) |
| --- | --- | --- | --- |
| `"native"` · [TenXC v11 / v10](../tenxc.md#run-a-calculation) | `xc="tenxc-v11"` (two-level) or `xc="tenxc-v10"` (uniform, optional `fast=True`); closed-shell, single GPU | Fixed two-level basis on v11; `pcSseg-2` default / `pcSseg-3` opt-in on v10; all-electron, vacuum only | Full correlated RI response with `def2-universal-jkfit` by default |
| `"native"` (recommended) | `hf`, `lda`, `pbe`, `pbe0`; meta-GGAs (`r2scan`, `c-r2scan`, `r2scan0`, `c-r2scan0`, `r2scan50`, `c-r2scan50`); `TenXC.v4` (`tenxc`, `tenxc-full`, `tenxc-gks`, `c-tenxc`, `tenxc-nocurrent`); closed-shell (`NativeRKS`) & open-shell (`NativeUKS`) + hyperfine / Curie pNMR | PySCF library or `basis_set_exchange` (e.g., `pcSseg-2`), scalar ECPs (`ECPscalar_ignuc`), requires auxiliary basis (`def2-universal-jkfit`, `"etb"`, etc.); full `solvent=` & `embedding=` hooks | GPU dense or local DF (`GtoDf::giao_jk` / `GtoLdf::giao_jk`, including compressed RSH $\omega > 0$), or CPU `"exact"` |
| `"gpu"` (GPU4PySCF) | Closed-shell & open-shell UKS: HF, LDA, GGA, global hybrids ($\omega = 0$, no meta-GGAs) | PySCF / `basis_set_exchange`, scalar ECPs, vacuum only | `"df"` (GPU raised-basis 3c) or `"exact"` (CPU libcint 4c) |
| `"cpu"` (PySCF) | Closed-shell & open-shell UKS: HF, LDA, GGA, global hybrids ($\omega = 0$, no meta-GGAs) | PySCF / `basis_set_exchange`, scalar ECPs, vacuum only | `"df"` (default for DF mean fields) or `"exact"` |

### Molecular GIAO API usage

=== "One-call shielding"

    ```python
    from loupdft.molecular_nmr import shielding

    # Equivalent to ORCA: "! PBE0 pcSseg-2 NMR"
    symbols = ["O", "H", "H"]
    positions = [
        [0.0,  0.0,   0.12],
        [0.0,  0.76, -0.47],
        [0.0, -0.76, -0.47],
    ]  # Angstrom

    sigma, iso, mf = shielding(
        symbols,
        positions,
        xc="pbe0",
        basis="pcSseg-2",
        auxbasis="def2-universal-jkfit",
        grid_level=3,
        device="native",
        return_mf=True,
        # Optional NativeRKS overrides (e.g. multi-GPU, local DF, COSX, strict single_switch=None):
        scf_options={"verbose": False},
    )
    for sym, val in zip(symbols, iso):
        print(f"{sym}: {val:8.3f} ppm")
    ```

=== "Low-level giao_shielding"

    ```python
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS
    from loupdft.molecular_nmr import giao_shielding

    mol = gto.M(
        atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47",
        basis="cc-pvtz",
        unit="Angstrom",
        verbose=0,
    )
    mf = NativeRKS(
        mol, xc="pbe0", auxbasis="cc-pvtz-jkfit",
        grid_level=3, coarse_grid_level=0, coarse_switch=1e-2,
        single_switch=1e-4, conv_tol=1e-10, conv_tol_grad=1e-7,
    )
    mf.kernel()

    sigma, parts = giao_shielding(mf, tol=1e-7, return_parts=True)
    print("GPU CPHF used: ", parts["timings"]["cphf_gpu"])
    print("Dia iso (ppm): ", parts["dia"].trace(axis1=1, axis2=2) / 3)
    print("Para iso (ppm):", parts["para"].trace(axis1=1, axis2=2) / 3)
    print("Timings (s):   ", parts["timings"])
    ```

=== "Open-shell UKS & Curie pNMR"

    ```python
    from pyscf import gto
    from loupdft.gto_scf import NativeUKS
    from loupdft.molecular_nmr import hyperfine_coupling, pnmr_shielding, shielding

    # Low-level UKS hyperfine + Curie pNMR (NO2 radical, S = 1/2)
    mol = gto.M(
        atom="N 0 0 0; O 0 1.099 0.466; O 0 -1.099 0.466",
        basis="def2-tzvp", spin=1, unit="Angstrom", verbose=0,
    )
    mf = NativeUKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3)
    mf.kernel()

    hf = hyperfine_coupling(mf, isotopes={"N": "15N"})
    print("15N A_FC (MHz):", hf["a_fc_mhz"][0])

    pnmr = pnmr_shielding(mf, temperature=298.15, isotopes={"N": "15N"})
    print("iso_orb / iso_fc / iso_total (ppm):",
          pnmr["iso_orb"], pnmr["iso_fc"], pnmr["iso_total"])

    # Or one-call Curie pNMR via shielding()
    sigma_tot, iso_tot = shielding(
        ["N", "O", "O"], [[0, 0, 0], [0, 1.099, 0.466], [0, -1.099, 0.466]],
        xc="pbe0", basis="def2-tzvp", spin=1, device="native", temperature=298.15,
    )
    ```

=== "Meta-GGA (c-r2SCAN0) & Solvated GIAO"

    ```python
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS
    from loupdft.molecular_nmr import giao_shielding, shielding
    from loupdft.solvation import ImplicitSolvent

    # 1. Current-dependent meta-GGA (c-r2SCAN0) in SMD water
    mol = gto.M(
        atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47",
        basis="def2-tzvp", unit="Angstrom", verbose=0,
    )
    solv = ImplicitSolvent(method="smd", solvent="water")
    mf = NativeRKS(mol, xc="c-r2scan0", auxbasis="def2-universal-jkfit",
                   grid_level=3, solvent=solv)
    mf.kernel()
    sigma = giao_shielding(mf)  # current_response=True automatically for c-r2scan0

    # 2. One-call solvated c-r2SCAN0 shielding (vacuum c-r2SCAN0 also supports multi-GPU via scf_options={"gpus": "0,1"})
    sigma2, iso2 = shielding(
        ["O", "H", "H"], [[0, 0, 0.12], [0, 0.76, -0.47], [0, -0.76, -0.47]],
        xc="c-r2scan0", basis="pcSseg-2", device="native",
        solvent=ImplicitSolvent(method="smd", solvent="water"),
    )
    ```

=== "Correlated GIAO-TenXC NMR"

    ```python
    from pyscf import gto
    from loupdft.tenxc import TenXC
    from loupdft.solvation import ImplicitSolvent

    # 1. Closed-shell TenXC.v4-FULL in C-PCM water (optional kappa=1.45 for small-gap 3d-TM complexes)
    mol = gto.M(atom="C 0 0 0; O 0 0 1.128", basis="def2-tzvp", unit="Angstrom", verbose=0)
    solv = ImplicitSolvent(method="cpcm", solvent="water")
    tx = TenXC.v4(mol, solvent=solv, grid_level=3)
    tx.kernel()
    sigma, parts = tx.giao_shielding(correlated=True, return_parts=True)
    print("GKS iso:", parts["gks"].trace(axis1=1, axis2=2) / 3)
    print("Total correlated iso:", sigma.trace(axis1=1, axis2=2) / 3)

    # 2. Open-shell UKS correlated hyperfine & Curie pNMR (vacuum)
    rad = gto.M(atom="C 0 0 0; N 0 0 1.172", basis="def2-svp", spin=1, unit="Angstrom", verbose=0)
    tx_u = TenXC.v4(rad, grid_level=3)
    tx_u.kernel()
    pnmr = tx_u.pnmr_shielding(temperature=298.15, correlated=True)
    print("Correlated 13C/14N iso_total (ppm):", pnmr["iso_total"])
    ```

=== "Multi-GPU or Opt + NMR"

    ```python
    from loupdft.molecular_nmr import shielding
    from loupdft.molecular_opt import optimize_shielding

    symbols = ["O", "H", "H"]
    positions = [[0.0, 0.0, 0.12], [0.0, 0.80, -0.45], [0.0, -0.74, -0.49]]

    # 1. Relax geometry on native DF-RKS, then compute GIAO shieldings
    opt_res, sigma, iso = optimize_shielding(
        symbols, positions, xc="pbe0", basis="pcSseg-2", fmax=0.01
    )

    # 2. Multi-GPU molecular GIAO NMR (pass single_switch=None for strict <1e-10 Ha large-basis energy parity)
    sigma_mgpu, iso_mgpu = shielding(
        symbols, opt_res.positions, xc="pbe0", basis="pcSseg-3",
        device="native", scf_options={"gpus": "0,1", "single_switch": None},
    )
    ```

---

## Performance and accuracy summary

### Molecular GIAO validation

| System & level | Reference oracle | Measured agreement | Provenance |
| --- | --- | --- | --- |
| $\text{H}_2\text{O}$, cc-pVDZ (PBE0, PBE) | `pyscf.prop.nmr` (PySCF 2.15.1) | `3e-6 ppm` (`2e-6 ppm` on `pcSseg-1`/`pcSseg-2`) | `tests/test_molecular_nmr.py` |
| $\text{HI}$, def2-SVP (iodine scalar ECP, PBE0) | `pyscf.prop.nmr` | `4e-7 ppm` (`31.4471` / `460.0935 ppm`) | `tests/test_molecular_nmr.py` |
| $\text{CH}_3\text{OH}$, cc-pVTZ (PBE0) | Exact 4c libcint (`giao_2e="exact"`) | `0.013 ppm` (`giao_2e="df"`) | `PLAN.md` §12 |
| $\text{H}_2\text{O}$, cc-pVTZ (PBE0 / PBE / HF) | PySCF DF-RKS + `giao_shielding` | `4e-5` / `6e-5` / `1.1e-4 ppm` (`device="native"`) | `PLAN.md` §14, `tests/test_gto_integrals.py` |
| Alanine (MMFF, 314 AOs), PBE0/`pcSseg-2` | Exact CPU PySCF / GPU4PySCF DF | `0.018 ppm` vs. exact CPU; `7e-4 ppm` native vs. GPU4PySCF DF | `PLAN.md` §§12, 14 |
| `alanine_32` (compressed ORCA test geometry, 314 AOs, 28 linearly dependent functions), PBE0/`pcSseg-2` | ORCA `! PBE0 pcSseg-2 TightSCF NMR` (32 ranks, 16 min 12 s total / 21 s NMR) & exact PySCF | Exact PySCF CPU vs. GPU4PySCF: `0.005 ppm` (`0.3–5.6 ppm` from ORCA due to SCF energy difference `69.7228` vs. `69.5847 Eh` under severe linear dependence); LoupDFT auto-`"etb"`: `19 s`, `0.89 ppm` from exact PySCF (grid 3) | `PLAN.md` §12 |
| Caffeine (644 AOs) & `Ala4` (1064 AOs), PBE0/`pcSseg-2` | Native dense DF (FP64) | Memory modes (`direct`): $\le 1\times 10^{-4}$ / $\le 3\times 10^{-4}$ ppm; Local DF: $\le 0.031$ / $\le 0.042$ ppm; Alanine tuned COSX / local+COSX: `0.00761` / `0.00757 ppm` | `PLAN.md` §14 |
| Meta-GGA & Dobson current (`r2SCAN`, `c-r2SCAN`, `c-r2SCAN0`, multi-GPU) | $+178.6\ \text{Bohr}$ gauge shift & single-GPU parity | $\text{H}_2\text{O}$ `2.1e-7` / `7.7e-7 ppm`; $\text{NO}_2^\bullet$ `8.6e-6` / `9.9e-6 ppm`; multi-GPU `c-r2SCAN0` `<1e-7 ppm` | `tests/test_nmr_mgga_tenxc.py` |
| Open-shell UKS GIAO, hyperfine & Curie pNMR | PySCF UKS, finite-field spin density, exact $1/T$ | Closed-shell UKS==RKS parity, $+178\ \text{Bohr}$ gauge invariance, analytical $A_{\text{FC}}$/$A_{\text{SD}}$ & Curie scaling | `tests/test_uks_pnmr.py` |
| Solvated & embedded GIAO (C-PCM / IEF-PCM / SMD / ddCOSMO / Thole PE / `MACE-POLAR-1-M`) | $+178.6\ \text{Bohr}$ gauge shift & complex FF oracles | `<1e-6 ppm` FP64 gauge invariance (`<5e-3 ppm` live FP32 SIMT `MACE-POLAR-1-M`); correlated solvated/PE `<1e-3 ppm` vs. complex FF | `tests/test_solvation_ext1e.py`, `tests/test_qmml_integration.py`, `tests/test_nmr_kappa_solv.py` |
| `TenXC.v4-FULL` (17 heavy nuclei, 12 molecules, `pcSseg-2`), $\kappa$-SR-MP2 & GPU response kernels | `GIAO-CCSD(T)`, complex FF (`kappa=1.45`), CPU NumPy reference | **`4.67 ppm` MAE / `6.20 ppm` RMSE** vs. `GIAO-CCSD(T)`; GPU kernels `<1e-11`; $\kappa$-SR-MP2 `<1e-3 ppm` vs. complex FF | `tests/test_nmr_cuda_accel.py`, `tests/test_nmr_kappa_solv.py` |
| Open-shell UKS correlated `TenXC` (CO, $\text{CN}^\bullet$, $\text{BeH}^\bullet$, $\text{NO}_2^\bullet$, $\text{O}_2$) | RKS parity, complex FF GIAO, real FF hyperfine | UKS==RKS `<1e-6 ppm`; complex FF GIAO `<1e-3 ppm`; real FF hyperfine `<1e-4 MHz`; gauge invariance `<2e-5 ppm` | `tests/test_tenxc_nmr_uks.py` |

### Multi-GPU A100 80 GB molecular GIAO scaling (PBE0)

Measured on **4× A100-SXM4-80GB** with NCCL (`PBE0`, `def2-universal-jkfit`, grids `0 → 3`, SCF `1e-10 Ha` / `1e-7`, CPHF `1e-7`, fresh fit + grids + SCF + GIAO tensors per run, commits `c081173` / `faca54a`; `PLAN.md` §15.45):

| Molecule / basis | Atoms | AO / aux | 1 GPU | 2 GPUs | 4 GPUs | Notes & peak NVML memory per card |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Ala4` / `pcSseg-2` | 43 | 1064 / 1989 | `3.670 s` | `1.997 s` | **`1.102 s`** (`1.070 s` at `faca54a`) | `3.33×` end-to-end (`3.89×` CPHF+nuclei) |
| `Ala8` / `pcSseg-1` | 83 | 907 / 3865 | `7.822 s` | `4.104 s` | **`2.167 s`** (`2.114 s` at `faca54a`) | `3.61×` end-to-end (`3.94×` CPHF+nuclei) |
| `Ala4` / `pcSseg-3` | 43 | 2238 / 1989 | `19.525 s` (`49.42 GiB`) | `10.083 s` (`41.13 GiB`) | **`5.316 s`** (`22.92 GiB`) | Resident B + SCF + CPHF on device; `20.798 / 10.114 / 7.351 s` with `single_switch=None` (`1.19e-11 Ha` energy parity) |
| `Ala8` / `pcSseg-2` | 83 | 2064 / 3865 | Host work planned (`84.83 GiB` resident) | `15.402 s` (`61.13 GiB`) | **`7.860 s`** (`36.00 GiB`) | Two- vs. four-card parity `1.28e-11 Ha`, `0.00032 ppm` iso |

- **Capacity boundary (`Ala8` / `pcSseg-3`, 4338 AOs):** Refused cleanly at planning on 4× 80 GB (`110.25 GiB/rank` requested vs. `70.73 GiB` available after reserves).
- **Strict large-basis energy parity:** On `Ala4 / pcSseg-3`, incremental FP32 SCF met the `0.001 ppm` isotropic and `0.002 ppm` tensor checks across card counts, while differing by `2.05e-10 Ha` in total energy across GPU counts. Pass `scf_options={"single_switch": None}` when strict `<1e-10 Ha` cross-rank energy parity is required (`1.19e-11 Ha`, `<0.00039 ppm` tensor difference).

### Single-GPU workstation wall times (PBE0 / `pcSseg-2` / `def2-universal-jkfit`, grid 3)

Historical single-card comparisons against CPU PySCF and GPU4PySCF on workstation GPUs (`PLAN.md` §§12, 14):

| Molecule ($N_\text{atom}$, $N_\text{ao}$) | Hardware & commit | Baseline | LoupDFT `shielding(device="native")` | Breakdown / notes |
| --- | --- | --- | --- | --- |
| Alanine (13, 314) | `murphy` RTX 4000 Ada `sm_89`, `fdcfa09` | CPU PySCF exact (18 thr): `62 s` (`25+37`); GPU4PySCF exact: `95 s`; GPU4PySCF DF: `8.79 s` | **`2.80 s`** | `3.1×` faster than GPU4PySCF DF, `22×` faster than 18-core exact PySCF |
| Caffeine (24, 644) | `murphy` RTX 4000 Ada `sm_89`, `fdcfa09` | GPU4PySCF DF: OOM in `jk_giao_df` | **`17.3 s`** | DF build `2.3`, SCF `6.9`, GIAO J/K `4.1` (3c `2.4`), CPHF `1.7`, GIAO XC `0.56 s` |
| Caffeine (24, 644) | `coraline` RTX A4000 `sm_86`, `885ecd9` | `direct`: `108.87 s` | **`10.88 s`** (auto) / `11.28 s` (`work_host`) | One-center GIAO skip enabled |
| `Ala4` (43, 1064) | `murphy` RTX 4000 Ada `sm_89`, `fdcfa09` | GPU4PySCF DF: OOM | **`~60 s`** | DF build `8.8`, SCF `22.6`, GIAO J/K `15.8` (3c `8.0 s`) |
| `Ala4` (43, 1064) | `coraline` RTX A4000 `sm_86`, `885ecd9` | `direct`: `450.36 s` | **`43.10 s`** (auto, `work_host`) / `52.06 s` (split $B$, `7.55 GiB` arena) | Fits 16 GB card via packed $B$ + pinned-host work / split $B$ |

---

## Known limitations

- **Crystal GIPAW (`System.nmr()`):** Requires a closed-shell insulator (`nspin=1`, band gap $> 1\text{ mHa}$ at every $\mathbf{k}$-point; no metallic Knight shifts), refuses DFT+U, meta-GGA, real-space projectors (`rs_proj`), and slab electrostatics (`dipole_correction`, `dipole_eamp`, `coulomb_truncation="2d"`), and does not implement continuum solvation in the plane-wave engine.
- **No 2-component spin-orbit coupling, ab initio $\Delta\mathbf{g}$, ZFS, $J$-coupling, or EFG tensors:** Scalar ECPs (molecular GIAO) and scalar-relativistic UPFs (crystal GIPAW) are supported, and `pnmr_shielding` accepts a user-supplied $3\times 3$ `g_tensor`, but 2-component spin-orbit heavy-atom NMR shifts, ab initio $\Delta\mathbf{g}$ / zero-field-splitting (ZFS) tensors beyond the Curie regime, indirect spin–spin ($J$) couplings, and electric-field-gradient (EFG) tensors are not implemented.
- **ROKS & open-shell correlated TenXC boundaries:** `giao_shielding` requires closed-shell (`RKS`) or unrestricted (`NativeUKS` / `UKS`) orbitals (`ROKS` is refused). Open-shell correlated UKS `TenXC` (`loupdft.tenxc_nmr_uks`) currently requires `a_lr_scf == 1.0`, `a_sr == a_sr_scf`, `xring="none"`, `kappa=0.0`, `vv10_scale=0.0`, `current_response=False`, and vacuum (no `solvent`/`embedding` yet; use `correlated=False` for solvated/embedded open-shell `TenXC-GKS`, or closed-shell `TenXC.v4-FULL` for solvated/embedded and $\kappa$-regularized correlated NMR).
- **PySCF / GPU4PySCF backend scope:** Meta-GGAs, range-separated hybrids ($\omega \ne 0$), `TenXC`, and `solvent=` / `embedding=` hooks in `loupdft.molecular_nmr` require `device="native"`.
- **GPU CPHF eligibility:** Device-resident CPHF (`LOUPDFT_GTO_GPU_CPHF`) targets closed-shell in-core dense DF hybrids (`NativeRKS`, complete occupied-first basis, `!verbose`, `!use_current`); UKS, `TenXC`, Dobson current-response `c-mGGA`, `direct`/local DF, and verbose runs automatically use the host-driven GPU-accelerated PCG path.

## Related pages

- [Molecular GTO & DF-RKS / UKS](molecular-gto.md) — Underlying `DensityFit`, `NativeRKS`, `NativeUKS`, LDF, COSX, CIAH SOSCF, gradients, and geometry optimization.
- [Implicit Solvation, Polarizable Embedding & QM/MACE](solvation-and-qmml.md) — SwIG PCM/SMD, ddCOSMO/ddPCM, Thole PE, `MACE-POLAR` coupling, and MD-averaged `SnapshotNMRPipeline`.
- [Multi-GPU & ROCm/HIP](multi-gpu-and-rocm.md) — Multi-GPU execution model, NCCL/RCCL scaling, and HIP status.
- [TenXC v11](../tenxc.md) — Closed-shell two-level GIAO shieldings, SignedMid energy model, fast mode and NS372 benchmarks.
- [Other TenXC presets](../reference/api.md#tenxc-functional) — Molecular and periodic drivers and their supported derivatives.
- [Oracle Verification](../verification.md) & [Performance Benchmarks](../benchmarks.md) — Complete test gates and benchmark tables.
- [Limitations & Roadmap](../limitations.md) — Full list of unsupported features across LoupDFT.
- [Python API](../reference/api.md), [Environment Variables](../reference/environment.md), [Literature & Citations](../reference/papers.md), and [Solvation & QM/ML Literature](../PAPER_SOURCES_SOLVATION.md).
