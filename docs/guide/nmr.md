# NMR Shielding (GIPAW & GIAO)

LoupDFT computes GPU-native nuclear magnetic resonance (NMR) chemical shielding tensors across both periodic solids and isolated molecules:

- **Periodic crystals (and box-isolated molecules):** Gauge-Including Projector Augmented Waves (**GIPAW**) in the plane-wave engine via `System.nmr()` (`src/derived/nmr.cu`). Supports norm-conserving, ultrasoft, and PAW pseudopotentials with GIPAW reconstruction data, verified against QE-GIPAW 7.5/7.6.
- **Molecules:** Gauge-Including Atomic Orbitals (**GIAO** / London orbitals) in `loupdft.molecular_nmr` (`shielding()` and `giao_shielding()`), running natively on LoupDFT's GPU Gaussian engine (`device="native"`, zero GPU4PySCF dependency) or on top of PySCF / GPU4PySCF mean fields.

!!! warning "Implicit solvation is not implemented"
    Neither `loupdft.molecular_nmr` nor `System.nmr()` implements continuum solvent models (PCM, COSMO, or SMD). Molecular GIAO calculations run in vacuum (gas phase); crystal GIPAW calculations run in periodic boundary conditions (or vacuum supercells for isolated molecules).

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

### GPU algorithm and communication design

1. **Fixed plane-wave sphere at $\mathbf{k}+\mathbf{q}$ (`PwBasis::Shifted`):** The shifted occupied states $u_{n,\mathbf{k}\pm\mathbf{q}}$ are solved on the same plane-wave sphere as $\mathbf{k}$ (avoiding discrete plane-wave basis jumps that corrupt the $O(q^{-2})$ susceptibility second difference) via `LobpcgMixed`, warm-started from $u_{\mathbf{k}} + q\,\partial u/\partial k$ (and a Newton–Schulz polar start $u(\mathbf{k}+q) - 2q\,\partial u/\partial k$ for $-q$).
2. **Transverse shifted linear responses:** Nonzero shift passes ($\pm q\hat{\mathbf{e}}_i$) solve only the **two transverse** velocity directions required by Pickard & Mauri (*PRB* **63**, 245101, Eqs. 45, 52, 64–65), while the $q=0$ pass retains all three directions for the $f$-sum rule and shifted-pass warm starts.
3. **Mixed-precision iterative-refinement Sternheimer PCG:** The batched linear system $Q^\dagger (H_{\mathbf{k}+\mathbf{q}} - \varepsilon_n S_{\mathbf{k}+\mathbf{q}}) Q\, y = -Q^\dagger v\, u_n$ is solved by preconditioned conjugate gradients in FP32 with FP64 residuals (avoiding FP64 FFTs on the shifted passes' initial residual via $H_{\mathbf{k}+\mathbf{q}} - H_{\mathbf{k}}$). Current accumulation uses single-precision FFTs (`nmr_dual=1` runs on the wavefunctions' own grid for dual-grid US/PAW systems, agreeing within $3\times 10^{-4}$ ppm of the dense-grid run).
4. **Time reversal vs. irreducible crystal wedges:** On an inversion-closed full $\mathbf{k}$-mesh (`symmetry=False`), `time_reversal=True` halves the shifted passes from 7 to 4 (using the conjugates of $+q$ at $-\mathbf{k}$). With `symmetry=True` (irreducible $\mathbf{k}$-wedge), all 7 passes run on the reduced $\mathbf{k}$-set and all macroscopic and per-atom tensors are symmetrized with the crystal point group and atom images.
5. **Rank-local induced atomic fields (no full-grid reduction):** Because the Biot–Savart operator is linear in the current, each GPU rank transforms its own partial current locally on the GPU and sums only the 9 doubles per atom (plus susceptibility and on-site scalars) across ranks, rather than all-reducing a full 3D FFT grid. On 9-atom $\alpha$-quartz ($45^3$ grid), this reduces the changed per-rank field payload from `6,561,000 B` to `648 B` and cuts susceptibility downloads from 18 per chunk to 1 (`db370e3` vs `5b3c193`: `-10.0%` to `-11.8%` warmed NMR time across 1–3 colocated ranks on `leeloo` RTX 4000 Ada).

### Supported pseudopotentials and requirements

- **Norm-conserving UPF v2** containing `PP_GIPAW` (`PP_GIPAW_ORBITALS` and `PP_GIPAW_CORE_ORBITALS`, e.g., Troullier–Martins `*-tm-gipaw.UPF2` collected by `tools/collect_pseudos.sh`).
- **Ultrasoft UPF v2** with GIPAW reconstruction (e.g., `O.pbe-rrkjus-gipaw-dc.UPF2`), with projectors and radial integrals extending to $r_{c,\text{us}}$.
- **PAW UPF v2** with `paw_as_gipaw` (uses `PP_AEWFC`/`PP_PSWFC` out to `cutoff_r` together with `PP_GIPAW_CORE_ORBITALS`).
- **Hard requirements (`src/api/system_nmr.cu`):**
    - Converged SCF state on the same `System` (build with `nmr=1` so the device arena holds all $\mathbf{k}$-points in one pass).
    - Closed-shell **insulator**: `nspin=1`, even electron count, `nbands > nocc`, and $\min_{\mathbf{k}} \varepsilon_\text{LUMO} - \max_{\mathbf{k}} \varepsilon_\text{HOMO} > 10^{-3}\ E_h$.
    - **Complex wavefunctions** on the device: `real_gamma=0` (required for $\Gamma$-only cells such as molecules in a box) and no $\mathbf{k}$-point windows (`kwindows=0`).
    - **No DFT+U** (`hubbard` must be off) and every species must carry GIPAW reconstruction data.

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
        real_gamma=0,                 # complex wavefunctions required for GIPAW
    ) as s:
        s.scf(scf_etol=1e-12, scf_rtol=1e-10)
        res = s.nmr(q=0.01)

    print("C, H iso (ppm):", res["iso"][:2])  # ~186.50, 31.14 ppm (matches QE-GIPAW to 0.01 ppm)
    ```

**`System.nmr()` parameters and return dictionary:**

| Parameter | Default | Description |
| --- | --- | --- |
| `q` | `0.01` | Finite-difference wavevector step in $\text{Bohr}^{-1}$ |
| `projector` | `"smooth"` | GIPAW dual projector cutoff shape: `"smooth"` (cubic step from $r_c/1.5$ to $r_c$), `"step"`, or `"single"` (testing only) |
| `cg_tol` | `1e-7` | Per-state Sternheimer PCG residual norm tolerance |
| `time_reversal` | `True` | Halve shifted passes on inversion-closed full $\mathbf{k}$-meshes (ignored on irreducible symmetric wedges) |
| `eig_tol` | `0.0` | Residual norm for shifted $\mathbf{k}+\mathbf{q}$ occupied states (`0.0` uses `1e-8`) |

Returned keys: `total`, `bare`, `para`, `dia`, `para_oo`, `para_lq` (each `(natoms, 3, 3)` in ppm, index order `[atom][b][a]`), `iso` (`(natoms,)` ppm), `core` (`(natoms,)` ppm), `shape` (`(3, 3)` ppm), `fsum`, `chi_pgv`, `chi_vgv` (`(3, 3)` dimensionless Gaussian volume susceptibility), plus diagnostics `cg_iterations`, `cg_residual`, `cg_rounds`, `eig_iterations`, `eig_residual`, `warm_start`, `k_chunk`, `time_reversal`, and `seconds` (`{"eig", "cg", "current", "other"}`).

### Validation against QE-GIPAW and single-GPU speed

Measured on `murphy` (RTX 4000 Ada 20 GB vs. same-host 18-core Xeon w5-2565X with MKL; every job alone; commits `a5ae3f8` / `b73f286`):

| System & pseudopotential | Cutoff (Ry) | Agreement vs. QE-GIPAW | QE-GIPAW best (18 cores, 2 pools) | LoupDFT wedge (SCF + NMR) | Speedup (NMR / total) |
| --- | --- | --- | --- | --- | --- |
| $\alpha$-quartz NC (`tm-gipaw`, 3×3×3 shifted) | 50 | $\le 0.07$ ppm all atoms; Si `440.22` vs `440.18`, O `223.48` vs `223.54` | `0.89 + 11.25 s` (QE 7.5) | `1.06 + 4.05 s` (`5.63 s` proc) | `2.8×` / `2.2×` |
| $\alpha$-quartz US (`tm` Si + `rrkjus` O, 3×3×3 shifted) | 40 / 400 | $\le 0.07$ ppm total (`bare`/`dia`/`para_oo` $\le 0.01$–$0.04$ ppm) | `1.15 + 10.20 s` (QE 7.5) | `1.46 + 4.60 s` (`6.7–7.1 s` proc) | `2.2×` / `1.6×` |
| $\alpha$-quartz PAW (PBE, 3×3×3 shifted) | 40 / 240 | $\le 0.05$ ppm per term, `0.04` ppm total | `1.98 + 10.93 s` (QE 7.6 build) | `1.72 + 5.37 s` (`7.7 s` proc) | `2.0×` / `1.7×` |
| $\text{CH}_4$ NC (18 Bohr cube, $\Gamma$) | 50 | $\le 0.01$ ppm every term (C `186.50` vs `186.51`, H `31.14`) | QE-GIPAW 7.5 reference | — | — |

### Multi-GPU crystal GIPAW scaling

On **`main`**, passing `gpus="0,1,..."` (or `ngpu=n`) to `System` distributes $\mathbf{k}$-points across GPUs in one process via NCCL/RCCL (or peer copies when testing colocated ranks), matching single-GPU shieldings to $\le 10^{-3}$ ppm (`tests/test_multi_gpu.py`). In historical Modal 4×A100-SXM4-80GB measurements (`PLAN.md` §15.2, run 2; note backend not logged in run 2), 9-atom 64-$\mathbf{k}$ $\alpha$-quartz NMR scaled from `4.462 s` (1 GPU) to `2.536 s` (2 GPUs, `1.76×`) and `1.639 s` (4 GPUs, `2.72×`; whole run `5.663 / 3.868 / 3.028 s`). On `main`, single-$\mathbf{k}$ band-split (`gpu_split="bands"`) rejects `nmr()`.

#### Active branch (`mgpu-scaling-16b`, separate from `main`)

!!! info "Branch-only scaling improvements (not yet on `main`)"
    The results below come from the active development branch **`mgpu-scaling-16b`** (separate from `main`, recorded in `mgpu-scaling` `PLAN.md` §§15.4–15.5) and were measured on **4 distinct A100-SXM4-40GB GPUs** (CUDA `sm_80`, NCCL 2.30.7).

- **64-$\mathbf{k}$ $\alpha$-quartz (25 Ha, $q=0.01$, response wall time excluding SCF, `d84c112`):** `3.572 s` (1 GPU), `2.140 s` (2 GPUs), and `1.439 s` (4 GPUs, `2.48×` first response; `-6.8% / -6.7%` ABBA/BAAB vs. `e3447ca` on 4 GPUs; repeat response `1.409 s`, `-4.9% / -5.0%`).
- **Single-$\mathbf{k}$ $\Gamma$-point GIPAW scaling (previously rejected on multi-GPU):** Expands the real half-sphere $\Gamma$ wavefunctions once with the SCF's screened US/PAW couplings, splits independent zero-shift velocity and $\mathbf{L}_R Q_R$ columns across ranks (gathering once per refinement round rather than per CG step), and keeps each shifted eigensolve plus its transverse response on one rank (3 tasks under time reversal). Medians of two repeats per count (`d84c112`):

| Quartz, $\Gamma$ (`mgpu-scaling-16b`) | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs |
| --- | ---: | ---: | ---: | ---: |
| 9 atoms, 25 Ha | `0.339 s` | `0.298 s` | `0.249 s` | `0.254 s` |
| 27 atoms ($1\times 1\times 3$), 20 Ha, 84 bands | `0.771 s` | `0.580 s` | `0.367 s` (`2.10×`) | `0.384 s` |

On 3 cards, the 27-atom cell split 216 zero-shift columns `72/72/72` and ran one shift per card (adding a 4th card gives no further gain with 3 time-reversed shifts). Across 43 calls vs. 1 GPU at the same $\mathbf{k}$-sampling, max $|\Delta \sigma_\text{iso}| = 0.000297$ ppm and max $|\Delta \sigma_\text{tensor}| = 0.000452$ ppm. ($\Gamma$ sampling is not a substitute for $\mathbf{k}$-point convergence in crystals.)

- **Shared host GIPAW reconstruction tables:** All ranks share one species reconstruction (one angular block supplies all $m$, and one Bessel evaluation supplies all radial channels of equal $l$; `table_cache=0` rebuilds per call). On CPU (Si + O NC, 25 Ha, ABBA/BAAB), median host table build dropped from `50.47 -> 20.78 ms` (1 thread) and `22.95 -> 5.79 ms` (4 threads), bitwise identical.
- **Molecular NMR reduction packing:** Antisymmetric CPHF and GIAO matrices pack $n(n-1)/2$ entries per field in reductions rather than $n^2$ (payload reduction; no multi-card molecular runtime speedup benchmarked yet).

See [Multi-GPU & ROCm/HIP](multi-gpu-and-rocm.md) for the full multi-GPU scaling summary.

---

## Molecular GIAO NMR (`loupdft.molecular_nmr`)

### Gauge-including atomic orbital formulation on GPU

For closed-shell molecules, `loupdft.molecular_nmr` implements London (gauge-including) atomic orbitals (Ditchfield 1974; Wolinski, Hinton & Pulay 1990),

$$
\chi_\mu(\mathbf{r}; \mathbf{B}) = \exp\!\Bigl(-\frac{i}{2}(\mathbf{B} \times \mathbf{R}_\mu)\cdot\mathbf{r}\Bigr)\,\chi_\mu(\mathbf{r}),
$$

guaranteeing strict gauge-origin invariance even for widely separated fragments (verified on two water molecules 30 $\text{\AA}$ apart in `tests/test_molecular_nmr.py`).

In `libcint`'s conventions, the first-order Hamiltonian and overlap are purely imaginary and antisymmetric; their imaginary parts are

$$
h^{(1)} = -\frac{1}{2}\langle \mathbf{r}\times\mathbf{p}\rangle_\text{giao}
- \langle T\rangle_{ig} - \langle V_\text{nuc}\rangle_{ig} - \langle V_\text{ECP}\rangle_{ig}
+ V_\text{xc}^{(1)} + J^{(1)}[D] - \frac{\alpha_x}{2} K^{(1)}[D],
\qquad
S^{(1)} = -\langle 1\rangle_{ig},
$$

where $V_\text{xc}^{(1)}$ differentiates only the London phase factors (the electron density has no first-order response to $\mathbf{B}$). Writing the first-order orbitals as $C^{(1)} = C U$, the occupied block is fixed by orthonormality to $U_{ij} = -\frac{1}{2} S^{(1)}_{ij}$ (giving $D^{(1)}_{oo} = -2 C_o S^{(1)}_{oo} C_o^T$), while the virtual–occupied block solves the coupled-perturbed Kohn–Sham (CPKS / CPHF) equations. Because $D^{(1)}$ is purely imaginary and antisymmetric, the Coulomb and XC-kernel response terms vanish identically, leaving only the exact-exchange coupling $\alpha_x$:

$$
(\varepsilon_a - \varepsilon_i) U_{ai}
- \frac{\alpha_x}{2}\bigl[C_v^T K[D^{(1)}(U)] C_o\bigr]_{ai}
= -\bigl(h^{(1)}_{ai} - \varepsilon_i S^{(1)}_{ai}\bigr)
+ \frac{\alpha_x}{2}\bigl[C_v^T K[D^{(1)}_{oo}] C_o\bigr]_{ai}.
$$

- For pure LDA / GGA functionals ($\alpha_x = 0$), the equation is diagonal and requires **zero** CPHF iterations ($U_{ai} = \text{RHS}_{ai} / (\varepsilon_a - \varepsilon_i)$).
- For hybrid functionals ($\alpha_x > 0$), the Hermitian positive-definite system is solved across all three field directions simultaneously by preconditioned conjugate gradients (`tol=1e-7`, override via `LOUPDFT_NMR_TOL`).
- Final shielding tensors (in ppm, `sigma[atom][B][mu]` matching PySCF) combine diamagnetic and paramagnetic terms:

    $$
    \boldsymbol{\sigma}_N = \alpha^2 \cdot 10^6 \Bigl(\operatorname{Tr}\bigl[D\, h^{(1,1)}_N\bigr] + \operatorname{Tr}\bigl[D^{(1)}\, h^{(0,1)}_N\bigr]\Bigr).
    $$

### Native GPU execution (`device="native"`)

When `shielding(..., device="native")` or `giao_shielding(NativeRKS)` is used, **no GPU4PySCF import is needed**:

- **GIAO XC (`GtoGrid::vxc_giao`):** Factors $(\mathbf{R}_\mu \times \mathbf{r})_x$ into three symmetric $T^a$ matrices on the GPU (cutting alanine GIAO XC from `0.86 s` to `0.29 s`), using FP64 coordinates for $\mathbf{R}_\mu \times \mathbf{r}$ so distant atoms stay accurate.
- **GIAO two-electron derivatives (`GtoDf::giao_jk` / `GtoLdf::giao_jk`):** Computes $(\mu\nu|P)$ and dipole integrals $(\mu\mathbf{r}\nu|P)$ in a single Rys pass (`coulomb_3c_r`), skips one-center shell pairs (`LOUPDFT_GIAO_SKIP_ONE_CENTER=1` default, where $\mathbf{R}_\mu - \mathbf{R}_\nu = \mathbf{0}$), and contracts $K^{(1)}$ in FP32 by default (`LOUPDFT_GIAO_F32=1`, moving caffeine shieldings by $\sim 3\times 10^{-5}$ ppm; `=0` forces FP64). When `k_method="cosx"` is active, SCF and CPHF exchange use COSX while `giao_jk` still uses the chosen dense or local DF fit.
- **Mixed-precision CPHF iterative refinement:** Caches $B C_o$ (dense DF), $M H(C_o)$ (local DF), or Cartesian/spherical $C_o$ (COSX) and evaluates all three field directions per call. For `tol < 1e-9`, the occupied RHS exchange and first outer residual default to FP64 (`LOUPDFT_CPHF_F32=0`). Otherwise the default is `1`, permitting FP32 exchange. An explicit setting takes precedence. Magnetic three-centre contractions are controlled separately by `LOUPDFT_GIAO_F32`.
- **Asynchronous host assembly:** Per-atom diamagnetic (`int1e_giao_a11part`, `int1e_a01gp`) and paramagnetic (`int1e_prinvxp`) libcint integrals run on a background CPU thread while the GPU executes `vxc_giao`, `giao_jk`, and CPHF (caching `int1e_prinvxp` when $\le 2$ GiB).
- **Linear-dependence safeguards:** Metric pseudo-inversion drops eigenvalues $\le 10^{-9}$, and `shielding()` automatically switches `auxbasis` to `"etb"` (`df.aug_etb`) with a warning whenever $\lambda_\min(S) < 10^{-7}$ (handling crowded/compressed geometries where GPU4PySCF 1.9.3 fails).

### Supported functionals, bases, and backends

| Backend (`device=`) | Supported functionals | Basis sets & ECPs | Two-electron GIAO (`giao_2e`) |
| --- | --- | --- | --- |
| `"native"` (recommended) | `hf`, `lda`, `pbe`, `pbe0` | PySCF library or `basis_set_exchange` (e.g. `pcSseg-2`), scalar ECPs (`ECPscalar_ignuc`), requires auxiliary basis (`def2-universal-jkfit`, `"etb"`, etc.) | GPU dense or local DF (`GtoDf::giao_jk` / `GtoLdf::giao_jk`), or CPU `"exact"` |
| `"gpu"` (GPU4PySCF) | Closed-shell RHF, LDA, GGA, global hybrids ($\omega = 0$, no meta-GGAs) | PySCF / `basis_set_exchange`, scalar ECPs | `"df"` (GPU raised-basis 3c) or `"exact"` (CPU libcint 4c) |
| `"cpu"` (PySCF) | Closed-shell RHF, LDA, GGA, global hybrids ($\omega = 0$, no meta-GGAs) | PySCF / `basis_set_exchange`, scalar ECPs | `"df"` (default for DF mean fields) or `"exact"` |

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
        # Optional NativeRKS overrides (e.g. local DF, COSX, multi-GPU, SCF damping):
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
    print("Dia iso (ppm): ", parts["dia"].trace(axis1=1, axis2=2) / 3)
    print("Para iso (ppm):", parts["para"].trace(axis1=1, axis2=2) / 3)
    print("Timings (s):   ", parts["timings"])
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

    # 2. Multi-GPU molecular GIAO NMR (auxiliary columns + grid split across GPUs)
    sigma_mgpu, iso_mgpu = shielding(
        symbols, opt_res.positions, xc="pbe0", basis="def2-tzvp",
        device="native", scf_options={"gpus": "0,1"},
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
| Alanine (MMFF, 314 AOs), PBE0/`pcSseg-2` | Exact CPU PySCF / GPU4PySCF DF | `0.018 ppm` vs exact CPU; `7e-4 ppm` native vs GPU4PySCF DF | `PLAN.md` §§12, 14 |
| `alanine_32` (compressed ORCA test geometry, 314 AOs, 28 linearly dependent functions), PBE0/`pcSseg-2` | ORCA `! PBE0 pcSseg-2 TightSCF NMR` (32 ranks, 16 min 12 s total / 21 s NMR) & exact PySCF | Exact PySCF CPU vs GPU4PySCF: `0.005 ppm` (`0.3–5.6 ppm` from ORCA due to SCF energy difference `69.7228` vs `69.5847 Eh` under severe linear dependence); LoupDFT auto-`"etb"`: `19 s`, `0.89 ppm` from exact PySCF (grid 3) | `PLAN.md` §12 |
| Caffeine (644 AOs) & `ala4` (1064 AOs), PBE0/`pcSseg-2` | Native dense DF (FP64) | Memory modes (`direct`): $\le 1\times 10^{-4}$ / $\le 3\times 10^{-4}$ ppm; Local DF: $\le 0.031$ / $\le 0.042$ ppm; Alanine tuned COSX / local+COSX: `0.00761` / `0.00757 ppm` | `PLAN.md` §14 |

### Molecular GIAO wall times (PBE0 / `pcSseg-2` / `def2-universal-jkfit`, grid 3)

| Molecule ($N_\text{atom}$, $N_\text{ao}$) | Hardware & commit | Baseline | LoupDFT `shielding(device="native")` | Breakdown / notes |
| --- | --- | --- | --- | --- |
| Alanine (13, 314) | `murphy` RTX 4000 Ada `sm_89`, `fdcfa09` | CPU PySCF exact (18 thr): `62 s` (`25+37`); GPU4PySCF exact: `95 s`; GPU4PySCF DF: `8.79 s` | **`2.80 s`** | `3.1×` faster than GPU4PySCF DF, `22×` faster than 18-core exact PySCF |
| Caffeine (24, 644) | `murphy` RTX 4000 Ada `sm_89`, `fdcfa09` | GPU4PySCF DF: OOM in `jk_giao_df` | **`17.3 s`** | DF build `2.3`, SCF `6.9`, GIAO J/K `4.1` (3c `2.4`), CPHF `1.7`, GIAO XC `0.56 s` |
| Caffeine (24, 644) | `coraline` RTX A4000 `sm_86`, `885ecd9` | `direct`: `108.87 s` | **`10.88 s`** (auto) / `11.28 s` (`work_host`) | One-center GIAO skip enabled |
| `ala4` (43, 1064) | `murphy` RTX 4000 Ada `sm_89`, `fdcfa09` | GPU4PySCF DF: OOM | **`~60 s`** | DF build `8.8`, SCF `22.6`, GIAO J/K `15.8` (3c `8.0 s`) |
| `ala4` (43, 1064) | `coraline` RTX A4000 `sm_86`, `885ecd9` | `direct`: `450.36 s` | **`43.10 s`** (auto, `work_host`) / `52.06 s` (split $B$, `7.55 GiB` arena) | Fits 16 GB card via packed $B$ + pinned-host work / split $B$ |

---

## Known limitations

- **Closed-shell only:** Both `System.nmr()` (GIPAW) and `loupdft.molecular_nmr` (GIAO) require closed-shell spin-unpolarized electronic states (`nspin=1` / `mol.spin == 0`). Paramagnetic (pNMR) shifts and open-shell radicals are not supported.
- **Insulators only (GIPAW):** `System.nmr()` requires a band gap $> 1\text{ mHa}$ at every $\mathbf{k}$-point (no metallic Knight shifts) and refuses DFT+U calculations.
- **Functional scope (GIAO):** `giao_shielding` supports HF, LDA, GGA, and global hybrids ($\omega = 0$); meta-GGAs (e.g., `r2scan`) and range-separated hybrids ($\omega \ne 0$) are refused. On `device="native"`, functionals are `hf`, `lda`, `pbe`, `pbe0`.
- **No implicit solvation:** Continuum solvent models (PCM / COSMO / SMD) are not implemented.
- **No relativistic spin-orbit coupling, $J$-coupling, or EFG tensors:** Scalar ECPs are supported in molecular GIAO, and scalar-relativistic UPF pseudopotentials in crystal GIPAW, but spin-orbit heavy-atom NMR shifts, indirect spin–spin ($J$) couplings, and electric-field-gradient (EFG) tensors are not implemented.
- **GIAO with spectral compression:** `GtoDf::giao_jk` requires an uncompressed fit (`compress=0.0`).
- **Multi-GPU molecular GIAO scaling:** Multi-GPU molecular DF, COSX, and GIAO parity (`tests/test_multi_gpu_gto.py`) is verified against single-GPU results to $\le 10^{-3}$ ppm, including on distinct cards with NCCL on `mgpu-scaling-16b`, but multi-card molecular wall-time speedups have not yet been benchmarked.

## Related pages

- [Molecular GTO & DF-RKS](molecular-gto.md) — Underlying `DensityFit`, `NativeRKS`, LDF, COSX, gradients, and geometry optimization.
- [Multi-GPU & ROCm/HIP](multi-gpu-and-rocm.md) — Multi-GPU execution model, `mgpu-scaling-16b` results, and HIP status.
- [TenXC Functional](../tenxc.md) — Fifth-rung functional sharing the GPU GTO infrastructure.
- [Oracle Verification](../verification.md) & [Performance Benchmarks](../benchmarks.md) — Complete test gates and benchmark tables.
- [Limitations & Roadmap](../limitations.md) — Full list of unsupported features across LoupDFT.
- [Python API](../reference/api.md), [Environment Variables](../reference/environment.md), and [Literature & Citations](../reference/papers.md).
