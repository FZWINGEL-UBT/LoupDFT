# Warm Restarts & XL-BOMD

Along a geometry optimization, phonon scan, strain series, or *ab initio* molecular dynamics (AIMD) trajectory, rebuilding a plane-wave calculation from scratch on every frame wastes most of the GPU time. LoupDFT provides three layers of electronic-state reuse:

1. **Fixed-cell warm restarts** (`System.set_positions`): keep the basis, FFT plans, and device arena, and extrapolate density, $\tau$, and optionally wavefunctions.
2. **Cell-change adoption** (`System.adopt`): transfer converged wavefunctions across slightly different cells by Miller indices, including symmetry-lowering k-star expansion.
3. **Dissipative XL-BOMD** (`restart_xl`, `restart_xl_steps`): time-reversible auxiliary density propagation that allows fixed 3-step SCF budgets with conservative NVE energy drift.

## Fixed-cell warm restarts (`System.set_positions`)

When only atomic coordinates change inside a fixed simulation cell, call `s.set_positions(new_frac)` with fractional coordinates of shape `(natoms, 3)`:

```python
with System(cell=cell, species=species, atom_species=atom_species, frac=frac0,
            ecut=15.0, xc="pbe", symmetry=False) as s:
    r0 = s.scf()
    f0 = s.forces()["forces"]

    for frac in trajectory_frames:
        s.set_positions(frac)       # keeps basis, FFT plans, and electronic state
        r = s.scf()                 # r["restarted"] == True
        f = s.forces()["forces"]
```

What `set_positions` does on the GPU:

- **Zero reallocations:** Plane-wave spheres, cuFFT plans, radial tables, and solver work blocks stay resident. Non-local projectors are updated as precomputed `shape * phase` (one `sincos` per atom and $\mathbf{G}$), and ionic fields / Hubbard / PAW tables update in place (a full move of Si$_{64}$ takes ~6–7.5 ms).
- **Density and $\tau$ extrapolation (`restart_history`, default `3`):** Before moving, the engine stores the deformation density beyond the atomic superposition, $d_n = \rho_n - \rho_{\text{atoms}}(\mathbf{R}_n)$, along with $\tau_n$ for meta-GGAs. After moving to $\mathbf{R}_{\text{new}}$, it fits the new displacement as a linear combination of the last two steps,

    $$\mathbf{R}_{\text{new}} - \mathbf{R}_n \approx a(\mathbf{R}_n - \mathbf{R}_{n-1}) + b(\mathbf{R}_{n-1} - \mathbf{R}_{n-2}),$$

    and predicts $d_{\text{new}} = d_n + a(d_n - d_{n-1}) + b(d_{n-1} - d_{n-2})$ (and analogously for $\tau$), adding back $\rho_{\text{atoms}}(\mathbf{R}_{\text{new}})$. On the first move (`restart_history=1` or first step), $d_n$ is carried along with the atoms; along uniform motion, this reduces to linear extrapolation; returning to a previously visited geometry reproduces its stored density directly.
- **FP32 restart entry (`restart_fp32`, default `True`):** Warm starts hand wavefunctions back to `Lobpcg<float>` until `rho_err < fp32_until`, then finish in FP64 `LobpcgMixed`. Set `restart_fp32=False` to stay in FP64 throughout.
- **Repeated noisy steps:** When a warm-start density prediction is already sharper than the carried wavefunctions (e.g., returning to a previous geometry), the `eig_noise_ratio` guard repeats the step in FP64 at the same potential rather than polluting the Anderson history.
- **Symmetry contract:** If `symmetry=True` was used at construction, `set_positions` checks that every active space-group operation still maps the new positions onto themselves. If any operation is broken, `set_positions` raises `RuntimeError` and leaves the system state completely unchanged (you must construct a new `System` for the lower-symmetry geometry; the ASE [`LoupDFT`](workflows-and-ase.md) calculator catches this automatically).

### Polar-aligned wavefunction extrapolation (`restart_waves`)

When `restart_waves=1`, the wavefunctions follow the same $(a, b)$ displacement fit after aligning each earlier block onto the next via its closest unitary (polar) factor:

$$X_{\text{new}} = X_n + a\left(X_n - X_{n-1} U_1\right) + b\left(X_{n-1} U_1 - X_{n-2} U_2\right),$$

where $U_1$ is the polar unitary closest to $M = X_{n-1}^\dagger X_n$ (computed per k-point and spin over all bands via $M = W \Sigma Z^\dagger \Rightarrow U = W Z^\dagger$, handling band crossings and subspace rotations cleanly), and $U_2$ aligns $X_{n-2}$ onto $X_{n-1} U_1$. Three single-precision history copies are allocated outside the device arena on the first move (falling back silently to carrying wavefunctions without extrapolation if device memory is full).

| `restart_waves` value | Behavior |
| --- | --- |
| `-1` *(default)* | **Automatic:** `1` for an XL-BOMD step budget (`restart_xl > 0` and `restart_xl_steps > 0`) unless all steps are in FP32 (`restart_xl_fp32 == 2`); `0` otherwise |
| `0` | Never extrapolate wavefunctions (carry last wavefunctions as-is) |
| `1` | Always extrapolate wavefunctions along fixed-cell moves |

**Why it is off by default for converged warm restarts:** Measured on an RTX 4000 Ada along 0.01 Bohr/step paths, extrapolated wavefunctions cut the first eigensolve from three iterations to one, but tight SCF convergence is governed by the initial density error ($\sim 2.5\times 10^{-4}$), which wavefunction extrapolation does not change. With `restart_fp32=True`, extrapolating wavefunctions actually cost extra SCF steps (Si$_{64}$: 0.70 $\to$ 0.94 s/geometry; Li$_{54}$: 0.64 $\to$ 1.17 s/geometry), and in FP64 saved 3–16% of $H$ applications (still slower than starting in FP32). In contrast, under a **fixed XL-BOMD step budget**, the nearer first eigensolve directly improves accuracy and wall time (Si$_{64}$ 3-step mode 1: 0.235 $\to$ 0.217 s; Li$_{54}$ 3-step double: 0.450 $\to$ 0.356 s).

## Cell-change adoption (`System.adopt`)

When lattice vectors change slightly—such as during a cell relaxation or finite-difference elastic-constant scan—you must create a new `System` for the new cell, because the plane-wave spheres and FFT grid change. Calling `new_sys.adopt(old_sys)` **before the first `new_sys.scf()`** seeds the new system from the old system's converged electronic state:

```python
with System(cell=cell0, species=species, atom_species=atom_species, frac=frac,
            ecut=15.0, kmesh=(3, 3, 3), symmetry=True, xc="pbe") as s0:
    assert s0.scf()["converged"]

    with System(cell=cell_strained, species=species, atom_species=atom_species, frac=frac,
                ecut=15.0, kmesh=(3, 3, 3), symmetry=True, xc="pbe") as s1:
        s1.adopt(s0)
        res = s1.scf()  # res["restarted"] == True
```

How `adopt` works:

- **Miller-index transfer:** Wavefunction coefficients are copied plane wave by plane wave by matching integer Miller indices $(m_1, m_2, m_3)$ between the two bases (newly entering plane waves start at zero). The wavefunctions are orthonormalized on the new basis, and $\rho$, $\tau$ (for meta-GGAs), and initial Hubbard occupations (for DFT+U) are rebuilt on the new grid.
- **Symmetry-lowering k-star expansion:** A strain or atomic displacement often breaks crystal symmetries, producing *more* irreducible k-points in `s1` than existed in `s0`. For non-spin-polarized systems (`nspin=1`), any k-point of `s1` not directly in `s0` (or its time-reversed partner $-\mathbf{k}$) is matched against the symmetry stars of `s0`'s irreducible k-points and rotated using the source space-group operation $(R, \mathbf{t})$:

    $$\psi_{R\mathbf{k}}(\mathbf{G}) = e^{-i(R\mathbf{k}+\mathbf{G})\cdot\mathbf{t}}\, \psi_{\mathbf{k}}(R^{-1}\mathbf{G}).$$

    On a displaced and strained LiF$_8$ cell on a $3\times 3\times 3$ mesh where symmetry lowering expanded 4 irreducible k-points to 14, k-star adoption cut SCF time by **18%** relative to a cold start.
- **Automatic adoption in ASE:** [`loupdft.calculator.LoupDFT`](workflows-and-ase.md) automatically calls `adopt` whenever the cell changes with $\max_{ij} |(\mathbf{A}_{\text{new}}\mathbf{A}_{\text{old}}^{-1} - \mathbf{I})_{ij}| < \texttt{adopt\_strain}$ (default `0.005`, i.e., **0.5%**; set `adopt_strain=0` to disable). If the GPU lacks memory to hold both systems briefly or the systems do not fit, ASE falls back cleanly to a cold start (`calc.counts["adoptions"]` tracks successful transfers).

!!! note "Requirements for `System.adopt`"
    - Both systems must be committed and alive simultaneously on the GPU, with `source` already converged and the target fresh (`iterations == 0`).
    - Target must use `precision="mixed"` (`solver32` active); same atoms, UPF paths, `nspin`, `nbands`, and matching Hubbard shells.
    - **Not built** for ultrasoft/PAW data sets or multi-GPU systems; a `real_gamma=1` target cannot adopt from a complex source; k-star expansion is for `nspin=1` only (spin-polarized cells require matching k-points).

## Dissipative XL-BOMD (`restart_xl`)

For long Born–Oppenheimer MD trajectories, simply capping an extrapolated SCF at a few steps breaks time-reversibility and causes severe energy drift (+5.8 meV/atom/ps on Si$_{64}$ at 3 steps/frame without propagation). LoupDFT implements Niklasson et al.'s dissipative extended-Lagrangian Born–Oppenheimer MD (*J. Chem. Phys.* **130**, 214109 (2009)): an auxiliary deformation density $n_k$ (beyond the atomic superposition) is propagated time-reversibly with a controlled weak dissipation term of order $K \in \{3, 4, 5, 6, 7\}$:

$$n_{k+1} = 2 n_k - n_{k-1} + \kappa\big(d[n_k] - n_k\big) + \alpha \sum_{m=0}^{K} c_m\, n_{k-m},$$

where $\kappa, \alpha, c_0 \dots c_K$ are taken directly from Table I of Niklasson et al. (2009) ($\sum_m c_m = 0$, conserving electron number) and $d[n_k]$ is the **last mixed density** of the SCF started from $n_k$ (using the mixed density rather than the raw single-solve output avoids long-wavelength over-response that destabilizes 1-step propagation). The first $K+1$ geometries run standard extrapolated SCF to fill the history; from geometry $K+2$ onward, every SCF starts from the propagated density $n_k$.

### Recommended dynamics recipe

LoupDFT does not bundle an internal MD integrator (see [Limitations & Roadmap](../limitations.md)); drive the trajectory from ASE (`VelocityVerlet`) or your own integrator calling `System.set_positions`:

=== "Python `System` + Velocity Verlet"

    ```python
    import numpy as np
    from loupdft.system import System

    xl_opts = dict(
        restart_xl=5,        # order K=5 Niklasson dissipation
        restart_xl_steps=3,  # accept after 3 SCF steps once history (6 frames) is full
    )

    with System(cell=cell, species=species, atom_species=atom_species, frac=frac,
                ecut=12.0, xc="pbe", symmetry=False) as s:
        res = s.scf(**xl_opts)
        forces = s.forces()["forces"]

        for step in range(1000):
            # ... advance velocities and fractional coordinates (e.g., velocity Verlet) ...
            s.set_positions(frac)
            res = s.scf(**xl_opts)
            assert res["converged"] or res["xl_accepted"]
            forces = s.forces()["forces"]
    ```

=== "ASE `LoupDFT` + `VelocityVerlet`"

    ```python
    from ase import units
    from ase.md.verlet import VelocityVerlet
    from loupdft.calculator import LoupDFT

    atoms.calc = LoupDFT(
        pseudopotentials={"Si": "Si_ONCV_PBE-1.1.upf"},
        ecut=330.0,  # eV (~12 Ha)
        kpts=(1, 1, 1),
        symmetry=False,
        xc="pbe",
        scf={"restart_xl": 5, "restart_xl_steps": 3},
    )

    dyn = VelocityVerlet(atoms, timestep=2.0 * units.fs)
    dyn.run(1000)
    ```

With `restart_xl=5, restart_xl_steps=3` and defaults for everything else:

- Each budgeted frame runs at most **3 SCF steps**: `4` eigensolver iterations on step 1 (`2 * restart_xl_eig`), `2` on step 2 (`restart_xl_eig=2`), and `1` on step 3 (`restart_xl_eig_last=1`), with polar-aligned wavefunction extrapolation enabled automatically (`restart_waves=-1`).
- `res["xl_propagated"]` is `True` and `res["xl_accepted"]` is `True` (while `res["converged"]` stays `False` unless the tolerances were actually met inside the budget; `LoupDFT` in ASE accepts `xl_accepted` states without raising).
- Intermediate FP32 steps skip energy evaluation (`NaN` appears in `s.array("energy_history", ...)` for those steps).

### XL-BOMD parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `restart_xl` | `0` | Dissipation order $K \in \{3, 4, 5, 6, 7\}$; `0` disables XL-BOMD |
| `restart_xl_steps` | `0` | Maximum SCF steps per propagated frame (`0` converges to `scf_etol`/`scf_rtol`) |
| `restart_xl_fp32` | `-1` | Precision inside a budget: `0` all FP64; `1` steps before last in FP32, last in FP64; `2` all FP32 (promoted afterwards); `-1` automatic (`1` for fixed occupations, `0` with smearing) |
| `restart_xl_rmm` | `0` | **Opt-in.** `0` uses LOBPCG; `1`–`4` uses RMM-DIIS with $n$ residual directions per band on FP32 steps before an FP64 last step (norm-conserving, extrapolated wavefunctions only). See warning below |
| `restart_xl_eig` | `2` | Eigensolver iterations per budgeted step (the first step gets $2\times$; `0` uses `eig_iter`) |
| `restart_xl_eig_last` | `1` | Eigensolver iterations on the last budgeted step (`0` uses `restart_xl_eig`) |
| `restart_xl_h_fp32` | `-1` | Compute the post-move $HX$ refresh of budgeted FP64 steps in FP32 and take accepted band energy directly from wavefunctions (`kinetic_nonlocal_energy`): `0` off, `1` on, `-1` automatic on slow-FP64 GPUs (`fp64_ratio > 4`) |
| `restart_xl_forces_fp32` | `-1` | Evaluate non-local force projector products in FP32 on accepted states: `0` off, `1` on, `-1` automatic on slow-FP64 GPUs when the budget includes FP32 steps |
| `restart_xl_reset` | `1e-2` | Self-healing threshold: if a propagated start's first density error exceeds this, converge tightly and reset history (`0` disables) |

### Mixed-precision behavior and self-healing resets

- **Why metals default to all-FP64 (`restart_xl_fp32=0`):** In fixed-occupation insulators like Si$_{64}$, running steps 1–2 in FP32 and step 3 in FP64 (`mode 1`) matches all-FP64 drift and fluctuation at much lower cost. In metallic Li$_{54}$ (Marzari–Vanderbilt smearing), FP32 steps increased the propagated start's initial density error fivefold ($2.0\times 10^{-4} \to 9.5\times 10^{-4}$) and increased energy drift $10$–$40\times$, so `restart_xl_fp32=-1` automatically selects FP64 whenever smearing is active.
- **Slow-FP64 GPU optimizations (`restart_xl_h_fp32`, `restart_xl_forces_fp32`):** On workstation cards whose FP64 throughput is $\frac{1}{64}$ of FP32 (e.g., RTX 4000 Ada, unlike A100/H100), refreshing $HX$ in FP32 and computing the accepted state's band energy from $\sum w \langle x|T + V_{\text{nl}}|x\rangle + \int V_{\text{eff}}\rho_{\text{out}}$ (avoiding $O(10^{-7}|Hx|)$ FP32 eigenvalue bias) plus FP32 non-local force adjoints cuts Si$_{64}$ frames from 0.138 s to 0.115–0.124 s and Li$_{54}$ from 0.333 s to 0.269–0.279 s without affecting drift.
- **Self-healing history reset (`restart_xl_reset=1e-2`):** Along smooth dynamics, first density errors of propagated starts stay around $2\times 10^{-5}$ to $1.2\times 10^{-3}$. If a sudden atomic jump, level crossing, or integration instability pushes `rho_err_first > restart_xl_reset`, LoupDFT drops the step budget for that frame, converges fully to `scf_etol`/`scf_rtol`, sets `res["xl_reset"] = True`, and restarts the XL-BOMD history cleanly from the converged density.

!!! warning "RMM-DIIS (`restart_xl_rmm`) is opt-in — it heated hot SiO$_2$"
    Setting `restart_xl_rmm=2` solves the intermediate FP32 steps with per-band RMM-DIIS (Wood & Zunger, 1985; Kresse & Furthmüller, 1996) instead of LOBPCG, avoiding $3n_{\text{band}}$ dense eigensolves (and automatically disabling `shrink` on the final FP64 LOBPCG step so empty bands do not drift). On Si$_{64}$ at 375 K, RMM-DIIS ran faster than LOBPCG (`0.134 s` vs. `0.159 s`/frame at `restart_xl_eig=2`) with comparable drift. However, on hot $\beta$-cristobalite SiO$_2$ (1160 K, 1 fs), `restart_xl_rmm=2` **heated the system by $+22.8\text{ meV/atom/ps}$** (vs. $+0.92\text{ meV/atom/ps}$ for LOBPCG) due to a velocity-correlated force error ($\mathbf{F}_{\text{err}}\cdot\mathbf{v} > 0$) even though residuals, gap, and single-frame energy errors looked normal. Because of this heating, `restart_xl_rmm` defaults to `0` (LOBPCG) and should only be enabled after checking NVE drift on your target system.

### Measured NVE timing and drift (RTX 4000 Ada)

Measured with velocity Verlet NVE on an RTX 4000 Ada (`sm_89`), comparing default XL-BOMD (`restart_xl=5, restart_xl_steps=3`) against converged warm restarts (move + SCF + forces per step):

| System | Conditions | Converged warm restart | Default XL-BOMD (`K=5, 3 steps`) | Notes |
| --- | --- | --- | --- | --- |
| **Si$_{64}$** | $\Gamma$, 12 Ha, PBE, 2 fs, 375 K (1000 steps / 2 ps) | **0.57 s/step**, drift $+0.006\text{ meV/atom/ps}$ | **0.12 s/step**, drift within $0.1\text{ meV/atom/ps}$ (`-0.002`, fluct. `0.035 meV/atom`) | Mode 1 (FP32 steps 1–2, FP64 step 3); ~4.6× speedup |
| **Li$_{54}$ (metal)** | bcc $\Gamma$, 20 Ha, MV 0.01 Ha, 1 fs, 315 K (400 steps) | **0.68 s/step**, drift $-0.021\text{ meV/atom/ps}$ | **0.28 s/step**, drift within $0.1\text{ meV/atom/ps}$ (`+0.041`, fluct. `0.0095 meV/atom`) | All-FP64 steps (`restart_xl_fp32=0` auto); ~2.4× speedup |
| **$\beta$-cristobalite SiO$_2$** | 24 atoms, 25 Ha, PBE, 1 fs, 1160 K (1000 steps / 1 ps) | **0.265 s/step**, drift $-0.08\text{ meV/atom/ps}$ | **0.053 s/step**, drift $+0.56$–$+0.6\text{ meV/atom/ps}$ (fluct. `0.24 meV/atom`) | 5× speedup; `restart_xl_rmm=2` drifted $+22.8\text{ meV/atom/ps}$ |

## Related pages

- [Eigensolvers & SCF Mixing](solvers-and-mixing.md) for `eig_noise_ratio`, `fp32_until`, and LOBPCG options
- [Workflows & ASE](workflows-and-ase.md) for `LoupDFT(..., reuse=True, adopt_strain=0.005)` and concurrent labeling
- [Literature & Citations](../reference/papers.md) for Niklasson (2009) and RMM-DIIS references
