# Multi-GPU Execution & ROCm / HIP Backend

LoupDFT is built primarily as a single-GPU engine, with single-process multi-GPU parallelism on `main` for plane-wave SCF, crystal GIPAW NMR (k-point meshes and single-k / $\Gamma$-point supercells), molecular GTO DF/COSX SCF and GIAO NMR, and TenXC post-SCF correlation quadrature, plus a single-source AMD ROCm / HIP build path.

## Single-Process Multi-GPU Execution Model

Multi-GPU execution (`src/core/comm.{hpp,cu}`) runs inside **one Python process with one host thread per GPU ("rank")** managed by `RankThreads`:

- Each rank binds to its assigned GPU via `gpuSetDevice` and owns a dedicated `Device` instance (CUDA/HIP stream, BLAS and solver handles, and VRAM arena).
- **No MPI and no multi-node execution.** Multi-node operation would require an external launcher and NCCL unique-ID exchange, which are not implemented (see [Limitations & Roadmap](../limitations.md)).
- **Zero overhead on one GPU.** Single-GPU runs instantiate no `Comm` object; every multi-GPU hook is guarded by `if (comm_)`, preserving the single-GPU execution path bit for bit.

### Collectives, Startup Overlap & Idle Group Reuse

`Comm` separates host metadata reductions from device-resident tensor collectives:

| Path | Operations | Mechanism |
| --- | --- | --- |
| **Host collectives** | `allreduce` (`Sum`/`Max`/`Min`), `broadcast`, `allgather` | Shared host-memory slots summed in deterministic rank order so every rank receives identical bits. Used for eigenvalues, `becsum`, Hubbard occupations, force/stress terms, NMR tensors, and loop-steering scalars. |
| **Device collectives (NCCL / RCCL)** | `allreduce_device` (FP64/FP32), `broadcast_device`, `allgather_device` | Opened at runtime via `dlopen` (`libnccl.so.2` / `libnccl.so` on CUDA; `librccl.so.1` / `librccl.so` on ROCm) — no compile-time header or link dependency. Selected automatically when every rank has a distinct physical GPU unless `LOUPDFT_NCCL=0`. |
| **Device collectives (Peer fallback)** | `allreduce_device`, `broadcast_device`, `allgather_device` | Direct `gpuMemcpyPeerAsync` (enabling peer access where hardware supports it) using rank-ordered reduce-scatter and all-gather. On fully connected groups of up to eight ranks, direct peer reductions avoid resizing staging buffers (`f76e743`). Also supports colocated multi-rank testing on a single physical GPU (e.g., `gpus="0,0"` or `"0,0,0"`). |

Set `LOUPDFT_NCCL=1` to strictly require distinct GPUs and a loadable NCCL/RCCL library, or `LOUPDFT_NCCL=0` to force the peer-copy path (see [Environment Variables](../reference/environment.md)).

- **Overlapped communicator startup (`7df402b`, `af11c76`):** Both molecular fits and periodic `System::commit()` start fresh NCCL/RCCL communicator initialization asynchronously alongside independent setup work (basis uploads, tables, FFT plans, operators, and integrals). Periodic `System::commit()` joins vendor initialization before returning so initialization errors surface at commit time (`Si64`, 10 k-points cold commit fell `515 → 347 ms` on 4× A100-80GB); molecular fits join at the first device collective or backend query. Peer-copy setup remains synchronous.
- **Idle NCCL/RCCL group reuse (`7df402b`, `PLAN.md` §15.15):** For repeated calculations in the same process with identical GPU order, LoupDFT retains **at most one idle communicator group** once all rank streams complete. Live, aborted, or unhealthy groups are never shared. Call `loupdft.release_cached_devices()` to free cached groups and pooled devices, or set `LOUPDFT_DEVICE_POOL=0` before startup to disable both caches.

### Rank-Safe Grouped Dispatch & Error Propagation

Because `ncclCommInitAll` creates blocking communicators, `src/core/comm.cu` enforces a strict rendezvous protocol:

1. **Host rendezvous before submission.** Every rank records its `Request` (buffer pointer, element count, type, root, and any gather segments) and waits at a barrier.
2. **Consistency check & single-issuer grouped launch.** Rank 0 verifies that all ranks agree on collective type, size, root, and segment layouts, acquires a process-wide `vendor_mutex`, and submits every rank's stream inside one `ncclGroupStart` / `ncclGroupEnd` block — with no allocations, CUDA API calls, or C++ exceptions permitted inside the group — followed by `ncclCommGetAsyncError` checks across all communicators.
3. **Abort propagation.** If a rank throws an exception prior to submission, `Comm::abort()` wakes all peer ranks blocked in barriers or collectives so they unwind cleanly instead of deadlocking, and `RankThreads::run` reports the originating rank's error.

!!! note "Exception safety vs. hardware fault tolerance"
    Rendezvous and abort propagation prevent deadlocks from application-level exceptions (such as VRAM arena exhaustion on one rank). They do **not** provide hardware or driver fault tolerance: blocking `ncclCommInitAll`, grouped launches, teardown, or stream waits can still hang on a GPU, driver, or interconnect fault.

### Explicit GPU Placement

| Subsystem | Placement Argument / Environment | Introspection |
| --- | --- | --- |
| Plane-wave `System` | `gpus="0,1,2,3"` or `ngpu=4` (mutually exclusive), `gpu_split="auto"\|"k"\|"bands"`, `gpu_split_rows=0\|1\|2`, `nmr_eig=0\|1\|2` | `s.gpu_layout` (`backend`, `split`, `ranks`), `s.nmr()["work"]` |
| Molecular GTO (`NativeRKS`, `DensityFit`) | `gpus`: `None` (reads `LOUPDFT_GTO_GPUS`), `int` count (`0..G-1`), `"0,1"` string, `[0, 1]` list, or `[]` (current device, ignoring env) | `mf.fit.gpu_layout`, `mf.fit.mgpu_backend()`, `mf.resident_scf` |
| TenXC post-SCF correlation | `response_gpus=[0, 1, ...]` on `TenXC`, `TenXC.screened`, or `DensityFit.ri_drpa` | `tx.response_layout` |

---

## Plane-Wave Multi-GPU Scaling

### Stage A — Plane-Wave k-Point Pools (`gpu_split="k"`)

Selected automatically when `nk >= ngpu`. Each rank holds a replica of the cell, density grid, potential, and mixer, and owns a contiguous slice of irreducible k-points (all spin channels per k-point) with global k-point weights:

- `random_start` draws each rank's slice from the exact single-GPU random stream (`KSlice`), and eigensolver exit criteria take the group maximum so trajectories follow the 1-GPU run to rounding. A $\Gamma$ point inside a larger mesh uses complex wavefunctions even if it is the sole point on its rank.
- Per SCF step: eigenvalues are gathered (identical occupations and Fermi level on every rank); output $\rho$, $\tau$, and LDOS are device-allreduced before symmetrization; US/PAW `becsum` and Hubbard occupations are host-summed; loop-steering scalars are broadcast from rank 0.
- Potential, mixing, and PAW one-center terms execute redundantly on each rank (cheaper than distributing small grids).
- Forces and stress sum wavefunction terms across ranks while keeping replicated density terms local.
- **Restrictions:** Incompatible with `k_window` and `direct_min`; requires `nk >= ngpu` (count **irreducible** k-points when `symmetry=True`).

### Stage B — Plane-Wave Band, Row & Column Splitting (`gpu_split="bands"`)

Selected automatically when `nk < ngpu` (such as $\Gamma$-point supercells):

- **Band-split transforms & density:** `Hamiltonian::apply` and `apply_potential` evaluate each rank's contiguous band slice `[nb * r / G, nb * (r + 1) / G)` and gather products via `Comm::allgather_device`; density accumulation sums partial densities across ranks. Because full wavefunctions remain replicated on each rank, adding GPUs in band-split mode does not pool wavefunction VRAM.
- **Row-split Gram products ($A^H B$):** In `wave_gemm`, when `op_a == 'C'` and $k = N_{\text{pw,pad}}$ with $m n k \cdot \text{batch} \ge 2^{24}$ (or all calls when `gpu_split_rows=2`; `0` disables), each rank computes its plane-wave row slice into scratch and allreduces the $m \times n$ block (FP32 or FP64).
- **Column-split rotations ($A\,\mathrm{op}(B)$):** When `op_a == 'N'`, $m = N_{\text{pw,pad}}$, $n \ge G$, $m n k \cdot \text{batch} \ge 2^{24}$, and $k \ge 256$ (threshold `0` under `gpu_split_rows=2`), each rank writes its output-column slice directly in place into $C$ and gathers contiguous segments via `Comm::allgather_device`. Intermediate rotations skip unnecessary gathers (`e3447ca`). Wired for both LOBPCG and Davidson Rayleigh–Ritz GEMMs.
- **Combined LOBPCG search reductions (`af11c76`):** `LobpcgSearch` computes convergence and the widest active search channel from the same residual norms, reducing both together across ranks, reusing solver norm lengths, and deferring search-index padding until a step actually continues.
- **Shared LOBPCG eigenpairs:** By default, for projected problems of order 256 or larger, one rank solves each spin channel. Two spins can solve concurrently. Ranks exchange only the retained Ritz vectors and, when needed, their eigenvalues. Real $\Gamma$ problems transfer only real coefficients. `gpu_split_rows=2` includes small problems and `0` disables sharing.
- **Grouped projections:** Independent search-metric and Rayleigh–Ritz products share a single reduction. If the combined panels do not fit on every rank, the group uses individual products. As with other parallel sums, the reduction order can change.
- **Distributing one matrix (optional CUDA):** Set `LOUPDFT_MG_RITZ_MIN` to a positive matrix order to use a block-cyclic dense eigensolve for single-spin band teams at or above that order. `0` or unset keeps the shared solver. For example, `LOUPDFT_MG_RITZ_MIN=1024` leaves a 518-band initial rotation local to the owner but distributes the 1,554-dimensional projected problem. Requires distinct mutually peer-accessible GPUs, `gpu_split_rows` enabled, and [cuSOLVERMg](https://docs.nvidia.com/cuda/cusolver/index.html#cusolvermgsyevd-deprecated) at build and run time. This optional NVIDIA interface is deprecated. It computes the full spectrum even when only a prefix is needed. An unavailable requested backend raises an error, not a silent fallback. Check `Ritz: distributed dense` with `profile=1` and measure before enabling.
- **Conjugate directions:** With full-width column ownership and no overlap operator, LOBPCG adds the Hamiltonian images on their owners and gathers the sum once. Shrinking search widths and locked bands keep the full exchange.

```python
from loupdft.system import System

with System(
    cell=cell,
    species=["Si_ONCV_PBE-1.1.upf"],
    atom_species=[0] * len(frac),
    frac=frac,
    ecut=15.0,
    kmesh=(4, 4, 4),
    symmetry=True,
    xc="pbe",
    gpus="0,1,2,3",          # or ngpu=4; gpu_split="auto" chooses k-pools here
) as s:
    print(s.gpu_layout)      # {'backend': 'nccl', 'split': 'k', 'ranks': [...]}
    res = s.scf()
```

**Verified 4× A100 plane-wave SCF scaling (`PLAN.md` §§15.4, 15.45):** On four distinct A100-SXM4-40GB GPUs (NCCL `2.30.7`, 15 Ha, `scf_etol=1e-9`, `scf_rtol=1e-7`, SCF wall seconds), `Si216 Γ` scaled `5.132 → 3.647 → 2.735 s` (**1.88×** at 4 GPUs; redundant dense eigensolves still take `0.697 s` of `2.733 s`), and `Si64` (10 irreducible k-points, split `2/3/2/3`) scaled `6.470 → 5.233 → 3.849 s` (**1.68×**). With overlapped communicator startup (`af11c76`) on four A100-SXM4-80GB GPUs (including `System` creation and teardown, SCF in parentheses): `Si216 Γ` took `5.737 (5.259) → 3.733 (3.453) → 3.166 (2.693) s`, and `Si64` 10-k took `7.181 (6.781) → 5.466 (5.165) → 4.146 (3.780) s` (cold commit fell `515 → 347 ms`). Maximum cross-count energy deviation across these runs was `3.06e-11 Ha`.

### Stage C — Crystal GIPAW NMR (k-Mesh & Single-k / $\Gamma$-Point)

Crystal GIPAW NMR (`nmr=1` at construction, closed-shell insulator with GIPAW data) scales across both k-point meshes and single-k / $\Gamma$-point supercells (`PLAN.md` §§15.5–15.8):

- **k-point mesh splitting (`nk >= ngpu`):** Each rank runs `nmr_shielding` over its assigned irreducible k-points (time reversal uses the global k-point list). Nonzero finite-$q$ shifts solve only the **two transverse directions**, while $q=0$ retains all three directions for the $f$-sum rule and initial guesses (Pickard & Mauri, *Phys. Rev. B* **63**, 245101 (2001)). Each rank evaluates finite-$G$ Biot–Savart induced fields **locally at atomic positions** (`db370e3`: reduces per-rank field payload on 9-atom $45^3$ quartz from `6,561,000` bytes to `648` bytes). On 64-k α-quartz (9 atoms, 25 Ha, `q=0.01`, 4× A100-40GB), first NMR response scaled `3.572 / 2.140 / 1.439 s` on `1 / 2 / 4` GPUs (**2.48×**; `3.722 → 1.433 s`, **2.60×** in §15.4).
- **Single-k / $\Gamma$-point splitting (`nk == 1`, `d84c112`, `3dafc02`, `3f7898a`, `314c55d`):** Reuses the band-split SCF's replicated wavefunctions (expanding real half-sphere $\Gamma$ coefficients once, with screened US/PAW couplings), partitions zero-shift velocity and $L_R Q_R$ columns across all ranks (gathering velocity corrections once per refinement round rather than per CG step), and assigns each nonzero finite-$q$ shift (its eigensolve and transverse Sternheimer CG) to one rank. Under time reversal there are **3 independent shifted tasks** (6 without time reversal), so **3 GPUs** is the natural sweet spot for $\Gamma$-point crystals.
- **Shifted occupied-subspace solver (`nmr_eig`):**
  - `nmr_eig=1` *(default)*: uses the zero-shift response as a first-order warm start and applies an occupied-space projected Newton correction on each shift's owner GPU, checking residuals on a fresh FP64 Hamiltonian application and falling back to LOBPCG (`nmr_eig=0`) if unavailable or uncertified.
  - `nmr_eig=2`: for single-k with time reversal and $\ge 3$ GPUs, splits the first correction across all ranks (benchmark-verified slower than `nmr_eig=1` on 27-atom quartz: `145.5 ms` vs `131.8 ms` repeat in §15.6 due to transfers and smaller local solves).
  - Combined with the positive shifted kinetic preconditioner, single-pass nonlocal projector application (`3f7898a`), and narrowed converged-column shifted Sternheimer CG (`314c55d`), repeat NMR wall time on 27-atom $\Gamma$ quartz (`1×1×3`, 20 Ha, 84 bands, excluding SCF) fell from `771 ms` (1 GPU, §15.5) down to **`86.67 ms` on 3 A100s** and **`85.21 ms` on 4 A100s** (§15.8).
- **Shared host reconstruction tables (`095d601`):** All ranks share one species GIPAW reconstruction (last reconstruction cached on `System`; `table_cache=0` forces a fresh build per call), cutting host table build time on Si+O NC GIPAW files (25 Ha, `q=0.01`) from `50.47 → 20.78 ms` (1 thread) and `22.95 → 5.79 ms` (4 threads) with bitwise equality.
- **Work introspection (`s.nmr()["work"]`):** Returns per-rank counts in `gpu_layout` order: `zero_rhs` (velocity columns), `shifted_k` (nonzero `(k, q)` pairs), `eig_rhs` (correction columns), and `eig_newton` (accepted shifted Newton solves).

!!! warning "Recompute earlier $\Gamma$-containing GIPAW results with nonlocal $p$ projectors (`ab9f261`)"
    Prior to `ab9f261` (`PLAN.md` §15.7), the GIPAW velocity operator omitted the finite Cartesian derivative of a nonlocal $p$ projector at zero momentum ($\mathbf{k}+\mathbf{G} = \mathbf{0}$), causing a spurious $1/q^2$ divergence in the susceptibility shape term on $\Gamma$-containing meshes (`-135.56 → -14952.03 ppm` as $q: 0.01 \to 0.001\text{ Bohr}^{-1}$ on 9-atom $\Gamma$ quartz vs `14.118 → 14.125 ppm` after the fix). At $q < 0.005$, the shifted current also runs in FP64 automatically. Recompute any affected historical $\Gamma$ results; tightening `cg_tol` alone cannot repair them.

---

## Stage D — Molecular GTO DF SCF, COSX & GIAO NMR (`PLAN.md` §§15.9–15.45)

For large closed-shell molecules, `NativeRKS(..., gpus=[0, 1, ...], fit_method="dense", k_method="df")` and `loupdft.molecular_nmr.shielding(..., device="native", scf_options={"gpus": [0, 1, ...]})` distribute the three-center density fit, XC quadrature, and GIAO magnetic response across GPUs (`loupdft/gto_mgpu.py`, `src/operators/gto_{mgpu,scf,cphf,magnetic}.cu`).

### Distributed Execution & Memory Optimizations

- **Cyclic auxiliary partitioning & screened compact rows (`ca70579`, `714e2b1`, `8ed9776`):** Fitted auxiliary columns of $B = W(Q|\mu\nu)$ are distributed cyclically across ranks (differing by at most 1 column per rank, e.g., `498/497/497/497` on `Ala4`), while raw auxiliary shells balance by Cartesian function count. Shell pairs eliminated by the existing primitive screen are omitted from fit through SCF, $J$, $K$, magnetic integrals, and CPHF via an inverse pair map with **zero new cutoff**. This shrank the largest distributed 4-card shard from `2.102 → 1.208 GiB` on `Ala4/pcSseg-2` and `2.967 → 1.341 GiB` on `Ala8/pcSseg-1` (and 1-GPU stored $B$ + map from `8.40 → 4.82 GiB` and `11.86 → 5.36 GiB`), freeing arena headroom for wider work panels.
- **Device-resident SCF default (`0313084`, `4baf900`, `b0d2fcc`, `a0eb252`, `faca54a`):** For in-core dense fits on **one or more GPUs**, the density, Fock matrix, Pulay DIIS history, and orbital updates stay on the primary GPU by default (`mf.resident_scf == True`; set `LOUPDFT_GTO_RESIDENT_SCF=0` for the host loop; Python density hooks, local exchange, or `LOUPDFT_GTO_GPU_EIGH=0` select the host loop). The solver factors the fixed AO overlap $S = U^T U$ once (sharing the preflight overlap in `faca54a`), reuses the FP64 DF Coulomb matrix $J$ across grid/precision switches at unchanged density (`a0eb252`), and uses guarded occupied-subspace updates between full diagonalizations (`LOUPDFT_GTO_RECYCLE=0` disables; `2` logs decisions) with a damped first coarse hybrid step (`1faa35e`) and smaller projected second predictor solve (`f129d90`).
- **Device-only auxiliary metric (`b232763`, `62f9109`, `e88411b`, `7bf8e20`):** Eligible in-core NMR Cholesky fits integrate only lower auxiliary shell pairs with shell-local spherical contractions (saving `35.6 / 134.4 MiB` live scratch on `Ala4`/`Ala8`), keep the inverse Cholesky factor $W$ on device, and broadcast it directly over ready NCCL/RCCL groups (avoiding `30.2 / 114.0 MiB` metric D2H transfers). Accessing `mf.fit.metric` lazily regenerates and caches the full public matrix on first read.
- **Reclaimable FP32 exchange & grid orbital workspace (`6765b1b`, `a27127e`, `07aba37`, `e7069dc`):** The optional unpacked FP32 exchange cache resides at the high end of each rank's arena and grid orbital values/gradients sit below it, reclaimable by ordinary scratch at any time without reducing exchange or grid precision. Across 4× A100-80GB GPUs, this avoided separate allocations totaling **`9.08 GiB`** (`Ala4/pcSseg-2`) and **`12.76 GiB`** (`Ala8/pcSseg-1`).
- **GPU CPHF, TF32 predictors & FP64 residual replacement (`003fe5f`, `5aefb75`, `59fb6ef`, `0ce8093`, `07b3e36`):**
  - In-core hybrid GIAO shielding solves all three magnetic-field CPHF equations on GPU by default on multiple GPUs and with resident SCF on one GPU (`LOUPDFT_GTO_GPU_CPHF=0|1`; verified via `parts["timings"]["cphf_gpu"]`).
  - Large native hybrids ($\ge 512$ AOs on SM80+ fast-FP64 NVIDIA GPUs) run a short TF32 predictor in coarse SCF (`LOUPDFT_GTO_SCF_TF32=0` disables; rebuilt at normal precision on grid switch) and in CPHF (`LOUPDFT_CPHF_TF32=0` disables).
  - CPHF stops the TF32 predictor at `1e-4`, recomputes the residual explicitly in **FP64** on fast-FP64 GPUs, and permits late TF32 correction products once all three relative residuals fall below $10\times$ the requested tolerance (`07b3e36`). Independent FP64 operator checks verify worst-case relative residuals $\le 1.59 \times 10^{-8}$ (`Ala4`) and $\le 4.54 \times 10^{-9}$ (`Ala8`) for a `1e-7` target. On slow-FP64 GPUs (e.g., Ada), the default keeps FP32 replacement; set `LOUPDFT_CPHF_F32=0` (optionally with `LOUPDFT_CPHF_TF32=1`) for FP64 RHS/residual exchange.
- **GPU GIAO nuclear/core integrals, pipelined reductions & `LOUPDFT_GTO_FUSE_GIAO` (`adb74ee`, `5c79060`, `b08e070`, `6eef3e9`, `faa07b7`):**
  - Diamagnetic and paramagnetic nuclear integrals contract in FP64 partitioned by nucleus across ranks (eliminating a `1.17 GB` host operator cache on `Ala4`).
  - On $\ge 4$ ranks with $\ge 512$ AOs (all-electron, shells $\le f$, zero common origin), core Hamiltonian and magnetic derivatives run on GPUs overlapped with rank-0 metric Cholesky (`LOUPDFT_GTO_CORE_GIAO=0` selects host).
  - Occupied magnetic projections overlap with reduce-scatter to raw auxiliary shell owners (`faa07b7`).
  - `LOUPDFT_GTO_FUSE_GIAO=1` (opt-in, **off by default**) retains magnetic 3-center integrals during eligible distributed Cholesky fits; it saved little wall time (`439 → 430 ms` on 4× 40 GB `Ala4`) while requiring ~`9.3 GiB/rank` extra storage, falling back to recomputation if any rank lacks headroom.
- **Multi-GPU meta-GGA & `c-r2SCAN0` GIAO:** Distributed resident SCF and Dobson current-density GIAO NMR also support `NativeRKS(xc="c-r2scan0")` (verified in `tests/test_nmr_mgga_tenxc.py::test_mgpu_virtual_cr2scan0_and_tenxc_response` to `< 1e-10 Ha` energy and `< 1e-7 ppm` shielding across virtual 2-rank peer runs).

### Physical Scaling Envelope, Capacity Limits & Strict Energy Gate (`PLAN.md` §15.45)

Warm-process dense PBE0 GIAO NMR on **4× NVIDIA A100-SXM4-80GB** (distinct cards, confirmed NCCL, `def2-universal-jkfit`, grids `0 → 3`, `1e-10 Ha` / `1e-7` SCF, `1e-7` CPHF, fresh fit & grids per solve; first-use device/communicator init excluded):

| System | AO / Aux | 1 GPU (s / sampled peak GiB) | 2 GPUs (s / GiB per card) | 4 GPUs (s / GiB per card) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `Ala4 / pcSseg-2` (`c081173`) | 1064 / 1989 | **3.670 s** | **1.997 s** | **1.102 s** (`faca54a`: `1.070 s`) | `1.87×` (2) / `3.37×` (4) vs faster single at §15.37 (`1.17 s`); small alanine prefers 1 GPU |
| `Ala8 / pcSseg-1` (`c081173`) | 907 / 3865 | **7.822 s** | **4.104 s** | **2.167 s** (`faca54a`: `2.114 s`) | `1.93×` (2) / `3.63×` (4) vs faster single at §15.37 (`2.33 s`); CPHF+nuclei `3.94×` (§15.44) |
| `Ala4 / pcSseg-3` (`c081173`) | 2238 / 1989 | 19.525 s / `49.42 GiB` | 10.083 s / `41.13 GiB` | **5.316 s / `22.92 GiB`** | Single sample; NVML 40 ms sampled peak per card |
| `Ala8 / pcSseg-2` (`c081173`) | 2064 / 3865 | *host work planned* (`84.83 GiB` resident) | 15.402 s / `61.13 GiB` | **7.860 s / `36.00 GiB`** | 2→4 speedup **1.96×**; 2 vs 4 parity `1.28e-11 Ha`, `0.000322 ppm` iso |
| `Ala8 / pcSseg-3` (`c081173`) | 4338 / 3865 | — | — | **Refused before allocation** | Planner requested `110.25 GiB/rank` vs `70.73 GiB` available (not an OOM crash) |

!!! warning "Strict large-basis energy gate (`single_switch=None`)"
    On `Ala4/pcSseg-3`, incremental mixed-precision SCF (`single_switch=1e-4`, or `1e-5` on `faca54a`) met the `0.001 ppm` isotropic and `0.002 ppm` tensor shielding gates across GPU counts, but showed a `2.05e-10`–`3.26e-10 Ha` energy spread across ranks (above a strict `1e-10 Ha` gate, even though fresh FP64 evaluations on the converged densities agreed to `1e-11 Ha`). Whenever a tight cross-rank energy gate is required on large bases, pass `scf_options={"single_switch": None}`: on `Ala4/pcSseg-3`, that kept 18 SCF cycles on 1 / 2 / 4 cards (`20.798 / 10.114 / 7.351 s` across separate allocations) with maximum pairwise energy difference **`1.19e-11 Ha`** and tensor difference vs 1 GPU `< 0.000393 ppm` (`66be54f`, `PLAN.md` §15.45).

- **Restrictions on distributed GTO fits:** Closed-shell `NativeRKS` dense/COSX DF only. Incompatible with `NativeUKS`, `fit_method="local"`, range-separated (`omega != 0`) or spectrally compressed DF, localized exchange (`k_local`), RPA, host-$B$/direct placement, and analytic nuclear gradients (`nuc_grad`).

---

## TenXC Quadrature Node Partitioning (`response_gpus`)

[TenXC v10](../tenxc.md) runs on **one GPU**. Leave `LOUPDFT_GTO_GPUS` unset and omit `scf_options["gpus"]`; the distributed `NativeRKS` examples above and `response_gpus` below are not v10 options.

`TenXC`, `TenXC.screened`, and `DensityFit.ri_drpa` accept an explicit `response_gpus` list (see [TenXC API](../reference/api.md#tenxc-functional)):

```python
from loupdft.tenxc import TenXC

tx = TenXC.screened(mol, response_gpus=[0, 1])
tx.kernel()
print(tx.response_layout)
```

- **Placement boundary:** SCF and all stored dense fits stay on `response_gpus[0]`. Only the post-SCF correlation legs (imaginary-frequency `lr-dRPA` and Laplace opposite-spin legs) execute across `response_gpus`.
- **Execution:** The root forms $B_{P,ia}$ once per leg; colocated ranks share the buffer while distinct cards copy it (possibly driver-staged). Each rank integrates a disjoint contiguous slice of quadrature nodes and returns scalar energy contributions to the host before screened normalization — **no NCCL collective is required**.
- **Constraints:** Explicit `response_gpus` (even a single ordinal) requires an in-core response at the requested precision (no streaming or lower-precision fallback), `1–1024` ranks with at least one quadrature node per rank in *every* leg (at most 10 ranks for `TenXC.screened`, whose OS legs use 10 Laplace nodes), excludes exchange rings (`xring != "none"`) and canonical OS+SS MP2 (`mp2_exact=True`, which is locked by `TenXC.v4`), and multi-rank calls exclude custom Ozaki slice counts and `LOUPDFT_GTO_GEMM_EMU`. Automatic Ozaki selection respects each device's own FP64 ratio.
- **Verification:** Single-card colocated 3-rank partitioning on `OH⁻/def2-SVP` (`38a13c0`, RTX A4000) matched 1 rank to `1.39e-17 Ha` (FP32 products) / `3.47e-18 Ha` (FP64); virtual 2-rank `response_gpus="0,0"` frequency partitioning is gated continuously in `tests/test_nmr_mgga_tenxc.py` (`< 1e-10 Ha`).

### Multi-GPU Benchmark Harness (`tools/mgpu_bench.py`)

`tools/mgpu_bench.py` measures cold and warm wall times in fresh subprocesses per `(case, ngpu)` pair (explicitly clearing cached communicators between solves), verifies exact rank ownership and backend reporting, and asserts parity against the 1-GPU run (`<= 1e-10 Ha` energy, `<= 1e-3 ppm` shielding; TenXC `<= 1e-10 Ha` tight / `<= 1e-6 Ha` FP32 response):

```bash
# Plane-wave SCF and crystal GIPAW NMR across 1, 2, 4 GPUs (or 1, 2, 3 for Gamma NMR)
PYTHONPATH="$PWD:$PWD/tests" python tools/mgpu_bench.py pw.json --gpus 1,2,4 --cases si216_gamma,si64_k,quartz_nmr
PYTHONPATH="$PWD:$PWD/tests" python tools/mgpu_bench.py nmr.json --gpus 1,2,3 --cases quartz_gamma_nmr,quartz_nmr

# Molecular dense DF GIAO shielding
PYTHONPATH="$PWD:$PWD/tests" python tools/mgpu_bench.py mol.json --gpus 1,2,4 --cases ala4_df

# Opt-in TenXC screened cases (not in the default case list)
PYTHONPATH="$PWD:$PWD/tests" python tools/mgpu_bench.py tenxc.json --gpus 1,2 --cases tenxc_smoke,ala4_tenxc
```

---

## AMD ROCm / HIP Backend

!!! warning "AMD hardware validation pending"
    The single-source HIP port compiles and links cleanly with ROCm 7.2.4 across **all 107 translation units** (`91` `.cu` + `16` `.cpp` — expanded from the initial 57-unit baseline to include solvation/embedding, UKS/pNMR, correlated GIAO-TenXC NMR, and Periodic TenXC v5) for `gfx90a`, `gfx942`, and `gfx1100` with zero warnings and zero undefined symbols (`ldd -r`). An MI210 run reported [mixed LOBPCG rank loss](../limitations.md), which prompted the collective double-precision restart safeguard and rocSOLVER status validation in `6e2a676`. Full numerical parity and performance on AMD GPUs remain **unverified** until the runtime checklist (`PLAN.md` §13.5) and `run_mi210_verify.py` complete on AMD hardware.

### Portability Architecture (`PLAN.md` §13)

LoupDFT compiles the same `.cu` and `.cpp` sources for CUDA and HIP by isolating vendor APIs to two narrow boundaries:

1. **Vendor macro header (`src/core/gpu_api.hpp` & `src/core/gpu_handles.hpp`):** Maps `gpu*` (runtime, streams, events, graphs, peer copies), `gpublas*`, and `gpufft*` macros to cudart/cuBLAS/cuFFT or to HIP runtime, hipBLAS, and hipFFT under `-DLDFT_HIP`. Opaque handle types (`GpuStream`, `GpuBlasHandle`, `GpuSolverHandle`, `GpuFftHandle`) hide differences such as cuFFT's `int` handle vs hipFFT's pointer handle.
2. **Vendor dense-solver backends (`src/numerics/dense_solver_{cuda,rocm}.cu`):** Because cuSOLVER's 64-bit generic `XsyevBatched` API has no 1-to-1 hipSOLVER equivalent, GPU LAPACK sits behind `src/numerics/dense_solver.hpp`. `dense_solver_rocm.cu` implements `{s,d}syevd_strided_batched`, `zheevd_strided_batched`, `dsyevd`, `dsyevdx`, `{d,z}potrf`, `{d,z}trtri`, `zpotrf_batched`, `dsygvd`, and `cholesky_upper_inv_real` on rocSOLVER using a `rocblas_handle` on the `Device` stream, with explicit rocSOLVER status checking (`6e2a676`).
3. **Wave-size portability:** The codebase uses **zero** inline PTX, `mma`/`wmma`, cuFFTDx, or cuBLASDx. All warp-level exchanges (`tools/fftgen/gen_fused_x.py`, 108-point FFT kernels, GPU random start) operate inside 32-lane groups via `shfl_xor32` and `ballot32` (`__shfl_xor(v, m, 32)` and a 64-bit ballot shifted by `__lane_id() & 32` on wave64 CDNA), making kernels independent of wave32 vs wave64 hardware width.
4. **CUDA-only features & fallbacks under HIP:**
   - **FP64 GEMM emulation & Ozaki:** `LDFT_GEMM_EMULATION` is `0` and `ozaki_enabled()` returns `false` under HIP; all FP64 GEMMs run natively (CDNA `gfx90a`/`gfx942` executes FP64 natively on matrix cores, with `gpu_fp64_ratio` returning `1` for `gfx90a`, `2` for `gfx908`/`gfx94x`/`gfx95x`, `16` for RDNA2, and `32` for RDNA3/4).
   - **108×108 LDS plane FFT (`LDFT_FFT108_COOP=3`):** Requires 93 KiB dynamic shared memory per block; on 64 KiB LDS MI200/MI300 GPUs the existing `gpuDevAttrMaxSharedMemoryPerBlockOptin` check automatically falls back to hipFFT.
   - **HIP launch bounds (`LDFT_HIP_BOUNDS(n)`):** Supplies explicit `__launch_bounds__(n)` on fixed-block-size kernels (`parallel_for` 256, reductions 128, `cooperative108` 128, `block108` 288) under HIP so HIP-Clang does not default to 1024-thread blocks (which caps CDNA at 128 VGPRs/lane).

### Building, Loading & MI210 Verification Packaging

Requires ROCm 7.2+ (`hipcc`, `hip-dev`, `rocm-llvm`, `hipblas-dev`, `hipfft-dev`, `rocsolver-dev`, `rocblas-dev`):

```bash
# Default fat library: gfx90a (MI200) + gfx942 (MI300) + gfx1100 (RDNA3)
tools/build_hip.sh

# Single target (e.g., MI300)
HIP_ARCH=gfx942 tools/build_hip.sh

# Self-contained AMD MI210 verification bundle (loupdft_solv_nmr_rocm.zip)
tools/package_rocm_nmr.sh --arch gfx90a --cuda-ref benchmarks/solvation_nmr/results/cuda_ref_mi210.json
```

The library is written to `${LOUPDFT_BUILD:-$HOME/build/loupdft}/<targets-joined-by-hyphen>/libloupdft.so` (e.g., `~/build/loupdft/gfx90a-gfx942-gfx1100/libloupdft.so`, ~50 MB fat binary). Load it from Python via `LOUPDFT_ARCH=gfx90a-gfx942-gfx1100` or `LOUPDFT_LIB=/path/to/libloupdft.so`.

`tools/package_rocm_nmr.sh` (`5c56d07`, `459c983`) automates five steps for remote AMD MI210 validation: (1) runs `tools/check_layers.py`, (2) builds `libloupdft.so` with `-Rpass-analysis=kernel-resource-usage`, (3) verifies `ldd -r` (0 undefined symbols / missing libraries), (4) audits CDNA register and scratch spills (optional `--strict-spill`), and (5) bundles `loupdft_solv_nmr_rocm.zip` with `run_mi210_verify.py` (testing solvation/UKS C ABI symbols, 12 closed/open-shell solvated & embedded GIAO/pNMR cases with `+178.6 Bohr` gauge-invariance checks, optional CUDA JSON parity `<= 1e-9 Ha` / `<= 1e-3 ppm`, and native FP64 CDNA timings on alanine, caffeine, and `Ala4`).

### Offline Register Census (ROCm 7.2.4, `PLAN.md` §§13.4, 13.6, 14)

Static resource analysis via `hipcc -Rpass-analysis=kernel-resource-usage` (with `LDFT_HIP_BOUNDS` enabled):

| Target | `fused_x` kernels spilling | Max `fused_x` scratch (B/lane) | `xc_grid` spilling | Crystal GIPAW NMR | GTO 3c / Grid AO |
| --- | --- | ---: | --- | --- | --- |
| `gfx90a` (MI200, wave64) | 98 / 318 | 3,840 | 0 / 11 | 0 / 44 ($\le 46$ VGPRs) | 3c: 0 scratch (255–256 VGPRs) |
| `gfx942` (MI300, wave64) | 103 / 318 | 3,740 | 0 / 11 | 0 / 44 ($\le 46$ VGPRs) | Grid AO: 912 B/lane |
| `gfx1100` (RDNA3, wave32) | 205 / 318 | 4,724 | 5 / 11 | 0 / 44 ($\le 46$ VGPRs) | — |

LOBPCG and wavefunction FFT kernels do not spill; the remaining `fused_x` spills are long complex-double 1D register x-transforms (up to 108 points per thread).

### Pending AMD Hardware Verification Checklist (`PLAN.md` §13.5)

Before relying on ROCm builds in production, an AMD GPU node (MI210/MI250X/MI300A/MI300X or RDNA3) must verify:

1. **Full pytest suite & `run_mi210_verify.py` parity** against CUDA and Quantum ESPRESSO references (with `LOUPDFT_LIB` pointing to the HIP build; `test_gemm_emulation.py` needs a HIP skip because cuBLAS emulation is CUDA-only).
2. **Wave64 32-lane primitives:** `tests/test_fused_k.py` and `tests/test_random_start.py` on `gfx90a`/`gfx942` (wave64) and `gfx1100` (wave32), including half-empty last wavefronts in 288- and 448-thread blocks.
3. **rocSOLVER behavior:** Eigenvector layout and accuracy of `dsyevdx` / batched `syevd` vs cuSOLVER on LOBPCG Rayleigh–Ritz matrices (including the `6e2a676` FP64 rank-loss restart path), 32-bit `rocblas_int` info arrays, and rocBLAS handle workspace pool growth outside the LoupDFT arena.
4. **hipFFT / rocFFT plans:** User work areas with auto-allocation disabled, strided x-line pruned plans, and first-use JIT plan compilation latency.
5. **HIP Graphs & performance tuning:** Capture behavior in `Hamiltonian::apply_graph` (falls back to normal launches if capture fails), FP64 `atomicAdd` CAS-loop cost on `gfx90a`, and lane-split tuning for spilling `fused_x` lengths.
6. **Multi-GPU RCCL:** Distinct-card `librccl.so.1` collectives across multiple AMD GPUs (including idle group reuse and overlapped initialization).

### Electrode Slab Benchmark (`tools/bench_electrode.py`)

One process per GPU count; geometry comes from a user ASE structure file (cell[2] = (0, 0, Lz) required). Spin-polarised PBE, Marzari–Vanderbilt smearing, z-dipole correction and host D3(BJ); an unconverged SCF stops before forces. JSON (layout, nk/nbands, energies, timings, force arrays, VRAM) goes to stdout.

Install: ROCm with `libamdhip64`, the HIP build (`HIP_ARCH=gfx90a tools/build_hip.sh`, loaded via `LOUPDFT_LIB`), and `pip install dftd3 ase numpy` (the import package is `dftd3`). Pseudopotentials default to the PseudoDojo NC PBE-standard set in `LOUPDFT_PSEUDO_DIR` (`--pp-dir`, or `--pp EL=path` per element). Suggested cutoffs in UPF headers and QE inputs are in **Ry**; this tool takes `--ecut-ev` in eV and `--ecut-rho-ha` in Hartree. Density-cutoff guidance for ultrasoft overrides: start at the suggested charge cutoff (PSLibrary Au 364 Ry = 182 Ha, Pt 401 Ry = 200.5 Ha; ~210 Ha is only a starting point) and raise `--ecut-rho-ha` until energies and forces stop changing — the charge grid, not the valence count, sets that memory. Example with the PSLibrary sets:

```bash
python tools/bench_electrode.py structure.extxyz --ngpu 1 \
    --pp Au=$HOME/loupdft_electrode_pp/Au.pbe-n-rrkjus_psl.1.0.0.UPF \
    --pp Pt=$HOME/loupdft_electrode_pp/Pt.pbe-n-rrkjus_psl.1.0.0.UPF \
    --ecut-rho-ha 210 --eigensolver lobpcg > bench1.json
```

```bash
for n in 1 2; do python tools/bench_electrode.py structure.extxyz --ngpu $n --plan-only > plan$n.json || echo "ngpu=$n plan failed"; done
python tools/bench_electrode.py structure.extxyz --ngpu 1 --plan-only --nbands 2000 --u-fe-ev 3 --symmetry > plan1.json
python tools/bench_electrode.py structure.extxyz --ngpu 2 --plan-only --nbands 2000 --u-fe-ev 3 --symmetry > plan2.json
```

Inspect `plan1.json`/`plan2.json` budgets before running any SCF:

```bash
for n in 1 2; do
  python tools/bench_electrode.py structure.extxyz --ngpu $n > bench$n.json || echo "ngpu=$n failed"
done
python -c "import json, numpy as np; a=json.load(open('bench1.json')); b=json.load(open('bench2.json')); \
print('speedup', a['t_scf_forces_d3_s']/b['t_scf_forces_d3_s']); \
print('dE (Ha)', abs(a['energy_total_ha']-b['energy_total_ha'])); \
print('max |dF| (Ha/Bohr)', float(np.abs(np.array(a['forces'])-np.array(b['forces'])).max()))"
```

For full-size planning, run `--plan-only` on your own exact geometry file (the planner sizes from composition, cell, cutoffs and k-mesh; no surrogate structure is provided here).

Defaults: 1000 eV cutoff, `2,2,1` k-points with auto kshift `(1,1,0)` (zero on unit axes; `--kshift` overrides), FP64 precision with the stable metallic mixing recipe, 0.1 eV smearing, initial Fe moment 3 μB (`--initial-fe-moment-ub`, converted via the engine's `zval:<Fe species>`). The eigensolver defaults to `streamed` (native FP64 CheFSI, `band_tile=64`, `projector_tile=96`, sequential (k, spin) with host-backed FP64 orbitals, multi-k ranks without band splitting; norm-conserving pseudopotentials only, with PBE, atomic +U, smearing, dipole correction, charges, D3 and forces). Pass `--eigensolver lobpcg` explicitly for ultrasoft/PAW sets. The density cutoff defaults to 4× the wavefunction cutoff — density-grid linear dimensions ×2 (e.g. ≈180×180×360 points for the 610k-plane-wave 6×6×4 case); `--ecut-rho-ha` overrides it in Hartree. Options: `--empty-bands`, `--nbands N` (bands per spin, mutually exclusive with `--empty-bands`; the capacity sizing example is `--nbands 2000 --u-fe-ev 3 --symmetry` on a 6×6×4 Au(111) (a = 4.08 Å, Lz ≈ 32.7 Å) + C20H12N4Fe geometry at 1000 eV), `--u-fe-ev` (Dudarev U on Fe 3D; refused when the structure has no Fe), `--band-tile`, `--projector-tile`, `--no-d3`. The structure charge (`atoms.info['charge']`) is passed natively as `tot_charge` (positive removes electrons); `--countercharge-z <fraction>` places a fixed counterelectrode.

`--plan-only` (streamed only; `--eigensolver lobpcg` is refused) prints the planner estimate directly — logical arena reservation per rank, host-orbital backing bytes for all ranks, per-rank breakdowns — without building a System, initialising HIP, or needing D3; the loops above run it for both counts.

Streamed live records carry `streamed_active` (from `get_i('streamed')`; must be 1) plus rank-0 `arena_mb`/`arena_high_mb` and `host_wave_bytes` reported by the engine (rank-0 figures, not totals — uneven k splits make blind multiplication wrong). The planner's logical arena reservation (plan-only) is not a measurement; compare it against the sampled card-wide peak, never substitute one for the other.

VRAM sampling maps each HIP ordinal to its PCI device with `hipDeviceGetPCIBusId`/`hipDeviceGetName` (libamdhip64) and reads `/sys/bus/pci/devices/<bdf>/mem_info_vram_used` — a synchronous baseline before the build, a running peak, and a final sample before the System closes. There is no fallback: without ROCm sysfs counters the run needs `--no-vram` (null VRAM, e.g. on CUDA).

---

## See Also

- [Performance Benchmarks](../benchmarks.md) — full single- and multi-GPU timing tables
- [Oracle Verification](../verification.md) — parity gates and multi-GPU test coverage
- [Install & Build](../install.md) — CUDA and ROCm/HIP build prerequisites
- [Limitations & Roadmap](../limitations.md) — MPI, placement, and hardware scope
- [Environment Variables](../reference/environment.md) — `LOUPDFT_NCCL`, `LOUPDFT_GTO_GPUS`, `LOUPDFT_GTO_RESIDENT_SCF`, `LOUPDFT_GTO_GPU_CPHF`, `LOUPDFT_GTO_FUSE_GIAO`, `LOUPDFT_GTO_SCF_TF32`, `LOUPDFT_CPHF_TF32`, `LOUPDFT_GTO_RECYCLE`, `LOUPDFT_ARCH`, `LOUPDFT_LIB`
