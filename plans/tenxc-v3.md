# TenXC v3: range-separated SCF and post-SCF correlation

**Scope.** This is an experimental electronic-energy model. The directly evaluated
Phase 2 variant and the screened preset are opt-in. No neural residual, D3/D4,
complete-basis claim, general unrestricted solver or post-SCF force implementation.
The historical tables in §7 concern different models. None of these panels is a
full GMTKN55 evaluation, a WTMAD-2 score or evidence for selecting on the test set.

## 1. Energy and orbital contract

- For the Tier-1 orbital calculation let `s=a_sr_scf`, `l=a_lr_scf`. Use
  `s K(full) + (l−s) K(LR)` with the usual closed-shell −½ factor. Semilocal
  exchange is `(1−s) X(SR) + (1−l) [X(full)−X(SR)]` from the same parent
  (PBE or r²SCAN). This also fixes the LR fraction when both `s` and `1−l`
  are nonzero. The one-electron branch uses the **orbital** fractions and
  spin scaling, with no semilocal correlation. No many-electron open shells.
- The target uses `l=1, s=a_sr`. Re-evaluate the target base energy and Fock
  matrix on the final orbitals, including both energy and potential of a supplied
  residual hook. Add semicanonical singles (rSE), long-range direct RPA,
  optional exchange rings and scaled opposite-spin correlation. Frozen core here
  removes occupied columns from dRPA and OS, not the SCF, exact exchange or rSE.
  rSE is not orbital optimization. A self-consistent **target** in this document
  means its reference Fock operator, not minimization of the correlated energy.
- `sr_x="r2scan"` multiplies full r²SCAN exchange by the HJS attenuation
  `Fx(s,ν)/Fx(s,0)` (`s` here is reduced gradient, `ν=μ/kF`). It is a model
  hole, **not** a range-separated derivation of the full functional. The denominator
  varies with `s` but has zero `ν` derivative. At fixed μ the numerator includes
  `dν/dρ=−ν/(3ρ)`. If τ is clipped to τW, propagate the active branch through
  `τW=|∇ρ|²/(8ρ)` rather than differentiating through the inactive τ.
  Full-range XC at μ=0 can be probed via `DensityFit.vxc`; `TenXC` requires
  μ>0 because a zero fit parameter denotes full Coulomb, not zero LR.
- `sr_corr="drpa"` uses a fitted LR uniform-gas term with a semilocal
  correlation model. Neither that fit nor adding scaled OS yields an exact UEG
  or molecular complement. `sr_corr="sr_pbe"` omits the beyond-dRPA term;
  with `sr_x="r2scan"` this still uses r²SCAN correlation.
- `sr_mp2_mode="sr"` fits erfc separately, on the unpruned auxiliary set.
  `sr_cross` takes OS(full)−OS(LR). The squared-integral difference contains
  the cross term **in the common-integral limit**. At finite fits/quadrature
  it need not cancel exactly. At κ>0 both terms use the same Laplace nodes for
  `(1−exp(−κD))²/D`, with positive pair gap D. This regularizes OS only.
- An exhausted SCF budget raises instead of publishing a benchmark energy.
  Singular orbital spaces, nonpositive gaps and failed response factorizations
  must not be interpreted as valid correlation results. Spectral truncation
  (`lr_compress`) and whole-shell pivot selection (`lr_prune`) are different
  approximations; the latter can change discontinuously with geometry.

Sources: [Henderson, Janesko & Scuseria, JCP 128, 194105 (2008)](https://pubmed.ncbi.nlm.nih.gov/18500854/);
[Furness et al., r²SCAN](https://doi.org/10.1021/acs.jpclett.0c02405);
[Ren et al., rSE](https://doi.org/10.1103/PhysRevB.88.035120);
[Lee & Head-Gordon, κ regularization](https://doi.org/10.1021/acs.jctc.8b00731).
The combinations and trials here are not the published functionals.

### 1.1 Screened energies (opt-in)

```python
from loupdft.tenxc import TenXC

tx = TenXC.screened(mol)  # closed-shell PySCF molecule; supply the orbital basis
tx.kernel()
```

The ordinary constructor keeps its chemistry. This preset was evaluated with
def2-TZVP, def2-universal-jkfit, grid level 3, μ=0.42 bohr⁻¹, sr-r²SCAN,
full LR exchange, zero SR exact exchange in SCF and 50% in the target,
with half-scaled SR correlation. Freeze the core for dRPA/OS; prune LR
shells at 10⁻⁶, not the separate erfc fit. All fits use stored dense tensors
on one device (current by default, first explicit response ordinal otherwise).
No direct, COSX, rings, κ, hook, automatic
even-tempered substitution, open shells or post-SCF forces. For fine-grid
double SCF set `coarse_grid_level=None, single_switch=None`; use `rpa_f32=False`
for double correlation products.

With fixed screening strength **t=0.75**, replace LR dRPA by
$E_\mathrm{dRPA}(t\Pi)/t^2$. Keep the unscaled LR OS contribution in
$[OS(\mathrm{full})-OS(\mathrm{LR})]/2$ and add `e_c_pure_sr` =
$-OS(\mathrm{erfc})/8$. Add `e_c_ueg` =
$\int \rho[\epsilon_\mathrm{LR}(r_s,\mu)-\epsilon_\mathrm{LR}(t r_s,\mu/t)]\,d^3r$
using the existing LR attenuation times [PW92, Table I, RPA](https://doi.org/10.1103/PhysRevB.45.13244).
These energy corrections do not change the SCF or singles potential. They
do **not** enforce a total uniform-gas identity.

**Selection evidence, old quadrature, not a merged rerun.** Ten exploratory
reactions preceded locking t, without retuning the earlier frozen screen.
On seven reserved reactions (HAL59 19/21, AL2X6 1/2, BHROT27 1/5, BHDIV10 10),
five improved. Parent → screened MAE (kcal/mol) was 1.5575 → 1.4354 per
reaction and 1.5108 → 1.3475 with equal family weights; worst absolute
error 4.3754 → 3.8366. Most gain came from AL2X6 2 and BHDIV10 10.
HAL59 worsened 0.8258 → 0.8978 (21 worse by 0.169). Two of three separate
S66 checks (33/45/59) improved; MAE 0.6773 → 0.6438, not broad parity.
Warmed mirrored ABBA/BAAB on murphy with Ozaki **on**: alanine wall time
1.8090 → 2.0906 s (+15.6%); sampled memory 5201 → 5459 MiB.

**Fresh chemistry check — gate failed.** At `5b3c193`, the unchanged §2
parent settings and `TenXC.screened` were evaluated with the same active-gap
rules, def2-TZVP and Ozaki on. The preregistered panel comprised 27 systems
and 11 reactions from six GMTKN55 families (FH51 30/33/49, TAUT15 12/14,
INV24 2/7, ADIM6 1, RG18 2, PNICO23 2/4). Seven errors fell; MAE changed
from 1.6719811 to 1.6447524 kcal/mol, but the worst absolute error rose
from 3.69061 to 4.01561 and inversion-barrier MAE from 2.87573 to 3.22497.
Both models underbound all four interactions. Keep screening opt-in; the
mean improvement does not establish generalization. A separate pure-OS
uniform-gas restoration was rejected from earlier diagnostics, not used here.

### 1.2 Integration over the active spectrum

Let $a,b$ be the actual minimum and maximum occupied-to-virtual gaps
after core removal. No gap floor is used. At the Phase 2 budget (10 Laplace
+ 20 frequency nodes), approximate $1/D$ for $D\in[2a,2b]$ by the positive
sum $\sum_i w_i e^{-u_i D}$. On an equally spaced Jacobi grid from 0 to K
with complementary modulus $a/b$, use rates $r=1/\mathrm{dn}$ and
$A_{ii}=r_i/2$, $A_{ij}=\sqrt{r_i r_j}$ below the diagonal, zero above.
For eigenpairs $(s_i,v_i)$ of $AM+MA^T=I$ (diagonalize M),
$u_i=s_i/(2a)$ and $w_i=v_{0i}^2\exp(r_0s_i)/(2a r_0)$.
At high orders the first rate is capped to control roundoff.
Frequency nodes use Jacobi midpoints with complementary modulus $a/(2b)$,
$\omega=a\,\mathrm{sn}/\mathrm{cn}$, weight
$(K/N)a\,\mathrm{dn}/\mathrm{cn}^2$. The factor two allows for collective
modes; it is not a bound. The κ rule is unchanged; LR OS still reuses the
dRPA response. See [Golub & Welsch](https://doi.org/10.1090/S0025-5718-69-99647-1)
for spectral quadrature, [DLMF §§22.4, 22.13](https://dlmf.nist.gov/22.4)
for Jacobi functions and Eshuis et al., *JCP* **132**, 234114 (2010) for RPA.

Absolute FP64 OS errors against independent canonical RI (µEh): H₂ at
10 Å 28.682 → 0.000327, 11 Å 12.703 → 0.000002; frozen-core water/TZVP
0.470 → 0.01175. Warm mirrored FP64 water median setup plus correlation
7.483 → 7.257 ms. These are numerical convergence checks, not improved
dissociation chemistry. For gap ratio 10⁴ the worst sampled relative
denominator error was 0.00257 with 10 nodes vs 8.82×10⁻⁹ with 24.
Broad spectra need convergence checks; the fixed screened preset cannot
vary these counts.

### 1.3 Signed τ product (Ozaki off)

Full mode-0 double meta-GGA potentials can use a split symmetric τ product
when the device FP64 ratio is ≥16, neither Ozaki nor GEMM emulation is active,
and a block has ≥96 active AOs and ≥4 points per active AO. Incremental and
reference products retain their reduction order. Warmed same-process
ABBA/BAAB means on murphy (four CPU threads, §2 controls, Ozaki **off**):

| System | Wall (s) | SCF (s) | Cycles | Absolute ΔE (Eh) |
|---|---|---|---|---|
| Alanine | 2.12510 → 1.89949 (−10.62%) | 1.44065 → 1.29003 | 17 → 17 | 5.70×10⁻¹¹ |
| Ethanol, 129 AOs | 0.59929 → 0.58102 | 0.34250 → 0.33023 | 11 → 11 | 3.13×10⁻¹³ |

Alanine gap change: 2.11×10⁻¹⁵ Eh. Host DF without AO caching took 10 cycles
both ways (|ΔE| 1.71×10⁻¹³ Eh); fine-only FP64 SCF took 9 (2.27×10⁻¹³ Eh).
Small methanol was unchanged (0.37685 → 0.37637 s), as were water, F₂,
Li₂ at 4 Å and H₂ at 3/10 Å. No default-Ozaki speedup is inferred.

### 1.4 Response placement and cost

`TenXC`, `TenXC.screened` and `DensityFit.ri_drpa` accept `response_gpus`.
Omit it to keep current-device TenXC and its automatic streaming policy.
`tx = TenXC.screened(mol, response_gpus=[0, 1])` followed by `tx.kernel()`
requests two ordinals **only for correlation**. SCF and stored dense fits
stay on the first ordinal, which must own the fit. The root transforms
$B_{P,ia}$ once per leg; ranks on its card share it, others copy it (possibly
driver-staged). Ranks integrate disjoint contiguous node ranges, then sum
energies before screened normalization. No NCCL reduction is required.
Inspect `tx.response_layout` for device counts, precision, partitions and
whole-leg wall time; root phase timings are not summed worker times.

Even an explicit single rank requires an in-core response at the requested
precision, not a streaming or lower-precision fallback. Allow space for the
transition tensor, response matrices and scratch per worker. The conservative
preflight counts colocated workers together, excludes cached arenas from
free space and reserves at least 1 GiB or 10% per card, whichever is larger.
Use 1–1024 ranks, with at least one node per rank **in each leg** (at most
10 ranks for screened). Explicit placement excludes exchange rings; multiple
ranks also exclude custom Ozaki slices and `LOUPDFT_GTO_GEMM_EMU`. Automatic
Ozaki selection uses each device's own FP64 ratio; explicit on/off controls
and ROCm policy are unchanged.

Screened OH⁻/def2-SVP on one RTX A4000 (`38a13c0`): three colocated ranks
split the 20 frequencies 6/7/7 and each 10-node OS leg 3/3/4. Maximum
component differences from one rank were 1.39×10⁻¹⁷ Ha with FP32 products
and 3.47×10⁻¹⁸ Ha with FP64. This tests partitioning, **not** physical
peer transport or scaling. See [the benchmark command](../PLAN.md#153-current-single-card-evidence-and-tenxc-response-use).

**Same screened model, faster fits** (`4226dbf` vs `5b3c193`). Rys coefficients
are immutable and shared on the host; no GPU pointers are retained in the
table. Dense three-centre shell pairs are grouped within angular-momentum
prefixes. On murphy (Xeon w5-2565X, four CPU threads, RTX 4000 Ada, sm_86
binary), warmed mirrored ABBA/BAAB alanine MMFF/def2-TZVP constructor plus
kernel, excluding molecule creation and release: Ozaki on 2.08846 → 1.94912 s
(15 cycles, sampled maximum 5577 MiB both), off 2.20758 → 2.06301 s (17
cycles). Energies matched bitwise. Cold processes with Ozaki on: 2.41950 →
2.27415 s; warmed ethanol: 0.86559 → 0.78225 s. The branch passed 141
Gaussian caller tests and a 12-thread host first-use check. These are not
measurements of distributed response.

**Historical controls for §§2–4:** these are `3a5ee23`-era numerical settings,
including the old mapped quadratures and gap clamps. They have not been
reproduced with the rules in §1.2.

## 2. Phase 2 direct validation

Fixed before scoring the completed panels: def2-TZVP, def2-universal-jkfit,
no spectral compression, no hook, 80-cycle limit, energy tolerance 1e−9 Eh,
commutator tolerance √1e−9. Other arguments to `TenXC(mol, **kw).kernel()`:

```python
kw = dict(omega=.42, a_lr_scf=1., a_sr_scf=0., a_sr=.5,
          sr_x="r2scan", sr_corr="drpa", c_sr_scale=.5, c_sr_os=.5,
          sr_mp2_mode="sr_cross", kappa=0., frozen_core=True,
          lr_prune=1e-6, rpa_f32=True, nomega=20, n_laplace=10,
          grid_level=3, coarse_grid_level=0, single_switch=.01, xring="none")
```

`a_sr_scf=0` is deliberate: this is direct cheap-reference SCF with target
post-processing, not the `a_sr_scf=.5` orbital variant. Every system below had
a converged SCF and finite correlated energy. `LOUPDFT_OZAKI=1` in the panel
environment; `rpa_f32` requests single B_ov and response products, not a
guarantee of double precision from integer slicing. Double log determinant
and scalar accumulation. Native CUDA on murphy (sm_89: G2RC/DARC/Be₂ and
odd S66) and coraline (sm_86: ISO34 and even S66). Sum of per-system wall
times, not parallel elapsed time or a hardware comparison.

[GMTKN55](https://github.com/grimme-lab/GMTKN55/tree/8d485b37a1ca8837e395042671ca5ba4e0714691)
([Goerigk et al.](https://doi.org/10.1039/C7CP04913G)): closed-shell filter,
charge/spin from metadata, `struc.xyz` checked against `coord` (<2e−11 Å),
`.res` stoichiometry. Error = 627.5094740631 × ΣνE − reference in kcal/mol.

| Family | Systems | Reactions | Cycles | Sum s | MAE | Signed mean | RMS | Largest signed error (index by absolute error) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G2RC, previously seen |47|25|5–18|23.95|3.5512|+1.9387|4.3613|+9.5948 (15)|
| DARC, previously seen |22|14|9–18|65.14|1.3640|+1.3640|1.4239|+1.8677 (6)|
| ISO34 |63|34|9–16|120.19|0.8525|−0.5225|1.2159|−3.5889 (27)|
| S66 |198|66|8–25|477.30|1.0355|−1.0239|1.1874|−2.2428 (34)|

ISO34 and S66 extend the earlier six-family screen, but partial frozen runs
already existed. Not blind or independent test sets. The closed-shell filter
left only Be₂ in W4-11 (−3.7698 error); no W4-11 coverage claim.

**S66 counterpoise spot checks** (Boys–Bernardi, *Mol. Phys.* **19**, 553–566, 1970).
With both dimer grids fixed and counts, charges, auxiliary fits and coordinates checked,
we added Σ(E_fragment in dimer basis − E_isolated fragment) at the AB geometry to the
supplied binding, retaining monomer deformation. Signed errors (kcal/mol), raw → corrected:
TZVP 01 water +0.1283 → −0.5771, 30 benzene–ethene −0.9519 → −1.4407 (binding −0.0107),
51 ethyne −0.3832 → −0.5626; SVP 01 water +1.9824 → −0.7979. Water’s basis separation
fell from 1.854 to 0.221. This includes auxiliary-basis effects, not a CBS estimate or
default correction. Substituting ghost fragments directly for relaxed monomers would also
change geometry. Panel unchanged; see `counterpoise42/`, `.tmp_o/p2_cp*.py` and
`.tmp_o/cp42*.log` under the §8 directory on coraline.

Direct records used the corrected native kernel before final wrapper
cleanup and extra guards. S66 01A repeated on the final code at
−76.360790977378 Eh (zero difference at stored precision); this spot
check is not a second run of all panels.

The original `bench_phase2.py` (SHA-256 `d2851a534caf4b95965cc753ced95fa604efc8ae113af84eb37bbb484853842e`)
and `res_p2_*.json` were preserved. Saved systems: DARC 22/22, G2RC 30/47,
ISO34 15/63, S66 30/198, W4-11 2/2. Those were **frozen-orbital screens**:
unit SR correlation weight in SCF, different post-hoc weights; the r²SCAN
screen recomputed target singles but the HJS reweight did not. No saved SCF
convergence flag and an inconsistent finite-μ derivative. The old DARC MAE
0.7191 and first ten S66 MAE 0.3228 are not the performance of the variant
above. Do not mix the files or interpret the changes as one-parameter effects.

### S66: positive binding convention and signed decomposition

All 66 entries have weights `(+1 A,+1 B,−1 AB)` and positive reference
magnitudes matching the order in [Řezáč, Riley & Hobza, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC3152974/table/tbl2/).
These are the three construction groups, **not** SAPT-derived labels; the
last group is called “others” in the paper. Negative residual = underbinding.
Means from the existing direct records in kcal/mol. Base = total less the
three reported post-SCF components, not the cheap SCF energy. OS already
includes 0.5. SD is population SD of signed errors; r is Pearson(error, ref).

| IDs | Ref | Base | rSE | dRPA | OS | Total | Signed mean ± SD | MAE | r | Under |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–23 H bonds |8.907|6.485|+.013|+1.391|+.230|8.120|−.787 ± .692|.809|−.903|20/23|
| 24–46 dispersion |3.640|−1.976|+.004|+3.282|+.867|2.177|−1.463 ± .356|1.463|−.609|23/23|
| 47–66 mixed |3.613|.430|+.003|+1.945|+.443|2.822|−.791 ± .396|.804|−.273|18/20|
| All |5.467|1.702|+.006|+2.218|+.517|4.443|−1.024 ± .601|1.035|−.344|61/66|

Not a constant offset: H-bond errors span −2.211 to +.128 and grow more
negative with reference binding; dispersion is systematically low (−2.243
to −.952). Mixed spans −1.463 to +.072. These components are contributions,
not component errors against a reference decomposition. No counterpoise or
CBS limit: even water #1 changes by −1.854 kcal/mol between the two bases in
§4. That example cannot establish a basis correction for the family.

## 3. Numerical controls and time

**Alanine only**, `alanine_mmff.xyz`, 228 AOs, murphy RTX 4000 Ada,
four CPU threads, `LOUPDFT_OZAKI=0`. Same physical settings as §2 throughout.
A = `lr_prune=0, rpa_f32=False, coarse_grid_level=None, single_switch=None`;
C = A with `lr_prune=1e-6`; D = C plus `rpa_f32=True`; B = D plus level 0
and `single_switch=.01`. Wall is construction through `kernel()` including
DF builds and post-SCF. A/B warmed ABBA then BAAB, means of four each;
C/D single diagnostic observations. Device-used MiB sampled every 25 ms
(NVML; no other compute process), not allocator high-water marks.

| Control | LR aux | Cycles | SCF s | dRPA+OS s | B_ov s within correlation | Wall s | Sampled peak MiB | ΔE vs A (µEh) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A |582|11|3.667|.297|.0193|4.626|5341|0|
| C |429|11|3.581|.201|.0168|4.431|5113|+.646|
| D |429|11|3.583|.034|.0027|4.268|5199|+.658|
| B |429|17|1.439|.034|.0020|2.125|5199|+.740|

A = −323.396406020742 Eh; B = −323.396405280710 Eh. This measures a
numerical bundle, not a general speedup or a bound on reaction errors. B_ov
is not the dominant cost here. The old **365.53 s** ala8 run in §7.3 used an
older physical baseline, not a same-method control.

- **Retained FP32 transform:** write batched products into the final auxiliary
  stride. At the same converged frozen-core alanine orbitals, full fit, one
  response node, ABBA/BAAB × 20 calls per block, old/new median B_ov per block
  .681–.686/.565–.568 ms, response energy −.6548416135412788 Eh on both,
  5645 MiB with both fits resident. Microbenchmark only, not a physical energy.
- **Not retained: fused final LR K and B_ov.** B settings except `rpa_f32=False`,
  `LOUPDFT_GTO_HOST_B=1`, `LOUPDFT_GTO_HOST_WORK=1`, `LOUPDFT_GTO_UNPACK_MB=16`,
  `LOUPDFT_GTO_B32CACHE=0` (zero resident LR columns). Same final orbitals;
  for each P, `T=B_P Cocc`, add `2 T Tᵀ` to K and retain `Cvirtᵀ T` excluding
  core columns before discarding T. No stale iteration reuse. Warm ABBA/BAAB
  means 2.478→2.471 s, 7279 MiB both, max |ΔK| 6.66e−16, same reported
  −323.396405280010 Eh. LR correlation moved into the final SCF build;
  its isolated timer would overstate savings. Forced streaming is not a
  memory-capacity test on a large molecule. Insufficient end-to-end benefit.
- **Incremental XC:** LiH/cc-pVDZ, grid 1, μ=.42, independent density scaling
  and finite occupied–virtual rotation. At 1e−3 rad the mode-3 r²SCAN/dRPA
  correlation AO extreme was 2.20e−8 Eh; |ΔE| 6.3e−14, maximum commutator
  change 9.8e−12 and occupied–virtual projection 2.3e−11 Eh. Test both
  projections below 1e−9 (vs SCF threshold 3.16e−5), matrix below one
  absolute FP32 epsilon on this fixture, and mode-2 matrix below 2e−9.
  Not a uniform AO accuracy guarantee: at .01 rad the AO extreme was
  1.17e−6 but the commutator change was 5.63e−10. Final energy uses a
  fresh full evaluation.
- **Final regression gate:** 50 passed on coraline (sm_86) for
  `tests/test_tenxc_v3.py tests/test_gto_integrals.py`. CUDA sm_86/sm_89
  and HIP gfx90a,gfx942,gfx1100 compiled and linked; HIP not run on hardware.
- **Mixed quadrature:** κ=0, no rings, full OS via Laplace 10 but LR OS
  reused from 20 frequency nodes. Restricted H₂/def2-SVP, §2 except FP64
  response and Ozaki off. At R=.741, 3, 6, 10 Å the scaled difference
  differed from a common 96-node frequency rule by +.212, +4.405, +14.921,
  +28.682 µEh. At 11 Å (fine grid only, no single switch, gap .048108 Eh
  clamped to .05 **for node choice**), mixed −.2467405641, common Laplace
  10 −.2467449664, common frequency 20 −.2467532715, both 96-node rules
  −.2467532667 Eh. At 14 Å the cheap SCF failed after 80 cycles; excluded.
  Stretched restricted H₂ diagnoses quadrature, not accurate dissociation.

## 4. Paired orbital, basis and correlation trials

Exploratory paired checks, not a tuning set. Fixed geometries; all ten
`.res` systems verified `(charge,spin)=(0,0)`. Signed errors vs reference
(kcal/mol). Cheap = §2 except def2-SVP; TZ = cheap with def2-TZVP only;
update = diagonalize the target Fock once after cheap SCF (**not** converged
target SCF), rebuild base, gaps, correlation and remaining rSE once.
Target = direct `a_sr_scf=.5` SCF. κ = cheap with κ=1.45 only; matched =
same κ=1.45 with §5 correction in both energy and potential.

| Reaction indices, signed combination | Ref | Cheap | Update | Target | TZ | κ | Matched |
|---|---:|---:|---:|---:|---:|---:|---:|
| G2RC #2: 104−40−1 |−2.26|+3.201|+2.096|+2.206|+4.441|+1.580|+1.925|
| ISO34 #1: P1−E1 |1.49|+.839|+.735|+.788|+.646|+.640|+.611|
| BHPERI #1: TS1−Cyclobutene |35.30|+5.710|+6.022|+6.086|+3.417|+7.790|+7.261|
| S66 #1: 01A+01B−01 |4.92|+1.982|+1.920|+1.894|+.128|+1.945|+2.030|

Coraline, sum of per-system wall s / maximum sampled MiB per variant:
cheap 4.90/3075, update 4.39/3075, target 3.60/3087, κ 4.03/3075,
matched 4.38/3075. Single passes include first-use cost and duplicate
diagnostic K/XC setup on cheap and update, not optimized strategy timings.
TZ reused §2 records where available (both hosts); no comparable peak.

Measure semicanonical target `||Fov||F/√nocc` and
`√[Σia |Fia|²/(εa−εi)/nocc]` on cheap orbitals. Spearman correlations
with absolute **molecular** cheap−target deviations were 1.00/.90 for
G2RC+ISO34 (5), −.50/1.00 for BHPERI+S66 (5), 1.00/.50 for three
diatomics, .659/.637 pooled. H₂ at 3 Å and Li₂ at 4 Å have gaps .205/.150
Eh but weighted diagnostics .0160/.0044 and deviations −2.826/−.0045
kcal/mol; F₂ at 1.42 Å has gap .639, diagnostic .0093, deviation −8.355.
One update reduced mean absolute molecular deviation from target 5.612→.183
kcal/mol over 13 systems. That does **not** imply lower reaction errors,
as the barrier illustrates. No threshold, automatic update or recommendation.

## 5. Matched uniform-gas correlation trial

Isolated unpolarized calculation at μ=.42, κ=1.45, `c_sr_scale=c_sr_os=.5`.
Integrate LR dRPA using the imaginary-frequency Lindhard response and
`4π exp(−q²/(4μ²))/q²`. For OS use the difference of squared interactions,
not squared erfc. With `x=q/kF`, longitudinal projections `z,z′` on opposite
axes from `max(−1,−x/2)` to 1, transverse area/π `A=min(1−z²,x²+2xz)`,
`d=x(x+z+z′)` and `D=kF²d`, integrate

`−3/(8π²) ∫ dx dz dz′ A(z)A(z′) [1−exp(−q²/(2μ²))] [1−exp(−κD)]²/(x²d)`.

No unregularized metallic MP2. Add only the missing energy per particle
`δ=.5(PW92 + fitted LR) − numerical LR − .5 OS` to the **total**, not an
extra full complement. Include `δ + ∂δ/∂lnρ` in the local potential.
[Lindhard (1954), K. Dan. Vidensk. Selsk. Mat. Fys. Medd. 28, 8](https://www.osti.gov/biblio/4405425);
[Perdew & Wang (1992)](https://doi.org/10.1103/PhysRevB.45.13244).

| rs | LR fit | LR numerical | OS | δ | ∂δ/∂lnρ (Eh) |
|---:|---:|---:|---:|---:|---:|
|1|−.0134654|−.0133904|−.0487549|+.0011483|+.0018040|
|2|−.0196666|−.0196722|−.0206831|−.0021993|+.0008055|
|4|−.0256191|−.0255289|−.0047745|−.0008266|−.0018268|

Finite cutoffs `q/kF≤300` (LR), `ω/(q kF)≤320`, `q/kF≤200` (OS).
Piecewise 12 vs 20 point rules on eight radii .1–50 differed by up to
6.95e−7 Eh, log-density derivative vs finite differences ≤1.71e−12.
161-point log-rs Hermite interpolation (.01–100) vs 20-point integration on
seven interior radii: max 3.27e−9/2.98e−8 Eh for value/derivative. CPU table
experiment .47 s; molecular fixed-μ derivative residual ≤4.5e−12 Eh.
Against identical κ controls the signed shifts were +.345, −.028, −.529,
+.085 kcal/mol in §4 order. Two better, two worse. Finite integration and
interpolation plus a local extension to molecules, **not** an exact model;
not retained.

## 6. Exchange and derivative trials

### Iso-orbital spin gate

Trial local hybrid in conventional erfc exchange-hole gauge, spin-scaled
semilocal exchange. Add `(1−a_sr) f (eHF,sr−eSL,sr)` with
`f=ζ² (τW/τ)² ρ/(ρ+1e−5)` and differentiated gate. Energy density gauge
matters ([Jaramillo, Scuseria & Ernzerhof, JCP 118, 1068 (2003)](https://doi.org/10.1063/1.1528936)).
Native endpoint trial with host grid erfc oracle: def2-SVP, grid 3, μ=.42,
HJS, `a_sr=a_sr_scf=0, a_lr_scf=1, sr_corr="sr_pbe"`, no one-electron
correlation. Use **E_scf**, not E_tot. For a real one-electron orbital
ζ²=τW/τ=1; differentiate both exchange-hole legs and the density damping.
Restricted neutral H₂ has zero gate by symmetry, so omitted it analytically;
not an independent implementation test. No partially polarized native SCF.

| Energy difference, kcal/mol | Off | On | PySCF UHF (exact finite-basis 1e) |
|---|---:|---:|---:|
| H₂⁺−H, 1 Å |−64.894|−62.904|−62.928|
| H₂⁺−H, 3 Å |−21.559|−7.738|−7.757|
| H₂⁺−H, 5 Å |−15.357|−.275|−.287|
| HeH²⁺−He⁺, 5 Å |+66.40524|+66.40544|+66.40525|

He population >.99999999 already; the separated ion pair worsened slightly.
Neutral H₂ energies −1.1675332034/.741 Å and −.8814849306/3 Å (Eh).
Coraline, H₂⁺ at 5 Å: off/on kernel wall .136/.199 s, 2609/4137 MiB;
directional derivative residual 6.1e−13 Eh. Not a general CT solution.

Independent CPU partial-spin oracle (leto): three-electron doublet determinant
at 96 bohr, one transferred orbital between frozen ROHF fragment spaces,
direct spin-resolved erfc grids, four-center LR, no correlation, no ensemble
and no model SCF. Own-endpoint chord deviations at half transfer (mEh):

| SR model | Li + H⁺ → Li⁺ + H | He₂⁺ | Li transfer endpoint error vs relaxed def2-SVP FCI |
|---|---:|---:|---:|
| HJS a=0 |−11.9168→−.5947|−72.3195→−63.9584|+1.7266→+2.1842|
| r²SCAN a=.5 |−4.1526→−.0350|−29.5684→−30.1788|−3.9691→−.2453|

He₂⁺ midpoint ζ²=1/9 even though τW/τ=1. LiH⁺ at 4 bohr, independent
α/β directional checks ≤1.65e−11 Eh/rad. 128-bohr denser grid confirmed
the trends; 32 bohr excluded after failed spin count. Do not promote.

### Tier-1 derivative cross-check, not post-SCF forces

Independent integration trial on trillian, asymmetric H₂O/def2-SVP,
grid 3, universal JK fit, μ=.42, `a_lr_scf=1, a_sr_scf=0, c_sr_scale=.5,
sr_corr="drpa", lr_prune=1e-6`, no coarse or single switch. Host three-center
and metric derivatives, Pulay, moving grid/Becke and τ on the corrected GPU
state. Fixed shells, Richardson h=.002/.001 bohr: HJS analytic −.023015853830
vs displaced −.023015853779, r²SCAN −.010873035225 vs −.010873035147
Eh/bohr. Re-pruning at +.002 bohr added one O s shell (92→93 functions);
errors rose to 1.55e−5 for both. Freeze pivots for derivative checks.
No gradient interface or force accuracy claim follows from this one direction.

## 7. Historical data, not Phase 2 controls

The following tables retain earlier measurements and labels from `cb627cf`.
They have not been independently repeated here; extrapolations to other GPUs,
guaranteed precision, exactness and universal speed or accuracy claims do not
follow from them.

### 7.2 Earlier comparisons with PySCF CCSD and CCSD(T)

All numbers below are **real measured LoupDFT GPU (`TenXC-v3` physical baseline, $\mu = 0.42\ \text{bohr}^{-1}$, ZERO ML residual)** vs. PySCF `PBE`, `PBE0` (LoupDFT `NativeRKS`), `r2SCAN`, `CCSD`, and `CCSD(T)` in `def2-TZVP` (`aug-cc-pVTZ` for $\text{Ne}_2$, `cc-pVTZ` for $\text{H}_2^+$).

#### Table 7.2a — Closed-Shell Reaction Energies (`def2-TZVP`, kcal/mol; errors vs. `CCSD(T)`)

| Reaction | PBE | PBE0 | r2SCAN | TenXC-v3 ($a=1$) | TenXC-v3 ($a=0$) | TenXC-v3+SOSEX | TenXC-v3+AXK | CCSD | CCSD(T) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $\text{H}_2 + \text{CO} \to \text{H}_2\text{CO}$ | -12.08 (-8.90) | -12.19 (-9.02) | -10.03 (-6.85) | -10.80 (-7.63) | -11.04 (-7.87) | -10.27 (-7.09) | -10.29 (-7.12) | -3.55 (-0.38) | **-3.17** |
| $\text{N}_2 + 3\text{H}_2 \to 2\text{NH}_3$ | -41.67 (-12.70) | -47.32 (-18.35) | -41.65 (-12.67) | -46.11 (-17.14) | -44.97 (-16.00) | -45.66 (-16.69) | -45.60 (-16.63) | -31.85 (-2.88) | **-28.97** |
| $\text{CO} + 3\text{H}_2 \to \text{CH}_4 + \text{H}_2\text{O}$ | -67.54 (-10.81) | -72.75 (-16.02) | -67.38 (-10.65) | -71.37 (-14.64) | -70.50 (-13.77) | -70.78 (-14.05) | -70.75 (-14.02) | -59.34 (-2.61) | **-56.73** |
| $\text{CO} + \text{H}_2\text{O} \to \text{CO}_2 + \text{H}_2$ | -21.45 (-10.13) | -16.57 (-5.24) | -20.35 (-9.02) | -15.52 (-4.19) | -17.16 (-5.83) | **-15.07 (-3.74)** | -15.14 (-3.82) | -8.50 (+2.83) | **-11.33** |
| $\text{HCN} + 3\text{H}_2 \to \text{CH}_4 + \text{NH}_3$ | -79.24 (-9.57) | -86.16 (-16.48) | -80.27 (-10.59) | -85.26 (-15.58) | -83.60 (-13.92) | -85.02 (-15.34) | -84.92 (-15.24) | -72.87 (-3.19) | **-69.68** |
| $\text{C}_2\text{H}_2 + 2\text{H}_2 \to \text{C}_2\text{H}_6$ | -92.80 (-6.11) | -98.95 (-12.26) | -93.97 (-7.28) | -98.99 (-12.30) | -97.54 (-10.85) | -98.88 (-12.19) | -98.77 (-12.08) | -88.93 (-2.24) | **-86.69** |
| **MAE (kcal/mol)** | **9.70** | **12.89** | **9.51** | **11.91** | **11.37** | **11.52** | **11.49** | **2.35** | **0.00** |
| **RMSE (kcal/mol)** | **9.91** | **13.69** | **9.73** | **12.77** | **11.92** | **12.41** | **12.36** | **2.53** | **0.00** |

The historical mean improved relative to PBE0, not every reaction.
These six comparisons do not isolate an exchange-hole or orbital effect.

#### Table 7.2b — Non-Covalent Interaction Energies (kcal/mol, zero empirical D3/D4 dispersion)

| Dimer (Basis) | PBE | PBE0 | r2SCAN | TenXC-v3 ($a=1$) | TenXC-v3+SOSEX | TenXC-v3+AXK | CCSD | CCSD(T) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $(\text{H}_2\text{O})_2$ (`def2-TZVP`) | -6.065 | -5.894 | -5.942 | -6.098 | -6.231 | -6.233 | -5.253 | **-5.471** |
| $(\text{CH}_4)_2$ S22 $D_{3d}$ (`def2-TZVP`) | -0.117 | -0.067 | -0.316 | -0.231 | **-0.361** | **-0.365** | -0.364 | **-0.450** |
| $\text{Ne}_2$ ($3.1\ \text{\AA}$, `aug-cc-pVTZ`) | -0.128 | -0.079 | -0.153 | -0.027 | -0.063 | -0.063 | -0.150 | **-0.163** |

For the methane dimer the comparator matters: SOSEX/AXK are close to
CCSD, but both underbind relative to CCSD(T).

#### Table 7.2c — 1-Electron Self-Interaction Test: Stretched $\text{H}_2^+$ (`cc-pVTZ`, binding energy $E(R) - E(\text{H})$ in kcal/mol, correlation $E_c$ in mHa)

| $R$ (\AA) | Exact (UHF) | PBE | PBE0 | r2SCAN | TenXC-v3 (`lr-dRPA`) | TenXC-v3 (`+AC-SOSEX`) | TenXC-v3 (`+AXK`) | $E_c^{\text{lr-dRPA}}$ (mHa) | $E_c^{\text{dRPA+SOSEX}}$ (mHa) | $E_c^{\text{dRPA+AXK}}$ (mHa) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | **-63.86** | -67.36 | -66.61 | -66.78 | -64.56 | **-64.52** | -64.52 | -0.4066 | **+4.34e-16** | -0.0115 |
| 2.0 | **-31.95** | -51.95 | -46.36 | -47.10 | -42.97 | **-41.52** | -41.74 | -2.6566 | **+4.34e-16** | -0.3559 |
| 3.0 | **-8.41** | -44.61 | -34.63 | -37.52 | -26.98 | **-21.83** | -23.35 | -8.5512 | **-6.94e-15** | -2.4264 |
| 5.0 | **-0.37** | -50.43 | -37.08 | -43.10 | -27.71 | **-14.95** | -20.93 | -20.6762 | **+3.47e-15** | -9.5441 |

The cancellation reported for the LR correlation component does not cancel
the remaining semilocal one-electron self-interaction.

### 7.3 Earlier LoupDFT GPU timing on RTX 4000 Ada (`sm_89`)

Measured on `leto` (NVIDIA RTX 4000 Ada, 20 GB GDDR6, `sm_89`, `def2-universal-jkfit`, grid level 3 with coarse level 0 + FP32 incremental SCF, $N_\omega = 20$ Gauss–Legendre nodes; note another lightweight user process held 1.37 GiB VRAM throughout).

| Molecule (Basis) | Atoms | $N_{\text{AO}}$ | $N_{\text{aux}}$ | Mode | DF $J$ (s) | DF LR (s) | SCF (s) | RPA $B_{ia}$ (s) | RPA GEMM (s) | RPA Chol (s) | RPA Total (s) | rSE (ms) | **Total (s)** | Peak VRAM (MiB) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **alanine** (`def2-TZVP`) | 13 | 228 | 582 | **Ozaki INT8→FP64** | 0.06 | 0.40 | 1.43 | 0.02 | **0.08** | 0.07 | **0.17** | 69.3 | **2.49** | 7,397 |
| **alanine** (`def2-TZVP`) | 13 | 228 | 582 | Native FP64 | 0.07 | 0.52 | 1.42 | 0.02 | 0.22 | 0.07 | 0.32 | 110.5 | 2.80 | 7,399 |
| **caffeine** (`def2-TZVP`) | 24 | 494 | 1,242 | **Ozaki INT8→FP64** | 1.04 | 2.14 | 6.12 | 0.20 | **0.97** | 0.19 | **1.45** | 305.9 | **11.66** | 15,247 |
| **caffeine** (`def2-TZVP`) | 24 | 494 | 1,242 | Native FP64 | 1.05 | 2.15 | 8.50 | 0.22 | 4.52 | 0.19 | 5.00 | 176.0 | 17.46 | 15,247 |
| **caffeine** (`pcSseg-2`) | 24 | 644 | 1,242 | **Ozaki INT8→FP64** | 1.40 | 2.18 | 8.14 | 0.33 | **1.40** | 0.19 | **2.02** | 239.4 | **14.58** | 15,997 |
| **caffeine** (`pcSseg-2`) | 24 | 644 | 1,242 | Native FP64 | 1.42 | 3.70 | 11.66 | 0.40 | 6.04 | 0.17 | 6.72 | 293.4 | 24.43 | 15,997 |
| **ala4** (`def2-TZVP`) | 43 | 783 | 1,989 | **Ozaki INT8→FP64** | 3.00 | 6.74 | 20.53 | 0.83 | **4.22** | 0.46 | **5.82** | 496.6 | **37.68** | 19,567 |
| **ala4** (`def2-TZVP`) | 43 | 783 | 1,989 | Native FP64 | 3.12 | 8.08 | 34.09 | 1.35 | 29.22 | 0.41 | 31.30 | 382.9 | 78.04 | 19,567 |
| **ala8** (`def2-TZVP`, host-$B$ stream) | 83 | 1,523 | 3,865 | **Ozaki INT8→FP64** | 48.84 | 41.46 | 137.69 | 74.74 | **53.80** | **1.86** | **133.26** | 1113.3 | **365.53** | **15,673** |

The ala8 host-streaming record (−2050.614921 Eh, LR dRPA −.428348 Eh)
spent 74.74 s forming the occupied–virtual tensor vs 53.80 s in GEMM.
Do not compare this physical baseline to a different double hybrid.

### 7.5 Historical reference and screening tables

#### Table 7.5a — Helgaker `CCSD(T)/CBS` (`def2-TZVP→QZVP`, 9 Closed-Shell Reactions) & Stretched $\text{H}_2^+$ ($R = 5.0\ \text{\AA}$)

| Method (`def2-TZVP`, zero ML / zero D3) | CBS9 MAE (kcal/mol) | CBS9 RMSE | CBS9 MAX | $\text{H}_2^+$ ($5.0\ \text{\AA}$, exact `-0.37`) | $\text{H}_2^+$ $E_c$ (mHa) |
|---|---:|---:|---:|---:|---:|
| `PBE` | 3.69 | 6.21 | 17.00 | -50.43 | — |
| `PBE0` | 5.69 | 6.50 | 12.11 | -37.08 | — |
| `r2SCAN` | 3.38 | 5.71 | 15.89 | -43.10 | — |
| `TenXC-CHG(0)` (v3 baseline) | 5.13 | 5.94 | 11.06 | -27.71 | -20.68 |
| `L1-HJS(0)` (Lever 1 only) | 3.50 | 4.64 | 10.57 | -28.25 | -20.68 |
| `DH-1DH(0.50)+SOSEX` (`1-a^2 / a^2`) | 3.40 | 4.28 | 8.27 | **-7.66** | **+6.94e-15** |
| `DH-Lin(0.375)` ($\omega = 0.42$) | 3.34 | 4.35 | 8.65 | -11.47 ($a=0.25$) | **<1e-14** |
| **`DH-Lin(0.50, ω=0.50)`** | **3.12** | **3.97** | **7.23** | **-7.66** | **+6.94e-15** |

#### Table 7.5b — Historical six-subset screen, def2-TZVP, MAE in kcal/mol

The reported DH-Lin and Fast combinations were **frozen-orbital reweightings**
(`run_gmtkn55_fast.py`, `bench_fast_upgrades.py`), not separate self-consistent
runs at each weight. In particular Fast used HJS, `a_sr_scf=0`, unit SR
correlation weights in the parent and reweighted the energy without updating
singles. The PBE, PBE0, r²SCAN and parent baselines are separate comparisons.
The mean gives equal weight to six subsets, not 114 individual reactions.

| GMTKN55 Subset (Category) | $N_{\text{rxn}}$ | `PBE` | `PBE0` | `r2SCAN` | `TenXC-CHG(0)` | `L1-HJS(0)` | `DH-Lin(0.50)` | **`Fast-srCross(0.50,0.50)`** | **`Fast-srCross(0.50,0.60)`** | **`Fast-srPBE-Cross(0.50,0.50)`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`G2RC`** (Main-group thermochemistry) | 25 | 7.51 | 6.86 | 6.48 | 6.17 | 5.06 | **2.96** (`2.82` ω=0.5) | 3.95 (`3.51` @0.4) | 4.59 | 4.13 |
| **`DARC`** (Diels–Alder cycloadditions) | 14 | 6.39 | 3.01 | 3.49 | 8.21 | 5.95 | 2.94 (`2.77` srPBE) | **1.35** (**0.94** @0.4) | 1.75 | **1.19** |
| **`BHPERI`** (Pericyclic barrier heights) | 26 | 4.19 | 1.40 | 4.01 | 1.71 | 1.58 | 5.16 | 2.56 | **1.58** | 2.41 |
| **`CARBHB12`** (Carbene H-bonds) | 12 | 1.45 | 0.93 | 1.07 | 0.82 | 0.32 | 0.47 (`0.29` 1DH) | 0.32 | **0.23** | 0.29 |
| **`ACONF`** (Alkane conformers, no D3/D4) | 15 | 0.59 | 0.61 | 0.35 | **0.12** | 0.30 | 0.41 | 0.27 | **0.21** | 0.25 |
| **`S22`** (Non-covalent H-bond + $\pi$-stacking, no D3/D4) | 22 | 2.32 | 2.19 | 1.08 | **0.57** | 1.01 | 1.14 | **0.98** | **0.87** (`0.69` κ=1.45) | **0.88** |
| **6-Subset Unweighted Mean MAE (114 rxns)** | **114** | **3.74** | **2.50** | **2.75** | **2.93** | **2.37** | **2.18** | **1.57** | **1.54** | **1.53** |

### 7.6 Historical cross-model wall ratios, not numerical speedups

“Fast-Exact” below is an old label, not a statement of equivalence: HJS
`a_sr=.5, c_sr_scale=.5, c_sr_os=.6` with `a_sr_scf=.5`, all-electron
pure SR and frequency quadrature changed to `a_sr_scf=0`, frozen core,
SR+cross, Laplace, compressed LR and different slicing.

Measured on `murphy` (`0%` GPU utilization, `2 MiB` baseline VRAM, `def2-TZVP` / `def2-universal-jkfit`, `LOUPDFT_OZAKI=1`, $N_\omega = 20$):

| Molecule (Atoms, $N_{\text{AO}}$, $N_{\text{aux}} \to N_{\text{aux}}^{\text{lr}}$) | Variant | DF $J$ (s) | DF LR (s) | DF SR (s) | SCF (s) | `lr-dRPA` (s) | `OS-MP2` (s) | `rSE` (ms) | **Total (s)** | Cross-model ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **alanine** (13, 228, `582 → 376`) | `v3-DH` (old: 3-DF, all-e, 8-sl, 2×K) | 0.52 | 0.26 | 0.06 | 1.45 | 0.14 | 0.29 | 7.8 | **3.01** | 1.00× |
| **alanine** (13, 228, `582 → 376`) | **`v3-Fast-Exact`** (`sr_cross`, comp, FC, 5-sl, `a_sr_scf=0`) | 0.05 | 0.23 | **0.00** | 1.17 | **0.05** | **0.03** | 7.0 | **1.84** | **1.64×** (MP2 **9.7×**) |
| **caffeine** (24, 494, `1242 → 722`) | `v3-DH` (old: 3-DF, all-e, 8-sl, 2×K) | 0.86 | 1.18 | 1.56 | 6.74 | 1.18 | 1.37 | 58.2 | **13.31** | 1.00× |
| **caffeine** (24, 494, `1242 → 722`) | **`v3-Fast-Exact`** (`sr_cross`, comp, FC, 5-sl, `a_sr_scf=0`) | 0.87 | 1.34 | **0.00** | **4.33** | **0.35** | **0.34** | 31.0 | **8.00** | **1.66×** (RPA **3.4×**, MP2 **4.0×**) |
| **ala4** (43, 783, `1989 → 1193`) | `v3-DH` (old: 3-DF, all-e, 8-sl, 2×K) | 2.52 | 4.22 | 5.50 | 25.60 | 4.80 | 6.93 | 68.3 | **50.69** | 1.00× |
| **ala4** (43, 783, `1989 → 1193`) | **`v3-Fast-Exact`** (`sr_cross`, comp, FC, 5-sl, `a_sr_scf=0`) | 2.52 | 11.18 | **0.00** | **12.37** | **2.13** | **2.00** | 70.9 | **32.32** | **1.57×** (**SCF+Corr 2.26×!**) |
| **ala4** (43, 783, `1989 → 1193`) | **`v3-Fast-Kappa`** (`κ=1.45`, comp, FC, 5-sl, `a_sr_scf=0`) | 2.52 | 11.18 | **0.00** | **12.35** | **2.13** | 5.43 | 72.0 | **35.70** | **1.42×** |

---

## 8. Evidence locations

Under `/mnt/homes/zwingel/loupdft/tenxc-v3-p2`: `direct42/` (per-molecule
direct results), `study42/` (paired variants), `.tmp_o/{fast,host}_trial.jsonl`
(timings), `.tmp_o/p2_{direct,results,components,lab,metrics,ueg,quad,spin,timing,transform,budget}.py`
(experiment drivers). Earlier `bench_phase2.py` and saved `res_p2_*.json`
are distinct from the direct evaluation. Independent trials under
`/mnt/homes/zwingel/loupdft/tenxc_spin_o_d7f39` and `tenxc-grad-5.PnF4ub`.
Screened selection and molecule records: `tenxc-v3-p2/screen42/{held,linked}/`
under `/mnt/homes/zwingel/loupdft/`; selection SHA-256
`8dc19254858c105a5eb2b8ea3219a16d486599ea155a1cbf624faa4f6f18bf27`.
Signed τ study: `tenxc-scf-3a5ee23/native_*.log` under the same root.
Fresh panel: `tenxc-v3-p2/screen42/chem11/{register.json,results.log,hashes.sha256}`,
registration SHA-256 `3db7e590d465bc6b05015beb2c8586ddd0b59e95c91b2ffa5a2178fab64bba85`.
Older diagnostic: `tenxc-v3-p2/screen42/pure_ueg/`. Fit timings and controls:
`tenxc-cost-5b3c193/{controls.json,on.log,off.log,cold.log,sync.log,concurrent.log}`.
These are research artifacts, not installation dependencies or public options.
No timings on H100, B200 or HIP are inferred from the Ada records.
