# Python API

Generated from the source docstrings of the `loupdft` package. Importing `loupdft` also re-exports `LoupDFTError`, `cached_devices`, `release_cached_devices`, and `version` from `loupdft._lib` at the package top level.

!!! note "Internal NumPy reference (`loupdft.pyref`)"
    The subpackage `loupdft.pyref` implements an explicit dense-matrix NumPy reference (basis, Ewald, fields, XC, Hamiltonian, UPF reader, and direct Sternheimer NMR) used exclusively as the operator-level oracle in `tests/`. It is intentionally omitted from the user API reference below; see [Oracle Verification](../verification.md).

## Plane-Wave Core

Periodic Kohn-Sham SCF, slab electrostatics (`dipole_correction`, `coulomb_truncation="2d"`), crystal GIPAW NMR (`System.nmr()`), periodic rVV10 (`System.rvv10()`), and Periodic EXX / GKS / TenXC through v8 (`System.exx()`, `System.tenxc()`, `System.tenxc_v4()`, `System.tenxc_v5()`, `System.tenxc_v6()`, `System.tenxc_v7()`, `System.tenxc_v7_tm()`) are exposed on `System` and the ASE `LoupDFT` calculator.

::: loupdft.system.System
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.system.split_params
    options:
      heading_level: 3

::: loupdft.system.band_gap
    options:
      heading_level: 3

::: loupdft.calculator.LoupDFT
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.dispersion.available
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.dispersion.d3
    options:
      heading_level: 3

::: loupdft.hooks
    options:
      heading_level: 3

## Derived Workflows

::: loupdft.phonons
    options:
      heading_level: 3

::: loupdft.elastic
    options:
      heading_level: 3

::: loupdft.folding.Folding
    options:
      heading_level: 3

::: loupdft.folding.find
    options:
      heading_level: 3

::: loupdft.folding.calculate
    options:
      heading_level: 3

::: loupdft.concurrent.label
    options:
      heading_level: 3

::: loupdft.concurrent.map_concurrent
    options:
      heading_level: 3

::: loupdft.qe
    options:
      heading_level: 3

## Molecular GTO & Geometry Optimization

Native GPU Gaussian-basis density fitting (`DensityFit`), closed-shell (`NativeRKS`) and open-shell (`NativeUKS`) Kohn-Sham SCF (including `r2SCAN`, `c-r2SCAN0`, and native VV10), analytic nuclear gradients (`nuc_grad`), multi-GPU placement helpers (`parse_gpus`, `mgpu_arena_gib`), ASE geometry optimization (`NativeCalculator`, `optimize`), and standalone molecular labeling (`MolecularDFT`).

::: loupdft.gto.DensityFit
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.gto.shells_from_mol
    options:
      heading_level: 3

::: loupdft.gto_scf.NativeRKS
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.gto_scf.NativeUKS
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.gto_grad.nuc_grad
    options:
      heading_level: 3

::: loupdft.gto_grad.becke_radii_table
    options:
      heading_level: 3

::: loupdft.gto_mgpu.parse_gpus
    options:
      heading_level: 3

::: loupdft.gto_mgpu.mgpu_arena_gib
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.molecular_opt.NativeCalculator
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.molecular_opt.OptResult
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.molecular_opt.build_mol
    options:
      heading_level: 3

::: loupdft.molecular_opt.optimize
    options:
      heading_level: 3

::: loupdft.molecular_opt.optimize_many
    options:
      heading_level: 3

::: loupdft.molecular_opt.optimize_shielding
    options:
      heading_level: 3

::: loupdft.molecular.MolecularDFT
    options:
      heading_level: 3
      show_root_full_path: true
      show_if_no_docstring: true

::: loupdft.native_molecular.MolecularDFT
    options:
      heading_level: 3
      show_root_full_path: true
      show_if_no_docstring: true

## Solvation & Polarizable Embedding

GPU implicit continuum solvation (SwIG C-PCM / COSMO / IEF-PCM / SS(V)PE, SMD, and $O(N)$ ddCOSMO / ddPCM), variational Thole-damped Polarizable Embedding, Gaussian-smeared one-electron external potentials, and spin-dipole hyperfine integrals. See [Solvation, Embedding & QM/MACE](../guide/solvation-and-qmml.md) and [Solvation & QM/MACE Sources](../PAPER_SOURCES_SOLVATION.md).

::: loupdft.solvation.ImplicitSolvent
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.solvation.Embedding
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.solvation.SolvEngine
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.solvation.resolve_solvent
    options:
      heading_level: 3

::: loupdft.solvation.smd_coulomb_radii_bohr
    options:
      heading_level: 3

::: loupdft.solvation.smd_cds_energy_grad
    options:
      heading_level: 3

::: loupdft.solvation.eval_qm_fields
    options:
      heading_level: 3

::: loupdft.solvation.eval_spin_dipole_matrix
    options:
      heading_level: 3

## QM/MACE Coupling & Snapshot NMR

Bidirectional coupling between LoupDFT molecular SCF / GIAO NMR and LoupMD `MACE-POLAR-1-M/-L` (`PolarMacePolarizer`), Mode A explicit/semi-explicit snapshot NMR averaging (`SnapshotNMRPipeline`), Mode B live conservative QM/ML-MD (`CoupledQMMLMD`), droplet carving, Kabsch alignment, and BMS / block-averaging utilities.

::: loupdft.qmml.PolarMacePolarizer
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.qmml.SnapshotNMRConfig
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.qmml.SnapshotNMRPipeline
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.qmml.CoupledMDConfig
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.qmml.CoupledMDResult
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.qmml.CoupledQMMLMD
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.qmml.CarvedDroplet
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.qmml.KabschResult
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.qmml.unwrap_and_carve_droplet
    options:
      heading_level: 3

::: loupdft.qmml.kabsch_align
    options:
      heading_level: 3

::: loupdft.qmml.rotate_shielding_tensors
    options:
      heading_level: 3

::: loupdft.qmml.reorthonormalize_dm0
    options:
      heading_level: 3

::: loupdft.qmml.bms_external_correction_ppm
    options:
      heading_level: 3

::: loupdft.qmml.internal_chemical_shift
    options:
      heading_level: 3

::: loupdft.qmml.block_average_sem
    options:
      heading_level: 3

::: loupdft.qmml.convergence_curve
    options:
      heading_level: 3

::: loupdft.qmml.eval_lj_non_electrostatic
    options:
      heading_level: 3

## NMR Shielding

Crystal GIPAW NMR is invoked on a periodic `System` via `System.nmr()` (documented under [Plane-Wave Core](#plane-wave-core)). Closed-shell and open-shell molecular GIAO NMR shielding (including meta-GGA / Dobson current-density `c-r2SCAN0`, solvation/embedding, hyperfine couplings, and Kurland-McGarvey / Curie pNMR) lives in `loupdft.molecular_nmr`. For correlated GIAO-TenXC NMR, see [Correlated GIAO-TenXC NMR](#correlated-giao-tenxc-nmr).

### TenXC v11 & v10 options { #tenxc-v10-options }

Call `shielding(symbols, positions, xc="tenxc-v11", device="native")` (alias `"tenxc_v11"`) for two-level GIAO shielding, or `xc="tenxc-v10"` (alias `"tenxc_v10"`) for uniform-basis shielding and correlated energies. The function's general defaults are `xc="pbe0"` and `device="gpu"`; neither opts into v10 or v11. `xc="tenxc"` selects v4. On `xc="tenxc-v11"`, `basis` must be omitted or `"pcSseg-2"`, `grid_level` and `conv_tol` must stay at defaults, `scf_options` must be omitted, and `return_mf=True` is unsupported (use `loupdft.tenxc_v11.two_level_shielding` for custom two-level PySCF molecules).

| Input | Meaning on the v10 route |
| --- | --- |
| `symbols`, `positions` | One element and one Cartesian triple in Å per atom, in matching order. `charge=0` by default; ions must remain closed shell. |
| `basis` | Omit for uniform `pcSseg-2`. Use `"pcSseg-3"` for a uniform larger basis or a [list of names](../guide/nmr.md#mixed-basis-for-protons) of length `len(symbols)`. Do not pass an element dictionary here. |
| `auxbasis` | `def2-universal-jkfit` by default. `None` is invalid. `"etb"` generates an even-tempered fit; no automatic replacement based on overlap. |
| `grid_level`, `conv_tol`, `scf_options` | Main grid 3, energy tolerance `1e-10` Ha, `conv_tol_grad=1e-7`. Pass constructor options such as `{"max_cycle": 120, "nomega": 24}` in `scf_options`. The response has its own fixed `tol=1e-9`, `max_cycle=80` in this wrapper (under `fast=True`: CPHF certified to `1e-5`, inner FP32 Z solves to `1e-4` with FP64 fallback). |
| `fast` | Default `False`. Set `True` to opt into relaxed shielding numerics (`grid_level=1`, `nomega=10`, SCF `1e-6`/`1e-4`, CPHF `1e-5`, inner FP32 Z solves `1e-4` with FP64 fallback, FP32 correlated contractions; same energy model). Leave `grid_level` and `conv_tol` at their defaults and override through `scf_options`. |
| `probes` | Optional `MagneticProbes` from `loupdft.tenxc_v9_magnetic`. Centres in bohr in the original molecular frame, `zeta` in bohr⁻² (zero for a point). These replace, rather than append to, the nuclear sites. |
| `return_mf` | Default `False`: return `(sigma, iso)` and release the fit. `True`: return `(sigma, iso, tx)`; [use `with tx:`](../quickstart.md#tenxc-v10-water) or call `tx.close()`. |

`sigma` has shape `(nsite, 3, 3)` in **site, field, dipole** order. `iso` has shape `(nsite,)` and equals trace/3. Both are absolute shieldings in ppm. Without probes `nsite` is the number of input atoms, not the number of symmetry-distinct sites.

**Errors.** A wrong list length, incompatible backend, missing fit, ECP, nonzero `spin`, `temperature`, `dm0`, `magnetic`, `loop`, `solvent`, `embedding` or `scf_options["gpus"]` is rejected with `ValueError`. A multi-GPU request via `LOUPDFT_GTO_GPUS` raises `NotImplementedError`. SCF nonconvergence or an exhausted or stalled response raises `RuntimeError`; [inspect convergence](../verification.md#tenxc-v10-verification) rather than interpreting partial results.

::: loupdft.molecular_nmr.shielding
    options:
      heading_level: 3

::: loupdft.molecular_nmr.giao_shielding
    options:
      heading_level: 3

::: loupdft.molecular_nmr.hyperfine_coupling
    options:
      heading_level: 3

::: loupdft.molecular_nmr.pnmr_shielding
    options:
      heading_level: 3

::: loupdft.molecular_nmr.vxc_giao
    options:
      heading_level: 3

::: loupdft.molecular_nmr.vxc_giao_uks
    options:
      heading_level: 3

::: loupdft.molecular_nmr.jk_giao
    options:
      heading_level: 3

::: loupdft.molecular_nmr.jk_giao_df
    options:
      heading_level: 3

## TenXC Functional

Choose the **preset**, not the module number. `loupdft.tenxc_v7.TenXCV7` is a shared driver; its gradient, spin and response options are not interchangeable across presets.

| Task | Entry point | Scope |
| --- | --- | --- |
| Closed-shell two-level GIAO shieldings | [`loupdft.tenxc_v11.two_level_shielding`](../tenxc.md#two-level-decomposition) | Evaluates $\sigma_{\text{GKS}}[\text{large}] + \sigma_{\text{corr}}[\text{small}]$ on two PySCF molecules of one geometry using the SignedMid energy model, fast numerics and a shared H-lean grid. |
| Closed-shell molecular energy or uniform-basis GIAO tensors | [`TenXCV7.v10(mol)`](../tenxc.md#explicit-molecule-energy-and-residuals) | Keeps the prebuilt PySCF molecule and basis (pass `fast=True` for relaxed shielding numerics). Use `kernel()` for energy, or `run_scf_only()` then `tx.giao_shielding()` for full response. Check convergence before using results. No gradients. |
| Molecular energy, gradients, closed-shell correlated GIAO | `TenXCV7.v8`, `TenXCV7.v8_tm`, `v7_2`, `v7_1` and corresponding TM presets | For v8 GIAO use `lr_compress=0.0, for_response=True`, then converged SCF and `tx.giao_shielding(ralda_mode=2)`. Tier-2 gradients require RKS. See the [quickstart](../quickstart.md) and [limits](../limitations.md). |
| Molecular v9 experiments | `TenXCV7.v9(mol, mr_eta=...)` | Requires explicit `abs(mr_eta) < 9/32`; zero recovers v8. `exchange_residual_tol` bounds the discarded fraction of the residual AO-pair Gram trace, not a ppm error. |
| Solvation, open shells and other molecular models | `TenXC.v4`, `TenXC.v6`, `TenXC.screened` | Check the [NMR guide](../guide/nmr.md#supported-functionals-bases-and-backends) for model-specific options; `TenXC.screened` is restricted to closed shells. |
| Periodic energies and gaps | `System.tenxc_v7()`, `tenxc_v7_tm()`, `tenxc_v6()`, `tenxc_v5()` | For forces and stress on supported v8 calculations use `System.tenxc_v7_forces_and_stress()`. See [periodic scope](../guide/plane-wave.md#periodic-tenxc-derivatives). |

When matching the high-level v10 route explicitly, set **both** `conv_tol=1e-10` and `conv_tol_grad=1e-7` and use the same auxiliary basis. `tx.run_scf_only()` gives the reference energy, not the final correlated total. A successful `tx.giao_shielding(return_parts=True)` returns `(sigma, parts)` and updates `tx.e_tot` in Ha. Rebuild and rerun SCF if you change the molecule, orbital or auxiliary basis, or grid levels.

For [v9 comparison tools and reproducibility](../verification.md#ns372-reproduction), use the corresponding presets, not v10.

::: loupdft.tenxc_v7.TenXCV7
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.tenxc_v7.TenXCV7Result
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.tenxc_v7_nmr.giao_shielding
    options:
      heading_level: 3

::: loupdft.tenxc_v11.two_level_shielding
    options:
      heading_level: 3

::: loupdft.tenxc_v7_grad.nuc_grad_scf
    options:
      heading_level: 3

::: loupdft.tenxc_v7_grad.nuc_grad_correlated
    options:
      heading_level: 3

::: loupdft.periodic_tenxc_v7.periodic_tenxc_v7
    options:
      heading_level: 3

::: loupdft.periodic_tenxc_v7.periodic_tenxc_v7_tm
    options:
      heading_level: 3

::: loupdft.tenxc.TenXC
    options:
      heading_level: 3
      show_if_no_docstring: true

::: loupdft.tenxc_grad.nuc_grad_scf
    options:
      heading_level: 3

::: loupdft.tenxc_grad.nuc_grad_correlated
    options:
      heading_level: 3

::: loupdft.tenxc.imaginary_freq_quadrature
    options:
      heading_level: 3

::: loupdft.tenxc.laplace_quadrature
    options:
      heading_level: 3

::: loupdft.tenxc.kappa_laplace_quadrature
    options:
      heading_level: 3

::: loupdft.tenxc.compute_rse_closed_shell
    options:
      heading_level: 3

::: loupdft.tenxc.compute_rse_spin
    options:
      heading_level: 3

::: loupdft.tenxc.num_core_orbitals
    options:
      heading_level: 3

::: loupdft.tenxc.prune_auxmol_lr
    options:
      heading_level: 3

## Correlated GIAO-TenXC NMR

For v10 use the [one-call API](#tenxc-v10-options) or `TenXCV7.v10(mol)` above. The open-shell and hyperfine functions below do not apply to v10.

Exact analytic GPU correlated GIAO shielding, relaxed 1-RDM, correlated Fermi-contact / spin-dipole hyperfine couplings, and correlated Curie paramagnetic NMR for closed-shell (`loupdft.tenxc_nmr`) and spin-unrestricted open-shell (`loupdft.tenxc_nmr_uks`) TenXC calculations.

::: loupdft.tenxc_nmr.giao_shielding_correlated
    options:
      heading_level: 3

::: loupdft.tenxc_nmr_uks.giao_shielding_correlated_uks
    options:
      heading_level: 3

::: loupdft.tenxc_nmr_uks.pnmr_shielding_correlated
    options:
      heading_level: 3

::: loupdft.tenxc_nmr_uks.correlated_hyperfine_coupling
    options:
      heading_level: 3

::: loupdft.tenxc_nmr_uks.correlated_rdm1_uks
    options:
      heading_level: 3

## Runtime, Device Pool & Errors

::: loupdft._lib.LoupDFTError
    options:
      heading_level: 3
      show_root_full_path: true
      show_if_no_docstring: true

::: loupdft._lib.version
    options:
      heading_level: 3
      show_root_full_path: true
      show_if_no_docstring: true

::: loupdft._lib.cached_devices
    options:
      heading_level: 3
      show_root_full_path: true

::: loupdft._lib.release_cached_devices
    options:
      heading_level: 3
      show_root_full_path: true

::: loupdft._lib.host_lapack
    options:
      heading_level: 3
      show_root_full_path: true

::: loupdft._lib.set_host_lapack
    options:
      heading_level: 3
      show_root_full_path: true
