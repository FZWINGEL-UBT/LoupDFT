# Python API

Generated from the source docstrings of the `loupdft` package. Importing `loupdft` also re-exports `LoupDFTError`, `cached_devices`, `release_cached_devices`, and `version` from `loupdft._lib` at the package top level.

!!! note "Internal NumPy reference (`loupdft.pyref`)"
    The subpackage `loupdft.pyref` implements an explicit dense-matrix NumPy reference (basis, Ewald, fields, XC, Hamiltonian, UPF reader, and direct Sternheimer NMR) used exclusively as the operator-level oracle in `tests/`. It is intentionally omitted from the user API reference below; see [Oracle Verification](../verification.md).

## Plane-Wave Core

Periodic Kohn-Sham SCF, slab electrostatics (`dipole_correction`, `coulomb_truncation="2d"`), crystal GIPAW NMR (`System.nmr()`), periodic rVV10 (`System.rvv10()`), and Periodic EXX / GKS / TenXC v4–v7.1 (`System.exx()`, `System.tenxc()`, `System.tenxc_v4()`, `System.tenxc_v5()`, `System.tenxc_v6()`, `System.tenxc_v7()`, `System.tenxc_v7_tm()`) are exposed on `System` and the ASE `LoupDFT` calculator.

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

See [TenXC Functional](../tenxc.md) for the mathematical formulation, verified accuracy & GPU speed benchmarks (`TenXCV7.v7_1`, `TenXCV7.v7_1_tm`, `TenXCV7.v7_0`, Periodic `System.tenxc_v7()` / `tenxc_v7_tm()`, `TenXC.v6`, `System.tenxc_v6()`, and legacy `TenXC.v4` / `TenXC.screened` / `System.tenxc_v5()`).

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
