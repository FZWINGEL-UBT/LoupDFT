# Python API

Generated from the source docstrings of the `loupdft` package. Importing `loupdft` also re-exports `LoupDFTError`, `cached_devices`, `release_cached_devices`, and `version` from `loupdft._lib` at the package top level.

!!! note "Internal NumPy reference (`loupdft.pyref`)"
    The subpackage `loupdft.pyref` implements an explicit dense-matrix NumPy reference (basis, Ewald, fields, XC, Hamiltonian, UPF reader, and direct Sternheimer NMR) used exclusively as the operator-level oracle in `tests/`. It is intentionally omitted from the user API reference below; see [Oracle Verification](../verification.md).

## Plane-Wave Core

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

::: loupdft.gto_grad.nuc_grad
    options:
      heading_level: 3

::: loupdft.gto_grad.becke_radii_table
    options:
      heading_level: 3

::: loupdft.gto_mgpu.parse_gpus
    options:
      heading_level: 3

::: loupdft.gto_mgpu.create_mgpu_handle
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

## NMR Shielding

Crystal GIPAW NMR is invoked on a periodic `System` via `System.nmr()` (documented under [Plane-Wave Core](#plane-wave-core)). Molecular GIAO NMR shielding lives in `loupdft.molecular_nmr`:

::: loupdft.molecular_nmr.shielding
    options:
      heading_level: 3

::: loupdft.molecular_nmr.giao_shielding
    options:
      heading_level: 3

::: loupdft.molecular_nmr.vxc_giao
    options:
      heading_level: 3

::: loupdft.molecular_nmr.jk_giao
    options:
      heading_level: 3

::: loupdft.molecular_nmr.jk_giao_df
    options:
      heading_level: 3

## TenXC Functional

See [TenXC Functional](../tenxc.md) for the mathematical formulation, energy decomposition, screened preset caveats, and benchmark panels.

::: loupdft.tenxc.TenXC
    options:
      heading_level: 3
      show_if_no_docstring: true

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
