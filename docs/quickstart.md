# Quickstart

Start with a plane-wave calculation or jump to [TenXC v11 / v10 molecular shielding](#tenxc-v10-water). The examples also cover slabs, ASE, molecular SCF and gradients, solvation, QM/MACE, crystal and molecular NMR, and molecular and periodic TenXC v8.

Before running these examples, build `libloupdft.so` and set `PYTHONPATH` and `LOUPDFT_LIB` (or `LOUPDFT_ARCH`) as described in [Install & Build](install.md).

## 1. Plane-wave SCF, forces, and stress (`System`)

`loupdft.system.System` works strictly in **Hartree atomic units** (Bohr, Hartree, Ha/Bohr, Ha/Bohr³). Use it as a context manager so its GPU context is returned to the device pool when finished:

```python
import numpy as np
from loupdft.system import System

a = 10.2  # lattice parameter in Bohr
cell = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])

with System(
    cell=cell,
    species=["Si_ONCV_PBE-1.1.upf"],
    atom_species=[0, 0],
    frac=frac,
    ecut=15.0,               # plane-wave cutoff in Hartree
    kmesh=(4, 4, 4),         # Monkhorst-Pack mesh
    symmetry=True,           # space-group reduction
    xc="pbe",                # "lda_pz", "lda_pw", "pbe", "r2scan"
) as s:
    res = s.scf()
    deriv = s.forces_and_stress()

print(f"Converged: {res['converged']} in {res['iterations']} iterations")
print(f"Free energy (Ha):   {res['energy']:.10f}")
print(f"Forces (Ha/Bohr):\n{deriv['forces']}")
print(f"Stress (Ha/Bohr^3):\n{deriv['stress']}")
```

Calling `s.forces_and_stress()` computes forces and stress in one pass, sharing common terms (roughly 25–33% faster than calling `s.forces()` and `s.stress()` separately). See [Plane-Wave DFT](guide/plane-wave.md) for pseudopotential types, smearing, collinear spin, and precision controls.

## 2. Asymmetric slabs: $z$-dipole correction & 2D Coulomb truncation

For an asymmetric slab ($\mathbf{a}_1, \mathbf{a}_2$ in the $xy$-plane, $\mathbf{a}_3 = (0, 0, L_z)$), enable either Neugebauer–Scheffler / Bengtsson self-consistent $z$-dipole correction (`dipole_correction=True`) or Sohier–Calandra–Mauri 2D Coulomb truncation (`coulomb_truncation="2d"`):

=== "Python (`System`)"

    ```python
    import numpy as np
    from loupdft.system import System

    a_al = 7.63 / np.sqrt(2.0)  # Al(111) in-plane constant, Bohr
    d_al = 7.63 / np.sqrt(3.0)
    lz = 36.0                   # vacuum box height along z, Bohr
    cell = np.array([
        [a_al, 0.0, 0.0],
        [-0.5 * a_al, 0.5 * np.sqrt(3.0) * a_al, 0.0],
        [0.0, 0.0, lz],
    ])
    z = 0.5 + (np.array([0.0, d_al, d_al + 2.15]) - 0.5 * (d_al + 2.15)) / lz
    frac = np.array([[0.0, 0.0, z[0]], [1.0 / 3.0, 2.0 / 3.0, z[1]], [2.0 / 3.0, 1.0 / 3.0, z[2]]])

    with System(
        cell=cell,
        species=["Al.upf", "O.upf"],
        atom_species=[0, 0, 1],
        frac=frac,
        ecut=20.0,
        kmesh=(4, 4, 1),
        symmetry=True,                    # preserves in-plane C3v subgroup automatically
        xc="pbe",
        smearing="marzari-vanderbilt",
        dipole_correction=True,           # or coulomb_truncation="2d" (mutually exclusive)
        dipole_emaxpos="auto",            # center sawtooth ramp in largest vacuum z-gap
        dipole_eopreg=0.1,
    ) as s:
        res = s.scf(smearing_width=0.015) # Hartree
        pot = s.planar_potential()        # {"z", "v_elstat", "rho"} in atomic units
        deriv = s.forces_and_stress()

    HA_TO_EV = 27.211386245988
    print(f"Work functions (eV): low={res['work_function_low'] * HA_TO_EV:.3f}, "
          f"high={res['work_function_high'] * HA_TO_EV:.3f}")
    print(f"Dipole z (e*Bohr):   {res['dipole']:.5f}, grid points along z: {len(pot['z'])}")
    ```

=== "ASE (`LoupDFT`)"

    ```python
    from ase.build import fcc111, add_adsorbate
    from loupdft.calculator import LoupDFT

    slab = fcc111("Al", size=(1, 1, 3), vacuum=10.0)
    add_adsorbate(slab, "O", height=1.2, position="fcc")
    slab.pbc = (True, True, True)  # (True, True, False) also accepted with coulomb_truncation="2d"

    slab.calc = LoupDFT(
        pseudopotentials={"Al": "Al.upf", "O": "O.upf"},
        ecut=540.0,                        # eV
        kpts=(4, 4, 1),
        xc="pbe",
        smearing=("marzari-vanderbilt", 0.2),
        dipole_correction=True,            # or coulomb_truncation="2d"
        dipole_emaxpos="auto",
    )
    e_ev = slab.get_potential_energy()
    phi_low, phi_high = slab.calc.get_work_functions()  # eV
    dip = slab.get_dipole_moment()                      # [0, 0, mu_z] in e*Angstrom
    pot = slab.calc.get_planar_potential()              # {"z" (A), "v_elstat" (eV), "rho" (e/A^3)}
    print(f"E = {e_ev:.4f} eV, work functions = ({phi_low:.3f}, {phi_high:.3f}) eV, mu_z = {dip[2]:.4f} e*A")
    slab.calc.close()
    ```

## 3. ASE calculator (`LoupDFT`)

`loupdft.calculator.LoupDFT` exposes standard **ASE units** (eV, Å, eV/Å, and Voigt stress in eV/Å³) while keeping the underlying GPU `System` alive across position updates for automatic warm restarts:

```python
from ase.build import bulk
from loupdft.calculator import LoupDFT

atoms = bulk("Si", "diamond", a=5.43)
atoms.calc = LoupDFT(
    pseudopotentials={"Si": "Si_ONCV_PBE-1.1.upf"},
    ecut=400.0,              # eV
    kpts=(4, 4, 4),
    xc="r2scan",
    symmetry=True,
    d3=False,                # set True for D3(BJ) via simple-dftd3
    scf={"scf_etol": 1e-9},  # optional engine SCF parameters (atomic units)
)

energy = atoms.get_potential_energy()  # eV
forces = atoms.get_forces()            # (natoms, 3) eV/A
stress = atoms.get_stress()            # Voigt (6,) eV/A^3
print(f"E = {energy:.6f} eV, max |F| = {abs(forces).max():.3e} eV/A")

atoms.calc.close()
```

For metallic or spin-polarized structures, pass `smearing=("marzari-vanderbilt", 0.2)` (width in eV). When only positions move (relaxations or MD), the calculator calls `set_positions()` to warm-start from the previous wavefunctions and extrapolated density; when the cell changes by less than `adopt_strain` (default `0.005`), it transfers the converged wavefunctions via `System.adopt()`. See [Workflows & ASE](guide/workflows-and-ase.md).

## 4. Native molecular GTO SCF, gradients & open-shell pNMR (`NativeRKS` / `NativeUKS`)

`loupdft.gto_scf` provides GPU-native closed-shell (`NativeRKS`) and open-shell (`NativeUKS`) Gaussian Kohn-Sham SCF across `"hf"`, `"lda"`, `"pbe"`, `"pbe0"`, `"r2scan"`, `"r2scan0"`, `"r2scan50"`, and Dobson current-dependent `"c-r2scan"` / `"c-r2scan0"` / `"c-r2scan50"`:

=== "Closed-shell (`NativeRKS`)"

    ```python
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS

    mol = gto.M(
        atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47",
        basis="def2-tzvp",
        unit="Angstrom",
        verbose=0,
    )

    mf = NativeRKS(
        mol,
        xc="pbe0",
        auxbasis="def2-universal-jkfit",
        grid_level=3,
        coarse_grid_level=0,     # early cycles on level-0 grid
        coarse_switch=1e-2,      # switch to grid_level when max |[F, D]| < 1e-2
        single_switch=1e-4,      # FP32 K until max |[F, D]| < 1e-4, then FP64 ref + delta
    )
    e_tot = mf.kernel()          # Hartree
    grad = mf.nuc_grad()         # (natm, 3) Ha/Bohr (HF, LDA, PBE, PBE0)

    print(f"Converged: {mf.converged} in {mf.cycles} cycles, E = {e_tot:.10f} Ha")
    print(f"Max gradient component: {abs(grad).max():.6f} Ha/Bohr")
    mf.close()
    ```

=== "Open-shell (`NativeUKS` + Curie pNMR)"

    ```python
    from pyscf import gto
    from loupdft.gto_scf import NativeUKS
    from loupdft.molecular_nmr import pnmr_shielding

    mol = gto.M(
        atom="N 0 0 0; O 1.098 0 0.463; O -1.098 0 0.463",
        basis="def2-tzvp",
        spin=1,                  # 2S = n_alpha - n_beta (doublet radical)
        unit="Angstrom",
        verbose=0,
    )

    mf = NativeUKS(
        mol,
        xc="pbe0",
        auxbasis="def2-universal-jkfit",
        grid_level=3,
    )
    e_tot = mf.kernel()          # Hartree
    grad = mf.nuc_grad()         # (natm, 3) Ha/Bohr
    s2, mult = mf.spin_square()
    pnmr = pnmr_shielding(mf, temperature=298.15)

    print(f"E = {e_tot:.10f} Ha, <S^2> = {s2:.4f} (2S+1 = {mult:.3f})")
    print("Fermi-contact A_FC (MHz):", pnmr["a_fc_mhz"])
    print("Curie total iso shielding (ppm):", pnmr["iso_total"])
    print("  orbital / FC / SD (ppm):", pnmr["iso_orb"], pnmr["iso_fc"], pnmr["iso_sd"])
    mf.close()
    ```

For large closed-shell molecules, `NativeRKS` supports multi-GPU dense DF (`gpus=[0, 1]`), sparse local density fitting (`fit_method="local"`), and GPU seminumerical exchange (`k_method="cosx"`). Both `NativeRKS` and `NativeUKS` integrate with ASE geometry optimization via `loupdft.molecular_opt`. See [Molecular GTO (DF-RKS / UKS)](guide/molecular-gto.md).

## 5. Implicit solvation (`ImplicitSolvent`) and QM/MACE (`loupdft.qmml`)

Attach `ImplicitSolvent` (SwIG `"cpcm"`, `"cosmo"`, `"iefpcm"`, `"ssvpe"`, `"smd"`, or $O(N)$ `"ddcosmo"` / `"ddpcm"`) or `Embedding` (static charges/dipoles, Lagrange RI far-field, variational Thole PE, or bidirectional `MACE-POLAR-1`) directly to `NativeRKS`, `NativeUKS`, `TenXC.v4`, `NativeCalculator`, or `molecular_nmr.shielding`:

=== "Implicit solvation (C-PCM / ddCOSMO / SMD)"

    ```python
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS
    from loupdft.solvation import ImplicitSolvent
    from loupdft.molecular_nmr import giao_shielding

    mol = gto.M(
        atom="O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47",
        basis="def2-tzvp",
        unit="Angstrom",
        verbose=0,
    )

    solv = ImplicitSolvent(method="cpcm", solvent="water")  # or "iefpcm", "smd", "ddcosmo", "ddpcm"
    mf = NativeRKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3, solvent=solv)
    e_solv = mf.kernel()
    grad = mf.nuc_grad()
    sigma = giao_shielding(mf)
    iso = sigma.trace(axis1=1, axis2=2) / 3.0

    print(f"Solvated E = {e_solv:.10f} Ha, E_solv_elec = {solv.e_elec:+.6f} Ha")
    print("Solvated isotropic shieldings (ppm):", iso)
    solv.close()
    mf.close()
    ```

=== "QM/MACE explicit-solvent snapshot NMR (`loupdft.qmml`)"

    ```python
    from loupdft.qmml import SnapshotNMRConfig, SnapshotNMRPipeline

    # One MD frame with tested settings: positions (N, 3) in Angstrom, cell (3, 3), symbols, one molecule id per atom
    # (solute = 0). Presets: "full_mace" (default: MACE solvent within 8 A, vacuum outside, waters near the solute respond
    # with their orbitals), "periodic" (whole box with images), "hybrid" (dielectric beyond the droplet), "hbond_qm" and
    # "reference" (QM solvent within 2.1 / 2.5 A).
    pipe = SnapshotNMRPipeline(SnapshotNMRConfig.preset("full_mace"))
    result = pipe.run_frame(positions, cell, symbols, mol_ids)
    print(result["solute_symbols"], result["sigma_iso"])      # ppm
    # any field can be replaced; solvent= names the dielectric of the presets that have one
    cfg = SnapshotNMRConfig.preset("hybrid", solvent="acetonitrile", basis="pcSseg-2")

    # Mode A: LoupMD explicit-solvent sampling -> carved droplet -> LoupDFT GIAO / pNMR
    # Levels: "0" implicit, "1" cluster+continuum, "2" electrostatic embedding,
    #         "3a" bidirectional MACE-POLAR-1-M/-L (lazy loupmd import), "3b" Thole PE
    cfg = SnapshotNMRConfig(
        level="3a",
        xc="pbe0",
        basis="pcSseg-2",
        outer_solvent="water",
        outer_method="iefpcm",
        r_qm_shell=0.0,           # Angstrom (>0 promotes 1st solvation shell into QM core)
        r_drop=15.0,              # Angstrom explicit droplet cutoff
        polar_model="polar1-m",   # MACE-POLAR-1-M (loaded lazily via loupmd)
    )
    pipe = SnapshotNMRPipeline(cfg)
    # Given ASE frames (or trajectory path) and per-atom molecule IDs (solute = mol 0):
    # summary = pipe.run_on_frames(frames, mol_ids=mol_ids, qm_mol_ids=(0,))
    ```

For polarizable embedding (`Embedding`), Mode B live coupled QM/ML-MD (`CoupledQMMLMD`), and bulk magnetic susceptibility corrections, see [Solvation, Embedding & QM/MACE](guide/solvation-and-qmml.md).

## 6. NMR shielding: crystal GIPAW and molecular GIAO

=== "Crystal GIPAW (`System.nmr`)"

    Build `System` with `nmr=1` and GIPAW-equipped UPF v2 pseudopotentials, converge the SCF tightly, then call `s.nmr()`:

    ```python
    import numpy as np
    from loupdft.system import System

    a = 4.6415377  # alpha-quartz, Bohr
    cell = a * np.array([[1.0, -1.7320581, 0.0], [1.0, 1.7320581, 0.0], [0.0, 0.0, 2.2]])
    frac = np.array([
        [0.4701, 0.0, 1.0 / 3.0], [0.0, 0.4701, 2.0 / 3.0], [-0.4701, -0.4701, 0.0],
        [0.4139, 0.2674, 0.2144], [-0.2674, 0.1465, 0.5477333333], [-0.1465, -0.4139, 0.8810666667],
        [0.2674, 0.4139, -0.2144], [0.1465, -0.2674, 0.4522666667], [-0.4139, -0.1465, 0.1189333333],
    ])
    atom_species = [0, 0, 0, 1, 1, 1, 1, 1, 1]

    with System(
        cell=cell,
        species=["Si.pbe-tm-gipaw.UPF2", "O.pbe-tm-gipaw.UPF2"],
        atom_species=atom_species,
        frac=frac,
        ecut=25.0,
        kmesh=(3, 3, 3),
        kshift=(1, 1, 1),
        symmetry=True,
        xc="pbe",
        nmr=1,               # size device arena for GIPAW NMR (pass gpus="0,1,2" for multi-GPU)
    ) as s:
        s.scf(scf_etol=1e-12, scf_rtol=1e-10)
        nmr = s.nmr(q=0.01)

    print("Isotropic shieldings (ppm):", nmr["iso"])
    print("Total tensor shape:", nmr["total"].shape)  # (natoms, 3, 3) ppm
    ```

=== "Molecular GIAO (`loupdft.molecular_nmr`)"

    `shielding(..., device="native")` runs SCF and GIAO CPHF on LoupDFT's GPU GTO engine. It supports `"pbe0"`, `"r2scan"`, `"c-r2scan0"`, and `"tenxc"` / `"tenxc-full"` (use `"pcSseg-2"` with `basis_set_exchange` installed, or a built-in PySCF basis such as `"def2-tzvp"`):

    ```python
    from loupdft.molecular_nmr import shielding

    symbols = ["O", "H", "H"]
    positions = [
        [0.0,  0.00,  0.12],
        [0.0,  0.76, -0.47],
        [0.0, -0.76, -0.47],
    ]

    sigma, iso = shielding(
        symbols,
        positions,
        xc="c-r2scan0",                  # or "pbe0", "r2scan", "tenxc-full"
        basis="pcSseg-2",
        auxbasis="def2-universal-jkfit",
        grid_level=3,
        device="native",                 # pass scf_options={"gpus": [0, 1]} for multi-GPU RKS
    )
    print("Isotropic shieldings (ppm):", iso)
    print("Full tensors shape:", sigma.shape)  # (natm, 3, 3) ppm
    ```

Pass `spin=2*S` and `temperature=298.15` to `shielding(...)` for open-shell Curie pNMR, or pass `solvent=ImplicitSolvent(...)` / `embedding=Embedding(...)` for solvated/embedded GIAO. If you already hold a converged `NativeRKS`, `NativeUKS`, `TenXC`, PySCF, or GPU4PySCF mean field `mf`, call `giao_shielding(mf)` or `pnmr_shielding(mf, temperature=298.15)` directly. See [NMR Shielding (GIPAW, GIAO & pNMR)](guide/nmr.md).

### TenXC v11 / v10: water on one GPU { #tenxc-v10-water }

For a closed-shell molecule in vacuum, use [the native CUDA build](install.md#tenxc-v10-setup). The coordinates below are in Å. Use `xc="tenxc-v11"` for fast two-level GIAO shieldings, or `xc="tenxc-v10"` (optionally `fast=True` or `basis="pcSseg-3"`) for uniform-basis shieldings and correlated energies (`return_mf=True`):

```python
from loupdft.molecular_nmr import shielding

symbols = ["O", "H", "H"]
positions = [[0, 0, 0.11], [0, 0.76, -0.47], [0, -0.76, -0.47]]

# Two-level v11 shielding (fast numerics + shared H-lean grid)
sigma11, iso11 = shielding(symbols, positions, xc="tenxc-v11", device="native")

# Uniform-basis v10 shielding + correlated total energy
sigma, iso, tx = shielding(symbols, positions, xc="tenxc-v10", device="native",
                           return_mf=True)
with tx:
    print("v10 Energy (Ha):", tx.e_tot, "SCF cycles:", tx.result.n_iter)
    for symbol, v11, v10 in zip(symbols, iso11, iso):
        print(f"{symbol}: v11={v11:.3f} ppm, v10={v10:.3f} ppm")
```

`with tx:` releases the GPU fit. Without `return_mf=True`, unpack only `sigma, iso`; the driver releases the fit for you. These are **absolute shieldings**, not shifts. [Compare presets and bases](tenxc.md#run-a-calculation) or [opt into a v10 per-atom list](guide/nmr.md#mixed-basis-for-protons). The `xc="tenxc"` and default PBE0 routes have not changed.

## 7. Molecular `TenXC v8` energy, GIAO NMR, and analytic nuclear gradients

`TenXCV7.v8(mol)` is LoupDFT's strictly-$O(N^3)/O(N^4)$ molecular fifth-rung preset (closed-shell RKS and open-shell UKS, unified memory planner with automatic exact RI / fused tiled RI / $\Theta$-only AO-LS-THC) combining ITYH `sr-r2SCAN` exchange ($\omega_x = 0.35, a_{\mathrm{sr}} = 0.40$), universal $\beta$-scaled 3D-UEG short-range correlation, `Iso-PGG` LR-ph-Dyson ($\omega_{\mathrm{lo}} = 0.45$), zero-$\sigma^2$ resummed opposite-spin `Log-RPA` ($\omega_{\mathrm{hi}} = 2.60, \beta = 0.85$), and unitarily-invariant `1A-i` open-shell LR-AC-SOSEX. For open-shell 3d transition-metal complexes, use `TenXCV7.v8_tm(mol)` with a semilocal warm-start `dm0`:

```python
from pyscf import gto
from loupdft.tenxc_v7 import TenXCV7
from loupdft.tenxc_v7_nmr import giao_shielding
from loupdft.tenxc_v7_grad import nuc_grad_correlated

mol = gto.M(
    atom="C 0 0 -0.646; O 0 0 0.484",
    basis="def2-tzvp",
    unit="Angstrom",
    verbose=0,
)

# Energy (exact RI / auto single-pass fused tiled RI):
with TenXCV7.v8(mol) as tx:
    res = tx.kernel()
print(f"TenXC v8 E_tot = {res.e_tot:.10f} Ha (Dyson={res.e_c_dyson:+.6f}, Log-RPA={res.e_c_mr_os:+.6f})")

# Analytic GPU GIAO NMR (ralda_mode=2) & correlated nuclear gradients (uncompressed LR fit):
with TenXCV7.v8(mol, lr_compress=0.0, conv_tol=1e-11, for_response=True) as tx:
    tx.kernel()
    sigma = giao_shielding(tx, correlated=True, ralda_mode=2)  # (natm, 3, 3) ppm
    grad = nuc_grad_correlated(tx)                             # (natm, 3) Ha/Bohr
    print("Isotropic shieldings (ppm):", sigma.trace(axis1=1, axis2=2) / 3.0)
    print("Max |grad| (Ha/Bohr):", abs(grad).max())
```

See [TenXC API and preset selection](reference/api.md#tenxc-functional) and [gradient and stress limits](limitations.md#tenxc-functional-limits-molecular-v3v8-periodic-v4v8).

## 8. Periodic `TenXC v8` (`System.tenxc_v7`, `tenxc_v7_tm` & analytic forces/stress)

`System.tenxc_v7()` computes the periodic fifth-rung energy, band gap, and analytic forces/stress on top of a converged norm-conserving plane-wave `System` using `a_sr=0.0` `SEX-1shot`, pure LR-only Bloch-ISDF `Full-PGG` LR-ph-Dyson ($\omega_{\mathrm{lo}} = 0.45$), exact resummed metallic `rSE(∞)`, Level-1/Level-2 IBZ+ISDF (`symmetry=True` supported directly for `5×–8×` acceleration), and optional zero-$\sigma^2$ periodic `MR-OS-Ring` via `s.tenxc_v7_tm()`:

```python
import numpy as np
from loupdft.system import System

a = 10.26  # Bohr
cell = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])

with System(
    cell=cell,
    species=["Si_ONCV_PBE-1.1.upf"],
    atom_species=[0, 0],
    frac=frac,
    ecut=20.0,
    kmesh=(4, 4, 4),
    symmetry=True,           # Level-2 IBZ+ISDF 5x-8x acceleration (< 0.02 uHa/at parity)
    nbands=16,               # include virtual bands for LR-ph-Dyson
    xc="r2scan",
) as s:
    s.scf()
    v8 = s.tenxc_v7()        # Ha/cell; supports nspin=2, smearing, NLCC; s.tenxc_v7_tm() for 3d TM solids
    fs = s.tenxc_v7_forces_and_stress()  # production analytic forces & 6-component stress

print(f"TenXC v8 E_tot = {v8['e_tot']:.8f} Ha/cell (gap={v8['gap'] * 27.211386:.3f} eV)")
print(f"Forces shape = {fs['forces'].shape}, Stress = {fs['stress']}")
```

See [TenXC API and preset selection](reference/api.md#tenxc-functional) and [gradient and stress limits](limitations.md#tenxc-functional-limits-molecular-v3v8-periodic-v4v8).

## Where to go next

- **Plane-wave physics and tuning:** [Plane-Wave DFT](guide/plane-wave.md), [DFT+U](guide/dft-plus-u.md), [Eigensolvers & SCF Mixing](guide/solvers-and-mixing.md), [Warm Restarts & XL-BOMD](guide/restarts-and-xlbomd.md), and [Workflows & ASE](guide/workflows-and-ase.md).
- **Molecular, solvation & NMR guides:** [Molecular GTO (DF-RKS / UKS)](guide/molecular-gto.md), [Solvation, Embedding & QM/MACE](guide/solvation-and-qmml.md), [NMR Shielding (GIPAW, GIAO & pNMR)](guide/nmr.md), and [TenXC v11](tenxc.md).
- **Internals, benchmarks, and reference:** [Architecture](architecture.md), [Performance Benchmarks](benchmarks.md), [Limitations & Roadmap](limitations.md), [Python API](reference/api.md), and [Environment Variables](reference/environment.md).
