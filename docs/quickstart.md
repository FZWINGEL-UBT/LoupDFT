# Quickstart

This page walks through eight minimal, verified workflows: plane-wave SCF with forces and stress, asymmetric slab dipole/2D truncation, the ASE calculator, native molecular `NativeRKS`/`NativeUKS` SCF, gradients and Curie pNMR, implicit solvation and QM/MACE coupling, crystal GIPAW and molecular GIAO NMR, molecular `TenXC.v4` + correlated GIAO-TenXC NMR, and periodic `System.tenxc_v5()`.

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

## 7. Molecular `TenXC.v4` energy and correlated GIAO-TenXC NMR

`TenXC.v4(mol)` is the validated molecular fifth-rung preset (closed-shell, open-shell UKS/ROKS, and 3d transition metals) combining exact-constraint ITYH `sr-r2SCAN` exchange ($\omega = 0.42\ \mathrm{bohr}^{-1}$), 50% SR + 100% LR exact exchange, GPU Sylvester LR-dRPA, semi-canonical `rSE`, and canonical spin-component-scaled SR-MP2 (`c_sr_os=0.50`, `c_sr_ss=0.25`):

```python
from pyscf import gto
from loupdft.tenxc import TenXC

mol = gto.M(
    atom="C 0 0 -0.646; O 0 0 0.484",
    basis="def2-tzvp",
    unit="Angstrom",
    verbose=0,
)

tx = TenXC.v4(mol)                                  # pass kappa=1.45 for small-gap 3d-TM complexes
e_tot = tx.kernel()                                 # Hartree
sigma = tx.giao_shielding(correlated=True)          # (natm, 3, 3) ppm (LR-dRPA + SR-MP2 response)
iso = sigma.trace(axis1=1, axis2=2) / 3.0

print(f"TenXC.v4 E_tot = {e_tot:.10f} Ha")
print(f"  E_base  = {tx.e_base:.10f} Ha, rSE = {tx.e_c_rse:+.6f}, lr-dRPA = {tx.e_c_drpa:+.6f}")
print("Correlated GIAO-TenXC isotropic shieldings (ppm):", iso)
```

For open-shell radicals (`mol.spin > 0`), `TenXC.v4(mol)` dispatches automatically to native GPU UKS and exposes `tx.hyperfine_coupling(correlated=True)` and `tx.pnmr_shielding(temperature=298.15, correlated=True)`. The legacy v3 experimental preset `TenXC.screened(mol)` also remains available. See [TenXC Functional](tenxc.md).

## 8. Periodic `TenXC v5` (`System.tenxc_v5`)

`System.tenxc_v5()` computes the periodic fifth-rung energy on top of a converged norm-conserving plane-wave `System` using zero-parameter dielectric-dependent hybrid (DDH) GKS orbitals ($\omega = 0.25\ \mathrm{bohr}^{-1}$, $a_{\mathrm{lr}}^{\mathrm{scf}} = 1/\varepsilon_\infty$ for insulators, auto $0$ for metals), ITYH `sr-r2SCAN` exchange, `sr_c="r2scan_drpa"`, G-space LR-dRPA with exact $\mathbf{q} \to \mathbf{0}$ optical head/wings (or metallic Drude treatment), and the anisotropic $O(1/V_{\text{super}})$ LR-EXX quadrupole finite-size correction:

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
    ecut=18.0,
    kmesh=(2, 2, 2),
    symmetry=False,          # full uniform k-mesh required for periodic EXX / TenXC
    nbands=24,               # include virtual bands for G-space LR-dRPA
    xc="r2scan",
) as s:
    s.scf()
    v5 = s.tenxc_v5()        # Ha/cell; supports nspin=2, smearing, NLCC, and optional rVV10

print(f"TenXC v5 E_tot = {v5['e_tot']:.8f} Ha/cell (converged={v5['converged']})")
print(f"eps_inf = {v5['eps_inf']}, a_lr_scf_used = {v5['a_lr_scf_used']:.4f}")
print(f"LR-dRPA = {v5['e_c_drpa']:+.6f} Ha (head+wings = {v5['e_c_drpa_head_wings']:+.6f})")
```

For `ddh_escape_false_metal=True` / `ddh_init_alpha`, `orbital_space="pw"` vs `"bands"`, `sr_c="pbe_drpa"`, and full periodic TenXC theory, see [TenXC Functional](tenxc.md).

## Where to go next

- **Plane-wave physics and tuning:** [Plane-Wave DFT](guide/plane-wave.md), [DFT+U](guide/dft-plus-u.md), [Eigensolvers & SCF Mixing](guide/solvers-and-mixing.md), [Warm Restarts & XL-BOMD](guide/restarts-and-xlbomd.md), and [Workflows & ASE](guide/workflows-and-ase.md).
- **Molecular, solvation & NMR guides:** [Molecular GTO (DF-RKS / UKS)](guide/molecular-gto.md), [Solvation, Embedding & QM/MACE](guide/solvation-and-qmml.md), [NMR Shielding (GIPAW, GIAO & pNMR)](guide/nmr.md), and [TenXC Functional](tenxc.md).
- **Internals, benchmarks, and reference:** [Architecture](architecture.md), [Performance Benchmarks](benchmarks.md), [Limitations & Roadmap](limitations.md), [Python API](reference/api.md), and [Environment Variables](reference/environment.md).
