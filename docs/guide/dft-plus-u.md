# DFT+U

LoupDFT implements Dudarev's rotationally invariant DFT+U correction on atomic shells read from the pseudopotential file, with exact analytical forces and stress across norm-conserving, ultrasoft, and PAW data sets. Both Quantum ESPRESSO's `"atomic"` and `"ortho-atomic"` projector conventions are supported and gated against Quantum ESPRESSO 7.6.

## Dudarev's formulation

Following Dudarev et al. (*Phys. Rev. B* **57**, 1505 (1998)), each Hubbard-active atom $a$ carries an effective parameter $U_a$ (in Hartree) on a single atomic angular-momentum shell $l_a$ with $2l_a + 1$ localized projector functions $|\tilde{\phi}^a_m\rangle$. The $(2l_a+1)\times(2l_a+1)$ occupation matrix per spin channel $s$ is

$$n^{a,s}_{mm'} = \sum_{\mathbf{k}} w_{\mathbf{k}} \sum_{n} f_{n\mathbf{k}s}\, \langle \psi_{n\mathbf{k}s} | \tilde{\phi}^a_{m'} \rangle \langle \tilde{\phi}^a_m | \psi_{n\mathbf{k}s} \rangle,$$

where $f_{n\mathbf{k}s} \in [0, 1]$ per spin channel (for `nspin=1`, each spin holds half of the spin-summed occupation matrix and the energy counts both spins). The Hubbard energy and non-local potential operator added to the Kohn–Sham Hamiltonian are

$$E_U = \sum_{a, s} \frac{U_a}{2}\, \operatorname{Tr}\!\left[\, n^{a,s}\left(\mathbf{1} - n^{a,s}\right) \,\right],$$

$$V_U = \sum_{a, s} \sum_{m, m'} U_a \left(\frac{1}{2}\delta_{mm'} - n^{a,s}_{mm'}\right) |\tilde{\phi}^a_m\rangle \langle \tilde{\phi}^a_{m'}|.$$

Implementation properties:

- **Real symmetric occupations:** In the basis of real spherical harmonics under time-reversal symmetry, $n^{a,s}$ is real and symmetric (the engine takes the real part when the Brillouin zone is reduced by $\mathbf{k} \leftrightarrow -\mathbf{k}$).
- **Space-group symmetry:** With `symmetry=True`, occupations accumulated on the irreducible k-point wedge are symmetrized across symmetry-equivalent atoms via the real-harmonic rotation matrices $D(R_s)$:

    $$n^{a', s} = \frac{1}{N_{\text{op}}} \sum_{s} D(R_s)\, n^{a, s}\, D(R_s)^{\mathsf{T}}, \qquad a' = s(a).$$

- **Coupled SCF mixing:** The Hubbard occupation matrices ride along in the Anderson density mixer as an auxiliary vector weighted by `mix_aux_weight`$/\Omega^2$ (default `mix_aux_weight=1.0`, so each occupation counts on the same scale as a density $n/\Omega$). For PAW+U calculations, Hubbard occupations enter the Anderson inner products while PAW `becsum` elements ride along unmeasured, matching Quantum ESPRESSO.
- **Full engine integration:** DFT+U works with real $\Gamma$-point wavefunctions (`real_gamma=-1`, giving a 39% speedup on LiF8 r2SCAN+U and cutting LiF64 PBE+U from 4.19 s to 1.68 s), mixed precision, warm restarts (`set_positions`), cell-change adoption (`System.adopt`, norm-conserving mixed precision with matching Hubbard shells), and direct minimization (`direct_min`, norm-conserving).

## Projector modes: `"atomic"` vs. `"ortho-atomic"`

LoupDFT supports the two primary projector definitions from Quantum ESPRESSO (`HUBBARD {atomic}` and `HUBBARD {ortho-atomic}`), selected at construction via `hubbard_projectors`:

### `"atomic"` *(default)*

- **Norm-conserving:** $|\tilde{\phi}^a_m\rangle = |\phi^a_m\rangle$, the pseudo-atomic wavefunctions directly from the UPF file (`PP_PSWFC`), normalized to unit norm (matching QE's `upf_check_atwfc_norm`).
- **Ultrasoft and PAW:** $|\tilde{\phi}^a_m\rangle = S |\phi^a_m\rangle = (\mathbf{1} + B q B^\dagger)|\phi^a_m\rangle$, dressed with the overlap operator $S$ and normalized in the $S$-metric. Analytical forces and stress include both the atomic-orbital derivative $\partial\phi$ and the overlap-projector derivative $\partial B$ through $S$.

### `"ortho-atomic"`

Constructs Löwdin-orthogonalized atomic orbitals over **all** atomic wavefunctions of **all** atoms in the unit cell whose UPF occupation is non-negative ($M$ columns $\Phi_{\mathbf{k}}$ per k-point, matching QE's `natomwfc`):

$$O_{\mathbf{k}} = \Phi_{\mathbf{k}}^\dagger S \Phi_{\mathbf{k}}, \qquad X_{\mathbf{k}} = O_{\mathbf{k}}^{-1/2}, \qquad \tilde{\Phi}_{\mathbf{k}} = \Phi_{\mathbf{k}} X_{\mathbf{k}} \quad (\tilde{\Phi}_{\mathbf{k}}^\dagger S \tilde{\Phi}_{\mathbf{k}} = \mathbf{1}).$$

The Hubbard projector table is $T_{\mathbf{k}} = S \Phi_{\mathbf{k}} X_{\mathbf{k}} E$, where $E$ selects the columns belonging to the Hubbard-active shells. Because Löwdin orthogonalization commutes with space-group operations, symmetrization of $n^{a,s}$ is unchanged.

For forces and stress, LoupDFT avoids differentiating $O_{\mathbf{k}}$ atom by atom. Given the eigendecomposition $O = U \operatorname{diag}(\lambda) U^\dagger$ and the projector adjoint $y_T = \partial E / \partial T^*$, reverse-mode differentiation through the matrix inverse square root uses the divided-difference matrix $F_{ij} = -\big[\sqrt{\lambda_i}\sqrt{\lambda_j}(\sqrt{\lambda_i} + \sqrt{\lambda_j})\big]^{-1}$ to assemble adjoints $y_\Phi$ and $y_B$ in a few batched matrix products per k-point, independent of atom count.

!!! note "Magnitude of orthogonalization"
    Switching between `"atomic"` and `"ortho-atomic"` is not a small numerical detail—it changes the definition of the localized subspace and moves $E_U$ by $6\times 10^{-4}\text{ Ha}$ in bcc Fe up to $2.8\times 10^{-2}\text{ Ha}$ in Au. Always use $U$ values calibrated for the chosen projector convention.

## Configuration and parameters

All Hubbard configuration keys are **build-time parameters**: they must be passed to `System(...)` at construction (or inside `scf={...}` on the ASE [`LoupDFT`](workflows-and-ase.md) calculator, which separates build-time keys automatically).

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `hubbard_u:<species>` | `float` (Ha) | `0.0` | Dudarev $U$ for zero-based species index `<species>` (e.g., `hubbard_u:0=0.15`) |
| `hubbard_shell:<species>` | `str` | `""` | Shell label matching `PP_PSWFC` in the UPF file, case-insensitive (e.g., `"3d"`, `"2p"`, `"5d"`). Required whenever `hubbard_u:<species>` is non-zero |
| `hubbard_projectors` | `str` | `"atomic"` | Projector construction: `"atomic"` or `"ortho-atomic"` |
| `mix_aux_weight` | `float` | `1.0` | Run-time. Weight of Hubbard occupations in Anderson inner products (units of $1/\Omega^2$) |

After `s.scf()`, the result dictionary includes:

- `res["e_hubbard"]`: Hubbard energy $E_U$ in Hartree (already included in `res["energy"]`).
- `res["hubbard_err"]`: largest change in any occupation-matrix element on the last SCF iteration.
- `s.hubbard_occupations()`: NumPy array of shape `(nspin, natoms, nmax, nmax)` where `nmax` is the largest $2l+1$ among Hubbard-active species (zero blocks for atoms without $U$).
- `s.forces()` / `s.stress()` / `s.forces_and_stress()` include `forces_hubbard` and `stress_hubbard` in addition to the totals.

!!! tip "UPF atomic-wavefunction labels on PAW tables"
    Some PAW UPF distributions (such as JTH 1.1) leave the `label` attributes on `PP_PSWFC` entries blank. Because `hubbard_shell:<species>` matches by label (as Quantum ESPRESSO does), ensure the UPF file labels its shells (e.g., `3S`, `4S`, `3P`, `4P`, `3D`, `4D`) before applying DFT+U.

## Code examples

=== "Python `System` (ferromagnetic bcc Fe 3d, `ortho-atomic`)"

    ```python
    import numpy as np
    from loupdft.system import System

    a = 5.2  # Bohr
    cell = 0.5 * a * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])

    hub = {
        "hubbard_u:0": 0.15,        # Ha (~4.08 eV)
        "hubbard_shell:0": "3d",
        "hubbard_projectors": "ortho-atomic",
    }

    with System(
        cell=cell,
        species=["Fe.upf"],
        atom_species=[0],
        frac=[[0.0, 0.0, 0.0]],
        ecut=25.0,
        kmesh=(3, 3, 3),
        symmetry=True,
        xc="pbe",
        nspin=2,
        nbands=14,
        smearing="gaussian",
        **hub,
    ) as s:
        res = s.scf(smearing_width=0.01, mix_alpha=0.5, **{"start_mag:0": 0.5})
        ns = s.hubbard_occupations()  # shape (2, 1, 5, 5)
        deriv = s.forces_and_stress()

    print("Energy (Ha):  ", res["energy"], "  E_U (Ha):", res["e_hubbard"])
    print("Moment (mu_B):", res["magnetization"])
    print("Spin-up 3d trace:", np.trace(ns[0, 0]), "  Spin-down 3d trace:", np.trace(ns[1, 0]))
    print("Hubbard stress (Ha/Bohr^3):\n", deriv["stress_hubbard"])
    ```

=== "Python `System` (LiF with F 2p)"

    ```python
    import numpy as np
    from loupdft.system import System

    a = 7.6  # Bohr
    cell = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])

    with System(
        cell=cell,
        species=["Li.upf", "F.upf"],
        atom_species=[0, 1],
        frac=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        ecut=18.0,
        kmesh=(2, 2, 2),
        symmetry=True,
        xc="pbe",
        **{"hubbard_u:1": 0.2, "hubbard_shell:1": "2p"},
    ) as s:
        res = s.scf()
        deriv = s.forces_and_stress()

    print("E_U (Ha):", res["e_hubbard"])
    ```

=== "ASE `LoupDFT` calculator"

    ```python
    from ase.build import bulk
    from ase.units import Hartree
    from loupdft.calculator import LoupDFT

    atoms = bulk("Fe", "bcc", a=2.87)
    atoms.set_initial_magnetic_moments([2.5])

    atoms.calc = LoupDFT(
        pseudopotentials={"Fe": "Fe.upf"},
        ecut=680.0,                  # eV
        kpts=(3, 3, 3),
        xc="pbe",
        smearing=("gaussian", 0.27), # eV
        scf={
            "hubbard_u:0": 4.08 / Hartree,  # engine parameters are always in Hartree
            "hubbard_shell:0": "3d",
            "hubbard_projectors": "ortho-atomic",
            "mix_alpha": 0.5,
        },
    )
    print("Energy (eV):", atoms.get_potential_energy())
    print("Stress (eV/A^3):", atoms.get_stress())
    ```

!!! warning "Units inside `LoupDFT(..., scf={...})`"
    Top-level arguments on the ASE calculator (`ecut`, `smearing` width) are converted from eV to Hartree automatically, but raw engine keys passed inside `scf={...}`—including `hubbard_u:<species>`—are forwarded directly to `System` in **Hartree**. Also note that when `LoupDFT` creates multiple species for distinct initial magnetic moments on the same element (e.g., an antiferromagnetic cell with `[+2.5, -2.5]`), each `(element, initial_moment)` pair gets its own species index `0, 1, ...` in order of first appearance, so specify `hubbard_u:i` and `hubbard_shell:i` for each active index.

## Validation against Quantum ESPRESSO 7.6

Every projector mode and pseudopotential family is gated against Quantum ESPRESSO 7.6 (using identical UPF files, k-points, and FFT grids, with mean force removed) and against finite differences of the free energy (`tests/test_hubbard.py`, `tests/test_ultrasoft.py`, `tests/test_paw.py`).

### `"atomic"` projectors (`HUBBARD {atomic}`)

| Case | Total energy error | $E_U$ error | Max force error | Max stress error |
| --- | --- | --- | --- | --- |
| bcc Fe, NC, LDA, `nspin=2`, $U=0.15\text{ Ha}$ on 3d | $\le 1.7\times 10^{-8}\text{ Ha/atom}$ | QE printed digits | (zero by sym.) | $\le 4\times 10^{-9}\text{ Ha/Bohr}^3$ |
| Sheared Fe2 & LiF (F 2p), NC | $7\times 10^{-9}$–$1.7\times 10^{-8}\text{ Ha/atom}$ | QE printed digits | $2\times 10^{-9}$–$1\times 10^{-8}\text{ Ha/Bohr}$ | $2\times 10^{-9}$–$4\times 10^{-9}\text{ Ha/Bohr}^3$ |
| Au pair, Ultrasoft, LDA, $U=0.15\text{ Ha}$ on 5d | $4\times 10^{-8}\text{ Ha}$ | QE printed digits | $3\times 10^{-8}\text{ Ha/Bohr}$ | $1.3\times 10^{-8}\text{ Ha/Bohr}^3$ |
| Fe2, PAW (JTH), PBE, `nspin=2`, $U=0.1\text{ Ha}$ on 3d | $1.6\times 10^{-8}\text{ Ha}$ | $5\times 10^{-9}\text{ Ha}$ | $1.6\times 10^{-8}\text{ Ha/Bohr}$ | $5\times 10^{-8}\text{ Ha/Bohr}^3$ |

### `"ortho-atomic"` projectors (`HUBBARD {ortho-atomic}`)

| Case | Total energy error | $E_U$ error | Max force error | Max stress error |
| --- | --- | --- | --- | --- |
| bcc Fe, NC, LDA, `nspin=2`, $U=0.15\text{ Ha}$ on 3d | $3.6\times 10^{-8}\text{ Ha}$ | $1.1\times 10^{-9}\text{ Ha}$ | (zero by sym.) | $3.5\times 10^{-9}\text{ Ha/Bohr}^3$ |
| Sheared Fe2, NC, LDA, `nspin=2`, $U=0.15\text{ Ha}$ on 3d | $1.2\times 10^{-8}\text{ Ha}$ | $2.0\times 10^{-8}\text{ Ha}$ | $4.5\times 10^{-9}\text{ Ha/Bohr}$ | $3.8\times 10^{-9}\text{ Ha/Bohr}^3$ |
| Displaced LiF, NC, PBE, $U=0.2\text{ Ha}$ on F 2p | $1.3\times 10^{-8}\text{ Ha}$ | $2.7\times 10^{-9}\text{ Ha}$ | $2.1\times 10^{-8}\text{ Ha/Bohr}$ | $1.8\times 10^{-8}\text{ Ha/Bohr}^3$ |
| Au pair, Ultrasoft, LDA, $U=0.15\text{ Ha}$ on 5d | $3.9\times 10^{-8}\text{ Ha}$ | $7\times 10^{-10}\text{ Ha}$ | $8.1\times 10^{-8}\text{ Ha/Bohr}$ | $9.9\times 10^{-9}\text{ Ha/Bohr}^3$ |
| Fe2, PAW (JTH), PBE, `nspin=2`, $U=0.1\text{ Ha}$ on 3d | $6.3\times 10^{-9}\text{ Ha}$ | $5.2\times 10^{-9}\text{ Ha}$ | $1.0\times 10^{-8}\text{ Ha/Bohr}$ | $4.8\times 10^{-8}\text{ Ha/Bohr}^3$ |

## Convergence tips for correlated shells

Partly filled, nearly degenerate $d$-shells can make fixed-point density mixing converge slowly in any plane-wave DFT+U code (for example, sheared Fe2 with $U=0.15\text{ Ha}$ and Gaussian smearing $0.01\text{ Ha}$ takes 288 iterations in QE and >120 in LoupDFT, whereas widening smearing to $0.05\text{ Ha}$ drops it to 38 steps here and 26 in QE). For stubborn gapped norm-conserving DFT+U cells (such as LiFePO$_4$), enabling the Grassmann direct-minimization fallback (`direct_min=1` or `2` passed at construction to reserve memory; see [Eigensolvers & SCF Mixing](solvers-and-mixing.md)) converges reliably without mixing oscillations.

## What is not built

!!! warning "Scope limits of DFT+U"
    The following DFT+U extensions are **not implemented** in LoupDFT (see [Limitations & Roadmap](../limitations.md)):

    - **Other projector types:** Maximally localized Wannier functions (`wf`) and `"norm-atomic"` projectors are not built; only `"atomic"` and `"ortho-atomic"` are accepted.
    - **DFT+U+V:** Intersite Hubbard $V$ terms are not implemented.
    - **Hubbard background shells / multiple shells per species:** Each species takes at most one Hubbard shell (`hubbard_shell:<species>`).
    - **Direct minimization with US/PAW + U:** `direct_min` supports DFT+U on norm-conserving data sets only.
    - **Packed labeling / k-point windows with U:** `System.label_packed` and `k_window` do not support DFT+U.
