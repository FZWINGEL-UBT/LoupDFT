"""Force constants of a periodic cell by central finite differences of the forces.

Every atom is displaced by +delta and -delta along x, y and z: 6 N calculations in a cell of N atoms. A
symmetry operation of the crystal that maps one of these signed displacements onto another maps the forces
of the first calculation onto those of the second (rotated, and on the permuted atoms), so only one
displacement of each class is calculated (seventh external review, 28 Nov 2026: 48 -> 2 calculations for
cubic LiF8, all force constants in 0.9 s instead of 13.5 s, the same to 9e-9 Ha/Bohr^2).

Only operations under which the calculation as discretised is invariant are used
(System.invariant_operations: FFT grid, k-point mesh), and only those that send a Cartesian axis onto a
Cartesian axis at the atom in question; a displacement no operation relates to an earlier one is calculated
itself, so the result is that of the 6 N calculations whatever the symmetry. The electronic ground state
must have the symmetry too: a spin-polarised system is calculated without it.

These are the force constants of the given cell (the q = 0 dynamical matrix of the cell as given, phonons
at the wave vectors the cell folds onto Gamma): no non-analytic correction, no interpolation.
"""
import numpy as np

from .system import System

# sqrt(Ha / (Bohr^2 u)) as a wavenumber in 1/cm
_HARTREE_J = 4.3597447222071e-18
_BOHR_M = 5.29177210903e-11
_AMU_KG = 1.66053906660e-27
_C_CM_S = 2.99792458e10
WAVENUMBER = np.sqrt(_HARTREE_J / (_BOHR_M ** 2 * _AMU_KG)) / (2.0 * np.pi * _C_CM_S)


def displacement_classes(cell, rotations, atom_images, tol=1e-8):
    """Classes of the signed Cartesian displacements (atom, axis, sign) of a cell under its operations.

    rotations (n, 3, 3) in fractional coordinates (x' = W x + t), atom_images (n, natoms). Returns a dict
    key -> (representative key, Cartesian rotation R, atom images) for all 6 N keys: the forces of `key`
    are those of the representative, F_key[image[i]] = R F_rep[i].
    """
    cell = np.asarray(cell, dtype=float)
    nat = np.asarray(atom_images).shape[1]
    at = cell.T
    carts = [at @ np.asarray(w, dtype=float) @ np.linalg.inv(at) for w in rotations]
    classes = {}
    for a in range(nat):
        for axis in range(3):
            for sign in (1, -1):
                key = (a, axis, sign)
                if key in classes:
                    continue
                for rot, image in zip(carts, atom_images):
                    v = rot[:, axis] * sign
                    b = int(np.argmax(np.abs(v)))
                    unit = np.zeros(3)
                    unit[b] = np.sign(v[b])
                    if np.abs(v - unit).max() > tol:
                        continue  # the image is not along an axis: another step direction
                    other = (int(image[a]), b, int(np.sign(v[b])))
                    if other not in classes:
                        classes[other] = (key, rot, np.asarray(image))
                assert classes[key][0] == key  # the identity is among the operations
    return classes


def force_constants(system: System, delta: float = 0.02, symmetry: bool = True, **scf) -> dict:
    """Force constants C[3a + i, 3b + j] = d^2 E / d u_ai d u_bj (Ha/Bohr^2) of a committed system.

    The system must have been built without symmetry reduction (its atoms are moved one by one); its
    present positions are the reference, and it is left there, with the electronic state of the last
    displacement (the next scf() restarts from it). delta: the displacement in Bohr. scf: parameters of
    every SCF run (tolerances near scf_rtol=1e-9 are what a difference of forces over 2 delta needs).

    Returns a dict: force_constants (3N, 3N), symmetrised over its two index pairs; raw (as differenced,
    whose asymmetry measures the error); asymmetry (max |raw - raw^T|); forces0 (N, 3) at the reference;
    calculations (displaced geometries calculated), displacements (6 N), operations.
    """
    if system.get_i("nsym") != 1:
        raise ValueError("force_constants moves single atoms: build the System without symmetry (symmetry=False)")
    frac0 = np.array(system.frac, dtype=float).reshape(-1, 3)
    cell = np.asarray(system.cell, dtype=float).reshape(3, 3)
    nat = len(frac0)
    inv = np.linalg.inv(cell)
    if symmetry and system.get_i("nspin") == 1:
        rot, _, images = system.invariant_operations
    else:
        rot, images = np.eye(3, dtype=np.int32)[None], np.arange(nat, dtype=np.int32)[None]
    classes = displacement_classes(cell, rot, images)
    reps = sorted({v[0] for v in classes.values()})

    def converged(what):
        r = system.scf(**scf)
        if not r["converged"]:
            raise RuntimeError(f"force_constants: the SCF of {what} did not converge (density error {r['rho_err']:.1e})")

    converged("the reference geometry")
    forces0 = system.forces()["forces"].copy()
    solved = {}
    try:
        for a, axis, sign in reps:
            frac = frac0.copy()
            frac[a] += sign * delta * inv[axis]  # a Cartesian step along `axis` in fractional coordinates
            system.set_positions(frac)
            converged(f"atom {a} displaced along axis {axis} by {sign * delta:+g} Bohr")
            solved[(a, axis, sign)] = system.forces()["forces"].copy()
    finally:
        system.set_positions(frac0)
    forces = {}
    for key, (rep, r, image) in classes.items():
        out = np.empty((nat, 3))
        out[image] = solved[rep] @ r.T
        forces[key] = out
    raw = np.empty((3 * nat, 3 * nat))
    for a in range(nat):
        for axis in range(3):
            raw[3 * a + axis] = -(forces[(a, axis, 1)] - forces[(a, axis, -1)]).ravel() / (2.0 * delta)
    return dict(force_constants=0.5 * (raw + raw.T), raw=raw, asymmetry=float(np.abs(raw - raw.T).max()),
                forces0=forces0, calculations=len(reps), displacements=6 * nat, operations=len(rot))


def frequencies(force_constants, masses) -> np.ndarray:
    """Wavenumbers (1/cm, ascending; negative for imaginary modes) of the cell's 3 N modes at q = 0, from
    force constants (3N, 3N) in Ha/Bohr^2 and the atoms' masses in unified atomic mass units."""
    m = np.repeat(np.asarray(masses, dtype=float), 3)
    c = np.asarray(force_constants, dtype=float)
    eig = np.linalg.eigvalsh(0.5 * (c + c.T) / np.sqrt(m[:, None] * m[None, :]))
    return np.sign(eig) * np.sqrt(np.abs(eig)) * WAVENUMBER
