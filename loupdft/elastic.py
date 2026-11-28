"""Elastic constants by central finite differences of the stress.

C_ij = d sigma_i / d eps_j in Voigt notation (xx, yy, zz, yz, xz, xy; engineering shears, eps_yz = gamma_yz / 2)
with the tensile-positive stress sigma = (1 / V) dE / d eps, which is minus the engine's. The ions keep their
fractional coordinates (clamped-ion constants: no internal relaxation), and every strained cell is calculated
on the plane-wave index sets of the reference cell, the convention the engine's stress is the derivative of.

stiffness: the six strains with both signs, twelve calculations, any crystal.
cubic: C11, C12 and C44 of a cubic crystal in its cubic axes from one composite strain with both signs, two
calculations: eps_xx = h gives C11 from sigma_xx and C12 from sigma_yy and sigma_zz, and the shear
gamma_yz = h applied with it gives C44 from sigma_yz; the two do not couple in a cubic crystal (eighth
external review, 28 Nov 2026: a quarter to a third less time than a normal and a shear strain apart, the
constants the same to 5e-4 GPa).

What is calculated are the constants of the cell, cutoffs and k-points given, about the cell given (a cell
under pressure includes it).
"""
import numpy as np

from .system import System

GPA = 29421.02648438959  # 1 Ha/Bohr^3 in GPa
VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def strain_matrix(voigt) -> np.ndarray:
    """The symmetric 3x3 strain of six Voigt components (shears as engineering strains)."""
    e = np.zeros((3, 3))
    for value, (i, j) in zip(voigt, VOIGT):
        if i == j:
            e[i, i] = value
        else:
            e[i, j] = e[j, i] = 0.5 * value
    return e


def _voigt(stress) -> np.ndarray:
    return np.array([0.5 * (stress[i, j] + stress[j, i]) for i, j in VOIGT])


class _Strainer:
    """Stresses of strained copies of one structure, each started from a converged reference where the
    engine can carry the wavefunctions over (the same k-points; System.adopt) and cold otherwise."""

    def __init__(self, st, params, scf):
        self.st, self.params, self.scf = dict(st), dict(params), dict(scf)
        self.cell = np.asarray(st["cell"], dtype=float).reshape(3, 3)
        self.parent = None
        self.parent_tried = False
        self.calculations = 0

    def close(self):
        if self.parent is not None:
            self.parent.close()
            self.parent = None

    def _parent_for(self, s):
        if not self.parent_tried:
            self.parent_tried = True
            # what System.adopt is built for: mixed precision, no Hubbard shells; a strained cell of lower
            # symmetry finds its extra k-points in the reference's stars without spin, and needs the same
            # k-points with it
            fits = self.params.get("precision", "mixed") == "mixed" and not any(
                str(k).startswith("hubbard_u") for k in self.params)
            if fits:
                p = System(**self.params, **self.st)
                same = p.nk == s.nk and np.allclose(p.kpoints[0], s.kpoints[0], atol=1e-12)
                if (same or self.params.get("nspin", 1) == 1) and p.scf(**self.scf)["converged"]:
                    self.parent = p
                else:
                    p.close()
        return self.parent

    def stress(self, voigt) -> np.ndarray:
        """Tensile-positive stress (six Voigt components, Ha/Bohr^3) at the strain `voigt`."""
        cell = self.cell @ (np.eye(3) + strain_matrix(voigt)).T
        with System(basis_cell=self.cell, **self.params, **dict(self.st, cell=cell)) as s:
            parent = self._parent_for(s)
            if parent is not None:
                try:
                    s.adopt(parent)
                except RuntimeError:
                    pass  # not built for this kind of system: a cold start
            r = s.scf(**self.scf)
            if not r["converged"]:
                raise RuntimeError(f"elastic: the SCF at strain {np.asarray(voigt)} did not converge")
            self.calculations += 1
            return -_voigt(s.stress()["stress"])


def stiffness(st: dict, params: dict, h: float = 1e-3, **scf) -> dict:
    """The 6x6 stiffness matrix (Ha/Bohr^3) of any crystal: six strains of size h with both signs.

    st: cell, species, atom_species, frac as for System; params: its other construction parameters.
    Returns stiffness (as differenced), symmetric (its symmetric part), asymmetry (max |C - C^T|),
    calculations.
    """
    work = _Strainer(st, params, scf)
    try:
        c = np.empty((6, 6))
        for j in range(6):
            e = np.zeros(6)
            e[j] = h
            c[:, j] = (work.stress(e) - work.stress(-e)) / (2.0 * h)
    finally:
        work.close()
    return dict(stiffness=c, symmetric=0.5 * (c + c.T), asymmetry=float(np.abs(c - c.T).max()),
                calculations=work.calculations)


def cubic(st: dict, params: dict, h: float = 1e-3, **scf) -> dict:
    """C11, C12, C44 (Ha/Bohr^3) of a cubic crystal whose cubic axes are the Cartesian axes: one composite
    strain (eps_xx = h with gamma_yz = h) with both signs. Also the bulk modulus (C11 + 2 C12) / 3, the
    same in GPa (C11_GPa, ...), calculations, and residual: the largest stress response a cubic crystal
    does not have (sigma_yy - sigma_zz, sigma_xz, sigma_xy), which measures how cubic the calculation is.
    """
    work = _Strainer(st, params, scf)
    try:
        e = np.array([h, 0.0, 0.0, h, 0.0, 0.0])
        d = (work.stress(e) - work.stress(-e)) / (2.0 * h)
    finally:
        work.close()
    out = dict(C11=d[0], C12=0.5 * (d[1] + d[2]), C44=d[3], calculations=work.calculations,
               residual=float(max(abs(d[1] - d[2]), abs(d[4]), abs(d[5]))))
    out["bulk_modulus"] = (out["C11"] + 2.0 * out["C12"]) / 3.0
    for key in ("C11", "C12", "C44", "bulk_modulus"):
        out[key + "_GPa"] = out[key] * GPA
    return out
