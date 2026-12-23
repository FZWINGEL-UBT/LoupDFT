"""Experimental v9-M: finite-resolution magnetic response, not a zero-field XC functional.

For normalized G_p=(p/pi)^(3/2) exp(-p r²), let b=<G_q,B_ext>, h=<G_p-G_q,B_ext>
about each source. Add sum(h.T C b + b.T D b/2) to the weak-field energy. C and
symmetric D are frozen at zero field. Both arguments are axial and time-odd;
the energy is gauge invariant and time even. h vanishes for uniform fields, so
only D contributes to magnetizability. Neither term contributes to the orbital
Hessian or orbital-field source at zero field. Use the existing three GIAO
solutions; never rescale the gauge-dependent dia/para pieces separately.

The current observable is a Biot-Savart integral (Jinger et al., J. Phys. Chem. A
125, 1778 (2021), PMID 33605721). For A_mu=mu x r/r³ the Gaussian probe replaces
1/r³ by P(3/2,p r²)/r³, P the regularized lower incomplete gamma function.
Subtracting two widths integrates r x dj_phys/dB against a smooth, short-range
radial window, with no division by density. Its evaluation is the difference of
*total* shieldings at those widths; the fitted map, not this identity, is empirical.
See also Wolinski, Hinton & Pulay, JACS 112, 8251 (1990) for GIAO response.
"""
from __future__ import annotations

from ctypes import c_double
from dataclasses import dataclass, field

import numpy as np

from ._lib import check, lib, ptr
from .molecular_nmr import ALPHA

_PPM = 1e6 * ALPHA**2
_I = np.eye(3)
# Column order in ldft_gto_magnetic_readout.
_FEATURES = ('isotropic', 'charge', 'coordination', 'anisotropy', 'point', 'current')


def _centres(x):
    xyz = np.asarray(x, dtype=float, order='C')
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError('centres must be a nonempty finite (n,3) array in bohr')
    return xyz


def _widths(p, q):
    if not 0 < q < p < np.inf:
        raise ValueError('Gaussian exponents must satisfy p > q > 0 and be finite')


@dataclass(frozen=True, eq=False)
class MagneticProbes:
    """Independent observation sites in bohr; zeta is scalar or (n,), 0 point, >0 Gaussian (bohr⁻²)."""

    centres: np.ndarray
    zeta: float | np.ndarray = 0.

    def __post_init__(self):
        xyz = _centres(self.centres)
        z = np.asarray(self.zeta, dtype=float, order='C')
        if z.ndim == 0:
            z = np.full(len(xyz), z)
        if z.shape != (len(xyz),) or not np.isfinite(z).all() or np.any(z < 0):
            raise ValueError('zeta must be finite, nonnegative and scalar or one value per probe')
        object.__setattr__(self, 'centres', xyz)
        object.__setattr__(self, 'zeta', z)

    @classmethod
    def nuclei(cls, mol):
        """Match the default native contraction, including a PySCF with_rinv_zeta context."""
        from pyscf.gto.mole import PTR_RINV_ZETA
        return cls(mol.atom_coords(), mol._env[PTR_RINV_ZETA])


def _normalization(p, q):
    # Unit self response. Do not lose the p-q factor for adjacent representable exponents.
    sp, sq = np.sqrt(p), np.sqrt(q)
    scale = _PPM * (8 / (3 * np.sqrt(np.pi))) * (p - q) * ((p + sp * sq + q) / (sp + sq))
    if not 0 < scale < np.inf:
        raise ValueError('Gaussian exponents give a nonfinite or zero self normalization')
    return scale


def _design(xyz, probes, p, q, c, d):
    """Use the production host kernel with one column per source map, without a GPU context."""
    nc = 0 if c is None else c.shape[-1]
    nd = 0 if d is None else d.shape[-1]
    out = np.empty((len(probes.centres), 3, 3, nc + nd))
    if out.size:
        check(lib().ldft_gto_magnetic_design(
            len(xyz), ptr(xyz), len(out), ptr(probes.centres), ptr(probes.zeta),
            c_double(p), c_double(q), c_double(_PPM),
            nc, ptr(np.ascontiguousarray(c)) if nc else None,
            nd, ptr(np.ascontiguousarray(d)) if nd else None, ptr(out)))
    return out


def _tensor(x, n):
    a = np.asarray(x, dtype=float)
    if a.shape != (n, 3, 3) or not np.isfinite(a).all():
        raise ValueError('expected one finite (3,3) tensor per source site')
    return a


def magnetic_correction(centres, probes, C, D, p=1.5, q=.3):
    """Mixed derivative in ppm [probe,B,mu]. C,D in au [source,mu,B]; None disables that mode."""
    _widths(p, q)
    xyz = _centres(centres)
    if C is not None:
        C = _tensor(C, len(xyz))
    if D is not None:
        D = _tensor(D, len(xyz))
        if not np.allclose(D, D.swapaxes(1, 2), rtol=1e-13, atol=1e-14):
            raise ValueError('D must be symmetric')
    values = _design(xyz, probes, p, q, None if C is None else C[..., None], None if D is None else D[..., None])
    return values[..., 0] if values.shape[-1] == 1 else values.sum(axis=-1)


def magnetic_observations(centres, charges, source_shieldings, p=1.5, q=.3):
    """Site maps [source,mu,B] for calibration from geometry and {zeta: [source,B,mu] ppm}.

    Point and two-width responses are normalized to unit on-site gain for the
    compensated point readout. No center-specific coefficients: charge Z/(1+Z),
    smooth coordination and traceless quadrupole of neighboring nuclear charge
    use a common three-bohr Gaussian length, and transform under the full O(3).
    """
    _widths(p, q)
    xyz = _centres(centres)
    n = len(xyz)
    z = np.asarray(charges, dtype=float)
    if z.shape != (n,) or not np.isfinite(z).all() or np.any(z < 0):
        raise ValueError('expected finite nonnegative charges per source')
    weight = z / (1. + z)
    coord = np.empty(n)
    quad = np.empty((n, 3, 3))
    step = max(1, 32768 // n)
    for i in range(0, n, step):
        sl = slice(i, i + step)
        r = (xyz[sl, None] - xyz) / 3.
        w = np.exp(-np.einsum('abi,abi->ab', r, r)) * weight
        coord[sl] = w.sum(axis=1) - weight[sl]
        quad[sl] = r.swapaxes(1, 2) @ (w[..., None] * r)
    quad -= np.trace(quad, axis1=1, axis2=2)[:, None, None] * (_I / 3)
    result = dict(isotropic=np.broadcast_to(_I, quad.shape), charge=weight[:, None, None] * _I,
                  coordination=(coord / (1 + coord))[:, None, None] * _I,
                  anisotropy=quad / (1 + coord[:, None, None]))
    scale = _normalization(p, q)
    if 0. in source_shieldings:
        result['point'] = _tensor(source_shieldings[0.], n).swapaxes(1, 2) / scale
    if p in source_shieldings and q in source_shieldings:
        current = _tensor(source_shieldings[p], n) - _tensor(source_shieldings[q], n)
        result['current'] = current.swapaxes(1, 2) / scale
    return result


@dataclass(frozen=True)
class MagneticModel:
    """Opt-in linear response coefficients, not a trained preset.

    Keys: isotropic, charge, coordination, anisotropy, point, current. A zero
    coefficient requests that observation for fitting with return_parts=True only. Column order is dictionary
    insertion order, compensated first and then susceptibility. D is symmetrized.
    Spatial probe values reuse the base solve, including any loop perturbation.
    """

    p: float = 1.5
    q: float = .3
    compensated: dict[str, float] = field(default_factory=dict)
    susceptibility: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        _widths(self.p, self.q)
        for weights in (self.compensated, self.susceptibility):
            if weights.keys() - _FEATURES or not all(np.isfinite(v) for v in weights.values()):
                raise ValueError('unknown magnetic feature or nonfinite coefficient')

    @property
    def coefficients(self):
        return np.array([*self.compensated.values(), *self.susceptibility.values()], dtype=float)

    def with_coefficients(self, coefficients):
        values = np.asarray(coefficients, dtype=float)
        n = len(self.compensated)
        if values.shape != (n + len(self.susceptibility),):
            raise ValueError('coefficient vector does not match magnetic design')
        return MagneticModel(self.p, self.q, dict(zip(self.compensated, values[:n])),
                             dict(zip(self.susceptibility, values[n:])))

    def _maps(self, features, n, *, design):
        for weights, symmetric in ((self.compensated, False), (self.susceptibility, True)):
            total = None
            columns = []
            for key, w in weights.items():
                if key not in features:
                    raise ValueError(f'missing magnetic observation: {key}')
                f = _tensor(features[key], n)
                if symmetric:
                    f = .5 * (f + f.swapaxes(1, 2))
                if design:
                    columns.append(f)
                elif w:
                    total = w * f if total is None else total + w * f
            yield np.stack(columns, axis=-1) if columns else total

    def predict(self, centres, probes, features):
        """Return (delta shielding in ppm, delta magnetizability in au, chi = -d²E/dB²)."""
        c, d = self._maps(features, len(centres), design=False)
        delta = magnetic_correction(centres, probes, c, d, self.p, self.q)
        return delta, -d.sum(axis=0) if d is not None else np.zeros((3, 3))

    def design(self, centres, probes, features):
        """Linear design [probe,B,mu,column] in ppm. Trace axes 1,2 / 3 for isotropics."""
        xyz = _centres(centres)
        c, d = self._maps(features, len(xyz), design=True)
        return _design(xyz, probes, self.p, self.q, c, d)

    def readout(self, centres, charges, probes, source_shieldings):
        """Production (delta ppm, delta chi au) from total base tensors; host libloupdft, no GPU context.

        As in magnetic_observations, source_shieldings maps zeta to [site,B,mu] in ppm.
        Only nonzero features are evaluated; no pair matrices or separate training design.
        """
        xyz = _centres(centres)
        z = np.asarray(charges, dtype=float, order='C')
        if z.shape != (len(xyz),) or not np.isfinite(z).all() or np.any(z < 0):
            raise ValueError('expected finite nonnegative charges per source')
        weights = np.array([[w.get(k, 0.) for k in _FEATURES]
                            for w in (self.compensated, self.susceptibility)], dtype=float)

        def source(width):
            if width not in source_shieldings:
                raise ValueError(f'missing magnetic observation at zeta={width}')
            return ptr(np.ascontiguousarray(_tensor(source_shieldings[width], len(xyz))))

        current = weights[0, 5] or weights[1, 5]
        out = np.empty((len(probes.centres), 3, 3))
        chi = np.empty((3, 3))
        check(lib().ldft_gto_magnetic_readout(
            len(xyz), ptr(xyz), ptr(z), len(out), ptr(probes.centres), ptr(probes.zeta),
            c_double(self.p), c_double(self.q), c_double(_PPM), ptr(weights),
            source(0.) if weights[0, 4] or weights[1, 4] else None,
            source(self.p) if current else None, source(self.q) if current else None, ptr(out), ptr(chi)))
        return out, chi

    def _probes(self, centres, targets, collect):
        # Reuse requested observations, even for interleaved or repeated sites.
        keys = {k for w in (self.compensated, self.susceptibility) for k, v in w.items() if collect or v}
        widths = ([0.] if 'point' in keys else []) + ([self.p, self.q] if 'current' in keys else [])
        if not widths:
            return targets, {}
        lookup = {(*r, z): i for i, (r, z) in enumerate(zip(targets.centres, targets.zeta))}
        extra = []
        indices = {}
        for z in widths:
            rows = []
            for r in centres:
                key = (*r, z)
                if key not in lookup:
                    lookup[key] = len(targets.centres) + len(extra)
                    extra.append(key)
                rows.append(lookup[key])
            indices[z] = (slice(rows[0], rows[0] + len(rows))
                          if all(row == rows[0] + i for i, row in enumerate(rows)) else rows)
        if not extra:
            return targets, indices
        extra = np.asarray(extra)
        return MagneticProbes(np.vstack((targets.centres, extra[:, :3])),
                              np.concatenate((targets.zeta, extra[:, 3]))), indices

    def _apply(self, mol, targets, indices, sigma, return_parts):
        sources = {z: sigma[rows] for z, rows in indices.items()}
        xyz, z = mol.atom_coords(), mol.atom_charges()
        base = sigma[:len(targets.centres)]
        delta, chi = self.readout(xyz, z, targets, sources)
        if not return_parts:
            delta += base
            return delta, None
        features = magnetic_observations(xyz, z, sources, self.p, self.q)
        design = self.design(xyz, targets, features)
        return base + delta, dict(base=base, correction=delta, magnetizability=chi, features=features,
                                  source_shieldings=sources, design=design)
