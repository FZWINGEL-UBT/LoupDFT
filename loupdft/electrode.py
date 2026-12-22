"""Bounded constant-potential SCF and planar charge integration (ASE units)."""

import numpy as np
from ase.units import Hartree


def finite(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, int, np.floating, np.integer)):
        raise ValueError(f'{name} must be a finite real number')
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f'{name} must be a finite real number')
    return value


def target_mu(p, build, run, charge):
    """Return the electron reservoir potential in eV, or None for a canonical SCF."""
    if p.target_work_function is None and p.target_fermi is None:
        return None
    if charge is not None:
        raise ValueError('a potential target and a fixed charge are mutually exclusive')
    if p.target_work_function is not None and p.target_fermi is not None:
        raise ValueError('specify only one of target_work_function and target_fermi')
    if build.get('dipole_eamp', 0) != 0:
        raise ValueError('a vacuum potential target is undefined in an external field')
    if not build.get('dipole_correction') and str(build.get('coulomb_truncation')).lower() != '2d':
        raise ValueError("a potential target needs dipole_correction=True or coulomb_truncation='2d'")
    if 'countercharge_z' not in build:
        raise ValueError('set a fixed countercharge_z on the desired vacuum side, including at neutrality')
    if (str(build.get('smearing', '')).lower() in ('none', 'fixed', '')
            or finite(run.get('smearing_width', 0), 'smearing_width') <= 0):
        raise ValueError('a potential target needs a positive-width smearing')
    if p.target_fermi is not None:
        return finite(p.target_fermi, 'target_fermi')
    return -finite(p.target_work_function, 'target_work_function')


def solve_charge(evaluate, target, bounds, tol, maxiter):
    """Bracket a stable branch of dF/dN = target with q = Z - N. Leave the accepted state live."""
    if not isinstance(bounds, (tuple, list, np.ndarray)) or np.shape(bounds) != (2,):
        raise ValueError('charge_bounds must be a pair of finite charges in e')
    lo, hi = (finite(q, 'charge_bounds') for q in bounds)
    if not lo < hi:
        raise ValueError('charge_bounds must be increasing')
    if finite(tol, 'potential_tol') <= 0:
        raise ValueError('potential_tol must be positive (eV)')
    if isinstance(maxiter, bool) or not isinstance(maxiter, (int, np.integer)) or maxiter < 1:
        raise ValueError('potential_maxiter must be a positive integer')

    def residual(q):
        res = evaluate(q)
        mu = res['electron_mu'] * Hartree
        if not res['converged'] or not np.isfinite(mu) or not np.isfinite(res['energy']):
            raise RuntimeError(f'no converged finite electrode SCF at charge {q:g} e')
        if abs(mu - target) <= tol:
            # The conjugate potential is evaluated on the fixed sheet. An independent
            # flat vacuum sample beyond it checks that a vacuum reference really exists.
            side = 'high' if res['countercharge_side'] == 1 else 'low'
            sample = -res[f'work_function_{side}'] * Hartree
            if not np.isfinite(sample) or abs(sample - mu) > 0.02:
                raise RuntimeError(f'no matching flat {side} vacuum plateau beyond countercharge_z '
                                   f'(sample {sample:g}, electrode {mu:g} eV); increase vacuum and check the gate')
            return 0.0, res
        return mu - target, None

    left, result = residual(lo)
    if result is not None:
        return result
    right, result = residual(hi)
    if result is not None:
        return result
    if not left > 0 > right:
        raise RuntimeError(f'charge_bounds ({lo:g}, {hi:g}) do not bracket a stable target {target:g} eV: '
                           f'electron potentials {left + target:g}, {right + target:g} eV')
    # Safeguarded false position. Force bisection after a poorly contracting step;
    # a tiny bracket alone cannot certify convergence across a discontinuous SCF branch.
    bisect = False
    for _ in range(maxiter):
        width = hi - lo
        q = lo + width * (0.5 if bisect else left / (left - right))
        if not lo < q < hi:
            break
        value, result = residual(q)
        if result is not None:
            return result
        if value > 0:
            lo, left = q, value
        else:
            hi, right = q, value
        bisect = hi - lo > 0.9 * width
    raise RuntimeError(f'potential target did not converge to {tol:g} eV: '
                       f'charge bracket ({lo:g}, {hi:g}) e, residuals {left:g}, {right:g} eV')


def induced_charge(rho, reference, area, length, zmin, zmax):
    """Integrate -Δn over a z interval with periodic, piecewise-linear interpolation."""
    zmin, zmax = finite(zmin, 'zmin'), finite(zmax, 'zmax')
    if not 0 <= zmin < zmax <= length:
        raise ValueError('require 0 <= zmin < zmax <= Lz (Å)')
    delta = reference - rho
    n = len(delta)
    dz = length / n
    # Trapezoids on [0, k*dz], then the exact integral of the partial trapezoid.
    def integral(z):
        k = min(int(z / dz), n - 1)
        t = z / dz - k
        total = delta[:k].sum() + 0.5 * (delta[k] - delta[0])
        return total + t * (delta[k] + 0.5 * t * (delta[(k + 1) % n] - delta[k]))

    return float(area * dz * (integral(zmax) - integral(zmin)))
