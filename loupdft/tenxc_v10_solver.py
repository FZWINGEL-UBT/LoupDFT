"""Residual-certified PCG for restricted common-metric TenXC magnetic response."""

import numpy as np

from .molecular_nmr import _pcg


def _axis_norm(x):
    # A tiny nonzero source must not look like a solved zero axis when
    # squaring its elements underflows.
    with np.errstate(over='ignore', under='ignore'):
        norm = np.linalg.norm(x, axis=(1, 2))
    for k in np.flatnonzero((norm < 1.e-150) | ~np.isfinite(norm)):
        norm[k] = np.hypot.reduce(x[k].ravel())
    return norm


def solve_response(apply_a, rhs, de, tol, max_cycle, fits, *, stage, timings, inner_apply=None, floor=1.e-9,
                   verify=True):
    """Use mixed K only for corrections. Certify the full solution after every update.

    ``apply_a`` is the original FP64 operator; ``inner_apply`` may use a cached
    approximate Hessian. Empty ``fits`` selects direct FP64 PCG. The iteration
    budget is shared across refinements and exact corrections. Each axis
    retains its best true residual, not the recursive residual from PCG.
    ``floor`` is the absolute limit and the loosest relative limit (v10: 1e-9).
    ``verify=False`` (fast mode only) accepts an inner FP32 solve only if it is
    finite and meets ``tol`` on every direction; otherwise it falls through to
    full FP64 certification.
    """
    if not np.isfinite(tol) or tol <= 0 or max_cycle <= 0:
        raise ValueError('TenXC v10 requires positive finite tolerance and a positive iteration budget')
    norm_b = _axis_norm(rhs)
    if not np.isfinite(norm_b).all():
        raise RuntimeError(f'{stage}: nonfinite response source')
    scale = np.where(norm_b > 0, norm_b, 1.)

    # Compare ratios rather than forming tol * norm_b for tiny sources.
    def errors(norm):
        return np.maximum((norm / scale) / min(tol, floor), norm / floor)

    if not verify and fits and inner_apply is not None:
        try:
            for fit in fits:
                fit.set_k_single(True)
            u_fast, count, r_fast = _pcg(inner_apply, rhs, de, tol, max_cycle)
        finally:
            for fit in fits:
                fit.set_k_single(False)
        r_norm = _axis_norm(r_fast)
        if np.isfinite(u_fast).all() and np.isfinite(r_norm).all() and np.all(r_norm <= tol * scale):
            timings[stage + '_fp64_checks'] = 0
            timings[stage + '_max_abs_residual'] = float(r_norm.max())
            timings[stage + '_max_rel_residual'] = float(np.max(r_norm / scale))
            return u_fast, count

    u = np.zeros_like(rhs)
    r = rhs
    mixed = bool(fits)
    steps = checks = 0
    residual = norm_b
    error = errors(norm_b)
    projected = None
    while np.any(error >= 1.) and steps < max_cycle:
        # Keep the physical batch shape (the magnetic chart takes 3 axes)
        # but freeze certified directions. Rescale only extreme correction
        # sources so the PCG dots and single-precision input remain usable.
        active = error >= 1.
        target = min(.1, .25 / error.max())
        source = r if projected is None else projected
        rescale = active & ((residual < 1.e-20) | (residual > 1.e20))
        if not active.all() or rescale.any():
            source = source.copy()
            source[~active] = 0.
            source[rescale] /= residual[rescale, None, None]
        if mixed:
            try:
                for fit in fits:
                    fit.set_k_single(True)
                du, count, _ = _pcg(inner_apply if inner_apply is not None else apply_a,
                                    source, de, max(1e-5, target), max_cycle - steps)
            finally:
                for fit in fits:
                    fit.set_k_single(False)
        else:
            du, count, _ = _pcg(apply_a, source, de, target, max_cycle - steps)
        steps += count
        if rescale.any():
            du[rescale] *= residual[rescale, None, None]
        if not active.all():
            du[~active] = 0.
        if projected is not None:
            du += offset
            projected = None
        trial = u + du
        # Never pass a failed mixed correction to the physical operator.
        bad = ~np.isfinite(trial).all(axis=(1, 2))
        trial[bad] = u[bad]
        actual = rhs - apply_a(trial)
        checks += 1
        norm = _axis_norm(actual)
        proposed = errors(norm)
        # A previously solved direction is frozen, but still checked as
        # part of the full batch. No stale certificate on return.
        if not np.all(proposed[~active] < 1.):
            raise RuntimeError(f'{stage}: certified axis changed at fixed solution')
        failed = bad | ~np.isfinite(norm)
        stalled = active & (failed | ((norm >= .9 * residual) & (proposed >= 1.)))
        if not mixed and stage == 'zvec_real' and steps < max_cycle and stalled.all() and not failed.any():
            # Near the FD noise floor, A(u + du) - A(u) can differ from
            # A(du). Backtrack once on this stalled scalar correction only.
            # Charge a step and require the same true-residual progress.
            half = u + .5 * du
            half_r = rhs - apply_a(half)
            steps += 1
            checks += 1
            half_norm = _axis_norm(half_r)
            half_error = errors(half_norm)
            if np.all((half_norm < .9 * residual) | (half_error < 1.)):
                u, r, residual, error = half, half_r, half_norm, half_error
                continue
        reject = active & (failed | (norm >= residual))
        if reject.any():
            trial[reject] = u[reject]
            actual[reject] = r[reject]
            norm[reject] = residual[reject]
            proposed[reject] = error[reject]
        if (mixed and stage == 'zvec_real' and checks < 4 and steps < max_cycle and not stalled.any()
                and proposed.max() >= 1. and 1.e-20 <= residual.max() <= 1.e20):
            # One-vector residual projection (GCR; Eisenstat, Elman &
            # Schultz, SIAM J. Numer. Anal. 20, 1983). For this scalar
            # RHS, s = A du is already known from two FP64 certificates.
            # Supply only the orthogonal remainder to the next mixed CG.
            # The secant is predictive only: the FD action on the whole
            # trial still decides acceptance, including near cancellation.
            s = r - actual
            a = np.vdot(s, actual) / np.vdot(s, s)
            projected = actual - a * s
            offset = a * du
        u, r, residual, error = trial, actual, norm, proposed
        if stalled.any() or (mixed and checks >= 4):
            if not mixed:
                raise RuntimeError(f'{stage}: FP64 residual stalled at {error.max():.4g} times tolerance')
            # Solve only the outstanding true residual in FP64. A failed
            # mixed proposal has not overwritten a better iterate.
            mixed = False
    if np.any(error >= 1.):
        raise RuntimeError(f'{stage}: exhausted {steps} PCG steps; residual {error.max():.4g} times tolerance')
    timings[stage + '_fp64_checks'] = checks
    timings[stage + '_max_abs_residual'] = float(residual.max())
    timings[stage + '_max_rel_residual'] = float(np.max(residual / scale))
    return u, steps
