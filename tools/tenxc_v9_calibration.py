"""Train-only tensor contractions, no-intercept C++ fit and spatial diagnostics."""
from __future__ import annotations

import io
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


# Shared coefficients for every site. Current = total finite-width shielding
# difference, not a rescaling of a gauge-dependent paramagnetic contribution.
COMPENSATED = ('point', 'current', 'coordination')
SUSCEPTIBILITY = ('point', 'current')
# Columns in the shared C+D design. Point has no finite-width source request.
COLUMNS = {'point': (0, 2, 3), 'm': (0, 1, 2), 'md': (0, 1, 2, 3, 4)}
WIDTHS = (0., 1.5, .3, .04, .01, .0025)


def model(kind, coeffs=None):
    from loupdft.tenxc_v9_magnetic import MagneticModel
    columns = COLUMNS[kind]
    base = MagneticModel(p=1.5, q=.3,
                         compensated={k: 0. for i, k in enumerate(COMPENSATED) if i in columns},
                         susceptibility={k: 0. for i, k in enumerate(SUSCEPTIBILITY, len(COMPENSATED)) if i in columns})
    return base if coeffs is None else base.with_coefficients(coeffs)


def training_rows(sites, sigma, design, teacher=None):
    """Use identical equivalent-site averages in the fit and the metrics."""
    base = np.trace(sigma, axis1=1, axis2=2) / 3
    columns = np.trace(design, axis1=1, axis2=2) / 3
    if teacher is not None:
        teacher = np.trace(teacher, axis1=1, axis2=2) / 3
    for site in sites:
        idx = site['indices']
        target = site['target'] if teacher is None else teacher[idx].mean()
        yield [*columns[idx].mean(axis=0), target - base[idx].mean()]


def fit_coefficients(rows, ridge):
    """Refit each ablation; the last column is always the target residual."""
    data = np.asarray(rows, dtype=float)
    p = len(COMPENSATED) + len(SUSCEPTIBILITY)
    if data.ndim != 2 or data.shape[1] != p + 1 or len(data) < p or not np.isfinite(data).all():
        raise ValueError(f'need at least {p} finite training rows with {p} physical features')
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError('ridge must be finite and nonnegative')
    out = {}
    # Build once outside any timed section. Keep compiler temporaries under
    # the workstation home too. No source-tree binaries or run-time ML stack.
    with tempfile.TemporaryDirectory(dir=Path.home()) as scratch:
        solver = Path(scratch) / 'fit'
        subprocess.run([os.environ.get('CXX', 'c++'), '-O2', '-std=c++17',
                        Path(__file__).with_name('tenxc_v9_fit.cpp'), '-o', solver],
                       check=True, env=dict(os.environ, TMPDIR=scratch))
        for kind, cols in COLUMNS.items():
            n = len(cols)
            buf = io.StringIO()
            buf.write(f'{len(data)} {n} {ridge}\n')
            np.savetxt(buf, data[:, [*cols, -1]], fmt='%.17g')
            result = subprocess.run([solver], input=buf.getvalue(), text=True, stdout=subprocess.PIPE)
            if result.returncode == 2:
                raise ValueError(f'{kind}: zero or rank-deficient training features')
            result.check_returncode()
            coeff = np.asarray(result.stdout.split(), dtype=float)
            if coeff.shape != (n,) or not np.isfinite(coeff).all():
                raise ValueError('native fit returned invalid coefficients')
            err = data[:, cols] @ coeff - data[:, -1]
            out[kind] = dict(coefficients=coeff.tolist(), train_rmse_ppm=float(np.sqrt(np.mean(err*err))))
    return out


def probe_grid(coords):
    """All nuclei, a bond midpoint, displaced point, and exterior points (bohr)."""
    from loupdft.tenxc_v9_magnetic import MagneticProbes
    centroid = coords.mean(axis=0)
    radius = np.max(np.linalg.norm(coords - centroid, axis=1))
    # A direction normal to the first bond avoids collinearity for linear cases.
    nearest = 1 + np.argmin(np.linalg.norm(coords[1:] - coords[0], axis=1))
    bond = coords[nearest] - coords[0]
    normal = np.cross(bond, np.eye(3)[np.argmin(np.abs(bond))])
    normal /= np.linalg.norm(normal)
    mid = coords[0] + .5*bond
    centres = np.vstack((coords, mid, mid + normal, centroid + (radius + 8)*normal,
                         centroid + (radius + 16)*normal))
    tags = [f'atom:{i}' for i in range(len(coords))] + [f'midpoint:0-{nearest}', 'near', 'remote:8', 'remote:16']
    probes = MagneticProbes(np.tile(centres, (len(WIDTHS), 1)), np.repeat(WIDTHS, len(centres)))
    return probes, dict(centres_bohr=centres.tolist(), labels=tags, zeta_bohr_minus2=WIDTHS)


def broadening(delta):
    """Frobenius decay of the *difference*, not the full PBE0 background.

    At fixed position T_p(zeta) ~ const*zeta**(3/2) I. Its leading term
    cancels in T_p-T_q, predicting 1/32 rather than 1/8 for zeta -> zeta/4.
    Report consecutive ratios, not a binary classification near a cancellation.
    """
    tensor = np.asarray(delta).reshape(len(WIDTHS), -1, 3, 3)
    norm = np.linalg.norm(tensor, axis=(-2, -1))
    decay = []
    for i in (-3, -2):
        ratio, exponent = [], []
        for a, b in zip(norm[i], norm[i+1]):
            ratio.append(float(b/a) if a > 0 else None)
            exponent.append(float(np.log(a/b)/np.log(4)) if min(a, b) > 0 else None)
        decay.append(dict(zeta=WIDTHS[i], ratio=ratio, effective_exponent=exponent))
    return dict(norm_ppm=norm.tolist(), decay=decay,
                broad_scaled_ppm=(norm[-3:]/np.asarray(WIDTHS[-3:])[:, None]**1.5).tolist())


def spatial_report(tensors):
    teacher = tensors['v8']
    control = tensors['pbe0']
    return {arm: dict(minus_pbe0=broadening(value - control),
                      remaining_vs_v8_ppm=np.linalg.norm(teacher - value, axis=(-2, -1)).reshape(len(WIDTHS), -1).tolist())
            for arm, value in tensors.items() if arm != 'pbe0'}
