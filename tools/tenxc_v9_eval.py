#!/usr/bin/env python3
"""Small, explicitly selected closed-shell panels. Workstation measurements;
WSL requires tools/gpu.sh (FastMACE queue) and --accuracy-only.

Example (keep licensed inputs, models and reports outside the source tree):
  python tools/tenxc_v9_eval.py --panel ns372 --source "$LOUPDFT_NS372_XLSX" \
    --train BH3 POH3 CH3SH CH3OH NH2F CF2 --test OCS H2S HCP FNO \
    --arms pbe0 v8 m md loop screen weighted --out "$HOME/v9.json"
  python tools/tenxc_v9_eval.py --panel aromatic --test furan --contrasts-only \
    --fit "$HOME/v9.json" --arms pbe0 md --out "$HOME/v9-furan.json"

All coordinates Angstrom unless specified; all shieldings and shifts ppm.
NS372: Schattenberg & Kaupp, doi:10.1021/acs.jctc.1c00919.s002 (CC BY-NC 4.0).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import sys
import warnings

import numpy as np

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path[:0] = [str(ROOT), str(TOOLS)]

import tenxc_v9_calibration as cal
import tenxc_v9_cases as panels
import tenxc_v9_run as run
import v72_bench_logger as log


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--panel', choices=panels.PANELS, required=True)
    p.add_argument('--source', type=Path, help='NS372 XLSX, Main-16 CC JSON or trusted aromatics archive directory')
    p.add_argument('--test', nargs='+', required=True, help='explicit names, or all for unfitted NS372 only')
    training = p.add_mutually_exclusive_group()
    training.add_argument('--train', nargs='+', default=[])
    training.add_argument('--fit', type=Path, help='reuse calibration from a previous private JSON report')
    p.add_argument('--target', choices=('cc', 'v8'), default='cc', help='training labels only')
    p.add_argument('--ridge', type=float, default=.001, help='relative squared-column-norm penalty')
    p.add_argument('--arms', nargs='+', choices=run.ARMS, default=['pbe0', 'v8'])
    p.add_argument('--basis', default='pcSseg-2')
    p.add_argument('--auxbasis', default='def2-universal-jkfit')
    p.add_argument('--tol', type=float, default=1e-9, help='common magnetic solver tolerance')
    p.add_argument('--eta', type=float, default=.1)
    p.add_argument('--residual-tol', type=float, default=0., help='exchange discarded trace fraction (0 = exact)')
    p.add_argument('--loop-strength', type=float, default=1.)
    p.add_argument('--contrasts-only', action='store_true', help='aromatic shift differences, no reference calculations')
    p.add_argument('--spatial', action='store_true', help='probe full residual over position and exponent')
    p.add_argument('--solvent', help='also score matched C-PCM minus vacuum (not vs gas labels)')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--accuracy-only', action='store_true', help='queued WSL only: no timings or telemetry')
    mode.add_argument('--timing', nargs='+', default=[], choices=run.ARMS[1:], help='warm point-only ABBA/BAAB vs PBE0')
    p.add_argument('--seconds', type=float, default=3., help='minimum cumulative wall per timing order')
    p.add_argument('--gpu', type=int, default=0, help='physical index for nvidia-smi on this workstation')
    p.add_argument('--revision', default=os.environ.get('LOUPDFT_SOURCE_REVISION'), help='source archive revision')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    if 'all' in a.train + a.test and (a.panel != 'ns372' or a.test != ['all'] or a.train or a.fit):
        p.error('--test all is only valid for a full NS372 run without training or fitted coefficients')
    if len(a.arms) != len(set(a.arms)):
        p.error('distinct arm selections required')
    if a.contrasts_only and a.panel != 'aromatic':
        p.error('--contrasts-only applies to the gas-phase aromatic shifts')
    if a.panel == 'ns372' and not a.source and os.environ.get('LOUPDFT_NS372_XLSX'):
        a.source = Path(os.environ['LOUPDFT_NS372_XLSX'])
    if a.panel == 'main16' and not a.source:
        a.source = panels.ARCHIVE / 'refs/nmr_ccsdt_pcsseg2.json'
    if a.panel == 'aromatic' and not a.source:
        a.source = panels.ARCHIVE
    if a.train and a.panel != 'ns372':
        p.error('calibrate only on disjoint NS372 molecules')
    if set(a.arms) & {*cal.COLUMNS, 'loop-md'} and not (a.train or a.fit):
        p.error('magnetic arms need --train or --fit')
    if a.spatial and not {'pbe0', 'v8'} <= set(a.arms):
        p.error('spatial residuals need both pbe0 and v8')
    if a.timing and not {'pbe0', *a.timing} <= set(a.arms):
        p.error('include pbe0 and each timing candidate in --arms')
    if not (0 < abs(a.eta) < 9/32 and 0 <= a.residual_tol <= 1 and 0 < a.loop_strength < np.inf
            and 0 < a.tol < 1 and 0 < a.seconds < np.inf):
        p.error('invalid solver or ablation parameter')
    if ROOT in a.out.resolve().parents or any(a.out.resolve() == f.resolve() for f in (a.fit, a.source) if f):
        p.error('write a separate private report outside the source tree')
    return a


def require_execution_mode(accuracy_only):
    """Refuse WSL measurements and require the active queue holder as an ancestor."""
    wsl = 'microsoft' in os.uname().release.lower() or 'WSL_INTEROP' in os.environ
    if not accuracy_only:
        if wsl:
            raise RuntimeError('WSL is non-timing only; run tools/gpu.sh with --accuracy-only')
        return
    if not wsl:
        raise RuntimeError('--accuracy-only requires the WSL local_gpu.py run queue')
    marker = Path(os.environ.get('FASTMACE_LOCAL_GPU_MARKER', '~/.fastmace-local-gpu')).expanduser()
    path = marker / 'holder.json'
    if path.is_file():
        holder = json.loads(path.read_text())['pid']
        pid = os.getppid()
        while pid > 1:
            proc = Path('/proc') / str(pid)
            if pid == holder:
                args = proc.joinpath('cmdline').read_bytes().split(b'\0')
                if any(arg.rsplit(b'/', 1)[-1] == b'local_gpu.py' for arg in args) and b'run' in args:
                    return
                break
            stat = proc.joinpath('stat').read_text()
            pid = int(stat[stat.rfind(')') + 1:].split()[1])
    raise RuntimeError('missing active local_gpu.py run reservation for this process')


def _schema():
    return dict(compensated=list(cal.COMPENSATED), susceptibility=list(cal.SUSCEPTIBILITY),
                columns={k: list(v) for k, v in cal.COLUMNS.items()}, p=1.5, q=.3)


def calibrate(config, cases, split):
    rows = []
    history = {}
    for name in config.train:
        case = cases[name]
        mol = run.molecule(case, config.basis)
        sigma, meta, observations = run.native_diagnostic(mol, config, None, magnetic=cal.model('md'))
        teacher = None
        if config.target == 'v8':
            teacher, meta['teacher'] = run.correlated(mol, 'v8', config, None)
        rows.extend(cal.training_rows(case['sites'], sigma, observations['design'], teacher))
        history[name] = dict(geometry=log.canonical_geometry_hash(mol), scf=meta)
    return dict(training=split, panel=config.panel, details=history, feature_map=_schema(), target=config.target,
                basis=config.basis, auxbasis=config.auxbasis, ridge=config.ridge, n_sites=len(rows),
                models=cal.fit_coefficients(rows, config.ridge))


def evaluate(config, cases, fit):
    report = {}
    gas = {arm: {} for arm in config.arms}
    solv = {arm: {} for arm in config.arms}
    for name, case in cases.items():
        mol = run.molecule(case, config.basis)
        entry = dict(geometry_hash=log.canonical_geometry_hash(mol), nao=mol.nao, nocc=mol.nelectron//2)
        report[name] = entry
        probes = None
        if config.spatial:
            probes, entry['probes'] = cal.probe_grid(mol.atom_coords())
        for medium in ([None, config.solvent] if config.solvent else [None]):
            outputs, tensors = {}, {}
            print(f'{name} {medium or "gas"} {config.arms}', flush=True)
            native = {a: (t, m) for a, t, m in run.native_diagnostics(mol, config, fit, medium, probes)}
            for arm in config.arms:
                if arm in native:
                    tensor, meta = native[arm]
                else:
                    tensor, meta = run.correlated(mol, arm, config, medium, probes=probes)
                n = len(probes.centres) if probes is not None else mol.natm
                if tensor.shape != (n, 3, 3) or not np.isfinite(tensor).all():
                    raise ValueError(f'{name}/{arm}: invalid shielding tensor')
                tensors[arm] = tensor
                iso = np.trace(tensor[:mol.natm], axis1=1, axis2=2)/3
                (solv if medium else gas)[arm][name] = iso
                outputs[arm] = dict(tensor_ppm=tensor, nuclear_iso_ppm=iso, diagnostics=meta)
            if 'pbe0' in tensors:
                for arm in config.arms:
                    outputs[arm]['max_change_vs_pbe0_ppm'] = float(np.max(np.abs(tensors[arm] - tensors['pbe0'])))
            data = dict(arms=outputs)
            if config.spatial:
                data['spatial'] = cal.spatial_report(tensors)
            if config.timing:
                data['timing'] = {arm: run.benchmark(case, arm, config, fit, medium, tensors) for arm in config.timing}
            entry['c_pcm' if medium else 'gas'] = data
    scores = {}
    if config.solvent and 'v8' in gas:
        solvent_teacher = {name: solv['v8'][name] - gas['v8'][name] for name in cases}
    for arm in config.arms:
        summary = panels.score(cases, gas[arm], shifts=config.panel == 'aromatic', contrasts_only=config.contrasts_only)
        if config.panel == 'ns372':
            summary['subsets'] = panels.ns372_subsets(cases, gas[arm])
            summary['sulfur_reference_diagnostic'] = panels.sulfur_diagnostic(cases, gas[arm])
        if config.solvent:
            delta = {name: solv[arm][name] - gas[arm][name] for name in cases}
            summary['c_pcm_minus_vacuum_ppm'] = delta
            if 'v8' in gas:
                # Compare response differences only, never absolute solution shieldings against gas CC labels.
                rows = list(panels.solvent_rows(cases, delta, solvent_teacher))
                summary['solvent_response_vs_v8'] = panels.summarize(rows)
        scores[arm] = summary
    if config.panel == 'ns372':
        paper = panels.published_control(cases)
        paper['source'] = 'Schattenberg & Kaupp SI S6:S12 BH, PBE0/pcSseg-3 (published, not native timing)'
        scores['paper_pbe0'] = paper
    for arm, summary in scores.items():
        summary['paired_vs'] = {base: panels.paired_summary(scores[base], summary)
                                for base in ('pbe0', 'v8', 'paper_pbe0') if base != arm and base in scores}
    return dict(results=report, gas_observable=('shift_contrasts' if config.contrasts_only else
                                              'shifts' if config.panel == 'aromatic' else 'shieldings'), scores=scores)


def _encode(x):
    if isinstance(x, (np.ndarray, np.generic)):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def main(argv=None):
    config = parse_args(argv)
    require_execution_mode(config.accuracy_only)
    names = config.train + config.test
    catalog = panels.load_cases(config.panel, names, config.source, config.contrasts_only)
    test = {n: c for n, c in catalog.items() if n not in config.train}
    fit = None
    if config.fit:
        fit = json.loads(config.fit.read_text())['fit']
        if not fit or fit['panel'] != 'ns372' or not fit['training'] or fit['feature_map'] != _schema():
            raise ValueError('missing or incompatible calibration')
        if config.accuracy_only:
            fit.pop('details', None)  # Do not carry workstation phase records into an accuracy report.
    split = fit['training'] if fit else {n: panels.split_keys(n, catalog[n]) for n in config.train}
    panels.check_split(split, test)
    from loupdft._lib import lib_path
    os.environ.update(LOUPDFT_GTO_GPU_CPHF='1', LOUPDFT_NMR_TOL=str(config.tol), LOUPDFT_NMR_UK_THR='0')
    env = {k: v for k, v in os.environ.items() if k.startswith(('LOUPDFT_GTO_', 'LOUPDFT_NMR_', 'LOUPDFT_CPHF_'))
           or k in ('LOUPDFT_OZAKI', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'CUDA_VISIBLE_DEVICES')}
    meta = dict(host=socket.gethostname(), environment=env, device='native', grid=3,
                scf_tolerance=1e-10, scf_gradient=1e-7, units='angstrom, ppm',
                source_sha256=log.sha256_file(config.source / 'bench_aromatics_nmr.py' if config.panel == 'aromatic'
                                              else config.source) if config.source else None)
    if config.accuracy_only:
        meta['library_sha256'] = log.sha256_file(lib_path())
    else:
        meta.update(time=log.now_timestamps()['berlin'], library=log.resolve_library_info(lib_path()),
                    gpu=log.preflight_gpu_check(gpu_index=config.gpu))
    if config.panel == 'ns372':
        meta['reference'] = ('Schattenberg & Kaupp, doi:10.1021/acs.jctc.1c00919.s002, CC BY-NC 4.0; '
                             'selected S2 GIAO-CCSD(T)/pcSseg-3 at S23 CCSD(T)/cc-pVQZ geometries')
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*(not converged|failed to converge).*')
        if config.train:
            fit = calibrate(config, catalog, split)
            fit['source_sha256'] = meta['source_sha256']
            fit['solver_sha256'] = log.sha256_file(TOOLS / 'tenxc_v9_fit.cpp')
        results = evaluate(config, test, fit)
    options = vars(config).copy()
    if config.accuracy_only:
        for key in ('timing', 'seconds', 'gpu'):
            del options[key]
    report = dict(metadata=meta, config=options, cases=catalog, fit=fit, **results)
    config.out.write_text(json.dumps(report, indent=2, allow_nan=False, default=_encode) + '\n')
    print(json.dumps({arm: dict(metrics=score.get('metrics'), pairs=score['pair_contrasts'],
                                coverage=score.get('coverage'), relative_mae=score.get('relative_mae'))
                      for arm, score in results['scores'].items()}, allow_nan=False, default=_encode))


if __name__ == '__main__':
    main()
