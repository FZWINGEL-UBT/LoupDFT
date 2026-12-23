#!/usr/bin/env python3
"""Frozen, unfitted NS372 gas-phase protocol. Workstations only; one process per shard.

    python tools/tenxc_v9_sweep.py --source /private/ct1c00919_si_002.xlsx \
        --out /private/sweep --revision SOURCE_ID --lane native --shard 0/3

Repeat with 1/3 and 2/3, and independently for --lane v8. The private output is
resumable at molecule boundaries. No shieldings or offsets enter the calculations.
Schattenberg & Kaupp, doi:10.1021/acs.jctc.1c00919.s002 (CC BY-NC 4.0).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import warnings

import numpy as np

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
SCHEMA = 'tenxc-v9-ns372-v1'
ENV = dict(LOUPDFT_CPHF_F32='0', LOUPDFT_CPHF_TF32='0', LOUPDFT_GIAO_F32='0',
           LOUPDFT_GTO_GPU_CPHF='1', LOUPDFT_NMR_TOL='1e-9', LOUPDFT_NMR_UK_THR='0')
SETTINGS = dict(basis='pcSseg-2', auxbasis='def2-universal-jkfit', grid=3, tol=1e-9,
                scf_tol=1e-10, scf_gradient=1e-7, environment=ENV)


def arm_specs(lane):
    """The primary pair, 11 additional loop hypotheses and an angular check only."""
    if lane == 'v8':
        return {'v8': {}}
    if lane != 'native':
        raise ValueError(f'unknown lane: {lane}')
    default = dict(strength=1., radii=[.6, 1.2], cutoff=5., density_floor=.01, azimuths=12)
    arms = {'pbe0': {}, 'loop': default}
    for suffix, strength in [('025', .25), ('4', 4.), ('16', 16.)]:
        arms[f'loop-s{suffix}'] = dict(default, strength=strength)
    for radius in (6, 12, 18):
        for strength in (1, 4):
            arms[f'loop-r{radius:02}-s{strength}'] = dict(default, radii=[radius / 10], strength=float(strength))
    arms['loop-floor003'] = dict(default, density_floor=.003)
    arms['loop-floor03'] = dict(default, density_floor=.03)
    arms['loop-az24'] = dict(default, azimuths=24)
    return arms


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def geometry_hash(case):
    return digest({k: case[k] for k in ('symbols', 'positions', 'charge')})


def validate_manifest(manifest, lane, source_sha256):
    p = manifest.get('protocol', {})
    expected = dict(SETTINGS, lane=lane, arms=arm_specs(lane), source_sha256=source_sha256)
    if (manifest.get('schema') != SCHEMA or manifest.get('digest') != digest(p)
            or any(p.get(k) != v for k, v in expected.items()) or not p.get('revision')
            or len(p.get('library_sha256', '')) != 64 or not p.get('source_files')):
        raise ValueError(f'{lane}: incompatible NS372 protocol')


def _tensor(values, n):
    a = np.asarray(values, dtype=float)
    if a.shape != (n, 3, 3) or not np.isfinite(a).all():
        raise ValueError('invalid per-nucleus tensor')
    return a


def validate_record(record, manifest, index, name, case):
    """Check both resumed and independently scored records without loading a GPU library."""
    p = manifest['protocol']
    expected = dict(schema=SCHEMA, digest=manifest['digest'], index=index, name=name,
                    geometry_hash=geometry_hash(case), status='ok')
    arms = record.get('arms', {})
    if (any(record.get(k) != v for k, v in expected.items()) or arms.keys() != p['arms'].keys()
            or record.get('metadata', {}).get('library_sha256') != p['library_sha256']):
        raise ValueError(f'{name}: stale or incomplete molecule checkpoint')
    n = len(case['symbols'])
    if 'pbe0' in arms:
        if not np.isfinite(record.get('gap_ha', np.nan)) or record['gap_ha'] <= 0:
            raise ValueError(f'{name}: non-positive occupied/virtual gap')
        dia0 = _tensor(arms['pbe0'].get('dia_ppm'), n)
        sigma0 = _tensor(arms['pbe0'].get('tensor_ppm'), n)
    for key, arm in arms.items():
        d = arm.get('diagnostics', {})
        if (arm.get('active') is not True or arm.get('converged') is not True
                or not isinstance(d.get('cphf_iterations'), int) or d['cphf_iterations'] < 0):
            raise ValueError(f'{name}/{key}: inactive or unconverged response')
        sigma = _tensor(arm.get('tensor_ppm'), n)
        iso = np.asarray(arm.get('nuclear_iso_ppm'), float)
        if iso.shape != (n,) or not np.allclose(iso, np.trace(sigma, axis1=1, axis2=2)/3, rtol=0, atol=1e-10):
            raise ValueError(f'{name}/{key}: nuclear tensor/trace mismatch')
        if key == 'v8':
            if (not d.get('frozen_core') or not np.isfinite(d.get('ec_mr_os', np.nan)) or d['ec_mr_os'] == 0
                    or any(not 0 <= d.get(k, -1) < np.inf for k in ('zvec_real_iterations', 'zvec_imag_iterations'))):
                raise ValueError(f'{name}: missing v8 correlation or relaxation')
            continue
        triangles = d.get('loop_triangles', -1)
        change = np.max(np.abs(sigma - sigma0))
        if (d.get('cphf_gpu') is not True or not 0 <= d.get('cphf_residual', np.inf) <= p['tol']
                or not isinstance(triangles, int) or change != d.get('max_tensor_delta_ppm')
                or (triangles != 0 if key == 'pbe0' else triangles <= 0 or change == 0)):
            raise ValueError(f'{name}/{key}: invalid device response: {d}')
        dia = _tensor(arm.get('dia_ppm'), n)
        para = _tensor(arm.get('para_ppm'), n)
        delta = np.max(np.abs(dia - dia0))
        if (delta > 1e-8 or delta != d.get('max_dia_delta_ppm')
                or not np.allclose(dia + para, sigma, atol=1e-9, rtol=1e-12)):
            raise ValueError(f'{name}/{key}: inconsistent diamagnetic or total tensor')


def _arm(sigma, diagnostics, active, **parts):
    return dict(tensor_ppm=sigma, nuclear_iso_ppm=np.trace(sigma, axis1=1, axis2=2)/3,
                diagnostics=diagnostics, active=bool(active), converged=True, **parts)


def _native(record, mol, protocol):
    from loupdft.gto_scf import NativeRKS
    from loupdft.molecular_nmr import giao_shielding
    from loupdft.tenxc_v9_loops import LoopConfig

    # The squared imaginary loop and its first derivative vanish at zero field.
    # Share only the unperturbed state; each strength changes the CPHF Hessian.
    with NativeRKS(mol, xc='pbe0', auxbasis=protocol['auxbasis'], grid_level=protocol['grid'],
                   conv_tol=protocol['scf_tol'], conv_tol_grad=protocol['scf_gradient'],
                   coarse_grid_level=0, coarse_switch=.01, single_switch=1e-4) as mf:
        mf._purpose = 'nmr'
        mf.kernel()
        if not mf.converged:
            raise RuntimeError('PBE0 SCF not converged')
        no = mol.nelectron // 2
        record.update(gap_ha=float(mf.mo_energy[no] - mf.mo_energy[no-1]), scf_cycles=mf.cycles,
                      naux=mf.fit.naux, fit_method=mf.fit_method, k_method=mf.k_method,
                      resident_scf=mf.resident_scf)
        for key, spec in protocol['arms'].items():
            record['stage'] = key
            loop = LoopConfig(**spec) if spec else None
            sigma, parts = giao_shielding(mf, tol=protocol['tol'], return_parts=True, loop=loop)
            stats = parts['timings']
            dia = parts['dia']
            if key == 'pbe0':
                dia0, sigma0 = dia, sigma
            diag = dict(cphf_gpu=bool(stats['cphf_gpu']), cphf_iterations=int(stats['cphf_iterations']),
                        cphf_residual=float(stats['cphf_residual']), loop_triangles=int(stats.get('loop_triangles', 0)),
                        max_dia_delta_ppm=float(np.max(np.abs(dia - dia0))),
                        max_tensor_delta_ppm=float(np.max(np.abs(sigma - sigma0))))
            active = loop is None or (diag['loop_triangles'] > 0 and diag['max_tensor_delta_ppm'] > 0)
            record['arms'][key] = _arm(sigma, diag, active, dia_ppm=dia, para_ppm=parts['para'])


def _compute(record, case, protocol):
    import tenxc_v9_run as run
    import v72_bench_logger as log

    mol = run.molecule(case, protocol['basis'])
    if (mol.charge != case['charge'] or [mol.atom_pure_symbol(i) for i in range(mol.natm)] != case['symbols']
            or not np.isfinite(case['positions']).all()
            or not np.allclose(mol.atom_coords(unit='Angstrom'), case['positions'], rtol=0, atol=1e-9)):
        raise ValueError('input centers or charge changed while building molecule')
    record.update(nao=mol.nao, nocc=mol.nelectron//2, pyscf_geometry_hash=log.canonical_geometry_hash(mol))
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*(not converged|failed to converge|did not converge).*')
        if protocol['lane'] == 'native':
            _native(record, mol, protocol)
        else:
            # This API reports iterations and convergence warnings, not a numeric v8 residual.
            config = argparse.Namespace(auxbasis=protocol['auxbasis'], tol=protocol['tol'], accuracy_only=True)
            sigma, diag = run.correlated(mol, 'v8', config, None)
            record['arms']['v8'] = _arm(sigma, diag, diag['ec_mr_os'] != 0)
    # In S2 a rotating or symmetry-equivalent group is one site. Keep the
    # within-site spread visible; a fixed geometry need not have exact symmetry.
    groups = [s['indices'] for s in case['sites'] if len(s['indices']) > 1]
    for arm in record['arms'].values():
        iso = arm['nuclear_iso_ppm']
        arm['diagnostics']['max_site_spread_ppm'] = max((float(np.ptp(iso[g])) for g in groups), default=0.)


def _publish(path, data):
    """Link a complete fsynced file, never replace another NFS shard's winner."""
    from tenxc_v9_eval import _encode
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, allow_nan=False, default=_encode)
            f.flush()
            os.fsync(f.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError:
                if json.loads(path.read_text()) != json.loads(tmp.read_text()):
                    raise ValueError(f'conflicting checkpoint: {path}') from None
        finally:
            tmp.unlink()


def _manifest(args, library):
    import v72_bench_logger as log
    sources = [Path(__file__), TOOLS/'tenxc_v9_ns372.py', TOOLS/'tenxc_v9_run.py',
               TOOLS/'tenxc_v9_eval.py', TOOLS/'v72_bench_logger.py', ROOT/'benchmarks/solvation_nmr/molecules.py',
               *sorted((ROOT/'loupdft').glob('*.py'))]
    protocol = dict(SETTINGS, lane=args.lane, arms=arm_specs(args.lane), revision=args.revision,
                    source_sha256=log.sha256_file(args.source), library_sha256=log.sha256_file(library),
                    source_files={str(f.resolve().relative_to(ROOT)): log.sha256_file(f) for f in sources})
    manifest = dict(schema=SCHEMA, digest=digest(protocol), protocol=protocol)
    validate_manifest(manifest, args.lane, protocol['source_sha256'])
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lane', required=True, choices=('native', 'v8'))
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--shard', default='0/1', help='zero-based I/N over retained S23 order')
    parser.add_argument('--test', nargs='+', help='optional exact molecule names (intersection with shard)')
    parser.add_argument('--stop-file', type=Path, help='exit 75 before next molecule if present')
    args = parser.parse_args(argv)
    try:
        part, count = map(int, args.shard.split('/'))
    except ValueError:
        parser.error('expected --shard I/N')
    out = (args.out / args.lane).resolve()
    if not 0 <= part < count or ROOT in out.parents or out == ROOT:
        parser.error('require 0 <= I < N and private --out outside source tree')
    sys.path.insert(0, str(ROOT))
    import tenxc_v9_eval as evaluation
    import tenxc_v9_ns372 as ns
    import v72_bench_logger as log
    evaluation.require_execution_mode(False)
    os.environ.update(ENV)
    from loupdft._lib import lib_path
    cases = ns.load(args.source, ['all'])
    selected = set(args.test or cases)
    if args.test and (len(selected) != len(args.test) or not selected <= cases.keys()):
        parser.error('unknown or duplicate --test names')
    work = [(i, n) for i, n in enumerate(cases) if i % count == part and n in selected]
    if not work:
        parser.error('empty molecule shard')
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    manifest = _manifest(args, lib_path())
    _publish(out/'manifest.json', manifest)
    p = manifest['protocol']
    metadata = dict(library_sha256=p['library_sha256'], host=socket.gethostname())
    for i, name in work:
        case, path = cases[name], out/f'{i:03}.json'
        if path.exists():
            validate_record(json.loads(path.read_text()), manifest, i, name, case)
            continue
        if args.stop_file and args.stop_file.exists():
            return 75
        if 'gpu' not in metadata:
            metadata['gpu'] = log.preflight_gpu_check()
        print(f'{args.lane} {i:03} {name}', flush=True)
        record = dict(schema=SCHEMA, digest=manifest['digest'], index=i, name=name, metadata=metadata,
                      geometry_hash=geometry_hash(case), stage=args.lane, arms={})
        try:
            _compute(record, case, p)
            record['status'] = 'ok'
            validate_record(record, manifest, i, name, case)
            _publish(path, record)
        except (RuntimeError, ValueError, Warning, ArithmeticError, np.linalg.LinAlgError) as exc:
            failed = out/'failures'
            failed.mkdir(exist_ok=True)
            failure = dict(schema=SCHEMA, digest=manifest['digest'], index=i, name=name, metadata=metadata,
                           stage=record['stage'], status='failed', error=f'{type(exc).__name__}: {exc}')
            with tempfile.NamedTemporaryFile(dir=failed, prefix=f'{i:03}-', suffix='.json', mode='w', delete=False) as f:
                json.dump(failure, f, default=evaluation._encode, allow_nan=False)
            raise
    return 0


if __name__ == '__main__':
    sys.exit(main())
