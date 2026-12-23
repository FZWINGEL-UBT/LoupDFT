"""Matched native SCF -> returned full tensor. Diagnostics are outside paired timings."""
from __future__ import annotations

import os
import subprocess
import time

import numpy as np

import v72_bench_logger as log
from tenxc_v9_calibration import COLUMNS, model


NATIVE = ('pbe0', 'loop', *COLUMNS, 'loop-md')
CORRELATED = ('v8', 'screen', 'weighted', 'screen-weighted', 'v8-all-electron', 'v8-dobson')
ARMS = NATIVE + CORRELATED


def molecule(case, basis):
    from benchmarks.solvation_nmr.molecules import MoleculeSpec
    return MoleculeSpec(name='probe', formula='', symbols=case['symbols'], positions=case['positions'],
                        charge=case['charge']).build_pyscf_mol(basis)


def native_options(arm, config, fit):
    opts = {}
    if arm.startswith('loop'):
        from loupdft.tenxc_v9_loops import LoopConfig
        opts['loop'] = LoopConfig(strength=config.loop_strength)
    if arm in COLUMNS or arm == 'loop-md':
        kind = arm.removeprefix('loop-')
        opts['magnetic'] = model(kind, fit['models'][kind]['coefficients'])
    return opts


def solvent(name):
    if name is not None:
        from loupdft.solvation import ImplicitSolvent
        return ImplicitSolvent('c-pcm', solvent=name)
    return None


def native_diagnostic(mol, config, medium, *, probes=None, **options):
    from loupdft.gto_scf import NativeRKS
    from loupdft.molecular_nmr import _shielding_auxbasis, giao_shielding
    if not config.accuracy_only:
        t0 = time.perf_counter()
    aux = _shielding_auxbasis(mol, config.auxbasis)
    with NativeRKS(mol, xc='pbe0', auxbasis=aux, grid_level=3, conv_tol=1.e-10,
                   conv_tol_grad=1.e-7, coarse_grid_level=0, coarse_switch=.01,
                   single_switch=1.e-4, solvent=solvent(medium)) as mf:
        mf._purpose = 'nmr'
        mf.kernel()
        if not mf.converged:
            raise RuntimeError('PBE0 SCF not converged')
        sigma, parts = giao_shielding(mf, probes=probes, return_parts=True, **options)
        if not config.accuracy_only:
            elapsed = time.perf_counter() - t0
        times = parts['timings']
        if not times['cphf_gpu']:
            raise RuntimeError('in-core native device CPHF did not engage')
        if options.get('loop') and mol.nelectron > 2 and not times['loop_triangles']:
            raise RuntimeError('loop did not engage')
        metadata = dict(scf_cycles=mf.cycles, resident_scf=getattr(mf, 'resident_scf', False), auxbasis=aux,
                        naux=mf.fit.naux, fit_method=mf.fit_method, k_method=mf.k_method)
        if config.accuracy_only:
            metadata.update({k: times[k] for k in ('cphf_gpu', 'cphf_residual', 'cphf_iterations', 'loop_triangles')
                             if k in times})
        else:
            metadata.update(wall_s=elapsed, response=times, scf=mf.timings)
        if 'magnetic' in parts:
            metadata['delta_magnetizability_au'] = parts['magnetic']['magnetizability']
        return sigma, metadata, parts.get('magnetic')


def native_diagnostics(mol, config, fit, medium, probes):
    """One solve per Hessian. Only production() is used to measure a candidate."""
    for parent in ('pbe0', 'loop'):
        arms = [a for a in config.arms if a in NATIVE and a.startswith('loop') == (parent == 'loop')]
        if not arms:
            continue
        options = native_options(parent, config, fit)
        projected = [a for a in arms if a != parent]
        if projected:
            # When point is the only ablation, its design needs no extra source
            # probes. Otherwise the C+D design subsumes both cheaper maps.
            basis = 'point' if projected == ['point'] else 'md'
            options['magnetic'] = model(basis)
        sigma, meta, observations = native_diagnostic(mol, config, medium, probes=probes, **options)
        meta.pop('delta_magnetizability_au', None)
        meta['shared_diagnostic_arms'] = arms
        if parent in arms:
            yield parent, sigma, meta
        for arm in projected:
            from loupdft.tenxc_v9_magnetic import MagneticProbes
            magnetic = native_options(arm, config, fit)['magnetic']
            targets = probes if probes is not None else MagneticProbes.nuclei(mol)
            correction, chi = magnetic.readout(mol.atom_coords(), mol.atom_charges(), targets,
                                               observations['source_shieldings'])
            kind = arm.removeprefix('loop-')
            coeff = np.zeros(len(COLUMNS[basis]))
            coeff[[COLUMNS[basis].index(i) for i in COLUMNS[kind]]] = magnetic.coefficients
            np.testing.assert_allclose(correction, observations['design'] @ coeff, atol=1e-9, rtol=1e-10)
            yield arm, sigma + correction, dict(meta, delta_magnetizability_au=chi, offline_projection=True)


def correlated(mol, arm, config, medium, *, probes=None, diagnostic=True, start=None):
    from loupdft.tenxc_v7 import TenXCV7
    from loupdft.tenxc_v7_nmr import giao_shielding
    screen = arm in ('screen', 'screen-weighted')
    weighted = arm in ('weighted', 'screen-weighted')
    ctor = TenXCV7.v9 if screen else TenXCV7.v8
    extra = {}
    if screen:
        extra['mr_eta'] = config.eta
    if weighted:
        extra['exchange_residual_tol'] = config.residual_tol
    if not config.accuracy_only and start is None:
        start = time.perf_counter()
    with ctor(mol, lr_compress=0., use_thc=False, for_response=True, auxbasis=config.auxbasis,
              frozen_core=arm != 'v8-all-electron', conv_tol=1.e-10, conv_tol_grad=1.e-7,
              grid_level=3, solvent=solvent(medium), **extra) as tx:
        tx.run_scf_only()
        if not tx.result.converged:
            raise RuntimeError(f'{arm} SCF not converged')
        result = giao_shielding(tx, use_thc=False, ralda_mode=2, probes=probes, tol=config.tol,
                                current_mgga=arm == 'v8-dobson', return_parts=diagnostic)
        if not config.accuracy_only:
            elapsed = time.perf_counter() - start
        if screen and tx.mr_eta != config.eta:
            raise RuntimeError('screening did not engage')
        if weighted and tx.exchange_stats is None:
            raise RuntimeError('combined exchange did not engage')
        if not diagnostic:
            return result, elapsed
        sigma, parts = result
        log.assert_backend_match(False, parts['used_thc'], arm)
        meta = dict(scf_cycles=tx.result.n_iter, auxbasis=config.auxbasis, naux=tx.fit_j.naux,
                    frozen_core=tx.frozen_core, nomega=tx.nomega, ec_mr_os=parts['ec_mr_os'],
                    mr_eta=tx.mr_eta if screen else 0., exchange=tx.exchange_stats if weighted else None)
        if config.accuracy_only:
            meta.update({k: v for k, v in parts['timings'].items() if k.endswith('_iterations')})
            if weighted:
                meta['exchange'] = {k: v for k, v in tx.exchange_stats.items() if k.endswith(('_rank', '_fraction'))}
        else:
            meta.update(wall_s=elapsed, response=parts['timings'], scf=tx.result.timings)
        return sigma, meta


def production(case, arm, config, fit, medium):
    # No extra density, return_parts, spatial diagnostics or design matrix on
    # either arm. Both sides include molecule/basis setup, fit and native SCF.
    if arm in NATIVE:
        from loupdft.molecular_nmr import shielding
        options = native_options(arm, config, fit)
        start = time.perf_counter()
        tensor, _, mf = shielding(case['symbols'], case['positions'], basis=config.basis,
                                  charge=case['charge'], xc='pbe0', device='native',
                                  auxbasis=config.auxbasis, grid_level=3, return_mf=True,
                                  solvent=solvent(medium), **options)
        elapsed = time.perf_counter() - start
        mf.close()
        return tensor, elapsed
    start = time.perf_counter()
    return correlated(molecule(case, config.basis), arm, config, medium, diagnostic=False, start=start)


def _apps(index):
    proc = subprocess.check_output(['nvidia-smi', f'--id={index}', '--query-compute-apps=pid',
                                    '--format=csv,noheader,nounits'], text=True)
    return sum(int(pid) != os.getpid() for pid in proc.splitlines() if pid.isdigit())


def benchmark(case, candidate, config, fit, medium, reference):
    """Mirrored, same-process, fresh fits. Warm calls establish path and repeatability."""
    arms = {'A': 'pbe0', 'B': candidate}
    warm = {}
    for arm in arms.values():
        sigma, seconds = production(case, arm, config, fit, medium)
        np.testing.assert_allclose(sigma, reference[arm][:len(sigma)], atol=1e-4, rtol=0.)
        warm[arm] = dict(wall_s=seconds, tensor_ppm=sigma)
    change = float(np.max(np.abs(warm['pbe0']['tensor_ppm'] - warm[candidate]['tensor_ppm'])))
    orders = {}
    for order in ('ABBA', 'BAAB'):
        samples, pairs = [], []
        before = log.query_gpu_telemetry(config.gpu)
        others = _apps(config.gpu)
        total = 0.
        while total < config.seconds:
            block = {'A': [], 'B': []}
            for letter in order:
                arm = arms[letter]
                # Board-level sampling and host HWM are explicitly labelled: neither
                # is a private allocation count. Polling is outside the wall timer.
                with log.GpuVramSampler(interval_s=.05, gpu_index=config.gpu) as mem:
                    tensor, elapsed = production(case, arm, config, fit, medium)
                np.testing.assert_allclose(tensor, warm[arm]['tensor_ppm'], atol=1e-4, rtol=0.)
                samples.append(dict(arm=arm, wall_s=elapsed, host_process_hwm_mib=log.host_rss_peak_mib(),
                                    board_peak_mib=mem.peak_board_mib if mem.samples else None,
                                    board_samples=mem.samples, peak_power_w=mem.peak_power_w if mem.samples else None))
                total += elapsed
                block[letter].append(elapsed)
            pairs.append((np.mean(block['A']), np.mean(block['B'])))
        orders[order] = dict(samples=samples, before=before, after=log.query_gpu_telemetry(config.gpu),
                             other_compute_processes=[others, _apps(config.gpu)], sustained_wall_s=total,
                             summary=log.summarize_abba_pairs(pairs, label_a='pbe0', label_b=candidate))
    return dict(warmup=warm, max_delta_ppm=change, orders=orders)
