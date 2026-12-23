#!/usr/bin/env python3
"""Score complete, unfitted NS372 sweep lanes. Keep derived reports outside the repository.

Schattenberg & Kaupp, doi:10.1021/acs.jctc.1c00919.s002 (CC BY-NC 4.0),
S2/S6–12/S13. One vote per published site after averaging equivalent atoms.
Primary: default loop vs native PBE0. Other arms, exclusions and LOFO are
exploratory; no selection on V8, the angular diagnostic or the published PBE0.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from tenxc_v9_cases import load_cases
from tenxc_v9_sweep import arm_specs, validate_manifest, validate_record
from v72_bench_logger import sha256_file


PRIOR = {'BH3', 'POH3', 'CH3SH', 'CH3OH', 'NH2F', 'CF2',
         'HCP', 'FNO', 'OCS', 'H2S', 'HCOOH', 'Oxirane', 'BF', 'BF3'}
AMBIGUOUS = {'HCONH2', 'Pyrazole', 'Imidazole', 'CH3CNH2'}
ANGULAR = 'loop-az24'
CANDIDATES = [a for a in arm_specs('native') if a != ANGULAR]  # PBE0 first for ties
BOOT, SEED = 10000, 20261215


def _read(path):
    def unique(pairs):
        data = {}
        for k, v in pairs:
            if k in data:
                raise ValueError(f'{path}: duplicate key {k}')
            data[k] = v
        return data
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)


def _paths(folder, count):
    paths = [folder / f'{i:03}.json' for i in range(count)]
    actual = set(folder.glob('*.json')) - {folder / 'manifest.json'}
    if actual != set(paths):
        raise ValueError(f'{folder}: missing or unexpected shards {sorted(p.name for p in actual ^ set(paths))}')
    return paths


def _collect(root, source, cases):
    manifests, tensors = {}, defaultdict(list)
    fingerprints, diagnostics, gaps = {}, defaultdict(list), {}
    source_hash = sha256_file(source)
    for lane in ('native', 'v8'):
        folder = root / lane
        manifest = manifests[lane] = _read(folder / 'manifest.json')
        validate_manifest(manifest, lane, source_hash)
        for i, (name, path) in enumerate(zip(cases, _paths(folder, len(cases)), strict=True)):
            record = _read(path)
            validate_record(record, manifest, i, name, cases[name])
            if lane == 'native':
                gaps[name] = record['gap_ha']
            fingerprint = record['pyscf_geometry_hash']
            if not fingerprint or fingerprints.setdefault(name, fingerprint) != fingerprint:
                raise ValueError(f'{name}: PySCF geometry/basis mismatch across lanes')
            for arm, result in record['arms'].items():
                tensors[arm].append(np.asarray(result['tensor_ppm'], float))
                diagnostics[arm].append(result['diagnostics'])
    for key in ('source_files', 'library_sha256', 'revision'):
        if manifests['native']['protocol'][key] != manifests['v8']['protocol'][key]:
            raise ValueError(f'incompatible native and v8 manifests: {key}')
    native = arm_specs('native')
    if len(native) != 14 or set(tensors) != set(native) | {'v8'}:
        raise ValueError('incomplete loop sweep')
    predictions, activation = {}, {}
    for arm in [*native, 'v8']:
        # Do not consume an arm's precomputed site scores or isotope means.
        values = []
        for case, tensor in zip(cases.values(), tensors[arm], strict=True):
            iso = tensor.trace(axis1=1, axis2=2) / 3
            values.extend(iso[s['indices']].mean() for s in case['sites'])
        predictions[arm] = np.asarray(values)
        diag = diagnostics[arm]
        audit = activation[arm] = dict(active=len(diag), max_iterations=max(d['cphf_iterations'] for d in diag))
        audit['max_site_spread_ppm'] = max(d['max_site_spread_ppm'] for d in diag)
        if arm in native:
            audit.update(max_residual=max(d['cphf_residual'] for d in diag),
                         max_dia_change_ppm=max(d['max_dia_delta_ppm'] for d in diag),
                         triangles=sum(d['loop_triangles'] for d in diag))
            changes = [np.max(np.abs(a-b)) for a, b in zip(tensors[arm], tensors['pbe0'], strict=True)]
            if arm != 'pbe0' and min(changes) == 0:
                raise ValueError(f'{arm}: unchanged PBE0 tensor for {list(cases)[np.argmin(changes)]}')
            audit['max_tensor_change_ppm'] = max(changes)
    angular = {name: np.max(np.abs(a-b)) for name, a, b in
               zip(cases, tensors[ANGULAR], tensors['loop'], strict=True)}
    qa = dict(manifests=manifests, activation=activation, angular_max_component_ppm=angular, native_gap_ha=gaps)
    return predictions, qa, tensors


def _sites(cases):
    return [dict(molecule=n, family=c['family'], isotope=s['isotope'], indices=s['indices'])
            for n, c in cases.items() for s in c['sites']]


def _groups(isotopes):
    return {'all': np.ones(len(isotopes), bool), 'heavy': isotopes != '1H',
            'R': np.isin(isotopes, ('31P', '33S')),
            **{i: isotopes == i for i in sorted(set(isotopes))}}


def _paper_check(source, groups, err, scale):
    # S13 reports P/S together, *after* normalizing with two distinct ranges.
    with ZipFile(source) as book:
        sheet = ET.fromstring(book.read('xl/worksheets/sheet13.xml'))
    checks = {}
    for row, key in enumerate(('1H', '11B', '13C', '15N', '17O', '19F', 'R', None, 'all', 'heavy'), 52):
        if key is None:
            continue
        for num, data in ((row, err), (row+11, err*scale)):
            ref = f'BH{num}'
            published = float(sheet.findtext(f".//{{*}}c[@r='{ref}']/{{*}}v"))
            calc = np.mean(np.abs(data[groups[key]]))
            if not np.isclose(calc, published, atol=1e-10, rtol=0):
                raise ValueError(f'paper PBE0 does not reproduce S13 {ref}: {calc} vs {published}')
            checks[ref] = calc
    return checks


def _paired(names, error, relative):
    """v72_holdout_suite paired_cluster_bootstrap convention; share draws across all arms."""
    _, ids, counts = np.unique(names, return_inverse=True, return_counts=True)
    k = len(counts)
    if k < 2:
        return {}
    # Resample whole molecules, then divide by drawn *site* count, not molecule count.
    draws = np.random.default_rng(SEED).integers(k, size=(BOOT, k))
    draws += k * np.arange(BOOT)[:, None]
    weights = np.bincount(draws.ravel(), minlength=BOOT*k).reshape(BOOT, k).astype(float)
    weights /= (weights @ counts)[:, None]
    result = {}
    for key, x in [('mae_ppm', np.abs(error)), ('rmse_ppm', error**2), ('rel_mae_pct', np.abs(relative))]:
        sums = np.zeros((k, error.shape[1]))
        np.add.at(sums, ids, x)
        samples = weights @ sums
        if key == 'rmse_ppm':
            np.sqrt(samples, out=samples)
        result[key] = np.percentile(samples[:, 1:] - samples[:, :1], [2.5, 97.5], axis=0).T.tolist()
    return result


def _summary(arms, names, error, scale, paired=True):
    rel = error * scale[:, None]
    metrics = dict(bias_ppm=error.mean(0), mae_ppm=np.abs(error).mean(0),
                   rmse_ppm=np.sqrt((error**2).mean(0)), rel_bias_pct=rel.mean(0),
                   rel_mae_pct=np.abs(rel).mean(0))
    bounds = _paired(names, error, rel) if paired else {}
    scores = {}
    for j, arm in enumerate(arms):
        row = scores[arm] = {k: v[j] for k, v in metrics.items()}
        if j:
            row['delta_vs_pbe0'] = {k: v[j]-v[0] for k, v in metrics.items()}
            if bounds:
                row['ci95_vs_pbe0'] = {k: v[j-1] for k, v in bounds.items()}
    return dict(molecules=len(set(names)), sites=len(names), arms=scores)


def _folds(cases):
    # Connected components prevent indirect leakage too (A/B share formula X,
    # B/C share Y). Ignore charge when defining composition, as in split_keys.
    links = defaultdict(set)
    for case in cases.values():
        links[tuple(sorted(case['symbols']))].add(case['family'])
    families = {c['family'] for c in cases.values()}
    folds = {}
    for f in sorted(families):
        if f in folds:
            continue
        component = {f}
        while True:
            prior = len(component)
            for group in links.values():
                if component & group:
                    component.update(group)
            if len(component) == prior:
                break
        folds.update(dict.fromkeys(component, f))
    return folds


def _lofo(folds, sites, predictions, target, scale):
    ids = np.asarray([folds[s['family']] for s in sites])
    out = np.empty(len(sites))
    report = {}
    for fold in sorted(set(ids)):
        test = ids == fold
        if test.all():
            raise ValueError('no formula-disjoint training families')
        # Native PBE0 wins a tie. Never use a diagnostic, v8, or paper result.
        loss = {a: np.mean(np.abs(predictions[a][~test]-target[~test])*scale[~test]) for a in CANDIDATES}
        choice = min(loss, key=loss.get)
        out[test] = predictions[choice][test]
        report[fold] = dict(families=sorted(f for f, k in folds.items() if k == fold), arm=choice,
                            train_sites=int((~test).sum()), train_rel_mae_pct=loss[choice],
                            test_sites=int(test.sum()))
    return out, ids, report


def _tails(keys, delta):
    order = np.argsort(delta, kind='stable')
    return {k: [dict(id=keys[i], delta_pp=float(delta[i])) for i in indices]
            for k, indices in [('best', order[:5]), ('worst', order[:-6:-1])]}


def _stability(arms, names, rel, sites):
    labels, ids, counts = np.unique(names, return_inverse=True, return_counts=True)
    totals = np.zeros((len(labels), len(arms)))
    np.add.at(totals, ids, np.abs(rel))
    gains = totals - totals[:, :1]
    omitted = (gains.sum(0)-gains) / (len(names)-counts[:, None])
    report = {}
    for j, arm in enumerate(arms[1:], 1):
        site_delta = np.abs(rel[:, j])-np.abs(rel[:, 0])
        report[arm] = dict(molecule_wins=int((gains[:, j]<0).sum()), site_wins=int((site_delta<0).sum()),
                           leave_one_molecule_out_delta_pp=[omitted[:, j].min(), omitted[:, j].max()],
                           molecule_contributions_pp=_tails(labels, gains[:, j]/len(names)),
                           site_changes_pp=_tails(sites, site_delta))
    return report


def _discrepancies(sites, predictions):
    # Basis/grid differences can also invert order. Flag possible swaps only;
    # the published mapping is immutable and no score uses alternative labels.
    native, paper = predictions['pbe0'], predictions['paper_pbe0']
    groups = defaultdict(list)
    for i, s in enumerate(sites):
        groups[s['molecule'], s['isotope']].append(i)
    inversions = []
    for group in groups.values():
        for i, j in combinations(group, 2):
            if (native[i]-native[j])*(paper[i]-paper[j]) < 0:
                inversions.append(dict(sites=[sites[i], sites[j]], native_ppm=native[[i,j]].tolist(),
                                       paper_ppm=paper[[i,j]].tolist()))
    return inversions


def score(source, root):
    cases = load_cases('ns372', ['all'], source)
    sites = _sites(cases)
    rows = [s for c in cases.values() for s in c['sites']]
    target = np.array([s['target'] for s in rows])
    scale = 100 / np.array([s['span_ppm'] for s in rows])
    names = np.array([s['molecule'] for s in sites])
    families = np.array([s['family'] for s in sites])
    groups = _groups(np.array([s['isotope'] for s in sites]))
    pred, qa, _ = _collect(root, source, cases)
    pred['paper_pbe0'] = np.array([s['paper_pbe0'] for s in rows])
    qa['paper_S13'] = _paper_check(source, groups, pred['paper_pbe0']-target, scale)
    qa['possible_site_inversions'] = _discrepancies(sites, pred)
    arms = [*CANDIDATES, ANGULAR, 'v8', 'paper_pbe0']
    error = np.column_stack([pred[a]-target for a in arms])
    rel = error*scale[:, None]
    components = _folds(cases)
    oof, fold_ids, folds = _lofo(components, sites, pred, target, scale)
    family_ids = sorted(set(families))
    prior_families = {cases[n]['family'] for n in PRIOR}
    selections = {**groups, 'excluding_prior14': ~np.isin(names, list(PRIOR)),
                  'excluding_prior_families': ~np.isin(families, list(prior_families)),
                  'excluding_prior_formula_clusters': ~np.isin(fold_ids, [components[f] for f in prior_families]),
                  'excluding_boron_fluoride': families != 'boron_fluoride',
                  'excluding_ambiguous_molecules': ~np.isin(names, list(AMBIGUOUS))}
    panels = {k: _summary(arms, names[m], error[m], scale[m]) for k, m in selections.items()}
    by_family = {}
    for f in family_ids:
        mask = families == f
        block = by_family[f] = _summary(arms, names[mask], error[mask], scale[mask], paired=False)
        for arm, vals in block['arms'].items():
            if arm != 'pbe0':
                vals['contribution_pp'] = vals['delta_vs_pbe0']['rel_mae_pct']*block['sites']/len(sites)
    stability = _stability(arms, names, rel, sites)
    for a, row in stability.items():
        row['isotope_wins'] = [k for k in groups if k not in ('all','heavy','R') and
                               panels[k]['arms'][a]['delta_vs_pbe0']['mae_ppm'] < 0]
        family_delta = [g['arms'][a]['delta_vs_pbe0']['rel_mae_pct'] for g in by_family.values()]
        row.update(family_wins=int(np.count_nonzero(np.array(family_delta) < 0)),
                   family_macro_delta_pp=np.mean(family_delta))
    for field, a, b in [('angular', ANGULAR, 'loop'), ('native_vs_paper', 'pbe0', 'paper_pbe0')]:
        diff = pred[a]-pred[b]
        qa[field] = {k: dict(mae_ppm=np.abs(diff[m]).mean(), bias_ppm=diff[m].mean(),
                             max_abs_ppm=np.abs(diff[m]).max()) for k,m in groups.items()}
        qa[field]['largest'] = [dict(site=sites[i], delta_ppm=diff[i]) for i in np.argsort(-np.abs(diff))[:10]]
    lofo = dict(folds=folds, choices=Counter(f['arm'] for f in folds.values()),
                scores={k: _summary(['pbe0','lofo'], names[m], np.column_stack((error[m,0], oof[m]-target[m])),
                                    scale[m], paired=False) for k,m in selections.items()})
    records = [dict(s, fold=fold_ids[i], lofo_arm=folds[fold_ids[i]]['arm'], lofo_prediction=oof[i],
                    lofo_error=oof[i]-target[i], signed_errors_ppm=dict(zip(arms, error[i])),
                    absolute_errors_ppm=dict(zip(arms, np.abs(error[i])))) for i, s in enumerate(sites)]
    return dict(source='Schattenberg & Kaupp, doi:10.1021/acs.jctc.1c00919.s002, CC BY-NC 4.0',
                primary='loop minus pbe0; negative delta MAE favors loop. All other contrasts exploratory.',
                bootstrap=dict(draws=BOOT, seed=SEED, clusters='molecule', ci='paired percentile 95%, marginal'),
                prior14=sorted(PRIOR), ambiguous=sorted(AMBIGUOUS),
                exclusions='Sensitivity only, not blinded. S13 full spans held fixed; no relabeling.',
                family_count=len(by_family), families=by_family, fixed=panels, stability=stability,
                exploratory_lofo=lofo, qa=qa, sites=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'root', 'out'):
        p.add_argument('--'+arg, type=Path, required=True)
    args = p.parse_args()
    if Path(__file__).resolve().parents[1] in args.out.resolve().parents:
        p.error('write the derived report outside the repository')
    report = score(args.source, args.root)
    args.out.write_text(json.dumps(report, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(report['fixed']['all']['arms']['loop'], allow_nan=False))


if __name__ == '__main__':
    main()
