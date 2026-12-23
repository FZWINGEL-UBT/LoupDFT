"""TenXC magnetic panels: aligned sites, molecule/family splits and ppm observables."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import re
import sys

import numpy as np

from v72_audit_manifest import MAIN_GROUP_16, AROMATICS_SPEC, AROMATIC_REFS_SPEC
from tenxc_v9_ns372 import _FAMILY as NS_FAMILY


# Select a single reference convention per run. In particular the archived
# gas shifts are *not* absolute shieldings and have different reference species.
ARCHIVE = Path('/mnt/homes/zwingel/loupdft/parquet-proto/nmr')
PANELS = ('ns372', 'main16', 'heavy', 'aromatic', 'solvent')


def site(index, label, target, source):
    return dict(indices=[index], isotope=label.split('_')[0], label=label,
                target=float(target), source=source)


def geometry(atoms, family, sites):
    return dict(symbols=[a[0] for a in atoms], positions=[a[1:] for a in atoms],
                charge=0, family=family, sites=sites)


def _aromatics(names, root, contrasts_only):
    # Use the original trusted geometry builders rather than substituting a
    # different idealised ring. The archive formats its coordinates at 6 dp.
    sys.path.insert(0, str(root))
    try:
        import bench_aromatics_nmr as archive
    finally:
        sys.path.remove(str(root))
    if Path(archive.__file__).resolve().parent != root.resolve():
        raise ValueError('aromatic module not loaded from the selected archive')
    rings = {name: atoms for name, atoms, _ in archive.AROMATICS}
    specs = {name: (n, sites) for name, n, sites in AROMATICS_SPEC}
    cases = {}
    required = set()
    for name in names:
        n, records = specs[name]
        if len(rings[name]) != n:
            raise ValueError(f'{name}: archive atom count mismatch')
        sites = [site(i, label, val, 'gas_exp_shift') for i, label, _, iso, val in records]
        required.update(s['isotope'] for s in sites)
        cases[name] = geometry(rings[name], 'aromatic', sites)
    if not contrasts_only:
        for name, spec in AROMATIC_REFS_SPEC.items():
            idx = {iso: i for iso, i in spec['ref_indices'].items() if iso in required}
            if not idx:
                continue
            atoms, indices = archive.REFS[name]
            if len(atoms) != spec['natm'] or indices != spec['ref_indices']:
                raise ValueError(f'{name}: archive reference mismatch')
            cases[name] = dict(geometry(atoms, 'reference', []), reference=idx)
    for case in cases.values():
        case['positions'] = np.round(case['positions'], 6).tolist()
    return cases


def load_cases(panel, names, source=None, contrasts_only=False):
    if len(set(names)) != len(names):
        raise ValueError('duplicate or overlapping selections')
    if panel == 'ns372':
        from tenxc_v9_ns372 import load
        if source is None:
            raise ValueError('provide the external NS372 workbook via --source')
        # Schattenberg & Kaupp, SI S2/S13: fixed isotope span over the complete
        # *retained* benchmark. Never infer it from the test split, and never
        # use these scales for calibration. S13 rows 71/72 are site-weighted.
        full = load(source, ['all'])
        values = defaultdict(list)
        for case in full.values():
            for s in case['sites']:
                values[s['isotope']].append(s['target'])
        spans = {k: max(v) - min(v) for k, v in values.items()}
        if names == ['all']:
            names = list(full)
        cases = {name: full[name] for name in names}
        for case in cases.values():
            for s in case['sites']:
                s['span_ppm'] = spans[s['isotope']]
    elif panel == 'main16':
        refs = json.loads((source or ARCHIVE / 'refs/nmr_ccsdt_pcsseg2.json').read_text())['molecules']
        catalog = {name: (atoms, nuclei) for name, atoms, nuclei in MAIN_GROUP_16}
        cases = {}
        for name in names:
            atoms, nuclei = catalog[name]
            labels = refs[name]['nuclei']
            sites = [site(i, label, labels[f'{i}:{label}']['ccsdt'], 'GIAO-CCSD(T)/pcSseg-2')
                     for i, label in nuclei]
            cases[name] = geometry(atoms, _family(atoms), sites)
    elif panel == 'heavy':
        from v72_holdout_suite import NMR_HOLDOUT_MAIN_HEAVY
        catalog = {row['molecule']: row for row in NMR_HOLDOUT_MAIN_HEAVY}
        cases = {name: geometry(catalog[name]['atoms'], _family(catalog[name]['atoms']),
                                [site(*rec) for rec in catalog[name]['nuclei']]) for name in names}
    elif panel == 'aromatic':
        cases = _aromatics(names, source or ARCHIVE, contrasts_only)
    elif panel == 'solvent':
        from benchmarks.solvation_nmr.molecules import get_molecule
        cases = {}
        for name in names:
            m = get_molecule(name)
            if m.spin:
                raise ValueError('closed-shell cases only')
            cases[name] = dict(symbols=m.symbols, positions=m.positions, charge=m.charge,
                               family=m.formula, sites=[])
    else:
        raise ValueError(panel)
    if set(names) != {name for name, c in cases.items() if 'reference' not in c}:
        raise ValueError('incomplete panel')
    for name, c in cases.items():
        if panel != 'solvent' and not c['sites'] and not c.get('reference'):
            raise ValueError(f'{name}: no scored sites')
        seen = set()
        for s in c['sites']:
            s.setdefault('source', 'NS372 GIAO-CCSD(T)/pcSseg-3')
            if not s['indices'] or not np.isfinite(s['target']):
                raise ValueError(f'{name}: empty or missing site')
            for i in s['indices']:
                if i in seen or not 0 <= i < len(c['symbols']) or not re.fullmatch(r'\d+' + c['symbols'][i], s['isotope']):
                    raise ValueError(f'{name}: inconsistent or duplicated site {s}')
                seen.add(i)
        for iso, i in c.get('reference', {}).items():
            if not re.fullmatch(r'\d+' + c['symbols'][i], iso):
                raise ValueError(f'{name}: inconsistent reference site {i}')
    return cases


def _family(atoms):
    return 'elements:' + '-'.join(sorted({a[0] for a in atoms} - {'H'}))


def _ns_family(name):
    aliases = {'C2H2': 'HCCH', 'water': 'H2O', 'acetone': 'CH3COCH3'}
    return NS_FAMILY.get(aliases.get(name, name))


def split_keys(name, case):
    # Catch aliases such as HCCH/C2H2 and water/H2O across panels. Conservatively
    # keep isomers together, even across a saved-model reload or geometry change.
    formula = sorted(Counter(case['symbols']).items())
    keys = [f'name:{name.casefold()}', f'formula:{formula}', f"family:{case['family']}"]
    family = _ns_family(name)
    if family and family != case['family']:
        keys.append(f'family:{family}')
    if name.casefold() in {'pyridine', 'pyrrole', 'thiophene', 'furan', 'benzene', 'imidazole', 'pyrazole'}:
        keys.append('family:aromatic')
    return keys


def check_split(training, evaluation):
    from v72_holdout_suite import NMR_HOLDOUT_MAIN_HEAVY
    # Reserve the original blind panel even if it is not being scored *today*.
    # Formula keys prevent aliases in S23 from bypassing the pre-registered split.
    reserved = {f'name:{name.casefold()}' for name in AROMATIC_REFS_SPEC}
    reserved.add('family:aromatic')
    for row in NMR_HOLDOUT_MAIN_HEAVY:
        case = geometry(row['atoms'], 'heavy', [])
        reserved.update(split_keys(row['molecule'], case))
    for name, atoms, _ in MAIN_GROUP_16:
        reserved.update(split_keys(name, geometry(atoms, 'main16', [])))
    reserved.update(f'family:{NS_FAMILY[name]}' for name in AROMATIC_REFS_SPEC if name in NS_FAMILY)
    for symbols in (['O', 'H', 'H'], ['N', 'H', 'H', 'H'], ['C', 'S', 'S'], ['Si'] + ['C']*4 + ['H']*12):
        reserved.add(f'formula:{sorted(Counter(symbols).items())}')
    excluded = {key for keys in training.values() for key in keys}
    if excluded & reserved:
        raise ValueError(f'reserved calibration overlap {sorted(excluded & reserved)}')
    if training and len(training) < 2:
        raise ValueError('need multiple calibration molecules')
    for name, case in evaluation.items():
        overlap = excluded.intersection(split_keys(name, case))
        if overlap:
            raise ValueError(f'{name}: calibration overlap {sorted(overlap)}')


def metrics(errors):
    x = np.asarray(errors, float)
    return dict(n=len(x), bias=float(x.mean()), mae=float(np.abs(x).mean()),
                rmse=float(np.sqrt(np.mean(x*x))), max_abs=float(np.max(np.abs(x))))


def relative_mae(rows):
    """SI S13, including the P/S group R (normalise *before* grouping)."""
    groups = defaultdict(list)
    for row in rows:
        iso = row['isotope']
        error = 100 * abs(row['prediction'] - row['target']) / row['span_ppm']
        groups[iso].append(error)
        groups['all'].append(error)
        if iso != '1H':
            groups['heavy'].append(error)
        if iso in ('31P', '33S'):
            groups['R'].append(error)
    return {key: dict(n=len(v), percent=float(np.mean(v))) for key, v in groups.items()}


def summarize(rows, contrasts_only=False):
    """One observation per reported site, one weight per molecule for pair MAE."""
    errors, groups = defaultdict(list), defaultdict(list)
    for row in rows:
        iso, name = row['isotope'], row['molecule']
        err = row['prediction'] - row['target']
        errors[iso].append(err)
        if iso != '1H':
            errors['heavy'].append(err)
        groups[iso, name].append((row['indices'], err))
    pairs = defaultdict(dict)
    for (iso, name), sites in groups.items():
        if len(sites) < 2:
            continue
        diffs = [dict(indices=[i, j], error=e-f) for (i, e), (j, f) in combinations(sites, 2)]
        pairs[iso][name] = dict(mae=float(np.mean([abs(d['error']) for d in diffs])), pairs=diffs)
    result = dict(pair_contrasts={k: dict(molecules=v, macro_mae=float(np.mean([m['mae'] for m in v.values()])))
                                  for k, v in pairs.items()})
    if not contrasts_only:
        result['metrics'] = {k: metrics(v) for k, v in errors.items()}
        if rows and 'span_ppm' in rows[0]:
            result['relative_mae'] = relative_mae(rows)
            result['coverage'] = dict(molecules=len({r['molecule'] for r in rows}), sites=len(rows),
                                      population='NS372' if len(rows) == 372 else 'subset; not comparable to full NS372')
        result['sites'] = [dict(r, error=r['prediction'] - r['target']) for r in rows]
        if '33S' in errors:
            total = sum(map(abs, errors['heavy']))
            result['sulfur_fraction_of_heavy_absolute_error'] = sum(map(abs, errors['33S'])) / total if total else None
    return result


def score(cases, predictions, *, shifts=False, contrasts_only=False):
    refs = {iso: predictions[name][i] for name, case in cases.items()
            for iso, i in case.get('reference', {}).items()}
    rows = []
    for name, case in cases.items():
        for s in case['sites']:
            value = float(np.mean(predictions[name][s['indices']]))
            if shifts:
                # For pair-only evaluation delta_i-delta_j = sigma_j-sigma_i.
                value = -value if contrasts_only else float(refs[s['isotope']]) - value
            rows.append(dict(s, molecule=name, prediction=value))
    return summarize(rows, contrasts_only)


def paired_summary(control, candidate):
    """Bootstrap matched molecule draws, retaining complete site clusters.

    Pair MAEs are already reduced to a single observation per ring. For a
    single molecule there is no between-molecule uncertainty estimate.
    """
    from v72_holdout_suite import paired_cluster_bootstrap
    groups = defaultdict(list)
    for a, b in zip(control.get('sites', ()), candidate.get('sites', ()), strict=True):
        name, iso = a['molecule'], a['isotope']
        if (name, iso, a['indices'], a['target']) != (b['molecule'], b['isotope'], b['indices'], b['target']):
            raise ValueError('unpaired sites')
        row = dict(id=f"{name}:{iso}:{a['indices']}", cluster=name, err_control=a['error'], err_candidate=b['error'])
        groups[iso].append(row)
        if iso != '1H':
            groups['heavy'].append(row)
        if 'span_ppm' in a:
            scale = 100 / a['span_ppm']
            groups['relative_all_pct'].append(dict(row, err_control=a['error']*scale, err_candidate=b['error']*scale))
    for iso, group in control['pair_contrasts'].items():
        for name, val in group['molecules'].items():
            groups[f'pairs:{iso}'].append(dict(id=name, cluster=name, err_control=val['mae'],
                                                err_candidate=candidate['pair_contrasts'][iso]['molecules'][name]['mae']))
    report = {}
    for key, records in groups.items():
        n = len({r['cluster'] for r in records})
        if n == 1:
            report[key] = dict(n_clusters=1, n_items=len(records), delta_mae_ci95=None,
                               delta_mae=float(np.mean([abs(r['err_candidate']) - abs(r['err_control']) for r in records])))
            continue
        stats = paired_cluster_bootstrap(records)
        if stats['n_excluded']:
            raise ValueError('non-finite bootstrap input')
        report[key] = {k: stats[k] for k in ('n_items', 'n_clusters', 'delta_mae', 'delta_mae_ci95', 'n_boot', 'seed')}
    return report


def published_control(cases):
    """S6:S12 PBE0 is an absolute shielding for each already-averaged S2 site."""
    return summarize([dict(s, molecule=name, prediction=s['paper_pbe0'])
                      for name, case in cases.items() for s in case['sites']])


def ns372_subsets(cases, predictions):
    """Report separate counts for molecules that appeared in the old panels."""
    from v72_holdout_suite import NMR_HOLDOUT_MAIN_HEAVY
    legacy = {row['molecule'] for row in NMR_HOLDOUT_MAIN_HEAVY}
    development = {name.casefold() for name, *_ in MAIN_GROUP_16 + AROMATICS_SPEC} | {'hcch'}
    groups = defaultdict(dict)
    for name, case in cases.items():
        group = ('heavy14_overlap' if name in legacy else
                 'development_overlap' if name.casefold() in development else 'new_molecules')
        groups[group][name] = case
    return {key: dict(molecules=list(subset), **score(subset, predictions)) for key, subset in groups.items()}


def solvent_rows(cases, delta, teacher):
    # Raw solvation catalog has no CC labels. Each solute nucleus is a response
    # observation in that panel; for the other panels preserve their site means.
    isotopes = {'H': '1H', 'C': '13C', 'N': '15N', 'O': '17O', 'Si': '29Si'}
    for name, case in cases.items():
        if 'reference' in case:
            continue
        sites = case['sites'] or [dict(indices=[i], isotope=isotopes[s]) for i, s in enumerate(case['symbols'])]
        for s in sites:
            idx = s['indices']
            yield dict(indices=idx, isotope=s['isotope'], molecule=name,
                       prediction=float(delta[name][idx].mean()), target=float(teacher[name][idx].mean()))


def sulfur_diagnostic(cases, predictions):
    """Same prediction at the NS372 geometry, two labels; not a pooled score."""
    from v72_holdout_suite import NMR_HOLDOUT_MAIN_HEAVY
    result = {}
    for entry in NMR_HOLDOUT_MAIN_HEAVY:
        name = entry['molecule']
        if name not in cases or name not in ('OCS', 'H2S'):
            continue
        label = next(s for s in cases[name]['sites'] if s['isotope'] == '33S')
        _, _, original, source = next(s for s in entry['nuclei'] if s[1] == '33S')
        calc = float(np.mean(predictions[name][label['indices']]))
        result[name] = dict(prediction=calc, ns372_label=label['target'], ns372_error=calc - label['target'],
                            archive_label=original, archive_source=source, archive_error=calc - original,
                            archive_geometry_angstrom=entry['atoms'])
    return result
