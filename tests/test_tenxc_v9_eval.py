"""Workstation CPU protocol tests. Host magnetic routines require the built LOUPDFT_LIB."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]

import tenxc_v9_calibration as cal
import tenxc_v9_cases as panels


def test_native_relative_ridge_does_not_mix_channels_or_fit_a_constant():
    # Orthogonal, widely different physical scales. A zero-feature observation
    # cannot pull the other coefficients through an intercept.
    x = np.vstack((np.diag([.01, 2., .7, 500., 13.]), np.zeros(5)))
    y = np.array([-.02, 4., 7., -25., 6.5, 800.])
    fit = cal.fit_coefficients(np.column_stack((x, y)), ridge=.25)
    expected = np.array([-2., 2., 10., -.05, .5]) / 1.25
    np.testing.assert_allclose(fit['md']['coefficients'], expected, atol=1e-12)
    np.testing.assert_allclose(fit['point']['coefficients'], expected[[0, 2, 3]], atol=1e-12)
    np.testing.assert_allclose(fit['m']['coefficients'], expected[:3], atol=1e-12)


def test_point_projection_needs_only_unsmeared_source_tensors():
    from loupdft.tenxc_v9_magnetic import MagneticProbes
    xyz = np.array([[0., 0., 0.], [1.7, 0., 0.]])
    probes = MagneticProbes(xyz)
    sources = {0.: np.array([3*np.eye(3), 5*np.eye(3)])}
    correction, chi = cal.model('point', [.3, .01, -.7]).readout(xyz, [1, 9], probes, sources)
    assert np.linalg.norm(correction[1] - correction[0]) > .1
    assert np.trace(chi) > 0


def test_site_average_trace_and_optional_teacher_are_aligned():
    sigma = np.zeros((3, 3, 3))
    sigma[:, 1, 1] = [3., 900., 9.]
    sigma[:, 0, 1] = -999.
    sites = [dict(indices=[0, 2], target=5.)]
    design = np.stack((sigma, -sigma), axis=-1)
    np.testing.assert_allclose(list(cal.training_rows(sites, sigma, design)), [[2., -2., 3.]])
    # A v8 auxiliary fit must not depend on the independent CC target.
    sites[0]['target'] = -70.
    np.testing.assert_allclose(list(cal.training_rows(sites, sigma, design, 3*sigma)), [[2., -2., 4.]])


def _split(name, symbols, family):
    return panels.split_keys(name, dict(symbols=symbols, family=family))


@pytest.mark.parametrize('name,symbols', [('CS2', 'CSS'), ('water', 'HOH'), ('TMS', ['Si'] + ['C']*4 + ['H']*12),
                                          ('ammonia', 'NHHH'), ('furan', 'CCCCHHHHO'), ('SCO', 'SCO')])
def test_reserve_aromatics_references_and_heavy_aliases(name, symbols):
    train = {name: _split(name, symbols, 'other'), 'HF': _split('HF', 'HF', 'hydrogen_halide')}
    with pytest.raises(ValueError, match='reserved calibration'):
        panels.check_split(train, {})


def test_heavy_panel_is_never_available_to_calibration():
    from v72_holdout_suite import NMR_HOLDOUT_MAIN_HEAVY
    for entry in NMR_HOLDOUT_MAIN_HEAVY:
        name = entry['molecule']
        c = panels.load_cases('heavy', [name])[name]
        with pytest.raises(ValueError, match='reserved calibration'):
            panels.check_split({name: panels.split_keys(name, c), 'HF': _split('HF', 'HF', 'halide')}, {})


def test_reserve_heavy_family_across_panels():
    train = {'CH3PH2': _split('CH3PH2', 'CHHHHHP', 'phosphine'),
             'CF2': _split('CF2', 'CFF', 'carbene')}
    with pytest.raises(ValueError, match='phosphine'):
        panels.check_split(train, {})


def test_saved_split_rejects_family_and_formula_leakage():
    train = {'CF2': _split('CF2', 'CFF', 'carbene'), 'Oxirane': _split('Oxirane', 'CCHHHHO', 'cyclic_ether')}
    for name, symbols, family in [('ethylene oxide', 'CCHHHHO', 'ether'), ('Oxetane', 'CCCHHHHHHO', 'cyclic_ether')]:
        with pytest.raises(ValueError, match='calibration overlap'):
            panels.check_split(train, {name: dict(symbols=symbols, family=family)})


def test_main16_alias_is_never_an_independent_training_case():
    train = {'HCCH': _split('HCCH', 'HCCH', 'alkyne'), 'CF2': _split('CF2', 'CFF', 'carbene')}
    with pytest.raises(ValueError, match='reserved calibration'):
        panels.check_split(train, {})


def test_relative_mae_uses_fixed_isotope_spans_and_site_weights():
    rows = [dict(isotope=iso, target=0., prediction=x, span_ppm=span)
            for iso, x, span in [('31P', 1., 10.), ('33S', -2., 40.), ('33S', 8., 40.), ('1H', 0., 1.)]]
    stats = panels.relative_mae(rows)
    assert stats['R']['percent'] == pytest.approx(35/3)
    assert stats['all']['percent'] == pytest.approx(35/4)


def test_molecule_bootstrap_does_not_treat_sites_as_independent():
    rows = [dict(molecule=name, isotope='13C', target=0., prediction=0., indices=[idx])
            for name, idx in [('a', 0), ('a', 1), ('b', 0)]]
    candidate = [dict(r, prediction=e) for r, e in zip(rows, [1., -1., 4.])]
    stats = panels.paired_summary(panels.summarize(rows), panels.summarize(candidate))
    assert stats['13C']['n_clusters'] == 2
    assert stats['13C']['delta_mae'] == pytest.approx(2.)
    assert stats['13C']['delta_mae_ci95'] == [1., 4.]
    assert stats['pairs:13C']['delta_mae_ci95'] is None


def test_aromatic_pair_sign_and_molecule_weighting_without_reference():
    # Contrast errors [1,3,2] and [-8] must be weighted as two molecules,
    # not four independent observations. A one-site ring contributes no pair.
    cases = {name: {'sites': [panels.site(i, '13C', t, 'gas_exp_shift') for i, t in enumerate(values)]}
             for name, values in [('a', [5., 8., 2.]), ('b', [8., 2.]), ('c', [7.])]}
    results = {'a': np.array([25., 23., 31.]), 'b': np.array([20., 18.]), 'c': np.array([100.])}
    summary = panels.score(cases, results, shifts=True, contrasts_only=True)
    carbon = summary['pair_contrasts']['13C']
    assert carbon['macro_mae'] == pytest.approx(5.)
    assert carbon['molecules']['b']['pairs'][0]['error'] == pytest.approx(-8.)
    assert 'metrics' not in summary


def test_sulfur_error_share_uses_heavy_denominator_only():
    cases = panels.load_cases('heavy', ['H2S', 'OCS'])
    predictions = {}
    for name, case in cases.items():
        predictions[name] = np.zeros(len(case['symbols']))
        for site in case['sites']:
            predictions[name][site['indices']] = site['target'] + {'33S': -3., '1H': 100.}.get(site['isotope'], 1.)
    report = panels.score(cases, predictions)
    assert report['sulfur_fraction_of_heavy_absolute_error'] == pytest.approx(.75)
    assert report['metrics']['heavy']['bias'] == pytest.approx(-1.)


def test_broadening_uses_residual_tensors_not_background_or_trace():
    from loupdft.tenxc_v9_magnetic import MagneticProbes, magnetic_correction
    xyz = np.zeros((1, 3))
    probes = MagneticProbes(np.zeros((len(cal.WIDTHS), 3)), np.array(cal.WIDTHS))
    quadrupole = np.diag([1., -1., 0.])[None]
    baseline = np.ones((len(cal.WIDTHS), 3, 3)) * 100.
    tensors = {'pbe0': baseline, 'v8': baseline + magnetic_correction(xyz, probes, None, quadrupole),
               'm': baseline + magnetic_correction(xyz, probes, quadrupole, None)}
    report = cal.spatial_report(tensors)
    for arm, expected in [('m', 2.5), ('v8', 1.5)]:
        broad = report[arm]['minus_pbe0']['decay'][-1]
        assert broad['effective_exponent'][0] == pytest.approx(expected, abs=.05)
    assert cal.broadening(baseline - baseline)['decay'][0]['ratio'] == [None]


def test_accuracy_only_cannot_request_benchmark(tmp_path):
    from tenxc_v9_eval import parse_args
    with pytest.raises(SystemExit) as exc:
        parse_args(['--panel', 'ns372', '--test', 'HF', '--accuracy-only', '--timing', 'v8',
                    '--out', str(tmp_path / 'report.json')])
    assert exc.value.code == 2


@pytest.mark.parametrize('extra', [['--train', 'BH3', 'POH3'], ['--fit', 'prior.json']])
def test_full_benchmark_must_not_score_training_molecules(tmp_path, extra):
    from tenxc_v9_eval import parse_args
    with pytest.raises(SystemExit) as exc:
        parse_args(['--panel', 'ns372', '--test', 'all', '--out', str(tmp_path / 'report.json'), *extra])
    assert exc.value.code == 2


def test_full_benchmark_s13_from_external_paper_control():
    path = os.environ.get('LOUPDFT_NS372_XLSX')
    if not path:
        pytest.skip('External CC BY-NC workbook not supplied')
    cases = panels.load_cases('ns372', ['all'], Path(path))
    report = panels.published_control(cases)
    assert report['coverage']['molecules'] == 117
    assert report['relative_mae']['all']['n'] == 372
    assert report['relative_mae']['heavy']['n'] == 248
    # Compare against the workbook's own S13 aggregate, not a local baseline.
    from zipfile import ZipFile
    from xml.etree import ElementTree as ET
    with ZipFile(path) as book:
        root = ET.fromstring(book.read('xl/worksheets/sheet13.xml'))
    for key, row in [('all', 71), ('heavy', 72)]:
        expected = float(root.findtext(f'.//{{*}}c[@r="BH{row}"]/{{*}}v'))
        assert report['relative_mae'][key]['percent'] == pytest.approx(expected)


def test_published_geometry_sulfur_diagnostic_never_overwrites_targets():
    path = os.environ.get('LOUPDFT_NS372_XLSX')
    if not path:
        pytest.skip('External CC BY-NC workbook not supplied')
    train = ['BH3', 'POH3', 'CH3SH', 'CH3OH', 'NH2F', 'CF2']
    names = ['OCS', 'H2S', 'HCP', 'FNO']
    catalog = panels.load_cases('ns372', train + names, Path(path))
    cases = {name: catalog[name] for name in names}
    panels.check_split({n: panels.split_keys(n, catalog[n]) for n in train}, cases)
    zero = {name: np.zeros(len(c['symbols'])) for name, c in cases.items()}
    main = panels.score(cases, zero)
    diagnostic = panels.sulfur_diagnostic(cases, zero)
    subsets = panels.ns372_subsets(cases, zero)
    assert subsets['new_molecules']['molecules'] == ['HCP', 'FNO']
    assert subsets['heavy14_overlap']['molecules'] == ['OCS', 'H2S']
    for mol in ('OCS', 'H2S'):
        row = diagnostic[mol]
        assert abs(row['archive_error'] - row['ns372_error']) > 10.
        assert row['ns372_error'] == next(s['error'] for s in main['sites']
                                           if s['molecule'] == mol and s['isotope'] == '33S')
    assert main['metrics']['33S']['n'] == 2
