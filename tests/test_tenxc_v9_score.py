"""CPU-only edge cases for the private NS372 sweep scorer."""

from pathlib import Path
import sys

import numpy as np
import pytest

TOOLS = str(Path(__file__).resolve().parents[1] / 'tools')
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import tenxc_v9_score as scoring


def test_reject_duplicate_tensor_and_missing_or_extra_checkpoint(tmp_path):
    p = tmp_path / '000.json'
    p.write_text('{"arms":{"loop":{"tensor_ppm":[1],"tensor_ppm":[2]}}}')
    with pytest.raises(ValueError, match='duplicate key tensor_ppm'):
        scoring._read(p)
    with pytest.raises(ValueError, match='001.json'):
        scoring._paths(tmp_path, 2)
    (tmp_path / '000-copy.json').write_bytes(p.read_bytes())
    with pytest.raises(ValueError, match='000-copy.json'):
        scoring._paths(tmp_path, 1)


def test_lofo_keeps_formula_links_transitive_and_never_uses_diagnostic_arms():
    # Family B links A to C through two different compositions. Allowing even
    # one held-out observation in the selection set favors PBE0 over loop.
    cases = {i: dict(family=f, symbols=list(formula)) for i, (f, formula) in enumerate([
        ('A', 'HO'), ('B', 'OH'), ('B', 'NC'), ('C', 'CN'), ('D', 'FF'), ('E', 'HH')])}
    sites = list(cases.values())
    predictions = {a: np.full(6, 20.) for a in scoring.CANDIDATES}
    predictions['pbe0'] = np.array([0., 0., 0., 0., 1., 0.])
    predictions['loop'] = np.array([8., 8., 8., 8., 0., 2.])
    for a in ('loop-az24', 'v8', 'paper_pbe0'):
        predictions[a] = np.zeros(6)
    # Only the scaled objective selects loop over PBE0 on D,E.
    result, ids, folds = scoring._lofo(scoring._folds(cases), sites, predictions,
                                       np.zeros(6), np.array([1., 1., 1., 1., 3., 1.]))
    assert len(set(ids[:4])) == 1
    assert folds[ids[0]]['train_sites'] == 2
    np.testing.assert_array_equal(result, [8., 8., 8., 8., 1., 0.])
    assert folds[ids[-1]]['arm'] == 'pbe0'


def test_molecule_draws_preserve_site_weights_and_candidate_minus_control_sign():
    # Drawing sites independently could give +3, but complete molecule A has
    # +2 ppm MAE difference. The pooled difference is 2/3, not the macro 0.
    x = np.array([[0., 1.], [0., 3.], [5., 3.]])
    summary = scoring._summary(['pbe0', 'loop'], np.array(['A', 'A', 'B']), x, np.ones(3))
    loop = summary['arms']['loop']
    assert loop['delta_vs_pbe0']['mae_ppm'] == pytest.approx(2/3)
    assert loop['ci95_vs_pbe0']['mae_ppm'] == pytest.approx([-2., 2.])


def test_reversed_order_diagnostic_never_matches_across_molecules_or_isotopes():
    sites = [dict(molecule=m, isotope=i, indices=[n]) for n, (m, i) in enumerate([
        ('A', '1H'), ('A', '1H'), ('A', '13C'), ('B', '1H')])]
    pred = {'pbe0': np.arange(4.), 'paper_pbe0': np.arange(3., -1., -1.)}
    flags = scoring._discrepancies(sites, pred)
    assert [f['sites'] for f in flags] == [sites[:2]]
