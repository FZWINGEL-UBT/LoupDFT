"""NS372 importer. Set LOUPDFT_NS372_XLSX to the original external SI for integration tests."""

from collections import Counter
from math import dist, isfinite
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools import tenxc_v9_ns372 as ns


def test_isomer_in_site_column_and_sparse_isotope_header():
    # Synthetic values distinguish method and basis columns from the reference.
    refs = ns._references([
        (4, {'A': '19F', 'B': 'CHFCHF', 'C': '(cis)', 'D': '1', 'F': '2', 'G': '3'}),
        (5, {'B': 'CHFCHF ', 'C': '(trans)', 'D': '4', 'F': '5', 'G': '6'}),
        (6, {'B': '*', 'C': 'footnote'}),
    ], [[
        (4, {'A': '19F', 'B': 'CHFCHF (cis)', 'D': '2', 'BH': '-1'}),
        (5, {'B': 'CHFCHF (trans)', 'D': '5', 'BH': '7'}),
    ]])
    assert refs == {('CHFCHF (cis)', '19F'): [(2.0, -1.0)], ('CHFCHF (trans)', '19F'): [(5.0, 7.0)]}


def test_reject_swapped_paper_controls_even_for_equal_targets():
    refs = [(4, {'A': '15N', 'B': 'N2O', 'C': 'N (term.)', 'F': '2'})]
    controls = [(4, {'A': '15N', 'B': 'N2O', 'C': 'N (cent.)', 'D': '2', 'BH': '3'})]
    with pytest.raises(ValueError, match='inconsistent S2'):
        ns._references(refs, [controls])


def test_element_normalization_and_charge_are_not_part_of_the_coordinates():
    records = ns._structures([
        (3, {'A': 'ClF', 'C': 'CL ', 'D': '0', 'E': '0', 'F': '0'}),
        (4, {'C': 'f', 'D': '-1.6', 'E': '0', 'F': '0'}),
        (6, {'A': 'Li+', 'C': 'Li ', 'D': '0', 'E': '0', 'F': '0'}),
    ])
    assert records['ClF']['symbols'] == ['Cl', 'F']
    assert records['ClF']['positions'][1] == [-1.6, 0.0, 0.0]
    assert records['ClF']['charge'] == 0
    assert records['Li+']['charge'] == 1


def test_reject_modified_workbook_before_using_published_atom_order(tmp_path):
    path = tmp_path / 'resorted.xlsx'
    with ZipFile(path, 'w') as archive:
        archive.writestr('xl/worksheets/sheet2.xml', '<sheetData/>')
    with pytest.raises(ValueError, match='31533570.*MD5'):
        ns.load(path, ['H2S'])


@pytest.fixture(scope='module')
def workbook():
    path = os.environ.get('LOUPDFT_NS372_XLSX')
    if not path:
        pytest.skip('External CC BY-NC workbook not supplied (LOUPDFT_NS372_XLSX)')
    return Path(path)


@pytest.fixture(scope='module')
def benchmark(workbook):
    return ns.load(workbook, ['all'])


def test_paper_statistics_and_atom_coverage(benchmark):
    assert len(benchmark) == 117
    assert not {'O3', 'O3-', 'F3-'} & benchmark.keys()
    assert [s['isotope'] for s in benchmark['BH']['sites']] == ['1H']
    assert Counter(s['isotope'] for m in benchmark.values() for s in m['sites']) == {
        '1H': 124, '11B': 14, '13C': 93, '15N': 43, '17O': 31, '19F': 47, '31P': 14, '33S': 6,
    }
    for name, molecule in benchmark.items():
        symbols = molecule['symbols']
        assert len(molecule['positions']) == len(symbols)
        seen = []
        for site in molecule['sites']:
            assert isfinite(site['target'])
            assert {symbols[i] for i in site['indices']} == {site['isotope'].lstrip('0123456789')}
            seen.extend(site['indices'])
        assert sorted(seen) == [i for i, s in enumerate(symbols)
                                if s not in {'Li', 'Al', 'Cl'} and (name, s) != ('BH', 'B')]


def test_reproduce_paper_pbe0_statistics(workbook, benchmark):
    # S13 Paper Statistics: normalize *separately* by each retained isotope's
    # full range before pooling 31P + 33S (R) or pooling all sites.
    with ZipFile(workbook) as book:
        sheet = ET.fromstring(book.read('xl/worksheets/sheet13.xml'))
    groups = {}
    for molecule in benchmark.values():
        for site in molecule['sites']:
            groups.setdefault(site['isotope'], []).append(site)
    errors, relative = {}, {}
    for iso, sites in groups.items():
        targets = [s['target'] for s in sites]
        span = max(targets) - min(targets)
        errors[iso] = [abs(s['paper_pbe0'] - s['target']) for s in sites]
        relative[iso] = [100 * error / span for error in errors[iso]]

    def compare(row, isotopes):
        for column, source in ((row, errors), (row + 11, relative)):
            values = [value for iso in isotopes for value in source[iso]]
            published = sheet.findtext(f".//{{*}}c[@r='BH{column}']/{{*}}v")
            assert sum(values) / len(values) == pytest.approx(float(published), abs=1e-10)

    for row, iso in enumerate(('1H', '11B', '13C', '15N', '17O', '19F'), 52):
        compare(row, [iso])
    compare(58, ['31P', '33S'])
    compare(60, groups)
    compare(61, groups.keys() - {'1H'})


def test_selection_ions_and_geometry(workbook):
    names = ['N3-', 'HCNH+', 'CHFCHF (trans)', 'CHFCHF (cis)', 'HF']
    chosen = ns.load(workbook, names)
    assert list(chosen) == names
    assert [m['charge'] for m in chosen.values()] == [-1, 1, 0, 0, 0]
    assert 0.91 < dist(*chosen['HF']['positions']) < 0.93  # angstrom, not bohr
    assert [s['indices'] for s in chosen['N3-']['sites']] == [[0, 2], [1]]
    assert chosen[names[2]]['family'] == chosen[names[3]]['family']
    for name in names[2:4]:
        assert [s['isotope'] for s in chosen[name]['sites']] == ['1H', '13C', '19F']
    with pytest.raises(ValueError, match='duplicate'):
        ns.load(workbook, ['H2S', 'H2S'])
    with pytest.raises(ValueError, match='F3-'):
        ns.load(workbook, ['H2S', 'F3-'])


def test_site_averages_and_independent_reference_column(workbook, benchmark):
    # S6 repeats reference proton shieldings in D, independently of S2's
    # CCSD, triples and multiple basis columns. No SI values in the repository.
    with ZipFile(workbook) as book:
        sheet = ET.fromstring(book.read('xl/worksheets/sheet6.xml'))
    for name, first, groups in (
        ('BH', 103, [[1]]),
        ('CH3CH2F', 20, [[3, 4, 5], [6, 7]]),
        ('CH3PH2', 37, [[2, 5, 6], [3, 4]]),
        ('B2H6', 95, [[2, 3], [4, 5, 6, 7]]),
        ('Oxetane', 79, [[4], [5], [6, 8], [7, 9]]),
        ('CH3CNH2', 117, [[3], [4], [5, 6], [7]]),
    ):
        protons = [s for s in benchmark[name]['sites'] if s['isotope'] == '1H']
        assert [s['indices'] for s in protons] == groups
        for row, site in enumerate(protons, first):
            reference = sheet.findtext(f".//{{*}}c[@r='D{row}']/{{*}}v")
            assert site['target'] == pytest.approx(float(reference), abs=1e-10)
