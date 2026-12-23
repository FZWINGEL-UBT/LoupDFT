"""Import the original NS372 absolute shielding benchmark, not chemical shifts.

C. J. Schattenberg and M. Kaupp, JCTC (2021), doi:10.1021/acs.jctc.1c00919.
Use their external SI workbook, doi:10.1021/acs.jctc.1c00919.s002 (CC BY-NC
4.0, https://creativecommons.org/licenses/by-nc/4.0/), available separately at
https://ndownloader.figshare.com/files/31533570 (ct1c00919_si_002.xlsx).
The data are not distributed with or licensed under the license of this code.

S23 gives CCSD(T)/cc-pVQZ Cartesian coordinates in angstrom; S2 column F
is GIAO-CCSD(T)/pcSseg-3 in ppm. S6–S12 column BH gives the authors' matched
PBE0/pcSseg-3 shieldings. S13 'Paper Statistics' defines exclusions.
Families below are split metadata for TenXC, not part of the publication.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


_MD5 = 'e4f00bb1474c97fed57322a6a0b65d38'
_COUNTS = {'1H': 124, '11B': 14, '13C': 93, '15N': 43, '17O': 31, '19F': 47, '31P': 14, '33S': 6}
_EXCLUDE = {('O3', '17O'): 2, ('F3-', '19F'): 2, ('BH', '11B'): 1}

# Keep stereoisomers, charge variants and closely related substitutions together.
_FAMILY = {
    name: family
    for family, members in {
        'azole': ('Pyrazole', 'Imidazole', 'Pyrrole'),
        'cyclic_ether': ('Oxirane', 'Oxetane'),
        'furan': ('Furan',),
        'borane': ('BH', 'BH3', 'BH4-', 'B2H6', 'B(CH3)3'),
        'boron_fluoride': ('BF', 'BF3', 'B2F4', 'BH2F', 'BHF2', 'BF3OH2'),
        'boron_nitride': ('Borazine', 'H3NBH3'),
        'carborane': ('B4C2H6', 'C2B2H4'),
        'alkane': ('CH4', 'C2H6'),
        'alkene': ('C2H4', 'C3H4', 'CH2CCH2'),
        'alkyne': ('HCCH', 'HCCF', 'FCCF'),
        'fluoroalkene': ('C2F4', 'CH2CF2', 'CH2CHF', 'CHFCF2', 'CHFCHF (cis)', 'CHFCHF (trans)'),
        'haloalkane': ('CH3Cl', 'CH3F', 'CH2F2', 'CHF3', 'CF4', 'CH3CH2F', 'CH3CHF2'),
        'alkyl_ion': ('CF3-', 'CF3+', 'CH3+', 'C(CH3)3+'),
        'carbene': ('CF2', 'C(NH2)2', 'CH3CNH2', 'PH2CNH2', 'NHC-1*', 'NHC-2*'),
        'carbon_chalcogenide': ('CO', 'CO2', 'CS2', 'OCS'),
        'carbonyl': ('CH3CHO', 'CH3COCH3', 'H2CO', 'F2CO', 'HFCO'),
        'carboxylic_acid': ('HCOOH',),
        'amide': ('HCONH2',),
        'cumulene': ('H2CCO', 'HNCO'),
        'alcohol': ('CH3OH',),
        'ether': ('CH3OCH3',),
        'thiol': ('CH3SH',),
        'chalcogen_hydride': ('H2O', 'H2S'),
        'oxygen_fluoride': ('OF2', 'OHF'),
        'sulfur_oxide': ('SO2', 'SO3'),
        'nitrile': ('HCN', 'HCNH+', 'CH3CN', 'FCN', 'ClCN'),
        'amine': ('NH3', 'NH4+', 'CH3NH2'),
        'fluoroamine': ('NF3', 'NH2F', 'NHF2'),
        'diazene': ('FNNF (cis)', 'FNNF (trans)'),
        'azide': ('HNNN', 'N3-'),
        'hydrazine': ('N2H4',),
        'diazo': ('H2CNN', 'N2O'),
        'nitrosyl': ('FNO',),
        'nitro': ('CH3NO2', 'NO3-'),
        'phosphaalkyne': ('HCP', 'CH3CP'),
        'phosphine': ('PH3', 'CH3PH2', 'PH(CH3)2', 'P(CH3)3', 'PF3'),
        'phosphoryl': ('POH3', 'POH2F', 'POF3'),
        'phosphorus_nitride': ('PN', 'PH3NH'),
        'elemental': ('N2', 'F2', 'P4'),
        'hydrogen_halide': ('HF', 'HCl'),
        'interhalogen': ('ClF', 'ClF3'),
        'metal_fluoride': ('AlF', 'LiF'),
        'metal_hydride': ('LiH',),
    }.items()
    for name in members
}

# Only split elements having multiple S2 rows in one molecule. Each tuple of
# S23 atom indices corresponds to ONE row, in S2 order within the isotope.
# Single-row elements use all their atoms (including whole rotating groups).
# These are atom assignments, never shielding values. The workbook digest is
# important: a sort/re-export could change either order without changing counts.
_SPLITS = {
    '1H': {
        'Pyrazole': ((5,), (6,), (7,), (8,)),  # NH, C1, C3, C2
        'C3H4': ((3, 4), (5, 6)),
        'Furan': ((5, 6), (7, 8)),
        'CH2CHF': ((3,), (4,), (5,)),  # CHF, cis to F, trans to F
        'CH3CH2F': ((3, 4, 5), (6, 7)),
        'CH3CHF2': ((2,), (5, 6, 7)),
        'CH3CHO': ((3,), (4, 5, 6)),
        'CH3NH2': ((2, 5, 6), (3, 4)),
        'CH3OH': ((2,), (3, 4, 5)),
        'CH3PH2': ((2, 5, 6), (3, 4)),
        'CH3SH': ((2,), (3, 4, 5)),
        'HCNH+': ((2,), (3,)),
        'HCONH2': ((3,), (4,), (5,)),  # trans to O, cis to O, CH
        'HCOOH': ((3,), (4,)),
        'Imidazole': ((5,), (6,), (7,), (8,)),  # NH, C1, C2, C3
        'N2H4': ((2, 3), (4, 5)),
        'Oxetane': ((4,), (5,), (6, 8), (7, 9)),  # up/down in S23 z
        'PH3NH': ((2,), (3, 4, 5)),
        'PH(CH3)2': ((1,), (4, 5, 6, 7, 8, 9)),
        'Pyrrole': ((1,), (6, 7), (8, 9)),
        'B2H6': ((2, 3), (4, 5, 6, 7)),  # bridging, terminal
        'B4C2H6': ((6, 7, 8, 9), (10, 11)),
        'Borazine': ((6, 7, 8), (9, 10, 11)),
        'C2B2H4': ((4, 5), (6, 7)),
        'H3NBH3': ((2, 3, 4), (5, 6, 7)),
        'NHC-1*': ((5, 6), (7, 8)),
        'NHC-2*': ((5, 6), (7, 8), (9, 10)),  # NH, equatorial, axial
        'CH3CNH2': ((3,), (4,), (5, 6), (7,)),  # resolved CH3 off/in
        'PH2CNH2': ((3,), (4,), (5,), (6,)),  # PH far/near, NH near/far
    },
    '13C': {
        'Pyrazole': ((0,), (1,), (4,)),  # C2, C1, C3 (not proton order)
        'C3H4': ((0,), (1, 2)),
        'Furan': ((1, 2), (3, 4)),
        'CH2CCH2': ((0, 2), (1,)),
        'CH2CF2': ((0,), (1,)),
        'CH2CHF': ((0,), (1,)),
        'CH3CH2F': ((0,), (1,)),
        'CH3CHF2': ((0,), (1,)),
        'CH3CHO': ((1,), (2,)),
        'CH3CN': ((0,), (1,)),
        'CH3COCH3': ((1,), (2, 3)),
        'CH3CP': ((1,), (2,)),
        'CHFCF2': ((0,), (1,)),
        'H2CCO': ((0,), (1,)),
        'HCCF': ((1,), (2,)),
        'Imidazole': ((0,), (1,), (3,)),  # C3, C2, C1
        'Oxetane': ((1,), (2, 3)),
        'Pyrrole': ((2, 3), (4, 5)),
        'NHC-1*': ((0,), (3, 4)),
        'NHC-2*': ((0,), (3, 4)),
        'CH3CNH2': ((0,), (1,)),
        'C(CH3)3+': ((0,), (1, 2, 3)),
    },
    '15N': {
        'Pyrazole': ((2,), (3,)),
        'H2CNN': ((1,), (2,)),
        'HNNN': ((0,), (1,), (2,)),
        'Imidazole': ((2,), (4,)),
        'N2O': ((0,), (1,)),
        'N3-': ((0, 2), (1,)),
    },
    '17O': {'HCOOH': ((1,), (2,))},
    '19F': {
        'CHFCF2': ((3,), (4,), (5,)),  # cis/trans to CHF fluorine, CHF
        'ClF3': ((1,), (2, 3)),
        'BF3OH2': ((4,), (5, 6)),
    },
}


def _rows(book, sheet, strings):
    """Keep sparse column letters, skipping the many unused methods in S6–S12."""
    data = ET.fromstring(book.read(f'xl/worksheets/sheet{sheet}.xml')).find('{*}sheetData')
    for row in data:
        cells = {}
        for cell in row:
            col = cell.attrib['r'].rstrip('0123456789')
            if col not in {'A', 'B', 'C', 'D', 'E', 'F', 'BH'}:
                continue
            value = cell.findtext('{*}v')
            if value is not None:
                cells[col] = strings[int(value)] if cell.get('t') == 's' else value
        if cells:
            yield int(row.attrib['r']), cells


def _structures(rows):
    structures = {}
    for number, row in rows:
        if number == 1:
            continue
        if 'A' in row:
            name = row['A'].strip()
            if name == 'O3-':  # S23 typo: S1, S2 and S13 all give neutral ozone.
                name = 'O3'
            structures[name] = molecule = {
                'symbols': [], 'positions': [], 'sites': [],
                'charge': {'+': 1, '-': -1}.get(name[-1], 0),
            }
        molecule['symbols'].append(row['C'].strip().capitalize())
        molecule['positions'].append([float(row[axis]) for axis in 'DEF'])
    return structures


def _entries(rows):
    for number, row in rows:
        if number < 4:
            continue
        if row.get('B') in (None, '*'):  # footnotes or statistics
            break
        if 'A' in row:
            isotope = row['A'].strip()
        name, label = row['B'].strip(), row.get('C', '').strip()
        if name == 'CHFCHF':  # S2 19F puts the isomer in C; S11 puts it in B
            name, label = name + ' ' + label, ''
        yield (name, isotope, label), row


def _references(rows, shields):
    # S6–S12 concatenate in S2 order, including the five rejected sites.
    # Check both the site label and repeated CC reference before pairing.
    refs = defaultdict(list)
    controls = (entry for sheet in shields for entry in _entries(sheet))
    for (key, ref), (other, ctrl) in zip(_entries(rows), controls, strict=True):
        target = float(ref['F'])
        if key != other or target != float(ctrl['D']):
            raise ValueError(f'NS372: inconsistent S2 and S6–S12 references: {key} vs {other}')
        name, isotope, _ = key
        refs[name, isotope].append((target, float(ctrl['BH'])))
    return refs


def _sites(structures, refs):
    counts = Counter()
    for key, size in _EXCLUDE.items():
        if len(refs.pop(key, ())) != size:
            raise ValueError(f'NS372: expected {size} excluded S2 sites for {key}')
    for (name, isotope), targets in refs.items():
        molecule = structures[name]
        symbol = isotope.lstrip('0123456789')
        atoms = [i for i, s in enumerate(molecule['symbols']) if s == symbol]
        groups = _SPLITS.get(isotope, {}).get(name, (atoms,))
        if (len(groups) != len(targets) or not atoms or
                sorted(i for group in groups for i in group) != atoms):
            raise ValueError(f'NS372: cannot assign {name} {isotope}: {len(targets)} rows to atoms {atoms}')
        for indices, (target, paper_pbe0) in zip(groups, targets):
            molecule['sites'].append({'indices': list(indices), 'isotope': isotope,
                                      'target': target, 'paper_pbe0': paper_pbe0})
        counts[isotope] += len(targets)
    del structures['O3'], structures['F3-']
    if len(structures) != 117 or counts != _COUNTS:
        raise ValueError(f'NS372: expected 117 molecules / 372 sites {_COUNTS}, got {len(structures)} / {counts}')
    for name, molecule in structures.items():
        molecule['family'] = _FAMILY[name]


def load(path: Path, names: list[str]) -> dict[str, dict]:
    """Return S23 names in request order; [] or ['all'] gives the full S23 order.

    Average the computed isotropic shieldings over each site's zero-based
    ``indices`` before comparing to its single ``target``. Never weight the
    residual by multiplicity. ``paper_pbe0`` is the corresponding published
    absolute shielding in ppm, not an error. Use exact workbook names, including e.g.
    ``CHFCHF (cis)``, ``HCCH``, ``NHC-1*`` and the charge suffix on ions.
    """
    with path.open('rb') as source:
        digest = hashlib.md5(usedforsecurity=False)  # Figshare's file identifier
        for block in iter(lambda: source.read(131072), b''):
            digest.update(block)
        if digest.hexdigest() != _MD5:
            raise ValueError(f'NS372: {path} is not the original Figshare file 31533570 (expected MD5 {_MD5})')
        with ZipFile(source) as book:
            strings = [''.join(t.text or '' for t in s.findall('.//{*}t'))
                       for s in ET.fromstring(book.read('xl/sharedStrings.xml'))]
            structures = _structures(_rows(book, 23, strings))
            shields = (_rows(book, sheet, strings) for sheet in range(6, 13))
            refs = _references(_rows(book, 2, strings), shields)
    _sites(structures, refs)
    if not names or names == ['all']:
        return structures
    if len(set(names)) != len(names):
        raise ValueError('NS372: duplicate molecule names would change statistical weights')
    unknown = [name for name in names if name not in structures]
    if unknown:
        raise ValueError(f'NS372: unknown or excluded molecules {unknown}; use exact S23 names or [\'all\']')
    return {name: structures[name] for name in names}
