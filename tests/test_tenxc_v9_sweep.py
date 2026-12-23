"""CPU-only checkpoint and tensor integrity checks, no licensed reference data."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import tenxc_v9_sweep as sweep


def test_concurrent_publication_never_replaces_frozen_protocol(tmp_path):
    path = tmp_path / 'manifest.json'
    original = dict(precision='double', shards=3)
    sweep._publish(path, original)
    sweep._publish(path, dict(reversed(list(original.items()))))
    with pytest.raises(ValueError, match='conflicting checkpoint'):
        sweep._publish(path, dict(original, precision='mixed'))
    assert json.loads(path.read_text()) == original


@pytest.mark.parametrize('defect', ['geometry', 'residual', 'inactive', 'diamagnetic', 'off_diagonal'])
def test_resume_rejects_bad_response_even_with_identical_isotropic_predictions(defect):
    case = dict(symbols=['F', 'H'], charge=0, positions=[[0, 0, 0], [1, 0, 0]])
    lib = 'b' * 64
    protocol = dict(sweep.SETTINGS, arms=sweep.arm_specs('native'), library_sha256=lib)
    manifest = dict(protocol=protocol, digest=sweep.digest(protocol))
    record = dict(schema=sweep.SCHEMA, digest=manifest['digest'], index=0, name='test',
                  geometry_hash=sweep.geometry_hash(case), gap_ha=.2, status='ok',
                  metadata=dict(library_sha256=lib), arms={})
    for i, key in enumerate(protocol['arms']):
        dia = np.ones((2, 3, 3))
        para = np.zeros_like(dia)
        para[0, 1, 2] = i
        diag = dict(cphf_gpu=True, cphf_iterations=3, cphf_residual=1e-12, loop_triangles=i * 4,
                    max_dia_delta_ppm=0., max_tensor_delta_ppm=i)
        record['arms'][key] = sweep._arm(dia + para, diag, True, dia_ppm=dia, para_ppm=para)
    args = record, manifest, 0, 'test', case
    sweep.validate_record(*args)
    loop = record['arms']['loop']
    if defect == 'geometry':
        case['positions'][1][0] += .01
    elif defect == 'residual':
        loop['diagnostics']['cphf_residual'] = 1e-6
    elif defect == 'inactive':
        loop['diagnostics']['loop_triangles'] = 0
    elif defect == 'diamagnetic':
        loop['dia_ppm'][0, 0, 0] += .5
        loop['para_ppm'][0, 0, 0] -= .5
        loop['diagnostics']['max_dia_delta_ppm'] = .5
    else:
        loop['tensor_ppm'][0, 1, 0] = np.nan
    with pytest.raises(ValueError):
        sweep.validate_record(*args)
