"""GPU-resident SCF and GIAO with B and the work arrays in host memory: same results as in-core."""
import numpy as np
import pytest

import loupdft.molecular_nmr as mn
from benchmarks.solvation_nmr.molecules import get_molecule

from test_lagged_hooks import _hooks


@pytest.mark.parametrize("env", [{"LOUPDFT_GTO_HOST_B": "1"}, {"LOUPDFT_GTO_HOST_WORK": "1"},
                                 {"LOUPDFT_GTO_HOST_B": "1", "LOUPDFT_GTO_HOST_WORK": "1"}])
@pytest.mark.parametrize("hooks", [None, "both"])
def test_streaming_matches_in_core(env, hooks, monkeypatch):
    m = get_molecule("alanine")
    out = []
    for placement in ({}, env):
        for k, v in placement.items():
            monkeypatch.setenv(k, v)
        _, iso, mf = mn.shielding(list(m.symbols), m.coords_ang(), xc="pbe0", basis="def2-svp", charge=m.charge,
                                  device="native", conv_tol=1e-10, return_mf=True,
                                  scf_options={"verbose": False, "lagged_hooks": True}, **(_hooks(hooks) if hooks else {}))
        assert mf.resident_scf and mf.fit._in_core_df == (not placement)
        out.append((mf.e_tot, np.asarray(iso)))
        mf.close()
    assert abs(out[0][0] - out[1][0]) < 1e-8
    assert np.max(np.abs(out[0][1] - out[1][1])) < 1e-3
