"""GPU-resident SCF and GIAO with B and the work arrays in host memory: same results as in-core."""
import numpy as np
import pytest

import loupdft.molecular_nmr as mn
from benchmarks.solvation_nmr.molecules import get_molecule

from test_lagged_hooks import ANG, _hooks
from loupdft.gto_scf import NativeRKS
from loupdft.solvation import ImplicitSolvent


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
        assert mf.converged and mf.resident_scf and mf.fit._in_core_df == (not placement)
        assert mf.single_cycles > 0
        assert mf.fit.work_host == ("LOUPDFT_GTO_HOST_WORK" in placement)
        assert (mf.fit.b_device_cols < mf.fit.naux) == ("LOUPDFT_GTO_HOST_B" in placement)
        out.append((mf.e_tot, np.asarray(iso)))
        mf.close()
    assert abs(out[0][0] - out[1][0]) < 1e-8
    assert np.max(np.abs(out[0][1] - out[1][1])) < 1e-3


@pytest.mark.parametrize("adaptive", [False, True])
def test_lagged_returned_density_is_self_consistent(adaptive):
    pcm = ImplicitSolvent(method="iefpcm", solvent="water", adaptive_tol=adaptive)
    _, _, mf = mn.shielding(list("OHH"), ANG, xc="pbe0", basis="pcSseg-1", device="native",
                             return_mf=True, solvent=pcm, scf_options={"lagged_hooks": True})
    with mf:
        assert mf.converged and mf.resident_scf and 0 < mf.hook_updates < mf.cycles
        dm = mf.make_rdm1()
        veff, e2 = mf.get_veff(mf.mo_coeff, mf.mo_occ, is_final=True)
        f = mf.h + veff
        assert np.max(np.abs(f @ dm @ mf.s - mf.s @ dm @ f)) <= mf.conv_tol_grad
        assert abs(mf.e_tot - (np.einsum("ij,ji->", dm, mf.h) + e2 + mf.mol.energy_nuc())) < 1e-10
        mf.update_solvent(None).kernel(dm0=dm)
        assert mf.hook_updates == 0


def test_lagged_cycle_cap_reports_energy_of_returned_density():
    from pyscf import gto

    mol = gto.M(atom=list(zip("OHH", ANG)), basis="def2-svp", verbose=0)
    pcm = ImplicitSolvent(method="iefpcm", solvent="water", adaptive_tol=True)
    with NativeRKS(mol, solvent=pcm, lagged_hooks=True, coarse_grid_level=0, single_switch=1e-4, max_cycle=1) as mf:
        mf.kernel()
        assert mf.resident_scf and not mf.converged and pcm.last_tol == pcm.tol
        dm = mf.make_rdm1()
        _, e2 = mf.get_veff(mf.mo_coeff, mf.mo_occ, is_final=True)
        assert abs(mf.e_tot - (np.einsum("ij,ji->", dm, mf.h) + e2 + mol.energy_nuc())) < 1e-10
