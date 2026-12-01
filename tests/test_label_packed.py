"""Several frames solved as one packed SCF (System::label_packed): every frame a channel of one Hamiltonian,
its own projector block, potential, occupations and mixer. Each frame's energy and forces must be those of
a system built at its positions alone."""

import numpy as np
import pytest

from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=150)


def frames_of(st, nf, amp, seed=3):
    rng = np.random.default_rng(seed)
    frac = np.asarray(st["frac"], dtype=float)
    return np.array([frac + (amp * rng.standard_normal(frac.shape) if f else 0.0) for f in range(nf)])


def cases():
    si = util.silicon(displace=0.02)
    lif = util.lif(displace=0.02)
    return {
        # insulator, k-points (Si at fixed occupations: frames that do not converge alone either)
        "lif_pbe": (lif, dict(ecut=20.0, xc="pbe", kmesh=(2, 2, 2))),
        # smeared occupations: each frame its own Fermi level
        "si_smeared": (si, dict(ecut=12.0, xc="pbe", kmesh=(2, 2, 2), nbands=8, smearing="gaussian",
                                smearing_width=0.01)),
        # Gamma only with complex wavefunctions; meta-GGA (not LiF at 20 Ha: its under-resolved core tau
        # leaves forces that meet the energy only to about 1e-5, and two converged states 4e-5 apart)
        "si_r2scan_gamma": (si, dict(ecut=14.0, xc="r2scan", kmesh=(1, 1, 1), real_gamma=0, nbands=8,
                                     smearing="gaussian", smearing_width=0.01)),
    }


@pytest.mark.parametrize("name", sorted(cases()))
def test_packed_matches_single(name):
    st, build = cases()[name]
    frames = frames_of(st, 3, 0.004)  # (seed 3 at 0.01: r2SCAN frame 2 stalls at an eigenvector residual of 4e-8 alone too)
    with System(**build, symmetry=False, **st) as s:
        s.set(**TIGHT)
        out = s.label_packed(frames, forces=True)
        assert s.get_i("packed_h_applications") > 0
    for f, fr in enumerate(frames):
        with System(**build, symmetry=False, **{**st, "frac": fr}) as s:
            r = s.scf(**TIGHT)
            fref = s.forces()["forces"]
        assert out[f]["converged"], (f, out[f])
        assert abs(out[f]["energy"] - r["energy"]) < 1e-8, (f, out[f]["energy"], r["energy"])
        assert np.abs(out[f]["forces"] - fref).max() < 1e-6, (f, np.abs(out[f]["forces"] - fref).max())


def test_packed_refuses_symmetry():
    st = util.silicon()
    with System(ecut=10.0, xc="pbe", kmesh=(2, 2, 2), symmetry=True, **st) as s:
        with pytest.raises(Exception):
            s.label_packed(frames_of(st, 2, 0.0), forces=False)
