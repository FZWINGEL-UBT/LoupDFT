"""The automatic Kerker filter of the density mixing (MixerOptions::kerker_q0 < 0, the default): chosen for
bulk cells with fixed occupations and reciprocal vectors shorter than 0.45 / Bohr, not in vacuum, not in small
cells and not with a smearing (the metals' LDOS rule); explicit values stay. And what it is for: fewer SCF
steps in bulk silicon to the same energy (external review of the Si216 SCF iterations, 29 Nov 2026)."""

import numpy as np
import pytest

from loupdft.system import System

import util


def si_cube(reps, a=10.2):
    base = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    frac = np.concatenate([base, base + 0.25])
    frac = np.array([(f + [i, j, k]) / reps for i in range(reps) for j in range(reps) for k in range(reps) for f in frac])
    return dict(cell=a * reps * np.eye(3), species=[util.upf("Si")], atom_species=[0] * len(frac), frac=frac)


def h2_box(box=16.0):
    frac = 0.5 + np.array([[-0.7, 0, 0], [0.7, 0, 0]]) / box
    return dict(cell=box * np.eye(3), species=[util.upf("H")], atom_species=[0, 0], frac=frac)


@pytest.mark.parametrize("case,build,run,q0,alpha", [
    ("si64", {}, {}, 0.65, 0.9),
    ("si64", {}, dict(mix_alpha=0.7), 0.65, 0.7),
    ("si64", {}, dict(mix_kerker_q0=0), 0.0, 0.6),  # a whole number for a real parameter
    ("si64", {}, dict(mix_kerker_q0=0.3), 0.3, 0.9),
    ("si64", dict(smearing="gaussian"), dict(smearing_width=0.01), 0.0, 0.6),
    ("si8", {}, {}, 0.0, 0.6),
    ("h2", {}, {}, 0.0, 0.6),
])
def test_the_filter_is_chosen_for_bulk_cells_with_fixed_occupations(case, build, run, q0, alpha):
    st = {"si64": lambda: si_cube(2), "si8": lambda: si_cube(1), "h2": h2_box}[case]()
    with System(ecut=5.0, xc="pbe", **build, **st) as s:
        r = s.scf(scf_max_iter=1, **run)
        assert r["mix_kerker_q0"] == pytest.approx(q0) and r["mix_alpha"] == pytest.approx(alpha)


def test_the_automatic_filter_saves_steps_in_bulk_silicon_to_the_same_energy():
    # displaced Si64 without symmetry (local GPU, 29 Nov 2026, 8 Ha): 22 steps without the filter, 13 with it
    st = si_cube(2)
    st["frac"] = st["frac"] + np.random.default_rng(703).normal(0.0, 0.1, st["frac"].shape) / st["cell"][0, 0]
    out = {}
    for key, kw in (("plain", dict(mix_kerker_q0=0.0)), ("auto", {})):
        with System(ecut=8.0, xc="pbe", symmetry=False, **st) as s:
            out[key] = s.scf(scf_etol=1e-10, scf_rtol=1e-8, **kw)
            assert out[key]["converged"], key
    assert abs(out["auto"]["energy"] - out["plain"]["energy"]) < 1e-8
    assert out["auto"]["iterations"] <= out["plain"]["iterations"] - 4, (out["auto"]["iterations"], out["plain"]["iterations"])
