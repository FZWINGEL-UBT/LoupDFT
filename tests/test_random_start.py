"""Random starting wavefunctions drawn on the GPU: the stream of std::normal_distribution over
std::mt19937_64(seed) that the host draws (libstdc++'s polar method), to the last bit in single precision and to
the rounding of a logarithm in double; real (half sphere), complex k-point and spin cases. The SCF from either
start follows the same path."""

import numpy as np
import pytest

from loupdft.system import System

import util


def cases():
    box = 12.0
    o2 = dict(cell=box * np.eye(3), species=[util.upf("O")], atom_species=[0, 0],
              frac=(np.array([[0, 0, -1.14], [0, 0, 1.14]]) + box / 2) / box)
    kpts, weights = util.monkhorst_pack(2, 2, 2, shift=(0.5, 0.5, 0.5))
    return {
        "si8_half_sphere": (util.silicon(displace=0.05), dict(ecut=10.0)),
        "lif_kpoints": (util.lif(displace=0.03), dict(ecut=18.0, nbands=9, kpts=kpts, weights=weights)),
        "o2_spin": (o2, dict(ecut=22.0, nspin=2, nbands=10)),
    }


def draw(s, seed, bands, single, where, nspin):
    n = nspin * s.nk * bands * s.get_i("solver_npw_pad")
    par = np.array([seed, bands, single, where], dtype=np.float64)
    return s.op("random_start", par, np.complex128, (n,))


@pytest.mark.parametrize("name", sorted(cases()))
def test_the_gpu_draws_the_hosts_stream(name):
    st, kw = cases()[name]
    ns = kw.get("nspin", 1)
    with System(**kw, **st) as s:
        for seed in (1, 23):
            for bands in (1, 7):
                host32, gpu32 = draw(s, seed, bands, 1, 0, ns), draw(s, seed, bands, 1, 1, ns)
                assert np.array_equal(host32, gpu32), np.abs(host32 - gpu32).max()
                host64, gpu64 = draw(s, seed, bands, 0, 0, ns), draw(s, seed, bands, 0, 1, ns)
                assert np.abs(host64 - gpu64).max() <= 4e-16 * np.abs(host64).max()
                assert np.count_nonzero(host64) == np.count_nonzero(gpu64) > 0
        # the streams of two seeds differ
        assert not np.array_equal(draw(s, 1, 7, 0, 1, ns), draw(s, 2, 7, 0, 1, ns))


def test_the_scf_follows_the_same_path_from_either_start():
    st, kw = cases()["si8_half_sphere"]
    out = []
    try:
        for gpu in (0, 1):
            with System(xc="r2scan", **kw, **st) as s:
                out.append(s.scf(rng_gpu=gpu, scf_etol=1e-9, scf_rtol=1e-7))
    finally:
        with System(**kw, **st) as s:  # a switch of the process
            s.set(rng_gpu=1)
    assert out[0]["iterations"] == out[1]["iterations"]
    assert abs(out[0]["energy"] - out[1]["energy"]) < 1e-12
