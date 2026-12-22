"""Streamed preflight: exact host backing, one active channel and the automatic device reservation."""

import numpy as np
import pytest

from loupdft._lib import LoupDFTError, release_cached_devices
from loupdft.system import System, split_params, streamed_memory

import util


# Dimension stress case, not a reconstruction of any particular UPF file. Counts include m.
SLAB = dict(npw_pad=610_000, ng=4_900_000, fft_dims=(180, 180, 360), nbands=2000,
            nspin=2, nk=4, ngpu=2, mix_history=12, band_tile=64, projector_tile=96,
            atom_species=[0] * 144 + [1] * 20 + [2] * 12 + [3] * 4 + [4],
            projectors=[25, 8, 2, 16, 22], hubbard_projectors=[0, 0, 0, 0, 5])


def test_two_rank_slab_budget():
    p = streamed_memory(**SLAB)
    x = 16 * 610_000 * 2000
    assert p["nproj"] == 3870 and p["nproj_hubbard"] == 5
    assert p["host_orbital_bytes"] == 8 * x
    assert p["peer_staging_bytes"] == 8 * 2 * 180 * 180 * 360
    for r in p["ranks"]:
        terms = r["breakdown"]
        assert r["host_orbital_bytes"] == 4 * x
        assert terms["orbital_bytes"] == x
        assert terms["mixer_bytes"] >= 16 * 2 * 4_900_000 * (2 * 12 + 5)
        assert r["scratch"]["solver_bytes"] >= 2 * 64 * 16 * 610_000 + 16 * 2000**2
        assert r["scratch"]["screening_bytes"] >= 31 * 16 * 4_900_000
        assert r["scratch"]["force_bytes"] >= 16 * 610_000 * p["projector_capacity"]
        assert sum(terms.values()) == r["arena_bytes"]
    # The internal guard is allocated. Leave real device space outside it for the
    # vendor handles, collectives, extra plan work areas and context.
    assert p["arena_bytes"] + p["external_dense_allowance_bytes"] + p["peer_staging_bytes"] < 60 * 2**30


def test_whole_atom_tiles_and_uneven_k_slices():
    p = streamed_memory(**dict(SLAB, nk=5, atom_species=[0] * 144))
    assert p["projector_capacity"] == 75  # three 25-column atoms, never a partial fourth
    assert [r["nk"] for r in p["ranks"]] == [2, 3]
    assert p["host_orbital_bytes"] == 10 * 16 * 610_000 * 2000
    assert p["arena_bytes"] == p["ranks"][1]["arena_bytes"]
    a, b = [r["breakdown"] for r in p["ranks"]]
    assert b["basis_bytes"] - a["basis_bytes"] == 36 * 610_000
    assert a["orbital_bytes"] == b["orbital_bytes"]
    assert a["projector_bytes"] == b["projector_bytes"]


def test_screening_history_and_fft_boxes_are_not_fixed_allowances():
    base = streamed_memory(**SLAB)["ranks"][0]["breakdown"]
    changed = streamed_memory(**dict(SLAB, mix_history=8, fft_batch=4))["ranks"][0]["breakdown"]
    assert base["mixer_bytes"] - changed["mixer_bytes"] == 2 * 4 * 2 * 4_900_000 * 16
    assert changed["fft_bytes"] - base["fft_bytes"] >= 2 * 180 * 180 * 360 * 16


@pytest.mark.parametrize("bad", [dict(nspin=3), dict(projector_tile=24), dict(band_tile=221),
                                 dict(projector_tile=250), dict(ng=12_000_000), dict(nbands=610_001),
                                 dict(ng=200_000_000, fft_dims=(600, 600, 600), mix_history=2**31 - 1)])
def test_invalid_or_overflowing_native_dimensions(bad):
    with pytest.raises(LoupDFTError):
        streamed_memory(**dict(SLAB, **bad))


@pytest.mark.parametrize("bad", [dict(band_tile=0), dict(projector_tile=-1), dict(ngpu=5),
                                 dict(mix_history=2**32 + 1), dict(hubbard_projectors=[5])])
def test_invalid_shape_arguments(bad):
    with pytest.raises(ValueError):
        streamed_memory(**dict(SLAB, **bad))


def test_host_preflight_uses_symmetry_and_real_upfs_without_selecting_devices():
    # No spatial symmetry beyond identity: time reversal still pairs the shifted mesh.
    kw = dict(cell=np.diag([8., 9., 10.]), species=[util.upf("Si")], atom_species=[0, 0, 0],
              frac=[[0, 0, 0], [.21, .22, .39], [.41, .05, .61]], ecut=8., kmesh=(2, 2, 1),
              kshift=(1, 1, 0), gpus="900,901", nspin=2, empty_bands=3, tot_charge=.5,
              fixed_moment=2., smearing="fermi-dirac", mix_history=12)
    p = System.streamed_memory(**kw, symmetry=True)
    assert p["nk"] == 2 and [r["nk"] for r in p["ranks"]] == [1, 1]
    assert p["nbands"] == 10  # ceil((12 - .5 + 2)/2) + 3
    assert p["host_orbital_bytes"] == sum(16 * 10 * 2 * r["npw_pad"] for r in p["ranks"])
    full = System.streamed_memory(**dict(kw, gpus="900,900"), symmetry=False, arena_mb=256)
    assert full["nk"] == 4 and [r["nk"] for r in full["ranks"]] == [2, 2]
    assert full["arena_bytes"] == sum(r["arena_bytes"] for r in full["ranks"])
    assert full["requested_arena_bytes"] == 512 * 2**20


def test_atomic_hubbard_shell_count():
    args = dict(**util.lif(), ecut=14., **{"hubbard_u:1": .2, "hubbard_shell:1": "2P"})
    p = System.streamed_memory(**args)
    assert p["nproj_hubbard"] == p["hubbard_capacity"] == 3
    with pytest.raises(LoupDFTError, match="atomic"):
        System.streamed_memory(**args, hubbard_projectors="ortho-atomic")


@pytest.mark.parametrize("invalid", [dict(precision="mixed"), dict(k_window=1), dict(real_gamma=1),
                                     dict(eigensolver="lobpcg"), dict(gpu_split="bands"), dict(ngpu=2),
                                     dict(nmr=1), dict(xc="r2scan"), dict(projector_tile=1)])
def test_preflight_refuses_incompatible_modes(invalid):
    with pytest.raises(LoupDFTError):
        System.streamed_memory(**util.silicon(), ecut=8., **invalid)


def test_gpu_force_high_water_inside_predicted_arena():
    build, run = split_params(dict(eigensolver="streamed", ecut=8., nbands=8, band_tile=3,
                                   projector_tile=16, mix_history=12, scf_max_iter=80,
                                   scf_etol=1e-6, scf_rtol=1e-5, eig_iter=3))
    args = dict(**util.silicon(displace=.01), **build)
    p = System.streamed_memory(**args)
    assert p["mix_history"] == 12
    release_cached_devices()  # a pooled device can have a larger arena than requested
    with System(**args) as s:
        assert s.get_i("streamed") and s.get_i("host_wave_bytes") == p["host_orbital_bytes"]
        assert s.fft_dims == p["fft_dims"] and s.ng == p["ng"] and s.npw_pad == p["npw_pad"]
        assert s.get_d("arena_mb") * 2**20 == p["arena_bytes"]
        assert s.scf(**run)["converged"]
        assert np.isfinite(s.forces()["forces"]).all()
        assert p["host_orbital_bytes"] < s.get_d("arena_high_mb") * 2**20 <= p["arena_bytes"]
        with pytest.raises(LoupDFTError, match="mix_history"):
            s.scf(mix_history=13)
