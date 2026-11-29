"""A freed system's device (stream, library handles, memory arena, cuFFT plans) is taken by the next system of
a similar size in the process (Device::acquire and release; ldft_cached_devices, ldft_release_cached_devices)."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import loupdft
from loupdft.system import System

import util

ROOT = Path(__file__).resolve().parents[1]
# one arena size for every system here, so that each fits the device of the one before
KW = dict(ecut=10.0, kmesh=(2, 2, 2), arena_mb=192.0)


def labels(st):
    with System(**KW, **st) as s:
        waiting = s.get_i("cached_fft_plans")
        r = s.scf()
        d = s.forces_and_stress()
        return dict(energy=r["energy"], iterations=r["iterations"], forces=d["forces"], stress=d["stress"],
                    waiting=waiting, left=s.get_i("cached_fft_plans"))


def test_a_reused_device_gives_the_results_of_a_new_one():
    loupdft.release_cached_devices()
    first = labels(util.silicon(displace=0.01))  # on a new device
    assert first["waiting"] == 0
    assert loupdft.cached_devices() == 1
    other = labels(util.lif(displace=0.02))  # the same device, another grid
    assert other["waiting"] > 0 and loupdft.cached_devices() == 1
    again = labels(util.silicon(displace=0.01))
    assert again["waiting"] > 0 and again["left"] > 0  # the plans of both grids were there; LiF's are left
    assert again["iterations"] == first["iterations"]
    assert abs(again["energy"] - first["energy"]) < 1e-10
    assert np.abs(again["forces"] - first["forces"]).max() < 1e-9
    assert np.abs(again["stress"] - first["stress"]).max() < 1e-10


def test_the_next_system_of_the_same_shape_takes_every_plan():
    loupdft.release_cached_devices()
    labels(util.silicon())
    st = util.silicon(displace=0.02)
    with System(**KW, **st) as s:
        assert s.get_i("cached_fft_plans") > 0  # those the first system made after its commit
        s.scf()
        s.forces_and_stress()
        assert s.get_i("cached_fft_plans") == 0
    assert loupdft.cached_devices() == 1
    assert loupdft.release_cached_devices() == 1
    assert loupdft.cached_devices() == 0
    assert loupdft.release_cached_devices() == 0


def test_concurrent_systems_take_devices_of_their_own():
    loupdft.release_cached_devices()
    a = System(**KW, **util.silicon())
    b = System(**KW, **util.silicon())
    ea, eb = a.scf()["energy"], b.scf()["energy"]
    assert abs(ea - eb) < 1e-10
    a.close()
    b.close()
    assert loupdft.cached_devices() == 2
    c = System(**KW, **util.silicon())
    assert loupdft.cached_devices() == 1
    assert abs(c.scf()["energy"] - ea) < 1e-10
    c.close()
    loupdft.release_cached_devices()


def test_the_pool_can_be_turned_off():
    code = (
        "import sys; sys.path[:0] = [{root!r}, {tests!r}]\n"
        "import loupdft, util\n"
        "from loupdft.system import System\n"
        "with System(ecut=10.0, kmesh=(2, 2, 2), arena_mb=192.0, **util.silicon()) as s:\n"
        "    s.scf()\n"
        "print('pooled', loupdft.cached_devices())\n"
    ).format(root=str(ROOT), tests=str(ROOT / "tests"))
    for value, expect in (("0", "0"), ("1", "1")):
        env = dict(os.environ, LOUPDFT_DEVICE_POOL=value)
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
        assert out.returncode == 0, out.stderr[-2000:]
        assert out.stdout.split()[-2:] == ["pooled", expect]
