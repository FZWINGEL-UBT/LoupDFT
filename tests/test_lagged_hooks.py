"""NativeRKS(lagged_hooks=True): GPU-resident SCF with solvent / embedding potentials refreshed a few times."""
from __future__ import annotations

import numpy as np
import pytest
from pyscf import gto

import loupdft.molecular_nmr as mn
from loupdft.gto_scf import NativeRKS, NativeUKS
from loupdft.periodic_images import PeriodicImages
from loupdft.solvation import Embedding, ImplicitSolvent

L = 26.0
ANG = np.array([[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]])


def _box(seed=1, n=20):
    """Neutral random site set around the origin, outside the solute, with dipoles."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.5 * L, 0.5 * L, size=(400, 3))
    x = x[np.linalg.norm(x, axis=1) > 6.0][:n]
    q = rng.normal(size=n) * 0.5
    return x, q - q.mean(), rng.normal(size=(n, 3)) * 0.3


class _LinearPolarizer:
    mode, recommended_conv_tol_ha = "physical", 0.0

    def __call__(self, phi, grad, dm, is_final):
        q = -0.02 * phi[:, 0]
        return q - q.mean(), -0.05 * grad[:, 0], None, None, None


def _hooks(kind):
    x, q, dip = _box()
    n = len(x)
    pol = dict(charges=np.zeros(n), polarizer=_LinearPolarizer(), smearing_sigma=1.5)
    if kind == "static":
        return dict(embedding=Embedding(x, charges=q, dipoles=dip, alphas=np.ones(n)))
    if kind == "polarizer":
        return dict(embedding=Embedding(x, **pol))
    if kind == "periodic":
        return dict(embedding=Embedding(x, images=PeriodicImages(np.full(3, L)), **pol))
    pcm = ImplicitSolvent(method="iefpcm", solvent="water")
    return dict(solvent=pcm) if kind == "pcm" else dict(solvent=pcm, embedding=Embedding(x, **pol))


@pytest.fixture
def scf_hook_calls(monkeypatch):
    """Count the guess, iterations, phase rebuilds and final checks, but not NMR response."""
    iterate = NativeRKS._iterate
    calls = []

    def measured(mf, *args, **kwargs):
        counts = {}
        calls.append(counts)

        def counted(name, evaluate):
            def run(*args, **kwargs):
                result = evaluate(*args, **kwargs)
                counts[name] += 1
                return result
            return run

        with monkeypatch.context() as scoped:
            for name in ("solvent", "embedding"):
                hook = getattr(mf, name)
                if hook is not None:
                    counts[name] = 0
                    scoped.setattr(hook, "energy_vmat", counted(name, hook.energy_vmat))
            return iterate(mf, *args, **kwargs)

    monkeypatch.setattr(NativeRKS, "_iterate", measured)
    return calls


@pytest.mark.parametrize("kind", ["static", "polarizer", "periodic", "pcm", "both"])
def test_lagged_matches_every_cycle(kind, scf_hook_calls):
    out = []
    for lagged in (False, True):
        hooks = _hooks(kind)
        _, iso, mf = mn.shielding(list("OHH"), ANG, xc="pbe0", basis="pcSseg-1", device="native", conv_tol=1e-10,
                                  return_mf=True, scf_options={"verbose": False, "lagged_hooks": lagged,
                                                               "hook_tol": 1e-6}, **hooks)
        with mf:
            assert mf.converged and mf.resident_scf == lagged
            assert scf_hook_calls[-1].keys() == hooks.keys()
            out.append((mf.e_tot, np.asarray(iso), mf.hook_updates))
    assert abs(out[0][0] - out[1][0]) < 1e-8
    assert np.max(np.abs(out[0][1] - out[1][1])) < 5e-3
    eager, lagged = scf_hook_calls
    for name in eager:
        detail = f"{kind}/{name}: eager={eager[name]}, lagged={lagged[name]}, hook_updates={out[1][2]}"
        assert 0 < lagged[name] < eager[name], detail
        assert lagged[name] == out[1][2], detail


@pytest.mark.parametrize("kind", ["polarizer", "periodic", "droplet"])
def test_lagged_freeze_reaches_tight_convergence(kind):
    """Use the presets' grid/precision switches and freeze, not just a loose hook tolerance."""
    class Polarizer(_LinearPolarizer):
        recommended_conv_tol_ha = 1e-7
        calls = 0

        def __call__(self, phi, grad, dm, is_final):
            self.calls += 1
            q, p, *_ = super().__call__(phi, grad, dm, is_final)
            return q.astype(np.float32), p.astype(np.float32), None, None, None

    mol = gto.M(atom=list(zip("OHH", ANG)), basis="def2-svp", verbose=0)
    x = np.array([[-4.5, 1.0, 1.0], [3.6, 1.0, -2.0]])
    pol = Polarizer()
    images = PeriodicImages(np.full(3, L)) if kind == "periodic" else None
    emb = Embedding(x, polarizer=pol, split=(np.ones(2), np.ones(2)), images=images, freeze_polarizer=True)
    pcm = None
    if kind == "droplet":
        pcm = ImplicitSolvent("iefpcm", cavity=(np.zeros((1, 3)), [12.0]), embedding=emb, adaptive_tol=True)
    with NativeRKS(mol, embedding=emb, solvent=pcm, lagged_hooks=True, coarse_grid_level=0, coarse_switch=1e-2,
                   single_switch=1e-4, conv_tol=1e-11, conv_tol_grad=1e-8) as mf:
        mf.kernel()
        assert mf.resident_scf and mf.converged and emb._frozen
        assert max(mf.coarse_cycles, mf.single_cycles) < mf.freeze_cycle < mf.cycles
        assert pol.calls < mf.hook_updates
        calls = pol.calls
        d = mf.make_rdm1()
        v, e2 = mf.get_veff(mf.mo_coeff, mf.mo_occ, is_final=True)
        assert pol.calls == calls
        f = mf.h + v
        assert np.max(np.abs(f @ d @ mf.s - mf.s @ d @ f)) < 1e-7
        assert abs(mf.e_tot - (np.einsum("ij,ji->", d, mf.h) + e2 + mol.energy_nuc())) < 1e-8
        if pcm is not None:
            assert pcm.last_tol == pcm.tol


@pytest.mark.parametrize("driver", ["rks", "uks", "lagged"])
def test_droplet_sees_current_charge_on_every_solve(driver):
    """Concentric spherical sources: the matching countercharge cancels the Born reaction
    even on the first (fractional) guess and as the SCF restores the electron count."""
    spin = int(driver == "uks")
    mol = gto.M(atom="He 0 0 0", basis={"He": [[0, [1.6, 1.0]], [0, [0.4, 1.0]]]},
                charge=spin, spin=spin, verbose=0)
    s = mol.intor("int1e_ovlp")

    def neutralize(phi, grad, dm, is_final):
        q = np.einsum("ij,ji->", s, dm) - 2.0
        return np.array([q]), None, None, None, None

    class NeutralDroplet(ImplicitSolvent):
        def energy_vmat(self, dm_tot, is_final=False):
            e, v = super().energy_vmat(dm_tot, is_final=is_final)
            assert abs(e) < 1e-8 and np.max(np.abs(v)) < 1e-6
            return e, v

    center = mol.atom_coords()
    emb = Embedding(center, polarizer=neutralize, smearing_sigma=1.0)
    pcm = NeutralDroplet("iefpcm", cavity=(center, [12.0]), embedding=emb)
    dm0 = np.diag([0.5 / s[0, 0], 0.0])
    if spin:
        dm0 = (dm0, np.zeros_like(dm0))
    cls = NativeUKS if spin else NativeRKS
    opts = {"lagged_hooks": True} if driver == "lagged" else {}
    with cls(mol, xc="hf", embedding=emb, solvent=pcm, **opts) as mf:
        mf.kernel(dm0=dm0)
        assert mf.converged
        if driver == "lagged":
            assert mf.resident_scf
        np.testing.assert_allclose(emb.current_sites()[0][1], [-spin], atol=1e-10)


def test_tenxc_droplet_response_includes_induced_reaction_field():
    """Compare the nonlinear response to that of explicit static sites at the two perturbed densities."""
    from loupdft.tenxc_nmr import _polarizer_fd

    mol = gto.M(atom=list(zip("OHH", ANG)), basis="def2-svp", verbose=0)
    d = mol.RHF().get_init_guess()
    delta = np.zeros_like(d)
    delta[0, 0] = 1.0
    x = np.array([[3.5, 1.0, -1.0], [-4.0, 0.0, 2.0]])
    cavity = (np.zeros((1, 3)), [10.0])

    def polarize(phi, grad, dm, is_final):
        q = np.tanh(dm[0, 0])
        return np.array([q, -q]), None, None, None, None

    emb = Embedding(x, polarizer=polarize, smearing_sigma=1.0)
    pcm = ImplicitSolvent("cpcm", cavity=cavity, embedding=emb)
    h = 1e-3
    with NativeRKS(mol, embedding=emb, solvent=pcm) as mf:
        emb.bind(mf)
        pcm.bind(mf)
        dv = _polarizer_fd(emb, pcm, d, delta, h)
        dh = _polarizer_fd(emb, pcm, d, delta, h, giao=True)
    refs = []
    for sign in (1, -1):
        dm = d + sign * h * delta
        q = np.tanh(dm[0, 0])
        sites = Embedding(x, charges=[q, -q], smearing_sigma=1.0)
        continuum = ImplicitSolvent("cpcm", cavity=cavity, embedding=sites)
        with NativeRKS(mol, embedding=sites, solvent=continuum) as mf:
            sites.bind(mf)
            continuum.bind(mf)
            refs.append((sites.energy_vmat(dm)[1] + continuum.energy_vmat(dm)[1],
                         sites.giao_h1(dm) + continuum.giao_h1(dm)))
    for i, actual in enumerate((dv, dh)):
        np.testing.assert_allclose(actual, (refs[0][i] - refs[1][i]) / (2 * h), atol=1e-8)
