"""Independent finite-band and complete plane-wave TenXC (§2) oracles.

No native intermediate Fock, response, or final orbitals enter the reference.
The little Galerkin problems here are numerical checks, not converged materials.
"""

import numpy as np
import pytest
from scipy.linalg import solve_sylvester

from loupdft._lib import LoupDFTError
from loupdft.pyref import basis, fields, hamiltonian
from loupdft.pyref.ewald import ewald_energy
from loupdft.pyref.upf import read_upf
from loupdft.system import System

import util
from test_periodic_exx import _fourier_lr, _image_sr
from test_periodic_tenxc import _correlation_factor

MU = .42


def _adj(a):
    return a.conj().swapaxes(-2, -1)


def _short_range(libxc, rho, grad, tau):
    """Per-volume energy and (rho, sigma, tau) derivatives of each SR part.

    Libxc returns per-electron energies but derivatives of rho*epsilon. The
    common rho cancels in the ratio of HJS exchange densities, not in r²SCAN.
    Henderson et al., JCP 128, 194105 (2008); Furness et al., JPCL 11, 8208 (2020).
    """
    sigma = (grad ** 2).sum(0)
    tw = sigma / (8 * rho)
    gga = np.vstack((rho, grad))
    mgga = np.vstack((gga, np.zeros_like(rho), np.maximum(tau, tw)))
    h, vh = libxc.eval_xc('GGA_X_HJS_PBE', gga, omega=MU, deriv=1)[:2]
    h0, vh0 = libxc.eval_xc('GGA_X_HJS_PBE', gga, omega=1.e-14, deriv=1)[:2]
    attenuation = h / h0
    x, vx = libxc.eval_xc('MGGA_X_R2SCAN', mgga, deriv=1)[:2]
    c, vc = libxc.eval_xc('MGGA_C_R2SCAN', mgga, deriv=1)[:2]
    eta = _correlation_factor(rho)
    # Symmetric relative perturbations of only the fitted scalar factor.
    hstep = 1.e-5
    rho_deta = (_correlation_factor(rho * (1 + hstep)) - _correlation_factor(rho * (1 - hstep))) / (2 * hstep)
    dx = np.array([vx[0], vx[1], vx[3]]) * attenuation
    dx[:2] += (x / h0) * (np.asarray(vh[:2]) - attenuation * np.asarray(vh0[:2]))
    dc = np.array([vc[0], vc[1], vc[3]]) * eta
    dc[0] += c * rho_deta
    for d in (dx, dc):
        clipped = tau < tw
        dt = np.where(clipped, d[2], 0.)
        d[0] -= dt * tw / rho
        d[1] += dt / (8 * rho)
        d[2] -= dt
    return (rho * x * attenuation, dx), (rho * c * eta, dc)


class _Pair:
    """All parent orbital products at one ordered k,k' pair, by linear convolution."""

    def __init__(self, ma, mb, a, b, dk, mesh, cell):
        # Index a physical momentum by its BvK Miller triple, not by an FFT
        # slot. The ket minus bra Bloch vector must not be refolded on its own.
        diff = mb[None, :, :] - ma[:, None, :]
        m, inv = np.unique(diff.reshape(-1, 3), axis=0, return_inverse=True)
        bins = inv.ravel()
        self.indices = bins.reshape(len(ma), len(mb))
        self.momentum = np.rint((m + dk) * mesh).astype(int)
        self.transfer = tuple(self.momentum[0] % mesh)
        self.t = np.empty((len(m), a.shape[1], b.shape[1]), complex)
        for p, bra in enumerate(a.T.conj()):
            for i, ket in enumerate(b.T):
                f = np.multiply.outer(bra, ket).ravel()
                self.t[:, p, i] = np.bincount(bins, f.real) + 1j * np.bincount(bins, f.imag)
        q2 = (((m + dk) @ basis.reciprocal(cell)) ** 2).sum(1)
        self.v = np.zeros_like(q2)
        self.v[q2 > 0] = 4 * np.pi / (abs(np.linalg.det(cell)) * q2[q2 > 0])
        self.lr = np.exp(-q2 / (4 * MU ** 2))
        # K_pr = -sum_{G,i,j} v t_pi P_ij t*_rj. Store the two small
        # four-index maps since the parent span never changes in the SCF.
        nb = a.shape[1]
        t = self.t.reshape(len(m), -1)
        self.k = []
        for v in (self.v * self.lr, self.v * (1 - self.lr)):
            gram = t.T @ (v[:, None] * t.conj())
            self.k.append(gram.reshape((nb,) * 4).transpose(0, 2, 1, 3))


def _response(pairs, orbitals, eps, no, ncore, mesh):
    """Canonical OS and numerical imaginary-axis direct RPA, no plasmon eigenvalues.

    Compare Eshuis, Yarkony & Furche, JCP 132, 234114 (2010). Keep forward
    and backward transitions distinct: a general twist need not have -k in
    the mesh, and truncating virtual shells need not preserve time reversal.
    """
    nk = len(orbitals)
    groups = {q: [] for q in np.ndindex(*mesh)}
    for (a, b), pair in pairs.items():
        occ, virt = orbitals[a, :, ncore:no], orbitals[b, :, no:]
        t = (_adj(occ) @ pair.t @ virt).reshape(len(pair.t), -1)
        gap = (eps[b, None, no:] - eps[a, ncore:no, None]).ravel()
        assert gap.min() > 0
        groups[pair.transfer].append((pair.momentum, t * np.sqrt(pair.v[:, None]), gap, pair.lr))

    nodes, weights = np.polynomial.legendre.leggauss(64)
    drpa = full = lr = 0.
    for q, forward in groups.items():
        backward = groups[tuple(-np.array(q) % mesh)]
        # Match actual Q and -Q, including all wrap vectors when -q == q mod G.
        # Negative transitions are conjugates at the opposite momentum.
        both = forward + [(-m, b.conj(), d, f) for m, b, d, f in backward]
        momenta, amplitudes, gaps, atten = zip(*both)
        rows, inv = np.unique(np.concatenate(momenta), axis=0, return_inverse=True)
        d = np.concatenate(gaps)
        n = len(d) // 2
        b = np.zeros((len(rows), len(d)), complex)
        f = np.empty(len(rows))
        start = col = 0
        for amp, fac in zip(amplitudes, atten):
            i = inv.ravel()[start:start + len(amp)]
            b[i, col:col + amp.shape[1]] = amp
            f[i] = fac
            start += len(amp)
            col += amp.shape[1]
        denom = d[:n, None] + d[None, n:]
        full -= (abs(_adj(b[:, :n]) @ b[:, n:]) ** 2 / denom).sum() / nk ** 3
        b *= np.sqrt(f[:, None])
        gram = _adj(b) @ b
        lr -= (abs(gram[:n, n:]) ** 2 / denom).sum() / nk ** 3

        # det(I + B D B†) = det(I + D B† B). Integrate the real part of
        # logdet minus the first-order trace on [0,infinity), per input cell.
        identity = np.eye(len(d))
        sign = np.repeat([1., -1.], n)
        scale = np.sqrt(d.min() * d.max())
        for x, weight in zip(nodes, weights):
            omega = scale * (1 + x) / (1 - x)
            pi = (2 / nk / (d - 1j * omega * sign))[:, None] * gram
            integrand = np.linalg.slogdet(identity + pi)[1] - np.trace(pi).real
            drpa += weight * 2 * scale / (1 - x) ** 2 * integrand / (2 * np.pi * nk)
    return dict(e_c_drpa=drpa, e_c_os_full=full, e_c_os_lr=lr, e_c_sr_os=.5 * (full - lr))


class _Reference:
    def __init__(self, s, psi, mesh, libxc, complete=False):
        self.s, self.mesh, self.libxc = s, np.array(mesh), libxc
        self.k, weights = s.kpoints
        self.nk, self.retained = psi.shape[:2]
        self.no = int(s.get_d('nelec') / 2)
        np.testing.assert_allclose(weights, 1 / self.nk, rtol=0, atol=1e-14)
        vol = abs(np.linalg.det(s.cell))
        self.dv = vol / s.nfft
        self.m = [s.array('sphere_miller', np.int32, (s.npw(k), 3), k) for k in range(s.nk)]
        if complete:
            # At Gamma use every discrete PW up to ecut. Only the starting
            # guess comes from the semilocal solve; no virtual Ritz input.
            assert s.nk == 1
            self.nb = len(self.m[0])
            self.c = [np.eye(self.nb, dtype=complex)]
            self.initial = psi[:, :self.no, :self.nb].transpose(0, 2, 1)
        else:
            self.nb = self.retained
            self.c = [p[:, :len(m)].T for p, m in zip(psi, self.m)]
            self.initial = np.tile(np.eye(self.nb, dtype=complex)[:, :self.no], (self.nk, 1, 1))
        self.mrho = s.array('rho_miller', np.int32, (s.ng, 3))
        self.g = self.mrho @ basis.reciprocal(s.cell)
        upfs = [read_upf(p) for p in s.species]
        charges = [upfs[i].zval for i in s.atom_species]
        self.ewald = ewald_energy(s.cell, s.frac, charges)
        ionic = fields.ionic_fields(s.cell, self.mrho, upfs, s.atom_species, s.frac)[0]
        local = fields.to_grid(self.mrho, ionic, s.fft_dims).real
        self.core = []
        self.waves = np.empty((s.nk, 4, s.nfft, self.nb), complex)
        for ik, (k, m, c) in enumerate(zip(self.k, self.m, self.c)):
            self.core.append(hamiltonian.dense_h(s.cell, k, m, s.fft_dims, local, upfs, s.atom_species, s.frac))
            momentum = (m + k) @ basis.reciprocal(s.cell)
            for j, mult in enumerate((1., *tuple(1j * momentum.T))):
                for band in range(self.nb):
                    self.waves[ik, j, :, band] = hamiltonian.to_real(m, mult * c[:, band], s.fft_dims) / np.sqrt(vol)
        self.h = np.array([_adj(c) @ h @ c for c, h in zip(self.c, self.core)])
        self.pairs = {(a, b): _Pair(self.m[a], self.m[b], self.c[a], self.c[b], kb - ka, self.mesh, s.cell)
                      for a, ka in enumerate(self.k) for b, kb in enumerate(self.k)}
        supercell = np.diag(mesh) @ s.cell
        self.chi = (_fourier_lr(supercell, MU), _image_sr(supercell, MU))

    def _project(self, v, vt):
        w = self.waves
        return self.dv * (_adj(w[:, 0]) @ (v[:, None] * w[:, 0])
                          + .5 * (_adj(w[:, 1:]) @ (vt[:, None] * w[:, 1:])).sum(1))

    def evaluate(self, co):
        s, nk = self.s, self.nk
        density = co @ _adj(co)
        # Closed shell: the two spin occupations cancel the 1/2 in tau and
        # in exchange energy, but not the factor 2 in one-electron energy.
        norm = (abs(self.waves @ co[:, None]) ** 2).sum(axis=(0, 3)) / nk
        rho, tau = 2 * norm[0], norm[1:].sum(0)
        assert rho.min() > 0
        fg = fields.from_grid(rho, self.mrho, s.fft_dims)
        vh, eh = fields.hartree(s.cell, self.mrho, fg)
        to_real = lambda a: fields.to_grid(self.mrho, a, s.fft_dims).real
        grad = np.array([to_real(1j * g * fg) for g in self.g.T])
        (ex, dx), (ec, dc) = _short_range(self.libxc, rho, grad, tau)

        def potential(derivative):
            dr, ds, dt = derivative
            div = sum(1j * g * fields.from_grid(2 * ds * d, self.mrho, s.fft_dims) for g, d in zip(self.g.T, grad))
            return dr - to_real(div), dt

        v, vt = potential(dx + .5 * dc)
        v += to_real(vh)
        k_lr, k_sr = (-chi * density for chi in self.chi)
        for (a, b), pair in self.pairs.items():
            for k, eri in zip((k_lr, k_sr), pair.k):
                k[a] -= np.einsum('prij,ij->pr', eri, density[b]) / nk
        trace = lambda mat: np.vdot(density, mat).real / nk
        parts = dict(e_one=2 * trace(self.h), e_ewald=self.ewald, e_hartree=eh,
                     e_x_lr=trace(k_lr), e_x_sr=trace(k_sr),
                     e_x_sr_semilocal=self.dv * ex.sum(), e_c_sr_semilocal=self.dv * ec.sum())
        parts['e_scf'] = (parts['e_one'] + eh + self.ewald + parts['e_x_lr']
                          + parts['e_x_sr_semilocal'] + .5 * parts['e_c_sr_semilocal'])
        parts['e_base'] = parts['e_scf'] + .5 * (parts['e_x_sr'] - parts['e_x_sr_semilocal'])
        f = self.h + self._project(v, vt) + k_lr
        return f, parts, (v, vt, k_sr, dx, potential)

    def outside(self, co, v, vt):
        # Reconstruct the unprojected H|occupied> by a direct PW contraction,
        # including its component orthogonal to the supplied parent span.
        s = self.s
        occupied = [c @ u for c, u in zip(self.c, co)]
        worst = 0.
        for a, (k, m, c) in enumerate(zip(self.k, self.m, self.c)):
            local = hamiltonian.local_matrix(m, s.fft_dims, v) + hamiltonian.tau_matrix(s.cell, k, m, s.fft_dims, vt)
            action = (self.core[a] + local) @ occupied[a] - self.chi[0] * occupied[a]
            for b, ket in enumerate(occupied):
                pair = self.pairs[a, b]
                amp = (_adj(co[a]) @ pair.t @ co[b]).conj() * (pair.v * pair.lr / self.nk)[:, None, None]
                action -= np.einsum('xyij,yj->xi', amp[pair.indices], ket)
            worst = max(worst, np.linalg.norm(action - c @ (_adj(c) @ action)))
        return worst

    def solve(self):
        # Pulay extrapolation with the commutator residual in the actual finite
        # span, starting at its r²SCAN occupied projector. Never fit a native result.
        no = self.no
        co = self.initial
        fs, errors = [], []
        for iteration in range(60):
            f, parts, (v, vt, k_sr, dx, potential) = self.evaluate(co)
            if iteration == 0:
                initial = parts['e_scf']
            p = co @ _adj(co)
            err = f @ p - p @ f
            if np.linalg.norm(err) < 1e-11:
                break
            fs = fs[-7:] + [f]
            errors = errors[-7:] + [err.ravel().view(float)]
            if len(fs) > 1:
                delta = np.asarray(errors[:-1]) - errors[-1]
                coef = np.linalg.lstsq(delta.T, -errors[-1], rcond=1e-12)[0]
                f = f + np.einsum('i,ikab->kab', coef, np.asarray(fs[:-1]) - f)
            co = np.linalg.eigh(f)[1][:, :, :no]
        else:
            pytest.fail('independent projected orbital solve did not converge')
        assert initial - parts['e_scf'] > 1e-9, 'the fixture must relax occupied orbitals'
        eps, orbitals = np.linalg.eigh(f)
        if self.nb > self.retained:
            # Only post-SCF quantities are truncated, never the orbital solve.
            assert eps[0, self.retained] - eps[0, self.retained - 1] > 1e-5
            eps = eps[:, :self.retained]
            orbitals = orbitals[:, :, :self.retained]
        co = orbitals[:, :, :no]
        np.testing.assert_allclose(co @ _adj(co), p, atol=1e-9, rtol=0)
        parts['gap'] = eps[:, no].min() - eps[:, no - 1].max()
        parts['outside_residual'] = self.outside(co, v, vt) if self.nb == self.retained else 0.
        # Ren et al., PRB 88, 035120 (2013): solve the occupied-virtual
        # Sylvester equation instead of transforming to semicanonical blocks.
        target = _adj(orbitals) @ (f + .5 * (k_sr - self._project(*potential(dx)))) @ orbitals
        rse = 0.
        for t in target:
            ov = t[:no, no:]
            x = solve_sylvester(t[:no, :no], -t[no:, no:], ov)
            rse += 2 * np.vdot(ov, x).real / self.nk
        parts['e_c_rse'] = rse
        return parts, orbitals, eps


def _check_gks(s, psi, mesh, cores, space='bands'):
    ref = _Reference(s, psi, mesh, pytest.importorskip('pyscf.dft.libxc'), complete=space == 'pw')
    parts, orbitals, eps = ref.solve()
    results = []
    for ncore in cores:
        corr = _response(ref.pairs, orbitals, eps, ref.no, ncore, ref.mesh)
        expected = {**parts, **corr}
        expected['e_tot'] = parts['e_base'] + parts['e_c_rse'] + corr['e_c_drpa'] + corr['e_c_sr_os']
        tol = 1.e-9 if space == 'pw' else 1.e-10
        got = s.tenxc(orbital_space=space, ncore=ncore, etol=1.e-12, gtol=tol, max_iter=100)
        assert got['residual'] <= tol and abs(got['last_de']) <= 1.e-12
        if space == 'pw':
            assert got['full_residual'] <= tol and got['virtual_residual'] <= tol
        else:
            assert got['outside_residual'] > 1.e-6
        assert got['nocc'] == ref.no and got['ncore'] == ncore and got['nk'] == s.nk
        for name, value in expected.items():
            assert abs(got[name] - value) < 2e-8, (name, got[name], value)
        results.append(got)
    return results


@pytest.mark.parametrize('nx,twist', [(1, 0.), (2, .25), (3, .11)])
def test_finite_band_tenxc_from_parent_orbitals(nx, twist):
    # Half-shifted TR pair, then a twist whose momentum differences include
    # distinct +q and -q sectors and wraps across a reciprocal lattice vector.
    mesh = (nx, 1, 1)
    kpts, _ = util.monkhorst_pack(*mesh)
    kpts[:, 0] += twist
    kpts -= np.round(kpts)
    st = util.silicon(displace=.02)
    build = dict(ecut=7., xc='r2scan', precision='double', kpts=kpts, nbands=7, fft_batch=3)
    if nx == 2:
        # Distinct signed representatives of the x Nyquist bin are reached
        # on this shifted mesh. Keep the final axis odd as well.
        build.update(ecut=9., fft1=20, fft2=24, fft3=25)
    tight = dict(scf_etol=1.e-12, scf_rtol=1.e-10, scf_max_iter=150, eig_iter=16, shrink=0)
    with System(**st, **build, real_gamma=0) as s:
        scf = s.scf(**tight)
        assert scf['converged'] and scf['gap'] > 0
        psi = s.array('psi', complex, (s.nk, 7, s.npw_pad))
        before = {key: s.array(key, float, s.nfft) for key in ('rho', 'tau', 'veff', 'vtau')}
        forces = s.forces()['forces']
        if nx == 1:
            with pytest.raises(LoupDFTError, match='TenXC|GKS'):
                s.tenxc(orbital_space='bands', max_iter=1)
        results = _check_gks(s, psi, mesh, (0, 1) if nx == 2 else (0,))
        if nx == 2:
            assert abs(results[0]['e_c_drpa'] - results[1]['e_c_drpa']) > 1e-9
        for key, data in before.items():
            np.testing.assert_array_equal(s.array(key, float, s.nfft), data)
        np.testing.assert_array_equal(s.array('psi', complex, psi.shape), psi)
        assert s.get_d('energy') == scf['energy']
        np.testing.assert_allclose(s.forces()['forces'], forces, rtol=0., atol=1.e-12)
    if nx == 1:
        with System(**st, **build, real_gamma=1) as s:
            assert s.scf(**tight)['converged']
            # The parent solver converges occupied bands, not the extra
            # virtual span. Compare each solver in its actual Ritz subspace.
            parent = s.op('gamma_psi', np.empty(0), complex, (1, 7, s.npw_pad))
            _check_gks(s, parent, mesh, (0,))
            np.testing.assert_array_equal(s.op('gamma_psi', np.empty(0), complex, parent.shape), parent)


def test_full_pw_gks_and_gamma_parity_against_complete_dense_solve():
    # A distorted H4 cell, two filled and three retained virtuals. Its small
    # cutoff makes every PW tractable and the distortion isolates the fifth
    # eigenvalue. Both Gamma engines must converge to the same stationary
    # point regardless of the initial Ritz vectors.
    st = dict(cell=np.diag([5.2, 5.4, 5.5]), species=[util.upf('H')], atom_species=[0] * 4,
              frac=[[.19, .23, .29], [.46, .22, .31], [.68, .69, .58], [.71, .65, .84]])
    build = dict(ecut=2.5, xc='r2scan', nbands=5, fft_batch=3, precision='double')
    tight = dict(scf_etol=1.e-11, scf_rtol=1.e-9, scf_max_iter=150)
    with System(**st, **build, real_gamma=0) as s:
        assert s.scf(**tight)['converged']
        psi = s.array('psi', complex, (1, 5, s.npw_pad))
        result, = _check_gks(s, psi, (1, 1, 1), (0,), space='pw')
        np.testing.assert_array_equal(s.array('psi', complex, psi.shape), psi)
    with System(**st, **build, real_gamma=1) as s:
        assert s.scf(**tight)['converged']
        real = s.tenxc(orbital_space='pw', etol=1.e-12, gtol=1.e-9, max_iter=100)
        for key in ('e_scf', 'e_base', 'gap', 'e_c_rse', 'e_c_drpa', 'e_c_os_full', 'e_c_os_lr', 'e_tot'):
            assert abs(real[key] - result[key]) < 2.e-8, key
