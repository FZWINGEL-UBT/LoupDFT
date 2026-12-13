"""Ionic fields, Hartree, dipole correction, 2D Coulomb truncation and XC potentials (reference side).

Fields on the sphere are arrays f[g] indexed like the Miller list `miller` (n, 3); real-space fields are
flat arrays over the FFT box in C order. Transforms use NumPy FFTs.

References:
  - J. Neugebauer & M. Scheffler, Phys. Rev. B 46, 16067 (1992).
  - L. Bengtsson, Phys. Rev. B 59, 12301 (1999).
  - T. Sohier, M. Calandra & F. Mauri, Phys. Rev. B 96, 075448 (2017).
"""

from __future__ import annotations

import numpy as np

from . import basis as rb
from . import xc as rxc


def box_index(miller, dims):
    n1, n2, n3 = dims
    return ((miller[:, 0] % n1) * n2 + (miller[:, 1] % n2)) * n3 + (miller[:, 2] % n3)


def to_grid(miller, fg, dims):
    """f(r) = sum_G f(G) exp(i G.r) on the box (complex, flat)."""
    box = np.zeros(int(np.prod(dims)), dtype=complex)
    box[box_index(miller, dims)] = fg
    return (np.fft.ifftn(box.reshape(dims)) * np.prod(dims)).ravel()


def from_grid(fr, miller, dims):
    """f(G) = (1/N) sum_r f(r) exp(-i G.r) at the sphere's G."""
    return (np.fft.fftn(np.asarray(fr).reshape(dims)) / np.prod(dims)).ravel()[box_index(miller, dims)]


def structure_factor(miller, frac_atoms):
    """S(G) = sum_a exp(-i G.r_a) for the given atoms."""
    return np.exp(-2j * np.pi * miller @ np.asarray(frac_atoms).T).sum(1)


def _per_shell(q, f):
    """Evaluate f at each distinct |G| once."""
    key = np.round(q, 13)
    uniq, inv = np.unique(key, return_inverse=True)
    return np.array([f(x) for x in uniq])[inv]


def cutoff_2d_factor(cell, miller):
    """2D Coulomb truncation factor f_2D(G) (Sohier, Calandra & Mauri, PRB 96, 075448, 2017).

    Returns ``1 - (-1)^{m3} exp(-G_par * L_z / 2)`` for ``G != 0`` using exact integer parity
    ``(m3 & 1)`` and ``0.0`` at ``G == 0``.
    """
    cell = np.asarray(cell, float)
    miller = np.asarray(miller, np.int64)
    a0, a1, a2 = cell[0], cell[1], cell[2]
    if (abs(a0[2]) > 1e-8 * np.linalg.norm(a0)
            or abs(a1[2]) > 1e-8 * np.linalg.norm(a1)
            or abs(a2[0]) > 1e-8 * np.linalg.norm(a2)
            or abs(a2[1]) > 1e-8 * np.linalg.norm(a2)
            or a2[2] <= 0.0):
        raise ValueError("cutoff_2d_factor requires a0, a1 in the xy plane and a2 = (0, 0, L_z) with L_z > 0")
    lz = 0.5 * float(a2[2])
    G = miller @ rb.reciprocal(cell)
    g2 = (G * G).sum(axis=1)
    gpar = np.hypot(G[:, 0], G[:, 1])
    parity = np.where((miller[:, 2] & 1) != 0, -1.0, 1.0)
    return np.where(g2 > 1e-14, 1.0 - parity * np.exp(-gpar * lz), 0.0)


def ionic_fields(cell, miller, upfs, atom_species, frac, coulomb_2d=False):
    """(V_loc(G), rho_core(G), rho_atom(G)) on the sphere.

    When ``coulomb_2d=True`` (Sohier et al., PRB 96, 075448, 2017; QE ``upflib/vloc_mod.f90:154``),
    the local form factor uses ``vloc_sr(0)`` at ``G = 0`` and multiplies only the long-range
    ``-Z exp(-G^2/4)/G^2`` piece by ``f_2D(G)`` for ``G != 0``.
    """
    cell = np.asarray(cell, float)
    vol = abs(np.linalg.det(cell))
    q = np.linalg.norm(miller @ rb.reciprocal(cell), axis=1)
    vloc = np.zeros(len(miller), complex)
    core = np.zeros(len(miller), complex)
    atom = np.zeros(len(miller), complex)
    atom_species = np.asarray(atom_species)
    if coulomb_2d:
        f2d = cutoff_2d_factor(cell, miller)
        g2 = q * q
        nz = g2 > 1e-14
        safe_g2 = np.where(nz, g2, 1.0)
    for s, u in enumerate(upfs):
        sf = structure_factor(miller, np.asarray(frac)[atom_species == s])
        if coulomb_2d:
            vsr = _per_shell(q, lambda x, u=u: rb.vloc_sr(u, x))
            vlr = np.where(nz, -u.zval * np.exp(-0.25 * g2) / safe_g2 * f2d, 0.0)
            vloc += sf * (4.0 * np.pi / vol) * (vsr + vlr)
        else:
            vloc += sf * _per_shell(q, lambda x, u=u: rb.vloc_of_q(u, x, vol))
        core += sf * _per_shell(q, lambda x, u=u: rb.rho_core_of_q(u, x, vol))
        atom += sf * _per_shell(q, lambda x, u=u: rb.rho_atom_of_q(u, x, vol))
    return vloc, core, atom


def hartree(cell, miller, rho_g, coulomb_2d=False):
    """(V_H(G), E_H)."""
    cell = np.asarray(cell, float)
    vol = abs(np.linalg.det(cell))
    g2 = ((miller @ rb.reciprocal(cell)) ** 2).sum(1)
    k = np.where(g2 > 1e-14, 4.0 * np.pi / np.where(g2 > 1e-14, g2, 1.0), 0.0)
    if coulomb_2d:
        k = k * cutoff_2d_factor(cell, miller)
    return rho_g * k, 0.5 * vol * float(np.sum(k * np.abs(rho_g) ** 2))


def sawtooth(emaxpos: float, eopreg: float, s):
    """Continuous, 1-periodic, zero-mean sawtooth matching QE 7.6 ``PW/src/extfield.f90:67-89``.

    Uses 0-based fractional coordinates ``s = i3 / n3``. Jump region is ``[emaxpos, emaxpos + eopreg]``
    (mod 1); outside the jump region the slope is ``+1``.
    """
    w = float(eopreg)
    if not (0.0 < w < 1.0):
        raise ValueError(f"eopreg must be in (0, 1), got {eopreg}")
    s_arr = np.asarray(s, float)
    z = s_arr - float(emaxpos)
    y = z - np.floor(z)
    out = np.where(y <= w, (0.5 - y / w) * (1.0 - w), (-0.5 + (y - w) / (1.0 - w)) * (1.0 - w))
    return float(out) if np.ndim(s) == 0 else out


def _largest_z_gap(frac):
    """Return ``(s_start, max_gap)`` of the largest periodic atomic gap along ``frac[:, 2]``."""
    frac = np.asarray(frac, float)
    if frac.ndim != 2 or frac.shape[1] != 3 or len(frac) == 0:
        raise ValueError("frac must have shape (nat, 3) with nat >= 1")
    s = np.sort(frac[:, 2] - np.floor(frac[:, 2]))
    gaps = np.empty(len(s), float)
    if len(s) > 1:
        gaps[:-1] = s[1:] - s[:-1]
    gaps[-1] = 1.0 + s[0] - s[-1]
    k = int(np.argmax(gaps))
    return float(s[k]), float(gaps[k])


def find_auto_emaxpos(frac, eopreg: float = 0.1) -> float:
    """Find the largest periodic atomic gap along ``frac[:, 2]`` and place the sawtooth jump
    midpoint ``emaxpos + eopreg/2`` at its center (mod 1)."""
    w = float(eopreg)
    if not (0.0 < w < 1.0):
        raise ValueError(f"eopreg must be in (0, 1), got {eopreg}")
    s_start, max_gap = _largest_z_gap(frac)
    if max_gap <= w:
        raise ValueError(f"largest periodic atomic gap {max_gap:.6f} does not exceed eopreg={w}")
    z0 = (s_start + 0.5 * max_gap) % 1.0
    return float((z0 - 0.5 * w) % 1.0)


def dipole_correction(cell, dims, rho, frac, z, emaxpos, eopreg=0.1, eamp=0.0, dipfield=True):
    """Self-consistent z-dipole correction and/or external sawtooth field in Hartree a.u.

    Implements Neugebauer & Scheffler (PRB 46, 16067, 1992) and Bengtsson (PRB 59, 12301, 1999),
    matching QE 7.6 ``PW/src/extfield.f90``, ``compute_dip.f90``, and ``add_efield.f90``.

    Returns ``(v_saw, e_dipole, forces_dipole, stress_dipole, info)`` where:
      - ``v_saw`` has shape ``(n1, n2, n3)`` in Ha,
      - ``e_dipole`` is the total field/dipole energy in Ha (variational: ``dE/drho = v_saw``),
      - ``forces_dipole`` has shape ``(nat, 3)`` in Ha/Bohr,
      - ``stress_dipole`` has shape ``(3, 3)`` in Ha/Bohr^3 (``sigma = -(1/Omega) dE/deps``),
      - ``info`` contains ``dipole``, ``dipole_ion``, ``dipole_el``, ``dipole_field``, ``e_dipole``,
        ``emaxpos``, ``eopreg``, ``eamp``, ``dipfield``, ``d_perp``, ``u_1d``.
    """
    cell = np.asarray(cell, float)
    vol = abs(np.linalg.det(cell))
    B = rb.reciprocal(cell)
    b3 = B[2] / (2.0 * np.pi)
    b3_norm = float(np.linalg.norm(b3))
    n_hat = b3 / b3_norm
    d_perp = 1.0 / b3_norm

    n1, n2, n3 = (int(d) for d in dims)
    nfft = n1 * n2 * n3
    rho_arr = np.asarray(rho, float)
    if rho_arr.shape == (n1, n2, n3):
        rho_tot = rho_arr
    elif rho_arr.ndim == 1 and rho_arr.size == nfft:
        rho_tot = rho_arr.reshape(n1, n2, n3)
    elif rho_arr.ndim == 2 and rho_arr.shape[1] == nfft:
        rho_tot = rho_arr.sum(axis=0).reshape(n1, n2, n3)
    else:
        raise ValueError(f"rho shape {rho_arr.shape} incompatible with dims {dims}")

    frac = np.asarray(frac, float)
    z = np.asarray(z, float)
    w = float(eopreg)
    if emaxpos is None or emaxpos == "auto" or float(emaxpos) < 0.0:
        emaxpos_used = find_auto_emaxpos(frac, w)
    else:
        emaxpos_used = float(emaxpos) % 1.0

    s3 = np.arange(n3, dtype=float) / n3
    u_1d = sawtooth(emaxpos_used, w, s3) * d_perp
    rho_planar = rho_tot.mean(axis=(0, 1))
    dvol = vol / nfft
    mu_el = -dvol * float(np.sum(rho_tot * u_1d[None, None, :]))
    u_ions = sawtooth(emaxpos_used, w, frac[:, 2]) * d_perp
    mu_ion = float(np.sum(z * u_ions))
    mu_tot = mu_ion + mu_el

    eamp_f = float(eamp)
    dipole_field = (4.0 * np.pi * mu_tot / vol) if dipfield else 0.0
    e_eff = eamp_f - dipole_field
    v_saw = np.broadcast_to((e_eff * u_1d)[None, None, :], (n1, n2, n3)).copy()
    e_dipole = -eamp_f * mu_tot + ((2.0 * np.pi / vol) * mu_tot * mu_tot if dipfield else 0.0)
    forces_dipole = np.outer(e_eff * z, n_hat)
    nn = np.outer(n_hat, n_hat)
    stress_dipole = (eamp_f * mu_tot / vol) * nn
    if dipfield:
        stress_dipole = stress_dipole + (2.0 * np.pi * mu_tot * mu_tot / (vol * vol)) * (np.eye(3) - 2.0 * nn)

    info = dict(
        dipole=mu_tot,
        dipole_ion=mu_ion,
        dipole_el=mu_el,
        dipole_field=dipole_field,
        e_dipole=e_dipole,
        emaxpos=emaxpos_used,
        eopreg=w,
        eamp=eamp_f,
        dipfield=bool(dipfield),
        d_perp=d_perp,
        u_1d=u_1d,
        rho_planar=rho_planar,
    )
    return v_saw, float(e_dipole), forces_dipole, stress_dipole, info


def planar_average_z(field, dims=None):
    """Planar average of a real-space field over (i1, i2), returning shape ``(n3,)``."""
    arr = np.asarray(field, float)
    if arr.ndim == 3:
        return arr.mean(axis=(0, 1))
    if dims is None:
        raise ValueError("dims is required when field is not 3D")
    return arr.reshape(tuple(int(d) for d in dims)).mean(axis=(0, 1))


def planar_elstat(cell, miller, dims, rho, vloc_g, coulomb_2d=False, dipole_opt=None):
    """Planar-averaged electrostatic potential ``V_loc + V_H (+ V_saw)`` (strictly excluding ``V_xc``)
    and planar-averaged total valence density along ``z``, each of shape ``(n3,)``."""
    n = int(np.prod(dims))
    rho_tot = np.asarray(rho, float).reshape(-1, n).sum(0)
    rho_g = from_grid(rho_tot, miller, dims)
    vh_g, _ = hartree(cell, miller, rho_g, coulomb_2d=coulomb_2d)
    v_es = to_grid(miller, vh_g + vloc_g, dims).real
    if dipole_opt is not None:
        v_saw, _, _, _, _ = dipole_correction(
            cell,
            dims,
            rho_tot,
            frac=dipole_opt["frac"],
            z=dipole_opt["z"],
            emaxpos=dipole_opt.get("emaxpos", "auto"),
            eopreg=dipole_opt.get("eopreg", 0.1),
            eamp=dipole_opt.get("eamp", 0.0),
            dipfield=dipole_opt.get("dipfield", True),
        )
        v_es = v_es + v_saw.ravel()
    return planar_average_z(v_es, dims), planar_average_z(rho_tot, dims)


def extract_vacuum_levels(cell, v_elstat_planar, rho_planar=None, fermi=np.nan, mode="dipole",
                          emaxpos=None, eopreg=0.1, eamp=0.0, frac=None):
    """Extract low/high vacuum electrostatic levels (Ha), work functions (Ha), residual vacuum
    slope (Ha/Bohr), and jump-region charge (e).

    - ``mode="dipole"``: samples the flat plateaus immediately outside ``[emaxpos, emaxpos + eopreg]``
      (excluding at least one grid plane at each jump boundary to avoid Gibbs ringing): ``v_vac_high``
      just below ``emaxpos`` (facing ``+z``) and ``v_vac_low`` just above ``emaxpos + eopreg`` (facing ``-z``).
    - ``mode="2d"``: samples the two guaranteed flat plateaus centered at ``z_c + L_z/4`` (``v_vac_high``)
      and ``z_c - L_z/4`` (``v_vac_low``), strictly avoiding the truncated-kernel turnaround ramp at
      ``z_c +/- L_z/2``.
    - When ``eamp != 0``, the vacuum has a nonzero slope, so vacuum levels and work functions are ``NaN``.
    """
    cell = np.asarray(cell, float)
    vol = abs(np.linalg.det(cell))
    B = rb.reciprocal(cell)
    d_perp = 1.0 / float(np.linalg.norm(B[2] / (2.0 * np.pi)))
    v1d = np.asarray(v_elstat_planar, float)
    n3 = len(v1d)
    dz = d_perp / n3
    s = np.arange(n3, dtype=float) / n3
    rho1d = None if rho_planar is None else np.asarray(rho_planar, float)

    jump_charge = np.nan
    if mode == "dipole":
        w = float(eopreg)
        if emaxpos is None or emaxpos == "auto" or float(emaxpos) < 0.0:
            emax = find_auto_emaxpos(frac, w)
        else:
            emax = float(emaxpos) % 1.0
        y = (s - emax) - np.floor(s - emax)
        if rho1d is not None:
            jump_charge = (vol / n3) * float(np.sum(rho1d[y <= w]))
    elif mode != "2d":
        raise ValueError(f"unknown vacuum extraction mode {mode!r}; expected 'dipole' or '2d'")

    if abs(float(eamp)) > 1e-15:
        return dict(
            v_vac_low=np.nan,
            v_vac_high=np.nan,
            work_function_low=np.nan,
            work_function_high=np.nan,
            vacuum_slope=np.nan,
            dipole_jump_charge=float(jump_charge),
        )

    if mode == "dipole":
        phys = np.where((y > w + 1e-9) & (y < 1.0 - 1e-9))[0]
        order = phys[np.argsort(y[phys])]
        m = len(order)
        if m < 4:
            return dict(
                v_vac_low=np.nan,
                v_vac_high=np.nan,
                work_function_low=np.nan,
                work_function_high=np.nan,
                vacuum_slope=np.nan,
                dipole_jump_charge=float(jump_charge),
            )

        def _stencil_dip(j):
            km, k0, kp = order[j - 1], order[j], order[j + 1]
            v_avg = float((v1d[km] + v1d[k0] + v1d[kp]) / 3.0)
            slope = float(abs(v1d[kp] - v1d[km]) / (2.0 * dz))
            rho_m = 0.0 if rho1d is None else float((abs(rho1d[km]) + abs(rho1d[k0]) + abs(rho1d[kp])) / 3.0)
            return v_avg, slope, slope + 10.0 * rho_m

        # Match DipoleCorrection::extract_vacuum_dipole (src/operators/dipole.cu):
        # skip >= 1 plane next to the jump edge and pick the flattest, lowest-density 3-point stencil.
        pad = 1 if m >= 8 else 0
        search = max(2, n3 // 24)
        half = m // 2

        lo_start = pad + 1
        lo_end = max(lo_start, min(half - 2, lo_start + search))
        best_lo = np.inf
        v_vac_low = s_low = np.nan
        for j in range(lo_start, lo_end + 1):
            va, sl, sc = _stencil_dip(j)
            if sc < best_lo - 1e-15:
                best_lo, v_vac_low, s_low = sc, va, sl

        hi_end = m - 2 - pad
        hi_start = min(hi_end, max(half + 1, hi_end - search))
        best_hi = np.inf
        v_vac_high = s_high = np.nan
        for j in range(hi_end, hi_start - 1, -1):
            va, sl, sc = _stencil_dip(j)
            if sc < best_hi - 1e-15:
                best_hi, v_vac_high, s_high = sc, va, sl

        vac_slope = max(s_low, s_high)
    else:
        # 2D Coulomb truncation: slab circular center s_c is opposite the largest vacuum gap midpoint.
        # Match DipoleCorrection::extract_vacuum_2d (src/operators/dipole.cu).
        if frac is not None:
            s_start, max_gap = _largest_z_gap(frac)
            s_vac = (s_start + 0.5 * max_gap) % 1.0
            s_c = (s_vac + 0.5) % 1.0
            d_ion_frac = max(0.0, 1.0 - max_gap)
        elif rho1d is not None:
            ang = 2.0 * np.pi * s
            s_c = (np.arctan2(np.sum(rho1d * np.sin(ang)), np.sum(rho1d * np.cos(ang))) / (2.0 * np.pi)) % 1.0
            d_ion_frac = 0.0
        else:
            raise ValueError("mode='2d' requires frac or rho_planar to locate the slab center")
        k_hi = int(round(((s_c + 0.25) % 1.0) * n3)) % n3
        k_lo = int(round(((s_c - 0.25) % 1.0) * n3)) % n3
        max_safe = max(0, int(np.floor(0.25 * max(0.0, 0.5 - d_ion_frac) * n3)) - 1)
        half_w = min(max(1, n3 // 32), max_safe)

        def _eval_2d(kc):
            km, k0, kp = (kc - 1) % n3, kc % n3, (kc + 1) % n3
            v_avg = float((v1d[km] + v1d[k0] + v1d[kp]) / 3.0)
            slope = float(abs(v1d[kp] - v1d[km]) / (2.0 * dz))
            rho_m = 0.0 if rho1d is None else float((abs(rho1d[km]) + abs(rho1d[k0]) + abs(rho1d[kp])) / 3.0)
            return v_avg, slope, slope + 10.0 * rho_m

        def _pick_2d(k_center, dir_sign):
            best_sc = np.inf
            v_best = s_best = np.nan
            offs = [0]
            for d in range(1, half_w + 1):
                offs.extend((dir_sign * d, -dir_sign * d))
            for off in offs:
                va, sl, sc = _eval_2d(k_center + off)
                if sc < best_sc - 1e-15:
                    best_sc, v_best, s_best = sc, va, sl
            return v_best, s_best

        v_vac_low, s_low = _pick_2d(k_lo, -1)
        v_vac_high, s_high = _pick_2d(k_hi, +1)
        vac_slope = max(s_low, s_high)

    fermi_f = float(fermi)
    wf_low = float(v_vac_low - fermi_f) if np.isfinite(fermi_f) else np.nan
    wf_high = float(v_vac_high - fermi_f) if np.isfinite(fermi_f) else np.nan
    return dict(
        v_vac_low=v_vac_low,
        v_vac_high=v_vac_high,
        work_function_low=wf_low,
        work_function_high=wf_high,
        vacuum_slope=float(vac_slope),
        dipole_jump_charge=float(jump_charge),
    )


def xc(func, cell, miller, dims, rho, rho_core=None, tau=None):
    """(E_xc, v_xc[nspin, nfft]) for valence spin densities rho[nspin, nfft] (real space).

    Meta-GGA functionals take the kinetic energy densities tau[nspin, nfft] and return
    (E_xc, v_xc, v_tau[nspin, nfft]).
    """
    cell = np.asarray(cell)
    vol = abs(np.linalg.det(cell))
    n = int(np.prod(dims))
    rho = np.asarray(rho, float).reshape(-1, n)
    nspin = rho.shape[0]
    G = miller @ rb.reciprocal(cell)
    tot = rho + (0.0 if rho_core is None else np.asarray(rho_core) / nspin)
    mgga = func in rxc.MGGA
    gga = func in ("pbe", "pbe_qe") or mgga
    grads = []
    for s in range(nspin):
        fg = from_grid(tot[s], miller, dims)
        grads.append(np.array([to_grid(miller, 1j * G[:, a] * fg, dims).real for a in range(3)]) if gga
                     else np.zeros((3, n)))
    if nspin == 1:
        ra = rb_ = 0.5 * tot[0]
        ga = gb = 0.5 * grads[0]
    else:
        ra, rb_ = tot[0], tot[1]
        ga, gb = grads[0], grads[1]
    saa, sab, sbb = (ga * ga).sum(0), (ga * gb).sum(0), (gb * gb).sum(0)
    if mgga:
        tau = np.asarray(tau, float).reshape(-1, n)
        ta, tb = (0.5 * tau[0], 0.5 * tau[0]) if nspin == 1 else (tau[0], tau[1])
        e, vra, vrb, vsaa, vsab, vsbb, vta, vtb = rxc.evaluate_mgga(func, ra, rb_, saa, sab, sbb, ta, tb)
    else:
        with np.errstate(all="ignore"):
            e, vra, vrb, vsaa, vsab, vsbb = rxc.evaluate(func, ra, rb_, saa, sab, sbb, polarised=nspin == 2)
    exc = float(e.sum()) * vol / n
    v = [vra] if nspin == 1 else [vra, vrb]
    if gga:
        hs = [2 * vsaa * ga + vsab * gb] if nspin == 1 else [2 * vsaa * ga + vsab * gb, 2 * vsbb * gb + vsab * ga]
        for s in range(nspin):
            div_g = sum(1j * G[:, a] * from_grid(hs[s][a], miller, dims) for a in range(3))
            v[s] = v[s] - to_grid(miller, div_g, dims).real
    if mgga:
        return exc, np.array(v), np.array([vta] if nspin == 1 else [vta, vtb])
    return exc, np.array(v)


def potential(func, cell, miller, dims, rho, vloc_g, rho_core=None, tau=None,
              coulomb_2d=False, dipole_opt=None):
    """(veff[nspin, nfft], energies) of valence spin densities rho[nspin, nfft]; with tau (meta-GGA):
    (veff, vtau, energies)."""
    cell = np.asarray(cell)
    vol = abs(np.linalg.det(cell))
    n = int(np.prod(dims))
    rho = np.asarray(rho, float).reshape(-1, n)
    rho_g = from_grid(rho.sum(0), miller, dims)
    vh_g, eh = hartree(cell, miller, rho_g, coulomb_2d=coulomb_2d)
    eloc = vol * float(np.sum((np.conj(rho_g) * vloc_g).real))
    vhl = to_grid(miller, vh_g + vloc_g, dims).real
    e_dip = None
    if dipole_opt is not None:
        v_saw, e_dip, _, _, _ = dipole_correction(
            cell,
            dims,
            rho,
            frac=dipole_opt["frac"],
            z=dipole_opt["z"],
            emaxpos=dipole_opt.get("emaxpos", "auto"),
            eopreg=dipole_opt.get("eopreg", 0.1),
            eamp=dipole_opt.get("eamp", 0.0),
            dipfield=dipole_opt.get("dipfield", True),
        )
        vhl = vhl + v_saw.ravel()
    if tau is not None:
        exc, vxc, vtau = xc(func, cell, miller, dims, rho, rho_core, tau)
    else:
        exc, vxc = xc(func, cell, miller, dims, rho, rho_core)
    veff = vxc + vhl[None, :]
    en = dict(hartree=eh, xc=exc, local=eloc, veff_rho=float((veff * rho).sum()) * vol / n)
    if e_dip is not None:
        en["dipole"] = e_dip
    return (veff, vtau, en) if tau is not None else (veff, en)
