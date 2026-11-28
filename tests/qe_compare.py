"""Run the same calculation in LoupDFT and Quantum ESPRESSO and return both results (Hartree units)."""

from __future__ import annotations

import numpy as np

from loupdft import qe
from loupdft.system import System


def both(st, ecut, kpts, weights, xc, nbands, nspin=1, smearing="none", width=0.0, start_mag=None, forces=False,
         scf=None, qe_xc=None, sys_params=None, ecut_rho=None):
    """(engine result dict, QE result dict, System kept open is not returned)."""
    scf = dict(scf or {})
    # sys_params are fixed when the system is committed (e.g. table_order); scf parameters may change later
    params = dict(ecut=ecut, kpts=kpts, weights=weights, xc=xc, nbands=nbands, nspin=nspin, **(sys_params or {}))
    qe_extra = {}
    if ecut_rho is not None:
        params["ecut_rho"] = ecut_rho
        qe_extra["ecut_rho"] = ecut_rho
    with System(**st, **params) as s:
        fft = s.fft_dims
        extra = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=150)
        if smearing != "none":
            extra.update(smearing=smearing, smearing_width=width)
        if start_mag is not None:
            for i, m in enumerate(start_mag):
                extra[f"start_mag:{i}"] = float(m)
        extra.update(scf)
        mine = s.scf(**extra)
        mine["fft"] = fft
        mine["natoms"] = len(st["atom_species"])
    ref = qe.run(cell=st["cell"], species=st["species"], atom_species=st["atom_species"], frac=st["frac"], ecut=ecut,
                 kpts=kpts, weights=weights, xc=qe_xc or xc, nbnd=nbands, nspin=nspin, smearing=smearing, width=width,
                 fft=fft, start_mag=start_mag, forces=forces, **qe_extra)
    return mine, ref


def report(mine, ref) -> str:
    lines = []
    nat = mine["natoms"]
    for key in ("energy", "e_one", "e_hartree", "e_xc", "e_ewald", "smearing_term"):
        if ref.get(key) is None:
            continue
        d = mine[key] - ref[key]
        lines.append(f"{key:14s} mine {mine[key]: .10f}  qe {ref[key]: .10f}  diff {d: .3e}  per atom {d / nat: .3e}")
    lines.append(f"fft mine {mine['fft']} qe {ref['fft']}; scf iterations mine {mine['iterations']} "
                 f"qe {ref['scf_iterations']}; converged {mine['converged']} / {ref['converged']}")
    return "\n".join(lines)
