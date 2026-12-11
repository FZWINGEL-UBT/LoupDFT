"""Check both RI-dRPA decompositions against direct quadrature of the transition-space response.

Compile tools/mgpu_rpa_trial.cu with the library's NVFLAGS/HIP flags, -Isrc and -lloupdft.
Run: python tools/mgpu_rpa_trial.py ./mgpu_rpa_trial [--gpus 0,1,2]. Default: three ranks on one card.
Collective byte counts are actual inputs at the Comm boundary, not hardware bus counters.
"""

import argparse
import json
import subprocess

import numpy as np
from pyscf import df, gto, lib, scf
from scipy.integrate import quad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable")
    parser.add_argument("--gpus", default="0,0,0")
    args = parser.parse_args()
    ids = [int(v) for v in args.gpus.split(",")]
    if len(ids) != 3:
        parser.error("specify three rank ordinals")
    mol = gto.M(atom="O 0 0 0; H 0 .757 .586; H 0 -.757 .586", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    if not mf.converged:
        raise RuntimeError("reference RHF did not converge")
    occ = mf.mo_occ > 0
    gaps = (mf.mo_energy[~occ][None, :] - mf.mo_energy[occ][:, None]).ravel()
    eri = lib.unpack_tril(df.incore.cholesky_eri(mol, auxbasis="weigend"))
    bia = np.einsum("Pmn,mi,na->iaP", eri, mf.mo_coeff[:, occ], mf.mo_coeff[:, ~occ], optimize=True)
    bia = bia.reshape(len(gaps), -1)
    gram = bia @ bia.T

    def integrand(w):
        f = np.sqrt(4 * gaps / (gaps**2 + w**2))
        eig = np.linalg.eigvalsh(f[:, None] * gram * f[None, :])
        return np.sum(np.log1p(eig) - eig) / (2 * np.pi)

    direct, err = quad(integrand, 0, np.inf, epsabs=1e-13, epsrel=1e-12)
    x, weights = np.polynomial.legendre.leggauss(50)
    omega = (1 + x) / (1 - x)
    weights /= np.pi * (1 - x)**2
    print(json.dumps(dict(direct=direct, quadrature_error=err, naux=bia.shape[1], nt=len(gaps), nw=len(x))))
    data = f"{bia.shape[1]} {len(gaps)} {len(x)}\n" + " ".join(map(str, np.r_[gaps, bia.ravel(), omega, weights]))
    for mode in ("frequency", "transition"):
        for g in (1, 2, 3):
            run = subprocess.run([args.executable, ",".join(map(str, ids[:g])), mode], input=data, text=True,
                                 stdout=subprocess.PIPE, check=True, timeout=30)
            record = json.loads(run.stdout)
            ranks = record["ranks"]
            print(json.dumps(dict(mode=mode, error=abs(record["energy"] - direct), **record)), flush=True)
            np.testing.assert_allclose(record["energy"], direct, rtol=0, atol=1e-11)
            assert [r["gpu"] for r in ranks] == ids[:g]
            assert sum(r["B_bytes"] for r in ranks) == bia.nbytes * (g if mode == "frequency" else 1)
            assert sum(r["frequencies"] for r in ranks) == len(x) * (g if mode == "transition" else 1)
            payload = 8 if mode == "frequency" else 8 * len(x) * bia.shape[1]**2
            assert all(r["collective_input_bytes"] == (payload if g > 1 else 0) for r in ranks)


if __name__ == "__main__":
    main()
