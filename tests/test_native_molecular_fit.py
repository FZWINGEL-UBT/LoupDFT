"""Native density-fitted whole labels, independently checked with PySCF and D3."""
import numpy as np
import pytest
from ase import Atoms
from ase.units import Bohr, Hartree
from loupdft.native_molecular import MolecularDFT

@pytest.mark.parametrize("symbols,positions", [
    ("H2", [[0,0,0],[0,0,1.49]]),
    ("OH2", [[0,0,0],[0,1.49,1.08],[.05,-1.49,1.08]]),
    ("HNCO", [[-2.95,1.75,.08],[-2.30,.04,0],[0,0,0],[2.20,-.02,.06]]),
])
@pytest.mark.parametrize("long_exchange", ["ri", "fourier"])
def test_fit_label(symbols, positions, long_exchange, monkeypatch):
    monkeypatch.setenv("LOUPDFT_MOLECULAR_LONG_EXCHANGE", long_exchange)
    monkeypatch.setenv("LOUPDFT_MOLECULAR_GRID_SETUP", "cuda" if long_exchange == "fourier" else "host")
    gto = pytest.importorskip("pyscf.gto")
    dft = pytest.importorskip("pyscf.dft")
    d3 = pytest.importorskip("dftd3.interface")
    xyz = np.asarray(positions, dtype=float)
    atoms = Atoms(symbols, positions=xyz*Bohr)
    atoms.calc = MolecularDFT(exchange="df", integral_tol=1e-12)
    f = atoms.get_forces()*Bohr/Hartree
    e = atoms.get_potential_energy()/Hartree
    mol = gto.M(atom=list(zip(atoms.get_chemical_symbols(), xyz)), unit="Bohr",
                basis="def2-tzvppd", verbose=0)
    ref = dft.RKS(mol).density_fit(auxbasis="def2-universal-jkfit")
    ref.xc = "wb97m_v"
    ref.nlc = 0
    ref.grids.level = 5
    ref.conv_tol = 1e-12
    energy = ref.kernel()
    assert ref.converged
    grad = ref.nuc_grad_method()
    grad.grid_response = True
    corr = d3.DispersionModel(atoms.numbers, xyz).get_dispersion(
        d3.RationalDampingParam(s6=1.,s8=.3908,a1=.566,a2=3.128,s9=0.),grad=True)
    de=e-(energy+corr["energy"])
    df=np.max(np.abs(f+grad.kernel()+corr["gradient"]))
    print(f"{symbols} E={e:.12f} dE={de:.4e} max_dF={df:.4e}", flush=True)
    assert abs(de)<3e-6
    assert df<2e-5
    if symbols=="H2":
        displaced=[]
        for sign in (-1,1):
            atoms.positions[1,2]=(1.49+sign*1e-4)*Bohr
            displaced.append(atoms.get_potential_energy()/Hartree)
        assert abs(f[1,2]+(displaced[1]-displaced[0])/2e-4)<2e-7


@pytest.mark.parametrize("xc_precision", ["fp64", "mixed"])
def test_fitted_mixer_stationarity(monkeypatch, xc_precision):
    atoms = Atoms("OH2", positions=np.array([[0, 0, 0], [0, 1.49, 1.08],
                                              [.05, -1.49, 1.08]]) * Bohr)
    results = []
    for mixer in ("damped", "anderson"):
        monkeypatch.setenv("LOUPDFT_MOLECULAR_MIXER", mixer)
        monkeypatch.setenv("LOUPDFT_MOLECULAR_XC_MATRIX", "fp64" if mixer == "damped" else xc_precision)
        monkeypatch.setenv("LOUPDFT_MOLECULAR_SEED",
                           "huckel" if mixer == "anderson" and xc_precision == "mixed" else "core")
        atoms.calc = MolecularDFT(exchange="df", grid_tol=1e-14, integral_tol=1e-12)
        forces = atoms.get_forces()
        results.append((atoms.get_potential_energy(), forces, atoms.calc.iterations))
    baseline, accelerated = results
    assert abs(baseline[0] - accelerated[0]) < 1e-7
    assert np.max(np.abs(baseline[1] - accelerated[1])) < 2e-6
    assert accelerated[2] < baseline[2]

