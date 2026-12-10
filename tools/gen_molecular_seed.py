"""Export occupied, spherically averaged atomic HF orbitals for the CHNO seed."""
from pathlib import Path
from pyscf import gto
from pyscf.scf import atom_hf
import numpy as np

out = Path(__file__).resolve().parents[1] / "src/crystal/molecular_seed_tables.hpp"
lines = ["#pragma once", "namespace ldft::molecular::data {",
         "struct SeedAtom { int rows,cols; const double *energy,*coeff; };"]
entries = []
for symbol, charge in zip(("H","C","N","O"), (1,6,7,8)):
    mol = gto.M(atom=[(symbol,(0,0,0))], basis="def2-tzvppd", spin=charge%2, verbose=0)
    _, energy, coeff, occ = atom_hf.get_atm_nrhf(mol)[symbol]
    energy, coeff = energy[occ>0], coeff[:,occ>0]
    for name, array in (("energy",energy),("coeff",coeff.T.ravel())):
        lines.append(f"inline constexpr double {symbol}_{name}[]={{")
        for i in range(0,len(array),6):
            lines.append("  "+", ".join(format(float(x), ".17g") for x in array[i:i+6])+",")
        lines.append("};")
    entries.append(f"  case {charge}: return {{{len(coeff)},{len(energy)},{symbol}_energy,{symbol}_coeff}};")
lines += ["inline SeedAtom seed_atom(int charge){", "  switch(charge){", *entries,
          "  default: return {0,0,nullptr,nullptr};", "  }", "}", "}"]
out.write_text("\n".join(lines)+"\n")
