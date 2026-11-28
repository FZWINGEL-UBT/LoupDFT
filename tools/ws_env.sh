#!/bin/bash
# On a workstation: the project's Python environment on the NFS home (created once; other environments
# there are not touched).
set -euo pipefail
E=/mnt/homes/zwingel/environments/loupdft
BASE=/mnt/homes/zwingel/environments/mace_cueq_latest/bin/python
if [ ! -x "$E/bin/python" ]; then
  "$BASE" -m venv "$E"
  "$E/bin/python" -m pip install -q --upgrade pip
  "$E/bin/python" -m pip install -q numpy scipy pytest ase spglib sympy pyscf dftd3
  "$E/bin/python" -m pip freeze > "$E.requirements.txt"
fi
"$E/bin/python" -c "import numpy, scipy, pytest, ase, spglib, sympy, pyscf, dftd3; print('workstation environment ok:', numpy.__version__, pyscf.__version__)"
