#!/bin/bash
# Copy the norm-conserving UPF files already on this PC (shipped with Quantum ESPRESSO 7.5) into the
# folder the tests read (LOUPDFT_PSEUDO_DIR, default ~/loupdft_pseudo). Nothing is downloaded.
set -euo pipefail
DST=${LOUPDFT_PSEUDO_DIR:-$HOME/loupdft_pseudo}
QE=/mnt/d/Margraf/ResearchModule/qe-7.5-ReleasePack/qe-7.5
mkdir -p "$DST"
cp -n "$QE"/QEHeat/examples/pseudo/{Si_ONCV_PBE-1.1.upf,O_ONCV_PBE-1.0.upf,Ar_ONCV_PBE-1.0.upf,H_HSCV_PBE-1.0.upf,O_HSCV_PBE-1.0.upf} "$DST"/
cp -n "$QE"/GWW/examples/example04/Ag_ONCV_PBE-1.0.upf "$DST"/
cp -n "$QE"/EPW/examples/gan/pp/{Ga_ONCV_LDA-1.0.upf,N_ONCV_LDA-1.0.upf} "$DST"/
cp -n "$QE"/EPW/examples/lif_hdf5/pseudos/{Li.upf,F.upf} "$DST"/
cp -n "$QE"/pseudo/{B-PBE.upf,N-PBE.upf,S-PBE.upf,Mo-PBE.upf,Si_r.upf,Fe.pz-n-nc.UPF,Au.pz-rrkjus_aewfc.UPF} "$DST"/
# from the PseudoDojo table downloaded on 28 Nov 2026 (~/loupdft_tables), if it is there
DOJO=$HOME/loupdft_tables/pseudodojo_nc_sr04_pbe_standard_upf/files
# (H and Al for the tests; the rest for the stress-test suite, tools/stress_suite.py, and tools/core_tau_reference.py)
for el in H B Al Si C N F Cl Mg O Ga As Ba Ti Fe Ni Pt Li P Re Co Mn Au; do [ -f "$DOJO/$el.upf" ] && cp -n "$DOJO/$el.upf" "$DST"/$el.dojo-sr04-pbe-standard.upf; done
# ... and from the JTH 1.1 PAW table downloaded the same day
JTH=$HOME/loupdft_tables/jth11_paw_pbe_standard_upf/files
for el in Si Fe Ni O Pt Li Co Mn P Au; do [ -f "$JTH/$el.upf" ] && cp -n "$JTH/$el.upf" "$DST"/$el.jth11-paw-pbe-standard.upf; done
# ... and the GIPAW norm-conserving set of QE-GIPAW's NMR tests (converted to UPF v2 in ~/loupdft_tables, 10 Dec 2026)
GIPAW=$HOME/loupdft_tables/gipaw_nc_tm
for el in Si O C H; do [ -f "$GIPAW/$el.pbe-tm-gipaw.UPF2" ] && cp -n "$GIPAW/$el.pbe-tm-gipaw.UPF2" "$DST"/; done
# (and its ultrasoft oxygen, for the ultrasoft NMR tests)
[ -f "$GIPAW/O.pbe-rrkjus-gipaw-dc.UPF2" ] && cp -n "$GIPAW/O.pbe-rrkjus-gipaw-dc.UPF2" "$DST"/
# (and the PAW pair of its tests/NMR/PAW, for the PAW NMR tests)
for el in Si O; do [ -f "$HOME/qe-gipaw-7.5/pseudo/$el.GGA-PBESOL-paw.UPF" ] && cp -n "$HOME/qe-gipaw-7.5/pseudo/$el.GGA-PBESOL-paw.UPF" "$DST"/; done
ls -la "$DST"
