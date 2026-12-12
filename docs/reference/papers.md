# Literature & Method Citations

LoupDFT implements published electronic-structure methods across periodic plane-wave DFT, Gaussian-basis quantum chemistry, NMR shielding, and fifth-rung correlation. This page collects the primary references cited in `PLAN.md`, `plans/tenxc-v3.md`, `src/`, and `loupdft/`.

---

## Plane-Wave Kohn-Sham DFT & Exchange-Correlation

| Method / Component | Primary Citation(s) |
| --- | --- |
| Kohn-Sham density functional theory | P. Hohenberg & W. Kohn, *Phys. Rev.* **136**, B864 (1964); W. Kohn & L. J. Sham, *Phys. Rev.* **140**, A1133 (1965). |
| Monkhorst-Pack Brillouin-zone sampling | H. J. Monkhorst & J. D. Pack, *Phys. Rev. B* **13**, 5188 (1976). |
| Ewald lattice summation | P. P. Ewald, *Ann. Phys.* **369**, 253 (1921). |
| Self-consistent slab dipole correction (`dipole_correction`, `dipole_eamp`) | J. Neugebauer & M. Scheffler, *Phys. Rev. B* **46**, 16067 (1992); L. Bengtsson, *Phys. Rev. B* **59**, 12301 (1999). |
| 2D Coulomb truncation & Parry 2D Ewald (`coulomb_truncation="2d"`) | T. Sohier, M. Calandra & F. Mauri, *Phys. Rev. B* **96**, 075448 (2017); D. E. Parry, *Surf. Sci.* **49**, 433 (1975); *Surf. Sci.* **54**, 195 (1976). |
| PZ81 LDA correlation (`lda_pz`) | J. P. Perdew & A. Zunger, *Phys. Rev. B* **23**, 5048 (1981). |
| PW92 LDA correlation (`lda_pw`, `lda_pw_qe`, RPA Table I) | J. P. Perdew & Y. Wang, *Phys. Rev. B* **45**, 13244 (1992). |
| PBE GGA (`pbe`, `pbe_qe`) | J. P. Perdew, K. Burke & M. Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996); erratum **78**, 1396 (1997). |
| r²SCAN meta-GGA (`r2scan`) | J. W. Furness, A. D. Kaplan, J. Ning, J. P. Perdew & J. Sun, *J. Phys. Chem. Lett.* **11**, 8208 (2020). |
| Meta-GGA PAW/US $\alpha < 0$ regularization context | J. Sun, M. Marsman, G. I. Csonka, A. Ruzsinszky, P. Hao, Y.-S. Kim, G. Kresse & J. P. Perdew, *Phys. Rev. B* **84**, 035117 (2011). |
| DFT-D3(BJ) dispersion (`loupdft.dispersion`) | S. Grimme, J. Antony, S. Ehrlich & H. Krieg, *J. Chem. Phys.* **132**, 154104 (2010); S. Grimme, S. Ehrlich & L. Goerigk, *J. Comput. Chem.* **32**, 1456 (2011). |

---

## Pseudopotentials, PAW, DFT+U & Verification Protocols

| Method / Component | Primary Citation(s) |
| --- | --- |
| Optimized norm-conserving Vanderbilt (ONCV) & PseudoDojo | D. R. Hamann, *Phys. Rev. B* **88**, 085117 (2013); M. J. van Setten et al., *Comput. Phys. Commun.* **226**, 39 (2018). |
| Ultrasoft pseudopotentials (USPP) | D. Vanderbilt, *Phys. Rev. B* **41**, 7892 (1990). |
| Projector augmented-wave (PAW) method | P. E. Blöchl, *Phys. Rev. B* **50**, 17953 (1994); G. Kresse & D. Joubert, *Phys. Rev. B* **59**, 1758 (1999). |
| Real-space projector mask construction (`rs_projectors`) | R. D. King-Smith, M. C. Payne & J. S. Lin, *Phys. Rev. B* **44**, 13063 (1991). |
| Rotationally invariant DFT+U (`hubbard_u`) | S. L. Dudarev, G. A. Botton, S. Y. Savrasov, C. J. Humphreys & A. P. Sutton, *Phys. Rev. B* **57**, 1505 (1998). |
| Löwdin-orthogonalized Hubbard projectors (`ortho-atomic`) | I. Timrov, N. Marzari & M. Cococcioni, *Phys. Rev. B* **102**, 235159 (2020) (Quantum ESPRESSO `HUBBARD {ortho-atomic}` convention). |
| All-electron verification protocol (`tools/acwf.py`) | E. Bosoni et al., *Nat. Rev. Phys.* **6**, 45 (2024). |

---

## Eigensolvers, Mixing, Direct Minimization, XL-BOMD & Numerics

| Method / Component | Primary Citation(s) |
| --- | --- |
| Three-block LOBPCG eigensolver (`lobpcg`) | A. V. Knyazev, *SIAM J. Sci. Comput.* **23**, 517 (2001). |
| Block Davidson eigensolver (`davidson`) | E. R. Davidson, *J. Comput. Phys.* **17**, 87 (1975). |
| Chebyshev-filtered subspace iteration (`chefsi`) | Y. Zhou, Y. Saad, M. L. Tiago & J. R. Chelikowsky, *J. Comput. Phys.* **219**, 172 (2006). |
| RMM-DIIS (`restart_xl_rmm`) | D. M. Wood & A. Zunger, *J. Phys. A* **18**, 1343 (1985); G. Kresse & J. Furthmüller, *Phys. Rev. B* **54**, 11169 (1996). |
| Anderson / Pulay DIIS mixing | D. G. Anderson, *J. Assoc. Comput. Mach.* **12**, 547 (1965); P. Pulay, *Chem. Phys. Lett.* **73**, 393 (1980). |
| Kerker & Resta dielectric / LDOS preconditioning | G. P. Kerker, *Phys. Rev. B* **23**, 3082 (1981); R. Resta, *Phys. Rev. B* **16**, 2717 (1977); M. F. Herbst & A. Levitt, *J. Phys.: Condens. Matter* **33**, 085503 (2021). |
| Smearing schemes (Methfessel-Paxton, cold smearing) | M. Methfessel & A. T. Paxton, *Phys. Rev. B* **40**, 3616 (1989); N. Marzari, D. Vanderbilt, A. De Vita & M. C. Payne, *Phys. Rev. Lett.* **82**, 3296 (1999). |
| Ensemble direct minimization (`direct_min`) | C. Freysoldt, S. Boeck & J. Neugebauer, *Phys. Rev. B* **79**, 241103 (2009). |
| Dissipative XL-BOMD (`restart_xl`) | A. M. N. Niklasson, P. Steneteg, A. Odell, N. Bock, M. Challacombe, C. J. Tymczak, E. Holmström, G. Zheng & V. Weber, *J. Chem. Phys.* **130**, 214109 (2009). |
| Ozaki-I FP64 GEMM via INT8 tensor cores (`src/numerics/ozaki.cu`) | K. Ozaki, T. Ogita, S. Oishi & S. M. Rump, *Numer. Algorithms* **59**, 95 (2012); H. Ootomo, K. Ozaki & R. Yokota, *Int. J. High Perform. Comput. Appl.* **38**, 297 (2024). |
| SCDM localization diagnostic (`tools/localise.py`) | A. Damle, L. Lin & L. Ying, *J. Chem. Theory Comput.* **11**, 1463 (2015). |

---

## Molecular GTO Engine, Density Fitting, COSX, LDF & Gradients

| Method / Component | Primary Citation(s) |
| --- | --- |
| Rys quadrature for Gaussian Coulomb integrals | J. Rys, M. Dupuis & H. F. King, *J. Chem. Phys.* **65**, 111 (1976); T. Helgaker, P. Jørgensen & J. Olsen, *Molecular Electronic-Structure Theory*, Ch. 9 (Wiley, 2000). |
| Range-separated Rys quadrature ($\mathrm{erf}$/$\mathrm{erfc}$) | P. M. W. Gill & R. D. Adamson, *Chem. Phys. Lett.* **261**, 105 (1996); R. Ahlrichs, *Phys. Chem. Chem. Phys.* **8**, 3072 (2006). |
| Density fitting / resolution of the identity (DF / RI-JK) & gradients | B. I. Dunlap, J. W. D. Connolly & J. R. Sabin, *J. Chem. Phys.* **71**, 3396 (1979); O. Vahtras, J. Almlöf & M. W. Feyereisen, *Chem. Phys. Lett.* **213**, 514 (1993); F. Weigend, M. Häser, H. Patzelt & R. Ahlrichs, *Chem. Phys. Lett.* **294**, 143 (1998); F. Weigend, *Phys. Chem. Chem. Phys.* **4**, 4285 (2002). |
| Local density fitting / PARI-K (`fit_method="local"`) | P. Merlot, T. Kjærgaard, T. Helgaker, R. Lindh, F. Aquilante, S. Reine & T. B. Pedersen, *J. Comput. Chem.* **34**, 1486 (2013); S. Manzer, E. Epifanovsky & M. Head-Gordon, *J. Chem. Theory Comput.* **11**, 518 (2015); L. N. Wirz, S. S. Reine & T. B. Pedersen, *J. Chem. Theory Comput.* **13**, 4897 (2017). |
| Seminumerical exchange (`COSX / sn-K`) | F. Neese, F. Wennmohs, A. Hansen & U. Becker, *Chem. Phys.* **356**, 98 (2009); R. Izsák & F. Neese, *J. Chem. Phys.* **135**, 144105 (2011); H. Laqua, T. H. Thompson, J. Kussmann & C. Ochsenfeld, *J. Chem. Theory Comput.* **16**, 2046 (2020); B. Helmich-Paris, B. de Souza, F. Neese & R. Izsák, *J. Chem. Phys.* **155**, 104109 (2021). |
| Cholesky-localized occupied orbitals (`k_local`) | F. Aquilante, T. B. Pedersen, A. Sánchez de Merás & H. Koch, *J. Chem. Phys.* **125**, 174101 (2006). |
| Molecular quadrature grids & XC nuclear gradients | A. D. Becke, *J. Chem. Phys.* **88**, 2547 (1988); O. Treutler & R. Ahlrichs, *J. Chem. Phys.* **102**, 346 (1995); B. G. Johnson, P. M. W. Gill & J. A. Pople, *J. Chem. Phys.* **98**, 5612 (1993). |
| Basis sets (`def2-TZVP`, `def2-TZVPPD`, `pcSseg-2`) | F. Weigend & R. Ahlrichs, *Phys. Chem. Chem. Phys.* **7**, 3297 (2005); F. Jensen, *J. Chem. Theory Comput.* **11**, 132 (2015). |
| $\omega$B97M-D3BJ molecular wrapper (`loupdft.native_molecular`) | N. Mardirossian & M. Head-Gordon, *J. Chem. Phys.* **144**, 214110 (2016). |

---

## NMR Chemical Shielding (GIPAW & GIAO)

| Method / Component | Primary Citation(s) |
| --- | --- |
| Norm-conserving crystal GIPAW (`System.nmr`) | C. J. Pickard & F. Mauri, *Phys. Rev. B* **63**, 245101 (2001). |
| Ultrasoft & PAW GIPAW (`System.nmr`) | J. R. Yates, C. J. Pickard & F. Mauri, *Phys. Rev. B* **76**, 024401 (2007); M. d'Avezac, N. Marzari & F. Mauri, *Phys. Rev. B* **76**, 165122 (2007). Open restatements used for verification: L. A. Truflandier et al., *arXiv:cond-mat/0703553* (2007); G. A. de Wijs et al., *arXiv:1609.03770* (2016); T. Speelman et al., *arXiv:2504.17380* (2025). |
| Molecular GIAO / London-orbital NMR (`loupdft.molecular_nmr`) | F. London, *J. Phys. Radium* **8**, 397 (1937); R. Ditchfield, *Mol. Phys.* **27**, 789 (1974); K. Wolinski, J. F. Hinton & P. Pulay, *J. Am. Chem. Soc.* **112**, 8251 (1990). |

---

## TenXC Range-Separated Hybrid & Fifth-Rung Correlation

| Method / Component | Primary Citation(s) |
| --- | --- |
| Short-range UEG & semilocal exchange (`sr-LDA`, `ITYH`, `CHG`, `HJS`) | P. M. W. Gill, R. D. Adamson & J. A. Pople, *Mol. Phys.* **88**, 1005 (1996); J. Toulouse, F. Colonna & A. Savin, *Phys. Rev. A* **70**, 062505 (2004); H. Iikura, T. Tsuneda, T. Yanai & K. Hirao, *J. Chem. Phys.* **115**, 3540 (2001); J.-D. Chai & M. Head-Gordon, *J. Chem. Phys.* **128**, 084106 (2008); T. M. Henderson, B. G. Janesko & G. E. Scuseria, *J. Chem. Phys.* **128**, 194105 (2008). |
| Complementary short-range dRPA / PBE correlation | E. Goll, H.-J. Werner & H. Stoll, *Phys. Chem. Chem. Phys.* **7**, 3917 (2005); J. Toulouse, I. C. Gerber, G. Jansen, A. Savin & J. G. Ángyán, *Phys. Rev. Lett.* **102**, 096404 (2009); W. Zhu, J. Toulouse, A. Savin & J. G. Ángyán, *J. Chem. Phys.* **132**, 244108 (2010). |
| RI-dRPA via Sylvester determinant | H. Eshuis, J. Yarkony & F. Furche, *J. Chem. Phys.* **132**, 234114 (2010). |
| Renormalized single excitations (`rSE`) | X. Ren, A. Tkatchenko, P. Rinke & M. Scheffler, *Phys. Rev. Lett.* **106**, 153003 (2011); X. Ren, P. Rinke, G. E. Scuseria & M. Scheffler, *Phys. Rev. B* **88**, 035120 (2013). |
| Exchange-ring corrections (`AC-SOSEX`, `AXK`) | G. Jansen, R.-F. Liu & J. G. Ángyán, *J. Chem. Phys.* **133**, 174106 (2010); J. E. Bates & F. Furche, *J. Chem. Phys.* **139**, 171103 (2013). |
| Scaled opposite-spin MP2 & $\kappa$-regularization | Y. Jung, R. C. Lochan, A. D. Dutoi & M. Head-Gordon, *J. Chem. Phys.* **121**, 9793 (2004); J. Lee & M. Head-Gordon, *J. Chem. Theory Comput.* **14**, 5203 (2018). |
| Active-spectrum elliptic & spectral quadratures | G. H. Golub & J. H. Welsch, *Math. Comp.* **23**, 221 (1969); NIST Digital Library of Mathematical Functions (DLMF), §§19.12, 22.4, 22.13. |
| Uniform-gas Lindhard response & local-hybrid gauge diagnostics | J. Lindhard, *K. Dan. Vidensk. Selsk. Mat. Fys. Medd.* **28**, 8 (1954); J. Jaramillo, G. E. Scuseria & M. Ernzerhof, *J. Chem. Phys.* **118**, 1068 (2003). |
| Counterpoise & benchmark sets (`GMTKN55`, `S66`) | S. F. Boys & F. Bernardi, *Mol. Phys.* **19**, 553 (1970); J. Řezáč, K. E. Riley & P. Hobza, *J. Chem. Theory Comput.* **7**, 2427 (2011); L. Goerigk, A. Hansen, C. Bauer, S. Ehrlich, A. Najibi & S. Grimme, *Phys. Chem. Chem. Phys.* **19**, 32184 (2017). |
