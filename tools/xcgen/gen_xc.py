#!/usr/bin/env python3
"""Generate the fused exchange-correlation kernels (src/operators/xc_generated.hpp) with SymPy.

Each functional is written once as an energy density per volume; SymPy differentiates it, eliminates
common subexpressions and prints straight-line C++ that runs on host and device. Spin-polarised exchange
uses the spin-scaling relation in a hand-written wrapper (src/operators/xc_functional.hpp), so exchange
kernels here take the spin-unpolarised arguments.

    python tools/xcgen/gen_xc.py            # rewrites src/operators/xc_generated.hpp

Definitions and constants follow Libxc 7 (lda_x, lda_c_pw / pw_mod, lda_c_pz, gga_x_pbe, gga_c_pbe,
mgga_x_r2scan, mgga_c_r2scan).
"""

from __future__ import annotations

import sys
from pathlib import Path

import sympy as sp
from sympy.printing.c import C99CodePrinter

OUT = Path(__file__).resolve().parents[2] / "src" / "operators" / "xc_generated.hpp"

pi = sp.pi
R = sp.Rational
F = lambda s: sp.Float(s, 20)


# ----------------------------------------------------------------------------------------------
# building blocks
# ----------------------------------------------------------------------------------------------

def ex_lda(rho):
    """Exchange energy density per volume of the unpolarised uniform gas."""
    return -R(3, 4) * (3 / pi) ** R(1, 3) * rho ** R(4, 3)


def kf(rho):
    return (3 * pi ** 2 * rho) ** R(1, 3)


def rs_of(rho):
    return (3 / (4 * pi * rho)) ** R(1, 3)


def pw_g(rs, A, a1, b1, b2, b3, b4):
    return -2 * A * (1 + a1 * rs) * sp.log(1 + 1 / (2 * A * (b1 * sp.sqrt(rs) + b2 * rs + b3 * rs ** R(3, 2) + b4 * rs ** 2)))


PW_MOD = dict(
    p0=(F("0.0310907"), F("0.21370"), F("7.5957"), F("3.5876"), F("1.6382"), F("0.49294")),
    p1=(F("0.01554535"), F("0.20548"), F("14.1189"), F("6.1977"), F("3.3662"), F("0.62517")),
    pa=(F("0.0168869"), F("0.11125"), F("10.357"), F("3.6231"), F("0.88026"), F("0.49671")),
    fz0=F("1.709920934161365617563962776245"),
)
# Quantum ESPRESSO 7.5 (XClib, routines pw and pw_spin) uses the amplitudes as printed in the 1992 paper
# and the rounded f''(0); this is Libxc's lda_c_pw rather than pw_mod.
PW_QE = dict(
    p0=(F("0.031091"), F("0.21370"), F("7.5957"), F("3.5876"), F("1.6382"), F("0.49294")),
    p1=(F("0.015545"), F("0.20548"), F("14.1189"), F("6.1977"), F("3.3662"), F("0.62517")),
    pa=(F("0.016887"), F("0.11125"), F("10.357"), F("3.6231"), F("0.88026"), F("0.49671")),
    fz0=F("1.709921"),
)


def fzeta(z):
    return ((1 + z) ** R(4, 3) + (1 - z) ** R(4, 3) - 2) / (2 ** R(4, 3) - 2)


def ec_pw(rs, z, par):
    e0 = pw_g(rs, *par["p0"])
    e1 = pw_g(rs, *par["p1"])
    ma = pw_g(rs, *par["pa"])  # equals -alpha_c
    f = fzeta(z)
    return e0 - ma * f / par["fz0"] * (1 - z ** 4) + (e1 - e0) * f * z ** 4


def ec_pz(rs, z, high):
    """Perdew-Zunger 1981. high: the rs >= 1 branch."""
    def branch(g, b1, b2, a, b, c, d):
        if high:
            return g / (1 + b1 * sp.sqrt(rs) + b2 * rs)
        return a * sp.log(rs) + b + c * rs * sp.log(rs) + d * rs
    eu = branch(F("-0.1423"), F("1.0529"), F("0.3334"), F("0.0311"), F("-0.048"), F("0.0020"), F("-0.0116"))
    ep = branch(F("-0.0843"), F("1.3981"), F("0.2611"), F("0.01555"), F("-0.0269"), F("0.0007"), F("-0.0048"))
    return eu + fzeta(z) * (ep - eu)


BETA_PBE = F("0.06672455060314922")
GAMMA_PBE = (1 - sp.log(2)) / pi ** 2
KAPPA_PBE = F("0.804")
MU_PBE = BETA_PBE * pi ** 2 / 3


def fx_pbe(s2):
    return 1 + KAPPA_PBE - KAPPA_PBE / (1 + MU_PBE * s2 / KAPPA_PBE)


def phi_of(z):
    return ((1 + z) ** R(2, 3) + (1 - z) ** R(2, 3)) / 2


def h_pbe(rho, z, sigma, ec_unif):
    phi = phi_of(z)
    ks2 = 4 * kf(rho) / pi
    t2 = sigma / (4 * phi ** 2 * ks2 * rho ** 2)
    bg = BETA_PBE / GAMMA_PBE
    A = bg / (sp.exp(-ec_unif / (GAMMA_PBE * phi ** 3)) - 1)
    return GAMMA_PBE * phi ** 3 * sp.log(1 + bg * t2 * (1 + A * t2) / (1 + A * t2 + A ** 2 * t2 ** 2))


# ----------------------------------------------------------------------------------------------
# code emission
# ----------------------------------------------------------------------------------------------

class Printer(C99CodePrinter):
    """Prints only double-typed arithmetic. A math call with an integer argument (sqrt(3), pow(6, x))
    resolves to a host-only library overload, which is undefined behaviour in device code."""

    def _print_Integer(self, expr):
        return f"{int(expr)}.0"

    def _print_Pow(self, expr):
        b, e = expr.base, expr.exp
        if e.is_Integer and 1 <= abs(int(e)) <= 4:
            bs = self._print(b)
            if not (b.is_Symbol or (b.is_Number and b >= 0)):
                bs = f"({bs})"
            # the product is parenthesised: SymPy's Mul printer places it in a denominator unwrapped
            prod = "(" + "*".join([bs] * abs(int(e))) + ")"
            return prod if e > 0 else f"(1.0/{prod})"
        return super()._print_Pow(expr)


def fold(expr):
    """Replace every constant subexpression (pi, cbrt(3), ...) by its value to 30 digits."""
    return expr.replace(lambda x: x.is_number and not x.is_Number, lambda x: sp.Float(x.evalf(34), 30))


def emit(name, args, expr, doc):
    """C++ function computing expr and its first derivatives with respect to args."""
    exprs = [expr] + [sp.diff(expr, a) for a in args]
    repl, red = sp.cse(exprs, symbols=sp.numbered_symbols("t"), optimizations="basic")
    pr = Printer()
    outs = ["e"] + [f"d_{a}" for a in args]
    sig = ", ".join(f"double {a}" for a in args) + ", " + ", ".join(f"double& {o}" for o in outs)
    lines = [f"// {doc}", f"LDFT_HD inline void {name}({sig}) {{"]
    for s, e in repl:
        lines.append(f"  const double {s} = {pr.doprint(fold(e))};")
    for o, e in zip(outs, red):
        lines.append(f"  {o} = {pr.doprint(fold(e))};")
    lines.append("}")
    text = "\n".join(lines) + "\n"
    assert "M_PI" not in text, name
    return text


def main():
    rho, sigma = sp.symbols("rho sigma", positive=True)
    ra, rb = sp.symbols("ra rb", positive=True)
    parts = []

    parts.append(emit("xcg_lda_x", [rho], ex_lda(rho), "LDA exchange, unpolarised form: e(rho) per volume"))
    s2 = sigma / (4 * kf(rho) ** 2 * rho ** 2)
    parts.append(emit("xcg_gga_x_pbe", [rho, sigma], ex_lda(rho) * fx_pbe(s2),
                      "PBE exchange, unpolarised form: e(rho, sigma = |grad rho|^2) per volume"))

    rt = ra + rb
    z = (ra - rb) / rt
    rs = rs_of(rt)
    for tag, par in (("pw", PW_MOD), ("pwqe", PW_QE)):
        parts.append(emit(f"xcg_lda_c_{tag}", [ra, rb], rt * ec_pw(rs, z, par),
                          f"Perdew-Wang 1992 correlation ({tag}): e(rho_up, rho_dn) per volume"))
    for tag, high in (("hi", True), ("lo", False)):
        parts.append(emit(f"xcg_lda_c_pz_{tag}", [ra, rb], rt * ec_pz(rs, z, high),
                          f"Perdew-Zunger 1981 correlation, branch rs {'>= 1' if high else '< 1'}"))
    for tag, par in (("pbe", PW_MOD), ("pbeqe", PW_QE)):
        ecu = ec_pw(rs, z, par)
        parts.append(emit(f"xcg_gga_c_{tag}", [ra, rb, sigma], rt * (ecu + h_pbe(rt, z, sigma, ecu)),
                          f"PBE correlation ({tag}): e(rho_up, rho_dn, sigma = |grad rho_total|^2) per volume"))

    header = """// Generated by tools/xcgen/gen_xc.py -- do not edit. Layer 3 (operators).
// Straight-line exchange-correlation kernels: energy density per volume and first derivatives.
#pragma once
#include <cmath>

#include "core/types.hpp"

namespace ldft {

"""
    OUT.write_text(header + "\n".join(parts) + "\n}  // namespace ldft\n")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    sys.exit(main())
