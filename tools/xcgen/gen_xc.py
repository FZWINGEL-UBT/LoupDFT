#!/usr/bin/env python3
"""Generate the fused exchange-correlation kernels (src/operators/xc_generated.hpp) with SymPy.

Each functional is written once as an energy density per volume; SymPy differentiates it, eliminates
common subexpressions and prints straight-line C++ that runs on host and device. Spin-polarised exchange
uses the spin-scaling relation in a hand-written wrapper (src/operators/xc_functional.hpp), so exchange
kernels here take the spin-unpolarised arguments. Every correlation kernel is generated twice: for two spin
densities, and (suffix _u) at zero polarisation with the arguments of the total density, where the terms in
zeta vanish before the common subexpressions are sought (calculations with nspin = 1 use these).

    python tools/xcgen/gen_xc.py            # rewrites src/operators/xc_generated.hpp

The kernels are templates over the real type R (double everywhere but the PAW one-centre terms of the
single-precision SCF steps, PawXcDevice): every literal is printed as R(...), so the double instances are
the arithmetic of plain double code and the float ones have no double operation.

Definitions and constants follow Libxc 7 (lda_x, lda_c_pw / pw_mod, lda_c_pz, gga_x_pbe, gga_c_pbe,
mgga_x_r2scan, mgga_c_r2scan).
"""

from __future__ import annotations

import re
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
# Quantum ESPRESSO's spin-polarised PBE correlation (XClib pbec_spin, 7.5 and 7.6) rounds gamma to 0.031091;
# its unpolarised pbec has the exact value. "pbeqe" follows both: the general kernel (used at nspin = 2, also
# at zero polarisation) the rounded gamma, the unpolarised one (nspin = 1) the exact. The two differ by 1e-5
# of the gradient correction: 7e-7 Ha per atom in ferromagnetic bcc Fe, 8e-6 Ha in a PAW Fe2 cell.
GAMMA_QE_SPIN = F("0.031091")
KAPPA_PBE = F("0.804")
MU_PBE = BETA_PBE * pi ** 2 / 3


def fx_pbe(s2):
    return 1 + KAPPA_PBE - KAPPA_PBE / (1 + MU_PBE * s2 / KAPPA_PBE)


def phi_of(z):
    return ((1 + z) ** R(2, 3) + (1 - z) ** R(2, 3)) / 2


def h_pbe(rho, z, sigma, ec_unif, gamma=GAMMA_PBE):
    phi = phi_of(z)
    ks2 = 4 * kf(rho) / pi
    t2 = sigma / (4 * phi ** 2 * ks2 * rho ** 2)
    bg = BETA_PBE / gamma
    A = bg / (sp.exp(-ec_unif / (gamma * phi ** 3)) - 1)
    return gamma * phi ** 3 * sp.log(1 + bg * t2 * (1 + A * t2) / (1 + A * t2 + A ** 2 * t2 ** 2))


# ----------------------------------------------------------------------------------------------
# r2SCAN (Furness, Kaplan, Ning, Perdew, Sun, J. Phys. Chem. Lett. 11, 8208 (2020)), as in Libxc's
# mgga_x_r2scan and mgga_c_r2scan. The iso-orbital indicator
#   alpha_bar = (tau - tau_W) / (tau_unif d_s(zeta) + eta tau_W)
# enters through a switching function made of three pieces (alpha_bar < 0, 0 <= alpha_bar <= 2.5,
# alpha_bar > 2.5); each piece is generated as its own kernel and chosen at run time.
# ----------------------------------------------------------------------------------------------

R2_ETA = F("0.001")
R2_DP2 = F("0.361")
R2_BRANCHES = ("neg", "mid", "pos")
R2X = dict(c1=F("0.667"), c2=F("0.8"), d=F("1.24"), k0=F("0.174"), k1=F("0.065"), a1=F("4.9479"),
           poly=[F("1"), F("-0.667"), F("-0.4445555"), F("-0.663086601049"), F("1.451297044490"),
                 F("-0.887998041597"), F("0.234528941479"), F("-0.023185843322")])
R2C = dict(c1=F("0.64"), c2=F("1.5"), d=F("0.7"),
           poly=[F("1"), F("-0.64"), F("-0.4352"), F("-1.535685604549"), F("3.061560252175"),
                 F("-1.915710236206"), F("0.516884468372"), F("-0.051848879792")])
SCAN_B1C, SCAN_B2C, SCAN_B3C = F("0.0285764"), F("0.0889"), F("0.125541")
SCAN_CHI_INF = F("0.12802585262625815")
SCAN_G = F("2.363")


def tau_unif(rho):
    return R(3, 10) * (3 * pi ** 2) ** R(2, 3) * rho ** R(5, 3)


def r2_switch(a, par, branch):
    """The switching function f(alpha_bar) on one of its three pieces."""
    if branch == "neg":
        return sp.exp(-par["c1"] * a / (1 - a))
    if branch == "mid":
        return sum(c * a ** i for i, c in enumerate(par["poly"]))
    return -par["d"] * sp.exp(par["c2"] / (1 - a))


def r2_dpoly(par):
    """Slope sum of the polynomial piece at alpha_bar = 1 (Delta f_2 of the paper)."""
    return sum(i * c for i, c in enumerate(par["poly"]))


def ex_r2scan(rho, sigma, tau, branch):
    """r2SCAN exchange energy density per volume, unpolarised form."""
    p = sigma / (4 * kf(rho) ** 2 * rho ** 2)
    tw = sigma / (8 * rho)
    alpha = (tau - tw) / (tau_unif(rho) + R2_ETA * tw)
    h0 = 1 + R2X["k0"]
    c2 = -r2_dpoly(R2X) * (1 - h0)
    ceta = R(20, 27) + R2_ETA * R(5, 3)
    x = (ceta * c2 * sp.exp(-p ** 2 / R2_DP2 ** 4) + R(10, 81)) * p
    h1 = 1 + R2X["k1"] - R2X["k1"] / (1 + x / R2X["k1"])
    gx = 1 - sp.exp(-R2X["a1"] / p ** R(1, 4))
    return ex_lda(rho) * (h1 + r2_switch(alpha, R2X, branch) * (h0 - h1)) * gx


def scan_eclda0(rs):
    return -SCAN_B1C / (1 + SCAN_B2C * sp.sqrt(rs) + SCAN_B3C * rs)


def scan_gc(z):
    dx = ((1 + z) ** R(4, 3) + (1 - z) ** R(4, 3)) / 2
    return (1 - SCAN_G * (dx - 1)) * (1 - z ** 12)


def ec_r2scan(ra, rb, sigma, tau, branch):
    """r2SCAN correlation energy density per volume.

    Constants as in Libxc 7, found by comparing energies (28 Nov 2026): the modified Perdew-Wang 1992
    parametrisation, gamma = (1 - ln 2) / pi^2 and PBE's beta(0) = 0.06672455060314922. With the paper's
    rounded 0.066725 the energy differs from Libxc's by up to 3e-6 relative; with these it agrees to 1e-14.
    """
    rt = ra + rb
    z = (ra - rb) / rt
    rs = rs_of(rt)
    phi = phi_of(z)
    ds = ((1 + z) ** R(5, 3) + (1 - z) ** R(5, 3)) / 2
    p = sigma / (4 * kf(rt) ** 2 * rt ** 2)
    tw = sigma / (8 * rt)
    alpha = (tau - tw) / (tau_unif(rt) * ds + R2_ETA * tw)
    # single-orbital limit
    w0 = sp.exp(-scan_eclda0(rs) / SCAN_B1C) - 1
    ginf = (1 + 4 * SCAN_CHI_INF * p) ** R(-1, 4)
    e0 = (scan_eclda0(rs) + SCAN_B1C * sp.log(1 + w0 * (1 - ginf))) * scan_gc(z)
    # slowly varying limit
    ec1 = ec_pw(rs, z, PW_MOD)
    w1 = sp.exp(-ec1 / (GAMMA_PBE * phi ** 3)) - 1
    beta = BETA_PBE * (1 + F("0.1") * rs) / (1 + F("0.1778") * rs)
    a = beta / (GAMMA_PBE * w1)
    t2 = sigma / (4 * phi ** 2 * (4 * kf(rt) / pi) * rt ** 2)
    # the correction that restores the second-order gradient expansion
    rs_, z_ = sp.symbols("rs_ z_", real=True)
    lsda0 = scan_eclda0(rs_) * scan_gc(z_)
    lsda1 = ec_pw(rs_, z_, PW_MOD)
    back = {rs_: rs, z_: z}
    d_rs = (sp.diff(lsda0, rs_) - sp.diff(lsda1, rs_)).subs(back)
    dy = (r2_dpoly(R2C) / (27 * GAMMA_PBE * ds * phi ** 3 * w1)
          * (20 * rs * d_rs - 45 * R2_ETA * (lsda0 - lsda1).subs(back)) * p * sp.exp(-p ** 2 / R2_DP2 ** 4))
    g = (1 + 4 * (a * t2 - dy)) ** R(-1, 4)
    e1 = ec1 + GAMMA_PBE * phi ** 3 * sp.log(1 + w1 * (1 - g))
    return rt * (e1 + r2_switch(alpha, R2C, branch) * (e0 - e1))


# ----------------------------------------------------------------------------------------------
# code emission
# ----------------------------------------------------------------------------------------------

class Printer(C99CodePrinter):
    """Prints only floating-point arithmetic (emit then types the literals). A math call with an integer
    argument (sqrt(3), pow(6, x)) resolves to a host-only library overload, which is undefined behaviour in
    device code."""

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


LITERAL = re.compile(r"(?<![\w.])(\d+\.\d*(?:[eE][-+]?\d+)?)")


def typed(code):
    """Every floating-point literal of printed code as R(literal)."""
    return LITERAL.sub(r"R(\1)", code)


def emit(name, args, expr, doc):
    """C++ function template (real type R) computing expr and its first derivatives with respect to args."""
    exprs = [expr] + [sp.diff(expr, a) for a in args]
    repl, red = sp.cse(exprs, symbols=sp.numbered_symbols("t"), optimizations="basic")
    pr = Printer()
    outs = ["e"] + [f"d_{a}" for a in args]
    sig = ", ".join(f"R {a}" for a in args) + ", " + ", ".join(f"R& {o}" for o in outs)
    lines = [f"// {doc}", "template <class R>", f"LDFT_HD inline void {name}({sig}) {{"]
    for s, e in repl:
        lines.append(f"  const R {s} = {typed(pr.doprint(fold(e)))};")
    for o, e in zip(outs, red):
        lines.append(f"  {o} = {typed(pr.doprint(fold(e)))};")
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
    for tag, par, gam in (("pbe", PW_MOD, GAMMA_PBE), ("pbeqe", PW_QE, GAMMA_QE_SPIN)):
        ecu = ec_pw(rs, z, par)
        parts.append(emit(f"xcg_gga_c_{tag}", [ra, rb, sigma], rt * (ecu + h_pbe(rt, z, sigma, ecu, gam)),
                          f"PBE correlation ({tag}): e(rho_up, rho_dn, sigma = |grad rho_total|^2) per volume"))

    tau = sp.symbols("tau", positive=True)
    for br in R2_BRANCHES:
        parts.append(emit(f"xcg_mgga_x_r2scan_{br}", [rho, sigma, tau], ex_r2scan(rho, sigma, tau, br),
                          f"r2SCAN exchange, unpolarised form, switching piece '{br}': e(rho, sigma, tau) per volume"))
    for br in R2_BRANCHES:
        parts.append(emit(f"xcg_mgga_c_r2scan_{br}", [ra, rb, sigma, tau], ec_r2scan(ra, rb, sigma, tau, br),
                          f"r2SCAN correlation, switching piece '{br}': e(rho_up, rho_dn, sigma, tau) per volume"))

    # ---- zero polarisation: arguments of the total density ----
    rsu, zero = rs_of(rho), sp.Integer(0)
    for tag, par in (("pw", PW_MOD), ("pwqe", PW_QE)):
        parts.append(emit(f"xcg_lda_c_{tag}_u", [rho], rho * ec_pw(rsu, zero, par),
                          f"Perdew-Wang 1992 correlation ({tag}), unpolarised: e(rho) per volume"))
    for tag, high in (("hi", True), ("lo", False)):
        parts.append(emit(f"xcg_lda_c_pz_{tag}_u", [rho], rho * ec_pz(rsu, zero, high),
                          f"Perdew-Zunger 1981 correlation, unpolarised, branch rs {'>= 1' if high else '< 1'}"))
    for tag, par in (("pbe", PW_MOD), ("pbeqe", PW_QE)):
        ecu = ec_pw(rsu, zero, par)
        parts.append(emit(f"xcg_gga_c_{tag}_u", [rho, sigma], rho * (ecu + h_pbe(rho, zero, sigma, ecu)),
                          f"PBE correlation ({tag}), unpolarised: e(rho, sigma = |grad rho|^2) per volume"))
    for br in R2_BRANCHES:
        parts.append(emit(f"xcg_mgga_c_r2scan_{br}_u", [rho, sigma, tau], ec_r2scan(rho / 2, rho / 2, sigma, tau, br),
                          f"r2SCAN correlation, unpolarised, switching piece '{br}': e(rho, sigma, tau) per volume"))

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
