#!/usr/bin/env python3
"""Generates src/operators/xc_r2scan_generated.hpp: r2SCAN and its first derivatives through shared variables.

gen_xc.py differentiates the functional symbolically and prints the common subexpressions of the energy and
its derivatives. For r2SCAN that gave kernels of a few hundred pow and exp calls, and in vacuum their
derivatives lost digits (weighted errors up to 5e-5 against 75-digit arithmetic). Here the functional is
written once as a graph of elementary operations on its natural variables -- the Fermi wavevector, the
reduced gradient p, the spin scaling functions, the regularised alpha -- with cbrt, sqrt, expm1 and log1p
where differences of nearly equal numbers would otherwise appear, the switching functions in Horner form
with their slopes, and the first derivatives by one reverse sweep through the same graph (sixth external
review, 28 Nov 2026: the point kernel 4.2 to 4.3 times faster, the same vacuum points right to 2e-14).

Three kernels, energy per volume and derivatives with respect to the arguments:
  xcg_r2scan_x(n, g, t)       exchange, unpolarised form: total density n, g = |grad n|^2, tau t
  xcg_r2scan_c_u(n, g, t)     correlation at zero polarisation
  xcg_r2scan_c(n, z, g, t)    correlation, total density and polarisation z

    python tools/xcgen/gen_r2scan.py              # writes the header
    python tools/xcgen/gen_r2scan.py --check      # fails when the header on disk is out of date
    python tools/xcgen/gen_r2scan.py --selftest   # the graph against gen_xc.py's symbolic r2SCAN (SymPy, mpmath)
"""
import functools
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "src" / "operators" / "xc_r2scan_generated.hpp"

# switching functions f(alpha): exp(-c1 alpha / (1 - alpha)) below 0, a polynomial on [0, 2.5],
# -d exp(c2 / (1 - alpha)) above
POLY_X = [1.0, -0.667, -0.4445555, -0.663086601049, 1.451297044490, -0.887998041597, 0.234528941479, -0.023185843322]
POLY_C = [1.0, -0.64, -0.4352, -1.535685604549, 3.061560252175, -1.915710236206, 0.516884468372, -0.051848879792]
SWITCH = {"sx": (POLY_X, 0.667, 0.8, 1.24), "sc": (POLY_C, 0.64, 1.5, 0.7)}


class Graph:
    """Operations in the order they were formed, each once (equal operations share their node)."""

    def __init__(self):
        self.nodes, self.known = [], {}

    def op(self, kind, *values):
        args = tuple(v.name if isinstance(v, Var) else repr(float(v)) for v in values)
        key = (kind, args)
        if key not in self.known:
            v = Var(self, f"v{len(self.nodes)}")
            self.known[key] = v
            self.nodes.append((v.name, kind, args))
        return self.known[key]


class Var:
    def __init__(self, graph, name):
        self.g, self.name = graph, name

    def __add__(self, x):
        return self.g.op("+", self, x)

    __radd__ = __add__

    def __sub__(self, x):
        return self.g.op("-", self, x)

    def __rsub__(self, x):
        return self.g.op("-", x, self)

    def __mul__(self, x):
        return self.g.op("*", self, x)

    __rmul__ = __mul__

    def __truediv__(self, x):
        return self.g.op("/", self, x)

    def __rtruediv__(self, x):
        return self.g.op("/", x, self)

    def __neg__(self):
        return 0 - self


def fn(kind, x):
    return x.g.op(kind, x)


def sq(x):
    return x * x


def fourth_root(x):
    return fn("sqrt", fn("sqrt", x))


def slope_at_one(coeff):
    return sum(i * c for i, c in enumerate(coeff))


def fields(n, g):
    """Fermi wavevector, tau of the uniform gas, von Weizsaecker tau, reduced gradient p = s^2."""
    kf = fn("cbrt", (3 * math.pi ** 2) * n)
    return kf, 0.3 * kf * kf * n, g / (8 * n), g / (4 * sq(kf * n))


def exchange(n, g, t):
    kf, tu, tw, p = fields(n, g)
    alpha = (t - tw) / (tu + 0.001 * tw)
    damp = fn("exp", -sq(p) / (0.361 ** 4))
    x = ((20 / 27 + 0.001 * 5 / 3) * slope_at_one(POLY_X) * 0.174 * damp + 10 / 81) * p
    h = 1 + 0.065 - 0.065 / (1 + x / 0.065)
    gx = -fn("expm1", -4.9479 / fourth_root(p))
    return -0.75 / math.pi * n * kf * (h + fn("sx", alpha) * (1.174 - h)) * gx


def pw92(r, par):
    """Perdew-Wang G(rs) and its derivative with respect to rs."""
    A, a, b1, b2, b3, b4 = par
    u = fn("sqrt", r)
    q = 2 * A * (u * (b1 + b3 * r) + r * (b2 + b4 * r))
    qd = 2 * A * (0.5 * b1 / u + b2 + 1.5 * b3 * u + 2 * b4 * r)
    lg = fn("log1p", 1 / q)
    den = 1 + a * r
    return -2 * A * den * lg, -2 * A * (a * lg - den * qd / (q * (1 + q)))


def correlation(n, z, g, t, polarised):
    kf, tu, tw, p = fields(n, g)
    r = (9 * math.pi / 4) ** (1 / 3) / kf
    ep, epd = pw92(r, (0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294))
    phi = ds = gc = 1.0
    if polarised:
        up, dn = 1 + z, 1 - z
        u, d = fn("cbrt", up), fn("cbrt", dn)
        dx = 0.5 * (up * u + dn * d)
        phi = 0.5 * (u * u + d * d)
        ds = 0.5 * (up * sq(u) + dn * sq(d))
        z4 = sq(sq(z))
        gc = (1 - 2.363 * (dx - 1)) * (1 - z4 * z4 * z4)
        f = (dx - 1) / (2 ** (1 / 3) - 1)
        e1, e1d = pw92(r, (0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517))
        ea, ead = pw92(r, (0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671))
        c1, ca = f * z4, -f / 1.7099209341613656 * (1 - z4)
        ep, epd = ep + c1 * (e1 - ep) + ca * ea, epd + c1 * (e1d - epd) + ca * ead
    alpha = (t - tw) / (tu * ds + 0.001 * tw)
    ld_den = 1 + 0.0889 * fn("sqrt", r) + 0.125541 * r
    lda0 = -0.0285764 / ld_den
    de0 = 0.0285764 * (0.04445 / fn("sqrt", r) + 0.125541) / sq(ld_den)
    w0 = fn("expm1", -lda0 / 0.0285764)
    g0 = 1 / fourth_root(1 + 4 * 0.12802585262625815 * p)
    e0 = gc * (lda0 + 0.0285764 * fn("log1p", w0 * (1 - g0)))
    gamma = (1 - math.log(2)) / math.pi ** 2
    gp = gamma * phi * phi * phi
    w1 = fn("expm1", -ep / gp)
    b = 0.06672455060314922 * (1 + 0.1 * r) / (1 + 0.1778 * r)
    t2 = p * kf * (math.pi / 4) / (phi * phi)
    dy = (slope_at_one(POLY_C) / (27 * gp * ds * w1) * (20 * r * (gc * de0 - epd) - 0.045 * (lda0 * gc - ep)) * p *
          fn("exp", -sq(p) / (0.361 ** 4)))
    gg = 1 / fourth_root(1 + 4 * (b / (gamma * w1) * t2 - dy))
    e1 = ep + gp * fn("log1p", w1 * (1 - gg))
    return n * (e1 + fn("sc", alpha) * (e0 - e1))


def build(args, expression):
    graph = Graph()
    value = expression(*(Var(graph, a) for a in args))
    return graph.nodes, value.name


def body(nodes, value, args, cxx):
    """Statements: the forward sweep, then the reverse sweep of the first derivatives."""
    std = "std::" if cxx else "math."
    const = "  const double " if cxx else "    "
    end = ";" if cxx else ""
    out = []
    for v, kind, a in nodes:
        if kind in SWITCH:
            if cxx:
                out.append(f"  double {v}, slope_{v};")
                out.append(f"  xcg_r2scan_switch_{kind}({a[0]}, {v}, slope_{v});")
            else:
                out.append(f"    {v}, slope_{v} = switch('{kind}', {a[0]})")
        elif len(a) == 2:
            out.append(f"{const}{v} = {a[0]} {kind} {a[1]}{end}")
        else:
            out.append(f"{const}{v} = {std}{kind}({a[0]}){end}")
    out.append(f"  energy = {value};" if cxx else f"    energy = {value}")
    grads = {value: ["1.0"]}
    for v, kind, a in reversed(nodes):
        if v not in grads:
            continue
        d = "d" + v
        out.append(f"{const}{d} = " + " + ".join(grads[v]) + end)
        x = a[0]
        if kind == "+":
            parts = [d, d]
        elif kind == "-":
            parts = [d, "-" + d]
        elif kind == "*":
            parts = [f"{d}*{a[1]}", f"{d}*{x}"]
        elif kind == "/":
            parts = [f"{d}/{a[1]}", f"-{d}*({v}/{a[1]})"]
        elif kind == "sqrt":
            parts = [f"{d}*(0.5/{v})"]
        elif kind == "cbrt":
            parts = [f"{d}/(3.0*{v}*{v})"]
        elif kind == "expm1":
            parts = [f"{d}*({v}+1.0)"]  # expm1(-huge) = -1: the derivative vanishes in the screened tail
        elif kind == "exp":
            parts = [f"{d}*{v}"]
        elif kind == "log1p":
            parts = [f"{d}/(1.0+{x})"]
        else:
            parts = [f"{d}*slope_{v}"]
        for arg, part in zip(a, parts):
            if arg[0].isalpha():  # a variable, not a constant
                grads.setdefault(arg, []).append(part)
    for a in args:
        out.append((f"  d_{a} = " if cxx else f"    d_{a} = ") + " + ".join(grads[a]) + end)
    return out


def emit(name, args, expression, doc):
    nodes, value = build(args, expression)
    sig = [f"double {a}" for a in args] + ["double& energy"] + [f"double& d_{a}" for a in args]
    return "\n".join([f"// {doc}", f"LDFT_HD inline void {name}(" + ", ".join(sig) + ") {"] +
                     body(nodes, value, args, True) + ["}"])


def horner(terms):
    return functools.reduce(lambda s, t: f"({s}*a+({t!r}))", reversed(terms[:-1]), repr(terms[-1]))


def emit_switch(kind):
    coeff, c1, c2, d = SWITCH[kind]
    deriv = [i * c for i, c in enumerate(coeff)][1:]
    return f"""// switching function of the {'exchange' if kind == 'sx' else 'correlation'} and its slope
LDFT_HD inline void xcg_r2scan_switch_{kind}(double a, double& f, double& slope) {{
  if (a < 0 || a > 2.5) {{
    const double u = 1.0 / (1.0 - a);
    if (a < 0) {{
      f = std::exp(-{c1} * a * u);
      slope = -{c1} * f * u * u;
    }} else {{
      f = -{d} * std::exp({c2} * u);
      slope = {c2} * f * u * u;
    }}
  }} else {{
    f = {horner(coeff)};
    slope = {horner(deriv)};
  }}
}}"""


KERNELS = [
    ("xcg_r2scan_x", ["n", "g", "t"], exchange,
     "r2SCAN exchange, unpolarised form: e(n, g = |grad n|^2, tau) per volume"),
    ("xcg_r2scan_c_u", ["n", "g", "t"], lambda n, g, t: correlation(n, 0.0, g, t, False),
     "r2SCAN correlation at zero polarisation: e(n, g, tau) per volume"),
    ("xcg_r2scan_c", ["n", "z", "g", "t"], lambda n, z, g, t: correlation(n, z, g, t, True),
     "r2SCAN correlation: e(n, zeta, g, tau) per volume (g and tau of the total density)"),
]


def text():
    parts = ["// Generated by tools/xcgen/gen_r2scan.py -- do not edit. Layer 3 (operators).",
             "// r2SCAN through shared intermediate variables: the energy per volume by a forward sweep and its first",
             "// derivatives by the reverse sweep through the same operations.",
             "#pragma once",
             "#include <cmath>",
             "",
             '#include "core/types.hpp"',
             "",
             "namespace ldft {",
             "",
             emit_switch("sx"), "", emit_switch("sc"), ""]
    for name, args, expression, doc in KERNELS:
        parts += [emit(name, args, expression, doc), ""]
    parts.append("}  // namespace ldft")
    return "\n".join(parts) + "\n"


def selftest():
    """Energy and derivatives of the graph against the symbolic r2SCAN of gen_xc.py at 40 digits."""
    import random

    import mpmath
    import sympy as sp

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import gen_xc

    def switch(kind, a):
        coeff, c1, c2, d = SWITCH[kind]
        if a < 0 or a > 2.5:
            u = 1.0 / (1.0 - a)
            if a < 0:
                f = math.exp(-c1 * a * u)
                return f, -c1 * f * u * u
            f = -d * math.exp(c2 * u)
            return f, c2 * f * u * u
        return (sum(c * a ** i for i, c in enumerate(coeff)),
                sum(i * c * a ** (i - 1) for i, c in enumerate(coeff) if i))

    def compiled(args, expression):
        nodes, value = build(args, expression)
        src = ["def kernel(" + ", ".join(args) + "):"] + body(nodes, value, args, False)
        src.append("    return energy, [" + ", ".join(f"d_{a}" for a in args) + "]")
        scope = {"math": math, "switch": switch}
        exec("\n".join(src), scope)
        return scope["kernel"]

    mpmath.mp.dps = 40
    rho, sigma, tau, ra, rb = sp.symbols("rho sigma tau ra rb", positive=True)
    sym_x = {br: gen_xc.ex_r2scan(rho, sigma, tau, br) for br in gen_xc.R2_BRANCHES}
    sym_c = {br: gen_xc.ec_r2scan(ra, rb, sigma, tau, br) for br in gen_xc.R2_BRANCHES}
    kx = compiled(["n", "g", "t"], exchange)
    kc0 = compiled(["n", "g", "t"], lambda n, g, t: correlation(n, 0.0, g, t, False))
    kcs = compiled(["n", "z", "g", "t"], lambda n, z, g, t: correlation(n, z, g, t, True))
    tau_unif = lambda n: 0.3 * (3 * math.pi ** 2 * n) ** (2 / 3) * n

    def branch(alpha):
        return "neg" if alpha < 0 else "mid" if alpha <= 2.5 else "pos"

    def reference(expr, symbols, point):
        subs = dict(zip(symbols, [mpmath.mpf(v) for v in point]))
        f = sp.lambdify(symbols, expr, "mpmath")
        e = f(*[subs[s] for s in symbols])
        d = [sp.lambdify(symbols, sp.diff(expr, s), "mpmath")(*[subs[q] for q in symbols]) for s in symbols]
        return float(e), [float(v) for v in d]

    rng = random.Random(11)
    worst = 0.0
    for case in range(60):
        n = 10 ** rng.uniform(-6, 1)
        s2 = 10 ** rng.uniform(-4, 1)
        g = s2 * 4 * (3 * math.pi ** 2 * n) ** (2 / 3) * n * n
        tw = g / (8 * n)
        alpha = [-0.5, 0.3, 1.0, 1.7, 3.5, 8.0][case % 6] * rng.uniform(0.8, 1.2)
        zeta = rng.uniform(-0.9, 0.9)
        # exchange
        t = tw + alpha * (tau_unif(n) + 0.001 * tw)
        if t > 0:
            e, d = kx(n, g, t)
            er, dr = reference(sym_x[branch(alpha)], (rho, sigma, tau), (n, g, t))
            scale = abs(er) + 1e-300
            worst = max(worst, abs(e - er) / scale, max(abs(a - b) * abs(v) / scale for a, b, v in zip(d, dr, (n, g, t))))
        # correlation, polarised and not
        for z in (0.0, zeta):
            up, dn = 1 + z, 1 - z
            ds = 0.5 * (up ** (5 / 3) + dn ** (5 / 3))
            t = tw + alpha * (tau_unif(n) * ds + 0.001 * tw)
            if t <= 0:
                continue
            a_, b_ = 0.5 * n * up, 0.5 * n * dn
            er, dr = reference(sym_c[branch(alpha)], (ra, rb, sigma, tau), (a_, b_, g, t))
            scale = abs(er) + 1e-300
            if z == 0.0:
                e, d = kc0(n, g, t)
                # d/dn at zero polarisation is the mean of the spin derivatives
                got = [d[0], d[1], d[2]]
                ref = [0.5 * (dr[0] + dr[1]), dr[2], dr[3]]
                field = (n, g, t)
            else:
                e, d = kcs(n, z, g, t)
                # (n, zeta) -> (ra, rb): d/dra = d/dn + (1 - z) / n d/dz, d/drb = d/dn - (1 + z) / n d/dz
                got = [d[0] + (1 - z) * d[1] / n, d[0] - (1 + z) * d[1] / n, d[2], d[3]]
                ref = dr
                field = (a_, b_, g, t)
            worst = max(worst, abs(e - er) / scale,
                        max(abs(a - b) * abs(v) / scale for a, b, v in zip(got, ref, field)))
    print(f"selftest: largest deviation from the symbolic r2SCAN {worst:.2e} (energy relative; derivatives times "
          "their field over the energy)")
    return 0 if worst < 1e-10 else 1


def main():
    if "--selftest" in sys.argv:
        return selftest()
    out = text()
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text() != out:
            print(f"{OUT} is out of date: run tools/xcgen/gen_r2scan.py")
            return 1
        print("ok: the r2SCAN kernels are current")
        return 0
    OUT.write_text(out)
    print(f"wrote {OUT} ({len(out.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
