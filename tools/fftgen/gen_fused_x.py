#!/usr/bin/env python3
"""Generates src/operators/fused_x_generated.cuh: the x transforms of the pruned wavefunction grids in registers.

One CUDA thread owns a complete line along x of one grid at one (y, z): it loads the coefficients of the
occupied slabs |m_x| <= mx (zeros elsewhere), runs an inverse mixed-radix transform on local variables,
multiplies every real-space sample by the local field, runs the forward transform and stores the
coefficients of the occupied slabs. The data never return to memory between the two transforms and the
product (third and fourth external reviews, 28 Nov 2026).

The transform is decimation in frequency: a stage of radix p on a block of size s = p h takes the p inputs
c[k + j h] to  d_l[k] = e^(2 pi i k l / s) sum_j c[k + j h] e^(2 pi i j l / p),  after which sub-block l is
a transform of size h whose outputs are the samples x = l (mod p). The samples therefore come out in a
permuted order, which the generator tracks (the product needs the field at the right x); the forward
transform is the conjugate transpose, stage by stage in reverse, so it consumes that same order.

The product is a functor of the sample and its x:
  LocalOp  one grid per line: a (psi_a + i psi_b) for two real wavefunctions, (a psi + t T psi) + i t psi for
           a real wavefunction with its kinetic image, a psi for a complex one.
  PairOp   complex wavefunctions with the meta-GGA term need two grids, psi and T psi. The two lines of one
           (y, z) sit in the two halves of a warp (lanes l and l + 16) and exchange their samples by warp
           shuffles: the psi lane leaves with a psi + t T psi, the T psi lane with t psi.

The density of complex wavefunctions needs the inverse transform alone (fused_x_inv_<n>, coop_x_inv_<n>):
DensityOp adds w |psi(x)|^2 of each sample to a density line in double precision, and nothing is stored
back. No atomics: the grids of a chunk go to ngroup partial densities, grid j to partial j % ngroup, and the
thread of a (partial, y, z) runs its grids one after the other, so every sum has a fixed order and the
density is the same bit for bit from run to run. With the meta-GGA term the grids come in pairs (psi, T psi)
as for PairOp: PairDensityOp's psi lane adds w |psi|^2 to the density, its T psi lane w Re(psi^* T psi) to
the kinetic energy density. Real wavefunctions (GammaDensityOp) come two to a grid, psi_a + i psi_b with a
weight each, or one with its kinetic image, psi + i T psi, which adds w psi^2 and w psi (T psi).

    python tools/fftgen/gen_fused_x.py              # writes the header
    python tools/fftgen/gen_fused_x.py --check      # fails when the header on disk is out of date
    python tools/fftgen/gen_fused_x.py --selftest   # the plan against numpy (needs numpy)

Lines split across lanes (coop_x_line_<n>, launch_coop): long lines spill the registers of one thread
(single precision from about 80 samples, double from 45). An even length n = q h (q = 4 when 4 divides n,
else 2) is spread over q lanes of a warp, lanes l, l + 32/q, ...: lane group g loads the contiguous chunk
x = g h + k, the first decimation-in-frequency stage (radix q) runs across the groups by warp shuffles
(xor 16, then xor 8 for q = 4), after which group g holds sub-block r(g) (r = 0, 2, 1, 3 for q = 4: the
butterfly's bit-reversed outputs) and runs the remaining size-h transform in its registers; its samples are
x = r + q order_h[j]. The forward transform reverses the steps. The twiddles e^(2 pi i k r / n) come from a
table per length (__constant__, indexed by the lane's group). Odd lengths keep one thread per line.
"""
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "src" / "operators" / "fused_x_generated.cuh"


def smooth(n):
    for p in (2, 3, 5):
        while n % p == 0:
            n //= p
    return n == 1


# 2-3-5 smooth lengths (the grids of good_fft_order). In single precision a line of up to about a hundred
# samples fits the 255 registers of a thread; longer lines and double precision spill to local memory.
LENGTHS = [n for n in range(16, 109) if smooth(n)]


def num(x):
    return f"R({x:.17g})"


def twiddle(var, angle):
    """Expression for var * e^(i angle), with the trivial rotations spelled out."""
    c, s = math.cos(angle), math.sin(angle)
    if abs(s) < 1e-14 and c > 0:
        return None  # unchanged
    if abs(s) < 1e-14:
        return f"fx_neg({var})"
    if abs(c) < 1e-14:
        return f"fx_rot({var})" if s > 0 else f"fx_rotm({var})"
    return f"fx_mul({var}, {num(c)}, {num(s)})"


def radix(size):
    for p in (4, 2, 3, 5):
        if size % p == 0:
            return p
    raise ValueError(size)


def plan(n):
    """Stages (size, p, k, [variables]) in the order of the inverse transform, and order[variable] = x."""
    stages, order = [], [None] * n

    def split(offset, size, first, step):
        if size == 1:
            order[offset] = first
            return
        p = radix(size)
        h = size // p
        for k in range(h):
            stages.append((size, p, k, [offset + k + j * h for j in range(p)]))
        for l in range(p):
            split(offset + l * h, h, first + step * l, step * p)

    split(0, n, 0, 1)
    assert sorted(order) == list(range(n))
    return stages, order


def butterfly(p, v, sign):
    """The p-point transform  y_l = sum_j x_j e^(sign 2 pi i j l / p)  in place on the variables v."""
    a = ", ".join(v)
    if p == 2:
        return f"fx_r2({a});"
    if p == 3:
        return f"fx_r3({a}, {num(sign * math.sqrt(3.0) / 2.0)});"
    if p == 4:
        return f"fx_r4{'p' if sign > 0 else 'm'}({a});"
    s1, s2 = sign * math.sin(2 * math.pi / 5), sign * math.sin(4 * math.pi / 5)
    return f"fx_r5({a}, {num(s1)}, {num(s2)});"


def coop_q(n):
    return 4 if n % 4 == 0 else 2 if n % 2 == 0 else 0


# lengths with a lane-split variant (the dispatcher decides per precision which ones it uses)
COOP_LENGTHS = [n for n in LENGTHS if coop_q(n) and n >= 40]


def stage_lines(stage, sign):
    size, p, k, idx = stage
    v = [f"f{i}" for i in idx]
    tw = []
    for l in range(1, p):
        e = twiddle(v[l], sign * 2 * math.pi * k * l / size)
        if e is not None:
            tw.append(f"{v[l]} = {e};")
    b = butterfly(p, v, sign)
    # inverse: butterfly, then the twiddles on its outputs; forward (the adjoint): twiddles, then butterfly
    return ([b] + tw) if sign > 0 else (tw + [b])


def generate(n, inverse_only=False):
    stages, order = plan(n)
    name = f"fused_x_inv_{n}" if inverse_only else f"fused_x_line_{n}"
    qual = "const Cplx<R>*" if inverse_only else "Cplx<R>*"
    out = ["template <class R, class Op>",
           f"__device__ __forceinline__ void {name}({qual} b, i64 pitch, int mx, const Op& op) {{",
           "  const Cplx<R> zero{0, 0};"]
    for j in range(n):
        src = f"b[{j} * pitch]" if j else "b[0]"
        out.append(f"  Cplx<R> f{j} = mx >= {min(j, n - j)} ? {src} : zero;")
    for st in stages:
        out.append("  " + " ".join(stage_lines(st, +1)))
    if inverse_only:
        for j, x in enumerate(order):
            out.append(f"  op(f{j}, {x});")
        out.append("}")
        return "\n".join(out)
    for j, x in enumerate(order):
        out.append(f"  f{j} = op(f{j}, {x});")
    for st in reversed(stages):
        out.append("  " + " ".join(stage_lines(st, -1)))
    for j in range(n):
        dst = f"b[{j} * pitch]" if j else "b[0]"
        out.append(f"  if (mx >= {min(j, n - j)}) {dst} = f{j};")
    out.append("}")
    return "\n".join(out)


def generate_coop(n, inverse_only=False):
    q = coop_q(n)
    h = n // q
    stages, order = plan(h)
    res = [0, 2, 1, 3] if q == 4 else [0, 1]
    tw = []  # [k][group][re, im]: the q values of one k next to each other
    for k in range(h):
        for g in range(q):
            a = 2 * math.pi * k * res[g] / n
            tw += [math.cos(a), math.sin(a)]
    out = []
    if not inverse_only:  # (the twiddle tables are shared by both variants)
        for kind, fmt in (("double", "{:.17g}"), ("float", "{:.9e}f")):
            out.append(f"__device__ const {kind} coop_tw{kind[0]}_{n}[{2 * q * h}] = {{")
            for i in range(0, len(tw), 4):
                out.append("    " + ", ".join(fmt.format(v) for v in tw[i:i + 4]) + ",")
            out.append("};")
    name = f"coop_x_inv_{n}" if inverse_only else f"coop_x_line_{n}"
    qual = "const Cplx<R>*" if inverse_only else "Cplx<R>*"
    out += ["template <class R, class Op>",
            f"__device__ __forceinline__ void {name}({qual} b, i64 pitch, int mx, int g, const Op& op) {{",
            "  const Cplx<R> zero{0, 0};",
            f"  const R* tw = fx_pick<R>(coop_twf_{n}, coop_twd_{n}) + 2 * g;",
            f"  const int r = {'g / 2 + 2 * (g % 2)' if q == 4 else 'g'};"]
    for k in range(h):
        out.append(f"  Cplx<R> f{k};")
        out.append(f"  {{ const int x = g * {h} + {k}; const Cplx<R> in = mx >= (x < {n} - x ? x : {n} - x) ? b[x * pitch] : zero;")
        out.append(f"    f{k} = fx_mul(fx_lanes{q}_inv(in, g), tw[{2 * q * k}], tw[{2 * q * k + 1}]); }}")
    for st in stages:
        out.append("  " + " ".join(stage_lines(st, +1)))
    if inverse_only:
        for j, x in enumerate(order):
            out.append(f"  op(f{j}, r + {q * x});")
        out.append("}")
        return "\n".join(out)
    for j, x in enumerate(order):
        out.append(f"  f{j} = op(f{j}, r + {q * x});")
    for st in reversed(stages):
        out.append("  " + " ".join(stage_lines(st, -1)))
    for k in range(h):
        out.append(f"  {{ const int x = g * {h} + {k};")
        out.append(f"    const Cplx<R> v = fx_lanes{q}_fwd(fx_mul(f{k}, tw[{2 * q * k}], -tw[{2 * q * k + 1}]), g);")
        out.append(f"    if (mx >= (x < {n} - x ? x : {n} - x)) b[x * pitch] = v; }}")
    out.append("}")
    return "\n".join(out)


HELPERS = r"""
template <class R> __device__ __forceinline__ Cplx<R> fx_neg(Cplx<R> x) { return {-x.re, -x.im}; }
template <class R> __device__ __forceinline__ Cplx<R> fx_rot(Cplx<R> x) { return {-x.im, x.re}; }    // i x
template <class R> __device__ __forceinline__ Cplx<R> fx_rotm(Cplx<R> x) { return {x.im, -x.re}; }   // -i x
template <class R> __device__ __forceinline__ Cplx<R> fx_mul(Cplx<R> x, R c, R s) {
  return {x.re * c - x.im * s, x.re * s + x.im * c};
}
template <class R> __device__ __forceinline__ Cplx<R> fx_add(Cplx<R> a, Cplx<R> b) { return {a.re + b.re, a.im + b.im}; }
template <class R> __device__ __forceinline__ Cplx<R> fx_sub(Cplx<R> a, Cplx<R> b) { return {a.re - b.re, a.im - b.im}; }
template <class R> __device__ __forceinline__ Cplx<R> fx_scale(Cplx<R> a, R s) { return {a.re * s, a.im * s}; }

template <class R> __device__ __forceinline__ void fx_r2(Cplx<R>& a, Cplx<R>& b) {
  const Cplx<R> t = fx_sub(a, b);
  a = fx_add(a, b);
  b = t;
}
// s = sign sqrt(3) / 2
template <class R> __device__ __forceinline__ void fx_r3(Cplx<R>& a, Cplx<R>& b, Cplx<R>& c, R s) {
  const Cplx<R> sum = fx_add(b, c), centre = fx_sub(a, fx_scale(sum, R(0.5)));
  const Cplx<R> diff = fx_scale(fx_rot(fx_sub(b, c)), s);
  a = fx_add(a, sum);
  b = fx_add(centre, diff);
  c = fx_sub(centre, diff);
}
// y_l = sum_j x_j (+i)^(j l)
template <class R> __device__ __forceinline__ void fx_r4p(Cplx<R>& a, Cplx<R>& b, Cplx<R>& c, Cplx<R>& d) {
  const Cplx<R> s02 = fx_add(a, c), d02 = fx_sub(a, c), s13 = fx_add(b, d), d13 = fx_rot(fx_sub(b, d));
  a = fx_add(s02, s13);
  b = fx_add(d02, d13);
  c = fx_sub(s02, s13);
  d = fx_sub(d02, d13);
}
// y_l = sum_j x_j (-i)^(j l)
template <class R> __device__ __forceinline__ void fx_r4m(Cplx<R>& a, Cplx<R>& b, Cplx<R>& c, Cplx<R>& d) {
  const Cplx<R> s02 = fx_add(a, c), d02 = fx_sub(a, c), s13 = fx_add(b, d), d13 = fx_rot(fx_sub(b, d));
  a = fx_add(s02, s13);
  b = fx_sub(d02, d13);
  c = fx_sub(s02, s13);
  d = fx_add(d02, d13);
}
// s1 = sign sin(2 pi / 5), s2 = sign sin(4 pi / 5)
template <class R>
__device__ __forceinline__ void fx_r5(Cplx<R>& a, Cplx<R>& b, Cplx<R>& c, Cplx<R>& d, Cplx<R>& e, R s1, R s2) {
  const R c1 = R(0.30901699437494742), c2 = R(-0.80901699437494742);
  const Cplx<R> u = fx_add(b, e), v = fx_add(c, d), du = fx_sub(b, e), dv = fx_sub(c, d);
  const Cplx<R> a1 = fx_add(a, fx_add(fx_scale(u, c1), fx_scale(v, c2)));
  const Cplx<R> a2 = fx_add(a, fx_add(fx_scale(u, c2), fx_scale(v, c1)));
  const Cplx<R> b1 = fx_rot(fx_add(fx_scale(du, s1), fx_scale(dv, s2)));
  const Cplx<R> b2 = fx_rot(fx_sub(fx_scale(du, s2), fx_scale(dv, s1)));
  a = fx_add(a, fx_add(u, v));
  b = fx_add(a1, b1);
  c = fx_add(a2, b2);
  d = fx_sub(a2, b2);
  e = fx_sub(a1, b1);
}

// Lane-split lines (coop_x_line_<n>): the first stage across the lane groups of a warp.
template <class R> __device__ __forceinline__ const R* fx_pick(const float* f, const double* d) {
  if constexpr (sizeof(R) == sizeof(float)) return f;
  else return d;
}
template <class R> __device__ __forceinline__ Cplx<R> fx_shfl(Cplx<R> v, int mask) {
  return {__shfl_xor_sync(0xffffffffu, v.re, mask), __shfl_xor_sync(0xffffffffu, v.im, mask)};
}
// q = 2, groups g = lane / 16 holding c[k + g h]: g gets y_g of y_l = sum_j c_j (-1)^(j l)
template <class R> __device__ __forceinline__ Cplx<R> fx_lanes2_inv(Cplx<R> in, int g) {
  const Cplx<R> v = fx_shfl(in, 16);
  return g ? fx_sub(v, in) : fx_add(in, v);
}
template <class R> __device__ __forceinline__ Cplx<R> fx_lanes2_fwd(Cplx<R> y, int g) {
  const Cplx<R> v = fx_shfl(y, 16);
  return g ? fx_sub(v, y) : fx_add(y, v);
}
// q = 4, groups g = lane / 8 holding c[k + g h]: g gets y_r, r = g / 2 + 2 (g % 2), of y_l = sum_j c_j i^(j l)
template <class R> __device__ __forceinline__ Cplx<R> fx_lanes4_inv(Cplx<R> in, int g) {
  const Cplx<R> v = fx_shfl(in, 16);
  Cplx<R> u = g < 2 ? fx_add(in, v) : fx_sub(v, in);
  if (g == 3) u = fx_rot(u);
  const Cplx<R> w = fx_shfl(u, 8);
  return g & 1 ? fx_sub(w, u) : fx_add(u, w);
}
// its adjoint: group g holds d_r and gets c'_g = sum_l d_l (-i)^(g l)
template <class R> __device__ __forceinline__ Cplx<R> fx_lanes4_fwd(Cplx<R> y, int g) {
  const Cplx<R> v = fx_shfl(y, 8);
  Cplx<R> u = g & 1 ? fx_sub(v, y) : fx_add(y, v);
  if (g == 3) u = fx_rotm(u);
  const Cplx<R> w = fx_shfl(u, 16);
  return g < 2 ? fx_add(u, w) : fx_sub(w, u);
}

// The local product of one grid with the prepared field (a, t), field[x * yz] being this line's value at x:
//   paired (the sample is psi + i T psi of a real wavefunction):  (a psi + t T psi) + i t psi
//   otherwise (two real wavefunctions psi_a + i psi_b, or one complex one):  a times the sample
template <class R>
struct LocalOp {
  const Cplx<R>* field;
  i64 yz;
  bool paired;
  __device__ __forceinline__ Cplx<R> operator()(Cplx<R> f, int x) const {
    const Cplx<R> v = field[x * yz];
    return paired ? Cplx<R>{f.re * v.re + f.im * v.im, f.re * v.im} : Cplx<R>{f.re * v.re, f.im * v.re};
  }
};

// Complex wavefunctions with the meta-GGA term: the lanes l < 16 of a warp hold the psi lines of 16
// positions, the lanes l + 16 the T psi lines of the same positions. Each takes the other's sample by a
// warp shuffle: psi leaves as a psi + t T psi, T psi as t psi. Every lane of the warp must get here,
// also those without a line (they neither load nor store).
template <class R>
struct PairOp {
  const Cplx<R>* field;
  i64 yz;
  bool psi;
  __device__ __forceinline__ Cplx<R> operator()(Cplx<R> f, int x) const {
    const Cplx<R> o{__shfl_xor_sync(0xffffffffu, f.re, 16), __shfl_xor_sync(0xffffffffu, f.im, 16)};
    const Cplx<R> v = field[x * yz];
    return psi ? Cplx<R>{f.re * v.re + o.re * v.im, f.im * v.re + o.im * v.im} : Cplx<R>{o.re * v.im, o.im * v.im};
  }
};

// The density of complex wavefunctions: acc[x * yz] += w |f|^2 (acc: the thread's own density line at
// x = 0), in double precision. w = 0: no line.
template <class R>
struct DensityOp {
  double* acc;
  i64 yz;
  double w;
  __device__ __forceinline__ void operator()(Cplx<R> f, int x) const {
    if (w != 0.0) {
      const double re = f.re, im = f.im;
      acc[x * yz] += w * (re * re + im * im);
    }
  }
};

// The pair (psi, T psi) of a complex wavefunction in lanes l and l + 16: the psi lane adds w |psi|^2 to its
// density line, the T psi lane w Re(psi^* T psi) to its line of the kinetic energy density.
template <class R>
struct PairDensityOp {
  double* acc;
  i64 yz;
  double w;
  bool psi;
  __device__ __forceinline__ void operator()(Cplx<R> f, int x) const {
    const R ore = __shfl_xor_sync(0xffffffffu, f.re, 16), oim = __shfl_xor_sync(0xffffffffu, f.im, 16);
    if (w != 0.0) {
      const double re = f.re, im = f.im;
      acc[x * yz] += w * (psi ? re * re + im * im : re * static_cast<double>(ore) + im * static_cast<double>(oim));
    }
  }
};

// Real wavefunctions two to a grid, f = psi_a + i psi_b: acc[x * yz] += wa psi_a^2 + wb psi_b^2. With tacc
// (the meta-GGA term) the grid is f = psi + i T psi instead: acc += wa psi^2, tacc += wa psi (T psi).
template <class R>
struct GammaDensityOp {
  double* acc;
  double* tacc;
  i64 yz;
  double wa, wb;
  __device__ __forceinline__ void operator()(Cplx<R> f, int x) const {
    const double re = f.re, im = f.im;
    if (tacc) {
      if (wa != 0.0) {
        acc[x * yz] += wa * (re * re);
        tacc[x * yz] += wa * (re * im);
      }
    } else if (wa != 0.0 || wb != 0.0) {
      acc[x * yz] += wa * (re * re) + wb * (im * im);
    }
  }
};
"""


def build():
    parts = ["// Generated by tools/fftgen/gen_fused_x.py -- do not edit.",
             "// Register-resident x transforms of the pruned wavefunction grids: inverse transform, local product,",
             "// forward transform of one line along x per thread. Included by operators/fused_x.cu only.",
             "#pragma once",
             '#include "core/parallel_for.cuh"',
             '#include "core/types.hpp"',
             "",
             "namespace ldft {",
             "namespace fusedx {",
             HELPERS]
    for n in LENGTHS:
        parts.append(generate(n))
        parts.append("")
        parts.append(generate(n, inverse_only=True))
        parts.append("")
    for n in COOP_LENGTHS:
        parts.append(generate_coop(n))
        parts.append("")
        parts.append(generate_coop(n, inverse_only=True))
        parts.append("")
    parts.append("inline constexpr int kLengths[] = {" + ", ".join(str(n) for n in LENGTHS) + "};")
    parts.append("inline constexpr int kCoopLengths[] = {" + ", ".join(str(n) for n in COOP_LENGTHS) + "};")
    parts.append("")
    parts.append("// box: nbox grids laid out [x][box][ny nz]; field: [fields][x][ny nz], grid j taking field")
    parts.append("// (first + j) / per_field; one thread per (grid, y, z)")
    parts.append("template <class R>")
    parts.append("void launch(const Device& dev, int nx, Cplx<R>* box, i64 nbox, i64 yz, int mx, const Cplx<R>* field, "
                 "i64 n,")
    parts.append("            i64 first, i64 per_field, bool paired) {")
    parts.append("  const i64 pitch = nbox * yz;")
    parts.append("  switch (nx) {")
    for n in LENGTHS:
        parts.append(f"    case {n}:")
        parts.append("      parallel_for(dev, pitch, [=] __device__(i64 i) {")
        parts.append("        const i64 j = i / yz, ry = i % yz;")
        parts.append(f"        fused_x_line_{n}(box + i, pitch, mx,")
        parts.append("                        LocalOp<R>{field + ((first + j) / per_field) * n + ry, yz, paired});")
        parts.append("      });")
        parts.append("      break;")
    parts.append("    default:")
    parts.append('      LDFT_FAIL("no fused x transform of length " << nx);')
    parts.append("  }")
    parts.append("}")
    parts.append("")
    parts.append("// the same with the lines split across lanes (coop_x_line_<n>): q lanes per line, 32 / q lines per warp")
    parts.append("template <class R>")
    parts.append("void launch_coop(const Device& dev, int nx, Cplx<R>* box, i64 nbox, i64 yz, int mx, const Cplx<R>* field, "
                 "i64 n,")
    parts.append("                 i64 first, i64 per_field, bool paired) {")
    parts.append("  const i64 pitch = nbox * yz;")
    parts.append("  switch (nx) {")
    for n in COOP_LENGTHS:
        lpw = 32 // coop_q(n)
        parts.append(f"    case {n}:")
        parts.append(f"      parallel_for(dev, 32 * ((pitch + {lpw - 1}) / {lpw}), [=] __device__(i64 i) {{")
        parts.append("        const int lane = static_cast<int>(i & 31);")
        parts.append(f"        const i64 line = (i >> 5) * {lpw} + lane % {lpw};")
        parts.append("        const bool valid = line < pitch;")
        parts.append("        const i64 j = valid ? line / yz : 0, ry = valid ? line % yz : 0;")
        parts.append(f"        coop_x_line_{n}(box + (valid ? line : 0), pitch, valid ? mx : -1, lane / {lpw},")
        parts.append("                        LocalOp<R>{field + ((first + j) / per_field) * n + ry, yz, paired});")
        parts.append("      });")
        parts.append("      break;")
    parts.append("    default:")
    parts.append('      LDFT_FAIL("no lane-split x transform of length " << nx);')
    parts.append("  }")
    parts.append("}")
    parts.append("")
    parts.append("// box: nb pairs of grids (psi_j, T psi_j) laid out [x][2 j + which][ny nz]; one warp per 16 positions")
    parts.append("// (j, y, z): parallel_for's blocks are whole warps of consecutive indices")
    parts.append("static_assert(kParallelForBlock % 32 == 0, \"the pair kernel needs whole warps\");")
    parts.append("template <class R>")
    parts.append("void launch_pair(const Device& dev, int nx, Cplx<R>* box, i64 nb, i64 yz, int mx, const Cplx<R>* field, "
                 "i64 n,")
    parts.append("                 i64 first, i64 per_field) {")
    parts.append("  const i64 pitch = 2 * nb * yz, npos = nb * yz;")
    parts.append("  const i64 nthreads = 32 * ((npos + 15) / 16);")
    parts.append("  switch (nx) {")
    for n in LENGTHS:
        parts.append(f"    case {n}:")
        parts.append("      parallel_for(dev, nthreads, [=] __device__(i64 i) {")
        parts.append("        const int lane = static_cast<int>(i & 31);")
        parts.append("        const bool psi = lane < 16;")
        parts.append("        const i64 q = (i >> 5) * 16 + (lane & 15);")
        parts.append("        const bool valid = q < npos;")
        parts.append("        const i64 j = valid ? q / yz : 0, ry = valid ? q % yz : 0;")
        parts.append(f"        fused_x_line_{n}(box + (2 * j + (psi ? 0 : 1)) * yz + ry, pitch, valid ? mx : -1,")
        parts.append("                        PairOp<R>{field + ((first + j) / per_field) * n + ry, yz, psi});")
        parts.append("      });")
        parts.append("      break;")
    parts.append("    default:")
    parts.append('      LDFT_FAIL("no fused x transform of length " << nx);')
    parts.append("  }")
    parts.append("}")
    parts.append("")
    parts.append("// The density of nbox complex wavefunctions whose y-z transforms are done (box laid out [x][box][ny nz]):")
    parts.append("// partial g of ngroup gets w[j] |psi_j|^2 of the grids j = g (mod ngroup), in that order: partial 0 is")
    parts.append("// rho, partial g > 0 is part + (g - 1) n. One thread (or lane group, coop) per (partial, y, z).")
    parts.append("template <class R>")
    parts.append("void launch_density(const Device& dev, int nx, const Cplx<R>* box, i64 nbox, i64 yz, int mx, double* rho,")
    parts.append("                    double* part, int ngroup, i64 n, const double* w, bool coop) {")
    parts.append("  const i64 pitch = nbox * yz, lines = ngroup * yz;")
    parts.append("  const int rounds = static_cast<int>((nbox + ngroup - 1) / ngroup);")
    parts.append("  if (coop) {")
    parts.append("    switch (nx) {")
    for n in COOP_LENGTHS:
        lpw = 32 // coop_q(n)
        parts.append(f"      case {n}:")
        parts.append(f"        parallel_for(dev, 32 * ((lines + {lpw - 1}) / {lpw}), [=] __device__(i64 i) {{")
        parts.append("          const int lane = static_cast<int>(i & 31);")
        parts.append(f"          const i64 line = (i >> 5) * {lpw} + lane % {lpw};")
        parts.append("          const bool valid = line < lines;")
        parts.append("          const int g = valid ? static_cast<int>(line / yz) : 0;")
        parts.append("          const i64 ry = valid ? line % yz : 0;")
        parts.append("          double* acc = (g == 0 ? rho : part + (g - 1) * n) + ry;")
        parts.append("          // (every lane of a warp runs the same rounds: the transforms shuffle across lanes)")
        parts.append("          for (int r = 0; r < rounds; ++r) {")
        parts.append("            const i64 j = g + static_cast<i64>(r) * ngroup;")
        parts.append("            const bool on = valid && j < nbox;")
        parts.append(f"            coop_x_inv_{n}(box + (on ? j * yz + ry : 0), pitch, on ? mx : -1, lane / {lpw},")
        parts.append("                           DensityOp<R>{acc, yz, on ? w[j] : 0.0});")
        parts.append("          }")
        parts.append("        });")
        parts.append("        return;")
    parts.append("      default:")
    parts.append('        LDFT_FAIL("no lane-split x transform of length " << nx);')
    parts.append("    }")
    parts.append("  }")
    parts.append("  switch (nx) {")
    for n in LENGTHS:
        parts.append(f"    case {n}:")
        parts.append("      parallel_for(dev, lines, [=] __device__(i64 i) {")
        parts.append("        const int g = static_cast<int>(i / yz);")
        parts.append("        const i64 ry = i % yz;")
        parts.append("        double* acc = (g == 0 ? rho : part + (g - 1) * n) + ry;")
        parts.append("        for (i64 j = g; j < nbox; j += ngroup)")
        parts.append(f"          fused_x_inv_{n}(box + j * yz + ry, pitch, mx, DensityOp<R>{{acc, yz, w[j]}});")
        parts.append("      });")
        parts.append("      return;")
    parts.append("    default:")
    parts.append('      LDFT_FAIL("no fused x transform of length " << nx);')
    parts.append("  }")
    parts.append("}")
    parts.append("")
    parts.append("// The same for nb pairs of grids (psi_j, T psi_j) laid out [x][2 j + which][ny nz]: partial g of rho")
    parts.append("// (rho, then rpart) and of tau (tau, then tpart) from the pairs j = g (mod ngroup); one warp per 16")
    parts.append("// positions (partial, y, z), the psi line in lane l, the T psi line in lane l + 16")
    parts.append("template <class R>")
    parts.append("void launch_density_pair(const Device& dev, int nx, const Cplx<R>* box, i64 nb, i64 yz, int mx, double* rho,")
    parts.append("                         double* rpart, double* tau, double* tpart, int ngroup, i64 n, const double* w) {")
    parts.append("  const i64 pitch = 2 * nb * yz, npos = ngroup * yz;")
    parts.append("  const i64 nthreads = 32 * ((npos + 15) / 16);")
    parts.append("  const int rounds = static_cast<int>((nb + ngroup - 1) / ngroup);")
    parts.append("  switch (nx) {")
    for n in LENGTHS:
        parts.append(f"    case {n}:")
        parts.append("      parallel_for(dev, nthreads, [=] __device__(i64 i) {")
        parts.append("        const int lane = static_cast<int>(i & 31);")
        parts.append("        const bool psi = lane < 16;")
        parts.append("        const i64 q = (i >> 5) * 16 + (lane & 15);")
        parts.append("        const bool valid = q < npos;")
        parts.append("        const int g = valid ? static_cast<int>(q / yz) : 0;")
        parts.append("        const i64 ry = valid ? q % yz : 0;")
        parts.append("        double* acc = (psi ? (g == 0 ? rho : rpart + (g - 1) * n) : (g == 0 ? tau : tpart + (g - 1) * n)) + ry;")
        parts.append("        // (every lane of a warp runs the same rounds: the pairs exchange their samples)")
        parts.append("        for (int r = 0; r < rounds; ++r) {")
        parts.append("          const i64 j = g + static_cast<i64>(r) * ngroup;")
        parts.append("          const bool on = valid && j < nb;")
        parts.append(f"          fused_x_inv_{n}(box + ((on ? 2 * j : 0) + (psi ? 0 : 1)) * yz + ry, pitch, on ? mx : -1,")
        parts.append("                          PairDensityOp<R>{acc, yz, on ? w[j] : 0.0, psi});")
        parts.append("        }")
        parts.append("      });")
        parts.append("      return;")
    parts.append("    default:")
    parts.append('      LDFT_FAIL("no fused x transform of length " << nx);')
    parts.append("  }")
    parts.append("}")
    parts.append("")
    parts.append("// The density of real wavefunctions (box laid out [x][box][ny nz] as for launch_density): grid j holds")
    parts.append("// psi_a + i psi_b with the weights (w[2 j], w[2 j + 1]), or with tau (not null) psi + i T psi with the")
    parts.append("// weight w[2 j]; partial g of rho (rho, then part) and of tau (tau, then tpart) from the grids")
    parts.append("// j = g (mod ngroup), in that order. One thread (or lane group, coop) per (partial, y, z).")
    parts.append("template <class R>")
    parts.append("void launch_density_gamma(const Device& dev, int nx, const Cplx<R>* box, i64 nbox, i64 yz, int mx, double* rho,")
    parts.append("                          double* part, double* tau, double* tpart, int ngroup, i64 n, const double* w,")
    parts.append("                          bool coop) {")
    parts.append("  const i64 pitch = nbox * yz, lines = ngroup * yz;")
    parts.append("  const int rounds = static_cast<int>((nbox + ngroup - 1) / ngroup);")
    parts.append("  if (coop) {")
    parts.append("    switch (nx) {")
    for n in COOP_LENGTHS:
        lpw = 32 // coop_q(n)
        parts.append(f"      case {n}:")
        parts.append(f"        parallel_for(dev, 32 * ((lines + {lpw - 1}) / {lpw}), [=] __device__(i64 i) {{")
        parts.append("          const int lane = static_cast<int>(i & 31);")
        parts.append(f"          const i64 line = (i >> 5) * {lpw} + lane % {lpw};")
        parts.append("          const bool valid = line < lines;")
        parts.append("          const int g = valid ? static_cast<int>(line / yz) : 0;")
        parts.append("          const i64 ry = valid ? line % yz : 0;")
        parts.append("          double* acc = (g == 0 ? rho : part + (g - 1) * n) + ry;")
        parts.append("          double* tacc = tau ? (g == 0 ? tau : tpart + (g - 1) * n) + ry : nullptr;")
        parts.append("          // (every lane of a warp runs the same rounds: the transforms shuffle across lanes)")
        parts.append("          for (int r = 0; r < rounds; ++r) {")
        parts.append("            const i64 j = g + static_cast<i64>(r) * ngroup;")
        parts.append("            const bool on = valid && j < nbox;")
        parts.append(f"            coop_x_inv_{n}(box + (on ? j * yz + ry : 0), pitch, on ? mx : -1, lane / {lpw},")
        parts.append("                           GammaDensityOp<R>{acc, tacc, yz, on ? w[2 * j] : 0.0, on ? w[2 * j + 1] : 0.0});")
        parts.append("          }")
        parts.append("        });")
        parts.append("        return;")
    parts.append("      default:")
    parts.append('        LDFT_FAIL("no lane-split x transform of length " << nx);')
    parts.append("    }")
    parts.append("  }")
    parts.append("  switch (nx) {")
    for n in LENGTHS:
        parts.append(f"    case {n}:")
        parts.append("      parallel_for(dev, lines, [=] __device__(i64 i) {")
        parts.append("        const int g = static_cast<int>(i / yz);")
        parts.append("        const i64 ry = i % yz;")
        parts.append("        double* acc = (g == 0 ? rho : part + (g - 1) * n) + ry;")
        parts.append("        double* tacc = tau ? (g == 0 ? tau : tpart + (g - 1) * n) + ry : nullptr;")
        parts.append("        for (i64 j = g; j < nbox; j += ngroup) {")
        parts.append("          const double wa = w[2 * j], wb = w[2 * j + 1];")
        parts.append("          if (wa != 0.0 || wb != 0.0)")
        parts.append(f"            fused_x_inv_{n}(box + j * yz + ry, pitch, mx, GammaDensityOp<R>{{acc, tacc, yz, wa, wb}});")
        parts.append("        }")
        parts.append("      });")
        parts.append("      return;")
    parts.append("    default:")
    parts.append('      LDFT_FAIL("no fused x transform of length " << nx);')
    parts.append("  }")
    parts.append("}")
    parts.append("")
    parts.append("}  // namespace fusedx")
    parts.append("}  // namespace ldft")
    return "\n".join(parts) + "\n"


def selftest():
    """The plan, its sample order and its twiddles against numpy, with the butterflies written out."""
    import numpy as np

    def bf(p, x, sign):
        return [sum(x[j] * np.exp(sign * 2j * np.pi * j * l / p) for j in range(p)) for l in range(p)]

    rng = np.random.default_rng(5)
    worst = 0.0
    for n in LENGTHS:
        stages, order = plan(n)
        c = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        f = list(c)
        for size, p, k, idx in stages:
            y = bf(p, [f[i] for i in idx], +1)
            for l, i in enumerate(idx):
                f[i] = y[l] * np.exp(2j * np.pi * k * l / size)
        real = np.fft.ifft(c) * n
        worst = max(worst, max(abs(f[j] - real[order[j]]) for j in range(n)))
        w = rng.standard_normal(n)
        f = [f[j] * w[order[j]] for j in range(n)]
        for size, p, k, idx in reversed(stages):
            y = bf(p, [f[i] * np.exp(-2j * np.pi * k * l / size) for l, i in enumerate(idx)], -1)
            for j, i in enumerate(idx):
                f[i] = y[j]
        worst = max(worst, np.abs(np.array(f) - np.fft.fft(real * w)).max() / n)
    for n in COOP_LENGTHS:
        q = coop_q(n)
        h = n // q
        res = [0, 2, 1, 3] if q == 4 else [0, 1]
        stages, order = plan(h)
        c = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        real = np.fft.ifft(c) * n
        w = rng.standard_normal(n)
        samples = {}
        subs = []
        for g in range(q):
            r = res[g]
            f = [sum(c[k + j * h] * 1j ** (j * r) if q == 4 else c[k + j * h] * (-1) ** (j * r) for j in range(q))
                 * np.exp(2j * np.pi * k * r / n) for k in range(h)]
            for size, p, k, idx in stages:
                y = bf(p, [f[i] for i in idx], +1)
                for l, i in enumerate(idx):
                    f[i] = y[l] * np.exp(2j * np.pi * k * l / size)
            for j in range(h):
                samples[r + q * order[j]] = f[j]
            f = [f[j] * w[r + q * order[j]] for j in range(h)]
            for size, p, k, idx in reversed(stages):
                y = bf(p, [f[i] * np.exp(-2j * np.pi * k * l / size) for l, i in enumerate(idx)], -1)
                for j, i in enumerate(idx):
                    f[i] = y[j]
            subs.append((r, [f[k] * np.exp(-2j * np.pi * k * r / n) for k in range(h)]))
        worst = max(worst, max(abs(samples[x] - real[x]) for x in range(n)))
        d = dict(subs)
        out = [sum(d[l][k] * ((-1j) ** (j * l) if q == 4 else (-1) ** (j * l)) for l in range(q))
               for j in range(q) for k in range(h)]
        worst = max(worst, np.abs(np.array(out) - np.fft.fft(real * w)).max() / n)
    print(f"selftest: largest deviation from numpy {worst:.2e} over lengths {LENGTHS} (lane-split {COOP_LENGTHS})")
    return 0 if worst < 1e-11 else 1


def main():
    if "--selftest" in sys.argv:
        return selftest()
    text = build()
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text() != text:
            print(f"{OUT} is out of date: run tools/fftgen/gen_fused_x.py")
            return 1
        print("ok: fused x transforms are current")
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text.splitlines())} lines, lengths {LENGTHS})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
