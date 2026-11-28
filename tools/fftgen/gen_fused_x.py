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

    python tools/fftgen/gen_fused_x.py              # writes the header
    python tools/fftgen/gen_fused_x.py --check      # fails when the header on disk is out of date
    python tools/fftgen/gen_fused_x.py --selftest   # the plan against numpy (needs numpy)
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


def generate(n):
    stages, order = plan(n)
    out = ["template <class R, class Op>",
           f"__device__ __forceinline__ void fused_x_line_{n}(Cplx<R>* b, i64 pitch, int mx, const Op& op) {{",
           "  const Cplx<R> zero{0, 0};"]
    for j in range(n):
        src = f"b[{j} * pitch]" if j else "b[0]"
        out.append(f"  Cplx<R> f{j} = mx >= {min(j, n - j)} ? {src} : zero;")
    for st in stages:
        out.append("  " + " ".join(stage_lines(st, +1)))
    for j, x in enumerate(order):
        out.append(f"  f{j} = op(f{j}, {x});")
    for st in reversed(stages):
        out.append("  " + " ".join(stage_lines(st, -1)))
    for j in range(n):
        dst = f"b[{j} * pitch]" if j else "b[0]"
        out.append(f"  if (mx >= {min(j, n - j)}) {dst} = f{j};")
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
    parts.append("inline constexpr int kLengths[] = {" + ", ".join(str(n) for n in LENGTHS) + "};")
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
    print(f"selftest: largest deviation from numpy {worst:.2e} over lengths {LENGTHS}")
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
