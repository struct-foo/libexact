//! Vectorized Real & Complex Arithmetic Primitives (`libexact.dsp.vec`).
//!
//! Freestanding, zero-allocation SIMD kernels handling arbitrary lengths,
//! aligned and unaligned buffers, and in-place aliasing (`dst == a` or `dst == b`).
//! Leverages Zig's `std.simd` (`deinterlace`, `interlace`, `prefixScan`,
//! `prefixScanWithFunc`, `shiftElementsRight`) across `f16`, `f32`, `f64`, `i8`,
//! `u8`, `i16`, `i32`, `i64`, `Q15`, `Q31`, interleaved `Complex(T)`, and planar
//! `PlanarComplex(T)`.
//!
//! Example:
//! ```zig
//! const dsp = libexact.dsp;
//! const a = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0 };
//! var scan: [5]f32 = undefined;
//! dsp.vec.prefixSumInclusive(f32, &scan, &a);
//! try std.testing.expectApproxEqAbs(@as(f32, 15.0), scan[4], 1e-6);
//!
//! const za = [_]dsp.Cf32{ dsp.Cf32.init(1.0, 2.0), dsp.Cf32.init(3.0, -1.0) };
//! const zb = [_]dsp.Cf32{ dsp.Cf32.init(2.0, 1.0), dsp.Cf32.init(0.5, 4.0) };
//! const ip = dsp.vec.complexDotConj(f32, &za, &zb);
//! try std.testing.expectApproxEqAbs(@as(f32, 1.5), ip.re, 1e-5);
//! try std.testing.expectApproxEqAbs(@as(f32, -9.5), ip.im, 1e-5);
//! ```

const std = @import("std");
const types = @import("types.zig");

const Complex = types.Complex;
const PlanarComplex = types.PlanarComplex;
const PlanarComplexConst = types.PlanarComplexConst;
const Q15 = types.Q15;
const Q31 = types.Q31;
const loadVec = types.loadVec;
const storeVec = types.storeVec;

/// Number of interleaved scalar components per complex IQ sample (`{ re, im }`).
const COMPLEX_LANES: comptime_int = 2;
/// Unroll factor for dual-accumulator real dot-product inner loop (hides FMA latency).
const DOT_UNROLL_ACCUMS: comptime_int = 2;
/// Adjacent-lane hop distance for contiguous SIMD prefix scans.
const SCAN_HOP_UNIT: comptime_int = 1;

// =============================================================================
// Elementwise Real Vector Arithmetic
// =============================================================================

/// Elementwise addition `dst[i] = a[i] + b[i]` (saturating for `Q15`/`Q31`).
pub fn add(comptime T: type, dst: []T, a: []const T, b: []const T) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    comptime std.debug.assert(types.isFloat(T) or types.isInt(T) or types.isFixed(T));
    if (comptime types.isFixed(T)) {
        for (dst, a, b) |*d, av, bv| d.* = av.add(bv);
        return;
    }
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        const va = loadVec(V, a, i);
        const vb = loadVec(V, b, i);
        storeVec(V, dst, i, if (comptime types.isInt(T)) va +% vb else va + vb);
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = if (comptime types.isInt(T)) a[i] +% b[i] else a[i] + b[i];
    }
}

/// Elementwise subtraction `dst[i] = a[i] - b[i]` (saturating for `Q15`/`Q31`).
pub fn sub(comptime T: type, dst: []T, a: []const T, b: []const T) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    comptime std.debug.assert(types.isFloat(T) or types.isInt(T) or types.isFixed(T));
    if (comptime types.isFixed(T)) {
        for (dst, a, b) |*d, av, bv| d.* = av.sub(bv);
        return;
    }
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        const va = loadVec(V, a, i);
        const vb = loadVec(V, b, i);
        storeVec(V, dst, i, if (comptime types.isInt(T)) va -% vb else va - vb);
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = if (comptime types.isInt(T)) a[i] -% b[i] else a[i] - b[i];
    }
}

/// Elementwise multiplication `dst[i] = a[i] * b[i]`.
pub fn mul(comptime T: type, dst: []T, a: []const T, b: []const T) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    comptime std.debug.assert(types.isFloat(T) or types.isInt(T) or types.isFixed(T));
    if (comptime types.isFixed(T)) {
        for (dst, a, b) |*d, av, bv| d.* = av.mul(bv);
        return;
    }
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        const va = loadVec(V, a, i);
        const vb = loadVec(V, b, i);
        storeVec(V, dst, i, if (comptime types.isInt(T)) va *% vb else va * vb);
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = if (comptime types.isInt(T)) a[i] *% b[i] else a[i] * b[i];
    }
}

/// Elementwise division `dst[i] = a[i] / b[i]`. For integer types, division by 0 produces 0.
pub fn div(comptime T: type, dst: []T, a: []const T, b: []const T) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    comptime std.debug.assert(types.isFloat(T) or types.isInt(T) or types.isFixed(T));
    if (comptime types.isFloat(T)) {
        const L = comptime types.simdWidth(T);
        const V = @Vector(L, T);
        var i: usize = 0;
        while (i + L <= dst.len) : (i += L) {
            storeVec(V, dst, i, loadVec(V, a, i) / loadVec(V, b, i));
        }
        while (i < dst.len) : (i += 1) {
            dst[i] = a[i] / b[i];
        }
    } else if (comptime types.isInt(T)) {
        for (dst, a, b) |*d, av, bv| {
            if (bv == 0) {
                d.* = 0;
            } else if (@typeInfo(T).int.signedness == .signed and av == std.math.minInt(T) and bv == -1) {
                d.* = std.math.maxInt(T);
            } else {
                d.* = @divTrunc(av, bv);
            }
        }
    } else {
        for (dst, a, b) |*d, av, bv| {
            const bf = bv.toFloat(f64);
            d.* = if (bf == 0.0) T.ZERO else T.fromFloat(f64, av.toFloat(f64) / bf);
        }
    }
}

/// Scalar multiplication `dst[i] = a[i] * alpha`.
pub fn scale(comptime T: type, dst: []T, a: []const T, alpha: T) void {
    std.debug.assert(dst.len == a.len);
    comptime std.debug.assert(types.isFloat(T) or types.isInt(T) or types.isFixed(T));
    if (comptime types.isFixed(T)) {
        for (dst, a) |*d, av| d.* = av.mul(alpha);
        return;
    }
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const vs: V = @splat(alpha);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        const va = loadVec(V, a, i);
        storeVec(V, dst, i, if (comptime types.isInt(T)) va *% vs else va * vs);
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = if (comptime types.isInt(T)) a[i] *% alpha else a[i] * alpha;
    }
}

/// Fused multiply-add `dst[i] = a[i] * b[i] + c[i]` via hardware `@mulAdd`.
pub fn fma(comptime T: type, dst: []T, a: []const T, b: []const T, c: []const T) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len and dst.len == c.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        storeVec(V, dst, i, @mulAdd(V, loadVec(V, a, i), loadVec(V, b, i), loadVec(V, c, i)));
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = @mulAdd(T, a[i], b[i], c[i]);
    }
}

/// Fused multiply-subtract `dst[i] = a[i] * b[i] - c[i]`.
pub fn fms(comptime T: type, dst: []T, a: []const T, b: []const T, c: []const T) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len and dst.len == c.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        storeVec(V, dst, i, @mulAdd(V, loadVec(V, a, i), loadVec(V, b, i), -loadVec(V, c, i)));
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = @mulAdd(T, a[i], b[i], -c[i]);
    }
}

/// Fused negative multiply-add `dst[i] = c[i] - a[i] * b[i]`.
pub fn fnma(comptime T: type, dst: []T, a: []const T, b: []const T, c: []const T) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len and dst.len == c.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        storeVec(V, dst, i, @mulAdd(V, -loadVec(V, a, i), loadVec(V, b, i), loadVec(V, c, i)));
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = @mulAdd(T, -a[i], b[i], c[i]);
    }
}

/// BLAS AXPY: `dst[i] += alpha * x[i]`.
pub fn axpy(comptime T: type, dst: []T, x: []const T, alpha: T) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const va: V = @splat(alpha);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        storeVec(V, dst, i, @mulAdd(V, va, loadVec(V, x, i), loadVec(V, dst, i)));
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = @mulAdd(T, alpha, x[i], dst[i]);
    }
}

// =============================================================================
// Saturating Arithmetic
// =============================================================================

/// Saturating elementwise addition (`+|` for integers/fixed-point; plain `+` for floats).
pub fn addSat(comptime T: type, dst: []T, a: []const T, b: []const T) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    if (comptime types.isFixed(T)) {
        for (dst, a, b) |*d, av, bv| d.* = av.add(bv);
        return;
    }
    if (comptime types.isFloat(T)) {
        add(T, dst, a, b);
        return;
    }
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        storeVec(V, dst, i, loadVec(V, a, i) +| loadVec(V, b, i));
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = a[i] +| b[i];
    }
}

/// Saturating elementwise subtraction (`-|` for integers/fixed-point; plain `-` for floats).
pub fn subSat(comptime T: type, dst: []T, a: []const T, b: []const T) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    if (comptime types.isFixed(T)) {
        for (dst, a, b) |*d, av, bv| d.* = av.sub(bv);
        return;
    }
    if (comptime types.isFloat(T)) {
        sub(T, dst, a, b);
        return;
    }
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        storeVec(V, dst, i, loadVec(V, a, i) -| loadVec(V, b, i));
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = a[i] -| b[i];
    }
}

/// Saturating elementwise multiplication (`*|` for integers/fixed-point; plain `*` for floats).
pub fn mulSat(comptime T: type, dst: []T, a: []const T, b: []const T) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    if (comptime types.isFixed(T)) {
        for (dst, a, b) |*d, av, bv| d.* = av.mul(bv);
        return;
    }
    if (comptime types.isFloat(T)) {
        mul(T, dst, a, b);
        return;
    }
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        storeVec(V, dst, i, loadVec(V, a, i) *| loadVec(V, b, i));
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = a[i] *| b[i];
    }
}

// =============================================================================
// Complex Vector Arithmetic (Interleaved & Planar)
// =============================================================================

inline fn complexAsFlatConst(comptime T: type, s: []const Complex(T)) []const T {
    comptime std.debug.assert(@sizeOf(Complex(T)) == COMPLEX_LANES * @sizeOf(T));
    return std.mem.bytesAsSlice(T, std.mem.sliceAsBytes(s));
}

inline fn complexAsFlat(comptime T: type, s: []Complex(T)) []T {
    comptime std.debug.assert(@sizeOf(Complex(T)) == COMPLEX_LANES * @sizeOf(T));
    return std.mem.bytesAsSlice(T, std.mem.sliceAsBytes(s));
}

/// Complex vector addition `dst[i] = a[i] + b[i]`.
pub fn complexAdd(comptime T: type, dst: []Complex(T), a: []const Complex(T), b: []const Complex(T)) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    if (comptime types.isFloat(T)) {
        add(T, complexAsFlat(T, dst), complexAsFlatConst(T, a), complexAsFlatConst(T, b));
    } else {
        for (dst, a, b) |*d, av, bv| d.* = av.add(bv);
    }
}

/// Complex vector subtraction `dst[i] = a[i] - b[i]`.
pub fn complexSub(comptime T: type, dst: []Complex(T), a: []const Complex(T), b: []const Complex(T)) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    if (comptime types.isFloat(T)) {
        sub(T, complexAsFlat(T, dst), complexAsFlatConst(T, a), complexAsFlatConst(T, b));
    } else {
        for (dst, a, b) |*d, av, bv| d.* = av.sub(bv);
    }
}

/// SIMD-vectorized interleaved complex multiply `dst[i] = a[i] * b[i]`.
///
/// Uses `std.simd.deinterlace(2, ...)` and `std.simd.interlace(.{ re, im })`
/// with hardware FMA (`@mulAdd`). Safe for in-place aliasing (`dst == a` or `dst == b`).
///
/// ```zig
/// const Cf32 = libexact.dsp.Cf32;
/// const a = [_]Cf32{ Cf32.init(2.0, 3.0), Cf32.init(-1.0, 4.0) };
/// const b = [_]Cf32{ Cf32.init(4.0, -5.0), Cf32.init(2.0, 1.0) };
/// var out: [2]Cf32 = undefined;
/// libexact.dsp.vec.complexMul(f32, &out, &a, &b);
/// try std.testing.expectApproxEqAbs(@as(f32, 23.0), out[0].re, 1e-5);
/// try std.testing.expectApproxEqAbs(@as(f32, 2.0), out[0].im, 1e-5);
/// ```
pub fn complexMul(comptime T: type, dst: []Complex(T), a: []const Complex(T), b: []const Complex(T)) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    if (comptime types.isFloat(T)) {
        const L = comptime types.simdWidth(T);
        const V2 = @Vector(COMPLEX_LANES * L, T);
        const V = @Vector(L, T);
        const df = complexAsFlat(T, dst);
        const af = complexAsFlatConst(T, a);
        const bf = complexAsFlatConst(T, b);
        var i: usize = 0;
        while (i + L <= dst.len) : (i += L) {
            const ar, const ai = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, af, COMPLEX_LANES * i));
            const br, const bi = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, bf, COMPLEX_LANES * i));
            const rr = @mulAdd(V, ar, br, -(ai * bi));
            const ri = @mulAdd(V, ar, bi, ai * br);
            storeVec(V2, df, COMPLEX_LANES * i, std.simd.interlace(.{ rr, ri }));
        }
        while (i < dst.len) : (i += 1) dst[i] = a[i].mul(b[i]);
    } else {
        for (dst, a, b) |*d, av, bv| d.* = av.mul(bv);
    }
}

/// SIMD-vectorized interleaved complex multiply-conjugate `dst[i] = a[i] * conj(b[i])`.
pub fn complexMulConj(comptime T: type, dst: []Complex(T), a: []const Complex(T), b: []const Complex(T)) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    if (comptime types.isFloat(T)) {
        const L = comptime types.simdWidth(T);
        const V2 = @Vector(COMPLEX_LANES * L, T);
        const V = @Vector(L, T);
        const df = complexAsFlat(T, dst);
        const af = complexAsFlatConst(T, a);
        const bf = complexAsFlatConst(T, b);
        var i: usize = 0;
        while (i + L <= dst.len) : (i += L) {
            const ar, const ai = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, af, COMPLEX_LANES * i));
            const br, const bi = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, bf, COMPLEX_LANES * i));
            const rr = @mulAdd(V, ar, br, ai * bi);
            const ri = @mulAdd(V, ai, br, -(ar * bi));
            storeVec(V2, df, COMPLEX_LANES * i, std.simd.interlace(.{ rr, ri }));
        }
        while (i < dst.len) : (i += 1) dst[i] = a[i].mulConj(b[i]);
    } else {
        for (dst, a, b) |*d, av, bv| d.* = av.mulConj(bv);
    }
}

/// Complex conjugate-multiply `dst[i] = conj(a[i]) * b[i]`.
pub fn complexConjMul(comptime T: type, dst: []Complex(T), a: []const Complex(T), b: []const Complex(T)) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    if (comptime types.isFloat(T)) {
        const L = comptime types.simdWidth(T);
        const V2 = @Vector(COMPLEX_LANES * L, T);
        const V = @Vector(L, T);
        const df = complexAsFlat(T, dst);
        const af = complexAsFlatConst(T, a);
        const bf = complexAsFlatConst(T, b);
        var i: usize = 0;
        while (i + L <= dst.len) : (i += L) {
            const ar, const ai = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, af, COMPLEX_LANES * i));
            const br, const bi = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, bf, COMPLEX_LANES * i));
            const rr = @mulAdd(V, ar, br, ai * bi);
            const ri = @mulAdd(V, ar, bi, -(ai * br));
            storeVec(V2, df, COMPLEX_LANES * i, std.simd.interlace(.{ rr, ri }));
        }
        while (i < dst.len) : (i += 1) dst[i] = a[i].conjMul(b[i]);
    } else {
        for (dst, a, b) |*d, av, bv| d.* = av.conjMul(bv);
    }
}

/// Planar complex multiply `dst = a * b`.
pub fn complexMulPlanar(comptime T: type, dst: PlanarComplex(T), a: PlanarComplexConst(T), b: PlanarComplexConst(T)) void {
    const n = dst.len();
    std.debug.assert(a.len() == n and b.len() == n);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    while (i + L <= n) : (i += L) {
        const ar = loadVec(V, a.re, i);
        const ai = loadVec(V, a.im, i);
        const br = loadVec(V, b.re, i);
        const bi = loadVec(V, b.im, i);
        storeVec(V, dst.re, i, @mulAdd(V, ar, br, -(ai * bi)));
        storeVec(V, dst.im, i, @mulAdd(V, ar, bi, ai * br));
    }
    while (i < n) : (i += 1) {
        const ar = a.re[i];
        const ai = a.im[i];
        const br = b.re[i];
        const bi = b.im[i];
        dst.re[i] = @mulAdd(T, ar, br, -(ai * bi));
        dst.im[i] = @mulAdd(T, ar, bi, ai * br);
    }
}

/// Planar complex multiply-conjugate `dst = a * conj(b)`.
pub fn complexMulConjPlanar(comptime T: type, dst: PlanarComplex(T), a: PlanarComplexConst(T), b: PlanarComplexConst(T)) void {
    const n = dst.len();
    std.debug.assert(a.len() == n and b.len() == n);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    while (i + L <= n) : (i += L) {
        const ar = loadVec(V, a.re, i);
        const ai = loadVec(V, a.im, i);
        const br = loadVec(V, b.re, i);
        const bi = loadVec(V, b.im, i);
        storeVec(V, dst.re, i, @mulAdd(V, ar, br, ai * bi));
        storeVec(V, dst.im, i, @mulAdd(V, ai, br, -(ar * bi)));
    }
    while (i < n) : (i += 1) {
        const ar = a.re[i];
        const ai = a.im[i];
        const br = b.re[i];
        const bi = b.im[i];
        dst.re[i] = @mulAdd(T, ar, br, ai * bi);
        dst.im[i] = @mulAdd(T, ai, br, -(ar * bi));
    }
}

/// Complex multiply-accumulate `dst[i] += a[i] * b[i]`.
pub fn complexMac(comptime T: type, dst: []Complex(T), a: []const Complex(T), b: []const Complex(T)) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    if (comptime types.isFloat(T)) {
        const L = comptime types.simdWidth(T);
        const V2 = @Vector(COMPLEX_LANES * L, T);
        const V = @Vector(L, T);
        const df = complexAsFlat(T, dst);
        const af = complexAsFlatConst(T, a);
        const bf = complexAsFlatConst(T, b);
        var i: usize = 0;
        while (i + L <= dst.len) : (i += L) {
            const dr, const di = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, df, COMPLEX_LANES * i));
            const ar, const ai = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, af, COMPLEX_LANES * i));
            const br, const bi = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, bf, COMPLEX_LANES * i));
            const rr = @mulAdd(V, ar, br, @mulAdd(V, -ai, bi, dr));
            const ri = @mulAdd(V, ar, bi, @mulAdd(V, ai, br, di));
            storeVec(V2, df, COMPLEX_LANES * i, std.simd.interlace(.{ rr, ri }));
        }
        while (i < dst.len) : (i += 1) dst[i] = dst[i].add(a[i].mul(b[i]));
    } else {
        for (dst, a, b) |*d, av, bv| d.* = d.*.add(av.mul(bv));
    }
}

/// Complex multiply-conjugate accumulate `dst[i] += a[i] * conj(b[i])`.
pub fn complexMacConj(comptime T: type, dst: []Complex(T), a: []const Complex(T), b: []const Complex(T)) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    if (comptime types.isFloat(T)) {
        const L = comptime types.simdWidth(T);
        const V2 = @Vector(COMPLEX_LANES * L, T);
        const V = @Vector(L, T);
        const df = complexAsFlat(T, dst);
        const af = complexAsFlatConst(T, a);
        const bf = complexAsFlatConst(T, b);
        var i: usize = 0;
        while (i + L <= dst.len) : (i += L) {
            const dr, const di = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, df, COMPLEX_LANES * i));
            const ar, const ai = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, af, COMPLEX_LANES * i));
            const br, const bi = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, bf, COMPLEX_LANES * i));
            const rr = @mulAdd(V, ar, br, @mulAdd(V, ai, bi, dr));
            const ri = @mulAdd(V, ai, br, @mulAdd(V, -ar, bi, di));
            storeVec(V2, df, COMPLEX_LANES * i, std.simd.interlace(.{ rr, ri }));
        }
        while (i < dst.len) : (i += 1) dst[i] = dst[i].add(a[i].mulConj(b[i]));
    } else {
        for (dst, a, b) |*d, av, bv| d.* = d.*.add(av.mulConj(bv));
    }
}

/// Real × complex multiplication `dst[i] = c[i] * r[i]`.
pub fn realComplexMul(comptime T: type, dst: []Complex(T), c: []const Complex(T), r: []const T) void {
    std.debug.assert(dst.len == c.len and dst.len == r.len);
    if (comptime types.isFloat(T)) {
        const L = comptime types.simdWidth(T);
        const V2 = @Vector(COMPLEX_LANES * L, T);
        const V = @Vector(L, T);
        const df = complexAsFlat(T, dst);
        const cf = complexAsFlatConst(T, c);
        var i: usize = 0;
        while (i + L <= dst.len) : (i += L) {
            const vr = loadVec(V, r, i);
            const vr2: V2 = std.simd.interlace(.{ vr, vr });
            const vc = loadVec(V2, cf, COMPLEX_LANES * i);
            storeVec(V2, df, COMPLEX_LANES * i, vc * vr2);
        }
        while (i < dst.len) : (i += 1) dst[i] = c[i].scale(r[i]);
    } else {
        for (dst, c, r) |*d, cv, rv| d.* = cv.scale(rv);
    }
}

/// Complex scalar scaling `dst[i] = c[i] * s`.
pub fn complexScale(comptime T: type, dst: []Complex(T), c: []const Complex(T), s: T) void {
    std.debug.assert(dst.len == c.len);
    if (comptime types.isFloat(T)) {
        scale(T, complexAsFlat(T, dst), complexAsFlatConst(T, c), s);
    } else {
        for (dst, c) |*d, cv| d.* = cv.scale(s);
    }
}

/// Overflow-safe complex division `dst[i] = a[i] / b[i]`.
pub fn complexDiv(comptime T: type, dst: []Complex(T), a: []const Complex(T), b: []const Complex(T)) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    comptime std.debug.assert(types.isFloat(T));
    for (dst, a, b) |*d, av, bv| d.* = av.div(bv);
}

/// Overflow-safe complex reciprocal `dst[i] = 1 / a[i]`.
pub fn complexReciprocal(comptime T: type, dst: []Complex(T), a: []const Complex(T)) void {
    std.debug.assert(dst.len == a.len);
    comptime std.debug.assert(types.isFloat(T));
    for (dst, a) |*d, av| d.* = av.reciprocal();
}

/// Complex conjugation `dst[i] = conj(a[i])` (safe in-place when `dst.ptr == a.ptr`).
pub fn complexConj(comptime T: type, dst: []Complex(T), a: []const Complex(T)) void {
    std.debug.assert(dst.len == a.len);
    if (comptime types.isFloat(T)) {
        const L = comptime types.simdWidth(T);
        const V = @Vector(L, T);
        const V2 = @Vector(COMPLEX_LANES * L, T);
        const sign_vec: V2 = comptime std.simd.interlace(.{
            @as(V, @splat(@as(T, 1.0))),
            @as(V, @splat(@as(T, -1.0))),
        });
        const df = complexAsFlat(T, dst);
        const af = complexAsFlatConst(T, a);
        var i: usize = 0;
        while (i + L <= dst.len) : (i += L) {
            storeVec(V2, df, COMPLEX_LANES * i, loadVec(V2, af, COMPLEX_LANES * i) * sign_vec);
        }
        while (i < dst.len) : (i += 1) dst[i] = a[i].conj();
    } else {
        for (dst, a) |*d, av| d.* = av.conj();
    }
}

/// In-place complex conjugation.
pub fn complexConjInPlace(comptime T: type, data: []Complex(T)) void {
    complexConj(T, data, data);
}

/// Magnitude squared `dst[i] = re[i]^2 + im[i]^2` (SIMD-vectorized).
pub fn complexMagSq(comptime T: type, dst: []T, a: []const Complex(T)) void {
    std.debug.assert(dst.len == a.len);
    if (comptime types.isFloat(T)) {
        const L = comptime types.simdWidth(T);
        const V2 = @Vector(COMPLEX_LANES * L, T);
        const V = @Vector(L, T);
        const af = complexAsFlatConst(T, a);
        var i: usize = 0;
        while (i + L <= dst.len) : (i += L) {
            const ar, const ai = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, af, COMPLEX_LANES * i));
            storeVec(V, dst, i, @mulAdd(V, ar, ar, ai * ai));
        }
        while (i < dst.len) : (i += 1) dst[i] = a[i].magSq();
    } else {
        for (dst, a) |*d, av| d.* = av.magSq();
    }
}

/// Magnitude `dst[i] = |a[i]|` (`.exact` uses overflow-safe `std.math.hypot`; `.fast` uses SIMD `@sqrt(re^2+im^2)`).
pub fn complexMag(comptime T: type, dst: []T, a: []const Complex(T), accuracy: types.Accuracy) void {
    std.debug.assert(dst.len == a.len);
    comptime std.debug.assert(types.isFloat(T));
    if (accuracy == .exact) {
        for (dst, a) |*d, av| d.* = av.mag();
        return;
    }
    const L = comptime types.simdWidth(T);
    const V2 = @Vector(COMPLEX_LANES * L, T);
    const V = @Vector(L, T);
    const af = complexAsFlatConst(T, a);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        const ar, const ai = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, af, COMPLEX_LANES * i));
        storeVec(V, dst, i, @sqrt(@mulAdd(V, ar, ar, ai * ai)));
    }
    while (i < dst.len) : (i += 1) dst[i] = @sqrt(a[i].magSq());
}

/// Phase extraction `dst[i] = arg(a[i]) in [-pi, pi]` via `std.math.atan2`.
pub fn complexPhase(comptime T: type, dst: []T, a: []const Complex(T)) void {
    std.debug.assert(dst.len == a.len);
    comptime std.debug.assert(types.isFloat(T));
    for (dst, a) |*d, av| d.* = av.phase();
}

/// Rotate every element of `a` by constant complex phasor `w` (`dst[i] = a[i] * w`).
pub fn complexRotatePhasor(comptime T: type, dst: []Complex(T), a: []const Complex(T), w: Complex(T)) void {
    std.debug.assert(dst.len == a.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V2 = @Vector(COMPLEX_LANES * L, T);
    const V = @Vector(L, T);
    const wr: V = @splat(w.re);
    const wi: V = @splat(w.im);
    const df = complexAsFlat(T, dst);
    const af = complexAsFlatConst(T, a);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        const ar, const ai = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, af, COMPLEX_LANES * i));
        const rr = @mulAdd(V, ar, wr, -(ai * wi));
        const ri = @mulAdd(V, ar, wi, ai * wr);
        storeVec(V2, df, COMPLEX_LANES * i, std.simd.interlace(.{ rr, ri }));
    }
    while (i < dst.len) : (i += 1) dst[i] = a[i].mul(w);
}

/// Rotate every element of `a` by angle `theta` radians (`dst[i] = a[i] * exp(j*theta)`).
pub fn complexRotate(comptime T: type, dst: []Complex(T), a: []const Complex(T), theta: T) void {
    std.debug.assert(dst.len == a.len);
    complexRotatePhasor(T, dst, a, Complex(T).cis(theta));
}

// =============================================================================
// Dot Products (Same-Precision & Mixed-Precision Accumulation)
// =============================================================================

/// Real dot product `sum_i a[i] * b[i]`.
pub fn dot(comptime T: type, a: []const T, b: []const T) T {
    std.debug.assert(a.len == b.len);
    comptime std.debug.assert(types.isFloat(T) or types.isInt(T) or types.isFixed(T));
    if (comptime types.isFloat(T)) {
        const L = comptime types.simdWidth(T);
        const V = @Vector(L, T);
        var acc0: V = @splat(0);
        var acc1: V = @splat(0);
        var i: usize = 0;
        while (i + DOT_UNROLL_ACCUMS * L <= a.len) : (i += DOT_UNROLL_ACCUMS * L) {
            acc0 = @mulAdd(V, loadVec(V, a, i), loadVec(V, b, i), acc0);
            acc1 = @mulAdd(V, loadVec(V, a, i + L), loadVec(V, b, i + L), acc1);
        }
        while (i + L <= a.len) : (i += L) {
            acc0 = @mulAdd(V, loadVec(V, a, i), loadVec(V, b, i), acc0);
        }
        var total: T = @reduce(.Add, acc0 + acc1);
        while (i < a.len) : (i += 1) total = @mulAdd(T, a[i], b[i], total);
        return total;
    } else if (comptime types.isFixed(T)) {
        var acc: i64 = 0;
        for (a, b) |av, bv| acc = T.macWide(acc, av, bv);
        if (comptime T == Q15) return Q15.fromWideAcc(acc);
        return .{ .raw = std.math.lossyCast(i32, acc) };
    } else {
        var acc: T = 0;
        for (a, b) |av, bv| acc +%= av *% bv;
        return acc;
    }
}

/// Mixed-precision real dot product accumulating into `AccT` (e.g., `f32 -> f64`, `i16 -> i64`, `i8 -> i32`).
///
/// ```zig
/// const a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
/// const b = [_]f32{ 4.0, 3.0, 2.0, 1.0 };
/// const dp = libexact.dsp.vec.dotWide(f32, f64, &a, &b);
/// try std.testing.expectApproxEqAbs(@as(f64, 20.0), dp, 1e-12);
/// ```
pub fn dotWide(comptime T: type, comptime AccT: type, a: []const T, b: []const T) AccT {
    std.debug.assert(a.len == b.len);
    if (comptime types.isFloat(T) and types.isFloat(AccT)) {
        const L = comptime types.simdWidth(AccT);
        const VT = @Vector(L, T);
        const VA = @Vector(L, AccT);
        var acc: VA = @splat(0);
        var i: usize = 0;
        while (i + L <= a.len) : (i += L) {
            const va: VA = loadVec(VT, a, i);
            const vb: VA = loadVec(VT, b, i);
            acc = @mulAdd(VA, va, vb, acc);
        }
        var total: AccT = @reduce(.Add, acc);
        while (i < a.len) : (i += 1) {
            total = @mulAdd(AccT, @as(AccT, a[i]), @as(AccT, b[i]), total);
        }
        return total;
    } else if (comptime types.isInt(T) and types.isInt(AccT)) {
        const L = comptime types.simdWidth(AccT);
        const VT = @Vector(L, T);
        const VA = @Vector(L, AccT);
        var acc: VA = @splat(0);
        var i: usize = 0;
        while (i + L <= a.len) : (i += L) {
            const va: VA = loadVec(VT, a, i);
            const vb: VA = loadVec(VT, b, i);
            acc +%= va *% vb;
        }
        var total: AccT = @reduce(.Add, acc);
        while (i < a.len) : (i += 1) {
            total +%= @as(AccT, a[i]) *% @as(AccT, b[i]);
        }
        return total;
    } else if (comptime types.isFixed(T) and AccT == i64) {
        var acc: i64 = 0;
        for (a, b) |av, bv| acc = T.macWide(acc, av, bv);
        return acc;
    } else {
        var acc: AccT = 0;
        for (a, b) |av, bv| {
            const fa: f64 = if (comptime types.isFixed(T)) av.toFloat(f64) else if (comptime types.isInt(T)) @floatFromInt(av) else @floatCast(av);
            const fb: f64 = if (comptime types.isFixed(T)) bv.toFloat(f64) else if (comptime types.isInt(T)) @floatFromInt(bv) else @floatCast(bv);
            if (comptime types.isFloat(AccT)) acc += @floatCast(fa * fb) else acc +|= std.math.lossyCast(AccT, @round(fa * fb));
        }
        return acc;
    }
}

/// Complex dot product `sum_i a[i] * b[i]`.
pub fn complexDot(comptime T: type, a: []const Complex(T), b: []const Complex(T)) Complex(T) {
    std.debug.assert(a.len == b.len);
    if (comptime types.isFloat(T)) {
        const L = comptime types.simdWidth(T);
        const V2 = @Vector(COMPLEX_LANES * L, T);
        const V = @Vector(L, T);
        const af = complexAsFlatConst(T, a);
        const bf = complexAsFlatConst(T, b);
        var acc_r: V = @splat(0);
        var acc_i: V = @splat(0);
        var i: usize = 0;
        while (i + L <= a.len) : (i += L) {
            const ar, const ai = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, af, COMPLEX_LANES * i));
            const br, const bi = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, bf, COMPLEX_LANES * i));
            acc_r = @mulAdd(V, ar, br, @mulAdd(V, -ai, bi, acc_r));
            acc_i = @mulAdd(V, ar, bi, @mulAdd(V, ai, br, acc_i));
        }
        var res = Complex(T).init(@reduce(.Add, acc_r), @reduce(.Add, acc_i));
        while (i < a.len) : (i += 1) res = res.add(a[i].mul(b[i]));
        return res;
    }
    var acc = Complex(T).zero();
    for (a, b) |av, bv| acc = acc.add(av.mul(bv));
    return acc;
}

/// Conjugated complex dot product `sum_i a[i] * conj(b[i])` (Hermitian inner product).
pub fn complexDotConj(comptime T: type, a: []const Complex(T), b: []const Complex(T)) Complex(T) {
    std.debug.assert(a.len == b.len);
    if (comptime types.isFloat(T)) {
        const L = comptime types.simdWidth(T);
        const V2 = @Vector(COMPLEX_LANES * L, T);
        const V = @Vector(L, T);
        const af = complexAsFlatConst(T, a);
        const bf = complexAsFlatConst(T, b);
        var acc_r: V = @splat(0);
        var acc_i: V = @splat(0);
        var i: usize = 0;
        while (i + L <= a.len) : (i += L) {
            const ar, const ai = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, af, COMPLEX_LANES * i));
            const br, const bi = std.simd.deinterlace(COMPLEX_LANES, loadVec(V2, bf, COMPLEX_LANES * i));
            acc_r = @mulAdd(V, ar, br, @mulAdd(V, ai, bi, acc_r));
            acc_i = @mulAdd(V, ai, br, @mulAdd(V, -ar, bi, acc_i));
        }
        var res = Complex(T).init(@reduce(.Add, acc_r), @reduce(.Add, acc_i));
        while (i < a.len) : (i += 1) res = res.add(a[i].mulConj(b[i]));
        return res;
    }
    var acc = Complex(T).zero();
    for (a, b) |av, bv| acc = acc.add(av.mulConj(bv));
    return acc;
}

/// Mixed-precision conjugated complex dot product accumulating into `Complex(AccT)`.
pub fn complexDotConjWide(comptime T: type, comptime AccT: type, a: []const Complex(T), b: []const Complex(T)) Complex(AccT) {
    std.debug.assert(a.len == b.len);
    var re_acc: AccT = 0;
    var im_acc: AccT = 0;
    for (a, b) |av, bv| {
        const ar: AccT = if (comptime types.isFloat(T) and types.isFloat(AccT)) @floatCast(av.re) else if (comptime types.isInt(T) and types.isInt(AccT)) @as(AccT, av.re) else @floatFromInt(av.re);
        const ai: AccT = if (comptime types.isFloat(T) and types.isFloat(AccT)) @floatCast(av.im) else if (comptime types.isInt(T) and types.isInt(AccT)) @as(AccT, av.im) else @floatFromInt(av.im);
        const br: AccT = if (comptime types.isFloat(T) and types.isFloat(AccT)) @floatCast(bv.re) else if (comptime types.isInt(T) and types.isInt(AccT)) @as(AccT, bv.re) else @floatFromInt(bv.re);
        const bi: AccT = if (comptime types.isFloat(T) and types.isFloat(AccT)) @floatCast(bv.im) else if (comptime types.isInt(T) and types.isInt(AccT)) @as(AccT, bv.im) else @floatFromInt(bv.im);
        if (comptime types.isFloat(AccT)) {
            re_acc = @mulAdd(AccT, ar, br, @mulAdd(AccT, ai, bi, re_acc));
            im_acc = @mulAdd(AccT, ai, br, @mulAdd(AccT, -ar, bi, im_acc));
        } else {
            re_acc +%= ar *% br +% ai *% bi;
            im_acc +%= ai *% br -% ar *% bi;
        }
    }
    return Complex(AccT).init(re_acc, im_acc);
}

// =============================================================================
// Horizontal Reductions, Min/Max, Argmin/Argmax, Normalization
// =============================================================================

/// Horizontal sum `sum_i a[i]`.
pub fn sum(comptime T: type, a: []const T) T {
    if (a.len == 0) return if (comptime types.isFixed(T)) T.ZERO else 0;
    if (comptime types.isFixed(T)) {
        var acc = T.ZERO;
        for (a) |v| acc = acc.add(v);
        return acc;
    }
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + L <= a.len) : (i += L) {
        const v = loadVec(V, a, i);
        acc = if (comptime types.isInt(T)) acc +% v else acc + v;
    }
    var total: T = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) {
        total = if (comptime types.isInt(T)) total +% a[i] else total + a[i];
    }
    return total;
}

/// Mixed-precision horizontal sum accumulating into `AccT`.
pub fn sumWide(comptime T: type, comptime AccT: type, a: []const T) AccT {
    if (a.len == 0) return 0;
    if (comptime (types.isFloat(T) and types.isFloat(AccT)) or (types.isInt(T) and types.isInt(AccT))) {
        const L = comptime types.simdWidth(AccT);
        const VT = @Vector(L, T);
        const VA = @Vector(L, AccT);
        var acc: VA = @splat(0);
        var i: usize = 0;
        while (i + L <= a.len) : (i += L) {
            const v: VA = loadVec(VT, a, i);
            acc = if (comptime types.isInt(AccT)) acc +% v else acc + v;
        }
        var total: AccT = @reduce(.Add, acc);
        while (i < a.len) : (i += 1) {
            total = if (comptime types.isInt(AccT)) total +% @as(AccT, a[i]) else total + @as(AccT, a[i]);
        }
        return total;
    }
    var total: AccT = 0;
    for (a) |v| {
        if (comptime types.isFixed(T)) {
            if (comptime types.isFloat(AccT)) total += v.toFloat(AccT) else total +|= @as(AccT, v.raw);
        } else {
            total += @floatFromInt(v);
        }
    }
    return total;
}

/// Horizontal product `prod_i a[i]` (returns `1` for empty slice, or `ONE_MINUS_EPS` for empty fixed-point).
pub fn prod(comptime T: type, a: []const T) T {
    if (comptime types.isFixed(T)) {
        if (a.len == 0) return T.ONE_MINUS_EPS;
        var acc = a[0];
        for (a[1..]) |v| acc = acc.mul(v);
        return acc;
    }
    var acc: T = 1;
    for (a) |v| acc = if (comptime types.isInt(T)) acc *% v else acc * v;
    return acc;
}

/// Energy / sum of squares `sum_i a[i]^2`.
pub fn sumSq(comptime T: type, a: []const T) T {
    return dot(T, a, a);
}

/// Mixed-precision sum of squares accumulating into `AccT`.
pub fn sumSqWide(comptime T: type, comptime AccT: type, a: []const T) AccT {
    return dotWide(T, AccT, a, a);
}

/// Complex total energy `sum_i |a[i]|^2` accumulated in `f64`.
pub fn complexEnergy(comptime T: type, a: []const Complex(T)) f64 {
    comptime std.debug.assert(types.isFloat(T));
    const flat = complexAsFlatConst(T, a);
    return dotWide(T, f64, flat, flat);
}

/// Overflow- and underflow-safe scaled L2 normalization on a flat float slice.
fn normalizeFlat(comptime T: type, dst: []T, a: []const T, min_norm: T) T {
    std.debug.assert(dst.len == a.len);
    comptime std.debug.assert(types.isFloat(T));
    if (a.len == 0) return 0;

    var max_abs: f64 = 0.0;
    var has_nan = false;
    var has_inf = false;
    for (a) |v| {
        const vf: f64 = @floatCast(v);
        if (std.math.isNan(vf)) {
            has_nan = true;
        } else if (std.math.isInf(vf)) {
            has_inf = true;
        } else {
            const av = @abs(vf);
            if (av > max_abs) max_abs = av;
        }
    }
    if (has_nan) {
        @memset(dst, 0);
        return std.math.nan(T);
    }
    if (has_inf) {
        @memset(dst, 0);
        return std.math.inf(T);
    }
    if (max_abs == 0.0) {
        @memset(dst, 0);
        return 0;
    }

    var sum_sq: f64 = 0.0;
    for (a) |v| {
        const s: f64 = @as(f64, @floatCast(v)) / max_abs;
        sum_sq = @mulAdd(f64, s, s, sum_sq);
    }
    const sqrt_sum = @sqrt(sum_sq);
    const nrm: T = @floatCast(max_abs * sqrt_sum);
    if (!(nrm > min_norm) or !std.math.isFinite(nrm)) {
        @memset(dst, 0);
        return nrm;
    }
    const inv_sqrt_sum = 1.0 / sqrt_sum;
    for (dst, a) |*d, v| {
        const scaled = (@as(f64, @floatCast(v)) / max_abs) * inv_sqrt_sum;
        d.* = @floatCast(scaled);
    }
    return nrm;
}

/// Normalize real vector by its L2 norm (`dst = a / ||a||_2`) using overflow- and
/// underflow-safe max-scaled sum-of-squares accumulation. Returns computed L2 norm.
/// If norm <= `min_norm` or non-finite, `dst` is zeroed and the norm is returned.
pub fn normalize(comptime T: type, dst: []T, a: []const T, min_norm: T) T {
    return normalizeFlat(T, dst, a, min_norm);
}

/// Normalize complex vector by its L2 norm (`dst = a / sqrt(sum |a|^2)`) using overflow-
/// and underflow-safe max-scaled sum-of-squares accumulation. Returns L2 norm.
pub fn complexNormalize(comptime T: type, dst: []Complex(T), a: []const Complex(T), min_norm: T) T {
    std.debug.assert(dst.len == a.len);
    comptime std.debug.assert(types.isFloat(T));
    return normalizeFlat(T, complexAsFlat(T, dst), complexAsFlatConst(T, a), min_norm);
}

/// Elementwise minimum `dst[i] = min(a[i], b[i])`.
pub fn minSlice(comptime T: type, dst: []T, a: []const T, b: []const T) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        storeVec(V, dst, i, @min(loadVec(V, a, i), loadVec(V, b, i)));
    }
    while (i < dst.len) : (i += 1) dst[i] = @min(a[i], b[i]);
}

/// Elementwise maximum `dst[i] = max(a[i], b[i])`.
pub fn maxSlice(comptime T: type, dst: []T, a: []const T, b: []const T) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        storeVec(V, dst, i, @max(loadVec(V, a, i), loadVec(V, b, i)));
    }
    while (i < dst.len) : (i += 1) dst[i] = @max(a[i], b[i]);
}

pub fn MinMaxResult(comptime T: type) type {
    return struct {
        min_val: T,
        max_val: T,
        min_idx: usize,
        max_idx: usize,
    };
}

/// Minimum value in `a` (returns `null` if empty).
pub fn minVal(comptime T: type, a: []const T) ?T {
    if (a.len == 0) return null;
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    var best = a[0];
    if (a.len >= L) {
        var vmin = loadVec(V, a, 0);
        i = L;
        while (i + L <= a.len) : (i += L) {
            vmin = @min(vmin, loadVec(V, a, i));
        }
        best = @reduce(.Min, vmin);
    }
    while (i < a.len) : (i += 1) best = @min(best, a[i]);
    return best;
}

/// Maximum value in `a` (returns `null` if empty).
pub fn maxVal(comptime T: type, a: []const T) ?T {
    if (a.len == 0) return null;
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    var best = a[0];
    if (a.len >= L) {
        var vmax = loadVec(V, a, 0);
        i = L;
        while (i + L <= a.len) : (i += L) {
            vmax = @max(vmax, loadVec(V, a, i));
        }
        best = @reduce(.Max, vmax);
    }
    while (i < a.len) : (i += 1) best = @max(best, a[i]);
    return best;
}

/// Index of minimum value in `a` (returns `null` if empty).
/// For floating-point slices, skips `NaN` elements whenever any non-`NaN` element exists
/// (matching `minVal`), returning `0` only if every element is `NaN`.
pub fn argmin(comptime T: type, a: []const T) ?usize {
    if (a.len == 0) return null;
    if (comptime types.isFloat(T)) {
        var i: usize = 0;
        while (i < a.len and std.math.isNan(a[i])) : (i += 1) {}
        if (i == a.len) return 0;
        var best_idx: usize = i;
        var best_val = a[i];
        for (a[i + 1 ..], i + 1..) |v, idx| {
            if (v < best_val) {
                best_val = v;
                best_idx = idx;
            }
        }
        return best_idx;
    }
    var best_idx: usize = 0;
    var best_val = a[0];
    for (a[1..], 1..) |v, idx| {
        if (v < best_val) {
            best_val = v;
            best_idx = idx;
        }
    }
    return best_idx;
}

/// Index of maximum value in `a` (returns `null` if empty).
/// For floating-point slices, skips `NaN` elements whenever any non-`NaN` element exists
/// (matching `maxVal`), returning `0` only if every element is `NaN`.
pub fn argmax(comptime T: type, a: []const T) ?usize {
    if (a.len == 0) return null;
    if (comptime types.isFloat(T)) {
        var i: usize = 0;
        while (i < a.len and std.math.isNan(a[i])) : (i += 1) {}
        if (i == a.len) return 0;
        var best_idx: usize = i;
        var best_val = a[i];
        for (a[i + 1 ..], i + 1..) |v, idx| {
            if (v > best_val) {
                best_val = v;
                best_idx = idx;
            }
        }
        return best_idx;
    }
    var best_idx: usize = 0;
    var best_val = a[0];
    for (a[1..], 1..) |v, idx| {
        if (v > best_val) {
            best_val = v;
            best_idx = idx;
        }
    }
    return best_idx;
}

/// Single-pass min, max, argmin, and argmax (returns `null` if empty).
/// For floating-point slices, skips `NaN` elements whenever any non-`NaN` element exists
/// (matching `minVal` / `maxVal`), returning index `0` with `NaN` values only if all elements are `NaN`.
pub fn minMaxArg(comptime T: type, a: []const T) ?MinMaxResult(T) {
    if (a.len == 0) return null;
    if (comptime types.isFloat(T)) {
        var i: usize = 0;
        while (i < a.len and std.math.isNan(a[i])) : (i += 1) {}
        if (i == a.len) {
            return .{
                .min_val = a[0],
                .max_val = a[0],
                .min_idx = 0,
                .max_idx = 0,
            };
        }
        var res = MinMaxResult(T){
            .min_val = a[i],
            .max_val = a[i],
            .min_idx = i,
            .max_idx = i,
        };
        for (a[i + 1 ..], i + 1..) |v, idx| {
            if (v < res.min_val) {
                res.min_val = v;
                res.min_idx = idx;
            }
            if (v > res.max_val) {
                res.max_val = v;
                res.max_idx = idx;
            }
        }
        return res;
    }
    var res = MinMaxResult(T){
        .min_val = a[0],
        .max_val = a[0],
        .min_idx = 0,
        .max_idx = 0,
    };
    for (a[1..], 1..) |v, idx| {
        if (v < res.min_val) {
            res.min_val = v;
            res.min_idx = idx;
        }
        if (v > res.max_val) {
            res.max_val = v;
            res.max_idx = idx;
        }
    }
    return res;
}

/// Index and value of maximum magnitude-squared element in complex slice `a`.
pub fn complexArgmaxMagSq(comptime T: type, a: []const Complex(T)) ?struct { idx: usize, mag_sq: T } {
    if (a.len == 0) return null;
    if (comptime types.isFloat(T)) {
        var i: usize = 0;
        while (i < a.len and std.math.isNan(a[i].magSq())) : (i += 1) {}
        if (i == a.len) return .{ .idx = 0, .mag_sq = a[0].magSq() };
        var best_idx: usize = i;
        var best_m2 = a[i].magSq();
        for (a[i + 1 ..], i + 1..) |z, idx| {
            const m2 = z.magSq();
            if (m2 > best_m2) {
                best_m2 = m2;
                best_idx = idx;
            }
        }
        return .{ .idx = best_idx, .mag_sq = best_m2 };
    }
    var best_idx: usize = 0;
    var best_m2 = a[0].magSq();
    for (a[1..], 1..) |z, idx| {
        const m2 = z.magSq();
        if (m2 > best_m2) {
            best_m2 = m2;
            best_idx = idx;
        }
    }
    return .{ .idx = best_idx, .mag_sq = best_m2 };
}

// =============================================================================
// Masked Operations & Conditional Selection
// =============================================================================

/// Conditional selection `dst[i] = mask[i] ? a[i] : b[i]` via SIMD `@select`.
pub fn select(comptime T: type, dst: []T, mask: []const bool, a: []const T, b: []const T) void {
    std.debug.assert(dst.len == mask.len and dst.len == a.len and dst.len == b.len);
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const M = @Vector(L, bool);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        const vm = loadVec(M, mask, i);
        storeVec(V, dst, i, @select(T, vm, loadVec(V, a, i), loadVec(V, b, i)));
    }
    while (i < dst.len) : (i += 1) dst[i] = if (mask[i]) a[i] else b[i];
}

/// Masked addition: `dst[i] = mask[i] ? (a[i] + b[i]) : a[i]`.
pub fn maskedAdd(comptime T: type, dst: []T, mask: []const bool, a: []const T, b: []const T) void {
    std.debug.assert(dst.len == mask.len and dst.len == a.len and dst.len == b.len);
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const M = @Vector(L, bool);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        const va = loadVec(V, a, i);
        const vb = loadVec(V, b, i);
        const s = if (comptime types.isInt(T)) va +% vb else va + vb;
        storeVec(V, dst, i, @select(T, loadVec(M, mask, i), s, va));
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = if (mask[i]) (if (comptime types.isInt(T)) a[i] +% b[i] else a[i] + b[i]) else a[i];
    }
}

/// Masked multiply: `dst[i] = mask[i] ? (a[i] * b[i]) : a[i]`.
pub fn maskedMul(comptime T: type, dst: []T, mask: []const bool, a: []const T, b: []const T) void {
    std.debug.assert(dst.len == mask.len and dst.len == a.len and dst.len == b.len);
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const M = @Vector(L, bool);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        const va = loadVec(V, a, i);
        const vb = loadVec(V, b, i);
        const p = if (comptime types.isInt(T)) va *% vb else va * vb;
        storeVec(V, dst, i, @select(T, loadVec(M, mask, i), p, va));
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = if (mask[i]) (if (comptime types.isInt(T)) a[i] *% b[i] else a[i] * b[i]) else a[i];
    }
}

/// Masked fill: `if (mask[i]) dst[i] = value`.
pub fn maskedFill(comptime T: type, dst: []T, mask: []const bool, value: T) void {
    std.debug.assert(dst.len == mask.len);
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const M = @Vector(L, bool);
    const vv: V = @splat(value);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        storeVec(V, dst, i, @select(T, loadVec(M, mask, i), vv, loadVec(V, dst, i)));
    }
    while (i < dst.len) : (i += 1) {
        if (mask[i]) dst[i] = value;
    }
}

// =============================================================================
// Prefix Sums & Cumulative Products (SIMD Block Scan via `std.simd.prefixScan`)
// =============================================================================

inline fn simdPrefixAdd(comptime T: type, comptime L: usize, v: @Vector(L, T)) @Vector(L, T) {
    const V = @Vector(L, T);
    if (comptime types.isFloat(T)) {
        return std.simd.prefixScan(.Add, SCAN_HOP_UNIT, v);
    }
    // Use wrapping modular addition on integers so arbitrary inputs never trap on overflow.
    const WrapAdd = struct {
        fn op(x: V, y: V) V {
            return x +% y;
        }
    };
    return std.simd.prefixScanWithFunc(SCAN_HOP_UNIT, v, void, WrapAdd.op, 0);
}

inline fn simdPrefixMul(comptime T: type, comptime L: usize, v: @Vector(L, T)) @Vector(L, T) {
    const V = @Vector(L, T);
    if (comptime types.isFloat(T)) {
        return std.simd.prefixScan(.Mul, SCAN_HOP_UNIT, v);
    }
    // Use wrapping modular multiplication on integers so arbitrary inputs never trap on overflow.
    const WrapMul = struct {
        fn op(x: V, y: V) V {
            return x *% y;
        }
    };
    return std.simd.prefixScanWithFunc(SCAN_HOP_UNIT, v, void, WrapMul.op, 1);
}

/// Inclusive prefix sum `dst[i] = sum_{k=0..i} a[k]` (SIMD block scan, safe in-place).
///
/// ```zig
/// const vals = [_]i32{ 1, 2, 3, 4, 5 };
/// var out: [5]i32 = undefined;
/// libexact.dsp.vec.prefixSumInclusive(i32, &out, &vals);
/// try std.testing.expectEqualSlices(i32, &.{ 1, 3, 6, 10, 15 }, &out);
/// ```
pub fn prefixSumInclusive(comptime T: type, dst: []T, a: []const T) void {
    std.debug.assert(dst.len == a.len);
    if (a.len == 0) return;
    if (comptime types.isFixed(T)) {
        var acc = T.ZERO;
        for (dst, a) |*d, v| {
            acc = acc.add(v);
            d.* = acc;
        }
        return;
    }
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var carry: T = 0;
    var i: usize = 0;
    while (i + L <= a.len) : (i += L) {
        const local = simdPrefixAdd(T, L, loadVec(V, a, i));
        const vcarry: V = @splat(carry);
        const out = if (comptime types.isInt(T)) local +% vcarry else local + vcarry;
        storeVec(V, dst, i, out);
        carry = out[L - 1];
    }
    while (i < a.len) : (i += 1) {
        carry = if (comptime types.isInt(T)) carry +% a[i] else carry + a[i];
        dst[i] = carry;
    }
}

/// Exclusive prefix sum `dst[0] = 0`, `dst[i] = sum_{k=0..i-1} a[k]` (SIMD block scan, safe in-place).
pub fn prefixSumExclusive(comptime T: type, dst: []T, a: []const T) void {
    std.debug.assert(dst.len == a.len);
    if (a.len == 0) return;
    if (comptime types.isFixed(T)) {
        var acc = T.ZERO;
        for (dst, a) |*d, v| {
            d.* = acc;
            acc = acc.add(v);
        }
        return;
    }
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var carry: T = 0;
    var i: usize = 0;
    while (i + L <= a.len) : (i += L) {
        const local = simdPrefixAdd(T, L, loadVec(V, a, i));
        const local_excl = std.simd.shiftElementsRight(local, SCAN_HOP_UNIT, @as(T, 0));
        const vcarry: V = @splat(carry);
        const out = if (comptime types.isInt(T)) local_excl +% vcarry else local_excl + vcarry;
        storeVec(V, dst, i, out);
        carry = if (comptime types.isInt(T)) carry +% local[L - 1] else carry + local[L - 1];
    }
    while (i < a.len) : (i += 1) {
        const cur = a[i];
        dst[i] = carry;
        carry = if (comptime types.isInt(T)) carry +% cur else carry + cur;
    }
}

/// Cumulative product `dst[i] = prod_{k=0..i} a[k]` (SIMD block scan, safe in-place).
pub fn cumProd(comptime T: type, dst: []T, a: []const T) void {
    std.debug.assert(dst.len == a.len);
    if (a.len == 0) return;
    if (comptime types.isFixed(T)) {
        var acc = a[0];
        dst[0] = acc;
        for (dst[1..], a[1..]) |*d, v| {
            acc = acc.mul(v);
            d.* = acc;
        }
        return;
    }
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var carry: T = 1;
    var i: usize = 0;
    while (i + L <= a.len) : (i += L) {
        const local = simdPrefixMul(T, L, loadVec(V, a, i));
        const vcarry: V = @splat(carry);
        const out = if (comptime types.isInt(T)) local *% vcarry else local * vcarry;
        storeVec(V, dst, i, out);
        carry = out[L - 1];
    }
    while (i < a.len) : (i += 1) {
        carry = if (comptime types.isInt(T)) carry *% a[i] else carry * a[i];
        dst[i] = carry;
    }
}

test "vec: real SIMD arithmetic, unaligned slices, FMA, dot, normalize, prefix, masked" {
    // Use odd length 19 + offset 1 to verify SIMD tails AND unaligned loads/stores.
    var raw_a: [20]f32 = undefined;
    var raw_b: [20]f32 = undefined;
    var raw_c: [20]f32 = undefined;
    var raw_out: [20]f32 = undefined;
    for (0..20) |i| {
        raw_a[i] = @as(f32, @floatFromInt(i)) + 1.0;
        raw_b[i] = @as(f32, @floatFromInt(i)) * 0.5 + 0.25;
        raw_c[i] = -1.5;
    }
    const a = raw_a[1..20];
    const b = raw_b[1..20];
    const c = raw_c[1..20];
    const out = raw_out[1..20];

    add(f32, out, a, b);
    for (out, a, b) |o, av, bv| try std.testing.expectApproxEqAbs(av + bv, o, 1e-6);

    fma(f32, out, a, b, c);
    for (out, a, b, c) |o, av, bv, cv| try std.testing.expectApproxEqAbs(av * bv + cv, o, 1e-5);

    const d = dot(f32, a, b);
    const dw = dotWide(f32, f64, a, b);
    try std.testing.expectApproxEqAbs(@as(f64, d), dw, 1e-3);

    const nrm = normalize(f32, out, a, 1e-12);
    try std.testing.expect(nrm > 1.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), @sqrt(sumSq(f32, out)), 1e-5);

    const mm = minMaxArg(f32, a).?;
    try std.testing.expectEqual(@as(usize, 0), mm.min_idx);
    try std.testing.expectEqual(@as(usize, a.len - 1), mm.max_idx);

    // SIMD prefix scans across multi-block + tail lengths (both out-of-place & in-place)
    var ps: [11]i32 = undefined;
    const vals = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    prefixSumInclusive(i32, &ps, &vals);
    try std.testing.expectEqualSlices(i32, &.{ 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66 }, &ps);
    prefixSumExclusive(i32, &ps, &vals);
    try std.testing.expectEqualSlices(i32, &.{ 0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55 }, &ps);
    // In-place exclusive prefix sum
    var ip_vals = vals;
    prefixSumExclusive(i32, &ip_vals, &ip_vals);
    try std.testing.expectEqualSlices(i32, &ps, &ip_vals);

    var cp: [5]i32 = undefined;
    cumProd(i32, &cp, vals[0..5]);
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 6, 24, 120 }, &cp);

    var f_in = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0 };
    var f_ps: [9]f32 = undefined;
    prefixSumInclusive(f32, &f_ps, &f_in);
    try std.testing.expectApproxEqAbs(@as(f32, 45.0), f_ps[8], 1e-5);
    var f_cp = [_]f32{ 1.0, 2.0, 1.5, 2.0, 0.5, 4.0, 0.25, 2.0, 3.0 };
    cumProd(f32, &f_cp, &f_cp);
    try std.testing.expectApproxEqAbs(@as(f32, 18.0), f_cp[8], 1e-5);

    var mask = [_]bool{ true, false, true, false, true };
    var sdst: [5]i32 = undefined;
    const bvals = [_]i32{ 10, 20, 30, 40, 50 };
    select(i32, &sdst, &mask, vals[0..5], &bvals);
    try std.testing.expectEqualSlices(i32, &.{ 1, 20, 3, 40, 5 }, &sdst);

    var sat_dst: [4]i8 = undefined;
    const sa = [_]i8{ 100, -100, 50, -50 };
    const sb = [_]i8{ 50, -50, 10, 20 };
    addSat(i8, &sat_dst, &sa, &sb);
    try std.testing.expectEqualSlices(i8, &.{ 127, -128, 60, -30 }, &sat_dst);
}

test "vec: complex SIMD arithmetic, planar, dotConj, rotate, magSq, mac" {
    var a: [17]types.Cf32 = undefined;
    var b: [17]types.Cf32 = undefined;
    var dst: [17]types.Cf32 = undefined;
    var r: [17]f32 = undefined;
    for (0..17) |i| {
        const fi: f32 = @floatFromInt(i);
        a[i] = types.Cf32.init(fi - 4.0, 0.5 * fi + 1.0);
        b[i] = types.Cf32.init(1.0 + 0.25 * fi, -0.75 * fi + 2.0);
        r[i] = 0.5 * fi;
    }

    complexMul(f32, &dst, &a, &b);
    for (dst, a, b) |d, av, bv| {
        const exp = av.mul(bv);
        try std.testing.expectApproxEqAbs(exp.re, d.re, 1e-4);
        try std.testing.expectApproxEqAbs(exp.im, d.im, 1e-4);
    }

    complexMulConj(f32, &dst, &a, &b);
    for (dst, a, b) |d, av, bv| {
        const exp = av.mulConj(bv);
        try std.testing.expectApproxEqAbs(exp.re, d.re, 1e-4);
        try std.testing.expectApproxEqAbs(exp.im, d.im, 1e-4);
    }

    complexConjMul(f32, &dst, &a, &b);
    for (dst, a, b) |d, av, bv| {
        const exp = av.conjMul(bv);
        try std.testing.expectApproxEqAbs(exp.re, d.re, 1e-4);
        try std.testing.expectApproxEqAbs(exp.im, d.im, 1e-4);
    }

    @memset(&dst, types.Cf32.init(1.0, -2.0));
    complexMac(f32, &dst, &a, &b);
    for (dst, a, b) |d, av, bv| {
        const exp = types.Cf32.init(1.0, -2.0).add(av.mul(bv));
        try std.testing.expectApproxEqAbs(exp.re, d.re, 1e-4);
        try std.testing.expectApproxEqAbs(exp.im, d.im, 1e-4);
    }

    const dc = complexDotConj(f32, &a, &b);
    const dcw = complexDotConjWide(f32, f64, &a, &b);
    try std.testing.expectApproxEqAbs(@as(f64, dc.re), dcw.re, 1e-2);
    try std.testing.expectApproxEqAbs(@as(f64, dc.im), dcw.im, 1e-2);

    // Rotation by pi/2 == multiply by j
    complexRotate(f32, &dst, &a, std.math.pi / 2.0);
    for (dst, a) |d, av| {
        try std.testing.expectApproxEqAbs(-av.im, d.re, 1e-4);
        try std.testing.expectApproxEqAbs(av.re, d.im, 1e-4);
    }

    var m2: [17]f32 = undefined;
    complexMagSq(f32, &m2, &a);
    for (m2, a) |v, av| try std.testing.expectApproxEqAbs(av.magSq(), v, 1e-4);

    realComplexMul(f32, &dst, &a, &r);
    for (dst, a, r) |d, av, rv| {
        try std.testing.expectApproxEqAbs(av.re * rv, d.re, 1e-4);
        try std.testing.expectApproxEqAbs(av.im * rv, d.im, 1e-4);
    }

    // Overflow/underflow-safe real and complex normalization
    var huge_out: [2]f64 = undefined;
    const huge_in = [_]f64{ 1e200, 1e200 };
    const huge_nrm = normalize(f64, &huge_out, &huge_in, 0.0);
    try std.testing.expectApproxEqRel(@as(f64, 1e200 * std.math.sqrt2), huge_nrm, 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, std.math.sqrt1_2), huge_out[0], 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, std.math.sqrt1_2), huge_out[1], 1e-14);

    const sub_in = [_]f32{std.math.floatTrueMin(f32)};
    var sub_out: [1]f32 = undefined;
    const sub_nrm = normalize(f32, &sub_out, &sub_in, 0.0);
    try std.testing.expectEqual(std.math.floatTrueMin(f32), sub_nrm);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sub_out[0], 1e-6);

    var chuge_out: [2]types.Cf64 = undefined;
    const chuge_in = [_]types.Cf64{ types.Cf64.init(1e200, 0.0), types.Cf64.init(0.0, 1e200) };
    const chuge_nrm = complexNormalize(f64, &chuge_out, &chuge_in, 0.0);
    try std.testing.expectApproxEqRel(@as(f64, 1e200 * std.math.sqrt2), chuge_nrm, 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, std.math.sqrt1_2), chuge_out[0].re, 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, std.math.sqrt1_2), chuge_out[1].im, 1e-14);

    const csub_in = [_]types.Cf32{types.Cf32.init(std.math.floatTrueMin(f32), 0.0)};
    var csub_out: [1]types.Cf32 = undefined;
    const csub_nrm = complexNormalize(f32, &csub_out, &csub_in, 0.0);
    try std.testing.expectEqual(std.math.floatTrueMin(f32), csub_nrm);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), csub_out[0].re, 1e-6);

    // Q15 / Q31 cumProd preserves exact first element without multiplying by ONE_MINUS_EPS
    const q15_in = [_]Q15{ Q15.NEG_ONE, Q15.fromFloat(f32, 0.5) };
    var q15_out: [2]Q15 = undefined;
    cumProd(Q15, &q15_out, &q15_in);
    try std.testing.expectEqual(Q15.NEG_ONE.raw, q15_out[0].raw);
    try std.testing.expectEqual(Q15.fromFloat(f32, -0.5).raw, q15_out[1].raw);

    var q31_ip = [_]Q31{ Q31.NEG_ONE, Q31.fromFloat(f64, 0.5) };
    cumProd(Q31, &q31_ip, &q31_ip);
    try std.testing.expectEqual(Q31.NEG_ONE.raw, q31_ip[0].raw);
    try std.testing.expectEqual(Q31.fromFloat(f64, -0.5).raw, q31_ip[1].raw);

    // NaN-skipping consistency across minVal/maxVal/argmin/argmax/minMaxArg/complexArgmaxMagSq
    const nan32 = std.math.nan(f32);
    const mixed = [_]f32{ nan32, 5.0, 2.0, nan32 };
    try std.testing.expectEqual(@as(f32, 2.0), minVal(f32, &mixed).?);
    try std.testing.expectEqual(@as(f32, 5.0), maxVal(f32, &mixed).?);
    try std.testing.expectEqual(@as(usize, 2), argmin(f32, &mixed).?);
    try std.testing.expectEqual(@as(usize, 1), argmax(f32, &mixed).?);
    try std.testing.expectEqual(minVal(f32, &mixed).?, mixed[argmin(f32, &mixed).?]);
    try std.testing.expectEqual(maxVal(f32, &mixed).?, mixed[argmax(f32, &mixed).?]);
    const mm = minMaxArg(f32, &mixed).?;
    try std.testing.expectEqual(@as(f32, 2.0), mm.min_val);
    try std.testing.expectEqual(@as(f32, 5.0), mm.max_val);
    try std.testing.expectEqual(@as(usize, 2), mm.min_idx);
    try std.testing.expectEqual(@as(usize, 1), mm.max_idx);

    const all_nan = [_]f64{ std.math.nan(f64), std.math.nan(f64) };
    try std.testing.expectEqual(@as(usize, 0), argmin(f64, &all_nan).?);
    try std.testing.expectEqual(@as(usize, 0), argmax(f64, &all_nan).?);
    const mm_nan = minMaxArg(f64, &all_nan).?;
    try std.testing.expect(std.math.isNan(mm_nan.min_val) and std.math.isNan(mm_nan.max_val));
    try std.testing.expectEqual(@as(usize, 0), mm_nan.min_idx);
    try std.testing.expectEqual(@as(usize, 0), mm_nan.max_idx);

    const cmixed = [_]types.Cf32{ types.Cf32.init(nan32, 0.0), types.Cf32.init(3.0, 4.0), types.Cf32.init(1.0, 0.0) };
    const cmax = complexArgmaxMagSq(f32, &cmixed).?;
    try std.testing.expectEqual(@as(usize, 1), cmax.idx);
    try std.testing.expectApproxEqAbs(@as(f32, 25.0), cmax.mag_sq, 1e-6);
}
