//! Freestanding Lattice Reduction (Gauss 2D & Cholesky/Gram LLL)
//!
//! Target: Freestanding (CPU host + `nvptx64` / `wasm` / embedded). Zero `std.Io`,
//! `std.Thread`, or external dependencies.
//!
//! Invariants:
//! - Comptime path (`lllReduceChol`, `lllReduceGram`, `lllReduceEuclidean`, `lllReduceWeighted`)
//!   is parameterized on dimension `D`, integer basis type `IntT` (`i64`..`i512`),
//!   and floating-point GSO type `FloatT` (`f64` or `f128`), with zero heap allocation.
//! - SIMD Cholesky path pads row width to `VEC_D = ceilPow2(D)` (`4, 8, 16`) so
//!   dot products and GSO updates lower directly to wide vector ops on any ISA
//!   (AVX-512, AVX2, NEON, SVE2, RVV, SIMD128).
//! - Dynamic path (`lllReduceGramDynamic`) provides an allocator-backed `i64`/`f64`
//!   runtime-dimension solver for dynamic callers and the C ABI.
//!
//! Example:
//! ```zig
//! // 1) Exact 2D Lagrange-Gauss reduction
//! var v0: [2]i64 = .{ 1_000_003, 0 };
//! var v1: [2]i64 = .{ 314_159, 1 };
//! libexact.gaussReduce2D(i64, &v0, &v1);
//! const n0 = v0[0] * v0[0] + v0[1] * v0[1];
//! const n1 = v1[0] * v1[0] + v1[1] * v1[1];
//! try std.testing.expect(n0 <= n1 and n0 < 2_000_000);
//!
//! // 2) 4D Euclidean Cholesky-LLL reduction
//! var basis: [4][4]i128 = .{
//!     .{ 1, 1, 1, 1 },
//!     .{ -1, 0, 2, 1 },
//!     .{ 3, 5, 6, 1 },
//!     .{ 10, 17, 23, 7 },
//! };
//! libexact.lllReduceEuclidean(4, i128, f64, &basis, .{});
//! const b0_sq = basis[0][0] * basis[0][0] + basis[0][1] * basis[0][1] +
//!     basis[0][2] * basis[0][2] + basis[0][3] * basis[0][3];
//! try std.testing.expect(b0_sq <= 4);
//! ```

const std = @import("std");

/// Minimum positive-definite diagonal pivot threshold in Gram Cholesky factorization `G = L * L^T`.
const CHOLESKY_EPS: f64 = 1e-18;
/// Standard near-optimal Lovász reduction parameter `delta in (1/4, 1)`
/// (Lenstra, Lenstra & Lovász, *Factoring Polynomials with Rational Coefficients*, 1982).
pub const DEFAULT_LOVASZ_DELTA: f64 = 0.99;
/// Default iteration guard on LLL swap/advance steps ensuring bounded termination
/// even under floating-point Gram-Schmidt numerical drift.
pub const DEFAULT_MAX_STEPS: usize = 4000;
/// Default cap on repeated size-reduction sweeps per LLL step before testing the Lovász condition.
pub const DEFAULT_MAX_SIZE_PASSES: usize = 12;
/// Baseline iteration constant for 2D Lagrange-Gauss reduction (`gaussReduce2D`
/// scales its iteration bound dynamically as `2 * @bitSizeOf(IntT) + 16` to handle
/// worst-case Fibonacci bases across `i64`..`i512`).
pub const DEFAULT_GAUSS_MAX_ITERS: usize = 256;

/// Minimum padded SIMD vector lane width for Cholesky/GSO rows (`>= 4` lanes).
const MIN_CHOL_SIMD_LANES: usize = 4;
/// Bit headroom reserved below `@bitSizeOf(IntT)` in `roundFloatToInt` so exact values
/// stay in `[-maxInt(IntT), maxInt(IntT)]` (`exp <= bits - 2`).
const ROUND_INT_GUARD_BITS: i32 = 2;

/// IEEE 754-2008 binary64 (`f64`) bit-layout parameters derived from `std.math`:
/// 1 sign bit (bit 63), 11 biased exponent bits (bias = 1023, mask = `0x7ff`), 52 fractional significand bits.
const F64_EXP_BIAS: i32 = std.math.floatExponentMax(f64);
const F64_MANT_BITS: i32 = std.math.floatFractionalBits(f64);
const F64_SIGN_SHIFT: u6 = @intCast(@bitSizeOf(f64) - 1);
const F64_EXP_MASK: u64 = (@as(u64, 1) << std.math.floatExponentBits(f64)) - 1;

/// IEEE 754-2008 binary128 (`f128`) bit-layout parameters derived from `std.math`:
/// 1 sign bit (bit 127), 15 biased exponent bits (bias = 16383, mask = `0x7fff`), 112 fractional significand bits.
const F128_EXP_BIAS: i32 = std.math.floatExponentMax(f128);
const F128_MANT_BITS: i32 = std.math.floatFractionalBits(f128);
const F128_SIGN_SHIFT: u7 = @intCast(@bitSizeOf(f128) - 1);
const F128_EXP_MASK: u128 = (@as(u128, 1) << std.math.floatExponentBits(f128)) - 1;

comptime {
    std.debug.assert(DEFAULT_LOVASZ_DELTA > 0.25 and DEFAULT_LOVASZ_DELTA < 1.0);
    std.debug.assert(F64_EXP_BIAS == 1023 and F64_MANT_BITS == 52 and F64_EXP_MASK == 0x7ff);
    std.debug.assert(F128_EXP_BIAS == 16383 and F128_MANT_BITS == 112 and F128_EXP_MASK == 0x7fff);
}

/// Configuration options for `lllReduceChol` / `lllReduceGram` / `lllReduceGramDynamic`.
pub const LllOpts = struct {
    delta: f64 = DEFAULT_LOVASZ_DELTA,
    max_steps: usize = DEFAULT_MAX_STEPS,
    max_size_passes: usize = DEFAULT_MAX_SIZE_PASSES,
};

/// Smallest power of two `>= d` (minimum `4` for clean SIMD lane width).
pub fn ceilPow2(comptime d: usize) usize {
    return comptime @max(MIN_CHOL_SIMD_LANES, std.math.ceilPowerOfTwoAssert(usize, @max(1, d)));
}

/// Convert an arbitrary-width signed integer `IntT` to `FloatT` (`f64` or `f128`)
/// without invoking slow compiler-rt multi-word float conversions.
pub inline fn intToFloatFast(comptime IntT: type, comptime FloatT: type, x: IntT) FloatT {
    if (x == 0) return 0.0;
    const bits = @bitSizeOf(IntT);
    if (bits <= 64) return @floatFromInt(x);

    const UIntT = @Int(.unsigned, bits);
    const ShiftT = std.math.Log2Int(UIntT);
    const neg = x < 0;
    const mag: UIntT = @abs(x);
    const top: i32 = @as(i32, bits - 1) - @as(i32, @clz(mag));

    if (FloatT == f64) {
        const sh: i32 = top - F64_MANT_BITS;
        const mant: u64 = if (sh >= 0)
            @truncate(mag >> @as(ShiftT, @intCast(sh)))
        else
            @truncate(mag << @as(ShiftT, @intCast(-sh)));
        const r = std.math.scalbn(@as(f64, @floatFromInt(mant)), sh);
        return if (neg) -r else r;
    } else if (FloatT == f128) {
        const sh: i32 = top - F128_MANT_BITS;
        const mant: u128 = if (sh >= 0)
            @truncate(mag >> @as(ShiftT, @intCast(sh)))
        else
            @truncate(mag << @as(ShiftT, @intCast(-sh)));
        const r = std.math.scalbn(@as(f128, @floatFromInt(mant)), sh);
        return if (neg) -r else r;
    } else {
        @compileError("intToFloatFast supports f64 and f128");
    }
}

/// Round a finite `FloatT` (`f64` or `f128`) to the nearest `IntT`.
/// Returns `0` for zero or non-finite inputs, exact rounded `IntT` whenever `exp <= bits - 2`
/// (and exact `std.math.minInt(IntT)` for `-2^(bits-1)`), and saturates safely to
/// `±(maxInt(IntT) >> 1)` for larger finite magnitudes so LLL makes progress on extreme `|mu|`
/// without trapping or silently becoming a no-op.
pub inline fn roundFloatToInt(comptime FloatT: type, comptime IntT: type, x_in: FloatT) IntT {
    const x = @round(x_in);
    if (x == 0.0 or !std.math.isFinite(x)) return 0;
    const bits = @bitSizeOf(IntT);
    const UIntT = @Int(.unsigned, bits);
    const ShiftT = std.math.Log2Int(UIntT);
    const max_exact_exp: i32 = @as(i32, bits) - ROUND_INT_GUARD_BITS;
    const sat_mag: IntT = std.math.maxInt(IntT) >> 1;

    if (FloatT == f64) {
        const raw: u64 = @bitCast(x);
        const neg = (raw >> F64_SIGN_SHIFT) != 0;
        const exp_b: i32 = @intCast((raw >> F64_MANT_BITS) & F64_EXP_MASK);
        if (exp_b < F64_EXP_BIAS) return 0;
        const exp: i32 = exp_b - F64_EXP_BIAS;
        const frac: u64 = raw & ((@as(u64, 1) << F64_MANT_BITS) - 1);
        if (neg and exp == @as(i32, bits) - 1 and frac == 0) return std.math.minInt(IntT);
        if (exp > max_exact_exp) return if (neg) -sat_mag else sat_mag;
        const sig_u64: u64 = frac | (@as(u64, 1) << F64_MANT_BITS);
        const val: UIntT = if (comptime bits <= F64_MANT_BITS + 1) blk: {
            const rshift: u6 = @intCast(F64_MANT_BITS - exp);
            break :blk @intCast(sig_u64 >> rshift);
        } else blk: {
            const sig: UIntT = @intCast(sig_u64);
            const sh: i32 = exp - F64_MANT_BITS;
            break :blk if (sh >= 0)
                sig << @as(ShiftT, @intCast(sh))
            else
                sig >> @as(ShiftT, @intCast(-sh));
        };
        const sv: IntT = @intCast(val);
        return if (neg) -sv else sv;
    } else if (FloatT == f128) {
        const raw: u128 = @bitCast(x);
        const neg = (raw >> F128_SIGN_SHIFT) != 0;
        const exp_b: i32 = @intCast((raw >> F128_MANT_BITS) & F128_EXP_MASK);
        if (exp_b < F128_EXP_BIAS) return 0;
        const exp: i32 = exp_b - F128_EXP_BIAS;
        const frac: u128 = raw & ((@as(u128, 1) << F128_MANT_BITS) - 1);
        if (neg and exp == @as(i32, bits) - 1 and frac == 0) return std.math.minInt(IntT);
        if (exp > max_exact_exp) return if (neg) -sat_mag else sat_mag;
        const sig_u128: u128 = frac | (@as(u128, 1) << F128_MANT_BITS);
        const val: UIntT = if (comptime bits <= F128_MANT_BITS + 1) blk: {
            // Shift right in `u128` BEFORE casting to `UIntT` so `bits < 113` (e.g. `i64`) never panics or truncates.
            const rshift: u7 = @intCast(F128_MANT_BITS - exp);
            break :blk @intCast(sig_u128 >> rshift);
        } else blk: {
            const sig: UIntT = @intCast(sig_u128);
            const sh: i32 = exp - F128_MANT_BITS;
            break :blk if (sh >= 0)
                sig << @as(ShiftT, @intCast(sh))
            else
                sig >> @as(ShiftT, @intCast(-sh));
        };
        const sv: IntT = @intCast(val);
        return if (neg) -sv else sv;
    } else {
        @compileError("roundFloatToInt supports f64 and f128");
    }
}

/// Exact 2D Lagrange-Gauss lattice reduction in Euclidean norm over `IntT`.
/// On rank-1 / collinear inputs, places the shortest nonzero vector in `v0` and `(0, 0)` in `v1`.
pub fn gaussReduce2D(comptime IntT: type, v0: *[2]IntT, v1: *[2]IntT) void {
    const bits = @bitSizeOf(IntT);
    const WideInt = @Int(.signed, bits * 2 + 2);
    const max_iters: usize = 2 * bits + 16;
    const dot = struct {
        inline fn go(a: [2]IntT, b: [2]IntT) WideInt {
            return @as(WideInt, a[0]) * @as(WideInt, b[0]) + @as(WideInt, a[1]) * @as(WideInt, b[1]);
        }
    }.go;

    var n0 = dot(v0.*, v0.*);
    var n1 = dot(v1.*, v1.*);
    if (n0 == 0) {
        if (n1 == 0) return;
        std.mem.swap([2]IntT, v0, v1);
        return;
    }
    if (n1 == 0) return;
    if (n1 < n0) {
        std.mem.swap([2]IntT, v0, v1);
        std.mem.swap(WideInt, &n0, &n1);
    }

    var iter: usize = 0;
    while (n0 > 0 and iter < max_iters) : (iter += 1) {
        const ip = dot(v0.*, v1.*);
        const half_n0 = @divTrunc(n0, 2);
        const num = if (ip >= 0) ip + half_n0 else ip - half_n0;
        const q_wide = @divTrunc(num, n0);
        if (q_wide == 0) break;
        const cand0_w = @as(WideInt, v1[0]) - q_wide * @as(WideInt, v0[0]);
        const cand1_w = @as(WideInt, v1[1]) - q_wide * @as(WideInt, v0[1]);
        const cand0 = std.math.cast(IntT, cand0_w) orelse break;
        const cand1 = std.math.cast(IntT, cand1_w) orelse break;
        v1[0] = cand0;
        v1[1] = cand1;
        n1 = dot(v1.*, v1.*);
        if (n1 == 0 or n1 >= n0) break;
        std.mem.swap([2]IntT, v0, v1);
        std.mem.swap(WideInt, &n0, &n1);
    }
}

/// Row storage type for Cholesky/LLL GSO vectors.
/// Uses hardware `@Vector(ceilPow2(D), FloatT)` for `f64` (AVX-512/AVX2/NEON/SVE2/SIMD128)
/// and a fixed `[ceilPow2(D)]f128` array for `f128` (no CPU has hardware `f128` SIMD, and
/// keeping `f128` scalar avoids Zig 0.17 / LLVM 22 `aarch64-macos` `<N x fp128>` bitcode bugs).
pub fn CholRow(comptime D: usize, comptime FloatT: type) type {
    const VEC_D = comptime ceilPow2(D);
    return if (FloatT == f128) [VEC_D]f128 else @Vector(VEC_D, FloatT);
}

/// Compute lower-triangular Cholesky factor `L` (`gram = L * L^T`) stored row-wise
/// in `CholRow(D, FloatT)` vectors of width `ceilPow2(D)`.
pub fn computeCholesky(
    comptime D: usize,
    comptime FloatT: type,
    gram: *const [D][D]FloatT,
) ?[D]CholRow(D, FloatT) {
    const VEC_D = comptime ceilPow2(D);
    const VecF = CholRow(D, FloatT);
    var l: [D][VEC_D]FloatT = @splat(@splat(0.0));
    const eps: FloatT = @floatCast(CHOLESKY_EPS);

    for (0..D) |i| {
        for (0..i + 1) |j| {
            var s: FloatT = gram[i][j];
            for (0..j) |k| s -= l[i][k] * l[j][k];
            if (i == j) {
                if (s <= eps or !std.math.isFinite(s)) return null;
                l[i][j] = @sqrt(s);
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    var out: [D]VecF = undefined;
    for (0..D) |i| out[i] = l[i];
    return out;
}

/// Fast incremental LLL using precomputed Cholesky rows (`O(D^2)` SIMD dot products + lazy GSO).
pub fn lllReduceChol(
    comptime D: usize,
    comptime IntT: type,
    comptime FloatT: type,
    basis: *[D][D]IntT,
    chol_rows: *const [D]CholRow(D, FloatT),
    opts: LllOpts,
) void {
    const VEC_D = comptime ceilPow2(D);
    const VecF = CholRow(D, FloatT);
    const delta: FloatT = @floatCast(opts.delta);

    const dotV = struct {
        inline fn go(a: VecF, b: VecF) FloatT {
            if (FloatT == f128) {
                var acc: f128 = 0.0;
                inline for (0..VEC_D) |lane| acc += a[lane] * b[lane];
                return acc;
            } else {
                return @reduce(.Add, a * b);
            }
        }
    }.go;

    const addScaled = struct {
        inline fn go(dst: *VecF, scale: FloatT, src: VecF) void {
            if (FloatT == f128) {
                inline for (0..VEC_D) |lane| dst[lane] += scale * src[lane];
            } else {
                dst.* += @as(VecF, @splat(scale)) * src;
            }
        }
    }.go;

    const subScaled = struct {
        inline fn go(dst: *VecF, scale: FloatT, src: VecF) void {
            if (FloatT == f128) {
                inline for (0..VEC_D) |lane| dst[lane] -= scale * src[lane];
            } else {
                dst.* -= @as(VecF, @splat(scale)) * src;
            }
        }
    }.go;

    const mapRow = struct {
        inline fn go(row: [D]IntT, cr: *const [D]VecF) VecF {
            var acc: VecF = @splat(0.0);
            inline for (0..D) |c| {
                const fv = intToFloatFast(IntT, FloatT, row[c]);
                if (fv != 0.0) addScaled(&acc, fv, cr[c]);
            }
            return acc;
        }
    }.go;

    const updateRow = struct {
        inline fn go(i: usize, bff: *const [D]VecF, bst: *[D]VecF, mup: *[D][D]FloatT, bnp: *[D]FloatT) void {
            var v = bff[i];
            for (0..i) |j| {
                const mij: FloatT = if (bnp[j] > 0.0) dotV(bff[i], bst[j]) / bnp[j] else 0.0;
                mup[i][j] = mij;
                subScaled(&v, mij, bst[j]);
            }
            bst[i] = v;
            bnp[i] = dotV(v, v);
        }
    }.go;

    var bf: [D]VecF = undefined;
    for (0..D) |i| bf[i] = mapRow(basis[i], chol_rows);
    var bstar: [D]VecF = @splat(@splat(0.0));
    var mu: [D][D]FloatT = @splat(@splat(0.0));
    var bnorm: [D]FloatT = @splat(0.0);

    updateRow(0, &bf, &bstar, &mu, &bnorm);
    var gso_valid: usize = 1;

    var k: usize = 1;
    var guard: usize = 0;
    while (k < D and guard < opts.max_steps) : (guard += 1) {
        while (gso_valid <= k) : (gso_valid += 1) {
            updateRow(gso_valid, &bf, &bstar, &mu, &bnorm);
        }

        var reduced_any = false;
        var pass: usize = 0;
        while (pass < opts.max_size_passes) : (pass += 1) {
            var pass_red = false;
            var j_rev: usize = k;
            while (j_rev > 0) {
                j_rev -= 1;
                const dot_kj = dotV(bf[k], bstar[j_rev]);
                const mu_kj: FloatT = if (bnorm[j_rev] > 0.0) dot_kj / bnorm[j_rev] else 0.0;
                const q_i = roundFloatToInt(FloatT, IntT, mu_kj);
                if (q_i != 0) {
                    const WideInt = @Int(.signed, @bitSizeOf(IntT) * 2 + 2);
                    var cand: [D]IntT = undefined;
                    var fits = true;
                    inline for (0..D) |c| {
                        const next_w = @as(WideInt, basis[k][c]) - @as(WideInt, q_i) * @as(WideInt, basis[j_rev][c]);
                        if (std.math.cast(IntT, next_w)) |v| {
                            cand[c] = v;
                        } else {
                            fits = false;
                        }
                    }
                    if (fits) {
                        basis[k] = cand;
                        bf[k] = mapRow(basis[k], chol_rows);
                        pass_red = true;
                        reduced_any = true;
                    }
                }
            }
            if (!pass_red) break;
        }
        if (reduced_any) {
            updateRow(k, &bf, &bstar, &mu, &bnorm);
            if (gso_valid > k + 1) gso_valid = k + 1;
        }

        const mkk = mu[k][k - 1];
        if (bnorm[k] < (delta - mkk * mkk) * bnorm[k - 1]) {
            std.mem.swap([D]IntT, &basis[k], &basis[k - 1]);
            std.mem.swap(VecF, &bf[k], &bf[k - 1]);
            updateRow(k - 1, &bf, &bstar, &mu, &bnorm);
            updateRow(k, &bf, &bstar, &mu, &bnorm);
            if (gso_valid > k + 1) gso_valid = k + 1;
            if (k > 1) k -= 1;
        } else {
            k += 1;
        }
    }
}

/// LLL-reduce a `D x D` integer basis in the exact inner product `u^T * gram * v`.
pub fn lllReduceGram(
    comptime D: usize,
    comptime IntT: type,
    comptime FloatT: type,
    basis: *[D][D]IntT,
    gram: *const [D][D]FloatT,
    opts: LllOpts,
) void {
    if (computeCholesky(D, FloatT, gram)) |chol| {
        lllReduceChol(D, IntT, FloatT, basis, &chol, opts);
        return;
    }

    const delta: FloatT = @floatCast(opts.delta);
    const dotG = struct {
        inline fn go(g: *const [D][D]FloatT, u: [D]FloatT, v: [D]FloatT) FloatT {
            var acc: FloatT = 0.0;
            inline for (0..D) |i| {
                const ui = u[i];
                if (ui != 0.0) {
                    var row_acc: FloatT = 0.0;
                    inline for (0..D) |j| row_acc += g[i][j] * v[j];
                    acc += ui * row_acc;
                }
            }
            return acc;
        }
    }.go;

    const recompute = struct {
        fn go(
            bs: *const [D][D]IntT,
            g: *const [D][D]FloatT,
            bff: *[D][D]FloatT,
            bst: *[D][D]FloatT,
            mup: *[D][D]FloatT,
            bnp: *[D]FloatT,
        ) void {
            for (0..D) |i| {
                for (0..D) |c| {
                    const fv = intToFloatFast(IntT, FloatT, bs[i][c]);
                    bff[i][c] = fv;
                    bst[i][c] = fv;
                }
                for (0..i) |j| {
                    const mij: FloatT = if (bnp[j] > 0.0) dotG(g, bff[i], bst[j]) / bnp[j] else 0.0;
                    mup[i][j] = mij;
                    for (0..D) |c| bst[i][c] -= mij * bst[j][c];
                }
                bnp[i] = dotG(g, bst[i], bst[i]);
            }
        }
    }.go;

    var bf: [D][D]FloatT = undefined;
    var bstar: [D][D]FloatT = undefined;
    var mu: [D][D]FloatT = @splat(@splat(0.0));
    var bnorm: [D]FloatT = @splat(0.0);
    recompute(basis, gram, &bf, &bstar, &mu, &bnorm);

    var k: usize = 1;
    var guard: usize = 0;
    while (k < D and guard < opts.max_steps) : (guard += 1) {
        var reduced_any = false;
        var pass: usize = 0;
        while (pass < opts.max_size_passes) : (pass += 1) {
            var pass_red = false;
            var j_rev: usize = k;
            while (j_rev > 0) {
                j_rev -= 1;
                const dot_kj = dotG(gram, bf[k], bstar[j_rev]);
                const mu_kj: FloatT = if (bnorm[j_rev] > 0.0) dot_kj / bnorm[j_rev] else 0.0;
                const q_i = roundFloatToInt(FloatT, IntT, mu_kj);
                if (q_i != 0) {
                    const WideInt = @Int(.signed, @bitSizeOf(IntT) * 2 + 2);
                    var cand: [D]IntT = undefined;
                    var fits = true;
                    for (0..D) |c| {
                        const next_w = @as(WideInt, basis[k][c]) - @as(WideInt, q_i) * @as(WideInt, basis[j_rev][c]);
                        if (std.math.cast(IntT, next_w)) |v| {
                            cand[c] = v;
                        } else {
                            fits = false;
                            break;
                        }
                    }
                    if (fits) {
                        basis[k] = cand;
                        for (0..D) |c| bf[k][c] = intToFloatFast(IntT, FloatT, basis[k][c]);
                        pass_red = true;
                        reduced_any = true;
                    }
                }
            }
            if (!pass_red) break;
        }
        if (reduced_any) recompute(basis, gram, &bf, &bstar, &mu, &bnorm);

        const mkk = mu[k][k - 1];
        if (bnorm[k] < (delta - mkk * mkk) * bnorm[k - 1]) {
            std.mem.swap([D]IntT, &basis[k], &basis[k - 1]);
            recompute(basis, gram, &bf, &bstar, &mu, &bnorm);
            if (k > 1) k -= 1;
        } else {
            k += 1;
        }
    }
}

/// LLL-reduce a `D x D` integer basis with diagonal coordinate weights `weights[c] > 0`.
pub fn lllReduceWeighted(
    comptime D: usize,
    comptime IntT: type,
    comptime FloatT: type,
    basis: *[D][D]IntT,
    weights: [D]FloatT,
    opts: LllOpts,
) void {
    var gram: [D][D]FloatT = @splat(@splat(0.0));
    for (0..D) |i| gram[i][i] = weights[i] * weights[i];
    lllReduceGram(D, IntT, FloatT, basis, &gram, opts);
}

/// LLL-reduce a `D x D` integer basis in the standard Euclidean metric.
pub fn lllReduceEuclidean(
    comptime D: usize,
    comptime IntT: type,
    comptime FloatT: type,
    basis: *[D][D]IntT,
    opts: LllOpts,
) void {
    var gram: [D][D]FloatT = @splat(@splat(0.0));
    for (0..D) |i| gram[i][i] = 1.0;
    lllReduceGram(D, IntT, FloatT, basis, &gram, opts);
}

/// Runtime-dimension LLL reduction over a row-major `dim x dim` `i64` basis and optional
/// row-major `dim x dim` `f64` Gram matrix (`null` uses the Euclidean identity metric).
pub fn lllReduceGramDynamic(
    alloc: std.mem.Allocator,
    dim: usize,
    basis: []i64,
    gram_opt: ?[]const f64,
    opts: LllOpts,
) !void {
    if (dim <= 1) return;
    std.debug.assert(basis.len == dim * dim);
    if (gram_opt) |g| std.debug.assert(g.len == dim * dim);

    const bf = try alloc.alloc(f64, dim * dim);
    defer alloc.free(bf);
    const bstar = try alloc.alloc(f64, dim * dim);
    defer alloc.free(bstar);
    const mu = try alloc.alloc(f64, dim * dim);
    defer alloc.free(mu);
    const bnorm = try alloc.alloc(f64, dim);
    defer alloc.free(bnorm);

    const dotG = struct {
        inline fn go(d: usize, g_opt: ?[]const f64, u: []const f64, v: []const f64) f64 {
            if (g_opt) |g| {
                var acc: f64 = 0.0;
                for (0..d) |i| {
                    const ui = u[i];
                    if (ui != 0.0) {
                        var row_acc: f64 = 0.0;
                        const row = g[i * d ..][0..d];
                        for (0..d) |j| row_acc += row[j] * v[j];
                        acc += ui * row_acc;
                    }
                }
                return acc;
            }
            var acc: f64 = 0.0;
            for (0..d) |i| acc += u[i] * v[i];
            return acc;
        }
    }.go;

    const recompute = struct {
        fn go(d: usize, bs: []const i64, g_opt: ?[]const f64, bff: []f64, bst: []f64, mup: []f64, bnp: []f64) void {
            @memset(mup, 0.0);
            for (0..d) |i| {
                const bs_i = bs[i * d ..][0..d];
                const bf_i = bff[i * d ..][0..d];
                const st_i = bst[i * d ..][0..d];
                for (0..d) |c| {
                    const fv: f64 = @floatFromInt(bs_i[c]);
                    bf_i[c] = fv;
                    st_i[c] = fv;
                }
                for (0..i) |j| {
                    const st_j = bst[j * d ..][0..d];
                    const mij: f64 = if (bnp[j] > 0.0) dotG(d, g_opt, bf_i, st_j) / bnp[j] else 0.0;
                    mup[i * d + j] = mij;
                    for (0..d) |c| st_i[c] -= mij * st_j[c];
                }
                bnp[i] = dotG(d, g_opt, st_i, st_i);
            }
        }
    }.go;

    recompute(dim, basis, gram_opt, bf, bstar, mu, bnorm);

    var k: usize = 1;
    var guard: usize = 0;
    while (k < dim and guard < opts.max_steps) : (guard += 1) {
        var reduced_any = false;
        var pass: usize = 0;
        while (pass < opts.max_size_passes) : (pass += 1) {
            var pass_red = false;
            var j_rev: usize = k;
            while (j_rev > 0) {
                j_rev -= 1;
                const dot_kj = dotG(dim, gram_opt, bf[k * dim ..][0..dim], bstar[j_rev * dim ..][0..dim]);
                const mu_kj: f64 = if (bnorm[j_rev] > 0.0) dot_kj / bnorm[j_rev] else 0.0;
                const q_i = roundFloatToInt(f64, i64, mu_kj);
                if (q_i != 0) {
                    const row_k = basis[k * dim ..][0..dim];
                    const row_j = basis[j_rev * dim ..][0..dim];
                    const bfk = bf[k * dim ..][0..dim];
                    var fits = true;
                    for (0..dim) |c| {
                        const next_w = @as(i128, row_k[c]) - @as(i128, q_i) * @as(i128, row_j[c]);
                        if (std.math.cast(i64, next_w) == null) {
                            fits = false;
                            break;
                        }
                    }
                    if (fits) {
                        for (0..dim) |c| {
                            const next_w = @as(i128, row_k[c]) - @as(i128, q_i) * @as(i128, row_j[c]);
                            row_k[c] = @intCast(next_w);
                            bfk[c] = @floatFromInt(row_k[c]);
                        }
                        pass_red = true;
                        reduced_any = true;
                    }
                }
            }
            if (!pass_red) break;
        }
        if (reduced_any) recompute(dim, basis, gram_opt, bf, bstar, mu, bnorm);

        const mkk = mu[k * dim + (k - 1)];
        if (bnorm[k] < (opts.delta - mkk * mkk) * bnorm[k - 1]) {
            const row_k = basis[k * dim ..][0..dim];
            const row_prev = basis[(k - 1) * dim ..][0..dim];
            for (0..dim) |c| {
                std.mem.swap(i64, &row_k[c], &row_prev[c]);
            }
            recompute(dim, basis, gram_opt, bf, bstar, mu, bnorm);
            if (k > 1) k -= 1;
        } else {
            k += 1;
        }
    }
}

test "lattice: gaussReduce2D finds shortest basis vector" {
    var v0: [2]i128 = .{ 1_000_003, 0 };
    var v1: [2]i128 = .{ 314_159, 1 };
    gaussReduce2D(i128, &v0, &v1);
    const n0 = v0[0] * v0[0] + v0[1] * v0[1];
    const n1 = v1[0] * v1[0] + v1[1] * v1[1];
    try std.testing.expect(n0 <= n1);
    try std.testing.expect(n0 < 2_000_000);
}

test "lattice: lllReduceGram Cholesky f64, f128, and dynamic runtime reduction" {
    var b4: [4][4]i256 = .{
        .{ 1, 1, 1, 1 },
        .{ -1, 0, 2, 1 },
        .{ 3, 5, 6, 1 },
        .{ 10, 17, 23, 7 },
    };
    lllReduceEuclidean(4, i256, f64, &b4, .{});
    const norm0 = b4[0][0] * b4[0][0] + b4[0][1] * b4[0][1] + b4[0][2] * b4[0][2] + b4[0][3] * b4[0][3];
    try std.testing.expect(norm0 <= 4);

    var b6: [6][6]i384 = @splat(@splat(0));
    for (0..6) |i| b6[i][i] = 1;
    b6[0][0] = 1_000_000_007;
    for (1..6) |i| b6[i][0] = @intCast(i * 123_456_789);
    lllReduceEuclidean(6, i384, f128, &b6, .{});
    try std.testing.expect(@abs(b6[0][0]) < 1_000_000);

    var dyn = [_]i64{
        1,  1,  1,  1,
        -1, 0,  2,  1,
        3,  5,  6,  1,
        10, 17, 23, 7,
    };
    try lllReduceGramDynamic(std.testing.allocator, 4, &dyn, null, .{});
    const dnorm0 = dyn[0] * dyn[0] + dyn[1] * dyn[1] + dyn[2] * dyn[2] + dyn[3] * dyn[3];
    try std.testing.expect(dnorm0 <= 4);
}

test "lattice: roundFloatToInt f128->i64, huge mu, fixed-width overflow, rank-1 gauss, and i384 Fibonacci" {
    // 1) roundFloatToInt(f128, i64) never panics or truncates
    try std.testing.expectEqual(@as(i64, 0), roundFloatToInt(f128, i64, 0.0));
    try std.testing.expectEqual(@as(i64, 1), roundFloatToInt(f128, i64, 1.0));
    try std.testing.expectEqual(@as(i64, -1), roundFloatToInt(f128, i64, -1.0));
    try std.testing.expectEqual(@as(i64, 1), roundFloatToInt(f128, i64, 0.5));
    try std.testing.expectEqual(std.math.maxInt(i64), roundFloatToInt(f128, i64, @as(f128, @floatFromInt(std.math.maxInt(i64)))));
    try std.testing.expectEqual(@as(i64, 1) << 62, roundFloatToInt(f64, i64, @as(f64, @floatFromInt(@as(i64, 1) << 62))));
    try std.testing.expectEqual(std.math.maxInt(i64) >> 1, roundFloatToInt(f64, i64, @as(f64, @floatFromInt(std.math.maxInt(i64)))));
    // Exact -2^(bits-1) returns std.math.minInt(IntT); larger negative magnitudes saturate to -(maxInt >> 1).
    try std.testing.expectEqual(std.math.minInt(i64), roundFloatToInt(f64, i64, @as(f64, @floatFromInt(std.math.minInt(i64)))));
    try std.testing.expectEqual(std.math.minInt(i64), roundFloatToInt(f128, i64, @as(f128, @floatFromInt(std.math.minInt(i64)))));
    try std.testing.expectEqual(std.math.minInt(i128), roundFloatToInt(f128, i128, @as(f128, @floatFromInt(std.math.minInt(i128)))));
    try std.testing.expectEqual(-(std.math.maxInt(i64) >> 1), roundFloatToInt(f64, i64, -2.0 * @as(f64, @floatFromInt(std.math.maxInt(i64)))));
    try std.testing.expectEqual(-(std.math.maxInt(i64) >> 1), roundFloatToInt(f128, i64, @as(f128, @floatFromInt(std.math.minInt(i64))) - 1.0));

    var b_f128: [2][2]i64 = .{ .{ 1, 0 }, .{ 1, 2 } };
    lllReduceEuclidean(2, i64, f128, &b_f128, .{});
    try std.testing.expectEqual([2]i64{ 1, 0 }, b_f128[0]);
    try std.testing.expectEqual([2]i64{ 0, 2 }, b_f128[1]);

    // 2) Huge |mu| reduces completely instead of skipping
    var b_huge: [2][2]i64 = .{ .{ 1, 0 }, .{ std.math.maxInt(i64), 1 } };
    lllReduceEuclidean(2, i64, f64, &b_huge, .{});
    try std.testing.expectEqual(@as(u64, 1), @abs(b_huge[0][0] * b_huge[1][1] - b_huge[0][1] * b_huge[1][0]));
    try std.testing.expect(@abs(b_huge[1][0]) <= 1);

    // 3) maxInt-adjacent gaussReduce2D and LLL never overflow
    var gv0 = [2]i64{ 2, 0 };
    var gv1 = [2]i64{ std.math.maxInt(i64), 1 };
    gaussReduce2D(i64, &gv0, &gv1);
    const gdet: i128 = @as(i128, gv0[0]) * gv1[1] - @as(i128, gv0[1]) * gv1[0];
    try std.testing.expectEqual(@as(u128, 2), @abs(gdet));
    const gn0: i128 = @as(i128, gv0[0]) * gv0[0] + @as(i128, gv0[1]) * gv0[1];
    try std.testing.expectEqual(@as(i128, 2), gn0);

    const half_i64: i64 = @as(i64, 1) << 62;
    var b_ovf: [2][2]i64 = .{ .{ half_i64, 0 }, .{ std.math.maxInt(i64), 1 } };
    lllReduceEuclidean(2, i64, f64, &b_ovf, .{});
    const ldet: i128 = @as(i128, b_ovf[0][0]) * b_ovf[1][1] - @as(i128, b_ovf[0][1]) * b_ovf[1][0];
    try std.testing.expectEqual(@as(u128, @intCast(half_i64)), @abs(ldet));
    const lnorm0: i128 = @as(i128, b_ovf[0][0]) * b_ovf[0][0] + @as(i128, b_ovf[0][1]) * b_ovf[0][1];
    try std.testing.expectEqual(@as(i128, 2), lnorm0);

    // 4) Rank-1 / collinear inputs keep shortest nonzero vector in v0 and (0, 0) in v1
    var rv0 = [2]i64{ 1, 0 };
    var rv1 = [2]i64{ 10, 0 };
    gaussReduce2D(i64, &rv0, &rv1);
    try std.testing.expectEqual([2]i64{ 1, 0 }, rv0);
    try std.testing.expectEqual([2]i64{ 0, 0 }, rv1);

    var zv0 = [2]i64{ 5, 7 };
    var zv1 = [2]i64{ 0, 0 };
    gaussReduce2D(i64, &zv0, &zv1);
    try std.testing.expectEqual([2]i64{ 5, 7 }, zv0);
    try std.testing.expectEqual([2]i64{ 0, 0 }, zv1);

    var zv2 = [2]i64{ 0, 0 };
    var zv3 = [2]i64{ 5, 7 };
    gaussReduce2D(i64, &zv2, &zv3);
    try std.testing.expectEqual([2]i64{ 5, 7 }, zv2);
    try std.testing.expectEqual([2]i64{ 0, 0 }, zv3);

    // 5) i384 Fibonacci worst-case basis fully reduces
    var fa: i384 = 0;
    var fb: i384 = 1;
    var f513: i384 = 0;
    var f514: i384 = 0;
    var f515: i384 = 0;
    for (0..516) |idx| {
        if (idx == 513) f513 = fa;
        if (idx == 514) f514 = fa;
        if (idx == 515) f515 = fa;
        const fc = fa + fb;
        fa = fb;
        fb = fc;
    }
    var fib0 = [2]i384{ f515, f514 };
    var fib1 = [2]i384{ f514, f513 };
    gaussReduce2D(i384, &fib0, &fib1);
    const fn0: i768 = @as(i768, fib0[0]) * fib0[0] + @as(i768, fib0[1]) * fib0[1];
    const fn1: i768 = @as(i768, fib1[0]) * fib1[0] + @as(i768, fib1[1]) * fib1[1];
    const fip: i768 = @as(i768, fib0[0]) * fib1[0] + @as(i768, fib0[1]) * fib1[1];
    const afip: i768 = if (fip < 0) -fip else fip;
    try std.testing.expect(fn0 <= fn1 and 2 * afip <= fn0);
    try std.testing.expectEqual(@as(i768, 1), fn0);
}
