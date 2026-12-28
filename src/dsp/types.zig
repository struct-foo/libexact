//! Core DSP Numeric Types, Complex Numbers, Fixed-Point Q15/Q31, and SIMD Helpers.
//!
//! Freestanding, zero-allocation primitives shared across all `libexact.dsp` modules:
//! - Guaranteed-layout `Complex(T)` (`extern struct { re: T, im: T }`) supporting
//!   `f16`, `f32`, `f64`, `i8`, `u8`, `i16`, `i32`, `i64`, `Q15`, and `Q31`, with
//!   zero-cost conversion to/from `std.math.Complex(T)` for floating-point types.
//! - Planar (SoA) views `PlanarComplex(T)` / `PlanarComplexConst(T)`.
//! - Saturating `Q15` (Q1.15) and `Q31` (Q1.31) fixed-point types.
//! - Target-aware `simdWidth(T)` (aliased as `simdLanes(T)`) backed by Zig's
//!   official `std.simd.suggestVectorLength(T)` recommender across x86 (SSE/AVX2/AVX-512),
//!   ARM64 (NEON/SVE), RISC-V (RVV), WebAssembly (`simd128`), and scalar fallbacks.
//! - Explicit streaming sample-accounting `StreamCounts`.
//!
//! Example:
//! ```zig
//! const dsp = libexact.dsp;
//! const a = dsp.Cf32.init(3.0, 4.0);
//! const b = dsp.Cf32.init(1.0, -2.0);
//! try std.testing.expectApproxEqAbs(@as(f32, 5.0), a.mag(), 1e-6);
//! const rt = a.div(b).mul(b);
//! try std.testing.expectApproxEqAbs(a.re, rt.re, 1e-5);
//! try std.testing.expectApproxEqAbs(a.im, rt.im, 1e-5);
//!
//! const half = dsp.Q15.fromFloat(f32, 0.5);
//! try std.testing.expectApproxEqAbs(@as(f32, 0.25), half.mul(half).toFloat(f32), 1e-4);
//! ```

const std = @import("std");
const wide_arith = @import("../wide_arith.zig");

pub const loadVec = wide_arith.loadVec;
pub const storeVec = wide_arith.storeVec;
pub const vecLen = wide_arith.vecLen;

/// Minimum fallback SIMD register width in bits when `std.simd.suggestVectorLength`
/// recommends scalar execution on the active compilation target.
const SCALAR_FALLBACK_LANES: comptime_int = 1;
const MIN_NATIVE_SIMD_BYTES: comptime_int = 8;

/// Accuracy vs. throughput mode for transcendental and spectral kernels.
pub const Accuracy = enum(u8) {
    /// High-accuracy IEEE/stdlib implementation.
    exact = 0,
    /// Bounded-error SIMD approximation optimized for high-throughput DSP pipelines.
    fast = 1,
};

/// Explicit sample consumption and production counts returned by streaming DSP blocks.
pub const StreamCounts = extern struct {
    consumed: usize = 0,
    produced: usize = 0,
};

/// Return true if `T` is a Zig floating-point type (`f16`, `f32`, `f64`, `f128`).
pub fn isFloat(comptime T: type) bool {
    return @typeInfo(T) == .float;
}

/// Return true if `T` is a Zig integer type.
pub fn isInt(comptime T: type) bool {
    return @typeInfo(T) == .int;
}

/// Return true if `T` is `Q15` or `Q31`.
pub fn isFixed(comptime T: type) bool {
    return T == Q15 or T == Q31;
}

/// Preferred mixed-precision accumulator type for element type `T`.
pub fn AccumType(comptime T: type) type {
    return switch (T) {
        f16 => f32,
        f32 => f64,
        f64 => f64,
        i8, u8, i16, u16, Q15 => i64,
        i32, u32, Q31 => i64,
        i64 => i64,
        u64 => u64,
        else => @compileError("unsupported AccumType element: " ++ @typeName(T)),
    };
}

/// Preferred native SIMD vector width in bits for the compilation target,
/// derived from Zig's `std.simd.suggestVectorLength(u8)` (with 64-bit floor).
pub const NativeSimdBits: comptime_int = (std.simd.suggestVectorLength(u8) orelse MIN_NATIVE_SIMD_BYTES) * @bitSizeOf(u8);

/// Target-aware SIMD lane width for primitive scalar type `T`.
///
/// Delegates to Zig's official `std.simd.suggestVectorLength(T)` recommender so
/// vectorization adapts automatically to target CPU features (AVX-512, AVX2, SSE,
/// NEON/SVE, RVV, WASM SIMD128, etc.) and falls back cleanly to `1` (scalar) when
/// no wider SIMD vector is recommended.
///
/// ```zig
/// const lanes_f32 = libexact.dsp.types.simdWidth(f32);
/// try std.testing.expect(lanes_f32 >= 1);
/// ```
pub fn simdWidth(comptime T: type) comptime_int {
    comptime std.debug.assert(@bitSizeOf(T) > 0);
    return std.simd.suggestVectorLength(T) orelse SCALAR_FALLBACK_LANES;
}

/// Backwards-compatible alias for `simdWidth(T)`.
pub const simdLanes = simdWidth;

/// Signed Q1.15 fixed-point number (`raw / 2^15`, range `[-1.0, 1.0 - 2^-15]`).
///
/// ```zig
/// const Q15 = libexact.dsp.Q15;
/// const a = Q15.fromFloat(f32, 0.5);
/// const b = Q15.fromFloat(f32, -0.5);
/// try std.testing.expectApproxEqAbs(@as(f32, -0.25), a.mul(b).toFloat(f32), 1e-4);
/// try std.testing.expectEqual(Q15.ONE_MINUS_EPS.raw, Q15.NEG_ONE.mul(Q15.NEG_ONE).raw);
/// ```
pub const Q15 = extern struct {
    raw: i16,

    /// Number of fractional bits in signed Q1.15 format.
    pub const FRAC_BITS: comptime_int = 15;
    /// Q1.15 fixed-point scale factor: `2^15 = 32768` for signed range `[-1, 1 - 2^-15]`.
    pub const SCALE: f64 = @as(f64, 1 << FRAC_BITS);
    /// Half-ULP rounding bias (`2^14 = 16384`) added before right-shifting Q2.30 products to Q1.15.
    pub const ROUND_HALF: i32 = 1 << (FRAC_BITS - 1);

    pub const ZERO: Q15 = .{ .raw = 0 };
    pub const ONE_MINUS_EPS: Q15 = .{ .raw = std.math.maxInt(i16) };
    pub const NEG_ONE: Q15 = .{ .raw = std.math.minInt(i16) };

    pub inline fn fromRaw(raw: i16) Q15 {
        return .{ .raw = raw };
    }

    pub inline fn fromFloat(comptime F: type, x: F) Q15 {
        comptime std.debug.assert(isFloat(F));
        const scaled: f64 = @as(f64, @floatCast(x)) * SCALE;
        return .{ .raw = std.math.lossyCast(i16, @round(scaled)) };
    }

    pub inline fn toFloat(self: Q15, comptime F: type) F {
        comptime std.debug.assert(isFloat(F));
        return @floatCast(@as(f64, @floatFromInt(self.raw)) / SCALE);
    }

    pub inline fn add(self: Q15, other: Q15) Q15 {
        return .{ .raw = self.raw +| other.raw };
    }

    pub inline fn sub(self: Q15, other: Q15) Q15 {
        return .{ .raw = self.raw -| other.raw };
    }

    pub inline fn neg(self: Q15) Q15 {
        if (self.raw == std.math.minInt(i16)) return ONE_MINUS_EPS;
        return .{ .raw = -self.raw };
    }

    /// Rounded, saturating Q1.15 × Q1.15 → Q1.15 multiplication using overflow-free
    /// `std.math.mulWide(i16, ...)` for the exact Q2.30 intermediate product.
    pub inline fn mul(self: Q15, other: Q15) Q15 {
        if (self.raw == std.math.minInt(i16) and other.raw == std.math.minInt(i16)) {
            return ONE_MINUS_EPS;
        }
        const prod: i32 = std.math.mulWide(i16, self.raw, other.raw);
        const rounded: i32 = (prod + ROUND_HALF) >> FRAC_BITS;
        return .{ .raw = std.math.lossyCast(i16, rounded) };
    }

    /// Multiply-accumulate into a wide `i64` Q2.30 accumulator (`acc += raw_a * raw_b`).
    pub inline fn macWide(acc: i64, a: Q15, b: Q15) i64 {
        return acc +| @as(i64, std.math.mulWide(i16, a.raw, b.raw));
    }

    /// Round and saturate a Q2.30 wide accumulator back to Q1.15.
    pub inline fn fromWideAcc(acc: i64) Q15 {
        const rounded: i64 = (acc +| @as(i64, ROUND_HALF)) >> FRAC_BITS;
        return .{ .raw = std.math.lossyCast(i16, rounded) };
    }

    /// Promote Q1.15 to Q1.31 by aligning the fractional point (`<< 16`).
    pub inline fn toQ31(self: Q15) Q31 {
        return .{ .raw = @as(i32, self.raw) << (Q31.FRAC_BITS - FRAC_BITS) };
    }
};

/// Signed Q1.31 fixed-point number (`raw / 2^31`, range `[-1.0, 1.0 - 2^-31]`).
///
/// ```zig
/// const Q31 = libexact.dsp.Q31;
/// const x = Q31.fromFloat(f64, -0.5);
/// try std.testing.expectApproxEqAbs(@as(f64, 0.25), x.mul(x).toFloat(f64), 1e-9);
/// ```
pub const Q31 = extern struct {
    raw: i32,

    /// Number of fractional bits in signed Q1.31 format.
    pub const FRAC_BITS: comptime_int = 31;
    /// Q1.31 fixed-point scale factor: `2^31 = 2147483648` for signed range `[-1, 1 - 2^-31]`.
    pub const SCALE: f64 = @as(f64, 1 << FRAC_BITS);
    /// Half-ULP rounding bias (`2^30`) added before right-shifting Q2.62 products to Q1.31.
    pub const ROUND_HALF: i64 = @as(i64, 1) << (FRAC_BITS - 1);

    pub const ZERO: Q31 = .{ .raw = 0 };
    pub const ONE_MINUS_EPS: Q31 = .{ .raw = std.math.maxInt(i32) };
    pub const NEG_ONE: Q31 = .{ .raw = std.math.minInt(i32) };

    pub inline fn fromRaw(raw: i32) Q31 {
        return .{ .raw = raw };
    }

    pub inline fn fromFloat(comptime F: type, x: F) Q31 {
        comptime std.debug.assert(isFloat(F));
        const scaled: f64 = @as(f64, @floatCast(x)) * SCALE;
        return .{ .raw = std.math.lossyCast(i32, @round(scaled)) };
    }

    pub inline fn toFloat(self: Q31, comptime F: type) F {
        comptime std.debug.assert(isFloat(F));
        return @floatCast(@as(f64, @floatFromInt(self.raw)) / SCALE);
    }

    pub inline fn add(self: Q31, other: Q31) Q31 {
        return .{ .raw = self.raw +| other.raw };
    }

    pub inline fn sub(self: Q31, other: Q31) Q31 {
        return .{ .raw = self.raw -| other.raw };
    }

    pub inline fn neg(self: Q31) Q31 {
        if (self.raw == std.math.minInt(i32)) return ONE_MINUS_EPS;
        return .{ .raw = -self.raw };
    }

    /// Rounded, saturating Q1.31 × Q1.31 → Q1.31 multiplication using overflow-free
    /// `std.math.mulWide(i32, ...)` for the exact Q2.62 intermediate product.
    pub inline fn mul(self: Q31, other: Q31) Q31 {
        if (self.raw == std.math.minInt(i32) and other.raw == std.math.minInt(i32)) {
            return ONE_MINUS_EPS;
        }
        const prod: i64 = std.math.mulWide(i32, self.raw, other.raw);
        const rounded: i64 = (prod + ROUND_HALF) >> FRAC_BITS;
        return .{ .raw = std.math.lossyCast(i32, rounded) };
    }

    /// Multiply-accumulate into a wide `i64` accumulator (`acc += (a * b) >> 31`).
    pub inline fn macWide(acc: i64, a: Q31, b: Q31) i64 {
        return acc +| (std.math.mulWide(i32, a.raw, b.raw) >> FRAC_BITS);
    }

    /// Round and saturate Q1.31 down to Q1.15 (`>> 16` with half-ULP bias `2^15`).
    pub inline fn toQ15(self: Q31) Q15 {
        const narrow_shift = FRAC_BITS - Q15.FRAC_BITS;
        const narrow_round_half: i64 = @as(i64, 1) << (narrow_shift - 1);
        const rounded: i64 = (@as(i64, self.raw) + narrow_round_half) >> narrow_shift;
        return .{ .raw = std.math.lossyCast(i16, rounded) };
    }
};

/// Interleaved complex number `{ re, im }` with guaranteed C/IQ memory layout.
///
/// Supports floating-point (`f16`, `f32`, `f64`), integer (`i8`, `u8`, `i16`, `i32`, `i64`),
/// and fixed-point (`Q15`, `Q31`) components. Interoperates directly with `std.math.Complex(T)`
/// via `toStd()` and `fromStd()` when `T` is floating-point.
///
/// ```zig
/// const z = libexact.dsp.Complex(f64).fromPolar(2.0, std.math.pi / 2.0);
/// try std.testing.expectApproxEqAbs(@as(f64, 0.0), z.re, 1e-12);
/// try std.testing.expectApproxEqAbs(@as(f64, 2.0), z.im, 1e-12);
/// ```
pub fn Complex(comptime T: type) type {
    comptime std.debug.assert(isFloat(T) or isInt(T) or isFixed(T));
    return extern struct {
        const Self = @This();
        pub const Scalar = T;

        re: T,
        im: T,

        pub inline fn init(re: T, im: T) Self {
            return .{ .re = re, .im = im };
        }

        pub inline fn zero() Self {
            if (comptime T == Q15) return .{ .re = Q15.ZERO, .im = Q15.ZERO };
            if (comptime T == Q31) return .{ .re = Q31.ZERO, .im = Q31.ZERO };
            return .{ .re = 0, .im = 0 };
        }

        pub inline fn one() Self {
            if (comptime T == Q15) return .{ .re = Q15.ONE_MINUS_EPS, .im = Q15.ZERO };
            if (comptime T == Q31) return .{ .re = Q31.ONE_MINUS_EPS, .im = Q31.ZERO };
            return .{ .re = 1, .im = 0 };
        }

        pub inline fn toStd(self: Self) std.math.Complex(T) {
            comptime std.debug.assert(isFloat(T));
            return std.math.Complex(T).init(self.re, self.im);
        }

        pub inline fn fromStd(z: std.math.Complex(T)) Self {
            comptime std.debug.assert(isFloat(T));
            return .{ .re = z.re, .im = z.im };
        }

        pub inline fn fromPolar(r: T, theta: T) Self {
            comptime std.debug.assert(isFloat(T));
            return .{ .re = r * @cos(theta), .im = r * @sin(theta) };
        }

        pub inline fn cis(theta: T) Self {
            comptime std.debug.assert(isFloat(T));
            return .{ .re = @cos(theta), .im = @sin(theta) };
        }

        pub inline fn add(self: Self, other: Self) Self {
            if (comptime isFixed(T)) {
                return .{ .re = self.re.add(other.re), .im = self.im.add(other.im) };
            }
            if (comptime isInt(T)) {
                return .{ .re = self.re +| other.re, .im = self.im +| other.im };
            }
            return .{ .re = self.re + other.re, .im = self.im + other.im };
        }

        pub inline fn sub(self: Self, other: Self) Self {
            if (comptime isFixed(T)) {
                return .{ .re = self.re.sub(other.re), .im = self.im.sub(other.im) };
            }
            if (comptime isInt(T)) {
                return .{ .re = self.re -| other.re, .im = self.im -| other.im };
            }
            return .{ .re = self.re - other.re, .im = self.im - other.im };
        }

        pub inline fn neg(self: Self) Self {
            if (comptime isFixed(T)) {
                return .{ .re = self.re.neg(), .im = self.im.neg() };
            }
            if (comptime isInt(T)) {
                if (@typeInfo(T).int.signedness == .signed) {
                    const mn = std.math.minInt(T);
                    const mx = std.math.maxInt(T);
                    return .{
                        .re = if (self.re == mn) mx else -self.re,
                        .im = if (self.im == mn) mx else -self.im,
                    };
                }
                return .{ .re = 0 -% self.re, .im = 0 -% self.im };
            }
            return .{ .re = -self.re, .im = -self.im };
        }

        pub inline fn conj(self: Self) Self {
            if (comptime isFixed(T)) {
                return .{ .re = self.re, .im = self.im.neg() };
            }
            if (comptime isInt(T)) {
                if (@typeInfo(T).int.signedness == .signed) {
                    const mn = std.math.minInt(T);
                    const mx = std.math.maxInt(T);
                    return .{ .re = self.re, .im = if (self.im == mn) mx else -self.im };
                }
                return .{ .re = self.re, .im = 0 -% self.im };
            }
            return .{ .re = self.re, .im = -self.im };
        }

        pub const conjugate = conj;

        pub inline fn mulByI(self: Self) Self {
            if (comptime isFixed(T)) {
                return .{ .re = self.im.neg(), .im = self.re };
            }
            if (comptime isInt(T)) {
                if (@typeInfo(T).int.signedness == .signed) {
                    const mn = std.math.minInt(T);
                    const mx = std.math.maxInt(T);
                    return .{ .re = if (self.im == mn) mx else -self.im, .im = self.re };
                }
                return .{ .re = 0 -% self.im, .im = self.re };
            }
            return .{ .re = -self.im, .im = self.re };
        }

        pub inline fn mul(self: Self, other: Self) Self {
            if (comptime isFloat(T)) {
                return .{
                    .re = @mulAdd(T, self.re, other.re, -(self.im * other.im)),
                    .im = @mulAdd(T, self.re, other.im, self.im * other.re),
                };
            }
            if (comptime isFixed(T)) {
                return .{
                    .re = self.re.mul(other.re).sub(self.im.mul(other.im)),
                    .im = self.re.mul(other.im).add(self.im.mul(other.re)),
                };
            }
            return .{
                .re = (self.re *| other.re) -| (self.im *| other.im),
                .im = (self.re *| other.im) +| (self.im *| other.re),
            };
        }

        /// Compute `self * conj(other)`.
        pub inline fn mulConj(self: Self, other: Self) Self {
            if (comptime isFloat(T)) {
                return .{
                    .re = @mulAdd(T, self.re, other.re, self.im * other.im),
                    .im = @mulAdd(T, self.im, other.re, -(self.re * other.im)),
                };
            }
            return self.mul(other.conj());
        }

        /// Compute `conj(self) * other`.
        pub inline fn conjMul(self: Self, other: Self) Self {
            if (comptime isFloat(T)) {
                return .{
                    .re = @mulAdd(T, self.re, other.re, self.im * other.im),
                    .im = @mulAdd(T, self.re, other.im, -(self.im * other.re)),
                };
            }
            return self.conj().mul(other);
        }

        pub inline fn scale(self: Self, s: T) Self {
            if (comptime isFixed(T)) {
                return .{ .re = self.re.mul(s), .im = self.im.mul(s) };
            }
            if (comptime isInt(T)) {
                return .{ .re = self.re *| s, .im = self.im *| s };
            }
            return .{ .re = self.re * s, .im = self.im * s };
        }

        inline fn scalbnSafe(x: T, n: i32) T {
            if (x == 0.0) return x;
            return std.math.scalbn(x, n);
        }

        /// Evaluate `(u + v * r_m * 2^r_e) / (denom_s * 2^ec)` with full precision across
        /// the entire floating-point exponent range without shared-component underflow or
        /// calling `std.math.scalbn` on zero.
        inline fn evalScaledQuotComponent(u: T, v: T, r_m: T, r_e: i32, denom_s: T, ec: i32) T {
            if (u == 0.0 and v == 0.0) return u / denom_s;
            if (v == 0.0) {
                const fu = std.math.frexp(u);
                return scalbnSafe(fu.significand / denom_s, fu.exponent - ec);
            }
            if (u == 0.0) {
                const fv = std.math.frexp(v);
                return scalbnSafe((fv.significand * r_m) / denom_s, fv.exponent + r_e - ec);
            }
            const fu = std.math.frexp(u);
            const fv = std.math.frexp(v);
            const e1 = fu.exponent - ec;
            const e2 = fv.exponent + r_e - ec;
            const frac_guard: i32 = @as(i32, std.math.floatFractionalBits(T)) + 6;
            var sum_m: T = undefined;
            var e_out: i32 = undefined;
            if (e1 >= e2) {
                e_out = e1;
                const diff = e2 - e1;
                if (diff >= -frac_guard) {
                    sum_m = @mulAdd(T, scalbnSafe(fv.significand, diff), r_m, fu.significand);
                } else {
                    sum_m = fu.significand;
                }
            } else {
                e_out = e2;
                const diff = e1 - e2;
                if (diff >= -frac_guard) {
                    sum_m = @mulAdd(T, fv.significand, r_m, scalbnSafe(fu.significand, diff));
                } else {
                    sum_m = fv.significand * r_m;
                }
            }
            return scalbnSafe(sum_m / denom_s, e_out);
        }

        /// Overflow- and underflow-safe complex division for floating-point `T`.
        ///
        /// Promotes `f16` to `f32` and `f32` to `f64` so all finite inputs evaluate
        /// without intermediate overflow or underflow. For `f64` and wider floats, uses
        /// exponent-separated Baudin-Smith division (`std.math.frexp` + zero-guarded `scalbn`).
        /// Returns `(NaN, NaN)` on zero denominator or NaN operands.
        pub inline fn div(self: Self, other: Self) Self {
            comptime std.debug.assert(isFloat(T));
            const a = self.re;
            const b = self.im;
            const c = other.re;
            const d = other.im;
            const nan: T = comptime std.math.nan(T);

            if (std.math.isNan(a) or std.math.isNan(b) or std.math.isNan(c) or std.math.isNan(d)) {
                return .{ .re = nan, .im = nan };
            }
            const ar = @abs(c);
            const ai = @abs(d);
            if (ar == 0 and ai == 0) {
                return .{ .re = nan, .im = nan };
            }

            const a_inf = std.math.isInf(a);
            const b_inf = std.math.isInf(b);
            const c_inf = std.math.isInf(c);
            const d_inf = std.math.isInf(d);
            if (c_inf or d_inf) {
                if (a_inf or b_inf) return .{ .re = nan, .im = nan };
                const cs: T = if (c_inf) std.math.copysign(@as(T, 1.0), c) else 0.0;
                const ds: T = if (d_inf) std.math.copysign(@as(T, 1.0), d) else 0.0;
                return .{
                    .re = 0.0 * (a * cs + b * ds),
                    .im = 0.0 * (b * cs - a * ds),
                };
            }
            if (a_inf or b_inf) {
                const as: T = if (a_inf) std.math.copysign(@as(T, 1.0), a) else 0.0;
                const bs: T = if (b_inf) std.math.copysign(@as(T, 1.0), b) else 0.0;
                const inf_t: T = comptime std.math.inf(T);
                return .{
                    .re = inf_t * (as * c + bs * d),
                    .im = inf_t * (bs * c - as * d),
                };
            }

            // For f16 (promote to f32) and f32 (promote to f64), the wider format's exponent
            // range strictly contains [floatTrueMin(T)^2, 2 * floatMax(T)^2], eliminating all
            // intermediate overflow/underflow and delivering exact product arithmetic.
            if (comptime T == f16 or T == f32) {
                const W = if (T == f16) f32 else f64;
                const aw: W = @floatCast(a);
                const bw: W = @floatCast(b);
                const cw: W = @floatCast(c);
                const dw: W = @floatCast(d);
                const denom: W = @mulAdd(W, cw, cw, dw * dw);
                return .{
                    .re = @floatCast(@mulAdd(W, aw, cw, bw * dw) / denom),
                    .im = @floatCast(@mulAdd(W, bw, cw, -(aw * dw)) / denom),
                };
            }

            // Purely real or purely imaginary denominator: exact in two divisions with zero scaling.
            if (d == 0.0) return .{ .re = a / c, .im = b / c };
            if (c == 0.0) return .{ .re = b / d, .im = -a / d };

            // Fast unscaled Baudin-Smith path when all nonzero operands sit well inside normal range
            // so intermediate products `r = d/c` and `b*r` can neither overflow nor underflow.
            const fast_hi: T = if (comptime T == f64) 1.0e90 else std.math.floatMax(T) * 0.125;
            const fast_lo: T = if (comptime T == f64) 1.0e-90 else std.math.floatMin(T) * (16.0 / std.math.floatEps(T));
            const aa = @abs(a);
            const ab = @abs(b);
            if (ar <= fast_hi and ai <= fast_hi and ar >= fast_lo and ai >= fast_lo and
                aa <= fast_hi and ab <= fast_hi and
                (aa == 0.0 or aa >= fast_lo) and (ab == 0.0 or ab >= fast_lo))
            {
                return smithDivUnscaled(a, b, c, d);
            }

            // Exponent-separated Baudin-Smith division: decomposes each operand independently
            // via `frexp` so unequal component exponents (e.g. (1e308, 1e-20)/(1, 0) or
            // (0, 1e-300)/(1e-200, 1e-300)) never suffer shared-exponent underflow.
            const fc = std.math.frexp(c);
            const fd = std.math.frexp(d);
            const den_guard: i32 = @as(i32, std.math.floatFractionalBits(T)) + 2;
            if (ar >= ai) {
                const r_m = fd.significand / fc.significand;
                const r_e = fd.exponent - fc.exponent;
                const denom_s = if (r_e >= -den_guard)
                    @mulAdd(T, scalbnSafe(fd.significand, r_e), scalbnSafe(r_m, r_e), fc.significand)
                else
                    fc.significand;
                return .{
                    .re = evalScaledQuotComponent(a, b, r_m, r_e, denom_s, fc.exponent),
                    .im = evalScaledQuotComponent(b, -a, r_m, r_e, denom_s, fc.exponent),
                };
            } else {
                const r_m = fc.significand / fd.significand;
                const r_e = fc.exponent - fd.exponent;
                const denom_s = if (r_e >= -den_guard)
                    @mulAdd(T, scalbnSafe(fc.significand, r_e), scalbnSafe(r_m, r_e), fd.significand)
                else
                    fd.significand;
                return .{
                    .re = evalScaledQuotComponent(b, a, r_m, r_e, denom_s, fd.exponent),
                    .im = evalScaledQuotComponent(-a, b, r_m, r_e, denom_s, fd.exponent),
                };
            }
        }

        inline fn smithDivUnscaled(a: T, b: T, c: T, d: T) Self {
            if (@abs(c) >= @abs(d)) {
                const r = d / c;
                const denom = @mulAdd(T, d, r, c);
                if (r != 0) {
                    return .{
                        .re = @mulAdd(T, b, r, a) / denom,
                        .im = @mulAdd(T, -a, r, b) / denom,
                    };
                }
                return .{
                    .re = (a + d * (b / c)) / denom,
                    .im = (b - d * (a / c)) / denom,
                };
            } else {
                const r = c / d;
                const denom = @mulAdd(T, c, r, d);
                if (r != 0) {
                    return .{
                        .re = @mulAdd(T, a, r, b) / denom,
                        .im = @mulAdd(T, b, r, -a) / denom,
                    };
                }
                return .{
                    .re = (b + c * (a / d)) / denom,
                    .im = (-a + c * (b / d)) / denom,
                };
            }
        }

        /// Overflow-safe reciprocal `1 / self`.
        pub inline fn reciprocal(self: Self) Self {
            comptime std.debug.assert(isFloat(T));
            return Self.one().div(self);
        }

        pub inline fn magSq(self: Self) T {
            if (comptime isFloat(T)) {
                return @mulAdd(T, self.re, self.re, self.im * self.im);
            }
            if (comptime isFixed(T)) {
                return self.re.mul(self.re).add(self.im.mul(self.im));
            }
            return (self.re *| self.re) +| (self.im *| self.im);
        }

        pub const squaredMagnitude = magSq;

        /// Overflow-safe Euclidean magnitude via `std.math.hypot`.
        pub inline fn mag(self: Self) T {
            comptime std.debug.assert(isFloat(T));
            if (comptime T == f16) {
                return @floatCast(std.math.hypot(@as(f32, @floatCast(self.re)), @as(f32, @floatCast(self.im))));
            }
            return std.math.hypot(self.re, self.im);
        }

        pub const magnitude = mag;

        /// Principal argument in `[-pi, pi]` via `std.math.atan2`.
        pub inline fn phase(self: Self) T {
            comptime std.debug.assert(isFloat(T));
            if (comptime T == f16) {
                return @floatCast(std.math.atan2(@as(f32, @floatCast(self.im)), @as(f32, @floatCast(self.re))));
            }
            return std.math.atan2(self.im, self.re);
        }

        pub const arg = phase;
    };
}

/// Mutable planar (Structure-of-Arrays) complex view.
pub fn PlanarComplex(comptime T: type) type {
    return struct {
        re: []T,
        im: []T,

        pub inline fn len(self: @This()) usize {
            std.debug.assert(self.re.len == self.im.len);
            return self.re.len;
        }

        pub inline fn asConst(self: @This()) PlanarComplexConst(T) {
            std.debug.assert(self.re.len == self.im.len);
            return .{ .re = self.re, .im = self.im };
        }
    };
}

/// Immutable planar (Structure-of-Arrays) complex view.
pub fn PlanarComplexConst(comptime T: type) type {
    return struct {
        re: []const T,
        im: []const T,

        pub inline fn len(self: @This()) usize {
            std.debug.assert(self.re.len == self.im.len);
            return self.re.len;
        }
    };
}

pub const Cf16 = Complex(f16);
pub const Cf32 = Complex(f32);
pub const Cf64 = Complex(f64);
pub const Ci8 = Complex(i8);
pub const Cu8 = Complex(u8);
pub const Ci16 = Complex(i16);
pub const Ci32 = Complex(i32);
pub const Ci64 = Complex(i64);
pub const Cq15 = Complex(Q15);
pub const Cq31 = Complex(Q31);

// TigerStyle compile-time ABI, fixed-point scale, and memory layout assertions.
comptime {
    std.debug.assert(NativeSimdBits >= 64);
    std.debug.assert(simdWidth(f32) >= 1 and simdWidth(f64) >= 1 and simdWidth(i16) >= 1);

    // Fixed-point binary layout and scale invariants
    std.debug.assert(@sizeOf(Q15) == 2 and @alignOf(Q15) == @alignOf(i16));
    std.debug.assert(@sizeOf(Q31) == 4 and @alignOf(Q31) == @alignOf(i32));
    std.debug.assert(Q15.SCALE == 32768.0 and Q31.SCALE == 2147483648.0);

    // Interleaved Complex(T) C/IQ layout invariants (zero padding, exact field offsets)
    std.debug.assert(@sizeOf(Cf16) == 4 and @offsetOf(Cf16, "re") == 0 and @offsetOf(Cf16, "im") == 2);
    std.debug.assert(@sizeOf(Cf32) == 8 and @offsetOf(Cf32, "re") == 0 and @offsetOf(Cf32, "im") == 4);
    std.debug.assert(@sizeOf(Cf64) == 16 and @offsetOf(Cf64, "re") == 0 and @offsetOf(Cf64, "im") == 8);
    std.debug.assert(@sizeOf(Ci8) == 2 and @sizeOf(Cu8) == 2);
    std.debug.assert(@sizeOf(Ci16) == 4 and @offsetOf(Ci16, "re") == 0 and @offsetOf(Ci16, "im") == 2);
    std.debug.assert(@sizeOf(Ci32) == 8 and @sizeOf(Ci64) == 16);
    std.debug.assert(@sizeOf(Cq15) == 4 and @sizeOf(Cq31) == 8);

    // ABI helper structs/enums
    std.debug.assert(@sizeOf(StreamCounts) == 2 * @sizeOf(usize));
    std.debug.assert(@sizeOf(Accuracy) == 1);
}

test "types: Complex layout, std interop, Smith div, Q15/Q31 fixed-point, simdWidth" {
    try std.testing.expect(simdWidth(f32) >= 1);
    try std.testing.expectEqual(simdWidth(f32), simdLanes(f32));
    try std.testing.expect(simdWidth(f64) >= 1);
    try std.testing.expect(simdWidth(u8) >= 1);

    try std.testing.expectEqual(@as(usize, 8), @sizeOf(Cf32));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(Cf64));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(Ci16));
    try std.testing.expectEqual(@as(usize, 2), @sizeOf(Ci8));
    try std.testing.expectEqual(@as(usize, 2), @sizeOf(Cu8));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(Cq15));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(Cq31));

    const a = Cf32.init(3.0, 4.0);
    const b = Cf32.init(1.0, -2.0);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), a.mag(), 1e-6);
    try std.testing.expectApproxEqAbs(std.math.complex.abs(a.toStd()), a.mag(), 1e-6);
    try std.testing.expectApproxEqAbs(std.math.complex.arg(a.toStd()), a.phase(), 1e-6);

    const q = a.div(b);
    const prod = q.mul(b);
    try std.testing.expectApproxEqAbs(a.re, prod.re, 1e-5);
    try std.testing.expectApproxEqAbs(a.im, prod.im, 1e-5);

    // Overflow- and underflow-safe division & reciprocal across extreme magnitudes
    const huge32 = Cf32.init(3e38, 3e38);
    const huge32_q = huge32.div(huge32);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), huge32_q.re, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), huge32_q.im, 1e-6);
    const huge32_r = huge32.reciprocal();
    try std.testing.expectApproxEqRel(@as(f32, 1.0 / 6.0e38), huge32_r.re, 1e-5);
    try std.testing.expectApproxEqRel(@as(f32, -1.0 / 6.0e38), huge32_r.im, 1e-5);

    const tiny32 = Cf32.init(1e-38, 1e-38);
    const tiny32_r = tiny32.reciprocal();
    try std.testing.expectApproxEqRel(@as(f32, 5e37), tiny32_r.re, 1e-5);
    try std.testing.expectApproxEqRel(@as(f32, -5e37), tiny32_r.im, 1e-5);

    const sub32 = Cf32.init(std.math.floatTrueMin(f32), std.math.floatTrueMin(f32));
    const sub32_q = sub32.div(sub32);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sub32_q.re, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), sub32_q.im, 1e-6);

    const huge64 = Cf64.init(1e308, 1e308);
    const huge64_q = huge64.div(huge64);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), huge64_q.re, 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), huge64_q.im, 1e-14);
    const huge64_r = huge64.reciprocal();
    try std.testing.expectApproxEqRel(@as(f64, 5e-309), huge64_r.re, 1e-12);
    try std.testing.expectApproxEqRel(@as(f64, -5e-309), huge64_r.im, 1e-12);

    const sub64 = Cf64.init(1e-320, 1e-320);
    const sub64_q = sub64.div(sub64);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), sub64_q.re, 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), sub64_q.im, 1e-14);

    const huge16 = Cf16.init(40000.0, 40000.0);
    const huge16_q = huge16.div(huge16);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), @as(f32, @floatCast(huge16_q.re)), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), @as(f32, @floatCast(huge16_q.im)), 1e-3);

    const zero_div = Cf64.zero().div(Cf64.zero());
    try std.testing.expect(std.math.isNan(zero_div.re) and std.math.isNan(zero_div.im));
    const inf_div = Cf64.init(1.0, 2.0).div(Cf64.init(std.math.inf(f64), 0.0));
    try std.testing.expectEqual(@as(f64, 0.0), inf_div.re);
    try std.testing.expectEqual(@as(f64, 0.0), inf_div.im);

    // Q15 / Q31 round-trip and saturation
    const q15_half = Q15.fromFloat(f32, 0.5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), q15_half.toFloat(f32), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), q15_half.mul(q15_half).toFloat(f32), 1e-4);
    try std.testing.expectEqual(Q15.ONE_MINUS_EPS.raw, Q15.NEG_ONE.mul(Q15.NEG_ONE).raw);

    const q31_half = Q31.fromFloat(f64, -0.5);
    try std.testing.expectApproxEqAbs(@as(f64, -0.5), q31_half.toFloat(f64), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), q31_half.mul(q31_half).toFloat(f64), 1e-9);
    try std.testing.expectEqual(Q31.ONE_MINUS_EPS.raw, Q31.NEG_ONE.mul(Q31.NEG_ONE).raw);
    try std.testing.expectEqual(@as(i16, 0), Q15.fromFloat(f32, std.math.nan(f32)).raw);
    try std.testing.expectEqual(std.math.maxInt(i16), Q15.fromFloat(f32, std.math.inf(f32)).raw);
    try std.testing.expectEqual(std.math.minInt(i16), Q15.fromFloat(f32, -std.math.inf(f32)).raw);
}

test "types: Complex(f64) division zero-scalbn, unequal exponents, and 50k f128 stress sweep" {
    const tmin = std.math.floatTrueMin(f64);
    const divRt = struct {
        noinline fn call(num: Cf64, den: Cf64) Cf64 {
            return num.div(den);
        }
        noinline fn recip(den: Cf64) Cf64 {
            return den.reciprocal();
        }
    };

    // Exact axis, zero-component, subnormal, and unequal-exponent regression cases (runtime)
    const q1 = divRt.call(Cf64.init(1e308, 0.0), Cf64.init(1.0, 0.0));
    try std.testing.expectEqual(@as(f64, 1e308), q1.re);
    try std.testing.expectEqual(@as(f64, 0.0), q1.im);

    const q2 = divRt.call(Cf64.zero(), Cf64.init(tmin, 0.0));
    try std.testing.expectEqual(@as(f64, 0.0), q2.re);
    try std.testing.expectEqual(@as(f64, 0.0), q2.im);

    const q2b = divRt.call(Cf64.zero(), Cf64.init(1e-300, 1e-300));
    try std.testing.expectEqual(@as(f64, 0.0), q2b.re);
    try std.testing.expectEqual(@as(f64, 0.0), q2b.im);

    const q3 = divRt.call(Cf64.init(1e308, 1e-20), Cf64.init(1.0, 0.0));
    try std.testing.expectEqual(@as(f64, 1e308), q3.re);
    try std.testing.expectEqual(@as(f64, 1e-20), q3.im);

    const q4 = divRt.call(Cf64.init(1.0, 0.0), Cf64.init(tmin, 0.0));
    try std.testing.expect(std.math.isPositiveInf(q4.re));
    try std.testing.expectEqual(@as(f64, 0.0), q4.im);

    const q4r = divRt.recip(Cf64.init(tmin, 0.0));
    try std.testing.expect(std.math.isPositiveInf(q4r.re));
    try std.testing.expectEqual(@as(f64, 0.0), q4r.im);

    const q5 = divRt.call(Cf64.init(1e-300, 0.0), Cf64.init(1e-200, 0.0));
    try std.testing.expectApproxEqRel(@as(f64, 1e-100), q5.re, 1e-14);
    try std.testing.expectEqual(@as(f64, 0.0), q5.im);

    const q6 = divRt.call(Cf64.init(1.0, 0.0), Cf64.init(1e-300, 0.0));
    try std.testing.expectApproxEqRel(@as(f64, 1e300), q6.re, 1e-14);
    try std.testing.expectEqual(@as(f64, 0.0), q6.im);

    // Unequal denominator/numerator component exponents with both c != 0 and d != 0
    const q7 = divRt.call(Cf64.init(0.0, 1e-300), Cf64.init(1e-200, 1e-300));
    try std.testing.expectApproxEqRel(@as(f64, 1e-200), q7.re, 1e-13);
    try std.testing.expectApproxEqRel(@as(f64, 1e-100), q7.im, 1e-13);

    const q8 = divRt.call(Cf64.init(1e308, 0.0), Cf64.init(1e200, 1e-150));
    try std.testing.expectApproxEqRel(@as(f64, 1e108), q8.re, 1e-13);
    try std.testing.expectApproxEqRel(@as(f64, -1e-242), q8.im, 1e-13);

    const q9 = divRt.call(Cf64.init(1e308, 1e-20), Cf64.init(1.0, 1e-300));
    try std.testing.expectApproxEqRel(@as(f64, 1e308), q9.re, 1e-14);
    try std.testing.expectApproxEqRel(@as(f64, -1e8), q9.im, 1e-13);

    // 50,000 random f64 complex divisions across full exponent range vs f128 reference
    var prng = std.Random.DefaultPrng.init(0x5e3d_f64d_1234_5678);
    const rng = prng.random();
    const randComp = struct {
        fn next(r: std.Random) f64 {
            const kind = r.uintLessThan(u8, 16);
            if (kind == 0) return 0.0;
            if (kind == 1) return -0.0;
            const sign: f64 = if (r.boolean()) 1.0 else -1.0;
            const mant: f64 = 0.5 + 0.5 * r.float(f64);
            const exp: i32 = switch (kind) {
                2 => -1073 + @as(i32, r.uintLessThan(u8, 55)),
                3 => 980 + @as(i32, r.uintLessThan(u8, 44)),
                else => @as(i32, r.intRangeAtMost(i32, -1070, 1022)),
            };
            return std.math.scalbn(sign * mant, exp);
        }
    }.next;

    for (0..50_000) |_| {
        const a = randComp(rng);
        const b = randComp(rng);
        var c = randComp(rng);
        const d = randComp(rng);
        if (c == 0.0 and d == 0.0) c = 1.0;

        const got = Cf64.init(a, b).div(Cf64.init(c, d));

        const a128: f128 = @floatCast(a);
        const b128: f128 = @floatCast(b);
        const c128: f128 = @floatCast(c);
        const d128: f128 = @floatCast(d);
        const den128: f128 = c128 * c128 + d128 * d128;
        const ref_re: f64 = @floatCast((a128 * c128 + b128 * d128) / den128);
        const ref_im: f64 = @floatCast((b128 * c128 - a128 * d128) / den128);

        for ([2]struct { f64, f64 }{ .{ got.re, ref_re }, .{ got.im, ref_im } }) |pair| {
            const g = pair[0];
            const rf = pair[1];
            if (std.math.isInf(rf)) {
                try std.testing.expect(std.math.isInf(g) and (g > 0) == (rf > 0));
            } else if (rf == 0.0) {
                try std.testing.expect(@abs(g) <= 4.0 * tmin);
            } else {
                try std.testing.expect(std.math.isFinite(g));
                const tol = @max(1e-12 * @abs(rf), 4.0 * tmin);
                try std.testing.expect(@abs(g - rf) <= tol);
            }
        }
    }
}
