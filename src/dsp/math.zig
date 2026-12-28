//! Vectorized Transcendental Math, Phase Wrapping/Unwrapping, and dB Conversions (`libexact.dsp.math`).
//!
//! Uses Zig's standard library math builtins (`@sin`, `@cos`, `@sqrt`, `@exp`,
//! `@exp2`, `@log`, `@log2`, `@log10`, `@mulAdd`) and `std.math` (`atan`, `atan2`,
//! `pow`, `hypot`, `tanh`) for `.exact` mode, and provides bounded-error SIMD
//! polynomial/rational approximations for `.fast` mode.
//!
//! Every numerical constant (Maclaurin factorial reciprocals, Padé rational
//! coefficients, Remez minimax `exp2` coefficients, Lomont `rsqrt` bit seed,
//! IEEE-754 mantissa/exponent masks derived from `std.math.float*`, and decibel
//! scale factors) is declared with its mathematical derivation and error bound.
//!
//! Freestanding, zero-allocation, arbitrary-length, aligned/unaligned safe.
//!
//! Example:
//! ```zig
//! const dsp = libexact.dsp;
//! const angles = [_]f32{ 0.0, std.math.pi / 2.0, std.math.pi };
//! var s: [3]f32 = undefined;
//! var c: [3]f32 = undefined;
//! dsp.math.sincos(f32, &s, &c, &angles, .fast);
//! try std.testing.expectApproxEqAbs(@as(f32, 1.0), s[1], 1e-5);
//! try std.testing.expectApproxEqAbs(@as(f32, -1.0), c[2], 1e-5);
//!
//! const db = dsp.math.powerToDbScalar(f32, 100.0, 1e-12);
//! try std.testing.expectApproxEqAbs(@as(f32, 20.0), db, 1e-5);
//! ```

const std = @import("std");
const types = @import("types.zig");

const Complex = types.Complex;
const PlanarComplex = types.PlanarComplex;
const Accuracy = types.Accuracy;
const loadVec = types.loadVec;
const storeVec = types.storeVec;

// =============================================================================
// Documented Mathematical & IEEE-754 Approximation Constants
// =============================================================================

/// Interleaved scalar lane count per complex sample (`{ cos, sin }`).
const COMPLEX_LANES: comptime_int = 2;

/// Quarter-turn `pi / 2` used for Cody-Waite quadrant range reduction and `atan`/`atan2` biases.
const HALF_PI = std.math.pi / 2.0;
/// Eighth-turn `pi / 4` used as mid-region bias in 3-region `atan` reduction.
const QUARTER_PI = std.math.pi / 4.0;
/// Reciprocal quarter-turn `2 / pi` converting radians to quadrant index `k = round(x * 2 / pi)`.
const INV_HALF_PI = 2.0 / std.math.pi;
/// Number of quadrants per full revolution (`2 * pi / (pi / 2) = 4`), and its reciprocal for float mod-4.
const QUADRANTS_PER_TURN = 4.0;
const INV_QUADRANTS_PER_TURN = 1.0 / QUADRANTS_PER_TURN;

/// Reciprocal factorials `1 / k!` for Maclaurin expansions of `sin(r)` (odd degree 7) and
/// `cos(r)` (even degree 8) on the reduced domain `r in [-pi/4, pi/4]`.
/// Truncation bounds on `[-pi/4, pi/4]`:
/// - `sin`: `|r|^9 / 9! <= (pi/4)^9 / 362880 ≈ 3.13e-7` (max `f32` abs error `< 1e-6`).
/// - `cos`: `|r|^10 / 10! <= (pi/4)^10 / 3628800 ≈ 2.46e-8` (max `f32` abs error `< 1e-6`).
const INV_FACT_2 = 1.0 / 2.0; // 1 / 2!
const INV_FACT_3 = 1.0 / 6.0; // 1 / 3! (also used in small-angle sinc Taylor 1 - u^2 / 6)
const INV_FACT_4 = 1.0 / 24.0; // 1 / 4!
const INV_FACT_5 = 1.0 / 120.0; // 1 / 5!
const INV_FACT_6 = 1.0 / 720.0; // 1 / 6!
const INV_FACT_7 = 1.0 / 5040.0; // 1 / 7!
const INV_FACT_8 = 1.0 / 40320.0; // 1 / 8!
const INV_FACT_9 = 1.0 / 362880.0; // 1 / 9!

/// Safe Cody-Waite range limit for `fastSinCosVec`; lanes outside `[-16384, 16384]`
/// or non-finite values fall back to exact `@sin` / `@cos`.
const FAST_TRIG_RANGE_LIMIT = 16384.0;

/// 4-part exact binary split of `pi / 2` for `f32` Cody-Waite reduction on `|x| <= 16384`.
/// Each of `C1`, `C2`, `C3` has <= 8 significant mantissa bits so `k * Ci` is exact in `f32`
/// for every quadrant index `|k| <= 10431 < 2^14`.
const HALF_PI_C1_F32: f32 = 0x1.92p+0;
const HALF_PI_C2_F32: f32 = 0x1.f8p-12;
const HALF_PI_C3_F32: f32 = 0x1.a8p-19;
const HALF_PI_C4_F32: f32 = 0x1.110b46p-26;

/// 3-part exact binary split of `pi / 2` for `f64` Cody-Waite reduction (~110-bit accuracy).
/// `HI` (27 bits) and `MID` (29 bits) multiply `|k| < 2^24` with zero rounding error in `f64`.
const HALF_PI_HI_F64: f64 = 0x1.921fb54p+0;
const HALF_PI_MID_F64: f64 = 0x1.10b4611p-30;
const HALF_PI_LO_F64: f64 = 0x1.4c4c6628b80dcp-59;

/// 3-part exact binary split of `tau = 2 * pi` for `f64` phase wrapping (~110-bit accuracy)
/// on `|x| <= WRAP_CW_LIMIT_F64` (`|k| < 2^24`), with exact Payne-Hanek binary reduction beyond.
const TAU_HI_F64: f64 = 0x1.921fb54p+2;
const TAU_MID_F64: f64 = 0x1.10b4611p-28;
const TAU_LO_F64: f64 = 0x1.4c4c6628b80dcp-57;
const WRAP_CW_LIMIT_F64: f64 = 1.05e8;

/// First 1280 fractional bits (20 big-endian `u64` words) of `1 / (2 * pi)`, enabling
/// exact Payne-Hanek range reduction modulo `2 * pi` across the entire finite `f64` domain
/// (max binary exponent `lsb_exp = 971`, plus 192 product bits = 1163 bits < 1280 bits).
const INV_TAU_FRAC_WORDS: [20]u64 = .{
    0x28be60db9391054a,
    0x7f09d5f47d4d3770,
    0x36d8a5664f10e410,
    0x7f9458eaf7aef158,
    0x6dc91b8e909374b8,
    0x01924bba82746487,
    0x3f877ac72c4a69cf,
    0xba208d7d4baed121,
    0x3a671c09ad17df90,
    0x4e64758e60d4ce7d,
    0x272117e2ef7e4a0e,
    0xc7fe25fff7816603,
    0xfbcbc462d6829b47,
    0xdb4d9fb3c9f2c26d,
    0xd3d18fd9a797fa8b,
    0x5d49eeb1faf97c5e,
    0xcf41ce7de294a4ba,
    0x9afed7ec47e35742,
    0x1580cc11bf1edaea,
    0xfc33ef0826bd0d87,
};

/// Subnormal renormalization shift (`2^24`) for `fastLog2F32Vec` so positive subnormal `f32`
/// inputs are scaled into the normal range before exponent/mantissa extraction.
const F32_SUBNORMAL_RENORM_SHIFT: comptime_int = 24;
const F32_SUBNORMAL_RENORM_SCALE: f32 = @as(f32, 1 << F32_SUBNORMAL_RENORM_SHIFT);

/// Small-angle Taylor switchover for `fastTanhVec` (`|x| < 1e-3`: `x * (1 - x^2 / 3)`).
const TANH_SMALL_THRESHOLD = 1.0e-3;
const TANH_TAYLOR_C3 = -1.0 / 3.0;

/// Small-angle switchover thresholds for `sinc(x) = sin(u)/u ≈ 1 - u^2 / 6`.
/// Chosen so remainder `u^4 / 120 < floatEps(T) / 2` while preventing `0 / 0` cancellation.
const SINC_EPS_F16: f16 = 1e-3;
const SINC_EPS_F32: f32 = 1e-6;
const SINC_EPS_F64: f64 = 1e-12;

/// Cephes 3-region `atan(x)` range-reduction boundaries:
/// - `|x| <= tan(pi / 8) = sqrt(2) - 1`: direct evaluation `z = |x|`, bias `0`.
/// - `tan(pi / 8) < |x| <= tan(3*pi / 8) = sqrt(2) + 1`: `z = (|x| - 1) / (|x| + 1)`, bias `pi / 4`.
/// - `|x| > tan(3*pi / 8)`: `z = -1 / |x|`, bias `pi / 2`.
/// Maps all `x in R` into `|z| <= tan(pi / 8) ≈ 0.41421356`.
const TAN_PI_OVER_8 = std.math.sqrt2 - 1.0;
const TAN_3PI_OVER_8 = std.math.sqrt2 + 1.0;

/// Exact `[5/4]` Padé rational approximant to `atan(z)` around `z = 0`:
/// `atan(z) ≈ z * (1 + (7/9)*z^2 + (64/945)*z^4) / (1 + (10/9)*z^2 + (5/21)*z^4)`.
/// Leading truncation term is `-(128/99225) * z^9`; on `|z| <= tan(pi/8)`, max abs error `< 4.5e-7`
/// (`< 1e-6` including `f32` rounding).
const ATAN_PADE_NUM_C2 = 7.0 / 9.0;
const ATAN_PADE_NUM_C4 = 64.0 / 945.0;
const ATAN_PADE_DEN_C2 = 10.0 / 9.0;
const ATAN_PADE_DEN_C4 = 5.0 / 21.0;

/// Exponent scaling factor `-2 * log2(e)` for `tanh(x) = sign(x) * (1 - 2^(-2*log2(e)*|x|)) / (1 + 2^(-2*log2(e)*|x|))`.
/// Inherits `fastExp2Vec` accuracy (max abs error `< 3e-6` across `(-inf, +inf)`).
const TANH_NEG_2_LOG2E = -2.0 * std.math.log2e;

/// Chris Lomont (2003), "Fast Inverse Square Root": optimal IEEE-754 `f32` bit-hack
/// initial seed for `1 / sqrt(x)`. Followed by 2 Newton-Raphson iterations
/// `y <- y * (1.5 - 0.5 * x * y^2)`, yielding max relative error `< 1e-6` on positive normal `f32`.
const RSQRT_F32_LOMONT_MAGIC: u32 = 0x5f375a86;
const RSQRT_NR_HALF: f32 = 0.5;
const RSQRT_NR_THREE_HALVES: f32 = 1.5;

/// Degree-5 minimax (Remez) polynomial for `2^f` on `f in [0, 1]` (Cephes / minimax fit):
/// `2^f ≈ c0 + f*(c1 + f*(c2 + f*(c3 + f*(c4 + f*c5))))`.
/// Matches `2^0 = 1`, `2^1 ≈ 2` with max relative error `< 2e-6` over `[0, 1]`.
const EXP2_POLY_C0 = 1.0;
const EXP2_POLY_C1 = 0.6931530732;
const EXP2_POLY_C2 = 0.2401536170;
const EXP2_POLY_C3 = 0.0558263181;
const EXP2_POLY_C4 = 0.0089893397;
const EXP2_POLY_C5 = 0.0018775767;

/// IEEE-754 single-precision bit-layout constants derived directly from `std.math.float*`.
const F32_MANTISSA_BITS: u5 = std.math.floatMantissaBits(f32);
const F32_EXPONENT_BITS: comptime_int = std.math.floatExponentBits(f32);
const F32_EXPONENT_BIAS: i32 = std.math.floatExponentMax(f32);
const F32_EXPONENT_MASK: u32 = (@as(u32, 1) << F32_EXPONENT_BITS) - 1;
const F32_MANTISSA_MASK: u32 = (@as(u32, 1) << F32_MANTISSA_BITS) - 1;
/// IEEE-754 bit pattern of `1.0f32` (`exponent = bias`, `mantissa = 0`, i.e. `0x3F800000`),
/// used to re-normalize extracted mantissa bits into `[1.0, 2.0)`.
const F32_EXP_ZERO_BITS: u32 = @as(u32, @intCast(F32_EXPONENT_BIAS)) << F32_MANTISSA_BITS;

/// Odd-power series for `log2(m)` on `m in [1, 2)` via `t = (m - 1) / (m + 1) in [0, 1/3)`:
/// `log2(m) = (2 * log2(e)) * t * (1 + t^2/3 + t^4/5 + t^6/7)`.
/// Remainder `< (2/ln2) * (1/3)^9 / 9 ≈ 1.6e-5` (max abs error `< 3e-5` on positive normal `f32`).
const LOG2_ARTANH_C1 = 1.0;
const LOG2_ARTANH_C3 = 1.0 / 3.0;
const LOG2_ARTANH_C5 = 1.0 / 5.0;
const LOG2_ARTANH_C7 = 1.0 / 7.0;
const LOG2_ARTANH_SCALE = 2.0 * std.math.log2e;

/// Change-of-base constant `log10(2) = ln(2) * log10(e) = ln(2) / ln(10)`.
const LOG10_OF_2 = std.math.ln2 * std.math.log10e;

/// Decibel (dB) scaling constants:
/// - Power ratio: `dB = 10 * log10(P / P_ref)` (`DB_POWER_SCALE = 10.0`).
/// - Amplitude / field ratio: `dB = 20 * log10(A / A_ref)` (`DB_AMP_SCALE = 20.0`, since `P ~ A^2`).
const DB_POWER_SCALE = 10.0;
const DB_AMP_SCALE = 20.0;
/// Fast `log2(P) -> 10 * log10(P)` multiplier (`10 * log10(2)`).
const LOG2_TO_DB_POWER = DB_POWER_SCALE * LOG10_OF_2;
/// Fast `log2(A) -> 20 * log10(A)` multiplier (`20 * log10(2)`).
const LOG2_TO_DB_AMP = DB_AMP_SCALE * LOG10_OF_2;
/// Exact `dB -> log2(10^(dB/10))` exponent factor (`ln(10) / (10 * ln(2))`).
const DB_POWER_TO_EXP2 = std.math.ln10 / (DB_POWER_SCALE * std.math.ln2);
/// Exact `dB -> log2(10^(dB/20))` exponent factor (`ln(10) / (20 * ln(2))`).
const DB_AMP_TO_EXP2 = std.math.ln10 / (DB_AMP_SCALE * std.math.ln2);

comptime {
    // Verify IEEE-754 bit-field derivations match canonical IEEE-754 binary32 layout.
    std.debug.assert(F32_MANTISSA_BITS == 23 and F32_EXPONENT_BITS == 8);
    std.debug.assert(F32_EXPONENT_BIAS == 127);
    std.debug.assert(F32_EXPONENT_MASK == 0xFF);
    std.debug.assert(F32_MANTISSA_MASK == 0x007FFFFF);
    std.debug.assert(F32_EXP_ZERO_BITS == @as(u32, @bitCast(@as(f32, 1.0))));
    // Verify split Cody-Waite constants sum identically to `pi/2` and `2*pi` in `f64`.
    std.debug.assert(@as(f64, HALF_PI_C1_F32) + @as(f64, HALF_PI_C2_F32) + @as(f64, HALF_PI_C3_F32) + @as(f64, HALF_PI_C4_F32) == HALF_PI);
    std.debug.assert(HALF_PI_HI_F64 + HALF_PI_MID_F64 + HALF_PI_LO_F64 == HALF_PI);
    std.debug.assert(TAU_HI_F64 + TAU_MID_F64 + TAU_LO_F64 == std.math.tau);
}

/// Vectorized IEEE-754 `copysign(mag, sgn)` preserving `-0.0` and `NaN`.
inline fn copysignVec(comptime T: type, comptime L: usize, mag: @Vector(L, T), sgn: @Vector(L, T)) @Vector(L, T) {
    const bits = @bitSizeOf(T);
    const U = @Int(.unsigned, bits);
    const VU = @Vector(L, U);
    const sign_mask: VU = @splat(@as(U, 1) << (bits - 1));
    const mag_bits: VU = @bitCast(mag);
    const sgn_bits: VU = @bitCast(sgn);
    return @bitCast((mag_bits & ~sign_mask) | (sgn_bits & sign_mask));
}

inline fn sincSmallAngleThreshold(comptime T: type) T {
    comptime std.debug.assert(types.isFloat(T));
    return switch (T) {
        f16 => SINC_EPS_F16,
        f32 => SINC_EPS_F32,
        f64 => SINC_EPS_F64,
        else => @floatCast(SINC_EPS_F64),
    };
}

// =============================================================================
// Bounded-Error SIMD Fast Approximations (f32 / f64)
// =============================================================================

/// Fast vectorized `sin` & `cos` via multi-part Cody-Waite range reduction on `|x| <= 16384`
/// and degree-9 / degree-8 Maclaurin polynomials on `[-pi/4, pi/4]` (max abs error `< 1e-6`),
/// with exact `@sin` / `@cos` fallback on out-of-range or non-finite lanes.
inline fn fastSinCosVec(comptime T: type, comptime L: usize, x: @Vector(L, T)) struct {
    s: @Vector(L, T),
    c: @Vector(L, T),
} {
    if (comptime T == f16) {
        return .{ .s = @sin(x), .c = @cos(x) };
    }
    const V = @Vector(L, T);
    const inv_half_pi: V = @splat(@as(T, INV_HALF_PI));
    const zero: V = @splat(0.0);
    const limit: V = @splat(@as(T, FAST_TRIG_RANGE_LIMIT));

    // `@abs(x) <= limit` is false for NaN, +-inf, and |x| > 16384.
    const in_range = @abs(x) <= limit;
    const safe_x = @select(T, in_range, x, zero);

    // Quadrant index k = round(safe_x * 2/pi) and multi-part Cody-Waite reduction.
    const kf = @round(safe_x * inv_half_pi);
    var r: V = undefined;
    if (comptime T == f32) {
        r = @mulAdd(V, -kf, @as(V, @splat(HALF_PI_C1_F32)), safe_x);
        r = @mulAdd(V, -kf, @as(V, @splat(HALF_PI_C2_F32)), r);
        r = @mulAdd(V, -kf, @as(V, @splat(HALF_PI_C3_F32)), r);
        r = @mulAdd(V, -kf, @as(V, @splat(HALF_PI_C4_F32)), r);
    } else {
        r = @mulAdd(V, -kf, @as(V, @splat(@as(T, HALF_PI_HI_F64))), safe_x);
        r = @mulAdd(V, -kf, @as(V, @splat(@as(T, HALF_PI_MID_F64))), r);
        r = @mulAdd(V, -kf, @as(V, @splat(@as(T, HALF_PI_LO_F64))), r);
    }
    const r2 = r * r;

    // Degree-9 odd polynomial for sin(r) on [-pi/4, pi/4]:
    // sin(r) ≈ r * (1 - r^2/3! + r^4/5! - r^6/7! + r^8/9!) (truncation < 1.8e-9)
    const s_poly = @mulAdd(
        V,
        r2,
        @mulAdd(
            V,
            r2,
            @mulAdd(
                V,
                r2,
                @mulAdd(V, r2, @as(V, @splat(@as(T, INV_FACT_9))), @as(V, @splat(@as(T, -INV_FACT_7)))),
                @as(V, @splat(@as(T, INV_FACT_5))),
            ),
            @as(V, @splat(@as(T, -INV_FACT_3))),
        ),
        @as(V, @splat(@as(T, 1.0))),
    ) * r;

    // Degree-8 even polynomial for cos(r) on [-pi/4, pi/4]:
    // cos(r) ≈ 1 - r^2/2! + r^4/4! - r^6/6! + r^8/8! (truncation < 2.5e-8)
    const c_poly = @mulAdd(
        V,
        r2,
        @mulAdd(
            V,
            r2,
            @mulAdd(
                V,
                r2,
                @mulAdd(V, r2, @as(V, @splat(@as(T, INV_FACT_8))), @as(V, @splat(@as(T, -INV_FACT_6)))),
                @as(V, @splat(@as(T, INV_FACT_4))),
            ),
            @as(V, @splat(@as(T, -INV_FACT_2))),
        ),
        @as(V, @splat(@as(T, 1.0))),
    );

    // Quadrant selection using `kf mod 4` in float arithmetic (avoids raw @intFromFloat).
    const q4 = kf - @as(V, @splat(@as(T, QUADRANTS_PER_TURN))) * @floor(kf * @as(V, @splat(@as(T, INV_QUADRANTS_PER_TURN))));
    const is_q1 = q4 == @as(V, @splat(@as(T, 1.0)));
    const is_q2 = q4 == @as(V, @splat(@as(T, 2.0)));
    const is_q3 = q4 == @as(V, @splat(@as(T, 3.0)));
    const swap_sc = is_q1 | is_q3;

    const s_raw = @select(T, swap_sc, c_poly, s_poly);
    const c_raw = @select(T, swap_sc, s_poly, c_poly);

    const neg_s = is_q2 | is_q3;
    const neg_c = is_q1 | is_q2;

    var s_out = @select(T, neg_s, -s_raw, s_raw);
    // Preserve IEEE signed zero (`sin(-0.0) == -0.0`), which Cody-Waite FMA clears to `+0.0`.
    s_out = @select(T, x == zero, x, s_out);
    var c_out = @select(T, neg_c, -c_raw, c_raw);

    if (!@reduce(.And, in_range)) {
        const x_arr: [L]T = x;
        const ok_arr: [L]bool = in_range;
        var s_arr: [L]T = s_out;
        var c_arr: [L]T = c_out;
        for (0..L) |j| {
            if (!ok_arr[j]) {
                s_arr[j] = @sin(x_arr[j]);
                c_arr[j] = @cos(x_arr[j]);
            }
        }
        s_out = s_arr;
        c_out = c_arr;
    }
    return .{ .s = s_out, .c = c_out };
}

/// Fast vectorized `atan(x)` on all real numbers via 3-region range reduction
/// (`|x| <= tan(pi/8)`, `tan(pi/8) < |x| <= tan(3*pi/8)`, `|x| > tan(3*pi/8)`)
/// and exact Padé `[5/4]` rational approximant on `[0, tan(pi/8)]` (max abs error `< 1e-6`),
/// preserving signed zero (`atan(-0.0) == -0.0`), `±inf`, and `NaN`.
inline fn fastAtanVec(comptime T: type, comptime L: usize, x: @Vector(L, T)) @Vector(L, T) {
    const V = @Vector(L, T);
    const one: V = @splat(1.0);
    const ax = @abs(x);
    const t_lo: V = @splat(@as(T, TAN_PI_OVER_8));
    const t_hi: V = @splat(@as(T, TAN_3PI_OVER_8));

    const is_hi = ax > t_hi;
    const is_mid = (ax > t_lo) & (!is_hi);

    // Safe denominator avoids div-by-zero when ax == 0
    const safe_ax = @select(T, is_hi, ax, one);
    const z_hi = -one / safe_ax;
    const z_mid = (ax - one) / (ax + one);
    const z = @select(T, is_hi, z_hi, @select(T, is_mid, z_mid, ax));

    const z2 = z * z;
    const num = @mulAdd(
        V,
        z2,
        @mulAdd(V, z2, @as(V, @splat(@as(T, ATAN_PADE_NUM_C4))), @as(V, @splat(@as(T, ATAN_PADE_NUM_C2)))),
        one,
    );
    const den = @mulAdd(
        V,
        z2,
        @mulAdd(V, z2, @as(V, @splat(@as(T, ATAN_PADE_DEN_C4))), @as(V, @splat(@as(T, ATAN_PADE_DEN_C2)))),
        one,
    );
    const approx = z * (num / den);
    const bias = @select(
        T,
        is_hi,
        @as(V, @splat(@as(T, HALF_PI))),
        @select(T, is_mid, @as(V, @splat(@as(T, QUARTER_PI))), @as(V, @splat(0.0))),
    );
    const mag = bias + approx;
    return copysignVec(T, L, mag, x);
}

inline fn atan2ExactScalar(comptime T: type, y: T, x: T) T {
    return if (comptime T == f16) @floatCast(std.math.atan2(@as(f32, @floatCast(y)), @as(f32, @floatCast(x)))) else std.math.atan2(y, x);
}

/// Fast vectorized `atan2(y, x)` (max abs error `< 3e-5`), routing zero, infinite,
/// and NaN lanes to exact IEEE `std.math.atan2` so signed zeros and special quadrants match `.exact`.
inline fn fastAtan2Vec(comptime T: type, comptime L: usize, y: @Vector(L, T), x: @Vector(L, T)) @Vector(L, T) {
    const V = @Vector(L, T);
    const zero: V = @splat(0.0);
    const one: V = @splat(1.0);
    const inf_v: V = @splat(std.math.inf(T));
    const pi: V = @splat(@as(T, std.math.pi));

    // Only strictly finite nonzero lanes use the fast SIMD quotient path; all signed-zero,
    // axis, infinite, and NaN lanes delegate to exact IEEE `std.math.atan2`.
    const x_ok = (x != zero) & (@abs(x) < inf_v);
    const y_ok = (y != zero) & (@abs(y) < inf_v);
    const fast_ok = x_ok & y_ok;

    const safe_x = @select(T, fast_ok, x, one);
    const safe_y = @select(T, fast_ok, y, one);
    const base = fastAtanVec(T, L, safe_y / safe_x);
    const x_neg = safe_x < zero;
    const y_neg = safe_y < zero;
    const pi_adj = @select(T, y_neg, base - pi, base + pi);
    var res = @select(T, x_neg, pi_adj, base);

    if (!@reduce(.And, fast_ok)) {
        const x_arr: [L]T = x;
        const y_arr: [L]T = y;
        const ok_arr: [L]bool = fast_ok;
        var out_arr: [L]T = res;
        for (0..L) |j| {
            if (!ok_arr[j]) {
                out_arr[j] = atan2ExactScalar(T, y_arr[j], x_arr[j]);
            }
        }
        res = out_arr;
    }
    return res;
}

/// Fast vectorized `tanh(x)` across all real numbers via `sign(x) * (1 - exp(-2|x|)) / (1 + exp(-2|x|))`
/// using `fastExp2Vec` (max abs error `< 3e-6` across `(-inf, +inf)`), preserving `-0.0` and `NaN`.
inline fn fastTanhVec(comptime T: type, comptime L: usize, x: @Vector(L, T)) @Vector(L, T) {
    const V = @Vector(L, T);
    const one: V = @splat(1.0);
    const neg_2log2e: V = @splat(@as(T, TANH_NEG_2_LOG2E));
    const ax = @abs(x);
    const small = ax < @as(V, @splat(@as(T, TANH_SMALL_THRESHOLD)));
    const e = fastExp2Vec(T, L, ax * neg_2log2e);
    const mag_exp = (one - e) / (one + e);
    const mag_small = ax * @mulAdd(V, ax * ax, @as(V, @splat(@as(T, TANH_TAYLOR_C3))), one);
    const mag = @select(T, small, mag_small, mag_exp);
    return copysignVec(T, L, mag, x);
}

// =============================================================================
// Vectorized Transcendental Operations
// =============================================================================

/// Vectorized `sin(x)`.
pub fn sin(comptime T: type, dst: []T, x: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    if (accuracy == .fast) {
        while (i + L <= x.len) : (i += L) {
            storeVec(V, dst, i, fastSinCosVec(T, L, loadVec(V, x, i)).s);
        }
        while (i < x.len) : (i += 1) dst[i] = @sin(x[i]);
        return;
    }
    while (i + L <= x.len) : (i += L) {
        storeVec(V, dst, i, @sin(loadVec(V, x, i)));
    }
    while (i < x.len) : (i += 1) dst[i] = @sin(x[i]);
}

/// Vectorized `cos(x)`.
pub fn cos(comptime T: type, dst: []T, x: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    if (accuracy == .fast) {
        while (i + L <= x.len) : (i += L) {
            storeVec(V, dst, i, fastSinCosVec(T, L, loadVec(V, x, i)).c);
        }
        while (i < x.len) : (i += 1) dst[i] = @cos(x[i]);
        return;
    }
    while (i + L <= x.len) : (i += L) {
        storeVec(V, dst, i, @cos(loadVec(V, x, i)));
    }
    while (i < x.len) : (i += 1) dst[i] = @cos(x[i]);
}

/// Simultaneous vectorized `sin(x)` and `cos(x)`.
pub fn sincos(comptime T: type, dst_sin: []T, dst_cos: []T, x: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst_sin.len == x.len and dst_cos.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    if (accuracy == .fast) {
        while (i + L <= x.len) : (i += L) {
            const sc = fastSinCosVec(T, L, loadVec(V, x, i));
            storeVec(V, dst_sin, i, sc.s);
            storeVec(V, dst_cos, i, sc.c);
        }
        while (i < x.len) : (i += 1) {
            dst_sin[i] = @sin(x[i]);
            dst_cos[i] = @cos(x[i]);
        }
        return;
    }
    while (i + L <= x.len) : (i += L) {
        const vx = loadVec(V, x, i);
        storeVec(V, dst_sin, i, @sin(vx));
        storeVec(V, dst_cos, i, @cos(vx));
    }
    while (i < x.len) : (i += 1) {
        dst_sin[i] = @sin(x[i]);
        dst_cos[i] = @cos(x[i]);
    }
}

/// Normalized sinc function `sin(pi * x) / (pi * x)` (`1.0` at `x == 0`).
pub inline fn sincScalar(comptime T: type, x: T) T {
    comptime std.debug.assert(types.isFloat(T));
    const eps = comptime sincSmallAngleThreshold(T);
    const px = x * @as(T, std.math.pi);
    if (@abs(x) < eps) {
        return @mulAdd(T, -(px * px), @as(T, INV_FACT_3), @as(T, 1.0));
    }
    return @sin(px) / px;
}

/// Unnormalized sinc function `sin(x) / x` (`1.0` at `x == 0`).
pub inline fn sincUnnormalizedScalar(comptime T: type, x: T) T {
    comptime std.debug.assert(types.isFloat(T));
    const eps = comptime sincSmallAngleThreshold(T);
    if (@abs(x) < eps) return @mulAdd(T, -(x * x), @as(T, INV_FACT_3), @as(T, 1.0));
    return @sin(x) / x;
}

/// Vectorized normalized `sinc(x) = sin(pi * x) / (pi * x)`.
pub fn sinc(comptime T: type, dst: []T, x: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const pi_v: V = @splat(@as(T, std.math.pi));
    const eps_v: V = @splat(comptime sincSmallAngleThreshold(T));
    const one_v: V = @splat(1.0);
    const inv_f3_v: V = @splat(@as(T, INV_FACT_3));
    var i: usize = 0;
    while (i + L <= x.len) : (i += L) {
        const vx = loadVec(V, x, i);
        const px = vx * pi_v;
        const small = @abs(vx) < eps_v;
        const safe_px = @select(T, small, one_v, px);
        const s = if (accuracy == .fast) fastSinCosVec(T, L, safe_px).s else @sin(safe_px);
        const approx = @mulAdd(V, -(px * px), inv_f3_v, one_v);
        storeVec(V, dst, i, @select(T, small, approx, s / safe_px));
    }
    while (i < x.len) : (i += 1) dst[i] = sincScalar(T, x[i]);
}

/// Vectorized unnormalized `sin(x) / x`.
pub fn sincUnnormalized(comptime T: type, dst: []T, x: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const eps_v: V = @splat(comptime sincSmallAngleThreshold(T));
    const one_v: V = @splat(1.0);
    const inv_f3_v: V = @splat(@as(T, INV_FACT_3));
    var i: usize = 0;
    while (i + L <= x.len) : (i += L) {
        const vx = loadVec(V, x, i);
        const small = @abs(vx) < eps_v;
        const safe_x = @select(T, small, one_v, vx);
        const s = if (accuracy == .fast) fastSinCosVec(T, L, safe_x).s else @sin(safe_x);
        const approx = @mulAdd(V, -(vx * vx), inv_f3_v, one_v);
        storeVec(V, dst, i, @select(T, small, approx, s / safe_x));
    }
    while (i < x.len) : (i += 1) dst[i] = sincUnnormalizedScalar(T, x[i]);
}

/// Vectorized `atan(x)`.
pub fn atan(comptime T: type, dst: []T, x: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    if (accuracy == .fast) {
        const L = comptime types.simdWidth(T);
        const V = @Vector(L, T);
        var i: usize = 0;
        while (i + L <= x.len) : (i += L) {
            storeVec(V, dst, i, fastAtanVec(T, L, loadVec(V, x, i)));
        }
        while (i < x.len) : (i += 1) {
            dst[i] = if (comptime T == f16) @floatCast(std.math.atan(@as(f32, @floatCast(x[i])))) else std.math.atan(x[i]);
        }
        return;
    }
    for (dst, x) |*d, xv| {
        d.* = if (comptime T == f16) @floatCast(std.math.atan(@as(f32, @floatCast(xv)))) else std.math.atan(xv);
    }
}

/// Vectorized `atan2(y, x)`.
pub fn atan2(comptime T: type, dst: []T, y: []const T, x: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == y.len and dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    if (accuracy == .fast) {
        const L = comptime types.simdWidth(T);
        const V = @Vector(L, T);
        var i: usize = 0;
        while (i + L <= x.len) : (i += L) {
            storeVec(V, dst, i, fastAtan2Vec(T, L, loadVec(V, y, i), loadVec(V, x, i)));
        }
        while (i < x.len) : (i += 1) {
            dst[i] = if (comptime T == f16) @floatCast(std.math.atan2(@as(f32, @floatCast(y[i])), @as(f32, @floatCast(x[i])))) else std.math.atan2(y[i], x[i]);
        }
        return;
    }
    for (dst, y, x) |*d, yv, xv| {
        d.* = if (comptime T == f16) @floatCast(std.math.atan2(@as(f32, @floatCast(yv)), @as(f32, @floatCast(xv)))) else std.math.atan2(yv, xv);
    }
}

/// Vectorized `sqrt(x)`.
pub fn sqrt(comptime T: type, dst: []T, x: []const T) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    while (i + L <= x.len) : (i += L) {
        storeVec(V, dst, i, @sqrt(loadVec(V, x, i)));
    }
    while (i < x.len) : (i += 1) dst[i] = @sqrt(x[i]);
}

/// Vectorized reciprocal square root `1 / sqrt(x)`.
/// For `.fast` on `f32`, performs Lomont bit-level seed + 3 overflow-free Newton-Raphson
/// iterations (`< 2e-7` relative error on all positive normal `f32`) with exact `1 / @sqrt(x)`
/// fallback on subnormal, zero, negative, infinite, or NaN lanes. `.exact` uses `1.0 / @sqrt(x)`.
pub fn rsqrt(comptime T: type, dst: []T, x: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const one_v: V = @splat(1.0);
    var i: usize = 0;
    if (accuracy == .fast and T == f32) {
        const VU = @Vector(L, u32);
        const magic: VU = @splat(RSQRT_F32_LOMONT_MAGIC);
        const half_v: V = @splat(RSQRT_NR_HALF);
        const three_half: V = @splat(RSQRT_NR_THREE_HALVES);
        const min_normal: V = @splat(std.math.floatMin(f32));
        const inf_v: V = @splat(std.math.inf(f32));
        const shift_one: @Vector(L, u5) = @splat(1);
        while (i + L <= x.len) : (i += L) {
            const vx = loadVec(V, x, i);
            const valid = (vx >= min_normal) & (vx < inf_v);
            const safe_x = @select(f32, valid, vx, one_v);
            const bits: VU = @bitCast(safe_x);
            var y: V = @bitCast(magic -% (bits >> shift_one));
            // Order as `0.5 * (x * y) * y` so `y * y` never overflows/underflows on extreme normals.
            inline for (0..3) |_| {
                const half_xy = half_v * (safe_x * y);
                y = y * @mulAdd(V, -half_xy, y, three_half);
            }
            if (@reduce(.And, valid)) {
                storeVec(V, dst, i, y);
            } else {
                storeVec(V, dst, i, @select(f32, valid, y, one_v / @sqrt(vx)));
            }
        }
        while (i < x.len) : (i += 1) dst[i] = 1.0 / @sqrt(x[i]);
        return;
    }
    while (i + L <= x.len) : (i += L) {
        storeVec(V, dst, i, one_v / @sqrt(loadVec(V, x, i)));
    }
    while (i < x.len) : (i += 1) dst[i] = @as(T, 1.0) / @sqrt(x[i]);
}

/// Vectorized `exp(x)` (`.exact` uses `@exp`; `.fast` uses range-reduced `exp2(x * log2(e))`).
pub fn exp(comptime T: type, dst: []T, x: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    if (accuracy == .fast and (T == f32 or T == f64)) {
        const log2e: V = @splat(@as(T, std.math.log2e));
        while (i + L <= x.len) : (i += L) {
            storeVec(V, dst, i, fastExp2Vec(T, L, loadVec(V, x, i) * log2e));
        }
        while (i < x.len) : (i += 1) dst[i] = @exp(x[i]);
        return;
    }
    while (i + L <= x.len) : (i += L) {
        storeVec(V, dst, i, @exp(loadVec(V, x, i)));
    }
    while (i < x.len) : (i += 1) dst[i] = @exp(x[i]);
}

/// Construct staged exact power-of-two scale factors `(2^k1, 2^k2)` with `k1 + k2 == k`
/// from an integer-valued float vector `k` in `[sub_min, exp_max]` via IEEE-754 magic-adder
/// conversion (zero `@intFromFloat`, zero libm calls, supports full subnormal & upper-normal range).
inline fn stagedPow2FactorsVec(comptime T: type, comptime L: usize, k: @Vector(L, T)) struct {
    p1: @Vector(L, T),
    p2: @Vector(L, T),
} {
    const V = @Vector(L, T);
    const bits = @bitSizeOf(T);
    const mant_bits = std.math.floatMantissaBits(T);
    const bias = std.math.floatExponentMax(T);
    const U = @Int(.unsigned, bits);
    const I = @Int(.signed, bits);
    const ShU = std.math.Log2Int(U);
    const ShI = std.math.Log2Int(I);
    const VU = @Vector(L, U);
    const VI = @Vector(L, I);

    const magic_scalar: T = @floatCast(1.5 * @as(comptime_float, 1 << mant_bits));
    const magic_v: V = @splat(magic_scalar);
    const magic_bits: VU = @splat(@bitCast(magic_scalar));
    const k_bits: VU = @bitCast(k + magic_v);
    const k_int: VI = @bitCast(k_bits -% magic_bits);

    const k1: VI = k_int >> @as(@Vector(L, ShI), @splat(1));
    const k2: VI = k_int - k1;
    const bias_v: VI = @splat(@as(I, bias));
    const sh_v: @Vector(L, ShU) = @splat(@as(ShU, mant_bits));

    return .{
        .p1 = @bitCast(@as(VU, @bitCast(k1 + bias_v)) << sh_v),
        .p2 = @bitCast(@as(VU, @bitCast(k2 + bias_v)) << sh_v),
    };
}

/// Fast vectorized `2^x` using `x = floor(x) + frac`, degree-5 minimax polynomial on `[0, 1]`,
/// staged power-of-two scaling covering subnormal and upper-normal output ranges, and explicit
/// `NaN` / `±inf` handling.
inline fn fastExp2Vec(comptime T: type, comptime L: usize, x: @Vector(L, T)) @Vector(L, T) {
    const V = @Vector(L, T);
    const sub_min: T = @floatFromInt(std.math.floatExponentMin(T) - std.math.floatMantissaBits(T) - 1);
    const over_max: T = @floatFromInt(std.math.floatExponentMax(T) + 1);
    const zero: V = @splat(0.0);

    const is_nan = x != x;
    const under = x < @as(V, @splat(sub_min));
    const over = x >= @as(V, @splat(over_max));
    const in_range = (!is_nan) & (!under) & (!over);
    const xc = @select(T, in_range, x, zero);

    const k = @floor(xc);
    const f = xc - k;
    const p = @mulAdd(
        V,
        f,
        @mulAdd(
            V,
            f,
            @mulAdd(
                V,
                f,
                @mulAdd(
                    V,
                    f,
                    @mulAdd(V, f, @as(V, @splat(@as(T, EXP2_POLY_C5))), @as(V, @splat(@as(T, EXP2_POLY_C4)))),
                    @as(V, @splat(@as(T, EXP2_POLY_C3))),
                ),
                @as(V, @splat(@as(T, EXP2_POLY_C2))),
            ),
            @as(V, @splat(@as(T, EXP2_POLY_C1))),
        ),
        @as(V, @splat(@as(T, EXP2_POLY_C0))),
    );
    const scale = stagedPow2FactorsVec(T, L, k);
    const out = (p * scale.p1) * scale.p2;
    const finite_or_inf = @select(T, under, zero, @select(T, over, @as(V, @splat(std.math.inf(T))), out));
    return @select(T, is_nan, x, finite_or_inf);
}

/// Vectorized `exp2(x)`.
pub fn exp2(comptime T: type, dst: []T, x: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    if (accuracy == .fast and (T == f32 or T == f64)) {
        while (i + L <= x.len) : (i += L) {
            storeVec(V, dst, i, fastExp2Vec(T, L, loadVec(V, x, i)));
        }
        while (i < x.len) : (i += 1) dst[i] = @exp2(x[i]);
        return;
    }
    while (i + L <= x.len) : (i += L) {
        storeVec(V, dst, i, @exp2(loadVec(V, x, i)));
    }
    while (i < x.len) : (i += 1) dst[i] = @exp2(x[i]);
}

/// Fast vectorized `log2(x)` for positive finite `f32` (including subnormals) via IEEE-754
/// subnormal renormalization, mantissa/exponent decomposition, and odd-power artanh series
/// on `[1, 2)` (max abs error `< 3e-5`).
inline fn fastLog2F32Vec(comptime L: usize, x: @Vector(L, f32)) @Vector(L, f32) {
    const V = @Vector(L, f32);
    const VU = @Vector(L, u32);
    const VI = @Vector(L, i32);
    const valid = (x > @as(V, @splat(0.0))) & (x < @as(V, @splat(std.math.inf(f32))));
    const safe_x = @select(f32, valid, x, @as(V, @splat(1.0)));

    // Renormalize positive subnormal lanes by 2^24 and subtract 24 from the extracted exponent.
    const is_sub = safe_x < @as(V, @splat(std.math.floatMin(f32)));
    const norm_x = @select(f32, is_sub, safe_x * @as(V, @splat(F32_SUBNORMAL_RENORM_SCALE)), safe_x);
    const exp_adj: V = @select(f32, is_sub, @as(V, @splat(@as(f32, -@as(f32, F32_SUBNORMAL_RENORM_SHIFT)))), @as(V, @splat(0.0)));

    const bits: VU = @bitCast(norm_x);
    const exp_u: VU = (bits >> @as(@Vector(L, u5), @splat(F32_MANTISSA_BITS))) & @as(VU, @splat(F32_EXPONENT_MASK));
    const exp_i: VI = @as(VI, @bitCast(exp_u)) - @as(VI, @splat(F32_EXPONENT_BIAS));
    const exp_f: V = @as(V, @floatFromInt(exp_i)) + exp_adj;
    const mant_bits: VU = (bits & @as(VU, @splat(F32_MANTISSA_MASK))) | @as(VU, @splat(F32_EXP_ZERO_BITS));
    const m: V = @bitCast(mant_bits);

    // Transform m in [1, 2) -> t = (m - 1) / (m + 1) in [0, 1/3)
    const one_v: V = @splat(1.0);
    const t = (m - one_v) / (m + one_v);
    const t2 = t * t;
    const poly = t * @mulAdd(
        V,
        t2,
        @mulAdd(
            V,
            t2,
            @mulAdd(V, t2, @as(V, @splat(@as(f32, LOG2_ARTANH_C7))), @as(V, @splat(@as(f32, LOG2_ARTANH_C5)))),
            @as(V, @splat(@as(f32, LOG2_ARTANH_C3))),
        ),
        @as(V, @splat(@as(f32, LOG2_ARTANH_C1))),
    );
    const log2_m = poly * @as(V, @splat(@as(f32, LOG2_ARTANH_SCALE)));
    return @select(f32, valid, exp_f + log2_m, @log2(x));
}

/// Vectorized natural logarithm `log(x)`.
pub fn log(comptime T: type, dst: []T, x: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    if (accuracy == .fast and T == f32) {
        const ln2_v: V = @splat(@as(f32, std.math.ln2));
        while (i + L <= x.len) : (i += L) {
            storeVec(V, dst, i, fastLog2F32Vec(L, loadVec(V, x, i)) * ln2_v);
        }
        while (i < x.len) : (i += 1) dst[i] = @log(x[i]);
        return;
    }
    while (i + L <= x.len) : (i += L) {
        storeVec(V, dst, i, @log(loadVec(V, x, i)));
    }
    while (i < x.len) : (i += 1) dst[i] = @log(x[i]);
}

/// Vectorized base-2 logarithm `log2(x)`.
pub fn log2(comptime T: type, dst: []T, x: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    if (accuracy == .fast and T == f32) {
        while (i + L <= x.len) : (i += L) {
            storeVec(V, dst, i, fastLog2F32Vec(L, loadVec(V, x, i)));
        }
        while (i < x.len) : (i += 1) dst[i] = @log2(x[i]);
        return;
    }
    while (i + L <= x.len) : (i += L) {
        storeVec(V, dst, i, @log2(loadVec(V, x, i)));
    }
    while (i < x.len) : (i += 1) dst[i] = @log2(x[i]);
}

/// Vectorized base-10 logarithm `log10(x)`.
pub fn log10(comptime T: type, dst: []T, x: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    var i: usize = 0;
    if (accuracy == .fast and T == f32) {
        const log10_2: V = @splat(@as(f32, LOG10_OF_2));
        while (i + L <= x.len) : (i += L) {
            storeVec(V, dst, i, fastLog2F32Vec(L, loadVec(V, x, i)) * log10_2);
        }
        while (i < x.len) : (i += 1) dst[i] = @log10(x[i]);
        return;
    }
    while (i + L <= x.len) : (i += L) {
        storeVec(V, dst, i, @log10(loadVec(V, x, i)));
    }
    while (i < x.len) : (i += 1) dst[i] = @log10(x[i]);
}

/// Elementwise power `dst[i] = base[i] ^ exponent[i]`.
pub fn pow(comptime T: type, dst: []T, base: []const T, exponent: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == base.len and dst.len == exponent.len);
    comptime std.debug.assert(types.isFloat(T));
    if (accuracy == .fast and T == f32) {
        const L = comptime types.simdWidth(f32);
        const V = @Vector(L, f32);
        const zero_v: V = @splat(0.0);
        const one_v: V = @splat(1.0);
        const inf_v: V = @splat(std.math.inf(f32));
        var i: usize = 0;
        while (i + L <= dst.len) : (i += L) {
            const vb = loadVec(V, base, i);
            const ve = loadVec(V, exponent, i);
            // Route IEEE special cases (base <= 0, base == 1, base == inf, exp == 0, non-finite, NaN)
            // to exact `std.math.pow` so `pow(1, +inf) == 1`, `pow(NaN, 0) == 1`, etc. match `.exact`.
            const fast_ok = (vb > zero_v) & (vb < inf_v) & (vb != one_v) & (ve != zero_v) & (@abs(ve) < inf_v);
            const safe_b = @select(f32, fast_ok, vb, @as(V, @splat(2.0)));
            const safe_e = @select(f32, fast_ok, ve, one_v);
            const fast_val = fastExp2Vec(f32, L, safe_e * fastLog2F32Vec(L, safe_b));
            if (@reduce(.And, fast_ok)) {
                storeVec(V, dst, i, fast_val);
            } else {
                const fast_arr: [L]f32 = fast_val;
                const ok_arr: [L]bool = fast_ok;
                for (0..L) |k| {
                    dst[i + k] = if (ok_arr[k]) fast_arr[k] else std.math.pow(f32, base[i + k], exponent[i + k]);
                }
            }
        }
        while (i < dst.len) : (i += 1) dst[i] = std.math.pow(f32, base[i], exponent[i]);
        return;
    }
    for (dst, base, exponent) |*d, bv, ev| {
        d.* = if (comptime T == f16) @floatCast(std.math.pow(f32, @floatCast(bv), @floatCast(ev))) else std.math.pow(T, bv, ev);
    }
}

/// Overflow- and underflow-safe SIMD `hypot(x, y) = max(|x|,|y|) * sqrt(1 + (min/max)^2)`
/// with explicit IEEE-754 `±inf`, `NaN`, and `0` handling.
inline fn fastHypotVec(comptime T: type, comptime L: usize, x: @Vector(L, T), y: @Vector(L, T)) @Vector(L, T) {
    const V = @Vector(L, T);
    const zero: V = @splat(0.0);
    const one: V = @splat(1.0);
    const inf_v: V = @splat(std.math.inf(T));
    const ax = @abs(x);
    const ay = @abs(y);
    const any_inf = (ax == inf_v) | (ay == inf_v);
    const any_nan = (x != x) | (y != y);
    const m = @select(T, ax >= ay, ax, ay);
    const n = @select(T, ax >= ay, ay, ax);
    const m_zero = m == zero;
    const special = m_zero | any_inf | any_nan;
    const safe_m = @select(T, special, one, m);
    const safe_n = @select(T, special, zero, n);
    const r = safe_n / safe_m;
    const finite_val = safe_m * @sqrt(@mulAdd(V, r, r, one));
    const non_inf = @select(T, any_nan, @as(V, @splat(std.math.nan(T))), @select(T, m_zero, zero, finite_val));
    return @select(T, any_inf, inf_v, non_inf);
}

inline fn fastHypotScalar(comptime T: type, x: T, y: T) T {
    const ax = @abs(x);
    const ay = @abs(y);
    if (std.math.isInf(ax) or std.math.isInf(ay)) return std.math.inf(T);
    if (std.math.isNan(ax) or std.math.isNan(ay)) return std.math.nan(T);
    const m = if (ax >= ay) ax else ay;
    const n = if (ax >= ay) ay else ax;
    if (m == 0) return 0;
    const r = n / m;
    return m * @sqrt(@mulAdd(T, r, r, @as(T, 1.0)));
}

/// Vectorized overflow/underflow-safe `hypot(x, y) = sqrt(x^2 + y^2)`.
pub fn hypot(comptime T: type, dst: []T, x: []const T, y: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == x.len and dst.len == y.len);
    comptime std.debug.assert(types.isFloat(T));
    if (accuracy == .fast) {
        const L = comptime types.simdWidth(T);
        const V = @Vector(L, T);
        var i: usize = 0;
        while (i + L <= x.len) : (i += L) {
            storeVec(V, dst, i, fastHypotVec(T, L, loadVec(V, x, i), loadVec(V, y, i)));
        }
        while (i < x.len) : (i += 1) dst[i] = fastHypotScalar(T, x[i], y[i]);
        return;
    }
    for (dst, x, y) |*d, xv, yv| {
        d.* = if (comptime T == f16) @floatCast(std.math.hypot(@as(f32, @floatCast(xv)), @as(f32, @floatCast(yv)))) else std.math.hypot(xv, yv);
    }
}

/// Vectorized hyperbolic tangent `tanh(x)`.
pub fn tanh(comptime T: type, dst: []T, x: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    if (accuracy == .fast) {
        const L = comptime types.simdWidth(T);
        const V = @Vector(L, T);
        var i: usize = 0;
        while (i + L <= x.len) : (i += L) {
            storeVec(V, dst, i, fastTanhVec(T, L, loadVec(V, x, i)));
        }
        while (i < x.len) : (i += 1) {
            dst[i] = if (comptime T == f16) @floatCast(std.math.tanh(@as(f32, @floatCast(x[i])))) else std.math.tanh(x[i]);
        }
        return;
    }
    for (dst, x) |*d, xv| {
        d.* = if (comptime T == f16) @floatCast(std.math.tanh(@as(f32, @floatCast(xv)))) else std.math.tanh(xv);
    }
}

/// Vectorized complex exponential `dst[i] = cos(theta[i]) + j * sin(theta[i])`.
pub fn cis(comptime T: type, dst: []Complex(T), theta: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == theta.len);
    comptime std.debug.assert(types.isFloat(T));
    comptime std.debug.assert(@sizeOf(Complex(T)) == COMPLEX_LANES * @sizeOf(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const V2 = @Vector(COMPLEX_LANES * L, T);
    const df = std.mem.bytesAsSlice(T, std.mem.sliceAsBytes(dst));
    var i: usize = 0;
    if (accuracy == .fast) {
        while (i + L <= theta.len) : (i += L) {
            const sc = fastSinCosVec(T, L, loadVec(V, theta, i));
            storeVec(V2, df, COMPLEX_LANES * i, std.simd.interlace(.{ sc.c, sc.s }));
        }
        while (i < theta.len) : (i += 1) dst[i] = Complex(T).cis(theta[i]);
        return;
    }
    while (i + L <= theta.len) : (i += L) {
        const vt = loadVec(V, theta, i);
        storeVec(V2, df, COMPLEX_LANES * i, std.simd.interlace(.{ @cos(vt), @sin(vt) }));
    }
    while (i < theta.len) : (i += 1) dst[i] = Complex(T).cis(theta[i]);
}

/// Vectorized complex exponential into planar `{ re, im }` arrays.
pub fn cisPlanar(comptime T: type, dst: PlanarComplex(T), theta: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len() == theta.len);
    sincos(T, dst.im, dst.re, theta, accuracy);
}

// =============================================================================
// Phase Wrapping & Unwrapping
// =============================================================================

/// High-precision `f64` reduction modulo `2*pi` for finite angles: uses 3-part Cody-Waite
/// reduction (~110-bit `tau`) for `|x| <= 1.05e8` and exact Payne-Hanek binary reduction
/// via `INV_TAU_FRAC_WORDS` across all larger finite `f64` inputs (up to `floatMax(f64)`).
inline fn reduceModTauF64(xd: f64) f64 {
    if (@abs(xd) <= WRAP_CW_LIMIT_F64) {
        const k = @round(xd * (1.0 / std.math.tau));
        var r = @mulAdd(f64, -k, TAU_HI_F64, xd);
        r = @mulAdd(f64, -k, TAU_MID_F64, r);
        r = @mulAdd(f64, -k, TAU_LO_F64, r);
        return r;
    }
    return payneHanekModTauF64(xd);
}

/// Exact Payne-Hanek binary range reduction modulo `2*pi` into `[-pi, pi]` for any finite
/// normal `f64` with `|xd| > WRAP_CW_LIMIT_F64`. Pure integer arithmetic, zero libc.
fn payneHanekModTauF64(xd: f64) f64 {
    const bits: u64 = @bitCast(@abs(xd));
    const exp_raw: i32 = @intCast((bits >> 52) & 0x7ff);
    const mant: u64 = (@as(u64, 1) << 52) | (bits & 0x000f_ffff_ffff_ffff);
    const lsb_exp: i32 = exp_raw - 1075;

    // Extract 192 fractional bits of `2^lsb_exp / (2*pi)` into `(w2, w1, w0)` (representing `F / 2^192`).
    var w2: u64 = undefined;
    var w1: u64 = undefined;
    var w0: u64 = undefined;
    if (lsb_exp >= 0) {
        const shift_bits: usize = @intCast(lsb_exp);
        const wi: usize = shift_bits >> 6;
        const bi: u6 = @intCast(shift_bits & 63);
        if (bi == 0) {
            w2 = INV_TAU_FRAC_WORDS[wi];
            w1 = INV_TAU_FRAC_WORDS[wi + 1];
            w0 = INV_TAU_FRAC_WORDS[wi + 2];
        } else {
            const rsh: u6 = @intCast(64 - @as(u7, bi));
            w2 = (INV_TAU_FRAC_WORDS[wi] << bi) | (INV_TAU_FRAC_WORDS[wi + 1] >> rsh);
            w1 = (INV_TAU_FRAC_WORDS[wi + 1] << bi) | (INV_TAU_FRAC_WORDS[wi + 2] >> rsh);
            w0 = (INV_TAU_FRAC_WORDS[wi + 2] << bi) | (INV_TAU_FRAC_WORDS[wi + 3] >> rsh);
        }
    } else {
        const s: u6 = @intCast(-lsb_exp);
        const lsh: u6 = @intCast(64 - @as(u7, s));
        w2 = INV_TAU_FRAC_WORDS[0] >> s;
        w1 = (INV_TAU_FRAC_WORDS[0] << lsh) | (INV_TAU_FRAC_WORDS[1] >> s);
        w0 = (INV_TAU_FRAC_WORDS[1] << lsh) | (INV_TAU_FRAC_WORDS[2] >> s);
    }

    // Bottom 192 bits of `mant * (w2*2^128 + w1*2^64 + w0)` give `(|xd| / (2*pi)) mod 1`.
    const p0: u128 = @as(u128, mant) * @as(u128, w0);
    const p1: u128 = @as(u128, mant) * @as(u128, w1) + (p0 >> 64);
    const p2: u128 = @as(u128, mant) * @as(u128, w2) + (p1 >> 64);
    var r0: u64 = @truncate(p0);
    var r1: u64 = @truncate(p1);
    var r2: u64 = @truncate(p2);

    if (r2 == 0 and r1 == 0 and r0 == 0) return 0.0;

    // Reduce fractional turns in `[0, 1)` to signed turns in `[-0.5, 0.5]`.
    var neg = xd < 0.0;
    if ((r2 >> 63) != 0) {
        const c0 = @addWithOverflow(~r0, @as(u64, 1));
        r0 = c0[0];
        const c1 = @addWithOverflow(~r1, @as(u64, c0[1]));
        r1 = c1[0];
        r2 = (~r2) +% @as(u64, c1[1]);
        neg = !neg;
    }

    const frac: f64 = if (r2 != 0)
        @as(f64, @floatFromInt((@as(u128, r2) << 64) | @as(u128, r1))) * 0x1.0p-128
    else
        @as(f64, @floatFromInt((@as(u128, r1) << 64) | @as(u128, r0))) * 0x1.0p-192;
    const signed_frac = if (neg) -frac else frac;
    return signed_frac * std.math.tau;
}

/// Wrap a single angle in radians into `[-pi, pi]`. Non-finite inputs (`±inf`, `NaN`) are returned unchanged.
pub inline fn wrapPhaseScalar(comptime T: type, x: T) T {
    comptime std.debug.assert(types.isFloat(T));
    if (!std.math.isFinite(x)) return x;
    var y = reduceModTauF64(@floatCast(x));
    if (y > std.math.pi) y -= std.math.tau;
    if (y < -std.math.pi) y += std.math.tau;
    const pi_t: T = std.math.pi;
    return std.math.clamp(@as(T, @floatCast(y)), -pi_t, pi_t);
}

/// Wrap a single angle in radians into `[0, 2*pi)`. Non-finite inputs (`±inf`, `NaN`) are returned unchanged.
pub inline fn wrapPhase2PiScalar(comptime T: type, x: T) T {
    comptime std.debug.assert(types.isFloat(T));
    if (!std.math.isFinite(x)) return x;
    var y = reduceModTauF64(@floatCast(x));
    if (y < 0.0) y += std.math.tau;
    if (y >= std.math.tau) y -= std.math.tau;
    if (y < 0.0 or y >= std.math.tau) y = 0.0;
    const res: T = @floatCast(y);
    const tau_t: T = std.math.tau;
    if (res < 0.0 or res >= tau_t) return 0.0;
    return if (res == 0.0) 0.0 else res;
}

/// Vectorized phase wrap into `[-pi, pi]`. Matches `wrapPhaseScalar` across finite and non-finite inputs.
pub fn wrapPhase(comptime T: type, dst: []T, x: []const T) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const V64 = @Vector(L, f64);
    const inv_tau: V64 = @splat(1.0 / std.math.tau);
    const tau_hi: V64 = @splat(TAU_HI_F64);
    const tau_mid: V64 = @splat(TAU_MID_F64);
    const tau_lo: V64 = @splat(TAU_LO_F64);
    const tau64: V64 = @splat(std.math.tau);
    const pi64: V64 = @splat(std.math.pi);
    const neg_pi64: V64 = @splat(-std.math.pi);
    const zero64: V64 = @splat(0.0);
    const limit64: V64 = @splat(WRAP_CW_LIMIT_F64);
    const pi_t: V = @splat(@as(T, std.math.pi));
    const neg_pi_t: V = @splat(@as(T, -std.math.pi));
    var i: usize = 0;
    while (i + L <= x.len) : (i += L) {
        const vx = loadVec(V, x, i);
        const vxd: V64 = if (comptime T == f64) vx else @floatCast(vx);
        const in_range = @abs(vxd) <= limit64;
        const safe_x = @select(f64, in_range, vxd, zero64);
        const k = @round(safe_x * inv_tau);
        var y = @mulAdd(V64, -k, tau_hi, safe_x);
        y = @mulAdd(V64, -k, tau_mid, y);
        y = @mulAdd(V64, -k, tau_lo, y);
        y = @select(f64, y > pi64, y - tau64, y);
        y = @select(f64, y < neg_pi64, y + tau64, y);
        const yt: V = if (comptime T == f64) y else @floatCast(y);
        const clamped = @max(neg_pi_t, @min(pi_t, yt));
        if (@reduce(.And, in_range)) {
            storeVec(V, dst, i, clamped);
        } else {
            const ok_arr: [L]bool = in_range;
            const out_arr: [L]T = clamped;
            for (0..L) |j| {
                dst[i + j] = if (ok_arr[j]) out_arr[j] else wrapPhaseScalar(T, x[i + j]);
            }
        }
    }
    while (i < x.len) : (i += 1) dst[i] = wrapPhaseScalar(T, x[i]);
}

/// Vectorized phase wrap into `[0, 2*pi)`. Matches `wrapPhase2PiScalar` across finite and non-finite inputs.
pub fn wrapPhase2Pi(comptime T: type, dst: []T, x: []const T) void {
    std.debug.assert(dst.len == x.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const V64 = @Vector(L, f64);
    const inv_tau: V64 = @splat(1.0 / std.math.tau);
    const tau_hi: V64 = @splat(TAU_HI_F64);
    const tau_mid: V64 = @splat(TAU_MID_F64);
    const tau_lo: V64 = @splat(TAU_LO_F64);
    const tau64: V64 = @splat(std.math.tau);
    const zero64: V64 = @splat(0.0);
    const limit64: V64 = @splat(WRAP_CW_LIMIT_F64);
    const zero_t: V = @splat(0.0);
    const tau_t: V = @splat(@as(T, std.math.tau));
    var i: usize = 0;
    while (i + L <= x.len) : (i += L) {
        const vx = loadVec(V, x, i);
        const vxd: V64 = if (comptime T == f64) vx else @floatCast(vx);
        const in_range = @abs(vxd) <= limit64;
        const safe_x = @select(f64, in_range, vxd, zero64);
        const k = @round(safe_x * inv_tau);
        var y = @mulAdd(V64, -k, tau_hi, safe_x);
        y = @mulAdd(V64, -k, tau_mid, y);
        y = @mulAdd(V64, -k, tau_lo, y);
        y = @select(f64, y < zero64, y + tau64, y);
        y = @select(f64, y >= tau64, y - tau64, y);
        const yt: V = if (comptime T == f64) y else @floatCast(y);
        const wrapped = @select(T, (yt <= zero_t) | (yt >= tau_t), zero_t, yt);
        if (@reduce(.And, in_range)) {
            storeVec(V, dst, i, wrapped);
        } else {
            const ok_arr: [L]bool = in_range;
            const out_arr: [L]T = wrapped;
            for (0..L) |j| {
                dst[i + j] = if (ok_arr[j]) out_arr[j] else wrapPhase2PiScalar(T, x[i + j]);
            }
        }
    }
    while (i < x.len) : (i += 1) dst[i] = wrapPhase2PiScalar(T, x[i]);
}

/// Streaming stateful phase unwrapper removing `2*pi` discontinuities (safe across arbitrary chunks).
///
/// ```zig
/// const dsp = libexact.dsp;
/// var u = dsp.math.PhaseUnwrapper(f32).init();
/// const wrapped = [_]f32{ 2.5, -2.8, -1.8 };
/// var unwrapped: [3]f32 = undefined;
/// u.process(&unwrapped, &wrapped);
/// try std.testing.expect(unwrapped[1] > unwrapped[0]);
/// ```
pub fn PhaseUnwrapper(comptime T: type) type {
    comptime std.debug.assert(types.isFloat(T));
    return struct {
        const Self = @This();

        initialized: bool = false,
        prev_raw: T = 0,
        offset: f64 = 0,

        pub fn init() Self {
            return .{};
        }

        pub fn reset(self: *Self) void {
            self.* = .{};
        }

        pub fn step(self: *Self, phase: T) T {
            if (!self.initialized) {
                self.initialized = true;
                self.prev_raw = phase;
                self.offset = 0;
                return phase;
            }
            const diff: f64 = @as(f64, @floatCast(phase)) - @as(f64, @floatCast(self.prev_raw));
            const wrapped = wrapPhaseScalar(f64, diff);
            self.offset += wrapped - diff;
            self.prev_raw = phase;
            return @floatCast(@as(f64, @floatCast(phase)) + self.offset);
        }

        pub fn process(self: *Self, dst: []T, src: []const T) void {
            std.debug.assert(dst.len == src.len);
            for (dst, src) |*d, s| d.* = self.step(s);
        }
    };
}

/// Stateless phase unwrapping `dst[i] = unwrap(src[i])` (safe in-place).
pub fn unwrapPhase(comptime T: type, dst: []T, src: []const T) void {
    std.debug.assert(dst.len == src.len);
    var u = PhaseUnwrapper(T).init();
    u.process(dst, src);
}

// =============================================================================
// Linear Power / Amplitude <-> dB Conversions
// =============================================================================

/// Scalar linear power to dB: `10 * log10(max(p, min_power))`, propagating `NaN`.
pub inline fn powerToDbScalar(comptime T: type, p: T, min_power: T) T {
    comptime std.debug.assert(types.isFloat(T));
    if (std.math.isNan(p) or std.math.isNan(min_power)) return std.math.nan(T);
    const clamped: T = if (p < min_power) min_power else p;
    return @as(T, DB_POWER_SCALE) * @log10(clamped);
}

/// Scalar dB to linear power: `10^(db / 10)`.
pub inline fn dbToPowerScalar(comptime T: type, db: T) T {
    comptime std.debug.assert(types.isFloat(T));
    return @exp2(db * @as(T, DB_POWER_TO_EXP2));
}

/// Scalar linear amplitude to dB: `20 * log10(max(a, min_amp))`, propagating `NaN`.
pub inline fn ampToDbScalar(comptime T: type, a: T, min_amp: T) T {
    comptime std.debug.assert(types.isFloat(T));
    if (std.math.isNan(a) or std.math.isNan(min_amp)) return std.math.nan(T);
    const clamped: T = if (a < min_amp) min_amp else a;
    return @as(T, DB_AMP_SCALE) * @log10(clamped);
}

/// Scalar dB to linear amplitude: `10^(db / 20)`.
pub inline fn dbToAmpScalar(comptime T: type, db: T) T {
    comptime std.debug.assert(types.isFloat(T));
    return @exp2(db * @as(T, DB_AMP_TO_EXP2));
}

/// Vectorized linear power to dB: `dst[i] = 10 * log10(max(p[i], min_power))`, propagating `NaN`.
///
/// ```zig
/// const p = [_]f32{ 1.0, 10.0, 100.0 };
/// var db: [3]f32 = undefined;
/// libexact.dsp.math.powerToDb(f32, &db, &p, 1e-12, .exact);
/// try std.testing.expectApproxEqAbs(@as(f32, 0.0), db[0], 1e-5);
/// try std.testing.expectApproxEqAbs(@as(f32, 10.0), db[1], 1e-5);
/// try std.testing.expectApproxEqAbs(@as(f32, 20.0), db[2], 1e-5);
/// ```
pub fn powerToDb(comptime T: type, dst: []T, p: []const T, min_power: T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == p.len);
    comptime std.debug.assert(types.isFloat(T));
    if (std.math.isNan(min_power)) {
        @memset(dst, std.math.nan(T));
        return;
    }
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const floor_v: V = @splat(min_power);
    var i: usize = 0;
    if (accuracy == .fast and T == f32) {
        const k: V = @splat(@as(f32, LOG2_TO_DB_POWER));
        while (i + L <= p.len) : (i += L) {
            const vp = loadVec(V, p, i);
            const clamped = @select(T, vp < floor_v, floor_v, vp);
            storeVec(V, dst, i, fastLog2F32Vec(L, clamped) * k);
        }
        while (i < p.len) : (i += 1) dst[i] = powerToDbScalar(T, p[i], min_power);
        return;
    }
    const db_scale: V = @splat(@as(T, DB_POWER_SCALE));
    while (i + L <= p.len) : (i += L) {
        const vp = loadVec(V, p, i);
        const clamped = @select(T, vp < floor_v, floor_v, vp);
        storeVec(V, dst, i, db_scale * @log10(clamped));
    }
    while (i < p.len) : (i += 1) dst[i] = powerToDbScalar(T, p[i], min_power);
}

/// Vectorized dB to linear power: `dst[i] = 10^(db[i] / 10)`.
pub fn dbToPower(comptime T: type, dst: []T, db: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == db.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const factor: V = @splat(@as(T, DB_POWER_TO_EXP2));
    var i: usize = 0;
    if (accuracy == .fast and (T == f32 or T == f64)) {
        while (i + L <= db.len) : (i += L) {
            storeVec(V, dst, i, fastExp2Vec(T, L, loadVec(V, db, i) * factor));
        }
        while (i < db.len) : (i += 1) dst[i] = dbToPowerScalar(T, db[i]);
        return;
    }
    while (i + L <= db.len) : (i += L) {
        storeVec(V, dst, i, @exp2(loadVec(V, db, i) * factor));
    }
    while (i < db.len) : (i += 1) dst[i] = dbToPowerScalar(T, db[i]);
}

/// Vectorized linear amplitude to dB: `dst[i] = 20 * log10(max(a[i], min_amp))`, propagating `NaN`.
pub fn ampToDb(comptime T: type, dst: []T, a: []const T, min_amp: T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == a.len);
    comptime std.debug.assert(types.isFloat(T));
    if (std.math.isNan(min_amp)) {
        @memset(dst, std.math.nan(T));
        return;
    }
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const floor_v: V = @splat(min_amp);
    var i: usize = 0;
    if (accuracy == .fast and T == f32) {
        const k: V = @splat(@as(f32, LOG2_TO_DB_AMP));
        while (i + L <= a.len) : (i += L) {
            const va = loadVec(V, a, i);
            const clamped = @select(T, va < floor_v, floor_v, va);
            storeVec(V, dst, i, fastLog2F32Vec(L, clamped) * k);
        }
        while (i < a.len) : (i += 1) dst[i] = ampToDbScalar(T, a[i], min_amp);
        return;
    }
    const db_scale: V = @splat(@as(T, DB_AMP_SCALE));
    while (i + L <= a.len) : (i += L) {
        const va = loadVec(V, a, i);
        const clamped = @select(T, va < floor_v, floor_v, va);
        storeVec(V, dst, i, db_scale * @log10(clamped));
    }
    while (i < a.len) : (i += 1) dst[i] = ampToDbScalar(T, a[i], min_amp);
}

/// Vectorized dB to linear amplitude: `dst[i] = 10^(db[i] / 20)`.
pub fn dbToAmp(comptime T: type, dst: []T, db: []const T, accuracy: Accuracy) void {
    std.debug.assert(dst.len == db.len);
    comptime std.debug.assert(types.isFloat(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const factor: V = @splat(@as(T, DB_AMP_TO_EXP2));
    var i: usize = 0;
    if (accuracy == .fast and (T == f32 or T == f64)) {
        while (i + L <= db.len) : (i += L) {
            storeVec(V, dst, i, fastExp2Vec(T, L, loadVec(V, db, i) * factor));
        }
        while (i < db.len) : (i += 1) dst[i] = dbToAmpScalar(T, db[i]);
        return;
    }
    while (i + L <= db.len) : (i += L) {
        storeVec(V, dst, i, @exp2(loadVec(V, db, i) * factor));
    }
    while (i < db.len) : (i += 1) dst[i] = dbToAmpScalar(T, db[i]);
}

test "math: exact and bounded-error fast transcendentals, cis, phase unwrap, dB" {
    var x: [33]f32 = undefined;
    var y: [33]f32 = undefined;
    var s_ex: [33]f32 = undefined;
    var c_ex: [33]f32 = undefined;
    var s_fa: [33]f32 = undefined;
    var c_fa: [33]f32 = undefined;
    for (0..33) |i| {
        const fi: f32 = @floatFromInt(i);
        x[i] = (fi - 16.0) * 0.45;
        y[i] = (fi - 11.0) * 0.35;
    }

    sincos(f32, &s_ex, &c_ex, &x, .exact);
    sincos(f32, &s_fa, &c_fa, &x, .fast);
    for (0..33) |i| {
        try std.testing.expectApproxEqAbs(s_ex[i], s_fa[i], 2e-5);
        try std.testing.expectApproxEqAbs(c_ex[i], c_fa[i], 2e-5);
    }

    var at_ex: [33]f32 = undefined;
    var at_fa: [33]f32 = undefined;
    atan2(f32, &at_ex, &y, &x, .exact);
    atan2(f32, &at_fa, &y, &x, .fast);
    for (0..33) |i| {
        const diff = @abs(wrapPhaseScalar(f32, at_ex[i] - at_fa[i]));
        try std.testing.expect(diff < 5e-4);
    }

    var th_ex: [33]f32 = undefined;
    var th_fa: [33]f32 = undefined;
    tanh(f32, &th_ex, &x, .exact);
    tanh(f32, &th_fa, &x, .fast);
    for (0..33) |i| try std.testing.expectApproxEqAbs(th_ex[i], th_fa[i], 5e-5);

    var pos: [17]f32 = undefined;
    var l_ex: [17]f32 = undefined;
    var l_fa: [17]f32 = undefined;
    var e_ex: [17]f32 = undefined;
    var e_fa: [17]f32 = undefined;
    var r_ex: [17]f32 = undefined;
    var r_fa: [17]f32 = undefined;
    for (0..17) |i| pos[i] = 0.05 + @as(f32, @floatFromInt(i)) * 0.75;
    log2(f32, &l_ex, &pos, .exact);
    log2(f32, &l_fa, &pos, .fast);
    exp(f32, &e_ex, &pos, .exact);
    exp(f32, &e_fa, &pos, .fast);
    rsqrt(f32, &r_ex, &pos, .exact);
    rsqrt(f32, &r_fa, &pos, .fast);
    for (0..17) |i| {
        try std.testing.expectApproxEqAbs(l_ex[i], l_fa[i], 2e-4);
        try std.testing.expectApproxEqRel(e_ex[i], e_fa[i], 2e-4);
        try std.testing.expectApproxEqRel(r_ex[i], r_fa[i], 2e-5);
    }

    // Power <-> dB round-trip
    var db_buf: [17]f32 = undefined;
    var rt_buf: [17]f32 = undefined;
    powerToDb(f32, &db_buf, &pos, 1e-12, .exact);
    dbToPower(f32, &rt_buf, &db_buf, .exact);
    for (0..17) |i| try std.testing.expectApproxEqRel(pos[i], rt_buf[i], 1e-5);

    // Phase wrapping & unwrapping round-trip across > 4*pi ramp
    var ramp: [40]f32 = undefined;
    var wrapped: [40]f32 = undefined;
    var unwrapped: [40]f32 = undefined;
    for (0..40) |i| ramp[i] = @as(f32, @floatFromInt(i)) * 0.4 - 2.0;
    wrapPhase(f32, &wrapped, &ramp);
    unwrapPhase(f32, &unwrapped, &wrapped);
    const base_shift = unwrapped[0] - ramp[0];
    for (0..40) |i| try std.testing.expectApproxEqAbs(ramp[i] + base_shift, unwrapped[i], 1e-4);

    // cis matches cos + j*sin
    var cbuf: [33]types.Cf32 = undefined;
    cis(f32, &cbuf, &x, .exact);
    for (0..33) |i| {
        try std.testing.expectApproxEqAbs(c_ex[i], cbuf[i].re, 1e-6);
        try std.testing.expectApproxEqAbs(s_ex[i], cbuf[i].im, 1e-6);
    }

    // sinc(0) == 1, sinc(1) == 0
    var sc_in = [_]f32{ 0.0, 0.5, 1.0, -1.0, 2.0 };
    var sc_out: [5]f32 = undefined;
    sinc(f32, &sc_out, &sc_in, .exact);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sc_out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0 / std.math.pi), sc_out[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), sc_out[2], 1e-6);
}

test "math: SIMD & scalar tail edge cases (subnormals, NaN/Inf, signed zero, large trig, phase wrap)" {
    const L = comptime types.simdWidth(f32);
    var in_x: [L + 1]f32 = undefined;
    var in_y: [L + 1]f32 = undefined;
    var out_f: [L + 1]f32 = undefined;
    var out_e: [L + 1]f32 = undefined;

    // 1. fastExp2Vec subnormals, upper normals, NaN, +-inf, and derived tanh/pow
    @memset(&in_x, -127.0);
    exp2(f32, &out_f, &in_x, .fast);
    exp2(f32, &out_e, &in_x, .exact);
    for (out_f, out_e) |a, b| try std.testing.expectApproxEqRel(b, a, 1e-5);

    @memset(&in_x, 127.5);
    exp2(f32, &out_f, &in_x, .fast);
    exp2(f32, &out_e, &in_x, .exact);
    for (out_f, out_e) |a, b| {
        try std.testing.expect(std.math.isFinite(a));
        try std.testing.expectApproxEqRel(b, a, 1e-5);
    }

    @memset(&in_x, std.math.nan(f32));
    exp2(f32, &out_f, &in_x, .fast);
    for (out_f) |a| try std.testing.expect(std.math.isNan(a));
    tanh(f32, &out_f, &in_x, .fast);
    for (out_f) |a| try std.testing.expect(std.math.isNan(a));

    @memset(&in_x, 1.0);
    @memset(&in_y, std.math.inf(f32));
    pow(f32, &out_f, &in_x, &in_y, .fast);
    for (out_f) |a| try std.testing.expectEqual(@as(f32, 1.0), a);

    // f64 exp2 subnormal and upper normal
    const L64 = comptime types.simdWidth(f64);
    var d_in: [L64 + 1]f64 = @splat(-1025.0);
    var d_f: [L64 + 1]f64 = undefined;
    var d_e: [L64 + 1]f64 = undefined;
    exp2(f64, &d_f, &d_in, .fast);
    exp2(f64, &d_e, &d_in, .exact);
    for (d_f, d_e) |a, b| try std.testing.expectApproxEqRel(b, a, 1e-5);
    @memset(&d_in, 1023.5);
    exp2(f64, &d_f, &d_in, .fast);
    exp2(f64, &d_e, &d_in, .exact);
    for (d_f, d_e) |a, b| try std.testing.expectApproxEqRel(b, a, 1e-5);

    // 2. fastLog2F32Vec subnormal renormalization
    @memset(&in_x, std.math.floatTrueMin(f32));
    log2(f32, &out_f, &in_x, .fast);
    for (out_f) |a| try std.testing.expectApproxEqAbs(@as(f32, -149.0), a, 1e-4);

    // 3. fastSinCosVec accuracy on [-100, 100], 1e6, and 1e30
    for ([_]f32{ 1e6, 1e30 }) |big| {
        @memset(&in_x, big);
        sin(f32, &out_f, &in_x, .fast);
        sin(f32, &out_e, &in_x, .exact);
        for (out_f, out_e) |a, b| try std.testing.expectApproxEqAbs(b, a, 1e-6);
    }
    var sw_x: [L]f32 = undefined;
    var sw_y: [L]f32 = undefined;
    var max_sin_err: f32 = 0.0;
    var max_rsqrt_err: f32 = 0.0;
    var step_idx: usize = 0;
    while (step_idx < 4096) : (step_idx += L) {
        for (0..L) |j| sw_x[j] = -100.0 + 200.0 * @as(f32, @floatFromInt(step_idx + j)) / 4095.0;
        sin(f32, &sw_y, &sw_x, .fast);
        for (sw_x, sw_y) |vx, vy| max_sin_err = @max(max_sin_err, @abs(vy - @sin(vx)));

        for (0..L) |j| sw_x[j] = 0.5 + 1.5 * @as(f32, @floatFromInt(step_idx + j)) / 4095.0;
        rsqrt(f32, &sw_y, &sw_x, .fast);
        for (sw_x, sw_y) |vx, vy| {
            const ref = 1.0 / @sqrt(vx);
            max_rsqrt_err = @max(max_rsqrt_err, @abs((vy - ref) / ref));
        }
    }
    try std.testing.expect(max_sin_err < 1e-6);
    try std.testing.expect(max_rsqrt_err < 1e-6);

    // 4. rsqrt on subnormal f32
    @memset(&in_x, std.math.floatTrueMin(f32));
    rsqrt(f32, &out_f, &in_x, .fast);
    rsqrt(f32, &out_e, &in_x, .exact);
    for (out_f, out_e) |a, b| try std.testing.expectApproxEqRel(b, a, 1e-6);

    // 5. fastAtanVec / fastAtan2Vec / fastTanhVec signed zero, NaN, inf
    @memset(&in_x, -0.0);
    atan(f32, &out_f, &in_x, .fast);
    for (out_f) |a| try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, -0.0))), @as(u32, @bitCast(a)));
    tanh(f32, &out_f, &in_x, .fast);
    for (out_f) |a| try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, -0.0))), @as(u32, @bitCast(a)));

    @memset(&in_x, -0.0);
    @memset(&in_y, 0.0);
    atan2(f32, &out_f, &in_y, &in_x, .fast);
    for (out_f) |a| try std.testing.expectApproxEqAbs(@as(f32, std.math.pi), a, 1e-6);
    @memset(&in_y, -0.0);
    atan2(f32, &out_f, &in_y, &in_x, .fast);
    for (out_f) |a| try std.testing.expectApproxEqAbs(@as(f32, -std.math.pi), a, 1e-6);
    @memset(&in_x, 0.0);
    @memset(&in_y, std.math.nan(f32));
    atan2(f32, &out_f, &in_y, &in_x, .fast);
    for (out_f) |a| try std.testing.expect(std.math.isNan(a));
    @memset(&in_x, std.math.inf(f32));
    @memset(&in_y, std.math.inf(f32));
    atan2(f32, &out_f, &in_y, &in_x, .fast);
    for (out_f) |a| try std.testing.expectApproxEqAbs(@as(f32, QUARTER_PI), a, 1e-6);

    // 6. hypot overflow & underflow safety + IEEE inf/NaN
    @memset(&in_x, 1e38);
    @memset(&in_y, 1e38);
    hypot(f32, &out_f, &in_x, &in_y, .fast);
    hypot(f32, &out_e, &in_x, &in_y, .exact);
    for (out_f, out_e) |a, b| try std.testing.expectApproxEqRel(b, a, 1e-6);
    @memset(&in_x, 1e-30);
    @memset(&in_y, 1e-30);
    hypot(f32, &out_f, &in_x, &in_y, .fast);
    hypot(f32, &out_e, &in_x, &in_y, .exact);
    for (out_f, out_e) |a, b| try std.testing.expectApproxEqRel(b, a, 1e-6);
    @memset(&in_x, std.math.inf(f32));
    @memset(&in_y, std.math.nan(f32));
    hypot(f32, &out_f, &in_x, &in_y, .fast);
    for (out_f) |a| try std.testing.expect(std.math.isInf(a) and a > 0);

    // 7. wrapPhase & wrapPhase2Pi stay in documented intervals & agree on +-inf/NaN
    @memset(&in_x, -100000112.0);
    wrapPhase(f32, &out_f, &in_x);
    wrapPhase2Pi(f32, &out_e, &in_x);
    for (out_f) |a| {
        try std.testing.expect(@abs(a) <= std.math.pi);
        try std.testing.expectApproxEqAbs(@as(f32, -0.8453596), a, 1e-5);
    }
    for (out_e) |a| {
        try std.testing.expect(a >= 0.0 and a < std.math.tau);
        try std.testing.expectApproxEqAbs(@as(f32, 5.4378257), a, 1e-5);
    }
    @memset(&in_x, std.math.inf(f32));
    wrapPhase(f32, &out_f, &in_x);
    for (out_f) |a| try std.testing.expect(std.math.isInf(a) and a > 0);
    wrapPhase2Pi(f32, &out_e, &in_x);
    for (out_e) |a| try std.testing.expect(std.math.isInf(a) and a > 0);

    // 8. Payne-Hanek exact phase wrapping for huge angles (1e16, 1e20, 1e100, floatMax)
    const tau128: f128 = @as(f128, std.math.tau);
    const pi128: f128 = @as(f128, std.math.pi);
    for ([_]f64{ 1.0501e8, -1.0501e8, 1e16, -1e16, 1e20, -1e20 }) |v| {
        const w = wrapPhaseScalar(f64, v);
        const w2 = wrapPhase2PiScalar(f64, v);
        const rem: f128 = @rem(@as(f128, v), tau128);
        var ref: f128 = rem;
        if (ref > pi128) ref -= tau128;
        if (ref < -pi128) ref += tau128;
        try std.testing.expectApproxEqAbs(@as(f64, @floatCast(ref)), w, 1e-13);
        var ref2: f128 = rem;
        if (ref2 < 0) ref2 += tau128;
        try std.testing.expectApproxEqAbs(@as(f64, @floatCast(ref2)), w2, 1e-13);
    }
    // High-exponent exact values verified against arbitrary-precision reference:
    // 1e100 mod 2*pi == -0.39048584319212559, floatMax(f64) mod 2*pi == 3.1366306784390061
    try std.testing.expectApproxEqAbs(@as(f64, -0.39048584319212559), wrapPhaseScalar(f64, 1e100), 1e-13);
    try std.testing.expectApproxEqAbs(@as(f64, 0.39048584319212559), wrapPhaseScalar(f64, -1e100), 1e-13);
    try std.testing.expectApproxEqAbs(@as(f64, 3.1366306784390061), wrapPhaseScalar(f64, std.math.floatMax(f64)), 1e-13);

    // Vector wrapPhase / wrapPhase2Pi agree with scalar on huge angles
    const big_angles = [_]f64{ 1e16, 1e20, 1e100, -1e100, std.math.floatMax(f64) };
    var w_vec: [big_angles.len]f64 = undefined;
    var w2_vec: [big_angles.len]f64 = undefined;
    wrapPhase(f64, &w_vec, &big_angles);
    wrapPhase2Pi(f64, &w2_vec, &big_angles);
    for (big_angles, w_vec, w2_vec) |v, a, b| {
        try std.testing.expectEqual(wrapPhaseScalar(f64, v), a);
        try std.testing.expectEqual(wrapPhase2PiScalar(f64, v), b);
    }

    // 9. fastSinCosVec preserves signed zero (-0.0) in SIMD lanes matching scalar tail
    @memset(&in_x, -0.0);
    sincos(f32, &out_f, &out_e, &in_x, .fast);
    const neg_zero_bits: u32 = @bitCast(@as(f32, -0.0));
    for (out_f, out_e) |sv, cv| {
        try std.testing.expectEqual(neg_zero_bits, @as(u32, @bitCast(sv)));
        try std.testing.expectEqual(@as(f32, 1.0), cv);
    }

    // 10. powerToDb / ampToDb propagate NaN across scalar, exact SIMD, and fast SIMD
    const nan32 = std.math.nan(f32);
    try std.testing.expect(std.math.isNan(powerToDbScalar(f32, nan32, 1e-12)));
    try std.testing.expect(std.math.isNan(ampToDbScalar(f32, nan32, 1e-12)));
    @memset(&in_x, nan32);
    in_x[0] = 100.0;
    powerToDb(f32, &out_f, &in_x, 1e-12, .fast);
    powerToDb(f32, &out_e, &in_x, 1e-12, .exact);
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), out_f[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), out_e[0], 1e-5);
    for (1..in_x.len) |j| {
        try std.testing.expect(std.math.isNan(out_f[j]));
        try std.testing.expect(std.math.isNan(out_e[j]));
    }
    ampToDb(f32, &out_f, &in_x, 1e-12, .fast);
    ampToDb(f32, &out_e, &in_x, 1e-12, .exact);
    try std.testing.expectApproxEqAbs(@as(f32, 40.0), out_f[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 40.0), out_e[0], 1e-5);
    for (1..in_x.len) |j| {
        try std.testing.expect(std.math.isNan(out_f[j]));
        try std.testing.expect(std.math.isNan(out_e[j]));
    }
}
