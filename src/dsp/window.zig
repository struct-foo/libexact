//! Window Functions, Bessel Functions, and FIR Coefficient Design (`libexact.dsp.window`).
//!
//! Freestanding, zero-allocation coefficient generators writing directly into
//! caller-provided slices:
//! - Windows (symmetric or periodic): Hann, Hamming, Blackman, Blackman-Harris,
//!   Kaiser, Gaussian, Tukey, Flat-Top, Dolph-Chebyshev
//! - Pulse shaping: Raised Cosine (RC), Root-Raised Cosine (RRC)
//! - Bessel functions: `besselI0`, `besselI1`, `besselJ0`
//! - Windowed-sinc FIR design (lowpass, highpass, bandpass, bandstop) + Kaiser order estimator
//! - Hilbert transformer FIR design
//! - Fractional-delay coefficient generation (windowed-sinc and Lagrange)
//!
//! Example:
//! ```zig
//! const win = libexact.dsp.window;
//! const beta = win.kaiserBeta(60.0);
//! const taps_len = win.kaiserOrder(60.0, 0.08);
//! try std.testing.expect((taps_len & 1) == 1);
//!
//! var lpf: [33]f64 = undefined;
//! win.designLowpass(f64, &lpf, 0.2, .kaiser, beta);
//! var dc: f64 = 0.0;
//! for (lpf) |h| dc += h;
//! try std.testing.expectApproxEqAbs(@as(f64, 1.0), dc, 1e-12);
//! ```

const std = @import("std");
const types = @import("types.zig");
const dmath = @import("math.zig");

// =============================================================================
// Mathematical Constants & Literature Window / Filter Coefficients
// =============================================================================

/// Crossover `|x|` between power series and Hankel asymptotic expansion for `I0` / `I1`.
const BESSEL_MODIFIED_ASYMPTOTIC_THRESHOLD: f64 = 25.0;
const BESSEL_MODIFIED_POWER_MAX_TERMS: usize = 80;
const BESSEL_MODIFIED_ASYMP_MAX_TERMS: usize = 20;
const BESSEL_POWER_REL_TOL: f64 = 1e-16;
const BESSEL_ASYMP_REL_TOL: f64 = 1e-15;
/// Above `|x| = 720`, `I0(x)` and `I1(x)` strictly exceed `maxFloat(f64)` (`~1.797e308`).
const BESSEL_MODIFIED_OVERFLOW_THRESHOLD: f64 = 720.0;

/// Crossover `|x|` between double-double power series and Hankel asymptotic expansion for `J0`
/// (Abramowitz & Stegun §9.2.5, §9.2.9).
const BESSEL_J0_ASYMPTOTIC_THRESHOLD: f64 = 20.0;
const BESSEL_J0_POWER_MAX_TERMS: usize = 70;
const BESSEL_J0_DD_REL_TOL: f64 = 1e-18;

/// Quarter-pi constant `pi / 4` (used in raised-cosine singularity limit).
const HANKEL_J0_PHASE_OFFSET: f64 = std.math.pi / 4.0;

/// Number of even/odd terms retained in Hankel's asymptotic series `P0(x)` and `Q0(x)`
/// in powers of `u = 1 / (8 * x)` (Abramowitz & Stegun §9.2.9, `< 1e-15` abs error for `|x| > 20`).
const HANKEL_J0_TERMS: usize = 12;

/// Exact rational Hankel `P0(x)` series coefficients in `u^2 = (1 / (8 * x))^2`
/// from Abramowitz & Stegun §9.2.9 (`mu = 4 * nu^2 = 0`):
/// `P_k = (-1)^k * prod_{j=1}^{2k} (2*j - 1)^2 / (2*k)!`
/// (`1, -9/2, +3675/8, -2401245/16, +13043905875/128, -30241281245175/256`).
const HANKEL_J0_P: [HANKEL_J0_TERMS]f64 = blk: {
    var p: [HANKEL_J0_TERMS]f64 = undefined;
    var a: f64 = 1.0;
    p[0] = 1.0;
    for (1..HANKEL_J0_TERMS) |k| {
        const m1: f64 = @floatFromInt(2 * k - 1);
        const m2: f64 = @floatFromInt(2 * k);
        a *= ((2.0 * m1 - 1.0) * (2.0 * m1 - 1.0)) / m1;
        a *= ((2.0 * m2 - 1.0) * (2.0 * m2 - 1.0)) / m2;
        p[k] = if ((k & 1) == 1) -a else a;
    }
    break :blk p;
};

/// Exact rational Hankel `Q0(x) / u` series coefficients in `u^2 = (1 / (8 * x))^2`
/// from Abramowitz & Stegun §9.2.9 (`mu = 4 * nu^2 = 0`):
/// `Q_k = (-1)^(k+1) * prod_{j=1}^{2k+1} (2*j - 1)^2 / (2*k + 1)!`
/// (`-1, +75/2, -59535/8, +57972915/16, -418854310875/128, +1212400457192925/256`).
const HANKEL_J0_Q: [HANKEL_J0_TERMS]f64 = blk: {
    var q: [HANKEL_J0_TERMS]f64 = undefined;
    var a: f64 = 1.0; // a_1 = 1^2 / 1!
    q[0] = -a;
    for (1..HANKEL_J0_TERMS) |k| {
        const m1: f64 = @floatFromInt(2 * k);
        const m2: f64 = @floatFromInt(2 * k + 1);
        a *= ((2.0 * m1 - 1.0) * (2.0 * m1 - 1.0)) / m1;
        a *= ((2.0 * m2 - 1.0) * (2.0 * m2 - 1.0)) / m2;
        q[k] = if ((k & 1) == 0) -a else a;
    }
    break :blk q;
};

/// Raised-cosine Hann window coefficients `w[n] = a0 - a1 * cos(2*pi*n/D)` (von Hann).
pub const HANN_COEFFS: [2]f64 = .{ 0.5, 0.5 };

/// Equiripple 2-term raised-cosine Hamming window coefficients (Hamming 1977, *Digital Filters*).
pub const HAMMING_COEFFS: [2]f64 = .{ 0.54, 0.46 };

/// Standard 3-term truncated Blackman window coefficients (`alpha = 0.16`, Blackman & Tukey 1958).
pub const BLACKMAN_COEFFS: [3]f64 = .{ 0.42, 0.5, 0.08 };

/// 4-term minimum-sidelobe Blackman-Harris window coefficients (~-92 dB sidelobes;
/// Harris 1978, *On the Use of Windows for Harmonic Analysis with the DFT*, Proc. IEEE 66(1), Table 1).
pub const BLACKMAN_HARRIS_COEFFS: [4]f64 = .{ 0.35875, 0.48829, 0.14128, 0.01168 };

/// ISO 18431-2 / Heinzel 2002 standard 5-term Flat-Top window coefficients for accurate
/// sinusoidal amplitude calibration (`< 0.02 dB` scalloping loss).
pub const FLAT_TOP_COEFFS: [5]f64 = .{ 0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368 };

// Kaiser empirical FIR design constants (Kaiser 1974; Oppenheim & Schafer, §7.5.3).
/// High-attenuation piecewise boundary `A > 50 dB` for `kaiserBeta`.
pub const KAISER_ATTEN_HIGH_DB: f64 = 50.0;
/// Moderate-attenuation piecewise lower boundary `A >= 21 dB` for `kaiserBeta`.
pub const KAISER_ATTEN_LOW_DB: f64 = 21.0;
/// High-attenuation linear slope `0.1102 * (A - 8.7)` (Kaiser 1974).
pub const KAISER_BETA_HIGH_SLOPE: f64 = 0.1102;
/// High-attenuation dB offset `8.7` in `0.1102 * (A - 8.7)` (Kaiser 1974).
pub const KAISER_BETA_HIGH_OFFSET_DB: f64 = 8.7;
/// Mid-attenuation power-term coefficient `0.5842 * (A - 21)^0.4` (Kaiser 1974).
pub const KAISER_BETA_MID_POW_COEFF: f64 = 0.5842;
/// Mid-attenuation power exponent `0.4` in `0.5842 * (A - 21)^0.4` (Kaiser 1974).
pub const KAISER_BETA_MID_POW_EXP: f64 = 0.4;
/// Mid-attenuation linear-term coefficient `0.07886 * (A - 21)` (Kaiser 1974).
pub const KAISER_BETA_MID_LIN_COEFF: f64 = 0.07886;
/// Attenuation offset `8.0 dB` in Kaiser's empirical order formula `(A - 8) / (2.285 * delta_omega)`.
pub const KAISER_ORDER_ATTEN_OFFSET_DB: f64 = 8.0;
/// Transition-width denominator constant `2.285` in Kaiser's empirical order formula.
pub const KAISER_ORDER_WIDTH_FACTOR: f64 = 2.285;

/// Strict interior lower clamp for normalized FIR cutoff frequencies `fc / fs > 0`.
pub const NYQUIST_MIN_NORM: f64 = 1e-6;
/// Strict interior upper clamp for normalized FIR cutoff frequencies `fc / fs < 0.5`.
pub const NYQUIST_MAX_NORM: f64 = 0.499999;
/// Lower clamp for normalized Kaiser transition bandwidth `df / fs`.
pub const TRANSITION_BW_MIN_NORM: f64 = 1e-5;
/// Upper clamp for normalized Kaiser transition bandwidth `df / fs < 0.5`.
pub const TRANSITION_BW_MAX_NORM: f64 = 0.49;

const GAUSSIAN_MIN_SIGMA: f64 = 1e-6;
const DOLPH_MIN_ATTEN_DB: f64 = 1.0;
/// Upper clamp on Dolph-Chebyshev stopband attenuation (`300 dB` corresponds to `10^-15`
/// relative sidelobe amplitude, below `f64` machine epsilon, preventing `10^(A/20)` overflow).
const DOLPH_MAX_ATTEN_DB: f64 = 300.0;
const DB_AMPLITUDE_DIVISOR: f64 = 20.0;
const PULSE_SINGULARITY_EPS: f64 = 1e-12;
const DC_NORM_EPS: f64 = 1e-15;
const GAIN_NORM_EPS: f64 = 1e-12;

fn sumSliceComptime(comptime vals: []const f64) f64 {
    var acc: f64 = 0.0;
    for (vals) |v| acc += v;
    return acc;
}

comptime {
    // Verify Hankel J0 leading exact rational coefficients from Abramowitz & Stegun §9.2.9.
    std.debug.assert(HANKEL_J0_P[0] == 1.0);
    std.debug.assert(HANKEL_J0_P[1] == -9.0 / 2.0);
    std.debug.assert(HANKEL_J0_P[2] == 3675.0 / 8.0);
    std.debug.assert(HANKEL_J0_Q[0] == -1.0);
    std.debug.assert(HANKEL_J0_Q[1] == 75.0 / 2.0);
    std.debug.assert(HANKEL_J0_Q[2] == -59535.0 / 8.0);

    // Verify cosine-sum window peak unity (sum_k a_k == 1 at center phase = pi).
    std.debug.assert(@abs(sumSliceComptime(&HANN_COEFFS) - 1.0) < 1e-15);
    std.debug.assert(@abs(sumSliceComptime(&HAMMING_COEFFS) - 1.0) < 1e-15);
    std.debug.assert(@abs(sumSliceComptime(&BLACKMAN_COEFFS) - 1.0) < 1e-15);
    std.debug.assert(@abs(sumSliceComptime(&BLACKMAN_HARRIS_COEFFS) - 1.0) < 1e-15);
    std.debug.assert(@abs(sumSliceComptime(&FLAT_TOP_COEFFS) - 1.0) < 1e-7);

    // Verify Hann and Blackman exact zero endpoints (alternating sum == 0 at phase = 0).
    std.debug.assert(@abs(HANN_COEFFS[0] - HANN_COEFFS[1]) < 1e-15);
    std.debug.assert(@abs(BLACKMAN_COEFFS[0] - BLACKMAN_COEFFS[1] + BLACKMAN_COEFFS[2]) < 1e-15);

    std.debug.assert(NYQUIST_MIN_NORM > 0.0 and NYQUIST_MIN_NORM < NYQUIST_MAX_NORM and NYQUIST_MAX_NORM < 0.5);
    std.debug.assert(TRANSITION_BW_MIN_NORM > 0.0 and TRANSITION_BW_MIN_NORM < TRANSITION_BW_MAX_NORM and TRANSITION_BW_MAX_NORM < 0.5);
}

pub const Symmetry = enum(u8) {
    /// Symmetric (`denom = N - 1`), standard for FIR filter design.
    symmetric = 0,
    /// Periodic (`denom = N`), standard for spectral analysis / FFT / STFT.
    periodic = 1,
};

pub const WindowKind = enum(u8) {
    rectangular = 0,
    hann = 1,
    hamming = 2,
    blackman = 3,
    blackman_harris = 4,
    kaiser = 5,
    gaussian = 6,
    tukey = 7,
    flat_top = 8,
};

inline fn winDenom(n: usize, sym: Symmetry) f64 {
    if (n <= 1) return 1.0;
    return @floatFromInt(if (sym == .symmetric) n - 1 else n);
}

inline fn evalCosineWindow(comptime coeffs: []const f64, phase: f64) f64 {
    var acc: f64 = coeffs[0];
    inline for (1..coeffs.len) |k| {
        const sign: f64 = if ((k & 1) == 1) -1.0 else 1.0;
        acc += sign * coeffs[k] * @cos(@as(f64, @floatFromInt(k)) * phase);
    }
    return acc;
}

inline fn evalKaiserRatio(arg: f64, i0_beta: f64, log_i0_beta: f64) f64 {
    if (std.math.isFinite(i0_beta)) {
        return besselI0(arg) / i0_beta;
    }
    return @exp(logBesselI0(arg) - log_i0_beta);
}

inline fn evalWindow(kind: WindowKind, fi: f64, denom: f64, param: f64, i0_beta: f64, log_i0_beta: f64) f64 {
    const p = std.math.tau * fi / denom;
    const half = 0.5 * denom;
    return switch (kind) {
        .rectangular => 1.0,
        .hann => evalCosineWindow(&HANN_COEFFS, p),
        .hamming => evalCosineWindow(&HAMMING_COEFFS, p),
        .blackman => evalCosineWindow(&BLACKMAN_COEFFS, p),
        .blackman_harris => evalCosineWindow(&BLACKMAN_HARRIS_COEFFS, p),
        .kaiser => blk: {
            const t = if (half > 0.0) (fi - half) / half else 0.0;
            const arg = param * @sqrt(@max(0.0, 1.0 - t * t));
            break :blk evalKaiserRatio(arg, i0_beta, log_i0_beta);
        },
        .gaussian => blk: {
            const s = @max(param, GAUSSIAN_MIN_SIGMA);
            const t = if (half > 0.0) (fi - half) / (s * half) else 0.0;
            break :blk @exp(-0.5 * t * t);
        },
        .tukey => blk: {
            const a = std.math.clamp(param, 0.0, 1.0);
            const edge = 0.5 * a * denom;
            if (edge <= 0.0) break :blk 1.0;
            if (fi < edge) break :blk 0.5 * (1.0 - @cos(std.math.pi * fi / edge));
            if (fi > denom - edge) break :blk 0.5 * (1.0 - @cos(std.math.pi * (denom - fi) / edge));
            break :blk 1.0;
        },
        .flat_top => evalCosineWindow(&FLAT_TOP_COEFFS, p),
    };
}

// =============================================================================
// Bessel Functions (I0, I1, J0)
// =============================================================================

fn besselI0AsympSum(ax: f64) f64 {
    if (ax > 1e100) return 1.0;
    const inv_8x = 1.0 / (8.0 * ax);
    var term: f64 = 1.0;
    var sum: f64 = 1.0;
    for (1..BESSEL_MODIFIED_ASYMP_MAX_TERMS + 1) |ki| {
        const k: f64 = @floatFromInt(ki);
        const m = 2.0 * k - 1.0;
        term *= (m * m) * inv_8x / k;
        sum += term;
        if (@abs(term) <= @abs(sum) * BESSEL_ASYMP_REL_TOL) break;
    }
    return sum;
}

/// Log-space modified Bessel `log(I0(x))` for overflow-free large-`beta` Kaiser windows.
fn logBesselI0(x: f64) f64 {
    if (std.math.isNan(x)) return x;
    const ax = @abs(x);
    if (std.math.isInf(ax)) return std.math.inf(f64);
    if (ax <= BESSEL_MODIFIED_ASYMPTOTIC_THRESHOLD) {
        return @log(besselI0(ax));
    }
    const sum = besselI0AsympSum(ax);
    return ax - 0.5 * (@log(std.math.tau) + @log(ax)) + @log(sum);
}

/// Modified Bessel function of the first kind, order 0 (`I0(x)`).
/// Accurate to `< 1e-14` relative error across all finite `x` using rapidly convergent
/// power series for `|x| <= 25` and asymptotic Hankel expansion for `|x| > 25`.
pub fn besselI0(x: f64) f64 {
    if (std.math.isNan(x)) return x;
    const ax = @abs(x);
    if (std.math.isInf(ax) or ax > BESSEL_MODIFIED_OVERFLOW_THRESHOLD) return std.math.inf(f64);
    if (ax <= BESSEL_MODIFIED_ASYMPTOTIC_THRESHOLD) {
        const y = (ax * 0.5) * (ax * 0.5);
        var term: f64 = 1.0;
        var sum: f64 = 1.0;
        for (1..BESSEL_MODIFIED_POWER_MAX_TERMS + 1) |ki| {
            const k: f64 = @floatFromInt(ki);
            term *= y / (k * k);
            sum += term;
            if (term <= sum * BESSEL_POWER_REL_TOL) break;
        }
        return sum;
    }
    // Asymptotic expansion: I0(x) ≈ exp(x) / sqrt(2*pi*x) * sum_{k>=0} ((2k-1)!!)^2 / (k! * (8x)^k).
    // Split exp(x) = exp(x/2) * exp(x/2) so finite outputs up to ~713.98 do not prematurely overflow exp(x).
    const sum = besselI0AsympSum(ax);
    const half_exp = @exp(ax * 0.5);
    return (half_exp / @sqrt(std.math.tau * ax)) * sum * half_exp;
}

/// Modified Bessel function of the first kind, order 1 (`I1(x)`).
pub fn besselI1(x: f64) f64 {
    if (std.math.isNan(x)) return x;
    const ax = @abs(x);
    if (ax == 0.0) return 0.0;
    if (std.math.isInf(ax) or ax > BESSEL_MODIFIED_OVERFLOW_THRESHOLD) {
        return if (x < 0.0) -std.math.inf(f64) else std.math.inf(f64);
    }
    var res: f64 = 0.0;
    if (ax <= BESSEL_MODIFIED_ASYMPTOTIC_THRESHOLD) {
        const half = ax * 0.5;
        const y = half * half;
        var term: f64 = half;
        var sum: f64 = term;
        for (1..BESSEL_MODIFIED_POWER_MAX_TERMS + 1) |ki| {
            const k: f64 = @floatFromInt(ki);
            term *= y / (k * (k + 1.0));
            sum += term;
            if (term <= sum * BESSEL_POWER_REL_TOL) break;
        }
        res = sum;
    } else {
        const inv_8x = 1.0 / (8.0 * ax);
        var term: f64 = 1.0;
        var sum: f64 = 1.0;
        for (1..BESSEL_MODIFIED_ASYMP_MAX_TERMS + 1) |ki| {
            const k: f64 = @floatFromInt(ki);
            const m = 2.0 * k - 1.0;
            // NIST DLMF §10.40.1: I_1(x) ~ exp(x)/sqrt(2*pi*x) * sum_{k>=0} (-1)^k * prod_{j=1}^k (4 - (2j-1)^2) / (k! * (8x)^k)
            // Folding (-1) into each factor gives (m^2 - 4) where m = 2k - 1 (k=1: -3/(8x), k=2: (-3*5)/(2!*(8x)^2), ...).
            term *= (m * m - 4.0) * inv_8x / k;
            sum += term;
            if (@abs(term) <= @abs(sum) * BESSEL_ASYMP_REL_TOL) break;
        }
        const half_exp = @exp(ax * 0.5);
        res = (half_exp / @sqrt(std.math.tau * ax)) * sum * half_exp;
    }
    return if (x < 0.0) -res else res;
}

const DoubleDouble = struct { hi: f64, lo: f64 };

inline fn twoSum(a: f64, b: f64) DoubleDouble {
    const s = a + b;
    const v = s - a;
    const e = (a - (s - v)) + (b - v);
    return .{ .hi = s, .lo = e };
}

inline fn twoProd(a: f64, b: f64) DoubleDouble {
    const p = a * b;
    const e = @mulAdd(f64, a, b, -p);
    return .{ .hi = p, .lo = e };
}

inline fn ddAdd(a: DoubleDouble, b: DoubleDouble) DoubleDouble {
    const s = twoSum(a.hi, b.hi);
    return twoSum(s.hi, s.lo + a.lo + b.lo);
}

inline fn ddMul(a: DoubleDouble, b: DoubleDouble) DoubleDouble {
    const p = twoProd(a.hi, b.hi);
    return twoSum(p.hi, p.lo + a.hi * b.lo + a.lo * b.hi);
}

inline fn ddDivScalar(a: DoubleDouble, d: f64) DoubleDouble {
    const q1 = a.hi / d;
    const p = twoProd(q1, d);
    const r = ((a.hi - p.hi) - p.lo) + a.lo;
    return twoSum(q1, r / d);
}

/// Ordinary Bessel function of the first kind, order 0 (`J0(x)`).
/// Uses a double-double compensated alternating power series for `|x| <= 20` and a
/// 12-term Abramowitz & Stegun §9.2.5/§9.2.9 Hankel asymptotic expansion (`HANKEL_J0_P`,
/// `HANKEL_J0_Q`) for `|x| > 20`, applying the `pi / 4` phase shift algebraically via
/// `((P0 + Q0) * cos(|x|) + (P0 - Q0) * sin(|x|)) / (sqrt(pi) * sqrt(|x|))` so large
/// arguments retain full phase accuracy without `|x| - pi/4` cancellation.
/// Achieves `< 1e-13` absolute error across `[0, 200]` and large finite arguments.
///
/// Example:
/// ```zig
/// const j0_1 = libexact.dsp.window.besselJ0(1.0);
/// const j0_20 = libexact.dsp.window.besselJ0(20.0);
/// try std.testing.expectApproxEqRel(@as(f64, 0.7651976865579666), j0_1, 1e-14);
/// try std.testing.expectApproxEqAbs(@as(f64, 0.1670246643405831), j0_20, 1e-14);
/// ```
pub fn besselJ0(x: f64) f64 {
    if (std.math.isNan(x)) return x;
    const ax = @abs(x);
    if (std.math.isInf(ax)) return 0.0;
    if (ax <= BESSEL_J0_ASYMPTOTIC_THRESHOLD) {
        const half = ax * 0.5;
        const neg_y = twoProd(-half, half);
        var term = DoubleDouble{ .hi = 1.0, .lo = 0.0 };
        var sum = DoubleDouble{ .hi = 1.0, .lo = 0.0 };
        for (1..BESSEL_J0_POWER_MAX_TERMS + 1) |ki| {
            const k: f64 = @floatFromInt(ki);
            term = ddDivScalar(ddMul(term, neg_y), k * k);
            sum = ddAdd(sum, term);
            if (@abs(term.hi) <= @abs(sum.hi) * BESSEL_J0_DD_REL_TOL) break;
        }
        return sum.hi + sum.lo;
    }
    const u = 1.0 / (8.0 * ax);
    const u_sq = u * u;
    var p: f64 = HANKEL_J0_P[HANKEL_J0_TERMS - 1];
    var q: f64 = HANKEL_J0_Q[HANKEL_J0_TERMS - 1];
    var idx: usize = HANKEL_J0_TERMS - 1;
    while (idx > 0) {
        idx -= 1;
        p = @mulAdd(f64, p, u_sq, HANKEL_J0_P[idx]);
        q = @mulAdd(f64, q, u_sq, HANKEL_J0_Q[idx]);
    }
    q *= u;
    // Algebraic pi/4 identity: sqrt(2/(pi*x)) * (P*cos(x - pi/4) - Q*sin(x - pi/4))
    //                        = ((P + Q)*cos(x) + (P - Q)*sin(x)) / (sqrt(pi) * sqrt(x))
    const c = @cos(ax);
    const s = @sin(ax);
    return ((p + q) * c + (p - q) * s) / (@sqrt(std.math.pi) * @sqrt(ax));
}

// =============================================================================
// Standard Window Generators
// =============================================================================

pub fn hann(comptime T: type, dst: []T, sym: Symmetry) void {
    comptime std.debug.assert(types.isFloat(T));
    if (dst.len == 0) return;
    if (dst.len == 1) {
        dst[0] = 1.0;
        return;
    }
    const d = winDenom(dst.len, sym);
    for (dst, 0..) |*w, i| {
        w.* = @floatCast(evalWindow(.hann, @floatFromInt(i), d, 0.0, 1.0, 0.0));
    }
}

pub fn hamming(comptime T: type, dst: []T, sym: Symmetry) void {
    comptime std.debug.assert(types.isFloat(T));
    if (dst.len == 0) return;
    if (dst.len == 1) {
        dst[0] = 1.0;
        return;
    }
    const d = winDenom(dst.len, sym);
    for (dst, 0..) |*w, i| {
        w.* = @floatCast(evalWindow(.hamming, @floatFromInt(i), d, 0.0, 1.0, 0.0));
    }
}

pub fn blackman(comptime T: type, dst: []T, sym: Symmetry) void {
    comptime std.debug.assert(types.isFloat(T));
    if (dst.len == 0) return;
    if (dst.len == 1) {
        dst[0] = 1.0;
        return;
    }
    const d = winDenom(dst.len, sym);
    for (dst, 0..) |*w, i| {
        w.* = @floatCast(evalWindow(.blackman, @floatFromInt(i), d, 0.0, 1.0, 0.0));
    }
}

/// 4-term exact Blackman-Harris window (~-92 dB sidelobes, Harris 1978).
pub fn blackmanHarris(comptime T: type, dst: []T, sym: Symmetry) void {
    comptime std.debug.assert(types.isFloat(T));
    if (dst.len == 0) return;
    if (dst.len == 1) {
        dst[0] = 1.0;
        return;
    }
    const d = winDenom(dst.len, sym);
    for (dst, 0..) |*w, i| {
        w.* = @floatCast(evalWindow(.blackman_harris, @floatFromInt(i), d, 0.0, 1.0, 0.0));
    }
}

/// Kaiser-Bessel window with shape parameter `beta >= 0`.
pub fn kaiser(comptime T: type, dst: []T, beta: f64, sym: Symmetry) void {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(beta >= 0.0 and std.math.isFinite(beta));
    if (dst.len == 0) return;
    if (dst.len == 1) {
        dst[0] = 1.0;
        return;
    }
    const d = winDenom(dst.len, sym);
    const i0_beta = besselI0(beta);
    const log_i0_beta = if (std.math.isFinite(i0_beta)) 0.0 else logBesselI0(beta);
    for (dst, 0..) |*w, i| {
        w.* = @floatCast(evalWindow(.kaiser, @floatFromInt(i), d, beta, i0_beta, log_i0_beta));
    }
}

/// Gaussian window `exp(-0.5 * ((n - M/2) / (sigma * M/2))^2)` (typical `sigma <= 0.5`).
pub fn gaussian(comptime T: type, dst: []T, sigma: f64, sym: Symmetry) void {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(sigma > 0.0 and std.math.isFinite(sigma));
    if (dst.len == 0) return;
    if (dst.len == 1) {
        dst[0] = 1.0;
        return;
    }
    const d = winDenom(dst.len, sym);
    for (dst, 0..) |*w, i| {
        w.* = @floatCast(evalWindow(.gaussian, @floatFromInt(i), d, sigma, 1.0, 0.0));
    }
}

/// Tukey (tapered cosine) window (`alpha = 0` rectangular, `alpha = 1` Hann).
pub fn tukey(comptime T: type, dst: []T, alpha: f64, sym: Symmetry) void {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(std.math.isFinite(alpha));
    if (dst.len == 0) return;
    if (dst.len == 1) {
        dst[0] = 1.0;
        return;
    }
    const a = std.math.clamp(alpha, 0.0, 1.0);
    if (a <= 0.0) {
        @memset(dst, 1.0);
        return;
    }
    const d = winDenom(dst.len, sym);
    for (dst, 0..) |*w, i| {
        w.* = @floatCast(evalWindow(.tukey, @floatFromInt(i), d, a, 1.0, 0.0));
    }
}

/// ISO 18431-2 5-term Flat-Top window for accurate sinusoidal amplitude calibration.
pub fn flatTop(comptime T: type, dst: []T, sym: Symmetry) void {
    comptime std.debug.assert(types.isFloat(T));
    if (dst.len == 0) return;
    if (dst.len == 1) {
        dst[0] = 1.0;
        return;
    }
    const d = winDenom(dst.len, sym);
    for (dst, 0..) |*w, i| {
        w.* = @floatCast(evalWindow(.flat_top, @floatFromInt(i), d, 0.0, 1.0, 0.0));
    }
}

fn chebyshevPoly(order: usize, x: f64) f64 {
    const ax = @abs(x);
    if (ax <= 1.0) {
        return @cos(@as(f64, @floatFromInt(order)) * std.math.acos(x));
    }
    const v = std.math.cosh(@as(f64, @floatFromInt(order)) * std.math.acosh(ax));
    return if (x < 0.0 and (order & 1) == 1) -v else v;
}

/// Dolph-Chebyshev window with equiripple sidelobes at `-attenuation_db` dB
/// (`attenuation_db` clamped to `[1, 300]` dB so extreme values never overflow `10^(A/20)`).
pub fn dolphChebyshev(comptime T: type, dst: []T, attenuation_db: f64) void {
    comptime std.debug.assert(types.isFloat(T));
    const n = dst.len;
    if (n == 0) return;
    if (std.math.isNan(attenuation_db)) {
        @memset(dst, 0);
        return;
    }
    if (n == 1) {
        dst[0] = 1.0;
        return;
    }
    const atten = std.math.clamp(attenuation_db, DOLPH_MIN_ATTEN_DB, DOLPH_MAX_ATTEN_DB);
    const gamma = std.math.pow(f64, 10.0, atten / DB_AMPLITUDE_DIVISOR);
    const m_f: f64 = @floatFromInt(n - 1);
    const x0 = std.math.cosh(std.math.acosh(gamma) / m_f);
    const nf: f64 = @floatFromInt(n);

    var max_w: f64 = 0.0;
    for (0..n) |i| {
        const center = @as(f64, @floatFromInt(i)) - 0.5 * m_f;
        var sum: f64 = 0.0;
        for (0..n) |k| {
            const xk = x0 * @cos(std.math.pi * @as(f64, @floatFromInt(k)) / nf);
            const wk = chebyshevPoly(n - 1, xk);
            sum += wk * @cos(std.math.tau * @as(f64, @floatFromInt(k)) * center / nf);
        }
        const val = sum / nf;
        dst[i] = @floatCast(val);
        if (@abs(val) > max_w) max_w = @abs(val);
    }
    if (max_w > 0.0) {
        const inv: T = @floatCast(1.0 / max_w);
        for (dst) |*w| w.* *= inv;
    }
}

/// Coherent gain `mean(w)` and Equivalent Noise Bandwidth `N * sum(w^2) / (sum(w))^2`.
pub fn windowMetrics(comptime T: type, w: []const T) struct { coherent_gain: f64, enbw: f64 } {
    comptime std.debug.assert(types.isFloat(T));
    if (w.len == 0) return .{ .coherent_gain = 0, .enbw = 0 };
    var s1: f64 = 0.0;
    var s2: f64 = 0.0;
    for (w) |v| {
        const vf: f64 = @floatCast(v);
        s1 += vf;
        s2 += vf * vf;
    }
    const nf: f64 = @floatFromInt(w.len);
    const cg = s1 / nf;
    const enbw = if (s1 != 0.0) (nf * s2) / (s1 * s1) else 0.0;
    return .{ .coherent_gain = cg, .enbw = enbw };
}

// =============================================================================
// Pulse Shaping: Raised Cosine & Root-Raised Cosine
// =============================================================================

/// Raised Cosine (RC) pulse-shaping FIR taps (`rolloff` in `[0, 1]`, `sps` samples/symbol).
pub fn raisedCosine(comptime T: type, dst: []T, sps: f64, rolloff: f64) void {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(sps > 0.0 and std.math.isFinite(sps) and std.math.isFinite(rolloff));
    const n = dst.len;
    if (n == 0) return;
    const beta = std.math.clamp(rolloff, 0.0, 1.0);
    const mid = 0.5 * @as(f64, @floatFromInt(n - 1));
    for (0..n) |i| {
        const t = (@as(f64, @floatFromInt(i)) - mid) / sps;
        const denom = 1.0 - 4.0 * beta * beta * t * t;
        const h: f64 = if (@abs(denom) < PULSE_SINGULARITY_EPS)
            HANKEL_J0_PHASE_OFFSET * dmath.sincScalar(f64, 1.0 / (2.0 * beta))
        else
            dmath.sincScalar(f64, t) * (@cos(std.math.pi * beta * t) / denom);
        dst[i] = @floatCast(h);
    }
}

/// Root-Raised Cosine (RRC) matched pulse-shaping FIR taps (unit-energy normalized).
pub fn rootRaisedCosine(comptime T: type, dst: []T, sps: f64, rolloff: f64) void {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(sps > 0.0 and std.math.isFinite(sps) and std.math.isFinite(rolloff));
    const n = dst.len;
    if (n == 0) return;
    const beta = std.math.clamp(rolloff, 0.0, 1.0);
    const mid = 0.5 * @as(f64, @floatFromInt(n - 1));
    var energy: f64 = 0.0;
    for (0..n) |i| {
        const t = (@as(f64, @floatFromInt(i)) - mid) / sps;
        const h: f64 = if (@abs(t) < PULSE_SINGULARITY_EPS)
            1.0 + beta * (4.0 / std.math.pi - 1.0)
        else if (beta > 0.0 and @abs(@abs(t) - 1.0 / (4.0 * beta)) < PULSE_SINGULARITY_EPS)
            (beta / std.math.sqrt2) * ((1.0 + 2.0 / std.math.pi) * @sin(std.math.pi / (4.0 * beta)) +
                (1.0 - 2.0 / std.math.pi) * @cos(std.math.pi / (4.0 * beta)))
        else blk: {
            const num = @sin(std.math.pi * t * (1.0 - beta)) + 4.0 * beta * t * @cos(std.math.pi * t * (1.0 + beta));
            const den = std.math.pi * t * (1.0 - 16.0 * beta * beta * t * t);
            break :blk num / den;
        };
        dst[i] = @floatCast(h);
        energy += h * h;
    }
    if (energy > 0.0) {
        const inv: T = @floatCast(1.0 / @sqrt(energy));
        for (dst) |*v| v.* *= inv;
    }
}

// =============================================================================
// Windowed-Sinc Filter Design, Hilbert Transformer & Fractional Delay Design
// =============================================================================

/// Compute Kaiser `beta` for desired stopband attenuation `attenuation_db`
/// (Kaiser 1974; Oppenheim & Schafer, *Discrete-Time Signal Processing*, §7.5.3).
pub fn kaiserBeta(attenuation_db: f64) f64 {
    std.debug.assert(std.math.isFinite(attenuation_db));
    if (attenuation_db > KAISER_ATTEN_HIGH_DB) {
        return KAISER_BETA_HIGH_SLOPE * (attenuation_db - KAISER_BETA_HIGH_OFFSET_DB);
    } else if (attenuation_db >= KAISER_ATTEN_LOW_DB) {
        const d = attenuation_db - KAISER_ATTEN_LOW_DB;
        return KAISER_BETA_MID_POW_COEFF * std.math.pow(f64, d, KAISER_BETA_MID_POW_EXP) +
            KAISER_BETA_MID_LIN_COEFF * d;
    }
    return 0.0;
}

/// Estimate odd FIR tap count for Kaiser windowed-sinc given `attenuation_db` and
/// normalized transition width `transition_bw_norm = df / fs` (in `(0, 0.5)`).
pub fn kaiserOrder(attenuation_db: f64, transition_bw_norm: f64) usize {
    std.debug.assert(std.math.isFinite(attenuation_db));
    std.debug.assert(transition_bw_norm > 0.0 and std.math.isFinite(transition_bw_norm));
    const dw = std.math.clamp(transition_bw_norm, TRANSITION_BW_MIN_NORM, TRANSITION_BW_MAX_NORM);
    const n_f = @ceil((attenuation_db - KAISER_ORDER_ATTEN_OFFSET_DB) /
        (KAISER_ORDER_WIDTH_FACTOR * std.math.tau * dw)) + 1.0;
    var n = @max(@as(usize, 3), std.math.lossyCast(usize, n_f));
    n |= 1;
    std.debug.assert((n & 1) == 1 and n >= 3);
    return n;
}

fn applyWindow(comptime T: type, dst: []T, kind: WindowKind, param: f64) void {
    const n = dst.len;
    if (n <= 1) return;
    const d = winDenom(n, .symmetric);
    const i0_beta = if (kind == .kaiser) besselI0(param) else 1.0;
    const log_i0_beta = if (kind == .kaiser and !std.math.isFinite(i0_beta)) logBesselI0(param) else 0.0;
    for (dst, 0..) |*h, i| {
        const w = evalWindow(kind, @floatFromInt(i), d, param, i0_beta, log_i0_beta);
        h.* = @floatCast(@as(f64, @floatCast(h.*)) * w);
    }
}

/// Windowed-sinc lowpass FIR (`cutoff_norm = fc / fs` in `(0, 0.5)`), normalized to unity DC gain.
pub fn designLowpass(comptime T: type, dst: []T, cutoff_norm: f64, kind: WindowKind, param: f64) void {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(std.math.isFinite(cutoff_norm));
    const n = dst.len;
    if (n == 0) return;
    const fc = std.math.clamp(cutoff_norm, NYQUIST_MIN_NORM, NYQUIST_MAX_NORM);
    const mid = 0.5 * @as(f64, @floatFromInt(n - 1));
    for (0..n) |i| {
        const m = @as(f64, @floatFromInt(i)) - mid;
        dst[i] = @floatCast(2.0 * fc * dmath.sincScalar(f64, 2.0 * fc * m));
    }
    applyWindow(T, dst, kind, param);
    var dc: f64 = 0.0;
    for (dst) |v| dc += @floatCast(v);
    if (@abs(dc) > DC_NORM_EPS) {
        const inv: T = @floatCast(1.0 / dc);
        for (dst) |*v| v.* *= inv;
    }
}

/// Windowed-sinc highpass FIR via Type-I spectral inversion of lowpass (requires odd `dst.len`).
/// Returns early for empty slices; even-length slices (which cannot pass Nyquist in Type-II FIR)
/// are zero-filled and returned safely without UB.
pub fn designHighpass(comptime T: type, dst: []T, cutoff_norm: f64, kind: WindowKind, param: f64) void {
    comptime std.debug.assert(types.isFloat(T));
    if (dst.len == 0) return;
    if ((dst.len & 1) == 0) {
        @memset(dst, 0);
        return;
    }
    designLowpass(T, dst, cutoff_norm, kind, param);
    for (dst) |*v| v.* = -v.*;
    dst[dst.len / 2] += 1.0;
}

/// Windowed-sinc bandpass FIR (`0 < f_lo_norm < f_hi_norm < 0.5`).
pub fn designBandpass(comptime T: type, dst: []T, f_lo_norm: f64, f_hi_norm: f64, kind: WindowKind, param: f64) void {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(std.math.isFinite(f_lo_norm) and std.math.isFinite(f_hi_norm));
    const n = dst.len;
    if (n == 0) return;
    const f1 = std.math.clamp(@min(f_lo_norm, f_hi_norm), NYQUIST_MIN_NORM, NYQUIST_MAX_NORM);
    const f2 = std.math.clamp(@max(f_lo_norm, f_hi_norm), f1, NYQUIST_MAX_NORM);
    const mid = 0.5 * @as(f64, @floatFromInt(n - 1));
    for (0..n) |i| {
        const m = @as(f64, @floatFromInt(i)) - mid;
        const h = 2.0 * f2 * dmath.sincScalar(f64, 2.0 * f2 * m) - 2.0 * f1 * dmath.sincScalar(f64, 2.0 * f1 * m);
        dst[i] = @floatCast(h);
    }
    applyWindow(T, dst, kind, param);
    // Normalize gain at center frequency f_c = 0.5*(f1 + f2)
    const fc = 0.5 * (f1 + f2);
    var re: f64 = 0.0;
    var im: f64 = 0.0;
    for (dst, 0..) |v, i| {
        const ang = std.math.tau * fc * @as(f64, @floatFromInt(i));
        re += @as(f64, @floatCast(v)) * @cos(ang);
        im -= @as(f64, @floatCast(v)) * @sin(ang);
    }
    const mag = std.math.hypot(re, im);
    if (mag > GAIN_NORM_EPS) {
        const inv: T = @floatCast(1.0 / mag);
        for (dst) |*v| v.* *= inv;
    }
}

/// Windowed-sinc bandstop (notch) FIR via Type-I spectral inversion (requires odd `dst.len`).
/// Returns early for empty slices; even-length slices are zero-filled and returned safely without UB.
pub fn designBandstop(comptime T: type, dst: []T, f_lo_norm: f64, f_hi_norm: f64, kind: WindowKind, param: f64) void {
    comptime std.debug.assert(types.isFloat(T));
    if (dst.len == 0) return;
    if ((dst.len & 1) == 0) {
        @memset(dst, 0);
        return;
    }
    designBandpass(T, dst, f_lo_norm, f_hi_norm, kind, param);
    for (dst) |*v| v.* = -v.*;
    dst[dst.len / 2] += 1.0;
}

/// Windowed Hilbert transformer FIR taps:
/// - Odd length (`n >= 3`): Type-III (`h[m] = 2 / (pi * m)` for odd `m`, `0` for even `m`).
/// - Even length (`n >= 2`): Type-IV (`h[i] = 1 / (pi * (i - (n - 1) / 2))`, half-sample shifted).
/// - Singleton (`n == 1`) yields `[0]`; empty (`n == 0`) returns immediately.
pub fn designHilbert(comptime T: type, dst: []T, kind: WindowKind, param: f64) void {
    comptime std.debug.assert(types.isFloat(T));
    const n = dst.len;
    if (n == 0) return;
    if (n == 1) {
        dst[0] = 0.0;
        return;
    }
    if ((n & 1) == 1) {
        const center = n / 2;
        for (0..n) |i| {
            const dist = if (i >= center) i - center else center - i;
            if (dist == 0 or (dist & 1) == 0) {
                dst[i] = 0.0;
            } else {
                const mf: f64 = if (i >= center) @floatFromInt(dist) else -@as(f64, @floatFromInt(dist));
                dst[i] = @floatCast(2.0 / (std.math.pi * mf));
            }
        }
    } else {
        const mid = 0.5 * @as(f64, @floatFromInt(n - 1));
        for (0..n) |i| {
            const m = @as(f64, @floatFromInt(i)) - mid;
            dst[i] = @floatCast(1.0 / (std.math.pi * m));
        }
    }
    applyWindow(T, dst, kind, param);
}

/// Windowed-sinc fractional-delay FIR taps for total delay `delay_samples`.
/// Uses exact zero at nonzero integer arguments `i - delay_samples` and avoids normalizing
/// residual floating-point noise if a zero-endpoint window (such as `.hann` or `.blackman`)
/// zeroes the entire impulse (e.g., `delay_samples == 0` or `n - 1`), outputting exact zeros instead.
pub fn designFractionalDelaySinc(comptime T: type, dst: []T, delay_samples: f64, kind: WindowKind, param: f64) void {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(std.math.isFinite(delay_samples));
    const n = dst.len;
    if (n == 0) return;
    for (0..n) |i| {
        const x = @as(f64, @floatFromInt(i)) - delay_samples;
        const h: f64 = if (x != 0.0 and @round(x) == x) 0.0 else dmath.sincScalar(f64, x);
        dst[i] = @floatCast(h);
    }
    applyWindow(T, dst, kind, param);
    var s: f64 = 0.0;
    var max_abs: f64 = 0.0;
    for (dst) |v| {
        const vf: f64 = @floatCast(v);
        s += vf;
        const a = @abs(vf);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs <= GAIN_NORM_EPS or @abs(s) <= GAIN_NORM_EPS) {
        @memset(dst, 0);
        return;
    }
    const inv: T = @floatCast(1.0 / s);
    for (dst) |*v| v.* *= inv;
}

/// Lagrange maximally-flat fractional-delay FIR taps for total delay `delay_samples`.
/// Accumulates product magnitudes in log-space with explicit sign tracking so large tap
/// counts (e.g., `n >= 200`) never overflow intermediate factorial products to `NaN`.
pub fn designFractionalDelayLagrange(comptime T: type, dst: []T, delay_samples: f64) void {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(std.math.isFinite(delay_samples));
    const n = dst.len;
    for (0..n) |k| {
        var log_abs: f64 = 0.0;
        var neg = false;
        var is_zero = false;
        const kf: f64 = @floatFromInt(k);
        for (0..n) |m| {
            if (m == k) continue;
            const mf: f64 = @floatFromInt(m);
            const num_term = delay_samples - mf;
            if (num_term == 0.0) {
                is_zero = true;
                break;
            }
            const den_term = kf - mf;
            if ((num_term < 0.0) != (den_term < 0.0)) neg = !neg;
            log_abs += @log(@abs(num_term / den_term));
        }
        if (is_zero) {
            dst[k] = 0;
        } else {
            const val = @exp(log_abs);
            dst[k] = @floatCast(if (neg) -val else val);
        }
    }
}

test "window: Bessel I0, all windows, Dolph-Chebyshev, RRC, windowed-sinc, Hilbert, fractional delay" {
    // Bessel I0 & J0 reference checks (including Hankel asymptotic branch for x > 15)
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), besselI0(0.0), 1e-15);
    try std.testing.expectApproxEqRel(@as(f64, 1.2660658777520084), besselI0(1.0), 1e-13);
    try std.testing.expectApproxEqRel(@as(f64, 27.239871823604442), besselI0(5.0), 1e-13);
    try std.testing.expectApproxEqRel(@as(f64, 43558282.5595535), besselI0(20.0), 1e-10);
    try std.testing.expectApproxEqRel(@as(f64, 0.7651976865579666), besselJ0(1.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -0.0142244728267808), besselJ0(15.0), 1e-11);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1670246643405831), besselJ0(20.0), 1e-11);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0558123276692518), besselJ0(50.0), 1e-14);

    var w: [65]f64 = undefined;
    hann(f64, &w, .symmetric);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), w[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), w[32], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), w[64], 1e-12);

    kaiser(f64, &w, 8.0, .symmetric);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), w[32], 1e-12);
    try std.testing.expectApproxEqAbs(w[0], w[64], 1e-12);

    dolphChebyshev(f64, &w, 60.0);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), w[32], 1e-9);
    try std.testing.expectApproxEqAbs(w[0], w[64], 1e-9);

    flatTop(f64, &w, .symmetric);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), w[32], 1e-3);

    // RRC unit energy and symmetry
    var rrc: [41]f64 = undefined;
    rootRaisedCosine(f64, &rrc, 4.0, 0.35);
    var e: f64 = 0.0;
    for (rrc) |v| e += v * v;
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), e, 1e-12);
    try std.testing.expectApproxEqAbs(rrc[0], rrc[40], 1e-12);

    // Windowed-sinc lowpass DC gain == 1.0 and Nyquist gain ≈ 0
    var lpf: [65]f64 = undefined;
    designLowpass(f64, &lpf, 0.2, .kaiser, kaiserBeta(60.0));
    var dc: f64 = 0.0;
    var nyq: f64 = 0.0;
    for (lpf, 0..) |v, i| {
        dc += v;
        nyq += if ((i & 1) == 0) v else -v;
    }
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), dc, 1e-12);
    try std.testing.expect(@abs(nyq) < 1e-3);

    // Hilbert antisymmetry
    var hilb: [31]f64 = undefined;
    designHilbert(f64, &hilb, .hamming, 0.0);
    try std.testing.expectEqual(@as(f64, 0.0), hilb[15]);
    try std.testing.expectApproxEqAbs(-hilb[14], hilb[16], 1e-12);
}

test "window: regression tests for Bessel accuracy/overflow, huge-beta Kaiser, singleton windows, and even/empty FIR" {
    // 1. Bessel I0 & I1 < 1e-14 relative error across old (15) and new (25) crossover
    try std.testing.expectApproxEqRel(@as(f64, 339682.1873790341), besselI0(15.0001), 1e-14);
    try std.testing.expectApproxEqRel(@as(f64, 328156.7009500978), besselI1(15.0001), 1e-14);
    // Continuity across x = 25.0 crossover (power series vs asymptotic)
    const i0_lo = besselI0(25.0);
    const i0_hi = besselI0(25.000001);
    const i1_lo = besselI1(25.0);
    const i1_hi = besselI1(25.000001);
    // Analytic derivative dI0/dx = I1 => I0(25 + dx) ≈ I0(25) + I1(25)*dx
    try std.testing.expectApproxEqRel(i0_lo + i1_lo * 1e-6, i0_hi, 1e-11);
    try std.testing.expect(i1_hi > i1_lo and @abs((i1_hi - i1_lo) / i1_lo) < 2e-6);

    // 2. Large finite x = 710.0, 713.9, +inf, -inf, NaN
    try std.testing.expectApproxEqRel(@as(f64, 3.345334558619656e306), besselI0(710.0), 1e-13);
    try std.testing.expectApproxEqRel(@as(f64, 3.342977858509763e306), besselI1(710.0), 1e-13);
    try std.testing.expect(std.math.isFinite(besselI0(713.9)));
    try std.testing.expect(std.math.isPositiveInf(besselI0(715.0)));
    try std.testing.expect(std.math.isPositiveInf(besselI0(1e308)));
    try std.testing.expect(std.math.isPositiveInf(besselI0(std.math.inf(f64))));
    try std.testing.expect(std.math.isPositiveInf(besselI0(-std.math.inf(f64))));
    try std.testing.expect(std.math.isPositiveInf(besselI1(std.math.inf(f64))));
    try std.testing.expect(std.math.isNegativeInf(besselI1(-std.math.inf(f64))));
    try std.testing.expect(std.math.isNan(besselI0(std.math.nan(f64))));
    try std.testing.expect(std.math.isNan(besselI1(std.math.nan(f64))));

    // 3. Kaiser window at beta = 710 (finite I0) and beta = 1000 (log-space fallback) never yields NaN
    inline for (.{ 710.0, 1000.0 }) |beta| {
        var k: [5]f64 = undefined;
        kaiser(f64, &k, beta, .symmetric);
        for (k) |v| try std.testing.expect(std.math.isFinite(v) and v >= 0.0);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), k[2], 1e-14);
        try std.testing.expectApproxEqAbs(k[0], k[4], 1e-14);
        try std.testing.expectApproxEqAbs(k[1], k[3], 1e-14);
    }

    // 4. Singleton windows consistently return [1.0], and 1-tap windowed lowpass returns [1.0]
    var one: [1]f64 = undefined;
    inline for (.{ Symmetry.symmetric, Symmetry.periodic }) |sym| {
        hann(f64, &one, sym);
        try std.testing.expectEqual(@as(f64, 1.0), one[0]);
        hamming(f64, &one, sym);
        try std.testing.expectEqual(@as(f64, 1.0), one[0]);
        blackman(f64, &one, sym);
        try std.testing.expectEqual(@as(f64, 1.0), one[0]);
        blackmanHarris(f64, &one, sym);
        try std.testing.expectEqual(@as(f64, 1.0), one[0]);
        flatTop(f64, &one, sym);
        try std.testing.expectEqual(@as(f64, 1.0), one[0]);
        kaiser(f64, &one, 6.0, sym);
        try std.testing.expectEqual(@as(f64, 1.0), one[0]);
        gaussian(f64, &one, 0.4, sym);
        try std.testing.expectEqual(@as(f64, 1.0), one[0]);
        tukey(f64, &one, 0.5, sym);
        try std.testing.expectEqual(@as(f64, 1.0), one[0]);
    }
    dolphChebyshev(f64, &one, 60.0);
    try std.testing.expectEqual(@as(f64, 1.0), one[0]);

    designLowpass(f64, &one, 0.2, .hann, 0.0);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), one[0], 1e-15);

    // 5. Empty and even-length designHighpass / designBandstop / designHilbert are safe without UB
    var empty: [0]f64 = .{};
    designHighpass(f64, &empty, 0.2, .hann, 0.0);
    designBandstop(f64, &empty, 0.1, 0.3, .hann, 0.0);
    designHilbert(f64, &empty, .hamming, 0.0);

    var hp8: [8]f64 = @splat(1.0);
    designHighpass(f64, &hp8, 0.2, .hann, 0.0);
    for (hp8) |v| try std.testing.expectEqual(@as(f64, 0.0), v);

    var bs8: [8]f64 = @splat(1.0);
    designBandstop(f64, &bs8, 0.1, 0.3, .hann, 0.0);
    for (bs8) |v| try std.testing.expectEqual(@as(f64, 0.0), v);

    var hilb8: [8]f64 = undefined;
    designHilbert(f64, &hilb8, .hamming, 0.0);
    for (0..4) |i| {
        try std.testing.expect(std.math.isFinite(hilb8[i]) and hilb8[i] != 0.0);
        try std.testing.expectApproxEqAbs(-hilb8[i], hilb8[7 - i], 1e-14);
    }

    designHilbert(f64, &one, .hamming, 0.0);
    try std.testing.expectEqual(@as(f64, 0.0), one[0]);
}

test "window: besselJ0 high-accuracy crossover & large-x phase, extreme Dolph-Chebyshev, large Lagrange, and fractional-delay Hann endpoint" {
    // 1. besselJ0 < 1e-13 accuracy across crossover and large-argument phase preservation
    try std.testing.expectApproxEqAbs(@as(f64, -0.003938623731759335), besselJ0(14.95), 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, -0.014224472826780772), besselJ0(15.0), 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, -0.17489907398362919), besselJ0(16.0), 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, -0.18927494697794450), besselJ0(16.2), 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 0.16702466434058316), besselJ0(20.0), 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 0.16695774938738481), besselJ0(20.001), 1e-14);
    // Large arguments where naive (ax - pi/4) loses pi/4 phase completely
    try std.testing.expectApproxEqAbs(@as(f64, 1.0167125050040682e-7), besselJ0(1e12), 1e-15);
    try std.testing.expectApproxEqAbs(@as(f64, -6.6982652036804528e-8), besselJ0(1e14), 1e-15);
    try std.testing.expectApproxEqAbs(@as(f64, 8.6614276809216768e-10), besselJ0(1e16), 1e-15);
    try std.testing.expectApproxEqAbs(@as(f64, -4.9343870367901409e-10), besselJ0(1e18), 1e-15);
    try std.testing.expect(std.math.isFinite(besselJ0(1e308)));

    // 2. dolphChebyshev guards extreme attenuation without NaN/Inf overflow
    inline for (.{ 300.0, 1e4, 1e308 }) |atten| {
        var d: [65]f64 = undefined;
        dolphChebyshev(f64, &d, atten);
        for (d) |v| try std.testing.expect(std.math.isFinite(v));
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), d[32], 1e-12);
        try std.testing.expectApproxEqAbs(d[0], d[64], 1e-12);
    }

    // 3. designFractionalDelayLagrange handles large tap counts (n = 200) without factorial overflow
    {
        var lag: [200]f64 = undefined;
        designFractionalDelayLagrange(f64, &lag, 100.5);
        var sum: f64 = 0.0;
        for (lag) |v| {
            try std.testing.expect(std.math.isFinite(v));
            sum += v;
        }
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), sum, 1e-12);

        designFractionalDelayLagrange(f64, &lag, 100.0);
        for (lag, 0..) |v, idx| {
            try std.testing.expectEqual(if (idx == 100) @as(f64, 1.0) else @as(f64, 0.0), v);
        }
    }

    // 4. designFractionalDelaySinc avoids normalizing residual floating-point noise when window zeroes endpoint
    {
        var fd: [9]f64 = undefined;
        designFractionalDelaySinc(f64, &fd, 0.0, .hann, 0.0);
        for (fd) |v| try std.testing.expectEqual(@as(f64, 0.0), v);

        designFractionalDelaySinc(f64, &fd, 8.0, .hann, 0.0);
        for (fd) |v| try std.testing.expectEqual(@as(f64, 0.0), v);

        designFractionalDelaySinc(f64, &fd, 1e-15, .hann, 0.0);
        for (fd) |v| try std.testing.expectEqual(@as(f64, 0.0), v);

        designFractionalDelaySinc(f64, &fd, 4.0, .hann, 0.0);
        for (fd, 0..) |v, idx| {
            try std.testing.expectEqual(if (idx == 4) @as(f64, 1.0) else @as(f64, 0.0), v);
        }
    }
}
