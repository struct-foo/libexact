//! Correlation, Synchronization, Peak Detection, and Frequency Estimation (`libexact.dsp.corr`).
//!
//! Freestanding, zero-allocation primitives underpinning OFDM, CSS, FSK, and
//! preamble synchronization:
//! - Autocorrelation (raw, biased, unbiased)
//! - Direct & FFT-accelerated cross-correlation, complex conjugate correlation,
//!   and Cauchy-Schwarz normalized cross-correlation
//! - Streaming `SlidingCorrelator`
//! - Lagged complex products (`x[n] * conj(x[n - lag])`)
//! - Running window energy (`runningWindowEnergy` & stateful `RunningEnergy`)
//! - Peak detection, parabolic/quadratic, Quinn, and Jacobsen sub-bin interpolation
//! - Phase difference and instantaneous frequency estimation
//!
//! Example:
//! ```zig
//! const corr = libexact.dsp.corr;
//! const pp = corr.parabolicPeak(f64, 8.4375, 9.9375, 9.4375);
//! try std.testing.expectApproxEqAbs(@as(f64, 0.25), pp.delta, 1e-12);
//! try std.testing.expectApproxEqAbs(@as(f64, 10.0), pp.peak_value, 1e-12);
//!
//! var ring: [4]f64 = undefined;
//! var energy = corr.RunningEnergy(f64).init(&ring);
//! try std.testing.expectApproxEqAbs(@as(f64, 4.0), energy.step(2.0), 1e-12);
//! try std.testing.expectApproxEqAbs(@as(f64, 13.0), energy.step(3.0), 1e-12);
//! ```

const std = @import("std");
const types = @import("types.zig");
const vec = @import("vec.zig");
const fft = @import("fft.zig");

const Complex = types.Complex;

/// Periodic exact recomputation interval (in samples) for incremental sliding
/// window energy accumulators (`RunningEnergy`, `runningWindowEnergy`, and `correlateNormalized`).
/// Recomputing the exact sum every 4096 steps (and immediately on catastrophic cancellation)
/// eliminates unbounded floating-point cancellation drift.
pub const RUNNING_ENERGY_RESYNC_PERIOD: u32 = 4096;

/// Relative magnitude drop ratio triggering immediate compensated recomputation in
/// sliding window energy trackers when catastrophic cancellation occurs.
const ENERGY_CANCEL_RATIO: f64 = 1e-4;

/// Safe unscaled magnitude bounds in `f64` where `x^2` and `ex * ey` stay far from
/// overflow (`1e308`) and underflow (`2.2e-308`).
const SAFE_UNSCALED_HI: f64 = 1e130;
const SAFE_UNSCALED_LO: f64 = 1e-130;
const SAFE_UNSCALED_ENERGY_HI: f64 = 1e260;
const SAFE_UNSCALED_ENERGY_LO: f64 = 1e-260;
/// Minimum unscaled `f64` dot component magnitude below which sub-unit windows fall back
/// to max-abs scaled coordinates so near-orthogonal tiny products cannot underflow.
const SAFE_UNSCALED_DOT_LO: f64 = 1e-270;

/// Minimum denominator magnitude guarding 3-point sub-bin peak interpolators
/// against flat or zero-energy degenerate neighborhoods.
const PEAK_DENOM_EPS: f64 = 1e-30;

/// Minimum `|1 - alpha|` denominator threshold in Quinn's first estimator.
const QUINN_DENOM_EPS: f64 = 1e-12;

comptime {
    std.debug.assert(RUNNING_ENERGY_RESYNC_PERIOD > 0);
    std.debug.assert(PEAK_DENOM_EPS > 0.0);
    std.debug.assert(QUINN_DENOM_EPS > 0.0);
}

pub const AutoCorrScale = enum(u8) {
    raw = 0,
    biased = 1,
    unbiased = 2,
};

// =============================================================================
// Autocorrelation & Cross-Correlation
// =============================================================================

/// Non-negative lag autocorrelation `dst[lag] = sum_{n=0}^{N-1-lag} x[n + lag] * conj(x[n])`
/// for `lag = 0..dst.len - 1` (`dst.len <= x.len`).
pub fn autocorrelate(comptime SampleT: type, dst: []SampleT, x: []const SampleT, scaling: AutoCorrScale) void {
    std.debug.assert(dst.len <= x.len);
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    const T = if (is_c) SampleT.Scalar else SampleT;
    comptime std.debug.assert(types.isFloat(T));
    const n = x.len;
    for (0..dst.len) |lag| {
        const count = n - lag;
        const raw = if (comptime is_c)
            vec.complexDotConj(T, x[lag..n], x[0..count])
        else
            vec.dot(T, x[lag..n], x[0..count]);

        const denom: T = switch (scaling) {
            .raw => 1.0,
            .biased => @floatFromInt(n),
            .unbiased => @floatFromInt(count),
        };
        dst[lag] = if (comptime is_c) raw.scale(@as(T, 1.0) / denom) else raw / denom;
    }
}

/// Cross-correlation (valid lags `0..x.len - y.len`): `dst[k] = sum_n x[k + n] * conj(y[n])`.
pub fn correlateValid(comptime SampleT: type, dst: []SampleT, x: []const SampleT, y: []const SampleT) void {
    if (x.len < y.len or y.len == 0) return;
    const out_n = x.len - y.len + 1;
    std.debug.assert(dst.len == out_n);
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    const T = if (is_c) SampleT.Scalar else SampleT;
    comptime std.debug.assert(types.isFloat(T));
    for (0..out_n) |k| {
        dst[k] = if (comptime is_c)
            vec.complexDotConj(T, x[k .. k + y.len], y)
        else
            vec.dot(T, x[k .. k + y.len], y);
    }
}

/// Full linear cross-correlation of length `x.len + y.len - 1`:
/// `dst[idx] = sum_n x[n + lag] * conj(y[n])` where `lag = idx - (y.len - 1)`.
pub fn correlateFull(comptime SampleT: type, dst: []SampleT, x: []const SampleT, y: []const SampleT) void {
    if (x.len == 0 or y.len == 0) return;
    const out_n = x.len + y.len - 1;
    std.debug.assert(dst.len == out_n);
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    const y_off: usize = y.len - 1;

    for (0..out_n) |idx| {
        const neg_lag = idx < y_off;
        const shift: usize = if (neg_lag) y_off - idx else idx - y_off;
        const n_lo: usize = if (neg_lag) shift else 0;
        const n_hi: usize = if (neg_lag)
            @min(y.len, shift +| x.len)
        else
            @min(y.len, x.len -| shift);
        if (comptime is_c) {
            var acc = SampleT.zero();
            var n = n_lo;
            while (n < n_hi) : (n += 1) {
                const xi: usize = if (neg_lag) n - shift else n + shift;
                acc = acc.add(x[xi].mulConj(y[n]));
            }
            dst[idx] = acc;
        } else {
            var acc: SampleT = 0;
            var n = n_lo;
            while (n < n_hi) : (n += 1) {
                const xi: usize = if (neg_lag) n - shift else n + shift;
                acc = @mulAdd(SampleT, x[xi], y[n], acc);
            }
            dst[idx] = acc;
        }
    }
}

/// Complex conjugate correlation (alias for `correlateValid` on `Complex(T)`).
pub fn correlateConj(comptime T: type, dst: []Complex(T), x: []const Complex(T), y: []const Complex(T)) void {
    correlateValid(Complex(T), dst, x, y);
}

/// Widen a real or complex sample to `f64` BEFORE squaring so `f32`/`f16` inputs
/// cannot overflow intermediate products (e.g. `Cf32(1e20, 0)` -> `1e40`).
inline fn sampleEnergyF64(comptime SampleT: type, s: SampleT) f64 {
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    if (comptime is_c) {
        const re: f64 = @floatCast(s.re);
        const im: f64 = @floatCast(s.im);
        return re * re + im * im;
    } else {
        const v: f64 = @floatCast(s);
        return v * v;
    }
}

/// Return max absolute component in `f64`, propagating `NaN` explicitly and returning
/// `+inf` if any component is infinite (and none is `NaN`).
fn sliceMaxAbsF64(comptime SampleT: type, xs: []const SampleT) f64 {
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    var max_v: f64 = 0.0;
    var has_inf = false;
    for (xs) |s| {
        if (comptime is_c) {
            const re: f64 = @floatCast(s.re);
            const im: f64 = @floatCast(s.im);
            if (std.math.isNan(re) or std.math.isNan(im)) return std.math.nan(f64);
            if (std.math.isInf(re) or std.math.isInf(im)) {
                has_inf = true;
                continue;
            }
            const m = @max(@abs(re), @abs(im));
            if (m > max_v) max_v = m;
        } else {
            const v: f64 = @floatCast(s);
            if (std.math.isNan(v)) return std.math.nan(f64);
            if (std.math.isInf(v)) {
                has_inf = true;
                continue;
            }
            const a = @abs(v);
            if (a > max_v) max_v = a;
        }
    }
    return if (has_inf) std.math.inf(f64) else max_v;
}

/// Neumaier compensated sum over a slice of non-negative `f64` energies,
/// explicitly propagating `NaN` and `+inf` (including finite sum overflow) without
/// `inf - inf` compensation `NaN` or `@max(0.0, NaN) -> 0.0` clamping.
fn neumaierSumF64(xs: []const f64) f64 {
    var sum: f64 = 0.0;
    var comp: f64 = 0.0;
    var has_inf = false;
    for (xs) |v| {
        if (std.math.isNan(v)) return std.math.nan(f64);
        if (std.math.isInf(v)) {
            has_inf = true;
            continue;
        }
        if (has_inf) continue;
        const t = sum + v;
        if (std.math.isInf(t)) {
            has_inf = true;
            continue;
        }
        if (@abs(sum) >= @abs(v)) {
            comp += (sum - t) + v;
        } else {
            comp += (v - t) + sum;
        }
        sum = t;
    }
    if (has_inf) return std.math.inf(f64);
    const total = sum + comp;
    if (std.math.isNan(total)) return total;
    return if (total < 0.0) 0.0 else total;
}

/// Neumaier compensated energy sum `sum |xs[i]|^2` in widened `f64`,
/// explicitly propagating `NaN` and `+inf` (including finite squaring/sum overflow).
fn neumaierEnergyF64(comptime SampleT: type, xs: []const SampleT) f64 {
    var sum: f64 = 0.0;
    var comp: f64 = 0.0;
    var has_inf = false;
    for (xs) |s| {
        const v = sampleEnergyF64(SampleT, s);
        if (std.math.isNan(v)) return std.math.nan(f64);
        if (std.math.isInf(v)) {
            has_inf = true;
            continue;
        }
        if (has_inf) continue;
        const t = sum + v;
        if (std.math.isInf(t)) {
            has_inf = true;
            continue;
        }
        if (@abs(sum) >= @abs(v)) {
            comp += (sum - t) + v;
        } else {
            comp += (v - t) + sum;
        }
        sum = t;
    }
    if (has_inf) return std.math.inf(f64);
    const total = sum + comp;
    if (std.math.isNan(total)) return total;
    return if (total < 0.0) 0.0 else total;
}

/// Normalized cross-correlation over valid lags:
/// `dst[k] = (sum_n x[k+n]*conj(y[n])) / sqrt(sum |x[k+n]|^2 * sum |y[n]|^2)`.
/// Guards zero/low-energy windows by testing the actual denominator
/// `sqrt(sum |x[k+n]|^2 * sum |y[n]|^2) > min_energy`, using wide `f64` accumulation
/// and division-based max-abs scaling to avoid overflow or underflow for all finite inputs.
/// Propagates `NaN` and non-finite operands cleanly.
pub fn correlateNormalized(
    comptime SampleT: type,
    dst: []SampleT,
    x: []const SampleT,
    y: []const SampleT,
    min_energy: f64,
) void {
    std.debug.assert(min_energy >= 0.0 and std.math.isFinite(min_energy));
    if (x.len < y.len or y.len == 0) return;
    const out_n = x.len - y.len + 1;
    std.debug.assert(dst.len == out_n);
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    const T = if (is_c) SampleT.Scalar else SampleT;
    comptime std.debug.assert(types.isFloat(T));
    const zero_val: SampleT = if (comptime is_c) SampleT.zero() else 0;
    const nan_val: SampleT = if (comptime is_c) SampleT.init(std.math.nan(T), std.math.nan(T)) else std.math.nan(T);

    // Check template scale: propagate non-finite template as NaN, zero template as zero.
    const scale_y = sliceMaxAbsF64(SampleT, y);
    if (std.math.isNan(scale_y) or std.math.isInf(scale_y)) {
        @memset(dst, nan_val);
        return;
    }
    if (!(scale_y > 0.0)) {
        @memset(dst, zero_val);
        return;
    }
    // Divide directly by `scale_y` (never `1.0 / scale_y`, which overflows for subnormals).
    var ey_scaled: f64 = 0.0;
    for (y) |yv| {
        if (comptime is_c) {
            const yr = @as(f64, @floatCast(yv.re)) / scale_y;
            const yi = @as(f64, @floatCast(yv.im)) / scale_y;
            ey_scaled += yr * yr + yi * yi;
        } else {
            const yv_s = @as(f64, @floatCast(yv)) / scale_y;
            ey_scaled += yv_s * yv_s;
        }
    }
    if (!(ey_scaled > 0.0) or !std.math.isFinite(ey_scaled)) {
        @memset(dst, zero_val);
        return;
    }
    const norm_y_scaled = @sqrt(ey_scaled);
    const norm_y = scale_y * norm_y_scaled;
    const y_unscaled_safe = (scale_y >= SAFE_UNSCALED_LO and scale_y <= SAFE_UNSCALED_HI and
        std.math.isFinite(norm_y) and norm_y <= SAFE_UNSCALED_HI);

    // Maintain O(1) widened sliding window energy of `x[k .. k + y.len]` with subtract-first
    // update, immediate cancellation/non-finite recompute, and periodic exact resync.
    var ex: f64 = neumaierEnergyF64(SampleT, x[0..y.len]);
    var steps_since_sync: u32 = 0;

    for (0..out_n) |k| {
        const win = x[k .. k + y.len];
        if (k > 0) {
            steps_since_sync += 1;
            const old_ex = ex;
            const old_e = sampleEnergyF64(SampleT, x[k - 1]);
            const new_e = sampleEnergyF64(SampleT, x[k + y.len - 1]);
            const raw_next = (old_ex - old_e) + new_e;
            const mag_scale = old_ex + old_e + new_e;
            if (steps_since_sync >= RUNNING_ENERGY_RESYNC_PERIOD or
                !std.math.isFinite(raw_next) or
                !std.math.isFinite(old_ex) or
                !std.math.isFinite(old_e) or
                !std.math.isFinite(new_e) or
                (mag_scale > 0.0 and raw_next < ENERGY_CANCEL_RATIO * mag_scale))
            {
                steps_since_sync = 0;
                ex = neumaierEnergyF64(SampleT, win);
            } else {
                ex = if (raw_next < 0.0) 0.0 else raw_next;
            }
        }

        const fast_ok = y_unscaled_safe and
            std.math.isFinite(ex) and
            ex > SAFE_UNSCALED_ENERGY_LO and
            ex < SAFE_UNSCALED_ENERGY_HI;

        if (fast_ok) {
            const denom = @sqrt(ex) * norm_y;
            if (!(denom > min_energy)) {
                dst[k] = zero_val;
                continue;
            }
            if (comptime is_c) {
                const num = vec.complexDotConjWide(T, f64, win, y);
                // Guard near-orthogonal tiny-vector dot underflow when `denom < 1.0`.
                const dot_safe = (comptime T != f64) or denom >= 1.0 or
                    (@abs(num.re) >= SAFE_UNSCALED_DOT_LO and @abs(num.im) >= SAFE_UNSCALED_DOT_LO);
                if (dot_safe) {
                    dst[k] = SampleT.init(@floatCast(num.re / denom), @floatCast(num.im / denom));
                    continue;
                }
            } else {
                const num = vec.dotWide(T, f64, win, y);
                const dot_safe = (comptime T != f64) or denom >= 1.0 or @abs(num) >= SAFE_UNSCALED_DOT_LO;
                if (dot_safe) {
                    dst[k] = @floatCast(num / denom);
                    continue;
                }
            }
        }

        // Division-based max-abs scaled wide path: handles extreme f64 magnitudes (5e-324 .. 1e308),
        // near-orthogonal tiny vectors, zero windows, and non-finite inputs cleanly.
        const scale_x = sliceMaxAbsF64(SampleT, win);
        if (std.math.isNan(scale_x) or std.math.isInf(scale_x)) {
            dst[k] = nan_val;
            continue;
        }
        if (!(scale_x > 0.0)) {
            dst[k] = zero_val;
            continue;
        }
        var ex_scaled: f64 = 0.0;
        var dot_re: f64 = 0.0;
        var dot_im: f64 = 0.0;
        for (win, y) |xv, yv| {
            if (comptime is_c) {
                const xr = @as(f64, @floatCast(xv.re)) / scale_x;
                const xi = @as(f64, @floatCast(xv.im)) / scale_x;
                const yr = @as(f64, @floatCast(yv.re)) / scale_y;
                const yi = @as(f64, @floatCast(yv.im)) / scale_y;
                ex_scaled += xr * xr + xi * xi;
                dot_re += xr * yr + xi * yi;
                dot_im += xi * yr - xr * yi;
            } else {
                const xs = @as(f64, @floatCast(xv)) / scale_x;
                const ys = @as(f64, @floatCast(yv)) / scale_y;
                ex_scaled += xs * xs;
                dot_re += xs * ys;
            }
        }
        const denom_scaled = @sqrt(ex_scaled) * norm_y_scaled;
        if (min_energy > 0.0) {
            // Order multiplication to pull the smaller scale up before multiplying by the larger.
            const true_denom = if (scale_x < scale_y)
                (scale_x * denom_scaled) * scale_y
            else
                (scale_y * denom_scaled) * scale_x;
            if (!(true_denom > min_energy)) {
                dst[k] = zero_val;
                continue;
            }
        }
        if (comptime is_c) {
            dst[k] = SampleT.init(@floatCast(dot_re / denom_scaled), @floatCast(dot_im / denom_scaled));
        } else {
            dst[k] = @floatCast(dot_re / denom_scaled);
        }
    }
}

/// FFT-accelerated full cross-correlation (`dst.len == x.len + y.len - 1`).
/// Requires `plan.n >= ceilPow2(x.len + y.len - 1)` and `scratch.len >= 2 * plan.n + FftPlan(T).scratchLen(plan.n)`.
pub fn correlateFft(
    comptime T: type,
    plan: *const fft.FftPlan(T),
    dst: []Complex(T),
    x: []const Complex(T),
    y: []const Complex(T),
    scratch: []Complex(T),
) void {
    std.debug.assert(x.len > 0 and y.len > 0);
    const out_n = x.len + y.len - 1;
    std.debug.assert(dst.len == out_n and plan.n >= out_n);
    const n_fft = plan.n;
    const sub_scr = fft.FftPlan(T).scratchLen(n_fft);
    std.debug.assert(scratch.len >= 2 * n_fft + sub_scr);

    const fx = scratch[0..n_fft];
    const fy = scratch[n_fft .. 2 * n_fft];
    const scr = scratch[2 * n_fft .. 2 * n_fft + sub_scr];

    @memcpy(fx[0..x.len], x);
    @memset(fx[x.len..n_fft], Complex(T).zero());
    // Time-reverse & conjugate y so linear convolution equals full cross-correlation!
    for (0..y.len) |k| fy[k] = y[y.len - 1 - k].conj();
    @memset(fy[y.len..n_fft], Complex(T).zero());

    plan.forward(fx, fx, scr);
    plan.forward(fy, fy, scr);
    vec.complexMul(T, fx, fx, fy);
    plan.inverse(fx, fx, scr);
    @memcpy(dst, fx[0..out_n]);
}

/// Streaming zero-allocation sliding complex correlator against a fixed template.
pub fn SlidingCorrelator(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        template: []const C,
        /// Caller-provided double-length history buffer of size `2 * template.len`.
        history: []C,
        pos: usize = 0,

        pub fn historyLen(template_len: usize) usize {
            std.debug.assert(template_len > 0);
            return 2 * template_len;
        }

        pub fn init(template: []const C, history: []C) Self {
            std.debug.assert(template.len > 0 and history.len >= 2 * template.len);
            var self = Self{
                .template = template,
                .history = history[0 .. 2 * template.len],
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.history, C.zero());
            self.pos = 0;
        }

        pub fn step(self: *Self, x: C) C {
            const n = self.template.len;
            self.history[self.pos] = x;
            self.history[self.pos + n] = x;
            const win = self.history[self.pos + 1 .. self.pos + 1 + n];
            self.pos += 1;
            if (self.pos == n) self.pos = 0;
            return vec.complexDotConj(T, win, self.template);
        }

        pub fn process(self: *Self, dst: []C, src: []const C) void {
            std.debug.assert(dst.len == src.len);
            for (dst, src) |*d, s| d.* = self.step(s);
        }
    };
}

// =============================================================================
// Lagged Complex Products & Running Window Energy
// =============================================================================

/// Compute lagged complex conjugate products `dst[n] = x[n + lag] * conj(x[n])`
/// for `n = 0 .. x.len - lag - 1` (Schmidl-Cox OFDM / cyclic prefix sync core).
pub fn laggedComplexProduct(comptime T: type, dst: []Complex(T), x: []const Complex(T), lag: usize) void {
    if (lag >= x.len) return;
    const n = x.len - lag;
    std.debug.assert(dst.len == n);
    vec.complexMulConj(T, dst, x[lag..x.len], x[0..n]);
}

/// O(N) stateless running window energy `dst[i] = sum_{k=max(0, i+1-win)..i} |x[k]|^2`,
/// widening components to `f64` before squaring and recomputing via Neumaier summation
/// on catastrophic cancellation or every `RUNNING_ENERGY_RESYNC_PERIOD` steps.
pub fn runningWindowEnergy(comptime SampleT: type, dst: []f64, x: []const SampleT, window_len: usize) void {
    std.debug.assert(dst.len == x.len and window_len >= 1);
    var acc: f64 = 0.0;
    var steps_since_sync: u32 = 0;
    for (0..x.len) |i| {
        const old_acc = acc;
        const old_e: f64 = if (i >= window_len) sampleEnergyF64(SampleT, x[i - window_len]) else 0.0;
        const new_e: f64 = sampleEnergyF64(SampleT, x[i]);
        const raw_next = (old_acc - old_e) + new_e;
        const mag_scale = old_acc + old_e + new_e;
        steps_since_sync += 1;
        if (steps_since_sync >= RUNNING_ENERGY_RESYNC_PERIOD or
            !std.math.isFinite(raw_next) or
            !std.math.isFinite(old_acc) or
            !std.math.isFinite(old_e) or
            !std.math.isFinite(new_e) or
            (mag_scale > 0.0 and raw_next < ENERGY_CANCEL_RATIO * mag_scale))
        {
            steps_since_sync = 0;
            const win_start = if (i + 1 >= window_len) i + 1 - window_len else 0;
            acc = neumaierEnergyF64(SampleT, x[win_start .. i + 1]);
        } else {
            acc = if (raw_next < 0.0) 0.0 else raw_next;
        }
        dst[i] = acc;
    }
}

/// Stateful O(1)-per-sample running window energy tracker with widened `f64` squaring,
/// immediate cancellation recomputation, and periodic exact resync every
/// `RUNNING_ENERGY_RESYNC_PERIOD` samples to eliminate cancellation drift.
///
/// Example:
/// ```zig
/// var ring: [3]f64 = undefined;
/// var re = libexact.dsp.corr.RunningEnergy(f64).init(&ring);
/// _ = re.step(1.0);
/// _ = re.step(2.0);
/// _ = re.step(3.0);
/// try std.testing.expectApproxEqAbs(@as(f64, 13.0), re.step(0.0), 1e-12);
/// ```
pub fn RunningEnergy(comptime SampleT: type) type {
    return struct {
        const Self = @This();

        ring: []f64,
        pos: usize = 0,
        acc: f64 = 0.0,
        steps: usize = 0,

        pub fn init(ring_buf: []f64) Self {
            std.debug.assert(ring_buf.len > 0);
            var self = Self{ .ring = ring_buf };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.ring, 0.0);
            self.pos = 0;
            self.acc = 0.0;
            self.steps = 0;
        }

        pub fn step(self: *Self, x: SampleT) f64 {
            const e = sampleEnergyF64(SampleT, x);
            const old = self.ring[self.pos];
            self.ring[self.pos] = e;
            self.pos += 1;
            if (self.pos == self.ring.len) self.pos = 0;
            self.steps += 1;
            const old_acc = self.acc;
            const raw_next = (old_acc - old) + e;
            const mag_scale = old_acc + old + e;
            if (self.steps >= RUNNING_ENERGY_RESYNC_PERIOD or
                !std.math.isFinite(raw_next) or
                !std.math.isFinite(old_acc) or
                !std.math.isFinite(old) or
                !std.math.isFinite(e) or
                (mag_scale > 0.0 and raw_next < ENERGY_CANCEL_RATIO * mag_scale))
            {
                self.steps = 0;
                self.acc = neumaierSumF64(self.ring);
            } else {
                self.acc = if (raw_next < 0.0) 0.0 else raw_next;
            }
            std.debug.assert(std.math.isNan(self.acc) or self.acc >= 0.0);
            return self.acc;
        }
    };
}

// =============================================================================
// Peak Detection & Sub-Bin Peak Interpolation
// =============================================================================

pub fn Peak(comptime T: type) type {
    return struct {
        index: usize,
        value: T,
    };
}

/// Detect local maxima `x[i] >= threshold` with minimum separation `min_distance`.
/// Writes up to `out_peaks.len` peaks into `out_peaks` and returns the count written.
pub fn findPeaks(
    comptime T: type,
    out_peaks: []Peak(T),
    x: []const T,
    threshold: T,
    min_distance: usize,
) usize {
    if (x.len == 0 or out_peaks.len == 0) return 0;
    const min_d = @max(@as(usize, 1), min_distance);
    var count: usize = 0;
    var i: usize = 0;
    while (i < x.len) : (i += 1) {
        const v = x[i];
        if (!(v >= threshold)) continue;
        const left_ok = (i == 0) or (v >= x[i - 1]);
        const right_ok = (i + 1 == x.len) or (v > x[i + 1]);
        if (!left_ok or !right_ok) continue;

        if (count > 0 and i - out_peaks[count - 1].index < min_d) {
            if (v > out_peaks[count - 1].value) {
                out_peaks[count - 1] = .{ .index = i, .value = v };
            }
        } else {
            if (count >= out_peaks.len) break;
            out_peaks[count] = .{ .index = i, .value = v };
            count += 1;
        }
    }
    return count;
}

pub fn ParabolicPeakResult(comptime T: type) type {
    return struct {
        /// Fractional bin offset `delta in [-0.5, 0.5]`.
        delta: T,
        /// Interpolated peak amplitude at `k + delta`.
        peak_value: T,
    };
}

/// Parabolic (3-point quadratic) sub-bin peak interpolation given `(y[k-1], y[k], y[k+1])`.
/// Scale-invariant across all finite magnitudes via max-abs normalization.
pub fn parabolicPeak(comptime T: type, y_minus: T, y_zero: T, y_plus: T) ParabolicPeakResult(T) {
    comptime std.debug.assert(types.isFloat(T));
    const scale = @max(@abs(y_minus), @max(@abs(y_zero), @abs(y_plus)));
    if (!(scale > 0.0) or !std.math.isFinite(scale)) {
        return .{ .delta = 0, .peak_value = y_zero };
    }
    const ym = y_minus / scale;
    const yz = y_zero / scale;
    const yp = y_plus / scale;
    const denom = ym - @as(T, 2.0) * yz + yp;
    if (@abs(denom) <= @as(T, @floatCast(PEAK_DENOM_EPS)) or !std.math.isFinite(denom)) {
        return .{ .delta = 0, .peak_value = y_zero };
    }
    const delta = std.math.clamp(@as(T, 0.5) * (ym - yp) / denom, @as(T, -0.5), @as(T, 0.5));
    const peak_val = (yz - @as(T, 0.25) * (ym - yp) * delta) * scale;
    std.debug.assert(delta >= -0.5 and delta <= 0.5);
    return .{ .delta = delta, .peak_value = peak_val };
}

/// Jacobsen complex FFT sub-bin frequency offset estimator (`delta in [-0.5, 0.5]`).
/// Uses complex bins `(X[k-1], X[k], X[k+1])`: `delta = -Re((X[k+1] - X[k-1]) / (2*X[k] - X[k-1] - X[k+1]))`.
/// Scale-invariant across all finite magnitudes via max-abs normalization.
pub fn interpolatePeakJacobsen(comptime T: type, x_minus: Complex(T), x_zero: Complex(T), x_plus: Complex(T)) T {
    comptime std.debug.assert(types.isFloat(T));
    const scale = @max(
        @max(@abs(x_minus.re), @abs(x_minus.im)),
        @max(@max(@abs(x_zero.re), @abs(x_zero.im)), @max(@abs(x_plus.re), @abs(x_plus.im))),
    );
    if (!(scale > 0.0) or !std.math.isFinite(scale)) return 0;
    const xm = Complex(T).init(x_minus.re / scale, x_minus.im / scale);
    const xz = Complex(T).init(x_zero.re / scale, x_zero.im / scale);
    const xp = Complex(T).init(x_plus.re / scale, x_plus.im / scale);
    const num = xp.sub(xm);
    const den = xz.scale(2.0).sub(xm).sub(xp);
    if (den.magSq() <= @as(T, @floatCast(PEAK_DENOM_EPS))) return 0;
    const q = num.div(den);
    if (!std.math.isFinite(q.re)) return 0;
    return std.math.clamp(-q.re, @as(T, -0.5), @as(T, 0.5));
}

/// Quinn's first complex FFT sub-bin frequency offset estimator (`delta in [-0.5, 0.5]`).
/// Scale-invariant across all finite magnitudes via max-abs normalization.
pub fn interpolatePeakQuinn(comptime T: type, x_minus: Complex(T), x_zero: Complex(T), x_plus: Complex(T)) T {
    comptime std.debug.assert(types.isFloat(T));
    const scale = @max(
        @max(@abs(x_minus.re), @abs(x_minus.im)),
        @max(@max(@abs(x_zero.re), @abs(x_zero.im)), @max(@abs(x_plus.re), @abs(x_plus.im))),
    );
    if (!(scale > 0.0) or !std.math.isFinite(scale)) return 0;
    const xm = Complex(T).init(x_minus.re / scale, x_minus.im / scale);
    const xz = Complex(T).init(x_zero.re / scale, x_zero.im / scale);
    const xp = Complex(T).init(x_plus.re / scale, x_plus.im / scale);
    if (xz.magSq() <= @as(T, @floatCast(PEAK_DENOM_EPS))) return 0;
    const ap = xp.div(xz).re;
    const am = xm.div(xz).re;
    const eps: T = @floatCast(QUINN_DENOM_EPS);
    const dp = if (@abs(@as(T, 1.0) - ap) > eps) -ap / (@as(T, 1.0) - ap) else 0;
    const dm = if (@abs(@as(T, 1.0) - am) > eps) am / (@as(T, 1.0) - am) else 0;
    const delta = if (dp > 0 and dm > 0) dp else dm;
    return std.math.clamp(delta, @as(T, -0.5), @as(T, 0.5));
}

// =============================================================================
// Phase Difference & Instantaneous Frequency Estimation
// =============================================================================

/// Phase difference `dst[n] = arg(x[n + lag] * conj(x[n])) in [-pi, pi]` for `n = 0..x.len - lag - 1`.
pub fn phaseDiff(comptime T: type, dst: []T, x: []const Complex(T), lag: usize) void {
    comptime std.debug.assert(types.isFloat(T));
    if (lag >= x.len) return;
    const n = x.len - lag;
    std.debug.assert(dst.len == n);
    for (0..n) |i| {
        dst[i] = x[i + lag].mulConj(x[i]).phase();
    }
}

/// Instantaneous frequency in Hz: `dst[n] = arg(x[n+1] * conj(x[n])) * sample_rate / (2*pi)`.
pub fn instantaneousFreq(comptime T: type, dst: []T, x: []const Complex(T), sample_rate_hz: T) void {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(sample_rate_hz > 0.0 and std.math.isFinite(sample_rate_hz));
    if (x.len <= 1) return;
    const n = x.len - 1;
    std.debug.assert(dst.len == n);
    const scale_hz: T = sample_rate_hz / @as(T, std.math.tau);
    for (0..n) |i| {
        dst[i] = x[i + 1].mulConj(x[i]).phase() * scale_hz;
    }
}

test "corr: direct vs FFT correlation, normalized peak, parabolic/Jacobsen/Quinn, instFreq" {
    const alloc = std.testing.allocator;

    // 1. Direct full cross-correlation matches FFT cross-correlation
    var x: [24]types.Cf32 = undefined;
    var y: [9]types.Cf32 = undefined;
    for (0..24) |i| x[i] = types.Cf32.init(@sin(@as(f32, @floatFromInt(i)) * 0.4), @cos(@as(f32, @floatFromInt(i)) * 0.3));
    for (0..9) |i| y[i] = x[7 + i];

    var c_dir: [32]types.Cf32 = undefined;
    var c_fft: [32]types.Cf32 = undefined;
    correlateFull(types.Cf32, &c_dir, &x, &y);

    var plan = try fft.FftPlan(f32).init(alloc, 32);
    defer plan.deinit(alloc);
    var scr: [128]types.Cf32 = undefined;
    correlateFft(f32, &plan, &c_fft, &x, &y, &scr);
    for (0..32) |i| {
        try std.testing.expectApproxEqAbs(c_dir[i].re, c_fft[i].re, 1e-4);
        try std.testing.expectApproxEqAbs(c_dir[i].im, c_fft[i].im, 1e-4);
    }

    // 2. Normalized cross-correlation finds embedded template at lag 7 with |r| == 1.0
    var c_norm: [16]types.Cf32 = undefined;
    correlateNormalized(types.Cf32, &c_norm, &x, &y, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), c_norm[7].re, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), c_norm[7].im, 1e-5);

    // 3. Parabolic peak finds exact vertex of quadratic y = -(x - 0.25)^2 + 10
    const pp = parabolicPeak(f64, 10.0 - 1.25 * 1.25, 10.0 - 0.25 * 0.25, 10.0 - 0.75 * 0.75);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), pp.delta, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), pp.peak_value, 1e-12);

    // 4. Instantaneous frequency recovers exact tone frequency
    var tone: [32]types.Cf32 = undefined;
    for (0..32) |i| tone[i] = types.Cf32.cis(@as(f32, @floatCast(std.math.tau * 150.0 / 1000.0 * @as(f64, @floatFromInt(i)))));
    var ifreq: [31]f32 = undefined;
    instantaneousFreq(f32, &ifreq, &tone, 1000.0);
    for (ifreq) |f| try std.testing.expectApproxEqAbs(@as(f32, 150.0), f, 1e-3);

    // 5. Peak detection
    const sig = [_]f32{ 0.1, 0.8, 0.2, 0.9, 0.1, 0.0, 1.5, 0.4 };
    var pks: [4]Peak(f32) = undefined;
    const np = findPeaks(f32, &pks, &sig, 0.5, 3);
    try std.testing.expectEqual(@as(usize, 2), np);
    try std.testing.expectEqual(@as(usize, 3), pks[0].index);
    try std.testing.expectEqual(@as(usize, 6), pks[1].index);
}

test "corr: correlateNormalized scaling/threshold/cancellation and wide RunningEnergy" {
    // 1. Reciprocal scaling: denom = sqrt(1000^2 * 0.1^2) = 100 > min_energy(1.0) => 1.0
    {
        const x = [_]f64{1000.0};
        const y = [_]f64{0.1};
        var out: [1]f64 = undefined;
        correlateNormalized(f64, &out, &x, &y, 1.0);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), out[0], 1e-12);
    }

    // 2. Overflow-free f32 ([1e20]) and f64 ([1e154]) real & complex self-correlation => 1.0
    {
        const xf32 = [_]f32{1e20};
        var of32: [1]f32 = undefined;
        correlateNormalized(f32, &of32, &xf32, &xf32, 0.0);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), of32[0], 1e-6);

        const cf32 = [_]types.Cf32{types.Cf32.init(1e20, -1e20)};
        var ocf32: [1]types.Cf32 = undefined;
        correlateNormalized(types.Cf32, &ocf32, &cf32, &cf32, 0.0);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), ocf32[0].re, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), ocf32[0].im, 1e-6);

        const xf64 = [_]f64{1e154};
        var of64: [1]f64 = undefined;
        correlateNormalized(f64, &of64, &xf64, &xf64, 0.0);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), of64[0], 1e-12);

        const cf64 = [_]types.Cf64{types.Cf64.init(1e154, 1e154)};
        var ocf64: [1]types.Cf64 = undefined;
        correlateNormalized(types.Cf64, &ocf64, &cf64, &cf64, 0.0);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), ocf64[0].re, 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), ocf64[0].im, 1e-12);

        // Extreme reciprocal f64 scaling (1e200 * 1e-200 = 1.0 > 0.5)
        const xhi = [_]f64{1e200};
        const ylo = [_]f64{1e-200};
        correlateNormalized(f64, &of64, &xhi, &ylo, 0.5);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), of64[0], 1e-12);
    }

    // 3. correlateNormalized & RunningEnergy & runningWindowEnergy recover after cancellation
    {
        const seq = [_]f64{ 1e10, 1.0, 1.0, 1.0, 1.0 };
        const tmpl = [_]f64{1.0};
        var cn_out: [5]f64 = undefined;
        correlateNormalized(f64, &cn_out, &seq, &tmpl, 0.0);
        for (cn_out) |v| try std.testing.expectApproxEqAbs(@as(f64, 1.0), v, 1e-12);

        var ring1: [1]f64 = undefined;
        var re1 = RunningEnergy(f64).init(&ring1);
        _ = re1.step(1e10);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), re1.step(1.0), 1e-12);

        var ring4: [4]f64 = undefined;
        var re4 = RunningEnergy(f64).init(&ring4);
        for (seq[0..4]) |v| _ = re4.step(v);
        try std.testing.expectApproxEqAbs(@as(f64, 4.0), re4.step(seq[4]), 1e-12);

        var rwe: [5]f64 = undefined;
        runningWindowEnergy(f64, &rwe, &seq, 4);
        try std.testing.expectApproxEqAbs(@as(f64, 4.0), rwe[4], 1e-12);
    }

    // 4. Cf32 RunningEnergy and runningWindowEnergy widen before squaring (1e20 -> 1e40)
    {
        var ring: [1]f64 = undefined;
        var rec = RunningEnergy(types.Cf32).init(&ring);
        const e = rec.step(types.Cf32.init(1e20, 0.0));
        try std.testing.expect(std.math.isFinite(e));
        try std.testing.expectApproxEqRel(@as(f64, 1e40), e, 1e-6);

        const cseq = [_]types.Cf32{ types.Cf32.init(1e20, 0.0), types.Cf32.init(3.0, 4.0) };
        var rwe_c: [2]f64 = undefined;
        runningWindowEnergy(types.Cf32, &rwe_c, &cseq, 1);
        try std.testing.expectApproxEqRel(@as(f64, 1e40), rwe_c[0], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f64, 25.0), rwe_c[1], 1e-12);
    }

    // 5. Extreme f64 correlateNormalized: sliding energy overflow, subnormal scales, near-orthogonal tiny vectors, NaN
    {
        const x_ov = [_]f64{ 0.0, 0.0, 1e200, 1.0 };
        const y_ov = [_]f64{ 1.0, 1.0, 1.0 };
        var out_ov: [2]f64 = undefined;
        correlateNormalized(f64, &out_ov, &x_ov, &y_ov, 0.0);
        const inv_sqrt3 = 1.0 / @sqrt(3.0);
        try std.testing.expectApproxEqRel(inv_sqrt3, out_ov[0], 1e-12);
        try std.testing.expectApproxEqRel(inv_sqrt3, out_ov[1], 1e-12);

        const x_sub = [_]f64{1e-310};
        const y_one = [_]f64{1.0};
        var o1: [1]f64 = undefined;
        correlateNormalized(f64, &o1, &x_sub, &x_sub, 0.0);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), o1[0], 1e-12);
        correlateNormalized(f64, &o1, &x_sub, &y_one, 0.0);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), o1[0], 1e-12);

        const c_sub = [_]types.Cf64{types.Cf64.init(1e-310, 0.0)};
        var oc1: [1]types.Cf64 = undefined;
        correlateNormalized(types.Cf64, &oc1, &c_sub, &c_sub, 0.0);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), oc1[0].re, 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), oc1[0].im, 1e-12);

        const xo = [_]f64{ 2e-140, 1e-300 };
        const yo = [_]f64{ 1e-300, 2e-140 };
        correlateNormalized(f64, &o1, &xo, &yo, 0.0);
        try std.testing.expectApproxEqRel(@as(f64, 1e-160), o1[0], 1e-12);

        const x_nan = [_]f64{ std.math.nan(f64), 1.0 };
        var o2: [2]f64 = undefined;
        correlateNormalized(f64, &o2, &x_nan, &y_one, 0.0);
        try std.testing.expect(std.math.isNan(o2[0]));
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), o2[1], 1e-12);
    }

    // 6. RunningEnergy & runningWindowEnergy report +inf on overflow/+inf, propagate NaN, and resync on exit
    {
        var ring2: [2]f64 = undefined;
        var re2 = RunningEnergy(f64).init(&ring2);
        try std.testing.expect(std.math.isPositiveInf(re2.step(1e200)));
        try std.testing.expect(std.math.isPositiveInf(re2.step(3.0)));
        try std.testing.expectApproxEqAbs(@as(f64, 25.0), re2.step(4.0), 1e-12);

        re2.reset();
        try std.testing.expect(std.math.isPositiveInf(re2.step(std.math.inf(f64))));
        try std.testing.expect(std.math.isPositiveInf(re2.step(2.0)));
        try std.testing.expectApproxEqAbs(@as(f64, 13.0), re2.step(3.0), 1e-12);

        re2.reset();
        try std.testing.expect(std.math.isNan(re2.step(std.math.nan(f64))));
        try std.testing.expect(std.math.isNan(re2.step(2.0)));
        try std.testing.expectApproxEqAbs(@as(f64, 13.0), re2.step(3.0), 1e-12);

        const seq_spec = [_]f64{ 1e200, std.math.inf(f64), std.math.nan(f64), 2.0 };
        var rwe_s: [4]f64 = undefined;
        runningWindowEnergy(f64, &rwe_s, &seq_spec, 1);
        try std.testing.expect(std.math.isPositiveInf(rwe_s[0]));
        try std.testing.expect(std.math.isPositiveInf(rwe_s[1]));
        try std.testing.expect(std.math.isNan(rwe_s[2]));
        try std.testing.expectApproxEqAbs(@as(f64, 4.0), rwe_s[3], 1e-12);
    }

    // 7. Scale-invariant peak interpolators across 1e-300 .. 1e300
    {
        const bins = [_]types.Cf64{
            types.Cf64.init(0.75, 0.2),
            types.Cf64.init(1.0, -0.1),
            types.Cf64.init(0.6, 0.3),
        };
        const jac_ref = interpolatePeakJacobsen(f64, bins[0], bins[1], bins[2]);
        const quinn_ref = interpolatePeakQuinn(f64, bins[0], bins[1], bins[2]);
        for ([_]f64{ 1e-300, 1e-40, 1e-20, 1.0, 1e100, 1e300 }) |s| {
            const pp = parabolicPeak(
                f64,
                s * (10.0 - 1.25 * 1.25),
                s * (10.0 - 0.25 * 0.25),
                s * (10.0 - 0.75 * 0.75),
            );
            try std.testing.expectApproxEqAbs(@as(f64, 0.25), pp.delta, 1e-12);
            try std.testing.expectApproxEqRel(s * 10.0, pp.peak_value, 1e-12);

            const jac = interpolatePeakJacobsen(f64, bins[0].scale(s), bins[1].scale(s), bins[2].scale(s));
            const quinn = interpolatePeakQuinn(f64, bins[0].scale(s), bins[1].scale(s), bins[2].scale(s));
            try std.testing.expectApproxEqAbs(jac_ref, jac, 1e-12);
            try std.testing.expectApproxEqAbs(quinn_ref, quinn, 1e-12);
        }
    }
}
