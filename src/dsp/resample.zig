//! Resampling, Fractional Delay, DDC, and Polyphase FFT Filter Banks (`libexact.dsp.resample`).
//!
//! Zero-allocation steady-state multirate DSP primitives with explicit `StreamCounts`
//! and `groupDelay()`:
//! - Integer decimation & integer interpolation
//! - Rational (`L/M`) polyphase resampling (GCD-reduced)
//! - Polyphase & arbitrary-rate resampling (Farrow cubic fractional-delay stepping)
//! - Fractional delay filters (windowed-sinc & Lagrange)
//! - Farrow cubic interpolation, linear & cubic interpolation
//! - Multistage decimation & Digital Downconversion (DDC)
//! - Critically-sampled Polyphase FFT Filter Bank (`PfbChannelizer`),
//!   Oversampled PFB (`OversampledPfb`), and Synthesis Filter Bank (`PfbSynthesizer`)
//!
//! Example:
//! ```zig
//! const resample = libexact.dsp.resample;
//! const ratio = resample.RationalResampler(f32, f32).reducedRatio(6, 4);
//! try std.testing.expectEqual(@as(usize, 3), ratio.l);
//! try std.testing.expectEqual(@as(usize, 2), ratio.m);
//!
//! const mid = resample.interpLinearScalar(f64, 10.0, 20.0, 0.25);
//! try std.testing.expectApproxEqAbs(@as(f64, 12.5), mid, 1e-12);
//! ```

const std = @import("std");
const types = @import("types.zig");
const filter = @import("filter.zig");
const osc = @import("osc.zig");
const fft = @import("fft.zig");
const vec = @import("vec.zig");

const Complex = types.Complex;
const StreamCounts = types.StreamCounts;

/// 4-point Catmull-Rom / Keys cubic Farrow basis matrix (Catmull & Rom 1974;
/// Keys 1981, tension parameter `-1/2`). Maps samples `[y0, y1, y2, y3]` at
/// positions `(-1, 0, 1, 2)` to monomial coefficients `[c0, c1, c2, c3]` of
/// `p(mu) = c0 + c1*mu + c2*mu^2 + c3*mu^3` on `mu in [0, 1]`:
/// - `p(0) = y1`, `p(1) = y2` (exact interpolation of interior knots)
/// - `p'(0) = 0.5*(y2 - y0)`, `p'(1) = 0.5*(y3 - y1)` (`C^1` continuous slopes)
/// - Partition of unity: `sum_j F[0][j] == 1`, `sum_j F[k][j] == 0` for `k >= 1`.
pub const FARROW_CUBIC_WEIGHTS: [4][4]f64 = .{
    .{ 0.0, 1.0, 0.0, 0.0 },
    .{ -0.5, 0.0, 0.5, 0.0 },
    .{ 1.0, -2.5, 2.0, -0.5 },
    .{ -0.5, 1.5, -1.5, 0.5 },
};

comptime {
    // Verify Farrow partition of unity (constant signals evaluate identically for all mu).
    std.debug.assert(FARROW_CUBIC_WEIGHTS[0][0] + FARROW_CUBIC_WEIGHTS[0][1] + FARROW_CUBIC_WEIGHTS[0][2] + FARROW_CUBIC_WEIGHTS[0][3] == 1.0);
    for (1..4) |row| {
        const s = FARROW_CUBIC_WEIGHTS[row][0] + FARROW_CUBIC_WEIGHTS[row][1] + FARROW_CUBIC_WEIGHTS[row][2] + FARROW_CUBIC_WEIGHTS[row][3];
        std.debug.assert(s == 0.0);
    }
}

// =============================================================================
// Integer Decimation & Interpolation
// =============================================================================

pub const IntegerDecimator = filter.DecimatingFir;
pub const IntegerInterpolator = filter.InterpolatingFir;

// =============================================================================
// Linear & Cubic Interpolation (Stateless & Streaming)
// =============================================================================

/// Linear interpolation between `y0` and `y1` at fractional offset `mu in [0, 1]`.
pub inline fn interpLinearScalar(comptime SampleT: type, y0: SampleT, y1: SampleT, mu: f64) SampleT {
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    const T = if (is_c) SampleT.Scalar else SampleT;
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(std.math.isFinite(mu));
    const m: T = @floatCast(mu);
    if (comptime is_c) {
        return SampleT.init(std.math.lerp(y0.re, y1.re, m), std.math.lerp(y0.im, y1.im, m));
    }
    return std.math.lerp(y0, y1, m);
}

/// 4-point Catmull-Rom cubic Farrow interpolation at `mu in [0, 1]` between `y1` and `y2`
/// given neighbors `(y0, y1, y2, y3)` at `(-1, 0, 1, 2)`, using `FARROW_CUBIC_WEIGHTS`
/// evaluated via Horner's rule (`((c3 * mu + c2) * mu + c1) * mu + c0`).
pub inline fn interpCubicScalar(
    comptime SampleT: type,
    y0: SampleT,
    y1: SampleT,
    y2: SampleT,
    y3: SampleT,
    mu: f64,
) SampleT {
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    const T = if (is_c) SampleT.Scalar else SampleT;
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(std.math.isFinite(mu));
    const m: T = @floatCast(mu);
    const w1 = FARROW_CUBIC_WEIGHTS[1];
    const w2 = FARROW_CUBIC_WEIGHTS[2];
    const w3 = FARROW_CUBIC_WEIGHTS[3];
    if (comptime is_c) {
        const c0 = y1;
        const c1 = y2.sub(y0).scale(@as(T, w1[2]));
        const c2 = y0.scale(@as(T, w2[0])).add(y1.scale(@as(T, w2[1]))).add(y2.scale(@as(T, w2[2]))).add(y3.scale(@as(T, w2[3])));
        const c3 = y0.scale(@as(T, w3[0])).add(y1.scale(@as(T, w3[1]))).add(y2.scale(@as(T, w3[2]))).add(y3.scale(@as(T, w3[3])));
        return c3.scale(m).add(c2).scale(m).add(c1).scale(m).add(c0);
    } else {
        const c0 = y1;
        const c1 = @as(T, w1[2]) * (y2 - y0);
        const c2 = @as(T, w2[0]) * y0 + @as(T, w2[1]) * y1 + @as(T, w2[2]) * y2 + @as(T, w2[3]) * y3;
        const c3 = @as(T, w3[0]) * y0 + @as(T, w3[1]) * y1 + @as(T, w3[2]) * y2 + @as(T, w3[3]) * y3;
        return @mulAdd(T, @mulAdd(T, @mulAdd(T, c3, m, c2), m, c1), m, c0);
    }
}

/// Evaluate linearly interpolated samples at arbitrary fractional positions `positions[i]`.
pub fn interpLinear(comptime SampleT: type, dst: []SampleT, src: []const SampleT, positions: []const f64) void {
    std.debug.assert(dst.len == positions.len);
    if (src.len == 0) return;
    const last = src.len - 1;
    const max_pos: f64 = @floatFromInt(last);
    for (dst, positions) |*d, pos| {
        const p = std.math.clamp(pos, 0.0, max_pos);
        const idx = std.math.lossyCast(usize, @floor(p));
        const mu = p - @as(f64, @floatFromInt(idx));
        const idx0 = @min(idx, last);
        const idx1 = @min(idx + 1, last);
        d.* = interpLinearScalar(SampleT, src[idx0], src[idx1], mu);
    }
}

/// Evaluate cubic (Catmull-Rom) interpolated samples at arbitrary fractional positions `positions[i]`.
pub fn interpCubic(comptime SampleT: type, dst: []SampleT, src: []const SampleT, positions: []const f64) void {
    std.debug.assert(dst.len == positions.len);
    if (src.len == 0) return;
    const last = src.len - 1;
    const max_pos: f64 = @floatFromInt(last);
    for (dst, positions) |*d, pos| {
        const p = std.math.clamp(pos, 0.0, max_pos);
        const idx = std.math.lossyCast(usize, @floor(p));
        const mu = p - @as(f64, @floatFromInt(idx));
        const idx1 = @min(idx, last);
        const idx0 = if (idx1 > 0) idx1 - 1 else 0;
        const idx2 = @min(idx1 + 1, last);
        const idx3 = @min(idx1 + 2, last);
        d.* = interpCubicScalar(SampleT, src[idx0], src[idx1], src[idx2], src[idx3], mu);
    }
}

// =============================================================================
// Farrow Cubic Fractional-Delay Interpolator & Arbitrary-Rate Resampler
// =============================================================================

/// Streaming 4-tap cubic Farrow interpolator (`mu in [0, 1)`).
/// `buf[3] = x[n]` (newest) down to `buf[0] = x[n-3]` (oldest); `eval(mu)` interpolates
/// `x[n - (2 - mu)]`, so group delay relative to the newest sample is `2.0 - mu` samples.
pub fn FarrowInterpolator(comptime SampleT: type) type {
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    return struct {
        const Self = @This();

        buf: [4]SampleT = @splat(if (is_c) SampleT.zero() else 0),

        pub fn init() Self {
            return .{};
        }

        pub fn reset(self: *Self) void {
            self.buf = @splat(if (comptime is_c) SampleT.zero() else 0);
        }

        pub fn push(self: *Self, x: SampleT) void {
            self.buf[0] = self.buf[1];
            self.buf[1] = self.buf[2];
            self.buf[2] = self.buf[3];
            self.buf[3] = x;
        }

        /// Evaluate interpolated output at fractional delay `mu in [0, 1]` between `buf[1]` and `buf[2]`.
        pub inline fn eval(self: *const Self, mu: f64) SampleT {
            return interpCubicScalar(SampleT, self.buf[0], self.buf[1], self.buf[2], self.buf[3], mu);
        }

        /// Group delay relative to the newest pushed sample (`x[n]`): `2.0 - mu` input samples.
        pub fn groupDelay(mu: f64) f64 {
            return 2.0 - mu;
        }
    };
}

/// Streaming arbitrary-rate resampler (`output_rate = input_rate * ratio`) powered by
/// `FarrowInterpolator(SampleT)` with zero steady-state allocations.
pub fn ArbitraryResampler(comptime SampleT: type) type {
    return struct {
        const Self = @This();

        farrow: FarrowInterpolator(SampleT) = .{},
        /// Input step per output sample (`1.0 / ratio`).
        step_in: f64,
        /// Fractional position relative to current Farrow window; initialized to `1.0`
        /// so at least one input sample must be pushed before emitting the first output.
        mu: f64 = 1.0,

        pub fn init(ratio_out_over_in: f64) Self {
            std.debug.assert(ratio_out_over_in > 0.0 and std.math.isFinite(ratio_out_over_in));
            return .{ .step_in = 1.0 / ratio_out_over_in };
        }

        pub fn reset(self: *Self) void {
            self.farrow.reset();
            self.mu = 1.0;
        }

        pub fn setRatio(self: *Self, ratio_out_over_in: f64) void {
            std.debug.assert(ratio_out_over_in > 0.0 and std.math.isFinite(ratio_out_over_in));
            self.step_in = 1.0 / ratio_out_over_in;
        }

        /// Group delay in output samples (`2.0 * ratio = 2.0 / step_in`).
        /// Output sample `k` evaluates the Catmull-Rom cubic Farrow polynomial at input
        /// time `t_in(k) = k * step_in - 2.0`, so an impulse at `x[0]` peaks at output
        /// index `k = 2.0 / step_in` (2.0 input samples of causal delay).
        pub fn groupDelay(self: *const Self) f64 {
            return 2.0 / self.step_in;
        }

        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT) StreamCounts {
            var consumed: usize = 0;
            var produced: usize = 0;
            while (produced < dst.len) {
                while (self.mu >= 1.0) {
                    if (consumed >= src.len) return .{ .consumed = consumed, .produced = produced };
                    self.farrow.push(src[consumed]);
                    consumed += 1;
                    self.mu -= 1.0;
                }
                dst[produced] = self.farrow.eval(self.mu);
                produced += 1;
                self.mu += self.step_in;
            }
            return .{ .consumed = consumed, .produced = produced };
        }
    };
}

/// Streaming Fractional Delay Filter using arbitrary-order maximally-flat
/// Lagrange interpolating polynomial taps `h[k](d) = prod_{m != k} (d - m) / (k - m)`
/// (Laakso et al., 1996, *Splitting the Unit Delay*, IEEE SPM).
///
/// Example:
/// ```zig
/// const Fdf = libexact.dsp.resample.FractionalDelayFilter(f64, f64);
/// var taps: [4]f64 = undefined;
/// var hist: [8]f64 = undefined;
/// var fdf = Fdf.init(&taps, &hist, 1.25);
/// var y: f64 = 0.0;
/// for (0..16) |i| y = fdf.step(@floatFromInt(i));
/// try std.testing.expectApproxEqAbs(@as(f64, 15.0 - 1.25), y, 1e-10);
/// ```
pub fn FractionalDelayFilter(comptime SampleT: type, comptime TapT: type) type {
    return struct {
        const Self = @This();
        const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
        const ScalarT = if (is_c) SampleT.Scalar else SampleT;

        rev_taps: []TapT,
        history: []SampleT,
        delay_samples: f64,
        pos: usize = 0,

        pub fn historyLen(num_taps: usize) usize {
            std.debug.assert(num_taps >= 2);
            return 2 * num_taps;
        }

        pub fn init(rev_taps_buf: []TapT, history: []SampleT, delay_samples: f64) Self {
            std.debug.assert(rev_taps_buf.len >= 2 and history.len >= 2 * rev_taps_buf.len);
            std.debug.assert(std.math.isFinite(delay_samples));
            var self = Self{
                .rev_taps = rev_taps_buf,
                .history = history[0 .. 2 * rev_taps_buf.len],
                .delay_samples = delay_samples,
            };
            self.setDelay(delay_samples);
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.history, if (comptime is_c) SampleT.zero() else 0);
            self.pos = 0;
        }

        /// Recompute Lagrange fractional-delay taps for total delay `delay_samples` in `[0, N-1]`.
        pub fn setDelay(self: *Self, delay_samples: f64) void {
            std.debug.assert(std.math.isFinite(delay_samples));
            const n = self.rev_taps.len;
            const d = std.math.clamp(delay_samples, 0.0, @as(f64, @floatFromInt(n - 1)));
            self.delay_samples = d;
            for (0..n) |k| {
                var num: f64 = 1.0;
                var den: f64 = 1.0;
                const kf: f64 = @floatFromInt(k);
                for (0..n) |m| {
                    if (m == k) continue;
                    const mf: f64 = @floatFromInt(m);
                    num *= (d - mf);
                    den *= (kf - mf);
                }
                // Store reversed for chronological history window dot product
                self.rev_taps[n - 1 - k] = @floatCast(num / den);
            }
        }

        pub fn groupDelay(self: *const Self) f64 {
            return self.delay_samples;
        }

        pub fn step(self: *Self, x: SampleT) SampleT {
            const n = self.rev_taps.len;
            self.history[self.pos] = x;
            self.history[self.pos + n] = x;
            const win = self.history[self.pos + 1 .. self.pos + 1 + n];
            self.pos += 1;
            if (self.pos == n) self.pos = 0;
            return if (comptime is_c)
                filter.dotComplexReal(ScalarT, win, self.rev_taps)
            else
                vec.dot(ScalarT, win, self.rev_taps);
        }

        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT) StreamCounts {
            const len = @min(dst.len, src.len);
            for (0..len) |i| dst[i] = self.step(src[i]);
            return .{ .consumed = len, .produced = len };
        }
    };
}

// =============================================================================
// Rational Resampler (L / M) & General Polyphase Resampler
// =============================================================================

/// Streaming Rational (`L / M`) Polyphase Resampler with GCD validation/reduction,
/// zero steady-state allocation, explicit `StreamCounts`, and `groupDelay()`.
///
/// Example:
/// ```zig
/// const Rat = libexact.dsp.resample.RationalResampler(f32, f32);
/// const r = Rat.reducedRatio(9, 6); // reduces to 3 / 2
/// const proto = [_]f32{ 0.1, 0.2, 0.4, 0.6, 0.6, 0.4, 0.2, 0.1, 0.4 };
/// var poly: [9]f32 = undefined;
/// Rat.buildPolyphaseTaps(&poly, &proto, r.l);
/// var hist: [6]f32 = undefined;
/// var res = Rat.init(&poly, r.l, r.m, &hist);
/// const input: [20]f32 = @splat(1.0);
/// var output: [30]f32 = undefined;
/// const counts = res.process(&output, &input);
/// try std.testing.expectEqual(@as(usize, 30), counts.produced);
/// ```
pub fn RationalResampler(comptime SampleT: type, comptime TapT: type) type {
    return struct {
        const Self = @This();
        const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
        const ScalarT = if (is_c) SampleT.Scalar else SampleT;

        poly_taps: []const TapT,
        interp: usize,
        decim: usize,
        taps_per_phase: usize,
        /// Original unpadded prototype filter length `N` used for `groupDelay()`.
        proto_len: usize,
        history: []SampleT,
        pos: usize = 0,
        phase: usize = 0,
        in_skip: usize = 0,

        /// Reduce an arbitrary rational rate `l / m` (`l >= 1, m >= 1`) to lowest terms via `std.math.gcd`.
        pub fn reducedRatio(l: usize, m: usize) struct { l: usize, m: usize } {
            std.debug.assert(l >= 1 and m >= 1);
            const g = std.math.gcd(l, m);
            const rl = l / g;
            const rm = m / g;
            std.debug.assert(rl >= 1 and rm >= 1 and std.math.gcd(rl, rm) == 1);
            return .{ .l = rl, .m = rm };
        }

        pub fn polyTapsLen(num_taps: usize, interp: usize) usize {
            std.debug.assert(num_taps >= 1 and interp >= 1);
            return ((num_taps - 1) / interp + 1) * interp;
        }

        pub fn historyLen(num_taps: usize, interp: usize) usize {
            std.debug.assert(num_taps >= 1 and interp >= 1);
            return 2 * ((num_taps - 1) / interp + 1);
        }

        pub fn buildPolyphaseTaps(poly_buf: []TapT, taps: []const TapT, interp: usize) void {
            std.debug.assert(interp >= 1 and taps.len >= 1);
            filter.InterpolatingFir(SampleT, TapT).buildPolyphaseTaps(poly_buf, taps, interp);
        }

        /// Initialize a rational `interp / decim` resampler.
        /// Preconditions: `interp >= 1`, `decim >= 1`, `std.math.gcd(interp, decim) == 1`
        /// (call `reducedRatio` first for unreduced ratios), `poly_taps.len` is a non-zero
        /// multiple of `interp`, and `history.len >= 2 * (poly_taps.len / interp)`.
        /// Assumes unpadded prototype length equals `poly_taps.len`; call `initWithProtoLen`
        /// when the prototype filter was zero-padded up to a multiple of `interp`.
        pub fn init(poly_taps: []const TapT, interp: usize, decim: usize, history: []SampleT) Self {
            return initWithProtoLen(poly_taps, poly_taps.len, interp, decim, history);
        }

        /// Initialize a rational `interp / decim` resampler while preserving the original
        /// unpadded prototype filter length `proto_len` for `groupDelay()`.
        pub fn initWithProtoLen(
            poly_taps: []const TapT,
            proto_len: usize,
            interp: usize,
            decim: usize,
            history: []SampleT,
        ) Self {
            std.debug.assert(interp >= 1 and decim >= 1);
            std.debug.assert(std.math.gcd(interp, decim) == 1);
            std.debug.assert(poly_taps.len >= interp and (poly_taps.len % interp) == 0);
            std.debug.assert(proto_len >= 1 and proto_len <= poly_taps.len);
            const k_len = poly_taps.len / interp;
            std.debug.assert(history.len >= 2 * k_len);
            var self = Self{
                .poly_taps = poly_taps,
                .interp = interp,
                .decim = decim,
                .taps_per_phase = k_len,
                .proto_len = proto_len,
                .history = history[0 .. 2 * k_len],
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.history, if (comptime is_c) SampleT.zero() else 0);
            self.pos = 0;
            self.phase = 0;
            self.in_skip = 1; // Consume first input sample before producing first output
        }

        /// Group delay in input samples for a linear-phase symmetric prototype of length `proto_len`:
        /// `(proto_len - 1) / (2 * interp)`.
        pub fn groupDelay(self: *const Self) f64 {
            return @as(f64, @floatFromInt(self.proto_len - 1)) / (2.0 * @as(f64, @floatFromInt(self.interp)));
        }

        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT) StreamCounts {
            const k_len = self.taps_per_phase;
            var consumed: usize = 0;
            var produced: usize = 0;

            while (produced < dst.len) {
                while (self.in_skip > 0) {
                    if (consumed >= src.len) return .{ .consumed = consumed, .produced = produced };
                    const x = src[consumed];
                    consumed += 1;
                    self.history[self.pos] = x;
                    self.history[self.pos + k_len] = x;
                    self.pos += 1;
                    if (self.pos == k_len) self.pos = 0;
                    self.in_skip -= 1;
                }

                const win = self.history[self.pos .. self.pos + k_len];
                const branch = self.poly_taps[self.phase * k_len .. (self.phase + 1) * k_len];
                dst[produced] = if (comptime is_c)
                    filter.dotComplexReal(ScalarT, win, branch)
                else
                    vec.dot(ScalarT, win, branch);
                produced += 1;

                const next_phase = self.phase + self.decim;
                self.in_skip = next_phase / self.interp;
                self.phase = next_phase % self.interp;
            }
            return .{ .consumed = consumed, .produced = produced };
        }
    };
}

/// Polyphase resampler with `num_phases` sub-filters and continuous floating-point phase stepping
/// (linear interpolation between adjacent polyphase branches for arbitrary irrational ratios).
pub fn PolyphaseResampler(comptime SampleT: type, comptime TapT: type) type {
    return struct {
        const Self = @This();
        const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
        const ScalarT = if (is_c) SampleT.Scalar else SampleT;

        poly_taps: []const TapT,
        num_phases: usize,
        taps_per_phase: usize,
        history: []SampleT,
        pos: usize = 0,
        phase_f: f64 = 0.0,
        step_phases: f64,
        /// One-sample lookahead buffer retained across streaming calls when interpolating
        /// across the wrap interval from branch `num_phases - 1` to branch `0` of the next input.
        has_next: bool = false,
        next_sample: SampleT = if (is_c) SampleT.zero() else 0,

        pub fn init(poly_taps: []const TapT, num_phases: usize, ratio_out_over_in: f64, history: []SampleT) Self {
            std.debug.assert(num_phases >= 2 and poly_taps.len >= num_phases and (poly_taps.len % num_phases) == 0);
            std.debug.assert(ratio_out_over_in > 0.0 and std.math.isFinite(ratio_out_over_in));
            const k_len = poly_taps.len / num_phases;
            std.debug.assert(history.len >= 2 * k_len);
            var self = Self{
                .poly_taps = poly_taps,
                .num_phases = num_phases,
                .taps_per_phase = k_len,
                .history = history[0 .. 2 * k_len],
                .step_phases = @as(f64, @floatFromInt(num_phases)) / ratio_out_over_in,
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.history, if (comptime is_c) SampleT.zero() else 0);
            self.pos = 0;
            self.phase_f = @floatFromInt(self.num_phases); // Trigger initial sample consume
            self.has_next = false;
            self.next_sample = if (comptime is_c) SampleT.zero() else 0;
        }

        pub fn groupDelay(self: *const Self) f64 {
            return @as(f64, @floatFromInt(self.taps_per_phase - 1)) * 0.5;
        }

        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT) StreamCounts {
            const k_len = self.taps_per_phase;
            const np_f: f64 = @floatFromInt(self.num_phases);
            var consumed: usize = 0;
            var produced: usize = 0;

            while (produced < dst.len) {
                while (self.phase_f >= np_f) {
                    const x: SampleT = if (self.has_next) blk: {
                        self.has_next = false;
                        break :blk self.next_sample;
                    } else blk: {
                        if (consumed >= src.len) return .{ .consumed = consumed, .produced = produced };
                        const s = src[consumed];
                        consumed += 1;
                        break :blk s;
                    };
                    self.history[self.pos] = x;
                    self.history[self.pos + k_len] = x;
                    self.pos += 1;
                    if (self.pos == k_len) self.pos = 0;
                    self.phase_f -= np_f;
                }
                const p0 = @min(std.math.lossyCast(usize, @floor(self.phase_f)), self.num_phases - 1);
                const frac = std.math.clamp(self.phase_f - @as(f64, @floatFromInt(p0)), 0.0, 1.0);
                const win = self.history[self.pos .. self.pos + k_len];
                const b0 = self.poly_taps[p0 * k_len .. (p0 + 1) * k_len];
                const y0 = if (comptime is_c) filter.dotComplexReal(ScalarT, win, b0) else vec.dot(ScalarT, win, b0);
                if (p0 + 1 < self.num_phases) {
                    const b1 = self.poly_taps[(p0 + 1) * k_len .. (p0 + 2) * k_len];
                    const y1 = if (comptime is_c) filter.dotComplexReal(ScalarT, win, b1) else vec.dot(ScalarT, win, b1);
                    dst[produced] = interpLinearScalar(SampleT, y0, y1, frac);
                } else if (frac == 0.0) {
                    dst[produced] = y0;
                } else {
                    // Interpolate across the wrap interval from branch `L - 1` toward branch `0`
                    // evaluated on the shifted window `[win[1..k_len], next_sample]`.
                    if (!self.has_next) {
                        if (consumed >= src.len) return .{ .consumed = consumed, .produced = produced };
                        self.next_sample = src[consumed];
                        self.has_next = true;
                        consumed += 1;
                    }
                    const b_wrap = self.poly_taps[0..k_len];
                    const tail: SampleT = if (k_len > 1)
                        (if (comptime is_c)
                            filter.dotComplexReal(ScalarT, win[1..k_len], b_wrap[0 .. k_len - 1])
                        else
                            vec.dot(ScalarT, win[1..k_len], b_wrap[0 .. k_len - 1]))
                    else
                        (if (comptime is_c) SampleT.zero() else 0);
                    const head: SampleT = if (comptime is_c)
                        self.next_sample.scale(b_wrap[k_len - 1])
                    else
                        self.next_sample * b_wrap[k_len - 1];
                    const y1: SampleT = if (comptime is_c) tail.add(head) else tail + head;
                    dst[produced] = interpLinearScalar(SampleT, y0, y1, frac);
                }
                produced += 1;
                self.phase_f += self.step_phases;
            }
            return .{ .consumed = consumed, .produced = produced };
        }
    };
}

// =============================================================================
// Multistage Decimation & Digital Downconversion (DDC)
// =============================================================================

/// Multistage decimator cascading an arbitrary slice of `DecimatingFir(SampleT, TapT)` stages
/// using a caller-provided ping-pong scratch buffer.
pub fn MultistageDecimator(comptime SampleT: type, comptime TapT: type) type {
    return struct {
        const Self = @This();
        stages: []filter.DecimatingFir(SampleT, TapT),

        pub fn init(stages: []filter.DecimatingFir(SampleT, TapT)) Self {
            std.debug.assert(stages.len >= 1);
            return .{ .stages = stages };
        }

        pub fn reset(self: *Self) void {
            for (self.stages) |*s| s.reset();
        }

        /// Total decimation factor `prod_i M_i`.
        pub fn totalDecimation(self: *const Self) usize {
            var d: usize = 1;
            for (self.stages) |s| d *= s.decimation;
            return d;
        }

        /// Composed group delay in input samples.
        pub fn groupDelay(self: *const Self) f64 {
            var gd: f64 = 0.0;
            var rate_mult: f64 = 1.0;
            for (self.stages) |s| {
                gd += s.groupDelay() * rate_mult;
                rate_mult *= @floatFromInt(s.decimation);
            }
            return gd;
        }

        /// Process `src` through all stages into `dst` without dropping intermediate samples
        /// under output backpressure.
        /// Requires `scratch.len >= 2` (two ping-pong halves) when `stages.len > 1` and
        /// `dst.len > 0 and src.len > 0`. Larger scratch permits more samples per call.
        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT, scratch: []SampleT) StreamCounts {
            if (self.stages.len == 1) {
                return self.stages[0].process(dst, src);
            }
            if (dst.len == 0 or src.len == 0) return .{};
            std.debug.assert(scratch.len >= 2);
            const half = scratch.len / 2;
            const buf_a = scratch[0..half];
            const buf_b = scratch[half .. 2 * half];

            // Compute exact maximum input count to stage 0 so every downstream stage consumes
            // 100% of its intermediate input and never overflows either `dst` or ping-pong scratch.
            // For a DecimatingFir stage with decimation `M`, current `phase`, and output capacity
            // `cap >= 1`, `DecimatingFir.process` emits its `cap`-th output on input number
            // `(cap - 1) * M + first_in` (where `first_in = 1` if `phase == 0` else `(M - phase) + 1`)
            // and stops immediately after that output; feeding any fewer or equal inputs guarantees
            // `sc.consumed == cur_in.len` and `sc.produced <= cap`.
            var cap: usize = dst.len;
            var s: usize = self.stages.len;
            while (s > 0) {
                s -= 1;
                if (s + 1 < self.stages.len) {
                    cap = @min(cap, half);
                }
                if (cap == 0) break;
                const st = &self.stages[s];
                const first_in: usize = if (st.phase == 0) 1 else (st.decimation - st.phase) + 1;
                const span = std.math.mul(usize, cap - 1, st.decimation) catch std.math.maxInt(usize);
                cap = span +| first_in;
            }

            const in_limit = @min(src.len, cap);
            if (in_limit == 0) return .{};

            var cur_in: []const SampleT = src[0..in_limit];
            var first_consumed: usize = 0;

            for (self.stages, 0..) |*st, idx| {
                const is_last = (idx + 1 == self.stages.len);
                const cur_out: []SampleT = if (is_last) dst else if ((idx & 1) == 0) buf_a else buf_b;
                const sc = st.process(cur_out, cur_in);
                std.debug.assert(sc.consumed == cur_in.len);
                if (idx == 0) first_consumed = sc.consumed;
                if (is_last) {
                    return .{ .consumed = first_consumed, .produced = sc.produced };
                }
                cur_in = cur_out[0..sc.produced];
            }
            return .{};
        }
    };
}

/// Digital Downconverter (DDC): NCO frequency translation + decimating complex×real FIR filter.
pub fn Ddc(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        nco: osc.Nco(T),
        decim_fir: filter.DecimatingFir(C, T),

        pub fn init(
            center_freq_hz: f64,
            sample_rate_hz: f64,
            rev_taps: []const T,
            history: []C,
            decimation: usize,
        ) Self {
            std.debug.assert(sample_rate_hz > 0.0 and std.math.isFinite(sample_rate_hz) and decimation >= 1);
            return .{
                // Shift center_freq_hz down to DC by multiplying by exp(-j 2pi fc t)
                .nco = osc.Nco(T).init(-center_freq_hz, sample_rate_hz, 0.0, 0),
                .decim_fir = filter.DecimatingFir(C, T).init(rev_taps, history, decimation),
            };
        }

        pub fn reset(self: *Self) void {
            self.nco.reset(0.0, 0);
            self.decim_fir.reset();
        }

        pub fn setCenterFrequency(self: *Self, center_freq_hz: f64, sample_rate_hz: f64) void {
            std.debug.assert(sample_rate_hz > 0.0 and std.math.isFinite(sample_rate_hz));
            self.nco.setFrequency(-center_freq_hz, sample_rate_hz);
        }

        pub fn groupDelay(self: *const Self) f64 {
            return self.decim_fir.groupDelay();
        }

        /// Zero-alloc streaming DDC: mixes and decimates in a single fused loop without intermediate buffer!
        pub fn process(self: *Self, dst: []C, src: []const C) StreamCounts {
            const n = self.decim_fir.rev_taps.len;
            const dec = self.decim_fir.decimation;
            var consumed: usize = 0;
            var produced: usize = 0;
            while (consumed < src.len and produced < dst.len) {
                const mixed = src[consumed].mul(self.nco.stepComplex());
                consumed += 1;
                self.decim_fir.history[self.decim_fir.pos] = mixed;
                self.decim_fir.history[self.decim_fir.pos + n] = mixed;
                const ws = self.decim_fir.pos + 1;
                self.decim_fir.pos += 1;
                if (self.decim_fir.pos == n) self.decim_fir.pos = 0;
                if (self.decim_fir.phase == 0) {
                    const win = self.decim_fir.history[ws .. ws + n];
                    dst[produced] = filter.dotComplexReal(T, win, self.decim_fir.rev_taps);
                    produced += 1;
                }
                self.decim_fir.phase += 1;
                if (self.decim_fir.phase == dec) self.decim_fir.phase = 0;
            }
            return .{ .consumed = consumed, .produced = produced };
        }
    };
}

// =============================================================================
// Polyphase FFT Filter Banks (Critically-Sampled, Oversampled, Synthesis)
// =============================================================================

/// Critically-sampled `M`-channel Polyphase FFT Analysis Filter Bank (PFB).
/// Extracts `M` equally-spaced complex baseband channels simultaneously from a single
/// wideband IQ stream with zero steady-state allocations!
///
/// Structural & DSP invariants (harris, *Multirate Signal Processing for Communication Systems*):
/// - `num_channels = M >= 2`, `taps_per_channel = P >= 1`, and `fft_plan.n == M`.
/// - Prototype lowpass filter `h[0..M*P]` is decomposed into `M` reversed polyphase
///   branches of length `P`: `branch_taps[b * P + (P - 1 - k)] = h[k * M + b]`.
/// - Every `M` wideband samples `frame_in[0..M]` feed branches `M-1` down to `0`
///   (counter-clockwise commutator) so the newest sample enters branch `0`.
/// - The unscaled `M`-point IFFT maps branch sums to channel bins `k = 0..M-1`,
///   placing channel `k` at baseband center frequency `+k * fs / M`.
/// - Buffer contracts: `branch_taps.len == M * P`, `histories.len >= M * 2 * P`,
///   `positions.len >= M`, `in_buf.len >= M`, and `scratch.len >= scratchLen(M)`.
pub fn PfbChannelizer(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        num_channels: usize,
        taps_per_channel: usize,
        /// `num_channels * taps_per_channel` reversed branch taps (real prototype taps).
        branch_taps: []const T,
        /// `num_channels * 2 * taps_per_channel` double-buffered complex delay lines.
        histories: []C,
        positions: []usize,
        fft_plan: *const fft.FftPlan(T),
        /// Partial-block input accumulator for arbitrary streaming block lengths (`len == num_channels`).
        in_buf: []C,
        in_fill: usize = 0,

        pub fn branchTapsLen(num_channels: usize, taps_per_channel: usize) usize {
            std.debug.assert(num_channels >= 1 and taps_per_channel >= 1);
            return num_channels * taps_per_channel;
        }

        pub fn historiesLen(num_channels: usize, taps_per_channel: usize) usize {
            std.debug.assert(num_channels >= 1 and taps_per_channel >= 1);
            return num_channels * 2 * taps_per_channel;
        }

        pub fn scratchLen(num_channels: usize) usize {
            std.debug.assert(num_channels >= 1);
            return num_channels + fft.FftPlan(T).scratchLen(num_channels);
        }

        /// Decompose prototype real lowpass filter `proto_taps` into reversed PFB branch taps.
        pub fn buildBranchTaps(branch_taps_out: []T, proto_taps: []const T, num_channels: usize) void {
            std.debug.assert(num_channels >= 1 and proto_taps.len >= 1);
            const p_len = (proto_taps.len - 1) / num_channels + 1;
            std.debug.assert(branch_taps_out.len == num_channels * p_len);
            for (0..num_channels) |m| {
                for (0..p_len) |k| {
                    const idx = k * num_channels + m;
                    const val: T = if (idx < proto_taps.len) proto_taps[idx] else 0;
                    branch_taps_out[m * p_len + (p_len - 1 - k)] = val;
                }
            }
        }

        pub fn init(
            num_channels: usize,
            taps_per_channel: usize,
            branch_taps: []const T,
            histories: []C,
            positions: []usize,
            in_buf: []C,
            fft_plan: *const fft.FftPlan(T),
        ) Self {
            std.debug.assert(num_channels >= 2 and taps_per_channel >= 1);
            std.debug.assert(fft_plan.n == num_channels);
            std.debug.assert(branch_taps.len == branchTapsLen(num_channels, taps_per_channel));
            std.debug.assert(histories.len >= historiesLen(num_channels, taps_per_channel));
            std.debug.assert(positions.len >= num_channels and in_buf.len >= num_channels);
            var self = Self{
                .num_channels = num_channels,
                .taps_per_channel = taps_per_channel,
                .branch_taps = branch_taps,
                .histories = histories[0..historiesLen(num_channels, taps_per_channel)],
                .positions = positions[0..num_channels],
                .fft_plan = fft_plan,
                .in_buf = in_buf[0..num_channels],
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.histories, C.zero());
            @memset(self.positions, 0);
            @memset(self.in_buf, C.zero());
            self.in_fill = 0;
        }

        pub fn groupDelay(self: *const Self) f64 {
            return @as(f64, @floatFromInt(self.num_channels * self.taps_per_channel - 1)) * 0.5;
        }

        /// Execute one `M`-sample frame producing `M` channel samples `out_channels[0..M]`.
        pub fn processFrame(self: *Self, out_channels: []C, frame_in: []const C, scratch: []C) void {
            const m = self.num_channels;
            const p = self.taps_per_channel;
            std.debug.assert(out_channels.len == m and frame_in.len == m);
            std.debug.assert(scratch.len >= scratchLen(m));
            const poly_out = scratch[0..m];
            const fscr = scratch[m .. m + fft.FftPlan(T).scratchLen(m)];

            // Commutator feeds x[0] -> branch m-1, ..., x[m-1] -> branch 0 (so newest sample is at branch 0).
            for (0..m) |b| {
                const x = frame_in[m - 1 - b];
                const h_base = b * 2 * p;
                const pos = self.positions[b];
                self.histories[h_base + pos] = x;
                self.histories[h_base + pos + p] = x;
                const win = self.histories[h_base + pos + 1 .. h_base + pos + 1 + p];
                self.positions[b] = if (pos + 1 == p) 0 else pos + 1;
                const taps = self.branch_taps[b * p .. (b + 1) * p];
                poly_out[b] = filter.dotComplexReal(T, win, taps);
            }
            // Unscaled IFFT maps branch sums to channel bins k = 0..M-1 (channel k centered at +k*fs/M).
            self.fft_plan.executeUnscaled(out_channels, poly_out, fscr, .inverse);
        }

        /// Streaming block processor for arbitrary input lengths; writes `produced` complete
        /// frames (each of `num_channels` samples) into `dst_frames` (`dst_frames.len >= frames * M`).
        /// Returns `{ consumed = input samples consumed, produced = output frames produced }`.
        pub fn processStream(self: *Self, dst_frames: []C, src: []const C, scratch: []C) StreamCounts {
            const m = self.num_channels;
            std.debug.assert(scratch.len >= scratchLen(m));
            const max_frames = dst_frames.len / m;
            var consumed: usize = 0;
            var frames_out: usize = 0;

            while (consumed < src.len and frames_out < max_frames) {
                const need = m - self.in_fill;
                const take = @min(need, src.len - consumed);
                @memcpy(self.in_buf[self.in_fill .. self.in_fill + take], src[consumed .. consumed + take]);
                self.in_fill += take;
                consumed += take;
                if (self.in_fill == m) {
                    self.processFrame(dst_frames[frames_out * m .. (frames_out + 1) * m], self.in_buf, scratch);
                    self.in_fill = 0;
                    frames_out += 1;
                }
            }
            return .{ .consumed = consumed, .produced = frames_out };
        }
    };
}

/// Oversampled `M`-channel Polyphase FFT Filter Bank (hop `D = M / os_factor`, e.g. 2× or 4×).
///
/// Invariants:
/// - `num_channels = M >= 2`, `os_factor >= 1` dividing `M`, `proto_taps.len == M * P`, `fft_plan.n == M`.
/// - Circularly rotates the folded polyphase vector by `(frame_idx * hop) mod M` prior to the
///   `M`-point IFFT so channel outputs remain phase-continuous across hops with zero transition-band aliasing.
/// - Requires `history.len >= historyLen(M, P)` and `scratch.len >= scratchLen(M)`.
pub fn OversampledPfb(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        num_channels: usize,
        os_factor: usize,
        hop: usize,
        taps_per_channel: usize,
        /// Prototype real filter of length `num_channels * taps_per_channel`.
        proto_taps: []const T,
        /// Sliding input ring buffer of length `2 * proto_taps.len`.
        history: []C,
        pos: usize = 0,
        frame_idx: usize = 0,
        fft_plan: *const fft.FftPlan(T),

        pub fn historyLen(num_channels: usize, taps_per_channel: usize) usize {
            std.debug.assert(num_channels >= 1 and taps_per_channel >= 1);
            return 2 * num_channels * taps_per_channel;
        }

        pub fn scratchLen(num_channels: usize) usize {
            std.debug.assert(num_channels >= 1);
            return 2 * num_channels + fft.FftPlan(T).scratchLen(num_channels);
        }

        pub fn init(
            num_channels: usize,
            os_factor: usize,
            proto_taps: []const T,
            history: []C,
            fft_plan: *const fft.FftPlan(T),
        ) Self {
            std.debug.assert(num_channels >= 2 and os_factor >= 1 and (num_channels % os_factor) == 0);
            std.debug.assert(proto_taps.len >= num_channels and (proto_taps.len % num_channels) == 0);
            std.debug.assert(fft_plan.n == num_channels);
            const p = proto_taps.len / num_channels;
            std.debug.assert(history.len >= 2 * proto_taps.len);
            var self = Self{
                .num_channels = num_channels,
                .os_factor = os_factor,
                .hop = num_channels / os_factor,
                .taps_per_channel = p,
                .proto_taps = proto_taps,
                .history = history[0 .. 2 * proto_taps.len],
                .fft_plan = fft_plan,
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.history, C.zero());
            self.pos = 0;
            self.frame_idx = 0;
        }

        pub fn groupDelay(self: *const Self) f64 {
            return @as(f64, @floatFromInt(self.proto_taps.len - 1)) * 0.5;
        }

        /// Feed exactly `hop = M / os_factor` new wideband samples and produce `M` channel samples.
        pub fn processHop(self: *Self, out_channels: []C, hop_in: []const C, scratch: []C) void {
            const m = self.num_channels;
            const p = self.taps_per_channel;
            const n = self.proto_taps.len;
            std.debug.assert(out_channels.len == m and hop_in.len == self.hop);
            std.debug.assert(scratch.len >= scratchLen(m));

            for (hop_in) |x| {
                self.history[self.pos] = x;
                self.history[self.pos + n] = x;
                self.pos += 1;
                if (self.pos == n) self.pos = 0;
            }

            // Current chronological window: win[0] = oldest x[t-(N-1)], win[N-1] = newest x[t].
            const win = self.history[self.pos .. self.pos + n];
            const poly = scratch[0..m];
            const rotated = scratch[m .. 2 * m];
            const fscr = scratch[2 * m .. 2 * m + fft.FftPlan(T).scratchLen(m)];

            // Fold windowed signal modulo M: poly[r] = sum_{k=0}^{P-1} h[k*M + r] * x[t - (k*M + r)]
            for (0..m) |r| {
                var acc = C.zero();
                for (0..p) |k| {
                    const tap_idx = k * m + r;
                    acc = acc.add(win[n - 1 - tap_idx].scale(self.proto_taps[tap_idx]));
                }
                poly[r] = acc;
            }

            // Left circular shift by `(frame_idx * hop) mod M` cancels the `+2*pi*k*shift/M`
            // hop-to-hop phase advance under `.inverse` (`exp(+j*2*pi*k*r/M)`), proved in
            // `Exact.DspSignalProcessing.oversampledPfb_left_shift_phase`.
            const shift = (self.frame_idx * self.hop) % m;
            for (0..m) |r| {
                rotated[r] = poly[(r + shift) % m];
            }
            self.frame_idx +%= 1;

            self.fft_plan.executeUnscaled(out_channels, rotated, fscr, .inverse);
        }
    };
}

/// `M`-channel Polyphase FFT Synthesis Filter Bank (reconstructs a wideband IQ stream
/// from `M` channel streams: `M`-point FFT + `M`-branch polyphase FIR + commutator).
pub fn PfbSynthesizer(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        num_channels: usize,
        taps_per_channel: usize,
        branch_taps: []const T,
        histories: []C,
        positions: []usize,
        fft_plan: *const fft.FftPlan(T),

        pub fn init(
            num_channels: usize,
            taps_per_channel: usize,
            branch_taps: []const T,
            histories: []C,
            positions: []usize,
            fft_plan: *const fft.FftPlan(T),
        ) Self {
            std.debug.assert(num_channels >= 2 and taps_per_channel >= 1 and fft_plan.n == num_channels);
            std.debug.assert(branch_taps.len == num_channels * taps_per_channel);
            std.debug.assert(histories.len >= num_channels * 2 * taps_per_channel);
            std.debug.assert(positions.len >= num_channels);
            var self = Self{
                .num_channels = num_channels,
                .taps_per_channel = taps_per_channel,
                .branch_taps = branch_taps,
                .histories = histories[0 .. num_channels * 2 * taps_per_channel],
                .positions = positions[0..num_channels],
                .fft_plan = fft_plan,
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.histories, C.zero());
            @memset(self.positions, 0);
        }

        pub fn scratchLen(num_channels: usize) usize {
            std.debug.assert(num_channels >= 1);
            return num_channels + fft.FftPlan(T).scratchLen(num_channels);
        }

        /// Synthesize `M` wideband time-domain samples from `M` channel samples `in_channels[0..M]`.
        pub fn processFrame(self: *Self, out_wideband: []C, in_channels: []const C, scratch: []C) void {
            const m = self.num_channels;
            const p = self.taps_per_channel;
            std.debug.assert(out_wideband.len == m and in_channels.len == m);
            std.debug.assert(scratch.len >= scratchLen(m));
            const td = scratch[0..m];
            const fscr = scratch[m .. m + fft.FftPlan(T).scratchLen(m)];

            // Forward FFT normalized by 1/M maps channel bins back to time-domain branches.
            self.fft_plan.forward(td, in_channels, fscr);
            vec.complexScale(T, td, td, @as(T, 1.0) / @as(T, @floatFromInt(m)));

            for (0..m) |b| {
                const x = td[b];
                const h_base = b * 2 * p;
                const pos = self.positions[b];
                self.histories[h_base + pos] = x;
                self.histories[h_base + pos + p] = x;
                const win = self.histories[h_base + pos + 1 .. h_base + pos + 1 + p];
                self.positions[b] = if (pos + 1 == p) 0 else pos + 1;
                const taps = self.branch_taps[b * p .. (b + 1) * p];
                // Mirror the analysis commutator (`frame_in[M - 1 - b] -> branch b`) so
                // reconstructed wideband samples emerge in chronological order.
                out_wideband[m - 1 - b] = filter.dotComplexReal(T, win, taps);
            }
        }
    };
}

test "resample: rational L/M, Farrow arbitrary, fractional delay, DDC, PFB analysis/oversampled/synthesis" {
    const alloc = std.testing.allocator;

    // 1. Rational 3/2 resampler DC preservation
    const proto = [_]f32{ 0.1, 0.2, 0.4, 0.6, 0.6, 0.4, 0.2, 0.1, 0.4 }; // sum = 3.0 -> gain 1.0 per branch!
    var poly: [9]f32 = undefined;
    RationalResampler(f32, f32).buildPolyphaseTaps(&poly, &proto, 3);
    var rhist: [6]f32 = undefined;
    var rres = RationalResampler(f32, f32).init(&poly, 3, 2, &rhist);
    var ones: [40]f32 = @splat(1.0);
    var rout: [60]f32 = undefined;
    const rc = rres.process(&rout, &ones);
    try std.testing.expectEqual(@as(usize, 60), rc.produced);
    // Steady-state output average equals 1.0
    var avg: f32 = 0;
    for (rout[15..55]) |v| avg += v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), avg / 40.0, 0.15);

    // 2. Arbitrary-rate Farrow resampler on slow sine wave
    var ares = ArbitraryResampler(f32).init(1.5);
    var sin_in: [64]f32 = undefined;
    for (0..64) |i| sin_in[i] = @sin(@as(f32, @floatFromInt(i)) * 0.1);
    var sin_out: [80]f32 = undefined;
    const ac = ares.process(&sin_out, &sin_in);
    try std.testing.expect(ac.produced > 60);
    try std.testing.expect(std.math.isFinite(sin_out[ac.produced - 1]));

    // 3. Fractional delay filter shifts linear ramp exactly by `d`
    var fdtaps: [4]f64 = undefined;
    var fdhist: [8]f64 = undefined;
    var fdf = FractionalDelayFilter(f64, f64).init(&fdtaps, &fdhist, 1.35);
    var ramp_y: f64 = 0;
    for (0..20) |i| ramp_y = fdf.step(@floatFromInt(i));
    try std.testing.expectApproxEqAbs(@as(f64, 19.0 - 1.35), ramp_y, 1e-10);

    // 4. DDC shifts tone at +0.25*fs down to DC and decimates by 4
    var ddc_taps: [8]f32 = @splat(0.125);
    var ddc_hist: [16]types.Cf32 = undefined;
    var ddc = Ddc(f32).init(250.0, 1000.0, &ddc_taps, &ddc_hist, 4);
    var tone: [64]types.Cf32 = undefined;
    for (0..64) |i| tone[i] = types.Cf32.cis(@as(f32, @floatCast(std.math.tau * 0.25 * @as(f64, @floatFromInt(i)))));
    var ddc_out: [16]types.Cf32 = undefined;
    const dc = ddc.process(&ddc_out, &tone);
    try std.testing.expectEqual(@as(usize, 16), dc.produced);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ddc_out[15].re, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), ddc_out[15].im, 1e-4);

    // 5. 8-channel PFB channelizer extracts a tone placed exactly on channel 3!
    const M = 8;
    const P = 4;
    var plan = try fft.FftPlan(f32).init(alloc, M);
    defer plan.deinit(alloc);
    var pfb_proto: [M * P]f32 = @splat(1.0 / @as(f32, M * P));
    var pfb_btaps: [M * P]f32 = undefined;
    PfbChannelizer(f32).buildBranchTaps(&pfb_btaps, &pfb_proto, M);
    var pfb_hist: [M * 2 * P]types.Cf32 = undefined;
    var pfb_pos: [M]usize = undefined;
    var pfb_inbuf: [M]types.Cf32 = undefined;
    var pfb_scr: [64]types.Cf32 = undefined;

    var pfb = PfbChannelizer(f32).init(M, P, &pfb_btaps, &pfb_hist, &pfb_pos, &pfb_inbuf, &plan);
    var wb: [64]types.Cf32 = undefined;
    // Tone at channel k = 3: f = 3/8 cycles/sample
    for (0..64) |i| wb[i] = types.Cf32.cis(@as(f32, @floatCast(std.math.tau * 3.0 / 8.0 * @as(f64, @floatFromInt(i)))));
    var ch_frames: [64]types.Cf32 = undefined;
    const pc = pfb.processStream(&ch_frames, &wb, &pfb_scr);
    try std.testing.expectEqual(@as(usize, 8), pc.produced);
    const last_frame = ch_frames[7 * M .. 8 * M];
    const peak = vec.complexArgmaxMagSq(f32, last_frame).?;
    try std.testing.expectEqual(@as(usize, 3), peak.idx);
    try std.testing.expect(peak.mag_sq > 0.8);

    // 6. Oversampled 2x and 4x PFB isolate channel 3 cleanly with zero hop-to-hop phase jump
    var os_hist: [2 * M * P]types.Cf32 = undefined;
    var ospfb = OversampledPfb(f32).init(M, 2, &pfb_proto, &os_hist, &plan);
    var os_out: [M]types.Cf32 = undefined;
    var h_idx: usize = 0;
    while (h_idx + 4 <= wb.len) : (h_idx += 4) {
        ospfb.processHop(&os_out, wb[h_idx .. h_idx + 4], &pfb_scr);
    }
    const os_peak = vec.complexArgmaxMagSq(f32, &os_out).?;
    try std.testing.expectEqual(@as(usize, 3), os_peak.idx);

    // 4x oversampled PFB (`hop = M / 4 = 2`): verify steady-state output on channel 3
    // is constant (zero hop-to-hop phase jump) across consecutive hops!
    var os4_hist: [2 * M * P]types.Cf32 = undefined;
    var ospfb4 = OversampledPfb(f32).init(M, 4, &pfb_proto, &os4_hist, &plan);
    var os4_prev: [M]types.Cf32 = undefined;
    var os4_curr: [M]types.Cf32 = undefined;
    var h4: usize = 0;
    while (h4 + 2 <= wb.len) : (h4 += 2) {
        os4_prev = os4_curr;
        ospfb4.processHop(&os4_curr, wb[h4 .. h4 + 2], &pfb_scr);
    }
    try std.testing.expectEqual(@as(usize, 3), vec.complexArgmaxMagSq(f32, &os4_curr).?.idx);
    try std.testing.expectApproxEqAbs(os4_prev[3].re, os4_curr[3].re, 1e-4);
    try std.testing.expectApproxEqAbs(os4_prev[3].im, os4_curr[3].im, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), FarrowInterpolator(f32).groupDelay(0.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), FarrowInterpolator(f32).groupDelay(1.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), ArbitraryResampler(f32).init(2.0).groupDelay(), 1e-12);

    // 7. Synthesis filter bank chronological perfect-reconstruction identity check (1-tap prototype = 1)
    var syn_btaps: [M]f32 = @splat(1.0);
    var syn_hist: [2 * M]types.Cf32 = undefined;
    var syn_pos: [M]usize = undefined;
    var syn = PfbSynthesizer(f32).init(M, 1, &syn_btaps, &syn_hist, &syn_pos, &plan);
    var an_btaps: [M]f32 = @splat(1.0);
    var an_hist: [2 * M]types.Cf32 = undefined;
    var an_pos: [M]usize = undefined;
    var an_in: [M]types.Cf32 = undefined;
    var an = PfbChannelizer(f32).init(M, 1, &an_btaps, &an_hist, &an_pos, &an_in, &plan);
    var chans: [M]types.Cf32 = undefined;
    var recon: [M]types.Cf32 = undefined;
    an.processFrame(&chans, wb[0..M], &pfb_scr);
    syn.processFrame(&recon, &chans, &pfb_scr);
    for (0..M) |i| {
        try std.testing.expectApproxEqAbs(wb[i].re, recon[i].re, 1e-5);
        try std.testing.expectApproxEqAbs(wb[i].im, recon[i].im, 1e-5);
    }
}

test "resample: multistage backpressure, PFB PR chronological order, Farrow startup/delay, polyphase wrap, rational proto_len" {
    const alloc = std.testing.allocator;

    // 1. MultistageDecimator loses zero samples under arbitrary output backpressure & tiny scratch across 3 stages
    {
        const taps = [_]f64{1.0};
        var h0: [2]f64 = undefined;
        var h1: [2]f64 = undefined;
        var h2: [2]f64 = undefined;
        var stages_batch = [_]filter.DecimatingFir(f64, f64){
            filter.DecimatingFir(f64, f64).init(&taps, &h0, 2),
            filter.DecimatingFir(f64, f64).init(&taps, &h1, 3),
            filter.DecimatingFir(f64, f64).init(&taps, &h2, 2),
        };
        var dec_batch = MultistageDecimator(f64, f64).init(&stages_batch);

        var input: [36]f64 = undefined;
        for (&input, 0..) |*v, i| v.* = @floatFromInt(i + 1);
        var expected: [8]f64 = undefined;
        var scratch_big: [72]f64 = undefined;
        const bc = dec_batch.process(&expected, &input, &scratch_big);
        try std.testing.expectEqual(@as(usize, 36), bc.consumed);
        try std.testing.expectEqual(@as(usize, 3), bc.produced);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), expected[0], 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 13.0), expected[1], 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 25.0), expected[2], 1e-12);

        // Stream with 1-sample dst capacity and minimal 2-sample scratch!
        dec_batch.reset();
        var streamed: [8]f64 = undefined;
        var scratch_tiny: [2]f64 = undefined;
        var ci: usize = 0;
        var co: usize = 0;
        // Zero-capacity dst must consume nothing
        const zero_cnt = dec_batch.process(streamed[0..0], &input, &scratch_tiny);
        try std.testing.expectEqual(@as(usize, 0), zero_cnt.consumed);
        try std.testing.expectEqual(@as(usize, 0), zero_cnt.produced);

        while (ci < input.len) {
            const sc = dec_batch.process(streamed[co .. co + 1], input[ci..], &scratch_tiny);
            try std.testing.expect(sc.consumed > 0);
            ci += sc.consumed;
            co += sc.produced;
        }
        try std.testing.expectEqual(bc.produced, co);
        for (0..co) |i| try std.testing.expectApproxEqAbs(expected[i], streamed[i], 1e-12);
    }

    // 2. PfbSynthesizer chronological reconstruction for multi-tap PR pair [1,1,0,0, 0,0,1,1] / [0,0,1,1, 1,1,0,0]
    {
        const M = 4;
        const P = 2;
        var plan = try fft.FftPlan(f64).init(alloc, M);
        defer plan.deinit(alloc);
        const proto_a = [_]f64{ 1, 1, 0, 0, 0, 0, 1, 1 };
        const proto_s = [_]f64{ 0, 0, 1, 1, 1, 1, 0, 0 };
        var a_taps: [M * P]f64 = undefined;
        var s_taps: [M * P]f64 = undefined;
        PfbChannelizer(f64).buildBranchTaps(&a_taps, &proto_a, M);
        PfbChannelizer(f64).buildBranchTaps(&s_taps, &proto_s, M);
        var ah: [2 * M * P]types.Cf64 = undefined;
        var sh: [2 * M * P]types.Cf64 = undefined;
        var ap: [M]usize = undefined;
        var sp: [M]usize = undefined;
        var in_buf: [M]types.Cf64 = undefined;
        var analysis = PfbChannelizer(f64).init(M, P, &a_taps, &ah, &ap, &in_buf, &plan);
        var synthesis = PfbSynthesizer(f64).init(M, P, &s_taps, &sh, &sp, &plan);

        const f0 = [_]types.Cf64{
            types.Cf64.init(1, 0.5),
            types.Cf64.init(2, -0.5),
            types.Cf64.init(3, 1.0),
            types.Cf64.init(4, -1.0),
        };
        const f1 = [_]types.Cf64{
            types.Cf64.init(5, 0),
            types.Cf64.init(6, 0),
            types.Cf64.init(7, 0),
            types.Cf64.init(8, 0),
        };
        var chans: [M]types.Cf64 = undefined;
        var out: [M]types.Cf64 = undefined;
        var scr: [64]types.Cf64 = undefined;
        analysis.processFrame(&chans, &f0, &scr);
        synthesis.processFrame(&out, &chans, &scr);
        analysis.processFrame(&chans, &f1, &scr);
        synthesis.processFrame(&out, &chans, &scr);
        for (0..M) |i| {
            try std.testing.expectApproxEqAbs(f0[i].re, out[i].re, 1e-12);
            try std.testing.expectApproxEqAbs(f0[i].im, out[i].im, 1e-12);
        }
    }

    // 3. ArbitraryResampler requires input before emitting and reports exact groupDelay = 2.0 / step_in
    {
        var ares = ArbitraryResampler(f64).init(1.0);
        var empty_out: [2]f64 = undefined;
        const empty_cnt = ares.process(&empty_out, &.{});
        try std.testing.expectEqual(@as(usize, 0), empty_cnt.consumed);
        try std.testing.expectEqual(@as(usize, 0), empty_cnt.produced);

        const imp = [_]f64{ 1, 0, 0, 0, 0, 0 };
        var out1: [6]f64 = undefined;
        const c1 = ares.process(&out1, &imp);
        try std.testing.expectEqual(@as(usize, 6), c1.consumed);
        try std.testing.expectEqual(@as(usize, 6), c1.produced);
        try std.testing.expectApproxEqAbs(@as(f64, 2.0), ares.groupDelay(), 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), out1[2], 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), out1[0], 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), out1[1], 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), out1[3], 1e-12);

        var ares2 = ArbitraryResampler(f64).init(2.0);
        var out2: [8]f64 = undefined;
        _ = ares2.process(&out2, &imp);
        try std.testing.expectApproxEqAbs(@as(f64, 4.0), ares2.groupDelay(), 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), out2[4], 1e-12);
    }

    // 4. PolyphaseResampler interpolates across final branch wrap and is chunk-invariant
    {
        const taps = [_]f64{ 1.0, 0.0 };
        var hist: [2]f64 = undefined;
        var poly = PolyphaseResampler(f64, f64).init(&taps, 2, 4.0, &hist);
        const ones = [_]f64{ 1.0, 1.0 };
        var out: [5]f64 = undefined;
        const cnt = poly.process(&out, &ones);
        try std.testing.expectEqual(@as(usize, 5), cnt.produced);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), out[0], 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 0.5), out[1], 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), out[2], 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 0.5), out[3], 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), out[4], 1e-12);

        // Multi-tap non-constant streaming chunk invariance across 1-sample chunks
        const mtaps = [_]f64{ 0.25, 0.75, 0.5, 0.5, 0.1, 0.9 }; // L = 3, k_len = 2
        var h_b: [4]f64 = undefined;
        var h_s: [4]f64 = undefined;
        var p_batch = PolyphaseResampler(f64, f64).init(&mtaps, 3, 2.3, &h_b);
        var p_stream = PolyphaseResampler(f64, f64).init(&mtaps, 3, 2.3, &h_s);
        var sig: [16]f64 = undefined;
        for (&sig, 0..) |*v, i| v.* = @sin(@as(f64, @floatFromInt(i)) * 0.37) + 0.2 * @as(f64, @floatFromInt(i));
        var yb: [32]f64 = undefined;
        var ys: [32]f64 = undefined;
        const bc = p_batch.process(&yb, &sig);
        var ci: usize = 0;
        var co: usize = 0;
        while (co < bc.produced) {
            const end = @min(sig.len, ci + 1);
            const sc = p_stream.process(ys[co .. co + 1], sig[ci..end]);
            try std.testing.expect(sc.consumed > 0 or sc.produced > 0);
            ci += sc.consumed;
            co += sc.produced;
        }
        for (0..bc.produced) |i| try std.testing.expectApproxEqAbs(yb[i], ys[i], 1e-12);
    }

    // 5. RationalResampler.initWithProtoLen reports exact unpadded groupDelay (N - 1) / (2 * L)
    {
        const proto = [_]f64{ 1.0, 2.0, 1.0 };
        var poly: [4]f64 = undefined;
        RationalResampler(f64, f64).buildPolyphaseTaps(&poly, &proto, 2);
        var rh: [4]f64 = undefined;
        const rat = RationalResampler(f64, f64).initWithProtoLen(&poly, proto.len, 2, 1, &rh);
        try std.testing.expectApproxEqAbs(@as(f64, 0.5), rat.groupDelay(), 1e-12);
    }
}
