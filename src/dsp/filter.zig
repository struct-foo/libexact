//! Digital Filtering and Convolution Primitives (`libexact.dsp.filter`).
//!
//! Zero-allocation steady-state streaming filters with deterministic `reset()`,
//! explicit `groupDelay()` reporting, and explicit `StreamCounts`:
//! - Direct, Complex, Complex-Input/Real-Tap SIMD FIR, Symmetric FIR (`TapSymmetry`),
//!   Half-Band FIR, Decimating FIR, Interpolating FIR, and Polyphase FIR
//! - Arbitrary-order IIR (Direct Form II Transposed), Biquad & Cascaded SOS
//! - DC Blocker, Moving Average / Boxcar, Exponential Moving Average, Sliding Window Sum
//! - Direct Convolution, FFT Convolution, Overlap-Add, Overlap-Save, Matched Filter
//! - Bit-exact `i64` CIC Decimator and CIC Interpolator
//!
//! Example:
//! ```zig
//! const dsp = libexact.dsp;
//! const taps = [_]f32{ 0.25, 0.5, 0.25 };
//! var rev: [3]f32 = undefined;
//! dsp.filter.FirFilter(f32, f32).reverseTaps(&rev, &taps);
//! var hist: [6]f32 = undefined;
//! var fir = dsp.filter.FirFilter(f32, f32).init(&rev, &hist);
//! const imp = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
//! var out: [4]f32 = undefined;
//! const cnt = fir.process(&out, &imp);
//! try std.testing.expectEqual(@as(usize, 4), cnt.produced);
//! try std.testing.expectApproxEqAbs(@as(f32, 0.5), out[1], 1e-6);
//! ```

const std = @import("std");
const types = @import("types.zig");
const vec = @import("vec.zig");
const fft = @import("fft.zig");

const Complex = types.Complex;
const StreamCounts = types.StreamCounts;
const loadVec = types.loadVec;

/// Interleaved scalar lane count per complex sample (`{ re, im }`).
const COMPLEX_LANES: comptime_int = 2;

/// Maximum pole radius `r` permitted by `DcBlocker`.
///
/// Clamping `r` strictly inside the unit circle (`0 <= r <= DC_BLOCKER_MAX_POLE < 1`)
/// guarantees BIBO stability of the first-order IIR recurrence
/// `y[n] = x[n] - x[n - 1] + r * y[n - 1]` while allowing ultra-narrow DC notches.
pub const DC_BLOCKER_MAX_POLE: f64 = 0.999999;

/// Periodic exact ring-buffer resynchronization interval (in samples) for `MovingAverage`
/// and `slidingWindowSum`.
///
/// Incremental O(1) running updates accumulate floating-point rounding drift over long
/// streams; recomputing the exact sum every 4096 samples (and immediately on catastrophic
/// cancellation) bounds cumulative drift while keeping amortized overhead negligible.
pub const SLIDING_SUM_RESYNC_PERIOD: u32 = 4096;

/// Relative magnitude drop ratio triggering immediate compensated recomputation in
/// sliding window sum / moving average accumulators when catastrophic cancellation occurs.
const SLIDING_SUM_CANCEL_RATIO: f64 = 1e-4;

/// Output sizing policy for linear convolution and matched filtering.
pub const ConvMode = enum(u8) {
    full = 0,
    same = 1,
    valid = 2,
};

/// Linear-phase FIR tap symmetry classification (`h[k] = ±h[N - 1 - k]`).
pub const TapSymmetry = enum(u8) {
    /// Even symmetry (`h[k] == h[N - 1 - k]`, Type I / II linear-phase FIR).
    symmetric,
    /// Odd symmetry (`h[k] == -h[N - 1 - k]`, Type III / IV differentiator / Hilbert FIR).
    antisymmetric,
};

comptime {
    std.debug.assert(DC_BLOCKER_MAX_POLE > 0.0 and DC_BLOCKER_MAX_POLE < 1.0);
    std.debug.assert(SLIDING_SUM_RESYNC_PERIOD > 0);
}

// =============================================================================
// High-Performance Complex-Input × Real-Tap SIMD Dot Core
// =============================================================================

/// Compute `sum_{k=0}^{N-1} complex_buf[k] * real_taps[k]` with SIMD vectorization.
/// Hot path for SDR baseband channel filters (complex IQ × real prototype taps).
pub inline fn dotComplexReal(comptime T: type, c: []const Complex(T), h: []const T) Complex(T) {
    std.debug.assert(c.len == h.len);
    comptime std.debug.assert(types.isFloat(T));
    comptime std.debug.assert(@sizeOf(Complex(T)) == COMPLEX_LANES * @sizeOf(T));
    const L = comptime types.simdWidth(T);
    const V = @Vector(L, T);
    const V2 = @Vector(COMPLEX_LANES * L, T);
    const cf = std.mem.bytesAsSlice(T, std.mem.sliceAsBytes(c));
    var acc: V2 = @splat(0);
    var i: usize = 0;
    while (i + L <= h.len) : (i += L) {
        const vh = loadVec(V, h, i);
        const vh2: V2 = std.simd.interlace(.{ vh, vh });
        const vc = loadVec(V2, cf, COMPLEX_LANES * i);
        acc = @mulAdd(V2, vc, vh2, acc);
    }
    const acc_re, const acc_im = std.simd.deinterlace(COMPLEX_LANES, acc);
    var sum_re: T = @reduce(.Add, acc_re);
    var sum_im: T = @reduce(.Add, acc_im);
    while (i < h.len) : (i += 1) {
        sum_re = @mulAdd(T, c[i].re, h[i], sum_re);
        sum_im = @mulAdd(T, c[i].im, h[i], sum_im);
    }
    return Complex(T).init(sum_re, sum_im);
}

// =============================================================================
// FIR Filters (Real, Complex×Real, Complex×Complex, Symmetric, Half-Band)
// =============================================================================

/// Streaming zero-allocation FIR filter using a caller-supplied double-length
/// history buffer (`history.len >= 2 * taps.len`) so every dot product is a single
/// contiguous SIMD pass with zero wrap-around branches.
///
/// Supports:
/// - `SampleT = f32/f64, TapT = f32/f64` (real FIR)
/// - `SampleT = Complex(f32/f64), TapT = f32/f64` (complex IQ × real taps hot path)
/// - `SampleT = Complex(f32/f64), TapT = Complex(f32/f64)` (full complex FIR)
pub fn FirFilter(comptime SampleT: type, comptime TapT: type) type {
    return struct {
        const Self = @This();
        const is_complex_sample = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
        const is_complex_tap = (@typeInfo(TapT) == .@"struct" and @hasField(TapT, "re"));
        const ScalarT = if (is_complex_sample) SampleT.Scalar else SampleT;

        /// Reversed taps (`rev_taps[k] = h[N - 1 - k]`) stored in caller buffer for forward SIMD dot.
        rev_taps: []const TapT,
        /// Caller-provided history buffer of length `>= 2 * rev_taps.len`.
        history: []SampleT,
        pos: usize = 0,

        /// Prepare reversed taps into `rev_taps_buf` (`rev_taps_buf.len == taps.len`) using
        /// `std.mem.reverse`. Safe for both out-of-place and in-place (`rev_taps_buf.ptr == taps.ptr`).
        pub fn reverseTaps(rev_taps_buf: []TapT, taps: []const TapT) void {
            std.debug.assert(rev_taps_buf.len == taps.len);
            if (rev_taps_buf.ptr != taps.ptr) {
                @memcpy(rev_taps_buf, taps);
            }
            std.mem.reverse(TapT, rev_taps_buf);
        }

        pub fn historyLen(num_taps: usize) usize {
            return 2 * num_taps;
        }

        pub fn init(rev_taps: []const TapT, history: []SampleT) Self {
            std.debug.assert(rev_taps.len > 0 and history.len >= historyLen(rev_taps.len));
            var self = Self{
                .rev_taps = rev_taps,
                .history = history[0..historyLen(rev_taps.len)],
                .pos = 0,
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.history, zeroSample());
            self.pos = 0;
        }

        /// Group delay in samples for a linear-phase symmetric FIR: `(N - 1) / 2`.
        pub fn groupDelay(self: *const Self) f64 {
            return @as(f64, @floatFromInt(self.rev_taps.len - 1)) * 0.5;
        }

        inline fn zeroSample() SampleT {
            return if (comptime is_complex_sample) SampleT.zero() else 0;
        }

        inline fn pushAndDot(self: *Self, x: SampleT) SampleT {
            const n = self.rev_taps.len;
            self.history[self.pos] = x;
            self.history[self.pos + n] = x;
            const win = self.history[self.pos + 1 .. self.pos + 1 + n];
            self.pos += 1;
            if (self.pos == n) self.pos = 0;

            if (comptime is_complex_sample and !is_complex_tap) {
                return dotComplexReal(ScalarT, win, self.rev_taps);
            } else if (comptime is_complex_sample and is_complex_tap) {
                return vec.complexDot(ScalarT, win, self.rev_taps);
            } else {
                return vec.dot(ScalarT, win, self.rev_taps);
            }
        }

        pub fn step(self: *Self, x: SampleT) SampleT {
            return self.pushAndDot(x);
        }

        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT) StreamCounts {
            const n = @min(dst.len, src.len);
            for (0..n) |i| dst[i] = self.pushAndDot(src[i]);
            return .{ .consumed = n, .produced = n };
        }
    };
}

/// Linear-phase symmetric FIR filter exploiting `h[k] == ±h[N - 1 - k]` to halve multiplications.
///
/// ```zig
/// const dsp = libexact.dsp;
/// const half_taps = [_]f32{ 0.1, 0.25, 0.3 }; // full taps: [0.1, 0.25, 0.3, 0.25, 0.1]
/// var hist: [10]f32 = undefined;
/// var sym = dsp.filter.SymmetricFir(f32, f32).init(&half_taps, 5, .symmetric, &hist);
/// try std.testing.expectApproxEqAbs(@as(f32, 0.1), sym.step(1.0), 1e-6);
/// try std.testing.expectApproxEqAbs(@as(f32, 0.25), sym.step(0.0), 1e-6);
/// try std.testing.expectApproxEqAbs(@as(f32, 0.3), sym.step(0.0), 1e-6);
/// ```
pub fn SymmetricFir(comptime SampleT: type, comptime TapT: type) type {
    return struct {
        const Self = @This();
        const is_complex_sample = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));

        /// First `ceil(N / 2)` taps (`h[0 .. (N + 1) / 2]`).
        half_taps: []const TapT,
        num_taps: usize,
        symmetry: TapSymmetry,
        history: []SampleT,
        pos: usize = 0,

        pub fn historyLen(num_taps: usize) usize {
            return 2 * num_taps;
        }

        pub fn init(half_taps: []const TapT, num_taps: usize, symmetry: TapSymmetry, history: []SampleT) Self {
            std.debug.assert(num_taps > 0 and half_taps.len == (num_taps + 1) / 2);
            std.debug.assert(history.len >= historyLen(num_taps));
            var self = Self{
                .half_taps = half_taps,
                .num_taps = num_taps,
                .symmetry = symmetry,
                .history = history[0..historyLen(num_taps)],
                .pos = 0,
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.history, if (comptime is_complex_sample) SampleT.zero() else 0);
            self.pos = 0;
        }

        pub fn groupDelay(self: *const Self) f64 {
            return @as(f64, @floatFromInt(self.num_taps - 1)) * 0.5;
        }

        pub fn step(self: *Self, x: SampleT) SampleT {
            const n = self.num_taps;
            self.history[self.pos] = x;
            self.history[self.pos + n] = x;
            // window[0] is oldest sample x[t - (N - 1)], window[N - 1] is newest x[t]
            const win = self.history[self.pos + 1 .. self.pos + 1 + n];
            self.pos += 1;
            if (self.pos == n) self.pos = 0;

            const pairs = n / 2;
            if (comptime is_complex_sample) {
                var acc = SampleT.zero();
                for (0..pairs) |k| {
                    const a = win[n - 1 - k];
                    const b = win[k];
                    const pair_val = switch (self.symmetry) {
                        .symmetric => a.add(b),
                        .antisymmetric => a.sub(b),
                    };
                    acc = acc.add(pair_val.scale(self.half_taps[k]));
                }
                if ((n & 1) == 1 and self.symmetry == .symmetric) {
                    acc = acc.add(win[pairs].scale(self.half_taps[pairs]));
                }
                return acc;
            } else {
                var acc: SampleT = 0;
                for (0..pairs) |k| {
                    const a = win[n - 1 - k];
                    const b = win[k];
                    const pair_val = switch (self.symmetry) {
                        .symmetric => a + b,
                        .antisymmetric => a - b,
                    };
                    acc = @mulAdd(SampleT, pair_val, self.half_taps[k], acc);
                }
                if ((n & 1) == 1 and self.symmetry == .symmetric) {
                    acc = @mulAdd(SampleT, win[pairs], self.half_taps[pairs], acc);
                }
                return acc;
            }
        }

        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT) StreamCounts {
            const n = @min(dst.len, src.len);
            for (0..n) |i| dst[i] = self.step(src[i]);
            return .{ .consumed = n, .produced = n };
        }
    };
}

/// Decimating FIR filter (computes dot product only once every `M` input samples).
pub fn DecimatingFir(comptime SampleT: type, comptime TapT: type) type {
    return struct {
        const Self = @This();
        const is_complex_sample = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
        const is_complex_tap = (@typeInfo(TapT) == .@"struct" and @hasField(TapT, "re"));
        const ScalarT = if (is_complex_sample) SampleT.Scalar else SampleT;

        rev_taps: []const TapT,
        history: []SampleT,
        decimation: usize,
        pos: usize = 0,
        phase: usize = 0,

        pub fn historyLen(num_taps: usize) usize {
            return 2 * num_taps;
        }

        pub fn init(rev_taps: []const TapT, history: []SampleT, decimation: usize) Self {
            std.debug.assert(rev_taps.len > 0 and decimation >= 1 and history.len >= historyLen(rev_taps.len));
            var self = Self{
                .rev_taps = rev_taps,
                .history = history[0..historyLen(rev_taps.len)],
                .decimation = decimation,
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.history, if (comptime is_complex_sample) SampleT.zero() else 0);
            self.pos = 0;
            self.phase = 0;
        }

        /// Group delay in input samples.
        pub fn groupDelay(self: *const Self) f64 {
            return @as(f64, @floatFromInt(self.rev_taps.len - 1)) * 0.5;
        }

        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT) StreamCounts {
            const n = self.rev_taps.len;
            var consumed: usize = 0;
            var produced: usize = 0;
            while (consumed < src.len and produced < dst.len) {
                const x = src[consumed];
                consumed += 1;
                self.history[self.pos] = x;
                self.history[self.pos + n] = x;
                const win_start = self.pos + 1;
                self.pos += 1;
                if (self.pos == n) self.pos = 0;

                if (self.phase == 0) {
                    const win = self.history[win_start .. win_start + n];
                    dst[produced] = if (comptime is_complex_sample and !is_complex_tap)
                        dotComplexReal(ScalarT, win, self.rev_taps)
                    else if (comptime is_complex_sample and is_complex_tap)
                        vec.complexDot(ScalarT, win, self.rev_taps)
                    else
                        vec.dot(ScalarT, win, self.rev_taps);
                    produced += 1;
                }
                self.phase += 1;
                if (self.phase == self.decimation) self.phase = 0;
            }
            return .{ .consumed = consumed, .produced = produced };
        }
    };
}

/// Polyphase Interpolating FIR filter (zero-skipping interpolation by integer `L`).
pub fn InterpolatingFir(comptime SampleT: type, comptime TapT: type) type {
    return struct {
        const Self = @This();
        const is_complex_sample = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
        const ScalarT = if (is_complex_sample) SampleT.Scalar else SampleT;

        /// Polyphase table laid out as `L` rows of length `taps_per_phase`, each row reversed in time.
        poly_taps: []const TapT,
        interp: usize,
        taps_per_phase: usize,
        /// Unpadded prototype filter length `N` used for `groupDelay()`.
        proto_len: usize,
        history: []SampleT,
        pos: usize = 0,
        out_phase: usize = 0,

        pub fn polyTapsLen(num_taps: usize, interp: usize) usize {
            std.debug.assert(num_taps >= 1 and interp >= 1);
            return ((num_taps - 1) / interp + 1) * interp;
        }

        pub fn historyLen(num_taps: usize, interp: usize) usize {
            std.debug.assert(num_taps >= 1 and interp >= 1);
            return 2 * ((num_taps - 1) / interp + 1);
        }

        /// Decompose prototype FIR `taps` into reversed polyphase branches (`poly_buf.len >= polyTapsLen`).
        pub fn buildPolyphaseTaps(poly_buf: []TapT, taps: []const TapT, interp: usize) void {
            std.debug.assert(taps.len > 0 and interp >= 1);
            const k_len = (taps.len - 1) / interp + 1;
            std.debug.assert(poly_buf.len >= k_len * interp);
            for (0..interp) |p| {
                for (0..k_len) |k| {
                    const idx = k * interp + p;
                    const val: TapT = if (idx < taps.len) taps[idx] else 0;
                    // Store reversed so dot product matches chronological history window
                    poly_buf[p * k_len + (k_len - 1 - k)] = val;
                }
            }
        }

        /// Initialize an integer `interp`-factor polyphase interpolator.
        /// Assumes the unpadded prototype length equals `poly_taps.len`; when the original
        /// prototype length was padded up to a multiple of `interp`, call `initWithProtoLen`
        /// so `groupDelay()` reports the unpadded delay `(proto_len - 1) / 2`.
        pub fn init(poly_taps: []const TapT, interp: usize, history: []SampleT) Self {
            return initWithProtoLen(poly_taps, poly_taps.len, interp, history);
        }

        /// Initialize an integer `interp`-factor polyphase interpolator while preserving
        /// the original unpadded prototype filter length `proto_len` for `groupDelay()`.
        pub fn initWithProtoLen(
            poly_taps: []const TapT,
            proto_len: usize,
            interp: usize,
            history: []SampleT,
        ) Self {
            std.debug.assert(interp >= 1 and poly_taps.len >= interp and (poly_taps.len % interp) == 0);
            std.debug.assert(proto_len >= 1 and proto_len <= poly_taps.len);
            const k_len = poly_taps.len / interp;
            std.debug.assert(history.len >= 2 * k_len);
            var self = Self{
                .poly_taps = poly_taps,
                .interp = interp,
                .taps_per_phase = k_len,
                .proto_len = proto_len,
                .history = history[0 .. 2 * k_len],
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.history, if (comptime is_complex_sample) SampleT.zero() else 0);
            self.pos = 0;
            self.out_phase = 0;
        }

        /// Group delay in output samples for a linear-phase symmetric prototype of length `proto_len`:
        /// `(proto_len - 1) / 2`.
        pub fn groupDelay(self: *const Self) f64 {
            return @as(f64, @floatFromInt(self.proto_len - 1)) * 0.5;
        }

        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT) StreamCounts {
            const k_len = self.taps_per_phase;
            var consumed: usize = 0;
            var produced: usize = 0;
            while (produced < dst.len) {
                if (self.out_phase == 0) {
                    if (consumed >= src.len) break;
                    const x = src[consumed];
                    consumed += 1;
                    self.history[self.pos] = x;
                    self.history[self.pos + k_len] = x;
                    self.pos += 1;
                    if (self.pos == k_len) self.pos = 0;
                }
                const win = self.history[self.pos .. self.pos + k_len];
                const branch = self.poly_taps[self.out_phase * k_len .. (self.out_phase + 1) * k_len];
                dst[produced] = if (comptime is_complex_sample)
                    dotComplexReal(ScalarT, win, branch)
                else
                    vec.dot(ScalarT, win, branch);
                produced += 1;
                self.out_phase += 1;
                if (self.out_phase == self.interp) self.out_phase = 0;
            }
            return .{ .consumed = consumed, .produced = produced };
        }
    };
}

/// Half-Band FIR filter (`N = 4*K - 1`, symmetric with zero even taps around center tap).
/// Exploits 50% zero-tap sparsity for ~2× speedup in 1:1 filtering and 2:1 decimation.
pub fn HalfBandFir(comptime SampleT: type, comptime TapT: type) type {
    return struct {
        const Self = @This();
        const is_complex_sample = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));

        /// Non-zero odd-offset symmetric taps `[h[center - 1], h[center - 3], ..., h[0]]` (`K` entries).
        odd_taps: []const TapT,
        center_tap: TapT,
        num_taps: usize,
        history: []SampleT,
        pos: usize = 0,
        decim_phase: u1 = 0,

        pub fn historyLen(num_odd_pairs: usize) usize {
            std.debug.assert(num_odd_pairs >= 1);
            return 2 * (4 * num_odd_pairs - 1);
        }

        /// Extract `odd_taps` (`K` elements) from a full symmetric half-band filter of length `4*K - 1`.
        pub fn extractOddTaps(odd_out: []TapT, full_taps: []const TapT) TapT {
            const n = full_taps.len;
            std.debug.assert(n >= 3 and ((n + 1) % 4) == 0);
            const k_cnt = (n + 1) / 4;
            const center = n / 2;
            std.debug.assert(odd_out.len == k_cnt);
            for (0..k_cnt) |i| {
                odd_out[i] = full_taps[center - (2 * i + 1)];
            }
            return full_taps[center];
        }

        pub fn init(odd_taps: []const TapT, center_tap: TapT, history: []SampleT) Self {
            std.debug.assert(odd_taps.len > 0);
            const n = 4 * odd_taps.len - 1;
            std.debug.assert(history.len >= 2 * n);
            var self = Self{
                .odd_taps = odd_taps,
                .center_tap = center_tap,
                .num_taps = n,
                .history = history[0 .. 2 * n],
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.history, if (comptime is_complex_sample) SampleT.zero() else 0);
            self.pos = 0;
            self.decim_phase = 0;
        }

        pub fn groupDelay(self: *const Self) f64 {
            return @as(f64, @floatFromInt(self.num_taps - 1)) * 0.5;
        }

        inline fn evalCurrent(self: *const Self, win_start: usize) SampleT {
            const win = self.history[win_start .. win_start + self.num_taps];
            const center = self.num_taps / 2;
            if (comptime is_complex_sample) {
                var acc = win[center].scale(self.center_tap);
                for (self.odd_taps, 0..) |h, i| {
                    const off = 2 * i + 1;
                    acc = acc.add(win[center - off].add(win[center + off]).scale(h));
                }
                return acc;
            } else {
                var acc: SampleT = win[center] * self.center_tap;
                for (self.odd_taps, 0..) |h, i| {
                    const off = 2 * i + 1;
                    acc = @mulAdd(SampleT, win[center - off] + win[center + off], h, acc);
                }
                return acc;
            }
        }

        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT) StreamCounts {
            const n = self.num_taps;
            const len = @min(dst.len, src.len);
            for (0..len) |i| {
                const x = src[i];
                self.history[self.pos] = x;
                self.history[self.pos + n] = x;
                const ws = self.pos + 1;
                self.pos += 1;
                if (self.pos == n) self.pos = 0;
                dst[i] = self.evalCurrent(ws);
            }
            return .{ .consumed = len, .produced = len };
        }

        /// Half-band decimate-by-2 (evaluates only every 2nd sample).
        pub fn decimate2(self: *Self, dst: []SampleT, src: []const SampleT) StreamCounts {
            const n = self.num_taps;
            var consumed: usize = 0;
            var produced: usize = 0;
            while (consumed < src.len and produced < dst.len) {
                const x = src[consumed];
                consumed += 1;
                self.history[self.pos] = x;
                self.history[self.pos + n] = x;
                const ws = self.pos + 1;
                self.pos += 1;
                if (self.pos == n) self.pos = 0;
                if (self.decim_phase == 0) {
                    dst[produced] = self.evalCurrent(ws);
                    produced += 1;
                }
                self.decim_phase ^= 1;
            }
            return .{ .consumed = consumed, .produced = produced };
        }
    };
}

/// Explicit `P`-branch Polyphase FIR filter bank (building block for resamplers and PFBs).
pub fn PolyphaseFir(comptime SampleT: type, comptime TapT: type) type {
    return struct {
        const Self = @This();
        const is_complex_sample = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
        const ScalarT = if (is_complex_sample) SampleT.Scalar else SampleT;

        /// `num_branches` rows of `taps_per_branch` reversed taps.
        branch_taps: []const TapT,
        num_branches: usize,
        taps_per_branch: usize,
        /// Per-branch double-buffered histories: length `num_branches * 2 * taps_per_branch`.
        histories: []SampleT,
        positions: []usize,

        pub fn historiesLen(num_branches: usize, taps_per_branch: usize) usize {
            return num_branches * 2 * taps_per_branch;
        }

        pub fn init(
            branch_taps: []const TapT,
            num_branches: usize,
            taps_per_branch: usize,
            histories: []SampleT,
            positions: []usize,
        ) Self {
            std.debug.assert(num_branches > 0 and taps_per_branch > 0);
            std.debug.assert(branch_taps.len == num_branches * taps_per_branch);
            std.debug.assert(histories.len >= historiesLen(num_branches, taps_per_branch));
            std.debug.assert(positions.len >= num_branches);
            var self = Self{
                .branch_taps = branch_taps,
                .num_branches = num_branches,
                .taps_per_branch = taps_per_branch,
                .histories = histories[0..historiesLen(num_branches, taps_per_branch)],
                .positions = positions[0..num_branches],
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.histories, if (comptime is_complex_sample) SampleT.zero() else 0);
            @memset(self.positions, 0);
        }

        pub fn groupDelay(self: *const Self) f64 {
            return @as(f64, @floatFromInt(self.num_branches * self.taps_per_branch - 1)) * 0.5;
        }

        /// Push one sample into branch `b` and return that branch's filtered output.
        pub fn stepBranch(self: *Self, b: usize, x: SampleT) SampleT {
            std.debug.assert(b < self.num_branches);
            const k = self.taps_per_branch;
            const h_base = b * 2 * k;
            const p = self.positions[b];
            self.histories[h_base + p] = x;
            self.histories[h_base + p + k] = x;
            const win = self.histories[h_base + p + 1 .. h_base + p + 1 + k];
            self.positions[b] = if (p + 1 == k) 0 else p + 1;
            const taps = self.branch_taps[b * k .. (b + 1) * k];
            return if (comptime is_complex_sample)
                dotComplexReal(ScalarT, win, taps)
            else
                vec.dot(ScalarT, win, taps);
        }
    };
}

// =============================================================================
// IIR, Biquad / Cascaded Second-Order Sections, DC Block, Moving Average, EMA
// =============================================================================

/// Arbitrary-order Direct Form II Transposed IIR filter (`a[0]` normalized to `1.0`).
pub fn IirFilter(comptime T: type) type {
    comptime std.debug.assert(types.isFloat(T));
    return struct {
        const Self = @This();

        b: []const T,
        a: []const T,
        /// Caller-provided state buffer of length `max(b.len, a.len) - 1`.
        state: []T,

        pub fn stateLen(b_len: usize, a_len: usize) usize {
            const m = @max(b_len, a_len);
            return if (m > 0) m - 1 else 0;
        }

        pub fn init(b: []const T, a: []const T, state: []T) Self {
            std.debug.assert(b.len >= 1 and a.len >= 1 and a[0] != 0);
            const sl = stateLen(b.len, a.len);
            std.debug.assert(state.len >= sl);
            var self = Self{ .b = b, .a = a, .state = state[0..sl] };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.state, 0);
        }

        pub fn step(self: *Self, x: T) T {
            const inv_a0: T = 1.0 / self.a[0];
            const b0 = self.b[0] * inv_a0;
            const y = if (self.state.len > 0) @mulAdd(T, b0, x, self.state[0]) else b0 * x;
            for (0..self.state.len) |k| {
                const next_s = if (k + 1 < self.state.len) self.state[k + 1] else 0;
                const bk = if (k + 1 < self.b.len) self.b[k + 1] * inv_a0 else 0;
                const ak = if (k + 1 < self.a.len) self.a[k + 1] * inv_a0 else 0;
                self.state[k] = @mulAdd(T, bk, x, @mulAdd(T, -ak, y, next_s));
            }
            return y;
        }

        pub fn process(self: *Self, dst: []T, src: []const T) StreamCounts {
            const n = @min(dst.len, src.len);
            for (0..n) |i| dst[i] = self.step(src[i]);
            return .{ .consumed = n, .produced = n };
        }
    };
}

/// Second-Order Section (Biquad) coefficients (normalized so `a0 == 1`).
pub fn BiquadCoeffs(comptime T: type) type {
    return extern struct {
        b0: T,
        b1: T,
        b2: T,
        a1: T,
        a2: T,
    };
}

/// Direct Form II Transposed Biquad filter supporting real (`f32`/`f64`) or complex (`Complex(f32/f64)`) signals.
pub fn Biquad(comptime SampleT: type) type {
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    const T = if (is_c) SampleT.Scalar else SampleT;
    comptime std.debug.assert(types.isFloat(T));
    return struct {
        const Self = @This();

        c: BiquadCoeffs(T),
        z1: SampleT = zeroVal(),
        z2: SampleT = zeroVal(),

        inline fn zeroVal() SampleT {
            return if (comptime is_c) SampleT.zero() else 0;
        }

        pub fn init(coeffs: BiquadCoeffs(T)) Self {
            return .{ .c = coeffs };
        }

        pub fn reset(self: *Self) void {
            self.z1 = zeroVal();
            self.z2 = zeroVal();
        }

        pub inline fn step(self: *Self, x: SampleT) SampleT {
            if (comptime is_c) {
                const y = x.scale(self.c.b0).add(self.z1);
                self.z1 = x.scale(self.c.b1).sub(y.scale(self.c.a1)).add(self.z2);
                self.z2 = x.scale(self.c.b2).sub(y.scale(self.c.a2));
                return y;
            } else {
                const y = @mulAdd(T, self.c.b0, x, self.z1);
                self.z1 = @mulAdd(T, self.c.b1, x, @mulAdd(T, -self.c.a1, y, self.z2));
                self.z2 = @mulAdd(T, self.c.b2, x, -self.c.a2 * y);
                return y;
            }
        }

        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT) StreamCounts {
            const n = @min(dst.len, src.len);
            for (0..n) |i| dst[i] = self.step(src[i]);
            return .{ .consumed = n, .produced = n };
        }
    };
}

/// Cascaded Second-Order Sections (SOS) IIR filter operating over caller-provided biquad array.
pub fn BiquadCascade(comptime SampleT: type) type {
    return struct {
        const Self = @This();
        sections: []Biquad(SampleT),

        pub fn init(sections: []Biquad(SampleT)) Self {
            return .{ .sections = sections };
        }

        pub fn reset(self: *Self) void {
            for (self.sections) |*s| s.reset();
        }

        pub inline fn step(self: *Self, x: SampleT) SampleT {
            var v = x;
            for (self.sections) |*s| v = s.step(v);
            return v;
        }

        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT) StreamCounts {
            const n = @min(dst.len, src.len);
            for (0..n) |i| dst[i] = self.step(src[i]);
            return .{ .consumed = n, .produced = n };
        }
    };
}

/// First-order DC-blocking filter: `y[n] = x[n] - x[n - 1] + r * y[n - 1]`,
/// with pole radius `r` clamped to `[0, DC_BLOCKER_MAX_POLE]` for strict BIBO stability.
///
/// ```zig
/// var dcb = libexact.dsp.filter.DcBlocker(f32).init(0.95);
/// var y: f32 = 0.0;
/// for (0..300) |_| y = dcb.step(1.0);
/// try std.testing.expect(@abs(y) < 1e-4);
/// ```
pub fn DcBlocker(comptime SampleT: type) type {
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    const T = if (is_c) SampleT.Scalar else SampleT;
    comptime std.debug.assert(types.isFloat(T));
    return struct {
        const Self = @This();

        r: T,
        prev_x: SampleT = zeroVal(),
        prev_y: SampleT = zeroVal(),

        inline fn zeroVal() SampleT {
            return if (comptime is_c) SampleT.zero() else 0;
        }

        pub fn init(r: T) Self {
            const max_pole: T = if (comptime T == f16)
                @as(f16, 1.0) - std.math.floatEps(f16) * 0.5
            else
                @floatCast(DC_BLOCKER_MAX_POLE);
            const safe_r: T = if (std.math.isNan(r)) 0.0 else std.math.clamp(r, @as(T, 0.0), max_pole);
            return .{ .r = safe_r };
        }

        pub fn reset(self: *Self) void {
            self.prev_x = zeroVal();
            self.prev_y = zeroVal();
        }

        pub inline fn step(self: *Self, x: SampleT) SampleT {
            const y = if (comptime is_c)
                x.sub(self.prev_x).add(self.prev_y.scale(self.r))
            else
                (x - self.prev_x) + self.r * self.prev_y;
            self.prev_x = x;
            self.prev_y = y;
            return y;
        }

        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT) StreamCounts {
            const n = @min(dst.len, src.len);
            for (0..n) |i| dst[i] = self.step(src[i]);
            return .{ .consumed = n, .produced = n };
        }
    };
}

/// Overflow-safe Neumaier compensated mean `sum(x / N)` of a real floating-point slice into `f64`.
/// Scales each term by `1 / (2 * N)` before summation so representable averages such as
/// `[1e308, 1e308]` never overflow intermediate sums; propagates `NaN` and `±inf` cleanly.
fn neumaierMeanReal(comptime T: type, slice: []const T) f64 {
    if (slice.len == 0) return 0.0;
    const scale: f64 = 2.0 * @as(f64, @floatFromInt(slice.len));
    var sum: f64 = 0.0;
    var comp: f64 = 0.0;
    var has_pos_inf = false;
    var has_neg_inf = false;
    for (slice) |v| {
        const x: f64 = @floatCast(v);
        if (std.math.isNan(x)) return std.math.nan(f64);
        if (std.math.isPositiveInf(x)) {
            has_pos_inf = true;
            continue;
        }
        if (std.math.isNegativeInf(x)) {
            has_neg_inf = true;
            continue;
        }
        if (has_pos_inf or has_neg_inf) continue;
        const xs = x / scale;
        const t = sum + xs;
        if (@abs(sum) >= @abs(xs)) {
            comp += (sum - t) + xs;
        } else {
            comp += (xs - t) + sum;
        }
        sum = t;
    }
    if (has_pos_inf and has_neg_inf) return std.math.nan(f64);
    if (has_pos_inf) return std.math.inf(f64);
    if (has_neg_inf) return -std.math.inf(f64);
    return (sum + comp) * 2.0;
}

/// Overflow-safe Neumaier compensated mean of a complex floating-point slice into `Complex(f64)`.
fn neumaierMeanComplex(comptime SampleT: type, slice: []const SampleT) Complex(f64) {
    if (slice.len == 0) return Complex(f64).zero();
    const scale: f64 = 2.0 * @as(f64, @floatFromInt(slice.len));
    var sum_re: f64 = 0.0;
    var comp_re: f64 = 0.0;
    var pos_inf_re = false;
    var neg_inf_re = false;
    var nan_re = false;
    var sum_im: f64 = 0.0;
    var comp_im: f64 = 0.0;
    var pos_inf_im = false;
    var neg_inf_im = false;
    var nan_im = false;
    for (slice) |v| {
        const xr: f64 = @floatCast(v.re);
        if (std.math.isNan(xr)) {
            nan_re = true;
        } else if (std.math.isPositiveInf(xr)) {
            pos_inf_re = true;
        } else if (std.math.isNegativeInf(xr)) {
            neg_inf_re = true;
        } else if (!nan_re and !pos_inf_re and !neg_inf_re) {
            const xrs = xr / scale;
            const tr = sum_re + xrs;
            if (@abs(sum_re) >= @abs(xrs)) {
                comp_re += (sum_re - tr) + xrs;
            } else {
                comp_re += (xrs - tr) + sum_re;
            }
            sum_re = tr;
        }

        const xi: f64 = @floatCast(v.im);
        if (std.math.isNan(xi)) {
            nan_im = true;
        } else if (std.math.isPositiveInf(xi)) {
            pos_inf_im = true;
        } else if (std.math.isNegativeInf(xi)) {
            neg_inf_im = true;
        } else if (!nan_im and !pos_inf_im and !neg_inf_im) {
            const xis = xi / scale;
            const ti = sum_im + xis;
            if (@abs(sum_im) >= @abs(xis)) {
                comp_im += (sum_im - ti) + xis;
            } else {
                comp_im += (xis - ti) + sum_im;
            }
            sum_im = ti;
        }
    }
    const out_re: f64 = if (nan_re or (pos_inf_re and neg_inf_re))
        std.math.nan(f64)
    else if (pos_inf_re)
        std.math.inf(f64)
    else if (neg_inf_re)
        -std.math.inf(f64)
    else
        (sum_re + comp_re) * 2.0;

    const out_im: f64 = if (nan_im or (pos_inf_im and neg_inf_im))
        std.math.nan(f64)
    else if (pos_inf_im)
        std.math.inf(f64)
    else if (neg_inf_im)
        -std.math.inf(f64)
    else
        (sum_im + comp_im) * 2.0;

    return Complex(f64).init(out_re, out_im);
}

/// Neumaier compensated summation of a real floating-point slice into `f64`,
/// propagating `NaN` and `±inf` without `inf - inf` compensation `NaN` and rescaling
/// on finite intermediate overflow.
fn neumaierSumReal(comptime T: type, slice: []const T) f64 {
    var sum: f64 = 0.0;
    var comp: f64 = 0.0;
    var has_pos_inf = false;
    var has_neg_inf = false;
    var finite_overflow = false;
    for (slice) |v| {
        const x: f64 = @floatCast(v);
        if (std.math.isNan(x)) return std.math.nan(f64);
        if (std.math.isPositiveInf(x)) {
            has_pos_inf = true;
            continue;
        }
        if (std.math.isNegativeInf(x)) {
            has_neg_inf = true;
            continue;
        }
        if (has_pos_inf or has_neg_inf or finite_overflow) continue;
        const t = sum + x;
        if (std.math.isInf(t)) {
            finite_overflow = true;
            continue;
        }
        if (@abs(sum) >= @abs(x)) {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    if (has_pos_inf and has_neg_inf) return std.math.nan(f64);
    if (has_pos_inf) return std.math.inf(f64);
    if (has_neg_inf) return -std.math.inf(f64);
    if (finite_overflow) {
        return neumaierMeanReal(T, slice) * @as(f64, @floatFromInt(slice.len));
    }
    return sum + comp;
}

/// Neumaier compensated summation of a complex floating-point slice into `Complex(f64)`,
/// propagating `NaN` and `±inf` without `inf - inf` compensation `NaN`.
fn neumaierSumComplex(comptime SampleT: type, slice: []const SampleT) Complex(f64) {
    var sum_re: f64 = 0.0;
    var comp_re: f64 = 0.0;
    var pos_inf_re = false;
    var neg_inf_re = false;
    var nan_re = false;
    var ov_re = false;
    var sum_im: f64 = 0.0;
    var comp_im: f64 = 0.0;
    var pos_inf_im = false;
    var neg_inf_im = false;
    var nan_im = false;
    var ov_im = false;
    for (slice) |v| {
        const xr: f64 = @floatCast(v.re);
        if (std.math.isNan(xr)) {
            nan_re = true;
        } else if (std.math.isPositiveInf(xr)) {
            pos_inf_re = true;
        } else if (std.math.isNegativeInf(xr)) {
            neg_inf_re = true;
        } else if (!nan_re and !pos_inf_re and !neg_inf_re and !ov_re) {
            const tr = sum_re + xr;
            if (std.math.isInf(tr)) {
                ov_re = true;
            } else {
                if (@abs(sum_re) >= @abs(xr)) {
                    comp_re += (sum_re - tr) + xr;
                } else {
                    comp_re += (xr - tr) + sum_re;
                }
                sum_re = tr;
            }
        }

        const xi: f64 = @floatCast(v.im);
        if (std.math.isNan(xi)) {
            nan_im = true;
        } else if (std.math.isPositiveInf(xi)) {
            pos_inf_im = true;
        } else if (std.math.isNegativeInf(xi)) {
            neg_inf_im = true;
        } else if (!nan_im and !pos_inf_im and !neg_inf_im and !ov_im) {
            const ti = sum_im + xi;
            if (std.math.isInf(ti)) {
                ov_im = true;
            } else {
                if (@abs(sum_im) >= @abs(xi)) {
                    comp_im += (sum_im - ti) + xi;
                } else {
                    comp_im += (xi - ti) + sum_im;
                }
                sum_im = ti;
            }
        }
    }
    if (ov_re or ov_im) {
        const mean = neumaierMeanComplex(SampleT, slice);
        const nf: f64 = @floatFromInt(slice.len);
        const re_res: f64 = if (nan_re or (pos_inf_re and neg_inf_re))
            std.math.nan(f64)
        else if (pos_inf_re)
            std.math.inf(f64)
        else if (neg_inf_re)
            -std.math.inf(f64)
        else if (ov_re)
            mean.re * nf
        else
            sum_re + comp_re;
        const im_res: f64 = if (nan_im or (pos_inf_im and neg_inf_im))
            std.math.nan(f64)
        else if (pos_inf_im)
            std.math.inf(f64)
        else if (neg_inf_im)
            -std.math.inf(f64)
        else if (ov_im)
            mean.im * nf
        else
            sum_im + comp_im;
        return Complex(f64).init(re_res, im_res);
    }
    const out_re: f64 = if (nan_re or (pos_inf_re and neg_inf_re))
        std.math.nan(f64)
    else if (pos_inf_re)
        std.math.inf(f64)
    else if (neg_inf_re)
        -std.math.inf(f64)
    else
        sum_re + comp_re;
    const out_im: f64 = if (nan_im or (pos_inf_im and neg_inf_im))
        std.math.nan(f64)
    else if (pos_inf_im)
        std.math.inf(f64)
    else if (neg_inf_im)
        -std.math.inf(f64)
    else
        sum_im + comp_im;
    return Complex(f64).init(out_re, out_im);
}

inline fn hasCancellation(old_sum: f64, departing: f64, incoming: f64, new_sum: f64) bool {
    if (!std.math.isFinite(old_sum) or !std.math.isFinite(departing) or
        !std.math.isFinite(incoming) or !std.math.isFinite(new_sum))
    {
        return true;
    }
    const scale = @abs(old_sum) + @abs(departing) + @abs(incoming);
    return !std.math.isFinite(scale) or (scale > 0.0 and @abs(new_sum) < SLIDING_SUM_CANCEL_RATIO * scale);
}

/// O(1)-per-sample Moving Average / Boxcar filter with catastrophic-cancellation
/// detection and periodic exact compensated recompute every `SLIDING_SUM_RESYNC_PERIOD`
/// samples to eliminate cumulative floating-point drift and cancellation loss.
pub fn MovingAverage(comptime SampleT: type) type {
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    const T = if (is_c) SampleT.Scalar else SampleT;
    const AccT = if (is_c) Complex(f64) else f64;
    return struct {
        const Self = @This();

        ring: []SampleT,
        pos: usize = 0,
        acc: AccT = zeroAcc(),
        steps_since_sync: u32 = 0,
        inv_len: f64,

        inline fn zeroAcc() AccT {
            return if (comptime is_c) Complex(f64).zero() else 0.0;
        }

        pub fn init(ring_buf: []SampleT) Self {
            std.debug.assert(ring_buf.len > 0);
            var self = Self{
                .ring = ring_buf,
                .inv_len = 1.0 / @as(f64, @floatFromInt(ring_buf.len)),
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.ring, if (comptime is_c) SampleT.zero() else 0);
            self.pos = 0;
            self.acc = zeroAcc();
            self.steps_since_sync = 0;
        }

        pub fn groupDelay(self: *const Self) f64 {
            return @as(f64, @floatFromInt(self.ring.len - 1)) * 0.5;
        }

        pub fn step(self: *Self, x: SampleT) SampleT {
            const old = self.ring[self.pos];
            self.ring[self.pos] = x;
            self.pos += 1;
            if (self.pos == self.ring.len) self.pos = 0;

            self.steps_since_sync += 1;
            if (comptime is_c) {
                const old_re = self.acc.re;
                const old_im = self.acc.im;
                const dep_re: f64 = @floatCast(old.re);
                const dep_im: f64 = @floatCast(old.im);
                const inc_re: f64 = @floatCast(x.re);
                const inc_im: f64 = @floatCast(x.im);
                // Subtract departing term before adding incoming to avoid swallowing small inputs.
                const next_re = (old_re - dep_re) + inc_re;
                const next_im = (old_im - dep_im) + inc_im;
                if (self.steps_since_sync >= SLIDING_SUM_RESYNC_PERIOD or
                    hasCancellation(old_re, dep_re, inc_re, next_re) or
                    hasCancellation(old_im, dep_im, inc_im, next_im))
                {
                    self.steps_since_sync = 0;
                    self.acc = neumaierSumComplex(SampleT, self.ring);
                } else {
                    self.acc = Complex(f64).init(next_re, next_im);
                }
                if (!std.math.isFinite(self.acc.re) or !std.math.isFinite(self.acc.im)) {
                    const mean = neumaierMeanComplex(SampleT, self.ring);
                    return SampleT.init(@floatCast(mean.re), @floatCast(mean.im));
                }
                return SampleT.init(@floatCast(self.acc.re * self.inv_len), @floatCast(self.acc.im * self.inv_len));
            } else {
                const old_sum = self.acc;
                const dep: f64 = @floatCast(old);
                const inc: f64 = @floatCast(x);
                // Subtract departing term before adding incoming to avoid swallowing small inputs.
                const next_sum = (old_sum - dep) + inc;
                if (self.steps_since_sync >= SLIDING_SUM_RESYNC_PERIOD or
                    hasCancellation(old_sum, dep, inc, next_sum))
                {
                    self.steps_since_sync = 0;
                    self.acc = neumaierSumReal(T, self.ring);
                } else {
                    self.acc = next_sum;
                }
                if (!std.math.isFinite(self.acc)) {
                    return @as(T, @floatCast(neumaierMeanReal(T, self.ring)));
                }
                return @as(T, @floatCast(self.acc * self.inv_len));
            }
        }

        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT) StreamCounts {
            const n = @min(dst.len, src.len);
            for (0..n) |i| dst[i] = self.step(src[i]);
            return .{ .consumed = n, .produced = n };
        }
    };
}

/// Exponential Moving Average (single-pole lowpass): `y[n] = alpha * x[n] + (1 - alpha) * y[n - 1]`.
pub fn EmaFilter(comptime SampleT: type) type {
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    const T = if (is_c) SampleT.Scalar else SampleT;
    comptime std.debug.assert(types.isFloat(T));
    return struct {
        const Self = @This();

        alpha: T,
        one_minus_alpha: T,
        state: SampleT = if (is_c) SampleT.zero() else 0,
        initialized: bool = false,

        pub fn init(alpha: T) Self {
            const a: T = if (std.math.isNan(alpha)) 0.0 else std.math.clamp(alpha, @as(T, 0.0), @as(T, 1.0));
            return .{ .alpha = a, .one_minus_alpha = @as(T, 1.0) - a };
        }

        pub fn reset(self: *Self) void {
            self.state = if (comptime is_c) SampleT.zero() else 0;
            self.initialized = false;
        }

        pub fn step(self: *Self, x: SampleT) SampleT {
            if (!self.initialized) {
                self.initialized = true;
                self.state = x;
                return x;
            }
            self.state = if (comptime is_c)
                x.scale(self.alpha).add(self.state.scale(self.one_minus_alpha))
            else
                @mulAdd(T, self.alpha, x, self.one_minus_alpha * self.state);
            return self.state;
        }

        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT) StreamCounts {
            const n = @min(dst.len, src.len);
            for (0..n) |i| dst[i] = self.step(src[i]);
            return .{ .consumed = n, .produced = n };
        }
    };
}

/// O(N) stateless sliding window sum (`dst[i] = sum_{k=max(0, i+1-win)..i} src[k]`),
/// subtracting departing samples before adding incoming ones and recomputing via
/// Neumaier compensated summation on catastrophic cancellation or every `SLIDING_SUM_RESYNC_PERIOD` steps.
pub fn slidingWindowSum(comptime T: type, dst: []T, src: []const T, window_len: usize) void {
    std.debug.assert(dst.len == src.len and window_len >= 1);
    comptime std.debug.assert(types.isFloat(T));
    if (src.len == 0) return;
    var acc: f64 = 0.0;
    var steps_since_sync: u32 = 0;
    for (0..src.len) |i| {
        const old_sum = acc;
        const dep: f64 = if (i >= window_len) @floatCast(src[i - window_len]) else 0.0;
        const inc: f64 = @floatCast(src[i]);
        const next_sum = (old_sum - dep) + inc;
        steps_since_sync += 1;
        if (steps_since_sync >= SLIDING_SUM_RESYNC_PERIOD or hasCancellation(old_sum, dep, inc, next_sum)) {
            steps_since_sync = 0;
            const win_start = if (i + 1 >= window_len) i + 1 - window_len else 0;
            acc = neumaierSumReal(T, src[win_start .. i + 1]);
        } else {
            acc = next_sum;
        }
        dst[i] = @floatCast(acc);
    }
}

// =============================================================================
// Direct Convolution, FFT Convolution, Overlap-Add, Overlap-Save, Matched Filter
// =============================================================================

/// Linear convolution output length for the given mode (returns `0` on `usize` overflow).
pub fn convolveOutLen(a_len: usize, b_len: usize, mode: ConvMode) usize {
    if (a_len == 0 or b_len == 0) return 0;
    return switch (mode) {
        .full => std.math.add(usize, a_len, b_len - 1) catch 0,
        .same => a_len,
        .valid => if (a_len >= b_len) (a_len - b_len) + 1 else 0,
    };
}

/// Minimum power-of-two FFT length sufficient for linear convolution of lengths `a_len` and `b_len`
/// (returns `0` on `usize` overflow).
pub fn convolveFftLen(a_len: usize, b_len: usize) usize {
    if (a_len == 0 or b_len == 0) return 0;
    const full = std.math.add(usize, a_len, b_len - 1) catch return 0;
    return std.math.ceilPowerOfTwo(usize, full) catch 0;
}

/// Direct linear convolution supporting `.full`, `.same`, and `.valid` modes
/// for real (`f32`/`f64`) or complex (`Complex(f32/f64)`) slices.
pub fn convolveDirect(comptime SampleT: type, dst: []SampleT, a: []const SampleT, b: []const SampleT, mode: ConvMode) void {
    const out_n = convolveOutLen(a.len, b.len, mode);
    std.debug.assert(dst.len == out_n);
    if (out_n == 0) return;
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));

    const start_n: usize = switch (mode) {
        .full => 0,
        .same => (b.len - 1) / 2,
        .valid => b.len - 1,
    };

    for (0..out_n) |idx| {
        const n = start_n + idx;
        const k_min: usize = if (n >= b.len - 1) n - (b.len - 1) else 0;
        const k_max: usize = @min(n, a.len - 1);
        if (comptime is_c) {
            var acc = SampleT.zero();
            var k = k_min;
            while (k <= k_max) : (k += 1) {
                acc = acc.add(a[k].mul(b[n - k]));
            }
            dst[idx] = acc;
        } else {
            var acc: SampleT = 0;
            var k = k_min;
            while (k <= k_max) : (k += 1) {
                acc = @mulAdd(SampleT, a[k], b[n - k], acc);
            }
            dst[idx] = acc;
        }
    }
}

/// FFT-accelerated linear convolution (full length `a.len + b.len - 1`) using caller scratch.
/// Requires `fft_plan.n >= convolveFftLen(a.len, b.len)` (or `>= a.len + b.len - 1`)
/// and `scratch.len >= 2 * fft_plan.n + FftPlan(T).scratchLen(fft_plan.n)`.
pub fn convolveFft(
    comptime T: type,
    plan: *const fft.FftPlan(T),
    dst: []Complex(T),
    a: []const Complex(T),
    b: []const Complex(T),
    scratch: []Complex(T),
) void {
    std.debug.assert(a.len > 0 and b.len > 0);
    const out_n = a.len + b.len - 1;
    std.debug.assert(dst.len == out_n and plan.n >= out_n);
    const n_fft = plan.n;
    const sub_scr = fft.FftPlan(T).scratchLen(n_fft);
    std.debug.assert(scratch.len >= 2 * n_fft + sub_scr);

    const fa = scratch[0..n_fft];
    const fb = scratch[n_fft .. 2 * n_fft];
    const scr = scratch[2 * n_fft .. 2 * n_fft + sub_scr];

    @memcpy(fa[0..a.len], a);
    @memset(fa[a.len..n_fft], Complex(T).zero());
    @memcpy(fb[0..b.len], b);
    @memset(fb[b.len..n_fft], Complex(T).zero());

    plan.forward(fa, fa, scr);
    plan.forward(fb, fb, scr);
    vec.complexMul(T, fa, fa, fb);
    plan.inverse(fa, fa, scr);
    @memcpy(dst, fa[0..out_n]);
}

/// Streaming Overlap-Add FFT convolver (zero steady-state allocation, caller buffers).
pub fn OverlapAddConvolver(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        plan: *const fft.FftPlan(T),
        h_fft: []const C,
        filter_len: usize,
        block_len: usize,
        /// Persistent tail overlap buffer of length `filter_len - 1`.
        overlap: []C,

        pub fn init(plan: *const fft.FftPlan(T), h_fft: []const C, filter_len: usize, overlap_buf: []C) Self {
            std.debug.assert(filter_len >= 1 and plan.n > filter_len and h_fft.len == plan.n);
            const ov_len = filter_len - 1;
            std.debug.assert(overlap_buf.len >= ov_len);
            var self = Self{
                .plan = plan,
                .h_fft = h_fft,
                .filter_len = filter_len,
                .block_len = plan.n - ov_len,
                .overlap = overlap_buf[0..ov_len],
            };
            self.reset();
            return self;
        }

        pub fn prepareFilterFft(plan: *const fft.FftPlan(T), h_fft_out: []C, taps: []const C, scratch: []C) void {
            std.debug.assert(h_fft_out.len == plan.n and taps.len <= plan.n);
            std.debug.assert(scratch.len >= fft.FftPlan(T).scratchLen(plan.n));
            @memcpy(h_fft_out[0..taps.len], taps);
            @memset(h_fft_out[taps.len..plan.n], C.zero());
            plan.forward(h_fft_out, h_fft_out, scratch);
        }

        pub fn reset(self: *Self) void {
            @memset(self.overlap, C.zero());
        }

        pub fn groupDelay(self: *const Self) f64 {
            return @as(f64, @floatFromInt(self.filter_len - 1)) * 0.5;
        }

        pub fn scratchLen(self: *const Self) usize {
            return self.plan.n + fft.FftPlan(T).scratchLen(self.plan.n);
        }

        /// Process one block of up to `block_len` samples. Returns `StreamCounts`.
        pub fn processBlock(self: *Self, dst: []C, src: []const C, scratch: []C) StreamCounts {
            std.debug.assert(scratch.len >= self.scratchLen());
            const blk_n = @min(@min(dst.len, src.len), self.block_len);
            if (blk_n == 0) return .{};
            const n_fft = self.plan.n;
            const work = scratch[0..n_fft];
            const fscr = scratch[n_fft .. n_fft + fft.FftPlan(T).scratchLen(n_fft)];

            @memcpy(work[0..blk_n], src[0..blk_n]);
            @memset(work[blk_n..n_fft], C.zero());
            self.plan.forward(work, work, fscr);
            vec.complexMul(T, work, work, self.h_fft);
            self.plan.inverse(work, work, fscr);

            const ov_len = self.overlap.len;
            const add_n = @min(blk_n, ov_len);
            for (0..add_n) |i| {
                work[i] = work[i].add(self.overlap[i]);
            }
            @memcpy(dst[0..blk_n], work[0..blk_n]);

            // Shift any remaining old overlap beyond blk_n and add new tail work[blk_n .. blk_n + ov_len].
            for (0..ov_len) |i| {
                const carry = if (blk_n + i < ov_len) self.overlap[blk_n + i] else C.zero();
                const tail = if (blk_n + i < n_fft) work[blk_n + i] else C.zero();
                self.overlap[i] = carry.add(tail);
            }
            return .{ .consumed = blk_n, .produced = blk_n };
        }
    };
}

/// Streaming Overlap-Save FFT convolver (zero steady-state allocation, caller buffers).
pub fn OverlapSaveConvolver(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        plan: *const fft.FftPlan(T),
        h_fft: []const C,
        filter_len: usize,
        block_len: usize,
        /// Persistent previous `filter_len - 1` input samples.
        prev_in: []C,

        pub fn init(plan: *const fft.FftPlan(T), h_fft: []const C, filter_len: usize, prev_buf: []C) Self {
            std.debug.assert(filter_len >= 1 and plan.n > filter_len and h_fft.len == plan.n);
            const ov_len = filter_len - 1;
            std.debug.assert(prev_buf.len >= ov_len);
            var self = Self{
                .plan = plan,
                .h_fft = h_fft,
                .filter_len = filter_len,
                .block_len = plan.n - ov_len,
                .prev_in = prev_buf[0..ov_len],
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.prev_in, C.zero());
        }

        pub fn groupDelay(self: *const Self) f64 {
            return @as(f64, @floatFromInt(self.filter_len - 1)) * 0.5;
        }

        pub fn scratchLen(self: *const Self) usize {
            return self.plan.n + fft.FftPlan(T).scratchLen(self.plan.n);
        }

        /// Process up to `block_len` samples, discarding aliased prefix `0..filter_len-1`.
        pub fn processBlock(self: *Self, dst: []C, src: []const C, scratch: []C) StreamCounts {
            std.debug.assert(scratch.len >= self.scratchLen());
            const blk_n = @min(@min(dst.len, src.len), self.block_len);
            if (blk_n == 0) return .{};
            const n_fft = self.plan.n;
            const ov_len = self.prev_in.len;
            const work = scratch[0..n_fft];
            const fscr = scratch[n_fft .. n_fft + fft.FftPlan(T).scratchLen(n_fft)];

            @memcpy(work[0..ov_len], self.prev_in);
            @memcpy(work[ov_len .. ov_len + blk_n], src[0..blk_n]);
            @memset(work[ov_len + blk_n .. n_fft], C.zero());

            // Save last `ov_len` input samples for next block.
            for (0..ov_len) |i| {
                self.prev_in[i] = work[blk_n + i];
            }

            self.plan.forward(work, work, fscr);
            vec.complexMul(T, work, work, self.h_fft);
            self.plan.inverse(work, work, fscr);

            @memcpy(dst[0..blk_n], work[ov_len .. ov_len + blk_n]);
            return .{ .consumed = blk_n, .produced = blk_n };
        }
    };
}

/// Matched filtering: convolves `signal` with the time-reversed complex conjugate of `template`
/// (`dst[n] = sum_k signal[n - k] * conj(template[L - 1 - k])`).
pub fn matchedFilter(
    comptime T: type,
    dst: []Complex(T),
    signal: []const Complex(T),
    template: []const Complex(T),
    mode: ConvMode,
) void {
    const out_n = convolveOutLen(signal.len, template.len, mode);
    std.debug.assert(dst.len == out_n);
    if (out_n == 0) return;
    const start_n: usize = switch (mode) {
        .full => 0,
        .same => (template.len - 1) / 2,
        .valid => template.len - 1,
    };
    const m = template.len;
    for (0..out_n) |idx| {
        const n = start_n + idx;
        const k_min: usize = if (n >= m - 1) n - (m - 1) else 0;
        const k_max: usize = @min(n, signal.len - 1);
        var acc = Complex(T).zero();
        var k = k_min;
        while (k <= k_max) : (k += 1) {
            const h_idx = n - k;
            acc = acc.add(signal[k].mulConj(template[m - 1 - h_idx]));
        }
        dst[idx] = acc;
    }
}

// =============================================================================
// Bit-Exact CIC Decimator & Interpolator (Wrapping Two's-Complement `i64`)
// =============================================================================

/// Cascaded Integrator-Comb (CIC) Decimator using bit-exact wrapping `i64` arithmetic.
/// Supports arbitrary stages `N` (caller-provided slice), differential delay `M` (1 or 2),
/// and decimation ratio `R`.
///
/// ```zig
/// var integ: [3]i64 = undefined;
/// var combs: [3]i64 = undefined;
/// var cic = libexact.dsp.filter.CicDecimator.init(&integ, &combs, 3, 1, 4);
/// const inp: [32]i64 = @splat(1);
/// var out: [8]i64 = undefined;
/// const cnt = cic.process(&out, &inp);
/// try std.testing.expectEqual(@as(usize, 8), cnt.produced);
/// try std.testing.expectEqual(@as(i64, 64), out[7]);
/// ```
pub const CicDecimator = struct {
    integrators: []i64,
    /// Comb delay lines laid out as `stages * diff_delay`.
    comb_delays: []i64,
    stages: usize,
    diff_delay: usize,
    decimation: usize,
    phase: usize = 0,
    comb_pos: usize = 0,

    pub fn combDelayLen(stages: usize, diff_delay: usize) usize {
        return stages * diff_delay;
    }

    pub fn init(integrators: []i64, comb_delays: []i64, stages: usize, diff_delay: usize, decimation: usize) CicDecimator {
        std.debug.assert(stages >= 1 and diff_delay >= 1 and decimation >= 1);
        std.debug.assert(integrators.len >= stages and comb_delays.len >= combDelayLen(stages, diff_delay));
        var self = CicDecimator{
            .integrators = integrators[0..stages],
            .comb_delays = comb_delays[0..combDelayLen(stages, diff_delay)],
            .stages = stages,
            .diff_delay = diff_delay,
            .decimation = decimation,
        };
        self.reset();
        return self;
    }

    pub fn reset(self: *CicDecimator) void {
        @memset(self.integrators, 0);
        @memset(self.comb_delays, 0);
        self.phase = 0;
        self.comb_pos = 0;
    }

    /// DC gain `(R * M)^N`.
    pub fn gain(self: *const CicDecimator) f64 {
        const rm: f64 = @as(f64, @floatFromInt(self.decimation)) * @as(f64, @floatFromInt(self.diff_delay));
        return std.math.pow(f64, rm, @floatFromInt(self.stages));
    }

    /// Group delay in input samples: `N * (R * M - 1) / 2`.
    pub fn groupDelay(self: *const CicDecimator) f64 {
        const rm: f64 = @as(f64, @floatFromInt(self.decimation)) * @as(f64, @floatFromInt(self.diff_delay));
        return 0.5 * @as(f64, @floatFromInt(self.stages)) * (rm - 1.0);
    }

    pub fn process(self: *CicDecimator, dst: []i64, src: []const i64) StreamCounts {
        var consumed: usize = 0;
        var produced: usize = 0;
        while (consumed < src.len and produced < dst.len) {
            var v = src[consumed];
            consumed += 1;
            for (self.integrators) |*integ| {
                integ.* +%= v;
                v = integ.*;
            }
            self.phase += 1;
            if (self.phase == self.decimation) {
                self.phase = 0;
                for (0..self.stages) |s| {
                    const idx = s * self.diff_delay + self.comb_pos;
                    const delayed = self.comb_delays[idx];
                    self.comb_delays[idx] = v;
                    v -%= delayed;
                }
                self.comb_pos += 1;
                if (self.comb_pos == self.diff_delay) self.comb_pos = 0;
                dst[produced] = v;
                produced += 1;
            }
        }
        return .{ .consumed = consumed, .produced = produced };
    }
};

/// Cascaded Integrator-Comb (CIC) Interpolator using bit-exact wrapping `i64` arithmetic.
pub const CicInterpolator = struct {
    comb_delays: []i64,
    integrators: []i64,
    stages: usize,
    diff_delay: usize,
    interp: usize,
    out_phase: usize = 0,
    comb_pos: usize = 0,

    pub fn init(comb_delays: []i64, integrators: []i64, stages: usize, diff_delay: usize, interp: usize) CicInterpolator {
        std.debug.assert(stages >= 1 and diff_delay >= 1 and interp >= 1);
        std.debug.assert(integrators.len >= stages and comb_delays.len >= stages * diff_delay);
        var self = CicInterpolator{
            .comb_delays = comb_delays[0 .. stages * diff_delay],
            .integrators = integrators[0..stages],
            .stages = stages,
            .diff_delay = diff_delay,
            .interp = interp,
        };
        self.reset();
        return self;
    }

    pub fn reset(self: *CicInterpolator) void {
        @memset(self.comb_delays, 0);
        @memset(self.integrators, 0);
        self.out_phase = 0;
        self.comb_pos = 0;
    }

    /// DC gain `(R * M)^N / R`.
    pub fn gain(self: *const CicInterpolator) f64 {
        const rm: f64 = @as(f64, @floatFromInt(self.interp)) * @as(f64, @floatFromInt(self.diff_delay));
        return std.math.pow(f64, rm, @floatFromInt(self.stages)) / @as(f64, @floatFromInt(self.interp));
    }

    pub fn groupDelay(self: *const CicInterpolator) f64 {
        const rm: f64 = @as(f64, @floatFromInt(self.interp)) * @as(f64, @floatFromInt(self.diff_delay));
        return 0.5 * @as(f64, @floatFromInt(self.stages)) * (rm - 1.0);
    }

    pub fn process(self: *CicInterpolator, dst: []i64, src: []const i64) StreamCounts {
        var consumed: usize = 0;
        var produced: usize = 0;
        while (produced < dst.len) {
            var v: i64 = 0;
            if (self.out_phase == 0) {
                if (consumed >= src.len) break;
                v = src[consumed];
                consumed += 1;
                for (0..self.stages) |s| {
                    const idx = s * self.diff_delay + self.comb_pos;
                    const delayed = self.comb_delays[idx];
                    self.comb_delays[idx] = v;
                    v -%= delayed;
                }
                self.comb_pos += 1;
                if (self.comb_pos == self.diff_delay) self.comb_pos = 0;
            }
            for (self.integrators) |*integ| {
                integ.* +%= v;
                v = integ.*;
            }
            dst[produced] = v;
            produced += 1;
            self.out_phase += 1;
            if (self.out_phase == self.interp) self.out_phase = 0;
        }
        return .{ .consumed = consumed, .produced = produced };
    }
};

test "filter: complex*real FIR, symmetric & antisymmetric FIR, half-band, OLA/OLS vs direct conv, biquad, CIC" {
    const alloc = std.testing.allocator;

    // 1. Complex-input * real-taps FIR matches SymmetricFir(.symmetric)
    const taps = [_]f32{ 0.1, 0.25, 0.3, 0.25, 0.1 };
    var rev_taps: [5]f32 = undefined;
    FirFilter(types.Cf32, f32).reverseTaps(&rev_taps, &taps);
    var hist1: [10]types.Cf32 = undefined;
    var fir = FirFilter(types.Cf32, f32).init(&rev_taps, &hist1);
    var hist2: [10]types.Cf32 = undefined;
    var sym = SymmetricFir(types.Cf32, f32).init(taps[0..3], 5, .symmetric, &hist2);

    var inp: [32]types.Cf32 = undefined;
    var out1: [32]types.Cf32 = undefined;
    var out2: [32]types.Cf32 = undefined;
    for (0..32) |i| inp[i] = types.Cf32.init(@sin(@as(f32, @floatFromInt(i)) * 0.3), @cos(@as(f32, @floatFromInt(i)) * 0.2));
    _ = fir.process(&out1, &inp);
    _ = sym.process(&out2, &inp);
    for (out1, out2) |a, b| {
        try std.testing.expectApproxEqAbs(a.re, b.re, 1e-5);
        try std.testing.expectApproxEqAbs(a.im, b.im, 1e-5);
    }

    // 1b. Antisymmetric FIR matches full odd-symmetric impulse response [0.5, 0.0, -0.5]
    const anti_half = [_]f32{ 0.5, 0.0 };
    var hist_anti: [6]f32 = undefined;
    var anti = SymmetricFir(f32, f32).init(&anti_half, 3, .antisymmetric, &hist_anti);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), anti.step(1.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), anti.step(0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), anti.step(0.0), 1e-6);

    // 2. Overlap-Add & Overlap-Save match direct convolution identically
    var h_c: [7]types.Cf32 = undefined;
    for (0..7) |i| h_c[i] = types.Cf32.init(@as(f32, @floatFromInt(i + 1)) * 0.1, -0.05 * @as(f32, @floatFromInt(i)));
    var direct_full: [38]types.Cf32 = undefined;
    convolveDirect(types.Cf32, &direct_full, &inp, &h_c, .full);
    try std.testing.expectEqual(@as(usize, 64), convolveFftLen(inp.len, h_c.len));

    var plan = try fft.FftPlan(f32).init(alloc, 16);
    defer plan.deinit(alloc);
    var h_fft: [16]types.Cf32 = undefined;
    var scr: [64]types.Cf32 = undefined;
    OverlapAddConvolver(f32).prepareFilterFft(&plan, &h_fft, &h_c, &scr);

    var ov_ola: [6]types.Cf32 = undefined;
    var ola = OverlapAddConvolver(f32).init(&plan, &h_fft, 7, &ov_ola);
    var ov_ols: [6]types.Cf32 = undefined;
    var ols = OverlapSaveConvolver(f32).init(&plan, &h_fft, 7, &ov_ols);

    var out_ola: [32]types.Cf32 = undefined;
    var out_ols: [32]types.Cf32 = undefined;
    var off: usize = 0;
    while (off < 32) {
        const c1 = ola.processBlock(out_ola[off..], inp[off..], &scr);
        const c2 = ols.processBlock(out_ols[off..], inp[off..], &scr);
        try std.testing.expectEqual(c1.produced, c2.produced);
        off += c1.produced;
    }
    for (0..32) |i| {
        try std.testing.expectApproxEqAbs(direct_full[i].re, out_ola[i].re, 1e-4);
        try std.testing.expectApproxEqAbs(direct_full[i].im, out_ola[i].im, 1e-4);
        try std.testing.expectApproxEqAbs(direct_full[i].re, out_ols[i].re, 1e-4);
        try std.testing.expectApproxEqAbs(direct_full[i].im, out_ols[i].im, 1e-4);
    }

    // 3. Half-band decimate-by-2 matches DecimatingFir
    const hb_full = [_]f32{ -0.05, 0.0, 0.3, 0.5, 0.3, 0.0, -0.05 };
    var hb_odd: [2]f32 = undefined;
    const ctr = HalfBandFir(f32, f32).extractOddTaps(&hb_odd, &hb_full);
    var hb_hist: [14]f32 = undefined;
    var hb = HalfBandFir(f32, f32).init(&hb_odd, ctr, &hb_hist);
    var hb_rev: [7]f32 = undefined;
    FirFilter(f32, f32).reverseTaps(&hb_rev, &hb_full);
    var df_hist: [14]f32 = undefined;
    var df = DecimatingFir(f32, f32).init(&hb_rev, &df_hist, 2);

    var rx: [32]f32 = undefined;
    for (0..32) |i| rx[i] = @sin(@as(f32, @floatFromInt(i)) * 0.4);
    var dy1: [16]f32 = undefined;
    var dy2: [16]f32 = undefined;
    const rc1 = hb.decimate2(&dy1, &rx);
    const rc2 = df.process(&dy2, &rx);
    try std.testing.expectEqual(@as(usize, 16), rc1.produced);
    try std.testing.expectEqual(rc1.produced, rc2.produced);
    for (dy1, dy2) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);

    // 4. CIC decimator DC gain check: constant input 10 -> steady output 10 * (R*M)^N
    var integ: [3]i64 = undefined;
    var combs: [3]i64 = undefined;
    var cic = CicDecimator.init(&integ, &combs, 3, 1, 4);
    var cic_in: [64]i64 = @splat(10);
    var cic_out: [16]i64 = undefined;
    const cc = cic.process(&cic_out, &cic_in);
    try std.testing.expectEqual(@as(usize, 16), cc.produced);
    try std.testing.expectEqual(@as(i64, 10 * 64), cic_out[15]);

    // 5. DC blocker removes constant offset
    var dcb = DcBlocker(f32).init(0.95);
    var dc_val: f32 = 0;
    for (0..400) |_| dc_val = dcb.step(5.0);
    try std.testing.expect(@abs(dc_val) < 1e-4);

    // 6. Moving average converges to constant input
    var ma_ring: [8]f32 = undefined;
    var ma = MovingAverage(f32).init(&ma_ring);
    var ma_y: f32 = 0;
    for (0..16) |_| ma_y = ma.step(3.5);
    try std.testing.expectApproxEqAbs(@as(f32, 3.5), ma_y, 1e-6);
}

test "filter: MovingAverage and slidingWindowSum cancellation recovery and InterpolatingFir proto_len groupDelay" {
    // 1. Length-1 MovingAverage recovers immediately after large impulse leaves window
    var r1: [1]f64 = undefined;
    var ma1 = MovingAverage(f64).init(&r1);
    try std.testing.expectApproxEqAbs(@as(f64, 1e20), ma1.step(1e20), 1e10);
    for (0..10) |_| {
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), ma1.step(1.0), 1e-12);
    }

    // 2. Multi-sample MovingAverage recovers exact sum when huge outlier departs
    var r4: [4]f64 = undefined;
    var ma4 = MovingAverage(f64).init(&r4);
    _ = ma4.step(1e20);
    _ = ma4.step(1.0);
    _ = ma4.step(1.0);
    _ = ma4.step(1.0);
    // Departing 1e20 leaves [1, 1, 1, 1] -> exact average 1.0 (not 0.25!)
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), ma4.step(1.0), 1e-12);
    // Simultaneous opposing outliers [1e20, 1, 1, -1e20] -> exact average 0.5
    ma4.reset();
    _ = ma4.step(1e20);
    _ = ma4.step(1.0);
    _ = ma4.step(1.0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), ma4.step(-1e20), 1e-12);

    // 3. Complex MovingAverage cancellation recovery
    var rc2: [2]types.Cf64 = undefined;
    var mac = MovingAverage(types.Cf64).init(&rc2);
    _ = mac.step(types.Cf64.init(1e20, -1e20));
    _ = mac.step(types.Cf64.init(2.0, 4.0));
    const cz = mac.step(types.Cf64.init(6.0, 8.0));
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), cz.re, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 6.0), cz.im, 1e-12);

    // 4. Stateless slidingWindowSum recovers immediately after dynamic-range drop
    const seq = [_]f64{ 1e20, 1.0, 1.0, 1.0, 1.0, 2.0 };
    var sw1: [6]f64 = undefined;
    slidingWindowSum(f64, &sw1, &seq, 1);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), sw1[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), sw1[5], 1e-12);

    var sw4: [6]f64 = undefined;
    slidingWindowSum(f64, &sw4, &seq, 4);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), sw4[4], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), sw4[5], 1e-12);

    // 5. InterpolatingFir.initWithProtoLen reports unpadded groupDelay (N - 1) / 2
    const proto = [_]f64{ 1.0, 2.0, 1.0 };
    var poly: [4]f64 = undefined;
    InterpolatingFir(f64, f64).buildPolyphaseTaps(&poly, &proto, 2);
    var hist: [4]f64 = undefined;
    var interp = InterpolatingFir(f64, f64).initWithProtoLen(&poly, proto.len, 2, &hist);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), interp.groupDelay(), 1e-12);
    const imp = [_]f64{ 1.0, 0.0 };
    var out: [4]f64 = undefined;
    const cnt = interp.process(&out, &imp);
    try std.testing.expectEqual(@as(usize, 4), cnt.produced);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), out[1], 1e-12);

    // 6. MovingAverage representable averages at 1e308, +/-inf/NaN propagation and ring-exit recovery
    {
        var r2: [2]f64 = undefined;
        var ma2 = MovingAverage(f64).init(&r2);
        try std.testing.expectApproxEqRel(@as(f64, 0.5e308), ma2.step(1e308), 1e-14);
        try std.testing.expectApproxEqRel(@as(f64, 1e308), ma2.step(1e308), 1e-14);
        try std.testing.expectApproxEqRel(@as(f64, 0.5e308), ma2.step(0.0), 1e-14);
        try std.testing.expectEqual(@as(f64, 0.0), ma2.step(0.0));

        ma2.reset();
        try std.testing.expect(std.math.isPositiveInf(ma2.step(std.math.inf(f64))));
        try std.testing.expect(std.math.isPositiveInf(ma2.step(2.0)));
        try std.testing.expectApproxEqAbs(@as(f64, 3.0), ma2.step(4.0), 1e-12);

        ma2.reset();
        try std.testing.expect(std.math.isNan(ma2.step(std.math.nan(f64))));
        try std.testing.expect(std.math.isNan(ma2.step(2.0)));
        try std.testing.expectApproxEqAbs(@as(f64, 3.0), ma2.step(4.0), 1e-12);

        var r2c: [2]types.Cf64 = undefined;
        var ma2c = MovingAverage(types.Cf64).init(&r2c);
        _ = ma2c.step(types.Cf64.init(1e308, 0.0));
        const avg_c = ma2c.step(types.Cf64.init(1e308, 0.0));
        try std.testing.expectApproxEqRel(@as(f64, 1e308), avg_c.re, 1e-14);
        try std.testing.expectEqual(@as(f64, 0.0), avg_c.im);

        // slidingWindowSum reports +inf on finite overflow and recovers cleanly
        const ov_seq = [_]f64{ 1e308, 1e308, -1e308 };
        var sw_ov: [3]f64 = undefined;
        slidingWindowSum(f64, &sw_ov, &ov_seq, 2);
        try std.testing.expectApproxEqRel(@as(f64, 1e308), sw_ov[0], 1e-14);
        try std.testing.expect(std.math.isPositiveInf(sw_ov[1]));
        try std.testing.expectEqual(@as(f64, 0.0), sw_ov[2]);

        const inf_seq = [_]f64{ std.math.inf(f64), 1.0, 2.0 };
        var sw_inf: [3]f64 = undefined;
        slidingWindowSum(f64, &sw_inf, &inf_seq, 2);
        try std.testing.expect(std.math.isPositiveInf(sw_inf[0]));
        try std.testing.expect(std.math.isPositiveInf(sw_inf[1]));
        try std.testing.expectApproxEqAbs(@as(f64, 3.0), sw_inf[2], 1e-12);
    }

    // 7. Overflow-safe convolveOutLen & convolveFftLen
    const max_u = std.math.maxInt(usize);
    try std.testing.expectEqual(max_u, convolveOutLen(max_u, 1, .full));
    try std.testing.expectEqual(@as(usize, 0), convolveOutLen(max_u, 2, .full));
    try std.testing.expectEqual(@as(usize, 0), convolveFftLen(max_u, 1));
    try std.testing.expectEqual(@as(usize, 0), convolveFftLen(max_u, 2));
}
