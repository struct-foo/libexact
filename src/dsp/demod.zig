//! Demodulation, Carrier/Timing Recovery, Equalization, and Adaptive Filtering (`libexact.dsp.demod`).
//!
//! Freestanding, zero-allocation steady-state DSP receiver primitives:
//! - Quadrature FM discriminator, Envelope detection, AM synchronous detection
//! - Hilbert transform / analytic signal (FIR & FFT)
//! - Carrier recovery: 2nd-order PLL, FLL, Costas loop (BPSK/QPSK/8PSK)
//! - Timing recovery: Gardner TED, Mueller & Müller TED, Early-Late TED
//! - Automatic Gain Control (AGC)
//! - CFO estimation (Moose, Kay) & SCO estimation (pilot phase slope)
//! - Constellation slicing (BPSK, QPSK, PSK, 16-QAM, 64-QAM, generic),
//!   soft-decision LLR, and EVM calculation
//! - One-tap complex equalization (ZF & MMSE)
//! - LMS / Normalized LMS Adaptive FIR (real & complex)
//!
//! Example:
//! ```zig
//! const demod = libexact.dsp.demod;
//! var pll = demod.Pll(f32).init(0.08, demod.CRITICAL_DAMPING, -1.0, 1.0);
//! var out = libexact.dsp.Cf32.zero();
//! for (0..300) |i| {
//!     const z = libexact.dsp.Cf32.cis(@floatCast(0.04 * @as(f64, @floatFromInt(i)) + 0.5));
//!     out = pll.step(z);
//! }
//! try std.testing.expectApproxEqAbs(@as(f32, 0.0), out.phase(), 2e-2);
//! ```

const std = @import("std");
const types = @import("types.zig");
const dmath = @import("math.zig");
const filter = @import("filter.zig");
const fft = @import("fft.zig");
const vec = @import("vec.zig");

const Complex = types.Complex;

/// Critically damped Butterworth second-order loop damping ratio (`zeta = 1 / sqrt(2)`)
/// yielding maximally flat closed-loop magnitude response in `Pll`, `CostasLoop`, and
/// `AmSyncDetector`.
pub const CRITICAL_DAMPING: f64 = std.math.sqrt1_2;

/// Minimum normalized loop bandwidth clamp for second-order carrier loops.
const MIN_LOOP_BW: f64 = 1e-6;
/// Minimum loop damping ratio clamp ensuring closed-loop stability.
const MIN_DAMPING: f64 = 0.1;
/// Minimum noise variance / denominator floor preventing division by zero in LLR and EVM.
const MIN_NOISE_VAR: f64 = 1e-12;
/// Minimum reference amplitude and gain floor for `Agc`.
const AGC_MIN_REFERENCE: f64 = 1e-6;
const AGC_MIN_GAIN: f64 = 1e-6;
/// Per-sample multiplicative gain step bounds in `Agc` preventing overshoot.
const AGC_STEP_MIN: f64 = 0.5;
const AGC_STEP_MAX: f64 = 1.5;
/// Default power regularization epsilon in Normalized LMS (`AdaptiveFir`).
const NLMS_DEFAULT_EPS: f64 = 1e-6;
/// Outer PAM-4 slicing threshold `2 / sqrt(10)` for unit-average-power 16-QAM `{-3,-1,+1,+3}/sqrt(10)`.
const QAM16_OUTER_THRESH: f64 = 2.0 / @sqrt(10.0);
/// Kay (1989) optimal parabolic phase-difference weighting prefactor `3 / 2`.
const KAY_WEIGHT_SCALE: f64 = 1.5;

comptime {
    std.debug.assert(@abs(CRITICAL_DAMPING * CRITICAL_DAMPING - 0.5) < 1e-15);
    std.debug.assert(AGC_STEP_MIN > 0.0 and AGC_STEP_MIN < 1.0 and AGC_STEP_MAX > 1.0);
}

// =============================================================================
// FM Discriminator, Envelope Detection, AM Synchronous Detection, Hilbert/Analytic
// =============================================================================

/// Streaming quadrature FM discriminator: `y[n] = gain * atan2(im, re)` of `x[n] * conj(x[n - 1])`.
pub fn FmDiscriminator(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        gain: T,
        prev: C = C.one(),

        pub fn init(gain: T) Self {
            std.debug.assert(std.math.isFinite(gain));
            return .{ .gain = gain };
        }

        pub fn reset(self: *Self) void {
            self.prev = C.one();
        }

        pub inline fn step(self: *Self, x: C) T {
            const p = x.mulConj(self.prev);
            self.prev = x;
            return self.gain * p.phase();
        }

        pub fn process(self: *Self, dst: []T, src: []const C) void {
            std.debug.assert(dst.len == src.len);
            for (dst, src) |*d, s| d.* = self.step(s);
        }
    };
}

/// Instantaneous envelope detection `dst[i] = |x[i]|` for complex IQ signals.
pub fn envelopeDetect(comptime T: type, dst: []T, src: []const Complex(T)) void {
    vec.complexMag(T, dst, src, .exact);
}

/// Streaming asymmetric attack/release envelope detector (works on real or complex signals).
///
/// Example:
/// ```zig
/// var env = libexact.dsp.demod.EnvelopeDetector(f32).init(0.5, 0.1);
/// try std.testing.expectApproxEqAbs(@as(f32, 0.5), env.step(1.0), 1e-6);
/// try std.testing.expectApproxEqAbs(@as(f32, 0.45), env.step(0.0), 1e-6);
/// ```
pub fn EnvelopeDetector(comptime SampleT: type) type {
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    const T = if (is_c) SampleT.Scalar else SampleT;
    comptime std.debug.assert(types.isFloat(T));
    return struct {
        const Self = @This();

        attack: T,
        release: T,
        env: T = 0,

        pub fn init(attack: T, release: T) Self {
            std.debug.assert(std.math.isFinite(attack) and std.math.isFinite(release));
            return .{
                .attack = std.math.clamp(attack, @as(T, 0.0), @as(T, 1.0)),
                .release = std.math.clamp(release, @as(T, 0.0), @as(T, 1.0)),
            };
        }

        pub fn reset(self: *Self) void {
            self.env = 0;
        }

        pub inline fn step(self: *Self, x: SampleT) T {
            const mag: T = if (comptime is_c) x.mag() else @abs(x);
            const coeff = if (mag > self.env) self.attack else self.release;
            self.env = std.math.lerp(self.env, mag, coeff);
            return self.env;
        }

        pub fn process(self: *Self, dst: []T, src: []const SampleT) void {
            std.debug.assert(dst.len == src.len);
            for (dst, src) |*d, s| d.* = self.step(s);
        }
    };
}

/// Compute exact discrete-time analytic signal `z[n] = x[n] + j * H{x}[n]` via FFT (zero-alloc).
/// Requires `plan.n == src.len` and `scratch.len >= FftPlan(T).scratchLen(plan.n)`.
pub fn analyticSignalFft(
    comptime T: type,
    plan: *const fft.FftPlan(T),
    dst: []Complex(T),
    src: []const T,
    scratch: []Complex(T),
) void {
    const n = plan.n;
    std.debug.assert(n > 0 and dst.len == n and src.len == n);
    std.debug.assert(scratch.len >= fft.FftPlan(T).scratchLen(n));
    for (0..n) |i| dst[i] = Complex(T).init(src[i], 0);
    plan.forward(dst, dst, scratch);
    // Multiply positive frequencies by 2, keep DC and Nyquist (if even) by 1, zero negative frequencies.
    const half = n / 2;
    if ((n & 1) == 0) {
        for (1..half) |k| dst[k] = dst[k].scale(2.0);
        for (half + 1..n) |k| dst[k] = Complex(T).zero();
    } else {
        for (1..half + 1) |k| dst[k] = dst[k].scale(2.0);
        for (half + 1..n) |k| dst[k] = Complex(T).zero();
    }
    plan.inverse(dst, dst, scratch);
}

/// Streaming FIR Hilbert transformer producing complex analytic signal `x[n - D] + j * H{x}[n]`.
pub fn HilbertTransform(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        fir: filter.FirFilter(T, T),
        delay: usize,

        pub fn init(rev_hilbert_taps: []const T, history: []T) Self {
            std.debug.assert(rev_hilbert_taps.len >= 3 and (rev_hilbert_taps.len & 1) == 1);
            return .{
                .fir = filter.FirFilter(T, T).init(rev_hilbert_taps, history),
                .delay = rev_hilbert_taps.len / 2,
            };
        }

        pub fn reset(self: *Self) void {
            self.fir.reset();
        }

        pub fn groupDelay(self: *const Self) f64 {
            return @floatFromInt(self.delay);
        }

        pub fn step(self: *Self, x: T) C {
            const n = self.fir.rev_taps.len;
            const imag_part = self.fir.step(x);
            // Delayed real sample at exact group delay `delay` inside the double-buffered history
            const prev_pos = if (self.fir.pos == 0) n - 1 else self.fir.pos - 1;
            const real_part = self.fir.history[prev_pos + 1 + (n - 1 - self.delay)];
            return C.init(real_part, imag_part);
        }

        pub fn process(self: *Self, dst: []C, src: []const T) void {
            std.debug.assert(dst.len == src.len);
            for (dst, src) |*d, s| d.* = self.step(s);
        }
    };
}

// =============================================================================
// Carrier Synchronization: PLL, FLL, Costas Loop, AM Synchronous Detector
// =============================================================================

/// 2nd-order proportional-integral Phase-Locked Loop (PLL) for carrier tracking.
pub fn Pll(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        phase: f64 = 0.0,
        freq: f64 = 0.0, // rad / sample
        alpha: f64,
        beta: f64,
        min_freq: f64,
        max_freq: f64,

        /// Design loop gains from normalized loop bandwidth `loop_bw` (`2*pi * Bn / fs`, typical `0.01..0.1`)
        /// and damping factor `damping` (typically `CRITICAL_DAMPING = 1 / sqrt(2)`).
        pub fn init(loop_bw: f64, damping: f64, min_freq_rad: f64, max_freq_rad: f64) Self {
            std.debug.assert(loop_bw > 0.0 and std.math.isFinite(loop_bw));
            std.debug.assert(damping > 0.0 and std.math.isFinite(damping));
            std.debug.assert(min_freq_rad <= max_freq_rad);
            const bw = @max(loop_bw, MIN_LOOP_BW);
            const zeta = @max(damping, MIN_DAMPING);
            const denom = 1.0 + 2.0 * zeta * bw + bw * bw;
            return .{
                .alpha = (4.0 * zeta * bw) / denom,
                .beta = (4.0 * bw * bw) / denom,
                .min_freq = min_freq_rad,
                .max_freq = max_freq_rad,
            };
        }

        pub fn reset(self: *Self) void {
            self.phase = 0.0;
            self.freq = 0.0;
        }

        /// Step PLL with complex input `x`, returning phase-locked output `x * exp(-j * phase)`.
        pub fn step(self: *Self, x: C) C {
            const nco = C.init(@floatCast(@cos(-self.phase)), @floatCast(@sin(-self.phase)));
            const out = x.mul(nco);
            const err: f64 = @floatCast(out.phase());
            self.freq = std.math.clamp(self.freq + self.beta * err, self.min_freq, self.max_freq);
            self.phase = dmath.wrapPhaseScalar(f64, self.phase + self.freq + self.alpha * err);
            return out;
        }

        pub fn process(self: *Self, dst: []C, src: []const C) void {
            std.debug.assert(dst.len == src.len);
            for (dst, src) |*d, s| d.* = self.step(s);
        }
    };
}

/// AM Synchronous Detector: locks onto carrier via 2nd-order PLL, takes coherent I projection,
/// and removes DC carrier bias.
pub fn AmSyncDetector(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        pll: Pll(T),
        dc_block: filter.DcBlocker(T),

        pub fn init(loop_bw: f64, dc_alpha: T) Self {
            std.debug.assert(loop_bw > 0.0 and std.math.isFinite(loop_bw));
            return .{
                .pll = Pll(T).init(loop_bw, CRITICAL_DAMPING, -std.math.pi, std.math.pi),
                .dc_block = filter.DcBlocker(T).init(dc_alpha),
            };
        }

        pub fn reset(self: *Self) void {
            self.pll.reset();
            self.dc_block.reset();
        }

        pub fn step(self: *Self, x: C) T {
            const synced = self.pll.step(x);
            return self.dc_block.step(synced.re);
        }

        pub fn process(self: *Self, dst: []T, src: []const C) void {
            std.debug.assert(dst.len == src.len);
            for (dst, src) |*d, s| d.* = self.step(s);
        }
    };
}

/// Frequency-Locked Loop (FLL) tracking carrier frequency using cross/dot frequency discriminator.
pub fn Fll(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        phase: f64 = 0.0,
        freq: f64 = 0.0,
        gain: f64,
        min_freq: f64,
        max_freq: f64,
        prev_out: C = C.one(),

        pub fn init(gain: f64, min_freq_rad: f64, max_freq_rad: f64) Self {
            std.debug.assert(gain >= 0.0 and std.math.isFinite(gain));
            std.debug.assert(min_freq_rad <= max_freq_rad);
            return .{ .gain = gain, .min_freq = min_freq_rad, .max_freq = max_freq_rad };
        }

        pub fn reset(self: *Self) void {
            self.phase = 0.0;
            self.freq = 0.0;
            self.prev_out = C.one();
        }

        pub fn step(self: *Self, x: C) C {
            const nco = C.init(@floatCast(@cos(-self.phase)), @floatCast(@sin(-self.phase)));
            const out = x.mul(nco);
            const freq_err: f64 = @floatCast(out.mulConj(self.prev_out).phase());
            self.prev_out = out;
            self.freq = std.math.clamp(self.freq + self.gain * freq_err, self.min_freq, self.max_freq);
            self.phase = dmath.wrapPhaseScalar(f64, self.phase + self.freq);
            return out;
        }

        pub fn process(self: *Self, dst: []C, src: []const C) void {
            std.debug.assert(dst.len == src.len);
            for (dst, src) |*d, s| d.* = self.step(s);
        }
    };
}

pub const CostasOrder = enum(u8) {
    bpsk = 2,
    qpsk = 4,
    psk8 = 8,
};

/// Costas Loop for suppressed-carrier BPSK (order 2), QPSK (order 4), and 8-PSK (order 8) recovery.
pub fn CostasLoop(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        order: CostasOrder,
        phase: f64 = 0.0,
        freq: f64 = 0.0,
        alpha: f64,
        beta: f64,
        max_freq: f64,

        pub fn init(order: CostasOrder, loop_bw: f64, damping: f64, max_freq_rad: f64) Self {
            std.debug.assert(loop_bw > 0.0 and std.math.isFinite(loop_bw));
            std.debug.assert(damping > 0.0 and std.math.isFinite(damping));
            std.debug.assert(std.math.isFinite(max_freq_rad));
            const bw = @max(loop_bw, MIN_LOOP_BW);
            const zeta = @max(damping, MIN_DAMPING);
            const denom = 1.0 + 2.0 * zeta * bw + bw * bw;
            return .{
                .order = order,
                .alpha = (4.0 * zeta * bw) / denom,
                .beta = (4.0 * bw * bw) / denom,
                .max_freq = @abs(max_freq_rad),
            };
        }

        pub fn reset(self: *Self) void {
            self.phase = 0.0;
            self.freq = 0.0;
        }

        inline fn phaseError(self: *const Self, s: C) f64 {
            const re: f64 = @floatCast(s.re);
            const im: f64 = @floatCast(s.im);
            return switch (self.order) {
                .bpsk => (if (re >= 0.0) @as(f64, 1.0) else -1.0) * im,
                .qpsk => (if (re >= 0.0) @as(f64, 1.0) else -1.0) * im - (if (im >= 0.0) @as(f64, 1.0) else -1.0) * re,
                .psk8 => blk: {
                    const ang = std.math.atan2(im, re);
                    const step_ang = std.math.tau / 8.0;
                    const nearest = @round(ang / step_ang) * step_ang;
                    break :blk dmath.wrapPhaseScalar(f64, ang - nearest);
                },
            };
        }

        pub fn step(self: *Self, x: C) C {
            const nco = C.init(@floatCast(@cos(-self.phase)), @floatCast(@sin(-self.phase)));
            const out = x.mul(nco);
            const err = std.math.clamp(self.phaseError(out), -1.0, 1.0);
            self.freq = std.math.clamp(self.freq + self.beta * err, -self.max_freq, self.max_freq);
            self.phase = dmath.wrapPhaseScalar(f64, self.phase + self.freq + self.alpha * err);
            return out;
        }

        pub fn process(self: *Self, dst: []C, src: []const C) void {
            std.debug.assert(dst.len == src.len);
            for (dst, src) |*d, s| d.* = self.step(s);
        }
    };
}

// =============================================================================
// Symbol Timing Recovery: Gardner, Mueller & Müller, Early-Late
// =============================================================================

/// Non-data-aided Gardner Timing Error Detector (requires 2 samples/symbol:
/// `prev_sym` = x[k-1], `mid` = x[k-1/2], `curr_sym` = x[k]).
pub inline fn gardnerTed(comptime T: type, prev_sym: Complex(T), mid: Complex(T), curr_sym: Complex(T)) T {
    const diff = curr_sym.sub(prev_sym);
    return diff.mulConj(mid).re;
}

/// Decision-directed Mueller & Müller Timing Error Detector (1 sample/symbol).
pub inline fn muellerMullerTed(
    comptime T: type,
    prev_sym: Complex(T),
    curr_sym: Complex(T),
    prev_dec: Complex(T),
    curr_dec: Complex(T),
) T {
    return curr_sym.mulConj(prev_dec).re - prev_sym.mulConj(curr_dec).re;
}

/// Early-Late Gate Timing Error Detector: `|late|^2 - |early|^2` (or Re((late - early)*conj(prompt))).
pub inline fn earlyLateTed(comptime T: type, early: Complex(T), prompt: Complex(T), late: Complex(T)) T {
    return late.sub(early).mulConj(prompt).re;
}

/// Streaming symbol timing recovery loop supporting Gardner, Mueller & Müller, and Early-Late TEDs.
pub const TimingTedKind = enum(u8) {
    gardner = 0,
    mueller_muller = 1,
    early_late = 2,
};

pub fn TimingRecovery(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    const HIST_LEN: usize = 16;
    return struct {
        const Self = @This();

        ted: TimingTedKind,
        sps: f64,
        omega: f64,
        omega_min: f64,
        omega_max: f64,
        /// Fractional position in `[0, 1)` within the interval `[sym_idx, sym_idx + 1]`.
        mu: f64 = 0.0,
        gain_mu: f64,
        gain_omega: f64,
        prev_sym: C = C.zero(),
        prev_dec: C = C.zero(),
        /// Cached pre-symbol sample (Gardner midpoint or Early-Late early sample) retained across chunks.
        mid_sym: C = C.zero(),
        /// Cached prompt symbol retained across chunks while Early-Late waits for its late sample.
        prompt_sym: C = C.zero(),
        /// Integer index of the next symbol to emit (in global input samples).
        sym_idx: u64 = 0,
        /// Total raw input samples ingested into `hist` so far.
        ingested: u64 = 0,
        /// Sub-symbol capture stage: 0 = need mid/early, 1 = need prompt, 2 = need late (Early-Late).
        stage: u8 = 0,
        /// Power-of-two rolling raw input history retaining the latest `HIST_LEN` samples.
        hist: [HIST_LEN]C = @splat(C.zero()),

        pub fn init(ted: TimingTedKind, sps: f64, gain_mu: f64, gain_omega: f64, max_rel_dev: f64) Self {
            std.debug.assert(sps >= 1.0 and std.math.isFinite(sps));
            std.debug.assert(max_rel_dev >= 0.0 and max_rel_dev < 1.0);
            return .{
                .ted = ted,
                .sps = sps,
                .omega = sps,
                .omega_min = sps * (1.0 - max_rel_dev),
                .omega_max = sps * (1.0 + max_rel_dev),
                .gain_mu = gain_mu,
                .gain_omega = gain_omega,
            };
        }

        pub fn reset(self: *Self) void {
            self.omega = self.sps;
            self.mu = 0.0;
            self.prev_sym = C.zero();
            self.prev_dec = C.zero();
            self.mid_sym = C.zero();
            self.prompt_sym = C.zero();
            self.sym_idx = 0;
            self.ingested = 0;
            self.stage = 0;
            self.hist = @splat(C.zero());
        }

        inline fn offsetPos(base_idx: u64, base_mu: f64, delta: f64) struct { idx: u64, frac: f64 } {
            const raw = base_mu + delta;
            if (raw >= 0.0) {
                const whole: u64 = std.math.lossyCast(u64, @floor(raw));
                const frac = std.math.clamp(raw - @as(f64, @floatFromInt(whole)), 0.0, 1.0);
                if (frac >= 1.0) return .{ .idx = base_idx +| whole +| 1, .frac = 0.0 };
                return .{ .idx = base_idx +| whole, .frac = frac };
            } else {
                const back: u64 = std.math.lossyCast(u64, @ceil(-raw));
                if (back > base_idx) return .{ .idx = 0, .frac = 0.0 };
                const res_idx = base_idx - back;
                const frac = std.math.clamp(raw + @as(f64, @floatFromInt(back)), 0.0, 1.0);
                if (frac >= 1.0) return .{ .idx = res_idx + 1, .frac = 0.0 };
                return .{ .idx = res_idx, .frac = frac };
            }
        }

        inline fn ensureIngested(self: *Self, need: u64, src: []const C, consumed: *usize) bool {
            while (self.ingested < need) {
                if (consumed.* >= src.len) return false;
                self.hist[@intCast(self.ingested & (HIST_LEN - 1))] = src[consumed.*];
                self.ingested += 1;
                consumed.* += 1;
            }
            return true;
        }

        inline fn interpHist(self: *const Self, idx: u64, frac: f64) C {
            std.debug.assert(self.ingested >= 2);
            const oldest: u64 = if (self.ingested > HIST_LEN) self.ingested - HIST_LEN else 0;
            const idx0: u64 = if (idx < oldest) oldest else @min(idx, self.ingested - 2);
            const idx1: u64 = idx0 + 1;
            const a = self.hist[@intCast(idx0 & (HIST_LEN - 1))];
            const b = self.hist[@intCast(idx1 & (HIST_LEN - 1))];
            const f: T = @floatCast(frac);
            return C.init(std.math.lerp(a.re, b.re, f), std.math.lerp(a.im, b.im, f));
        }

        /// Recover symbol-spaced samples into `dst`, returning `StreamCounts`.
        /// Retains input history and lookahead state internally so output symbols and loop
        /// state are invariant across 1-sample, arbitrary chunk, and batch partitions.
        pub fn process(self: *Self, dst: []C, src: []const C) types.StreamCounts {
            var consumed: usize = 0;
            var produced: usize = 0;

            while (produced < dst.len) {
                var sym: C = undefined;
                var err_f: f64 = 0.0;

                switch (self.ted) {
                    .mueller_muller => {
                        if (!self.ensureIngested(self.sym_idx + 2, src, &consumed)) break;
                        sym = self.interpHist(self.sym_idx, self.mu);
                        const dec = C.init(if (sym.re >= 0) 1 else -1, if (sym.im >= 0) 1 else -1);
                        err_f = @floatCast(muellerMullerTed(T, self.prev_sym, sym, self.prev_dec, dec));
                        self.prev_dec = dec;
                    },
                    .gardner => {
                        if (self.stage == 0) {
                            const mp = offsetPos(self.sym_idx, self.mu, -0.5 * self.omega);
                            if (!self.ensureIngested(mp.idx + 2, src, &consumed)) break;
                            self.mid_sym = self.interpHist(mp.idx, mp.frac);
                            self.stage = 1;
                        }
                        if (!self.ensureIngested(self.sym_idx + 2, src, &consumed)) break;
                        sym = self.interpHist(self.sym_idx, self.mu);
                        err_f = @floatCast(gardnerTed(T, self.prev_sym, self.mid_sym, sym));
                        self.stage = 0;
                    },
                    .early_late => {
                        const half = 0.25 * self.omega;
                        if (self.stage == 0) {
                            const ep = offsetPos(self.sym_idx, self.mu, -half);
                            if (!self.ensureIngested(ep.idx + 2, src, &consumed)) break;
                            self.mid_sym = self.interpHist(ep.idx, ep.frac);
                            self.stage = 1;
                        }
                        if (self.stage == 1) {
                            if (!self.ensureIngested(self.sym_idx + 2, src, &consumed)) break;
                            self.prompt_sym = self.interpHist(self.sym_idx, self.mu);
                            self.stage = 2;
                        }
                        const lp = offsetPos(self.sym_idx, self.mu, half);
                        if (!self.ensureIngested(lp.idx + 2, src, &consumed)) break;
                        sym = self.prompt_sym;
                        const late = self.interpHist(lp.idx, lp.frac);
                        err_f = @floatCast(earlyLateTed(T, self.mid_sym, sym, late));
                        self.stage = 0;
                    },
                }

                dst[produced] = sym;
                produced += 1;

                const e_clamped = std.math.clamp(err_f, -1.0, 1.0);
                self.prev_sym = sym;
                self.omega = std.math.clamp(self.omega + self.gain_omega * e_clamped, self.omega_min, self.omega_max);
                const next_pos = offsetPos(self.sym_idx, self.mu, self.omega + self.gain_mu * e_clamped);
                self.sym_idx = next_pos.idx;
                self.mu = next_pos.frac;
            }
            return .{ .consumed = consumed, .produced = produced };
        }
    };
}

// =============================================================================
// Automatic Gain Control (AGC), CFO & SCO Estimation
// =============================================================================

/// Streaming Automatic Gain Control (AGC) driving signal RMS/magnitude toward `reference`.
pub fn Agc(comptime SampleT: type) type {
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    const T = if (is_c) SampleT.Scalar else SampleT;
    comptime std.debug.assert(types.isFloat(T));
    return struct {
        const Self = @This();

        rate: T,
        reference: T,
        gain: T = 1.0,
        max_gain: T,

        pub fn init(rate: T, reference: T, max_gain: T) Self {
            std.debug.assert(std.math.isFinite(rate) and reference > 0.0 and max_gain > 0.0);
            return .{
                .rate = std.math.clamp(rate, @as(T, 0.0), @as(T, 1.0)),
                .reference = @max(reference, @as(T, @floatCast(AGC_MIN_REFERENCE))),
                .gain = 1.0,
                .max_gain = @max(max_gain, 1.0),
            };
        }

        pub fn reset(self: *Self) void {
            self.gain = 1.0;
        }

        pub inline fn step(self: *Self, x: SampleT) SampleT {
            const y = if (comptime is_c) x.scale(self.gain) else x * self.gain;
            const mag: T = if (comptime is_c) y.mag() else @abs(y);
            // Amplitude-invariant multiplicative AGC update so weak and strong signals converge identically
            const err = (self.reference - mag) / self.reference;
            const factor = std.math.clamp(
                @as(T, 1.0) + self.rate * err,
                @as(T, @floatCast(AGC_STEP_MIN)),
                @as(T, @floatCast(AGC_STEP_MAX)),
            );
            self.gain = std.math.clamp(self.gain * factor, @as(T, @floatCast(AGC_MIN_GAIN)), self.max_gain);
            return y;
        }

        pub fn process(self: *Self, dst: []SampleT, src: []const SampleT) void {
            std.debug.assert(dst.len == src.len);
            for (dst, src) |*d, s| d.* = self.step(s);
        }
    };
}

/// Moose repeated-preamble Carrier Frequency Offset (CFO) estimator in Hz.
/// Correlates `x[0..repeat_len]` with `x[repeat_len..2*repeat_len]`.
pub fn estimateCfoMoose(comptime T: type, x: []const Complex(T), repeat_len: usize, sample_rate_hz: f64) f64 {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(sample_rate_hz > 0.0 and std.math.isFinite(sample_rate_hz));
    if (repeat_len == 0 or x.len < 2 * repeat_len) return 0.0;
    const c = vec.complexDotConjWide(T, f64, x[repeat_len .. 2 * repeat_len], x[0..repeat_len]);
    const ang = std.math.atan2(c.im, c.re);
    return ang * sample_rate_hz / (std.math.tau * @as(f64, @floatFromInt(repeat_len)));
}

/// Kay's optimal weighted phase-difference CFO estimator for single-tone / unmodulated bursts (Hz).
pub fn estimateCfoKay(comptime T: type, x: []const Complex(T), sample_rate_hz: f64) f64 {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(sample_rate_hz > 0.0 and std.math.isFinite(sample_rate_hz));
    if (x.len < 2) return 0.0;
    const n = x.len;
    const nf: f64 = @floatFromInt(n);
    const scale = KAY_WEIGHT_SCALE * nf / (nf * nf - 1.0);
    var omega_hat: f64 = 0.0;
    for (0..n - 1) |k| {
        const kf: f64 = @floatFromInt(k + 1);
        const term = (kf - 0.5 * nf) / (0.5 * nf);
        const w = scale * (1.0 - term * term);
        const dphi: f64 = @floatCast(x[k + 1].mulConj(x[k]).phase());
        omega_hat += w * dphi;
    }
    return omega_hat * sample_rate_hz / std.math.tau;
}

/// Estimate Sample Clock Offset (SCO, in fractional ppm / ratio `df_s / f_s`) via linear regression
/// of phase difference `delta_phase[i]` across OFDM pilot subcarrier indices `pilot_bins[i]`
/// separated by `symbol_spacing_samples` time samples.
pub fn estimateScoFromPilots(
    pilot_bins: []const f64,
    delta_phases: []const f64,
    fft_size: f64,
    symbol_spacing_samples: f64,
) f64 {
    std.debug.assert(pilot_bins.len == delta_phases.len);
    if (pilot_bins.len < 2 or fft_size <= 0.0 or symbol_spacing_samples <= 0.0) return 0.0;
    var mean_k: f64 = 0.0;
    var mean_p: f64 = 0.0;
    for (pilot_bins, delta_phases) |k, p| {
        mean_k += k;
        mean_p += p;
    }
    const nf: f64 = @floatFromInt(pilot_bins.len);
    mean_k /= nf;
    mean_p /= nf;
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (pilot_bins, delta_phases) |k, p| {
        const dk = k - mean_k;
        num += dk * (p - mean_p);
        den += dk * dk;
    }
    if (!(den > 0.0)) return 0.0;
    const slope = num / den; // rad per bin over symbol_spacing_samples
    return slope * fft_size / (std.math.tau * symbol_spacing_samples);
}

// =============================================================================
// Constellation Slicing, Soft-Decision LLRs, EVM, One-Tap Equalization
// =============================================================================

pub inline fn sliceBpsk(comptime T: type, z: Complex(T)) u1 {
    return if (z.re >= 0) 1 else 0;
}

/// Gray-coded QPSK slicer returning 2-bit symbol (`bit0 = I>=0`, `bit1 = Q>=0`).
pub inline fn sliceQpsk(comptime T: type, z: Complex(T)) u2 {
    const b0: u2 = if (z.re >= 0) 1 else 0;
    const b1: u2 = if (z.im >= 0) 2 else 0;
    return b0 | b1;
}

/// Gray-coded 16-QAM slicer (expects standard `{-3, -1, +1, +3} / sqrt(10)` normalization).
pub fn sliceQam16(comptime T: type, z: Complex(T)) u4 {
    comptime std.debug.assert(types.isFloat(T));
    const thresh: T = @floatCast(QAM16_OUTER_THRESH);
    const qi = slicePam4(T, z.re, thresh);
    const qq = slicePam4(T, z.im, thresh);
    return (@as(u4, qq) << 2) | @as(u4, qi);
}

inline fn slicePam4(comptime T: type, v: T, thresh: T) u2 {
    if (v < -thresh) return 0b00;
    if (v < 0) return 0b01;
    if (v < thresh) return 0b11;
    return 0b10;
}

/// Generic minimum-Euclidean-distance constellation slicer returning nearest symbol index.
pub fn sliceConstellation(comptime T: type, z: Complex(T), constellation: []const Complex(T)) usize {
    std.debug.assert(constellation.len > 0);
    var best_idx: usize = 0;
    var best_d2 = z.sub(constellation[0]).magSq();
    for (constellation[1..], 1..) |pt, i| {
        const d2 = z.sub(pt).magSq();
        if (d2 < best_d2) {
            best_d2 = d2;
            best_idx = i;
        }
    }
    return best_idx;
}

inline fn scalbnSafeF64(x: f64, n: i32) f64 {
    if (x == 0.0) return x;
    return std.math.scalbn(x, n);
}

/// BPSK Log-Likelihood Ratio `LLR = 4 * Re(z) / noise_var` for unit constellation `{-1, +1}`
/// under total complex noise variance `noise_var = E[|w|^2]` (positive favors bit 1).
/// Matches `llrQpsk` and `llrConstellation` for the same complex noise variance convention.
pub inline fn llrBpsk(comptime T: type, z: Complex(T), noise_var: T) T {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(noise_var >= 0.0);
    const nv: f64 = @max(@as(f64, @floatCast(noise_var)), MIN_NOISE_VAR);
    return @floatCast(4.0 * (@as(f64, @floatCast(z.re)) / nv));
}

/// QPSK soft-decision LLRs `[llr_i, llr_q]` for normalized `±1/sqrt(2)` constellation
/// under total complex noise variance `noise_var = E[|w|^2]`.
pub inline fn llrQpsk(comptime T: type, z: Complex(T), noise_var: T) [2]T {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(noise_var >= 0.0);
    const nv: f64 = @max(@as(f64, @floatCast(noise_var)), MIN_NOISE_VAR);
    const scale: f64 = 2.0 * std.math.sqrt2;
    return .{
        @floatCast(scale * (@as(f64, @floatCast(z.re)) / nv)),
        @floatCast(scale * (@as(f64, @floatCast(z.im)) / nv)),
    };
}

/// Exponent-separated evaluation of `|z - p_a|^2 - |z - p_b|^2` using the exact factored
/// identity `(p_b - p_a) . ((z - p_a) + (z - p_b))` without `|z|^2` overflow, symmetric-pair
/// cancellation, or cross-axis underflow. Returns `(mantissa, exp2)` representing `mantissa * 2^exp2`.
inline fn distSqDiffFactored(zr: f64, zi: f64, ar: f64, ai: f64, br: f64, bi: f64) struct {
    m: f64,
    e: i32,
} {
    const ur = br - ar;
    const ui = bi - ai;
    // Cancel opposite-sign constellation coordinates before combining with small `z`,
    // and cancel same-sign coordinates against `z` first when `z` is near `a, b`.
    const vr = if ((ar < 0.0) != (br < 0.0)) 2.0 * zr - (ar + br) else (zr - ar) + (zr - br);
    const vi = if ((ai < 0.0) != (bi < 0.0)) 2.0 * zi - (ai + bi) else (zi - ai) + (zi - bi);

    const has_r = (ur != 0.0 and vr != 0.0);
    const has_i = (ui != 0.0 and vi != 0.0);
    if (!has_r and !has_i) return .{ .m = 0.0, .e = 0 };
    if (!has_i) {
        const fu = std.math.frexp(ur);
        const fv = std.math.frexp(vr);
        return .{ .m = fu.significand * fv.significand, .e = fu.exponent + fv.exponent };
    }
    if (!has_r) {
        const fu = std.math.frexp(ui);
        const fv = std.math.frexp(vi);
        return .{ .m = fu.significand * fv.significand, .e = fu.exponent + fv.exponent };
    }
    const fur = std.math.frexp(ur);
    const fvr = std.math.frexp(vr);
    const mr = fur.significand * fvr.significand;
    const er = fur.exponent + fvr.exponent;

    const fui = std.math.frexp(ui);
    const fvi = std.math.frexp(vi);
    const mi = fui.significand * fvi.significand;
    const ei = fui.exponent + fvi.exponent;

    if (er >= ei) {
        const diff = ei - er;
        const m = if (diff >= -60) mr + scalbnSafeF64(mi, diff) else mr;
        return .{ .m = m, .e = er };
    } else {
        const diff = er - ei;
        const m = if (diff >= -60) mi + scalbnSafeF64(mr, diff) else mi;
        return .{ .m = m, .e = ei };
    }
}

/// Generic Max-Log-MAP LLR computation for arbitrary `2^bits_per_sym` constellation
/// under total complex noise variance `noise_var = E[|w|^2]`.
/// Writes `bits_per_sym` LLRs into `out_llrs` (positive favors bit = 1).
pub fn llrConstellation(
    comptime T: type,
    out_llrs: []T,
    z: Complex(T),
    constellation: []const Complex(T),
    bits_per_sym: u5,
    noise_var: T,
) void {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(noise_var >= 0.0);
    std.debug.assert(out_llrs.len == bits_per_sym and constellation.len == (@as(usize, 1) << bits_per_sym));
    const nv: f64 = @max(@as(f64, @floatCast(noise_var)), MIN_NOISE_VAR);
    const zr_raw: f64 = @floatCast(z.re);
    const zi_raw: f64 = @floatCast(z.im);
    var max_all: f64 = @max(@abs(zr_raw), @abs(zi_raw));
    var all_finite = std.math.isFinite(zr_raw) and std.math.isFinite(zi_raw);
    for (constellation) |pt| {
        const pr: f64 = @floatCast(pt.re);
        const pi: f64 = @floatCast(pt.im);
        if (!std.math.isFinite(pr) or !std.math.isFinite(pi)) {
            all_finite = false;
            break;
        }
        max_all = @max(max_all, @max(@abs(pr), @abs(pi)));
    }
    if (!all_finite) {
        @memset(out_llrs, std.math.nan(T));
        return;
    }

    // Power-of-two pre-shift prevents `(zr - pr) + (zr - qr)` overflow near floatMax
    // and lifts subnormals into normal range without distorting relative geometry.
    const s_exp: i32 = if (max_all > 1.0e300)
        -2
    else if (max_all > 0.0 and max_all < 1.0e-290)
        54
    else
        0;
    const zr = scalbnSafeF64(zr_raw, s_exp);
    const zi = scalbnSafeF64(zi_raw, s_exp);
    const fnv = std.math.frexp(nv);

    for (0..bits_per_sym) |b| {
        const bit_mask = @as(usize, 1) << @intCast(b);
        var best0_set = false;
        var best1_set = false;
        var b0r: f64 = 0.0;
        var b0i: f64 = 0.0;
        var b1r: f64 = 0.0;
        var b1i: f64 = 0.0;
        for (constellation, 0..) |pt, idx| {
            const pr = scalbnSafeF64(@floatCast(pt.re), s_exp);
            const pi = scalbnSafeF64(@floatCast(pt.im), s_exp);
            if ((idx & bit_mask) != 0) {
                if (!best1_set) {
                    b1r = pr;
                    b1i = pi;
                    best1_set = true;
                } else {
                    // `|z - p|^2 < |z - b1|^2` iff `distSqDiffFactored(z, p, b1).m < 0`
                    if (distSqDiffFactored(zr, zi, pr, pi, b1r, b1i).m < 0.0) {
                        b1r = pr;
                        b1i = pi;
                    }
                }
            } else {
                if (!best0_set) {
                    b0r = pr;
                    b0i = pi;
                    best0_set = true;
                } else {
                    if (distSqDiffFactored(zr, zi, pr, pi, b0r, b0i).m < 0.0) {
                        b0r = pr;
                        b0i = pi;
                    }
                }
            }
        }
        // `LLR = (|z - b0|^2 - |z - b1|^2) / nv = (b1 - b0) . ((z - b0) + (z - b1)) / nv`
        const diff = distSqDiffFactored(zr, zi, b0r, b0i, b1r, b1i);
        if (diff.m == 0.0) {
            out_llrs[b] = 0;
            continue;
        }
        const val_m = diff.m / fnv.significand;
        const val_e = diff.e - fnv.exponent - 2 * s_exp;
        out_llrs[b] = @floatCast(scalbnSafeF64(val_m, val_e));
    }
}

/// Error Vector Magnitude (RMS ratio `sqrt(sum |rx - ref|^2) / sqrt(sum |ref|^2)`), widened
/// to `f64` with separate division-based error and reference scaling so extreme ratios and
/// subnormals evaluate accurately without overflow or reciprocal blowup.
/// Propagates `NaN` explicitly. When `ref` has zero energy, returns `+inf` for positive error
/// and `0.0` only when error is also `0.0`.
pub fn evmRms(comptime T: type, rx: []const Complex(T), ref: []const Complex(T)) f64 {
    std.debug.assert(rx.len == ref.len);
    if (rx.len == 0) return 0.0;

    var max_all: f64 = 0.0;
    var ref_scale: f64 = 0.0;
    var has_err_inf = false;
    var has_ref_inf = false;
    for (rx, ref) |r, s| {
        const rr: f64 = @floatCast(r.re);
        const ri: f64 = @floatCast(r.im);
        const sr: f64 = @floatCast(s.re);
        const si: f64 = @floatCast(s.im);
        if (std.math.isNan(rr) or std.math.isNan(ri) or std.math.isNan(sr) or std.math.isNan(si)) {
            return std.math.nan(f64);
        }
        const r_inf = std.math.isInf(rr) or std.math.isInf(ri);
        const s_inf = std.math.isInf(sr) or std.math.isInf(si);
        if (r_inf or s_inf) {
            const dr = rr - sr;
            const di = ri - si;
            if (std.math.isNan(dr) or std.math.isNan(di)) return std.math.nan(f64);
            if (std.math.isInf(dr) or std.math.isInf(di)) has_err_inf = true;
            if (s_inf) has_ref_inf = true;
            continue;
        }
        const rm = @max(@abs(rr), @abs(ri));
        const sm = @max(@abs(sr), @abs(si));
        if (sm > ref_scale) ref_scale = sm;
        max_all = @max(max_all, @max(rm, sm));
    }
    if (has_ref_inf) return std.math.nan(f64);
    if (has_err_inf) return std.math.inf(f64);
    if (max_all == 0.0) return 0.0;

    // Guard `rx - ref` against overflow when opposite-sign operands approach `floatMax(f64)`.
    const diff_shift: i32 = if (max_all > 0.25 * std.math.floatMax(f64)) -1 else 0;
    var err_scale: f64 = 0.0;
    for (rx, ref) |r, s| {
        const dr = scalbnSafeF64(@floatCast(r.re), diff_shift) - scalbnSafeF64(@floatCast(s.re), diff_shift);
        const di = scalbnSafeF64(@floatCast(r.im), diff_shift) - scalbnSafeF64(@floatCast(s.im), diff_shift);
        err_scale = @max(err_scale, @max(@abs(dr), @abs(di)));
    }
    if (err_scale == 0.0) return 0.0;
    if (ref_scale == 0.0) return std.math.inf(f64);

    // Divide directly by separate scales (never `1 / scale`) so subnormals and huge ratios are exact.
    var err_ss: f64 = 0.0;
    var ref_ss: f64 = 0.0;
    for (rx, ref) |r, s| {
        const dr = (scalbnSafeF64(@floatCast(r.re), diff_shift) - scalbnSafeF64(@floatCast(s.re), diff_shift)) / err_scale;
        const di = (scalbnSafeF64(@floatCast(r.im), diff_shift) - scalbnSafeF64(@floatCast(s.im), diff_shift)) / err_scale;
        const sr = @as(f64, @floatCast(s.re)) / ref_scale;
        const si = @as(f64, @floatCast(s.im)) / ref_scale;
        err_ss += dr * dr + di * di;
        ref_ss += sr * sr + si * si;
    }

    const fe = std.math.frexp(err_scale);
    const fr = std.math.frexp(ref_scale);
    const ratio_m = (fe.significand / fr.significand) * (@sqrt(err_ss) / @sqrt(ref_ss));
    const ratio_e = (fe.exponent - diff_shift) - fr.exponent;
    return scalbnSafeF64(ratio_m, ratio_e);
}

pub fn evmPercent(comptime T: type, rx: []const Complex(T), ref: []const Complex(T)) f64 {
    return evmRms(T, rx, ref) * 100.0;
}

pub fn evmDb(comptime T: type, rx: []const Complex(T), ref: []const Complex(T)) f64 {
    const e = evmRms(T, rx, ref);
    if (std.math.isInf(e)) return std.math.inf(f64);
    if (std.math.isNan(e)) return std.math.nan(f64);
    return 20.0 * @log10(@max(e, MIN_NOISE_VAR));
}

/// Exponent-separated evaluation of `(a * c + b * d) / (denom_m * 2^denom_e)` without
/// intermediate overflow, shared-component underflow, or `scalbn(0, n)` calls.
inline fn scaledMulSumF64(a: f64, c: f64, b: f64, d: f64, denom_m: f64, denom_e: i32) f64 {
    const has1 = (a != 0.0 and c != 0.0);
    const has2 = (b != 0.0 and d != 0.0);
    if (!has1 and !has2) return 0.0;
    if (!has2) {
        const fa = std.math.frexp(a);
        const fc = std.math.frexp(c);
        return scalbnSafeF64((fa.significand * fc.significand) / denom_m, fa.exponent + fc.exponent - denom_e);
    }
    if (!has1) {
        const fb = std.math.frexp(b);
        const fd = std.math.frexp(d);
        return scalbnSafeF64((fb.significand * fd.significand) / denom_m, fb.exponent + fd.exponent - denom_e);
    }
    const fa = std.math.frexp(a);
    const fc = std.math.frexp(c);
    const m1 = fa.significand * fc.significand;
    const e1 = fa.exponent + fc.exponent;
    const fb = std.math.frexp(b);
    const fd = std.math.frexp(d);
    const m2 = fb.significand * fd.significand;
    const e2 = fb.exponent + fd.exponent;
    if (e1 >= e2) {
        const diff = e2 - e1;
        const m = if (diff >= -60) m1 + scalbnSafeF64(m2, diff) else m1;
        return scalbnSafeF64(m / denom_m, e1 - denom_e);
    } else {
        const diff = e1 - e2;
        const m = if (diff >= -60) m2 + scalbnSafeF64(m1, diff) else m2;
        return scalbnSafeF64(m / denom_m, e2 - denom_e);
    }
}

/// One-tap complex frequency-domain/symbol equalizer:
/// `noise_var == 0` -> Zero-Forcing (`rx / h`); `noise_var > 0` -> MMSE (`rx * conj(h) / (|h|^2 + noise_var)`).
/// Widens components to `f64` with division-based scaling (no absolute channel-energy floor and
/// no subnormal reciprocal overflow); returns `0` only on zero denominator and propagates `NaN`.
///
/// Example:
/// ```zig
/// const Cf = libexact.dsp.Cf32;
/// const h = [_]Cf{ Cf.init(0.0, 2.0) };
/// const rx = [_]Cf{ Cf.init(-4.0, 2.0) }; // (1 + 2j) * 2j = -4 + 2j
/// var eq: [1]Cf = undefined;
/// libexact.dsp.demod.equalizeOneTap(f32, &eq, &rx, &h, 0.0);
/// try std.testing.expectApproxEqAbs(@as(f32, 1.0), eq[0].re, 1e-5);
/// try std.testing.expectApproxEqAbs(@as(f32, 2.0), eq[0].im, 1e-5);
/// ```
pub fn equalizeOneTap(
    comptime T: type,
    dst: []Complex(T),
    rx: []const Complex(T),
    channel: []const Complex(T),
    noise_var: T,
) void {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(dst.len == rx.len and dst.len == channel.len and noise_var >= 0.0);
    const nv: f64 = @floatCast(noise_var);
    const nan_c = Complex(T).init(std.math.nan(T), std.math.nan(T));
    if (std.math.isNan(nv)) {
        @memset(dst, nan_c);
        return;
    }
    const sqrt_nv = @sqrt(nv);
    for (dst, rx, channel) |*d, r, h| {
        const rr: f64 = @floatCast(r.re);
        const ri: f64 = @floatCast(r.im);
        const hr: f64 = @floatCast(h.re);
        const hi: f64 = @floatCast(h.im);
        if (std.math.isNan(rr) or std.math.isNan(ri) or std.math.isNan(hr) or std.math.isNan(hi)) {
            d.* = nan_c;
            continue;
        }
        const h_scale = @max(@abs(hr), @abs(hi));
        if (h_scale == 0.0) {
            if (!std.math.isFinite(rr) or !std.math.isFinite(ri)) {
                d.* = nan_c;
            } else {
                d.* = Complex(T).zero();
            }
            continue;
        }
        if (nv == 0.0) {
            const q = Complex(f64).init(rr, ri).div(Complex(f64).init(hr, hi));
            d.* = Complex(T).init(@floatCast(q.re), @floatCast(q.im));
            continue;
        }
        if (std.math.isInf(nv)) {
            if (std.math.isFinite(rr) and std.math.isFinite(ri) and std.math.isFinite(hr) and std.math.isFinite(hi)) {
                d.* = Complex(T).zero();
            } else {
                d.* = nan_c;
            }
            continue;
        }
        if (!std.math.isFinite(rr) or !std.math.isFinite(ri) or !std.math.isFinite(hr) or !std.math.isFinite(hi)) {
            const q = Complex(f64).init(rr, ri).div(Complex(f64).init(hr, hi));
            d.* = Complex(T).init(@floatCast(q.re), @floatCast(q.im));
            continue;
        }
        const scale = @max(h_scale, sqrt_nv);
        const hr_u = hr / h_scale;
        const hi_u = hi / h_scale;
        const h_over_s = h_scale / scale;
        const nvs = (nv / scale) / scale;
        const denom_s = (h_over_s * h_over_s) * (hr_u * hr_u + hi_u * hi_u) + nvs;
        if (denom_s == 0.0) {
            d.* = Complex(T).zero();
            continue;
        }
        const fs = std.math.frexp(scale);
        const denom_m = denom_s * (fs.significand * fs.significand);
        const denom_e = 2 * fs.exponent;
        d.* = Complex(T).init(
            @floatCast(scaledMulSumF64(rr, hr, ri, hi, denom_m, denom_e)),
            @floatCast(scaledMulSumF64(ri, hr, -rr, hi, denom_m, denom_e)),
        );
    }
}

// =============================================================================
// Adaptive FIR Filter (LMS & Normalized LMS, Real & Complex)
// =============================================================================

pub const AdaptiveMode = enum(u8) {
    lms = 0,
    nlms = 1,
};

/// Zero-allocation adaptive FIR filter supporting LMS and Normalized LMS (NLMS)
/// with optional weight leakage, for both real (`f32`/`f64`) and complex (`Complex(f32/f64)`) signals.
pub fn AdaptiveFir(comptime SampleT: type) type {
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    const T = if (is_c) SampleT.Scalar else SampleT;
    comptime std.debug.assert(types.isFloat(T));
    return struct {
        const Self = @This();

        weights: []SampleT,
        /// Caller-provided double-length input delay line of size `2 * weights.len`.
        history: []SampleT,
        pos: usize = 0,
        mu: T,
        eps: T,
        leakage: T,
        mode: AdaptiveMode,

        pub fn historyLen(num_taps: usize) usize {
            std.debug.assert(num_taps > 0);
            return 2 * num_taps;
        }

        pub fn init(weights: []SampleT, history: []SampleT, mu: T, mode: AdaptiveMode) Self {
            std.debug.assert(weights.len > 0 and history.len >= 2 * weights.len);
            std.debug.assert(mu >= 0.0 and std.math.isFinite(mu));
            var self = Self{
                .weights = weights,
                .history = history[0 .. 2 * weights.len],
                .mu = mu,
                .eps = @floatCast(NLMS_DEFAULT_EPS),
                .leakage = 0.0,
                .mode = mode,
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            const z: SampleT = if (comptime is_c) SampleT.zero() else 0;
            @memset(self.weights, z);
            @memset(self.history, z);
            self.pos = 0;
        }

        /// Update one sample given input `x` and desired target `desired`.
        /// Returns `{ output, err }` where `err = desired - output`.
        pub fn step(self: *Self, x: SampleT, desired: SampleT) struct { output: SampleT, err: SampleT } {
            const n = self.weights.len;
            self.history[self.pos] = x;
            self.history[self.pos + n] = x;
            const win = self.history[self.pos + 1 .. self.pos + 1 + n];
            self.pos += 1;
            if (self.pos == n) self.pos = 0;

            const y: SampleT = if (comptime is_c)
                vec.complexDot(T, win, self.weights)
            else
                vec.dot(T, win, self.weights);
            const e: SampleT = if (comptime is_c) desired.sub(y) else desired - y;

            var step_gain = self.mu;
            if (self.mode == .nlms) {
                const power: T = @floatCast(if (comptime is_c) vec.complexEnergy(T, win) else vec.sumSqWide(T, f64, win));
                step_gain = self.mu / (power + self.eps);
            }
            const leak_factor: T = @as(T, 1.0) - self.mu * self.leakage;

            if (comptime is_c) {
                const e_scaled = e.scale(step_gain);
                for (self.weights, win) |*w, xv| {
                    w.* = w.*.scale(leak_factor).add(e_scaled.mulConj(xv));
                }
            } else {
                const e_scaled = e * step_gain;
                for (self.weights, win) |*w, xv| {
                    w.* = @mulAdd(T, e_scaled, xv, w.* * leak_factor);
                }
            }
            return .{ .output = y, .err = e };
        }
    };
}

test "demod: FM disc, PLL, Costas, AGC, CFO Moose/Kay, QPSK LLR, EVM, MMSE eq, NLMS" {
    const alloc = std.testing.allocator;

    // 1. FM discriminator recovers constant tone frequency
    var fmd = FmDiscriminator(f32).init(1000.0 / std.math.tau);
    var fm_y: f32 = 0;
    for (0..32) |i| {
        const z = types.Cf32.cis(@as(f32, @floatCast(std.math.tau * 120.0 / 1000.0 * @as(f64, @floatFromInt(i)))));
        fm_y = fmd.step(z);
    }
    try std.testing.expectApproxEqAbs(@as(f32, 120.0), fm_y, 1e-2);

    // 2. PLL locks onto constant frequency offset carrier
    var pll = Pll(f32).init(0.08, CRITICAL_DAMPING, -1.0, 1.0);
    var last = types.Cf32.zero();
    for (0..400) |i| {
        const z = types.Cf32.cis(@as(f32, @floatCast(0.05 * @as(f64, @floatFromInt(i)) + 0.7)));
        last = pll.step(z);
    }
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), last.phase(), 1e-2);

    // 3. Costas loop locks onto rotated BPSK stream
    var costas = CostasLoop(f32).init(.bpsk, 0.05, CRITICAL_DAMPING, 0.5);
    var clast = types.Cf32.zero();
    for (0..500) |i| {
        const sym: f32 = if ((i % 3) == 0) 1.0 else -1.0;
        const rot = types.Cf32.cis(0.4);
        clast = costas.step(rot.scale(sym));
    }
    try std.testing.expect(@abs(clast.im) < 0.05);

    // 4. AGC drives quiet signal to unit amplitude
    var agc = Agc(types.Cf32).init(0.05, 1.0, 100.0);
    var agc_out = types.Cf32.zero();
    for (0..400) |_| agc_out = agc.step(types.Cf32.init(0.05, 0.0));
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), agc_out.mag(), 0.02);

    // 5. CFO Moose (unambiguous range ±fs/(2*L) = ±31.25 Hz) & Kay estimators
    var burst: [64]types.Cf32 = undefined;
    for (0..64) |i| {
        const base = types.Cf32.init(if ((i % 16) < 8) 1.0 else -1.0, 0.0);
        const cfo = types.Cf32.cis(@as(f32, @floatCast(std.math.tau * 22.5 / 1000.0 * @as(f64, @floatFromInt(i)))));
        burst[i] = base.mul(cfo);
    }
    const moose = estimateCfoMoose(f32, &burst, 16, 1000.0);
    try std.testing.expectApproxEqAbs(@as(f64, 22.5), moose, 1e-2);

    var pure_tone: [64]types.Cf32 = undefined;
    for (0..64) |i| pure_tone[i] = types.Cf32.cis(@as(f32, @floatCast(std.math.tau * 75.0 / 1000.0 * @as(f64, @floatFromInt(i)))));
    try std.testing.expectApproxEqAbs(@as(f64, 75.0), estimateCfoKay(f32, &pure_tone, 1000.0), 1e-2);

    // 6. NLMS adaptive FIR identifies unknown 3-tap channel accurately
    const true_h = [_]f32{ 0.5, -0.3, 0.2 };
    var w: [3]f32 = undefined;
    var h: [6]f32 = undefined;
    var nlms = AdaptiveFir(f32).init(&w, &h, 0.5, .nlms);
    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();
    var x0: f32 = 0;
    var x1: f32 = 0;
    var x2: f32 = 0;
    var last_err: f32 = 1.0;
    for (0..300) |_| {
        x2 = x1;
        x1 = x0;
        x0 = rand.float(f32) * 2.0 - 1.0;
        const d = true_h[0] * x0 + true_h[1] * x1 + true_h[2] * x2;
        last_err = nlms.step(x0, d).err;
    }
    try std.testing.expect(@abs(last_err) < 1e-4);

    // 7. Analytic signal via FFT maps cos(wt) -> exp(j*wt)
    var plan = try fft.FftPlan(f32).init(alloc, 32);
    defer plan.deinit(alloc);
    var real_cos: [32]f32 = undefined;
    for (0..32) |i| real_cos[i] = @cos(std.math.tau * 3.0 / 32.0 * @as(f32, @floatFromInt(i)));
    var analytic: [32]types.Cf32 = undefined;
    var scr: [64]types.Cf32 = undefined;
    analyticSignalFft(f32, &plan, &analytic, &real_cos, &scr);
    for (0..32) |i| {
        const exp_sin = @sin(std.math.tau * 3.0 / 32.0 * @as(f32, @floatFromInt(i)));
        try std.testing.expectApproxEqAbs(real_cos[i], analytic[i].re, 1e-5);
        try std.testing.expectApproxEqAbs(exp_sin, analytic[i].im, 1e-5);
    }
}

test "demod: TimingRecovery chunk invariance, BPSK LLR scaling, wide/zero-ref EVM, scaled one-tap equalization" {
    // 1. TimingRecovery chunk invariance across 1-sample, prime-chunk, and batch for all 3 TEDs
    var ramp: [32]types.Cf64 = undefined;
    for (&ramp, 0..) |*x, i| {
        x.* = types.Cf64.init(
            @as(f64, @floatFromInt(i)) * 0.1 + 0.05 * @sin(@as(f64, @floatFromInt(i)) * 0.4),
            0.03 * @cos(@as(f64, @floatFromInt(i)) * 0.3),
        );
    }
    const teds = [_]TimingTedKind{ .gardner, .mueller_muller, .early_late };
    const chunk_sizes = [_]usize{ 1, 2, 3, 4, 5, 7, 11 };
    for (teds) |ted| {
        var batch = TimingRecovery(f64).init(ted, 2.0, 0.5, 0.02, 0.25);
        var yb: [10]types.Cf64 = undefined;
        const bc = batch.process(&yb, &ramp);
        try std.testing.expectEqual(@as(usize, 10), bc.produced);

        for (chunk_sizes) |chunk| {
            var stream = TimingRecovery(f64).init(ted, 2.0, 0.5, 0.02, 0.25);
            var ys: [10]types.Cf64 = undefined;
            var ci: usize = 0;
            var co: usize = 0;
            while (co < bc.produced and ci < ramp.len) {
                const end = @min(ramp.len, ci + chunk);
                const dst_end = @min(bc.produced, co + 2);
                const sc = stream.process(ys[co..dst_end], ramp[ci..end]);
                try std.testing.expect(sc.consumed > 0 or sc.produced > 0);
                ci += sc.consumed;
                co += sc.produced;
            }
            try std.testing.expectEqual(bc.produced, co);
            for (0..co) |i| {
                try std.testing.expectApproxEqAbs(yb[i].re, ys[i].re, 1e-14);
                try std.testing.expectApproxEqAbs(yb[i].im, ys[i].im, 1e-14);
            }
            try std.testing.expectApproxEqAbs(batch.omega, stream.omega, 1e-14);
            try std.testing.expectApproxEqAbs(batch.mu, stream.mu, 1e-14);
            try std.testing.expectEqual(batch.sym_idx, stream.sym_idx);
        }
    }

    // 2. llrBpsk matches llrConstellation under complex noise variance E[|w|^2]
    const bpsk = [_]types.Cf64{ types.Cf64.init(-1.0, 0.0), types.Cf64.init(1.0, 0.0) };
    const zb = types.Cf64.init(0.25, -0.1);
    const direct_llr = llrBpsk(f64, zb, 0.8);
    var generic_llr: [1]f64 = undefined;
    llrConstellation(f64, &generic_llr, zb, &bpsk, 1, 0.8);
    try std.testing.expectApproxEqAbs(generic_llr[0], direct_llr, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), llrBpsk(f64, types.Cf64.init(0.25, 0.0), 1.0), 1e-12);

    // 3. EVM wide/scaled f32 & f64 and zero-reference semantics
    const rx_big = [_]types.Cf32{types.Cf32.init(2e20, 0.0)};
    const ref_big = [_]types.Cf32{types.Cf32.init(1e20, 0.0)};
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), evmRms(f32, &rx_big, &ref_big), 1e-6);

    const rx_nonzero = [_]types.Cf64{types.Cf64.init(3.0, 4.0)};
    const ref_zero = [_]types.Cf64{types.Cf64.zero()};
    try std.testing.expect(std.math.isPositiveInf(evmRms(f64, &rx_nonzero, &ref_zero)));
    try std.testing.expect(std.math.isPositiveInf(evmPercent(f64, &rx_nonzero, &ref_zero)));
    try std.testing.expect(std.math.isPositiveInf(evmDb(f64, &rx_nonzero, &ref_zero)));
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), evmRms(f64, &ref_zero, &ref_zero), 1e-15);

    // 4. Scaled one-tap equalization avoids f32 and f64 intermediate overflow
    var eq32: [1]types.Cf32 = undefined;
    equalizeOneTap(f32, &eq32, &ref_big, &ref_big, 0.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), eq32[0].re, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), eq32[0].im, 1e-6);

    const h64 = [_]types.Cf64{types.Cf64.init(0.0, 1e200)};
    const r64 = [_]types.Cf64{types.Cf64.init(1e200, 2e200)};
    var eq64: [1]types.Cf64 = undefined;
    equalizeOneTap(f64, &eq64, &r64, &h64, 0.0);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), eq64[0].re, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -1.0), eq64[0].im, 1e-12);

    // 5. Small/subnormal channels in equalizeOneTap (ZF & MMSE) and NaN propagation
    const rx_one = [_]types.Cf64{types.Cf64.init(1.0, 0.0)};
    const h_tiny = [_]types.Cf64{types.Cf64.init(1e-16, 0.0)};
    equalizeOneTap(f64, &eq64, &rx_one, &h_tiny, 0.0);
    try std.testing.expectApproxEqRel(@as(f64, 1e16), eq64[0].re, 1e-12);
    try std.testing.expectEqual(@as(f64, 0.0), eq64[0].im);

    equalizeOneTap(f64, &eq64, &h_tiny, &h_tiny, 0.0);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), eq64[0].re, 1e-12);

    equalizeOneTap(f64, &eq64, &rx_one, &h_tiny, 1e-40);
    try std.testing.expectApproxEqRel(@as(f64, 1e16 / (1.0 + 1e-8)), eq64[0].re, 1e-12);

    const h_sub = [_]types.Cf64{types.Cf64.init(std.math.floatTrueMin(f64), 0.0)};
    equalizeOneTap(f64, &eq64, &h_sub, &h_sub, 0.0);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), eq64[0].re, 1e-12);
    try std.testing.expectEqual(@as(f64, 0.0), eq64[0].im);

    const h_nan = [_]types.Cf64{types.Cf64.init(std.math.nan(f64), 0.0)};
    equalizeOneTap(f64, &eq64, &rx_one, &h_nan, 0.0);
    try std.testing.expect(std.math.isNan(eq64[0].re) and std.math.isNan(eq64[0].im));

    // 6. Extreme finite LLRs (llrBpsk & llrConstellation) avoid overflow and inf - inf NaN
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), llrBpsk(f32, types.Cf32.init(3e38, 0.0), 3e38), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), llrBpsk(f32, types.Cf32.init(1e38, 0.0), 1e38), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), llrBpsk(f64, types.Cf64.init(1e308, 0.0), 1e308), 1e-12);
    llrConstellation(f64, &generic_llr, types.Cf64.init(1e200, 0.0), &bpsk, 1, 1e200);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), generic_llr[0], 1e-12);
    llrConstellation(f64, &generic_llr, types.Cf64.init(1e308, 0.0), &bpsk, 1, 1e308);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), generic_llr[0], 1e-12);

    // 7. EVM subnormal scaling, huge representable ratios, and NaN propagation
    const rx_sub2 = [_]types.Cf64{types.Cf64.init(2e-310, 0.0)};
    const ref_sub1 = [_]types.Cf64{types.Cf64.init(1e-310, 0.0)};
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), evmRms(f64, &rx_sub2, &ref_sub1), 1e-12);

    const rx_subc = [_]types.Cf64{types.Cf64.init(1e-310, 1e-310)};
    try std.testing.expectEqual(@as(f64, 0.0), evmRms(f64, &rx_subc, &rx_subc));

    const rx_155 = [_]types.Cf64{types.Cf64.init(1e155, 0.0)};
    const rx_300 = [_]types.Cf64{types.Cf64.init(1e300, 0.0)};
    try std.testing.expectApproxEqRel(@as(f64, 1e155), evmRms(f64, &rx_155, &rx_one), 1e-12);
    try std.testing.expectApproxEqRel(@as(f64, 1e300), evmRms(f64, &rx_300, &rx_one), 1e-12);

    const rx_nan = [_]types.Cf64{types.Cf64.init(std.math.nan(f64), 0.0)};
    try std.testing.expect(std.math.isNan(evmRms(f64, &rx_nan, &ref_zero)));
    const rx_mix = [_]types.Cf64{ types.Cf64.init(2e200, 0.0), types.Cf64.zero() };
    const ref_nan = [_]types.Cf64{ types.Cf64.init(1e200, 0.0), types.Cf64.init(std.math.nan(f64), 0.0) };
    try std.testing.expect(std.math.isNan(evmRms(f64, &rx_mix, &ref_nan)));
    const ref_inf = [_]types.Cf64{ types.Cf64.init(1e200, 0.0), types.Cf64.init(std.math.inf(f64), 0.0) };
    try std.testing.expect(std.math.isNan(evmRms(f64, &rx_mix, &ref_inf)));
}
