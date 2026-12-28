//! Oscillators, Mixers, Frequency Translation, and Chirp Synthesis (`libexact.dsp.osc`).
//!
//! Freestanding, zero-allocation streaming oscillators with persistent state,
//! arbitrary starting sample offsets, deterministic `reset()`, and phase-continuous
//! frequency updates:
//! - `PhaseAccumulator`
//! - `Nco` (Numerically Controlled Oscillator)
//! - `Dds` (Direct Digital Synthesizer with LUT + linear interpolation)
//! - `RecursiveOsc` (Self-renormalizing complex phasor oscillator)
//! - `FrequencyTranslator` / `FrequencyOffsetCorrector` / `derotate`
//! - `LinearChirp` (Quadratic-phase chirp generation, multiplication, and dechirping)
//!
//! Example:
//! ```zig
//! const osc = libexact.dsp.osc;
//! var nco = osc.Nco(f64).init(125.0, 1000.0, 0.25, 0);
//! var tone: [64]libexact.dsp.Cf64 = undefined;
//! nco.generateComplex(&tone);
//!
//! var cfo = osc.FrequencyOffsetCorrector(f64).init(125.0, 1000.0, 0.25, 0);
//! var baseband: [64]libexact.dsp.Cf64 = undefined;
//! cfo.process(&baseband, &tone);
//! try std.testing.expectApproxEqAbs(@as(f64, 1.0), baseband[63].re, 1e-10);
//! try std.testing.expectApproxEqAbs(@as(f64, 0.0), baseband[63].im, 1e-10);
//! ```

const std = @import("std");
const types = @import("types.zig");
const dmath = @import("math.zig");

const Complex = types.Complex;

/// Full-scale 32-bit DDS phase accumulator scale (`2^32`), converting normalized
/// phase or frequency turns in `[0, 1)` into unsigned 32-bit tuning/phase words.
pub const DDS_PHASE_SCALE: f64 = @floatFromInt(@as(u64, 1) << 32);

/// Block tile length (in samples) between exact trigonometric phase resynchronizations
/// in `Nco.generateComplex` and `Nco.mix`, bounding cumulative floating-point amplitude
/// and phase drift in the phasor recurrence `z[k+1] = z[k] * exp(j * omega)`.
pub const NCO_RESYNC_TILE_LEN: usize = 64;

/// Default sample interval between Newton-Raphson unit-circle renormalizations
/// (`z *= (3 - |z|^2) / 2`) in `RecursiveOsc`.
pub const RECURSIVE_OSC_DEFAULT_RENORM_INTERVAL: u32 = 256;

comptime {
    std.debug.assert(DDS_PHASE_SCALE == 4294967296.0);
    std.debug.assert(NCO_RESYNC_TILE_LEN > 0);
    std.debug.assert(RECURSIVE_OSC_DEFAULT_RENORM_INTERVAL > 0);
}

// =============================================================================
// Exact IEEE-754 Modular Turn Arithmetic (Arbitrary u64 / u128 Offsets)
// =============================================================================

/// Compute `(n * frac * 2^extra_exp) mod 1` reduced to signed turns in `[-0.5, 0.5]`
/// using exact binary significand decomposition of `frac: f64` (`frac = ±mant * 2^exp`)
/// and exact 192-bit integer modular reduction modulo `2^k` before converting back to `f64`.
///
/// Preserves full 53-bit phase accuracy for arbitrary `u64` sample offsets (including
/// values beyond `2^53` and up to `maxInt(u64)`) as well as `u128` squared chirp indices.
fn mulU128FracMod1Signed(n: u128, frac: f64, extra_exp: i32) f64 {
    std.debug.assert(std.math.isFinite(frac));
    if (n == 0 or frac == 0.0) return 0.0;

    const bits: u64 = @bitCast(frac);
    const neg: bool = (bits >> 63) != 0;
    const exp_raw: u11 = @truncate(bits >> 52);
    const frac_bits: u52 = @truncate(bits);

    const mant: u64 = if (exp_raw == 0)
        frac_bits
    else
        (@as(u64, 1) << 52) | frac_bits;
    const exp: i32 = (if (exp_raw == 0)
        @as(i32, -1074)
    else
        @as(i32, exp_raw) - 1075) + extra_exp;

    // Non-negative binary exponent means `n * mant * 2^exp` is an exact integer (0 turns mod 1).
    if (exp >= 0) return 0.0;

    const k: u32 = @intCast(-exp);
    // Exact 192-bit product `n * mant` (`n < 2^128`, `mant < 2^53` => product < 2^181 < 2^192).
    const n_lo: u64 = @truncate(n);
    const n_hi: u64 = @truncate(n >> 64);
    const p0: u128 = @as(u128, n_lo) * @as(u128, mant);
    const p1: u128 = @as(u128, n_hi) * @as(u128, mant) + (p0 >> 64);
    var r0: u64 = @truncate(p0);
    var r1: u64 = @truncate(p1);
    var r2: u64 = @truncate(p1 >> 64);

    // Reduce modulo `2^k` by masking bits at or above `k`.
    if (k < 64) {
        r0 &= (@as(u64, 1) << @intCast(k)) - 1;
        r1 = 0;
        r2 = 0;
    } else if (k == 64) {
        r1 = 0;
        r2 = 0;
    } else if (k < 128) {
        r1 &= (@as(u64, 1) << @intCast(k - 64)) - 1;
        r2 = 0;
    } else if (k == 128) {
        r2 = 0;
    } else if (k < 192) {
        r2 &= (@as(u64, 1) << @intCast(k - 128)) - 1;
    }

    if (r0 == 0 and r1 == 0 and r2 == 0) return 0.0;

    // Reduce unsigned remainder in `[0, 2^k)` to signed remainder in `[-2^(k-1), 2^(k-1))`
    // in exact integer arithmetic before converting to `f64` so residuals near 1 turn
    // keep full 53-bit precision instead of rounding toward 1.0.
    var is_neg = neg;
    const is_ge_half: bool = if (k <= 64)
        ((r0 >> @intCast(k - 1)) & 1) != 0
    else if (k <= 128)
        ((r1 >> @intCast(k - 65)) & 1) != 0
    else if (k <= 192)
        ((r2 >> @intCast(k - 129)) & 1) != 0
    else
        false;

    if (is_ge_half) {
        const c0 = @addWithOverflow(~r0, @as(u64, 1));
        r0 = c0[0];
        const c1 = @addWithOverflow(~r1, @as(u64, c0[1]));
        r1 = c1[0];
        r2 = (~r2) +% @as(u64, c1[1]);
        if (k < 64) {
            r0 &= (@as(u64, 1) << @intCast(k)) - 1;
            r1 = 0;
            r2 = 0;
        } else if (k == 64) {
            r1 = 0;
            r2 = 0;
        } else if (k < 128) {
            r1 &= (@as(u64, 1) << @intCast(k - 64)) - 1;
            r2 = 0;
        } else if (k == 128) {
            r2 = 0;
        } else if (k < 192) {
            r2 &= (@as(u64, 1) << @intCast(k - 128)) - 1;
        }
        is_neg = !is_neg;
    }

    const val: f64 = if (r2 != 0) blk: {
        const hi128: u128 = (@as(u128, r2) << 64) | @as(u128, r1);
        break :blk std.math.scalbn(@as(f64, @floatFromInt(hi128)), 64 - @as(i32, @intCast(k)));
    } else blk: {
        const lo128: u128 = (@as(u128, r1) << 64) | @as(u128, r0);
        break :blk std.math.scalbn(@as(f64, @floatFromInt(lo128)), -@as(i32, @intCast(k)));
    };
    return if (is_neg) -val else val;
}

/// Exact modular product `(n * frac) mod 1` in `[-0.5, 0.5]` for any `u64` offset `n`.
fn mulU64FracMod1(n: u64, frac: f64) f64 {
    return mulU128FracMod1Signed(@as(u128, n), frac, 0);
}

/// Reduce a finite normalized frequency (cycles/sample) modulo `1.0` into `[-0.5, 0.5)`
/// with zero rounding loss (exact by Sterbenz's lemma for `|f| >= 0.5`, identity for `|f| < 0.5`),
/// preventing `tau * freq_norm` from losing integer-cycle periodicity at large frequencies.
inline fn wrapFreqNorm(freq_norm: f64) f64 {
    var f = freq_norm - @round(freq_norm);
    if (f >= 0.5) f -= 1.0;
    return f;
}

// =============================================================================
// Phase Accumulator & NCO
// =============================================================================

/// Double-precision wrapping phase accumulator supporting arbitrary `u64` sample offsets
/// (via exact binary-significand modular turn reduction) and phase-continuous frequency changes.
pub const PhaseAccumulator = struct {
    /// Current phase in radians wrapped to `[-pi, pi]`.
    phase: f64 = 0.0,
    /// Phase increment per sample (`2*pi * (freq_norm mod 1)` in `[-pi, pi)`).
    omega: f64 = 0.0,
    /// Normalized frequency in cycles per sample (`freq_hz / sample_rate_hz`).
    freq_norm: f64 = 0.0,
    /// Monotonic sample counter (supports arbitrary starting sample offsets across all `u64`).
    sample_index: u64 = 0,

    pub fn init(freq_hz: f64, sample_rate_hz: f64, initial_phase: f64, start_offset: u64) PhaseAccumulator {
        std.debug.assert(sample_rate_hz > 0.0 and std.math.isFinite(sample_rate_hz));
        std.debug.assert(std.math.isFinite(freq_hz) and std.math.isFinite(initial_phase));
        const freq_norm = freq_hz / sample_rate_hz;
        const omega = std.math.tau * wrapFreqNorm(freq_norm);
        const turns = mulU64FracMod1(start_offset, freq_norm);
        const p0 = dmath.wrapPhaseScalar(f64, initial_phase + std.math.tau * turns);
        return .{
            .phase = p0,
            .omega = omega,
            .freq_norm = freq_norm,
            .sample_index = start_offset,
        };
    }

    pub fn initNormalized(norm_freq_cycles_per_sample: f64, initial_phase: f64, start_offset: u64) PhaseAccumulator {
        std.debug.assert(std.math.isFinite(norm_freq_cycles_per_sample) and std.math.isFinite(initial_phase));
        const omega = std.math.tau * wrapFreqNorm(norm_freq_cycles_per_sample);
        const turns = mulU64FracMod1(start_offset, norm_freq_cycles_per_sample);
        const p0 = dmath.wrapPhaseScalar(f64, initial_phase + std.math.tau * turns);
        return .{
            .phase = p0,
            .omega = omega,
            .freq_norm = norm_freq_cycles_per_sample,
            .sample_index = start_offset,
        };
    }

    pub fn reset(self: *PhaseAccumulator, initial_phase: f64, start_offset: u64) void {
        std.debug.assert(std.math.isFinite(initial_phase));
        const turns = mulU64FracMod1(start_offset, self.freq_norm);
        self.phase = dmath.wrapPhaseScalar(f64, initial_phase + std.math.tau * turns);
        self.sample_index = start_offset;
    }

    /// Update oscillator frequency without introducing a phase discontinuity.
    pub fn setFrequency(self: *PhaseAccumulator, freq_hz: f64, sample_rate_hz: f64) void {
        std.debug.assert(sample_rate_hz > 0.0 and std.math.isFinite(sample_rate_hz));
        std.debug.assert(std.math.isFinite(freq_hz));
        self.freq_norm = freq_hz / sample_rate_hz;
        self.omega = std.math.tau * wrapFreqNorm(self.freq_norm);
    }

    pub fn setNormalizedFrequency(self: *PhaseAccumulator, norm_freq: f64) void {
        std.debug.assert(std.math.isFinite(norm_freq));
        self.freq_norm = norm_freq;
        self.omega = std.math.tau * wrapFreqNorm(norm_freq);
    }

    pub fn setPhase(self: *PhaseAccumulator, phase_rad: f64) void {
        std.debug.assert(std.math.isFinite(phase_rad));
        self.phase = dmath.wrapPhaseScalar(f64, phase_rad);
    }

    /// Jump to an arbitrary `u64` sample offset `new_offset`, advancing phase continuously
    /// by `(new_offset - sample_index) * freq_norm` turns using exact modular arithmetic.
    pub fn setSampleOffset(self: *PhaseAccumulator, new_offset: u64) void {
        const turns_delta: f64 = if (new_offset >= self.sample_index)
            mulU64FracMod1(new_offset - self.sample_index, self.freq_norm)
        else
            -mulU64FracMod1(self.sample_index - new_offset, self.freq_norm);
        self.phase = dmath.wrapPhaseScalar(f64, self.phase + std.math.tau * turns_delta);
        self.sample_index = new_offset;
    }

    /// Return current phase and advance accumulator by 1 sample.
    pub inline fn next(self: *PhaseAccumulator) f64 {
        const p = self.phase;
        self.phase = dmath.wrapPhaseScalar(f64, self.phase + self.omega);
        self.sample_index +%= 1;
        return p;
    }
};

/// Numerically Controlled Oscillator (NCO) generating complex exponentials, real
/// cosines/sines, and performing streaming frequency mixing.
pub fn Nco(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        acc: PhaseAccumulator,

        pub fn init(freq_hz: f64, sample_rate_hz: f64, initial_phase: f64, start_offset: u64) Self {
            return .{ .acc = PhaseAccumulator.init(freq_hz, sample_rate_hz, initial_phase, start_offset) };
        }

        pub fn initNormalized(norm_freq: f64, initial_phase: f64, start_offset: u64) Self {
            return .{ .acc = PhaseAccumulator.initNormalized(norm_freq, initial_phase, start_offset) };
        }

        pub fn reset(self: *Self, initial_phase: f64, start_offset: u64) void {
            self.acc.reset(initial_phase, start_offset);
        }

        pub fn setFrequency(self: *Self, freq_hz: f64, sample_rate_hz: f64) void {
            self.acc.setFrequency(freq_hz, sample_rate_hz);
        }

        pub fn setNormalizedFrequency(self: *Self, norm_freq: f64) void {
            self.acc.setNormalizedFrequency(norm_freq);
        }

        pub fn setSampleOffset(self: *Self, offset: u64) void {
            self.acc.setSampleOffset(offset);
        }

        pub inline fn stepComplex(self: *Self) C {
            const p = self.acc.next();
            return C.init(@floatCast(@cos(p)), @floatCast(@sin(p)));
        }

        pub inline fn stepCos(self: *Self) T {
            return @floatCast(@cos(self.acc.next()));
        }

        pub inline fn stepSin(self: *Self) T {
            return @floatCast(@sin(self.acc.next()));
        }

        /// Generate a block of complex exponentials `exp(j * (phase + k * omega))`.
        pub fn generateComplex(self: *Self, dst: []C) void {
            if (dst.len == 0) return;
            // Use block-renormalized phasor recurrence for fast SIMD-friendly generation
            // while keeping phase synced to `self.acc` at every `NCO_RESYNC_TILE_LEN` boundary.
            const step_re: f64 = @cos(self.acc.omega);
            const step_im: f64 = @sin(self.acc.omega);
            var off: usize = 0;
            while (off < dst.len) {
                const chunk = @min(NCO_RESYNC_TILE_LEN, dst.len - off);
                var zr: f64 = @cos(self.acc.phase);
                var zi: f64 = @sin(self.acc.phase);
                for (0..chunk) |k| {
                    dst[off + k] = C.init(@floatCast(zr), @floatCast(zi));
                    const nr = zr * step_re - zi * step_im;
                    const ni = zr * step_im + zi * step_re;
                    zr = nr;
                    zi = ni;
                }
                const chunk_turns = mulU64FracMod1(@intCast(chunk), self.acc.freq_norm);
                self.acc.phase = dmath.wrapPhaseScalar(f64, self.acc.phase + std.math.tau * chunk_turns);
                self.acc.sample_index +%= chunk;
                off += chunk;
            }
        }

        /// Generate real cosine wave.
        pub fn generateCos(self: *Self, dst: []T) void {
            for (dst) |*d| d.* = self.stepCos();
        }

        /// Generate real sine wave.
        pub fn generateSin(self: *Self, dst: []T) void {
            for (dst) |*d| d.* = self.stepSin();
        }

        /// Mix complex signal `dst[k] = src[k] * exp(j * phase[k])` (in-place safe).
        pub fn mix(self: *Self, dst: []C, src: []const C) void {
            std.debug.assert(dst.len == src.len);
            const step_re: f64 = @cos(self.acc.omega);
            const step_im: f64 = @sin(self.acc.omega);
            var off: usize = 0;
            while (off < dst.len) {
                const chunk = @min(NCO_RESYNC_TILE_LEN, dst.len - off);
                var zr: f64 = @cos(self.acc.phase);
                var zi: f64 = @sin(self.acc.phase);
                for (0..chunk) |k| {
                    const w = C.init(@floatCast(zr), @floatCast(zi));
                    dst[off + k] = src[off + k].mul(w);
                    const nr = zr * step_re - zi * step_im;
                    const ni = zr * step_im + zi * step_re;
                    zr = nr;
                    zi = ni;
                }
                const chunk_turns = mulU64FracMod1(@intCast(chunk), self.acc.freq_norm);
                self.acc.phase = dmath.wrapPhaseScalar(f64, self.acc.phase + std.math.tau * chunk_turns);
                self.acc.sample_index +%= chunk;
                off += chunk;
            }
        }

        /// Mix real signal into complex IQ (`dst[k] = src[k] * exp(j * phase[k])`).
        pub fn mixRealToComplex(self: *Self, dst: []C, src: []const T) void {
            std.debug.assert(dst.len == src.len);
            for (dst, src) |*d, s| d.* = self.stepComplex().scale(s);
        }

        pub fn mixInPlace(self: *Self, data: []C) void {
            self.mix(data, data);
        }
    };
}

// =============================================================================
// Direct Digital Synthesizer (DDS with Power-of-2 LUT & Linear Interpolation)
// =============================================================================

/// Direct Digital Synthesizer (DDS) using a 32-bit fixed-point phase accumulator
/// and linear interpolation over a caller-provided power-of-2 cosine/sine LUT.
///
/// Example:
/// ```zig
/// const Dds32 = libexact.dsp.osc.Dds(f32);
/// var lut: [256]libexact.dsp.Cf32 = undefined;
/// Dds32.fillLut(&lut);
/// var dds = Dds32.init(&lut, 0.25, 0.0);
/// const z0 = dds.stepComplex();
/// const z1 = dds.stepComplex();
/// try std.testing.expectApproxEqAbs(@as(f32, 1.0), z0.re, 1e-4);
/// try std.testing.expectApproxEqAbs(@as(f32, 1.0), z1.im, 1e-4);
/// ```
pub fn Dds(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        /// Full-period complex LUT (`lut.len` must be power of two >= 16).
        lut: []const C,
        lut_shift: u5,
        lut_mask: u32,
        phase_acc: u32 = 0,
        tuning_word: u32 = 0,

        /// Populate `lut` with `exp(j * 2*pi*k / lut.len)`.
        pub fn fillLut(lut: []C) void {
            std.debug.assert(lut.len >= 16 and std.math.isPowerOfTwo(lut.len));
            for (0..lut.len) |k| {
                const ang = std.math.tau * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(lut.len));
                lut[k] = C.init(@floatCast(@cos(ang)), @floatCast(@sin(ang)));
            }
        }

        pub fn init(lut: []const C, norm_freq: f64, initial_phase_rad: f64) Self {
            std.debug.assert(lut.len >= 16 and std.math.isPowerOfTwo(lut.len));
            std.debug.assert(std.math.isFinite(norm_freq) and std.math.isFinite(initial_phase_rad));
            const log2_usize = std.math.log2_int(usize, lut.len);
            std.debug.assert(log2_usize >= 4 and log2_usize <= 31);
            const log2_n: u5 = @intCast(log2_usize);
            var self = Self{
                .lut = lut,
                .lut_shift = @intCast(32 - @as(u6, log2_n)),
                .lut_mask = @intCast(lut.len - 1),
            };
            self.setNormalizedFrequency(norm_freq);
            self.setPhase(initial_phase_rad);
            return self;
        }

        pub fn reset(self: *Self, initial_phase_rad: f64) void {
            self.setPhase(initial_phase_rad);
        }

        pub fn setNormalizedFrequency(self: *Self, norm_freq: f64) void {
            std.debug.assert(std.math.isFinite(norm_freq));
            const wrapped = norm_freq - @floor(norm_freq);
            const rounded: u64 = std.math.lossyCast(u64, @round(wrapped * DDS_PHASE_SCALE));
            self.tuning_word = @truncate(rounded);
        }

        pub fn setFrequency(self: *Self, freq_hz: f64, sample_rate_hz: f64) void {
            std.debug.assert(sample_rate_hz > 0.0 and std.math.isFinite(sample_rate_hz));
            std.debug.assert(std.math.isFinite(freq_hz));
            self.setNormalizedFrequency(freq_hz / sample_rate_hz);
        }

        pub fn setPhase(self: *Self, phase_rad: f64) void {
            std.debug.assert(std.math.isFinite(phase_rad));
            const turns = dmath.wrapPhase2PiScalar(f64, phase_rad) / std.math.tau;
            const rounded: u64 = std.math.lossyCast(u64, @round(turns * DDS_PHASE_SCALE));
            self.phase_acc = @truncate(rounded);
        }

        pub inline fn stepComplex(self: *Self) C {
            const p = self.phase_acc;
            self.phase_acc +%= self.tuning_word;
            const idx0: usize = p >> self.lut_shift;
            const idx1: usize = (idx0 + 1) & self.lut_mask;
            const frac_mask: u32 = (@as(u32, 1) << self.lut_shift) - 1;
            const frac: T = @floatCast(@as(f64, @floatFromInt(p & frac_mask)) / @as(f64, @floatFromInt(@as(u64, 1) << self.lut_shift)));
            const a = self.lut[idx0];
            const b = self.lut[idx1];
            return C.init(std.math.lerp(a.re, b.re, frac), std.math.lerp(a.im, b.im, frac));
        }

        pub fn generateComplex(self: *Self, dst: []C) void {
            for (dst) |*d| d.* = self.stepComplex();
        }
    };
}

// =============================================================================
// Recursive Complex Oscillator (Self-Renormalizing Phasor Recurrence)
// =============================================================================

/// Ultra-low-cost recursive complex oscillator (`z[n+1] = z[n] * step`) with
/// periodic Newton amplitude renormalization `z *= (3 - |z|^2) / 2` so magnitude
/// stays unit-norm indefinitely with zero trig calls during steady state!
pub fn RecursiveOsc(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        state: C,
        rot: C,
        counter: u32 = 0,
        renorm_interval: u32 = RECURSIVE_OSC_DEFAULT_RENORM_INTERVAL,

        pub fn init(norm_freq: f64, initial_phase: f64) Self {
            std.debug.assert(std.math.isFinite(norm_freq) and std.math.isFinite(initial_phase));
            const p0 = dmath.wrapPhaseScalar(f64, initial_phase);
            const omega = std.math.tau * wrapFreqNorm(norm_freq);
            return .{
                .state = C.init(@floatCast(@cos(p0)), @floatCast(@sin(p0))),
                .rot = C.init(@floatCast(@cos(omega)), @floatCast(@sin(omega))),
            };
        }

        pub fn reset(self: *Self, initial_phase: f64) void {
            std.debug.assert(std.math.isFinite(initial_phase));
            const p0 = dmath.wrapPhaseScalar(f64, initial_phase);
            self.state = C.init(@floatCast(@cos(p0)), @floatCast(@sin(p0)));
            self.counter = 0;
        }

        pub fn setNormalizedFrequency(self: *Self, norm_freq: f64) void {
            std.debug.assert(std.math.isFinite(norm_freq));
            const omega = std.math.tau * wrapFreqNorm(norm_freq);
            self.rot = C.init(@floatCast(@cos(omega)), @floatCast(@sin(omega)));
        }

        pub inline fn step(self: *Self) C {
            std.debug.assert(self.renorm_interval > 0);
            const out = self.state;
            self.state = self.state.mul(self.rot);
            self.counter += 1;
            if (self.counter >= self.renorm_interval) {
                self.counter = 0;
                const m2 = self.state.magSq();
                const gain: T = (@as(T, 3.0) - m2) * 0.5;
                self.state = self.state.scale(gain);
            }
            return out;
        }

        pub fn generate(self: *Self, dst: []C) void {
            for (dst) |*d| d.* = self.step();
        }
    };
}

// =============================================================================
// Frequency Translation, Complex Derotation & Frequency-Offset Correction
// =============================================================================

/// Streaming frequency translator shifting baseband IQ by `shift_hz` at `sample_rate_hz`.
pub fn FrequencyTranslator(comptime T: type) type {
    return struct {
        const Self = @This();
        nco: Nco(T),

        pub fn init(shift_hz: f64, sample_rate_hz: f64, initial_phase: f64, start_offset: u64) Self {
            return .{ .nco = Nco(T).init(shift_hz, sample_rate_hz, initial_phase, start_offset) };
        }

        pub fn reset(self: *Self, initial_phase: f64, start_offset: u64) void {
            self.nco.reset(initial_phase, start_offset);
        }

        pub fn setShift(self: *Self, shift_hz: f64, sample_rate_hz: f64) void {
            self.nco.setFrequency(shift_hz, sample_rate_hz);
        }

        pub fn process(self: *Self, dst: []Complex(T), src: []const Complex(T)) void {
            self.nco.mix(dst, src);
        }
    };
}

/// Streaming Carrier Frequency Offset (CFO) corrector removing a positive frequency offset `cfo_hz`
/// by multiplying by `exp(-j * 2*pi * cfo_hz * t)`.
pub fn FrequencyOffsetCorrector(comptime T: type) type {
    return struct {
        const Self = @This();
        nco: Nco(T),

        pub fn init(cfo_hz: f64, sample_rate_hz: f64, initial_phase: f64, start_offset: u64) Self {
            return .{ .nco = Nco(T).init(-cfo_hz, sample_rate_hz, -initial_phase, start_offset) };
        }

        pub fn reset(self: *Self, initial_phase: f64, start_offset: u64) void {
            self.nco.reset(-initial_phase, start_offset);
        }

        pub fn setCfo(self: *Self, cfo_hz: f64, sample_rate_hz: f64) void {
            self.nco.setFrequency(-cfo_hz, sample_rate_hz);
        }

        pub fn setSampleOffset(self: *Self, offset: u64) void {
            self.nco.setSampleOffset(offset);
        }

        pub fn process(self: *Self, dst: []Complex(T), src: []const Complex(T)) void {
            self.nco.mix(dst, src);
        }
    };
}

/// Stateless complex derotation: `dst[n] = src[n] * exp(-j * (phase0 + (start_offset + n) * omega))`.
pub fn derotate(
    comptime T: type,
    dst: []Complex(T),
    src: []const Complex(T),
    omega_rad_per_sample: f64,
    phase0: f64,
    start_offset: u64,
) void {
    std.debug.assert(dst.len == src.len);
    std.debug.assert(std.math.isFinite(omega_rad_per_sample) and std.math.isFinite(phase0));
    var nco = Nco(T).initNormalized(-omega_rad_per_sample / std.math.tau, -phase0, start_offset);
    nco.mix(dst, src);
}

/// In-place complex derotation.
pub fn derotateInPlace(
    comptime T: type,
    data: []Complex(T),
    omega_rad_per_sample: f64,
    phase0: f64,
    start_offset: u64,
) void {
    derotate(T, data, data, omega_rad_per_sample, phase0, start_offset);
}

// =============================================================================
// Linear Chirp Generation, Chirp Multiplication & Dechirping
// =============================================================================

/// Streaming linear-FM chirp generator (`f(t) = f0 + chirp_rate * t`),
/// supporting persistent sample index and arbitrary starting sample offsets.
///
/// Example:
/// ```zig
/// const Chirp = libexact.dsp.osc.LinearChirp(f32);
/// var gen = Chirp.init(-100.0, 100.0, 32, 1000.0, 0.0, 0);
/// var rx = Chirp.init(-100.0, 100.0, 32, 1000.0, 0.0, 0);
/// var sig: [32]libexact.dsp.Cf32 = undefined;
/// var dc: [32]libexact.dsp.Cf32 = undefined;
/// gen.generate(&sig);
/// rx.dechirp(&dc, &sig);
/// try std.testing.expectApproxEqAbs(@as(f32, 1.0), dc[16].re, 1e-5);
/// try std.testing.expectApproxEqAbs(@as(f32, 0.0), dc[16].im, 1e-5);
/// ```
pub fn LinearChirp(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        /// Initial normalized frequency `f0 / fs` (cycles/sample).
        f0_norm: f64,
        /// Normalized chirp slope `df / dt / fs^2` (cycles/sample^2).
        slope_norm: f64,
        /// Initial phase in radians at sample index 0.
        phase0: f64,
        /// Current sample index.
        sample_index: u64,

        pub fn init(f0_hz: f64, f1_hz: f64, duration_samples: usize, sample_rate_hz: f64, phase0: f64, start_offset: u64) Self {
            std.debug.assert(sample_rate_hz > 0.0 and std.math.isFinite(sample_rate_hz));
            std.debug.assert(duration_samples > 0);
            std.debug.assert(std.math.isFinite(f0_hz) and std.math.isFinite(f1_hz) and std.math.isFinite(phase0));
            const n_f: f64 = @floatFromInt(duration_samples);
            return .{
                .f0_norm = f0_hz / sample_rate_hz,
                .slope_norm = (f1_hz - f0_hz) / (sample_rate_hz * n_f),
                .phase0 = phase0,
                .sample_index = start_offset,
            };
        }

        pub fn initNormalized(f0_norm: f64, slope_norm: f64, phase0: f64, start_offset: u64) Self {
            std.debug.assert(std.math.isFinite(f0_norm) and std.math.isFinite(slope_norm) and std.math.isFinite(phase0));
            return .{
                .f0_norm = f0_norm,
                .slope_norm = slope_norm,
                .phase0 = phase0,
                .sample_index = start_offset,
            };
        }

        pub fn reset(self: *Self, start_offset: u64) void {
            self.sample_index = start_offset;
        }

        pub inline fn phaseAt(self: *const Self, idx: u64) f64 {
            const idx_wide: u128 = idx;
            const lin_turns = mulU128FracMod1Signed(idx_wide, self.f0_norm, 0);
            const quad_turns = mulU128FracMod1Signed(idx_wide * idx_wide, self.slope_norm, -1);
            const sum_turns = lin_turns + quad_turns;
            const wrapped_turns = sum_turns - @round(sum_turns);
            return dmath.wrapPhaseScalar(f64, self.phase0 + std.math.tau * wrapped_turns);
        }

        pub inline fn step(self: *Self) C {
            const p = self.phaseAt(self.sample_index);
            self.sample_index +%= 1;
            return C.init(@floatCast(@cos(p)), @floatCast(@sin(p)));
        }

        /// Generate complex chirp samples `exp(j * phi[n])`.
        pub fn generate(self: *Self, dst: []C) void {
            for (dst) |*d| d.* = self.step();
        }

        /// Multiply complex signal by the chirp (`dst[n] = src[n] * chirp[n]`, in-place safe).
        pub fn multiply(self: *Self, dst: []C, src: []const C) void {
            std.debug.assert(dst.len == src.len);
            for (dst, src) |*d, s| d.* = s.mul(self.step());
        }

        /// Dechirp complex signal by multiplying with the conjugate chirp (`dst[n] = src[n] * conj(chirp[n])`).
        pub fn dechirp(self: *Self, dst: []C, src: []const C) void {
            std.debug.assert(dst.len == src.len);
            for (dst, src) |*d, s| d.* = s.mulConj(self.step());
        }
    };
}

test "osc: NCO, DDS, RecursiveOsc, FrequencyOffsetCorrector, LinearChirp dechirp" {
    // 1. NCO chunk continuity & starting sample offset equivalence
    var nco_full = Nco(f64).init(125.0, 1000.0, 0.3, 0);
    var full: [128]types.Cf64 = undefined;
    nco_full.generateComplex(&full);

    var nco_off = Nco(f64).init(125.0, 1000.0, 0.3, 37);
    var tail: [91]types.Cf64 = undefined;
    nco_off.generateComplex(&tail);
    for (0..91) |i| {
        try std.testing.expectApproxEqAbs(full[37 + i].re, tail[i].re, 1e-11);
        try std.testing.expectApproxEqAbs(full[37 + i].im, tail[i].im, 1e-11);
    }

    // 2. Frequency offset correction cancels tone back to constant DC
    var cfo = FrequencyOffsetCorrector(f64).init(125.0, 1000.0, 0.3, 0);
    var corrected: [128]types.Cf64 = undefined;
    cfo.process(&corrected, &full);
    for (corrected) |z| {
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), z.re, 1e-10);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), z.im, 1e-10);
    }

    // 3. DDS matches NCO within interpolation tolerance
    var lut: [1024]types.Cf32 = undefined;
    Dds(f32).fillLut(&lut);
    var dds = Dds(f32).init(&lut, 0.125, 0.0);
    var dds_out: [32]types.Cf32 = undefined;
    dds.generateComplex(&dds_out);
    for (0..32) |i| {
        const ang = std.math.tau * 0.125 * @as(f64, @floatFromInt(i));
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@cos(ang))), dds_out[i].re, 2e-4);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@sin(ang))), dds_out[i].im, 2e-4);
    }

    // 4. RecursiveOsc stays unit-magnitude after 10,000 steps
    var rosc = RecursiveOsc(f32).init(0.0731, 0.0);
    var z_last = types.Cf32.one();
    for (0..10_000) |_| z_last = rosc.step();
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), z_last.mag(), 1e-5);

    // 5. LinearChirp generate + dechirp yields flat unit DC
    var ch1 = LinearChirp(f32).init(-100.0, 100.0, 64, 1000.0, 0.5, 0);
    var ch2 = LinearChirp(f32).init(-100.0, 100.0, 64, 1000.0, 0.5, 0);
    var sig: [64]types.Cf32 = undefined;
    var dc: [64]types.Cf32 = undefined;
    ch1.generate(&sig);
    ch2.dechirp(&dc, &sig);
    for (dc) |z| {
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), z.re, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), z.im, 1e-5);
    }
}

test "osc: exact large-offset NCO/chirp modular phase and DDS wrapping rounding" {
    // 1. Large offset NCO accuracy (1e12 + 1 and 2^53 vs 2^53 + 1)
    const big_off: u64 = 1_000_000_000_001;
    var nco_big = Nco(f64).initNormalized(0.25, 0.0, big_off);
    const zb = nco_big.stepComplex();
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), zb.re, 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), zb.im, 1e-14);

    const pow53: u64 = @as(u64, 1) << 53;
    var nco_a = Nco(f64).initNormalized(0.25, 0.0, pow53);
    var nco_b = Nco(f64).initNormalized(0.25, 0.0, pow53 + 1);
    const za = nco_a.stepComplex();
    const zb2 = nco_b.stepComplex();
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), za.re, 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), za.im, 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), zb2.re, 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), zb2.im, 1e-14);

    // Signed setSampleOffset jump across > 2^53 boundary and backward
    nco_a.setSampleOffset(pow53 + 2);
    const zc = nco_a.stepComplex();
    try std.testing.expectApproxEqAbs(@as(f64, -1.0), zc.re, 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), zc.im, 1e-14);
    nco_a.setSampleOffset(pow53 + 1);
    const zd = nco_a.stepComplex();
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), zd.re, 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), zd.im, 1e-14);

    // 2. LinearChirp exact quadratic phase at 1e12 + 1 and maxInt(u64) (odd^2 == 1 mod 8 => pi/4)
    for ([_]u64{ big_off, std.math.maxInt(u64) }) |off| {
        var chirp = LinearChirp(f64).initNormalized(0.0, 0.25, 0.0, off);
        const q = chirp.step();
        try std.testing.expectApproxEqAbs(std.math.sqrt1_2, q.re, 1e-14);
        try std.testing.expectApproxEqAbs(std.math.sqrt1_2, q.im, 1e-14);
    }

    // 3. DDS modular wrapping near 0 / 1 turn (never saturates to 0xffffffff)
    var lut: [16]types.Cf64 = undefined;
    Dds(f64).fillLut(&lut);
    const dds_tiny_neg = Dds(f64).init(&lut, -1e-12, -std.math.tau * 1e-12);
    try std.testing.expectEqual(@as(u32, 0), dds_tiny_neg.tuning_word);
    try std.testing.expectEqual(@as(u32, 0), dds_tiny_neg.phase_acc);

    const lsb = 1.0 / DDS_PHASE_SCALE;
    const dds_quarter_neg = Dds(f64).init(&lut, -0.25 * lsb, -0.25 * lsb * std.math.tau);
    try std.testing.expectEqual(@as(u32, 0), dds_quarter_neg.tuning_word);
    try std.testing.expectEqual(@as(u32, 0), dds_quarter_neg.phase_acc);

    const dds_three_q_neg = Dds(f64).init(&lut, -0.75 * lsb, -0.75 * lsb * std.math.tau);
    try std.testing.expectEqual(std.math.maxInt(u32), dds_three_q_neg.tuning_word);
    try std.testing.expectEqual(std.math.maxInt(u32), dds_three_q_neg.phase_acc);

    const dds_three_q_pos = Dds(f64).init(&lut, 0.75 * lsb, 0.75 * lsb * std.math.tau);
    try std.testing.expectEqual(@as(u32, 1), dds_three_q_pos.tuning_word);
    try std.testing.expectEqual(@as(u32, 1), dds_three_q_pos.phase_acc);

    // 4. Huge integer and fractional normalized frequencies reduce modulo 1 identically
    // across stepComplex, generateComplex, mix, RecursiveOsc, and arbitrary chunk sizes.
    for ([_]f64{ 1e6, 1e12, 1e16, -1e16 }) |int_f| {
        var n_step = Nco(f64).initNormalized(int_f, 0.0, 0);
        for (0..16) |_| {
            const z = n_step.stepComplex();
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), z.re, 1e-15);
            try std.testing.expectApproxEqAbs(@as(f64, 0.0), z.im, 1e-15);
        }

        var n_gen = Nco(f64).initNormalized(int_f, 0.0, 0);
        var buf: [137]types.Cf64 = undefined;
        n_gen.generateComplex(&buf);
        for (buf) |z| {
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), z.re, 1e-15);
            try std.testing.expectApproxEqAbs(@as(f64, 0.0), z.im, 1e-15);
        }

        var n_mix = Nco(f64).initNormalized(int_f, 0.0, 0);
        const ones: [137]types.Cf64 = @splat(types.Cf64.one());
        var mixed: [137]types.Cf64 = undefined;
        n_mix.mix(&mixed, &ones);
        for (mixed) |z| {
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), z.re, 1e-15);
            try std.testing.expectApproxEqAbs(@as(f64, 0.0), z.im, 1e-15);
        }

        var rosc = RecursiveOsc(f64).init(int_f, 0.0);
        var rb: [32]types.Cf64 = undefined;
        rosc.generate(&rb);
        for (rb) |z| {
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), z.re, 1e-15);
            try std.testing.expectApproxEqAbs(@as(f64, 0.0), z.im, 1e-15);
        }
    }

    // Chunk invariance for huge frequency + fractional turn (1e12 + 0.25) and setNormalizedFrequency
    var n_ref = Nco(f64).initNormalized(0.25, 0.0, 0);
    var ref_block: [140]types.Cf64 = undefined;
    n_ref.generateComplex(&ref_block);

    var n_huge = Nco(f64).initNormalized(0.0, 0.0, 0);
    n_huge.setNormalizedFrequency(1e12 + 0.25);
    var chunked: [140]types.Cf64 = undefined;
    var off: usize = 0;
    const chunks = [_]usize{ 1, 7, 19, 64, 49 };
    for (chunks) |c| {
        n_huge.generateComplex(chunked[off .. off + c]);
        off += c;
    }
    for (ref_block, chunked) |a, b| {
        try std.testing.expectApproxEqAbs(a.re, b.re, 1e-13);
        try std.testing.expectApproxEqAbs(a.im, b.im, 1e-13);
    }
}
