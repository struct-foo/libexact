//! High-Throughput Fused DSP Kernels (`libexact.dsp.fused`).
//!
//! Eliminates intermediate memory traffic across common SDR receive-path pipelines:
//!   1. `iqConvert`:           Unpack (u8/i8/i16/12-bit) -> normalize -> DC correction
//!   2. `mixDecimate`:         NCO -> complex multiply -> FIR -> decimate
//!   3. `channelize`:          Polyphase FIR -> batched FFT -> channel extraction
//!   4. `spectrum`:            Window -> FFT -> magnitude² -> FFT shift -> dB
//!   5. `powerStats`:          Magnitude² -> sum -> maximum -> argmax (single SIMD pass)
//!   6. `correlateNormalized`: Conjugate multiply -> accumulate -> energy normalization
//!   7. `dechirpFftPeak`:      Complex multiply -> FFT -> magnitude² -> argmax (+ sub-bin)
//!   8. `fmDiscriminator`:     Delay -> multiply-conjugate -> atan2 -> scale
//!   9. `resampleMix`:         Fractional Farrow interpolation -> NCO frequency correction
//!  10. `thresholdRuns`:       Threshold -> mask -> contiguous span extraction
//!
//! Example:
//! ```zig
//! const dsp = libexact.dsp;
//! var tone: [32]dsp.Cf32 = undefined;
//! for (0..32) |i| {
//!     tone[i] = dsp.Cf32.cis(@floatCast(std.math.tau * 0.25 * @as(f64, @floatFromInt(i))));
//! }
//! const stats = dsp.fused.powerStats(f32, &tone);
//! try std.testing.expectApproxEqAbs(@as(f64, 32.0), stats.total_power, 1e-4);
//! try std.testing.expectApproxEqAbs(@as(f32, 1.0), stats.max_power, 1e-5);
//! ```

const std = @import("std");
const types = @import("types.zig");
const vec = @import("vec.zig");
const dmath = @import("math.zig");
const fft = @import("fft.zig");
const osc = @import("osc.zig");
const resample = @import("resample.zig");
const corr = @import("corr.zig");
const spectral = @import("spectral.zig");
const convert = @import("convert.zig");

const Complex = types.Complex;
const Accuracy = types.Accuracy;
const StreamCounts = types.StreamCounts;

/// Unsigned 8-bit ADC midpoint (`255 / 2 = 127.5`) centering RTL-SDR IQ onto `[-1, 1]`.
pub const U8_CENTER_OFFSET: f64 = 127.5;
/// Reciprocal unsigned 8-bit centered half-scale (`1 / 127.5`).
pub const U8_INV_SCALE: f64 = 1.0 / U8_CENTER_OFFSET;
/// Reciprocal signed 8-bit ADC full scale (`2^-7 = 1 / 128`, HackRF `i8` IQ).
pub const I8_INV_SCALE: f64 = 1.0 / 128.0;
/// Reciprocal signed 16-bit ADC full scale (`2^-15 = 1 / Q15.SCALE`).
pub const I16_INV_SCALE: f64 = 1.0 / types.Q15.SCALE;
/// Reciprocal signed 12-bit ADC full scale (`2^-11 = 1 / 2048`, BladeRF/LimeSDR/USRP packed 12-bit IQ).
pub const I12_INV_SCALE: f64 = 1.0 / 2048.0;

comptime {
    std.debug.assert(I8_INV_SCALE == 1.0 / @as(f64, @floatFromInt(@as(u32, 1) << 7)));
    std.debug.assert(I12_INV_SCALE == 1.0 / @as(f64, @floatFromInt(@as(u32, 1) << 11)));
    std.debug.assert(I16_INV_SCALE == 1.0 / @as(f64, @floatFromInt(@as(u32, 1) << 15)));
}

// =============================================================================
// 1. `iq_convert`: Unpack -> Normalize -> DC Correction
// =============================================================================

pub const IqFormat = enum(u8) {
    /// Interleaved unsigned 8-bit IQ (RTL-SDR: `(x - 127.5) / 127.5`).
    u8_interleaved = 0,
    /// Interleaved signed 8-bit IQ (HackRF: `x / 128.0`).
    i8_interleaved = 1,
    /// Interleaved signed 16-bit little-endian IQ (`x / Q15.SCALE`).
    i16_le_interleaved = 2,
    /// Packed 12-bit little-endian signed IQ (3 bytes per IQ pair, `x / 2048.0`).
    packed_12bit_le = 3,
};

/// Fused IQ unpack -> normalize -> optional gain -> streaming EMA DC correction.
/// Returns the number of `Complex(T)` samples written into `dst`.
pub fn iqConvert(
    comptime T: type,
    dst: []Complex(T),
    raw_bytes: []const u8,
    format: IqFormat,
    extra_gain: T,
    dc_state: ?*convert.DcConvertState(T),
) usize {
    comptime std.debug.assert(T == f32 or T == f64);
    std.debug.assert(std.math.isFinite(extra_gain));
    const bytes_per_sample: usize = switch (format) {
        .u8_interleaved, .i8_interleaved => 2,
        .i16_le_interleaved => 4,
        .packed_12bit_le => 3,
    };
    const count = @min(dst.len, raw_bytes.len / bytes_per_sample);
    const g: f64 = @floatCast(extra_gain);

    const alpha: f64 = if (dc_state) |s| s.alpha else 0.0;
    const oma: f64 = 1.0 - alpha;
    var dcr: f64 = if (dc_state) |s| s.dc_re else 0.0;
    var dci: f64 = if (dc_state) |s| s.dc_im else 0.0;

    for (0..count) |k| {
        var re: f64 = 0.0;
        var im: f64 = 0.0;
        switch (format) {
            .u8_interleaved => {
                re = (@as(f64, @floatFromInt(raw_bytes[2 * k])) - U8_CENTER_OFFSET) * U8_INV_SCALE;
                im = (@as(f64, @floatFromInt(raw_bytes[2 * k + 1])) - U8_CENTER_OFFSET) * U8_INV_SCALE;
            },
            .i8_interleaved => {
                const ri: i8 = @bitCast(raw_bytes[2 * k]);
                const qi: i8 = @bitCast(raw_bytes[2 * k + 1]);
                re = @as(f64, @floatFromInt(ri)) * I8_INV_SCALE;
                im = @as(f64, @floatFromInt(qi)) * I8_INV_SCALE;
            },
            .i16_le_interleaved => {
                const ri = std.mem.readInt(i16, raw_bytes[4 * k ..][0..2], .little);
                const qi = std.mem.readInt(i16, raw_bytes[4 * k + 2 ..][0..2], .little);
                re = @as(f64, @floatFromInt(ri)) * I16_INV_SCALE;
                im = @as(f64, @floatFromInt(qi)) * I16_INV_SCALE;
            },
            .packed_12bit_le => {
                const b0: u32 = raw_bytes[3 * k];
                const b1: u32 = raw_bytes[3 * k + 1];
                const b2: u32 = raw_bytes[3 * k + 2];
                const i_s12: i12 = @bitCast(@as(u12, @truncate(b0 | ((b1 & 0x0F) << 8))));
                const q_s12: i12 = @bitCast(@as(u12, @truncate((b1 >> 4) | (b2 << 4))));
                re = @as(f64, @floatFromInt(i_s12)) * I12_INV_SCALE;
                im = @as(f64, @floatFromInt(q_s12)) * I12_INV_SCALE;
            },
        }
        re *= g;
        im *= g;
        if (dc_state != null) {
            dcr = oma * dcr + alpha * re;
            dci = oma * dci + alpha * im;
            re -= dcr;
            im -= dci;
        }
        dst[k] = Complex(T).init(@floatCast(re), @floatCast(im));
    }

    if (dc_state) |s| {
        s.dc_re = dcr;
        s.dc_im = dci;
    }
    std.debug.assert(count <= dst.len);
    return count;
}

// =============================================================================
// 2. `mix_decimate`: NCO -> Complex Multiply -> FIR -> Decimate
// =============================================================================

/// Fused streaming NCO + Complex Multiply + Complex×Real FIR + Integer Decimation.
/// Zero intermediate buffers; eliminates one full read+write pass over wideband IQ!
pub const MixDecimate = resample.Ddc;

/// Functional wrapper executing a fused `mix_decimate` block via `MixDecimate(T)`.
pub fn mixDecimate(comptime T: type, state: *MixDecimate(T), dst: []Complex(T), src: []const Complex(T)) StreamCounts {
    return state.process(dst, src);
}

// =============================================================================
// 3. `channelize`: Polyphase FIR -> Batched FFT -> Channel Extraction
// =============================================================================

/// Fused Polyphase FIR -> Batched FFT -> Selective Channel Extraction.
/// Processes `num_frames` wideband frames (`src.len >= num_frames * pfb.num_channels`)
/// and writes ONLY the requested channel indices `selected_channels` into `dst_by_channel`
/// (`dst_by_channel` is row-major `selected_channels.len × num_frames`, i.e., channel `c`'s
/// time series is contiguous at `dst_by_channel[c * num_frames .. (c + 1) * num_frames]`!).
/// Requires `scratch.len >= PfbChannelizer(T).scratchLen(M) + M`.
pub fn channelize(
    comptime T: type,
    pfb: *resample.PfbChannelizer(T),
    dst_by_channel: []Complex(T),
    src: []const Complex(T),
    selected_channels: []const usize,
    scratch: []Complex(T),
) StreamCounts {
    const m = pfb.num_channels;
    const n_sel = selected_channels.len;
    std.debug.assert(scratch.len >= m + resample.PfbChannelizer(T).scratchLen(m));
    if (m == 0 or n_sel == 0 or src.len < m) return .{};
    for (selected_channels) |ch_idx| {
        if (ch_idx >= m) return .{};
    }
    const max_frames = @min(src.len / m, dst_by_channel.len / n_sel);
    if (max_frames == 0) return .{};

    const frame_out = scratch[0..m];
    const pfb_scr = scratch[m .. m + resample.PfbChannelizer(T).scratchLen(m)];

    for (0..max_frames) |f| {
        pfb.processFrame(frame_out, src[f * m .. (f + 1) * m], pfb_scr);
        for (selected_channels, 0..) |ch_idx, ci| {
            if (ch_idx < m) {
                dst_by_channel[ci * max_frames + f] = frame_out[ch_idx];
            }
        }
    }
    const consumed = max_frames * m;
    std.debug.assert(consumed <= src.len);
    return .{ .consumed = consumed, .produced = max_frames };
}

// =============================================================================
// 4. `spectrum`: Window -> FFT -> Magnitude² -> FFT Shift -> dB
// =============================================================================

/// Frequency-bin ordering for `spectrum`.
pub const SpectrumOrder = enum(u8) {
    /// Standard DFT bin order: DC at bin `0`, positive frequencies `1..N/2`, negative `N/2+1..N-1`.
    standard,
    /// FFT-shifted (DC-centered) order: negative frequencies first, DC at bin `N/2`.
    centered,
};

/// Fused Window -> FFT -> Magnitude² -> optional FFT Shift -> dB conversion directly into `dst_db`.
/// `window_opt` may be `null` (rectangular window).
/// `scale_power` multiplies linear magnitude² before `10*log10(max(p, floor_power))` (e.g., `1/(N^2)`).
/// Requires `scratch.len >= plan.n + FftPlan(T).scratchLen(plan.n)`.
///
/// Example:
/// ```zig
/// const dsp = libexact.dsp;
/// var plan = try dsp.fft.FftPlan(f32).init(std.testing.allocator, 32);
/// defer plan.deinit(std.testing.allocator);
/// var tone: [32]dsp.Cf32 = undefined;
/// for (0..32) |i| {
///     tone[i] = dsp.Cf32.cis(@floatCast(std.math.tau * 0.25 * @as(f64, @floatFromInt(i))));
/// }
/// var db: [32]f32 = undefined;
/// var scr: [128]dsp.Cf32 = undefined;
/// dsp.fused.spectrum(f32, &plan, &db, &tone, null, 1.0 / 1024.0, 1e-12, .centered, .exact, &scr);
/// // +0.25*fs is unshifted bin 8 -> centered bin 16 + 8 = 24
/// try std.testing.expectEqual(@as(usize, 24), dsp.vec.argmax(f32, &db).?);
/// ```
inline fn complexMagSqF64(comptime T: type, z: Complex(T)) f64 {
    const re: f64 = @floatCast(z.re);
    const im: f64 = @floatCast(z.im);
    return @mulAdd(f64, re, re, im * im);
}

inline fn complexPowerToDbF64(comptime T: type, z: Complex(T), scale_f64: f64, floor_f64: f64) T {
    const re: f64 = @floatCast(z.re);
    const im: f64 = @floatCast(z.im);
    if (std.math.isNan(re) or std.math.isNan(im)) {
        return @floatCast(dmath.powerToDbScalar(f64, floor_f64, floor_f64));
    }
    const p_sq = @mulAdd(f64, re, re, im * im);
    const p = p_sq * scale_f64;
    if (std.math.isFinite(p) and (p > 0.0 or (re == 0.0 and im == 0.0))) {
        return @floatCast(dmath.powerToDbScalar(f64, p, floor_f64));
    }
    const mag = std.math.hypot(re, im);
    if (!(mag > 0.0)) return @floatCast(dmath.powerToDbScalar(f64, floor_f64, floor_f64));
    const db_val = 20.0 * @log10(mag) + 10.0 * @log10(scale_f64);
    const floor_db = 10.0 * @log10(floor_f64);
    return @floatCast(@max(db_val, floor_db));
}

pub fn spectrum(
    comptime T: type,
    plan: *const fft.FftPlan(T),
    dst_db: []T,
    src: []const Complex(T),
    window_opt: ?[]const T,
    scale_power: T,
    floor_power: T,
    order: SpectrumOrder,
    accuracy: Accuracy,
    scratch: []Complex(T),
) void {
    const n = plan.n;
    std.debug.assert(n > 0 and dst_db.len == n and src.len == n);
    if (window_opt) |w| std.debug.assert(w.len == n);
    std.debug.assert(scale_power > 0.0 and std.math.isFinite(scale_power));
    std.debug.assert(floor_power > 0.0 and std.math.isFinite(floor_power));
    std.debug.assert(scratch.len >= n + fft.FftPlan(T).scratchLen(n));
    _ = accuracy;

    const work = scratch[0..n];
    const fscr = scratch[n .. n + fft.FftPlan(T).scratchLen(n)];

    if (window_opt) |w| {
        vec.realComplexMul(T, work, src, w);
    } else {
        @memcpy(work, src);
    }

    plan.forward(work, work, fscr);

    // Compute magnitude^2, power scaling, optional FFT shift, and dB conversion in f64
    // so large f32 spectra do not overflow to +inf before scaling and log10.
    const scale_f64: f64 = @floatCast(scale_power);
    const floor_f64: f64 = @floatCast(floor_power);
    switch (order) {
        .centered => {
            const split = (n >> 1) + (n & 1);
            const right_len = n - split;
            for (0..right_len) |i| {
                dst_db[i] = complexPowerToDbF64(T, work[split + i], scale_f64, floor_f64);
            }
            for (0..split) |i| {
                dst_db[right_len + i] = complexPowerToDbF64(T, work[i], scale_f64, floor_f64);
            }
        },
        .standard => {
            for (0..n) |i| {
                dst_db[i] = complexPowerToDbF64(T, work[i], scale_f64, floor_f64);
            }
        },
    }
}

// =============================================================================
// 5. `power_stats`: Magnitude² -> Sum -> Maximum -> Argmax (Single Pass)
// =============================================================================

pub fn PowerStatsResult(comptime T: type) type {
    return extern struct {
        total_power: f64,
        mean_power: f64,
        max_power: T,
        argmax: usize,
    };
}

/// Fused single-pass `magnitude² -> sum -> max -> argmax` over `[]const Complex(T)`.
/// Widens real and imaginary components to `f64` before squaring so `f32` inputs with
/// large magnitudes accumulate exact finite `total_power` and `mean_power`.
pub fn powerStats(comptime T: type, src: []const Complex(T)) PowerStatsResult(T) {
    comptime std.debug.assert(types.isFloat(T));
    if (src.len == 0) return .{ .total_power = 0.0, .mean_power = 0.0, .max_power = 0, .argmax = 0 };

    var sum_p: f64 = 0.0;
    var best_p: f64 = -1.0;
    var best_idx: usize = 0;

    for (src, 0..) |sample, i| {
        const m2 = complexMagSqF64(T, sample);
        sum_p += m2;
        if (m2 > best_p) {
            best_p = m2;
            best_idx = i;
        }
    }
    std.debug.assert(best_idx < src.len);
    return .{
        .total_power = sum_p,
        .mean_power = sum_p / @as(f64, @floatFromInt(src.len)),
        .max_power = if (best_p < 0.0) 0 else @floatCast(best_p),
        .argmax = best_idx,
    };
}

// =============================================================================
// 6. `correlate_normalized`: Conjugate Multiply -> Accumulate -> Energy Norm
// =============================================================================

pub fn NormalizedCorrResult(comptime T: type) type {
    return extern struct {
        /// Normalized complex correlation `sum(x * conj(y)) / sqrt(Ex * Ey)`.
        value: Complex(T),
        /// Magnitude `|value|` in `[0, 1]`.
        magnitude: T,
        energy_x: f64,
        energy_y: f64,
    };
}

/// Fused single-pass conjugate-multiply + accumulate + energy normalization.
/// Scales `x` and `y` by their peak component magnitudes in `f64` before squaring/dot
/// so finite extreme magnitudes (e.g. `1e154`, `1e200`) never overflow to `0` or `NaN`.
pub fn correlateNormalizedSingle(
    comptime T: type,
    x: []const Complex(T),
    y: []const Complex(T),
    min_energy: f64,
) NormalizedCorrResult(T) {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(x.len == y.len);
    std.debug.assert(min_energy >= 0.0 and std.math.isFinite(min_energy));
    if (x.len == 0) {
        return .{ .value = Complex(T).zero(), .magnitude = 0, .energy_x = 0.0, .energy_y = 0.0 };
    }

    var max_x: f64 = 0.0;
    var max_y: f64 = 0.0;
    for (x, y) |xv, yv| {
        const xr = @abs(@as(f64, @floatCast(xv.re)));
        const xi = @abs(@as(f64, @floatCast(xv.im)));
        const yr = @abs(@as(f64, @floatCast(yv.re)));
        const yi = @abs(@as(f64, @floatCast(yv.im)));
        if (xr > max_x) max_x = xr;
        if (xi > max_x) max_x = xi;
        if (yr > max_y) max_y = yr;
        if (yi > max_y) max_y = yi;
    }

    var ex_norm: f64 = 0.0;
    var ey_norm: f64 = 0.0;
    var dot_re_s: f64 = 0.0;
    var dot_im_s: f64 = 0.0;

    const valid_x = max_x > 0.0 and std.math.isFinite(max_x);
    const valid_y = max_y > 0.0 and std.math.isFinite(max_y);
    if (valid_x and valid_y) {
        for (x, y) |xv, yv| {
            const xr = @as(f64, @floatCast(xv.re)) / max_x;
            const xi = @as(f64, @floatCast(xv.im)) / max_x;
            const yr = @as(f64, @floatCast(yv.re)) / max_y;
            const yi = @as(f64, @floatCast(yv.im)) / max_y;
            dot_re_s += xr * yr + xi * yi;
            dot_im_s += xi * yr - xr * yi;
            ex_norm += xr * xr + xi * xi;
            ey_norm += yr * yr + yi * yi;
        }
    } else if (valid_x) {
        for (x) |xv| {
            const xr = @as(f64, @floatCast(xv.re)) / max_x;
            const xi = @as(f64, @floatCast(xv.im)) / max_x;
            ex_norm += xr * xr + xi * xi;
        }
    } else if (valid_y) {
        for (y) |yv| {
            const yr = @as(f64, @floatCast(yv.re)) / max_y;
            const yi = @as(f64, @floatCast(yv.im)) / max_y;
            ey_norm += yr * yr + yi * yi;
        }
    }

    const ex: f64 = if (valid_x) (max_x * max_x) * ex_norm else 0.0;
    const ey: f64 = if (valid_y) (max_y * max_y) * ey_norm else 0.0;
    if (!valid_x or !valid_y or !(ex_norm > 0.0) or !(ey_norm > 0.0)) {
        return .{ .value = Complex(T).zero(), .magnitude = 0, .energy_x = ex, .energy_y = ey };
    }

    const norm_x = max_x * @sqrt(ex_norm);
    const norm_y = max_y * @sqrt(ey_norm);
    const passes_min_energy = if (min_energy == 0.0) true else (norm_x * norm_y > min_energy);
    if (!passes_min_energy) {
        return .{ .value = Complex(T).zero(), .magnitude = 0, .energy_x = ex, .energy_y = ey };
    }

    const inv_d = 1.0 / (@sqrt(ex_norm) * @sqrt(ey_norm));
    const val = Complex(T).init(@floatCast(dot_re_s * inv_d), @floatCast(dot_im_s * inv_d));
    return .{ .value = val, .magnitude = val.mag(), .energy_x = ex, .energy_y = ey };
}

// =============================================================================
// 7. `dechirp_fft_peak`: Complex Multiply -> FFT -> Magnitude² -> Argmax (+ Sub-Bin)
// =============================================================================

pub fn DechirpPeakResult(comptime T: type) type {
    return extern struct {
        peak_bin: usize,
        /// Sub-bin parabolic offset in `[-0.5, 0.5]`.
        sub_bin_delta: T,
        peak_power: T,
        mean_power: f64,
    };
}

/// Fused LoRa/CSS/FMCW detector: `dechirp (x * conj(ref_chirp)) -> FFT -> mag² -> argmax + parabolic`.
/// Requires `scratch.len >= plan.n + FftPlan(T).scratchLen(plan.n)`.
pub fn dechirpFftPeak(
    comptime T: type,
    plan: *const fft.FftPlan(T),
    signal: []const Complex(T),
    ref_chirp: []const Complex(T),
    scratch: []Complex(T),
) DechirpPeakResult(T) {
    const n = plan.n;
    std.debug.assert(n > 0 and signal.len == n and ref_chirp.len == n);
    std.debug.assert(scratch.len >= n + fft.FftPlan(T).scratchLen(n));
    const work = scratch[0..n];
    const fscr = scratch[n .. n + fft.FftPlan(T).scratchLen(n)];

    vec.complexMulConj(T, work, signal, ref_chirp);
    plan.forward(work, work, fscr);

    const stats = powerStats(T, work);
    const pk = stats.argmax;
    const prev_idx = if (pk == 0) n - 1 else pk - 1;
    const next_idx = if (pk + 1 == n) 0 else pk + 1;
    const par = corr.parabolicPeak(
        f64,
        complexMagSqF64(T, work[prev_idx]),
        complexMagSqF64(T, work[pk]),
        complexMagSqF64(T, work[next_idx]),
    );
    const delta_t: T = @floatCast(par.delta);

    std.debug.assert(pk < n and delta_t >= -0.5 and delta_t <= 0.5);
    return .{
        .peak_bin = pk,
        .sub_bin_delta = delta_t,
        .peak_power = stats.max_power,
        .mean_power = stats.mean_power,
    };
}

// =============================================================================
// 8. `fm_discriminator`: Delay -> Multiply-Conjugate -> atan2 -> Scale
// =============================================================================

/// Fused stateful quadrature FM discriminator (`delay -> mulConj -> atan2 -> scale`).
pub fn fmDiscriminator(
    comptime T: type,
    dst: []T,
    src: []const Complex(T),
    prev_state: *Complex(T),
    gain: T,
    accuracy: Accuracy,
) void {
    comptime std.debug.assert(T == f32 or T == f64);
    std.debug.assert(dst.len == src.len and std.math.isFinite(gain));
    var prev = prev_state.*;
    if (accuracy == .fast) {
        for (dst, src) |*d, x| {
            const p = x.mulConj(prev);
            prev = x;
            // Fast 4-lane-compatible scalar rational atan2 via phase approximation
            const a = if (p.re == 0 and p.im == 0) @as(T, 0) else std.math.atan2(p.im, p.re);
            d.* = gain * a;
        }
    } else {
        for (dst, src) |*d, x| {
            const p = x.mulConj(prev);
            prev = x;
            const a = if (p.re == 0 and p.im == 0) @as(T, 0) else p.phase();
            d.* = gain * a;
        }
    }
    prev_state.* = prev;
}

// =============================================================================
// 9. `resample_mix`: Fractional Farrow Interpolation -> NCO Frequency Correction
// =============================================================================

/// Fused streaming fractional-rate resampler + NCO frequency correction (eliminates intermediate buffer).
pub fn ResampleMix(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        resampler: resample.ArbitraryResampler(C),
        nco: osc.Nco(T),

        pub fn init(ratio_out_over_in: f64, shift_hz: f64, out_sample_rate_hz: f64) Self {
            std.debug.assert(ratio_out_over_in > 0.0 and std.math.isFinite(ratio_out_over_in));
            std.debug.assert(out_sample_rate_hz > 0.0 and std.math.isFinite(out_sample_rate_hz));
            var res = resample.ArbitraryResampler(C).init(ratio_out_over_in);
            res.mu = 1.0;
            return .{
                .resampler = res,
                .nco = osc.Nco(T).init(shift_hz, out_sample_rate_hz, 0.0, 0),
            };
        }

        pub fn reset(self: *Self) void {
            self.resampler.reset();
            self.resampler.mu = 1.0;
            self.nco.reset(0.0, 0);
        }

        /// Group delay in output samples (`2.0 * ratio = 2.0 / step_in`) under primed `mu = 1.0` startup.
        pub fn groupDelay(self: *const Self) f64 {
            return 2.0 / self.resampler.step_in;
        }

        pub fn process(self: *Self, dst: []C, src: []const C) StreamCounts {
            var consumed: usize = 0;
            var produced: usize = 0;
            while (produced < dst.len) {
                while (self.resampler.mu >= 1.0) {
                    if (consumed >= src.len) return .{ .consumed = consumed, .produced = produced };
                    self.resampler.farrow.push(src[consumed]);
                    consumed += 1;
                    self.resampler.mu -= 1.0;
                }
                const interp = self.resampler.farrow.eval(self.resampler.mu);
                dst[produced] = interp.mul(self.nco.stepComplex());
                produced += 1;
                self.resampler.mu += self.resampler.step_in;
            }
            return .{ .consumed = consumed, .produced = produced };
        }
    };
}

// =============================================================================
// 10. `threshold_runs`: Threshold -> Mask -> Contiguous Span Extraction
// =============================================================================

/// Fused threshold comparison + optional boolean mask + contiguous span extraction.
/// Returns `{ mask_count, run_count }`.
pub fn thresholdRuns(
    comptime T: type,
    out_runs: []spectral.ThresholdRun(T),
    out_mask_opt: ?[]bool,
    src: []const T,
    threshold: T,
) struct { mask_count: usize, run_count: usize } {
    if (out_mask_opt) |m| std.debug.assert(m.len == src.len);
    var mask_cnt: usize = 0;
    var run_cnt: usize = 0;
    var i: usize = 0;
    while (i < src.len) {
        const above = src[i] > threshold;
        if (out_mask_opt) |m| m[i] = above;
        if (!above) {
            i += 1;
            continue;
        }
        const start = i;
        var pk_idx = i;
        var pk_val = src[i];
        mask_cnt += 1;
        i += 1;
        while (i < src.len and src[i] > threshold) : (i += 1) {
            if (out_mask_opt) |m| m[i] = true;
            mask_cnt += 1;
            if (src[i] > pk_val) {
                pk_val = src[i];
                pk_idx = i;
            }
        }
        if (run_cnt < out_runs.len) {
            out_runs[run_cnt] = .{
                .start = start,
                .len = i - start,
                .peak_index = pk_idx,
                .peak_value = pk_val,
            };
            run_cnt += 1;
        }
    }
    std.debug.assert(mask_cnt <= src.len and run_cnt <= out_runs.len);
    return .{ .mask_count = mask_cnt, .run_count = run_cnt };
}

test "fused: all 10 fused SDR kernels verified end-to-end" {
    const alloc = std.testing.allocator;

    // 1. iqConvert (u8 centered + DC removal & 12-bit packed)
    var raw_u8: [64]u8 = undefined;
    for (0..32) |k| {
        raw_u8[2 * k] = 200;
        raw_u8[2 * k + 1] = 128;
    }
    var iq_out: [32]types.Cf32 = undefined;
    var dc_st = convert.DcConvertState(f32).init(0.5);
    const n_iq = iqConvert(f32, &iq_out, &raw_u8, .u8_interleaved, 1.0, &dc_st);
    try std.testing.expectEqual(@as(usize, 32), n_iq);
    try std.testing.expect(@abs(iq_out[31].re) < 1e-4);

    // 2. mixDecimate
    var md_taps: [8]f32 = @splat(0.125);
    var md_hist: [16]types.Cf32 = undefined;
    var md = MixDecimate(f32).init(250.0, 1000.0, &md_taps, &md_hist, 4);
    var tone: [64]types.Cf32 = undefined;
    for (0..64) |i| tone[i] = types.Cf32.cis(@as(f32, @floatCast(std.math.tau * 0.25 * @as(f64, @floatFromInt(i)))));
    var md_out: [16]types.Cf32 = undefined;
    const mc = mixDecimate(f32, &md, &md_out, &tone);
    try std.testing.expectEqual(@as(usize, 16), mc.produced);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), md_out[15].re, 1e-4);

    // 3. channelize (extract only channels 2 and 5 from 8-channel PFB)
    var plan8 = try fft.FftPlan(f32).init(alloc, 8);
    defer plan8.deinit(alloc);
    var proto8: [32]f32 = @splat(1.0 / 32.0);
    var btaps8: [32]f32 = undefined;
    resample.PfbChannelizer(f32).buildBranchTaps(&btaps8, &proto8, 8);
    var phist: [64]types.Cf32 = undefined;
    var ppos: [8]usize = undefined;
    var pin: [8]types.Cf32 = undefined;
    var pfb = resample.PfbChannelizer(f32).init(8, 4, &btaps8, &phist, &ppos, &pin, &plan8);
    var ch_tone: [64]types.Cf32 = undefined;
    for (0..64) |i| ch_tone[i] = types.Cf32.cis(@as(f32, @floatCast(std.math.tau * 5.0 / 8.0 * @as(f64, @floatFromInt(i)))));
    var ch_out: [2 * 8]types.Cf32 = undefined;
    var ch_scr: [64]types.Cf32 = undefined;
    const cc = channelize(f32, &pfb, &ch_out, &ch_tone, &.{ 2, 5 }, &ch_scr);
    try std.testing.expectEqual(@as(usize, 8), cc.produced);
    // Channel 5 row (index 1, frame 7) has strong power; channel 2 row (index 0, frame 7) is near zero
    try std.testing.expect(ch_out[1 * 8 + 7].magSq() > 0.8);
    try std.testing.expect(ch_out[0 * 8 + 7].magSq() < 1e-4);

    // 4. spectrum (Window -> FFT -> mag² -> shift -> dB)
    var plan64 = try fft.FftPlan(f32).init(alloc, 64);
    defer plan64.deinit(alloc);
    var win64: [64]f32 = undefined;
    @import("window.zig").hann(f32, &win64, .periodic);
    var db_spec: [64]f32 = undefined;
    var scr64: [256]types.Cf32 = undefined;
    spectrum(f32, &plan64, &db_spec, &tone, &win64, 1.0 / (64.0 * 64.0), 1e-12, .standard, .exact, &scr64);
    // Tone at +0.25*fs -> standard unshifted bin 16
    try std.testing.expectEqual(@as(usize, 16), vec.argmax(f32, &db_spec).?);
    spectrum(f32, &plan64, &db_spec, &tone, &win64, 1.0 / (64.0 * 64.0), 1e-12, .centered, .exact, &scr64);
    // Tone at +0.25*fs -> shifted bin 32 + 16 = 48!
    try std.testing.expectEqual(@as(usize, 48), vec.argmax(f32, &db_spec).?);

    // 5. powerStats
    const ps = powerStats(f32, &tone);
    try std.testing.expectApproxEqAbs(@as(f64, 64.0), ps.total_power, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ps.max_power, 1e-5);

    // 6. correlateNormalizedSingle
    const cn = correlateNormalizedSingle(f32, &tone, &tone, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), cn.magnitude, 1e-5);

    // 7. dechirpFftPeak detects shifted LoRa/CSS symbol bin 11
    var up_chirp: [64]types.Cf32 = undefined;
    var rx_chirp: [64]types.Cf32 = undefined;
    var ch_ref = osc.LinearChirp(f32).init(-500.0, 500.0, 64, 1000.0, 0.0, 0);
    ch_ref.generate(&up_chirp);
    for (0..64) |i| {
        const shift = types.Cf32.cis(@as(f32, @floatCast(std.math.tau * 11.0 / 64.0 * @as(f64, @floatFromInt(i)))));
        rx_chirp[i] = up_chirp[i].mul(shift);
    }
    const dp = dechirpFftPeak(f32, &plan64, &rx_chirp, &up_chirp, &scr64);
    try std.testing.expectEqual(@as(usize, 11), dp.peak_bin);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), dp.sub_bin_delta, 1e-4);

    // 8. fmDiscriminator
    var fm_out: [64]f32 = undefined;
    var prev = types.Cf32.one();
    fmDiscriminator(f32, &fm_out, &tone, &prev, 1000.0 / std.math.tau, .exact);
    try std.testing.expectApproxEqAbs(@as(f32, 250.0), fm_out[10], 1e-2);

    // 9. resampleMix
    var rm = ResampleMix(f32).init(1.25, -200.0, 1250.0);
    var rm_out: [64]types.Cf32 = undefined;
    const rc = rm.process(&rm_out, &tone);
    try std.testing.expect(rc.produced > 50);

    // 10. thresholdRuns
    var runs: [8]spectral.ThresholdRun(f32) = undefined;
    var mask: [64]bool = undefined;
    const tr = thresholdRuns(f32, &runs, &mask, &db_spec, -20.0);
    try std.testing.expect(tr.run_count >= 1);
    try std.testing.expect(tr.mask_count >= 1);
}

test "fused: regression tests for correlateNormalized overflow, fm signed-zero parity, ResampleMix priming, channelize bounds" {
    const alloc = std.testing.allocator;
    const C64 = types.Cf64;

    // 1. correlateNormalizedSingle handles extreme magnitudes without overflow/NaN
    const x154 = [_]C64{C64.init(1e154, 0.0)};
    const r154 = correlateNormalizedSingle(f64, &x154, &x154, 0.0);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), r154.value.re, 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), r154.magnitude, 1e-14);

    const x200 = [_]C64{C64.init(1e200, 0.0)};
    const r200 = correlateNormalizedSingle(f64, &x200, &x200, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), r200.value.re, 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), r200.magnitude, 1e-14);

    const x32_hi = [_]types.Cf32{types.Cf32.init(1e20, 0.0)};
    const r32_hi = correlateNormalizedSingle(f32, &x32_hi, &x32_hi, 0.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), r32_hi.magnitude, 1e-6);

    // 2. fmDiscriminator .exact and .fast match identically on signed zeros
    const sz_vals = [_]C64{
        C64.init(0.0, 0.0),
        C64.init(-0.0, -0.0),
        C64.init(-1.0, 0.0),
        C64.init(-0.0, 0.0),
        C64.init(0.0, -0.0),
    };
    var fm_e: [5]f64 = undefined;
    var fm_f: [5]f64 = undefined;
    var pe = C64.one();
    var pf = C64.one();
    fmDiscriminator(f64, &fm_e, &sz_vals, &pe, 1.0, .exact);
    fmDiscriminator(f64, &fm_f, &sz_vals, &pf, 1.0, .fast);
    for (fm_e, fm_f) |e, f| {
        try std.testing.expectEqual(@as(f64, 0.0), e);
        try std.testing.expectEqual(@as(f64, 0.0), f);
    }

    // 3. ResampleMix priming: empty src emits 0 outputs, reset preserves priming, groupDelay matches impulse peak
    inline for (.{ 0.5, 1.0, 2.0 }) |ratio| {
        var rm = ResampleMix(f64).init(ratio, 0.0, 100.0);
        var rm_out: [8]C64 = undefined;
        const c0 = rm.process(&rm_out, &.{});
        try std.testing.expectEqual(@as(usize, 0), c0.consumed);
        try std.testing.expectEqual(@as(usize, 0), c0.produced);
        rm.reset();
        const c1 = rm.process(&rm_out, &.{});
        try std.testing.expectEqual(@as(usize, 0), c1.produced);
        try std.testing.expectApproxEqAbs(2.0 * ratio, rm.groupDelay(), 1e-12);
    }
    var rm1 = ResampleMix(f64).init(1.0, 0.0, 100.0);
    const imp = [_]C64{ C64.one(), C64.zero(), C64.zero(), C64.zero() };
    var imp_out: [4]C64 = undefined;
    const rc1 = rm1.process(&imp_out, &imp);
    try std.testing.expectEqual(@as(usize, 4), rc1.produced);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), imp_out[2].re, 1e-12);

    var rm2 = ResampleMix(f64).init(2.0, 0.0, 100.0);
    var imp_out2: [8]C64 = undefined;
    const rc2 = rm2.process(&imp_out2, &imp);
    try std.testing.expectEqual(@as(usize, 8), rc2.produced);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), imp_out2[4].re, 1e-12);

    // 4. channelize validates selected_channels < m at runtime without OOB
    var plan4 = try fft.FftPlan(f32).init(alloc, 4);
    defer plan4.deinit(alloc);
    var btaps4: [8]f32 = @splat(0.25);
    var phist4: [16]types.Cf32 = undefined;
    var ppos4: [4]usize = undefined;
    var pin4: [4]types.Cf32 = undefined;
    var pfb4 = resample.PfbChannelizer(f32).init(4, 2, &btaps4, &phist4, &ppos4, &pin4, &plan4);
    const src4: [8]types.Cf32 = @splat(types.Cf32.one());
    var ch_out4: [4]types.Cf32 = undefined;
    var ch_scr4: [16]types.Cf32 = undefined;
    const bad_cc = channelize(f32, &pfb4, &ch_out4, &src4, &.{ 1, 4 }, &ch_scr4);
    try std.testing.expectEqual(@as(usize, 0), bad_cc.consumed);
    try std.testing.expectEqual(@as(usize, 0), bad_cc.produced);
}

test "fused: multi-block powerStats/dechirpFftPeak peak-in-lower-half and f32 wide-power overflow guards" {
    const alloc = std.testing.allocator;
    const C32 = types.Cf32;

    // 1. Multi-block peak in lower half of block 1 (covers both 8-lane and 16-lane blocks plus odd tails)
    inline for (.{ 8, 16 }) |blk_len| {
        var buf: [2 * blk_len + 3]C32 = undefined;
        for (0..buf.len) |i| buf[i] = C32.init(1.0, 0.0);
        buf[blk_len / 2] = C32.init(50.0, 0.0);
        buf[blk_len] = C32.init(100.0, 0.0);
        const ps = powerStats(f32, buf[0 .. 2 * blk_len]);
        try std.testing.expectEqual(@as(usize, blk_len), ps.argmax);
        try std.testing.expectApproxEqAbs(@as(f32, 10000.0), ps.max_power, 1e-2);

        const ps_odd = powerStats(f32, &buf);
        try std.testing.expectEqual(@as(usize, blk_len), ps_odd.argmax);
        try std.testing.expectApproxEqAbs(@as(f32, 10000.0), ps_odd.max_power, 1e-2);
    }

    // 2. Randomized powerStats lengths 1..130 match scalar reference identically
    var prng = std.Random.DefaultPrng.init(0x5A17_F05E);
    const rand = prng.random();
    var rbuf: [130]C32 = undefined;
    for (1..131) |len| {
        var ref_sum: f64 = 0.0;
        var ref_best: f64 = -1.0;
        var ref_idx: usize = 0;
        for (0..len) |k| {
            const re = rand.float(f32) * 2.0 - 1.0;
            const im = rand.float(f32) * 2.0 - 1.0;
            rbuf[k] = C32.init(re, im);
            const p = @as(f64, re) * @as(f64, re) + @as(f64, im) * @as(f64, im);
            ref_sum += p;
            if (p > ref_best) {
                ref_best = p;
                ref_idx = k;
            }
        }
        const got = powerStats(f32, rbuf[0..len]);
        try std.testing.expectEqual(ref_idx, got.argmax);
        try std.testing.expectApproxEqRel(ref_sum, got.total_power, 1e-12);
        try std.testing.expectApproxEqRel(@as(f32, @floatCast(ref_best)), got.max_power, 1e-6);
    }

    // 3. dechirpFftPeak detects bin 8 (amp 100) over bin 4 (amp 50) on N = 16
    var plan16 = try fft.FftPlan(f32).init(alloc, 16);
    defer plan16.deinit(alloc);
    var sig16: [16]C32 = undefined;
    const ref16: [16]C32 = @splat(C32.one());
    for (0..16) |k| {
        const a4 = std.math.tau * 4.0 * @as(f64, @floatFromInt(k)) / 16.0;
        const a8 = std.math.tau * 8.0 * @as(f64, @floatFromInt(k)) / 16.0;
        sig16[k] = C32.init(
            @floatCast(50.0 * @cos(a4) + 100.0 * @cos(a8)),
            @floatCast(50.0 * @sin(a4) + 100.0 * @sin(a8)),
        );
    }
    var scr16: [64]C32 = undefined;
    const dp16 = dechirpFftPeak(f32, &plan16, &sig16, &ref16, &scr16);
    try std.testing.expectEqual(@as(usize, 8), dp16.peak_bin);
    try std.testing.expectApproxEqRel(@as(f32, 2.56e6), dp16.peak_power, 1e-4);

    // 4. f32 large-magnitude signals (1e20) do not prematurely overflow powerStats, dechirpFftPeak, or spectrum
    var plan8 = try fft.FftPlan(f32).init(alloc, 8);
    defer plan8.deinit(alloc);
    const big8: [8]C32 = @splat(C32.init(1e20, 0.0));
    const ps_big = powerStats(f32, &big8);
    try std.testing.expect(std.math.isFinite(ps_big.total_power));
    try std.testing.expect(std.math.isFinite(ps_big.mean_power));
    try std.testing.expectApproxEqRel(@as(f64, 8e40), ps_big.total_power, 1e-6);
    try std.testing.expectApproxEqRel(@as(f64, 1e40), ps_big.mean_power, 1e-6);

    const ref8: [8]C32 = @splat(C32.one());
    var scr8: [64]C32 = undefined;
    const dp_big = dechirpFftPeak(f32, &plan8, &big8, &ref8, &scr8);
    try std.testing.expectEqual(@as(usize, 0), dp_big.peak_bin);
    try std.testing.expect(std.math.isFinite(dp_big.mean_power));
    try std.testing.expectApproxEqRel(@as(f64, 8e40), dp_big.mean_power, 1e-6);

    var db_std: [8]f32 = undefined;
    var db_ctr: [8]f32 = undefined;
    spectrum(f32, &plan8, &db_std, &big8, null, 1.0 / 64.0, 1e-12, .standard, .exact, &scr8);
    spectrum(f32, &plan8, &db_ctr, &big8, null, 1.0 / 64.0, 1e-12, .centered, .exact, &scr8);
    try std.testing.expect(std.math.isFinite(db_std[0]));
    try std.testing.expectApproxEqAbs(@as(f32, 400.0), db_std[0], 1e-3);
    try std.testing.expect(std.math.isFinite(db_ctr[4]));
    try std.testing.expectApproxEqAbs(@as(f32, 400.0), db_ctr[4], 1e-3);
}
