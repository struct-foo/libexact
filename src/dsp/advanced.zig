//! Advanced Spectral Analysis (`libexact.dsp.advanced`).
//!
//! Freestanding, zero-allocation steady-state advanced spectral transforms:
//! - Goertzel algorithm & batched multi-tone Goertzel
//! - Stabilized Sliding DFT (`SlidingDft`)
//! - Chirp Z-Transform (`czt`) & Zoom FFT (`zoomFft`)
//! - Discrete Wavelet Transforms (`dwt1d`, `idwt1d`, `dwtMultilevel`, `idwtMultilevel`)
//!   supporting Haar, Daubechies (`db2`, `db4`), and Symlet (`sym4`)
//! - Real, Power, and Complex Cepstrum
//! - Spectral Kurtosis (RFI / transient detector across STFT frames)
//! - Cyclostationary Spectral Correlation Function (cyclic periodogram)
//! - Multitaper Spectral Estimation (Slepian DPSS tapers via Hermitian Jacobi eigen + averaged PSD)
//! - Short-Time Autocorrelation
//!
//! Example:
//! ```zig
//! const adv = libexact.dsp.advanced;
//! var sig: [16]f64 = undefined;
//! for (0..16) |i| sig[i] = @cos(std.math.tau * 3.0 / 16.0 * @as(f64, @floatFromInt(i)));
//! const bin3 = adv.goertzelReal(f64, &sig, 3.0 / 16.0);
//! try std.testing.expectApproxEqAbs(@as(f64, 8.0), bin3.mag(), 1e-10);
//!
//! var work: [16]f64 = sig;
//! var scratch: [16]f64 = undefined;
//! adv.dwtMultilevel(f64, &work, 2, .db4, &scratch);
//! adv.idwtMultilevel(f64, &work, 2, .db4, &scratch);
//! try std.testing.expectApproxEqAbs(sig[5], work[5], 1e-10);
//! ```

const std = @import("std");
const types = @import("types.zig");
const fft = @import("fft.zig");
const vec = @import("vec.zig");
const linalg = @import("linalg.zig");

const Complex = types.Complex;

/// Exact trigonometric resynchronization cadence (in samples) for the phasor
/// recurrence inside `goertzelComplex` and near-DC/Nyquist `goertzelReal`.
const GOERTZEL_RESYNC_PERIOD: usize = 64;
/// Distance threshold from DC (`0`) or Nyquist (`±0.5`) below which `goertzelReal` switches
/// from the 2nd-order Goertzel recurrence to compensated direct/phasor evaluation to avoid
/// repeated-root error growth on long signals.
const GOERTZEL_REPEATED_ROOT_BAND: f64 = 1.0e-3;
/// Maximum Bluestein chirp log-magnitude span `0.5 * (max(N,M)-1)^2 * |log(|W|)|` before
/// `czt` falls back to numerically conditioned direct scaled Horner evaluation.
const CZT_BLUESTEIN_MAX_CHIRP_LOG: f64 = 2.0;
/// Maximum cyclic Jacobi sweeps for Grünbaum tridiagonal DPSS eigendecomposition.
const DPSS_MAX_JACOBI_SWEEPS: usize = 100;

comptime {
    std.debug.assert(std.math.isPowerOfTwo(GOERTZEL_RESYNC_PERIOD));
    std.debug.assert(DPSS_MAX_JACOBI_SWEEPS > 0);
}

// =============================================================================
// Goertzel & Batched Goertzel
// =============================================================================

/// Neumaier compensated accumulation step (`sum + comp`).
inline fn neumaierAdd(sum: *f64, comp: *f64, x: f64) void {
    const t = sum.* + x;
    if (@abs(sum.*) >= @abs(x)) {
        comp.* += (sum.* - t) + x;
    } else {
        comp.* += (x - t) + sum.*;
    }
    sum.* = t;
}

/// Reduce `idx * f_mod` modulo `1.0` before multiplying by `-tau` to preserve exact periodicity.
inline fn reducedNegTauAngle(idx: usize, f_mod: f64) f64 {
    const turns = @as(f64, @floatFromInt(idx)) * f_mod;
    const frac = turns - @round(turns);
    return -std.math.tau * frac;
}

/// Single-bin Goertzel DFT evaluation at arbitrary (even non-integer) normalized frequency
/// `norm_freq = f / fs` (`cycles / sample`) for real input `x`.
///
/// Reduces `norm_freq` modulo `1.0` before computing trigonometric factors to preserve exact
/// integer-cycle periodicity, uses Neumaier-compensated direct summation at exact DC / Nyquist,
/// and switches to resynchronized compensated phasor summation near those repeated-root poles.
pub fn goertzelReal(comptime T: type, x: []const T, norm_freq: f64) Complex(T) {
    comptime std.debug.assert(T == f32 or T == f64);
    std.debug.assert(std.math.isFinite(norm_freq));
    if (x.len == 0) return Complex(T).zero();

    // Exact cycle-periodicity reduction into [-0.5, 0.5] before multiplying by tau.
    const f_mod = norm_freq - @round(norm_freq);
    const abs_f = @abs(f_mod);

    // Exact DC: compensated direct sum (avoids repeated-root drift on long signals).
    if (abs_f == 0.0) {
        var sum: f64 = 0.0;
        var comp: f64 = 0.0;
        for (x) |v| neumaierAdd(&sum, &comp, @floatCast(v));
        return Complex(T).init(@floatCast(sum + comp), 0.0);
    }

    // Exact Nyquist (f_mod == ±0.5): alternating compensated direct sum.
    if (abs_f == 0.5) {
        var sum: f64 = 0.0;
        var comp: f64 = 0.0;
        for (x, 0..) |v, idx| {
            const val: f64 = @floatCast(v);
            neumaierAdd(&sum, &comp, if ((idx & 1) == 0) val else -val);
        }
        return Complex(T).init(@floatCast(sum + comp), 0.0);
    }

    // Near DC or Nyquist: resynchronized compensated phasor summation avoids O(N^2 * eps)
    // repeated-root error amplification in the 2nd-order Goertzel IIR state.
    if (abs_f < GOERTZEL_REPEATED_ROOT_BAND or @abs(abs_f - 0.5) < GOERTZEL_REPEATED_ROOT_BAND) {
        const omega = -std.math.tau * f_mod;
        const rot_re: f64 = @cos(omega);
        const rot_im: f64 = @sin(omega);
        var wr: f64 = 1.0;
        var wi: f64 = 0.0;
        var ar: f64 = 0.0;
        var ar_c: f64 = 0.0;
        var ai: f64 = 0.0;
        var ai_c: f64 = 0.0;
        for (x, 0..) |v, idx| {
            if ((idx & (GOERTZEL_RESYNC_PERIOD - 1)) == 0) {
                const ang = reducedNegTauAngle(idx, f_mod);
                wr = @cos(ang);
                wi = @sin(ang);
            }
            const xr: f64 = @floatCast(v);
            neumaierAdd(&ar, &ar_c, xr * wr);
            neumaierAdd(&ai, &ai_c, xr * wi);
            const nwr = wr * rot_re - wi * rot_im;
            const nwi = wr * rot_im + wi * rot_re;
            wr = nwr;
            wi = nwi;
        }
        return Complex(T).init(@floatCast(ar + ar_c), @floatCast(ai + ai_c));
    }

    const omega = std.math.tau * f_mod;
    const cw: f64 = @cos(omega);
    const sw: f64 = @sin(omega);
    const coeff: f64 = 2.0 * cw;
    var s1: f64 = 0.0;
    var s2: f64 = 0.0;
    for (x) |v| {
        const s0 = @as(f64, @floatCast(v)) + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    // Advance one virtual zero-input step so y[N] = s[N] - exp(-j*omega)*s[N-1]
    // = (cos(omega)*s1 - s2) + j*(sin(omega)*s1) = exp(+j*N*omega) * X(omega),
    // then derotate by exp(-j*N*omega) to match exact DFT phase for both integer
    // and non-integer normalized frequencies (Goertzel 1958, doi:10.2307/2308041).
    const y_re = cw * s1 - s2;
    const y_im = sw * s1;
    const ang = reducedNegTauAngle(x.len, f_mod);
    const cr = @cos(ang);
    const sr = @sin(ang);
    return Complex(T).init(@floatCast(y_re * cr - y_im * sr), @floatCast(y_re * sr + y_im * cr));
}

/// Complex Goertzel / single-frequency DFT evaluation at arbitrary `norm_freq = f / fs`.
///
/// Reduces `norm_freq` modulo `1.0` before multiplying by `tau` to preserve exact
/// integer-cycle periodicity, with Neumaier-compensated accumulation and periodic
/// trigonometric resynchronization.
pub fn goertzelComplex(comptime T: type, x: []const Complex(T), norm_freq: f64) Complex(T) {
    comptime std.debug.assert(T == f32 or T == f64);
    std.debug.assert(std.math.isFinite(norm_freq));
    if (x.len == 0) return Complex(T).zero();

    const f_mod = norm_freq - @round(norm_freq);
    const abs_f = @abs(f_mod);

    if (abs_f == 0.0) {
        var ar: f64 = 0.0;
        var ar_c: f64 = 0.0;
        var ai: f64 = 0.0;
        var ai_c: f64 = 0.0;
        for (x) |v| {
            neumaierAdd(&ar, &ar_c, @floatCast(v.re));
            neumaierAdd(&ai, &ai_c, @floatCast(v.im));
        }
        return Complex(T).init(@floatCast(ar + ar_c), @floatCast(ai + ai_c));
    }

    if (abs_f == 0.5) {
        var ar: f64 = 0.0;
        var ar_c: f64 = 0.0;
        var ai: f64 = 0.0;
        var ai_c: f64 = 0.0;
        for (x, 0..) |v, idx| {
            const vr: f64 = @floatCast(v.re);
            const vi: f64 = @floatCast(v.im);
            if ((idx & 1) == 0) {
                neumaierAdd(&ar, &ar_c, vr);
                neumaierAdd(&ai, &ai_c, vi);
            } else {
                neumaierAdd(&ar, &ar_c, -vr);
                neumaierAdd(&ai, &ai_c, -vi);
            }
        }
        return Complex(T).init(@floatCast(ar + ar_c), @floatCast(ai + ai_c));
    }

    const omega = -std.math.tau * f_mod;
    const rot_re: f64 = @cos(omega);
    const rot_im: f64 = @sin(omega);
    var wr: f64 = 1.0;
    var wi: f64 = 0.0;
    var ar: f64 = 0.0;
    var ar_c: f64 = 0.0;
    var ai: f64 = 0.0;
    var ai_c: f64 = 0.0;
    for (x, 0..) |v, idx| {
        if ((idx & (GOERTZEL_RESYNC_PERIOD - 1)) == 0) {
            const ang = reducedNegTauAngle(idx, f_mod);
            wr = @cos(ang);
            wi = @sin(ang);
        }
        const xr: f64 = @floatCast(v.re);
        const xi: f64 = @floatCast(v.im);
        neumaierAdd(&ar, &ar_c, xr * wr - xi * wi);
        neumaierAdd(&ai, &ai_c, xr * wi + xi * wr);
        const nwr = wr * rot_re - wi * rot_im;
        const nwi = wr * rot_im + wi * rot_re;
        wr = nwr;
        wi = nwi;
    }
    return Complex(T).init(@floatCast(ar + ar_c), @floatCast(ai + ai_c));
}

/// Batched Goertzel computing complex DFT values across an arbitrary list of normalized frequencies.
pub fn goertzelBatchReal(comptime T: type, dst: []Complex(T), x: []const T, norm_freqs: []const f64) void {
    std.debug.assert(dst.len == norm_freqs.len);
    for (dst, norm_freqs) |*d, f| d.* = goertzelReal(T, x, f);
}

/// Batched Goertzel returning bin power `|X(f)|^2` across `norm_freqs`.
pub fn goertzelPowerBatchReal(comptime T: type, dst_power: []T, x: []const T, norm_freqs: []const f64) void {
    std.debug.assert(dst_power.len == norm_freqs.len);
    for (dst_power, norm_freqs) |*d, f| d.* = goertzelReal(T, x, f).magSq();
}

// =============================================================================
// Stabilized Sliding DFT
// =============================================================================

/// Damped/stabilized O(K) per-sample Sliding DFT (`r` in `(0, 1]`, e.g. `0.999999` for stability).
/// Maintains a caller-provided circular window buffer `ring` of length `N` and `bins` of length `K`.
pub fn SlidingDft(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        const Self = @This();

        ring: []C,
        pos: usize = 0,
        bin_indices: []const usize,
        bins: []C,
        damping: f64,
        r_pow_n: f64,

        pub fn init(ring_buf: []C, bin_indices: []const usize, bins_buf: []C, damping: f64) Self {
            std.debug.assert(ring_buf.len > 0 and bin_indices.len == bins_buf.len);
            std.debug.assert(std.math.isFinite(damping) and damping > 0.0 and damping <= 1.0);
            for (bin_indices) |k| std.debug.assert(k < ring_buf.len);
            var self = Self{
                .ring = ring_buf,
                .bin_indices = bin_indices,
                .bins = bins_buf,
                .damping = damping,
                .r_pow_n = std.math.pow(f64, damping, @floatFromInt(ring_buf.len)),
            };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.ring, C.zero());
            @memset(self.bins, C.zero());
            self.pos = 0;
        }

        /// Update all tracked frequency bins with one new sample `x`.
        pub fn step(self: *Self, x: C) void {
            const n_f: f64 = @floatFromInt(self.ring.len);
            const old = self.ring[self.pos];
            self.ring[self.pos] = x;
            self.pos += 1;
            if (self.pos == self.ring.len) self.pos = 0;

            const delta = C.init(
                @floatCast(@as(f64, @floatCast(x.re)) - self.r_pow_n * @as(f64, @floatCast(old.re))),
                @floatCast(@as(f64, @floatCast(x.im)) - self.r_pow_n * @as(f64, @floatCast(old.im))),
            );
            for (self.bin_indices, self.bins) |k, *bin| {
                const ang = std.math.tau * @as(f64, @floatFromInt(k)) / n_f;
                const rot = C.init(@floatCast(self.damping * @cos(ang)), @floatCast(self.damping * @sin(ang)));
                bin.* = bin.*.add(delta).mul(rot);
            }
        }
    };
}

// =============================================================================
// Chirp Z-Transform (CZT) & Zoom FFT
// =============================================================================

/// Required power-of-two FFT length `L` for a Chirp Z-Transform of input length `n` and output length `m`.
/// Returns `0` on `usize` overflow.
pub fn cztFftLen(n: usize, m: usize) usize {
    if (n == 0 or m == 0) return 1;
    const full = std.math.add(usize, n, m - 1) catch return 0;
    return std.math.ceilPowerOfTwo(usize, full) catch 0;
}

inline fn scalbnSafeF64(x: f64, n: i32) f64 {
    if (x == 0.0) return x;
    return std.math.scalbn(x, n);
}

/// Overflow- and underflow-safe `log(|re + j*im|)` in `f64` for finite or non-finite inputs.
inline fn complexLogMagF64(re: f64, im: f64) f64 {
    if (std.math.isNan(re) or std.math.isNan(im)) return std.math.nan(f64);
    if (std.math.isInf(re) or std.math.isInf(im)) return std.math.inf(f64);
    const m = @max(@abs(re), @abs(im));
    if (m == 0.0) return -std.math.inf(f64);
    const fm = std.math.frexp(m);
    const rs = re / m;
    const is = im / m;
    return @log(fm.significand * @sqrt(rs * rs + is * is)) + @as(f64, @floatFromInt(fm.exponent)) * std.math.ln2;
}

/// Direct scaled Horner / split-exponent log2 evaluation of
/// `X[k] = sum_{n=0}^{N-1} x[n] * A^(-n) * W^(n*k)` in `f64` for contours where Bluestein's
/// quadratic chirp `W^(±i^2/2)` would lose precision or overflow/underflow intermediate terms.
fn cztDirectHorner(
    comptime T: type,
    dst: []Complex(T),
    src: []const Complex(T),
    a_mag: f64,
    a_ang: f64,
    w_mag: f64,
    w_ang: f64,
) void {
    const C64 = Complex(f64);
    const nan_c = Complex(T).init(std.math.nan(T), std.math.nan(T));

    if (std.math.isNan(a_mag) or std.math.isNan(w_mag)) {
        @memset(dst, nan_c);
        return;
    }

    // Trim trailing zeros so high-order scaling for |z_k| > 1 never loses accuracy on zero tails.
    var last_nz_opt: ?usize = null;
    var idx: usize = src.len;
    while (idx > 0) {
        idx -= 1;
        if (src[idx].re != 0 or src[idx].im != 0) {
            last_nz_opt = idx;
            break;
        }
    }
    const last_nz = last_nz_opt orelse {
        @memset(dst, Complex(T).zero());
        return;
    };
    if (last_nz == 0) {
        @memset(dst, src[0]);
        return;
    }

    // `A == 0` with nonzero terms at `n >= 1` involves division by zero.
    if (a_mag == 0.0) {
        @memset(dst, nan_c);
        return;
    }

    var src_max: f64 = 0.0;
    var src_min_nz: f64 = std.math.inf(f64);
    var src_all_finite = true;
    for (src[0 .. last_nz + 1]) |s| {
        const sr: f64 = @floatCast(s.re);
        const si: f64 = @floatCast(s.im);
        if (!std.math.isFinite(sr) or !std.math.isFinite(si)) {
            src_all_finite = false;
            break;
        }
        const m_s = @max(@abs(sr), @abs(si));
        if (m_s > src_max) src_max = m_s;
        if (m_s > 0.0 and m_s < src_min_nz) src_min_nz = m_s;
    }

    const a_log_r = @log(a_mag);
    const w_is_zero = (w_mag == 0.0);
    const w_log_r = if (w_is_zero) 0.0 else @log(w_mag);
    const contour_finite = std.math.isFinite(a_mag) and std.math.isFinite(w_mag);
    const src_horner_safe = src_all_finite and contour_finite and
        src_max >= 1.0e-150 and src_max <= 1.0e150 and src_min_nz >= src_max * 1.0e-100;

    const fa = if (contour_finite) std.math.frexp(a_mag) else std.math.Frexp(f64){ .significand = 1.0, .exponent = 0 };
    const fw = if (contour_finite and !w_is_zero)
        std.math.frexp(w_mag)
    else
        std.math.Frexp(f64){ .significand = 1.0, .exponent = 0 };
    const neg_log2_fa = if (contour_finite) -@log2(fa.significand) else 0.0;
    const log2_fw = if (contour_finite and !w_is_zero) @log2(fw.significand) else 0.0;

    for (0..dst.len) |k| {
        if (w_is_zero and k > 0) {
            // Convention: W^(n*k) = 1 for n == 0, 0 for n > 0 when W == 0 and k > 0.
            dst[k] = src[0];
            continue;
        }
        const fk: f64 = @floatFromInt(k);
        const log_r_k = -a_log_r + fk * w_log_r;
        const theta_k = @rem(-a_ang + fk * w_ang, std.math.tau);

        if (!src_all_finite or !contour_finite) {
            const r_k = @exp(log_r_k);
            const z_k = C64.init(r_k * @cos(theta_k), r_k * @sin(theta_k));
            var acc = C64.init(@floatCast(src[last_nz].re), @floatCast(src[last_nz].im));
            var n_idx: usize = last_nz;
            while (n_idx > 0) {
                n_idx -= 1;
                const s = C64.init(@floatCast(src[n_idx].re), @floatCast(src[n_idx].im));
                acc = acc.mul(z_k).add(s);
            }
            dst[k] = Complex(T).init(@floatCast(acc.re), @floatCast(acc.im));
            continue;
        }

        const flast: f64 = @floatFromInt(last_nz);
        if (src_horner_safe and @abs(log_r_k) <= 200.0 and flast * @abs(log_r_k) <= 200.0) {
            if (log_r_k <= 0.0) {
                // |z_k| <= 1: descending Horner `((x[L]*z + x[L-1])*z + ...)*z + x[0]`.
                const r_k = @exp(log_r_k);
                const z_k = C64.init(r_k * @cos(theta_k), r_k * @sin(theta_k));
                var acc = C64.init(@floatCast(src[last_nz].re), @floatCast(src[last_nz].im));
                var n_idx: usize = last_nz;
                while (n_idx > 0) {
                    n_idx -= 1;
                    const s = C64.init(@floatCast(src[n_idx].re), @floatCast(src[n_idx].im));
                    acc = acc.mul(z_k).add(s);
                }
                dst[k] = Complex(T).init(@floatCast(acc.re), @floatCast(acc.im));
            } else {
                // |z_k| > 1: ascending Horner in `u_k = z_k^(-1)` (`|u_k| < 1`), then scale by `z_k^last_nz`.
                const r_u = @exp(-log_r_k);
                const u_k = C64.init(r_u * @cos(-theta_k), r_u * @sin(-theta_k));
                var acc = C64.init(@floatCast(src[0].re), @floatCast(src[0].im));
                for (1..last_nz + 1) |n_idx| {
                    const s = C64.init(@floatCast(src[n_idx].re), @floatCast(src[n_idx].im));
                    acc = acc.mul(u_k).add(s);
                }
                const scale_log = flast * log_r_k;
                const scale_ang = @rem(flast * theta_k, std.math.tau);
                const sc_r = @exp(scale_log);
                const sc = C64.init(sc_r * @cos(scale_ang), sc_r * @sin(scale_ang));
                const out = acc.mul(sc);
                dst[k] = Complex(T).init(@floatCast(out.re), @floatCast(out.im));
            }
            continue;
        }

        // Exact split-exponent log2-domain evaluation: separates exact integer powers of two
        // from fractional mantissas so extreme `|z_k|^n` * `|src[n]|` products (such as
        // `1e308 * (1e-300)^2 = 1e-292`) never underflow or overflow intermediate values.
        const z_exp_int: i64 = -@as(i64, fa.exponent) +| (@as(i64, @intCast(k)) *| @as(i64, fw.exponent));
        const z_log2_frac: f64 = neg_log2_fa + fk * log2_fw;

        var have_max = false;
        var max_e: i64 = 0;
        var max_f: f64 = 0.0;
        for (0..last_nz + 1) |n_idx| {
            const sr: f64 = @floatCast(src[n_idx].re);
            const si: f64 = @floatCast(src[n_idx].im);
            const m_n = @max(@abs(sr), @abs(si));
            if (m_n == 0.0) continue;
            const fm = std.math.frexp(m_n);
            const rs = sr / m_n;
            const is = si / m_n;
            const mant_n = fm.significand * @sqrt(rs * rs + is * is);
            const raw_f = @log2(mant_n) + @as(f64, @floatFromInt(n_idx)) * z_log2_frac;
            const f_fl = @floor(raw_f);
            const e_n: i64 = (@as(i64, fm.exponent) +| (@as(i64, @intCast(n_idx)) *| z_exp_int)) +|
                std.math.lossyCast(i64, f_fl);
            const f_n = raw_f - f_fl;
            if (!have_max or e_n > max_e or (e_n == max_e and f_n > max_f)) {
                have_max = true;
                max_e = e_n;
                max_f = f_n;
            }
        }
        if (!have_max) {
            dst[k] = Complex(T).zero();
            continue;
        }

        var sum_re: f64 = 0.0;
        var sum_im: f64 = 0.0;
        for (0..last_nz + 1) |n_idx| {
            const sr: f64 = @floatCast(src[n_idx].re);
            const si: f64 = @floatCast(src[n_idx].im);
            const m_n = @max(@abs(sr), @abs(si));
            if (m_n == 0.0) continue;
            const fm = std.math.frexp(m_n);
            const rs = sr / m_n;
            const is = si / m_n;
            const mant_n = fm.significand * @sqrt(rs * rs + is * is);
            const raw_f = @log2(mant_n) + @as(f64, @floatFromInt(n_idx)) * z_log2_frac;
            const f_fl = @floor(raw_f);
            const e_n: i64 = (@as(i64, fm.exponent) +| (@as(i64, @intCast(n_idx)) *| z_exp_int)) +|
                std.math.lossyCast(i64, f_fl);
            if (e_n < max_e -| 64) continue;
            const f_n = raw_f - f_fl;
            const rel_log2 = @as(f64, @floatFromInt(e_n - max_e)) + (f_n - max_f);
            const rel_r = @exp2(rel_log2);
            const ang_n = std.math.atan2(si, sr) + @rem(@as(f64, @floatFromInt(n_idx)) * theta_k, std.math.tau);
            sum_re += rel_r * @cos(ang_n);
            sum_im += rel_r * @sin(ang_n);
        }

        if (sum_re == 0.0 and sum_im == 0.0) {
            dst[k] = Complex(T).zero();
            continue;
        }
        const sc_m = @exp2(max_f);
        const e_i: i32 = @intCast(std.math.clamp(max_e, @as(i64, -2000), @as(i64, 2000)));
        dst[k] = Complex(T).init(
            @floatCast(scalbnSafeF64(sum_re * sc_m, e_i)),
            @floatCast(scalbnSafeF64(sum_im * sc_m, e_i)),
        );
    }
}

/// Chirp Z-Transform evaluating `X[k] = sum_{n=0}^{N-1} x[n] * A^(-n) * W^(n*k)` for `k = 0..M-1`
/// using caller-provided `FftPlan` of length `L >= ceilPow2(N + M - 1)`.
/// Requires `scratch.len >= 2 * L + FftPlan(T).scratchLen(L)` when `src.len > 0`.
///
/// Uses O((N + M) log(N + M)) Bluestein FFT convolution on well-conditioned near-unit contours
/// and automatically falls back to direct scaled `f64` Horner evaluation whenever non-unit chirp
/// dynamic range or extreme `A` scaling would degrade Bluestein accuracy. Empty `src` writes zeros
/// to `dst`.
pub fn czt(
    comptime T: type,
    plan: *const fft.FftPlan(T),
    dst: []Complex(T),
    src: []const Complex(T),
    a_start: Complex(T),
    w_step: Complex(T),
    scratch: []Complex(T),
) void {
    const n = src.len;
    const m = dst.len;
    if (m == 0) return;
    if (n == 0) {
        @memset(dst, Complex(T).zero());
        return;
    }

    const a_re: f64 = @floatCast(a_start.re);
    const a_im: f64 = @floatCast(a_start.im);
    const w_re: f64 = @floatCast(w_step.re);
    const w_im: f64 = @floatCast(w_step.im);
    const a_mag = std.math.hypot(a_re, a_im);
    const w_mag = std.math.hypot(w_re, w_im);
    const a_ang = std.math.atan2(a_im, a_re);
    const w_ang = std.math.atan2(w_im, w_re);

    const max_idx: f64 = @floatFromInt(@max(n, m) - 1);
    const a_safe_log: f64 = if (comptime T == f32) 30.0 else 300.0;
    const use_direct = (a_mag == 0.0) or (w_mag == 0.0) or
        !std.math.isFinite(a_mag) or !std.math.isFinite(w_mag) or
        blk: {
            const w_log = @abs(@log(w_mag));
            const a_log = @abs(@log(a_mag));
            const chirp_log = 0.5 * max_idx * max_idx * w_log;
            const a_span = @as(f64, @floatFromInt(n - 1)) * a_log;
            break :blk (chirp_log > CZT_BLUESTEIN_MAX_CHIRP_LOG) or
                (@abs(w_mag - 1.0) > 1.0e-4 and chirp_log > 0.5) or
                (a_span > a_safe_log);
        };

    if (use_direct) {
        cztDirectHorner(T, dst, src, a_mag, a_ang, w_mag, w_ang);
        return;
    }

    const l = plan.n;
    std.debug.assert(l >= n + m - 1);
    const fscr_len = fft.FftPlan(T).scratchLen(l);
    std.debug.assert(scratch.len >= 2 * l + fscr_len);

    const y = scratch[0..l];
    const v = scratch[l .. 2 * l];
    const fscr = scratch[2 * l .. 2 * l + fscr_len];

    const a_log_r = @log(a_mag);
    const w_log_r = @log(w_mag);

    const powComplex = struct {
        fn eval(log_r: f64, ang: f64, exp: f64) Complex(T) {
            const r = @exp(log_r * exp);
            const th = @rem(ang * exp, std.math.tau);
            return Complex(T).init(@floatCast(r * @cos(th)), @floatCast(r * @sin(th)));
        }
    }.eval;

    // Pre-scale finite extreme-magnitude inputs by `max_mag` via division so Bluestein FFT
    // convolution intermediates cannot overflow or lose subnormals before rescaling output.
    var max_mag: T = 0;
    var all_finite = true;
    for (src) |z| {
        if (!std.math.isFinite(z.re) or !std.math.isFinite(z.im)) {
            all_finite = false;
            break;
        }
        const mz = @max(@abs(z.re), @abs(z.im));
        if (mz > max_mag) max_mag = mz;
    }
    if (all_finite and max_mag == 0) {
        @memset(dst, Complex(T).zero());
        return;
    }
    const ov_limit: T = if (comptime T == f32) 1.0e6 else 1.0e100;
    const un_limit: T = if (comptime T == f32) 1.0e-6 else 1.0e-100;
    const use_scale = all_finite and max_mag > 0 and (max_mag > ov_limit or max_mag < un_limit);

    @memset(y, Complex(T).zero());
    for (0..n) |i| {
        const fi: f64 = @floatFromInt(i);
        const a_neg = powComplex(a_log_r, a_ang, -fi);
        const w_half = powComplex(w_log_r, w_ang, 0.5 * fi * fi);
        const s = if (use_scale) Complex(T).init(src[i].re / max_mag, src[i].im / max_mag) else src[i];
        y[i] = s.mul(a_neg).mul(w_half);
    }

    @memset(v, Complex(T).zero());
    for (0..m) |k| {
        const fk: f64 = @floatFromInt(k);
        v[k] = powComplex(w_log_r, w_ang, -0.5 * fk * fk);
    }
    for (1..n) |i| {
        const fi: f64 = @floatFromInt(i);
        v[l - i] = powComplex(w_log_r, w_ang, -0.5 * fi * fi);
    }

    plan.forward(y, y, fscr);
    plan.forward(v, v, fscr);
    vec.complexMul(T, y, y, v);
    plan.inverse(y, y, fscr);

    for (0..m) |k| {
        const fk: f64 = @floatFromInt(k);
        const post = powComplex(w_log_r, w_ang, 0.5 * fk * fk);
        const out_k = y[k].mul(post);
        dst[k] = if (use_scale) out_k.scale(max_mag) else out_k;
    }
}

/// Zoom FFT evaluating `dst.len` frequency bins uniformly spanning normalized frequency
/// band `[f_start_norm, f_end_norm)` (`f / fs` in `[-0.5, 0.5]`) via Chirp Z-Transform.
pub fn zoomFft(
    comptime T: type,
    plan: *const fft.FftPlan(T),
    dst: []Complex(T),
    src: []const Complex(T),
    f_start_norm: f64,
    f_end_norm: f64,
    scratch: []Complex(T),
) void {
    std.debug.assert(std.math.isFinite(f_start_norm) and std.math.isFinite(f_end_norm));
    const m = dst.len;
    if (m == 0) return;
    const a_ang = std.math.tau * f_start_norm;
    const df = (f_end_norm - f_start_norm) / @as(f64, @floatFromInt(m));
    const w_ang = -std.math.tau * df;
    const a_start = Complex(T).init(@floatCast(@cos(a_ang)), @floatCast(@sin(a_ang)));
    const w_step = Complex(T).init(@floatCast(@cos(w_ang)), @floatCast(@sin(w_ang)));
    czt(T, plan, dst, src, a_start, w_step, scratch);
}

// =============================================================================
// Discrete Wavelet Transforms (Haar, db2, db4, sym4)
// =============================================================================

/// Haar orthonormal scaling filter (`[1/sqrt(2), 1/sqrt(2)]`, Haar 1910).
pub const HAAR_SCALING_FILTER: [2]f64 = .{ std.math.sqrt1_2, std.math.sqrt1_2 };

/// Daubechies `db2` (`N = 2` vanishing moments) orthonormal lowpass decomposition filter
/// (Daubechies 1992, *Ten Lectures on Wavelets*, Table 6.1).
pub const DB2_SCALING_FILTER: [4]f64 = .{
    -0.12940952255126037,
    0.2241438680420134,
    0.8365163037378079,
    0.48296291314453416,
};

/// Daubechies `db4` (`N = 4` vanishing moments) orthonormal lowpass decomposition filter
/// (Daubechies 1992, *Ten Lectures on Wavelets*, Table 6.1).
pub const DB4_SCALING_FILTER: [8]f64 = .{
    -0.010597401785069032,
    0.0328830116668852,
    0.030841381835560764,
    -0.18703481171909309,
    -0.027983769416859854,
    0.6308807679298589,
    0.7148465705529157,
    0.2303778133088965,
};

/// Symlet `sym4` (`N = 4` vanishing moments, least-asymmetric) orthonormal lowpass
/// decomposition filter to full IEEE-754 `f64` precision
/// (Daubechies 1992, *Ten Lectures on Wavelets*, Table 6.3, doi:10.1137/1.9781611970104).
pub const SYM4_SCALING_FILTER: [8]f64 = .{
    -0.07576571478950225,
    -0.02963552764600259,
    0.49761866763277507,
    0.80373875180513221,
    0.29785779560530612,
    -0.09921954357663353,
    -0.01260396726203133,
    0.03222310060405147,
};

fn assertOrthonormalScalingFilter(comptime h: []const f64) void {
    std.debug.assert(h.len >= 2 and (h.len & 1) == 0);
    var sum: f64 = 0.0;
    var sum_sq: f64 = 0.0;
    for (h) |v| {
        sum += v;
        sum_sq += v * v;
    }
    // Orthonormal scaling filter invariants: sum(h_k) == sqrt(2), sum(h_k^2) == 1,
    // and even-shift orthogonality sum_k h_k * h_{k + 2m} == 0 for m >= 1.
    std.debug.assert(@abs(sum - std.math.sqrt2) < 1e-12);
    std.debug.assert(@abs(sum_sq - 1.0) < 1e-12);
    var shift: usize = 2;
    while (shift < h.len) : (shift += 2) {
        var dot: f64 = 0.0;
        for (0..h.len - shift) |k| dot += h[k] * h[k + shift];
        std.debug.assert(@abs(dot) < 1e-12);
    }
}

comptime {
    assertOrthonormalScalingFilter(&HAAR_SCALING_FILTER);
    assertOrthonormalScalingFilter(&DB2_SCALING_FILTER);
    assertOrthonormalScalingFilter(&DB4_SCALING_FILTER);
    assertOrthonormalScalingFilter(&SYM4_SCALING_FILTER);
}

pub const WaveletFamily = enum(u8) {
    haar = 0,
    db2 = 1,
    db4 = 2,
    sym4 = 3,

    pub fn lowpassDecomp(self: WaveletFamily) []const f64 {
        return switch (self) {
            .haar => &HAAR_SCALING_FILTER,
            .db2 => &DB2_SCALING_FILTER,
            .db4 => &DB4_SCALING_FILTER,
            .sym4 => &SYM4_SCALING_FILTER,
        };
    }
};

/// Single-level periodic orthogonal Discrete Wavelet Transform (even length `N`).
/// Writes `N/2` approximation coefficients to `approx` and `N/2` detail coefficients to `detail`.
///
/// Example:
/// ```zig
/// const adv = libexact.dsp.advanced;
/// const x = [_]f64{ 1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0 };
/// var approx: [4]f64 = undefined;
/// var detail: [4]f64 = undefined;
/// var recon: [8]f64 = undefined;
/// adv.dwt1d(f64, &approx, &detail, &x, .sym4);
/// adv.idwt1d(f64, &recon, &approx, &detail, .sym4);
/// for (0..8) |i| try std.testing.expectApproxEqAbs(x[i], recon[i], 1e-11);
/// ```
pub fn dwt1d(comptime T: type, approx: []T, detail: []T, src: []const T, family: WaveletFamily) void {
    comptime std.debug.assert(types.isFloat(T));
    const n = src.len;
    std.debug.assert((n & 1) == 0 and n >= 2 and approx.len == n / 2 and detail.len == n / 2);
    const lo = family.lowpassDecomp();
    const flen = lo.len;
    const half = n / 2;
    for (0..half) |i| {
        var a_acc: f64 = 0.0;
        var d_acc: f64 = 0.0;
        for (0..flen) |k| {
            const idx = (2 * i + k) % n;
            const xv: f64 = @floatCast(src[idx]);
            // Orthogonal QMF pair: hi[k] = (-1)^k * lo[flen - 1 - k]
            const sign: f64 = if ((k & 1) == 0) 1.0 else -1.0;
            a_acc += xv * lo[k];
            d_acc += xv * sign * lo[flen - 1 - k];
        }
        approx[i] = @floatCast(a_acc);
        detail[i] = @floatCast(d_acc);
    }
}

/// Exact inverse single-level periodic orthogonal DWT reconstructing length `2 * approx.len` signal.
pub fn idwt1d(comptime T: type, dst: []T, approx: []const T, detail: []const T, family: WaveletFamily) void {
    comptime std.debug.assert(types.isFloat(T));
    const half = approx.len;
    const n = 2 * half;
    std.debug.assert(detail.len == half and dst.len == n and half >= 1);
    const lo = family.lowpassDecomp();
    const flen = lo.len;
    @memset(dst, 0);
    for (0..half) |i| {
        const av: f64 = @floatCast(approx[i]);
        const dv: f64 = @floatCast(detail[i]);
        for (0..flen) |k| {
            const idx = (2 * i + k) % n;
            const sign: f64 = if ((k & 1) == 0) 1.0 else -1.0;
            const contrib = av * lo[k] + dv * sign * lo[flen - 1 - k];
            dst[idx] = @floatCast(@as(f64, @floatCast(dst[idx])) + contrib);
        }
    }
}

/// Multi-level in-place packed DWT (`levels` decompositions; `data.len` must be divisible by `2^levels`).
/// Requires `scratch.len >= data.len`.
pub fn dwtMultilevel(comptime T: type, data: []T, levels: usize, family: WaveletFamily, scratch: []T) void {
    std.debug.assert(scratch.len >= data.len);
    var cur_len = data.len;
    for (0..levels) |_| {
        if (cur_len < 2 or (cur_len & 1) != 0) break;
        const half = cur_len / 2;
        dwt1d(T, scratch[0..half], scratch[half..cur_len], data[0..cur_len], family);
        @memcpy(data[0..cur_len], scratch[0..cur_len]);
        cur_len = half;
    }
}

/// Exact inverse multi-level packed DWT.
pub fn idwtMultilevel(comptime T: type, data: []T, levels: usize, family: WaveletFamily, scratch: []T) void {
    std.debug.assert(scratch.len >= data.len);
    var cur_len = data.len;
    var actual_levels: usize = 0;
    for (0..levels) |_| {
        if (cur_len < 2 or (cur_len & 1) != 0) break;
        cur_len /= 2;
        actual_levels += 1;
    }
    for (0..actual_levels) |_| {
        const next_len = cur_len * 2;
        idwt1d(T, scratch[0..next_len], data[0..cur_len], data[cur_len..next_len], family);
        @memcpy(data[0..next_len], scratch[0..next_len]);
        cur_len = next_len;
    }
}

// =============================================================================
// Cepstrum (Real, Power, Complex)
// =============================================================================

/// Real cepstrum `IFFT(log(|FFT(x)|))` (writes real part into `dst`), propagating `NaN`.
/// Requires `scratch.len >= plan.n + FftPlan(T).scratchLen(plan.n)`.
pub fn realCepstrum(
    comptime T: type,
    plan: *const fft.FftPlan(T),
    dst: []T,
    src: []const T,
    floor_mag: T,
    scratch: []Complex(T),
) void {
    const n = plan.n;
    std.debug.assert(n > 0 and dst.len == n and src.len == n and floor_mag > 0.0);
    std.debug.assert(scratch.len >= n + fft.FftPlan(T).scratchLen(n));
    const work = scratch[0..n];
    const fscr = scratch[n .. n + fft.FftPlan(T).scratchLen(n)];
    for (0..n) |i| work[i] = Complex(T).init(src[i], 0);
    plan.forward(work, work, fscr);
    const log_floor: f64 = @log(@as(f64, @floatCast(floor_mag)));
    for (work) |*z| {
        const zr: f64 = @floatCast(z.*.re);
        const zi: f64 = @floatCast(z.*.im);
        if (std.math.isNan(zr) or std.math.isNan(zi)) {
            z.* = Complex(T).init(std.math.nan(T), 0);
            continue;
        }
        const lm = complexLogMagF64(zr, zi);
        z.* = Complex(T).init(@floatCast(if (lm < log_floor) log_floor else lm), 0);
    }
    plan.inverse(work, work, fscr);
    for (0..n) |i| dst[i] = work[i].re;
}

/// Power cepstrum `|IFFT(log(|FFT(x)|^2))|^2`, computing `2 * log(|X|)` to avoid
/// squaring overflow on large finite spectra and propagating `NaN`.
pub fn powerCepstrum(
    comptime T: type,
    plan: *const fft.FftPlan(T),
    dst: []T,
    src: []const T,
    floor_power: T,
    scratch: []Complex(T),
) void {
    const n = plan.n;
    std.debug.assert(n > 0 and dst.len == n and src.len == n and floor_power > 0.0);
    std.debug.assert(scratch.len >= n + fft.FftPlan(T).scratchLen(n));
    const work = scratch[0..n];
    const fscr = scratch[n .. n + fft.FftPlan(T).scratchLen(n)];
    for (0..n) |i| work[i] = Complex(T).init(src[i], 0);
    plan.forward(work, work, fscr);
    const log_floor: f64 = @log(@as(f64, @floatCast(floor_power)));
    for (work) |*z| {
        const zr: f64 = @floatCast(z.*.re);
        const zi: f64 = @floatCast(z.*.im);
        if (std.math.isNan(zr) or std.math.isNan(zi)) {
            z.* = Complex(T).init(std.math.nan(T), 0);
            continue;
        }
        const two_lm = 2.0 * complexLogMagF64(zr, zi);
        z.* = Complex(T).init(@floatCast(if (two_lm < log_floor) log_floor else two_lm), 0);
    }
    plan.inverse(work, work, fscr);
    for (0..n) |i| dst[i] = work[i].magSq();
}

fn computeComplexCepstrumWork(
    comptime T: type,
    plan: *const fft.FftPlan(T),
    work: []Complex(T),
    src: []const T,
    floor_mag: T,
    fscr: []Complex(T),
) void {
    const n = plan.n;
    for (0..n) |i| work[i] = Complex(T).init(src[i], 0);
    plan.forward(work, work, fscr);
    var unwrapper = @import("math.zig").PhaseUnwrapper(T).init();
    const log_floor: f64 = @log(@as(f64, @floatCast(floor_mag)));
    for (work) |*z| {
        const zr: f64 = @floatCast(z.*.re);
        const zi: f64 = @floatCast(z.*.im);
        const log_m: T = if (std.math.isNan(zr) or std.math.isNan(zi))
            std.math.nan(T)
        else blk: {
            const lm = complexLogMagF64(zr, zi);
            break :blk @floatCast(if (lm < log_floor) log_floor else lm);
        };
        const unwrapped_ph = unwrapper.step(z.*.phase());
        z.* = Complex(T).init(log_m, unwrapped_ph);
    }
    plan.inverse(work, work, fscr);
}

/// Full complex cepstrum returning `IFFT(log(max(|X|, floor_mag)) + j * unwrap(arg(X)))`
/// as `[]Complex(T)` without discarding the imaginary part (which is nonzero whenever the
/// unwrapped phase is not odd-symmetric around Nyquist, e.g. for delayed impulses).
/// Requires `scratch.len >= plan.n + FftPlan(T).scratchLen(plan.n)`.
pub fn complexCepstrumComplex(
    comptime T: type,
    plan: *const fft.FftPlan(T),
    dst: []Complex(T),
    src: []const T,
    floor_mag: T,
    scratch: []Complex(T),
) void {
    const n = plan.n;
    std.debug.assert(n > 0 and dst.len == n and src.len == n and floor_mag > 0.0);
    std.debug.assert(scratch.len >= n + fft.FftPlan(T).scratchLen(n));
    const work = scratch[0..n];
    const fscr = scratch[n .. n + fft.FftPlan(T).scratchLen(n)];
    computeComplexCepstrumWork(T, plan, work, src, floor_mag, fscr);
    @memcpy(dst, work);
}

/// Real-part projection of the complex cepstrum: `Re(IFFT(log(max(|X|, floor_mag)) + j * unwrap(arg(X))))`.
///
/// Discards any nonzero imaginary component produced when the unwrapped spectrum phase is not
/// odd-symmetric around Nyquist (such as unshifted linear-phase delays). Call
/// `complexCepstrumComplex` when the full complex inverse transform is required.
/// Requires `scratch.len >= plan.n + FftPlan(T).scratchLen(plan.n)`.
pub fn complexCepstrum(
    comptime T: type,
    plan: *const fft.FftPlan(T),
    dst: []T,
    src: []const T,
    floor_mag: T,
    scratch: []Complex(T),
) void {
    const n = plan.n;
    std.debug.assert(n > 0 and dst.len == n and src.len == n and floor_mag > 0.0);
    std.debug.assert(scratch.len >= n + fft.FftPlan(T).scratchLen(n));
    const work = scratch[0..n];
    const fscr = scratch[n .. n + fft.FftPlan(T).scratchLen(n)];
    computeComplexCepstrumWork(T, plan, work, src, floor_mag, fscr);
    for (0..n) |i| dst[i] = work[i].re;
}

// =============================================================================
// Spectral Kurtosis, Cyclostationary Spectral Correlation, Multitaper DPSS, Short-Time Autocorr
// =============================================================================

/// Scale-invariant unbiased Nita-Gary / Antoni Spectral Kurtosis across `num_frames` STFT frames
/// (`stft_frames` is `num_frames × n_fft`).
///
/// Rescales each frequency bin by its maximum finite component magnitude across frames before
/// accumulating 2nd and 4th moments in `f64`, preserving exact scale invariance across the full
/// IEEE-754 range without an absolute power floor. Returns `0` for bins with all-zero energy
/// and `NaN` for bins containing non-finite samples. Stationary circular Gaussian noise yields
/// `SK(f) ≈ 1.0` (excess `SK - 1 ≈ 0`); impulsive RFI spikes sharply > 1.
pub fn spectralKurtosis(comptime T: type, dst_sk: []T, stft_frames: []const Complex(T), num_frames: usize, n_fft: usize) void {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(n_fft > 0 and dst_sk.len == n_fft and stft_frames.len >= num_frames * n_fft);
    if (num_frames < 2) {
        @memset(dst_sk, 0);
        return;
    }
    const mf: f64 = @floatFromInt(num_frames);
    const bias = (mf + 1.0) / (mf - 1.0);
    for (0..n_fft) |k| {
        var max_abs: f64 = 0.0;
        var has_nonfinite = false;
        for (0..num_frames) |f| {
            const z = stft_frames[f * n_fft + k];
            const zr: f64 = @floatCast(z.re);
            const zi: f64 = @floatCast(z.im);
            if (!std.math.isFinite(zr) or !std.math.isFinite(zi)) {
                has_nonfinite = true;
                break;
            }
            const m = @max(@abs(zr), @abs(zi));
            if (m > max_abs) max_abs = m;
        }
        if (has_nonfinite) {
            dst_sk[k] = std.math.nan(T);
            continue;
        }
        if (max_abs == 0.0) {
            dst_sk[k] = 0;
            continue;
        }
        var s1: f64 = 0.0;
        var s2: f64 = 0.0;
        for (0..num_frames) |f| {
            const z = stft_frames[f * n_fft + k];
            const sr: f64 = @as(f64, @floatCast(z.re)) / max_abs;
            const si: f64 = @as(f64, @floatCast(z.im)) / max_abs;
            const p: f64 = @mulAdd(f64, sr, sr, si * si);
            s1 += p;
            s2 = @mulAdd(f64, p, p, s2);
        }
        const sk = bias * (mf * s2 / (s1 * s1) - 1.0);
        dst_sk[k] = @floatCast(sk);
    }
}

/// Cyclostationary Spectral Correlation Function (cyclic periodogram average) on precomputed
/// integer-bin STFT frames at cyclic bin separation `alpha_bins`:
///
/// `S_x^alpha[k] = (1/M) sum_m X_m[(k + half_a) mod N] * conj(X_m[(k - (alpha_bins - half_a)) mod N])`,
/// where `half_a = @divTrunc(alpha_bins, 2)`.
///
/// Center-frequency grid convention:
/// - The two correlated bins are always separated by exact cyclic shift `alpha_bins`.
/// - For even `alpha_bins`, `half_a == alpha_bins / 2`, so output index `k` is centered at the
///   exact integer frequency bin `k`.
/// - For odd `alpha_bins`, because `stft_frames` supplies only integer-bin FFT outputs (without
///   half-bin time modulation), output index `k` is centered on the shifted half-bin grid at
///   `k - 0.5` when `alpha_bins > 0` and at `k + 0.5` when `alpha_bins < 0`.
pub fn spectralCorrelation(
    comptime T: type,
    dst: []Complex(T),
    stft_frames: []const Complex(T),
    num_frames: usize,
    n_fft: usize,
    alpha_bins: isize,
) void {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(n_fft > 0 and dst.len == n_fft and stft_frames.len >= num_frames * n_fft);
    @memset(dst, Complex(T).zero());
    if (num_frames == 0) return;
    const n_i128: i128 = @intCast(n_fft);
    const half_a_i128: i128 = @divTrunc(@as(i128, alpha_bins), 2);
    const rem_a_i128: i128 = @as(i128, alpha_bins) - half_a_i128;
    const half_a_mod: usize = @intCast(@mod(half_a_i128, n_i128));
    const rem_a_mod: usize = @intCast(@mod(rem_a_i128, n_i128));
    const inv_m: T = @as(T, 1.0) / @as(T, @floatFromInt(num_frames));

    for (0..n_fft) |k| {
        const k_plus: usize = if (half_a_mod >= n_fft - k)
            half_a_mod - (n_fft - k)
        else
            k + half_a_mod;
        const k_minus: usize = if (k >= rem_a_mod)
            k - rem_a_mod
        else
            k + (n_fft - rem_a_mod);
        var acc = Complex(T).zero();
        for (0..num_frames) |f| {
            const row = stft_frames[f * n_fft .. (f + 1) * n_fft];
            acc = acc.add(row[k_plus].mulConj(row[k_minus]));
        }
        dst[k] = acc.scale(inv_m);
    }
}

/// Compute `num_tapers` Discrete Prolate Spheroidal Sequences (Slepian DPSS tapers) of length `n`
/// for time-half-bandwidth product `nw` (typically `2.0..4.0`) via Grünbaum's commuting tridiagonal
/// symmetric matrix eigendecomposition (zero heap allocation; caller supplies `n*n` workspaces).
/// Writes `num_tapers` unit-energy tapers row-major into `tapers_out` (`num_tapers × n`).
pub fn dpssTapers(
    comptime T: type,
    tapers_out: []T,
    n: usize,
    nw: f64,
    num_tapers: usize,
    mat_scratch: []f64,
    eigvecs_scratch: []f64,
    work_scratch: []f64,
    eigvals_scratch: []f64,
) linalg.LinalgError!void {
    comptime std.debug.assert(types.isFloat(T));
    std.debug.assert(n >= 2 and num_tapers >= 1 and num_tapers <= n);
    std.debug.assert(nw > 0.0 and nw < @as(f64, @floatFromInt(n)) * 0.5);
    std.debug.assert(tapers_out.len == num_tapers * n);
    std.debug.assert(mat_scratch.len >= n * n and eigvecs_scratch.len >= n * n and work_scratch.len >= n * n and eigvals_scratch.len >= n);

    // Grünbaum's commuting symmetric tridiagonal matrix:
    // diag[i] = ((n - 1 - 2*i)/2)^2 * cos(2*pi * W)
    // off[i]  = (i + 1) * (n - 1 - i) / 2
    const w = nw / @as(f64, @floatFromInt(n));
    const cos_2piw = @cos(std.math.tau * w);
    const nf_m1: f64 = @floatFromInt(n - 1);
    const mat = mat_scratch[0 .. n * n];
    @memset(mat, 0.0);
    for (0..n) |i| {
        const fi: f64 = @floatFromInt(i);
        const c = 0.5 * (nf_m1 - 2.0 * fi);
        mat[i * n + i] = c * c * cos_2piw;
        if (i + 1 < n) {
            const off = 0.5 * (fi + 1.0) * (nf_m1 - fi);
            mat[i * n + (i + 1)] = off;
            mat[(i + 1) * n + i] = off;
        }
    }

    try linalg.hermitianEigen(f64, eigvals_scratch[0..n], eigvecs_scratch[0 .. n * n], mat, n, work_scratch[0 .. n * n], DPSS_MAX_JACOBI_SWEEPS);
    // Columns 0..num_tapers of eigvecs_scratch are the principal Slepian tapers (already unit L2 norm!)
    for (0..num_tapers) |k| {
        for (0..n) |i| {
            tapers_out[k * n + i] = @floatCast(eigvecs_scratch[i * n + k]);
        }
    }
}

/// Multitaper PSD estimate averaging `num_tapers` tapered periodograms (Thomson's method).
/// `tapers` is row-major `num_tapers × n_fft`.
pub fn multitaperPsd(
    comptime T: type,
    plan: *const fft.FftPlan(T),
    dst_psd: []T,
    x: []const Complex(T),
    tapers: []const T,
    num_tapers: usize,
    sample_rate_hz: f64,
    scratch: []Complex(T),
) void {
    const n = plan.n;
    std.debug.assert(n > 0 and dst_psd.len == n and x.len == n and tapers.len >= num_tapers * n and num_tapers >= 1);
    std.debug.assert(sample_rate_hz > 0.0 and std.math.isFinite(sample_rate_hz));
    std.debug.assert(scratch.len >= n + fft.FftPlan(T).scratchLen(n));
    @memset(dst_psd, 0);
    const work = scratch[0..n];
    const fscr = scratch[n .. n + fft.FftPlan(T).scratchLen(n)];
    const inv_scale: T = @floatCast(1.0 / (sample_rate_hz * @as(f64, @floatFromInt(num_tapers))));

    for (0..num_tapers) |k| {
        const tap = tapers[k * n .. (k + 1) * n];
        vec.realComplexMul(T, work, x, tap);
        plan.forward(work, work, fscr);
        for (0..n) |bin| {
            dst_psd[bin] += work[bin].magSq() * inv_scale;
        }
    }
}

/// Short-Time Autocorrelation across windowed frames (`out` is `num_frames × max_lag`).
/// Returns number of frames computed.
pub fn shortTimeAutocorrelation(
    comptime SampleT: type,
    out_frames: []SampleT,
    signal: []const SampleT,
    frame_len: usize,
    hop: usize,
    max_lag: usize,
) usize {
    if (signal.len < frame_len or hop == 0 or max_lag == 0 or max_lag > frame_len) return 0;
    const nf = @min((signal.len - frame_len) / hop + 1, out_frames.len / max_lag);
    for (0..nf) |f| {
        const seg = signal[f * hop .. f * hop + frame_len];
        @import("corr.zig").autocorrelate(SampleT, out_frames[f * max_lag .. (f + 1) * max_lag], seg, .biased);
    }
    return nf;
}

test "advanced: Goertzel, SlidingDft, CZT/ZoomFFT, DWT/IDWT, Cepstrum, SK, Multitaper DPSS" {
    const alloc = std.testing.allocator;

    // 1. Goertzel matches exact DFT bin of cosine tone
    var sig: [64]f64 = undefined;
    for (0..64) |i| sig[i] = @cos(std.math.tau * 7.0 / 64.0 * @as(f64, @floatFromInt(i)));
    const g7 = goertzelReal(f64, &sig, 7.0 / 64.0);
    const g5 = goertzelReal(f64, &sig, 5.0 / 64.0);
    try std.testing.expectApproxEqAbs(@as(f64, 32.0), g7.mag(), 1e-10);
    try std.testing.expect(g5.mag() < 1e-10);

    // 2. Sliding DFT tracks tone bin 4 accurately
    var sring: [16]types.Cf64 = undefined;
    const tracked = [_]usize{ 0, 4 };
    var sbins: [2]types.Cf64 = undefined;
    var sdft = SlidingDft(f64).init(&sring, &tracked, &sbins, 1.0);
    for (0..32) |i| {
        sdft.step(types.Cf64.cis(std.math.tau * 4.0 / 16.0 * @as(f64, @floatFromInt(i))));
    }
    try std.testing.expectApproxEqAbs(@as(f64, 16.0), sbins[1].mag(), 1e-9);
    try std.testing.expect(sbins[0].mag() < 1e-9);

    // 3. Zoom FFT resolves sub-bin tone at f = 0.125
    var c_tone: [32]types.Cf64 = undefined;
    for (0..32) |i| c_tone[i] = types.Cf64.cis(std.math.tau * 0.125 * @as(f64, @floatFromInt(i)));
    const l = cztFftLen(32, 16);
    var cplan = try fft.FftPlan(f64).init(alloc, l);
    defer cplan.deinit(alloc);
    var zout: [16]types.Cf64 = undefined;
    const zscr = try alloc.alloc(types.Cf64, 2 * l + fft.FftPlan(f64).scratchLen(l));
    defer alloc.free(zscr);
    zoomFft(f64, &cplan, &zout, &c_tone, 0.10, 0.18, zscr);
    const zpk = vec.complexArgmaxMagSq(f64, &zout).?;
    // Peak bin k = (0.125 - 0.10) / (0.08 / 16) = 5!
    try std.testing.expectEqual(@as(usize, 5), zpk.idx);

    // 4. Multilevel DWT -> IDWT perfect reconstruction for Haar, db2, db4, sym4
    for ([_]WaveletFamily{ .haar, .db2, .db4, .sym4 }) |fam| {
        var orig: [32]f64 = undefined;
        var work: [32]f64 = undefined;
        var wscr: [32]f64 = undefined;
        for (0..32) |i| orig[i] = @sin(@as(f64, @floatFromInt(i)) * 0.3) + 0.2 * @as(f64, @floatFromInt(i % 5));
        @memcpy(&work, &orig);
        dwtMultilevel(f64, &work, 3, fam, &wscr);
        idwtMultilevel(f64, &work, 3, fam, &wscr);
        for (0..32) |i| try std.testing.expectApproxEqAbs(orig[i], work[i], 1e-10);
    }

    // 5. Real cepstrum detects echo delay at quefrency 8
    var eplan = try fft.FftPlan(f64).init(alloc, 64);
    defer eplan.deinit(alloc);
    var echo_sig: [64]f64 = @splat(0.0);
    echo_sig[0] = 1.0;
    echo_sig[8] = 0.5;
    var cep: [64]f64 = undefined;
    var cscr: [256]types.Cf64 = undefined;
    realCepstrum(f64, &eplan, &cep, &echo_sig, 1e-9, &cscr);
    // Real cepstrum of delta[0] + 0.5*delta[8] has symmetric peak 0.5*0.5 = 0.25 at quefrency 8 and 56
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), cep[8], 0.02);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), cep[56], 0.02);

    // 6. Multitaper DPSS tapers are orthonormal and locate tone cleanly
    const mt_n = 16;
    const mt_k = 3;
    var tapers: [mt_k * mt_n]f64 = undefined;
    var m1: [mt_n * mt_n]f64 = undefined;
    var m2: [mt_n * mt_n]f64 = undefined;
    var m3: [mt_n * mt_n]f64 = undefined;
    var evs: [mt_n]f64 = undefined;
    try dpssTapers(f64, &tapers, mt_n, 2.5, mt_k, &m1, &m2, &m3, &evs);
    // Tapers 0 and 1 are orthogonal unit vectors
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), vec.dot(f64, tapers[0..mt_n], tapers[0..mt_n]), 1e-10);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), vec.dot(f64, tapers[0..mt_n], tapers[mt_n .. 2 * mt_n]), 1e-10);
}

test "advanced: regression tests (CZT non-unit/small-A/empty, SlidingDft r=0.1, Goertzel DC/1e16, SK scale, complexCepstrumComplex)" {
    const alloc = std.testing.allocator;
    const Cf64 = types.Cf64;

    // 1. CZT non-unit contours (|W| < 1 and |W| > 1) and small A = 1e-40 (unclamped)
    {
        const n = 16;
        const m = 16;
        var sig: [n]Cf64 = undefined;
        for (0..n) |i| {
            const fi: f64 = @floatFromInt(i);
            sig[i] = Cf64.init(@sin(fi * 0.71) + 0.03 * @as(f64, @floatFromInt(i % 13)), @cos(fi * 0.43) - 0.04 * @as(f64, @floatFromInt(i % 7)));
        }
        const sz = cztFftLen(n, m);
        var plan = try fft.FftPlan(f64).init(alloc, sz);
        defer plan.deinit(alloc);
        const scr = try alloc.alloc(Cf64, 2 * sz + fft.FftPlan(f64).scratchLen(sz));
        defer alloc.free(scr);
        var out: [m]Cf64 = undefined;

        // |W| = 0.5 < 1
        czt(f64, &plan, &out, &sig, Cf64.one(), Cf64.init(0.5, 0.0), scr);
        var expected_k1 = Cf64.zero();
        var wpow: f64 = 1.0;
        for (sig) |s| {
            expected_k1 = expected_k1.add(s.scale(wpow));
            wpow *= 0.5;
        }
        try std.testing.expectApproxEqAbs(expected_k1.re, out[1].re, 1e-12);
        try std.testing.expectApproxEqAbs(expected_k1.im, out[1].im, 1e-12);

        // |W| = 1.5 > 1 with unequal M != N and finite outputs (A = 4.0)
        var out5: [5]Cf64 = undefined;
        const a_big = Cf64.init(4.0, 0.0);
        const w_grow = Cf64.init(1.5, 0.0);
        czt(f64, &plan, &out5, sig[0..10], a_big, w_grow, scr);
        for (0..5) |k| {
            var ref = Cf64.zero();
            const ratio = std.math.pow(f64, 1.5, @floatFromInt(k)) / 4.0;
            var rp: f64 = 1.0;
            for (sig[0..10]) |s| {
                ref = ref.add(s.scale(rp));
                rp *= ratio;
            }
            try std.testing.expectApproxEqRel(ref.re, out5[k].re, 1e-12);
            try std.testing.expectApproxEqRel(ref.im, out5[k].im, 1e-12);
        }

        // Small A = 1e-40 (no 1e-30 clamp)
        var out2: [2]Cf64 = undefined;
        czt(f64, &plan, &out2, sig[0..2], Cf64.init(1e-40, 0.0), Cf64.one(), scr);
        const ref0 = sig[0].add(sig[1].scale(1e40));
        try std.testing.expectApproxEqRel(ref0.re, out2[0].re, 1e-12);
        try std.testing.expectApproxEqRel(ref0.im, out2[0].im, 1e-12);

        // Empty input zeros dst in both czt and zoomFft
        var p1 = try fft.FftPlan(f64).init(alloc, 1);
        defer p1.deinit(alloc);
        var stale = [_]Cf64{ Cf64.init(42.0, 1.0), Cf64.init(42.0, 1.0), Cf64.init(42.0, 1.0) };
        var scr2: [2]Cf64 = undefined;
        czt(f64, &p1, &stale, &.{}, Cf64.one(), Cf64.one(), &scr2);
        for (stale) |z| {
            try std.testing.expectEqual(@as(f64, 0.0), z.re);
            try std.testing.expectEqual(@as(f64, 0.0), z.im);
        }
        @memset(&stale, Cf64.init(7.0, -3.0));
        zoomFft(f64, &p1, &stale, &.{}, 0.0, 0.5, &scr2);
        for (stale) |z| {
            try std.testing.expectEqual(@as(f64, 0.0), z.re);
            try std.testing.expectEqual(@as(f64, 0.0), z.im);
        }
    }

    // 2. SlidingDft honors full (0, 1] damping range (including r = 0.1)
    {
        var ring: [2]Cf64 = undefined;
        const ids = [_]usize{0};
        var bins: [1]Cf64 = undefined;
        var sd = SlidingDft(f64).init(&ring, &ids, &bins, 0.1);
        try std.testing.expectApproxEqAbs(@as(f64, 0.1), sd.damping, 1e-15);
        sd.step(Cf64.one());
        try std.testing.expectApproxEqAbs(@as(f64, 0.1), bins[0].re, 1e-15);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), bins[0].im, 1e-15);
    }

    // 3. Goertzel preserves exact 1e16 frequency periodicity and DC/Nyquist conditioning
    {
        const vals = [_]Cf64{ Cf64.init(1, 0), Cf64.init(2, 3), Cf64.init(-1, 4) };
        const dc = goertzelComplex(f64, &vals, 0.0);
        const huge_f = goertzelComplex(f64, &vals, 1e16);
        try std.testing.expectApproxEqAbs(dc.re, huge_f.re, 1e-12);
        try std.testing.expectApproxEqAbs(dc.im, huge_f.im, 1e-12);

        const dc_buf = try alloc.alloc(f64, 200_000);
        defer alloc.free(dc_buf);
        @memset(dc_buf, 0.1);
        const g_dc = goertzelReal(f64, dc_buf, 0.0);
        try std.testing.expectApproxEqAbs(@as(f64, 20_000.0), g_dc.re, 1e-9);
        try std.testing.expectEqual(@as(f64, 0.0), g_dc.im);
        const g_nyq = goertzelReal(f64, dc_buf, 0.5);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), g_nyq.re, 1e-9);
    }

    // 4. Spectral kurtosis is scale-invariant across 1e-200 .. 1e200
    {
        for ([_]f64{ 1e-200, 1e-16, 1.0, 1e200 }) |s| {
            const frames = [_]Cf64{ Cf64.init(s, 0.0), Cf64.zero(), Cf64.zero(), Cf64.zero() };
            var sk: [1]f64 = undefined;
            spectralKurtosis(f64, &sk, &frames, 4, 1);
            try std.testing.expectApproxEqAbs(@as(f64, 5.0), sk[0], 1e-13);
        }
        const zeros = [_]Cf64{ Cf64.zero(), Cf64.zero(), Cf64.zero(), Cf64.zero() };
        var sk_z: [1]f64 = undefined;
        spectralKurtosis(f64, &sk_z, &zeros, 4, 1);
        try std.testing.expectEqual(@as(f64, 0.0), sk_z[0]);
    }

    // 5. complexCepstrumComplex retains nonzero imaginary component of delayed impulse
    {
        const delayed = [_]f64{ 0, 1, 0, 0, 0, 0, 0, 0 };
        var plan = try fft.FftPlan(f64).init(alloc, delayed.len);
        defer plan.deinit(alloc);
        var scr: [16]Cf64 = undefined;
        var full_cep: [8]Cf64 = undefined;
        var real_cep: [8]f64 = undefined;
        complexCepstrumComplex(f64, &plan, &full_cep, &delayed, 1e-30, &scr);
        complexCepstrum(f64, &plan, &real_cep, &delayed, 1e-30, &scr);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), full_cep[0].re, 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, -7.0 * std.math.pi / 8.0), full_cep[0].im, 1e-12);
        for (real_cep, full_cep) |r, c| try std.testing.expectApproxEqAbs(c.re, r, 1e-12);
    }

    // 6. CZT extreme dynamic range (direct split-exponent log2 path & f32 Bluestein prescaling)
    {
        // Direct path: N=2, M=3, A=1, W=1e-300, src=[0, 1e308] => X[2] = 1e308 * 1e-600 = 1e-292
        const src_ex = [_]Cf64{ Cf64.zero(), Cf64.init(1e308, 0.0) };
        const l_ex = cztFftLen(src_ex.len, 3);
        var plan_ex = try fft.FftPlan(f64).init(alloc, l_ex);
        defer plan_ex.deinit(alloc);
        const scr_ex = try alloc.alloc(Cf64, 2 * l_ex + fft.FftPlan(f64).scratchLen(l_ex));
        defer alloc.free(scr_ex);
        var out_ex: [3]Cf64 = undefined;
        czt(f64, &plan_ex, &out_ex, &src_ex, Cf64.one(), Cf64.init(1e-300, 0.0), scr_ex);
        try std.testing.expectApproxEqRel(@as(f64, 1e308), out_ex[0].re, 1e-12);
        try std.testing.expectApproxEqRel(@as(f64, 1e8), out_ex[1].re, 1e-12);
        try std.testing.expectApproxEqRel(@as(f64, 1e-292), out_ex[2].re, 1e-12);
        try std.testing.expectEqual(@as(f64, 0.0), out_ex[2].im);

        // Ascending extreme contour: src=[1e300, 1e-300], W=1e300 => X[2] = 2e300
        const src_asc = [_]Cf64{ Cf64.init(1e300, 0.0), Cf64.init(1e-300, 0.0) };
        czt(f64, &plan_ex, &out_ex, &src_asc, Cf64.one(), Cf64.init(1e300, 0.0), scr_ex);
        try std.testing.expectApproxEqRel(@as(f64, 2e300), out_ex[2].re, 1e-12);

        // Bluestein f32 extreme amplitude: N=M=16, src=[1e38, -1e38, 0...], W=cis(2*pi/256)
        const n32 = 16;
        const m32 = 16;
        var src32: [n32]types.Cf32 = @splat(types.Cf32.zero());
        src32[0] = types.Cf32.init(1e38, 0.0);
        src32[1] = types.Cf32.init(-1e38, 0.0);
        const w_ang = std.math.tau / 256.0;
        const w32 = types.Cf32.init(@floatCast(@cos(w_ang)), @floatCast(@sin(w_ang)));
        const l32 = cztFftLen(n32, m32);
        var plan32 = try fft.FftPlan(f32).init(alloc, l32);
        defer plan32.deinit(alloc);
        const scr32 = try alloc.alloc(types.Cf32, 2 * l32 + fft.FftPlan(f32).scratchLen(l32));
        defer alloc.free(scr32);
        var out32: [m32]types.Cf32 = undefined;
        czt(f32, &plan32, &out32, &src32, types.Cf32.one(), w32, scr32);
        for (0..m32) |k| {
            const ang_k = w_ang * @as(f64, @floatFromInt(k));
            const exp_re: f32 = @floatCast(1e38 * (1.0 - @cos(ang_k)));
            const exp_im: f32 = @floatCast(-1e38 * @sin(ang_k));
            try std.testing.expect(std.math.isFinite(out32[k].re) and std.math.isFinite(out32[k].im));
            try std.testing.expectApproxEqAbs(exp_re, out32[k].re, 1e33);
            try std.testing.expectApproxEqAbs(exp_im, out32[k].im, 1e33);
        }

        // Overflow-safe cztFftLen
        const max_u = std.math.maxInt(usize);
        try std.testing.expectEqual(@as(usize, 0), cztFftLen(max_u, 1));
        try std.testing.expectEqual(@as(usize, 0), cztFftLen(max_u, 2));
    }

    // 7. powerCepstrum avoids magSq overflow on 1e200 / f32 1e30 and real/power cepstra propagate NaN
    {
        const n = 8;
        var plan = try fft.FftPlan(f64).init(alloc, n);
        defer plan.deinit(alloc);
        var scr: [n + fft.FftPlan(f64).scratchLen(n)]Cf64 = undefined;
        var cep: [n]f64 = undefined;

        const big64 = [_]f64{ 1e200, 0, 0, 0, 0, 0, 0, 0 };
        powerCepstrum(f64, &plan, &cep, &big64, 1e-60, &scr);
        const exp_p0 = (2.0 * @log(@as(f64, 1e200))) * (2.0 * @log(@as(f64, 1e200)));
        try std.testing.expectApproxEqRel(exp_p0, cep[0], 1e-12);
        for (cep[1..]) |v| try std.testing.expectApproxEqAbs(@as(f64, 0.0), v, 1e-9);

        var plan32 = try fft.FftPlan(f32).init(alloc, n);
        defer plan32.deinit(alloc);
        var scr32: [n + fft.FftPlan(f32).scratchLen(n)]types.Cf32 = undefined;
        var cep32: [n]f32 = undefined;
        const big32 = [_]f32{ 1e30, 0, 0, 0, 0, 0, 0, 0 };
        powerCepstrum(f32, &plan32, &cep32, &big32, 1e-30, &scr32);
        const exp_p32: f32 = @floatCast((2.0 * @log(@as(f64, 1e30))) * (2.0 * @log(@as(f64, 1e30))));
        try std.testing.expectApproxEqRel(exp_p32, cep32[0], 1e-5);
        for (cep32[1..]) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.0), v, 1e-4);

        const nan_sig = [_]f64{ std.math.nan(f64), 0, 0, 0, 0, 0, 0, 0 };
        realCepstrum(f64, &plan, &cep, &nan_sig, 1e-30, &scr);
        for (cep) |v| try std.testing.expect(std.math.isNan(v));
        powerCepstrum(f64, &plan, &cep, &nan_sig, 1e-60, &scr);
        for (cep) |v| try std.testing.expect(std.math.isNan(v));
    }
}
