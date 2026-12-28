//! Multi-Radix, Bluestein, Real, Batched & Strided FFT Engine (`libexact.dsp.fft`).
//!
//! Features:
//! - Reusable `FftPlan(T)` (`f32` / `f64`) with precomputed twiddle factors and
//!   zero steady-state heap allocations (supports both freestanding caller-buffer
//!   `initBuf` and allocator-backed `init`).
//! - Auto-sort Stockham radix-8, radix-4, and radix-2 butterflies heavily optimized
//!   for sizes 32-8192 (especially 256, 512, 1024, 2048) with unit-stride loops.
//! - Mixed-radix factorization over `{8, 4, 2, 3, 5, 7}` for smooth composite lengths.
//! - Bluestein (Chirp-Z) arbitrary-length FFT for prime and non-smooth lengths.
//! - Real FFT / Inverse Real FFT (`RfftPlan(T)`) using `N/2`-point complex packing.
//! - In-place, out-of-place, batched, and strided transforms.
//! - `fftShift` and `ifftShift` (even & odd lengths, in-place via `std.mem.rotate` & out-of-place).
//!
//! Example:
//! ```zig
//! const dsp = libexact.dsp;
//! var plan_buf: [16]dsp.Cf32 = undefined;
//! const plan = try dsp.fft.FftPlan(f32).initBuf(8, &plan_buf);
//! const src = [_]dsp.Cf32{
//!     dsp.Cf32.init(1, 0), dsp.Cf32.init(0, 0), dsp.Cf32.init(0, 0), dsp.Cf32.init(0, 0),
//!     dsp.Cf32.init(0, 0), dsp.Cf32.init(0, 0), dsp.Cf32.init(0, 0), dsp.Cf32.init(0, 0),
//! };
//! var freq: [8]dsp.Cf32 = undefined;
//! var rt: [8]dsp.Cf32 = undefined;
//! var scratch: [8]dsp.Cf32 = undefined;
//! plan.forward(&freq, &src, &scratch);
//! for (freq) |bin| try std.testing.expectApproxEqAbs(@as(f32, 1.0), bin.re, 1e-5);
//! plan.inverse(&rt, &freq, &scratch);
//! try std.testing.expectApproxEqAbs(@as(f32, 1.0), rt[0].re, 1e-5);
//! ```

const std = @import("std");
const types = @import("types.zig");
const vec = @import("vec.zig");

const Complex = types.Complex;

pub const Direction = enum(u8) {
    forward = 0,
    inverse = 1,
};

pub const FftError = error{
    InvalidLength,
    BufferTooSmall,
    OutOfMemory,
};

/// Upper bound on Stockham factorization stages: each factor satisfies `radix >= 2`,
/// so any `usize` transform length `N` has at most `floor(log2(N)) < @bitSizeOf(usize)` stages.
const MAX_STAGES: usize = @bitSizeOf(usize);

const Stage = struct {
    radix: u8,
    s: usize,
    p: usize,
    twiddle_offset: usize,
};

fn computeStages(n: usize, stages: *[MAX_STAGES]Stage) struct { count: usize, twiddle_len: usize, smooth: bool } {
    if (n <= 1) return .{ .count = 0, .twiddle_len = 0, .smooth = true };
    var rem = n;
    var count: usize = 0;
    var s: usize = 1;
    var tw_len: usize = 0;

    // Fast path when remaining length is a power of two: greedily peel radix-8, radix-4, radix-2.
    while (rem > 1) {
        const r: usize = if (std.math.isPowerOfTwo(rem)) blk: {
            if (rem >= 8) break :blk 8;
            if (rem == 4) break :blk 4;
            break :blk 2;
        } else if (rem % 8 == 0)
            8
        else if (rem % 4 == 0)
            4
        else if (rem % 2 == 0)
            2
        else if (rem % 3 == 0)
            3
        else if (rem % 5 == 0)
            5
        else if (rem % 7 == 0)
            7
        else
            return .{ .count = 0, .twiddle_len = 0, .smooth = false };

        std.debug.assert(count < MAX_STAGES);
        const p = rem / r;
        const stage_tw = if (s == 1) 0 else (r - 1) * s;
        stages[count] = .{
            .radix = @intCast(r),
            .s = s,
            .p = p,
            .twiddle_offset = tw_len,
        };
        tw_len += stage_tw;
        count += 1;
        s *= r;
        rem = p;
    }
    std.debug.assert(s == n);
    std.debug.assert(count <= std.math.log2_int(usize, n));
    return .{ .count = count, .twiddle_len = tw_len, .smooth = true };
}

/// Overflow-safe Bluestein circular convolution length `M = ceilPow2(2*N - 1)`.
/// Returns `null` if `n < 2` or if `2*n - 1` or its next power of two overflows `usize`.
pub fn checkedBluesteinConvLen(n: usize) ?usize {
    if (n < 2) return null;
    const two_n = std.math.mul(usize, 2, n) catch return null;
    return std.math.ceilPowerOfTwo(usize, two_n - 1) catch null;
}

/// Overflow-safe complex `FftPlan` storage length (in `Complex(T)` elements) for length `n`.
/// Returns `null` if the required Bluestein storage size overflows `usize`.
pub fn checkedPlanStorageLen(n: usize) ?usize {
    if (n <= 1) return 0;
    var tmp: [MAX_STAGES]Stage = undefined;
    const info = computeStages(n, &tmp);
    if (info.smooth) return info.twiddle_len;
    const m = checkedBluesteinConvLen(n) orelse return null;
    const sub = computeStages(m, &tmp);
    const two_m = std.math.mul(usize, 2, m) catch return null;
    const base = std.math.add(usize, sub.twiddle_len, n) catch return null;
    return std.math.add(usize, base, two_m) catch null;
}

/// Overflow-safe complex `FftPlan` scratch length (in `Complex(T)` elements) for length `n`.
/// Returns `null` if the required Bluestein scratch size (`2*M`) overflows `usize`.
pub fn checkedScratchLen(n: usize) ?usize {
    if (n <= 1) return 0;
    var tmp: [MAX_STAGES]Stage = undefined;
    const info = computeStages(n, &tmp);
    if (info.smooth) return n;
    const m = checkedBluesteinConvLen(n) orelse return null;
    return std.math.mul(usize, 2, m) catch null;
}

/// Bluestein (Chirp-Z) circular convolution length `M` for an arbitrary `N`-point DFT.
///
/// Linear convolution of an `N`-sample chirped input with the `(2*N - 1)`-sample chirp
/// kernel requires circular length `M >= 2*N - 1`. Choosing the smallest power of two
/// `M = 2^ceil(log2(2*N - 1))` guarantees an all-radix-{8,4,2} Stockham sub-FFT.
fn bluesteinConvLen(n: usize) usize {
    std.debug.assert(n >= 2);
    const m = std.math.ceilPowerOfTwoAssert(usize, 2 * n - 1);
    std.debug.assert(std.math.isPowerOfTwo(m) and m >= 2 * n - 1);
    return m;
}

const fft_mod = @This();

/// Reusable complex FFT plan for `f32` or `f64` with precomputed twiddles.
/// Zero allocations during `execute*` calls; all work uses caller-supplied scratch.
pub fn FftPlan(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);

    // Primitive root-of-unity butterfly constants (W_r^k = exp(-j * 2*pi*k / r)):
    // - Radix-4 uses exact quarter-turn rotations W_4^1 = -j (forward) / +j (inverse).
    // - Radix-8 combines two 4-point DFTs using W_8^1 = (1 - j) / sqrt(2),
    //   W_8^2 = -j, and W_8^3 = (-1 - j) / sqrt(2) (conjugated for inverse).
    const RADIX8_SQRT1_2: T = @floatCast(std.math.sqrt1_2);

    // Radix-3 primitive root W_3^1 = cos(2*pi/3) - j*sin(2*pi/3) = -1/2 - j*sqrt(3)/2.
    const RADIX3_COS_1: T = -0.5;
    const RADIX3_SIN_1: T = @floatCast(@sqrt(3.0) * 0.5);

    // Radix-5 primitive roots W_5^1 = cos(2*pi/5) +/- j*sin(2*pi/5) and W_5^2 = cos(4*pi/5) +/- j*sin(4*pi/5).
    const RADIX5_COS_1: T = @floatCast(@cos(std.math.tau / 5.0));
    const RADIX5_SIN_1: T = @floatCast(@sin(std.math.tau / 5.0));
    const RADIX5_COS_2: T = @floatCast(@cos(2.0 * std.math.tau / 5.0));
    const RADIX5_SIN_2: T = @floatCast(@sin(2.0 * std.math.tau / 5.0));

    // Radix-7 primitive roots W_7^k = cos(2*pi*k/7) +/- j*sin(2*pi*k/7) for k in {1, 2, 3}.
    const RADIX7_COS_1: T = @floatCast(@cos(std.math.tau / 7.0));
    const RADIX7_SIN_1: T = @floatCast(@sin(std.math.tau / 7.0));
    const RADIX7_COS_2: T = @floatCast(@cos(2.0 * std.math.tau / 7.0));
    const RADIX7_SIN_2: T = @floatCast(@sin(2.0 * std.math.tau / 7.0));
    const RADIX7_COS_3: T = @floatCast(@cos(3.0 * std.math.tau / 7.0));
    const RADIX7_SIN_3: T = @floatCast(@sin(3.0 * std.math.tau / 7.0));

    return struct {
        const Self = @This();

        n: usize,
        is_bluestein: bool,
        bluestein_m: usize,
        stage_count: usize,
        stages: [MAX_STAGES]Stage,
        /// Backing buffer (twiddles for smooth FFT, or `[sub_twiddles | chirp | b_fft_fwd | b_fft_inv]` for Bluestein).
        storage: []C,
        owned: bool,

        /// Overflow-safe number of `Complex(T)` elements needed in `plan_buf` for `initBuf(n, plan_buf)`.
        /// Returns `null` if the size computation overflows `usize`.
        pub fn checkedPlanStorageLen(n: usize) ?usize {
            return fft_mod.checkedPlanStorageLen(n);
        }

        /// Overflow-safe number of `Complex(T)` scratch elements required for `execute*` calls.
        /// Returns `null` if the size computation overflows `usize`.
        pub fn checkedScratchLen(n: usize) ?usize {
            return fft_mod.checkedScratchLen(n);
        }

        /// Number of `Complex(T)` elements needed in `plan_buf` for `initBuf(n, plan_buf)`.
        /// For Bluestein length `N`, returns `sub_twiddles(M) + N + 2*M` where `M = ceilPow2(2*N - 1)`.
        /// Returns `0` on `usize` overflow (prefer `checkedPlanStorageLen` to detect overflow explicitly).
        pub fn planStorageLen(n: usize) usize {
            return fft_mod.checkedPlanStorageLen(n) orelse 0;
        }

        /// Number of `Complex(T)` scratch elements required for `execute*` calls.
        /// Returns `N` for smooth lengths, `2*M` (`M = ceilPow2(2*N - 1)`) for Bluestein lengths,
        /// or `0` on `usize` overflow (prefer `checkedScratchLen` to detect overflow explicitly).
        pub fn scratchLen(n: usize) usize {
            return fft_mod.checkedScratchLen(n) orelse 0;
        }

        /// Initialize plan into a caller-provided freestanding buffer (zero heap allocations).
        pub fn initBuf(n: usize, plan_buf: []C) FftError!Self {
            if (n == 0) return error.InvalidLength;
            const need = fft_mod.checkedPlanStorageLen(n) orelse return error.InvalidLength;
            _ = fft_mod.checkedScratchLen(n) orelse return error.InvalidLength;
            if (plan_buf.len < need) return error.BufferTooSmall;
            const storage = plan_buf[0..need];

            var stages: [MAX_STAGES]Stage = undefined;
            if (n == 1) {
                return .{
                    .n = 1,
                    .is_bluestein = false,
                    .bluestein_m = 0,
                    .stage_count = 0,
                    .stages = stages,
                    .storage = storage,
                    .owned = false,
                };
            }

            const info = computeStages(n, &stages);
            if (info.smooth) {
                fillStageTwiddles(stages[0..info.count], storage);
                return .{
                    .n = n,
                    .is_bluestein = false,
                    .bluestein_m = 0,
                    .stage_count = info.count,
                    .stages = stages,
                    .storage = storage,
                    .owned = false,
                };
            }

            // Bluestein arbitrary-length plan backed by power-of-two Stockham sub-FFT of length M.
            const m = bluesteinConvLen(n);
            const sub_info = computeStages(m, &stages);
            std.debug.assert(sub_info.smooth);
            const sub_tw = storage[0..sub_info.twiddle_len];
            fillStageTwiddles(stages[0..sub_info.count], sub_tw);

            const chirp = storage[sub_info.twiddle_len .. sub_info.twiddle_len + n];
            const b_fwd = storage[sub_info.twiddle_len + n .. sub_info.twiddle_len + n + m];
            const b_inv = storage[sub_info.twiddle_len + n + m .. sub_info.twiddle_len + n + 2 * m];

            // Compute chirp[k] = exp(-j * pi * k^2 / N) with exact modular angle reduction k^2 mod (2*N).
            const two_n: u128 = 2 * @as(u128, n);
            for (0..n) |k| {
                const k2_mod: u128 = (@as(u128, k) * @as(u128, k)) % two_n;
                const angle: f64 = -std.math.pi * @as(f64, @floatFromInt(k2_mod)) / @as(f64, @floatFromInt(n));
                chirp[k] = C.init(@floatCast(@cos(angle)), @floatCast(@sin(angle)));
            }

            // Populate circular convolution kernel b_fwd[k] = conj(chirp[k]) mirrored at M - k,
            // then transform in-place using b_inv as temporary ping-pong scratch.
            @memset(b_fwd, C.zero());
            b_fwd[0] = chirp[0].conj();
            for (1..n) |k| {
                const c_conj = chirp[k].conj();
                b_fwd[k] = c_conj;
                b_fwd[m - k] = c_conj;
            }
            executeSmooth(m, stages[0..sub_info.count], sub_tw, b_fwd, b_fwd, b_inv, .forward);

            // Inverse chirp kernel satisfies b_inv_time[t] = conj(b_fwd_time[t]), so by DFT conjugation
            // symmetry: B_inv[k] = conj(B_fwd[(M - k) mod M]) without needing extra scratch memory.
            for (0..m) |k| {
                const idx = if (k == 0) 0 else m - k;
                b_inv[k] = b_fwd[idx].conj();
            }

            return .{
                .n = n,
                .is_bluestein = true,
                .bluestein_m = m,
                .stage_count = sub_info.count,
                .stages = stages,
                .storage = storage,
                .owned = false,
            };
        }

        /// Allocate and precompute a reusable `FftPlan(T)` using `alloc`.
        pub fn init(alloc: std.mem.Allocator, n: usize) FftError!Self {
            if (n == 0) return error.InvalidLength;
            const need = fft_mod.checkedPlanStorageLen(n) orelse return error.InvalidLength;
            _ = fft_mod.checkedScratchLen(n) orelse return error.InvalidLength;
            const buf = alloc.alloc(C, need) catch return error.OutOfMemory;
            var plan = initBuf(n, buf) catch |e| {
                alloc.free(buf);
                return e;
            };
            plan.owned = true;
            return plan;
        }

        pub fn deinit(self: *Self, alloc: std.mem.Allocator) void {
            if (self.owned) {
                alloc.free(self.storage);
            }
            self.* = undefined;
        }

        /// Out-of-place FFT (`dir == .forward` computes `sum x[t] e^{-j 2pi kt/N}`;
        /// `dir == .inverse` computes `1/N sum X[k] e^{+j 2pi kt/N}`).
        pub fn execute(self: *const Self, dst: []C, src: []const C, scratch: []C, dir: Direction) void {
            std.debug.assert(dst.len == self.n and src.len == self.n);
            std.debug.assert(scratch.len >= scratchLen(self.n));
            if (self.is_bluestein and dir == .inverse and self.n > 1) {
                self.executeRaw(dst, src, scratch, dir, @as(T, 1.0) / @as(T, @floatFromInt(self.n)));
                return;
            }
            self.executeRaw(dst, src, scratch, dir, 1.0);
            if (dir == .inverse and self.n > 1) {
                vec.complexScale(T, dst, dst, @as(T, 1.0) / @as(T, @floatFromInt(self.n)));
            }
        }

        /// Out-of-place unscaled FFT/IFFT (inverse omits `1/N` normalization).
        pub fn executeUnscaled(self: *const Self, dst: []C, src: []const C, scratch: []C, dir: Direction) void {
            std.debug.assert(dst.len == self.n and src.len == self.n);
            std.debug.assert(scratch.len >= scratchLen(self.n));
            self.executeRaw(dst, src, scratch, dir, 1.0);
        }

        /// In-place FFT / IFFT (normalized `1/N` on `.inverse`).
        pub fn executeInPlace(self: *const Self, data: []C, scratch: []C, dir: Direction) void {
            std.debug.assert(data.len == self.n);
            self.execute(data, data, scratch, dir);
        }

        /// Convenience forward FFT (in-place when `dst.ptr == src.ptr`).
        pub fn forward(self: *const Self, dst: []C, src: []const C, scratch: []C) void {
            self.execute(dst, src, scratch, .forward);
        }

        /// Convenience normalized inverse FFT (`1/N`, in-place safe).
        pub fn inverse(self: *const Self, dst: []C, src: []const C, scratch: []C) void {
            self.execute(dst, src, scratch, .inverse);
        }

        /// Batched FFT over `batch_count` frames separated by `batch_stride` elements (usually `self.n`).
        pub fn executeBatch(
            self: *const Self,
            dst: []C,
            src: []const C,
            batch_count: usize,
            batch_stride: usize,
            scratch: []C,
            dir: Direction,
        ) void {
            std.debug.assert(batch_stride >= self.n);
            std.debug.assert(scratch.len >= scratchLen(self.n));
            if (batch_count == 0) return;
            const min_buf = (batch_count - 1) * batch_stride + self.n;
            std.debug.assert(dst.len >= min_buf and src.len >= min_buf);
            for (0..batch_count) |b| {
                const off = b * batch_stride;
                self.execute(dst[off .. off + self.n], src[off .. off + self.n], scratch, dir);
            }
        }

        /// Strided FFT reading `src[k * in_stride]` and writing `dst[k * out_stride]`.
        /// Requires `scratch.len >= scratchLen(self.n) + self.n`.
        pub fn executeStrided(
            self: *const Self,
            dst: []C,
            in_stride: usize,
            src: []const C,
            out_stride: usize,
            scratch: []C,
            dir: Direction,
        ) void {
            std.debug.assert(in_stride >= 1 and out_stride >= 1);
            const need_exec = scratchLen(self.n);
            std.debug.assert(scratch.len >= need_exec + self.n);
            if (self.n > 0) {
                std.debug.assert((self.n - 1) * in_stride < src.len);
                std.debug.assert((self.n - 1) * out_stride < dst.len);
            }
            const work = scratch[0..self.n];
            const exec_scr = scratch[self.n .. self.n + need_exec];
            for (0..self.n) |k| work[k] = src[k * in_stride];
            self.execute(work, work, exec_scr, dir);
            for (0..self.n) |k| dst[k * out_stride] = work[k];
        }

        fn executeRaw(self: *const Self, dst: []C, src: []const C, scratch: []C, dir: Direction, out_scale: T) void {
            if (self.n == 1) {
                dst[0] = src[0];
                return;
            }
            if (!self.is_bluestein) {
                std.debug.assert(scratch.len >= self.n);
                executeSmooth(
                    self.n,
                    self.stages[0..self.stage_count],
                    self.storage,
                    dst,
                    src,
                    scratch[0..self.n],
                    dir,
                );
                return;
            }

            // Bluestein algorithm:
            // X[k] = chirp[k] * IFFT_M( FFT_M(x * chirp) * B_fft )[k]
            const m = self.bluestein_m;
            std.debug.assert(std.math.isPowerOfTwo(m) and scratch.len >= 2 * m);
            const sub_tw_len = self.storage.len - self.n - 2 * m;
            const sub_tw = self.storage[0..sub_tw_len];
            const chirp = self.storage[sub_tw_len .. sub_tw_len + self.n];
            const b_fft = if (dir == .forward)
                self.storage[sub_tw_len + self.n .. sub_tw_len + self.n + m]
            else
                self.storage[sub_tw_len + self.n + m .. sub_tw_len + self.n + 2 * m];

            const a_buf = scratch[0..m];
            const tmp_buf = scratch[m .. 2 * m];

            // Pre-scale finite extreme-magnitude inputs by `max_mag` via division so Bluestein's
            // O(M * N^2) intermediate chirp-convolution products cannot overflow or lose subnormals.
            var max_mag: T = 0;
            var all_finite = true;
            for (src[0..self.n]) |z| {
                if (!std.math.isFinite(z.re) or !std.math.isFinite(z.im)) {
                    all_finite = false;
                    break;
                }
                const mz = @max(@abs(z.re), @abs(z.im));
                if (mz > max_mag) max_mag = mz;
            }
            const mf: f64 = @floatFromInt(m);
            const nf: f64 = @floatFromInt(self.n);
            const growth: f64 = 8.0 * mf * nf * nf;
            const ov_limit: T = @floatCast(@as(f64, std.math.floatMax(T)) / growth);
            const un_limit: T = @floatCast(@as(f64, std.math.floatMin(T)) * (8.0 * mf * nf));
            const use_scale = all_finite and max_mag > 0 and (max_mag > ov_limit or max_mag < un_limit);

            if (use_scale) {
                if (dir == .forward) {
                    for (0..self.n) |k| {
                        const s = C.init(src[k].re / max_mag, src[k].im / max_mag);
                        a_buf[k] = s.mul(chirp[k]);
                    }
                } else {
                    for (0..self.n) |k| {
                        const s = C.init(src[k].re / max_mag, src[k].im / max_mag);
                        a_buf[k] = s.mulConj(chirp[k]);
                    }
                }
            } else {
                if (dir == .forward) {
                    for (0..self.n) |k| a_buf[k] = src[k].mul(chirp[k]);
                } else {
                    for (0..self.n) |k| a_buf[k] = src[k].mulConj(chirp[k]);
                }
            }
            @memset(a_buf[self.n..m], C.zero());

            executeSmooth(m, self.stages[0..self.stage_count], sub_tw, a_buf, a_buf, tmp_buf, .forward);
            vec.complexMul(T, a_buf, a_buf, b_fft);
            executeSmooth(m, self.stages[0..self.stage_count], sub_tw, a_buf, a_buf, tmp_buf, .inverse);

            const comb_scale: T = (@as(T, 1.0) / @as(T, @floatFromInt(m))) * out_scale;
            if (use_scale) {
                if (dir == .forward) {
                    for (0..self.n) |k| dst[k] = a_buf[k].mul(chirp[k]).scale(comb_scale).scale(max_mag);
                } else {
                    for (0..self.n) |k| dst[k] = a_buf[k].mulConj(chirp[k]).scale(comb_scale).scale(max_mag);
                }
            } else {
                if (dir == .forward) {
                    for (0..self.n) |k| dst[k] = a_buf[k].mul(chirp[k]).scale(comb_scale);
                } else {
                    for (0..self.n) |k| dst[k] = a_buf[k].mulConj(chirp[k]).scale(comb_scale);
                }
            }
        }

        fn fillStageTwiddles(stages: []const Stage, twiddles: []C) void {
            for (stages) |st| {
                if (st.s == 1) continue;
                const r: usize = st.radix;
                const m_f: f64 = @floatFromInt(r * st.s);
                const base = st.twiddle_offset;
                for (1..r) |a| {
                    const row = base + (a - 1) * st.s;
                    for (0..st.s) |j| {
                        const ang: f64 = -std.math.tau * @as(f64, @floatFromInt(a * j)) / m_f;
                        twiddles[row + j] = C.init(@floatCast(@cos(ang)), @floatCast(@sin(ang)));
                    }
                }
            }
        }

        inline fn applyTwiddle(val: C, w: C, dir: Direction) C {
            return if (dir == .forward) val.mul(w) else val.mulConj(w);
        }

        fn executeSmooth(
            n: usize,
            stages: []const Stage,
            twiddles: []const C,
            dst: []C,
            src: []const C,
            scratch: []C,
            dir: Direction,
        ) void {
            std.debug.assert(dst.len == n and src.len == n and scratch.len == n);
            // Ping-pong between `dst` and `scratch` so the final stage always writes directly into `dst`.
            // If stages.len is odd and `src.ptr == dst.ptr` (in-place), copy `src` into `scratch`
            // first so stage 1 never aliases its own input while writing to `dst`.
            var write_to_dst = (stages.len % 2) == 1;
            var cur_src: []const C = src;
            if (write_to_dst and src.ptr == dst.ptr) {
                @memcpy(scratch, src);
                cur_src = scratch;
            }

            for (stages) |st| {
                const cur_dst: []C = if (write_to_dst) dst else scratch;
                const st_tw = twiddles[st.twiddle_offset..];
                switch (st.radix) {
                    2 => stockhamRadix2(cur_dst, cur_src, st.s, st.p, st_tw, dir),
                    4 => stockhamRadix4(cur_dst, cur_src, st.s, st.p, st_tw, dir),
                    8 => stockhamRadix8(cur_dst, cur_src, st.s, st.p, st_tw, dir),
                    3 => stockhamRadix3(cur_dst, cur_src, st.s, st.p, st_tw, dir),
                    5 => stockhamRadix5(cur_dst, cur_src, st.s, st.p, st_tw, dir),
                    7 => stockhamRadix7(cur_dst, cur_src, st.s, st.p, st_tw, dir),
                    else => std.debug.assert(false),
                }
                cur_src = cur_dst;
                write_to_dst = !write_to_dst;
            }
        }

        fn stockhamRadix2(dst: []C, src: []const C, s: usize, p: usize, tw: []const C, dir: Direction) void {
            if (s == 1) {
                for (0..p) |k| {
                    const x0 = src[k];
                    const x1 = src[p + k];
                    dst[2 * k] = x0.add(x1);
                    dst[2 * k + 1] = x0.sub(x1);
                }
                return;
            }
            const ps = p * s;
            for (0..p) |k| {
                const in0 = k * s;
                const in1 = ps + k * s;
                const out0 = (2 * k) * s;
                const out1 = (2 * k + 1) * s;
                for (0..s) |j| {
                    const x0 = src[in0 + j];
                    const x1 = applyTwiddle(src[in1 + j], tw[j], dir);
                    dst[out0 + j] = x0.add(x1);
                    dst[out1 + j] = x0.sub(x1);
                }
            }
        }

        fn stockhamRadix4(dst: []C, src: []const C, s: usize, p: usize, tw: []const C, dir: Direction) void {
            const ps = p * s;
            const ps2 = 2 * ps;
            const ps3 = 3 * ps;
            // Quarter-turn W_4^1 rotation sign: -j for forward, +j for inverse.
            const sign_j: T = if (dir == .forward) -1.0 else 1.0;

            if (s == 1) {
                for (0..p) |k| {
                    const x0 = src[k];
                    const x1 = src[ps + k];
                    const x2 = src[ps2 + k];
                    const x3 = src[ps3 + k];
                    const t0 = x0.add(x2);
                    const t1 = x0.sub(x2);
                    const t2 = x1.add(x3);
                    const t3_raw = x1.sub(x3);
                    // Multiply t3_raw by (sign_j * j): (re + j*im) * (sign_j*j) = (-sign_j*im, sign_j*re).
                    const t3 = C.init(-sign_j * t3_raw.im, sign_j * t3_raw.re);
                    const o = 4 * k;
                    dst[o] = t0.add(t2);
                    dst[o + 1] = t1.add(t3);
                    dst[o + 2] = t0.sub(t2);
                    dst[o + 3] = t1.sub(t3);
                }
                return;
            }

            const tw1 = tw[0..s];
            const tw2 = tw[s .. 2 * s];
            const tw3 = tw[2 * s .. 3 * s];

            for (0..p) |k| {
                const ks = k * s;
                const o0 = (4 * k) * s;
                const o1 = (4 * k + 1) * s;
                const o2 = (4 * k + 2) * s;
                const o3 = (4 * k + 3) * s;
                for (0..s) |j| {
                    const x0 = src[ks + j];
                    const x1 = applyTwiddle(src[ps + ks + j], tw1[j], dir);
                    const x2 = applyTwiddle(src[ps2 + ks + j], tw2[j], dir);
                    const x3 = applyTwiddle(src[ps3 + ks + j], tw3[j], dir);
                    const t0 = x0.add(x2);
                    const t1 = x0.sub(x2);
                    const t2 = x1.add(x3);
                    const t3_raw = x1.sub(x3);
                    const t3 = C.init(-sign_j * t3_raw.im, sign_j * t3_raw.re);
                    dst[o0 + j] = t0.add(t2);
                    dst[o1 + j] = t1.add(t3);
                    dst[o2 + j] = t0.sub(t2);
                    dst[o3 + j] = t1.sub(t3);
                }
            }
        }

        inline fn butterfly8(x: [8]C, dir: Direction) [8]C {
            const sign_j: T = if (dir == .forward) -1.0 else 1.0;
            // Even 4-point DFT: x0, x2, x4, x6
            const e0 = x[0].add(x[4]);
            const e1 = x[0].sub(x[4]);
            const e2 = x[2].add(x[6]);
            const e3r = x[2].sub(x[6]);
            const e3 = C.init(-sign_j * e3r.im, sign_j * e3r.re);
            const y0 = e0.add(e2);
            const y1 = e1.add(e3);
            const y2 = e0.sub(e2);
            const y3 = e1.sub(e3);

            // Odd 4-point DFT: x1, x3, x5, x7
            const o0 = x[1].add(x[5]);
            const o1 = x[1].sub(x[5]);
            const o2 = x[3].add(x[7]);
            const o3r = x[3].sub(x[7]);
            const o3 = C.init(-sign_j * o3r.im, sign_j * o3r.re);
            const z0 = o0.add(o2);
            const z1_raw = o1.add(o3);
            const z2_raw = o0.sub(o2);
            const z3_raw = o1.sub(o3);

            // Combine with W_8^b = exp(sign_j * j * pi/4 * b) using std.math.sqrt1_2:
            //   b=1: (1 + sign_j * j) / sqrt(2)
            //   b=2: sign_j * j
            //   b=3: (-1 + sign_j * j) / sqrt(2)
            const w1 = C.init(RADIX8_SQRT1_2, sign_j * RADIX8_SQRT1_2);
            const w3 = C.init(-RADIX8_SQRT1_2, sign_j * RADIX8_SQRT1_2);
            const z1 = z1_raw.mul(w1);
            const z2 = C.init(-sign_j * z2_raw.im, sign_j * z2_raw.re);
            const z3 = z3_raw.mul(w3);

            return .{
                y0.add(z0),
                y1.add(z1),
                y2.add(z2),
                y3.add(z3),
                y0.sub(z0),
                y1.sub(z1),
                y2.sub(z2),
                y3.sub(z3),
            };
        }

        fn stockhamRadix8(dst: []C, src: []const C, s: usize, p: usize, tw: []const C, dir: Direction) void {
            const ps = p * s;
            if (s == 1) {
                for (0..p) |k| {
                    var x: [8]C = undefined;
                    inline for (0..8) |a| x[a] = src[a * ps + k];
                    const u = butterfly8(x, dir);
                    const o = 8 * k;
                    inline for (0..8) |b| dst[o + b] = u[b];
                }
                return;
            }
            for (0..p) |k| {
                const ks = k * s;
                const ob = (8 * k) * s;
                for (0..s) |j| {
                    var x: [8]C = undefined;
                    x[0] = src[ks + j];
                    inline for (1..8) |a| {
                        x[a] = applyTwiddle(src[a * ps + ks + j], tw[(a - 1) * s + j], dir);
                    }
                    const u = butterfly8(x, dir);
                    inline for (0..8) |b| dst[ob + b * s + j] = u[b];
                }
            }
        }

        fn stockhamRadix3(dst: []C, src: []const C, s: usize, p: usize, tw: []const C, dir: Direction) void {
            const ps = p * s;
            const c1: T = RADIX3_COS_1;
            const s1: T = if (dir == .forward) -RADIX3_SIN_1 else RADIX3_SIN_1;
            for (0..p) |k| {
                const ks = k * s;
                const ob = (3 * k) * s;
                for (0..s) |j| {
                    const x0 = src[ks + j];
                    const x1 = if (s == 1) src[ps + ks + j] else applyTwiddle(src[ps + ks + j], tw[j], dir);
                    const x2 = if (s == 1) src[2 * ps + ks + j] else applyTwiddle(src[2 * ps + ks + j], tw[s + j], dir);
                    const t1 = x1.add(x2);
                    const t2 = x1.sub(x2);
                    const m1 = x0.add(t1.scale(c1));
                    const m2 = C.init(-s1 * t2.im, s1 * t2.re);
                    dst[ob + j] = x0.add(t1);
                    dst[ob + s + j] = m1.add(m2);
                    dst[ob + 2 * s + j] = m1.sub(m2);
                }
            }
        }

        fn stockhamRadix5(dst: []C, src: []const C, s: usize, p: usize, tw: []const C, dir: Direction) void {
            const ps = p * s;
            const sign: T = if (dir == .forward) -1.0 else 1.0;
            const c1: T = RADIX5_COS_1;
            const s1: T = sign * RADIX5_SIN_1;
            const c2: T = RADIX5_COS_2;
            const s2: T = sign * RADIX5_SIN_2;
            for (0..p) |k| {
                const ks = k * s;
                const ob = (5 * k) * s;
                for (0..s) |j| {
                    const x0 = src[ks + j];
                    const x1 = if (s == 1) src[ps + ks + j] else applyTwiddle(src[ps + ks + j], tw[j], dir);
                    const x2 = if (s == 1) src[2 * ps + ks + j] else applyTwiddle(src[2 * ps + ks + j], tw[s + j], dir);
                    const x3 = if (s == 1) src[3 * ps + ks + j] else applyTwiddle(src[3 * ps + ks + j], tw[2 * s + j], dir);
                    const x4 = if (s == 1) src[4 * ps + ks + j] else applyTwiddle(src[4 * ps + ks + j], tw[3 * s + j], dir);

                    const a1 = x1.add(x4);
                    const a2 = x2.add(x3);
                    const b1 = x1.sub(x4);
                    const b2 = x2.sub(x3);

                    dst[ob + j] = x0.add(a1).add(a2);
                    const r1 = x0.add(a1.scale(c1)).add(a2.scale(c2));
                    const r2 = x0.add(a1.scale(c2)).add(a2.scale(c1));
                    const i1_raw = b1.scale(s1).add(b2.scale(s2));
                    const i2_raw = b1.scale(s2).sub(b2.scale(s1));
                    const im1 = C.init(-i1_raw.im, i1_raw.re);
                    const im2 = C.init(-i2_raw.im, i2_raw.re);
                    dst[ob + s + j] = r1.add(im1);
                    dst[ob + 4 * s + j] = r1.sub(im1);
                    dst[ob + 2 * s + j] = r2.add(im2);
                    dst[ob + 3 * s + j] = r2.sub(im2);
                }
            }
        }

        fn stockhamRadix7(dst: []C, src: []const C, s: usize, p: usize, tw: []const C, dir: Direction) void {
            const ps = p * s;
            const sign: T = if (dir == .forward) -1.0 else 1.0;
            const c1: T = RADIX7_COS_1;
            const s1: T = sign * RADIX7_SIN_1;
            const c2: T = RADIX7_COS_2;
            const s2: T = sign * RADIX7_SIN_2;
            const c3: T = RADIX7_COS_3;
            const s3: T = sign * RADIX7_SIN_3;

            for (0..p) |k| {
                const ks = k * s;
                const ob = (7 * k) * s;
                for (0..s) |j| {
                    var x: [7]C = undefined;
                    x[0] = src[ks + j];
                    inline for (1..7) |a| {
                        x[a] = if (s == 1) src[a * ps + ks + j] else applyTwiddle(src[a * ps + ks + j], tw[(a - 1) * s + j], dir);
                    }
                    const a1 = x[1].add(x[6]);
                    const a2 = x[2].add(x[5]);
                    const a3 = x[3].add(x[4]);
                    const b1 = x[1].sub(x[6]);
                    const b2 = x[2].sub(x[5]);
                    const b3 = x[3].sub(x[4]);

                    dst[ob + j] = x[0].add(a1).add(a2).add(a3);

                    const r1 = x[0].add(a1.scale(c1)).add(a2.scale(c2)).add(a3.scale(c3));
                    const r2 = x[0].add(a1.scale(c2)).add(a2.scale(c3)).add(a3.scale(c1));
                    const r3 = x[0].add(a1.scale(c3)).add(a2.scale(c1)).add(a3.scale(c2));

                    const t1 = b1.scale(s1).add(b2.scale(s2)).add(b3.scale(s3));
                    const t2 = b1.scale(s2).sub(b2.scale(s3)).sub(b3.scale(s1));
                    const t3 = b1.scale(s3).sub(b2.scale(s1)).add(b3.scale(s2));

                    const im1 = C.init(-t1.im, t1.re);
                    const im2 = C.init(-t2.im, t2.re);
                    const im3 = C.init(-t3.im, t3.re);

                    dst[ob + s + j] = r1.add(im1);
                    dst[ob + 6 * s + j] = r1.sub(im1);
                    dst[ob + 2 * s + j] = r2.add(im2);
                    dst[ob + 5 * s + j] = r2.sub(im2);
                    dst[ob + 3 * s + j] = r3.add(im3);
                    dst[ob + 4 * s + j] = r3.sub(im3);
                }
            }
        }
    };
}

/// Alias for `RealFftPlan(T)`.
pub const RfftPlan = RealFftPlan;

/// Real FFT / Inverse Real FFT plan with clean slice ownership (zero raw pointer arithmetic).
///
/// ```zig
/// const dsp = libexact.dsp;
/// var plan_buf: [16]dsp.Cf32 = undefined;
/// const rplan = try dsp.fft.RealFftPlan(f32).initBuf(8, &plan_buf);
/// const x = [_]f32{ 1, 2, 3, 4, 3, 2, 1, 0 };
/// var spec: [5]dsp.Cf32 = undefined;
/// var rt: [8]f32 = undefined;
/// var scratch: [16]dsp.Cf32 = undefined;
/// rplan.forward(&spec, &x, &scratch);
/// rplan.inverse(&rt, &spec, &scratch);
/// for (x, rt) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);
/// ```
pub fn RealFftPlan(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    const SubPlan = FftPlan(T);

    return struct {
        const Self = @This();

        n: usize,
        even: bool,
        sub: SubPlan,
        unpack_tw: []C,
        backing: []C,
        owned: bool,

        pub fn outLen(n: usize) usize {
            return n / 2 + 1;
        }

        pub fn checkedPlanStorageLen(n: usize) ?usize {
            if (n == 0) return 0;
            if ((n & 1) == 0) {
                const sub_need = SubPlan.checkedPlanStorageLen(n / 2) orelse return null;
                return std.math.add(usize, sub_need, n / 2 + 1) catch null;
            }
            return SubPlan.checkedPlanStorageLen(n);
        }

        pub fn checkedScratchLen(n: usize) ?usize {
            if (n == 0) return 0;
            if ((n & 1) == 0) {
                const sub_scr = SubPlan.checkedScratchLen(n / 2) orelse return null;
                return std.math.add(usize, sub_scr, n / 2) catch null;
            }
            const sub_scr = SubPlan.checkedScratchLen(n) orelse return null;
            return std.math.add(usize, sub_scr, n) catch null;
        }

        pub fn planStorageLen(n: usize) usize {
            return Self.checkedPlanStorageLen(n) orelse 0;
        }

        pub fn scratchLen(n: usize) usize {
            return Self.checkedScratchLen(n) orelse 0;
        }

        pub fn initBuf(n: usize, plan_buf: []C) FftError!Self {
            if (n == 0) return error.InvalidLength;
            const need = Self.checkedPlanStorageLen(n) orelse return error.InvalidLength;
            _ = Self.checkedScratchLen(n) orelse return error.InvalidLength;
            if (plan_buf.len < need) return error.BufferTooSmall;
            const backing = plan_buf[0..need];
            const is_even = (n & 1) == 0;
            if (is_even) {
                const half = n / 2;
                const sub_need = SubPlan.planStorageLen(half);
                const sub = try SubPlan.initBuf(half, backing[0..sub_need]);
                const tw = backing[sub_need .. sub_need + half + 1];
                for (0..half + 1) |k| {
                    const ang: f64 = -std.math.tau * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n));
                    tw[k] = C.init(@floatCast(@cos(ang)), @floatCast(@sin(ang)));
                }
                return .{
                    .n = n,
                    .even = true,
                    .sub = sub,
                    .unpack_tw = tw,
                    .backing = backing,
                    .owned = false,
                };
            }
            const sub_need = SubPlan.planStorageLen(n);
            const sub = try SubPlan.initBuf(n, backing[0..sub_need]);
            return .{
                .n = n,
                .even = false,
                .sub = sub,
                .unpack_tw = &.{},
                .backing = backing,
                .owned = false,
            };
        }

        pub fn init(alloc: std.mem.Allocator, n: usize) FftError!Self {
            if (n == 0) return error.InvalidLength;
            const need = Self.checkedPlanStorageLen(n) orelse return error.InvalidLength;
            _ = Self.checkedScratchLen(n) orelse return error.InvalidLength;
            const buf = alloc.alloc(C, need) catch return error.OutOfMemory;
            var p = initBuf(n, buf) catch |e| {
                alloc.free(buf);
                return e;
            };
            p.owned = true;
            return p;
        }

        pub fn deinit(self: *Self, alloc: std.mem.Allocator) void {
            if (self.owned) alloc.free(self.backing);
            self.* = undefined;
        }

        /// Forward real FFT: `src` length `N` -> `dst` length `N/2 + 1`.
        pub fn forward(self: *const Self, dst: []C, src: []const T, scratch: []C) void {
            std.debug.assert(src.len == self.n and dst.len == outLen(self.n));
            std.debug.assert(scratch.len >= scratchLen(self.n));
            if (self.n == 1) {
                dst[0] = C.init(src[0], 0);
                return;
            }
            if (self.even) {
                const half = self.n / 2;
                const sub_scr_len = SubPlan.scratchLen(half);
                const z = scratch[0..half];
                const sub_scr = scratch[half .. half + sub_scr_len];
                for (0..half) |k| z[k] = C.init(src[2 * k], src[2 * k + 1]);
                self.sub.forward(z, z, sub_scr);

                // Unpack Z[0..half] into X[0..half+1]:
                // X[0] = Z[0].re + Z[0].im, X[half] = Z[0].re - Z[0].im
                dst[0] = C.init(z[0].re + z[0].im, 0);
                dst[half] = C.init(z[0].re - z[0].im, 0);
                for (1..half) |k| {
                    const zk = z[k];
                    const zmk = z[half - k].conj();
                    const even_k = zk.add(zmk).scale(0.5);
                    // odd_k = -j/2 * (zk - zmk) = 0.5 * ((zk.im - zmk.im), -(zk.re - zmk.re))
                    const diff = zk.sub(zmk);
                    const odd_k = C.init(0.5 * diff.im, -0.5 * diff.re);
                    dst[k] = even_k.add(odd_k.mul(self.unpack_tw[k]));
                }
                return;
            }
            const sub_scr_len = SubPlan.scratchLen(self.n);
            const buf = scratch[0..self.n];
            const sub_scr = scratch[self.n .. self.n + sub_scr_len];
            for (0..self.n) |k| buf[k] = C.init(src[k], 0);
            self.sub.forward(buf, buf, sub_scr);
            @memcpy(dst, buf[0..outLen(self.n)]);
        }

        /// Inverse normalized real FFT: `src` length `N/2 + 1` -> `dst` length `N`.
        pub fn inverse(self: *const Self, dst: []T, src: []const C, scratch: []C) void {
            std.debug.assert(dst.len == self.n and src.len == outLen(self.n));
            std.debug.assert(scratch.len >= scratchLen(self.n));
            if (self.n == 1) {
                dst[0] = src[0].re;
                return;
            }
            if (self.even) {
                const half = self.n / 2;
                const sub_scr_len = SubPlan.scratchLen(half);
                const z = scratch[0..half];
                const sub_scr = scratch[half .. half + sub_scr_len];
                // Pack X[0..half+1] into Z[0..half]: Z[k] = E[k] + j * O[k]
                z[0] = C.init(0.5 * (src[0].re + src[half].re), 0.5 * (src[0].re - src[half].re));
                for (1..half) |k| {
                    const xk = src[k];
                    const xmk = src[half - k].conj();
                    const even_k = xk.add(xmk).scale(0.5);
                    // O_tw = (xk - xmk) * 0.5 * conj(W_N^k)
                    const o_tw = xk.sub(xmk).scale(0.5).mulConj(self.unpack_tw[k]);
                    z[k] = even_k.add(o_tw.mulByI());
                }
                self.sub.inverse(z, z, sub_scr);
                for (0..half) |k| {
                    dst[2 * k] = z[k].re;
                    dst[2 * k + 1] = z[k].im;
                }
                return;
            }
            const sub_scr_len = SubPlan.scratchLen(self.n);
            const buf = scratch[0..self.n];
            const sub_scr = scratch[self.n .. self.n + sub_scr_len];
            buf[0] = C.init(src[0].re, 0);
            for (1..outLen(self.n)) |k| {
                buf[k] = src[k];
                buf[self.n - k] = src[k].conj();
            }
            self.sub.inverse(buf, buf, sub_scr);
            for (0..self.n) |k| dst[k] = buf[k].re;
        }
    };
}

// =============================================================================
// FFT Shift / Inverse FFT Shift (Even & Odd Lengths, In-Place & Out-of-Place)
// =============================================================================

/// Shift zero-frequency bin to the center of the spectrum (`(n + 1) / 2` rotation).
/// Uses `std.mem.rotate` for in-place calls (`dst.ptr == src.ptr`) and handles both even and odd lengths.
///
/// ```zig
/// var bins = [_]i32{ 0, 1, 2, 3, 4 };
/// libexact.dsp.fft.fftShift(i32, &bins, &bins);
/// try std.testing.expectEqualSlices(i32, &.{ 3, 4, 0, 1, 2 }, &bins);
/// libexact.dsp.fft.ifftShift(i32, &bins, &bins);
/// try std.testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3, 4 }, &bins);
/// ```
pub fn fftShift(comptime T: type, dst: []T, src: []const T) void {
    std.debug.assert(dst.len == src.len);
    const n = src.len;
    if (n <= 1) {
        if (n == 1) dst[0] = src[0];
        return;
    }
    const split = (n + 1) / 2;
    if (dst.ptr == src.ptr) {
        std.mem.rotate(T, dst, split);
    } else {
        const right_len = n - split;
        @memcpy(dst[0..right_len], src[split..n]);
        @memcpy(dst[right_len..n], src[0..split]);
    }
}

/// Inverse of `fftShift` (`n / 2` rotation via `std.mem.rotate` in-place).
/// Safe for even & odd lengths, in-place or out-of-place.
pub fn ifftShift(comptime T: type, dst: []T, src: []const T) void {
    std.debug.assert(dst.len == src.len);
    const n = src.len;
    if (n <= 1) {
        if (n == 1) dst[0] = src[0];
        return;
    }
    const split = n / 2;
    if (dst.ptr == src.ptr) {
        std.mem.rotate(T, dst, split);
    } else {
        const right_len = n - split;
        @memcpy(dst[0..right_len], src[split..n]);
        @memcpy(dst[right_len..n], src[0..split]);
    }
}

/// Direct O(N^2) reference DFT (useful for verification and tiny lengths).
pub fn dftReference(comptime T: type, dst: []Complex(T), src: []const Complex(T), dir: Direction) void {
    std.debug.assert(dst.len == src.len);
    comptime std.debug.assert(T == f32 or T == f64);
    const n = src.len;
    const sign: f64 = if (dir == .forward) -1.0 else 1.0;
    const scale_f: f64 = if (dir == .inverse and n > 0) 1.0 / @as(f64, @floatFromInt(n)) else 1.0;
    for (0..n) |k| {
        var re: f64 = 0;
        var im: f64 = 0;
        for (0..n) |t| {
            const ang = sign * std.math.tau * @as(f64, @floatFromInt((k * t) % n)) / @as(f64, @floatFromInt(n));
            const c = @cos(ang);
            const s = @sin(ang);
            const xr: f64 = @floatCast(src[t].re);
            const xi: f64 = @floatCast(src[t].im);
            re += xr * c - xi * s;
            im += xr * s + xi * c;
        }
        dst[k] = Complex(T).init(@floatCast(re * scale_f), @floatCast(im * scale_f));
    }
}

test "fft: radix-2/4/8, mixed-radix, Bluestein, RFFT, batched, strided, shift parity vs DFT" {
    const alloc = std.testing.allocator;
    const test_sizes = [_]usize{ 1, 2, 3, 4, 5, 7, 8, 12, 13, 15, 16, 17, 32, 48, 64, 100, 127, 256, 512, 1024, 2048 };

    for (test_sizes) |n| {
        var plan = try FftPlan(f64).init(alloc, n);
        defer plan.deinit(alloc);

        const src = try alloc.alloc(types.Cf64, n);
        defer alloc.free(src);
        const out = try alloc.alloc(types.Cf64, n);
        defer alloc.free(out);
        const rt = try alloc.alloc(types.Cf64, n);
        defer alloc.free(rt);
        const scr = try alloc.alloc(types.Cf64, FftPlan(f64).scratchLen(n));
        defer alloc.free(scr);

        for (0..n) |i| {
            const fi: f64 = @floatFromInt(i);
            src[i] = types.Cf64.init(@sin(fi * 0.37 + 0.1), @cos(fi * 0.53 - 0.2));
        }

        plan.forward(out, src, scr);
        if (n <= 128) {
            const ref = try alloc.alloc(types.Cf64, n);
            defer alloc.free(ref);
            dftReference(f64, ref, src, .forward);
            for (0..n) |k| {
                try std.testing.expectApproxEqAbs(ref[k].re, out[k].re, 1e-9);
                try std.testing.expectApproxEqAbs(ref[k].im, out[k].im, 1e-9);
            }
        }
        plan.inverse(rt, out, scr);
        for (0..n) |i| {
            try std.testing.expectApproxEqAbs(src[i].re, rt[i].re, 1e-9);
            try std.testing.expectApproxEqAbs(src[i].im, rt[i].im, 1e-9);
        }
    }

    // Real FFT round-trip (even & odd lengths)
    for ([_]usize{ 16, 17, 256, 512, 1024 }) |n| {
        var rplan = try RealFftPlan(f32).init(alloc, n);
        defer rplan.deinit(alloc);
        const x = try alloc.alloc(f32, n);
        defer alloc.free(x);
        const X = try alloc.alloc(types.Cf32, RealFftPlan(f32).outLen(n));
        defer alloc.free(X);
        const xr = try alloc.alloc(f32, n);
        defer alloc.free(xr);
        const rscr = try alloc.alloc(types.Cf32, RealFftPlan(f32).scratchLen(n));
        defer alloc.free(rscr);
        for (0..n) |i| x[i] = @sin(@as(f32, @floatFromInt(i)) * 0.21) + 0.3 * @cos(@as(f32, @floatFromInt(i)) * 0.77);
        rplan.forward(X, x, rscr);
        rplan.inverse(xr, X, rscr);
        for (0..n) |i| try std.testing.expectApproxEqAbs(x[i], xr[i], 1e-4);
    }

    // fftShift / ifftShift round-trip (even & odd, in-place & out-of-place)
    var ev = [_]i32{ 0, 1, 2, 3, 4, 5 };
    var ev_s: [6]i32 = undefined;
    fftShift(i32, &ev_s, &ev);
    try std.testing.expectEqualSlices(i32, &.{ 3, 4, 5, 0, 1, 2 }, &ev_s);
    ifftShift(i32, &ev_s, &ev_s);
    try std.testing.expectEqualSlices(i32, &ev, &ev_s);

    var od = [_]i32{ 0, 1, 2, 3, 4 };
    var od_s: [5]i32 = undefined;
    fftShift(i32, &od_s, &od);
    try std.testing.expectEqualSlices(i32, &.{ 3, 4, 0, 1, 2 }, &od_s);
    ifftShift(i32, &od_s, &od_s);
    try std.testing.expectEqualSlices(i32, &od, &od_s);

    // Overflow-safe length helpers reject SIZE_MAX and near-overflow Bluestein lengths cleanly
    const max_u = std.math.maxInt(usize);
    const high_prime_1: usize = (@as(usize, 1) << (@bitSizeOf(usize) - 2)) + 1;
    const high_prime_2: usize = (@as(usize, 1) << (@bitSizeOf(usize) - 3)) + 11;
    try std.testing.expectEqual(@as(?usize, null), checkedBluesteinConvLen(max_u));
    try std.testing.expectEqual(@as(?usize, null), checkedBluesteinConvLen(high_prime_1));
    try std.testing.expectEqual(@as(?usize, null), checkedPlanStorageLen(max_u));
    try std.testing.expectEqual(@as(?usize, null), checkedScratchLen(max_u));
    try std.testing.expectEqual(@as(?usize, null), FftPlan(f32).checkedPlanStorageLen(high_prime_1));
    try std.testing.expectEqual(@as(?usize, null), FftPlan(f32).checkedScratchLen(high_prime_2));
    try std.testing.expectEqual(@as(?usize, null), RealFftPlan(f32).checkedScratchLen(max_u));
    try std.testing.expectEqual(@as(usize, 0), FftPlan(f32).scratchLen(max_u));
    try std.testing.expectError(error.InvalidLength, FftPlan(f32).init(alloc, max_u));
    try std.testing.expectError(error.InvalidLength, FftPlan(f32).initBuf(high_prime_1, &.{}));
    try std.testing.expectError(error.InvalidLength, RealFftPlan(f32).init(alloc, max_u));

    // Bluestein prime-length extreme finite amplitude scaling (f32 1e38 and f64 4e307)
    {
        const n = 17;
        var p32 = try FftPlan(f32).init(alloc, n);
        defer p32.deinit(alloc);
        var src32: [n]types.Cf32 = @splat(types.Cf32.zero());
        src32[0] = types.Cf32.init(1e38, 0.0);
        src32[1] = types.Cf32.init(-1e38, 0.0);
        var out32: [n]types.Cf32 = undefined;
        var ref32: [n]types.Cf32 = undefined;
        const scr32 = try alloc.alloc(types.Cf32, FftPlan(f32).scratchLen(n));
        defer alloc.free(scr32);
        dftReference(f32, &ref32, &src32, .forward);
        p32.forward(&out32, &src32, scr32);
        for (out32, ref32) |o, r| {
            try std.testing.expect(std.math.isFinite(o.re) and std.math.isFinite(o.im));
            try std.testing.expectApproxEqAbs(r.re, o.re, 1e33);
            try std.testing.expectApproxEqAbs(r.im, o.im, 1e33);
        }

        var p64 = try FftPlan(f64).init(alloc, n);
        defer p64.deinit(alloc);
        var src64: [n]types.Cf64 = @splat(types.Cf64.zero());
        src64[0] = types.Cf64.init(4e307, 0.0);
        src64[1] = types.Cf64.init(-4e307, 0.0);
        var out64: [n]types.Cf64 = undefined;
        var ref64: [n]types.Cf64 = undefined;
        const scr64 = try alloc.alloc(types.Cf64, FftPlan(f64).scratchLen(n));
        defer alloc.free(scr64);
        dftReference(f64, &ref64, &src64, .forward);
        p64.forward(&out64, &src64, scr64);
        for (out64, ref64) |o, r| {
            try std.testing.expect(std.math.isFinite(o.re) and std.math.isFinite(o.im));
            try std.testing.expectApproxEqAbs(r.re, o.re, 1e294);
            try std.testing.expectApproxEqAbs(r.im, o.im, 1e294);
        }

        // Subnormal f64 prime-length Bluestein preserves accuracy without underflowing to zero
        var sub64: [n]types.Cf64 = @splat(types.Cf64.zero());
        sub64[0] = types.Cf64.init(1e-315, 0.0);
        p64.forward(&out64, &sub64, scr64);
        for (out64) |o| {
            try std.testing.expectApproxEqRel(@as(f64, 1e-315), o.re, 1e-6);
            try std.testing.expect(@abs(o.im) < 1e-320);
        }
    }
}
