//! Width-Parameterized Freestanding Exact Multi-Limb Modular Arithmetic.
//!
//! Supports arbitrary vector lane widths `W` (`1, 2, 4, 8, ...`) with automatic comptime
//! specialization across CPU architectures:
//! - `x86_64 + avx512ifma`: 8-wide ZMM `vpmadd52{l,h}uq` (and 4-wide/2-wide EVEX when `avx512vl`).
//! - `x86_64 + avxifma`: 4-wide YMM VEX `vpmadd52{l,h}uq` (2x4-wide split for `W == 8`, 2-wide XMM for `W == 2`).
//! - `x86_64` AVX2/SSE2, `aarch64` NEON/SVE2, `riscv64` RVV/scalar, `wasm` SIMD128/scalar, and
//!   freestanding targets: exact portable `u128` multiply-accumulate + native `@Vector` lane ops.
//!
//! Zero libc, allocator, or external dependencies.
//!
//! Example:
//! ```zig
//! const a: libexact.Vec(2) = .{ (1 << 40) + 3, (1 << 50) + 7 };
//! const b: libexact.Vec(2) = .{ (1 << 20) + 5, (1 << 30) + 9 };
//! const zero: libexact.Vec(2) = @splat(0);
//!
//! // Fused 52x52 -> low-52 and high-52 multiply-accumulate
//! const lo: [2]u64 = libexact.madd52lo(2, zero, a, b);
//! const hi: [2]u64 = libexact.madd52hi(2, zero, a, b);
//!
//! const a_arr: [2]u64 = a;
//! const b_arr: [2]u64 = b;
//! for (0..2) |i| {
//!     const exact = @as(u128, a_arr[i]) * @as(u128, b_arr[i]);
//!     const reassembled = @as(u128, lo[i]) | (@as(u128, hi[i]) << 52);
//!     try std.testing.expectEqual(exact, reassembled);
//! }
//! ```

const std = @import("std");
const builtin = @import("builtin");
const cpu = @import("cpu.zig");

/// Vector of `W` 64-bit unsigned lanes.
pub fn Vec(comptime W: usize) type {
    comptime {
        if (W == 0) @compileError("Vec width W must be >= 1");
    }
    return @Vector(W, u64);
}

/// Shift-count vector paired with `Vec(W)`.
pub fn ShiftVec(comptime W: usize) type {
    return @Vector(W, u6);
}

/// Lane count of a Zig `@Vector` type `V` (derived from `@typeInfo` so SIMD loops
/// never repeat hardcoded lane counts at load/store sites).
pub fn vecLen(comptime V: type) comptime_int {
    return switch (@typeInfo(V)) {
        .vector => |info| info.len,
        else => @compileError("expected @Vector type"),
    };
}

/// Zero-overhead bounds-asserted SIMD load of `V` from `slice[offset..]`.
/// Derives the slice window length directly from `V`'s lane count so callers
/// avoid manual `[offset..][0..N].*` slicing.
pub inline fn loadVec(comptime V: type, slice: []const std.meta.Child(V), offset: usize) V {
    const N = comptime vecLen(V);
    std.debug.assert(offset <= slice.len and N <= slice.len - offset);
    return slice[offset..][0..N].*;
}

/// Zero-overhead bounds-asserted SIMD store of `V` into `slice[offset..]`.
/// Derives the slice window length directly from `V`'s lane count so callers
/// avoid manual `[offset..][0..N].*` slicing.
pub inline fn storeVec(comptime V: type, slice: []std.meta.Child(V), offset: usize, value: V) void {
    const N = comptime vecLen(V);
    std.debug.assert(offset <= slice.len and N <= slice.len - offset);
    slice[offset..][0..N].* = value;
}

/// Preferred comptime SIMD `u64` lane width for the compiled target CPU.
pub const NativeWidth: usize = blk: {
    switch (builtin.cpu.arch) {
        .x86_64 => {
            if (std.Target.x86.featureSetHas(builtin.cpu.features, .avx512ifma) or
                std.Target.x86.featureSetHas(builtin.cpu.features, .avx512f))
                break :blk 8;
            if (std.Target.x86.featureSetHas(builtin.cpu.features, .avxifma) or
                std.Target.x86.featureSetHas(builtin.cpu.features, .avx2))
                break :blk 4;
            if (std.Target.x86.featureSetHas(builtin.cpu.features, .sse2))
                break :blk 2;
            break :blk 1;
        },
        .aarch64 => {
            if (std.Target.aarch64.featureSetHas(builtin.cpu.features, .sve2) or
                std.Target.aarch64.featureSetHas(builtin.cpu.features, .sve))
                break :blk 4;
            if (std.Target.aarch64.featureSetHas(builtin.cpu.features, .neon))
                break :blk 2;
            break :blk 1;
        },
        .riscv64 => {
            if (std.Target.riscv.featureSetHas(builtin.cpu.features, .v))
                break :blk 4;
            break :blk 1;
        },
        .wasm32, .wasm64 => {
            if (std.Target.wasm.featureSetHas(builtin.cpu.features, .simd128))
                break :blk 2;
            break :blk 1;
        },
        else => break :blk 1,
    }
};

pub const VecNative = Vec(NativeWidth);

/// Radix-52 limb width matching hardware IFMA (`vpmadd52{l,h}uq` 52x52 multiply-accumulate).
const RADIX_BITS: u6 = 52;
/// Hensel lifting iterations for modular inversion mod `2^52` (6 quadratic steps give 64-bit precision).
const HENSEL_STEPS_52: usize = 6;
/// 3-limb radix-52 Montgomery radix exponent (`3 * 52 = 156` bits, supporting odd `p < 2^155`).
const MONT3_RADIX_BITS: usize = 3 * @as(usize, RADIX_BITS);

/// 52-bit limb mask (`2^52 - 1`) for radix-52 IFMA arithmetic.
pub const MASK52: u64 = (@as(u64, 1) << RADIX_BITS) - 1;

comptime {
    std.debug.assert(MASK52 == (@as(u64, 1) << 52) - 1);
    std.debug.assert(NativeWidth >= 1 and std.math.isPowerOfTwo(NativeWidth));
    std.debug.assert(MONT3_RADIX_BITS == 156);
}

pub inline fn vecMask52(comptime W: usize) Vec(W) {
    return @splat(MASK52);
}

pub const comptime_has_avx512_ifma: bool = builtin.cpu.arch == .x86_64 and
    builtin.zig_backend == .stage2_llvm and
    std.Target.x86.featureSetHas(builtin.cpu.features, .avx512ifma);

pub const comptime_has_avx512_vl_ifma: bool = comptime_has_avx512_ifma and
    std.Target.x86.featureSetHas(builtin.cpu.features, .avx512vl);

pub const comptime_has_avx_ifma: bool = builtin.cpu.arch == .x86_64 and
    builtin.zig_backend == .stage2_llvm and
    std.Target.x86.featureSetHas(builtin.cpu.features, .avxifma);

pub const comptime_has_any_ifma: bool = comptime_has_avx512_ifma or comptime_has_avx_ifma;

/// Runtime probe returning true if the host CPU supports 512-bit AVX-512 IFMA.
pub fn runtimeHasAvx512Ifma() bool {
    return cpu.detectCpuFeatures().hasAvx512Ifma();
}

/// Runtime probe returning true if the host CPU supports 256-bit VEX AVX-IFMA.
pub fn runtimeHasAvxIfma() bool {
    return cpu.detectCpuFeatures().hasAvxIfma();
}

/// Runtime probe returning true if the host CPU supports any hardware IFMA (AVX-512 or AVX-IFMA).
pub fn runtimeHasIfma() bool {
    const f = cpu.detectCpuFeatures();
    return f.hasAvx512Ifma() or f.hasAvxIfma();
}

/// `W`-way 52x52 -> low-52 multiply-accumulate (`acc + ((a & MASK52) * (b & MASK52)) mod 2^52`).
/// Uses ZMM EVEX (`=v`), YMM/XMM EVEX (`=v`) or VEX (`=x`), 2xYMM split for `W == 8` on AVX-IFMA,
/// and exact `u128` portable fallback on all other targets.
pub inline fn madd52lo(comptime W: usize, acc_in: Vec(W), a: Vec(W), b: Vec(W)) Vec(W) {
    if (comptime W == 8 and comptime_has_avx512_ifma) {
        return asm ("vpmadd52luq %[b], %[a], %[acc]"
            : [acc] "=v" (-> Vec(8)),
            : [acc_in] "0" (acc_in),
              [a] "v" (a),
              [b] "v" (b),
        );
    } else if (comptime W == 4 and comptime_has_avx512_vl_ifma) {
        return asm ("vpmadd52luq %[b], %[a], %[acc]"
            : [acc] "=v" (-> Vec(4)),
            : [acc_in] "0" (acc_in),
              [a] "v" (a),
              [b] "v" (b),
        );
    } else if (comptime W == 4 and comptime_has_avx_ifma) {
        return asm ("{vex} vpmadd52luq %[b], %[a], %[acc]"
            : [acc] "=x" (-> Vec(4)),
            : [acc_in] "0" (acc_in),
              [a] "x" (a),
              [b] "x" (b),
        );
    } else if (comptime W == 8 and comptime_has_avx_ifma) {
        const lo_idx = [4]i32{ 0, 1, 2, 3 };
        const hi_idx = [4]i32{ 4, 5, 6, 7 };
        const r_lo = madd52lo(
            4,
            @shuffle(u64, acc_in, undefined, lo_idx),
            @shuffle(u64, a, undefined, lo_idx),
            @shuffle(u64, b, undefined, lo_idx),
        );
        const r_hi = madd52lo(
            4,
            @shuffle(u64, acc_in, undefined, hi_idx),
            @shuffle(u64, a, undefined, hi_idx),
            @shuffle(u64, b, undefined, hi_idx),
        );
        return @shuffle(u64, r_lo, r_hi, [8]i32{ 0, 1, 2, 3, -1, -2, -3, -4 });
    } else if (comptime W == 2 and comptime_has_avx512_vl_ifma) {
        return asm ("vpmadd52luq %[b], %[a], %[acc]"
            : [acc] "=v" (-> Vec(2)),
            : [acc_in] "0" (acc_in),
              [a] "v" (a),
              [b] "v" (b),
        );
    } else if (comptime W == 2 and comptime_has_avx_ifma) {
        return asm ("{vex} vpmadd52luq %[b], %[a], %[acc]"
            : [acc] "=x" (-> Vec(2)),
            : [acc_in] "0" (acc_in),
              [a] "x" (a),
              [b] "x" (b),
        );
    } else {
        var out: [W]u64 = undefined;
        const acc_arr: [W]u64 = acc_in;
        const a_arr: [W]u64 = a;
        const b_arr: [W]u64 = b;
        for (0..W) |i| {
            const p: u128 = @as(u128, a_arr[i] & MASK52) * @as(u128, b_arr[i] & MASK52);
            out[i] = acc_arr[i] +% @as(u64, @truncate(p & MASK52));
        }
        return out;
    }
}

/// `W`-way 52x52 -> high-52 multiply-accumulate (`acc + (((a & MASK52) * (b & MASK52)) >> 52)`).
pub inline fn madd52hi(comptime W: usize, acc_in: Vec(W), a: Vec(W), b: Vec(W)) Vec(W) {
    if (comptime W == 8 and comptime_has_avx512_ifma) {
        return asm ("vpmadd52huq %[b], %[a], %[acc]"
            : [acc] "=v" (-> Vec(8)),
            : [acc_in] "0" (acc_in),
              [a] "v" (a),
              [b] "v" (b),
        );
    } else if (comptime W == 4 and comptime_has_avx512_vl_ifma) {
        return asm ("vpmadd52huq %[b], %[a], %[acc]"
            : [acc] "=v" (-> Vec(4)),
            : [acc_in] "0" (acc_in),
              [a] "v" (a),
              [b] "v" (b),
        );
    } else if (comptime W == 4 and comptime_has_avx_ifma) {
        return asm ("{vex} vpmadd52huq %[b], %[a], %[acc]"
            : [acc] "=x" (-> Vec(4)),
            : [acc_in] "0" (acc_in),
              [a] "x" (a),
              [b] "x" (b),
        );
    } else if (comptime W == 8 and comptime_has_avx_ifma) {
        const lo_idx = [4]i32{ 0, 1, 2, 3 };
        const hi_idx = [4]i32{ 4, 5, 6, 7 };
        const r_lo = madd52hi(
            4,
            @shuffle(u64, acc_in, undefined, lo_idx),
            @shuffle(u64, a, undefined, lo_idx),
            @shuffle(u64, b, undefined, lo_idx),
        );
        const r_hi = madd52hi(
            4,
            @shuffle(u64, acc_in, undefined, hi_idx),
            @shuffle(u64, a, undefined, hi_idx),
            @shuffle(u64, b, undefined, hi_idx),
        );
        return @shuffle(u64, r_lo, r_hi, [8]i32{ 0, 1, 2, 3, -1, -2, -3, -4 });
    } else if (comptime W == 2 and comptime_has_avx512_vl_ifma) {
        return asm ("vpmadd52huq %[b], %[a], %[acc]"
            : [acc] "=v" (-> Vec(2)),
            : [acc_in] "0" (acc_in),
              [a] "v" (a),
              [b] "v" (b),
        );
    } else if (comptime W == 2 and comptime_has_avx_ifma) {
        return asm ("{vex} vpmadd52huq %[b], %[a], %[acc]"
            : [acc] "=x" (-> Vec(2)),
            : [acc_in] "0" (acc_in),
              [a] "x" (a),
              [b] "x" (b),
        );
    } else {
        var out: [W]u64 = undefined;
        const acc_arr: [W]u64 = acc_in;
        const a_arr: [W]u64 = a;
        const b_arr: [W]u64 = b;
        for (0..W) |i| {
            const p: u128 = @as(u128, a_arr[i] & MASK52) * @as(u128, b_arr[i] & MASK52);
            out[i] = acc_arr[i] +% @as(u64, @truncate((p >> 52) & MASK52));
        }
        return out;
    }
}

pub inline fn addMod1Limb(comptime W: usize, a: Vec(W), b: Vec(W), p_v: Vec(W)) Vec(W) {
    const sum = a +% b;
    return @select(u64, sum >= p_v, sum -% p_v, sum);
}

pub inline fn subMod1Limb(comptime W: usize, a: Vec(W), b: Vec(W), p_v: Vec(W)) Vec(W) {
    return @select(u64, a >= b, a -% b, a +% p_v -% b);
}

/// `W`-way 1-limb Crandall modular multiplication mod `p = 2^K - C` (`1 <= K <= 52`, `0 < C < 2^K`).
/// Precondition: every lane holds canonical operands `a[i] < p` and `b[i] < p` (hence `< 2^K <= 2^52`),
/// and every lane of `p_v` equals `(1 << K) - C`.
pub inline fn mul1Limb(comptime W: usize, comptime K: u6, comptime C: u64, p_v: Vec(W), a: Vec(W), b: Vec(W)) Vec(W) {
    comptime {
        if (K == 0 or K > 52) @compileError("mul1Limb requires 1 <= K <= 52");
        if (C == 0 or C >= (@as(u64, 1) << K)) @compileError("mul1Limb requires 0 < C < 2^K");
    }
    const p_scalar: u64 = (@as(u64, 1) << K) - C;
    std.debug.assert(@reduce(.And, p_v == @as(Vec(W), @splat(p_scalar))));
    std.debug.assert(@reduce(.And, a < p_v));
    std.debug.assert(@reduce(.And, b < p_v));
    const c_exact: comptime_int = C;
    const p_const_int: comptime_int = (1 << K) - c_exact;
    const max_in_int: comptime_int = (1 << K) - 1;
    const max_hi_int: comptime_int = (max_in_int * max_in_int) >> K;
    const max_carry_int: comptime_int = (max_in_int + max_hi_int * c_exact) >> K;
    const max_res_int: comptime_int = max_in_int + max_carry_int * c_exact;
    const single_fold_exact: bool = max_res_int < 2 * p_const_int;

    // When large C could exceed `2*p` after one Crandall fold or overflow `carry * C` in `u64`,
    // compute exact `u128` modular reduction per lane.
    if (comptime !single_fold_exact) {
        const a_arr: [W]u64 = a;
        const b_arr: [W]u64 = b;
        const p_arr: [W]u64 = p_v;
        var out: [W]u64 = undefined;
        for (0..W) |i| {
            out[i] = @intCast((@as(u128, a_arr[i]) * @as(u128, b_arr[i])) % @as(u128, p_arr[i]));
        }
        return out;
    }

    const V = Vec(W);
    const S = ShiftVec(W);
    const zero: V = @splat(0);
    const c_v: V = @splat(C);
    const prod_lo = madd52lo(W, zero, a, b);
    const prod_hi = madd52hi(W, zero, a, b);

    if (comptime K == 52) {
        const t1 = madd52lo(W, prod_lo, prod_hi, c_v);
        const hi1 = madd52hi(W, zero, prod_hi, c_v);
        const t1_lo = t1 & vecMask52(W);
        const carry1 = (t1 >> @as(S, @splat(52))) +% hi1;
        const res = t1_lo +% (carry1 *% c_v);
        return @select(u64, res >= p_v, res -% p_v, res);
    } else {
        const mask_k: V = @splat((@as(u64, 1) << K) - 1);
        const shift_k: S = @splat(K);
        const shift_comp: S = @splat(@as(u6, @intCast(52 - @as(u7, K))));
        const lo_k = prod_lo & mask_k;
        const hi_k = (prod_lo >> shift_k) | (prod_hi << shift_comp);
        const t1 = madd52lo(W, lo_k, hi_k, c_v);
        const lo_k1 = t1 & mask_k;
        const needs_hi1 = comptime (((@as(u128, 1) << K) - 1) * @as(u128, C)) >= (@as(u128, 1) << 52);
        const hi_k1 = if (needs_hi1) blk: {
            const hi1 = madd52hi(W, zero, hi_k, c_v);
            break :blk (t1 >> shift_k) +% (hi1 << shift_comp);
        } else (t1 >> shift_k);
        const res = lo_k1 +% (hi_k1 *% c_v);
        return @select(u64, res >= p_v, res -% p_v, res);
    }
}

/// `W`-way 2-limb radix-52 representation for `52 < K <= 96`.
pub fn VecLimb2(comptime W: usize) type {
    return struct {
        l0: Vec(W),
        l1: Vec(W),
    };
}

pub inline fn reduceCrandall2Limb(comptime W: usize, comptime K: u7, comptime C: u64, x: VecLimb2(W)) VecLimb2(W) {
    const V = Vec(W);
    const S = ShiftVec(W);
    const K1: u6 = @intCast(K - 52);
    const mask_k1: V = @splat((@as(u64, 1) << K1) - 1);
    const c_v: V = @splat(C);

    const w0 = x.l0 +% c_v;
    const v0 = w0 & vecMask52(W);
    const v1 = x.l1 +% (w0 >> @as(S, @splat(52)));
    const ge_p = (v1 >> @as(S, @splat(K1))) != @as(V, @splat(0));
    return .{
        .l0 = @select(u64, ge_p, v0, x.l0),
        .l1 = @select(u64, ge_p, v1 & mask_k1, x.l1),
    };
}

pub inline fn addMod2Limb(comptime W: usize, comptime K: u7, comptime C: u64, a: VecLimb2(W), b: VecLimb2(W)) VecLimb2(W) {
    const S = ShiftVec(W);
    const sum0 = a.l0 +% b.l0;
    const carry0 = sum0 >> @as(S, @splat(52));
    const s0 = sum0 & vecMask52(W);
    const s1 = a.l1 +% b.l1 +% carry0;
    return reduceCrandall2Limb(W, K, C, .{ .l0 = s0, .l1 = s1 });
}

pub inline fn subMod2Limb(comptime W: usize, comptime K: u7, comptime C: u64, a: VecLimb2(W), b: VecLimb2(W)) VecLimb2(W) {
    const V = Vec(W);
    const S = ShiftVec(W);
    const K1: u6 = @intCast(K - 52);
    const p0: u64 = (@as(u64, 1) << 52) - C;
    const p1: u64 = (@as(u64, 1) << K1) - 1;
    const p0_v: V = @splat(p0);
    const p1_v: V = @splat(p1);

    const a_ge_b = (a.l1 > b.l1) | ((a.l1 == b.l1) & (a.l0 >= b.l0));
    const ap0 = a.l0 +% p0_v;
    const ap1 = a.l1 +% p1_v +% (ap0 >> @as(S, @splat(52)));
    const t0 = @select(u64, a_ge_b, a.l0, ap0 & vecMask52(W));
    const t1 = @select(u64, a_ge_b, a.l1, ap1);

    const borrow = @select(u64, t0 < b.l0, @as(V, @splat(1)), @as(V, @splat(0)));
    const d0 = (t0 +% (@select(u64, t0 < b.l0, @as(V, @splat(@as(u64, 1) << 52)), @as(V, @splat(0))))) -% b.l0;
    const d1 = t1 -% b.l1 -% borrow;
    return .{ .l0 = d0, .l1 = d1 };
}

/// `W`-way 2-limb Crandall modular multiplication mod `p = 2^K - C` (`52 < K <= 96`, `0 < C < 2^52`).
/// Precondition: every lane holds canonical radix-52 limbs (`l0 < 2^52`, `l1 < 2^(K-52)`)
/// representing canonical residues `a, b < p` (`l0 + l1 * 2^52 < p`).
pub inline fn mul2Limb(comptime W: usize, comptime K: u7, comptime C: u64, a: VecLimb2(W), b: VecLimb2(W)) VecLimb2(W) {
    comptime {
        if (K <= 52 or K > 96) @compileError("mul2Limb requires 52 < K <= 96");
        if (C == 0 or C >= (@as(u64, 1) << 52)) @compileError("mul2Limb requires 0 < C < 2^52");
    }
    const K1: u6 = @intCast(K - 52);
    const K1_comp: u6 = @intCast(52 - K1);
    const p_l0_v: Vec(W) = @splat((@as(u64, 1) << 52) - C);
    const p_l1_v: Vec(W) = @splat((@as(u64, 1) << K1) - 1);
    std.debug.assert(@reduce(.And, a.l0 <= vecMask52(W)));
    std.debug.assert(@reduce(.And, b.l0 <= vecMask52(W)));
    std.debug.assert(@reduce(.And, (a.l1 < p_l1_v) | ((a.l1 == p_l1_v) & (a.l0 < p_l0_v))));
    std.debug.assert(@reduce(.And, (b.l1 < p_l1_v) | ((b.l1 == p_l1_v) & (b.l0 < p_l0_v))));

    const c_exact: comptime_int = C;
    const p_const_int: comptime_int = (1 << K) - c_exact;
    const max_in_int: comptime_int = (1 << K) - 1;
    const max_hi_int: comptime_int = (max_in_int * max_in_int) >> K;
    const max_hi1_int: comptime_int = (max_in_int + max_hi_int * c_exact) >> K;
    const max_f0_int: comptime_int = @as(comptime_int, MASK52) + max_hi1_int * c_exact;
    const max_s_int: comptime_int = max_in_int + max_hi1_int * c_exact;
    const fast_2limb_exact: bool = max_f0_int <= std.math.maxInt(u64) and max_s_int < 2 * p_const_int;
    const needs_hi_b: bool = (((1 << K1) - 1) * c_exact) >= (1 << 52);

    // When C is too large for a single 64-bit second fold (`f0` overflow or `s >= 2*p`),
    // perform exact `u256` modular reduction per lane.
    if (comptime !fast_2limb_exact) {
        const p_u256: u256 = p_const_int;
        const a0: [W]u64 = a.l0;
        const a1: [W]u64 = a.l1;
        const b0: [W]u64 = b.l0;
        const b1: [W]u64 = b.l1;
        var out0: [W]u64 = undefined;
        var out1: [W]u64 = undefined;
        for (0..W) |i| {
            const av: u256 = @as(u256, a0[i]) | (@as(u256, a1[i]) << 52);
            const bv: u256 = @as(u256, b0[i]) | (@as(u256, b1[i]) << 52);
            const prod: u256 = (av * bv) % p_u256;
            out0[i] = @truncate(prod & MASK52);
            out1[i] = @truncate(prod >> 52);
        }
        return .{ .l0 = out0, .l1 = out1 };
    }

    const V = Vec(W);
    const S = ShiftVec(W);
    const zero: V = @splat(0);
    const c_v: V = @splat(C);
    const mask_k1: V = @splat((@as(u64, 1) << K1) - 1);
    const mask52 = vecMask52(W);
    const shift52: S = @splat(52);
    const shift_k1: S = @splat(K1);
    const shift_k1c: S = @splat(K1_comp);

    const p0_raw = madd52lo(W, zero, a.l0, b.l0);
    var p1 = madd52hi(W, zero, a.l0, b.l0);
    p1 = madd52lo(W, p1, a.l0, b.l1);
    p1 = madd52lo(W, p1, a.l1, b.l0);

    var p2 = madd52hi(W, zero, a.l0, b.l1);
    p2 = madd52hi(W, p2, a.l1, b.l0);
    p2 = madd52lo(W, p2, a.l1, b.l1);

    const p3 = madd52hi(W, zero, a.l1, b.l1);

    const l0 = p0_raw;
    const l1 = p1 & mask52;
    const p2_c = p2 +% (p1 >> shift52);
    const l2 = p2_c & mask52;
    const l3 = p3 +% (p2_c >> shift52);

    const lo0 = l0;
    const lo1 = l1 & mask_k1;
    const h0 = (l1 >> shift_k1) | ((l2 & mask_k1) << shift_k1c);
    const h1 = (l2 >> shift_k1) | (l3 << shift_k1c);

    const t0 = madd52lo(W, lo0, h0, c_v);
    var t1 = madd52hi(W, lo1, h0, c_v);
    t1 = madd52lo(W, t1, h1, c_v);

    const r0 = t0 & mask52;
    const t1_c = t1 +% (t0 >> shift52);

    const r1 = t1_c & mask_k1;
    // Include upper 52 bits of `h1 * C` (shifted by `52 - K1`) whenever `(2^K1 - 1) * C >= 2^52`.
    const hi1 = if (comptime needs_hi_b) blk: {
        const hi_b = madd52hi(W, zero, h1, c_v);
        break :blk (t1_c >> shift_k1) +% (hi_b << shift_k1c);
    } else (t1_c >> shift_k1);
    const f0 = r0 +% (hi1 *% c_v);
    const s0 = f0 & mask52;
    const s1 = r1 +% (f0 >> shift52);

    return reduceCrandall2Limb(W, K, C, .{ .l0 = s0, .l1 = s1 });
}

/// `W`-way 3-limb radix-52 representation for `104 < K <= 156`.
pub fn VecLimb3(comptime W: usize) type {
    return struct {
        l0: Vec(W),
        l1: Vec(W),
        l2: Vec(W),
    };
}

pub inline fn pack3U256(val: u256) [3]u64 {
    return .{
        @truncate(val & MASK52),
        @truncate((val >> 52) & MASK52),
        @truncate((val >> 104) & MASK52),
    };
}

pub inline fn unpack3U256(l0: u64, l1: u64, l2: u64) u256 {
    return @as(u256, l0) | (@as(u256, l1) << 52) | (@as(u256, l2) << 104);
}

pub fn mont3ConstantsU256(p: u256) struct { p0: u64, p1: u64, p2: u64, n0_inv: u64, r_mod_p: u256, r2_mod_p: u256 } {
    const p0: u64 = @intCast(p & MASK52);
    const p1: u64 = @intCast((p >> 52) & MASK52);
    const p2: u64 = @intCast((p >> 104) & MASK52);
    var inv: u64 = 1;
    for (0..HENSEL_STEPS_52) |_| {
        inv = inv *% (@as(u64, 2) -% (p0 *% inv));
    }
    const n0_inv = (0 -% (inv & MASK52)) & MASK52;
    const r_mod_p: u256 = @intCast((@as(u384, 1) << MONT3_RADIX_BITS) % @as(u384, p));
    const r2_mod_p: u256 = @intCast((@as(u384, r_mod_p) * @as(u384, r_mod_p)) % @as(u384, p));
    return .{ .p0 = p0, .p1 = p1, .p2 = p2, .n0_inv = n0_inv, .r_mod_p = r_mod_p, .r2_mod_p = r2_mod_p };
}

pub inline fn pack3(val: u128) [3]u64 {
    return .{
        @truncate(val & MASK52),
        @truncate((val >> 52) & MASK52),
        @truncate(val >> 104),
    };
}

pub inline fn unpack3(l0: u64, l1: u64, l2: u64) u128 {
    return @as(u128, l0) | (@as(u128, l1) << 52) | (@as(u128, l2) << 104);
}

pub fn mont3Constants(p: u128) struct { p0: u64, p1: u64, p2: u64, n0_inv: u64, r_mod_p: u128, r2_mod_p: u128 } {
    const c = mont3ConstantsU256(p);
    return .{
        .p0 = c.p0,
        .p1 = c.p1,
        .p2 = c.p2,
        .n0_inv = c.n0_inv,
        .r_mod_p = @intCast(c.r_mod_p),
        .r2_mod_p = @intCast(c.r2_mod_p),
    };
}

pub inline fn reduceMont3(comptime W: usize, p0: u64, p1: u64, p2: u64, x: VecLimb3(W)) VecLimb3(W) {
    const V = Vec(W);
    const p0_v: V = @splat(p0);
    const p1_v: V = @splat(p1);
    const p2_v: V = @splat(p2);
    const zero: V = @splat(0);
    const one: V = @splat(1);
    const radix: V = @splat(@as(u64, 1) << 52);

    const ge_p = (x.l2 > p2_v) |
        ((x.l2 == p2_v) & ((x.l1 > p1_v) | ((x.l1 == p1_v) & (x.l0 >= p0_v))));

    const b0 = @select(u64, x.l0 < p0_v, one, zero);
    const d0 = (x.l0 +% @select(u64, x.l0 < p0_v, radix, zero)) -% p0_v;
    const t1 = p1_v +% b0;
    const b1 = @select(u64, x.l1 < t1, one, zero);
    const d1 = (x.l1 +% @select(u64, x.l1 < t1, radix, zero)) -% t1;
    const d2 = x.l2 -% p2_v -% b1;
    return .{
        .l0 = @select(u64, ge_p, d0, x.l0),
        .l1 = @select(u64, ge_p, d1, x.l1),
        .l2 = @select(u64, ge_p, d2, x.l2),
    };
}

/// Maximum radix-52 limb count supported by generic `montProduct` (`11 * 52 = 572` bits).
pub const max_mont_limbs = 11;

/// `W`-way Radix-52 CIOS for odd moduli below half the Montgomery radix.
/// Pass null for `b` to reduce `a` without multiplying. Returns a normalized value below `2*p`.
pub inline fn montProduct(
    comptime W: usize,
    comptime L: usize,
    p: [L]Vec(W),
    n0_inv: Vec(W),
    a: [L]Vec(W),
    b: ?[L]Vec(W),
) [L]Vec(W) {
    @setEvalBranchQuota(16_384);
    comptime std.debug.assert(L >= 2 and L <= max_mont_limbs);
    const V = Vec(W);
    const S = ShiftVec(W);
    const zero: V = @splat(0);
    const shift52: S = @splat(52);
    const mask52 = vecMask52(W);
    var t: [L]V = if (b == null) a else @splat(zero);

    inline for (0..L) |i| {
        const ai = a[i];
        const low = if (b) |rhs| madd52lo(W, t[0], ai, rhs[0]) else t[0];
        const m = madd52lo(W, zero, low, n0_inv);
        const canceled = madd52lo(W, low, m, p[0]);

        inline for (1..L) |j| {
            const ab = if (b) |rhs| madd52hi(W, madd52lo(W, t[j], ai, rhs[j]), ai, rhs[j - 1]) else t[j];
            t[j - 1] = madd52hi(W, madd52lo(W, ab, m, p[j]), m, p[j - 1]);
        }
        t[0] +%= canceled >> shift52;
        const top = if (b) |rhs| madd52hi(W, zero, ai, rhs[L - 1]) else zero;
        t[L - 1] = madd52hi(W, top, m, p[L - 1]);
    }

    var carry = zero;
    inline for (0..L) |j| {
        const sum = t[j] +% carry;
        t[j] = sum & mask52;
        carry = sum >> shift52;
    }
    return t;
}

/// `W`-way 3-limb radix-52 Montgomery multiplication for odd `p < 2^155`.
/// Precondition: modulus limbs satisfy `p0, p1, p2 < 2^52` (`p0` odd, `p < 2^155`),
/// and every lane of `a` and `b` holds canonical radix-52 limbs (`l0, l1, l2 < 2^52`)
/// representing canonical residues `a, b < p`.
pub inline fn mulMont3Limb(comptime W: usize, p0: u64, p1: u64, p2: u64, n0_inv: u64, a: VecLimb3(W), b: VecLimb3(W)) VecLimb3(W) {
    std.debug.assert(p0 <= MASK52 and p1 <= MASK52 and p2 <= MASK52 and (p0 & 1) == 1);
    std.debug.assert(@reduce(.And, a.l0 <= vecMask52(W)) and @reduce(.And, a.l1 <= vecMask52(W)) and @reduce(.And, a.l2 <= vecMask52(W)));
    std.debug.assert(@reduce(.And, b.l0 <= vecMask52(W)) and @reduce(.And, b.l1 <= vecMask52(W)) and @reduce(.And, b.l2 <= vecMask52(W)));
    const t = montProduct(W, 3, .{ @splat(p0), @splat(p1), @splat(p2) }, @splat(n0_inv), .{ a.l0, a.l1, a.l2 }, .{ b.l0, b.l1, b.l2 });
    return reduceMont3(W, p0, p1, p2, .{ .l0 = t[0], .l1 = t[1], .l2 = t[2] });
}

pub inline fn addMod3Limb(comptime W: usize, p0: u64, p1: u64, p2: u64, a: VecLimb3(W), b: VecLimb3(W)) VecLimb3(W) {
    const S = ShiftVec(W);
    const shift52: S = @splat(52);
    const mask52 = vecMask52(W);
    const s0 = a.l0 +% b.l0;
    const l0 = s0 & mask52;
    const s1 = a.l1 +% b.l1 +% (s0 >> shift52);
    const l1 = s1 & mask52;
    const l2 = a.l2 +% b.l2 +% (s1 >> shift52);
    return reduceMont3(W, p0, p1, p2, .{ .l0 = l0, .l1 = l1, .l2 = l2 });
}

pub inline fn subMod3Limb(comptime W: usize, p0: u64, p1: u64, p2: u64, a: VecLimb3(W), b: VecLimb3(W)) VecLimb3(W) {
    const V = Vec(W);
    const S = ShiftVec(W);
    const shift52: S = @splat(52);
    const mask52 = vecMask52(W);
    const zero: V = @splat(0);
    const one: V = @splat(1);
    const radix: V = @splat(@as(u64, 1) << 52);
    const p0_v: V = @splat(p0);
    const p1_v: V = @splat(p1);
    const p2_v: V = @splat(p2);

    const a_ge_b = (a.l2 > b.l2) |
        ((a.l2 == b.l2) & ((a.l1 > b.l1) | ((a.l1 == b.l1) & (a.l0 >= b.l0))));

    const ap0 = a.l0 +% p0_v;
    const c0 = ap0 >> shift52;
    const ap1 = a.l1 +% p1_v +% c0;
    const c1 = ap1 >> shift52;
    const ap2 = a.l2 +% p2_v +% c1;

    const t0 = @select(u64, a_ge_b, a.l0, ap0 & mask52);
    const t1 = @select(u64, a_ge_b, a.l1, ap1 & mask52);
    const t2 = @select(u64, a_ge_b, a.l2, ap2);

    const br0 = @select(u64, t0 < b.l0, one, zero);
    const d0 = (t0 +% @select(u64, t0 < b.l0, radix, zero)) -% b.l0;

    const rhs1 = b.l1 +% br0;
    const br1 = @select(u64, t1 < rhs1, one, zero);
    const d1 = (t1 +% @select(u64, t1 < rhs1, radix, zero)) -% rhs1;

    const d2 = t2 -% b.l2 -% br1;
    return .{ .l0 = d0, .l1 = d1, .l2 = d2 };
}

pub inline fn negMod3Limb(comptime W: usize, p0: u64, p1: u64, p2: u64, a: VecLimb3(W)) VecLimb3(W) {
    const V = Vec(W);
    const zero: V = @splat(0);
    const one: V = @splat(1);
    const radix: V = @splat(@as(u64, 1) << 52);
    const p0_v: V = @splat(p0);
    const p1_v: V = @splat(p1);
    const p2_v: V = @splat(p2);

    const is_z = (a.l0 == zero) & (a.l1 == zero) & (a.l2 == zero);
    const b0 = @select(u64, p0_v < a.l0, one, zero);
    const d0 = (p0_v +% @select(u64, p0_v < a.l0, radix, zero)) -% a.l0;

    const rhs1 = a.l1 +% b0;
    const b1 = @select(u64, p1_v < rhs1, one, zero);
    const d1 = (p1_v +% @select(u64, p1_v < rhs1, radix, zero)) -% rhs1;

    const d2 = p2_v -% a.l2 -% b1;
    return .{
        .l0 = @select(u64, is_z, zero, d0),
        .l1 = @select(u64, is_z, zero, d1),
        .l2 = @select(u64, is_z, zero, d2),
    };
}

/// Half-CIOS `W`-way 3-limb Montgomery reduction `a * 2^(-156) mod p` for `a < p < 2^155`.
pub inline fn montRed3Limb(comptime W: usize, p0: u64, p1: u64, p2: u64, n0_inv: u64, a: VecLimb3(W)) VecLimb3(W) {
    const V = Vec(W);
    const S = ShiftVec(W);
    const zero: V = @splat(0);
    const p0_v: V = @splat(p0);
    const p1_v: V = @splat(p1);
    const p2_v: V = @splat(p2);
    const n0_v: V = @splat(n0_inv);
    const shift52: S = @splat(52);
    const mask52 = vecMask52(W);

    var t0 = a.l0;
    var t1 = a.l1;
    var t2 = a.l2;

    inline for (0..3) |_| {
        const m = madd52lo(W, zero, t0, n0_v) & mask52;
        const w0 = madd52lo(W, t0, m, p0_v);
        const wc0 = w0 >> shift52;
        const w1 = madd52hi(W, madd52lo(W, t1, m, p1_v), m, p0_v) +% wc0;
        const w2 = madd52hi(W, madd52lo(W, t2, m, p2_v), m, p1_v) +% (w1 >> shift52);
        const w3 = madd52hi(W, zero, m, p2_v) +% (w2 >> shift52);
        t0 = w1 & mask52;
        t1 = w2 & mask52;
        t2 = w3;
    }
    return .{ .l0 = t0, .l1 = t1, .l2 = t2 };
}

// =============================================================================
// Self-contained multi-width differential tests
// =============================================================================

fn refAddMod(comptime T: type, a: T, b: T, m: T) T {
    const r = @addWithOverflow(a, b);
    return if (r[1] != 0 or r[0] >= m) r[0] -% m else r[0];
}

fn refSubMod(comptime T: type, a: T, b: T, m: T) T {
    return if (a >= b) a - b else m - (b - a);
}

fn refNegMod(comptime T: type, a: T, m: T) T {
    return if (a == 0) 0 else m - a;
}

fn refMulMod(comptime T: type, a: T, b: T, m: T) T {
    const Wide = @Int(.unsigned, @max(128, @bitSizeOf(T) * 2));
    return @intCast((@as(Wide, a) * @as(Wide, b)) % @as(Wide, m));
}

fn refInvMod(comptime T: type, a_in: T, m: T) ?T {
    const a0 = a_in % m;
    if (a0 == 0) return null;
    var t: T = 0;
    var new_t: T = 1;
    var r: T = m;
    var new_r: T = a0;
    while (new_r != 0) {
        const q = r / new_r;
        const rem = r % new_r;
        r = new_r;
        new_r = rem;
        const qt = refMulMod(T, q % m, new_t, m);
        const next_t = refSubMod(T, t, qt, m);
        t = new_t;
        new_t = next_t;
    }
    return if (r == 1) t else null;
}

fn fuzzWidth(comptime W: usize) !void {
    @setEvalBranchQuota(10_000);
    // Deterministic differential-fuzz seed (date tag 2026-12-07, radix-52 IFMA domain).
    const test_seed: u64 = 0x2026_1207_5252_1f3a;
    var prng = std.Random.DefaultPrng.init(test_seed +% W);
    const rand = prng.random();

    // 1) 1-limb Crandall primes p = 2^k - c (k <= 52):
    //    - 2^36 - 5    (smallest 36-bit Crandall prime)
    //    - 2^38 - 3213 (wide-offset 38-bit Crandall prime exercising multi-bit c)
    //    - 2^50 - 27   (50-bit Crandall prime exercising K < 52 high-carry fold where (2^K - 1) * C >= 2^52)
    //    - 2^52 - 173  (full-limb 52-bit Crandall prime exercising K == 52 carry path)
    const c1s = [_]struct { k: u6, c: u64, p: u64 }{
        .{ .k = 36, .c = 5, .p = 0x0000_000f_ffff_fffb },
        .{ .k = 38, .c = 3213, .p = 0x0000_003f_ffff_f373 },
        .{ .k = 50, .c = 27, .p = 0x0003_ffff_ffff_ffe5 },
        .{ .k = 52, .c = 173, .p = 0x000f_ffff_ffff_ff53 },
    };
    inline for (c1s) |cv| {
        comptime std.debug.assert((@as(u64, 1) << cv.k) - cv.c == cv.p);
        const p_v: Vec(W) = @splat(cv.p);
        for (0..64) |iter| {
            var a_arr: [W]u64 = undefined;
            var b_arr: [W]u64 = undefined;
            for (0..W) |lane| {
                if (iter == 0) {
                    const edge = [_]u64{ 0, 1, cv.c, cv.p - 1, cv.p - 2, cv.p - cv.c, cv.p / 2, 0x12345 };
                    a_arr[lane] = edge[lane & 7] % cv.p;
                    b_arr[lane] = edge[(lane * 3 + 1) & 7] % cv.p;
                } else {
                    a_arr[lane] = rand.int(u64) % cv.p;
                    b_arr[lane] = rand.int(u64) % cv.p;
                }
            }
            const got_mul: [W]u64 = mul1Limb(W, cv.k, cv.c, p_v, a_arr, b_arr);
            const got_add: [W]u64 = addMod1Limb(W, a_arr, b_arr, p_v);
            const got_sub: [W]u64 = subMod1Limb(W, a_arr, b_arr, p_v);
            for (0..W) |lane| {
                try std.testing.expectEqual(refMulMod(u64, a_arr[lane], b_arr[lane], cv.p), got_mul[lane]);
                try std.testing.expectEqual(refAddMod(u64, a_arr[lane], b_arr[lane], cv.p), got_add[lane]);
                try std.testing.expectEqual(refSubMod(u64, a_arr[lane], b_arr[lane], cv.p), got_sub[lane]);
            }
        }
    }

    // 2) 2-limb Crandall primes p = 2^k - c (52 < k <= 96):
    //    - 2^54 - 1341 (minimal 2-limb boundary: 2 bits in upper limb)
    //    - 2^64 - 189  (64-bit Crandall prime)
    //    - 2^80 - 65   (80-bit Crandall prime)
    //    - 2^96 - 17   (96-bit Crandall prime at upper 2-limb boundary)
    const c2s = [_]struct { k: u7, c: u64, p: u128 }{
        .{ .k = 54, .c = 1341, .p = 0x003f_ffff_ffff_fac3 },
        .{ .k = 64, .c = 189, .p = 0xffff_ffff_ffff_ff43 },
        .{ .k = 80, .c = 65, .p = 0xffffffffffffffffffbf },
        .{ .k = 96, .c = 17, .p = 0xffffffffffffffffffffffef },
    };
    inline for (c2s) |cv| {
        comptime std.debug.assert((@as(u128, 1) << cv.k) - cv.c == cv.p);
        for (0..64) |_| {
            var a0: [W]u64 = undefined;
            var a1: [W]u64 = undefined;
            var b0: [W]u64 = undefined;
            var b1: [W]u64 = undefined;
            var a_u128: [W]u128 = undefined;
            var b_u128: [W]u128 = undefined;
            for (0..W) |lane| {
                const av = rand.int(u128) % cv.p;
                const bv = rand.int(u128) % cv.p;
                a_u128[lane] = av;
                b_u128[lane] = bv;
                a0[lane] = @intCast(av & MASK52);
                a1[lane] = @intCast(av >> 52);
                b0[lane] = @intCast(bv & MASK52);
                b1[lane] = @intCast(bv >> 52);
            }
            const got_m = mul2Limb(W, cv.k, cv.c, .{ .l0 = a0, .l1 = a1 }, .{ .l0 = b0, .l1 = b1 });
            const got_a = addMod2Limb(W, cv.k, cv.c, .{ .l0 = a0, .l1 = a1 }, .{ .l0 = b0, .l1 = b1 });
            const got_s = subMod2Limb(W, cv.k, cv.c, .{ .l0 = a0, .l1 = a1 }, .{ .l0 = b0, .l1 = b1 });
            const m0: [W]u64 = got_m.l0;
            const m1: [W]u64 = got_m.l1;
            const ad0: [W]u64 = got_a.l0;
            const ad1: [W]u64 = got_a.l1;
            const sb0: [W]u64 = got_s.l0;
            const sb1: [W]u64 = got_s.l1;
            for (0..W) |lane| {
                const gm: u128 = @as(u128, m0[lane]) | (@as(u128, m1[lane]) << 52);
                const ga: u128 = @as(u128, ad0[lane]) | (@as(u128, ad1[lane]) << 52);
                const gs: u128 = @as(u128, sb0[lane]) | (@as(u128, sb1[lane]) << 52);
                try std.testing.expectEqual(refMulMod(u128, a_u128[lane], b_u128[lane], cv.p), gm);
                try std.testing.expectEqual(refAddMod(u128, a_u128[lane], b_u128[lane], cv.p), ga);
                try std.testing.expectEqual(refSubMod(u128, a_u128[lane], b_u128[lane], cv.p), gs);
            }
        }
    }

    // 3) 3-limb odd Montgomery test primes (104 < bitlen(p) <= 128 < 155):
    //    - SEC 2 v2 §2.2.1 secp112r1 field prime p = (2^128 - 3) / 76439 (112 bits)
    //    - Two 128-bit non-sparse odd moduli exercising full 3-limb carry propagation
    const p_monts = [_]u128{
        0xdb7c2abf62e35e668076bead208b, // SEC 2 secp112r1 prime
        0x91e871f6ce770231df3fcc62d6ef8a9b, // 128-bit generic odd modulus
        0x800035859fb80c906d94fd828a58b687, // 128-bit high-bit-set odd modulus
    };
    for (p_monts) |pm| {
        const mc = mont3Constants(pm);
        const r_inv = refInvMod(u128, mc.r_mod_p, pm).?;
        for (0..48) |_| {
            var a0: [W]u64 = undefined;
            var a1: [W]u64 = undefined;
            var a2: [W]u64 = undefined;
            var b0: [W]u64 = undefined;
            var b1: [W]u64 = undefined;
            var b2: [W]u64 = undefined;
            var avs: [W]u128 = undefined;
            var bvs: [W]u128 = undefined;
            for (0..W) |lane| {
                const av = rand.int(u128) % pm;
                const bv = rand.int(u128) % pm;
                avs[lane] = av;
                bvs[lane] = bv;
                const ap = pack3(av);
                const bp = pack3(bv);
                a0[lane] = ap[0];
                a1[lane] = ap[1];
                a2[lane] = ap[2];
                b0[lane] = bp[0];
                b1[lane] = bp[1];
                b2[lane] = bp[2];
            }
            const av_v: VecLimb3(W) = .{ .l0 = a0, .l1 = a1, .l2 = a2 };
            const bv_v: VecLimb3(W) = .{ .l0 = b0, .l1 = b1, .l2 = b2 };
            const got = mulMont3Limb(W, mc.p0, mc.p1, mc.p2, mc.n0_inv, av_v, bv_v);
            const got_red = montRed3Limb(W, mc.p0, mc.p1, mc.p2, mc.n0_inv, av_v);
            const got_add = addMod3Limb(W, mc.p0, mc.p1, mc.p2, av_v, bv_v);
            const got_sub = subMod3Limb(W, mc.p0, mc.p1, mc.p2, av_v, bv_v);
            const got_neg = negMod3Limb(W, mc.p0, mc.p1, mc.p2, av_v);
            const g0: [W]u64 = got.l0;
            const g1: [W]u64 = got.l1;
            const g2: [W]u64 = got.l2;
            const r0: [W]u64 = got_red.l0;
            const r1: [W]u64 = got_red.l1;
            const r2: [W]u64 = got_red.l2;
            const ad0: [W]u64 = got_add.l0;
            const ad1: [W]u64 = got_add.l1;
            const ad2: [W]u64 = got_add.l2;
            const sb0: [W]u64 = got_sub.l0;
            const sb1: [W]u64 = got_sub.l1;
            const sb2: [W]u64 = got_sub.l2;
            const ng0: [W]u64 = got_neg.l0;
            const ng1: [W]u64 = got_neg.l1;
            const ng2: [W]u64 = got_neg.l2;
            for (0..W) |lane| {
                const exp_m = refMulMod(u128, refMulMod(u128, avs[lane], bvs[lane], pm), r_inv, pm);
                const exp_r = refMulMod(u128, avs[lane], r_inv, pm);
                try std.testing.expectEqual(exp_m, unpack3(g0[lane], g1[lane], g2[lane]));
                try std.testing.expectEqual(exp_r, unpack3(r0[lane], r1[lane], r2[lane]));
                try std.testing.expectEqual(refAddMod(u128, avs[lane], bvs[lane], pm), unpack3(ad0[lane], ad1[lane], ad2[lane]));
                try std.testing.expectEqual(refSubMod(u128, avs[lane], bvs[lane], pm), unpack3(sb0[lane], sb1[lane], sb2[lane]));
                try std.testing.expectEqual(refNegMod(u128, avs[lane], pm), unpack3(ng0[lane], ng1[lane], ng2[lane]));
            }
        }
    }
}

test "wide_arith: loadVec and storeVec round-trip across widths" {
    inline for (.{ 1, 2, 4, 8 }) |W| {
        const V = Vec(W);
        var buf: [2 * W + 3]u64 = undefined;
        for (&buf, 0..) |*slot, idx| slot.* = @as(u64, idx) * 17 + 3;
        const v0 = loadVec(V, &buf, 1);
        const v1 = v0 +% @as(V, @splat(5));
        storeVec(V, &buf, W + 2, v1);
        const roundtrip = loadVec(V, &buf, W + 2);
        try std.testing.expectEqual(v1, roundtrip);
    }
}

test "wide_arith: differential fuzz across widths W = 1, 2, 4, 8 and runtime IFMA parity" {
    inline for (.{ 1, 2, 4, 8 }) |W| {
        try fuzzWidth(W);
    }
    if (comptime comptime_has_avx512_ifma) {
        try std.testing.expect(runtimeHasAvx512Ifma());
    }
    if (comptime comptime_has_avx_ifma) {
        try std.testing.expect(runtimeHasAvxIfma());
    }
}

test "wide_arith: large-C mul1Limb and mul2Limb exact modular reduction regressions" {
    @setEvalBranchQuota(20_000);
    var prng = std.Random.DefaultPrng.init(0x2026_1228_cafe_5296);
    const rand = prng.random();

    // Large-C 1-limb Crandall primes where single fold exceeds 2*p or wraps u64.
    const large_c1 = [_]struct { k: u6, c: u64 }{
        .{ .k = 52, .c = 0x80000a5 },
        .{ .k = 50, .c = 0x4000133 },
        .{ .k = 32, .c = 0x7fff_fff5 },
    };
    inline for (large_c1) |cv| {
        const p: u64 = (@as(u64, 1) << cv.k) - cv.c;
        inline for (.{ 1, 2, 4, 8 }) |W| {
            const p_v: Vec(W) = @splat(p);
            const pm1: Vec(W) = @splat(p - 1);
            const got_edge: [W]u64 = mul1Limb(W, cv.k, cv.c, p_v, pm1, pm1);
            for (0..W) |lane| {
                try std.testing.expectEqual(@as(u64, 1), got_edge[lane]);
            }
            for (0..32) |_| {
                var a_arr: [W]u64 = undefined;
                var b_arr: [W]u64 = undefined;
                for (0..W) |lane| {
                    a_arr[lane] = rand.int(u64) % p;
                    b_arr[lane] = rand.int(u64) % p;
                }
                const got: [W]u64 = mul1Limb(W, cv.k, cv.c, p_v, a_arr, b_arr);
                for (0..W) |lane| {
                    try std.testing.expectEqual(refMulMod(u64, a_arr[lane], b_arr[lane], p), got[lane]);
                }
            }
        }
    }

    // Large-C 2-limb Crandall primes exercising hi_b = madd52hi(h1, C) and wide fallback.
    const large_c2 = [_]struct { k: u7, c: u64 }{
        .{ .k = 96, .c = 0x5d5 },
        .{ .k = 96, .c = 1001 },
        .{ .k = 96, .c = 0x1_0000_0005 },
        .{ .k = 54, .c = 0x1000_0005 },
    };
    inline for (large_c2) |cv| {
        const p: u128 = (@as(u128, 1) << cv.k) - cv.c;
        inline for (.{ 1, 2, 4, 8 }) |W| {
            const pm1 = p - 1;
            const edge_va: VecLimb2(W) = .{
                .l0 = @splat(@intCast(pm1 & MASK52)),
                .l1 = @splat(@intCast(pm1 >> 52)),
            };
            const got_edge = mul2Limb(W, cv.k, cv.c, edge_va, edge_va);
            const ge0: [W]u64 = got_edge.l0;
            const ge1: [W]u64 = got_edge.l1;
            for (0..W) |lane| {
                const actual: u128 = @as(u128, ge0[lane]) | (@as(u128, ge1[lane]) << 52);
                try std.testing.expectEqual(@as(u128, 1), actual);
            }
            for (0..32) |_| {
                var a0: [W]u64 = undefined;
                var a1: [W]u64 = undefined;
                var b0: [W]u64 = undefined;
                var b1: [W]u64 = undefined;
                var a_u128: [W]u128 = undefined;
                var b_u128: [W]u128 = undefined;
                for (0..W) |lane| {
                    const av = rand.int(u128) % p;
                    const bv = rand.int(u128) % p;
                    a_u128[lane] = av;
                    b_u128[lane] = bv;
                    a0[lane] = @intCast(av & MASK52);
                    a1[lane] = @intCast(av >> 52);
                    b0[lane] = @intCast(bv & MASK52);
                    b1[lane] = @intCast(bv >> 52);
                }
                const got = mul2Limb(W, cv.k, cv.c, .{ .l0 = a0, .l1 = a1 }, .{ .l0 = b0, .l1 = b1 });
                const g0: [W]u64 = got.l0;
                const g1: [W]u64 = got.l1;
                for (0..W) |lane| {
                    const actual: u128 = @as(u128, g0[lane]) | (@as(u128, g1[lane]) << 52);
                    try std.testing.expectEqual(refMulMod(u128, a_u128[lane], b_u128[lane], p), actual);
                }
            }
        }
    }
}
