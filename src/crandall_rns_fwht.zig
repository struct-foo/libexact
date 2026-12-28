//! Multi-Architecture `24 x 50-bit` Crandall-Prime RNS 4-Array Complex FWHT Engine
//! + Freestanding Dual-Target Core Primitives.
//!
//! - `NUM_PRIMES = 24` distinct primes `p_j = 2^50 - c_j` with odd `c_j <= 675` (`10` bits).
//! - Total RNS modulus `M = prod p_j > 2^1199.9999` (signed range `(-M/2, M/2)` exceeds `+-2^1198`).
//! - Every element `a < 2^50` fits natively in ONE radix-52 limb with 2 bits of lazy headroom.
//! - Exact 1280-bit signed Garner/CRT reconstruction (`GarnerCrt24`).
//! - Width-parameterized SIMD kernels (`Vec(W)`) auto-specialized for `NativeWidth` across
//!   AVX-512 IFMA (`W=8`), AVX-IFMA / AVX2 / SVE2 / RVV (`W=4`), SSE2 / NEON / WASM SIMD128 (`W=2`),
//!   and scalar (`W=1`), with optional multi-object runtime dispatch for batch entrypoints.
//! - Freestanding single-return-path scalar/PTX primitives (`fwhtButterflyPair`, `mulModCrandall50`,
//!   `karatsubaPointwiseElem`, `fwhtGlobalStageElem`, `fwhtSmemBlock512`, `fwhtSmemBlock512Host`).
//!
//! Example:
//! ```zig
//! const rns = libexact.crandall_rns_fwht;
//! const c = rns.CRANDALL_CS[0];
//! const p = rns.PRIMES[0];
//!
//! // 1) Batch Crandall-50 modular multiplication
//! const a = [_]u64{ 12, 34, 56, 78 };
//! const b = [_]u64{ 9, 10, 11, 12 };
//! var prod: [4]u64 = undefined;
//! libexact.mulModCrandall50Batch(c, p, &prod, &a, &b);
//! try std.testing.expectEqual(@as(u64, 108), prod[0]);
//!
//! // 2) In-place Walsh-Hadamard transform (self-inverse up to scaling by 2^s)
//! var vec = [_]u64{ 1, 2, 3, 4 };
//! libexact.fwhtInPlaceMod50(2, &vec, c);
//! libexact.fwhtInPlaceMod50(2, &vec, c);
//! const inv4 = rns.invPow2Mod50(2, p);
//! try std.testing.expectEqual(@as(u64, 3), rns.mulMod50Scalar(vec[2], inv4, p));
//!
//! // 3) Exact 1280-bit signed Garner CRT round-trip
//! const crt = libexact.GarnerCrt24.init();
//! const x: rns.I1280 = -(@as(rns.I1280, 1) << 600) + 42;
//! const residues = crt.decomposeSigned(x);
//! try std.testing.expectEqual(x, crt.reconstructSigned(&residues));
//! ```

const std = @import("std");
const builtin = @import("builtin");
const wide = @import("wide_arith.zig");
const dispatch = @import("dispatch.zig");

pub const Vec = wide.Vec;
pub const ShiftVec = wide.ShiftVec;
pub const NativeWidth = wide.NativeWidth;

/// Number of 50-bit Crandall primes in the RNS basis (`24 * 50 = 1200` bits dynamic range).
pub const NUM_PRIMES: usize = 24;
/// Bit width of each Crandall modulus `p_j = 2^50 - c_j` (fits in one 52-bit IFMA limb with 2 guard bits).
pub const PRIME_BITS: u6 = 50;
/// `2^50` modulus base for Crandall-50 folding (`2^50 == c_j (mod p_j)`).
pub const ONE_50: u64 = @as(u64, 1) << PRIME_BITS;
/// Low 50-bit mask (`2^50 - 1`) for splitting 100-bit products into `(lo50, hi50)`.
pub const MASK_50: u64 = ONE_50 - 1;
/// Shared-memory FWHT CTA tile length (`2^9 = 512` elements, 9 radix-2 stages).
pub const SMEM_TILE_LEN: usize = 512;
/// Threads per shared-memory FWHT CTA tile (2 elements per thread = `SMEM_TILE_LEN / 2`).
pub const SMEM_THREADS: usize = 256;

/// Radix-2 FWHT stages fused inside one `SMEM_TILE_LEN` tile (`log2(512) = 9`).
const SMEM_STAGES: usize = std.math.log2_int(usize, SMEM_TILE_LEN);
/// Maximum bit-width of Crandall offsets `c_j` (`c_j <= 675 < 2^10`).
const CRANDALL_MAX_C_BITS: u6 = 10;
/// Shift aligning the upper 64-bit product word above `prod_lo >> 50` (`64 - 50 = 14`).
const HI50_SHIFT_U64: u6 = @intCast(@bitSizeOf(u64) - @as(comptime_int, PRIME_BITS));
/// Shift aligning the upper 52-bit IFMA limb above `prod_lo >> 50` (`52 - 50 = 2`).
const HI50_SHIFT_RADIX52: u6 = @intCast(52 - @as(comptime_int, PRIME_BITS));

/// RNS dynamic range (`24 * 50 = 1200` bits) plus 80 bits of sign/guard headroom,
/// rounding cleanly to a 64-bit word boundary (`1200 + 80 = 1280 = 20 * 64` bits).
const CRT_DYNAMIC_BITS: usize = NUM_PRIMES * PRIME_BITS;
const CRT_GUARD_BITS: usize = 80;
const CRT_BITS: usize = CRT_DYNAMIC_BITS + CRT_GUARD_BITS;

/// The 24 smallest odd offsets `c_j <= 675` making `p_j = 2^50 - c_j` prime.
pub const CRANDALL_CS = [NUM_PRIMES]u64{
    27,  35,  51,  71,  113, 117, 131, 161,
    195, 233, 267, 341, 351, 377, 423, 447,
    545, 591, 603, 611, 651, 653, 665, 675,
};

/// The 24 distinct 50-bit Crandall primes `p_j = 2^50 - CRANDALL_CS[j]`.
pub const PRIMES: [NUM_PRIMES]u64 = blk: {
    var ps: [NUM_PRIMES]u64 = undefined;
    for (0..NUM_PRIMES) |i| ps[i] = ONE_50 - CRANDALL_CS[i];
    break :blk ps;
};

/// Exact signed/unsigned 1280-bit integer types for full-range CRT reconstruction:
/// `24 * 50 = 1200` bits product dynamic range + 80 bits sign/guard headroom,
/// rounded to a 64-bit word boundary (`1280 = 20 * 64` bits).
pub const I1280 = @Int(.signed, CRT_BITS);
pub const U1280 = @Int(.unsigned, CRT_BITS);

comptime {
    std.debug.assert(CRT_BITS == 1280 and CRT_BITS % 64 == 0);
    std.debug.assert(SMEM_TILE_LEN == 2 * SMEM_THREADS);
    std.debug.assert((@as(usize, 1) << SMEM_STAGES) == SMEM_TILE_LEN);
    // Verify CRANDALL_CS / PRIMES invariants: odd, < 2^10, strictly increasing (hence distinct), and p_j = 2^50 - c_j.
    for (0..NUM_PRIMES) |i| {
        std.debug.assert(CRANDALL_CS[i] > 0);
        std.debug.assert((CRANDALL_CS[i] & 1) == 1);
        std.debug.assert(CRANDALL_CS[i] < (@as(u64, 1) << CRANDALL_MAX_C_BITS));
        std.debug.assert(PRIMES[i] == ONE_50 - CRANDALL_CS[i]);
        if (i > 0) std.debug.assert(CRANDALL_CS[i] > CRANDALL_CS[i - 1]);
    }
}

pub const ButterflyPair = struct {
    sum: u64,
    diff: u64,
};

pub const ComplexPair = struct {
    re: u64,
    im: u64,
};

/// Single-return-path branchless modular addition mod `p < 2^50`.
pub inline fn addMod50(a: u64, b: u64, p: u64) u64 {
    const s = a +% b;
    return if (s >= p) s -% p else s;
}

/// Single-return-path branchless modular subtraction mod `p < 2^50`.
pub inline fn subMod50(a: u64, b: u64, p: u64) u64 {
    return if (a >= b) a -% b else a +% p -% b;
}

/// Scalar modular multiplication mod `p = 2^50 - c` using exact `u128`.
pub inline fn mulMod50Scalar(a: u64, b: u64, p: u64) u64 {
    return @intCast((@as(u128, a) * @as(u128, b)) % @as(u128, p));
}

/// Scalar modular exponentiation mod `p < 2^50`.
pub fn powMod50(base: u64, exp: u64, p: u64) u64 {
    var res: u64 = 1;
    var b: u64 = base % p;
    var e: u64 = exp;
    while (e > 0) : (e >>= 1) {
        if ((e & 1) == 1) res = mulMod50Scalar(res, b, p);
        b = mulMod50Scalar(b, b, p);
    }
    return res;
}

/// Modular inverse mod prime `p < 2^50` via Fermat's little theorem.
pub fn invMod50Prime(a: u64, p: u64) u64 {
    std.debug.assert(a % p != 0);
    return powMod50(a, p - 2, p);
}

/// Inverse of `2^s mod p` for odd `p < 2^50` (`2^{-1} = (p + 1) >> 1`).
pub fn invPow2Mod50(s: usize, p: u64) u64 {
    const inv2: u64 = (p + 1) >> 1;
    return powMod50(inv2, @intCast(s), p);
}

/// Single-return-path radix-2 FWHT butterfly `(a + b, a - b) mod p`.
pub inline fn fwhtButterflyPair(a: u64, b: u64, p: u64) ButterflyPair {
    return .{
        .sum = addMod50(a, b, p),
        .diff = subMod50(a, b, p),
    };
}

/// Single-return-path 64-bit Crandall-50 modular multiplication (`p = 2^50 - c`, `c <= 675`)
/// parameterized over a `Ptx` backend providing `mulHiU64(a, b) -> u64`.
pub inline fn mulModCrandall50(comptime Ptx: type, a: u64, b: u64, c: u64, p: u64) u64 {
    const prod_lo = a *% b;
    const prod_hi = Ptx.mulHiU64(a, b);
    const lo50 = prod_lo & MASK_50;
    const hi50 = (prod_lo >> PRIME_BITS) | (prod_hi << HI50_SHIFT_U64);
    const t1 = lo50 +% (hi50 *% c);
    const lo_r = t1 & MASK_50;
    const carry = t1 >> PRIME_BITS;
    const res = lo_r +% (carry *% c);
    return if (res >= p) res -% p else res;
}

/// Fused 3-mul Karatsuba complex pointwise product scaled by `inv_n` modulo `p = 2^50 - c`.
pub inline fn karatsubaPointwiseElem(
    comptime Ptx: type,
    a0: u64,
    a1: u64,
    b0: u64,
    b1: u64,
    c: u64,
    p: u64,
    inv_n: u64,
) ComplexPair {
    const m1 = mulModCrandall50(Ptx, a0, b0, c, p);
    const m2 = mulModCrandall50(Ptx, a1, b1, c, p);
    const sa = addMod50(a0, a1, p);
    const sb = addMod50(b0, b1, p);
    const m3 = mulModCrandall50(Ptx, sa, sb, c, p);
    const re_raw = subMod50(m1, m2, p);
    const im_raw = subMod50(subMod50(m3, m1, p), m2, p);
    return .{
        .re = mulModCrandall50(Ptx, re_raw, inv_n, c, p),
        .im = mulModCrandall50(Ptx, im_raw, inv_n, c, p),
    };
}

/// Execute one global radix-2 FWHT butterfly stage for butterfly index `bfly_idx`.
pub inline fn fwhtGlobalStageElem(
    comptime Ptx: type,
    data: Ptx.GlobalPtr(u64),
    bfly_idx: usize,
    half_stride: usize,
    p: u64,
) void {
    const mask = half_stride - 1;
    const lo_bits = bfly_idx & mask;
    const hi_bits = bfly_idx - lo_bits;
    const idx0 = (hi_bits << 1) | lo_bits;
    const idx1 = idx0 + half_stride;
    const bp = fwhtButterflyPair(data[idx0], data[idx1], p);
    data[idx0] = bp.sum;
    data[idx1] = bp.diff;
}

/// Execute all 9 fused radix-2 FWHT stages (`stride = 1..256`) on one 512-element CTA tile.
pub inline fn fwhtSmemBlock512(
    comptime Ptx: type,
    smem: Ptx.SmemPtr(u64),
    data: Ptx.GlobalPtr(u64),
    block_base: usize,
    tid: usize,
    c: u64,
) void {
    const p: u64 = ONE_50 - c;
    smem[tid] = data[block_base + tid];
    smem[tid + SMEM_THREADS] = data[block_base + tid + SMEM_THREADS];
    Ptx.syncthreads();

    inline for (0..SMEM_STAGES) |stage| {
        const half_stride: usize = @as(usize, 1) << @intCast(stage);
        const mask: usize = half_stride - 1;
        const lo_bits = tid & mask;
        const hi_bits = tid - lo_bits;
        const idx0 = (hi_bits << 1) | lo_bits;
        const idx1 = idx0 + half_stride;
        const bp = fwhtButterflyPair(smem[idx0], smem[idx1], p);
        smem[idx0] = bp.sum;
        smem[idx1] = bp.diff;
        Ptx.syncthreads();
    }

    data[block_base + tid] = smem[tid];
    data[block_base + tid + SMEM_THREADS] = smem[tid + SMEM_THREADS];
}

/// Host reference wrapper matching `fwhtSmemBlock512` sequentially over one 512-element tile.
pub fn fwhtSmemBlock512Host(tile: *[SMEM_TILE_LEN]u64, c: u64) void {
    const p: u64 = ONE_50 - c;
    inline for (0..SMEM_STAGES) |stage| {
        const half_stride: usize = @as(usize, 1) << @intCast(stage);
        const mask: usize = half_stride - 1;
        var tid: usize = 0;
        while (tid < SMEM_THREADS) : (tid += 1) {
            const lo_bits = tid & mask;
            const hi_bits = tid - lo_bits;
            const idx0 = (hi_bits << 1) | lo_bits;
            const idx1 = idx0 + half_stride;
            const bp = fwhtButterflyPair(tile[idx0], tile[idx1], p);
            tile[idx0] = bp.sum;
            tile[idx1] = bp.diff;
        }
    }
}

// =============================================================================
// Width-Parameterized Vectorized Crandall-50 Primitives
// =============================================================================

/// Branchless `W`-way Crandall-50 modular addition (`a, b in [0, p-1]`).
pub inline fn addMod50Vec(comptime W: usize, a: Vec(W), b: Vec(W), p_v: Vec(W)) Vec(W) {
    const s = a +% b;
    return @select(u64, s >= p_v, s -% p_v, s);
}

/// Branchless `W`-way Crandall-50 modular subtraction (`a, b in [0, p-1]`).
pub inline fn subMod50Vec(comptime W: usize, a: Vec(W), b: Vec(W), p_v: Vec(W)) Vec(W) {
    return @select(u64, a >= b, a -% b, a +% p_v -% b);
}

/// Branchless `W`-way 1-limb Crandall-50 multiplication (`p = 2^50 - c`, `c <= 675`).
pub inline fn mulModCrandall50Vec(comptime W: usize, c_v: Vec(W), p_v: Vec(W), a: Vec(W), b: Vec(W)) Vec(W) {
    const V = Vec(W);
    const S = ShiftVec(W);
    const zero: V = @splat(0);
    const mask_50: V = @splat(MASK_50);
    const shift_50: S = @splat(PRIME_BITS);
    const shift_2: S = @splat(HI50_SHIFT_RADIX52);

    const prod_lo = wide.madd52lo(W, zero, a, b);
    const prod_hi = wide.madd52hi(W, zero, a, b);

    const lo50 = prod_lo & mask_50;
    const hi50 = (prod_lo >> shift_50) | (prod_hi << shift_2);

    const t1 = wide.madd52lo(W, lo50, hi50, c_v);
    const hi1 = wide.madd52hi(W, zero, hi50, c_v);

    const lo_r = t1 & mask_50;
    const carry = (t1 >> shift_50) +% (hi1 << shift_2);
    const res = lo_r +% (carry *% c_v);
    return @select(u64, res >= p_v, res -% p_v, res);
}

// =============================================================================
// Comptime-Specialized Width-Parameterized Batch Kernels
// =============================================================================

/// Pure-comptime in-place length-`2^s` Walsh-Hadamard transform mod `p = 2^50 - c`
/// specialized to vector lane width `W` (`1`, `2`, `4`, or `8`).
pub fn fwhtInPlaceMod50Width(comptime W: usize, s: usize, data: []u64, c: u64) void {
    comptime {
        if (W != 1 and W != 2 and W != 4 and W != 8) {
            @compileError("fwhtInPlaceMod50Width supports W in {1, 2, 4, 8}");
        }
    }
    const n: usize = @as(usize, 1) << @intCast(s);
    std.debug.assert(data.len == n);
    const p: u64 = ONE_50 - c;
    if (n <= 1) return;

    if (W == 1 or n < W) {
        var step: usize = 1;
        while (step < n) : (step <<= 1) {
            var i: usize = 0;
            while (i < n) : (i += step * 2) {
                var j: usize = 0;
                while (j < step) : (j += 1) {
                    const u = data[i + j];
                    const v = data[i + j + step];
                    data[i + j] = addMod50(u, v, p);
                    data[i + j + step] = subMod50(u, v, p);
                }
            }
        }
        return;
    }

    const V = Vec(W);
    const p_v: V = @splat(p);

    var base: usize = 0;
    while (base < n) : (base += W) {
        var v = wide.loadVec(V, data, base);
        if (comptime W == 8) {
            {
                const peer = @shuffle(u64, v, undefined, [8]i32{ 1, 0, 3, 2, 5, 4, 7, 6 });
                const add_v = addMod50Vec(8, v, peer, p_v);
                const sub_v = subMod50Vec(8, peer, v, p_v);
                const mask_lo = @Vector(8, bool){ true, false, true, false, true, false, true, false };
                v = @select(u64, mask_lo, add_v, sub_v);
            }
            {
                const peer = @shuffle(u64, v, undefined, [8]i32{ 2, 3, 0, 1, 6, 7, 4, 5 });
                const add_v = addMod50Vec(8, v, peer, p_v);
                const sub_v = subMod50Vec(8, peer, v, p_v);
                const mask_lo = @Vector(8, bool){ true, true, false, false, true, true, false, false };
                v = @select(u64, mask_lo, add_v, sub_v);
            }
            {
                const peer = @shuffle(u64, v, undefined, [8]i32{ 4, 5, 6, 7, 0, 1, 2, 3 });
                const add_v = addMod50Vec(8, v, peer, p_v);
                const sub_v = subMod50Vec(8, peer, v, p_v);
                const mask_lo = @Vector(8, bool){ true, true, true, true, false, false, false, false };
                v = @select(u64, mask_lo, add_v, sub_v);
            }
        } else if (comptime W == 4) {
            {
                const peer = @shuffle(u64, v, undefined, [4]i32{ 1, 0, 3, 2 });
                const add_v = addMod50Vec(4, v, peer, p_v);
                const sub_v = subMod50Vec(4, peer, v, p_v);
                const mask_lo = @Vector(4, bool){ true, false, true, false };
                v = @select(u64, mask_lo, add_v, sub_v);
            }
            {
                const peer = @shuffle(u64, v, undefined, [4]i32{ 2, 3, 0, 1 });
                const add_v = addMod50Vec(4, v, peer, p_v);
                const sub_v = subMod50Vec(4, peer, v, p_v);
                const mask_lo = @Vector(4, bool){ true, true, false, false };
                v = @select(u64, mask_lo, add_v, sub_v);
            }
        } else if (comptime W == 2) {
            const peer = @shuffle(u64, v, undefined, [2]i32{ 1, 0 });
            const add_v = addMod50Vec(2, v, peer, p_v);
            const sub_v = subMod50Vec(2, peer, v, p_v);
            const mask_lo = @Vector(2, bool){ true, false };
            v = @select(u64, mask_lo, add_v, sub_v);
        }
        wide.storeVec(V, data, base, v);
    }

    var step: usize = W;
    while (step < n) : (step <<= 1) {
        const block = step << 1;
        var i: usize = 0;
        while (i < n) : (i += block) {
            var j: usize = 0;
            while (j < step) : (j += W) {
                const u = wide.loadVec(V, data, i + j);
                const v = wide.loadVec(V, data, i + j + step);
                wide.storeVec(V, data, i + j, addMod50Vec(W, u, v, p_v));
                wide.storeVec(V, data, i + j + step, subMod50Vec(W, u, v, p_v));
            }
        }
    }
}

/// Pure-comptime elementwise Crandall-50 modular multiplication `dst[i] = a[i] * b[i] mod p`.
pub fn mulModCrandall50BatchWidth(comptime W: usize, c: u64, p: u64, dst: []u64, a: []const u64, b: []const u64) void {
    const len = dst.len;
    std.debug.assert(a.len == len and b.len == len);
    var i: usize = 0;
    if (comptime W > 1) {
        const V = Vec(W);
        const c_v: V = @splat(c);
        const p_v: V = @splat(p);
        while (i + W <= len) : (i += W) {
            wide.storeVec(V, dst, i, mulModCrandall50Vec(W, c_v, p_v, wide.loadVec(V, a, i), wide.loadVec(V, b, i)));
        }
    }
    while (i < len) : (i += 1) {
        dst[i] = mulMod50Scalar(a[i], b[i], p);
    }
}

/// Pure-comptime elementwise Crandall-50 modular addition `dst[i] = (a[i] + b[i]) mod p`.
pub fn addMod50BatchWidth(comptime W: usize, p: u64, dst: []u64, a: []const u64, b: []const u64) void {
    const len = dst.len;
    std.debug.assert(a.len == len and b.len == len);
    var i: usize = 0;
    if (comptime W > 1) {
        const V = Vec(W);
        const p_v: V = @splat(p);
        while (i + W <= len) : (i += W) {
            wide.storeVec(V, dst, i, addMod50Vec(W, wide.loadVec(V, a, i), wide.loadVec(V, b, i), p_v));
        }
    }
    while (i < len) : (i += 1) {
        dst[i] = addMod50(a[i], b[i], p);
    }
}

/// Pure-comptime elementwise Crandall-50 modular subtraction `dst[i] = (a[i] - b[i]) mod p`.
pub fn subMod50BatchWidth(comptime W: usize, p: u64, dst: []u64, a: []const u64, b: []const u64) void {
    const len = dst.len;
    std.debug.assert(a.len == len and b.len == len);
    var i: usize = 0;
    if (comptime W > 1) {
        const V = Vec(W);
        const p_v: V = @splat(p);
        while (i + W <= len) : (i += W) {
            wide.storeVec(V, dst, i, subMod50Vec(W, wide.loadVec(V, a, i), wide.loadVec(V, b, i), p_v));
        }
    }
    while (i < len) : (i += 1) {
        dst[i] = subMod50(a[i], b[i], p);
    }
}

/// Pure-comptime in-place 4-array complex XOR pair-convolution mod `p_j = 2^50 - c_j`.
pub fn pairConv4ArrayPrimeInPlaceWidth(
    comptime W: usize,
    s: usize,
    prime_idx: usize,
    a0: []u64,
    a1: []u64,
    b0: []u64,
    b1: []u64,
    out_re: []u64,
    out_im: []u64,
) void {
    const n: usize = @as(usize, 1) << @intCast(s);
    const c = CRANDALL_CS[prime_idx];
    const p = PRIMES[prime_idx];
    const inv_n = invPow2Mod50(s, p);

    fwhtInPlaceMod50Width(W, s, a0, c);
    fwhtInPlaceMod50Width(W, s, a1, c);
    fwhtInPlaceMod50Width(W, s, b0, c);
    fwhtInPlaceMod50Width(W, s, b1, c);

    if (comptime W > 1) {
        if (n >= W) {
            const V = Vec(W);
            const c_v: V = @splat(c);
            const p_v: V = @splat(p);
            var i: usize = 0;
            while (i < n) : (i += W) {
                const va0 = wide.loadVec(V, a0, i);
                const va1 = wide.loadVec(V, a1, i);
                const vb0 = wide.loadVec(V, b0, i);
                const vb1 = wide.loadVec(V, b1, i);

                const m0 = mulModCrandall50Vec(W, c_v, p_v, va0, vb0);
                const m1 = mulModCrandall50Vec(W, c_v, p_v, va1, vb1);
                const sa = addMod50Vec(W, va0, va1, p_v);
                const sb = addMod50Vec(W, vb0, vb1, p_v);
                const m2 = mulModCrandall50Vec(W, c_v, p_v, sa, sb);

                wide.storeVec(V, out_re, i, subMod50Vec(W, m0, m1, p_v));
                wide.storeVec(V, out_im, i, subMod50Vec(W, subMod50Vec(W, m2, m0, p_v), m1, p_v));
            }
        } else {
            for (0..n) |i| {
                const m0 = mulMod50Scalar(a0[i], b0[i], p);
                const m1 = mulMod50Scalar(a1[i], b1[i], p);
                const m2 = mulMod50Scalar(addMod50(a0[i], a1[i], p), addMod50(b0[i], b1[i], p), p);
                out_re[i] = subMod50(m0, m1, p);
                out_im[i] = subMod50(subMod50(m2, m0, p), m1, p);
            }
        }
    } else {
        for (0..n) |i| {
            const m0 = mulMod50Scalar(a0[i], b0[i], p);
            const m1 = mulMod50Scalar(a1[i], b1[i], p);
            const m2 = mulMod50Scalar(addMod50(a0[i], a1[i], p), addMod50(b0[i], b1[i], p), p);
            out_re[i] = subMod50(m0, m1, p);
            out_im[i] = subMod50(subMod50(m2, m0, p), m1, p);
        }
    }

    fwhtInPlaceMod50Width(W, s, out_re, c);
    fwhtInPlaceMod50Width(W, s, out_im, c);

    if (comptime W > 1) {
        if (n >= W) {
            const V = Vec(W);
            const c_v: V = @splat(c);
            const p_v: V = @splat(p);
            const inv_n_v: V = @splat(inv_n);
            var i: usize = 0;
            while (i < n) : (i += W) {
                wide.storeVec(V, out_re, i, mulModCrandall50Vec(W, c_v, p_v, wide.loadVec(V, out_re, i), inv_n_v));
                wide.storeVec(V, out_im, i, mulModCrandall50Vec(W, c_v, p_v, wide.loadVec(V, out_im, i), inv_n_v));
            }
            return;
        }
    }
    for (0..n) |i| {
        out_re[i] = mulMod50Scalar(out_re[i], inv_n, p);
        out_im[i] = mulMod50Scalar(out_im[i], inv_n, p);
    }
}

// =============================================================================
// Public Batch Entrypoints (Auto-Routed via Comptime or Runtime Dispatch)
// =============================================================================

/// Perform in-place length-`2^s` Walsh-Hadamard transform modulo `p = 2^50 - c`.
/// Routes directly to `fwhtInPlaceMod50Width(NativeWidth, ...)` in `.comptime` builds
/// and dispatches once via cached runtime ISA selection when runtime dispatch is active.
pub fn fwhtInPlaceMod50(s: usize, data: []u64, c: u64) void {
    if (comptime dispatch.is_runtime_enabled) {
        dispatch.fwhtInPlaceMod50(s, data, c);
    } else {
        fwhtInPlaceMod50Width(NativeWidth, s, data, c);
    }
}

/// Elementwise Crandall-50 modular multiplication `dst[i] = a[i] * b[i] mod p`.
pub fn mulModCrandall50Batch(c: u64, p: u64, dst: []u64, a: []const u64, b: []const u64) void {
    if (comptime dispatch.is_runtime_enabled) {
        dispatch.mulModCrandall50Batch(c, p, dst, a, b);
    } else {
        mulModCrandall50BatchWidth(NativeWidth, c, p, dst, a, b);
    }
}

/// Elementwise Crandall-50 modular addition `dst[i] = (a[i] + b[i]) mod p`.
pub fn addMod50Batch(p: u64, dst: []u64, a: []const u64, b: []const u64) void {
    if (comptime dispatch.is_runtime_enabled) {
        dispatch.addMod50Batch(p, dst, a, b);
    } else {
        addMod50BatchWidth(NativeWidth, p, dst, a, b);
    }
}

/// Elementwise Crandall-50 modular subtraction `dst[i] = (a[i] - b[i]) mod p`.
pub fn subMod50Batch(p: u64, dst: []u64, a: []const u64, b: []const u64) void {
    if (comptime dispatch.is_runtime_enabled) {
        dispatch.subMod50Batch(p, dst, a, b);
    } else {
        subMod50BatchWidth(NativeWidth, p, dst, a, b);
    }
}

/// Exact in-place 4-array complex XOR pair-convolution mod `p_j = 2^50 - c_j`.
pub fn pairConv4ArrayPrimeInPlace(
    s: usize,
    prime_idx: usize,
    a0: []u64,
    a1: []u64,
    b0: []u64,
    b1: []u64,
    out_re: []u64,
    out_im: []u64,
) void {
    if (comptime dispatch.is_runtime_enabled) {
        dispatch.pairConv4ArrayPrimeInPlace(s, prime_idx, a0, a1, b0, b1, out_re, out_im);
    } else {
        pairConv4ArrayPrimeInPlaceWidth(NativeWidth, s, prime_idx, a0, a1, b0, b1, out_re, out_im);
    }
}

/// Multi-threaded prime-sliced full `24 x 50-bit` RNS 4-array complex XOR pair-convolution.
pub fn pairConv4ArrayRns(
    allocator: std.mem.Allocator,
    s: usize,
    num_threads: usize,
    a0_all: []u64,
    a1_all: []u64,
    b0_all: []u64,
    b1_all: []u64,
    out_re_all: []u64,
    out_im_all: []u64,
) !void {
    const n: usize = @as(usize, 1) << @intCast(s);
    const total = NUM_PRIMES * n;
    std.debug.assert(a0_all.len == total and a1_all.len == total);
    std.debug.assert(b0_all.len == total and b1_all.len == total);
    std.debug.assert(out_re_all.len == total and out_im_all.len == total);

    const supports_threads = comptime !builtin.single_threaded and
        builtin.os.tag != .freestanding and
        builtin.cpu.arch != .wasm32 and
        builtin.cpu.arch != .wasm64 and
        builtin.cpu.arch != .nvptx64;

    const eff_threads = if (supports_threads) @max(@as(usize, 1), @min(num_threads, NUM_PRIMES)) else 1;
    if (!supports_threads or eff_threads == 1) {
        for (0..NUM_PRIMES) |pi| {
            const off = pi * n;
            pairConv4ArrayPrimeInPlace(
                s,
                pi,
                a0_all[off..][0..n],
                a1_all[off..][0..n],
                b0_all[off..][0..n],
                b1_all[off..][0..n],
                out_re_all[off..][0..n],
                out_im_all[off..][0..n],
            );
        }
        return;
    }

    const WorkerCtx = struct {
        s: usize,
        n: usize,
        next_prime: *std.atomic.Value(usize),
        a0_all: []u64,
        a1_all: []u64,
        b0_all: []u64,
        b1_all: []u64,
        out_re_all: []u64,
        out_im_all: []u64,

        fn run(ctx: *@This()) void {
            while (true) {
                const pi = ctx.next_prime.fetchAdd(1, .monotonic);
                if (pi >= NUM_PRIMES) break;
                const off = pi * ctx.n;
                pairConv4ArrayPrimeInPlace(
                    ctx.s,
                    pi,
                    ctx.a0_all[off..][0..ctx.n],
                    ctx.a1_all[off..][0..ctx.n],
                    ctx.b0_all[off..][0..ctx.n],
                    ctx.b1_all[off..][0..ctx.n],
                    ctx.out_re_all[off..][0..ctx.n],
                    ctx.out_im_all[off..][0..ctx.n],
                );
            }
        }
    };

    var next_prime = std.atomic.Value(usize).init(0);
    var ctx = WorkerCtx{
        .s = s,
        .n = n,
        .next_prime = &next_prime,
        .a0_all = a0_all,
        .a1_all = a1_all,
        .b0_all = b0_all,
        .b1_all = b1_all,
        .out_re_all = out_re_all,
        .out_im_all = out_im_all,
    };

    const threads = try allocator.alloc(std.Thread, eff_threads - 1);
    defer allocator.free(threads);
    var spawned: usize = 0;
    errdefer {
        next_prime.store(NUM_PRIMES, .monotonic);
        for (threads[0..spawned]) |t| t.join();
    }
    for (0..eff_threads - 1) |ti| {
        threads[ti] = try std.Thread.spawn(.{}, WorkerCtx.run, .{&ctx});
        spawned += 1;
    }
    ctx.run();
    for (threads[0..spawned]) |t| t.join();
}

/// Precomputed Garner CRT state for exact 1280-bit signed reconstruction across all 24 primes.
pub const GarnerCrt24 = struct {
    inv_prefix: [NUM_PRIMES]u64,
    m_prod: U1280,
    m_half: U1280,

    pub fn init() GarnerCrt24 {
        var inv_prefix: [NUM_PRIMES]u64 = undefined;
        var m_prod: U1280 = 1;
        for (0..NUM_PRIMES) |i| {
            const p = PRIMES[i];
            var pref: u64 = 1;
            for (0..i) |j| {
                pref = mulMod50Scalar(pref, PRIMES[j] % p, p);
            }
            inv_prefix[i] = invMod50Prime(pref, p);
            m_prod *= @as(U1280, p);
        }
        return .{
            .inv_prefix = inv_prefix,
            .m_prod = m_prod,
            .m_half = m_prod >> 1,
        };
    }

    pub fn decomposeSigned(self: *const GarnerCrt24, x: I1280) [NUM_PRIMES]u64 {
        _ = self;
        var res: [NUM_PRIMES]u64 = undefined;
        const neg = x < 0;
        const mag: U1280 = @abs(x);
        for (0..NUM_PRIMES) |i| {
            const p = PRIMES[i];
            const r: u64 = @intCast(mag % @as(U1280, p));
            res[i] = if (neg and r != 0) p - r else r;
        }
        return res;
    }

    pub fn reconstructSigned(self: *const GarnerCrt24, residues: *const [NUM_PRIMES]u64) I1280 {
        var coeffs: [NUM_PRIMES]u64 = undefined;
        for (0..NUM_PRIMES) |i| {
            const p = PRIMES[i];
            var x_mod_p: u64 = 0;
            var j: usize = i;
            while (j > 0) {
                j -= 1;
                x_mod_p = addMod50(mulMod50Scalar(x_mod_p, PRIMES[j] % p, p), coeffs[j] % p, p);
            }
            const diff = subMod50(residues[i] % p, x_mod_p, p);
            coeffs[i] = mulMod50Scalar(diff, self.inv_prefix[i], p);
        }
        var acc: U1280 = 0;
        var k: usize = NUM_PRIMES;
        while (k > 0) {
            k -= 1;
            acc = acc * @as(U1280, PRIMES[k]) + @as(U1280, coeffs[k]);
        }
        if (acc > self.m_half) {
            const neg_mag: U1280 = self.m_prod - acc;
            return -@as(I1280, @intCast(neg_mag));
        }
        return @intCast(acc);
    }
};

/// 4 parity-coset accumulators `(p, q) in {0,1}^2` extracted in one linear pass from rank-`s` RNS FWHT output.
pub const FourParitySectorsRns = struct {
    re: [4][NUM_PRIMES]u64,
    im: [4][NUM_PRIMES]u64,
};

pub fn extractFourParitySectorsRns(
    s: usize,
    re_rns: []const u64,
    im_rns: []const u64,
) FourParitySectorsRns {
    std.debug.assert(s >= 2);
    const n: usize = @as(usize, 1) << @intCast(s);
    const total = NUM_PRIMES * n;
    std.debug.assert(re_rns.len == total and im_rns.len == total);
    const shift: std.math.Log2Int(usize) = @intCast(s - 2);
    var out: FourParitySectorsRns = .{
        .re = @splat(@splat(0)),
        .im = @splat(@splat(0)),
    };
    for (0..NUM_PRIMES) |pi| {
        const p = PRIMES[pi];
        const off = pi * n;
        for (0..n) |i| {
            const sec = (i >> shift) & 3;
            out.re[sec][pi] = addMod50(out.re[sec][pi], re_rns[off + i] % p, p);
            out.im[sec][pi] = addMod50(out.im[sec][pi], im_rns[off + i] % p, p);
        }
    }
    return out;
}

/// Deterministic Miller-Rabin primality test for `u64` (exact for all `n < 2^64`).
/// The first 12 primes `{2..37}` are a proven deterministic witness set for all `n < 2^64`
/// (Sorenson & Webster 2015, *Strong Pseudoprimes to Twelve Prime Bases*; OEIS A014233).
pub fn isPrimeU64(n: u64) bool {
    if (n < 2) return false;
    const witnesses = [_]u64{ 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37 };
    for (witnesses) |w| {
        if (n == w) return true;
        if (n % w == 0) return false;
    }
    var d: u64 = n - 1;
    var s: u6 = 0;
    while ((d & 1) == 0) {
        d >>= 1;
        s += 1;
    }
    for (witnesses) |a| {
        if (a >= n) continue;
        var x = powMod50(a, d, n);
        if (x == 1 or x == n - 1) continue;
        var composite = true;
        for (0..s - 1) |_| {
            x = mulMod50Scalar(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

test "crandall_rns_fwht: 24 primes, multi-width Vec/Batch parity, and 572-bit RNS convolution" {
    for (0..NUM_PRIMES) |i| {
        try std.testing.expect(isPrimeU64(PRIMES[i]));
        try std.testing.expect(CRANDALL_CS[i] < (1 << 10));
        try std.testing.expect((CRANDALL_CS[i] & 1) == 1);
        for (i + 1..NUM_PRIMES) |j| {
            try std.testing.expect(PRIMES[i] != PRIMES[j]);
        }
    }
    const crt = GarnerCrt24.init();
    const min_mod: U1280 = @as(U1280, 1) << 1199;
    try std.testing.expect(crt.m_prod > min_mod);

    var prng = std.Random.DefaultPrng.init(0xC0FFEE_26120384);
    const rand = prng.random();
    inline for (.{ 1, 2, 4, 8 }) |W| {
        for (0..NUM_PRIMES) |pi| {
            const c = CRANDALL_CS[pi];
            const p = PRIMES[pi];
            const c_v: Vec(W) = @splat(c);
            const p_v: Vec(W) = @splat(p);
            for (0..16) |_| {
                var a_arr: [W]u64 = undefined;
                var b_arr: [W]u64 = undefined;
                for (0..W) |k| {
                    a_arr[k] = rand.intRangeLessThan(u64, 0, p);
                    b_arr[k] = rand.intRangeLessThan(u64, 0, p);
                }
                const got: [W]u64 = mulModCrandall50Vec(W, c_v, p_v, a_arr, b_arr);
                for (0..W) |k| {
                    try std.testing.expectEqual(mulMod50Scalar(a_arr[k], b_arr[k], p), got[k]);
                }
            }
        }
    }

    // Batch ops parity (including non-multiple-of-8 tail)
    {
        const c = CRANDALL_CS[3];
        const p = PRIMES[3];
        var a_buf: [29]u64 = undefined;
        var b_buf: [29]u64 = undefined;
        var dst_m: [29]u64 = undefined;
        var dst_a: [29]u64 = undefined;
        var dst_s: [29]u64 = undefined;
        for (0..29) |i| {
            a_buf[i] = rand.intRangeLessThan(u64, 0, p);
            b_buf[i] = rand.intRangeLessThan(u64, 0, p);
        }
        mulModCrandall50Batch(c, p, &dst_m, &a_buf, &b_buf);
        addMod50Batch(p, &dst_a, &a_buf, &b_buf);
        subMod50Batch(p, &dst_s, &a_buf, &b_buf);
        for (0..29) |i| {
            try std.testing.expectEqual(mulMod50Scalar(a_buf[i], b_buf[i], p), dst_m[i]);
            try std.testing.expectEqual(addMod50(a_buf[i], b_buf[i], p), dst_a[i]);
            try std.testing.expectEqual(subMod50(a_buf[i], b_buf[i], p), dst_s[i]);
        }
    }

    // FWHT parity across widths W = 1, 2, 4, 8, dispatched entrypoint, and SMEM 512-tile
    {
        const pi: usize = 7;
        const c = CRANDALL_CS[pi];
        const p = PRIMES[pi];
        var orig: [SMEM_TILE_LEN]u64 = undefined;
        for (0..SMEM_TILE_LEN) |i| orig[i] = rand.intRangeLessThan(u64, 0, p);

        var ref = orig;
        fwhtSmemBlock512Host(&ref, c);

        var dispatched = orig;
        fwhtInPlaceMod50(9, &dispatched, c);
        try std.testing.expectEqualSlices(u64, &ref, &dispatched);

        inline for (.{ 1, 2, 4, 8 }) |W| {
            var tmp = orig;
            fwhtInPlaceMod50Width(W, 9, &tmp, c);
            try std.testing.expectEqualSlices(u64, &ref, &tmp);
        }

        fwhtInPlaceMod50(9, &dispatched, c);
        const inv_n = invPow2Mod50(9, p);
        for (0..SMEM_TILE_LEN) |i| {
            try std.testing.expectEqual(orig[i], mulMod50Scalar(dispatched[i], inv_n, p));
        }
    }

    // Full 24x50-bit RNS 4-array complex XOR convolution vs exact i1280 schoolbook (s=6)
    const alloc = std.testing.allocator;
    const s: usize = 6;
    const n: usize = @as(usize, 1) << s;
    const total = NUM_PRIMES * n;
    var a0_big: [n]I1280 = undefined;
    var a1_big: [n]I1280 = undefined;
    var b0_big: [n]I1280 = undefined;
    var b1_big: [n]I1280 = undefined;

    const a0_rns = try alloc.alloc(u64, total);
    defer alloc.free(a0_rns);
    const a1_rns = try alloc.alloc(u64, total);
    defer alloc.free(a1_rns);
    const b0_rns = try alloc.alloc(u64, total);
    defer alloc.free(b0_rns);
    const b1_rns = try alloc.alloc(u64, total);
    defer alloc.free(b1_rns);
    const re_rns = try alloc.alloc(u64, total);
    defer alloc.free(re_rns);
    const im_rns = try alloc.alloc(u64, total);
    defer alloc.free(im_rns);

    const gen572 = struct {
        fn go(r: std.Random) I1280 {
            var mag: U1280 = 0;
            for (0..9) |li| {
                const w: u64 = if (li == 0) (r.int(u64) & ((@as(u64, 1) << 59) - 1)) else r.int(u64);
                mag = (mag << 64) | @as(U1280, w);
            }
            const sv: I1280 = @intCast(mag);
            return if (r.boolean()) -sv else sv;
        }
    }.go;

    for (0..n) |i| {
        a0_big[i] = gen572(rand);
        a1_big[i] = gen572(rand);
        b0_big[i] = gen572(rand);
        b1_big[i] = gen572(rand);
        const r_a0 = crt.decomposeSigned(a0_big[i]);
        const r_a1 = crt.decomposeSigned(a1_big[i]);
        const r_b0 = crt.decomposeSigned(b0_big[i]);
        const r_b1 = crt.decomposeSigned(b1_big[i]);
        for (0..NUM_PRIMES) |pi| {
            a0_rns[pi * n + i] = r_a0[pi];
            a1_rns[pi * n + i] = r_a1[pi];
            b0_rns[pi * n + i] = r_b0[pi];
            b1_rns[pi * n + i] = r_b1[pi];
        }
    }

    try pairConv4ArrayRns(alloc, s, 4, a0_rns, a1_rns, b0_rns, b1_rns, re_rns, im_rns);

    for (0..n) |idx| {
        var exp_re: I1280 = 0;
        var exp_im: I1280 = 0;
        for (0..n) |j| {
            const k = idx ^ j;
            exp_re += a0_big[j] * b0_big[k] - a1_big[j] * b1_big[k];
            exp_im += a0_big[j] * b1_big[k] + a1_big[j] * b0_big[k];
        }
        var rr: [NUM_PRIMES]u64 = undefined;
        var ri: [NUM_PRIMES]u64 = undefined;
        for (0..NUM_PRIMES) |pi| {
            rr[pi] = re_rns[pi * n + idx];
            ri[pi] = im_rns[pi * n + idx];
        }
        try std.testing.expectEqual(exp_re, crt.reconstructSigned(&rr));
        try std.testing.expectEqual(exp_im, crt.reconstructSigned(&ri));
    }

    // decomposeSigned must handle minInt(I1280) without signed negation overflow.
    const min_i1280: I1280 = std.math.minInt(I1280);
    const min_res = crt.decomposeSigned(min_i1280);
    const min_mag: U1280 = @as(U1280, 1) << 1279;
    for (0..NUM_PRIMES) |pi| {
        const p = PRIMES[pi];
        const rem: u64 = @intCast(min_mag % @as(U1280, p));
        const expected: u64 = if (rem == 0) 0 else p - rem;
        try std.testing.expectEqual(expected, min_res[pi]);
    }
}
