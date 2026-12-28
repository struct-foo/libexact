//! Width-Parameterized Fast Curve Field Kernels (`secp112r1` & `curve125`).
//!
//! Built on `wide_arith`'s arch-agnostic `Vec(W)` / `madd52{lo,hi}` primitives so
//! callers on AVX-512 IFMA (`W=8`), AVX-IFMA (`W=4`), AVX2 (`W=4`), ARM64 NEON/SVE2,
//! RISC-V RVV, or WASM SIMD128 share one exact, freestanding implementation.
//!
//! Example:
//! ```zig
//! const curves = libexact.curves;
//! const wide = libexact.wide_arith;
//!
//! // Verify SEC 2 v2 secp112r1 pseudo-Crandall identity: 76439 * p == 2^128 - 3
//! const m_expected: u256 = (@as(u256, 1) << 128) - 3;
//! try std.testing.expectEqual(m_expected, @as(u256, curves.SECP112_P) * curves.SECP112_Q_MULT);
//!
//! // 2-wide Barrett reduction mod secp112r1
//! const p0 = wide.pack3(curves.SECP112_P + 17);
//! const p1 = wide.pack3(2 * curves.SECP112_P + 42);
//! const z: curves.VecLimb3(2) = .{
//!     .l0 = .{ p0[0], p1[0] },
//!     .l1 = .{ p0[1], p1[1] },
//!     .l2 = .{ p0[2], p1[2] },
//! };
//! const r = curves.reducePSecp112(2, z);
//! const r0: [2]u64 = r.l0;
//! const r1: [2]u64 = r.l1;
//! const r2: [2]u64 = r.l2;
//! try std.testing.expectEqual(@as(u128, 17), wide.unpack3(r0[0], r1[0], r2[0]));
//! try std.testing.expectEqual(@as(u128, 42), wide.unpack3(r0[1], r1[1], r2[1]));
//! ```

const std = @import("std");
const wide = @import("wide_arith.zig");

pub const Vec = wide.Vec;
pub const ShiftVec = wide.ShiftVec;
pub const VecLimb3 = wide.VecLimb3;
pub const MASK52 = wide.MASK52;

// =============================================================================
// secp112r1 pseudo-Crandall M = 2^128 - 3 = 76439 * p_secp112r1
// =============================================================================

/// SEC 2 v2 §2.2.1 `secp112r1` field prime `p = (2^128 - 3) / 76439`.
pub const SECP112_P: u128 = 0xdb7c2abf62e35e668076bead208b;
/// Low 52-bit radix-52 limb (`bits [51:0]`) of `SECP112_P`.
pub const SECP112_P0: u64 = @intCast(SECP112_P & MASK52);
/// Middle 52-bit radix-52 limb (`bits [103:52]`) of `SECP112_P`.
pub const SECP112_P1: u64 = @intCast((SECP112_P >> 52) & MASK52);
/// High 8-bit radix-52 limb (`bits [111:104]`) of `SECP112_P`.
pub const SECP112_P2: u64 = @intCast((SECP112_P >> 104) & MASK52);
/// Pseudo-Crandall cofactor `q = 76439` such that `M = 76439 * SECP112_P = 2^128 - 3`.
pub const SECP112_Q_MULT: u64 = 76439;
/// 24-bit top-limb mask (`2^24 - 1`) for 128-bit `M = 2^128 - 3` (`52 + 52 + 24 = 128`).
pub const MASK24: u64 = (@as(u64, 1) << 24) - 1;
/// Low, middle, and high radix-52 limbs of pseudo-Crandall modulus `M = 2^128 - 3`.
pub const SECP112_M0: u64 = MASK52 - 2;
pub const SECP112_M1: u64 = MASK52;
pub const SECP112_M2: u64 = MASK24;

/// Pseudo-Crandall folding constant `c = 3` in `2^128 == 3 (mod M)`.
const SECP112_PSEUDO_C: u64 = 3;
/// 12-bit mask (`(1 << 12) - 1 = 0xfff`) isolating the 12-bit cross-limb window
/// during `secp112r1` Barrett quotient estimation (`128 - 116 = 12`, `52 - 40 = 12`).
const MASK12: u64 = (@as(u64, 1) << 12) - 1;

pub inline fn reduceModMSecp112(comptime W: usize, x: VecLimb3(W)) VecLimb3(W) {
    const V = Vec(W);
    const zero: V = @splat(0);
    const m0_v: V = @splat(SECP112_M0);
    const mask24_v: V = @splat(MASK24);
    const mask52 = wide.vecMask52(W);
    const ge_m = (x.l2 == mask24_v) & (x.l1 == mask52) & (x.l0 >= m0_v);
    const folded0 = (x.l0 +% @as(V, @splat(SECP112_PSEUDO_C))) & mask52;
    return .{
        .l0 = @select(u64, ge_m, folded0, x.l0),
        .l1 = @select(u64, ge_m, zero, x.l1),
        .l2 = @select(u64, ge_m, zero, x.l2),
    };
}

/// `W`-way 3-limb multiplication mod `M = 2^128 - 3 = 76439 * p_secp112r1`.
pub inline fn mulSecp112ModM(comptime W: usize, a: VecLimb3(W), b: VecLimb3(W)) VecLimb3(W) {
    const V = Vec(W);
    const S = ShiftVec(W);
    const zero: V = @splat(0);
    const shift52: S = @splat(52);
    const shift24: S = @splat(24);
    const shift28: S = @splat(28);
    const shift1: S = @splat(1);
    const mask52 = wide.vecMask52(W);
    const mask24_v: V = @splat(MASK24);
    const three_v: V = @splat(SECP112_PSEUDO_C);

    const p0 = wide.madd52lo(W, zero, a.l0, b.l0);
    var p1 = wide.madd52hi(W, zero, a.l0, b.l0);
    p1 = wide.madd52lo(W, p1, a.l0, b.l1);
    p1 = wide.madd52lo(W, p1, a.l1, b.l0);

    var p2 = wide.madd52hi(W, zero, a.l0, b.l1);
    p2 = wide.madd52hi(W, p2, a.l1, b.l0);
    p2 = wide.madd52lo(W, p2, a.l0, b.l2);
    p2 = wide.madd52lo(W, p2, a.l1, b.l1);
    p2 = wide.madd52lo(W, p2, a.l2, b.l0);

    var p3 = wide.madd52hi(W, zero, a.l0, b.l2);
    p3 = wide.madd52hi(W, p3, a.l1, b.l1);
    p3 = wide.madd52hi(W, p3, a.l2, b.l0);
    p3 = wide.madd52lo(W, p3, a.l1, b.l2);
    p3 = wide.madd52lo(W, p3, a.l2, b.l1);

    var p4 = wide.madd52hi(W, zero, a.l1, b.l2);
    p4 = wide.madd52hi(W, p4, a.l2, b.l1);
    p4 = wide.madd52lo(W, p4, a.l2, b.l2);

    const w0 = p0;
    const w1 = p1 & mask52;
    const p2_c = p2 +% (p1 >> shift52);
    const w2 = p2_c & mask52;
    const p3_c = p3 +% (p2_c >> shift52);
    const w3 = p3_c & mask52;
    const w4 = p4 +% (p3_c >> shift52);

    const lo0 = w0;
    const lo1 = w1;
    const lo2 = w2 & mask24_v;
    const hi0 = (w2 >> shift24) | ((w3 & mask24_v) << shift28);
    const hi1 = (w3 >> shift24) | ((w4 & mask24_v) << shift28);
    const hi2 = w4 >> shift24;

    const t0 = lo0 +% hi0 +% (hi0 << shift1);
    const r0 = t0 & mask52;
    const t1 = lo1 +% hi1 +% (hi1 << shift1) +% (t0 >> shift52);
    const r1 = t1 & mask52;
    const t2 = lo2 +% hi2 +% (hi2 << shift1) +% (t1 >> shift52);
    const r2 = t2 & mask24_v;
    const c2 = t2 >> shift24;

    const f0 = r0 +% (c2 *% three_v);
    const s0 = f0 & mask52;
    const f1 = r1 +% (f0 >> shift52);
    const s1 = f1 & mask52;
    const f2 = r2 +% (f1 >> shift52);
    const s2 = f2 & mask24_v;
    const fc2 = f2 >> shift24;
    return .{
        .l0 = s0 +% (fc2 *% three_v),
        .l1 = s1,
        .l2 = s2,
    };
}

/// `W`-way subtraction mod `M = 2^128 - 3` for `a, b < 2^128`.
pub inline fn subSecp112ModM(comptime W: usize, a: VecLimb3(W), b: VecLimb3(W)) VecLimb3(W) {
    const ar = reduceModMSecp112(W, a);
    const br = reduceModMSecp112(W, b);
    return wide.subMod3Limb(W, SECP112_M0, SECP112_M1, SECP112_M2, ar, br);
}

/// Exact `W`-way 2-op Barrett canonicalizer for `secp112r1`.
pub inline fn reducePSecp112(comptime W: usize, z: VecLimb3(W)) VecLimb3(W) {
    const V = Vec(W);
    const S = ShiftVec(W);
    const zero: V = @splat(0);
    const one: V = @splat(1);
    const radix: V = @splat(@as(u64, 1) << 52);
    const shift12: S = @splat(12);
    const shift40: S = @splat(40);
    const shift52: S = @splat(52);
    const mask12: V = @splat(MASK12);
    const mask52 = wide.vecMask52(W);
    const qmult_v: V = @splat(SECP112_Q_MULT);
    const p0_v: V = @splat(SECP112_P0);
    const p1_v: V = @splat(SECP112_P1);
    const p2_v: V = @splat(SECP112_P2);

    const h_lo = (z.l1 >> shift12) | ((z.l2 & mask12) << shift40);
    const h_hi = z.l2 >> shift12;
    const t_q = wide.madd52lo(W, wide.madd52hi(W, zero, h_lo, qmult_v), h_hi, qmult_v);
    const q_v = t_q >> shift12;

    const qp0 = wide.madd52lo(W, zero, q_v, p0_v);
    const qp1_raw = wide.madd52lo(W, wide.madd52hi(W, zero, q_v, p0_v), q_v, p1_v);
    const qp1 = qp1_raw & mask52;
    const qp2 = wide.madd52lo(W, wide.madd52hi(W, zero, q_v, p1_v), q_v, p2_v) +% (qp1_raw >> shift52);

    const b0 = @select(u64, z.l0 < qp0, one, zero);
    const r0 = (z.l0 +% @select(u64, z.l0 < qp0, radix, zero)) -% qp0;
    const sub1 = qp1 +% b0;
    const b1 = @select(u64, z.l1 < sub1, one, zero);
    const r1 = (z.l1 +% @select(u64, z.l1 < sub1, radix, zero)) -% sub1;
    const r2 = z.l2 -% qp2 -% b1;

    return wide.reduceMont3(W, SECP112_P0, SECP112_P1, SECP112_P2, .{ .l0 = r0, .l1 = r1, .l2 = r2 });
}

// =============================================================================
// Curve125: p = 2^125 - 9
// =============================================================================

/// Crandall folding constant `c = 9` in `p_curve125 = 2^125 - 9` (`2^125 == 9 (mod p)`).
const CURVE125_C: u64 = 9;
/// 125-bit Crandall field prime `p = 2^125 - 9`.
pub const CURVE125_P: u128 = (@as(u128, 1) << 125) - CURVE125_C;
/// Low 52-bit radix-52 limb of `2^125 - 9`, equal to `(1 << 52) - 9 = 0xffffffffffff7`.
pub const CURVE125_P0: u64 = 0xffffffffffff7;
/// Middle 52-bit radix-52 limb of `2^125 - 9` (`2^52 - 1`).
pub const CURVE125_P1: u64 = MASK52;
/// High 21-bit radix-52 limb of `2^125 - 9` (`2^21 - 1`; `52 + 52 + 21 = 125`).
pub const CURVE125_P2: u64 = (@as(u64, 1) << 21) - 1;
/// 21-bit top-limb mask (`2^21 - 1`) for 125-bit radix-52 reduction.
pub const MASK21: u64 = (@as(u64, 1) << 21) - 1;

comptime {
    const secp112_m: u256 = (@as(u256, 1) << 128) - SECP112_PSEUDO_C;
    std.debug.assert(@as(u256, SECP112_P) * @as(u256, SECP112_Q_MULT) == secp112_m);
    std.debug.assert(wide.unpack3(SECP112_P0, SECP112_P1, SECP112_P2) == SECP112_P);
    std.debug.assert(wide.unpack3(SECP112_M0, SECP112_M1, SECP112_M2) == @as(u128, @intCast(secp112_m)));
    std.debug.assert(MASK12 == 0xfff);
    std.debug.assert(CURVE125_P0 == (@as(u64, 1) << 52) - CURVE125_C);
    std.debug.assert(wide.unpack3(CURVE125_P0, CURVE125_P1, CURVE125_P2) == CURVE125_P);
}

pub inline fn addCurve125(comptime W: usize, a: VecLimb3(W), b: VecLimb3(W)) VecLimb3(W) {
    return wide.addMod3Limb(W, CURVE125_P0, CURVE125_P1, CURVE125_P2, a, b);
}

pub inline fn subCurve125(comptime W: usize, a: VecLimb3(W), b: VecLimb3(W)) VecLimb3(W) {
    return wide.subMod3Limb(W, CURVE125_P0, CURVE125_P1, CURVE125_P2, a, b);
}

inline fn foldReduceCurve125Words(comptime W: usize, p0: Vec(W), p1: Vec(W), p2: Vec(W), p3: Vec(W), p4: Vec(W)) VecLimb3(W) {
    const V = Vec(W);
    const S = ShiftVec(W);
    const shift52: S = @splat(52);
    const shift21: S = @splat(21);
    const shift31: S = @splat(31);
    const shift3: S = @splat(3);
    const mask52 = wide.vecMask52(W);
    const mask21_v: V = @splat(MASK21);
    const nine_v: V = @splat(CURVE125_C);

    const w0 = p0;
    const w1 = p1 & mask52;
    const p2_c = p2 +% (p1 >> shift52);
    const w2 = p2_c & mask52;
    const p3_c = p3 +% (p2_c >> shift52);
    const w3 = p3_c & mask52;
    const w4 = p4 +% (p3_c >> shift52);

    const lo0 = w0;
    const lo1 = w1;
    const lo2 = w2 & mask21_v;
    const hi0 = (w2 >> shift21) | ((w3 & mask21_v) << shift31);
    const hi1 = (w3 >> shift21) | ((w4 & mask21_v) << shift31);
    const hi2 = w4 >> shift21;

    const t0 = lo0 +% hi0 +% (hi0 << shift3);
    const r0 = t0 & mask52;
    const t1 = lo1 +% hi1 +% (hi1 << shift3) +% (t0 >> shift52);
    const r1 = t1 & mask52;
    const t2 = lo2 +% hi2 +% (hi2 << shift3) +% (t1 >> shift52);
    const r2 = t2 & mask21_v;
    const c2 = t2 >> shift21;

    const f0 = r0 +% (c2 *% nine_v);
    const s0 = f0 & mask52;
    const f1 = r1 +% (f0 >> shift52);
    const s1 = f1 & mask52;
    const f2 = r2 +% (f1 >> shift52);
    const s2 = f2 & mask21_v;
    const fc2 = f2 >> shift21;

    return wide.reduceMont3(W, CURVE125_P0, CURVE125_P1, CURVE125_P2, .{
        .l0 = s0 +% (fc2 *% nine_v),
        .l1 = s1,
        .l2 = s2,
    });
}

/// `W`-way 3-limb multiplication mod `p_curve125 = 2^125 - 9`.
pub inline fn mulCurve125(comptime W: usize, a: VecLimb3(W), b: VecLimb3(W)) VecLimb3(W) {
    const zero: Vec(W) = @splat(0);

    const p0 = wide.madd52lo(W, zero, a.l0, b.l0);
    var p1 = wide.madd52hi(W, zero, a.l0, b.l0);
    p1 = wide.madd52lo(W, p1, a.l0, b.l1);
    p1 = wide.madd52lo(W, p1, a.l1, b.l0);

    var p2 = wide.madd52hi(W, zero, a.l0, b.l1);
    p2 = wide.madd52hi(W, p2, a.l1, b.l0);
    p2 = wide.madd52lo(W, p2, a.l0, b.l2);
    p2 = wide.madd52lo(W, p2, a.l1, b.l1);
    p2 = wide.madd52lo(W, p2, a.l2, b.l0);

    var p3 = wide.madd52hi(W, zero, a.l0, b.l2);
    p3 = wide.madd52hi(W, p3, a.l1, b.l1);
    p3 = wide.madd52hi(W, p3, a.l2, b.l0);
    p3 = wide.madd52lo(W, p3, a.l1, b.l2);
    p3 = wide.madd52lo(W, p3, a.l2, b.l1);

    var p4 = wide.madd52hi(W, zero, a.l1, b.l2);
    p4 = wide.madd52hi(W, p4, a.l2, b.l1);
    p4 = wide.madd52lo(W, p4, a.l2, b.l2);

    return foldReduceCurve125Words(W, p0, p1, p2, p3, p4);
}

/// `W`-way 3-limb squaring mod `p_curve125 = 2^125 - 9`.
pub inline fn sqrCurve125(comptime W: usize, a: VecLimb3(W)) VecLimb3(W) {
    const zero: Vec(W) = @splat(0);

    const d01_lo = wide.madd52lo(W, zero, a.l0, a.l1);
    const d01_hi = wide.madd52hi(W, zero, a.l0, a.l1);
    const d02_lo = wide.madd52lo(W, zero, a.l0, a.l2);
    const d02_hi = wide.madd52hi(W, zero, a.l0, a.l2);
    const d12_lo = wide.madd52lo(W, zero, a.l1, a.l2);
    const d12_hi = wide.madd52hi(W, zero, a.l1, a.l2);

    const p0 = wide.madd52lo(W, zero, a.l0, a.l0);
    const p1 = wide.madd52hi(W, zero, a.l0, a.l0) +% d01_lo +% d01_lo;
    const p2 = wide.madd52lo(W, zero, a.l1, a.l1) +% d01_hi +% d01_hi +% d02_lo +% d02_lo;
    const p3 = wide.madd52hi(W, zero, a.l1, a.l1) +% d02_hi +% d02_hi +% d12_lo +% d12_lo;
    const p4 = wide.madd52lo(W, zero, a.l2, a.l2) +% d12_hi +% d12_hi;

    return foldReduceCurve125Words(W, p0, p1, p2, p3, p4);
}

test "curves: differential fuzz secp112r1 and curve125 across W = 2, 4, 8" {
    @setEvalBranchQuota(20_000);
    inline for (.{ 2, 4, 8 }) |W| {
        var prng = std.Random.DefaultPrng.init(0xC0DE_1125 +% W);
        const rand = prng.random();
        const p112: u128 = SECP112_P;
        const M112: u256 = (@as(u256, 1) << 128) - 3;
        const p125: u128 = CURVE125_P;

        for (0..64) |_| {
            var a0: [W]u64 = undefined;
            var a1: [W]u64 = undefined;
            var a2: [W]u64 = undefined;
            var b0: [W]u64 = undefined;
            var b1: [W]u64 = undefined;
            var b2: [W]u64 = undefined;
            var avs: [W]u128 = undefined;
            var bvs: [W]u128 = undefined;
            for (0..W) |lane| {
                const av = rand.int(u128);
                const bv = rand.int(u128);
                avs[lane] = av;
                bvs[lane] = bv;
                const ap = wide.pack3(av);
                const bp = wide.pack3(bv);
                a0[lane] = ap[0];
                a1[lane] = ap[1];
                a2[lane] = ap[2];
                b0[lane] = bp[0];
                b1[lane] = bp[1];
                b2[lane] = bp[2];
            }
            const av_v: VecLimb3(W) = .{ .l0 = a0, .l1 = a1, .l2 = a2 };
            const bv_v: VecLimb3(W) = .{ .l0 = b0, .l1 = b1, .l2 = b2 };
            const got_m = mulSecp112ModM(W, av_v, bv_v);
            const got_r = reducePSecp112(W, av_v);
            const m0: [W]u64 = got_m.l0;
            const m1: [W]u64 = got_m.l1;
            const m2: [W]u64 = got_m.l2;
            const rp0: [W]u64 = got_r.l0;
            const rp1: [W]u64 = got_r.l1;
            const rp2: [W]u64 = got_r.l2;
            for (0..W) |lane| {
                const mv = wide.unpack3(m0[lane], m1[lane], m2[lane]);
                const exp_m: u128 = @intCast((@as(u256, avs[lane]) * @as(u256, bvs[lane])) % M112);
                try std.testing.expectEqual(exp_m, @as(u128, @intCast(@as(u256, mv) % M112)));
                try std.testing.expectEqual(avs[lane] % p112, wide.unpack3(rp0[lane], rp1[lane], rp2[lane]));
            }

            for (0..W) |lane| {
                const av = avs[lane] % p125;
                const bv = bvs[lane] % p125;
                avs[lane] = av;
                bvs[lane] = bv;
                const ap = wide.pack3(av);
                const bp = wide.pack3(bv);
                a0[lane] = ap[0];
                a1[lane] = ap[1];
                a2[lane] = ap[2];
                b0[lane] = bp[0];
                b1[lane] = bp[1];
                b2[lane] = bp[2];
            }
            const av125: VecLimb3(W) = .{ .l0 = a0, .l1 = a1, .l2 = a2 };
            const bv125: VecLimb3(W) = .{ .l0 = b0, .l1 = b1, .l2 = b2 };
            const gm125 = mulCurve125(W, av125, bv125);
            const gq125 = sqrCurve125(W, av125);
            const ga125 = addCurve125(W, av125, bv125);
            const gs125 = subCurve125(W, av125, bv125);
            const cm0: [W]u64 = gm125.l0;
            const cm1: [W]u64 = gm125.l1;
            const cm2: [W]u64 = gm125.l2;
            const cq0: [W]u64 = gq125.l0;
            const cq1: [W]u64 = gq125.l1;
            const cq2: [W]u64 = gq125.l2;
            const ca0: [W]u64 = ga125.l0;
            const ca1: [W]u64 = ga125.l1;
            const ca2: [W]u64 = ga125.l2;
            const cs0: [W]u64 = gs125.l0;
            const cs1: [W]u64 = gs125.l1;
            const cs2: [W]u64 = gs125.l2;
            for (0..W) |lane| {
                const exp_mul: u128 = @intCast((@as(u256, avs[lane]) * @as(u256, bvs[lane])) % @as(u256, p125));
                const exp_sqr: u128 = @intCast((@as(u256, avs[lane]) * @as(u256, avs[lane])) % @as(u256, p125));
                const exp_add: u128 = @intCast((@as(u256, avs[lane]) + @as(u256, bvs[lane])) % @as(u256, p125));
                const exp_sub: u128 = if (avs[lane] >= bvs[lane]) avs[lane] - bvs[lane] else p125 - (bvs[lane] - avs[lane]);
                try std.testing.expectEqual(exp_mul, wide.unpack3(cm0[lane], cm1[lane], cm2[lane]));
                try std.testing.expectEqual(exp_sqr, wide.unpack3(cq0[lane], cq1[lane], cq2[lane]));
                try std.testing.expectEqual(exp_add, wide.unpack3(ca0[lane], ca1[lane], ca2[lane]));
                try std.testing.expectEqual(exp_sub, wide.unpack3(cs0[lane], cs1[lane], cs2[lane]));
            }
        }
    }
}
