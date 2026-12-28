//! Freestanding Comptime-Specialized `W`-Way Sparse Montgomery Arithmetic.
//!
//! Zero-cost compile-time specialized `W`-way radix-52 Montgomery multiplier for odd moduli `M`
//! satisfying `4 * M <= 2^(52 * L)` without `+1` limb padding:
//! - Parameterized over lane width `W` (`SparseMont(W, L, M)`) plus `SparseMontNative(L, M)`.
//! - Redundant lazy representation `[0, 2*M)` inside chained arithmetic (`addLazy`, `subLazy`, `mulLazy`, `sqrLazy`).
//! - Compile-time `M[0] == 2^52 - 1` carry collapse (`N0_INV == 1`, saving 3 multiply-accumulates per limb step).
//! - Compile-time zero-limb skipping (`ZERO_LIMB_MASK[j]` elides ops on sparse NIST/pairing limbs).
//!
//! Example:
//! ```zig
//! // 2-wide Montgomery field over the NIST P-256 prime (5 radix-52 limbs)
//! const p256: u512 = 0xffffffff00000001000000000000000000000000ffffffffffffffffffffffff;
//! const L = comptime libexact.optimalRadix52Limbs(p256);
//! const Field = libexact.SparseMont(2, L, p256);
//!
//! const a = Field.toMont(Field.pack(.{ 7, p256 - 2 }));
//! const b = Field.toMont(Field.pack(.{ 9, 3 }));
//! const prod = Field.unpack(Field.fromMont(Field.mul(a, b)));
//! try std.testing.expectEqual(@as(u512, 63), prod[0]);
//! try std.testing.expectEqual(p256 - 6, prod[1]);
//! ```

const std = @import("std");
const wide = @import("wide_arith.zig");

pub const Vec = wide.Vec;
pub const ShiftVec = wide.ShiftVec;
pub const NativeWidth = wide.NativeWidth;
pub const MASK52 = wide.MASK52;

/// Radix-52 limb width matching hardware IFMA (`vpmadd52{l,h}uq` 52x52 multiply-accumulate).
const RADIX_BITS: usize = 52;
/// Maximum radix-52 limbs supported (`8 * 52 = 416` bits; with 2-bit lazy headroom covers `<= 414`-bit moduli, including NIST P-384).
const MAX_LIMBS: usize = 8;
/// Hensel lifting iterations computing `-M[0]^(-1) mod 2^52` (6 quadratic steps reach 64-bit precision).
const HENSEL_STEPS_52: usize = 6;

/// Smallest radix-52 limb count `L` (`1 <= L <= 8`) with `4 * M_val <= 2^(52 * L)`.
pub fn optimalRadix52Limbs(comptime M_val: u512) usize {
    comptime var L: usize = 1;
    inline while (L <= MAX_LIMBS) : (L += 1) {
        const r_val: u1024 = @as(u1024, 1) << @intCast(RADIX_BITS * L);
        if (4 * @as(u1024, M_val) <= r_val) return L;
    }
    @compileError("Modulus exceeds max 8x52-bit lazy radix-52 range (414 bits)");
}

/// Comptime-specialized `W`-way Montgomery ring over `Z / M_val Z`.
pub fn SparseMont(comptime W: usize, comptime L: usize, comptime M_val: u512) type {
    if (W == 0) @compileError("SparseMont requires W >= 1");
    if (L == 0 or L > MAX_LIMBS) @compileError("SparseMont requires 1 <= L <= 8");
    if ((M_val & 1) == 0) @compileError("SparseMont requires odd modulus M_val");
    const r_val: u1024 = @as(u1024, 1) << @intCast(RADIX_BITS * L);
    if (4 * @as(u1024, M_val) > r_val) {
        @compileError("SparseMont requires 4 * M <= 2^(52 * L) for sound redundant lazy arithmetic");
    }

    const V = Vec(W);
    const S = ShiftVec(W);
    const BoolV = @Vector(W, bool);

    return struct {
        pub const LANES: usize = W;
        pub const NUM_LIMBS: usize = L;
        pub const MODULUS: u512 = M_val;

        pub const VecLimb = struct {
            l: [L]V,
        };

        pub const M_LIMBS: [L]u64 = blk: {
            var arr: [L]u64 = undefined;
            for (0..L) |j| {
                arr[j] = @intCast((M_val >> @intCast(52 * j)) & MASK52);
            }
            break :blk arr;
        };

        pub const M2_LIMBS: [L]u64 = blk: {
            const m2: u512 = M_val * 2;
            var arr: [L]u64 = undefined;
            for (0..L) |j| {
                arr[j] = @intCast((m2 >> @intCast(52 * j)) & MASK52);
            }
            break :blk arr;
        };

        /// `-M^(-1) mod 2^52` computed at comptime via Hensel lifting.
        pub const N0_INV: u64 = blk: {
            const m0: u64 = @truncate(M_val);
            var inv: u64 = 1;
            var step: usize = 0;
            while (step < HENSEL_STEPS_52) : (step += 1) {
                inv = inv *% (2 -% m0 *% inv);
            }
            const res = (-%inv) & MASK52;
            if ((((M_LIMBS[0] *% res) +% 1) & MASK52) != 0) {
                @compileError("N0_INV lift verification failed");
            }
            break :blk res;
        };

        pub const HAS_UNIT_M0: bool = (M_LIMBS[0] == MASK52);

        pub const ZERO_LIMB_MASK: [L]bool = blk: {
            var masks: [L]bool = undefined;
            for (0..L) |j| {
                masks[j] = (M_LIMBS[j] == 0);
            }
            break :blk masks;
        };

        pub const NONZERO_LIMBS: usize = blk: {
            var cnt: usize = 0;
            for (ZERO_LIMB_MASK) |z| {
                if (!z) cnt += 1;
            }
            break :blk cnt;
        };

        pub const ONE_M_LIMBS: [L]u64 = blk: {
            const r_mod_m: u512 = @intCast(r_val % @as(u1024, M_val));
            var arr: [L]u64 = undefined;
            for (0..L) |j| {
                arr[j] = @intCast((r_mod_m >> @intCast(52 * j)) & MASK52);
            }
            break :blk arr;
        };

        pub const R2_M_LIMBS: [L]u64 = blk: {
            const r2_val: u1024 = @as(u1024, 1) << @intCast(2 * 52 * L);
            const r2_mod_m: u512 = @intCast(r2_val % @as(u1024, M_val));
            var arr: [L]u64 = undefined;
            for (0..L) |j| {
                arr[j] = @intCast((r2_mod_m >> @intCast(52 * j)) & MASK52);
            }
            break :blk arr;
        };

        comptime {
            if (HAS_UNIT_M0 and N0_INV != 1) {
                @compileError("HAS_UNIT_M0 requires N0_INV == 1");
            }
        }

        pub inline fn mVec() [L]V {
            var v: [L]V = undefined;
            inline for (0..L) |j| v[j] = @splat(M_LIMBS[j]);
            return v;
        }

        pub inline fn m2Vec() [L]V {
            var v: [L]V = undefined;
            inline for (0..L) |j| v[j] = @splat(M2_LIMBS[j]);
            return v;
        }

        pub inline fn oneMontVec() VecLimb {
            var v: [L]V = undefined;
            inline for (0..L) |j| v[j] = @splat(ONE_M_LIMBS[j]);
            return .{ .l = v };
        }

        pub inline fn r2MontVec() VecLimb {
            var v: [L]V = undefined;
            inline for (0..L) |j| v[j] = @splat(R2_M_LIMBS[j]);
            return .{ .l = v };
        }

        pub inline fn splatScalar(x: u512) VecLimb {
            var v: [L]V = undefined;
            inline for (0..L) |j| {
                v[j] = @splat(@intCast((x >> @intCast(52 * j)) & MASK52));
            }
            return .{ .l = v };
        }

        pub inline fn pack(vals: [W]u512) VecLimb {
            var v: [L]V = undefined;
            inline for (0..L) |j| {
                var arr: [W]u64 = undefined;
                inline for (0..W) |lane| {
                    arr[lane] = @intCast((vals[lane] >> @intCast(52 * j)) & MASK52);
                }
                v[j] = arr;
            }
            return .{ .l = v };
        }

        pub inline fn unpack(x: VecLimb) [W]u512 {
            var out: [W]u512 = @splat(0);
            inline for (0..L) |j| {
                const arr: [W]u64 = x.l[j];
                inline for (0..W) |lane| {
                    out[lane] |= @as(u512, arr[lane]) << @intCast(52 * j);
                }
            }
            return out;
        }

        inline fn cmpGeArr(a: [L]V, b: [L]V) BoolV {
            var decided: BoolV = @splat(false);
            var is_gt: BoolV = @splat(false);
            comptime var idx: usize = L;
            inline while (idx > 0) {
                idx -= 1;
                const al = a[idx];
                const bl = b[idx];
                const undecided = !decided;
                is_gt = @select(bool, undecided & (al > bl), @as(BoolV, @splat(true)), is_gt);
                decided = decided | (al != bl);
            }
            return is_gt | !decided;
        }

        inline fn subArr(a: [L]V, b: [L]V) [L]V {
            const zero: V = @splat(0);
            const one: V = @splat(1);
            const radix_v: V = @splat(@as(u64, 1) << 52);
            var out: [L]V = undefined;
            var borrow: V = zero;
            inline for (0..L) |j| {
                const sub_amt = b[j] +% borrow;
                const need_b = a[j] < sub_amt;
                out[j] = (a[j] +% @select(u64, need_b, radix_v, zero)) -% sub_amt;
                borrow = @select(u64, need_b, one, zero);
            }
            return out;
        }

        inline fn subIfGeArr(a: [L]V, b: [L]V) [L]V {
            const ge = cmpGeArr(a, b);
            const diff = subArr(a, b);
            var out: [L]V = undefined;
            inline for (0..L) |j| {
                out[j] = @select(u64, ge, diff[j], a[j]);
            }
            return out;
        }

        /// Normalize `[0, 2*M)` back to canonical `[0, M)`.
        pub inline fn normalize(a: VecLimb) VecLimb {
            return .{ .l = subIfGeArr(a.l, mVec()) };
        }

        /// Redundant addition keeping `[0, 2*M)` invariant (only 1 conditional sub of `2*M`).
        pub inline fn addLazy(a: VecLimb, b: VecLimb) VecLimb {
            const shift52: S = @splat(52);
            const mask52 = wide.vecMask52(W);
            var sum: [L]V = undefined;
            var carry: V = @splat(0);
            inline for (0..L) |j| {
                const s = a.l[j] +% b.l[j] +% carry;
                sum[j] = s & mask52;
                carry = s >> shift52;
            }
            return .{ .l = subIfGeArr(sum, m2Vec()) };
        }

        /// Redundant subtraction keeping `[0, 2*M)`: returns `(a - b) mod 2M` in `[0, 2*M)`.
        pub inline fn subLazy(a: VecLimb, b: VecLimb) VecLimb {
            const ge = cmpGeArr(a.l, b.l);
            const zero: V = @splat(0);
            const one: V = @splat(1);
            const shift52: S = @splat(52);
            const mask52 = wide.vecMask52(W);
            const radix_v: V = @splat(@as(u64, 1) << 52);
            const m2 = m2Vec();

            var am2: [L]V = undefined;
            var carry: V = zero;
            inline for (0..L) |j| {
                const s = a.l[j] +% m2[j] +% carry;
                am2[j] = s & mask52;
                carry = s >> shift52;
            }

            var out: [L]V = undefined;
            var borrow: V = zero;
            inline for (0..L) |j| {
                const top = @select(u64, ge, a.l[j], am2[j]);
                const sub_amt = b.l[j] +% borrow;
                const need_b = top < sub_amt;
                out[j] = (top +% @select(u64, need_b, radix_v, zero)) -% sub_amt;
                borrow = @select(u64, need_b, one, zero);
            }
            return .{ .l = out };
        }

        /// Comptime-specialized lazy CIOS product `(a * b * R^(-1)) mod M` returning `[0, 2*M)`.
        pub inline fn mulLazy(a: VecLimb, b: VecLimb) VecLimb {
            @setEvalBranchQuota(10_000);
            const zero: V = @splat(0);
            const shift52: S = @splat(52);
            const mask52 = wide.vecMask52(W);
            const mv = mVec();
            const n0v: V = @splat(N0_INV);

            var t: [L]V = @splat(zero);
            inline for (0..L) |i| {
                const ai = a.l[i];
                const low = wide.madd52lo(W, t[0], ai, b.l[0]);
                const q = if (HAS_UNIT_M0) (low & mask52) else wide.madd52lo(W, zero, low, n0v);
                const carry0 = if (HAS_UNIT_M0)
                    ((low >> shift52) +% q)
                else
                    (wide.madd52lo(W, low, q, mv[0]) >> shift52);

                inline for (1..L) |j| {
                    var acc = wide.madd52hi(W, wide.madd52lo(W, t[j], ai, b.l[j]), ai, b.l[j - 1]);
                    if (!ZERO_LIMB_MASK[j]) {
                        acc = wide.madd52lo(W, acc, q, mv[j]);
                    }
                    if (!(HAS_UNIT_M0 and j == 1) and !ZERO_LIMB_MASK[j - 1]) {
                        acc = wide.madd52hi(W, acc, q, mv[j - 1]);
                    }
                    t[j - 1] = acc;
                }
                if (comptime L == 1) {
                    const top = wide.madd52hi(W, carry0, ai, b.l[0]);
                    t[0] = if (!ZERO_LIMB_MASK[0] and !HAS_UNIT_M0)
                        wide.madd52hi(W, top, q, mv[0])
                    else
                        top;
                } else {
                    t[0] +%= carry0;
                    const top = wide.madd52hi(W, zero, ai, b.l[L - 1]);
                    t[L - 1] = if (!ZERO_LIMB_MASK[L - 1])
                        wide.madd52hi(W, top, q, mv[L - 1])
                    else
                        top;
                }
            }

            var carry: V = zero;
            inline for (0..L) |j| {
                const sum = t[j] +% carry;
                t[j] = sum & mask52;
                carry = sum >> shift52;
            }
            return .{ .l = t };
        }

        pub inline fn sqrLazy(a: VecLimb) VecLimb {
            return mulLazy(a, a);
        }

        pub inline fn mul(a: VecLimb, b: VecLimb) VecLimb {
            return normalize(mulLazy(a, b));
        }

        pub inline fn sqr(a: VecLimb) VecLimb {
            return normalize(mulLazy(a, a));
        }

        pub inline fn toMont(x: VecLimb) VecLimb {
            return mulLazy(x, r2MontVec());
        }

        /// Convert Montgomery form (in `[0, 2*M)`) back to canonical `[0, M)`.
        pub inline fn fromMont(x: VecLimb) VecLimb {
            const zero: V = @splat(0);
            const one: [L]V = blk: {
                var arr: [L]V = @splat(zero);
                arr[0] = @splat(1);
                break :blk arr;
            };
            return normalize(mulLazy(x, .{ .l = one }));
        }
    };
}

/// Convenience alias specializing `SparseMont` to the target's `NativeWidth`.
pub fn SparseMontNative(comptime L: usize, comptime M_val: u512) type {
    return SparseMont(NativeWidth, L, M_val);
}

fn scalarAddMod512(a: u512, b: u512, m: u512) u512 {
    const s: u1024 = @as(u1024, a) + @as(u1024, b);
    return @intCast(s % @as(u1024, m));
}

fn scalarSubMod512(a: u512, b: u512, m: u512) u512 {
    return if (a >= b) a - b else m - ((b - a) % m);
}

fn scalarMulMod512(a: u512, b: u512, m: u512) u512 {
    const p: u1024 = @as(u1024, a) * @as(u1024, b);
    return @intCast(p % @as(u1024, m));
}

/// Deterministic PRNG seed for differential Montgomery fuzzing (date tag `2026-12-13`, radix-52 domain).
const TEST_PRNG_SEED: u64 = 0x2026_1213_c352_8801;
/// FIPS 186-4 / SEC 2 `secp192r1` (NIST P-192) field prime: `2^192 - 2^64 - 1`.
const NIST_P192_P: u512 = 0xfffffffffffffffffffffffffffffffeffffffffffffffff;
/// FIPS 186-4 / SEC 2 `secp256r1` (NIST P-256) field prime: `2^256 - 2^224 + 2^192 + 2^96 - 1`.
const NIST_P256_P: u512 = 0xffffffff00000001000000000000000000000000ffffffffffffffffffffffff;
/// Barreto-Naehrig BN254 (`alt_bn128` / EIP-196) base field prime:
/// `36*u^4 + 36*u^3 + 24*u^2 + 6*u + 1` for `u = 4965661367192848881`.
const BN254_P: u512 = 0x30644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd47;
/// RFC 8032 Ed25519 / Curve25519 prime-order subgroup `l = 2^252 + 27742317777372353535851937790883648493`.
const ED25519_ORDER: u512 = 0x1000000000000000000000000000000014def9dea2f79cd65812631a5cf5d3ed;
/// FIPS 186-4 / SEC 2 `secp384r1` (NIST P-384) field prime: `2^384 - 2^128 - 2^96 + 2^32 - 1`.
const NIST_P384_P: u512 = 0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffff0000000000000000ffffffff;

fn testSparseWidth(comptime W: usize) !void {
    @setEvalBranchQuota(60_000);
    var prng = std.Random.DefaultPrng.init(TEST_PRNG_SEED +% W);
    const rand = prng.random();

    inline for (.{
        .{ 4, NIST_P192_P },
        .{ 5, NIST_P256_P },
        .{ 5, BN254_P },
        .{ 5, ED25519_ORDER },
        .{ 8, NIST_P384_P },
    }) |case| {
        const L = case[0];
        const M = case[1];
        const Field = SparseMont(W, L, M);

        for (0..32) |_| {
            var a: [W]u512 = undefined;
            var b: [W]u512 = undefined;
            var c: [W]u512 = undefined;
            const edges_a = [_]u512{ 0, 1, M - 1, M - 2 };
            const edges_b = [_]u512{ M - 1, 0, M - 1, 1 };
            const edges_c = [_]u512{ 1, M - 1, 0, M - 3 };
            for (0..W) |lane| {
                if (lane < 4) {
                    a[lane] = edges_a[lane];
                    b[lane] = edges_b[lane];
                    c[lane] = edges_c[lane];
                } else {
                    a[lane] = rand.int(u512) % M;
                    b[lane] = rand.int(u512) % M;
                    c[lane] = rand.int(u512) % M;
                }
            }

            const am = Field.toMont(Field.pack(a));
            const bm = Field.toMont(Field.pack(b));
            const cm = Field.toMont(Field.pack(c));

            const ab_lazy = Field.mulLazy(am, bm);
            const sum_lazy = Field.addLazy(ab_lazy, cm);
            const diff_lazy = Field.subLazy(sum_lazy, bm);
            const sq_lazy = Field.sqrLazy(diff_lazy);
            const res_vec = Field.unpack(Field.fromMont(Field.mulLazy(sq_lazy, am)));

            inline for (0..W) |lane| {
                const t1 = scalarMulMod512(a[lane], b[lane], M);
                const t2 = scalarAddMod512(t1, c[lane], M);
                const t3 = scalarSubMod512(t2, b[lane], M);
                const t4 = scalarMulMod512(t3, t3, M);
                const exp_val = scalarMulMod512(t4, a[lane], M);
                try std.testing.expectEqual(exp_val, res_vec[lane]);
            }
        }
    }
}

test "sparse_mont: differential parity vs u1024 across widths W = 2, 4, 8 and NativeWidth" {
    // Verify closed-form definitions of standard elliptic-curve primes
    try std.testing.expectEqual((@as(u512, 1) << 192) - (@as(u512, 1) << 64) - 1, NIST_P192_P);
    try std.testing.expectEqual(
        (@as(u512, 1) << 256) - (@as(u512, 1) << 224) + (@as(u512, 1) << 192) + (@as(u512, 1) << 96) - 1,
        NIST_P256_P,
    );
    try std.testing.expectEqual(
        (@as(u512, 1) << 384) - (@as(u512, 1) << 128) - (@as(u512, 1) << 96) + (@as(u512, 1) << 32) - 1,
        NIST_P384_P,
    );
    try std.testing.expectEqual(
        (@as(u512, 1) << 252) + 27742317777372353535851937790883648493,
        ED25519_ORDER,
    );
    const bn_u: u512 = 4965661367192848881;
    const bn_u2 = bn_u * bn_u;
    try std.testing.expectEqual(
        36 * bn_u2 * bn_u2 + 36 * bn_u2 * bn_u + 24 * bn_u2 + 6 * bn_u + 1,
        BN254_P,
    );

    try std.testing.expectEqual(@as(usize, 4), optimalRadix52Limbs(NIST_P192_P));
    try std.testing.expectEqual(@as(usize, 5), optimalRadix52Limbs(NIST_P256_P));
    try std.testing.expectEqual(@as(usize, 8), optimalRadix52Limbs(NIST_P384_P));

    try std.testing.expect(SparseMontNative(4, NIST_P192_P).HAS_UNIT_M0);
    try std.testing.expect(SparseMontNative(5, NIST_P256_P).HAS_UNIT_M0);
    try std.testing.expectEqual(@as(usize, 4), SparseMontNative(5, NIST_P256_P).NONZERO_LIMBS);
    try std.testing.expectEqual(@as(usize, 4), SparseMontNative(5, ED25519_ORDER).NONZERO_LIMBS);

    inline for (.{ 2, 4, 8 }) |W| {
        try testSparseWidth(W);
    }

    // Regression test for L == 1 single-limb moduli (e.g. M = 5 and M = 2^49 - 9),
    // ensuring carry0 is folded into t[0] rather than overwritten.
    inline for (.{ @as(u512, 5), (@as(u512, 1) << 49) - 9 }) |MOD1| {
        const SM1 = SparseMont(4, 1, MOD1);
        const av = [4]u512{ 1, 2, 3, MOD1 - 1 };
        const bv = [4]u512{ 1, 4, MOD1 - 2, MOD1 - 1 };
        const prod = SM1.unpack(SM1.fromMont(SM1.mul(SM1.toMont(SM1.pack(av)), SM1.toMont(SM1.pack(bv)))));
        for (0..4) |lane| {
            try std.testing.expectEqual(scalarMulMod512(av[lane], bv[lane], MOD1), prod[lane]);
        }
    }
}
