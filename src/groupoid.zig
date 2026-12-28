//! Unified Freestanding Invertible Affine Groupoid (`Z / mZ`) & Backtrackable `UndoGroupoidF2`
//!
//! Target: Freestanding / zero-libc host. Zero external repo dependencies.
//!
//! Exports:
//! - Generic freestanding modular arithmetic (`addMod`, `subMod`, `negMod`, `mulMod`, `powMod`, `invModEuclid`)
//! - `UIntLimbs(L)`, `DirectModRing(T)`, `MontScalarRing(T)`, `batchInvert`, `batchInvertSlice`
//! - `AffineGroupoidEx(Key, Ring, GroupoidOpts)` + aliases `AffineGroupoid`, `WitnessAffineGroupoid`,
//!   `OnlineG2Pool`, `LazyG2Pool`
//! - `UndoGroupoidF2`: Union-by-size (NO path compression) backtrackable GF(2) affine groupoid with
//!   explicit undo trail, decision-level stack, holonomy conflict detection, and spanning-tree
//!   reason-edge extraction ready for CDCL decision-level rollback!
//!
//! Example:
//! ```zig
//! const alloc = std.testing.allocator;
//! var g = try libexact.UndoGroupoidF2.init(alloc, 4);
//! defer g.deinit();
//!
//! // Level 0: assert x0 ^ x1 = 1 (reason tag 10)
//! try std.testing.expect((try g.addXor2(0, 1, 1, 10)) == .merged);
//!
//! // Level 1: speculatively add x1 ^ x2 = 0 and pin x2 = 1 => resolves x1 = 1, x0 = 0
//! _ = try g.pushLevel();
//! try std.testing.expect((try g.addXor2(1, 2, 0, 20)) == .merged);
//! try std.testing.expect((try g.pin(2, 1, 21)) == .pinned);
//! try std.testing.expectEqual(@as(?u1, 0), g.resolve(0));
//! try std.testing.expectEqual(@as(?u1, 1), g.resolve(1));
//!
//! // Backtrack level 1: speculative pin & edge vanish, level-0 equivalence persists
//! g.popLevel();
//! try std.testing.expectEqual(@as(?u1, null), g.resolve(0));
//! try std.testing.expectEqual(@as(?u1, 1), g.equivalent(0, 1));
//! ```

const std = @import("std");
const self_mod = @This();

/// Maximum bit width using direct double-width integer multiplication in `mulMod`
/// (`2 * 384 = 768` bits stays within fast LLVM lowering; wider moduli use binary add-and-double).
const DIRECT_WIDE_MUL_MAX_BITS: usize = 384;
/// Minimum double-width accumulator bit size for direct modular multiplication (`>= 128` bits).
const DIRECT_WIDE_MUL_MIN_BITS: usize = 128;
/// Hensel lifting iterations for modular inversion mod `2^64` (quadratic convergence: `2^(2^6) = 2^64` bits).
const HENSEL_STEPS_U64: usize = 6;
/// Hensel lifting iterations for modular inversion mod `2^32` (quadratic convergence: `2^(2^5) = 2^32` bits).
const HENSEL_STEPS_U32: usize = 5;
/// Maximum 32-bit limb count supported by `UIntLimbs` (`16 * 32 = 512` bits).
const MAX_UINT_LIMBS: usize = 16;
/// Word width in bits for `MontScalarRing` CIOS Montgomery arithmetic.
const MONT_WORD_BITS: usize = 64;

comptime {
    std.debug.assert((@as(usize, 1) << HENSEL_STEPS_U32) == @bitSizeOf(u32));
    std.debug.assert((@as(usize, 1) << HENSEL_STEPS_U64) == @bitSizeOf(u64));
    std.debug.assert(DIRECT_WIDE_MUL_MAX_BITS >= DIRECT_WIDE_MUL_MIN_BITS);
}

// =============================================================================
// Freestanding Exact Modular Arithmetic & Ring Trait
// =============================================================================

pub inline fn addMod(comptime T: type, a: T, b: T, m: T) T {
    const res = @addWithOverflow(a, b);
    if (res[1] != 0 or res[0] >= m) return res[0] -% m;
    return res[0];
}

pub inline fn subMod(comptime T: type, a: T, b: T, m: T) T {
    if (a >= b) return a - b;
    return m - (b - a);
}

pub inline fn negMod(comptime T: type, a: T, m: T) T {
    return if (a == 0) 0 else m - a;
}

pub fn mulMod(comptime T: type, a: T, b: T, m: T) T {
    const bits = @bitSizeOf(T);
    if (bits <= DIRECT_WIDE_MUL_MAX_BITS) {
        const Wide = @Int(.unsigned, @max(DIRECT_WIDE_MUL_MIN_BITS, bits * 2));
        return @intCast((@as(Wide, a) * @as(Wide, b)) % @as(Wide, m));
    }
    var x: T = a % m;
    var y: T = b % m;
    var acc: T = 0;
    while (y != 0) {
        if ((y & 1) != 0) acc = addMod(T, acc, x, m);
        x = addMod(T, x, x, m);
        y >>= 1;
    }
    return acc;
}

pub fn powMod(comptime T: type, base_in: T, exp_in: T, m: T) T {
    if (m <= 1) return 0;
    var acc: T = 1;
    var base: T = base_in % m;
    var exp: T = exp_in;
    while (exp != 0) {
        if ((exp & 1) != 0) acc = mulMod(T, acc, base, m);
        exp >>= 1;
        if (exp != 0) base = mulMod(T, base, base, m);
    }
    return acc;
}

pub fn invModEuclid(comptime T: type, a_in: T, m: T) ?T {
    if (m <= 1) return null;
    const a0: T = a_in % m;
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
        const qt = mulMod(T, q % m, new_t, m);
        const next_t = subMod(T, t, qt, m);
        t = new_t;
        new_t = next_t;
    }
    if (r != 1) return null;
    return t;
}

/// Fixed-width little-endian radix-32 unsigned integer `[L]u32`.
pub fn UIntLimbs(comptime L: usize) type {
    comptime {
        if (L == 0 or L > MAX_UINT_LIMBS) @compileError("UIntLimbs requires 1 <= L <= 16");
    }
    return extern struct {
        const Self = @This();
        pub const LIMBS: usize = L;
        pub const BITS: usize = 32 * L;
        limbs: [L]u32,

        pub inline fn zero() Self {
            return .{ .limbs = @splat(0) };
        }
        pub inline fn one() Self {
            var r: Self = .{ .limbs = @splat(0) };
            r.limbs[0] = 1;
            return r;
        }
        pub inline fn fromU64(v: u64) Self {
            var r: Self = .{ .limbs = @splat(0) };
            r.limbs[0] = @truncate(v);
            if (L >= 2) r.limbs[1] = @truncate(v >> 32);
            return r;
        }
        pub inline fn eq(a: Self, b: Self) bool {
            var diff: u32 = 0;
            inline for (0..L) |i| diff |= (a.limbs[i] ^ b.limbs[i]);
            return diff == 0;
        }
        pub inline fn montN0Inv32(self: Self) u32 {
            const n0 = self.limbs[0];
            var inv: u32 = 1;
            inline for (0..HENSEL_STEPS_U32) |_| inv = inv *% (2 -% n0 *% inv);
            return 0 -% inv;
        }
    };
}

/// Direct modular ring `Z / mZ` over native unsigned integer `T`.
pub fn DirectModRing(comptime T: type) type {
    return struct {
        const Self = @This();
        pub const LANES: usize = 1;
        pub const Elem = T;
        pub const Mask = bool;

        mod: T,

        pub inline fn init(mod_val: T) Self {
            return .{ .mod = mod_val };
        }
        pub inline fn zero(_: *const Self) T {
            return 0;
        }
        pub inline fn one(_: *const Self) T {
            return 1;
        }
        pub inline fn select(_: *const Self, mask: bool, a: T, b: T) T {
            return if (mask) a else b;
        }
        pub inline fn eq(_: *const Self, a: T, b: T) bool {
            return a == b;
        }
        pub inline fn reduce(self: *const Self, x: T) T {
            return if (x >= self.mod) x % self.mod else x;
        }
        pub inline fn toMont(self: *const Self, x: T) T {
            return self.reduce(x);
        }
        pub inline fn fromMont(_: *const Self, x: T) T {
            return x;
        }
        pub inline fn add(self: *const Self, a: T, b: T) T {
            return addMod(T, a, b, self.mod);
        }
        pub inline fn sub(self: *const Self, a: T, b: T) T {
            return subMod(T, a, b, self.mod);
        }
        pub inline fn neg(self: *const Self, a: T) T {
            return negMod(T, a, self.mod);
        }
        pub inline fn mul(self: *const Self, a: T, b: T) T {
            return mulMod(T, a, b, self.mod);
        }
        pub inline fn sqr(self: *const Self, a: T) T {
            return mulMod(T, a, a, self.mod);
        }
        pub inline fn invMod(self: *const Self, a: T) ?T {
            return invModEuclid(T, a, self.mod);
        }
        pub inline fn powMod(self: *const Self, base: T, exp: T) T {
            return self_mod.powMod(T, base, exp, self.mod);
        }
        pub inline fn fromSigned(self: *const Self, v: i64) T {
            if (self.mod <= 1) return 0;
            if (v >= 0) {
                const uv: u64 = @intCast(v);
                if (@bitSizeOf(T) <= 64) {
                    return @intCast(@as(u128, uv) % @as(u128, @intCast(self.mod)));
                }
                return @as(T, uv) % self.mod;
            }
            const mag: u64 = @abs(v);
            const rem: T = if (@bitSizeOf(T) <= 64)
                @intCast(@as(u128, mag) % @as(u128, @intCast(self.mod)))
            else
                @as(T, mag) % self.mod;
            return if (rem == 0) 0 else self.mod - rem;
        }
    };
}

/// Scalar CIOS Montgomery ring `Z / mZ` for any odd modulus whose width is a multiple of 64 bits.
pub fn MontScalarRing(comptime T: type) type {
    const bits = @bitSizeOf(T);
    comptime {
        if (bits < MONT_WORD_BITS or (bits % MONT_WORD_BITS) != 0) {
            @compileError("MontScalarRing requires bit width to be a positive multiple of 64");
        }
    }
    const limbs = bits / MONT_WORD_BITS;

    return struct {
        const Self = @This();
        pub const LANES: usize = 1;
        pub const Elem = T;
        pub const Mask = bool;

        mod: T,
        m: [limbs]u64,
        n0_inv: u64,
        r1: T,
        r2: T,

        pub fn init(mod_val: T) Self {
            std.debug.assert(mod_val >= 3 and (mod_val & 1) == 1);
            const m = unpack(mod_val);
            var inv: u64 = 1;
            inline for (0..HENSEL_STEPS_U64) |_| inv = inv *% (@as(u64, 2) -% m[0] *% inv);
            var r1: T = 1;
            for (0..bits) |_| r1 = addMod(T, r1, r1, mod_val);
            var r2: T = r1;
            for (0..bits) |_| r2 = addMod(T, r2, r2, mod_val);
            return .{ .mod = mod_val, .m = m, .n0_inv = 0 -% inv, .r1 = r1, .r2 = r2 };
        }

        inline fn unpack(x: T) [limbs]u64 {
            var words: [limbs]u64 = undefined;
            inline for (0..limbs) |i| {
                words[i] = if (limbs == 1) x else @truncate(x >> @intCast(64 * i));
            }
            return words;
        }

        pub inline fn zero(_: *const Self) T {
            return 0;
        }
        pub inline fn one(self: *const Self) T {
            return self.r1;
        }
        pub inline fn select(_: *const Self, mask: bool, a: T, b: T) T {
            return if (mask) a else b;
        }
        pub inline fn eq(_: *const Self, a: T, b: T) bool {
            return a == b;
        }
        pub inline fn add(self: *const Self, a: T, b: T) T {
            return addMod(T, a, b, self.mod);
        }
        pub inline fn sub(self: *const Self, a: T, b: T) T {
            return subMod(T, a, b, self.mod);
        }
        pub inline fn neg(self: *const Self, a: T) T {
            return negMod(T, a, self.mod);
        }
        pub inline fn mul(self: *const Self, a_in: T, b_in: T) T {
            const a = unpack(a_in);
            const b = unpack(b_in);
            var t: [limbs + 1]u64 = @splat(0);
            inline for (0..limbs) |i| {
                const bi = b[i];
                var carry: u128 = 0;
                inline for (0..limbs) |j| {
                    const product = @as(u128, a[j]) * bi + t[j] + carry;
                    t[j] = @truncate(product);
                    carry = product >> 64;
                }
                const top = @as(u128, t[limbs]) + carry;
                t[limbs] = @truncate(top);
                const top_carry: u64 = @truncate(top >> 64);

                const k = t[0] *% self.n0_inv;
                carry = (@as(u128, k) * self.m[0] + t[0]) >> 64;
                inline for (1..limbs) |j| {
                    const sum = @as(u128, k) * self.m[j] + t[j] + carry;
                    t[j - 1] = @truncate(sum);
                    carry = sum >> 64;
                }
                const reduced_top = @as(u128, t[limbs]) + carry;
                t[limbs - 1] = @truncate(reduced_top);
                t[limbs] = @truncate((reduced_top >> 64) + top_carry);
            }
            var res: T = 0;
            inline for (0..limbs) |i| {
                res |= if (limbs == 1) t[0] else (@as(T, t[i]) << @intCast(64 * i));
            }
            return if (t[limbs] != 0 or res >= self.mod) res -% self.mod else res;
        }
        pub inline fn sqr(self: *const Self, a: T) T {
            return self.mul(a, a);
        }
        pub inline fn toMont(self: *const Self, x: T) T {
            return self.mul(if (x >= self.mod) x % self.mod else x, self.r2);
        }
        pub inline fn fromMont(self: *const Self, x: T) T {
            return self.mul(x, 1);
        }
        pub fn invMod(self: *const Self, a_mont: T) ?T {
            const a_std = self.fromMont(a_mont);
            const inv_std = invModEuclid(T, a_std, self.mod) orelse return null;
            return self.toMont(inv_std);
        }
    };
}

/// Montgomery's batch inversion trick over any self-based `Ring`.
pub fn batchInvert(
    comptime Ring: type,
    comptime N: usize,
    ring: *const Ring,
    vals: *const [N]Ring.Elem,
    out: *[N]Ring.Elem,
) bool {
    if (N == 0) return true;
    var prefix: [N]Ring.Elem = undefined;
    prefix[0] = vals[0];
    for (1..N) |i| prefix[i] = ring.mul(prefix[i - 1], vals[i]);
    var inv_acc = ring.invMod(prefix[N - 1]) orelse return false;
    var i: usize = N - 1;
    while (i > 0) : (i -= 1) {
        out[i] = ring.mul(inv_acc, prefix[i - 1]);
        inv_acc = ring.mul(inv_acc, vals[i]);
    }
    out[0] = inv_acc;
    return true;
}

// =============================================================================
// Invertible Affine Groupoid over Any Ring (`Z / mZ`)
// =============================================================================

pub const GroupoidOpts = struct {
    track_members: bool = false,
    track_span_witness: bool = false,
};

pub const EqOutcome = enum {
    merged,
    solved,
    verified,
    conflict,
    degenerate,
};

pub fn AffineGroupoidEx(comptime Key: type, comptime Ring: type, comptime opts: GroupoidOpts) type {
    const T = Ring.Elem;
    const is_indexed = (Key == usize);

    return struct {
        const Self = @This();
        pub const Scalar = T;

        pub const SolvedEntry = struct {
            key: Key,
            val: T,
        };

        pub const Morphism = struct {
            s: T,
            t: T,

            pub inline fn identity() Morphism {
                return .{ .s = 1, .t = 0 };
            }
            pub inline fn applyRing(self: Morphism, ring: *const Ring, x: T) T {
                return ring.add(ring.mul(self.s, ring.reduce(x)), self.t);
            }
            pub inline fn apply(self: Morphism, x: T, mod_n: T) T {
                const r = Ring.init(mod_n);
                return self.applyRing(&r, x);
            }
            pub inline fn composeRing(g: Morphism, f: Morphism, ring: *const Ring) Morphism {
                return .{
                    .s = ring.mul(g.s, f.s),
                    .t = ring.add(ring.mul(g.s, f.t), g.t),
                };
            }
            pub inline fn compose(g: Morphism, f: Morphism, mod_n: T) Morphism {
                const r = Ring.init(mod_n);
                return composeRing(g, f, &r);
            }
            pub inline fn invertRing(self: Morphism, ring: *const Ring) ?Morphism {
                const s_inv = ring.invMod(self.s) orelse return null;
                const st = ring.mul(s_inv, self.t);
                return .{ .s = s_inv, .t = ring.neg(st) };
            }
            pub inline fn invert(self: Morphism, mod_n: T) ?Morphism {
                const r = Ring.init(mod_n);
                return self.invertRing(&r);
            }
        };

        pub const RelationOutcome = union(enum) {
            merged: void,
            merged_pinned: struct { root: usize, root_value: T },
            consistent_cycle: void,
            holonomy_collapse: struct { root: usize, root_value: T },
            cocycle_obstruction: struct { discrepancy: T, witness_len: usize = 0 },
            degenerate: void,
        };

        pub const AddRelationReturn = if (opts.track_span_witness) std.mem.Allocator.Error!RelationOutcome else RelationOutcome;

        const MEMBER_NONE: usize = std.math.maxInt(usize);
        const KeyMap = if (is_indexed) void else std.AutoHashMap(Key, usize);
        const KeyList = if (is_indexed) void else std.ArrayList(Key);
        const SpanAdjList = if (opts.track_span_witness) std.ArrayList(std.ArrayList(usize)) else void;
        const MemberIndexList = if (opts.track_members) std.ArrayList(usize) else void;

        alloc: std.mem.Allocator,
        mod_n: T,
        ring: Ring,
        parent: std.ArrayList(usize) = .empty,
        pot: std.ArrayList(Morphism) = .empty,
        size: std.ArrayList(usize) = .empty,
        pinned: std.ArrayList(?T) = .empty,
        key_map: KeyMap,
        keys: KeyList,
        span_adj: SpanAdjList,
        member_head: MemberIndexList,
        member_tail: MemberIndexList,
        member_next: MemberIndexList,
        unsolved_components: usize = 0,
        merges: u64 = 0,
        holonomy_collapses: u64 = 0,
        anchor_pins: u64 = 0,
        consistent_cycles: u64 = 0,
        cocycle_obstructions: u64 = 0,
        direct_solves: u64 = 0,

        pub fn init(alloc: std.mem.Allocator, n_nodes: usize, mod_n: T) !Self {
            if (mod_n <= 1) return error.InvalidGroupoidModulus;
            var self = initEmpty(alloc, mod_n);
            errdefer self.deinit();
            try self.parent.ensureTotalCapacity(alloc, n_nodes);
            try self.pot.ensureTotalCapacity(alloc, n_nodes);
            try self.size.ensureTotalCapacity(alloc, n_nodes);
            try self.pinned.ensureTotalCapacity(alloc, n_nodes);
            if (opts.track_span_witness) try self.span_adj.ensureTotalCapacity(alloc, n_nodes);
            if (opts.track_members) {
                try self.member_head.ensureTotalCapacity(alloc, n_nodes);
                try self.member_tail.ensureTotalCapacity(alloc, n_nodes);
                try self.member_next.ensureTotalCapacity(alloc, n_nodes);
            }
            for (0..n_nodes) |i| {
                self.parent.appendAssumeCapacity(i);
                self.pot.appendAssumeCapacity(Morphism.identity());
                self.size.appendAssumeCapacity(1);
                self.pinned.appendAssumeCapacity(null);
                if (opts.track_span_witness) self.span_adj.appendAssumeCapacity(.empty);
                if (opts.track_members) {
                    self.member_head.appendAssumeCapacity(i);
                    self.member_tail.appendAssumeCapacity(i);
                    self.member_next.appendAssumeCapacity(MEMBER_NONE);
                }
            }
            self.unsolved_components = n_nodes;
            return self;
        }

        pub fn initKeyed(alloc: std.mem.Allocator, mod_n: T) Self {
            comptime {
                if (is_indexed) @compileError("initKeyed requires Key != usize; use init(alloc, n_nodes, mod_n)");
            }
            return initEmpty(alloc, mod_n);
        }

        fn initEmpty(alloc: std.mem.Allocator, mod_n: T) Self {
            return .{
                .alloc = alloc,
                .mod_n = mod_n,
                .ring = Ring.init(mod_n),
                .key_map = if (is_indexed) {} else std.AutoHashMap(Key, usize).init(alloc),
                .keys = if (is_indexed) {} else .empty,
                .span_adj = if (opts.track_span_witness) .empty else {},
                .member_head = if (opts.track_members) .empty else {},
                .member_tail = if (opts.track_members) .empty else {},
                .member_next = if (opts.track_members) .empty else {},
            };
        }

        pub fn deinit(self: *Self) void {
            if (opts.track_span_witness) {
                for (self.span_adj.items) |*adj| adj.deinit(self.alloc);
                self.span_adj.deinit(self.alloc);
            }
            if (opts.track_members) {
                self.member_head.deinit(self.alloc);
                self.member_tail.deinit(self.alloc);
                self.member_next.deinit(self.alloc);
            }
            if (!is_indexed) {
                self.key_map.deinit();
                self.keys.deinit(self.alloc);
            }
            self.parent.deinit(self.alloc);
            self.pot.deinit(self.alloc);
            self.size.deinit(self.alloc);
            self.pinned.deinit(self.alloc);
        }

        pub fn nodeCount(self: *const Self) usize {
            return self.parent.items.len;
        }

        pub fn addNode(self: *Self) !usize {
            const idx = self.parent.items.len;
            try self.parent.append(self.alloc, idx);
            errdefer _ = self.parent.pop();
            try self.pot.append(self.alloc, Morphism.identity());
            errdefer _ = self.pot.pop();
            try self.size.append(self.alloc, 1);
            errdefer _ = self.size.pop();
            try self.pinned.append(self.alloc, null);
            errdefer _ = self.pinned.pop();
            if (opts.track_span_witness) {
                try self.span_adj.append(self.alloc, .empty);
            }
            errdefer if (opts.track_span_witness) {
                _ = self.span_adj.pop();
            };
            if (opts.track_members) {
                try self.member_head.append(self.alloc, idx);
                errdefer _ = self.member_head.pop();
                try self.member_tail.append(self.alloc, idx);
                errdefer _ = self.member_tail.pop();
                try self.member_next.append(self.alloc, MEMBER_NONE);
            }
            self.unsolved_components += 1;
            return idx;
        }

        pub fn internKey(self: *Self, key: Key) !usize {
            comptime {
                if (is_indexed) @compileError("internKey is only for keyed AffineGroupoidEx (Key != usize)");
            }
            if (self.key_map.get(key)) |idx| return idx;
            const idx = try self.addNode();
            try self.keys.append(self.alloc, key);
            errdefer _ = self.keys.pop();
            try self.key_map.put(key, idx);
            return idx;
        }

        pub fn find(self: *Self, x: usize) struct { root: usize, morph: Morphism } {
            if (self.parent.items[x] == x) return .{ .root = x, .morph = Morphism.identity() };
            const par_res = self.find(self.parent.items[x]);
            self.parent.items[x] = par_res.root;
            self.pot.items[x] = Morphism.composeRing(self.pot.items[x], par_res.morph, &self.ring);
            return .{ .root = par_res.root, .morph = self.pot.items[x] };
        }

        pub fn isSolved(self: *Self, u: usize) bool {
            return self.pinned.items[self.find(u).root] != null;
        }

        pub fn resolveNode(self: *Self, u: usize) ?T {
            const fu = self.find(u);
            const rv = self.pinned.items[fu.root] orelse return null;
            return fu.morph.applyRing(&self.ring, rv);
        }

        pub fn componentSize(self: *Self, u: usize) usize {
            return self.size.items[self.find(u).root];
        }

        fn emitMemberRange(
            self: *Self,
            start_node: usize,
            count: usize,
            root_val: T,
            out_solved: ?*std.ArrayList(SolvedEntry),
        ) !void {
            if (!opts.track_members) return;
            const out = out_solved orelse return;
            if (count == 0 or start_node == MEMBER_NONE) return;
            try out.ensureUnusedCapacity(self.alloc, count);
            var cur = start_node;
            var emitted: usize = 0;
            while (cur != MEMBER_NONE and emitted < count) : (emitted += 1) {
                const fn_res = self.find(cur);
                const val = fn_res.morph.applyRing(&self.ring, root_val);
                const k: Key = if (is_indexed) cur else self.keys.items[cur];
                out.appendAssumeCapacity(.{ .key = k, .val = val });
                cur = self.member_next.items[cur];
            }
            std.debug.assert(emitted == count);
        }

        fn emitSolvedComponent(
            self: *Self,
            root: usize,
            root_val: T,
            out_solved: ?*std.ArrayList(SolvedEntry),
        ) !void {
            if (!opts.track_members) return;
            try self.emitMemberRange(self.member_head.items[root], self.size.items[root], root_val, out_solved);
        }

        fn mergeMemberLists(self: *Self, dst_root: usize, src_root: usize) void {
            if (!opts.track_members) return;
            std.debug.assert(dst_root != src_root);
            const src_head = self.member_head.items[src_root];
            if (src_head == MEMBER_NONE) return;
            const dst_head = self.member_head.items[dst_root];
            if (dst_head == MEMBER_NONE) {
                self.member_head.items[dst_root] = src_head;
                self.member_tail.items[dst_root] = self.member_tail.items[src_root];
            } else {
                const dst_tail = self.member_tail.items[dst_root];
                self.member_next.items[dst_tail] = src_head;
                self.member_tail.items[dst_root] = self.member_tail.items[src_root];
            }
            self.member_head.items[src_root] = MEMBER_NONE;
            self.member_tail.items[src_root] = MEMBER_NONE;
        }

        fn shortestSpanPathLen(self: *const Self, src: usize, dst: usize) !usize {
            if (!opts.track_span_witness) return 0;
            if (src == dst) return 0;
            const n = self.parent.items.len;
            const dist = try self.alloc.alloc(usize, n);
            defer self.alloc.free(dist);
            const inf_d = std.math.maxInt(usize);
            @memset(dist, inf_d);

            var queue: std.ArrayList(usize) = .empty;
            defer queue.deinit(self.alloc);
            dist[src] = 0;
            try queue.append(self.alloc, src);

            var head: usize = 0;
            while (head < queue.items.len) : (head += 1) {
                const cur = queue.items[head];
                if (cur == dst) return dist[cur];
                for (self.span_adj.items[cur].items) |nxt| {
                    if (dist[nxt] == inf_d) {
                        dist[nxt] = dist[cur] + 1;
                        if (nxt == dst) return dist[nxt];
                        try queue.append(self.alloc, nxt);
                    }
                }
            }
            return n;
        }

        pub fn pinNode(self: *Self, u: usize, val_in: T) RelationOutcome {
            const val = self.ring.reduce(val_in);
            const fu = self.find(u);
            const inv_pu = fu.morph.invertRing(&self.ring) orelse {
                self.cocycle_obstructions += 1;
                return .{ .cocycle_obstruction = .{ .discrepancy = val } };
            };
            const root_val = inv_pu.applyRing(&self.ring, val);
            if (self.pinned.items[fu.root]) |existing| {
                if (self.ring.eq(existing, root_val)) {
                    self.consistent_cycles += 1;
                    return .consistent_cycle;
                }
                self.cocycle_obstructions += 1;
                return .{ .cocycle_obstruction = .{ .discrepancy = self.ring.sub(root_val, existing) } };
            }
            self.pinned.items[fu.root] = root_val;
            self.unsolved_components -= 1;
            self.anchor_pins += 1;
            return .{ .merged_pinned = .{ .root = fu.root, .root_value = root_val } };
        }

        pub fn addRelation(self: *Self, u: usize, v: usize, raw_m: Morphism) AddRelationReturn {
            const m: Morphism = .{ .s = self.ring.reduce(raw_m.s), .t = self.ring.reduce(raw_m.t) };
            const fu = self.find(u);
            const fv = self.find(v);
            const pv_inv = fv.morph.invertRing(&self.ring) orelse {
                self.cocycle_obstructions += 1;
                return .{ .cocycle_obstruction = .{ .discrepancy = fv.morph.t, .witness_len = if (opts.track_span_witness) 1 else 0 } };
            };

            if (fu.root != fv.root) {
                const pu_opt = self.pinned.items[fu.root];
                const pv_opt = self.pinned.items[fv.root];

                if (m.invertRing(&self.ring) == null) {
                    // Non-invertible slope `m.s` across distinct components cannot form an invertible tree edge.
                    if (pu_opt != null and pv_opt != null) {
                        const val_u = fu.morph.applyRing(&self.ring, pu_opt.?);
                        const val_v = fv.morph.applyRing(&self.ring, pv_opt.?);
                        const pred_v = m.applyRing(&self.ring, val_u);
                        if (self.ring.eq(pred_v, val_v)) {
                            self.consistent_cycles += 1;
                            return .consistent_cycle;
                        }
                        self.cocycle_obstructions += 1;
                        return .{ .cocycle_obstruction = .{
                            .discrepancy = self.ring.sub(pred_v, val_v),
                            .witness_len = if (opts.track_span_witness) 1 else 0,
                        } };
                    }
                    if (pv_opt) |rv| {
                        // v is pinned, u is unpinned: m.s * x_u == val_v - m.t (mod mod_n).
                        const val_v = fv.morph.applyRing(&self.ring, rv);
                        const rhs_u = self.ring.sub(val_v, m.t);
                        const g = std.math.gcd(m.s, self.mod_n);
                        if (rhs_u % g != 0) {
                            self.cocycle_obstructions += 1;
                            return .{ .cocycle_obstruction = .{
                                .discrepancy = rhs_u,
                                .witness_len = if (opts.track_span_witness) 1 else 0,
                            } };
                        }
                    }
                    return .degenerate;
                }

                const r_bridge = Morphism.composeRing(pv_inv, Morphism.composeRing(m, fu.morph, &self.ring), &self.ring);
                const inv_b = r_bridge.invertRing(&self.ring) orelse {
                    return .degenerate;
                };

                if (pu_opt != null and pv_opt != null) {
                    const pred_rv = r_bridge.applyRing(&self.ring, pu_opt.?);
                    if (self.ring.eq(pred_rv, pv_opt.?)) {
                        if (opts.track_span_witness) {
                            try self.span_adj.items[u].append(self.alloc, v);
                            try self.span_adj.items[v].append(self.alloc, u);
                        }
                        if (self.size.items[fu.root] < self.size.items[fv.root]) {
                            self.parent.items[fu.root] = fv.root;
                            self.pot.items[fu.root] = inv_b;
                            self.size.items[fv.root] += self.size.items[fu.root];
                            self.mergeMemberLists(fv.root, fu.root);
                        } else {
                            self.parent.items[fv.root] = fu.root;
                            self.pot.items[fv.root] = r_bridge;
                            self.size.items[fu.root] += self.size.items[fv.root];
                            self.mergeMemberLists(fu.root, fv.root);
                        }
                        self.consistent_cycles += 1;
                        return .consistent_cycle;
                    }
                    self.cocycle_obstructions += 1;
                    return .{ .cocycle_obstruction = .{
                        .discrepancy = self.ring.sub(pred_rv, pv_opt.?),
                        .witness_len = if (opts.track_span_witness) 1 else 0,
                    } };
                }

                if (opts.track_span_witness) {
                    try self.span_adj.items[u].append(self.alloc, v);
                    try self.span_adj.items[v].append(self.alloc, u);
                }

                if (self.size.items[fu.root] < self.size.items[fv.root]) {
                    self.parent.items[fu.root] = fv.root;
                    self.pot.items[fu.root] = inv_b;
                    self.size.items[fv.root] += self.size.items[fu.root];
                    self.mergeMemberLists(fv.root, fu.root);
                    if (pv_opt == null and pu_opt != null) {
                        const rval = r_bridge.applyRing(&self.ring, pu_opt.?);
                        self.pinned.items[fv.root] = rval;
                        self.unsolved_components -= 1;
                        self.anchor_pins += 1;
                        return .{ .merged_pinned = .{ .root = fv.root, .root_value = rval } };
                    } else if (pv_opt != null and pu_opt == null) {
                        self.unsolved_components -= 1;
                        self.anchor_pins += 1;
                        return .{ .merged_pinned = .{ .root = fv.root, .root_value = pv_opt.? } };
                    }
                } else {
                    self.parent.items[fv.root] = fu.root;
                    self.pot.items[fv.root] = r_bridge;
                    self.size.items[fu.root] += self.size.items[fv.root];
                    self.mergeMemberLists(fu.root, fv.root);
                    if (pu_opt == null and pv_opt != null) {
                        const rval = inv_b.applyRing(&self.ring, pv_opt.?);
                        self.pinned.items[fu.root] = rval;
                        self.unsolved_components -= 1;
                        self.anchor_pins += 1;
                        return .{ .merged_pinned = .{ .root = fu.root, .root_value = rval } };
                    } else if (pu_opt != null and pv_opt == null) {
                        self.unsolved_components -= 1;
                        self.anchor_pins += 1;
                        return .{ .merged_pinned = .{ .root = fu.root, .root_value = pu_opt.? } };
                    }
                }
                self.unsolved_components -= 1;
                self.merges += 1;
                return .merged;
            }

            const m_loop = Morphism.composeRing(pv_inv, Morphism.composeRing(m, fu.morph, &self.ring), &self.ring);
            const wit_len: usize = if (opts.track_span_witness) (try self.shortestSpanPathLen(u, v)) + 1 else 0;

            if (self.ring.eq(m_loop.s, 1)) {
                if (self.ring.eq(m_loop.t, 0)) {
                    self.consistent_cycles += 1;
                    return .consistent_cycle;
                }
                self.cocycle_obstructions += 1;
                return .{ .cocycle_obstruction = .{ .discrepancy = m_loop.t, .witness_len = wit_len } };
            }

            const one_minus_s = self.ring.sub(1, m_loop.s);
            if (self.ring.invMod(one_minus_s)) |inv_denom| {
                const collapsed = self.ring.mul(inv_denom, m_loop.t);
                if (self.pinned.items[fu.root]) |existing| {
                    if (self.ring.eq(existing, collapsed)) {
                        self.consistent_cycles += 1;
                        return .consistent_cycle;
                    }
                    self.cocycle_obstructions += 1;
                    return .{ .cocycle_obstruction = .{
                        .discrepancy = self.ring.sub(collapsed, existing),
                        .witness_len = wit_len,
                    } };
                }
                self.pinned.items[fu.root] = collapsed;
                self.unsolved_components -= 1;
                self.holonomy_collapses += 1;
                return .{ .holonomy_collapse = .{ .root = fu.root, .root_value = collapsed } };
            }

            if (self.pinned.items[fu.root]) |existing| {
                const eval = m_loop.applyRing(&self.ring, existing);
                if (self.ring.eq(eval, existing)) {
                    self.consistent_cycles += 1;
                    return .consistent_cycle;
                }
                self.cocycle_obstructions += 1;
                return .{ .cocycle_obstruction = .{
                    .discrepancy = self.ring.sub(eval, existing),
                    .witness_len = wit_len,
                } };
            }
            // Composite modulus: `(1 - s_loop) * r == t_loop (mod mod_n)` is solvable iff `gcd(1 - s_loop, mod_n) | t_loop`.
            const g = std.math.gcd(one_minus_s, self.mod_n);
            if (m_loop.t % g != 0) {
                self.cocycle_obstructions += 1;
                return .{ .cocycle_obstruction = .{ .discrepancy = m_loop.t, .witness_len = wit_len } };
            }
            return .degenerate;
        }

        pub fn addLinearCollision(
            self: *Self,
            u: usize,
            a1_in: T,
            b1_in: T,
            v: usize,
            a2_in: T,
            b2_in: T,
        ) AddRelationReturn {
            const a1 = self.ring.reduce(a1_in);
            const b1 = self.ring.reduce(b1_in);
            const a2 = self.ring.reduce(a2_in);
            const b2 = self.ring.reduce(b2_in);

            if (self.ring.eq(b1, 0) and self.ring.eq(b2, 0)) {
                if (self.ring.eq(a1, a2)) {
                    self.consistent_cycles += 1;
                    return .consistent_cycle;
                }
                self.cocycle_obstructions += 1;
                return .{ .cocycle_obstruction = .{ .discrepancy = self.ring.sub(a1, a2) } };
            }
            if (self.ring.eq(b2, 0)) {
                const diff = self.ring.sub(a2, a1);
                const b1_inv = self.ring.invMod(b1) orelse {
                    const g = std.math.gcd(b1, self.mod_n);
                    if (diff % g != 0) {
                        self.cocycle_obstructions += 1;
                        return .{ .cocycle_obstruction = .{ .discrepancy = diff } };
                    }
                    return .degenerate;
                };
                return self.pinNode(u, self.ring.mul(diff, b1_inv));
            }
            if (self.ring.eq(b1, 0)) {
                const diff = self.ring.sub(a1, a2);
                const b2_inv = self.ring.invMod(b2) orelse {
                    const g = std.math.gcd(b2, self.mod_n);
                    if (diff % g != 0) {
                        self.cocycle_obstructions += 1;
                        return .{ .cocycle_obstruction = .{ .discrepancy = diff } };
                    }
                    return .degenerate;
                };
                return self.pinNode(v, self.ring.mul(diff, b2_inv));
            }

            const b2_inv = self.ring.invMod(b2) orelse {
                const diff = self.ring.sub(a1, a2);
                const g = std.math.gcd(std.math.gcd(b1, b2), self.mod_n);
                if (diff % g != 0) {
                    self.cocycle_obstructions += 1;
                    return .{ .cocycle_obstruction = .{ .discrepancy = diff } };
                }
                return .degenerate;
            };
            const s = self.ring.mul(b1, b2_inv);
            const t = self.ring.mul(self.ring.sub(a1, a2), b2_inv);
            return self.addRelation(u, v, .{ .s = s, .t = t });
        }

        pub fn getSolved(self: *Self, key: Key) ?T {
            if (is_indexed) return self.resolveNode(key);
            const idx = self.key_map.get(key) orelse return null;
            return self.resolveNode(idx);
        }

        pub fn onIdealKnown(self: *Self, key: Key, val: T, out_solved: ?*std.ArrayList(SolvedEntry)) !void {
            const idx = if (is_indexed) key else try self.internKey(key);
            const outcome = self.pinNode(idx, val);
            switch (outcome) {
                .merged_pinned => |mp_res| try self.emitSolvedComponent(mp_res.root, mp_res.root_value, out_solved),
                else => {},
            }
        }

        pub fn addSignedLinearEq(
            self: *Self,
            k1: Key,
            m1_in: i64,
            k2: Key,
            m2_in: i64,
            rhs_in: T,
            out_solved: ?*std.ArrayList(SolvedEntry),
        ) !EqOutcome {
            return self.addLinearEq2Mod(k1, self.ring.fromSigned(m1_in), k2, self.ring.fromSigned(m2_in), rhs_in, out_solved);
        }

        pub fn add2UnkRelation(
            self: *Self,
            k1: Key,
            m1_in: i64,
            k2: Key,
            m2_in: i64,
            rhs_in: T,
            out_solved: *std.ArrayList(SolvedEntry),
        ) !void {
            _ = try self.addSignedLinearEq(k1, m1_in, k2, m2_in, rhs_in, out_solved);
        }

        pub fn addLinearEq2Mod(
            self: *Self,
            k1: Key,
            m1_in: T,
            k2: Key,
            m2_in: T,
            rhs_in: T,
            out_solved: ?*std.ArrayList(SolvedEntry),
        ) !EqOutcome {
            const m1 = self.ring.reduce(m1_in);
            const m2 = self.ring.reduce(m2_in);
            const rhs = self.ring.reduce(rhs_in);

            if (self.ring.eq(m1, 0) and self.ring.eq(m2, 0)) {
                if (self.ring.eq(rhs, 0)) return .degenerate;
                self.cocycle_obstructions += 1;
                return .conflict;
            }
            if (self.ring.eq(m1, 0)) {
                const inv2 = self.ring.invMod(m2) orelse {
                    const g = std.math.gcd(m2, self.mod_n);
                    if (rhs % g == 0) return .degenerate;
                    self.cocycle_obstructions += 1;
                    return .conflict;
                };
                const idx2 = if (is_indexed) k2 else try self.internKey(k2);
                const out = self.pinNode(idx2, self.ring.mul(self.ring.neg(rhs), inv2));
                return switch (out) {
                    .merged_pinned => |mp_res| blk: {
                        self.direct_solves += 1;
                        try self.emitSolvedComponent(mp_res.root, mp_res.root_value, out_solved);
                        break :blk .solved;
                    },
                    .consistent_cycle => .verified,
                    .cocycle_obstruction => .conflict,
                    else => .degenerate,
                };
            }
            if (self.ring.eq(m2, 0)) {
                const inv1 = self.ring.invMod(m1) orelse {
                    const g = std.math.gcd(m1, self.mod_n);
                    if (rhs % g == 0) return .degenerate;
                    self.cocycle_obstructions += 1;
                    return .conflict;
                };
                const idx1 = if (is_indexed) k1 else try self.internKey(k1);
                const out = self.pinNode(idx1, self.ring.mul(self.ring.neg(rhs), inv1));
                return switch (out) {
                    .merged_pinned => |mp_res| blk: {
                        self.direct_solves += 1;
                        try self.emitSolvedComponent(mp_res.root, mp_res.root_value, out_solved);
                        break :blk .solved;
                    },
                    .consistent_cycle => .verified,
                    .cocycle_obstruction => .conflict,
                    else => .degenerate,
                };
            }

            const u = if (is_indexed) k1 else try self.internKey(k1);
            const v = if (is_indexed) k2 else try self.internKey(k2);
            if (u == v) {
                const tot = self.ring.add(m1, m2);
                const inv_t = self.ring.invMod(tot) orelse {
                    const g = std.math.gcd(tot, self.mod_n);
                    if (rhs % g == 0) return .degenerate;
                    self.cocycle_obstructions += 1;
                    return .conflict;
                };
                const out = self.pinNode(u, self.ring.mul(self.ring.neg(rhs), inv_t));
                return switch (out) {
                    .merged_pinned => |mp_res| blk: {
                        self.direct_solves += 1;
                        try self.emitSolvedComponent(mp_res.root, mp_res.root_value, out_solved);
                        break :blk .solved;
                    },
                    .consistent_cycle => .verified,
                    .cocycle_obstruction => .conflict,
                    else => .degenerate,
                };
            }

            const inv_m2 = self.ring.invMod(m2) orelse {
                const g = std.math.gcd(std.math.gcd(m1, m2), self.mod_n);
                if (rhs % g != 0) {
                    self.cocycle_obstructions += 1;
                    return .conflict;
                }
                return .degenerate;
            };
            const s = self.ring.mul(self.ring.neg(m1), inv_m2);
            const t = self.ring.mul(self.ring.neg(rhs), inv_m2);

            const fu_before = self.find(u);
            const fv_before = self.find(v);
            const was_diff = fu_before.root != fv_before.root;
            const u_was_pinned = self.pinned.items[fu_before.root] != null;
            const v_was_pinned = self.pinned.items[fv_before.root] != null;
            const newly_solved_head: usize = if (opts.track_members and was_diff and (u_was_pinned != v_was_pinned))
                self.member_head.items[if (!u_was_pinned) fu_before.root else fv_before.root]
            else
                MEMBER_NONE;
            const newly_solved_count: usize = if (opts.track_members and was_diff and (u_was_pinned != v_was_pinned))
                self.size.items[if (!u_was_pinned) fu_before.root else fv_before.root]
            else
                0;

            const rel_out = if (opts.track_span_witness)
                try self.addRelation(u, v, .{ .s = s, .t = t })
            else
                self.addRelation(u, v, .{ .s = s, .t = t });

            switch (rel_out) {
                .merged => return .merged,
                .merged_pinned => |mp_res| {
                    if (opts.track_members and was_diff and (u_was_pinned != v_was_pinned)) {
                        try self.emitMemberRange(newly_solved_head, newly_solved_count, mp_res.root_value, out_solved);
                    } else if (opts.track_members and !u_was_pinned and !v_was_pinned) {
                        try self.emitSolvedComponent(mp_res.root, mp_res.root_value, out_solved);
                    }
                    return .solved;
                },
                .holonomy_collapse => |hc| {
                    try self.emitSolvedComponent(hc.root, hc.root_value, out_solved);
                    return .solved;
                },
                .consistent_cycle => return .verified,
                .cocycle_obstruction => return .conflict,
                .degenerate => return .degenerate,
            }
        }
    };
}

pub fn AffineGroupoid(comptime T: type) type {
    return AffineGroupoidEx(usize, DirectModRing(T), .{});
}

pub fn WitnessAffineGroupoid(comptime T: type) type {
    return AffineGroupoidEx(usize, DirectModRing(T), .{ .track_span_witness = true });
}

pub fn OnlineG2Pool(comptime Key: type, comptime Scalar: type) type {
    return AffineGroupoidEx(Key, DirectModRing(Scalar), .{ .track_members = true });
}

pub fn LazyG2Pool(comptime Key: type, comptime Scalar: type) type {
    return AffineGroupoidEx(Key, DirectModRing(Scalar), .{ .track_members = false });
}

// =============================================================================
// Backtrackable / Undo-Stack GF(2) Affine Groupoid (`UndoGroupoidF2`)
// Ready for CDCL Decision-Level Rollback
// =============================================================================

/// Backtrackable GF(2) affine groupoid (union-by-size WITHOUT path compression).
///
/// Maintains equivalence constraints `x_u XOR x_v = parity` (`parity in {0, 1}`)
/// and constant pins `x_u = val` (`val in {0, 1}`), each tagged with a caller-supplied
/// `reason: u32` (clause/row/decision ID).
///
/// Invariants:
/// - Every `addXor2` and `pin` is `O(log N)` and appends at most ONE record to `undo_trail`.
/// - `pushLevel()` / `popLevel()` / `undoTo(mark)` revert ALL structural & pin mutations
///   in exact LIFO order in `O(popped_ops)` with zero allocations.
/// - Every tree link `(child -> parent)` stores the exact parity `x_child ^ x_parent`
///   and `edge_reason`, enabling exact spanning-tree reason extraction for CDCL conflict clauses.
pub const UndoGroupoidF2 = struct {
    /// Sentinel value indicating no clause/row/decision justification tag is attached.
    pub const NO_REASON: u32 = std.math.maxInt(u32);
    /// Sentinel value in `pin_val` indicating an unpinned root (`0`/`1` denote pinned Boolean values).
    const PIN_UNPINNED: i8 = -1;

    pub const FindResult = struct {
        root: u32,
        /// `x_node = x_root ^ parity`.
        parity: u1,
        depth: u32,
    };

    pub const Outcome = union(enum) {
        /// Two unpinned components merged into `new_root`.
        merged: struct { new_root: u32, child_root: u32 },
        /// A component became newly pinned to `root_val` (via `pin` or merging with a pinned tree).
        pinned: struct { root: u32, root_val: u1 },
        /// Constraint was already implied (0-holonomy consistent cycle or matching pin).
        consistent_cycle: void,
        /// Odd-parity holonomy cycle `x_u ^ x_v == parity` contradicted existing path parity `!= parity`.
        holonomy_conflict: struct { u: u32, v: u32, expected_parity: u1, observed_parity: u1 },
        /// Pin or cross-component edge contradicted two known pinned values.
        pin_conflict: struct { u: u32, v: u32 },
    };

    const UndoEntry = union(enum) {
        union_edge: struct {
            child: u32,
            parent: u32,
            prev_parent_size: u32,
            prev_parent_pin: i8,
            prev_parent_pin_reason: u32,
            prev_unsolved: usize,
        },
        pin_root: struct {
            root: u32,
            prev_unsolved: usize,
        },
    };

    alloc: std.mem.Allocator,
    parent: []u32,
    /// `parity[i] = x_i ^ x_{parent[i]}` (`0` for roots).
    parity: []u1,
    /// Component sizes (valid at roots).
    size: []u32,
    /// Root pin: `-1` unpinned, `0` pinned false, `1` pinned true.
    pin_val: []i8,
    /// Reason tag on tree link `(i -> parent[i])`.
    edge_reason: []u32,
    /// Original endpoint in `child`'s component when `child -> parent` was linked.
    edge_orig_chd: []u32,
    /// Original endpoint in `parent`'s component when `child -> parent` was linked.
    edge_orig_par: []u32,
    /// Strictly increasing logical union timestamp for bridge decomposition.
    edge_time: []u32,
    /// Reason tag for root pin (`pin_val[root] >= 0`).
    pin_reason: []u32,
    undo_trail: std.ArrayListUnmanaged(UndoEntry) = .empty,
    level_marks: std.ArrayListUnmanaged(usize) = .empty,
    unsolved_components: usize,

    pub fn init(alloc: std.mem.Allocator, n_vars: usize) !UndoGroupoidF2 {
        const parent = try alloc.alloc(u32, n_vars);
        errdefer alloc.free(parent);
        const parity = try alloc.alloc(u1, n_vars);
        errdefer alloc.free(parity);
        const size = try alloc.alloc(u32, n_vars);
        errdefer alloc.free(size);
        const pin_val = try alloc.alloc(i8, n_vars);
        errdefer alloc.free(pin_val);
        const edge_reason = try alloc.alloc(u32, n_vars);
        errdefer alloc.free(edge_reason);
        const edge_orig_chd = try alloc.alloc(u32, n_vars);
        errdefer alloc.free(edge_orig_chd);
        const edge_orig_par = try alloc.alloc(u32, n_vars);
        errdefer alloc.free(edge_orig_par);
        const edge_time = try alloc.alloc(u32, n_vars);
        errdefer alloc.free(edge_time);
        const pin_reason = try alloc.alloc(u32, n_vars);
        errdefer alloc.free(pin_reason);

        for (0..n_vars) |i| {
            parent[i] = @intCast(i);
            parity[i] = 0;
            size[i] = 1;
            pin_val[i] = PIN_UNPINNED;
            edge_reason[i] = NO_REASON;
            edge_orig_chd[i] = @intCast(i);
            edge_orig_par[i] = @intCast(i);
            edge_time[i] = 0;
            pin_reason[i] = NO_REASON;
        }

        return .{
            .alloc = alloc,
            .parent = parent,
            .parity = parity,
            .size = size,
            .pin_val = pin_val,
            .edge_reason = edge_reason,
            .edge_orig_chd = edge_orig_chd,
            .edge_orig_par = edge_orig_par,
            .edge_time = edge_time,
            .pin_reason = pin_reason,
            .unsolved_components = n_vars,
        };
    }

    pub fn deinit(self: *UndoGroupoidF2) void {
        self.alloc.free(self.parent);
        self.alloc.free(self.parity);
        self.alloc.free(self.size);
        self.alloc.free(self.pin_val);
        self.alloc.free(self.edge_reason);
        self.alloc.free(self.edge_orig_chd);
        self.alloc.free(self.edge_orig_par);
        self.alloc.free(self.edge_time);
        self.alloc.free(self.pin_reason);
        self.undo_trail.deinit(self.alloc);
        self.level_marks.deinit(self.alloc);
    }

    pub fn varCount(self: *const UndoGroupoidF2) usize {
        return self.parent.len;
    }

    pub fn decisionLevel(self: *const UndoGroupoidF2) usize {
        return self.level_marks.items.len;
    }

    pub fn mark(self: *const UndoGroupoidF2) usize {
        return self.undo_trail.items.len;
    }

    /// Push a new backtrackable decision level and return the new level index.
    pub fn pushLevel(self: *UndoGroupoidF2) !usize {
        try self.level_marks.append(self.alloc, self.undo_trail.items.len);
        return self.level_marks.items.len;
    }

    /// Roll back all mutations appended after `trail_mark`.
    pub fn undoTo(self: *UndoGroupoidF2, trail_mark: usize) void {
        while (self.undo_trail.items.len > trail_mark) {
            const ent = self.undo_trail.pop().?;
            switch (ent) {
                .union_edge => |ue| {
                    self.parent[ue.child] = ue.child;
                    self.parity[ue.child] = 0;
                    self.edge_reason[ue.child] = NO_REASON;
                    self.edge_orig_chd[ue.child] = ue.child;
                    self.edge_orig_par[ue.child] = ue.child;
                    self.edge_time[ue.child] = 0;
                    self.size[ue.parent] = ue.prev_parent_size;
                    self.pin_val[ue.parent] = ue.prev_parent_pin;
                    self.pin_reason[ue.parent] = ue.prev_parent_pin_reason;
                    self.unsolved_components = ue.prev_unsolved;
                },
                .pin_root => |pr| {
                    self.pin_val[pr.root] = PIN_UNPINNED;
                    self.pin_reason[pr.root] = NO_REASON;
                    self.unsolved_components = pr.prev_unsolved;
                },
            }
        }
    }

    /// Pop back to `target_level` (`target_level <= decisionLevel()`).
    pub fn popToLevel(self: *UndoGroupoidF2, target_level: usize) void {
        std.debug.assert(target_level <= self.level_marks.items.len);
        if (target_level == self.level_marks.items.len) return;
        const trail_mark = self.level_marks.items[target_level];
        self.level_marks.shrinkRetainingCapacity(target_level);
        self.undoTo(trail_mark);
    }

    /// Pop one decision level (no-op at decision level 0 so base facts are preserved;
    /// use `undoTo(0)` for an explicit full reset).
    pub fn popLevel(self: *UndoGroupoidF2) void {
        if (self.level_marks.items.len == 0) return;
        const trail_mark = self.level_marks.pop().?;
        self.undoTo(trail_mark);
    }

    /// Find root and cumulative parity `x_u = x_root ^ parity` (NO path compression).
    pub fn find(self: *const UndoGroupoidF2, u: u32) FindResult {
        var cur = u;
        var p: u1 = 0;
        var depth: u32 = 0;
        while (self.parent[cur] != cur) {
            p ^= self.parity[cur];
            cur = self.parent[cur];
            depth += 1;
        }
        return .{ .root = cur, .parity = p, .depth = depth };
    }

    /// Resolve the Boolean value of `u` if its component is pinned, else `null`.
    pub fn resolve(self: *const UndoGroupoidF2, u: u32) ?u1 {
        const fu = self.find(u);
        const pv = self.pin_val[fu.root];
        if (pv < 0) return null;
        return @as(u1, @intCast(pv)) ^ fu.parity;
    }

    /// Return `x_u ^ x_v` if `u` and `v` are in the same component (or both pinned), else `null`.
    pub fn equivalent(self: *const UndoGroupoidF2, u: u32, v: u32) ?u1 {
        const fu = self.find(u);
        const fv = self.find(v);
        if (fu.root == fv.root) return fu.parity ^ fv.parity;
        const pu = self.pin_val[fu.root];
        const pv = self.pin_val[fv.root];
        if (pu >= 0 and pv >= 0) {
            const vu: u1 = @as(u1, @intCast(pu)) ^ fu.parity;
            const vv: u1 = @as(u1, @intCast(pv)) ^ fv.parity;
            return vu ^ vv;
        }
        return null;
    }

    /// Pin `x_u = val` with justification `reason`.
    pub fn pin(self: *UndoGroupoidF2, u: u32, val: u1, reason: u32) !Outcome {
        const fu = self.find(u);
        const root_val: u1 = val ^ fu.parity;
        const existing = self.pin_val[fu.root];
        if (existing >= 0) {
            if (@as(u1, @intCast(existing)) == root_val) return .consistent_cycle;
            return .{ .pin_conflict = .{ .u = u, .v = fu.root } };
        }
        const prev_unsolved = self.unsolved_components;
        try self.undo_trail.append(self.alloc, .{ .pin_root = .{
            .root = fu.root,
            .prev_unsolved = prev_unsolved,
        } });
        self.pin_val[fu.root] = @intCast(root_val);
        self.pin_reason[fu.root] = reason;
        self.unsolved_components -= 1;
        return .{ .pinned = .{ .root = fu.root, .root_val = root_val } };
    }

    /// Assert GF(2) affine relation `x_u XOR x_v = rel_parity` with justification `reason`.
    pub fn addXor2(self: *UndoGroupoidF2, u: u32, v: u32, rel_parity: u1, reason: u32) !Outcome {
        const fu = self.find(u);
        const fv = self.find(v);
        if (fu.root == fv.root) {
            const path_parity: u1 = fu.parity ^ fv.parity;
            if (path_parity == rel_parity) return .consistent_cycle;
            return .{ .holonomy_conflict = .{
                .u = u,
                .v = v,
                .expected_parity = path_parity,
                .observed_parity = rel_parity,
            } };
        }

        // Cross-component edge: x_{ru} ^ x_{rv} = fu.parity ^ fv.parity ^ rel_parity
        // When both trees are already pinned and agree, return `.consistent_cycle` without
        // mutating the spanning forest so `unsolved_components` and external component trackers
        // stay in sync.
        const bridge_parity: u1 = fu.parity ^ fv.parity ^ rel_parity;
        const pu = self.pin_val[fu.root];
        const pv = self.pin_val[fv.root];
        if (pu >= 0 and pv >= 0) {
            const p_u1: u1 = @intCast(pu);
            const p_v1: u1 = @intCast(pv);
            if ((p_u1 ^ p_v1) == bridge_parity) return .consistent_cycle;
            return .{ .pin_conflict = .{ .u = u, .v = v } };
        }

        // Union-by-size: attach smaller root under larger root (O(log N) height guarantee).
        var par = fu.root;
        var chd = fv.root;
        var par_pin = pu;
        var chd_pin = pv;
        var orig_par = u;
        var orig_chd = v;
        if (self.size[par] < self.size[chd]) {
            par = fv.root;
            chd = fu.root;
            par_pin = pv;
            chd_pin = pu;
            orig_par = v;
            orig_chd = u;
        }

        const prev_unsolved = self.unsolved_components;
        const merge_stamp: u32 = @intCast(self.undo_trail.items.len + 1);
        try self.undo_trail.append(self.alloc, .{ .union_edge = .{
            .child = chd,
            .parent = par,
            .prev_parent_size = self.size[par],
            .prev_parent_pin = self.pin_val[par],
            .prev_parent_pin_reason = self.pin_reason[par],
            .prev_unsolved = prev_unsolved,
        } });

        self.parent[chd] = par;
        self.parity[chd] = bridge_parity;
        self.edge_reason[chd] = reason;
        self.edge_orig_chd[chd] = orig_chd;
        self.edge_orig_par[chd] = orig_par;
        self.edge_time[chd] = merge_stamp;
        self.size[par] += self.size[chd];
        self.unsolved_components -= 1;

        if (par_pin < 0 and chd_pin >= 0) {
            const new_par_val: u1 = @as(u1, @intCast(chd_pin)) ^ bridge_parity;
            self.pin_val[par] = @intCast(new_par_val);
            self.pin_reason[par] = self.pin_reason[chd];
            return .{ .pinned = .{ .root = par, .root_val = new_par_val } };
        }
        if (par_pin >= 0 and chd_pin < 0) {
            return .{ .pinned = .{ .root = par, .root_val = @intCast(par_pin) } };
        }
        return .{ .merged = .{ .new_root = par, .child_root = chd } };
    }

    /// Collect the exact spanning-forest `edge_reason` tags along the unique original-endpoint
    /// path between `u` and `v` (requires `find(u).root == find(v).root`).
    /// Uses timestamped bridge decomposition (exact proof-producing union-find): the latest
    /// merge edge `e* = (c* -> p*)` along the UF tree path between `a` and `b` is a bridge in
    /// the original spanning forest, recursively decomposing `(a, b)` into
    /// `(a, orig_chd[c*])`, `reason(c*)`, `(orig_par[c*], b)` with strictly decreasing edge time.
    pub fn collectTreeReasons(self: *const UndoGroupoidF2, alloc: std.mem.Allocator, u: u32, v: u32, out: *std.ArrayListUnmanaged(u32)) !bool {
        const fu = self.find(u);
        const fv = self.find(v);
        if (fu.root != fv.root) return false;
        if (u == v) return true;

        const Pair = struct { a: u32, b: u32 };
        var stack: std.ArrayListUnmanaged(Pair) = .empty;
        defer stack.deinit(alloc);
        try stack.append(alloc, .{ .a = u, .b = v });

        while (stack.pop()) |pair| {
            if (pair.a == pair.b) continue;
            const fa = self.find(pair.a);
            const fb = self.find(pair.b);
            std.debug.assert(fa.root == fb.root);

            var cur_a = pair.a;
            var cur_b = pair.b;
            var da = fa.depth;
            var db = fb.depth;

            var max_time: u32 = 0;
            var bridge_child: u32 = 0;
            var a_in_bridge_subtree = false;

            while (da > db) : (da -= 1) {
                const t = self.edge_time[cur_a];
                if (t > max_time) {
                    max_time = t;
                    bridge_child = cur_a;
                    a_in_bridge_subtree = true;
                }
                cur_a = self.parent[cur_a];
            }
            while (db > da) : (db -= 1) {
                const t = self.edge_time[cur_b];
                if (t > max_time) {
                    max_time = t;
                    bridge_child = cur_b;
                    a_in_bridge_subtree = false;
                }
                cur_b = self.parent[cur_b];
            }
            while (cur_a != cur_b) {
                const ta = self.edge_time[cur_a];
                if (ta > max_time) {
                    max_time = ta;
                    bridge_child = cur_a;
                    a_in_bridge_subtree = true;
                }
                const tb = self.edge_time[cur_b];
                if (tb > max_time) {
                    max_time = tb;
                    bridge_child = cur_b;
                    a_in_bridge_subtree = false;
                }
                cur_a = self.parent[cur_a];
                cur_b = self.parent[cur_b];
            }
            std.debug.assert(max_time != 0);

            if (self.edge_reason[bridge_child] != NO_REASON) {
                try out.append(alloc, self.edge_reason[bridge_child]);
            }
            const orig_chd = self.edge_orig_chd[bridge_child];
            const orig_par = self.edge_orig_par[bridge_child];
            if (a_in_bridge_subtree) {
                if (orig_par != pair.b) try stack.append(alloc, .{ .a = orig_par, .b = pair.b });
                if (pair.a != orig_chd) try stack.append(alloc, .{ .a = pair.a, .b = orig_chd });
            } else {
                if (orig_chd != pair.b) try stack.append(alloc, .{ .a = orig_chd, .b = pair.b });
                if (pair.a != orig_par) try stack.append(alloc, .{ .a = pair.a, .b = orig_par });
            }
        }
        return true;
    }
};

// =============================================================================
// Unit Tests
// =============================================================================

test "affine_groupoid: AffineGroupoid category laws, holonomy collapse, and OnlineG2Pool" {
    const alloc = std.testing.allocator;
    const mod_n: u128 = 1047379;
    const G = AffineGroupoid(u128);

    const f: G.Morphism = .{ .s = 12345, .t = 67890 };
    const g: G.Morphism = .{ .s = 54321, .t = 98765 };
    const h: G.Morphism = .{ .s = 77777, .t = 11111 };
    const c1 = G.Morphism.compose(G.Morphism.compose(h, g, mod_n), f, mod_n);
    const c2 = G.Morphism.compose(h, G.Morphism.compose(g, f, mod_n), mod_n);
    try std.testing.expectEqual(c1.s, c2.s);
    try std.testing.expectEqual(c1.t, c2.t);
    const finv = f.invert(mod_n).?;
    const id_f = G.Morphism.compose(finv, f, mod_n);
    try std.testing.expectEqual(@as(u128, 1), id_f.s);
    try std.testing.expectEqual(@as(u128, 0), id_f.t);

    var uf = try G.init(alloc, 4, mod_n);
    defer uf.deinit();
    const xs = [4]u128{ 314159, 271828, 141421, 173205 };

    const a2_01 = subMod(u128, addMod(u128, 1000, mulMod(u128, 37, xs[0], mod_n), mod_n), mulMod(u128, 53, xs[1], mod_n), mod_n);
    try std.testing.expect(uf.addLinearCollision(0, 1000, 37, 1, a2_01, 53) == .merged);
    const a2_h = subMod(u128, addMod(u128, 7777, mulMod(u128, 113, xs[0], mod_n), mod_n), mulMod(u128, 919, xs[1], mod_n), mod_n);
    try std.testing.expect(uf.addLinearCollision(0, 7777, 113, 1, a2_h, 919) == .holonomy_collapse);
    try std.testing.expectEqual(xs[0], uf.resolveNode(0).?);
    try std.testing.expectEqual(xs[1], uf.resolveNode(1).?);

    // OnlineG2Pool cycle cascade
    const Pool64 = OnlineG2Pool(u32, u64);
    const r: u64 = 1_000_000_007;
    var pool = Pool64.initKeyed(alloc, r);
    defer pool.deinit();
    var out: std.ArrayList(Pool64.SolvedEntry) = .empty;
    defer out.deinit(alloc);
    const x0: u64 = 111;
    const x1: u64 = 222;
    const x2: u64 = 333;
    try pool.add2UnkRelation(0, 2, 1, 3, r - ((2 * x0 + 3 * x1) % r), &out);
    try pool.add2UnkRelation(1, 5, 2, -7, r - ((5 * x1 + r - ((7 * x2) % r)) % r), &out);
    try pool.add2UnkRelation(2, 1, 0, 1, r - ((x2 + x0) % r), &out);
    try std.testing.expectEqual(@as(?u64, x0), pool.getSolved(0));
    try std.testing.expectEqual(@as(?u64, x1), pool.getSolved(1));
    try std.testing.expectEqual(@as(?u64, x2), pool.getSolved(2));
}

test "affine_groupoid: UndoGroupoidF2 push, union, pin, holonomy conflict, tree reasons, and exact rollback" {
    const alloc = std.testing.allocator;
    var g = try UndoGroupoidF2.init(alloc, 8);
    defer g.deinit();

    // Level 0: x0 ^ x1 = 1 (reason 10), x1 ^ x2 = 0 (reason 11) => x0 ^ x2 = 1
    try std.testing.expect((try g.addXor2(0, 1, 1, 10)) == .merged);
    try std.testing.expect((try g.addXor2(1, 2, 0, 11)) == .merged);
    try std.testing.expectEqual(@as(?u1, 1), g.equivalent(0, 2));
    try std.testing.expectEqual(@as(usize, 6), g.unsolved_components);

    // Level 1: push, merge x2 ^ x3 = 1 (reason 20), check odd-cycle holonomy x0 ^ x3 = 1 (conflicts with 0!)
    try std.testing.expectEqual(@as(usize, 1), try g.pushLevel());
    try std.testing.expect((try g.addXor2(2, 3, 1, 20)) == .merged);
    try std.testing.expectEqual(@as(?u1, 0), g.equivalent(0, 3));

    const conflict = try g.addXor2(0, 3, 1, 99);
    try std.testing.expect(conflict == .holonomy_conflict);
    try std.testing.expectEqual(@as(u1, 0), conflict.holonomy_conflict.expected_parity);
    try std.testing.expectEqual(@as(u1, 1), conflict.holonomy_conflict.observed_parity);

    // Verify exact spanning-tree reason path between 0 and 3 contains {10, 11, 20}
    var reasons: std.ArrayListUnmanaged(u32) = .empty;
    defer reasons.deinit(alloc);
    try std.testing.expect(try g.collectTreeReasons(alloc, 0, 3, &reasons));
    try std.testing.expectEqual(@as(usize, 3), reasons.items.len);
    std.mem.sort(u32, reasons.items, {}, std.sort.asc(u32));
    try std.testing.expectEqualSlices(u32, &.{ 10, 11, 20 }, reasons.items);

    // Level 2: push, pin x3 = 1 (reason 30) => resolves x0=1, x1=0, x2=0, x3=1
    try std.testing.expectEqual(@as(usize, 2), try g.pushLevel());
    try std.testing.expect((try g.pin(3, 1, 30)) == .pinned);
    try std.testing.expectEqual(@as(?u1, 1), g.resolve(0));
    try std.testing.expectEqual(@as(?u1, 0), g.resolve(1));
    try std.testing.expectEqual(@as(?u1, 0), g.resolve(2));
    try std.testing.expectEqual(@as(?u1, 1), g.resolve(3));
    try std.testing.expect((try g.pin(0, 0, 31)) == .pin_conflict);

    // Pop level 2: pin vanishes, x2 ^ x3 = 1 remains!
    g.popLevel();
    try std.testing.expectEqual(@as(usize, 1), g.decisionLevel());
    try std.testing.expectEqual(@as(?u1, null), g.resolve(0));
    try std.testing.expectEqual(@as(?u1, null), g.resolve(3));
    try std.testing.expectEqual(@as(?u1, 0), g.equivalent(0, 3));

    // Pop level 1: x3 is completely detached again; level-0 edges remain intact!
    g.popLevel();
    try std.testing.expectEqual(@as(usize, 0), g.decisionLevel());
    try std.testing.expectEqual(@as(?u1, null), g.equivalent(0, 3));
    try std.testing.expectEqual(@as(?u1, 1), g.equivalent(0, 2));
    try std.testing.expectEqual(@as(usize, 6), g.unsolved_components);

    // Re-branch cleanly with opposite parity x2 ^ x3 = 0 and pin x0 = 0
    try std.testing.expectEqual(@as(usize, 1), try g.pushLevel());
    try std.testing.expect((try g.addXor2(2, 3, 0, 40)) == .merged);
    try std.testing.expect((try g.pin(0, 0, 41)) == .pinned);
    try std.testing.expectEqual(@as(?u1, 0), g.resolve(0));
    try std.testing.expectEqual(@as(?u1, 1), g.resolve(1));
    try std.testing.expectEqual(@as(?u1, 1), g.resolve(2));
    try std.testing.expectEqual(@as(?u1, 1), g.resolve(3));

    g.popToLevel(0);
    try std.testing.expectEqual(@as(?u1, null), g.resolve(0));
    try std.testing.expectEqual(@as(?u1, null), g.equivalent(2, 3));

    // Popping at level 0 must be a no-op and preserve level-0 base facts.
    g.popLevel();
    try std.testing.expectEqual(@as(usize, 0), g.decisionLevel());
    try std.testing.expectEqual(@as(?u1, 1), g.equivalent(0, 2));
}

test "affine_groupoid: composite modulus mod-6 solvability and pinned component merge" {
    const alloc = std.testing.allocator;
    const G = AffineGroupoid(u32);

    // 1) Same-component loop with non-invertible (1 - s) mod 6:
    //    x1 = x0 and x1 = 5*x0 => 4*x0 = 0 mod 6 (solutions x0 = 0, 3) => .degenerate (not obstruction)
    var g = try G.init(alloc, 2, 6);
    defer g.deinit();
    try std.testing.expect(g.addRelation(0, 1, .{ .s = 1, .t = 0 }) == .merged);
    try std.testing.expect(g.addRelation(0, 1, .{ .s = 5, .t = 0 }) == .degenerate);
    //    x1 = 5*x0 + 1 with x1 = x0 => 2*x0 = 1 mod 6 (no solution) => .cocycle_obstruction
    try std.testing.expect(g.addRelation(0, 1, .{ .s = 5, .t = 1 }) == .cocycle_obstruction);

    // 2) 2*x0 + 1*x1 + 1 = 0 mod 6 (solvable: x0=0, x1=5) => .degenerate
    var g2 = try G.init(alloc, 2, 6);
    defer g2.deinit();
    try std.testing.expectEqual(EqOutcome.degenerate, try g2.addLinearEq2Mod(0, 2, 1, 1, 1, null));

    // 3) 2*x0 + 2 = 0 mod 6 (solvable: x0=2, 5) => .degenerate; 2*x0 + 1 = 0 mod 6 => .conflict
    var g3 = try G.init(alloc, 2, 6);
    defer g3.deinit();
    try std.testing.expectEqual(EqOutcome.degenerate, try g3.addLinearEq2Mod(0, 2, 1, 0, 2, null));
    try std.testing.expectEqual(EqOutcome.conflict, try g3.addLinearEq2Mod(0, 2, 1, 0, 1, null));
    try std.testing.expectEqual(EqOutcome.degenerate, try g3.addLinearEq2Mod(0, 0, 1, 2, 4, null));
    try std.testing.expectEqual(EqOutcome.conflict, try g3.addLinearEq2Mod(0, 0, 1, 2, 3, null));
    // Same-node (m1 + m2 = 4 mod 6): 4*x0 + 2 = 0 (solvable) vs 4*x0 + 1 = 0 (conflict)
    try std.testing.expectEqual(EqOutcome.degenerate, try g3.addLinearEq2Mod(0, 2, 0, 2, 2, null));
    try std.testing.expectEqual(EqOutcome.conflict, try g3.addLinearEq2Mod(0, 2, 0, 2, 1, null));
    // Non-invertible m2 with gcd(m1, m2, 6) = 2: 2*x0 + 4*x1 + 2 = 0 (solvable) vs +1 (conflict)
    try std.testing.expectEqual(EqOutcome.degenerate, try g3.addLinearEq2Mod(0, 2, 1, 4, 2, null));
    try std.testing.expectEqual(EqOutcome.conflict, try g3.addLinearEq2Mod(0, 2, 1, 4, 1, null));

    // 4) Consistent invertible relation between two already-pinned components merges them cleanly.
    var g4 = try G.init(alloc, 2, 7);
    defer g4.deinit();
    _ = g4.pinNode(0, 1);
    _ = g4.pinNode(1, 2);
    try std.testing.expect(g4.addRelation(0, 1, .{ .s = 1, .t = 1 }) == .consistent_cycle);
    try std.testing.expectEqual(g4.find(0).root, g4.find(1).root);
    try std.testing.expectEqual(@as(usize, 2), g4.componentSize(0));
    try std.testing.expectEqual(@as(?u32, 1), g4.resolveNode(0));
    try std.testing.expectEqual(@as(?u32, 2), g4.resolveNode(1));
    try std.testing.expectEqual(@as(usize, 0), g4.unsolved_components);
}

test "affine_groupoid: OnlineG2Pool direct addRelation preserves complete member tracking" {
    const alloc = std.testing.allocator;
    const Pool = OnlineG2Pool(u32, u64);

    // 1) Direct addRelation merge followed by onIdealKnown emits every merged key.
    var pool = Pool.initKeyed(alloc, 101);
    defer pool.deinit();
    const n0 = try pool.internKey(10);
    const n1 = try pool.internKey(20);
    const n2 = try pool.internKey(30);
    try std.testing.expect(pool.addRelation(n0, n1, .{ .s = 2, .t = 3 }) == .merged);
    try std.testing.expect(pool.addRelation(n1, n2, .{ .s = 1, .t = 7 }) == .merged);

    var solved: std.ArrayList(Pool.SolvedEntry) = .empty;
    defer solved.deinit(alloc);
    try pool.onIdealKnown(10, 5, &solved);
    try std.testing.expectEqual(@as(usize, 3), solved.items.len);
    std.mem.sort(Pool.SolvedEntry, solved.items, {}, struct {
        fn lt(_: void, a: Pool.SolvedEntry, b: Pool.SolvedEntry) bool {
            return a.key < b.key;
        }
    }.lt);
    try std.testing.expectEqual(@as(u32, 10), solved.items[0].key);
    try std.testing.expectEqual(@as(u64, 5), solved.items[0].val);
    try std.testing.expectEqual(@as(u32, 20), solved.items[1].key);
    try std.testing.expectEqual(@as(u64, 13), solved.items[1].val);
    try std.testing.expectEqual(@as(u32, 30), solved.items[2].key);
    try std.testing.expectEqual(@as(u64, 20), solved.items[2].val);

    // 2) Direct pinned-consistent merge keeps member lists intact; attaching an unpinned
    //    component via addLinearEq2Mod emits ONLY the newly solved component's members.
    const n3 = try pool.internKey(40);
    const n4 = try pool.internKey(50);
    try std.testing.expect(pool.addRelation(n3, n4, .{ .s = 1, .t = 1 }) == .merged);
    solved.clearRetainingCapacity();
    try pool.onIdealKnown(40, 30, &solved);
    try std.testing.expectEqual(@as(usize, 2), solved.items.len);

    // Merge already-pinned components {10,20,30} and {40,50}: x_40 = 30 = x_30 + 10.
    try std.testing.expect(pool.addRelation(n2, n3, .{ .s = 1, .t = 10 }) == .consistent_cycle);
    try std.testing.expectEqual(pool.find(n0).root, pool.find(n4).root);
    try std.testing.expectEqual(@as(usize, 5), pool.componentSize(n0));

    // Unpinned component {60, 70} merged into pinned 5-node component emits only {60, 70}.
    const n5 = try pool.internKey(60);
    const n6 = try pool.internKey(70);
    try std.testing.expect(pool.addRelation(n5, n6, .{ .s = 3, .t = 1 }) == .merged);
    solved.clearRetainingCapacity();
    // x_60 - x_50 = 0 mod 101 => x_60 = 31, x_70 = 94
    try std.testing.expectEqual(EqOutcome.solved, try pool.addLinearEq2Mod(60, 1, 50, 100, 0, &solved));
    try std.testing.expectEqual(@as(usize, 2), solved.items.len);
    std.mem.sort(Pool.SolvedEntry, solved.items, {}, struct {
        fn lt(_: void, a: Pool.SolvedEntry, b: Pool.SolvedEntry) bool {
            return a.key < b.key;
        }
    }.lt);
    try std.testing.expectEqual(@as(u32, 60), solved.items[0].key);
    try std.testing.expectEqual(@as(u64, 31), solved.items[0].val);
    try std.testing.expectEqual(@as(u32, 70), solved.items[1].key);
    try std.testing.expectEqual(@as(u64, 94), solved.items[1].val);
    try std.testing.expectEqual(@as(usize, 7), pool.componentSize(n0));
}
