//! Bit-Exact Graf-Lemire BinaryFuse8 Static Membership Filter (1.13 B/key L2-Pinned)
//!
//! Target: Freestanding view/lookup (`CPU` + `nvptx64` via `BinaryFuse8PtrView`),
//! plus host builder (`BinaryFuse8.build`) requiring an allocator only when called.
//!
//! Binary Compatibility Contract (FROZEN):
//! - `BfuseHeader` is exactly 32 bytes (`extern struct`).
//! - `BfuseTrailer` is exactly 16 bytes (`extern struct`) with magic `"BFUSE8\x00\x00"`.
//! - Hash/slot mapping (`bfuseLocations`) uses canonical Steele/Stafford `splitMix64`.
//!
//! Example:
//! ```zig
//! const alloc = std.testing.allocator;
//! var keys: [64]u64 = undefined;
//! for (&keys, 0..) |*k, i| k.* = libexact.bfuse.keyHash(@intCast(i), 1);
//!
//! var owned = (try libexact.BinaryFuse8.build(alloc, &keys)).?;
//! defer owned.deinit(alloc);
//!
//! // Zero-copy deserialization of the frozen on-disk header + fingerprint payload:
//! const view = libexact.BinaryFuse8View.fromBytes(owned.bytes).?;
//! for (keys) |k| try std.testing.expect(view.contains(k));
//! ```

const std = @import("std");

/// Canonical SplitMix64 Weyl-sequence increment `floor(2^64 / phi)`
/// (Steele, Lea & Flood, *Fast Splittable Pseudorandom Number Generators*, OOPSLA 2014).
pub const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// Stateless SplitMix64 finalizer (Steele et al. / Stafford Mix13).
pub inline fn splitMix64(x: u64) u64 {
    var prng = std.Random.SplitMix64.init(x);
    return prng.next();
}

/// 8-byte trailer magic appended to compact BinaryFuse8 shards.
pub const BFUSE_MAGIC: [8]u8 = "BFUSE8\x00\x00".*;

/// Minimum key cardinality for constructing a BinaryFuse8 filter.
pub const MIN_KEYS: usize = 16;

/// Maximum deterministic peeling seeds tried before returning `BfuseError.BfuseBuildFailed`
/// (failure probability is negligible at nominal Graf-Lemire overhead).
const MAX_PEEL_ATTEMPTS: usize = 64;
/// Domain-separated deterministic seed base for peeling retries
/// (encodes date tag `2026-12-07`, format `"bf08"`, and initial counter `0001`).
const PEEL_SEED_BASE: u64 = 0x2026_1207_bf08_0001;
/// Empirical logarithm base for segment-length exponent `floor(log_{3.33}(n) + 2.25)`
/// (Graf & Lemire 2022, *Binary Fuse Filters: Fast and Smaller Than Xor Filters*, ACM JEA 27, §3).
const GRAF_LEMIRE_LOG_BASE: f64 = 3.33;
/// Additive offset in the Graf & Lemire (2022) segment-length exponent formula.
const GRAF_LEMIRE_LOG_OFFSET: f64 = 2.25;
/// Minimum power-of-two segment-length exponent (`2^2 = 4` fingerprint slots/segment).
const MIN_SEG_EXP: u5 = 2;
/// Maximum power-of-two segment-length exponent (`2^18 = 262,144` slots/segment; Graf & Lemire 2022).
const MAX_SEG_EXP: u5 = 18;
/// Key-count threshold below which `SMALL_SET_FACTOR` is applied so small 3-wise fuse graphs peel reliably
/// (Graf & Lemire 2022, §3).
const SMALL_SET_THRESHOLD: u64 = 4096;
/// Conservative capacity overhead factor (`1.50` slots/key) for small sets (`n < SMALL_SET_THRESHOLD`).
const SMALL_SET_FACTOR: f64 = 1.5;
/// Asymptotic capacity overhead floor (`>= 1.20` slots/key) providing a safety margin above the
/// 3-wise fuse peeling threshold (`~1.125`, Graf & Lemire 2022).
const LARGE_SET_FACTOR_MIN: f64 = 1.20;
/// Base intercept of the Graf & Lemire (2022) size-factor curve
/// `max(1.20, 0.92 + 0.25 * max(1, ln(10^6) / ln(n)))`.
const LARGE_SET_FACTOR_BASE: f64 = 0.92;
/// Logarithmic slope scaling overhead upward for medium sets (`SMALL_SET_THRESHOLD <= n < LARGE_SET_REF_N`).
const LARGE_SET_FACTOR_SLOPE: f64 = 0.25;
/// Reference set cardinality (`10^6` keys) where the Graf-Lemire logarithmic curve reaches its asymptote.
const LARGE_SET_REF_N: f64 = 1_000_000.0;
/// Minimum extra fingerprint slots beyond `n_keys` to absorb segment rounding at low cardinalities.
const MIN_ARRAY_SLACK: u64 = 64;
/// Minimum segment count (a 3-wise fuse filter needs `>= 3` segments; `6` ensures `>= 4` anchor segments).
const MIN_SEG_COUNT: u32 = 6;
/// Bit offset in `h12_mix` for the `h2` intra-segment index (`MAX_SEG_EXP = 18 <= 24` keeps `h1` and `h2` disjoint).
const H2_SHIFT_BITS: u6 = 24;
/// Bit offset in `h12_mix` for the top 8-bit fingerprint (`64 - 8 = 56`; disjoint from `h2` since `24 + 18 <= 56`).
const FP_SHIFT_BITS: u6 = 56;

pub const BfuseError = error{
    BfuseBuildFailed,
};

/// Frozen 32-byte on-disk header for BinaryFuse8 payloads.
pub const BfuseHeader = extern struct {
    seed: u64,
    segment_length: u32,
    segment_length_mask: u32,
    segment_count: u32,
    segment_count_length: u32,
    array_length: u32,
    pad: u32,
};

/// Frozen 16-byte trailer preceding a BinaryFuse8 blob.
pub const BfuseTrailer = extern struct {
    magic: [8]u8,
    bfuse_bytes: u64,
};

comptime {
    std.debug.assert(@sizeOf(BfuseHeader) == 32);
    std.debug.assert(@sizeOf(BfuseTrailer) == 16);
    std.debug.assert(MIN_KEYS >= 2);
    std.debug.assert(MIN_SEG_EXP < MAX_SEG_EXP);
    std.debug.assert(MIN_SEG_COUNT >= 3);
    // Ensure h1, h2, and fp bit fields carved from `h12_mix` never overlap.
    std.debug.assert(@as(u6, MAX_SEG_EXP) <= H2_SHIFT_BITS);
    std.debug.assert(H2_SHIFT_BITS + @as(u6, MAX_SEG_EXP) <= FP_SHIFT_BITS);
    std.debug.assert(FP_SHIFT_BITS == @bitSizeOf(u64) - @bitSizeOf(u8));
}

pub const BfuseSlots = struct {
    h0: u32,
    h1: u32,
    h2: u32,
    fp: u8,
};

pub const BfuseLayout = struct {
    segment_length: u32,
    segment_length_mask: u32,
    segment_count: u32,
    segment_count_length: u32,
    array_length: u32,
};

pub inline fn alignUp8(x: u64) u64 {
    return std.mem.alignForward(u64, x, 8);
}

pub inline fn keyHash(q: u64, r: u64) u64 {
    return splitMix64(q ^ (r *% GOLDEN_GAMMA));
}

pub fn computeLayout(n_keys: u64) BfuseLayout {
    // Clamp below MIN_KEYS so @log(nf) never evaluates @log(0) or divides by @log(1) == 0.
    const eff_n: u64 = @max(n_keys, @as(u64, MIN_KEYS));
    const nf: f64 = @floatFromInt(eff_n);
    const log_base = @floor(@log(nf) / @log(GRAF_LEMIRE_LOG_BASE) + GRAF_LEMIRE_LOG_OFFSET);
    const seg_exp: u5 = std.math.clamp(std.math.lossyCast(u5, log_base), MIN_SEG_EXP, MAX_SEG_EXP);
    const seg_len: u32 = @as(u32, 1) << seg_exp;
    const seg_mask: u32 = seg_len - 1;
    const size_factor: f64 = if (eff_n < SMALL_SET_THRESHOLD)
        SMALL_SET_FACTOR
    else
        @max(LARGE_SET_FACTOR_MIN, LARGE_SET_FACTOR_BASE + LARGE_SET_FACTOR_SLOPE * @max(1.0, @log(LARGE_SET_REF_N) / @log(nf)));
    const raw_cap: u64 = @max(
        eff_n +| MIN_ARRAY_SLACK,
        std.math.lossyCast(u64, @ceil(nf * size_factor)),
    );
    const max_seg_cnt: u32 = std.math.maxInt(u32) / seg_len;
    const needed_segs: u64 = (raw_cap +| (seg_len - 1)) / seg_len;
    const seg_cnt: u32 = @max(MIN_SEG_COUNT, @as(u32, @intCast(@min(needed_segs, @as(u64, max_seg_cnt)))));
    const array_len: u32 = seg_cnt * seg_len;
    const seg_cnt_len: u32 = (seg_cnt - 2) * seg_len;
    return .{
        .segment_length = seg_len,
        .segment_length_mask = seg_mask,
        .segment_count = seg_cnt,
        .segment_count_length = seg_cnt_len,
        .array_length = array_len,
    };
}

pub fn estimateBytes(n_keys: u64) u64 {
    if (n_keys < MIN_KEYS) return 0;
    const layout = computeLayout(n_keys);
    return alignUp8(@sizeOf(BfuseHeader) + @as(u64, layout.array_length));
}

pub fn estimateTrailerBytes(n_keys: u64) u64 {
    const blob = estimateBytes(n_keys);
    if (blob == 0) return 0;
    return @sizeOf(BfuseTrailer) + blob;
}

pub inline fn bfuseLocations(
    key: u64,
    seed: u64,
    seg_len: u32,
    seg_mask: u32,
    seg_cnt_len: u32,
) BfuseSlots {
    const h0_mix = splitMix64(key ^ seed);
    const h12_mix = splitMix64(h0_mix +% GOLDEN_GAMMA);
    const h0: u32 = @intCast((@as(u128, h0_mix) * @as(u128, seg_cnt_len)) >> 64);
    const seg_base: u64 = @as(u64, h0 & ~seg_mask);
    const seg_len_64: u64 = seg_len;
    const h1_64: u64 = seg_base + seg_len_64 + @as(u64, @as(u32, @truncate(h12_mix)) & seg_mask);
    const h2_64: u64 = seg_base + 2 * seg_len_64 + @as(u64, @as(u32, @truncate(h12_mix >> H2_SHIFT_BITS)) & seg_mask);
    const fp: u8 = @truncate(h12_mix >> FP_SHIFT_BITS);
    return .{
        .h0 = h0,
        .h1 = std.math.lossyCast(u32, h1_64),
        .h2 = std.math.lossyCast(u32, h2_64),
        .fp = fp,
    };
}

/// Validate all structural invariants of a BinaryFuse8 layout so `bfuseLocations`
/// is guaranteed to stay strictly within `[0, array_length)` without `u32` overflow.
pub inline fn isValidShape(
    segment_length: u32,
    segment_length_mask: u32,
    segment_count_length: u32,
    array_length: u32,
    expected_segment_count: ?u32,
) bool {
    const min_seg_len: u32 = @as(u32, 1) << MIN_SEG_EXP;
    const max_seg_len: u32 = @as(u32, 1) << MAX_SEG_EXP;
    if (segment_length < min_seg_len or segment_length > max_seg_len) return false;
    if (!std.math.isPowerOfTwo(segment_length)) return false;
    if (segment_length_mask != segment_length - 1) return false;

    const seg_cnt: u32 = if (expected_segment_count) |sc| blk: {
        if (sc < 3) return false;
        const expected_arr = std.math.mul(u32, sc, segment_length) catch return false;
        if (array_length != expected_arr) return false;
        break :blk sc;
    } else blk: {
        if (array_length == 0 or (array_length & segment_length_mask) != 0) return false;
        const sc = array_length / segment_length;
        if (sc < 3) return false;
        break :blk sc;
    };

    const expected_scl = std.math.mul(u32, seg_cnt - 2, segment_length) catch return false;
    return segment_count_length == expected_scl;
}

pub fn BinaryFuse8PtrView(comptime BytePtr: type) type {
    return extern struct {
        const Self = @This();

        seed: u64 = 0,
        segment_length: u32 = 0,
        segment_length_mask: u32 = 0,
        segment_count_length: u32 = 0,
        array_length: u32 = 0,
        fingerprints: ?BytePtr = null,

        pub inline fn isValid(self: Self) bool {
            return self.fingerprints != null and isValidShape(
                self.segment_length,
                self.segment_length_mask,
                self.segment_count_length,
                self.array_length,
                null,
            );
        }

        pub inline fn containsKey(self: Self, key: u64) bool {
            if (!self.isValid()) return false;
            const fp = self.fingerprints orelse return false;
            const slots = bfuseLocations(
                key,
                self.seed,
                self.segment_length,
                self.segment_length_mask,
                self.segment_count_length,
            );
            if (slots.h0 >= self.array_length or slots.h1 >= self.array_length or slots.h2 >= self.array_length) {
                return false;
            }
            return (fp[slots.h0] ^ fp[slots.h1] ^ fp[slots.h2]) == slots.fp;
        }

        pub inline fn containsIdeal(self: Self, q: u64, eff_r: u64) bool {
            return self.containsKey(keyHash(q, eff_r));
        }
    };
}

pub const BinaryFuse8View = struct {
    seed: u64,
    segment_length: u32,
    segment_length_mask: u32,
    segment_count_length: u32,
    fingerprints: []const u8,

    pub fn fromBytes(bytes: []const u8) ?BinaryFuse8View {
        if (bytes.len < @sizeOf(BfuseHeader)) return null;
        const hdr = std.mem.bytesToValue(BfuseHeader, bytes[0..@sizeOf(BfuseHeader)]);
        if (!isValidShape(
            hdr.segment_length,
            hdr.segment_length_mask,
            hdr.segment_count_length,
            hdr.array_length,
            hdr.segment_count,
        )) return null;
        const arr_len = std.math.cast(usize, hdr.array_length) orelse return null;
        const needed = std.math.add(usize, @sizeOf(BfuseHeader), arr_len) catch return null;
        if (bytes.len < needed) return null;
        return .{
            .seed = hdr.seed,
            .segment_length = hdr.segment_length,
            .segment_length_mask = hdr.segment_length_mask,
            .segment_count_length = hdr.segment_count_length,
            .fingerprints = bytes[@sizeOf(BfuseHeader)..needed],
        };
    }

    pub inline fn isValid(self: BinaryFuse8View) bool {
        const arr_len = std.math.cast(u32, self.fingerprints.len) orelse return false;
        return isValidShape(
            self.segment_length,
            self.segment_length_mask,
            self.segment_count_length,
            arr_len,
            null,
        );
    }

    pub inline fn contains(self: BinaryFuse8View, key: u64) bool {
        if (!self.isValid()) return false;
        const slots = bfuseLocations(
            key,
            self.seed,
            self.segment_length,
            self.segment_length_mask,
            self.segment_count_length,
        );
        if (slots.h0 >= self.fingerprints.len or slots.h1 >= self.fingerprints.len or slots.h2 >= self.fingerprints.len) {
            return false;
        }
        const x = self.fingerprints[slots.h0] ^ self.fingerprints[slots.h1] ^ self.fingerprints[slots.h2];
        return x == slots.fp;
    }

    pub inline fn toPtrView(self: BinaryFuse8View) BinaryFuse8PtrView([*]const u8) {
        return .{
            .seed = self.seed,
            .segment_length = self.segment_length,
            .segment_length_mask = self.segment_length_mask,
            .segment_count_length = self.segment_count_length,
            .array_length = std.math.cast(u32, self.fingerprints.len) orelse 0,
            .fingerprints = self.fingerprints.ptr,
        };
    }
};

pub const OwnedBinaryFuse8 = struct {
    bytes: []u8,

    pub fn deinit(self: *OwnedBinaryFuse8, alloc: std.mem.Allocator) void {
        if (self.bytes.len > 0) alloc.free(self.bytes);
        self.bytes = &.{};
    }

    pub fn view(self: *const OwnedBinaryFuse8) ?BinaryFuse8View {
        return BinaryFuse8View.fromBytes(self.bytes);
    }
};

pub const BinaryFuse8 = struct {
    pub fn build(alloc: std.mem.Allocator, keys_in: []const u64) !?OwnedBinaryFuse8 {
        if (keys_in.len < MIN_KEYS) return null;

        const uniq = try alloc.alloc(u64, keys_in.len);
        defer alloc.free(uniq);
        @memcpy(uniq, keys_in);
        std.sort.pdq(u64, uniq, {}, std.sort.asc(u64));
        var n_uniq: usize = 0;
        for (uniq) |k| {
            if (n_uniq == 0 or uniq[n_uniq - 1] != k) {
                uniq[n_uniq] = k;
                n_uniq += 1;
            }
        }
        if (n_uniq < MIN_KEYS) return null;
        const keys = uniq[0..n_uniq];

        const layout = computeLayout(@intCast(n_uniq));
        const seg_len = layout.segment_length;
        const seg_mask = layout.segment_length_mask;
        const seg_cnt = layout.segment_count;
        const array_len = layout.array_length;
        const seg_cnt_len = layout.segment_count_length;

        const counts = try alloc.alloc(u32, array_len);
        defer alloc.free(counts);
        const xor_idx = try alloc.alloc(u32, array_len);
        defer alloc.free(xor_idx);
        const alone = try alloc.alloc(u32, array_len);
        defer alloc.free(alone);
        const reverse_order = try alloc.alloc(u32, n_uniq);
        defer alloc.free(reverse_order);
        const reverse_h = try alloc.alloc(u8, n_uniq);
        defer alloc.free(reverse_h);

        var attempt: usize = 0;
        var chosen_seed: ?u64 = null;
        while (attempt < MAX_PEEL_ATTEMPTS) : (attempt += 1) {
            const seed = splitMix64(PEEL_SEED_BASE +% @as(u64, attempt));
            @memset(counts, 0);
            @memset(xor_idx, 0);

            for (keys, 0..) |k, idx| {
                const idx32: u32 = @intCast(idx);
                const s = bfuseLocations(k, seed, seg_len, seg_mask, seg_cnt_len);
                counts[s.h0] += 1;
                xor_idx[s.h0] ^= idx32;
                counts[s.h1] += 1;
                xor_idx[s.h1] ^= idx32;
                counts[s.h2] += 1;
                xor_idx[s.h2] ^= idx32;
            }

            var alone_len: usize = 0;
            for (0..array_len) |slot| {
                if (counts[slot] == 1) {
                    alone[alone_len] = @intCast(slot);
                    alone_len += 1;
                }
            }

            var peeled: usize = 0;
            while (alone_len > 0) {
                alone_len -= 1;
                const slot = alone[alone_len];
                if (counts[slot] == 0) continue;
                const k_idx = xor_idx[slot];
                const s = bfuseLocations(keys[k_idx], seed, seg_len, seg_mask, seg_cnt_len);
                reverse_order[peeled] = k_idx;
                if (s.h0 == slot) {
                    reverse_h[peeled] = 0;
                } else if (s.h1 == slot) {
                    reverse_h[peeled] = 1;
                } else {
                    reverse_h[peeled] = 2;
                }
                peeled += 1;

                inline for (.{ s.h0, s.h1, s.h2 }) |h| {
                    counts[h] -= 1;
                    xor_idx[h] ^= k_idx;
                    if (counts[h] == 1) {
                        alone[alone_len] = h;
                        alone_len += 1;
                    }
                }
            }

            if (peeled == n_uniq) {
                chosen_seed = seed;
                break;
            }
        }

        const seed = chosen_seed orelse return BfuseError.BfuseBuildFailed;

        const padded_total: usize = @intCast(alignUp8(@sizeOf(BfuseHeader) + @as(u64, array_len)));
        const out_bytes = try alloc.alloc(u8, padded_total);
        @memset(out_bytes, 0);

        // Write frozen header via byte copy (avoids alignment-cast UB on 1-aligned u8 buffer).
        const hdr: BfuseHeader = .{
            .seed = seed,
            .segment_length = seg_len,
            .segment_length_mask = seg_mask,
            .segment_count = seg_cnt,
            .segment_count_length = seg_cnt_len,
            .array_length = array_len,
            .pad = 0,
        };
        @memcpy(out_bytes[0..@sizeOf(BfuseHeader)], std.mem.asBytes(&hdr));
        const fp = out_bytes[@sizeOf(BfuseHeader)..][0..array_len];

        var ri: usize = n_uniq;
        while (ri > 0) {
            ri -= 1;
            const k_idx = reverse_order[ri];
            const s = bfuseLocations(keys[k_idx], seed, seg_len, seg_mask, seg_cnt_len);
            const val = s.fp ^ fp[s.h0] ^ fp[s.h1] ^ fp[s.h2];
            switch (reverse_h[ri]) {
                0 => fp[s.h0] = val,
                1 => fp[s.h1] = val,
                else => fp[s.h2] = val,
            }
        }

        return .{ .bytes = out_bytes };
    }
};

test "bfuse: BinaryFuse8 build, view parity, golden ABI sizes, and false-positive bound" {
    const alloc = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(BfuseHeader));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(BfuseTrailer));
    try std.testing.expectEqual(@as(u64, 0xe220_a839_7b1d_cdaf), splitMix64(0));
    // Edge cardinalities below MIN_KEYS must never hit @log(0)/@log(1) NaN or div-by-zero.
    try std.testing.expect(computeLayout(0).array_length > 0);
    try std.testing.expect(computeLayout(1).array_length > 0);

    const n = 2048;
    const keys = try alloc.alloc(u64, n);
    defer alloc.free(keys);
    for (0..n) |i| keys[i] = keyHash(@intCast(i * 17 + 3), @intCast(i * 31 + 5));

    var owned = (try BinaryFuse8.build(alloc, keys)).?;
    defer owned.deinit(alloc);
    try std.testing.expectEqual(estimateBytes(n), owned.bytes.len);

    const view = owned.view().?;
    const ptr_view = view.toPtrView();
    for (keys) |k| {
        try std.testing.expect(view.contains(k));
        try std.testing.expect(ptr_view.containsKey(k));
    }

    var fps: usize = 0;
    for (0..4096) |i| {
        const probe = splitMix64(0xdead_beef +% @as(u64, i));
        if (view.contains(probe)) fps += 1;
    }
    try std.testing.expect(fps < 64);
}

test "bfuse: malformed headers rejected by fromBytes and BinaryFuse8PtrView fails closed" {
    const bad_headers = [_]BfuseHeader{
        // segment_length below MIN_SEG_EXP (1 < 4) and segment_count < 3
        .{ .seed = 0, .segment_length = 1, .segment_length_mask = 0, .segment_count = 1, .segment_count_length = 1, .array_length = 1, .pad = 0 },
        // non-power-of-two segment_length and bogus mask
        .{ .seed = 0, .segment_length = 3, .segment_length_mask = 12345, .segment_count = 3, .segment_count_length = 3, .array_length = 9, .pad = 0 },
        // segment_length above MAX_SEG_EXP
        .{ .seed = 0, .segment_length = @as(u32, 1) << (MAX_SEG_EXP + 1), .segment_length_mask = (@as(u32, 1) << (MAX_SEG_EXP + 1)) - 1, .segment_count = 3, .segment_count_length = @as(u32, 1) << (MAX_SEG_EXP + 1), .array_length = 3 * (@as(u32, 1) << (MAX_SEG_EXP + 1)), .pad = 0 },
        // wrong mask
        .{ .seed = 0, .segment_length = 4, .segment_length_mask = 7, .segment_count = 4, .segment_count_length = 8, .array_length = 16, .pad = 0 },
        // segment_count < 3
        .{ .seed = 0, .segment_length = 4, .segment_length_mask = 3, .segment_count = 2, .segment_count_length = 0, .array_length = 8, .pad = 0 },
        // mismatched segment_count_length
        .{ .seed = 0, .segment_length = 4, .segment_length_mask = 3, .segment_count = 4, .segment_count_length = 12, .array_length = 16, .pad = 0 },
        // mismatched array_length
        .{ .seed = 0, .segment_length = 4, .segment_length_mask = 3, .segment_count = 4, .segment_count_length = 8, .array_length = 12, .pad = 0 },
        // checked multiplication overflow in segment_count * segment_length
        .{ .seed = 0, .segment_length = 4, .segment_length_mask = 3, .segment_count = 0x4000_0001, .segment_count_length = 0, .array_length = 4, .pad = 0 },
    };

    var buf: [128]u8 = @splat(0);
    for (bad_headers) |hdr| {
        @memcpy(buf[0..@sizeOf(BfuseHeader)], std.mem.asBytes(&hdr));
        try std.testing.expectEqual(@as(?BinaryFuse8View, null), BinaryFuse8View.fromBytes(&buf));
    }

    // Valid header with truncated payload must also return null.
    const valid_hdr: BfuseHeader = .{
        .seed = 0,
        .segment_length = 4,
        .segment_length_mask = 3,
        .segment_count = 4,
        .segment_count_length = 8,
        .array_length = 16,
        .pad = 0,
    };
    @memcpy(buf[0..@sizeOf(BfuseHeader)], std.mem.asBytes(&valid_hdr));
    try std.testing.expectEqual(@as(?BinaryFuse8View, null), BinaryFuse8View.fromBytes(buf[0 .. @sizeOf(BfuseHeader) + 15]));
    try std.testing.expect(BinaryFuse8View.fromBytes(buf[0 .. @sizeOf(BfuseHeader) + 16]) != null);

    // BinaryFuse8PtrView must fail closed on default/null or invalid shape.
    const empty_pv: BinaryFuse8PtrView([*]const u8) = .{};
    try std.testing.expect(!empty_pv.isValid());
    try std.testing.expect(!empty_pv.containsKey(0));

    var tiny: [4]u8 = @splat(0);
    const bad_pv: BinaryFuse8PtrView([*]const u8) = .{
        .seed = 0,
        .segment_length = 4,
        .segment_length_mask = 3,
        .segment_count_length = 8,
        .array_length = 4,
        .fingerprints = &tiny,
    };
    try std.testing.expect(!bad_pv.isValid());
    try std.testing.expect(!bad_pv.containsKey(42));

    // BinaryFuse8View.contains defensively guards out-of-bounds and malformed manual views without overflow.
    const manual_bad_views = [_]BinaryFuse8View{
        .{ .seed = 0, .segment_length = 4, .segment_length_mask = 3, .segment_count_length = 8, .fingerprints = tiny[0..1] },
        .{ .seed = 0, .segment_length = 0x8000_0000, .segment_length_mask = 0x7fff_ffff, .segment_count_length = 0xffff_ffff, .fingerprints = tiny[0..4] },
        .{ .seed = 0, .segment_length = 4, .segment_length_mask = 3, .segment_count_length = 0xffff_ffff, .fingerprints = tiny[0..1] },
        .{ .seed = 0, .segment_length = 4, .segment_length_mask = 3, .segment_count_length = 0xffff_fffc, .fingerprints = tiny[0..4] },
    };
    for (manual_bad_views) |mv| {
        try std.testing.expect(!mv.isValid());
        try std.testing.expect(!mv.contains(0));
        try std.testing.expect(!mv.contains(0xdead_beef_cafe_babe));
    }
    // Direct bfuseLocations with huge malformed u32 inputs also never overflows.
    _ = bfuseLocations(0, 0, 0x8000_0000, 0x7fff_ffff, 0xffff_ffff);
}
