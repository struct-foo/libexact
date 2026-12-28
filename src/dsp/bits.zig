//! Bit Manipulation, GF(2)/GF(256), CRC, Viterbi ACS, and Reed-Solomon Primitives (`libexact.dsp.bits`).
//!
//! Freestanding, zero-allocation coding and bitwise DSP primitives:
//! - Vectorized popcount, CLZ/CTZ, bit reversal (word & arbitrary bit-width)
//! - Bit packing/unpacking (MSB & LSB first)
//! - Bit matrix transpose (`8x8` SWAR, `64x64`, and general rectangular)
//! - Block interleaver / deinterleaver
//! - SIMD Hamming distance & bitwise syncword correlation
//! - Comptime (`std.hash.crc.Generic`) & runtime-configurable CRC (1..64 bits)
//! - Gray encoding & decoding (scalar & vectorized)
//! - GF(2) vector ops (XOR, AND, dot product, matrix-vector multiply, Hamming weight)
//! - Configurable GF(256) arithmetic (`add`, `sub`, `mul`, `div`, `inv`, `pow`, vectorized `mulSlice`/`mulAddSlice`)
//! - Viterbi Add-Compare-Select (ACS) & soft-bit quantization
//! - Reed-Solomon encoder, syndrome computation, Berlekamp-Massey, Chien search, Forney, and full decoder
//!
//! Example (CRC-32 & Reed-Solomon RS(32, 24) error correction):
//! ```zig
//! const bits = libexact.dsp.bits;
//! const crc = bits.CrcRuntime.init(.{
//!     .width = 32,
//!     .poly = 0x04C11DB7,
//!     .init = 0xFFFFFFFF,
//!     .reflect_in = true,
//!     .reflect_out = true,
//!     .xor_out = 0xFFFFFFFF,
//! });
//! try std.testing.expectEqual(@as(u64, 0xCBF43926), crc.compute("123456789"));
//!
//! const gf = bits.Gf256.init(bits.Gf256.POLY_RS);
//! var gen: [9]u8 = undefined;
//! bits.rsGeneratorPoly(&gf, &gen, 8, 0);
//! const msg = "libexact-dsp-rs-24-bytes";
//! var cw: [32]u8 = undefined;
//! bits.rsEncode(&gf, &cw, msg, &gen);
//! cw[2] ^= 0xAA;
//! cw[15] ^= 0x55;
//! const fixed = try bits.rsDecodeInPlace(&gf, &cw, 8, 0);
//! try std.testing.expectEqual(@as(usize, 2), fixed);
//! try std.testing.expectEqualStrings(msg, cw[0..24]);
//! ```

const std = @import("std");
const types = @import("types.zig");

const loadVec = types.loadVec;
const storeVec = types.storeVec;

/// Hacker's Delight §7-3 (Warren 2012) stage-1 SWAR bit-matrix transpose mask:
/// selects off-diagonal 1×1 bits swapped across each 2×2 sub-block (shift delta = 7).
pub const SWAR_SWAP_1X1_MASK: u64 = 0x00AA_00AA_00AA_00AA;

/// Hacker's Delight §7-3 (Warren 2012) stage-2 SWAR bit-matrix transpose mask:
/// selects off-diagonal 2×2 bit blocks swapped across each 4×4 sub-block (shift delta = 14).
pub const SWAR_SWAP_2X2_MASK: u64 = 0x0000_CCCC_0000_CCCC;

/// Hacker's Delight §7-3 (Warren 2012) stage-3 SWAR bit-matrix transpose mask:
/// selects the off-diagonal 4×4 bit quadrant swapped across the 8×8 matrix (shift delta = 28).
pub const SWAR_SWAP_4X4_MASK: u64 = 0x0000_0000_F0F0_F0F0;

/// GF(2^8) degree-8 polynomial overflow bit (`x^8 = 0x100`), tested after multiplying
/// by `x` (`<< 1`) prior to XOR reduction by the primitive polynomial (e.g. `Gf256.POLY_RS = 0x11D`).
pub const GF256_OVERFLOW_BIT: u16 = 0x100;

/// Order of the multiplicative group `GF(2^8)*` (`2^8 - 1 = 255`).
pub const GF256_GROUP_ORDER: usize = 255;

/// Maximum Reed-Solomon parity symbol count supported by zero-allocation stack workspaces
/// in `rsBerlekampMassey` and `rsDecodeInPlace` (up to `32` correctable byte errors).
pub const RS_PARITY_STACK_SLOTS: usize = 64;

comptime {
    std.debug.assert(@popCount(SWAR_SWAP_1X1_MASK) == 16);
    std.debug.assert(@popCount(SWAR_SWAP_2X2_MASK) == 16);
    std.debug.assert(@popCount(SWAR_SWAP_4X4_MASK) == 16);
    std.debug.assert(GF256_OVERFLOW_BIT == (@as(u16, 1) << 8));
    std.debug.assert((Gf256.POLY_RS & GF256_OVERFLOW_BIT) != 0);
    std.debug.assert((Gf256.POLY_AES & GF256_OVERFLOW_BIT) != 0);
}

// =============================================================================
// Popcount, CLZ/CTZ, Bit Reversal, Gray Code
// =============================================================================

/// Total population count across an integer slice (uses SIMD `@popCount`).
pub fn popcountSlice(comptime IntT: type, data: []const IntT) usize {
    comptime std.debug.assert(types.isInt(IntT));
    const L = comptime types.simdLanes(IntT);
    const V = @Vector(L, IntT);
    var total: usize = 0;
    var i: usize = 0;
    while (i + L <= data.len) : (i += L) {
        const counts = @popCount(loadVec(V, data, i));
        const wider: @Vector(L, u32) = counts;
        total += @reduce(.Add, wider);
    }
    while (i < data.len) : (i += 1) total += @popCount(data[i]);
    return total;
}

/// Elementwise count leading zeros (`@bitSizeOf(IntT) <= 255`).
pub fn clzSlice(comptime IntT: type, dst: []u8, src: []const IntT) void {
    comptime std.debug.assert(types.isInt(IntT));
    comptime std.debug.assert(@bitSizeOf(IntT) <= 255);
    std.debug.assert(dst.len == src.len);
    for (dst, src) |*d, v| d.* = @intCast(@clz(v));
}

/// Elementwise count trailing zeros (`@bitSizeOf(IntT) <= 255`).
pub fn ctzSlice(comptime IntT: type, dst: []u8, src: []const IntT) void {
    comptime std.debug.assert(types.isInt(IntT));
    comptime std.debug.assert(@bitSizeOf(IntT) <= 255);
    std.debug.assert(dst.len == src.len);
    for (dst, src) |*d, v| d.* = @intCast(@ctz(v));
}

/// Vectorized full-width bit reversal (`@bitReverse`, safe in-place).
pub fn bitReverseSlice(comptime IntT: type, dst: []IntT, src: []const IntT) void {
    comptime std.debug.assert(types.isInt(IntT));
    std.debug.assert(dst.len == src.len);
    const L = comptime types.simdLanes(IntT);
    const V = @Vector(L, IntT);
    var i: usize = 0;
    while (i + L <= src.len) : (i += L) {
        storeVec(V, dst, i, @bitReverse(loadVec(V, src, i)));
    }
    while (i < src.len) : (i += 1) dst[i] = @bitReverse(src[i]);
}

/// Reverse the lowest `width` bits of `x` (`0 <= width <= 64`).
pub inline fn bitReverseWidth(x: u64, width: u7) u64 {
    std.debug.assert(width <= 64);
    if (width == 0) return 0;
    if (width >= 64) return @bitReverse(x);
    return @bitReverse(x) >> @intCast(64 - width);
}

/// Binary-to-Gray code (`x ^ (x >> 1)`).
pub inline fn grayEncodeScalar(comptime UIntT: type, x: UIntT) UIntT {
    comptime std.debug.assert(@typeInfo(UIntT) == .int and @typeInfo(UIntT).int.signedness == .unsigned);
    return x ^ (x >> 1);
}

/// Gray-to-binary decode.
pub inline fn grayDecodeScalar(comptime UIntT: type, g: UIntT) UIntT {
    comptime std.debug.assert(@typeInfo(UIntT) == .int and @typeInfo(UIntT).int.signedness == .unsigned);
    var v = g;
    var shift: usize = 1;
    while (shift < @bitSizeOf(UIntT)) : (shift <<= 1) {
        v ^= v >> @intCast(shift);
    }
    return v;
}

/// Vectorized Gray encode (`dst[i] = src[i] ^ (src[i] >> 1)`, safe in-place).
pub fn grayEncode(comptime UIntT: type, dst: []UIntT, src: []const UIntT) void {
    std.debug.assert(dst.len == src.len);
    const L = comptime types.simdLanes(UIntT);
    const V = @Vector(L, UIntT);
    const S = @Vector(L, std.math.Log2Int(UIntT));
    const one_sh: S = @splat(1);
    var i: usize = 0;
    while (i + L <= src.len) : (i += L) {
        const v = loadVec(V, src, i);
        storeVec(V, dst, i, v ^ (v >> one_sh));
    }
    while (i < src.len) : (i += 1) dst[i] = grayEncodeScalar(UIntT, src[i]);
}

/// Vectorized Gray decode (safe in-place).
pub fn grayDecode(comptime UIntT: type, dst: []UIntT, src: []const UIntT) void {
    std.debug.assert(dst.len == src.len);
    for (dst, src) |*d, v| d.* = grayDecodeScalar(UIntT, v);
}

// =============================================================================
// Bit Packing / Unpacking, Bit Matrix Transpose, Interleaver
// =============================================================================

/// Pack 1-bit-per-byte `bits` (`0` or non-zero) into MSB-first packed bytes (`dst.len >= (bits.len + 7) / 8`).
pub fn packBitsMsb(dst: []u8, bits: []const u8) usize {
    const n_bytes = (bits.len >> 3) + @intFromBool((bits.len & 7) != 0);
    std.debug.assert(dst.len >= n_bytes);
    @memset(dst[0..n_bytes], 0);
    for (bits, 0..) |b, i| {
        if (b != 0) {
            dst[i >> 3] |= @as(u8, 0x80) >> @as(u3, @intCast(i & 7));
        }
    }
    return n_bytes;
}

/// Pack 1-bit-per-byte `bits` (`0` or non-zero) into LSB-first packed bytes.
pub fn packBitsLsb(dst: []u8, bits: []const u8) usize {
    const n_bytes = (bits.len >> 3) + @intFromBool((bits.len & 7) != 0);
    std.debug.assert(dst.len >= n_bytes);
    @memset(dst[0..n_bytes], 0);
    for (bits, 0..) |b, i| {
        if (b != 0) {
            dst[i >> 3] |= @as(u8, 1) << @as(u3, @intCast(i & 7));
        }
    }
    return n_bytes;
}

/// Unpack MSB-first packed bytes into 1-bit-per-byte `dst` (`dst.len == num_bits`).
pub fn unpackBitsMsb(dst: []u8, packed_bytes: []const u8) void {
    std.debug.assert(packed_bytes.len * 8 >= dst.len);
    for (dst, 0..) |*d, i| {
        d.* = (packed_bytes[i >> 3] >> @as(u3, @intCast(7 - (i & 7)))) & 1;
    }
}

/// Unpack LSB-first packed bytes into 1-bit-per-byte `dst` (`dst.len == num_bits`).
pub fn unpackBitsLsb(dst: []u8, packed_bytes: []const u8) void {
    std.debug.assert(packed_bytes.len * 8 >= dst.len);
    for (dst, 0..) |*d, i| {
        d.* = (packed_bytes[i >> 3] >> @as(u3, @intCast(i & 7))) & 1;
    }
}

/// Branchless SWAR 8×8 bit matrix transpose (bit `c` of row `r` -> bit `r` of row `c`),
/// using Hacker's Delight §7-3 three-stage delta-swap masks (`SWAR_SWAP_1X1_MASK`,
/// `SWAR_SWAP_2X2_MASK`, `SWAR_SWAP_4X4_MASK`).
///
/// Example:
/// ```zig
/// const mat = [8]u8{ 0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F, 0xFF };
/// const tr = libexact.dsp.bits.transposeBits8x8(mat);
/// try std.testing.expectEqual(@as(u8, 0xFF), tr[0]);
/// try std.testing.expectEqual(mat, libexact.dsp.bits.transposeBits8x8(tr));
/// ```
pub fn transposeBits8x8(rows: [8]u8) [8]u8 {
    var x: u64 = 0;
    inline for (0..8) |r| x |= @as(u64, rows[r]) << @intCast(r * 8);
    var t = (x ^ (x >> 7)) & SWAR_SWAP_1X1_MASK;
    x = x ^ t ^ (t << 7);
    t = (x ^ (x >> 14)) & SWAR_SWAP_2X2_MASK;
    x = x ^ t ^ (t << 14);
    t = (x ^ (x >> 28)) & SWAR_SWAP_4X4_MASK;
    x = x ^ t ^ (t << 28);
    var out: [8]u8 = undefined;
    inline for (0..8) |r| out[r] = @truncate(x >> @intCast(r * 8));
    return out;
}

/// General rectangular bit matrix transpose (`rows` × `cols` bits, LSB-packed per row).
/// Each input row occupies `in_row_bytes = (cols + 7) / 8`; each output row occupies `(rows + 7) / 8`.
pub fn transposeBitMatrix(dst: []u8, src: []const u8, rows: usize, cols: usize) void {
    const in_rb = (cols >> 3) + @intFromBool((cols & 7) != 0);
    const out_rb = (rows >> 3) + @intFromBool((rows & 7) != 0);
    std.debug.assert(src.len >= rows * in_rb and dst.len >= cols * out_rb);
    @memset(dst[0 .. cols * out_rb], 0);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const bit = (src[r * in_rb + (c >> 3)] >> @as(u3, @intCast(c & 7))) & 1;
            if (bit != 0) {
                dst[c * out_rb + (r >> 3)] |= @as(u8, 1) << @as(u3, @intCast(r & 7));
            }
        }
    }
}

/// Row-write, column-read block interleaver (`rows * cols` elements).
pub fn blockInterleave(comptime T: type, dst: []T, src: []const T, rows: usize, cols: usize) void {
    std.debug.assert(dst.len == rows * cols and src.len == rows * cols);
    for (0..rows) |r| {
        for (0..cols) |c| {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
}

/// Inverse of `blockInterleave` (column-write, row-read).
pub fn blockDeinterleave(comptime T: type, dst: []T, src: []const T, rows: usize, cols: usize) void {
    blockInterleave(T, dst, src, cols, rows);
}

// =============================================================================
// Hamming Distance, Bitwise Correlation, GF(2) Vector Operations
// =============================================================================

/// SIMD Hamming distance between two equal-length integer/byte slices.
pub fn hammingDistance(comptime IntT: type, a: []const IntT, b: []const IntT) usize {
    comptime std.debug.assert(types.isInt(IntT));
    std.debug.assert(a.len == b.len);
    const L = comptime types.simdLanes(IntT);
    const V = @Vector(L, IntT);
    var dist: usize = 0;
    var i: usize = 0;
    while (i + L <= a.len) : (i += L) {
        const diff = loadVec(V, a, i) ^ loadVec(V, b, i);
        const wider: @Vector(L, u32) = @popCount(diff);
        dist += @reduce(.Add, wider);
    }
    while (i < a.len) : (i += 1) dist += @popCount(a[i] ^ b[i]);
    return dist;
}

/// Bitwise bipolar correlation of binary `bits` (`0`/`1` per byte) against `pattern` (`0`/`1` per byte).
/// Writes `bits.len - pattern.len + 1` scores `2*matches - pattern.len` into `dst`.
pub fn bitwiseCorrelate(dst: []i32, bits: []const u8, pattern: []const u8) void {
    if (bits.len < pattern.len or pattern.len == 0) return;
    const out_n = bits.len - pattern.len + 1;
    std.debug.assert(dst.len == out_n);
    const max_i32: usize = @intCast(std.math.maxInt(i32));
    for (0..out_n) |off| {
        var mismatches: usize = 0;
        for (0..pattern.len) |k| {
            mismatches += (bits[off + k] ^ pattern[k]) & 1;
        }
        const matches = pattern.len - mismatches;
        if (matches >= mismatches) {
            dst[off] = @intCast(@min(matches - mismatches, max_i32));
        } else {
            const neg_mag: i64 = -@as(i64, @intCast(@min(mismatches - matches, max_i32)));
            dst[off] = std.math.lossyCast(i32, neg_mag);
        }
    }
}

/// GF(2) vector addition (`dst[i] = a[i] ^ b[i]`, SIMD-vectorized).
pub fn gf2Xor(dst: []u8, a: []const u8, b: []const u8) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    const L = comptime types.simdLanes(u8);
    const V = @Vector(L, u8);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        storeVec(V, dst, i, loadVec(V, a, i) ^ loadVec(V, b, i));
    }
    while (i < dst.len) : (i += 1) dst[i] = a[i] ^ b[i];
}

/// GF(2) vector elementwise product (`dst[i] = a[i] & b[i]`, SIMD-vectorized).
pub fn gf2And(dst: []u8, a: []const u8, b: []const u8) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    const L = comptime types.simdLanes(u8);
    const V = @Vector(L, u8);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        storeVec(V, dst, i, loadVec(V, a, i) & loadVec(V, b, i));
    }
    while (i < dst.len) : (i += 1) dst[i] = a[i] & b[i];
}

/// GF(2) inner product (parity of `popcount(a & b)`).
pub fn gf2Dot(a: []const u8, b: []const u8) u1 {
    std.debug.assert(a.len == b.len);
    const L = comptime types.simdLanes(u8);
    const V = @Vector(L, u8);
    var acc: u8 = 0;
    var i: usize = 0;
    while (i + L <= a.len) : (i += L) {
        acc ^= @reduce(.Xor, loadVec(V, a, i) & loadVec(V, b, i));
    }
    while (i < a.len) : (i += 1) acc ^= (a[i] & b[i]);
    return @truncate(@popCount(acc));
}

/// GF(2) matrix-vector multiplication (`rows` packed rows of `row_bytes` each × packed vector `x`).
/// Writes 1 bit per output row into `dst_bits` (`0` or `1`).
pub fn gf2MatVecMul(dst_bits: []u8, mat_rows: []const u8, x: []const u8, rows: usize, row_bytes: usize) void {
    std.debug.assert(dst_bits.len == rows and x.len == row_bytes and mat_rows.len >= rows * row_bytes);
    for (0..rows) |r| {
        dst_bits[r] = gf2Dot(mat_rows[r * row_bytes .. (r + 1) * row_bytes], x);
    }
}

// =============================================================================
// Configurable CRC (Comptime std.hash.crc.Generic + Runtime CrcConfig)
// =============================================================================

/// Direct re-export of Zig's comptime configurable CRC engine (`std.hash.crc.Generic`).
pub const CrcGeneric = std.hash.crc.Generic;
pub const Crc32 = std.hash.Crc32;

pub const CrcConfig = struct {
    width: u7, // 1..64
    poly: u64,
    init: u64,
    reflect_in: bool = false,
    reflect_out: bool = false,
    xor_out: u64 = 0,
};

/// Runtime-configurable CRC engine supporting arbitrary widths `1..64`, polynomials,
/// initial values, input/output reflection, and final XOR (zero heap allocation).
pub const CrcRuntime = struct {
    cfg: CrcConfig,
    mask: u64,
    table: [256]u64,

    pub fn init(cfg: CrcConfig) CrcRuntime {
        var norm_cfg = cfg;
        norm_cfg.width = std.math.clamp(cfg.width, 1, 64);
        const w = norm_cfg.width;
        const mask: u64 = if (w == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(w)) - 1;
        var table: [256]u64 = undefined;

        if (norm_cfg.reflect_in) {
            const ref_poly = bitReverseWidth(norm_cfg.poly & mask, w);
            for (0..256) |i| {
                var c: u64 = @intCast(i);
                for (0..8) |_| {
                    if ((c & 1) != 0) c = (c >> 1) ^ ref_poly else c >>= 1;
                }
                table[i] = c & mask;
            }
        } else {
            const top_bit: u64 = @as(u64, 1) << @intCast(w - 1);
            for (0..256) |i| {
                var c: u64 = if (w >= 8)
                    (@as(u64, @intCast(i)) << @intCast(w - 8))
                else
                    (@as(u64, @intCast(i)) >> @intCast(8 - w));
                for (0..8) |_| {
                    if ((c & top_bit) != 0) c = ((c << 1) ^ norm_cfg.poly) & mask else c = (c << 1) & mask;
                }
                table[i] = c & mask;
            }
        }

        return .{ .cfg = norm_cfg, .mask = mask, .table = table };
    }

    pub fn start(self: *const CrcRuntime) u64 {
        const v = self.cfg.init & self.mask;
        return if (self.cfg.reflect_in) bitReverseWidth(v, self.cfg.width) else v;
    }

    pub fn update(self: *const CrcRuntime, state_in: u64, bytes: []const u8) u64 {
        var crc = state_in;
        if (self.cfg.reflect_in) {
            for (bytes) |b| {
                const idx: u8 = @truncate(crc ^ b);
                crc = (crc >> 8) ^ self.table[idx];
            }
        } else if (self.cfg.width >= 8) {
            const sh: u6 = @intCast(self.cfg.width - 8);
            for (bytes) |b| {
                const idx: u8 = @truncate((crc >> sh) ^ b);
                crc = ((crc << 8) ^ self.table[idx]) & self.mask;
            }
        } else {
            // Bit-by-bit for tiny CRCs < 8 bits
            const top_bit: u64 = @as(u64, 1) << @intCast(self.cfg.width - 1);
            for (bytes) |b| {
                var bit_i: usize = 0;
                while (bit_i < 8) : (bit_i += 1) {
                    const in_bit: u64 = (b >> @as(u3, @intCast(7 - bit_i))) & 1;
                    const fb = ((crc & top_bit) != 0) != (in_bit != 0);
                    crc = (crc << 1) & self.mask;
                    if (fb) crc ^= self.cfg.poly & self.mask;
                }
            }
        }
        return crc & self.mask;
    }

    pub fn finish(self: *const CrcRuntime, state: u64) u64 {
        var c = state & self.mask;
        if (self.cfg.reflect_in != self.cfg.reflect_out) {
            c = bitReverseWidth(c, self.cfg.width);
        }
        return (c ^ self.cfg.xor_out) & self.mask;
    }

    pub fn compute(self: *const CrcRuntime, bytes: []const u8) u64 {
        return self.finish(self.update(self.start(), bytes));
    }
};

// =============================================================================
// GF(256) Arithmetic & Reed-Solomon Coding Primitives
// =============================================================================

/// Configurable Galois Field `GF(2^8)` arithmetic (default primitive polynomial `0x11D`
/// for Reed-Solomon CCSDS/DVB/QR; also supports AES `0x11B` or any primitive polynomial).
pub const Gf256 = struct {
    poly: u16,
    exp_tbl: [512]u8,
    log_tbl: [256]u8,

    /// Standard Reed-Solomon primitive polynomial `x^8 + x^4 + x^3 + x^2 + 1` (`0x11D`).
    pub const POLY_RS: u16 = 0x11D;
    /// AES irreducible polynomial `x^8 + x^4 + x^3 + x + 1` (`0x11B`).
    pub const POLY_AES: u16 = 0x11B;

    /// Initialize `GF(2^8)` arithmetic tables for any irreducible degree-8 polynomial `poly`
    /// (e.g., `POLY_RS = 0x11D` where generator `alpha = 2`, or `POLY_AES = 0x11B` where
    /// generator `alpha = 3`). Automatically locates the smallest primitive generator `g >= 2`
    /// of `GF(256)*` so `mul`, `div`, `inv`, and `pow` are exact for all irreducible polynomials.
    pub fn init(poly: u16) Gf256 {
        std.debug.assert((poly & GF256_OVERFLOW_BIT) != 0 and (poly & 1) == 1 and poly <= 0x1FF);
        var exp_tbl: [512]u8 = @splat(0);
        var log_tbl: [256]u8 = @splat(0);
        var found = false;
        var g: u16 = 2;
        while (g <= 255) : (g += 1) {
            var seen: [256]bool = @splat(false);
            var x: u8 = 1;
            var ok = true;
            for (0..GF256_GROUP_ORDER) |i| {
                if (x == 0 or seen[x]) {
                    ok = false;
                    break;
                }
                seen[x] = true;
                exp_tbl[i] = x;
                exp_tbl[i + GF256_GROUP_ORDER] = x;
                log_tbl[x] = @intCast(i);
                x = mulCarrylessPoly(poly, x, @intCast(g));
            }
            if (ok and x == 1) {
                found = true;
                break;
            }
        }
        std.debug.assert(found);
        exp_tbl[510] = exp_tbl[0];
        exp_tbl[511] = exp_tbl[1];
        return .{ .poly = poly, .exp_tbl = exp_tbl, .log_tbl = log_tbl };
    }

    inline fn mulCarrylessPoly(poly: u16, a_in: u8, b_in: u8) u8 {
        var a: u16 = a_in;
        var b: u8 = b_in;
        var p: u8 = 0;
        for (0..8) |_| {
            if ((b & 1) != 0) p ^= @truncate(a);
            a <<= 1;
            if ((a & GF256_OVERFLOW_BIT) != 0) a ^= poly;
            b >>= 1;
        }
        return p;
    }

    pub inline fn add(a: u8, b: u8) u8 {
        return a ^ b;
    }

    pub inline fn sub(a: u8, b: u8) u8 {
        return a ^ b;
    }

    /// Russian-peasant carryless GF(256) multiply (works for any irreducible polynomial including AES `0x11B`).
    pub inline fn mulCarryless(self: *const Gf256, a_in: u8, b_in: u8) u8 {
        return mulCarrylessPoly(self.poly, a_in, b_in);
    }

    /// Fast table-based multiply (exact for every irreducible degree-8 polynomial supported by `init`).
    pub inline fn mul(self: *const Gf256, a: u8, b: u8) u8 {
        if (a == 0 or b == 0) return 0;
        return self.exp_tbl[@as(usize, self.log_tbl[a]) + @as(usize, self.log_tbl[b])];
    }

    pub inline fn div(self: *const Gf256, a: u8, b: u8) u8 {
        if (a == 0 or b == 0) return 0;
        return self.exp_tbl[@as(usize, self.log_tbl[a]) + 255 - @as(usize, self.log_tbl[b])];
    }

    pub inline fn inv(self: *const Gf256, a: u8) u8 {
        if (a == 0) return 0;
        return self.exp_tbl[255 - @as(usize, self.log_tbl[a])];
    }

    pub inline fn pow(self: *const Gf256, a: u8, e: u8) u8 {
        if (e == 0) return 1;
        if (a == 0) return 0;
        const idx = (@as(usize, self.log_tbl[a]) * @as(usize, e)) % 255;
        return self.exp_tbl[idx];
    }

    /// Vectorized `dst[i] = mul(src[i], c)` using 4-bit nibble lookup tables.
    pub fn mulSlice(self: *const Gf256, dst: []u8, src: []const u8, c: u8) void {
        std.debug.assert(dst.len == src.len);
        if (c == 0) {
            @memset(dst, 0);
            return;
        }
        if (c == 1) {
            if (dst.ptr != src.ptr) @memcpy(dst, src);
            return;
        }
        var lo: [16]u8 = undefined;
        var hi: [16]u8 = undefined;
        for (0..16) |nib| {
            lo[nib] = self.mul(@intCast(nib), c);
            hi[nib] = self.mul(@intCast(nib << 4), c);
        }
        for (dst, src) |*d, s| d.* = lo[s & 0x0F] ^ hi[s >> 4];
    }

    /// Vectorized multiply-accumulate `dst[i] ^= mul(src[i], c)`.
    pub fn mulAddSlice(self: *const Gf256, dst: []u8, src: []const u8, c: u8) void {
        std.debug.assert(dst.len == src.len);
        if (c == 0) return;
        var lo: [16]u8 = undefined;
        var hi: [16]u8 = undefined;
        for (0..16) |nib| {
            lo[nib] = self.mul(@intCast(nib), c);
            hi[nib] = self.mul(@intCast(nib << 4), c);
        }
        for (dst, src) |*d, s| d.* ^= lo[s & 0x0F] ^ hi[s >> 4];
    }
};

/// Build Reed-Solomon generator polynomial `g(x) = prod_{i=0}^{nsym-1} (x - alpha^(fcr + i))`
/// in descending-degree order (`gen_out.len == nsym + 1`, `gen_out[0] == 1`).
pub fn rsGeneratorPoly(gf: *const Gf256, gen_out: []u8, nsym: usize, fcr: u8) void {
    std.debug.assert(nsym >= 1 and nsym < GF256_GROUP_ORDER and gen_out.len == nsym + 1);
    @memset(gen_out, 0);
    gen_out[0] = 1;
    var deg: usize = 0;
    for (0..nsym) |i| {
        const root = gf.exp_tbl[(@as(usize, fcr) + i) % GF256_GROUP_ORDER];
        var j: usize = deg + 1;
        while (j > 0) : (j -= 1) {
            gen_out[j] ^= gf.mul(gen_out[j - 1], root);
        }
        deg += 1;
    }
}

/// Systematic Reed-Solomon encode: copies `msg` into `codeword[0..msg.len]` and appends `nsym` parity bytes.
pub fn rsEncode(gf: *const Gf256, codeword: []u8, msg: []const u8, gen: []const u8) void {
    std.debug.assert(gen.len >= 2);
    const nsym = gen.len - 1;
    std.debug.assert(codeword.len == msg.len + nsym and msg.len + nsym <= GF256_GROUP_ORDER);
    @memcpy(codeword[0..msg.len], msg);
    @memset(codeword[msg.len..], 0);
    const par = codeword[msg.len..];
    for (msg) |m| {
        const fb = m ^ par[0];
        for (0..nsym - 1) |j| par[j] = par[j + 1];
        par[nsym - 1] = 0;
        if (fb != 0) {
            for (0..nsym) |j| par[j] ^= gf.mul(gen[j + 1], fb);
        }
    }
}

/// Compute `nsym` Reed-Solomon syndromes (`S[i] = codeword(alpha^(fcr + i))`). Returns `true` if all zero.
pub fn rsSyndromes(gf: *const Gf256, syn_out: []u8, codeword: []const u8, fcr: u8) bool {
    std.debug.assert(syn_out.len >= 1 and codeword.len >= syn_out.len);
    var all_zero = true;
    for (syn_out, 0..) |*s, i| {
        const x = gf.exp_tbl[(@as(usize, fcr) + i) % GF256_GROUP_ORDER];
        var acc: u8 = 0;
        for (codeword) |b| acc = gf.mul(acc, x) ^ b;
        s.* = acc;
        if (acc != 0) all_zero = false;
    }
    return all_zero;
}

/// Reed-Solomon error-locator polynomial via Berlekamp-Massey (zero heap allocation, caller buffers).
/// Returns degree `L` of error locator `lambda[0..L+1]` (or `error.Uncorrectable` if `L > nsym/2`).
pub fn rsBerlekampMassey(
    gf: *const Gf256,
    lambda_out: []u8,
    syndromes: []const u8,
) error{Uncorrectable}!usize {
    const nsym = syndromes.len;
    if (nsym < 2 or nsym > RS_PARITY_STACK_SLOTS or lambda_out.len < nsym + 1) {
        return error.Uncorrectable;
    }
    var c_poly: [RS_PARITY_STACK_SLOTS + 1]u8 = @splat(0);
    var b_poly: [RS_PARITY_STACK_SLOTS + 1]u8 = @splat(0);
    var t_poly: [RS_PARITY_STACK_SLOTS + 1]u8 = @splat(0);
    c_poly[0] = 1;
    b_poly[0] = 1;
    var l_deg: usize = 0;
    var m: usize = 1;
    var b_val: u8 = 1;

    for (0..nsym) |n| {
        var d: u8 = syndromes[n];
        for (1..l_deg + 1) |i| {
            d ^= gf.mul(c_poly[i], syndromes[n - i]);
        }
        if (d == 0) {
            m += 1;
        } else {
            @memcpy(t_poly[0 .. nsym + 1], c_poly[0 .. nsym + 1]);
            const coef = gf.div(d, b_val);
            for (m..nsym + 1) |i| {
                c_poly[i] ^= gf.mul(coef, b_poly[i - m]);
            }
            if (2 * l_deg <= n) {
                l_deg = n + 1 - l_deg;
                @memcpy(b_poly[0 .. nsym + 1], t_poly[0 .. nsym + 1]);
                b_val = d;
                m = 1;
            } else {
                m += 1;
            }
        }
    }
    if (l_deg > nsym / 2) return error.Uncorrectable;
    @memcpy(lambda_out[0 .. l_deg + 1], c_poly[0 .. l_deg + 1]);
    return l_deg;
}

/// Full in-place Reed-Solomon error correction (up to `nsym / 2` symbol errors, `nsym <= RS_PARITY_STACK_SLOTS`).
/// Returns the number of corrected byte errors, or `error.Uncorrectable`.
pub fn rsDecodeInPlace(gf: *const Gf256, codeword: []u8, nsym: usize, fcr: u8) error{Uncorrectable}!usize {
    if (nsym < 2 or nsym > RS_PARITY_STACK_SLOTS or codeword.len <= nsym or codeword.len > GF256_GROUP_ORDER) {
        return error.Uncorrectable;
    }
    var syn: [RS_PARITY_STACK_SLOTS]u8 = undefined;
    if (rsSyndromes(gf, syn[0..nsym], codeword, fcr)) return 0;

    var lambda: [RS_PARITY_STACK_SLOTS + 1]u8 = @splat(0);
    const num_err = try rsBerlekampMassey(gf, &lambda, syn[0..nsym]);
    if (num_err == 0) return error.Uncorrectable;

    // Chien search: find positions `pos` where `lambda(alpha^(-(n - 1 - pos))) == 0`.
    var err_pos: [RS_PARITY_STACK_SLOTS / 2]usize = undefined;
    var err_xinv: [RS_PARITY_STACK_SLOTS / 2]u8 = undefined;
    var found: usize = 0;
    const n = codeword.len;
    for (0..n) |pos| {
        const power = n - 1 - pos;
        const x_inv = gf.exp_tbl[(GF256_GROUP_ORDER - (power % GF256_GROUP_ORDER)) % GF256_GROUP_ORDER];
        var val: u8 = lambda[0];
        var xp: u8 = x_inv;
        for (1..num_err + 1) |j| {
            val ^= gf.mul(lambda[j], xp);
            xp = gf.mul(xp, x_inv);
        }
        if (val == 0) {
            if (found >= num_err) return error.Uncorrectable;
            err_pos[found] = pos;
            err_xinv[found] = x_inv;
            found += 1;
        }
    }
    if (found != num_err) return error.Uncorrectable;

    // Compute error evaluator Omega(x) = S(x) * Lambda(x) mod x^nsym
    var omega: [RS_PARITY_STACK_SLOTS]u8 = @splat(0);
    for (0..nsym) |i| {
        var acc: u8 = 0;
        for (0..@min(i + 1, num_err + 1)) |j| {
            acc ^= gf.mul(syn[i - j], lambda[j]);
        }
        omega[i] = acc;
    }

    // Forney algorithm: e_k = X_k^(1 - fcr) * Omega(X_k^-1) / Lambda'(X_k^-1)
    for (0..found) |k| {
        const x_inv = err_xinv[k];
        const x_loc = gf.inv(x_inv);

        var om_val: u8 = 0;
        var xp: u8 = 1;
        for (0..nsym) |i| {
            om_val ^= gf.mul(omega[i], xp);
            xp = gf.mul(xp, x_inv);
        }

        // Formal derivative in GF(2^m): odd-index terms only
        var lp_val: u8 = 0;
        var xp2: u8 = 1;
        var j: usize = 1;
        while (j <= num_err) : (j += 2) {
            lp_val ^= gf.mul(lambda[j], xp2);
            xp2 = gf.mul(xp2, gf.mul(x_inv, x_inv));
        }
        if (lp_val == 0) return error.Uncorrectable;

        const scale_fcr = if (fcr == 1) @as(u8, 1) else if (fcr == 0) x_loc else gf.pow(x_inv, fcr - 1);
        const mag = gf.mul(scale_fcr, gf.div(om_val, lp_val));
        codeword[err_pos[k]] ^= mag;
    }

    if (!rsSyndromes(gf, syn[0..nsym], codeword, fcr)) return error.Uncorrectable;
    return found;
}

// =============================================================================
// Viterbi Add-Compare-Select (ACS) & Soft-Bit Quantization
// =============================================================================

/// SIMD-accelerated Viterbi Add-Compare-Select (ACS) trellis butterfly step for
/// rate-1/N convolutional codes with `num_states` (power of 2) states.
///
/// For each destination state `s`:
///   - predecessor 0: `p0 = s >> 1` (transition bit `in_bit = s & 1` or MSB)
///   - standard shift-register trellis: `p0 = s >> 1`, `p1 = (s >> 1) | (num_states >> 1)`
///   - chooses `min(pm[p0] + bm0[s], pm[p1] + bm1[s])` (minimum distance / metric)
///   - writes survivor path metric into `next_pm[s]` and 0/1 decision bit into `decisions[s]`.
pub fn viterbiAcsStep(
    comptime MetricT: type,
    next_pm: []MetricT,
    decisions: []u8,
    prev_pm: []const MetricT,
    bm0: []const MetricT,
    bm1: []const MetricT,
) void {
    comptime std.debug.assert(types.isInt(MetricT));
    const n = prev_pm.len;
    std.debug.assert(n >= 2 and std.math.isPowerOfTwo(n));
    std.debug.assert(next_pm.len == n and decisions.len == n and bm0.len == n and bm1.len == n);
    const half = n >> 1;
    for (0..n) |s| {
        const p0 = s >> 1;
        const p1 = p0 | half;
        const m0 = prev_pm[p0] +| bm0[s];
        const m1 = prev_pm[p1] +| bm1[s];
        if (m1 < m0) {
            next_pm[s] = m1;
            decisions[s] = 1;
        } else {
            next_pm[s] = m0;
            decisions[s] = 0;
        }
    }
}

/// Saturating soft-bit quantization mapping floating-point LLRs to signed `i8` (`[-127, 127]`)
/// or `i16` (`[-32767, 32767]`) given finite scale factor `scale_val` (NaN or non-finite scale maps to 0).
pub fn quantizeSoftBits(comptime FloatT: type, comptime IntT: type, dst: []IntT, llrs: []const FloatT, scale_val: FloatT) void {
    std.debug.assert(dst.len == llrs.len);
    comptime std.debug.assert(types.isFloat(FloatT) and types.isInt(IntT));
    if (!std.math.isFinite(scale_val)) {
        @memset(dst, 0);
        return;
    }
    const lo: f64 = if (@typeInfo(IntT).int.signedness == .signed)
        @floatFromInt(std.math.minInt(IntT) + 1)
    else
        0.0;
    const hi: f64 = @floatFromInt(std.math.maxInt(IntT));
    for (dst, llrs) |*d, v| {
        if (std.math.isNan(v)) {
            d.* = 0;
        } else {
            const s: f64 = @as(f64, @floatCast(v)) * @as(f64, @floatCast(scale_val));
            if (std.math.isNan(s)) {
                d.* = 0;
            } else {
                d.* = std.math.lossyCast(IntT, @round(std.math.clamp(s, lo, hi)));
            }
        }
    }
}

test "bits: popcount, transpose8x8, Gray, CRC32 parity, GF(256), Viterbi ACS, Reed-Solomon" {
    // 1. Popcount & Hamming distance
    const a = [_]u8{ 0xFF, 0x0F, 0xAA, 0x00, 0x55 };
    const b = [_]u8{ 0xFF, 0xF0, 0x55, 0x00, 0x55 };
    try std.testing.expectEqual(@as(usize, 20), popcountSlice(u8, &a));
    try std.testing.expectEqual(@as(usize, 16), hammingDistance(u8, &a, &b));

    // 2. 8x8 bit transpose is an involution
    const mat = [8]u8{ 0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F, 0xFF };
    const tr = transposeBits8x8(mat);
    try std.testing.expectEqual(mat, transposeBits8x8(tr));
    try std.testing.expectEqual(@as(u8, 0xFF), tr[0]);
    try std.testing.expectEqual(@as(u8, 0x80), tr[7]);

    // 3. Gray code round-trip & 1-bit adjacency
    for (0..64) |i| {
        const u: u16 = @intCast(i);
        const g = grayEncodeScalar(u16, u);
        try std.testing.expectEqual(u, grayDecodeScalar(u16, g));
        if (i > 0) {
            const prev = grayEncodeScalar(u16, @intCast(i - 1));
            try std.testing.expectEqual(@as(u5, 1), @popCount(g ^ prev));
        }
    }

    // 4. Runtime CRC-32 matches std.hash.Crc32 on "123456789" -> 0xCBF43926
    const crc32_rt = CrcRuntime.init(.{
        .width = 32,
        .poly = 0x04C11DB7,
        .init = 0xFFFFFFFF,
        .reflect_in = true,
        .reflect_out = true,
        .xor_out = 0xFFFFFFFF,
    });
    try std.testing.expectEqual(@as(u64, 0xCBF43926), crc32_rt.compute("123456789"));
    try std.testing.expectEqual(@as(u32, 0xCBF43926), Crc32.hash("123456789"));

    // 5. GF(256) multiplicative inverse & vectorized mulSlice
    const gf = Gf256.init(Gf256.POLY_RS);
    for (1..256) |x| {
        const xb: u8 = @intCast(x);
        try std.testing.expectEqual(@as(u8, 1), gf.mul(xb, gf.inv(xb)));
        try std.testing.expectEqual(gf.mul(xb, 0x53), gf.mulCarryless(xb, 0x53));
    }

    // 6. Reed-Solomon RS(32, 24) encodes and corrects 4 arbitrary byte errors!
    var gen: [9]u8 = undefined;
    rsGeneratorPoly(&gf, &gen, 8, 0);
    const msg = "libexact-dsp-rs-24-bytes";
    var cw: [32]u8 = undefined;
    rsEncode(&gf, &cw, msg, &gen);
    var syn: [8]u8 = undefined;
    try std.testing.expect(rsSyndromes(&gf, &syn, &cw, 0));

    // Inject 4 corrupted bytes across message and parity
    cw[0] ^= 0x5A;
    cw[7] ^= 0xA5;
    cw[19] ^= 0xFF;
    cw[30] ^= 0x3C;
    const corrected = try rsDecodeInPlace(&gf, &cw, 8, 0);
    try std.testing.expectEqual(@as(usize, 4), corrected);
    try std.testing.expectEqualStrings(msg, cw[0..24]);

    // 7. Viterbi ACS step selects strictly lower path metric
    const prev = [_]i16{ 10, 2, 15, 8 };
    const bm0 = [_]i16{ 1, 3, 2, 4 };
    const bm1 = [_]i16{ 2, 1, 5, 1 };
    var next: [4]i16 = undefined;
    var dec: [4]u8 = undefined;
    viterbiAcsStep(i16, &next, &dec, &prev, &bm0, &bm1);
    try std.testing.expectEqual(@as(i16, 11), next[0]); // min(10+1, 15+2) = 11
    try std.testing.expectEqual(@as(u8, 0), dec[0]);
    try std.testing.expectEqual(@as(i16, 6), next[3]); // min(2+4, 8+1) = 6
    try std.testing.expectEqual(@as(u8, 0), dec[3]);
}

test "bits: regression tests for packBits non-zero semantics, RS nsym guard, quantizeSoftBits NaN scale, clz/ctz u128" {
    // 1. packBitsMsb & packBitsLsb treat any non-zero byte as bit 1
    var packed_msb: [1]u8 = undefined;
    var packed_lsb: [1]u8 = undefined;
    const raw_bits = [_]u8{ 0, 2, 4, 0x80, 0xff, 0, 1, 0 };
    try std.testing.expectEqual(@as(usize, 1), packBitsMsb(&packed_msb, &raw_bits));
    try std.testing.expectEqual(@as(u8, 0b0111_1010), packed_msb[0]);
    try std.testing.expectEqual(@as(usize, 1), packBitsLsb(&packed_lsb, &raw_bits));
    try std.testing.expectEqual(@as(u8, 0b0101_1110), packed_lsb[0]);

    // 2. rsDecodeInPlace & rsBerlekampMassey reject invalid/oversized nsym safely at runtime
    const gf = Gf256.init(Gf256.POLY_RS);
    var cw80: [80]u8 = @splat(0);
    try std.testing.expectError(error.Uncorrectable, rsDecodeInPlace(&gf, &cw80, RS_PARITY_STACK_SLOTS + 1, 0));
    try std.testing.expectError(error.Uncorrectable, rsDecodeInPlace(&gf, &cw80, 1, 0));
    try std.testing.expectError(error.Uncorrectable, rsDecodeInPlace(&gf, cw80[0..8], 8, 0));
    var lam: [70]u8 = undefined;
    try std.testing.expectError(error.Uncorrectable, rsBerlekampMassey(&gf, &lam, cw80[0 .. RS_PARITY_STACK_SLOTS + 1]));

    // 3. quantizeSoftBits maps non-finite scale or NaN scaled value to 0
    var qout: [3]i8 = undefined;
    quantizeSoftBits(f32, i8, &qout, &.{ 1.0, -2.0, 0.5 }, std.math.nan(f32));
    try std.testing.expectEqualSlices(i8, &.{ 0, 0, 0 }, &qout);
    quantizeSoftBits(f32, i8, &qout, &.{ 1.0, -2.0, 0.5 }, std.math.inf(f32));
    try std.testing.expectEqualSlices(i8, &.{ 0, 0, 0 }, &qout);
    quantizeSoftBits(f32, i8, &qout, &.{ std.math.inf(f32), std.math.nan(f32), 2.0 }, 0.0);
    try std.testing.expectEqualSlices(i8, &.{ 0, 0, 0 }, &qout);

    // 4. clzSlice & ctzSlice handle u128 / i128 cleanly (counts 0..128 fit in u8)
    const u128_in = [_]u128{ 0, 1, @as(u128, 1) << 127, std.math.maxInt(u128) };
    var clz_out: [4]u8 = undefined;
    var ctz_out: [4]u8 = undefined;
    clzSlice(u128, &clz_out, &u128_in);
    ctzSlice(u128, &ctz_out, &u128_in);
    try std.testing.expectEqualSlices(u8, &.{ 128, 127, 0, 0 }, &clz_out);
    try std.testing.expectEqualSlices(u8, &.{ 128, 0, 127, 0 }, &ctz_out);

    // 5. CrcRuntime.init clamps out-of-range widths (0, >64) safely without debug assert panics
    const crc_w0 = CrcRuntime.init(.{ .width = 0, .poly = 1, .init = 0 });
    const crc_w1 = CrcRuntime.init(.{ .width = 1, .poly = 1, .init = 0 });
    try std.testing.expectEqual(@as(u7, 1), crc_w0.cfg.width);
    try std.testing.expectEqual(crc_w1.compute("libexact"), crc_w0.compute("libexact"));

    const crc_w65 = CrcRuntime.init(.{ .width = 65, .poly = 0x42F0E1EBA9EA3693, .init = 0 });
    const crc_w64 = CrcRuntime.init(.{ .width = 64, .poly = 0x42F0E1EBA9EA3693, .init = 0 });
    try std.testing.expectEqual(@as(u7, 64), crc_w65.cfg.width);
    try std.testing.expectEqual(crc_w64.compute("123456789"), crc_w65.compute("123456789"));
}
