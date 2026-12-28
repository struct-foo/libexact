//! Data Conversion, IQ Unpacking, Memory Layout, and Fused Preprocessing (`libexact.dsp.convert`).
//!
//! Freestanding, zero-allocation SIMD data movement and type-conversion kernels:
//! - Interleaved IQ <-> Planar IQ & split real/imag arrays via `std.simd.deinterlace` / `interlace`
//! - Signed/unsigned integer (`i8`, `u8`, `i16`, `i32`) <-> float (`f16`, `f32`, `f64`)
//! - Fixed-point `Q15` / `Q31` scaling and conversion
//! - NaN-safe saturating float-to-integer conversion
//! - IQ component swapping, byte swapping, packed 12-bit IQ unpacking/packing
//! - Vector gather/scatter, shuffle/permutation, cache-blocked matrix transpose, strided load/store
//! - Fused conversion + scaling + DC offset removal
//!
//! Example:
//! ```zig
//! const dsp = libexact.dsp;
//! const iq = [_]dsp.Cf32{ dsp.Cf32.init(1.0, -2.0), dsp.Cf32.init(3.0, 4.0) };
//! var re: [2]f32 = undefined;
//! var im: [2]f32 = undefined;
//! var rt: [2]dsp.Cf32 = undefined;
//! dsp.convert.interleavedToPlanar(f32, .{ .re = &re, .im = &im }, &iq);
//! dsp.convert.planarToInterleaved(f32, &rt, .{ .re = &re, .im = &im });
//! try std.testing.expectEqualSlices(dsp.Cf32, &iq, &rt);
//! ```

const std = @import("std");
const types = @import("types.zig");

const Complex = types.Complex;
const PlanarComplex = types.PlanarComplex;
const PlanarComplexConst = types.PlanarComplexConst;
const Q15 = types.Q15;
const Q31 = types.Q31;
const loadVec = types.loadVec;
const storeVec = types.storeVec;

/// Full-scale magnitude `2^11 = 2048.0` for signed 12-bit two's-complement ADC IQ samples
/// (`i12` range `[-2048, 2047]`, mapping to `[-1.0, 1.0 - 2^-11]`). Exported for fused SDR kernels.
pub const I12_SCALE: f64 = @as(f64, 1 << (@bitSizeOf(i12) - 1));

/// Normalization reciprocal `1 / 2048.0` converting signed 12-bit IQ samples to `[-1.0, 1.0)`.
pub const I12_INV_SCALE: f64 = 1.0 / I12_SCALE;

/// Normalization reciprocal `1 / 2^15 = 1 / 32768.0` converting `i16` / `Q15` to `[-1.0, 1.0)`.
pub const Q15_INV_SCALE: f64 = 1.0 / Q15.SCALE;

/// Normalization reciprocal `1 / 2^31 = 1 / 2147483648.0` converting `i32` / `Q31` to `[-1.0, 1.0)`.
pub const Q31_INV_SCALE: f64 = 1.0 / Q31.SCALE;

/// Full-scale magnitude `2^7 = 128.0` for signed 8-bit ADC samples (`i8` range `[-128, 127]`).
pub const I8_SCALE: f64 = @as(f64, 1 << (@bitSizeOf(i8) - 1));

/// Normalization reciprocal `1 / 128.0` converting signed `i8` samples to `[-1.0, 1.0)`.
pub const I8_INV_SCALE: f64 = 1.0 / I8_SCALE;

/// Symmetric midpoint `127.5` of unsigned 8-bit RTL-SDR ADC samples (`[0, 255]`).
pub const U8_MIDPOINT: f64 = @as(f64, std.math.maxInt(u8)) * 0.5;

/// Normalization reciprocal `1 / 127.5` mapping centered unsigned 8-bit samples onto `[-1.0, 1.0]`.
pub const U8_INV_HALF_RANGE: f64 = 1.0 / U8_MIDPOINT;

/// Number of interleaved scalar lanes per complex IQ sample (`{ re, im }`).
const IQ_COMPONENTS: comptime_int = 2;

/// Packed byte width of one signed 12-bit IQ pair (`2 * 12 bits = 24 bits = 3 bytes`).
const PACKED_12BIT_IQ_BYTES: usize = 3;

/// Low 4-bit nibble mask used when splitting/combining the shared middle byte of packed 12-bit IQ.
const LOW_NIBBLE_MASK: u32 = 0x0F;

/// Signed 12-bit lower/upper saturation bounds widened to `i16` (`-2048` and `2047`).
const I12_MIN_I16: i16 = std.math.minInt(i12);
const I12_MAX_I16: i16 = std.math.maxInt(i12);

/// Cache-blocking square tile dimension for L1-friendly out-of-place matrix transpose.
const TRANSPOSE_TILE_DIM: usize = 16;

comptime {
    std.debug.assert(I12_SCALE == 2048.0);
    std.debug.assert(I12_MIN_I16 == -2048 and I12_MAX_I16 == 2047);
    std.debug.assert(I8_SCALE == 128.0 and U8_MIDPOINT == 127.5);
    std.debug.assert(PACKED_12BIT_IQ_BYTES * @bitSizeOf(u8) == IQ_COMPONENTS * @bitSizeOf(i12));
}

// =============================================================================
// Interleaved IQ <-> Planar IQ / Split Real & Imaginary
// =============================================================================

/// Deinterleave `[]const Complex(T)` into separate `re` and `im` slices via `std.simd.deinterlace(2, ...)`.
pub fn complexToSplit(comptime T: type, dst_re: []T, dst_im: []T, src: []const Complex(T)) void {
    std.debug.assert(dst_re.len == src.len and dst_im.len == src.len);
    if (comptime types.isFloat(T) or types.isInt(T)) {
        comptime std.debug.assert(@sizeOf(Complex(T)) == IQ_COMPONENTS * @sizeOf(T));
        const L = comptime types.simdWidth(T);
        const V = @Vector(L, T);
        const V2 = @Vector(IQ_COMPONENTS * L, T);
        const flat = std.mem.bytesAsSlice(T, std.mem.sliceAsBytes(src));
        var i: usize = 0;
        while (i + L <= src.len) : (i += L) {
            const re_v, const im_v = std.simd.deinterlace(IQ_COMPONENTS, loadVec(V2, flat, IQ_COMPONENTS * i));
            storeVec(V, dst_re, i, re_v);
            storeVec(V, dst_im, i, im_v);
        }
        while (i < src.len) : (i += 1) {
            dst_re[i] = src[i].re;
            dst_im[i] = src[i].im;
        }
        return;
    }
    for (dst_re, dst_im, src) |*r, *im, s| {
        r.* = s.re;
        im.* = s.im;
    }
}

/// Interleave separate `re` and `im` slices into `[]Complex(T)` via `std.simd.interlace(.{ re_v, im_v })`.
pub fn splitToComplex(comptime T: type, dst: []Complex(T), src_re: []const T, src_im: []const T) void {
    std.debug.assert(dst.len == src_re.len and dst.len == src_im.len);
    if (comptime types.isFloat(T) or types.isInt(T)) {
        comptime std.debug.assert(@sizeOf(Complex(T)) == IQ_COMPONENTS * @sizeOf(T));
        const L = comptime types.simdWidth(T);
        const V = @Vector(L, T);
        const V2 = @Vector(IQ_COMPONENTS * L, T);
        const flat = std.mem.bytesAsSlice(T, std.mem.sliceAsBytes(dst));
        var i: usize = 0;
        while (i + L <= dst.len) : (i += L) {
            const re_v = loadVec(V, src_re, i);
            const im_v = loadVec(V, src_im, i);
            storeVec(V2, flat, IQ_COMPONENTS * i, std.simd.interlace(.{ re_v, im_v }));
        }
        while (i < dst.len) : (i += 1) {
            dst[i] = Complex(T).init(src_re[i], src_im[i]);
        }
        return;
    }
    for (dst, src_re, src_im) |*d, r, im| d.* = Complex(T).init(r, im);
}

/// Convert interleaved IQ `[]const Complex(T)` to planar IQ `PlanarComplex(T)`.
pub fn interleavedToPlanar(comptime T: type, dst: PlanarComplex(T), src: []const Complex(T)) void {
    std.debug.assert(dst.len() == src.len);
    complexToSplit(T, dst.re, dst.im, src);
}

/// Convert planar IQ `PlanarComplexConst(T)` to interleaved IQ `[]Complex(T)`.
pub fn planarToInterleaved(comptime T: type, dst: []Complex(T), src: PlanarComplexConst(T)) void {
    std.debug.assert(dst.len == src.len());
    splitToComplex(T, dst, src.re, src.im);
}

// =============================================================================
// Integer <-> Float & Fixed-Point Conversions
// =============================================================================

/// Convert signed or unsigned integer slice `[]const IntT` to float `[]FloatT`.
pub fn intToFloat(comptime IntT: type, comptime FloatT: type, dst: []FloatT, src: []const IntT) void {
    std.debug.assert(dst.len == src.len);
    comptime std.debug.assert(types.isInt(IntT) and types.isFloat(FloatT));
    const L = comptime types.simdWidth(FloatT);
    const VI = @Vector(L, IntT);
    const VF = @Vector(L, FloatT);
    var i: usize = 0;
    while (i + L <= src.len) : (i += L) {
        const vi = loadVec(VI, src, i);
        storeVec(VF, dst, i, @floatFromInt(vi));
    }
    while (i < src.len) : (i += 1) dst[i] = @floatFromInt(src[i]);
}

/// Convert integer slice to scaled float: `dst[i] = (FloatT(src[i]) + offset) * gain`.
pub fn intToFloatScaled(
    comptime IntT: type,
    comptime FloatT: type,
    dst: []FloatT,
    src: []const IntT,
    offset: FloatT,
    gain: FloatT,
) void {
    std.debug.assert(dst.len == src.len);
    comptime std.debug.assert(types.isInt(IntT) and types.isFloat(FloatT));
    const L = comptime types.simdWidth(FloatT);
    const VI = @Vector(L, IntT);
    const VF = @Vector(L, FloatT);
    const v_off: VF = @splat(offset);
    const v_gain: VF = @splat(gain);
    var i: usize = 0;
    while (i + L <= src.len) : (i += L) {
        const vf: VF = @floatFromInt(loadVec(VI, src, i));
        storeVec(VF, dst, i, (vf + v_off) * v_gain);
    }
    while (i < src.len) : (i += 1) {
        dst[i] = (@as(FloatT, @floatFromInt(src[i])) + offset) * gain;
    }
}

/// Normalize signed `i16` samples to `[-1, 1)` (`x / 2^15`).
pub fn i16ToFloatNorm(comptime FloatT: type, dst: []FloatT, src: []const i16) void {
    std.debug.assert(dst.len == src.len);
    intToFloatScaled(i16, FloatT, dst, src, 0.0, @as(FloatT, @floatCast(Q15_INV_SCALE)));
}

/// Normalize signed `i8` samples to `[-1, 1)` (`x / 2^7`).
pub fn i8ToFloatNorm(comptime FloatT: type, dst: []FloatT, src: []const i8) void {
    std.debug.assert(dst.len == src.len);
    intToFloatScaled(i8, FloatT, dst, src, 0.0, @as(FloatT, @floatCast(I8_INV_SCALE)));
}

/// Center and normalize unsigned `u8` (RTL-SDR style) samples to `[-1, 1]` (`(x - 127.5) / 127.5`).
pub fn u8ToFloatCentered(comptime FloatT: type, dst: []FloatT, src: []const u8) void {
    std.debug.assert(dst.len == src.len);
    intToFloatScaled(u8, FloatT, dst, src, @as(FloatT, @floatCast(-U8_MIDPOINT)), @as(FloatT, @floatCast(U8_INV_HALF_RANGE)));
}

/// NaN-safe saturating float-to-integer conversion with scale factor (`round(x * gain)` clamped).
pub fn floatToIntSat(
    comptime FloatT: type,
    comptime IntT: type,
    dst: []IntT,
    src: []const FloatT,
    gain: FloatT,
) void {
    std.debug.assert(dst.len == src.len);
    comptime std.debug.assert(types.isFloat(FloatT) and types.isInt(IntT));
    for (dst, src) |*d, s| {
        d.* = std.math.lossyCast(IntT, @round(s * gain));
    }
}

/// Convert `Q15` slice to float `[]FloatT`.
pub fn q15ToFloat(comptime FloatT: type, dst: []FloatT, src: []const Q15) void {
    std.debug.assert(dst.len == src.len);
    comptime std.debug.assert(@sizeOf(Q15) == @sizeOf(i16));
    const raw = std.mem.bytesAsSlice(i16, std.mem.sliceAsBytes(src));
    i16ToFloatNorm(FloatT, dst, raw);
}

/// Convert float `[]const FloatT` to saturating `[]Q15`.
pub fn floatToQ15(comptime FloatT: type, dst: []Q15, src: []const FloatT) void {
    std.debug.assert(dst.len == src.len);
    comptime std.debug.assert(types.isFloat(FloatT));
    for (dst, src) |*d, s| d.* = Q15.fromFloat(FloatT, s);
}

/// Convert `Q31` slice to float `[]FloatT`.
pub fn q31ToFloat(comptime FloatT: type, dst: []FloatT, src: []const Q31) void {
    std.debug.assert(dst.len == src.len);
    comptime std.debug.assert(@sizeOf(Q31) == @sizeOf(i32));
    const raw = std.mem.bytesAsSlice(i32, std.mem.sliceAsBytes(src));
    intToFloatScaled(i32, FloatT, dst, raw, 0.0, @as(FloatT, @floatCast(Q31_INV_SCALE)));
}

/// Convert float `[]const FloatT` to saturating `[]Q31`.
pub fn floatToQ31(comptime FloatT: type, dst: []Q31, src: []const FloatT) void {
    std.debug.assert(dst.len == src.len);
    comptime std.debug.assert(types.isFloat(FloatT));
    for (dst, src) |*d, s| d.* = Q31.fromFloat(FloatT, s);
}

/// Promote `Q15` slice to `Q31` (`raw << 16`).
pub fn q15ToQ31(dst: []Q31, src: []const Q15) void {
    std.debug.assert(dst.len == src.len);
    for (dst, src) |*d, s| d.* = s.toQ31();
}

/// Narrow `Q31` slice to `Q15` with rounding and saturation.
pub fn q31ToQ15(dst: []Q15, src: []const Q31) void {
    std.debug.assert(dst.len == src.len);
    for (dst, src) |*d, s| d.* = s.toQ15();
}

/// Scale signed or unsigned fixed-point integer buffer by shift `shift`
/// (`>0`: saturating left shift; `<0`: rounded right shift using half-toward-+infinity
/// tie breaking `floor((v + 2^(r-1)) / 2^r)` evaluated in a widened integer to prevent
/// carry loss on maximum-magnitude inputs).
pub fn scaleFixed(comptime IntT: type, dst: []IntT, src: []const IntT, shift: i8) void {
    std.debug.assert(dst.len == src.len);
    comptime std.debug.assert(types.isInt(IntT) and @bitSizeOf(IntT) > 0);
    const info = @typeInfo(IntT).int;
    const bits = info.bits;
    const ShT = std.math.Log2Int(IntT);
    if (shift == 0) {
        if (dst.ptr != src.ptr) @memcpy(dst, src);
        return;
    }
    if (shift > 0) {
        const s: u8 = @intCast(shift);
        if (s >= bits) {
            for (dst, src) |*d, v| {
                if (v > 0) {
                    d.* = std.math.maxInt(IntT);
                } else if (comptime info.signedness == .signed) {
                    d.* = if (v < 0) std.math.minInt(IntT) else 0;
                } else {
                    d.* = 0;
                }
            }
            return;
        }
        const sh: ShT = @intCast(s);
        for (dst, src) |*d, v| d.* = v <<| sh;
    } else {
        const r: u8 = @intCast(-@as(i16, shift));
        if ((comptime info.signedness == .signed) and r >= bits) {
            @memset(dst, 0);
            return;
        }
        if ((comptime info.signedness == .unsigned) and r > bits) {
            @memset(dst, 0);
            return;
        }
        // Widen by 1 bit so `v + 2^(r-1)` never overflows before the arithmetic right shift.
        const WideT = @Int(info.signedness, bits + 1);
        const WideShT = std.math.Log2Int(WideT);
        const sh: WideShT = @intCast(r);
        const half: WideT = @as(WideT, 1) << @intCast(r - 1);
        for (dst, src) |*d, v| {
            d.* = @intCast((@as(WideT, v) + half) >> sh);
        }
    }
}

// =============================================================================
// IQ Swapping, Byte Swapping, Packed 12-Bit IQ Unpacking
// =============================================================================

/// Swap I and Q components: `dst[i] = { src[i].im, src[i].re }` (safe in-place, SIMD deinterlace/interlace).
pub fn swapIq(comptime T: type, dst: []Complex(T), src: []const Complex(T)) void {
    std.debug.assert(dst.len == src.len);
    if (comptime types.isFloat(T) or types.isInt(T)) {
        comptime std.debug.assert(@sizeOf(Complex(T)) == IQ_COMPONENTS * @sizeOf(T));
        const L = comptime types.simdWidth(T);
        const V2 = @Vector(IQ_COMPONENTS * L, T);
        const df = std.mem.bytesAsSlice(T, std.mem.sliceAsBytes(dst));
        const sf = std.mem.bytesAsSlice(T, std.mem.sliceAsBytes(src));
        var i: usize = 0;
        while (i + L <= dst.len) : (i += L) {
            const re_v, const im_v = std.simd.deinterlace(IQ_COMPONENTS, loadVec(V2, sf, IQ_COMPONENTS * i));
            storeVec(V2, df, IQ_COMPONENTS * i, std.simd.interlace(.{ im_v, re_v }));
        }
        while (i < dst.len) : (i += 1) {
            const tmp = src[i];
            dst[i] = Complex(T).init(tmp.im, tmp.re);
        }
        return;
    }
    for (dst, src) |*d, s| d.* = Complex(T).init(s.im, s.re);
}

/// In-place IQ component swap.
pub fn swapIqInPlace(comptime T: type, data: []Complex(T)) void {
    swapIq(T, data, data);
}

/// Vectorized byte swap (`@byteSwap`) for 16/32/64-bit integer slices (safe in-place).
pub fn byteSwapSlice(comptime IntT: type, dst: []IntT, src: []const IntT) void {
    std.debug.assert(dst.len == src.len);
    comptime std.debug.assert(types.isInt(IntT));
    const L = comptime types.simdWidth(IntT);
    const V = @Vector(L, IntT);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        storeVec(V, dst, i, @byteSwap(loadVec(V, src, i)));
    }
    while (i < dst.len) : (i += 1) dst[i] = @byteSwap(src[i]);
}

/// Unpack little-endian packed 12-bit signed IQ bytes (3 bytes = 1 IQ pair: I in low 12 bits,
/// Q in high 12 bits of the 24-bit word) into sign-extended `[]Complex(i16)` in `[-2048, 2047]`.
/// Returns number of IQ pairs unpacked.
///
/// ```zig
/// const dsp = libexact.dsp;
/// const src = [_]dsp.Ci16{ dsp.Ci16.init(-2048, 2047), dsp.Ci16.init(123, -456) };
/// var raw: [6]u8 = undefined;
/// var out: [2]dsp.Ci16 = undefined;
/// try std.testing.expectEqual(@as(usize, 6), dsp.convert.pack12BitIqLe(&raw, &src));
/// try std.testing.expectEqual(@as(usize, 2), dsp.convert.unpack12BitIqLeI16(&out, &raw));
/// try std.testing.expectEqualSlices(dsp.Ci16, &src, &out);
/// ```
pub fn unpack12BitIqLeI16(dst: []Complex(i16), packed_bytes: []const u8) usize {
    const n_pairs = @min(dst.len, packed_bytes.len / PACKED_12BIT_IQ_BYTES);
    for (0..n_pairs) |k| {
        const base = PACKED_12BIT_IQ_BYTES * k;
        const b0: u32 = packed_bytes[base];
        const b1: u32 = packed_bytes[base + 1];
        const b2: u32 = packed_bytes[base + 2];
        const i_u12: u12 = @truncate(b0 | ((b1 & LOW_NIBBLE_MASK) << 8));
        const q_u12: u12 = @truncate((b1 >> 4) | (b2 << 4));
        const i_s12: i12 = @bitCast(i_u12);
        const q_s12: i12 = @bitCast(q_u12);
        dst[k] = Complex(i16).init(@as(i16, i_s12), @as(i16, q_s12));
    }
    return n_pairs;
}

/// Unpack little-endian packed 12-bit signed IQ bytes directly into normalized `[]Complex(FloatT)` (`x / I12_SCALE`).
pub fn unpack12BitIqLeFloat(comptime FloatT: type, dst: []Complex(FloatT), packed_bytes: []const u8) usize {
    comptime std.debug.assert(types.isFloat(FloatT));
    const n_pairs = @min(dst.len, packed_bytes.len / PACKED_12BIT_IQ_BYTES);
    const inv: FloatT = @floatCast(I12_INV_SCALE);
    for (0..n_pairs) |k| {
        const base = PACKED_12BIT_IQ_BYTES * k;
        const b0: u32 = packed_bytes[base];
        const b1: u32 = packed_bytes[base + 1];
        const b2: u32 = packed_bytes[base + 2];
        const i_s12: i12 = @bitCast(@as(u12, @truncate(b0 | ((b1 & LOW_NIBBLE_MASK) << 8))));
        const q_s12: i12 = @bitCast(@as(u12, @truncate((b1 >> 4) | (b2 << 4))));
        dst[k] = Complex(FloatT).init(@as(FloatT, @floatFromInt(i_s12)) * inv, @as(FloatT, @floatFromInt(q_s12)) * inv);
    }
    return n_pairs;
}

/// Unpack big-endian packed 12-bit signed IQ bytes (3 bytes = 1 IQ pair: `I = (b0<<4)|(b1>>4)`, `Q = ((b1&0xF)<<8)|b2`).
pub fn unpack12BitIqBeI16(dst: []Complex(i16), packed_bytes: []const u8) usize {
    const n_pairs = @min(dst.len, packed_bytes.len / PACKED_12BIT_IQ_BYTES);
    for (0..n_pairs) |k| {
        const base = PACKED_12BIT_IQ_BYTES * k;
        const b0: u32 = packed_bytes[base];
        const b1: u32 = packed_bytes[base + 1];
        const b2: u32 = packed_bytes[base + 2];
        const i_s12: i12 = @bitCast(@as(u12, @truncate((b0 << 4) | (b1 >> 4))));
        const q_s12: i12 = @bitCast(@as(u12, @truncate(((b1 & LOW_NIBBLE_MASK) << 8) | b2)));
        dst[k] = Complex(i16).init(@as(i16, i_s12), @as(i16, q_s12));
    }
    return n_pairs;
}

/// Pack clamped 12-bit signed IQ pairs (`[std.math.minInt(i12), std.math.maxInt(i12)]`) into
/// little-endian 3-byte format. Returns number of bytes written (`3 * n_pairs`).
pub fn pack12BitIqLe(dst_bytes: []u8, src: []const Complex(i16)) usize {
    const n_pairs = @min(src.len, dst_bytes.len / PACKED_12BIT_IQ_BYTES);
    for (0..n_pairs) |k| {
        const ic: i12 = @intCast(std.math.clamp(src[k].re, I12_MIN_I16, I12_MAX_I16));
        const qc: i12 = @intCast(std.math.clamp(src[k].im, I12_MIN_I16, I12_MAX_I16));
        const iu: u12 = @bitCast(ic);
        const qu: u12 = @bitCast(qc);
        const base = PACKED_12BIT_IQ_BYTES * k;
        dst_bytes[base] = @truncate(iu);
        dst_bytes[base + 1] = @as(u8, @truncate(iu >> 8)) | (@as(u8, @truncate(qu & @as(u12, LOW_NIBBLE_MASK))) << 4);
        dst_bytes[base + 2] = @truncate(qu >> 4);
    }
    return n_pairs * PACKED_12BIT_IQ_BYTES;
}

// =============================================================================
// Gather, Scatter, Shuffle/Permute, Matrix Transpose, Strided Access
// =============================================================================

/// Bounds-checked out-of-place gather: `dst[i] = src[indices[i]]`.
///
/// Requires `dst` and `src` to reference disjoint (non-overlapping) memory ranges;
/// in-place aliasing produces read-after-write hazards and is not supported.
/// Returns `error.IndexOutOfBounds` without modifying `dst` if any index >= `src.len`.
pub fn gather(comptime T: type, dst: []T, src: []const T, indices: []const usize) error{IndexOutOfBounds}!void {
    std.debug.assert(dst.len == indices.len);
    for (indices) |idx| {
        if (idx >= src.len) return error.IndexOutOfBounds;
    }
    for (dst, indices) |*d, idx| d.* = src[idx];
}

/// Bounds-checked out-of-place scatter: `dst[indices[i]] = src[i]`.
///
/// Requires `dst` and `src` to reference disjoint (non-overlapping) memory ranges;
/// in-place aliasing produces read-after-write hazards and is not supported.
/// Returns `error.IndexOutOfBounds` without modifying `dst` if any index >= `dst.len`.
pub fn scatter(comptime T: type, dst: []T, src: []const T, indices: []const usize) error{IndexOutOfBounds}!void {
    std.debug.assert(src.len == indices.len);
    for (indices) |idx| {
        if (idx >= dst.len) return error.IndexOutOfBounds;
    }
    for (src, indices) |s, idx| dst[idx] = s;
}

/// Out-of-place permutation `dst[i] = src[perm[i]]` (alias for bounds-checked `gather`).
///
/// Requires `dst` and `src` to reference disjoint (non-overlapping) memory ranges.
pub fn permute(comptime T: type, dst: []T, src: []const T, perm: []const usize) error{IndexOutOfBounds}!void {
    try gather(T, dst, src, perm);
}

/// Reverse slice in-place.
pub fn reverseSlice(comptime T: type, data: []T) void {
    std.mem.reverse(T, data);
}

/// Rotate slice left by `k` elements in-place.
pub fn rotateLeft(comptime T: type, data: []T, k: usize) void {
    if (data.len <= 1) return;
    std.mem.rotate(T, data, k % data.len);
}

/// Rotate slice right by `k` elements in-place.
pub fn rotateRight(comptime T: type, data: []T, k: usize) void {
    if (data.len <= 1) return;
    const shift = k % data.len;
    if (shift == 0) return;
    std.mem.rotate(T, data, data.len - shift);
}

/// Cache-blocked out-of-place matrix transpose: `src` is `rows x cols` row-major,
/// `dst` is `cols x rows` row-major.
///
/// Requires `dst` and `src` to reference disjoint (non-overlapping) memory ranges.
pub fn transposeMatrix(comptime T: type, dst: []T, src: []const T, rows: usize, cols: usize) void {
    std.debug.assert(src.len == rows * cols and dst.len == rows * cols);
    var r0: usize = 0;
    while (r0 < rows) : (r0 += TRANSPOSE_TILE_DIM) {
        const r_end = @min(r0 + TRANSPOSE_TILE_DIM, rows);
        var c0: usize = 0;
        while (c0 < cols) : (c0 += TRANSPOSE_TILE_DIM) {
            const c_end = @min(c0 + TRANSPOSE_TILE_DIM, cols);
            for (r0..r_end) |r| {
                const src_row = r * cols;
                for (c0..c_end) |c| {
                    dst[c * rows + r] = src[src_row + c];
                }
            }
        }
    }
}

/// Strided load: `dst[i] = src[i * stride]` (`stride >= 1`).
pub fn loadStrided(comptime T: type, dst: []T, src: []const T, stride: usize) void {
    std.debug.assert(stride >= 1);
    if (dst.len == 0) return;
    std.debug.assert((dst.len - 1) * stride < src.len);
    for (dst, 0..) |*d, i| d.* = src[i * stride];
}

/// Strided store: `dst[i * stride] = src[i]` (`stride >= 1`).
pub fn storeStrided(comptime T: type, dst: []T, src: []const T, stride: usize) void {
    std.debug.assert(stride >= 1);
    if (src.len == 0) return;
    std.debug.assert((src.len - 1) * stride < dst.len);
    for (src, 0..) |s, i| dst[i * stride] = s;
}

// =============================================================================
// Fused Conversion, Scaling, and DC Removal
// =============================================================================

/// Streaming stateful DC-removal + conversion filter for real or complex raw integer samples.
/// Removes DC using an exponential moving average (`dc = (1 - alpha)*dc + alpha*x`).
pub fn DcConvertState(comptime FloatT: type) type {
    comptime std.debug.assert(types.isFloat(FloatT));
    return struct {
        const Self = @This();

        /// Default EMA forgetting factor (~1000-sample time constant).
        pub const DEFAULT_ALPHA: f64 = 1e-3;

        dc_re: f64 = 0.0,
        dc_im: f64 = 0.0,
        alpha: f64 = DEFAULT_ALPHA,

        pub fn init(alpha: f64) Self {
            const safe_alpha = if (std.math.isNan(alpha)) 0.0 else std.math.clamp(alpha, 0.0, 1.0);
            return .{ .alpha = safe_alpha };
        }

        pub fn reset(self: *Self) void {
            self.dc_re = 0.0;
            self.dc_im = 0.0;
        }
    };
}

/// Fused integer-to-float conversion + offset/scale + block-mean DC removal for real slices.
/// Returns the estimated and subtracted DC offset.
pub fn convertScaleRemoveDcReal(
    comptime IntT: type,
    comptime FloatT: type,
    dst: []FloatT,
    src: []const IntT,
    offset: FloatT,
    gain: FloatT,
) FloatT {
    std.debug.assert(dst.len == src.len);
    comptime std.debug.assert(types.isInt(IntT) and types.isFloat(FloatT));
    if (src.len == 0) return 0;
    var acc: f64 = 0.0;
    for (dst, src) |*d, s| {
        const v: FloatT = (@as(FloatT, @floatFromInt(s)) + offset) * gain;
        d.* = v;
        acc += @floatCast(v);
    }
    const dc: FloatT = @floatCast(acc / @as(f64, @floatFromInt(src.len)));
    const L = comptime types.simdWidth(FloatT);
    const V = @Vector(L, FloatT);
    const vdc: V = @splat(dc);
    var i: usize = 0;
    while (i + L <= dst.len) : (i += L) {
        storeVec(V, dst, i, loadVec(V, dst, i) - vdc);
    }
    while (i < dst.len) : (i += 1) dst[i] -= dc;
    return dc;
}

/// Fused interleaved integer IQ -> float Complex conversion + offset/scale + streaming EMA DC removal.
pub fn convertScaleRemoveDcComplex(
    comptime IntT: type,
    comptime FloatT: type,
    dst: []Complex(FloatT),
    src: []const Complex(IntT),
    offset: FloatT,
    gain: FloatT,
    dc_state: *DcConvertState(FloatT),
) void {
    std.debug.assert(dst.len == src.len);
    comptime std.debug.assert(types.isInt(IntT) and types.isFloat(FloatT));
    const alpha = dc_state.alpha;
    const one_minus_a = 1.0 - alpha;
    var dcr = dc_state.dc_re;
    var dci = dc_state.dc_im;
    for (dst, src) |*d, s| {
        const r: f64 = (@as(f64, @floatFromInt(s.re)) + @as(f64, @floatCast(offset))) * @as(f64, @floatCast(gain));
        const im: f64 = (@as(f64, @floatFromInt(s.im)) + @as(f64, @floatCast(offset))) * @as(f64, @floatCast(gain));
        dcr = one_minus_a * dcr + alpha * r;
        dci = one_minus_a * dci + alpha * im;
        d.* = Complex(FloatT).init(@floatCast(r - dcr), @floatCast(im - dci));
    }
    dc_state.dc_re = dcr;
    dc_state.dc_im = dci;
}

test "convert: interleaved/planar, int<->float, 12-bit IQ, swap, byteSwap, transpose, gather/scatter, DC" {
    // Interleaved <-> Planar round-trip with odd length
    var iq: [19]types.Cf32 = undefined;
    var re: [19]f32 = undefined;
    var im: [19]f32 = undefined;
    var iq_rt: [19]types.Cf32 = undefined;
    for (0..19) |i| iq[i] = types.Cf32.init(@floatFromInt(i), -@as(f32, @floatFromInt(i)) * 2.0);
    interleavedToPlanar(f32, .{ .re = &re, .im = &im }, &iq);
    planarToInterleaved(f32, &iq_rt, .{ .re = &re, .im = &im });
    try std.testing.expectEqualSlices(types.Cf32, &iq, &iq_rt);

    // Swap IQ twice == identity
    swapIqInPlace(f32, &iq_rt);
    try std.testing.expectEqual(iq[5].im, iq_rt[5].re);
    swapIqInPlace(f32, &iq_rt);
    try std.testing.expectEqualSlices(types.Cf32, &iq, &iq_rt);

    // Packed 12-bit LE round-trip across negative & positive extremes
    const pairs = [_]types.Ci16{
        types.Ci16.init(std.math.minInt(i12), std.math.maxInt(i12)),
        types.Ci16.init(0, -1),
        types.Ci16.init(1234, -567),
        types.Ci16.init(-1000, 1000),
    };
    var packed_buf: [12]u8 = undefined;
    const written = pack12BitIqLe(&packed_buf, &pairs);
    try std.testing.expectEqual(@as(usize, 12), written);
    var unpacked: [4]types.Ci16 = undefined;
    try std.testing.expectEqual(@as(usize, 4), unpack12BitIqLeI16(&unpacked, &packed_buf));
    try std.testing.expectEqualSlices(types.Ci16, &pairs, &unpacked);

    var unpacked_f: [4]types.Cf32 = undefined;
    try std.testing.expectEqual(@as(usize, 4), unpack12BitIqLeFloat(f32, &unpacked_f, &packed_buf));
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), unpacked_f[0].re, 1e-6);

    // Byte swap round-trip
    var u16s = [_]u16{ 0x0102, 0xABCD, 0x1234, 0xFF00, 0x00FF };
    var u16_sw: [5]u16 = undefined;
    byteSwapSlice(u16, &u16_sw, &u16s);
    try std.testing.expectEqual(@as(u16, 0x0201), u16_sw[0]);
    byteSwapSlice(u16, &u16_sw, &u16_sw);
    try std.testing.expectEqualSlices(u16, &u16s, &u16_sw);

    // Saturating float->int with NaN and Inf
    const fvals = [_]f32{ -1e9, 0.0, 127.6, std.math.nan(f32), std.math.inf(f32) };
    var ivals: [5]i8 = undefined;
    floatToIntSat(f32, i8, &ivals, &fvals, 1.0);
    try std.testing.expectEqualSlices(i8, &.{ -128, 0, 127, 0, 127 }, &ivals);

    // Matrix transpose
    const mat = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var mat_t: [6]f32 = undefined;
    transposeMatrix(f32, &mat_t, &mat, 2, 3);
    try std.testing.expectEqualSlices(f32, &.{ 1, 4, 2, 5, 3, 6 }, &mat_t);

    // Gather & scatter
    var gdst: [3]f32 = undefined;
    try gather(f32, &gdst, &mat, &.{ 5, 0, 2 });
    try std.testing.expectEqualSlices(f32, &.{ 6, 1, 3 }, &gdst);
    try std.testing.expectError(error.IndexOutOfBounds, gather(f32, &gdst, &mat, &.{ 0, 99, 1 }));

    // Fused convert + scale + DC removal
    const raw_u8 = [_]u8{ 200, 200, 200, 200, 200, 200, 200, 200 };
    var f_dc: [8]f32 = undefined;
    _ = convertScaleRemoveDcReal(u8, f32, &f_dc, &raw_u8, @floatCast(-U8_MIDPOINT), @floatCast(U8_INV_HALF_RANGE));
    for (f_dc) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.0), v, 1e-6);

    // scaleFixed rounded right-shift carries cleanly across max values & unsigned shift == -bits
    const s16_in = [_]i16{ 32767, -32768, 32766, -32767 };
    var s16_out: [4]i16 = undefined;
    scaleFixed(i16, &s16_out, &s16_in, -1);
    try std.testing.expectEqualSlices(i16, &.{ 16384, -16384, 16383, -16383 }, &s16_out);
    scaleFixed(i16, &s16_out, &s16_in, -15);
    try std.testing.expectEqualSlices(i16, &.{ 1, -1, 1, -1 }, &s16_out);
    scaleFixed(i16, &s16_out, &s16_in, -16);
    try std.testing.expectEqualSlices(i16, &.{ 0, 0, 0, 0 }, &s16_out);

    const u8_in = [_]u8{ 0, 127, 128, 255 };
    var u8_out: [4]u8 = undefined;
    scaleFixed(u8, &u8_out, &u8_in, -8);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 1, 1 }, &u8_out);
    scaleFixed(u8, &u8_out, &u8_in, -1);
    try std.testing.expectEqualSlices(u8, &.{ 0, 64, 64, 128 }, &u8_out);
    scaleFixed(u8, &u8_out, &u8_in, -9);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0 }, &u8_out);
}
