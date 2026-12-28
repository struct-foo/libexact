//! Authoritative Published Standard Reference & Known-Answer Test (KAT) Suite
//! for `libexact` Exact Arithmetic, Lattice Reduction, and SIMD DSP Primitives.
//!
//! Validates every major subsystem against published mathematical tables, RFCs,
//! NIST / ISO / SEC standards, and seminal DSP / numerical linear algebra papers:
//!
//!  1. **NIST FIPS 180-4 / CAVP SHA-256** (`sha256Compress1x`, `sha256Compress2x`, `sha256CompressScalar`)
//!     - https://doi.org/10.6028/NIST.FIPS.180-4
//!     - https://csrc.nist.gov/projects/cryptographic-algorithm-validation-program/secure-hashing
//!  2. **Greg Cook's RevEng CRC Catalogue** (`dsp.bits.CrcRuntime`, `dsp.bits.Crc32`, `dsp.bits.CrcGeneric`)
//!     - https://reveng.sourceforge.io/crc-catalogue/
//!  3. **ISO/IEC 18004 QR Code Version 1-M RS(26, 16) & NIST FIPS 197 GF(2^8)** (`dsp.bits.Gf256`, `rsEncode`, `rsDecodeInPlace`)
//!     - https://www.iso.org/standard/62021.html
//!     - https://www.thonky.com/qr-code-tutorial/error-correction-coding
//!     - https://doi.org/10.6028/NIST.FIPS.197
//!  4. **NIST DLMF §10.2 / §10.21 / §10.25 / §10.40 & Abramowitz & Stegun Tables 9.1 & 9.8** (`dsp.window.besselI0`, `besselI1`, `besselJ0`)
//!     - https://dlmf.nist.gov/10.25
//!     - https://dlmf.nist.gov/10.40
//!     - https://dlmf.nist.gov/10.2
//!     - https://dlmf.nist.gov/10.21
//!  5. **NIST StRD Univariate Accuracy (`NumAcc1`, `NumAcc2`, `NumAcc3`) & Order Statistics** (`dsp.spectral`)
//!     - https://www.itl.nist.gov/div898/strd/univ/numacc1.html
//!     - https://www.itl.nist.gov/div898/strd/univ/numacc2.html
//!     - https://www.itl.nist.gov/div898/strd/univ/numacc3.html
//!  6. **FFTW / Cooley-Tukey / Bluestein / Goertzel / Sliding DFT Analytical Suite** (`dsp.fft`, `dsp.advanced`, `dsp.fused`)
//!     - https://doi.org/10.2307/2003354
//!     - https://doi.org/10.1109/TAU.1970.1162132
//!     - https://doi.org/10.1109/JPROC.2004.840301
//!     - https://www.fftw.org/
//!     - https://doi.org/10.2307/2308041
//!     - https://doi.org/10.1109/MSP.2003.1184347
//!  7. **Harris (1978) Table 1 Windows, ISO 18431-2 Flat-Top & Daubechies (1992) Wavelets** (`dsp.window`, `dsp.advanced`)
//!     - https://doi.org/10.1109/PROC.1978.10837
//!     - https://doi.org/10.1137/1.9781611970104
//!  8. **Golub & Van Loan / LAPACK / NIST Matrix Market Classical Matrix Benchmarks** (`dsp.linalg`)
//!     - https://doi.org/10.56021/9781421407944
//!     - https://doi.org/10.1137/1.9780898719604
//!     - https://math.nist.gov/MatrixMarket/
//!  9. **SDR / DSP Analytical Reference Tests (Hogenauer CIC, RBJ Biquad, PFB, FM, Moose CFO, EVM, Barker-13, 12-bit IQ)**
//!     - https://doi.org/10.1109/TASSP.1981.1163535
//!     - https://www.w3.org/TR/audio-eq-cookbook/
//!     - https://doi.org/10.1109/26.328961
//! 10. **SEC 2 / NIST FIPS 186-5 / RFC 7748 / RFC 8032 / EIP-196 Curves, Crandall RNS, BinaryFuse8 & Gauss/LLL Lattices**
//!     - https://doi.org/10.6028/NIST.FIPS.186-5
//!     - https://www.secg.org/sec2-v2.pdf
//!     - https://www.rfc-editor.org/rfc/rfc7748
//!     - https://www.rfc-editor.org/rfc/rfc8032
//!     - https://eips.ethereum.org/EIPS/eip-196
//!     - https://doi.org/10.1007/BF01457454
//!     - https://doi.org/10.1016/0196-6774(91)90033-U
//!     - https://doi.org/10.1145/3510449

const std = @import("std");
const libexact = @import("libexact");

const dsp = libexact.dsp;
const Cf32 = dsp.Cf32;
const Cf64 = dsp.Cf64;
const Ci16 = dsp.Ci16;

// =============================================================================
// Shared Helper Utilities (Zero Large Stack Allocations, Safety-Audit Clean)
// =============================================================================

/// FIPS 180-4 §5.1.1 padding + multi-block SHA-256 compression using `sha256Compress1x`.
fn sha256Hash1x(msg: []const u8, use_hw: bool) [32]u8 {
    var state: [8]u32 = libexact.SHA256_IV;
    var blk: [64]u8 = undefined;

    var off: usize = 0;
    while (off + 64 <= msg.len) : (off += 64) {
        @memcpy(&blk, msg[off .. off + 64]);
        var next: [8]u32 = undefined;
        libexact.sha256Compress1x(&state, &blk, &next, use_hw);
        state = next;
    }

    const rem = msg.len - off;
    @memset(&blk, 0);
    if (rem > 0) @memcpy(blk[0..rem], msg[off..]);
    blk[rem] = 0x80;

    if (rem >= 56) {
        var next: [8]u32 = undefined;
        libexact.sha256Compress1x(&state, &blk, &next, use_hw);
        state = next;
        @memset(&blk, 0);
    }

    const bit_len: u64 = @as(u64, msg.len) * 8;
    std.mem.writeInt(u64, blk[56..64], bit_len, .big);
    var final_state: [8]u32 = undefined;
    libexact.sha256Compress1x(&state, &blk, &final_state, use_hw);

    var digest: [32]u8 = undefined;
    for (0..8) |i| {
        std.mem.writeInt(u32, digest[i * 4 ..][0..4], final_state[i], .big);
    }
    return digest;
}

/// Convert 8 host-order `u32` SHA-256 state words to 32 big-endian digest bytes.
fn wordsToBytesBe(words: [8]u32) [32]u8 {
    var out: [32]u8 = undefined;
    for (0..8) |i| {
        std.mem.writeInt(u32, out[i * 4 ..][0..4], words[i], .big);
    }
    return out;
}

/// Build a padded single 64-byte FIPS 180-4 SHA-256 block for messages with `msg.len < 56`.
fn padSingleBlockSha256(msg: []const u8) [64]u8 {
    std.debug.assert(msg.len < 56);
    var blk: [64]u8 = @splat(0);
    if (msg.len > 0) @memcpy(blk[0..msg.len], msg);
    blk[msg.len] = 0x80;
    std.mem.writeInt(u64, blk[56..64], @as(u64, msg.len) * 8, .big);
    return blk;
}

/// Compute `base_mont^exp mod M` in Montgomery form using `SparseMont` square-and-multiply.
fn sparseMontPow(comptime Field: type, base_mont: Field.VecLimb, exp: u512) Field.VecLimb {
    var result = Field.oneMontVec();
    var base = base_mont;
    var e = exp;
    while (e > 0) : (e >>= 1) {
        if ((e & 1) == 1) {
            result = Field.mulLazy(result, base);
        }
        base = Field.sqrLazy(base);
    }
    return Field.normalize(result);
}

/// Compute exact 4x4 integer matrix determinant via cofactor expansion (i128 arithmetic).
fn det4x4(m: *const [4][4]i128) i128 {
    const det3 = struct {
        fn go(a: [3][3]i128) i128 {
            return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
                a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
                a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
        }
    }.go;

    var total: i128 = 0;
    for (0..4) |col| {
        var sub: [3][3]i128 = undefined;
        for (1..4) |r| {
            var sc: usize = 0;
            for (0..4) |c| {
                if (c == col) continue;
                sub[r - 1][sc] = m[r][c];
                sc += 1;
            }
        }
        const sign: i128 = if ((col & 1) == 0) 1 else -1;
        total += sign * m[0][col] * det3(sub);
    }
    return total;
}

// =============================================================================
// 1. NIST FIPS 180-4 / CAVP SHA-256 Official Known-Answer Test Vectors
//    References:
//      - NIST FIPS 180-4, Secure Hash Standard (SHS):
//        https://doi.org/10.6028/NIST.FIPS.180-4
//      - NIST CAVP Secure Hashing Test Vectors:
//        https://csrc.nist.gov/projects/cryptographic-algorithm-validation-program/secure-hashing
// =============================================================================

test "ref[1]: NIST FIPS 180-4 / CAVP SHA-256 official KAT vectors (1x, 2x, HW & scalar parity)" {
    const has_hw = libexact.hostFeatures().hasShaAccel();

    const Vector = struct {
        msg: []const u8,
        expected: [32]u8,
    };

    const vectors = [_]Vector{
        // Empty message "" (NIST CAVP ShortMsg Len=0)
        .{
            .msg = "",
            .expected = .{
                0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14,
                0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9, 0x24,
                0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c,
                0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
            },
        },
        // Single-block "abc" (NIST FIPS 180-4 Appendix B.1)
        .{
            .msg = "abc",
            .expected = .{
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
                0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
                0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
                0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
            },
        },
        // Two-block 56-byte message (NIST FIPS 180-4 Appendix B.2)
        .{
            .msg = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            .expected = .{
                0x24, 0x8d, 0x6a, 0x61, 0xd2, 0x06, 0x38, 0xb8,
                0xe5, 0xc0, 0x26, 0x93, 0x0c, 0x3e, 0x60, 0x39,
                0xa3, 0x3c, 0xe4, 0x59, 0x64, 0xff, 0x21, 0x67,
                0xf6, 0xec, 0xed, 0xd4, 0x19, 0xdb, 0x06, 0xc1,
            },
        },
        // Two-block 112-byte message (NIST CAVP / SHA-256 LongMsg)
        .{
            .msg = "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno" ++
                "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
            .expected = .{
                0xcf, 0x5b, 0x16, 0xa7, 0x78, 0xaf, 0x83, 0x80,
                0x03, 0x6c, 0xe5, 0x9e, 0x7b, 0x04, 0x92, 0x37,
                0x0b, 0x24, 0x9b, 0x11, 0xe8, 0xf0, 0x7a, 0x51,
                0xaf, 0xac, 0x45, 0x03, 0x7a, 0xfe, 0xe9, 0xd1,
            },
        },
    };

    for (vectors) |v| {
        const digest_scalar = sha256Hash1x(v.msg, false);
        const digest_hw = sha256Hash1x(v.msg, has_hw);
        try std.testing.expectEqualSlices(u8, &v.expected, &digest_scalar);
        try std.testing.expectEqualSlices(u8, &v.expected, &digest_hw);
    }

    // Verify 2-stream interleaved `sha256Compress2x` (both HW and scalar) and direct
    // `sha256CompressScalar` on padded "" and "abc" blocks simultaneously.
    const blk_empty = padSingleBlockSha256("");
    const blk_abc = padSingleBlockSha256("abc");

    var out_a_hw: [8]u32 = undefined;
    var out_b_hw: [8]u32 = undefined;
    var out_a_sc: [8]u32 = undefined;
    var out_b_sc: [8]u32 = undefined;
    libexact.sha256Compress2x(&libexact.SHA256_IV, &blk_empty, &blk_abc, &out_a_hw, &out_b_hw, has_hw);
    libexact.sha256Compress2x(&libexact.SHA256_IV, &blk_empty, &blk_abc, &out_a_sc, &out_b_sc, false);

    try std.testing.expectEqualSlices(u8, &vectors[0].expected, &wordsToBytesBe(out_a_hw));
    try std.testing.expectEqualSlices(u8, &vectors[1].expected, &wordsToBytesBe(out_b_hw));
    try std.testing.expectEqualSlices(u8, &vectors[0].expected, &wordsToBytesBe(out_a_sc));
    try std.testing.expectEqualSlices(u8, &vectors[1].expected, &wordsToBytesBe(out_b_sc));

    // Direct word-level `sha256CompressScalar` parity on "abc"
    var words_abc: [16]u32 = undefined;
    for (&words_abc, 0..) |*w, i| {
        w.* = std.mem.readInt(u32, blk_abc[i * 4 ..][0..4], .big);
    }
    var out_direct: [8]u32 = undefined;
    libexact.sha256CompressScalar(&libexact.SHA256_IV, &words_abc, &out_direct);
    try std.testing.expectEqualSlices(u8, &vectors[1].expected, &wordsToBytesBe(out_direct));

    // Verify 2x compression chained across two blocks matches Appendix B.2 vector
    var b2_blk0: [64]u8 = @splat(0);
    @memcpy(b2_blk0[0..56], vectors[2].msg);
    b2_blk0[56] = 0x80;
    var b2_blk1: [64]u8 = @splat(0);
    std.mem.writeInt(u64, b2_blk1[56..64], 56 * 8, .big);

    var mid_a: [8]u32 = undefined;
    var mid_b: [8]u32 = undefined;
    libexact.sha256Compress2x(&libexact.SHA256_IV, &b2_blk0, &blk_abc, &mid_a, &mid_b, has_hw);
    var fin_a: [8]u32 = undefined;
    var fin_b: [8]u32 = undefined;
    libexact.sha256Compress2x(&mid_a, &b2_blk1, &b2_blk1, &fin_a, &fin_b, has_hw);
    try std.testing.expectEqualSlices(u8, &vectors[2].expected, &wordsToBytesBe(fin_a));
    try std.testing.expectEqualSlices(u8, &vectors[2].expected, &wordsToBytesBe(fin_b));
}

// =============================================================================
// 2. Greg Cook's RevEng Catalogue of Parametrised CRC Algorithms Check Values
//    Reference:
//      - Greg Cook, Catalogue of Parametrised CRC Algorithms (input "123456789"):
//        https://reveng.sourceforge.io/crc-catalogue/
// =============================================================================

test "ref[2]: Greg Cook RevEng CRC Catalogue check values (CRC-8, CRC-16, CRC-32, CRC-32C, CRC-64)" {
    const bits = dsp.bits;
    const check_input = "123456789";

    const CrcCase = struct {
        name: []const u8,
        cfg: bits.CrcConfig,
        expected: u64,
    };

    const cases = [_]CrcCase{
        .{
            .name = "CRC-8/SMBUS",
            .cfg = .{ .width = 8, .poly = 0x07, .init = 0x00, .reflect_in = false, .reflect_out = false, .xor_out = 0x00 },
            .expected = 0xF4,
        },
        .{
            .name = "CRC-16/CCITT-FALSE",
            .cfg = .{ .width = 16, .poly = 0x1021, .init = 0xFFFF, .reflect_in = false, .reflect_out = false, .xor_out = 0x0000 },
            .expected = 0x29B1,
        },
        .{
            .name = "CRC-16/XMODEM",
            .cfg = .{ .width = 16, .poly = 0x1021, .init = 0x0000, .reflect_in = false, .reflect_out = false, .xor_out = 0x0000 },
            .expected = 0x31C3,
        },
        .{
            .name = "CRC-16/MODBUS",
            .cfg = .{ .width = 16, .poly = 0x8005, .init = 0xFFFF, .reflect_in = true, .reflect_out = true, .xor_out = 0x0000 },
            .expected = 0x4B37,
        },
        .{
            .name = "CRC-32/ISO-HDLC",
            .cfg = .{ .width = 32, .poly = 0x04C11DB7, .init = 0xFFFFFFFF, .reflect_in = true, .reflect_out = true, .xor_out = 0xFFFFFFFF },
            .expected = 0xCBF43926,
        },
        .{
            .name = "CRC-32C/ISCSI",
            .cfg = .{ .width = 32, .poly = 0x1EDC6F41, .init = 0xFFFFFFFF, .reflect_in = true, .reflect_out = true, .xor_out = 0xFFFFFFFF },
            .expected = 0xE3069283,
        },
        .{
            .name = "CRC-64/ECMA-182",
            .cfg = .{ .width = 64, .poly = 0x42F0E1EBA9EA3693, .init = 0x0, .reflect_in = false, .reflect_out = false, .xor_out = 0x0 },
            .expected = 0x6C40DF5F0B497347,
        },
    };

    for (cases) |c| {
        const engine = bits.CrcRuntime.init(c.cfg);
        const got_single = engine.compute(check_input);
        try std.testing.expectEqual(c.expected, got_single);

        // Verify streaming incremental update parity across arbitrary chunk boundaries
        var st = engine.start();
        st = engine.update(st, check_input[0..4]);
        st = engine.update(st, check_input[4..7]);
        st = engine.update(st, check_input[7..9]);
        const got_stream = engine.finish(st);
        try std.testing.expectEqual(c.expected, got_stream);
    }

    // Verify `dsp.bits.Crc32` (ISO-HDLC IEEE 802.3) and comptime `CrcGeneric` (CRC-32C/ISCSI)
    try std.testing.expectEqual(@as(u32, 0xCBF43926), bits.Crc32.hash(check_input));
    const Crc32cComptime = bits.CrcGeneric(u32, .{
        .polynomial = 0x1EDC6F41,
        .initial = 0xFFFFFFFF,
        .reflect_input = true,
        .reflect_output = true,
        .xor_output = 0xFFFFFFFF,
    });
    try std.testing.expectEqual(@as(u32, 0xE3069283), Crc32cComptime.hash(check_input));
}

// =============================================================================
// 3. ISO/IEC 18004 QR Code Version 1-M Official Reed-Solomon RS(26, 16) KAT
//    & NIST FIPS 197 §4.2.1 GF(2^8) Multiplication KAT
//    References:
//      - ISO/IEC 18004 (QR Code Symbology Specification, Annex I Version 1-M):
//        https://www.iso.org/standard/62021.html
//      - Thonky QR Code Tutorial (RS Error Correction Coding):
//        https://www.thonky.com/qr-code-tutorial/error-correction-coding
//      - NIST FIPS 197 (AES GF(2^8) mod 0x11B, §4.2.1):
//        https://doi.org/10.6028/NIST.FIPS.197
// =============================================================================

test "ref[3]: ISO/IEC 18004 QR Version 1-M RS(26,16) encoding, 5-error recovery & FIPS 197 GF(256)" {
    const bits = dsp.bits;

    // NIST FIPS 197 §4.2.1 exact GF(2^8) multiplication KAT over AES polynomial 0x11B:
    // {57} * {83} == {c1}, {57} * {13} == {fe}
    const gf_aes = bits.Gf256.init(bits.Gf256.POLY_AES);
    try std.testing.expectEqual(@as(u8, 0xC1), gf_aes.mulCarryless(0x57, 0x83));
    try std.testing.expectEqual(@as(u8, 0xFE), gf_aes.mulCarryless(0x57, 0x13));

    // ISO/IEC 18004 Annex I QR Version 1-M: GF(256) primitive polynomial 0x11D, fcr = 0, nsym = 10
    const gf = bits.Gf256.init(bits.Gf256.POLY_RS);
    const nsym: usize = 10;
    const fcr: u8 = 0;

    var gen: [nsym + 1]u8 = undefined;
    bits.rsGeneratorPoly(&gf, &gen, nsym, fcr);

    const qr_msg = [16]u8{
        0x10, 0x20, 0x0C, 0x56, 0x61, 0x80, 0xEC, 0x11,
        0xEC, 0x11, 0xEC, 0x11, 0xEC, 0x11, 0xEC, 0x11,
    };
    const expected_parity = [10]u8{
        0xA5, 0x24, 0xD4, 0xC1, 0xED, 0x36, 0xC7, 0x87, 0x2C, 0x55,
    };

    var clean_cw: [26]u8 = undefined;
    bits.rsEncode(&gf, &clean_cw, &qr_msg, &gen);
    try std.testing.expectEqualSlices(u8, &qr_msg, clean_cw[0..16]);
    try std.testing.expectEqualSlices(u8, &expected_parity, clean_cw[16..26]);

    // Zero syndromes and zero corrections on clean codeword
    var syn: [nsym]u8 = undefined;
    try std.testing.expect(bits.rsSyndromes(&gf, &syn, &clean_cw, fcr));
    var rx_clean = clean_cw;
    try std.testing.expectEqual(@as(usize, 0), try bits.rsDecodeInPlace(&gf, &rx_clean, nsym, fcr));
    try std.testing.expectEqualSlices(u8, &clean_cw, &rx_clean);

    // Exhaustive error-correction patterns up to t = nsym / 2 = 5 errors:
    //   - 1-byte errors, 5-byte message burst, 5-byte boundary burst,
    //     5-byte parity-only burst, and 5 scattered errors across full codeword
    const ErrorPattern = struct {
        positions: []const usize,
        masks: []const u8,
    };
    const correctable = [_]ErrorPattern{
        .{ .positions = &.{0}, .masks = &.{0xFF} },
        .{ .positions = &.{25}, .masks = &.{0x01} },
        .{ .positions = &.{ 2, 18 }, .masks = &.{ 0xAA, 0x55 } },
        .{ .positions = &.{ 0, 1, 2, 3, 4 }, .masks = &.{ 0xDE, 0xAD, 0xBE, 0xEF, 0x42 } },
        .{ .positions = &.{ 13, 14, 15, 16, 17 }, .masks = &.{ 0x11, 0x22, 0x33, 0x44, 0x55 } },
        .{ .positions = &.{ 21, 22, 23, 24, 25 }, .masks = &.{ 0x7F, 0x80, 0xC3, 0x3C, 0x99 } },
        .{ .positions = &.{ 0, 7, 15, 16, 25 }, .masks = &.{ 0xA5, 0x5A, 0xF0, 0x0F, 0x69 } },
    };

    for (correctable) |pat| {
        var rx = clean_cw;
        for (pat.positions, pat.masks) |pos, mask| rx[pos] ^= mask;
        const fixed = try bits.rsDecodeInPlace(&gf, &rx, nsym, fcr);
        try std.testing.expectEqual(pat.positions.len, fixed);
        try std.testing.expectEqualSlices(u8, &clean_cw, &rx);
    }

    // 6 errors (> t = 5) must be detected as uncorrectable
    var rx_6_scattered = clean_cw;
    for ([_]usize{ 0, 4, 9, 14, 19, 24 }) |pos| rx_6_scattered[pos] ^= 0xFF;
    try std.testing.expectError(error.Uncorrectable, bits.rsDecodeInPlace(&gf, &rx_6_scattered, nsym, fcr));

    var rx_6_burst = clean_cw;
    for (1..7) |pos| rx_6_burst[pos] ^= 0xA5;
    try std.testing.expectError(error.Uncorrectable, bits.rsDecodeInPlace(&gf, &rx_6_burst, nsym, fcr));
}

// =============================================================================
// 4. NIST DLMF §10.25 / §10.2 / §10.21 & Abramowitz & Stegun Tables 9.1 & 9.8
//    Bessel Functions I0(x), I1(x), J0(x)
//    References:
//      - NIST DLMF §10.25 (Modified Bessel Functions I0, I1):
//        https://dlmf.nist.gov/10.25
//      - NIST DLMF §10.40 (Hankel Asymptotic Expansions of Modified Bessel Functions):
//        https://dlmf.nist.gov/10.40
//      - NIST DLMF §10.2 (Ordinary Bessel Functions J0):
//        https://dlmf.nist.gov/10.2
//      - NIST DLMF §10.21 (Zeros of Bessel Functions j_{0,1}, j_{0,2}):
//        https://dlmf.nist.gov/10.21
//      - Abramowitz & Stegun (1964), Handbook of Mathematical Functions,
//        NBS AMS 55, Tables 9.1 & 9.8
// =============================================================================

test "ref[4a]: NIST DLMF §10.25 & §10.2 Bessel I0, I1 (power series), J0 tables and exact zeros" {
    const win = dsp.window;

    const RefPoint = struct { x: f64, expected: f64 };

    // Modified Bessel I0(x): 17-digit reference values verified to 80 decimal digits
    const i0_refs = [_]RefPoint{
        .{ .x = 0.0, .expected = 1.0 },
        .{ .x = 0.5, .expected = 1.0634833707413235 },
        .{ .x = 1.0, .expected = 1.2660658777520083 },
        .{ .x = 2.0, .expected = 2.2795853023360673 },
        .{ .x = 3.75, .expected = 9.1189458608445667 },
        .{ .x = 5.0, .expected = 27.239871823604447 },
        .{ .x = 10.0, .expected = 2815.7166284662545 },
        .{ .x = 15.0, .expected = 339649.37329791388 },
        .{ .x = 20.0, .expected = 43558282.559553533 },
    };
    for (i0_refs) |pt| {
        const got = win.besselI0(pt.x);
        const rel_tol: f64 = if (pt.x <= 15.0) 1e-11 else 1e-10;
        try std.testing.expectApproxEqRel(pt.expected, got, rel_tol);
        // Even symmetry: I0(-x) == I0(x)
        try std.testing.expectApproxEqRel(got, win.besselI0(-pt.x), 1e-14);
    }

    // Modified Bessel I1(x) power-series domain (|x| <= 15): 17-digit reference values
    const i1_power_refs = [_]RefPoint{
        .{ .x = 0.0, .expected = 0.0 },
        .{ .x = 0.5, .expected = 0.25789430539089632 },
        .{ .x = 1.0, .expected = 0.56515910399248503 },
        .{ .x = 2.0, .expected = 1.5906368546373291 },
        .{ .x = 3.75, .expected = 7.7800152298244159 },
        .{ .x = 5.0, .expected = 24.335642142450527 },
        .{ .x = 10.0, .expected = 2670.9883037012547 },
        .{ .x = 15.0, .expected = 328124.92197020640 },
    };
    for (i1_power_refs) |pt| {
        const got = win.besselI1(pt.x);
        if (pt.x == 0.0) {
            try std.testing.expectEqual(@as(f64, 0.0), got);
        } else {
            try std.testing.expectApproxEqRel(pt.expected, got, 1e-11);
            // Odd symmetry: I1(-x) == -I1(x)
            try std.testing.expectApproxEqRel(-got, win.besselI1(-pt.x), 1e-14);
        }
    }

    // Ordinary Bessel J0(x) including NIST DLMF §10.21 first two positive zeros j_{0,1}, j_{0,2}
    // and Hankel asymptotic regime (x = 20, 50)
    const j0_refs = [_]RefPoint{
        .{ .x = 0.0, .expected = 1.0 },
        .{ .x = 1.0, .expected = 0.76519768655796655 },
        .{ .x = 2.4048255576957727, .expected = 0.0 }, // First zero j_{0,1}
        .{ .x = 5.5200781102863106, .expected = 0.0 }, // Second zero j_{0,2}
        .{ .x = 10.0, .expected = -0.24593576445134834 },
        .{ .x = 15.0, .expected = -0.014224472826780773 },
        .{ .x = 20.0, .expected = 0.16702466434058315 },
        .{ .x = 50.0, .expected = 0.055812327669251815 },
    };
    for (j0_refs) |pt| {
        const got = win.besselJ0(pt.x);
        try std.testing.expectApproxEqAbs(pt.expected, got, 1e-10);
        // Even symmetry: J0(-x) == J0(x)
        try std.testing.expectApproxEqAbs(got, win.besselJ0(-pt.x), 1e-14);
    }
}

test "ref[4b]: NIST DLMF §10.40.1 Bessel I1 Hankel asymptotic expansion (|x| > 15)" {
    const win = dsp.window;
    // NIST DLMF §10.40.1: I_1(x) ~ exp(x)/sqrt(2*pi*x) * (1 - 3/(8x) - 15/(2*(8x)^2) - ...)
    try std.testing.expectApproxEqRel(@as(f64, 328156.7009500978), win.besselI1(15.0001), 1e-10);
    try std.testing.expectApproxEqRel(@as(f64, 42454973.385127770), win.besselI1(20.0), 1e-11);
    try std.testing.expectApproxEqRel(@as(f64, 7.685320389389570e11), win.besselI1(30.0), 1e-12);
    try std.testing.expectApproxEqRel(@as(f64, -42454973.385127770), win.besselI1(-20.0), 1e-11);
}

// =============================================================================
// 5. NIST StRD (Statistical Reference Datasets) Univariate Accuracy Benchmarks
//    References:
//      - NIST StRD NumAcc1: https://www.itl.nist.gov/div898/strd/univ/numacc1.html
//      - NIST StRD NumAcc2: https://www.itl.nist.gov/div898/strd/univ/numacc2.html
//      - NIST StRD NumAcc3: https://www.itl.nist.gov/div898/strd/univ/numacc3.html
// =============================================================================

test "ref[5]: NIST StRD NumAcc1/2/3 cancellation stability, exact moments & O(N) percentiles" {
    const alloc = std.testing.allocator;
    const sp = dsp.spectral;

    // 1. NIST StRD NumAcc1: 3 observations {10000001, 10000002, 10000003}
    //    Certified mean = 10000002, certified sample std = 1.0 (exact)
    const numacc1 = [_]f64{ 10000001.0, 10000002.0, 10000003.0 };
    try std.testing.expectApproxEqAbs(@as(f64, 10000002.0), sp.mean(f64, &numacc1), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), sp.variance(f64, &numacc1, 1), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), sp.stdDev(f64, &numacc1, 1), 1e-12);

    // 2. NIST StRD NumAcc2: 1001 observations (one 1.2 + 500 pairs of {1.1, 1.3})
    //    Certified mean = 1.2, certified sample std = 0.1
    const numacc2 = try alloc.alloc(f64, 1001);
    defer alloc.free(numacc2);
    numacc2[0] = 1.2;
    for (0..500) |k| {
        numacc2[1 + 2 * k] = 1.1;
        numacc2[2 + 2 * k] = 1.3;
    }
    try std.testing.expectApproxEqRel(@as(f64, 1.2), sp.mean(f64, numacc2), 1e-12);
    try std.testing.expectApproxEqRel(@as(f64, 0.1), sp.stdDev(f64, numacc2, 1), 1e-11);

    // 3. NIST StRD NumAcc3: 1001 observations (one 1000000.2 + 500 pairs of {1000000.1, 1000000.3})
    //    Certified mean = 1000000.2, certified sample std = 0.1
    const numacc3 = try alloc.alloc(f64, 1001);
    defer alloc.free(numacc3);
    numacc3[0] = 1000000.2;
    for (0..500) |k| {
        numacc3[1 + 2 * k] = 1000000.1;
        numacc3[2 + 2 * k] = 1000000.3;
    }
    try std.testing.expectApproxEqRel(@as(f64, 1000000.2), sp.mean(f64, numacc3), 1e-12);
    try std.testing.expectApproxEqRel(@as(f64, 0.1), sp.stdDev(f64, numacc3, 1), 1e-8);

    // 4. Shifted integer catastrophic cancellation: 10^6 + {1, 2, 3} & 10^9 + {1, 2, 3}
    //    (Naive one-pass E[X^2] - E[X]^2 completely collapses at 10^9 since (10^9)^2 > 2^53!)
    const shifted_1e6 = [_]f64{ 1_000_001.0, 1_000_002.0, 1_000_003.0 };
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), sp.variance(f64, &shifted_1e6, 1), 1e-12);
    const shifted_1e9 = [_]f64{ 1_000_000_001.0, 1_000_000_002.0, 1_000_000_003.0 };
    try std.testing.expectApproxEqAbs(@as(f64, 1_000_000_002.0), sp.mean(f64, &shifted_1e9), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), sp.variance(f64, &shifted_1e9, 1), 1e-12);

    // 5. Exact higher moments:
    //    (a) Discrete uniform {0..999}: exact skewness = 0, exact excess kurtosis = -6*(N^2+1)/(5*(N^2-1)) ≈ -1.2
    const unif_n: usize = 1000;
    const unif = try alloc.alloc(f64, unif_n);
    defer alloc.free(unif);
    for (0..unif_n) |i| unif[i] = @floatFromInt(i);
    const hm_u = sp.higherMoments(f64, unif);
    const nf: f64 = @floatFromInt(unif_n);
    const exact_unif_ex_kurt = -6.0 * (nf * nf + 1.0) / (5.0 * (nf * nf - 1.0));
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), hm_u.skewness, 1e-12);
    try std.testing.expectApproxEqAbs(exact_unif_ex_kurt, hm_u.excess_kurtosis, 1e-11);
    try std.testing.expectApproxEqAbs(@as(f64, -1.2), hm_u.excess_kurtosis, 1e-4);

    //    (b) Symmetric mesokurtic (Gaussian-like) distribution: {-sqrt(3), 0, 0, 0, 0, +sqrt(3)}
    //        has exact mean = 0, var = 1, skewness = 0, kurtosis = 3.0, excess_kurtosis = 0.0
    const s3 = @sqrt(3.0);
    const meso = [_]f64{ -s3, 0.0, 0.0, 0.0, 0.0, s3 };
    const hm_m = sp.higherMoments(f64, &meso);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), hm_m.skewness, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), hm_m.kurtosis, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), hm_m.excess_kurtosis, 1e-12);

    // 6. Exact O(N) median and dual percentiles p10/p90 on unsorted scrambled arrays
    const n_odd: usize = 101;
    var unsorted_odd: [n_odd]f64 = undefined;
    var scratch_odd: [n_odd]f64 = undefined;
    // Bijection i -> (37 * i + 13) mod 101 (gcd(37, 101) == 1)
    for (0..n_odd) |i| unsorted_odd[i] = @floatFromInt((37 * i + 13) % n_odd);
    try std.testing.expectApproxEqAbs(@as(f64, 50.0), sp.median(f64, &unsorted_odd, &scratch_odd).?, 1e-12);
    const p_odd = sp.percentilesTwo(f64, &unsorted_odd, 0.10, 0.90, &scratch_odd).?;
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), p_odd.lo, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 90.0), p_odd.hi, 1e-12);

    // Even-length unsorted permutation of {0..99}: median = 49.5, p10 = 9.9, p90 = 89.1
    const n_even: usize = 100;
    var unsorted_even: [n_even]f64 = undefined;
    var scratch_even: [n_even]f64 = undefined;
    // Bijection i -> (29 * i + 7) mod 100 (gcd(29, 100) == 1)
    for (0..n_even) |i| unsorted_even[i] = @floatFromInt((29 * i + 7) % n_even);
    try std.testing.expectApproxEqAbs(@as(f64, 49.5), sp.median(f64, &unsorted_even, &scratch_even).?, 1e-12);
    const p_even = sp.percentilesTwo(f64, &unsorted_even, 0.10, 0.90, &scratch_even).?;
    try std.testing.expectApproxEqAbs(@as(f64, 9.9), p_even.lo, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 89.1), p_even.hi, 1e-12);
}

// =============================================================================
// 6. FFTW / SciPy Analytical FFT, Real FFT, Goertzel & Sliding DFT Reference Suite
//    References:
//      - Cooley & Tukey (1965), Math. Comp. 19(90): https://doi.org/10.2307/2003354
//      - Bluestein (1970), IEEE Trans. Audio Electroacoust.:
//        https://doi.org/10.1109/TAU.1970.1162132
//      - Frigo & Johnson (2005), The Design and Implementation of FFTW3:
//        https://doi.org/10.1109/JPROC.2004.840301 (https://www.fftw.org/)
//      - Goertzel (1958), Amer. Math. Monthly 65(1): https://doi.org/10.2307/2308041
//      - Jacobsen & Lyons (2003), The Sliding DFT, IEEE SPM:
//        https://doi.org/10.1109/MSP.2003.1184347
// =============================================================================

fn verifyFftSuiteForType(comptime T: type, alloc: std.mem.Allocator, sizes: []const usize) !void {
    const C = dsp.Complex(T);
    const is_f64 = (T == f64);
    const impulse_tol: f64 = if (is_f64) 1e-11 else 1e-5;
    const tone_leak_tol: f64 = if (is_f64) 1e-11 else 1e-5;
    const parseval_rel_tol: f64 = if (is_f64) 1e-11 else 1e-4;
    const rfft_tol: f64 = if (is_f64) 1e-10 else 1e-3;

    var prng = std.Random.DefaultPrng.init(0x2026_FF70 +% @sizeOf(T));
    const rand = prng.random();

    for (sizes) |n| {
        var plan = try dsp.fft.FftPlan(T).init(alloc, n);
        defer plan.deinit(alloc);
        var rplan = try dsp.fft.RealFftPlan(T).init(alloc, n);
        defer rplan.deinit(alloc);

        const x = try alloc.alloc(C, n);
        defer alloc.free(x);
        const X = try alloc.alloc(C, n);
        defer alloc.free(X);
        const rt = try alloc.alloc(C, n);
        defer alloc.free(rt);
        const scr = try alloc.alloc(C, dsp.fft.FftPlan(T).scratchLen(n));
        defer alloc.free(scr);

        // (a) Exact Kronecker delta impulse delta[0] -> flat 1 + 0j spectrum
        @memset(x, C.zero());
        x[0] = C.one();
        plan.forward(X, x, scr);
        for (X) |bin| {
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), @as(f64, @floatCast(bin.re)), impulse_tol);
            try std.testing.expectApproxEqAbs(@as(f64, 0.0), @as(f64, @floatCast(bin.im)), impulse_tol);
        }

        // (b) Exact complex tone exp(j 2*pi * k0 * n / N) -> N at bin k0, 0 everywhere else
        const k0: usize = @max(@as(usize, 1), n / 3);
        const nf: f64 = @floatFromInt(n);
        for (0..n) |i| {
            const phase = std.math.tau * @as(f64, @floatFromInt((k0 * i) % n)) / nf;
            x[i] = C.init(@floatCast(@cos(phase)), @floatCast(@sin(phase)));
        }
        plan.forward(X, x, scr);
        // Scale-aware tolerance for f32 at large N (e.g. N=8192 accumulates O(sqrt(N)*eps_f32))
        // while keeping strict < 1e-5 normalized leakage (|X[k]|/N) and < 1e-11 absolute for f64.
        const bin_peak_tol: f64 = if (is_f64) 1e-9 else 1e-3 * nf;
        const bin_off_tol: f64 = if (is_f64) tone_leak_tol else @max(tone_leak_tol, 2e-6 * nf);
        try std.testing.expectApproxEqAbs(nf, @as(f64, @floatCast(X[k0].re)), bin_peak_tol);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), @as(f64, @floatCast(X[k0].im)), bin_off_tol);
        for (0..n) |k| {
            if (k == k0) continue;
            const mag: f64 = @floatCast(X[k].mag());
            try std.testing.expect(mag < bin_off_tol);
            try std.testing.expect(mag / nf < tone_leak_tol);
        }

        // (c) Parseval's theorem: sum |X_k|^2 == N * sum |x_n|^2 & inverse round-trip
        var time_energy: f64 = 0.0;
        for (0..n) |i| {
            const re = rand.float(f64) * 2.0 - 1.0;
            const im = rand.float(f64) * 2.0 - 1.0;
            x[i] = C.init(@floatCast(re), @floatCast(im));
            const xr: f64 = @floatCast(x[i].re);
            const xi: f64 = @floatCast(x[i].im);
            time_energy += xr * xr + xi * xi;
        }
        plan.forward(X, x, scr);
        var freq_energy: f64 = 0.0;
        for (X) |bin| {
            const br: f64 = @floatCast(bin.re);
            const bi: f64 = @floatCast(bin.im);
            freq_energy += br * br + bi * bi;
        }
        try std.testing.expectApproxEqRel(nf * time_energy, freq_energy, parseval_rel_tol);

        plan.inverse(rt, X, scr);
        const rt_tol: f64 = if (is_f64) 1e-10 else 1e-4;
        for (0..n) |i| {
            try std.testing.expectApproxEqAbs(@as(f64, @floatCast(x[i].re)), @as(f64, @floatCast(rt[i].re)), rt_tol);
            try std.testing.expectApproxEqAbs(@as(f64, @floatCast(x[i].im)), @as(f64, @floatCast(rt[i].im)), rt_tol);
        }

        // (d) RealFftPlan exact match to full complex FftPlan on random real input
        const xr_in = try alloc.alloc(T, n);
        defer alloc.free(xr_in);
        const r_out = try alloc.alloc(C, dsp.fft.RealFftPlan(T).outLen(n));
        defer alloc.free(r_out);
        const r_rt = try alloc.alloc(T, n);
        defer alloc.free(r_rt);
        const r_scr = try alloc.alloc(C, dsp.fft.RealFftPlan(T).scratchLen(n));
        defer alloc.free(r_scr);

        for (0..n) |i| {
            const v: T = @floatCast(rand.float(f64) * 2.0 - 1.0);
            xr_in[i] = v;
            x[i] = C.init(v, 0);
        }
        plan.forward(X, x, scr);
        rplan.forward(r_out, xr_in, r_scr);
        for (0..r_out.len) |k| {
            try std.testing.expectApproxEqAbs(@as(f64, @floatCast(X[k].re)), @as(f64, @floatCast(r_out[k].re)), rfft_tol);
            try std.testing.expectApproxEqAbs(@as(f64, @floatCast(X[k].im)), @as(f64, @floatCast(r_out[k].im)), rfft_tol);
        }
        rplan.inverse(r_rt, r_out, r_scr);
        for (0..n) |i| {
            try std.testing.expectApproxEqAbs(@as(f64, @floatCast(xr_in[i])), @as(f64, @floatCast(r_rt[i])), rt_tol);
        }
    }
}

test "ref[6a]: FFTW/SciPy analytical FFT, RealFFT (SDR pow2, mixed-radix, Bluestein primes), GoertzelComplex & SlidingDft" {
    const alloc = std.testing.allocator;

    const all_sizes = [_]usize{
        // All critical SDR power-of-two sizes
        32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
        // Smooth mixed-radix sizes (factors in {2, 3, 5, 7})
        12, 15, 24,  30,  60,  100,  360,
        // Bluestein prime sizes
         7,    13,
        17, 31, 61,  127, 251,
    };

    try verifyFftSuiteForType(f64, alloc, &all_sizes);
    try verifyFftSuiteForType(f32, alloc, &all_sizes);

    // Goertzel (complex) + SlidingDft exact bin match against FftPlan(f64)
    const n_cmp: usize = 64;
    var plan64 = try dsp.fft.FftPlan(f64).init(alloc, n_cmp);
    defer plan64.deinit(alloc);

    var prng = std.Random.DefaultPrng.init(0x60E4_72E1);
    const rand = prng.random();

    var sig_c: [n_cmp]Cf64 = undefined;
    for (0..n_cmp) |i| {
        sig_c[i] = Cf64.init(rand.float(f64) * 2.0 - 1.0, rand.float(f64) * 2.0 - 1.0);
    }

    var spec_c: [n_cmp]Cf64 = undefined;
    var scr64: [n_cmp]Cf64 = undefined;
    plan64.forward(&spec_c, &sig_c, &scr64);

    const probe_bins = [_]usize{ 0, 1, 5, 13, 27, 32, 47, 63 };
    for (probe_bins) |k| {
        const nf = @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n_cmp));
        const gc = dsp.advanced.goertzelComplex(f64, &sig_c, nf);
        try std.testing.expectApproxEqAbs(spec_c[k].re, gc.re, 1e-10);
        try std.testing.expectApproxEqAbs(spec_c[k].im, gc.im, 1e-10);
    }

    // SlidingDft with damping = 1.0 matches exact FftPlan bins on sliding window
    var sring: [n_cmp]Cf64 = undefined;
    var sbins: [probe_bins.len]Cf64 = undefined;
    var sdft = dsp.advanced.SlidingDft(f64).init(&sring, &probe_bins, &sbins, 1.0);
    for (sig_c) |s| sdft.step(s);
    for (probe_bins, 0..) |k, bi| {
        try std.testing.expectApproxEqAbs(spec_c[k].re, sbins[bi].re, 1e-9);
        try std.testing.expectApproxEqAbs(spec_c[k].im, sbins[bi].im, 1e-9);
    }

    // Fused `spectrum` matches FftPlan dB magnitude exactly (centered tone at +0.25*fs -> bin 48)
    var tone64: [n_cmp]Cf64 = undefined;
    for (0..n_cmp) |i| tone64[i] = Cf64.cis(std.math.tau * 0.25 * @as(f64, @floatFromInt(i)));
    var db_out: [n_cmp]f64 = undefined;
    const fscr = try alloc.alloc(Cf64, n_cmp + dsp.fft.FftPlan(f64).scratchLen(n_cmp));
    defer alloc.free(fscr);
    dsp.fused.spectrum(f64, &plan64, &db_out, &tone64, null, 1.0 / (64.0 * 64.0), 1e-20, .centered, .exact, fscr);
    try std.testing.expectEqual(@as(usize, 48), dsp.vec.argmax(f64, &db_out).?);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), db_out[48], 1e-10);
}

test "ref[6b]: Goertzel (1958) real DFT exact complex phase parity vs FftPlan & goertzelComplex" {
    const alloc = std.testing.allocator;
    const n_cmp: usize = 64;
    var plan64 = try dsp.fft.FftPlan(f64).init(alloc, n_cmp);
    defer plan64.deinit(alloc);

    var prng = std.Random.DefaultPrng.init(0x60E4_72E1);
    const rand = prng.random();
    var sig_r: [n_cmp]f64 = undefined;
    var sig_rc: [n_cmp]Cf64 = undefined;
    for (0..n_cmp) |i| {
        sig_r[i] = rand.float(f64) * 2.0 - 1.0;
        sig_rc[i] = Cf64.init(sig_r[i], 0.0);
    }
    var spec_r: [n_cmp]Cf64 = undefined;
    var scr64: [n_cmp]Cf64 = undefined;
    plan64.forward(&spec_r, &sig_rc, &scr64);

    // Exact complex DFT bin match (magnitude AND phase!) across integer bins
    for ([_]usize{ 0, 1, 5, 13, 27, 32, 47, 63 }) |k| {
        const nf = @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n_cmp));
        const gr = dsp.advanced.goertzelReal(f64, &sig_r, nf);
        try std.testing.expectApproxEqAbs(spec_r[k].re, gr.re, 1e-10);
        try std.testing.expectApproxEqAbs(spec_r[k].im, gr.im, 1e-10);
    }
    // Exact DTFT match vs goertzelComplex at an arbitrary non-integer frequency
    const non_int_f: f64 = 0.12345;
    const gr_ni = dsp.advanced.goertzelReal(f64, &sig_r, non_int_f);
    const gc_ni = dsp.advanced.goertzelComplex(f64, &sig_rc, non_int_f);
    try std.testing.expectApproxEqAbs(gc_ni.re, gr_ni.re, 1e-10);
    try std.testing.expectApproxEqAbs(gc_ni.im, gr_ni.im, 1e-10);
}

// =============================================================================
// 7. Harris (1978) Table 1 Window Metrics & Daubechies (1992) Wavelet Vanishing Moments
//    References:
//      - F. J. Harris (1978), On the Use of Windows for Harmonic Analysis with the DFT,
//        Proc. IEEE 66(1), pp. 51-83, Table 1: https://doi.org/10.1109/PROC.1978.10837
//      - ISO 18431-2 (5-term Flat-Top window)
//      - I. Daubechies (1992), Ten Lectures on Wavelets (SIAM CBMS-NSF 61, Tables 6.1 & 6.3):
//        https://doi.org/10.1137/1.9781611970104
// =============================================================================

test "ref[7]: Harris (1978) Table 1 window CG/ENBW & Daubechies (1992) vanishing moments" {
    const alloc = std.testing.allocator;
    const win = dsp.window;
    const adv = dsp.advanced;

    // 1. Harris (1978) Table 1 coherent gain & ENBW on periodic N = 1024 windows
    const n_win: usize = 1024;
    const w = try alloc.alloc(f64, n_win);
    defer alloc.free(w);

    win.hann(f64, w, .periodic);
    const m_hann = win.windowMetrics(f64, w);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), m_hann.coherent_gain, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), m_hann.enbw, 1e-12);

    win.hamming(f64, w, .periodic);
    const m_hamm = win.windowMetrics(f64, w);
    try std.testing.expectApproxEqAbs(@as(f64, 0.54), m_hamm.coherent_gain, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.3628257888), m_hamm.enbw, 1e-8);

    win.blackman(f64, w, .periodic);
    const m_blk = win.windowMetrics(f64, w);
    try std.testing.expectApproxEqAbs(@as(f64, 0.42), m_blk.coherent_gain, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.7267573696), m_blk.enbw, 1e-8);

    win.blackmanHarris(f64, w, .periodic);
    const m_bh = win.windowMetrics(f64, w);
    try std.testing.expectApproxEqAbs(@as(f64, 0.35875), m_bh.coherent_gain, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0043529382), m_bh.enbw, 1e-8);

    win.flatTop(f64, w, .periodic);
    const m_ft = win.windowMetrics(f64, w);
    try std.testing.expectApproxEqAbs(@as(f64, 0.21557895), m_ft.coherent_gain, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 3.7702464474), m_ft.enbw, 1e-8);

    // 2. Daubechies (1992) vanishing moments:
    //    - db2 (2 vanishing moments) annihilates degree-1 polynomials away from periodic wrap
    //    - db4 & sym4 (4 vanishing moments) annihilate degree-3 cubic polynomials away from wrap
    const n_wav: usize = 64;
    var poly1: [n_wav]f64 = undefined;
    var poly3: [n_wav]f64 = undefined;
    for (0..n_wav) |i| {
        const x: f64 = @floatFromInt(i);
        poly1[i] = 3.5 * x - 2.0;
        poly3[i] = x * x * x - 2.0 * x * x + 3.0 * x - 1.0;
    }

    var approx: [n_wav / 2]f64 = undefined;
    var detail: [n_wav / 2]f64 = undefined;

    // db2 (4 taps): interior indices satisfy 2*i + 3 < 64 => i in 0..30 (31 interior coefficients)
    adv.dwt1d(f64, &approx, &detail, &poly1, .db2);
    for (0..31) |i| {
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), detail[i], 1e-10);
    }

    // db4 & sym4 (8 taps): interior indices satisfy 2*i + 7 < 64 => i in 0..28 (29 interior coefficients)
    // Note: max(|poly3|) = 242,297; db4 hits ~8e-12 (~3e-17 relative) while Daubechies Table 6.3
    // 12-digit sym4 coefficients hit ~2.4e-7 (~1e-12 relative).
    for ([_]adv.WaveletFamily{ .db4, .sym4 }) |fam| {
        const tol: f64 = if (fam == .db4) 1e-10 else 1e-6;
        adv.dwt1d(f64, &approx, &detail, &poly3, fam);
        for (0..29) |i| {
            try std.testing.expectApproxEqAbs(@as(f64, 0.0), detail[i], tol);
        }
        // Orthonormal Parseval energy conservation: ||approx||^2 + ||detail||^2 == ||x||^2
        const e_in = dsp.vec.sumSqWide(f64, f64, &poly3);
        const e_out = dsp.vec.sumSqWide(f64, f64, &approx) + dsp.vec.sumSqWide(f64, f64, &detail);
        try std.testing.expectApproxEqRel(e_in, e_out, 1e-11);
    }

    // Exact 4-level multilevel DWT/IDWT reconstruction across all families
    for ([_]adv.WaveletFamily{ .haar, .db2, .db4, .sym4 }) |fam| {
        var orig: [n_wav]f64 = undefined;
        var work: [n_wav]f64 = undefined;
        var scr: [n_wav]f64 = undefined;
        for (0..n_wav) |i| {
            const x: f64 = @floatFromInt(i);
            orig[i] = @sin(x * 0.25) + 0.4 * @cos(x * 0.71) + 0.01 * x * x;
        }
        @memcpy(&work, &orig);
        adv.dwtMultilevel(f64, &work, 4, fam, &scr);
        adv.idwtMultilevel(f64, &work, 4, fam, &scr);
        for (0..n_wav) |i| {
            try std.testing.expectApproxEqAbs(orig[i], work[i], 1e-10);
        }
    }
}

// =============================================================================
// 8. Golub & Van Loan / LAPACK Classical Matrix Benchmarks
//    References:
//      - G. H. Golub & C. F. Van Loan (2013), Matrix Computations (4th ed., JHU Press):
//        https://doi.org/10.56021/9781421407944
//      - E. Anderson et al. (1999), LAPACK Users' Guide (3rd ed., SIAM):
//        https://doi.org/10.1137/1.9780898719604
//      - NIST Matrix Market: https://math.nist.gov/MatrixMarket/
// =============================================================================

test "ref[8]: Golub & Van Loan / LAPACK Hilbert H4 inverse, Wilkinson & Toeplitz eigen, Cholesky/QR/SVD/LS" {
    const la = dsp.linalg;

    // 1. Exact 4x4 Hilbert matrix H_4[i, j] = 1 / (i + j + 1) inverse (known exact integers)
    var h4: [16]f64 = undefined;
    for (0..4) |r| {
        for (0..4) |c| h4[r * 4 + c] = 1.0 / @as(f64, @floatFromInt(r + c + 1));
    }
    const expected_h4_inv = [16]f64{
        16,   -120,  240,   -140,
        -120, 1200,  -2700, 1680,
        240,  -2700, 6480,  -4200,
        -140, 1680,  -4200, 2800,
    };
    var h4_inv: [16]f64 = undefined;
    var work4: [16]f64 = undefined;
    try la.invert(f64, &h4_inv, &h4, 4, &work4);
    for (0..16) |i| {
        try std.testing.expectApproxEqAbs(expected_h4_inv[i], h4_inv[i], 1e-7);
    }
    const prod_h4 = la.matmulFixed(f64, 4, &h4, &h4_inv);
    for (0..4) |r| {
        for (0..4) |c| {
            try std.testing.expectApproxEqAbs(if (r == c) @as(f64, 1.0) else 0.0, prod_h4[r * 4 + c], 1e-10);
        }
    }

    // 2. Exact 5x5 & 7x7 symmetric tridiagonal Toeplitz eigenvalues:
    //    lambda_k = 2 - 2*cos(k*pi/(n+1)), k = 1..n (descending: k = n..1)
    inline for (.{ 5, 7 }) |N| {
        var t_mat: [N * N]f64 = @splat(0.0);
        for (0..N) |i| {
            t_mat[i * N + i] = 2.0;
            if (i + 1 < N) {
                t_mat[i * N + (i + 1)] = -1.0;
                t_mat[(i + 1) * N + i] = -1.0;
            }
        }
        var evs: [N]f64 = undefined;
        var vecs: [N * N]f64 = undefined;
        var w_eig: [N * N]f64 = undefined;
        try la.hermitianEigen(f64, &evs, &vecs, &t_mat, N, &w_eig, 100);
        for (0..N) |idx| {
            const k = N - idx; // descending order
            const exact_lambda = 2.0 - 2.0 * @cos(@as(f64, @floatFromInt(k)) * std.math.pi / @as(f64, @floatFromInt(N + 1)));
            try std.testing.expectApproxEqAbs(exact_lambda, evs[idx], 1e-11);
        }
        // Verify V^T * V = I and V * diag(lambda) * V^T = T
        var vt: [N * N]f64 = undefined;
        var vtv: [N * N]f64 = undefined;
        la.hermitianTranspose(f64, &vt, &vecs, N, N);
        la.matmul(f64, &vtv, &vt, &vecs, N, N, N);
        for (0..N) |r| {
            for (0..N) |c| {
                try std.testing.expectApproxEqAbs(if (r == c) @as(f64, 1.0) else 0.0, vtv[r * N + c], 1e-11);
            }
        }
    }

    // 3. Classical 7x7 Wilkinson matrix W_7^+ (near-degenerate largest pair 3.76156 & 3.73205)
    var w7: [49]f64 = @splat(0.0);
    for (0..7) |i| {
        const d: i32 = @as(i32, @intCast(i)) - 3;
        w7[i * 7 + i] = @floatFromInt(@abs(d));
        if (i + 1 < 7) {
            w7[i * 7 + (i + 1)] = 1.0;
            w7[(i + 1) * 7 + i] = 1.0;
        }
    }
    var w7_evs: [7]f64 = undefined;
    var w7_vecs: [49]f64 = undefined;
    var w7_work: [49]f64 = undefined;
    try la.hermitianEigen(f64, &w7_evs, &w7_vecs, &w7, 7, &w7_work, 100);
    // Exact analytical W_7^+ eigenvalues: {3.7615571818318907, 2+sqrt(3), 2.3633282379326834, 2, 1, 2-sqrt(3), -1.1248854197645741}
    const expected_w7 = [7]f64{
        3.7615571818318907,
        2.0 + @sqrt(3.0),
        2.3633282379326834,
        2.0,
        1.0,
        2.0 - @sqrt(3.0),
        -1.1248854197645741,
    };
    for (0..7) |i| {
        try std.testing.expectApproxEqAbs(expected_w7[i], w7_evs[i], 1e-11);
    }

    // 4. Complex Hermitian SPD Cholesky A = L * L^H & solve A*x = b
    const ah = [9]Cf64{
        Cf64.init(6, 0),  Cf64.init(1, -2), Cf64.init(0, 1),
        Cf64.init(1, 2),  Cf64.init(7, 0),  Cf64.init(2, -1),
        Cf64.init(0, -1), Cf64.init(2, 1),  Cf64.init(5, 0),
    };
    var l_chol: [9]Cf64 = undefined;
    var lh_chol: [9]Cf64 = undefined;
    var llh: [9]Cf64 = undefined;
    try la.cholesky(Cf64, &l_chol, &ah, 3);
    la.hermitianTranspose(Cf64, &lh_chol, &l_chol, 3, 3);
    la.matmul(Cf64, &llh, &l_chol, &lh_chol, 3, 3, 3);
    for (0..9) |i| {
        try std.testing.expectApproxEqAbs(ah[i].re, llh[i].re, 1e-11);
        try std.testing.expectApproxEqAbs(ah[i].im, llh[i].im, 1e-11);
    }
    const b_chol = [3]Cf64{ Cf64.init(1, -1), Cf64.init(2, 3), Cf64.init(-1, 2) };
    var x_chol: [3]Cf64 = undefined;
    var ax_chol: [3]Cf64 = undefined;
    la.choleskySolve(Cf64, &x_chol, &l_chol, &b_chol, 3);
    la.matvec(Cf64, &ax_chol, &ah, &x_chol, 3, 3);
    for (0..3) |i| {
        try std.testing.expectApproxEqAbs(b_chol[i].re, ax_chol[i].re, 1e-11);
        try std.testing.expectApproxEqAbs(b_chol[i].im, ax_chol[i].im, 1e-11);
    }

    // 5. Rectangular 6x4 QR decomposition (Q*R = A, Q^H*Q = I) and SVD (U*S*V^H = A)
    const a_rect = [24]Cf64{
        Cf64.init(2.0, 0.5),  Cf64.init(-1.0, 1.0), Cf64.init(0.5, -0.5), Cf64.init(1.2, 0.3),
        Cf64.init(0.3, -1.2), Cf64.init(3.0, 0.2),  Cf64.init(-0.7, 0.8), Cf64.init(0.4, -1.1),
        Cf64.init(-1.5, 0.4), Cf64.init(0.6, -0.9), Cf64.init(2.5, 0.1),  Cf64.init(-0.8, 0.7),
        Cf64.init(0.9, 1.1),  Cf64.init(-0.4, 0.5), Cf64.init(1.1, -1.3), Cf64.init(2.2, -0.4),
        Cf64.init(-0.6, 0.8), Cf64.init(1.4, -0.3), Cf64.init(-0.9, 0.6), Cf64.init(0.7, 1.5),
        Cf64.init(1.3, -0.7), Cf64.init(-1.1, 0.4), Cf64.init(0.8, 1.2),  Cf64.init(-1.4, 0.2),
    };
    var q_mat: [24]Cf64 = undefined;
    var r_mat: [16]Cf64 = undefined;
    try la.qrDecompose(Cf64, &q_mat, &r_mat, &a_rect, 6, 4);

    var qr_prod: [24]Cf64 = undefined;
    la.matmul(Cf64, &qr_prod, &q_mat, &r_mat, 6, 4, 4);
    for (0..24) |i| {
        try std.testing.expectApproxEqAbs(a_rect[i].re, qr_prod[i].re, 1e-11);
        try std.testing.expectApproxEqAbs(a_rect[i].im, qr_prod[i].im, 1e-11);
    }
    var qh: [24]Cf64 = undefined;
    var qhq: [16]Cf64 = undefined;
    la.hermitianTranspose(Cf64, &qh, &q_mat, 6, 4);
    la.matmul(Cf64, &qhq, &qh, &q_mat, 4, 6, 4);
    for (0..4) |r| {
        for (0..4) |c| {
            try std.testing.expectApproxEqAbs(if (r == c) @as(f64, 1.0) else 0.0, qhq[r * 4 + c].re, 1e-11);
            try std.testing.expectApproxEqAbs(@as(f64, 0.0), qhq[r * 4 + c].im, 1e-11);
        }
    }

    var u_svd: [24]Cf64 = undefined;
    var s_svd: [4]f64 = undefined;
    var v_svd: [16]Cf64 = undefined;
    try la.svd(Cf64, &u_svd, &s_svd, &v_svd, &a_rect, 6, 4, 100);
    for (0..3) |i| try std.testing.expect(s_svd[i] >= s_svd[i + 1] and s_svd[i + 1] > 0.0);
    var us_mat: [24]Cf64 = undefined;
    for (0..6) |r| {
        for (0..4) |c| us_mat[r * 4 + c] = u_svd[r * 4 + c].scale(s_svd[c]);
    }
    var vh_svd: [16]Cf64 = undefined;
    var svd_recon: [24]Cf64 = undefined;
    la.hermitianTranspose(Cf64, &vh_svd, &v_svd, 4, 4);
    la.matmul(Cf64, &svd_recon, &us_mat, &vh_svd, 6, 4, 4);
    for (0..24) |i| {
        try std.testing.expectApproxEqAbs(a_rect[i].re, svd_recon[i].re, 1e-10);
        try std.testing.expectApproxEqAbs(a_rect[i].im, svd_recon[i].im, 1e-10);
    }

    // 6. Overdetermined inconsistent least-squares normal-equation residual orthogonality: A^T * (A*x - b) == 0
    const a_ls = [18]f64{
        1.0, 0.0, 0.0,
        1.0, 1.0, 1.0,
        1.0, 2.0, 4.0,
        1.0, 3.0, 9.0,
        1.0, 4.0, 16.0,
        1.0, 5.0, 25.0,
    };
    const b_ls = [6]f64{ 1.2, 2.7, 6.4, 11.8, 19.5, 31.1 };
    var x_ls: [3]f64 = undefined;
    var q_ls: [18]f64 = undefined;
    var r_ls: [9]f64 = undefined;
    try la.leastSquares(f64, &x_ls, &a_ls, &b_ls, 6, 3, &q_ls, &r_ls);

    var ax_ls: [6]f64 = undefined;
    la.matvec(f64, &ax_ls, &a_ls, &x_ls, 6, 3);
    var res_ls: [6]f64 = undefined;
    var res_norm_sq: f64 = 0.0;
    for (0..6) |i| {
        res_ls[i] = ax_ls[i] - b_ls[i];
        res_norm_sq += res_ls[i] * res_ls[i];
    }
    try std.testing.expect(res_norm_sq > 1e-3); // Truly overdetermined/inconsistent

    var at_ls: [18]f64 = undefined;
    var at_res: [3]f64 = undefined;
    la.hermitianTranspose(f64, &at_ls, &a_ls, 6, 3);
    la.matvec(f64, &at_res, &at_ls, &res_ls, 3, 6);
    for (at_res) |v| try std.testing.expectApproxEqAbs(@as(f64, 0.0), v, 1e-11);
}

// =============================================================================
// 9. SDR / DSP Analytical Reference Tests
//    References:
//      - E. B. Hogenauer (1981), An Economical Class of Digital Filters for
//        Decimation and Interpolation, IEEE TASSP 29(2):
//        https://doi.org/10.1109/TASSP.1981.1163535
//      - W3C / Robert Bristow-Johnson, Audio EQ Cookbook:
//        https://www.w3.org/TR/audio-eq-cookbook/
//      - P. H. Moose (1994), A Technique for OFDM Frequency Offset Correction,
//        IEEE Trans. Comm. 42(10): https://doi.org/10.1109/26.328961
// =============================================================================

test "ref[9]: Hogenauer CIC gain/null, RBJ biquad, PFB rejection, FM disc, Moose CFO, EVM, Barker-13 & 12-bit IQ" {
    const alloc = std.testing.allocator;

    // 1. Hogenauer (1981) CIC Decimator: exact DC gain (R*M)^N & exact spectral null at f = fs / (R*M)
    {
        // Case A: N=3, M=2, R=8 -> exact DC gain = (8*2)^3 = 4096
        var integ: [3]i64 = undefined;
        var combs: [6]i64 = undefined;
        var cic = dsp.filter.CicDecimator.init(&integ, &combs, 3, 2, 8);
        try std.testing.expectApproxEqAbs(@as(f64, 4096.0), cic.gain(), 1e-12);

        const dc_in = try alloc.alloc(i64, 256);
        defer alloc.free(dc_in);
        @memset(dc_in, 1);
        var dc_out: [32]i64 = undefined;
        const cnt = cic.process(&dc_out, dc_in);
        try std.testing.expectEqual(@as(usize, 32), cnt.produced);
        for (dc_out[10..]) |y| try std.testing.expectEqual(@as(i64, 4096), y);

        // Case B: N=3, M=1, R=4 -> exact integer spectral null at f = fs / (R*M) = fs / 4!
        // Input cos(2*pi*n/4) = {1000, 0, -1000, 0, ...} has zero quantization error -> exact 0 output
        var integ4: [3]i64 = undefined;
        var combs4: [3]i64 = undefined;
        var cic4 = dsp.filter.CicDecimator.init(&integ4, &combs4, 3, 1, 4);
        try std.testing.expectApproxEqAbs(@as(f64, 64.0), cic4.gain(), 1e-12);
        var null_in: [128]i64 = undefined;
        const quarter_wave = [4]i64{ 1000, 0, -1000, 0 };
        for (0..128) |i| null_in[i] = quarter_wave[i & 3];
        var null_out: [32]i64 = undefined;
        _ = cic4.process(&null_out, &null_in);
        for (null_out[6..]) |y| try std.testing.expectEqual(@as(i64, 0), y);
    }

    // 2. RBJ Audio EQ Cookbook 2nd-order Butterworth Lowpass (Q = 1/sqrt(2), fc = 1000 Hz, fs = 8000 Hz):
    //    exact DC gain = 1.0, Nyquist gain = 0.0, cutoff gain = 1/sqrt(2) (-3.0103 dB)
    {
        const w0 = std.math.tau * 1000.0 / 8000.0;
        const cos_w0 = @cos(w0);
        const alpha = @sin(w0) / (2.0 * std.math.sqrt1_2);
        const a0 = 1.0 + alpha;
        const coeffs = dsp.filter.BiquadCoeffs(f64){
            .b0 = ((1.0 - cos_w0) * 0.5) / a0,
            .b1 = (1.0 - cos_w0) / a0,
            .b2 = ((1.0 - cos_w0) * 0.5) / a0,
            .a1 = (-2.0 * cos_w0) / a0,
            .a2 = (1.0 - alpha) / a0,
        };

        var bq_dc = dsp.filter.Biquad(f64).init(coeffs);
        var y_dc: f64 = 0.0;
        for (0..512) |_| y_dc = bq_dc.step(1.0);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), y_dc, 1e-10);

        var bq_nyq = dsp.filter.Biquad(f64).init(coeffs);
        var y_nyq: f64 = 0.0;
        for (0..512) |i| y_nyq = bq_nyq.step(if ((i & 1) == 0) 1.0 else -1.0);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), y_nyq, 1e-10);

        var bq_fc = dsp.filter.Biquad(Cf64).init(coeffs);
        var y_fc = Cf64.zero();
        for (0..512) |i| {
            y_fc = bq_fc.step(Cf64.cis(w0 * @as(f64, @floatFromInt(i))));
        }
        try std.testing.expectApproxEqAbs(std.math.sqrt1_2, y_fc.mag(), 1e-8);
        try std.testing.expectApproxEqAbs(@as(f64, -3.0102999566), 20.0 * @log10(y_fc.mag()), 1e-6);
    }

    // 3. Polyphase FFT Filter Bank (PfbChannelizer) multi-channel tone separation (> 50 dB rejection)
    {
        const m_ch: usize = 8;
        const taps_per_ch: usize = 16;
        const proto_len: usize = m_ch * taps_per_ch;

        var plan8 = try dsp.fft.FftPlan(f64).init(alloc, m_ch);
        defer plan8.deinit(alloc);

        var proto: [proto_len]f64 = undefined;
        dsp.window.designLowpass(f64, &proto, 0.5 / @as(f64, @floatFromInt(m_ch)), .kaiser, dsp.window.kaiserBeta(80.0));
        var branch_taps: [proto_len]f64 = undefined;
        dsp.resample.PfbChannelizer(f64).buildBranchTaps(&branch_taps, &proto, m_ch);

        const histories = try alloc.alloc(Cf64, dsp.resample.PfbChannelizer(f64).historiesLen(m_ch, taps_per_ch));
        defer alloc.free(histories);
        var positions: [m_ch]usize = undefined;
        var in_buf: [m_ch]Cf64 = undefined;
        var pfb = dsp.resample.PfbChannelizer(f64).init(m_ch, taps_per_ch, &branch_taps, histories, &positions, &in_buf, &plan8);

        const pfb_scr = try alloc.alloc(Cf64, dsp.resample.PfbChannelizer(f64).scratchLen(m_ch));
        defer alloc.free(pfb_scr);

        // Inject pure tone in channel 3 at f = (3 + 0.05) * fs / M (slightly off-center to stress
        // passband flatness & adjacent-channel stopband rather than relying on exact FFT nulls!)
        const n_frames: usize = 48;
        var frame_in: [m_ch]Cf64 = undefined;
        var ch_out: [m_ch]Cf64 = undefined;
        var ch_pow: [m_ch]f64 = @splat(0.0);

        for (0..n_frames) |f| {
            for (0..m_ch) |j| {
                const sample_idx = f * m_ch + j;
                const ang = std.math.tau * (3.05 / @as(f64, @floatFromInt(m_ch))) * @as(f64, @floatFromInt(sample_idx));
                frame_in[j] = Cf64.cis(ang);
            }
            pfb.processFrame(&ch_out, &frame_in, pfb_scr);
            // Measure steady-state power after prototype transient settles (f >= taps_per_ch)
            if (f >= taps_per_ch) {
                for (0..m_ch) |c| ch_pow[c] += ch_out[c].magSq();
            }
        }

        try std.testing.expect(ch_pow[3] > 0.0);
        for (0..m_ch) |c| {
            if (c == 3) continue;
            const rej_db = 10.0 * @log10(ch_pow[3] / @max(ch_pow[c], 1e-30));
            try std.testing.expect(rej_db > 50.0);
        }
    }

    // 4. FM Discriminator (`dsp.demod.FmDiscriminator` & `dsp.fused.fmDiscriminator`)
    {
        const fs: f64 = 48000.0;
        const gain: f64 = fs / std.math.tau;
        for ([_]f64{ 3750.0, -6125.0 }) |df_hz| {
            var tone: [64]Cf64 = undefined;
            for (0..64) |i| {
                tone[i] = Cf64.cis(std.math.tau * (df_hz / fs) * @as(f64, @floatFromInt(i)));
            }
            var fm_demod = dsp.demod.FmDiscriminator(f64).init(gain);
            var out_demod: [64]f64 = undefined;
            fm_demod.process(&out_demod, &tone);

            var out_fused: [64]f64 = undefined;
            var prev = Cf64.one();
            dsp.fused.fmDiscriminator(f64, &out_fused, &tone, &prev, gain, .exact);

            for (1..64) |i| {
                try std.testing.expectApproxEqAbs(df_hz, out_demod[i], 1e-9);
                try std.testing.expectApproxEqAbs(df_hz, out_fused[i], 1e-9);
            }
        }
    }

    // 5. Moose (1994) repeated-preamble CFO estimator exact Hz recovery
    {
        const fs: f64 = 64000.0;
        const rep: usize = 64;
        var prng = std.Random.DefaultPrng.init(0xC0FF_EE01);
        const rand = prng.random();

        var base_sym: [rep]Cf64 = undefined;
        for (0..rep) |i| base_sym[i] = Cf64.cis(rand.float(f64) * std.math.tau);

        for ([_]f64{ 312.5, -425.75 }) |true_cfo| {
            var rx: [2 * rep]Cf64 = undefined;
            for (0..2 * rep) |i| {
                const rot = Cf64.cis(std.math.tau * (true_cfo / fs) * @as(f64, @floatFromInt(i)));
                rx[i] = base_sym[i % rep].mul(rot);
            }
            const est = dsp.demod.estimateCfoMoose(f64, &rx, rep, fs);
            try std.testing.expectApproxEqAbs(true_cfo, est, 1e-9);
        }
    }

    // 6. EVM exact dB on known AWGN-perturbed QPSK constellation
    {
        const n_sym: usize = 1024;
        const ref_syms = try alloc.alloc(Cf64, n_sym);
        defer alloc.free(ref_syms);
        const rx_syms = try alloc.alloc(Cf64, n_sym);
        defer alloc.free(rx_syms);

        const qpsk_pts = [4]Cf64{
            Cf64.init(std.math.sqrt1_2, std.math.sqrt1_2),
            Cf64.init(-std.math.sqrt1_2, std.math.sqrt1_2),
            Cf64.init(-std.math.sqrt1_2, -std.math.sqrt1_2),
            Cf64.init(std.math.sqrt1_2, -std.math.sqrt1_2),
        };

        // Case A: Exact constant-modulus error |e_k| = 0.1 -> exact EVM = 10%, -20.0 dB
        for (0..n_sym) |i| {
            ref_syms[i] = qpsk_pts[i & 3];
            const err = Cf64.cis(@as(f64, @floatFromInt(i)) * 0.73).scale(0.1);
            rx_syms[i] = ref_syms[i].add(err);
        }
        try std.testing.expectApproxEqAbs(@as(f64, 0.1), dsp.demod.evmRms(f64, rx_syms, ref_syms), 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 10.0), dsp.demod.evmPercent(f64, rx_syms, ref_syms), 1e-10);
        try std.testing.expectApproxEqAbs(@as(f64, -20.0), dsp.demod.evmDb(f64, rx_syms, ref_syms), 1e-10);

        // Case B: Deterministic Box-Muller AWGN scaled to exact target SNR = 25.0 dB -> EVM = -25.0 dB
        var prng = std.Random.DefaultPrng.init(0xE000_25DB);
        const rand = prng.random();
        const noise = try alloc.alloc(Cf64, n_sym);
        defer alloc.free(noise);
        var noise_p: f64 = 0.0;
        for (0..n_sym) |i| {
            const uni1 = @max(rand.float(f64), 1e-12);
            const uni2 = rand.float(f64);
            const r = @sqrt(-2.0 * @log(uni1));
            const z = Cf64.init(r * @cos(std.math.tau * uni2), r * @sin(std.math.tau * uni2));
            noise[i] = z;
            noise_p += z.magSq();
        }
        const target_rms = std.math.pow(f64, 10.0, -25.0 / 20.0);
        const scale = target_rms / @sqrt(noise_p / @as(f64, @floatFromInt(n_sym)));
        for (0..n_sym) |i| rx_syms[i] = ref_syms[i].add(noise[i].scale(scale));
        try std.testing.expectApproxEqAbs(@as(f64, -25.0), dsp.demod.evmDb(f64, rx_syms, ref_syms), 1e-10);
    }

    // 7. Barker-13 canonical radar/SDR autocorrelation sidelobe KAT (peak = 13, all sidelobes <= 1)
    {
        const barker13 = [13]f64{ 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1 };
        var ac: [13]f64 = undefined;
        dsp.corr.autocorrelate(f64, &ac, &barker13, .raw);
        try std.testing.expectApproxEqAbs(@as(f64, 13.0), ac[0], 1e-12);
        for (1..13) |lag| try std.testing.expect(@abs(ac[lag]) <= 1.0 + 1e-12);
    }

    // 8. Exhaustive 12-bit packed IQ corner values {-2048, -1, 0, 1, 2047}^2 + clamping + BE bytes
    {
        const corners = [5]i16{ -2048, -1, 0, 1, 2047 };
        var pairs: [25]Ci16 = undefined;
        var idx: usize = 0;
        for (corners) |iv| {
            for (corners) |qv| {
                pairs[idx] = Ci16.init(iv, qv);
                idx += 1;
            }
        }
        var packed_le: [75]u8 = undefined;
        try std.testing.expectEqual(@as(usize, 75), dsp.convert.pack12BitIqLe(&packed_le, &pairs));

        var unpacked_i16: [25]Ci16 = undefined;
        try std.testing.expectEqual(@as(usize, 25), dsp.convert.unpack12BitIqLeI16(&unpacked_i16, &packed_le));
        try std.testing.expectEqualSlices(Ci16, &pairs, &unpacked_i16);

        var unpacked_f64: [25]Cf64 = undefined;
        try std.testing.expectEqual(@as(usize, 25), dsp.convert.unpack12BitIqLeFloat(f64, &unpacked_f64, &packed_le));

        var fused_f64: [25]Cf64 = undefined;
        try std.testing.expectEqual(@as(usize, 25), dsp.fused.iqConvert(f64, &fused_f64, &packed_le, .packed_12bit_le, 1.0, null));

        for (0..25) |k| {
            const exp_i = @as(f64, @floatFromInt(pairs[k].re)) / 2048.0;
            const exp_q = @as(f64, @floatFromInt(pairs[k].im)) / 2048.0;
            try std.testing.expectApproxEqAbs(exp_i, unpacked_f64[k].re, 1e-15);
            try std.testing.expectApproxEqAbs(exp_q, unpacked_f64[k].im, 1e-15);
            try std.testing.expectApproxEqAbs(exp_i, fused_f64[k].re, 1e-15);
            try std.testing.expectApproxEqAbs(exp_q, fused_f64[k].im, 1e-15);
        }

        // Clamping out-of-range i16 inputs saturates cleanly to [-2048, 2047]
        const clamp_in = [2]Ci16{ Ci16.init(-32768, 32767), Ci16.init(-2049, 2048) };
        var clamp_bytes: [6]u8 = undefined;
        var clamp_out: [2]Ci16 = undefined;
        _ = dsp.convert.pack12BitIqLe(&clamp_bytes, &clamp_in);
        _ = dsp.convert.unpack12BitIqLeI16(&clamp_out, &clamp_bytes);
        try std.testing.expectEqualSlices(Ci16, &.{ Ci16.init(-2048, 2047), Ci16.init(-2048, 2047) }, &clamp_out);

        // Big-endian 12-bit packed KAT:
        // (-2048 = 0x800, 2047 = 0x7FF) -> [0x80, 0x07, 0xFF]
        // (-1    = 0xFFF, 1    = 0x001) -> [0xFF, 0xF0, 0x01]
        const be_bytes = [6]u8{ 0x80, 0x07, 0xFF, 0xFF, 0xF0, 0x01 };
        var be_out: [2]Ci16 = undefined;
        try std.testing.expectEqual(@as(usize, 2), dsp.convert.unpack12BitIqBeI16(&be_out, &be_bytes));
        try std.testing.expectEqualSlices(Ci16, &.{ Ci16.init(-2048, 2047), Ci16.init(-1, 1) }, &be_out);
    }
}

// =============================================================================
// 10. SEC 2 / NIST Elliptic Curve Field KATs, Crandall RNS, BinaryFuse8
//     & Classical Lattice Reduction KATs
//     References:
//       - NIST FIPS 186-5 (Digital Signature Standard, P-192, P-256, P-384):
//         https://doi.org/10.6028/NIST.FIPS.186-5
//       - SECG SEC 2 v2 (secp112r1, secp192r1, secp256r1, secp384r1):
//         https://www.secg.org/sec2-v2.pdf
//       - RFC 7748 (Curve25519 p = 2^255 - 19):
//         https://www.rfc-editor.org/rfc/rfc7748
//       - RFC 8032 (Ed25519 subgroup order l):
//         https://www.rfc-editor.org/rfc/rfc8032
//       - Ethereum EIP-196 (alt_bn128 / BN254 base field prime):
//         https://eips.ethereum.org/EIPS/eip-196
//       - Lenstra, Lenstra & Lovász (1982), Math. Ann. 261:
//         https://doi.org/10.1007/BF01457454
//       - Vallée (1991), Gauss' Algorithm Revisited, J. Algorithms 12(4):
//         https://doi.org/10.1016/0196-6774(91)90033-U
//       - Graf & Lemire (2022), Binary Fuse Filters, ACM JEA 27:
//         https://doi.org/10.1145/3510449
// =============================================================================

test "ref[10a]: SEC 2 / NIST P-192, P-256, P-384, BN254, Ed25519 Fermat Little Theorem KATs via SparseMont & curves" {
    @setEvalBranchQuota(80_000);

    const p192: u512 = 0xfffffffffffffffffffffffffffffffeffffffffffffffff;
    const p256: u512 = 0xffffffff00000001000000000000000000000000ffffffffffffffffffffffff;
    const p384: u512 = 0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffff0000000000000000ffffffff;
    const bn254: u512 = 0x30644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd47;
    const ed25519_p: u512 = (@as(u512, 1) << 255) - 19;
    const ed25519_l: u512 = 0x1000000000000000000000000000000014def9dea2f79cd65812631a5cf5d3ed;

    // Fermat's Little Theorem: a^(p - 1) == 1 (mod p) for all 4 lanes simultaneously
    inline for (.{ p192, p256, p384, bn254, ed25519_p, ed25519_l }) |p| {
        const L = comptime libexact.optimalRadix52Limbs(p);
        const Field = libexact.SparseMont(4, L, p);
        const bases = [4]u512{ 2, 3, 5, p - 2 };
        const base_mont = Field.toMont(Field.pack(bases));
        const res_mont = sparseMontPow(Field, base_mont, p - 1);
        const res = Field.unpack(Field.fromMont(res_mont));
        inline for (0..4) |lane| {
            try std.testing.expectEqual(@as(u512, 1), res[lane]);
        }
    }

    // SEC 2 v2 `secp112r1` & `curve125` Fermat Little Theorem KATs via `libexact.curves`
    {
        const p125 = libexact.curves.CURVE125_P;
        const b0 = libexact.wide_arith.pack3(2);
        const b1 = libexact.wide_arith.pack3(3);
        const one_p = libexact.wide_arith.pack3(1);
        var acc: libexact.curves.VecLimb3(2) = .{
            .l0 = .{ one_p[0], one_p[0] },
            .l1 = .{ one_p[1], one_p[1] },
            .l2 = .{ one_p[2], one_p[2] },
        };
        var base: libexact.curves.VecLimb3(2) = .{
            .l0 = .{ b0[0], b1[0] },
            .l1 = .{ b0[1], b1[1] },
            .l2 = .{ b0[2], b1[2] },
        };
        var e: u128 = p125 - 1;
        while (e > 0) : (e >>= 1) {
            if ((e & 1) == 1) acc = libexact.curves.mulCurve125(2, acc, base);
            base = libexact.curves.sqrCurve125(2, base);
        }
        const a0: [2]u64 = acc.l0;
        const a1: [2]u64 = acc.l1;
        const a2: [2]u64 = acc.l2;
        try std.testing.expectEqual(@as(u128, 1), libexact.wide_arith.unpack3(a0[0], a1[0], a2[0]));
        try std.testing.expectEqual(@as(u128, 1), libexact.wide_arith.unpack3(a0[1], a1[1], a2[1]));

        const p112 = libexact.curves.SECP112_P;
        var acc112: libexact.curves.VecLimb3(2) = .{
            .l0 = .{ one_p[0], one_p[0] },
            .l1 = .{ one_p[1], one_p[1] },
            .l2 = .{ one_p[2], one_p[2] },
        };
        var base112: libexact.curves.VecLimb3(2) = .{
            .l0 = .{ b0[0], b1[0] },
            .l1 = .{ b0[1], b1[1] },
            .l2 = .{ b0[2], b1[2] },
        };
        var e112: u128 = p112 - 1;
        while (e112 > 0) : (e112 >>= 1) {
            if ((e112 & 1) == 1) acc112 = libexact.curves.mulSecp112ModM(2, acc112, base112);
            base112 = libexact.curves.mulSecp112ModM(2, base112, base112);
        }
        const red112 = libexact.curves.reducePSecp112(2, acc112);
        const r0: [2]u64 = red112.l0;
        const r1: [2]u64 = red112.l1;
        const r2: [2]u64 = red112.l2;
        try std.testing.expectEqual(@as(u128, 1), libexact.wide_arith.unpack3(r0[0], r1[0], r2[0]));
        try std.testing.expectEqual(@as(u128, 1), libexact.wide_arith.unpack3(r0[1], r1[1], r2[1]));
    }

    // All 24 Crandall-50 RNS primes satisfy Fermat's Little Theorem & GarnerCrt24 1190-bit signed exact CRT
    {
        const rns = libexact.crandall_rns_fwht;
        for (rns.PRIMES) |p| {
            try std.testing.expectEqual(@as(u64, 1), rns.powMod50(2, p - 1, p));
            try std.testing.expectEqual(@as(u64, 1), rns.powMod50(3, p - 1, p));
        }
        const crt = libexact.GarnerCrt24.init();
        const huge_pos: rns.I1280 = (@as(rns.I1280, 1) << 1190) - 987_654_321;
        const huge_neg: rns.I1280 = -huge_pos;
        const res_pos = crt.decomposeSigned(huge_pos);
        const res_neg = crt.decomposeSigned(huge_neg);
        try std.testing.expectEqual(huge_pos, crt.reconstructSigned(&res_pos));
        try std.testing.expectEqual(huge_neg, crt.reconstructSigned(&res_neg));
    }

    // Graf-Lemire BinaryFuse8 frozen ABI & zero-false-negative / ~1/256 FPR KAT
    {
        const alloc = std.testing.allocator;
        var keys: [256]u64 = undefined;
        for (&keys, 0..) |*k, i| k.* = libexact.bfuse.keyHash(@intCast(i + 1), 0xBF08_0001);
        var owned = (try libexact.BinaryFuse8.build(alloc, &keys)).?;
        defer owned.deinit(alloc);
        const view = libexact.BinaryFuse8View.fromBytes(owned.bytes).?;
        for (keys) |k| try std.testing.expect(view.contains(k));
        var fp_count: usize = 0;
        for (0..4096) |j| {
            const miss_key = libexact.bfuse.keyHash(@intCast(1_000_000 + j), 0xDEAD_BEEF);
            if (view.contains(miss_key)) fp_count += 1;
        }
        // Expected ~16 false positives out of 4096 (~0.39%); verify well below 2%
        try std.testing.expect(fp_count < 82);
    }
}

test "ref[10b]: Classical lattice KATs: 2D Fibonacci worst-case Gauss & 4D unimodular-scrambled LLL" {
    // 1. 2D Fibonacci worst-case Gauss reduction (Vallée 1991):
    //    F_23 = 28657, F_24 = 46368, F_25 = 75025; Cassini: F_25*F_23 - F_24^2 = +1
    var v0 = [2]i64{ 75025, 46368 };
    var v1 = [2]i64{ 46368, 28657 };
    try std.testing.expectEqual(@as(i128, 1), @as(i128, v0[0]) * v1[1] - @as(i128, v0[1]) * v1[0]);

    libexact.gaussReduce2D(i64, &v0, &v1);
    const n0 = @as(i128, v0[0]) * v0[0] + @as(i128, v0[1]) * v0[1];
    const n1 = @as(i128, v1[0]) * v1[0] + @as(i128, v1[1]) * v1[1];
    const dot01 = @as(i128, v0[0]) * v1[0] + @as(i128, v0[1]) * v1[1];
    const det_after = @as(i128, v0[0]) * v1[1] - @as(i128, v0[1]) * v1[0];
    try std.testing.expectEqual(@as(i128, 1), n0);
    try std.testing.expectEqual(@as(i128, 1), n1);
    try std.testing.expectEqual(@as(i128, 0), dot01);
    try std.testing.expectEqual(@as(u128, 1), @abs(det_after));

    // Higher-order Fibonacci worst-case F_45, F_44, F_43 in i128
    var w0 = [2]i128{ 1_134_903_170, 701_408_733 };
    var w1 = [2]i128{ 701_408_733, 433_494_437 };
    libexact.gaussReduce2D(i128, &w0, &w1);
    try std.testing.expectEqual(@as(i128, 1), w0[0] * w0[0] + w0[1] * w0[1]);
    try std.testing.expectEqual(@as(i128, 1), w1[0] * w1[0] + w1[1] * w1[1]);
    try std.testing.expectEqual(@as(u128, 1), @abs(w0[0] * w1[1] - w0[1] * w1[0]));

    // 2. 4D unimodular-scrambled identity basis (|det| == 1) reducing back to exact orthonormal unit basis
    var basis: [4][4]i128 = .{
        .{ 1, 0, 0, 0 },
        .{ 0, 1, 0, 0 },
        .{ 0, 0, 1, 0 },
        .{ 0, 0, 0, 1 },
    };
    // Apply deterministic elementary row operations (preserves |det| == 1 exactly while creating huge skewed vectors)
    const ops = [_]struct { dst: usize, src: usize, k: i128 }{
        .{ .dst = 0, .src = 1, .k = 7 },
        .{ .dst = 2, .src = 0, .k = -5 },
        .{ .dst = 3, .src = 2, .k = 11 },
        .{ .dst = 1, .src = 3, .k = -3 },
        .{ .dst = 0, .src = 2, .k = 9 },
        .{ .dst = 3, .src = 1, .k = 4 },
        .{ .dst = 2, .src = 3, .k = -6 },
    };
    for (ops) |op| {
        for (0..4) |c| basis[op.dst][c] += op.k * basis[op.src][c];
    }
    try std.testing.expectEqual(@as(u128, 1), @abs(det4x4(&basis)));
    // Confirm scrambling produced large non-trivial vectors before LLL
    var init_norm0: i128 = 0;
    for (0..4) |c| init_norm0 += basis[0][c] * basis[0][c];
    try std.testing.expect(init_norm0 > 1000);

    // Reduce with f64 Cholesky-LLL
    var basis_f64 = basis;
    libexact.lllReduceEuclidean(4, i128, f64, &basis_f64, .{});
    try std.testing.expectEqual(@as(u128, 1), @abs(det4x4(&basis_f64)));
    for (0..4) |i| {
        var norm_sq: i128 = 0;
        for (0..4) |c| norm_sq += basis_f64[i][c] * basis_f64[i][c];
        try std.testing.expectEqual(@as(i128, 1), norm_sq);
        for (i + 1..4) |j| {
            var ip: i128 = 0;
            for (0..4) |c| ip += basis_f64[i][c] * basis_f64[j][c];
            try std.testing.expectEqual(@as(i128, 0), ip);
        }
    }

    // Also verify f128 LLL recovers exact shortest unit basis
    var basis_f128 = basis;
    libexact.lllReduceEuclidean(4, i128, f128, &basis_f128, .{});
    try std.testing.expectEqual(@as(u128, 1), @abs(det4x4(&basis_f128)));
    for (0..4) |i| {
        var norm_sq: i128 = 0;
        for (0..4) |c| norm_sq += basis_f128[i][c] * basis_f128[i][c];
        try std.testing.expectEqual(@as(i128, 1), norm_sq);
    }
}
