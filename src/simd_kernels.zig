//! Cross-Architecture Hardware-Accelerated Exact SIMD Kernels (`libexact.simd_kernels`).
//!
//! Provides portable, bit-exact multi-architecture parity across:
//!   - `x86_64`: AVX-512 VNNI (`vpdpbusd`), SHA-NI (`sha256rnds2`/`sha256msg1`/`sha256msg2`),
//!     GFNI (`vgf2p8affineqb`), BMI2 (`pextq`), and AVX-512 `vpternlogq`
//!   - `aarch64`: ARMv8.2 DotProd (`sdot`), ARMv8 Crypto SHA-2 (`sha256h`/`sha256h2`/
//!     `sha256su0`/`sha256su1`), ARMv8.0 NEON `tbl` 4-bit nibble LUTs, ARMv8.2 SHA-3
//!     (`eor3`/`bcax`)
//!   - `avx2`, `wasm32`/`wasm64` SIMD128, `riscv64`, and portable scalar/vector fallbacks
//!
//! Every hardware kernel is guarded by comptime target/backend checks and runtime
//! capability flags from `libexact.cpu.hostFeatures()`, and matches its scalar
//! reference bit-for-bit.
//!
//! Example:
//! ```zig
//! // 1) Auto-dispatched exact i8 x u8 -> i32 dot product (64-byte aligned/multiple)
//! var w: [64]i8 align(64) = @splat(2);
//! var x: [64]u8 align(64) = @splat(3);
//! try std.testing.expectEqual(@as(i32, 384), libexact.dotI8U8Auto(&w, &x));
//!
//! // 2) Parallel bit extract (BMI2 pextq / portable fallback)
//! try std.testing.expectEqual(@as(u64, 0b1011), libexact.pext64Auto(0b1101_0110, 0b1010_0110));
//!
//! // 3) FIPS 180-4 single-block SHA-256 compression (padded empty-message block)
//! var blk: [64]u8 = @splat(0);
//! blk[0] = 0x80;
//! var digest: [8]u32 = undefined;
//! libexact.sha256Compress1x(&libexact.SHA256_IV, &blk, &digest, libexact.hostFeatures().hasShaAccel());
//! try std.testing.expectEqual(@as(u32, 0xe3b0c442), digest[0]);
//!
//! // 4) 8x8 GF(2) affine byte transform (identity matrix ^ 0x5A)
//! const id_mat = [8]u8{ 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80 };
//! var bytes = [_]u8{ 0x00, 0xFF, 0xA5 };
//! libexact.gf2AffineTransform8x8(id_mat, 0x5A, &bytes, libexact.hostFeatures().hasGfni());
//! try std.testing.expectEqualSlices(u8, &.{ 0x5A, 0xA5, 0xFF }, &bytes);
//! ```
//!
//! Third-party license notice for the x86_64 SHA-NI kernels (`sha256Compress1x` /
//! `sha256Compress2x` x86_64 asm paths):
//! Derived from the Linux kernel's `lib/crypto/x86/sha256-ni-asm.S` (Intel Corporation,
//! Gulley/Chen 2015), distributed upstream under a dual BSD-3-Clause / GPLv2 license
//! and used here under the BSD-3-Clause license:
//!
//!   Copyright (c) 2015, Intel Corporation.
//!   Redistribution and use in source and binary forms, with or without
//!   modification, are permitted provided that the following conditions are met:
//!     * Redistributions of source code must retain the above copyright notice,
//!       this list of conditions and the following disclaimer.
//!     * Redistributions in binary form must reproduce the above copyright
//!       notice, this list of conditions and the following disclaimer in the
//!       documentation and/or other materials provided with the distribution.
//!     * Neither the name of Intel Corporation nor the names of its contributors
//!       may be used to endorse or promote products derived from this software
//!       without specific prior written permission.
//!   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
//!   AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
//!   IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
//!   ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
//!   LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
//!   CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
//!   SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
//!   INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
//!   CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
//!   ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
//!   POSSIBILITY OF SUCH DAMAGE.

const std = @import("std");
const builtin = @import("builtin");
const cpu = @import("cpu.zig");
const wide_arith = @import("wide_arith.zig");

const is_llvm = builtin.zig_backend == .stage2_llvm;
const can_x86_asm = builtin.cpu.arch == .x86_64 and is_llvm;
const can_arm_neon = builtin.cpu.arch == .aarch64 and is_llvm and builtin.cpu.arch.endian() == .little;
// Both ELF (Linux/BSD) and COFF (Windows ARM64) accept `.arch_extension` in LLVM's integrated
// AArch64 assembler, enabling runtime-dispatched DotProd/SHA-2 on portable baseline binaries.
const arm_supports_arch_ext = builtin.object_format == .elf or builtin.object_format == .coff;
const can_arm_dotprod = can_arm_neon and
    (arm_supports_arch_ext or std.Target.aarch64.featureSetHas(builtin.cpu.features, .dotprod));
const can_arm_sha2 = can_arm_neon and
    (arm_supports_arch_ext or std.Target.aarch64.featureSetHas(builtin.cpu.features, .sha2));

const arm_ext_dotprod = if (arm_supports_arch_ext) ".arch_extension dotprod\n" else "";
const arm_ext_sha2 = if (arm_supports_arch_ext) ".arch_extension sha2\n" else "";

// =============================================================================
// 1. Exact `i8 × u8 -> i32` Dot Products (AVX-512 VNNI / ARM64 DotProd / SIMD)
// =============================================================================

/// Exact scalar reference `i32` dot product `sum_j i32(w[j]) * i32(x[j])`
/// (signed `i8` weights, unsigned `u8` activations).
/// Safe non-overflow length bound in signed `i32`: `weights.len <= 65790` elements
/// (worst-case `|-128 * 255| = 32640` per element; `65790 * 32640 < 2^31`).
/// Above `65790` elements, accumulation wraps modulo `2^32` to match hardware `vpdpbusd`.
pub fn dotI8U8Scalar(weights: []const i8, x: []const u8) i32 {
    std.debug.assert(weights.len == x.len);
    var acc: i32 = 0;
    for (weights, x) |wv, xv| {
        acc +%= @as(i32, wv) * @as(i32, xv);
    }
    return acc;
}

/// Portable `@Vector(16, i32)` SIMD dot product (bit-exact match to `vpdpbusd` & `sdot`).
pub fn dotI8U8Simd(weights: []align(64) const i8, x: []align(64) const u8) i32 {
    std.debug.assert(weights.len == x.len and (weights.len & 63) == 0);
    const Vec16I32 = @Vector(16, i32);
    const Vec16I8 = @Vector(16, i8);
    const Vec16U8 = @Vector(16, u8);
    var acc: Vec16I32 = @splat(0);
    var off: usize = 0;
    while (off < weights.len) : (off += 64) {
        inline for (0..4) |g| {
            const wv = wide_arith.loadVec(Vec16I8, weights, off + g * 16);
            const xv = wide_arith.loadVec(Vec16U8, x, off + g * 16);
            const wi: Vec16I32 = wv;
            const xi: Vec16I32 = xv;
            acc +%= wi * xi;
        }
    }
    const lanes: [16]i32 = acc;
    var sum: i32 = 0;
    inline for (lanes) |v| sum +%= v;
    return sum;
}

/// Cross-architecture exact `i8 × u8 -> i32` dot product on 64-byte aligned,
/// 64-byte multiple slices:
///   - `x86_64` (`use_hw` = `hostFeatures().hasAvx512Vnni()`): 64B/inst `vpdpbusd`
///   - `aarch64` (`use_hw` = `hostFeatures().arm_dotprod`): ARMv8.2 `sdot` (splits
///     high bit `>= 128` dynamically when present so all `u8` values `0..255` are exact)
///   - Fallback: portable `@Vector(16, i32)` SIMD (AVX2 / NEON / WASM SIMD128 / scalar).
/// Safe non-overflow length bound in signed `i32`: `weights.len <= 65790` elements
/// (worst-case `|-128 * 255| = 32640` per element; `65790 * 32640 < 2^31`).
pub fn dotI8U8(weights: []align(64) const i8, x: []align(64) const u8, use_hw: bool) i32 {
    std.debug.assert(weights.len == x.len and (weights.len & 63) == 0);
    if (weights.len == 0) return 0;

    if (comptime can_x86_asm) {
        if (use_hw) {
            var acc: [16]i32 align(64) = @splat(0);
            var xp: [*]const u8 = x.ptr;
            var wp: [*]const i8 = weights.ptr;
            var n_blocks: usize = weights.len / 64;
            asm volatile (
                \\vpxord %%zmm0, %%zmm0, %%zmm0
                \\1:
                \\vmovdqu32 (%%rsi), %%zmm1
                \\vmovdqu32 (%%rdx), %%zmm2
                \\vpdpbusd %%zmm2, %%zmm1, %%zmm0
                \\addq $64, %%rsi
                \\addq $64, %%rdx
                \\decq %%rcx
                \\jnz 1b
                \\vmovdqu32 %%zmm0, (%%rdi)
                : [x_p] "+{rsi}" (xp),
                  [w_p] "+{rdx}" (wp),
                  [cnt] "+{rcx}" (n_blocks),
                : [out] "{rdi}" (&acc),
                : .{ .xmm0 = true, .xmm1 = true, .xmm2 = true, .ymm0 = true, .ymm1 = true, .ymm2 = true, .zmm0 = true, .zmm1 = true, .zmm2 = true, .cc = true, .memory = true });
            var sum: i32 = 0;
            inline for (acc) |v| sum +%= v;
            return sum;
        }
    } else if (comptime can_arm_dotprod) {
        if (use_hw) {
            var acc_lo: [4]i32 align(16) = @splat(0);
            var acc_hi: [4]i32 align(16) = @splat(0);
            var xp: [*]const u8 = x.ptr;
            var wp: [*]const i8 = weights.ptr;
            var n_chunks: usize = weights.len / 16;
            // Exact split for unsigned u8 in 0..255: x = (x & 0x7F) + ((x >> 7) << 7).
            // Both `x & 0x7F` (0..127) and `x >> 7` (0..1) are non-negative signed i8!
            asm volatile (arm_ext_dotprod ++
                    \\movi v0.4s, #0
                    \\movi v1.4s, #0
                    \\movi v6.16b, #0x7f
                    \\1:
                    \\ld1 {v2.16b}, [%[xp]], #16
                    \\ld1 {v3.16b}, [%[wp]], #16
                    \\and v4.16b, v2.16b, v6.16b
                    \\ushr v5.16b, v2.16b, #7
                    \\sdot v0.4s, v3.16b, v4.16b
                    \\sdot v1.4s, v3.16b, v5.16b
                    \\subs %[cnt], %[cnt], #1
                    \\b.ne 1b
                    \\st1 {v0.4s}, [%[out_lo]]
                    \\st1 {v1.4s}, [%[out_hi]]
                : [xp] "+r" (xp),
                  [wp] "+r" (wp),
                  [cnt] "+r" (n_chunks),
                : [out_lo] "r" (&acc_lo),
                  [out_hi] "r" (&acc_hi),
                : .{ .v0 = true, .v1 = true, .v2 = true, .v3 = true, .v4 = true, .v5 = true, .v6 = true, .nzcv = true, .memory = true });
            var lo_sum: i32 = 0;
            var hi_sum: i32 = 0;
            inline for (acc_lo) |v| lo_sum +%= v;
            inline for (acc_hi) |v| hi_sum +%= v;
            return lo_sum +% (hi_sum << 7);
        }
    }
    return dotI8U8Simd(weights, x);
}

/// Auto-dispatched `dotI8U8` using cached `cpu.hostFeatures()`.
pub inline fn dotI8U8Auto(weights: []align(64) const i8, x: []align(64) const u8) i32 {
    return dotI8U8(weights, x, cpu.hostFeatures().hasDotProdAccel());
}

/// Transposed 16-row parallel dot product:
/// For each 4-var group `g in 0..n_groups4` and row `r in 0..n_active` (`<= 16`),
/// `tile[g * 64 + r * 4 + 0..4]` holds signed weights `w[r][4*g .. 4*g+4]`.
/// Returns 16 exact `i32` dot products `dots[r] = sum_j i32(w[r][j]) * i32(x[j])`
/// for active rows `r < n_active`, and `0` for inactive rows `r >= n_active`.
/// Safe non-overflow length bound in signed `i32`: `4 * n_groups4 <= 65790` elements.
pub fn evalBatch16DotsI8U8(
    tile: []align(64) const i8,
    x: []align(64) const u8,
    n_groups4: usize,
    n_active: usize,
    use_hw: bool,
) [16]i32 {
    var dots: [16]i32 align(64) = @splat(0);
    std.debug.assert(n_active <= 16);
    if (n_groups4 == 0 or n_active == 0) return dots;
    std.debug.assert(tile.len >= n_groups4 * 64);
    std.debug.assert(x.len >= n_groups4 * 4);

    if (comptime can_x86_asm) {
        if (use_hw) {
            var xp: [*]const u8 = x.ptr;
            var tp: [*]const i8 = tile.ptr;
            var cnt: usize = n_groups4;
            asm volatile (
                \\vpxord %%zmm0, %%zmm0, %%zmm0
                \\1:
                \\vpbroadcastd (%%rsi), %%zmm1
                \\vmovdqu32 (%%rdx), %%zmm2
                \\vpdpbusd %%zmm2, %%zmm1, %%zmm0
                \\addq $4, %%rsi
                \\addq $64, %%rdx
                \\decq %%rcx
                \\jnz 1b
                \\vmovdqu32 %%zmm0, (%%rdi)
                : [x_p] "+{rsi}" (xp),
                  [t_p] "+{rdx}" (tp),
                  [c] "+{rcx}" (cnt),
                : [out] "{rdi}" (&dots),
                : .{ .xmm0 = true, .xmm1 = true, .xmm2 = true, .ymm0 = true, .ymm1 = true, .ymm2 = true, .zmm0 = true, .zmm1 = true, .zmm2 = true, .cc = true, .memory = true });
            for (n_active..16) |r| dots[r] = 0;
            return dots;
        }
    } else if (comptime can_arm_dotprod) {
        if (use_hw) {
            var dots_lo: [16]i32 align(16) = @splat(0);
            var dots_hi: [16]i32 align(16) = @splat(0);
            var xp: [*]const u8 = x.ptr;
            var tp: [*]const i8 = tile.ptr;
            var cnt: usize = n_groups4;
            // Process all 16 rows in 4×4-lane NEON accumulators using caller-saved v0..v7, v16..v23.
            asm volatile (arm_ext_dotprod ++
                    \\movi v0.4s, #0
                    \\movi v1.4s, #0
                    \\movi v2.4s, #0
                    \\movi v3.4s, #0
                    \\movi v16.4s, #0
                    \\movi v17.4s, #0
                    \\movi v18.4s, #0
                    \\movi v19.4s, #0
                    \\movi v22.16b, #0x7f
                    \\1:
                    \\ld1r {v20.4s}, [%[xp]], #4
                    \\and v21.16b, v20.16b, v22.16b
                    \\ushr v23.16b, v20.16b, #7
                    \\ld1 {v4.16b, v5.16b, v6.16b, v7.16b}, [%[tp]], #64
                    \\sdot v0.4s, v4.16b, v21.16b
                    \\sdot v1.4s, v5.16b, v21.16b
                    \\sdot v2.4s, v6.16b, v21.16b
                    \\sdot v3.4s, v7.16b, v21.16b
                    \\sdot v16.4s, v4.16b, v23.16b
                    \\sdot v17.4s, v5.16b, v23.16b
                    \\sdot v18.4s, v6.16b, v23.16b
                    \\sdot v19.4s, v7.16b, v23.16b
                    \\subs %[cnt], %[cnt], #1
                    \\b.ne 1b
                    \\st1 {v0.4s, v1.4s, v2.4s, v3.4s}, [%[out_lo]]
                    \\st1 {v16.4s, v17.4s, v18.4s, v19.4s}, [%[out_hi]]
                : [xp] "+r" (xp),
                  [tp] "+r" (tp),
                  [cnt] "+r" (cnt),
                : [out_lo] "r" (&dots_lo),
                  [out_hi] "r" (&dots_hi),
                : .{ .v0 = true, .v1 = true, .v2 = true, .v3 = true, .v4 = true, .v5 = true, .v6 = true, .v7 = true, .v16 = true, .v17 = true, .v18 = true, .v19 = true, .v20 = true, .v21 = true, .v22 = true, .v23 = true, .nzcv = true, .memory = true });
            const vlo: @Vector(16, i32) = dots_lo;
            const vhi: @Vector(16, i32) = dots_hi;
            dots = vlo +% (vhi << @as(@Vector(16, u5), @splat(7)));
            for (n_active..16) |r| dots[r] = 0;
            return dots;
        }
    }

    var acc: [16]i32 = @splat(0);
    for (0..n_groups4) |g| {
        const x0: i32 = x[g * 4 + 0];
        const x1: i32 = x[g * 4 + 1];
        const x2: i32 = x[g * 4 + 2];
        const x3: i32 = x[g * 4 + 3];
        const base = g * 64;
        for (0..n_active) |r| {
            const off = base + r * 4;
            acc[r] +%= @as(i32, tile[off + 0]) * x0 +
                @as(i32, tile[off + 1]) * x1 +
                @as(i32, tile[off + 2]) * x2 +
                @as(i32, tile[off + 3]) * x3;
        }
    }
    return acc;
}

/// Auto-dispatched `evalBatch16DotsI8U8` using cached `cpu.hostFeatures()`.
pub inline fn evalBatch16DotsI8U8Auto(
    tile: []align(64) const i8,
    x: []align(64) const u8,
    n_groups4: usize,
    n_active: usize,
) [16]i32 {
    return evalBatch16DotsI8U8(tile, x, n_groups4, n_active, cpu.hostFeatures().hasDotProdAccel());
}

// =============================================================================
// 2. SHA-256 Single-Block Compression (x86 SHA-NI / ARMv8 SHA-2 / Scalar)
// =============================================================================

/// FIPS 180-4 §4.2.2 SHA-256 round constants `K_0..K_63` (host `u32` order, 16-byte aligned):
/// first 32 bits of the fractional parts of the cube roots of the first 64 primes (`2..311`).
pub const SHA256_K align(16) = [64]u32{
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
};

/// FIPS 180-4 §5.3.3 SHA-256 initial hash value `H_0^(0)..H_7^(0)` (host `u32` order):
/// first 32 bits of the fractional parts of the square roots of the first 8 primes (`2..19`).
pub const SHA256_IV = [8]u32{
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
};

// Exact compile-time verification of all 8 `SHA256_IV` words (`floor(frac(sqrt(p)) * 2^32)`)
// and all 64 `SHA256_K` words (`floor(frac(cbrt(p)) * 2^32)`) via pure integer bounds.
comptime {
    @setEvalBranchQuota(10_000);
    var primes: [64]u64 = undefined;
    var found: usize = 0;
    var cand: u64 = 2;
    while (found < 64) : (cand += 1) {
        var is_prime = true;
        var d: u64 = 2;
        while (d * d <= cand) : (d += 1) {
            if (cand % d == 0) {
                is_prime = false;
                break;
            }
        }
        if (is_prime) {
            primes[found] = cand;
            found += 1;
        }
    }
    std.debug.assert(primes[0] == 2 and primes[7] == 19 and primes[63] == 311);
    for (0..8) |i| {
        const p: u128 = primes[i];
        var r: u128 = 1;
        while ((r + 1) * (r + 1) <= p) : (r += 1) {}
        const q: u128 = (r << 32) | @as(u128, SHA256_IV[i]);
        const target: u128 = p << 64;
        std.debug.assert(q * q < target and (q + 1) * (q + 1) > target);
    }
    for (0..64) |i| {
        const p: u128 = primes[i];
        var r: u128 = 1;
        while ((r + 1) * (r + 1) * (r + 1) <= p) : (r += 1) {}
        const q: u128 = (r << 32) | @as(u128, SHA256_K[i]);
        const target: u128 = p << 96;
        std.debug.assert(q * q * q < target and (q + 1) * (q + 1) * (q + 1) > target);
    }
}

/// SSSE3 `pshufb` byte-reversal control mask converting four big-endian 32-bit SHA-256
/// message words in one 128-bit XMM register to host little-endian `u32` lane order.
const x86_sha_shuf_mask: @Vector(16, u8) = .{
    0x03, 0x02, 0x01, 0x00, 0x07, 0x06, 0x05, 0x04,
    0x0b, 0x0a, 0x09, 0x08, 0x0f, 0x0e, 0x0d, 0x0c,
};

fn x86Round4x1(comptime i: u8, comptime m: [4][]const u8) []const u8 {
    return std.fmt.comptimePrint(
        \\movdqa {d}(%[kp]), %%xmm0
        \\paddd {s}, %%xmm0
        \\sha256rnds2 %%xmm1, %%xmm2
        \\
    , .{ i * 4, m[0] }) ++
        (if (i >= 12 and i < 60)
            std.fmt.comptimePrint(
                \\movdqa {s}, %%xmm7
                \\palignr $4, {s}, %%xmm7
                \\paddd %%xmm7, {s}
                \\sha256msg2 {s}, {s}
                \\
            , .{ m[0], m[3], m[1], m[0], m[1] })
        else
            "") ++
        \\punpckhqdq %%xmm0, %%xmm0
        \\sha256rnds2 %%xmm2, %%xmm1
        \\
    ++
        (if (i >= 4 and i < 52)
            std.fmt.comptimePrint(
                \\sha256msg1 {s}, {s}
                \\
            , .{ m[0], m[3] })
        else
            "");
}

fn x86RoundsAll1x() []const u8 {
    const win = [4][]const u8{ "%%xmm3", "%%xmm4", "%%xmm5", "%%xmm6" };
    var out: []const u8 = "";
    var base: u8 = 0;
    while (base < 64) : (base += 16) {
        var rot: u8 = 0;
        while (rot < 16) : (rot += 4) {
            var mm: [4][]const u8 = undefined;
            for (0..4) |j| mm[j] = win[(@as(usize, rot / 4) + j) % 4];
            out = out ++ x86Round4x1(base + rot, mm);
        }
    }
    return out;
}

fn x86Round4x2(comptime i: u8, comptime ma: [4][]const u8, comptime mb: [4][]const u8) []const u8 {
    return std.fmt.comptimePrint(
        \\movdqa {d}(%[kp]), %%xmm5
        \\movdqa %%xmm5, %%xmm6
        \\paddd {s}, %%xmm5
        \\paddd {s}, %%xmm6
        \\
    , .{ i * 4, ma[0], mb[0] }) ++
        (if (i < 48)
            std.fmt.comptimePrint(
                \\sha256msg1 {s}, {s}
                \\sha256msg1 {s}, {s}
                \\
            , .{ ma[1], ma[0], mb[1], mb[0] })
        else
            "") ++
        \\movdqa %%xmm5, %%xmm0
        \\sha256rnds2 %%xmm1, %%xmm2
        \\movdqa %%xmm6, %%xmm0
        \\sha256rnds2 %%xmm3, %%xmm4
        \\pshufd $0x0E, %%xmm5, %%xmm0
        \\sha256rnds2 %%xmm2, %%xmm1
        \\pshufd $0x0E, %%xmm6, %%xmm0
        \\sha256rnds2 %%xmm4, %%xmm3
        \\
    ++
        (if (i < 48)
            std.fmt.comptimePrint(
                \\movdqa {s}, %%xmm5
                \\movdqa {s}, %%xmm6
                \\palignr $4, {s}, %%xmm5
                \\palignr $4, {s}, %%xmm6
                \\paddd %%xmm5, {s}
                \\paddd %%xmm6, {s}
                \\sha256msg2 {s}, {s}
                \\sha256msg2 {s}, {s}
                \\
            , .{ ma[3], mb[3], ma[2], mb[2], ma[0], mb[0], ma[3], ma[0], mb[3], mb[0] })
        else
            "");
}

fn x86RoundsAll2x() []const u8 {
    const winA = [4][]const u8{ "%%xmm7", "%%xmm8", "%%xmm9", "%%xmm10" };
    const winB = [4][]const u8{ "%%xmm11", "%%xmm12", "%%xmm13", "%%xmm14" };
    var out: []const u8 = "";
    var base: u8 = 0;
    while (base < 64) : (base += 16) {
        var rot: u8 = 0;
        while (rot < 16) : (rot += 4) {
            var ma: [4][]const u8 = undefined;
            var mb: [4][]const u8 = undefined;
            for (0..4) |j| {
                ma[j] = winA[(@as(usize, rot / 4) + j) % 4];
                mb[j] = winB[(@as(usize, rot / 4) + j) % 4];
            }
            out = out ++ x86Round4x2(base + rot, ma, mb);
        }
    }
    return out;
}

fn armRound4x1(comptime i: u8, comptime m: [4][]const u8) []const u8 {
    return std.fmt.comptimePrint(
        \\ldr q16, [%[kp], #{d}]
        \\add v16.4s, v16.4s, {s}.4s
        \\mov v17.16b, v0.16b
        \\sha256h q0, q1, v16.4s
        \\sha256h2 q1, q17, v16.4s
        \\
    , .{ i * 4, m[0] }) ++
        (if (i < 48)
            std.fmt.comptimePrint(
                \\sha256su0 {s}.4s, {s}.4s
                \\sha256su1 {s}.4s, {s}.4s, {s}.4s
                \\
            , .{ m[0], m[1], m[0], m[2], m[3] })
        else
            "");
}

fn armRoundsAll1x() []const u8 {
    const win = [4][]const u8{ "v4", "v5", "v6", "v7" };
    var out: []const u8 = "";
    var base: u8 = 0;
    while (base < 64) : (base += 16) {
        var rot: u8 = 0;
        while (rot < 16) : (rot += 4) {
            var mm: [4][]const u8 = undefined;
            for (0..4) |j| mm[j] = win[(@as(usize, rot / 4) + j) % 4];
            out = out ++ armRound4x1(base + rot, mm);
        }
    }
    return out;
}

fn armRound4x2(comptime i: u8, comptime ma: [4][]const u8, comptime mb: [4][]const u8) []const u8 {
    return std.fmt.comptimePrint(
        \\ldr q28, [%[kp], #{d}]
        \\add v16.4s, v28.4s, {s}.4s
        \\add v18.4s, v28.4s, {s}.4s
        \\mov v17.16b, v0.16b
        \\mov v19.16b, v2.16b
        \\sha256h q0, q1, v16.4s
        \\sha256h q2, q3, v18.4s
        \\sha256h2 q1, q17, v16.4s
        \\sha256h2 q3, q19, v18.4s
        \\
    , .{ i * 4, ma[0], mb[0] }) ++
        (if (i < 48)
            std.fmt.comptimePrint(
                \\sha256su0 {s}.4s, {s}.4s
                \\sha256su0 {s}.4s, {s}.4s
                \\sha256su1 {s}.4s, {s}.4s, {s}.4s
                \\sha256su1 {s}.4s, {s}.4s, {s}.4s
                \\
            , .{ ma[0], ma[1], mb[0], mb[1], ma[0], ma[2], ma[3], mb[0], mb[2], mb[3] })
        else
            "");
}

fn armRoundsAll2x() []const u8 {
    const winA = [4][]const u8{ "v4", "v5", "v6", "v7" };
    const winB = [4][]const u8{ "v24", "v25", "v26", "v27" };
    var out: []const u8 = "";
    var base: u8 = 0;
    while (base < 64) : (base += 16) {
        var rot: u8 = 0;
        while (rot < 16) : (rot += 4) {
            var ma: [4][]const u8 = undefined;
            var mb: [4][]const u8 = undefined;
            for (0..4) |j| {
                ma[j] = winA[(@as(usize, rot / 4) + j) % 4];
                mb[j] = winB[(@as(usize, rot / 4) + j) % 4];
            }
            out = out ++ armRound4x2(base + rot, ma, mb);
        }
    }
    return out;
}

/// Portable FIPS 180-4 §6.2.2 word-level SHA-256 compression (host `u32` in/out).
/// Uses the FIPS 180-4 §4.1.2 bit-mixing schedules:
/// `sigma0 = ROTR^7 ^ ROTR^18 ^ SHR^3`, `sigma1 = ROTR^17 ^ ROTR^19 ^ SHR^10`,
/// `Sigma0 = ROTR^2 ^ ROTR^13 ^ ROTR^22`, `Sigma1 = ROTR^6 ^ ROTR^11 ^ ROTR^25`.
pub fn sha256CompressScalar(iv: *const [8]u32, m: *const [16]u32, out: *[8]u32) void {
    var w: [64]u32 = undefined;
    @memcpy(w[0..16], m);
    for (16..64) |i| {
        const s0 = std.math.rotr(u32, w[i - 15], 7) ^ std.math.rotr(u32, w[i - 15], 18) ^ (w[i - 15] >> 3);
        const s1 = std.math.rotr(u32, w[i - 2], 17) ^ std.math.rotr(u32, w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] +% s0 +% w[i - 7] +% s1;
    }
    var a = iv[0];
    var b = iv[1];
    var c = iv[2];
    var d = iv[3];
    var e = iv[4];
    var f = iv[5];
    var g = iv[6];
    var h = iv[7];
    for (0..64) |i| {
        const S1 = std.math.rotr(u32, e, 6) ^ std.math.rotr(u32, e, 11) ^ std.math.rotr(u32, e, 25);
        const ch = (e & f) ^ (~e & g);
        const t1 = h +% S1 +% ch +% SHA256_K[i] +% w[i];
        const S0 = std.math.rotr(u32, a, 2) ^ std.math.rotr(u32, a, 13) ^ std.math.rotr(u32, a, 22);
        const maj = (a & b) ^ (a & c) ^ (b & c);
        const t2 = S0 +% maj;
        h = g;
        g = f;
        f = e;
        e = d +% t1;
        d = c;
        c = b;
        b = a;
        a = t1 +% t2;
    }
    out[0] = iv[0] +% a;
    out[1] = iv[1] +% b;
    out[2] = iv[2] +% c;
    out[3] = iv[3] +% d;
    out[4] = iv[4] +% e;
    out[5] = iv[5] +% f;
    out[6] = iv[6] +% g;
    out[7] = iv[7] +% h;
}

/// Cross-architecture single-block SHA-256 compression (`blk` = 64 raw big-endian bytes):
///   - `x86_64` (ReleaseSafe/Fast/Small + SHA-NI): Intel SHA-NI `sha256rnds2`
///   - `aarch64` (ARMv8 SHA-2): `sha256h`/`sha256h2`/`sha256su0`/`sha256su1`
///   - Fallback: portable FIPS 180-4 scalar.
pub fn sha256Compress1x(
    iv: *const [8]u32,
    blk: *const [64]u8,
    out: *[8]u32,
    use_hw: bool,
) void {
    if (comptime can_x86_asm and builtin.mode != .debug) {
        if (use_hw) {
            asm volatile (
                \\movdqu 0*16(%[iv]), %%xmm1
                \\movdqu 1*16(%[iv]), %%xmm2
                \\movdqa %%xmm1, %%xmm7
                \\punpcklqdq %%xmm2, %%xmm1
                \\punpckhqdq %%xmm7, %%xmm2
                \\pshufd $0x1B, %%xmm1, %%xmm1
                \\pshufd $0xB1, %%xmm2, %%xmm2
                \\movdqu 0*16(%[da]), %%xmm3
                \\movdqu 1*16(%[da]), %%xmm4
                \\movdqu 2*16(%[da]), %%xmm5
                \\movdqu 3*16(%[da]), %%xmm6
                \\pshufb %[shuf], %%xmm3
                \\pshufb %[shuf], %%xmm4
                \\pshufb %[shuf], %%xmm5
                \\pshufb %[shuf], %%xmm6
                \\movdqa %%xmm1, %%xmm9
                \\movdqa %%xmm2, %%xmm10
                \\
            ++ x86RoundsAll1x() ++
                \\paddd %%xmm9, %%xmm1
                \\paddd %%xmm10, %%xmm2
                \\movdqa %%xmm1, %%xmm7
                \\punpcklqdq %%xmm2, %%xmm1
                \\punpckhqdq %%xmm7, %%xmm2
                \\pshufd $0xB1, %%xmm1, %%xmm1
                \\pshufd $0x1B, %%xmm2, %%xmm2
                \\movdqu %%xmm2, 0*16(%[oa])
                \\movdqu %%xmm1, 1*16(%[oa])
                :
                : [iv] "{rax}" (iv),
                  [da] "{rsi}" (blk),
                  [oa] "{rdi}" (out),
                  [kp] "{r9}" (&SHA256_K),
                  [shuf] "x" (x86_sha_shuf_mask),
                : .{ .memory = true, .xmm0 = true, .xmm1 = true, .xmm2 = true, .xmm3 = true, .xmm4 = true, .xmm5 = true, .xmm6 = true, .xmm7 = true, .xmm8 = true, .xmm9 = true, .xmm10 = true });
            return;
        }
    } else if (comptime can_arm_sha2) {
        if (use_hw) {
            asm volatile (arm_ext_sha2 ++
                    \\ld1 {v0.4s, v1.4s}, [%[iv]]
                    \\mov v20.16b, v0.16b
                    \\mov v21.16b, v1.16b
                    \\ld1 {v4.16b, v5.16b, v6.16b, v7.16b}, [%[da]]
                    \\rev32 v4.16b, v4.16b
                    \\rev32 v5.16b, v5.16b
                    \\rev32 v6.16b, v6.16b
                    \\rev32 v7.16b, v7.16b
                    \\
                ++ armRoundsAll1x() ++
                    \\add v0.4s, v0.4s, v20.4s
                    \\add v1.4s, v1.4s, v21.4s
                    \\st1 {v0.4s, v1.4s}, [%[oa]]
                :
                : [iv] "r" (iv),
                  [da] "r" (blk),
                  [oa] "r" (out),
                  [kp] "r" (&SHA256_K),
                : .{ .memory = true, .v0 = true, .v1 = true, .v4 = true, .v5 = true, .v6 = true, .v7 = true, .v16 = true, .v17 = true, .v20 = true, .v21 = true });
            return;
        }
    }
    var m: [16]u32 = undefined;
    for (&m, 0..) |*word, i| {
        word.* = std.mem.readInt(u32, blk[i * 4 ..][0..4], .big);
    }
    sha256CompressScalar(iv, &m, out);
}

/// Cross-architecture 2-stream interleaved SHA-256 block compression (`blk_a`/`blk_b` = 64 raw BE bytes):
///   - `x86_64` (Release + SHA-NI): 2-stream interleaved `sha256rnds2`
///   - `aarch64` (ARMv8 SHA-2): 2-stream interleaved `sha256h`/`sha256h2`
///   - Fallback: portable FIPS 180-4 scalar.
pub fn sha256Compress2x(
    iv: *const [8]u32,
    blk_a: *const [64]u8,
    blk_b: *const [64]u8,
    out_a: *[8]u32,
    out_b: *[8]u32,
    use_hw: bool,
) void {
    if (comptime can_x86_asm and builtin.mode != .debug) {
        if (use_hw) {
            var scr: [64]u8 align(16) = undefined;
            asm volatile (
                \\movdqu 0*16(%[iv]), %%xmm1
                \\movdqu 1*16(%[iv]), %%xmm2
                \\movdqa %%xmm1, %%xmm5
                \\punpcklqdq %%xmm2, %%xmm1
                \\punpckhqdq %%xmm5, %%xmm2
                \\pshufd $0x1B, %%xmm1, %%xmm1
                \\pshufd $0xB1, %%xmm2, %%xmm2
                \\movdqa %%xmm1, %%xmm3
                \\movdqa %%xmm2, %%xmm4
                \\movdqu 0*16(%[da]), %%xmm7
                \\movdqu 0*16(%[db]), %%xmm11
                \\movdqu 1*16(%[da]), %%xmm8
                \\movdqu 1*16(%[db]), %%xmm12
                \\movdqu 2*16(%[da]), %%xmm9
                \\movdqu 2*16(%[db]), %%xmm13
                \\movdqu 3*16(%[da]), %%xmm10
                \\movdqu 3*16(%[db]), %%xmm14
                \\pshufb %[shuf], %%xmm7
                \\pshufb %[shuf], %%xmm11
                \\pshufb %[shuf], %%xmm8
                \\pshufb %[shuf], %%xmm12
                \\pshufb %[shuf], %%xmm9
                \\pshufb %[shuf], %%xmm13
                \\pshufb %[shuf], %%xmm10
                \\pshufb %[shuf], %%xmm14
                \\movdqa %%xmm1, 0*16(%[scr])
                \\movdqa %%xmm3, 1*16(%[scr])
                \\movdqa %%xmm2, 2*16(%[scr])
                \\movdqa %%xmm4, 3*16(%[scr])
                \\
            ++ x86RoundsAll2x() ++
                \\paddd 0*16(%[scr]), %%xmm1
                \\paddd 1*16(%[scr]), %%xmm3
                \\paddd 2*16(%[scr]), %%xmm2
                \\paddd 3*16(%[scr]), %%xmm4
                \\movdqa %%xmm1, %%xmm5
                \\punpcklqdq %%xmm2, %%xmm1
                \\punpckhqdq %%xmm5, %%xmm2
                \\pshufd $0xB1, %%xmm1, %%xmm1
                \\pshufd $0x1B, %%xmm2, %%xmm2
                \\movdqu %%xmm2, 0*16(%[oa])
                \\movdqu %%xmm1, 1*16(%[oa])
                \\movdqa %%xmm3, %%xmm5
                \\punpcklqdq %%xmm4, %%xmm3
                \\punpckhqdq %%xmm5, %%xmm4
                \\pshufd $0xB1, %%xmm3, %%xmm3
                \\pshufd $0x1B, %%xmm4, %%xmm4
                \\movdqu %%xmm4, 0*16(%[ob])
                \\movdqu %%xmm3, 1*16(%[ob])
                :
                : [iv] "{rax}" (iv),
                  [da] "{rsi}" (blk_a),
                  [db] "{rdx}" (blk_b),
                  [oa] "{rdi}" (out_a),
                  [ob] "{rcx}" (out_b),
                  [scr] "{r8}" (&scr),
                  [kp] "{r9}" (&SHA256_K),
                  [shuf] "x" (x86_sha_shuf_mask),
                : .{ .memory = true, .xmm0 = true, .xmm1 = true, .xmm2 = true, .xmm3 = true, .xmm4 = true, .xmm5 = true, .xmm6 = true, .xmm7 = true, .xmm8 = true, .xmm9 = true, .xmm10 = true, .xmm11 = true, .xmm12 = true, .xmm13 = true, .xmm14 = true });
            return;
        }
    } else if (comptime can_arm_sha2) {
        if (use_hw) {
            asm volatile (arm_ext_sha2 ++
                    \\ld1 {v0.4s, v1.4s}, [%[iv]]
                    \\mov v2.16b, v0.16b
                    \\mov v3.16b, v1.16b
                    \\mov v20.16b, v0.16b
                    \\mov v21.16b, v1.16b
                    \\mov v22.16b, v0.16b
                    \\mov v23.16b, v1.16b
                    \\ld1 {v4.16b, v5.16b, v6.16b, v7.16b}, [%[da]]
                    \\ld1 {v24.16b, v25.16b, v26.16b, v27.16b}, [%[db]]
                    \\rev32 v4.16b, v4.16b
                    \\rev32 v5.16b, v5.16b
                    \\rev32 v6.16b, v6.16b
                    \\rev32 v7.16b, v7.16b
                    \\rev32 v24.16b, v24.16b
                    \\rev32 v25.16b, v25.16b
                    \\rev32 v26.16b, v26.16b
                    \\rev32 v27.16b, v27.16b
                    \\
                ++ armRoundsAll2x() ++
                    \\add v0.4s, v0.4s, v20.4s
                    \\add v1.4s, v1.4s, v21.4s
                    \\add v2.4s, v2.4s, v22.4s
                    \\add v3.4s, v3.4s, v23.4s
                    \\st1 {v0.4s, v1.4s}, [%[oa]]
                    \\st1 {v2.4s, v3.4s}, [%[ob]]
                :
                : [iv] "r" (iv),
                  [da] "r" (blk_a),
                  [db] "r" (blk_b),
                  [oa] "r" (out_a),
                  [ob] "r" (out_b),
                  [kp] "r" (&SHA256_K),
                : .{ .memory = true, .v0 = true, .v1 = true, .v2 = true, .v3 = true, .v4 = true, .v5 = true, .v6 = true, .v7 = true, .v16 = true, .v17 = true, .v18 = true, .v19 = true, .v20 = true, .v21 = true, .v22 = true, .v23 = true, .v24 = true, .v25 = true, .v26 = true, .v27 = true, .v28 = true });
            return;
        }
    }
    var ma: [16]u32 = undefined;
    var mb: [16]u32 = undefined;
    for (0..16) |i| {
        ma[i] = std.mem.readInt(u32, blk_a[i * 4 ..][0..4], .big);
        mb[i] = std.mem.readInt(u32, blk_b[i * 4 ..][0..4], .big);
    }
    sha256CompressScalar(iv, &ma, out_a);
    sha256CompressScalar(iv, &mb, out_b);
}

// =============================================================================
// 3. 8x8 GF(2) Affine Vector Transform (x86 GFNI / ARM64 NEON `tbl` / 4-bit LUT)
// =============================================================================

/// Low 4-bit nibble mask for Method-of-Four-Russians 16-entry GF(2) lookup tables.
const NIBBLE_MASK: u8 = 0x0f;

/// Build the two 16-byte 4-bit nibble lookup tables for `y = M*x ^ xor_const` over GF(2)^8.
inline fn buildGf2NibbleLuts(mat_rows: [8]u8, xor_const: u8) struct { lo: [16]u8, hi: [16]u8 } {
    var lo: [16]u8 = undefined;
    var hi: [16]u8 = undefined;
    inline for (0..16) |nib| {
        const x_lo: u8 = @intCast(nib);
        const x_hi: u8 = @intCast(nib << 4);
        var y_lo: u8 = 0;
        var y_hi: u8 = xor_const;
        inline for (0..8) |r| {
            y_lo |= @as(u8, @intCast(@popCount(mat_rows[r] & x_lo) & 1)) << @intCast(r);
            y_hi ^= @as(u8, @intCast(@popCount(mat_rows[r] & x_hi) & 1)) << @intCast(r);
        }
        lo[nib] = y_lo;
        hi[nib] = y_hi;
    }
    return .{ .lo = lo, .hi = hi };
}

/// Apply an 8×8 GF(2) affine transform `y.bit[r] = parity(mat_rows[r] & x) ^ xor_const.bit[r]`
/// in-place to every byte in `xs`:
///   - `x86_64` (`use_hw` = `hostFeatures().hasGfni()`): `vgf2p8affineqb` (16 bytes/inst)
///   - `aarch64` (baseline NEON): 2× `tbl` + `eor` over 4-bit nibble LUTs (16 bytes/iter)
///   - Fallback (AVX2 / WASM / scalar): Method-of-Four-Russians 4-bit nibble LUTs.
pub fn gf2AffineTransform8x8(mat_rows: [8]u8, xor_const: u8, xs: []u8, use_hw: bool) void {
    if (xs.len == 0) return;

    if (comptime can_x86_asm) {
        if (use_hw) {
            // VGF2P8AFFINEQB spec: ret.bit[r] = parity(A.byte[7 - r] & x) ^ imm8.bit[r]
            var a_qw: u64 = 0;
            inline for (0..8) |r| {
                a_qw |= @as(u64, mat_rows[r]) << @intCast((7 - r) * 8);
            }
            const mat_pair: [2]u64 align(16) = .{ a_qw, a_qw };
            const xor_vec: @Vector(16, u8) = @splat(xor_const);
            var idx: usize = 0;
            while (idx + 16 <= xs.len) : (idx += 16) {
                var chunk: [16]u8 align(16) = undefined;
                @memcpy(&chunk, xs[idx..][0..16]);
                asm volatile (
                    \\vmovdqu (%%rdi), %%xmm0
                    \\vgf2p8affineqb $0, (%%rsi), %%xmm0, %%xmm0
                    \\vmovdqu %%xmm0, (%%rdi)
                    :
                    : [buf] "{rdi}" (&chunk),
                      [mat] "{rsi}" (&mat_pair),
                    : .{ .xmm0 = true, .ymm0 = true, .zmm0 = true, .memory = true });
                if (xor_const != 0) {
                    const v: @Vector(16, u8) = chunk;
                    chunk = v ^ xor_vec;
                }
                @memcpy(xs[idx..][0..16], &chunk);
            }
            if (idx < xs.len) {
                var tail: [16]u8 align(16) = @splat(0);
                const rem = xs.len - idx;
                @memcpy(tail[0..rem], xs[idx..]);
                asm volatile (
                    \\vmovdqu (%%rdi), %%xmm0
                    \\vgf2p8affineqb $0, (%%rsi), %%xmm0, %%xmm0
                    \\vmovdqu %%xmm0, (%%rdi)
                    :
                    : [buf] "{rdi}" (&tail),
                      [mat] "{rsi}" (&mat_pair),
                    : .{ .xmm0 = true, .ymm0 = true, .zmm0 = true, .memory = true });
                if (xor_const != 0) {
                    const v: @Vector(16, u8) = tail;
                    tail = v ^ xor_vec;
                }
                @memcpy(xs[idx..], tail[0..rem]);
            }
            return;
        }
    }

    const luts = buildGf2NibbleLuts(mat_rows, xor_const);

    if (comptime can_arm_neon) {
        var idx: usize = 0;
        if (xs.len >= 16) {
            const lo_ptr: [*]const u8 = &luts.lo;
            const hi_ptr: [*]const u8 = &luts.hi;
            var p: [*]u8 = xs.ptr;
            var n_blocks: usize = xs.len / 16;
            asm volatile (
                \\ld1 {v0.16b}, [%[lo]]
                \\ld1 {v1.16b}, [%[hi]]
                \\movi v2.16b, #0x0f
                \\1:
                \\ld1 {v3.16b}, [%[p]]
                \\and v4.16b, v3.16b, v2.16b
                \\ushr v5.16b, v3.16b, #4
                \\tbl v4.16b, {v0.16b}, v4.16b
                \\tbl v5.16b, {v1.16b}, v5.16b
                \\eor v3.16b, v4.16b, v5.16b
                \\st1 {v3.16b}, [%[p]], #16
                \\subs %[cnt], %[cnt], #1
                \\b.ne 1b
                : [p] "+r" (p),
                  [cnt] "+r" (n_blocks),
                : [lo] "r" (lo_ptr),
                  [hi] "r" (hi_ptr),
                : .{ .v0 = true, .v1 = true, .v2 = true, .v3 = true, .v4 = true, .v5 = true, .nzcv = true, .memory = true });
            idx = (xs.len / 16) * 16;
        }
        for (xs[idx..]) |*xp| {
            const x = xp.*;
            xp.* = luts.lo[x & NIBBLE_MASK] ^ luts.hi[x >> 4];
        }
        return;
    }

    for (xs) |*xp| {
        const x = xp.*;
        xp.* = luts.lo[x & NIBBLE_MASK] ^ luts.hi[x >> 4];
    }
}

/// Auto-dispatched `gf2AffineTransform8x8` using cached `cpu.hostFeatures()`.
pub inline fn gf2AffineTransform8x8Auto(mat_rows: [8]u8, xor_const: u8, xs: []u8) void {
    gf2AffineTransform8x8(mat_rows, xor_const, xs, cpu.hostFeatures().hasGfni());
}

// =============================================================================
// 4. Parallel Bit Extract (`pext64`): BMI2 / Portable SWAR Fallback
// =============================================================================

/// Portable parallel bit extract matching x86 BMI2 `pextq`:
/// compresses all bits of `src` at set positions of `mask` into the low bits of the result.
pub inline fn pext64Portable(src: u64, mask_in: u64) u64 {
    var m = mask_in;
    var res: u64 = 0;
    var bit: u64 = 1;
    while (m != 0) {
        const lsb = m & (0 -% m);
        if ((src & lsb) != 0) res |= bit;
        m ^= lsb;
        bit <<= 1;
    }
    return res;
}

/// Cross-architecture `pext64`: uses hardware BMI2 `pextq` on x86_64 when `use_bmi2` is true,
/// and `pext64Portable` on ARM64, RISC-V, WASM, and non-BMI2 x86_64.
pub inline fn pext64(src: u64, mask: u64, use_bmi2: bool) u64 {
    if (comptime can_x86_asm) {
        if (use_bmi2) {
            return asm ("pextq %[mask], %[src], %[ret]"
                : [ret] "=r" (-> u64),
                : [src] "r" (src),
                  [mask] "r" (mask),
            );
        }
    }
    return pext64Portable(src, mask);
}

/// Auto-dispatched `pext64` using cached `cpu.hostFeatures().bmi2`.
pub inline fn pext64Auto(src: u64, mask: u64) u64 {
    return pext64(src, mask, cpu.hostFeatures().bmi2);
}

// =============================================================================
// 5. Fused 3-Input 512-bit Boolean LUT (`ternlog3U64x8`)
// =============================================================================

/// Evaluate any 3-input Boolean truth table `imm8` across 512 parallel bit lanes
/// (`@Vector(8, u64)`), matching x86 `VPTERNLOGQ` bit indexing:
/// `imm8` bit `(a << 2) | (b << 1) | c`.
/// LLVM lowers common 3-input forms directly to `vpternlogq` on AVX-512F,
/// `eor3`/`bcax` on ARMv8.2-SHA3, NEON `bsl`/`eor`/`and`/`orr` on ARM64,
/// and SIMD128 `bitselect`/bitwise ops on WebAssembly.
pub inline fn ternlog3U64x8(
    comptime imm8: u8,
    a: @Vector(8, u64),
    b: @Vector(8, u64),
    c: @Vector(8, u64),
) @Vector(8, u64) {
    const Vec = @Vector(8, u64);
    const zero: Vec = @splat(0);
    const ones: Vec = @splat(~@as(u64, 0));

    return switch (imm8) {
        0x00 => zero,
        0xFF => ones,
        0xF0 => a,
        0x0F => ~a,
        0xCC => b,
        0x33 => ~b,
        0xAA => c,
        0x55 => ~c,
        0x96 => a ^ b ^ c, // 3-input XOR (vpternlogq / ARMv8.2 eor3)
        0x69 => ~(a ^ b ^ c), // 3-input XNOR
        0xE8 => (a & b) | ((a ^ b) & c), // 3-input majority
        0xCA => (a & b) | (~a & c), // ITE(a, b, c)
        0xAC => (a & c) | (~a & b), // ITE(a, c, b)
        0x80 => a & b & c, // 3-input AND
        0xFE => a | b | c, // 3-input OR
        else => blk: {
            // Canonical Shannon expansion: (~a & f0(b,c)) | (a & f1(b,c))
            const f0 = eval2U64x8(imm8 & 0x0F, b, c);
            const f1 = eval2U64x8(imm8 >> 4, b, c);
            if ((imm8 & 0x0F) == (imm8 >> 4)) break :blk f0;
            break :blk (a & f1) | (~a & f0);
        },
    };
}

inline fn eval2U64x8(comptime tt4: u4, b: @Vector(8, u64), c: @Vector(8, u64)) @Vector(8, u64) {
    const Vec = @Vector(8, u64);
    const zero: Vec = @splat(0);
    const ones: Vec = @splat(~@as(u64, 0));
    return switch (tt4) {
        0x0 => zero,
        0x1 => ~(b | c),
        0x2 => ~b & c,
        0x3 => ~b,
        0x4 => b & ~c,
        0x5 => ~c,
        0x6 => b ^ c,
        0x7 => ~(b & c),
        0x8 => b & c,
        0x9 => ~(b ^ c),
        0xA => c,
        0xB => ~b | c,
        0xC => b,
        0xD => b | ~c,
        0xE => b | c,
        0xF => ones,
    };
}

// =============================================================================
// Unit Tests
// =============================================================================

test "simd_kernels: dotI8U8 and evalBatch16DotsI8U8 match scalar across full u8 range" {
    var prng = std.Random.DefaultPrng.init(0x51AD_0001);
    const rand = prng.random();
    const feats = cpu.hostFeatures();

    var w: [256]i8 align(64) = undefined;
    var x_bool: [256]u8 align(64) = undefined;
    var x_full: [256]u8 align(64) = undefined;
    for (0..256) |i| {
        w[i] = rand.intRangeAtMost(i8, -127, 127);
        x_bool[i] = rand.int(u1);
        x_full[i] = rand.int(u8);
    }

    const ref_bool = dotI8U8Scalar(&w, &x_bool);
    const ref_full = dotI8U8Scalar(&w, &x_full);

    try std.testing.expectEqual(ref_bool, dotI8U8Simd(&w, &x_bool));
    try std.testing.expectEqual(ref_full, dotI8U8Simd(&w, &x_full));
    try std.testing.expectEqual(ref_bool, dotI8U8(&w, &x_bool, feats.hasDotProdAccel()));
    try std.testing.expectEqual(ref_full, dotI8U8(&w, &x_full, feats.hasDotProdAccel()));
    try std.testing.expectEqual(ref_full, dotI8U8Auto(&w, &x_full));

    // Batch-16 transposed tile verification (including inactive-row zero parity for n_active < 16)
    var tile: [64 * 64]i8 align(64) = undefined;
    for (&tile) |*v| v.* = rand.intRangeAtMost(i8, -127, 127);
    for ([_]usize{ 0, 1, 5, 15, 16 }) |n_act| {
        const got_sw = evalBatch16DotsI8U8(&tile, &x_full, 64, n_act, false);
        const got_hw = evalBatch16DotsI8U8(&tile, &x_full, 64, n_act, feats.hasDotProdAccel());
        try std.testing.expectEqualSlices(i32, &got_sw, &got_hw);
        for (n_act..16) |r| {
            try std.testing.expectEqual(@as(i32, 0), got_hw[r]);
        }
    }
}

test "simd_kernels: sha256Compress1x and sha256Compress2x match FIPS 180-4 scalar" {
    var prng = std.Random.DefaultPrng.init(0x51AD_0002);
    const rand = prng.random();
    const feats = cpu.hostFeatures();

    var blk_a: [64]u8 = undefined;
    var blk_b: [64]u8 = undefined;
    var ma: [16]u32 = undefined;
    var mb: [16]u32 = undefined;
    var ref_a: [8]u32 = undefined;
    var ref_b: [8]u32 = undefined;
    var out_a: [8]u32 = undefined;
    var out_b: [8]u32 = undefined;

    for (0..8) |_| {
        for (0..16) |i| {
            ma[i] = rand.int(u32);
            mb[i] = rand.int(u32);
            std.mem.writeInt(u32, blk_a[i * 4 ..][0..4], ma[i], .big);
            std.mem.writeInt(u32, blk_b[i * 4 ..][0..4], mb[i], .big);
        }
        sha256CompressScalar(&SHA256_IV, &ma, &ref_a);
        sha256CompressScalar(&SHA256_IV, &mb, &ref_b);

        sha256Compress1x(&SHA256_IV, &blk_a, &out_a, feats.hasShaAccel());
        try std.testing.expectEqualSlices(u32, &ref_a, &out_a);

        sha256Compress2x(&SHA256_IV, &blk_a, &blk_b, &out_a, &out_b, feats.hasShaAccel());
        try std.testing.expectEqualSlices(u32, &ref_a, &out_a);
        try std.testing.expectEqualSlices(u32, &ref_b, &out_b);
    }
}

test "simd_kernels: gf2AffineTransform8x8 matches bit-exact reference for all lengths" {
    var prng = std.Random.DefaultPrng.init(0x51AD_0003);
    const rand = prng.random();
    const feats = cpu.hostFeatures();

    var mat: [8]u8 = undefined;
    for (&mat) |*row| row.* = rand.int(u8);
    const xor_c: u8 = rand.int(u8);

    var buf_sw: [73]u8 = undefined;
    var buf_hw: [73]u8 = undefined;
    var expected: [73]u8 = undefined;
    for (0..buf_sw.len) |i| {
        const x = rand.int(u8);
        buf_sw[i] = x;
        buf_hw[i] = x;
        var y: u8 = xor_c;
        for (0..8) |r| {
            y ^= @as(u8, @intCast(@popCount(mat[r] & x) & 1)) << @intCast(r);
        }
        expected[i] = y;
    }

    gf2AffineTransform8x8(mat, xor_c, &buf_sw, false);
    gf2AffineTransform8x8(mat, xor_c, &buf_hw, feats.hasGfni());
    try std.testing.expectEqualSlices(u8, &expected, &buf_sw);
    try std.testing.expectEqualSlices(u8, &expected, &buf_hw);
}

test "simd_kernels: pext64 matches portable bit extract" {
    var prng = std.Random.DefaultPrng.init(0x51AD_0004);
    const rand = prng.random();
    const feats = cpu.hostFeatures();

    for (0..256) |_| {
        const src = rand.int(u64);
        const mask = rand.int(u64);
        const ref = pext64Portable(src, mask);
        try std.testing.expectEqual(ref, pext64(src, mask, feats.bmi2));
        try std.testing.expectEqual(ref, pext64Auto(src, mask));
    }
}

test "simd_kernels: ternlog3U64x8 matches exact 3-input truth table for sampled imm8" {
    const a: @Vector(8, u64) = .{ 0xF0F0F0F0F0F0F0F0, 0x123456789ABCDEF0, 0, ~@as(u64, 0), 0xAAAAAAAAAAAAAAAA, 0x5555555555555555, 0x0F0F0F0F0F0F0F0F, 0xDEADBEEFCAFEBABE };
    const b: @Vector(8, u64) = .{ 0xCCCCCCCCCCCCCCCC, 0xFEDCBA9876543210, ~@as(u64, 0), 0, 0x3333333333333333, 0xCCCCCCCCCCCCCCCC, 0x00FF00FF00FF00FF, 0x0123456789ABCDEF };
    const c: @Vector(8, u64) = .{ 0xAAAAAAAAAAAAAAAA, 0x0F1E2D3C4B5A6978, 0x5555555555555555, 0xAAAAAAAAAAAAAAAA, 0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0, 0x0000FFFF0000FFFF, 0xCAFEBABEDEADBEEF };

    inline for (.{ 0x00, 0xFF, 0x96, 0x69, 0xE8, 0xCA, 0xAC, 0x80, 0xFE, 0x3C, 0x71, 0xD4, 0xB8 }) |imm| {
        const got: [8]u64 = ternlog3U64x8(imm, a, b, c);
        const aa: [8]u64 = a;
        const bb: [8]u64 = b;
        const cc: [8]u64 = c;
        for (0..8) |lane| {
            var exp: u64 = 0;
            for (0..64) |bit| {
                const sh: u6 = @intCast(bit);
                const idx: u3 = (@as(u3, @intCast((aa[lane] >> sh) & 1)) << 2) |
                    (@as(u3, @intCast((bb[lane] >> sh) & 1)) << 1) |
                    @as(u3, @intCast((cc[lane] >> sh) & 1));
                if (((@as(u8, imm) >> idx) & 1) != 0) exp |= @as(u64, 1) << sh;
            }
            try std.testing.expectEqual(exp, got[lane]);
        }
    }
}

test "simd_kernels: live ZMM vectors preserved across x86 asm kernels and wrapping dot parity above 65790" {
    const feats = cpu.hostFeatures();

    // 1) Live @Vector(8, u64) accumulator across dotI8U8, evalBatch16DotsI8U8, and gf2AffineTransform8x8.
    const LiveHarness = struct {
        fn acrossDot(w: []align(64) const i8, x: []align(64) const u8, hw: bool) u64 {
            var acc: @Vector(8, u64) = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
            for (0..8) |i| {
                acc += @as(@Vector(8, u64), @splat(@as(u64, i) + 1));
                const d = dotI8U8(w[0..256], x[0..256], hw);
                acc[0] += @as(u64, @intCast(@as(u32, @bitCast(d)) & 1));
            }
            const arr: [8]u64 = acc;
            var sum: u64 = 0;
            for (arr) |v| sum +%= v;
            return sum;
        }

        fn acrossBatch(tile: []align(64) const i8, x: []align(64) const u8, hw: bool) u64 {
            var acc: @Vector(8, u64) = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
            for (0..8) |i| {
                acc += @as(@Vector(8, u64), @splat(@as(u64, i) + 1));
                const ds = evalBatch16DotsI8U8(tile, x, 16, 16, hw);
                acc[0] += @as(u64, @intCast(@as(u32, @bitCast(ds[0])) & 1));
            }
            const arr: [8]u64 = acc;
            var sum: u64 = 0;
            for (arr) |v| sum +%= v;
            return sum;
        }

        fn acrossGfni(mat: [8]u8, bytes: []u8, hw: bool) u64 {
            var acc: @Vector(8, u64) = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
            for (0..8) |i| {
                acc += @as(@Vector(8, u64), @splat(@as(u64, i) + 1));
                gf2AffineTransform8x8(mat, 0x5A, bytes, hw);
            }
            const arr: [8]u64 = acc;
            var sum: u64 = 0;
            for (arr) |v| sum +%= v;
            return sum;
        }
    };

    var tile: [16 * 64]i8 align(64) = @splat(1);
    var xd: [256]u8 align(64) = @splat(1);
    try std.testing.expectEqual(@as(u64, 324), LiveHarness.acrossDot(&tile, &xd, false));
    try std.testing.expectEqual(@as(u64, 324), LiveHarness.acrossDot(&tile, &xd, feats.hasDotProdAccel()));
    try std.testing.expectEqual(@as(u64, 324), LiveHarness.acrossBatch(&tile, &xd, false));
    try std.testing.expectEqual(@as(u64, 324), LiveHarness.acrossBatch(&tile, &xd, feats.hasDotProdAccel()));

    const id_mat = [8]u8{ 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80 };
    var gf_sw: [73]u8 align(64) = @splat(1);
    var gf_hw: [73]u8 align(64) = @splat(1);
    try std.testing.expectEqual(@as(u64, 324), LiveHarness.acrossGfni(id_mat, &gf_sw, false));
    try std.testing.expectEqual(@as(u64, 324), LiveHarness.acrossGfni(id_mat, &gf_hw, feats.hasGfni()));
    try std.testing.expectEqualSlices(u8, &gf_sw, &gf_hw);

    // 2) Wrapping i32 accumulation parity above the 65790 exact bound (no Debug/ReleaseSafe overflow panic).
    const alloc = std.testing.allocator;
    const n_over: usize = 64 * 1029; // 65856 > 65790
    const w_over = try alloc.alignedAlloc(i8, .@"64", n_over);
    defer alloc.free(w_over);
    const x_over = try alloc.alignedAlloc(u8, .@"64", n_over);
    defer alloc.free(x_over);
    @memset(w_over, -128);
    @memset(x_over, 255);

    const exact_i64: i64 = @as(i64, -128) * 255 * @as(i64, @intCast(n_over));
    const expected_wrap: i32 = @truncate(exact_i64);
    try std.testing.expectEqual(expected_wrap, dotI8U8Scalar(w_over, x_over));
    try std.testing.expectEqual(expected_wrap, dotI8U8Simd(w_over, x_over));
    try std.testing.expectEqual(expected_wrap, dotI8U8(w_over, x_over, feats.hasDotProdAccel()));

    const n_groups4: usize = n_over / 4;
    const batch_tile = try alloc.alignedAlloc(i8, .@"64", n_groups4 * 64);
    defer alloc.free(batch_tile);
    @memset(batch_tile, -128);
    const batch_sw = evalBatch16DotsI8U8(batch_tile, x_over, n_groups4, 2, false);
    const batch_hw = evalBatch16DotsI8U8(batch_tile, x_over, n_groups4, 2, feats.hasDotProdAccel());
    try std.testing.expectEqual(expected_wrap, batch_sw[0]);
    try std.testing.expectEqual(expected_wrap, batch_sw[1]);
    try std.testing.expectEqual(@as(i32, 0), batch_sw[2]);
    try std.testing.expectEqualSlices(i32, &batch_sw, &batch_hw);
}
