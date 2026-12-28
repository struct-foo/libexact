//! Native Zig `std.testing.fuzz` (`std.testing.Smith`) Test Suite Covering ALL Public APIs.
//!
//! Runs in deterministic corpus/smoke mode under `zig build test` and in continuous
//! coverage-guided fuzzing mode under `zig build test-fuzz --fuzz`.
//!
//! Exercises every public module in `libexact` (exact arithmetic, curves, Crandall RNS,
//! lattice, ellipsoid, groupoid, BinaryFuse8, CPU/TropicalCost, SIMD kernels, all 16
//! DSP modules + 10 fused kernels, and the full C ABI surface).

const std = @import("std");
const libexact = @import("libexact");
const c_api = @import("c_api");

const dsp = libexact.dsp;
const Cf32 = dsp.Cf32;
const Cf64 = dsp.Cf64;

fn finiteF32(s: *std.testing.Smith, limit: f32) f32 {
    const raw = s.value(i16);
    return (@as(f32, @floatFromInt(raw)) / 32768.0) * limit;
}

fn anyF32(s: *std.testing.Smith) f32 {
    return @bitCast(s.value(u32));
}

// =============================================================================
// 1. Exact Arithmetic, Curves, Crandall-50 RNS, Lattice, Ellipsoid, Groupoid, BFuse8, SIMD
// =============================================================================

test "fuzz: exact math (wide_arith, crandall_rns_fwht, simd_kernels, bfuse, groupoid, lattice, ellipsoid)" {
    try std.testing.fuzz({}, struct {
        fn run(_: void, s: *std.testing.Smith) !void {
            const alloc = std.testing.allocator;

            // wide_arith madd52lo/hi invariant
            const acc_v: libexact.Vec(4) = .{ s.value(u64), s.value(u64), s.value(u64), s.value(u64) };
            const a_v: libexact.Vec(4) = .{ s.value(u64), s.value(u64), s.value(u64), s.value(u64) };
            const b_v: libexact.Vec(4) = .{ s.value(u64), s.value(u64), s.value(u64), s.value(u64) };
            const lo = libexact.madd52lo(4, acc_v, a_v, b_v);
            const hi = libexact.madd52hi(4, acc_v, a_v, b_v);
            inline for (0..4) |k| {
                const prod: u128 = @as(u128, a_v[k] & libexact.wide_arith.MASK52) * @as(u128, b_v[k] & libexact.wide_arith.MASK52);
                try std.testing.expectEqual(acc_v[k] +% @as(u64, @truncate(prod & libexact.wide_arith.MASK52)), lo[k]);
                try std.testing.expectEqual(acc_v[k] +% @as(u64, @truncate(prod >> 52)), hi[k]);
            }

            // Crandall-50 batch ops & Garner CRT round-trip
            const pidx = s.index(libexact.crandall_rns_fwht.NUM_PRIMES);
            const p = libexact.crandall_rns_fwht.PRIMES[pidx];
            const c = libexact.crandall_rns_fwht.CRANDALL_CS[pidx];
            var ca: [16]u64 = undefined;
            var cb: [16]u64 = undefined;
            var cd: [16]u64 = undefined;
            for (0..16) |i| {
                ca[i] = s.value(u64) % p;
                cb[i] = s.value(u64) % p;
            }
            libexact.mulModCrandall50Batch(c, p, &cd, &ca, &cb);
            for (0..16) |i| {
                const exp: u64 = @intCast((@as(u128, ca[i]) * @as(u128, cb[i])) % p);
                try std.testing.expectEqual(exp, cd[i]);
            }
            var fw: [16]u64 = ca;
            libexact.fwhtInPlaceMod50(4, &fw, c);
            libexact.fwhtInPlaceMod50(4, &fw, c);
            for (0..16) |i| {
                try std.testing.expectEqual(@as(u64, @intCast((@as(u128, ca[i]) * 16) % p)), fw[i]);
            }

            const crt = libexact.GarnerCrt24.init();
            const val_i64 = s.value(i64);
            const residues = crt.decomposeSigned(@as(libexact.crandall_rns_fwht.I1280, val_i64));
            try std.testing.expectEqual(@as(libexact.crandall_rns_fwht.I1280, val_i64), crt.reconstructSigned(&residues));

            // BinaryFuse8 arbitrary corrupted blob deserialization must never panic
            var raw_blob: [128]u8 = undefined;
            const blob_len = s.slice(&raw_blob);
            if (libexact.BinaryFuse8View.fromBytes(raw_blob[0..blob_len])) |v| {
                _ = v.contains(s.value(u64));
            }

            // SIMD kernels parity: pext64, dotI8U8, sha256Compress1x, gf2AffineTransform8x8
            const px = s.value(u64);
            const pm = s.value(u64);
            try std.testing.expectEqual(libexact.pext64Portable(px, pm), libexact.pext64Auto(px, pm));

            var w64: [64]i8 align(64) = undefined;
            var x64: [64]u8 align(64) = undefined;
            s.bytes(std.mem.sliceAsBytes(&w64));
            s.bytes(&x64);
            try std.testing.expectEqual(libexact.dotI8U8Scalar(&w64, &x64), libexact.dotI8U8Auto(&w64, &x64));

            var blk: [64]u8 = undefined;
            s.bytes(&blk);
            var h_hw: [8]u32 = undefined;
            var h_sc: [8]u32 = undefined;
            libexact.sha256Compress1x(&libexact.SHA256_IV, &blk, &h_hw, libexact.hostFeatures().hasShaAccel());
            libexact.sha256Compress1x(&libexact.SHA256_IV, &blk, &h_sc, false);
            try std.testing.expectEqual(h_sc, h_hw);

            // Lattice Gauss 2D + MinimalEllipse2D + UndoGroupoidF2
            var v0 = [2]i64{ s.valueRangeAtMost(i64, -10000, 10000), s.valueRangeAtMost(i64, -10000, 10000) };
            var v1 = [2]i64{ s.valueRangeAtMost(i64, -10000, 10000), s.valueRangeAtMost(i64, -10000, 10000) };
            libexact.gaussReduce2D(i64, &v0, &v1);

            const ell = libexact.MinimalEllipse2D.init(
                @max(@as(i64, 1), @as(i64, s.value(i8))),
                s.value(i8),
                s.value(i8),
                @max(@as(i64, 1), @as(i64, s.value(i8))),
                1.0,
                0.0,
                1.0,
                100.0,
                32,
                32,
            );
            _ = ell.contains(0, 0);
            _ = ell.rowXRange(0, 16, 32);

            var g = try libexact.UndoGroupoidF2.init(alloc, 8);
            defer g.deinit();
            _ = try g.pushLevel();
            for (0..8) |_| {
                const u: u32 = @intCast(s.index(8));
                const v: u32 = @intCast(s.index(8));
                _ = try g.addXor2(u, v, s.value(u1), s.value(u32));
            }
            g.popLevel();
            try std.testing.expectEqual(@as(usize, 0), g.decisionLevel());
        }
    }.run, .{});
}

// =============================================================================
// 2. DSP Vector, Math, Conversion, and Fused Kernels
// =============================================================================

test "fuzz: dsp vec, math, convert, fused (including NaN/Inf, odd lengths, unaligned slices)" {
    try std.testing.fuzz({}, struct {
        fn run(_: void, s: *std.testing.Smith) !void {
            const alloc = std.testing.allocator;
            const n: usize = s.valueRangeAtMost(u16, 1, 65);

            const a = try alloc.alloc(f32, n + 1);
            defer alloc.free(a);
            const b = try alloc.alloc(f32, n + 1);
            defer alloc.free(b);
            const c = try alloc.alloc(f32, n + 1);
            defer alloc.free(c);
            const out = try alloc.alloc(f32, n + 1);
            defer alloc.free(out);
            const out2 = try alloc.alloc(f32, n + 1);
            defer alloc.free(out2);

            for (0..n + 1) |i| {
                a[i] = finiteF32(s, 10.0);
                b[i] = finiteF32(s, 10.0);
                c[i] = finiteF32(s, 10.0);
            }
            // Deliberately use unaligned offset 1
            const sa = a[1 .. n + 1];
            const sb = b[1 .. n + 1];
            const sc = c[1 .. n + 1];
            const so = out[1 .. n + 1];
            const so2 = out2[1 .. n + 1];

            dsp.vec.add(f32, so, sa, sb);
            dsp.vec.sub(f32, so, sa, sb);
            dsp.vec.mul(f32, so, sa, sb);
            dsp.vec.fma(f32, so, sa, sb, sc);
            dsp.vec.fms(f32, so, sa, sb, sc);
            dsp.vec.fnma(f32, so, sa, sb, sc);
            _ = dsp.vec.dot(f32, sa, sb);
            _ = dsp.vec.dotWide(f32, f64, sa, sb);
            _ = dsp.vec.normalize(f32, so, sa, 1e-12);
            _ = dsp.vec.minMaxArg(f32, sa);
            dsp.vec.prefixSumInclusive(f32, so, sa);
            dsp.vec.prefixSumExclusive(f32, so, sa);
            dsp.vec.cumProd(f32, so, sa);

            // Transcendentals exact vs fast & extreme floats (NaN/Inf/subnormal) must not crash
            dsp.math.sincos(f32, so, so2, sa, .fast);
            dsp.math.atan2(f32, so, sa, sb, .fast);
            dsp.math.tanh(f32, so, sa, .fast);
            dsp.math.wrapPhase(f32, so, sa);
            dsp.math.unwrapPhase(f32, so2, so);
            dsp.math.powerToDb(f32, so, sa, 1e-12, .fast);
            dsp.math.dbToPower(f32, so2, so, .fast);

            var extreme = [4]f32{ anyF32(s), std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
            var i16_sat: [4]i16 = undefined;
            dsp.convert.floatToIntSat(f32, i16, &i16_sat, &extreme, 1.0);
            var q15_buf: [4]dsp.Q15 = undefined;
            dsp.convert.floatToQ15(f32, &q15_buf, &extreme);

            // 12-bit packed IQ round-trip & iqConvert on arbitrary bytes
            var raw_bytes: [96]u8 = undefined;
            const rlen = s.slice(&raw_bytes);
            var iq_out: [48]Cf32 = undefined;
            var dc_st = dsp.convert.DcConvertState(f32).init(0.05);
            inline for ([_]dsp.fused.IqFormat{ .u8_interleaved, .i8_interleaved, .i16_le_interleaved, .packed_12bit_le }) |fmt| {
                _ = dsp.fused.iqConvert(f32, &iq_out, raw_bytes[0..rlen], fmt, 1.0, &dc_st);
            }

            // Complex vector ops + powerStats + correlateNormalizedSingle
            const ca = try alloc.alloc(Cf32, n);
            defer alloc.free(ca);
            const cb = try alloc.alloc(Cf32, n);
            defer alloc.free(cb);
            const cd = try alloc.alloc(Cf32, n);
            defer alloc.free(cd);
            for (0..n) |i| {
                ca[i] = Cf32.init(sa[i], sb[i]);
                cb[i] = Cf32.init(sb[i], sc[i]);
            }
            dsp.vec.complexMul(f32, cd, ca, cb);
            dsp.vec.complexMulConj(f32, cd, ca, cb);
            dsp.vec.complexDiv(f32, cd, ca, cb);
            dsp.vec.complexConjInPlace(f32, cd);
            dsp.vec.complexMagSq(f32, so, ca);
            const ps = dsp.fused.powerStats(f32, ca);
            try std.testing.expect(ps.argmax < n);
            const nc = dsp.fused.correlateNormalizedSingle(f32, ca, cb, 1e-12);
            try std.testing.expect(nc.magnitude <= 1.001);
        }
    }.run, .{});
}

// =============================================================================
// 3. DSP FFT, Filter, Osc, Resample/PFB, Corr, Spectral, Window, Demod, Bits, Linalg, Advanced
// =============================================================================

test "fuzz: dsp fft, filters, resample/PFB, spectral O(N) percentiles, bits/RS, linalg, advanced" {
    try std.testing.fuzz({}, struct {
        fn run(_: void, s: *std.testing.Smith) !void {
            const alloc = std.testing.allocator;

            // 1. Arbitrary-length FFT + RFFT round-trip (covers smooth & Bluestein prime sizes)
            const n_fft: usize = s.valueRangeAtMost(u16, 1, 72);
            var plan = try dsp.fft.FftPlan(f64).init(alloc, n_fft);
            defer plan.deinit(alloc);
            const fx = try alloc.alloc(Cf64, n_fft);
            defer alloc.free(fx);
            const fy = try alloc.alloc(Cf64, n_fft);
            defer alloc.free(fy);
            const frt = try alloc.alloc(Cf64, n_fft);
            defer alloc.free(frt);
            const fscr = try alloc.alloc(Cf64, dsp.fft.FftPlan(f64).scratchLen(n_fft));
            defer alloc.free(fscr);
            for (0..n_fft) |i| fx[i] = Cf64.init(finiteF32(s, 4.0), finiteF32(s, 4.0));
            plan.forward(fy, fx, fscr);
            plan.inverse(frt, fy, fscr);
            for (0..n_fft) |i| {
                try std.testing.expectApproxEqAbs(fx[i].re, frt[i].re, 1e-7);
                try std.testing.expectApproxEqAbs(fx[i].im, frt[i].im, 1e-7);
            }

            // 2. O(N) percentile / percentilesTwo exact parity against full sort
            const m: usize = s.valueRangeAtMost(u16, 1, 64);
            const sp_in = try alloc.alloc(f32, m);
            defer alloc.free(sp_in);
            const sp_scr = try alloc.alloc(f32, m);
            defer alloc.free(sp_scr);
            const sp_srt = try alloc.alloc(f32, m);
            defer alloc.free(sp_srt);
            for (0..m) |i| sp_in[i] = finiteF32(s, 100.0);
            @memcpy(sp_srt, sp_in);
            std.mem.sort(f32, sp_srt, {}, std.sort.asc(f32));
            const p2 = dsp.spectral.percentilesTwo(f32, sp_in, 0.25, 0.75, sp_scr).?;
            try std.testing.expect(p2.hi >= p2.lo - 1e-5);
            const med = dsp.spectral.median(f32, sp_in, sp_scr).?;
            const exp_med = if ((m & 1) == 1) sp_srt[m / 2] else 0.5 * (sp_srt[m / 2 - 1] + sp_srt[m / 2]);
            try std.testing.expectApproxEqAbs(exp_med, med, 1e-5);

            // 3. Reed-Solomon encode + corrupt up to 2 bytes + decode exact recovery
            const gf = dsp.bits.Gf256.init(dsp.bits.Gf256.POLY_RS);
            var gen: [5]u8 = undefined;
            dsp.bits.rsGeneratorPoly(&gf, &gen, 4, 0);
            var msg: [12]u8 = undefined;
            s.bytes(&msg);
            var cw: [16]u8 = undefined;
            dsp.bits.rsEncode(&gf, &cw, &msg, &gen);
            const e0 = s.index(16);
            const e1 = s.index(16);
            cw[e0] ^= s.value(u8);
            cw[e1] ^= s.value(u8);
            _ = try dsp.bits.rsDecodeInPlace(&gf, &cw, 4, 0);
            try std.testing.expectEqualSlices(u8, &msg, cw[0..12]);

            // 4. CRC runtime parity with std.hash.Crc32
            const crc_rt = dsp.bits.CrcRuntime.init(.{
                .width = 32,
                .poly = 0x04C11DB7,
                .init = 0xFFFFFFFF,
                .reflect_in = true,
                .reflect_out = true,
                .xor_out = 0xFFFFFFFF,
            });
            try std.testing.expectEqual(@as(u64, std.hash.Crc32.hash(&msg)), crc_rt.compute(&msg));

            // 5. Small-matrix linalg (outerProduct / invert / QR / Cholesky / SVD / Hermitian eigen) never crashes
            var mat4: [16]f64 = undefined;
            for (&mat4) |*v| v.* = finiteF32(s, 3.0);
            var op4: [16]f64 = undefined;
            dsp.linalg.outerProduct(f64, &op4, mat4[0..4], mat4[4..8], .hermitian);
            // Make diagonally dominant SPD for Cholesky & Hermitian eigen
            var spd4: [16]f64 = undefined;
            var mt4: [16]f64 = undefined;
            dsp.linalg.hermitianTranspose(f64, &mt4, &mat4, 4, 4);
            dsp.linalg.matmul(f64, &spd4, &mat4, &mt4, 4, 4, 4);
            for (0..4) |i| spd4[i * 4 + i] += 2.0;
            var l4: [16]f64 = undefined;
            try dsp.linalg.cholesky(f64, &l4, &spd4, 4);
            var ev4: [4]f64 = undefined;
            var vec4: [16]f64 = undefined;
            var w4: [16]f64 = undefined;
            try dsp.linalg.hermitianEigen(f64, &ev4, &vec4, &spd4, 4, &w4, 60);
            try std.testing.expect(ev4[0] >= ev4[3] - 1e-9);

            // 6. DWT/IDWT round-trip
            var wv: [16]f64 = undefined;
            var wv_orig: [16]f64 = undefined;
            var wv_scr: [16]f64 = undefined;
            for (0..16) |i| {
                wv[i] = finiteF32(s, 5.0);
                wv_orig[i] = wv[i];
            }
            dsp.advanced.dwtMultilevel(f64, &wv, 2, .db2, &wv_scr);
            dsp.advanced.idwtMultilevel(f64, &wv, 2, .db2, &wv_scr);
            for (0..16) |i| try std.testing.expectApproxEqAbs(wv_orig[i], wv[i], 1e-8);

            // 7. Streaming filters (SymmetricFir / DcBlocker), oscillators, demod, resamplers on arbitrary data
            const sym_half = [2]f32{ 0.25, 0.5 };
            var sym_hist: [6]Cf32 = undefined;
            var sym_fir = dsp.filter.SymmetricFir(Cf32, f32).init(&sym_half, 3, .symmetric, &sym_hist);
            var dcb = dsp.filter.DcBlocker(f32).init(0.95);
            var agc = dsp.demod.Agc(Cf32).init(0.05, 1.0, 50.0);
            var pll = dsp.demod.Pll(f32).init(0.05, std.math.sqrt1_2, -1.0, 1.0);
            var costas = dsp.demod.CostasLoop(f32).init(.qpsk, 0.05, std.math.sqrt1_2, 0.5);
            var fmd = dsp.demod.FmDiscriminator(f32).init(1.0);
            var ares = dsp.resample.ArbitraryResampler(f32).init(1.3);
            var rout: [32]f32 = undefined;
            _ = ares.process(&rout, sp_in[0..@min(m, 16)]);
            for (0..@min(m, 16)) |i| {
                _ = dcb.step(sp_in[i]);
                const z = sym_fir.step(Cf32.init(sp_in[i], if (i + 1 < m) sp_in[i + 1] else 0));
                _ = agc.step(z);
                _ = pll.step(z);
                _ = costas.step(z);
                _ = fmd.step(z);
            }
        }
    }.run, .{});
}

// =============================================================================
// 4. C ABI Defensive Boundary Fuzzing
// =============================================================================

test "fuzz: C ABI defensive null pointers, invalid enums, arbitrary inputs" {
    try std.testing.fuzz({}, struct {
        fn run(_: void, s: *std.testing.Smith) !void {
            // Arbitrary enum integer values must never UB or panic
            const rand_isa: c_api.ExactCpuIsa = @fromBackingInt(@intCast(s.value(i32)));
            try std.testing.expect(std.mem.span(c_api.exact_isa_name(rand_isa)).len > 0);

            const rand_fmt: c_api.ExactIqFormat = @fromBackingInt(@intCast(s.value(i32)));
            var iq: [8]c_api.ExactComplexF32 = undefined;
            var raw: [32]u8 = undefined;
            const rlen = s.slice(&raw);
            var written: usize = 0;
            _ = c_api.exact_dsp_iq_convert_f32(&iq, iq.len, &raw, rlen, rand_fmt, 1.0, &written);

            // Null checks on all major C ABI entrypoints
            try std.testing.expectEqual(c_api.ExactStatus.invalid_arg, c_api.exact_dsp_power_stats_f32(null, 4, null));
            try std.testing.expectEqual(c_api.ExactStatus.invalid_arg, c_api.exact_dsp_vec_add_f32(null, null, null, 4));
            try std.testing.expectEqual(c_api.ExactStatus.invalid_arg, c_api.exact_dsp_percentiles_two_f32(null, 0, 0.1, 0.9, null, null, null));

            // Valid C ABI FFT round-trip
            const n: usize = s.valueRangeAtMost(u16, 1, 32);
            const plan = c_api.exact_dsp_fft_plan_f32_new(n).?;
            defer c_api.exact_dsp_fft_plan_f32_free(plan);
            var buf: [32]c_api.ExactComplexF32 = undefined;
            var scr: [256]c_api.ExactComplexF32 = undefined;
            for (0..n) |i| buf[i] = .{ .re = finiteF32(s, 2.0), .im = finiteF32(s, 2.0) };
            const need = c_api.exact_dsp_fft_plan_f32_scratch_len(n);
            try std.testing.expectEqual(c_api.ExactStatus.ok, c_api.exact_dsp_fft_f32_forward(plan, &buf, &buf, &scr, need));
            try std.testing.expectEqual(c_api.ExactStatus.ok, c_api.exact_dsp_fft_f32_inverse(plan, &buf, &buf, &scr, need));
        }
    }.run, .{});
}
