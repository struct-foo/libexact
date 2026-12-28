//! Freestanding Compilation & Codegen Verification Smoke Test.
//!
//! Exports concrete entry points calling both the exact-math core and all 16
//! DSP modules (plus fused kernels) with zero allocator, zero libc, zero OS,
//! and zero threading dependencies. Compiled by `zig build cross-check` for
//! `x86_64-freestanding`, `aarch64-freestanding` (Cortex-A76), `wasm32-freestanding`
//! (scalar & SIMD128), and `wasm64-freestanding` (SIMD128) to guarantee full
//! LLVM semantic analysis and code generation on freestanding targets.

const libexact = @import("libexact");
const dsp = libexact.dsp;
const Cf32 = dsp.Cf32;

export fn exact_freestanding_exact_smoke(x: u64, m: u64) u64 {
    const pext = libexact.pext64Portable(x, m);
    const a: libexact.Vec(4) = .{ x, m, x ^ m, x +% m };
    const b: libexact.Vec(4) = .{ m, x, x | 1, m | 1 };
    const lo = libexact.madd52lo(4, a, a, b);
    var v0 = [2]i64{ 17, 29 };
    var v1 = [2]i64{ 5, 8 };
    libexact.gaussReduce2D(i64, &v0, &v1);
    return pext ^ lo[0] ^ @as(u64, @bitCast(v0[0]));
}

export fn exact_freestanding_dsp_vec_math(n: usize, a: [*]const f32, b: [*]const f32, out: [*]f32) f32 {
    const len = @min(n, 64);
    const sa = a[0..len];
    const sb = b[0..len];
    const so = out[0..len];
    dsp.vec.add(f32, so, sa, sb);
    dsp.vec.fma(f32, so, sa, sb, so);
    dsp.math.sin(f32, so, so, .fast);
    dsp.math.atan2(f32, so, sa, sb, .fast);
    dsp.math.tanh(f32, so, so, .fast);
    return dsp.vec.dot(f32, sa, so);
}

export fn exact_freestanding_dsp_fft_spectral(in_buf: [*]const Cf32, out_db: [*]f32) f32 {
    const x = in_buf[0..32];
    var work: [32]Cf32 = undefined;
    var win: [32]f32 = undefined;
    dsp.window.hann(f32, &win, .periodic);
    for (0..32) |i| {
        work[i] = x[i].scale(win[i]);
    }
    var spec: [32]Cf32 = undefined;
    dsp.fft.dftReference(f32, &spec, &work, .forward);
    dsp.fft.fftShift(Cf32, &spec, &spec);
    var mag2: [32]f32 = undefined;
    dsp.vec.complexMagSq(f32, &mag2, &spec);
    dsp.math.powerToDb(f32, out_db[0..32], &mag2, 1e-12, .fast);
    var scr: [32]f32 = undefined;
    const p = dsp.spectral.percentilesTwo(f32, out_db[0..32], 0.1, 0.9, &scr) orelse return 0.0;
    return p.hi - p.lo;
}

export fn exact_freestanding_dsp_stream_and_coding(in_iq: [*]const Cf32, raw_u8: [*]const u8, out_f32: [*]f32) u32 {
    // Convert + DC removal (fused iqConvert)
    var iq: [16]Cf32 = undefined;
    var dc = dsp.convert.DcConvertState(f32).init(0.05);
    _ = dsp.fused.iqConvert(f32, &iq, raw_u8[0..32], .u8_interleaved, 1.0, &dc);

    // Filter + Oscillator + Resample + Demod + Corr + Advanced
    var taps = [4]f32{ 0.25, 0.25, 0.25, 0.25 };
    var hist: [8]Cf32 = undefined;
    var fir = dsp.filter.FirFilter(Cf32, f32).init(&taps, &hist);
    var nco = dsp.osc.Nco(f32).initNormalized(0.125, 0.0, 0);
    var fmd = dsp.demod.FmDiscriminator(f32).init(1.0);
    var agc = dsp.demod.Agc(Cf32).init(0.05, 1.0, 20.0);
    var ares = dsp.resample.ArbitraryResampler(f32).init(1.5);
    var tmp_re: [16]f32 = undefined;
    for (0..16) |i| {
        const mixed = fir.step(in_iq[i].add(iq[i])).mul(nco.stepComplex());
        const leveled = agc.step(mixed);
        tmp_re[i] = fmd.step(leveled);
    }
    _ = ares.process(out_f32[0..16], &tmp_re);
    const goertzel_mag = dsp.advanced.goertzelReal(f32, &tmp_re, 0.125).magSq();
    const ps = dsp.fused.powerStats(f32, &iq);
    const nc = dsp.fused.correlateNormalizedSingle(f32, in_iq[0..16], &iq, 1e-12);

    // Small-matrix linalg + CRC/GF(256)/Reed-Solomon
    const m2 = [4]f32{ 2.0, 0.5, 0.5, 2.0 };
    const sq2 = dsp.linalg.matmulFixed(f32, 2, &m2, &m2);
    const crc = dsp.bits.Crc32.hash(raw_u8[0..16]);
    const gf = dsp.bits.Gf256.init(dsp.bits.Gf256.POLY_RS);
    const gf_prod = gf.mul(raw_u8[0], raw_u8[1]);
    return crc ^ @as(u32, gf_prod) ^ @as(u32, @truncate(ps.argmax)) ^
        @as(u32, @intFromBool(goertzel_mag + nc.magnitude + sq2[0] > 0.0));
}
