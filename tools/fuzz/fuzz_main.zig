//! Standalone Multi-Threaded Reproducible Property-Based Fuzzer for ALL `libexact` Public APIs (`zig build fuzz`).
//!
//! Runs 1,000,000 reproducible property-based fuzz iterations by default across all host CPU
//! threads (`--threads N`, defaulting to auto-detected CPU count) with deterministic per-worker
//! SplitMix64-derived seeds and zero hot-loop global allocator contention:
//!   - Each worker owns preallocated reusable scratch buffers, a retained-capacity arena, and
//!     pre-built FFT / RFFT / C ABI plans across power-of-2, mixed-radix smooth, and Bluestein
//!     prime lengths while also periodically fuzzing dynamic arbitrary-size plan init/deinit.
//!   - Covers EVERY public module in `libexact`:
//!       * Exact math: `wide_arith`, `curves` (`secp112r1` & `curve125`), `crandall_rns_fwht`
//!         (batch ops, FWHT involution, Garner CRT), `sparse_mont`, `lattice` (`gaussReduce2D`,
//!         `lllReduceEuclidean`), `ellipsoid` (`MinimalEllipse2D`), `groupoid` (`UndoGroupoidF2`),
//!         `bfuse` (`BinaryFuse8View.fromBytes` + build/query), `simd_kernels` (`dotI8U8`,
//!         `pext64`, `sha256Compress1x`, `gf2AffineTransform8x8`).
//!       * All 16 DSP modules: `types`, `vec`, `math`, `fft`, `filter`, `osc`, `resample`,
//!         `corr`, `spectral`, `window`, `demod`, `bits`, `linalg`, `advanced`, `convert`,
//!         and all 10 `fused` SDR kernels.
//!       * Full C ABI (`exact_*` & `exact_dsp_*`): valid calls, defensive null pointers, and
//!         arbitrary out-of-range integer enums.
//!
//! Usage:
//!   fuzz [--iterations N] [--seed S] [--threads N] [--module all|exact|dsp|c_api] [-h|--help]

const std = @import("std");
const libexact = @import("libexact");
const c_api = @import("c_api");

const dsp = libexact.dsp;
const Cf16 = dsp.Cf16;
const Cf32 = dsp.Cf32;
const Cf64 = dsp.Cf64;

pub const default_seed: u64 = 0x4558_4143_5400_0001;
pub const default_iterations: usize = 1_000_000;

const ModuleFilter = enum { all, exact, dsp_only, c_abi_only };

/// Representative cached FFT sizes covering power-of-2 (Stockham radix-2/4/8),
/// mixed-radix smooth ({2,3,5}), and Bluestein primes ({17, 37}).
const cached_fft_lens = [_]usize{ 8, 12, 15, 16, 17, 24, 30, 32, 37, 48, 64 };
const idx_fft_8: usize = 0;
const idx_fft_32: usize = 7;
const idx_fft_64: usize = 10;
const small_dft_count: usize = 6; // Indices 0..5 all have n <= 24 (including Bluestein prime 17)

const P256_MOD: u512 = 0xffffffff00000001000000000000000000000000ffffffffffffffffffffffff;
const SparseMontP256 = libexact.SparseMont(4, 5, P256_MOD);

inline fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e37_79b9_7f4a_7c15;
    z = (z ^ (z >> 30)) *% 0xbf58_476d_1ce4_e5b9;
    z = (z ^ (z >> 27)) *% 0x94d0_49bb_1331_11eb;
    return z ^ (z >> 31);
}

inline fn deriveWorkerSeed(base_seed: u64, worker_id: usize) u64 {
    return splitMix64(base_seed ^ ((@as(u64, @intCast(worker_id)) +% 1) *% 0x9e37_79b9_7f4a_7c15));
}

inline fn randF32(rand: std.Random, lim: f32) f32 {
    return (rand.float(f32) * 2.0 - 1.0) * lim;
}

inline fn randF64(rand: std.Random, lim: f64) f64 {
    return (rand.float(f64) * 2.0 - 1.0) * lim;
}

inline fn isFiniteF32(x: f32) bool {
    return std.math.isFinite(x);
}

inline fn isFiniteCf32(z: Cf32) bool {
    return std.math.isFinite(z.re) and std.math.isFinite(z.im);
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

fn det3I64(b: [3][3]i64) i128 {
    const b00: i128 = b[0][0];
    const b01: i128 = b[0][1];
    const b02: i128 = b[0][2];
    const b10: i128 = b[1][0];
    const b11: i128 = b[1][1];
    const b12: i128 = b[1][2];
    const b20: i128 = b[2][0];
    const b21: i128 = b[2][1];
    const b22: i128 = b[2][2];
    return b00 * (b11 * b22 - b12 * b21) -
        b01 * (b10 * b22 - b12 * b20) +
        b02 * (b10 * b21 - b11 * b20);
}

/// Heap-allocated per-worker scratch, reusable plans, and retained-capacity arena.
/// Eliminates hot-loop global allocator lock contention and keeps thread stack frames tiny.
const WorkerState = struct {
    arena: std.heap.ArenaAllocator,
    crt: libexact.GarnerCrt24,
    groupoid: libexact.UndoGroupoidF2,
    gf: dsp.bits.Gf256,
    rs_gen6: [7]u8,
    crc32_rt: dsp.bits.CrcRuntime,
    dds_lut: [64]Cf32,
    fft_f64_plans: [cached_fft_lens.len]dsp.fft.FftPlan(f64),
    fft_f32_plans: [cached_fft_lens.len]dsp.fft.FftPlan(f32),
    rfft_f32_plans: [cached_fft_lens.len]dsp.fft.RealFftPlan(f32),
    c_fft_plans: [cached_fft_lens.len]*c_api.ExactFftPlanF32,
    c_crt: *c_api.ExactGarnerCrt24,
    c_groupoid: *c_api.ExactUndoGroupoidF2,

    // Reusable scratch buffers
    cf64_a: [96]Cf64 = undefined,
    cf64_b: [96]Cf64 = undefined,
    cf64_c: [96]Cf64 = undefined,
    cf64_ref: [96]Cf64 = undefined,
    cf64_scr: [1024]Cf64 = undefined,

    cf32_a: [96]Cf32 = undefined,
    cf32_b: [96]Cf32 = undefined,
    cf32_c: [96]Cf32 = undefined,
    cf32_scr: [1024]Cf32 = undefined,

    f32_a: [96]f32 = undefined,
    f32_b: [96]f32 = undefined,
    f32_c: [96]f32 = undefined,
    f32_d: [96]f32 = undefined,
    f32_e: [96]f32 = undefined,
    f32_f: [96]f32 = undefined,

    c_cf32_orig: [96]c_api.ExactComplexF32 = undefined,
    c_cf32_buf: [96]c_api.ExactComplexF32 = undefined,
    c_cf32_scr: [1024]c_api.ExactComplexF32 = undefined,

    fn create(alloc: std.mem.Allocator) !*WorkerState {
        const ws = try alloc.create(WorkerState);
        errdefer alloc.destroy(ws);

        ws.arena = std.heap.ArenaAllocator.init(alloc);
        errdefer ws.arena.deinit();

        ws.crt = libexact.GarnerCrt24.init();
        ws.groupoid = try libexact.UndoGroupoidF2.init(alloc, 16);
        errdefer ws.groupoid.deinit();

        ws.gf = dsp.bits.Gf256.init(dsp.bits.Gf256.POLY_RS);
        dsp.bits.rsGeneratorPoly(&ws.gf, &ws.rs_gen6, 6, 0);
        ws.crc32_rt = dsp.bits.CrcRuntime.init(.{
            .width = 32,
            .poly = 0x04C11DB7,
            .init = 0xFFFFFFFF,
            .reflect_in = true,
            .reflect_out = true,
            .xor_out = 0xFFFFFFFF,
        });
        dsp.osc.Dds(f32).fillLut(&ws.dds_lut);

        var n_f64: usize = 0;
        errdefer for (0..n_f64) |i| ws.fft_f64_plans[i].deinit(alloc);
        for (cached_fft_lens, 0..) |len, i| {
            ws.fft_f64_plans[i] = try dsp.fft.FftPlan(f64).init(alloc, len);
            n_f64 = i + 1;
        }

        var n_f32: usize = 0;
        errdefer for (0..n_f32) |i| ws.fft_f32_plans[i].deinit(alloc);
        for (cached_fft_lens, 0..) |len, i| {
            ws.fft_f32_plans[i] = try dsp.fft.FftPlan(f32).init(alloc, len);
            n_f32 = i + 1;
        }

        var n_r32: usize = 0;
        errdefer for (0..n_r32) |i| ws.rfft_f32_plans[i].deinit(alloc);
        for (cached_fft_lens, 0..) |len, i| {
            ws.rfft_f32_plans[i] = try dsp.fft.RealFftPlan(f32).init(alloc, len);
            n_r32 = i + 1;
        }

        var n_cfft: usize = 0;
        errdefer for (0..n_cfft) |i| c_api.exact_dsp_fft_plan_f32_free(ws.c_fft_plans[i]);
        for (cached_fft_lens, 0..) |len, i| {
            ws.c_fft_plans[i] = c_api.exact_dsp_fft_plan_f32_new(len) orelse return error.CApiFftPlanInitFailed;
            n_cfft = i + 1;
        }

        ws.c_crt = c_api.exact_garner_crt24_new() orelse return error.CApiCrtInitFailed;
        errdefer c_api.exact_garner_crt24_free(ws.c_crt);

        ws.c_groupoid = c_api.exact_undo_groupoid_f2_new(12) orelse return error.CApiGroupoidInitFailed;
        errdefer c_api.exact_undo_groupoid_f2_free(ws.c_groupoid);

        return ws;
    }

    fn destroy(ws: *WorkerState, alloc: std.mem.Allocator) void {
        c_api.exact_undo_groupoid_f2_free(ws.c_groupoid);
        c_api.exact_garner_crt24_free(ws.c_crt);
        for (ws.c_fft_plans) |p| c_api.exact_dsp_fft_plan_f32_free(p);
        for (&ws.rfft_f32_plans) |*p| p.deinit(alloc);
        for (&ws.fft_f32_plans) |*p| p.deinit(alloc);
        for (&ws.fft_f64_plans) |*p| p.deinit(alloc);
        ws.groupoid.deinit();
        ws.arena.deinit();
        alloc.destroy(ws);
    }
};

// =============================================================================
// 1. Exact Arithmetic, Curves, Crandall-50, SparseMont, Lattice, Ellipsoid, Groupoid, BFuse8, SIMD
// =============================================================================

fn fuzzExactIter(ws: *WorkerState, rand: std.Random, iter: usize) !void {
    const arena_alloc = ws.arena.allocator();

    // 1. wide_arith madd52lo/hi exact parity
    var a4: [4]u64 = undefined;
    var b4: [4]u64 = undefined;
    var acc4: [4]u64 = undefined;
    for (0..4) |i| {
        a4[i] = rand.int(u64);
        b4[i] = rand.int(u64);
        acc4[i] = rand.int(u64);
    }
    const lo = libexact.madd52lo(4, acc4, a4, b4);
    const hi = libexact.madd52hi(4, acc4, a4, b4);
    inline for (0..4) |i| {
        const prod: u128 = @as(u128, a4[i] & libexact.wide_arith.MASK52) * @as(u128, b4[i] & libexact.wide_arith.MASK52);
        if (lo[i] != acc4[i] +% @as(u64, @truncate(prod & libexact.wide_arith.MASK52))) return error.Madd52LoMismatch;
        if (hi[i] != acc4[i] +% @as(u64, @truncate(prod >> 52))) return error.Madd52HiMismatch;
    }

    // 2. curves: alternate secp112r1 & curve125 SIMD kernels vs u256 reference
    if ((iter & 1) == 0) {
        var al0: [4]u64 = undefined;
        var al1: [4]u64 = undefined;
        var al2: [4]u64 = undefined;
        var bl0: [4]u64 = undefined;
        var bl1: [4]u64 = undefined;
        var bl2: [4]u64 = undefined;
        var avs: [4]u128 = undefined;
        var bvs: [4]u128 = undefined;
        for (0..4) |lane| {
            avs[lane] = rand.int(u128);
            bvs[lane] = rand.int(u128);
            const ap = libexact.wide_arith.pack3(avs[lane]);
            const bp = libexact.wide_arith.pack3(bvs[lane]);
            al0[lane] = ap[0];
            al1[lane] = ap[1];
            al2[lane] = ap[2];
            bl0[lane] = bp[0];
            bl1[lane] = bp[1];
            bl2[lane] = bp[2];
        }
        const av_v: libexact.VecLimb3(4) = .{ .l0 = al0, .l1 = al1, .l2 = al2 };
        const bv_v: libexact.VecLimb3(4) = .{ .l0 = bl0, .l1 = bl1, .l2 = bl2 };
        const got_m = libexact.curves.mulSecp112ModM(4, av_v, bv_v);
        const got_s = libexact.curves.subSecp112ModM(4, av_v, bv_v);
        const got_r = libexact.curves.reducePSecp112(4, av_v);
        const mod_m112: u256 = (@as(u256, 1) << 128) - 3;
        const p112: u128 = libexact.curves.SECP112_P;
        const gm0: [4]u64 = got_m.l0;
        const gm1: [4]u64 = got_m.l1;
        const gm2: [4]u64 = got_m.l2;
        const gs0: [4]u64 = got_s.l0;
        const gs1: [4]u64 = got_s.l1;
        const gs2: [4]u64 = got_s.l2;
        const gr0: [4]u64 = got_r.l0;
        const gr1: [4]u64 = got_r.l1;
        const gr2: [4]u64 = got_r.l2;
        for (0..4) |lane| {
            const mv = libexact.wide_arith.unpack3(gm0[lane], gm1[lane], gm2[lane]);
            const exp_m: u128 = @intCast((@as(u256, avs[lane]) * @as(u256, bvs[lane])) % mod_m112);
            if (@as(u128, @intCast(@as(u256, mv) % mod_m112)) != exp_m) return error.Secp112MulMismatch;

            const sv = libexact.wide_arith.unpack3(gs0[lane], gs1[lane], gs2[lane]);
            const ar: u256 = @as(u256, avs[lane]) % mod_m112;
            const br: u256 = @as(u256, bvs[lane]) % mod_m112;
            const exp_s: u128 = @intCast(if (ar >= br) ar - br else mod_m112 - (br - ar));
            if (@as(u128, @intCast(@as(u256, sv) % mod_m112)) != exp_s) return error.Secp112SubMismatch;

            if (libexact.wide_arith.unpack3(gr0[lane], gr1[lane], gr2[lane]) != avs[lane] % p112) {
                return error.Secp112ReduceMismatch;
            }
        }
    } else {
        const p125: u128 = libexact.curves.CURVE125_P;
        var al0: [4]u64 = undefined;
        var al1: [4]u64 = undefined;
        var al2: [4]u64 = undefined;
        var bl0: [4]u64 = undefined;
        var bl1: [4]u64 = undefined;
        var bl2: [4]u64 = undefined;
        var avs: [4]u128 = undefined;
        var bvs: [4]u128 = undefined;
        for (0..4) |lane| {
            avs[lane] = rand.int(u128) % p125;
            bvs[lane] = rand.int(u128) % p125;
            const ap = libexact.wide_arith.pack3(avs[lane]);
            const bp = libexact.wide_arith.pack3(bvs[lane]);
            al0[lane] = ap[0];
            al1[lane] = ap[1];
            al2[lane] = ap[2];
            bl0[lane] = bp[0];
            bl1[lane] = bp[1];
            bl2[lane] = bp[2];
        }
        const av125: libexact.VecLimb3(4) = .{ .l0 = al0, .l1 = al1, .l2 = al2 };
        const bv125: libexact.VecLimb3(4) = .{ .l0 = bl0, .l1 = bl1, .l2 = bl2 };
        const gm = libexact.curves.mulCurve125(4, av125, bv125);
        const gq = libexact.curves.sqrCurve125(4, av125);
        const ga = libexact.curves.addCurve125(4, av125, bv125);
        const gs = libexact.curves.subCurve125(4, av125, bv125);
        const cm0: [4]u64 = gm.l0;
        const cm1: [4]u64 = gm.l1;
        const cm2: [4]u64 = gm.l2;
        const cq0: [4]u64 = gq.l0;
        const cq1: [4]u64 = gq.l1;
        const cq2: [4]u64 = gq.l2;
        const ca0: [4]u64 = ga.l0;
        const ca1: [4]u64 = ga.l1;
        const ca2: [4]u64 = ga.l2;
        const cs0: [4]u64 = gs.l0;
        const cs1: [4]u64 = gs.l1;
        const cs2: [4]u64 = gs.l2;
        for (0..4) |lane| {
            const exp_mul: u128 = @intCast((@as(u256, avs[lane]) * @as(u256, bvs[lane])) % @as(u256, p125));
            const exp_sqr: u128 = @intCast((@as(u256, avs[lane]) * @as(u256, avs[lane])) % @as(u256, p125));
            const exp_add: u128 = @intCast((@as(u256, avs[lane]) + @as(u256, bvs[lane])) % @as(u256, p125));
            const exp_sub: u128 = if (avs[lane] >= bvs[lane]) avs[lane] - bvs[lane] else p125 - (bvs[lane] - avs[lane]);
            if (libexact.wide_arith.unpack3(cm0[lane], cm1[lane], cm2[lane]) != exp_mul) return error.Curve125MulMismatch;
            if (libexact.wide_arith.unpack3(cq0[lane], cq1[lane], cq2[lane]) != exp_sqr) return error.Curve125SqrMismatch;
            if (libexact.wide_arith.unpack3(ca0[lane], ca1[lane], ca2[lane]) != exp_add) return error.Curve125AddMismatch;
            if (libexact.wide_arith.unpack3(cs0[lane], cs1[lane], cs2[lane]) != exp_sub) return error.Curve125SubMismatch;
        }
    }

    // 3. Crandall-50 RNS batch mul/add/sub + FWHT involution + Garner CRT round-trip
    const pidx = rand.uintLessThan(usize, libexact.crandall_rns_fwht.NUM_PRIMES);
    const p = libexact.crandall_rns_fwht.PRIMES[pidx];
    const c = libexact.crandall_rns_fwht.CRANDALL_CS[pidx];
    var ca: [16]u64 = undefined;
    var cb: [16]u64 = undefined;
    var cd: [16]u64 = undefined;
    for (0..16) |i| {
        ca[i] = rand.int(u64) % p;
        cb[i] = rand.int(u64) % p;
    }
    libexact.mulModCrandall50Batch(c, p, &cd, &ca, &cb);
    for (0..16) |i| {
        const exp: u64 = @intCast((@as(u128, ca[i]) * @as(u128, cb[i])) % p);
        if (cd[i] != exp) return error.CrandallMulMismatch;
    }
    libexact.addMod50Batch(p, &cd, &ca, &cb);
    for (0..16) |i| {
        const s = ca[i] + cb[i];
        const exp = if (s >= p) s - p else s;
        if (cd[i] != exp) return error.CrandallAddMismatch;
    }
    libexact.subMod50Batch(p, &cd, &ca, &cb);
    for (0..16) |i| {
        const exp = if (ca[i] >= cb[i]) ca[i] - cb[i] else p - (cb[i] - ca[i]);
        if (cd[i] != exp) return error.CrandallSubMismatch;
    }

    var fw: [16]u64 = ca;
    libexact.fwhtInPlaceMod50(4, &fw, c);
    libexact.fwhtInPlaceMod50(4, &fw, c);
    for (0..16) |i| {
        const exp: u64 = @intCast((@as(u128, ca[i]) * 16) % p);
        if (fw[i] != exp) return error.FwhtMismatch;
    }

    const sv = rand.int(i64);
    const res = ws.crt.decomposeSigned(@as(libexact.crandall_rns_fwht.I1280, sv));
    if (ws.crt.reconstructSigned(&res) != @as(libexact.crandall_rns_fwht.I1280, sv)) return error.GarnerCrtMismatch;

    // 4. sparse_mont (every 4th iter -> 250,000x across 1M)
    if ((iter & 3) == 0) {
        var sa: [4]u512 = undefined;
        var sb: [4]u512 = undefined;
        var sc: [4]u512 = undefined;
        if ((iter & 63) == 0) {
            sa = .{ 0, 1, P256_MOD - 1, P256_MOD - 2 };
            sb = .{ P256_MOD - 1, 0, P256_MOD - 1, 1 };
            sc = .{ 1, P256_MOD - 1, 0, P256_MOD - 3 };
        } else {
            for (0..4) |lane| {
                sa[lane] = rand.int(u512) % P256_MOD;
                sb[lane] = rand.int(u512) % P256_MOD;
                sc[lane] = rand.int(u512) % P256_MOD;
            }
        }
        const am = SparseMontP256.toMont(SparseMontP256.pack(sa));
        const bm = SparseMontP256.toMont(SparseMontP256.pack(sb));
        const cm = SparseMontP256.toMont(SparseMontP256.pack(sc));
        const out_vec = SparseMontP256.unpack(
            SparseMontP256.fromMont(
                SparseMontP256.mulLazy(
                    SparseMontP256.sqrLazy(
                        SparseMontP256.subLazy(
                            SparseMontP256.addLazy(SparseMontP256.mulLazy(am, bm), cm),
                            bm,
                        ),
                    ),
                    am,
                ),
            ),
        );
        inline for (0..4) |lane| {
            const t1 = scalarMulMod512(sa[lane], sb[lane], P256_MOD);
            const t2 = scalarAddMod512(t1, sc[lane], P256_MOD);
            const t3 = scalarSubMod512(t2, sb[lane], P256_MOD);
            const t4 = scalarMulMod512(t3, t3, P256_MOD);
            const exp_v = scalarMulMod512(t4, sa[lane], P256_MOD);
            if (out_vec[lane] != exp_v) return error.SparseMontMismatch;
        }
    }

    // 5. lattice (gaussReduce2D every iter; lllReduceEuclidean every 64th iter) + ellipsoid
    var v0 = [2]i64{ rand.intRangeAtMost(i64, -50_000, 50_000), rand.intRangeAtMost(i64, -50_000, 50_000) };
    var v1 = [2]i64{ rand.intRangeAtMost(i64, -50_000, 50_000), rand.intRangeAtMost(i64, -50_000, 50_000) };
    const det_before = @abs(@as(i128, v0[0]) * @as(i128, v1[1]) - @as(i128, v0[1]) * @as(i128, v1[0]));
    libexact.gaussReduce2D(i64, &v0, &v1);
    const det_after = @abs(@as(i128, v0[0]) * @as(i128, v1[1]) - @as(i128, v0[1]) * @as(i128, v1[0]));
    if (det_before != det_after) return error.Gauss2dDetMismatch;
    const n0_sq: i128 = @as(i128, v0[0]) * @as(i128, v0[0]) + @as(i128, v0[1]) * @as(i128, v0[1]);
    const n1_sq: i128 = @as(i128, v1[0]) * @as(i128, v1[0]) + @as(i128, v1[1]) * @as(i128, v1[1]);
    if (n0_sq > n1_sq) return error.Gauss2dOrderMismatch;

    if ((iter & 63) == 0) {
        // Unimodular 3x3 basis with |det| == 1
        var basis3: [3][3]i64 = .{
            .{ 1, rand.intRangeAtMost(i64, -12, 12), rand.intRangeAtMost(i64, -12, 12) },
            .{ 0, 1, rand.intRangeAtMost(i64, -12, 12) },
            .{ 0, 0, 1 },
        };
        const k1 = rand.intRangeAtMost(i64, -5, 5);
        const k2 = rand.intRangeAtMost(i64, -5, 5);
        for (0..3) |col| {
            basis3[1][col] += k1 * basis3[0][col];
            basis3[2][col] += k2 * basis3[1][col];
        }
        libexact.lllReduceEuclidean(3, i64, f64, &basis3, .{});
        if (@abs(det3I64(basis3)) != 1) return error.LllEuclideanDetMismatch;
    }

    const ea0: i64 = @max(@as(i64, 1), @as(i64, rand.intRangeAtMost(i8, 1, 64)));
    const eb0: i64 = rand.intRangeAtMost(i8, -32, 32);
    const ea1: i64 = rand.intRangeAtMost(i8, -32, 32);
    const eb1: i64 = @max(@as(i64, 1), @as(i64, rand.intRangeAtMost(i8, 1, 64)));
    const ell = libexact.MinimalEllipse2D.init(ea0, eb0, ea1, eb1, 1.0, 0.0, 1.0 + rand.float(f64) * 4.0, 200.0, 64, 64);
    const basis_det = ea0 * eb1 - eb0 * ea1;
    if (basis_det != 0 and !ell.contains(0, 0)) return error.EllipseOriginMissing;
    if (basis_det == 0 and ell.contains(0, 0)) return error.EllipseDegenerateNotEmpty;
    const row_q: u32 = rand.uintLessThan(u32, 32);
    const rr = ell.rowXRange(row_q, 32, 64);
    if (rr.lo > rr.hi or rr.hi > 64) return error.EllipseRowRangeInvalid;

    // 6. Reusable UndoGroupoidF2 backtrack invariance
    _ = try ws.groupoid.pushLevel();
    for (0..8) |_| {
        const u: u32 = @intCast(rand.uintLessThan(usize, 16));
        const v: u32 = @intCast(rand.uintLessThan(usize, 16));
        _ = try ws.groupoid.addXor2(u, v, rand.int(u1), rand.int(u32));
    }
    _ = try ws.groupoid.pin(@intCast(rand.uintLessThan(usize, 16)), rand.int(u1), rand.int(u32));
    const f_res = ws.groupoid.find(@intCast(rand.uintLessThan(usize, 16)));
    if (f_res.root >= 16) return error.GroupoidRootOob;
    ws.groupoid.popLevel();
    if (ws.groupoid.decisionLevel() != 0) return error.GroupoidLevelMismatch;
    for (0..16) |u| {
        if (ws.groupoid.resolve(@intCast(u)) != null) return error.GroupoidRollbackFailed;
    }

    // 7. BinaryFuse8 malformed blob resilience + periodic real build/query
    var junk: [96]u8 = undefined;
    const jlen = rand.uintAtMost(usize, junk.len);
    rand.bytes(junk[0..jlen]);
    if (libexact.BinaryFuse8View.fromBytes(junk[0..jlen])) |view| {
        _ = view.contains(rand.int(u64));
    }
    if ((iter & 255) == 0) {
        var keys: [24]u64 = undefined;
        const base_k = rand.int(u64);
        for (0..keys.len) |i| keys[i] = splitMix64(base_k +% @as(u64, @intCast(i)));
        const owned = (try libexact.BinaryFuse8.build(arena_alloc, &keys)) orelse return error.BfuseBuildNull;
        const view = owned.view() orelse return error.BfuseViewNull;
        for (keys) |k| {
            if (!view.contains(k)) return error.BfuseFalseNegative;
        }
    }

    // 8. SIMD kernels bit-exact hardware vs scalar
    var w64: [64]i8 align(64) = undefined;
    var x64: [64]u8 align(64) = undefined;
    rand.bytes(std.mem.sliceAsBytes(&w64));
    rand.bytes(&x64);
    if (libexact.dotI8U8Auto(&w64, &x64) != libexact.dotI8U8Scalar(&w64, &x64)) return error.DotI8U8Mismatch;

    const px = rand.int(u64);
    const pm = rand.int(u64);
    if (libexact.pext64Auto(px, pm) != libexact.pext64Portable(px, pm)) return error.Pext64Mismatch;

    var blk: [64]u8 = undefined;
    rand.bytes(&blk);
    var h1: [8]u32 = undefined;
    var h2: [8]u32 = undefined;
    libexact.sha256Compress1x(&libexact.SHA256_IV, &blk, &h1, libexact.hostFeatures().hasShaAccel());
    libexact.sha256Compress1x(&libexact.SHA256_IV, &blk, &h2, false);
    if (!std.mem.eql(u32, &h1, &h2)) return error.Sha256Mismatch;

    var mat_rows: [8]u8 = undefined;
    rand.bytes(&mat_rows);
    const xc = rand.int(u8);
    var gf_hw: [33]u8 = undefined;
    var gf_sc: [33]u8 = undefined;
    rand.bytes(&gf_hw);
    @memcpy(&gf_sc, &gf_hw);
    libexact.gf2AffineTransform8x8(mat_rows, xc, &gf_hw, libexact.hostFeatures().hasGfni());
    libexact.gf2AffineTransform8x8(mat_rows, xc, &gf_sc, false);
    if (!std.mem.eql(u8, &gf_hw, &gf_sc)) return error.Gf2AffineMismatch;
}

// =============================================================================
// 2. All 16 DSP Modules + All 10 Fused SDR Kernels
// =============================================================================

fn fuzzDspIter(ws: *WorkerState, rand: std.Random, iter: usize) !void {
    const arena_alloc = ws.arena.allocator();

    // ---- (1) dsp.types: Q15, Q31, Cf16, Cf32, Cf64 --------------------------
    const fx = randF32(rand, 0.95);
    const fy = randF32(rand, 0.95);
    const q15_x = dsp.Q15.fromFloat(f32, fx);
    const q15_y = dsp.Q15.fromFloat(f32, fy);
    if (@abs(q15_x.toFloat(f32) - fx) > 1e-4) return error.Q15RoundTripFailed;
    const q15_prod = q15_x.mul(q15_y);
    if (@abs(q15_prod.toFloat(f32) - (fx * fy)) > 2e-4) return error.Q15MulFailed;
    _ = q15_x.add(q15_y).sub(q15_y).neg().toQ31();

    const q31_x = dsp.Q31.fromFloat(f64, @as(f64, fx));
    const q31_y = dsp.Q31.fromFloat(f64, @as(f64, fy));
    if (@abs(q31_x.toFloat(f64) - @as(f64, fx)) > 1e-7) return error.Q31RoundTripFailed;
    _ = q31_x.mul(q31_y).add(q31_x).toQ15();

    const z16 = Cf16.init(@floatCast(fx), @floatCast(fy));
    const z16_p = z16.mulConj(z16);
    if (@abs(@as(f32, @floatCast(z16_p.im))) > 1e-3) return error.Cf16MulConjImNonZero;
    const z32 = Cf32.init(fx, fy);
    if (@abs(z32.mulConj(z32).re - z32.magSq()) > 1e-5) return error.Cf32MagSqMismatch;
    const z64 = Cf64.init(@as(f64, fx), @as(f64, fy));
    if (@abs(z64.mulConj(z64).re - z64.magSq()) > 1e-12) return error.Cf64MagSqMismatch;

    // ---- (2) dsp.vec: unaligned slices, masked ops, saturating ops, prefix sums
    const vlen: usize = 5 + rand.uintLessThan(usize, 28); // 5..32
    for (0..vlen + 1) |i| {
        ws.f32_a[i] = randF32(rand, 4.0);
        ws.f32_b[i] = randF32(rand, 4.0);
        ws.f32_c[i] = randF32(rand, 4.0);
    }
    const ua = ws.f32_a[1 .. vlen + 1];
    const ub = ws.f32_b[1 .. vlen + 1];
    const uc = ws.f32_c[1 .. vlen + 1];
    const uo = ws.f32_d[1 .. vlen + 1];
    const uo2 = ws.f32_e[1 .. vlen + 1];

    dsp.vec.add(f32, uo, ua, ub);
    dsp.vec.sub(f32, uo2, uo, ub);
    for (0..vlen) |i| {
        if (@abs(uo2[i] - ua[i]) > 1e-4) return error.VecAddSubMismatch;
    }
    dsp.vec.fma(f32, uo, ua, ub, uc);
    for (0..vlen) |i| {
        if (@abs(uo[i] - (ua[i] * ub[i] + uc[i])) > 1e-4) return error.VecFmaMismatch;
    }
    dsp.vec.fms(f32, uo, ua, ub, uc);
    dsp.vec.fnma(f32, uo, ua, ub, uc);

    const mm = dsp.vec.minMaxArg(f32, ua) orelse return error.VecMinMaxNull;
    if (mm.min_val > mm.max_val or mm.min_idx >= vlen or mm.max_idx >= vlen) return error.VecMinMaxInvalid;

    dsp.vec.prefixSumInclusive(f32, uo, ua);
    dsp.vec.prefixSumExclusive(f32, uo2, ua);
    for (0..vlen) |i| {
        if (@abs((uo[i] - uo2[i]) - ua[i]) > 1e-3) return error.VecPrefixSumMismatch;
    }

    var mask_buf: [32]bool = undefined;
    for (0..vlen) |i| mask_buf[i] = (rand.int(u1) == 1);
    dsp.vec.select(f32, uo, mask_buf[0..vlen], ua, ub);
    dsp.vec.maskedAdd(f32, uo2, mask_buf[0..vlen], ua, ub);
    for (0..vlen) |i| {
        const exp_sel = if (mask_buf[i]) ua[i] else ub[i];
        const exp_madd = if (mask_buf[i]) ua[i] + ub[i] else ua[i];
        if (uo[i] != exp_sel or @abs(uo2[i] - exp_madd) > 1e-5) return error.VecMaskedMismatch;
    }
    dsp.vec.maskedMul(f32, uo, mask_buf[0..vlen], ua, ub);
    dsp.vec.maskedFill(f32, uo, mask_buf[0..vlen], 1.5);

    var s16_a: [17]i16 = undefined;
    var s16_b: [17]i16 = undefined;
    var s16_o: [17]i16 = undefined;
    for (0..17) |i| {
        s16_a[i] = rand.int(i16);
        s16_b[i] = rand.int(i16);
    }
    dsp.vec.addSat(i16, &s16_o, &s16_a, &s16_b);
    for (0..17) |i| if (s16_o[i] != (s16_a[i] +| s16_b[i])) return error.VecAddSatMismatch;
    dsp.vec.subSat(i16, &s16_o, &s16_a, &s16_b);
    for (0..17) |i| if (s16_o[i] != (s16_a[i] -| s16_b[i])) return error.VecSubSatMismatch;
    dsp.vec.mulSat(i16, &s16_o, &s16_a, &s16_b);
    for (0..17) |i| if (s16_o[i] != (s16_a[i] *| s16_b[i])) return error.VecMulSatMismatch;

    // ---- (3) dsp.math: exact vs fast error bounds + NaN/Inf/subnormal safety
    const mlen: usize = @min(vlen, 24);
    const mx = ws.f32_a[0..mlen];
    const my = ws.f32_b[0..mlen];
    const s_ex = ws.f32_c[0..mlen];
    const s_fa = ws.f32_d[0..mlen];
    const c_ex = ws.f32_e[0..mlen];
    const c_fa = ws.f32_f[0..mlen];
    for (0..mlen) |i| {
        mx[i] = randF32(rand, 6.0);
        my[i] = randF32(rand, 6.0);
    }
    dsp.math.sincos(f32, s_ex, c_ex, mx, .exact);
    dsp.math.sincos(f32, s_fa, c_fa, mx, .fast);
    for (0..mlen) |i| {
        if (@abs(s_ex[i] - s_fa[i]) > 5e-5 or @abs(c_ex[i] - c_fa[i]) > 5e-5) return error.FastSinCosBoundExceeded;
    }
    dsp.math.atan2(f32, s_ex, my, mx, .exact);
    dsp.math.atan2(f32, s_fa, my, mx, .fast);
    for (0..mlen) |i| {
        if (@abs(mx[i]) + @abs(my[i]) > 1e-4) {
            if (@abs(dsp.math.wrapPhaseScalar(f32, s_ex[i] - s_fa[i])) > 1e-3) return error.FastAtan2BoundExceeded;
        }
    }
    dsp.math.tanh(f32, s_ex, mx, .exact);
    dsp.math.tanh(f32, s_fa, mx, .fast);
    for (0..mlen) |i| {
        if (@abs(s_ex[i] - s_fa[i]) > 1e-4) return error.FastTanhBoundExceeded;
    }
    // Positive domain: exp, log2, rsqrt, powerToDb <-> dbToPower
    for (0..mlen) |i| my[i] = 0.05 + rand.float(f32) * 8.0;
    dsp.math.log2(f32, s_ex, my, .exact);
    dsp.math.log2(f32, s_fa, my, .fast);
    dsp.math.rsqrt(f32, c_ex, my, .exact);
    dsp.math.rsqrt(f32, c_fa, my, .fast);
    for (0..mlen) |i| {
        if (@abs(s_ex[i] - s_fa[i]) > 5e-4) return error.FastLog2BoundExceeded;
        if (@abs(c_ex[i] - c_fa[i]) > 1e-4 * @max(@as(f32, 1.0), @abs(c_ex[i]))) return error.FastRsqrtBoundExceeded;
    }
    dsp.math.powerToDb(f32, s_ex, my, 1e-12, .exact);
    dsp.math.dbToPower(f32, s_fa, s_ex, .exact);
    for (0..mlen) |i| {
        if (@abs(my[i] - s_fa[i]) > 1e-4 * @max(@as(f32, 1.0), my[i])) return error.DbPowerRoundTripFailed;
    }
    if ((iter & 7) == 0) {
        var extreme = [8]f32{
            std.math.nan(f32),
            std.math.inf(f32),
            -std.math.inf(f32),
            0.0,
            -0.0,
            1e-40,
            -1e-40,
            @bitCast(rand.int(u32)),
        };
        var ex_out1: [8]f32 = undefined;
        var ex_out2: [8]f32 = undefined;
        dsp.math.sincos(f32, &ex_out1, &ex_out2, &extreme, .fast);
        dsp.math.atan2(f32, &ex_out1, &extreme, &extreme, .fast);
        dsp.math.tanh(f32, &ex_out1, &extreme, .fast);
        dsp.math.exp(f32, &ex_out1, &extreme, .fast);
        dsp.math.log(f32, &ex_out1, &extreme, .fast);
        dsp.math.rsqrt(f32, &ex_out1, &extreme, .fast);
        dsp.math.wrapPhase(f32, &ex_out1, &extreme);
        dsp.math.powerToDb(f32, &ex_out1, &extreme, 1e-12, .fast);
        dsp.math.dbToPower(f32, &ex_out2, &ex_out1, .fast);
    }

    // ---- (4) dsp.fft: cached-plan round-trip + RFFT + fftShift + DFT parity + dynamic plan
    const plan_idx = rand.uintLessThan(usize, cached_fft_lens.len);
    const n_fft = cached_fft_lens[plan_idx];
    const x64 = ws.cf64_a[0..n_fft];
    const y64 = ws.cf64_b[0..n_fft];
    const rt64 = ws.cf64_c[0..n_fft];
    for (0..n_fft) |i| x64[i] = Cf64.init(randF64(rand, 4.0), randF64(rand, 4.0));
    ws.fft_f64_plans[plan_idx].forward(y64, x64, &ws.cf64_scr);
    ws.fft_f64_plans[plan_idx].inverse(rt64, y64, &ws.cf64_scr);
    for (0..n_fft) |i| {
        if (@abs(x64[i].re - rt64[i].re) > 1e-7 or @abs(x64[i].im - rt64[i].im) > 1e-7) {
            return error.FftRoundTripFailed;
        }
    }
    if ((iter & 15) == 0) {
        const dft_idx = plan_idx % small_dft_count;
        const dn = cached_fft_lens[dft_idx];
        const dx = ws.cf64_a[0..dn];
        const dy = ws.cf64_b[0..dn];
        const dref = ws.cf64_ref[0..dn];
        for (0..dn) |i| dx[i] = Cf64.init(randF64(rand, 3.0), randF64(rand, 3.0));
        ws.fft_f64_plans[dft_idx].forward(dy, dx, &ws.cf64_scr);
        dsp.fft.dftReference(f64, dref, dx, .forward);
        for (0..dn) |i| {
            if (@abs(dref[i].re - dy[i].re) > 1e-7 or @abs(dref[i].im - dy[i].im) > 1e-7) {
                return error.FftDftMismatch;
            }
        }
    }

    const rlen = n_fft;
    const rx = ws.f32_a[0..rlen];
    const rrt = ws.f32_b[0..rlen];
    const rsh = ws.f32_c[0..rlen];
    const runsh = ws.f32_d[0..rlen];
    const rspec = ws.cf32_a[0..dsp.fft.RealFftPlan(f32).outLen(rlen)];
    for (0..rlen) |i| rx[i] = randF32(rand, 4.0);
    ws.rfft_f32_plans[plan_idx].forward(rspec, rx, &ws.cf32_scr);
    ws.rfft_f32_plans[plan_idx].inverse(rrt, rspec, &ws.cf32_scr);
    for (0..rlen) |i| {
        if (@abs(rx[i] - rrt[i]) > 5e-3) return error.RfftRoundTripFailed;
    }
    dsp.fft.fftShift(f32, rsh, rx);
    dsp.fft.ifftShift(f32, runsh, rsh);
    for (0..rlen) |i| {
        if (runsh[i] != rx[i]) return error.FftShiftRoundTripFailed;
    }

    if ((iter & 255) == 0) {
        const dyn_n = 1 + rand.uintLessThan(usize, 96);
        var dplan = try dsp.fft.FftPlan(f64).init(arena_alloc, dyn_n);
        defer dplan.deinit(arena_alloc);
        const dx = ws.cf64_a[0..dyn_n];
        const dy = ws.cf64_b[0..dyn_n];
        const drt = ws.cf64_c[0..dyn_n];
        for (0..dyn_n) |i| dx[i] = Cf64.init(randF64(rand, 3.0), randF64(rand, 3.0));
        dplan.forward(dy, dx, &ws.cf64_scr);
        dplan.inverse(drt, dy, &ws.cf64_scr);
        for (0..dyn_n) |i| {
            if (@abs(dx[i].re - drt[i].re) > 1e-6 or @abs(dx[i].im - drt[i].im) > 1e-6) {
                return error.DynamicFftRoundTripFailed;
            }
        }
        var drplan = try dsp.fft.RealFftPlan(f32).init(arena_alloc, dyn_n);
        defer drplan.deinit(arena_alloc);
        const drx = ws.f32_a[0..dyn_n];
        const drrt = ws.f32_b[0..dyn_n];
        const drspec = ws.cf32_a[0..dsp.fft.RealFftPlan(f32).outLen(dyn_n)];
        for (0..dyn_n) |i| drx[i] = randF32(rand, 3.0);
        drplan.forward(drspec, drx, &ws.cf32_scr);
        drplan.inverse(drrt, drspec, &ws.cf32_scr);
        for (0..dyn_n) |i| {
            if (@abs(drx[i] - drrt[i]) > 5e-3) return error.DynamicRfftRoundTripFailed;
        }
    }

    // ---- (5) dsp.filter: FIR vs SymmetricFir, Biquad, DcBlocker, CIC, OLA/OLS
    const half_t = [3]f32{ randF32(rand, 1.0), randF32(rand, 1.0), randF32(rand, 1.0) };
    const full_t = [5]f32{ half_t[0], half_t[1], half_t[2], half_t[1], half_t[0] };
    var rev_t: [5]f32 = undefined;
    dsp.filter.FirFilter(Cf32, f32).reverseTaps(&rev_t, &full_t);
    var h1_buf: [10]Cf32 = undefined;
    var h2_buf: [10]Cf32 = undefined;
    var fir1 = dsp.filter.FirFilter(Cf32, f32).init(&rev_t, &h1_buf);
    var fir2 = dsp.filter.SymmetricFir(Cf32, f32).init(&half_t, 5, .symmetric, &h2_buf);
    for (0..8) |_| {
        const inp = Cf32.init(randF32(rand, 2.0), randF32(rand, 2.0));
        const y1 = fir1.step(inp);
        const y2 = fir2.step(inp);
        if (@abs(y1.re - y2.re) > 1e-4 or @abs(y1.im - y2.im) > 1e-4) return error.SymFirMismatch;
    }

    if ((iter & 3) == 0) {
        const anti_half = [2]f32{ randF32(rand, 1.0), randF32(rand, 1.0) };
        const anti_full = [4]f32{ anti_half[0], anti_half[1], -anti_half[1], -anti_half[0] };
        var rev_anti: [4]f32 = undefined;
        dsp.filter.FirFilter(Cf32, f32).reverseTaps(&rev_anti, &anti_full);
        var ha1: [8]Cf32 = undefined;
        var ha2: [8]Cf32 = undefined;
        var fa1 = dsp.filter.FirFilter(Cf32, f32).init(&rev_anti, &ha1);
        var fa2 = dsp.filter.SymmetricFir(Cf32, f32).init(&anti_half, 4, .antisymmetric, &ha2);
        for (0..6) |_| {
            const inp = Cf32.init(randF32(rand, 2.0), randF32(rand, 2.0));
            const y1 = fa1.step(inp);
            const y2 = fa2.step(inp);
            if (@abs(y1.re - y2.re) > 1e-4 or @abs(y1.im - y2.im) > 1e-4) return error.AntiSymFirMismatch;
        }
    }

    var bq = dsp.filter.Biquad(f32).init(.{ .b0 = 0.2, .b1 = 0.2, .b2 = 0.1, .a1 = -0.4, .a2 = 0.1 });
    var dcb = dsp.filter.DcBlocker(f32).init(0.95);
    for (0..8) |i| {
        const y_bq = bq.step(ws.f32_a[i]);
        const y_dc = dcb.step(y_bq);
        if (!isFiniteF32(y_dc)) return error.IirNonFinite;
    }

    var cic_integ: [2]i64 = undefined;
    var cic_comb: [2]i64 = undefined;
    var cic_dec = dsp.filter.CicDecimator.init(&cic_integ, &cic_comb, 2, 1, 2);
    var cic_in: [8]i64 = undefined;
    var cic_mid: [4]i64 = undefined;
    var cic_out: [8]i64 = undefined;
    for (&cic_in) |*v| v.* = rand.int(i64);
    const cd_sc = cic_dec.process(&cic_mid, &cic_in);
    if (cd_sc.produced != 4) return error.CicDecimCountMismatch;
    var cic_icomb: [2]i64 = undefined;
    var cic_iinteg: [2]i64 = undefined;
    var cic_int = dsp.filter.CicInterpolator.init(&cic_icomb, &cic_iinteg, 2, 1, 2);
    const ci_sc = cic_int.process(&cic_out, &cic_mid);
    if (ci_sc.produced != 8) return error.CicInterpCountMismatch;

    if ((iter & 31) == 0) {
        const plan32 = &ws.fft_f32_plans[idx_fft_32];
        var htaps: [5]Cf32 = undefined;
        for (&htaps) |*v| v.* = Cf32.init(randF32(rand, 1.0), randF32(rand, 1.0));
        var h_fft: [32]Cf32 = undefined;
        dsp.filter.OverlapAddConvolver(f32).prepareFilterFft(plan32, &h_fft, &htaps, &ws.cf32_scr);
        var sig24: [24]Cf32 = undefined;
        for (&sig24) |*v| v.* = Cf32.init(randF32(rand, 2.0), randF32(rand, 2.0));
        var dir28: [28]Cf32 = undefined;
        dsp.filter.convolveDirect(Cf32, &dir28, &sig24, &htaps, .full);

        var ov_add: [4]Cf32 = undefined;
        var ov_sav: [4]Cf32 = undefined;
        var ola = dsp.filter.OverlapAddConvolver(f32).init(plan32, &h_fft, 5, &ov_add);
        var ols = dsp.filter.OverlapSaveConvolver(f32).init(plan32, &h_fft, 5, &ov_sav);
        var out_ola: [24]Cf32 = undefined;
        var out_ols: [24]Cf32 = undefined;
        _ = ola.processBlock(out_ola[0..12], sig24[0..12], &ws.cf32_scr);
        _ = ola.processBlock(out_ola[12..24], sig24[12..24], &ws.cf32_scr);
        _ = ols.processBlock(out_ols[0..12], sig24[0..12], &ws.cf32_scr);
        _ = ols.processBlock(out_ols[12..24], sig24[12..24], &ws.cf32_scr);
        for (0..24) |i| {
            if (@abs(out_ola[i].re - dir28[i].re) > 2e-3 or @abs(out_ola[i].im - dir28[i].im) > 2e-3) {
                return error.OverlapAddMismatch;
            }
            if (@abs(out_ols[i].re - dir28[i].re) > 2e-3 or @abs(out_ols[i].im - dir28[i].im) > 2e-3) {
                return error.OverlapSaveMismatch;
            }
        }
    }

    // ---- (6) dsp.osc: NCO, DDS, RecursiveOsc, LinearChirp -------------------
    const freq_hz = randF64(rand, 12000.0);
    const ph0 = randF64(rand, std.math.pi);
    var nco = dsp.osc.Nco(f32).init(freq_hz, 48000.0, ph0, rand.int(u16));
    var dds = dsp.osc.Dds(f32).init(&ws.dds_lut, randF64(rand, 0.4), ph0);
    var rosc = dsp.osc.RecursiveOsc(f32).init(randF64(rand, 0.4), ph0);
    var chirp = dsp.osc.LinearChirp(f32).init(freq_hz, -freq_hz, 32, 48000.0, ph0, 0);
    for (0..6) |_| {
        const zn = nco.stepComplex();
        const zd = dds.stepComplex();
        const zr = rosc.step();
        const zc = chirp.step();
        if (@abs(zn.magSq() - 1.0) > 1e-3 or @abs(zr.magSq() - 1.0) > 1e-2 or @abs(zc.magSq() - 1.0) > 1e-3) {
            return error.OscUnitNormFailed;
        }
        if (zd.magSq() < 0.85 or zd.magSq() > 1.15) return error.DdsNormFailed;
    }

    // ---- (7) dsp.corr: auto/cross/normalized/peak interp/phaseDiff/instFreq/FFT
    var ac_out: [8]f32 = undefined;
    dsp.corr.autocorrelate(f32, &ac_out, ws.f32_a[0..16], .raw);
    const e16 = dsp.vec.sumSq(f32, ws.f32_a[0..16]);
    if (ac_out[0] < -1e-4 or @abs(ac_out[0] - e16) > 1e-2 * @max(@as(f32, 1.0), e16)) {
        return error.AutocorrZeroLagMismatch;
    }
    var cv_out: [9]f32 = undefined;
    var cn_out: [9]f32 = undefined;
    dsp.corr.correlateValid(f32, &cv_out, ws.f32_a[0..16], ws.f32_b[0..8]);
    dsp.corr.correlateNormalized(f32, &cn_out, ws.f32_a[0..16], ws.f32_b[0..8], 1e-12);
    for (cn_out) |v| {
        if (!isFiniteF32(v) or @abs(v) > 1.005) return error.NormCorrBoundExceeded;
    }
    const pp = dsp.corr.parabolicPeak(f32, ws.f32_a[0], ws.f32_a[1], ws.f32_a[2]);
    const pj = dsp.corr.interpolatePeakJacobsen(
        f32,
        Cf32.init(ws.f32_a[0], ws.f32_b[0]),
        Cf32.init(ws.f32_a[1], ws.f32_b[1]),
        Cf32.init(ws.f32_a[2], ws.f32_b[2]),
    );
    const pq = dsp.corr.interpolatePeakQuinn(
        f32,
        Cf32.init(ws.f32_a[0], ws.f32_b[0]),
        Cf32.init(ws.f32_a[1], ws.f32_b[1]),
        Cf32.init(ws.f32_a[2], ws.f32_b[2]),
    );
    if (@abs(pp.delta) > 0.5001 or @abs(pj) > 0.5001 or @abs(pq) > 0.5001) return error.PeakInterpOob;

    const cx12 = ws.cf32_a[0..12];
    for (0..12) |i| cx12[i] = Cf32.init(ws.f32_a[i], ws.f32_b[i]);
    var pd10: [10]f32 = undefined;
    var if11: [11]f32 = undefined;
    dsp.corr.phaseDiff(f32, &pd10, cx12, 2);
    dsp.corr.instantaneousFreq(f32, &if11, cx12, 48000.0);

    if ((iter & 31) == 0) {
        const cx16 = ws.cf32_a[0..16];
        const cy12 = ws.cf32_b[0..12];
        for (0..16) |i| cx16[i] = Cf32.init(randF32(rand, 2.0), randF32(rand, 2.0));
        for (0..12) |i| cy12[i] = Cf32.init(randF32(rand, 2.0), randF32(rand, 2.0));
        var cf_fft: [27]Cf32 = undefined;
        var cf_ref: [27]Cf32 = undefined;
        dsp.corr.correlateFft(f32, &ws.fft_f32_plans[idx_fft_64], &cf_fft, cx16, cy12, &ws.cf32_scr);
        dsp.corr.correlateFull(Cf32, &cf_ref, cx16, cy12);
        for (0..27) |i| {
            if (@abs(cf_fft[i].re - cf_ref[i].re) > 5e-3 or @abs(cf_fft[i].im - cf_ref[i].im) > 5e-3) {
                return error.CorrFftMismatch;
            }
        }
    }

    // ---- (8) dsp.spectral: O(N) median/percentilesTwo/topK vs sort, moments, thresholdRuns, Welch
    const sp_src = ws.f32_a[0..vlen];
    const sp_scr = ws.f32_e[0..vlen];
    const sp_srt = ws.f32_f[0..vlen];
    @memcpy(sp_srt, sp_src);
    std.mem.sort(f32, sp_srt, {}, std.sort.asc(f32));
    const med = dsp.spectral.median(f32, sp_src, sp_scr) orelse return error.MedianNull;
    const exp_med = if ((vlen & 1) == 1) sp_srt[vlen / 2] else 0.5 * (sp_srt[vlen / 2 - 1] + sp_srt[vlen / 2]);
    if (@abs(med - exp_med) > 1e-5) return error.MedianMismatch;

    const q1 = rand.float(f64);
    const q2 = rand.float(f64);
    const p2 = dsp.spectral.percentilesTwo(f32, sp_src, q1, q2, sp_scr) orelse return error.PercentileTwoNull;
    const p1_ref = dsp.spectral.percentile(f32, sp_src, q1, sp_scr) orelse return error.PercentileNull;
    const p2_ref = dsp.spectral.percentile(f32, sp_src, q2, sp_scr) orelse return error.PercentileNull;
    if (@abs(p2.lo - p1_ref) > 1e-4 or @abs(p2.hi - p2_ref) > 1e-4) return error.PercentileTwoMismatch;

    var tk_out: [4]dsp.spectral.TopKEntry(f32) = undefined;
    const tk_n = dsp.spectral.topK(f32, &tk_out, sp_src);
    for (0..tk_n) |i| {
        if (@abs(tk_out[i].value - sp_srt[vlen - 1 - i]) > 1e-6) return error.TopKMismatch;
    }
    const hm = dsp.spectral.higherMoments(f32, sp_src);
    if (hm.variance < -1e-9) return error.NegativeVariance;

    var sp_runs: [16]dsp.spectral.ThresholdRun(f32) = undefined;
    const nr = dsp.spectral.thresholdRuns(f32, &sp_runs, sp_src, 0.5);
    for (0..nr) |i| {
        if (sp_runs[i].start + sp_runs[i].len > vlen or sp_runs[i].peak_index < sp_runs[i].start or sp_runs[i].peak_index >= sp_runs[i].start + sp_runs[i].len) {
            return error.ThresholdRunInvalid;
        }
    }

    if ((iter & 63) == 0) {
        const wsig = ws.cf32_a[0..64];
        for (0..64) |i| wsig[i] = Cf32.init(randF32(rand, 2.0), randF32(rand, 2.0));
        var wwin: [32]f32 = undefined;
        dsp.window.hann(f32, &wwin, .periodic);
        var wpsd: [32]f32 = undefined;
        var fpsd: [32]f32 = undefined;
        const nframes = dsp.spectral.welchPsd(f32, &ws.fft_f32_plans[idx_fft_32], &wpsd, wsig, &wwin, 16, 48000.0, &fpsd, &ws.cf32_scr);
        if (nframes != 3) return error.WelchFrameCountMismatch;
        for (wpsd) |v| if (!isFiniteF32(v) or v < 0) return error.WelchPsdInvalid;
        _ = dsp.spectral.spectralCentroid(f32, &wpsd);
        _ = dsp.spectral.occupiedBandwidth(f32, &wpsd, 0.9, 1500.0);
        _ = dsp.spectral.spectralFlatness(f32, &wpsd, 1e-12);
        var hbins: [8]usize = undefined;
        _ = dsp.spectral.histogram(f32, &hbins, sp_src, -4.0, 4.0);
        _ = dsp.spectral.estimateNoiseFloorSigmaClip(f32, &wpsd, 2.5, 4);
    }

    // ---- (9) dsp.window: besselI0 + window rotation (every 4th iter) --------
    if ((iter & 3) == 0) {
        const bx = randF64(rand, 10.0);
        const bi0 = dsp.window.besselI0(bx);
        const bi0_neg = dsp.window.besselI0(-bx);
        if (bi0 < 1.0 or @abs(bi0 - bi0_neg) > 1e-11 * bi0) return error.BesselI0Invalid;

        var wbuf: [17]f32 = undefined;
        const wlen: usize = if ((iter & 4) == 0) 16 else 17;
        const wdst = wbuf[0..wlen];
        switch ((iter >> 2) % 9) {
            0 => dsp.window.hann(f32, wdst, .periodic),
            1 => dsp.window.hamming(f32, wdst, .symmetric),
            2 => dsp.window.blackman(f32, wdst, .symmetric),
            3 => dsp.window.blackmanHarris(f32, wdst, .periodic),
            4 => dsp.window.kaiser(f32, wdst, 2.0 + rand.float(f64) * 8.0, .symmetric),
            5 => dsp.window.gaussian(f32, wdst, 0.25 + rand.float(f64) * 0.5, .symmetric),
            6 => dsp.window.tukey(f32, wdst, rand.float(f64), .symmetric),
            7 => dsp.window.flatTop(f32, wdst, .symmetric),
            else => dsp.window.designLowpass(f32, wdst, 0.1 + rand.float(f64) * 0.3, .hann, 0.0),
        }
        for (wdst) |w| if (!isFiniteF32(w)) return error.WindowNonFinite;
    }

    // ---- (10) dsp.demod: FM, AGC, PLL, Costas, Gardner/MM/EarlyLate, LMS/NLMS
    if ((iter & 3) == 0) {
        var fmd = dsp.demod.FmDiscriminator(f32).init(1.0);
        var agc = dsp.demod.Agc(Cf32).init(0.05, 1.0, 50.0);
        var pll = dsp.demod.Pll(f32).init(0.05, 0.707, -1.0, 1.0);
        const orders = [_]dsp.demod.CostasOrder{ .bpsk, .qpsk, .psk8 };
        var costas = dsp.demod.CostasLoop(f32).init(orders[(iter >> 2) % 3], 0.05, 0.707, 0.5);
        const teds = [_]dsp.demod.TimingTedKind{ .gardner, .mueller_muller, .early_late };
        var timing = dsp.demod.TimingRecovery(f32).init(teds[(iter >> 2) % 3], 2.0, 0.05, 0.01, 0.1);
        var lms_w: [4]f32 = undefined;
        var lms_h: [8]f32 = undefined;
        const amode: dsp.demod.AdaptiveMode = if ((iter & 4) == 0) .lms else .nlms;
        var afir = dsp.demod.AdaptiveFir(f32).init(&lms_w, &lms_h, 0.02, amode);

        var d_in: [12]Cf32 = undefined;
        var t_out: [8]Cf32 = undefined;
        for (0..12) |i| {
            const z = Cf32.init(ws.f32_a[i], ws.f32_b[i]);
            d_in[i] = z;
            const fm_v = fmd.step(z);
            const agc_z = agc.step(z);
            _ = pll.step(z);
            _ = costas.step(z);
            const lms_r = afir.step(ws.f32_a[i], ws.f32_b[i]);
            if (!isFiniteF32(fm_v) or !isFiniteCf32(agc_z) or !isFiniteF32(lms_r.output)) {
                return error.DemodNonFinite;
            }
        }
        _ = timing.process(&t_out, &d_in);
        _ = dsp.demod.sliceQpsk(f32, d_in[0]);
        _ = dsp.demod.sliceQam16(f32, d_in[0]);
        var eq_ch: [4]Cf32 = undefined;
        var eq_out: [4]Cf32 = undefined;
        for (0..4) |i| eq_ch[i] = Cf32.init(1.0 + 0.1 * ws.f32_a[i], 0.1 * ws.f32_b[i]);
        dsp.demod.equalizeOneTap(f32, &eq_out, d_in[0..4], &eq_ch, 0.01);
        for (eq_out) |z| if (!isFiniteCf32(z)) return error.EqualizeNonFinite;
    }

    // ---- (11) dsp.bits: CRC parity vs std.hash.Crc32, Gray, bit transpose, Viterbi ACS, RS
    var bmsg: [18]u8 = undefined;
    rand.bytes(&bmsg);
    if (ws.crc32_rt.compute(&bmsg) != @as(u64, std.hash.Crc32.hash(&bmsg))) return error.Crc32Mismatch;

    var g_in: [8]u16 = undefined;
    var g_enc: [8]u16 = undefined;
    var g_dec: [8]u16 = undefined;
    for (&g_in) |*v| v.* = rand.int(u16);
    dsp.bits.grayEncode(u16, &g_enc, &g_in);
    dsp.bits.grayDecode(u16, &g_dec, &g_enc);
    if (!std.mem.eql(u16, &g_in, &g_dec)) return error.GrayRoundTripFailed;

    var bt_rows: [8]u8 = undefined;
    rand.bytes(&bt_rows);
    const bt_t = dsp.bits.transposeBits8x8(bt_rows);
    const bt_tt = dsp.bits.transposeBits8x8(bt_t);
    if (!std.mem.eql(u8, &bt_rows, &bt_tt)) return error.BitTransposeInvolutionFailed;

    var prev_pm: [16]u16 = undefined;
    var bm0: [16]u16 = undefined;
    var bm1: [16]u16 = undefined;
    var next_pm: [16]u16 = undefined;
    var vdec: [16]u8 = undefined;
    for (0..16) |s| {
        prev_pm[s] = rand.int(u16);
        bm0[s] = rand.int(u16);
        bm1[s] = rand.int(u16);
    }
    dsp.bits.viterbiAcsStep(u16, &next_pm, &vdec, &prev_pm, &bm0, &bm1);
    for (0..16) |s| {
        const p0 = s >> 1;
        const p1 = p0 | 8;
        const m0 = prev_pm[p0] +| bm0[s];
        const m1 = prev_pm[p1] +| bm1[s];
        const exp_pm = @min(m0, m1);
        const exp_d: u8 = if (m1 < m0) 1 else 0;
        if (next_pm[s] != exp_pm or vdec[s] != exp_d) return error.ViterbiAcsMismatch;
    }

    if ((iter & 15) == 0) {
        var cw: [24]u8 = undefined;
        dsp.bits.rsEncode(&ws.gf, &cw, &bmsg, &ws.rs_gen6);
        for (0..3) |_| {
            cw[rand.uintLessThan(usize, 24)] ^= 1 + rand.uintLessThan(u8, 255);
        }
        _ = try dsp.bits.rsDecodeInPlace(&ws.gf, &cw, 6, 0);
        if (!std.mem.eql(u8, &bmsg, cw[0..18])) return error.RsDecodeMismatch;
    }

    // ---- (12) dsp.resample: decimate/interp/rational/arbitrary/PFB ----------
    if ((iter & 15) == 0) {
        var rtaps = [6]f32{ 0.1, 0.2, 0.25, 0.25, 0.2, 0.1 };
        var rrev: [6]f32 = undefined;
        dsp.filter.FirFilter(f32, f32).reverseTaps(&rrev, &rtaps);
        var d_hist: [12]f32 = undefined;
        var decim = dsp.resample.IntegerDecimator(f32, f32).init(&rrev, &d_hist, 2);
        var d_out: [8]f32 = undefined;
        const ds = decim.process(&d_out, ws.f32_a[0..16]);
        if (ds.produced != 8) return error.DecimatorCountMismatch;

        var poly2: [6]f32 = undefined;
        dsp.resample.IntegerInterpolator(f32, f32).buildPolyphaseTaps(&poly2, &rtaps, 2);
        var i_hist: [6]f32 = undefined;
        var interp = dsp.resample.IntegerInterpolator(f32, f32).init(&poly2, 2, &i_hist);
        var i_out: [16]f32 = undefined;
        const isc = interp.process(&i_out, &d_out);
        if (isc.produced != 16) return error.InterpolatorCountMismatch;

        var poly3: [6]f32 = undefined;
        dsp.resample.RationalResampler(f32, f32).buildPolyphaseTaps(&poly3, &rtaps, 3);
        var rr_hist: [4]f32 = undefined;
        var rres = dsp.resample.RationalResampler(f32, f32).init(&poly3, 3, 2, &rr_hist);
        var rr_out: [16]f32 = undefined;
        _ = rres.process(&rr_out, ws.f32_a[0..12]);

        var ares = dsp.resample.ArbitraryResampler(f32).init(0.5 + rand.float(f64) * 1.5);
        var ar_out: [24]f32 = undefined;
        const asc = ares.process(&ar_out, ws.f32_a[0..12]);
        for (ar_out[0..asc.produced]) |v| if (!isFiniteF32(v)) return error.ResamplerNonFinite;

        var proto32: [32]f32 = undefined;
        dsp.window.designLowpass(f32, &proto32, 0.12, .hann, 0.0);
        var btaps32: [32]f32 = undefined;
        dsp.resample.PfbChannelizer(f32).buildBranchTaps(&btaps32, &proto32, 8);
        var pfb_hist: [64]Cf32 = undefined;
        var pfb_pos: [8]usize = undefined;
        var pfb_in: [8]Cf32 = undefined;
        var pfb = dsp.resample.PfbChannelizer(f32).init(8, 4, &btaps32, &pfb_hist, &pfb_pos, &pfb_in, &ws.fft_f32_plans[idx_fft_8]);
        var pfb_src: [16]Cf32 = undefined;
        for (0..16) |i| pfb_src[i] = Cf32.init(ws.f32_a[i], ws.f32_b[i]);
        var pfb_dst: [16]Cf32 = undefined;
        const psc = pfb.processStream(&pfb_dst, &pfb_src, &ws.cf32_scr);
        if (psc.produced != 2) return error.PfbFrameCountMismatch;
        for (pfb_dst) |z| if (!isFiniteCf32(z)) return error.PfbNonFinite;
    }

    // ---- (13) dsp.linalg: 2/4/8 matmul, outerProduct, invert, Cholesky, QR, SVD, Hermitian eigen
    if ((iter & 31) == 0) {
        // 2x2 & 8x8 matmulFixed smoke + 4x4 matmulFixed parity
        var m2a: [4]f64 = undefined;
        var m2b: [4]f64 = undefined;
        for (0..4) |i| {
            m2a[i] = randF64(rand, 2.0);
            m2b[i] = randF64(rand, 2.0);
        }
        const m2c = dsp.linalg.matmulFixed(f64, 2, &m2a, &m2b);
        if (!std.math.isFinite(m2c[0])) return error.Matmul2NonFinite;

        var raw4: [16]f64 = undefined;
        var raw4t: [16]f64 = undefined;
        var spd4: [16]f64 = undefined;
        for (&raw4) |*v| v.* = randF64(rand, 1.5);
        dsp.linalg.hermitianTranspose(f64, &raw4t, &raw4, 4, 4);
        dsp.linalg.matmul(f64, &spd4, &raw4, &raw4t, 4, 4, 4);
        for (0..4) |i| spd4[i * 4 + i] += 4.0;

        // outerProduct with typed OuterProductMode enum (.hermitian & .unconjugated)
        var ou: [4]Cf64 = undefined;
        var ov: [4]Cf64 = undefined;
        var o_herm: [16]Cf64 = undefined;
        var o_unc: [16]Cf64 = undefined;
        for (0..4) |i| {
            ou[i] = Cf64.init(randF64(rand, 2.0), randF64(rand, 2.0));
            ov[i] = Cf64.init(randF64(rand, 2.0), randF64(rand, 2.0));
        }
        dsp.linalg.outerProduct(Cf64, &o_herm, &ou, &ov, .hermitian);
        dsp.linalg.outerProduct(Cf64, &o_unc, &ou, &ov, .unconjugated);
        for (0..4) |r| {
            for (0..4) |col| {
                const eh = ou[r].mulConj(ov[col]);
                const eu = ou[r].mul(ov[col]);
                if (@abs(o_herm[r * 4 + col].re - eh.re) > 1e-12 or @abs(o_unc[r * 4 + col].im - eu.im) > 1e-12) {
                    return error.OuterProductMismatch;
                }
            }
        }

        // invert identity A * A^-1 == I
        var inv4: [16]f64 = undefined;
        var work4: [16]f64 = undefined;
        try dsp.linalg.invert(f64, &inv4, &spd4, 4, &work4);
        const id4 = dsp.linalg.matmulFixed(f64, 4, &spd4, &inv4);
        for (0..4) |r| {
            for (0..4) |col| {
                const exp: f64 = if (r == col) 1.0 else 0.0;
                if (@abs(id4[r * 4 + col] - exp) > 1e-8) return error.InvertIdentityFailed;
            }
        }

        // Cholesky L * L^T == A and choleskySolve A * x == b
        var chol_l: [16]f64 = undefined;
        var chol_lt: [16]f64 = undefined;
        try dsp.linalg.cholesky(f64, &chol_l, &spd4, 4);
        dsp.linalg.hermitianTranspose(f64, &chol_lt, &chol_l, 4, 4);
        const rec_chol = dsp.linalg.matmulFixed(f64, 4, &chol_l, &chol_lt);
        for (0..16) |i| {
            if (@abs(rec_chol[i] - spd4[i]) > 1e-8) return error.CholeskyReconstructionFailed;
        }
        var rhs4 = [4]f64{ randF64(rand, 2.0), randF64(rand, 2.0), randF64(rand, 2.0), randF64(rand, 2.0) };
        var sol4: [4]f64 = undefined;
        dsp.linalg.choleskySolve(f64, &sol4, &chol_l, &rhs4, 4);
        const chk_rhs = dsp.linalg.matvecFixed(f64, 4, &spd4, &sol4);
        for (0..4) |i| {
            if (@abs(chk_rhs[i] - rhs4[i]) > 1e-7) return error.CholeskySolveFailed;
        }

        // Hermitian Eigen: descending eigenvalues & V * diag(ev) * V^T == A
        var ev4: [4]f64 = undefined;
        var vec4: [16]f64 = undefined;
        try dsp.linalg.hermitianEigen(f64, &ev4, &vec4, &spd4, 4, &work4, 80);
        for (0..3) |i| {
            if (ev4[i] < ev4[i + 1] - 1e-9) return error.EigenOrderFailed;
        }
        var v_scaled: [16]f64 = undefined;
        var v_t: [16]f64 = undefined;
        for (0..4) |r| {
            for (0..4) |col| v_scaled[r * 4 + col] = vec4[r * 4 + col] * ev4[col];
        }
        dsp.linalg.hermitianTranspose(f64, &v_t, &vec4, 4, 4);
        const rec_eig = dsp.linalg.matmulFixed(f64, 4, &v_scaled, &v_t);
        for (0..16) |i| {
            if (@abs(rec_eig[i] - spd4[i]) > 1e-6) return error.EigenReconstructionFailed;
        }

        // Strictly diagonally dominant non-symmetric 4x4 for QR and SVD
        var nonsym4: [16]f64 = undefined;
        for (&nonsym4) |*v| v.* = randF64(rand, 0.5);
        for (0..4) |i| nonsym4[i * 4 + i] += 3.0;

        var q4: [16]f64 = undefined;
        var r4: [16]f64 = undefined;
        try dsp.linalg.qrDecompose(f64, &q4, &r4, &nonsym4, 4, 4);
        const rec_qr = dsp.linalg.matmulFixed(f64, 4, &q4, &r4);
        for (0..16) |i| {
            if (@abs(rec_qr[i] - nonsym4[i]) > 1e-8) return error.QrReconstructionFailed;
        }

        var su4: [16]f64 = undefined;
        var s4: [4]f64 = undefined;
        var sv4: [16]f64 = undefined;
        try dsp.linalg.svd(f64, &su4, &s4, &sv4, &nonsym4, 4, 4, 80);
        for (0..3) |i| {
            if (s4[i] < s4[i + 1] - 1e-9) return error.SvdOrderFailed;
        }
        var u_scaled: [16]f64 = undefined;
        var sv4_t: [16]f64 = undefined;
        for (0..4) |r| {
            for (0..4) |col| u_scaled[r * 4 + col] = su4[r * 4 + col] * s4[col];
        }
        dsp.linalg.hermitianTranspose(f64, &sv4_t, &sv4, 4, 4);
        const rec_svd = dsp.linalg.matmulFixed(f64, 4, &u_scaled, &sv4_t);
        for (0..16) |i| {
            if (@abs(rec_svd[i] - nonsym4[i]) > 1e-6) return error.SvdReconstructionFailed;
        }

        // 8x8 matmulFixed sanity check (every 128th iter)
        if ((iter & 127) == 0) {
            var m8a: [64]f64 = undefined;
            var m8b: [64]f64 = undefined;
            for (0..64) |i| {
                m8a[i] = randF64(rand, 1.0);
                m8b[i] = randF64(rand, 1.0);
            }
            const m8c = dsp.linalg.matmulFixed(f64, 8, &m8a, &m8b);
            if (!std.math.isFinite(m8c[0]) or !std.math.isFinite(m8c[63])) return error.Matmul8NonFinite;
        }
    }

    // ---- (14) dsp.advanced: Goertzel, DWT/IDWT (haar/db2/db4/sym4), cepstrum, SlidingDft, ZoomFFT
    if ((iter & 15) == 0) {
        var gx_r: [16]f64 = undefined;
        var gx_c: [16]Cf64 = undefined;
        var gdft: [16]Cf64 = undefined;
        for (0..16) |i| {
            gx_r[i] = randF64(rand, 3.0);
            gx_c[i] = Cf64.init(gx_r[i], 0.0);
        }
        dsp.fft.dftReference(f64, &gdft, &gx_c, .forward);
        const k_bin = rand.uintLessThan(usize, 16);
        const nf: f64 = @as(f64, @floatFromInt(k_bin)) / 16.0;
        const gr = dsp.advanced.goertzelReal(f64, &gx_r, nf);
        const gc = dsp.advanced.goertzelComplex(f64, &gx_c, nf);
        if (@abs(gr.mag() - gdft[k_bin].mag()) > 1e-8 or
            @abs(gr.re - gdft[k_bin].re) > 1e-8 or
            @abs(gr.im - gdft[k_bin].im) > 1e-8)
        {
            return error.GoertzelRealMismatch;
        }
        if (@abs(gc.re - gdft[k_bin].re) > 1e-8 or @abs(gc.im - gdft[k_bin].im) > 1e-8) return error.GoertzelComplexMismatch;

        var wv: [32]f64 = undefined;
        var wv0: [32]f64 = undefined;
        var wscr: [32]f64 = undefined;
        for (0..32) |i| {
            wv[i] = randF64(rand, 5.0);
            wv0[i] = wv[i];
        }
        const fams = [_]dsp.advanced.WaveletFamily{ .haar, .db2, .db4, .sym4 };
        const fam = fams[(iter >> 4) % fams.len];
        dsp.advanced.dwtMultilevel(f64, &wv, 2, fam, &wscr);
        dsp.advanced.idwtMultilevel(f64, &wv, 2, fam, &wscr);
        for (0..32) |i| {
            if (@abs(wv[i] - wv0[i]) > 1e-8) return error.WaveletRoundTripFailed;
        }
    }

    if ((iter & 63) == 0) {
        const csrc = ws.f32_a[0..32];
        for (0..32) |i| csrc[i] = randF32(rand, 2.0);
        var cep_r: [32]f32 = undefined;
        var cep_p: [32]f32 = undefined;
        var cep_c: [32]f32 = undefined;
        dsp.advanced.realCepstrum(f32, &ws.fft_f32_plans[idx_fft_32], &cep_r, csrc, 1e-6, &ws.cf32_scr);
        dsp.advanced.powerCepstrum(f32, &ws.fft_f32_plans[idx_fft_32], &cep_p, csrc, 1e-12, &ws.cf32_scr);
        dsp.advanced.complexCepstrum(f32, &ws.fft_f32_plans[idx_fft_32], &cep_c, csrc, 1e-6, &ws.cf32_scr);
        for (0..32) |i| {
            if (!isFiniteF32(cep_r[i]) or !isFiniteF32(cep_p[i]) or !isFiniteF32(cep_c[i])) return error.CepstrumNonFinite;
        }

        const zsig = ws.cf32_a[0..32];
        for (0..32) |i| zsig[i] = Cf32.init(csrc[i], randF32(rand, 2.0));
        var zout: [16]Cf32 = undefined;
        dsp.advanced.zoomFft(f32, &ws.fft_f32_plans[idx_fft_64], &zout, zsig, -0.25, 0.25, &ws.cf32_scr);
        for (zout) |z| if (!isFiniteCf32(z)) return error.ZoomFftNonFinite;

        var sring: [16]Cf64 = undefined;
        const tracked_bins = [_]usize{ 0, 3 };
        var sbins: [2]Cf64 = undefined;
        var sdft = dsp.advanced.SlidingDft(f64).init(&sring, &tracked_bins, &sbins, 0.999);
        for (0..16) |i| sdft.step(Cf64.init(@as(f64, zsig[i].re), @as(f64, zsig[i].im)));
        for (sbins) |z| if (!std.math.isFinite(z.re) or !std.math.isFinite(z.im)) return error.SlidingDftNonFinite;
    }

    // ---- (15) dsp.convert: interleaved<->planar, 12-bit packed IQ, NaN/Inf sat, swap/transpose
    var ic_in: [12]Cf32 = undefined;
    var ic_rt: [12]Cf32 = undefined;
    var pl_re: [12]f32 = undefined;
    var pl_im: [12]f32 = undefined;
    for (0..12) |i| ic_in[i] = Cf32.init(ws.f32_a[i], ws.f32_b[i]);
    dsp.convert.interleavedToPlanar(f32, .{ .re = &pl_re, .im = &pl_im }, &ic_in);
    dsp.convert.planarToInterleaved(f32, &ic_rt, .{ .re = &pl_re, .im = &pl_im });
    for (0..12) |i| {
        if (ic_rt[i].re != ic_in[i].re or ic_rt[i].im != ic_in[i].im) return error.PlanarRoundTripFailed;
    }
    dsp.convert.swapIqInPlace(f32, &ic_rt);
    dsp.convert.swapIqInPlace(f32, &ic_rt);
    for (0..12) |i| {
        if (ic_rt[i].re != ic_in[i].re or ic_rt[i].im != ic_in[i].im) return error.SwapIqInvolutionFailed;
    }

    var iq12_in: [8]dsp.Ci16 = undefined;
    var iq12_rt: [8]dsp.Ci16 = undefined;
    var packed12: [24]u8 = undefined;
    for (&iq12_in) |*v| {
        v.* = dsp.Ci16.init(rand.intRangeAtMost(i16, -2048, 2047), rand.intRangeAtMost(i16, -2048, 2047));
    }
    const n_pbytes = dsp.convert.pack12BitIqLe(&packed12, &iq12_in);
    const n_up = dsp.convert.unpack12BitIqLeI16(&iq12_rt, packed12[0..n_pbytes]);
    if (n_up != 8) return error.Unpack12CountMismatch;
    for (0..8) |i| {
        if (iq12_rt[i].re != iq12_in[i].re or iq12_rt[i].im != iq12_in[i].im) return error.Pack12RoundTripFailed;
    }

    var sat_in = [4]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), randF32(rand, 50000.0) };
    var sat_i16: [4]i16 = undefined;
    var sat_q15: [4]dsp.Q15 = undefined;
    dsp.convert.floatToIntSat(f32, i16, &sat_i16, &sat_in, 1.0);
    dsp.convert.floatToQ15(f32, &sat_q15, &sat_in);
    if (sat_i16[0] != 0 or sat_i16[1] != std.math.maxInt(i16) or sat_i16[2] != std.math.minInt(i16)) {
        return error.FloatToIntSatExtremeFailed;
    }
    if (sat_q15[0].raw != 0) return error.FloatToQ15NanFailed;

    var tr_a: [16]u32 = undefined;
    var tr_b: [16]u32 = undefined;
    var tr_c: [16]u32 = undefined;
    for (&tr_a) |*v| v.* = rand.int(u32);
    dsp.convert.transposeMatrix(u32, &tr_b, &tr_a, 4, 4);
    dsp.convert.transposeMatrix(u32, &tr_c, &tr_b, 4, 4);
    if (!std.mem.eql(u32, &tr_a, &tr_c)) return error.TransposeInvolutionFailed;

    // ---- (16) ALL 10 dsp.fused SDR kernels ----------------------------------
    // 16.1 iqConvert (rotating all 4 packing formats)
    var raw_iq: [48]u8 = undefined;
    const raw_len = rand.uintAtMost(usize, raw_iq.len);
    rand.bytes(raw_iq[0..raw_len]);
    var iq_conv_out: [24]Cf32 = undefined;
    const iq_fmts = [_]dsp.fused.IqFormat{ .u8_interleaved, .i8_interleaved, .i16_le_interleaved, .packed_12bit_le };
    var dc_st = dsp.convert.DcConvertState(f32).init(0.05);
    const n_iq = dsp.fused.iqConvert(f32, &iq_conv_out, raw_iq[0..raw_len], iq_fmts[iter % iq_fmts.len], 1.0, &dc_st);
    for (iq_conv_out[0..n_iq]) |z| if (!isFiniteCf32(z)) return error.FusedIqConvertNonFinite;

    // 16.2 powerStats, 16.3 correlateNormalizedSingle, 16.4 fmDiscriminator, 16.5 thresholdRuns
    const c16 = ws.cf32_a[0..16];
    const r16 = ws.cf32_b[0..16];
    for (0..16) |i| {
        c16[i] = Cf32.init(ws.f32_a[i], ws.f32_b[i]);
        r16[i] = Cf32.init(ws.f32_b[i], ws.f32_c[i]);
    }
    const pstat = dsp.fused.powerStats(f32, c16);
    if (pstat.argmax >= 16 or pstat.total_power < 0.0 or pstat.max_power < 0.0) return error.PowerStatsInvalid;

    const nc = dsp.fused.correlateNormalizedSingle(f32, c16, r16, 1e-12);
    if (!isFiniteF32(nc.magnitude) or nc.magnitude > 1.005) return error.FusedNormCorrBoundExceeded;

    var fm_out: [16]f32 = undefined;
    var prev_fm = Cf32.one();
    dsp.fused.fmDiscriminator(f32, &fm_out, c16, &prev_fm, 1.0, if ((iter & 1) == 0) .exact else .fast);
    for (fm_out) |v| if (!isFiniteF32(v)) return error.FusedFmNonFinite;

    var fruns: [8]dsp.spectral.ThresholdRun(f32) = undefined;
    var fmask: [16]bool = undefined;
    const tr = dsp.fused.thresholdRuns(f32, &fruns, &fmask, &fm_out, 0.2);
    if (tr.run_count > fruns.len or tr.mask_count > 16) return error.FusedThresholdRunsInvalid;

    // 16.6-16.10 spectrum, dechirpFftPeak, MixDecimate, ResampleMix, channelize (every 8th iter -> 125,000x)
    if ((iter & 7) == 0) {
        const plan32 = &ws.fft_f32_plans[idx_fft_32];
        const c32 = ws.cf32_a[0..32];
        const ref32 = ws.cf32_b[0..32];
        var db32: [32]f32 = undefined;
        for (0..32) |i| {
            c32[i] = Cf32.init(randF32(rand, 2.0), randF32(rand, 2.0));
            ref32[i] = Cf32.cis(randF32(rand, 3.14));
        }
        const order: dsp.fused.SpectrumOrder = if ((iter & 8) == 0) .centered else .standard;
        dsp.fused.spectrum(f32, plan32, &db32, c32, null, 1.0 / 1024.0, 1e-12, order, .fast, &ws.cf32_scr);
        for (db32) |v| if (!isFiniteF32(v)) return error.FusedSpectrumNonFinite;

        const dp = dsp.fused.dechirpFftPeak(f32, plan32, c32, ref32, &ws.cf32_scr);
        if (dp.peak_bin >= 32 or @abs(dp.sub_bin_delta) > 0.5001) return error.DechirpInvalidPeak;

        // MixDecimate
        var md_hist: [10]Cf32 = undefined;
        var md = dsp.fused.MixDecimate(f32).init(1200.0, 48000.0, &rev_t, &md_hist, 2);
        var md_out: [8]Cf32 = undefined;
        const md_sc = dsp.fused.mixDecimate(f32, &md, &md_out, c32[0..16]);
        if (md_sc.produced != 8) return error.FusedMixDecimateCountMismatch;
        for (md_out) |z| if (!isFiniteCf32(z)) return error.FusedMixDecimateNonFinite;

        // ResampleMix
        var rmix = dsp.fused.ResampleMix(f32).init(0.6 + rand.float(f64) * 1.1, randF64(rand, 5000.0), 48000.0);
        var rm_out: [24]Cf32 = undefined;
        const rm_sc = rmix.process(&rm_out, c32[0..16]);
        for (rm_out[0..rm_sc.produced]) |z| if (!isFiniteCf32(z)) return error.FusedResampleMixNonFinite;

        // channelize (8-channel PFB selecting 3 channels over 3 frames)
        var ch_proto: [32]f32 = undefined;
        for (0..32) |i| ch_proto[i] = 1.0 / 32.0;
        var ch_btaps: [32]f32 = undefined;
        dsp.resample.PfbChannelizer(f32).buildBranchTaps(&ch_btaps, &ch_proto, 8);
        var ch_hist: [64]Cf32 = undefined;
        var ch_pos: [8]usize = undefined;
        var ch_in: [8]Cf32 = undefined;
        var ch_pfb = dsp.resample.PfbChannelizer(f32).init(8, 4, &ch_btaps, &ch_hist, &ch_pos, &ch_in, &ws.fft_f32_plans[idx_fft_8]);
        const sel = [_]usize{ 0, 3, 7 };
        var ch_out: [9]Cf32 = undefined;
        const ch_sc = dsp.fused.channelize(f32, &ch_pfb, &ch_out, c32[0..24], &sel, &ws.cf32_scr);
        if (ch_sc.consumed != 24 or ch_sc.produced != 3) return error.FusedChannelizeCountMismatch;
        for (ch_out) |z| if (!isFiniteCf32(z)) return error.FusedChannelizeNonFinite;
    }
}

// =============================================================================
// 3. Full C ABI Surface (`exact_*` & `exact_dsp_*`) + Defensive Null/Enum Fuzzing
// =============================================================================

fn fuzzCApiIter(ws: *WorkerState, rand: std.Random, iter: usize) !void {
    // 1. Cached-plan C ABI FFT round-trip
    const plan_idx = rand.uintLessThan(usize, cached_fft_lens.len);
    const n = cached_fft_lens[plan_idx];
    const plan = ws.c_fft_plans[plan_idx];
    const orig = ws.c_cf32_orig[0..n];
    const buf = ws.c_cf32_buf[0..n];
    for (0..n) |i| {
        orig[i] = .{ .re = randF32(rand, 3.0), .im = randF32(rand, 3.0) };
        buf[i] = orig[i];
    }
    const need = c_api.exact_dsp_fft_plan_f32_scratch_len(n);
    if (c_api.exact_dsp_fft_f32_forward(plan, buf.ptr, buf.ptr, &ws.c_cf32_scr, need) != .ok) return error.CApiFftFwdFailed;
    if (c_api.exact_dsp_fft_f32_inverse(plan, buf.ptr, buf.ptr, &ws.c_cf32_scr, need) != .ok) return error.CApiFftInvFailed;
    for (0..n) |i| {
        if (@abs(buf[i].re - orig[i].re) > 5e-3 or @abs(buf[i].im - orig[i].im) > 5e-3) return error.CApiFftRoundTripFailed;
    }

    // 2. DSP vector, complex, stats, percentiles, threshold runs, FM, IQ convert, windows
    var fa: [16]f32 = undefined;
    var fb: [16]f32 = undefined;
    var fc: [16]f32 = undefined;
    var fd: [16]f32 = undefined;
    for (0..16) |i| {
        fa[i] = randF32(rand, 3.0);
        fb[i] = randF32(rand, 3.0);
        fc[i] = randF32(rand, 3.0);
    }
    if (c_api.exact_dsp_vec_add_f32(&fd, &fa, &fb, 16) != .ok) return error.CApiVecAddFailed;
    if (c_api.exact_dsp_vec_fma_f32(&fd, &fa, &fb, &fc, 16) != .ok) return error.CApiVecFmaFailed;

    const clen = @min(n, 16);
    if (c_api.exact_dsp_complex_mul_f32(buf.ptr, orig.ptr, orig.ptr, clen) != .ok) return error.CApiComplexMulFailed;
    if (c_api.exact_dsp_complex_mul_conj_f32(buf.ptr, orig.ptr, orig.ptr, clen) != .ok) return error.CApiComplexMulConjFailed;
    if (c_api.exact_dsp_complex_mag_sq_f32(&fd, orig.ptr, clen) != .ok) return error.CApiMagSqFailed;

    var stats: c_api.ExactPowerStatsF32 = undefined;
    if (c_api.exact_dsp_power_stats_f32(orig.ptr, n, &stats) != .ok) return error.CApiPowerStatsFailed;
    if (stats.argmax >= n) return error.CApiArgmaxOob;

    var ncorr: c_api.ExactNormCorrF32 = undefined;
    if (c_api.exact_dsp_correlate_normalized_f32(orig.ptr, buf.ptr, clen, 1e-12, &ncorr) != .ok) return error.CApiNormCorrFailed;
    if (ncorr.magnitude > 1.005) return error.CApiNormCorrOob;

    var prev_c = c_api.ExactComplexF32{ .re = 1.0, .im = 0.0 };
    const rand_acc: c_api.ExactDspAccuracy = @fromBackingInt(@intCast(rand.int(i32)));
    if (c_api.exact_dsp_fm_discriminator_f32(&fd, orig.ptr, clen, &prev_c, 1.0, rand_acc) != .ok) return error.CApiFmDiscFailed;

    var plo: f32 = 0;
    var phi: f32 = 0;
    if (c_api.exact_dsp_percentiles_two_f32(&fa, 16, 0.2, 0.8, &fc, &plo, &phi) != .ok) return error.CApiPercentilesFailed;
    if (plo > phi + 1e-5) return error.CApiPercentilesOrder;

    var truns: [8]c_api.ExactThresholdRunF32 = undefined;
    var tr_cnt: usize = 0;
    if (c_api.exact_dsp_threshold_runs_f32(&truns, truns.len, &fa, 16, 0.5, &tr_cnt) != .ok) return error.CApiThresholdRunsFailed;
    if (tr_cnt > truns.len) return error.CApiThresholdCountOob;

    var raw_iq: [24]u8 = undefined;
    rand.bytes(&raw_iq);
    var iq_dst: [12]c_api.ExactComplexF32 = undefined;
    var iq_written: usize = 0;
    const valid_fmt: c_api.ExactIqFormat = @fromBackingInt(@intCast(@as(c_int, @intCast(iter & 3))));
    if (c_api.exact_dsp_iq_convert_f32(&iq_dst, iq_dst.len, &raw_iq, raw_iq.len, valid_fmt, 1.0, &iq_written) != .ok) {
        return error.CApiIqConvertValidFailed;
    }
    // Arbitrary invalid enum integer for ExactIqFormat must never panic or UB
    const bad_fmt: c_api.ExactIqFormat = @fromBackingInt(@intCast(rand.int(i32)));
    _ = c_api.exact_dsp_iq_convert_f32(&iq_dst, iq_dst.len, &raw_iq, raw_iq.len, bad_fmt, 1.0, &iq_written);

    if ((iter & 7) == 0) {
        if (c_api.exact_dsp_window_hann_f32(&fd, 16, @intCast(iter & 1)) != .ok) return error.CApiHannFailed;
        if (c_api.exact_dsp_window_kaiser_f32(&fd, 16, 5.0, @intCast(iter & 1)) != .ok) return error.CApiKaiserFailed;
        if (c_api.exact_dsp_bessel_i0(randF64(rand, 8.0)) < 1.0) return error.CApiBesselInvalid;
    }

    // 3. Exact math C ABI: Crandall-50, Garner CRT, Gauss 2D, MinimalEllipse2D, UndoGroupoidF2, BFuse8 blob
    const pidx = rand.uintLessThan(usize, c_api.exact_crandall50_num_primes());
    const p = c_api.exact_crandall50_prime(pidx);
    const c = c_api.exact_crandall50_c(pidx);
    var ca: [8]u64 = undefined;
    var cb: [8]u64 = undefined;
    var cd: [8]u64 = undefined;
    for (0..8) |i| {
        ca[i] = rand.int(u64) % p;
        cb[i] = rand.int(u64) % p;
    }
    if (c_api.exact_mul_mod_crandall50_batch(c, p, &cd, &ca, &cb, 8) != .ok) return error.CApiCrandallMulFailed;
    if (c_api.exact_add_mod50_batch(p, &cd, &ca, &cb, 8) != .ok) return error.CApiCrandallAddFailed;
    if (c_api.exact_sub_mod50_batch(p, &cd, &ca, &cb, 8) != .ok) return error.CApiCrandallSubFailed;
    if (c_api.exact_fwht_inplace_mod50(3, &ca, c) != .ok) return error.CApiFwhtFailed;

    const sv = rand.int(i64);
    var res24: [24]u64 = undefined;
    var back_sv: i64 = 0;
    if (c_api.exact_garner_crt24_decompose_i64(ws.c_crt, sv, &res24) != .ok) return error.CApiCrtDecompFailed;
    if (c_api.exact_garner_crt24_reconstruct_i64(ws.c_crt, &res24, &back_sv) != .ok) return error.CApiCrtReconFailed;
    if (back_sv != sv) return error.CApiCrtMismatch;

    var gv0 = [2]i64{ rand.intRangeAtMost(i64, -5000, 5000), rand.intRangeAtMost(i64, -5000, 5000) };
    var gv1 = [2]i64{ rand.intRangeAtMost(i64, -5000, 5000), rand.intRangeAtMost(i64, -5000, 5000) };
    if (c_api.exact_gauss_reduce_2d_i64(&gv0[0], &gv1[0]) != .ok) return error.CApiGauss2dFailed;

    var cell: c_api.ExactMinimalEllipse2D = undefined;
    if (c_api.exact_minimal_ellipse2d_init(2, 1, 0, 3, 1.0, 0.0, 1.0, 100.0, 32, 32, &cell) != .ok) {
        return error.CApiEllipseInitFailed;
    }
    if (c_api.exact_minimal_ellipse2d_contains(&cell, 0, 0) != 1) return error.CApiEllipseOriginFailed;
    const crr = c_api.exact_minimal_ellipse2d_row_range(&cell, 0, 16, 32);
    if (crr.lo > crr.hi or crr.hi > 32) return error.CApiEllipseRangeInvalid;

    var lvl: usize = 0;
    if (c_api.exact_undo_groupoid_f2_push_level(ws.c_groupoid, &lvl) != .ok) return error.CApiGroupoidPushFailed;
    for (0..4) |_| {
        const u: u32 = @intCast(rand.uintLessThan(usize, 12));
        const v: u32 = @intCast(rand.uintLessThan(usize, 12));
        _ = c_api.exact_undo_groupoid_f2_add_xor2(ws.c_groupoid, u, v, rand.int(u8), rand.int(u32));
    }
    _ = c_api.exact_undo_groupoid_f2_pin(ws.c_groupoid, @intCast(rand.uintLessThan(usize, 12)), rand.int(u8), 1);
    var cfind: c_api.ExactFindResult = undefined;
    if (c_api.exact_undo_groupoid_f2_find(ws.c_groupoid, 0, &cfind) != .ok) return error.CApiGroupoidFindFailed;
    if (c_api.exact_undo_groupoid_f2_pop_level(ws.c_groupoid) != .ok) return error.CApiGroupoidPopFailed;
    if (c_api.exact_undo_groupoid_f2_resolve(ws.c_groupoid, 0) != -1) return error.CApiGroupoidRollbackFailed;

    _ = c_api.exact_bfuse8_contains_bytes(&raw_iq, raw_iq.len, rand.int(u64));

    // 4. Defensive invalid enums & null-pointer checks
    const bad_isa: c_api.ExactCpuIsa = @fromBackingInt(@intCast(rand.int(i32)));
    if (std.mem.span(c_api.exact_isa_name(bad_isa)).len == 0) return error.CApiIsaNameEmpty;
    if (c_api.exact_detect_cpu_features(null) != .invalid_arg) return error.CApiNullNotRejected;
    if (c_api.exact_dsp_vec_add_f32(null, null, null, 4) != .invalid_arg) return error.CApiNullNotRejected;
    if (c_api.exact_dsp_power_stats_f32(null, 4, null) != .invalid_arg) return error.CApiNullNotRejected;
    if (c_api.exact_dsp_fft_f32_forward(null, null, null, null, 0) != .invalid_arg) return error.CApiNullNotRejected;
    if (c_api.exact_bfuse8_contains(null, 0) != 0) return error.CApiNullBfuseNotZero;
    if (c_api.exact_undo_groupoid_f2_resolve(null, 0) != -1) return error.CApiNullGroupoidNotNeg;

    // 5. C ABI fused spectrum & dechirp (every 16th iter -> 62,500x)
    if ((iter & 15) == 0) {
        const p32 = ws.c_fft_plans[idx_fft_32];
        var sig32: [32]c_api.ExactComplexF32 = undefined;
        var ref32: [32]c_api.ExactComplexF32 = undefined;
        var db32: [32]f32 = undefined;
        for (0..32) |i| {
            sig32[i] = .{ .re = randF32(rand, 2.0), .im = randF32(rand, 2.0) };
            ref32[i] = .{ .re = 1.0, .im = 0.0 };
        }
        const sp_need = 32 + c_api.exact_dsp_fft_plan_f32_scratch_len(32);
        if (c_api.exact_dsp_spectrum_f32(p32, &db32, &sig32, null, 1.0 / 1024.0, 1e-12, 1, .fast, &ws.c_cf32_scr, sp_need) != .ok) {
            return error.CApiSpectrumFailed;
        }
        var dpk: c_api.ExactDechirpPeakF32 = undefined;
        if (c_api.exact_dsp_dechirp_fft_peak_f32(p32, &sig32, &ref32, &ws.c_cf32_scr, sp_need, &dpk) != .ok) {
            return error.CApiDechirpFailed;
        }
        if (dpk.peak_bin >= 32) return error.CApiDechirpPeakOob;
    }

    // 6. Dynamic C ABI plan init/free, LLL, and BFuse8 build/free (every 256th iter -> ~3,906x)
    if ((iter & 255) == 0) {
        if (c_api.exact_dsp_fft_plan_f32_new(0) != null) return error.CApiZeroPlanNotNull;
        const dn = 1 + rand.uintLessThan(usize, 48);
        const dplan = c_api.exact_dsp_fft_plan_f32_new(dn) orelse return error.CApiDynamicPlanNull;
        defer c_api.exact_dsp_fft_plan_f32_free(dplan);
        const dneed = c_api.exact_dsp_fft_plan_f32_scratch_len(dn);
        if (c_api.exact_dsp_fft_f32_forward(dplan, buf.ptr, orig.ptr, &ws.c_cf32_scr, dneed) != .ok) return error.CApiDynFftFwdFailed;
        if (c_api.exact_dsp_fft_f32_inverse(dplan, buf.ptr, buf.ptr, &ws.c_cf32_scr, dneed) != .ok) return error.CApiDynFftInvFailed;

        var cbasis = [9]i64{ 1, 3, -2, 0, 1, 4, 0, 0, 1 };
        if (c_api.exact_lll_reduce_gram_i64_f64(3, &cbasis, null, 0.99, 200) != .ok) return error.CApiLllFailed;

        var bkeys: [20]u64 = undefined;
        const bk0 = rand.int(u64);
        for (0..bkeys.len) |i| bkeys[i] = c_api.exact_splitmix64(bk0 +% @as(u64, @intCast(i)));
        var bfilt: ?*c_api.ExactBfuse8 = null;
        if (c_api.exact_bfuse8_build(&bkeys, bkeys.len, &bfilt) != .ok) return error.CApiBfuseBuildFailed;
        defer c_api.exact_bfuse8_free(bfilt);
        for (bkeys) |k| {
            if (c_api.exact_bfuse8_contains(bfilt, k) != 1) return error.CApiBfuseMissingKey;
        }
    }
}

// =============================================================================
// Multi-Threaded Worker Execution
// =============================================================================

const WorkerResult = struct {
    failed: bool = false,
    stage: []const u8 = "",
    worker: usize = 0,
    worker_seed: u64 = 0,
    iter: usize = 0,
    err_name: []const u8 = "",
};

const WorkerConfig = struct {
    alloc: std.mem.Allocator,
    worker_id: usize,
    base_seed: u64,
    start_iter: usize,
    end_iter: usize,
    filter_mod: ModuleFilter,
    any_failed: *std.atomic.Value(bool),
    result: *WorkerResult,
};

fn runWorker(cfg: WorkerConfig) void {
    const worker_seed = deriveWorkerSeed(cfg.base_seed, cfg.worker_id);
    const ws = WorkerState.create(cfg.alloc) catch |err| {
        cfg.result.* = .{
            .failed = true,
            .stage = "init",
            .worker = cfg.worker_id,
            .worker_seed = worker_seed,
            .iter = cfg.start_iter,
            .err_name = @errorName(err),
        };
        cfg.any_failed.store(true, .release);
        return;
    };
    defer ws.destroy(cfg.alloc);

    var prng = std.Random.DefaultPrng.init(worker_seed);
    const rand = prng.random();

    var iter = cfg.start_iter;
    while (iter < cfg.end_iter) : (iter += 1) {
        if ((iter & 255) == 0) {
            if (cfg.any_failed.load(.acquire)) return;
            _ = ws.arena.reset(.retain_capacity);
        }

        if (cfg.filter_mod == .all or cfg.filter_mod == .exact) {
            fuzzExactIter(ws, rand, iter) catch |err| {
                cfg.result.* = .{
                    .failed = true,
                    .stage = "exact",
                    .worker = cfg.worker_id,
                    .worker_seed = worker_seed,
                    .iter = iter,
                    .err_name = @errorName(err),
                };
                cfg.any_failed.store(true, .release);
                return;
            };
        }
        if (cfg.filter_mod == .all or cfg.filter_mod == .dsp_only) {
            fuzzDspIter(ws, rand, iter) catch |err| {
                cfg.result.* = .{
                    .failed = true,
                    .stage = "dsp",
                    .worker = cfg.worker_id,
                    .worker_seed = worker_seed,
                    .iter = iter,
                    .err_name = @errorName(err),
                };
                cfg.any_failed.store(true, .release);
                return;
            };
        }
        if (cfg.filter_mod == .all or cfg.filter_mod == .c_abi_only) {
            fuzzCApiIter(ws, rand, iter) catch |err| {
                cfg.result.* = .{
                    .failed = true,
                    .stage = "c_api",
                    .worker = cfg.worker_id,
                    .worker_seed = worker_seed,
                    .iter = iter,
                    .err_name = @errorName(err),
                };
                cfg.any_failed.store(true, .release);
                return;
            };
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());

    var iterations: usize = default_iterations;
    var seed: u64 = default_seed;
    var filter_mod: ModuleFilter = .all;
    var threads_opt: ?usize = null;

    var ai: usize = 1;
    while (ai < argv.len) : (ai += 1) {
        const arg = argv[ai];
        if (std.mem.eql(u8, arg, "--iterations") and ai + 1 < argv.len) {
            ai += 1;
            iterations = try std.fmt.parseInt(usize, argv[ai], 10);
        } else if (std.mem.eql(u8, arg, "--seed") and ai + 1 < argv.len) {
            ai += 1;
            seed = try std.fmt.parseInt(u64, argv[ai], 0);
        } else if (std.mem.eql(u8, arg, "--threads") and ai + 1 < argv.len) {
            ai += 1;
            threads_opt = try std.fmt.parseInt(usize, argv[ai], 10);
            if (threads_opt.? == 0) {
                std.debug.print("fuzz: --threads must be >= 1\n", .{});
                std.process.exit(2);
            }
        } else if (std.mem.eql(u8, arg, "--module") and ai + 1 < argv.len) {
            ai += 1;
            const m = argv[ai];
            if (std.mem.eql(u8, m, "all")) {
                filter_mod = .all;
            } else if (std.mem.eql(u8, m, "exact")) {
                filter_mod = .exact;
            } else if (std.mem.eql(u8, m, "dsp")) {
                filter_mod = .dsp_only;
            } else if (std.mem.eql(u8, m, "c_api")) {
                filter_mod = .c_abi_only;
            } else {
                std.debug.print("fuzz: unknown --module '{s}' (expected all|exact|dsp|c_api)\n", .{m});
                std.process.exit(2);
            }
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            std.debug.print(
                "usage: fuzz [--iterations N] [--seed S] [--threads N] [--module all|exact|dsp|c_api]\n" ++
                    "defaults: --iterations {d} --seed 0x{x} --threads <cpu_count> --module all\n",
                .{ default_iterations, default_seed },
            );
            return;
        } else {
            std.debug.print("fuzz: unknown argument: {s}\n", .{arg});
            std.process.exit(2);
        }
    }

    const detected_cpus = std.Thread.getCpuCount() catch 4;
    const requested_threads = threads_opt orelse std.math.clamp(detected_cpus, @as(usize, 1), @as(usize, 64));
    const num_threads: usize = @max(@as(usize, 1), @min(requested_threads, @max(@as(usize, 1), iterations)));

    const t0 = std.Io.Timestamp.now(io, .awake).nanoseconds;

    var any_failed = std.atomic.Value(bool).init(false);
    const results = try alloc.alloc(WorkerResult, num_threads);
    defer alloc.free(results);
    for (results) |*r| r.* = .{};

    const base_chunk = iterations / num_threads;
    const rem_chunk = iterations % num_threads;

    if (num_threads == 1) {
        runWorker(.{
            .alloc = alloc,
            .worker_id = 0,
            .base_seed = seed,
            .start_iter = 0,
            .end_iter = iterations,
            .filter_mod = filter_mod,
            .any_failed = &any_failed,
            .result = &results[0],
        });
    } else {
        const threads = try alloc.alloc(std.Thread, num_threads - 1);
        defer alloc.free(threads);
        var spawned: usize = 0;
        errdefer for (threads[0..spawned]) |t| t.join();

        for (0..num_threads - 1) |w| {
            const start = w * base_chunk + @min(w, rem_chunk);
            const count = base_chunk + @as(usize, @intFromBool(w < rem_chunk));
            threads[w] = try std.Thread.spawn(.{}, runWorker, .{WorkerConfig{
                .alloc = alloc,
                .worker_id = w,
                .base_seed = seed,
                .start_iter = start,
                .end_iter = start + count,
                .filter_mod = filter_mod,
                .any_failed = &any_failed,
                .result = &results[w],
            }});
            spawned = w + 1;
        }

        // Run final partition on the main thread
        const last_w = num_threads - 1;
        const last_start = last_w * base_chunk + @min(last_w, rem_chunk);
        runWorker(.{
            .alloc = alloc,
            .worker_id = last_w,
            .base_seed = seed,
            .start_iter = last_start,
            .end_iter = iterations,
            .filter_mod = filter_mod,
            .any_failed = &any_failed,
            .result = &results[last_w],
        });

        for (threads) |t| t.join();
    }

    for (results) |r| {
        if (r.failed) {
            std.debug.print(
                "FUZZ FAIL [{s}] seed=0x{x} worker={d} worker_seed=0x{x} iter={d}: {s}\n",
                .{ r.stage, seed, r.worker, r.worker_seed, r.iter, r.err_name },
            );
            std.process.exit(1);
        }
    }

    const t1 = std.Io.Timestamp.now(io, .awake).nanoseconds;
    const elapsed_ns: u64 = if (t1 > t0) @intCast(t1 - t0) else 0;
    const secs = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000_000.0;
    const rate = if (secs > 0.0) @as(f64, @floatFromInt(iterations)) / secs else 0.0;

    std.debug.print(
        "libexact fuzz OK: {d} iterations ({d} threads, seed=0x{x}, module={s}, elapsed={d:.2}s, {d:.0} iter/s, 0 failures).\n",
        .{ iterations, num_threads, seed, @tagName(filter_mod), secs, rate },
    );
}
