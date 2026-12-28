//! Comprehensive Public Generic Instantiation & Semantic Analysis Test Suite.
//!
//! Zig analyzes generic functions (`comptime` / `anytype`) and any private
//! constants they reference *lazily*. This suite concretely instantiates and
//! verifies every `pub` generic function and generic type constructor across
//! `libexact` (exact arithmetic + all 16 DSP modules), and calls
//! `std.testing.refAllDecls(...)` on instantiated generic structs so every
//! method is semantically analyzed in CI (`zig build test`).
//!
//! Enforced by `zig build audit-generics`.

const std = @import("std");
const libexact = @import("libexact");
const dsp = libexact.dsp;

const HostPtx = struct {
    pub fn GlobalPtr(comptime T: type) type {
        return [*]T;
    }
    pub fn SmemPtr(comptime T: type) type {
        return [*]T;
    }
    pub inline fn mulHiU64(a: u64, b: u64) u64 {
        const prod: u128 = @as(u128, a) * @as(u128, b);
        return @intCast(prod >> 64);
    }
    pub inline fn syncthreads() void {}
};

test "crandall_rns_fwht: instantiate all Ptx and width-generic exports" {
    const cr = libexact.crandall_rns_fwht;
    std.testing.refAllDecls(cr);

    const c = cr.CRANDALL_CS[0];
    const p = cr.PRIMES[0];

    // 1. Ptx-parameterized scalar Crandall-50 multiply (`mulModCrandall50` -> `HI50_SHIFT_U64`)
    const pairs = [_][2]u64{
        .{ 0, 0 },
        .{ 1, p - 1 },
        .{ p - 1, p - 1 },
        .{ 0x1_2345_6789_abcd, 0x2_fedc_ba98_7654 },
    };
    for (pairs) |pair| {
        const got = cr.mulModCrandall50(HostPtx, pair[0], pair[1], c, p);
        const want = cr.mulMod50Scalar(pair[0], pair[1], p);
        try std.testing.expectEqual(want, got);
    }

    // 2. Ptx-parameterized Karatsuba complex pointwise product
    const inv_n = cr.invPow2Mod50(3, p);
    const kp = cr.karatsubaPointwiseElem(HostPtx, 12345, 67890, 54321, 9876, c, p, inv_n);
    const re_want = cr.mulMod50Scalar(
        cr.subMod50(cr.mulMod50Scalar(12345, 54321, p), cr.mulMod50Scalar(67890, 9876, p), p),
        inv_n,
        p,
    );
    const im_want = cr.mulMod50Scalar(
        cr.addMod50(cr.mulMod50Scalar(12345, 9876, p), cr.mulMod50Scalar(67890, 54321, p), p),
        inv_n,
        p,
    );
    try std.testing.expectEqual(re_want, kp.re);
    try std.testing.expectEqual(im_want, kp.im);

    // 3. Ptx-parameterized FWHT global butterfly stage & 512-tile shared-memory kernel
    var gbuf = [_]u64{ 10, 20, 30, 40 };
    cr.fwhtGlobalStageElem(HostPtx, &gbuf, 0, 1, p);
    cr.fwhtGlobalStageElem(HostPtx, &gbuf, 1, 1, p);
    try std.testing.expectEqual(@as(u64, 30), gbuf[0]);
    try std.testing.expectEqual(cr.subMod50(10, 20, p), gbuf[1]);
    try std.testing.expectEqual(@as(u64, 70), gbuf[2]);
    try std.testing.expectEqual(cr.subMod50(30, 40, p), gbuf[3]);

    // Instantiate `fwhtSmemBlock512` with `HostPtx` (heap-allocated to keep stack < 16 KiB).
    const alloc = std.testing.allocator;
    const smem = try alloc.alloc(u64, cr.SMEM_TILE_LEN);
    defer alloc.free(smem);
    const gdata = try alloc.alloc(u64, cr.SMEM_TILE_LEN);
    defer alloc.free(gdata);
    @memset(smem, 0);
    @memset(gdata, 0);
    gdata[0] = 7;
    gdata[256] = 3;
    cr.fwhtSmemBlock512(HostPtx, smem.ptr, gdata.ptr, 0, 0, c);
    try std.testing.expect(gdata[0] < p);

    // 4. Width-parameterized vector & batch exports across W = 1, 2, 4, 8
    inline for ([_]usize{ 1, 2, 4, 8 }) |W| {
        const V = cr.Vec(W);
        const pv: V = @splat(p);
        const av: V = @splat(100);
        const bv: V = @splat(25);
        const sum_v = cr.addMod50Vec(W, av, bv, pv);
        const diff_v = cr.subMod50Vec(W, av, bv, pv);
        try std.testing.expectEqual(@as(u64, 125), sum_v[0]);
        try std.testing.expectEqual(@as(u64, 75), diff_v[0]);

        var a_s = [_]u64{ 10, 20, 30, 40, 50, 60, 70, 80 };
        var b_s = [_]u64{ 1, 2, 3, 4, 5, 6, 7, 8 };
        var d_s: [8]u64 = @splat(0);
        cr.addMod50BatchWidth(W, p, &d_s, &a_s, &b_s);
        try std.testing.expectEqual(@as(u64, 11), d_s[0]);
        cr.subMod50BatchWidth(W, p, &d_s, &a_s, &b_s);
        try std.testing.expectEqual(@as(u64, 9), d_s[0]);
        cr.mulModCrandall50BatchWidth(W, c, p, &d_s, &a_s, &b_s);
        try std.testing.expectEqual(@as(u64, 10), d_s[0]);

        var a0 = [_]u64{ 1, 2, 3, 4, 5, 6, 7, 8 };
        var a1 = [_]u64{ 2, 1, 0, 1, 2, 1, 0, 1 };
        var b0 = [_]u64{ 3, 1, 4, 1, 5, 9, 2, 6 };
        var b1 = [_]u64{ 1, 0, 1, 0, 1, 0, 1, 0 };
        var out_re: [8]u64 = @splat(0);
        var out_im: [8]u64 = @splat(0);
        cr.pairConv4ArrayPrimeInPlaceWidth(W, 3, 0, &a0, &a1, &b0, &b1, &out_re, &out_im);
        try std.testing.expect(out_re[0] < p and out_im[0] < p);
    }
}

test "wide_arith & curves: instantiate all generic arithmetic helpers" {
    const wa = libexact.wide_arith;
    const cv = libexact.curves;
    std.testing.refAllDecls(wa);
    std.testing.refAllDecls(cv);

    inline for ([_]usize{ 1, 2, 4 }) |W| {
        const V = wa.Vec(W);
        const S = wa.ShiftVec(W);
        try std.testing.expectEqual(W, wa.vecLen(V));
        try std.testing.expectEqual(W, wa.vecLen(S));
        const m52 = wa.vecMask52(W);
        try std.testing.expectEqual(wa.MASK52, m52[0]);

        // 1-limb modular add/sub
        const pv: V = @splat(1009);
        const s1 = wa.addMod1Limb(W, @splat(700), @splat(500), pv);
        const d1 = wa.subMod1Limb(W, @splat(100), @splat(200), pv);
        try std.testing.expectEqual(@as(u64, 191), s1[0]);
        try std.testing.expectEqual(@as(u64, 909), d1[0]);

        // 2-limb Crandall arithmetic (2^100 - 15)
        const a2: wa.VecLimb2(W) = .{ .l0 = @splat(42), .l1 = @splat(3) };
        const b2: wa.VecLimb2(W) = .{ .l0 = @splat(17), .l1 = @splat(1) };
        const r2 = wa.reduceCrandall2Limb(W, 100, 15, a2);
        const sum2 = wa.addMod2Limb(W, 100, 15, r2, b2);
        const diff2 = wa.subMod2Limb(W, 100, 15, sum2, b2);
        try std.testing.expectEqual(r2.l0[0], diff2.l0[0]);
        try std.testing.expectEqual(r2.l1[0], diff2.l1[0]);

        // 3-limb Montgomery arithmetic (p = secp112r1 prime)
        const mc = wa.mont3Constants(cv.SECP112_P);
        const p0 = mc.p0;
        const p1 = mc.p1;
        const p2 = mc.p2;
        const n0_inv = mc.n0_inv;
        const a3: wa.VecLimb3(W) = .{ .l0 = @splat(11), .l1 = @splat(0), .l2 = @splat(0) };
        const b3: wa.VecLimb3(W) = .{ .l0 = @splat(7), .l1 = @splat(0), .l2 = @splat(0) };
        const red3 = wa.reduceMont3(W, p0, p1, p2, a3);
        const add3 = wa.addMod3Limb(W, p0, p1, p2, red3, b3);
        const sub3 = wa.subMod3Limb(W, p0, p1, p2, add3, b3);
        try std.testing.expectEqual(red3.l0[0], sub3.l0[0]);
        const neg3 = wa.negMod3Limb(W, p0, p1, p2, red3);
        const sum_neg = wa.addMod3Limb(W, p0, p1, p2, red3, neg3);
        try std.testing.expectEqual(@as(u64, 0), sum_neg.l0[0]);
        const mp = wa.montProduct(W, 3, .{ @splat(p0), @splat(p1), @splat(p2) }, @splat(n0_inv), .{ a3.l0, a3.l1, a3.l2 }, null);
        _ = mp;
        const mul3 = wa.mulMont3Limb(W, p0, p1, p2, n0_inv, a3, b3);
        const mred3 = wa.montRed3Limb(W, p0, p1, p2, n0_inv, mul3);
        _ = mred3;

        // curves secp112r1 helpers
        const cm = cv.reduceModMSecp112(W, a3);
        const cs = cv.subSecp112ModM(W, cm, b3);
        try std.testing.expectEqual(@as(u64, 4), cs.l0[0]);
    }
}

test "lattice & groupoid: instantiate all generic types and functions" {
    const lat = libexact.lattice;
    const grp = libexact.groupoid;
    std.testing.refAllDecls(lat);
    std.testing.refAllDecls(grp);

    // Lattice
    try std.testing.expectEqual(@as(usize, 4), lat.ceilPow2(3));
    try std.testing.expectApproxEqAbs(@as(f64, -42.0), lat.intToFloatFast(i64, f64, -42), 1e-12);

    const gram = [2][2]f64{ .{ 4.0, 2.0 }, .{ 2.0, 5.0 } };
    const chol: [2]lat.CholRow(2, f64) = lat.computeCholesky(2, f64, &gram).?;
    var basis = [2][2]i64{ .{ 1, 0 }, .{ 0, 1 } };
    lat.lllReduceChol(2, i64, f64, &basis, &chol, .{});
    lat.lllReduceGram(2, i64, f64, &basis, &gram, .{});
    lat.lllReduceWeighted(2, i64, f64, &basis, .{ 1.0, 2.0 }, .{});

    // Groupoid
    try std.testing.expectEqual(@as(u64, 94), grp.negMod(u64, 7, 101));
    try std.testing.expectEqual(@as(u64, 27), grp.powMod(u64, 3, 3, 101));
    const inv = grp.invModEuclid(u64, 7, 101).?;
    try std.testing.expectEqual(@as(u64, 1), grp.mulMod(u64, 7, inv, 101));

    const U2 = grp.UIntLimbs(2);
    std.testing.refAllDecls(U2);
    const DR = grp.DirectModRing(u64);
    std.testing.refAllDecls(DR);
    const MR = grp.MontScalarRing(u64);
    std.testing.refAllDecls(MR);

    const ring = DR.init(101);
    const vals = [3]u64{ 3, 5, 7 };
    var out_inv = [3]u64{ 0, 0, 0 };
    try std.testing.expect(grp.batchInvert(DR, 3, &ring, &vals, &out_inv));
    try std.testing.expectEqual(@as(u64, 1), ring.mul(vals[0], out_inv[0]));

    const AGEx = grp.AffineGroupoidEx(u32, DR, .{ .track_span_witness = false });
    std.testing.refAllDecls(AGEx);
    const WAG = grp.WitnessAffineGroupoid(u64);
    var wag = try WAG.init(std.testing.allocator, 4, 101);
    defer wag.deinit();
    _ = try wag.addRelation(0, 1, .{ .s = 2, .t = 3 });
    const LPool = grp.LazyG2Pool(u32, u64);
    std.testing.refAllDecls(LPool);
}

test "dsp.types, dsp.bits & dsp.convert: instantiate all generic functions and types" {
    const dt = dsp.types;
    const db = dsp.bits;
    const dc = dsp.convert;
    std.testing.refAllDecls(dt);
    std.testing.refAllDecls(db);
    std.testing.refAllDecls(dc);

    // dsp.types
    try std.testing.expect(comptime dt.isFloat(f32));
    try std.testing.expect(comptime dt.isInt(i16));
    try std.testing.expect(comptime dt.isFixed(dt.Q15));
    try std.testing.expect(dt.AccumType(f32) == f64);
    std.testing.refAllDecls(dt.PlanarComplex(f32));
    std.testing.refAllDecls(dt.PlanarComplexConst(f32));

    // dsp.bits
    const src_u8 = [_]u8{ 0b0000_0001, 0b1010_0000, 0b0000_1111, 0b0101_0101 };
    var dst_u8: [4]u8 = @splat(0);
    db.bitReverseSlice(u8, &dst_u8, &src_u8);
    try std.testing.expectEqual(@as(u8, 0b1000_0000), dst_u8[0]);
    db.grayEncode(u8, &dst_u8, &src_u8);
    var dec_u8: [4]u8 = @splat(0);
    db.grayDecode(u8, &dec_u8, &dst_u8);
    try std.testing.expectEqualSlices(u8, &src_u8, &dec_u8);

    const flat = [_]u16{ 1, 2, 3, 4, 5, 6 };
    var interl: [6]u16 = @splat(0);
    var deinterl: [6]u16 = @splat(0);
    db.blockInterleave(u16, &interl, &flat, 2, 3);
    db.blockDeinterleave(u16, &deinterl, &interl, 2, 3);
    try std.testing.expectEqualSlices(u16, &flat, &deinterl);

    // dsp.convert
    const C = dt.Cf32;
    const csrc = [_]C{ C.init(1, 2), C.init(3, 4), C.init(5, 6), C.init(7, 8) };
    var re: [4]f32 = @splat(0);
    var im: [4]f32 = @splat(0);
    var cre: [4]C = @splat(C.zero());
    dc.complexToSplit(f32, &re, &im, &csrc);
    dc.splitToComplex(f32, &cre, &re, &im);
    try std.testing.expectApproxEqAbs(csrc[2].im, cre[2].im, 1e-6);

    const i16_in = [_]i16{ 0, 16384, -16384, 32767 };
    const i8_in = [_]i8{ 0, 64, -64, 127 };
    const u8_in = [_]u8{ 128, 192, 64, 255 };
    var f_out: [4]f32 = @splat(0);
    dc.intToFloat(i16, f32, &f_out, &i16_in);
    dc.intToFloatScaled(i16, f32, &f_out, &i16_in, 0.0, 1.0);
    dc.i16ToFloatNorm(f32, &f_out, &i16_in);
    dc.i8ToFloatNorm(f32, &f_out, &i8_in);
    dc.u8ToFloatCentered(f32, &f_out, &u8_in);

    const q15_in = [_]dt.Q15{ dt.Q15.fromFloat(f32, 0.25), dt.Q15.fromFloat(f32, -0.5), .{ .raw = 0 }, dt.Q15.fromFloat(f32, 0.5) };
    dc.q15ToFloat(f32, &f_out, &q15_in);
    var q31_buf: [4]dt.Q31 = @splat(.{ .raw = 0 });
    dc.floatToQ31(f32, &q31_buf, &f_out);
    dc.q31ToFloat(f32, &f_out, &q31_buf);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), f_out[0], 1e-3);

    dc.swapIq(f32, &cre, &csrc);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), cre[0].re, 1e-6);

    const perm = [_]usize{ 3, 2, 1, 0 };
    var p_out: [4]f32 = @splat(0);
    try dc.permute(f32, &p_out, &re, &perm);
    try dc.scatter(f32, &p_out, &re, &perm);
    dc.reverseSlice(f32, &p_out);
    dc.rotateLeft(f32, &p_out, 1);
    dc.rotateRight(f32, &p_out, 1);
    var stride_dst: [2]f32 = @splat(0);
    dc.loadStrided(f32, &stride_dst, &re, 2);
    dc.storeStrided(f32, &p_out, &stride_dst, 2);

    const ci16 = [_]dt.Complex(i16){ dt.Complex(i16).init(100, -100), dt.Complex(i16).init(200, -200) };
    var c_dc_out: [2]C = @splat(C.zero());
    var dc_st = dc.DcConvertState(f32).init(0.1);
    dc.convertScaleRemoveDcComplex(i16, f32, &c_dc_out, &ci16, 0.0, 1.0 / 32768.0, &dc_st);
    try std.testing.expect(std.math.isFinite(c_dc_out[1].re));
}

test "dsp.vec, dsp.math, dsp.window, dsp.osc & dsp.resample: instantiate all generics" {
    const C = dsp.Cf32;
    const dv = dsp.vec;
    const dm = dsp.math;
    const dw = dsp.window;
    const osc = dsp.osc;
    const rs = dsp.resample;
    std.testing.refAllDecls(dv);
    std.testing.refAllDecls(dm);
    std.testing.refAllDecls(dw);
    std.testing.refAllDecls(osc);
    std.testing.refAllDecls(rs);

    // dsp.vec
    var dst = [_]f32{ 1, 2, 3, 4 };
    const a = [_]f32{ 2, 3, 4, 5 };
    const b = [_]f32{ 1, 4, 2, 6 };
    dv.axpy(f32, &dst, &a, 2.0);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), dst[0], 1e-6);

    var s_i16: [4]i16 = @splat(0);
    const ia = [_]i16{ -30000, 30000, 100, 200 };
    const ib = [_]i16{ 10000, -10000, 50, 300 };
    dv.subSat(i16, &s_i16, &ia, &ib);
    dv.mulSat(i16, &s_i16, &ia, &ib);

    const ca = [_]C{ C.init(1, 2), C.init(3, -1), C.init(0.5, 0.5), C.init(2, 0) };
    const cb = [_]C{ C.init(2, 1), C.init(1, 2), C.init(1, -1), C.init(0, 1) };
    var co: [4]C = @splat(C.zero());
    dv.complexAdd(f32, &co, &ca, &cb);
    dv.complexSub(f32, &co, &ca, &cb);
    dv.complexMacConj(f32, &co, &ca, &cb);
    dv.complexScale(f32, &co, &ca, 0.5);
    dv.complexReciprocal(f32, &co, &ca);
    dv.complexConj(f32, &co, &ca);
    dv.complexRotatePhasor(f32, &co, &ca, C.init(0, 1));
    dv.complexMag(f32, &dst, &ca, .exact);
    dv.complexPhase(f32, &dst, &ca);
    const cdot = dv.complexDot(f32, &ca, &cb);
    const ce = dv.complexEnergy(f32, &ca);
    try std.testing.expect(std.math.isFinite(cdot.re) and ce > 0.0);

    var pre = [_]f32{ 1, 2, 3, 4 };
    var pim = [_]f32{ 0, 1, 0, -1 };
    var dre: [4]f32 = @splat(0);
    var dim: [4]f32 = @splat(0);
    const p_in = dsp.types.PlanarComplexConst(f32){ .re = &pre, .im = &pim };
    const p_out = dsp.types.PlanarComplex(f32){ .re = &dre, .im = &dim };
    dv.complexMulPlanar(f32, p_out, p_in, p_in);
    dv.complexMulConjPlanar(f32, p_out, p_in, p_in);

    try std.testing.expectApproxEqAbs(@as(f64, 14.0), dv.sumWide(f32, f64, &a), 1e-6);
    dv.minSlice(f32, &dst, &a, &b);
    dv.maxSlice(f32, &dst, &a, &b);
    const mm_t = dv.MinMaxResult(f32);
    std.testing.refAllDecls(mm_t);
    const mask = [_]bool{ true, false, true, false };
    dv.maskedAdd(f32, &dst, &mask, &a, &b);
    dv.maskedMul(f32, &dst, &mask, &a, &b);
    dv.maskedFill(f32, &dst, &mask, 9.0);
    try std.testing.expectApproxEqAbs(@as(f32, 9.0), dst[0], 1e-6);

    // dsp.math
    dm.cos(f32, &dst, &a, .exact);
    dm.sqrt(f32, &dst, &a);
    dm.log(f32, &dst, &a, .exact);
    dm.log10(f32, &dst, &a, .exact);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), dm.sincScalar(f32, 0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), dm.sincUnnormalizedScalar(f32, 0.0), 1e-6);
    dm.sincUnnormalized(f32, &dst, &a, .exact);
    dm.cisPlanar(f32, p_out, &a, .exact);
    const PU = dm.PhaseUnwrapper(f32);
    std.testing.refAllDecls(PU);
    var pu = PU.init();
    _ = pu.step(0.1);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), dm.dbToPowerScalar(f32, 10.0), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), dm.dbToAmpScalar(f32, 20.0), 1e-4);
    dm.dbToAmp(f32, &dst, &a, .exact);

    // dsp.window
    var wbuf: [15]f32 = @splat(0);
    dw.raisedCosine(f32, &wbuf, 4.0, 0.35);
    dw.designBandpass(f32, &wbuf, 0.1, 0.3, .hamming, 0.0);

    // dsp.osc
    const FT = osc.FrequencyTranslator(f32);
    std.testing.refAllDecls(FT);
    var ft = FT.init(100.0, 1000.0, 0.0, 0);
    ft.process(&co, &ca);
    osc.derotate(f32, &co, &ca, 0.25, 0.0, 0);
    osc.derotateInPlace(f32, &co, 0.25, 0.0, 0);

    // dsp.resample
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), rs.interpLinearScalar(f32, 1.0, 2.0, 0.5), 1e-6);
    _ = rs.interpCubicScalar(f32, 0.0, 1.0, 2.0, 3.0, 0.5);
    const pos = [_]f64{ 0.5, 1.5 };
    var rout: [2]f32 = @splat(0);
    rs.interpLinear(f32, &rout, &a, &pos);
    rs.interpCubic(f32, &rout, &a, &pos);
}

test "dsp.corr, dsp.demod, dsp.filter, dsp.fused, dsp.spectral & dsp.advanced: instantiate all generics" {
    const C = dsp.Cf32;
    const alloc = std.testing.allocator;

    // dsp.corr
    const dcorr = dsp.corr;
    std.testing.refAllDecls(dcorr);
    const x4 = [_]f32{ 1, 2, 3, 4 };
    const y2 = [_]f32{ 1, 2 };
    var cv_out: [3]f32 = @splat(0);
    dcorr.correlateValid(f32, &cv_out, &x4, &y2);
    const cx = [_]C{ C.init(1, 0), C.init(0, 1), C.init(-1, 0), C.init(0, -1) };
    const cy = [_]C{ C.init(1, 0), C.init(0, 1) };
    var cc_out: [3]C = @splat(C.zero());
    dcorr.correlateConj(f32, &cc_out, &cx, &cy);
    std.testing.refAllDecls(dcorr.SlidingCorrelator(f32));
    var lag_out: [3]C = @splat(C.zero());
    dcorr.laggedComplexProduct(f32, &lag_out, &cx, 1);
    std.testing.refAllDecls(dcorr.ParabolicPeakResult(f32));
    var pd_out: [3]f32 = @splat(0);
    dcorr.phaseDiff(f32, &pd_out, &cx, 1);

    // dsp.demod
    const ddem = dsp.demod;
    std.testing.refAllDecls(ddem);
    var env_out: [4]f32 = @splat(0);
    ddem.envelopeDetect(f32, &env_out, &cx);
    std.testing.refAllDecls(ddem.EnvelopeDetector(f32));
    std.testing.refAllDecls(ddem.HilbertTransform(f32));
    std.testing.refAllDecls(ddem.AmSyncDetector(f32));
    std.testing.refAllDecls(ddem.Fll(f32));
    _ = ddem.gardnerTed(f32, cx[0], cx[1], cx[2]);
    _ = ddem.muellerMullerTed(f32, cx[0], cx[1], cx[0], cx[1]);
    _ = ddem.earlyLateTed(f32, cx[0], cx[1], cx[2]);
    try std.testing.expectEqual(@as(u1, 1), ddem.sliceBpsk(f32, C.init(1.0, 0.0)));
    _ = ddem.sliceQpsk(f32, C.init(1.0, 1.0));
    _ = ddem.sliceQam16(f32, C.init(0.5, -0.5));
    try std.testing.expectEqual(@as(usize, 0), ddem.sliceConstellation(f32, C.init(1.0, 0.0), &cx));
    _ = ddem.llrQpsk(f32, C.init(1.0, 1.0), 0.1);

    // dsp.filter
    const dfil = dsp.filter;
    std.testing.refAllDecls(dfil);
    _ = dfil.dotComplexReal(f32, &cx, &x4);
    std.testing.refAllDecls(dfil.PolyphaseFir(f32, f32));
    std.testing.refAllDecls(dfil.IirFilter(f32));
    std.testing.refAllDecls(dfil.BiquadCascade(f32));
    std.testing.refAllDecls(dfil.EmaFilter(f32));
    var plan8 = try dsp.fft.FftPlan(f32).init(alloc, 8);
    defer plan8.deinit(alloc);
    var fft_dst: [5]C = @splat(C.zero());
    var fft_scr: [24]C = @splat(C.zero());
    dfil.convolveFft(f32, &plan8, &fft_dst, &cx, &cy, &fft_scr);
    var mf_out: [5]C = @splat(C.zero());
    dfil.matchedFilter(f32, &mf_out, &cx, &cy, .full);

    // dsp.fused result types
    std.testing.refAllDecls(dsp.fused.PowerStatsResult(f32));
    std.testing.refAllDecls(dsp.fused.NormalizedCorrResult(f32));
    std.testing.refAllDecls(dsp.fused.DechirpPeakResult(f32));

    // dsp.spectral
    const dspec = dsp.spectral;
    std.testing.refAllDecls(dspec);
    var sbuf = [_]f32{ 5, 1, 4, 2, 3 };
    _ = dspec.selectRange(f32, &sbuf, 0, sbuf.len - 1, 2);
    _ = dspec.selectKthInPlace(f32, &sbuf, 2);
    _ = dspec.rms(f32, &sbuf);
    _ = dspec.meanAbsDev(f32, &sbuf);
    var sscr: [5]f32 = @splat(0);
    _ = dspec.medianAbsDev(f32, &sbuf, &sscr);
    var tmask: [5]bool = @splat(false);
    _ = dspec.thresholdMask(f32, &tmask, &sbuf, 2.5);
    _ = dspec.estimateNoiseFloorPercentile(f32, &sbuf, 0.5, &sscr);
    _ = dspec.integratePower(f32, &sbuf, 0, 5, 1.0);
    _ = dspec.spectralCentroid(f32, &sbuf);

    // dsp.advanced
    const dadv = dsp.advanced;
    std.testing.refAllDecls(dadv);
    const freqs = [_]f64{ 0.125, 0.25 };
    var gc_out: [2]C = @splat(C.zero());
    var gp_out: [2]f32 = @splat(0);
    dadv.goertzelBatchReal(f32, &gc_out, &x4, &freqs);
    dadv.goertzelPowerBatchReal(f32, &gp_out, &x4, &freqs);

    const approx = [_]f32{ 1.0, 2.0 };
    const detail = [_]f32{ 0.5, -0.5 };
    var idwt_out: [4]f32 = @splat(0);
    dadv.idwt1d(f32, &idwt_out, &approx, &detail, .haar);

    var sc_dst: [4]C = @splat(C.zero());
    const stft_in = [_]C{ C.one(), C.zero(), C.one(), C.zero(), C.one(), C.zero(), C.one(), C.zero() };
    dadv.spectralCorrelation(f32, &sc_dst, &stft_in, 2, 4, 0);

    var mt_psd: [8]f32 = @splat(0);
    const tapers: [8]f32 = @splat(1.0);
    const x8: [8]C = @splat(C.one());
    dadv.multitaperPsd(f32, &plan8, &mt_psd, &x8, &tapers, 1, 1.0, fft_scr[0..16]);

    var stac_out: [8]f32 = @splat(0);
    const sig8 = [_]f32{ 1, 2, 3, 4, 3, 2, 1, 0 };
    _ = dadv.shortTimeAutocorrelation(f32, &stac_out, &sig8, 4, 2, 2);
}
