//! `libexact` Native C ABI Surface (`libexact.a` / `libexact.so`, auto-generated `include/libexact.h`).
//!
//! Exposes a strict C99 / C++17 compatible `exact_*` API covering:
//! - Build metadata, dispatch mode, active ISA, and cross-arch CPU feature/topology/spec probing
//! - Tropical-Resource monoidal cost composition
//! - 24x50-bit Crandall RNS FWHT, elementwise batch ops, 4-array convolution, and Garner CRT
//! - Frozen-ABI Graf-Lemire BinaryFuse8 static filters
//! - 2D Gauss and dynamic-dimension Gram LLL lattice reduction
//! - 2D Minimal Ellipse pullback and row-range queries
//! - Backtrackable GF(2) affine groupoid (`UndoGroupoidF2`) with reason-path extraction

const std = @import("std");
const builtin = @import("builtin");
const libexact = @import("libexact");

const cpu = libexact.cpu;
const crandall = libexact.crandall_rns_fwht;
const bfuse = libexact.bfuse;
const lattice = libexact.lattice;
const ellipsoid = libexact.ellipsoid;
const groupoid = libexact.groupoid;
const dsp = libexact.dsp;

inline fn cAllocator() std.mem.Allocator {
    if (comptime builtin.link_libc) return std.heap.c_allocator;
    if (comptime builtin.cpu.arch.isWasm()) return std.heap.wasm_allocator;
    return std.heap.smp_allocator;
}

/// Status codes returned by `exact_*` C ABI functions.
pub const ExactStatus = enum(c_int) {
    ok = 0,
    invalid_arg = -1,
    alloc_failed = -2,
    build_failed = -3,
    overflow = -4,
    _,
};

/// Configured batch-kernel dispatch mode of this `libexact` build.
pub const ExactDispatchMode = enum(c_int) {
    auto = 0,
    runtime = 1,
    comptime_only = 2,
    _,
};

/// Host CPU architecture family.
pub const ExactCpuArch = enum(c_int) {
    x86_64 = 0,
    aarch64 = 1,
    riscv64 = 2,
    wasm32 = 3,
    wasm64 = 4,
    nvptx64 = 5,
    other = 6,
    _,
};

/// Host CPU silicon vendor.
pub const ExactCpuVendor = enum(c_int) {
    amd = 0,
    intel = 1,
    apple = 2,
    arm = 3,
    qualcomm = 4,
    sifive = 5,
    other = 6,
    _,
};

/// Normalized ISA / microarchitecture tier.
pub const ExactCpuIsa = enum(c_int) {
    x86_64_avx512_ifma_native = 0,
    x86_64_avx512_ifma_double_pumped = 1,
    x86_64_avx512_ifma_intel = 2,
    x86_64_avx_ifma = 3,
    x86_64_avx2 = 4,
    x86_64_sse2 = 5,
    aarch64_sve2 = 6,
    aarch64_neon_apple = 7,
    aarch64_neon = 8,
    riscv64_rvv = 9,
    riscv64_scalar = 10,
    wasm_simd128 = 11,
    scalar_portable = 12,
    _,
};

/// Outcome of an `UndoGroupoidF2` edge assertion or constant pin.
pub const ExactGroupoidOutcome = enum(c_int) {
    err = -1,
    merged = 0,
    pinned = 1,
    consistent_cycle = 2,
    holonomy_conflict = 3,
    pin_conflict = 4,
    _,
};

/// Cross-architecture CPU feature summary.
pub const ExactCpuFeatures = extern struct {
    raw_bits: u64,
    best_simd_bits: u16,
    has_avx512_ifma: u8,
    has_avx_ifma: u8,
    has_avx2: u8,
    has_gfni: u8,
    has_neon: u8,
    has_sve2: u8,
    has_rvv: u8,
    has_wasm_simd128: u8,
    has_fast_ternary_lut: u8,
    _pad: [5]u8,
};

/// Physical-core, SMT, cache, and domain topology summary.
pub const ExactCpuTopology = extern struct {
    arch: ExactCpuArch,
    vendor: ExactCpuVendor,
    family: u16,
    model: u16,
    stepping: u8,
    smt_threads_per_core: u8,
    cache_domains: u8,
    _pad0: u8,
    logical_threads: u16,
    physical_cores: u16,
    l1d_kb_per_core: u16,
    l2_kb_per_core: u16,
    l3_mb_total: f64,
};

/// Arch-neutral hardware cost & resource specification of the host CPU.
pub const ExactCpuArchSpec = extern struct {
    name: [*:0]const u8,
    arch: ExactCpuArch,
    vendor: ExactCpuVendor,
    isa: ExactCpuIsa,
    physical_cores: u16,
    logical_threads: u16,
    l1d_kb_per_core: u16,
    l2_kb_per_core: u16,
    simd_width_bits: u16,
    cache_domains: u8,
    vec_registers: u8,
    wide_mul_latency_cycles: u8,
    has_ternary_lut: u8,
    has_gfni: u8,
    _pad0: [3]u8,
    l3_mb_total: f64,
    boost_ghz: f64,
    simd_freq_scale: f64,
    wide_mul_per_clk_per_core: f64,
    scalar_mul64_per_clk_per_core: f64,
    smt_efficiency: f64,
    cross_domain_penalty: f64,
};

/// Resource profile in the Tropical-Resource Symmetric Monoidal Category.
pub const ExactTropicalCost = extern struct {
    log2_work: f64,
    log2_ram_bytes: f64,
    log2_io_bytes: f64,
    bw_m: u32,
    bw_n: u32,
};

/// Pullback 2D minimal ellipse representation.
pub const ExactMinimalEllipse2D = extern struct {
    g00: f64,
    g01: f64,
    g11: f64,
    g11_perp: f64,
    shift_slope: f64,
    r_sq: f64,
    c0_half: usize,
    c1_max: usize,
};

/// Half-open column range `[lo, hi)` returned by `exact_minimal_ellipse2d_row_range`.
pub const ExactRowRange = extern struct {
    lo: usize,
    hi: usize,
};

/// Root and cumulative parity result from `exact_undo_groupoid_f2_find`.
pub const ExactFindResult = extern struct {
    root: u32,
    parity: u8,
    _pad: [3]u8,
    depth: u32,
};

/// Opaque handle to a precomputed 24-prime Garner CRT engine.
pub const ExactGarnerCrt24 = opaque {};

/// Opaque handle to an owned Graf-Lemire BinaryFuse8 static filter.
pub const ExactBfuse8 = opaque {};

/// Opaque handle to a backtrackable GF(2) affine groupoid.
pub const ExactUndoGroupoidF2 = opaque {};

/// Opaque handle to a reusable `f32` complex FFT plan.
pub const ExactFftPlanF32 = opaque {};

/// Interleaved single-precision complex IQ sample.
pub const ExactComplexF32 = extern struct {
    re: f32,
    im: f32,
};

/// Interleaved double-precision complex IQ sample.
pub const ExactComplexF64 = extern struct {
    re: f64,
    im: f64,
};

/// Accuracy mode for DSP transcendental and spectral kernels.
pub const ExactDspAccuracy = enum(c_int) {
    exact = 0,
    fast = 1,
    _,
};

/// Raw IQ packing format for fused `exact_dsp_iq_convert_f32`.
pub const ExactIqFormat = enum(c_int) {
    u8_interleaved = 0,
    i8_interleaved = 1,
    i16_le_interleaved = 2,
    packed_12bit_le = 3,
    _,
};

/// Single-pass complex power summary returned by `exact_dsp_power_stats_f32`.
pub const ExactPowerStatsF32 = extern struct {
    total_power: f64,
    mean_power: f64,
    max_power: f32,
    _pad: u32,
    argmax: usize,
};

/// Dechirp + FFT peak detection summary returned by `exact_dsp_dechirp_fft_peak_f32`.
pub const ExactDechirpPeakF32 = extern struct {
    peak_bin: usize,
    sub_bin_delta: f32,
    peak_power: f32,
    mean_power: f64,
};

/// Contiguous threshold-crossing span returned by `exact_dsp_threshold_runs_f32`.
pub const ExactThresholdRunF32 = extern struct {
    start: usize,
    len: usize,
    peak_index: usize,
    peak_value: f32,
    _pad: u32,
};

/// Normalized correlation summary returned by `exact_dsp_correlate_normalized_f32`.
pub const ExactNormCorrF32 = extern struct {
    re: f32,
    im: f32,
    magnitude: f32,
    _pad: u32,
    energy_x: f64,
    energy_y: f64,
};

fn mapArch(a: cpu.CpuArch) ExactCpuArch {
    return @fromBackingInt(@intCast(@backingInt(a)));
}

fn mapVendor(v: cpu.CpuVendor) ExactCpuVendor {
    return @fromBackingInt(@intCast(@backingInt(v)));
}

fn mapIsa(i: cpu.CpuIsa) ExactCpuIsa {
    return @fromBackingInt(@intCast(@backingInt(i)));
}

fn specNameZ(isa: cpu.CpuIsa) [*:0]const u8 {
    return isa.displayName().ptr;
}

// =============================================================================
// Metadata, Dispatch & CPU Probing
// =============================================================================

pub export fn exact_version() [*:0]const u8 {
    return (libexact.version ++ "\x00").ptr;
}

pub export fn exact_dispatch_mode() ExactDispatchMode {
    return switch (libexact.dispatch_mode) {
        .auto => .auto,
        .runtime => .runtime,
        .@"comptime" => .comptime_only,
    };
}

pub export fn exact_runtime_dispatch_enabled() c_int {
    return if (libexact.runtime_dispatch_enabled) 1 else 0;
}

pub export fn exact_active_isa() ExactCpuIsa {
    return mapIsa(libexact.activeIsa());
}

pub export fn exact_isa_name(isa: ExactCpuIsa) [*:0]const u8 {
    const raw = @backingInt(isa);
    if (raw < 0 or raw > @backingInt(ExactCpuIsa.scalar_portable)) return "unknown";
    const raw_u8 = std.math.cast(u8, raw) orelse return "unknown";
    const z_isa: cpu.CpuIsa = @fromBackingInt(raw_u8);
    return z_isa.displayName().ptr;
}

pub export fn exact_detect_cpu_features(out: ?*ExactCpuFeatures) ExactStatus {
    const dst = out orelse return .invalid_arg;
    const f = cpu.detectCpuFeatures();
    dst.* = .{
        .raw_bits = @bitCast(f),
        .best_simd_bits = f.bestSimdBits(),
        .has_avx512_ifma = if (f.hasAvx512Ifma()) 1 else 0,
        .has_avx_ifma = if (f.hasAvxIfma()) 1 else 0,
        .has_avx2 = if (f.avx2) 1 else 0,
        .has_gfni = if (f.hasGfni()) 1 else 0,
        .has_neon = if (f.neon) 1 else 0,
        .has_sve2 = if (f.sve2) 1 else 0,
        .has_rvv = if (f.rvv) 1 else 0,
        .has_wasm_simd128 = if (f.wasm_simd128) 1 else 0,
        .has_fast_ternary_lut = if (f.hasFastTernaryLut()) 1 else 0,
        ._pad = .{ 0, 0, 0, 0, 0 },
    };
    return .ok;
}

pub export fn exact_detect_cpu_topology(out: ?*ExactCpuTopology) ExactStatus {
    const dst = out orelse return .invalid_arg;
    const t = cpu.detectCpuTopology();
    dst.* = .{
        .arch = mapArch(t.arch),
        .vendor = mapVendor(t.vendor),
        .family = t.family,
        .model = t.model,
        .stepping = t.stepping,
        .smt_threads_per_core = t.smt_threads_per_core,
        .cache_domains = t.cache_domains,
        ._pad0 = 0,
        .logical_threads = t.logical_threads,
        .physical_cores = t.physical_cores,
        .l1d_kb_per_core = t.l1d_kb_per_core,
        .l2_kb_per_core = t.l2_kb_per_core,
        .l3_mb_total = t.l3_mb_total,
    };
    return .ok;
}

pub export fn exact_detect_host_arch_spec(out: ?*ExactCpuArchSpec) ExactStatus {
    const dst = out orelse return .invalid_arg;
    const s = cpu.detectHostArchSpec();
    dst.* = .{
        .name = specNameZ(s.isa),
        .arch = mapArch(s.arch),
        .vendor = mapVendor(s.vendor),
        .isa = mapIsa(s.isa),
        .physical_cores = s.physical_cores,
        .logical_threads = s.logical_threads,
        .l1d_kb_per_core = s.l1d_kb_per_core,
        .l2_kb_per_core = s.l2_kb_per_core,
        .simd_width_bits = s.simd_width_bits,
        .cache_domains = s.cache_domains,
        .vec_registers = s.vec_registers,
        .wide_mul_latency_cycles = s.wide_mul_latency_cycles,
        .has_ternary_lut = if (s.has_ternary_lut) 1 else 0,
        .has_gfni = if (s.has_gfni) 1 else 0,
        ._pad0 = .{ 0, 0, 0 },
        .l3_mb_total = s.l3_mb_total,
        .boost_ghz = s.boost_ghz,
        .simd_freq_scale = s.simd_freq_scale,
        .wide_mul_per_clk_per_core = s.wide_mul_per_clk_per_core,
        .scalar_mul64_per_clk_per_core = s.scalar_mul64_per_clk_per_core,
        .smt_efficiency = s.smt_efficiency,
        .cross_domain_penalty = s.cross_domain_penalty,
    };
    return .ok;
}

pub export fn exact_tropical_compose_seq(a: ExactTropicalCost, b: ExactTropicalCost) ExactTropicalCost {
    const res = cpu.TropicalCost.composeSeq(
        .{ .log2_work = a.log2_work, .log2_ram_bytes = a.log2_ram_bytes, .log2_io_bytes = a.log2_io_bytes, .bw_m = a.bw_m, .bw_n = a.bw_n },
        .{ .log2_work = b.log2_work, .log2_ram_bytes = b.log2_ram_bytes, .log2_io_bytes = b.log2_io_bytes, .bw_m = b.bw_m, .bw_n = b.bw_n },
    );
    return .{ .log2_work = res.log2_work, .log2_ram_bytes = res.log2_ram_bytes, .log2_io_bytes = res.log2_io_bytes, .bw_m = res.bw_m, .bw_n = res.bw_n };
}

pub export fn exact_tropical_compose_par(a: ExactTropicalCost, b: ExactTropicalCost) ExactTropicalCost {
    const res = cpu.TropicalCost.composePar(
        .{ .log2_work = a.log2_work, .log2_ram_bytes = a.log2_ram_bytes, .log2_io_bytes = a.log2_io_bytes, .bw_m = a.bw_m, .bw_n = a.bw_n },
        .{ .log2_work = b.log2_work, .log2_ram_bytes = b.log2_ram_bytes, .log2_io_bytes = b.log2_io_bytes, .bw_m = b.bw_m, .bw_n = b.bw_n },
    );
    return .{ .log2_work = res.log2_work, .log2_ram_bytes = res.log2_ram_bytes, .log2_io_bytes = res.log2_io_bytes, .bw_m = res.bw_m, .bw_n = res.bw_n };
}

// =============================================================================
// Crandall-50 RNS, FWHT & Garner CRT
// =============================================================================

pub export fn exact_crandall50_num_primes() usize {
    return crandall.NUM_PRIMES;
}

pub export fn exact_crandall50_prime(idx: usize) u64 {
    if (idx >= crandall.NUM_PRIMES) return 0;
    return crandall.PRIMES[idx];
}

pub export fn exact_crandall50_c(idx: usize) u64 {
    if (idx >= crandall.NUM_PRIMES) return 0;
    return crandall.CRANDALL_CS[idx];
}

pub export fn exact_fwht_inplace_mod50(s: usize, data: ?[*]u64, c: u64) ExactStatus {
    if (s >= @bitSizeOf(usize) or c == 0 or c >= crandall.ONE_50) return .invalid_arg;
    const ptr = data orelse return .invalid_arg;
    const n: usize = @as(usize, 1) << @intCast(s);
    crandall.fwhtInPlaceMod50(s, ptr[0..n], c);
    return .ok;
}

pub export fn exact_mul_mod_crandall50_batch(
    c: u64,
    p: u64,
    dst: ?[*]u64,
    a: ?[*]const u64,
    b: ?[*]const u64,
    len: usize,
) ExactStatus {
    if (c == 0 or c >= crandall.ONE_50 or p == 0 or p != crandall.ONE_50 - c) return .invalid_arg;
    if (len == 0) return .ok;
    const d_ptr = dst orelse return .invalid_arg;
    const a_ptr = a orelse return .invalid_arg;
    const b_ptr = b orelse return .invalid_arg;
    crandall.mulModCrandall50Batch(c, p, d_ptr[0..len], a_ptr[0..len], b_ptr[0..len]);
    return .ok;
}

pub export fn exact_add_mod50_batch(
    p: u64,
    dst: ?[*]u64,
    a: ?[*]const u64,
    b: ?[*]const u64,
    len: usize,
) ExactStatus {
    if (p == 0 or p >= crandall.ONE_50) return .invalid_arg;
    if (len == 0) return .ok;
    const d_ptr = dst orelse return .invalid_arg;
    const a_ptr = a orelse return .invalid_arg;
    const b_ptr = b orelse return .invalid_arg;
    crandall.addMod50Batch(p, d_ptr[0..len], a_ptr[0..len], b_ptr[0..len]);
    return .ok;
}

pub export fn exact_sub_mod50_batch(
    p: u64,
    dst: ?[*]u64,
    a: ?[*]const u64,
    b: ?[*]const u64,
    len: usize,
) ExactStatus {
    if (p == 0 or p >= crandall.ONE_50) return .invalid_arg;
    if (len == 0) return .ok;
    const d_ptr = dst orelse return .invalid_arg;
    const a_ptr = a orelse return .invalid_arg;
    const b_ptr = b orelse return .invalid_arg;
    crandall.subMod50Batch(p, d_ptr[0..len], a_ptr[0..len], b_ptr[0..len]);
    return .ok;
}

pub export fn exact_pair_conv4_prime_inplace(
    s: usize,
    prime_idx: usize,
    a0: ?[*]u64,
    a1: ?[*]u64,
    b0: ?[*]u64,
    b1: ?[*]u64,
    out_re: ?[*]u64,
    out_im: ?[*]u64,
) ExactStatus {
    if (s >= @bitSizeOf(usize) or prime_idx >= crandall.NUM_PRIMES) return .invalid_arg;
    const p_a0 = a0 orelse return .invalid_arg;
    const p_a1 = a1 orelse return .invalid_arg;
    const p_b0 = b0 orelse return .invalid_arg;
    const p_b1 = b1 orelse return .invalid_arg;
    const p_re = out_re orelse return .invalid_arg;
    const p_im = out_im orelse return .invalid_arg;
    const n: usize = @as(usize, 1) << @intCast(s);
    crandall.pairConv4ArrayPrimeInPlace(
        s,
        prime_idx,
        p_a0[0..n],
        p_a1[0..n],
        p_b0[0..n],
        p_b1[0..n],
        p_re[0..n],
        p_im[0..n],
    );
    return .ok;
}

pub export fn exact_pair_conv4_rns(
    s: usize,
    num_threads: usize,
    a0_all: ?[*]u64,
    a1_all: ?[*]u64,
    b0_all: ?[*]u64,
    b1_all: ?[*]u64,
    out_re_all: ?[*]u64,
    out_im_all: ?[*]u64,
) ExactStatus {
    if (s >= @bitSizeOf(usize) - 5) return .invalid_arg;
    const p_a0 = a0_all orelse return .invalid_arg;
    const p_a1 = a1_all orelse return .invalid_arg;
    const p_b0 = b0_all orelse return .invalid_arg;
    const p_b1 = b1_all orelse return .invalid_arg;
    const p_re = out_re_all orelse return .invalid_arg;
    const p_im = out_im_all orelse return .invalid_arg;
    const total = std.math.mul(usize, crandall.NUM_PRIMES, @as(usize, 1) << @intCast(s)) catch return .overflow;
    crandall.pairConv4ArrayRns(
        cAllocator(),
        s,
        num_threads,
        p_a0[0..total],
        p_a1[0..total],
        p_b0[0..total],
        p_b1[0..total],
        p_re[0..total],
        p_im[0..total],
    ) catch return .alloc_failed;
    return .ok;
}

pub export fn exact_garner_crt24_new() ?*ExactGarnerCrt24 {
    const alloc = cAllocator();
    const ptr = alloc.create(crandall.GarnerCrt24) catch return null;
    ptr.* = crandall.GarnerCrt24.init();
    return @ptrCast(ptr);
}

pub export fn exact_garner_crt24_free(crt: ?*ExactGarnerCrt24) void {
    const ptr: *crandall.GarnerCrt24 = @ptrCast(@alignCast(crt orelse return));
    cAllocator().destroy(ptr);
}

pub export fn exact_garner_crt24_decompose_i64(
    crt: ?*const ExactGarnerCrt24,
    value: i64,
    out_residues: ?[*]u64,
) ExactStatus {
    const ptr: *const crandall.GarnerCrt24 = @ptrCast(@alignCast(crt orelse return .invalid_arg));
    const dst = out_residues orelse return .invalid_arg;
    const res = ptr.decomposeSigned(@as(crandall.I1280, value));
    @memcpy(dst[0..crandall.NUM_PRIMES], &res);
    return .ok;
}

pub export fn exact_garner_crt24_reconstruct_i64(
    crt: ?*const ExactGarnerCrt24,
    residues: ?[*]const u64,
    out_value: ?*i64,
) ExactStatus {
    const ptr: *const crandall.GarnerCrt24 = @ptrCast(@alignCast(crt orelse return .invalid_arg));
    const src = residues orelse return .invalid_arg;
    const dst = out_value orelse return .invalid_arg;
    var arr: [crandall.NUM_PRIMES]u64 = undefined;
    @memcpy(&arr, src[0..crandall.NUM_PRIMES]);
    const val = ptr.reconstructSigned(&arr);
    dst.* = std.math.cast(i64, val) orelse return .overflow;
    return .ok;
}

pub export fn exact_garner_crt24_reconstruct_le_bytes(
    crt: ?*const ExactGarnerCrt24,
    residues: ?[*]const u64,
    out_bytes: ?[*]u8,
    out_len: usize,
    out_is_negative: ?*c_int,
) ExactStatus {
    const ptr: *const crandall.GarnerCrt24 = @ptrCast(@alignCast(crt orelse return .invalid_arg));
    const src = residues orelse return .invalid_arg;
    const dst = out_bytes orelse return .invalid_arg;
    if (out_len < 160) return .invalid_arg;
    var arr: [crandall.NUM_PRIMES]u64 = undefined;
    @memcpy(&arr, src[0..crandall.NUM_PRIMES]);
    const val = ptr.reconstructSigned(&arr);
    const neg = val < 0;
    var mag: crandall.U1280 = @abs(val);
    for (0..160) |i| {
        dst[i] = @truncate(mag);
        mag >>= 8;
    }
    if (out_is_negative) |flag| flag.* = if (neg) 1 else 0;
    return .ok;
}

// =============================================================================
// BinaryFuse8 Filter
// =============================================================================

pub export fn exact_splitmix64(x: u64) u64 {
    return bfuse.splitMix64(x);
}

pub export fn exact_bfuse8_estimate_bytes(n_keys: u64) u64 {
    return bfuse.estimateBytes(n_keys);
}

pub export fn exact_bfuse8_build(
    keys: ?[*]const u64,
    len: usize,
    out_filter: ?*?*ExactBfuse8,
) ExactStatus {
    const dst = out_filter orelse return .invalid_arg;
    dst.* = null;
    if (len < bfuse.MIN_KEYS) return .invalid_arg;
    const kptr = keys orelse return .invalid_arg;
    const alloc = cAllocator();
    const owned_opt = bfuse.BinaryFuse8.build(alloc, kptr[0..len]) catch |e| switch (e) {
        error.BfuseBuildFailed => return .build_failed,
        else => return .alloc_failed,
    };
    const owned = owned_opt orelse return .invalid_arg;
    const box = alloc.create(bfuse.OwnedBinaryFuse8) catch {
        var tmp = owned;
        tmp.deinit(alloc);
        return .alloc_failed;
    };
    box.* = owned;
    dst.* = @ptrCast(box);
    return .ok;
}

pub export fn exact_bfuse8_free(filter: ?*ExactBfuse8) void {
    const box: *bfuse.OwnedBinaryFuse8 = @ptrCast(@alignCast(filter orelse return));
    const alloc = cAllocator();
    box.deinit(alloc);
    alloc.destroy(box);
}

pub export fn exact_bfuse8_contains(filter: ?*const ExactBfuse8, key: u64) c_int {
    const box: *const bfuse.OwnedBinaryFuse8 = @ptrCast(@alignCast(filter orelse return 0));
    const view = box.view() orelse return 0;
    return if (view.contains(key)) 1 else 0;
}

pub export fn exact_bfuse8_bytes(filter: ?*const ExactBfuse8, out_len: ?*usize) ?[*]const u8 {
    const box: *const bfuse.OwnedBinaryFuse8 = @ptrCast(@alignCast(filter orelse return null));
    if (out_len) |ol| ol.* = box.bytes.len;
    return box.bytes.ptr;
}

pub export fn exact_bfuse8_contains_bytes(blob: ?[*]const u8, blob_len: usize, key: u64) c_int {
    const ptr = blob orelse return 0;
    const view = bfuse.BinaryFuse8View.fromBytes(ptr[0..blob_len]) orelse return 0;
    return if (view.contains(key)) 1 else 0;
}

// =============================================================================
// Lattice Reduction & Minimal Ellipse 2D
// =============================================================================

pub export fn exact_gauss_reduce_2d_i64(v0: ?*i64, v1: ?*i64) ExactStatus {
    const p0: *[2]i64 = @ptrCast(v0 orelse return .invalid_arg);
    const p1: *[2]i64 = @ptrCast(v1 orelse return .invalid_arg);
    lattice.gaussReduce2D(i64, p0, p1);
    return .ok;
}

pub export fn exact_lll_reduce_gram_i64_f64(
    dim: usize,
    basis: ?[*]i64,
    gram_opt: ?[*]const f64,
    delta: f64,
    max_steps: usize,
) ExactStatus {
    if (dim == 0) return .invalid_arg;
    const b_ptr = basis orelse return .invalid_arg;
    const n2 = std.math.mul(usize, dim, dim) catch return .overflow;
    const opts: lattice.LllOpts = .{
        .delta = if (delta > 0.25 and delta < 1.0) delta else lattice.DEFAULT_LOVASZ_DELTA,
        .max_steps = if (max_steps > 0) max_steps else lattice.DEFAULT_MAX_STEPS,
    };
    const gram_slice: ?[]const f64 = if (gram_opt) |gp| gp[0..n2] else null;
    lattice.lllReduceGramDynamic(cAllocator(), dim, b_ptr[0..n2], gram_slice, opts) catch return .alloc_failed;
    return .ok;
}

pub export fn exact_minimal_ellipse2d_init(
    a0: i64,
    b0: i64,
    a1: i64,
    b1: i64,
    m00: f64,
    m01: f64,
    m11: f64,
    target_half_area: f64,
    max_c0_half: usize,
    max_c1: usize,
    out: ?*ExactMinimalEllipse2D,
) ExactStatus {
    const dst = out orelse return .invalid_arg;
    if (!std.math.isFinite(m00) or !std.math.isFinite(m01) or !std.math.isFinite(m11) or !std.math.isFinite(target_half_area)) {
        return .invalid_arg;
    }
    if (!(m00 > 0.0) or !(m11 > 0.0) or !(target_half_area > 0.0)) {
        return .invalid_arg;
    }
    const det = m00 * m11 - m01 * m01;
    if (!std.math.isFinite(det) or !(det > 0.0)) {
        return .invalid_arg;
    }
    const e = ellipsoid.MinimalEllipse2D.init(a0, b0, a1, b1, m00, m01, m11, target_half_area, max_c0_half, max_c1);
    dst.* = .{
        .g00 = e.g00,
        .g01 = e.g01,
        .g11 = e.g11,
        .g11_perp = e.g11_perp,
        .shift_slope = e.shift_slope,
        .r_sq = e.r_sq,
        .c0_half = e.c0_half,
        .c1_max = e.c1_max,
    };
    return .ok;
}

pub export fn exact_minimal_ellipse2d_row_range(
    ell: ?*const ExactMinimalEllipse2D,
    c1: u32,
    c0_half_grid: usize,
    width: usize,
) ExactRowRange {
    const src = ell orelse return .{ .lo = 0, .hi = 0 };
    const e: ellipsoid.MinimalEllipse2D = .{
        .g00 = src.g00,
        .g01 = src.g01,
        .g11 = src.g11,
        .g11_perp = src.g11_perp,
        .shift_slope = src.shift_slope,
        .r_sq = src.r_sq,
        .c0_half = src.c0_half,
        .c1_max = src.c1_max,
    };
    const r = e.rowXRange(c1, c0_half_grid, width);
    return .{ .lo = r.lo, .hi = r.hi };
}

pub export fn exact_minimal_ellipse2d_contains(
    ell: ?*const ExactMinimalEllipse2D,
    c0: i64,
    c1: i64,
) c_int {
    const src = ell orelse return 0;
    const e: ellipsoid.MinimalEllipse2D = .{
        .g00 = src.g00,
        .g01 = src.g01,
        .g11 = src.g11,
        .g11_perp = src.g11_perp,
        .shift_slope = src.shift_slope,
        .r_sq = src.r_sq,
        .c0_half = src.c0_half,
        .c1_max = src.c1_max,
    };
    return if (e.contains(c0, c1)) 1 else 0;
}

// =============================================================================
// UndoGroupoidF2
// =============================================================================

pub export fn exact_undo_groupoid_f2_new(n_vars: usize) ?*ExactUndoGroupoidF2 {
    const alloc = cAllocator();
    const box = alloc.create(groupoid.UndoGroupoidF2) catch return null;
    box.* = groupoid.UndoGroupoidF2.init(alloc, n_vars) catch {
        alloc.destroy(box);
        return null;
    };
    return @ptrCast(box);
}

pub export fn exact_undo_groupoid_f2_free(g: ?*ExactUndoGroupoidF2) void {
    const box: *groupoid.UndoGroupoidF2 = @ptrCast(@alignCast(g orelse return));
    const alloc = cAllocator();
    box.deinit();
    alloc.destroy(box);
}

pub export fn exact_undo_groupoid_f2_push_level(g: ?*ExactUndoGroupoidF2, out_level: ?*usize) ExactStatus {
    const box: *groupoid.UndoGroupoidF2 = @ptrCast(@alignCast(g orelse return .invalid_arg));
    const lvl = box.pushLevel() catch return .alloc_failed;
    if (out_level) |ol| ol.* = lvl;
    return .ok;
}

pub export fn exact_undo_groupoid_f2_pop_level(g: ?*ExactUndoGroupoidF2) ExactStatus {
    const box: *groupoid.UndoGroupoidF2 = @ptrCast(@alignCast(g orelse return .invalid_arg));
    box.popLevel();
    return .ok;
}

pub export fn exact_undo_groupoid_f2_pop_to_level(g: ?*ExactUndoGroupoidF2, level: usize) ExactStatus {
    const box: *groupoid.UndoGroupoidF2 = @ptrCast(@alignCast(g orelse return .invalid_arg));
    if (level > box.decisionLevel()) return .invalid_arg;
    box.popToLevel(level);
    return .ok;
}

pub export fn exact_undo_groupoid_f2_add_xor2(
    g: ?*ExactUndoGroupoidF2,
    u: u32,
    v: u32,
    rel_parity: u8,
    reason: u32,
) ExactGroupoidOutcome {
    const box: *groupoid.UndoGroupoidF2 = @ptrCast(@alignCast(g orelse return .err));
    if (u >= box.varCount() or v >= box.varCount()) return .err;
    const outcome = box.addXor2(u, v, @truncate(rel_parity & 1), reason) catch return .err;
    return switch (outcome) {
        .merged => .merged,
        .pinned => .pinned,
        .consistent_cycle => .consistent_cycle,
        .holonomy_conflict => .holonomy_conflict,
        .pin_conflict => .pin_conflict,
    };
}

pub export fn exact_undo_groupoid_f2_pin(
    g: ?*ExactUndoGroupoidF2,
    u: u32,
    val: u8,
    reason: u32,
) ExactGroupoidOutcome {
    const box: *groupoid.UndoGroupoidF2 = @ptrCast(@alignCast(g orelse return .err));
    if (u >= box.varCount()) return .err;
    const outcome = box.pin(u, @truncate(val & 1), reason) catch return .err;
    return switch (outcome) {
        .merged => .merged,
        .pinned => .pinned,
        .consistent_cycle => .consistent_cycle,
        .holonomy_conflict => .holonomy_conflict,
        .pin_conflict => .pin_conflict,
    };
}

pub export fn exact_undo_groupoid_f2_find(
    g: ?*const ExactUndoGroupoidF2,
    u: u32,
    out: ?*ExactFindResult,
) ExactStatus {
    const box: *const groupoid.UndoGroupoidF2 = @ptrCast(@alignCast(g orelse return .invalid_arg));
    const dst = out orelse return .invalid_arg;
    if (u >= box.varCount()) return .invalid_arg;
    const res = box.find(u);
    dst.* = .{ .root = res.root, .parity = res.parity, ._pad = .{ 0, 0, 0 }, .depth = res.depth };
    return .ok;
}

pub export fn exact_undo_groupoid_f2_resolve(g: ?*const ExactUndoGroupoidF2, u: u32) c_int {
    const box: *const groupoid.UndoGroupoidF2 = @ptrCast(@alignCast(g orelse return -1));
    if (u >= box.varCount()) return -1;
    const val = box.resolve(u) orelse return -1;
    return @intCast(val);
}

pub export fn exact_undo_groupoid_f2_collect_reasons(
    g: ?*const ExactUndoGroupoidF2,
    u: u32,
    v: u32,
    out_reasons: ?[*]u32,
    cap: usize,
    out_count: ?*usize,
) ExactStatus {
    const box: *const groupoid.UndoGroupoidF2 = @ptrCast(@alignCast(g orelse return .invalid_arg));
    if (u >= box.varCount() or v >= box.varCount()) return .invalid_arg;
    const alloc = cAllocator();
    var list: std.ArrayListUnmanaged(u32) = .empty;
    defer list.deinit(alloc);
    const connected = box.collectTreeReasons(alloc, u, v, &list) catch return .alloc_failed;
    if (!connected) {
        if (out_count) |oc| oc.* = 0;
        return .invalid_arg;
    }
    if (out_count) |oc| oc.* = list.items.len;
    if (out_reasons) |dst| {
        const to_copy = @min(cap, list.items.len);
        @memcpy(dst[0..to_copy], list.items[0..to_copy]);
    }
    return .ok;
}

// =============================================================================
// DSP Suite C ABI (`exact_dsp_*`)
// =============================================================================

inline fn toCf32SliceConst(ptr: [*]const ExactComplexF32, len: usize) []const dsp.Cf32 {
    const p: [*]const dsp.Cf32 = @ptrCast(ptr);
    return p[0..len];
}

inline fn toCf32Slice(ptr: [*]ExactComplexF32, len: usize) []dsp.Cf32 {
    const p: [*]dsp.Cf32 = @ptrCast(ptr);
    return p[0..len];
}

fn mapAccuracy(a: ExactDspAccuracy) dsp.Accuracy {
    return switch (a) {
        .fast => .fast,
        else => .exact,
    };
}

pub export fn exact_dsp_fft_plan_f32_new(n: usize) ?*ExactFftPlanF32 {
    if (n == 0 or n > (std.math.maxInt(usize) / 8)) return null;
    const alloc = cAllocator();
    const box = alloc.create(dsp.fft.FftPlan(f32)) catch return null;
    box.* = dsp.fft.FftPlan(f32).init(alloc, n) catch {
        alloc.destroy(box);
        return null;
    };
    return @ptrCast(box);
}

pub export fn exact_dsp_fft_plan_f32_free(plan: ?*ExactFftPlanF32) void {
    const box: *dsp.fft.FftPlan(f32) = @ptrCast(@alignCast(plan orelse return));
    const alloc = cAllocator();
    box.deinit(alloc);
    alloc.destroy(box);
}

pub export fn exact_dsp_fft_plan_f32_scratch_len(n: usize) usize {
    if (n == 0 or n > (std.math.maxInt(usize) / 8)) return 0;
    return dsp.fft.FftPlan(f32).scratchLen(n);
}

pub export fn exact_dsp_fft_f32_forward(
    plan: ?*const ExactFftPlanF32,
    dst: ?[*]ExactComplexF32,
    src: ?[*]const ExactComplexF32,
    scratch: ?[*]ExactComplexF32,
    scratch_len: usize,
) ExactStatus {
    const p: *const dsp.fft.FftPlan(f32) = @ptrCast(@alignCast(plan orelse return .invalid_arg));
    const d_ptr = dst orelse return .invalid_arg;
    const s_ptr = src orelse return .invalid_arg;
    const need = dsp.fft.FftPlan(f32).scratchLen(p.n);
    if (need > 0 and (scratch == null or scratch_len < need)) return .invalid_arg;
    const scr: []dsp.Cf32 = if (need == 0) &.{} else toCf32Slice(scratch.?, scratch_len);
    p.forward(toCf32Slice(d_ptr, p.n), toCf32SliceConst(s_ptr, p.n), scr);
    return .ok;
}

pub export fn exact_dsp_fft_f32_inverse(
    plan: ?*const ExactFftPlanF32,
    dst: ?[*]ExactComplexF32,
    src: ?[*]const ExactComplexF32,
    scratch: ?[*]ExactComplexF32,
    scratch_len: usize,
) ExactStatus {
    const p: *const dsp.fft.FftPlan(f32) = @ptrCast(@alignCast(plan orelse return .invalid_arg));
    const d_ptr = dst orelse return .invalid_arg;
    const s_ptr = src orelse return .invalid_arg;
    const need = dsp.fft.FftPlan(f32).scratchLen(p.n);
    if (need > 0 and (scratch == null or scratch_len < need)) return .invalid_arg;
    const scr: []dsp.Cf32 = if (need == 0) &.{} else toCf32Slice(scratch.?, scratch_len);
    p.inverse(toCf32Slice(d_ptr, p.n), toCf32SliceConst(s_ptr, p.n), scr);
    return .ok;
}

pub export fn exact_dsp_vec_add_f32(dst: ?[*]f32, a: ?[*]const f32, b: ?[*]const f32, len: usize) ExactStatus {
    if (len == 0) return .ok;
    const dp = dst orelse return .invalid_arg;
    const ap = a orelse return .invalid_arg;
    const bp = b orelse return .invalid_arg;
    dsp.vec.add(f32, dp[0..len], ap[0..len], bp[0..len]);
    return .ok;
}

pub export fn exact_dsp_vec_fma_f32(
    dst: ?[*]f32,
    a: ?[*]const f32,
    b: ?[*]const f32,
    c: ?[*]const f32,
    len: usize,
) ExactStatus {
    if (len == 0) return .ok;
    const dp = dst orelse return .invalid_arg;
    const ap = a orelse return .invalid_arg;
    const bp = b orelse return .invalid_arg;
    const cp = c orelse return .invalid_arg;
    dsp.vec.fma(f32, dp[0..len], ap[0..len], bp[0..len], cp[0..len]);
    return .ok;
}

pub export fn exact_dsp_complex_mul_f32(
    dst: ?[*]ExactComplexF32,
    a: ?[*]const ExactComplexF32,
    b: ?[*]const ExactComplexF32,
    len: usize,
) ExactStatus {
    if (len == 0) return .ok;
    const dp = dst orelse return .invalid_arg;
    const ap = a orelse return .invalid_arg;
    const bp = b orelse return .invalid_arg;
    dsp.vec.complexMul(f32, toCf32Slice(dp, len), toCf32SliceConst(ap, len), toCf32SliceConst(bp, len));
    return .ok;
}

pub export fn exact_dsp_complex_mul_conj_f32(
    dst: ?[*]ExactComplexF32,
    a: ?[*]const ExactComplexF32,
    b: ?[*]const ExactComplexF32,
    len: usize,
) ExactStatus {
    if (len == 0) return .ok;
    const dp = dst orelse return .invalid_arg;
    const ap = a orelse return .invalid_arg;
    const bp = b orelse return .invalid_arg;
    dsp.vec.complexMulConj(f32, toCf32Slice(dp, len), toCf32SliceConst(ap, len), toCf32SliceConst(bp, len));
    return .ok;
}

pub export fn exact_dsp_complex_mag_sq_f32(dst: ?[*]f32, src: ?[*]const ExactComplexF32, len: usize) ExactStatus {
    if (len == 0) return .ok;
    const dp = dst orelse return .invalid_arg;
    const sp = src orelse return .invalid_arg;
    dsp.vec.complexMagSq(f32, dp[0..len], toCf32SliceConst(sp, len));
    return .ok;
}

pub export fn exact_dsp_power_stats_f32(
    src: ?[*]const ExactComplexF32,
    len: usize,
    out: ?*ExactPowerStatsF32,
) ExactStatus {
    const dst = out orelse return .invalid_arg;
    if (len == 0) {
        dst.* = .{ .total_power = 0, .mean_power = 0, .max_power = 0, ._pad = 0, .argmax = 0 };
        return .ok;
    }
    const sp = src orelse return .invalid_arg;
    const r = dsp.fused.powerStats(f32, toCf32SliceConst(sp, len));
    dst.* = .{
        .total_power = r.total_power,
        .mean_power = r.mean_power,
        .max_power = r.max_power,
        ._pad = 0,
        .argmax = r.argmax,
    };
    return .ok;
}

pub export fn exact_dsp_spectrum_f32(
    plan: ?*const ExactFftPlanF32,
    dst_db: ?[*]f32,
    src: ?[*]const ExactComplexF32,
    window_opt: ?[*]const f32,
    scale_power: f32,
    floor_power: f32,
    do_shift: c_int,
    accuracy: ExactDspAccuracy,
    scratch: ?[*]ExactComplexF32,
    scratch_len: usize,
) ExactStatus {
    const p: *const dsp.fft.FftPlan(f32) = @ptrCast(@alignCast(plan orelse return .invalid_arg));
    const dp = dst_db orelse return .invalid_arg;
    const sp = src orelse return .invalid_arg;
    if (!std.math.isFinite(scale_power) or !(scale_power > 0.0)) return .invalid_arg;
    if (!std.math.isFinite(floor_power) or !(floor_power > 0.0)) return .invalid_arg;
    const need = std.math.add(usize, p.n, dsp.fft.FftPlan(f32).scratchLen(p.n)) catch return .invalid_arg;
    if (scratch == null or scratch_len < need) return .invalid_arg;
    const w_opt: ?[]const f32 = if (window_opt) |wp| wp[0..p.n] else null;
    dsp.fused.spectrum(
        f32,
        p,
        dp[0..p.n],
        toCf32SliceConst(sp, p.n),
        w_opt,
        scale_power,
        floor_power,
        if (do_shift != 0) .centered else .standard,
        mapAccuracy(accuracy),
        toCf32Slice(scratch.?, scratch_len),
    );
    return .ok;
}

pub export fn exact_dsp_percentiles_two_f32(
    src: ?[*]const f32,
    len: usize,
    q_lo: f64,
    q_hi: f64,
    scratch: ?[*]f32,
    out_lo: ?*f32,
    out_hi: ?*f32,
) ExactStatus {
    if (len == 0) return .invalid_arg;
    if (!std.math.isFinite(q_lo) or q_lo < 0.0 or q_lo > 1.0) return .invalid_arg;
    if (!std.math.isFinite(q_hi) or q_hi < 0.0 or q_hi > 1.0) return .invalid_arg;
    const sp = src orelse return .invalid_arg;
    const scr = scratch orelse return .invalid_arg;
    const dlo = out_lo orelse return .invalid_arg;
    const dhi = out_hi orelse return .invalid_arg;
    const r = dsp.spectral.percentilesTwo(f32, sp[0..len], q_lo, q_hi, scr[0..len]) orelse return .invalid_arg;
    dlo.* = r.lo;
    dhi.* = r.hi;
    return .ok;
}

pub export fn exact_dsp_threshold_runs_f32(
    out_runs: ?[*]ExactThresholdRunF32,
    max_runs: usize,
    src: ?[*]const f32,
    len: usize,
    threshold: f32,
    out_count: ?*usize,
) ExactStatus {
    const oc = out_count orelse return .invalid_arg;
    if (len == 0 or max_runs == 0) {
        oc.* = 0;
        return .ok;
    }
    const rp = out_runs orelse return .invalid_arg;
    const sp = src orelse return .invalid_arg;
    const data = sp[0..len];
    var run_count: usize = 0;
    var i: usize = 0;
    while (i < data.len and run_count < max_runs) {
        if (data[i] > threshold) {
            const start = i;
            var peak_idx = i;
            var peak_val = data[i];
            i += 1;
            while (i < data.len and data[i] > threshold) : (i += 1) {
                if (data[i] > peak_val) {
                    peak_val = data[i];
                    peak_idx = i;
                }
            }
            rp[run_count] = .{
                .start = start,
                .len = i - start,
                .peak_index = peak_idx,
                .peak_value = peak_val,
                ._pad = 0,
            };
            run_count += 1;
        } else {
            i += 1;
        }
    }
    oc.* = run_count;
    return .ok;
}

pub export fn exact_dsp_dechirp_fft_peak_f32(
    plan: ?*const ExactFftPlanF32,
    signal: ?[*]const ExactComplexF32,
    ref_chirp: ?[*]const ExactComplexF32,
    scratch: ?[*]ExactComplexF32,
    scratch_len: usize,
    out: ?*ExactDechirpPeakF32,
) ExactStatus {
    const p: *const dsp.fft.FftPlan(f32) = @ptrCast(@alignCast(plan orelse return .invalid_arg));
    const sig = signal orelse return .invalid_arg;
    const ref = ref_chirp orelse return .invalid_arg;
    const dst = out orelse return .invalid_arg;
    const need = std.math.add(usize, p.n, dsp.fft.FftPlan(f32).scratchLen(p.n)) catch return .invalid_arg;
    if (scratch == null or scratch_len < need) return .invalid_arg;
    const r = dsp.fused.dechirpFftPeak(
        f32,
        p,
        toCf32SliceConst(sig, p.n),
        toCf32SliceConst(ref, p.n),
        toCf32Slice(scratch.?, scratch_len),
    );
    dst.* = .{
        .peak_bin = r.peak_bin,
        .sub_bin_delta = r.sub_bin_delta,
        .peak_power = r.peak_power,
        .mean_power = r.mean_power,
    };
    return .ok;
}

pub export fn exact_dsp_fm_discriminator_f32(
    dst: ?[*]f32,
    src: ?[*]const ExactComplexF32,
    len: usize,
    prev_state: ?*ExactComplexF32,
    gain: f32,
    accuracy: ExactDspAccuracy,
) ExactStatus {
    if (!std.math.isFinite(gain)) return .invalid_arg;
    if (len == 0) return .ok;
    const dp = dst orelse return .invalid_arg;
    const sp = src orelse return .invalid_arg;
    const ps = prev_state orelse return .invalid_arg;
    var st = dsp.Cf32.init(ps.re, ps.im);
    dsp.fused.fmDiscriminator(f32, dp[0..len], toCf32SliceConst(sp, len), &st, gain, mapAccuracy(accuracy));
    ps.* = .{ .re = st.re, .im = st.im };
    return .ok;
}

pub export fn exact_dsp_correlate_normalized_f32(
    x: ?[*]const ExactComplexF32,
    y: ?[*]const ExactComplexF32,
    len: usize,
    min_energy: f64,
    out: ?*ExactNormCorrF32,
) ExactStatus {
    const dst = out orelse return .invalid_arg;
    if (!std.math.isFinite(min_energy) or min_energy < 0.0) return .invalid_arg;
    if (len == 0) {
        dst.* = .{ .re = 0, .im = 0, .magnitude = 0, ._pad = 0, .energy_x = 0, .energy_y = 0 };
        return .ok;
    }
    const xp = x orelse return .invalid_arg;
    const yp = y orelse return .invalid_arg;
    const r = dsp.fused.correlateNormalizedSingle(f32, toCf32SliceConst(xp, len), toCf32SliceConst(yp, len), min_energy);
    dst.* = .{
        .re = r.value.re,
        .im = r.value.im,
        .magnitude = r.magnitude,
        ._pad = 0,
        .energy_x = r.energy_x,
        .energy_y = r.energy_y,
    };
    return .ok;
}

pub export fn exact_dsp_iq_convert_f32(
    dst: ?[*]ExactComplexF32,
    dst_len: usize,
    raw_bytes: ?[*]const u8,
    raw_len: usize,
    format: ExactIqFormat,
    gain: f32,
    out_written: ?*usize,
) ExactStatus {
    const ow = out_written orelse return .invalid_arg;
    if (!std.math.isFinite(gain)) return .invalid_arg;
    const fmt: dsp.fused.IqFormat = switch (format) {
        .u8_interleaved => .u8_interleaved,
        .i8_interleaved => .i8_interleaved,
        .i16_le_interleaved => .i16_le_interleaved,
        .packed_12bit_le => .packed_12bit_le,
        _ => return .invalid_arg,
    };
    if (dst_len == 0 or raw_len == 0) {
        ow.* = 0;
        return .ok;
    }
    const dp = dst orelse return .invalid_arg;
    const rp = raw_bytes orelse return .invalid_arg;
    ow.* = dsp.fused.iqConvert(f32, toCf32Slice(dp, dst_len), rp[0..raw_len], fmt, gain, null);
    return .ok;
}

pub export fn exact_dsp_window_hann_f32(dst: ?[*]f32, len: usize, periodic: c_int) ExactStatus {
    if (len == 0) return .ok;
    const dp = dst orelse return .invalid_arg;
    dsp.window.hann(f32, dp[0..len], if (periodic != 0) .periodic else .symmetric);
    return .ok;
}

pub export fn exact_dsp_window_kaiser_f32(dst: ?[*]f32, len: usize, beta: f64, periodic: c_int) ExactStatus {
    if (!std.math.isFinite(beta) or beta < 0.0) return .invalid_arg;
    if (len == 0) return .ok;
    const dp = dst orelse return .invalid_arg;
    dsp.window.kaiser(f32, dp[0..len], beta, if (periodic != 0) .periodic else .symmetric);
    return .ok;
}

pub export fn exact_dsp_bessel_i0(x: f64) f64 {
    return dsp.window.besselI0(x);
}

test "c_api: round-trip smoke check across CPU, Crandall-50, BFuse8, LLL, and UndoGroupoidF2" {
    try std.testing.expect(std.mem.eql(u8, std.mem.span(exact_version()), libexact.version));

    var feats: ExactCpuFeatures = undefined;
    try std.testing.expectEqual(ExactStatus.ok, exact_detect_cpu_features(&feats));
    try std.testing.expect(feats.best_simd_bits >= 64);

    var topo: ExactCpuTopology = undefined;
    try std.testing.expectEqual(ExactStatus.ok, exact_detect_cpu_topology(&topo));
    try std.testing.expect(topo.physical_cores >= 1);

    var spec: ExactCpuArchSpec = undefined;
    try std.testing.expectEqual(ExactStatus.ok, exact_detect_host_arch_spec(&spec));
    try std.testing.expect(spec.simd_width_bits >= 64);

    // Crandall-50 CRT
    const crt = exact_garner_crt24_new().?;
    defer exact_garner_crt24_free(crt);
    var res: [crandall.NUM_PRIMES]u64 = undefined;
    try std.testing.expectEqual(ExactStatus.ok, exact_garner_crt24_decompose_i64(crt, -123456789012345, &res));
    var back: i64 = 0;
    try std.testing.expectEqual(ExactStatus.ok, exact_garner_crt24_reconstruct_i64(crt, &res, &back));
    try std.testing.expectEqual(@as(i64, -123456789012345), back);

    // BinaryFuse8
    var keys: [64]u64 = undefined;
    for (0..64) |i| keys[i] = exact_splitmix64(@intCast(i + 1));
    var filt: ?*ExactBfuse8 = null;
    try std.testing.expectEqual(ExactStatus.ok, exact_bfuse8_build(&keys, keys.len, &filt));
    defer exact_bfuse8_free(filt);
    for (keys) |k| try std.testing.expectEqual(@as(c_int, 1), exact_bfuse8_contains(filt, k));

    // UndoGroupoidF2
    const g = exact_undo_groupoid_f2_new(4).?;
    defer exact_undo_groupoid_f2_free(g);
    try std.testing.expectEqual(ExactGroupoidOutcome.merged, exact_undo_groupoid_f2_add_xor2(g, 0, 1, 1, 7));
    try std.testing.expectEqual(ExactGroupoidOutcome.pinned, exact_undo_groupoid_f2_pin(g, 1, 1, 8));
    try std.testing.expectEqual(@as(c_int, 0), exact_undo_groupoid_f2_resolve(g, 0));

    // Out-of-range C enum integers and null pointers must never panic or invoke UB.
    const bad_isa: ExactCpuIsa = @fromBackingInt(@intCast(999));
    try std.testing.expectEqualStrings("unknown", std.mem.span(exact_isa_name(bad_isa)));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_detect_cpu_features(null));
    try std.testing.expectEqual(@as(c_int, 0), exact_bfuse8_contains(null, 42));
}

test "c_api: DSP runtime parameter validation and FFT length overflow guards" {
    const nan_f32 = std.math.nan(f32);
    const inf_f32 = std.math.inf(f32);
    const nan_f64 = std.math.nan(f64);
    const inf_f64 = std.math.inf(f64);

    // 1. FFT plan / scratch length overflow guards
    const huge = std.math.maxInt(usize);
    try std.testing.expectEqual(@as(usize, 0), exact_dsp_fft_plan_f32_scratch_len(0));
    try std.testing.expectEqual(@as(usize, 0), exact_dsp_fft_plan_f32_scratch_len(huge));
    try std.testing.expectEqual(@as(usize, 0), exact_dsp_fft_plan_f32_scratch_len((huge / 8) + 1));
    try std.testing.expect(exact_dsp_fft_plan_f32_new(0) == null);
    try std.testing.expect(exact_dsp_fft_plan_f32_new(huge) == null);
    try std.testing.expect(exact_dsp_fft_plan_f32_new((huge / 8) + 1) == null);

    // 2. exact_dsp_percentiles_two_f32 rejects out-of-range / non-finite quantiles
    const p_in = [_]f32{ 1.0, 2.0, 3.0 };
    var p_scr: [3]f32 = undefined;
    var p_lo: f32 = 0;
    var p_hi: f32 = 0;
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_percentiles_two_f32(&p_in, 3, -0.1, 0.5, &p_scr, &p_lo, &p_hi));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_percentiles_two_f32(&p_in, 3, 0.0, 2.0, &p_scr, &p_lo, &p_hi));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_percentiles_two_f32(&p_in, 3, nan_f64, 0.5, &p_scr, &p_lo, &p_hi));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_percentiles_two_f32(&p_in, 3, 0.5, inf_f64, &p_scr, &p_lo, &p_hi));
    try std.testing.expectEqual(ExactStatus.ok, exact_dsp_percentiles_two_f32(&p_in, 3, 0.0, 1.0, &p_scr, &p_lo, &p_hi));
    try std.testing.expectEqual(@as(f32, 1.0), p_lo);
    try std.testing.expectEqual(@as(f32, 3.0), p_hi);

    // 3. exact_dsp_spectrum_f32 rejects non-positive / non-finite scale_power & floor_power
    const plan = exact_dsp_fft_plan_f32_new(8).?;
    defer exact_dsp_fft_plan_f32_free(plan);
    const sig8: [8]ExactComplexF32 = @splat(.{ .re = 1.0, .im = 0.0 });
    var db8: [8]f32 = undefined;
    var scr8: [32]ExactComplexF32 = undefined;
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_spectrum_f32(plan, &db8, &sig8, null, 0.0, 1e-12, 0, .exact, &scr8, scr8.len));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_spectrum_f32(plan, &db8, &sig8, null, -1.0, 1e-12, 0, .exact, &scr8, scr8.len));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_spectrum_f32(plan, &db8, &sig8, null, nan_f32, 1e-12, 0, .exact, &scr8, scr8.len));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_spectrum_f32(plan, &db8, &sig8, null, inf_f32, 1e-12, 0, .exact, &scr8, scr8.len));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_spectrum_f32(plan, &db8, &sig8, null, 1.0, 0.0, 0, .exact, &scr8, scr8.len));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_spectrum_f32(plan, &db8, &sig8, null, 1.0, nan_f32, 0, .exact, &scr8, scr8.len));

    // 4. exact_dsp_iq_convert_f32 rejects non-finite gain
    const raw_iq = [_]u8{ 128, 128, 255, 0 };
    var iq_dst: [2]ExactComplexF32 = undefined;
    var written: usize = 0;
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_iq_convert_f32(&iq_dst, 2, &raw_iq, 4, .u8_interleaved, nan_f32, &written));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_iq_convert_f32(&iq_dst, 2, &raw_iq, 4, .u8_interleaved, inf_f32, &written));

    // 5. exact_dsp_window_kaiser_f32 rejects negative / non-finite beta
    var w3: [3]f32 = undefined;
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_window_kaiser_f32(&w3, 3, -1.0, 0));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_window_kaiser_f32(&w3, 3, nan_f64, 0));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_window_kaiser_f32(&w3, 3, inf_f64, 0));
    try std.testing.expectEqual(ExactStatus.ok, exact_dsp_window_kaiser_f32(&w3, 3, 710.0, 0));
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), w3[1], 1e-6);

    // 6. exact_dsp_correlate_normalized_f32 rejects negative / non-finite min_energy
    var corr_out: ExactNormCorrF32 = undefined;
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_correlate_normalized_f32(&sig8, &sig8, 8, -1.0, &corr_out));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_correlate_normalized_f32(&sig8, &sig8, 8, nan_f64, &corr_out));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_correlate_normalized_f32(&sig8, &sig8, 8, inf_f64, &corr_out));

    // 7. exact_dsp_fm_discriminator_f32 rejects non-finite gain
    var fm_dst: [8]f32 = undefined;
    var prev_fm: ExactComplexF32 = .{ .re = 1.0, .im = 0.0 };
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_fm_discriminator_f32(&fm_dst, &sig8, 8, &prev_fm, nan_f32, .exact));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_dsp_fm_discriminator_f32(&fm_dst, &sig8, 8, &prev_fm, inf_f32, .fast));

    // 8. exact_minimal_ellipse2d_init rejects non-finite, non-SPD, and non-positive target_half_area
    var ell: ExactMinimalEllipse2D = undefined;
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_minimal_ellipse2d_init(1, 0, 0, 1, nan_f64, 0, 1, 10, 32, 32, &ell));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_minimal_ellipse2d_init(1, 0, 0, 1, inf_f64, 0, 1, 10, 32, 32, &ell));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_minimal_ellipse2d_init(1, 0, 0, 1, 0, 0, 1, 10, 32, 32, &ell));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_minimal_ellipse2d_init(1, 0, 0, 1, 1, 0, -1, 10, 32, 32, &ell));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_minimal_ellipse2d_init(1, 0, 0, 1, 1, 1, 1, 10, 32, 32, &ell));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_minimal_ellipse2d_init(1, 0, 0, 1, 1, 2, 1, 10, 32, 32, &ell));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_minimal_ellipse2d_init(1, 0, 0, 1, 1, 0, 1, 0, 32, 32, &ell));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_minimal_ellipse2d_init(1, 0, 0, 1, 1, 0, 1, -5, 32, 32, &ell));
    try std.testing.expectEqual(ExactStatus.invalid_arg, exact_minimal_ellipse2d_init(1, 0, 0, 1, 1, 0, 1, nan_f64, 32, 32, &ell));
    try std.testing.expectEqual(ExactStatus.ok, exact_minimal_ellipse2d_init(1, 0, 0, 1, 1, 0, 1, 10, 32, 32, &ell));

    // 9. exact_dsp_power_stats_f32 & exact_dsp_dechirp_fft_peak_f32 multi-block lower-half peak & f32 scaling
    inline for (.{ 8, 16 }) |blk_len| {
        var cbuf: [2 * blk_len]ExactComplexF32 = undefined;
        for (0..cbuf.len) |i| cbuf[i] = .{ .re = 1.0, .im = 0.0 };
        cbuf[blk_len / 2] = .{ .re = 50.0, .im = 0.0 };
        cbuf[blk_len] = .{ .re = 100.0, .im = 0.0 };
        var cps: ExactPowerStatsF32 = undefined;
        try std.testing.expectEqual(ExactStatus.ok, exact_dsp_power_stats_f32(&cbuf, cbuf.len, &cps));
        try std.testing.expectEqual(@as(usize, blk_len), cps.argmax);
        try std.testing.expectApproxEqAbs(@as(f32, 10000.0), cps.max_power, 1e-2);
    }

    const plan16 = exact_dsp_fft_plan_f32_new(16).?;
    defer exact_dsp_fft_plan_f32_free(plan16);
    var sig16: [16]ExactComplexF32 = undefined;
    const ref16: [16]ExactComplexF32 = @splat(.{ .re = 1.0, .im = 0.0 });
    for (0..16) |k| {
        const a4 = std.math.tau * 4.0 * @as(f64, @floatFromInt(k)) / 16.0;
        const a8 = std.math.tau * 8.0 * @as(f64, @floatFromInt(k)) / 16.0;
        sig16[k] = .{
            .re = @floatCast(50.0 * @cos(a4) + 100.0 * @cos(a8)),
            .im = @floatCast(50.0 * @sin(a4) + 100.0 * @sin(a8)),
        };
    }
    var scr16: [128]ExactComplexF32 = undefined;
    var peak16: ExactDechirpPeakF32 = undefined;
    try std.testing.expectEqual(ExactStatus.ok, exact_dsp_dechirp_fft_peak_f32(plan16, &sig16, &ref16, &scr16, scr16.len, &peak16));
    try std.testing.expectEqual(@as(usize, 8), peak16.peak_bin);
    try std.testing.expectApproxEqRel(@as(f32, 2.56e6), peak16.peak_power, 1e-4);

    // Large f32 spectrum (1e20) produces finite 400 dB instead of +inf
    const big8: [8]ExactComplexF32 = @splat(.{ .re = 1e20, .im = 0.0 });
    try std.testing.expectEqual(ExactStatus.ok, exact_dsp_spectrum_f32(plan, &db8, &big8, null, 1.0 / 64.0, 1e-12, 0, .exact, &scr8, scr8.len));
    try std.testing.expect(std.math.isFinite(db8[0]));
    try std.testing.expectApproxEqAbs(@as(f32, 400.0), db8[0], 1e-3);
}
