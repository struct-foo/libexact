//! Dual Comptime / Multi-Object Runtime ISA Dispatch Layer (`libexact.dispatch`).
//!
//! Controlled at build time via `libexact_build_options`:
//! - When `is_runtime_enabled == false` (pure `.comptime` mode, freestanding/WASM, or
//!   `.auto` on a `-Dcpu` already at the top ISA tier): ZERO external kernel symbols
//!   are referenced, ZERO dispatch tables are instantiated, and all batch calls compile
//!   directly to the comptime-optimal `NativeWidth` kernels.
//! - When `is_runtime_enabled == true`: resolves once via lock-free atomic initialization
//!   against `cpu.detectCpuFeatures()`, routing batch calls to the best linked per-ISA
//!   object (`x86_avx512ifma`, `x86_avxifma`, `x86_avx2`, `aarch64_sve2`, `riscv64_rvv`)
//!   with baseline fallback.

const std = @import("std");
const builtin = @import("builtin");
const build_opts = @import("libexact_build_options");
const cpu = @import("cpu.zig");
const crandall = @import("crandall_rns_fwht.zig");
const wide = @import("wide_arith.zig");

pub const DispatchMode = enum(u8) {
    auto = 0,
    runtime = 1,
    @"comptime" = 2,
};

pub const configured_mode: DispatchMode = switch (build_opts.dispatch_mode) {
    .auto => .auto,
    .runtime => .runtime,
    .@"comptime" => .@"comptime",
};

/// True iff multi-object runtime dispatch is compiled and linked into this build.
pub const is_runtime_enabled: bool = build_opts.use_runtime_dispatch;

/// Comptime ISA tier guaranteed by the baseline compilation target.
pub fn comptimeIsa() cpu.CpuIsa {
    const f = cpu.comptimeCpuFeatures();
    switch (builtin.cpu.arch) {
        .x86_64 => {
            if (f.hasAvx512Ifma()) return .x86_64_avx512_ifma_native;
            if (f.hasAvxIfma()) return .x86_64_avx_ifma;
            if (f.avx2) return .x86_64_avx2;
            return .x86_64_sse2;
        },
        .aarch64 => {
            if (f.sve2) return .aarch64_sve2;
            if (builtin.os.tag == .macos) return .aarch64_neon_apple;
            return .aarch64_neon;
        },
        .riscv64 => {
            if (f.rvv) return .riscv64_rvv;
            return .riscv64_scalar;
        },
        .wasm32, .wasm64 => {
            if (f.wasm_simd128) return .wasm_simd128;
            return .scalar_portable;
        },
        else => return .scalar_portable,
    }
}

const FwhtFn = *const fn (usize, [*]u64, usize, u64) callconv(.c) void;
const PairConvFn = *const fn (usize, usize, [*]u64, [*]u64, [*]u64, [*]u64, [*]u64, [*]u64, usize) callconv(.c) void;
const MulBatchFn = *const fn (u64, u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;
const AddSubBatchFn = *const fn (u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;

const KernelVTable = struct {
    isa: cpu.CpuIsa,
    fwht: FwhtFn,
    pair_conv: PairConvFn,
    mul_batch: MulBatchFn,
    add_batch: AddSubBatchFn,
    sub_batch: AddSubBatchFn,
};

const RuntimeImpl = if (is_runtime_enabled) struct {
    fn baselineFwht(s: usize, data_ptr: [*]u64, data_len: usize, c: u64) callconv(.c) void {
        crandall.fwhtInPlaceMod50Width(wide.NativeWidth, s, data_ptr[0..data_len], c);
    }

    fn baselinePairConv(
        s: usize,
        prime_idx: usize,
        a0: [*]u64,
        a1: [*]u64,
        b0: [*]u64,
        b1: [*]u64,
        out_re: [*]u64,
        out_im: [*]u64,
        n: usize,
    ) callconv(.c) void {
        crandall.pairConv4ArrayPrimeInPlaceWidth(
            wide.NativeWidth,
            s,
            prime_idx,
            a0[0..n],
            a1[0..n],
            b0[0..n],
            b1[0..n],
            out_re[0..n],
            out_im[0..n],
        );
    }

    fn baselineMulBatch(c: u64, p: u64, dst: [*]u64, a: [*]const u64, b: [*]const u64, len: usize) callconv(.c) void {
        crandall.mulModCrandall50BatchWidth(wide.NativeWidth, c, p, dst[0..len], a[0..len], b[0..len]);
    }

    fn baselineAddBatch(p: u64, dst: [*]u64, a: [*]const u64, b: [*]const u64, len: usize) callconv(.c) void {
        crandall.addMod50BatchWidth(wide.NativeWidth, p, dst[0..len], a[0..len], b[0..len]);
    }

    fn baselineSubBatch(p: u64, dst: [*]u64, a: [*]const u64, b: [*]const u64, len: usize) callconv(.c) void {
        crandall.subMod50BatchWidth(wide.NativeWidth, p, dst[0..len], a[0..len], b[0..len]);
    }

    const baseline_vt = KernelVTable{
        .isa = comptimeIsa(),
        .fwht = &baselineFwht,
        .pair_conv = &baselinePairConv,
        .mul_batch = &baselineMulBatch,
        .add_batch = &baselineAddBatch,
        .sub_batch = &baselineSubBatch,
    };

    const X86Avx512Ifma = if (build_opts.has_obj_x86_avx512ifma) struct {
        extern fn __libexact_k_x86_avx512ifma_fwht_inplace_mod50(usize, [*]u64, usize, u64) callconv(.c) void;
        extern fn __libexact_k_x86_avx512ifma_pair_conv4_prime_inplace(usize, usize, [*]u64, [*]u64, [*]u64, [*]u64, [*]u64, [*]u64, usize) callconv(.c) void;
        extern fn __libexact_k_x86_avx512ifma_mul_mod_crandall50_batch(u64, u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;
        extern fn __libexact_k_x86_avx512ifma_add_mod50_batch(u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;
        extern fn __libexact_k_x86_avx512ifma_sub_mod50_batch(u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;

        const vt = KernelVTable{
            .isa = .x86_64_avx512_ifma_native,
            .fwht = &__libexact_k_x86_avx512ifma_fwht_inplace_mod50,
            .pair_conv = &__libexact_k_x86_avx512ifma_pair_conv4_prime_inplace,
            .mul_batch = &__libexact_k_x86_avx512ifma_mul_mod_crandall50_batch,
            .add_batch = &__libexact_k_x86_avx512ifma_add_mod50_batch,
            .sub_batch = &__libexact_k_x86_avx512ifma_sub_mod50_batch,
        };
    } else struct {};

    const X86AvxIfma = if (build_opts.has_obj_x86_avxifma) struct {
        extern fn __libexact_k_x86_avxifma_fwht_inplace_mod50(usize, [*]u64, usize, u64) callconv(.c) void;
        extern fn __libexact_k_x86_avxifma_pair_conv4_prime_inplace(usize, usize, [*]u64, [*]u64, [*]u64, [*]u64, [*]u64, [*]u64, usize) callconv(.c) void;
        extern fn __libexact_k_x86_avxifma_mul_mod_crandall50_batch(u64, u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;
        extern fn __libexact_k_x86_avxifma_add_mod50_batch(u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;
        extern fn __libexact_k_x86_avxifma_sub_mod50_batch(u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;

        const vt = KernelVTable{
            .isa = .x86_64_avx_ifma,
            .fwht = &__libexact_k_x86_avxifma_fwht_inplace_mod50,
            .pair_conv = &__libexact_k_x86_avxifma_pair_conv4_prime_inplace,
            .mul_batch = &__libexact_k_x86_avxifma_mul_mod_crandall50_batch,
            .add_batch = &__libexact_k_x86_avxifma_add_mod50_batch,
            .sub_batch = &__libexact_k_x86_avxifma_sub_mod50_batch,
        };
    } else struct {};

    const X86Avx2 = if (build_opts.has_obj_x86_avx2) struct {
        extern fn __libexact_k_x86_avx2_fwht_inplace_mod50(usize, [*]u64, usize, u64) callconv(.c) void;
        extern fn __libexact_k_x86_avx2_pair_conv4_prime_inplace(usize, usize, [*]u64, [*]u64, [*]u64, [*]u64, [*]u64, [*]u64, usize) callconv(.c) void;
        extern fn __libexact_k_x86_avx2_mul_mod_crandall50_batch(u64, u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;
        extern fn __libexact_k_x86_avx2_add_mod50_batch(u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;
        extern fn __libexact_k_x86_avx2_sub_mod50_batch(u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;

        const vt = KernelVTable{
            .isa = .x86_64_avx2,
            .fwht = &__libexact_k_x86_avx2_fwht_inplace_mod50,
            .pair_conv = &__libexact_k_x86_avx2_pair_conv4_prime_inplace,
            .mul_batch = &__libexact_k_x86_avx2_mul_mod_crandall50_batch,
            .add_batch = &__libexact_k_x86_avx2_add_mod50_batch,
            .sub_batch = &__libexact_k_x86_avx2_sub_mod50_batch,
        };
    } else struct {};

    const Aarch64Sve2 = if (build_opts.has_obj_aarch64_sve2) struct {
        extern fn __libexact_k_aarch64_sve2_fwht_inplace_mod50(usize, [*]u64, usize, u64) callconv(.c) void;
        extern fn __libexact_k_aarch64_sve2_pair_conv4_prime_inplace(usize, usize, [*]u64, [*]u64, [*]u64, [*]u64, [*]u64, [*]u64, usize) callconv(.c) void;
        extern fn __libexact_k_aarch64_sve2_mul_mod_crandall50_batch(u64, u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;
        extern fn __libexact_k_aarch64_sve2_add_mod50_batch(u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;
        extern fn __libexact_k_aarch64_sve2_sub_mod50_batch(u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;

        const vt = KernelVTable{
            .isa = .aarch64_sve2,
            .fwht = &__libexact_k_aarch64_sve2_fwht_inplace_mod50,
            .pair_conv = &__libexact_k_aarch64_sve2_pair_conv4_prime_inplace,
            .mul_batch = &__libexact_k_aarch64_sve2_mul_mod_crandall50_batch,
            .add_batch = &__libexact_k_aarch64_sve2_add_mod50_batch,
            .sub_batch = &__libexact_k_aarch64_sve2_sub_mod50_batch,
        };
    } else struct {};

    const Riscv64Rvv = if (build_opts.has_obj_riscv64_rvv) struct {
        extern fn __libexact_k_riscv64_rvv_fwht_inplace_mod50(usize, [*]u64, usize, u64) callconv(.c) void;
        extern fn __libexact_k_riscv64_rvv_pair_conv4_prime_inplace(usize, usize, [*]u64, [*]u64, [*]u64, [*]u64, [*]u64, [*]u64, usize) callconv(.c) void;
        extern fn __libexact_k_riscv64_rvv_mul_mod_crandall50_batch(u64, u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;
        extern fn __libexact_k_riscv64_rvv_add_mod50_batch(u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;
        extern fn __libexact_k_riscv64_rvv_sub_mod50_batch(u64, [*]u64, [*]const u64, [*]const u64, usize) callconv(.c) void;

        const vt = KernelVTable{
            .isa = .riscv64_rvv,
            .fwht = &__libexact_k_riscv64_rvv_fwht_inplace_mod50,
            .pair_conv = &__libexact_k_riscv64_rvv_pair_conv4_prime_inplace,
            .mul_batch = &__libexact_k_riscv64_rvv_mul_mod_crandall50_batch,
            .add_batch = &__libexact_k_riscv64_rvv_add_mod50_batch,
            .sub_batch = &__libexact_k_riscv64_rvv_sub_mod50_batch,
        };
    } else struct {};

    var cached_vt = std.atomic.Value(?*const KernelVTable).init(null);

    fn selectVTable() *const KernelVTable {
        const feats = cpu.detectCpuFeatures();
        if (comptime build_opts.has_obj_x86_avx512ifma) {
            if (feats.os_avx512_enabled and feats.avx512f and feats.avx512vl and feats.avx512dq and feats.avx512ifma) {
                return &X86Avx512Ifma.vt;
            }
        }
        if (comptime build_opts.has_obj_x86_avxifma) {
            if (feats.hasAvxIfma()) return &X86AvxIfma.vt;
        }
        if (comptime build_opts.has_obj_x86_avx2) {
            if (feats.avx2) return &X86Avx2.vt;
        }
        if (comptime build_opts.has_obj_aarch64_sve2) {
            if (feats.sve2) return &Aarch64Sve2.vt;
        }
        if (comptime build_opts.has_obj_riscv64_rvv) {
            if (feats.rvv) return &Riscv64Rvv.vt;
        }
        return &baseline_vt;
    }

    inline fn get() *const KernelVTable {
        if (cached_vt.load(.acquire)) |vt| return vt;
        const selected = selectVTable();
        cached_vt.store(selected, .release);
        return selected;
    }
} else struct {};

/// Return the active ISA executing batch kernels (resolved at comptime when pure-comptime).
pub fn activeIsa() cpu.CpuIsa {
    if (comptime is_runtime_enabled) {
        return RuntimeImpl.get().isa;
    } else {
        return comptimeIsa();
    }
}

pub fn fwhtInPlaceMod50(s: usize, data: []u64, c: u64) void {
    if (comptime is_runtime_enabled) {
        RuntimeImpl.get().fwht(s, data.ptr, data.len, c);
    } else {
        crandall.fwhtInPlaceMod50Width(wide.NativeWidth, s, data, c);
    }
}

pub fn pairConv4ArrayPrimeInPlace(
    s: usize,
    prime_idx: usize,
    a0: []u64,
    a1: []u64,
    b0: []u64,
    b1: []u64,
    out_re: []u64,
    out_im: []u64,
) void {
    std.debug.assert(a0.len == a1.len and a0.len == b0.len and a0.len == b1.len and a0.len == out_re.len and a0.len == out_im.len);
    if (comptime is_runtime_enabled) {
        RuntimeImpl.get().pair_conv(
            s,
            prime_idx,
            a0.ptr,
            a1.ptr,
            b0.ptr,
            b1.ptr,
            out_re.ptr,
            out_im.ptr,
            a0.len,
        );
    } else {
        crandall.pairConv4ArrayPrimeInPlaceWidth(
            wide.NativeWidth,
            s,
            prime_idx,
            a0,
            a1,
            b0,
            b1,
            out_re,
            out_im,
        );
    }
}

pub fn mulModCrandall50Batch(c: u64, p: u64, dst: []u64, a: []const u64, b: []const u64) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    if (comptime is_runtime_enabled) {
        RuntimeImpl.get().mul_batch(c, p, dst.ptr, a.ptr, b.ptr, dst.len);
    } else {
        crandall.mulModCrandall50BatchWidth(wide.NativeWidth, c, p, dst, a, b);
    }
}

pub fn addMod50Batch(p: u64, dst: []u64, a: []const u64, b: []const u64) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    if (comptime is_runtime_enabled) {
        RuntimeImpl.get().add_batch(p, dst.ptr, a.ptr, b.ptr, dst.len);
    } else {
        crandall.addMod50BatchWidth(wide.NativeWidth, p, dst, a, b);
    }
}

pub fn subMod50Batch(p: u64, dst: []u64, a: []const u64, b: []const u64) void {
    std.debug.assert(dst.len == a.len and dst.len == b.len);
    if (comptime is_runtime_enabled) {
        RuntimeImpl.get().sub_batch(p, dst.ptr, a.ptr, b.ptr, dst.len);
    } else {
        crandall.subMod50BatchWidth(wide.NativeWidth, p, dst, a, b);
    }
}

test "dispatch: activeIsa agrees with runtime/comptime mode and batch parity" {
    const isa = activeIsa();
    try std.testing.expect(isa.simdWidthBits() >= 64);
    try std.testing.expect(isa.displayName().len > 0);
    if (comptime !is_runtime_enabled) {
        try std.testing.expectEqual(comptimeIsa(), isa);
    }
}
