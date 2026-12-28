//! Per-ISA Multi-Object Kernel Compilation Entrypoint (`libexact`).
//!
//! Compiled separately by `build.zig` for each higher ISA tier (e.g. `x86_avx512ifma`,
//! `x86_avxifma`, `x86_avx2`, `aarch64_sve2`, `riscv64_rvv`) ONLY when runtime dispatch
//! is active. Pure-comptime builds never compile or link this file.

const kernel_opts = @import("libexact_kernel_options");
const crandall = @import("crandall_rns_fwht.zig");

const W: usize = kernel_opts.lane_width;
const prefix: []const u8 = kernel_opts.prefix;

fn fwhtInPlaceMod50Kernel(s: usize, data_ptr: [*]u64, data_len: usize, c: u64) callconv(.c) void {
    crandall.fwhtInPlaceMod50Width(W, s, data_ptr[0..data_len], c);
}

fn pairConv4PrimeInPlaceKernel(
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
        W,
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

fn mulModCrandall50BatchKernel(c: u64, p: u64, dst: [*]u64, a: [*]const u64, b: [*]const u64, len: usize) callconv(.c) void {
    crandall.mulModCrandall50BatchWidth(W, c, p, dst[0..len], a[0..len], b[0..len]);
}

fn addMod50BatchKernel(p: u64, dst: [*]u64, a: [*]const u64, b: [*]const u64, len: usize) callconv(.c) void {
    crandall.addMod50BatchWidth(W, p, dst[0..len], a[0..len], b[0..len]);
}

fn subMod50BatchKernel(p: u64, dst: [*]u64, a: [*]const u64, b: [*]const u64, len: usize) callconv(.c) void {
    crandall.subMod50BatchWidth(W, p, dst[0..len], a[0..len], b[0..len]);
}

comptime {
    @export(&fwhtInPlaceMod50Kernel, .{ .name = "__libexact_k_" ++ prefix ++ "_fwht_inplace_mod50" });
    @export(&pairConv4PrimeInPlaceKernel, .{ .name = "__libexact_k_" ++ prefix ++ "_pair_conv4_prime_inplace" });
    @export(&mulModCrandall50BatchKernel, .{ .name = "__libexact_k_" ++ prefix ++ "_mul_mod_crandall50_batch" });
    @export(&addMod50BatchKernel, .{ .name = "__libexact_k_" ++ prefix ++ "_add_mod50_batch" });
    @export(&subMod50BatchKernel, .{ .name = "__libexact_k_" ++ prefix ++ "_sub_mod50_batch" });
}
