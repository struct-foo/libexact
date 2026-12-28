//! Comptime-reflected C99 / C++17 header generator and drift checker for `libexact`.
//!
//! Reflects directly over `pub export fn`, `extern struct`, `opaque {}`, and `enum(c_int)`
//! declarations in `libexact_c_api` so `include/libexact.h` cannot drift from the ABI.
//!
//! Usage:
//!   gen-headers --write <include_dir>   # regenerate include/libexact.h
//!   gen-headers --check <include_dir>   # verify committed include/libexact.h matches byte-for-byte

const std = @import("std");
const c_api = @import("c_api");

const FnSpec = struct {
    name: []const u8,
    params: []const []const u8,
    doc: []const u8,
};

const EnumSpec = struct {
    zig_type: type,
    c_name: []const u8,
    prefix: []const u8,
    doc: []const u8,
};

const StructSpec = struct {
    zig_type: type,
    c_name: []const u8,
    doc: []const u8,
};

const OpaqueSpec = struct {
    zig_type: type,
    c_name: []const u8,
    doc: []const u8,
};

const opaque_types = [_]OpaqueSpec{
    .{ .zig_type = c_api.ExactGarnerCrt24, .c_name = "ExactGarnerCrt24", .doc = "Opaque handle to a precomputed 24-prime Garner CRT engine." },
    .{ .zig_type = c_api.ExactBfuse8, .c_name = "ExactBfuse8", .doc = "Opaque handle to an owned Graf-Lemire BinaryFuse8 static membership filter." },
    .{ .zig_type = c_api.ExactUndoGroupoidF2, .c_name = "ExactUndoGroupoidF2", .doc = "Opaque handle to a backtrackable GF(2) affine groupoid." },
    .{ .zig_type = c_api.ExactFftPlanF32, .c_name = "ExactFftPlanF32", .doc = "Opaque handle to a reusable single-precision complex FFT plan." },
};

const enum_specs = [_]EnumSpec{
    .{ .zig_type = c_api.ExactStatus, .c_name = "ExactStatus", .prefix = "EXACT_STATUS_", .doc = "Status codes returned by libexact C ABI functions." },
    .{ .zig_type = c_api.ExactDispatchMode, .c_name = "ExactDispatchMode", .prefix = "EXACT_DISPATCH_", .doc = "Configured batch-kernel dispatch mode of this libexact build." },
    .{ .zig_type = c_api.ExactCpuArch, .c_name = "ExactCpuArch", .prefix = "EXACT_ARCH_", .doc = "Host CPU architecture family." },
    .{ .zig_type = c_api.ExactCpuVendor, .c_name = "ExactCpuVendor", .prefix = "EXACT_VENDOR_", .doc = "Host CPU silicon vendor." },
    .{ .zig_type = c_api.ExactCpuIsa, .c_name = "ExactCpuIsa", .prefix = "EXACT_ISA_", .doc = "Normalized ISA / microarchitecture tier." },
    .{ .zig_type = c_api.ExactGroupoidOutcome, .c_name = "ExactGroupoidOutcome", .prefix = "EXACT_GROUPOID_", .doc = "Outcome of an UndoGroupoidF2 edge assertion or pin." },
    .{ .zig_type = c_api.ExactDspAccuracy, .c_name = "ExactDspAccuracy", .prefix = "EXACT_DSP_ACCURACY_", .doc = "Accuracy vs throughput mode for DSP kernels." },
    .{ .zig_type = c_api.ExactIqFormat, .c_name = "ExactIqFormat", .prefix = "EXACT_IQ_FMT_", .doc = "Raw IQ sample packing format for fused conversion." },
};

const struct_specs = [_]StructSpec{
    .{ .zig_type = c_api.ExactCpuFeatures, .c_name = "ExactCpuFeatures", .doc = "Cross-architecture CPU SIMD and crypto feature summary." },
    .{ .zig_type = c_api.ExactCpuTopology, .c_name = "ExactCpuTopology", .doc = "Physical-core, SMT, cache, and domain topology summary." },
    .{ .zig_type = c_api.ExactCpuArchSpec, .c_name = "ExactCpuArchSpec", .doc = "Arch-neutral hardware cost and resource specification of the host CPU." },
    .{ .zig_type = c_api.ExactTropicalCost, .c_name = "ExactTropicalCost", .doc = "Resource profile in the Tropical-Resource Symmetric Monoidal Category." },
    .{ .zig_type = c_api.ExactMinimalEllipse2D, .c_name = "ExactMinimalEllipse2D", .doc = "Pullback 2D minimal ellipse representation." },
    .{ .zig_type = c_api.ExactRowRange, .c_name = "ExactRowRange", .doc = "Half-open column range [lo, hi) for 2D ellipse row scans." },
    .{ .zig_type = c_api.ExactFindResult, .c_name = "ExactFindResult", .doc = "Root, cumulative parity, and tree depth from UndoGroupoidF2 find." },
    .{ .zig_type = c_api.ExactComplexF32, .c_name = "ExactComplexF32", .doc = "Interleaved single-precision complex IQ sample." },
    .{ .zig_type = c_api.ExactComplexF64, .c_name = "ExactComplexF64", .doc = "Interleaved double-precision complex IQ sample." },
    .{ .zig_type = c_api.ExactPowerStatsF32, .c_name = "ExactPowerStatsF32", .doc = "Single-pass complex power statistics summary." },
    .{ .zig_type = c_api.ExactDechirpPeakF32, .c_name = "ExactDechirpPeakF32", .doc = "Fused dechirp + FFT peak detection result." },
    .{ .zig_type = c_api.ExactThresholdRunF32, .c_name = "ExactThresholdRunF32", .doc = "Contiguous span above detection threshold." },
    .{ .zig_type = c_api.ExactNormCorrF32, .c_name = "ExactNormCorrF32", .doc = "Fused normalized complex correlation result." },
};

const meta_cpu_fns = [_]FnSpec{
    .{ .name = "exact_version", .params = &.{}, .doc = "Return the semantic version string (e.g. \"0.8.1\")." },
    .{ .name = "exact_dispatch_mode", .params = &.{}, .doc = "Return the configured dispatch mode of this build." },
    .{ .name = "exact_runtime_dispatch_enabled", .params = &.{}, .doc = "Return 1 if multi-object runtime dispatch is active, else 0." },
    .{ .name = "exact_active_isa", .params = &.{}, .doc = "Return the active ISA executing batch kernels." },
    .{ .name = "exact_isa_name", .params = &.{"isa"}, .doc = "Return a NUL-terminated display name for isa." },
    .{ .name = "exact_detect_cpu_features", .params = &.{"out"}, .doc = "Probe host CPU SIMD and cryptographic features." },
    .{ .name = "exact_detect_cpu_topology", .params = &.{"out"}, .doc = "Probe host CPU core, SMT, cache, and domain topology." },
    .{ .name = "exact_detect_host_arch_spec", .params = &.{"out"}, .doc = "Synthesize an arch-neutral CpuArchSpec for the host CPU." },
    .{ .name = "exact_tropical_compose_seq", .params = &.{ "a", "b" }, .doc = "Compose two TropicalCost profiles sequentially." },
    .{ .name = "exact_tropical_compose_par", .params = &.{ "a", "b" }, .doc = "Compose two TropicalCost profiles in parallel." },
};

const crandall_fns = [_]FnSpec{
    .{ .name = "exact_crandall50_num_primes", .params = &.{}, .doc = "Return the number of Crandall-50 RNS primes (24)." },
    .{ .name = "exact_crandall50_prime", .params = &.{"idx"}, .doc = "Return the idx-th Crandall-50 prime p = 2^50 - c (0 if out of range)." },
    .{ .name = "exact_crandall50_c", .params = &.{"idx"}, .doc = "Return the idx-th Crandall-50 offset c (0 if out of range)." },
    .{ .name = "exact_fwht_inplace_mod50", .params = &.{ "s", "data", "c" }, .doc = "In-place length-2^s Walsh-Hadamard transform modulo p = 2^50 - c." },
    .{ .name = "exact_mul_mod_crandall50_batch", .params = &.{ "c", "p", "dst", "a", "b", "len" }, .doc = "Elementwise Crandall-50 modular multiplication dst[i] = a[i] * b[i] mod p." },
    .{ .name = "exact_add_mod50_batch", .params = &.{ "p", "dst", "a", "b", "len" }, .doc = "Elementwise Crandall-50 modular addition dst[i] = (a[i] + b[i]) mod p." },
    .{ .name = "exact_sub_mod50_batch", .params = &.{ "p", "dst", "a", "b", "len" }, .doc = "Elementwise Crandall-50 modular subtraction dst[i] = (a[i] - b[i]) mod p." },
    .{ .name = "exact_pair_conv4_prime_inplace", .params = &.{ "s", "prime_idx", "a0", "a1", "b0", "b1", "out_re", "out_im" }, .doc = "In-place 4-array complex XOR pair-convolution mod p_j." },
    .{ .name = "exact_pair_conv4_rns", .params = &.{ "s", "num_threads", "a0_all", "a1_all", "b0_all", "b1_all", "out_re_all", "out_im_all" }, .doc = "Full 24x50-bit RNS 4-array complex XOR pair-convolution." },
    .{ .name = "exact_garner_crt24_new", .params = &.{}, .doc = "Allocate and precompute a 24-prime Garner CRT engine." },
    .{ .name = "exact_garner_crt24_free", .params = &.{"crt"}, .doc = "Destroy a Garner CRT engine." },
    .{ .name = "exact_garner_crt24_decompose_i64", .params = &.{ "crt", "value", "out_residues" }, .doc = "Decompose a signed 64-bit integer into 24 Crandall-50 residues." },
    .{ .name = "exact_garner_crt24_reconstruct_i64", .params = &.{ "crt", "residues", "out_value" }, .doc = "Reconstruct a signed 64-bit integer from 24 Crandall-50 residues." },
    .{ .name = "exact_garner_crt24_reconstruct_le_bytes", .params = &.{ "crt", "residues", "out_bytes", "out_len", "out_is_negative" }, .doc = "Reconstruct full 1280-bit signed magnitude into 160 little-endian bytes." },
};

const bfuse_fns = [_]FnSpec{
    .{ .name = "exact_splitmix64", .params = &.{"x"}, .doc = "Compute stateless SplitMix64 finalizer (Steele/Stafford Mix13)." },
    .{ .name = "exact_bfuse8_estimate_bytes", .params = &.{"n_keys"}, .doc = "Estimate serialized BinaryFuse8 byte size for n_keys keys." },
    .{ .name = "exact_bfuse8_build", .params = &.{ "keys", "len", "out_filter" }, .doc = "Build an owned BinaryFuse8 filter over len 64-bit keys." },
    .{ .name = "exact_bfuse8_free", .params = &.{"filter"}, .doc = "Destroy an owned BinaryFuse8 filter." },
    .{ .name = "exact_bfuse8_contains", .params = &.{ "filter", "key" }, .doc = "Query membership of key in filter (1 = present, 0 = absent)." },
    .{ .name = "exact_bfuse8_bytes", .params = &.{ "filter", "out_len" }, .doc = "Borrow the frozen-ABI serialized byte slice of filter." },
    .{ .name = "exact_bfuse8_contains_bytes", .params = &.{ "blob", "blob_len", "key" }, .doc = "Zero-copy membership query directly on a serialized BinaryFuse8 blob." },
};

const lattice_ellipsoid_fns = [_]FnSpec{
    .{ .name = "exact_gauss_reduce_2d_i64", .params = &.{ "v0", "v1" }, .doc = "Exact 2D Lagrange-Gauss lattice reduction on two int64_t[2] vectors." },
    .{ .name = "exact_lll_reduce_gram_i64_f64", .params = &.{ "dim", "basis", "gram_opt", "delta", "max_steps" }, .doc = "LLL-reduce a row-major dim x dim int64_t basis under optional Gram matrix." },
    .{ .name = "exact_minimal_ellipse2d_init", .params = &.{ "a0", "b0", "a1", "b1", "m00", "m01", "m11", "target_half_area", "max_c0_half", "max_c1", "out" }, .doc = "Construct a pullback 2D minimal ellipse." },
    .{ .name = "exact_minimal_ellipse2d_row_range", .params = &.{ "ell", "c1", "c0_half_grid", "width" }, .doc = "Compute the exact [lo, hi) column interval for row c1." },
    .{ .name = "exact_minimal_ellipse2d_contains", .params = &.{ "ell", "c0", "c1" }, .doc = "Test whether integer point (c0, c1) lies inside ell (1 = yes, 0 = no)." },
};

const groupoid_fns = [_]FnSpec{
    .{ .name = "exact_undo_groupoid_f2_new", .params = &.{"n_vars"}, .doc = "Create a backtrackable GF(2) affine groupoid over n_vars variables." },
    .{ .name = "exact_undo_groupoid_f2_free", .params = &.{"g"}, .doc = "Destroy an UndoGroupoidF2 instance." },
    .{ .name = "exact_undo_groupoid_f2_push_level", .params = &.{ "g", "out_level" }, .doc = "Push a backtrackable decision level." },
    .{ .name = "exact_undo_groupoid_f2_pop_level", .params = &.{"g"}, .doc = "Pop one decision level and roll back all mutations." },
    .{ .name = "exact_undo_groupoid_f2_pop_to_level", .params = &.{ "g", "level" }, .doc = "Roll back to target decision level." },
    .{ .name = "exact_undo_groupoid_f2_add_xor2", .params = &.{ "g", "u", "v", "rel_parity", "reason" }, .doc = "Assert x_u XOR x_v = rel_parity with reason tag." },
    .{ .name = "exact_undo_groupoid_f2_pin", .params = &.{ "g", "u", "val", "reason" }, .doc = "Pin x_u = val with reason tag." },
    .{ .name = "exact_undo_groupoid_f2_find", .params = &.{ "g", "u", "out" }, .doc = "Query root, cumulative parity, and depth of variable u." },
    .{ .name = "exact_undo_groupoid_f2_resolve", .params = &.{ "g", "u" }, .doc = "Resolve pinned value of u (0 or 1), or -1 if unpinned." },
    .{ .name = "exact_undo_groupoid_f2_collect_reasons", .params = &.{ "g", "u", "v", "out_reasons", "cap", "out_count" }, .doc = "Collect spanning-tree reason tags between connected variables u and v." },
};

const dsp_fns = [_]FnSpec{
    .{ .name = "exact_dsp_fft_plan_f32_new", .params = &.{"n"}, .doc = "Allocate a reusable length-n complex f32 FFT plan (smooth radix-2/4/8/3/5/7 or Bluestein)." },
    .{ .name = "exact_dsp_fft_plan_f32_free", .params = &.{"plan"}, .doc = "Destroy an ExactFftPlanF32." },
    .{ .name = "exact_dsp_fft_plan_f32_scratch_len", .params = &.{"n"}, .doc = "Return required scratch length (in ExactComplexF32 elements) for length-n FFT execution." },
    .{ .name = "exact_dsp_fft_f32_forward", .params = &.{ "plan", "dst", "src", "scratch", "scratch_len" }, .doc = "Execute forward complex f32 FFT (in-place safe when dst == src)." },
    .{ .name = "exact_dsp_fft_f32_inverse", .params = &.{ "plan", "dst", "src", "scratch", "scratch_len" }, .doc = "Execute normalized (1/N) inverse complex f32 FFT (in-place safe)." },
    .{ .name = "exact_dsp_vec_add_f32", .params = &.{ "dst", "a", "b", "len" }, .doc = "SIMD vector addition dst[i] = a[i] + b[i]." },
    .{ .name = "exact_dsp_vec_fma_f32", .params = &.{ "dst", "a", "b", "c", "len" }, .doc = "SIMD fused multiply-add dst[i] = a[i] * b[i] + c[i]." },
    .{ .name = "exact_dsp_complex_mul_f32", .params = &.{ "dst", "a", "b", "len" }, .doc = "SIMD complex vector multiplication dst[i] = a[i] * b[i]." },
    .{ .name = "exact_dsp_complex_mul_conj_f32", .params = &.{ "dst", "a", "b", "len" }, .doc = "SIMD complex multiply-conjugate dst[i] = a[i] * conj(b[i])." },
    .{ .name = "exact_dsp_complex_mag_sq_f32", .params = &.{ "dst", "src", "len" }, .doc = "SIMD complex magnitude squared dst[i] = re[i]^2 + im[i]^2." },
    .{ .name = "exact_dsp_power_stats_f32", .params = &.{ "src", "len", "out" }, .doc = "Fused single-pass magnitude^2 -> sum -> max -> argmax." },
    .{ .name = "exact_dsp_spectrum_f32", .params = &.{ "plan", "dst_db", "src", "window_opt", "scale_power", "floor_power", "do_shift", "accuracy", "scratch", "scratch_len" }, .doc = "Fused Window -> FFT -> mag^2 -> shift -> dB spectrum." },
    .{ .name = "exact_dsp_percentiles_two_f32", .params = &.{ "src", "len", "q_lo", "q_hi", "scratch", "out_lo", "out_hi" }, .doc = "Linear-time O(N) dual percentile selection without full sorting." },
    .{ .name = "exact_dsp_threshold_runs_f32", .params = &.{ "out_runs", "max_runs", "src", "len", "threshold", "out_count" }, .doc = "Fused threshold comparison and contiguous run extraction." },
    .{ .name = "exact_dsp_dechirp_fft_peak_f32", .params = &.{ "plan", "signal", "ref_chirp", "scratch", "scratch_len", "out" }, .doc = "Fused complex dechirp -> FFT -> mag^2 -> argmax + parabolic sub-bin refinement." },
    .{ .name = "exact_dsp_fm_discriminator_f32", .params = &.{ "dst", "src", "len", "prev_state", "gain", "accuracy" }, .doc = "Fused stateful quadrature FM discriminator." },
    .{ .name = "exact_dsp_correlate_normalized_f32", .params = &.{ "x", "y", "len", "min_energy", "out" }, .doc = "Fused conjugate-multiply, accumulate, and energy normalization." },
    .{ .name = "exact_dsp_iq_convert_f32", .params = &.{ "dst", "dst_len", "raw_bytes", "raw_len", "format", "gain", "out_written" }, .doc = "Fused raw IQ unpack (u8/i8/i16/12-bit) and normalization to complex f32." },
    .{ .name = "exact_dsp_window_hann_f32", .params = &.{ "dst", "len", "periodic" }, .doc = "Generate Hann window coefficients." },
    .{ .name = "exact_dsp_window_kaiser_f32", .params = &.{ "dst", "len", "beta", "periodic" }, .doc = "Generate Kaiser-Bessel window coefficients." },
    .{ .name = "exact_dsp_bessel_i0", .params = &.{"x"}, .doc = "Evaluate modified Bessel function I0(x)." },
};

fn cTypeName(comptime T: type) []const u8 {
    if (T == void) return "void";
    if (T == c_int) return "int";
    if (T == usize) return "size_t";
    if (T == f32) return "float";
    if (T == f64) return "double";
    if (T == u8) return "uint8_t";
    if (T == u16) return "uint16_t";
    if (T == u32) return "uint32_t";
    if (T == u64) return "uint64_t";
    if (T == i64) return "int64_t";

    inline for (opaque_types) |os| {
        if (T == os.zig_type) return os.c_name;
    }
    inline for (enum_specs) |es| {
        if (T == es.zig_type) return es.c_name;
    }
    inline for (struct_specs) |ss| {
        if (T == ss.zig_type) return ss.c_name;
    }

    switch (@typeInfo(T)) {
        .optional => |opt| return cTypeName(opt.child),
        .pointer => |ptr| {
            if (ptr.child == u8 and ptr.sentinel() != null) {
                return if (ptr.attrs.@"const") "const char *" else "char *";
            }
            const inner = cTypeName(ptr.child);
            if (inner[inner.len - 1] == '*') {
                return if (ptr.attrs.@"const") inner ++ " const *" else inner ++ "*";
            }
            return if (ptr.attrs.@"const") "const " ++ inner ++ " *" else inner ++ " *";
        },
        else => @compileError("unsupported C ABI type in gen_headers.zig: " ++ @typeName(T)),
    }
}

fn writeParamDecl(w: *std.Io.Writer, comptime T: type, param_name: []const u8) !void {
    const ty_str = comptime cTypeName(T);
    if (ty_str[ty_str.len - 1] == '*') {
        try w.print("{s}{s}", .{ ty_str, param_name });
    } else {
        try w.print("{s} {s}", .{ ty_str, param_name });
    }
}

fn writeEnum(w: *std.Io.Writer, comptime spec: EnumSpec) !void {
    try w.print("/* {s} */\ntypedef enum {s} {{\n", .{ spec.doc, spec.c_name });
    const e_info = @typeInfo(spec.zig_type).@"enum";
    inline for (e_info.field_names, e_info.field_values, 0..) |fname, fval, idx| {
        const comma = if (idx + 1 < e_info.field_names.len) "," else "";
        try w.print("    {s}", .{spec.prefix});
        inline for (fname) |ch| {
            try w.writeByte(comptime std.ascii.toUpper(ch));
        }
        try w.print(" = {d}{s}\n", .{ fval, comma });
    }
    try w.print("}} {s};\n\n", .{spec.c_name});
}

fn writeStruct(w: *std.Io.Writer, comptime spec: StructSpec) !void {
    try w.print("/* {s} */\ntypedef struct {s} {{\n", .{ spec.doc, spec.c_name });
    const s_info = @typeInfo(spec.zig_type).@"struct";
    inline for (s_info.field_names, s_info.field_types) |fname, ftype| {
        switch (@typeInfo(ftype)) {
            .array => |arr| {
                const elem = comptime cTypeName(arr.child);
                try w.print("    {s} {s}[{d}];\n", .{ elem, fname, arr.len });
            },
            else => {
                try w.writeAll("    ");
                try writeParamDecl(w, ftype, fname);
                try w.writeAll(";\n");
            },
        }
    }
    try w.print("}} {s};\n\n", .{spec.c_name});
}

fn writeFnGroup(w: *std.Io.Writer, section: []const u8, comptime specs: []const FnSpec) !void {
    try w.print("/* ---- {s} ", .{section});
    var pad: usize = if (section.len + 12 < 75) 75 - (section.len + 12) else 4;
    while (pad > 0) : (pad -= 1) try w.writeByte('-');
    try w.writeAll(" */\n\n");

    inline for (specs) |spec| {
        const FnT = @TypeOf(@field(c_api, spec.name));
        const info = @typeInfo(FnT).@"fn";
        comptime if (!std.meta.eql(info.attrs.@"callconv", std.builtin.CallingConvention.c))
            @compileError("Expected C calling convention on " ++ spec.name);
        comptime if (info.param_types.len != spec.params.len)
            @compileError("Parameter count mismatch in gen_headers.zig for " ++ spec.name);

        try w.print("/* {s} */\n", .{spec.doc});
        const ret_str = comptime cTypeName(info.return_type.?);
        if (ret_str[ret_str.len - 1] == '*') {
            try w.print("EXACT_API {s}{s}(", .{ ret_str, spec.name });
        } else {
            try w.print("EXACT_API {s} {s}(", .{ ret_str, spec.name });
        }
        if (info.param_types.len == 0) {
            try w.writeAll("void");
        } else {
            inline for (info.param_types, 0..) |pt, idx| {
                if (idx > 0) try w.writeAll(", ");
                try writeParamDecl(w, pt.?, spec.params[idx]);
            }
        }
        try w.writeAll(");\n\n");
    }
}

fn renderHeader(alloc: std.mem.Allocator) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(alloc);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(
        \\/* AUTO-GENERATED by `zig build gen-headers`. DO NOT EDIT MANUALLY. */
        \\#ifndef LIBEXACT_H
        \\#define LIBEXACT_H
        \\
        \\/*
        \\ * libexact Native C ABI Header (`libexact.{a,so,dylib}` / `exact.dll`)
        \\ *
        \\ * Multi-architecture exact arithmetic, Crandall-50 RNS FWHT & Garner CRT,
        \\ * BinaryFuse8 filters, Gauss/LLL lattice reduction, minimal ellipsoids,
        \\ * backtrackable GF(2) affine groupoids, SIMD DSP & fused SDR kernels,
        \\ * and host CPU/topology probing.
        \\ *
        \\ * Define `EXACT_STATIC` before including this header when linking statically
        \\ * on Windows (`exact-static.lib`).
        \\ */
        \\
        \\#include <stddef.h>
        \\#include <stdint.h>
        \\
        \\#define EXACT_VERSION_MAJOR 0
        \\#define EXACT_VERSION_MINOR 8
        \\#define EXACT_VERSION_PATCH 0
        \\
        \\#ifndef EXACT_API
        \\#  if defined(_WIN32) || defined(__CYGWIN__)
        \\#    if defined(EXACT_STATIC)
        \\#      define EXACT_API
        \\#    elif defined(EXACT_BUILDING_DLL)
        \\#      define EXACT_API __declspec(dllexport)
        \\#    else
        \\#      define EXACT_API __declspec(dllimport)
        \\#    endif
        \\#  elif defined(__GNUC__) && __GNUC__ >= 4
        \\#    define EXACT_API __attribute__((visibility("default")))
        \\#  else
        \\#    define EXACT_API
        \\#  endif
        \\#endif
        \\
        \\#ifdef __cplusplus
        \\extern "C" {
        \\#endif
        \\
        \\
    );
    inline for (opaque_types) |os| {
        try w.print("/* {s} */\ntypedef struct {s} {s};\n\n", .{ os.doc, os.c_name, os.c_name });
    }
    inline for (enum_specs) |es| try writeEnum(w, es);
    inline for (struct_specs) |ss| try writeStruct(w, ss);
    try writeFnGroup(w, "Metadata, Dispatch & CPU Probing", &meta_cpu_fns);
    try writeFnGroup(w, "Crandall-50 RNS, FWHT & Garner CRT", &crandall_fns);
    try writeFnGroup(w, "BinaryFuse8 Static Membership Filter", &bfuse_fns);
    try writeFnGroup(w, "Lattice Reduction & Minimal Ellipse 2D", &lattice_ellipsoid_fns);
    try writeFnGroup(w, "Backtrackable GF(2) Affine Groupoid", &groupoid_fns);
    try writeFnGroup(w, "SIMD DSP & Fused SDR Kernels", &dsp_fns);
    try w.writeAll(
        \\#ifdef __cplusplus
        \\}
        \\#endif
        \\
        \\#endif /* LIBEXACT_H */
        \\
    );
    return aw.toOwnedSlice();
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());

    if (argv.len != 3 or (!std.mem.eql(u8, argv[1], "--write") and !std.mem.eql(u8, argv[1], "--check"))) {
        std.debug.print("usage: gen-headers <--write|--check> <include_dir>\n", .{});
        std.process.exit(2);
    }
    const check_mode = std.mem.eql(u8, argv[1], "--check");
    const out_dir = argv[2];

    const content = try renderHeader(alloc);
    defer alloc.free(content);

    const cwd = std.Io.Dir.cwd();
    if (!check_mode) {
        try cwd.createDirPath(io, out_dir);
    }
    const full_path = try std.fs.path.join(alloc, &.{ out_dir, "libexact.h" });
    defer alloc.free(full_path);

    if (check_mode) {
        const existing = cwd.readFileAlloc(io, full_path, alloc, .limited(4 << 20)) catch |e| {
            std.debug.print("ERROR: missing or unreadable header {s} ({s}); run `zig build gen-headers`\n", .{ full_path, @errorName(e) });
            std.process.exit(1);
        };
        defer alloc.free(existing);
        if (!std.mem.eql(u8, existing, content)) {
            std.debug.print("ERROR: header out of date: {s}; run `zig build gen-headers`\n", .{full_path});
            std.process.exit(1);
        }
        std.debug.print("check-headers OK: {s} matches C ABI byte-for-byte.\n", .{full_path});
    } else {
        var f = try cwd.createFile(io, full_path, .{ .truncate = true });
        defer f.close(io);
        var wbuf: [4096]u8 = undefined;
        var fw = f.writer(io, &wbuf);
        try fw.interface.writeAll(content);
        try fw.flush();
        std.debug.print("wrote {s} ({d} bytes)\n", .{ full_path, content.len });
    }
}
