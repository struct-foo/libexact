const std = @import("std");
const manifest = @import("build.zig.zon");

pub const DispatchMode = enum { auto, runtime, @"comptime" };

const KernelTierSpec = struct {
    name: []const u8,
    prefix: []const u8,
    lane_width: usize,
    target: std.Build.ResolvedTarget,
};

fn buildKernelObject(
    b: *std.Build,
    spec: KernelTierSpec,
    optimize: std.builtin.OptimizeMode,
    pic: ?bool,
) *std.Build.Step.Compile {
    const k_build_opts = b.addOptions();
    k_build_opts.addOption([]const u8, "version", manifest.version);
    k_build_opts.addOption(DispatchMode, "dispatch_mode", .@"comptime");
    k_build_opts.addOption(bool, "use_runtime_dispatch", false);
    k_build_opts.addOption(bool, "has_obj_x86_avx512ifma", false);
    k_build_opts.addOption(bool, "has_obj_x86_avxifma", false);
    k_build_opts.addOption(bool, "has_obj_x86_avx2", false);
    k_build_opts.addOption(bool, "has_obj_aarch64_sve2", false);
    k_build_opts.addOption(bool, "has_obj_riscv64_rvv", false);

    const k_opts = b.addOptions();
    k_opts.addOption([]const u8, "prefix", spec.prefix);
    k_opts.addOption(usize, "lane_width", spec.lane_width);

    const k_mod = b.createModule(.{
        .root_source_file = b.path("src/kernel_entry.zig"),
        .target = spec.target,
        .optimize = optimize,
        .pic = pic,
    });
    k_mod.addOptions("libexact_build_options", k_build_opts);
    k_mod.addOptions("libexact_kernel_options", k_opts);

    return b.addObject(.{
        .name = spec.name,
        .root_module = k_mod,
        .use_llvm = true,
    });
}

fn makeTierTarget(
    b: *std.Build,
    base: std.Build.ResolvedTarget,
    add_features: std.Target.Cpu.Feature.Set,
) std.Build.ResolvedTarget {
    var q = base.query;
    q.cpu_model = .baseline;
    q.cpu_features_add = add_features;
    q.cpu_features_sub = .empty;
    return b.resolveTargetQuery(q);
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const dispatch_mode = b.option(
        DispatchMode,
        "dispatch",
        "Batch kernel dispatch mode (auto|runtime|comptime, default auto)",
    ) orelse .auto;
    const strip = b.option(bool, "strip", "Strip debug symbols from installed libraries (default false)") orelse false;
    const strip_opt: ?bool = if (strip) true else null;

    const arch = target.result.cpu.arch;
    const os_tag = target.result.os.tag;
    const is_hosted_dispatchable = os_tag != .freestanding and
        (arch == .x86_64 or arch == .aarch64 or arch == .riscv64);

    var has_obj_x86_avx512ifma = false;
    var has_obj_x86_avxifma = false;
    var has_obj_x86_avx2 = false;
    var has_obj_aarch64_sve2 = false;
    var has_obj_riscv64_rvv = false;

    if (dispatch_mode != .@"comptime" and is_hosted_dispatchable) {
        const force_all = (dispatch_mode == .runtime);
        switch (arch) {
            .x86_64 => {
                const base_ifma512 = std.Target.x86.featureSetHas(target.result.cpu.features, .avx512ifma);
                const base_avxifma = std.Target.x86.featureSetHas(target.result.cpu.features, .avxifma);
                const base_avx2 = std.Target.x86.featureSetHas(target.result.cpu.features, .avx2);
                if (force_all or !base_ifma512) {
                    has_obj_x86_avx512ifma = true;
                }
                if (force_all or (!base_ifma512 and !base_avxifma)) {
                    has_obj_x86_avxifma = true;
                }
                if (force_all or (!base_ifma512 and !base_avxifma and !base_avx2)) {
                    has_obj_x86_avx2 = true;
                }
            },
            .aarch64 => {
                const base_sve2 = std.Target.aarch64.featureSetHas(target.result.cpu.features, .sve2);
                if (force_all or !base_sve2) {
                    has_obj_aarch64_sve2 = true;
                }
            },
            .riscv64 => {
                const base_v = std.Target.riscv.featureSetHas(target.result.cpu.features, .v);
                if (force_all or !base_v) {
                    has_obj_riscv64_rvv = true;
                }
            },
            else => {},
        }
    }

    const use_runtime_dispatch = has_obj_x86_avx512ifma or
        has_obj_x86_avxifma or
        has_obj_x86_avx2 or
        has_obj_aarch64_sve2 or
        has_obj_riscv64_rvv;

    const build_opts = b.addOptions();
    build_opts.addOption([]const u8, "version", manifest.version);
    build_opts.addOption(DispatchMode, "dispatch_mode", dispatch_mode);
    build_opts.addOption(bool, "use_runtime_dispatch", use_runtime_dispatch);
    build_opts.addOption(bool, "has_obj_x86_avx512ifma", has_obj_x86_avx512ifma);
    build_opts.addOption(bool, "has_obj_x86_avxifma", has_obj_x86_avxifma);
    build_opts.addOption(bool, "has_obj_x86_avx2", has_obj_x86_avx2);
    build_opts.addOption(bool, "has_obj_aarch64_sve2", has_obj_aarch64_sve2);
    build_opts.addOption(bool, "has_obj_riscv64_rvv", has_obj_riscv64_rvv);

    // Primary exported Zig module (`@import("libexact")`).
    const mod = b.addModule("libexact", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    mod.addOptions("libexact_build_options", build_opts);

    // Attach per-ISA compiled kernel objects ONLY when runtime dispatch is active.
    const kernel_pic: ?bool = if (os_tag == .windows) null else true;
    if (has_obj_x86_avx512ifma) {
        const feats = std.Target.x86.featureSet(&.{ .avx512f, .avx512vl, .avx512dq, .avx512ifma });
        mod.addObject(buildKernelObject(b, .{
            .name = "libexact-k-x86-avx512ifma",
            .prefix = "x86_avx512ifma",
            .lane_width = 8,
            .target = makeTierTarget(b, target, feats),
        }, optimize, kernel_pic));
    }
    if (has_obj_x86_avxifma) {
        const feats = std.Target.x86.featureSet(&.{ .avx2, .avxifma });
        mod.addObject(buildKernelObject(b, .{
            .name = "libexact-k-x86-avxifma",
            .prefix = "x86_avxifma",
            .lane_width = 4,
            .target = makeTierTarget(b, target, feats),
        }, optimize, kernel_pic));
    }
    if (has_obj_x86_avx2) {
        const feats = std.Target.x86.featureSet(&.{.avx2});
        mod.addObject(buildKernelObject(b, .{
            .name = "libexact-k-x86-avx2",
            .prefix = "x86_avx2",
            .lane_width = 4,
            .target = makeTierTarget(b, target, feats),
        }, optimize, kernel_pic));
    }
    if (has_obj_aarch64_sve2) {
        const feats = std.Target.aarch64.featureSet(&.{.sve2});
        mod.addObject(buildKernelObject(b, .{
            .name = "libexact-k-aarch64-sve2",
            .prefix = "aarch64_sve2",
            .lane_width = 4,
            .target = makeTierTarget(b, target, feats),
        }, optimize, kernel_pic));
    }
    if (has_obj_riscv64_rvv) {
        const feats = std.Target.riscv.featureSet(&.{.v});
        mod.addObject(buildKernelObject(b, .{
            .name = "libexact-k-riscv64-rvv",
            .prefix = "riscv64_rvv",
            .lane_width = 4,
            .target = makeTierTarget(b, target, feats),
        }, optimize, kernel_pic));
    }

    // ---- C ABI static & shared libraries (`libexact.a` / `libexact.so`) ----

    const is_freestanding_or_wasm = os_tag == .freestanding or arch == .wasm32 or arch == .wasm64 or arch == .nvptx64;
    const soname_ver: ?std.SemanticVersion = if (os_tag == .windows)
        null
    else
        (std.SemanticVersion.parse(manifest.version) catch .{ .major = 0, .minor = 8, .patch = 0 });

    if (!is_freestanding_or_wasm) {
        const c_static_mod = b.createModule(.{
            .root_source_file = b.path("src/c_api.zig"),
            .target = target,
            .optimize = optimize,
            .pic = kernel_pic,
            .strip = strip_opt,
        });
        c_static_mod.addImport("libexact", mod);
        const exact_static = b.addLibrary(.{
            .name = if (os_tag == .windows) "exact-static" else "exact",
            .linkage = .static,
            .root_module = c_static_mod,
            .use_llvm = if (arch == .x86_64 or arch == .aarch64) true else null,
        });
        exact_static.bundle_compiler_rt = true;
        b.installArtifact(exact_static);

        const c_shared_mod = b.createModule(.{
            .root_source_file = b.path("src/c_api.zig"),
            .target = target,
            .optimize = optimize,
            .pic = kernel_pic,
            .link_libc = true,
            .strip = strip_opt,
        });
        c_shared_mod.addImport("libexact", mod);
        const exact_shared = b.addLibrary(.{
            .name = "exact",
            .linkage = .dynamic,
            .root_module = c_shared_mod,
            .version = soname_ver,
            .use_llvm = if (arch == .x86_64 or arch == .aarch64) true else null,
        });
        b.installArtifact(exact_shared);

        b.installFile("include/libexact.h", "include/libexact.h");

        // Install pkg-config metadata (`lib/pkgconfig/libexact.pc`)
        const pc_files = b.addWriteFiles();
        const exact_pc = pc_files.add("libexact.pc", b.fmt(
            \\prefix=${{pcfiledir}}/../..
            \\exec_prefix=${{prefix}}
            \\libdir=${{exec_prefix}}/lib
            \\includedir=${{prefix}}/include
            \\
            \\Name: libexact
            \\Description: Multi-architecture freestanding exact arithmetic, lattice, and SIMD DSP library
            \\URL: https://github.com/struct-foo/libexact
            \\Version: {s}
            \\Libs: -L${{libdir}} -lexact
            \\Libs.private: -lm -lpthread
            \\Cflags: -I${{includedir}}
            \\
        , .{manifest.version}));
        b.getInstallStep().dependOn(&b.addInstallFile(exact_pc, "lib/pkgconfig/libexact.pc").step);
    } else {
        // For freestanding / WASM targets, build a freestanding static archive of the Zig core
        // AND compile `tests/freestanding_smoke.zig` to force full semantic analysis and
        // SIMD/scalar codegen across exact math and all 16 DSP modules with zero OS/libc deps.
        const core_static = b.addLibrary(.{
            .name = "exact",
            .linkage = .static,
            .root_module = mod,
        });
        b.installArtifact(core_static);

        const fs_smoke_mod = b.createModule(.{
            .root_source_file = b.path("tests/freestanding_smoke.zig"),
            .target = target,
            .optimize = optimize,
        });
        fs_smoke_mod.addImport("libexact", mod);
        const fs_smoke_obj = b.addObject(.{
            .name = "exact-freestanding-smoke",
            .root_module = fs_smoke_mod,
        });
        b.getInstallStep().dependOn(&fs_smoke_obj.step);
    }

    // ---- Shared host modules for Zig tools ----------------------------------

    const host_build_opts = b.addOptions();
    host_build_opts.addOption([]const u8, "version", manifest.version);
    host_build_opts.addOption(DispatchMode, "dispatch_mode", .@"comptime");
    host_build_opts.addOption(bool, "use_runtime_dispatch", false);
    host_build_opts.addOption(bool, "has_obj_x86_avx512ifma", false);
    host_build_opts.addOption(bool, "has_obj_x86_avxifma", false);
    host_build_opts.addOption(bool, "has_obj_x86_avx2", false);
    host_build_opts.addOption(bool, "has_obj_aarch64_sve2", false);
    host_build_opts.addOption(bool, "has_obj_riscv64_rvv", false);

    const host_lib_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    });
    host_lib_mod.addOptions("libexact_build_options", host_build_opts);

    const host_c_mod = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    });
    host_c_mod.addImport("libexact", host_lib_mod);

    const tools_lib_mod = b.createModule(.{
        .root_source_file = b.path("tools/lib/root.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });

    // ---- Auto-generated C header steps (`gen-headers` / `check-headers`) ----

    const gen_headers_mod = b.createModule(.{
        .root_source_file = b.path("tools/gen_headers.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    });
    gen_headers_mod.addImport("c_api", host_c_mod);
    const gen_headers_exe = b.addExecutable(.{
        .name = "gen-headers",
        .root_module = gen_headers_mod,
    });

    const gen_headers_run = b.addRunArtifact(gen_headers_exe);
    gen_headers_run.addArgs(&.{ "--write", "include" });
    const gen_headers_step = b.step("gen-headers", "Regenerate include/libexact.h from Zig C ABI exports");
    gen_headers_step.dependOn(&gen_headers_run.step);

    const check_headers_run = b.addRunArtifact(gen_headers_exe);
    check_headers_run.addArgs(&.{ "--check", "include" });
    const check_headers_step = b.step("check-headers", "Verify committed include/libexact.h matches generated C ABI");
    check_headers_step.dependOn(&check_headers_run.step);

    // ---- Native Zig Audit Gates (`zig build audit`) -------------------------

    const audit_safety_mod = b.createModule(.{
        .root_source_file = b.path("tools/audit_zig_safety.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });
    const audit_safety_exe = b.addExecutable(.{
        .name = "audit-zig-safety",
        .root_module = audit_safety_mod,
    });
    const audit_safety_run = b.addRunArtifact(audit_safety_exe);
    audit_safety_run.addArgs(&.{ "--max-total", "0", "src", "tools", "tests" });
    audit_safety_run.addPassthruArgs();
    const audit_safety_step = b.step("audit-safety", "Run native Zig safety & UB linter over src/, tools/, and tests/");
    audit_safety_step.dependOn(&audit_safety_run.step);

    const audit_limits_mod = b.createModule(.{
        .root_source_file = b.path("tools/audit_limits.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });
    audit_limits_mod.addImport("tools_lib", tools_lib_mod);
    const audit_limits_exe = b.addExecutable(.{
        .name = "audit-limits",
        .root_module = audit_limits_mod,
    });
    const audit_limits_run = b.addRunArtifact(audit_limits_exe);
    audit_limits_run.addArgs(&.{ "--max-total", "0" });
    audit_limits_run.addPassthruArgs();
    const audit_limits_step = b.step("audit-limits", "Audit src/ for arbitrary fixed size/length cliffs");
    audit_limits_step.dependOn(&audit_limits_run.step);

    const audit_codebase_mod = b.createModule(.{
        .root_source_file = b.path("tools/audit_codebase.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });
    audit_codebase_mod.addImport("tools_lib", tools_lib_mod);
    const audit_codebase_exe = b.addExecutable(.{
        .name = "audit-codebase",
        .root_module = audit_codebase_mod,
    });
    const audit_codebase_run = b.addRunArtifact(audit_codebase_exe);
    audit_codebase_run.addArgs(&.{ "--max-total", "0" });
    audit_codebase_run.addPassthruArgs();
    const audit_codebase_step = b.step("audit-codebase", "Audit repo for legacy naming and internal plan references");
    audit_codebase_step.dependOn(&audit_codebase_run.step);

    const audit_generics_mod = b.createModule(.{
        .root_source_file = b.path("tools/audit_generics.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });
    const audit_generics_exe = b.addExecutable(.{
        .name = "audit-generics",
        .root_module = audit_generics_mod,
    });
    const audit_generics_run = b.addRunArtifact(audit_generics_exe);
    audit_generics_run.addArgs(&.{ "--max-total", "0" });
    audit_generics_run.addPassthruArgs();
    const audit_generics_step = b.step("audit-generics", "Verify every pub generic function/type in src/ is instantiated in tests");
    audit_generics_step.dependOn(&audit_generics_run.step);

    const audit_step = b.step("audit", "Run all native Zig quality gates (audit-safety, audit-limits, audit-codebase, audit-generics)");
    audit_step.dependOn(audit_safety_step);
    audit_step.dependOn(audit_limits_step);
    audit_step.dependOn(audit_codebase_step);
    audit_step.dependOn(audit_generics_step);

    // ---- Runnable Zig Doctests (`zig build doctest`) ------------------------

    const gen_doctests_mod = b.createModule(.{
        .root_source_file = b.path("tools/gen_doctests.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    });
    const gen_doctests_exe = b.addExecutable(.{
        .name = "gen-doctests",
        .root_module = gen_doctests_mod,
    });
    const gen_doctests_tests = b.addTest(.{ .root_module = gen_doctests_mod });
    const gen_doctests_run = b.addRunArtifact(gen_doctests_exe);
    const doctest_src = gen_doctests_run.addOutputFileArg("libexact_doctests.zig");
    const doctest_inputs = [_][]const u8{
        "src/root.zig",
        "src/bfuse.zig",
        "src/cpu.zig",
        "src/crandall_rns_fwht.zig",
        "src/curves.zig",
        "src/ellipsoid.zig",
        "src/groupoid.zig",
        "src/lattice.zig",
        "src/simd_kernels.zig",
        "src/sparse_mont.zig",
        "src/wide_arith.zig",
        "src/dsp/root.zig",
        "src/dsp/types.zig",
        "src/dsp/vec.zig",
        "src/dsp/math.zig",
        "src/dsp/fft.zig",
        "src/dsp/filter.zig",
        "src/dsp/osc.zig",
        "src/dsp/resample.zig",
        "src/dsp/corr.zig",
        "src/dsp/spectral.zig",
        "src/dsp/window.zig",
        "src/dsp/demod.zig",
        "src/dsp/bits.zig",
        "src/dsp/linalg.zig",
        "src/dsp/advanced.zig",
        "src/dsp/convert.zig",
        "src/dsp/fused.zig",
    };
    for (doctest_inputs) |rel_src| {
        gen_doctests_run.addFileArg(b.path(rel_src));
    }
    const doctest_mod = b.createModule(.{
        .root_source_file = doctest_src,
        .target = target,
        .optimize = optimize,
    });
    doctest_mod.addImport("libexact", mod);
    const doctest_tests = b.addTest(.{
        .name = "libexact-doctests",
        .root_module = doctest_mod,
        .use_llvm = true,
    });
    const doctest_step = b.step("doctest", "Extract and run all Zig doc-comment code examples");
    doctest_step.dependOn(&b.addRunArtifact(doctest_tests).step);

    // ---- Branded Documentation Site & Zig Autodocs (`zig build docs`) -------

    const docs_obj = b.addObject(.{
        .name = "libexact",
        .root_module = host_lib_mod,
    });
    const build_docs_mod = b.createModule(.{
        .root_source_file = b.path("tools/build_docs.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    });
    const build_docs_exe = b.addExecutable(.{
        .name = "build-docs",
        .root_module = build_docs_mod,
    });
    const build_docs_run = b.addRunArtifact(build_docs_exe);
    build_docs_run.addDirectoryArg(b.path("docs"));
    build_docs_run.addDirectoryArg(docs_obj.getEmittedDocs());
    const docs_out_dir = build_docs_run.addOutputDirectoryArg("libexact-docs");
    build_docs_run.addArg(manifest.version);
    const install_docs = b.addInstallDirectory(.{
        .source_dir = docs_out_dir,
        .install_dir = .prefix,
        .install_subdir = "docs",
    });
    const docs_step = b.step("docs", "Build branded libexact documentation site and Zig API autodocs");
    docs_step.dependOn(&install_docs.step);

    // ---- Fuzzing (`zig build fuzz` & `zig build test-fuzz`) -----------------
    // Compile `libexact-fuzz` and its `libexact`/`c_api` imports at ReleaseSafe
    // (or caller's non-debug optimize mode) so 1,000,000+ iteration campaigns
    // execute with full safety assertions at native speed.
    const fuzz_opt: std.builtin.OptimizeMode = if (optimize == .debug) .safe else optimize;

    const c_api_target_mod = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = target,
        .optimize = optimize,
    });
    c_api_target_mod.addImport("libexact", mod);

    const fuzz_lib_mod = if (optimize == .debug) blk: {
        const fm = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = fuzz_opt,
        });
        fm.addOptions("libexact_build_options", build_opts);
        if (has_obj_x86_avx512ifma) {
            const feats = std.Target.x86.featureSet(&.{ .avx512f, .avx512vl, .avx512dq, .avx512ifma });
            fm.addObject(buildKernelObject(b, .{
                .name = "libexact-fuzz-k-x86-avx512ifma",
                .prefix = "x86_avx512ifma",
                .lane_width = 8,
                .target = makeTierTarget(b, target, feats),
            }, fuzz_opt, kernel_pic));
        }
        if (has_obj_x86_avxifma) {
            const feats = std.Target.x86.featureSet(&.{ .avx2, .avxifma });
            fm.addObject(buildKernelObject(b, .{
                .name = "libexact-fuzz-k-x86-avxifma",
                .prefix = "x86_avxifma",
                .lane_width = 4,
                .target = makeTierTarget(b, target, feats),
            }, fuzz_opt, kernel_pic));
        }
        if (has_obj_x86_avx2) {
            const feats = std.Target.x86.featureSet(&.{.avx2});
            fm.addObject(buildKernelObject(b, .{
                .name = "libexact-fuzz-k-x86-avx2",
                .prefix = "x86_avx2",
                .lane_width = 4,
                .target = makeTierTarget(b, target, feats),
            }, fuzz_opt, kernel_pic));
        }
        if (has_obj_aarch64_sve2) {
            const feats = std.Target.aarch64.featureSet(&.{.sve2});
            fm.addObject(buildKernelObject(b, .{
                .name = "libexact-fuzz-k-aarch64-sve2",
                .prefix = "aarch64_sve2",
                .lane_width = 4,
                .target = makeTierTarget(b, target, feats),
            }, fuzz_opt, kernel_pic));
        }
        if (has_obj_riscv64_rvv) {
            const feats = std.Target.riscv.featureSet(&.{.v});
            fm.addObject(buildKernelObject(b, .{
                .name = "libexact-fuzz-k-riscv64-rvv",
                .prefix = "riscv64_rvv",
                .lane_width = 4,
                .target = makeTierTarget(b, target, feats),
            }, fuzz_opt, kernel_pic));
        }
        break :blk fm;
    } else mod;

    const fuzz_c_api_mod = if (optimize == .debug) blk: {
        const fc = b.createModule(.{
            .root_source_file = b.path("src/c_api.zig"),
            .target = target,
            .optimize = fuzz_opt,
        });
        fc.addImport("libexact", fuzz_lib_mod);
        break :blk fc;
    } else c_api_target_mod;

    const fuzz_exe_mod = b.createModule(.{
        .root_source_file = b.path("tools/fuzz/fuzz_main.zig"),
        .target = target,
        .optimize = fuzz_opt,
    });
    fuzz_exe_mod.addImport("libexact", fuzz_lib_mod);
    fuzz_exe_mod.addImport("c_api", fuzz_c_api_mod);
    const fuzz_exe = b.addExecutable(.{
        .name = "libexact-fuzz",
        .root_module = fuzz_exe_mod,
        .use_llvm = true,
    });
    const fuzz_run = b.addRunArtifact(fuzz_exe);
    fuzz_run.addPassthruArgs();
    const fuzz_step = b.step("fuzz", "Run 1,000,000+ iteration reproducible property-based fuzz campaign across all public APIs");
    fuzz_step.dependOn(&fuzz_run.step);

    const test_filters = b.option([]const []const u8, "test-filter", "Filter unit tests by name") orelse &.{};

    const fuzz_test_mod = b.createModule(.{
        .root_source_file = b.path("tests/fuzz_public_api.zig"),
        .target = target,
        .optimize = optimize,
    });
    fuzz_test_mod.addImport("libexact", mod);
    fuzz_test_mod.addImport("c_api", c_api_target_mod);
    const fuzz_unit_tests = b.addTest(.{
        .name = "libexact-fuzz-tests",
        .root_module = fuzz_test_mod,
        .filters = test_filters,
        .use_llvm = true,
    });
    const test_fuzz_step = b.step("test-fuzz", "Run native Zig std.testing.fuzz tests (pass --fuzz for continuous fuzzing)");
    test_fuzz_step.dependOn(&b.addRunArtifact(fuzz_unit_tests).step);

    // ---- Pure Zig CI & Release Tools (`test-c-abi`, `cross-check`, `package-rc`)

    const test_c_abi_mod = b.createModule(.{
        .root_source_file = b.path("tools/ci/test_c_abi.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });
    test_c_abi_mod.addImport("tools_lib", tools_lib_mod);
    const test_c_abi_exe = b.addExecutable(.{
        .name = "test-c-abi",
        .root_module = test_c_abi_mod,
    });
    const test_c_abi_run = b.addRunArtifact(test_c_abi_exe);
    test_c_abi_run.step.dependOn(b.getInstallStep());
    test_c_abi_run.addArgs(&.{ "--zig", b.graph.zig_exe, "--prefix", "zig-out" });
    test_c_abi_run.addPassthruArgs();
    const test_c_abi_step = b.step("test-c-abi", "Run strict C99/C++17 header checks and static/shared C ABI smoke tests");
    test_c_abi_step.dependOn(&test_c_abi_run.step);

    const cross_matrix_mod = b.createModule(.{
        .root_source_file = b.path("tools/ci/cross_matrix.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });
    cross_matrix_mod.addImport("tools_lib", tools_lib_mod);
    const cross_matrix_exe = b.addExecutable(.{
        .name = "cross-matrix",
        .root_module = cross_matrix_mod,
    });
    const cross_matrix_run = b.addRunArtifact(cross_matrix_exe);
    cross_matrix_run.addArgs(&.{ "--zig", b.graph.zig_exe });
    cross_matrix_run.addPassthruArgs();
    const cross_check_step = b.step("cross-check", "Cross-compile all 18 supported architecture/OS/freestanding targets");
    cross_check_step.dependOn(&cross_matrix_run.step);

    const package_rc_mod = b.createModule(.{
        .root_source_file = b.path("tools/release/package_rc.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });
    package_rc_mod.addImport("tools_lib", tools_lib_mod);
    const package_rc_exe = b.addExecutable(.{
        .name = "package-rc",
        .root_module = package_rc_mod,
    });
    const package_rc_run = b.addRunArtifact(package_rc_exe);
    package_rc_run.addArgs(&.{ "--zig", b.graph.zig_exe });
    package_rc_run.addPassthruArgs();
    const package_rc_step = b.step("package-rc", "Package stripped ReleaseFast multi-target tarballs, PROVENANCE.txt, and SHA256SUMS");
    package_rc_step.dependOn(&package_rc_run.step);

    // ---- Unit tests ---------------------------------------------------------

    const test_step = b.step("test", "Run libexact unit tests, C ABI tests, and tooling tests");
    const core_tests = b.addTest(.{
        .root_module = mod,
        .filters = test_filters,
        .use_llvm = true,
    });
    test_step.dependOn(&b.addRunArtifact(core_tests).step);

    if (!is_freestanding_or_wasm) {
        const c_api_tests = b.addTest(.{
            .root_module = c_api_target_mod,
            .filters = test_filters,
            .use_llvm = true,
        });
        test_step.dependOn(&b.addRunArtifact(c_api_tests).step);

        const ref_test_mod = b.createModule(.{
            .root_source_file = b.path("tests/reference_vectors.zig"),
            .target = target,
            .optimize = optimize,
        });
        ref_test_mod.addImport("libexact", mod);
        const ref_tests = b.addTest(.{
            .name = "libexact-reference-vectors",
            .root_module = ref_test_mod,
            .filters = test_filters,
            .use_llvm = true,
        });
        const ref_run = b.addRunArtifact(ref_tests);
        test_step.dependOn(&ref_run.step);
        const test_ref_step = b.step("test-ref", "Run published standard mathematical & DSP Known-Answer Test (KAT) vectors");
        test_ref_step.dependOn(&ref_run.step);

        const generic_inst_mod = b.createModule(.{
            .root_source_file = b.path("tests/generic_instantiation.zig"),
            .target = target,
            .optimize = optimize,
        });
        generic_inst_mod.addImport("libexact", mod);
        const generic_inst_tests = b.addTest(.{
            .name = "libexact-generic-instantiation",
            .root_module = generic_inst_mod,
            .filters = test_filters,
            .use_llvm = true,
        });
        test_step.dependOn(&b.addRunArtifact(generic_inst_tests).step);
    }

    // Tooling unit tests
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = tools_lib_mod })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = audit_safety_mod })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = audit_limits_mod })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = audit_codebase_mod })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = audit_generics_mod })).step);
    test_step.dependOn(&b.addRunArtifact(gen_doctests_tests).step);
}
