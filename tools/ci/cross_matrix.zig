//! Pure Zig Multi-Architecture Cross-Compilation Matrix Verifier (`zig build cross-check`).
//!
//! Replaces bash scripts in CI by invoking `zig build` across every supported
//! target architecture, ISA tier, dispatch mode, and freestanding configuration.
//!
//! Usage:
//!   cross-matrix [--zig BIN]

const std = @import("std");
const tl = @import("tools_lib");

const TargetJob = struct {
    name: []const u8,
    target: []const u8,
    cpu: []const u8,
    dispatch: []const u8,
    optimize: []const u8 = "ReleaseSafe",
};

const matrix = [_]TargetJob{
    // x86_64 spectrum (SSE2 baseline, AVX2+FMA, AVX-512, AVX-IFMA, Windows, macOS, freestanding)
    .{ .name = "x86_64-linux-baseline-auto", .target = "x86_64-linux-gnu", .cpu = "baseline", .dispatch = "auto" },
    .{ .name = "x86_64-linux-avx2-auto", .target = "x86_64-linux-gnu", .cpu = "x86_64_v3", .dispatch = "auto" },
    .{ .name = "x86_64-linux-avx512-auto", .target = "x86_64-linux-gnu", .cpu = "znver5", .dispatch = "auto" },
    .{ .name = "x86_64-linux-avxifma-comptime", .target = "x86_64-linux-gnu", .cpu = "arrowlake", .dispatch = "comptime" },
    .{ .name = "x86_64-windows-auto", .target = "x86_64-windows-gnu", .cpu = "baseline", .dispatch = "auto" },
    .{ .name = "x86_64-macos-comptime", .target = "x86_64-macos", .cpu = "x86_64_v3", .dispatch = "comptime" },
    .{ .name = "x86_64-freestanding-comptime", .target = "x86_64-freestanding", .cpu = "x86_64_v3", .dispatch = "comptime" },

    // ARM64 spectrum (NEON baseline, Cortex-A76 Pi 5, Neoverse V2 SVE2, Apple Silicon, Windows ARM64, freestanding)
    .{ .name = "aarch64-linux-baseline-auto", .target = "aarch64-linux-gnu", .cpu = "baseline", .dispatch = "auto" },
    .{ .name = "aarch64-linux-cortex_a76-comptime", .target = "aarch64-linux-gnu", .cpu = "cortex_a76", .dispatch = "comptime" },
    .{ .name = "aarch64-linux-neoverse_v2-comptime", .target = "aarch64-linux-gnu", .cpu = "neoverse_v2", .dispatch = "comptime" },
    .{ .name = "aarch64-macos-apple_m3-comptime", .target = "aarch64-macos", .cpu = "apple_m3", .dispatch = "comptime" },
    .{ .name = "aarch64-windows-comptime", .target = "aarch64-windows-gnu", .cpu = "baseline", .dispatch = "comptime" },
    .{ .name = "aarch64-freestanding-cortex_a76", .target = "aarch64-freestanding", .cpu = "cortex_a76", .dispatch = "comptime" },

    // RISC-V 64 (baseline + RVV 1.0)
    .{ .name = "riscv64-linux-baseline-auto", .target = "riscv64-linux-gnu", .cpu = "baseline", .dispatch = "auto" },
    .{ .name = "riscv64-linux-rvv-comptime", .target = "riscv64-linux-gnu", .cpu = "baseline+v", .dispatch = "comptime" },

    // WebAssembly freestanding (scalar + SIMD128)
    .{ .name = "wasm32-freestanding-scalar", .target = "wasm32-freestanding", .cpu = "baseline", .dispatch = "auto" },
    .{ .name = "wasm32-freestanding-simd128", .target = "wasm32-freestanding", .cpu = "baseline+simd128", .dispatch = "comptime" },
    .{ .name = "wasm64-freestanding-simd128", .target = "wasm64-freestanding", .cpu = "baseline+simd128", .dispatch = "comptime" },
};

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const env_map = init.environ_map;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());

    var zig_bin: []const u8 = "zig";
    var ai: usize = 1;
    while (ai < argv.len) : (ai += 1) {
        if (std.mem.eql(u8, argv[ai], "--zig") and ai + 1 < argv.len) {
            ai += 1;
            zig_bin = argv[ai];
        } else if (std.mem.eql(u8, argv[ai], "-h") or std.mem.eql(u8, argv[ai], "--help")) {
            std.debug.print("usage: cross-matrix [--zig BIN]\n", .{});
            return;
        } else {
            std.debug.print("cross-matrix: unknown argument: {s}\n", .{argv[ai]});
            std.process.exit(2);
        }
    }

    var tmp = try tl.fs_util.TempDir.create(alloc, io, env_map, "libexact-xcompile");
    defer tmp.deinit(alloc, io);

    for (matrix, 0..) |job, idx| {
        const prefix = try std.fs.path.join(alloc, &.{ tmp.path, job.name });
        defer alloc.free(prefix);
        const t_arg = try std.fmt.allocPrint(alloc, "-Dtarget={s}", .{job.target});
        defer alloc.free(t_arg);
        const c_arg = try std.fmt.allocPrint(alloc, "-Dcpu={s}", .{job.cpu});
        defer alloc.free(c_arg);
        const d_arg = try std.fmt.allocPrint(alloc, "-Ddispatch={s}", .{job.dispatch});
        defer alloc.free(d_arg);
        const o_arg = try std.fmt.allocPrint(alloc, "-Doptimize={s}", .{job.optimize});
        defer alloc.free(o_arg);

        var res = try tl.proc.runTimed(alloc, io, .{
            .argv = &.{ zig_bin, "build", o_arg, t_arg, c_arg, d_arg, "--prefix", prefix },
            .environ_map = env_map,
            .timeout_s = 300,
        });
        defer res.deinit(alloc);
        if (res.timed_out or res.signaled or (res.exit_code orelse 1) != 0) {
            std.debug.print("FAIL [{d}/{d}] {s}:\n{s}\n{s}\n", .{
                idx + 1,
                matrix.len,
                job.name,
                res.stdout,
                res.stderr,
            });
            std.process.exit(1);
        }
        std.debug.print("OK   [{d: >2}/{d}] {s} ({d:.2}s)\n", .{
            idx + 1,
            matrix.len,
            job.name,
            res.elapsedSec(),
        });
    }
    std.debug.print("cross-matrix OK: all {d} multi-arch targets compiled cleanly.\n", .{matrix.len});
}
