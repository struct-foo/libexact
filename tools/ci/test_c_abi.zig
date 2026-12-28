//! Pure Zig C99 / C++17 Header & Static/Shared C ABI Verification Tool (`zig build test-c-abi`).
//!
//! Replaces shell scripts in CI by invoking `zig cc` / `zig c++` (or system `clang`)
//! directly to verify:
//!   1. Strict C99 (`-std=c99 -Wall -Wextra -Wpedantic -Werror`) compilation of `include/libexact.h`
//!   2. Strict C++17 (`-std=c++17 -Wall -Wextra -Wpedantic -Werror`) compilation of `include/libexact.h`
//!   3. Linking and executing `tests/c_smoke.c` against both static and shared libraries.
//!
//! Usage:
//!   test-c-abi [--zig <zig-bin>] [--prefix <zig-out-dir>] [--header <include/libexact.h>]

const std = @import("std");
const builtin = @import("builtin");
const tl = @import("tools_lib");

fn runOrFail(
    alloc: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    label: []const u8,
    argv: []const []const u8,
) !void {
    var res = try tl.proc.runTimed(alloc, io, .{
        .argv = argv,
        .environ_map = env_map,
        .timeout_s = 120,
    });
    defer res.deinit(alloc);
    if (res.timed_out or res.signaled or (res.exit_code orelse 1) != 0) {
        std.debug.print("FAIL [{s}] (exit={?}, timed_out={}, signaled={}):\n{s}\n{s}\n", .{
            label,
            res.exit_code,
            res.timed_out,
            res.signaled,
            res.stdout,
            res.stderr,
        });
        std.process.exit(1);
    }
    if (res.stdout.len > 0) {
        std.debug.print("[{s}] {s}", .{ label, res.stdout });
    }
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const env_map = init.environ_map;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());

    var zig_bin: []const u8 = "zig";
    var prefix: []const u8 = "zig-out";
    var header: []const u8 = "include/libexact.h";
    var smoke_src: []const u8 = "tests/c_smoke.c";

    var ai: usize = 1;
    while (ai < argv.len) : (ai += 1) {
        const arg = argv[ai];
        if (std.mem.eql(u8, arg, "--zig") and ai + 1 < argv.len) {
            ai += 1;
            zig_bin = argv[ai];
        } else if (std.mem.eql(u8, arg, "--prefix") and ai + 1 < argv.len) {
            ai += 1;
            prefix = argv[ai];
        } else if (std.mem.eql(u8, arg, "--header") and ai + 1 < argv.len) {
            ai += 1;
            header = argv[ai];
        } else if (std.mem.eql(u8, arg, "--smoke") and ai + 1 < argv.len) {
            ai += 1;
            smoke_src = argv[ai];
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            std.debug.print("usage: test-c-abi [--zig BIN] [--prefix DIR] [--header PATH] [--smoke PATH]\n", .{});
            return;
        } else {
            std.debug.print("test-c-abi: unknown argument: {s}\n", .{arg});
            std.process.exit(2);
        }
    }

    var tmp = try tl.fs_util.TempDir.create(alloc, io, env_map, "libexact-c-abi");
    defer tmp.deinit(alloc, io);

    const inc_dir = try std.fs.path.join(alloc, &.{ prefix, "include" });
    defer alloc.free(inc_dir);
    const lib_dir = try std.fs.path.join(alloc, &.{ prefix, "lib" });
    defer alloc.free(lib_dir);

    const inc_flag = try std.fmt.allocPrint(alloc, "-I{s}", .{inc_dir});
    defer alloc.free(inc_flag);
    const hdr_inc_dir = std.fs.path.dirname(header) orelse "include";
    const hdr_inc_flag = try std.fmt.allocPrint(alloc, "-I{s}", .{hdr_inc_dir});
    defer alloc.free(hdr_inc_flag);

    // 1. Strict C99 & C++17 header compilation checks via `zig cc` / `zig c++` (portable across Linux/macOS/Windows).
    // Note: compile tiny translation units to object files rather than `-fsyntax-only`,
    // which avoids `zig cc`'s cache rename quirk when no `.o` output is emitted.
    const hdr_basename = std.fs.path.basename(header);
    const tu_src = try std.fmt.allocPrint(alloc, "#include \"{s}\"\nint libexact_header_syntax_ok(void) {{ return 0; }}\n", .{hdr_basename});
    defer alloc.free(tu_src);

    const c99_src = try std.fs.path.join(alloc, &.{ tmp.path, "hdr_check.c" });
    defer alloc.free(c99_src);
    const c99_obj = try std.fs.path.join(alloc, &.{ tmp.path, "hdr_check_c99.o" });
    defer alloc.free(c99_obj);
    try tl.fs_util.writeFileAll(io, c99_src, tu_src);

    const cpp_src = try std.fs.path.join(alloc, &.{ tmp.path, "hdr_check.cpp" });
    defer alloc.free(cpp_src);
    const cpp_obj = try std.fs.path.join(alloc, &.{ tmp.path, "hdr_check_cpp17.o" });
    defer alloc.free(cpp_obj);
    try tl.fs_util.writeFileAll(io, cpp_src, tu_src);

    try runOrFail(alloc, io, env_map, "header-c99", &.{
        zig_bin,    "cc",
        "-std=c99", "-Wall",
        "-Wextra",  "-Wpedantic",
        "-Werror",  hdr_inc_flag,
        "-c",       c99_src,
        "-o",       c99_obj,
    });
    try runOrFail(alloc, io, env_map, "header-cpp17", &.{
        zig_bin,      "c++",
        "-std=c++17", "-Wall",
        "-Wextra",    "-Wpedantic",
        "-Werror",    hdr_inc_flag,
        "-c",         cpp_src,
        "-o",         cpp_obj,
    });

    // 2. Link & run C smoke test against static library.
    const exe_ext: []const u8 = if (builtin.os.tag == .windows) ".exe" else "";
    const static_exe_name = try std.fmt.allocPrint(alloc, "c_smoke_static{s}", .{exe_ext});
    defer alloc.free(static_exe_name);
    const static_exe = try std.fs.path.join(alloc, &.{ tmp.path, static_exe_name });
    defer alloc.free(static_exe);

    if (comptime builtin.os.tag == .windows) {
        const static_lib = try std.fs.path.join(alloc, &.{ lib_dir, "exact-static.lib" });
        defer alloc.free(static_lib);
        try runOrFail(alloc, io, env_map, "compile-c-static", &.{
            zig_bin,    "cc",
            "-std=c99", "-DEXACT_STATIC",
            "-Wall",    "-Wextra",
            "-Werror",  inc_flag,
            smoke_src,  static_lib,
            "-o",       static_exe,
        });
        try runOrFail(alloc, io, env_map, "run-c-static", &.{static_exe});

        const dll_lib = try std.fs.path.join(alloc, &.{ lib_dir, "exact.lib" });
        defer alloc.free(dll_lib);
        const shared_exe_name = try std.fmt.allocPrint(alloc, "c_smoke_shared{s}", .{exe_ext});
        defer alloc.free(shared_exe_name);
        const shared_exe = try std.fs.path.join(alloc, &.{ tmp.path, shared_exe_name });
        defer alloc.free(shared_exe);
        const dll_src = try std.fs.path.join(alloc, &.{ prefix, "bin", "exact.dll" });
        defer alloc.free(dll_src);
        const dll_dst = try std.fs.path.join(alloc, &.{ tmp.path, "exact.dll" });
        defer alloc.free(dll_dst);
        if (tl.fs_util.pathExists(io, dll_src)) {
            try tl.fs_util.copyFile(io, dll_src, dll_dst);
        }
        try runOrFail(alloc, io, env_map, "compile-c-shared", &.{
            zig_bin,    "cc",
            "-std=c99", "-Wall",
            "-Wextra",  "-Werror",
            inc_flag,   smoke_src,
            dll_lib,    "-o",
            shared_exe,
        });
        try runOrFail(alloc, io, env_map, "run-c-shared", &.{shared_exe});
    } else {
        const static_lib = try std.fs.path.join(alloc, &.{ lib_dir, "libexact.a" });
        defer alloc.free(static_lib);
        try runOrFail(alloc, io, env_map, "compile-c-static", &.{
            zig_bin,     "cc",
            "-std=c99",  "-Wall",
            "-Wextra",   "-Werror",
            inc_flag,    smoke_src,
            static_lib,  "-lm",
            "-lpthread", "-o",
            static_exe,
        });
        try runOrFail(alloc, io, env_map, "run-c-static", &.{static_exe});

        // 3. Link & run C smoke test against shared library.
        const shared_exe = try std.fs.path.join(alloc, &.{ tmp.path, "c_smoke_shared" });
        defer alloc.free(shared_exe);
        const lib_flag = try std.fmt.allocPrint(alloc, "-L{s}", .{lib_dir});
        defer alloc.free(lib_flag);
        const abs_lib = try std.Io.Dir.cwd().realPathFileAlloc(io, lib_dir, alloc);
        defer alloc.free(abs_lib);
        const rpath_flag = try std.fmt.allocPrint(alloc, "-Wl,-rpath,{s}", .{abs_lib});
        defer alloc.free(rpath_flag);

        try runOrFail(alloc, io, env_map, "compile-c-shared", &.{
            zig_bin,     "cc",
            "-std=c99",  "-Wall",
            "-Wextra",   "-Werror",
            inc_flag,    smoke_src,
            lib_flag,    rpath_flag,
            "-lexact",   "-lm",
            "-lpthread", "-o",
            shared_exe,
        });
        try runOrFail(alloc, io, env_map, "run-c-shared", &.{shared_exe});
    }

    std.debug.print("test-c-abi OK: C99/C++17 headers + static/shared smoke tests passed.\n", .{});
}
