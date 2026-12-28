//! Reproducible Release Packaging Tool (`zig build package-rc`).
//!
//! Builds stripped ReleaseFast multi-target library distributions, `PROVENANCE.txt`,
//! and native `std.crypto.hash.sha2.Sha256` `SHA256SUMS` into `zig-out/dist/v<VERSION>/`:
//!   - `libexact-<ver>-linux-x86_64.tar.gz`   (portable runtime-dispatch x86_64)
//!   - `libexact-<ver>-linux-aarch64.tar.gz`  (portable runtime-dispatch ARM64 NEON/SVE2)
//!   - `libexact-<ver>-linux-riscv64.tar.gz`  (portable runtime-dispatch RISC-V 64)
//!   - `libexact-<ver>-windows-x86_64.tar.gz` (Windows x86_64 DLL + static lib)
//!   - `libexact-<ver>-wasm32-simd128.tar.gz` (WebAssembly SIMD128 freestanding archive)
//!
//! Usage:
//!   package-rc [--zig BIN] [--out-dir DIR]

const std = @import("std");
const tl = @import("tools_lib");

const TargetVariant = struct {
    label: []const u8,
    target_triple: []const u8,
    cpu: []const u8,
    dispatch: []const u8,
};

const variants = [_]TargetVariant{
    .{ .label = "linux-x86_64", .target_triple = "x86_64-linux-gnu", .cpu = "baseline", .dispatch = "auto" },
    .{ .label = "linux-aarch64", .target_triple = "aarch64-linux-gnu", .cpu = "baseline", .dispatch = "auto" },
    .{ .label = "linux-riscv64", .target_triple = "riscv64-linux-gnu", .cpu = "baseline", .dispatch = "auto" },
    .{ .label = "macos-aarch64", .target_triple = "aarch64-macos", .cpu = "apple_m1", .dispatch = "comptime" },
    .{ .label = "windows-x86_64", .target_triple = "x86_64-windows-gnu", .cpu = "baseline", .dispatch = "auto" },
    .{ .label = "wasm32-simd128", .target_triple = "wasm32-freestanding", .cpu = "baseline+simd128", .dispatch = "comptime" },
};

fn captureFirstLine(alloc: std.mem.Allocator, io: std.Io, env_map: *const std.process.Environ.Map, argv: []const []const u8) ![]u8 {
    var r = tl.proc.runTimed(alloc, io, .{ .argv = argv, .environ_map = env_map, .timeout_s = 15 }) catch {
        return try alloc.dupe(u8, "not-present");
    };
    defer r.deinit(alloc);
    if (r.exit_code != 0) return try alloc.dupe(u8, "not-present");
    const first = if (std.mem.indexOfScalar(u8, r.stdout, '\n')) |nl| r.stdout[0..nl] else r.stdout;
    return try alloc.dupe(u8, std.mem.trim(u8, first, " \t\r"));
}

fn copyTree(alloc: std.mem.Allocator, io: std.Io, src_dir: []const u8, dst_dir: []const u8) !void {
    if (!tl.fs_util.dirExists(io, src_dir)) return;
    var files = try tl.fs_util.walkFilesSorted(alloc, io, src_dir, &.{}, &.{});
    defer tl.fs_util.freePathList(alloc, &files);
    for (files.items) |rel| {
        const s = try std.fs.path.join(alloc, &.{ src_dir, rel });
        defer alloc.free(s);
        const d = try std.fs.path.join(alloc, &.{ dst_dir, rel });
        defer alloc.free(d);
        try tl.fs_util.copyFile(io, s, d);
    }
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const env_map = init.environ_map;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());

    var zig_bin: []const u8 = "zig";
    var out_dir_override: ?[]const u8 = null;

    var ai: usize = 1;
    while (ai < argv.len) : (ai += 1) {
        const arg = argv[ai];
        if (std.mem.eql(u8, arg, "--zig") and ai + 1 < argv.len) {
            ai += 1;
            zig_bin = argv[ai];
        } else if (std.mem.eql(u8, arg, "--out-dir") and ai + 1 < argv.len) {
            ai += 1;
            out_dir_override = argv[ai];
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            std.debug.print("usage: package-rc [--zig BIN] [--out-dir DIR]\n", .{});
            return;
        } else {
            std.debug.print("package-rc: unknown argument: {s}\n", .{arg});
            std.process.exit(2);
        }
    }

    const version = try tl.fs_util.parseZonVersion(alloc, io, "build.zig.zon");
    defer alloc.free(version);

    const out_dir = if (out_dir_override) |d|
        try alloc.dupe(u8, d)
    else
        try std.fmt.allocPrint(alloc, "zig-out/dist/v{s}", .{version});
    defer alloc.free(out_dir);

    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir);

    var tmp = try tl.fs_util.TempDir.create(alloc, io, env_map, "libexact-pkg");
    defer tmp.deinit(alloc, io);

    var tarballs: std.ArrayList([]u8) = .empty;
    defer {
        for (tarballs.items) |t| alloc.free(t);
        tarballs.deinit(alloc);
    }

    for (variants) |v| {
        const prefix = try std.fs.path.join(alloc, &.{ tmp.path, v.label });
        defer alloc.free(prefix);
        const t_arg = try std.fmt.allocPrint(alloc, "-Dtarget={s}", .{v.target_triple});
        defer alloc.free(t_arg);
        const c_arg = try std.fmt.allocPrint(alloc, "-Dcpu={s}", .{v.cpu});
        defer alloc.free(c_arg);
        const d_arg = try std.fmt.allocPrint(alloc, "-Ddispatch={s}", .{v.dispatch});
        defer alloc.free(d_arg);

        var build_res = try tl.proc.runTimed(alloc, io, .{
            .argv = &.{ zig_bin, "build", "-Doptimize=ReleaseFast", "-Dstrip=true", t_arg, c_arg, d_arg, "--prefix", prefix },
            .environ_map = env_map,
            .timeout_s = 300,
        });
        defer build_res.deinit(alloc);
        if ((build_res.exit_code orelse 1) != 0) {
            std.debug.print("FAIL building {s}:\n{s}\n{s}\n", .{ v.label, build_res.stdout, build_res.stderr });
            std.process.exit(1);
        }

        const pkg_name = try std.fmt.allocPrint(alloc, "libexact-{s}-{s}", .{ version, v.label });
        defer alloc.free(pkg_name);
        const pkg_dir = try std.fs.path.join(alloc, &.{ tmp.path, "stage", pkg_name });
        defer alloc.free(pkg_dir);

        try copyTree(alloc, io, prefix, pkg_dir);
        for ([_][]const u8{ "LICENSE", "NOTICE", "README.md", "CHANGELOG.md" }) |doc_file| {
            if (tl.fs_util.pathExists(io, doc_file)) {
                const dst = try std.fs.path.join(alloc, &.{ pkg_dir, doc_file });
                defer alloc.free(dst);
                try tl.fs_util.copyFile(io, doc_file, dst);
            }
        }

        const tb_name = try std.fmt.allocPrint(alloc, "{s}.tar.gz", .{pkg_name});
        errdefer alloc.free(tb_name);
        const tb_path = try std.fs.path.join(alloc, &.{ out_dir, tb_name });
        defer alloc.free(tb_path);
        const stage_dir = try std.fs.path.join(alloc, &.{ tmp.path, "stage" });
        defer alloc.free(stage_dir);

        const tar_term = try tl.proc.runPassthrough(io, &.{ "tar", "-C", stage_dir, "-czf", tb_path, pkg_name }, .inherit, env_map);
        if (tar_term != .exited or tar_term.exited != 0) return error.TarFailed;

        const st = try cwd.statFile(io, tb_path, .{});
        std.debug.print("[libexact-release] packaged {s} ({d} bytes)\n", .{ tb_path, st.size });
        try tarballs.append(alloc, tb_name);
    }

    const zig_ver = try captureFirstLine(alloc, io, env_map, &.{ zig_bin, "version" });
    defer alloc.free(zig_ver);
    const git_rev = try captureFirstLine(alloc, io, env_map, &.{ "git", "rev-parse", "HEAD" });
    defer alloc.free(git_rev);
    const iso = tl.fs_util.formatUtcIso(io);

    const prov = try std.fmt.allocPrint(
        alloc,
        "libexact v{s}\nBuilt UTC: {s}\nGit HEAD:  {s}\nZig:       {s}\nLicense:   MIT\n",
        .{ version, iso, git_rev, zig_ver },
    );
    defer alloc.free(prov);
    const prov_path = try std.fs.path.join(alloc, &.{ out_dir, "PROVENANCE.txt" });
    defer alloc.free(prov_path);
    try tl.fs_util.writeFileAll(io, prov_path, prov);

    var sums: std.Io.Writer.Allocating = .init(alloc);
    defer sums.deinit();
    for (tarballs.items) |tb_name| {
        const tb_path = try std.fs.path.join(alloc, &.{ out_dir, tb_name });
        defer alloc.free(tb_path);
        const hex = try tl.fs_util.sha256FileHex(io, tb_path);
        try sums.writer.print("{s}  {s}\n", .{ hex, tb_name });
    }
    const sums_path = try std.fs.path.join(alloc, &.{ out_dir, "SHA256SUMS" });
    defer alloc.free(sums_path);
    try tl.fs_util.writeFileAll(io, sums_path, sums.written());
    std.debug.print("[libexact-release] wrote {s}\n", .{sums_path});
}
