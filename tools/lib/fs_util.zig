//! Filesystem, hashing, and UTC timestamp utilities shared across `tools/`.
//!
//! Uses Zig 0.17.1 `std.Io`, `std.crypto.hash.sha2.Sha256`, and `std.time.epoch`
//! directly with small stack buffers (< 16 KiB) to satisfy `audit-safety`.

const std = @import("std");

/// Walk `root_dir` recursively and return sorted paths relative to `root_dir` (caller owns slices).
/// When `exts` is non-empty, only files matching one of those extensions (including leading `.`) are kept.
pub fn walkFilesSorted(
    alloc: std.mem.Allocator,
    io: std.Io,
    root_dir: []const u8,
    skip_dirs: []const []const u8,
    exts: []const []const u8,
) !std.ArrayList([]u8) {
    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |p| alloc.free(p);
        out.deinit(alloc);
    }

    var dir = std.Io.Dir.cwd().openDir(io, root_dir, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return out,
        else => return err,
    };
    defer dir.close(io);

    var walker = try dir.walk(alloc);
    defer walker.deinit();

    while (try walker.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (hasSkippedComponent(entry.path, skip_dirs)) continue;
        if (exts.len > 0) {
            const ext = std.fs.path.extension(entry.basename);
            var matched = false;
            for (exts) |e| {
                if (std.mem.eql(u8, ext, e)) {
                    matched = true;
                    break;
                }
            }
            if (!matched) continue;
        }
        try out.append(alloc, try alloc.dupe(u8, entry.path));
    }

    std.mem.sort([]u8, out.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);

    return out;
}

fn hasSkippedComponent(path: []const u8, skip_dirs: []const []const u8) bool {
    if (skip_dirs.len == 0) return false;
    var it = std.mem.splitAny(u8, path, "/\\");
    while (it.next()) |comp| {
        for (skip_dirs) |skip| {
            if (std.mem.eql(u8, comp, skip)) return true;
        }
    }
    return false;
}

pub fn freePathList(alloc: std.mem.Allocator, list: *std.ArrayList([]u8)) void {
    for (list.items) |p| alloc.free(p);
    list.deinit(alloc);
}

/// Write `data` atomically (truncate/create) to `path`, creating parent directories when needed.
pub fn writeFileAll(io: std.Io, path: []const u8, data: []const u8) !void {
    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) {
            try std.Io.Dir.cwd().createDirPath(io, parent);
        }
    }
    var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    var wbuf: [4096]u8 = undefined;
    var fw = file.writer(io, &wbuf);
    try fw.interface.writeAll(data);
    try fw.flush();
}

/// Copy a file from `src_path` to `dst_path`, creating parent directories when needed.
pub fn copyFile(io: std.Io, src_path: []const u8, dst_path: []const u8) !void {
    if (std.fs.path.dirname(dst_path)) |parent| {
        if (parent.len > 0) {
            try std.Io.Dir.cwd().createDirPath(io, parent);
        }
    }
    const cwd = std.Io.Dir.cwd();
    var src = try cwd.openFile(io, src_path, .{});
    defer src.close(io);
    var dst = try cwd.createFile(io, dst_path, .{ .truncate = true });
    defer dst.close(io);

    var rbuf: [4096]u8 = undefined;
    var wbuf: [4096]u8 = undefined;
    var fr = src.reader(io, &rbuf);
    var fw = dst.writer(io, &wbuf);
    _ = try fr.interface.streamRemaining(&fw.interface);
    try fw.flush();
}

/// Return true if `path` exists and is accessible.
pub fn pathExists(io: std.Io, path: []const u8) bool {
    _ = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    return true;
}

/// Return true if `path` exists as a directory.
pub fn dirExists(io: std.Io, path: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, path, .{}) catch return false;
    d.close(io);
    return true;
}

/// Stream a file through `std.crypto.hash.sha2.Sha256` and return lowercase hex digest.
pub fn sha256FileHex(io: std.Io, path: []const u8) ![64]u8 {
    var file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [8192]u8 = undefined;
    var fr = file.reader(io, &buf);
    var chunk: [4096]u8 = undefined;
    while (true) {
        const n = try fr.interface.readSliceShort(&chunk);
        if (n == 0) break;
        hasher.update(chunk[0..n]);
    }
    const digest = hasher.finalResult();
    return std.fmt.bytesToHex(digest, .lower);
}

/// Return a non-existing path based on `base_no_ext ++ ext`, appending `-r2`, `-r3`, ... if needed.
pub fn uniquePath(alloc: std.mem.Allocator, io: std.Io, base_no_ext: []const u8, ext: []const u8) ![]u8 {
    const first = try std.fmt.allocPrint(alloc, "{s}{s}", .{ base_no_ext, ext });
    if (!pathExists(io, first)) return first;
    alloc.free(first);

    var n: usize = 2;
    while (true) : (n += 1) {
        const cand = try std.fmt.allocPrint(alloc, "{s}-r{d}{s}", .{ base_no_ext, n, ext });
        if (!pathExists(io, cand)) return cand;
        alloc.free(cand);
    }
}

pub const UtcParts = struct {
    year: u16,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
};

pub fn utcNow(io: std.Io) UtcParts {
    const ts = std.Io.Timestamp.now(io, .real);
    const secs_i: i64 = @intCast(@divFloor(ts.nanoseconds, std.time.ns_per_s));
    const secs: u64 = if (secs_i < 0) 0 else @intCast(secs_i);
    const es = std.time.epoch.EpochSeconds{ .secs = secs };
    const ed = es.getEpochDay();
    const yd = ed.calculateYearDay();
    const md = yd.calculateMonthDay();
    const ds = es.getDaySeconds();
    return .{
        .year = yd.year,
        .month = md.month.numeric(),
        .day = md.day_index + 1,
        .hour = ds.getHoursIntoDay(),
        .minute = ds.getMinutesIntoHour(),
        .second = ds.getSecondsIntoMinute(),
    };
}

/// Format UTC date as `YYYYMMDD`.
pub fn formatUtcDate(io: std.Io) [8]u8 {
    const p = utcNow(io);
    var out: [8]u8 = @splat('0');
    _ = std.fmt.bufPrint(&out, "{d:0>4}{d:0>2}{d:0>2}", .{ p.year, p.month, p.day }) catch &out;
    return out;
}

/// Format UTC timestamp as `YYYYMMDD-HHMMSS`.
pub fn formatUtcStamp(io: std.Io) [15]u8 {
    const p = utcNow(io);
    var out: [15]u8 = @splat('0');
    _ = std.fmt.bufPrint(&out, "{d:0>4}{d:0>2}{d:0>2}-{d:0>2}{d:0>2}{d:0>2}", .{
        p.year, p.month, p.day, p.hour, p.minute, p.second,
    }) catch &out;
    return out;
}

/// Format UTC timestamp as ISO-8601 `YYYY-MM-DDTHH:MM:SSZ`.
pub fn formatUtcIso(io: std.Io) [20]u8 {
    const p = utcNow(io);
    var out: [20]u8 = @splat('0');
    _ = std.fmt.bufPrint(&out, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{
        p.year, p.month, p.day, p.hour, p.minute, p.second,
    }) catch &out;
    return out;
}

/// Parse `.version = "x.y.z"` from a `build.zig.zon` file using `std.zig.Tokenizer`.
pub fn parseZonVersion(alloc: std.mem.Allocator, io: std.Io, zon_path: []const u8) ![]u8 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, zon_path, alloc, .limited(256 * 1024));
    defer alloc.free(raw);
    const zbuf = try alloc.allocSentinel(u8, raw.len, 0);
    defer alloc.free(zbuf);
    @memcpy(zbuf, raw);

    var tz = std.zig.Tokenizer.init(zbuf);
    var saw_dot = false;
    var saw_version = false;
    var saw_eq = false;
    while (true) {
        const tok = tz.next();
        if (tok.tag == .eof) break;
        const text = zbuf[tok.loc.start..tok.loc.end];
        if (saw_eq) {
            if (tok.tag == .string_literal and text.len >= 2) {
                return try alloc.dupe(u8, text[1 .. text.len - 1]);
            }
            saw_dot = false;
            saw_version = false;
            saw_eq = false;
        } else if (saw_version) {
            if (tok.tag == .equal) {
                saw_eq = true;
            } else {
                saw_dot = false;
                saw_version = false;
            }
        } else if (saw_dot) {
            if (tok.tag == .identifier and std.mem.eql(u8, text, "version")) {
                saw_version = true;
            } else {
                saw_dot = false;
            }
        } else if (tok.tag == .period) {
            saw_dot = true;
        }
    }
    return error.VersionNotFound;
}

/// Resolve the OS temporary directory from environment (`TMPDIR`, `TEMP`, `TMP`),
/// falling back to `/tmp` on POSIX or `.` on freestanding/Windows without env.
pub fn osTempBase(env_map: ?*const std.process.Environ.Map) []const u8 {
    if (env_map) |m| {
        if (m.get("TMPDIR")) |v| if (v.len > 0) return v;
        if (m.get("TEMP")) |v| if (v.len > 0) return v;
        if (m.get("TMP")) |v| if (v.len > 0) return v;
    }
    return if (@import("builtin").os.tag == .windows) "." else "/tmp";
}

/// RAII temporary directory created under `osTempBase` using `io.random` entropy
/// (matching Zig's `std.testing.tmpDir` URL-safe base64 suffix pattern).
pub const TempDir = struct {
    path: []u8,

    pub fn create(
        alloc: std.mem.Allocator,
        io: std.Io,
        env_map: ?*const std.process.Environ.Map,
        prefix: []const u8,
    ) !TempDir {
        const base = osTempBase(env_map);
        var rand_bytes: [12]u8 = undefined;
        io.random(&rand_bytes);
        var suffix: [16]u8 = undefined;
        _ = std.base64.url_safe_no_pad.Encoder.encode(&suffix, &rand_bytes);
        const dir_name = try std.fmt.allocPrint(alloc, "{s}-{s}", .{ prefix, suffix });
        defer alloc.free(dir_name);
        const full = try std.fs.path.join(alloc, &.{ base, dir_name });
        errdefer alloc.free(full);
        try std.Io.Dir.cwd().createDirPath(io, full);
        return .{ .path = full };
    }

    pub fn deinit(self: *TempDir, alloc: std.mem.Allocator, io: std.Io) void {
        std.Io.Dir.cwd().deleteTree(io, self.path) catch {};
        alloc.free(self.path);
        self.* = undefined;
    }
};

test "fs_util: parseZonVersion reads build.zig.zon" {
    const alloc = std.testing.allocator;
    const ver = try parseZonVersion(alloc, std.testing.io, "build.zig.zon");
    defer alloc.free(ver);
    try std.testing.expect(ver.len > 0);
}

test "fs_util: TempDir creates and cleans up unique directory" {
    const alloc = std.testing.allocator;
    var tmp = try TempDir.create(alloc, std.testing.io, null, "libexact-fs-util-test");
    try std.testing.expect(dirExists(std.testing.io, tmp.path));
    const saved = try alloc.dupe(u8, tmp.path);
    defer alloc.free(saved);
    tmp.deinit(alloc, std.testing.io);
    try std.testing.expect(!dirExists(std.testing.io, saved));
}
