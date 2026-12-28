//! Zig Doctest Extractor (`zig build doctest`).
//!
//! Scans specified `.zig` source files for fenced ` ```zig ` blocks inside `//!`
//! or `///` doc comments and emits a runnable Zig test harness importing `libexact`
//! so every documented code snippet is compiled and executed in CI.
//!
//! Enforces strict doctest discipline: unclosed fences fail the build
//! immediately rather than being silently ignored.
//!
//! Usage:
//!   gen-doctests <out_zig_file> <src_file_1> [<src_file_2> ...]

const std = @import("std");

const Block = struct {
    file: []const u8,
    line: usize,
    body: []const u8,
};

fn extractBlocks(alloc: std.mem.Allocator, rel_path: []const u8, src: []const u8, out: *std.ArrayList(Block)) !void {
    var it = std.mem.splitScalar(u8, src, '\n');
    var lineno: usize = 0;
    var in_block = false;
    var block_start: usize = 0;
    var cur: std.ArrayList(u8) = .empty;
    defer cur.deinit(alloc);

    while (it.next()) |raw| {
        lineno += 1;
        const line = std.mem.trimEnd(u8, raw, "\r");
        const trimmed = std.mem.trimStart(u8, line, " \t");

        const is_doc = std.mem.startsWith(u8, trimmed, "///") or std.mem.startsWith(u8, trimmed, "//!");
        if (!is_doc) {
            if (in_block) {
                return error.UnclosedDoctestFence;
            }
            continue;
        }
        var content = trimmed[3..];
        if (content.len > 0 and content[0] == ' ') content = content[1..];

        if (!in_block) {
            const ct = std.mem.trim(u8, content, " \t");
            if (std.mem.eql(u8, ct, "```zig")) {
                in_block = true;
                block_start = lineno;
                cur.clearRetainingCapacity();
            }
        } else {
            const ct = std.mem.trim(u8, content, " \t");
            if (std.mem.eql(u8, ct, "```")) {
                try out.append(alloc, .{
                    .file = try alloc.dupe(u8, rel_path),
                    .line = block_start,
                    .body = try alloc.dupe(u8, cur.items),
                });
                cur.clearRetainingCapacity();
                in_block = false;
            } else {
                try cur.appendSlice(alloc, content);
                try cur.append(alloc, '\n');
            }
        }
    }
    if (in_block) {
        return error.UnclosedDoctestFence;
    }
}

fn findExportedEntryFn(body: []const u8) ?[]const u8 {
    var it = std.mem.splitScalar(u8, body, '\n');
    while (it.next()) |raw| {
        const t = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.startsWith(u8, t, "pub fn ")) {
            const rest = t["pub fn ".len..];
            if (std.mem.indexOfScalar(u8, rest, '(')) |lp| {
                return std.mem.trim(u8, rest[0..lp], " \t");
            }
        }
    }
    return null;
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());

    if (argv.len < 3) {
        std.debug.print("usage: gen-doctests <out.zig> <file1.zig> [file2.zig ...]\n", .{});
        std.process.exit(2);
    }
    const out_path = argv[1];
    const cwd = std.Io.Dir.cwd();

    var blocks: std.ArrayList(Block) = .empty;
    defer {
        for (blocks.items) |b| {
            alloc.free(b.file);
            alloc.free(b.body);
        }
        blocks.deinit(alloc);
    }

    for (argv[2..]) |src_path| {
        const bytes = try cwd.readFileAlloc(io, src_path, alloc, .limited(8 << 20));
        defer alloc.free(bytes);
        extractBlocks(alloc, src_path, bytes, &blocks) catch |e| {
            std.debug.print("ERROR: {s} in {s}\n", .{ @errorName(e), src_path });
            std.process.exit(1);
        };
    }

    var aw: std.Io.Writer.Allocating = .init(alloc);
    defer aw.deinit();
    const w = &aw.writer;

    try w.writeAll(
        \\//! Auto-generated runnable Zig doctest suite (`zig build doctest`).
        \\const _dt_std = @import("std");
        \\const _dt_libexact = @import("libexact");
        \\comptime { _ = _dt_std; _ = _dt_libexact; }
        \\
    );

    if (blocks.items.len == 0) {
        std.debug.print("ERROR: no ```zig doctest blocks found in scanned files!\n", .{});
        std.process.exit(1);
    }

    for (blocks.items, 0..) |b, idx| {
        if (findExportedEntryFn(b.body)) |entry_name| {
            try w.print("const Doctest_{d} = struct {{\n", .{idx});
            if (std.mem.indexOf(u8, b.body, "const std ") == null) {
                try w.writeAll("    const std = _dt_std;\n");
            }
            if (std.mem.indexOf(u8, b.body, "const libexact ") == null) {
                try w.writeAll("    const libexact = _dt_libexact;\n");
            }
            try w.writeAll(b.body);
            try w.writeAll("};\n");
            try w.print("test \"doctest: {s}:{d} ({s})\" {{\n", .{ b.file, b.line, entry_name });
            try w.print("    try Doctest_{d}.{s}();\n", .{ idx, entry_name });
            try w.writeAll("}\n\n");
        } else {
            try w.print("test \"doctest: {s}:{d}\" {{\n", .{ b.file, b.line });
            if (std.mem.indexOf(u8, b.body, "const std ") == null and std.mem.indexOf(u8, b.body, "std.") != null) {
                try w.writeAll("    const std = _dt_std;\n");
            }
            if (std.mem.indexOf(u8, b.body, "const libexact ") == null and std.mem.indexOf(u8, b.body, "libexact.") != null) {
                try w.writeAll("    const libexact = _dt_libexact;\n");
            }
            try w.writeAll(b.body);
            try w.writeAll("}\n\n");
        }
    }

    if (std.fs.path.dirname(out_path)) |parent| {
        try cwd.createDirPath(io, parent);
    }
    var f = try cwd.createFile(io, out_path, .{ .truncate = true });
    defer f.close(io);
    var fbuf: [4096]u8 = undefined;
    var fw = f.writer(io, &fbuf);
    try fw.interface.writeAll(aw.written());
    try fw.flush();
}

test "gen_doctests: extracts closed fences and rejects unclosed fences" {
    const alloc = std.testing.allocator;
    var blocks: std.ArrayList(Block) = .empty;
    defer {
        for (blocks.items) |b| {
            alloc.free(b.file);
            alloc.free(b.body);
        }
        blocks.deinit(alloc);
    }
    const ok_src =
        \\/// Example:
        \\/// ```zig
        \\/// try std.testing.expect(true);
        \\/// ```
        \\pub fn foo() void {}
    ;
    try extractBlocks(alloc, "demo.zig", ok_src, &blocks);
    try std.testing.expectEqual(@as(usize, 1), blocks.items.len);
    try std.testing.expect(std.mem.indexOf(u8, blocks.items[0].body, "expect(true)") != null);

    const bad_src =
        \\/// ```zig
        \\/// const x = 1;
        \\pub fn bar() void {}
    ;
    try std.testing.expectError(error.UnclosedDoctestFence, extractBlocks(alloc, "bad.zig", bad_src, &blocks));
}
