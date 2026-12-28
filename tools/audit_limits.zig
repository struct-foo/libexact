//! libexact Arbitrary Size / Count / Width Limit Audit Tool (`zig build audit-limits`).
//!
//! Scans `src/**/*.zig` (skipping `test` blocks via `std.zig.Tokenizer` and
//! lines tagged with `// exact-limit-ok: <reason>`) for hardcoded block-size,
//! FFT-size, tap-count, channel-count, or dimension cliffs.
//!
//! Usage:
//!   audit-limits [--json] [--max-total N] [--subsystem NAME] [--verbose] [--root DIR]

const std = @import("std");
const tl = @import("tools_lib");
const Regex = tl.regex.Regex;

const Hit = struct {
    file: []const u8,
    subsystem: []const u8,
    line: usize,
    kind: []const u8,
    text: []const u8,
};

const PatternSpec = struct {
    kind: []const u8,
    pattern: []const u8,
};

const pattern_specs = [_]PatternSpec{
    .{
        .kind = "named_cap",
        .pattern = "\\b(?:max_fft_len|max_block_len|max_taps|max_channels|max_dim_supported|" ++
            "block_cap|sample_cap|fft_cap|channel_cap|filter_cap)\\b",
    },
    .{
        .kind = "arbitrary_len_cliff",
        .pattern = "(?:samples\\.len|input\\.len|output\\.len|taps\\.len|spectrum\\.len|" ++
            "frame\\.len)\\s*(?:<=|<|>=|>)\\s*[0-9][0-9_]{2,}\\b",
    },
};

fn subsystemOf(rel_path: []const u8) []const u8 {
    var it = std.mem.splitAny(u8, rel_path, "/\\");
    _ = it.next(); // src
    const second = it.next() orelse return "root";
    if (it.next() != null) return second;
    return "root";
}

/// Mark 1-based line numbers belonging to `test { ... }` / `test "..." { ... }` blocks
/// accurately via `std.zig.Tokenizer` (ignoring braces inside strings and comments).
fn computeTestLineMask(alloc: std.mem.Allocator, src: [:0]const u8, line_count: usize) ![]bool {
    const mask = try alloc.alloc(bool, line_count + 2);
    @memset(mask, false);

    var tz = std.zig.Tokenizer.init(src);
    var line: usize = 1;
    var prev_end: usize = 0;
    var pending_test = false;
    var in_test = false;
    var test_brace_depth: usize = 0;

    while (true) {
        const tok = tz.next();
        for (src[prev_end..tok.loc.start]) |ch| {
            if (ch == '\n') line += 1;
        }
        const tok_start_line = line;
        for (src[tok.loc.start..tok.loc.end]) |ch| {
            if (ch == '\n') line += 1;
        }
        prev_end = tok.loc.end;
        if (tok.tag == .eof) break;

        if (!in_test) {
            if (tok.tag == .keyword_test) {
                pending_test = true;
                if (tok_start_line < mask.len) mask[tok_start_line] = true;
                continue;
            }
            if (pending_test) {
                if (tok_start_line < mask.len) mask[tok_start_line] = true;
                if (tok.tag == .l_brace) {
                    in_test = true;
                    pending_test = false;
                    test_brace_depth = 1;
                }
                continue;
            }
        } else {
            var ln = tok_start_line;
            while (ln <= line and ln < mask.len) : (ln += 1) {
                mask[ln] = true;
            }
            if (tok.tag == .l_brace) {
                test_brace_depth += 1;
            } else if (tok.tag == .r_brace) {
                test_brace_depth -= 1;
                if (test_brace_depth == 0) in_test = false;
            }
        }
    }
    return mask;
}

fn stripLineComment(line: []const u8) []const u8 {
    var in_str = false;
    var i: usize = 0;
    while (i < line.len) : (i += 1) {
        if (in_str) {
            if (line[i] == '\\' and i + 1 < line.len) {
                i += 1;
                continue;
            }
            if (line[i] == '"') in_str = false;
        } else {
            if (line[i] == '"') {
                in_str = true;
            } else if (line[i] == '/' and i + 1 < line.len and line[i + 1] == '/') {
                return line[0..i];
            }
        }
    }
    return line;
}

pub fn scanSource(
    alloc: std.mem.Allocator,
    rel_path: []const u8,
    src: [:0]const u8,
    compiled: []const Regex,
    hits: *std.ArrayList(Hit),
) !void {
    var line_count: usize = 1;
    for (src) |ch| {
        if (ch == '\n') line_count += 1;
    }
    const test_mask = try computeTestLineMask(alloc, src, line_count);
    defer alloc.free(test_mask);

    const sub = subsystemOf(rel_path);
    var it = std.mem.splitScalar(u8, src, '\n');
    var lineno: usize = 0;
    while (it.next()) |raw_line| {
        lineno += 1;
        if (lineno < test_mask.len and test_mask[lineno]) continue;
        const trimmed = std.mem.trim(u8, raw_line, " \t\r");
        if (trimmed.len == 0 or std.mem.startsWith(u8, trimmed, "//")) continue;
        if (std.mem.indexOf(u8, raw_line, "exact-limit-ok:") != null) continue;

        const code_part = stripLineComment(trimmed);
        for (compiled, 0..) |*rx, pi| {
            if (rx.isMatch(code_part)) {
                const snippet_len = @min(trimmed.len, 140);
                try hits.append(alloc, .{
                    .file = try alloc.dupe(u8, rel_path),
                    .subsystem = try alloc.dupe(u8, sub),
                    .line = lineno,
                    .kind = pattern_specs[pi].kind,
                    .text = try alloc.dupe(u8, trimmed[0..snippet_len]),
                });
                break;
            }
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());

    var json_out = false;
    var max_total: ?usize = null;
    var filter_sub: ?[]const u8 = null;
    var verbose = false;
    var scan_root: []const u8 = "src";

    var ai: usize = 1;
    while (ai < argv.len) : (ai += 1) {
        const arg = argv[ai];
        if (std.mem.eql(u8, arg, "--json")) {
            json_out = true;
        } else if (std.mem.eql(u8, arg, "--verbose")) {
            verbose = true;
        } else if (std.mem.eql(u8, arg, "--max-total")) {
            ai += 1;
            if (ai >= argv.len) return error.InvalidArguments;
            max_total = try std.fmt.parseInt(usize, argv[ai], 10);
        } else if (std.mem.eql(u8, arg, "--subsystem")) {
            ai += 1;
            if (ai >= argv.len) return error.InvalidArguments;
            filter_sub = argv[ai];
        } else if (std.mem.eql(u8, arg, "--root")) {
            ai += 1;
            if (ai >= argv.len) return error.InvalidArguments;
            scan_root = argv[ai];
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            std.debug.print("usage: audit-limits [--json] [--max-total N] [--subsystem NAME] [--verbose] [--root DIR]\n", .{});
            return;
        } else {
            std.debug.print("audit-limits: unknown argument: {s}\n", .{arg});
            std.process.exit(2);
        }
    }

    var compiled: [pattern_specs.len]Regex = undefined;
    var n_compiled: usize = 0;
    defer for (compiled[0..n_compiled]) |*rx| rx.deinit(alloc);
    for (pattern_specs, 0..) |spec, i| {
        compiled[i] = try Regex.compile(alloc, spec.pattern, .{});
        n_compiled = i + 1;
    }

    var files = try tl.fs_util.walkFilesSorted(alloc, io, scan_root, &.{}, &.{".zig"});
    defer tl.fs_util.freePathList(alloc, &files);

    var hits: std.ArrayList(Hit) = .empty;
    defer {
        for (hits.items) |h| {
            alloc.free(h.file);
            alloc.free(h.subsystem);
            alloc.free(h.text);
        }
        hits.deinit(alloc);
    }

    const cwd = std.Io.Dir.cwd();
    for (files.items) |sub_rel| {
        const rel = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ scan_root, sub_rel });
        defer alloc.free(rel);
        if (filter_sub) |want| {
            if (!std.mem.eql(u8, subsystemOf(rel), want)) continue;
        }
        const raw = cwd.readFileAlloc(io, rel, alloc, .limited(32 << 20)) catch continue;
        defer alloc.free(raw);
        const zbuf = try alloc.allocSentinel(u8, raw.len, 0);
        defer alloc.free(zbuf);
        @memcpy(zbuf, raw);
        try scanSource(alloc, rel, zbuf, &compiled, &hits);
    }

    var by_kind = std.StringHashMap(usize).init(alloc);
    defer by_kind.deinit();
    var by_sub = std.StringHashMap(usize).init(alloc);
    defer by_sub.deinit();
    var by_file = std.StringHashMap(usize).init(alloc);
    defer by_file.deinit();

    for (hits.items) |h| {
        (try by_kind.getOrPutValue(h.kind, 0)).value_ptr.* += 1;
        (try by_sub.getOrPutValue(h.subsystem, 0)).value_ptr.* += 1;
        (try by_file.getOrPutValue(h.file, 0)).value_ptr.* += 1;
    }

    var out_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writer(io, &out_buf);
    const w = &stdout_w.interface;

    if (json_out) {
        try w.print("{{\n  \"total\": {d},\n", .{hits.items.len});
        try writeCountMapJson(alloc, w, "by_subsystem", &by_sub, true);
        try writeCountMapJson(alloc, w, "by_kind", &by_kind, true);
        try writeCountMapJson(alloc, w, "by_file", &by_file, false);
        try w.writeAll("}\n");
    } else {
        try w.print("libexact Limit Audit: {d} active non-test hits across {d} files\n", .{ hits.items.len, by_file.count() });
        try w.writeAll("  By kind: ");
        try writeCountMapInline(alloc, w, &by_kind);
        try w.writeAll("\n  By subsystem: ");
        try writeCountMapInline(alloc, w, &by_sub);
        try w.writeAll("\n");
        if (by_file.count() > 0) {
            try w.writeAll("  Top files:\n");
            try writeTopFiles(alloc, w, &by_file, 20);
        }
        if (verbose) {
            for (hits.items) |h| {
                try w.print("  {s}:L{d: >4} [{s}] {s}\n", .{ h.file, h.line, h.kind, h.text });
            }
        }
    }
    try stdout_w.flush();

    if (max_total) |limit| {
        if (hits.items.len > limit) {
            std.debug.print("FAIL: {d} hits exceeds --max-total {d}\n", .{ hits.items.len, limit });
            std.process.exit(1);
        }
    }
}

const Kv = struct { k: []const u8, v: usize };

fn sortedPairsByKey(alloc: std.mem.Allocator, m: *const std.StringHashMap(usize)) ![]Kv {
    var list: std.ArrayList(Kv) = .empty;
    var it = m.iterator();
    while (it.next()) |e| try list.append(alloc, .{ .k = e.key_ptr.*, .v = e.value_ptr.* });
    std.mem.sort(Kv, list.items, {}, struct {
        fn lt(_: void, a: Kv, b: Kv) bool {
            return std.mem.lessThan(u8, a.k, b.k);
        }
    }.lt);
    return try list.toOwnedSlice(alloc);
}

fn writeCountMapJson(
    alloc: std.mem.Allocator,
    w: *std.Io.Writer,
    name: []const u8,
    m: *const std.StringHashMap(usize),
    trailing_comma: bool,
) !void {
    const pairs = try sortedPairsByKey(alloc, m);
    defer alloc.free(pairs);
    try w.print("  \"{s}\": {{", .{name});
    for (pairs, 0..) |kv, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeAll("\n    ");
        try std.json.Stringify.encodeJsonString(kv.k, .{}, w);
        try w.print(": {d}", .{kv.v});
    }
    if (pairs.len > 0) try w.writeAll("\n  }");
    if (pairs.len == 0) try w.writeByte('}');
    if (trailing_comma) try w.writeByte(',');
    try w.writeByte('\n');
}

fn writeCountMapInline(alloc: std.mem.Allocator, w: *std.Io.Writer, m: *const std.StringHashMap(usize)) !void {
    const pairs = try sortedPairsByKey(alloc, m);
    defer alloc.free(pairs);
    try w.writeByte('{');
    for (pairs, 0..) |kv, i| {
        if (i > 0) try w.writeAll(", ");
        try w.print("'{s}': {d}", .{ kv.k, kv.v });
    }
    try w.writeByte('}');
}

fn writeTopFiles(alloc: std.mem.Allocator, w: *std.Io.Writer, m: *const std.StringHashMap(usize), top_n: usize) !void {
    const pairs = try sortedPairsByKey(alloc, m);
    defer alloc.free(pairs);
    std.mem.sort(Kv, pairs, {}, struct {
        fn lt(_: void, a: Kv, b: Kv) bool {
            if (a.v != b.v) return a.v > b.v;
            return std.mem.lessThan(u8, a.k, b.k);
        }
    }.lt);
    const lim = @min(pairs.len, top_n);
    for (pairs[0..lim]) |kv| {
        try w.print("    {d: >3}  {s}\n", .{ kv.v, kv.k });
    }
}

test "audit_limits: flags active caps and skips test blocks and exact-limit-ok lines" {
    const alloc = std.testing.allocator;
    var compiled: [pattern_specs.len]Regex = undefined;
    for (pattern_specs, 0..) |spec, i| compiled[i] = try Regex.compile(alloc, spec.pattern, .{});
    defer for (&compiled) |*rx| rx.deinit(alloc);

    const src: [:0]const u8 =
        \\pub fn f(samples: []const f32) bool {
        \\    const ok_cap = max_fft_len; // exact-limit-ok: documented test
        \\    _ = ok_cap;
        \\    if (samples.len > 4096) return false;
        \\    return true;
        \\}
        \\test "ignored block" {
        \\    const max_fft_len = 50;
        \\    _ = max_fft_len;
        \\}
    ;

    var hits: std.ArrayList(Hit) = .empty;
    defer {
        for (hits.items) |h| {
            alloc.free(h.file);
            alloc.free(h.subsystem);
            alloc.free(h.text);
        }
        hits.deinit(alloc);
    }
    try scanSource(alloc, "src/dsp/demo.zig", src, &compiled, &hits);
    try std.testing.expectEqual(@as(usize, 1), hits.items.len);
    try std.testing.expectEqualStrings("arbitrary_len_cliff", hits.items[0].kind);
}
