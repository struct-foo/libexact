//! Public Generic Instantiation Coverage Auditor (`zig build audit-generics`).
//!
//! Zig semantically analyzes generic functions (`comptime` / `anytype` parameters)
//! and private constants referenced only by them *lazily* - only when a concrete
//! instantiation actually compiles them. An untested `pub` generic function can
//! therefore ship with a latent compile error invisible to `zig build test` and
//! `std.testing.refAllDecls`.
//!
//! This auditor parses every `.zig` file in `src/` via `std.zig.Tokenizer`,
//! extracts every `pub [inline] fn` declaring a `comptime` or `anytype`
//! parameter, and fails CI if any of them has zero references across `tests/`
//! and `src/` `test` blocks.
//!
//! Usage:
//!   audit-generics [--max-total N] [--src DIR] [--tests DIR]

const std = @import("std");
const Tokenizer = std.zig.Tokenizer;
const Token = std.zig.Token;

const Tok = struct {
    tag: Token.Tag,
    start: usize,
    end: usize,
    line: usize,
};

const GenericDecl = struct {
    file: []const u8,
    line: usize,
    name: []u8,
};

fn sliceOf(src: [:0]const u8, tok: Tok) []const u8 {
    return src[tok.start..tok.end];
}

fn tokenizeAll(alloc: std.mem.Allocator, src: [:0]const u8) !std.ArrayList(Tok) {
    var out: std.ArrayList(Tok) = .empty;
    errdefer out.deinit(alloc);

    var tz = Tokenizer.init(src);
    var line: usize = 1;
    var last_pos: usize = 0;

    while (true) {
        const t = tz.next();
        if (t.tag == .eof) break;
        if (t.loc.start > last_pos) {
            for (src[last_pos..t.loc.start]) |ch| {
                if (ch == '\n') line += 1;
            }
            last_pos = t.loc.start;
        }
        try out.append(alloc, .{
            .tag = t.tag,
            .start = t.loc.start,
            .end = t.loc.end,
            .line = line,
        });
        if (t.loc.end > last_pos) {
            for (src[last_pos..t.loc.end]) |ch| {
                if (ch == '\n') line += 1;
            }
            last_pos = t.loc.end;
        }
    }
    return out;
}

/// Scan one source file under `src/`:
/// - Records every `pub [inline] fn` with `comptime` or `anytype` parameters
///   outside `test` blocks into `decls`.
/// - Records every identifier appearing inside `test { ... }` blocks into `test_idents`.
fn scanSrcFile(
    alloc: std.mem.Allocator,
    path: []const u8,
    src: [:0]const u8,
    decls: *std.ArrayList(GenericDecl),
    test_idents: *std.StringHashMap(void),
) !void {
    var toks = try tokenizeAll(alloc, src);
    defer toks.deinit(alloc);

    const n = toks.items.len;
    var i: usize = 0;
    while (i < n) {
        const t = toks.items[i];
        // Collect all identifiers inside `test ... { ... }` blocks.
        if (t.tag == .keyword_test) {
            i += 1;
            while (i < n and toks.items[i].tag != .l_brace and toks.items[i].tag != .semicolon) : (i += 1) {}
            if (i < n and toks.items[i].tag == .l_brace) {
                var depth: usize = 1;
                i += 1;
                while (i < n and depth > 0) : (i += 1) {
                    const tk = toks.items[i];
                    if (tk.tag == .l_brace) {
                        depth += 1;
                    } else if (tk.tag == .r_brace) {
                        depth -= 1;
                    } else if (tk.tag == .identifier) {
                        const ident = sliceOf(src, tk);
                        if (!test_idents.contains(ident)) {
                            try test_idents.put(try alloc.dupe(u8, ident), {});
                        }
                    }
                }
            }
            continue;
        }

        // Match `pub [inline] fn <ident>( ... )`
        if (t.tag == .keyword_pub) {
            var k = i + 1;
            if (k < n and toks.items[k].tag == .keyword_inline) k += 1;
            if (k + 2 < n and
                toks.items[k].tag == .keyword_fn and
                toks.items[k + 1].tag == .identifier and
                toks.items[k + 2].tag == .l_paren)
            {
                const fn_name = sliceOf(src, toks.items[k + 1]);
                const fn_line = toks.items[k + 1].line;
                var j = k + 3;
                var pdepth: usize = 1;
                var is_generic = false;
                while (j < n and pdepth > 0) : (j += 1) {
                    const tj = toks.items[j];
                    if (tj.tag == .l_paren) {
                        pdepth += 1;
                    } else if (tj.tag == .r_paren) {
                        pdepth -= 1;
                    } else if (pdepth == 1) {
                        if (tj.tag == .keyword_comptime or tj.tag == .keyword_anytype) {
                            is_generic = true;
                        }
                    }
                }
                if (is_generic) {
                    try decls.append(alloc, .{
                        .file = path,
                        .line = fn_line,
                        .name = try alloc.dupe(u8, fn_name),
                    });
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
}

/// Scan an external test file (under `tests/`) and add all identifier tokens to `test_idents`.
fn scanTestFile(
    alloc: std.mem.Allocator,
    src: [:0]const u8,
    test_idents: *std.StringHashMap(void),
) !void {
    var toks = try tokenizeAll(alloc, src);
    defer toks.deinit(alloc);

    for (toks.items) |tk| {
        if (tk.tag == .identifier) {
            const ident = sliceOf(src, tk);
            if (!test_idents.contains(ident)) {
                try test_idents.put(try alloc.dupe(u8, ident), {});
            }
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());

    var max_total: usize = 0;
    var src_root: []const u8 = "src";
    var tests_root: []const u8 = "tests";

    var idx: usize = 1;
    while (idx < argv.len) : (idx += 1) {
        if (std.mem.eql(u8, argv[idx], "--max-total") and idx + 1 < argv.len) {
            idx += 1;
            max_total = try std.fmt.parseInt(usize, argv[idx], 10);
        } else if (std.mem.eql(u8, argv[idx], "--src") and idx + 1 < argv.len) {
            idx += 1;
            src_root = argv[idx];
        } else if (std.mem.eql(u8, argv[idx], "--tests") and idx + 1 < argv.len) {
            idx += 1;
            tests_root = argv[idx];
        } else {
            std.debug.print("audit-generics: unknown argument '{s}'\n", .{argv[idx]});
            std.process.exit(2);
        }
    }

    var decls: std.ArrayList(GenericDecl) = .empty;
    defer {
        for (decls.items) |d| alloc.free(d.name);
        decls.deinit(alloc);
    }

    var owned_paths: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_paths.items) |p| alloc.free(p);
        owned_paths.deinit(alloc);
    }

    var test_idents = std.StringHashMap(void).init(alloc);
    defer {
        var kit = test_idents.keyIterator();
        while (kit.next()) |kp| alloc.free(kp.*);
        test_idents.deinit();
    }

    const cwd = std.Io.Dir.cwd();
    var src_files: usize = 0;
    var test_files: usize = 0;

    {
        var dir = try cwd.openDir(io, src_root, .{ .iterate = true });
        defer dir.close(io);
        var walker = try dir.walk(alloc);
        defer walker.deinit();
        while (try walker.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.path, ".zig")) continue;

            const full_path = try std.fs.path.join(alloc, &.{ src_root, entry.path });
            try owned_paths.append(alloc, full_path);

            const raw = try dir.readFileAlloc(io, entry.path, alloc, .limited(32 << 20));
            defer alloc.free(raw);
            const src_z = try alloc.allocSentinel(u8, raw.len, 0);
            defer alloc.free(src_z);
            @memcpy(src_z, raw);

            try scanSrcFile(alloc, full_path, src_z, &decls, &test_idents);
            src_files += 1;
        }
    }

    if (cwd.openDir(io, tests_root, .{ .iterate = true })) |dir_val| {
        var dir = dir_val;
        defer dir.close(io);
        var walker = try dir.walk(alloc);
        defer walker.deinit();
        while (try walker.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.path, ".zig")) continue;

            const raw = try dir.readFileAlloc(io, entry.path, alloc, .limited(32 << 20));
            defer alloc.free(raw);
            const src_z = try alloc.allocSentinel(u8, raw.len, 0);
            defer alloc.free(src_z);
            @memcpy(src_z, raw);

            try scanTestFile(alloc, src_z, &test_idents);
            test_files += 1;
        }
    } else |_| {}

    var missing: usize = 0;
    for (decls.items) |d| {
        if (!test_idents.contains(d.name)) {
            std.debug.print(
                "{s}:{d}: [untested-pub-generic] `pub` generic `{s}` has zero test instantiations\n",
                .{ d.file, d.line, d.name },
            );
            missing += 1;
        }
    }

    if (missing > max_total) {
        std.debug.print(
            "audit-generics FAILED: {d} untested pub generic(s) out of {d} across {d} src files (max allowed: {d}).\n",
            .{ missing, decls.items.len, src_files, max_total },
        );
        std.process.exit(1);
    }

    std.debug.print(
        "audit-generics OK: {d}/{d} pub generics covered across {d} src files and {d} test files.\n",
        .{ decls.items.len - missing, decls.items.len, src_files, test_files },
    );
}

test "audit_generics: flags untested pub generic and accepts tested ones" {
    const alloc = std.testing.allocator;
    const src: [:0]const u8 =
        \\pub fn coveredGeneric(comptime T: type, x: T) T { return x; }
        \\pub inline fn untestedGeneric(comptime Ptx: type, a: u64) u64 { return Ptx.id(a); }
        \\pub fn nonGeneric(x: u64) u64 { return x + 1; }
        \\pub fn anytypeUntested(x: anytype) @TypeOf(x) { return x; }
        \\test "covers only coveredGeneric" {
        \\    const y = coveredGeneric(u32, 7);
        \\    _ = y;
        \\}
    ;

    var decls: std.ArrayList(GenericDecl) = .empty;
    defer {
        for (decls.items) |d| alloc.free(d.name);
        decls.deinit(alloc);
    }
    var idents = std.StringHashMap(void).init(alloc);
    defer {
        var kit = idents.keyIterator();
        while (kit.next()) |kp| alloc.free(kp.*);
        idents.deinit();
    }

    try scanSrcFile(alloc, "src/sample.zig", src, &decls, &idents);
    try std.testing.expectEqual(@as(usize, 3), decls.items.len);
    try std.testing.expect(idents.contains("coveredGeneric"));
    try std.testing.expect(!idents.contains("untestedGeneric"));
    try std.testing.expect(!idents.contains("anytypeUntested"));

    // Simulate external test file referencing `untestedGeneric` and `anytypeUntested`.
    try scanTestFile(alloc, "test \"ext\" { _ = untestedGeneric; _ = anytypeUntested; }", &idents);
    try std.testing.expect(idents.contains("untestedGeneric"));
    try std.testing.expect(idents.contains("anytypeUntested"));
}
