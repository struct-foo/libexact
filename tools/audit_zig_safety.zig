//! Native Zig Safety & UB Footgun Linter (`zig build audit-safety`).
//!
//! Uses Zig's built-in `std.zig.Tokenizer` (skipping comments, string literals,
//! and `test { ... }` blocks accurately via token/brace tracking) to enforce
//! zero regressions across `src/`, `tools/`, and `tests/` for:
//!   1. `@setRuntimeSafety(false)` in production code
//!   2. `@ptrFromInt` in production code
//!   3. `catch unreachable` / `orelse unreachable` in production code
//!   4. Raw `.ptr[a..b]` pointer reslicing in production code
//!   5. Manual `[...][0..N].*` SIMD slice derefs outside `simd_util.zig` / `wide_arith.zig` / `vnni_farkas.zig`
//!   6. Raw `@intFromFloat` in production code (use `std.math.lossyCast` + `std.math.clamp`)
//!   7. `@constCast` outside raw Linux `madvise` syscall in `loader.zig`
//!   8. Large stack-allocated arrays (`>= 16 KiB`) in production code
//!   9. Non-optional pointer parameters or closed `enum(c_int)` in C ABI export files
//!  10. Narrow unsigned integer (`u1`..`u7`) declarations performing arithmetic on `@bitSizeOf(...)`
//!      without explicit `@intCast(...)` (prevents Zig peer-type-resolution overflow like `u6 = @bitSizeOf(u64) - u6`)
//!
//! Usage:
//!   audit-zig-safety [--max-total N] <dir1> [dir2 ...]

const std = @import("std");
const Tokenizer = std.zig.Tokenizer;
const Token = std.zig.Token;

const Finding = struct {
    rule: []const u8,
    file: []const u8,
    line: usize,
    detail: []const u8,
};

const Tok = struct {
    tag: Token.Tag,
    start: usize,
    end: usize,
    line: usize,
};

fn basename(path: []const u8) []const u8 {
    return std.fs.path.basename(path);
}

fn isCApiFile(path: []const u8) bool {
    const b = basename(path);
    return std.mem.eql(u8, b, "c_api.zig");
}

fn allowsManualSliceDeref(path: []const u8) bool {
    const b = basename(path);
    return std.mem.eql(u8, b, "wide_arith.zig");
}

fn allowsConstCast(path: []const u8) bool {
    _ = path;
    return false;
}

fn tokenizeProd(alloc: std.mem.Allocator, src: [:0]const u8) !std.ArrayList(Tok) {
    var raw: std.ArrayList(Tok) = .empty;
    errdefer raw.deinit(alloc);

    var tz = Tokenizer.init(src);
    var line: usize = 1;
    var last_pos: usize = 0;

    while (true) {
        const t = tz.next();
        if (t.tag == .eof) break;
        // Count newlines between last_pos and t.loc.start
        if (t.loc.start > last_pos) {
            for (src[last_pos..t.loc.start]) |ch| {
                if (ch == '\n') line += 1;
            }
            last_pos = t.loc.start;
        }
        try raw.append(alloc, .{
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

    // Filter out `test ... { ... }` blocks completely using brace depth.
    var out: std.ArrayList(Tok) = .empty;
    errdefer out.deinit(alloc);
    try out.ensureTotalCapacity(alloc, raw.items.len);

    var i: usize = 0;
    const n = raw.items.len;
    while (i < n) {
        if (raw.items[i].tag == .keyword_test) {
            // Advance to opening `{` of test block (skipping optional name string/ident).
            i += 1;
            while (i < n and raw.items[i].tag != .l_brace and raw.items[i].tag != .semicolon) : (i += 1) {}
            if (i < n and raw.items[i].tag == .l_brace) {
                var depth: usize = 1;
                i += 1;
                while (i < n and depth > 0) : (i += 1) {
                    if (raw.items[i].tag == .l_brace) depth += 1 else if (raw.items[i].tag == .r_brace) depth -= 1;
                }
            }
            continue;
        }
        out.appendAssumeCapacity(raw.items[i]);
        i += 1;
    }
    raw.deinit(alloc);
    return out;
}

fn sliceOf(src: [:0]const u8, tok: Tok) []const u8 {
    return src[tok.start..tok.end];
}

fn parseIntLit(txt: []const u8) ?u64 {
    var clean: [64]u8 = undefined;
    var k: usize = 0;
    for (txt) |ch| {
        if (ch == '_') continue;
        if (k >= clean.len) return null;
        clean[k] = ch;
        k += 1;
    }
    if (k == 0) return null;
    const s = clean[0..k];
    if (std.mem.startsWith(u8, s, "0x") or std.mem.startsWith(u8, s, "0X")) {
        return std.fmt.parseInt(u64, s[2..], 16) catch null;
    }
    return std.fmt.parseInt(u64, s, 10) catch null;
}

fn estimateElemSize(name: []const u8) ?usize {
    if (std.mem.eql(u8, name, "u8") or std.mem.eql(u8, name, "i8") or std.mem.eql(u8, name, "bool")) return 1;
    if (std.mem.eql(u8, name, "u16") or std.mem.eql(u8, name, "i16") or std.mem.eql(u8, name, "f16")) return 2;
    if (std.mem.eql(u8, name, "u32") or std.mem.eql(u8, name, "i32") or std.mem.eql(u8, name, "f32")) return 4;
    if (std.mem.eql(u8, name, "u64") or std.mem.eql(u8, name, "i64") or std.mem.eql(u8, name, "f64") or
        std.mem.eql(u8, name, "usize") or std.mem.eql(u8, name, "isize")) return 8;
    if (std.mem.eql(u8, name, "u128") or std.mem.eql(u8, name, "i128")) return 16;
    return null;
}

/// Evaluate a simple constant array-length expression inside `[ ... ]` (supports
/// integer literals, `a << b`, and `a * b`).
fn evalArrayLen(src: [:0]const u8, toks: []const Tok) ?u64 {
    if (toks.len == 1 and toks[0].tag == .number_literal) {
        return parseIntLit(sliceOf(src, toks[0]));
    }
    if (toks.len == 3 and toks[0].tag == .number_literal and toks[2].tag == .number_literal) {
        const a = parseIntLit(sliceOf(src, toks[0])) orelse return null;
        const b = parseIntLit(sliceOf(src, toks[2])) orelse return null;
        if (toks[1].tag == .angle_bracket_angle_bracket_left and b < 64) {
            return a << @intCast(b);
        }
        if (toks[1].tag == .asterisk) {
            return std.math.mul(u64, a, b) catch null;
        }
    }
    return null;
}

pub fn auditSource(
    alloc: std.mem.Allocator,
    path: []const u8,
    src: [:0]const u8,
    findings: *std.ArrayList(Finding),
) !void {
    var toks_list = try tokenizeProd(alloc, src);
    defer toks_list.deinit(alloc);
    const toks = toks_list.items;
    const n = toks.len;

    const c_abi_file = isCApiFile(path);
    const allow_deref = allowsManualSliceDeref(path);
    const allow_cc = allowsConstCast(path);

    var brace_depth: usize = 0;

    var i: usize = 0;
    while (i < n) : (i += 1) {
        const t = toks[i];
        if (t.tag == .l_brace) {
            brace_depth += 1;
            continue;
        }
        if (t.tag == .r_brace) {
            brace_depth -|= 1;
            continue;
        }

        // Rule 1: @setRuntimeSafety(false)
        if (t.tag == .builtin and std.mem.eql(u8, sliceOf(src, t), "@setRuntimeSafety")) {
            if (i + 3 < n and toks[i + 1].tag == .l_paren and
                toks[i + 2].tag == .identifier and std.mem.eql(u8, sliceOf(src, toks[i + 2]), "false"))
            {
                try findings.append(alloc, .{
                    .rule = "no-disable-runtime-safety",
                    .file = path,
                    .line = t.line,
                    .detail = "@setRuntimeSafety(false) is forbidden in production code",
                });
            }
        }

        // Rule 2: @ptrFromInt
        if (t.tag == .builtin and std.mem.eql(u8, sliceOf(src, t), "@ptrFromInt")) {
            try findings.append(alloc, .{
                .rule = "no-ptr-from-int",
                .file = path,
                .line = t.line,
                .detail = "@ptrFromInt is forbidden in production code",
            });
        }

        // Rule 3: catch unreachable / orelse unreachable
        if ((t.tag == .keyword_catch or t.tag == .keyword_orelse) and
            i + 1 < n and toks[i + 1].tag == .keyword_unreachable)
        {
            try findings.append(alloc, .{
                .rule = "no-catch-orelse-unreachable",
                .file = path,
                .line = t.line,
                .detail = if (t.tag == .keyword_catch) "catch unreachable" else "orelse unreachable",
            });
        }

        // Rule 4: raw `.ptr[a..b]` pointer reslicing
        if (t.tag == .period and i + 2 < n and
            toks[i + 1].tag == .identifier and std.mem.eql(u8, sliceOf(src, toks[i + 1]), "ptr") and
            toks[i + 2].tag == .l_bracket)
        {
            var j = i + 3;
            var bdepth: usize = 1;
            var has_range = false;
            while (j < n and bdepth > 0) : (j += 1) {
                if (toks[j].tag == .l_bracket) bdepth += 1 else if (toks[j].tag == .r_bracket) {
                    bdepth -= 1;
                } else if (bdepth == 1 and toks[j].tag == .ellipsis2) {
                    has_range = true;
                }
            }
            if (has_range) {
                try findings.append(alloc, .{
                    .rule = "no-raw-ptr-slice",
                    .file = path,
                    .line = t.line,
                    .detail = "raw .ptr[a..b] reslicing bypasses slice length bounds",
                });
            }
        }

        // Rule 5: manual `[...][0..N].*` SIMD slice deref outside SIMD helpers
        if (!allow_deref and t.tag == .r_bracket and i + 5 < n and
            toks[i + 1].tag == .l_bracket and
            toks[i + 2].tag == .number_literal and std.mem.eql(u8, sliceOf(src, toks[i + 2]), "0") and
            toks[i + 3].tag == .ellipsis2)
        {
            var j = i + 4;
            var bdepth: usize = 1;
            while (j < n and bdepth > 0) : (j += 1) {
                if (toks[j].tag == .l_bracket) bdepth += 1 else if (toks[j].tag == .r_bracket) bdepth -= 1;
            }
            if (j < n and toks[j].tag == .period_asterisk) {
                try findings.append(alloc, .{
                    .rule = "no-manual-simd-slice-deref",
                    .file = path,
                    .line = t.line,
                    .detail = "use simd_util.loadVec/storeVec or libexact.loadVec/storeVec instead of [...][0..N].*",
                });
            }
        }

        // Rule 6: raw @intFromFloat in production code
        if (t.tag == .builtin and std.mem.eql(u8, sliceOf(src, t), "@intFromFloat")) {
            try findings.append(alloc, .{
                .rule = "no-raw-int-from-float",
                .file = path,
                .line = t.line,
                .detail = "use std.math.lossyCast (with std.math.clamp / @max / @min) instead of raw @intFromFloat",
            });
        }

        // Rule 7: @constCast outside allowlisted Linux madvise syscall in loader.zig
        if (t.tag == .builtin and std.mem.eql(u8, sliceOf(src, t), "@constCast")) {
            var ok_madvise = false;
            if (allow_cc and i >= 2) {
                // Verify madvise token immediately precedes the call
                var k: usize = if (i > 6) i - 6 else 0;
                while (k < i) : (k += 1) {
                    if (toks[k].tag == .identifier and std.mem.eql(u8, sliceOf(src, toks[k]), "madvise")) {
                        ok_madvise = true;
                        break;
                    }
                }
            }
            if (!ok_madvise) {
                try findings.append(alloc, .{
                    .rule = "no-const-cast",
                    .file = path,
                    .line = t.line,
                    .detail = "@constCast is forbidden in production code outside OS syscall wrappers",
                });
            }
        }

        // Rule 8: Large local stack arrays (>= 16 KiB) inside function bodies (`brace_depth > 0`)
        if (brace_depth > 0 and t.tag == .keyword_var and i + 5 < n and
            toks[i + 1].tag == .identifier and
            toks[i + 2].tag == .colon and
            toks[i + 3].tag == .l_bracket)
        {
            var j = i + 4;
            var bdepth: usize = 1;
            while (j < n and bdepth > 0) : (j += 1) {
                if (toks[j].tag == .l_bracket) bdepth += 1 else if (toks[j].tag == .r_bracket) bdepth -= 1;
            }
            // j now points right after matching `]`; inner expression is `toks[i + 4 .. j - 1]`.
            if (j < n and j >= i + 5) {
                if (evalArrayLen(src, toks[i + 4 .. j - 1])) |count| {
                    const elem_tok = toks[j];
                    if (elem_tok.tag == .identifier) {
                        const elem_sz = estimateElemSize(sliceOf(src, elem_tok)) orelse 8;
                        const total_bytes = std.math.mul(u64, count, elem_sz) catch std.math.maxInt(u64);
                        if (total_bytes >= 16_384) {
                            try findings.append(alloc, .{
                                .rule = "no-large-stack-array",
                                .file = path,
                                .line = t.line,
                                .detail = "stack array >= 16 KiB risks stack overflow (especially on WASM); allocate on heap",
                            });
                        }
                    }
                }
            }
        }

        // Rule 9a: C ABI export functions must take optional pointers (`?*`, `?[*]`, `?[*:0]`)
        if (c_abi_file and t.tag == .keyword_export and i + 3 < n and
            toks[i + 1].tag == .keyword_fn and
            toks[i + 2].tag == .identifier and
            toks[i + 3].tag == .l_paren)
        {
            var j = i + 4;
            var pdepth: usize = 1;
            while (j < n and pdepth > 0) : (j += 1) {
                if (toks[j].tag == .l_paren) {
                    pdepth += 1;
                } else if (toks[j].tag == .r_paren) {
                    pdepth -= 1;
                } else if (pdepth == 1 and toks[j].tag == .colon and j + 1 < n) {
                    const ty0 = toks[j + 1];
                    const is_raw_ptr = (ty0.tag == .asterisk) or
                        (ty0.tag == .l_bracket and j + 2 < n and toks[j + 2].tag == .asterisk);
                    if (is_raw_ptr) {
                        try findings.append(alloc, .{
                            .rule = "c-abi-non-optional-ptr",
                            .file = path,
                            .line = ty0.line,
                            .detail = "C ABI export fn pointer parameter must be optional (?* / ?[*] / ?[*:0])",
                        });
                    }
                }
            }
        }

        // Rule 9b: C ABI `enum(c_int)` definitions must be non-exhaustive (`_`)
        if (c_abi_file and t.tag == .keyword_enum and i + 4 < n and
            toks[i + 1].tag == .l_paren and
            toks[i + 2].tag == .identifier and std.mem.eql(u8, sliceOf(src, toks[i + 2]), "c_int") and
            toks[i + 3].tag == .r_paren and
            toks[i + 4].tag == .l_brace)
        {
            var j = i + 5;
            var edepth: usize = 1;
            var has_open_tag = false;
            while (j < n and edepth > 0) : (j += 1) {
                if (toks[j].tag == .l_brace) {
                    edepth += 1;
                } else if (toks[j].tag == .r_brace) {
                    edepth -= 1;
                } else if (edepth == 1 and toks[j].tag == .identifier and std.mem.eql(u8, sliceOf(src, toks[j]), "_")) {
                    has_open_tag = true;
                }
            }
            if (!has_open_tag) {
                try findings.append(alloc, .{
                    .rule = "c-abi-closed-enum",
                    .file = path,
                    .line = t.line,
                    .detail = "C ABI enum(c_int) must be non-exhaustive (include `_`) to prevent UB on invalid C ints",
                });
            }
        }
        // Rule 10: Narrow unsigned integer (`u1`..`u7`) declarations performing arithmetic
        // on `@bitSizeOf(...)` must widen and explicitly `@intCast(...)` so peer-type
        // resolution cannot coerce `@bitSizeOf(T)` (e.g. 64) into a narrow type (e.g. `u6`).
        if ((t.tag == .keyword_const or t.tag == .keyword_var) and i + 4 < n and
            toks[i + 1].tag == .identifier and
            toks[i + 2].tag == .colon and
            toks[i + 3].tag == .identifier and
            toks[i + 4].tag == .equal)
        {
            const ty_txt = sliceOf(src, toks[i + 3]);
            const is_narrow_u = ty_txt.len == 2 and ty_txt[0] == 'u' and ty_txt[1] >= '1' and ty_txt[1] <= '7';
            if (is_narrow_u) {
                var j = i + 5;
                var pdepth: usize = 0;
                var has_bitsizeof = false;
                var has_arith = false;
                var has_intcast = false;
                while (j < n) : (j += 1) {
                    const tj = toks[j];
                    if (tj.tag == .l_paren or tj.tag == .l_brace or tj.tag == .l_bracket) {
                        pdepth += 1;
                    } else if (tj.tag == .r_paren or tj.tag == .r_brace or tj.tag == .r_bracket) {
                        if (pdepth == 0) break;
                        pdepth -= 1;
                    } else if (pdepth == 0 and tj.tag == .semicolon) {
                        break;
                    }
                    if (tj.tag == .builtin) {
                        const b = sliceOf(src, tj);
                        if (std.mem.eql(u8, b, "@bitSizeOf")) has_bitsizeof = true;
                        if (std.mem.eql(u8, b, "@intCast")) has_intcast = true;
                    } else if (tj.tag == .minus or tj.tag == .plus or tj.tag == .asterisk) {
                        has_arith = true;
                    }
                }
                if (has_bitsizeof and has_arith and !has_intcast) {
                    try findings.append(alloc, .{
                        .rule = "narrow-bitsize-arith",
                        .file = path,
                        .line = t.line,
                        .detail = "narrow integer (`u1`..`u7`) arithmetic with `@bitSizeOf(...)` must use `@intCast(...)` over widened/comptime_int operands",
                    });
                }
            }
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());

    var max_total: usize = 0;
    var roots: std.ArrayList([]const u8) = .empty;
    defer roots.deinit(alloc);

    var idx: usize = 1;
    while (idx < argv.len) : (idx += 1) {
        if (std.mem.eql(u8, argv[idx], "--max-total") and idx + 1 < argv.len) {
            idx += 1;
            max_total = try std.fmt.parseInt(usize, argv[idx], 10);
        } else {
            try roots.append(alloc, argv[idx]);
        }
    }
    if (roots.items.len == 0) {
        try roots.append(alloc, "src");
    }

    var findings: std.ArrayList(Finding) = .empty;
    defer findings.deinit(alloc);
    var owned_paths: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_paths.items) |p| alloc.free(p);
        owned_paths.deinit(alloc);
    }

    var files_scanned: usize = 0;
    const cwd = std.Io.Dir.cwd();

    for (roots.items) |root| {
        var dir = cwd.openDir(io, root, .{ .iterate = true }) catch |e| {
            std.debug.print("audit-safety: cannot open '{s}': {s}\n", .{ root, @errorName(e) });
            std.process.exit(2);
        };
        defer dir.close(io);

        var walker = try dir.walk(alloc);
        defer walker.deinit();

        while (try walker.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.path, ".zig")) continue;

            const full_path = try std.fs.path.join(alloc, &.{ root, entry.path });
            try owned_paths.append(alloc, full_path);

            const raw = try dir.readFileAlloc(io, entry.path, alloc, .limited(32 << 20));
            defer alloc.free(raw);
            const src_z = try alloc.allocSentinel(u8, raw.len, 0);
            defer alloc.free(src_z);
            @memcpy(src_z, raw);

            try auditSource(alloc, full_path, src_z, &findings);
            files_scanned += 1;
        }
    }

    for (findings.items) |f| {
        std.debug.print("{s}:{d}: [{s}] {s}\n", .{ f.file, f.line, f.rule, f.detail });
    }

    if (findings.items.len > max_total) {
        std.debug.print(
            "audit-safety FAILED: {d} finding(s) across {d} files (max allowed: {d}).\n",
            .{ findings.items.len, files_scanned, max_total },
        );
        std.process.exit(1);
    }

    std.debug.print(
        "audit-safety OK: {d} findings across {d} Zig files (10 rules enforced).\n",
        .{ findings.items.len, files_scanned },
    );
}

test "audit_zig_safety: catches every forbidden pattern and ignores tests/comments" {
    const alloc = std.testing.allocator;
    const bad: [:0]const u8 =
        \\// comment mentioning @intFromFloat(x) and catch unreachable must be ignored
        \\pub const BadEnum = enum(c_int) { a = 0, b = 1 };
        \\pub export fn bad_c_fn(p: *anyopaque, s: [*:0]const u8) void {
        \\    @setRuntimeSafety(false);
        \\    const q: *u8 = @ptrFromInt(1234);
        \\    _ = q;
        \\    const a = foo() catch unreachable;
        \\    const b = bar() orelse unreachable;
        \\    const c = x.ptr[0..4];
        \\    const d = arr[i..][0..8].*;
        \\    const e: u32 = @intFromFloat(f);
        \\    const g = @constCast(p);
        \\    const bad_shift: u6 = @bitSizeOf(u64) - 50;
        \\    var big: [65536]u8 = undefined;
        \\    _ = .{ s, a, b, c, d, e, g, bad_shift, big };
        \\}
        \\test "test blocks are ignored" {
        \\    const x: u32 = @intFromFloat(1.0);
        \\    var huge: [65536]u8 = undefined;
        \\    _ = .{ x, huge };
        \\}
    ;

    var findings: std.ArrayList(Finding) = .empty;
    defer findings.deinit(alloc);
    try auditSource(alloc, "src/c_api.zig", bad, &findings);

    // Expect: 1 closed enum, 2 non-opt ptrs, 1 setRuntimeSafety, 1 ptrFromInt,
    // 2 catch/orelse unreachable, 1 raw ptr slice, 1 manual simd deref,
    // 1 raw intFromFloat, 1 constCast, 1 narrow-bitsize-arith, 1 large stack array = 13 findings.
    try std.testing.expectEqual(@as(usize, 13), findings.items.len);
}

test "audit_zig_safety: clean C ABI and safe helpers produce zero findings" {
    const alloc = std.testing.allocator;
    const good: [:0]const u8 =
        \\pub const GoodEnum = enum(c_int) { a = 0, b = 1, _ };
        \\pub export fn good_c_fn(p: ?*anyopaque, s: ?[*:0]const u8, len: usize) c_int {
        \\    _ = .{ p, s, len };
        \\    var small: [256]u8 = undefined;
        \\    const good_shift: u6 = @intCast(@bitSizeOf(u64) - @as(comptime_int, 50));
        \\    _ = .{ &small, good_shift };
        \\    return 0;
        \\}
    ;

    var findings: std.ArrayList(Finding) = .empty;
    defer findings.deinit(alloc);
    try auditSource(alloc, "src/c_api.zig", good, &findings);
    try std.testing.expectEqual(@as(usize, 0), findings.items.len);
}
