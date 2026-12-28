//! libexact Codebase Hygiene Audit (`zig build audit-codebase`).
//!
//! Enforces:
//!   1. Zero legacy naming references (`zen5-exact`, `zen5_exact`) across `src/`,
//!      `tools/`, `include/`, `docs/`, and `tests/`.
//!   2. Zero internal plan/architecture/milestone/phase/wave/frontier/audit references
//!      in comments, docs, proofs, or runtime strings across `src/`, `tools/`,
//!      `tests/`, `docs/`, `verification/`, `README.md`, and `build.zig`.
//!
//! Usage:
//!   audit-codebase [--max-total 0] [--verbose] [--top 20]

const std = @import("std");
const tl = @import("tools_lib");
const Regex = tl.regex.Regex;

const legacy_scan_dirs = [_][]const u8{
    "src",
    "tools",
    "include",
    "docs",
    "tests",
};

const code_scan_paths = [_][]const u8{
    "src",
    "tools",
    "tests",
    "docs",
    "verification",
    "README.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "build.zig",
};

const code_exts = [_][]const u8{ ".zig", ".c", ".h", ".md", ".lean" };
const skip_dirs = [_][]const u8{
    ".zig-cache",
    "zig-out",
    ".git",
    ".lake",
    ".adversarial",
};

const self_rel = "tools/audit_codebase.zig";
const limits_rel = "tools/audit_limits.zig";

const RuleKind = enum {
    arch_path,
    research_path,
    stale_md,
    arch_shorthand,
    stream_ref,
    frontier_ref,
    milestone_ref,
    workstream_ref,
    wave_ref,
    pillar_ref,
    bf_audit,
    p0_phase,
    phase_plan_ref,
};

const RuleSpec = struct {
    kind: RuleKind,
    name: []const u8,
    pattern: []const u8,
};

const rule_specs = [_]RuleSpec{
    .{ .kind = .arch_path, .name = "arch_path", .pattern = "\\barchitecture/\\d{2}" },
    .{ .kind = .research_path, .name = "research_path", .pattern = "\\bresearch/(?:streams|clones)/" },
    .{ .kind = .stale_md, .name = "stale_md", .pattern = "\\b(?:EXECUTION|PROGRESS|BUG-REPORT|REPORT)\\.md\\b" },
    .{ .kind = .arch_shorthand, .name = "arch_shorthand", .pattern = "(?:0[1-9]|1[0-6])(?:'s|\u{2019}s|\\s*\u{00a7})" },
    .{ .kind = .stream_ref, .name = "stream_ref", .pattern = "\\b(?:sat|math|zig)/0[1-9]\\b" },
    .{ .kind = .frontier_ref, .name = "frontier_ref", .pattern = "\\bfrontier/[0-9]{2}\\b|frontier09\\b" },
    .{ .kind = .milestone_ref, .name = "milestone_ref", .pattern = "\\b(?:M0|M1|M2a|M2b|M2c|M2d|M2|M3|M4|M5a|M5|M6|M7)\\b" },
    .{ .kind = .workstream_ref, .name = "workstream_ref", .pattern = "\\bW[12]-[ABC]\\b" },
    .{ .kind = .wave_ref, .name = "wave_ref", .pattern = "\\b[Ww]ave[- ][A-Z](?:\\d[a-z]?)?\\b|\\bwave-(?:close|c|i1)\\b" },
    .{ .kind = .pillar_ref, .name = "pillar_ref", .pattern = "\\b(?:Pillar\\s+U[0-7]|Pillar\\s+[0-9][A-Z]?)" },
    .{ .kind = .bf_audit, .name = "bf_audit", .pattern = "\\bbf0432(?:-\\d+)?\\b" },
    .{ .kind = .p0_phase, .name = "p0_phase", .pattern = "\\bP[012]\\.[1-4]\\b|\\b(?:P0|P1|P2)\\s+(?:normaliz|inprocess|phase|pass|priority|requirement)" },
    .{ .kind = .phase_plan_ref, .name = "phase_plan_ref", .pattern = "\\b[Pp]hase[- ]+[0-9]+\\b|\\b[Ww]ave[- ]+[0-9]+\\b|\\b[Tt]rack[- ]+[A-D1-4]\\b|\\bplan[-_][0-9]+\\b" },
};

const Hit = struct {
    rel: []const u8,
    line: usize,
    kind: []const u8,
    tok: []const u8,
    text: []const u8,
};

fn checkLineRule(
    rel: []const u8,
    line: []const u8,
    rule_idx: usize,
    rx: *const Regex,
    math_disambig: *const Regex,
) ?tl.regex.Match {
    const kind = rule_specs[rule_idx].kind;
    if (kind == .milestone_ref) {
        // Allow genuine hardware/math identifiers like Apple M1..M4 or matrix/modulus variables M0..M7.
        if (math_disambig.isMatch(line)) return null;
    }
    _ = rel;

    var offset: usize = 0;
    while (offset <= line.len) {
        const rel_m = rx.find(line[offset..]) orelse return null;
        const m = tl.regex.Match{
            .start = offset + rel_m.start,
            .end = offset + rel_m.end,
        };
        var rejected = false;
        if (kind == .arch_shorthand) {
            if (m.start > 0 and std.ascii.isDigit(line[m.start - 1])) rejected = true;
        }
        if (!rejected) return m;
        offset = if (m.end > m.start) m.end else m.start + 1;
    }
    return null;
}

fn collectScanFiles(
    alloc: std.mem.Allocator,
    io: std.Io,
    roots: []const []const u8,
    exts: []const []const u8,
) !std.ArrayList([]u8) {
    var out: std.ArrayList([]u8) = .empty;
    errdefer tl.fs_util.freePathList(alloc, &out);

    for (roots) |root| {
        if (tl.fs_util.dirExists(io, root)) {
            var sub = try tl.fs_util.walkFilesSorted(alloc, io, root, &skip_dirs, exts);
            defer tl.fs_util.freePathList(alloc, &sub);
            for (sub.items) |rel_in_root| {
                const full = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ root, rel_in_root });
                if (std.mem.eql(u8, full, self_rel)) {
                    alloc.free(full);
                    continue;
                }
                try out.append(alloc, full);
            }
        } else if (tl.fs_util.pathExists(io, root)) {
            if (!std.mem.eql(u8, root, self_rel)) {
                try out.append(alloc, try alloc.dupe(u8, root));
            }
        }
    }
    return out;
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());

    var max_total: usize = 0;
    var verbose = false;
    var top_n: usize = 20;

    var ai: usize = 1;
    while (ai < argv.len) : (ai += 1) {
        const arg = argv[ai];
        if (std.mem.eql(u8, arg, "--max-total")) {
            ai += 1;
            if (ai >= argv.len) return error.InvalidArguments;
            max_total = try std.fmt.parseInt(usize, argv[ai], 10);
        } else if (std.mem.eql(u8, arg, "--verbose")) {
            verbose = true;
        } else if (std.mem.eql(u8, arg, "--top")) {
            ai += 1;
            if (ai >= argv.len) return error.InvalidArguments;
            top_n = try std.fmt.parseInt(usize, argv[ai], 10);
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            std.debug.print("usage: audit-codebase [--max-total 0] [--verbose] [--top 20]\n", .{});
            return;
        } else {
            std.debug.print("audit-codebase: unknown argument: {s}\n", .{arg});
            std.process.exit(2);
        }
    }

    var legacy_rx = try Regex.compile(alloc, "zen5[-_]exact", .{ .icase = true });
    defer legacy_rx.deinit(alloc);
    var math_disambig = try Regex.compile(alloc, "Apple\\s+M[1-4]|apple_m[1-4]|\\bM[0-7](?:[_-]|\\[|\\s*[=:*+\\-])", .{});
    defer math_disambig.deinit(alloc);

    var compiled: [rule_specs.len]Regex = undefined;
    var n_compiled: usize = 0;
    defer for (compiled[0..n_compiled]) |*rx| rx.deinit(alloc);
    for (rule_specs, 0..) |spec, i| {
        compiled[i] = try Regex.compile(alloc, spec.pattern, .{});
        n_compiled = i + 1;
    }

    var legacy_hits: std.ArrayList(Hit) = .empty;
    defer {
        for (legacy_hits.items) |h| {
            alloc.free(h.rel);
            alloc.free(h.text);
        }
        legacy_hits.deinit(alloc);
    }

    const cwd = std.Io.Dir.cwd();

    var legacy_files = try collectScanFiles(alloc, io, &legacy_scan_dirs, &.{});
    defer tl.fs_util.freePathList(alloc, &legacy_files);

    for (legacy_files.items) |rel| {
        const raw = cwd.readFileAlloc(io, rel, alloc, .limited(32 << 20)) catch continue;
        defer alloc.free(raw);
        var it = std.mem.splitScalar(u8, raw, '\n');
        var lineno: usize = 0;
        while (it.next()) |raw_line| {
            lineno += 1;
            if (legacy_rx.isMatch(raw_line)) {
                const trimmed = std.mem.trim(u8, raw_line, " \t\r");
                try legacy_hits.append(alloc, .{
                    .rel = try alloc.dupe(u8, rel),
                    .line = lineno,
                    .kind = "LEGACY",
                    .tok = "legacy",
                    .text = try alloc.dupe(u8, trimmed[0..@min(trimmed.len, 120)]),
                });
            }
        }
    }

    var doc_hits: std.ArrayList(Hit) = .empty;
    defer {
        for (doc_hits.items) |h| {
            alloc.free(h.rel);
            alloc.free(h.tok);
            alloc.free(h.text);
        }
        doc_hits.deinit(alloc);
    }

    var by_kind = std.StringHashMap(usize).init(alloc);
    defer by_kind.deinit();
    var by_file = std.StringHashMap(usize).init(alloc);
    defer by_file.deinit();

    var code_files = try collectScanFiles(alloc, io, &code_scan_paths, &code_exts);
    defer tl.fs_util.freePathList(alloc, &code_files);

    for (code_files.items) |rel| {
        if (std.mem.eql(u8, rel, limits_rel)) continue;
        const raw = cwd.readFileAlloc(io, rel, alloc, .limited(32 << 20)) catch continue;
        defer alloc.free(raw);

        var it = std.mem.splitScalar(u8, raw, '\n');
        var lineno: usize = 0;
        while (it.next()) |raw_line| {
            lineno += 1;
            for (&compiled, 0..) |*rx, ri| {
                if (checkLineRule(rel, raw_line, ri, rx, &math_disambig)) |m| {
                    const kname = rule_specs[ri].name;
                    (try by_kind.getOrPutValue(kname, 0)).value_ptr.* += 1;
                    (try by_file.getOrPutValue(rel, 0)).value_ptr.* += 1;
                    const trimmed = std.mem.trim(u8, raw_line, " \t\r");
                    try doc_hits.append(alloc, .{
                        .rel = try alloc.dupe(u8, rel),
                        .line = lineno,
                        .kind = kname,
                        .tok = try alloc.dupe(u8, raw_line[m.start..m.end]),
                        .text = try alloc.dupe(u8, trimmed[0..@min(trimmed.len, 120)]),
                    });
                }
            }
        }
    }

    const total = legacy_hits.items.len + doc_hits.items.len;
    var out_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writer(io, &out_buf);
    const w = &stdout_w.interface;

    try w.print(
        "libexact Codebase Audit: {d} hit(s) ({d} legacy naming, {d} doc/plan refs across {d} files)\n",
        .{ total, legacy_hits.items.len, doc_hits.items.len, by_file.count() },
    );

    if (by_kind.count() > 0) {
        try w.writeAll("  By kind: {");
        var kit = by_kind.iterator();
        var first = true;
        while (kit.next()) |e| {
            if (!first) try w.writeAll(", ");
            first = false;
            try w.print("'{s}': {d}", .{ e.key_ptr.*, e.value_ptr.* });
        }
        try w.writeAll("}\n");
    }

    if (by_file.count() > 0) {
        try w.writeAll("  Top files:\n");
        const Kv = struct { k: []const u8, v: usize };
        var list: std.ArrayList(Kv) = .empty;
        defer list.deinit(alloc);
        var fit = by_file.iterator();
        while (fit.next()) |e| try list.append(alloc, .{ .k = e.key_ptr.*, .v = e.value_ptr.* });
        std.mem.sort(Kv, list.items, {}, struct {
            fn lt(_: void, a: Kv, b: Kv) bool {
                if (a.v != b.v) return a.v > b.v;
                return std.mem.lessThan(u8, a.k, b.k);
            }
        }.lt);
        const lim = @min(list.items.len, top_n);
        for (list.items[0..lim]) |kv| {
            try w.print("    {d: >4}  {s}\n", .{ kv.v, kv.k });
        }
    }

    if (verbose) {
        for (legacy_hits.items[0..@min(legacy_hits.items.len, 50)]) |h| {
            try w.print("  [LEGACY] {s}:{d}: {s}\n", .{ h.rel, h.line, h.text });
        }
        for (doc_hits.items[0..@min(doc_hits.items.len, 100)]) |h| {
            try w.print("  [{s}] {s}:{d} ({s}): {s}\n", .{ h.kind, h.rel, h.line, h.tok, h.text });
        }
    }
    try stdout_w.flush();

    if (total > max_total) {
        std.process.exit(1);
    }
}

test "audit_codebase: catches milestone refs and allows Apple M1 and math variables" {
    const alloc = std.testing.allocator;
    var math_disambig = try Regex.compile(alloc, "Apple\\s+M[1-4]|apple_m[1-4]|\\bM[0-7](?:[_-]|\\[|\\s*[=:*+\\-])", .{});
    defer math_disambig.deinit(alloc);

    var ms_rx = try Regex.compile(alloc, rule_specs[6].pattern, .{});
    defer ms_rx.deinit(alloc);
    try std.testing.expect(checkLineRule("src/cpu.zig", "// Apple M3 Silicon", 6, &ms_rx, &math_disambig) == null);
    try std.testing.expect(checkLineRule("src/dsp/vec.zig", "// see M2a", 6, &ms_rx, &math_disambig) != null);
}
