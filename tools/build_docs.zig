//! Branded static documentation site generator for `libexact` (`zig build docs`).
//!
//! Renders Markdown guides from `docs/` (`index.md`, `user/`, `developer/`,
//! `architecture/`, `maintainer/`) into a charcoal/cream/orange (`#1c1a18` /
//! `#faf8f2` / `#ff5018`) branded HTML site at `zig-out/docs/`, copies
//! `docs/brand/{libexact.svg,libexact-square.svg}` into `assets/`, and
//! brands the sibling Zig native autodocs page at `zig-out/docs/api/index.html`.

const std = @import("std");

const Page = struct {
    section: []const u8,
    title: []const u8,
    src_rel: []const u8,
    out_rel: []const u8,
    depth: usize,
};

const pages = [_]Page{
    .{ .section = "Overview", .title = "Introduction", .src_rel = "index.md", .out_rel = "index.html", .depth = 0 },
    .{ .section = "User Guide", .title = "Getting Started", .src_rel = "user/getting-started.md", .out_rel = "user/getting-started.html", .depth = 1 },
    .{ .section = "User Guide", .title = "DSP & SDR Suite", .src_rel = "user/dsp-guide.md", .out_rel = "user/dsp-guide.html", .depth = 1 },
    .{ .section = "User Guide", .title = "Exact Math & Lattice", .src_rel = "user/exact-math.md", .out_rel = "user/exact-math.html", .depth = 1 },
    .{ .section = "Developer Guide", .title = "Contributing & Gates", .src_rel = "developer/contributing.md", .out_rel = "developer/contributing.html", .depth = 1 },
    .{ .section = "Developer Guide", .title = "C ABI & Headers", .src_rel = "developer/c-abi.md", .out_rel = "developer/c-abi.html", .depth = 1 },
    .{ .section = "Architecture", .title = "System & SIMD Dispatch", .src_rel = "architecture/overview.md", .out_rel = "architecture/overview.html", .depth = 1 },
    .{ .section = "Maintainer Guide", .title = "Release Process", .src_rel = "maintainer/release-process.md", .out_rel = "maintainer/release-process.html", .depth = 1 },
};

const css_content =
    \\:root {
    \\  --bg: #faf8f2;
    \\  --surface: #f2efe6;
    \\  --sidebar-bg: #1c1a18;
    \\  --sidebar-fg: #faf8f2;
    \\  --sidebar-muted: #b8b2a6;
    \\  --fg: #1c1a18;
    \\  --muted: #5a554c;
    \\  --accent: #ff5018;
    \\  --accent-soft: rgba(255, 80, 24, 0.12);
    \\  --border: #ddd7c8;
    \\  --code-bg: #1c1a18;
    \\  --code-fg: #faf8f2;
    \\  --inline-bg: #ebe6d9;
    \\}
    \\* { box-sizing: border-box; }
    \\html, body { margin: 0; padding: 0; background: var(--bg); color: var(--fg); font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; line-height: 1.65; }
    \\.layout { display: flex; min-height: 100vh; }
    \\.sidebar { width: 272px; flex-shrink: 0; background: var(--sidebar-bg); color: var(--sidebar-fg); padding: 1.5rem 1.25rem; position: sticky; top: 0; height: 100vh; overflow-y: auto; border-right: 3px solid var(--accent); }
    \\.brand { display: flex; align-items: center; gap: 0.75rem; text-decoration: none; color: var(--sidebar-fg); margin-bottom: 1.25rem; }
    \\.brand img { width: 44px; height: 44px; border-radius: 50%; }
    \\.brand-title { font-size: 1.25rem; font-weight: 800; letter-spacing: 0.04em; }
    \\.brand-sub { font-size: 0.75rem; color: var(--sidebar-muted); display: block; font-weight: 500; }
    \\.search-box { width: 100%; padding: 0.45rem 0.65rem; border-radius: 6px; border: 1px solid #38332e; background: #262320; color: var(--sidebar-fg); font-size: 0.875rem; margin-bottom: 1.25rem; }
    \\.search-box:focus { outline: 2px solid var(--accent); border-color: var(--accent); }
    \\.nav-group { margin-bottom: 1.1rem; }
    \\.nav-heading { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.1em; color: var(--accent); font-weight: 700; margin: 0 0 0.4rem 0.5rem; }
    \\.nav-link { display: block; padding: 0.35rem 0.65rem; border-radius: 6px; color: var(--sidebar-fg); text-decoration: none; font-size: 0.92rem; margin-bottom: 0.15rem; }
    \\.nav-link:hover { background: #2a2623; }
    \\.nav-link.active { background: var(--accent); color: #ffffff; font-weight: 600; }
    \\.nav-link.api-link { border: 1px solid #3c3631; margin-top: 0.35rem; }
    \\.content { flex: 1; max-width: 940px; padding: 2.5rem 3rem 4rem; }
    \\h1, h2, h3, h4 { color: var(--fg); line-height: 1.25; margin-top: 1.8rem; }
    \\h1 { font-size: 2.1rem; margin-top: 0; border-bottom: 2px solid var(--border); padding-bottom: 0.5rem; }
    \\h2 { font-size: 1.45rem; border-bottom: 1px solid var(--border); padding-bottom: 0.3rem; }
    \\a { color: #c73808; text-decoration: none; }
    \\a:hover { text-decoration: underline; }
    \\p code, li code, td code, th code { background: var(--inline-bg); padding: 0.12rem 0.38rem; border-radius: 4px; font-family: ui-monospace, "JetBrains Mono", Menlo, monospace; font-size: 0.88em; }
    \\pre { background: var(--code-bg); color: var(--code-fg); padding: 1rem 1.2rem; border-radius: 8px; overflow-x: auto; border-left: 4px solid var(--accent); font-size: 0.88rem; line-height: 1.5; }
    \\pre code { background: transparent; padding: 0; color: inherit; font-family: ui-monospace, "JetBrains Mono", Menlo, monospace; }
    \\table { width: 100%; border-collapse: collapse; margin: 1.25rem 0; font-size: 0.92rem; }
    \\th, td { border: 1px solid var(--border); padding: 0.55rem 0.75rem; text-align: left; }
    \\th { background: var(--surface); font-weight: 700; }
    \\tr:nth-child(even) td { background: rgba(28, 26, 24, 0.02); }
    \\blockquote { border-left: 4px solid var(--accent); margin: 1rem 0; padding: 0.5rem 1rem; background: var(--surface); border-radius: 0 6px 6px 0; }
    \\hr { border: none; border-top: 1px solid var(--border); margin: 2rem 0; }
    \\.footer { margin-top: 3rem; padding-top: 1.25rem; border-top: 1px solid var(--border); font-size: 0.82rem; color: var(--muted); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem; }
    \\@media (max-width: 820px) {
    \\  .layout { flex-direction: column; }
    \\  .sidebar { width: 100%; height: auto; position: static; }
    \\  .content { padding: 1.5rem 1.25rem 3rem; }
    \\}
;

fn writeHtmlEscaped(w: *std.Io.Writer, s: []const u8) !void {
    for (s) |ch| {
        switch (ch) {
            '&' => try w.writeAll("&amp;"),
            '<' => try w.writeAll("&lt;"),
            '>' => try w.writeAll("&gt;"),
            '"' => try w.writeAll("&quot;"),
            else => try w.writeByte(ch),
        }
    }
}

fn writeInline(w: *std.Io.Writer, line: []const u8) !void {
    var i: usize = 0;
    while (i < line.len) {
        if (line[i] == '`') {
            if (std.mem.indexOfScalarPos(u8, line, i + 1, '`')) |end| {
                try w.writeAll("<code>");
                try writeHtmlEscaped(w, line[i + 1 .. end]);
                try w.writeAll("</code>");
                i = end + 1;
                continue;
            }
        }
        if (i + 1 < line.len and line[i] == '*' and line[i + 1] == '*') {
            if (std.mem.indexOfPos(u8, line, i + 2, "**")) |end| {
                try w.writeAll("<strong>");
                try writeInline(w, line[i + 2 .. end]);
                try w.writeAll("</strong>");
                i = end + 2;
                continue;
            }
        }
        if (line[i] == '[') {
            if (std.mem.indexOfScalarPos(u8, line, i + 1, ']')) |rb| {
                if (rb + 1 < line.len and line[rb + 1] == '(') {
                    if (std.mem.indexOfScalarPos(u8, line, rb + 2, ')')) |rp| {
                        const label = line[i + 1 .. rb];
                        const href = line[rb + 2 .. rp];
                        try w.writeAll("<a href=\"");
                        if (std.mem.endsWith(u8, href, ".md")) {
                            try writeHtmlEscaped(w, href[0 .. href.len - 3]);
                            try w.writeAll(".html");
                        } else {
                            try writeHtmlEscaped(w, href);
                        }
                        try w.writeAll("\">");
                        try writeInline(w, label);
                        try w.writeAll("</a>");
                        i = rp + 1;
                        continue;
                    }
                }
            }
        }
        switch (line[i]) {
            '&' => try w.writeAll("&amp;"),
            '<' => try w.writeAll("&lt;"),
            '>' => try w.writeAll("&gt;"),
            '"' => try w.writeAll("&quot;"),
            else => try w.writeByte(line[i]),
        }
        i += 1;
    }
}

fn isTableSeparator(line: []const u8) bool {
    const t = std.mem.trim(u8, line, " \t\r");
    if (t.len < 3 or t[0] != '|') return false;
    for (t) |ch| {
        if (ch != '|' and ch != '-' and ch != ':' and ch != ' ') return false;
    }
    return true;
}

fn writeTableRow(w: *std.Io.Writer, line: []const u8, tag: []const u8) !void {
    var trimmed = std.mem.trim(u8, line, " \t\r");
    if (trimmed.len > 0 and trimmed[0] == '|') trimmed = trimmed[1..];
    if (trimmed.len > 0 and trimmed[trimmed.len - 1] == '|') trimmed = trimmed[0 .. trimmed.len - 1];
    try w.writeAll("<tr>");
    var it = std.mem.splitScalar(u8, trimmed, '|');
    while (it.next()) |cell| {
        try w.print("<{s}>", .{tag});
        try writeInline(w, std.mem.trim(u8, cell, " \t"));
        try w.print("</{s}>", .{tag});
    }
    try w.writeAll("</tr>\n");
}

fn renderMarkdownBody(w: *std.Io.Writer, md: []const u8) !void {
    var lines_it = std.mem.splitScalar(u8, md, '\n');
    var in_code = false;
    var in_ul = false;
    var in_ol = false;
    var in_table = false;
    var pending_table_header: ?[]const u8 = null;

    while (lines_it.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        const trimmed = std.mem.trim(u8, line, " \t");

        if (in_code) {
            if (std.mem.startsWith(u8, trimmed, "```")) {
                try w.writeAll("</code></pre>\n");
                in_code = false;
            } else {
                try writeHtmlEscaped(w, line);
                try w.writeByte('\n');
            }
            continue;
        }

        if (pending_table_header) |hdr| {
            if (isTableSeparator(trimmed)) {
                try w.writeAll("<table><thead>\n");
                try writeTableRow(w, hdr, "th");
                try w.writeAll("</thead><tbody>\n");
                in_table = true;
                pending_table_header = null;
                continue;
            } else {
                try w.writeAll("<p>");
                try writeInline(w, hdr);
                try w.writeAll("</p>\n");
                pending_table_header = null;
            }
        }

        if (in_table) {
            if (trimmed.len > 0 and trimmed[0] == '|') {
                try writeTableRow(w, trimmed, "td");
                continue;
            } else {
                try w.writeAll("</tbody></table>\n");
                in_table = false;
            }
        }

        if (std.mem.startsWith(u8, trimmed, "```")) {
            if (in_ul) {
                try w.writeAll("</ul>\n");
                in_ul = false;
            }
            if (in_ol) {
                try w.writeAll("</ol>\n");
                in_ol = false;
            }
            try w.writeAll("<pre><code>");
            in_code = true;
            continue;
        }

        if (trimmed.len == 0) {
            if (in_ul) {
                try w.writeAll("</ul>\n");
                in_ul = false;
            }
            if (in_ol) {
                try w.writeAll("</ol>\n");
                in_ol = false;
            }
            continue;
        }

        if (std.mem.eql(u8, trimmed, "---")) {
            if (in_ul) {
                try w.writeAll("</ul>\n");
                in_ul = false;
            }
            if (in_ol) {
                try w.writeAll("</ol>\n");
                in_ol = false;
            }
            try w.writeAll("<hr>\n");
            continue;
        }

        if (trimmed[0] == '#') {
            if (in_ul) {
                try w.writeAll("</ul>\n");
                in_ul = false;
            }
            if (in_ol) {
                try w.writeAll("</ol>\n");
                in_ol = false;
            }
            var lvl: usize = 0;
            while (lvl < trimmed.len and lvl < 4 and trimmed[lvl] == '#') : (lvl += 1) {}
            const text = std.mem.trimStart(u8, trimmed[lvl..], " \t");
            try w.print("<h{d}>", .{lvl});
            try writeInline(w, text);
            try w.print("</h{d}>\n", .{lvl});
            continue;
        }

        if (trimmed[0] == '|') {
            if (in_ul) {
                try w.writeAll("</ul>\n");
                in_ul = false;
            }
            if (in_ol) {
                try w.writeAll("</ol>\n");
                in_ol = false;
            }
            pending_table_header = trimmed;
            continue;
        }

        if (trimmed[0] == '>') {
            const text = std.mem.trimStart(u8, trimmed[1..], " \t");
            try w.writeAll("<blockquote><p>");
            try writeInline(w, text);
            try w.writeAll("</p></blockquote>\n");
            continue;
        }

        if (std.mem.startsWith(u8, trimmed, "- ") or std.mem.startsWith(u8, trimmed, "* ")) {
            if (in_ol) {
                try w.writeAll("</ol>\n");
                in_ol = false;
            }
            if (!in_ul) {
                try w.writeAll("<ul>\n");
                in_ul = true;
            }
            try w.writeAll("<li>");
            try writeInline(w, trimmed[2..]);
            try w.writeAll("</li>\n");
            continue;
        }

        if (std.ascii.isDigit(trimmed[0])) {
            var d: usize = 0;
            while (d < trimmed.len and std.ascii.isDigit(trimmed[d])) : (d += 1) {}
            if (d + 1 < trimmed.len and trimmed[d] == '.' and trimmed[d + 1] == ' ') {
                if (in_ul) {
                    try w.writeAll("</ul>\n");
                    in_ul = false;
                }
                if (!in_ol) {
                    try w.writeAll("<ol>\n");
                    in_ol = true;
                }
                try w.writeAll("<li>");
                try writeInline(w, trimmed[d + 2 ..]);
                try w.writeAll("</li>\n");
                continue;
            }
        }

        if (in_ul) {
            try w.writeAll("</ul>\n");
            in_ul = false;
        }
        if (in_ol) {
            try w.writeAll("</ol>\n");
            in_ol = false;
        }
        try w.writeAll("<p>");
        try writeInline(w, trimmed);
        try w.writeAll("</p>\n");
    }

    if (in_code) try w.writeAll("</code></pre>\n");
    if (in_ul) try w.writeAll("</ul>\n");
    if (in_ol) try w.writeAll("</ol>\n");
    if (in_table) try w.writeAll("</tbody></table>\n");
}

fn renderPageHtml(alloc: std.mem.Allocator, page: Page, md: []const u8, version: []const u8) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(alloc);
    errdefer aw.deinit();
    const w = &aw.writer;
    const rel_root: []const u8 = if (page.depth == 0) "" else "../";

    try w.print(
        \\<!DOCTYPE html>
        \\<html lang="en">
        \\<head>
        \\  <meta charset="utf-8">
        \\  <meta name="viewport" content="width=device-width, initial-scale=1">
        \\  <title>{s} | libexact {s} Docs</title>
        \\  <link rel="icon" type="image/svg+xml" href="{s}assets/libexact-square.svg">
        \\  <link rel="stylesheet" href="{s}assets/style.css">
        \\</head>
        \\<body>
        \\<div class="layout">
        \\  <aside class="sidebar">
        \\    <a class="brand" href="{s}index.html">
        \\      <img src="{s}assets/libexact.svg" alt="libexact logo">
        \\      <span><span class="brand-title">libexact</span><span class="brand-sub">v{s} Documentation</span></span>
        \\    </a>
        \\    <input class="search-box" id="nav-filter" type="search" placeholder="Filter pages..." aria-label="Filter navigation">
        \\    <nav id="nav-list">
        \\
    , .{ page.title, version, rel_root, rel_root, rel_root, rel_root, version });

    const sections = [_][]const u8{ "Overview", "User Guide", "Developer Guide", "Architecture", "Maintainer Guide" };
    for (sections) |sec| {
        try w.print("      <div class=\"nav-group\"><div class=\"nav-heading\">{s}</div>\n", .{sec});
        for (pages) |p| {
            if (!std.mem.eql(u8, p.section, sec)) continue;
            const active = if (std.mem.eql(u8, p.out_rel, page.out_rel)) " active" else "";
            try w.print("        <a class=\"nav-link{s}\" href=\"{s}{s}\">{s}</a>\n", .{ active, rel_root, p.out_rel, p.title });
        }
        try w.writeAll("      </div>\n");
    }

    try w.print(
        \\      <div class="nav-group">
        \\        <div class="nav-heading">API Reference</div>
        \\        <a class="nav-link api-link" href="{s}api/index.html">Zig Autodocs (libexact) &rarr;</a>
        \\      </div>
        \\    </nav>
        \\  </aside>
        \\  <main class="content">
        \\
    , .{rel_root});

    try renderMarkdownBody(w, md);

    try w.print(
        \\    <footer class="footer">
        \\      <span>libexact v{s} | Freestanding Exact Arithmetic &amp; SIMD DSP Library (MIT)</span>
        \\      <span>Built with <code>zig build docs</code></span>
        \\    </footer>
        \\  </main>
        \\</div>
        \\<script>
        \\const f = document.getElementById('nav-filter');
        \\if (f) f.addEventListener('input', () => {{
        \\  const q = f.value.toLowerCase().trim();
        \\  document.querySelectorAll('#nav-list .nav-link').forEach(a => {{
        \\    a.style.display = (!q || a.textContent.toLowerCase().includes(q)) ? '' : 'none';
        \\  }});
        \\}});
        \\</script>
        \\</body>
        \\</html>
        \\
    , .{version});

    return aw.toOwnedSlice();
}

fn writeFile(io: std.Io, path: []const u8, content: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    if (std.fs.path.dirname(path)) |parent| {
        try cwd.createDirPath(io, parent);
    }
    var f = try cwd.createFile(io, path, .{ .truncate = true });
    defer f.close(io);
    var buf: [4096]u8 = undefined;
    var fw = f.writer(io, &buf);
    try fw.interface.writeAll(content);
    try fw.flush();
}

fn brandZigAutodocPage(io: std.Io, alloc: std.mem.Allocator, html_path: []const u8, label: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    const raw = cwd.readFileAlloc(io, html_path, alloc, .limited(4 << 20)) catch return;
    defer alloc.free(raw);
    if (std.mem.indexOf(u8, raw, "libexact-autodoc-banner") != null) return;

    const head_inject =
        \\<link rel="icon" type="image/svg+xml" href="../assets/libexact-square.svg">
        \\<style>.libexact-autodoc-banner{display:flex;align-items:center;gap:12px;background:#1c1a18;color:#faf8f2;padding:8px 16px;border-bottom:3px solid #ff5018;font-family:system-ui,sans-serif;font-size:14px}.libexact-autodoc-banner img{width:26px;height:26px;border-radius:50%}.libexact-autodoc-banner a{color:#ff5018;text-decoration:none;font-weight:700}.libexact-autodoc-banner a:hover{text-decoration:underline}</style>
        \\</head>
    ;
    const body_inject = try std.fmt.allocPrint(
        alloc,
        "<body><div class=\"libexact-autodoc-banner\"><img src=\"../assets/libexact.svg\" alt=\"libexact\"><a href=\"../index.html\">&larr; libexact Docs</a><span>|</span><strong>{s}</strong></div>",
        .{label},
    );
    defer alloc.free(body_inject);

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(alloc);
    if (std.mem.indexOf(u8, raw, "</head>")) |hp| {
        try out.appendSlice(alloc, raw[0..hp]);
        try out.appendSlice(alloc, head_inject);
        const rest = raw[hp + "</head>".len ..];
        if (std.mem.indexOf(u8, rest, "<body>")) |bp| {
            try out.appendSlice(alloc, rest[0..bp]);
            try out.appendSlice(alloc, body_inject);
            try out.appendSlice(alloc, rest[bp + "<body>".len ..]);
        } else {
            try out.appendSlice(alloc, rest);
        }
        try writeFile(io, html_path, out.items);
    }
}

fn copyDirRecursive(io: std.Io, alloc: std.mem.Allocator, src_dir: []const u8, dst_dir: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, dst_dir);
    var dir = try cwd.openDir(io, src_dir, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        const src_child = try std.fs.path.join(alloc, &.{ src_dir, entry.name });
        defer alloc.free(src_child);
        const dst_child = try std.fs.path.join(alloc, &.{ dst_dir, entry.name });
        defer alloc.free(dst_child);
        switch (entry.kind) {
            .directory => try copyDirRecursive(io, alloc, src_child, dst_child),
            .file => {
                const bytes = try cwd.readFileAlloc(io, src_child, alloc, .limited(64 << 20));
                defer alloc.free(bytes);
                try writeFile(io, dst_child, bytes);
            },
            else => {},
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());

    if (argv.len != 5) {
        std.debug.print("usage: build-docs <docs_src_dir> <autodocs_dir> <out_dir> <version>\n", .{});
        std.process.exit(2);
    }
    const docs_dir = argv[1];
    const api_src = argv[2];
    const out_dir = argv[3];
    const version = argv[4];
    const cwd = std.Io.Dir.cwd();

    const css_path = try std.fs.path.join(alloc, &.{ out_dir, "assets", "style.css" });
    defer alloc.free(css_path);
    try writeFile(io, css_path, css_content);

    const assets = [_][]const u8{ "libexact.svg", "libexact-square.svg" };
    for (assets) |asset| {
        const src = try std.fs.path.join(alloc, &.{ docs_dir, "brand", asset });
        defer alloc.free(src);
        const dst = try std.fs.path.join(alloc, &.{ out_dir, "assets", asset });
        defer alloc.free(dst);
        const bytes = try cwd.readFileAlloc(io, src, alloc, .limited(4 << 20));
        defer alloc.free(bytes);
        try writeFile(io, dst, bytes);
    }

    for (pages) |p| {
        const src = try std.fs.path.join(alloc, &.{ docs_dir, p.src_rel });
        defer alloc.free(src);
        const dst = try std.fs.path.join(alloc, &.{ out_dir, p.out_rel });
        defer alloc.free(dst);
        const md = try cwd.readFileAlloc(io, src, alloc, .limited(4 << 20));
        defer alloc.free(md);
        const html = try renderPageHtml(alloc, p, md, version);
        defer alloc.free(html);
        try writeFile(io, dst, html);
    }

    const api_dst = try std.fs.path.join(alloc, &.{ out_dir, "api" });
    defer alloc.free(api_dst);
    try copyDirRecursive(io, alloc, api_src, api_dst);
    const api_html = try std.fs.path.join(alloc, &.{ api_dst, "index.html" });
    defer alloc.free(api_html);
    try brandZigAutodocPage(io, alloc, api_html, "Zig API Reference (libexact)");
}
