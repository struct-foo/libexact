//! Compact zero-dependency Thompson NFA extended regular expression matcher.
//!
//! Guarantees O(N * M) linear-time matching (no catastrophic backtracking) and
//! supports the POSIX ERE subset used across libexact's audit and benchmark tools:
//! literals, `.`, `^`, `$`, `\b`, `(...)`, `(?:...)`, `|`, `*`, `+`, `?`,
//! `{m}`, `{m,}`, `{m,n}`, character classes `[...]` / `[^...]`, and escapes
//! (`\d`, `\w`, `\s`, plus punctuation escapes).

const std = @import("std");

pub const Options = struct {
    icase: bool = false,
};

pub const Match = struct {
    start: usize,
    end: usize,
};

pub const CompileError = error{
    InvalidRegex,
    OutOfMemory,
};

const CharClass = struct {
    negated: bool = false,
    bits: [4]u64 = @splat(0),

    fn set(self: *CharClass, ch: u8) void {
        self.bits[ch >> 6] |= @as(u64, 1) << @as(u6, @truncate(ch));
    }

    fn setRange(self: *CharClass, lo: u8, hi: u8) void {
        var c: usize = lo;
        while (c <= hi) : (c += 1) self.set(@intCast(c));
    }

    fn setIcase(self: *CharClass, ch: u8, icase: bool) void {
        self.set(ch);
        if (icase) {
            self.set(std.ascii.toLower(ch));
            self.set(std.ascii.toUpper(ch));
        }
    }

    fn matches(self: *const CharClass, ch: u8) bool {
        const bit = ((self.bits[ch >> 6] >> @as(u6, @truncate(ch))) & 1) != 0;
        return if (self.negated) !bit else bit;
    }
};

const Inst = union(enum) {
    char: u8,
    any_non_nl,
    class: u32,
    split: struct { a: u32, b: u32 },
    jmp: u32,
    assert_bol,
    assert_eol,
    assert_word_boundary,
    match,
};

pub const Regex = struct {
    insts: []Inst,
    classes: []CharClass,
    start: u32,
    icase: bool,

    pub fn deinit(self: *Regex, alloc: std.mem.Allocator) void {
        alloc.free(self.insts);
        alloc.free(self.classes);
        self.* = undefined;
    }

    pub fn compile(alloc: std.mem.Allocator, pattern: []const u8, opts: Options) CompileError!Regex {
        var p = Parser{
            .alloc = alloc,
            .pat = pattern,
            .pos = 0,
            .icase = opts.icase,
            .insts = .empty,
            .classes = .empty,
        };
        errdefer p.deinit();

        const frag = try p.parseAlt();
        if (p.pos != p.pat.len) return error.InvalidRegex;
        const m_pc = try p.emit(.match);
        p.patch(frag.out, m_pc);
        p.alloc.free(frag.out);

        return .{
            .insts = try p.insts.toOwnedSlice(alloc),
            .classes = try p.classes.toOwnedSlice(alloc),
            .start = frag.start,
            .icase = opts.icase,
        };
    }

    /// Return true iff `haystack` contains a match anywhere.
    pub fn isMatch(self: *const Regex, haystack: []const u8) bool {
        return self.find(haystack) != null;
    }

    /// Return the leftmost match in `haystack` (longest end for that start).
    pub fn find(self: *const Regex, haystack: []const u8) ?Match {
        const fast_cap = 256;
        var stack_buf: [fast_cap * 2]u32 = undefined;
        var seen_buf: [fast_cap]u32 = undefined;
        var curr_buf: [fast_cap]u32 = undefined;
        var next_buf: [fast_cap]u32 = undefined;
        var start_buf: [fast_cap]usize = undefined;
        var next_start_buf: [fast_cap]usize = undefined;

        const n_states = self.insts.len;
        if (n_states == 0) return null;
        if (n_states > fast_cap) {
            return self.findHeap(haystack);
        }
        return self.runNfa(
            haystack,
            seen_buf[0..n_states],
            curr_buf[0..n_states],
            next_buf[0..n_states],
            start_buf[0..n_states],
            next_start_buf[0..n_states],
            &stack_buf,
        );
    }

    fn findHeap(self: *const Regex, haystack: []const u8) ?Match {
        const n_states = self.insts.len;
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const seen = a.alloc(u32, n_states) catch return null;
        const curr = a.alloc(u32, n_states) catch return null;
        const next = a.alloc(u32, n_states) catch return null;
        const starts = a.alloc(usize, n_states) catch return null;
        const next_starts = a.alloc(usize, n_states) catch return null;
        const stack = a.alloc(u32, n_states * 2) catch return null;
        return self.runNfa(haystack, seen, curr, next, starts, next_starts, stack);
    }

    fn runNfa(
        self: *const Regex,
        haystack: []const u8,
        seen: []u32,
        curr: []u32,
        next: []u32,
        starts: []usize,
        next_starts: []usize,
        stack: []u32,
    ) ?Match {
        @memset(seen, 0);
        var gen: u32 = 0;
        var curr_len: usize = 0;
        var best: ?Match = null;

        var pos: usize = 0;
        while (pos <= haystack.len) : (pos += 1) {
            if (best == null) {
                gen +%= 1;
                if (gen == 0) {
                    @memset(seen, 0);
                    gen = 1;
                }
                for (0..curr_len) |i| seen[curr[i]] = gen;
                self.addEpsilon(haystack, pos, self.start, pos, curr, starts, &curr_len, seen, gen, stack);
            }

            for (0..curr_len) |i| {
                if (self.insts[curr[i]] == .match) {
                    const st = starts[i];
                    if (best == null or st < best.?.start or (st == best.?.start and pos > best.?.end)) {
                        best = .{ .start = st, .end = pos };
                    }
                }
            }

            if (pos == haystack.len) break;
            if (curr_len == 0 and best != null) break;

            const ch = haystack[pos];
            var next_len: usize = 0;
            gen +%= 1;
            if (gen == 0) {
                @memset(seen, 0);
                gen = 1;
            }

            for (0..curr_len) |i| {
                const pc = curr[i];
                const st = starts[i];
                if (best) |b| {
                    if (st > b.start) continue;
                }
                const matched = switch (self.insts[pc]) {
                    .char => |c| if (self.icase) std.ascii.toLower(ch) == std.ascii.toLower(c) else ch == c,
                    .any_non_nl => ch != '\n',
                    .class => |cid| self.classes[cid].matches(ch),
                    else => false,
                };
                if (matched) {
                    self.addEpsilon(haystack, pos + 1, pc + 1, st, next, next_starts, &next_len, seen, gen, stack);
                }
            }

            @memcpy(curr[0..next_len], next[0..next_len]);
            @memcpy(starts[0..next_len], next_starts[0..next_len]);
            curr_len = next_len;
        }
        return best;
    }

    fn isWordChar(c: u8) bool {
        return std.ascii.isAlphanumeric(c) or c == '_';
    }

    fn atWordBoundary(haystack: []const u8, pos: usize) bool {
        const left = pos > 0 and isWordChar(haystack[pos - 1]);
        const right = pos < haystack.len and isWordChar(haystack[pos]);
        return left != right;
    }

    fn addEpsilon(
        self: *const Regex,
        haystack: []const u8,
        pos: usize,
        start_pc: u32,
        match_start: usize,
        out_pcs: []u32,
        out_starts: []usize,
        out_len: *usize,
        seen: []u32,
        gen: u32,
        stack: []u32,
    ) void {
        var sp: usize = 0;
        stack[sp] = start_pc;
        sp += 1;

        while (sp > 0) {
            sp -= 1;
            const pc = stack[sp];
            if (pc >= self.insts.len) continue;
            if (seen[pc] == gen) continue;
            seen[pc] = gen;

            switch (self.insts[pc]) {
                .jmp => |target| {
                    if (sp < stack.len) {
                        stack[sp] = target;
                        sp += 1;
                    }
                },
                .split => |s| {
                    if (sp + 2 <= stack.len) {
                        stack[sp] = s.b;
                        stack[sp + 1] = s.a;
                        sp += 2;
                    }
                },
                .assert_bol => {
                    if (pos == 0 or haystack[pos - 1] == '\n') {
                        if (sp < stack.len) {
                            stack[sp] = pc + 1;
                            sp += 1;
                        }
                    }
                },
                .assert_eol => {
                    if (pos == haystack.len or haystack[pos] == '\n') {
                        if (sp < stack.len) {
                            stack[sp] = pc + 1;
                            sp += 1;
                        }
                    }
                },
                .assert_word_boundary => {
                    if (atWordBoundary(haystack, pos)) {
                        if (sp < stack.len) {
                            stack[sp] = pc + 1;
                            sp += 1;
                        }
                    }
                },
                else => {
                    out_pcs[out_len.*] = pc;
                    out_starts[out_len.*] = match_start;
                    out_len.* += 1;
                },
            }
        }
    }
};

// ---- Recursive-descent ERE parser -> Thompson NFA bytecode -----------------

const PatchSlot = struct {
    pc: u32,
    branch: enum { jmp_target, split_a, split_b },
};

const Frag = struct {
    start: u32,
    out: []PatchSlot,
};

const Parser = struct {
    alloc: std.mem.Allocator,
    pat: []const u8,
    pos: usize,
    icase: bool,
    insts: std.ArrayList(Inst),
    classes: std.ArrayList(CharClass),

    fn deinit(self: *Parser) void {
        self.insts.deinit(self.alloc);
        self.classes.deinit(self.alloc);
    }

    fn emit(self: *Parser, inst: Inst) CompileError!u32 {
        const pc: u32 = @intCast(self.insts.items.len);
        try self.insts.append(self.alloc, inst);
        return pc;
    }

    fn addClass(self: *Parser, cc: CharClass) CompileError!u32 {
        const id: u32 = @intCast(self.classes.items.len);
        try self.classes.append(self.alloc, cc);
        return id;
    }

    fn patch(self: *Parser, slots: []const PatchSlot, target: u32) void {
        for (slots) |slot| {
            switch (slot.branch) {
                .jmp_target => self.insts.items[slot.pc].jmp = target,
                .split_a => self.insts.items[slot.pc].split.a = target,
                .split_b => self.insts.items[slot.pc].split.b = target,
            }
        }
    }

    fn concatOuts(self: *Parser, a: []PatchSlot, b: []PatchSlot) CompileError![]PatchSlot {
        defer self.alloc.free(a);
        defer self.alloc.free(b);
        const out = try self.alloc.alloc(PatchSlot, a.len + b.len);
        @memcpy(out[0..a.len], a);
        @memcpy(out[a.len..], b);
        return out;
    }

    fn singleOut(self: *Parser, slot: PatchSlot) CompileError![]PatchSlot {
        const out = try self.alloc.alloc(PatchSlot, 1);
        out[0] = slot;
        return out;
    }

    fn emptyFrag(self: *Parser) CompileError!Frag {
        const j = try self.emit(.{ .jmp = 0 });
        return .{
            .start = j,
            .out = try self.singleOut(.{ .pc = j, .branch = .jmp_target }),
        };
    }

    fn parseAlt(self: *Parser) CompileError!Frag {
        var left = try self.parseConcat();
        errdefer self.alloc.free(left.out);

        while (self.pos < self.pat.len and self.pat[self.pos] == '|') {
            self.pos += 1;
            const right = try self.parseConcat();
            errdefer self.alloc.free(right.out);

            const sp = try self.emit(.{ .split = .{ .a = left.start, .b = right.start } });
            const merged = try self.concatOuts(left.out, right.out);
            left = .{ .start = sp, .out = merged };
        }
        return left;
    }

    fn parseConcat(self: *Parser) CompileError!Frag {
        var cur: ?Frag = null;
        errdefer if (cur) |c| self.alloc.free(c.out);

        while (self.pos < self.pat.len) {
            const c = self.pat[self.pos];
            if (c == ')' or c == '|') break;
            const item = try self.parseQuantified();
            if (cur) |prev| {
                self.patch(prev.out, item.start);
                self.alloc.free(prev.out);
                cur = .{ .start = prev.start, .out = item.out };
            } else {
                cur = item;
            }
        }
        return cur orelse try self.emptyFrag();
    }

    fn parseQuantified(self: *Parser) CompileError!Frag {
        const atom_start_pos = self.pos;
        var frag = try self.parseAtom();
        errdefer self.alloc.free(frag.out);

        while (self.pos < self.pat.len) {
            const c = self.pat[self.pos];
            if (c == '*') {
                self.pos += 1;
                if (self.pos < self.pat.len and self.pat[self.pos] == '?') self.pos += 1;
                const sp = try self.emit(.{ .split = .{ .a = frag.start, .b = 0 } });
                self.patch(frag.out, sp);
                self.alloc.free(frag.out);
                frag = .{ .start = sp, .out = try self.singleOut(.{ .pc = sp, .branch = .split_b }) };
            } else if (c == '+') {
                self.pos += 1;
                if (self.pos < self.pat.len and self.pat[self.pos] == '?') self.pos += 1;
                const sp = try self.emit(.{ .split = .{ .a = frag.start, .b = 0 } });
                self.patch(frag.out, sp);
                self.alloc.free(frag.out);
                frag = .{ .start = frag.start, .out = try self.singleOut(.{ .pc = sp, .branch = .split_b }) };
            } else if (c == '?') {
                self.pos += 1;
                const sp = try self.emit(.{ .split = .{ .a = frag.start, .b = 0 } });
                const extra = try self.singleOut(.{ .pc = sp, .branch = .split_b });
                const merged = try self.concatOuts(frag.out, extra);
                frag = .{ .start = sp, .out = merged };
            } else if (c == '{') {
                const rep = self.tryParseRepeat() orelse break;
                const atom_end_pos = rep.open_pos;
                var acc: ?Frag = null;
                errdefer if (acc) |a| self.alloc.free(a.out);

                var used_first = false;
                var i: usize = 0;
                while (i < rep.min) : (i += 1) {
                    const copy = if (!used_first) blk: {
                        used_first = true;
                        break :blk frag;
                    } else try self.parseSubAtom(atom_start_pos, atom_end_pos);
                    if (acc) |prev| {
                        self.patch(prev.out, copy.start);
                        self.alloc.free(prev.out);
                        acc = .{ .start = prev.start, .out = copy.out };
                    } else {
                        acc = copy;
                    }
                }
                if (rep.max) |mx| {
                    var opt_i: usize = rep.min;
                    while (opt_i < mx) : (opt_i += 1) {
                        const copy = if (!used_first) blk: {
                            used_first = true;
                            break :blk frag;
                        } else try self.parseSubAtom(atom_start_pos, atom_end_pos);
                        const sp = try self.emit(.{ .split = .{ .a = copy.start, .b = 0 } });
                        const extra = try self.singleOut(.{ .pc = sp, .branch = .split_b });
                        const opt_frag = Frag{ .start = sp, .out = try self.concatOuts(copy.out, extra) };
                        if (acc) |prev| {
                            self.patch(prev.out, opt_frag.start);
                            self.alloc.free(prev.out);
                            acc = .{ .start = prev.start, .out = opt_frag.out };
                        } else {
                            acc = opt_frag;
                        }
                    }
                } else {
                    const copy = if (!used_first) blk: {
                        used_first = true;
                        break :blk frag;
                    } else try self.parseSubAtom(atom_start_pos, atom_end_pos);
                    const sp = try self.emit(.{ .split = .{ .a = copy.start, .b = 0 } });
                    self.patch(copy.out, sp);
                    self.alloc.free(copy.out);
                    const star = Frag{ .start = sp, .out = try self.singleOut(.{ .pc = sp, .branch = .split_b }) };
                    if (acc) |prev| {
                        self.patch(prev.out, star.start);
                        self.alloc.free(prev.out);
                        acc = .{ .start = prev.start, .out = star.out };
                    } else {
                        acc = star;
                    }
                }
                if (!used_first) self.alloc.free(frag.out);
                frag = acc orelse try self.emptyFrag();
            } else {
                break;
            }
        }
        return frag;
    }

    const RepeatSpec = struct {
        open_pos: usize,
        min: usize,
        max: ?usize,
    };

    fn tryParseRepeat(self: *Parser) ?RepeatSpec {
        const saved = self.pos;
        if (self.pos >= self.pat.len or self.pat[self.pos] != '{') return null;
        self.pos += 1;
        const min = self.parseUint() orelse {
            self.pos = saved;
            return null;
        };
        if (self.pos < self.pat.len and self.pat[self.pos] == '}') {
            self.pos += 1;
            return .{ .open_pos = saved, .min = min, .max = min };
        }
        if (self.pos < self.pat.len and self.pat[self.pos] == ',') {
            self.pos += 1;
            if (self.pos < self.pat.len and self.pat[self.pos] == '}') {
                self.pos += 1;
                return .{ .open_pos = saved, .min = min, .max = null };
            }
            const mx = self.parseUint() orelse {
                self.pos = saved;
                return null;
            };
            if (self.pos < self.pat.len and self.pat[self.pos] == '}' and mx >= min) {
                self.pos += 1;
                return .{ .open_pos = saved, .min = min, .max = mx };
            }
        }
        self.pos = saved;
        return null;
    }

    fn parseUint(self: *Parser) ?usize {
        var val: usize = 0;
        var digits: usize = 0;
        while (self.pos < self.pat.len and std.ascii.isDigit(self.pat[self.pos])) : (self.pos += 1) {
            val = val * 10 + (self.pat[self.pos] - '0');
            digits += 1;
            if (val > 64) return null;
        }
        return if (digits > 0) val else null;
    }

    fn parseSubAtom(self: *Parser, start: usize, end: usize) CompileError!Frag {
        const saved_pat = self.pat;
        const saved_pos = self.pos;
        self.pat = saved_pat[start..end];
        self.pos = 0;
        defer {
            self.pat = saved_pat;
            self.pos = saved_pos;
        }
        return try self.parseAtom();
    }

    fn parseAtom(self: *Parser) CompileError!Frag {
        if (self.pos >= self.pat.len) return error.InvalidRegex;
        const c = self.pat[self.pos];
        switch (c) {
            '(' => {
                self.pos += 1;
                if (self.pos + 1 < self.pat.len and self.pat[self.pos] == '?' and self.pat[self.pos + 1] == ':') {
                    self.pos += 2;
                }
                const inner = try self.parseAlt();
                if (self.pos >= self.pat.len or self.pat[self.pos] != ')') {
                    self.alloc.free(inner.out);
                    return error.InvalidRegex;
                }
                self.pos += 1;
                return inner;
            },
            '[' => return try self.parseClass(),
            '^' => {
                self.pos += 1;
                const pc = try self.emit(.assert_bol);
                const j = try self.emit(.{ .jmp = 0 });
                return .{ .start = pc, .out = try self.singleOut(.{ .pc = j, .branch = .jmp_target }) };
            },
            '$' => {
                self.pos += 1;
                const pc = try self.emit(.assert_eol);
                const j = try self.emit(.{ .jmp = 0 });
                return .{ .start = pc, .out = try self.singleOut(.{ .pc = j, .branch = .jmp_target }) };
            },
            '.' => {
                self.pos += 1;
                const pc = try self.emit(.any_non_nl);
                const j = try self.emit(.{ .jmp = 0 });
                return .{ .start = pc, .out = try self.singleOut(.{ .pc = j, .branch = .jmp_target }) };
            },
            '\\' => {
                self.pos += 1;
                if (self.pos >= self.pat.len) return error.InvalidRegex;
                const esc = self.pat[self.pos];
                self.pos += 1;
                switch (esc) {
                    'b' => {
                        const pc = try self.emit(.assert_word_boundary);
                        const j = try self.emit(.{ .jmp = 0 });
                        return .{ .start = pc, .out = try self.singleOut(.{ .pc = j, .branch = .jmp_target }) };
                    },
                    'd', 'D', 'w', 'W', 's', 'S' => {
                        var cc = CharClass{};
                        addShorthandClass(&cc, esc);
                        const cid = try self.addClass(cc);
                        const pc = try self.emit(.{ .class = cid });
                        const j = try self.emit(.{ .jmp = 0 });
                        return .{ .start = pc, .out = try self.singleOut(.{ .pc = j, .branch = .jmp_target }) };
                    },
                    't' => return try self.emitChar('\t'),
                    'n' => return try self.emitChar('\n'),
                    'r' => return try self.emitChar('\r'),
                    else => return try self.emitChar(esc),
                }
            },
            '*', '+', '?', ')' => return error.InvalidRegex,
            else => {
                self.pos += 1;
                return try self.emitChar(c);
            },
        }
    }

    fn emitChar(self: *Parser, ch: u8) CompileError!Frag {
        const pc = try self.emit(.{ .char = ch });
        const j = try self.emit(.{ .jmp = 0 });
        return .{ .start = pc, .out = try self.singleOut(.{ .pc = j, .branch = .jmp_target }) };
    }

    fn addShorthandClass(cc: *CharClass, esc: u8) void {
        switch (esc) {
            'd' => cc.setRange('0', '9'),
            'D' => {
                cc.setRange('0', '9');
                cc.negated = true;
            },
            'w' => {
                cc.setRange('0', '9');
                cc.setRange('a', 'z');
                cc.setRange('A', 'Z');
                cc.set('_');
            },
            'W' => {
                cc.setRange('0', '9');
                cc.setRange('a', 'z');
                cc.setRange('A', 'Z');
                cc.set('_');
                cc.negated = true;
            },
            's' => {
                cc.set(' ');
                cc.set('\t');
                cc.set('\r');
                cc.set('\n');
                cc.set(0x0b);
                cc.set(0x0c);
            },
            'S' => {
                cc.set(' ');
                cc.set('\t');
                cc.set('\r');
                cc.set('\n');
                cc.set(0x0b);
                cc.set(0x0c);
                cc.negated = true;
            },
            else => {},
        }
    }

    fn parseClass(self: *Parser) CompileError!Frag {
        self.pos += 1;
        var cc = CharClass{};
        if (self.pos < self.pat.len and self.pat[self.pos] == '^') {
            cc.negated = true;
            self.pos += 1;
        }
        var first = true;
        while (self.pos < self.pat.len) {
            if (!first and self.pat[self.pos] == ']') {
                self.pos += 1;
                const cid = try self.addClass(cc);
                const pc = try self.emit(.{ .class = cid });
                const j = try self.emit(.{ .jmp = 0 });
                return .{ .start = pc, .out = try self.singleOut(.{ .pc = j, .branch = .jmp_target }) };
            }
            first = false;
            const lo = try self.parseClassChar();
            if (self.pos + 1 < self.pat.len and self.pat[self.pos] == '-' and self.pat[self.pos + 1] != ']') {
                self.pos += 1;
                const hi = try self.parseClassChar();
                if (lo > hi) return error.InvalidRegex;
                var c: usize = lo;
                while (c <= hi) : (c += 1) cc.setIcase(@intCast(c), self.icase);
            } else {
                cc.setIcase(lo, self.icase);
            }
        }
        return error.InvalidRegex;
    }

    fn parseClassChar(self: *Parser) CompileError!u8 {
        if (self.pos >= self.pat.len) return error.InvalidRegex;
        const c = self.pat[self.pos];
        self.pos += 1;
        if (c == '\\') {
            if (self.pos >= self.pat.len) return error.InvalidRegex;
            const esc = self.pat[self.pos];
            self.pos += 1;
            return switch (esc) {
                't' => '\t',
                'n' => '\n',
                'r' => '\r',
                else => esc,
            };
        }
        return c;
    }
};

test "regex: ERE patterns used across audit and benchmark tools" {
    const alloc = std.testing.allocator;

    {
        var r = try Regex.compile(alloc, "^(uf50|uuf100|bms|gcp)$", .{});
        defer r.deinit(alloc);
        try std.testing.expect(r.isMatch("uf50"));
        try std.testing.expect(r.isMatch("uuf100"));
        try std.testing.expect(!r.isMatch("uuf50"));
        try std.testing.expect(!r.isMatch("gcp-sw"));
    }
    {
        var r = try Regex.compile(alloc, "\\b(?:T0|T1|T2a|T2|T3|T7)\\b", .{});
        defer r.deinit(alloc);
        try std.testing.expect(r.isMatch("see T2a gate"));
        try std.testing.expect(!r.isMatch("fooT2abar"));
        try std.testing.expect(!r.isMatch("T2x"));
    }
    {
        var r = try Regex.compile(alloc, "\\bsection/\\d{2}", .{});
        defer r.deinit(alloc);
        try std.testing.expect(r.isMatch("in section/05-foo.md"));
        try std.testing.expect(!r.isMatch("in section/5-foo.md"));
    }
    {
        var r = try Regex.compile(alloc, "pm-odd-n[2-9][0-9][13579]", .{});
        defer r.deinit(alloc);
        try std.testing.expect(r.isMatch("cdd-lanes/matching/pm-odd-n201.cnf"));
        try std.testing.expect(!r.isMatch("cdd-lanes/matching/pm-odd-n151.cnf"));
    }
    {
        var r = try Regex.compile(alloc, "needle", .{ .icase = true });
        defer r.deinit(alloc);
        try std.testing.expect(r.isMatch("Hello NEEDLE world"));
        try std.testing.expect(!r.isMatch("clean libexact code"));
    }
}
